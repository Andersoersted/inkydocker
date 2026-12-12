"""Measure uncached 12 MP renders. See benchmarks/README.md for the isolated setup."""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageStat, JpegImagePlugin

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from backend.services.image_processing import (
    image_to_jpeg_bytes,
    prepare_image_for_device,
)

WARMUPS = 3


def fixtures(directory):
    """Use one seeded raster for both codecs and exactly one input file per format."""
    rng = random.Random(20261212)
    size = (4000, 3000)
    gradient = Image.linear_gradient("L").resize(size)
    image = Image.merge(
        "RGB",
        (
            gradient,
            gradient.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
            Image.linear_gradient("L").rotate(90).resize(size),
        ),
    )
    draw = ImageDraw.Draw(image)
    for _ in range(2500):
        x, y = rng.randrange(4000), rng.randrange(3000)
        radius = rng.randrange(3, 64)
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=tuple(rng.randbytes(3)),
        )
    for x in range(400, 3600, 13):
        draw.line((x, 900, x + 120, 1150), width=4, fill="white")
    noise = Image.frombytes("L", size, rng.randbytes(4000 * 3000))
    image = Image.blend(image, noise.convert("RGB"), 0.04)
    jpg, heic = directory / "input.jpg", directory / "input.heic"
    image.save(jpg, quality=94, subsampling=2)
    image.save(heic, format="HEIF", quality=85)
    return jpg, heic


def pillow_render(path):
    # Call the same uncached functions and JPEG quality as the display send path.
    return image_to_jpeg_bytes(prepare_image_for_device(path, "800x480"), quality=95)


def vips_render(path):
    import pyvips

    src = pyvips.Image.new_from_file(path, access="sequential").autorot()
    crop = src.crop(0, 300, 4000, 2400)
    # Disable the preliminary box shrink so all three apply Lanczos3 directly.
    output = crop.resize(0.2, kernel="lanczos3", gap=0)
    return output.jpegsave_buffer(Q=95, subsample_mode="off", strip=True)


def python_worker(engine, source, output, iterations):
    if engine == "pillow":
        import pillow_heif

        pillow_heif.register_heif_opener()
        render = pillow_render
    else:
        import pyvips

        pyvips.cache_set_max(0)
        render = vips_render
        print(
            "libvips",
            ".".join(str(pyvips.version(i)) for i in range(3)),
            file=sys.stderr,
        )
        if source.endswith(".heic"):
            try:
                # HEVC metadata can be available even when pixel decode is missing.
                pyvips.Image.new_from_file(source).getpoint(0, 0)
            except pyvips.Error as exc:
                print(f"libvips HEIC unavailable: {exc}", file=sys.stderr)
                return
    for _ in range(int(iterations)):
        start = time.perf_counter_ns()
        cpu = time.process_time_ns()
        jpeg = render(source)
        cpu_ns = time.process_time_ns() - cpu
        print(time.perf_counter_ns() - start, cpu_ns)
    Path(output).write_bytes(jpeg)


def measure(engine, source, rust, samples, reference):
    output = source.with_name(engine + ".jpg")
    cmd = (
        [rust]
        if engine == "rust"
        else [sys.executable, "-B", __file__, "--worker", engine]
    )
    result = subprocess.run(
        [*cmd, source, output, str(samples + WARMUPS)],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    if not result.stdout and engine == "vips" and source.suffix == ".heic":
        return {"skipped": "libvips HEIC decoding unavailable, see stderr"}
    times = [
        list(map(int, row.split())) for row in result.stdout.splitlines()[WARMUPS:]
    ]
    if len(times) != samples:
        raise ValueError(f"{engine} returned {len(times)} samples, expected {samples}")
    wall, cpu = zip(*times, strict=True)
    with Image.open(output) as image:
        if (image.format, image.size, JpegImagePlugin.get_sampling(image)) != (
            "JPEG",
            (800, 480),
            0,
        ):
            raise ValueError(
                f"{engine} did not return 800x480 JPEG with 4:4:4 sampling"
            )
        diff = ImageStat.Stat(ImageChops.difference(reference, image.convert("RGB")))
    mse = statistics.mean(value**2 for value in diff.rms)
    return {
        "wall_median_ms": round(statistics.median(wall) / 1e6, 2),
        "wall_p95_ms": round(sorted(wall)[math.ceil(samples * 0.95) - 1] / 1e6, 2),
        "cpu_median_ms": round(statistics.median(cpu) / 1e6, 2),
        "output_bytes": output.stat().st_size,
        "psnr_db": round(10 * math.log10(255**2 / mse), 2) if mse else "identical",
        "mean_absolute_rgb_error": round(statistics.mean(diff.mean), 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument(
        "--rust", type=Path, default=HERE / "target/release/inky-render-bench"
    )
    args = parser.parse_args()
    if args.samples < 1 or not args.rust.is_file():
        parser.error(
            "Provide at least one sample and build the release Rust helper first"
        )
    import pillow_heif

    pillow_heif.register_heif_opener()
    os.environ.setdefault("VIPS_CONCURRENCY", "1")
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("Pillow", "pillow-heif", "pyvips")},
        "vips_concurrency": os.environ["VIPS_CONCURRENCY"],
        "samples": args.samples,
        "warmups": WARMUPS,
    }
    with tempfile.TemporaryDirectory() as temp:
        for source in fixtures(Path(temp)):
            print(f"Benchmarking {source.name}", file=sys.stderr)
            # Uncompressed RGB output of the current render path before JPEG encoding.
            reference = prepare_image_for_device(str(source), "800x480")
            results = {
                "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "input_bytes": source.stat().st_size,
            }
            for engine in ("pillow", "vips", "rust"):
                if engine == "rust" and source.suffix == ".heic":
                    results[engine] = {"skipped": "JPEG-only prototype"}
                else:
                    results[engine] = measure(
                        engine, source, args.rust.resolve(), args.samples, reference
                    )
            report[source.suffix[1:]] = results
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        python_worker(*sys.argv[2:])
    else:
        main()
