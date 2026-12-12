# Rendering benchmark

Run from the InkyDocker checkout on an x86-64 Linux hub host for representative timings. Use the same `linux/amd64` target as the deployed hub.

```sh
DOCKER_DEFAULT_PLATFORM=linux/amd64 ./benchmarks/run.sh --samples 20 > /tmp/inky-render.json
```

The script compiles a separate Rust binary in release mode. It then runs all three
renderers inside one disposable Linux container with the Debian HEVC decoder.
It downloads build dependencies, generates synthetic inputs locally and uses
no application database or media directory. Logs go to stderr and JSON goes
to stdout. No candidate renderer is installed into the application.

To run directly with Python 3.14 and Rust on a machine that has libvips and a
working HEVC decoder, use a throwaway virtual environment.

```sh
work=$(mktemp -d)
python3 -m venv "$work/venv"
"$work/venv/bin/python" -m pip install Pillow==13.0.0 pillow-heif==1.9.0 pyvips==3.2.0
cargo build --manifest-path benchmarks/Cargo.toml --release --locked --target-dir "$work/target"
"$work/venv/bin/python" -B benchmarks/render.py --rust "$work/target/release/inky-render-bench"
```

## What is measured

- One reproducible 4000×3000 RGB raster contains gradients, high-contrast shapes,
  fine lines and seeded noise. Pillow creates a JPEG and an HEIC file from it.
  Each engine receives the same file within a format. Input hashes are recorded.
- Each iteration reads, decodes, checks orientation, takes the central 4000×2400
  crop, downsamples with Lanczos3 and encodes an 800×480 JPEG at quality 95
  with 4:4:4 sampling. Rust uses the JPEG-only path in `image`,
  `fast_image_resize` and `jpeg-encoder` with full colour samples.
- Pillow uses the hub's existing render and encode functions. The result cache
  and libvips operation cache are bypassed. The OS file cache stays warm.
  `VIPS_CONCURRENCY` defaults to 1. Codecs can use their own threads.
- Each renderer runs separately with three warmups. The report gives median
  elapsed and process CPU time plus nearest-rank p95 elapsed time.
  Startup, fixture creation, output writes and quality checks are excluded.
- The driver verifies size and sampling on the final JPEG. PSNR and absolute
  RGB error compare the decoded JPEG to Pillow's uncompressed resized RGB
  result. This checks drift from the current rendering path. It cannot
  establish perceived quality, e-paper dithering quality or physical power use.

Real photos, color profiles, rotated EXIF, manual crops, repeated cached
requests and target-host power measurements require separate checks.
The HEIC case isolates a direct render from an HEIC source. These JPEG benchmarks
exclude the AC073TC1A indexed PNG path.

## Historical measurements on Apple Silicon

These measurements used the earlier 4:2:0 encoder. Three runs on the same Apple M5 Max host in an ARM64 Linux VM with six virtual
CPUs used Python 3.14.11, libvips 8.16.1 and the versions above. Input hashes
matched across runs. Each run measured 20 renders per combination after
warmup. The ranges show how much results varied between runs.

| Input | Renderer | Median wall time (ms) | p95 wall time (ms) | Median CPU time (ms) | PSNR (dB) |
| --- | --- | ---: | ---: | ---: | ---: |
| JPEG | Pillow | 123–165 | 140–208 | 123–165 | 26.04 |
| JPEG | libvips | 57–66 | 61–75 | 59–60 | 26.00 |
| JPEG | Rust | 69–84 | 79–90 | 69–81 | 26.02 |
| HEIC | Pillow | 691–953 | 772–1,291 | 693–909 | 25.74 |
| HEIC | libvips | 780–888 | 912–1,106 | 780–856 | 25.71 |

libvips had the lowest elapsed and CPU times for the JPEG in every run.
The HEIC ranking changed between runs. Keep the existing cached Pillow path
for now. If real uncached JPEG sends are slow, test libvips on the target
hub with representative photos and compare its packaging cost and quality
before changing the renderer.
