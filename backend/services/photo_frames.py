"""Versioned display frames. A cached photo is always a terminal output, never a new source."""
from __future__ import annotations

import hashlib
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import tempfile
from functools import lru_cache

from PIL import Image, ImageEnhance, ImageFilter

from backend.services.image_processing import _source_version, image_to_jpeg_bytes

log = logging.getLogger(__name__)
INDEXED_FORMAT = "ac073tc1a-png-v1"
PNG = b"\x89PNG\r\n\x1a\n"
PROFILES = ("natural", "enhanced", "vivid")
DEFAULT_PROFILE = "enhanced"
# Pimoroni 2.7.1 AC073TC1A _palette_blend(0.5), indices 0 through 6.
# Index 7 (clean) is remapped to white by that controller's _update.
INKS = [0, 0, 0, 236, 248, 255, 1, 189, 38, 13, 23, 226,
        250, 40, 17, 255, 255, 34, 247, 130, 22]
RENDER_VERSION = 1


def supports_inks(device):
    return device.resolution == "800x480" and INDEXED_FORMAT in device.capabilities


def frame_mime(data):
    return "image/png" if data.startswith(PNG) else "image/jpeg"


def pimoroni_original(path: str, orientation: str) -> bytes:
    """Reproduce Inky 2.7.1 examples/7color/image.py on the hub."""
    with Image.open(path) as source:
        # A file palette is not a set of panel indices. Decode to RGB before
        # using Pillow's default resize, with no crop, ICC transform or filters.
        image = source if source.mode == "RGB" else source.convert("RGB")
        if orientation == "portrait":
            image = image.transpose(Image.Transpose.ROTATE_270)
        resized = image.resize((800, 480))
    # The AC073TC1A driver uses this same palette at its default saturation.
    # Use Pillow's public quantizer (the driver's private API fails on Pillow 13).
    return _ink_png(resized)


def encode_frame(image: Image.Image, indexed: bool, profile: str = DEFAULT_PROFILE) -> bytes:
    if not indexed:
        return image_to_jpeg_bytes(image, quality=95)
    if image.size != (800, 480) or image.mode != "RGB" or profile not in PROFILES:
        raise ValueError("Invalid input for the seven-colour display")
    if profile != "natural":
        # Gently lift dark midtones, retain black and white and sharpen only
        # at native size. The threshold keeps small noise out of flat areas.
        vivid = profile == "vivid"
        curve = [round(v + 8 * (v / 255) * (1 - v / 255) * (4 - 2 * v / 255))
                 for v in range(256)]
        image = image.point(curve * 3)
        image = ImageEnhance.Contrast(image).enhance(1.10 if vivid else 1.04)
        image = ImageEnhance.Color(image).enhance(1.24 if vivid else 1.06)
        image = image.filter(ImageFilter.UnsharpMask(radius=0.85, percent=65 if vivid else 45, threshold=4))

    return _ink_png(image)


def _ink_png(image: Image.Image) -> bytes:
    palette = Image.new("P", (1, 1))
    palette.putpalette(INKS + [255, 255, 255])
    frame = image.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG)
    # Never transmit a CLEAN code. Keep only the seven physical colours.
    indices = frame.tobytes().replace(b"\x07", b"\x01")
    frame = Image.frombytes("P", image.size, indices)
    frame.putpalette(INKS)
    buf = BytesIO()
    frame.save(buf, format="PNG", bits=4)
    return buf.getvalue()


def upright_preview(data: bytes, orientation: str) -> bytes:
    if orientation != "portrait":
        return data
    # Undo hardware rotation after dithering to show the same ink pattern.
    with Image.open(BytesIO(data)) as frame:
        upright = frame.transpose(Image.Transpose.ROTATE_90)
        out = BytesIO()
        upright.save(out, format="PNG")
        return out.getvalue()


@lru_cache(maxsize=256)
def _source_digest(path, version):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _folder(path):
    source = Path(path)
    return source.parent / "rendered" / hashlib.sha256(source.name.encode()).hexdigest()


def remove_frames(path):
    folder = _folder(path)
    try:
        if folder.is_dir() and not folder.is_symlink():
            for child in folder.iterdir():
                if child.suffix in (".png", ".jpg"):
                    child.unlink(missing_ok=True)
            folder.rmdir()
    except OSError:
        log.warning("Unable to remove cached photo frames", exc_info=True)


def cached_photo(path, device, crop, indexed, render):
    """Reuse the compressed output across restarts. Publish only complete, verified frames."""
    version = _source_version(path)
    crop = crop or {}
    recipe = [
        RENDER_VERSION, _source_digest(path, version), device.resolution, device.orientation,
        INDEXED_FORMAT if indexed else "jpeg95-444",
        *(crop.get(k) for k in ("x", "y", "width", "height", "fit_mode", "background_color")),
        crop.get("photo_profile", DEFAULT_PROFILE) if indexed else None,
    ]
    prefix = hashlib.sha256(json.dumps(recipe).encode()).hexdigest()
    ext = "png" if indexed else "jpg"
    folder = _folder(path)
    try:
        for entry in folder.glob(f"{prefix}-*.{ext}"):
            data = entry.read_bytes()
            if entry.name == f"{prefix}-{hashlib.sha256(data).hexdigest()}.{ext}":
                if _source_version(path) != version:
                    raise ValueError("Photo changed during rendering")
                return data
            entry.unlink(missing_ok=True)
    except OSError:
        log.warning("Cannot read cached photo, rendering again", exc_info=True)

    data = render()
    if _source_version(path) != version:
        raise ValueError("Photo changed during rendering")
    name = f"{prefix}-{hashlib.sha256(data).hexdigest()}.{ext}"
    try:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.NamedTemporaryFile(dir=folder, delete_on_close=False) as tmp:
            tmp.write(data)
            tmp.close()
            os.replace(tmp.name, folder / name)
    except OSError:
        log.warning("Could not cache the prepared photo, sending directly", exc_info=True)
    return data
