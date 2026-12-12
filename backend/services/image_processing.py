"""Image orientation, cropping, fit/fill, thumbnail, and e-ink display preparation."""

from __future__ import annotations

import os
from collections import OrderedDict
from io import BytesIO
from threading import Lock
from typing import Any

from PIL import Image, ImageColor, ImageOps

ALLOWED_UPLOAD_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp", "heic", "heif"}
CONVERT_TO_JPEG_EXTENSIONS = {"heic", "heif"}


def allowed_upload(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_UPLOAD_EXTENSIONS


def auto_orient_image(img: Image.Image) -> Image.Image:
    try:
        return ImageOps.exif_transpose(img)
    except Exception:
        return img


def parse_resolution(resolution_str: str | None) -> tuple[int, int]:
    if not resolution_str or "x" not in resolution_str.lower():
        raise ValueError(f"Invalid resolution format: {resolution_str!r}")
    parts = resolution_str.lower().split("x", 1)
    width, height = int(parts[0].strip()), int(parts[1].strip())
    if width <= 0 or height <= 0:
        raise ValueError(f"Resolution dimensions must be positive: {resolution_str!r}")
    return width, height


def compute_centered_crop_box(
    orig_w: int, orig_h: int, target_ratio: float
) -> tuple[int, int, int, int]:
    orig_ratio = orig_w / orig_h
    if orig_ratio > target_ratio:
        new_width = max(1, int(round(orig_h * target_ratio)))
        left = (orig_w - new_width) // 2
        return (left, 0, left + new_width, orig_h)
    new_height = max(1, int(round(orig_w / target_ratio)))
    top = (orig_h - new_height) // 2
    return (0, top, orig_w, top + new_height)


def _parse_bg_color(color_str: str | None) -> tuple[int, int, int]:
    try:
        rgb = ImageColor.getrgb(color_str or "#ffffff")
        return rgb[:3]
    except Exception:
        return (255, 255, 255)


def prepare_image_for_device(
    image_path: str | BytesIO,
    resolution: str,
    orientation: str = "landscape",
    crop_info: dict[str, Any] | None = None,
    rotate_for_hardware: bool = True,
) -> Image.Image:
    """
    Prepare an image for an e-ink display.

    - Supports `fit_mode="cover"` (crop to fill screen) and `fit_mode="contain"` (letterbox).
    - Respects explicit manual crop box `(x, y, width, height)` when valid.
    - When `orientation == "portrait"`:
      - Visual target dimensions are `(dev_height, dev_width)` (taller than wide).
      - If `rotate_for_hardware=True`, rotates -90 deg so the output matches the physical
        framebuffer `(dev_width, dev_height)`.
      - Set `rotate_for_hardware=False` for browser UI previews!
    """
    dev_width, dev_height = parse_resolution(resolution)
    is_portrait = (orientation or "landscape").strip().lower() == "portrait"

    target_width, target_height = (
        (dev_height, dev_width) if is_portrait else (dev_width, dev_height)
    )
    target_ratio = target_width / target_height

    fit_mode = (crop_info.get("fit_mode") if crop_info else None) or "cover"
    bg_color = _parse_bg_color(crop_info.get("background_color") if crop_info else None)

    with Image.open(image_path) as raw_img:
        orig_img = auto_orient_image(raw_img).convert("RGB")
        orig_w, orig_h = orig_img.size

        if fit_mode == "contain":
            fitted = orig_img.copy()
            fitted.thumbnail((target_width, target_height), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (target_width, target_height), bg_color)
            offset_x = (target_width - fitted.width) // 2
            offset_y = (target_height - fitted.height) // 2
            canvas.paste(fitted, (offset_x, offset_y))
            rendered = canvas
        else:
            crop_box: tuple[int, int, int, int] | None = None
            if crop_info and all(
                crop_info.get(k) is not None for k in ("x", "y", "width", "height")
            ):
                x = float(crop_info["x"])
                y = float(crop_info["y"])
                w = float(crop_info["width"])
                h = float(crop_info["height"])
                if (
                    x >= 0
                    and y >= 0
                    and w > 0
                    and h > 0
                    and (x + w) <= orig_w + 2
                    and (y + h) <= orig_h + 2
                ):
                    left = max(0, min(int(round(x)), orig_w - 1))
                    top = max(0, min(int(round(y)), orig_h - 1))
                    right = max(left + 1, min(int(round(x + w)), orig_w))
                    bottom = max(top + 1, min(int(round(y + h)), orig_h))
                    crop_box = (left, top, right, bottom)

            if crop_box is None:
                crop_box = compute_centered_crop_box(orig_w, orig_h, target_ratio)

            cropped = orig_img.crop(crop_box)
            rendered = cropped.resize((target_width, target_height), Image.Resampling.LANCZOS)

        if is_portrait and rotate_for_hardware:
            final_img = rendered.rotate(-90, expand=True)
            if final_img.size != (dev_width, dev_height):
                final_img = final_img.resize((dev_width, dev_height), Image.Resampling.LANCZOS)
            return final_img

        return rendered


def create_thumbnail(source_path: str, dest_path: str, max_size: int = 400) -> str:
    """Generate a WebP thumbnail from source_path."""
    with Image.open(source_path) as raw_img:
        return save_thumbnail(auto_orient_image(raw_img), dest_path, max_size)


def save_thumbnail(img: Image.Image, dest_path: str, max_size: int = 400) -> str:
    """Consume an upright decoded image after saving its original and dimensions."""
    os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
    img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    img.save(dest_path, format="WEBP", quality=82)
    return dest_path


def image_to_jpeg_bytes(img: Image.Image, quality: int = 94) -> bytes:
    buf = BytesIO()
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


_RENDER_VERSION = 1
_CACHE_BYTES = 32 * 1024 * 1024
_RENDERS: OrderedDict[tuple, bytes] = OrderedDict()
_RENDER_LOCK = Lock()


def _source_version(path: str) -> tuple:
    stat = os.stat(path)
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def prepare_jpeg_for_device(
    image_path: str, *, resolution: str, orientation: str,
    crop_info: dict | None, rotate_for_hardware: bool, quality: int,
) -> bytes:
    """Keep only final JPEG bytes. Never serialize concurrent renders behind the cache lock."""
    version = _source_version(image_path)
    crop = crop_info or {}
    key = (
        _RENDER_VERSION, image_path, version, resolution, orientation, rotate_for_hardware, quality,
        *(crop.get(k) for k in ("x", "y", "width", "height", "fit_mode", "background_color")),
    )
    with _RENDER_LOCK:
        if key in _RENDERS:
            _RENDERS.move_to_end(key)
            return _RENDERS[key]

    image = prepare_image_for_device(image_path, resolution, orientation, crop_info, rotate_for_hardware)
    jpeg = image_to_jpeg_bytes(image, quality=quality)
    if _source_version(image_path) != version:
        raise ValueError("The source image changed while rendering. Please try again.")
    if len(jpeg) <= _CACHE_BYTES:
        with _RENDER_LOCK:
            _RENDERS[key] = jpeg
            _RENDERS.move_to_end(key)
            while len(_RENDERS) > 64 or sum(map(len, _RENDERS.values())) > _CACHE_BYTES:
                _RENDERS.popitem(last=False)
    return jpeg
