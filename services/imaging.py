"""
Image processing: loading, uploads, thumbnails and rendering for e-ink panels.

There is exactly one rendering pipeline (`render_for_device`), used by the
gallery, the screenshot page and the scheduler, so a picture always looks
the same no matter how it was sent.
"""
import io
import os
import uuid

from PIL import Image, ImageOps
from werkzeug.utils import secure_filename

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # HEIC support is optional
    pass

UPLOAD_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".heic", ".heif",
                     ".bmp", ".tif", ".tiff"}
# Formats stored as uploaded (when no EXIF rotation is needed); others become JPEG.
KEEP_AS_IS = {".jpg", ".jpeg", ".png"}


class ImageError(Exception):
    """A user-facing image problem (bad upload, unreadable file...)."""


def safe_join(folder, filename):
    """Join a filename onto a folder, refusing anything that is not a plain file name."""
    if not filename or filename != os.path.basename(filename) or filename in (".", ".."):
        raise ImageError("Invalid file name")
    return os.path.join(folder, filename)


def open_image(path):
    """Open an image upright (EXIF orientation applied) and fully loaded."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        img.load()
        return img


def image_size(path):
    """Upright (width, height) without decoding the whole image when possible."""
    with Image.open(path) as img:
        w, h = img.size
        orientation = img.getexif().get(0x0112, 1)
    return (h, w) if orientation in (5, 6, 7, 8) else (w, h)


def _to_rgb(img):
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[-1])
        return background
    return img.convert("RGB")


def save_upload(storage, folder, exists):
    """Validate and store an uploaded file.

    `exists(name)` tells whether a filename is already taken. Returns the stored
    filename. Images are stored upright so crops always match what you see.
    """
    original = secure_filename(storage.filename or "")
    base, ext = os.path.splitext(original)
    ext = ext.lower()
    if not base:
        base = "image"
    if ext not in UPLOAD_EXTENSIONS:
        raise ImageError(f"{storage.filename}: unsupported file type")

    data = storage.read()
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        img = Image.open(io.BytesIO(data))
        orientation = img.getexif().get(0x0112, 1)
    except Exception:
        raise ImageError(f"{storage.filename}: not a valid image")

    keep = ext in KEEP_AS_IS and orientation in (None, 1)
    out_ext = ext if keep else (".png" if ext == ".png" else ".jpg")
    name = f"{base}{out_ext}"
    counter = 1
    while exists(name) or os.path.exists(os.path.join(folder, name)):
        name = f"{base}_{counter}{out_ext}"
        counter += 1

    path = os.path.join(folder, name)
    if keep:
        with open(path, "wb") as f:
            f.write(data)
    else:
        img = ImageOps.exif_transpose(img)
        if out_ext == ".png":
            img.save(path, "PNG")
        else:
            _to_rgb(img).save(path, "JPEG", quality=95)
    return name


def cached_rendition(src, cache_dir, key, max_size, quality=82):
    """Return the path of a WebP rendition of `src`, regenerating it when stale."""
    os.makedirs(cache_dir, exist_ok=True)
    dest = os.path.join(cache_dir, f"{key}.webp")
    if os.path.exists(dest) and os.path.getmtime(dest) >= os.path.getmtime(src):
        return dest
    img = open_image(src)
    img.thumbnail((max_size, max_size), Image.LANCZOS)
    tmp = f"{dest}.{uuid.uuid4().hex}.tmp"
    _to_rgb(img).save(tmp, "WEBP", quality=quality)
    os.replace(tmp, dest)
    return dest


def fit_box(width, height, ratio, anchor="center"):
    """Largest (left, top, right, bottom) box of aspect `ratio` (w/h) inside width x height."""
    if width / height > ratio:  # too wide: trim the sides
        new_w = max(1, round(height * ratio))
        left = (width - new_w) // 2
        return left, 0, left + new_w, height
    new_h = max(1, round(width / ratio))  # too tall: trim top/bottom
    top = 0 if anchor == "top" else (height - new_h) // 2
    return 0, top, width, top + new_h


def clamp_crop(crop, width, height):
    """Turn stored crop data into a valid box inside the image, or None."""
    if not crop:
        return None
    try:
        x, y = float(crop.get("x") or 0), float(crop.get("y") or 0)
        w, h = float(crop.get("width") or 0), float(crop.get("height") or 0)
    except (TypeError, ValueError):
        return None
    left, top = max(0.0, x), max(0.0, y)
    right, bottom = min(float(width), x + w), min(float(height), y + h)
    if right - left < 2 or bottom - top < 2:
        return None
    return round(left), round(top), round(right), round(bottom)


def render_for_device(path, device, crop=None, anchor="center"):
    """Crop, resize and rotate an image so it fills the device's panel exactly.

    `crop` is a dict with x/y/width/height in upright source pixels. If its aspect
    ratio does not match the device (e.g. it was made for another display), it is
    trimmed around its centre. Without a crop, the image is centre-cropped (or
    top-cropped with anchor="top", which suits web page screenshots).
    """
    size = device.size
    if not size:
        raise ImageError(f"'{device.friendly_name}' has no known resolution. Edit the display in Settings.")
    view_w, view_h = device.view_size
    img = _to_rgb(open_image(path))

    box = clamp_crop(crop, *img.size)
    if box:
        img = img.crop(box)
        anchor = "center"
    img = img.crop(fit_box(img.width, img.height, view_w / view_h, anchor))
    img = img.resize((view_w, view_h), Image.LANCZOS)
    if device.is_portrait:
        # The panel is natively landscape; rotate so the picture appears upright.
        img = img.rotate(-90, expand=True)
    return img
