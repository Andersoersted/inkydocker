"""
The one place that sends pictures to displays (gallery, screenshots, scheduler).
"""
import os

from flask import current_app

from models import CropInfo, ImageDB, Screenshot, ScreenshotCropInfo, SendLog, db
from services import devices
from services.imaging import ImageError, render_for_device, safe_join


def _crop_dict(row):
    if row is None or not row.width or not row.height:
        return None
    return {"x": row.x or 0, "y": row.y or 0, "width": row.width, "height": row.height}


def source_for(filename):
    """Find a picture by filename. Returns (path, crop, anchor, kind)."""
    screenshot = Screenshot.query.filter_by(filename=filename).first()
    if screenshot:
        path = safe_join(current_app.config["SCREENSHOTS_FOLDER"], filename)
        crop = _crop_dict(db.session.get(ScreenshotCropInfo, filename))
        return path, crop, "top", "screenshot"
    path = safe_join(current_app.config["IMAGE_FOLDER"], filename)
    crop = _crop_dict(db.session.get(CropInfo, filename))
    return path, crop, "center", "image"


def send_to_device(filename, device):
    """Render `filename` for `device`, send it and record it. Raises DeviceError/ImageError."""
    path, crop, anchor, _kind = source_for(filename)
    if not os.path.exists(path):
        raise ImageError(f"'{filename}' no longer exists")
    image = render_for_device(path, device, crop, anchor)
    devices.send_image(device, image)
    device.last_sent = filename
    device.online = True
    db.session.add(SendLog(filename=filename))
    db.session.commit()


def picture_exists(filename):
    if Screenshot.query.filter_by(filename=filename).first():
        return True
    return ImageDB.query.filter_by(filename=filename).first() is not None
