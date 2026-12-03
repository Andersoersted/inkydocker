"""Website screenshots via Browserless."""
import os
from datetime import datetime

from flask import Blueprint, abort, current_app, send_file

from models import BrowserlessConfig, ScheduleEvent, Screenshot, ScreenshotCropInfo, db
from routes.common import body, device_from_body, fail, ok, picture_urls
from services import imaging, screenshots
from services.devices import DeviceError
from services.imaging import ImageError
from services.screenshots import ScreenshotError
from services.sending import send_to_device

bp = Blueprint("screenshots", __name__)


def _get(screenshot_id):
    shot = db.session.get(Screenshot, screenshot_id)
    if shot is None:
        abort(404, description="Screenshot not found")
    return shot


def _path(shot):
    return os.path.join(current_app.config["SCREENSHOTS_FOLDER"], shot.filename)


def _config():
    config = BrowserlessConfig.query.filter_by(active=True).first()
    if config is None:
        raise ScreenshotError("Browserless is not configured yet. Add its address under 'Browserless server'.")
    return config


def _crop(shot):
    crop = db.session.get(ScreenshotCropInfo, shot.filename)
    if crop and crop.width and crop.height:
        return {"x": crop.x, "y": crop.y, "width": crop.width, "height": crop.height}
    return None


def _dict(shot):
    exists = os.path.exists(_path(shot))
    data = {
        "id": shot.id,
        "name": shot.name,
        "url": shot.url,
        "filename": shot.filename,
        "last_updated": shot.last_updated.isoformat() + "Z" if shot.last_updated else None,
        "missing": not exists,
        "has_crop": _crop(shot) is not None,
    }
    data.update(picture_urls(shot.filename, shot) or {})
    return data


def _rendition(shot, kind):
    path = _path(shot)
    if not os.path.exists(path):
        abort(404, description="Screenshot file is missing; refresh it")
    folder = os.path.join(current_app.config["CACHE_FOLDER"], kind)
    if kind == "screenshot-thumbs":
        # Thumbnail of the cropped area (or the top of the page), as it will be sent.
        crop = _crop(shot) or {}
        key = "-".join(str(int(crop.get(k) or 0)) for k in ("x", "y", "width", "height"))
        dest = os.path.join(folder, f"{shot.id}-{key}.webp")
        if os.path.exists(dest) and os.path.getmtime(dest) >= os.path.getmtime(path):
            return dest
        os.makedirs(folder, exist_ok=True)
        for old in os.listdir(folder):
            if old.startswith(f"{shot.id}-"):
                os.remove(os.path.join(folder, old))
        img = imaging.open_image(path).convert("RGB")
        box = imaging.clamp_crop(_crop(shot), *img.size)
        img = img.crop(box) if box else img.crop(imaging.fit_box(img.width, img.height, 4 / 3, "top"))
        img.thumbnail((480, 480))
        img.save(dest, "WEBP", quality=82)
        return dest
    return imaging.cached_rendition(path, folder, shot.filename, 1800, quality=88)


@bp.route("/screenshots/<int:screenshot_id>/thumb")
def thumbnail(screenshot_id):
    return send_file(_rendition(_get(screenshot_id), "screenshot-thumbs"), mimetype="image/webp", max_age=60)


@bp.route("/screenshots/<int:screenshot_id>/preview")
def preview(screenshot_id):
    return send_file(_rendition(_get(screenshot_id), "screenshot-previews"), mimetype="image/webp", max_age=60)


@bp.route("/api/screenshots")
def list_screenshots():
    return ok(screenshots=[_dict(s) for s in Screenshot.query.order_by(Screenshot.name).all()])


@bp.route("/api/screenshots/<int:screenshot_id>")
def details(screenshot_id):
    shot = _get(screenshot_id)
    data = _dict(shot)
    if os.path.exists(_path(shot)):
        data["width"], data["height"] = imaging.image_size(_path(shot))
    data["crop"] = _crop(shot)
    return ok(**data)


@bp.route("/api/screenshots", methods=["POST"])
def create():
    data = body()
    name, url = (data.get("name") or "").strip(), (data.get("url") or "").strip()
    if not name or not url:
        return fail("Enter both a name and a URL")
    shot = Screenshot.query.filter_by(name=name).first()
    try:
        config = _config()
        filename = shot.filename if shot else screenshots.new_filename(name)
        screenshots.capture(url, config, os.path.join(current_app.config["SCREENSHOTS_FOLDER"], filename))
    except ScreenshotError as exc:
        return fail(str(exc), 502)
    if shot is None:
        shot = Screenshot(name=name, url=url, filename=filename)
        db.session.add(shot)
    shot.url = url
    shot.last_updated = datetime.utcnow()
    db.session.commit()
    return ok(screenshot=_dict(shot))


@bp.route("/api/screenshots/<int:screenshot_id>", methods=["PUT"])
def edit(screenshot_id):
    shot = _get(screenshot_id)
    data = body()
    name, url = (data.get("name") or shot.name).strip(), (data.get("url") or shot.url).strip()
    other = Screenshot.query.filter_by(name=name).first()
    if other and other.id != shot.id:
        return fail("Another screenshot already has that name")
    url_changed = url != shot.url
    shot.name, shot.url = name, url
    db.session.commit()
    if url_changed:
        return refresh(screenshot_id)
    return ok(screenshot=_dict(shot))


@bp.route("/api/screenshots/<int:screenshot_id>/refresh", methods=["POST"])
def refresh(screenshot_id):
    shot = _get(screenshot_id)
    try:
        screenshots.capture(shot.url, _config(), _path(shot))
    except ScreenshotError as exc:
        return fail(str(exc), 502)
    shot.last_updated = datetime.utcnow()
    db.session.commit()
    return ok(screenshot=_dict(shot))


@bp.route("/api/screenshots/<int:screenshot_id>", methods=["DELETE"])
def delete(screenshot_id):
    shot = _get(screenshot_id)
    thumbs = os.path.join(current_app.config["CACHE_FOLDER"], "screenshot-thumbs")
    stale = [os.path.join(thumbs, f) for f in os.listdir(thumbs) if f.startswith(f"{shot.id}-")] \
        if os.path.isdir(thumbs) else []
    for path in [_path(shot),
                 os.path.join(current_app.config["CACHE_FOLDER"], "screenshot-previews", f"{shot.filename}.webp"),
                 *stale]:
        if os.path.exists(path):
            os.remove(path)
    crop = db.session.get(ScreenshotCropInfo, shot.filename)
    if crop:
        db.session.delete(crop)
    ScheduleEvent.query.filter_by(filename=shot.filename).delete()
    db.session.delete(shot)
    db.session.commit()
    return ok()


@bp.route("/api/screenshots/<int:screenshot_id>/crop", methods=["PUT"])
def save_crop(screenshot_id):
    shot = _get(screenshot_id)
    if not os.path.exists(_path(shot)):
        return fail("Screenshot file is missing; refresh it first")
    width, height = imaging.image_size(_path(shot))
    box = imaging.clamp_crop(body(), width, height)
    if box is None:
        return fail("The crop area is empty or outside the screenshot")
    crop = db.session.get(ScreenshotCropInfo, shot.filename) or ScreenshotCropInfo(filename=shot.filename)
    crop.x, crop.y = box[0], box[1]
    crop.width, crop.height = box[2] - box[0], box[3] - box[1]
    crop.resolution = body().get("resolution")
    db.session.add(crop)
    db.session.commit()
    return ok(screenshot=_dict(shot))


@bp.route("/api/screenshots/<int:screenshot_id>/crop", methods=["DELETE"])
def reset_crop(screenshot_id):
    shot = _get(screenshot_id)
    crop = db.session.get(ScreenshotCropInfo, shot.filename)
    if crop:
        db.session.delete(crop)
        db.session.commit()
    return ok(screenshot=_dict(shot))


@bp.route("/api/screenshots/<int:screenshot_id>/send", methods=["POST"])
def send(screenshot_id):
    shot = _get(screenshot_id)
    device = device_from_body(body())
    try:
        send_to_device(shot.filename, device)
    except (DeviceError, ImageError) as exc:
        db.session.rollback()
        return fail(str(exc), 502)
    return ok(message=f"Sent to {device.friendly_name}")


@bp.route("/api/browserless", methods=["PUT"])
def save_browserless():
    data = body()
    address = (data.get("address") or "").strip()
    try:
        port = int(data.get("port") or 3000)
    except (TypeError, ValueError):
        return fail("The port must be a number")
    if not address:
        return fail("Enter the Browserless address")
    config = BrowserlessConfig.query.filter_by(active=True).first()
    if config is None:
        config = BrowserlessConfig(active=True)
        db.session.add(config)
    config.address, config.port, config.token = address, port, (data.get("token") or "").strip()
    db.session.commit()
    return ok(message="Browserless settings saved")
