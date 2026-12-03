"""Gallery images: files, thumbnails, metadata, crop, upload, delete, send."""
import os

from flask import Blueprint, abort, current_app, request, send_file, send_from_directory
from sqlalchemy import and_, or_

from models import CropInfo, ImageDB, ScheduleEvent, UserConfig, db
from routes.common import body, device_from_body, fail, ok
from services import imaging
from services.devices import DeviceError
from services.imaging import ImageError
from services.sending import send_to_device

bp = Blueprint("images", __name__)


def _path(filename):
    try:
        path = imaging.safe_join(current_app.config["IMAGE_FOLDER"], filename)
    except ImageError:
        abort(404)
    if not os.path.isfile(path):
        abort(404, description="Image not found")
    return path


def _record(filename):
    image = ImageDB.query.filter_by(filename=filename).first()
    if image is None:
        abort(404, description="Image not found")
    return image


def _cache_key(filename):
    return filename  # already validated by safe_join; unique per image


def _summary(image):
    return {
        "filename": image.filename,
        "tags": image.tag_list,
        "favorite": bool(image.favorite),
        "pending": image.tags is None,
    }


# --- files -------------------------------------------------------------------

@bp.route("/images/<filename>")
def original(filename):
    return send_from_directory(current_app.config["IMAGE_FOLDER"], filename, max_age=3600)


@bp.route("/thumbnail/<filename>")
def thumbnail(filename):
    path = _path(filename)
    folder = os.path.join(current_app.config["CACHE_FOLDER"], "thumbs")
    try:
        rendition = imaging.cached_rendition(path, folder, _cache_key(filename), 480)
    except Exception:
        current_app.logger.exception("Thumbnail failed for %s", filename)
        abort(500, description="Could not read this image")
    return send_file(rendition, mimetype="image/webp", max_age=86400)


@bp.route("/images/<filename>/preview")
def preview(filename):
    """Large upright rendition used by the lightbox and the crop editor."""
    path = _path(filename)
    folder = os.path.join(current_app.config["CACHE_FOLDER"], "previews")
    try:
        rendition = imaging.cached_rendition(path, folder, _cache_key(filename), 1800, quality=88)
    except Exception:
        current_app.logger.exception("Preview failed for %s", filename)
        abort(500, description="Could not read this image")
    return send_file(rendition, mimetype="image/webp", max_age=86400)


# --- API ---------------------------------------------------------------------

@bp.route("/api/images")
def list_images():
    try:
        page = max(1, int(request.args.get("page", 1)))
        per_page = min(200, max(1, int(request.args.get("per_page", 48))))
    except ValueError:
        return fail("Invalid page")
    query = ImageDB.query
    words = [w for w in request.args.get("q", "").lower().replace(",", " ").split() if w]
    if words:
        query = query.filter(and_(*[
            or_(ImageDB.tags.ilike(f"%{w}%"), ImageDB.filename.ilike(f"%{w}%")) for w in words
        ]))
    if request.args.get("favorites") in ("1", "true"):
        query = query.filter(ImageDB.favorite.is_(True))
    total = query.count()
    images = query.order_by(ImageDB.id.desc()).offset((page - 1) * per_page).limit(per_page).all()
    return ok(images=[_summary(i) for i in images], total=total, page=page,
              has_more=page * per_page < total)


@bp.route("/api/images", methods=["POST"])
def upload():
    files = [f for f in request.files.getlist("file") if f and f.filename]
    if not files:
        return fail("Choose at least one image to upload")
    folder = current_app.config["IMAGE_FOLDER"]
    tagging_enabled = bool(UserConfig.get().zero_shot_enabled)
    uploaded, errors = [], []
    for storage in files:
        try:
            name = imaging.save_upload(
                storage, folder, lambda n: ImageDB.query.filter_by(filename=n).first() is not None)
        except ImageError as exc:
            errors.append(str(exc))
            continue
        record = ImageDB(filename=name, tags=None)  # None = "tagging pending"
        db.session.add(record)
        db.session.commit()
        uploaded.append(name)
        if not (tagging_enabled and _queue_tagging(name)):
            record.tags = ""  # nothing will tag it, so don't show it as pending
            db.session.commit()
    if not uploaded:
        return fail("; ".join(errors) or "Nothing was uploaded")
    return ok(uploaded=uploaded, errors=errors)


def _queue_tagging(filename):
    try:
        from tasks import tag_image

        tag_image.delay(filename)
        return True
    except Exception:
        current_app.logger.exception("Could not queue tagging (is Redis running?)")
        return False


@bp.route("/api/images/<filename>")
def details(filename):
    image = _record(filename)
    path = _path(filename)
    width, height = imaging.image_size(path)
    crop = db.session.get(CropInfo, filename)
    return ok(
        **_summary(image),
        width=width, height=height,
        filesize=os.path.getsize(path),
        crop={"x": crop.x, "y": crop.y, "width": crop.width, "height": crop.height}
        if crop and crop.width and crop.height else None,
    )


@bp.route("/api/images/<filename>", methods=["PATCH"])
def update(filename):
    image = _record(filename)
    data = body()
    if "tags" in data:
        tags = data["tags"]
        if isinstance(tags, str):
            tags = tags.split(",")
        cleaned = []
        for tag in tags:
            tag = str(tag).strip().lower()
            if tag and tag not in cleaned:
                cleaned.append(tag)
        image.tags = ", ".join(cleaned)[:512]
    if "favorite" in data:
        image.favorite = bool(data["favorite"])
    db.session.commit()
    return ok(**_summary(image))


@bp.route("/api/images/<filename>", methods=["DELETE"])
def delete(filename):
    image = _record(filename)
    try:
        path = imaging.safe_join(current_app.config["IMAGE_FOLDER"], filename)
    except ImageError:
        abort(404)
    for p in (path,
              os.path.join(current_app.config["CACHE_FOLDER"], "thumbs", _cache_key(filename) + ".webp"),
              os.path.join(current_app.config["CACHE_FOLDER"], "previews", _cache_key(filename) + ".webp")):
        if os.path.exists(p):
            os.remove(p)
    crop = db.session.get(CropInfo, filename)
    if crop:
        db.session.delete(crop)
    ScheduleEvent.query.filter_by(filename=filename).delete()
    db.session.delete(image)
    db.session.commit()
    return ok()


@bp.route("/api/images/<filename>/crop", methods=["PUT"])
def save_crop(filename):
    _record(filename)
    width, height = imaging.image_size(_path(filename))
    box = imaging.clamp_crop(body(), width, height)
    if box is None:
        return fail("The crop area is empty or outside the image")
    crop = db.session.get(CropInfo, filename) or CropInfo(filename=filename)
    crop.x, crop.y = box[0], box[1]
    crop.width, crop.height = box[2] - box[0], box[3] - box[1]
    crop.resolution = body().get("resolution")
    db.session.add(crop)
    db.session.commit()
    return ok()


@bp.route("/api/images/<filename>/crop", methods=["DELETE"])
def reset_crop(filename):
    crop = db.session.get(CropInfo, filename)
    if crop:
        db.session.delete(crop)
        db.session.commit()
    return ok()


@bp.route("/api/images/<filename>/tag", methods=["POST"])
def retag(filename):
    image = _record(filename)
    previous = image.tags
    image.tags = None
    db.session.commit()
    if not _queue_tagging(filename):
        image.tags = previous
        db.session.commit()
        return fail("The background worker is not reachable, so tagging could not start", 503)
    return ok(**_summary(image))


@bp.route("/api/images/<filename>/send", methods=["POST"])
def send(filename):
    _record(filename)
    device = device_from_body(body())
    try:
        send_to_device(filename, device)
    except (DeviceError, ImageError) as exc:
        db.session.rollback()
        return fail(str(exc), 502)
    return ok(message=f"Sent to {device.friendly_name}")
