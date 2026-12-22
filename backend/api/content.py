"""REST API endpoints for unified content items (photos, webpages, widgets), crops, previews, and sending."""

from __future__ import annotations

import hashlib
import math
import os
import uuid
from io import BytesIO

from flask import Blueprint, current_app, jsonify, request, send_file, send_from_directory
from PIL import Image
from sqlalchemy import func
from werkzeug.utils import secure_filename

from backend.extensions import db
from backend.models import AppSettings, ContentItem, CropConfig, Device, ImmichAlbum, ImmichAsset
from backend.services.ai_tagger import ModelNotReady, tagging_queue
from backend.services.device_client import DeviceCommunicationError
from backend.services.display_pipeline import (
    comparison_frame,
    get_crop_for_device,
    refresh_content_item,
    render_preview_bytes,
    send_content_to_device,
)
from backend.services.image_processing import (
    allowed_upload,
    auto_orient_image,
    create_thumbnail,
    display_rgb,
    save_thumbnail,
)
from backend.services.managed_pi import queue_frame
from backend.services.photo_frames import DEFAULT_PROFILE, PROFILES, frame_mime, remove_frames, upright_preview
from backend.services.path_helpers import safe_file_path, thumb_path_for
from backend.services.providers import WIDGET_TYPES, capture_webpage_screenshot, render_widget
from backend.services.time_helpers import utcnow
from backend.services.url_safety import validate_external_url

content_bp = Blueprint("api_content", __name__)


def _thumb_path_for(filename: str) -> str:
    return thumb_path_for(current_app.config["THUMBNAIL_FOLDER"], filename)


@content_bp.route("/api/v1/content", methods=["GET"])
def list_content():
    kind = (request.args.get("kind") or "").strip().lower()
    album = (request.args.get("album") or "").strip()
    q = (request.args.get("q") or "").strip()
    favorite_only = (request.args.get("favorite") or "").lower() == "true"

    try:
        page = max(1, int(request.args.get("page", 1)))
        per_page = min(100, max(1, int(request.args.get("per_page", 40))))
    except ValueError:
        return jsonify({"error": "Invalid pagination parameters"}), 400

    stmt = db.select(ContentItem)
    if kind in ("photo", "webpage", "widget"):
        stmt = stmt.filter_by(kind=kind)
    elif kind == "live":
        stmt = stmt.where(ContentItem.kind.in_(("webpage", "widget")))
    if album:
        # Membership is independent of the display name and local tags.
        membership = db.select(ImmichAsset.content_id).join(ImmichAlbum).where(
            ImmichAlbum.immich_album_id == album, ImmichAlbum.enabled.is_(True)
        )
        stmt = stmt.where(ContentItem.id.in_(membership))
    if favorite_only:
        stmt = stmt.filter_by(favorite=True)
    if q:
        text = (
            ContentItem.title + " " + func.replace(func.coalesce(ContentItem.tags, ""), ", ", " ")
            + " " + func.coalesce(ContentItem.description, "")
        )
        if db.engine.dialect.name == "sqlite":
            stmt = stmt.where(func.instr(func.inky_casefold(text), q.casefold()) > 0)
        else:
            stmt = stmt.where(text.icontains(q, autoescape=True))

    total = db.session.scalar(db.select(func.count()).select_from(stmt.subquery())) or 0
    items = db.session.scalars(
        stmt.order_by(ContentItem.created_at.desc(), ContentItem.id.desc())
        .offset((page - 1) * per_page)
        .limit(per_page)
    ).all()
    return (
        jsonify(
            {
                "items": [item.to_dict() for item in items],
                "total": total,
                "page": page,
                "per_page": per_page,
            }
        ),
        200,
    )


@content_bp.route("/api/v1/content/widget-types", methods=["GET"])
def list_widget_types():
    return jsonify({"widget_types": [{"id": k, **v} for k, v in WIDGET_TYPES.items()]}), 200


@content_bp.route("/api/v1/content/upload", methods=["POST"])
def upload_photos():
    files = request.files.getlist("file")
    if not files or all(not f.filename for f in files):
        return jsonify({"error": "No files provided"}), 400

    media_folder = current_app.config["MEDIA_FOLDER"]
    created = []
    errors = []

    for file in files:
        if not file or not file.filename:
            continue
        if not allowed_upload(file.filename):
            errors.append(f"Unsupported file type: {file.filename}")
            continue

        orig_name = secure_filename(file.filename)
        base, ext_with_dot = os.path.splitext(orig_name)
        ext = ext_with_dot.lstrip(".").lower()
        unique_prefix = uuid.uuid4().hex

        try:
            with Image.open(file.stream) as raw_img:
                raw_img.load()
                oriented = auto_orient_image(raw_img)
                w, h = oriented.size
                if ext not in ("heic", "heif") and raw_img.getexif().get(274, 1) != 1:
                    # Preserve the existing upright upload contract without
                    # introducing another lossy encode before the final resize.
                    filename = f"{unique_prefix}_{base}.png"
                    filepath = os.path.join(media_folder, filename)
                    display_rgb(oriented).save(filepath, format="PNG")
                else:
                    filename = f"{unique_prefix}_{orig_name}"
                    filepath = os.path.join(media_folder, filename)
                    file.stream.seek(0)
                    file.save(filepath)

                save_thumbnail(oriented, _thumb_path_for(filename))
            item = ContentItem(
                kind="photo",
                title=base.replace("_", " ").replace("-", " ").strip() or filename,
                filename=filename,
                width=w,
                height=h,
                file_size=os.path.getsize(filepath),
            )
            db.session.add(item)
            db.session.commit()
            created.append(item.to_dict())

            if current_app.config.get("AUTO_TAG_ON_UPLOAD", True):
                tagging_queue.enqueue(item.id)
        except Exception as exc:
            db.session.rollback()
            errors.append(f"Failed uploading {file.filename}: {exc}")

    status_code = 201 if created else 400
    return jsonify({"items": created, "errors": errors}), status_code


@content_bp.route("/api/v1/content/webpage", methods=["POST"])
def create_webpage():
    data = request.get_json(silent=True) or {}
    title = (data.get("title") or "").strip()
    url = (data.get("url") or "").strip()
    if not title or not url:
        return jsonify({"error": "title and url are required"}), 400
    try:
        url = validate_external_url(url)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    settings = AppSettings.get_singleton()
    filename = f"webpage_{uuid.uuid4().hex[:10]}.jpg"
    filepath = os.path.join(current_app.config["MEDIA_FOLDER"], filename)

    try:
        capture_webpage_screenshot(
            url=url,
            browserless_url=settings.browserless_url or "",
            filepath=filepath,
            token=settings.browserless_token or "",
        )
        with Image.open(filepath) as img:
            w, h = img.size
        create_thumbnail(filepath, _thumb_path_for(filename))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 502

    item = ContentItem(
        kind="webpage",
        title=title,
        filename=filename,
        source_url=url,
        tags="webpage",
        width=w,
        height=h,
        file_size=os.path.getsize(filepath),
    )
    db.session.add(item)
    db.session.commit()
    return jsonify({"item": item.to_dict()}), 201


@content_bp.route("/api/v1/content/widget", methods=["POST"])
def create_widget():
    data = request.get_json(silent=True) or {}
    widget_type = (data.get("widget_type") or "").strip().lower()
    if widget_type not in WIDGET_TYPES:
        return jsonify({"error": f"Invalid widget_type: {widget_type!r}"}), 400

    title = (data.get("title") or WIDGET_TYPES[widget_type]["name"]).strip()
    widget_config = data.get("widget_config") or {}
    filename = f"widget_{widget_type}_{uuid.uuid4().hex[:8]}.jpg"
    filepath = os.path.join(current_app.config["MEDIA_FOLDER"], filename)

    try:
        render_widget(widget_type, widget_config, filepath, size=(800, 480))
        with Image.open(filepath) as img:
            w, h = img.size
        create_thumbnail(filepath, _thumb_path_for(filename))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    item = ContentItem(
        kind="widget",
        title=title,
        filename=filename,
        widget_type=widget_type,
        tags=f"widget, {widget_type}",
        width=w,
        height=h,
        file_size=os.path.getsize(filepath),
    )
    item.widget_config = widget_config
    db.session.add(item)
    db.session.commit()
    return jsonify({"item": item.to_dict()}), 201


@content_bp.route("/api/v1/content/<int:content_id>", methods=["GET"])
def get_content(content_id: int):
    item = db.session.get(ContentItem, content_id)
    if not item:
        return jsonify({"error": "Content not found"}), 404
    return jsonify({"item": item.to_dict()}), 200


@content_bp.route("/api/v1/content/<int:content_id>", methods=["PATCH"])
def update_content(content_id: int):
    item = db.session.get(ContentItem, content_id)
    if not item:
        return jsonify({"error": "Content not found"}), 404

    data = request.get_json(silent=True) or {}
    if "title" in data and str(data["title"]).strip():
        item.title = str(data["title"]).strip()
    if "favorite" in data:
        item.favorite = bool(data["favorite"])
    if "tags" in data:
        tags = data["tags"]
        item.tags = ", ".join(tags) if isinstance(tags, list) else str(tags)
    if "source_url" in data and item.kind == "webpage":
        try:
            item.source_url = validate_external_url(str(data["source_url"]).strip())
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
    if "widget_config" in data and item.kind == "widget":
        item.widget_config = data["widget_config"] or {}

    item.updated_at = utcnow()
    db.session.commit()
    return jsonify({"item": item.to_dict()}), 200


@content_bp.route("/api/v1/content/<int:content_id>", methods=["DELETE"])
def delete_content(content_id: int):
    item = db.session.get(ContentItem, content_id)
    if not item:
        return jsonify({"error": "Content not found"}), 404

    media_path = safe_file_path(current_app.config["MEDIA_FOLDER"], item.filename)
    thumb_path = _thumb_path_for(item.filename)
    if media_path:
        remove_frames(media_path)
    for path in (media_path, thumb_path):
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass

    db.session.delete(item)
    db.session.commit()
    return jsonify({"deleted": True}), 200


@content_bp.route("/api/v1/content/<int:content_id>/refresh", methods=["POST"])
def refresh_content(content_id: int):
    item = db.session.get(ContentItem, content_id)
    if not item:
        return jsonify({"error": "Content not found"}), 404
    if item.kind not in ("webpage", "widget"):
        return jsonify({"error": "Only webpages and widgets can be refreshed"}), 400
    try:
        refresh_content_item(item)
        return jsonify({"item": item.to_dict()}), 200
    except Exception as exc:
        return jsonify({"error": str(exc)}), 502


@content_bp.route("/api/v1/content/<int:content_id>/tag", methods=["POST"])
def tag_content(content_id: int):
    item = db.session.get(ContentItem, content_id)
    if not item:
        return jsonify({"error": "Content not found"}), 404
    try:
        result = tagging_queue.tag_content_sync(content_id)
        if result["status"] != "success":
            return jsonify({"error": result.get("message", "Tagging failed")}), 500
        return jsonify({"item": item.to_dict(), "tags": result["tags"]}), 200
    except ModelNotReady:
        status = tagging_queue.status()
        if status["model_error"]:
            return jsonify({"error": "Model preparation failed. Retry in Settings."}), 503
        if not tagging_queue.enqueue(content_id, manual=True):
            return jsonify({"error": "AI tagging is unavailable. Check Settings."}), 503
        return jsonify({"queued": True, "item": item.to_dict(), "tags": item.tag_list}), 202
    except ImportError:
        return jsonify({"error": "AI tagging dependencies are not installed."}), 503
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


def _crop_values(data, default_profile=DEFAULT_PROFILE):
    fit_mode = str(data.get("fit_mode") or "cover").strip().lower()
    if fit_mode not in ("cover", "contain"):
        raise ValueError("fit_mode must be 'cover' or 'contain'")
    profile = data.get("photo_profile", default_profile)
    if profile not in PROFILES:
        raise ValueError("Unknown photo profile")
    values = {k: float(data.get(k, 0)) for k in ("x", "y", "width", "height")}
    if not all(math.isfinite(v) and v >= 0 for v in values.values()):
        raise ValueError("Invalid crop dimensions")
    return dict(**values, fit_mode=fit_mode, photo_profile=profile,
                background_color=str(data.get("background_color") or "#ffffff"))


@content_bp.route("/api/v1/content/<int:content_id>/crop", methods=["GET", "PUT"])
def content_crop(content_id: int):
    item = db.session.get(ContentItem, content_id)
    if not item:
        return jsonify({"error": "Content not found"}), 404

    if request.method == "GET":
        device_id = request.args.get("device_id", type=int)
        crop = get_crop_for_device(content_id, device_id)
        return jsonify({"crop": crop}), 200

    data = request.get_json(silent=True) or {}
    device_id = data.get("device_id")
    if device_id is not None:
        if isinstance(device_id, bool):
            return jsonify({"error": "Invalid device_id"}), 400
        try:
            device_id = int(device_id)
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid device_id"}), 400

    crop = db.session.scalars(
        db.select(CropConfig).filter_by(content_id=content_id, device_id=device_id)
    ).first()
    try:
        values = _crop_values(data, crop.photo_profile if crop else DEFAULT_PROFILE)
    except (TypeError, ValueError, OverflowError) as exc:
        return jsonify(error=str(exc)), 400
    if not crop:
        crop = CropConfig(content_id=content_id, device_id=device_id)
        db.session.add(crop)

    for key, value in values.items():
        setattr(crop, key, value)
    crop.updated_at = utcnow()
    db.session.commit()
    return jsonify({"crop": crop.to_dict()}), 200


@content_bp.route("/api/v1/content/<int:content_id>/preview", methods=["GET", "POST"])
def preview_content(content_id: int):
    item = db.session.get(ContentItem, content_id)
    if not item:
        return jsonify({"error": "Content not found"}), 404
    device_id = request.args.get("device_id", type=int)
    device = (
        db.session.get(Device, device_id)
        if device_id
        else db.session.scalars(db.select(Device)).first()
    )
    if not device:
        device = Device(friendly_name="Default", address="localhost", resolution="800x480", orientation="landscape")

    draft = None
    if request.method == "POST":
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not device_id or device.id != device_id:
            return jsonify(error="Select a display and crop"), 400
        try:
            draft = _crop_values(data)
        except (TypeError, ValueError, OverflowError) as exc:
            return jsonify(error=str(exc)), 400
    try:
        frame = render_preview_bytes(item, device, draft)
        return current_app.response_class(frame, mimetype=frame_mime(frame), headers={"Cache-Control": "no-store"})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@content_bp.post("/api/v1/content/<int:content_id>/compare/<any(preview,send):action>")
def compare_photo(content_id: int, action: str):
    """One-off tests bypass saved settings and never change scheduled rendering."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or type(data.get("device_id")) is not int:
        return jsonify(error="Select a display."), 400
    item = db.session.get(ContentItem, content_id)
    device = db.session.get(Device, data["device_id"])
    if not item or not device:
        return jsonify(error="Photo or display not found."), 404

    sending = action == "send"
    try:
        if data.get("method") == "pimoroni":
            crop = None
            label = "Pimoroni Original"
        elif data.get("method") == "hub" and isinstance(data.get("crop"), dict):
            crop = _crop_values(data["crop"])
            label = "Hub · " + crop["photo_profile"].capitalize()
        else:
            return jsonify(error="Choose a comparison method."), 400
        frame = comparison_frame(item, device, crop, sending=sending)
    except (ValueError, TypeError, OverflowError) as exc:
        return jsonify(error=str(exc)), 400
    except OSError:
        return jsonify(error="Could not read the original photo."), 422

    # Never send a different frame if the source, orientation or settings changed.
    digest = hashlib.sha256(frame).hexdigest()
    if not sending:
        return current_app.response_class(
            upright_preview(frame, device.orientation), mimetype="image/png",
            headers={"Cache-Control": "no-store", "X-Frame-SHA256": digest},
        )
    if data.get("digest") != digest:
        return jsonify(error="The preview changed. Reopen the comparison before sending."), 409
    try:
        history = queue_frame(device, frame, label, item.id, require_idle=True)
    except ValueError as exc:
        return jsonify(error=str(exc)), 409
    return jsonify(history=history.to_dict())


@content_bp.route("/api/v1/content/<int:content_id>/send", methods=["POST"])
def send_content(content_id: int):
    item = db.session.get(ContentItem, content_id)
    if not item:
        return jsonify({"error": "Content not found"}), 404

    data = request.get_json(silent=True) or {}
    device_id = data.get("device_id")
    if not device_id or isinstance(device_id, bool):
        return jsonify({"error": "device_id is required"}), 400
    try:
        device = db.session.get(Device, int(device_id))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid device_id"}), 400
    if not device:
        return jsonify({"error": "Device not found"}), 404

    try:
        history = send_content_to_device(
            item,
            device,
            refresh_if_dynamic=bool(data.get("refresh", False)),
        )
        return jsonify({"status": history.status, "history": history.to_dict(), "device": device.to_dict()}), 200
    except DeviceCommunicationError as exc:
        return jsonify({"error": str(exc)}), 502
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@content_bp.route("/media/<filename>")
def serve_media(filename: str):
    media_folder = current_app.config["MEDIA_FOLDER"]
    filepath = safe_file_path(media_folder, filename)
    if not filepath or not os.path.exists(filepath):
        return "Not Found", 404
    # Crop Studio needs a browser-readable, upright view. Leave the local
    # original intact for full-resolution display rendering.
    if request.args.get("view") == "1" and not filename.endswith((".jpg", ".png", ".webp", ".gif")):
        with Image.open(filepath) as source:
            data = BytesIO()
            display_rgb(auto_orient_image(source)).save(data, format="JPEG", quality=95, subsampling=0)
            data.seek(0)
            return send_file(data, mimetype="image/jpeg")
    return send_from_directory(media_folder, filename)


@content_bp.route("/thumbnails/<filename>")
def serve_thumbnail(filename: str):
    media_folder = current_app.config["MEDIA_FOLDER"]
    thumb_folder = current_app.config["THUMBNAIL_FOLDER"]
    source_path = safe_file_path(media_folder, filename)
    if not source_path or not os.path.exists(source_path):
        return "Not Found", 404

    thumb_name = os.path.splitext(filename)[0] + ".webp"
    thumb_path = safe_file_path(thumb_folder, thumb_name)
    if not thumb_path:
        return "Not Found", 404

    if not os.path.exists(thumb_path) or os.path.getmtime(thumb_path) < os.path.getmtime(source_path):
        try:
            create_thumbnail(source_path, thumb_path)
        except Exception:
            return send_from_directory(media_folder, filename)

    response = send_from_directory(thumb_folder, thumb_name)
    response.headers["Cache-Control"] = "private, max-age=86400"
    return response
