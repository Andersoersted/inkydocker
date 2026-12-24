"""Unified pipeline for refreshing, previewing, and sending any ContentItem to a Device."""

from __future__ import annotations

import os
import time

from flask import current_app
from PIL import Image

from backend.extensions import db
from backend.models import AppSettings, ContentItem, CropConfig, Device, SendHistory
from backend.services.managed_pi import queue_frame
from backend.services.device_client import DeviceCommunicationError, send_image_to_device
from backend.services.image_processing import (
    create_thumbnail,
    parse_resolution,
    prepare_image_for_device,
    prepare_jpeg_for_device,
)
from backend.services.photo_frames import (
    DEFAULT_PROFILE, cached_photo, encode_frame, pimoroni_original, supports_inks, upright_preview,
)
from backend.services.path_helpers import thumb_path_for
from backend.services.providers import capture_webpage_screenshot, render_widget
from backend.services.time_helpers import utcnow


def get_crop_for_device(content_id: int, device_id: int | None) -> dict | None:
    """Look up device-specific crop config, falling back to default (device_id=None)."""
    crop = None
    if device_id is not None:
        crop = db.session.scalars(
            db.select(CropConfig).filter_by(content_id=content_id, device_id=device_id)
        ).first()
    if crop is None:
        crop = db.session.scalars(
            db.select(CropConfig).filter_by(content_id=content_id, device_id=None)
        ).first()
    return crop.to_dict() if crop else None


def _has_manual_crop(crop: dict | None) -> bool:
    return bool(
        crop and all(crop.get(k) is not None for k in ("x", "y", "width", "height"))
    )


def _webpage_capture_viewport(
    target_size: tuple[int, int] | None,
    *,
    existing_size: tuple[int, int] | None = None,
    has_crop: bool = False,
) -> tuple[int, int, int]:
    """Choose `(width, height, device_scale_factor)` for a webpage capture.

    When a manual crop box is saved, keep the existing pixel dimensions so Crop Studio
    coordinates stay aligned. Otherwise match the target display's orientation and
    aspect ratio at 2x HiDPI for crisp downscaled text.
    """
    if has_crop and existing_size and existing_size[0] > 0 and existing_size[1] > 0:
        ew, eh = existing_size
        if ew >= 1500 or eh >= 1500:
            return max(320, round(ew / 2)), max(320, round(eh / 2)), 2
        return ew, eh, 1
    if not target_size or target_size[0] <= 0 or target_size[1] <= 0:
        return 1280, 768, 2
    tw, th = target_size
    if th > tw:
        # Portrait display: use a clean tablet/mobile responsive width so pages lay out vertically.
        width = 768
        height = max(640, min(1600, round(width * th / tw)))
        return width, height, 2
    width = 1280
    height = max(480, min(1280, round(width * th / tw)))
    return width, height, 2


def refresh_content_item(
    item: ContentItem,
    target_size: tuple[int, int] | None = None,
    device_id: int | None = None,
) -> ContentItem:
    """Refresh a webpage snapshot or re-render a smart widget in place as lossless PNG."""
    media_folder = current_app.config["MEDIA_FOLDER"]
    thumb_folder = current_app.config["THUMBNAIL_FOLDER"]
    old_filename = item.filename
    stem, ext = os.path.splitext(old_filename)
    new_filename = f"{stem}.png" if item.kind in ("webpage", "widget") and ext.lower() != ".png" else old_filename
    filepath = os.path.join(media_folder, new_filename)

    if item.kind == "webpage":
        if not item.source_url:
            raise ValueError("Webpage item has no source_url")
        crop = get_crop_for_device(item.id, device_id)
        if crop is None and device_id is None:
            any_crop = db.session.scalars(
                db.select(CropConfig).filter_by(content_id=item.id)
            ).first()
            crop = any_crop.to_dict() if any_crop else None
        existing = (item.width, item.height) if item.width and item.height else None
        vp_w, vp_h, vp_scale = _webpage_capture_viewport(
            target_size, existing_size=existing, has_crop=_has_manual_crop(crop)
        )
        settings = AppSettings.get_singleton()
        capture_webpage_screenshot(
            url=item.source_url,
            browserless_url=settings.browserless_url or "",
            filepath=filepath,
            token=settings.browserless_token or "",
            width=vp_w,
            height=vp_h,
            device_scale_factor=vp_scale,
        )
    elif item.kind == "widget":
        render_widget(
            widget_type=item.widget_type or "note",
            config=item.widget_config,
            filepath=filepath,
            size=target_size or (800, 480),
        )
    else:
        return item

    with Image.open(filepath) as img:
        item.width, item.height = img.size
    item.filename = new_filename
    item.file_size = os.path.getsize(filepath)
    item.updated_at = utcnow()

    create_thumbnail(filepath, thumb_path_for(thumb_folder, new_filename))
    db.session.commit()
    if new_filename != old_filename:
        old_path = os.path.join(media_folder, old_filename)
        try:
            if os.path.isfile(old_path):
                os.remove(old_path)
        except OSError:
            pass
    return item


def _render_frame(item: ContentItem, device: Device, draft: dict | None = None, *, cache_draft=False) -> bytes:
    """Render in hardware coordinates. Cache saved settings and explicit test sends only."""
    media_path = os.path.join(current_app.config["MEDIA_FOLDER"], item.filename)
    crop = draft if draft is not None else get_crop_for_device(item.id, device.id)
    indexed = bool(item.kind == "photo" and device.pi_link and supports_inks(device))

    def render():
        if indexed:
            if crop and crop.get("photo_profile") == "pimoroni":
                return pimoroni_original(media_path, device.orientation)
            rgb = prepare_image_for_device(media_path, device.resolution, device.orientation, crop)
            return encode_frame(rgb, True, (crop or {}).get("photo_profile", DEFAULT_PROFILE))
        return prepare_jpeg_for_device(
            media_path, resolution=device.resolution, orientation=device.orientation,
            crop_info=crop, rotate_for_hardware=True, quality=95,
        )

    if item.kind == "photo" and (draft is None or cache_draft):
        return cached_photo(media_path, device, crop, indexed, render)
    return render()


def comparison_frame(item: ContentItem, device: Device, crop: dict | None, *, sending: bool) -> bytes:
    """None explicitly selects the full original, never the saved crop."""
    if item.kind != "photo" or not device.pi_link or not supports_inks(device):
        raise ValueError("Select a photo and a compatible seven-colour display.")
    draft = crop if crop is not None else {"photo_profile": "pimoroni"}
    return _render_frame(item, device, draft, cache_draft=sending)


def render_preview_bytes(item: ContentItem, device: Device, draft: dict | None = None) -> bytes:
    return upright_preview(_render_frame(item, device, draft), device.orientation)


def send_content_to_device(
    item: ContentItem,
    device: Device,
    refresh_if_dynamic: bool = False,
    *,
    immich_album_id: str | None = None,
    force: bool = True,
) -> SendHistory:
    """Optionally refresh dynamic content, crop/rotate for device, send, and record history."""
    render_started = time.monotonic()
    scheduled_start = None if force else utcnow()
    if refresh_if_dynamic and item.kind in ("webpage", "widget"):
        try:
            dev_w, dev_h = parse_resolution(device.resolution)
            target_size = (
                (dev_h, dev_w)
                if (device.orientation or "").lower() == "portrait"
                else (dev_w, dev_h)
            )
            refresh_content_item(item, target_size=target_size, device_id=device.id)
        except Exception as exc:
            current_app.logger.warning("Could not refresh %s before send: %s", item.title, exc)

    media_path = os.path.join(current_app.config["MEDIA_FOLDER"], item.filename)
    if not os.path.exists(media_path):
        raise FileNotFoundError(f"Media file not found: {item.filename}")

    image_bytes = _render_frame(item, device)

    if device.pi_link:
        return queue_frame(
            device, image_bytes, item.title, item.id, immich_album_id=immich_album_id, force=force,
            render_ms=round((time.monotonic() - render_started) * 1000),
            scheduled_start=scheduled_start,
        )

    try:
        send_kwargs: dict = {"extra_data": {"source": item.kind, "title": item.title}}
        if device.api_token:
            send_kwargs["api_token"] = device.api_token
        send_image_to_device(
            device.address,
            image_bytes,
            os.path.splitext(item.filename)[0] + ".jpg",
            **send_kwargs,
        )
    except DeviceCommunicationError as exc:
        history = SendHistory(
            content_id=item.id,
            device_id=device.id,
            status="error",
            message=str(exc),
        )
        db.session.add(history)
        db.session.commit()
        raise

    now = utcnow()
    device.last_sent_content_id = item.id
    device.last_sent_at = now
    device.last_seen_at = now
    device.online = True

    history = SendHistory(
        content_id=item.id,
        device_id=device.id,
        immich_album_id=immich_album_id,
        status="success",
        message=f"Sent {item.title} to {device.friendly_name}",
    )
    db.session.add(history)
    db.session.commit()
    return history
