"""Outbound-only updates and delivery of the latest prepared framebuffer."""

from datetime import timedelta, timezone
import secrets

from PIL import Image, ImageDraw, ImageFont

from backend.extensions import db
from backend.models import SendHistory
from backend.services import pi_setup
from backend.services.image_processing import image_to_jpeg_bytes, parse_resolution
from backend.services.time_helpers import utcnow


def connected(device):
    return bool(device.last_seen_at and
                device.last_seen_at.replace(tzinfo=timezone.utc) > utcnow() - timedelta(minutes=2))


def queue_frame(device, jpeg, title, content_id=None, *, immich_album_id=None):
    link = device.pi_link
    if link.history_id:
        previous = db.session.get(SendHistory, link.history_id)
        if previous:
            previous.status = "superseded"
            previous.message = "Replaced by a newer frame before confirmation"
    record = SendHistory(content_id=content_id, device_id=device.id, status="queued",
                         message=title[:500], immich_album_id=immich_album_id)
    db.session.add(record)
    db.session.flush()
    link.history_id = record.id
    link.frame_id = secrets.token_hex(16)
    link.frame = jpeg
    db.session.commit()
    return record


def acknowledge(link):
    device = link.device
    record = db.session.get(SendHistory, link.history_id) if link.history_id else None
    if record:
        record.status = "success"
        device.last_sent_content_id = record.content_id
    device.last_sent_at = utcnow()
    link.preview = link.frame
    link.frame = link.frame_id = link.history_id = None


def schedule_update(device):
    link = device.pi_link
    current = (link.details or {}).get("revision") == pi_setup.PI_REVISION
    device.last_update_at = utcnow()
    device.last_update_status = "success" if current else "queued"
    device.last_update_message = "Already up to date" if current else "Waiting for the Pi to check in"
    if not current:
        link.maintenance = "update"


def action(device, kind):
    if kind == "update":
        schedule_update(device)
        message = device.last_update_message
    elif kind == "reboot":
        if not (device.pi_link.details or {}).get("https"):
            raise ValueError("Remote reboot requires an HTTPS hub URL.")
        if device.pi_link.maintenance:
            raise ValueError("Finish the current maintenance task first.")
        device.pi_link.maintenance = "reboot"
        message = "Reboot queued for the next check-in"
    elif kind in ("clear", "test"):
        size = parse_resolution(device.resolution)
        frame = Image.new("RGB", size[::-1] if device.orientation == "portrait" else size, "white")
        if kind == "test":
            draw = ImageDraw.Draw(frame)
            font = ImageFont.load_default(size=max(12, min(frame.size) // 15))
            draw.multiline_text((frame.width // 2, frame.height // 2),
                                f"{device.friendly_name}\n{device.resolution}\nInkyDocker",
                                anchor="mm", align="center", fill="black", font=font)
        if device.orientation == "portrait":
            frame = frame.transpose(Image.Transpose.ROTATE_90)
        queue_frame(device, image_to_jpeg_bytes(frame, quality=95), kind.title())
        message = "Display change queued"
    else:
        raise ValueError("This Pi installs security patches locally. Choose an app update instead.")
    db.session.commit()
    return message
