"""Transactional display queue. Only the authenticated gateway may dispatch work."""

from datetime import timedelta
import hashlib
import logging
import os
import secrets
from urllib.parse import urlsplit

from PIL import Image, ImageDraw, ImageFont

from backend.extensions import db
from backend.models import Device, ImmichAlbum, ImmichAsset, PiLink, SendHistory
from backend.services import pi_setup
from backend.services.image_processing import image_to_jpeg_bytes, parse_resolution
from backend.services.photo_frames import INDEXED_FORMAT, PNG, supports_inks
from backend.services.time_helpers import utcnow

MAX_FRAME = 8 * 1024 * 1024
log = logging.getLogger("inkydocker.delivery")


INVITATION_TTL = timedelta(hours=24)


def invite(name, url):
    """Create an uncommitted invitation. Only its per-setup digest is stored."""
    if not name or len(name) > 80:
        raise ValueError("Choose a display name of up to 80 characters.")
    parsed = urlsplit(pi_setup.validate_hub(url))
    allow_http = os.environ.get("INKY_ALLOW_HTTP", "").lower() == "true"
    if parsed.scheme != "https" and not allow_http:
        raise ValueError("Use HTTPS or explicitly enable HTTP on an isolated development network.")
    if not allow_http and parsed.hostname in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        raise ValueError("Use the hub’s LAN address or HTTPS domain so the Pi can reach it.")
    token = "pair_" + secrets.token_urlsafe(32)
    link = PiLink(name=name, key_hash=hashlib.sha256(token.encode()).hexdigest(),
                  details={"https": parsed.scheme == "https"})
    db.session.execute(db.delete(PiLink).where(
        PiLink.device_id.is_(None), PiLink.created_at < utcnow() - INVITATION_TTL))
    db.session.add(link)
    return link, token


def lock_queue():
    """Take SQLite's writer lock before inspecting pointers, never across I/O.

    pysqlite's default transaction mode doesn't start a transaction for SELECT.
    Callers doing album mutations may already be inside a write transaction.
    """
    conn = db.session.connection()
    if conn.dialect.name == "sqlite" and not conn.connection.driver_connection.in_transaction:
        conn.exec_driver_sql("BEGIN IMMEDIATE")


def connected(device):
    return bool(device.pi_link and device.pi_link.session_id)


def busy(device):
    link = device.pi_link
    return bool(link and (link.history_id or link.refreshing_id))


def _locked_link(device):
    lock_queue()
    db.session.flush()
    link = db.session.scalar(db.select(PiLink).filter_by(device_id=device.id)
                             .execution_options(populate_existing=True))
    if not link:
        raise ValueError("This display is no longer paired")
    db.session.refresh(device)
    return link


def _geometry(device):
    geometry = f"{device.resolution}:{device.orientation}"
    return f"{geometry}:{INDEXED_FORMAT}" if supports_inks(device) else geometry


def profile(link):
    d = link.device
    details = link.details or {}
    parts = ("v1", d.display_name, d.resolution, d.orientation, details.get("inky_version"), details.get("revision"))
    if supports_inks(d):
        parts += (INDEXED_FORMAT,)
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def _member(album_id, content_id):
    return db.session.scalar(db.select(ImmichAsset.id).join(ImmichAlbum).where(
        ImmichAlbum.enabled.is_(True), ImmichAlbum.immich_album_id == album_id,
        ImmichAsset.content_id == content_id,
    ).limit(1)) is not None


def _finish(record, status, message=None):
    record.status = status
    record.completed_at = utcnow()
    record.jpeg = None
    if message:
        record.message = message[:500]


def cancel_pending(link, record, message="Photo left the subscribed album before delivery"):
    if record and record.id == link.history_id and record.status == "queued":
        _finish(record, "superseded", message)
        link.history_id = None
        link.delivery_status = "refreshing" if link.refreshing_id else None


def _can_clear(device, album_id):
    # Re-check under the same lock as insertion. A manual send may have
    # completed or been queued while the scheduler prepared its blank frame.
    if busy(device):
        return False
    last = db.session.scalar(db.select(SendHistory).where(
        SendHistory.device_id == device.id, SendHistory.status.in_(("success", "unchanged"))
    ).order_by(SendHistory.id.desc()).limit(1))
    empty = db.session.scalar(db.select(ImmichAlbum.id).filter_by(
        immich_album_id=album_id, enabled=True, asset_count=0, last_sync_status="success"))
    return bool(last and last.immich_album_id == album_id and empty)


class ManualOverride(Exception):
    """A manual send overtook a slow scheduled render on the same display."""


def queue_frame(device, frame, title, content_id=None, *, immich_album_id=None, force=True, only_album=None,
                render_ms=None, scheduled_start=None, require_idle=False):
    if not 0 < len(frame) <= MAX_FRAME:
        raise ValueError("Prepared image exceeds the 8 MiB frame limit")
    digest = hashlib.sha256(frame).hexdigest()
    before = _geometry(device)
    link = _locked_link(device)
    if _geometry(device) != before or (frame.startswith(PNG) and not supports_inks(device)):
        raise ValueError("Display settings changed during rendering. Send again.")
    if require_idle and (link.history_id or link.refreshing_id or link.maintenance or not link.session_id):
        raise ValueError("Wait for the display to reconnect and finish its current task.")
    if scheduled_start is not None:
        # Check under the queue lock, including manual jobs already confirmed.
        latest = db.session.scalar(db.select(SendHistory.sent_at).filter_by(
            device_id=device.id, force=True).order_by(SendHistory.id.desc()).limit(1))
        if latest and latest.replace(tzinfo=None) >= scheduled_start.replace(tzinfo=None):
            raise ManualOverride()
    if only_album and not _can_clear(device, only_album):
        return None
    if immich_album_id and not _member(immich_album_id, content_id):
        raise ValueError("Photo left the subscribed album during rendering")
    if link.history_id:
        previous = db.session.get(SendHistory, link.history_id, populate_existing=True)
        cancel_pending(link, previous, "Replaced by a newer frame before dispatch")
    record = SendHistory(
        content_id=content_id, device_id=device.id, status="queued", message=title[:500],
        immich_album_id=immich_album_id, delivery_id=secrets.token_hex(16),
        digest=digest, jpeg=frame, byte_count=len(frame), force=force, profile=profile(link),
        geometry=_geometry(device),
    )
    db.session.add(record)
    db.session.flush()
    link.history_id = record.id
    link.delivery_status = "refreshing" if link.refreshing_id else "queued"
    delivery_id = record.delivery_id
    db.session.commit()
    log.info("delivery=%s event=queued render_ms=%s bytes=%s", delivery_id, render_ms, len(frame))
    return record


def _valid(link, job):
    return job.geometry == _geometry(link.device) and (
        not job.immich_album_id or _member(job.immich_album_id, job.content_id)
    )


def work(link):
    """Offer metadata only. An offer is revocable until Need or a verified match."""
    if link.refreshing_id:
        return None
    if link.history_id and link.command_status != "accepted":
        item = db.session.get(SendHistory, link.history_id)
        if _valid(link, item):
            # The frame is still usable after a compatible driver change
            # with the same geometry. It must go through the panel again.
            current = profile(link)
            force = item.force or item.profile != current or not link.confirmed_sha256
            return dict(type="offer", id=item.delivery_id, sha256=item.digest, size=item.byte_count,
                        force=force, resolution=parse_resolution(link.device.resolution), profile=current)
        # Re-read after locking. A replacement must never be cancelled by an older poll.
        lock_queue()
        db.session.refresh(link)
        if link.history_id == item.id and not _valid(link, item):
            cancel_pending(link, item, "Display profile or album membership changed")
        db.session.commit()
        return work(link)
    if link.maintenance:
        cmd = dict(type=link.maintenance, id=link.command_id)
        if link.maintenance == "update":
            cmd["manifest"] = link.command_manifest
        return cmd
    return None


def _pending(link, delivery_id):
    job = db.session.get(SendHistory, link.history_id) if link.history_id else None
    if not job or job.delivery_id != delivery_id or link.refreshing_id:
        raise ValueError("Offer is no longer current")
    if not _valid(link, job):
        cancel_pending(link, job, "Display profile or album membership changed")
        db.session.commit()
        raise ValueError("Offer cancelled")
    return job


def dispatch(link, delivery_id):
    job = _pending(link, delivery_id)
    frame = job.jpeg
    job.profile = profile(link)
    link.history_id = None
    link.refreshing_id = job.id
    link.delivery_status = job.status = "refreshing"
    db.session.commit()
    log.info("delivery=%s event=dispatched", delivery_id)
    return frame


def _confirmed(link, job, matched):
    device = link.device
    device.last_sent_content_id = job.content_id
    if not matched:
        device.last_sent_at = utcnow()
        link.preview = job.jpeg
    link.confirmed_sha256 = job.digest
    link.confirmed_profile = job.profile
    _finish(job, "unchanged" if matched else "success")
    link.delivery_status = "queued" if link.history_id else job.status


def acknowledge(link, delivery_id, sha256, *, matched=False, failed=False):
    if link.refreshing_id:
        job = db.session.get(SendHistory, link.refreshing_id)
        if job.delivery_id != delivery_id or matched:
            raise ValueError("Unexpected refresh acknowledgement")
        link.refreshing_id = None
    else:
        job = _pending(link, delivery_id)
        if not failed and (not matched or job.force or job.digest != link.confirmed_sha256
                           or job.profile != link.confirmed_profile or job.profile != profile(link)):
            raise ValueError("Expected a complete refresh")
        link.history_id = None
    if failed:
        # A partial hardware refresh may invalidate the Pi's previous receipt.
        link.confirmed_sha256 = link.confirmed_profile = None
        _finish(job, "error", "Display could not refresh this frame")
        link.delivery_status = "queued" if link.history_id else "error"
    else:
        if job.digest != sha256:
            raise ValueError("Frame digest mismatch")
        _confirmed(link, job, matched)


def reconnect(link, shown):
    """Apply a durable receipt before issuing more work to a new session."""
    if link.refreshing_id:
        job = db.session.get(SendHistory, link.refreshing_id)
        link.refreshing_id = None
        if shown == job.delivery_id:
            _confirmed(link, job, False)
        elif link.history_id or not _valid(link, job):
            _finish(job, "superseded", "Superseded while disconnected")
            link.delivery_status = "queued" if link.history_id else None
        else:
            link.history_id = job.id
            link.delivery_status = job.status = "queued"
            job.force = True  # Never skip an uncertain physical refresh.
    elif link.history_id:
        job = db.session.get(SendHistory, link.history_id)
        if (shown == job.delivery_id and not job.force and job.profile == profile(link)
                and job.profile == link.confirmed_profile and job.digest == link.confirmed_sha256
                and _valid(link, job)):
            acknowledge(link, shown, job.digest, matched=True)


def _command(link, kind):
    if link.maintenance:
        raise ValueError("Finish the current maintenance task first.")
    link.maintenance = kind
    link.command_id = secrets.token_hex(16)
    link.command_manifest = pi_setup.PI_REVISION if kind == "update" else None
    link.command_status = "queued"


def schedule_update(device):
    link = _locked_link(device)
    if not (link.details or {}).get("https"):
        device.auto_update_enabled = False
        return
    current = (link.details or {}).get("revision") == pi_setup.PI_REVISION
    if not current:
        _command(link, "update")
    device.last_update_at = utcnow()
    device.last_update_status = "success" if current else "queued"
    device.last_update_message = "Already up to date" if current else "Waiting for the Pi to connect"


def command_result(link, identity, status):
    if not identity or link.command_id != identity or status not in ("accepted", "success", "error"):
        raise ValueError("Unexpected command result")
    if not link.maintenance:
        return  # Idempotent replay of a terminal result.
    if link.maintenance == "update":
        if status == "success" and link.command_manifest != (link.details or {}).get("revision"):
            raise ValueError("Installed revision does not match the requested release")
        link.device.last_update_status = "installing" if status == "accepted" else status
        link.device.last_update_message = {
            "accepted": "Installing the tested display release",
            "success": "Display software is up to date",
            "error": "Update failed. Check the Pi logs.",
        }[status]
    link.command_status = status
    if status != "accepted":
        link.maintenance = None


def action(device, kind, *, only_album=None):
    if kind == "update":
        if not (device.pi_link.details or {}).get("https"):
            raise ValueError("Remote updates require an HTTPS hub URL.")
        schedule_update(device)
        message = device.last_update_message
    elif kind == "reboot":
        link = _locked_link(device)
        if not (link.details or {}).get("https"):
            raise ValueError("Remote reboot requires an HTTPS hub URL.")
        _command(link, "reboot")
        message = "Reboot queued"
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
            frame = frame.transpose(Image.Transpose.ROTATE_270)
        job = queue_frame(device, image_to_jpeg_bytes(frame, quality=95), kind.title(), only_album=only_album)
        message = "Display change queued" if job else "Display changed. Clear cancelled."
    else:
        raise ValueError("This Pi installs security patches locally. Choose an app update instead.")
    db.session.commit()
    return message


def _observations():
    # Gunicorn uses one threaded worker. Heartbeats never write to SQLite.
    from flask import current_app
    return current_app.extensions.setdefault("pi_observations", {})


def observe(link, metrics):
    snapshot = {
        k + "_percent": v for k, v in (metrics.items() if isinstance(metrics, dict) else [])
        if k in ("cpu", "memory", "disk") and type(v) in (float, int) and 0 <= v <= 100
    }
    cache = _observations()
    previous = cache.get(link.id)
    cache[link.id] = (link.session_id, snapshot, utcnow())
    return not previous or previous[:2] != (link.session_id, snapshot)


def metrics_for(link):
    session, snapshot, _ = _observations().get(link.id, (None, {}, None))
    return snapshot if session == link.session_id else {}


def last_seen(device):
    link = device.pi_link
    if link and link.session_id:
        session, _, seen = _observations().get(link.id, (None, {}, None))
        if session == link.session_id:
            return seen
    return device.last_seen_at


def forget(link):
    _observations().pop(link.id, None)
