"""In-process APScheduler service for scheduled sends, playlists, and device health polling."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from apscheduler.schedulers.background import BackgroundScheduler

from backend.extensions import db
from backend.models import ContentItem, Device, ImmichAlbum, ImmichAsset, ScheduleRule, SendHistory
from backend.services import managed_pi
from backend.services.device_client import (
    DeviceCommunicationError,
    check_device_online,
    trigger_node_action,
)
from backend.services.display_pipeline import send_content_to_device
from backend.services.immich_sync import sync_due_immich_albums
from backend.services.time_blocks import in_same_window, next_in_block
from backend.services.time_helpers import compute_next_run, get_timezone, now_local, parse_iso_datetime

logger = logging.getLogger("inkydocker.scheduler")


def _pick_next_playlist_item(rule: ScheduleRule) -> ContentItem | None:
    """Select the next matching ContentItem for a photo-rotation playlist rule."""
    stmt = db.select(ContentItem).filter_by(kind="photo")
    if rule.playlist_favorites_only:
        stmt = stmt.filter_by(favorite=True)
    tag = (rule.playlist_tag or "").strip()
    if rule.playlist_content_ids is not None:
        stmt = stmt.where(ContentItem.id.in_(rule.playlist_content_ids))
    elif rule.immich_album_id:
        stmt = stmt.join(ImmichAsset).join(ImmichAlbum).where(
            ImmichAlbum.immich_album_id == rule.immich_album_id,
            ImmichAlbum.enabled.is_(True),
        )
        # Continue from the last ID even if that photo left the album. Only
        # load the next photo, wrapping around after the highest remaining ID.
        if rule.last_playlist_content_id is not None:
            stmt = stmt.order_by(ContentItem.id <= rule.last_playlist_content_id)
        return db.session.scalar(stmt.order_by(ContentItem.id).limit(1))
    elif tag.startswith("immich:"):
        # Older photo rotations referenced the album by name.
        stmt = stmt.join(ImmichAsset).join(ImmichAlbum).where(
            ImmichAlbum.tag_name == tag, ImmichAlbum.enabled.is_(True)
        )

    items = list(db.session.scalars(stmt.order_by(ContentItem.id.asc())).unique())
    if rule.playlist_content_ids is not None:
        by_id = {item.id: item for item in items}
        items = [by_id[i] for i in rule.playlist_content_ids if i in by_id]
    if tag and not rule.immich_album_id and not tag.startswith("immich:"):
        items = [item for item in items if any(t.casefold() == tag.casefold() for t in item.tag_list)]
    if not items:
        return None
    if not rule.last_playlist_content_id:
        return items[0]

    ids = [item.id for item in items]
    if rule.last_playlist_content_id in ids:
        next_idx = (ids.index(rule.last_playlist_content_id) + 1) % len(items)
        return items[next_idx]
    return items[0]


def _advance_rule(rule: ScheduleRule, now: datetime) -> None:
    try:
        base = parse_iso_datetime(rule.next_run_at)
    except ValueError:
        base = now
    if rule.time_block:
        if base <= now:
            rule.next_run_at = next_in_block(
                rule.time_block, now + timedelta(microseconds=1), rule.interval_minutes
            ).isoformat()
        return
    if rule.rule_type == "monthly" and not rule.monthly_day:
        rule.monthly_day = base.day
    if rule.rule_type in ("interval", "playlist"):
        step = timedelta(minutes=max(1, rule.interval_minutes or 60))
        base += step * max(0, (now - base) // step)
    while True:
        upcoming = compute_next_run(base, rule.rule_type, rule.interval_minutes, rule.monthly_day)
        if upcoming is None:
            rule.enabled = False
            break
        if upcoming > now:
            rule.next_run_at = upcoming.isoformat()
            break
        base = upcoming


def _wait_for_album(rule: ScheduleRule, device: Device, now: datetime) -> dict:
    """Wait for a refill. Only blank a confirmed empty album's own last frame."""
    album = db.session.scalar(db.select(ImmichAlbum).filter_by(
        immich_album_id=rule.immich_album_id, enabled=True
    ))
    message = "Waiting for photos in the subscribed album" if album else "Album subscription inactive"
    if album and album.last_sync_status == "success" and album.asset_count == 0:
        last = db.session.scalar(db.select(SendHistory).filter_by(
            device_id=device.id, status="success"
        ).order_by(SendHistory.id.desc()).limit(1))
        if (last and last.immich_album_id == album.immich_album_id
                and not (device.pi_link and device.pi_link.frame_id)):
            if device.pi_link:
                managed_pi.action(device, "clear")
            else:
                trigger_node_action(device.address, action="clear", api_token=device.api_token)
                device.last_sent_content_id = None
                db.session.add(SendHistory(device_id=device.id, status="success", message="Album is empty"))
            message = "Album empty. Waiting for new photos."
    rule.last_status = "waiting"
    rule.last_message = message
    rule.last_run_at = now.isoformat()
    _advance_rule(rule, now)
    db.session.commit()
    return {"status": "waiting", "message": message}


def execute_schedule_rule(rule: ScheduleRule) -> dict:
    """Execute a single ScheduleRule and advance its next_run_at timestamp."""
    device = db.session.get(Device, rule.device_id)
    if not device:
        rule.last_status = "error"
        rule.last_message = "Target device not found"
        db.session.commit()
        return {"status": "error", "message": rule.last_message}

    if rule.rule_type == "playlist":
        item = _pick_next_playlist_item(rule)
        if not item and not rule.immich_album_id:
            rule.last_status = "error"
            rule.last_message = "No matching photos found for playlist"
            rule.last_run_at = now_local().isoformat()
            db.session.commit()
            return {"status": "error", "message": rule.last_message}
    else:
        item = db.session.get(ContentItem, rule.content_id) if rule.content_id else None
        if not item:
            rule.last_status = "error"
            rule.last_message = "Scheduled content item not found"
            db.session.commit()
            return {"status": "error", "message": rule.last_message}

    now = now_local()
    try:
        if not item:
            return _wait_for_album(rule, device, now)
        source = {"immich_album_id": rule.immich_album_id} if rule.immich_album_id else {}
        send_content_to_device(item, device, refresh_if_dynamic=rule.refresh_before_send, **source)
        rule.last_run_at = now.isoformat()
        rule.last_status = "success"
        rule.last_message = f"Queued {item.title}" if device.pi_link else f"Sent {item.title}"
        if rule.rule_type == "playlist":
            rule.last_playlist_content_id = item.id

        _advance_rule(rule, now)
        db.session.commit()
        return {"status": "success", "message": rule.last_message}
    except Exception as exc:
        rule.last_run_at = now.isoformat()
        rule.last_status = "error"
        rule.last_message = str(exc)[:500]
        db.session.commit()
        return {"status": "error", "message": str(exc)}


def run_due_schedules(app) -> int:
    """Find and execute all enabled ScheduleRules whose next_run_at <= now."""
    executed = 0
    with app.app_context():
        now = now_local()
        rules = db.session.scalars(db.select(ScheduleRule).filter_by(enabled=True)).all()
        for rule in rules:
            try:
                due_dt = parse_iso_datetime(rule.next_run_at)
            except Exception:
                continue
            if due_dt > now:
                continue
            if rule.time_block and not in_same_window(rule.time_block, due_dt, now):
                # A restart or resume must not replay a block that already closed.
                due_dt = next_in_block(
                    rule.time_block, now.replace(second=0, microsecond=0), rule.interval_minutes
                )
                rule.next_run_at = due_dt.isoformat()
                db.session.commit()
            if now - due_dt > timedelta(minutes=15) and rule.last_status == "error":
                # A failed send must not retry forever or erase future occurrences.
                previous = parse_iso_datetime(rule.last_run_at) if rule.last_run_at else None
                if previous and previous >= due_dt:
                    _advance_rule(rule, now)
                    db.session.commit()
                    continue
            if due_dt <= now:
                execute_schedule_rule(rule)
                executed += 1
    return executed


WEEKDAY_CODES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def _parse_hhmm(value: str | None) -> tuple[int, int]:
    try:
        parts = (value or "03:00").strip().split(":")
        return max(0, min(23, int(parts[0]))), max(0, min(59, int(parts[1])))
    except Exception:
        return 3, 0


def run_due_node_updates(app) -> int:
    """Trigger scheduled Raspberry Pi OS / inky-node updates on devices whose window is due."""
    triggered = 0
    with app.app_context():
        now = now_local()
        tz = get_timezone()
        today_code = WEEKDAY_CODES[now.weekday()]
        devices = db.session.scalars(db.select(Device).filter_by(auto_update_enabled=True)).all()

        for device in devices:
            day_cfg = (device.auto_update_day or "sun").strip().lower()
            if day_cfg != "daily" and day_cfg != today_code:
                continue

            sched_h, sched_m = _parse_hhmm(device.auto_update_time)
            if (now.hour, now.minute) < (sched_h, sched_m):
                continue

            if device.last_update_at:
                last_dt = device.last_update_at
                if last_dt.tzinfo is None:
                    last_dt = last_dt.replace(tzinfo=timezone.utc)
                if last_dt.astimezone(tz).date() == now.date():
                    continue

            if device.pi_link:
                if not device.pi_link.maintenance and (now.hour * 60 + now.minute - sched_h * 60 - sched_m) < 15:
                    managed_pi.schedule_update(device)
                    db.session.commit()
                    triggered += 1
                continue

            kind = (device.auto_update_kind or "both").strip().lower()
            actions = (
                ["update", "system_update"]
                if kind == "both"
                else (["system_update"] if kind == "os" else ["update"])
            )
            messages = []
            status = "success"
            for action in actions:
                try:
                    res = trigger_node_action(
                        device.address,
                        action=action,
                        timeout=30.0,
                        api_token=device.api_token,
                    )
                    messages.append(f"{action}: {res.get('message', 'ok')}")
                except DeviceCommunicationError as exc:
                    status = "error"
                    messages.append(f"{action} failed: {exc}")
                    break

            device.last_update_at = now.astimezone(timezone.utc)
            device.last_update_status = status
            device.last_update_message = "; ".join(messages)[:500]
            db.session.commit()
            triggered += 1
    return triggered


def poll_devices_online(app) -> int:
    """Update online status for all registered devices."""
    changes = 0
    with app.app_context():
        devices = db.session.scalars(db.select(Device)).all()
        for device in devices:
            online = managed_pi.connected(device) if device.pi_link else check_device_online(
                device.address, timeout=4.0, api_token=device.api_token
            )
            if device.online != online:
                device.online = online
                changes += 1
        if changes:
            db.session.commit()
    return changes


class SchedulerManager:
    def __init__(self) -> None:
        self.scheduler: BackgroundScheduler | None = None

    def init_app(self, app) -> None:
        if not app.config.get("START_SCHEDULER", True):
            return
        if self.scheduler and self.scheduler.running:
            return
        self.scheduler = BackgroundScheduler(
            timezone=get_timezone(),
            job_defaults={"coalesce": True, "max_instances": 1, "misfire_grace_time": 300},
        )
        self.scheduler.add_job(
            run_due_schedules,
            "interval",
            seconds=30,
            args=[app],
            id="run_due_schedules",
            replace_existing=True,
        )
        self.scheduler.add_job(
            poll_devices_online,
            "interval",
            seconds=60,
            args=[app],
            id="poll_devices_online",
            replace_existing=True,
        )
        self.scheduler.add_job(
            run_due_node_updates,
            "interval",
            seconds=60,
            args=[app],
            id="run_due_node_updates",
            replace_existing=True,
        )
        self.scheduler.add_job(
            sync_due_immich_albums,
            "interval",
            minutes=1,
            args=[app],
            id="sync_due_immich_albums",
            replace_existing=True,
        )
        self.scheduler.start()
        logger.info("In-process scheduler started")


scheduler_manager = SchedulerManager()
