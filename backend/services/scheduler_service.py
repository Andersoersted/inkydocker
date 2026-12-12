"""In-process APScheduler service for scheduled sends, playlists, and device health polling."""

from __future__ import annotations

import logging
from typing import Optional

from apscheduler.schedulers.background import BackgroundScheduler

from backend.extensions import db
from backend.models import ContentItem, Device, ScheduleRule
from backend.services.device_client import check_device_online
from backend.services.display_pipeline import send_content_to_device
from backend.services.time_helpers import compute_next_run, get_timezone, now_local, parse_iso_datetime

logger = logging.getLogger("inkydocker.scheduler")


def _pick_next_playlist_item(rule: ScheduleRule) -> Optional[ContentItem]:
    """Select the next matching ContentItem for a photo-rotation playlist rule."""
    query = ContentItem.query.filter_by(kind="photo")
    if rule.playlist_favorites_only:
        query = query.filter_by(favorite=True)
    if rule.playlist_tag:
        query = query.filter(ContentItem.tags.ilike(f"%{rule.playlist_tag.strip()}%"))

    items = query.order_by(ContentItem.id.asc()).all()
    if not items:
        return None
    if not rule.last_playlist_content_id:
        return items[0]

    ids = [item.id for item in items]
    if rule.last_playlist_content_id in ids:
        next_idx = (ids.index(rule.last_playlist_content_id) + 1) % len(items)
        return items[next_idx]
    return items[0]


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
        if not item:
            rule.last_status = "error"
            rule.last_message = "No matching photos found for playlist"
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
        send_content_to_device(item, device, refresh_if_dynamic=rule.refresh_before_send)
        rule.last_run_at = now.isoformat()
        rule.last_status = "success"
        rule.last_message = f"Sent {item.title}"
        if rule.rule_type == "playlist":
            rule.last_playlist_content_id = item.id

        try:
            base_dt = parse_iso_datetime(rule.next_run_at)
        except Exception:
            base_dt = now

        next_dt = compute_next_run(base_dt, rule.rule_type, rule.interval_minutes)
        if next_dt is None:
            rule.enabled = False
        else:
            # Ensure next_dt is strictly in the future if a server was offline
            while next_dt <= now:
                nxt = compute_next_run(next_dt, rule.rule_type, rule.interval_minutes)
                if nxt is None or nxt <= next_dt:
                    break
                next_dt = nxt
            rule.next_run_at = next_dt.isoformat()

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
        rules = ScheduleRule.query.filter_by(enabled=True).all()
        for rule in rules:
            try:
                due_dt = parse_iso_datetime(rule.next_run_at)
            except Exception:
                continue
            if due_dt <= now:
                execute_schedule_rule(rule)
                executed += 1
    return executed


def poll_devices_online(app) -> int:
    """Update online status for all registered devices."""
    changes = 0
    with app.app_context():
        devices = Device.query.all()
        for device in devices:
            online = check_device_online(device.address, timeout=4.0)
            if device.online != online:
                device.online = online
                changes += 1
        if changes:
            db.session.commit()
    return changes


class SchedulerManager:
    def __init__(self) -> None:
        self.scheduler: Optional[BackgroundScheduler] = None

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
        self.scheduler.start()
        logger.info("In-process scheduler started")


scheduler_manager = SchedulerManager()
