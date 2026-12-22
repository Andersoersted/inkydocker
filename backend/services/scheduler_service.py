"""Wake each queue at its next deadline or when committed changes move it."""

from __future__ import annotations

import logging
import random
import re
from datetime import datetime, timedelta, timezone

from threading import Event, Thread

from backend.extensions import db
from backend.models import ContentItem, Device, ImmichAlbum, ImmichAsset, ScheduleRule, SendHistory
from backend.services import managed_pi
from backend.services.day_plan import Calendar
from backend.services.device_client import (
    DeviceCommunicationError,
    check_device_online,
    trigger_node_action,
)
from backend.services.display_pipeline import send_content_to_device
from backend.services.immich_sync import get_immich_settings, sync_due_immich_albums
from backend.services.time_blocks import in_same_window, next_in_block
from backend.services.time_helpers import compute_next_run, get_timezone, now_local, parse_iso_datetime

logger = logging.getLogger("inkydocker.scheduler")


def _pick_shuffle_id(rule: ScheduleRule, ids: list[int]) -> int:
    """Cycle through all available photo IDs without repeating until the full set is shown."""
    pool = set(ids)
    last = rule.last_playlist_content_id
    remaining = pool.difference(rule.shuffle_seen or [])
    if not remaining:
        remaining = pool - {last} or pool
    return random.choice(sorted(remaining))


def _ordered_album(rule: ScheduleRule, stmt) -> ContentItem | None:
    # Stored filenames are generated. Sort the Immich originals, including
    # numbered names like IMG_2 and IMG_10, and resolve ties by stable local ID.
    rows = db.session.execute(stmt.with_only_columns(
        ContentItem.id, ImmichAsset.original_filename, ContentItem.title,
        maintain_column_froms=True,
    )).all()
    if not rows:
        return None
    last = rule.last_playlist_content_id
    if rule.playlist_order == "shuffle":
        chosen = _pick_shuffle_id(rule, [row.id for row in rows])
    else:
        def by_name(row):
            name = (row.original_filename or row.title).casefold()
            return [int(s) if i % 2 else s for i, s in enumerate(re.split(r"(\d+)", name))], row.id

        ids = [row.id for row in sorted(rows, key=by_name)]
        chosen = ids[(ids.index(last) + 1) % len(ids)] if last in ids else ids[0]
    return db.session.get(ContentItem, chosen)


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
        if rule.playlist_order:
            return _ordered_album(rule, stmt)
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

    if rule.playlist_content_ids is None and not tag and rule.playlist_order != "shuffle":
        if rule.last_playlist_content_id is not None:
            stmt = stmt.order_by(ContentItem.id <= rule.last_playlist_content_id)
        return db.session.scalar(stmt.order_by(ContentItem.id).limit(1))
    items = list(db.session.scalars(stmt.order_by(ContentItem.id.asc())).unique())
    if rule.playlist_content_ids is not None:
        by_id = {item.id: item for item in items}
        items = [by_id[i] for i in rule.playlist_content_ids if i in by_id]
    if tag and not rule.immich_album_id and not tag.startswith("immich:"):
        items = [item for item in items if any(t.casefold() == tag.casefold() for t in item.tag_list)]
    if not items:
        return None
    if rule.playlist_order == "shuffle":
        chosen_id = _pick_shuffle_id(rule, [item.id for item in items])
        return next(item for item in items if item.id == chosen_id)
    if not rule.last_playlist_content_id:
        return items[0]

    ids = [item.id for item in items]
    if rule.last_playlist_content_id in ids:
        next_idx = (ids.index(rule.last_playlist_content_id) + 1) % len(items)
        return items[next_idx]
    return items[0]


def _advance_rule(rule: ScheduleRule, now: datetime) -> None:
    if rule.plan_id:
        Calendar(rule.device_id).advance(rule, now + timedelta(microseconds=1))
        return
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
        if base.tzinfo is not None:
            now_utc = now.astimezone(timezone.utc)
            base_utc = base.astimezone(timezone.utc)
            base = (base_utc + step * max(0, (now_utc - base_utc) // step)).astimezone(base.tzinfo)
        else:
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
            device_id=device.id
        ).where(SendHistory.status.in_(("success", "unchanged"))).order_by(SendHistory.id.desc()).limit(1))
        if (last and last.immich_album_id == album.immich_album_id
                and not managed_pi.busy(device)):
            if device.pi_link:
                managed_pi.action(device, "clear", only_album=rule.immich_album_id)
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
        rule.last_run_at = now_local().isoformat()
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
            rule.last_run_at = now_local().isoformat()
            rule.last_message = "Scheduled content item not found"
            db.session.commit()
            return {"status": "error", "message": rule.last_message}

    now = now_local()
    try:
        if not item:
            return _wait_for_album(rule, device, now)
        source = {"immich_album_id": rule.immich_album_id} if rule.immich_album_id else {}
        if device.pi_link:
            source["force"] = False
        send_content_to_device(item, device, refresh_if_dynamic=rule.refresh_before_send, **source)
        rule.last_run_at = now.isoformat()
        rule.last_status = "success"
        rule.last_message = f"Queued {item.title}" if device.pi_link else f"Sent {item.title}"
        if rule.rule_type == "playlist":
            rule.last_playlist_content_id = item.id
            if rule.playlist_order == "shuffle":
                seen = rule.shuffle_seen or []
                rule.shuffle_seen = [item.id] if item.id in seen else [*seen, item.id]

        _advance_rule(rule, now)
        db.session.commit()
        return {"status": "success", "message": rule.last_message}
    except managed_pi.ManualOverride:
        rule.last_run_at = now.isoformat()
        rule.last_status = "waiting"
        rule.last_message = "Skipped this turn because a manual send arrived during rendering."
        _advance_rule(rule, now)
        db.session.commit()
        return {"status": "waiting", "message": rule.last_message}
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
            if rule.last_status == "error" and rule.last_run_at:
                # Another rule can wake the scheduler during this rule's backoff.
                if now < parse_iso_datetime(rule.last_run_at) + timedelta(seconds=30):
                    continue
            if rule.plan_id:
                calendar = Calendar(rule.device_id)
                if not calendar.current(rule, due_dt, now):
                    calendar.advance(rule, now.replace(second=0, microsecond=0))
                    db.session.commit()
                    if not rule.enabled:
                        continue
                    due_dt = parse_iso_datetime(rule.next_run_at)
            elif rule.time_block and not in_same_window(rule.time_block, due_dt, now):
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
                if not (device.pi_link.details or {}).get("https"):
                    continue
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
        devices = db.session.scalars(db.select(Device).where(~Device.pi_link.has())).all()
        for device in devices:
            online = check_device_online(
                device.address, timeout=4.0, api_token=device.api_token
            )
            if device.online != online:
                device.online = online
                changes += 1
        if changes:
            db.session.commit()
    return changes


def _next_schedule(now):
    rows = db.session.execute(db.select(ScheduleRule.next_run_at, ScheduleRule.last_status,
                                       ScheduleRule.last_run_at).where(ScheduleRule.enabled.is_(True)))
    for due, state, last in rows:
        try:
            when = parse_iso_datetime(due)
            if state == "error" and last:
                when = max(when, parse_iso_datetime(last) + timedelta(seconds=30))
            yield when.timestamp() - now.timestamp()
        except ValueError:
            continue


def _next_update(now):
    for device in db.session.scalars(db.select(Device).filter_by(auto_update_enabled=True)):
        if device.pi_link and not (device.pi_link.details or {}).get("https"):
            continue
        day = (device.auto_update_day or "sun").lower()
        hour, minute = _parse_hhmm(device.auto_update_time)
        slot = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        last = device.last_update_at
        if last and last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        for offset in range(8):
            due = slot + timedelta(days=offset)
            if day not in ("daily", WEEKDAY_CODES[due.weekday()]):
                continue
            if last and last.astimezone(now.tzinfo).date() >= due.date():
                continue
            if device.pi_link and now >= due + timedelta(minutes=15):
                continue
            yield due.timestamp() - now.timestamp()
            break


def _next_sync(now):
    url, key, _, minutes = get_immich_settings()
    if not url or not key or minutes <= 0:
        return
    for last in db.session.scalars(db.select(ImmichAlbum.last_synced_at).filter_by(enabled=True)):
        if not last:
            yield 0
        else:
            yield last.replace(tzinfo=timezone.utc).timestamp() + 60 * minutes - now.timestamp()


def _next_probe(now):
    # Managed displays are represented by their actual live socket.
    if db.session.scalar(db.select(Device.id).where(~Device.pi_link.has()).limit(1)):
        yield 0


class Deadlines:
    """One sleeping thread per kind of work. Slow imports cannot block a send."""

    def __init__(self, app):
        self.app = app
        self.stop = Event()
        self.jobs = [
            ({"schedules"}, _next_schedule, run_due_schedules, 1),
            ({"devices"}, _next_update, run_due_node_updates, 60),
            ({"devices"}, _next_probe, poll_devices_online, 60),
            ({"immich", "ai-status"}, _next_sync, sync_due_immich_albums, 60),
        ]
        self.events = [Event() for _ in self.jobs]

    def start(self):
        for wake, (_, deadline, run, floor) in zip(self.events, self.jobs):
            Thread(target=self._loop, args=(wake, deadline, run, floor),
                   name=run.__name__, daemon=True).start()

    def changed(self, topics):
        for wake, (relevant, *_) in zip(self.events, self.jobs):
            if relevant & topics:
                wake.set()

    def close(self):
        self.stop.set()
        for wake in self.events:
            wake.set()

    def _loop(self, wake, deadline, run, floor):
        import time

        next_allowed = 0
        while not self.stop.is_set():
            wake.clear()
            try:
                with self.app.app_context():
                    delay = min(deadline(now_local()), default=None)
                if self.stop.is_set():
                    break
                if delay is None:
                    wake.wait()
                    continue
                delay = max(delay, next_allowed - time.monotonic())
                if delay > 0:
                    wake.wait(min(delay, 3600))  # also recover from clock corrections
                    continue
                run(self.app)
                next_allowed = time.monotonic() + floor
            except Exception:
                logger.exception("Failed to process %s", run.__name__)
                self.stop.wait(30)


def start_scheduler(app):
    if app.config.get("START_SCHEDULER", True):
        deadlines = Deadlines(app)
        app.extensions["inky_deadlines"] = deadlines
        deadlines.start()
