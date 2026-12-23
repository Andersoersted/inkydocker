"""One calendar for the display planner. Each edit replaces a complete day atomically."""

from __future__ import annotations

from datetime import date, time, timedelta

from flask import Blueprint, jsonify, request

from backend.extensions import db
from backend.models import ContentItem, Device, ImmichAlbum, ImmichAsset, ScheduleRule
from backend.models.schedule import SchedulePlan
from backend.services.day_plan import Calendar, DAY, overlaps_advanced
from backend.services.time_helpers import now_local, parse_iso_datetime

plans_bp = Blueprint("api_plans", __name__, url_prefix="/api/v1/schedules/plan")


def _day(raw) -> date:
    if not isinstance(raw, str):
        raise ValueError("Choose a date")
    day = date.fromisoformat(raw)
    if not 1900 <= day.year <= 9998 or raw != day.isoformat():
        raise ValueError("Choose a valid date")
    return day


def _album_names(plans) -> dict[int, str]:
    """The active album behind each individually planned photo, in one query."""
    photos = {rule.content_id for plan in plans for rule in plan.rules if rule.content_id}
    if not photos:
        return {}
    rows = db.session.execute(
        db.select(ImmichAsset.content_id, ImmichAlbum.name).join(ImmichAlbum)
        .where(ImmichAsset.content_id.in_(photos), ImmichAlbum.enabled.is_(True))
        .order_by(ImmichAlbum.id.desc()))
    return {content_id: name for content_id, name in rows}


def _entry(rule: ScheduleRule, albums=None):
    thumb = rule.content.to_dict()["thumbnail_url"] if rule.content else None
    if not thumb and rule.playlist_content_ids:
        first = db.session.get(ContentItem, rule.playlist_content_ids[0])
        if first:
            thumb = first.to_dict()["thumbnail_url"]
    return {
        "start": rule.time_block["start"],
        "content_id": rule.content_id,
        "kind": rule.content.kind if rule.content else None,
        "from_album": (albums or {}).get(rule.content_id),
        "album": rule.immich_album_id,
        "photo_ids": rule.playlist_content_ids,
        "playlist_all": bool(rule.rule_type == "playlist" and not rule.immich_album_id and rule.playlist_content_ids is None),
        "playlist_tag": rule.playlist_tag,
        "playlist_favorites_only": bool(rule.playlist_favorites_only),
        "title": rule.content.title if rule.content else rule.name,
        "thumbnail": thumb,
        "minutes": rule.interval_minutes,
        "order": rule.playlist_order,
        "error": rule.last_message if rule.last_status in ("error", "waiting") else None,
    }


@plans_bp.get("/<int:device_id>")
def get_plan(device_id):
    if not db.session.get(Device, device_id):
        return jsonify(error="Display not found"), 404
    now = now_local()
    try:
        anchor = _day(request.args.get("date", now.date().isoformat()))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    first = anchor.replace(day=1)
    monday = first - DAY * first.weekday()
    calendar = Calendar(device_id)
    days = {}
    shown = {}
    for offset in range(42):
        day = monday + DAY * offset
        plan = calendar.on(day)
        days[day.isoformat()] = plan.id if plan else None
        if plan:
            shown[plan.id] = plan
    albums = _album_names(shown.values())
    plans = {plan.id: dict(id=plan.id, weekdays=plan.weekdays,
                           slots=[_entry(rule, albums) for rule in plan.rules])
             for plan in shown.values()}
    return jsonify(days=days, plans=plans, now=now.isoformat(), timezone=str(now.tzinfo))


def _clock(entry) -> str:
    if not isinstance(entry, dict) or not isinstance(entry.get("start"), str):
        raise ValueError("Choose a start time")
    start = entry["start"]
    if time.fromisoformat(start).strftime("%H:%M") != start:
        raise ValueError("Use HH:MM for the start time")
    return start


def _build(plan, day, entries):
    if not isinstance(entries, list):
        raise ValueError("Choose items for this day")
    entries = sorted(entries, key=_clock)
    if len(set(map(_clock, entries))) != len(entries):
        raise ValueError("Two items cannot start at the same time")
    for i, entry in enumerate(entries):
        clock = entry["start"]
        end = entries[i+1]["start"] if i+1 < len(entries) else "00:00"
        block = dict(first_date=plan.first_date, start=clock, end=end,
                     days=plan.weekdays or [day.weekday()])
        rule = ScheduleRule(device_id=plan.device_id, time_block=block,
                            next_run_at=f"{plan.first_date}T{clock}", refresh_before_send=True)
        album_id = entry.get("album")
        photo_ids = entry.get("photo_ids")
        playlist_all = bool(entry.get("playlist_all"))
        if album_id is not None:
            if (
                not isinstance(album_id, str)
                or not album_id
                or entry.get("content_id") is not None
                or photo_ids is not None
                or playlist_all
            ):
                raise ValueError("Choose a single photo source")
            album = db.session.scalar(db.select(ImmichAlbum).filter_by(
                immich_album_id=album_id, enabled=True))
            if not album:
                raise ValueError("Select an active Immich album")
            minutes = entry.get("minutes", 180)
            order = entry.get("order", "numeric")
            if type(minutes) is not int or not 5 <= minutes <= 1440:
                raise ValueError("Choose an interval from 5 minutes to 24 hours")
            if order not in ("numeric", "shuffle"):
                raise ValueError("Choose numeric order or shuffle")
            rule.name = album.name[:128]
            rule.immich_album_id = album_id
            rule.rule_type = "playlist"
            rule.interval_minutes = minutes
            rule.playlist_order = order
        elif photo_ids is not None or playlist_all:
            if entry.get("content_id") is not None or (photo_ids is not None and playlist_all):
                raise ValueError("Choose a single photo source")
            minutes = entry.get("minutes", 180)
            order = entry.get("order", "numeric")
            if type(minutes) is not int or not 5 <= minutes <= 1440:
                raise ValueError("Choose an interval from 5 minutes to 24 hours")
            if order not in ("numeric", "shuffle"):
                raise ValueError("Choose numeric order or shuffle")
            rule.rule_type = "playlist"
            rule.interval_minutes = minutes
            rule.playlist_order = order
            if photo_ids is not None:
                if not isinstance(photo_ids, list) or not photo_ids or any(type(i) is not int for i in photo_ids):
                    raise ValueError("Choose photos to rotate")
                found = db.session.scalars(
                    db.select(ContentItem.id).where(ContentItem.kind == "photo", ContentItem.id.in_(photo_ids))
                ).all()
                if len(found) != len(photo_ids):
                    raise ValueError("Choose distinct photos from the Library")
                rule.playlist_content_ids = photo_ids
                default_title = f"Rotation · {len(photo_ids)} {'photo' if len(photo_ids) == 1 else 'photos'}"
            else:
                tag = (str(entry.get("playlist_tag") or "")).strip() or None
                fav = bool(entry.get("playlist_favorites_only", False))
                rule.playlist_tag = tag
                rule.playlist_favorites_only = fav
                if tag:
                    default_title = f"Photos · #{tag}"
                elif fav:
                    default_title = "Favorite photos"
                else:
                    default_title = "All photos"
            custom_title = str(entry.get("title") or "").strip()
            rule.name = (custom_title or default_title)[:128]
        else:
            item_id = entry.get("content_id")
            item = db.session.get(ContentItem, item_id) if type(item_id) is int else None
            if not item:
                raise ValueError("Select an item from the library")
            minutes = entry.get("minutes")
            if minutes is not None:
                if item.kind not in ("widget", "webpage"):
                    raise ValueError("Only albums, widgets, and webpages can repeat within a day")
                if type(minutes) is not int or not 5 <= minutes <= 1440:
                    raise ValueError("Choose an interval from 5 minutes to 24 hours")
                rule.rule_type = "interval"
                rule.interval_minutes = minutes
            else:
                rule.rule_type = "daily"
            rule.name = item.title[:128]
            rule.content_id = item.id
        plan.rules.append(rule)


def _check_blocks(plan):
    legacy = db.session.scalars(db.select(ScheduleRule).filter_by(
        device_id=plan.device_id, enabled=True, plan_id=None))
    for other in legacy:
        if not other.time_block:
            continue
        for rule in plan.rules:
            if overlaps_advanced(rule, other.time_block):
                raise ValueError(f'This overlaps “{other.name}”. Edit its timing under Advanced schedules.')


def _swap_slots(current, times):
    """Keep the times in place and exchange the two sources, including album state."""
    entries = [_entry(rule) for rule in current.rules] if current else []
    by_time = {entry["start"]: entry for entry in entries}
    if (not isinstance(times, list) or len(times) != 2 or times[0] == times[1]
            or any(not isinstance(t, str) or t not in by_time for t in times)):
        raise ValueError("Choose two different items on this day")
    a, b = times
    by_time[a]["start"], by_time[b]["start"] = b, a
    return entries, {a: b, b: a}


@plans_bp.put("/<int:device_id>")
def save_plan(device_id):
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a day plan"), 400
    try:
        day = _day(data.get("date"))
        weekdays = data.get("weekdays", [])
        if not isinstance(weekdays, list) or any(type(d) is not int or d not in range(7) for d in weekdays):
            raise ValueError("Choose valid weekdays")
        # Serialize the version check with the write, including the first edit
        # of an empty day from two different browser tabs.
        if db.engine.dialect.name == "sqlite":
            db.session.connection().exec_driver_sql("BEGIN IMMEDIATE")
        if not db.session.get(Device, device_id):
            db.session.rollback()
            return jsonify(error="Display not found"), 404
        calendar = Calendar(device_id)
        current = calendar.on(day)
        if data.get("previous") != (current.id if current else None):
            db.session.rollback()
            return jsonify(error="This day changed. Reopen it before saving."), 409
        override = calendar.dates.get(day)
        if "swap" in data and (weekdays or "slots" in data or data.get("restore")):
            raise ValueError("Swap two items before changing the rest of the plan")
        if data.get("restore") is True:
            if not override:
                raise ValueError("This date already uses its usual plan")
            db.session.delete(override)
        else:
            plan = SchedulePlan(device_id=device_id, first_date=day.isoformat(), weekdays=sorted(set(weekdays)))
            entries, origins = (_swap_slots(current, data["swap"]) if "swap" in data
                                else (data.get("slots"), {}))
            _build(plan, day, entries)
            _check_blocks(plan)
            for rule in plan.rules:
                if current and rule.rule_type == "playlist":
                    start = rule.time_block["start"]
                    origin_start = origins.get(start, start)
                    old = next((
                        r for r in current.rules
                        if r.rule_type == "playlist"
                        and r.time_block["start"] == origin_start
                        and r.immich_album_id == rule.immich_album_id
                        and r.playlist_content_ids == rule.playlist_content_ids
                        and r.playlist_tag == rule.playlist_tag
                        and bool(r.playlist_favorites_only) == bool(rule.playlist_favorites_only)
                        and r.playlist_order == rule.playlist_order
                    ), None)
                    if old:
                        rule.last_playlist_content_id = old.last_playlist_content_id
                        rule.shuffle_seen = old.shuffle_seen
            db.session.add(plan)
            if override and (not weekdays or day.weekday() in weekdays):
                db.session.delete(override)
        existing = {rule for p in calendar.plans for rule in p.rules if rule.enabled}
        db.session.flush()
        # A new one-off date can move the next weekly opening in either direction.
        calendar = Calendar(device_id)
        now = now_local()
        # A change made exactly at a scheduled start must not replay that time.
        following = now + timedelta(microseconds=1)
        for p in calendar.plans:
            for rule in p.rules:
                if rule in existing:
                    due = parse_iso_datetime(rule.next_run_at)
                    if due <= now and calendar.current(rule, due, now):
                        continue  # Preserve an outstanding delivery or retry on another date edit.
                calendar.advance(rule, following)
        saved = calendar.on(day)
        saved_id = saved.id if saved else None
        db.session.commit()
    except ValueError as exc:
        db.session.rollback()
        return jsonify(error=str(exc)), 400
    return jsonify(saved=True, plan_id=saved_id)
