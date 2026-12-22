"""REST API endpoints for schedules and photo-rotation playlists."""

from __future__ import annotations

from datetime import timedelta

from flask import Blueprint, jsonify, request

from backend.extensions import db
from backend.models import ContentItem, Device, ImmichAlbum, ScheduleRule
from backend.services.day_plan import overlaps_advanced
from backend.services.time_blocks import blocks_overlap, next_in_block, validate_block
from backend.services.scheduler_service import execute_schedule_rule
from backend.services.time_helpers import compute_next_run, first_runs_by_day, get_timezone, parse_iso_datetime

schedules_bp = Blueprint("api_schedules", __name__, url_prefix="/api/v1/schedules")

VALID_RULE_TYPES = {"once", "daily", "weekly", "monthly", "interval", "playlist"}
VALID_PLAYLIST_ORDERS = {"numeric", "shuffle"}


def _parse_int_id(value, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Invalid {label}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {label}") from exc
    if parsed <= 0:
        raise ValueError(f"Invalid {label}")
    return parsed


def _parse_playlist_order(raw, rule_type: str) -> str | None:
    if raw is None or raw == "":
        return None
    if rule_type != "playlist":
        raise ValueError("playlist_order is only valid for photo rotation rules")
    order = str(raw).strip().lower()
    if order not in VALID_PLAYLIST_ORDERS:
        raise ValueError("Choose numeric order or shuffle")
    return order


def _set_timing(rule: ScheduleRule, data: dict) -> None:
    when = parse_iso_datetime(data.get("next_run_at", rule.next_run_at))
    if rule.rule_type == "monthly":
        if "next_run_at" in data or not rule.monthly_day:
            rule.monthly_day = when.day
    else:
        rule.monthly_day = None

    if rule.rule_type in ("interval", "playlist"):
        minutes = data.get("interval_minutes", rule.interval_minutes)
        if minutes is None:
            minutes = 60
        if type(minutes) is not int or not 5 <= minutes <= 10080:
            raise ValueError("Repeat interval must be between 5 minutes and 7 days")
        rule.interval_minutes = minutes
    else:
        rule.interval_minutes = None

    block = data.get("time_block", rule.time_block)
    if block is not None:
        if rule.rule_type not in ("daily", "interval", "playlist"):
            raise ValueError("Choose a weekly time block or a standalone schedule")
        block = validate_block(block, when)
        when = next_in_block(block, when, rule.interval_minutes)
    rule.time_block = block
    rule.next_run_at = when.isoformat()


def _validate_plan(rule: ScheduleRule) -> None:
    if rule.playlist_content_ids is not None:
        ids = rule.playlist_content_ids
        if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids):
            raise ValueError("Choose photos to rotate")
        if rule.rule_type != "playlist" or rule.immich_album_id or rule.playlist_tag:
            raise ValueError("Choose one photo source")
        found = db.session.scalars(
            db.select(ContentItem.id).where(ContentItem.kind == "photo", ContentItem.id.in_(ids))
        ).all()
        if len(found) != len(ids):
            raise ValueError("Choose distinct photos from the Library")
    if rule.time_block and rule.enabled:
        existing = db.session.scalars(
            db.select(ScheduleRule).filter_by(device_id=rule.device_id, enabled=True)
        )
        for other in existing:
            if other.id == rule.id or not other.time_block:
                continue
            if (overlaps_advanced(other, rule.time_block) if other.plan_id
                    else blocks_overlap(rule.time_block, other.time_block)):
                raise ValueError(f'This block overlaps “{other.name}” on the same display.')


@schedules_bp.route("", methods=["GET"])
def list_schedules():
    rules = db.session.scalars(
        db.select(ScheduleRule).filter_by(plan_id=None).order_by(ScheduleRule.next_run_at.asc())
    ).all()
    schedules = []
    for rule in rules:
        data = rule.to_dict()
        if rule.enabled:
            data["first_runs"] = first_runs_by_day(
                parse_iso_datetime(rule.next_run_at), rule.rule_type, rule.interval_minutes, rule.time_block
            )
        schedules.append(data)
    return jsonify({"schedules": schedules, "timezone": str(get_timezone())}), 200


@schedules_bp.get("/upcoming")
def upcoming_runs():
    """Keep the library independent of playlist sizes and calendar expansion."""
    rows = db.session.execute(
        db.select(ScheduleRule.device_id, ScheduleRule.name, ScheduleRule.next_run_at)
        .where(ScheduleRule.enabled.is_(True)).order_by(ScheduleRule.id)
    )
    upcoming = {}
    for device_id, name, when in rows:
        run = parse_iso_datetime(when)
        # Compare instants even across a daylight-saving clock change.
        if device_id not in upcoming or run.timestamp() < upcoming[device_id][0].timestamp():
            upcoming[device_id] = (run, name)
    return jsonify(timezone=str(get_timezone()), runs=[
        dict(device_id=device_id, name=name, next_run_at=run.isoformat())
        for device_id, (run, name) in upcoming.items()
    ])


@schedules_bp.route("", methods=["POST"])
def create_schedule():
    data = request.get_json(silent=True) or {}
    device_id = data.get("device_id")
    rule_type = (data.get("rule_type") or "once").strip().lower()
    next_run_at = data.get("next_run_at")

    if not device_id or not next_run_at:
        return jsonify({"error": "device_id and next_run_at are required"}), 400
    if rule_type not in VALID_RULE_TYPES:
        return jsonify({"error": f"Invalid rule_type: {rule_type}"}), 400

    try:
        parsed_device_id = _parse_int_id(device_id, "device_id")
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    device = db.session.get(Device, parsed_device_id)
    if not device:
        return jsonify({"error": "Device not found"}), 404

    content_id = data.get("content_id")
    content = None
    if rule_type != "playlist":
        if not content_id:
            return jsonify({"error": "content_id is required for non-playlist schedules"}), 400
        try:
            parsed_content_id = _parse_int_id(content_id, "content_id")
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        content = db.session.get(ContentItem, parsed_content_id)
        if not content:
            return jsonify({"error": "Content item not found"}), 404

    album_id = data.get("immich_album_id")
    if album_id:
        album = db.session.scalar(
            db.select(ImmichAlbum).filter_by(immich_album_id=album_id, enabled=True)
        )
        if rule_type != "playlist" or not album:
            return jsonify({"error": "Select an active Immich subscription for photo rotation"}), 400

    if content:
        default_name = content.title
    elif album_id:
        default_name = f"{album.name} rotation"
    elif isinstance(data.get("playlist_content_ids"), list):
        default_name = f"Rotation · {len(data['playlist_content_ids'])} selected"
    else:
        default_name = "Photo rotation"

    try:
        playlist_order = _parse_playlist_order(data.get("playlist_order"), rule_type)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    rule = ScheduleRule(
        name=(data.get("name") or default_name).strip(),
        device_id=device.id,
        content_id=content.id if content else None,
        rule_type=rule_type,
        immich_album_id=album_id or None,
        playlist_content_ids=data.get("playlist_content_ids"),
        playlist_order=playlist_order,
        playlist_tag=None if album_id else (data.get("playlist_tag") or "").strip() or None,
        playlist_favorites_only=bool(data.get("playlist_favorites_only", False)),
        refresh_before_send=bool(data.get("refresh_before_send", True)),
        enabled=bool(data.get("enabled", True)),
    )
    try:
        _set_timing(rule, data)
        _validate_plan(rule)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    db.session.add(rule)
    db.session.commit()
    return jsonify({"schedule": rule.to_dict()}), 201


@schedules_bp.route("/<int:schedule_id>", methods=["PATCH"])
def update_schedule(schedule_id: int):
    rule = db.session.get(ScheduleRule, schedule_id)
    if not rule or rule.plan_id:
        return jsonify({"error": "Schedule not found"}), 404

    data = request.get_json(silent=True) or {}
    if "name" in data and str(data["name"]).strip():
        rule.name = str(data["name"]).strip()
    if "device_id" in data:
        try:
            parsed_device_id = _parse_int_id(data["device_id"], "device_id")
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        device = db.session.get(Device, parsed_device_id)
        if not device:
            return jsonify({"error": "Device not found"}), 404
        rule.device_id = device.id
    if "content_id" in data:
        if data["content_id"] is None:
            rule.content_id = None
        else:
            try:
                parsed_content_id = _parse_int_id(data["content_id"], "content_id")
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
            content = db.session.get(ContentItem, parsed_content_id)
            if not content:
                return jsonify({"error": "Content item not found"}), 404
            rule.content_id = content.id
    if "rule_type" in data:
        rt = str(data["rule_type"]).strip().lower()
        if rt not in VALID_RULE_TYPES:
            return jsonify({"error": f"Invalid rule_type: {rt}"}), 400
        rule.rule_type = rt
        if rt != "playlist":
            rule.playlist_order = None
            rule.shuffle_seen = None
    if data.keys() & {"next_run_at", "interval_minutes", "time_block", "rule_type"}:
        try:
            _set_timing(rule, data)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
    if "playlist_order" in data:
        try:
            new_order = _parse_playlist_order(data["playlist_order"], rule.rule_type)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        if new_order != rule.playlist_order:
            rule.playlist_order = new_order
            rule.shuffle_seen = None
    if "immich_album_id" in data:
        album_id = data["immich_album_id"]
        if album_id:
            album = db.session.scalar(
                db.select(ImmichAlbum).filter_by(immich_album_id=album_id, enabled=True)
            )
            if rule.rule_type != "playlist" or not album:
                return jsonify({"error": "Select an active Immich subscription for photo rotation"}), 400
            rule.immich_album_id = album_id
        else:
            rule.immich_album_id = None
    if "playlist_content_ids" in data:
        rule.playlist_content_ids = data["playlist_content_ids"]
    if "playlist_tag" in data:
        rule.playlist_tag = (data["playlist_tag"] or "").strip() or None
    if "playlist_favorites_only" in data:
        rule.playlist_favorites_only = bool(data["playlist_favorites_only"])
    if "refresh_before_send" in data:
        rule.refresh_before_send = bool(data["refresh_before_send"])
    if "enabled" in data:
        rule.enabled = bool(data["enabled"])
    try:
        if rule.enabled:
            _validate_plan(rule)
    except ValueError as exc:
        db.session.rollback()
        return jsonify({"error": str(exc)}), 400

    db.session.commit()
    return jsonify({"schedule": rule.to_dict()}), 200


@schedules_bp.route("/<int:schedule_id>", methods=["DELETE"])
def delete_schedule(schedule_id: int):
    rule = db.session.get(ScheduleRule, schedule_id)
    if not rule or rule.plan_id:
        return jsonify({"error": "Schedule not found"}), 404
    db.session.delete(rule)
    db.session.commit()
    return jsonify({"deleted": True}), 200


@schedules_bp.route("/<int:schedule_id>/run", methods=["POST"])
def run_schedule_now(schedule_id: int):
    rule = db.session.get(ScheduleRule, schedule_id)
    if not rule or rule.plan_id:
        return jsonify({"error": "Schedule not found"}), 404
    result = execute_schedule_rule(rule)
    status_code = 200 if result["status"] in ("success", "waiting") else 502
    return jsonify({**result, "schedule": rule.to_dict()}), status_code


@schedules_bp.route("/<int:schedule_id>/skip", methods=["POST"])
def skip_schedule(schedule_id: int):
    rule = db.session.get(ScheduleRule, schedule_id)
    if not rule or rule.plan_id:
        return jsonify({"error": "Schedule not found"}), 404
    if rule.rule_type == "once":
        return jsonify({"error": "Cannot skip a one-time schedule"}), 400

    dt = parse_iso_datetime(rule.next_run_at)
    if rule.rule_type == "monthly" and not rule.monthly_day:
        rule.monthly_day = dt.day
    if rule.time_block:
        next_dt = next_in_block(rule.time_block, dt + timedelta(microseconds=1), rule.interval_minutes)
    else:
        next_dt = compute_next_run(dt, rule.rule_type, rule.interval_minutes, rule.monthly_day)
    if not next_dt:
        return jsonify({"error": "Could not compute next occurrence"}), 400
    rule.next_run_at = next_dt.isoformat()
    db.session.commit()
    return jsonify({"schedule": rule.to_dict()}), 200
