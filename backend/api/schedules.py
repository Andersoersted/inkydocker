"""REST API endpoints for schedules and photo-rotation playlists."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from backend.extensions import db
from backend.models import ContentItem, Device, ImmichAlbum, ScheduleRule
from backend.services.scheduler_service import execute_schedule_rule
from backend.services.time_helpers import compute_next_run, first_runs_by_day, parse_iso_datetime

schedules_bp = Blueprint("api_schedules", __name__, url_prefix="/api/v1/schedules")

VALID_RULE_TYPES = {"once", "daily", "weekly", "monthly", "interval", "playlist"}


@schedules_bp.route("", methods=["GET"])
def list_schedules():
    rules = db.session.scalars(
        db.select(ScheduleRule).order_by(ScheduleRule.next_run_at.asc())
    ).all()
    schedules = []
    for rule in rules:
        data = rule.to_dict()
        if rule.enabled:
            data["first_runs"] = first_runs_by_day(
                parse_iso_datetime(rule.next_run_at), rule.rule_type, rule.interval_minutes
            )
        schedules.append(data)
    return jsonify({"schedules": schedules}), 200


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

    device = db.session.get(Device, int(device_id))
    if not device:
        return jsonify({"error": "Device not found"}), 404

    content_id = data.get("content_id")
    content = None
    if rule_type != "playlist":
        if not content_id:
            return jsonify({"error": "content_id is required for non-playlist schedules"}), 400
        content = db.session.get(ContentItem, int(content_id))
        if not content:
            return jsonify({"error": "Content item not found"}), 404

    try:
        dt = parse_iso_datetime(next_run_at)
    except Exception as exc:
        return jsonify({"error": f"Invalid next_run_at: {exc}"}), 400

    album_id = data.get("immich_album_id")
    if album_id:
        album = db.session.scalar(
            db.select(ImmichAlbum).filter_by(immich_album_id=album_id, enabled=True)
        )
        if rule_type != "playlist" or not album:
            return jsonify({"error": "Select an active Immich subscription for photo rotation"}), 400

    default_name = (
        f"Photo Rotation ({device.friendly_name})"
        if rule_type == "playlist"
        else f"{content.title} → {device.friendly_name}"
    )

    rule = ScheduleRule(
        name=(data.get("name") or default_name).strip(),
        device_id=device.id,
        content_id=content.id if content else None,
        rule_type=rule_type,
        next_run_at=dt.isoformat(),
        monthly_day=dt.day if rule_type == "monthly" else None,
        interval_minutes=int(data["interval_minutes"]) if data.get("interval_minutes") else None,
        immich_album_id=album_id or None,
        playlist_tag=None if album_id else (data.get("playlist_tag") or "").strip() or None,
        playlist_favorites_only=bool(data.get("playlist_favorites_only", False)),
        refresh_before_send=bool(data.get("refresh_before_send", True)),
        enabled=bool(data.get("enabled", True)),
    )
    db.session.add(rule)
    db.session.commit()
    return jsonify({"schedule": rule.to_dict()}), 201


@schedules_bp.route("/<int:schedule_id>", methods=["PATCH"])
def update_schedule(schedule_id: int):
    rule = db.session.get(ScheduleRule, schedule_id)
    if not rule:
        return jsonify({"error": "Schedule not found"}), 404

    data = request.get_json(silent=True) or {}
    if "name" in data and str(data["name"]).strip():
        rule.name = str(data["name"]).strip()
    if "device_id" in data:
        device = db.session.get(Device, int(data["device_id"]))
        if not device:
            return jsonify({"error": "Device not found"}), 404
        rule.device_id = device.id
    if "content_id" in data:
        if data["content_id"] is None:
            rule.content_id = None
        else:
            content = db.session.get(ContentItem, int(data["content_id"]))
            if not content:
                return jsonify({"error": "Content item not found"}), 404
            rule.content_id = content.id
    if "rule_type" in data:
        rt = str(data["rule_type"]).strip().lower()
        if rt not in VALID_RULE_TYPES:
            return jsonify({"error": f"Invalid rule_type: {rt}"}), 400
        rule.rule_type = rt
    if "next_run_at" in data:
        try:
            rule.next_run_at = parse_iso_datetime(data["next_run_at"]).isoformat()
        except Exception as exc:
            return jsonify({"error": f"Invalid next_run_at: {exc}"}), 400
    if "next_run_at" in data or "rule_type" in data:
        rule.monthly_day = parse_iso_datetime(rule.next_run_at).day if rule.rule_type == "monthly" else None
    if "interval_minutes" in data:
        rule.interval_minutes = int(data["interval_minutes"]) if data["interval_minutes"] else None
    if "playlist_tag" in data:
        rule.playlist_tag = (data["playlist_tag"] or "").strip() or None
    if "playlist_favorites_only" in data:
        rule.playlist_favorites_only = bool(data["playlist_favorites_only"])
    if "refresh_before_send" in data:
        rule.refresh_before_send = bool(data["refresh_before_send"])
    if "enabled" in data:
        rule.enabled = bool(data["enabled"])

    db.session.commit()
    return jsonify({"schedule": rule.to_dict()}), 200


@schedules_bp.route("/<int:schedule_id>", methods=["DELETE"])
def delete_schedule(schedule_id: int):
    rule = db.session.get(ScheduleRule, schedule_id)
    if not rule:
        return jsonify({"error": "Schedule not found"}), 404
    db.session.delete(rule)
    db.session.commit()
    return jsonify({"deleted": True}), 200


@schedules_bp.route("/<int:schedule_id>/run", methods=["POST"])
def run_schedule_now(schedule_id: int):
    rule = db.session.get(ScheduleRule, schedule_id)
    if not rule:
        return jsonify({"error": "Schedule not found"}), 404
    result = execute_schedule_rule(rule)
    status_code = 200 if result["status"] == "success" else 502
    return jsonify({**result, "schedule": rule.to_dict()}), status_code


@schedules_bp.route("/<int:schedule_id>/skip", methods=["POST"])
def skip_schedule(schedule_id: int):
    rule = db.session.get(ScheduleRule, schedule_id)
    if not rule:
        return jsonify({"error": "Schedule not found"}), 404
    if rule.rule_type == "once":
        return jsonify({"error": "Cannot skip a one-time schedule"}), 400

    dt = parse_iso_datetime(rule.next_run_at)
    if rule.rule_type == "monthly" and not rule.monthly_day:
        rule.monthly_day = dt.day
    next_dt = compute_next_run(dt, rule.rule_type, rule.interval_minutes, rule.monthly_day)
    if not next_dt:
        return jsonify({"error": "Could not compute next occurrence"}), 400
    rule.next_run_at = next_dt.isoformat()
    db.session.commit()
    return jsonify({"schedule": rule.to_dict()}), 200
