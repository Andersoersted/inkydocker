"""REST API endpoints for managing e-ink display devices."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from backend.extensions import db
from backend.models import Device, SendHistory
from backend.services.device_client import (
    DeviceCommunicationError,
    check_device_online,
    fetch_display_info,
    set_device_orientation_remote,
)

devices_bp = Blueprint("api_devices", __name__, url_prefix="/api/v1/devices")


@devices_bp.route("", methods=["GET"])
def list_devices():
    devices = Device.query.order_by(Device.id.asc()).all()
    return jsonify({"devices": [d.to_dict() for d in devices]}), 200


@devices_bp.route("/probe", methods=["GET"])
def probe_device():
    address = (request.args.get("address") or "").strip()
    if not address:
        return jsonify({"error": "Missing address parameter"}), 400
    try:
        info = fetch_display_info(address, timeout=5.0)
        return jsonify({"online": True, "info": info}), 200
    except DeviceCommunicationError as exc:
        return jsonify({"online": False, "error": str(exc)}), 502


@devices_bp.route("", methods=["POST"])
def create_device():
    data = request.get_json(silent=True) or {}
    friendly_name = (data.get("friendly_name") or "").strip()
    address = (data.get("address") or "").strip()
    if not friendly_name or not address:
        return jsonify({"error": "friendly_name and address are required"}), 400

    device = Device(
        friendly_name=friendly_name,
        address=address,
        color=(data.get("color") or "#3b82f6").strip(),
        orientation=(data.get("orientation") or "landscape").strip().lower(),
        display_name=(data.get("display_name") or "Unknown Display").strip(),
        resolution=(data.get("resolution") or "800x480").strip(),
        online=bool(data.get("online", False)),
    )
    db.session.add(device)
    db.session.commit()
    return jsonify({"device": device.to_dict()}), 201


@devices_bp.route("/<int:device_id>", methods=["GET"])
def get_device(device_id: int):
    device = db.session.get(Device, device_id)
    if not device:
        return jsonify({"error": "Device not found"}), 404
    return jsonify({"device": device.to_dict()}), 200


@devices_bp.route("/<int:device_id>", methods=["PATCH"])
def update_device(device_id: int):
    device = db.session.get(Device, device_id)
    if not device:
        return jsonify({"error": "Device not found"}), 404

    data = request.get_json(silent=True) or {}
    if "friendly_name" in data and str(data["friendly_name"]).strip():
        device.friendly_name = str(data["friendly_name"]).strip()
    if "address" in data and str(data["address"]).strip():
        device.address = str(data["address"]).strip()
    if "color" in data and str(data["color"]).strip():
        device.color = str(data["color"]).strip()
    if "resolution" in data and str(data["resolution"]).strip():
        device.resolution = str(data["resolution"]).strip()
    if "display_name" in data:
        device.display_name = str(data["display_name"] or "").strip()
    if "orientation" in data:
        new_orientation = str(data["orientation"]).strip().lower()
        if new_orientation in ("landscape", "portrait"):
            device.orientation = new_orientation
            if data.get("sync_remote"):
                try:
                    set_device_orientation_remote(device.address, new_orientation)
                except DeviceCommunicationError:
                    pass

    db.session.commit()
    return jsonify({"device": device.to_dict()}), 200


@devices_bp.route("/<int:device_id>", methods=["DELETE"])
def delete_device(device_id: int):
    device = db.session.get(Device, device_id)
    if not device:
        return jsonify({"error": "Device not found"}), 404
    db.session.delete(device)
    db.session.commit()
    return jsonify({"deleted": True}), 200


@devices_bp.route("/<int:device_id>/test", methods=["POST"])
def test_device(device_id: int):
    device = db.session.get(Device, device_id)
    if not device:
        return jsonify({"error": "Device not found"}), 404
    online = check_device_online(device.address, timeout=5.0)
    device.online = online
    db.session.commit()
    return jsonify({"online": online, "device": device.to_dict()}), 200


@devices_bp.route("/<int:device_id>/history", methods=["GET"])
def device_history(device_id: int):
    device = db.session.get(Device, device_id)
    if not device:
        return jsonify({"error": "Device not found"}), 404
    rows = (
        SendHistory.query.filter_by(device_id=device_id)
        .order_by(SendHistory.sent_at.desc())
        .limit(25)
        .all()
    )
    return jsonify({"history": [r.to_dict() for r in rows]}), 200
