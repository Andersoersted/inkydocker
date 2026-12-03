"""Helpers shared by the route modules."""
from flask import abort, jsonify, request, url_for

from models import Device, Screenshot, db


def ok(**data):
    return jsonify(ok=True, **data)


def fail(message, status=400):
    return jsonify(ok=False, error=message), status


def body():
    return request.get_json(silent=True) or {}


def get_device(device_id):
    device = db.session.get(Device, device_id)
    if device is None:
        abort(404, description="Display not found")
    return device


def device_from_body(data):
    try:
        return get_device(int(data.get("device_id")))
    except (TypeError, ValueError):
        abort(400, description="Choose a display first")


def picture_urls(filename, screenshot=None):
    """Thumbnail and full-size URLs for a gallery image or screenshot filename."""
    if not filename:
        return None
    if screenshot is None:
        screenshot = Screenshot.query.filter_by(filename=filename).first()
    if screenshot is not None:
        version = int(screenshot.last_updated.timestamp()) if screenshot.last_updated else 0
        return {
            "kind": "screenshot",
            "thumb": url_for("screenshots.thumbnail", screenshot_id=screenshot.id, v=version),
            "full": url_for("screenshots.preview", screenshot_id=screenshot.id, v=version),
            "name": screenshot.name,
        }
    return {
        "kind": "image",
        "thumb": url_for("images.thumbnail", filename=filename),
        "full": url_for("images.preview", filename=filename),
        "name": filename,
    }


def device_dict(device):
    view = device.view_size
    return {
        "id": device.id,
        "name": device.friendly_name,
        "address": device.address,
        "url": device.url,
        "display_name": device.display_name,
        "resolution": device.resolution,
        "orientation": (device.orientation or "landscape").lower(),
        "view_width": view[0] if view else None,
        "view_height": view[1] if view else None,
        "color": device.color,
        "online": bool(device.online),
        "last_sent": device.last_sent,
        "current": picture_urls(device.last_sent),
    }
