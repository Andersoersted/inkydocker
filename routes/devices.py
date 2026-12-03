"""Displays: add, edit, remove, status and maintenance commands."""
import re

from flask import Blueprint, request

from models import Device, ScheduleEvent, db
from routes.common import body, device_dict, fail, get_device, ok
from services import devices
from services.devices import DeviceError

bp = Blueprint("devices", __name__)
RESOLUTION = re.compile(r"^\s*(\d{2,5})\s*[xX×]\s*(\d{2,5})\s*$")


def _orientation(value):
    value = (value or "landscape").strip().lower()
    if value not in ("landscape", "portrait"):
        raise DeviceError("Orientation must be landscape or portrait")
    return value


def _resolution(value):
    match = RESOLUTION.match(value or "")
    if not match:
        raise DeviceError("Resolution must look like 800x480")
    return f"{int(match.group(1))}x{int(match.group(2))}"


@bp.route("/api/devices")
def list_devices():
    return ok(devices=[device_dict(d) for d in Device.query.order_by(Device.id).all()])


@bp.route("/api/devices/probe")
def probe():
    """Fetch model and resolution from a display before it is saved."""
    try:
        return ok(info=devices.fetch_display_info(request.args.get("address", "")))
    except DeviceError as exc:
        return fail(str(exc), 502)


@bp.route("/api/devices", methods=["POST"])
def add_device():
    data = body()
    try:
        address = devices.normalize_address(data.get("address"))
        name = (data.get("name") or "").strip()
        if not name:
            raise DeviceError("Please give the display a name")
        orientation = _orientation(data.get("orientation"))
        if data.get("resolution"):
            resolution = _resolution(data["resolution"])
            display_name = (data.get("display_name") or "").strip()[:128]
            if not display_name:
                try:
                    display_name = devices.fetch_display_info(address, timeout=3)["display_name"]
                except DeviceError:
                    display_name = "Unknown model"
        else:
            info = devices.fetch_display_info(address)
            if not info["resolution"]:
                raise DeviceError("The display did not report its resolution; please enter it manually")
            resolution, display_name = info["resolution"], info["display_name"]
    except DeviceError as exc:
        return fail(str(exc))

    used = {d.color for d in Device.query.all()}
    color = next((c for c in devices.PALETTE if c not in used), devices.PALETTE[Device.query.count() % len(devices.PALETTE)])
    device = Device(friendly_name=name, address=address, orientation=orientation, resolution=resolution,
                    display_name=display_name, color=color, online=True)
    db.session.add(device)
    db.session.commit()
    return ok(device=device_dict(device))


@bp.route("/api/devices/<int:device_id>", methods=["PUT"])
def edit_device(device_id):
    device = get_device(device_id)
    data = body()
    try:
        if "name" in data:
            name = (data.get("name") or "").strip()
            if not name:
                raise DeviceError("Please give the display a name")
            device.friendly_name = name
        if "orientation" in data:
            device.orientation = _orientation(data["orientation"])
        if data.get("resolution"):
            device.resolution = _resolution(data["resolution"])
        if data.get("color") and re.match(r"^#[0-9a-fA-F]{6}$", data["color"]):
            device.color = data["color"]
        if data.get("address"):
            new_address = devices.normalize_address(data["address"])
            if new_address != device.address:
                # Schedule events reference the address; keep them attached.
                ScheduleEvent.query.filter_by(device=device.address).update({"device": new_address})
                device.address = new_address
        if data.get("refresh_info"):
            info = devices.fetch_display_info(device.address)
            if info["resolution"]:
                device.resolution = info["resolution"]
            device.display_name = info["display_name"]
            device.online = True
    except DeviceError as exc:
        db.session.rollback()
        return fail(str(exc))
    db.session.commit()
    return ok(device=device_dict(device))


@bp.route("/api/devices/<int:device_id>", methods=["DELETE"])
def delete_device(device_id):
    device = get_device(device_id)
    ScheduleEvent.query.filter_by(device=device.address).delete()
    db.session.delete(device)
    db.session.commit()
    return ok()


@bp.route("/api/devices/<int:device_id>/status")
def device_status(device_id):
    device = get_device(device_id)
    device.online = devices.is_online(device)
    db.session.commit()
    return ok(online=device.online)


@bp.route("/api/devices/status")
def all_status():
    return ok(devices=[device_dict(d) for d in Device.query.order_by(Device.id).all()])


@bp.route("/api/devices/<int:device_id>/command/<command>", methods=["POST"])
def command(device_id, command):
    device = get_device(device_id)
    try:
        devices.post_command(device, command)
    except DeviceError as exc:
        return fail(str(exc), 502)
    return ok(message="Command sent. The display will restart when it is done.")
