"""REST API endpoints for managing, discovering, and controlling e-ink display nodes."""

from __future__ import annotations

from io import BytesIO
import re
import secrets
from typing import Any

from flask import Blueprint, Response, jsonify, request, send_file
from sqlalchemy import func

from backend.extensions import db
from backend.models import AppSettings, Device, SendHistory
from backend.models.settings import generate_pairing_token
from backend.services import managed_pi, pi_setup
from backend.services.device_client import (
    DeviceCommunicationError,
    DeviceUnsupportedActionError,
    check_device_online,
    fetch_display_info,
    fetch_node_logs,
    fetch_node_metrics,
    fetch_node_preview,
    send_image_to_device,
    set_device_orientation_remote,
    trigger_node_action,
)
from backend.services.image_processing import prepare_image_for_device
from backend.services.photo_frames import encode_frame, frame_mime, supports_inks
from backend.services.node_discovery import discovery_registry, scan_mdns, scan_subnet
from backend.services.time_helpers import utcnow
from backend.services.url_safety import sanitize_image_mime

devices_bp = Blueprint("api_devices", __name__, url_prefix="/api/v1/devices")

BADGE_PALETTE = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#ec4899", "#14b8a6"]


def _pick_next_color() -> str:
    count = db.session.scalar(db.select(func.count()).select_from(Device)) or 0
    return BADGE_PALETTE[count % len(BADGE_PALETTE)]


def _apply_info_to_device(device: Device, info: dict[str, Any]) -> None:
    if info.get("display_name"):
        device.display_name = str(info["display_name"])
    if info.get("resolution"):
        device.resolution = str(info["resolution"])
    if info.get("node_id"):
        device.node_id = str(info["node_id"])
    if info.get("hostname"):
        device.hostname = str(info["hostname"])
    if info.get("node_version"):
        device.node_version = str(info["node_version"])
    if info.get("capabilities") is not None:
        device.capabilities = list(info["capabilities"])
    device.online = True
    device.last_seen_at = utcnow()


def _normalize_addr_for_match(addr: str) -> str:
    return (addr or "").strip().lower().removeprefix("http://").removeprefix("https://").rstrip("/")


def _find_existing_device(node_id: str | None, address: str | None) -> Device | None:
    if node_id:
        existing = db.session.scalars(db.select(Device).filter_by(node_id=node_id)).first()
        if existing:
            return existing
    norm_addr = _normalize_addr_for_match(address or "")
    if norm_addr:
        for dev in db.session.scalars(db.select(Device)).all():
            if _normalize_addr_for_match(dev.address) == norm_addr:
                return dev
    return None


# ---------------------------------------------------------------------------
# Setup, Discovery & Pairing
# ---------------------------------------------------------------------------


def _hub_url(override=""):
    configured = db.session.scalar(db.select(AppSettings.hub_url).limit(1)) or ""
    url = override.strip().rstrip("/") or configured.strip().rstrip("/") or request.host_url.rstrip("/")
    return pi_setup.validate_hub(url)


@devices_bp.route("/setup-info", methods=["GET"])
def get_setup_info():
    try:
        hub_url = _hub_url()
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    response = jsonify(
        hub_url=hub_url,
        env_snippet=f"INKY_HUB_URL={hub_url}\nINKY_MODE=standalone",
        install_command=pi_setup.install_command(hub_url, ""),
        inky_version=pi_setup.INKY_VERSION,
        pi_revision=pi_setup.PI_REVISION,
        pi_image={
            "name": pi_setup.IMAGE.name,
            "size": pi_setup.IMAGE.stat().st_size,
            "sha256": pi_setup.CHECKSUM.read_text().split()[0],
        } if pi_setup.IMAGE.is_file() and pi_setup.CHECKSUM.is_file() else None,
    )
    response.cache_control.no_store = True
    return response


@devices_bp.get("/setup-image/<filename>")
def download_pi_image(filename):
    # The SD card image is shared and resumable. Pairing credentials never enter it.
    if filename != pi_setup.IMAGE.name or not pi_setup.IMAGE.is_file() or not pi_setup.CHECKSUM.is_file():
        return jsonify(error="Pi image unavailable. Refresh New Pi Setup for the current release."), 404
    return send_file(pi_setup.IMAGE, as_attachment=True, conditional=True,
                     etag=pi_setup.CHECKSUM.read_text().split()[0], mimetype="application/x-xz")


@devices_bp.route("/setup-info/rotate-token", methods=["POST"])
def rotate_pairing_token():
    settings = AppSettings.get_singleton()
    settings.pairing_token = generate_pairing_token()
    db.session.commit()
    return jsonify({"pairing_token": settings.pairing_token}), 200


@devices_bp.route("/setup-bundle", methods=["POST"])
def download_setup_bundle():
    """Download a cloud-init installer, standalone shell script or pairing settings."""
    data = request.get_json(silent=True) or {}
    filenames = {"env": "inky-node.env", "firstrun": "firstrun.sh", "cloud-init": "vendor-data"}
    filename = filenames.get(str(data.get("format") or "env").strip().lower())
    if not filename:
        return jsonify(error="Choose env, firstrun or cloud-init"), 400

    try:
        url = _hub_url(str(data.get("hub_url") or ""))
        name = pi_setup.single_line(str(data.get("friendly_name") or "Inky Display").strip())
        invitation, token = managed_pi.invite(name, url)
        settings = {
            "INKY_HUB_URL": url,
            "INKY_PAIRING_TOKEN": token,
            "INKY_INSECURE_LAN": str(int(url.startswith("http:"))),
            "INKY_DISABLE_UNATTENDED_UPDATES": "true" if data.get("disable_unattended_updates", False) else "false",
            "INKY_FRIENDLY_NAME": name,
        }
        if filename == "inky-node.env":
            content = "# Pairing settings for an installed Pi\n" + "".join(
                f"{key}={value}\n" for key, value in settings.items() if value
            )
        else:
            content = pi_setup.boot_script(
                filename, settings,
                pi_setup.single_line(str(data.get("wifi_ssid") or "")),
                pi_setup.single_line(str(data.get("wifi_password") or "")),
                str(data.get("wifi_country") or "DK").strip().upper(),
            )
        db.session.commit()
    except ValueError as exc:
        db.session.rollback()
        return jsonify(error=str(exc)), 400
    return Response(
        content,
        mimetype="application/octet-stream" if filename == "vendor-data" else (
            "text/x-shellscript" if filename == "firstrun.sh" else "text/plain"
        ),
        headers={"Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store",
                 "X-Inky-Setup": invitation.id},
    )


@devices_bp.route("/announce", methods=["POST"])
def announce_node():
    """Self-registration & heartbeat endpoint for inky-node instances."""
    data = request.get_json(silent=True) or {}
    settings = AppSettings.get_singleton()

    provided_token = (
        request.headers.get("X-Pairing-Token")
        or data.get("pairing_token")
        or ""
    ).strip()
    token_valid = bool(settings.pairing_token) and secrets.compare_digest(
        provided_token.encode(), settings.pairing_token.encode()
    )

    raw_address = str(data.get("address") or "").strip()
    try:
        port = int(data.get("port", 5000))
        if not 1 <= port <= 65535:
            raise ValueError("out of range")
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid port"}), 400
    if not raw_address:
        remote_ip = (
            request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            or request.remote_addr
            or ""
        )
        if not remote_ip:
            return jsonify({"error": "Could not determine node address"}), 400
        raw_address = f"{remote_ip}:{port}" if port != 80 else remote_ip

    node_id = str(data.get("node_id") or "").strip() or None
    hostname = str(data.get("hostname") or "").strip() or None
    model = str(data.get("model") or "").strip()
    colour = str(data.get("colour") or data.get("color") or "").strip()
    if data.get("display_name"):
        display_name = str(data["display_name"]).strip()
    elif model and colour:
        display_name = f"{model} ({colour})"
    elif model:
        display_name = model
    else:
        display_name = "Inky Display"

    res_val = data.get("resolution")
    if isinstance(res_val, list) and len(res_val) == 2:
        resolution = f"{res_val[0]}x{res_val[1]}"
    elif isinstance(res_val, str) and "x" in res_val.lower():
        resolution = res_val.lower()
    else:
        resolution = "800x480"

    orient_raw = str(data.get("orientation") or "landscape").strip().lower()
    orientation = "portrait" if orient_raw in ("portrait", "vertical") else "landscape"
    node_version = str(data.get("version") or data.get("node_version") or "1.0").strip()
    capabilities = data.get("capabilities") if isinstance(data.get("capabilities"), list) else []
    api_token = str(data.get("api_token") or "").strip() or None
    friendly_name = str(data.get("friendly_name") or hostname or raw_address).strip()

    # Check if already adopted
    existing = _find_existing_device(node_id, raw_address)
    if existing and existing.pi_link:
        return jsonify(error="Use the managed check-in route"), 403
    if existing:
        existing.address = raw_address
        if node_id:
            existing.node_id = node_id
        if hostname:
            existing.hostname = hostname
        existing.display_name = display_name
        existing.resolution = resolution
        existing.node_version = node_version
        if capabilities:
            existing.capabilities = capabilities
        if api_token and token_valid:
            existing.api_token = api_token
        existing.online = True
        existing.last_seen_at = utcnow()
        db.session.commit()
        return jsonify({"status": "updated", "adopted": True, "device": existing.to_dict()}), 200

    # Auto-adopt if node presented valid pairing token and requested auto_adopt
    if bool(data.get("auto_adopt")) and token_valid:
        device = Device(
            friendly_name=friendly_name,
            address=raw_address,
            color=_pick_next_color(),
            orientation=orientation,
            display_name=display_name,
            resolution=resolution,
            online=True,
            node_id=node_id,
            hostname=hostname,
            node_version=node_version,
            api_token=api_token,
            last_seen_at=utcnow(),
        )
        if capabilities:
            device.capabilities = capabilities
        db.session.add(device)
        db.session.commit()
        discovery_registry.remove(node_id or raw_address)
        return jsonify({"status": "adopted", "adopted": True, "device": device.to_dict()}), 201

    # Otherwise add to pending discovered nodes list
    record = discovery_registry.record_node(
        {
            "node_id": node_id,
            "friendly_name": friendly_name,
            "hostname": hostname,
            "address": raw_address,
            "display_name": display_name,
            "resolution": resolution,
            "orientation": orientation,
            "node_version": node_version,
            "capabilities": capabilities,
            "api_token": api_token,
            "source": "announce",
        }
    )
    return jsonify({"status": "pending", "adopted": False, "node": record}), 202


@devices_bp.route("/discover", methods=["GET"])
def discover_nodes():
    """Return discovered/announced nodes, optionally running an active mDNS or subnet scan."""
    do_scan = (request.args.get("scan") or "").lower() in ("1", "true", "yes")
    subnet = (request.args.get("subnet") or "").strip()
    port_raw = request.args.get("port", "5000")
    try:
        port = int(port_raw)
    except ValueError:
        port = 5000

    scan_error: str | None = None
    if do_scan:
        scan_mdns(timeout=2.0)
    if subnet:
        try:
            scan_subnet(subnet, port=port, timeout=0.8)
        except ValueError as exc:
            scan_error = str(exc)

    nodes = discovery_registry.list_nodes()
    devices = db.session.scalars(db.select(Device)).all()
    by_node_id = {d.node_id: d.id for d in devices if d.node_id}
    by_addr = {_normalize_addr_for_match(d.address): d.id for d in devices}

    enriched = []
    for n in nodes:
        dev_id = (
            by_node_id.get(n.get("node_id"))
            if n.get("node_id")
            else None
        ) or by_addr.get(_normalize_addr_for_match(n.get("address", "")))
        enriched.append({**n, "adopted": dev_id is not None, "device_id": dev_id})

    payload: dict[str, Any] = {"nodes": enriched}
    if scan_error:
        payload["error"] = scan_error
    return jsonify(payload), 200


@devices_bp.route("/adopt", methods=["POST"])
def adopt_node():
    """One-click adopt a discovered or announced inky-node into InkyDocker."""
    data = request.get_json(silent=True) or {}
    key = str(data.get("key") or data.get("node_id") or data.get("address") or "").strip()
    cached = discovery_registry.get_with_token(key) if key else None

    address = str(data.get("address") or (cached or {}).get("address") or "").strip()
    if not address:
        return jsonify({"error": "address or discovery key is required"}), 400

    api_token = str(data.get("api_token") or (cached or {}).get("api_token") or "").strip() or None
    node_id = str(data.get("node_id") or (cached or {}).get("node_id") or "").strip() or None

    existing = _find_existing_device(node_id, address)
    if existing:
        discovery_registry.remove(key or address)
        return jsonify({"device": existing.to_dict(), "already_adopted": True}), 200

    # Try live probe for freshest metadata, fall back gracefully to cached discovery info
    live_info: dict[str, Any] | None = None
    try:
        live_info = fetch_display_info(address, timeout=5.0, api_token=api_token)
    except DeviceCommunicationError:
        live_info = None

    friendly_name = (
        str(data.get("friendly_name") or "").strip()
        or (cached or {}).get("friendly_name")
        or (live_info or {}).get("hostname")
        or address
    )
    orientation = (
        str(data.get("orientation") or (live_info or {}).get("orientation") or (cached or {}).get("orientation") or "landscape")
        .strip()
        .lower()
    )
    if orientation not in ("landscape", "portrait"):
        orientation = "landscape"

    device = Device(
        friendly_name=friendly_name,
        address=address,
        color=(data.get("color") or _pick_next_color()).strip(),
        orientation=orientation,
        display_name=(live_info or {}).get("display_name") or (cached or {}).get("display_name") or "Inky Display",
        resolution=(live_info or {}).get("resolution") or (cached or {}).get("resolution") or "800x480",
        online=live_info is not None or cached is not None,
        node_id=(live_info or {}).get("node_id") or node_id,
        hostname=(live_info or {}).get("hostname") or (cached or {}).get("hostname"),
        node_version=(live_info or {}).get("node_version") or (cached or {}).get("node_version") or "1.0",
        api_token=api_token,
        last_seen_at=utcnow(),
    )
    caps = (live_info or {}).get("capabilities") or (cached or {}).get("capabilities") or []
    if caps:
        device.capabilities = caps

    db.session.add(device)
    db.session.commit()
    discovery_registry.remove(key or address)
    return jsonify({"device": device.to_dict()}), 201


# ---------------------------------------------------------------------------
# Standard CRUD & Probe
# ---------------------------------------------------------------------------


@devices_bp.route("", methods=["GET"])
def list_devices():
    devices = db.session.scalars(db.select(Device).order_by(Device.id.asc())).all()
    return jsonify({"devices": [d.to_dict() for d in devices]}), 200


@devices_bp.route("/probe", methods=["GET"])
def probe_device():
    address = (request.args.get("address") or "").strip()
    api_token = (request.args.get("api_token") or request.headers.get("X-Inky-Token") or "").strip() or None
    if not address:
        return jsonify({"error": "Missing address parameter"}), 400
    try:
        info = fetch_display_info(address, timeout=5.0, api_token=api_token)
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

    api_token = (data.get("api_token") or "").strip() or None
    device = Device(
        friendly_name=friendly_name,
        address=address,
        color=(data.get("color") or _pick_next_color()).strip(),
        orientation=(data.get("orientation") or "landscape").strip().lower(),
        display_name=(data.get("display_name") or "Unknown Display").strip(),
        resolution=(data.get("resolution") or "800x480").strip(),
        online=bool(data.get("online", False)),
        node_id=(data.get("node_id") or "").strip() or None,
        hostname=(data.get("hostname") or "").strip() or None,
        node_version=(data.get("node_version") or "").strip() or None,
        api_token=api_token,
    )
    if isinstance(data.get("capabilities"), list):
        device.capabilities = data["capabilities"]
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
    if "address" in data and not device.pi_link and str(data["address"]).strip():
        device.address = str(data["address"]).strip()
    if "color" in data and str(data["color"]).strip():
        device.color = str(data["color"]).strip()
    if "resolution" in data and not device.pi_link and str(data["resolution"]).strip():
        device.resolution = str(data["resolution"]).strip()
    if "display_name" in data:
        device.display_name = str(data["display_name"] or "").strip()
    if "api_token" in data and not device.pi_link:
        token_val = str(data["api_token"] or "").strip()
        device.api_token = token_val or None
    if "auto_update_enabled" in data:
        if data["auto_update_enabled"] and device.pi_link and not (device.pi_link.details or {}).get("https"):
            return jsonify(error="Remote updates require an HTTPS hub URL."), 400
        device.auto_update_enabled = bool(data["auto_update_enabled"])
    if "auto_update_kind" in data and not device.pi_link:
        kind = str(data["auto_update_kind"]).strip().lower()
        if kind in ("app", "os", "both"):
            device.auto_update_kind = kind
    if "auto_update_day" in data:
        day = str(data["auto_update_day"]).strip().lower()
        if day in ("daily", "mon", "tue", "wed", "thu", "fri", "sat", "sun"):
            device.auto_update_day = day
    if "auto_update_time" in data:
        t_val = str(data["auto_update_time"]).strip()
        if re.match(r"^\d{2}:\d{2}$", t_val):
            device.auto_update_time = t_val
    if "orientation" in data:
        new_orientation = str(data["orientation"]).strip().lower()
        if new_orientation in ("landscape", "portrait"):
            device.orientation = new_orientation
            if data.get("sync_remote") and not device.pi_link:
                try:
                    set_device_orientation_remote(
                        device.address, new_orientation, api_token=device.api_token
                    )
                except DeviceCommunicationError:
                    pass

    db.session.commit()
    return jsonify({"device": device.to_dict()}), 200


@devices_bp.route("/<int:device_id>", methods=["DELETE"])
def delete_device(device_id: int):
    device = db.session.get(Device, device_id)
    if not device:
        return jsonify({"error": "Device not found"}), 404
    if device.pi_link:
        managed_pi.forget(device.pi_link)
    db.session.delete(device)
    db.session.commit()
    return jsonify({"deleted": True}), 200


@devices_bp.route("/<int:device_id>/test", methods=["POST"])
def test_device(device_id: int):
    device = db.session.get(Device, device_id)
    if not device:
        return jsonify({"error": "Device not found"}), 404
    if device.pi_link:
        device.online = managed_pi.connected(device)
        return jsonify(online=device.online, device=device.to_dict())
    try:
        info = fetch_display_info(device.address, timeout=5.0, api_token=device.api_token)
        _apply_info_to_device(device, info)
        online = True
    except DeviceCommunicationError:
        online = check_device_online(device.address, timeout=5.0, api_token=device.api_token)
        device.online = online
        if online:
            device.last_seen_at = utcnow()
    db.session.commit()
    return jsonify({"online": online, "device": device.to_dict()}), 200


@devices_bp.route("/<int:device_id>/history", methods=["GET"])
def device_history(device_id: int):
    device = db.session.get(Device, device_id)
    if not device:
        return jsonify({"error": "Device not found"}), 404
    rows = db.session.scalars(
        db.select(SendHistory)
        .filter_by(device_id=device_id)
        .order_by(SendHistory.sent_at.desc())
        .limit(25)
    ).all()
    return jsonify({"history": [r.to_dict() for r in rows]}), 200


# ---------------------------------------------------------------------------
# Node Control Panel Proxy Endpoints
# ---------------------------------------------------------------------------


@devices_bp.route("/<int:device_id>/status", methods=["GET"])
def node_status(device_id: int):
    """Fetch live info + metrics from a connected node in one round-trip."""
    device = db.session.get(Device, device_id)
    if not device:
        return jsonify({"error": "Device not found"}), 404

    if device.pi_link:
        device.online = managed_pi.connected(device)
        info = device.pi_link.details or {}
        metrics = managed_pi.metrics_for(device.pi_link)
        return jsonify(device=device.to_dict(), online=device.online, error=None,
                       info={**info, "available_revision": pi_setup.PI_REVISION},
                       metrics={"supported": bool(metrics), **metrics})
    info: dict[str, Any] | None = None
    metrics: dict[str, Any] = {"supported": False}
    error: str | None = None

    try:
        info = fetch_display_info(device.address, timeout=5.0, api_token=device.api_token)
        _apply_info_to_device(device, info)
        try:
            metrics = fetch_node_metrics(device.address, timeout=5.0, api_token=device.api_token)
        except DeviceCommunicationError:
            metrics = {"supported": False}
    except DeviceCommunicationError as exc:
        device.online = False
        error = str(exc)

    db.session.commit()
    return jsonify(
        {
            "online": bool(device.online),
            "device": device.to_dict(),
            "info": info,
            "metrics": metrics,
            "error": error,
        }
    ), 200


@devices_bp.route("/<int:device_id>/metrics", methods=["GET"])
def node_metrics(device_id: int):
    device = db.session.get(Device, device_id)
    if not device:
        return jsonify({"error": "Device not found"}), 404
    if device.pi_link:
        metrics = managed_pi.metrics_for(device.pi_link)
        return jsonify(metrics={"supported": bool(metrics), **metrics})
    try:
        metrics = fetch_node_metrics(device.address, timeout=5.0, api_token=device.api_token)
        return jsonify({"metrics": metrics}), 200
    except DeviceCommunicationError as exc:
        return jsonify({"error": str(exc)}), 502


@devices_bp.route("/<int:device_id>/preview", methods=["GET"])
def node_preview(device_id: int):
    device = db.session.get(Device, device_id)
    if not device:
        return jsonify({"error": "Device not found"}), 404
    if device.pi_link:
        if not device.pi_link.preview:
            return jsonify(error="No photo confirmed yet"), 404
        frame = device.pi_link.preview
        return Response(frame, mimetype=frame_mime(frame), headers={"Cache-Control": "no-store"})
    try:
        img_bytes, content_type = fetch_node_preview(
            device.address, timeout=10.0, api_token=device.api_token
        )
        return Response(
            img_bytes,
            mimetype=sanitize_image_mime(content_type, default="image/png"),
            headers={"Cache-Control": "no-store, max-age=0", "X-Content-Type-Options": "nosniff"},
        )
    except DeviceCommunicationError as exc:
        return jsonify({"error": str(exc)}), 502


@devices_bp.route("/<int:device_id>/actions/<string:action>", methods=["POST"])
def node_action(device_id: int, action: str):
    device = db.session.get(Device, device_id)
    if not device:
        return jsonify({"error": "Device not found"}), 404

    payload = request.get_json(silent=True) or {}
    try:
        if device.pi_link:
            message = managed_pi.action(device, action)
            return jsonify(ok=True, action=action, result={"message": message})
        result = trigger_node_action(
            device.address,
            action=action,
            payload=payload,
            timeout=30.0,
            api_token=device.api_token,
        )
        return jsonify({"ok": True, "action": action, "result": result}), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except DeviceUnsupportedActionError as exc:
        return jsonify({"error": str(exc), "unsupported": True}), 501
    except DeviceCommunicationError as exc:
        return jsonify({"error": str(exc)}), 502


@devices_bp.route("/<int:device_id>/logs", methods=["GET"])
def node_logs(device_id: int):
    device = db.session.get(Device, device_id)
    if not device:
        return jsonify({"error": "Device not found"}), 404
    if device.pi_link:
        return jsonify(supported=False, lines=[])
    try:
        lines = max(10, min(int(request.args.get("lines", "100")), 500))
    except ValueError:
        lines = 100
    try:
        logs = fetch_node_logs(
            device.address, lines=lines, timeout=10.0, api_token=device.api_token
        )
        return jsonify(logs), 200
    except DeviceCommunicationError as exc:
        return jsonify({"error": str(exc)}), 502


@devices_bp.route("/<int:device_id>/upload", methods=["POST"])
def quick_upload_to_node(device_id: int):
    """Quickly push a one-off image file directly to a node from its Control Panel."""
    device = db.session.get(Device, device_id)
    if not device:
        return jsonify({"error": "Device not found"}), 404

    file = request.files.get("file")
    if not file or not file.filename:
        return jsonify({"error": "No image file provided"}), 400

    try:
        raw_bytes = file.read()
        final_img = prepare_image_for_device(
            BytesIO(raw_bytes),  # type: ignore[arg-type]
            resolution=device.resolution,
            orientation=device.orientation,
            crop_info=None,
            rotate_for_hardware=True,
        )
        frame = encode_frame(final_img, bool(device.pi_link and supports_inks(device)))
        if device.pi_link:
            job = managed_pi.queue_frame(device, frame, file.filename)
            return jsonify(status="queued", device=device.to_dict(), delivery_id=job.delivery_id)
        send_image_to_device(
            device.address,
            frame,
            file.filename,
            extra_data={"source": "direct_upload", "title": file.filename},
            api_token=device.api_token,
        )
    except DeviceCommunicationError as exc:
        return jsonify({"error": str(exc)}), 502
    except Exception as exc:
        return jsonify({"error": f"Failed to process image: {exc}"}), 400

    now = utcnow()
    device.online = True
    device.last_seen_at = now
    device.last_sent_at = now
    device.last_sent_content_id = None
    history = SendHistory(
        content_id=None,
        device_id=device.id,
        status="success",
        message=f"Direct upload: {file.filename}",
    )
    db.session.add(history)
    db.session.commit()
    return jsonify({"status": "sent", "device": device.to_dict()}), 200
