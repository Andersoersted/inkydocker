"""Enroll a Raspberry Pi and authorize its gateway session and work."""

import os
from datetime import timezone
import hashlib
from ipaddress import ip_address
import re
import secrets
from urllib.parse import urlsplit

from flask import Blueprint, Response, current_app, jsonify, request
from sqlalchemy.exc import IntegrityError

from backend.extensions import db
from backend.models import AppSettings, Device, PiLink
from backend.services import managed_pi, pi_setup, pi_ssh
from backend.services.photo_frames import INDEXED_FORMAT, frame_mime
from backend.services.time_helpers import utcnow

pi_bp = Blueprint("pi", __name__, url_prefix="/api/v1/pi")
PHASES = ("installing", "install_error", "rebooting", "detecting", "first_image", "display_error")


def _hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def _expired(link):
    return not link.device_id and link.created_at.replace(tzinfo=timezone.utc) < utcnow() - managed_pi.INVITATION_TTL


def _url(value):
    configured = (AppSettings.get_singleton().hub_url or "").strip()
    url = pi_setup.validate_hub((value or configured or request.host_url).strip().rstrip("/"))
    return url


@pi_bp.after_request
def no_cache(response):
    response.cache_control.no_store = True
    return response


@pi_bp.get("/defaults")
def defaults():
    return jsonify(hub_url=AppSettings.get_singleton().hub_url or "", version=pi_setup.INKY_VERSION)


@pi_bp.post("/identify")
def identify():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Enter the Pi hostname or LAN address."), 400
    try:
        with pi_ssh.connection(str(data.get("host") or "").strip()) as (_, identity):
            return jsonify(identity)
    except pi_ssh.SetupError as exc:
        return jsonify(error=str(exc)), 400


@pi_bp.post("/setup")
def setup():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Invalid setup request"), 400
    method = data.get("method")
    if method not in ("ssh", "command", "card"):
        return jsonify(error="Choose an installation method"), 400
    origin = urlsplit(request.headers.get("Origin") or request.host_url)
    if method == "ssh" and origin.scheme != "https" and origin.hostname not in ("localhost", "127.0.0.1", "::1"):
        return jsonify(error="Open the hub over HTTPS or use the copyable command."), 400
    try:
        name = pi_setup.single_line(str(data.get("name") or "").strip())
        url = _url(str(data.get("hub_url") or ""))
        link, token = managed_pi.invite(name, url)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    db.session.commit()
    response = {"id": link.id}
    if method == "command":
        response["command"] = pi_setup.install_command(url, token)
    else:
        script = pi_setup.boot_script("vendor-data" if method == "card" else "firstrun.sh", {
            "INKY_HUB_URL": url, "INKY_PAIRING_TOKEN": token, "INKY_AUTO_ADOPT": "true",
            "INKY_FRIENDLY_NAME": name, "INKY_DISABLE_UNATTENDED_UPDATES": "false",
        }, "", "", "DK")
        if method == "card":
            response["script"] = script
        else:
            try:
                pi_ssh.install(str(data.get("host") or "").strip(), str(data.get("fingerprint") or ""),
                               str(data.get("username") or "").strip(), str(data.get("password") or ""), script)
            except pi_ssh.SetupError as exc:
                db.session.delete(link)
                db.session.commit()
                return jsonify(error=str(exc)), 400
    return jsonify(response), 201


@pi_bp.get("/setup/<identity>")
def status(identity):
    link = db.session.get(PiLink, identity)
    if not link:
        return jsonify(error="This setup is no longer available. Start again."), 404
    return jsonify(phase="expired" if _expired(link) else link.phase, name=link.name,
                   device=link.device.to_dict() if link.phase == "ready" and link.device else None)


@pi_bp.delete("/setup/<identity>")
def revoke(identity):
    managed_pi.lock_queue()
    link = db.session.get(PiLink, identity)
    if link and not link.device_id:
        db.session.delete(link)
    elif link and link.phase == "connecting":
        db.session.delete(link.device)
    db.session.commit()
    return jsonify(ok=True)


def _info(link, data):
    resolution = data.get("resolution")
    if (not isinstance(resolution, list) or len(resolution) != 2 or
            not all(type(side) is int and 1 <= side <= 4096 for side in resolution)):
        raise ValueError("Invalid display dimensions")
    ip = ip_address(str(data.get("address", "")))
    if ip.is_unspecified or ip.is_multicast or "%" in str(ip):
        raise ValueError("Invalid display address")
    device = link.device
    device.address = f"[{ip}]" if ip.version == 6 else str(ip)
    device.hostname = str(data.get("hostname") or "")[:128]
    device.display_name = str(data.get("model") or "Inky")[:128]
    device.resolution = "x".join(map(str, resolution))
    device.node_version = str(data.get("version") or "")[:64]
    device.capabilities = ["managed", "preview", "metrics", "update", "clear", "test"]
    if data.get("indexed_format") == INDEXED_FORMAT and resolution == [800, 480]:
        device.capabilities = [*device.capabilities, INDEXED_FORMAT]
    device.last_seen_at = utcnow()
    link.details = {
        "https": (link.details or {}).get("https", False),
        **{field: str(data.get(field) or "")[:100] for field in ("os", "revision", "inky_version")},
    }


def _pair(link, data):
    phase = data.get("phase")
    if phase in PHASES:
        link.phase = phase
    elif phase == "ready":
        permanent_hash = str(data.get("device_hash", ""))
        if not re.fullmatch("[0-9a-f]{64}", permanent_hash):
            return jsonify(error="Missing device credential"), 400
        # The same SQLite transaction consumes the invitation and creates
        # exactly one device. The device saved its permanent key before POST.
        link.key_hash = permanent_hash
        link.device = Device(friendly_name=link.name, address="", node_id=f"pi-{link.id}",
                             auto_update_enabled=bool((link.details or {}).get("https")), auto_update_kind="app")
        link.phase = "connecting"
        _info(link, data)
    else:
        return jsonify(error="Invalid setup phase"), 400
    db.session.commit()
    return jsonify(ok=True)


@pi_bp.post("/internal/<operation>")
def gateway(operation):
    """Private Unix-socket API. No management proxy request can supply the secret."""
    request.max_content_length = 16384
    expected = os.environ.get("INKY_INTERNAL_TOKEN") or ("testing" if current_app.testing else "")
    if not expected or not secrets.compare_digest(
        expected.encode(), request.headers.get("X-Inky-Internal", "").encode()
    ):
        return jsonify(error="Not found"), 404
    key = request.headers.get("X-Inky-Key", "")
    prefix = "pair_" if operation == "pair" else "dev_"
    if not re.fullmatch(prefix + r"[A-Za-z0-9_-]{43}", key):
        return jsonify(error="Unauthorized"), 401
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Invalid message"), 400
    if operation not in ("auth", "poll", "heartbeat"):
        managed_pi.lock_queue()
    link = db.session.scalar(db.select(PiLink).filter_by(key_hash=_hash(key)))
    if not link or _expired(link) or bool(link.device_id) != (operation != "pair"):
        return jsonify(error="Unauthorized"), 401
    try:
        if operation == "pair":
            return _pair(link, data)
        if operation == "auth":
            return jsonify(device_id=link.device_id)
        if operation == "hello":
            info = data.get("info")
            if not isinstance(info, dict):
                return jsonify(error="Missing device information"), 400
            _info(link, info)
            link.session_id = secrets.token_hex(16)
            link.device.online = True
            link.phase = "ready"
            managed_pi.reconnect(link, data.get("shown"))
            # Capture this generation before commit expires ORM objects. A
            # competing hello must not lend the new token to the older socket.
            response = jsonify(session=link.session_id, device_id=link.device_id,
                               orientation=link.device.orientation)
            managed_pi.observe(link, info.get("metrics"))
            db.session.commit()
            return response
        provided_session = request.headers.get("X-Inky-Session", "")
        if not link.session_id or not secrets.compare_digest(
            link.session_id.encode(), provided_session.encode()
        ):
            return jsonify(error="Connection replaced"), 409
        if operation == "heartbeat":
            return jsonify(changed=managed_pi.observe(link, data.get("metrics")))
        if operation == "poll":
            return jsonify(work=managed_pi.work(link), orientation=link.device.orientation)
        if operation == "disconnect":
            managed_pi.forget(link)
            link.device.online = False
            link.device.last_seen_at = utcnow()
            link.session_id = None
        elif operation == "need":
            frame = managed_pi.dispatch(link, data.get("id"))
            return Response(frame, mimetype=frame_mime(frame))
        elif operation in ("ack", "failed"):
            managed_pi.acknowledge(link, data.get("id"), data.get("sha256"),
                                   matched=data.get("matched") is True, failed=operation == "failed")
        elif operation == "result":
            managed_pi.command_result(link, data.get("id"), data.get("status"))
        else:
            return jsonify(error="Unknown action"), 400
        db.session.commit()
        if operation in ("ack", "failed"):
            current_app.logger.info("delivery=%s event=%s matched=%s", data.get("id"), operation,
                                    data.get("matched") is True)
        return jsonify(ok=True)
    except IntegrityError:
        db.session.rollback()
        return jsonify(error="Already paired"), 409
    except ValueError as exc:
        db.session.rollback()
        return jsonify(error=str(exc)), 400 if operation in ("pair", "hello") else 409
