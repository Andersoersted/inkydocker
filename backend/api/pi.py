"""Pair one Raspberry Pi, then accept only its own authenticated check-ins."""

import base64
from datetime import timedelta, timezone
import hashlib
from ipaddress import ip_address
import re
import secrets
from urllib.parse import urlsplit

from flask import Blueprint, jsonify, request
from sqlalchemy.exc import IntegrityError

from backend.extensions import db
from backend.models import AppSettings, Device, PiLink
from backend.services import managed_pi, pi_setup, pi_ssh
from backend.services.time_helpers import utcnow

pi_bp = Blueprint("pi", __name__, url_prefix="/api/v1/pi")
LIFETIME = timedelta(hours=24)
PHASES = ("installing", "install_error", "rebooting", "detecting", "first_image", "display_error")


def _hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def _expired(link):
    return not link.device_id and link.created_at.replace(tzinfo=timezone.utc) < utcnow() - LIFETIME


def _url(value):
    configured = (AppSettings.get_singleton().hub_url or "").strip()
    url = pi_setup.validate_hub((value or configured or request.host_url).strip().rstrip("/"))
    host = urlsplit(url).hostname
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        raise ValueError("Use the hub’s LAN address or HTTPS domain so the Pi can reach it.")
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
    data = request.get_json()
    try:
        with pi_ssh.connection(str(data.get("host") or "").strip()) as (_, identity):
            return jsonify(identity)
    except pi_ssh.SetupError as exc:
        return jsonify(error=str(exc)), 400


@pi_bp.post("/setup")
def setup():
    data = request.get_json()
    method = data.get("method")
    if method not in ("ssh", "command", "card"):
        return jsonify(error="Choose an installation method"), 400
    origin = urlsplit(request.headers.get("Origin") or request.host_url)
    if method == "ssh" and origin.scheme != "https" and origin.hostname not in ("localhost", "127.0.0.1", "::1"):
        return jsonify(error="Open the hub over HTTPS or use the copyable command."), 400
    try:
        name = pi_setup.single_line(str(data.get("name") or "").strip())
        if not name or len(name) > 80:
            raise ValueError("Choose a display name of up to 80 characters.")
        url = _url(str(data.get("hub_url") or ""))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    token = "pair_" + secrets.token_urlsafe(32)
    link = PiLink(name=name, key_hash=_hash(token), details={"https": url.startswith("https://")})
    db.session.execute(db.delete(PiLink).where(PiLink.device_id.is_(None), PiLink.created_at < utcnow() - LIFETIME))
    db.session.add(link)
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
                   device=link.device.to_dict() if link.device else None)


@pi_bp.delete("/setup/<identity>")
def revoke(identity):
    db.session.execute(db.delete(PiLink).where(PiLink.id == identity, PiLink.device_id.is_(None)))
    db.session.commit()
    return jsonify(ok=True)


@pi_bp.post("/check-in")
def check_in():
    # This is the only route intended for devices outside the dashboard login.
    request.max_content_length = 16384
    key = request.headers.get("X-Inky-Key", "")
    if not re.fullmatch(r"(pair|dev)_[A-Za-z0-9_-]{43}", key):
        return jsonify(error="Unauthorized"), 401
    digest = _hash(key)
    link = db.session.scalar(db.select(PiLink).where(PiLink.key_hash == digest))
    if not link or _expired(link) or bool(link.device_id) != key.startswith("dev_"):
        return jsonify(error="Unauthorized"), 401
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Invalid payload"), 400
    phase = data.get("phase")
    if not link.device_id and phase in PHASES:
        db.session.execute(db.update(PiLink).where(PiLink.key_hash == digest).values(phase=phase))
        db.session.commit()
        return jsonify(ok=True)
    resolution = data.get("resolution")
    if (phase != "ready" or not isinstance(resolution, list) or len(resolution) != 2 or
            not all(type(side) is int and 1 <= side <= 4096 for side in resolution)):
        return jsonify(error="Invalid display information"), 400
    try:
        ip = ip_address(data.get("address", ""))
        if ip.is_loopback or ip.is_unspecified or ip.is_multicast or ip.is_link_local or "%" in str(ip):
            raise ValueError
    except (TypeError, ValueError):
        return jsonify(error="Invalid address"), 400
    address = f"[{ip}]" if ip.version == 6 else str(ip)
    device = link.device
    if device and data.get("resume"):
        # A reinstall authenticates with the existing display key as well as a fresh invitation.
        invitation = db.session.scalar(db.select(PiLink).where(
            PiLink.device_id.is_(None), PiLink.key_hash == _hash(str(data["resume"]))))
        if not invitation or _expired(invitation):
            return jsonify(error="Invalid invitation"), 401
        identity = invitation.id
        link.details = invitation.details
        db.session.delete(invitation)
        db.session.flush()
        link.id = identity
    if not device:
        permanent_hash = str(data.get("device_hash", ""))
        if not re.fullmatch("[0-9a-f]{64}", permanent_hash):
            return jsonify(error="Missing device credential"), 400
        # Compare-and-swap prevents a second Pi using a copied setup file.
        try:
            changed = db.session.execute(db.update(PiLink).where(PiLink.id == link.id,
                PiLink.key_hash == digest, PiLink.device_id.is_(None)).values(key_hash=permanent_hash))
            if changed.rowcount != 1:
                db.session.rollback()
                return jsonify(error="Already paired"), 409
            device = Device(friendly_name=link.name, address=address, node_id=f"pi-{link.id}",
                            auto_update_enabled=True, auto_update_kind="app")
            link.device = device
            link.phase = "ready"
            db.session.add(device)
            db.session.flush()
        except IntegrityError:
            db.session.rollback()
            return jsonify(error="This Pi is already linked. Authenticate with the existing device key."), 409

    device.address = address
    device.hostname = str(data.get("hostname") or "")[:128]
    device.display_name = str(data.get("model") or "Inky")[:128]
    device.resolution = "x".join(map(str, resolution))
    device.node_version = str(data.get("version") or "")[:64]
    device.capabilities = ["managed", "preview", "metrics", "update", "clear", "test"]
    device.online = True
    device.last_seen_at = utcnow()
    metrics = data.get("metrics") or {}
    link.details = {
        "https": (link.details or {}).get("https", False),
        **{field: str(data.get(field) or "")[:100] for field in ("os", "revision", "inky_version")},
        "metrics": {k + "_percent": v for k, v in (metrics.items() if isinstance(metrics, dict) else [])
                    if k in ("cpu", "memory", "disk") and type(v) in (float, int) and 0 <= v <= 100},
    }
    result = {"orientation": device.orientation}
    if link.frame_id and link.frame_id == data.get("shown"):
        managed_pi.acknowledge(link)
    if link.frame_id:
        result["frame"] = {"id": link.frame_id, "jpeg": base64.b64encode(link.frame).decode()}
    elif link.maintenance == "reboot":
        link.maintenance = None
        result["reboot"] = True
    elif link.maintenance == "update":
        link.maintenance = None
        result["update"] = pi_setup.PI_REVISION
        device.last_update_status = "installing"
        device.last_update_message = "Installing the tested display release"
    elif device.last_update_status == "installing":
        if link.details["revision"] == pi_setup.PI_REVISION:
            device.last_update_status = "success"
            device.last_update_message = "Display software is up to date"
        elif data.get("failed_revision") == pi_setup.PI_REVISION:
            device.last_update_status = "error"
            device.last_update_message = "Update failed. The previous version is running."
    db.session.commit()
    return jsonify(result)
