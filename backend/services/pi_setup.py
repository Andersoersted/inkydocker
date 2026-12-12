"""Generate setup commands from the same signed release that the hub serves."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shlex
from urllib.parse import urlsplit

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key
from flask import Blueprint, abort, send_file

LOCK = json.loads(Path(__file__).with_name("pi_release.json").read_text())
FILES = LOCK["files"]
INKY_VERSION = LOCK["driver"]
PI_REVISION = FILES["manifest.json"]
INSTALLER_SHA256 = FILES["install.sh"]
INSTALLER_URL = "/device/v1/release/install.sh"
ASSETS = Path(__file__).resolve().parents[1] / "pi"
IMAGE = ASSETS / f"rpiinky-{PI_REVISION[:8]}-arm64.img.xz"
CHECKSUM = IMAGE.with_suffix(".xz.sha256")
release_bp = Blueprint("pi_release", __name__)


@release_bp.get("/device/v1/release/<name>")
def release_asset(name):
    if name not in FILES or not (ASSETS / name).is_file():
        abort(404)
    return send_file(ASSETS / name, mimetype="application/octet-stream", conditional=True,
                     etag=FILES[name], max_age=0, as_attachment=True)


def verify_release():
    for name, expected in FILES.items():
        with (ASSETS / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise RuntimeError(f"Incorrect packaged release file {name}")
    key = load_pem_public_key((ASSETS / "release.pem").read_bytes())
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError("Expected an Ed25519 release key")
    signed = (ASSETS / "manifest.json").read_bytes()
    key.verify((ASSETS / "manifest.sig").read_bytes(), signed)
    manifest = json.loads(signed)
    for arch in ("armhf", "arm64"):
        if manifest["archives"][arch] != FILES[f"rpiinky-{arch}.tar.gz"]:
            raise RuntimeError("Archive not covered by the signed release")


def single_line(value: str) -> str:
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError("Use a single line for each setup value")
    return value


def validate_hub(url: str) -> str:
    parts = urlsplit(single_line(url))
    if (parts.scheme not in ("http", "https") or not parts.hostname or parts.port == 0 or parts.username is not None
            or parts.query or parts.fragment or any(c.isspace() or c in "'\\\"$#" for c in url)):
        raise ValueError("Enter an HTTP or HTTPS hub URL without a login, query or fragment")
    return url


def install_command(hub_url: str, token: str) -> str:
    hub_url = validate_hub(hub_url).rstrip("/")
    auth = f"INKY_PAIRING_TOKEN={shlex.quote(single_line(token))} " if token else ""
    keep = ",INKY_PAIRING_TOKEN" if token else ""
    # Only the installer hash and invitation provided by the logged-in dashboard
    # are trusted. Never pipe a partial download into the privileged shell.
    return (
        "(set -eu; file=$(mktemp); trap 'rm -f \"$file\"' EXIT; "
        f'curl -fsS --retry 3 {shlex.quote(hub_url + INSTALLER_URL)} -o "$file"; '
        f'echo "{INSTALLER_SHA256}  $file" | sha256sum -c -; '
        f'export INKY_HUB_URL={shlex.quote(hub_url)} {auth}'
        f'INKY_INSECURE_LAN={int(hub_url.startswith("http:"))}; '
        f'sudo --preserve-env=INKY_HUB_URL,INKY_INSECURE_LAN{keep} bash "$file")'
    )


def installer_payload(hub_url):
    return f"""curl -fsS --retry 3 {shlex.quote(validate_hub(hub_url).rstrip("/") + INSTALLER_URL)} -o "$work/install.sh"
echo "{INSTALLER_SHA256}  $work/install.sh" | sha256sum -c -
"""


def boot_script(filename: str, settings: dict[str, str], ssid: str, password: str, country: str) -> str:
    if filename not in ("firstrun.sh", "vendor-data"):
        raise ValueError("Unknown boot filename")
    if not re.fullmatch("[A-Z]{2}", country):
        raise ValueError("Use a two-letter Wi-Fi country code")
    wifi = ""
    if ssid:
        wifi = f"""rfkill unblock wifi || true
raspi-config nonint do_wifi_country {country}
nmcli dev wifi connect {shlex.quote(ssid)} password {shlex.quote(password)}
"""
    defer = ""
    if filename == "vendor-data":
        defer = """if [ "${1:-}" != --install ]; then
    systemd-run --no-block --unit=inky-firstboot --property=After=cloud-final.service /bin/bash "$0" --install
    exit 0
fi
"""
    disable_updates = ""
    if settings["INKY_DISABLE_UNATTENDED_UPDATES"] == "true":
        disable_updates = """systemctl disable --now apt-daily.timer apt-daily-upgrade.timer unattended-upgrades.service 2>/dev/null || true
"""
    hub = settings["INKY_HUB_URL"]
    environment = " ".join(
        f"{key}={shlex.quote(single_line(settings[key]))}"
        for key in ("INKY_HUB_URL", "INKY_PAIRING_TOKEN", "INKY_DISABLE_UNATTENDED_UPDATES")
    )
    environment += f" INKY_INSECURE_LAN={int(hub.startswith('http:'))}"
    cleanup = 'rm -f /boot/firmware/vendor-data /boot/vendor-data' if filename == "vendor-data" else ""
    return f"""#!/bin/bash
# InkyDocker · Pimoroni Inky {INKY_VERSION} · rpiinky {PI_REVISION}
set -euo pipefail
umask 077
{defer}work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
{wifi}{installer_payload(hub)}{environment} INKY_DEFER_REBOOT=1 bash "$work/install.sh"
{disable_updates}{cleanup}
reboot
"""
