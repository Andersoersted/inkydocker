"""Generate Pi downloads from the release packaged with this hub."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
import re
import shlex
from urllib.parse import urlsplit

INSTALLER_REVISION = "b0e97fb1f4a6c8a56b04a8738e8503e4d5741fb0"
INSTALLER_SHA256 = "fab80589ac21021389ea5f9be307037a07c617ae7177f449e59324f7a993549f"
PI_REVISION = "1ac63df16a097bad1aa5dcc5d2e68c07e111945e"
INKY_VERSION = "2.7.1"
INSTALLER_URL = f"https://raw.githubusercontent.com/Andersoersted/inky-node/{INSTALLER_REVISION}/install.sh"
ASSETS = Path(__file__).resolve().parents[1] / "pi"
IMAGE = ASSETS / f"rpiinky-{PI_REVISION[:8]}-inky-{INKY_VERSION}-arm64.img.xz"
CHECKSUM = IMAGE.with_suffix(".xz.sha256")


def checked_installer(content: bytes) -> str:
    if hashlib.sha256(content).hexdigest() != INSTALLER_SHA256:
        raise ValueError("Pi installer checksum mismatch")
    text = content.decode()
    if not {f"RPIINKY_REVISION={PI_REVISION}", f"INKY_VERSION={INKY_VERSION}"} <= set(text.splitlines()):
        raise ValueError("Pi installer does not match the selected release")
    return text


def single_line(value: str) -> str:
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError("Pi setup fields must be single lines")
    return value


def validate_hub(url: str) -> str:
    parts = urlsplit(single_line(url))
    if (parts.scheme not in ("http", "https") or not parts.hostname or parts.port == 0 or parts.username is not None
            or parts.query or parts.fragment or any(c.isspace() for c in url)):
        raise ValueError("Enter an HTTP or HTTPS hub URL without a login, query or fragment")
    return url


def install_command(hub_url: str, token: str) -> str:
    # Never pipe a partial or unverified download into a privileged shell.
    return (
        "(set -eu; file=$(mktemp); trap 'rm -f \"$file\"' EXIT; "
        f'curl -fsSL --retry 3 {INSTALLER_URL} -o "$file"; '
        f'echo "{INSTALLER_SHA256}  $file" | sha256sum -c -; '
        f'sudo INKY_HUB_URL={shlex.quote(hub_url)} INKY_PAIRING_TOKEN={shlex.quote(token)} bash "$file")'
    )


def installer_payload() -> str:
    if not ASSETS.is_dir():
        # A development checkout can run the web app without the Docker build.
        return f"""curl -fsSL --retry 3 {INSTALLER_URL} -o "$work/install.sh"
echo "{INSTALLER_SHA256}  $work/install.sh" | sha256sum -c -
"""
    installer = checked_installer((ASSETS / "install.sh").read_bytes())
    bundle = (ASSETS / "rpiinky.bundle").read_bytes()
    if f"{PI_REVISION} refs/heads/main\n".encode() not in bundle[:256]:
        raise ValueError("Bundled Pi revision mismatch")
    return f"""cat > "$work/install.sh" <<'INKY_INSTALLER'
{installer.rstrip()}
INKY_INSTALLER
export INKY_SOURCE_BUNDLE="$work/rpiinky.bundle"
base64 -d > "$INKY_SOURCE_BUNDLE" <<'INKY_SOURCE'
{base64.encodebytes(bundle).decode().rstrip()}
INKY_SOURCE
echo "{hashlib.sha256(bundle).hexdigest()}  $INKY_SOURCE_BUNDLE" | sha256sum -c -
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
    # Run after Imager's user setup and networking, before requesting a reboot.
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
    environment = " ".join(
        f"{key}={shlex.quote(single_line(settings[key]))}"
        for key in ("INKY_HUB_URL", "INKY_PAIRING_TOKEN", "INKY_AUTO_ADOPT", "INKY_FRIENDLY_NAME")
    )
    cleanup = 'rm -f /boot/firmware/vendor-data /boot/vendor-data' if filename == "vendor-data" else ""
    return f"""#!/bin/bash
# InkyDocker · Pimoroni Inky {INKY_VERSION} · rpiinky {PI_REVISION}
set -euo pipefail
{defer}work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
{wifi}{installer_payload()}{environment} INKY_DEFER_REBOOT=1 bash "$work/install.sh"
{disable_updates}{cleanup}
reboot
"""
