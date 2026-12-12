#!/bin/bash
# Rendered and pinned by InkyDocker's build_pi_setup.py.
set -euo pipefail
MANIFEST=ec552aad07154ca3222bd4f5014bb2b26d3237d475510c609e6d5f0cb5e47e5d
KEY=LS0tLS1CRUdJTiBQVUJMSUMgS0VZLS0tLS0KTUNvd0JRWURLMlZ3QXlFQW9ndEYrT1FXT3ovTDVTdU5oN0lCdWorcjZJdml6ZkVwZXVtSExreExqUFE9Ci0tLS0tRU5EIFBVQkxJQyBLRVktLS0tLQo=
HELPER_SHA=57cf9ba4393b9a4108e7b39349a7ae8586bb1b9aef95a9415a90f012444691ae
if [[ "$MANIFEST" == @* ]]; then
    echo "Use the pinned installer in InkyDocker > Displays > Add Display." >&2
    exit 1
fi
if [[ $(id -u) != 0 ]] || ! command -v raspi-config >/dev/null; then
    echo "Use sudo on Raspberry Pi OS Lite (Bookworm or Trixie)." >&2
    exit 1
fi
case "$(dpkg --print-architecture)" in
    armhf|arm64) ;;
    *) echo "Use a Raspberry Pi with 32-bit armhf or 64-bit arm64 Pi OS." >&2; exit 1 ;;
esac
hub=${INKY_HUB_URL%/}
case "$hub" in
    https://*) ;;
    http://*) [[ "${INKY_INSECURE_LAN:-0}" == 1 ]] || { echo "Use HTTPS." >&2; exit 1; } ;;
    *) echo "Set INKY_HUB_URL." >&2; exit 1 ;;
esac
umask 077
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
progress() {
    if [[ "${INKY_PAIRING_TOKEN:-}" =~ ^pair_[A-Za-z0-9_-]{43}$ ]]; then
        printf 'X-Inky-Key: %s\n' "$INKY_PAIRING_TOKEN" | curl -fsS --max-time 10 --header @- \
            -H 'Content-Type: application/json' --data "{\"phase\":\"$1\"}" "$hub/device/v1/pair" >/dev/null || true
    fi
}
trap 'progress install_error' ERR
progress installing
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl openssl python3 python3-venv \
    python3-pil python3-numpy python3-spidev unattended-upgrades
curl -fsS --retry 2 --max-time 60 "$hub/device/v1/release/manager.py" -o "$work/manager.py"
echo "$HELPER_SHA  $work/manager.py" | sha256sum -c -
raspi-config nonint do_i2c 0
raspi-config nonint do_spi 0
boot=/boot/firmware/config.txt
if [[ ! -f $boot ]]; then boot=/boot/config.txt; fi
if ! grep -Fxq 'dtoverlay=spi0-0cs' "$boot"; then
    printf '\n[all]\ndtoverlay=spi0-0cs\n' >> "$boot"
fi
if ! id rpiinky >/dev/null 2>&1; then
    useradd --system --user-group --home-dir /var/lib/rpiinky --shell /usr/sbin/nologin rpiinky
fi
install -d -m 0700 -o rpiinky -g rpiinky /var/lib/rpiinky
INKY_MANIFEST="$MANIFEST" INKY_PUBLIC_KEY="$KEY" /usr/bin/python3 -I "$work/manager.py" install
if [[ "${INKY_DISABLE_UNATTENDED_UPDATES:-false}" != true ]]; then
    printf '%s\n' 'APT::Periodic::Update-Package-Lists "1";' 'APT::Periodic::Unattended-Upgrade "1";' >/etc/apt/apt.conf.d/20inky-security
    systemctl enable --now apt-daily.timer apt-daily-upgrade.timer
fi
progress rebooting
if [[ "${INKY_DEFER_REBOOT:-0}" != 1 ]]; then
    systemctl reboot
fi
