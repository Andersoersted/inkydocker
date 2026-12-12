# InkyDocker ↔ `inky-node` Protocol Specification (v1)

This document defines the communication contract between **InkyDocker** (the hub) and **inky-node** (the Raspberry Pi e-ink display agent).

InkyDocker communicates exclusively with **`inky-node` v1** (`/api/v1/*`) endpoints.

---

## 1. Zero-Config Discovery & Pairing

New installations use [managed display setup](#managed-display-setup). Existing standalone nodes can use the following discovery methods.

### Self-registration for legacy nodes

On startup (and optionally every 60–300 seconds as a heartbeat), `inky-node` sends:

```http
POST <INKY_HUB_URL>/api/v1/devices/announce
Content-Type: application/json
X-Pairing-Token: <INKY_PAIRING_TOKEN>
```

```json
{
  "node_id": "pi-livingroom-a1b2c3",
  "hostname": "inky-livingroom.local",
  "friendly_name": "Living Room Frame",
  "port": 5000,
  "model": "Inky Impression 7.3",
  "colour": "7-color",
  "resolution": [800, 480],
  "orientation": "landscape",
  "version": "2.0.0",
  "capabilities": ["metrics", "preview", "clear", "test", "reboot", "update", "system_update", "logs"],
  "api_token": "optional-per-node-secret",
  "auto_adopt": true
}
```

- `address` is optional: if omitted, InkyDocker automatically infers `<remote_ip>:<port>` from the request.
- If `auto_adopt: true` and `X-Pairing-Token` matches the Hub's pairing token (available through the legacy setup-info API), InkyDocker immediately adds the display and returns `201 Created` (`{"status": "adopted", "adopted": true, "device": ...}`).
- Without `auto_adopt` (or without a pairing token), InkyDocker places the node in the **Ready to Connect** discovery bar (`202 Accepted`) for 1-click **Connect** in the UI.
- Subsequent calls from an already-adopted `node_id` update its `online` status, `last_seen_at`, and IP `address` automatically (`200 OK`, `{"status": "updated"}`).

### Option B: mDNS / Zeroconf Advertisement

`inky-node` advertises a Zeroconf service on the local LAN:

- **Service Type**: `_inkynode._tcp.local.`
- **Port**: HTTP port (default `5000`)
- **TXT Records**:
  - `node_id`: stable unique node ID (e.g. Raspberry Pi serial or UUID)
  - `hostname`: device hostname
  - `friendly_name`: optional display label
  - `model`: e.g. `Inky Impression 7.3`
  - `colour`: e.g. `7-color`
  - `resolution`: e.g. `800x480`
  - `orientation`: `landscape` or `portrait`
  - `version`: e.g. `2.0.0`
  - `api_version`: `1`

> **Docker Note**: mDNS multicast requires `network_mode: host` on Linux Docker hosts. On macOS/Windows or default Docker bridge mode, use **Self-Registration (Option A)** or **Subnet Scan** from the Displays page.

### Option C: Subnet Scan / Manual Address

InkyDocker probes `GET /api/v1/info` (falling back to `GET /display_info`) when scanning a subnet or clicking **Detect**.

### Managed display setup

Follow the [illustrated setup guide](PI_SETUP.md). Managed Pis use an outbound connection so the hub requires SSH reachability only during the guided installation. Legacy nodes still support the other discovery paths.

1. `POST /api/v1/pi/identify` resolves a single private IPv4 target and returns its SSH host key fingerprint. `POST /api/v1/pi/setup` rechecks that key before password authentication and sends the verified installer through SSH. The alternative command uses the same pinned release. The hub stores only the setup key digest, display name and progress. Unused keys expire after 24 hours.
2. The operator polls `GET /api/v1/pi/setup/<id>`. A DELETE revokes an unclaimed key. Installation, reboot, display detection and first image events come from the Pi.
3. Only `POST /api/v1/pi/check-in` uses device authentication at the proxy. The hub verifies `X-Inky-Key` on every request. On first successful registration, the Pi sends the digest of a locally generated permanent key. The hub atomically replaces the one-use key digest. Deleting the device also revokes the permanent key.
4. Check-ins fetch one pending JPEG, already cropped, oriented and resized for the display. The client sends the last successfully shown frame ID with its next request. The hub updates the preview and send history on confirmation. When offline, only the newest queued frame remains pending.
5. The hub queues app updates for the requested maintenance window. The Pi checks the official repository and requires a fast-forward to the hub’s exact revision. It prepares the new environment before restarting, verifies the revision via its local API and attempts to restore the previous checkout and environment if the new service fails to start.

For Traefik, use a separate higher-priority router targeting the same service. Match the exact hostname, the path `/api/v1/pi/check-in` and the POST method together. Retain the IP allowlist and normal response headers. Keep dashboard login on every other route, including identify, setup and legacy announce.

### Legacy SD card downloads

The compatibility API still serves the packaged SD image and first-boot files. The guided setup uses Raspberry Pi Imager and SSH.

- `GET /api/v1/devices/setup-info` includes the tested Pi revision, driver version and, when packaged, the SD image filename, byte count and SHA-256. It also includes the private pairing token and SSH installer command.
- `GET /api/v1/devices/setup-image/<filename>` serves only that release's compressed image with byte-range support. The generic image has no pairing token or Wi-Fi credentials. On Ethernet it can install standalone.
- `POST /api/v1/devices/setup-bundle` with `format=cloud-init` produces a personalized `vendor-data` for [Raspberry Pi OS Trixie](https://www.raspberrypi.com/news/cloud-init-on-raspberry-pi-os/). The [cloud-init vendor script](https://docs.cloud-init.io/en/latest/explanation/vendordata.html) runs after first-boot configuration. It includes a verified Git bundle of the Pi app, configures optional Wi-Fi, installs dependencies and checks the driver before reboot. Automatic OS updates are left alone by default.
- `format=firstrun` generates an equivalent script for an existing system. Run `sudo bash firstrun.sh` on the Pi. Copying a shell script to an arbitrary boot partition does not by itself run it.
- `format=env` only configures pairing on an installed node. On boot rpiinky imports `inky-node.env` from the boot partition to `/etc/inky-node/config.env` with mode 600 and removes the boot copy. It announces to the configured URL on startup and every five minutes.

In standalone mode the bundled rpiinky app provides v1 info, image, orientation and preview endpoints on port 80. Other optional node capabilities below depend on the node implementation. Keep the Pi on a trusted LAN. Its local administration interface has no login.

### Updating the release

Push and test [rpiinky](https://github.com/Andersoersted/rpiinky), then pin it in [inky-node](https://github.com/Andersoersted/inky-node). Update the two commit IDs, installer SHA-256 and exact driver version in `backend/services/pi_setup.py`. For an OS refresh, update the official Raspberry Pi OS Lite arm64 URL and checksum in the Dockerfile and the matching checksum in `build_pi_image.py`. The hub build fails if any of these disagree. Rebuild and deploy the hub to publish the new download.

To reproduce the Docker build locally, run `python build_pi_setup.py` with Git installed, then `python build_pi_image.py` with the verified `base.img.xz`, mtools and xz-utils. Generated assets in `backend/pi/` stay out of Git. Development checkouts without these files provide a checksum-verified online installer.

---

## 2. Authentication (Optional)

If `inky-node` is configured with an API token, InkyDocker sends it on every request using both headers:

```http
Authorization: Bearer <api_token>
X-Inky-Token: <api_token>
```

---

## 3. Node HTTP API Endpoints (v1)

### `GET /api/v1/info`

Returns display hardware and node metadata:

```json
{
  "api_version": 1,
  "node_id": "pi-livingroom-a1b2c3",
  "hostname": "inky-livingroom",
  "version": "2.0.0",
  "model": "Inky Impression 7.3",
  "colour": "7-color",
  "resolution": [800, 480],
  "orientation": "landscape",
  "rotation": 0,
  "capabilities": ["metrics", "preview", "clear", "test", "reboot", "update", "system_update", "logs"]
}
```

### `GET /api/v1/metrics`
Returns live system telemetry for the Node Control Panel:

```json
{
  "cpu_percent": 12.4,
  "memory_percent": 31.8,
  "disk_percent": 22.0,
  "temperature_c": 44.2,
  "uptime_seconds": 86420,
  "load_avg": [0.15, 0.12, 0.09],
  "ip_address": "192.168.1.50"
}
```

### `GET /api/v1/preview`

Returns the raw PNG or JPEG bytes of the image currently displayed on the e-ink screen (`Content-Type: image/png` or `image/jpeg`).

### `POST /api/v1/display/image`

Multipart form upload with `file` (JPEG/PNG image already cropped & rotated by InkyDocker) and optional metadata fields `source`, `title`.

Returns `200 OK`:
```json
{ "status": "ok", "message": "Image displayed" }
```

### `POST /api/v1/display/orientation`

Request JSON:
```json
{ "orientation": "landscape" }
```
Valid values: `"landscape"` or `"portrait"`.

### `POST /api/v1/display/clear`
Clears the e-ink display to blank white. Returns `200 OK` JSON `{ "status": "ok", "message": "Display cleared" }`.

### `POST /api/v1/display/test`
Renders the node's startup/info/test card (hostname, IP, resolution, version) on the e-ink screen. Returns `200 OK` JSON `{ "status": "ok", "message": "Info card displayed" }`.

### `POST /api/v1/admin/reboot`
Reboots the Raspberry Pi (ideally asynchronously after returning `200 OK` / `202 Accepted` so the HTTP response finishes cleanly).

### `POST /api/v1/admin/update`

Pulls the latest `inky-node` update and restarts the service.

### `POST /api/v1/admin/system-update`

Runs OS package updates and reboots if needed.

### `GET /api/v1/admin/logs?lines=100`
Returns recent service logs as JSON `{ "lines": ["..."] }` or `text/plain`.
