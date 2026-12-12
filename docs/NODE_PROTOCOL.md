# InkyDocker ↔ `inky-node` Protocol Specification (v1)

This document defines the communication contract between **InkyDocker** (the hub) and **inky-node** (the Raspberry Pi e-ink display agent).

InkyDocker supports **modernized `inky-node` v1** natively and automatically falls back to **legacy `rpiinky`** endpoints (`/display_info`, `/send_image`, `/set_orientation`, `/static/images/current_image.png`, `/update`, `/system_update`) when talking to older nodes.

---

## 1. Zero-Config Discovery & Pairing

`inky-node` can connect to InkyDocker in any of three ways (all supported simultaneously):

### Option A: Self-Registration / Heartbeat (Recommended — works across Docker bridge networks)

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
- If `auto_adopt: true` and `X-Pairing-Token` matches the Hub's pairing token (shown in **Displays → New Pi Setup**), InkyDocker immediately adds the display and returns `201 Created` (`{"status": "adopted", "adopted": true, "device": ...}`).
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

### Zero-Touch SD Card Provisioning (`bootfs` Drop-In)

InkyDocker's **Displays → New Pi Setup** generates two downloadable SD card files:

1. **`inky-node.env`** (for a pre-baked `inky-node` image):
   On boot, `inky-node` should check `/boot/firmware/inky-node.env` (and `/boot/inky-node.env`). If found, import it to `/etc/inky-node/config.env` (chmod `600`) and remove the boot copy:
   ```dotenv
   INKY_HUB_URL=http://192.168.1.10:5001
   INKY_PAIRING_TOKEN=...
   INKY_AUTO_ADOPT=true
   INKY_DISABLE_UNATTENDED_UPDATES=true
   INKY_FRIENDLY_NAME=Living Room
   ```
   When `INKY_DISABLE_UNATTENDED_UPDATES=true`, `inky-node` leaves OS updates to InkyDocker's **Scheduled OS & Node Updates** controller (which calls `/api/v1/admin/update` and `/api/v1/admin/system-update` on your chosen day/time).
2. **`firstrun.sh`** (for stock Raspberry Pi OS Lite):
   Optionally configures Wi-Fi (`nmcli` + country), enables SPI & I2C, disables OS unattended timers, writes `/etc/inky-node/config.env`, installs `inky-node`, and reboots into auto-paired operation with zero SSH.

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
*(Legacy fallback: `GET /display_info`)*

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
*(Legacy fallback: `GET /static/images/current_image.png`)*

Returns the raw PNG or JPEG bytes of the image currently displayed on the e-ink screen (`Content-Type: image/png` or `image/jpeg`).

### `POST /api/v1/display/image`
*(Legacy fallback: `POST /send_image`)*

Multipart form upload with `file` (JPEG/PNG image already cropped & rotated by InkyDocker) and optional metadata fields `source`, `title`.

Returns `200 OK`:
```json
{ "status": "ok", "message": "Image displayed" }
```

### `POST /api/v1/display/orientation`
*(Legacy fallback: `POST /set_orientation` with form `orientation=horizontal|vertical`)*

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
*(Legacy fallback: `POST /update`)*

Pulls the latest `inky-node` update and restarts the service.

### `POST /api/v1/admin/system-update`
*(Legacy fallback: `POST /system_update`)*

Runs OS package updates and reboots if needed.

### `GET /api/v1/admin/logs?lines=100`
Returns recent service logs as JSON `{ "lines": ["..."] }` or `text/plain`.
