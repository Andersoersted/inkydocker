# Inky managed display protocol v1

The Rust types and wire examples in [inky-protocol](../vendor/inky-protocol/src/lib.rs) are copied from the Pi checkout during release packaging. Python owns SQLite and decides which work is still authorized. The gateway holds connections, streams bytes and serves dashboard events. The Pi opens one outbound connection.

## Managed display setup

1. The dashboard calls `POST /api/v1/pi/setup`. Each invitation expires after 24 hours. Treat the returned command like a password. The hub stores only its digest.
2. The installer fetches the pinned public files from `GET /device/v1/release/<name>`. It reports progress to `POST /device/v1/pair` in JSON with the invitation in `X-Inky-Key`. The Pi probes the panel and stores a random permanent key bound to this hub before submitting its digest with phase `ready`. One transaction consumes the invitation and creates a single display.
3. The Pi opens `GET /device/v1/connect` with a WebSocket upgrade and its permanent `X-Inky-Key`. The first message is `hello` with device info and the last durable delivery ID or null. Python assigns a fresh session and reconciles that receipt. The gateway replies with `ready` and orientation. Older sessions lose access. A lost pairing response can be recovered with the saved permanent key.
4. Deleting a display revokes that key. The local dashboard remains read-only. Standalone installations omit the invitation and authenticate local upload and clear with their own key.

Use HTTPS and WSS. Exempt only the three device paths above from an external dashboard login. Support GET and HEAD for release downloads. Keep `/api/v1/events` behind the dashboard login and disable proxy buffering for that stream. Forward the WebSocket Upgrade and Connection headers. Set the proxy idle timeout above 60 seconds. Keep Gunicorn's Unix socket and `/api/v1/pi/internal/` private. Never log device headers or setup commands.

## Deliveries

- Control messages are JSON, at most 16 KiB. The hub offers a delivery ID, final frame SHA-256, byte count, native resolution, profile and force flag. The Pi either acknowledges a verified match or replies with `{"type":"need","id":"a-2"}`. Only then can the gateway send one binary frame of up to 8 MiB. The receiver checks the size, digest and dimensions.
- JPEG is always supported. An AC073TC1A reports the optional `info.indexed_format` value `ac073tc1a-png-v1` during pairing and hello. This also permits an 800 × 480, single-frame, opaque indexed PNG. The hub uses 4-bit indices 0 through 6 in black, white, green, blue, red, yellow, orange order. The worker validates the palette and rejects the CLEAN index. It skips RGB conversion and dithering. A capability change invalidates pending geometry and prevents reuse of an incompatible receipt. A missing or unrecognised capability selects JPEG.
- At most one frame is refreshing and one is pending per display. A newer pending frame supersedes the older one. Album membership and geometry are rechecked before authorization. A scheduled match advances logical history as `unchanged` without changing the last physical refresh time. Manual operations are forced. Retrying the same completed ID reuses its receipt.
- The agent marks an operation in progress before writing to hardware. It commits a versioned preview and receipt after success, then sends `ack` with the ID, digest and match flag. A driver failure sends `failed`. Failed and superseded jobs never replace the preview. An uncertain refresh may require repainting. On reconnect the hub reconciles the last confirmed ID before sending more work.
- The gateway pings an idle session after 30 seconds. The agent reports metrics at 60-second intervals. The gateway drops a silent peer after 120 seconds. Retry uses exponential backoff up to 60 seconds with jitter. Status samples are kept in memory. Post-commit Unix datagrams wake the gateway, and reconnects and heartbeats recover missed hints.
- Maintenance uses separate `update` and `reboot` IDs with `result` messages. Only HTTPS installations accept maintenance. The root helper accepts a fixed command or a signed manifest digest. A successful update must report the expected revision.

## Local worker interface v1

Each direction uses a four-byte unsigned big-endian JSON header length, a UTF-8 header of at most 4096 bytes and exactly `size` binary bytes. Operations are `probe`, `show`, `upload` and `clear`. Managed frames are already rotated. Local uploads are limited to 16 MiB. Only one process accesses the driver. Probe timeout is 45 seconds. Refresh timeout is 120 seconds up to 800 pixels wide and 180 seconds above that. Errors include `invalid_image`, `display_error` and `display_timeout`. A failed worker is stopped before replacement.

The Pi serves `/`, `/health`, `/api/v1/info` and `/api/v1/preview` on port 80. The preview is visible on the LAN. Standalone mode also provides authenticated POSTs to `/api/v1/display/image` and `/api/v1/display/clear`. No local web route runs privileged maintenance.
