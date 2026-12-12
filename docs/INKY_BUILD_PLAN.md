# Inky build plan · Rust and Python

**Fresh installations · 12 December 2026**

The software test results and remaining physical checks are tracked in [Release checks](TESTING.md). The milestones below are the original acceptance plan.
Checked items indicate implemented software. Physical acceptance, end-to-end timing and energy measurements remain open.

The first useful release puts a photo on a real Inky display, confirms it in the browser, and leaves the Pi quiet until something changes. Build a single path from the Library to the panel first. Use it to decide how much more Rust is worth maintaining.

**Scope.** Start with an empty hub database, a new 32-bit or 64-bit Raspberry Pi OS Lite installation and one managed display. Reuse the existing image, scheduling, album and driver code where it helps. Define one device protocol and one installation format. The Pi runs Rust directly under systemd on its first boot.

## Architecture

The Docker hub runs exclusively on x86-64 (`linux/amd64`), including in Dokploy. ARM builds are only for the display agent. For hub-only changes, reuse the two signed Pi archives in `backend/pi`.

| Component | Responsibility | Boundary |
|---|---|---|
| React and TypeScript in `inkydocker/frontend` | Library, Crop Studio, schedules, setup, status and history | Fetch visible data. Refresh changed records after events. |
| Rust gateway in `inkydocker/gateway` | Public listener on port 5001, device sessions, binary photo delivery, live dashboard events and bounded queues | No SQL or scheduling decisions. Pass ordinary requests to Gunicorn over a private Unix socket. |
| Python in `inkydocker/backend` | Sole owner of SQLite, pairing, job state, schedules, album membership, rendering and AI tagging | Commit work before notifying Rust. Private device operations stay off the public management API. |
| Rust agent in `rpiinky` | Outbound connection, telemetry, local dashboard, preview, delivery receipts and worker supervision | One active session and one refresh at a time. Store state outside the installed release. |
| Python worker in `rpiinky` | Detect the display, verify dimensions, apply the vendor colour path and drive the panel | Only process that opens the hardware. Communicate over private pipes. |
| Installer in `inky-node` | Prepare the OS and install a verified armhf or ARM64 release | The same bootstrap serves the setup wizard and manual installation. No compiler on the Pi. |

Keep the hub in one container. Supervise Rust and Gunicorn together, report readiness only when both can serve requests and shut down cleanly. Keep long-lived connections out of Gunicorn. Keep Pimoroni Inky, Pillow, HEIF, NumPy, ONNX Runtime, SQLAlchemy and external service integrations in Python. Use one shared Rust protocol crate in `rpiinky`, pinned by the hub, with example messages and failure cases.

## Delivery order

Each milestone ends with a demonstration. The effort ranges are planning estimates for one developer reusing working features, excluding hardware availability and elapsed soak time. Re-estimate after the first real refresh.

| Milestone | Demonstration | Focused days |
|---|---|---:|
| 0 · Define the contract | A simulated frame and a repeatable measurement harness | 2–3 |
| 1 · Connect the system | Send one photo from the browser to a simulated Pi | 5–8 |
| 2 · Drive real hardware | Fresh install, physical refresh and confirmed preview | 4–6 |
| 3 · Handle failures and repeats | Reconnect without repainting a confirmed photo | 4–7 |
| 4 · Connect the Library and schedules | Crop, rotate, sync and tag while sending | 5–8 |
| 5 · Package the release | Guided install, standalone mode and failed-update recovery | 4–7 |
| 6 · Qualify the result | Measured power, responsiveness and reliability report | 2–4 |

**First physical demonstration** after milestones 0–2, roughly 11–17 focused days. **Full scope** roughly 26–43 focused days. Library work can proceed alongside the Pi after the API shapes are agreed. Keep final qualification dependent on both.

**First three changes to build**

1. In `rpiinky`, define the shared messages and a fake panel that records every refresh. Test a valid JPEG, wrong dimensions and a timeout.
2. In `inkydocker`, add a fresh device and delivery schema with a transaction test for two competing sends. Pin the shared messages and run a Rust gateway against the fake Pi.
3. Connect the Library send button and confirmed preview. Use one trace to show exactly where the time went. Then move the same test to a real Pi through `inky-node`.

### 0 · Define the contract and collect a reference

- [x] Record the device messages, worker operations and delivery states in the protocol spec. Include message size limits, timeouts, retry rules, error codes, identifiers and example JPEGs. Use an artificial photo set and a simulated worker with controllable delay, failure and crash points.
- [ ] Create a repeatable workload with 5,000 synthetic Library items, portrait and landscape crops, an unchanged widget, an Immich-style album, explicit repeats and a Wi-Fi interruption. Include the same image on different displays.
- [x] Instrument one delivery ID through render, queue, Pi receipt, worker start, driver return, durable confirmation and browser update in the same-host fixture.
- [ ] Measure clock skew and physical refresh time on separate machines before making timing claims.
- [ ] Take the hardware idle reference on a clean Pi with the panel attached. Record OS, board, panel, power supply, network, meter accuracy and display profile. Record a Python-only reference in a temporary test harness if making a language comparison.

**Pass when** a trace separates network delay, worker startup, panel refresh and browser delay. Establish the baseline before quoting savings.

### 1 · Build one complete send with simulated hardware

- [x] Start the hub on an empty database. Reuse [image preparation](../backend/services/image_processing.py) and [display rendering](../backend/services/display_pipeline.py). Crop and rotate once on the hub. Produce a final native-resolution JPEG.
- [x] Use a one-use invitation to enroll one Pi. Save a locally generated permanent key before exchanging its digest. Recover a lost enrollment response using that key. Support revocation. Keep credentials out of URLs, logs and images.
- [x] Give the Rust gateway two narrowly scoped device routes, proposed as `POST /device/v1/pair` and `GET /device/v1/connect` for WebSocket upgrade. Authenticate with Python. Use outbound WSS, including through the intended reverse proxy. Keep dashboard events behind the dashboard login. Never forward credentials through redirects. Limit cleartext to an explicitly selected isolated development network.
- [x] Let Python persist a queued delivery and a pending notification together. After commit, notify Rust over a local socket. Rust coalesces notifications by device and asks Python for the current authorized job. Recover missed notifications on startup, reconnection and retry. Keep image bytes out of the notification queue.
- [x] Send a small metadata offer followed by a binary JPEG when needed. The simulated worker must return success before the agent stores its receipt and confirms delivery. Show queued, refreshing, displayed and failed states in the browser. Confirmed preview changes only on success.

**Pass when** a browser send works end to end, a simulated timeout keeps the old preview, a second device cannot see the first device's work, and revoking a device ends its session. Demonstrate a browser event without reloading the page.

### 2 · Install directly on one Pi and refresh the panel

- [x] Build Linux armhf and ARM64 bundles off-device with a locked Rust binary and pinned Python worker dependencies. Provision SPI, I²C, permissions, a private state directory and an unprivileged systemd service. Use a minimal test installer that becomes the basis for milestone 5.
- [x] Extract the hardware logic from `rpiinky/app.py`. Use bounded, length-prefixed `probe` and `show` requests. Preserve model detection, explicit model override and vendor palette handling. Reject invalid payloads or dimensions before refresh. Apply panel-specific deadlines. Fully stop a failed worker before opening a replacement.
- [x] Start with a warm worker. Probe on boot, report actual resolution and driver version and keep the local managed dashboard read-only. Missing credentials leave the device unpaired. Boot offline without replacing the last image or repeating a welcome screen.
- [x] Keep the received JPEG as the preview. Commit it and the receipt atomically using a versioned file and a single current-state pointer after the driver succeeds. Confirm immediately. Test portrait, landscape, colour, clear, test card and manual send.

**Pass when** a fresh Pi displays the intended photo, the physical result matches the crop and orientation, and the hub shows the confirmed preview. Verify disconnected boot, a failed probe, worker timeout and recovery on hardware. A simulated driver only proves software behaviour.

### 3 · Eliminate redundant work and make retries safe

| Situation | Required behaviour |
|---|---|
| New send | Create a unique delivery ID. Offer the final JPEG digest, dimensions, byte count, display profile and intent. Validate received bytes. |
| Unchanged scheduled image | Compare against the Pi's last confirmed digest and profile. If certain, authorize an `unchanged` receipt without sending pixels or starting a refresh. Advance playlist and logical ownership. Keep the physical refresh timestamp unchanged. |
| Manual send, test, clear or changed profile | Perform the requested refresh. A retry of an already completed delivery ID reuses its receipt, even for a forced refresh. |
| Offline or slow Pi | Keep one in-flight job and the newest pending job per display. Supersede older pending work. Recheck album membership and current job atomically before authorizing transfer or skip. A transfer already dispatched cannot be recalled. |
| Wi-Fi loss or restart | Reconnect with bounded backoff and jitter. Reconcile the durable receipt before issuing more work. Fence older sessions. An old acknowledgement must never clear a newer job. |
| Power cut during refresh | Persist an in-progress marker before touching the panel. If the result is uncertain, invalidate the skip decision and retry safely. A physical repaint may be necessary. Never invent success. |

- [x] Serialize job replacement, cancellation and confirmation by device and delivery ID in Python. Test A → B → A while B is refreshing. Verify that a removed album photo cannot return on reconnect and that an empty album cannot clear a later manual send.
- [x] Use idle WebSocket pings, a shared CPU, memory and disk snapshot, and in-memory heartbeat status. Avoid periodic SQLite writes. The local Pi dashboard refreshes visible metrics every 15 seconds. The hub receives periodic metrics at 60 seconds and sends changes to dashboard viewers.
- [x] Compare warm, idle timeout and on-demand workers in software with a single GPIO owner.
- [ ] Compare on real hardware with a power meter before changing the warm default.

**Pass when** a confirmed repeat transfers no JPEG and performs no panel refresh. Drop the connection before and after the driver returns, lose a confirmation, restart each process and replace a session. Verify accurate history in each case.

### 4 · Keep the Library and schedules responsive

- [x] Replace the all-page loop in [App.tsx](../frontend/src/App.tsx) with stable server-side paging, search, favourites and album filters. Return album covers and counts directly. Resolve selected IDs independently of loaded pages. Preserve photo order across searches and pages.
- [x] Send small dashboard change events for device status, history, albums and tagging. Refresh visible records only. Reconcile visible state after reconnect. Test a mobile and desktop viewport while background tagging runs.
- [x] Reuse a single decode for validation and thumbnail creation where safe. Preserve original bytes, EXIF orientation, HEIC previews and per-display framing. Cache repeated renders only with a bounded size and a key covering source version, crop, fit, background, rotation, resolution and renderer version.
- [x] Keep [schedule rules](../backend/services/scheduler_service.py) in Python. Wake for the next due job and reschedule on edits or restart. Prioritize manual delivery over bulk work. Bound concurrent downloads and tagging. Preserve overnight windows, daylight-saving behaviour, missed jobs and last usable widget captures.
- [x] Keep [Immich decisions](../backend/services/immich_sync.py) in Python. Test incomplete listings, failed downloads, shared assets, renamed albums, removals during rendering and empty-album recovery. Publish changes only after commit.

**Pass when** the 5,000-item fixture loads at most 100 content records in one initial content request. Idle time and tag events never trigger a full-library reload. An off-page photo can be found, cropped and scheduled in the correct order. Manual delivery remains responsive during sync.

### 5 · Ship one installable release

- [x] Produce a signed manifest with the agent digest, source revision, target architecture, Python lock and wheels, driver pin, worker interface and protocol version. Verify it during packaging and installation. Keep private signing material outside builds and images.
- [x] Build and test one `linux/amd64` hub image containing both signed Pi archives (`armhf` and `arm64`). Use the same installer for guided SSH and the manual command. No external publication is required for local testing.
- [x] Support standalone operation as an explicit install mode using the same Rust process and Python worker. Offer authenticated local controls and no hub traffic. Managed mode stays read-only locally. Keep a custom SD image optional.
- [x] For future releases, stage a verified second version and its virtual environment at the final path. Drain any active refresh, switch the current release atomically, then check agent version, worker and panel probe. An independent watchdog restores the last healthy release if startup fails. Keep keys, receipts and previews separate. Run privileged operations through a restricted helper. Give remote maintenance commands durable IDs and completion reports.

**Pass when** a clean installation needs no source build, corrupted artifacts fail before activation, an interrupted install can be retried, and a deliberately broken future release recovers offline. Test the proxy, uploads, downloads, container shutdown and restart with the release image.

### 6 · Measure and decide

These are proposed targets. Confirm them against the first board and panel.

| Measure | Acceptance test |
|---|---|
| Delivery and confirmation | On a healthy LAN, target p95 ≤1 s for each of queue to Pi receipt, driver return to hub confirmation, and confirmation to browser update. Time rendering, worker launch and panel refresh separately. Use at least 100 simulated deliveries per configuration and report the physical sample count separately. |
| Correctness | Zero false confirmations, wrong-device deliveries, lost latest jobs or unexpected refreshes of confirmed identical scheduled content in the fault suite. |
| Idle behaviour | No database commits caused by idle heartbeats. No image traffic when unchanged. Record CPU time, combined resident memory, bytes and disk writes for Pi and hub separately. |
| Energy | Measure Pi plus panel with an external meter. Repeat matched idle and mixed runs on the same board, SD card, Wi-Fi and supply. Compare 24-hour runs with 12 distinct photos, identical repeats and fixed dashboard use. Alternate configurations, repeat the finalists and report Wh/day and spread. Claim a saving only beyond meter accuracy and run-to-run variation. |
| Stability | Complete a 48-hour mixed run with simulated and physical devices, network loss, hub restart, background sync and a scheduled update. Check resource trends, receipts and actual screen contents. |

Extend the behavioural cases in `rpiinky/tests/test_display.py` (26 simulated board variants), `inky-node/test_install.py`, [managed display tests](../tests/test_managed_pi.py), [album tests](../tests/test_immich_albums.py) and [schedule tests](../tests/test_display_plan.py). Add Rust protocol and fault tests, Python worker tests, and browser journeys. Run Rust formatting, Clippy and tests, Python tests, installer checks, the frontend build and container smoke tests on release artifacts. Retain traces, meter records, screenshots and hardware observations with exact revisions.

**Decision.** Ship the simplest configuration that meets the checks. If idle shutdown saves no measurable energy, keep the worker warm. If measurements show a remaining bottleneck in our code, benchmark one change at a time. Candidates include a Rust timer for many displays, a bounded file transfer worker for bulk imports, or custom image processing. Keep those outside the first release until measurements justify them.
