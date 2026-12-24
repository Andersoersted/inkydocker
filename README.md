# InkyDocker

A clean, modern Docker application for controlling networked e-ink displays (such as Raspberry Pi + Pimoroni Inky Impression frames).

## Features

- **Unified Content Library**: Manage uploaded photos (JPEG, PNG, WebP, GIF, HEIC), live webpage snapshots (via Browserless), and built-in **Smart Widgets** in one place.
- **Built-in Smart Widgets** (high-contrast e-ink typography, zero external API keys):
  - **Weather Dashboard**: Live local weather + 4-day forecast powered by Open-Meteo.
  - **Editorial Note & Date**: Clean typographic card with today's date, headline, and custom message/quote.
  - **RSS News Digest**: Newspaper-style headlines from any RSS or Atom feed.
- **Display & Crop Studio**: Interactive pan/zoom cropping locked to each display's exact aspect ratio and orientation (landscape or portrait), with **Fill & Crop** and **Fit Whole Image (letterbox matte)** framing saved per display.
- **Integrated AI Auto-Tagging**: Tags uploaded and imported photos locally with a choice of three models. Search the tags or use them in photo playlists.
- **Effortless Scheduling & Photo Playlists**: Visual 7-day overview + rules supporting One-Time, Daily, Weekly, Monthly, Every-N-Minutes (great for Weather/RSS/Webpages with auto-refresh), and **Photo Rotation Playlists** (filter by favorites or AI tags).
- **Managed displays** pair once and connect outbound. The Rust gateway sends native-size indexed PNGs or JPEGs over WebSockets. The dashboard shows live queue status, confirmed previews and history. Scheduled repeats can skip the physical refresh. See the [device protocol](docs/NODE_PROTOCOL.md).
- **Single container** runs the Rust gateway on port 5001 and a private Python service for SQLite, schedules, image processing, Immich and AI. Use a fresh data directory for this release.

## Quick Start (Docker)

**Build and deploy the hub only for x86-64 (`linux/amd64`).** The same Docker image serves both signed ARM packages to the displays. Each Raspberry Pi runs its agent directly under systemd.

```bash
cp .env.example .env
# Set SECRET_KEY. Configure the dashboard login or a private authenticated proxy.
DOCKER_DEFAULT_PLATFORM=linux/amd64 docker compose up --build -d
```

Open [the dashboard](http://localhost:5001). On first launch, InkyDocker prompts you to choose a dashboard username and password directly in the browser (you can change them later under **Settings → Account & Login**). For access from a Pi, use a reachable HTTPS address. You can still set both `INKY_DASHBOARD_USER` and `INKY_DASHBOARD_PASSWORD` to use HTTP Basic Auth instead, or `INKY_DISABLE_AUTH=true` if an external authenticated reverse proxy protects the dashboard. Behind a reverse proxy such as Dokploy/Traefik, set `INKY_TRUST_PROXY=true` so login rate limiting sees real client IPs. On an isolated test LAN only, `INKY_ALLOW_HTTP=true` permits cleartext enrollment. HTTP disables remote maintenance.

The image runs as UID and GID 65532 by default and supports fresh named volumes. Compose uses a read-only root filesystem, a temporary /tmp and writable `./data` and `./images` directories. For the bind mounts, Compose defaults to container UID and GID 0 with all Linux capabilities dropped. If the directories already belong to a different account, set `INKY_UID` and `INKY_GID` in `.env` to that owner. Keep both directories private.

### Install a Pi display

Use Raspberry Pi Imager to write Raspberry Pi OS Lite Bookworm or Trixie. Choose 32-bit for a Zero W. Either build works on a Zero 2 W. Set Wi-Fi and SSH, then open **Displays → Add Display**. The wizard selects the correct signed package using the OS architecture. Follow the [illustrated setup guide](docs/PI_SETUP.md) for SSH, proxy settings and a first physical test.

### Manage a display

Open **Displays → Manage**. **Overview** puts the controls above the last confirmed image. If a managed Pi is offline, the hub keeps showing its last confirmed image until the Pi confirms a new one.

- **Choose content** opens Library for that display. **Schedule** opens its day planner. The selected display follows you across the hub. If it disappears, choose another display before sending or scheduling.
- **Send once** sends a file directly without adding it to Library. **More** contains orientation, **Show info card** and **Clear screen**.
- **Pi & updates** shows the Pi details available through **View Pi** in Library, plus update and restart controls. Use **Settings** for display configuration and **Send history** to check deliveries.

### Photo quality

After upgrading the hub, install the matching Pi update from **Displays → Manage → Pi & updates**. Once an 800 × 480 Inky Impression with controller AC073TC1A reconnects, open **Library → Crop & Edit → Preview inks**. Choose **Natural** for the original tones, **Enhanced** for gentle contrast and sharpening (default), or **Vivid** for more colour and contrast. Changes apply per photo and display. **Save Only** keeps the settings for the next send. The preview shows the ink pattern. Room lighting and the physical panel affect apparent colour.

The hub corrects orientation, converts embedded colour profiles to sRGB, crops the full-size source, resizes with Lanczos, and dithers once at panel size. The Pi verifies the indexed PNG and passes the seven ink indices to its driver. Other controllers and older agents receive JPEG at quality 95 with full chroma resolution. Crop Studio warns when a crop needs enlarging. Choose **Fit Whole Image** to keep a small source at its native size with a matte.

For a one-display comparison, open **Library → Crop & Edit → Compare with Pimoroni**. Choose **Send Pimoroni Original**, wait for **Displayed**, then choose **Send hub version**. The second version uses the crop and profile currently in the editor, including unsaved edits. Neither test changes the saved photo settings or schedule. **Displays → Manage → Send history** identifies each version.

**Pimoroni Original** reproduces the [Inky 2.7.1 seven-colour example](https://github.com/pimoroni/inky/blob/v2.7.1/examples/7color/image.py) on the hub. It resizes the whole library original with Pillow's default RGB resize and uses the AC073TC1A palette at 0.5 saturation. It skips cropping, colour correction and sharpening. The Pi receives the resulting lossless ink pattern as usual. Other aspect ratios stretch to fit, so use a 5:3 photo at 100% zoom for a landscape comparison with matching framing.

Keep the images volume mounted. The hub reuses finished library photos from `/app/images/rendered` across restarts. The source digest, crop, orientation, geometry, output format, profile and renderer version determine reuse. Draft previews do not write files. Changing framing produces a new version on the next saved preview or send. Deleting the library photo removes the associated renders. One-off uploads only retain the most recent confirmed preview. The data volume retains the delivery queue and latest confirmed frame.

### Optional: Webpage Screenshots (Browserless)
Uncomment the `browserless` service in `docker-compose.yml` (or point **Settings → Browserless URL** to an existing Browserless container).

### Plan a display

From Library, **Crop & Edit → Schedule** saves the crop and opens the day editor with that photo. Tick one or more photos in Library and choose **Schedule this** or **Schedule these** to add just those. Open an Immich album and choose **Rotate whole album** to use all of it. **Add to day** affects only the selected date. Choose **Advanced schedule** in the editor to carry the selection and start time into a separate rule. New album rotations start at three hours in both editors. Schedule times follow the hub time zone, shown when it differs from your browser.

In **Schedule**, choose the display and a day. Drag a photo, widget or page from **Add to the day** onto the day and set its start time, or click it. Choose an Immich album there to pick a single photo from it, or **Whole album** to rotate all of it. Use **New content** to import photos or create a widget. Drop onto an existing row to replace it at the same time.

- Drag one scheduled item onto another to swap their places. The times stay fixed. On touchscreens, drag the grip at the right. With a keyboard, use **Alt + ↑** or **Alt + ↓**. Choose **Undo** to reverse the swap.
- A photo, widget or page stays on the display until the next change. An album changes photos every three hours by default. **Numeric** sorts original filenames so 2.jpg comes before 10.jpg. **Shuffle** cycles through the available photos before repeating.
- A 09:00 album followed by an 18:00 photo changes at 09:00, 12:00 and 15:00. The last album of a one-off day stops rotating at midnight and leaves the last photo on screen. When the same weekly plan continues the next day, rotation continues until its first entry.
- Edits affect only the selected date. **Repeat weekly** applies the whole day to selected weekdays from that date. Other one-off dates stay in place. **Restore usual plan** undoes a date exception. To stop a weekly plan, remove the day's last entry and choose **Clear weekdays…**.
- **Week** shows the seven daily lists. **Month** highlights one-off dates. Select a day to edit it or drop an item onto a date.

Open **Advanced schedules → New Schedule** for explicit time blocks and standalone rules. These run independently of the day planner. A block crossing midnight belongs to its start day. Blocks on the same display can touch but cannot overlap. **Edit timing** changes the interval or window.

- A single photo is sent once at the start. In gaps the screen keeps its last image. No blank or reset command is sent.
- For a webpage or widget, choose a refresh at the start or an interval. Keep **Refresh before sending** checked for current headlines or weather. The last usable capture is kept if a refresh fails.
- Rotate **All photos**, **Pick photos** in the desired order, or choose an **Immich album**. Each block restarts its timer at opening and continues through its own photo list. Intervals run from five minutes to seven days. The default is two hours.

### Control a display from Immich

1. Open **Settings → Immich Album Sync**. Enter the server URL and a read-only key with `album.read`, `asset.read`, `asset.view` and, for originals, [`asset.download`](https://github.com/immich-app/immich/blob/main/server/src/controllers/asset-media.controller.ts). Choose **Original** to preserve the downloaded files, including their metadata. **Preview** uses smaller copies.
2. Select **Save & test Immich**, then **Subscribe**. Testing saves the Immich settings first. InkyDocker copies photos into a local album with the same name. Videos are skipped. A photo in several albums uses one local file.
3. In **Library**, choose the display and open the album under **Albums from Immich**. Its photos work like any other: preview, send, schedule or tick several. To adjust framing, open a photo and choose **Save Only** for that display. Cropping and resizing happen at display time. The local original stays intact.
4. To follow the album itself, choose **Rotate whole album**, set the time, interval and order, then choose **Add to day**. For a favorites filter, use **Schedule → Advanced schedules → New Schedule → Photo Rotation → Immich album**.
5. Add or remove photos in Immich. After a successful sync, the next scheduled refresh uses the current album. The rotation follows the album through renames. Albums with identical names stay separate.

New installations check for changes every 15 minutes. Existing hubs keep their saved interval. Set **Auto-Sync Interval** to zero for manual sync. Use **Sync now** in Library for one album or **Sync All Now** in Settings for all subscriptions. Advanced schedules also offer **Run Now** to display the next photo immediately after syncing.

InkyDocker only reads from Immich. On Immich 3 it checks all pages against the album count before making changes. Failed listings keep the last local album available. Failed downloads defer removals. When a confirmed empty album reaches its next scheduled refresh, InkyDocker clears its own last image and waits for photos to return. A queued album photo removed before the managed Pi collects it is cancelled.

Photos removed from an album leave its rotation. The Library keeps the local copies by default. To clean them up, enable **Delete local copies of photos removed from this album** on that subscription. A copy still used by another subscription stays in the Library. Manually deleting a copy in InkyDocker leaves the original in Immich and the next sync can restore it.

### Automatic photo tagging

Open **Settings → Automatic AI Photo Tagging** and select a size. Selecting a model saves it immediately and starts a background download. New installs use Medium on first upload if you have not picked a size. Existing installs keep their selected size.

| Size | Model | Download | When to choose it |
| --- | --- | ---: | --- |
| Small | [SigLIP 2 Base 256, INT8](https://huggingface.co/onnx-community/siglip2-base-patch16-256-ONNX) | 413 MB | Fast CPU tagging with a vocabulary of 132 everyday subjects and scenes |
| Medium | [Recognize Anything (RAM)](https://github.com/xinyu1205/recognize-anything) | 902 MB | Recommended for everyday albums with several subjects in each photo |
| Large | [RAM++](https://arxiv.org/abs/2310.15200) | 1.86 GB | More detailed recognition when the server has memory to spare |

Medium and Large use [ONNX exports with 4,585 labels and individual label thresholds](https://huggingface.co/CannotFindObject/RAM_ONNX/tree/main). Results depend on the photo. Increasing **Minimum match strength** filters weaker matches. The scale is specific to each model. **Max Tags per Photo** limits AI additions.

Only the selected model downloads from Hugging Face. InkyDocker checks file sizes and SHA-256 hashes, then loads the model locally. Photos stay on your server. Keep `/app/data` mounted as in Compose to reuse verified files in `./data/model_cache` after rebuilding or restarting. Switching models keeps previous downloads on disk. A fresh installation needs network access for the first download of each size.

Uploads wait in the background while the model loads. If preparation fails, check the message in Settings and select **Retry**. The queue lives in memory. After a restart, use **Retag All Photos** to reprocess missed uploads or update old AI tags. Retagging keeps manual and Immich album tags. For older photos, the previous AI tags are identified by their generated description.

After upgrading from OpenCLIP, rebuild once with `DOCKER_DEFAULT_PLATFORM=linux/amd64 docker compose up --build -d` to install ONNX Runtime. Subsequent model switches happen in Settings.

To activate a model on first install or when upgrading from OpenCLIP, set `AI_INITIAL_MODEL=medium`, `INSTALL_AI=true`, `START_TAGGER_WORKER=true` and `AUTO_TAG_ON_UPLOAD=true`. On later restarts the hub prepares the choice saved in Settings if tagging is enabled. It never queues the existing library automatically. Before adding columns to an existing SQLite database the hub saves a verified copy under `/app/data/backups`. Keep that directory private because backups include connection settings.

### Optional: Skip AI Tagging Dependencies (Smaller/Faster Build)
```bash
DOCKER_DEFAULT_PLATFORM=linux/amd64 INSTALL_AI=false docker compose up --build -d
```

## Project Structure

```text
gateway/                # Rust HTTP, WebSocket and dashboard event listener
vendor/inky-protocol/    # Shared messages from rpiinky
backend/
  pi/                   # Pinned signed agent packages and installer
  app.py                # Flask app factory + React SPA static serving
  config.py             # Environment-driven configuration
  models/               # Clean SQLAlchemy 2.0 models (Device, ContentItem, CropConfig, ScheduleRule, AppSettings)
  services/             # Image processing, device HTTP client, ONNX background tagger, scheduler, providers/
  api/                  # REST API (/api/v1/devices, /api/v1/content, /api/v1/schedules, /api/v1/settings)
frontend/               # React 19 + TypeScript + Vite 8 + Tailwind CSS v4 SPA
tests/                  # Pytest unit & API integration tests
```

## Running Tests

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest -v
```

Run `cargo test --locked --manifest-path gateway/Cargo.toml` and `cd frontend && bun install --frozen-lockfile && bun run build` for the gateway and UI. The [browser fixture](tests/browser/library.py) exercises a 5,000-photo library with simulated hardware. See the [release checks](docs/TESTING.md) for the architecture matrix and hardware tests.

### Refresh runtime dependencies

Docker installs only hash-verified Python wheels. Update `requirements.txt` or `requirements-ml.txt` and run `./lock-requirements.sh` with uv (tested with 0.13.15). The script compares Python wheel metadata across platforms without building images. Review the base, CPU and optional CUDA locks together. Build and check the CPU and `INSTALL_AI=false` variants only on `linux/amd64`.

Refresh the Dockerfile manifest digests and the SQLite archive checksum separately. Verify the archive against the [SQLite release checksums](https://www.sqlite.org/download.html) before updating the checksum and version assertion. The runtime has no shell or pip. Use `docker compose logs inkydocker` for diagnostics. Recheck native libraries bundled in wheels as well as the Python package versions. The [render benchmark](benchmarks/README.md) compares Pillow, libvips and Rust.

## Building a new Pi release

For hub-only changes, reuse the signed packages in `backend/pi`. Rebuild both Pi packages (`armhf` for 32-bit Pi OS and `arm64` for 64-bit Pi OS) when the agent, worker, installer or shared protocol changes.

Place `rpiinky`, `inky-node` and `inkydocker` beside each other. On the build machine install Python 3.11+, OpenSSL 3+, Rust, Zig and cargo-zigbuild. Run from this directory

```sh
rustup target add arm-unknown-linux-gnueabihf aarch64-unknown-linux-gnu
python3 build_pi_setup.py
DOCKER_DEFAULT_PLATFORM=linux/amd64 docker compose build
```

Packaging locks the Rust dependencies, checks hashes for the Python wheels and signs a manifest containing both builds. It copies the shared protocol source into `vendor/`. Keep the generated public artifacts, `backend/services/pi_release.json` and protocol together. The Docker build verifies both archives and the signature.

The first package build creates a private Ed25519 key at `~/.local/share/rpiinky/release.key` by default. Keep a private backup. Reuse this key (or specify its location with `--signing-key`) for every update to paired devices. Never add it to a repository, build context or container. A different signing key will fail verification on installed Pis.
