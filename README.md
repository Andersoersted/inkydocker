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
- **Easy `inky-node` Discovery & Control Panel**: Auto-discover nodes via mDNS, LAN subnet scan, or zero-config self-registration (with a copy-paste setup command & pairing token). Click any connected display to open its live **Node Control Panel** (screen preview, CPU/RAM/disk/temp telemetry, direct image push, clear/info card, orientation, remote update/reboot, and live logs). See [docs/NODE_PROTOCOL.md](docs/NODE_PROTOCOL.md) for the `inky-node` v1 API spec.
- **Single-Container Simplicity**: React 19 + Vite 8 + Tailwind CSS v4 frontend built into a single Python 3.14 + SQLite (WAL) container—no Redis, Celery, or Supervisor required.

## Quick Start (Docker)

```bash
cp .env.example .env
docker compose up --build -d
```

Open `http://localhost:5001`.

### Install a Pi display

1. Open **Displays → New Pi Setup**. Download the 64-bit SD image and flash the `.img.xz` with **Use custom** in Raspberry Pi Imager. This erases the selected card. The hub builds this image from checksum-verified Raspberry Pi OS Lite with a bundled copy of the tested Pi app.
2. Enter an optional display name and Wi-Fi settings, or connect Ethernet. Download **vendor-data**. Before first boot, replace the file named `vendor-data` on the card's `bootfs` drive with that private download. Leave `user-data` in place. The same setup file works on a fresh Raspberry Pi OS Lite Trixie card.
3. Power on with internet access for OS packages and Python dependencies. The installer checks Pimoroni Inky 2.7.1 before rebooting. On the local Pi dashboard, open **Display Information** to verify the driver. If provisioning fails, see `journalctl -u inky-firstboot` and retry using the standalone installer.
4. The Pi announces itself if the configured hub URL accepts a pairing token. With a separate web login, use **Connect by Address** and enter the Pi's LAN address. The hub must be able to reach it on port 80. Keep the Pi on a trusted network.

For an existing Pi, use **Update App & Reboot** on its dashboard. A hub deployment updates the download only. See [Pi release and installation details](docs/NODE_PROTOCOL.md#sd-card-downloads).

### Optional: Webpage Screenshots (Browserless)
Uncomment the `browserless` service in `docker-compose.yml` (or point **Settings → Browserless URL** to an existing Browserless container).

### Plan a display

In **Schedule → New Schedule**, choose a display and **Single photo**, **Webpage or widget**, or **Photo Rotation**. Add content in the Library first. Select a first date, start and end times, and the weekdays when the block opens. A block crossing midnight belongs to its start day. Blocks on the same display can touch but cannot overlap. **Edit timing** changes the interval or window. **Standalone** retains the older one-time and recurring schedules.

- A single photo is sent once at the start. In gaps the screen keeps its last image. No blank or reset command is sent.
- For a webpage or widget, choose a refresh at the start or an interval. Keep **Refresh before sending** checked for current headlines or weather. The last usable capture is kept if a refresh fails.
- Rotate **All photos**, **Pick photos** in the desired order, or choose an **Immich album**. Each block restarts its timer at opening and continues through its own photo list. Intervals run from five minutes to seven days. The default is two hours.

### Rotate a shared Immich album

1. Open **Settings → Immich Album Sync**. Enter the server URL and a key with `album.read`, `asset.read`, `asset.view` and, for originals, [`asset.download`](https://github.com/immich-app/immich/blob/main/server/src/controllers/asset-media.controller.ts). Choose **Original** for full-resolution cropping.
2. Select **Test & Load Albums**, then **Subscribe**. New photos copy into the Library on sync. The default interval is 60 minutes. Zero turns off background sync. **Sync All Now** runs it immediately.
3. In **Library**, open a photo and select the target display. Frame it and choose **Save Only** for each display. Crop coordinates refer to the full, upright source image. Rendering crops first, resizes once to the target resolution, then rotates for portrait hardware.
4. Choose **Schedule → New Schedule → Photo Rotation**, select the display and subscribed album, and set the start time and interval. The default is 120 minutes. Rotation and sync intervals are independent.

Each rotation follows the Immich album ID through renames. A photo removed in Immich leaves the rotation on the next successful sync. The hub retains local copies by default. Optional deletion only applies to photos no other subscription references.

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

After upgrading from OpenCLIP, rebuild once with `docker compose up --build -d` to install ONNX Runtime. Subsequent model switches happen in Settings.

To activate a model on first install or when upgrading from OpenCLIP, set `AI_INITIAL_MODEL=medium`, `INSTALL_AI=true`, `START_TAGGER_WORKER=true` and `AUTO_TAG_ON_UPLOAD=true`. On later restarts the hub prepares the choice saved in Settings if tagging is enabled. It never queues the existing library automatically. Before adding columns to an existing SQLite database the hub saves a verified copy under `/app/data/backups`. Keep that directory private because backups include connection settings.

### Optional: Skip AI Tagging Dependencies (Smaller/Faster Build)
```bash
INSTALL_AI=false docker compose up --build -d
```

## Project Structure

```text
backend/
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
