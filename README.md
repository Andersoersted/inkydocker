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

Use Raspberry Pi Imager to write Raspberry Pi OS Lite (64-bit). Set a username, password and Wi-Fi, then enable SSH with password authentication. Boot the Pi. Open **Displays → Add Display** to find it by hostname or IP and install over SSH. The wizard handles installation, pairing and the restart. No SD card file copying is needed.

**[Follow the illustrated setup guide](docs/PI_SETUP.md)** for screenshots, troubleshooting, hub networking and the optional Mac Terminal method.

The Pi retains a read-only local status page with its current image. Manage content, schedules and tested software updates in the hub. Keep the Pi on a trusted network. Protect the hub with HTTPS and a login.

### Optional: Webpage Screenshots (Browserless)
Uncomment the `browserless` service in `docker-compose.yml` (or point **Settings → Browserless URL** to an existing Browserless container).

### Plan a display

In **Schedule → New Schedule**, choose a display and **Single photo**, **Webpage or widget**, or **Photo Rotation**. Add content in the Library first. Select a first date, start and end times, and the weekdays when the block opens. A block crossing midnight belongs to its start day. Blocks on the same display can touch but cannot overlap. **Edit timing** changes the interval or window. **Standalone** retains the older one-time and recurring schedules.

- A single photo is sent once at the start. In gaps the screen keeps its last image. No blank or reset command is sent.
- For a webpage or widget, choose a refresh at the start or an interval. Keep **Refresh before sending** checked for current headlines or weather. The last usable capture is kept if a refresh fails.
- Rotate **All photos**, **Pick photos** in the desired order, or choose an **Immich album**. Each block restarts its timer at opening and continues through its own photo list. Intervals run from five minutes to seven days. The default is two hours.

### Control a display from Immich

1. Open **Settings → Immich Album Sync**. Enter the server URL and a read-only key with `album.read`, `asset.read`, `asset.view` and, for originals, [`asset.download`](https://github.com/immich-app/immich/blob/main/server/src/controllers/asset-media.controller.ts). Choose **Original** to preserve the downloaded files, including their metadata. **Preview** uses smaller copies.
2. Select **Test & Load Albums**, then **Subscribe**. InkyDocker copies photos into a local album with the same name. Videos are skipped. A photo in several albums uses one local file.
3. In **Library**, select the display and open the album. To adjust framing, open a photo and choose **Save Only** for that display. Cropping and resizing happen at display time. The local original stays intact.
4. Choose **Rotate album** and set the timing. Leave **Favorites only** off to rotate every photo. You can also use **Schedule → New Schedule → Photo Rotation → Immich album**.
5. Add or remove photos in Immich. After a successful sync, the next scheduled refresh uses the current album. The rotation follows the album through renames. Albums with identical names stay separate.

New installations check for changes every 15 minutes. Existing hubs keep their saved interval. Set **Auto-Sync Interval** to zero for manual sync. Use **Sync now** in Library for one album or **Sync All Now** in Settings for all subscriptions. To display the next photo immediately after syncing, use **Run Now** on the schedule. The default rotation interval is two hours.

InkyDocker only reads from Immich. On Immich 3 it checks all pages against the album count before making changes. Failed listings keep the last local album available. Failed downloads defer removals. When a confirmed empty album reaches its next scheduled refresh, InkyDocker clears its own last image and waits for photos to return. A queued album photo removed before the managed Pi collects it is cancelled.

Photos removed from an album leave its rotation. The Library keeps the local copies by default. To clean them up, enable **Delete local copies of photos removed from this album** on that subscription. A copy still used by another subscription stays in the Library. Manually deleting a copy in InkyDocker leaves the original in Immich and the next sync can restore it.

**Upgrading an existing hub** · InkyDocker backs up SQLite before adding the source fields. The first sync can download previously converted photos again to store their original bytes. Allow space for the staged downloads. Existing photo IDs, crop settings and schedules are retained.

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
