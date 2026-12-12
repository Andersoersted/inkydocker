# InkyDocker

A clean, modern Docker application for controlling networked e-ink displays (such as Raspberry Pi + Pimoroni Inky Impression frames).

## Features

- **Unified Content Library**: Manage uploaded photos (JPEG, PNG, WebP, GIF, HEIC), live webpage snapshots (via Browserless), and built-in **Smart Widgets** in one place.
- **Built-in Smart Widgets** (high-contrast e-ink typography, zero external API keys):
  - **Weather Dashboard**: Live local weather + 4-day forecast powered by Open-Meteo.
  - **Editorial Note & Date**: Clean typographic card with today's date, headline, and custom message/quote.
  - **RSS News Digest**: Newspaper-style headlines from any RSS or Atom feed.
- **Display & Crop Studio**: Interactive pan/zoom cropping locked to each display's exact aspect ratio and orientation (landscape or portrait), with **Fill & Crop** and **Fit Whole Image (letterbox matte)** framing saved per display.
- **Integrated AI Auto-Tagging**: Automatically tags uploaded photos in the background using OpenCLIP (`small` / `medium` / `large`), with one-click retagging and instant tag search.
- **Effortless Scheduling & Photo Playlists**: Visual 7-day overview + rules supporting One-Time, Daily, Weekly, Monthly, Every-N-Minutes (great for Weather/RSS/Webpages with auto-refresh), and **Photo Rotation Playlists** (filter by favorites or AI tags).
- **Easy `inky-node` Discovery & Control Panel**: Auto-discover nodes via mDNS, LAN subnet scan, or zero-config self-registration (with a copy-paste setup command & pairing token). Click any connected display to open its live **Node Control Panel** (screen preview, CPU/RAM/disk/temp telemetry, direct image push, clear/info card, orientation, remote update/reboot, and live logs). See [docs/NODE_PROTOCOL.md](docs/NODE_PROTOCOL.md) for the modernized `inky-node` v1 API spec (with legacy `rpiinky` fallback).
- **Single-Container Simplicity**: React 19 + Vite + Tailwind CSS v4 frontend built into a single lightweight Python 3.12 container—no Redis, Celery, or Supervisor required.

## Quick Start (Docker)

```bash
cp .env.example .env
docker compose up --build -d
```

Open `http://localhost:5001`.

### Optional: Webpage Screenshots (Browserless)
Uncomment the `browserless` service in `docker-compose.yml` (or point **Settings → Browserless URL** to an existing Browserless container).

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
  services/             # Image processing, device HTTP client, OpenCLIP background tagger, scheduler, providers/
  api/                  # REST API (/api/v1/devices, /api/v1/content, /api/v1/schedules, /api/v1/settings)
frontend/               # React 19 + TypeScript + Vite 6 + Tailwind CSS v4 SPA
tests/                  # Pytest unit & API integration tests
```

## Running Tests

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest -v
```
