# InkyDocker

A small web app for e-ink picture frames (InkyPi-style displays). Upload photos, capture
website screenshots, and schedule what each display shows. Images are tagged
automatically so you can search them.

## Quick start

```bash
git clone https://github.com/Andersoersted/inkydocker.git
cd inkydocker
cp .env.example .env          # optional: set a password, time zone…
docker compose up -d --build
```

Open **http://localhost:5001**, go to **Settings → Add display**, enter the display's IP
address and click **Connect**. That's it — go to the Gallery and start sending pictures.

Your data lives in two folders next to `docker-compose.yml`:

| Folder    | Contents                                         |
|-----------|--------------------------------------------------|
| `images/` | the pictures you upload                          |
| `data/`   | database, screenshots, thumbnails, secret key    |

Back up those two folders and you have everything.

## What you can do

- **Gallery** – upload (button or drag & drop, including HEIC), search by tag or file
  name, mark favourites, crop for a display, send with one click. The display chosen in the
  top bar ("Send to") receives the picture.
- **Screenshots** – capture any web page (a weather dashboard, a calendar…) through a
  [Browserless](https://github.com/browserless/browserless) server, crop it, refresh it and
  send it. Common cookie banners are dismissed automatically.
- **Schedule** – a calendar of what is sent when. Events can repeat daily, weekly or
  monthly, and screenshots can be refreshed just before sending. If a display is offline,
  the send is retried for 15 minutes; repeating events then simply continue next time.
- **Settings** – add, edit and remove displays (with remote update/reboot/backup) and
  tune automatic tagging, including a "test tagging" tool.

### Browserless (only for screenshots)

```bash
docker run -d -p 3000:3000 --restart unless-stopped ghcr.io/browserless/chromium
```

Then enter its address and port on the **Screenshots** page.

## Configuration

All settings are optional environment variables (put them in `.env`):

| Variable                | Default             | Meaning                                         |
|-------------------------|---------------------|-------------------------------------------------|
| `APP_PASSWORD`          | *(empty)*           | Require a password to use the web interface     |
| `TZ`                    | `Europe/Copenhagen` | Time zone for the schedule                      |
| `MAX_UPLOAD_MB`         | `100`               | Largest upload                                  |
| `SESSION_COOKIE_SECURE` | `false`             | Set `true` when served over HTTPS               |
| `SECRET_KEY`            | auto-generated      | Normally created and stored in `data/secret_key`|

Build options (in `.env` or on the command line):

| Variable         | Default | Meaning                                                      |
|------------------|---------|--------------------------------------------------------------|
| `USE_GPU`        | `false` | `true` installs the CUDA build of PyTorch                    |
| `PRELOAD_MODELS` | `small` | Tagging models baked into the image (`small medium large`)   |

Models that are not preloaded are downloaded the first time they are used and kept in the
`models` Docker volume.

## Security

InkyDocker is meant for your home network. Write requests are protected against CSRF,
uploads are validated, and file names cannot escape their folders. If anyone else can reach
the app, set `APP_PASSWORD`. Do not expose it directly to the internet; use a VPN or a
reverse proxy with HTTPS.

## How it works

One container runs four processes (see `supervisord.conf`):

- **web** – Flask app served by gunicorn on port 5001 (`app.py`, `routes/`)
- **worker** – Celery worker that tags images with OpenCLIP (`tasks.py`)
- **scheduler** – sends scheduled pictures and checks display status (`scheduler.py`)
- **redis** – queue between web and worker

```
app.py            app factory, login, error handling
models.py         database tables (+ automatic upgrade of older databases)
routes/           HTTP endpoints, one file per page
services/         the actual work: imaging, devices, sending, schedule, screenshots, tagging
static/js/        one script per page plus app.js (shared helpers)
templates/        HTML pages
tests/            pytest suite with a fake e-ink display
```

Every picture goes through one pipeline (`services/imaging.render_for_device`): apply your
crop (or a centred crop), fit the display's shape, resize, and rotate for portrait displays.

### Development

```bash
python -m venv venv && . venv/bin/activate
pip install -r requirements.txt pytest
python -m pytest tests          # runs without Redis or a GPU
redis-server &                  # then, in separate terminals:
python app.py                   # web interface on :5001
celery -A celery_app.celery worker --pool=solo
python scheduler.py
```

Upgrading from an older InkyDocker keeps your database: missing columns are added on start.
