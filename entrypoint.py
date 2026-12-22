"""Supervise the gateway and the private Gunicorn master without a shell."""

import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time


def main():
    os.umask(0o077)
    for folder in ("data/model_cache", "images/thumbnails"):
        Path(folder).mkdir(parents=True, exist_ok=True)
    media_dir = os.environ.get("MEDIA_FOLDER", "/app/images")
    env = dict(
        os.environ,
        INKY_INTERNAL_TOKEN=secrets.token_hex(32),
        INKY_BACKEND_SOCKET="/tmp/inky-backend.sock",
        INKY_EVENTS_SOCKET="/tmp/inky-events.sock",
        INKY_FRONTEND_DIR=os.environ.get("FRONTEND_DIST_DIR", "/app/frontend/dist"),
        INKY_MEDIA_DIR=media_dir,
        INKY_THUMBNAIL_DIR=os.environ.get("THUMBNAIL_FOLDER", os.path.join(media_dir, "thumbnails")),
    )
    children = []

    def stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        children.append(subprocess.Popen(
            [sys.executable, "-m", "gunicorn", "-c", "/app/gunicorn_config.py", "wsgi:app"], env=env))
        children.append(subprocess.Popen(["/usr/local/bin/inky-gateway"], env=env))
        while True:
            pid, status = os.wait()
            for child in children:
                if child.pid == pid:
                    child.returncode = os.waitstatus_to_exitcode(status)
                    raise SystemExit(f"{child.args[0]} exited unexpectedly ({child.returncode})")
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        for child in children:
            child.terminate()
        deadline = time.monotonic() + 8
        for child in children:
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    main()
