"""Test fixtures: an isolated app instance and a fake e-ink display."""
import io
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class FakeDisplay:
    """Pretends to be an InkyPi-style display on localhost."""

    def __init__(self, resolution=(800, 480)):
        self.resolution = resolution
        self.received = []  # decoded PIL images
        self.fail = False
        display = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/display_info":
                    self._reply(200, {"model": "Inky Impression", "colour": "7 colour",
                                      "resolution": list(display.resolution)})
                else:
                    self._reply(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length)
                if self.path != "/send_image":
                    self._reply(200, {"status": "ok"})
                    return
                if display.fail:
                    self._reply(500, {"error": "panel busy"})
                    return
                boundary = self.headers["Content-Type"].split("boundary=")[1].encode()
                for part in raw.split(b"--" + boundary):
                    if b'name="file"' in part:
                        body = part.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n", 1)[0]
                        display.received.append(Image.open(io.BytesIO(body)))
                self._reply(200, {"status": "ok"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture()
def display():
    d = FakeDisplay()
    yield d
    d.close()


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("IMAGE_DIR", str(tmp_path / "images"))
    import importlib

    import config

    importlib.reload(config)
    from app import create_app
    from models import db

    class TestConfig(config.Config):
        TESTING = True
        WTF_CSRF_ENABLED = False

    application = create_app(TestConfig)
    # Background tagging needs Redis; record calls instead.
    import tasks

    queued = []
    monkeypatch.setattr(tasks.tag_image, "delay", lambda name: queued.append(name))
    application.queued = queued
    yield application
    with application.app_context():
        db.session.remove()
        db.engine.dispose()


@pytest.fixture()
def client(app):
    return app.test_client()


def make_image(size=(1200, 800), color=(200, 30, 30), fmt="JPEG", exif_orientation=None):
    img = Image.new("RGB", size, color)
    # A marker in the top-left corner so tests can check rotation/cropping.
    img.paste((0, 0, 255), (0, 0, size[0] // 4, size[1] // 4))
    buf = io.BytesIO()
    if exif_orientation:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        img.save(buf, fmt, exif=exif)
    else:
        img.save(buf, fmt)
    buf.seek(0)
    return buf
