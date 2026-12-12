"""Local end-to-end Library test with a real gateway and agent, artificial images and a fake panel.

From the hub root, build the frontend and both Rust debug binaries. Install
playwright-core in the Node search path and point CHROMIUM at a local Chromium.
Run python -m tests.browser.library. Optional variables FRONTEND_DIST_DIR,
RPIINKY_DIR and SCREENSHOTS select the build, Pi checkout and evidence folder.
"""

from contextlib import ExitStack
import hashlib
import logging
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time

from PIL import Image, ImageDraw
from werkzeug.serving import make_server

from backend.app import create_app
from backend.extensions import db
from backend.models import ContentItem, Device, ImmichAlbum, ImmichAsset, PiLink
from backend.services.image_processing import create_thumbnail
from backend.services.time_helpers import utcnow


ROOT = Path(__file__).resolve().parents[2]
PI = Path(os.environ.get("RPIINKY_DIR", ROOT.parent / "rpiinky")).resolve()


def fixture(tmp):
    media = tmp / "media"
    thumbs = media / "thumbnails"
    dist = Path(os.environ.get("FRONTEND_DIST_DIR", ROOT / "frontend/dist")).resolve()
    assert (dist / "index.html").is_file(), "Build the frontend first"
    app = create_app(config_overrides={
        "TESTING": True, "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp / 'test.sqlite'}",
        "FRONTEND_DIST_DIR": str(dist), "DATA_FOLDER": str(tmp),
        "MEDIA_FOLDER": str(media), "THUMBNAIL_FOLDER": str(thumbs),
        "START_SCHEDULER": False, "AUTO_TAG_ON_UPLOAD": False, "START_TAGGER_WORKER": False,
        "IMMICH_URL": "", "IMMICH_API_KEY": "", "AI_INITIAL_MODEL": "",
    })
    for index, sky in enumerate(("#acd9dc", "#edbc80", "#cfc2d6")):
        image = Image.new("RGB", (800, 480), sky)
        draw = ImageDraw.Draw(image)
        center = 180 + index * 205
        draw.ellipse((center - 65, 50, center + 65, 180), fill="#fff3cd")
        draw.polygon([(0, 330), (270, 120), (590, 370), (800, 250), (800, 480), (0, 480)], fill="#406472")
        draw.polygon([(0, 250), (430, 390), (670, 230), (800, 280), (800, 480), (0, 480)], fill="#25484c")
        original = tmp / f"source{index}.jpg"
        image.save(original)
        create_thumbnail(str(original), str(tmp / f"thumb{index}.webp"))

    token = "pair_" + secrets.token_urlsafe(32)
    with app.app_context():
        now = utcnow()
        records = []
        for i in range(1, 5001):
            os.link(tmp / f"source{i % 3}.jpg", media / f"{i}.jpg")
            os.link(tmp / f"thumb{i % 3}.webp", thumbs / f"{i}.webp")
            records.append(dict(id=i, title=f"Landscape {i:04}", filename=f"{i}.jpg",
                                created_at=now, kind="photo", favorite=i == 1, tags="mountains"))
        db.session.execute(db.insert(ContentItem), records)
        db.session.add(ImmichAlbum(id=1, name="Landscapes", tag_name="immich:Landscapes",
                                   immich_album_id="landscapes", asset_count=2))
        db.session.add(PiLink(name="Studio", key_hash=hashlib.sha256(token.encode()).hexdigest()))
        db.session.flush()
        for i in (1, 2):
            db.session.add(ImmichAsset(album_id=1, immich_asset_id=f"asset{i}", content_id=i))
        db.session.commit()
    return app, token


def stop(child):
    child.terminate()
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def main(tmp):
    log = logging.getLogger("inkydocker.delivery")
    log.setLevel(logging.INFO)
    log.addHandler(logging.StreamHandler())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        bind = f"127.0.0.1:{sock.getsockname()[1]}"
    os.environ.update(INKY_INTERNAL_TOKEN=secrets.token_urlsafe(32),
                      INKY_EVENTS_SOCKET=str(tmp / "events.sock"),
                      INKY_BACKEND_SOCKET=str(tmp / "app.sock"))
    url = f"http://{bind}"
    app, token = fixture(tmp)
    mode = tmp / "panel-mode"
    mode.write_text("ok")
    with ExitStack() as stack:
        server = stack.enter_context(make_server(f"unix://{tmp}/app.sock", 0, app, threaded=True))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        stack.callback(server.shutdown)
        gateway = subprocess.Popen([ROOT / "gateway/target/debug/inky-gateway"],
                                   env=dict(os.environ, INKY_BIND=bind))
        stack.callback(stop, gateway)
        agent = subprocess.Popen([PI / "target/debug/rpiinky"], env={
            "PATH": os.environ["PATH"], "INKY_MODE": "managed", "INKY_BIND": "127.0.0.1:0",
            "INKY_PYTHON": sys.executable, "INKY_WORKER": str(PI / "tests/fake_panel.py"),
            "INKY_STATE_DIR": str(tmp / "agent"), "INKY_HUB_URL": url, "INKY_INSECURE_LAN": "1",
            "INKY_PAIRING_TOKEN": token, "INKY_FAKE_MODE_FILE": str(mode), "INKY_FAKE_DELAY": "1",
            "INKY_FAKE_LOG": str(tmp / "refreshes"),
            "INKY_FAKE_INDEXED": "1",
        })
        stack.callback(stop, agent)
        for _ in range(150):
            with app.app_context():
                if db.session.scalar(db.select(Device.online)):
                    break
            time.sleep(.1)
        else:
            raise TimeoutError("The simulated display did not connect")
        subprocess.run(["node", str(Path(__file__).with_suffix(".cjs")), url, str(mode)], check=True)
        # One ordinary send and two explicit comparison sends.
        assert len((tmp / "refreshes").read_text().splitlines()) == 3


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="library-", dir="/tmp") as work:
        main(Path(work))
