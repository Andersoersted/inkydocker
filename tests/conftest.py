"""Shared pytest fixtures for the restructured InkyDocker backend."""

from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image

from backend.app import create_app
from backend.extensions import db
from backend.models import Device


@pytest.fixture()
def app(tmp_path):
    data_dir = tmp_path / "data"
    media_dir = tmp_path / "media"
    thumb_dir = media_dir / "thumbnails"

    test_app = create_app(
        config_overrides={
            "TESTING": True,
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path / 'test.sqlite'}",
            "DATA_FOLDER": str(data_dir),
            "MEDIA_FOLDER": str(media_dir),
            "THUMBNAIL_FOLDER": str(thumb_dir),
            "AUTO_TAG_ON_UPLOAD": False,
            "START_SCHEDULER": False,
            "START_TAGGER_WORKER": False,
            "AUTH_REQUIRED": False,
        }
    )
    yield test_app
    with test_app.app_context():
        db.session.remove()
        db.drop_all()


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def sample_device(app):
    with app.app_context():
        dev = Device(
            friendly_name="Living Room Frame",
            address="192.168.1.50:5000",
            color="#3b82f6",
            orientation="landscape",
            display_name="Inky Impression 7.3",
            resolution="800x480",
            online=True,
        )
        db.session.add(dev)
        db.session.commit()
        return dev.id


def make_image_bytes(width: int = 1200, height: int = 800, color=(40, 120, 200)) -> BytesIO:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG")
    buf.seek(0)
    return buf
