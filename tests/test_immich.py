"""Tests for Immich client, Settings integration, album subscriptions, and playlist cycling."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from io import BytesIO

import httpx
import pytest
from PIL import Image

from backend.extensions import db
from backend.models import AppSettings, ContentItem, ImmichAlbum, ImmichAsset, ScheduleRule
from backend.services.immich_client import (
    ImmichClient,
    ImmichClientError,
    build_local_filename,
    normalize_immich_api_url,
    save_image_bytes_as_jpeg,
)
from backend.services.scheduler_service import execute_schedule_rule
from tests.conftest import make_image_bytes


class FakeImmichClient:
    """In-memory ImmichClient stub for API & sync tests."""

    def __init__(self, albums_map):
        self.albums_map = albums_map
        self.downloads = []

    def test_connection(self):
        return {"ok": True, "ping": {"res": "pong"}, "album_count": len(self.albums_map)}

    def list_albums(self):
        return [
            {
                "id": album_id,
                "album_name": data["album_name"],
                "description": "",
                "asset_count": len(data["assets"]),
                "thumbnail_asset_id": data["assets"][0]["id"] if data["assets"] else None,
                "shared": False,
                "updated_at": None,
            }
            for album_id, data in self.albums_map.items()
        ]

    def get_album(self, album_id):
        data = self.albums_map[album_id]
        return {
            "id": album_id,
            "album_name": data["album_name"],
            "description": "",
            "thumbnail_asset_id": data["assets"][0]["id"] if data["assets"] else None,
            "asset_count": len(data["assets"]),
            "skipped_non_images": 0,
            "assets": list(data["assets"]),
        }

    def get_asset_thumbnail(self, asset_id, size="thumbnail"):
        return make_image_bytes(120, 90).getvalue(), "image/jpeg"

    def download_asset_bytes(self, asset_id, quality="preview"):
        self.downloads.append((asset_id, quality))
        return make_image_bytes(800, 600).getvalue(), "image/jpeg"


def test_normalize_url_and_filename_and_rgba_conversion(tmp_path):
    assert normalize_immich_api_url("192.168.1.10:2283") == "http://192.168.1.10:2283/api"
    assert normalize_immich_api_url("https://immich.home/api/") == "https://immich.home/api"
    with pytest.raises(ImmichClientError):
        normalize_immich_api_url("")

    fname = build_local_filename("abcd-1234-5678", "../../IMG_001.HEIC")
    assert fname.startswith("immich_abcd12345678_")
    assert fname.endswith(".jpg")
    assert ".." not in fname

    buf = BytesIO()
    Image.new("RGBA", (64, 48), (10, 20, 30, 128)).save(buf, format="PNG")
    dest = str(tmp_path / "out.jpg")
    w, h = save_image_bytes_as_jpeg(buf.getvalue(), dest)
    assert (w, h) == (64, 48)
    with Image.open(dest) as img:
        assert img.format == "JPEG"
        assert img.mode == "RGB"


def test_immich_client_http_requests_and_errors(monkeypatch):
    def fake_request(self, method, url, headers=None, params=None):
        assert headers["x-api-key"] == "k-123"
        if url.endswith("/api/server/ping"):
            return httpx.Response(200, json={"res": "pong"})
        if url.endswith("/api/albums") and not params:
            return httpx.Response(200, json=[{"id": "a1", "albumName": "Frame", "assetCount": 2}])
        if url.endswith("/api/albums") and params == {"shared": "true"}:
            return httpx.Response(
                200,
                json=[
                    {"id": "a1", "albumName": "Frame", "assetCount": 2},
                    {"id": "a2", "albumName": "Family", "assetCount": 4, "shared": True},
                ],
            )
        if url.endswith("/api/albums/a1"):
            return httpx.Response(
                200,
                json={
                    "id": "a1",
                    "albumName": "Frame",
                    "assets": [
                        {"id": "p1", "type": "IMAGE", "originalFileName": "one.jpg"},
                        {"id": "v1", "type": "VIDEO", "originalFileName": "clip.mp4"},
                    ],
                },
            )
        return httpx.Response(403, text="Forbidden")

    monkeypatch.setattr(httpx.Client, "request", fake_request)
    c = ImmichClient("192.168.1.20:2283", "k-123")
    res = c.test_connection()
    assert res["ok"] is True
    assert res["album_count"] == 2

    album = c.get_album("a1")
    assert album["asset_count"] == 1
    assert album["skipped_non_images"] == 1

    with pytest.raises(ImmichClientError) as exc:
        c.get_album("missing-perm")
    assert exc.value.status_code == 403


def test_settings_immich_config_preserves_key(client, app):
    resp = client.patch(
        "/api/v1/settings",
        json={
            "immich_url": "http://192.168.1.50:2283/",
            "immich_api_key": "super-secret",
            "immich_download_quality": "preview",
            "immich_sync_interval_minutes": 30,
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()["settings"]
    assert data["immich_url"] == "http://192.168.1.50:2283"
    assert data["immich_has_api_key"] is True
    assert "immich_api_key" not in data

    # Updating interval without re-sending key keeps saved key
    resp = client.patch("/api/v1/settings", json={"immich_sync_interval_minutes": 15})
    assert resp.status_code == 200
    with app.app_context():
        s = AppSettings.get_singleton()
        assert s.immich_api_key == "super-secret"
        assert s.immich_sync_interval_minutes == 15


def test_immich_subscribe_sync_cleanup_and_playlist_cycling(
    client, app, sample_device, monkeypatch
):
    client.patch(
        "/api/v1/settings",
        json={"immich_url": "http://immich:2283", "immich_api_key": "key-1"},
    )

    fake = FakeImmichClient(
        {
            "alb-1": {
                "album_name": "Living Room",
                "assets": [
                    {"id": "img-1", "original_filename": "lake.jpg", "type": "IMAGE"},
                    {"id": "img-2", "original_filename": "mountain.jpg", "type": "IMAGE"},
                ],
            }
        }
    )
    monkeypatch.setattr("backend.services.immich_sync.get_immich_client", lambda **kw: fake)
    monkeypatch.setattr("backend.api.immich.get_immich_client", lambda **kw: fake)

    # Test connection & list albums
    assert client.post("/api/v1/immich/test", json={}).status_code == 200
    albums_resp = client.get("/api/v1/immich/albums")
    assert albums_resp.status_code == 200
    assert albums_resp.get_json()["albums"][0]["subscribed"] is False

    # Thumbnail proxy
    thumb = client.get("/api/v1/immich/thumbnail/img-1")
    assert thumb.status_code == 200
    assert thumb.mimetype == "image/jpeg"

    # Subscribe to album -> copies both photos into ContentItem library with immich tag
    sub_resp = client.post(
        "/api/v1/immich/subscriptions",
        json={"immich_album_id": "alb-1", "remove_deleted": True},
    )
    assert sub_resp.status_code == 200
    sub_data = sub_resp.get_json()
    assert sub_data["imported"] == 2
    assert sub_data["skipped"] == 0
    sub_id = sub_data["subscription"]["id"]
    tag_name = sub_data["subscription"]["tag_name"]
    assert tag_name == "immich:Living Room"

    # Re-sync is idempotent (no duplicate downloads or ContentItems)
    resync = client.post(f"/api/v1/immich/subscriptions/{sub_id}/sync")
    assert resync.status_code == 200
    assert resync.get_json()["imported"] == 0
    assert resync.get_json()["skipped"] == 2
    assert len(fake.downloads) == 2

    # Schedule a playlist rule using the album's tag and verify rotation through both photos
    sent_titles = []
    monkeypatch.setattr(
        "backend.services.scheduler_service.send_content_to_device",
        lambda item, dev, refresh_if_dynamic=True: sent_titles.append(item.title),
    )

    with app.app_context():
        rule = ScheduleRule(
            name="Living Room Rotation",
            device_id=sample_device,
            rule_type="playlist",
            next_run_at=(datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat(),
            interval_minutes=60,
            playlist_tag=tag_name,
        )
        db.session.add(rule)
        db.session.commit()

        assert execute_schedule_rule(rule)["status"] == "success"
        assert execute_schedule_rule(rule)["status"] == "success"
        assert execute_schedule_rule(rule)["status"] == "success"
        assert sent_titles == ["lake", "mountain", "lake"]

    # Remove img-2 from Immich album -> sync cleans up local ContentItem & file
    fake.albums_map["alb-1"]["assets"] = [
        {"id": "img-1", "original_filename": "lake.jpg", "type": "IMAGE"}
    ]
    clean_resp = client.post("/api/v1/immich/sync-all")
    assert clean_resp.status_code == 200
    assert clean_resp.get_json()["removed"] == 1

    with app.app_context():
        assert ImmichAsset.query.count() == 1
        assert ContentItem.query.count() == 1
        remaining = ContentItem.query.first()
        assert os.path.exists(os.path.join(app.config["MEDIA_FOLDER"], remaining.filename))

    # Unsubscribe keeps remaining photo in Library by default
    del_resp = client.delete(f"/api/v1/immich/subscriptions/{sub_id}")
    assert del_resp.status_code == 200
    with app.app_context():
        assert ImmichAlbum.query.count() == 0
        assert ContentItem.query.count() == 1
