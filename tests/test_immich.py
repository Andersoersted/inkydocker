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
    def fake_request(self, method, url, headers=None, params=None, json=None):
        assert headers["x-api-key"] == "k-123"
        assert method == "GET" and json is None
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


def test_immich_v3_subscribe_and_resync_preserves_photos_on_partial_results(client, app, monkeypatch):
    client.patch("/api/v1/settings", json={
        "immich_url": "http://immich:8080", "immich_api_key": "test-key",
    })
    album = {"id": "family", "albumName": "Family", "assetCount": 3, "shared": True}
    pages = [
        {"items": [{"id": "one", "type": "IMAGE", "originalFileName": "lake.jpg"},
                   {"id": "clip", "type": "VIDEO"}], "nextPage": "2"},
        {"items": [{"id": "two", "type": "IMAGE", "originalFileName": "hill.jpg"}],
         "nextPage": None},
    ]
    searches = []
    downloads = []

    def request(self, method, url, *, headers, params, json=None):
        assert headers["x-api-key"] == "test-key"
        if url == "http://immich:8080/api/albums/family":
            assert method == "GET"
            return httpx.Response(200, json=album)
        if url == "http://immich:8080/api/search/metadata":
            assert method == "POST" and json["albumIds"] == ["family"]
            searches.append(json["page"])
            page = pages[json["page"] - 1]
            # Immich reports the count of this page, not the whole album.
            return httpx.Response(200, json={"assets": {**page, "total": len(page["items"])}})
        assert method == "GET" and url.endswith("/original")
        downloads.append(url.split("/")[-2])
        return httpx.Response(200, content=make_image_bytes(64, 48).getvalue())

    monkeypatch.setattr(httpx.Client, "request", request)
    endpoint = "/api/v1/immich/subscriptions"
    response = client.post(endpoint, json={"immich_album_id": "family", "remove_deleted": True})
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["imported"] == 2
    assert downloads == ["one", "two"]
    assert searches == [1, 2]
    sync_url = f"{endpoint}/{response.get_json()['subscription']['id']}/sync"

    # A missing second page must never trigger deletion or change the album tags.
    album["albumName"] = "Renamed"
    pages[0]["nextPage"] = None
    assert client.post(sync_url).status_code == 400
    with app.app_context():
        assert ImmichAlbum.query.one().last_sync_status == "error"
        assert {a.immich_asset_id for a in ImmichAsset.query.all()} == {"one", "two"}
        assert ContentItem.query.count() == 2
        for item in ContentItem.query.all():
            assert item.tags == "immich:Family"
            assert os.path.isfile(os.path.join(app.config["MEDIA_FOLDER"], item.filename))

    # A confirmed empty album still removes photos when the user opted into deletion.
    album["assetCount"] = 0
    pages[:] = [{"items": [], "nextPage": None}]
    assert client.post(sync_url).get_json()["removed"] == 2
    assert downloads == ["one", "two"]


@pytest.mark.parametrize("assets", [
    {"items": [{"id": "one", "type": "IMAGE"}], "nextPage": "1"},
    {"items": [{"id": "one", "type": "IMAGE"}] * 2, "nextPage": None},
    {"items": [{"id": "one"}, {"id": "two", "type": None}], "nextPage": None},
    {"items": [{"id": "one"}, {"id": "two"}], "count": 3, "nextPage": None},
    {"items": [{"id": "one"}, {"id": "two"}], "nextCursor": "more", "nextPage": None},
    {"items": [], "nextPage": "2"},
    {"items": [{"id": "one", "type": "IMAGE"}, {}], "nextPage": None},
    {"items": None, "nextPage": None},
])
def test_immich_v3_rejects_bad_album_pages(monkeypatch, assets):
    def request(self, method, path, **kwargs):
        if path == "/albums/a1":
            return httpx.Response(200, json={"id": "a1", "assetCount": 2})
        assert path == "/search/metadata" and kwargs["json"]["page"] == 1
        return httpx.Response(200, json={"assets": assets})

    monkeypatch.setattr(ImmichClient, "_request", request)
    with pytest.raises(ImmichClientError):
        ImmichClient("http://immich", "key").get_album("a1")


def test_immich_v3_search_needs_asset_read(monkeypatch):
    def request(self, method, path, **kwargs):
        if path == "/albums/a1":
            return httpx.Response(200, json={"id": "a1", "assetCount": 1})
        return httpx.Response(403)

    monkeypatch.setattr(ImmichClient, "_request", request)
    with pytest.raises(ImmichClientError, match="asset.read") as exc:
        ImmichClient("http://immich", "key").get_album("a1")
    assert exc.value.status_code == 403


def test_immich_client_blocks_remote_changes_before_network(monkeypatch):
    def unexpected_request(*args, **kwargs):
        pytest.fail("A write request reached the Immich transport")

    monkeypatch.setattr(httpx.Client, "request", unexpected_request)
    remote = ImmichClient("http://immich", "key")
    for method in ("DELETE", "PATCH", "PUT", "POST"):
        for path in ("/assets", "/albums/a1", "/albums/a1/assets"):
            with pytest.raises(ImmichClientError, match="only reads"):
                remote._request(method, path)


def test_local_cleanup_is_opt_in_and_waits_for_success(client, app, monkeypatch):
    from pathlib import Path

    def photo(name):
        return {"id": name, "original_filename": name + ".jpg", "type": "IMAGE"}

    albums = {
        "first": {"album_name": "First", "assets": [photo("kept"), photo("old"), photo("shared")]},
        "second": {"album_name": "Second", "assets": [photo("shared")]},
    }
    remote = FakeImmichClient(albums)
    monkeypatch.setattr("backend.services.immich_sync.get_immich_client", lambda **kw: remote)
    endpoint = "/api/v1/immich/subscriptions"
    first = client.post(endpoint, json={"immich_album_id": "first"}).json["subscription"]
    assert first["remove_deleted"] is False
    assert client.post(endpoint, json={"immich_album_id": "second"}).status_code == 200
    url = f"{endpoint}/{first['id']}"
    with app.app_context():
        files = {i.title: Path(app.config["MEDIA_FOLDER"]) / i.filename for i in ContentItem.query.all()}
        assert set(files) == {"kept", "old", "shared"}

    # Default behavior removes membership only. A string must never enable deletion.
    assert client.patch(url, json={"remove_deleted": "false"}).status_code == 400
    albums["first"]["assets"] = [photo("old"), photo("shared")]
    assert client.post(url + "/sync").json["removed"] == 1
    assert files["kept"].is_file()
    assert client.patch(url, json={"remove_deleted": True}).status_code == 200

    # A failed download leaves previous local photos available for rotation until retry.
    albums["first"]["assets"] = [photo("replacement")]
    with monkeypatch.context() as patch:
        patch.setattr(remote, "download_asset_bytes", lambda *a, **k: (b"", "image/jpeg"))
        failed = client.post(url + "/sync").json
        assert failed["errors"] and failed["removed"] == 0
        assert all(p.is_file() for p in files.values())

    result = client.post(url + "/sync").json
    assert result["removed"] == 2 and result["imported"] == 1
    assert not files["old"].exists()
    assert files["shared"].is_file() and files["kept"].is_file()
    with app.app_context():
        assert {i.title for i in ContentItem.query.all()} == {"kept", "shared", "replacement"}
        assert {a.immich_asset_id for a in ImmichAsset.query.all()} == {"shared", "replacement"}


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


def test_original_cropped_before_resize_and_membership_tracks_album(
    client, app, sample_device, monkeypatch
):
    from pathlib import Path
    from backend.models import Device
    from backend.services import immich_sync, scheduler_service
    from backend.services.time_helpers import now_local

    def asset(name):
        return {"id": name, "original_filename": name + ".jpg", "type": "IMAGE"}

    albums = {
        "one": {"album_name": "Family", "assets": [asset("left"), asset("right")]},
        "two": {"album_name": "Family trips", "assets": [asset("unrelated"), asset("left")]},
    }
    fake = FakeImmichClient(albums)
    original = Image.new("RGB", (3200, 1920), "blue")
    original.paste("red", (0, 0, 1600, 1920))
    buffer = BytesIO()
    original.save(buffer, "JPEG", quality=96)
    source = buffer.getvalue()

    def download(asset_id, quality):
        assert quality == "original"
        fake.downloads.append(asset_id)
        return source, "image/jpeg"

    fake.download_asset_bytes = download
    monkeypatch.setattr(immich_sync, "get_immich_client", lambda **kw: fake)
    monkeypatch.setattr(immich_sync, "ImmichClient", lambda **kw: fake)
    queued = []
    app.config.update(AUTO_TAG_ON_UPLOAD=True)
    monkeypatch.setattr(app.extensions["tagging_queue"], "enqueue", queued.append)
    client.patch("/api/v1/settings", json={"immich_url": "http://example.test", "immich_api_key": "test"})
    endpoint = "/api/v1/immich/subscriptions"
    for album in albums:
        assert client.post(endpoint, json={"immich_album_id": album}).status_code == 200
    assert fake.downloads == ["left", "right", "unrelated"]
    assert len(queued) == 3
    with app.app_context():
        item = db.session.get(ContentItem, queued[0])
        assert (Path(app.config["MEDIA_FOLDER"]) / item.filename).read_bytes() == source
        portrait = Device(friendly_name="Portrait", address="test:5050", orientation="portrait",
                          resolution="800x480")
        db.session.add(portrait)
        db.session.commit()
        portrait_id = portrait.id

    content = f"/api/v1/content/{queued[0]}"
    for target, box in [(sample_device, (0, 0, 1500, 900)), (portrait_id, (1850, 0, 900, 1500))]:
        coords = dict(zip(("x", "y", "width", "height"), box))
        assert client.put(content + "/crop", json={"device_id": target, **coords}).status_code == 200

    resized = []
    resize = Image.Image.resize

    def track_resize(image, size, *args, **kwargs):
        resized.append((image.size, size))
        return resize(image, size, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "resize", track_resize)
    for target, expected, channel in [(sample_device, (800, 480), 0), (portrait_id, (480, 800), 2)]:
        response = client.get(f"{content}/preview?device_id={target}")
        with Image.open(BytesIO(response.data)) as rendered:
            assert rendered.size == expected and rendered.getpixel((250, 250))[channel] > 245
    assert resized == [((1500, 900), (800, 480)), ((900, 1500), (480, 800))]

    sends = []

    def sent(address, data, filename, **kwargs):
        with Image.open(BytesIO(data)) as img:
            sends.append((kwargs["extra_data"]["title"], img.size, img.getpixel((400, 240))))

    clock = now_local()
    monkeypatch.setattr(scheduler_service, "now_local", lambda: clock)
    monkeypatch.setattr("backend.services.display_pipeline.send_image_to_device", sent)
    schedule = client.post("/api/v1/schedules", json={
        "device_id": portrait_id, "rule_type": "playlist", "immich_album_id": "one",
        "interval_minutes": 120, "next_run_at": clock.isoformat(),
    })
    assert schedule.status_code == 201
    assert scheduler_service.run_due_schedules(app) == 1
    assert sends[0][0:2] == ("left", (800, 480)) and sends[0][2][2] > 245
    assert resized[-1] == ((900, 1500), (480, 800))

    # After an Immich edit the local copy, tags and crop remain for the other album.
    albums["one"] = {"album_name": "Renamed", "assets": [asset("right"), asset("added")]}
    monkeypatch.setattr(immich_sync, "utcnow", lambda: datetime.now(timezone.utc) + timedelta(hours=2))
    assert immich_sync.sync_due_immich_albums(app) == 2
    assert fake.downloads[-1] == "added" and len(queued) == 4
    assert client.get(content).get_json()["item"]["tags"] == ["immich:Family trips"]
    assert client.get(f"{content}/crop?device_id={portrait_id}").get_json()["crop"]["x"] == 1850
    clock += timedelta(minutes=119)
    assert scheduler_service.run_due_schedules(app) == 0
    for minutes in (1, 120, 120):
        clock += timedelta(minutes=minutes)
        assert scheduler_service.run_due_schedules(app) == 1
    assert [s[0] for s in sends] == ["left", "right", "added", "right"]
    assert client.delete(endpoint + "/1").status_code == 200
    clock += timedelta(minutes=120)
    scheduler_service.run_due_schedules(app)
    assert len(sends) == 4  # Never fall back to the rest of the library.
