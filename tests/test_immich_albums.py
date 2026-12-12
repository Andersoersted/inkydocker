"""One-way album sync, original storage and the actual display queue."""

from datetime import timedelta
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from backend.extensions import db
from backend.models import SendHistory
from backend.services import immich_sync, scheduler_service
from backend.services.time_helpers import now_local, utcnow
from tests.conftest import make_image_bytes
from tests.test_immich import FakeImmichClient
from tests.test_managed_pi import confirm, offer, pair

SUBS = "/api/v1/immich/subscriptions"
SCHEDULES = "/api/v1/schedules"


def photo(name):
    return {"id": name, "original_filename": name + ".jpg"}


@pytest.fixture
def remote(client, monkeypatch):
    fake = FakeImmichClient({
        "a": {"album_name": "Family, 2026", "assets": [photo("blue")]},
        "b": {"album_name": "Family, 2026", "assets": [photo("red")]},
    })
    monkeypatch.setattr(immich_sync, "get_immich_client", lambda **kw: fake)
    monkeypatch.setattr(immich_sync, "ImmichClient", lambda **kw: fake)
    settings = client.patch("/api/v1/settings", json={
        "immich_url": "http://example.test", "immich_api_key": "test-key",
    }).json["settings"]
    assert settings["immich_sync_interval_minutes"] == 15
    return fake


def subscribe(client, album):
    response = client.post(SUBS, json={"immich_album_id": album})
    assert response.status_code == 200 and not response.json["errors"]
    return f"{SUBS}/{response.json['subscription']['id']}"


def rotate(client, device_id, **kwargs):
    response = client.post(SCHEDULES, json={
        "device_id": device_id, "rule_type": "playlist", "immich_album_id": "a",
        "interval_minutes": 5, "next_run_at": now_local().isoformat(), **kwargs,
    })
    assert response.status_code == 201
    return f"{SCHEDULES}/{response.json['schedule']['id']}/run"


def albums(client):
    return {s["immich_album_id"]: s for s in client.get(SUBS).json["subscriptions"]}


def test_library_membership_and_timed_rotation_follow_remote_ids(
    app, client, sample_device, remote, monkeypatch
):
    subscribe(client, "a")
    subscribe(client, "b")
    initial = albums(client)
    a, b = initial["a"], initial["b"]
    assert a["name"] == b["name"] == "Family, 2026"
    assert a["content_ids"] != b["content_ids"] and a["asset_count"] == 1
    assert a["last_synced_at"].endswith("+00:00")
    blue, = a["content_ids"]
    client.patch(f"/api/v1/content/{blue}", json={"tags": ["Custom"]})
    assert albums(client)["a"]["content_ids"] == [blue]
    rotate(client, sample_device)
    sent = []
    monkeypatch.setattr("backend.services.display_pipeline.send_image_to_device",
                        lambda *args, **kw: sent.append(kw["extra_data"]["title"]))
    clock = now_local()
    monkeypatch.setattr(scheduler_service, "now_local", lambda: clock)
    assert scheduler_service.run_due_schedules(app) == 1
    assert sent == ["blue"]

    remote.albums_map["a"] = {"album_name": "Coast", "assets": [photo("green"), photo("gold")]}
    tick = utcnow() + timedelta(minutes=14)
    monkeypatch.setattr(immich_sync, "utcnow", lambda: tick)
    assert immich_sync.sync_due_immich_albums(app) == 0
    tick += timedelta(minutes=1)
    assert immich_sync.sync_due_immich_albums(app) == 2
    latest = albums(client)
    assert latest["a"]["name"] == "Coast" and latest["a"]["asset_count"] == 2
    assert blue not in latest["a"]["content_ids"]
    assert latest["b"]["content_ids"] == b["content_ids"]
    assert client.get(f"/api/v1/content/{blue}").status_code == 200
    assert client.get(SCHEDULES).json["schedules"][0]["name"] == "Coast rotation"
    for _ in range(3):
        clock += timedelta(minutes=5)
        assert scheduler_service.run_due_schedules(app) == 1
    assert sent == ["blue", "green", "gold", "green"]

    # Re-adding a retained file reuses its local ID, tags and crop settings.
    remote.albums_map["a"]["assets"] = [photo("blue")]
    client.patch("/api/v1/settings", json={"immich_sync_interval_minutes": 0})
    tick += timedelta(days=1)
    assert immich_sync.sync_due_immich_albums(app) == 0
    assert client.post("/api/v1/immich/sync-all").json["synced"] == 2
    assert albums(client)["a"]["content_ids"] == [blue]
    assert len(remote.downloads) == 4


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "HEIF", "WEBP"])
def test_original_is_exact_and_crop_view_is_browser_readable(
    app, client, remote, monkeypatch, fmt
):
    buf = BytesIO()
    exif = Image.Exif()
    if fmt == "JPEG":
        exif[274] = 6
    Image.new("RGB", (96, 64), "orange").save(buf, fmt, exif=exif.tobytes())
    source = buf.getvalue()
    monkeypatch.setattr(remote, "download_asset_bytes", lambda *a, **k: (source, "image"))
    subscribe(client, "a")
    item, = client.get("/api/v1/content").json["items"]
    assert (Path(app.config["MEDIA_FOLDER"]) / item["filename"]).read_bytes() == source
    assert (item["width"], item["height"]) == ((64, 96) if fmt == "JPEG" else (96, 64))
    view = client.get(item["media_url"])
    assert view.mimetype in ("image/jpeg", "image/png", "image/webp")
    assert client.get(item["thumbnail_url"]).mimetype == "image/webp"


def test_preview_is_upgraded_in_place_and_source_replacement_is_synced(
    client, remote, monkeypatch
):
    client.patch("/api/v1/settings", json={"immich_download_quality": "preview"})
    sub = subscribe(client, "a")
    original, = albums(client)["a"]["content_ids"]
    client.patch("/api/v1/settings", json={"immich_download_quality": "original"})
    assert not client.post(sub + "/sync").json["errors"]
    assert remote.downloads == [("blue", "preview"), ("blue", "original")]
    previous = client.get(f"/api/v1/content/{original}").json["item"]
    revised = make_image_bytes(64, 48, "green").getvalue()
    remote.albums_map["a"]["assets"][0]["checksum"] = "changed"
    monkeypatch.setattr(remote, "download_asset_bytes", lambda *a, **k: (revised, "image/jpeg"))
    assert not client.post(sub + "/sync").json["errors"]
    assert albums(client)["a"]["content_ids"] == [original]
    item = client.get(f"/api/v1/content/{original}").json["item"]
    assert client.get(item["media_url"]).data == revised
    assert item["thumbnail_url"] != previous["thumbnail_url"]


def test_original_upgrade_rescales_immich_crop_and_clears_old_renders(
    app, client, remote, sample_device, monkeypatch
):
    client.patch("/api/v1/settings", json={"immich_download_quality": "preview"})
    subscription = subscribe(client, "a")
    cid, = albums(client)["a"]["content_ids"]
    path = f"/api/v1/content/{cid}"
    crop = dict(x=10, y=20, width=500, height=300, device_id=sample_device, photo_profile="natural")
    assert client.put(path + "/crop", json=crop).status_code == 200
    assert client.get(path + f"/preview?device_id={sample_device}").status_code == 200
    renders = Path(app.config["MEDIA_FOLDER"]) / "rendered"
    assert len(list(renders.rglob("*.jpg"))) == 1
    original = make_image_bytes(3200, 2400).getvalue()
    monkeypatch.setattr(remote, "download_asset_bytes", lambda *a, **k: (original, "image/jpeg"))
    client.patch("/api/v1/settings", json={"immich_download_quality": "original"})
    assert not client.post(subscription + "/sync").json["errors"]
    assert not list(renders.rglob("*.jpg"))
    saved = client.get(path + f"/crop?device_id={sample_device}").json["crop"]
    assert saved["photo_profile"] == "natural"
    assert [saved[k] for k in ("x", "y", "width", "height")] == [40, 80, 2000, 1200]


def test_offline_pi_does_not_receive_a_removed_photo_and_resumes_after_empty(
    client, app, remote
):
    token, route = pair(client)
    sub = subscribe(client, "a")
    run = rotate(client, int(route.split("/")[-1]))
    assert client.post(run).json["status"] == "success"
    remote.albums_map["a"]["assets"] = [photo("green")]
    assert client.post(sub + "/sync").json["removed"] == 1
    assert offer(client, token) is None
    with app.app_context():
        assert SendHistory.query.one().status == "superseded"
    client.post(run)
    frame = offer(client, token)
    confirm(client, token, frame)
    remote.albums_map["a"]["assets"] = []
    client.post(sub + "/sync")
    assert albums(client)["a"]["content_ids"] == []
    assert client.post(run).json["status"] == "waiting"
    clear = offer(client, token)
    assert Image.open(BytesIO(confirm(client, token, clear))).getextrema() == ((255, 255),) * 3
    assert client.post(run).json["status"] == "waiting"
    assert offer(client, token) is None
    remote.albums_map["a"]["assets"] = [photo("red")]
    client.post(sub + "/sync")
    assert client.post(run).json["status"] == "success"
    assert offer(client, token) is not None


def test_empty_album_never_clears_a_manual_frame(client, remote):
    token, route = pair(client)
    sub = subscribe(client, "a")
    run = rotate(client, int(route.split("/")[-1]), name="My label")
    client.post(run)
    client.post(route + "/upload", data={"file": (make_image_bytes(), "manual.jpg")})
    manual = offer(client, token)
    assert manual["force"]
    remote.albums_map["a"] = {"album_name": "Renamed", "assets": []}
    client.post(sub + "/sync")
    assert client.get(SCHEDULES).json["schedules"][0]["name"] == "My label"
    assert client.post(run).json["status"] == "waiting"
    assert offer(client, token)["id"] == manual["id"]
    confirm(client, token, manual)
    assert client.post(run).json["status"] == "waiting"
    assert offer(client, token) is None


def test_upgrade_preserves_crops_and_schedules_and_fetches_original_once(
    app, client, sample_device, remote
):
    from sqlalchemy import text
    from backend.app import create_app

    sub = subscribe(client, "a")
    content_id, = albums(client)["a"]["content_ids"]
    client.patch("/api/v1/settings", json={"immich_sync_interval_minutes": 37})
    crop = f"/api/v1/content/{content_id}/crop"
    assert client.put(crop, json={
        "device_id": sample_device, "x": 40, "y": 10, "width": 500, "height": 300
    }).status_code == 200
    rotate(client, sample_device)
    with app.app_context():
        for table, columns in {
            "content_items": ["immich_asset_id", "immich_quality", "immich_checksum"],
            "send_history": ["immich_album_id"],
        }.items():
            for column in columns:
                db.session.execute(text(f"ALTER TABLE {table} DROP COLUMN {column}"))
        db.session.commit()

    upgraded = create_app(config_overrides=dict(app.config)).test_client()
    assert len(list((Path(app.config["DATA_FOLDER"]) / "backups").glob("*.sqlite"))) == 1
    assert upgraded.get("/api/v1/settings").json["settings"]["immich_sync_interval_minutes"] == 37
    assert albums(upgraded)["a"]["content_ids"] == [content_id]
    assert not upgraded.post(sub + "/sync").json["errors"]
    assert upgraded.post(sub + "/sync").json["skipped"] == 1
    assert len(remote.downloads) == 2  # initial import, then a single upgrade
    assert albums(upgraded)["a"]["content_ids"] == [content_id]
    assert upgraded.get(crop + f"?device_id={sample_device}").json["crop"]["x"] == 40
    assert upgraded.get(SCHEDULES).json["schedules"][0]["immich_album_id"] == "a"


def test_empty_album_clears_legacy_display_only_once(client, sample_device, remote, monkeypatch):
    actions = []
    monkeypatch.setattr("backend.services.display_pipeline.send_image_to_device", lambda *a, **k: None)
    monkeypatch.setattr(scheduler_service, "trigger_node_action",
                        lambda address, action, **kw: actions.append(action))
    sub = subscribe(client, "a")
    run = rotate(client, sample_device)
    assert client.post(run).json["status"] == "success"
    remote.albums_map["a"]["assets"] = []
    client.post(sub + "/sync")
    assert client.post(run).json["status"] == "waiting"
    assert client.post(run).json["status"] == "waiting"
    assert actions == ["clear"]


def test_removing_current_photo_continues_cycle_from_its_position(
    client, remote, sample_device, monkeypatch
):
    remote.albums_map["a"]["assets"] = [photo("a"), photo("b"), photo("c")]
    sub = subscribe(client, "a")
    run = rotate(client, sample_device)
    sent = []
    monkeypatch.setattr("backend.services.display_pipeline.send_image_to_device",
                        lambda *args, **kw: sent.append(kw["extra_data"]["title"]))
    client.post(run)
    client.post(run)
    remote.albums_map["a"]["assets"] = [photo("a"), photo("c"), photo("d")]
    client.post(sub + "/sync")
    for _ in range(3):
        client.post(run)
    assert sent == ["a", "b", "c", "d", "a"]
