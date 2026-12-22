"""Tests for enhanced recurrent scheduling options and backend security hardening."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from backend.extensions import db
from backend.models import ContentItem
from backend.services import scheduler_service as scheduler
from backend.services.device_client import normalize_device_url
from backend.services.immich_client import ImmichClient, ImmichClientError
from backend.services.providers.widgets import render_rss_widget
from backend.services.time_helpers import compute_next_run, parse_iso_datetime
from backend.services.url_safety import (
    sanitize_image_mime,
    validate_external_url,
    validate_safe_path_id,
)
from tests.conftest import make_image_bytes


def test_day_planner_supports_recurrent_widget_refresh_intervals(app, client, sample_device, monkeypatch):
    with app.app_context():
        widget = ContentItem(
            title="Weather", filename="weather.jpg", kind="widget", widget_type="weather"
        )
        photo = ContentItem(title="Evening", filename="evening.jpg", kind="photo")
        db.session.add_all([widget, photo])
        db.session.commit()
        widget_id, photo_id = widget.id, photo.id

    url = f"/api/v1/schedules/plan/{sample_device}"
    clock = parse_iso_datetime("2027-01-04T06:00")
    sent = []

    monkeypatch.setattr(scheduler, "now_local", lambda: clock)
    monkeypatch.setattr("backend.api.day_plan.now_local", lambda: clock)
    monkeypatch.setattr(
        scheduler,
        "send_content_to_device",
        lambda item, device, refresh_if_dynamic=False, **kw: sent.append(
            (item.title, refresh_if_dynamic)
        ),
    )

    # Plain photos cannot have a within-day repeat interval.
    bad = client.put(
        url,
        json={"date": "2027-01-04", "slots": [{"start": "08:00", "content_id": photo_id, "minutes": 60}]},
    )
    assert bad.status_code == 400

    # Widgets can refresh on a recurring cadence until the next slot.
    resp = client.put(
        url,
        json={
            "date": "2027-01-04",
            "weekdays": [0, 1, 2, 3, 4],
            "slots": [
                {"start": "08:00", "content_id": widget_id, "minutes": 60},
                {"start": "11:00", "content_id": photo_id},
            ],
        },
    )
    assert resp.status_code == 200
    view = client.get(url + "?date=2027-01-04").get_json()
    plan_id = str(view["days"]["2027-01-04"])
    slots = view["plans"][plan_id]["slots"]
    assert slots[0]["kind"] == "widget"
    assert slots[0]["minutes"] == 60
    assert slots[1]["kind"] == "photo"
    assert slots[1]["minutes"] is None

    for hhmm in ("08:00", "09:00", "10:00", "11:00", "12:00"):
        clock = parse_iso_datetime("2027-01-04T" + hhmm)
        scheduler.run_due_schedules(app)

    assert sent == [
        ("Weather", True),
        ("Weather", True),
        ("Weather", True),
        ("Evening", True),
    ]


def test_advanced_playlist_shuffle_cycles_local_photos_without_repeats(app, client, sample_device, monkeypatch):
    sent = []
    monkeypatch.setattr(
        scheduler,
        "send_content_to_device",
        lambda item, *args, **kwargs: sent.append(item.title),
    )

    ids = []
    for name in ("one.jpg", "two.jpg", "three.jpg"):
        r = client.post(
            "/api/v1/content/upload",
            data={"file": (make_image_bytes(), name)},
            content_type="multipart/form-data",
        )
        assert r.status_code == 201
        ids.append(r.get_json()["items"][0]["id"])

    create = client.post(
        "/api/v1/schedules",
        json={
            "name": "Local Shuffle",
            "device_id": sample_device,
            "rule_type": "playlist",
            "playlist_content_ids": ids,
            "playlist_order": "shuffle",
            "interval_minutes": 30,
            "next_run_at": "2027-01-04T09:00",
        },
    )
    assert create.status_code == 201
    sched = create.get_json()["schedule"]
    assert sched["playlist_order"] == "shuffle"

    for _ in range(4):
        assert client.post(f"/api/v1/schedules/{sched['id']}/run").status_code == 200

    # First 3 runs cover all 3 distinct photos before repeating; 4th run differs from 3rd.
    assert set(sent[:3]) == {"one", "two", "three"}
    assert sent[3] != sent[2]

    # Updating playlist_order and rule_type validates properly.
    bad_order = client.patch(f"/api/v1/schedules/{sched['id']}", json={"playlist_order": "bogus"})
    assert bad_order.status_code == 400
    good_order = client.patch(f"/api/v1/schedules/{sched['id']}", json={"playlist_order": "numeric"})
    assert good_order.status_code == 200
    assert good_order.get_json()["schedule"]["playlist_order"] == "numeric"


def test_interval_recurrence_is_dst_safe(monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Copenhagen")
    # 2027-03-28 02:00 jumps to 03:00 (+01:00 -> +02:00).
    before_dst = parse_iso_datetime("2027-03-28T01:30:00+01:00")
    after = compute_next_run(before_dst, "interval", 60)
    assert after is not None
    assert after.isoformat() == "2027-03-28T03:30:00+02:00"


def test_url_and_path_safety_validators():
    assert validate_external_url("https://example.com/feed.xml") == "https://example.com/feed.xml"
    for bad_url in (
        "file:///etc/passwd",
        "javascript:alert(1)",
        "http://127.0.0.1:5001/health",
        "http://localhost/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]:5001/",
        "https://example.com/\r\nInjected: 1",
    ):
        with pytest.raises(ValueError):
            validate_external_url(bad_url)

    assert validate_safe_path_id("abc-123_DEF.4") == "abc-123_DEF.4"
    for bad_id in ("", ".", "..", "../api-keys", "a/b", "id?x=1", "id#frag"):
        with pytest.raises(ValueError):
            validate_safe_path_id(bad_id)

    assert sanitize_image_mime("image/png; charset=utf-8") == "image/png"
    assert sanitize_image_mime("text/html") == "application/octet-stream"
    assert sanitize_image_mime("image/svg+xml", default="image/webp") == "image/webp"

    with pytest.raises(ValueError):
        normalize_device_url("file:///etc/passwd")
    with pytest.raises(ValueError):
        normalize_device_url("http://user:pass@192.168.1.5:5000")


def test_api_security_validation_and_headers(client, monkeypatch):
    # Security headers are attached to responses.
    health = client.get("/health")
    assert health.headers.get("X-Content-Type-Options") == "nosniff"
    assert health.headers.get("Referrer-Policy") == "same-origin"
    assert health.headers.get("X-Frame-Options") == "SAMEORIGIN"

    # Webpage creation rejects unsafe URL schemes and metadata SSRF targets.
    for bad_url in ("file:///etc/passwd", "http://169.254.169.254/latest/meta-data/"):
        resp = client.post("/api/v1/content/webpage", json={"title": "Bad", "url": bad_url})
        assert resp.status_code == 400

    # Immich thumbnail proxy blocks path traversal and sanitizes dangerous MIME types.
    assert client.get("/api/v1/immich/thumbnail/..").status_code in (400, 404)
    fake_client = MagicMock()
    fake_client.get_asset_thumbnail.return_value = (b"<script>alert(1)</script>", "text/html")
    monkeypatch.setattr("backend.api.immich.get_immich_client", lambda: fake_client)
    thumb = client.get("/api/v1/immich/thumbnail/asset-123")
    assert thumb.status_code == 200
    assert thumb.mimetype == "image/webp"
    assert thumb.headers.get("X-Content-Type-Options") == "nosniff"

    # ImmichClient itself rejects path traversal IDs.
    immich = ImmichClient("http://immich.local:2283", "key")
    with pytest.raises(ImmichClientError):
        immich.get_album("../users")
    with pytest.raises(ImmichClientError):
        immich.download_asset_bytes("../secrets")

    # Malformed inputs return 400 rather than 500.
    assert client.post("/api/v1/pi/identify", data="not-json", content_type="application/json").status_code == 400
    assert client.post("/api/v1/pi/setup", data="null", content_type="application/json").status_code == 400
    assert client.post(
        "/api/v1/schedules",
        json={"device_id": "not-an-int", "rule_type": "daily", "next_run_at": "2027-01-04T09:00"},
    ).status_code == 400
    assert client.post(
        "/api/v1/devices/announce",
        json={"port": "not-a-port"},
    ).status_code == 400

    # RSS widget blocks SSRF URLs without making outbound requests.
    called = False

    def fail_client(**kwargs):
        nonlocal called
        called = True
        raise AssertionError("Should not connect to blocked URL")

    monkeypatch.setattr("backend.services.providers.widgets.httpx.Client", fail_client)
    img = render_rss_widget({"feed_url": "http://169.254.169.254/latest/meta-data/", "title": "News"})
    assert img.size == (800, 480)
    assert not called


def test_day_planner_local_photo_rotation_and_adding_images_recurrently(app, client, sample_device, monkeypatch):
    ids = []
    for name in ("morning.jpg", "noon.jpg", "sunset.jpg"):
        r = client.post(
            "/api/v1/content/upload",
            data={"file": (make_image_bytes(), name)},
            content_type="multipart/form-data",
        )
        assert r.status_code == 201
        ids.append(r.get_json()["items"][0]["id"])

    url = f"/api/v1/schedules/plan/{sample_device}"
    clock = parse_iso_datetime("2027-01-04T06:00")
    sent = []

    monkeypatch.setattr(scheduler, "now_local", lambda: clock)
    monkeypatch.setattr("backend.api.day_plan.now_local", lambda: clock)
    monkeypatch.setattr(
        scheduler,
        "send_content_to_device",
        lambda item, *args, **kwargs: sent.append(item.title),
    )

    # Create a recurring Mon-Fri local photo rotation with 2 picked images directly in the Day Planner.
    put = client.put(
        url,
        json={
            "date": "2027-01-04",
            "weekdays": [0, 1, 2, 3, 4],
            "slots": [
                {"start": "08:00", "photo_ids": [ids[0], ids[1]], "minutes": 120, "order": "numeric"},
            ],
        },
    )
    assert put.status_code == 200
    view = client.get(url + "?date=2027-01-04").get_json()
    plan_id = view["days"]["2027-01-04"]
    assert view["days"]["2027-01-05"] == plan_id
    slot = view["plans"][str(plan_id)]["slots"][0]
    assert slot["photo_ids"] == [ids[0], ids[1]]
    assert slot["minutes"] == 120

    for hhmm in ("08:00", "10:00", "12:00"):
        clock = parse_iso_datetime("2027-01-04T" + hhmm)
        assert scheduler.run_due_schedules(app) == 1
    assert sent == ["morning", "noon", "morning"]

    # Add a 3rd image to the same recurring weekly plan.
    updated = client.put(
        url,
        json={
            "date": "2027-01-05",
            "previous": plan_id,
            "weekdays": [0, 1, 2, 3, 4],
            "slots": [
                {"start": "08:00", "photo_ids": ids, "minutes": 120, "order": "shuffle"},
            ],
        },
    )
    assert updated.status_code == 200
    sent.clear()
    for hhmm in ("08:00", "10:00", "12:00"):
        clock = parse_iso_datetime("2027-01-05T" + hhmm)
        assert scheduler.run_due_schedules(app) == 1
    assert set(sent) == {"morning", "noon", "sunset"}

    # All-photos rotation with favorites filter also works in the Day Planner.
    client.patch(f"/api/v1/content/{ids[2]}", json={"favorite": True})
    latest_id = client.get(url + "?date=2027-01-06").get_json()["days"]["2027-01-06"]
    fav_put = client.put(
        url,
        json={
            "date": "2027-01-06",
            "previous": latest_id,
            "weekdays": [2],
            "slots": [
                {"start": "09:00", "playlist_all": True, "playlist_favorites_only": True, "minutes": 180, "order": "numeric"},
            ],
        },
    )
    assert fav_put.status_code == 200
    sent.clear()
    clock = parse_iso_datetime("2027-01-06T09:00")
    assert scheduler.run_due_schedules(app) == 1
    assert sent == ["sunset"]


