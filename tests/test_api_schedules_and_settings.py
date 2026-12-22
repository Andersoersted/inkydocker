"""API tests for schedules, photo-rotation playlists, and app settings."""

from __future__ import annotations

from datetime import timedelta
from unittest.mock import MagicMock

from backend.services.scheduler_service import run_due_schedules
from backend.services.time_helpers import now_local
from tests.conftest import make_image_bytes


def test_schedule_recurring_and_playlist_rotation(client, app, sample_device, monkeypatch):
    sent_titles = []

    def fake_send(address, image_bytes, filename, extra_data=None, timeout=120.0):
        sent_titles.append((extra_data or {}).get("title"))
        return MagicMock(status_code=200)

    monkeypatch.setattr("backend.services.display_pipeline.send_image_to_device", fake_send)

    # Upload 2 photos
    r1 = client.post(
        "/api/v1/content/upload",
        data={"file": (make_image_bytes(800, 480), "photo_a.jpg")},
        content_type="multipart/form-data",
    )
    r2 = client.post(
        "/api/v1/content/upload",
        data={"file": (make_image_bytes(800, 480), "photo_b.jpg")},
        content_type="multipart/form-data",
    )
    id1 = r1.get_json()["items"][0]["id"]
    id2 = r2.get_json()["items"][0]["id"]
    client.patch(f"/api/v1/content/{id1}", json={"favorite": True, "tags": ["nature"]})
    client.patch(f"/api/v1/content/{id2}", json={"favorite": True, "tags": ["nature"]})

    # Create a due playlist rule
    past = (now_local() - timedelta(minutes=1)).isoformat()
    pl_resp = client.post(
        "/api/v1/schedules",
        json={
            "name": "Favorite Rotation",
            "device_id": sample_device,
            "rule_type": "playlist",
            "next_run_at": past,
            "interval_minutes": 60,
            "playlist_favorites_only": True,
            "playlist_tag": "nature",
        },
    )
    assert pl_resp.status_code == 201
    pl_id = pl_resp.get_json()["schedule"]["id"]

    # First run sends photo_a, second manual run rotates to photo_b
    assert run_due_schedules(app) == 1
    run2 = client.post(f"/api/v1/schedules/{pl_id}/run")
    assert run2.status_code == 200
    assert sent_titles == ["photo a", "photo b"]

    # Skip next occurrence works on recurring rules
    skip_resp = client.post(f"/api/v1/schedules/{pl_id}/skip")
    assert skip_resp.status_code == 200

    # Delete schedule
    assert client.delete(f"/api/v1/schedules/{pl_id}").status_code == 200


def test_settings_and_health(client):
    assert client.get("/health").status_code == 200

    get_resp = client.get("/api/v1/settings")
    assert get_resp.status_code == 200
    assert get_resp.get_json()["settings"]["ai_enabled"] is True

    patch_resp = client.patch(
        "/api/v1/settings",
        json={
            "browserless_url": "http://browserless:3000",
            "ai_model": "medium",
            "ai_max_tags": 8,
            "ai_min_confidence": 0.2,
        },
    )
    assert patch_resp.status_code == 200
    body = patch_resp.get_json()["settings"]
    assert body["ai_model"] == "medium"
    assert body["ai_max_tags"] == 8

    models_resp = client.get("/api/v1/settings/ai/models")
    assert models_resp.status_code == 200
    assert len(models_resp.get_json()["models"]) == 3


def test_calendar_month_end_and_copenhagen_dst(client, sample_device, monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Copenhagen")
    photo = client.post("/api/v1/content/upload", data={"file": (make_image_bytes(), "a.jpg")})
    rule = client.post("/api/v1/schedules", json={
        "device_id": sample_device, "content_id": photo.get_json()["items"][0]["id"],
        "rule_type": "monthly", "next_run_at": "2028-01-31T08:30:00+01:00",
    }).get_json()["schedule"]
    skip = f"/api/v1/schedules/{rule['id']}/skip"
    assert client.post(skip).get_json()["schedule"]["next_run_at"] == "2028-02-29T08:30:00+01:00"
    assert client.post(skip).get_json()["schedule"]["next_run_at"] == "2028-03-31T08:30:00+02:00"


def test_repeating_calendar_preview_is_bounded(client, sample_device):
    client.post("/api/v1/schedules", json={
        "device_id": sample_device, "rule_type": "playlist",
        "interval_minutes": 5, "next_run_at": "2028-01-31T17:15:00",
    })
    runs = client.get("/api/v1/schedules").get_json()["schedules"][0]["first_runs"]
    assert len(runs) == 7
    assert runs[0].startswith("2028-01-31T17:15:00")
    assert runs[1].startswith("2028-02-01T00:00:00")


def test_temporary_offline_display_retains_next_rotation(client, app, sample_device, monkeypatch):
    from backend.services import scheduler_service

    clock = now_local()
    monkeypatch.setattr(scheduler_service, "now_local", lambda: clock)
    client.post("/api/v1/content/upload", data={"file": (make_image_bytes(), "a.jpg")})
    client.post("/api/v1/schedules", json={
        "device_id": sample_device, "rule_type": "playlist",
        "interval_minutes": 120, "next_run_at": clock.isoformat(),
    })
    send = MagicMock(side_effect=RuntimeError("offline"))
    monkeypatch.setattr(scheduler_service, "send_content_to_device", send)
    assert run_due_schedules(app) == 1
    clock += timedelta(minutes=10)
    assert run_due_schedules(app) == 1
    clock += timedelta(minutes=6)
    assert run_due_schedules(app) == 0
    rule = client.get("/api/v1/schedules").get_json()["schedules"][0]
    assert rule["enabled"] and rule["next_run_at"] == (clock + timedelta(minutes=104)).isoformat()
    assert send.call_count == 2


def test_upcoming_runs_only_send_next_enabled_summary_per_display(client, app, sample_device):
    from backend.extensions import db
    from backend.models import Device, ScheduleRule

    from backend.services.time_helpers import get_timezone

    zone = str(get_timezone())
    assert client.get("/api/v1/schedules").get_json()["timezone"] == zone
    assert client.get("/api/v1/schedules/upcoming").get_json() == {"runs": [], "timezone": zone}
    with app.app_context():
        other = Device(friendly_name="Kitchen", address="kitchen.local")
        db.session.add(other)
        db.session.flush()
        other_id = other.id
        # The local times sort in the opposite order at the end of daylight saving.
        for device_id, name, when, enabled in [
            (sample_device, "Late", "2026-10-25T02:05:00+01:00", True),
            (sample_device, "Early", "2026-10-25T02:55:00+02:00", True),
            (sample_device, "Paused", "2026-10-24T08:00:00+02:00", False),
            (other_id, "Breakfast", "2026-10-26T08:00:00+01:00", True),
        ]:
            db.session.add(ScheduleRule(
                name=name, device_id=device_id, next_run_at=when, enabled=enabled,
                rule_type="playlist", playlist_content_ids=list(range(1, 1001)),
            ))
        db.session.commit()

    runs = client.get("/api/v1/schedules/upcoming").get_json()["runs"]
    assert {row["device_id"]: row["name"] for row in runs} == {sample_device: "Early", other_id: "Breakfast"}
    assert all(set(row) == {"device_id", "name", "next_run_at"} for row in runs)
