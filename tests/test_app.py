"""End-to-end tests of the main user flows."""
import os
import sqlite3
from datetime import datetime, timedelta

from conftest import make_image


def add_display(client, display, **extra):
    payload = {"address": display.address, "name": "Kitchen", "orientation": "landscape", **extra}
    r = client.post("/api/devices", json=payload)
    assert r.status_code == 200, r.json
    return r.json["device"]


def upload(client, name="photo.jpg", **kwargs):
    r = client.post("/api/images", data={"file": (make_image(**kwargs), name)},
                    content_type="multipart/form-data")
    assert r.status_code == 200, r.json
    return r.json["uploaded"][0]


# ---- pages ------------------------------------------------------------------

def test_pages_render(client):
    for url in ("/", "/schedule", "/screenshots", "/settings"):
        assert client.get(url).status_code == 200, url


def test_csrf_required_for_writes(app):
    app.config["WTF_CSRF_ENABLED"] = True
    r = app.test_client().put("/api/settings/tagging", json={"max_tags": 3})
    assert r.status_code == 400 and r.json["ok"] is False


def test_password_protection(app):
    app.config["APP_PASSWORD"] = "secret"
    c = app.test_client()
    assert c.get("/").status_code == 302
    assert c.get("/api/images").status_code == 401
    assert c.post("/login", data={"password": "wrong"}).status_code == 401
    assert c.post("/login?next=//evil.com", data={"password": "secret"}).headers["Location"] == "/"
    assert c.get("/api/images").status_code == 200


# ---- displays ---------------------------------------------------------------

def test_add_display_reads_resolution(client, display):
    device = add_display(client, display)
    assert device["resolution"] == "800x480"
    assert device["display_name"].startswith("Inky Impression")
    assert device["online"] is True


def test_add_display_with_probed_resolution_keeps_model(client, display):
    r = client.post("/api/devices", json={"address": display.address, "name": "Hall", "resolution": "800x480"})
    assert r.json["device"]["display_name"].startswith("Inky Impression")


def test_add_unreachable_display_needs_manual_resolution(client):
    r = client.post("/api/devices", json={"address": "127.0.0.1:1", "name": "Gone"})
    assert r.status_code == 400 and "127.0.0.1:1" in r.json["error"]
    r =client.post("/api/devices", json={"address": "127.0.0.1:1", "name": "Gone", "resolution": "600 x 448"})
    assert r.json["device"]["resolution"] == "600x448"


def test_edit_address_keeps_schedules(client, display, app):
    device = add_display(client, display)
    name = upload(client)
    when = (datetime.now().astimezone() + timedelta(days=1)).isoformat()
    client.post("/api/schedule/events", json={"datetime": when, "device_id": device["id"], "filename": name})
    client.put(f"/api/devices/{device['id']}", json={"address": "10.0.0.9"})
    with app.app_context():
        from models import ScheduleEvent
        assert ScheduleEvent.query.one().device == "http://10.0.0.9"


# ---- images -----------------------------------------------------------------

def test_upload_queues_tagging_and_lists(client, app):
    name = upload(client)
    assert app.queued == [name]
    data = client.get("/api/images").json
    assert data["total"] == 1 and data["images"][0]["pending"] is True
    assert client.get(f"/thumbnail/{name}").status_code == 200
    assert client.get(f"/images/{name}/preview").status_code == 200


def test_upload_without_tagging_is_not_pending(client, app):
    client.put("/api/settings/tagging", json={"enabled": False})
    name = upload(client)
    assert app.queued == [] and client.get(f"/api/images/{name}").json["pending"] is False


def test_upload_rejects_non_images(client):
    import io
    r = client.post("/api/images", data={"file": (io.BytesIO(b"not an image"), "evil.jpg")},
                    content_type="multipart/form-data")
    assert r.status_code == 400


def test_duplicate_names_get_suffix(client):
    assert upload(client) == "photo.jpg"
    assert upload(client) == "photo_1.jpg"


def test_exif_rotated_upload_is_stored_upright(client, app):
    name = upload(client, size=(1200, 800), exif_orientation=6)  # 6 = rotate 90° when shown
    with app.app_context():
        from services.imaging import image_size
        assert image_size(os.path.join(app.config["IMAGE_FOLDER"], name)) == (800, 1200)


def test_search_tags_and_favorite(client, app):
    a, b = upload(client, "cat.jpg"), upload(client, "dog.jpg")
    client.patch(f"/api/images/{a}", json={"tags": ["Cat", "pet", "cat"], "favorite": True})
    assert client.get(f"/api/images/{a}").json["tags"] == ["cat", "pet"]
    assert [i["filename"] for i in client.get("/api/images?q=pet").json["images"]] == [a]
    assert [i["filename"] for i in client.get("/api/images?favorites=1").json["images"]] == [a]
    assert client.get("/api/images?q=dog").json["total"] == 1  # file name search


def test_path_traversal_blocked(client):
    assert client.get("/thumbnail/..%2F..%2Fconfig.py").status_code == 404
    assert client.get("/images/..%2Fconfig.py").status_code == 404


def test_delete_image_removes_everything(client, app, display):
    device = add_display(client, display)
    name = upload(client)
    when = (datetime.now().astimezone() + timedelta(days=1)).isoformat()
    client.post("/api/schedule/events", json={"datetime": when, "device_id": device["id"], "filename": name})
    assert client.delete(f"/api/images/{name}").status_code == 200
    assert not os.path.exists(os.path.join(app.config["IMAGE_FOLDER"], name))
    with app.app_context():
        from models import ScheduleEvent
        assert ScheduleEvent.query.count() == 0


# ---- sending ----------------------------------------------------------------

def test_send_landscape(client, display):
    device = add_display(client, display)
    name = upload(client, size=(1600, 900))
    r = client.post(f"/api/images/{name}/send", json={"device_id": device["id"]})
    assert r.status_code == 200, r.json
    assert display.received[-1].size == (800, 480)
    assert client.get("/api/devices").json["devices"][0]["last_sent"] == name


def test_send_portrait_rotates(client, display):
    device = add_display(client, display, orientation="portrait")
    name = upload(client, size=(900, 1600))
    client.post(f"/api/images/{name}/send", json={"device_id": device["id"]})
    img = display.received[-1].convert("RGB")
    assert img.size == (800, 480)  # native panel size
    # Blue marker was top-left of the upright picture; after a clockwise turn it is top-right.
    r, g, b = img.getpixel((790, 10))
    assert b > 150 and r < 100


def test_custom_crop_is_used(client, display):
    device = add_display(client, display)
    name = upload(client, size=(1600, 960))
    # Crop exactly the blue marker area (top-left quarter): result should be all blue.
    assert client.put(f"/api/images/{name}/crop", json={"x": 0, "y": 0, "width": 400, "height": 240}).status_code == 200
    client.post(f"/api/images/{name}/send", json={"device_id": device["id"]})
    r, g, b = display.received[-1].convert("RGB").getpixel((400, 240))
    assert b > 150 and r < 100


def test_send_reports_device_errors(client, display):
    device = add_display(client, display)
    name = upload(client)
    display.fail = True
    r = client.post(f"/api/images/{name}/send", json={"device_id": device["id"]})
    assert r.status_code == 502 and "rejected" in r.json["error"]


def test_send_to_offline_display(client):
    r = client.post("/api/devices", json={"address": "127.0.0.1:1", "name": "Gone", "resolution": "800x480"})
    name = upload(client)
    r = client.post(f"/api/images/{name}/send", json={"device_id": r.json["device"]["id"]})
    assert r.status_code == 502 and "Gone" in r.json["error"]


# ---- schedule ---------------------------------------------------------------

def test_schedule_runs_and_repeats(client, display, app):
    device = add_display(client, display)
    name = upload(client)
    soon = datetime.now().astimezone() + timedelta(minutes=5)
    r = client.post("/api/schedule/events", json={"datetime": soon.isoformat(), "device_id": device["id"],
                                                  "filename": name, "recurrence": "daily"})
    event_id = r.json["id"]
    with app.app_context():
        from models import ScheduleEvent, db
        from services.schedule import parse, run_due_events
        event = db.session.get(ScheduleEvent, event_id)
        event.datetime_str = (datetime.now().astimezone() - timedelta(seconds=5)).isoformat()
        db.session.commit()
        run_due_events()
        event = db.session.get(ScheduleEvent, event_id)
        assert len(display.received) == 1
        assert event.sent is False and event.last_error is None
        assert parse(event.datetime_str) > datetime.now().astimezone() + timedelta(hours=23)

    events = client.get("/api/schedule/events").json["events"]
    assert len(events) >= 5  # daily occurrences across the default range


def test_failed_recurring_event_is_not_lost(client, app):
    r = client.post("/api/devices", json={"address": "127.0.0.1:1", "name": "Off", "resolution": "800x480"})
    name = upload(client)
    soon = datetime.now().astimezone() + timedelta(minutes=5)
    event_id = client.post("/api/schedule/events", json={
        "datetime": soon.isoformat(), "device_id": r.json["device"]["id"], "filename": name,
        "recurrence": "weekly"}).json["id"]
    with app.app_context():
        from models import ScheduleEvent, db
        from services.schedule import run_due_events
        event = db.session.get(ScheduleEvent, event_id)
        event.datetime_str = (datetime.now().astimezone() - timedelta(minutes=20)).isoformat()
        db.session.commit()
        run_due_events()  # missed window -> moved to next week, error recorded
        event = db.session.get(ScheduleEvent, event_id)
        assert event.sent is False and event.last_error


def test_one_off_event_marked_sent(client, display, app):
    device = add_display(client, display)
    name = upload(client)
    soon = datetime.now().astimezone() + timedelta(minutes=5)
    event_id = client.post("/api/schedule/events", json={
        "datetime": soon.isoformat(), "device_id": device["id"], "filename": name}).json["id"]
    with app.app_context():
        from models import ScheduleEvent, db
        from services.schedule import run_due_events
        db.session.get(ScheduleEvent, event_id).datetime_str = datetime.now().astimezone().isoformat()
        db.session.commit()
        run_due_events()
        run_due_events()  # must not send twice
        assert db.session.get(ScheduleEvent, event_id).sent is True
    assert len(display.received) == 1


def test_schedule_validation(client, display):
    device = add_display(client, display)
    name = upload(client)
    past = (datetime.now().astimezone() - timedelta(hours=1)).isoformat()
    assert client.post("/api/schedule/events", json={"datetime": past, "device_id": device["id"],
                                                     "filename": name}).status_code == 400
    future = (datetime.now().astimezone() + timedelta(hours=1)).isoformat()
    assert client.post("/api/schedule/events", json={"datetime": future, "device_id": device["id"],
                                                     "filename": "nope.jpg"}).status_code == 400


def test_monthly_recurrence_clamps_day():
    from zoneinfo import ZoneInfo

    from services.schedule import next_occurrence
    tz = ZoneInfo("Europe/Copenhagen")
    assert next_occurrence(datetime(2025, 1, 31, 8, tzinfo=tz), "monthly").day == 28
    # Across the DST change the local time stays 08:00.
    nxt = next_occurrence(datetime(2025, 3, 29, 8, tzinfo=tz), "daily")
    assert nxt.hour == 8 and nxt.utcoffset() == timedelta(hours=2)


# ---- settings ---------------------------------------------------------------

def test_tagging_settings_validation(client):
    assert client.put("/api/settings/tagging", json={"max_tags": 50}).status_code == 400
    assert client.put("/api/settings/tagging", json={"model": "huge"}).status_code == 400
    assert client.put("/api/settings/tagging", json={"max_tags": 8, "model": "medium",
                                                     "min_confidence": 0.2}).status_code == 200


def test_tag_picking():
    from services.tagging import pick_tags
    scores = [("cat", 0.5), ("pet", 0.2), ("dog", 0.05)]
    assert pick_tags(scores, 5, 0.1) == ["cat", "pet"]
    assert pick_tags(scores, 1, 0.1) == ["cat"]
    assert pick_tags(scores, 5, 0.9) == ["cat"]  # always keep the best guess


# ---- upgrading an existing installation --------------------------------------

def test_old_database_is_upgraded(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    con = sqlite3.connect(data / "mydb.sqlite")
    con.executescript("""
        CREATE TABLE devices (id INTEGER PRIMARY KEY, color VARCHAR(16) NOT NULL, friendly_name VARCHAR(128) NOT NULL,
            orientation VARCHAR(32) NOT NULL, address VARCHAR(256) NOT NULL, display_name VARCHAR(128),
            resolution VARCHAR(32), online BOOLEAN, last_sent VARCHAR(256));
        INSERT INTO devices VALUES (1, '#FF5733', 'Old', 'Portrait', '192.168.1.5', 'x', '800x480', 1, NULL);
        CREATE TABLE schedule_events (id INTEGER PRIMARY KEY, filename VARCHAR(256) NOT NULL, device VARCHAR(256) NOT NULL,
            datetime_str VARCHAR(32), sent BOOLEAN, recurrence VARCHAR(20));
        INSERT INTO schedule_events VALUES (1, 'a.jpg', '192.168.1.5', '2030-01-01T08:00:00+01:00', 0, NULL);
        CREATE TABLE user_config (id INTEGER PRIMARY KEY, location VARCHAR(256), clip_model VARCHAR(64),
            zero_shot_model VARCHAR(64), ram_enabled BOOLEAN);
        INSERT INTO user_config (id, location, zero_shot_model) VALUES (1, 'London', 'base');
        CREATE TABLE alembic_version (version_num VARCHAR(32));
    """)
    con.commit()
    con.close()
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.setenv("IMAGE_DIR", str(tmp_path / "images"))
    import importlib

    import config
    importlib.reload(config)
    from app import create_app
    application = create_app(config.Config)
    c = application.test_client()
    devices = c.get("/api/devices").json["devices"]
    assert devices[0]["orientation"] == "portrait" and devices[0]["view_width"] == 480
    with application.app_context():
        from models import ScheduleEvent, UserConfig, db
        assert ScheduleEvent.query.one().recurrence == "none"
        config = UserConfig.get()
        assert config.zero_shot_model == "small" and config.zero_shot_enabled is True and config.min_tags == 5
        db.engine.dispose()
