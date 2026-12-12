import os
from datetime import datetime, timedelta
import hashlib
from io import BytesIO
import re
import secrets
from unittest.mock import Mock

import pytest
from PIL import Image

from backend.extensions import db
from backend.models import PiLink, SendHistory
from backend.services import pi_setup, pi_ssh, scheduler_service
from backend.services.time_helpers import get_timezone, utcnow
from tests.conftest import make_image_bytes

PI = "/api/v1/pi"
DEVICES = "/api/v1/devices"
CONFIG = {"hub_url": "https://hub.local", "name": "Living room", "method": "command"}


def begin(client):
    result = client.post(PI + "/setup", json=CONFIG)
    assert result.status_code == 201 and result.cache_control.no_store
    token = re.search("pair_[a-zA-Z0-9_-]{43}", result.json["command"])[0]
    return result.json["id"], token


INFO = {"address": "192.168.1.20", "model": "Inky 7", "resolution": [800, 480],
        "version": "Inky 2.7.1", "revision": "1" * 64, "metrics": {"cpu": 22.4}}


def rpc(client, key, action, *, session=None, **data):
    return client.post(f"{PI}/internal/{action}", headers={
        "X-Inky-Key": key,
        "X-Inky-Internal": os.environ.get("INKY_INTERNAL_TOKEN") or "testing",
        "X-Inky-Session": session or getattr(client, "pi_sessions", {}).get(key, ""),
    }, json=data)


def connect(client, key, shown=None, **fields):
    reply = rpc(client, key, "hello", info={**INFO, **fields}, shown=shown)
    assert reply.status_code == 200, reply.json
    if not hasattr(client, "pi_sessions"):
        client.pi_sessions = {}
    client.pi_sessions[key] = reply.json["session"]
    return reply.json["session"]


def pair(client):
    identity, initial = begin(client)
    url = f"{PI}/setup/{identity}"
    for phase in ("installing", "rebooting", "detecting", "first_image"):
        assert rpc(client, initial, "pair", phase=phase).status_code == 200
        assert client.get(url).json["phase"] == phase
    token = "dev_" + secrets.token_urlsafe(32)
    info = dict(phase="ready", device_hash=hashlib.sha256(token.encode()).hexdigest(), **INFO)
    assert rpc(client, initial, "pair", **info).status_code == 200
    assert rpc(client, initial, "pair", **info).status_code == 401
    # The permanent key still works after a lost pairing reply.
    connect(client, token)
    result = client.get(url)
    assert result.json["phase"] == "ready"
    assert token.encode() not in result.data and initial.encode() not in result.data
    dev = result.json["device"]
    assert dev["friendly_name"] == "Living room" and dev["managed"]
    assert dev["auto_update_enabled"] and dev["auto_update_kind"] == "app"
    return token, DEVICES + "/" + str(dev["id"])


def offer(client, key):
    reply = rpc(client, key, "poll")
    assert reply.status_code == 200, reply.json
    return reply.json["work"]


def need(client, key, item):
    reply = rpc(client, key, "need", id=item["id"])
    assert reply.status_code == 200
    assert len(reply.data) == item["size"] and hashlib.sha256(reply.data).hexdigest() == item["sha256"]
    return reply.data


def ack(client, key, item, matched=False):
    return rpc(client, key, "ack", id=item["id"], sha256=item["sha256"], matched=matched)


def confirm(client, key, item):
    jpeg = need(client, key, item)
    assert ack(client, key, item).status_code == 200
    return jpeg


def upload(client, route, color="blue"):
    response = client.post(route + "/upload", data={"file": (make_image_bytes(color=color), "frame.jpg")})
    assert response.json["status"] == "queued", response.json
    return response.json["delivery_id"]


def test_scoped_delivery_and_confirmation(client, app):
    token, route = pair(client)
    other, _ = pair(client)
    assert client.get(route + "/status").json["metrics"]["cpu_percent"] == 22.4
    upload(client, route)
    old = offer(client, token)
    upload(client, route, "red")
    assert offer(client, other) is None
    assert rpc(client, token, "need", id=old["id"]).status_code == 409
    frame = offer(client, token)
    assert frame["force"] and frame["resolution"] == [800, 480]
    assert rpc(client, other, "need", id=frame["id"]).status_code == 409
    assert ack(client, token, frame, matched=True).status_code == 409
    jpeg = need(client, token, frame)
    assert Image.open(BytesIO(jpeg)).size == (800, 480)
    assert client.get(route + "/preview").status_code == 404
    assert not client.get(route).json["device"]["last_sent_at"]
    assert ack(client, token, {**frame, "sha256": "f" * 64}).status_code == 409
    assert ack(client, token, frame).status_code == 200
    assert client.get(route + "/preview").data == jpeg
    assert client.get(route).json["device"]["last_sent_at"]
    with app.app_context():
        assert list(db.session.scalars(db.select(SendHistory.status).order_by(SendHistory.id))) == [
            "superseded", "success"]
    assert client.delete(route).status_code == 200
    assert rpc(client, token, "poll").status_code == 401


def test_replacement_during_refresh_and_reconnect(client):
    token, route = pair(client)
    upload(client, route)
    a = offer(client, token)
    first = confirm(client, token, a)
    upload(client, route, "red")
    b = offer(client, token)
    red = need(client, token, b)
    upload(client, route)
    assert offer(client, token) is None
    assert client.get(route + "/preview").data == first
    old_session = client.pi_sessions[token]
    connect(client, token, shown=b["id"])
    assert client.get(route + "/preview").data == red
    assert rpc(client, token, "disconnect", session=old_session).status_code == 409
    assert ack(client, token, b).status_code == 409
    final = offer(client, token)
    assert final["sha256"] == a["sha256"] and final["id"] != a["id"]
    assert confirm(client, token, final) == first
    connect(client, token, shown=final["id"])
    assert offer(client, token) is None


def test_repaint_uncertain_or_failed_preserves_preview(client):
    token, route = pair(client)
    upload(client, route)
    blue = confirm(client, token, offer(client, token))
    upload(client, route, "red")
    red = offer(client, token)
    need(client, token, red)
    connect(client, token, shown=None)
    assert offer(client, token) == red
    need(client, token, red)
    assert rpc(client, token, "failed", id=red["id"]).status_code == 200
    assert client.get(route + "/preview").data == blue
    assert client.get(route).json["device"]["delivery_status"] == "error"
    assert offer(client, token) is None


def test_unchanged_schedule_skips_transfer_and_timestamp(client, app):
    from backend.models import Device
    from backend.services import managed_pi

    token, route = pair(client)
    upload(client, route)
    jpeg = confirm(client, token, offer(client, token))
    before = client.get(route).json["device"]["last_sent_at"]
    with app.app_context():
        managed_pi.queue_frame(Device.query.one(), jpeg, "duplicate", force=False)
    frame = offer(client, token)
    assert not frame["force"]
    assert ack(client, token, frame, matched=True).status_code == 200
    device = client.get(route).json["device"]
    assert device["delivery_status"] == "unchanged" and device["last_sent_at"] == before
    assert client.get(route + "/preview").data == jpeg


def test_idle_does_not_write_to_sqlite(client, app):
    from sqlalchemy import event

    token, route = pair(client)
    with app.app_context():
        engine = db.engine
    writes = []
    event.listen(engine, "commit", lambda conn: writes.append("commit"))
    for n in range(10):
        assert rpc(client, token, "heartbeat", metrics={"cpu": n}).status_code == 200
        assert offer(client, token) is None
    assert writes == []
    assert client.get(route + "/status").json["metrics"]["cpu_percent"] == 9
    assert rpc(client, token, "disconnect").status_code == 200
    assert not client.get(route).json["device"]["online"]


def test_competing_sends_latest_only(client, app):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from backend.models import Device
    from backend.services import managed_pi

    token, _ = pair(client)
    barrier = Barrier(2)

    def send(color):
        with app.app_context():
            device = Device.query.one()
            assert device.pi_link.history_id is None
            barrier.wait(timeout=5)
            managed_pi.queue_frame(device, make_image_bytes(color=color).getvalue(), color)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(send, ("red", "blue")))
    with app.app_context():
        rows = SendHistory.query.order_by(SendHistory.id).all()
        assert [x.status for x in rows] == ["superseded", "queued"]
        assert rows[0].jpeg is None
        assert offer(client, token)["id"] == rows[1].delivery_id


def test_setup_revocation_expiry_and_missing_credentials(client, app):
    assert client.post(PI + "/internal/auth", json={}).status_code == 404
    assert rpc(client, "wrong", "auth").status_code == 401
    first, key = begin(client)
    assert client.delete(PI + "/setup/" + first).status_code == 200
    assert rpc(client, key, "pair", phase="installing").status_code == 401
    second, key = begin(client)
    with app.app_context():
        db.session.get(PiLink, second).created_at = utcnow() - timedelta(days=2)
        db.session.commit()
    assert client.get(PI + "/setup/" + second).json["phase"] == "expired"
    assert rpc(client, key, "pair", phase="installing").status_code == 401


def test_scheduled_release_and_manual_controls(client, app, monkeypatch):
    token, route = pair(client)
    clock = datetime(2026, 12, 13, 3, 0, tzinfo=get_timezone())
    monkeypatch.setattr(scheduler_service, "now_local", lambda: clock)
    assert scheduler_service.run_due_node_updates(app) == 1
    command = offer(client, token)
    assert command["manifest"] == pi_setup.PI_REVISION
    assert rpc(client, token, "result", id="wrong", status="accepted").status_code == 409
    assert rpc(client, token, "result", id=command["id"], status="accepted").status_code == 200
    assert offer(client, token) == command
    assert rpc(client, token, "result", id=command["id"], status="success").status_code == 409
    connect(client, token, revision=pi_setup.PI_REVISION)
    assert rpc(client, token, "result", id=command["id"], status="success").status_code == 200
    assert client.get(route).json["device"]["last_update_status"] == "success"
    assert client.post(route + "/actions/reboot").status_code == 200
    command = offer(client, token)
    connect(client, token, revision=pi_setup.PI_REVISION)
    assert offer(client, token) == command and command["type"] == "reboot"
    assert rpc(client, token, "result", id=command["id"], status="error").status_code == 200
    assert offer(client, token) is None
    assert client.post(route + "/actions/test").status_code == 200
    assert offer(client, token)["force"]
    assert client.patch(route, json={"orientation": "portrait", "sync_remote": True}).status_code == 200
    assert rpc(client, token, "poll").json["orientation"] == "portrait"


def test_ssh_setup_keeps_password_out_of_script_database_and_responses(client, app, monkeypatch):
    install = Mock()
    monkeypatch.setattr(pi_ssh, "install", install)
    data = {**CONFIG, "method": "ssh", "host": "192.168.1.42", "fingerprint": "SHA256:test",
            "username": "display", "password": "dummy-only-for-this-test"}
    assert client.post(PI + "/setup", json=data, headers={"Origin": "http://hub.local"}).status_code == 400
    result = client.post(PI + "/setup", json=data, headers={"Origin": "https://hub.local"})
    assert result.status_code == 201 and list(result.json) == ["id"]
    script = install.call_args.args[-1]
    assert data["password"] not in script and "INKY_PAIRING_TOKEN=pair_" in script
    with app.app_context():
        row = db.session.get(PiLink, result.json["id"])
        assert data["password"] not in repr(vars(row))
        assert not row.key_hash.startswith("pair_")
    install.side_effect = pi_ssh.SetupError("Login failed")
    assert client.post(PI + "/setup", json=data).status_code == 400
    with app.app_context():
        assert db.session.query(PiLink).count() == 1


@pytest.mark.parametrize("host", ["127.0.0.1", "169.254.169.254", "8.8.8.8", "host:22", "https://example.com"])
def test_ssh_accepts_only_a_private_lan_target(host):
    with pytest.raises(pi_ssh.SetupError):
        pi_ssh.resolve(host)


def test_pairing_not_ready_until_authenticated_hello_and_can_be_cancelled(client):
    identity, initial = begin(client)
    key = "dev_" + secrets.token_urlsafe(32)
    result = rpc(client, initial, "pair", phase="ready",
                 device_hash=hashlib.sha256(key.encode()).hexdigest(), **INFO)
    assert result.status_code == 200
    status_url = f"{PI}/setup/{identity}"
    status = client.get(status_url).json
    assert status["phase"] == "connecting" and status["device"] is None
    assert client.delete(status_url).status_code == 200
    assert rpc(client, key, "auth").status_code == 401


def test_competing_enrollment_has_one_winner(client, app):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    _, token = begin(client)
    barrier = Barrier(2)

    def enroll(_):
        key = "dev_" + secrets.token_urlsafe(32)
        with app.test_client() as contender:
            barrier.wait(timeout=5)
            response = rpc(contender, token, "pair", phase="ready",
                           device_hash=hashlib.sha256(key.encode()).hexdigest(), **INFO)
            return response.status_code, key

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = sorted(pool.map(enroll, range(2)))
    assert [status for status, _ in results] == [200, 401]
    assert rpc(client, results[1][1], "auth").status_code == 401
    connect(client, results[0][1])
    assert len(client.get(DEVICES).json["devices"]) == 1


def test_http_requires_explicit_development_opt_in_and_disables_maintenance(client, monkeypatch):
    metadata = {**CONFIG, "hub_url": "http://192.168.1.25:5001"}
    monkeypatch.delenv("INKY_ALLOW_HTTP", raising=False)
    assert client.post(PI + "/setup", json=metadata).status_code == 400
    monkeypatch.setenv("INKY_ALLOW_HTTP", "true")
    command = client.post(PI + "/setup", json=metadata).json["command"]
    token = re.search("pair_[a-zA-Z0-9_-]{43}", command)[0]
    key = "dev_" + secrets.token_urlsafe(32)
    assert rpc(client, token, "pair", phase="ready", device_hash=hashlib.sha256(key.encode()).hexdigest(),
               **INFO).status_code == 200
    connect(client, key)
    device, = client.get(DEVICES).json["devices"]
    assert not device["auto_update_enabled"]
    route = f"{DEVICES}/{device['id']}"
    assert client.post(route + "/actions/update").status_code == 400
    assert client.post(route + "/actions/reboot").status_code == 400
    assert client.patch(route, json={"auto_update_enabled": True}).status_code == 400


def test_driver_change_forces_scheduled_repaint_and_geometry_change_cancels(client, app):
    from backend.models import Device
    from backend.services import managed_pi

    token, route = pair(client)
    upload(client, route)
    jpeg = confirm(client, token, offer(client, token))
    with app.app_context():
        managed_pi.queue_frame(Device.query.one(), jpeg, "duplicate", force=False)
    old = offer(client, token)
    connect(client, token, inky_version="next")
    new = offer(client, token)
    assert new["id"] == old["id"] and new["profile"] != old["profile"]
    assert new["force"] and ack(client, token, new, matched=True).status_code == 409
    assert confirm(client, token, new) == jpeg
    upload(client, route)
    old = offer(client, token)
    connect(client, token, resolution=[1600, 1200])
    assert rpc(client, token, "need", id=old["id"]).status_code == 409
    assert offer(client, token) is None
    assert client.get(route + "/preview").data == jpeg


def test_database_restart_fences_session_and_recovers_receipt(client, app):
    from backend.schema import initialize_database

    token, route = pair(client)
    upload(client, route)
    original = offer(client, token)
    jpeg = need(client, token, original)
    upload(client, route, "blue")
    with app.app_context():
        initialize_database()
    assert not client.get(route).json["device"]["online"]
    assert rpc(client, token, "poll").status_code == 409
    connect(client, token, shown=original["id"])
    assert client.get(route + "/preview").data == jpeg
    assert offer(client, token)["id"] != original["id"]


def test_slow_rotation_cannot_supersede_a_newer_manual_send(client, app, monkeypatch):
    from backend.services import display_pipeline

    token, route = pair(client)
    item = client.post("/api/v1/content/upload", data={
        "file": (make_image_bytes(color="green"), "rotation.jpg"),
    }).json["items"][0]
    response = client.post("/api/v1/schedules", json={
        "rule_type": "once", "content_id": item["id"], "device_id": int(route.split("/")[-1]),
        "next_run_at": utcnow().isoformat(),
    })
    assert response.status_code == 201
    render = display_pipeline.prepare_jpeg_for_device
    manual = []

    def interrupted(*args, **kwargs):
        photo = render(*args, **kwargs)
        with app.app_context():
            manual.append(upload(client, route, "blue"))
        return photo

    monkeypatch.setattr(display_pipeline, "prepare_jpeg_for_device", interrupted)
    assert scheduler_service.run_due_schedules(app) == 1
    assert len(manual) == 1
    assert offer(client, token)["id"] == manual[0]
    assert scheduler_service.run_due_schedules(app) == 0
    assert client.get("/api/v1/schedules").json["schedules"][0]["last_status"] == "waiting"
