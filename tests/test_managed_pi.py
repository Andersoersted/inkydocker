import base64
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


def post(client, key, phase="ready", **fields):
    body = {"phase": phase, "address": "192.168.1.20", "model": "Inky 7", "resolution": [800, 480],
            "version": "Inky 2.7.1", "revision": "1" * 40, "metrics": {"cpu": 22.4}, **fields}
    return client.post(PI + "/check-in", headers={"X-Inky-Key": key}, json=body)


def pair(client):
    identity, initial = begin(client)
    url = f"{PI}/setup/{identity}"
    for phase in ("installing", "rebooting", "detecting", "first_image"):
        assert post(client, initial, phase).status_code == 200
        assert client.get(url).json["phase"] == phase
    token = "dev_" + secrets.token_urlsafe(32)
    assert post(client, initial, device_hash=hashlib.sha256(token.encode()).hexdigest()).status_code == 200
    assert post(client, initial).status_code == 401
    result = client.get(url)
    assert result.json["phase"] == "ready"
    assert token.encode() not in result.data and initial.encode() not in result.data
    dev = result.json["device"]
    assert dev["friendly_name"] == "Living room" and dev["managed"]
    assert dev["auto_update_enabled"] and dev["auto_update_kind"] == "app"
    return token, DEVICES + "/" + str(dev["id"])


def test_scoped_delivery_and_confirmation(client, app):
    token, route = pair(client)
    other, _ = pair(client)
    assert client.get(route + "/status").json["metrics"]["cpu_percent"] == 22.4
    for color in ("blue", "red"):
        response = client.post(route + "/upload", data={"file": (make_image_bytes(color=color), "frame.jpg")})
        assert response.json["status"] == "queued"
        assert not response.json["device"]["last_sent_at"]
    assert "frame" not in post(client, other).json
    frame = post(client, token).json["frame"]
    assert post(client, token, shown="stale").json["frame"] == frame
    jpeg = base64.b64decode(frame["jpeg"])
    assert Image.open(BytesIO(jpeg)).size == (800, 480)
    assert client.get(route + "/preview").status_code == 404
    assert "frame" not in post(client, token, shown=frame["id"]).json
    assert client.get(route + "/preview").data == jpeg
    assert client.get(route).json["device"]["last_sent_at"]
    with app.app_context():
        assert list(db.session.scalars(db.select(SendHistory.status).order_by(SendHistory.id))) == [
            "superseded", "success"]
    assert client.delete(route).status_code == 200
    assert post(client, token).status_code == 401


def test_setup_revocation_expiry_and_missing_credentials(client, app):
    assert post(client, "wrong").status_code == 401
    first, key = begin(client)
    assert client.delete(PI + "/setup/" + first).status_code == 200
    assert post(client, key).status_code == 401
    second, key = begin(client)
    with app.app_context():
        db.session.get(PiLink, second).created_at = utcnow() - timedelta(days=2)
        db.session.commit()
    assert client.get(PI + "/setup/" + second).json["phase"] == "expired"
    assert post(client, key, "installing").status_code == 401


def test_scheduled_release_and_manual_controls(client, app, monkeypatch):
    token, route = pair(client)
    clock = datetime(2026, 12, 13, 3, 0, tzinfo=get_timezone())
    monkeypatch.setattr(scheduler_service, "now_local", lambda: clock)
    assert scheduler_service.run_due_node_updates(app) == 1
    assert post(client, token).json["update"] == pi_setup.PI_REVISION
    assert "update" not in post(client, token, revision=pi_setup.PI_REVISION).json
    assert client.get(route).json["device"]["last_update_status"] == "success"
    assert client.post(route + "/actions/test").status_code == 200
    assert "frame" in post(client, token).json
    assert client.patch(route, json={"orientation": "portrait", "sync_remote": True}).status_code == 200
    assert post(client, token).json["orientation"] == "portrait"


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


def test_reinstall_reuses_the_original_display_only_with_both_keys(client):
    token, route = pair(client)
    identity, invitation = begin(client)
    assert post(client, invitation, device_hash=hashlib.sha256(token.encode()).hexdigest()).status_code == 409
    assert post(client, "wrong", resume=invitation).status_code == 401
    assert post(client, token, resume=invitation).status_code == 200
    assert post(client, invitation).status_code == 401
    assert post(client, token).status_code == 200
    assert client.get(PI + "/setup/" + identity).json["device"]["id"] == client.get(route).json["device"]["id"]
    assert len(client.get(DEVICES).json["devices"]) == 1
