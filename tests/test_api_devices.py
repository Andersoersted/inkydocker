"""API tests for e-ink device discovery, pairing, CRUD, and Node Control Panel."""

from __future__ import annotations

from unittest.mock import MagicMock

from backend.services.node_discovery import discovery_registry


def test_device_crud_and_probe(client, monkeypatch):
    # Probe remote display (modern v1 info)
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {
        "api_version": 1,
        "node_id": "pi-desk-01",
        "hostname": "inky-desk",
        "version": "2.0.0",
        "model": "Inky Impression",
        "colour": "7-color",
        "resolution": [800, 480],
        "orientation": "landscape",
    }
    monkeypatch.setattr("backend.services.device_client.httpx.get", lambda *a, **kw: mock_resp)

    probe = client.get("/api/v1/devices/probe?address=192.168.1.99:5000")
    assert probe.status_code == 200
    assert probe.get_json()["info"]["resolution"] == "800x480"
    assert probe.get_json()["info"]["node_id"] == "pi-desk-01"

    # Create
    create = client.post(
        "/api/v1/devices",
        json={
            "friendly_name": "Desk Display",
            "address": "192.168.1.99:5000",
            "resolution": "800x480",
            "orientation": "landscape",
            "color": "#10b981",
        },
    )
    assert create.status_code == 201
    dev_id = create.get_json()["device"]["id"]

    # Update orientation
    patch = client.patch(f"/api/v1/devices/{dev_id}", json={"orientation": "portrait"})
    assert patch.status_code == 200
    assert patch.get_json()["device"]["orientation"] == "portrait"

    # Test online
    test_resp = client.post(f"/api/v1/devices/{dev_id}/test")
    assert test_resp.status_code == 200
    assert test_resp.get_json()["online"] is True

    # Delete
    delete_resp = client.delete(f"/api/v1/devices/{dev_id}")
    assert delete_resp.status_code == 200
    assert client.get("/api/v1/devices").get_json()["devices"] == []


def test_setup_info_announce_and_adopt(client, monkeypatch):
    discovery_registry.clear()

    # Setup info returns pairing token and install command
    setup = client.get("/api/v1/devices/setup-info")
    assert setup.status_code == 200
    setup_data = setup.get_json()
    token = setup_data["pairing_token"]
    assert token
    assert "INKY_HUB_URL=" in setup_data["env_snippet"]
    assert token in setup_data["install_command"]

    # 1) Announce without auto_adopt -> lands in pending discovered list
    ann = client.post(
        "/api/v1/devices/announce",
        json={
            "node_id": "pi-kitchen-01",
            "hostname": "inky-kitchen",
            "friendly_name": "Kitchen Frame",
            "address": "192.168.1.42:5000",
            "model": "Inky Impression 7.3",
            "colour": "7-color",
            "resolution": [800, 480],
            "version": "2.0.0",
            "api_token": "node-secret-xyz",
        },
    )
    assert ann.status_code == 202
    assert ann.get_json()["status"] == "pending"

    disc = client.get("/api/v1/devices/discover")
    assert disc.status_code == 200
    nodes = disc.get_json()["nodes"]
    assert len(nodes) == 1
    assert nodes[0]["node_id"] == "pi-kitchen-01"
    assert nodes[0]["adopted"] is False
    assert "api_token" not in nodes[0]  # secret is never leaked

    # 1-click adopt (probe fails gracefully -> still adopts from cached info)
    monkeypatch.setattr(
        "backend.services.device_client.httpx.get",
        MagicMock(side_effect=RuntimeError("offline")),
    )
    adopt = client.post("/api/v1/devices/adopt", json={"key": "pi-kitchen-01"})
    assert adopt.status_code == 201
    adopted_dev = adopt.get_json()["device"]
    assert adopted_dev["friendly_name"] == "Kitchen Frame"
    assert adopted_dev["has_token"] is True

    # 2) Heartbeat from already-adopted node updates its IP address
    hb = client.post(
        "/api/v1/devices/announce",
        json={
            "node_id": "pi-kitchen-01",
            "address": "192.168.1.99:5000",
            "model": "Inky Impression 7.3",
            "resolution": [800, 480],
            "version": "2.1.0",
        },
    )
    assert hb.status_code == 200
    assert hb.get_json()["status"] == "updated"
    assert hb.get_json()["device"]["address"] == "192.168.1.99:5000"
    assert hb.get_json()["device"]["node_version"] == "2.1.0"

    # 3) Auto-adopt with valid pairing token creates device immediately
    auto = client.post(
        "/api/v1/devices/announce",
        headers={"X-Pairing-Token": token},
        json={
            "node_id": "pi-studio-02",
            "friendly_name": "Studio Display",
            "address": "192.168.1.88:5000",
            "resolution": "800x480",
            "auto_adopt": True,
        },
    )
    assert auto.status_code == 201
    assert auto.get_json()["status"] == "adopted"
    assert auto.get_json()["device"]["friendly_name"] == "Studio Display"

    # Rotate pairing token changes it
    rot = client.post("/api/v1/devices/setup-info/rotate-token")
    assert rot.status_code == 200
    assert rot.get_json()["pairing_token"] != token


def test_node_control_panel_proxy_endpoints(client, monkeypatch):
    create = client.post(
        "/api/v1/devices",
        json={
            "friendly_name": "Living Room",
            "address": "192.168.1.50:5000",
            "api_token": "secret-token-123",
        },
    )
    dev_id = create.get_json()["device"]["id"]

    seen_headers = []

    def fake_get(url, *args, **kwargs):
        seen_headers.append(kwargs.get("headers") or {})
        resp = MagicMock(status_code=200)
        if url.endswith("/api/v1/info"):
            resp.json.return_value = {
                "api_version": 1,
                "node_id": "pi-lr",
                "hostname": "inky-lr",
                "version": "2.0.0",
                "model": "Inky Impression",
                "colour": "7-color",
                "resolution": [800, 480],
                "capabilities": ["metrics", "preview", "clear", "test", "reboot", "logs"],
            }
        elif url.endswith("/api/v1/metrics"):
            resp.json.return_value = {
                "cpu_percent": 14.5,
                "memory_percent": 32.0,
                "disk_percent": 20.1,
                "temperature_c": 43.2,
                "uptime_seconds": 3600,
            }
        elif url.endswith("/api/v1/preview"):
            resp.content = b"\x89PNG\r\n\x1a\nfake"
            resp.headers = {"content-type": "image/png"}
        elif "/api/v1/admin/logs" in url:
            resp.headers = {"content-type": "application/json"}
            resp.json.return_value = {"lines": ["[INFO] node started", "[INFO] display ready"]}
        return resp

    def fake_post(url, *args, **kwargs):
        seen_headers.append(kwargs.get("headers") or {})
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"status": "ok", "message": f"ran {url}"}
        return resp

    monkeypatch.setattr("backend.services.device_client.httpx.get", fake_get)
    monkeypatch.setattr("backend.services.device_client.httpx.post", fake_post)

    # Combined status (info + metrics)
    st = client.get(f"/api/v1/devices/{dev_id}/status")
    assert st.status_code == 200
    st_json = st.get_json()
    assert st_json["online"] is True
    assert st_json["metrics"]["supported"] is True
    assert st_json["metrics"]["cpu_percent"] == 14.5
    assert st_json["device"]["hostname"] == "inky-lr"

    # Preview proxy
    prev = client.get(f"/api/v1/devices/{dev_id}/preview")
    assert prev.status_code == 200
    assert prev.mimetype == "image/png"
    assert prev.data.startswith(b"\x89PNG")

    # Actions
    for action in ("clear", "test", "reboot", "update", "system_update"):
        act = client.post(f"/api/v1/devices/{dev_id}/actions/{action}")
        assert act.status_code == 200
        assert act.get_json()["ok"] is True

    # Invalid action -> 400
    bad = client.post(f"/api/v1/devices/{dev_id}/actions/self_destruct")
    assert bad.status_code == 400

    # Logs proxy
    logs = client.get(f"/api/v1/devices/{dev_id}/logs?lines=50")
    assert logs.status_code == 200
    assert logs.get_json()["supported"] is True
    assert len(logs.get_json()["lines"]) == 2

    # Verify API token was forwarded on all calls
    assert all(h.get("Authorization") == "Bearer secret-token-123" for h in seen_headers)


def test_legacy_rpiinky_fallback(client, monkeypatch):
    """Ensure older rpiinky nodes (without /api/v1/*) still work smoothly."""
    create = client.post(
        "/api/v1/devices",
        json={"friendly_name": "Legacy Pi", "address": "192.168.1.77"},
    )
    dev_id = create.get_json()["device"]["id"]

    def fake_get(url, *args, **kwargs):
        if "/api/v1/" in url:
            return MagicMock(status_code=404)
        resp = MagicMock(status_code=200)
        if url.endswith("/display_info"):
            resp.json.return_value = {
                "model": "InkyImpression",
                "colour": "black",
                "resolution": [600, 448],
            }
        return resp

    monkeypatch.setattr("backend.services.device_client.httpx.get", fake_get)

    st = client.get(f"/api/v1/devices/{dev_id}/status")
    assert st.status_code == 200
    data = st.get_json()
    assert data["online"] is True
    assert data["device"]["resolution"] == "600x448"
    assert data["device"]["node_version"] == "legacy"
    assert data["metrics"]["supported"] is False


def test_setup_bundle_downloads(client):
    # 1) inky-node.env download
    env_resp = client.post(
        "/api/v1/devices/setup-bundle",
        json={
            "format": "env",
            "friendly_name": "Hallway Frame",
            "disable_unattended_updates": True,
        },
    )
    assert env_resp.status_code == 200
    assert "inky-node.env" in env_resp.headers.get("Content-Disposition", "")
    text = env_resp.get_data(as_text=True)
    assert "INKY_HUB_URL=" in text
    assert "INKY_PAIRING_TOKEN=" in text
    assert "INKY_FRIENDLY_NAME=Hallway Frame" in text
    assert "INKY_DISABLE_UNATTENDED_UPDATES=true" in text

    # 2) firstrun.sh download with Wi-Fi credentials safely quoted
    sh_resp = client.post(
        "/api/v1/devices/setup-bundle",
        json={
            "format": "firstrun",
            "friendly_name": "Kitchen",
            "wifi_ssid": "My Home Wi-Fi",
            "wifi_password": "p@ss'word$123",
            "wifi_country": "dk",
            "disable_unattended_updates": True,
        },
    )
    assert sh_resp.status_code == 200
    assert "firstrun.sh" in sh_resp.headers.get("Content-Disposition", "")
    script = sh_resp.get_data(as_text=True)
    assert script.startswith("#!/bin/bash")
    assert "raspi-config nonint do_spi 0" in script
    assert "nmcli dev wifi connect 'My Home Wi-Fi'" in script
    assert "apt-daily-upgrade.timer" in script


def test_scheduled_node_updates(client, app, monkeypatch):
    from backend.services.scheduler_service import run_due_node_updates

    create = client.post(
        "/api/v1/devices",
        json={"friendly_name": "Bedroom", "address": "192.168.1.60:5000"},
    )
    dev_id = create.get_json()["device"]["id"]

    # Configure daily scheduled OS + app update at 00:00 (always due)
    patch = client.patch(
        f"/api/v1/devices/{dev_id}",
        json={
            "auto_update_enabled": True,
            "auto_update_kind": "both",
            "auto_update_day": "daily",
            "auto_update_time": "00:00",
        },
    )
    assert patch.status_code == 200
    dev = patch.get_json()["device"]
    assert dev["auto_update_enabled"] is True
    assert dev["auto_update_kind"] == "both"
    assert dev["auto_update_day"] == "daily"

    called_actions = []

    def fake_trigger(address, action, payload=None, timeout=30.0, api_token=None):
        called_actions.append((address, action))
        return {"status": "ok", "message": f"{action} started"}

    monkeypatch.setattr("backend.services.scheduler_service.trigger_node_action", fake_trigger)

    # First run triggers update + system_update
    assert run_due_node_updates(app) == 1
    assert called_actions == [
        ("192.168.1.60:5000", "update"),
        ("192.168.1.60:5000", "system_update"),
    ]

    # Second run on the same day does NOT re-trigger
    assert run_due_node_updates(app) == 0

    # Verify status recorded on device
    updated = client.get(f"/api/v1/devices/{dev_id}").get_json()["device"]
    assert updated["last_update_status"] == "success"
    assert updated["last_update_at"] is not None

