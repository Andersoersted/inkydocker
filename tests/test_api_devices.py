"""API tests for e-ink device management."""

from __future__ import annotations

from unittest.mock import MagicMock


def test_device_crud_and_probe(client, monkeypatch):
    # Probe remote display
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {
        "model": "Inky Impression",
        "colour": "7-color",
        "resolution": [800, 480],
    }
    monkeypatch.setattr("backend.services.device_client.httpx.get", lambda *a, **kw: mock_resp)

    probe = client.get("/api/v1/devices/probe?address=192.168.1.99:5000")
    assert probe.status_code == 200
    assert probe.get_json()["info"]["resolution"] == "800x480"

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
