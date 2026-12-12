"""API tests for unified content library (photos, webpages, widgets), crops, previews, and sending."""

from __future__ import annotations

from io import BytesIO
from unittest.mock import MagicMock

from PIL import Image

from tests.conftest import make_image_bytes


def test_upload_crop_preview_tag_send_delete_photo(client, sample_device, monkeypatch):
    # Upload photo
    resp = client.post(
        "/api/v1/content/upload",
        data={"file": (make_image_bytes(1200, 800), "alps.jpg")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 201
    item = resp.get_json()["items"][0]
    item_id = item["id"]
    assert item["kind"] == "photo"
    assert item["width"] == 1200

    # Save per-device crop config
    crop_resp = client.put(
        f"/api/v1/content/{item_id}/crop",
        json={
            "device_id": sample_device,
            "x": 50,
            "y": 50,
            "width": 800,
            "height": 480,
            "fit_mode": "cover",
            "background_color": "#ffffff",
        },
    )
    assert crop_resp.status_code == 200

    # Render live preview
    prev_resp = client.get(f"/api/v1/content/{item_id}/preview?device_id={sample_device}")
    assert prev_resp.status_code == 200
    with Image.open(BytesIO(prev_resp.data)) as img:
        assert img.size == (800, 480)

    # AI tag endpoint (mocked classifier)
    monkeypatch.setattr(
        "backend.services.ai_tagger.generate_tags",
        lambda *a, **kw: (["mountain", "snow"], "Detected: mountain, snow.", []),
    )
    tag_resp = client.post(f"/api/v1/content/{item_id}/tag")
    assert tag_resp.status_code == 200
    assert tag_resp.get_json()["tags"] == ["mountain", "snow"]

    # Search by AI tag
    search = client.get("/api/v1/content?q=mountain")
    assert search.status_code == 200
    assert len(search.get_json()["items"]) == 1

    # Send to e-ink device
    sent = []

    def fake_send(address, image_bytes, filename, extra_data=None, timeout=120.0):
        sent.append((address, image_bytes, filename))
        return MagicMock(status_code=200)

    monkeypatch.setattr("backend.services.display_pipeline.send_image_to_device", fake_send)
    send_resp = client.post(f"/api/v1/content/{item_id}/send", json={"device_id": sample_device})
    assert send_resp.status_code == 200
    assert len(sent) == 1
    with Image.open(BytesIO(sent[0][1])) as sent_img:
        assert sent_img.size == (800, 480)

    # Verify history recorded
    hist = client.get(f"/api/v1/devices/{sample_device}/history")
    assert hist.status_code == 200
    assert len(hist.get_json()["history"]) == 1

    # Delete
    del_resp = client.delete(f"/api/v1/content/{item_id}")
    assert del_resp.status_code == 200


def test_create_webpage_and_smart_widget(client, monkeypatch):
    def fake_capture(url, browserless_url, filepath, token="", **kw):
        Image.new("RGB", (1280, 900), (30, 60, 90)).save(filepath, format="JPEG")
        return filepath

    monkeypatch.setattr("backend.api.content.capture_webpage_screenshot", fake_capture)
    web_resp = client.post(
        "/api/v1/content/webpage",
        json={"title": "Dashboard", "url": "https://example.com"},
    )
    assert web_resp.status_code == 201
    assert web_resp.get_json()["item"]["kind"] == "webpage"

    widget_resp = client.post(
        "/api/v1/content/widget",
        json={
            "widget_type": "note",
            "title": "Morning Quote",
            "widget_config": {"headline": "Hello", "body": "Have a great day!"},
        },
    )
    assert widget_resp.status_code == 201
    widget = widget_resp.get_json()["item"]
    assert widget["kind"] == "widget"

    # Refresh widget
    ref = client.post(f"/api/v1/content/{widget['id']}/refresh")
    assert ref.status_code == 200


def test_upload_rejects_bad_images_and_normalizes_exif(client, app):
    from io import BytesIO
    from pathlib import Path
    from PIL import Image

    media = Path(app.config["MEDIA_FOLDER"])
    bad = client.post("/api/v1/content/upload", data={"file": (BytesIO(b"bad"), "bad.jpg")})
    assert bad.status_code == 400
    assert not list(media.glob("*.jpg"))
    raw = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (380, 240)).save(raw, "JPEG", exif=exif)
    raw.seek(0)
    response = client.post("/api/v1/content/upload", data={"file": (raw, "portrait.jpg")})
    filename = response.get_json()["items"][0]["filename"]
    with Image.open(media / filename) as stored:
        assert stored.size == (240, 380)
        assert stored.getexif().get(274, 1) == 1
