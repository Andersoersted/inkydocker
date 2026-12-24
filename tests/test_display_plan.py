"""Show only the planned content, including across overnight boundaries and gaps."""

from datetime import timedelta

from PIL import Image

from backend.services import scheduler_service
from backend.services.time_helpers import parse_iso_datetime
from tests.conftest import make_image_bytes


def test_photo_webpage_and_picked_rotation_blocks(app, client, sample_device, monkeypatch):
    monday = parse_iso_datetime("2027-01-04T00:00")
    clock = monday
    sent = []
    captures = []

    def capture(url, filepath, **_):
        captures.append(url)
        Image.new("RGB", (1280, 900), "white").save(filepath, "JPEG")

    def send(address, data, filename, **kwargs):
        sent.append(kwargs["extra_data"]["title"])

    monkeypatch.setattr("backend.api.content.capture_webpage_screenshot", capture)
    monkeypatch.setattr("backend.services.display_pipeline.capture_webpage_screenshot", capture)
    monkeypatch.setattr("backend.services.display_pipeline.send_image_to_device", send)
    monkeypatch.setattr(scheduler_service, "now_local", lambda: clock)
    photos = [client.post("/api/v1/content/upload", data={
        "file": (make_image_bytes(), name + ".jpg")
    }).get_json()["items"][0]["id"] for name in ("sunrise", "beach", "lake")]
    news = client.post("/api/v1/content/webpage", json={
        "title": "News", "url": "https://example.com"
    }).get_json()["item"]["id"]

    def block(start, end, **kwargs):
        return client.post("/api/v1/schedules", json={
            "device_id": sample_device, "next_run_at": f"2027-01-04T{start}",
            "time_block": {"start": start, "end": end, "days": [0, 2]},
            "rule_type": "daily", **kwargs,
        })

    assert block("07:00", "08:00", content_id=photos[0]).status_code == 201
    assert block("08:00", "09:00", content_id=news, rule_type="interval", interval_minutes=30).status_code == 201
    picked = [photos[2], photos[1]]
    rotation = block("10:00", "16:00", rule_type="playlist", interval_minutes=120, playlist_content_ids=picked)
    assert rotation.status_code == 201
    assert block("15:59", "17:00", content_id=news).status_code == 400
    assert block("17:00", "19:00", rule_type="playlist", playlist_content_ids=[]).status_code == 400
    assert block("17:00", "19:00", rule_type="playlist", playlist_content_ids=[news]).status_code == 400
    assert block("17:00", "19:00", rule_type="playlist", interval_minutes=1).status_code == 400

    def tick(hour, minute=0, day=0):
        nonlocal clock
        clock = monday + timedelta(days=day, hours=hour, minutes=minute)
        return scheduler_service.run_due_schedules(app)

    assert tick(7) == 1 and tick(7, 45) == 0
    assert tick(8) == 1 and tick(8, 30) == 1
    assert tick(9) == tick(9, 59) == 0
    assert len(captures) == 3  # Creation and two fresh captures.
    assert tick(10) == 1 and tick(11, 59) == 0
    assert tick(12) == tick(14) == 1
    assert tick(16) == tick(19) == tick(11, day=1) == 0
    assert sent == ["sunrise", "News", "News", "lake", "beach", "lake"]
    assert tick(10, day=2) == 1 and sent[-1] == "beach"
    assert len(sent) == 7  # No late photo or screenshot from the closed morning blocks.

    rule_id = rotation.get_json()["schedule"]["id"]
    url = f"/api/v1/schedules/{rule_id}"
    assert client.patch(url, json={"interval_minutes": 45, "next_run_at": "2027-01-06T10:00"}).status_code == 200
    assert client.post(url + "/skip").get_json()["schedule"]["next_run_at"].startswith("2027-01-06T10:45")


def test_overnight_day_ownership_dst_and_adjacent_blocks(client, sample_device, monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Copenhagen")
    data = {"rule_type": "playlist", "device_id": sample_device, "interval_minutes": 120,
            "next_run_at": "2027-03-26T23:00", "time_block": {"start": "23:00", "end": "03:00", "days": [4]}}
    result = client.post("/api/v1/schedules", json=data).get_json()["schedule"]
    skip = f"/api/v1/schedules/{result['id']}/skip"
    assert client.post(skip).get_json()["schedule"]["next_run_at"] == "2027-03-27T01:00:00+01:00"
    assert client.post(skip).get_json()["schedule"]["next_run_at"] == "2027-04-02T23:00:00+02:00"
    data["time_block"] = {"start": "02:00", "end": "05:00", "days": [5]}
    assert client.post("/api/v1/schedules", json=data).status_code == 400
    data["time_block"]["start"] = "03:00"
    assert client.post("/api/v1/schedules", json=data).status_code == 201
    data["time_block"]["days"] = []
    assert client.post("/api/v1/schedules", json=data).status_code == 400


def test_private_screenshot_token_and_failed_refresh_preserves_image(tmp_path, monkeypatch):
    import httpx
    import pytest
    from backend.services.providers.webpage import WebpageCaptureError, capture_webpage_screenshot

    monkeypatch.setenv("BROWSERLESS_TOKEN", "local-renderer")
    screenshot = tmp_path / "news.jpg"
    original = make_image_bytes().getvalue()
    replies = [original, b"not a screenshot"]
    params_seen = []

    def fake_post(self, url, params, json):
        params_seen.append(params)
        return httpx.Response(200, request=httpx.Request("POST", url), content=replies.pop(0))

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    capture_webpage_screenshot("https://example.com", "http://browserless:3000", str(screenshot))
    with pytest.raises(WebpageCaptureError):
        capture_webpage_screenshot("https://example.com", "https://other.invalid", str(screenshot))
    assert params_seen == [{"blockAds": "true", "token": "local-renderer"}, {"blockAds": "true"}]
    assert screenshot.read_bytes() == original


def test_webpage_capture_uses_autoconsent_function_and_falls_back_to_screenshot(tmp_path, monkeypatch):
    import httpx
    from backend.services.providers.webpage import (
        capture_webpage_screenshot,
        has_autoconsent_bundle,
    )

    assert has_autoconsent_bundle() is True
    screenshot = tmp_path / "dmi.jpg"
    jpeg_bytes = make_image_bytes().getvalue()
    calls = []

    def fake_post_primary(self, url, params, json):
        calls.append((url, params, json))
        return httpx.Response(
            200,
            headers={"content-type": "image/jpeg"},
            request=httpx.Request("POST", url),
            content=jpeg_bytes,
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post_primary)
    capture_webpage_screenshot(
        "https://www.dmi.dk/lokation/show/DK/2618425/København/",
        "http://browserless:3000",
        str(screenshot),
    )
    assert len(calls) == 1
    assert calls[0][0] == "http://browserless:3000/function"
    assert calls[0][1]["blockAds"] == "true"
    assert calls[0][2]["context"]["url"] == "https://www.dmi.dk/lokation/show/DK/2618425/København/"
    assert calls[0][2]["context"]["width"] == 1280
    assert calls[0][2]["context"]["height"] == 768
    assert calls[0][2]["context"]["deviceScaleFactor"] == 2
    assert len(calls[0][2]["context"]["autoconsentGzipB64"]) > 100_000
    assert screenshot.read_bytes() == jpeg_bytes

    # If /function is disabled (404) and /screenshot rejects blockAds (400),
    # capture cleanly falls back to /screenshot without blockAds.
    calls.clear()

    def fake_post_fallback(self, url, params, json):
        calls.append((url, dict(params), json))
        if url.endswith("/function"):
            return httpx.Response(404, request=httpx.Request("POST", url), content=b"Not Found")
        if "blockAds" in params:
            return httpx.Response(400, request=httpx.Request("POST", url), content=b"Bad Request")
        return httpx.Response(
            200,
            headers={"content-type": "image/png"},
            request=httpx.Request("POST", url),
            content=jpeg_bytes,
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post_fallback)
    capture_webpage_screenshot("https://www.dmi.dk/", "http://browserless:3000", str(screenshot))
    assert [c[0] for c in calls] == [
        "http://browserless:3000/function",
        "http://browserless:3000/screenshot",
        "http://browserless:3000/screenshot",
    ]
    assert "blockAds" not in calls[-1][1]
    assert calls[-1][2]["options"]["type"] == "png"
    assert calls[-1][2]["viewport"]["deviceScaleFactor"] == 2
    assert calls[-1][2]["addScriptTag"] and calls[-1][2]["addStyleTag"]


def test_webpage_viewport_adapts_to_orientation_and_preserves_saved_crops(app, sample_device, monkeypatch):
    from pathlib import Path
    from PIL import Image
    from backend.extensions import db
    from backend.models import ContentItem, CropConfig
    from backend.services.display_pipeline import _webpage_capture_viewport, refresh_content_item

    # Uncropped captures match target orientation and aspect ratio at 2x HiDPI.
    assert _webpage_capture_viewport((800, 480), has_crop=False) == (1280, 768, 2)
    assert _webpage_capture_viewport((480, 800), has_crop=False) == (768, 1280, 2)
    # Saved manual crops preserve exact pixel dimensions (both legacy 1x and HiDPI 2x).
    assert _webpage_capture_viewport((480, 800), existing_size=(1280, 900), has_crop=True) == (1280, 900, 1)
    assert _webpage_capture_viewport((480, 800), existing_size=(2560, 1536), has_crop=True) == (1280, 768, 2)

    # Refreshing a legacy .jpg webpage upgrades it cleanly to lossless .png and uses portrait viewport.
    seen_viewports = []

    def fake_capture(url, browserless_url, filepath, token="", width=1280, height=768, device_scale_factor=2, **_kw):
        seen_viewports.append((width, height, device_scale_factor, Path(filepath).suffix))
        Image.new("RGB", (width * device_scale_factor, height * device_scale_factor), "white").save(filepath, format="PNG")
        return filepath

    monkeypatch.setattr("backend.services.display_pipeline.capture_webpage_screenshot", fake_capture)
    with app.app_context():
        media = Path(app.config["MEDIA_FOLDER"])
        legacy_file = media / "webpage_legacy.jpg"
        Image.new("RGB", (1280, 900), "white").save(legacy_file, format="JPEG")
        item = ContentItem(
            kind="webpage", title="DMI", filename="webpage_legacy.jpg",
            source_url="https://www.dmi.dk/", width=1280, height=900,
        )
        db.session.add(item)
        db.session.commit()

        refresh_content_item(item, target_size=(480, 800), device_id=sample_device)
        assert item.filename == "webpage_legacy.png"
        assert (media / "webpage_legacy.png").is_file()
        assert not legacy_file.exists()
        assert seen_viewports[-1] == (768, 1280, 2, ".png")
        assert (item.width, item.height) == (1536, 2560)

        # Once a manual crop is saved, refreshing preserves the existing HiDPI dimensions.
        db.session.add(CropConfig(
            content_id=item.id, device_id=sample_device,
            x=100, y=100, width=600, height=1000, fit_mode="cover",
        ))
        db.session.commit()
        refresh_content_item(item, target_size=(800, 480), device_id=sample_device)
        assert seen_viewports[-1] == (768, 1280, 2, ".png")
