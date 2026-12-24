"""Unit tests for image processing, widgets, path safety, and time helpers."""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest
from PIL import Image

from backend.services.device_client import normalize_device_url
from backend.services.image_processing import (
    allowed_upload,
    parse_resolution,
    prepare_image_for_device,
)
from backend.services.path_helpers import safe_file_path
from backend.services.providers.widgets import render_widget
from backend.services.time_helpers import compute_next_run, parse_iso_datetime


class TestImageProcessing:
    def test_parse_resolution(self):
        assert parse_resolution("800x480") == (800, 480)
        with pytest.raises(ValueError):
            parse_resolution("bad")

    def test_cover_landscape_and_portrait_rotation(self, tmp_path):
        src = tmp_path / "photo.jpg"
        Image.new("RGB", (1200, 900), (20, 80, 160)).save(src)

        land = prepare_image_for_device(str(src), "800x480", orientation="landscape")
        assert land.size == (800, 480)

        port_hw = prepare_image_for_device(
            str(src), "800x480", orientation="portrait", rotate_for_hardware=True
        )
        assert port_hw.size == (800, 480)

        port_preview = prepare_image_for_device(
            str(src), "800x480", orientation="portrait", rotate_for_hardware=False
        )
        assert port_preview.size == (480, 800)

    def test_contain_fit_mode_letterboxes_with_background(self, tmp_path):
        src = tmp_path / "square.jpg"
        Image.new("RGB", (500, 500), (255, 0, 0)).save(src)

        out = prepare_image_for_device(
            str(src),
            "800x480",
            orientation="landscape",
            crop_info={"fit_mode": "contain", "background_color": "#ffffff"},
        )
        assert out.size == (800, 480)
        # Corner pixel should be white letterbox matte, center pixel red
        assert out.getpixel((5, 5)) == (255, 255, 255)
        assert out.getpixel((400, 240))[0] > 200


class TestSmartWidgets:
    def test_render_note_widget(self, tmp_path):
        out = tmp_path / "note.png"
        render_widget("note", {"headline": "Hello", "body": "E-ink test note"}, str(out), (800, 480))
        with Image.open(out) as img:
            assert img.format == "PNG"
            assert img.size == (800, 480)

    def test_render_weather_widget_mocked(self, tmp_path, monkeypatch):
        fake_data = {
            "_location_label": "Copenhagen, Denmark",
            "current": {
                "temperature_2m": 18.4,
                "relative_humidity_2m": 62,
                "weather_code": 2,
                "wind_speed_10m": 14.0,
            },
            "daily": {
                "time": ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04", "2026-06-05"],
                "temperature_2m_max": [19, 20, 21, 18, 17],
                "temperature_2m_min": [11, 12, 13, 10, 9],
                "weather_code": [1, 2, 3, 61, 0],
            },
        }
        monkeypatch.setattr("backend.services.providers.widgets._fetch_open_meteo", lambda loc: fake_data)
        out = tmp_path / "weather.jpg"
        render_widget("weather", {"location": "Copenhagen", "units": "metric"}, str(out), (800, 480))
        with Image.open(out) as img:
            assert img.size == (800, 480)

    def test_render_rss_widget_mocked(self, tmp_path, monkeypatch):
        rss_xml = b"""<?xml version="1.0"?>
        <rss><channel>
            <item><title>First Headline</title></item>
            <item><title>Second Headline</title></item>
        </channel></rss>"""
        fake_resp = MagicMock(content=rss_xml)
        fake_resp.raise_for_status = lambda: None
        fake_client = MagicMock()
        fake_client.__enter__.return_value.get.return_value = fake_resp
        monkeypatch.setattr("backend.services.providers.widgets.httpx.Client", lambda **kw: fake_client)

        out = tmp_path / "rss.jpg"
        render_widget("rss", {"feed_url": "https://example.com/rss", "title": "News"}, str(out), (800, 480))
        with Image.open(out) as img:
            assert img.size == (800, 480)


class TestHelpers:
    def test_allowed_upload_and_safe_path(self, tmp_path):
        assert allowed_upload("photo.heic")
        assert allowed_upload("pic.webp")
        assert not allowed_upload("malware.exe")
        assert safe_file_path(str(tmp_path), "ok.jpg") is not None
        assert safe_file_path(str(tmp_path), "../escape.jpg") is None

    def test_normalize_url_and_time_recurrence(self, monkeypatch):
        assert normalize_device_url("192.168.1.5:5000/") == "http://192.168.1.5:5000"
        monkeypatch.setenv("TZ", "Europe/Copenhagen")
        dt = parse_iso_datetime("2026-06-15T08:00:00")
        assert dt.tzinfo == ZoneInfo("Europe/Copenhagen")
        assert compute_next_run(dt, "once") is None
        assert compute_next_run(dt, "daily") == datetime(2026, 6, 16, 8, 0, tzinfo=dt.tzinfo)
        assert compute_next_run(dt, "interval", 90) == datetime(2026, 6, 15, 9, 30, tzinfo=dt.tzinfo)
        assert compute_next_run(dt, "playlist", 120) == datetime(2026, 6, 15, 10, 0, tzinfo=dt.tzinfo)
