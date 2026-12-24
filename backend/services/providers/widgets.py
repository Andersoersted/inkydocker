"""Built-in high-contrast smart widgets rendered cleanly for e-ink displays."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import textwrap
import xml.etree.ElementTree as ET

import httpx
from PIL import Image, ImageDraw, ImageFont

from backend.services.time_helpers import now_local
from backend.services.url_safety import validate_external_url

MAX_RSS_BYTES = 2 * 1024 * 1024

WIDGET_TYPES = {
    "weather": {
        "name": "Weather Dashboard",
        "description": "Live local weather & 4-day forecast powered by Open-Meteo (no API key needed).",
    },
    "note": {
        "name": "Editorial Note & Date",
        "description": "Clean typographic card with today's date, headline, and custom message or quote.",
    },
    "rss": {
        "name": "RSS News Digest",
        "description": "Newspaper-style headlines fetched from any RSS or Atom feed URL.",
    },
}

WMO_CODES = {
    0: "Clear Sky",
    1: "Mostly Clear",
    2: "Partly Cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Rime Fog",
    51: "Light Drizzle",
    53: "Drizzle",
    55: "Heavy Drizzle",
    61: "Light Rain",
    63: "Rain",
    65: "Heavy Rain",
    71: "Light Snow",
    73: "Snow",
    75: "Heavy Snow",
    80: "Rain Showers",
    81: "Showers",
    82: "Heavy Showers",
    95: "Thunderstorm",
}

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]

FONT_BOLD_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = FONT_BOLD_CANDIDATES if bold else FONT_CANDIDATES
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _fetch_open_meteo(location: str) -> dict:
    with httpx.Client(timeout=10.0) as client:
        geo = client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1, "language": "en", "format": "json"},
        )
        geo.raise_for_status()
        results = geo.json().get("results") or []
        if not results:
            raise ValueError(f"Could not find location: {location}")
        place = results[0]
        lat, lon = place["latitude"], place["longitude"]
        resolved_name = place.get("name", location)
        country = place.get("country", "")

        wx = client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min",
                "forecast_days": 5,
                "timezone": "auto",
            },
        )
        wx.raise_for_status()
        data = wx.json()
        data["_location_label"] = f"{resolved_name}, {country}" if country else resolved_name
        return data


def render_weather_widget(config: dict, size: tuple[int, int] = (800, 480)) -> Image.Image:
    width, height = size
    location = (config.get("location") or "Copenhagen").strip()
    units = (config.get("units") or "metric").lower()
    theme = (config.get("theme") or "light").lower()

    bg = (252, 252, 250) if theme == "light" else (20, 22, 26)
    fg = (18, 20, 24) if theme == "light" else (245, 245, 242)
    muted = (105, 112, 122) if theme == "light" else (160, 168, 178)
    accent = (37, 99, 235) if theme == "light" else (96, 165, 250)
    divider = (224, 228, 234) if theme == "light" else (55, 60, 68)

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    try:
        data = _fetch_open_meteo(location)
        current = data.get("current", {})
        daily = data.get("daily", {})
        temp = current.get("temperature_2m", 0.0)
        humidity = current.get("relative_humidity_2m", 0)
        wind = current.get("wind_speed_10m", 0.0)
        code = int(current.get("weather_code", 0))
        condition = WMO_CODES.get(code, "Clear")
        loc_label = data.get("_location_label", location)

        if units == "imperial":
            temp = temp * 9 / 5 + 32
            unit_sym = "°F"
            wind_str = f"{wind * 0.621371:.0f} mph"
        else:
            unit_sym = "°C"
            wind_str = f"{wind:.0f} km/h"

        forecast_days: list[tuple[str, str, float, float]] = []
        dates = daily.get("time", [])[1:5]
        maxs = daily.get("temperature_2m_max", [])[1:5]
        mins = daily.get("temperature_2m_min", [])[1:5]
        codes = daily.get("weather_code", [])[1:5]
        for d_str, hi, lo, c in zip(dates, maxs, mins, codes):
            if units == "imperial":
                hi, lo = hi * 9 / 5 + 32, lo * 9 / 5 + 32
            forecast_days.append((d_str[5:], WMO_CODES.get(int(c), ""), hi, lo))
        error_msg = None
    except Exception as exc:
        loc_label = location
        temp = 0.0
        unit_sym = "°C"
        condition = "Weather Unavailable"
        humidity = 0
        wind_str = "--"
        forecast_days = []
        error_msg = str(exc)

    pad = max(24, width // 22)
    font_title = _load_font(max(22, height // 16), bold=True)
    font_date = _load_font(max(15, height // 26))
    font_temp = _load_font(max(58, height // 5), bold=True)
    font_cond = _load_font(max(22, height // 17), bold=True)
    font_meta = _load_font(max(16, height // 25))
    font_small = _load_font(max(14, height // 28))

    # Top accent bar
    draw.rectangle([(0, 0), (width, 8)], fill=accent)

    # Header
    now = now_local()
    draw.text((pad, pad), loc_label, fill=fg, font=font_title)
    date_text = now.strftime("%A, %d %B  •  %H:%M")
    draw.text((pad, pad + int(height * 0.08)), date_text, fill=muted, font=font_date)

    # Current temperature block
    mid_y = int(height * 0.28)
    if error_msg:
        draw.text((pad, mid_y), condition, fill=fg, font=font_cond)
        draw.text((pad, mid_y + 44), error_msg[:80], fill=muted, font=font_small)
    else:
        temp_str = f"{temp:.0f}{unit_sym}"
        draw.text((pad, mid_y), temp_str, fill=fg, font=font_temp)
        right_x = pad + int(width * 0.36)
        draw.text((right_x, mid_y + 10), condition, fill=accent, font=font_cond)
        draw.text(
            (right_x, mid_y + int(height * 0.11)),
            f"Humidity {humidity}%   •   Wind {wind_str}",
            fill=muted,
            font=font_meta,
        )

    # Forecast strip at bottom
    strip_y = int(height * 0.66)
    draw.line([(pad, strip_y), (width - pad, strip_y)], fill=divider, width=2)
    if forecast_days:
        col_w = (width - 2 * pad) // len(forecast_days)
        for idx, (day_label, cond_label, hi, lo) in enumerate(forecast_days):
            cx = pad + idx * col_w
            draw.text((cx, strip_y + 18), day_label, fill=muted, font=font_small)
            draw.text(
                (cx, strip_y + 46),
                f"{hi:.0f}° / {lo:.0f}°",
                fill=fg,
                font=font_meta,
            )
            draw.text((cx, strip_y + 78), cond_label[:16], fill=muted, font=font_small)

    return img


def render_note_widget(config: dict, size: tuple[int, int] = (800, 480)) -> Image.Image:
    width, height = size
    headline = (config.get("headline") or "Daily Note").strip()
    body = (config.get("body") or "Simplicity is the ultimate sophistication.").strip()
    footer = (config.get("footer") or "").strip()
    theme = (config.get("theme") or "light").lower()

    bg = (252, 250, 245) if theme == "light" else (22, 22, 24)
    fg = (24, 24, 27) if theme == "light" else (244, 244, 245)
    muted = (113, 113, 122) if theme == "light" else (161, 161, 170)
    accent = (217, 119, 6) if theme == "light" else (251, 191, 36)

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    pad = max(32, width // 16)
    font_date = _load_font(max(15, height // 26), bold=True)
    font_head = _load_font(max(30, height // 11), bold=True)
    font_body = _load_font(max(20, height // 19))
    font_foot = _load_font(max(15, height // 28))

    # Left vertical editorial bar
    draw.rectangle([(pad - 14, pad), (pad - 8, height - pad)], fill=accent)

    now = now_local()
    draw.text((pad + 12, pad), now.strftime("%A, %B %d, %Y").upper(), fill=accent, font=font_date)
    draw.text((pad + 12, pad + 36), headline[:48], fill=fg, font=font_head)

    wrap_chars = max(24, int((width - 2 * pad) / 13))
    lines = textwrap.wrap(body, width=wrap_chars)[:7]
    y = pad + int(height * 0.26)
    line_step = max(28, height // 13)
    for line in lines:
        draw.text((pad + 12, y), line, fill=fg, font=font_body)
        y += line_step

    if footer:
        draw.text((pad + 12, height - pad - 24), footer[:70], fill=muted, font=font_foot)

    return img


def render_rss_widget(config: dict, size: tuple[int, int] = (800, 480)) -> Image.Image:
    width, height = size
    feed_url = (config.get("feed_url") or "").strip()
    title = (config.get("title") or "Headlines").strip()
    max_items = int(config.get("max_items") or 5)
    theme = (config.get("theme") or "light").lower()

    bg = (255, 255, 255) if theme == "light" else (18, 20, 24)
    fg = (15, 23, 42) if theme == "light" else (241, 245, 249)
    muted = (100, 116, 139) if theme == "light" else (148, 163, 184)
    divider = (226, 232, 240) if theme == "light" else (51, 65, 85)

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    headlines: list[str] = []
    error_msg: str | None = None
    if feed_url:
        try:
            feed_url = validate_external_url(feed_url)
            with httpx.Client(timeout=10.0, follow_redirects=True) as client:
                resp = client.get(feed_url, headers={"User-Agent": "InkyDocker/2.0"})
                resp.raise_for_status()
            if getattr(resp, "url", None):
                validate_external_url(str(resp.url))
            raw_xml = resp.content
            if len(raw_xml) > MAX_RSS_BYTES:
                raise ValueError("Feed response exceeds the 2 MiB safety limit.")
            root = ET.fromstring(raw_xml)
            # Support both RSS (<item><title>) and Atom (<entry><title>)
            items = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
            for item in items[:max_items]:
                t_el = item.find("title")
                if t_el is None:
                    t_el = item.find("{http://www.w3.org/2005/Atom}title")
                if t_el is not None and t_el.text:
                    headlines.append(t_el.text.strip())
        except Exception as exc:
            error_msg = str(exc)
    else:
        error_msg = "No RSS feed URL configured."

    pad = max(24, width // 22)
    font_head = _load_font(max(24, height // 15), bold=True)
    font_item = _load_font(max(18, height // 22), bold=True)
    font_small = _load_font(max(14, height // 28))

    now = now_local()
    draw.text((pad, pad), title, fill=fg, font=font_head)
    draw.text((width - pad - 150, pad + 8), now.strftime("%d %b • %H:%M"), fill=muted, font=font_small)
    header_y = pad + int(height * 0.12)
    draw.line([(pad, header_y), (width - pad, header_y)], fill=fg, width=3)

    y = header_y + 20
    if error_msg:
        draw.text((pad, y), f"Could not load feed: {error_msg[:80]}", fill=muted, font=font_small)
    elif not headlines:
        draw.text((pad, y), "No headlines found in feed.", fill=muted, font=font_small)
    else:
        row_h = max(48, (height - y - pad) // max(1, len(headlines)))
        max_chars = max(32, int((width - 2 * pad) / 11))
        for idx, headline in enumerate(headlines):
            short = headline if len(headline) <= max_chars else headline[: max_chars - 1] + "…"
            draw.text((pad, y + 6), f"{idx + 1}.  {short}", fill=fg, font=font_item)
            if idx < len(headlines) - 1:
                draw.line([(pad, y + row_h - 6), (width - pad, y + row_h - 6)], fill=divider, width=1)
            y += row_h

    return img


def render_widget(
    widget_type: str,
    config: dict,
    filepath: str,
    size: tuple[int, int] = (800, 480),
) -> str:
    """Render a smart widget atomically as lossless PNG (or crisp 4:4:4 JPEG for .jpg paths)."""
    wt = (widget_type or "").strip().lower()
    if wt == "weather":
        img = render_weather_widget(config, size=size)
    elif wt == "note":
        img = render_note_widget(config, size=size)
    elif wt == "rss":
        img = render_rss_widget(config, size=size)
    else:
        raise ValueError(f"Unsupported widget type: {widget_type!r}")

    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    rgb = img.convert("RGB")
    is_jpeg = target.suffix.lower() in (".jpg", ".jpeg")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete_on_close=False) as tmp:
        if is_jpeg:
            rgb.save(tmp, format="JPEG", quality=96, subsampling=0)
        else:
            rgb.save(tmp, format="PNG", optimize=True)
        tmp.close()
        os.replace(tmp.name, target)
    return filepath
