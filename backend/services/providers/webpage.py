"""Browserless HTTP screenshot provider for webpage snapshots."""

from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import tempfile

import httpx
from PIL import Image

from backend.services.url_safety import validate_external_url


class WebpageCaptureError(Exception):
    """Raised when capturing a webpage screenshot fails."""


def capture_webpage_screenshot(
    url: str,
    browserless_url: str,
    filepath: str,
    token: str = "",
    width: int = 1280,
    height: int = 900,
    full_page: bool = False,
    timeout: float = 90.0,
) -> str:
    """Capture a webpage screenshot via Browserless's /screenshot REST endpoint."""
    try:
        url = validate_external_url(url)
    except ValueError as exc:
        raise WebpageCaptureError(str(exc)) from exc
    base = (browserless_url or "").strip().rstrip("/")
    if not base:
        raise WebpageCaptureError(
            "Browserless URL is not configured. Set it in Settings first."
        )
    if not base.startswith(("http://", "https://")):
        base = f"http://{base}"
    try:
        base = validate_external_url(base)
    except ValueError as exc:
        raise WebpageCaptureError(f"Invalid Browserless URL: {exc}") from exc

    endpoint = f"{base}/screenshot"
    if base == "http://browserless:3000" and not token:
        token = os.environ.get("BROWSERLESS_TOKEN", "")
    params = {"token": token} if token else {}
    payload = {
        "url": url,
        "options": {
            "type": "jpeg",
            "quality": 92,
            "fullPage": full_page,
        },
        "viewport": {
            "width": width,
            "height": height,
        },
        "gotoOptions": {
            "waitUntil": "networkidle2",
            "timeout": 60000,
        },
    }

    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(endpoint, params=params, json=payload)
            response.raise_for_status()
            # A failed refresh must leave the last good screenshot intact.
            with Image.open(BytesIO(response.content)) as image:
                image.load()
            target = Path(filepath)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete_on_close=False) as tmp:
                tmp.write(response.content)
                tmp.close()
                os.replace(tmp.name, target)
        return filepath
    except httpx.TimeoutException as exc:
        raise WebpageCaptureError("Timed out waiting for Browserless screenshot.") from exc
    except httpx.HTTPStatusError as exc:
        raise WebpageCaptureError(
            f"Browserless returned HTTP {exc.response.status_code}."
        ) from exc
    except Exception as exc:
        raise WebpageCaptureError("Could not load a valid screenshot from Browserless.") from exc
