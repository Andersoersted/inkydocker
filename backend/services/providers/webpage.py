"""Browserless HTTP screenshot provider for webpage snapshots."""

from __future__ import annotations

import httpx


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
    base = (browserless_url or "").strip().rstrip("/")
    if not base:
        raise WebpageCaptureError(
            "Browserless URL is not configured. Set it in Settings first."
        )
    if not base.startswith(("http://", "https://")):
        base = f"http://{base}"

    endpoint = f"{base}/screenshot"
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
            with open(filepath, "wb") as f:
                f.write(response.content)
        return filepath
    except httpx.TimeoutException as exc:
        raise WebpageCaptureError("Timed out waiting for Browserless screenshot.") from exc
    except httpx.HTTPStatusError as exc:
        raise WebpageCaptureError(
            f"Browserless returned HTTP {exc.response.status_code}: {exc.response.text[:200]}"
        ) from exc
    except Exception as exc:
        raise WebpageCaptureError(f"Could not capture webpage: {exc}") from exc
