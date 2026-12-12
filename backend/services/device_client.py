"""HTTP client for communicating with networked e-ink displays."""

from __future__ import annotations

from typing import Any, Dict, Optional
import httpx


class DeviceCommunicationError(Exception):
    """Raised when communicating with an e-ink display fails."""


def normalize_device_url(address: str) -> str:
    addr = (address or "").strip().rstrip("/")
    if not addr:
        raise ValueError("Device address cannot be empty")
    if not addr.startswith(("http://", "https://")):
        addr = f"http://{addr}"
    return addr


def send_image_to_device(
    address: str,
    image_bytes: bytes,
    filename: str,
    extra_data: Optional[Dict[str, str]] = None,
    timeout: float = 120.0,
) -> httpx.Response:
    base_url = normalize_device_url(address)
    url = f"{base_url}/send_image"
    files = {"file": (filename, image_bytes, "image/jpeg")}
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(url, files=files, data=extra_data or None)
    except httpx.TimeoutException as exc:
        raise DeviceCommunicationError(
            f"Timed out after {timeout}s sending image to {base_url}"
        ) from exc
    except httpx.RequestError as exc:
        raise DeviceCommunicationError(
            f"Network error sending image to {base_url}: {exc}"
        ) from exc

    if response.status_code != 200:
        raise DeviceCommunicationError(
            f"Device returned HTTP {response.status_code}: {response.text}"
        )
    return response


def fetch_display_info(address: str, timeout: float = 5.0) -> Dict[str, Any]:
    base_url = normalize_device_url(address)
    try:
        response = httpx.get(
            f"{base_url}/display_info",
            timeout=timeout,
            headers={"User-Agent": "InkyDocker/2.0"},
        )
        response.raise_for_status()
        raw_info = response.json()
    except httpx.TimeoutException as exc:
        raise DeviceCommunicationError("Connection timed out. Device may be offline.") from exc
    except httpx.HTTPStatusError as exc:
        raise DeviceCommunicationError(f"HTTP error: {exc.response.status_code}") from exc
    except Exception as exc:
        raise DeviceCommunicationError(f"Error fetching display info: {exc}") from exc

    colour = str(raw_info.get("colour", "")).strip()
    model = str(raw_info.get("model", "")).strip()
    if model and colour:
        display_name = f"{model} ({colour})"
    elif model:
        display_name = model
    else:
        display_name = "Unknown Display"

    resolution_arr = raw_info.get("resolution", [])
    if isinstance(resolution_arr, list) and len(resolution_arr) == 2:
        resolution = f"{resolution_arr[0]}x{resolution_arr[1]}"
    else:
        resolution = "800x480"

    return {
        "display_name": display_name,
        "resolution": resolution,
        "raw": raw_info,
    }


def check_device_online(address: str, timeout: float = 5.0) -> bool:
    try:
        base_url = normalize_device_url(address)
        response = httpx.get(f"{base_url}/display_info", timeout=timeout)
        return response.status_code == 200
    except Exception:
        return False


def set_device_orientation_remote(address: str, orientation: str, timeout: float = 5.0) -> None:
    base_url = normalize_device_url(address)
    try:
        response = httpx.post(
            f"{base_url}/set_orientation",
            data={"orientation": orientation},
            timeout=timeout,
        )
        response.raise_for_status()
    except Exception as exc:
        raise DeviceCommunicationError(f"Could not set remote orientation: {exc}") from exc
