"""HTTP client for communicating with inky-node and legacy rpiinky e-ink displays."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import httpx


class DeviceCommunicationError(Exception):
    """Raised when communicating with an e-ink display fails."""


class DeviceUnsupportedActionError(DeviceCommunicationError):
    """Raised when a connected node does not support a modern v1 action."""


def normalize_device_url(address: str) -> str:
    addr = (address or "").strip().rstrip("/")
    if not addr:
        raise ValueError("Device address cannot be empty")
    if not addr.startswith(("http://", "https://")):
        addr = f"http://{addr}"
    return addr


def _build_headers(api_token: Optional[str] = None) -> Dict[str, str]:
    headers = {"User-Agent": "InkyDocker/2.0"}
    token = (api_token or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
        headers["X-Inky-Token"] = token
    return headers


def _normalize_orientation(value: Optional[str]) -> str:
    val = (value or "").strip().lower()
    if val in ("portrait", "vertical"):
        return "portrait"
    return "landscape"


def _parse_display_info(raw_info: Dict[str, Any], api_version: str) -> Dict[str, Any]:
    colour = str(raw_info.get("colour") or raw_info.get("color") or "").strip()
    model = str(raw_info.get("model") or "").strip()
    if model and colour:
        display_name = f"{model} ({colour})"
    elif model:
        display_name = model
    else:
        display_name = "Unknown Display"

    resolution_val = raw_info.get("resolution")
    if isinstance(resolution_val, list) and len(resolution_val) == 2:
        resolution = f"{resolution_val[0]}x{resolution_val[1]}"
    elif isinstance(resolution_val, str) and "x" in resolution_val.lower():
        resolution = resolution_val.lower()
    else:
        resolution = "800x480"

    caps_raw = raw_info.get("capabilities")
    if isinstance(caps_raw, list):
        capabilities: List[str] = [str(c) for c in caps_raw]
    elif api_version == "v1":
        capabilities = ["metrics", "preview", "clear", "test", "reboot", "update", "system_update", "logs"]
    else:
        capabilities = ["preview", "update", "system_update"]

    return {
        "display_name": display_name,
        "resolution": resolution,
        "orientation": _normalize_orientation(raw_info.get("orientation")),
        "node_id": raw_info.get("node_id"),
        "hostname": raw_info.get("hostname"),
        "node_version": str(raw_info.get("version") or ("1.0" if api_version == "v1" else "legacy")),
        "api_version": api_version,
        "capabilities": capabilities,
        "raw": raw_info,
    }


def send_image_to_device(
    address: str,
    image_bytes: bytes,
    filename: str,
    extra_data: Optional[Dict[str, str]] = None,
    timeout: float = 120.0,
    api_token: Optional[str] = None,
) -> httpx.Response:
    base_url = normalize_device_url(address)
    headers = _build_headers(api_token)

    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(
                f"{base_url}/api/v1/display/image",
                files={"file": (filename, image_bytes, "image/jpeg")},
                data=extra_data or None,
                headers=headers,
            )
            if response.status_code in (404, 405):
                response = client.post(
                    f"{base_url}/send_image",
                    files={"file": (filename, image_bytes, "image/jpeg")},
                    data=extra_data or None,
                    headers=headers,
                )
    except httpx.TimeoutException as exc:
        raise DeviceCommunicationError(
            f"Timed out after {timeout}s sending image to {base_url}"
        ) from exc
    except httpx.RequestError as exc:
        raise DeviceCommunicationError(
            f"Network error sending image to {base_url}: {exc}"
        ) from exc

    if response.status_code not in (200, 201, 202, 302):
        raise DeviceCommunicationError(
            f"Device returned HTTP {response.status_code}: {response.text}"
        )
    return response


def fetch_display_info(
    address: str,
    timeout: float = 5.0,
    api_token: Optional[str] = None,
) -> Dict[str, Any]:
    base_url = normalize_device_url(address)
    headers = _build_headers(api_token)
    api_version = "v1"

    try:
        response = httpx.get(f"{base_url}/api/v1/info", timeout=timeout, headers=headers)
        if response.status_code in (404, 405):
            api_version = "legacy"
            response = httpx.get(f"{base_url}/display_info", timeout=timeout, headers=headers)
        response.raise_for_status()
        raw_info = response.json()
    except httpx.TimeoutException as exc:
        raise DeviceCommunicationError("Connection timed out. Device may be offline.") from exc
    except httpx.HTTPStatusError as exc:
        raise DeviceCommunicationError(f"HTTP error: {exc.response.status_code}") from exc
    except Exception as exc:
        raise DeviceCommunicationError(f"Error fetching display info: {exc}") from exc

    # If the node returned legacy /display_info payload shape without api_version/node_id
    if isinstance(raw_info, dict) and "api_version" in raw_info:
        api_version = f"v{raw_info['api_version']}" if str(raw_info["api_version"]).isdigit() else str(raw_info["api_version"])

    return _parse_display_info(raw_info if isinstance(raw_info, dict) else {}, api_version)


def check_device_online(
    address: str,
    timeout: float = 5.0,
    api_token: Optional[str] = None,
) -> bool:
    try:
        base_url = normalize_device_url(address)
        headers = _build_headers(api_token)
        response = httpx.get(f"{base_url}/api/v1/info", timeout=timeout, headers=headers)
        if response.status_code == 200:
            return True
        if response.status_code in (404, 405):
            response = httpx.get(f"{base_url}/display_info", timeout=timeout, headers=headers)
            return response.status_code == 200
        return False
    except Exception:
        return False


def set_device_orientation_remote(
    address: str,
    orientation: str,
    timeout: float = 5.0,
    api_token: Optional[str] = None,
) -> None:
    base_url = normalize_device_url(address)
    headers = _build_headers(api_token)
    norm = _normalize_orientation(orientation)
    legacy_val = "horizontal" if norm == "landscape" else "vertical"

    try:
        response = httpx.post(
            f"{base_url}/api/v1/display/orientation",
            json={"orientation": norm},
            timeout=timeout,
            headers=headers,
        )
        if response.status_code in (404, 405):
            response = httpx.post(
                f"{base_url}/set_orientation",
                data={"orientation": legacy_val},
                timeout=timeout,
                headers=headers,
            )
        response.raise_for_status()
    except Exception as exc:
        raise DeviceCommunicationError(f"Could not set remote orientation: {exc}") from exc


def fetch_node_metrics(
    address: str,
    timeout: float = 5.0,
    api_token: Optional[str] = None,
) -> Dict[str, Any]:
    base_url = normalize_device_url(address)
    headers = _build_headers(api_token)
    try:
        response = httpx.get(f"{base_url}/api/v1/metrics", timeout=timeout, headers=headers)
        if response.status_code in (404, 405):
            return {"supported": False}
        response.raise_for_status()
        data = response.json()
    except httpx.TimeoutException as exc:
        raise DeviceCommunicationError("Timed out fetching node metrics.") from exc
    except httpx.HTTPStatusError as exc:
        raise DeviceCommunicationError(f"Metrics HTTP error: {exc.response.status_code}") from exc
    except Exception as exc:
        raise DeviceCommunicationError(f"Error fetching node metrics: {exc}") from exc

    return {
        "supported": True,
        "cpu_percent": data.get("cpu_percent", data.get("cpu")),
        "memory_percent": data.get("memory_percent", data.get("memory")),
        "disk_percent": data.get("disk_percent", data.get("disk")),
        "temperature_c": data.get("temperature_c", data.get("temperature")),
        "uptime_seconds": data.get("uptime_seconds", data.get("uptime")),
        "load_avg": data.get("load_avg"),
        "ip_address": data.get("ip_address"),
    }


def fetch_node_preview(
    address: str,
    timeout: float = 10.0,
    api_token: Optional[str] = None,
) -> Tuple[bytes, str]:
    base_url = normalize_device_url(address)
    headers = _build_headers(api_token)
    try:
        response = httpx.get(f"{base_url}/api/v1/preview", timeout=timeout, headers=headers)
        if response.status_code in (404, 405):
            response = httpx.get(
                f"{base_url}/static/images/current_image.png",
                timeout=timeout,
                headers=headers,
            )
        response.raise_for_status()
        content_type = response.headers.get("content-type", "image/png")
        return response.content, content_type
    except httpx.HTTPStatusError as exc:
        raise DeviceCommunicationError(f"Preview unavailable (HTTP {exc.response.status_code})") from exc
    except Exception as exc:
        raise DeviceCommunicationError(f"Could not fetch live preview: {exc}") from exc


ACTION_ENDPOINTS: Dict[str, Tuple[str, Optional[str]]] = {
    "clear": ("/api/v1/display/clear", None),
    "test": ("/api/v1/display/test", None),
    "reboot": ("/api/v1/admin/reboot", None),
    "update": ("/api/v1/admin/update", "/update"),
    "system_update": ("/api/v1/admin/system-update", "/system_update"),
}


def trigger_node_action(
    address: str,
    action: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 30.0,
    api_token: Optional[str] = None,
) -> Dict[str, Any]:
    if action not in ACTION_ENDPOINTS:
        raise ValueError(f"Unknown node action: {action}")

    v1_path, legacy_path = ACTION_ENDPOINTS[action]
    base_url = normalize_device_url(address)
    headers = _build_headers(api_token)

    try:
        response = httpx.post(
            f"{base_url}{v1_path}",
            json=payload or {},
            timeout=timeout,
            headers=headers,
        )
        if response.status_code in (404, 405):
            if legacy_path:
                response = httpx.post(f"{base_url}{legacy_path}", timeout=timeout, headers=headers)
            else:
                raise DeviceUnsupportedActionError(
                    f"This node does not support '{action}'. Upgrade to modernized inky-node v1."
                )
        response.raise_for_status()
    except DeviceUnsupportedActionError:
        raise
    except httpx.TimeoutException as exc:
        # Reboot/update may drop the connection immediately; treat carefully
        if action in ("reboot", "update", "system_update"):
            return {"status": "accepted", "message": f"Action '{action}' triggered on node."}
        raise DeviceCommunicationError(f"Action '{action}' timed out.") from exc
    except httpx.HTTPStatusError as exc:
        raise DeviceCommunicationError(
            f"Action '{action}' failed (HTTP {exc.response.status_code}): {exc.response.text}"
        ) from exc
    except Exception as exc:
        raise DeviceCommunicationError(f"Error running '{action}': {exc}") from exc

    try:
        data = response.json()
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {"status": "ok", "message": response.text.strip() or f"Action '{action}' completed."}


def fetch_node_logs(
    address: str,
    lines: int = 100,
    timeout: float = 10.0,
    api_token: Optional[str] = None,
) -> Dict[str, Any]:
    base_url = normalize_device_url(address)
    headers = _build_headers(api_token)
    try:
        response = httpx.get(
            f"{base_url}/api/v1/admin/logs",
            params={"lines": lines},
            timeout=timeout,
            headers=headers,
        )
        if response.status_code in (404, 405):
            return {"supported": False, "lines": []}
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        if "application/json" in content_type:
            data = response.json()
            log_lines = data.get("lines", [])
            return {"supported": True, "lines": log_lines if isinstance(log_lines, list) else [str(log_lines)]}
        return {"supported": True, "lines": response.text.splitlines()}
    except httpx.HTTPStatusError as exc:
        raise DeviceCommunicationError(f"Logs HTTP error: {exc.response.status_code}") from exc
    except Exception as exc:
        raise DeviceCommunicationError(f"Could not fetch node logs: {exc}") from exc
