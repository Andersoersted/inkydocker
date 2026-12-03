"""
Talking to e-ink displays over HTTP.

Device API used:
    GET  /display_info   -> {"model": ..., "colour": ..., "resolution": [w, h]}
    POST /send_image     multipart form field "file" (JPEG)
    POST /system_update  update OS and reboot
    POST /update         update the display application
    GET  /backup         download a disk image (opened directly by the browser)
"""
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import httpx

SEND_TIMEOUT = 120
CONNECT_TIMEOUT = 10
PALETTE = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6", "#ec4899", "#14b8a6", "#f97316"]


class DeviceError(Exception):
    """A user-facing problem talking to a display."""


def normalize_address(address):
    address = (address or "").strip().rstrip("/")
    if not address:
        raise DeviceError("Please enter the display's address")
    if not address.startswith(("http://", "https://")):
        address = "http://" + address
    return address


def fetch_display_info(address, timeout=5.0):
    """Ask a display for its model and resolution."""
    url = normalize_address(address)
    try:
        response = httpx.get(f"{url}/display_info", timeout=timeout,
                             headers={"User-Agent": "InkyDocker"})
        response.raise_for_status()
        raw = response.json()
    except httpx.TimeoutException:
        raise DeviceError(f"No answer from {url} (timed out). Is the display switched on?")
    except httpx.HTTPStatusError as exc:
        raise DeviceError(f"{url} answered with HTTP {exc.response.status_code}")
    except (httpx.HTTPError, ValueError) as exc:
        raise DeviceError(f"Could not read display info from {url}: {exc}")

    model = str(raw.get("model") or "").strip()
    colour = str(raw.get("colour") or raw.get("color") or "").strip()
    resolution = raw.get("resolution") or []
    display_name = " ".join(p for p in (model, f"({colour})" if colour else "") if p) or "Unknown display"
    if isinstance(resolution, (list, tuple)) and len(resolution) == 2:
        resolution = f"{int(resolution[0])}x{int(resolution[1])}"
    elif isinstance(resolution, str) and "x" in resolution:
        resolution = resolution.strip()
    else:
        resolution = None
    return {"display_name": display_name, "resolution": resolution}


def is_online(device, timeout=5.0):
    try:
        return httpx.get(f"{device.url}/display_info", timeout=timeout).status_code == 200
    except httpx.HTTPError:
        return False


def check_all(devices):
    """Return {device_id: online} for all devices, checked in parallel."""
    if not devices:
        return {}
    with ThreadPoolExecutor(max_workers=min(8, len(devices))) as pool:
        results = pool.map(is_online, devices)
    return {d.id: ok for d, ok in zip(devices, results)}


def _response_failed(body):
    """Some displays answer HTTP 200 with an error message in the body."""
    text = (body or "").strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            status = str(data.get("status", "")).lower()
            return status in ("error", "failed", "fail") or bool(data.get("error"))
    except ValueError:
        pass
    return text.lower().startswith("error")


def send_image(device, image):
    """Send a rendered PIL image to a display. Raises DeviceError on failure."""
    fd, path = tempfile.mkstemp(prefix="inky_", suffix=".jpg")
    os.close(fd)
    try:
        image.save(path, "JPEG", quality=95)
        url = f"{device.url}/send_image"
        if shutil.which("curl"):
            # curl is what these displays have been proven to work with.
            result = subprocess.run(
                ["curl", "-sS", "--connect-timeout", str(CONNECT_TIMEOUT),
                 "--max-time", str(SEND_TIMEOUT), "-F", f"file=@{path};type=image/jpeg",
                 "-w", "\n%{http_code}", url],
                capture_output=True, text=True, timeout=SEND_TIMEOUT + 15,
            )
            if result.returncode != 0:
                raise DeviceError(f"Could not reach '{device.friendly_name}' at {device.url}: "
                                  f"{result.stderr.strip() or 'curl error ' + str(result.returncode)}")
            body, _, code = result.stdout.rpartition("\n")
            status = int(code) if code.strip().isdigit() else 0
        else:
            with open(path, "rb") as f:
                response = httpx.post(url, files={"file": (os.path.basename(path), f, "image/jpeg")},
                                      timeout=httpx.Timeout(SEND_TIMEOUT, connect=CONNECT_TIMEOUT))
            body, status = response.text, response.status_code
    except subprocess.TimeoutExpired:
        raise DeviceError(f"'{device.friendly_name}' did not finish receiving the image in time")
    except httpx.HTTPError as exc:
        raise DeviceError(f"Could not reach '{device.friendly_name}' at {device.url}: {exc}")
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

    if status >= 400 or status == 0:
        raise DeviceError(f"'{device.friendly_name}' rejected the image (HTTP {status}): {body.strip()[:200]}")
    if _response_failed(body):
        raise DeviceError(f"'{device.friendly_name}' reported an error: {body.strip()[:200]}")


def post_command(device, command, timeout=15.0):
    """Fire a maintenance command (system_update / update) at a display."""
    if command not in ("system_update", "update"):
        raise DeviceError("Unknown command")
    try:
        response = httpx.post(f"{device.url}/{command}", timeout=timeout)
    except httpx.TimeoutException:
        # The display often reboots before answering; that is not a failure.
        return
    except httpx.HTTPError as exc:
        raise DeviceError(f"Could not reach '{device.friendly_name}': {exc}")
    if response.status_code >= 400:
        raise DeviceError(f"'{device.friendly_name}' answered with HTTP {response.status_code}")
