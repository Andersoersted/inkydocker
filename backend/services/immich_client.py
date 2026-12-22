"""HTTP client for interacting with a self-hosted Immich server via its REST API."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from io import BytesIO
from typing import Any

import httpx
from PIL import Image
from werkzeug.utils import secure_filename

from backend.services.image_processing import auto_orient_image, save_thumbnail
from backend.services.url_safety import sanitize_image_mime, validate_safe_path_id


class ImmichClientError(RuntimeError):
    """Raised when communication with the Immich server fails."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def normalize_immich_api_url(server_url: str) -> str:
    """Normalize a user-supplied Immich IP/URL to its base `/api` URL."""
    url = (server_url or "").strip().rstrip("/")
    if not url:
        raise ImmichClientError("Immich server URL or IP address is required")
    if not url.startswith(("http://", "https://")):
        url = f"http://{url}"
    if url.endswith("/api"):
        return url
    return f"{url}/api"


def build_local_filename(asset_id: str, original_filename: str | None) -> str:
    """Build a safe local filename using the full asset ID."""
    clean_id = "".join(ch for ch in (asset_id or "") if ch.isalnum())[:128] or "asset"
    raw_name = secure_filename(original_filename or "photo")
    stem = os.path.splitext(raw_name)[0] if raw_name else "photo"
    stem = stem[:80] or "photo"
    return f"immich_{clean_id}_{stem}.jpg"


def save_original(content: bytes, dest_path: str, *, thumbnail_path: str | None = None) -> tuple[str, int, int]:
    """Validate the download, keeping its exact bytes and upright crop dimensions."""
    with Image.open(BytesIO(content)) as source:
        source.load()
        oriented = auto_orient_image(source)
        width, height = oriented.size
        extension = {
            "JPEG": "jpg", "PNG": "png", "WEBP": "webp", "GIF": "gif",
            "HEIF": "heic", "AVIF": "avif", "TIFF": "tif", "BMP": "bmp",
        }.get(source.format, "bin")
        filename = os.path.splitext(dest_path)[0] + "." + extension
        with open(filename, "wb") as file:
            file.write(content)
        if thumbnail_path:
            save_thumbnail(oriented, thumbnail_path)
    return filename, width, height


def save_image_bytes_as_jpeg(content: bytes, dest_path: str, *, thumbnail_path: str | None = None) -> tuple[int, int]:
    """Decode image bytes, auto-orient, convert to RGB JPEG atomically, and return (w, h)."""
    if not content:
        raise ImmichClientError("Downloaded empty image payload from Immich")

    parent_dir = os.path.dirname(dest_path) or "."
    os.makedirs(parent_dir, exist_ok=True)

    try:
        with Image.open(BytesIO(content)) as raw_img:
            img = auto_orient_image(raw_img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            size = img.size
            fd, tmp_path = tempfile.mkstemp(prefix=".immich_", suffix=".jpg", dir=parent_dir)
            try:
                with os.fdopen(fd, "wb") as f:
                    # Preserve native resolution and avoid a second JPEG encode
                    # before the per-display crop when the source is upright.
                    if (
                        raw_img.format == "JPEG" and raw_img.mode == "RGB"
                        and raw_img.getexif().get(274, 1) == 1
                    ):
                        f.write(content)
                    else:
                        img.save(f, format="JPEG", quality=97, subsampling=0)
                os.replace(tmp_path, dest_path)
                if thumbnail_path:
                    save_thumbnail(img, thumbnail_path)
            except Exception:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                raise
    except ImmichClientError:
        raise
    except Exception as exc:
        raise ImmichClientError(f"Failed to decode/save image from Immich: {exc}") from exc

    return size


class ImmichClient:
    """Read-only access to Immich albums and assets via `x-api-key`."""

    def __init__(
        self,
        server_url: str,
        api_key: str,
        timeout: float = 30.0,
    ) -> None:
        self.api_url = normalize_immich_api_url(server_url)
        self.api_key = (api_key or "").strip()
        if not self.api_key:
            raise ImmichClientError("Immich API key is required")
        self.timeout = timeout

    def _headers(self, accept: str = "application/json") -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "Accept": accept,
        }

    def _handle_response_error(self, response: httpx.Response, context: str) -> None:
        if response.is_success:
            return
        status = response.status_code
        if status == 401:
            raise ImmichClientError(
                f"Immich authentication failed (401 Unauthorized) while {context}. Check your API key.",
                status_code=status,
            )
        if status == 403:
            raise ImmichClientError(
                f"Immich permission denied (403 Forbidden) while {context}. "
                "Check album.read, asset.read and asset.view. Originals also require asset.download.",
                status_code=status,
            )
        if status == 404:
            raise ImmichClientError(
                f"Immich resource not found (404) while {context}.",
                status_code=status,
            )
        detail = response.text[:200].strip() if response.text else response.reason_phrase
        raise ImmichClientError(
            f"Immich returned HTTP {status} while {context}: {detail}",
            status_code=status,
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        accept: str = "application/json",
        timeout: float | None = None,
    ) -> httpx.Response:
        # Immich uses POST for read-only metadata searches. Never send a write
        # or follow a redirect that could replay the POST against another route.
        if method != "GET" and (method, path) != ("POST", "/search/metadata"):
            raise ImmichClientError("InkyDocker only reads from Immich.")
        url = f"{self.api_url}{path}"
        try:
            with httpx.Client(timeout=timeout or self.timeout, follow_redirects=method == "GET") as client:
                return client.request(
                    method,
                    url,
                    headers=self._headers(accept=accept),
                    params=params,
                    json=json,
                )
        except httpx.RequestError as exc:
            raise ImmichClientError(f"Could not reach Immich at {self.api_url}: {exc}") from exc

    def ping(self) -> dict[str, Any]:
        """Verify that the Immich server is reachable."""
        resp = self._request("GET", "/server/ping", timeout=10.0)
        self._handle_response_error(resp, "pinging server")
        try:
            return resp.json()
        except ValueError:
            return {"res": resp.text.strip()}

    def test_connection(self) -> dict[str, Any]:
        """Verify server reachability and API key permissions."""
        ping_data = self.ping()
        albums = self.list_albums()
        return {
            "ok": True,
            "ping": ping_data,
            "album_count": len(albums),
        }

    def list_albums(self) -> list[dict[str, Any]]:
        """List accessible Immich albums (owned and shared, deduplicated by id)."""
        resp = self._request("GET", "/albums")
        self._handle_response_error(resp, "listing albums")
        try:
            raw_albums = resp.json()
        except ValueError as exc:
            raise ImmichClientError(f"Invalid JSON from Immich /albums: {exc}") from exc

        if not isinstance(raw_albums, list):
            raise ImmichClientError("Unexpected response format from Immich /albums")

        seen: dict[str, dict[str, Any]] = {}
        for item in raw_albums:
            if isinstance(item, dict) and item.get("id"):
                seen[item["id"]] = item

        # Older Immich versions require ?shared=true to include shared albums
        try:
            shared_resp = self._request("GET", "/albums", params={"shared": "true"})
            if shared_resp.is_success:
                shared_data = shared_resp.json()
                if isinstance(shared_data, list):
                    for item in shared_data:
                        if isinstance(item, dict) and item.get("id") and item["id"] not in seen:
                            seen[item["id"]] = item
        except Exception:
            pass

        normalized = [
            {
                "id": a["id"],
                "album_name": a.get("albumName") or "Untitled Album",
                "description": a.get("description") or "",
                "asset_count": int(a.get("assetCount", 0) or 0),
                "thumbnail_asset_id": a.get("albumThumbnailAssetId"),
                "shared": bool(a.get("shared", False)),
                "updated_at": a.get("updatedAt") or a.get("createdAt"),
            }
            for a in seen.values()
        ]
        normalized.sort(key=lambda x: (x["album_name"].lower(), x["id"]))
        return normalized

    def _album_assets(self, album_id: str, data: dict[str, Any]) -> Iterator[dict[str, Any]]:
        # Older Immich versions include the whole album in the detail response.
        if isinstance(data.get("assets"), list):
            yield from data["assets"]
            return

        # Immich 3 separates album metadata from membership. The albumIds/page
        # request works across 3.x, including servers before cursor support.
        if data.get("id") != album_id or "assetCount" not in data:
            raise ImmichClientError("Incomplete album metadata from Immich")
        query = {"albumIds": [album_id], "size": 250}
        if data.get("order") in ("asc", "desc"):
            query["order"] = data["order"]
        page = 1
        while True:
            resp = self._request("POST", "/search/metadata", json={**query, "page": page})
            self._handle_response_error(resp, "reading album contents")
            try:
                result = resp.json()
            except ValueError as exc:
                raise ImmichClientError("Invalid JSON from Immich album search") from exc

            assets = result.get("assets") if isinstance(result, dict) else None
            if not isinstance(assets, dict) or not isinstance(assets.get("items"), list):
                raise ImmichClientError("Incomplete album search results from Immich")
            if "nextPage" not in assets or assets.get("nextCursor") is not None:
                raise ImmichClientError("Unexpected pagination from Immich album search")
            items = assets["items"]
            if assets.get("count", len(items)) != len(items):
                raise ImmichClientError("Incomplete album search page from Immich")
            yield from items
            if assets["nextPage"] is None:
                return
            if not items or str(assets["nextPage"]) != str(page + 1):
                raise ImmichClientError("Invalid next page from Immich album search")
            page += 1

    def get_album(self, album_id: str) -> dict[str, Any]:
        """Fetch an Immich album and return its metadata + image-only assets."""
        try:
            album_id = validate_safe_path_id(album_id, "album ID")
        except ValueError as exc:
            raise ImmichClientError(str(exc)) from exc
        resp = self._request("GET", f"/albums/{album_id}")
        self._handle_response_error(resp, f"fetching album {album_id}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise ImmichClientError(f"Invalid JSON from Immich /albums/{album_id}: {exc}") from exc

        if not isinstance(data, dict) or data.get("id", album_id) != album_id:
            raise ImmichClientError("Invalid album metadata from Immich")
        expected = data.get("assetCount")
        if "assetCount" in data and (type(expected) is not int or expected < 0):
            raise ImmichClientError("Invalid asset count from Immich")

        # Sync detaches missing photos. Verify the whole album, including videos,
        # before returning anything that can be used to reconcile membership.
        seen: set[str] = set()
        image_assets = []
        skipped_non_images = 0
        for asset in self._album_assets(album_id, data):
            asset_id = asset.get("id") if isinstance(asset, dict) else None
            if not isinstance(asset_id, str) or not asset_id.strip():
                raise ImmichClientError("Incomplete asset in Immich album")
            if asset_id in seen or (expected is not None and len(seen) >= expected):
                raise ImmichClientError("Inconsistent Immich album contents. Retry the sync.")
            seen.add(asset_id)
            asset_type = str(asset.get("type", "IMAGE")).upper()
            if asset_type not in {"IMAGE", "VIDEO", "AUDIO", "OTHER"}:
                raise ImmichClientError("Invalid asset type in Immich album")
            if asset_type != "IMAGE":
                skipped_non_images += 1
                continue
            image_assets.append(
                {
                    "id": asset_id,
                    "original_filename": asset.get("originalFileName") or f"{asset_id}.jpg",
                    "checksum": asset.get("checksum"),
                    "file_created_at": asset.get("fileCreatedAt") or asset.get("localDateTime"),
                    "type": asset_type,
                }
            )

        if expected is not None and len(seen) != expected:
            raise ImmichClientError(
                f"Immich returned {len(seen)} of {expected} album items. Retry the sync."
            )
        return {
            "id": data.get("id", album_id),
            "album_name": data.get("albumName") or "Untitled Album",
            "description": data.get("description") or "",
            "thumbnail_asset_id": data.get("albumThumbnailAssetId"),
            "asset_count": len(image_assets),
            "skipped_non_images": skipped_non_images,
            "assets": image_assets,
        }

    def get_asset_thumbnail(
        self, asset_id: str, size: str = "thumbnail"
    ) -> tuple[bytes, str]:
        """Fetch an asset thumbnail or preview image bytes and content-type."""
        try:
            asset_id = validate_safe_path_id(asset_id, "asset ID")
        except ValueError as exc:
            raise ImmichClientError(str(exc)) from exc
        resp = self._request(
            "GET",
            f"/assets/{asset_id}/thumbnail",
            params={"size": size},
            accept="image/*",
            timeout=30.0,
        )
        self._handle_response_error(resp, f"fetching thumbnail for asset {asset_id}")
        content_type = sanitize_image_mime(resp.headers.get("content-type"), default="image/webp")
        return resp.content, content_type

    def download_asset_bytes(
        self, asset_id: str, quality: str = "original"
    ) -> tuple[bytes, str]:
        """Download an asset as the original binary (default) or an Immich preview."""
        try:
            asset_id = validate_safe_path_id(asset_id, "asset ID")
        except ValueError as exc:
            raise ImmichClientError(str(exc)) from exc
        if (quality or "original").lower() == "original":
            resp = self._request(
                "GET",
                f"/assets/{asset_id}/original",
                accept="application/octet-stream, image/*",
                timeout=60.0,
            )
            self._handle_response_error(resp, f"downloading original asset {asset_id}")
            content_type = (
                resp.headers.get("content-type", "application/octet-stream").split(";")[0].strip()
            )
            return resp.content, content_type

        return self.get_asset_thumbnail(asset_id, size="preview")
