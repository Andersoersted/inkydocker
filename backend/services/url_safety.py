"""Shared URL, path-segment, and MIME-type safety validators."""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit

SAFE_IMAGE_MIMES = frozenset({
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/gif",
    "image/bmp",
    "image/tiff",
    "image/avif",
    "image/heic",
    "image/heif",
})

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_CONTROL_OR_SPACE_RE = re.compile(r"[\s\x00-\x1f\x7f]")


def _is_blocked_ip(host: str) -> bool:
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return (
        ip.is_loopback
        or ip.is_link_local
        or ip.is_unspecified
        or ip.is_multicast
        or ip.is_reserved
    )


def validate_external_url(url: str, *, allow_private_lan: bool = True) -> str:
    """Validate a user-supplied HTTP(S) URL against unsafe schemes and local/metadata SSRF."""
    cleaned = (url or "").strip()
    if not cleaned or _CONTROL_OR_SPACE_RE.search(cleaned):
        raise ValueError("Enter a valid HTTP or HTTPS URL")
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Only http:// and https:// URLs are allowed")
    host = parts.hostname.lower().rstrip(".")
    if host in ("localhost", "ip6-localhost", "metadata.google.internal"):
        raise ValueError("Localhost and metadata URLs are not allowed")
    if _is_blocked_ip(host):
        raise ValueError("Loopback, link-local, and metadata IP addresses are not allowed")
    if not allow_private_lan:
        try:
            ip = ipaddress.ip_address(host.strip("[]"))
            if ip.is_private:
                raise ValueError("Private network URLs are not allowed")
        except ValueError as exc:
            if "Private network" in str(exc):
                raise
    return cleaned


def validate_safe_path_id(value: str, label: str = "identifier") -> str:
    """Ensure a remote resource ID cannot inject path segments, traversal, or query strings."""
    cleaned = (value or "").strip()
    if not cleaned or cleaned in (".", "..") or ".." in cleaned or not _SAFE_SEGMENT_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid {label}")
    return cleaned


def sanitize_image_mime(content_type: str | None, default: str = "application/octet-stream") -> str:
    """Restrict proxied upstream image responses to safe non-executable image MIME types."""
    mime = (content_type or "").split(";", 1)[0].strip().lower()
    return mime if mime in SAFE_IMAGE_MIMES else default
