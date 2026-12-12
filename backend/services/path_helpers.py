"""Safe filesystem path helpers."""

from __future__ import annotations

import os
from werkzeug.security import safe_join


def safe_file_path(base_dir: str, filename: str) -> str | None:
    """Safely join base_dir and filename, returning None if path traversal is attempted."""
    if not filename or "/" in filename or "\\" in filename:
        return None
    joined = safe_join(os.path.abspath(base_dir), filename)
    if not joined:
        return None
    base_real = os.path.realpath(base_dir)
    target_real = os.path.realpath(joined)
    if os.path.commonpath([base_real, target_real]) != base_real:
        return None
    return joined


def thumb_path_for(thumb_folder: str, filename: str) -> str:
    """Return the WebP thumbnail filesystem path corresponding to a media filename."""
    base = os.path.splitext(filename)[0]
    return os.path.join(thumb_folder, f"{base}.webp")
