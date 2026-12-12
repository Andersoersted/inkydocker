"""Timezone, UTC timestamp, and schedule recurrence utilities."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

DEFAULT_TIMEZONE = "Europe/Copenhagen"


def utcnow() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def get_timezone() -> ZoneInfo:
    tz_name = os.environ.get("TZ", DEFAULT_TIMEZONE) or DEFAULT_TIMEZONE
    try:
        return ZoneInfo(tz_name)
    except Exception:
        return ZoneInfo(DEFAULT_TIMEZONE)


def now_local() -> datetime:
    return datetime.now(get_timezone())


def parse_iso_datetime(dt_str: str) -> datetime:
    if not dt_str or not isinstance(dt_str, str):
        raise ValueError("Datetime string must be a non-empty string")
    cleaned = dt_str.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    tz = get_timezone()
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def compute_next_run(
    current_dt: datetime,
    rule_type: str,
    interval_minutes: int | None = None,
) -> datetime | None:
    """Compute the next run datetime for a schedule rule, or None for one-time rules."""
    rt = (rule_type or "once").strip().lower()
    if rt == "once":
        return None
    if rt == "daily":
        return current_dt + timedelta(days=1)
    if rt == "weekly":
        return current_dt + timedelta(weeks=1)
    if rt == "monthly":
        return current_dt + timedelta(days=30)
    if rt in ("interval", "playlist"):
        mins = max(1, int(interval_minutes or 60))
        return current_dt + timedelta(minutes=mins)
    return None
