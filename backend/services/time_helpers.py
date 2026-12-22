"""Timezone, UTC timestamp, and schedule recurrence utilities."""

from __future__ import annotations

import os
from calendar import monthrange
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from backend.services.time_blocks import TimeBlock, next_in_block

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
    monthly_day: int | None = None,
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
        year = current_dt.year + (current_dt.month == 12)
        month = current_dt.month % 12 + 1
        day = min(monthly_day or current_dt.day, monthrange(year, month)[1])
        return current_dt.replace(year=year, month=month, day=day)
    if rt in ("interval", "playlist"):
        mins = max(1, int(interval_minutes or 60))
        if current_dt.tzinfo is not None:
            return (current_dt.astimezone(timezone.utc) + timedelta(minutes=mins)).astimezone(current_dt.tzinfo)
        return current_dt + timedelta(minutes=mins)
    return None


def first_runs_by_day(
    start: datetime, rule_type: str, interval_minutes: int | None, block: TimeBlock | None = None
) -> list[str]:
    """Show one entry per day for the upcoming week, even for minute playlists."""
    end = start.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=7)
    runs = []
    current = start
    while current < end:
        runs.append(current.isoformat())
        midnight = current.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        if block:
            current = next_in_block(block, midnight, interval_minutes)
        elif rule_type == "daily":
            current += timedelta(days=1)
        elif rule_type in ("interval", "playlist"):
            step = timedelta(minutes=max(1, interval_minutes or 60))
            steps, remainder = divmod(midnight - current, step)
            current += step * (steps + bool(remainder))
        else:
            break
    return runs
