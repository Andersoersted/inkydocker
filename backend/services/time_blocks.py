"""Weekly schedule windows in the display hub's local timezone."""

from collections.abc import Iterator
from datetime import datetime, time, timedelta
from typing import TypedDict


class TimeBlock(TypedDict):
    first_date: str
    start: str
    end: str
    days: list[int]  # Monday = 0. Overnight blocks belong to the day they start.


def validate_block(value: dict, first: datetime) -> TimeBlock:
    if not isinstance(value, dict):
        raise ValueError("Invalid time block")
    days = value.get("days")
    if not isinstance(days, list) or not days or any(type(d) is not int or not 0 <= d <= 6 for d in days):
        raise ValueError("Select at least one weekday")
    start, end = value.get("start"), value.get("end")
    for clock in (start, end):
        if not isinstance(clock, str) or len(clock) != 5 or clock[2] != ":":
            raise ValueError("Use HH:MM for the block start and end")
        time.fromisoformat(clock)
    if start == end:
        raise ValueError("Choose different start and end times")
    return TimeBlock(first_date=first.date().isoformat(), start=start, end=end, days=sorted(set(days)))


def _windows(block: TimeBlock, reference: datetime) -> Iterator[tuple[datetime, datetime]]:
    start = time.fromisoformat(block["start"])
    end = time.fromisoformat(block["end"])
    # Include yesterday for overnight blocks, and next week for a single weekday.
    for offset in range(-1, 8):
        day = reference.date() + timedelta(days=offset)
        if day.weekday() in block["days"]:
            yield (
                datetime.combine(day, start, reference.tzinfo),
                datetime.combine(day + timedelta(days=end <= start), end, reference.tzinfo),
            )


def next_in_block(block: TimeBlock, earliest: datetime, minutes: int | None) -> datetime:
    """Find the first slot on or after earliest. Reset the cadence at every opening."""
    step = timedelta(minutes=minutes or 1440)
    for opening, closing in _windows(block, earliest):
        if closing <= earliest or opening.date().isoformat() < block["first_date"]:
            continue
        if earliest <= opening:
            return opening
        count, remainder = divmod(earliest - opening, step)
        slot = opening + step * (count + bool(remainder))
        if slot < closing:
            return slot
    raise ValueError("No matching weekday")


def in_same_window(block: TimeBlock, due: datetime, now: datetime) -> bool:
    return any(opening <= due <= now < closing for opening, closing in _windows(block, now))


def blocks_overlap(left: TimeBlock, right: TimeBlock) -> bool:
    """Compare a representative week, including midnight and Sunday wraparound."""
    monday = datetime(2024, 1, 1)
    return any(
        a < d and c < b
        for a, b in _windows(left, monday)
        for c, d in _windows(right, monday)
    )
