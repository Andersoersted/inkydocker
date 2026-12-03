"""
Scheduling: recurrence maths and running due events.

Each ScheduleEvent stores its *next* run time. When it runs (or is missed),
one-off events are marked as sent and recurring events move to their next
occurrence, so a display being offline once never kills a recurring event.
"""
import calendar
import logging
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from flask import current_app

from models import BrowserlessConfig, Device, ScheduleEvent, Screenshot, db
from services import screenshots
from services.sending import send_to_device

log = logging.getLogger(__name__)

RECURRENCES = ("none", "daily", "weekly", "monthly")
# How long after its time an event may still run (covers retries and short restarts).
GRACE = timedelta(minutes=15)


def tz():
    return ZoneInfo(current_app.config["TIMEZONE"])


def now():
    return datetime.now(tz())


def parse(value):
    """Parse a stored or submitted ISO datetime into the schedule's time zone."""
    if not value:
        raise ValueError("Missing date/time")
    dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz())
    return dt.astimezone(tz())


def add_months(dt, months=1):
    month = dt.month - 1 + months
    year = dt.year + month // 12
    month = month % 12 + 1
    day = min(dt.day, calendar.monthrange(year, month)[1])
    return dt.replace(year=year, month=month, day=day)


def next_occurrence(dt, recurrence):
    """Next run after `dt`, keeping the same local wall-clock time across DST."""
    naive = dt.replace(tzinfo=None)
    if recurrence == "daily":
        naive += timedelta(days=1)
    elif recurrence == "weekly":
        naive += timedelta(weeks=1)
    elif recurrence == "monthly":
        naive = add_months(naive)
    else:
        return None
    return naive.replace(tzinfo=dt.tzinfo)


def occurrences(event, start, end, limit=400):
    """Run times of `event` within [start, end) for the calendar."""
    try:
        dt = parse(event.datetime_str)
    except ValueError:
        return []
    recurrence = (event.recurrence or "none").lower()
    if recurrence == "none":
        return [dt] if start <= dt < end else []
    result = []
    while dt < end and len(result) < limit:
        if dt >= start:
            result.append(dt)
        dt = next_occurrence(dt, recurrence)
    return result


def finish(event, error=None, when=None):
    """Record the outcome and move the event on (mark sent / advance recurrence)."""
    when = when or now()
    event.last_error = error
    recurrence = (event.recurrence or "none").lower()
    if recurrence == "none":
        event.sent = True
    else:
        dt = parse(event.datetime_str)
        while dt <= when:
            dt = next_occurrence(dt, recurrence)
        event.datetime_str = dt.isoformat()
        event.sent = False
    db.session.commit()


def run_event(event):
    """Send an event's picture now. Raises on failure."""
    device = Device.query.filter_by(address=event.device).first()
    if device is None:
        raise RuntimeError("The display for this event no longer exists")

    if event.refresh_screenshot:
        shot = Screenshot.query.filter_by(filename=event.filename).first()
        config = BrowserlessConfig.query.filter_by(active=True).first()
        if shot and config:
            path = os.path.join(current_app.config["SCREENSHOTS_FOLDER"], shot.filename)
            try:
                screenshots.capture(shot.url, config, path)
                shot.last_updated = datetime.utcnow()
                db.session.commit()
            except screenshots.ScreenshotError as exc:
                # Still send the previous screenshot rather than nothing.
                log.warning("Refreshing screenshot '%s' failed: %s", shot.name, exc)

    send_to_device(event.filename, device)


def run_due_events(retry_window=GRACE):
    """Run every event whose time has come. Called by the scheduler every 30 s."""
    current = now()
    for event in ScheduleEvent.query.filter_by(sent=False).all():
        try:
            due = parse(event.datetime_str)
        except ValueError:
            event.sent, event.last_error = True, f"Invalid date: {event.datetime_str!r}"
            db.session.commit()
            continue
        if due > current:
            continue
        if current - due > retry_window:
            log.warning("Event %s was missed (due %s)", event.id, due)
            finish(event, "Missed: InkyDocker was not running at the scheduled time", current)
            continue
        try:
            run_event(event)
            log.warning("Event %s: sent %s to %s", event.id, event.filename, event.device)
            finish(event, None, current)
        except Exception as exc:
            db.session.rollback()
            message = str(exc)
            log.warning("Event %s failed (will retry until %s): %s", event.id, due + retry_window, message)
            event = db.session.get(ScheduleEvent, event.id)
            if event is None:
                continue
            if current + timedelta(seconds=30) - due > retry_window:
                finish(event, message, current)  # out of retries
            else:
                event.last_error = message
                db.session.commit()
