"""Schedule API (used by the calendar page)."""
from datetime import timedelta

from flask import Blueprint, abort, request

from models import Device, ScheduleEvent, Screenshot, db
from routes.common import body, device_from_body, fail, ok, picture_urls
from services import schedule
from services.devices import DeviceError
from services.imaging import ImageError
from services.sending import picture_exists

bp = Blueprint("schedule", __name__)


def _get(event_id):
    event = db.session.get(ScheduleEvent, event_id)
    if event is None:
        abort(404, description="Event not found")
    return event


def _apply(event, data, creating=False):
    """Validate submitted fields and copy them onto `event`. Raises ValueError."""
    if creating or "datetime" in data:
        try:
            when = schedule.parse(data.get("datetime"))
        except (TypeError, ValueError):
            raise ValueError("Choose a valid date and time")
        if creating and when < schedule.now() - timedelta(minutes=1):
            raise ValueError("That time is in the past")
        event.datetime_str = when.replace(microsecond=0).isoformat()
        event.sent = False
        event.last_error = None
    if creating or "device_id" in data:
        event.device = device_from_body(data).address
    if creating or "filename" in data:
        filename = data.get("filename")
        if not filename or not picture_exists(filename):
            raise ValueError("Choose an image or screenshot")
        event.filename = filename
    if creating or "recurrence" in data:
        recurrence = (data.get("recurrence") or "none").lower()
        if recurrence not in schedule.RECURRENCES:
            raise ValueError("Unknown repeat option")
        event.recurrence = recurrence
    if "refresh_screenshot" in data or creating:
        event.refresh_screenshot = bool(data.get("refresh_screenshot")) and \
            Screenshot.query.filter_by(filename=event.filename).first() is not None


@bp.route("/api/schedule/events")
def events():
    try:
        start = schedule.parse(request.args["start"])
        end = schedule.parse(request.args["end"])
    except (KeyError, ValueError):
        start = schedule.now() - timedelta(days=7)
        end = schedule.now() + timedelta(days=42)

    devices = {d.address: d for d in Device.query.all()}
    shots = {s.filename: s for s in Screenshot.query.all()}
    upcoming = schedule.now()
    result = []
    for event in ScheduleEvent.query.all():
        device = devices.get(event.device)
        picture = picture_urls(event.filename, shots.get(event.filename)) or {}
        recurrence = (event.recurrence or "none").lower()
        done = bool(event.sent) and recurrence == "none"
        for index, when in enumerate(schedule.occurrences(event, start, end)):
            is_next = when.isoformat() == schedule.parse(event.datetime_str).isoformat()
            result.append({
                "id": f"{event.id}-{index}",
                "title": picture.get("name") or event.filename,
                "start": when.isoformat(),
                "allDay": False,
                "backgroundColor": device.color if device else "#9ca3af",
                "borderColor": device.color if device else "#9ca3af",
                # Only the next run of a series can be dragged (it moves the whole series).
                "editable": not done and is_next,
                "classNames": [c for c in ("is-done" if done else "",
                                           "has-error" if event.last_error else "") if c],
                "extendedProps": {
                    "eventId": event.id,
                    "isNext": is_next and not done,
                    "deviceId": device.id if device else None,
                    "deviceName": device.friendly_name if device else "(removed display)",
                    "filename": event.filename,
                    "kind": picture.get("kind"),
                    "thumb": picture.get("thumb"),
                    "recurrence": recurrence,
                    "refreshScreenshot": bool(event.refresh_screenshot),
                    "sent": bool(event.sent),
                    "lastError": event.last_error,
                    "past": when < upcoming,
                },
            })
    return ok(events=result)


@bp.route("/api/schedule/events", methods=["POST"])
def create():
    event = ScheduleEvent()
    try:
        _apply(event, body(), creating=True)
    except ValueError as exc:
        return fail(str(exc))
    db.session.add(event)
    db.session.commit()
    return ok(id=event.id)


@bp.route("/api/schedule/events/<int:event_id>", methods=["PUT"])
def update(event_id):
    event = _get(event_id)
    try:
        _apply(event, body())
    except ValueError as exc:
        db.session.rollback()
        return fail(str(exc))
    db.session.commit()
    return ok()


@bp.route("/api/schedule/events/<int:event_id>", methods=["DELETE"])
def delete(event_id):
    db.session.delete(_get(event_id))
    db.session.commit()
    return ok()


@bp.route("/api/schedule/events/<int:event_id>/skip", methods=["POST"])
def skip(event_id):
    """Skip the next run of a repeating event."""
    event = _get(event_id)
    recurrence = (event.recurrence or "none").lower()
    if recurrence == "none":
        return fail("Only repeating events can skip a run")
    event.datetime_str = schedule.next_occurrence(schedule.parse(event.datetime_str), recurrence).isoformat()
    event.sent = False
    db.session.commit()
    return ok()


@bp.route("/api/schedule/events/<int:event_id>/run", methods=["POST"])
def run_now(event_id):
    """Send the event's picture right away (does not change the schedule)."""
    event = _get(event_id)
    try:
        schedule.run_event(event)
    except (DeviceError, ImageError, RuntimeError) as exc:
        db.session.rollback()
        return fail(str(exc), 502)
    return ok(message="Sent")
