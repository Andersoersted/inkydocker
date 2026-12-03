#!/usr/bin/env python3
"""
Scheduler process: sends scheduled pictures and keeps display status up to date.

Runs as its own process (see supervisord.conf). All state lives in the
database, so restarting it never loses or duplicates events.
"""
import logging
import signal
import sys
import time

from app import app
from models import Device, db
from services import devices
from services.schedule import run_due_events

TICK_SECONDS = 30
STATUS_EVERY_TICKS = 2  # check displays every minute

logging.basicConfig(level=logging.WARNING, stream=sys.stdout,
                    format="%(asctime)s [scheduler] %(levelname)s %(message)s")
log = logging.getLogger("scheduler")
_running = True


def _stop(*_):
    global _running
    _running = False


def refresh_device_status():
    all_devices = Device.query.all()
    for device_id, online in devices.check_all(all_devices).items():
        device = db.session.get(Device, device_id)
        if device is not None and device.online != online:
            device.online = online
            log.warning("%s is now %s", device.friendly_name, "online" if online else "offline")
    db.session.commit()


def main():
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    log.warning("Scheduler started (time zone %s)", app.config["TIMEZONE"])
    tick = 0
    while _running:
        started = time.monotonic()
        with app.app_context():
            for job in (run_due_events, refresh_device_status if tick % STATUS_EVERY_TICKS == 0 else None):
                if job is None:
                    continue
                try:
                    job()
                except Exception:
                    log.exception("%s failed", job.__name__)
                    db.session.rollback()
            db.session.remove()
        tick += 1
        # Sleep in small steps so SIGTERM stops us quickly.
        while _running and time.monotonic() - started < TICK_SECONDS:
            time.sleep(1)


if __name__ == "__main__":
    main()
