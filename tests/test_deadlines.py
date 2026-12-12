from datetime import timedelta
import json
from pathlib import Path
import socket
import tempfile
import time

from backend.extensions import db
from backend.models import Device, ScheduleRule
from backend.services import scheduler_service as scheduler
from backend.services.time_helpers import now_local


def test_commit_only_is_visible_and_rolled_back_changes_are_discarded(app, monkeypatch):
    with tempfile.TemporaryDirectory(dir="/tmp") as directory, app.app_context(), socket.socket(
        socket.AF_UNIX, socket.SOCK_DGRAM
    ) as receiver:
        path = str(Path(directory) / "events.sock")
        receiver.bind(path)
        receiver.settimeout(1)
        monkeypatch.setenv("INKY_EVENTS_SOCKET", path)
        db.session.add(Device(friendly_name="aborted", address="x"))
        db.session.flush()
        db.session.rollback()
        # A schedule and its newly assigned device id are delivered after commit.
        device = Device(friendly_name="test", address="test.local")
        db.session.add(device)
        db.session.flush()
        db.session.add(ScheduleRule(name="test", device_id=device.id, rule_type="playlist",
                                    next_run_at=now_local().isoformat()))
        db.session.commit()
        items = [json.loads(receiver.recv(1024)) for _ in range(2)]
        assert {"topic":"devices", "device_id":device.id} in items
        assert {"topic":"schedules"} in items
        receiver.setblocking(False)
        try:
            receiver.recv(1024)
        except BlockingIOError:
            pass
        else:
            raise AssertionError("Unexpected event after rollback")


def test_sleeping_scheduler_picks_up_new_rule_and_does_not_spin(app, sample_device):
    with app.app_context():
        assert not list(scheduler._next_schedule(now_local()))
        assert not list(scheduler._next_update(now_local()))
        assert not list(scheduler._next_sync(now_local()))
    manager = scheduler.Deadlines(app)
    manager.jobs = [manager.jobs[0]]
    app.extensions["inky_deadlines"] = manager
    manager.start()
    try:
        time.sleep(0.1)
        with app.app_context():
            rule = ScheduleRule(name="empty", device_id=sample_device, rule_type="playlist",
                                next_run_at=(now_local() + timedelta(seconds=0.1)).isoformat())
            db.session.add(rule)
            db.session.commit()
            key = rule.id
        stop = time.monotonic() + 3
        while time.monotonic() < stop:
            with app.app_context():
                if db.session.get(ScheduleRule, key).last_status == "error":
                    assert 0 < min(scheduler._next_schedule(now_local())) <= 30
                    return
            time.sleep(0.03)
        raise AssertionError("Did not wake for a newly committed schedule")
    finally:
        manager.close()


def test_missing_photo_retries_only_after_backoff_even_on_another_wakeup(app, sample_device):
    with app.app_context():
        rule = ScheduleRule(name="removed", device_id=sample_device, rule_type="once",
                            next_run_at=now_local().isoformat())
        db.session.add(rule)
        db.session.commit()
    assert scheduler.run_due_schedules(app) == 1
    with app.app_context():
        assert 0 < min(scheduler._next_schedule(now_local())) <= 30
    assert scheduler.run_due_schedules(app) == 0
