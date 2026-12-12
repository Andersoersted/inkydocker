"""Small post-commit hints for the local gateway and deadline scheduler.

Receipts and queue pointers live in SQLite. Datagram loss cannot roll back a
successful send. No credentials, photos or application text go in these hints.
"""
from __future__ import annotations

import json
import os
import socket

from flask import current_app, has_app_context
from sqlalchemy import event
from sqlalchemy.orm import Session

_TOPICS = {
    "schedule_plans": "schedules",
    "devices": "devices", "pi_links": "devices", "send_history": "devices",
    "content_items": "content", "crop_configs": "content", "schedule_rules": "schedules",
    "immich_albums": "immich", "immich_assets": "immich", "app_settings": "ai-status",
}


def publish(topic, device_id=None):
    path = os.environ.get("INKY_EVENTS_SOCKET")
    if not path:
        return
    hint = {"topic": topic}
    if device_id is not None:
        hint["device_id"] = device_id
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.setblocking(False)
            sock.sendto(json.dumps(hint).encode(), path)
    except OSError:
        # The gateway may be restarting or coalescing a burst of writes.
        pass


@event.listens_for(Session, "after_flush")
def _collect(session, _context):
    hints = session.info.setdefault("inky_events", set())
    for obj in (*session.new, *session.dirty, *session.deleted):
        table = getattr(obj, "__tablename__", "")
        if table not in _TOPICS:
            continue
        if obj in session.dirty and not session.is_modified(obj, include_collections=False):
            continue
        key = None
        if _TOPICS[table] == "devices":
            key = obj.id if table == "devices" else obj.device_id
        hints.add((_TOPICS[table], key))


@event.listens_for(Session, "after_commit")
def _committed(session):
    if session.in_nested_transaction():
        return
    hints = session.info.pop("inky_events", set())
    for topic, key in hints:
        publish(topic, key)
    if hints and has_app_context():
        scheduler = current_app.extensions.get("inky_deadlines")
        if scheduler:
            scheduler.changed({topic for topic, _ in hints})


@event.listens_for(Session, "after_rollback")
def _rolled_back(session):
    if not session.in_nested_transaction():
        session.info.pop("inky_events", None)
