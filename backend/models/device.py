"""E-ink display device model."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import List
from backend.extensions import db


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Device(db.Model):
    __tablename__ = "devices"

    id = db.Column(db.Integer, primary_key=True)
    friendly_name = db.Column(db.String(128), nullable=False)
    address = db.Column(db.String(256), nullable=False)
    color = db.Column(db.String(16), nullable=False, default="#3b82f6")
    orientation = db.Column(db.String(16), nullable=False, default="landscape")
    display_name = db.Column(db.String(128), default="Unknown")
    resolution = db.Column(db.String(32), nullable=False, default="800x480")
    online = db.Column(db.Boolean, default=False, nullable=False)

    # Modern inky-node metadata & authentication
    node_id = db.Column(db.String(128), nullable=True, index=True)
    hostname = db.Column(db.String(128), nullable=True)
    node_version = db.Column(db.String(64), nullable=True)
    api_token = db.Column(db.String(256), nullable=True)
    capabilities_json = db.Column(db.Text, nullable=True)
    last_seen_at = db.Column(db.DateTime, nullable=True)

    # Scheduled OS / inky-node maintenance controlled by InkyDocker
    auto_update_enabled = db.Column(db.Boolean, default=False, nullable=False)
    auto_update_kind = db.Column(db.String(32), default="both", nullable=False)  # app | os | both
    auto_update_day = db.Column(db.String(16), default="sun", nullable=False)  # daily | mon..sun
    auto_update_time = db.Column(db.String(8), default="03:00", nullable=False)  # HH:MM local TZ
    last_update_at = db.Column(db.DateTime, nullable=True)
    last_update_status = db.Column(db.String(32), nullable=True)
    last_update_message = db.Column(db.Text, nullable=True)

    last_sent_content_id = db.Column(
        db.Integer, db.ForeignKey("content_items.id", ondelete="SET NULL"), nullable=True
    )
    last_sent_at = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)

    last_sent_content = db.relationship("ContentItem", foreign_keys=[last_sent_content_id])

    @property
    def capabilities(self) -> List[str]:
        if not self.capabilities_json:
            return []
        try:
            parsed = json.loads(self.capabilities_json)
            return [str(x) for x in parsed] if isinstance(parsed, list) else []
        except Exception:
            return []

    @capabilities.setter
    def capabilities(self, value: List[str] | None) -> None:
        if not value:
            self.capabilities_json = None
        else:
            self.capabilities_json = json.dumps([str(x) for x in value])

    def to_dict(self) -> dict:
        last_sent = None
        if self.last_sent_content:
            last_sent = {
                "id": self.last_sent_content.id,
                "title": self.last_sent_content.title,
                "kind": self.last_sent_content.kind,
                "thumbnail_url": f"/thumbnails/{self.last_sent_content.filename}",
                "media_url": f"/media/{self.last_sent_content.filename}",
            }
        return {
            "id": self.id,
            "friendly_name": self.friendly_name,
            "address": self.address,
            "color": self.color,
            "orientation": self.orientation,
            "display_name": self.display_name,
            "resolution": self.resolution,
            "online": bool(self.online),
            "node_id": self.node_id,
            "hostname": self.hostname,
            "node_version": self.node_version,
            "has_token": bool(self.api_token),
            "capabilities": self.capabilities,
            "last_seen_at": self.last_seen_at.isoformat() if self.last_seen_at else None,
            "auto_update_enabled": bool(self.auto_update_enabled),
            "auto_update_kind": self.auto_update_kind or "both",
            "auto_update_day": self.auto_update_day or "sun",
            "auto_update_time": self.auto_update_time or "03:00",
            "last_update_at": self.last_update_at.isoformat() if self.last_update_at else None,
            "last_update_status": self.last_update_status,
            "last_update_message": self.last_update_message,
            "last_sent_content_id": self.last_sent_content_id,
            "last_sent": last_sent,
            "last_sent_at": self.last_sent_at.isoformat() if self.last_sent_at else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
