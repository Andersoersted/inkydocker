"""E-ink display device model."""

from __future__ import annotations

from datetime import datetime, timezone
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
    last_sent_content_id = db.Column(
        db.Integer, db.ForeignKey("content_items.id", ondelete="SET NULL"), nullable=True
    )
    last_sent_at = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)

    last_sent_content = db.relationship("ContentItem", foreign_keys=[last_sent_content_id])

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
            "last_sent_content_id": self.last_sent_content_id,
            "last_sent": last_sent,
            "last_sent_at": self.last_sent_at.isoformat() if self.last_sent_at else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
