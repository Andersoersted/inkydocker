"""Scheduling rules and photo-rotation playlists."""

from __future__ import annotations

from datetime import datetime, timezone
from backend.extensions import db


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ScheduleRule(db.Model):
    """
    Represents a scheduled display update:
    - once: send content_id once at next_run_at
    - daily / weekly / monthly: recurring send at next_run_at
    - interval: send every interval_minutes (ideal for weather/webpages)
    - playlist: rotate matching photos every interval_minutes (or daily/weekly)
    """

    __tablename__ = "schedule_rules"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(128), nullable=False)
    device_id = db.Column(
        db.Integer, db.ForeignKey("devices.id", ondelete="CASCADE"), nullable=False
    )
    content_id = db.Column(
        db.Integer, db.ForeignKey("content_items.id", ondelete="CASCADE"), nullable=True
    )

    rule_type = db.Column(
        db.String(24), nullable=False, default="once"
    )  # once | daily | weekly | monthly | interval | playlist
    next_run_at = db.Column(db.String(64), nullable=False)  # ISO-8601 local timestamp
    interval_minutes = db.Column(db.Integer, nullable=True)

    # Playlist filters (used when rule_type == 'playlist')
    playlist_tag = db.Column(db.String(128), nullable=True)
    playlist_favorites_only = db.Column(db.Boolean, default=False, nullable=False)
    last_playlist_content_id = db.Column(db.Integer, nullable=True)

    refresh_before_send = db.Column(db.Boolean, default=True, nullable=False)
    enabled = db.Column(db.Boolean, default=True, nullable=False)
    last_run_at = db.Column(db.String(64), nullable=True)
    last_status = db.Column(db.String(32), nullable=True)
    last_message = db.Column(db.String(512), nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)

    device = db.relationship("Device", foreign_keys=[device_id])
    content = db.relationship("ContentItem", foreign_keys=[content_id])

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "device_id": self.device_id,
            "device_name": self.device.friendly_name if self.device else None,
            "device_color": self.device.color if self.device else "#64748b",
            "content_id": self.content_id,
            "content_title": self.content.title if self.content else None,
            "content_kind": self.content.kind if self.content else None,
            "content_thumbnail": (
                f"/thumbnails/{self.content.filename}" if self.content else None
            ),
            "rule_type": self.rule_type,
            "next_run_at": self.next_run_at,
            "interval_minutes": self.interval_minutes,
            "playlist_tag": self.playlist_tag,
            "playlist_favorites_only": bool(self.playlist_favorites_only),
            "refresh_before_send": bool(self.refresh_before_send),
            "enabled": bool(self.enabled),
            "last_run_at": self.last_run_at,
            "last_status": self.last_status,
            "last_message": self.last_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
