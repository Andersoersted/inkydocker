"""Unified content item, per-device crop config, and send history models."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from backend.extensions import db


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ContentItem(db.Model):
    """Unified media item representing a photo, webpage snapshot, or smart widget."""

    __tablename__ = "content_items"

    id = db.Column(db.Integer, primary_key=True)
    kind = db.Column(db.String(32), nullable=False, default="photo")  # photo | webpage | widget
    title = db.Column(db.String(256), nullable=False)
    filename = db.Column(db.String(256), unique=True, nullable=False)

    # Webpage fields
    source_url = db.Column(db.String(1024), nullable=True)

    # Smart widget fields
    widget_type = db.Column(db.String(64), nullable=True)  # weather | note | rss
    widget_config_json = db.Column(db.Text, nullable=True)

    # Metadata & AI tags
    tags = db.Column(db.String(512), nullable=True, default="")
    ai_tags = db.Column(db.Text, nullable=True)  # Last AI additions, excluding manual tags
    description = db.Column(db.Text, nullable=True, default="")
    favorite = db.Column(db.Boolean, default=False, nullable=False)
    width = db.Column(db.Integer, nullable=True)
    height = db.Column(db.Integer, nullable=True)
    file_size = db.Column(db.Integer, nullable=True)

    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow, nullable=False)

    crops = db.relationship(
        "CropConfig", backref="content", cascade="all, delete-orphan", lazy="dynamic"
    )

    @property
    def tag_list(self) -> list[str]:
        if not self.tags:
            return []
        return [t.strip() for t in self.tags.split(",") if t.strip()]

    @property
    def widget_config(self) -> dict:
        if not self.widget_config_json:
            return {}
        try:
            return json.loads(self.widget_config_json)
        except Exception:
            return {}

    @widget_config.setter
    def widget_config(self, value: dict) -> None:
        self.widget_config_json = json.dumps(value or {})

    def to_dict(self) -> dict:
        ts = int(self.updated_at.timestamp()) if self.updated_at else 0
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "filename": self.filename,
            "source_url": self.source_url,
            "widget_type": self.widget_type,
            "widget_config": self.widget_config,
            "tags": self.tag_list,
            "description": self.description or "",
            "favorite": bool(self.favorite),
            "width": self.width,
            "height": self.height,
            "file_size": self.file_size,
            "media_url": f"/media/{self.filename}?v={ts}",
            "thumbnail_url": f"/thumbnails/{self.filename}?v={ts}",
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class CropConfig(db.Model):
    """Per-device (or default) crop & fit settings for a ContentItem."""

    __tablename__ = "crop_configs"
    __table_args__ = (
        db.UniqueConstraint("content_id", "device_id", name="uq_crop_content_device"),
    )

    id = db.Column(db.Integer, primary_key=True)
    content_id = db.Column(
        db.Integer, db.ForeignKey("content_items.id", ondelete="CASCADE"), nullable=False
    )
    device_id = db.Column(
        db.Integer, db.ForeignKey("devices.id", ondelete="CASCADE"), nullable=True
    )
    x = db.Column(db.Float, nullable=False, default=0.0)
    y = db.Column(db.Float, nullable=False, default=0.0)
    width = db.Column(db.Float, nullable=False, default=0.0)
    height = db.Column(db.Float, nullable=False, default=0.0)
    fit_mode = db.Column(db.String(16), nullable=False, default="cover")  # cover | contain
    background_color = db.Column(db.String(16), nullable=False, default="#ffffff")
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow, nullable=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "content_id": self.content_id,
            "device_id": self.device_id,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "fit_mode": self.fit_mode,
            "background_color": self.background_color,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class SendHistory(db.Model):
    """Audit log of images pushed to e-ink displays."""

    __tablename__ = "send_history"

    id = db.Column(db.Integer, primary_key=True)
    content_id = db.Column(
        db.Integer, db.ForeignKey("content_items.id", ondelete="SET NULL"), nullable=True
    )
    device_id = db.Column(
        db.Integer, db.ForeignKey("devices.id", ondelete="CASCADE"), nullable=False
    )
    status = db.Column(db.String(16), nullable=False, default="success")  # success | error
    message = db.Column(db.String(512), nullable=True)
    sent_at = db.Column(db.DateTime, default=utcnow, nullable=False)

    content = db.relationship("ContentItem", foreign_keys=[content_id])

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "content_id": self.content_id,
            "content_title": self.content.title if self.content else None,
            "device_id": self.device_id,
            "status": self.status,
            "message": self.message,
            "sent_at": self.sent_at.isoformat() if self.sent_at else None,
        }
