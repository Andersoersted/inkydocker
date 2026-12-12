"""Unified content item, per-device crop config, and send history models."""

from __future__ import annotations

import json
from datetime import datetime
from typing import List, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.extensions import db
from backend.services.time_helpers import utcnow


class ContentItem(db.Model):
    """Unified media item representing a photo, webpage snapshot, or smart widget."""

    __tablename__ = "content_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(32), nullable=False, default="photo")
    title: Mapped[str] = mapped_column(String(256), nullable=False)
    filename: Mapped[str] = mapped_column(String(256), unique=True, nullable=False)
    # Keep the source identity even when a retained copy leaves its last album.
    immich_asset_id: Mapped[Optional[str]] = mapped_column(String(128))
    immich_quality: Mapped[Optional[str]] = mapped_column(String(20))
    immich_checksum: Mapped[Optional[str]] = mapped_column(String(128))

    # Webpage fields
    source_url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)

    # Smart widget fields
    widget_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    widget_config_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Metadata & AI tags
    tags: Mapped[Optional[str]] = mapped_column(String(512), nullable=True, default="")
    ai_tags: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True, default="")
    favorite: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    file_size: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow, nullable=False
    )

    crops: Mapped[List[CropConfig]] = relationship(
        "CropConfig", back_populates="content", cascade="all, delete-orphan"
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
            "media_url": f"/media/{self.filename}?v={ts}" + ("&view=1" if self.immich_asset_id else ""),
            "thumbnail_url": f"/thumbnails/{self.filename}?v={ts}",
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class CropConfig(db.Model):
    """Per-device (or default) crop & fit settings for a ContentItem."""

    __tablename__ = "crop_configs"
    __table_args__ = (
        UniqueConstraint("content_id", "device_id", name="uq_crop_content_device"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    content_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("content_items.id", ondelete="CASCADE"), nullable=False
    )
    device_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("devices.id", ondelete="CASCADE"), nullable=True
    )
    x: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    y: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    width: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    height: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    fit_mode: Mapped[str] = mapped_column(String(16), nullable=False, default="cover")
    background_color: Mapped[str] = mapped_column(String(16), nullable=False, default="#ffffff")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow, nullable=False
    )

    content: Mapped[ContentItem] = relationship("ContentItem", back_populates="crops")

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

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    immich_album_id: Mapped[Optional[str]] = mapped_column(String(128))
    content_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("content_items.id", ondelete="SET NULL"), nullable=True
    )
    device_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("devices.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="success")
    message: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    sent_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    content: Mapped[Optional[ContentItem]] = relationship(
        "ContentItem", foreign_keys=[content_id]
    )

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
