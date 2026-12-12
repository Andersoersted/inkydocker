"""E-ink display device model."""

from __future__ import annotations

import json
from datetime import datetime
from typing import TYPE_CHECKING, Optional

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.extensions import db
from backend.services.time_helpers import utcnow

if TYPE_CHECKING:
    from backend.models.content import ContentItem


class Device(db.Model):
    __tablename__ = "devices"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    friendly_name: Mapped[str] = mapped_column(String(128), nullable=False)
    address: Mapped[str] = mapped_column(String(256), nullable=False)
    color: Mapped[str] = mapped_column(String(16), nullable=False, default="#3b82f6")
    orientation: Mapped[str] = mapped_column(String(16), nullable=False, default="landscape")
    display_name: Mapped[Optional[str]] = mapped_column(String(128), default="Unknown")
    resolution: Mapped[str] = mapped_column(String(32), nullable=False, default="800x480")
    online: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # inky-node metadata & authentication
    node_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    hostname: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    node_version: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    api_token: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    capabilities_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    last_seen_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    # Scheduled OS / inky-node maintenance controlled by InkyDocker
    auto_update_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    auto_update_kind: Mapped[str] = mapped_column(String(32), default="both", nullable=False)
    auto_update_day: Mapped[str] = mapped_column(String(16), default="sun", nullable=False)
    auto_update_time: Mapped[str] = mapped_column(String(8), default="03:00", nullable=False)
    last_update_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_update_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    last_update_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    last_sent_content_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("content_items.id", ondelete="SET NULL"), nullable=True
    )
    last_sent_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    last_sent_content: Mapped[Optional[ContentItem]] = relationship(
        "ContentItem", foreign_keys=[last_sent_content_id]
    )

    pi_link = relationship("PiLink", back_populates="device", uselist=False, cascade="all, delete-orphan")

    @property
    def capabilities(self) -> list[str]:
        if not self.capabilities_json:
            return []
        try:
            parsed = json.loads(self.capabilities_json)
            return [str(x) for x in parsed] if isinstance(parsed, list) else []
        except Exception:
            return []

    @capabilities.setter
    def capabilities(self, value: list[str] | None) -> None:
        if not value:
            self.capabilities_json = None
        else:
            self.capabilities_json = json.dumps([str(x) for x in value])

    def to_dict(self) -> dict:
        from backend.services.managed_pi import last_seen

        last_contact = last_seen(self)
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
            "managed": self.pi_link is not None,
            "frame_pending": bool(self.pi_link and (self.pi_link.history_id or self.pi_link.refreshing_id)),
            "delivery_status": self.pi_link.delivery_status if self.pi_link else None,
            "maintenance": self.pi_link.maintenance if self.pi_link else None,
            "maintenance_status": self.pi_link.command_status if self.pi_link else None,
            "node_id": self.node_id,
            "hostname": self.hostname,
            "node_version": self.node_version,
            "has_token": bool(self.api_token),
            "capabilities": self.capabilities,
            "last_seen_at": last_contact.isoformat() if last_contact else None,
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
