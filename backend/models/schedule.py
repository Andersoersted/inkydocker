"""Scheduling rules and photo-rotation playlists."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Optional

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.extensions import db
from backend.services.time_blocks import TimeBlock
from backend.services.time_helpers import utcnow

if TYPE_CHECKING:
    from backend.models.content import ContentItem
    from backend.models.device import Device


class SchedulePlan(db.Model):
    """A complete day. Empty weekdays means a single date, even for an empty day."""

    __tablename__ = "schedule_plans"
    # A browser can hold an old plan ID after an exception has been restored.
    __table_args__ = {"sqlite_autoincrement": True}

    id: Mapped[int] = mapped_column(primary_key=True)
    device_id: Mapped[int] = mapped_column(ForeignKey("devices.id", ondelete="CASCADE"), index=True)
    first_date: Mapped[str] = mapped_column(String(10))
    weekdays: Mapped[list[int]] = mapped_column(JSON)
    rules: Mapped[list[ScheduleRule]] = relationship(
        back_populates="plan", cascade="all, delete-orphan", order_by="ScheduleRule.id",
    )


class ScheduleRule(db.Model):
    """
    Represents a scheduled display update:
    - once: send content_id once at next_run_at
    - daily / weekly / monthly: recurring send at next_run_at
    - interval: send every interval_minutes (ideal for weather/webpages)
    - playlist: rotate matching photos every interval_minutes (or daily/weekly)
    """

    __tablename__ = "schedule_rules"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    device_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("devices.id", ondelete="CASCADE"), nullable=False
    )
    content_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("content_items.id", ondelete="CASCADE"), nullable=True
    )

    rule_type: Mapped[str] = mapped_column(String(24), nullable=False, default="once")
    next_run_at: Mapped[str] = mapped_column(String(64), nullable=False)
    playlist_content_ids: Mapped[list[int] | None] = mapped_column(JSON(none_as_null=True))
    plan_id: Mapped[int | None] = mapped_column(ForeignKey("schedule_plans.id", ondelete="CASCADE"))
    plan: Mapped[SchedulePlan | None] = relationship(back_populates="rules")
    playlist_order: Mapped[str | None] = mapped_column(String(12))
    shuffle_seen: Mapped[list[int] | None] = mapped_column(JSON(none_as_null=True))
    time_block: Mapped[TimeBlock | None] = mapped_column(JSON(none_as_null=True))
    monthly_day: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    interval_minutes: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Playlist filters (used when rule_type == 'playlist')
    # Remote ID survives a rename, unsubscribe, and subsequent re-subscription.
    immich_album_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    playlist_tag: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    playlist_favorites_only: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    last_playlist_content_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    refresh_before_send: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_run_at: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    last_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    last_message: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    device: Mapped[Device] = relationship("Device", foreign_keys=[device_id])
    content: Mapped[Optional[ContentItem]] = relationship("ContentItem", foreign_keys=[content_id])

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
            "playlist_order": self.playlist_order,
            "playlist_content_ids": self.playlist_content_ids,
            "time_block": self.time_block,
            "immich_album_id": self.immich_album_id,
            "playlist_tag": self.playlist_tag,
            "playlist_favorites_only": bool(self.playlist_favorites_only),
            "refresh_before_send": bool(self.refresh_before_send),
            "enabled": bool(self.enabled),
            "last_run_at": self.last_run_at,
            "last_status": self.last_status,
            "last_message": self.last_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
