"""Database models for subscribed Immich albums and synced assets."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.extensions import db
from backend.services.time_helpers import utcnow

if TYPE_CHECKING:
    from backend.models.content import ContentItem


class ImmichAlbum(db.Model):
    """A subscribed Immich album whose photos are synced into the local ContentItem library."""

    __tablename__ = "immich_albums"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    immich_album_id: Mapped[str] = mapped_column(
        String(128), unique=True, nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    tag_name: Mapped[str] = mapped_column(String(128), nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    remove_deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    asset_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_synced_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_sync_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    last_sync_message: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    assets: Mapped[List[ImmichAsset]] = relationship(
        "ImmichAsset",
        back_populates="album",
        cascade="all, delete-orphan",
    )

    def to_dict(self) -> dict:
        synced = self.last_synced_at
        if synced and synced.tzinfo is None:
            synced = synced.replace(tzinfo=timezone.utc)
        return {
            "id": self.id,
            "immich_album_id": self.immich_album_id,
            "name": self.name,
            "tag_name": self.tag_name,
            "enabled": bool(self.enabled),
            "remove_deleted": bool(self.remove_deleted),
            "asset_count": self.asset_count or 0,
            "last_synced_at": synced.isoformat() if synced else None,
            "last_sync_status": self.last_sync_status,
            "last_sync_message": self.last_sync_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ImmichAsset(db.Model):
    """Tracks the mapping between an Immich asset in a subscribed album and a local ContentItem."""

    __tablename__ = "immich_assets"
    __table_args__ = (
        UniqueConstraint("immich_asset_id", "album_id", name="uq_immich_asset_album"),
        Index("ix_immich_assets_album_content", "album_id", "content_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    immich_asset_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    album_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("immich_albums.id", ondelete="CASCADE"), nullable=False
    )
    content_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("content_items.id", ondelete="CASCADE"), nullable=False
    )
    original_filename: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    imported_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    album: Mapped[ImmichAlbum] = relationship("ImmichAlbum", back_populates="assets")
    content: Mapped[ContentItem] = relationship("ContentItem", foreign_keys=[content_id])

    def __repr__(self) -> str:
        return f"<ImmichAsset {self.immich_asset_id} -> content:{self.content_id}>"
