"""Database models for subscribed Immich albums and synced assets."""

from __future__ import annotations

from datetime import datetime, timezone

from backend.extensions import db


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ImmichAlbum(db.Model):
    """A subscribed Immich album whose photos are synced into the local ContentItem library."""

    __tablename__ = "immich_albums"

    id = db.Column(db.Integer, primary_key=True)
    immich_album_id = db.Column(db.String(128), unique=True, nullable=False, index=True)
    name = db.Column(db.String(256), nullable=False)
    tag_name = db.Column(db.String(128), nullable=False)
    enabled = db.Column(db.Boolean, default=True, nullable=False)
    remove_deleted = db.Column(db.Boolean, default=False, nullable=False)
    asset_count = db.Column(db.Integer, default=0, nullable=False)
    last_synced_at = db.Column(db.DateTime, nullable=True)
    last_sync_status = db.Column(db.String(32), nullable=True)
    last_sync_message = db.Column(db.String(512), nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)

    assets = db.relationship(
        "ImmichAsset",
        backref="album",
        lazy="dynamic",
        cascade="all, delete-orphan",
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "immich_album_id": self.immich_album_id,
            "name": self.name,
            "tag_name": self.tag_name,
            "enabled": bool(self.enabled),
            "remove_deleted": bool(self.remove_deleted),
            "asset_count": self.asset_count or 0,
            "last_synced_at": self.last_synced_at.isoformat() if self.last_synced_at else None,
            "last_sync_status": self.last_sync_status,
            "last_sync_message": self.last_sync_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ImmichAsset(db.Model):
    """Tracks the mapping between an Immich asset in a subscribed album and a local ContentItem."""

    __tablename__ = "immich_assets"
    __table_args__ = (
        db.UniqueConstraint("immich_asset_id", "album_id", name="uq_immich_asset_album"),
    )

    id = db.Column(db.Integer, primary_key=True)
    immich_asset_id = db.Column(db.String(128), nullable=False, index=True)
    album_id = db.Column(
        db.Integer, db.ForeignKey("immich_albums.id", ondelete="CASCADE"), nullable=False
    )
    content_id = db.Column(
        db.Integer, db.ForeignKey("content_items.id", ondelete="CASCADE"), nullable=False
    )
    original_filename = db.Column(db.String(256), nullable=True)
    imported_at = db.Column(db.DateTime, default=utcnow, nullable=False)

    content = db.relationship("ContentItem", foreign_keys=[content_id])

    def __repr__(self) -> str:
        return f"<ImmichAsset {self.immich_asset_id} -> content:{self.content_id}>"
