"""A short-lived pairing attempt becomes a per-display credential after first boot."""

from datetime import datetime
import secrets

from sqlalchemy import DateTime, ForeignKey, JSON, LargeBinary, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.extensions import db
from backend.services.time_helpers import utcnow


class PiLink(db.Model):
    __tablename__ = "pi_links"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=lambda: secrets.token_hex(16))
    key_hash: Mapped[str] = mapped_column(String(64), unique=True)
    name: Mapped[str] = mapped_column(String(128))
    phase: Mapped[str] = mapped_column(String(24), default="waiting")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    device_id: Mapped[int | None] = mapped_column(ForeignKey("devices.id", ondelete="CASCADE"), unique=True)
    device = relationship("Device", back_populates="pi_link")
    details: Mapped[dict | None] = mapped_column(JSON)
    maintenance: Mapped[str | None] = mapped_column(String(16))
    command_id: Mapped[str | None] = mapped_column(String(32))
    command_manifest: Mapped[str | None] = mapped_column(String(64))
    command_status: Mapped[str | None] = mapped_column(String(16))
    session_id: Mapped[str | None] = mapped_column(String(32))
    # A queue entry doubles as a persistent notification. One pending entry
    # may be replaced while one already dispatched entry finishes.
    refreshing_id: Mapped[int | None] = mapped_column(ForeignKey("send_history.id", ondelete="SET NULL"))
    delivery_status: Mapped[str | None] = mapped_column(String(16))
    confirmed_sha256: Mapped[str | None] = mapped_column(String(64))
    confirmed_profile: Mapped[str | None] = mapped_column(String(64))
    preview: Mapped[bytes | None] = mapped_column(LargeBinary, deferred=True)
    history_id: Mapped[int | None] = mapped_column(ForeignKey("send_history.id", ondelete="SET NULL"))
