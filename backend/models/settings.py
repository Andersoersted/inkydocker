"""Singleton application settings model."""

from __future__ import annotations

import secrets
from typing import Optional

from sqlalchemy import Boolean, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.extensions import db


def generate_pairing_token() -> str:
    return secrets.token_urlsafe(24)


def generate_session_secret() -> str:
    return secrets.token_hex(32)


class AppSettings(db.Model):
    __tablename__ = "app_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    browserless_url: Mapped[Optional[str]] = mapped_column(
        String(256), nullable=True, default="http://browserless:3000"
    )
    browserless_token: Mapped[Optional[str]] = mapped_column(String(256), nullable=True, default="")

    ai_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    ai_model: Mapped[str] = mapped_column(String(32), default="medium", nullable=False)
    ai_max_tags: Mapped[int] = mapped_column(Integer, default=5, nullable=False)
    ai_min_confidence: Mapped[float] = mapped_column(Float, default=0.15, nullable=False)

    default_location: Mapped[str] = mapped_column(String(128), default="Copenhagen", nullable=False)

    # Hub pairing / node onboarding
    pairing_token: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True, default=generate_pairing_token
    )
    hub_url: Mapped[Optional[str]] = mapped_column(String(256), nullable=True, default="")

    # Immich photo sync
    immich_url: Mapped[Optional[str]] = mapped_column(String(512), nullable=True, default="")
    immich_api_key: Mapped[Optional[str]] = mapped_column(String(512), nullable=True, default="")
    immich_download_quality: Mapped[str] = mapped_column(
        String(20), nullable=False, default="original"
    )
    immich_sync_interval_minutes: Mapped[int] = mapped_column(Integer, nullable=False, default=15)

    # Built-in dashboard account & session signing
    auth_username: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, default="")
    auth_password_hash: Mapped[Optional[str]] = mapped_column(String(256), nullable=True, default="")
    auth_session_secret: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True, default=generate_session_secret
    )
    auth_token_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)

    @classmethod
    def get_singleton(cls) -> AppSettings:
        settings = db.session.scalars(db.select(cls)).first()
        changed = False
        if not settings:
            settings = cls(
                pairing_token=generate_pairing_token(),
                auth_session_secret=generate_session_secret(),
            )
            db.session.add(settings)
            changed = True
        else:
            if not settings.pairing_token:
                settings.pairing_token = generate_pairing_token()
                changed = True
            if not settings.auth_session_secret:
                settings.auth_session_secret = generate_session_secret()
                changed = True
            if not settings.auth_token_version or settings.auth_token_version < 1:
                settings.auth_token_version = 1
                changed = True
        if changed:
            db.session.commit()
        return settings

    def to_dict(self) -> dict:
        return {
            "browserless_url": self.browserless_url or "",
            "browserless_token": self.browserless_token or "",
            "ai_enabled": bool(self.ai_enabled),
            "ai_model": self.ai_model,
            "ai_max_tags": self.ai_max_tags,
            "ai_min_confidence": self.ai_min_confidence,
            "default_location": self.default_location,
            "pairing_token": self.pairing_token or "",
            "hub_url": self.hub_url or "",
            "immich_url": self.immich_url or "",
            "immich_has_api_key": bool(self.immich_api_key),
            "immich_download_quality": self.immich_download_quality or "original",
            "immich_sync_interval_minutes": (
                self.immich_sync_interval_minutes
                if self.immich_sync_interval_minutes is not None
                else 15
            ),
        }
