"""Singleton application settings model."""

from __future__ import annotations

import secrets
from backend.extensions import db


def generate_pairing_token() -> str:
    return secrets.token_urlsafe(24)


class AppSettings(db.Model):
    __tablename__ = "app_settings"

    id = db.Column(db.Integer, primary_key=True)
    browserless_url = db.Column(db.String(256), nullable=True, default="http://browserless:3000")
    browserless_token = db.Column(db.String(256), nullable=True, default="")

    ai_enabled = db.Column(db.Boolean, default=True, nullable=False)
    ai_model = db.Column(db.String(32), default="medium", nullable=False)  # small | medium | large
    ai_max_tags = db.Column(db.Integer, default=5, nullable=False)
    ai_min_confidence = db.Column(db.Float, default=0.15, nullable=False)

    default_location = db.Column(db.String(128), default="Copenhagen", nullable=False)

    # Hub pairing / node onboarding
    pairing_token = db.Column(db.String(128), nullable=True, default=generate_pairing_token)
    hub_url = db.Column(db.String(256), nullable=True, default="")

    # Immich photo sync
    immich_url = db.Column(db.String(512), nullable=True, default="")
    immich_api_key = db.Column(db.String(512), nullable=True, default="")
    immich_download_quality = db.Column(db.String(20), nullable=False, default="preview")
    immich_sync_interval_minutes = db.Column(db.Integer, nullable=False, default=60)

    @classmethod
    def get_singleton(cls) -> "AppSettings":
        settings = cls.query.first()
        if not settings:
            settings = cls(pairing_token=generate_pairing_token())
            db.session.add(settings)
            db.session.commit()
        elif not settings.pairing_token:
            settings.pairing_token = generate_pairing_token()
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
            "immich_download_quality": self.immich_download_quality or "preview",
            "immich_sync_interval_minutes": (
                self.immich_sync_interval_minutes
                if self.immich_sync_interval_minutes is not None
                else 60
            ),
        }
