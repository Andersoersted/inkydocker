"""Singleton application settings model."""

from __future__ import annotations

from backend.extensions import db


class AppSettings(db.Model):
    __tablename__ = "app_settings"

    id = db.Column(db.Integer, primary_key=True)
    browserless_url = db.Column(db.String(256), nullable=True, default="http://browserless:3000")
    browserless_token = db.Column(db.String(256), nullable=True, default="")

    ai_enabled = db.Column(db.Boolean, default=True, nullable=False)
    ai_model = db.Column(db.String(32), default="small", nullable=False)  # small | medium | large
    ai_max_tags = db.Column(db.Integer, default=5, nullable=False)
    ai_min_confidence = db.Column(db.Float, default=0.15, nullable=False)

    default_location = db.Column(db.String(128), default="Copenhagen", nullable=False)

    @classmethod
    def get_singleton(cls) -> "AppSettings":
        settings = cls.query.first()
        if not settings:
            settings = cls()
            db.session.add(settings)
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
        }
