"""Environment-driven application configuration."""

from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "change-me-in-production")

    DATA_FOLDER = os.environ.get("DATA_FOLDER", os.path.join(ROOT_DIR, "data"))
    MEDIA_FOLDER = os.environ.get("MEDIA_FOLDER", os.path.join(ROOT_DIR, "images"))
    THUMBNAIL_FOLDER = os.environ.get(
        "THUMBNAIL_FOLDER", os.path.join(MEDIA_FOLDER, "thumbnails")
    )
    FRONTEND_DIST_DIR = os.environ.get(
        "FRONTEND_DIST_DIR", os.path.join(ROOT_DIR, "frontend", "dist")
    )

    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL",
        "sqlite:///" + os.path.join(DATA_FOLDER, "inkydocker.sqlite"),
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    TZ = os.environ.get("TZ", "Europe/Copenhagen")
    USE_GPU = os.environ.get("USE_GPU", "false").lower() == "true"
    AI_INITIAL_MODEL = os.environ.get("AI_INITIAL_MODEL", "").strip().lower()
    AUTO_TAG_ON_UPLOAD = os.environ.get("AUTO_TAG_ON_UPLOAD", "true").lower() == "true"
    START_SCHEDULER = os.environ.get("START_SCHEDULER", "true").lower() == "true"
    START_TAGGER_WORKER = os.environ.get("START_TAGGER_WORKER", "true").lower() == "true"
    LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

    IMMICH_URL = os.environ.get("IMMICH_URL", "")
    IMMICH_API_KEY = os.environ.get("IMMICH_API_KEY", "")
