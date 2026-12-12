"""Flask application factory serving the REST API and React SPA."""

from __future__ import annotations

import logging
import os
import warnings
from typing import Any, Dict, Optional

from flask import Flask, jsonify, send_from_directory
from sqlalchemy import inspect, text

from backend.api import content_bp, devices_bp, immich_bp, schedules_bp, settings_bp
from backend.config import Config
from backend.extensions import db, migrate
from backend.services.ai_tagger import BackgroundTaggingQueue
from backend.services.scheduler_service import scheduler_manager

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass


def _ensure_schema_columns() -> None:
    """Safely add newly introduced columns to existing SQLite tables."""
    inspector = inspect(db.engine)
    migrations = {
        "devices": {
            "node_id": "VARCHAR(128)",
            "hostname": "VARCHAR(128)",
            "node_version": "VARCHAR(64)",
            "api_token": "VARCHAR(256)",
            "capabilities_json": "TEXT",
            "last_seen_at": "DATETIME",
            "auto_update_enabled": "BOOLEAN DEFAULT 0",
            "auto_update_kind": "VARCHAR(32) DEFAULT 'both'",
            "auto_update_day": "VARCHAR(16) DEFAULT 'sun'",
            "auto_update_time": "VARCHAR(8) DEFAULT '03:00'",
            "last_update_at": "DATETIME",
            "last_update_status": "VARCHAR(32)",
            "last_update_message": "TEXT",
        },
        "content_items": {"ai_tags": "TEXT"},
        "app_settings": {
            "pairing_token": "VARCHAR(128)",
            "hub_url": "VARCHAR(256)",
            "immich_url": "VARCHAR(512) DEFAULT ''",
            "immich_api_key": "VARCHAR(512) DEFAULT ''",
            "immich_download_quality": "VARCHAR(20) DEFAULT 'preview'",
            "immich_sync_interval_minutes": "INTEGER DEFAULT 60",
        },
    }
    for table_name, columns in migrations.items():
        if not inspector.has_table(table_name):
            continue
        existing = {col["name"] for col in inspector.get_columns(table_name)}
        for col_name, col_type in columns.items():
            if col_name not in existing:
                db.session.execute(
                    text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_type}")
                )
    db.session.commit()


def create_app(
    config_class: type = Config,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config.from_object(config_class)
    if config_overrides:
        app.config.update(config_overrides)

    log_level = app.config.get("LOG_LEVEL", "INFO")
    app.logger.setLevel(getattr(logging, log_level, logging.INFO))
    logging.getLogger("werkzeug").setLevel(logging.WARNING)

    for key in ("DATA_FOLDER", "MEDIA_FOLDER", "THUMBNAIL_FOLDER"):
        folder = app.config.get(key)
        if folder:
            os.makedirs(folder, exist_ok=True)

    db.init_app(app)
    migrate.init_app(app, db)

    app.register_blueprint(devices_bp)
    app.register_blueprint(content_bp)
    app.register_blueprint(schedules_bp)
    app.register_blueprint(settings_bp)
    app.register_blueprint(immich_bp)

    with app.app_context():
        db.create_all()
        _ensure_schema_columns()
        app.extensions["tagging_queue"] = BackgroundTaggingQueue(app)

    scheduler_manager.init_app(app)

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok"}), 200

    # Serve built React SPA from frontend/dist
    @app.route("/", defaults={"path": ""})
    @app.route("/<path:path>")
    def serve_frontend(path: str):
        if path.startswith(("api/", "media/", "thumbnails/")):
            return jsonify({"error": "Not found"}), 404

        dist_dir = app.config.get("FRONTEND_DIST_DIR", "")
        if dist_dir and os.path.isdir(dist_dir):
            candidate = os.path.join(dist_dir, path)
            if path and os.path.isfile(candidate):
                return send_from_directory(dist_dir, path)
            index_file = os.path.join(dist_dir, "index.html")
            if os.path.isfile(index_file):
                return send_from_directory(dist_dir, "index.html")

        return (
            jsonify(
                {
                    "name": "InkyDocker API",
                    "status": "ok",
                    "message": "Frontend bundle not built yet. Run 'npm run build' in frontend/ or build via Docker.",
                }
            ),
            200,
        )

    return app
