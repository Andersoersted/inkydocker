"""Additive upgrades for existing hub databases, before the first ORM query."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import mkstemp

from flask import current_app
from sqlalchemy import inspect

from backend.extensions import db
from backend.models import AppSettings
from backend.services.tagging_models import MODELS


def _backup_sqlite() -> None:
    engine = db.engine
    if engine.dialect.name != "sqlite" or engine.url.database in (None, "", ":memory:"):
        return
    folder = Path(current_app.config["DATA_FOLDER"]) / "backups"
    folder.mkdir(mode=0o700, exist_ok=True)
    fd, filename = mkstemp(prefix="before-upgrade-", suffix=".sqlite", dir=folder)
    os.close(fd)
    with engine.connect() as conn, closing(sqlite3.connect(filename)) as backup:
        conn.connection.driver_connection.backup(backup)
        if backup.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise RuntimeError("SQLite backup failed validation")
    current_app.logger.info("Verified SQLite backup at %s", filename)


def initialize_database() -> None:
    initial = current_app.config.get("AI_INITIAL_MODEL")
    if initial and initial not in MODELS:
        raise ValueError("AI_INITIAL_MODEL must be small, medium or large")
    inspector = inspect(db.engine)
    migrations = {
        "crop_configs": {
            "photo_profile": "VARCHAR(16) NOT NULL DEFAULT 'enhanced'",
        },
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
        "content_items": {
            "ai_tags": "TEXT",
            "immich_asset_id": "VARCHAR(128)",
            "immich_quality": "VARCHAR(20)",
            "immich_checksum": "VARCHAR(128)",
        },
        "send_history": {
            "immich_album_id": "VARCHAR(128)", "delivery_id": "VARCHAR(32)", "completed_at": "DATETIME",
            "jpeg": "BLOB", "byte_count": "INTEGER", "digest": "VARCHAR(64)", "profile": "VARCHAR(64)",
            "force": "BOOLEAN NOT NULL DEFAULT 1", "geometry": "VARCHAR(64)",
        },
        "pi_links": {
            "command_id": "VARCHAR(32)", "command_manifest": "VARCHAR(64)", "command_status": "VARCHAR(16)",
            "session_id": "VARCHAR(32)", "refreshing_id": "INTEGER REFERENCES send_history(id) ON DELETE SET NULL",
            "delivery_status": "VARCHAR(16)", "confirmed_sha256": "VARCHAR(64)", "confirmed_profile": "VARCHAR(64)",
        },
        "schedule_rules": {
            "plan_id": "INTEGER REFERENCES schedule_plans(id) ON DELETE CASCADE",
            "playlist_order": "VARCHAR(12)",
            "shuffle_seen": "JSON",
            "monthly_day": "INTEGER",
            "immich_album_id": "VARCHAR(128)",
            "time_block": "JSON",
            "playlist_content_ids": "JSON",
        },
        "app_settings": {
            "pairing_token": "VARCHAR(128)",
            "hub_url": "VARCHAR(256)",
            "immich_url": "VARCHAR(512) DEFAULT ''",
            "immich_api_key": "VARCHAR(512) DEFAULT ''",
            "immich_download_quality": "VARCHAR(20) DEFAULT 'original'",
            "immich_sync_interval_minutes": "INTEGER DEFAULT 60",
            "auth_username": "VARCHAR(64) DEFAULT ''",
            "auth_password_hash": "VARCHAR(256) DEFAULT ''",
            "auth_session_secret": "VARCHAR(128) DEFAULT ''",
            "auth_token_version": "INTEGER DEFAULT 1",
        },
    }
    missing = {}
    for table, columns in migrations.items():
        if inspector.has_table(table):
            present = {col["name"] for col in inspector.get_columns(table)}
            for name, definition in columns.items():
                if name not in present:
                    missing[table, name] = definition

    if missing:
        _backup_sqlite()
    db.create_all()
    if missing:
        with db.engine.begin() as conn:
            if conn.dialect.name == "sqlite":
                conn.exec_driver_sql("BEGIN IMMEDIATE")
            for (table, name), definition in missing.items():
                conn.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
        current_app.logger.info("Added %d missing database columns", len(missing))

    # No live session survives a backend restart. The gateway reconnects and
    # reconciles durable receipts before reoffering any pending job.
    from backend.models import Device, PiLink
    if db.session.scalar(db.select(PiLink.id).where(PiLink.session_id.is_not(None)).limit(1)):
        db.session.execute(db.update(Device).where(
            Device.id.in_(db.select(PiLink.device_id).where(PiLink.session_id.is_not(None)))
        ).values(online=False))
        db.session.execute(db.update(PiLink).where(PiLink.session_id.is_not(None)).values(session_id=None))
        db.session.commit()

    # Only seed a new installation or a hub crossing the OpenCLIP upgrade.
    # Later choices, including turning tagging off, survive a redeploy.
    if initial and (
        ("content_items", "ai_tags") in missing
        or db.session.scalar(db.select(AppSettings.id).limit(1)) is None
    ):
        settings = AppSettings.get_singleton()
        settings.ai_model = initial
        settings.ai_enabled = True
        db.session.commit()
