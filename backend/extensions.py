"""Shared Flask extensions and SQLite connection tuning."""

from __future__ import annotations

from sqlite3 import Connection as SQLite3Connection

from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy 2.0 typed models."""


db = SQLAlchemy(model_class=Base)


@event.listens_for(Engine, "connect")
def _configure_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
    """Enable WAL journaling, foreign key enforcement, and busy timeout on SQLite."""
    if not isinstance(dbapi_connection, SQLite3Connection):
        return
    # SQLite's built-in lower() only folds ASCII characters.
    dbapi_connection.create_function("inky_casefold", 1, str.casefold, deterministic=True)
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.execute("PRAGMA temp_store=MEMORY")
    cursor.execute("PRAGMA cache_size=-16000")
    cursor.execute("PRAGMA mmap_size=67108864")
    cursor.close()
