"""
Database models.

Table and column names match earlier InkyDocker versions, so an existing
data/mydb.sqlite keeps working. `ensure_schema()` creates missing tables and
adds missing columns on startup, which replaces the old Alembic migrations.
"""
import logging
from datetime import datetime

from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import event, inspect, text
from sqlalchemy.engine import Engine

db = SQLAlchemy()
log = logging.getLogger(__name__)


@event.listens_for(Engine, "connect")
def _sqlite_pragmas(dbapi_connection, _record):
    """WAL mode lets the web app, worker and scheduler read while one writes."""
    if dbapi_connection.__class__.__module__.startswith("sqlite3"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA busy_timeout=30000")
        cursor.close()


class Device(db.Model):
    __tablename__ = "devices"
    id = db.Column(db.Integer, primary_key=True)
    color = db.Column(db.String(16), nullable=False, default="#3b82f6")
    friendly_name = db.Column(db.String(128), nullable=False)
    orientation = db.Column(db.String(32), nullable=False, default="landscape")
    address = db.Column(db.String(256), nullable=False)
    display_name = db.Column(db.String(128))
    resolution = db.Column(db.String(32))
    online = db.Column(db.Boolean, default=False)
    last_sent = db.Column(db.String(256))

    @property
    def url(self):
        address = (self.address or "").strip().rstrip("/")
        if not address.startswith(("http://", "https://")):
            address = "http://" + address
        return address

    @property
    def size(self):
        """Native panel size as (width, height), or None if unknown."""
        try:
            w, h = (int(p) for p in (self.resolution or "").lower().split("x"))
            if w > 0 and h > 0:
                return w, h
        except ValueError:
            pass
        return None

    @property
    def is_portrait(self):
        return (self.orientation or "").lower() == "portrait"

    @property
    def view_size(self):
        """Size of the picture as the viewer sees it (portrait swaps the axes)."""
        size = self.size
        if not size:
            return None
        return (size[1], size[0]) if self.is_portrait else size


class ImageDB(db.Model):
    __tablename__ = "images"
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(256), unique=True, nullable=False)
    tags = db.Column(db.String(512))  # comma separated; NULL means "not tagged yet"
    description = db.Column(db.Text)
    favorite = db.Column(db.Boolean, default=False)

    @property
    def tag_list(self):
        return [t.strip() for t in (self.tags or "").split(",") if t.strip()]


class CropInfo(db.Model):
    __tablename__ = "crop_info"
    filename = db.Column(db.String(256), primary_key=True)
    x = db.Column(db.Float, default=0)
    y = db.Column(db.Float, default=0)
    width = db.Column(db.Float)
    height = db.Column(db.Float)
    resolution = db.Column(db.String(32))
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class Screenshot(db.Model):
    __tablename__ = "screenshots"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(256), nullable=False)
    url = db.Column(db.String(1024), nullable=False)
    filename = db.Column(db.String(256), unique=True, nullable=False)
    last_updated = db.Column(db.DateTime, default=datetime.utcnow)


class ScreenshotCropInfo(db.Model):
    __tablename__ = "screenshot_crop_info"
    filename = db.Column(db.String(256), primary_key=True)
    x = db.Column(db.Float, default=0)
    y = db.Column(db.Float, default=0)
    width = db.Column(db.Float)
    height = db.Column(db.Float)
    resolution = db.Column(db.String(32))


class BrowserlessConfig(db.Model):
    __tablename__ = "browserless_config"
    id = db.Column(db.Integer, primary_key=True)
    address = db.Column(db.String(256), nullable=False)
    port = db.Column(db.Integer, nullable=False)
    token = db.Column(db.String(256))
    active = db.Column(db.Boolean, default=True)


class SendLog(db.Model):
    __tablename__ = "send_log"
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(256), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)


class ScheduleEvent(db.Model):
    __tablename__ = "schedule_events"
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(256), nullable=False)
    device = db.Column(db.String(256), nullable=False)  # device address
    datetime_str = db.Column(db.String(32))  # next run, ISO 8601 with offset
    sent = db.Column(db.Boolean, default=False)
    recurrence = db.Column(db.String(20), default="none")
    refresh_screenshot = db.Column(db.Boolean, default=False)
    last_error = db.Column(db.Text)


class UserConfig(db.Model):
    """Image tagging settings (column names kept from earlier versions)."""
    __tablename__ = "user_config"
    id = db.Column(db.Integer, primary_key=True)
    zero_shot_enabled = db.Column(db.Boolean, default=True)
    zero_shot_model = db.Column(db.String(64), default="small")
    min_tags = db.Column(db.Integer, default=5)  # maximum tags per image
    zero_shot_min_confidence = db.Column(db.Float, default=0.1)

    @classmethod
    def get(cls):
        config = cls.query.first()
        if config is None:
            config = cls(zero_shot_enabled=True, zero_shot_model="small",
                         min_tags=5, zero_shot_min_confidence=0.1)
            db.session.add(config)
            db.session.commit()
        return config


def ensure_schema():
    """Create missing tables and add missing columns (SQLite-friendly, idempotent)."""
    db.create_all()
    engine = db.engine
    inspector = inspect(engine)
    for table in db.metadata.sorted_tables:
        existing = {c["name"] for c in inspector.get_columns(table.name)}
        for column in table.columns:
            if column.name in existing:
                continue
            ddl = f'ALTER TABLE {table.name} ADD COLUMN "{column.name}" {column.type.compile(engine.dialect)}'
            default = getattr(column.default, "arg", None)
            if isinstance(default, bool):
                ddl += f" DEFAULT {int(default)}"
            elif isinstance(default, (int, float)):
                ddl += f" DEFAULT {default}"
            elif isinstance(default, str):
                ddl += " DEFAULT '{}'".format(default.replace("'", "''"))
            try:
                with engine.begin() as conn:
                    conn.execute(text(ddl))
                log.warning("Added missing column %s.%s", table.name, column.name)
            except Exception as exc:  # another process may have added it first
                if "duplicate column" not in str(exc).lower():
                    raise

    # Data fix-ups for databases created by older versions.
    with engine.begin() as conn:
        conn.execute(text(
            "UPDATE user_config SET zero_shot_model='small' "
            "WHERE zero_shot_model IS NULL OR zero_shot_model NOT IN ('small','medium','large')"
        ))
        conn.execute(text("UPDATE user_config SET zero_shot_enabled=1 WHERE zero_shot_enabled IS NULL"))
        conn.execute(text("UPDATE user_config SET min_tags=5 WHERE min_tags IS NULL OR min_tags < 1"))
        conn.execute(text("UPDATE user_config SET zero_shot_min_confidence=0.1 WHERE zero_shot_min_confidence IS NULL"))
        conn.execute(text("UPDATE schedule_events SET recurrence='none' WHERE recurrence IS NULL"))
        conn.execute(text("UPDATE schedule_events SET sent=0 WHERE sent IS NULL"))
