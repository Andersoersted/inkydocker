"""
InkyDocker configuration.

Every setting can be overridden with an environment variable, so the same
code runs unchanged in Docker and on a developer machine.
"""
import os
import secrets

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(BASE_DIR, "data"))
IMAGE_DIR = os.environ.get("IMAGE_DIR", os.path.join(BASE_DIR, "images"))


def _load_secret_key():
    """Use SECRET_KEY from the environment, or a random key persisted in the data folder.

    Persisting the key means sessions and CSRF tokens survive restarts, and all
    processes (web, worker, scheduler) agree on the same key.
    """
    env_key = os.environ.get("SECRET_KEY")
    if env_key:
        return env_key

    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, "secret_key")
    try:
        # O_EXCL makes creation atomic if several processes start at once.
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_hex(32))
    except FileExistsError:
        pass
    with open(path) as f:
        return f.read().strip()


class Config:
    SECRET_KEY = _load_secret_key()

    # Optional password protection. Leave empty to disable the login page.
    APP_PASSWORD = os.environ.get("APP_PASSWORD", "")

    # Storage locations
    DATA_FOLDER = DATA_DIR
    IMAGE_FOLDER = IMAGE_DIR
    SCREENSHOTS_FOLDER = os.path.join(DATA_DIR, "screenshots")
    CACHE_FOLDER = os.path.join(DATA_DIR, "cache")
    TEMP_FOLDER = os.path.join(DATA_DIR, "temp")

    SQLALCHEMY_DATABASE_URI = os.environ.get("DATABASE_URL") or (
        "sqlite:///" + os.path.join(DATA_DIR, "mydb.sqlite")
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    # Three processes share the SQLite file; wait for locks instead of failing.
    SQLALCHEMY_ENGINE_OPTIONS = {"connect_args": {"timeout": 30}}

    REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

    # Time zone used for the schedule (the TZ variable is already set in Docker).
    TIMEZONE = os.environ.get("TZ", "Europe/Copenhagen")

    # Per-request upload limit (the gallery uploads one file per request).
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_UPLOAD_MB", "100")) * 1024 * 1024

    # Security
    WTF_CSRF_TIME_LIMIT = None  # tokens are tied to the session, no expiry
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("SESSION_COOKIE_SECURE", "false").lower() == "true"
