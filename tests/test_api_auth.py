"""Tests for built-in first-run setup, session login, logout, and account updates."""

from __future__ import annotations

import pytest

from backend.app import create_app
from backend.extensions import db
from backend.services.auth import SESSION_COOKIE_NAME


@pytest.fixture()
def auth_app(tmp_path):
    data_dir = tmp_path / "data"
    media_dir = tmp_path / "media"
    thumb_dir = media_dir / "thumbnails"
    test_app = create_app(
        config_overrides={
            "TESTING": True,
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path / 'auth.sqlite'}",
            "DATA_FOLDER": str(data_dir),
            "MEDIA_FOLDER": str(media_dir),
            "THUMBNAIL_FOLDER": str(thumb_dir),
            "AUTO_TAG_ON_UPLOAD": False,
            "START_SCHEDULER": False,
            "START_TAGGER_WORKER": False,
            "AUTH_REQUIRED": True,
        }
    )
    yield test_app
    with test_app.app_context():
        db.session.remove()
        db.drop_all()


@pytest.fixture()
def auth_client(auth_app):
    return auth_app.test_client()


def test_first_run_setup_login_guard_and_account_rotation(auth_app, auth_client):
    # Fresh install requires first-run account setup and blocks protected APIs.
    status = auth_client.get("/api/v1/auth/status")
    assert status.status_code == 200
    assert status.get_json() == {
        "auth_mode": "session",
        "setup_required": True,
        "authenticated": False,
        "username": None,
    }
    assert auth_client.get("/api/v1/devices").status_code == 401
    assert auth_client.get("/health").status_code == 200

    # Short password or colon in username is rejected.
    bad_pw = auth_client.post("/api/v1/auth/setup", json={"username": "admin", "password": "short"})
    assert bad_pw.status_code == 400
    bad_user = auth_client.post(
        "/api/v1/auth/setup", json={"username": "ad:min", "password": "supersecret123"}
    )
    assert bad_user.status_code == 400

    # First-run setup creates the account and signs the browser in.
    created = auth_client.post(
        "/api/v1/auth/setup", json={"username": "anders", "password": "supersecret123"}
    )
    assert created.status_code == 201
    assert created.get_json()["authenticated"] is True
    assert created.get_json()["username"] == "anders"

    # Second setup attempt is rejected with 409 Conflict.
    second = auth_client.post(
        "/api/v1/auth/setup", json={"username": "attacker", "password": "otherpassword123"}
    )
    assert second.status_code == 409

    # Authenticated session can access protected APIs.
    assert auth_client.get("/api/v1/devices").status_code == 200

    # Second browser without cookie is blocked.
    other = auth_app.test_client()
    assert other.get("/api/v1/devices").status_code == 401
    assert other.post(
        "/api/v1/auth/login", json={"username": "anders", "password": "wrongpassword"}
    ).status_code == 401

    # Valid login in second browser succeeds.
    logged_in = other.post(
        "/api/v1/auth/login", json={"username": "anders", "password": "supersecret123"}
    )
    assert logged_in.status_code == 200
    assert other.get("/api/v1/devices").status_code == 200

    # Password update in browser 1 rotates token_version, keeping browser 1 signed in
    # and invalidating browser 2's cookie.
    updated = auth_client.post(
        "/api/v1/auth/account",
        json={
            "current_password": "supersecret123",
            "username": "owner",
            "new_password": "newpassword456",
        },
    )
    assert updated.status_code == 200
    assert updated.get_json()["username"] == "owner"
    assert auth_client.get("/api/v1/devices").status_code == 200
    assert other.get("/api/v1/devices").status_code == 401

    # Sign out clears session cookie.
    out = auth_client.post("/api/v1/auth/logout", json={})
    assert out.status_code == 200
    assert auth_client.get("/api/v1/devices").status_code == 401

    # Internal config endpoint requires X-Inky-Internal.
    assert auth_client.get("/api/v1/auth/internal/config").status_code == 404
    internal = auth_client.get(
        "/api/v1/auth/internal/config", headers={"X-Inky-Internal": "testing"}
    )
    assert internal.status_code == 200
    body = internal.get_json()
    assert body["configured"] is True
    assert body["token_version"] == 2
    assert len(body["session_secret"]) == 64

    # Ensure settings API never leaks password hash or session secret.
    assert auth_client.post(
        "/api/v1/auth/login", json={"username": "owner", "password": "newpassword456"}
    ).status_code == 200
    settings_json = auth_client.get("/api/v1/settings").get_json()["settings"]
    assert "auth_password_hash" not in settings_json
    assert "auth_session_secret" not in settings_json
    assert SESSION_COOKIE_NAME not in settings_json
