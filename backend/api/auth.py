"""REST API endpoints for first-run account setup, login, logout, and account management."""

from __future__ import annotations

import hmac
import os
import secrets

from flask import Blueprint, current_app, jsonify, make_response, request

from backend.extensions import db
from backend.models import AppSettings
from backend.models.settings import generate_session_secret
from backend.services.auth import (
    account_configured,
    auth_mode,
    clear_session_cookie,
    env_basic_auth_user,
    hash_password,
    is_request_authenticated,
    set_session_cookie,
    validate_password,
    validate_username,
    verify_password,
)
from backend.services.events import publish

auth_bp = Blueprint("api_auth", __name__, url_prefix="/api/v1/auth")


def _no_store(payload: dict, status: int = 200):
    response = make_response(jsonify(payload), status)
    response.headers["Cache-Control"] = "no-store"
    return response


@auth_bp.get("/status")
def status():
    mode = auth_mode()
    if mode == "disabled":
        return _no_store({
            "auth_mode": "disabled",
            "setup_required": False,
            "authenticated": True,
            "username": None,
        })
    if mode == "basic":
        return _no_store({
            "auth_mode": "basic",
            "setup_required": False,
            "authenticated": True,
            "username": env_basic_auth_user(),
        })

    settings = AppSettings.get_singleton()
    configured = account_configured(settings)
    authenticated = configured and is_request_authenticated(settings)
    return _no_store({
        "auth_mode": "session",
        "setup_required": not configured,
        "authenticated": authenticated,
        "username": settings.auth_username if authenticated else None,
    })


@auth_bp.post("/setup")
def setup():
    if auth_mode() != "session":
        return _no_store({"error": "In-app login is managed externally."}, 409)

    data = request.get_json(silent=True) or {}
    try:
        username = validate_username(data.get("username"))
        password = validate_password(data.get("password"))
    except ValueError as exc:
        return _no_store({"error": str(exc)}, 400)

    settings = AppSettings.get_singleton()
    if account_configured(settings):
        return _no_store({"error": "An administrator account is already configured."}, 409)

    password_hash = hash_password(password)
    session_secret = settings.auth_session_secret or generate_session_secret()

    result = db.session.execute(
        db.update(AppSettings)
        .where(
            AppSettings.id == settings.id,
            db.or_(AppSettings.auth_username.is_(None), AppSettings.auth_username == ""),
            db.or_(AppSettings.auth_password_hash.is_(None), AppSettings.auth_password_hash == ""),
        )
        .values(
            auth_username=username,
            auth_password_hash=password_hash,
            auth_session_secret=session_secret,
            auth_token_version=1,
        )
    )
    db.session.commit()
    if result.rowcount != 1:
        return _no_store({"error": "An administrator account is already configured."}, 409)

    db.session.expire_all()
    settings = AppSettings.get_singleton()
    publish("auth")

    response = _no_store({
        "auth_mode": "session",
        "setup_required": False,
        "authenticated": True,
        "username": settings.auth_username,
    }, 201)
    set_session_cookie(response, settings)
    return response


@auth_bp.post("/login")
def login():
    if auth_mode() != "session":
        return _no_store({"error": "In-app login is not active."}, 409)

    settings = AppSettings.get_singleton()
    if not account_configured(settings):
        return _no_store({"error": "Create an administrator account first."}, 409)

    data = request.get_json(silent=True) or {}
    provided_user = str(data.get("username") or "").strip()
    provided_pass = str(data.get("password") or "")

    user_ok = hmac.compare_digest(
        provided_user.encode("utf-8"),
        (settings.auth_username or "").encode("utf-8"),
    )
    pass_ok = verify_password(settings.auth_password_hash or "", provided_pass)
    if not (user_ok and pass_ok):
        return _no_store({"error": "Invalid username or password."}, 401)

    response = _no_store({
        "auth_mode": "session",
        "setup_required": False,
        "authenticated": True,
        "username": settings.auth_username,
    })
    set_session_cookie(response, settings)
    return response


@auth_bp.post("/logout")
def logout():
    data = request.get_json(silent=True) or {}
    everywhere = bool(data.get("everywhere"))
    if everywhere and auth_mode() == "session" and is_request_authenticated():
        settings = AppSettings.get_singleton()
        settings.auth_token_version = (settings.auth_token_version or 1) + 1
        db.session.commit()
        publish("auth")
    response = _no_store({"authenticated": False})
    clear_session_cookie(response)
    return response


@auth_bp.post("/account")
def update_account():
    if auth_mode() != "session":
        return _no_store({"error": "Account changes are only available with in-app login."}, 409)

    settings = AppSettings.get_singleton()
    if not is_request_authenticated(settings):
        return _no_store({"error": "Authentication required."}, 401)

    data = request.get_json(silent=True) or {}
    current_password = str(data.get("current_password") or "")
    if not verify_password(settings.auth_password_hash or "", current_password):
        return _no_store({"error": "Current password is incorrect."}, 401)

    new_username_raw = data.get("username")
    new_password_raw = data.get("new_password")

    updated = False
    if new_username_raw is not None:
        try:
            new_username = validate_username(new_username_raw)
        except ValueError as exc:
            return _no_store({"error": str(exc)}, 400)
        if new_username != settings.auth_username:
            settings.auth_username = new_username
            updated = True

    if new_password_raw is not None and str(new_password_raw) != "":
        try:
            new_password = validate_password(new_password_raw)
        except ValueError as exc:
            return _no_store({"error": str(exc)}, 400)
        settings.auth_password_hash = hash_password(new_password)
        updated = True

    if not updated:
        return _no_store({"error": "Enter a new username or password to save."}, 400)

    settings.auth_token_version = (settings.auth_token_version or 1) + 1
    db.session.commit()
    publish("auth")

    response = _no_store({
        "auth_mode": "session",
        "setup_required": False,
        "authenticated": True,
        "username": settings.auth_username,
    })
    set_session_cookie(response, settings)
    return response


@auth_bp.get("/internal/config")
def internal_config():
    """Private Unix-socket endpoint for the Rust gateway to verify session cookies."""
    expected = os.environ.get("INKY_INTERNAL_TOKEN") or ("testing" if current_app.testing else "")
    if not expected or not secrets.compare_digest(
        expected.encode(), request.headers.get("X-Inky-Internal", "").encode()
    ):
        return _no_store({"error": "Not found"}, 404)

    settings = AppSettings.get_singleton()
    return _no_store({
        "configured": account_configured(settings),
        "session_secret": settings.auth_session_secret or "",
        "token_version": settings.auth_token_version or 1,
    })
