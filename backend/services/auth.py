"""Built-in dashboard authentication: scrypt password hashing and HMAC-SHA256 session cookies."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import time

from flask import Response, current_app, request

from backend.models import AppSettings

SESSION_COOKIE_NAME = "inky_session"
SESSION_TTL_SECONDS = 30 * 24 * 60 * 60  # 30 days

_SCRYPT_N = 1 << 14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_DUMMY_HASH = (
    "scrypt$16384$8$1$AAAAAAAAAAAAAAAAAAAAAA=="
    "$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
)

_MIN_PASSWORD_LEN = 8
_MAX_PASSWORD_LEN = 256
_MAX_USERNAME_LEN = 64


def validate_username(raw: object) -> str:
    username = str(raw or "").strip()
    if not username or len(username) > _MAX_USERNAME_LEN:
        raise ValueError(f"Enter a username between 1 and {_MAX_USERNAME_LEN} characters.")
    if ":" in username or any(ord(ch) < 32 or ord(ch) == 127 for ch in username):
        raise ValueError("Username cannot contain colons or control characters.")
    return username


def validate_password(raw: object) -> str:
    password = str(raw or "")
    if len(password) < _MIN_PASSWORD_LEN:
        raise ValueError(f"Password must be at least {_MIN_PASSWORD_LEN} characters.")
    if len(password) > _MAX_PASSWORD_LEN:
        raise ValueError(f"Password must be at most {_MAX_PASSWORD_LEN} characters.")
    if any(ch in password for ch in ("\x00", "\r", "\n")):
        raise ValueError("Password contains unsupported control characters.")
    return password


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    dk_b64 = base64.b64encode(dk).decode("ascii")
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_b64}${dk_b64}"


def verify_password(stored_hash: str, password: str) -> bool:
    candidate = stored_hash if stored_hash and stored_hash.startswith("scrypt$") else _DUMMY_HASH
    try:
        algo, n_s, r_s, p_s, salt_b64, dk_b64 = candidate.split("$")
        if algo != "scrypt":
            return False
        n, r, p = int(n_s), int(r_s), int(p_s)
        salt = base64.b64decode(salt_b64.encode("ascii"))
        expected = base64.b64decode(dk_b64.encode("ascii"))
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
        )
    except Exception:
        return False
    return bool(stored_hash and stored_hash.startswith("scrypt$")) and hmac.compare_digest(
        derived, expected
    )


def _sign_payload(secret_hex: str, payload: bytes) -> str:
    key = bytes.fromhex(secret_hex)
    digest = hmac.new(key, payload, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def create_session_token(
    secret_hex: str, token_version: int, *, now: int | None = None
) -> str:
    expires = int(time.time() if now is None else now) + SESSION_TTL_SECONDS
    payload = f"{token_version}.{expires}".encode("ascii")
    sig = _sign_payload(secret_hex, payload)
    return f"{token_version}.{expires}.{sig}"


def verify_session_token(
    token: str | None,
    secret_hex: str | None,
    expected_version: int,
    *,
    now: int | None = None,
) -> bool:
    if not token or not secret_hex:
        return False
    parts = token.split(".")
    if len(parts) != 3:
        return False
    ver_s, exp_s, provided_sig = parts
    try:
        version = int(ver_s)
        expires = int(exp_s)
    except ValueError:
        return False
    if version != expected_version:
        return False
    current_time = int(time.time() if now is None else now)
    if expires <= current_time:
        return False
    try:
        expected_sig = _sign_payload(secret_hex, f"{version}.{expires}".encode("ascii"))
    except ValueError:
        return False
    return hmac.compare_digest(provided_sig, expected_sig)


def env_basic_auth_user() -> str | None:
    user = os.environ.get("INKY_DASHBOARD_USER", "")
    password = os.environ.get("INKY_DASHBOARD_PASSWORD", "")
    if user.strip() and ":" not in user and password:
        return user
    return None


def auth_mode() -> str:
    if not current_app.config.get("AUTH_REQUIRED", True):
        return "disabled"
    if os.environ.get("INKY_DISABLE_AUTH", "false").lower() == "true":
        return "disabled"
    if env_basic_auth_user() is not None:
        return "basic"
    return "session"


def account_configured(settings: AppSettings) -> bool:
    return bool((settings.auth_username or "").strip() and (settings.auth_password_hash or "").strip())


def is_request_authenticated(settings: AppSettings | None = None) -> bool:
    mode = auth_mode()
    if mode in ("disabled", "basic"):
        return True
    settings = settings or AppSettings.get_singleton()
    if not account_configured(settings):
        return False
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return verify_session_token(
        token,
        settings.auth_session_secret,
        settings.auth_token_version or 1,
    )


def _request_is_https() -> bool:
    if request.is_secure:
        return True
    proto = request.headers.get("X-Forwarded-Proto", "").split(",")[0].strip().lower()
    return proto == "https"


def set_session_cookie(response: Response, settings: AppSettings) -> None:
    token = create_session_token(
        settings.auth_session_secret or "",
        settings.auth_token_version or 1,
    )
    response.set_cookie(
        SESSION_COOKIE_NAME,
        token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="Lax",
        secure=_request_is_https(),
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.set_cookie(
        SESSION_COOKIE_NAME,
        "",
        max_age=0,
        expires=0,
        httponly=True,
        samesite="Lax",
        secure=_request_is_https(),
        path="/",
    )
