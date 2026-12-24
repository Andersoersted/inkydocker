"""Flask application factory serving the REST API and React SPA."""

from __future__ import annotations

import logging
import os
from typing import Any

from flask import Flask, jsonify, make_response, request, send_from_directory

from backend.api import auth_bp, content_bp, devices_bp, immich_bp, schedules_bp, settings_bp
from backend.api.pi import pi_bp
from backend.api.day_plan import plans_bp
from backend.config import Config
from backend.extensions import db
from backend.schema import initialize_database
from backend.services import pi_setup
from backend.services.ai_tagger import BackgroundTaggingQueue
from backend.services.auth import auth_mode, is_request_authenticated
from backend.services.scheduler_service import start_scheduler

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass


def create_app(
    config_class: type = Config,
    config_overrides: dict[str, Any] | None = None,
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

    if pi_setup.ASSETS.is_dir():
        pi_setup.verify_release()
        app.logger.info("Pi setup ready for rpiinky %s and Pimoroni Inky %s",
                        pi_setup.PI_REVISION[:12], pi_setup.INKY_VERSION)

    db.init_app(app)

    app.register_blueprint(auth_bp)
    app.register_blueprint(devices_bp)
    app.register_blueprint(pi_bp)
    app.register_blueprint(pi_setup.release_bp)
    app.register_blueprint(content_bp)
    app.register_blueprint(schedules_bp)
    app.register_blueprint(plans_bp)
    app.register_blueprint(settings_bp)
    app.register_blueprint(immich_bp)

    _PUBLIC_AUTH_PATHS = frozenset({
        "/api/v1/auth/status",
        "/api/v1/auth/setup",
        "/api/v1/auth/login",
        "/api/v1/auth/logout",
    })

    @app.before_request
    def _enforce_dashboard_session():
        if auth_mode() != "session":
            return None
        path = request.path
        if (
            path == "/health"
            or path in _PUBLIC_AUTH_PATHS
            or path.startswith(("/device/v1/release/", "/api/v1/pi/internal/", "/api/v1/auth/internal/"))
            or not path.startswith(("/api/", "/media/", "/thumbnails/"))
        ):
            return None
        if not is_request_authenticated():
            response = make_response(jsonify({"error": "Authentication required"}), 401)
            response.headers["Cache-Control"] = "no-store"
            return response
        return None

    with app.app_context():
        initialize_database()
        app.extensions["tagging_queue"] = BackgroundTaggingQueue(app)

    start_scheduler(app)

    @app.after_request
    def _security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        return response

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
