"""
InkyDocker – manage pictures, screenshots and schedules for e-ink displays.
"""
import logging
import os

from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from flask_wtf.csrf import CSRFError, CSRFProtect
from werkzeug.exceptions import HTTPException

from config import Config
from models import db, ensure_schema

csrf = CSRFProtect()
PUBLIC_ENDPOINTS = {"pages.login", "pages.healthz", "static"}


def wants_json():
    return request.path.startswith("/api/") or request.is_json


def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)

    for key in ("IMAGE_FOLDER", "DATA_FOLDER", "SCREENSHOTS_FOLDER", "CACHE_FOLDER", "TEMP_FOLDER"):
        os.makedirs(app.config[key], exist_ok=True)

    db.init_app(app)
    csrf.init_app(app)
    with app.app_context():
        ensure_schema()

    from routes.devices import bp as devices_bp
    from routes.images import bp as images_bp
    from routes.pages import bp as pages_bp
    from routes.schedule import bp as schedule_bp
    from routes.screenshots import bp as screenshots_bp
    from routes.settings import bp as settings_bp

    for blueprint in (pages_bp, images_bp, devices_bp, screenshots_bp, schedule_bp, settings_bp):
        app.register_blueprint(blueprint)

    @app.before_request
    def require_login():
        password = app.config.get("APP_PASSWORD")
        if not password or request.endpoint in PUBLIC_ENDPOINTS or session.get("authenticated"):
            return None
        if wants_json():
            return jsonify(ok=False, error="Please log in again"), 401
        return redirect(url_for("pages.login", next=request.full_path))

    @app.context_processor
    def inject_globals():
        return {"login_enabled": bool(app.config.get("APP_PASSWORD"))}

    @app.after_request
    def security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response

    @app.errorhandler(CSRFError)
    def csrf_error(_exc):
        message = "Your session has expired. Please reload the page and try again."
        if wants_json():
            return jsonify(ok=False, error=message), 400
        return render_template("error.html", message=message), 400

    @app.errorhandler(HTTPException)
    def http_error(exc):
        if wants_json():
            message = "The file is too large." if exc.code == 413 else exc.description
            return jsonify(ok=False, error=message), exc.code
        return exc

    @app.errorhandler(Exception)
    def unexpected_error(exc):
        app.logger.exception("Unhandled error on %s", request.path)
        db.session.rollback()
        if wants_json():
            return jsonify(ok=False, error=f"Unexpected error: {exc}"), 500
        return render_template("error.html", message="Something went wrong. Check the logs for details."), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=os.environ.get("FLASK_DEBUG") == "1")
