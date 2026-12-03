"""HTML pages, login and health check."""
import hmac

from flask import Blueprint, current_app, redirect, render_template, request, session, url_for

from models import BrowserlessConfig, Device, UserConfig
from routes.common import device_dict
from services.tagging import MODELS

bp = Blueprint("pages", __name__)


def _devices():
    return [device_dict(d) for d in Device.query.order_by(Device.id).all()]


@bp.route("/")
def gallery():
    return render_template("gallery.html", page="gallery", devices=_devices())


@bp.route("/schedule")
def schedule():
    return render_template("schedule.html", page="schedule", devices=_devices(),
                           timezone=current_app.config["TIMEZONE"])


@bp.route("/screenshots")
def screenshots():
    config = BrowserlessConfig.query.filter_by(active=True).first()
    browserless = {"address": config.address, "port": config.port, "token": config.token or ""} if config else None
    return render_template("screenshots.html", page="screenshots", devices=_devices(), browserless=browserless)


@bp.route("/browserless")
def browserless_redirect():
    return redirect(url_for("pages.screenshots"), code=301)


@bp.route("/settings")
def settings():
    config = UserConfig.get()
    tagging = {
        "enabled": bool(config.zero_shot_enabled),
        "model": config.zero_shot_model or "small",
        "max_tags": config.min_tags or 5,
        "min_confidence": config.zero_shot_min_confidence if config.zero_shot_min_confidence is not None else 0.1,
    }
    models = [{"id": key, "label": spec["label"]} for key, spec in MODELS.items()]
    return render_template("settings.html", page="settings", devices=_devices(), tagging=tagging, models=models)


@bp.route("/login", methods=["GET", "POST"])
def login():
    password = current_app.config.get("APP_PASSWORD")
    if not password:
        return redirect(url_for("pages.gallery"))
    error = None
    if request.method == "POST":
        candidate = request.form.get("password", "")
        if hmac.compare_digest(candidate.encode(), password.encode()):
            session.clear()
            session["authenticated"] = True
            session.permanent = True
            target = request.args.get("next") or ""
            # Only allow local redirects.
            if not target.startswith("/") or target.startswith("//"):
                target = url_for("pages.gallery")
            return redirect(target)
        error = "Wrong password"
    return render_template("login.html", error=error), (401 if error else 200)


@bp.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("pages.login"))


@bp.route("/healthz")
def healthz():
    return {"ok": True}
