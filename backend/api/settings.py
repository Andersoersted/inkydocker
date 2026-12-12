"""REST API endpoints for application, Browserless, and AI tagging settings."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from backend.extensions import db
from backend.models import AppSettings, ContentItem
from backend.services.ai_tagger import tagging_queue
from backend.services.pi_setup import validate_hub
from backend.services.tagging_models import MODELS, list_models

settings_bp = Blueprint("api_settings", __name__, url_prefix="/api/v1/settings")


@settings_bp.route("", methods=["GET"])
def get_settings():
    settings = AppSettings.get_singleton()
    return jsonify({
        "settings": settings.to_dict(), "ai_status": tagging_queue.status(), "ai_models": list_models(),
    }), 200


@settings_bp.route("", methods=["PATCH"])
def update_settings():
    settings = AppSettings.get_singleton()
    data = request.get_json(silent=True) or {}

    if "browserless_url" in data:
        settings.browserless_url = str(data["browserless_url"] or "").strip()
    if "browserless_token" in data:
        settings.browserless_token = str(data["browserless_token"] or "").strip()
    if "ai_enabled" in data:
        if not isinstance(data["ai_enabled"], bool):
            return jsonify({"error": "ai_enabled must be a boolean"}), 400
        settings.ai_enabled = data["ai_enabled"]
    if "ai_model" in data:
        model = str(data["ai_model"]).strip().lower()
        if model not in MODELS:
            return jsonify({"error": f"Invalid AI model: {model}"}), 400
        settings.ai_model = model
    if "ai_max_tags" in data:
        try:
            val = int(str(data["ai_max_tags"]))
        except (ValueError, TypeError):
            return jsonify({"error": "ai_max_tags must be an integer"}), 400
        if not 1 <= val <= 20:
            return jsonify({"error": "ai_max_tags must be between 1 and 20"}), 400
        settings.ai_max_tags = val
    if "ai_min_confidence" in data:
        try:
            val = float(str(data["ai_min_confidence"]))
        except (ValueError, TypeError):
            return jsonify({"error": "ai_min_confidence must be a number"}), 400
        if not 0.01 <= val <= 1.0:
            return jsonify({"error": "ai_min_confidence must be between 0.01 and 1.0"}), 400
        settings.ai_min_confidence = val
    if "default_location" in data and str(data["default_location"]).strip():
        settings.default_location = str(data["default_location"]).strip()
    if "hub_url" in data:
        try:
            url = str(data["hub_url"] or "").strip().rstrip("/")
            settings.hub_url = validate_hub(url) if url else ""
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
    if "immich_url" in data:
        settings.immich_url = str(data["immich_url"] or "").strip().rstrip("/")
    if "immich_api_key" in data:
        raw_key = str(data["immich_api_key"] or "").strip()
        if raw_key:
            settings.immich_api_key = raw_key
        elif data.get("clear_immich_api_key"):
            settings.immich_api_key = ""
    if "immich_download_quality" in data:
        quality = str(data["immich_download_quality"] or "original").strip().lower()
        if quality not in {"preview", "original"}:
            return jsonify({"error": "immich_download_quality must be 'preview' or 'original'"}), 400
        settings.immich_download_quality = quality
    if "immich_sync_interval_minutes" in data:
        try:
            interval = int(data["immich_sync_interval_minutes"])
            if interval < 0:
                raise ValueError("negative")
        except (TypeError, ValueError):
            return jsonify({"error": "immich_sync_interval_minutes must be >= 0"}), 400
        settings.immich_sync_interval_minutes = interval

    db.session.commit()
    if "ai_model" in data or "ai_enabled" in data:
        tagging_queue.configure(settings.ai_model, settings.ai_enabled)
    return jsonify({"settings": settings.to_dict(), "ai_status": tagging_queue.status()}), 200


@settings_bp.route("/ai/models", methods=["GET"])
def ai_models():
    return jsonify({"models": list_models()}), 200


@settings_bp.route("/ai/status", methods=["GET"])
def ai_status():
    return jsonify({"ai_status": tagging_queue.status()}), 200


@settings_bp.route("/ai/retag-all", methods=["POST"])
def retag_all_photos():
    status = tagging_queue.status()
    if not AppSettings.get_singleton().ai_enabled:
        return jsonify({"error": "Enable automatic tagging first."}), 409
    if not status["ai_available"] or not status["worker_enabled"]:
        return jsonify({"error": "The tagging worker is unavailable."}), 503
    if status["model_state"] == "error":
        return jsonify({"error": "Retry the model download in Settings first."}), 409
    photo_ids = db.session.scalars(
        db.select(ContentItem.id).filter_by(kind="photo")
    ).all()
    queued = sum(tagging_queue.enqueue(photo_id) for photo_id in photo_ids)
    return jsonify({"queued": queued, "ai_status": tagging_queue.status()}), 200
