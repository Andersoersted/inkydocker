"""Image tagging settings and maintenance."""
import os
import uuid

from flask import Blueprint, current_app, request

from models import ImageDB, UserConfig, db
from routes.common import body, fail, ok
from services import imaging
from services.imaging import ImageError
from services.tagging import MODELS

bp = Blueprint("settings", __name__)


def _worker_error():
    return fail("The background worker is not reachable. Is the container fully started?", 503)


@bp.route("/api/settings/tagging", methods=["PUT"])
def save_tagging():
    data = body()
    config = UserConfig.get()
    if "enabled" in data:
        config.zero_shot_enabled = bool(data["enabled"])
    if "model" in data:
        if data["model"] not in MODELS:
            return fail("Unknown model")
        config.zero_shot_model = data["model"]
    if "max_tags" in data:
        try:
            max_tags = int(data["max_tags"])
        except (TypeError, ValueError):
            return fail("Maximum tags must be a number")
        if not 1 <= max_tags <= 20:
            return fail("Maximum tags must be between 1 and 20")
        config.min_tags = max_tags
    if "min_confidence" in data:
        try:
            confidence = float(data["min_confidence"])
        except (TypeError, ValueError):
            return fail("Confidence must be a number")
        if not 0 <= confidence <= 1:
            return fail("Confidence must be between 0 and 1")
        config.zero_shot_min_confidence = confidence
    db.session.commit()
    return ok(message="Tagging settings saved")


@bp.route("/api/tagging/status")
def tagging_status():
    pending = ImageDB.query.filter(ImageDB.tags.is_(None)).count()
    untagged = ImageDB.query.filter(ImageDB.tags == "").count()
    return ok(pending=pending, untagged=untagged, total=ImageDB.query.count(),
              enabled=bool(UserConfig.get().zero_shot_enabled))


@bp.route("/api/tagging/<action>", methods=["POST"])
def tagging_action(action):
    from tasks import retag_all, tag_untagged

    task = {"retag-all": retag_all, "tag-untagged": tag_untagged}.get(action)
    if task is None:
        return fail("Unknown action", 404)
    try:
        task.delay()
    except Exception:
        current_app.logger.exception("Could not queue %s", action)
        return _worker_error()
    return ok(message="Tagging started in the background")


@bp.route("/api/tagging/test", methods=["POST"])
def test_tagging():
    from tasks import test_tagging as test_task

    storage = request.files.get("file")
    if not storage or not storage.filename:
        return fail("Choose an image to test")
    model = request.form.get("model") or UserConfig.get().zero_shot_model or "small"
    if model not in MODELS:
        return fail("Unknown model")
    folder = os.path.join(current_app.config["TEMP_FOLDER"], f"test_{uuid.uuid4().hex[:8]}")
    os.makedirs(folder, exist_ok=True)
    try:
        name = imaging.save_upload(storage, folder, lambda _n: False)
    except ImageError as exc:
        return fail(str(exc))
    try:
        result = test_task.delay(os.path.join(folder, name), model)
    except Exception:
        current_app.logger.exception("Could not queue test tagging")
        return _worker_error()
    return ok(task_id=result.id)


@bp.route("/api/tasks/<task_id>")
def task_result(task_id):
    from celery_app import celery

    result = celery.AsyncResult(task_id)
    try:
        state = result.state
    except Exception:
        return _worker_error()
    if state == "SUCCESS":
        return ok(state="done", result=result.result)
    if state == "FAILURE":
        return ok(state="failed", error=str(result.result))
    return ok(state="running" if state == "STARTED" else "waiting")
