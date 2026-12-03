"""
Background tasks, executed by the Celery worker.
"""
import logging
import os

from flask import current_app

from celery_app import celery
from models import ImageDB, UserConfig, db

log = logging.getLogger(__name__)


def _settings():
    config = UserConfig.get()
    return {
        "enabled": bool(config.zero_shot_enabled),
        "model": config.zero_shot_model or "small",
        "max_tags": config.min_tags or 5,
        "min_confidence": config.zero_shot_min_confidence if config.zero_shot_min_confidence is not None else 0.1,
    }


@celery.task(name="tasks.tag_image")
def tag_image(filename):
    """Generate tags for one gallery image."""
    from services import tagging

    image = ImageDB.query.filter_by(filename=filename).first()
    if image is None:
        return
    path = os.path.join(current_app.config["IMAGE_FOLDER"], filename)
    if not os.path.exists(path):
        log.warning("Cannot tag %s: file is missing", filename)
        return
    settings = _settings()
    try:
        scores = tagging.score_image(path, settings["model"])
        tags = tagging.pick_tags(scores, settings["max_tags"], settings["min_confidence"])
    except Exception:
        log.exception("Tagging %s failed", filename)
        tags = []
    image = ImageDB.query.filter_by(filename=filename).first()  # may have been edited meanwhile
    if image is not None:
        image.tags = ", ".join(tags)  # "" marks "attempted" so it is not retried forever
        image.description = ("Contains " + ", ".join(tags) + ".") if tags else None
        db.session.commit()


@celery.task(name="tasks.tag_untagged")
def tag_untagged():
    """Queue tagging for every image that has no tags yet."""
    images = ImageDB.query.filter((ImageDB.tags.is_(None)) | (ImageDB.tags == "")).all()
    for image in images:
        image.tags = None
    db.session.commit()
    for image in images:
        tag_image.delay(image.filename)
    return len(images)


@celery.task(name="tasks.retag_all")
def retag_all():
    """Replace the tags of every image using the current settings."""
    images = ImageDB.query.all()
    for image in images:
        image.tags = None
    db.session.commit()
    for image in images:
        tag_image.delay(image.filename)
    return len(images)


@celery.task(name="tasks.test_tagging", ignore_result=False)
def test_tagging(path, model_size):
    """Score a test image and return the top labels (used by the Settings page)."""
    from services import tagging

    try:
        scores = tagging.score_image(path, model_size)
        settings = _settings()
        return {
            "model": model_size,
            "scores": [{"tag": t, "confidence": round(c, 4)} for t, c in scores[:15]],
            "tags": tagging.pick_tags(scores, settings["max_tags"], settings["min_confidence"]),
        }
    finally:
        for cleanup in (os.remove, os.rmdir):
            try:
                cleanup(path if cleanup is os.remove else os.path.dirname(path))
            except OSError:
                pass
