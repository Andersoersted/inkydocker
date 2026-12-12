"""One local model and one background preparation/tagging worker per Flask app."""

from __future__ import annotations

import logging
import os
import threading
from collections import deque

from flask import current_app
from werkzeug.local import LocalProxy

from backend.extensions import db
from backend.services.events import publish
from backend.models import AppSettings, ContentItem
from backend.services.tagging_models import (
    FILES, is_ai_available, model_folder, prepare_model,
)

logger = logging.getLogger("inkydocker.ai_tagger")


class ModelNotReady(RuntimeError):
    pass


def generate_tags(image_path, classifier, max_tags, min_confidence):
    if classifier is None:
        raise ModelNotReady("The tagging model is not ready. Check its progress in Settings.")
    scores = classifier.scores(image_path)
    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    tags = [label for label, score in ranked if score >= min_confidence][:max_tags]
    scored = [{"tag": label, "confidence": round(score, 4)} for label, score in ranked[:max(10, max_tags)]]
    return tags, f"Detected: {', '.join(tags)}." if tags else "", scored


def _replace_generated_tags(item, tags, description):
    # Older installs recorded the last generated list only in the description.
    previous = item.ai_tags
    if previous is None and (item.description or "").startswith("Detected: "):
        previous = item.description.removeprefix("Detected: ").rstrip(".")
    generated = {s.strip().casefold() for s in (previous or "").split(",")}
    keep = [tag for tag in item.tag_list if tag.casefold() not in generated]
    manual = {tag.casefold() for tag in keep}
    additions = [tag for tag in tags if tag.casefold() not in manual]
    item.ai_tags = ", ".join(additions)
    item.tags = ", ".join(keep + additions)
    if not item.description or item.description.startswith("Detected: "):
        item.description = description


class BackgroundTaggingQueue:
    def __init__(self, app):
        self._app = app
        self._cache = os.path.join(app.config["DATA_FOLDER"], "model_cache")
        self._available = is_ai_available()
        self._worker_enabled = app.config.get("START_TAGGER_WORKER", True)
        self._lock = threading.Lock()
        self._thread = None
        self._photos = deque()
        self._active_item_id = None
        self._processed_count = 0
        self._error_count = 0
        self._last_error = None

        settings = AppSettings.get_singleton()
        self._enabled = settings.ai_enabled
        self._selected = settings.ai_model
        self._generation = 0
        self._model = None
        self._state = "idle"
        self._progress = 0.0
        self._model_error = None
        # A fresh install should not download the default while the user is
        # choosing a model. Reuse an existing selection on container restart.
        folder = model_folder(self._selected, self._cache)
        cached = all((folder / f).is_file() for f in FILES[self._selected])
        app.logger.info(
            "AI tagging enabled=%s worker=%s runtime=%s automatic=%s model=%s",
            self._enabled, self._worker_enabled, self._available,
            app.config["AUTO_TAG_ON_UPLOAD"], self._selected,
        )
        if self._enabled and (cached or app.config.get("AI_INITIAL_MODEL")):
            self.configure(self._selected, True)

    def configure(self, model_id, enabled):
        """Schedule after committing settings. A newer selection supersedes pending work."""
        with self._lock:
            if model_id != self._selected or not enabled:
                self._generation += 1
                self._selected = model_id
                self._model = None
                self._state = "idle"
                self._model_error = None
                self._progress = 0.0
            self._enabled = enabled
            if not enabled:
                self._photos.clear()
            else:
                self._start_locked(retry=True)

    def _start_locked(self, retry=False):
        if not self._available or not self._worker_enabled:
            return
        if self._state == "idle" or (retry and self._state == "error"):
            self._state = "queued"
            self._progress = 0.0
            self._model_error = None
        if self._thread is None and (self._state == "queued" or (self._photos and self._state == "ready")):
            self._thread = threading.Thread(target=self._worker_loop, name="inkydocker-tagger", daemon=True)
            self._thread.start()

    def enqueue(self, content_id, *, manual=False):
        with self._lock:
            if not (manual or self._enabled) or not self._available or not self._worker_enabled:
                return False
            if manual and (content_id == self._active_item_id or content_id in self._photos):
                return True
            self._photos.append(content_id)
            self._start_locked()
            return True

    def status(self):
        with self._lock:
            return {
                "ai_available": self._available,
                "worker_enabled": self._worker_enabled,
                "model_id": self._selected,
                "model_state": self._state,
                "model_progress": round(self._progress * 100),
                "model_error": self._model_error,
                "queued": len(self._photos),
                "active_content_id": self._active_item_id,
                "processed": self._processed_count,
                "errors": self._error_count,
                "last_error": self._last_error,
            }

    def _prepare(self, model_id, generation):
        def report(state, progress):
            with self._lock:
                if generation != self._generation:
                    return False
                if state != self._state or int(progress * 20) != int(self._progress * 20):
                    publish("ai-status")
                self._state, self._progress = state, progress
                return True

        try:
            model = prepare_model(model_id, self._cache, self._app.config["USE_GPU"], report)
        except Exception as exc:
            logger.warning("Model preparation failed for %s: %s", model_id, exc)
            with self._lock:
                if generation == self._generation:
                    self._state = "error"
                    self._model_error = str(exc)
            return
        with self._lock:
            if generation == self._generation and model is not None:
                self._state = "ready"
                self._model = model
                self._app.logger.info("Tagging model %s ready for inference", model_id)
                self._progress = 1.0

    def tag_content_sync(self, content_id):
        item = db.session.get(ContentItem, content_id)
        if not item:
            raise ValueError("Content not found")
        path = os.path.join(self._app.config["MEDIA_FOLDER"], item.filename)
        if not os.path.isfile(path):
            raise FileNotFoundError("Media file not found")

        settings = AppSettings.get_singleton()
        with self._lock:
            generation, model = self._generation, self._model
        tags, description, scored = generate_tags(
            path, classifier=model,
            max_tags=settings.ai_max_tags, min_confidence=settings.ai_min_confidence,
        )
        # Pick up manual edits and album assignments made during inference.
        db.session.refresh(item)
        with self._lock:
            if generation != self._generation:
                raise ModelNotReady("The model selection changed during tagging.")
            _replace_generated_tags(item, tags, description)
            db.session.commit()
        return {"status": "success", "tags": item.tag_list, "description": description, "scored": scored}

    def _worker_loop(self):
        while True:
            with self._lock:
                if self._state == "queued":
                    model_id, generation = self._selected, self._generation
                    content_id = None
                elif self._state == "ready" and self._photos:
                    content_id = self._photos.popleft()
                    self._active_item_id = content_id
                else:
                    # On download failure keep queued photos for explicit retry.
                    self._thread = None
                    return
            if content_id is None:
                self._prepare(model_id, generation)
                publish('ai-status')
                continue
            try:
                with self._app.app_context():
                    self.tag_content_sync(content_id)
                with self._lock:
                    self._processed_count += 1
            except ModelNotReady:
                # Selection changed after dequeue. Retry with the new model.
                with self._lock:
                    if self._enabled and content_id not in self._photos:
                        self._photos.appendleft(content_id)
            except Exception as exc:
                logger.warning("Background tagging failed for item %s: %s", content_id, exc)
                with self._lock:
                    self._error_count += 1
                    self._last_error = str(exc)
            finally:
                with self._lock:
                    self._active_item_id = None
                publish('ai-status')


tagging_queue = LocalProxy(lambda: current_app.extensions["tagging_queue"])
