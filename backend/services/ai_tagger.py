"""Integrated OpenCLIP zero-shot image tagger with in-process background queue."""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
from typing import Dict, List, Optional, Tuple

from PIL import Image

logger = logging.getLogger("inkydocker.ai_tagger")

MODELS: Dict[str, Dict[str, str]] = {
    "small": {
        "model_name": "ViT-B-32",
        "pretrained": "laion400m_e32",
        "description": "Fast & lightweight (ViT-B-32)",
    },
    "medium": {
        "model_name": "ViT-L-14",
        "pretrained": "openai",
        "description": "Balanced accuracy (ViT-L-14)",
    },
    "large": {
        "model_name": "ViT-H-14",
        "pretrained": "laion2b_s32b_b79k",
        "description": "Highest accuracy (ViT-H-14)",
    },
}

DEFAULT_CANDIDATE_LABELS = [
    "person", "people", "portrait", "family", "child", "baby", "group photo",
    "dog", "cat", "bird", "animal", "pet", "wildlife",
    "mountain", "beach", "ocean", "lake", "river", "forest", "tree", "flower",
    "sunset", "sunrise", "sky", "clouds", "snow", "winter", "summer", "autumn", "spring",
    "city", "architecture", "building", "house", "street", "bridge", "park", "garden",
    "indoor", "outdoor", "kitchen", "living room", "office",
    "food", "coffee", "meal", "fruit", "drink",
    "car", "bicycle", "boat", "airplane", "train",
    "art", "painting", "illustration", "minimalist", "black and white", "colorful",
    "night", "day", "travel", "vacation", "sports", "music", "book",
]

_model_cache: Dict[str, Tuple[object, object]] = {}
_model_lock = threading.Lock()


def is_ai_available() -> bool:
    """Return True if torch and open_clip are installed."""
    try:
        import open_clip  # noqa: F401
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def list_models() -> List[Dict[str, str]]:
    return [{"id": key, **info} for key, info in MODELS.items()]


def _load_model(model_size: str, cache_dir: Optional[str] = None):
    if model_size not in MODELS:
        model_size = "small"

    with _model_lock:
        if model_size in _model_cache:
            return _model_cache[model_size]

        import open_clip
        import torch

        use_gpu = os.environ.get("USE_GPU", "false").lower() == "true"
        device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
        info = MODELS[model_size]

        old_limit = sys.getrecursionlimit()
        try:
            sys.setrecursionlimit(max(old_limit, 20000))
            kwargs = {"pretrained": info["pretrained"], "device": device}
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
                kwargs["cache_dir"] = cache_dir
            model, _, preprocess = open_clip.create_model_and_transforms(
                info["model_name"], **kwargs
            )
            model.eval()
            _model_cache[model_size] = (model, preprocess)
            return model, preprocess
        finally:
            sys.setrecursionlimit(old_limit)


def generate_tags(
    image_path: str,
    model_size: str = "small",
    max_tags: int = 5,
    min_confidence: float = 0.15,
    cache_dir: Optional[str] = None,
    candidate_labels: Optional[List[str]] = None,
) -> Tuple[List[str], str, List[Dict[str, object]]]:
    """Run zero-shot OpenCLIP tagging on image_path."""
    import open_clip
    import torch

    labels = list(dict.fromkeys(candidate_labels or DEFAULT_CANDIDATE_LABELS))
    model, preprocess = _load_model(model_size, cache_dir=cache_dir)

    with Image.open(image_path) as raw:
        img = raw.convert("RGB")
        device = next(model.parameters()).device
        image_input = preprocess(img).unsqueeze(0).to(device)

    text_tokens = open_clip.tokenize(labels).to(device)
    with torch.no_grad():
        image_features = model.encode_image(image_input)
        text_features = model.encode_text(text_tokens)
        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)
        probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)
        k = min(len(labels), max(max_tags * 2, 10))
        values, indices = torch.topk(probs[0], k=k)

    scored = [
        {"tag": labels[int(idx)], "confidence": round(float(val), 4)}
        for val, idx in zip(values.cpu().numpy(), indices.cpu().numpy())
    ]
    tags = [item["tag"] for item in scored if item["confidence"] >= min_confidence][:max_tags]
    description = f"Detected: {', '.join(tags)}." if tags else ""
    return tags, description, scored


class BackgroundTaggingQueue:
    """Lightweight single-thread background worker for automatic image tagging."""

    def __init__(self) -> None:
        self._queue: queue.Queue[int] = queue.Queue()
        self._app = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._active_item_id: Optional[int] = None
        self._processed_count = 0
        self._error_count = 0
        self._last_error: Optional[str] = None

    def init_app(self, app) -> None:
        self._app = app
        if app.config.get("START_TAGGER_WORKER", True):
            self.start()

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._worker_loop, name="inkydocker-tagger", daemon=True
            )
            self._thread.start()

    def enqueue(self, content_id: int) -> None:
        self._queue.put(content_id)

    def status(self) -> dict:
        return {
            "ai_available": is_ai_available(),
            "queued": self._queue.qsize(),
            "active_content_id": self._active_item_id,
            "processed": self._processed_count,
            "errors": self._error_count,
            "last_error": self._last_error,
        }

    def tag_content_sync(self, content_id: int) -> dict:
        """Tag a single ContentItem synchronously (must be called within Flask app context)."""
        from flask import current_app
        from backend.extensions import db
        from backend.models import AppSettings, ContentItem

        item = db.session.get(ContentItem, content_id)
        if not item:
            return {"status": "error", "message": "Content not found"}

        settings = AppSettings.get_singleton()
        media_path = os.path.join(current_app.config["MEDIA_FOLDER"], item.filename)
        if not os.path.exists(media_path):
            return {"status": "error", "message": "Media file not found"}

        cache_dir = os.path.join(current_app.config["DATA_FOLDER"], "model_cache")
        tags, description, scored = generate_tags(
            media_path,
            model_size=settings.ai_model or "small",
            max_tags=settings.ai_max_tags or 5,
            min_confidence=settings.ai_min_confidence or 0.15,
            cache_dir=cache_dir,
        )
        item.tags = ", ".join(tags)
        item.description = description
        db.session.commit()
        return {"status": "success", "tags": tags, "description": description, "scored": scored}

    def _worker_loop(self) -> None:
        while True:
            content_id = self._queue.get()
            if not self._app:
                self._queue.task_done()
                continue
            self._active_item_id = content_id
            try:
                with self._app.app_context():
                    from backend.models import AppSettings

                    settings = AppSettings.get_singleton()
                    if settings.ai_enabled and is_ai_available():
                        self.tag_content_sync(content_id)
                        self._processed_count += 1
            except Exception as exc:
                self._error_count += 1
                self._last_error = str(exc)
                logger.warning("Background tagging failed for item %s: %s", content_id, exc)
            finally:
                self._active_item_id = None
                self._queue.task_done()


tagging_queue = BackgroundTaggingQueue()
