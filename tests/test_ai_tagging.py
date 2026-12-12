"""Model lifecycle, tag quality controls and local-only download regression tests."""

from contextlib import contextmanager
import hashlib
from pathlib import Path
import threading
import time

import httpx
import pytest

from backend.extensions import db
from backend.models import ContentItem
from backend.services import ai_tagger, tagging_models
from tests.conftest import make_image_bytes

SETTINGS = "/api/v1/settings"
STATUS = SETTINGS + "/ai/status"


class Classifier:
    def scores(self, path):
        return {"beach": 0.81, "dog": 0.96, "ocean": 0.59, "waves": 0.7}


def _upload(client):
    response = client.post(
        "/api/v1/content/upload", data={"file": (make_image_bytes(), "test.jpg")}
    )
    assert response.status_code == 201
    return response.get_json()["items"][0]["id"]


def _wait(client, **expected):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = client.get(STATUS).get_json()["ai_status"]
        if all(status[k] == v for k, v in expected.items()):
            return status
        time.sleep(0.01)
    pytest.fail(f"Expected {expected}, got {status}")


@pytest.fixture()
def worker(app, monkeypatch):
    monkeypatch.setattr(ai_tagger, "is_ai_available", lambda: True)
    app.config.update(START_TAGGER_WORKER=True, AUTO_TAG_ON_UPLOAD=True)
    with app.app_context():
        queue = ai_tagger.BackgroundTaggingQueue(app)
        app.extensions["tagging_queue"] = queue
    yield queue
    thread = queue._thread
    if thread:
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_selection_prepares_before_upload_and_uses_latest(client, worker, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    requested = []

    def prepare(model_id, cache, gpu, report):
        requested.append(model_id)
        assert Path(cache).name == "model_cache"
        if model_id == "large":
            report("downloading", 0.4)
            started.set()
            assert release.wait(5)
            assert not report("loading", 1)
            return None
        return Classifier()

    monkeypatch.setattr(ai_tagger, "prepare_model", prepare)
    res = client.get(SETTINGS).get_json()
    assert res["settings"]["ai_model"] == "medium"
    assert [m["id"] for m in res["ai_models"]] == ["small", "medium", "large"]
    assert res["ai_models"] == client.get(SETTINGS + "/ai/models").get_json()["models"]
    assert not requested
    assert client.patch(SETTINGS, json={"ai_model": "invalid"}).status_code == 400
    for invalid in [{"ai_enabled": "false"}, {"ai_min_confidence": None}, {"ai_max_tags": 2.5}]:
        response = client.patch(SETTINGS, json={"ai_model": "large", **invalid})
        assert response.status_code == 400
    assert client.get(SETTINGS).get_json()["settings"]["ai_model"] == "medium"
    client.patch(SETTINGS, json={"immich_url": "https://example.com"})
    assert not requested

    try:
        assert client.patch(SETTINGS, json={"ai_model": "large"}).status_code == 200
        assert started.wait(5)
        _wait(client, model_state="downloading", model_progress=40, processed=0)
        client.patch(SETTINGS, json={"ai_model": "large"})
        photo = _upload(client)
        _wait(client, queued=1, processed=0)
        client.patch(SETTINGS, json={"ai_model": "small", "ai_max_tags": 2})
    finally:
        release.set()
    _wait(client, model_id="small", model_state="ready", processed=1, queued=0)
    assert requested == ["large", "small"]
    assert client.get(f"/api/v1/content/{photo}").get_json()["item"]["tags"] == ["dog", "beach"]
    assert client.post(SETTINGS + "/ai/retag-all").get_json()["queued"] == 1
    _wait(client, processed=2)
    assert requested == ["large", "small"]


def test_upload_failure_waits_for_explicit_retry(client, worker, monkeypatch):
    attempts = []

    def prepare(model_id, *_):
        attempts.append(model_id)
        if len(attempts) == 1:
            raise OSError("No space left on device")
        return Classifier()

    monkeypatch.setattr(ai_tagger, "prepare_model", prepare)
    _upload(client)
    _upload(client)
    status = _wait(client, model_state="error", queued=2, processed=0)
    assert "No space" in status["model_error"]
    assert attempts == ["medium"]
    assert client.post(SETTINGS + "/ai/retag-all").status_code == 409
    client.patch(SETTINGS, json={"ai_model": "medium"})
    _wait(client, model_state="ready", processed=2, model_error=None)
    assert attempts == ["medium", "medium"]


def test_disabled_and_missing_ai_do_not_schedule(client, worker, monkeypatch):
    attempts = []
    monkeypatch.setattr(ai_tagger, "prepare_model", lambda *args: attempts.append(args))
    client.patch(SETTINGS, json={"ai_model": "large", "ai_enabled": False})
    _upload(client)
    assert client.post(SETTINGS + "/ai/retag-all").status_code == 409
    _wait(client, model_state="idle", queued=0)
    monkeypatch.setattr(worker, "_available", False)
    client.patch(SETTINGS, json={"ai_enabled": True})
    _upload(client)
    assert client.post(SETTINGS + "/ai/retag-all").status_code == 503
    _wait(client, ai_available=False, queued=0)
    assert not attempts


def test_manual_and_album_tags_survive_retag_and_empty_results(app, client, worker, monkeypatch):
    monkeypatch.setattr(ai_tagger, "prepare_model", lambda *args: Classifier())
    app.config["AUTO_TAG_ON_UPLOAD"] = False
    photo = _upload(client)
    with app.app_context():
        item = db.session.get(ContentItem, photo)
        item.tags = "immich:Trip, Beach, custom, tree"
        item.description = "Detected: tree."
        db.session.commit()

    client.patch(SETTINGS, json={"ai_model": "medium", "ai_min_confidence": 0.7})
    _wait(client, model_state="ready")
    endpoint = f"/api/v1/content/{photo}/tag"
    result = client.post(endpoint).get_json()
    assert result["tags"] == ["immich:Trip", "Beach", "custom", "dog", "waves"]
    assert result["item"]["tags"] == result["tags"]
    assert client.get("/api/v1/content?q=tree").get_json()["total"] == 0
    client.patch(SETTINGS, json={"ai_min_confidence": 1})
    assert client.post(endpoint).get_json()["tags"] == ["immich:Trip", "Beach", "custom"]


def test_partial_or_damaged_model_is_never_used(tmp_path, monkeypatch):
    data = b"good"
    expected = hashlib.sha256(data).hexdigest()
    monkeypatch.setitem(tagging_models.FILES, "medium", {"ram.onnx": (len(data), expected)})
    requests = []
    loaded = []
    body = b"oops"

    @contextmanager
    def stream(method, url, **kwargs):
        requests.append(url)
        yield httpx.Response(200, content=body, request=httpx.Request(method, url))

    def load(folder, model_id, gpu):
        loaded.append((folder / "ram.onnx").read_bytes())
        return Classifier()

    monkeypatch.setattr(httpx, "stream", stream)
    monkeypatch.setattr(tagging_models, "RamTagger", load)
    folder = tagging_models.model_folder("medium", tmp_path)

    def prepare(report=lambda *args: True):
        return tagging_models.prepare_model("medium", str(tmp_path), False, report)

    with pytest.raises(ValueError, match="verification"):
        prepare()
    assert not list(folder.iterdir()) and not loaded
    body = data
    assert prepare(lambda state, fraction: fraction < 1) is None
    assert not list(folder.iterdir()) and not loaded
    prepare()
    prepare()  # A new worker can load from verified disk cache offline.
    assert len(requests) == 3 and loaded == [data, data]
    (folder / "ram.onnx").write_bytes(b"oops")
    prepare()
    assert len(requests) == 4 and loaded[-1] == data
    assert all(url.endswith("/ram.onnx") for url in requests)


def test_manual_tag_during_first_load_queues_once(app, client, worker, monkeypatch):
    app.config["AUTO_TAG_ON_UPLOAD"] = False
    photo = _upload(client)
    endpoint = f"/api/v1/content/{photo}/tag"
    ready = threading.Event()

    def prepare(*args):
        assert ready.wait(5)
        return Classifier()

    monkeypatch.setattr(ai_tagger, "prepare_model", prepare)
    try:
        assert client.post(endpoint).status_code == 202
        assert client.post(endpoint).get_json()["queued"] is True
        _wait(client, queued=1)
    finally:
        ready.set()
    _wait(client, processed=1, queued=0)
    assert client.get(f"/api/v1/content/{photo}").get_json()["item"]["tags"][:2] == ["dog", "beach"]


def test_switch_during_inference_discards_old_result(client, worker, monkeypatch):
    started = threading.Event()
    release = threading.Event()

    class PreviousClassifier:
        def scores(self, path):
            started.set()
            assert release.wait(5)
            return {"old": 0.99}

    def prepare(model_id, *_):
        return PreviousClassifier() if model_id == "medium" else Classifier()

    monkeypatch.setattr(ai_tagger, "prepare_model", prepare)
    photo = _upload(client)
    try:
        assert started.wait(5)
        client.patch(f"/api/v1/content/{photo}", json={"tags": ["immich:Trip"]})
        client.patch(SETTINGS, json={"ai_model": "small"})
    finally:
        release.set()
    _wait(client, model_state="ready", model_id="small", processed=1, errors=0)
    tags = client.get(f"/api/v1/content/{photo}").get_json()["item"]["tags"]
    assert tags[:3] == ["immich:Trip", "dog", "beach"]
    assert "old" not in tags


def test_upgrade_backs_up_sqlite_and_only_seeds_model_once(app, client, sample_device, monkeypatch):
    import sqlite3
    from contextlib import closing
    from sqlalchemy import text
    from backend.app import create_app

    photo = _upload(client)
    client.patch(f"/api/v1/content/{photo}", json={"tags": ["immich:Trip", "Tom"]})
    client.patch(SETTINGS, json={"ai_enabled": False, "ai_model": "small"})
    with app.app_context():
        for table, names in {
            "content_items": ["ai_tags"],
            "app_settings": ["immich_url", "immich_api_key", "immich_download_quality",
                             "immich_sync_interval_minutes"],
            "schedule_rules": ["monthly_day", "immich_album_id", "time_block", "playlist_content_ids"],
        }.items():
            for name in names:
                db.session.execute(text(f"ALTER TABLE {table} DROP COLUMN {name}"))
        db.session.commit()
    requested = []
    monkeypatch.setattr(ai_tagger, "is_ai_available", lambda: True)
    monkeypatch.setattr(ai_tagger, "prepare_model", lambda name, *_: requested.append(name) or Classifier())
    config = dict(app.config, AI_INITIAL_MODEL="medium", START_TAGGER_WORKER=True, AUTO_TAG_ON_UPLOAD=True)
    upgraded = create_app(config_overrides=config).test_client()
    _wait(upgraded, model_state="ready", model_id="medium", processed=0)
    assert requested == ["medium"]
    data = upgraded.get(SETTINGS).get_json()["settings"]
    assert data["ai_enabled"] and data["immich_sync_interval_minutes"] == 60
    assert upgraded.get("/api/v1/devices").get_json()["devices"][0]["id"] == sample_device
    assert upgraded.get(f"/api/v1/content/{photo}").get_json()["item"]["tags"] == ["immich:Trip", "Tom"]
    _upload(upgraded)
    _wait(upgraded, processed=1)
    upgraded.patch(SETTINGS, json={"ai_enabled": False, "ai_model": "large"})
    restarted = create_app(config_overrides=config).test_client()
    data = restarted.get(SETTINGS).get_json()["settings"]
    assert data["ai_model"] == "large" and not data["ai_enabled"]
    assert requested == ["medium"]
    backup, = (Path(app.config["DATA_FOLDER"]) / "backups").glob("*.sqlite")
    with closing(sqlite3.connect(backup)) as conn:
        assert conn.execute("SELECT ai_model FROM app_settings").fetchone() == ("small",)
        assert conn.execute("SELECT tags FROM content_items").fetchone() == ("immich:Trip, Tom",)
