"""Regression cases for paged views, decoded image reuse and render cache limits."""

from collections import OrderedDict
from datetime import datetime
from io import BytesIO
from unittest.mock import patch

import pytest
from PIL import Image
from sqlalchemy import inspect

from backend.extensions import db
from backend.models import ContentItem, ImmichAlbum, ImmichAsset
from backend.services import image_processing as images
from backend.services.immich_client import save_image_bytes_as_jpeg, save_original


def test_large_library_uses_stable_pages_and_server_filters(app, client):
    with app.app_context():
        schema = inspect(db.engine)
        assert any(index["column_names"] == ["created_at", "id"]
                   for index in schema.get_indexes("content_items"))
        assert any(index["column_names"] == ["album_id", "content_id"]
                   for index in schema.get_indexes("immich_assets"))
        db.session.execute(db.insert(ContentItem), [
            dict(id=i, title=f"Photo {i}", filename=f"{i}.jpg",
                 created_at=datetime(2026, 1, 1), kind="photo", favorite=i == 1,
                 tags="rain_100%, Øresund, Ærø" if i == 1 else "rainy100")
            for i in range(1, 5001)
        ])
        for i in (1, 2, 3):
            db.session.add(ImmichAlbum(id=i, name="Same", tag_name="immich:Same", immich_album_id=f"a{i}"))
        db.session.flush()
        for album, content in ((1, 1), (1, 5), (2, 5)):
            db.session.add(ImmichAsset(album_id=album, immich_asset_id=f"asset{content}", content_id=content))
        db.session.commit()

    def page(**filters):
        response = client.get("/api/v1/content", query_string=filters)
        assert response.status_code == 200
        return [v["id"] for v in response.json["items"]]

    assert page(per_page=1000) == list(range(5000, 4900, -1))
    assert page(page=2, per_page=100) == list(range(4900, 4800, -1))
    assert page(q="RAIN_100%") == [1]
    assert page(q="øresund ærø") == [1]
    assert page(album="a1") == [5, 1]
    assert page(album="a2", favorite="true") == []
    assert page(album="a1", favorite="true", q="photo") == [1]
    assert page(album="missing") == []
    assert page(kind="live") == []
    a, b, empty = client.get("/api/v1/immich/subscriptions?summary=1").json["subscriptions"]
    assert all("content_ids" not in album for album in (a, b, empty))
    assert a["asset_count"] == 2 and a["cover_url"].startswith("/thumbnails/1.jpg?")
    assert b["asset_count"] == 1 and b["cover_url"].startswith("/thumbnails/5.jpg?")
    assert empty["asset_count"] == 0 and empty["cover_url"] is None


@pytest.mark.parametrize("source", ["original", "preview", "upload"])
def test_thumbnail_reuses_upright_source(source, client, tmp_path):
    buf = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (800, 400), "yellow").save(buf, "JPEG", exif=exif)
    data = buf.getvalue()
    dest = tmp_path / "out.jpg"
    thumb = tmp_path / "out.webp"
    with patch.object(Image, "open", wraps=Image.open) as opened:
        if source == "upload":
            result = client.post("/api/v1/content/upload", data={"file": (BytesIO(data), "photo.jpg")})
            item, = result.json["items"]
            assert (item["width"], item["height"]) == (400, 800)
            thumb = next((tmp_path / "media" / "thumbnails").glob("*.webp"))
        elif source == "original":
            assert save_original(data, str(dest), thumbnail_path=str(thumb)) == (str(dest), 400, 800)
            assert dest.read_bytes() == data
        else:
            assert save_image_bytes_as_jpeg(data, str(dest), thumbnail_path=str(thumb)) == (400, 800)
        assert opened.call_count == 1
    with Image.open(thumb) as image:
        assert image.size == (200, 400) and image.format == "WEBP"


def test_jpeg_cache_keys_versions_and_eviction(monkeypatch, tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (120, 80), "blue").save(source)
    renders = OrderedDict()
    monkeypatch.setattr(images, "_RENDERS", renders)

    def render(**overrides):
        args = dict(resolution="80x48", orientation="landscape", crop_info=None,
                    quality=95, rotate_for_hardware=True)
        return images.prepare_jpeg_for_device(str(source), **(args | overrides))

    with patch.object(images, "prepare_image_for_device", wraps=images.prepare_image_for_device) as prepare:
        original = render()
        assert render() == original and prepare.call_count == 1
        for change in (
            dict(orientation="portrait"), dict(resolution="120x80"), dict(quality=90),
            dict(rotate_for_hardware=False), dict(crop_info={"x": 1, "y": 2, "width": 40, "height": 24}),
            dict(crop_info={"fit_mode": "contain"}),
            dict(crop_info={"fit_mode": "contain", "background_color": "#123456"}),
        ):
            before = prepare.call_count
            render(**change)
            assert prepare.call_count == before + 1
        revised = tmp_path / "next.png"
        Image.new("RGB", (120, 80), "red").save(revised)
        revised.replace(source)
        assert render() != original
        monkeypatch.setattr(images, "_CACHE_BYTES", 1000)
        render(quality=85)
        render(quality=86)
        assert sum(map(len, renders.values())) <= 1000 and len(renders) == 1
        source.unlink()
        with pytest.raises(FileNotFoundError):
            render()
