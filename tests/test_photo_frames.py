"""Simulate the complete photo route without a network or a physical refresh."""
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageCms, JpegImagePlugin
from sqlalchemy import text

from backend.app import create_app
from backend.extensions import db
from backend.services import display_pipeline, photo_frames
from backend.services.image_processing import display_rgb, prepare_image_for_device
from tests.test_managed_pi import pair, connect, offer, confirm, upload, rpc


def source():
    ramp = Image.linear_gradient("L").resize((1200, 900))
    return Image.merge("RGB", (ramp.transpose(Image.Transpose.FLIP_TOP_BOTTOM), ramp,
                               Image.linear_gradient("L").rotate(90).resize(ramp.size)))


def setup(client):
    key, route = pair(client)
    connect(client, key, indexed_format=photo_frames.INDEXED_FORMAT)
    buf = BytesIO()
    source().save(buf, "PNG")
    item, = client.post("/api/v1/content/upload", data={"file": (BytesIO(buf.getvalue()), "ramp.png")}).json["items"]
    device_id = int(route.split("/")[-1])
    path = "/api/v1/content/" + str(item["id"])
    return key, route, device_id, path, item


def test_native_preview_delivery_cache_and_deletion(app, client):
    key, route, device, path, item = setup(client)
    folder = Path(app.config["MEDIA_FOLDER"])
    cached = folder / "rendered"
    preview_url = path + f"/preview?device_id={device}"
    crop = dict(x=90, y=100, width=1000, height=600, device_id=device)
    previews = {}
    for style in photo_frames.PROFILES:
        draft = client.post(preview_url, json=dict(crop, photo_profile=style))
        assert draft.status_code == 200 and draft.mimetype == "image/png"
        assert not cached.exists()
        assert client.get(path + f"/crop?device_id={device}").json["crop"] is None
        previews[style] = draft.data
    assert len(set(previews.values())) == 3
    assert client.put(path + "/crop", json=dict(crop, photo_profile="unknown")).status_code == 400
    assert client.post(preview_url, json={"width": -1}).status_code == 400
    assert client.put(path + "/crop", json=dict(crop, photo_profile="vivid")).status_code == 200
    final = client.get(preview_url).data
    assert final == previews["vivid"]
    with Image.open(BytesIO(final)) as img:
        assert (img.format, img.mode, img.size) == ("PNG", "P", (800, 480))
        assert img.getpalette()[:21] == photo_frames.INKS
        assert img.getextrema()[1] <= 6 and "transparency" not in img.info
    file, = cached.rglob("*.png")
    assert file.read_bytes() == final
    # Fresh process state, same volumes. A cache hit must not open the decoder.
    photo_frames._source_digest.cache_clear()
    client = create_app(config_overrides=dict(app.config)).test_client()
    connect(client, key, indexed_format=photo_frames.INDEXED_FORMAT)
    with patch.object(display_pipeline, "prepare_image_for_device", side_effect=AssertionError):
        assert client.post(path + "/send", json={"device_id": device}).status_code == 200
    assert confirm(client, key, offer(client, key)) == final
    confirmed = client.get(route + "/preview")
    assert confirmed.mimetype == "image/png" and confirmed.data == final
    file.write_bytes(b"corrupt")
    assert client.get(preview_url).data == file.read_bytes() == final
    assert client.put(path + "/crop", json=dict(crop, x=140)).json["crop"]["photo_profile"] == "vivid"
    moved = client.get(preview_url).data
    assert moved != final
    source_path = folder / item["filename"]
    Image.new("RGB", source().size, "white").save(source_path, "PNG")
    assert client.get(preview_url).data != moved
    assert client.delete(path).status_code == 200
    assert not list(cached.rglob("*.png"))


def test_portrait_has_identical_dots_after_hardware_rotation(client):
    key, route, device, path, _ = setup(client)
    assert client.patch(route, json={"orientation": "portrait"}).status_code == 200
    preview = client.get(path + f"/preview?device_id={device}")
    assert client.post(path + "/send", json={"device_id": device}).status_code == 200
    delivered = confirm(client, key, offer(client, key))
    upright = Image.open(BytesIO(preview.data))
    physical = Image.open(BytesIO(delivered))
    assert upright.size == (480, 800) and physical.size == (800, 480)
    assert physical.transpose(Image.Transpose.ROTATE_90).tobytes() == upright.tobytes()


def test_old_agent_or_different_controller_never_receives_indexed_frame(client):
    key, route, device, path, _ = setup(client)
    upload(client, route)
    assert confirm(client, key, offer(client, key)).startswith(photo_frames.PNG)
    assert client.post(path + "/send", json={"device_id": device}).status_code == 200
    pending = offer(client, key)
    connect(client, key)  # same resolution but without the explicit capability
    assert rpc(client, key, "need", id=pending["id"]).status_code == 409
    assert offer(client, key) is None
    for extra, size in [({}, (800, 480)), ({"indexed_format": "unknown"}, (800, 480)),
                        ({"indexed_format": photo_frames.INDEXED_FORMAT}, (640, 400))]:
        connect(client, key, resolution=list(size), **extra)
        assert client.post(path + "/send", json={"device_id": device}).status_code == 200
        data = confirm(client, key, offer(client, key))
        with Image.open(BytesIO(data)) as img:
            assert img.format == "JPEG" and img.size == size
            assert JpegImagePlugin.get_sampling(img) == 0
        assert client.get(route + "/preview").mimetype == "image/jpeg"


def test_icc_conversion_alpha_invalid_profile_and_heif_original(client, app):
    img = source()
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    img.info["icc_profile"] = profile
    with patch.object(ImageCms, "profileToProfile", wraps=ImageCms.profileToProfile) as convert:
        assert display_rgb(img).tobytes() == img.tobytes()
        convert.assert_called_once()
    img.info["icc_profile"] = b"broken"
    assert display_rgb(img).tobytes() == img.tobytes()
    transparent = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    assert display_rgb(transparent).getpixel((0, 0)) == (255, 255, 255)
    buf = BytesIO()
    source().save(buf, "HEIF", icc_profile=profile)
    data = buf.getvalue()
    item, = client.post("/api/v1/content/upload", data={"file": (BytesIO(data), "p.heic")}).json["items"]
    assert (Path(app.config["MEDIA_FOLDER"]) / item["filename"]).read_bytes() == data
    assert client.get(item["media_url"]).mimetype == "image/jpeg"


def test_upgrade_retains_existing_crop_and_sets_profile(app, client):
    _, _, device, path, _ = setup(client)
    crop = dict(x=20, y=30, width=1000, height=600, device_id=device)
    client.put(path + "/crop", json=crop)
    with app.app_context():
        db.session.execute(text("ALTER TABLE crop_configs DROP COLUMN photo_profile"))
        db.session.commit()
    upgraded = create_app(config_overrides=dict(app.config)).test_client()
    saved = upgraded.get(path + f"/crop?device_id={device}").json["crop"]
    assert saved["photo_profile"] == "enhanced"
    assert all(saved[k] == v for k, v in crop.items())
    assert len(list((Path(app.config["DATA_FOLDER"]) / "backups").glob("*.sqlite"))) == 1


def test_old_landscape_crop_is_not_stretched_in_portrait(tmp_path):
    photo = tmp_path / "wide.png"
    img = Image.new("RGB", (1000, 600), "red")
    img.paste("blue", (320, 0, 680, 600))
    img.save(photo)
    result = prepare_image_for_device(str(photo), "800x480", "portrait",
                                      dict(x=0, y=0, width=1000, height=600))
    assert result.getcolors() == [(800 * 480, (0, 0, 255))]
