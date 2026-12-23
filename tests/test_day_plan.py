"""Day edits, date precedence and actual scheduler delivery without a display."""

import pytest

from backend.extensions import db
from backend.models import ContentItem, ImmichAlbum, ImmichAsset, ScheduleRule
from backend.services import scheduler_service as scheduler
from backend.services.time_helpers import parse_iso_datetime


@pytest.fixture
def planner(app, client, sample_device, monkeypatch):
    with app.app_context():
        album = ImmichAlbum(name="Trips", tag_name="immich:Trips", immich_album_id="trip", asset_count=3)
        db.session.add(album)
        for i, n in enumerate((10, 2, 1, 4), 1):
            item = ContentItem(id=i, title=f"Photo {n}", filename=f"internal-{i}.jpg", kind="photo")
            db.session.add(item)
            if i < 4:
                db.session.add(ImmichAsset(album=album, immich_asset_id=f"asset{i}", content=item,
                                           original_filename=f"IMG_{n}.jpg"))
        db.session.commit()

    url = f"/api/v1/schedules/plan/{sample_device}"
    sent = []
    clock = parse_iso_datetime("2027-01-04T06:00")

    def tick(when):
        nonlocal clock
        clock = parse_iso_datetime(when)
        return scheduler.run_due_schedules(app)

    def send(item, *args, **kwargs):
        sent.append(item.title)

    monkeypatch.setattr(scheduler, "now_local", lambda: clock)
    monkeypatch.setattr("backend.api.day_plan.now_local", lambda: clock)
    monkeypatch.setattr(scheduler, "send_content_to_device", send)
    return url, tick, sent


ALBUM = dict(start="09:00", album="trip", minutes=180, order="numeric")
STILL = dict(start="18:00", content_id=4)


def test_one_day_replaces_weekly_and_restores_without_duplicate_sends(planner, client):
    url, tick, sent = planner
    assert client.put(url, json=dict(date="2027-01-04", slots=[STILL, ALBUM], weekdays=list(range(7)))).status_code == 200
    view = client.get(url + "?date=2027-01-04").get_json()
    plan = view["days"]["2027-01-04"]
    assert view["days"]["2027-01-05"] == plan
    assert view["days"]["2027-01-03"] is None
    assert [s["start"] for s in view["plans"][str(plan)]["slots"]] == ["09:00", "18:00"]
    assert client.put(url, json=dict(date="2027-01-05", slots=[STILL], previous=plan)).status_code == 200
    assert client.put(url, json=dict(date="2027-01-05", slots=[], previous=plan)).status_code == 409
    for at in ("09:00", "12:00", "15:00", "18:00"):
        assert tick("2027-01-04T" + at) == 1
    assert sent == ["Photo 1", "Photo 2", "Photo 10", "Photo 4"]
    assert tick("2027-01-05T09:00") == 0
    assert tick("2027-01-05T18:00") == 1
    assert tick("2027-01-06T09:00") == 1
    assert sent[-1] == "Photo 1"
    assert client.put(url, json=dict(date="2027-01-07", previous=plan, slots=[])).status_code == 200
    current = client.get(url + "?date=2027-01-07").get_json()["days"]["2027-01-07"]
    assert client.put(url, json=dict(date="2027-01-07", previous=current, restore=True)).status_code == 200
    assert tick("2027-01-07T09:00") == 1


def test_single_photo_from_an_album_shows_only_that_photo(planner, app, client):
    url, tick, sent = planner
    slots = [dict(start="10:00", content_id=2), dict(start="14:00", photo_ids=[3, 1], minutes=60, order="numeric"), STILL]
    assert client.put(url, json=dict(date="2027-01-04", slots=slots)).status_code == 200
    view = client.get(url + "?date=2027-01-04").get_json()
    plan = view["plans"][str(view["days"]["2027-01-04"])]
    assert [s["from_album"] for s in plan["slots"]] == ["Trips", None, None]
    # The read-only album name may be posted back with the rest of the day.
    assert client.put(url, json=dict(date="2027-01-04", previous=plan["id"], slots=plan["slots"])).status_code == 200
    for at in ("10:00", "14:00", "15:00", "18:00"):
        assert tick("2027-01-04T" + at) == 1
    assert sent == ["Photo 2", "Photo 1", "Photo 10", "Photo 4"]
    with app.app_context():
        db.session.scalar(db.select(ImmichAlbum)).enabled = False
        db.session.commit()
    view = client.get(url + "?date=2027-01-04").get_json()
    assert all(s["from_album"] is None for p in view["plans"].values() for s in p["slots"])


def test_shuffle_and_overnight_single_date_boundary(planner, client):
    url, tick, sent = planner
    slot = dict(ALBUM, order="shuffle", start="19:00")
    assert client.put(url, json=dict(date="2027-01-04", slots=[slot], weekdays=[0, 1, 2])).status_code == 200
    for when in ("04T19:00", "04T22:00", "05T01:00", "05T04:00"):
        assert tick("2027-01-" + when) == 1
    assert len(set(sent[:3])) == 3 and sent[2] != sent[3]
    assert client.put(url, json=dict(date="2027-01-07", slots=[slot])).status_code == 200
    assert tick("2027-01-07T01:00") == 0
    assert tick("2027-01-07T19:00") == 1
    assert tick("2027-01-07T22:00") == 1
    assert tick("2027-01-08T01:00") == 0
    runs = client.get("/api/v1/schedules/upcoming").get_json()["runs"]
    assert runs[0]["next_run_at"].startswith("2027-01-11T19:00")


def test_no_partial_edits_and_date_survives_repeat(planner, client):
    url, tick, sent = planner
    for slots in ([ALBUM, ALBUM], [dict(ALBUM, order="random")], [dict(ALBUM, minutes=0)],
                  [dict(ALBUM, album="missing")], [STILL, dict(content_id=101, start="15:00")]):
        assert client.put(url, json=dict(date="2027-01-04", slots=slots)).status_code == 400
    assert client.put(url, json=dict(date="2027-01-05", slots=[STILL])).status_code == 200
    assert client.put(url, json=dict(date="2027-01-04", slots=[ALBUM], weekdays=[1])).status_code == 200
    assert tick("2027-01-05T09:00") == 0
    assert tick("2027-01-05T18:00") == 1
    assert tick("2027-01-12T09:00") == 1
    assert sent == ["Photo 4", "Photo 1"]


def test_shuffle_retries_and_uses_current_album_members(planner, app, client, monkeypatch):
    url, tick, sent = planner
    slot = dict(ALBUM, order="shuffle")
    assert client.put(url, json=dict(date="2027-01-04", slots=[slot])).status_code == 200
    with monkeypatch.context() as patch:
        def offline(*args, **kwargs):
            raise RuntimeError("Display offline")

        patch.setattr(scheduler, "send_content_to_device", offline)
        assert tick("2027-01-04T09:00") == 1
        assert tick("2027-01-04T09:00:10") == 0
        with app.app_context():
            assert db.session.scalar(db.select(ScheduleRule)).shuffle_seen is None
    assert tick("2027-01-04T09:01") == 1
    with app.app_context():
        rule = db.session.scalar(db.select(ScheduleRule))
        assert rule.shuffle_seen == [rule.last_playlist_content_id]
        # A sync removes the other two photos and adds one new image.
        album = db.session.scalar(db.select(ImmichAlbum))
        db.session.execute(db.delete(ImmichAsset).where(ImmichAsset.content_id != rule.last_playlist_content_id))
        db.session.add(ImmichAsset(album=album, immich_asset_id="new", content_id=4, original_filename="4.jpg"))
        db.session.commit()
    assert tick("2027-01-04T12:00") == 1
    assert sent[1] == "Photo 4"
    assert tick("2027-01-04T15:00") == 1
    assert sent[2] == sent[0]


def test_clearing_repeated_days_keeps_other_days_and_exceptions(planner, client):
    url, tick, sent = planner
    assert client.put(url, json=dict(date="2027-01-04", slots=[STILL], weekdays=[0, 1])).status_code == 200
    view = client.get(url + "?date=2027-01-04").get_json()
    weekly = view["days"]["2027-01-04"]
    assert client.put(url, json=dict(date="2027-01-11", previous=weekly, slots=[ALBUM])).status_code == 200
    assert client.put(url, json=dict(date="2027-01-04", previous=weekly, slots=[], weekdays=[0])).status_code == 200
    assert tick("2027-01-04T18:00") == 0
    assert tick("2027-01-05T18:00") == 1
    assert tick("2027-01-11T09:00") == 1
    assert tick("2027-01-18T18:00") == 0
    assert sent == ["Photo 4", "Photo 1"]


def test_planner_upgrade_keeps_advanced_rules_and_blocks_overlap(planner, app, client, sample_device):
    from backend.app import create_app

    url, _, _ = planner
    block = dict(start="10:00", end="14:00", days=[0])
    assert client.post("/api/v1/schedules", json=dict(
        name="Existing", device_id=sample_device, content_id=4, rule_type="daily",
        next_run_at="2027-01-04T10:00", time_block=block,
    )).status_code == 201
    with app.app_context():
        # Simulate the layout of a pre-planner SQLite database.
        cols = ", ".join(c.name for c in ScheduleRule.__table__.columns
                         if c.name not in {"plan_id", "playlist_order", "shuffle_seen"})
        with db.engine.begin() as conn:
            conn.exec_driver_sql(f"CREATE TABLE legacy AS SELECT {cols} FROM schedule_rules")
            conn.exec_driver_sql("DROP TABLE schedule_rules")
            conn.exec_driver_sql("ALTER TABLE legacy RENAME TO schedule_rules")
            conn.exec_driver_sql("DROP TABLE schedule_plans")
    upgraded = create_app(config_overrides=dict(app.config)).test_client()
    old, = upgraded.get("/api/v1/schedules").json["schedules"]
    assert old["name"] == "Existing" and old["enabled"]
    assert upgraded.put(url, json=dict(date="2027-01-04", slots=[ALBUM])).status_code == 400
    assert upgraded.get(url + "?date=2027-01-04").json["days"]["2027-01-04"] is None


def test_advanced_blocks_allow_earlier_stills_but_protect_overnight_albums(planner, client, sample_device):
    url, _, _ = planner
    advanced = dict(name="Morning", device_id=sample_device, content_id=4, rule_type="daily",
                    next_run_at="2027-01-05T05:00", time_block=dict(start="05:00", end="06:00", days=[1]))
    assert client.post("/api/v1/schedules", json=advanced).status_code == 201
    assert client.put(url, json=dict(date="2027-01-05", slots=[dict(STILL, start="04:00")])).status_code == 200
    evening = dict(ALBUM, start="19:00")
    assert client.put(url, json=dict(date="2027-01-04", slots=[evening], weekdays=[0, 1])).status_code == 400
    assert client.put(url, json=dict(date="2027-01-04", slots=[evening], weekdays=[2, 3])).status_code == 200
    advanced["time_block"]["days"] = [3]
    assert client.post("/api/v1/schedules", json=advanced).status_code == 400


def test_swap_exchanges_only_the_two_sources_and_preserves_rotation(planner, client):
    url, tick, sent = planner
    morning = dict(start="07:00", content_id=1)
    weekly = client.put(url, json=dict(date="2027-01-04", slots=[morning, ALBUM, STILL],
                                       weekdays=list(range(7)))).json["plan_id"]
    assert tick("2027-01-04T07:00") == 1
    assert tick("2027-01-04T09:00") == 1
    base = dict(date="2027-01-04", previous=weekly)
    for pair in (["09:00"], ["09:00", "09:00"], ["08:00", "18:00"], [[], "18:00"]):
        assert client.put(url, json=dict(base, swap=pair)).status_code == 400
    swap = dict(base, swap=["18:00", "09:00"])
    changed = client.put(url, json=swap).json["plan_id"]
    assert client.put(url, json=swap).status_code == 409
    view = client.get(url + "?date=2027-01-04").json
    assert view["days"]["2027-01-05"] == weekly
    slots = view["plans"][str(changed)]["slots"]
    assert [(s["start"], s["content_id"]) for s in slots] == [("07:00", 1), ("09:00", 4), ("18:00", None)]
    assert (slots[2]["album"], slots[2]["minutes"], slots[2]["order"]) == ("trip", 180, "numeric")
    assert tick("2027-01-04T12:00") == 0
    assert tick("2027-01-04T18:00") == 1
    assert sent[-1] == "Photo 2"


def test_swapping_future_date_does_not_cancel_current_retry(planner, app, client, monkeypatch):
    url, tick, sent = planner
    plan = client.put(url, json=dict(date="2027-01-04", slots=[ALBUM, STILL],
                                     weekdays=list(range(7)))).json["plan_id"]
    with monkeypatch.context() as patch:
        def disconnected(*args, **kwargs):
            raise RuntimeError("Display offline")

        patch.setattr(scheduler, "send_content_to_device", disconnected)
        assert tick("2027-01-04T09:00") == 1
        assert tick("2027-01-04T09:00:20") == 0
    assert client.put(url, json=dict(date="2027-01-05", previous=plan, swap=["09:00", "18:00"])).status_code == 200
    assert tick("2027-01-04T09:00:31") == 1
    assert sent == ["Photo 1"]
