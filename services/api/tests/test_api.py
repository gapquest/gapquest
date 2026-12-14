import json

import pytest
from fastapi.testclient import TestClient
from gapquest_api.events import SqliteEventStore, get_event_store
from gapquest_api.main import app
from gapquest_api.reports import SqliteReportStore, get_report_store
from gapquest_api.store import JsonQuestStore, get_store

QUESTS = {
    "region": {"slug": "us-nj", "name": "New Jersey, USA", "bbox": [-75.56, 38.93, -73.89, 41.36]},
    "generated_at": "2026-12-07T00:00:00+00:00",
    "source": "test",
    "records_used": 10,
    "params": {},
    "quests": [
        {
            "id": f"us-nj:1:{i}:{i}",
            "region": "us-nj",
            "species_key": i,
            "scientific_name": f"Sp {i}",
            "common_name": None,
            "taxon_group": "Birds",
            "lat": 40.0 + i * 0.01,
            "lon": -74.5,
            "gap": 0.2 + i * 0.1,
            "psi": 0.5,
            "effort": 2.0,
            "region_records": 40,
            "points": 50,
        }
        for i in range(5)
    ],
}


@pytest.fixture(autouse=True)
def event_store(tmp_path):
    """Every test gets its own empty events table (it survives overrides.clear())."""
    store = SqliteEventStore(tmp_path / "events.sqlite")
    app.dependency_overrides[get_event_store] = lambda: store
    yield store
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def report_store(tmp_path, event_store):
    """Every test gets its own empty reports database."""
    store = SqliteReportStore(tmp_path / "reports.sqlite")
    app.dependency_overrides[get_report_store] = lambda: store
    yield store
    app.dependency_overrides.clear()


@pytest.fixture
def client(tmp_path, report_store):
    path = tmp_path / "quests.json"
    path.write_text(json.dumps(QUESTS))
    app.dependency_overrides[get_store] = lambda: JsonQuestStore(path)
    yield TestClient(app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_list_quests_ranked(client):
    body = client.get("/v1/quests", params={"lat": 40.0, "lon": -74.5, "limit": 3}).json()
    assert body["count"] == 3
    scores = [q["score"] for q in body["quests"]]
    assert scores == sorted(scores, reverse=True)
    assert body["quests"][0]["gbif_url"].startswith("https://www.gbif.org/species/")


def test_radius_excludes_far(client):
    body = client.get("/v1/quests", params={"lat": 35.0, "lon": -80.0}).json()
    assert body["count"] == 0


def test_validation(client):
    assert client.get("/v1/quests", params={"lat": 100, "lon": 0}).status_code == 422


def test_get_quest(client):
    assert client.get("/v1/quests/us-nj:1:2:2").json()["species_key"] == 2
    assert client.get("/v1/quests/nope").status_code == 404


def test_voi_ranker_is_default_when_snapshot_has_p_find(tmp_path):
    data = json.loads(json.dumps(QUESTS))
    for i, q in enumerate(data["quests"]):
        q["p_find"] = 0.02 + 0.05 * i
        q["info_gain"] = 0.1
    path = tmp_path / "quests.json"
    path.write_text(json.dumps(data))
    app.dependency_overrides[get_store] = lambda: JsonQuestStore(path)
    app.dependency_overrides[get_report_store] = lambda: SqliteReportStore(tmp_path / "r.sqlite")
    c = TestClient(app)
    voi = c.get("/v1/quests", params={"lat": 40.0, "lon": -74.5}).json()
    assert voi["ranker"] == "voi"
    assert all("info_gain" in q and q["p_find"] is not None for q in voi["quests"])
    weighted = c.get("/v1/quests", params={"lat": 40.0, "lon": -74.5, "ranker": "weighted"})
    assert weighted.json()["ranker"] == "weighted"
    app.dependency_overrides.clear()


def test_falls_back_to_weighted_without_p_find(client):
    body = client.get("/v1/quests", params={"lat": 40.0, "lon": -74.5}).json()
    assert body["ranker"] == "weighted" and body["count"] > 0
    assert (
        client.get("/v1/quests", params={"lat": 40, "lon": -74.5, "ranker": "x"}).status_code == 422
    )


def _voi_client(tmp_path):
    data = json.loads(json.dumps(QUESTS))
    for i, q in enumerate(data["quests"]):
        q["p_find"] = 0.1 + 0.02 * i
        q["p_detect"] = 0.6
        q["info_gain"] = 0.3
    path = tmp_path / "voi.json"
    path.write_text(json.dumps(data))
    app.dependency_overrides[get_store] = lambda: JsonQuestStore(path)
    return TestClient(app)


def _report(c, quest, outcome, lat=None, lon=None, client_id="install-0001", minutes=20):
    body = {"quest_id": quest, "outcome": outcome, "minutes": minutes, "client_id": client_id}
    if lat is not None:
        body |= {"lat": lat, "lon": lon}
    return c.post("/v1/reports", json=body)


def test_on_site_miss_lowers_presence_and_shows_in_list(tmp_path, report_store):
    c = _voi_client(tmp_path)
    qid = "us-nj:1:2:2"  # at lat 40.02, lon -74.5
    r = _report(c, qid, "not_found", lat=40.021, lon=-74.501)
    assert r.status_code == 201
    out = r.json()
    assert out["on_site"] and out["counted"] and out["distance_m"] < 200
    assert out["p_present_after"] < out["p_present_before"]
    listed = {
        q["id"]: q for q in c.get("/v1/quests", params={"lat": 40.0, "lon": -74.5}).json()["quests"]
    }
    assert listed[qid]["misses"] == 1
    # The position is used for the check only; it is not stored.
    (row,) = report_store.all()
    assert "lat" not in row and "lon" not in row and row["distance_m"] < 200


def test_on_site_find_removes_the_quest(tmp_path):
    c = _voi_client(tmp_path)
    qid = "us-nj:1:3:3"
    assert _report(c, qid, "found", lat=40.03, lon=-74.5).json()["counted"]
    ids = [
        q["id"] for q in c.get("/v1/quests", params={"lat": 40.0, "lon": -74.5}).json()["quests"]
    ]
    assert qid not in ids


def test_off_site_report_is_saved_but_not_counted(tmp_path, report_store):
    c = _voi_client(tmp_path)
    out = _report(c, "us-nj:1:2:2", "not_found", lat=40.5, lon=-74.5).json()
    assert not out["on_site"] and not out["counted"]
    assert _report(c, "us-nj:1:4:4", "found", client_id="install-0002").json()["counted"] is False
    listed = c.get("/v1/quests", params={"lat": 40.0, "lon": -74.5}).json()["quests"]
    assert all(q["misses"] == 0 for q in listed) and len(listed) == 5
    assert len(report_store.all()) == 2


def test_report_validation_and_duplicates(tmp_path):
    c = _voi_client(tmp_path)
    assert _report(c, "nope", "found").status_code == 404
    assert _report(c, "us-nj:1:2:2", "maybe").status_code == 422
    assert _report(c, "us-nj:1:2:2", "found", minutes=0).status_code == 422
    assert _report(c, "us-nj:1:2:2", "found", client_id="bad id!").status_code == 422
    assert _report(c, "us-nj:1:2:2", "not_found").status_code == 201
    assert _report(c, "us-nj:1:2:2", "not_found").status_code == 409


def test_two_regions_each_served_where_the_person_is(tmp_path):
    from gapquest_api.store import load_store

    nj = json.loads(json.dumps(QUESTS))
    ma = json.loads(json.dumps(QUESTS))
    ma["region"] = {
        "slug": "us-ma",
        "name": "Massachusetts, USA",
        "bbox": [-73.51, 41.18, -69.86, 42.89],
    }
    for q in ma["quests"]:
        q["id"] = q["id"].replace("us-nj", "us-ma")
        q["region"] = "us-ma"
        q["lat"] += 2.3  # Boston area
        q["lon"] += 3.4
    for slug, payload in (("us-nj", nj), ("us-ma", ma)):
        (tmp_path / slug).mkdir()
        (tmp_path / slug / "quests.json").write_text(json.dumps(payload))
    store = load_store(tmp_path)
    app.dependency_overrides[get_store] = lambda: store
    c = TestClient(app)

    assert {r["slug"] for r in c.get("/v1/regions").json()} == {"us-nj", "us-ma"}
    boston = c.get("/v1/quests", params={"lat": 42.33, "lon": -71.1}).json()
    assert boston["region"]["slug"] == "us-ma" and boston["count"] > 0
    assert all(q["region"] == "us-ma" for q in boston["quests"])
    trenton = c.get("/v1/quests", params={"lat": 40.2, "lon": -74.5}).json()
    assert trenton["region"]["slug"] == "us-nj"
    # Outside both: the nearest region answers (here New Jersey for Philadelphia).
    assert (
        c.get("/v1/quests", params={"lat": 39.95, "lon": -75.9}).json()["region"]["slug"] == "us-nj"
    )
    assert c.get("/v1/quests/us-ma:1:2:2").json()["region"] == "us-ma"


def test_overlapping_boxes_go_to_the_nearest_centre(tmp_path):
    """Maryland's box covers south-west New Jersey; people there get New Jersey."""
    from gapquest_api.store import load_store

    nj = json.loads(json.dumps(QUESTS))
    md = json.loads(json.dumps(QUESTS))
    md["region"] = {
        "slug": "us-md",
        "name": "Maryland, USA",
        "bbox": [-79.49, 37.89, -75.05, 39.73],
    }
    for q in md["quests"]:
        q["id"] = q["id"].replace("us-nj", "us-md")
        q["region"] = "us-md"
        q["lat"] -= 0.7  # Baltimore area
        q["lon"] -= 2.1
    # Maryland's folder sorts first, so a first-match pick would answer with it.
    for slug, payload in (("a-us-md", md), ("b-us-nj", nj)):
        (tmp_path / slug).mkdir()
        (tmp_path / slug / "quests.json").write_text(json.dumps(payload))
    store = load_store(tmp_path)
    app.dependency_overrides[get_store] = lambda: store
    c = TestClient(app)

    salem_nj = c.get("/v1/quests", params={"lat": 39.57, "lon": -75.47}).json()
    assert salem_nj["region"]["slug"] == "us-nj"
    baltimore = c.get("/v1/quests", params={"lat": 39.29, "lon": -76.61}).json()
    assert baltimore["region"]["slug"] == "us-md" and baltimore["count"] > 0
    assert all(q["region"] == "us-md" for q in baltimore["quests"])


def test_list_with_client_id_logs_impressions_in_rank_order(client, event_store):
    r = client.get("/v1/quests", params={"lat": 40.0, "lon": -74.5, "client_id": "install-0001"})
    body = r.json()
    assert body["list_id"]
    logged = event_store.all()
    assert [e["quest_id"] for e in logged] == [q["id"] for q in body["quests"]]
    assert [e["rank"] for e in logged] == list(range(body["count"]))
    assert {e["event"] for e in logged} == {"impression"}
    assert {e["list_id"] for e in logged} == {body["list_id"]}
    # Without a client_id nothing is logged and there is no list id.
    plain = client.get("/v1/quests", params={"lat": 40.0, "lon": -74.5}).json()
    assert plain["list_id"] is None and len(event_store.all()) == len(logged)


def test_app_events_are_saved_and_checked(client, event_store):
    listed = client.get(
        "/v1/quests", params={"lat": 40.0, "lon": -74.5, "client_id": "install-0001"}
    ).json()
    quest = listed["quests"][0]["id"]
    ok = client.post(
        "/v1/events",
        json={
            "client_id": "install-0001",
            "events": [
                {"event": "open", "quest_id": quest, "list_id": listed["list_id"]},
                {"event": "start", "quest_id": quest},
            ],
        },
    )
    assert ok.status_code == 201 and ok.json() == {"saved": 2}
    app_events = [e for e in event_store.all() if e["event"] != "impression"]
    assert [(e["event"], e["list_id"]) for e in app_events] == [
        ("open", listed["list_id"]),
        ("start", None),
    ]
    # The app may not send impressions or outcomes, nor events for unknown quests.
    bad_type = {"client_id": "install-0001", "events": [{"event": "found", "quest_id": quest}]}
    assert client.post("/v1/events", json=bad_type).status_code == 422
    unknown = {
        "client_id": "install-0001",
        "events": [{"event": "open", "quest_id": "us-nj:9:9:9"}],
    }
    assert client.post("/v1/events", json=unknown).status_code == 404
    bad_id = {"client_id": "x", "events": [{"event": "open", "quest_id": quest}]}
    assert client.post("/v1/events", json=bad_id).status_code == 422


def test_on_site_report_is_logged_as_an_event(client, event_store):
    quest = QUESTS["quests"][0]
    r = _report(client, quest["id"], "not_found", lat=quest["lat"], lon=quest["lon"])
    assert r.status_code == 201
    assert [(e["event"], e["quest_id"]) for e in event_store.all()] == [("not_found", quest["id"])]
    # Off site: saved as a report, but not an event.
    other = QUESTS["quests"][1]
    _report(client, other["id"], "not_found", lat=10.0, lon=10.0, client_id="install-0002")
    assert len(event_store.all()) == 1


def _link(c, report_id, obs, client_id="install-0001"):
    body = {"client_id": client_id, "inat_observation_id": obs}
    return c.post(f"/v1/reports/{report_id}/observation", json=body)


def test_find_is_completed_with_its_inaturalist_observation(client, report_store, event_store):
    quest = client.get("/v1/quests", params={"lat": 40.0, "lon": -74.5}).json()["quests"][0]
    found = _report(client, quest["id"], "found", lat=quest["lat"], lon=quest["lon"]).json()

    r = _link(client, found["id"], 123456)
    assert r.status_code == 200
    assert r.json()["url"] == "https://www.inaturalist.org/observations/123456"
    assert report_store.get(found["id"])["inat_observation_id"] == 123456
    assert _link(client, found["id"], 123456).status_code == 200  # a retry is fine
    uploaded = [e for e in event_store.all() if e["event"] == "uploaded"]
    assert len(uploaded) == 1 and uploaded[0]["quest_id"] == quest["id"]

    # Another observation for the same find, or someone else's report: refused.
    assert _link(client, found["id"], 999).status_code == 409
    assert _link(client, found["id"], 123456, client_id="install-0002").status_code == 404
    assert _link(client, "no-such-report", 1).status_code == 404
    assert _link(client, found["id"], 0).status_code == 422

    # One observation completes one find only.
    other = client.get("/v1/quests", params={"lat": 40.0, "lon": -74.5}).json()["quests"][1]
    second = _report(client, other["id"], "found", client_id="install-0002").json()
    assert _link(client, second["id"], 123456, client_id="install-0002").status_code == 409


def test_only_a_find_can_be_completed(client):
    quest = client.get("/v1/quests", params={"lat": 40.0, "lon": -74.5}).json()["quests"][0]
    miss = _report(client, quest["id"], "not_found").json()
    assert _link(client, miss["id"], 5).status_code == 409


def test_old_reports_file_gains_the_inaturalist_columns(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as db:
        db.execute(
            "create table reports (id text primary key, created_at text, quest_id text,"
            " region text, outcome text, minutes integer, on_site integer, distance_m integer,"
            " client_id text)"
        )
        db.execute(
            "insert into reports values ('r1', '2026-01-01', 'us-nj:1:2:2', 'us-nj',"
            " 'found', 10, 1, 50, 'install-0001')"
        )
    store = SqliteReportStore(path)
    assert store.get("r1")["inat_observation_id"] is None
    store.link_observation("r1", 42)
    assert store.get("r1")["inat_observation_id"] == 42


# Learned ranker ------------------------------------------------------------


def _stump(feature: int, threshold: float, left: float, right: float) -> dict:
    """One LightGBM tree in Booster.dump_model() form: a single "<=" split."""
    return {
        "tree_index": 0,
        "tree_structure": {
            "split_feature": feature,
            "threshold": threshold,
            "decision_type": "<=",
            "default_left": True,
            "missing_type": "None",
            "left_child": {"leaf_value": left},
            "right_child": {"leaf_value": right},
        },
    }


def ranker_model(passed: bool = True) -> dict:
    """A hand-made model: the lower p_find, the higher the score (one point per
    threshold at or above it), so it orders quests by p_find ascending."""
    from gapquest_ml import FEATURES

    p_find = FEATURES.index("p_find")
    return {
        "format": "gapquest-ranker/1",
        "features": list(FEATURES),
        "lightgbm": {"tree_info": [_stump(p_find, t, 1.0, 0.0) for t in (0.05, 0.1, 0.15, 0.2)]},
        "trained": {"region": "us-nj"},
        "gate": {"passed": passed},
    }


def _learned_client(tmp_path, model=None):
    """A snapshot with p_find (0.02 .. 0.22), and `model` as ranker.json beside it."""
    data = json.loads(json.dumps(QUESTS))
    for i, q in enumerate(data["quests"]):
        q["p_find"] = 0.22 - 0.05 * i  # VOI likes high p_find; the model likes it low
        q["p_detect"] = 0.6
        q["info_gain"] = 0.3
    folder = tmp_path / "snap"
    folder.mkdir()
    (folder / "quests.json").write_text(json.dumps(data))
    if model is not None:
        text = model if isinstance(model, str) else json.dumps(model)
        (folder / "ranker.json").write_text(text)
    store = JsonQuestStore(folder / "quests.json")
    app.dependency_overrides[get_store] = lambda: store
    return TestClient(app)


AT = {"lat": 40.02, "lon": -74.5}
BY_P_FIND = [f"us-nj:1:{i}:{i}" for i in (4, 3, 2, 1, 0)]  # p_find ascending


def test_learned_ranker_is_default_when_it_passed_its_gate(tmp_path, event_store):
    c = _learned_client(tmp_path, ranker_model())
    body = c.get("/v1/quests", params={**AT, "client_id": "install-0001"}).json()
    assert body["ranker"] == "learned"
    assert [q["id"] for q in body["quests"]] == BY_P_FIND
    assert all(q["why"] in ("near", "taste", "value") for q in body["quests"])
    assert all(q["p_present"] is not None and q["info_gain"] for q in body["quests"])
    scores = [q["score"] for q in body["quests"]]
    assert scores == sorted(scores, reverse=True) and scores[0] == 1.0
    assert {e["ranker"] for e in event_store.all()} == {"learned"}
    # Asking for it by name gives the same; the formula is still there on request.
    assert c.get("/v1/quests", params={**AT, "ranker": "learned"}).json()["ranker"] == "learned"
    voi = c.get("/v1/quests", params={**AT, "ranker": "voi"}).json()
    assert voi["ranker"] == "voi" and [q["id"] for q in voi["quests"]] != BY_P_FIND
    weighted = c.get("/v1/quests", params={**AT, "ranker": "weighted"}).json()
    assert weighted["ranker"] == "weighted"
    assert all(q["why"] for r in (voi, weighted) for q in r["quests"])


@pytest.mark.parametrize(
    "model",
    [
        None,  # no ranker.json
        "failed gate",
        {**ranker_model(), "format": "something-else/1"},
        {**ranker_model(), "features": ["p_find"]},
        {**ranker_model(), "lightgbm": {}},
        "{not json",
    ],
    ids=["missing", "failed-gate", "format", "features", "no-trees", "not-json"],
)
def test_without_a_usable_model_learned_falls_back_to_voi(tmp_path, event_store, model):
    if model == "failed gate":
        model = ranker_model(passed=False)
    c = _learned_client(tmp_path, model)
    for params in (AT, {**AT, "ranker": "learned"}):
        body = c.get("/v1/quests", params={**params, "client_id": "install-0001"}).json()
        assert body["ranker"] == "voi" and body["count"] == 5
        assert all(q["why"] for q in body["quests"])
    assert {e["ranker"] for e in event_store.all()} == {"voi"}


def test_learned_without_p_find_falls_back_to_weighted(tmp_path, client):
    (tmp_path / "ranker.json").write_text(json.dumps(ranker_model()))
    store = JsonQuestStore(tmp_path / "quests.json")  # QUESTS: no p_find
    assert store.ranker() is not None
    app.dependency_overrides[get_store] = lambda: store
    for params in (AT, {**AT, "ranker": "learned"}):
        assert client.get("/v1/quests", params=params).json()["ranker"] == "weighted"


def test_ranker_that_fails_while_ranking_falls_back_to_voi(tmp_path):
    model = ranker_model()
    # A split type the evaluator cannot read, on a branch the load check does not visit.
    model["lightgbm"]["tree_info"][0]["tree_structure"]["right_child"] = {
        "split_feature": 0,
        "threshold": 0.5,
        "decision_type": "==",
        "left_child": {"leaf_value": 0.0},
        "right_child": {"leaf_value": 0.0},
    }
    c = _learned_client(tmp_path, model)
    assert c.get("/v1/quests", params=AT).json()["ranker"] == "voi"
