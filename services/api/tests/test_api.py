import json

import pytest
from fastapi.testclient import TestClient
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
def report_store(tmp_path):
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
