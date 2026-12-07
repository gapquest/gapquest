import json

import pytest
from fastapi.testclient import TestClient
from gapquest_api.main import app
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


@pytest.fixture
def client(tmp_path):
    path = tmp_path / "quests.json"
    path.write_text(json.dumps(QUESTS))
    app.dependency_overrides[get_store] = lambda: JsonQuestStore(path)
    yield TestClient(app)
    app.dependency_overrides.clear()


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
