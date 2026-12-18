"""End to end against Supabase Postgres + PostGIS (the local stack, not production).

    supabase start
    GAPQUEST_TEST_DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:54322/postgres \\
        uv run pytest -m postgres

Skipped unless GAPQUEST_TEST_DATABASE_URL is set. It loads and deletes data for a
made-up region (`zz-qa`), and refuses to run against anything but localhost.
"""

import json
import os
import uuid
from urllib.parse import urlparse

import pytest
from fastapi.testclient import TestClient
from gapquest_api.db import get_pool
from gapquest_api.events import PostgresEventStore, get_event_store
from gapquest_api.main import app
from gapquest_api.reports import PostgresReportStore, get_report_store
from gapquest_api.store import CachedQuestStore, PostgresQuestStore, get_store

URL = os.environ.get("GAPQUEST_TEST_DATABASE_URL")
pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not URL, reason="set GAPQUEST_TEST_DATABASE_URL to a local Supabase"),
]
SLUG = "zz-qa"
BBOX = [10.0, 10.0, 10.5, 10.5]


NOTE = "Good habitat: mostly forest, like most places it has been recorded"


def _snapshot(tmp_path, generated_at, n=6, far=True):
    quests = [
        {
            "id": f"{SLUG}:{i}:{i}:{100 + i}",
            "region": SLUG,
            "species_key": 100 + i,
            "scientific_name": f"Sp {i}",
            "common_name": f"Test {i}",
            "taxon_group": "Birds" if i % 2 else "Plants",
            "lat": 10.2 + 0.005 * i,
            "lon": 10.2,
            "gap": 0.2 + 0.05 * i,
            "psi": 0.5,
            "p_find": 0.05 + 0.02 * i,
            "p_detect": 0.5,
            "info_gain": 0.3,
            "effort": 2.0,
            "region_records": 30,
            "points": 10 + 10 * i,
            "habitat_note": None if i else NOTE,
        }
        for i in range(n)
    ]
    if far:  # 40 km north: outside a 25 km search
        quests.append({**quests[0], "id": f"{SLUG}:0:40:999", "species_key": 999, "lat": 10.56})
    payload = {
        "region": {"slug": SLUG, "name": "QA test region", "bbox": BBOX},
        "generated_at": generated_at,
        "source": "test",
        "records_used": 123,
        "params": {"cell_km": 1.0},
        "model": {"calibration": "centred"},
        "quests": quests,
    }
    folder = tmp_path / generated_at[:10]
    folder.mkdir()
    (folder / "quests.json").write_text(json.dumps(payload))
    return folder


def _cleanup(db):
    for table in ("quest_events", "search_reports", "quests", "cells"):
        db.execute(f"delete from public.{table} where region = %s", (SLUG,))
    db.execute("update public.regions set current_run = null where slug = %s", (SLUG,))
    db.execute("delete from public.runs where region = %s", (SLUG,))
    db.execute("delete from public.regions where slug = %s", (SLUG,))


@pytest.fixture(scope="module")
def pool():
    host = urlparse(URL).hostname
    if host not in ("127.0.0.1", "localhost", "::1"):
        pytest.skip(f"refusing to run destructive tests against {host}")
    p = get_pool(URL)
    with p.connection() as db:
        _cleanup(db)
    yield p
    with p.connection() as db:
        _cleanup(db)


@pytest.fixture
def loaded(tmp_path, pool):
    from gapquest_jobs.load import load_snapshot

    load_snapshot(_snapshot(tmp_path, "2026-12-01T00:00:00+00:00", far=False), URL)
    result = load_snapshot(_snapshot(tmp_path, "2026-12-08T00:00:00+00:00"), URL)
    yield result
    with pool.connection() as db:
        _cleanup(db)


@pytest.fixture
def client(pool, loaded):
    app.dependency_overrides[get_store] = lambda: PostgresQuestStore(pool)
    app.dependency_overrides[get_report_store] = lambda: PostgresReportStore(pool)
    app.dependency_overrides[get_event_store] = lambda: PostgresEventStore(pool)
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_load_replaces_the_snapshot_and_keeps_its_history(pool, loaded):
    with pool.connection() as db:
        runs = db.execute(
            "select id, generated_at, quests, model from public.runs where region = %s order by id",
            (SLUG,),
        ).fetchall()
        current = db.execute(
            "select current_run from public.regions where slug = %s", (SLUG,)
        ).fetchone()["current_run"]
        quests = db.execute(
            "select count(*) as n, min(run_id) as a, max(run_id) as b from public.quests "
            "where region = %s",
            (SLUG,),
        ).fetchone()
    assert [r["quests"] for r in runs] == [6, 7]
    assert current == runs[-1]["id"] == loaded.run_id
    assert quests["n"] == 7 and quests["a"] == quests["b"] == loaded.run_id
    assert runs[-1]["model"] == {"calibration": "centred"}

    from gapquest_jobs.validate import previous_record_count_db

    assert previous_record_count_db(URL, SLUG) == 123  # the nightly count check uses it


def test_store_finds_nearby_quests_with_postgis(pool, loaded):
    store = PostgresQuestStore(pool)
    assert {"slug": SLUG, "name": "QA test region", "bbox": BBOX} in store.regions()
    region = store.pick(10.2, 10.2)
    assert region.meta()["region"]["slug"] == SLUG
    assert region.meta()["generated_at"].startswith("2026-12-08")
    near = {q["id"] for q in region.near(10.2, 10.2, 25)}
    assert len(near) == 6 and f"{SLUG}:0:40:999" not in near
    q = store.get(f"{SLUG}:2:2:102")
    assert q["lat"] == pytest.approx(10.21) and q["lon"] == pytest.approx(10.2)
    assert q["p_find"] == pytest.approx(0.09)


def test_cached_store_matches_postgis_and_follows_a_new_load(tmp_path, pool, loaded):
    from gapquest_jobs.load import load_snapshot

    live = PostgresQuestStore(pool)
    cache = CachedQuestStore(live, check_seconds=3600)
    region = cache.pick(10.2, 10.2)
    assert region.meta() == live.pick(10.2, 10.2).meta()
    # PostGIS applies the exact radius, the cache a box: the ranker trims the box.
    assert {q["id"] for q in region.near(10.2, 10.2, 25)} == {
        q["id"] for q in live.pick(10.2, 10.2).near(10.2, 10.2, 25)
    }
    assert cache.get(f"{SLUG}:2:2:102") == live.get(f"{SLUG}:2:2:102")

    newer = load_snapshot(_snapshot(tmp_path, "2026-12-15T00:00:00+00:00", n=3, far=False), URL)
    assert cache.pick(10.2, 10.2).meta()["run_id"] == loaded.run_id  # not checked yet
    cache.invalidate()
    region = cache.pick(10.2, 10.2)
    assert region.meta()["run_id"] == newer.run_id and len(region.near(10.2, 10.2, 25)) == 3


def test_api_end_to_end_on_postgres(client, pool):
    listed = client.get(
        "/v1/quests", params={"lat": 10.2, "lon": 10.2, "client_id": "qa-install-1"}
    ).json()
    assert listed["region"]["slug"] == SLUG and listed["ranker"] == "voi"
    assert listed["count"] == 6 and listed["list_id"]
    top = listed["quests"][0]

    miss = {
        "quest_id": top["id"],
        "outcome": "not_found",
        "minutes": 20,
        "lat": top["lat"],
        "lon": top["lon"],
        "client_id": "qa-install-1",
    }
    r = client.post("/v1/reports", json=miss)
    assert r.status_code == 201 and r.json()["counted"]
    assert client.post("/v1/reports", json=miss).status_code == 409  # duplicate
    again = client.get("/v1/quests", params={"lat": 10.2, "lon": 10.2}).json()
    assert next(q for q in again["quests"] if q["id"] == top["id"])["misses"] == 1

    found = {**miss, "outcome": "found", "client_id": "qa-install-2"}
    assert client.post("/v1/reports", json=found).status_code == 201
    after = client.get("/v1/quests", params={"lat": 10.2, "lon": 10.2}).json()
    assert top["id"] not in {q["id"] for q in after["quests"]}

    opened = {
        "client_id": "qa-install-1",
        "events": [{"event": "open", "quest_id": top["id"], "list_id": listed["list_id"]}],
    }
    assert client.post("/v1/events", json=opened).status_code == 201

    with pool.connection() as db:
        events = db.execute(
            "select event, rank, list_id::text as list_id from public.quest_events "
            "where region = %s order by id",
            (SLUG,),
        ).fetchall()
    impressions = [e for e in events if e["event"] == "impression"]
    assert [e["rank"] for e in impressions] == list(range(6))
    assert {e["list_id"] for e in impressions} == {listed["list_id"]}
    assert [e["event"] for e in events if e["event"] != "impression"] == [
        "not_found",
        "found",
        "open",
    ]


def test_nightly_job_reads_reports_from_postgres(client):
    from gapquest_jobs.reports import load_reports

    q = client.get("/v1/quests", params={"lat": 10.2, "lon": 10.2}).json()["quests"][0]
    body = {"quest_id": q["id"], "outcome": "not_found", "minutes": 5, "client_id": "qa-install-3"}
    client.post("/v1/reports", json={**body, "lat": q["lat"], "lon": q["lon"]})
    reports = load_reports(URL).filter(region=SLUG)
    assert reports.height == 1
    assert reports.row(0, named=True)["on_site"] == 1


def test_row_level_security(pool, loaded):
    """Anyone may read quests; reports and events are private; each signed-in
    person reads and writes only their own favourites."""
    me, other = str(uuid.uuid4()), str(uuid.uuid4())
    with pool.connection() as db:
        for uid in (me, other):
            db.execute(
                "insert into auth.users (id, email, aud, role) "
                "values (%s, %s, 'authenticated', 'authenticated')",
                (uid, f"{uid[:8]}@example.org"),
            )
        try:
            with db.transaction():
                db.execute("set local role anon")
                assert (
                    db.execute(
                        "select count(*) as n from public.quests where region = %s", (SLUG,)
                    ).fetchone()["n"]
                    == 7
                )
                for table in ("search_reports", "quest_events"):
                    assert (
                        db.execute(f"select count(*) as n from public.{table}").fetchone()["n"] == 0
                    )
            with db.transaction():
                db.execute("set local role authenticated")
                db.execute(
                    "select set_config('request.jwt.claims', %s, true)",
                    (json.dumps({"sub": me, "role": "authenticated"}),),
                )
                db.execute(
                    "insert into public.user_preferences (user_id, favourite_groups) "
                    "values (%s, '{Birds,Fungi}')",
                    (me,),
                )
                rows = db.execute(
                    "select user_id::text as u from public.user_preferences"
                ).fetchall()
                assert [r["u"] for r in rows] == [me]
                with pytest.raises(Exception, match="row-level security"), db.transaction():
                    db.execute(
                        "insert into public.user_preferences (user_id) values (%s)", (other,)
                    )
        finally:
            db.execute("delete from auth.users where id = any(%s::uuid[])", ([me, other],))


def test_find_completed_with_inaturalist_on_postgres(client, pool):
    q = client.get("/v1/quests", params={"lat": 10.2, "lon": 10.2}).json()["quests"][0]
    body = {"quest_id": q["id"], "outcome": "found", "minutes": 5, "client_id": "qa-install-4"}
    found = client.post("/v1/reports", json={**body, "lat": q["lat"], "lon": q["lon"]}).json()
    link = {"client_id": "qa-install-4", "inat_observation_id": 987654321}
    assert client.post(f"/v1/reports/{found['id']}/observation", json=link).status_code == 200
    bad = client.post("/v1/reports/not-a-uuid/observation", json=link)
    assert bad.status_code == 404

    body2 = {**body, "client_id": "qa-install-5"}
    other = client.post("/v1/reports", json=body2).json()
    taken = {**link, "client_id": "qa-install-5"}
    assert client.post(f"/v1/reports/{other['id']}/observation", json=taken).status_code == 409

    with pool.connection() as db:
        row = db.execute(
            "select inat_observation_id from public.search_reports where id = %s",
            (found["id"],),
        ).fetchone()
        events = db.execute(
            "select event from public.quest_events where region = %s and event = 'uploaded'",
            (SLUG,),
        ).fetchall()
    assert row["inat_observation_id"] == 987654321 and len(events) == 1
    from gapquest_jobs.inaturalist import update_grades
    from gapquest_jobs.reports import load_reports

    update_grades(URL, fetch=lambda ids: {987654321: "research"} if 987654321 in ids else {})
    mine = load_reports(URL).filter(id=found["id"]).row(0, named=True)
    assert mine["inat_quality_grade"] == "research"


def test_habitat_note_is_loaded_and_served(client):
    body = client.get("/v1/quests", params={"lat": 10.2, "lon": 10.2, "ranker": "voi"}).json()
    notes = {q["species_key"]: q["habitat_note"] for q in body["quests"]}
    assert notes[100] == NOTE and all(notes[k] is None for k in notes if k != 100)


def test_learned_ranker_loaded_with_the_run_is_served(tmp_path, pool, client):
    """ranker.json in the snapshot goes into runs.ranker; the API serves it as `learned`
    and logs impressions under that name. Runs without one keep serving voi."""
    from gapquest_jobs.load import load_snapshot
    from test_api import ranker_model

    folder = _snapshot(tmp_path, "2026-12-09T00:00:00+00:00")
    (folder / "ranker.json").write_text(json.dumps(ranker_model()))
    result = load_snapshot(folder, URL)
    with pool.connection() as db:
        stored = db.execute(
            "select ranker from public.runs where id = %s", (result.run_id,)
        ).fetchone()["ranker"]
    assert stored["format"] == "gapquest-ranker/1" and stored["gate"]["passed"]

    listed = client.get(
        "/v1/quests", params={"lat": 10.2, "lon": 10.2, "client_id": "qa-install-6"}
    ).json()
    assert listed["ranker"] == "learned" and listed["count"] == 6
    # The model scores low p_find first (p_find rises with i). Quests with the same
    # model score keep the VOI formula's order among themselves.
    keys = [q["species_key"] for q in listed["quests"]]
    assert keys[0] == 100 and set(keys[1:3]) == {101, 102} and set(keys[3:]) == {103, 104, 105}
    assert all(q["why"] for q in listed["quests"])
    voi = client.get("/v1/quests", params={"lat": 10.2, "lon": 10.2, "ranker": "voi"}).json()
    assert voi["ranker"] == "voi"
    with pool.connection() as db:
        rankers = db.execute(
            "select distinct ranker from public.quest_events "
            "where region = %s and event = 'impression'",
            (SLUG,),
        ).fetchall()
    assert [r["ranker"] for r in rankers] == ["learned"]

    # A later run without a model: back to the formula.
    load_snapshot(_snapshot(tmp_path, "2026-12-10T00:00:00+00:00"), URL)
    assert client.get("/v1/quests", params={"lat": 10.2, "lon": 10.2}).json()["ranker"] == "voi"


def test_interleaved_list_logs_arms_and_beliefs_on_postgres(client, pool, loaded):
    from gapquest_api.experiments import EXPERIMENTS
    from gapquest_api.main import get_experiments

    app.dependency_overrides[get_experiments] = lambda: [EXPERIMENTS["ranker-2027"]]
    listed = client.get(
        "/v1/quests", params={"lat": 10.2, "lon": 10.2, "client_id": "qa-install-3"}
    ).json()
    assert listed["ranker"] == "interleaved"
    with pool.connection() as db:
        rows = db.execute(
            "select ranker, arms, p_present, p_detect, info_gain, distance_km, run_id "
            "from public.quest_events where list_id = %s order by rank",
            (listed["list_id"],),
        ).fetchall()
    assert [r["ranker"] for r in rows] == [q["team"] for q in listed["quests"]]
    assert all(r["arms"] == {"ranker-2027": "interleaved"} for r in rows)
    assert all(r["info_gain"] is not None and r["p_detect"] == 0.5 for r in rows)
    assert {r["run_id"] for r in rows} == {loaded.run_id}


def test_holders_on_postgres(client, pool):
    from gapquest_api.events import PostgresEventStore

    quest = f"{SLUG}:1:1:101"
    for install in ("qa-holder-1", "qa-holder-2", "qa-holder-2", "qa-me-0001"):
        body = {"client_id": install, "events": [{"event": "start", "quest_id": quest}]}
        assert client.post("/v1/events", json=body).status_code == 201
    store = PostgresEventStore(pool)
    assert store.holders([quest, f"{SLUG}:0:0:100"], exclude="qa-me-0001") == {quest: 2}
    assert store.holders([], exclude="qa-me-0001") == {}
