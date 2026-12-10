import json
from collections import Counter

import pytest
from fastapi.testclient import TestClient
from gapquest_api.events import SqliteEventStore, get_event_store
from gapquest_api.experiments import EXPERIMENTS, Experiment, active, arms_for, split_arm
from gapquest_api.main import app, get_experiments
from gapquest_api.reports import SqliteReportStore, get_report_store
from gapquest_api.store import JsonQuestStore, get_store
from test_api import QUESTS

HERE = {"lat": 40.0, "lon": -74.5}


@pytest.fixture
def events(tmp_path):
    store = SqliteEventStore(tmp_path / "events.sqlite")
    yield store
    app.dependency_overrides.clear()


def make_client(tmp_path, events, experiments, p_find=True):
    data = json.loads(json.dumps(QUESTS))
    for i, q in enumerate(data["quests"]):
        if p_find:
            q["p_find"] = 0.02 + 0.05 * i
            q["p_detect"] = 0.4
    path = tmp_path / "quests.json"
    path.write_text(json.dumps(data))
    app.dependency_overrides[get_store] = lambda: JsonQuestStore(path)
    app.dependency_overrides[get_report_store] = lambda: SqliteReportStore(tmp_path / "r.sqlite")
    app.dependency_overrides[get_event_store] = lambda: events
    app.dependency_overrides[get_experiments] = lambda: experiments
    return TestClient(app)


def ranker_experiment():
    return [EXPERIMENTS["ranker-2027"]]


def test_active_reads_the_environment_and_ignores_unknown_names():
    assert active("") == []
    assert [e.name for e in active(" ranker-2027 , nope")] == ["ranker-2027"]


def test_split_arm_is_stable_and_roughly_even():
    exp = Experiment("demo", "split", ("off", "on"), "N4")
    assert split_arm(exp, "gq-abc12345") == split_arm(exp, "gq-abc12345")
    counts = Counter(split_arm(exp, f"gq-install{i:05d}") for i in range(2000))
    assert set(counts) == {"off", "on"} and 900 < counts["on"] < 1100
    assert arms_for("gq-abc12345", [exp, EXPERIMENTS["ranker-2027"]]) == {
        "demo": split_arm(exp, "gq-abc12345"),
        "ranker-2027": "interleaved",
    }


def test_interleaved_list_mixes_both_rankers_and_logs_each_team(tmp_path, events):
    c = make_client(tmp_path, events, ranker_experiment())
    body = c.get("/v1/quests", params={**HERE, "client_id": "gq-abc12345"}).json()
    assert body["ranker"] == "interleaved"
    teams = [q["team"] for q in body["quests"]]
    assert set(teams) == {"voi", "weighted"}
    assert len({q["id"] for q in body["quests"]}) == body["count"] == 5
    assert all(q["why"] for q in body["quests"])  # every quest stays explainable
    logged = events.all()
    assert [e["ranker"] for e in logged] == teams
    assert all(e["arms"] == {"ranker-2027": "interleaved"} for e in logged)
    # What the VOI model believed is kept for every quest, whichever team picked it.
    assert all(e["info_gain"] is not None and e["p_present"] is not None for e in logged)
    assert {e["p_detect"] for e in logged} == {0.4}
    assert all(e["distance_km"] >= 0 for e in logged)


def test_later_events_carry_the_arms(tmp_path, events):
    c = make_client(tmp_path, events, ranker_experiment())
    body = c.get("/v1/quests", params={**HERE, "client_id": "gq-abc12345"}).json()
    quest = body["quests"][0]["id"]
    c.post(
        "/v1/events",
        json={
            "client_id": "gq-abc12345",
            "events": [{"event": "open", "quest_id": quest, "list_id": body["list_id"]}],
        },
    )
    c.post(
        "/v1/reports",
        json={
            "quest_id": quest,
            "outcome": "not_found",
            "minutes": 20,
            "lat": body["quests"][0]["lat"],
            "lon": body["quests"][0]["lon"],
            "client_id": "gq-abc12345",
        },
    )
    later = [e for e in events.all() if e["event"] != "impression"]
    assert [e["event"] for e in later] == ["open", "not_found"]
    assert all(e["arms"] == {"ranker-2027": "interleaved"} for e in later)


def test_no_interleaving_without_client_id_or_with_a_chosen_ranker(tmp_path, events):
    c = make_client(tmp_path, events, ranker_experiment())
    assert c.get("/v1/quests", params=HERE).json()["ranker"] == "voi"
    chosen = c.get("/v1/quests", params={**HERE, "client_id": "gq-abc12345", "ranker": "voi"})
    assert chosen.json()["ranker"] == "voi"
    assert all(q["team"] is None for q in chosen.json()["quests"])


def test_no_interleaving_when_experiment_is_off_or_snapshot_lacks_p_find(tmp_path, events):
    off = make_client(tmp_path, events, [])
    body = off.get("/v1/quests", params={**HERE, "client_id": "gq-abc12345"}).json()
    assert body["ranker"] == "voi"
    assert all(e["arms"] is None for e in events.all())
    old = make_client(tmp_path, events, ranker_experiment(), p_find=False)
    body = old.get("/v1/quests", params={**HERE, "client_id": "gq-abc12345"}).json()
    assert body["ranker"] == "weighted"


def test_same_list_id_rebuilds_the_same_interleaving(tmp_path, events):
    from gapquest_api.experiments import list_rng
    from gapquest_ml import team_draft

    lists = {"voi": [{"id": i} for i in range(6)], "weighted": [{"id": i} for i in (5, 4, 3)]}
    assert team_draft(lists, 6, list_rng("abc")) == team_draft(lists, 6, list_rng("abc"))


def test_old_events_file_gains_the_new_columns(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    with sqlite3.connect(path) as db:
        db.execute(
            "create table quest_events (id integer primary key autoincrement, created_at text "
            "not null, client_id text not null, list_id text, event text not null, quest_id "
            "text not null, region text, rank integer, ranker text, score real)"
        )
    store = SqliteEventStore(path)
    store.add_many(
        [{"client_id": "gq-abc12345", "event": "open", "quest_id": "q", "arms": {"x": "on"}}]
    )
    assert store.all()[0]["arms"] == {"x": "on"}


def install_in(arm: str) -> str:
    exp = EXPERIMENTS["coordination-2027"]
    return next(f"gq-test{i:05d}" for i in range(1000) if split_arm(exp, f"gq-test{i:05d}") == arm)


def start(c, client_id, quest_id):
    c.post(
        "/v1/events",
        json={"client_id": client_id, "events": [{"event": "start", "quest_id": quest_id}]},
    )


def test_holders_count_other_installs_until_they_report(tmp_path, events):
    c = make_client(tmp_path, events, [])
    quest = "us-nj:1:4:4"
    start(c, "gq-other00001", quest)
    start(c, "gq-other00002", quest)
    start(c, "gq-other00002", quest)  # the same install twice counts once
    start(c, "gq-me00000001", quest)  # your own hold never counts against you
    assert events.holders([quest, "us-nj:1:0:0"], exclude="gq-me00000001") == {quest: 2}
    c.post(
        "/v1/reports",
        json={
            "quest_id": quest,
            "outcome": "not_found",
            "minutes": 15,
            "lat": 40.04,
            "lon": -74.5,
            "client_id": "gq-other00001",
        },
    )
    assert events.holders([quest], exclude="gq-me00000001") == {quest: 1}
    assert events.holders([], exclude="gq-me00000001") == {}


def test_coordination_on_discounts_held_quests_and_off_does_not(tmp_path, events):
    exps = [EXPERIMENTS["coordination-2027"]]
    c = make_client(tmp_path, events, exps)
    on, off = install_in("on"), install_in("off")
    before = c.get("/v1/quests", params={**HERE, "client_id": on}).json()["quests"]
    top = before[0]["id"]
    for i in range(3):
        start(c, f"gq-crowd{i:05d}", top)
    after_on = c.get("/v1/quests", params={**HERE, "client_id": on}).json()["quests"]
    held = next(q for q in after_on if q["id"] == top)
    assert held["holders"] == 3
    assert held["score"] < before[0]["score"]
    assert after_on[0]["id"] != top
    after_off = c.get("/v1/quests", params={**HERE, "client_id": off}).json()["quests"]
    assert after_off[0]["id"] == top and after_off[0]["holders"] is None
    logged = {e["client_id"]: e["arms"] for e in events.all() if e["event"] == "impression"}
    assert logged[on] == {"coordination-2027": "on"}
    assert logged[off] == {"coordination-2027": "off"}


def test_people_not_taking_part_leave_no_events(tmp_path, events):
    c = make_client(tmp_path, events, [])
    quest = "us-nj:1:4:4"
    report = {
        "quest_id": quest,
        "outcome": "found",
        "minutes": 15,
        "lat": 40.04,
        "lon": -74.5,
        "client_id": "gq-launch00001",
        "research": False,
    }
    r = c.post("/v1/reports", json=report)
    assert r.status_code == 201 and r.json()["counted"]  # the report itself still counts
    link = c.post(
        f"/v1/reports/{r.json()['id']}/observation",
        json={"client_id": "gq-launch00001", "inat_observation_id": 4242, "research": False},
    )
    assert link.status_code == 200
    assert events.all() == []
