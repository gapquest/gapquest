"""The in-memory quest cache in front of Postgres, on made-up data (no database)."""

import threading
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from gapquest_api.events import SqliteEventStore, get_event_store
from gapquest_api.main import app
from gapquest_api.reports import SqliteReportStore, get_report_store
from gapquest_api.store import CachedQuestStore, CachedRegion, get_store

BOXES = {"aa-one": [10.0, 10.0, 11.0, 11.0], "bb-two": [20.0, 20.0, 21.0, 21.0]}


def _quests(slug, run_id, n=4):
    lat0, lon0 = BOXES[slug][1] + 0.5, BOXES[slug][0] + 0.5
    return [
        {
            "id": f"{slug}:{run_id}:{i}:{100 + i}",
            "region": slug,
            "species_key": 100 + i,
            "scientific_name": f"Sp {i}",
            "common_name": None,
            "taxon_group": "Birds",
            "lat": lat0 + 0.01 * i,
            "lon": lon0,
            "gap": 0.3 + 0.1 * i,
            "psi": 0.5,
            "p_find": 0.1 + 0.05 * i,
            "p_detect": 0.5,
            "info_gain": 0.3,
            "effort": 2.0,
            "region_records": 20,
            "points": 10 * (i + 1),
            "habitat_note": None,
        }
        for i in range(n)
    ]


class LiveRegion:
    """What PostgresRegion would be: a region read from the database per request."""

    def __init__(self, meta):
        self._meta = meta

    def meta(self):
        return self._meta


class FakeSource:
    """Stands in for PostgresQuestStore: the same methods, data held in a dict."""

    def __init__(self):
        self.runs = {"aa-one": 1, "bb-two": 2}
        self.counts = {"aa-one": 4, "bb-two": 4}
        self.fail = False
        self.calls: list[str] = []
        self.live_gets: list[str] = []

    def _check(self, name):
        self.calls.append(name)
        if self.fail:
            raise ConnectionError("database unreachable")

    def version(self):
        self._check("version")
        return tuple(sorted(self.runs.items()))

    def region_rows(self):
        self._check("region_rows")
        return [
            {
                "slug": slug,
                "name": slug.upper(),
                "west": BOXES[slug][0],
                "south": BOXES[slug][1],
                "east": BOXES[slug][2],
                "north": BOXES[slug][3],
                "generated_at": datetime(2026, 12, run_id % 28 + 1, tzinfo=UTC),
                "source": "test",
                "records_used": 10,
                "params": {},
                "model": None,
                "run_id": run_id,
            }
            for slug, run_id in sorted(self.runs.items())
        ]

    def region_quests(self, slug, run_id):
        self._check(f"quests:{slug}")
        return _quests(slug, run_id, self.counts[slug])

    def load_ranker(self, run_id):
        self._check("ranker")
        return None

    def live_region(self, meta, ranker):
        return LiveRegion(meta)

    def get(self, quest_id):
        self.live_gets.append(quest_id)
        return None


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def source():
    return FakeSource()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def cache(source, clock):
    return CachedQuestStore(source, check_seconds=300, retry_seconds=30, clock=clock)


def test_first_request_loads_every_region_then_serves_from_memory(cache, source):
    region = cache.pick(10.5, 10.5)
    assert isinstance(region, CachedRegion)
    assert region.meta()["region"]["slug"] == "aa-one" and region.meta()["run_id"] == 1
    assert len(region.near(10.5, 10.5, 25)) == 4
    assert [r["slug"] for r in cache.regions()] == ["aa-one", "bb-two"]
    assert cache.get("bb-two:2:1:101")["species_key"] == 101
    assert cache.get("bb-two:9:9:999") is None and cache.get("zz-none:1:1:1") is None
    loaded = list(source.calls)
    assert loaded.count("version") == 1 and "quests:aa-one" in loaded and "quests:bb-two" in loaded
    for _ in range(20):  # within the check interval: no database call at all
        cache.pick(20.5, 20.5)
    assert source.calls == loaded


def test_near_filters_in_memory(cache):
    region = cache.pick(10.5, 10.5)
    assert {q["id"] for q in region.near(10.5, 10.5, 2)} == {"aa-one:1:0:100", "aa-one:1:1:101"}
    assert region.near(10.9, 10.9, 1) == []


def test_a_new_nightly_run_is_picked_up_after_the_interval(cache, source, clock):
    first = cache.pick(10.5, 10.5)
    source.runs["aa-one"] = 3  # the nightly job loaded a new snapshot
    source.counts["aa-one"] = 6
    clock.now += 299
    assert cache.pick(10.5, 10.5) is first  # not checked yet: the old copy
    clock.now += 2
    source.calls.clear()
    fresh = cache.pick(10.5, 10.5)
    assert fresh.meta()["run_id"] == 3 and len(fresh) == 6
    # Only the region whose run changed is read again.
    assert "quests:aa-one" in source.calls and "quests:bb-two" not in source.calls
    assert cache.get("aa-one:1:0:100") is None and cache.get("aa-one:3:5:105")


def test_an_unchanged_marker_costs_one_small_query(cache, source, clock):
    cache.pick(10.5, 10.5)
    source.calls.clear()
    clock.now += 301
    cache.pick(10.5, 10.5)
    assert source.calls == ["version"]


def test_invalidate_checks_on_the_next_request(cache, source):
    cache.pick(10.5, 10.5)
    source.runs["bb-two"] = 4
    cache.invalidate()
    assert cache.pick(20.5, 20.5).meta()["run_id"] == 4


def test_stale_copy_keeps_serving_when_the_database_fails(cache, source, clock, caplog):
    first = cache.pick(10.5, 10.5)
    source.fail = True
    clock.now += 301
    assert cache.pick(10.5, 10.5) is first
    assert "still serving" in caplog.text
    # Retried after retry_seconds, not on every request.
    source.calls.clear()
    clock.now += 10
    cache.pick(10.5, 10.5)
    assert source.calls == []
    clock.now += 25
    source.fail = False
    source.runs["aa-one"] = 7
    assert cache.pick(10.5, 10.5).meta()["run_id"] == 7


def test_failure_halfway_through_a_reload_keeps_the_whole_old_copy(cache, source, clock):
    cache.pick(10.5, 10.5)
    source.runs = {"aa-one": 5, "bb-two": 6}
    original = source.region_quests

    def broken(slug, run_id):
        if slug == "bb-two":
            raise RuntimeError("bb-two: quests changed while reading run 6")
        return original(slug, run_id)

    source.region_quests = broken
    clock.now += 301
    assert {r.meta()["run_id"] for r in (cache.pick(10.5, 10.5), cache.pick(20.5, 20.5))} == {1, 2}


def test_first_load_failure_is_an_error_not_an_empty_list(cache, source):
    source.fail = True
    with pytest.raises(ConnectionError):
        cache.pick(10.5, 10.5)
    source.fail = False
    assert cache.pick(10.5, 10.5).meta()["run_id"] == 1


def test_no_regions_is_a_lookup_error(cache, source):
    source.runs = {}
    with pytest.raises(LookupError):
        cache.pick(10.5, 10.5)


def test_a_region_too_big_to_copy_is_served_live(source, clock):
    source.counts["bb-two"] = 10
    cache = CachedQuestStore(source, max_quests=5, clock=clock)
    assert isinstance(cache.pick(10.5, 10.5), CachedRegion)
    assert isinstance(cache.pick(20.5, 20.5), LiveRegion)
    cache.get("bb-two:2:1:101")
    assert source.live_gets == ["bb-two:2:1:101"]


def test_only_one_request_checks_while_the_others_serve_the_old_copy(cache, source, clock):
    first = cache.pick(10.5, 10.5)
    started, release = threading.Event(), threading.Event()
    version = source.version

    def slow_version():
        started.set()
        release.wait(5)
        return version()

    source.version = slow_version
    source.runs["aa-one"] = 8
    clock.now += 301
    checker = threading.Thread(target=cache.pick, args=(10.5, 10.5))
    checker.start()
    assert started.wait(5)
    assert cache.pick(10.5, 10.5) is first  # does not wait for the check
    release.set()
    checker.join(5)
    assert cache.pick(10.5, 10.5).meta()["run_id"] == 8


def test_api_serves_quests_from_the_cache(cache, source, tmp_path):
    reports = SqliteReportStore(tmp_path / "reports.sqlite")
    app.dependency_overrides[get_store] = lambda: cache
    app.dependency_overrides[get_report_store] = lambda: reports
    app.dependency_overrides[get_event_store] = lambda: SqliteEventStore(tmp_path / "e.sqlite")
    try:
        client = TestClient(app)
        listed = client.get("/v1/quests", params={"lat": 10.5, "lon": 10.5}).json()
        assert listed["region"]["slug"] == "aa-one" and listed["count"] == 4
        assert all(q["why"] for q in listed["quests"])
        top = listed["quests"][0]
        # Reports stay live: a find drops the quest at once, cache or not.
        found = {
            "quest_id": top["id"],
            "outcome": "found",
            "minutes": 10,
            "lat": top["lat"],
            "lon": top["lon"],
            "client_id": "cache-test-1",
        }
        assert client.post("/v1/reports", json=found).status_code == 201
        again = client.get("/v1/quests", params={"lat": 10.5, "lon": 10.5}).json()
        assert top["id"] not in {q["id"] for q in again["quests"]}
        assert client.get(f"/v1/quests/{top['id']}").json()["id"] == top["id"]
    finally:
        app.dependency_overrides.clear()


def test_get_store_uses_the_cache_unless_turned_off(monkeypatch):
    import gapquest_api.store as store_module

    monkeypatch.setenv("DATABASE_URL", "postgresql://user@localhost:1/none")
    monkeypatch.setattr(store_module, "get_pool", lambda url: object())
    get_store.cache_clear()
    try:
        assert isinstance(get_store(), CachedQuestStore)
        get_store.cache_clear()
        monkeypatch.setenv("GAPQUEST_QUEST_CACHE_SECONDS", "0")
        assert isinstance(get_store(), store_module.PostgresQuestStore)
    finally:
        get_store.cache_clear()
