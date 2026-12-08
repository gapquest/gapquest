import sqlite3
from datetime import UTC, datetime

import httpx
import polars as pl
from gapquest_jobs.cli import main
from gapquest_jobs.inaturalist import fetch_grades, update_grades
from gapquest_jobs.reports import export_darwin_core, load_reports

COLS = (
    "id, created_at, quest_id, region, species_key, cx, cy, outcome, minutes, distance_m, "
    "on_site, client_id, inat_observation_id, inat_quality_grade, inat_checked_at"
)


def _db(path, rows):
    with sqlite3.connect(path) as db:
        db.execute(f"create table reports ({COLS})")
        db.executemany(f"insert into reports values ({', '.join('?' * 15)})", rows)
    return path


def _row(i, outcome="found", obs=None, grade=None):
    return (f"r{i}", "2026-06-01T10:00:00+00:00", "us-nj:1:2:7", "us-nj", 7, 1, 2,
            outcome, 20, 100, 1, "install-0001", obs, grade, None)  # fmt: skip


def _client(seen):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/observations"
        ids = [int(i) for i in request.url.params["id"].split(",")]
        seen.append(ids)
        grades = {11: "research", 12: "needs_id", 13: "casual"}  # 14 was deleted
        return httpx.Response(
            200,
            json={"results": [{"id": i, "quality_grade": grades[i]} for i in ids if i in grades]},
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_grades_batches_and_skips_missing():
    seen, pauses = [], []
    ids = list(range(1, 451)) + [11, 12]
    grades = fetch_grades(ids, client=_client(seen), sleep=pauses.append)
    assert grades == {11: "research", 12: "needs_id", 13: "casual"}
    assert [len(b) for b in seen] == [200, 200, 50] and len(pauses) == 2


def test_update_grades_skips_research_grade_and_stores_the_rest(tmp_path):
    rows = [_row(1, obs=11), _row(2, obs=12), _row(3, obs=14), _row(4, obs=15, grade="research")]
    rows += [_row(5)]  # not on iNaturalist
    db = _db(tmp_path / "r.sqlite", rows)
    asked = []

    def fetch(ids):
        asked.extend(ids)
        return fetch_grades(ids, client=_client([]))

    out = update_grades(db, fetch=fetch, now=datetime(2026, 12, 7, tzinfo=UTC))
    assert sorted(asked) == [11, 12, 14]  # 15 is already research grade
    assert out == {"checked": 3, "found": 2, "research": 1}
    with sqlite3.connect(db) as conn:
        got = dict(conn.execute("select id, inat_quality_grade from reports").fetchall())
    assert got == {"r1": "research", "r2": "needs_id", "r3": None, "r4": "research", "r5": None}


def test_update_grades_with_no_reports_file(tmp_path):
    assert update_grades(tmp_path / "none.sqlite")["checked"] == 0


def test_finds_on_inaturalist_are_left_out_of_darwin_core(tmp_path):
    db = _db(tmp_path / "r.sqlite", [_row(1, obs=11), _row(2), _row(3, "not_found")])
    reports = load_reports(db)
    assert reports["inat_observation_id"].to_list() == [11, None, None]
    quests = pl.DataFrame({"species_key": [7], "scientific_name": ["Sp seven"]})
    dwc = export_darwin_core(reports, quests, 40.0)
    assert sorted(dwc["occurrenceID"].to_list()) == ["gapquest:report:r2", "gapquest:report:r3"]


def test_inat_status_command(tmp_path, capsys, monkeypatch):
    db = _db(tmp_path / "r.sqlite", [_row(1, obs=11)])
    mock = _client([])
    monkeypatch.setattr("gapquest_jobs.inaturalist.httpx.Client", lambda **kw: mock)
    main(["inat-status", "--reports", str(db)])
    assert "1 research grade" in capsys.readouterr().out
