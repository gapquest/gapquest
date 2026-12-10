import math
from datetime import UTC, datetime, timedelta

import pytest
from gapquest_jobs.pilot import (
    bootstrap_ci,
    entropy,
    pilot_report,
    realized_bits,
    sign_test,
)

T0 = datetime(2027, 1, 10, 12, tzinfo=UTC)
INTERLEAVED = {"ranker-2027": "interleaved"}


def ev(client, event, quest, minutes=0, **kw):
    return {
        "client_id": client,
        "event": event,
        "quest_id": quest,
        "created_at": (T0 + timedelta(minutes=minutes)).isoformat(),
        **kw,
    }


def imp(client, quest, team, list_id, minutes=0, p=0.5, d=0.5, arms=INTERLEAVED):
    return ev(
        client,
        "impression",
        quest,
        minutes,
        ranker=team,
        list_id=list_id,
        arms=arms,
        p_present=p,
        p_detect=d,
    )


def test_realized_bits():
    assert realized_bits("found", 0.5, 0.5) == pytest.approx(1.0)
    # A miss at p=0.5, d=0.5 moves the belief to 1/3.
    assert realized_bits("not_found", 0.5, 0.5) == pytest.approx(1 - entropy(1 / 3))
    assert realized_bits("not_found", 0.8, 0.2) < 0  # a miss on a likely quest adds doubt


def test_sign_test_and_bootstrap():
    assert sign_test(0, 0) == 1.0
    assert sign_test(10, 0) == pytest.approx(2 / 2**10)
    assert sign_test(5, 5) == 1.0
    assert bootstrap_ci([1.0]) is None
    lo, hi = bootstrap_ci([0.5, 1.0, 1.5, 2.0])
    assert 0.5 <= lo < 1.25 < hi <= 2.0


def test_outcomes_are_credited_to_the_team_that_showed_the_quest():
    events = [
        imp("gq-a0000001", "us-nj:1:1:1", "voi", "L1"),
        imp("gq-a0000001", "us-nj:1:2:2", "weighted", "L1"),
        ev("gq-a0000001", "start", "us-nj:1:1:1", 1, list_id="L1", arms=INTERLEAVED),
        ev("gq-a0000001", "found", "us-nj:1:1:1", 30, arms=INTERLEAVED),
        ev("gq-a0000001", "not_found", "us-nj:1:2:2", 60, arms=INTERLEAVED),
        # Too late to credit: more than 7 days after the impression.
        imp("gq-b0000002", "us-nj:1:3:3", "voi", "L2"),
        ev("gq-b0000002", "found", "us-nj:1:3:3", 60 * 24 * 8, arms=INTERLEAVED),
        # Not interleaved (experiment off): never credited.
        imp("gq-c0000003", "us-nj:1:4:4", "voi", "L3", arms=None),
        ev("gq-c0000003", "found", "us-nj:1:4:4", 5),
        # Test and maintainer ids are left out.
        imp("smoketest-0001", "us-nj:1:1:1", "voi", "L4"),
        imp("gq-me0000001", "us-nj:1:1:1", "voi", "L5"),
        ev("gq-me0000001", "found", "us-nj:1:1:1", 5, arms=INTERLEAVED),
    ]
    r = pilot_report(events, exclude=["gq-me0000001"])
    rk = r["ranker-2027"]
    assert r["installs"] == 3
    assert rk["primary"]["installs_with_outcomes"] == 1
    expected = 1.0 - (1 - entropy(1 / 3))
    assert rk["primary"]["mean_difference"] == pytest.approx(expected, abs=1e-4)
    assert rk["primary"]["voi_ahead"] == 1 and rk["primary"]["weighted_ahead"] == 0
    assert rk["preference"] == {
        "lists_with_starts": 1,
        "voi_wins": 1,
        "weighted_wins": 0,
        "ties": 0,
        "sign_test_p": 1.0,
    }
    assert rk["teams"]["voi"]["finds"] == 1 and rk["teams"]["weighted"]["outcomes"] == 1
    assert rk["teams"]["voi"]["impressions"] == 2  # L1 and L2


def test_coordination_counts_spread_and_overlap_by_arm():
    on = {"coordination-2027": "on"}
    off = {"coordination-2027": "off"}
    events = [
        ev("gq-on000001", "start", "us-nj:1:1:10", 0, arms=on),
        ev("gq-on000002", "start", "us-nj:1:2:11", 1, arms=on),
        ev("gq-off00001", "start", "us-nj:1:1:10", 2, arms=off),
        ev("gq-off00002", "start", "us-nj:1:1:10", 3, arms=off),
    ]
    arms = pilot_report(events)["coordination-2027"]["arms"]
    assert arms["on"]["distinct_cells_per_100_starts"] == 100.0
    assert arms["on"]["share_on_quests_others_held"] == 0.0
    assert arms["off"]["distinct_cells_per_100_starts"] == 50.0
    assert arms["off"]["share_on_quests_others_held"] == 1.0


def test_empty_pilot_reports_nothing_without_failing():
    r = pilot_report([])
    assert r["ranker-2027"]["primary"]["mean_difference"] is None
    assert r["coordination-2027"]["arms"]["on"]["starts"] == 0
    assert not math.isnan(r["ranker-2027"]["preference"]["sign_test_p"])


def test_cli_reads_the_local_events_file(tmp_path, capsys):
    import json
    import sqlite3

    from gapquest_jobs.cli import main

    path = tmp_path / "reports.sqlite"
    with sqlite3.connect(path) as db:
        db.execute(
            "create table quest_events (id integer primary key, created_at text, client_id text, "
            "list_id text, event text, quest_id text, ranker text, arms text, p_present real, "
            "p_detect real)"
        )
        rows = [
            imp("gq-a0000001", "us-nj:1:1:1", "voi", "L1"),
            ev("gq-a0000001", "found", "us-nj:1:1:1", 30, arms=INTERLEAVED),
        ]
        for r in rows:
            db.execute(
                "insert into quest_events (created_at, client_id, list_id, event, quest_id, "
                "ranker, arms, p_present, p_detect) values (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    r["created_at"],
                    r["client_id"],
                    r.get("list_id"),
                    r["event"],
                    r["quest_id"],
                    r.get("ranker"),
                    json.dumps(r["arms"]),
                    r.get("p_present"),
                    r.get("p_detect"),
                ),
            )
    out = tmp_path / "pilot.json"
    main(["pilot-report", "--events", str(path), "--out", str(out)])
    report = json.loads(out.read_text())
    assert report["ranker-2027"]["primary"]["mean_difference"] == 1.0
    assert '"ranker-2027"' in capsys.readouterr().out


def test_db_size_needs_a_database(monkeypatch):
    from gapquest_jobs.cli import main

    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(SystemExit, match="needs DATABASE_URL"):
        main(["db-size"])
