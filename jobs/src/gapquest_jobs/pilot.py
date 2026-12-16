"""The pilot's analysis, written before the pilot starts (docs/experiment-plan.md).

Input: the rows of `quest_events`. Output: one report with the primary result of
each experiment. Nothing here may be changed after the pilot starts without saying
so in the paper.

Experiment ranker-2027 (claim N1), team-draft interleaving of VOI and weighted:

* Each search outcome (`found`, `not_found`) is credited to the ranker that put the
  quest in front of the person: the team of their latest impression of that quest
  in an interleaved list, at most 7 days before the outcome.
* What the outcome taught is measured in bits, with the belief logged at the
  impression: a find removes all uncertainty (H(p)); a miss moves the belief to
  the posterior after a miss (H(p) - H(p')). A miss on a likely quest can add
  uncertainty, so a single outcome can count below zero.
* Primary result: per install, bits credited to VOI minus bits credited to
  weighted; its mean over installs with at least one credited outcome, a 95%
  bootstrap interval (resampling installs) and a two-sided sign test.
* Also reported: the usual interleaving preference (per list, which team got more
  `start`s), and per-team rates.

Experiment coordination-2027 (claim N4), exploratory: distinct cells and species
among `start`s per 100 starts, and how often a start was on a quest another
install had started in the 7 days before, by arm.

Only installs made by the app (ids starting "gq-") count; ids to leave out, such
as the maintainer's own, are passed in.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta
from statistics import mean
from typing import Any

RANKER_EXPERIMENT = "ranker-2027"
COORDINATION_EXPERIMENT = "coordination-2027"
TEAMS = ("voi", "weighted")
CREDIT_WINDOW = timedelta(days=7)
BOOTSTRAP = 10_000
SEED = 2027


def entropy(p: float) -> float:
    p = min(max(p, 0.0), 1.0)
    if p in (0.0, 1.0):
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def realized_bits(outcome: str, p_present: float, p_detect: float) -> float:
    """What one search outcome taught about whether the species is in the cell."""
    before = entropy(p_present)
    if outcome == "found":
        return before
    miss = 1 - p_present * p_detect
    after = 0.0 if miss <= 0 else p_present * (1 - p_detect) / miss
    return before - entropy(after)


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test p-value (ties left out)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def bootstrap_ci(values: list[float], n: int = BOOTSTRAP, seed: int = SEED) -> list[float] | None:
    """95% percentile interval of the mean, resampling the values."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(n))
    return [round(means[int(0.025 * n)], 4), round(means[int(0.975 * n) - 1], 4)]


def _time(v: Any) -> datetime:
    return v if isinstance(v, datetime) else datetime.fromisoformat(str(v))


def _arms(e: Mapping[str, Any]) -> dict[str, str]:
    a = e.get("arms")
    return (json.loads(a) if isinstance(a, str) else a) or {}


def _kept(events: Iterable[Mapping[str, Any]], exclude: set[str]) -> list[dict[str, Any]]:
    rows = [
        {**e, "t": _time(e["created_at"]), "arms": _arms(e)}
        for e in events
        if str(e["client_id"]).startswith("gq-") and e["client_id"] not in exclude
    ]
    return sorted(rows, key=lambda e: (e["t"], e.get("id") or 0))


def credited_outcomes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Search outcomes with the interleaved impression they are credited to."""
    shown: dict[tuple[str, str], dict[str, Any]] = {}
    out = []
    for e in rows:
        key = (e["client_id"], e["quest_id"])
        if e["event"] == "impression":
            if e["arms"].get(RANKER_EXPERIMENT) == "interleaved" and e.get("ranker") in TEAMS:
                shown[key] = e
            continue
        if e["event"] not in ("found", "not_found"):
            continue
        imp = shown.get(key)
        if imp is None or e["t"] - imp["t"] > CREDIT_WINDOW:
            continue
        if imp.get("p_present") is None or imp.get("p_detect") is None:
            continue
        bits = realized_bits(e["event"], float(imp["p_present"]), float(imp["p_detect"]))
        out.append(
            {
                "client_id": e["client_id"],
                "quest_id": e["quest_id"],
                "outcome": e["event"],
                "team": imp["ranker"],
                "list_id": imp.get("list_id"),
                "bits": bits,
            }
        )
    return out


def ranker_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    impressions = [
        e
        for e in rows
        if e["event"] == "impression"
        and e["arms"].get(RANKER_EXPERIMENT) == "interleaved"
        and e.get("ranker") in TEAMS
    ]
    team_of = {(e["list_id"], e["quest_id"]): e["ranker"] for e in impressions}
    outcomes = credited_outcomes(rows)

    per_install: dict[str, dict[str, float]] = defaultdict(lambda: dict.fromkeys(TEAMS, 0.0))
    for o in outcomes:
        per_install[o["client_id"]][o["team"]] += o["bits"]
    diffs = [b["voi"] - b["weighted"] for b in per_install.values()]

    # Interleaving preference: which team's quests got more "start"s in each list.
    starts: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(TEAMS, 0))
    for e in rows:
        if e["event"] == "start" and (e.get("list_id"), e["quest_id"]) in team_of:
            starts[e["list_id"]][team_of[(e["list_id"], e["quest_id"])]] += 1
    voi_wins = sum(1 for s in starts.values() if s["voi"] > s["weighted"])
    weighted_wins = sum(1 for s in starts.values() if s["weighted"] > s["voi"])

    def team_stats(team: str) -> dict[str, Any]:
        shown = sum(1 for e in impressions if e["ranker"] == team)
        mine = [o for o in outcomes if o["team"] == team]
        n_starts = sum(s[team] for s in starts.values())
        return {
            "impressions": shown,
            "starts": n_starts,
            "start_rate": round(n_starts / shown, 4) if shown else None,
            "outcomes": len(mine),
            "finds": sum(1 for o in mine if o["outcome"] == "found"),
            "find_rate": round(sum(o["outcome"] == "found" for o in mine) / len(mine), 4)
            if mine
            else None,
            "bits": round(sum(o["bits"] for o in mine), 4),
            "bits_per_outcome": round(mean(o["bits"] for o in mine), 4) if mine else None,
        }

    return {
        "installs": len({e["client_id"] for e in impressions}),
        "lists": len({e["list_id"] for e in impressions}),
        "primary": {
            "metric": "bits credited to VOI minus weighted, per install",
            "installs_with_outcomes": len(diffs),
            "mean_difference": round(mean(diffs), 4) if diffs else None,
            "ci95": bootstrap_ci(diffs),
            "voi_ahead": sum(d > 0 for d in diffs),
            "weighted_ahead": sum(d < 0 for d in diffs),
            "sign_test_p": round(
                sign_test(sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)), 4
            ),
        },
        "preference": {
            "lists_with_starts": len(starts),
            "voi_wins": voi_wins,
            "weighted_wins": weighted_wins,
            "ties": len(starts) - voi_wins - weighted_wins,
            "sign_test_p": round(sign_test(voi_wins, weighted_wins), 4),
        },
        "teams": {team: team_stats(team) for team in TEAMS},
    }


def _cell(quest_id: str) -> str:
    return quest_id.rsplit(":", 1)[0]


def coordination_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    starts = [e for e in rows if e["event"] == "start" and e["arms"].get(COORDINATION_EXPERIMENT)]
    last_start: dict[str, list[tuple[datetime, str]]] = defaultdict(list)
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in starts:
        held = any(
            cid != e["client_id"] and e["t"] - t <= timedelta(days=7)
            for t, cid in last_start[e["quest_id"]]
        )
        by_arm[e["arms"][COORDINATION_EXPERIMENT]].append({**e, "held": held})
        last_start[e["quest_id"]].append((e["t"], e["client_id"]))

    def arm_stats(arm: str) -> dict[str, Any]:
        s = by_arm.get(arm, [])
        n = len(s)
        per100 = (lambda k: round(100 * k / n, 2)) if n else (lambda k: None)
        return {
            "installs": len({e["client_id"] for e in s}),
            "starts": n,
            "distinct_cells_per_100_starts": per100(len({_cell(e["quest_id"]) for e in s})),
            "distinct_species_per_100_starts": per100(
                len({e["quest_id"].rsplit(":", 1)[1] for e in s})
            ),
            "share_on_quests_others_held": round(sum(e["held"] for e in s) / n, 4) if n else None,
        }

    return {"exploratory": True, "arms": {arm: arm_stats(arm) for arm in ("off", "on")}}


def pilot_report(
    events: Iterable[Mapping[str, Any]], exclude: Iterable[str] = ()
) -> dict[str, Any]:
    rows = _kept(events, set(exclude))
    return {
        "events": len(rows),
        "installs": len({e["client_id"] for e in rows}),
        RANKER_EXPERIMENT: ranker_report(rows),
        COORDINATION_EXPERIMENT: coordination_report(rows),
    }


def read_events(source: str) -> list[dict[str, Any]]:
    """All quest events, from Supabase Postgres (a postgresql:// URL) or the API's
    local SQLite file."""
    sql = (
        "select id, created_at, client_id, list_id, event, quest_id, ranker, arms, "
        "p_present, p_detect from {table} order by id"
    )
    if source.startswith(("postgres://", "postgresql://")):
        import psycopg
        from psycopg.rows import dict_row

        with psycopg.connect(source, prepare_threshold=None, row_factory=dict_row) as db:
            rows = db.execute(sql.format(table="public.quest_events")).fetchall()
        return [{**r, "list_id": str(r["list_id"]) if r["list_id"] else None} for r in rows]
    import sqlite3

    with sqlite3.connect(source) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute(sql.format(table="quest_events"))]


def database_size_mb(url: str) -> float:
    """Size of every database on the Postgres server (the app's and MLflow's), in
    MB: they share the plan's limit."""
    import psycopg

    with psycopg.connect(url, prepare_threshold=None) as db:
        (size,) = db.execute(
            "select sum(pg_database_size(datname)) from pg_database where not datistemplate"
        ).fetchone()
    return size / 1024**2
