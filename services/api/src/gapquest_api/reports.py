"""Search reports: "found it" and "searched, not found".

A "searched, not found" report is a non-detection: the record citizen science
rarely produces and occupancy models need most. Reports do three things:

1. On-site reports change quests right away: a "found" fills the gap, so the quest
   is removed; each "not found" lowers the quest's P(present) with the same Bayes
   update the information gain assumes (see gapquest_ml.voi_ranking).
2. The nightly job uses on-site reports where the species is already known to live
   in the cell to measure detectability for a targeted search (the level that is
   an assumed 0.5 until there are enough reports).
3. They can be exported as presence/absence records (Darwin Core) for GBIF.

Privacy: the phone's position is used only to work out how far the person was
from the quest; it is never stored. A report keeps the quest, the outcome, the
minutes searched, that distance, and a random per-install id with no personal
data in it.

Stored in Supabase Postgres (`search_reports`, see supabase/migrations) when
`DATABASE_URL` is set, else in a local SQLite file with the same columns.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from .db import database_url, get_pool
from .store import REPO_ROOT

DEFAULT_DB = REPO_ROOT / "data" / "reports" / "reports.sqlite"
ON_SITE_KM = 1.0  # quests are ~1 km cells; the quest point is the cell centre
DUPLICATE_WINDOW = timedelta(hours=1)

SCHEMA = """
create table if not exists reports (
    id          text primary key,
    created_at  text not null,
    quest_id    text not null,
    region      text not null,
    species_key integer not null,
    cx          integer not null,
    cy          integer not null,
    outcome     text not null check (outcome in ('found', 'not_found')),
    minutes     integer not null check (minutes between 1 and 600),
    distance_m  integer,
    on_site     integer not null,
    client_id   text not null,
    inat_observation_id integer,
    inat_quality_grade  text,
    inat_checked_at     text
);
create index if not exists reports_quest on reports (quest_id);
"""
# Columns added after the first release, for SQLite files made before them.
LATER_COLUMNS = {
    "inat_observation_id": "integer",
    "inat_quality_grade": "text",
    "inat_checked_at": "text",
}


class DuplicateReport(Exception):
    """The same person already reported this quest within the last hour."""


class ObservationTaken(Exception):
    """That iNaturalist observation already completes another report."""


class ReportStore(Protocol):
    def add(self, report: dict[str, Any]) -> dict[str, Any]: ...
    def by_quest(self, quest_ids: Iterable[str] | None = None) -> dict[str, dict[str, int]]: ...
    def all(self) -> list[dict[str, Any]]: ...
    def get(self, report_id: str) -> dict[str, Any] | None: ...
    def link_observation(self, report_id: str, observation_id: int) -> None: ...


def _tally(rows: Iterable[Any]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        out.setdefault(r["quest_id"], {"found": 0, "not_found": 0})[r["outcome"]] = r["n"]
    return out


class SqliteReportStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as db:
            db.executescript(SCHEMA)
            have = {r["name"] for r in db.execute("pragma table_info(reports)")}
            for col, kind in LATER_COLUMNS.items():
                if col not in have:
                    db.execute(f"alter table reports add column {col} {kind}")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def add(self, report: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(UTC)
        row = {**report, "id": uuid.uuid4().hex, "created_at": now.isoformat(timespec="seconds")}
        since = (now - DUPLICATE_WINDOW).isoformat(timespec="seconds")
        with self._lock, self._connect() as db:
            dup = db.execute(
                "select 1 from reports where client_id = ? and quest_id = ? and created_at >= ?",
                (row["client_id"], row["quest_id"], since),
            ).fetchone()
            if dup:
                raise DuplicateReport(row["quest_id"])
            cols = ", ".join(row)
            marks = ", ".join(f":{k}" for k in row)
            db.execute(f"insert into reports ({cols}) values ({marks})", row)
        return row

    def by_quest(self, quest_ids: Iterable[str] | None = None) -> dict[str, dict[str, int]]:
        """On-site outcomes per quest: {"quest id": {"found": n, "not_found": m}},
        for the given quests (all quests if None)."""
        sql = "select quest_id, outcome, count(*) as n from reports where on_site = 1"
        args: list[str] = []
        if quest_ids is not None:
            args = list(quest_ids)
            if not args:
                return {}
            sql += f" and quest_id in ({', '.join('?' * len(args))})"
        with self._connect() as db:
            return _tally(db.execute(sql + " group by quest_id, outcome", args).fetchall())

    def all(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [dict(r) for r in db.execute("select * from reports order by created_at")]

    def get(self, report_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("select * from reports where id = ?", (report_id,)).fetchone()
        return dict(row) if row else None

    def link_observation(self, report_id: str, observation_id: int) -> None:
        with self._lock, self._connect() as db:
            taken = db.execute(
                "select 1 from reports where inat_observation_id = ? and id != ?",
                (observation_id, report_id),
            ).fetchone()
            if taken:
                raise ObservationTaken(str(observation_id))
            db.execute(
                "update reports set inat_observation_id = ? where id = ?",
                (observation_id, report_id),
            )


_PG_REPORT_SQL = (
    "select id::text as id, created_at, quest_id, region, species_key, cx, cy, outcome, "
    "minutes, distance_m, on_site, client_id, inat_observation_id, inat_quality_grade, "
    "inat_checked_at from public.search_reports"
)


class PostgresReportStore:
    """Reports in Supabase Postgres (`public.search_reports`)."""

    def __init__(self, pool: Any):
        self._pool = pool

    def add(self, report: dict[str, Any]) -> dict[str, Any]:
        row = {**report, "on_site": bool(report["on_site"])}
        with self._pool.connection() as db, db.transaction():
            # Serialise reports from one person for one quest, so a double tap
            # cannot slip two rows past the duplicate check.
            db.execute(
                "select pg_advisory_xact_lock(hashtext(%s))",
                (f"{row['client_id']}|{row['quest_id']}",),
            )
            dup = db.execute(
                "select 1 from public.search_reports where client_id = %s and quest_id = %s "
                "and created_at >= now() - %s",
                (row["client_id"], row["quest_id"], DUPLICATE_WINDOW),
            ).fetchone()
            if dup:
                raise DuplicateReport(row["quest_id"])
            cols = ", ".join(row)
            marks = ", ".join(f"%({k})s" for k in row)
            saved = db.execute(
                f"insert into public.search_reports ({cols}) values ({marks}) "
                "returning id::text as id, created_at",
                row,
            ).fetchone()
        return {**row, "id": saved["id"], "created_at": saved["created_at"].isoformat()}

    def by_quest(self, quest_ids: Iterable[str] | None = None) -> dict[str, dict[str, int]]:
        sql = "select quest_id, outcome, count(*) as n from public.search_reports where on_site"
        args: tuple = ()
        if quest_ids is not None:
            ids = list(quest_ids)
            if not ids:
                return {}
            sql += " and quest_id = any(%s)"
            args = (ids,)
        with self._pool.connection() as db:
            return _tally(db.execute(sql + " group by quest_id, outcome", args).fetchall())

    def all(self) -> list[dict[str, Any]]:
        with self._pool.connection() as db:
            return db.execute(_PG_REPORT_SQL + " order by created_at").fetchall()

    def get(self, report_id: str) -> dict[str, Any] | None:
        try:
            uuid.UUID(report_id)
        except ValueError:
            return None
        with self._pool.connection() as db:
            return db.execute(_PG_REPORT_SQL + " where id = %s", (report_id,)).fetchone()

    def link_observation(self, report_id: str, observation_id: int) -> None:
        import psycopg

        try:
            with self._pool.connection() as db:
                db.execute(
                    "update public.search_reports set inat_observation_id = %s where id = %s",
                    (observation_id, report_id),
                )
        except psycopg.errors.UniqueViolation:
            raise ObservationTaken(str(observation_id)) from None


@lru_cache(maxsize=1)
def get_report_store() -> ReportStore:
    url = database_url()
    if url:
        return PostgresReportStore(get_pool(url))
    return SqliteReportStore(Path(os.environ.get("GAPQUEST_REPORTS_DB", DEFAULT_DB)))
