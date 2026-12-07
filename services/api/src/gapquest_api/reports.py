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

`SqliteReportStore` keeps the first slice free of infrastructure. A Supabase table
with the same columns is in supabase/migrations.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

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
    client_id   text not null
);
create index if not exists reports_quest on reports (quest_id);
"""


class DuplicateReport(Exception):
    """The same person already reported this quest within the last hour."""


class ReportStore(Protocol):
    def add(self, report: dict[str, Any]) -> dict[str, Any]: ...
    def by_quest(self) -> dict[str, dict[str, int]]: ...
    def all(self) -> list[dict[str, Any]]: ...


class SqliteReportStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as db:
            db.executescript(SCHEMA)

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

    def by_quest(self) -> dict[str, dict[str, int]]:
        """On-site outcomes per quest: {"quest id": {"found": n, "not_found": m}}."""
        with self._connect() as db:
            rows = db.execute(
                "select quest_id, outcome, count(*) as n from reports where on_site = 1 "
                "group by quest_id, outcome"
            ).fetchall()
        out: dict[str, dict[str, int]] = {}
        for r in rows:
            out.setdefault(r["quest_id"], {"found": 0, "not_found": 0})[r["outcome"]] = r["n"]
        return out

    def all(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [dict(r) for r in db.execute("select * from reports order by created_at")]


@lru_cache(maxsize=1)
def get_report_store() -> ReportStore:
    return SqliteReportStore(Path(os.environ.get("GAPQUEST_REPORTS_DB", DEFAULT_DB)))
