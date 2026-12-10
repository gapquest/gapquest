"""Quest events: what the app showed and what people did with it.

These are the training data for a learned ranker and the input to an
interleaving test (see docs/system-design.md):

* `impression`: the API served the quest in a list, with its rank (0 = top), the
  ranker and its score. Written by the API itself when the app sends its
  `client_id`, so the record matches exactly what was served.
* `open`, `start`, `skip`: the person opened the card, asked for directions, or
  dismissed the quest. Sent by the app (`POST /v1/events`).
* `found`, `not_found`: an on-site search report. Written by the API with the report.
* `uploaded`: the find was added to iNaturalist (the app sends the observation id).

Impressions also keep what the value-of-information model believed when the
quest was shown (`p_present`, `p_detect`, `info_gain`, `distance_km`) and the
data run it came from (`run_id`), because the quest itself is replaced every
night. With them, the bits each outcome taught can be computed later.

Every event carries the person's experiment arms (`arms`, see experiments.py)
and the random per-install `client_id`, and nothing else about the person.
Stored in Supabase Postgres (`public.quest_events`) when `DATABASE_URL` is set,
else in the local SQLite file used for reports.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from .db import database_url, get_pool
from .reports import DEFAULT_DB

EVENT_TYPES = ("impression", "open", "start", "found", "not_found", "skip", "uploaded")
APP_EVENTS = ("open", "start", "skip")  # the ones the app may send
COLUMNS = (
    "client_id",
    "list_id",
    "event",
    "quest_id",
    "region",
    "rank",
    "ranker",
    "score",
    "arms",
    "p_present",
    "p_detect",
    "info_gain",
    "distance_km",
    "run_id",
)
# Added after the first release: an older local file gains them on open.
ADDED = {
    "arms": "text",
    "p_present": "real",
    "p_detect": "real",
    "info_gain": "real",
    "distance_km": "real",
    "run_id": "integer",
}

SCHEMA = """
create table if not exists quest_events (
    id          integer primary key autoincrement,
    created_at  text not null,
    client_id   text not null,
    list_id     text,
    event       text not null,
    quest_id    text not null,
    region      text,
    rank        integer,
    ranker      text,
    score       real,
    arms        text,
    p_present   real,
    p_detect    real,
    info_gain   real,
    distance_km real,
    run_id      integer
);
create index if not exists quest_events_quest on quest_events (quest_id, event);
"""


# Someone "holds" a quest from when they ask for directions (`start`) until they
# report a search there, or for at most this long.
HOLD_DAYS = 7

HOLDERS_SQL = """
select s.quest_id, count(distinct s.client_id) as n
from quest_events s
where s.event = 'start' and s.quest_id in ({ids}) and s.created_at >= {since}
  and s.client_id <> {me}
  and not exists (
    select 1 from quest_events d
    where d.client_id = s.client_id and d.quest_id = s.quest_id
      and d.event in ('found', 'not_found') and d.created_at >= s.created_at
  )
group by s.quest_id
"""


class EventStore(Protocol):
    def add_many(self, events: list[dict[str, Any]]) -> int: ...
    def all(self) -> list[dict[str, Any]]: ...
    def holders(self, quest_ids: list[str], exclude: str) -> dict[str, int]:
        """How many other installs hold each quest now (see HOLD_DAYS)."""
        ...


def _since() -> datetime:
    return datetime.now(UTC) - timedelta(days=HOLD_DAYS)


def _rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for e in events:
        if e["event"] not in EVENT_TYPES:
            raise ValueError(f"unknown event {e['event']!r}")
        row = {c: e.get(c) for c in COLUMNS}
        row["arms"] = json.dumps(row["arms"], sort_keys=True) if row["arms"] else None
        rows.append(row)
    return rows


class SqliteEventStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with sqlite3.connect(self.path) as db:
            db.executescript(SCHEMA)
            have = {r[1] for r in db.execute("pragma table_info(quest_events)")}
            for col, kind in ADDED.items():
                if col not in have:
                    db.execute(f"alter table quest_events add column {col} {kind}")

    def add_many(self, events: list[dict[str, Any]]) -> int:
        rows = _rows(events)
        if not rows:
            return 0
        now = datetime.now(UTC).isoformat(timespec="seconds")
        cols = ", ".join(("created_at", *COLUMNS))
        marks = ", ".join(f":{c}" for c in ("created_at", *COLUMNS))
        with self._lock, sqlite3.connect(self.path) as db:
            db.executemany(
                f"insert into quest_events ({cols}) values ({marks})",
                [{"created_at": now, **r} for r in rows],
            )
        return len(rows)

    def holders(self, quest_ids: list[str], exclude: str) -> dict[str, int]:
        if not quest_ids:
            return {}
        sql = HOLDERS_SQL.format(ids=", ".join("?" * len(quest_ids)), since="?", me="?")
        since = _since().isoformat(timespec="seconds")
        with sqlite3.connect(self.path) as db:
            return dict(db.execute(sql, [*quest_ids, since, exclude]).fetchall())

    def all(self) -> list[dict[str, Any]]:
        with sqlite3.connect(self.path) as db:
            db.row_factory = sqlite3.Row
            rows = [dict(r) for r in db.execute("select * from quest_events order by id")]
        for r in rows:
            r["arms"] = json.loads(r["arms"]) if r["arms"] else None
        return rows


class PostgresEventStore:
    """Events in Supabase Postgres (`public.quest_events`)."""

    def __init__(self, pool: Any):
        self._pool = pool

    def add_many(self, events: list[dict[str, Any]]) -> int:
        rows = _rows(events)
        if not rows:
            return 0
        # COPY: one round trip for a whole served list.
        sql = f"copy public.quest_events ({', '.join(COLUMNS)}) from stdin"
        with self._pool.connection() as db, db.cursor() as cur, cur.copy(sql) as copy:
            for r in rows:
                copy.write_row([r[c] for c in COLUMNS])
        return len(rows)

    def holders(self, quest_ids: list[str], exclude: str) -> dict[str, int]:
        if not quest_ids:
            return {}
        sql = HOLDERS_SQL.replace("quest_events", "public.quest_events").format(
            ids="select unnest(%(ids)s::text[])", since="%(since)s", me="%(me)s"
        )
        with self._pool.connection() as db:
            rows = db.execute(sql, {"ids": quest_ids, "since": _since(), "me": exclude})
            return {r["quest_id"]: r["n"] for r in rows.fetchall()}

    def all(self) -> list[dict[str, Any]]:
        with self._pool.connection() as db:
            return db.execute(
                "select id, created_at, client_id, list_id::text as list_id, event, quest_id, "
                "region, rank, ranker, score, arms, p_present, p_detect, info_gain, "
                "distance_km, run_id from public.quest_events order by id"
            ).fetchall()


@lru_cache(maxsize=1)
def get_event_store() -> EventStore:
    url = database_url()
    if url:
        return PostgresEventStore(get_pool(url))
    return SqliteEventStore(Path(os.environ.get("GAPQUEST_REPORTS_DB", DEFAULT_DB)))
