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

Every event carries the random per-install `client_id` and nothing else about the
person. Stored in Supabase Postgres (`public.quest_events`) when `DATABASE_URL` is
set, else in the local SQLite file used for reports.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from .db import database_url, get_pool
from .reports import DEFAULT_DB

EVENT_TYPES = ("impression", "open", "start", "found", "not_found", "skip", "uploaded")
APP_EVENTS = ("open", "start", "skip")  # the ones the app may send
COLUMNS = ("client_id", "list_id", "event", "quest_id", "region", "rank", "ranker", "score")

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
    score       real
);
create index if not exists quest_events_quest on quest_events (quest_id, event);
"""


class EventStore(Protocol):
    def add_many(self, events: list[dict[str, Any]]) -> int: ...
    def all(self) -> list[dict[str, Any]]: ...


def _rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for e in events:
        if e["event"] not in EVENT_TYPES:
            raise ValueError(f"unknown event {e['event']!r}")
        rows.append({c: e.get(c) for c in COLUMNS})
    return rows


class SqliteEventStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with sqlite3.connect(self.path) as db:
            db.executescript(SCHEMA)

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

    def all(self) -> list[dict[str, Any]]:
        with sqlite3.connect(self.path) as db:
            db.row_factory = sqlite3.Row
            return [dict(r) for r in db.execute("select * from quest_events order by id")]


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

    def all(self) -> list[dict[str, Any]]:
        with self._pool.connection() as db:
            return db.execute(
                "select id, created_at, client_id, list_id::text as list_id, event, quest_id, "
                "region, rank, ranker, score from public.quest_events order by id"
            ).fetchall()


@lru_cache(maxsize=1)
def get_event_store() -> EventStore:
    url = database_url()
    if url:
        return PostgresEventStore(get_pool(url))
    return SqliteEventStore(Path(os.environ.get("GAPQUEST_REPORTS_DB", DEFAULT_DB)))
