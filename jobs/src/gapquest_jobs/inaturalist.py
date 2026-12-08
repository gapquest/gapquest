"""Follow finds that were added to iNaturalist until the community confirms them.

When someone finds a quest's species, the app can add their photo to their own
iNaturalist account and send the observation id to the API. This job looks those
observations up on iNaturalist's public API and stores each one's quality grade:

* `needs_id`: waiting for the community to agree on the species;
* `research`: confirmed. iNaturalist shares research-grade observations with GBIF,
  so the gap the quest pointed at is now filled in GBIF itself;
* `casual`: missing something (photo, date or location), or marked as captive.

Only the observation ids are sent to iNaturalist; nothing about the person.
Research-grade observations are not checked again.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import httpx

from .reports import is_database_url

log = logging.getLogger(__name__)

API = "https://api.inaturalist.org/v1"
GRADES = ("casual", "needs_id", "research")
BATCH = 200  # the most observations the API returns in one page
PAUSE_S = 1.0  # iNaturalist asks API users to stay under 60 requests a minute


def _batches(ids: list[int], size: int) -> Iterator[list[int]]:
    for i in range(0, len(ids), size):
        yield ids[i : i + size]


def fetch_grades(
    ids: Iterable[int],
    client: httpx.Client | None = None,
    pause_s: float = PAUSE_S,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[int, str]:
    """Quality grade per observation id. Ids iNaturalist no longer has (deleted, or
    made private) are left out."""
    ids = sorted(set(ids))
    client = client or httpx.Client(
        headers={"User-Agent": "gapquest-jobs/0.1 (open source)"}, timeout=30
    )
    grades: dict[int, str] = {}
    for n, batch in enumerate(_batches(ids, BATCH)):
        if n:
            sleep(pause_s)
        resp = client.get(
            f"{API}/observations",
            params={"id": ",".join(map(str, batch)), "per_page": BATCH},
        )
        resp.raise_for_status()
        for obs in resp.json().get("results", []):
            if obs.get("quality_grade") in GRADES:
                grades[int(obs["id"])] = obs["quality_grade"]
    return grades


def _pending_sql(table: str) -> str:
    return (
        f"select inat_observation_id from {table} where inat_observation_id is not null "
        "and (inat_quality_grade is null or inat_quality_grade <> 'research')"
    )


def update_grades(
    source: str | Path,
    fetch: Callable[[list[int]], dict[int, str]] = fetch_grades,
    now: datetime | None = None,
) -> dict[str, int]:
    """Look up every linked observation that is not yet research grade and store
    its grade. `source` is a Postgres URL or the API's SQLite file."""
    checked_at = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    if is_database_url(source):
        import psycopg

        with psycopg.connect(str(source), prepare_threshold=None) as db:
            ids = [r[0] for r in db.execute(_pending_sql("public.search_reports"))]
            grades = fetch(ids) if ids else {}
            with db.cursor() as cur:
                cur.executemany(
                    "update public.search_reports set inat_quality_grade = %s, "
                    "inat_checked_at = %s::timestamptz where inat_observation_id = %s",
                    [(grades.get(i), checked_at, i) for i in ids if i in grades],
                )
    else:
        if not Path(source).exists():
            return {"checked": 0, "found": 0, "research": 0}
        with sqlite3.connect(source) as db:
            have = {r[1] for r in db.execute("pragma table_info(reports)")}
            if "inat_observation_id" not in have:
                return {"checked": 0, "found": 0, "research": 0}
            ids = [r[0] for r in db.execute(_pending_sql("reports"))]
            grades = fetch(ids) if ids else {}
            db.executemany(
                "update reports set inat_quality_grade = ?, inat_checked_at = ? "
                "where inat_observation_id = ?",
                [(grades[i], checked_at, i) for i in ids if i in grades],
            )
    summary = {
        "checked": len(ids),
        "found": len(grades),
        "research": sum(g == "research" for g in grades.values()),
    }
    log.info("iNaturalist: %s", summary)
    return summary
