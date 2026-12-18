"""Load a region's snapshot into Supabase Postgres + PostGIS.

`gapquest-jobs load --region us-nj` reads the nightly job's output
(`<snapshot>/quests.json`, `cells.parquet` and, when the learned ranker passed its
gate, `ranker.json`) and, in one transaction:

1. upserts the region (name and bounding box);
2. adds a row to `runs` with the snapshot's metadata: when it was built, the data
   source credit, the record count, the gap-model settings, the learned model and
   its promotion-gate result, the learned ranker (if any), and a SHA-256 of the
   quests file;
3. replaces the region's quests and cells (bulk COPY), tagged with that run;
4. points the region at the new run.

If any step fails, nothing changes and the API keeps serving the previous run.
The connection string comes from `DATABASE_URL` (a secret: keep it in `.env` or the
CI secrets, never in the repo).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import polars as pl

QUEST_COLUMNS = (
    "id",
    "region",
    "species_key",
    "scientific_name",
    "common_name",
    "taxon_group",
    "location",
    "gap",
    "psi",
    "effort",
    "region_records",
    "points",
    "cx",
    "cy",
    "p_find",
    "p_detect",
    "info_gain",
    "run_id",
)
CELL_COLUMNS = (
    "region",
    "cx",
    "cy",
    "centroid",
    "records",
    "species_recorded",
    "expected_new_species",
    "run_id",
)


@dataclass
class LoadResult:
    region: str
    run_id: int
    quests: int
    cells: int
    snapshot_sha256: str


def _point(lat: float, lon: float) -> str:
    """A WGS84 point as EWKT, which PostGIS reads as geography text input."""
    return f"SRID=4326;POINT({lon} {lat})"


# Added by migration 20261219000000; loaded only when the database has it, so the
# nightly load keeps working before the migration is applied.
NOTE_COLUMN = "habitat_note"


def quest_rows(quests: list[dict], run_id: int, notes: bool = False) -> list[tuple]:
    """COPY rows in `QUEST_COLUMNS` order, then `habitat_note` if `notes`."""
    rows = []
    for q in quests:
        _, cx, cy, _ = q["id"].split(":")
        rows.append(
            (
                q["id"],
                q["region"],
                q["species_key"],
                q.get("scientific_name"),
                q.get("common_name"),
                q["taxon_group"],
                _point(q["lat"], q["lon"]),
                q["gap"],
                q["psi"],
                q["effort"],
                q.get("region_records"),
                q["points"],
                int(cx),
                int(cy),
                q.get("p_find"),
                q.get("p_detect"),
                q.get("info_gain"),
                run_id,
            )
            + ((q.get(NOTE_COLUMN),) if notes else ())
        )
    return rows


def _has_column(db, table: str, column: str) -> bool:
    return (
        db.execute(
            "select 1 from information_schema.columns "
            "where table_schema = 'public' and table_name = %s and column_name = %s",
            (table, column),
        ).fetchone()
        is not None
    )


def cell_rows(cells: pl.DataFrame, region: str, run_id: int) -> list[tuple]:
    return [
        (
            region,
            c["cx"],
            c["cy"],
            _point(c["lat"], c["lon"]),
            c["records"],
            c["species_recorded"],
            c["expected_new_species"],
            run_id,
        )
        for c in cells.iter_rows(named=True)
    ]


def load_snapshot(snapshot_dir: Path, url: str | None = None) -> LoadResult:
    import psycopg
    from psycopg.types.json import Jsonb

    url = url or os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("set DATABASE_URL (see .env.example) to load into Supabase")
    raw = (Path(snapshot_dir) / "quests.json").read_bytes()
    payload = json.loads(raw)
    cells_path = Path(snapshot_dir) / "cells.parquet"
    cells = pl.read_parquet(cells_path) if cells_path.exists() else pl.DataFrame()
    region = payload["region"]
    slug = region["slug"]
    quests = payload["quests"]
    if any(q["region"] != slug for q in quests):
        raise ValueError(f"{snapshot_dir}: quests from another region than {slug}")
    ranker_path = Path(snapshot_dir) / "ranker.json"
    ranker = json.loads(ranker_path.read_text()) if ranker_path.exists() else None
    sha = hashlib.sha256(raw).hexdigest()
    west, south, east, north = region["bbox"]

    with psycopg.connect(url, prepare_threshold=None) as db, db.transaction():
        db.execute(
            """
            insert into public.regions (slug, name, west, south, east, north)
            values (%s, %s, %s, %s, %s, %s)
            on conflict (slug) do update set name = excluded.name, west = excluded.west,
              south = excluded.south, east = excluded.east, north = excluded.north
            """,
            (slug, region["name"], west, south, east, north),
        )
        run_id = db.execute(
            """
            insert into public.runs (region, generated_at, source, records_used, quests,
                                     cells, params, model, ranker, snapshot_sha256)
            values (%s, %s::timestamptz, %s, %s, %s, %s, %s, %s, %s, %s) returning id
            """,
            (
                slug,
                payload["generated_at"],
                payload["source"],
                payload["records_used"],
                len(quests),
                cells.height,
                Jsonb(payload.get("params") or {}),
                Jsonb(payload.get("model")),
                Jsonb(ranker) if ranker is not None else None,
                sha,
            ),
        ).fetchone()[0]
        db.execute("delete from public.quests where region = %s", (slug,))
        db.execute("delete from public.cells where region = %s", (slug,))
        notes = _has_column(db, "quests", NOTE_COLUMN)
        columns = QUEST_COLUMNS + ((NOTE_COLUMN,) if notes else ())
        with db.cursor() as cur:
            with cur.copy(f"copy public.quests ({', '.join(columns)}) from stdin") as cp:
                for row in quest_rows(quests, run_id, notes):
                    cp.write_row(row)
            if cells.height:
                with cur.copy(f"copy public.cells ({', '.join(CELL_COLUMNS)}) from stdin") as cp:
                    for row in cell_rows(cells, slug, run_id):
                        cp.write_row(row)
        db.execute("update public.regions set current_run = %s where slug = %s", (run_id, slug))
    return LoadResult(slug, run_id, len(quests), cells.height, sha)
