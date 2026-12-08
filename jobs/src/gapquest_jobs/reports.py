"""Use "found it" / "searched, not found" reports from the app.

Two uses:

* `targeted_detectability`: how often a person *searching* for a species spots it
  when it is there. Detectability in `detectability.py` is placed at an assumed
  level for a targeted search (0.5), because GBIF records cannot measure searches.
  Reports can: an on-site report for a species already recorded in that cell (so
  it is known to live there) is a targeted search of a present species. The level
  is estimated with a Beta prior centred on 0.5 and worth `prior_strength` reports,
  so a handful of reports moves it only a little.
* `export_darwin_core`: reports as presence/absence records in Darwin Core terms,
  ready to share with GBIF. Locations are the 1 km cell centre (generalised, with
  the matching uncertainty), never a person's position. Finds that were added to
  iNaturalist are left out: they reach GBIF through iNaturalist, with the photo,
  once the community confirms them, and sharing them twice would count them twice.

Reports are read from Supabase Postgres (`public.search_reports`) when given a
`postgres://` URL (the CLI uses `DATABASE_URL` when it is set), else from the
API's local SQLite file (default data/reports/reports.sqlite).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import polars as pl

from .grid import add_cells, cell_centroids

DEFAULT_DB = Path("data/reports/reports.sqlite")
CELL_UNCERTAINTY_M = 710  # half the diagonal of a 1 km cell


def is_database_url(source: str | Path) -> bool:
    return str(source).startswith(("postgres://", "postgresql://"))


def load_reports(path: str | Path = DEFAULT_DB) -> pl.DataFrame:
    """All reports from a Postgres URL or a SQLite file (empty if the file does not
    exist)."""
    cols = {
        "id": pl.Utf8,
        "created_at": pl.Utf8,
        "quest_id": pl.Utf8,
        "region": pl.Utf8,
        "species_key": pl.Int64,
        "cx": pl.Int32,
        "cy": pl.Int32,
        "outcome": pl.Utf8,
        "minutes": pl.Int64,
        "distance_m": pl.Int64,
        "on_site": pl.Int64,
        "client_id": pl.Utf8,
        "inat_observation_id": pl.Int64,
        "inat_quality_grade": pl.Utf8,
    }
    if is_database_url(path):
        import psycopg

        with psycopg.connect(str(path), prepare_threshold=None) as db:
            rows = db.execute(
                "select id::text, created_at::text, quest_id, region, species_key, cx, cy, "
                "outcome, minutes, distance_m, on_site::int, client_id, inat_observation_id, "
                "inat_quality_grade from public.search_reports"
            ).fetchall()
        return pl.DataFrame(rows, schema=cols, orient="row")
    if not Path(path).exists():
        return pl.DataFrame(schema=cols)
    with sqlite3.connect(path) as db:
        # Files written before a column was added lack it: read it as empty.
        have = {r[1] for r in db.execute("pragma table_info(reports)")}
        select = ", ".join(c if c in have else f"null as {c}" for c in cols)
        rows = db.execute(f"select {select} from reports").fetchall()
    return pl.DataFrame(rows, schema=cols, orient="row")


def targeted_detectability(
    reports: pl.DataFrame,
    records: pl.DataFrame,
    lat0: float,
    prior_level: float = 0.5,
    prior_strength: float = 20.0,
    cell_km: float = 1.0,
) -> dict:
    """Estimate the targeted-search level from on-site reports of species already
    recorded in the cell."""
    known = (
        add_cells(records.select("species_key", "lat", "lon"), lat0, cell_km)
        .select(pl.col("species_key").cast(pl.Int64), "cx", "cy")
        .unique()
    )
    searched = reports.filter(pl.col("on_site") == 1).join(
        known, on=["species_key", "cx", "cy"], how="inner"
    )
    n = searched.height
    k = int((searched["outcome"] == "found").sum()) if n else 0
    level = (k + prior_strength * prior_level) / (n + prior_strength)
    return {
        "reports": reports.height,
        "on_site": int((reports["on_site"] == 1).sum()) if reports.height else 0,
        "known_present_searches": n,
        "found": k,
        "prior_level": prior_level,
        "prior_strength": prior_strength,
        "level": round(level, 4),
    }


def export_darwin_core(
    reports: pl.DataFrame, quests: pl.DataFrame, lat0: float, cell_km: float = 1.0
) -> pl.DataFrame:
    """On-site reports as Darwin Core occurrence rows (present / absent). Finds
    added to iNaturalist are left out: they reach GBIF from there."""
    names = quests.select(pl.col("species_key").cast(pl.Int64), "scientific_name").unique(
        "species_key"
    )
    shared = (pl.col("outcome") == "found") & pl.col("inat_observation_id").is_not_null()
    keep = reports.filter((pl.col("on_site") == 1) & ~shared)
    on_site = cell_centroids(keep, lat0, cell_km).join(names, on="species_key", how="left")
    return on_site.select(
        pl.format("gapquest:report:{}", "id").alias("occurrenceID"),
        pl.lit("HumanObservation").alias("basisOfRecord"),
        pl.when(pl.col("outcome") == "found")
        .then(pl.lit("present"))
        .otherwise(pl.lit("absent"))
        .alias("occurrenceStatus"),
        pl.col("scientific_name").alias("scientificName"),
        pl.col("species_key").alias("taxonID"),
        pl.col("lat").round(5).alias("decimalLatitude"),
        pl.col("lon").round(5).alias("decimalLongitude"),
        pl.lit(CELL_UNCERTAINTY_M).alias("coordinateUncertaintyInMeters"),
        pl.col("created_at").str.slice(0, 10).alias("eventDate"),
        pl.lit("targeted search").alias("samplingProtocol"),
        pl.format("{} minutes", "minutes").alias("samplingEffort"),
    )
