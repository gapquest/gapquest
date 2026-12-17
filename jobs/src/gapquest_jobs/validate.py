"""Data checks for the nightly job (Pandera).

A bad download or a bug should stop the job before it publishes quests, not
reach the app. `refresh` runs two checks and fails if either finds a problem:

* records, straight from GBIF: required columns present and not null, record ids
  unique, species keys positive, coordinates inside the region's box (with a
  small margin), years in the requested range, and a record count within ±50% of
  the last run (a sudden drop usually means a failed download, not fewer records);
* quests, before they are written: ids unique and well formed, every probability
  between 0 and 1, information gain between 0 and 1 bit, points between 10 and
  100, coordinates inside the region's box, and at least one quest.

All problems are collected and reported together (`lazy=True`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandera.polars as pa
import polars as pl
from pandera.errors import SchemaErrors

from .regions import Region

BOX_MARGIN_DEG = 0.05  # records on the state line can sit just outside the box
COUNT_TOLERANCE = 0.5  # records may change by at most ±50% from the last run
# Start of the `source` credit when records come from a monthly GBIF download
# (gbif_download.py). Counts are compared only between runs of the same kind:
# a download has every record, the search API at most 10,000 a year.
DOWNLOAD_SOURCE = "GBIF occurrence download"


def source_kind(source: str | None) -> str:
    """ "download" (monthly GBIF download) or "search" (search API or a file)."""
    return "download" if (source or "").startswith(DOWNLOAD_SOURCE) else "search"


class DataCheckError(RuntimeError):
    """The data failed a check; nothing was published."""


def _box(region: Region) -> tuple[float, float, float, float]:
    west, south, east, north = region.bbox
    m = BOX_MARGIN_DEG
    return west - m, south - m, east + m, north + m


def records_schema(region: Region, first_year: int | None, last_year: int | None):
    west, south, east, north = _box(region)
    year_checks = (
        [pa.Check.in_range(first_year, last_year)]
        if first_year is not None and last_year is not None
        else []
    )
    return pa.DataFrameSchema(
        {
            "gbif_id": pa.Column(pl.Int64, unique=True, nullable=False, required=False),
            "species_key": pa.Column(pl.Int64, pa.Check.gt(0), nullable=False),
            "lat": pa.Column(pl.Float64, pa.Check.in_range(south, north), nullable=False),
            "lon": pa.Column(pl.Float64, pa.Check.in_range(west, east), nullable=False),
            "year": pa.Column(int, year_checks, nullable=False, required=False),
            "scientific_name": pa.Column(pl.Utf8, nullable=True, required=False),
        },
        coerce=True,
        name=f"records ({region.slug})",
    )


def quests_schema(region: Region):
    west, south, east, north = _box(region)
    prob = pa.Check.in_range(0.0, 1.0)
    id_pattern = rf"^{region.slug}:-?\d+:-?\d+:\d+$"
    return pa.DataFrameSchema(
        {
            "id": pa.Column(pl.Utf8, pa.Check.str_matches(id_pattern), unique=True),
            "region": pa.Column(pl.Utf8, pa.Check.isin([region.slug])),
            "species_key": pa.Column(pl.Int64, pa.Check.gt(0)),
            "taxon_group": pa.Column(pl.Utf8, nullable=False),
            "lat": pa.Column(pl.Float64, pa.Check.in_range(south, north)),
            "lon": pa.Column(pl.Float64, pa.Check.in_range(west, east)),
            "gap": pa.Column(pl.Float64, prob),
            "psi": pa.Column(pl.Float64, prob),
            "p_find": pa.Column(pl.Float64, prob, nullable=True),
            "p_detect": pa.Column(pl.Float64, prob, nullable=True),
            "info_gain": pa.Column(pl.Float64, prob, nullable=True),  # bits, at most 1
            "points": pa.Column(int, pa.Check.in_range(10, 100)),
        },
        checks=[pa.Check(lambda d: d.lazyframe.select(pl.len() > 0), name="at least one quest")],
        coerce=True,
        name=f"quests ({region.slug})",
    )


def _validate(schema, frame: pl.DataFrame) -> None:
    try:
        schema.validate(frame, lazy=True)
    except SchemaErrors as e:
        raise DataCheckError(f"{schema.name} failed its checks:\n{e}") from None


def previous_record_count(out_dir: Path, kind: str | None = None) -> int | None:
    """`records_used` of the last snapshot written to `out_dir`, if any. With
    `kind`, None when the last run's records came from another kind of source."""
    path = Path(out_dir) / "quests.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
        if kind is not None and source_kind(payload.get("source")) != kind:
            return None
        return int(payload["records_used"])
    except (ValueError, KeyError, TypeError):
        return None


def previous_record_count_db(url: str, region: str, kind: str | None = None) -> int | None:
    """`records_used` of the region's last run loaded into Supabase, if any (see
    `previous_record_count` for `kind`)."""
    import psycopg

    with psycopg.connect(url, prepare_threshold=None) as db:
        row = db.execute(
            "select records_used, source from public.runs where region = %s "
            "order by id desc limit 1",
            (region,),
        ).fetchone()
    if row is None or (kind is not None and source_kind(row[1]) != kind):
        return None
    return int(row[0])


def check_records(
    records: pl.DataFrame,
    region: Region,
    first_year: int | None = None,
    last_year: int | None = None,
    previous: int | None = None,
) -> None:
    _validate(records_schema(region, first_year, last_year), records)
    if previous:
        change = records.height / previous - 1
        if abs(change) > COUNT_TOLERANCE:
            raise DataCheckError(
                f"records ({region.slug}): {records.height:,} records against {previous:,} "
                f"last run ({change:+.0%}); more than ±{COUNT_TOLERANCE:.0%} usually means a "
                "failed download"
            )


def check_quests(quests: pl.DataFrame, region: Region) -> None:
    _validate(quests_schema(region), quests)
