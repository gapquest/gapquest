"""Command line entry point: `gapquest-jobs refresh --region us-nj`."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import polars as pl

from .gaps import GapParams, cell_summary, score_gaps
from .gbif import fetch_region, fetch_vernacular_names
from .quests import build_quests, write_outputs
from .regions import get_region

log = logging.getLogger("gapquest_jobs")


def refresh(args: argparse.Namespace) -> None:
    region = get_region(args.region)
    if args.records:
        records = pl.read_parquet(args.records)
        source = f"file:{Path(args.records).name}"
    else:
        records = fetch_region(region, years=args.years, per_year_cap=args.per_year_cap)
        source = "GBIF occurrence search API (includes iNaturalist research-grade and eBird)"
        raw = Path(args.out) / region.slug / "records.parquet"
        raw.parent.mkdir(parents=True, exist_ok=True)
        records.write_parquet(raw)
    log.info("%d records", records.height)

    params = GapParams()
    lat0 = region.center[0]
    gaps = score_gaps(records, lat0, params)
    cells = cell_summary(records, gaps, lat0, params.cell_km)
    quests = build_quests(gaps, records, region, limit=args.limit)

    if not args.no_names and not args.records:
        species = quests.select("species_key", "scientific_name").unique()
        names = fetch_vernacular_names(
            species["species_key"].to_list(),
            scientific_names=dict(species.iter_rows()),
        )
        quests = build_quests(gaps, records, region, common_names=names, limit=args.limit)

    path = write_outputs(
        Path(args.out) / region.slug, region, quests, cells, params, records.height, source
    )
    log.info("wrote %d quests to %s", quests.height, path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="gapquest-jobs")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refresh", help="fetch records, score gaps, write quests")
    r.add_argument("--region", default="us-nj")
    r.add_argument("--out", default="data/processed")
    r.add_argument("--years", type=int, default=10)
    r.add_argument("--per-year-cap", type=int, default=10_000)
    r.add_argument("--limit", type=int, default=3000, help="max quests to keep")
    r.add_argument("--records", help="use a local records parquet instead of GBIF")
    r.add_argument("--no-names", action="store_true", help="skip common-name lookup")
    r.set_defaults(func=refresh)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
