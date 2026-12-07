"""Command line entry point: `gapquest-jobs refresh --region us-nj`."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import polars as pl

from .calibration import calibration_report, format_calibration
from .compare_rankers import CompareConfig, compare_rankers, format_comparison
from .evaluate import EvalConfig, evaluate, format_report
from .gaps import GapParams, cell_summary, score_gaps
from .gbif import fetch_region, fetch_vernacular_names
from .predict import predict_p_find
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
    if not args.no_model:
        gaps = predict_p_find(gaps, records, lat0, params)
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


def run_evaluate(args: argparse.Namespace) -> None:
    region = get_region(args.region)
    path = Path(args.records or f"data/sample/{region.slug}/records.parquet")
    records = pl.read_parquet(path)
    year = args.holdout_year or int(records["year"].max())
    cfg = EvalConfig(holdout_year=year, min_holdout_effort=args.min_holdout_effort)
    report = {
        "region": region.slug,
        "records_file": path.name,
        **evaluate(records, region.center[0], cfg),
    }
    print(format_report(report))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
        log.info("wrote %s", out)


def run_compare(args: argparse.Namespace) -> None:
    region = get_region(args.region)
    path = Path(args.records or f"data/sample/{region.slug}/records.parquet")
    records = pl.read_parquet(path)
    year = args.test_year or int(records["year"].max())
    report = compare_rankers(records, region, CompareConfig(test_year=year, k=args.k))
    print(format_comparison(report))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
        log.info("wrote %s", out)


def run_calibration(args: argparse.Namespace) -> None:
    region = get_region(args.region)
    path = Path(args.records or f"data/sample/{region.slug}/records.parquet")
    records = pl.read_parquet(path)
    year = args.test_year or int(records["year"].max())
    report = {"region": region.slug, **calibration_report(records, region.center[0], year)}
    print(format_calibration(report))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
        log.info("wrote %s", out)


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
    r.add_argument(
        "--no-model", action="store_true", help="skip the learned p_find model (gap score only)"
    )
    r.set_defaults(func=refresh)
    e = sub.add_parser("evaluate", help="hold-out test of the gap model against baselines")
    e.add_argument("--region", default="us-nj")
    e.add_argument(
        "--records", help="records parquet (default: data/sample/<region>/records.parquet)"
    )
    e.add_argument("--holdout-year", type=int, help="year to hide (default: latest year)")
    e.add_argument("--min-holdout-effort", type=int, default=5)
    e.add_argument("--out", help="write the full report as JSON here")
    e.set_defaults(func=run_evaluate)
    c = sub.add_parser(
        "compare-rankers", help="weighted vs information-gain ranking on a past year"
    )
    c.add_argument("--region", default="us-nj")
    c.add_argument(
        "--records", help="records parquet (default: data/sample/<region>/records.parquet)"
    )
    c.add_argument("--test-year", type=int, help="year to test on (default: latest year)")
    c.add_argument("--k", type=int, default=10, help="quests per person")
    c.add_argument("--out", help="write the report as JSON here")
    c.set_defaults(func=run_compare)
    k = sub.add_parser("calibration", help="test calibration of p_find on a past year")
    k.add_argument("--region", default="us-nj")
    k.add_argument(
        "--records", help="records parquet (default: data/sample/<region>/records.parquet)"
    )
    k.add_argument("--test-year", type=int, help="year to test on (default: latest year)")
    k.add_argument("--out", help="write the report as JSON here")
    k.set_defaults(func=run_calibration)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
