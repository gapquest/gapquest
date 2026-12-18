"""Command line entry point: `gapquest-jobs refresh --region us-nj`."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
import time
from datetime import date
from pathlib import Path

import polars as pl

from . import learned
from .backtest import backtest, format_backtest
from .calibration import calibration_report, format_calibration
from .compare_rankers import CompareConfig, compare_rankers, format_comparison, prepare_year
from .detectability import (
    DetectParams,
    add_detectability,
    detectability_report,
    format_detectability,
)
from .evaluate import EvalConfig, evaluate, format_report
from .gaps import GapParams, cell_summary, score_gaps
from .gbif import fetch_region, fetch_vernacular_names
from .habitat import (
    HABITAT_DIR,
    HABITAT_FEATURES,
    build_habitat,
    habitat_notes,
    habitat_path,
    load_habitat,
)
from .inaturalist import update_grades
from .predict import (
    HABITAT_SPECIES_MODEL,
    TRUSTED_TYPES,
    predict_p_find,
    served_inputs,
    train_p_find,
)
from .promotion import GateResult, habitat_gate, promotion_gate
from .quests import build_quests, write_outputs
from .ranker import PARAMS as RANKER_PARAMS
from .ranker import build_queries, format_ranker_test, ranker_test, train_ranker
from .regions import REGIONS, get_region
from .registry import load_champion, record_ranker, record_training
from .reports import DEFAULT_DB as REPORTS_DB
from .reports import export_darwin_core, load_reports, targeted_detectability
from .spatial_cv import BLOCK_KM, FOLDS, format_spatial, spatial_report
from .tracking import Tracker, file_fingerprint
from .validate import (
    check_quests,
    check_records,
    previous_record_count,
    previous_record_count_db,
)

log = logging.getLogger("gapquest_jobs")


def peak_memory_gb() -> float:
    """Peak resident memory of this process so far, in GB (macOS reports bytes,
    Linux kilobytes)."""
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1e9 if sys.platform == "darwin" else 1e6)


def _records(args: argparse.Namespace, region) -> tuple[pl.DataFrame, Path]:
    path = Path(args.records or f"data/sample/{region.slug}/records.parquet")
    return pl.read_parquet(path), path


def _reports_source(args: argparse.Namespace) -> str:
    """Where search reports are read from. The database URL holds a password, so it
    is read here and never stored in `args` (which may be logged)."""
    return args.reports or os.environ.get("DATABASE_URL") or str(REPORTS_DB)


def _data_tags(region, path: Path | None, records: pl.DataFrame) -> dict[str, str]:
    tags = {"region": region.slug, "records_rows": str(records.height)}
    if "year" in records.columns and records.height:
        tags["records_years"] = f"{records['year'].min()}-{records['year'].max()}"
    if path is not None and path.exists():
        tags["records_file"] = path.name
        tags["records_sha256"] = file_fingerprint(path)
    return tags


def _write(report: dict | list, out: str | None) -> None:
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")
        log.info("wrote %s", path)


def _log_evaluation(
    t: Tracker, report: dict, gate: GateResult, hgate: GateResult | None = None
) -> None:
    t.params({"holdout_year": report["holdout_year"], "seed": report["seed"]})
    t.params({"min_holdout_effort": report["min_holdout_effort"]})
    t.params(report["params"], "gap")
    t.params(learned.GBM_PARAMS, "gbm")
    for setting in ("revisited", "all"):
        s = report[setting]
        t.metrics({"pairs": s["pairs"], "new_records": s["new_records"]}, setting)
        for row in s["scores"]:
            t.metrics({k: v for k, v in row.items() if k != "scorer"}, f"{setting}.{row['scorer']}")
    for c in report["comparisons_revisited"]:
        name = f"diff.{c['a']}-{c['b']}"
        t.metrics(
            {"auc": c["auc_difference"], "ci_low": c["ci95"][0], "ci_high": c["ci95"][1]}, name
        )
    t.metrics(
        {r["feature"]: r["auc_drop"] for r in report["learned_model"]["feature_importance"]},
        "importance",
    )
    t.metrics(gate.metrics, "gate")
    t.tags({"gate": "pass" if gate.passed else "fail"})
    _log_habitat(t, report, hgate)
    t.report(report, "report.json")


def _log_habitat(t: Tracker, report: dict, hgate: GateResult | None) -> None:
    """MLflow: the habitat challenger against the gap model and the model without
    habitat, pooled and within species."""
    if hgate is None:
        return
    t.metrics(hgate.metrics, "habitat_gate")
    t.tags({"habitat_gate": "pass" if hgate.passed else "fail"})
    within = report.get("within_species_revisited", {})
    t.metrics({r["scorer"]: r["mean_auc"] for r in within.get("scores", [])}, "within_species")
    for c in within.get("comparisons", []):
        t.metrics(
            {"auc": c["auc_difference"], "ci_low": c["ci95"][0], "ci_high": c["ci95"][1]},
            f"within_species.diff.{c['a']}-{c['b']}",
        )


def nightly_ranker(records: pl.DataFrame, region, label_year: int, out_dir: Path, t: Tracker):
    """Gate the learned ranker on the latest label year L (trained on L-1, tested on
    L), and if it passes, train on L and write `ranker.json`. If it fails, no
    `ranker.json` is left in `out_dir`, so the API keeps the VOI ranker."""
    path = out_dir / "ranker.json"
    start = time.monotonic()
    model = None
    try:
        setup = prepare_year(records, region, CompareConfig(test_year=label_year), ("voi",))
        test = ranker_test(records, region, label_year, arms=("voi",), test_setup=setup)
        gate = test.gate
        if gate.passed:
            model = train_ranker(build_queries(records, region, label_year, setup=setup))
            model["gate"] = test.model["gate"]
    except ValueError as e:
        test = None
        gate = GateResult(False, [f"not trained: {e}"])
    t.params(RANKER_PARAMS, "ranker")
    t.metrics(gate.metrics, "ranker_gate")
    t.tags({"ranker_gate": "pass" if gate.passed else "fail"})
    if test is not None:
        t.metrics(test.report["rankers"].get("learned", {}), "ranker_test.learned")
        t.metrics(test.report["rankers"]["voi"], "ranker_test.voi")
    for note in gate.notes:
        log.info("ranker gate note: %s", note)
    if model is not None:
        path.write_text(json.dumps(model, separators=(",", ":")))
        t.params({k: v for k, v in model["trained"].items() if k != "params"}, "ranker_trained")
        t.report(model, "ranker.json")
        log.info("ranker gate passed %s; wrote %s", gate.metrics, path)
    else:
        log.warning("ranker gate failed, the API keeps the VOI ranker: %s", gate.reasons)
        if path.exists():
            path.unlink()
            log.info("removed stale %s", path)
    seconds = time.monotonic() - start
    t.metrics({"ranker_seconds": seconds})
    log.info("learned ranker step took %.1f s", seconds)
    return model, gate


def refresh(args: argparse.Namespace) -> None:
    region = get_region(args.region)
    out_dir = Path(args.out) / region.slug
    monthly = None
    if args.monthly and not args.records:
        from .gbif_download import load_monthly

        monthly = load_monthly(Path(args.monthly) / region.slug)
        if monthly is None:
            log.warning("no recent monthly GBIF download: using the search API only")
    kind = "download" if monthly else "search"
    previous = previous_record_count(out_dir, kind)
    if previous is None and os.environ.get("DATABASE_URL") and not args.skip_checks:
        # CI starts from a clean checkout: compare with the last run in Supabase.
        previous = previous_record_count_db(os.environ["DATABASE_URL"], region.slug, kind)
    path: Path | None
    first_year = last_year = None
    if args.records:
        path = Path(args.records)
        records = pl.read_parquet(path)
        source = args.source or f"file:{path.name}"
    elif monthly:
        from .gbif_download import combine, source_text, top_up, top_up_since

        monthly_records, info = monthly
        last_year = date.today().year
        first_year = last_year - args.years + 1
        since = top_up_since(info)
        fresh = top_up(region, since)
        records = combine(monthly_records, fresh, first_year, last_year)
        log.info(
            "monthly download %s: %d records, plus %d from the search API since %s",
            info["key"],
            monthly_records.height,
            fresh.height,
            since,
        )
        download = "monthly"
        source = source_text(info, since)
    else:
        earlier = out_dir / "records.parquet"
        previous_records = None
        if args.incremental and earlier.exists():
            previous_records = pl.read_parquet(earlier)
            log.info("incremental download: %d earlier records", previous_records.height)
        elif args.incremental:
            log.info("no earlier records at %s: downloading every year", earlier)
        records = fetch_region(
            region,
            years=args.years,
            per_year_cap=args.per_year_cap,
            previous=previous_records,
        )
        download = "full" if previous_records is None else "incremental"
        source = "GBIF occurrence search API (includes iNaturalist research-grade and eBird)"
        last_year = date.today().year
        first_year = last_year - args.years + 1
    log.info("%d records", records.height)
    if not args.skip_checks:
        check_records(records, region, first_year, last_year, previous)
        log.info("records passed the data checks")
    if not args.records:
        path = out_dir / "records.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        records.write_parquet(path)

    params = GapParams()
    lat0 = region.center[0]
    t = args.tracker
    tags = _data_tags(region, path, records)
    if not args.records:
        tags["download"] = download
    if monthly:
        tags["gbif_download_doi"] = str(monthly[1].get("doi"))
    with (
        t.run(f"gapquest/{region.slug}/refresh", "refresh", tags),
        t.span("refresh", {"region": region.slug, "records": records.height}) as root,
    ):
        t.params(params.__dict__, "gap")
        with t.span("score_gaps", {"cell_km": params.cell_km}) as s:
            gaps = score_gaps(records, lat0, params)
            _outputs(s, {"rows": gaps.height})
        model_info = None
        model = None
        ranker_run = None
        habitat = None if args.no_habitat else load_habitat(region.slug)
        if habitat is None:
            log.info("no habitat table for %s: p_find without habitat inputs", region.slug)
        if not args.no_model:
            model, model_info, ranker_run = _p_find_model(args, records, region, params, habitat, t)
        notes = habitat if model is not None and model.habitat is not None else None
        if model:
            with t.span("predict_p_find") as s:
                gaps = predict_p_find(gaps, records, lat0, params, model=model)
                _outputs(s, {"rows": gaps.height})
            with t.span("detectability") as s:
                reports = load_reports(_reports_source(args)).filter(
                    pl.col("region") == region.slug
                )
                search = targeted_detectability(reports, records, lat0)
                det_params = DetectParams(targeted_level=search["level"])
                gaps, det_summary = add_detectability(gaps, records, lat0, det_params)
                _outputs(s, {"targeted_search": search, "summary": det_summary})
            model_info = (model_info or {}) | {
                "detectability": det_summary,
                "targeted_search": search,
            }
            t.metrics(search, "search_reports")
            log.info("targeted-search detectability: %s", search)
            t.params(det_summary, "detect")
        if notes is not None:
            with t.span("habitat_notes") as s:
                gaps = habitat_notes(gaps, records, notes, lat0, params.cell_km)
                _outputs(s, {"pairs_with_note": gaps["habitat_note"].drop_nulls().len()})
        with t.span("build_quests", {"limit": args.limit}) as s:
            cells = cell_summary(records, gaps, lat0, params.cell_km)
            quests = build_quests(gaps, records, region, limit=args.limit)
            _outputs(s, {"quests": quests.height, "top": quests.head(3).to_dicts()})

        if not args.no_names and (args.names or not args.records):
            species = quests.select("species_key", "scientific_name").unique()
            with t.span(
                "fetch_vernacular_names", {"species": species.height}, span_type="TOOL"
            ) as s:
                names = fetch_vernacular_names(
                    species["species_key"].to_list(),
                    scientific_names=dict(species.iter_rows()),
                )
                _outputs(s, {"names": len(names)})
            quests = build_quests(gaps, records, region, common_names=names, limit=args.limit)

        if not args.skip_checks:
            check_quests(quests, region)
            log.info("quests passed the data checks")
        out = write_outputs(
            out_dir,
            region,
            quests,
            cells,
            params,
            records.height,
            source,
            model=model_info,
        )
        t.metrics(
            {
                "records": records.height,
                "quests": quests.height,
                "quests_with_p_find": quests["p_find"].drop_nulls().len(),
                "quests_with_habitat_note": quests["habitat_note"].drop_nulls().len(),
            }
        )
        log.info("wrote %d quests to %s", quests.height, out)
        if model and not args.no_ranker:
            with t.span("nightly_ranker", {"label_year": model.label_year}) as s:
                ranker_gate = _ranker(records, region, model.label_year, out_dir, t, ranker_run)
                _outputs(s, ranker_gate.to_dict())
        elif (out_dir / "ranker.json").exists():
            # No p_find (or ranker switched off): the learned ranker cannot be served.
            (out_dir / "ranker.json").unlink()
            log.info("removed stale %s", out_dir / "ranker.json")
        _outputs(root, {"quests": quests.height, "p_find": model is not None})
        t.metrics({"peak_memory_gb": peak_memory_gb()})
        log.info("peak memory %.2f GB", peak_memory_gb())


def run_train(args: argparse.Namespace) -> None:
    """Weekly: train `p_find` (with habitat when the region has a habitat table), run
    the promotion gates and, with --track, register the model that passed as the
    region's champion for the nightly refresh to load (registry.py)."""
    region = get_region(args.region)
    path = Path(args.records or f"data/processed/{region.slug}/records.parquet")
    records = pl.read_parquet(path)
    habitat = None if args.no_habitat else load_habitat(region.slug)
    if habitat is None:
        log.info("no habitat table for %s: p_find without habitat inputs", region.slug)
    params = GapParams()
    t = args.tracker
    with (
        t.run(f"gapquest/{region.slug}/train", "train", _data_tags(region, path, records)),
        t.span("train", {"region": region.slug, "records": records.height}),
    ):
        t.params(params.__dict__, "gap")
        t.params({"negative_rate": args.negative_rate}, "p_find")
        start = time.monotonic()
        model, info = _train_and_gate(records, region, params, habitat, t, args.negative_rate)
        if model is not None and not args.no_ranker:
            # The learned ranker is trained and gated with the weekly model too; the
            # nightly refresh fetches its ranker.json from this run.
            with tempfile.TemporaryDirectory() as tmp:
                _, gate = nightly_ranker(records, region, model.label_year, Path(tmp), t)
            if t.enabled:
                record_ranker(region.slug, t.run_id if gate.passed else "")
        seconds = time.monotonic() - start
        t.metrics({"train_seconds": seconds, "peak_memory_gb": peak_memory_gb()})
        if info is not None:
            t.report(info, "p_find.json")
    outcome = "not served" if model is None else "registered" if t.enabled else "passed"
    log.info("p_find %s in %.0f s, peak memory %.2f GB", outcome, seconds, peak_memory_gb())
    _write(info or {"model": None}, args.out)


def run_negative_sampling(args: argparse.Namespace) -> None:
    from .negative_sampling import format_sampling, sampling_report

    region = get_region(args.region)
    records, path = _records(args, region)
    years = [int(y) for y in args.holdout_years.split(",")]
    rates = tuple(float(r) for r in args.rates.split(","))
    habitat = None if args.no_habitat else load_habitat(region.slug)
    t = args.tracker
    reports = []
    for year in years:
        with t.run(
            f"gapquest/{region.slug}/negative-sampling",
            f"negative-sampling-{year}",
            _data_tags(region, path, records),
        ):
            cfg = EvalConfig(holdout_year=year, bootstrap=args.bootstrap)
            report = {
                "region": region.slug,
                **sampling_report(records, region.center[0], cfg, rates, habitat),
            }
            t.params({"holdout_year": year, "rates": args.rates, "habitat": habitat is not None})
            for arm in report["arms"]:
                t.metrics({k: v for k, v in arm.items() if isinstance(v, int | float)}, arm["arm"])
            t.report(report, "report.json")
        print(format_sampling(report), flush=True)
        reports.append(report)
    _write(reports if len(reports) > 1 else reports[0], args.out)


def _p_find_model(args, records, region, params, habitat, t: Tracker):
    """Tonight's `p_find` model and its summary: the weekly champion from the MLflow
    registry (registry.py) when it can be served; else trained and gated here, as
    the weekly job does. The path taken is logged and tagged `p_find_source`."""
    if t.enabled and not args.train:
        with t.span("load_p_find") as s:
            loaded = load_champion(region.slug, served_inputs(habitat is not None), habitat)
            _outputs(s, {"reason": loaded.reason})
        if loaded.model is not None or loaded.serve_none:
            served = loaded.model
            kind = (
                "none" if served is None else "habitat" if served.habitat is not None else "learned"
            )
            log.info("p_find from the registry (%s): %s", kind, loaded.reason)
            t.tags({"p_find_source": "registry", "p_find": kind})
            if served is not None:
                t.params(served.summary(), "model")
                t.params({"registry_version": loaded.info["registry_version"]}, "p_find")
            return served, loaded.info, loaded.ranker_run_id or ""
        reason = loaded.reason
    else:
        reason = "tracking is off" if not t.enabled else "--train"
    log.info("p_find: training here (%s)", reason)
    t.tags({"p_find_source": "train", "p_find_fallback": reason})
    return (*_train_and_gate(records, region, params, habitat, t), None)


def _ranker(records, region, label_year, out_dir: Path, t: Tracker, run_id: str | None):
    """The learned ranker for tonight's quests. With the weekly champion (`run_id` not
    None), the ranker the weekly job trained and gated with it: its `ranker.json` from
    that MLflow run, or none if it failed its gate (`run_id` empty). Otherwise it is
    gated and trained here (`nightly_ranker`)."""
    if run_id is None:
        gate = nightly_ranker(records, region, label_year, out_dir, t)[1]
        if t.enabled:  # serve it on the nights until the next weekly training
            record_ranker(region.slug, t.run_id if gate.passed else "")
        return gate
    path = out_dir / "ranker.json"
    if not run_id:
        path.unlink(missing_ok=True)
        log.info("the weekly learned ranker did not pass its gate: the API keeps VOI")
        return GateResult(False, ["weekly ranker gate failed"])
    import mlflow

    model = mlflow.artifacts.load_dict(f"runs:/{run_id}/ranker.json")
    path.write_text(json.dumps(model, separators=(",", ":")))
    t.tags({"ranker_source": "registry"})
    log.info("learned ranker from the weekly run %s; wrote %s", run_id, path)
    return GateResult(True, [], dict(model.get("gate", {}).get("metrics", {})))


def _train_and_gate(
    records, region, params, habitat, t: Tracker, negative_rate: float = learned.NEGATIVE_RATE
):
    """Train `p_find`, run the promotion gates and, with tracking, register the model
    that passed as the region's champion. Returns (model or None, summary)."""
    with t.span("train_p_find") as s:
        model = train_p_find(records, region.center[0], params, negative_rate=negative_rate)
        _outputs(s, model.summary() if model is not None else {"model": None})
    if model is None:
        return None, None
    model, info = _gate_p_find(model, records, region, params, habitat, t)
    if t.enabled:
        record_training(
            region.slug, info, model is not None, info.get("registry_version"), t.run_id
        )
    return model, info


def _gate_p_find(model, records, region, params, habitat, t: Tracker):
    """Run the promotion gates on the latest label year and return the model to serve
    (or None: quests fall back to the gap score) and its summary for quests.json.

    Champion: `model`, trained without habitat. Challenger (when `habitat` is given):
    the same recipe with habitat inputs (and, with `HABITAT_SPECIES_MODEL`, each
    species' habitat model score). Both are tested on the same hold-out pairs; the
    challenger is trained for serving only if it beats the gap model and the
    champion (`promotion.habitat_gate`). Both comparisons go to MLflow."""
    lat0 = region.center[0]
    sdm = HABITAT_SPECIES_MODEL and habitat is not None
    candidate = "habitat_sdm_gbm" if sdm else "habitat_gbm"
    with t.span("promotion_gate", {"holdout_year": model.label_year}) as s:
        start = time.monotonic()
        cfg = EvalConfig(
            holdout_year=model.label_year, params=params, negative_rate=model.negative_rate
        )
        report = evaluate(records, lat0, cfg, habitat, habitat_sdm=sdm)
        gate = promotion_gate(report)
        hgate = habitat_gate(report, candidate) if habitat is not None else None
        seconds = time.monotonic() - start
        _outputs(s, {"gate": gate.to_dict(), "habitat_gate": hgate and hgate.to_dict()})
    t.params(learned.GBM_PARAMS, "gbm")
    t.metrics(gate.metrics, "gate")
    t.metrics({"gate_seconds": seconds})
    scores = {r["scorer"]: r["auc"] for r in report["revisited"]["scores"]}
    t.metrics({"auc": scores["learned_gbm"]}, "holdout.learned_gbm")
    t.tags({"gate": "pass" if gate.passed else "fail"})
    if hgate is not None:
        for name in (n for n in scores if n.startswith("habitat")):
            t.metrics({"auc": scores[name]}, f"holdout.{name}")
        t.params({"habitat_candidate": candidate})
        _log_habitat(t, report, hgate)
    for name, g in (("promotion gate", gate), ("habitat gate", hgate)):
        for note in g.notes if g else []:
            log.info("%s note: %s", name, note)

    served_gate = gate
    if hgate is not None and hgate.passed:
        log.info("habitat gate passed: %s", hgate.metrics)
        with t.span("train_p_find_habitat") as s:
            challenger = train_p_find(
                records,
                lat0,
                params,
                habitat=habitat,
                species_model=sdm,
                negative_rate=model.negative_rate,
            )
            _outputs(s, challenger.summary() if challenger is not None else {"model": None})
        if challenger is not None:
            model, served_gate = challenger, hgate
    elif hgate is not None:
        log.info("habitat gate failed, keeping the model without habitat: %s", hgate.reasons)
    t.params(model.summary(), "model")
    if not served_gate.passed:
        log.warning("promotion gate failed, using the gap score: %s", gate.reasons)
        t.tags({"p_find": "none"})
        return None, {
            **model.summary(),
            "gate": gate.to_dict(),
            "habitat_gate": hgate and hgate.to_dict(),
        }

    log.info("promotion gate passed: %s", served_gate.metrics)
    t.tags({"p_find": "habitat" if model.habitat is not None else "learned"})
    info = {**model.summary(), "gate": gate.to_dict(), "habitat_gate": hgate and hgate.to_dict()}
    version = t.model(
        model.estimator,
        "p_find",
        input_example=model.example,
        registered_name=f"gapquest-p-find-{region.slug}",
        alias="champion",
        trusted_types=TRUSTED_TYPES,
    )
    return model, info | {"mlflow_run_id": t.run_id, "registry_version": version}


def _outputs(span, outputs: dict) -> None:
    """Set a span's outputs; `span` is None when tracking is off."""
    if span is not None:
        span.set_outputs(outputs)


def run_load(args: argparse.Namespace) -> None:
    from .load import load_snapshot

    region = get_region(args.region)
    snapshot = Path(args.snapshot or f"data/processed/{region.slug}")
    if not args.skip_checks:
        payload = json.loads((snapshot / "quests.json").read_text())
        check_quests(pl.DataFrame(payload["quests"], infer_schema_length=None), region)
    result = load_snapshot(snapshot)
    print(
        f"loaded {result.quests:,} quests and {result.cells:,} cells for {result.region} "
        f"(run {result.run_id}, snapshot {result.snapshot_sha256[:12]})"
    )


def run_evaluate(args: argparse.Namespace) -> None:
    region = get_region(args.region)
    records, path = _records(args, region)
    year = args.holdout_year or int(records["year"].max())
    cfg = EvalConfig(
        holdout_year=year, min_holdout_effort=args.min_holdout_effort, bootstrap=args.bootstrap
    )
    habitat = load_habitat(region.slug) if args.habitat or args.habitat_sdm else None
    if (args.habitat or args.habitat_sdm) and habitat is None:
        log.warning("no %s: testing without habitat", habitat_path(region.slug))
    t = args.tracker
    with t.run(
        f"gapquest/{region.slug}/evaluate", f"holdout-{year}", _data_tags(region, path, records)
    ):
        start = time.monotonic()
        report = {
            "region": region.slug,
            "records_file": path.name,
            **evaluate(records, region.center[0], cfg, habitat, args.habitat_sdm),
        }
        report["seconds"] = round(time.monotonic() - start, 1)
        gate = promotion_gate(report)
        report["promotion_gate"] = gate.to_dict()
        hgate = habitat_gate(report, "habitat_sdm_gbm" if args.habitat_sdm else "habitat_gbm")
        if hgate is not None:
            report["habitat_gate"] = hgate.to_dict()
        _log_evaluation(t, report, gate, hgate)
    print(format_report(report))
    for name, g in (("Promotion gate", gate), ("Habitat gate", hgate)):
        if g is None:
            continue
        print(f"{name}: {'PASS' if g.passed else 'FAIL'} {'; '.join(g.reasons)}")
        for note in g.notes:
            print(f"  note: {note}")
    _write(report, args.out)


def run_compare(args: argparse.Namespace) -> None:
    region = get_region(args.region)
    records, path = _records(args, region)
    year = args.test_year or int(records["year"].max())
    cfg = CompareConfig(test_year=year, k=args.k)
    t = args.tracker
    with t.run(
        f"gapquest/{region.slug}/compare-rankers",
        f"rankers-{year}",
        _data_tags(region, path, records),
    ):
        report = compare_rankers(records, region, cfg)
        t.params(cfg.__dict__)
        for name, r in report["rankers"].items():
            t.metrics(r, name)
        t.report(report, "report.json")
    print(format_comparison(report))
    _write(report, args.out)


def run_ranker(args: argparse.Namespace) -> None:
    region = get_region(args.region)
    records, path = _records(args, region)
    year = args.test_year or int(records["year"].max())
    t = args.tracker
    with t.run(
        f"gapquest/{region.slug}/ranker", f"ranker-{year}", _data_tags(region, path, records)
    ):
        test = ranker_test(records, region, year, unvisited=args.unvisited)
        cfg = CompareConfig(test_year=year)
        t.params(cfg.__dict__)
        t.params(RANKER_PARAMS, "ranker")
        t.params({"unvisited": args.unvisited})
        if test.train:
            t.params({k: v for k, v in test.train.items() if k != "params"}, "trained")
        for name, r in test.report["rankers"].items():
            t.metrics(r, name)
        t.metrics(test.gate.metrics, "gate")
        t.tags({"gate": "pass" if test.gate.passed else "fail"})
        t.report(test.to_dict(), "report.json")
        if test.model is not None:
            t.report(test.model, "ranker.json")
    print(format_ranker_test(test))
    _write(test.to_dict(), args.out)


def run_snapshot(args: argparse.Namespace) -> None:
    from .gbif_snapshot import download_regions

    regions = [get_region(s) for s in args.regions.split(",")]
    summary = download_regions(regions, args.years, Path(args.out), args.date, args.threads)
    print(json.dumps(summary, indent=2))


def run_gbif_download(args: argparse.Namespace) -> None:
    from .gbif_download import download_regions

    regions = [get_region(s) for s in args.regions.split(",")]
    keys = dict(k.split("=", 1) for k in args.key)
    summary = download_regions(regions, args.years, Path(args.out), keys)
    print(json.dumps(summary, indent=2))
    failed = [slug for slug, info in summary.items() if "error" in info]
    if failed:
        raise SystemExit(f"GBIF download failed for: {', '.join(failed)}")


def run_habitat(args: argparse.Namespace) -> None:
    region = get_region(args.region)
    habitat = build_habitat(region)
    path = habitat_path(region.slug, Path(args.out))
    path.parent.mkdir(parents=True, exist_ok=True)
    habitat.write_parquet(path, compression="zstd", compression_level=19)
    means = habitat.select(HABITAT_FEATURES).mean().row(0, named=True)
    log.info("wrote %d cells to %s", habitat.height, path)
    print(", ".join(f"{k} {v:.3f}" for k, v in means.items()))


def run_spatial_cv(args: argparse.Namespace) -> None:
    region = get_region(args.region)
    records, path = _records(args, region)
    years = (
        [int(y) for y in args.holdout_years.split(",")]
        if args.holdout_years
        else [int(records["year"].max())]
    )
    block_kms = tuple(float(b) for b in args.block_km.split(","))
    habitat = None if args.no_habitat else load_habitat(region.slug)
    if habitat is not None:
        log.info("habitat covariates: %d cells", habitat.height)
    t = args.tracker
    reports = []
    for year in years:
        with t.run(
            f"gapquest/{region.slug}/spatial-cv",
            f"spatial-cv-{year}",
            _data_tags(region, path, records),
        ):
            report = {
                "region": region.slug,
                **spatial_report(
                    records,
                    region.center[0],
                    EvalConfig(holdout_year=year, bootstrap=args.bootstrap),
                    block_kms,
                    args.folds,
                    habitat,
                ),
            }
            t.params({"holdout_year": year, "folds": args.folds, "block_km": args.block_km})
            for size in report["block_sizes"]:
                tag = f"block_{size['block_km']:g}km"
                t.metrics({row["scorer"]: row["auc"] for row in size["scores"]}, f"auc_{tag}")
            t.report(report, "report.json")
        print(format_spatial(report))
        reports.append(report)
    _write(reports if len(reports) > 1 else reports[0], args.out)


def run_calibration(args: argparse.Namespace) -> None:
    region = get_region(args.region)
    records, path = _records(args, region)
    year = args.test_year or int(records["year"].max())
    t = args.tracker
    with t.run(
        f"gapquest/{region.slug}/calibration",
        f"calibration-{year}",
        _data_tags(region, path, records),
    ):
        report = {"region": region.slug, **calibration_report(records, region.center[0], year)}
        t.params({"test_year": year, "calibration_year": report["calibration_year"]})
        for arm in report["arms"]:
            t.metrics(
                {
                    **{k: arm[k] for k in ("auc", "brier", "log_loss", "ece", "mean_predicted")},
                    "top_predicted": arm["top"]["predicted"],
                    "top_found": arm["top"]["observed"],
                },
                arm["arm"],
            )
        t.report(report, "report.json")
    print(format_calibration(report))
    _write(report, args.out)


def run_export_reports(args: argparse.Namespace) -> None:
    region = get_region(args.region)
    reports = load_reports(_reports_source(args)).filter(pl.col("region") == region.slug)
    quests_path = args.quests or f"data/sample/{region.slug}/quests.json"
    quests = (
        pl.read_parquet(Path(quests_path))
        if quests_path.endswith(".parquet")
        else (pl.DataFrame(json.loads(Path(quests_path).read_text())["quests"]))
    )
    rows = export_darwin_core(reports, quests, region.center[0])
    out = Path(args.out or f"data/processed/{region.slug}/search-reports-dwc.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.write_csv(out)
    absent = int((rows["occurrenceStatus"] == "absent").sum()) if rows.height else 0
    print(f"wrote {rows.height} on-site reports ({absent} absences) to {out}")


def run_inat_status(args: argparse.Namespace) -> None:
    out = update_grades(_reports_source(args))
    print(
        f"checked {out['checked']} iNaturalist observations: "
        f"{out['found']} found, {out['research']} research grade"
    )


def run_detectability(args: argparse.Namespace) -> None:
    region = get_region(args.region)
    records, path = _records(args, region)
    year = args.test_year or int(records["year"].max())
    t = args.tracker
    with t.run(
        f"gapquest/{region.slug}/detectability",
        f"detectability-{year}",
        _data_tags(region, path, records),
    ):
        report = {"region": region.slug, **detectability_report(records, region.center[0], year)}
        t.params({"test_year": year})
        for arm in report["arms"]:
            t.metrics({k: v for k, v in arm.items() if k != "arm"}, arm["arm"])
        t.report(report, "report.json")
    print(format_detectability(report))
    _write(report, args.out)


def run_backtest(args: argparse.Namespace) -> None:
    region = get_region(args.region)
    records, path = _records(args, region)
    last = int(records["year"].max())
    first = args.first_year or int(records["year"].min()) + 4
    years = list(range(first, last + 1))
    t = args.tracker
    with t.run(
        f"gapquest/{region.slug}/backtest",
        f"backtest-{first}-{last}",
        _data_tags(region, path, records),
    ):
        report = backtest(records, region, years)
        t.params({"first_year": first, "last_year": last})
        for row in report["rows"]:
            t.metrics({k: v for k, v in row.items() if k != "year"}, step=row["year"])
        t.metrics({c["claim"]: c["years_held"] / c["years"] for c in report["claims"]}, "held")
        t.report(report, "report.json")
    print(format_backtest(report))
    _write(report, args.out)


def run_pilot_report(args: argparse.Namespace) -> None:
    from .pilot import pilot_report, read_events

    source = args.events or os.environ.get("DATABASE_URL") or str(REPORTS_DB)
    report = pilot_report(read_events(source), exclude=args.exclude)
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)


def run_db_size(args: argparse.Namespace) -> None:
    from .pilot import database_size_mb

    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("db-size needs DATABASE_URL")
    size = database_size_mb(url)
    print(f"database size: {size:.0f} MB (warning above {args.warn_mb:.0f} MB)")
    if size > args.warn_mb:
        # A failed scheduled run makes GitHub send an email: that is the warning.
        print(
            f"::warning::Supabase database is {size:.0f} MB; the free plan allows 500 MB. "
            "Archive old events or move to Pro (docs/experiment-plan.md)."
        )
        raise SystemExit(1)


def run_mlflow_init(args: argparse.Namespace) -> None:
    """Create or upgrade MLflow's tables once, before the region jobs run in
    parallel (MLflow does this on first use, and parallel first uses race)."""
    import mlflow

    from .tracking import check_not_app_database, tracking_uri

    uri = tracking_uri()
    check_not_app_database(uri)
    mlflow.set_tracking_uri(uri)
    mlflow.MlflowClient().search_experiments(max_results=1)
    print("MLflow tracking store is ready")


def run_mlflow_prune(args: argparse.Namespace) -> None:
    from .tracking import prune_models

    pruned = prune_models(keep_days=args.keep_days, dry_run=args.dry_run)
    verb = "would delete" if args.dry_run else "deleted"
    print(
        f"{verb} the files of {len(pruned)} old model versions (kept: last "
        f"{args.keep_days} days, champions, first of each month)"
    )
    for name, version in pruned:
        print(f"  {name} v{version}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="gapquest-jobs")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--track",
        action="store_true",
        help="log the run to MLflow (MLFLOW_TRACKING_URI, default sqlite:///mlflow.db)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refresh", parents=[common], help="fetch records, score gaps, write quests")
    r.add_argument("--region", default="us-nj")
    r.add_argument("--out", default="data/processed")
    r.add_argument("--years", type=int, default=10)
    r.add_argument("--per-year-cap", type=int, default=10_000)
    r.add_argument("--limit", type=int, default=3000, help="max quests to keep")
    r.add_argument("--records", help="use a local records parquet instead of GBIF")
    r.add_argument(
        "--incremental",
        action="store_true",
        help="keep older years from <out>/<region>/records.parquet and download only the "
        "two newest years (and any year it lacks) from GBIF",
    )
    r.add_argument(
        "--monthly",
        help="folder with <region>/records.parquet and download.json from gbif-download: "
        "use those records plus the newest weeks from the search API (falls back to the "
        "search API alone when missing or older than two months)",
    )
    r.add_argument("--no-names", action="store_true", help="skip common-name lookup")
    r.add_argument("--names", action="store_true", help="look up common names even with --records")
    r.add_argument(
        "--source", help="with --records: where the records came from, for the snapshot credit"
    )
    r.add_argument(
        "--skip-checks",
        action="store_true",
        help="skip the data checks (for synthetic test data outside any real region)",
    )
    r.add_argument(
        "--reports",
        help="search reports from the app (sets targeted-search detectability); default: "
        "Supabase if DATABASE_URL is set, else data/reports/reports.sqlite",
    )
    r.add_argument(
        "--no-model", action="store_true", help="skip the learned p_find model (gap score only)"
    )
    r.add_argument(
        "--no-habitat",
        action="store_true",
        help="do not test or serve habitat inputs even if data/habitat/<region>.parquet exists",
    )
    r.add_argument(
        "--no-ranker",
        action="store_true",
        help="skip the learned ranker's gate and training (no ranker.json)",
    )
    r.add_argument(
        "--train",
        action="store_true",
        help="train and gate p_find here even when the weekly champion can be served",
    )
    r.set_defaults(func=refresh)
    tr = sub.add_parser(
        "train",
        parents=[common],
        help="weekly: train and gate p_find, register the champion (with --track)",
    )
    tr.add_argument("--region", default="us-nj")
    tr.add_argument(
        "--records", help="records parquet (default: data/processed/<region>/records.parquet)"
    )
    tr.add_argument(
        "--no-habitat",
        action="store_true",
        help="do not test or serve habitat inputs even if data/habitat/<region>.parquet exists",
    )
    tr.add_argument("--out", help="write the model summary and gate results as JSON here")
    tr.add_argument(
        "--no-ranker", action="store_true", help="skip the learned ranker's gate and training"
    )
    tr.add_argument(
        "--negative-rate",
        type=float,
        default=learned.NEGATIVE_RATE,
        help="share of 'not found' training pairs kept (default: learned.NEGATIVE_RATE)",
    )
    tr.set_defaults(func=run_train)
    ns = sub.add_parser(
        "negative-sampling",
        parents=[common],
        help="hold-out test of training on a weighted sample of the 'not found' pairs",
    )
    ns.add_argument("--region", default="us-nj")
    ns.add_argument(
        "--records", help="records parquet (default: data/sample/<region>/records.parquet)"
    )
    ns.add_argument("--holdout-years", required=True, help="comma-separated years to test on")
    ns.add_argument(
        "--rates", default="0.5,0.25,0.1,0.05", help="comma-separated shares of negatives kept"
    )
    ns.add_argument("--no-habitat", action="store_true", help="test without habitat inputs")
    ns.add_argument("--bootstrap", type=int, default=200, help="bootstrap resamples")
    ns.add_argument("--out", help="write the report as JSON here")
    ns.set_defaults(func=run_negative_sampling)
    ld = sub.add_parser(
        "load", parents=[common], help="load a quest snapshot into Supabase (needs DATABASE_URL)"
    )
    ld.add_argument("--region", default="us-nj")
    ld.add_argument("--snapshot", help="folder with quests.json (default: data/processed/<region>)")
    ld.add_argument("--skip-checks", action="store_true", help="skip the quest data checks")
    ld.set_defaults(func=run_load)
    e = sub.add_parser(
        "evaluate", parents=[common], help="hold-out test of the gap model against baselines"
    )
    e.add_argument("--region", default="us-nj")
    e.add_argument(
        "--records", help="records parquet (default: data/sample/<region>/records.parquet)"
    )
    e.add_argument("--holdout-year", type=int, help="year to hide (default: latest year)")
    e.add_argument("--min-holdout-effort", type=int, default=5)
    e.add_argument(
        "--habitat",
        action="store_true",
        help="also test the learned model with habitat inputs (data/habitat/<region>.parquet)",
    )
    e.add_argument(
        "--habitat-sdm",
        action="store_true",
        help="like --habitat, plus a variant with each species' habitat model score",
    )
    e.add_argument("--bootstrap", type=int, default=200, help="bootstrap resamples")
    e.add_argument("--out", help="write the full report as JSON here")
    e.set_defaults(func=run_evaluate)
    c = sub.add_parser(
        "compare-rankers",
        parents=[common],
        help="weighted vs information-gain ranking on a past year",
    )
    c.add_argument("--region", default="us-nj")
    c.add_argument(
        "--records", help="records parquet (default: data/sample/<region>/records.parquet)"
    )
    c.add_argument("--test-year", type=int, help="year to test on (default: latest year)")
    c.add_argument("--k", type=int, default=10, help="quests per person")
    c.add_argument("--out", help="write the report as JSON here")
    c.set_defaults(func=run_compare)
    rk = sub.add_parser(
        "ranker",
        parents=[common],
        help="offline test and promotion gate of the learned ranker against VOI",
    )
    rk.add_argument("--region", default="us-nj")
    rk.add_argument(
        "--records", help="records parquet (default: data/sample/<region>/records.parquet)"
    )
    rk.add_argument(
        "--test-year", type=int, help="year to test on (default: latest; trains on the year before)"
    )
    rk.add_argument(
        "--unvisited",
        choices=("drop", "zero"),
        default="drop",
        help="training rows: revisited cells only (drop, default) or all candidates, "
        "unvisited ones as grade 0 (zero, a variant)",
    )
    rk.add_argument("--out", help="write the report as JSON here")
    rk.set_defaults(func=run_ranker)
    k = sub.add_parser(
        "calibration", parents=[common], help="test calibration of p_find on a past year"
    )
    k.add_argument("--region", default="us-nj")
    k.add_argument(
        "--records", help="records parquet (default: data/sample/<region>/records.parquet)"
    )
    k.add_argument("--test-year", type=int, help="year to test on (default: latest year)")
    k.add_argument("--out", help="write the report as JSON here")
    k.set_defaults(func=run_calibration)
    sn = sub.add_parser(
        "snapshot",
        parents=[common],
        help="download records for regions from GBIF's AWS snapshot with DuckDB "
        "(needs: uv sync --extra snapshot)",
    )
    sn.add_argument("--regions", default=",".join(REGIONS), help="comma-separated slugs")
    sn.add_argument("--years", type=int, default=10)
    sn.add_argument("--date", help="snapshot date YYYY-MM-01 (default: latest)")
    sn.add_argument("--threads", type=int, help="DuckDB threads (default: all cores)")
    sn.add_argument("--out", default="data/processed")
    sn.set_defaults(func=run_snapshot)
    gd = sub.add_parser(
        "gbif-download",
        parents=[common],
        help="request GBIF occurrence downloads (with DOIs) for regions and convert them "
        "to records (needs GBIF_USER and GBIF_PWD)",
    )
    gd.add_argument("--regions", default=",".join(REGIONS), help="comma-separated slugs")
    gd.add_argument("--years", type=int, default=10)
    gd.add_argument(
        "--key",
        action="append",
        default=[],
        metavar="REGION=KEY",
        help="reuse a download already requested (repeatable), e.g. us-nj=0001234-261214...",
    )
    gd.add_argument("--out", default="data/gbif-download")
    gd.set_defaults(func=run_gbif_download)
    hb = sub.add_parser(
        "habitat",
        parents=[common],
        help="build land cover and elevation per cell (needs: uv sync --extra habitat)",
    )
    hb.add_argument("--region", default="us-nj")
    hb.add_argument("--out", default=str(HABITAT_DIR), help="folder for <region>.parquet")
    hb.set_defaults(func=run_habitat)
    sp = sub.add_parser(
        "spatial-cv",
        parents=[common],
        help="spatial block cross-validation of the learned gap model",
    )
    sp.add_argument("--region", default="us-nj")
    sp.add_argument(
        "--records", help="records parquet (default: data/sample/<region>/records.parquet)"
    )
    sp.add_argument(
        "--holdout-years", help="comma-separated years to test on (default: latest year)"
    )
    sp.add_argument(
        "--block-km",
        default=",".join(f"{b:g}" for b in BLOCK_KM),
        help="comma-separated block sizes in km; 1 = random cross-validation",
    )
    sp.add_argument("--folds", type=int, default=FOLDS)
    sp.add_argument(
        "--no-habitat",
        action="store_true",
        help="skip the habitat models even if data/habitat/<region>.parquet exists",
    )
    sp.add_argument("--bootstrap", type=int, default=200, help="bootstrap resamples")
    sp.add_argument("--out", help="write the report as JSON here")
    sp.set_defaults(func=run_spatial_cv)
    x = sub.add_parser(
        "export-reports",
        parents=[common],
        help="write on-site search reports as Darwin Core presence/absence",
    )
    x.add_argument("--region", default="us-nj")
    x.add_argument("--reports", help="default: Supabase if DATABASE_URL is set, else SQLite")
    x.add_argument(
        "--quests", help="quests file, for scientific names (default: data/sample/<region>)"
    )
    x.add_argument("--out", help="default: data/processed/<region>/search-reports-dwc.csv")
    x.set_defaults(func=run_export_reports)
    n = sub.add_parser(
        "inat-status",
        parents=[common],
        help="look up the quality grade of finds added to iNaturalist",
    )
    n.add_argument("--reports", help="default: Supabase if DATABASE_URL is set, else SQLite")
    n.set_defaults(func=run_inat_status)
    d = sub.add_parser(
        "detectability", parents=[common], help="test per-species detectability on a past year"
    )
    d.add_argument("--region", default="us-nj")
    d.add_argument(
        "--records", help="records parquet (default: data/sample/<region>/records.parquet)"
    )
    d.add_argument("--test-year", type=int, help="year to test on (default: latest year)")
    d.add_argument("--out", help="write the report as JSON here")
    d.set_defaults(func=run_detectability)
    b = sub.add_parser(
        "backtest", parents=[common], help="repeat all offline tests for several hidden years"
    )
    b.add_argument("--region", default="us-nj")
    b.add_argument(
        "--records", help="records parquet (default: data/sample/<region>/records.parquet)"
    )
    b.add_argument(
        "--first-year", type=int, help="first test year (default: first record year + 4)"
    )
    b.add_argument("--out", help="write the report as JSON here")
    b.set_defaults(func=run_backtest)
    pr = sub.add_parser(
        "pilot-report", parents=[common], help="the pilot's analysis (docs/experiment-plan.md)"
    )
    pr.add_argument(
        "--events", help="default: Supabase if DATABASE_URL is set, else the API's SQLite file"
    )
    pr.add_argument(
        "--exclude", nargs="*", default=[], help="install ids to leave out (yours, testers')"
    )
    pr.add_argument("--out", help="write the report as JSON here")
    pr.set_defaults(func=run_pilot_report)
    ds = sub.add_parser(
        "db-size", parents=[common], help="check the database size (needs DATABASE_URL)"
    )
    ds.add_argument("--warn-mb", type=float, default=400, help="fail above this size")
    ds.set_defaults(func=run_db_size)
    mi = sub.add_parser("mlflow-init", parents=[common], help="create or upgrade MLflow's tables")
    mi.set_defaults(func=run_mlflow_init)
    mp = sub.add_parser(
        "mlflow-prune",
        parents=[common],
        help="delete old model files from MLflow (needs MLFLOW_TRACKING_URI)",
    )
    mp.add_argument("--keep-days", type=int, default=30, help="keep every model this recent")
    mp.add_argument("--dry-run", action="store_true", help="list, do not delete")
    mp.set_defaults(func=run_mlflow_prune)
    args = parser.parse_args(argv)
    args.tracker = Tracker(enabled=args.track)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
