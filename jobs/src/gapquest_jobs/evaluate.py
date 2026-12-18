"""Hold-out evaluation of the gap model.

Question: when the model says "species s is probably in cell c but unrecorded",
is it right? We cannot visit every cell, so we use time as the test:

1. Fit the gap model on records before the hold-out year.
2. Label each scored (species, cell) pair 1 if s was recorded in c during the
   hold-out year (a *new* species-in-cell record), else 0.
3. Rank the pairs by each scorer and measure how well the new records rise to the
   top: ROC AUC, average precision and precision@k.

New records also depend on where people happened to look. The main setting
("revisited") therefore keeps only cells with at least `min_holdout_effort`
records in the hold-out year, so the question becomes: when someone did look,
did they find what the model predicted? The "all" setting keeps every pair.

Baselines, all scored on the same candidate pairs:

* random: a seeded random score.
* least_surveyed: cells with the fewest records first, the classic effort-only
  "go where nobody has looked" rule used by incentive schemes such as Avicaching.
* neighbours_only: the model's prior psi, ignoring how much the cell was surveyed.
* common_species: species with the most records region-wide first.

Two versions of the gap model are compared: `gap_model` counts every record in a
cell as survey effort; `gap_model_by_class` counts only records of the species'
own taxonomic class (bird checklists are not a search for plants). Pairs that
the per-class model does not score (no records of that class in the cell) get 0.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np
import polars as pl

from . import learned
from .gaps import GapParams, score_gaps
from .grid import add_cells

SCORERS = (
    "learned_gbm",
    "learned_logistic",
    "gap_model_by_class",
    "gap_model",
    "neighbours_only",
    "common_species",
    "least_surveyed",
    "random",
)


@dataclass(frozen=True)
class EvalConfig:
    holdout_year: int
    min_holdout_effort: int = 5
    ks: tuple[int, ...] = (100, 500, 1000)
    seed: int = 7
    bootstrap: int = 200
    params: GapParams = field(default_factory=GapParams)
    # Share of "not found" training pairs kept (learned.sample_negatives); 1 = all.
    # The nightly gate uses learned.NEGATIVE_RATE, the rate production trains with.
    negative_rate: float = 1.0


def label_pairs(
    gaps: pl.DataFrame, holdout: pl.DataFrame, lat0: float, cell_km: float
) -> pl.DataFrame:
    """Add `label` (new record in hold-out) and `holdout_effort` to scored pairs."""
    rec = add_cells(holdout.select("species_key", "lat", "lon"), lat0, cell_km)
    found = rec.select("species_key", "cx", "cy").unique().with_columns(pl.lit(1).alias("label"))
    effort = rec.group_by("cx", "cy").agg(pl.len().alias("holdout_effort"))
    return (
        gaps.join(found, on=["species_key", "cx", "cy"], how="left")
        .join(effort, on=["cx", "cy"], how="left")
        .with_columns(pl.col("label").fill_null(0), pl.col("holdout_effort").fill_null(0))
    )


def add_features(pairs: pl.DataFrame, train: pl.DataFrame, lat0: float, cell_km: float):
    """Inputs for the learned model, all computed from training-period records."""
    rec = add_cells(train, lat0, cell_km)
    group = pl.col("class_name") if "class_name" in rec.columns else pl.lit("all")
    species = rec.group_by("species_key").agg(
        pl.len().cast(pl.Float64).alias("species_records"),
        pl.struct("cx", "cy").n_unique().alias("species_cells"),
        group.fill_null("other").mode().first().alias("group"),
    )
    cells = rec.group_by("cx", "cy").agg(pl.col("species_key").n_unique().alias("cell_richness"))
    return (
        pairs.join(species, on="species_key", how="left")
        .join(cells, on=["cx", "cy"], how="left")
        .with_columns(
            pl.col("effort").log1p().alias("log_effort"),
            pl.col("species_records").fill_null(0.0).log1p().alias("log_species_records"),
            pl.col("species_cells").fill_null(0).log1p().alias("log_species_cells"),
            pl.col("cell_richness").fill_null(0).log1p().alias("log_cell_richness"),
            pl.col("group").fill_null("other"),
        )
    )


def add_baseline_scores(pairs: pl.DataFrame, seed: int) -> pl.DataFrame:
    return pairs.with_columns(
        pl.col("gap").alias("gap_model"),
        pl.col("psi").alias("neighbours_only"),
        pl.col("species_records").fill_null(0.0).alias("common_species"),
        (-pl.col("effort")).alias("least_surveyed"),
    ).with_columns(
        pl.int_range(pl.len()).shuffle(seed=seed).cast(pl.Float64).alias("random"),
    )


def roc_auc(scores: pl.Series, labels: pl.Series) -> float:
    """Rank-based ROC AUC (Mann-Whitney U), ties get average ranks."""
    df = pl.DataFrame({"s": scores, "y": labels}).with_columns(
        pl.col("s").rank("average").alias("r")
    )
    n_pos = int(df["y"].sum())
    n_neg = df.height - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = float(df.filter(pl.col("y") == 1)["r"].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def average_precision(scores: pl.Series, labels: pl.Series) -> float:
    df = (
        pl.DataFrame({"s": scores, "y": labels})
        .sort("s", descending=True, maintain_order=True)
        .with_columns(pl.col("y").cum_sum().alias("tp"), pl.int_range(1, pl.len() + 1).alias("k"))
    )
    n_pos = int(df["y"].sum())
    if n_pos == 0:
        return float("nan")
    return (
        float(df.filter(pl.col("y") == 1).select((pl.col("tp") / pl.col("k")).sum()).item()) / n_pos
    )


def per_species_auc(pairs: pl.DataFrame, scorer: str, min_positives: int = 3) -> dict:
    """AUC computed within each species, then averaged: can the scorer tell *where*
    a species will be newly recorded? Ranking species against each other (which
    commonness does well) earns nothing here; a score that is constant within a
    species gets 0.5. Species with fewer than `min_positives` new records, or with
    no score, are left out."""
    rows = []
    for (species,), df in pairs.drop_nulls(scorer).group_by("species_key"):
        pos = int(df["label"].sum())
        if pos >= min_positives and pos < df.height:
            rows.append((species, roc_auc(df[scorer], df["label"])))
    aucs = pl.Series([a for _, a in rows], dtype=pl.Float64)
    return {
        "scorer": scorer,
        "species": len(rows),
        "mean_auc": float(aucs.mean()) if len(rows) else float("nan"),
        "median_auc": float(aucs.median()) if len(rows) else float("nan"),
    }


def per_species_compare(
    pairs: pl.DataFrame,
    a: str,
    b: str,
    n: int = 1000,
    seed: int = 7,
    min_positives: int = 3,
) -> dict:
    """Mean per-species AUC(a) - AUC(b) over species both score, with a 95%
    interval from resampling species."""
    rows = []
    for _, df in pairs.drop_nulls([a, b]).group_by("species_key"):
        pos = int(df["label"].sum())
        if pos >= min_positives and pos < df.height:
            rows.append(roc_auc(df[a], df["label"]) - roc_auc(df[b], df["label"]))
    d = np.array(rows)
    if not len(d):
        return {
            "a": a,
            "b": b,
            "species": 0,
            "auc_difference": float("nan"),
            "ci95": [float("nan")] * 2,
        }
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return {
        "a": a,
        "b": b,
        "species": len(d),
        "auc_difference": float(d.mean()),
        "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "share_species_a_better": float((d > 0).mean()),
    }


def precision_at_k(scores: pl.Series, labels: pl.Series, k: int) -> float:
    df = pl.DataFrame({"s": scores, "y": labels}).sort("s", descending=True, maintain_order=True)
    k = min(k, df.height)
    return float(df.head(k)["y"].sum()) / k if k else float("nan")


def paired_bootstrap(
    pairs: pl.DataFrame,
    a: str,
    b: str,
    n: int = 200,
    seed: int = 7,
    unit: tuple[str, ...] = ("cx", "cy"),
) -> dict:
    """AUC(a) - AUC(b) with a 95% interval, resampling whole cells with replacement
    (pairs in one cell are not independent). `unit` can name larger blocks instead
    (spatial_cv.py), because neighbouring cells are not independent either."""
    unit = list(unit)
    cells = pairs.select(unit).unique().sort(unit)
    diffs = []
    for i in range(n):
        sample = cells.sample(n=cells.height, with_replacement=True, seed=seed + i)
        boot = sample.join(pairs, on=unit, how="inner")
        diffs.append(roc_auc(boot[a], boot["label"]) - roc_auc(boot[b], boot["label"]))
    d = pl.Series(diffs).drop_nans().sort()
    return {
        "a": a,
        "b": b,
        "auc_difference": roc_auc(pairs[a], pairs["label"]) - roc_auc(pairs[b], pairs["label"]),
        "ci95": [float(d.quantile(0.025)), float(d.quantile(0.975))],
        "share_a_better": float((d > 0).mean()),
        "resamples": d.len(),
    }


def score_table(
    pairs: pl.DataFrame, ks: tuple[int, ...], scorers: tuple[str, ...] = SCORERS
) -> list[dict]:
    rows = []
    for name in scorers:
        row = {
            "scorer": name,
            "auc": roc_auc(pairs[name], pairs["label"]),
            "average_precision": average_precision(pairs[name], pairs["label"]),
        }
        for k in ks:
            row[f"precision_at_{k}"] = precision_at_k(pairs[name], pairs["label"], k)
        rows.append(row)
    return rows


def build_pairs(records: pl.DataFrame, lat0: float, label_year: int, cfg: EvalConfig):
    """Scored (species, cell) pairs from records before `label_year`, labelled with
    new records in `label_year`, with features and baseline scores."""
    train = records.filter(pl.col("year") < label_year)
    holdout = records.filter(pl.col("year") == label_year)
    gaps = score_gaps(train, lat0, cfg.params)
    by_class = score_gaps(train, lat0, replace(cfg.params, effort_group="class_name")).select(
        "species_key", "cx", "cy", pl.col("gap").alias("gap_model_by_class")
    )
    pairs = label_pairs(gaps, holdout, lat0, cfg.params.cell_km)
    pairs = add_baseline_scores(add_features(pairs, train, lat0, cfg.params.cell_km), cfg.seed)
    return (
        pairs.join(by_class, on=["species_key", "cx", "cy"], how="left").with_columns(
            pl.col("gap_model_by_class").fill_null(0.0)
        ),
        train,
        holdout,
    )


KEYS = ["species_key", "cx", "cy"]


def _habitat_model(
    pairs: pl.DataFrame, train_pairs: pl.DataFrame, extra: tuple[str, ...], name: str, seed: int
) -> tuple[pl.DataFrame, learned.LearnedGapModels]:
    """Train the learned model with `extra` inputs and add its score to `pairs` as
    `name`."""
    models = learned.fit(train_pairs, seed, extra)
    cols = [c for c in (*models.numeric, "group") if c not in KEYS]
    scored = models.predict(pairs.select(*KEYS, *cols)).select(
        *KEYS, pl.col("learned_gbm").alias(name)
    )
    return pairs.join(scored, on=KEYS, how="left"), models


def evaluate(
    records: pl.DataFrame,
    lat0: float,
    cfg: EvalConfig,
    habitat: pl.DataFrame | None = None,
    habitat_sdm: bool = False,
) -> dict:
    """Fit on years before `cfg.holdout_year`, test on that year. The learned models
    train on the year before (features before Y-1, labels in Y-1).

    With a `habitat` table (habitat.py), the learned model is also trained with the
    habitat covariates as extra inputs (`habitat_gbm`) and compared with the gap
    model and with the learned model without habitat: the nightly job serves it only
    if it beats both (see promotion.py). With `habitat_sdm`, a third variant also gets
    each species' habitat model score (`habitat_sdm_gbm`, sdm.py), to measure whether
    that score is worth its cost."""
    pairs, train, holdout = build_pairs(records, lat0, cfg.holdout_year, cfg)
    train_pairs, older, _ = build_pairs(records, lat0, cfg.holdout_year - 1, cfg)
    train_pairs = train_pairs.filter(pl.col("holdout_effort") >= cfg.min_holdout_effort)
    train_pairs = learned.sample_negatives(train_pairs, cfg.negative_rate, cfg.seed)

    models = learned.fit(train_pairs, cfg.seed)
    pairs = models.predict(pairs)
    revisited = pairs.filter(pl.col("holdout_effort") >= cfg.min_holdout_effort)
    scorers = SCORERS
    extra_report: dict = {}
    comparisons = [("learned_gbm", other) for other in ("common_species", "gap_model")]
    comparisons.append(("learned_gbm", "learned_logistic"))
    if habitat is not None:
        from .habitat import HABITAT_FEATURES, add_habitat_covariates

        start = time.monotonic()
        # Habitat models score the revisited pairs only: the gate uses nothing else,
        # and all pairs (several million with full GBIF data) would double memory.
        revisited = add_habitat_covariates(revisited, habitat)
        train_pairs = add_habitat_covariates(train_pairs, habitat)
        revisited, hmodels = _habitat_model(
            revisited, train_pairs, HABITAT_FEATURES, "habitat_gbm", cfg.seed
        )
        scorers = (*scorers, "habitat_gbm")
        comparisons += [
            ("habitat_gbm", "gap_model"),
            ("habitat_gbm", "learned_gbm"),
            ("habitat_gbm", "common_species"),
        ]
        extra_report["habitat_model"] = {
            "inputs": list(HABITAT_FEATURES),
            "gbm_iterations": int(hmodels.gbm.n_iter_),
            "seconds": round(time.monotonic() - start, 1),
        }
        if habitat_sdm:
            from .sdm import HABITAT_INPUTS, add_habitat

            start = time.monotonic()
            revisited = add_habitat(revisited, train, habitat, lat0, cfg.params.cell_km)
            train_pairs = add_habitat(train_pairs, older, habitat, lat0, cfg.params.cell_km)
            sdm_seconds = time.monotonic() - start
            revisited, smodels = _habitat_model(
                revisited, train_pairs, HABITAT_INPUTS, "habitat_sdm_gbm", cfg.seed
            )
            scorers = (*scorers, "habitat_sdm_gbm")
            comparisons += [
                ("habitat_sdm_gbm", "gap_model"),
                ("habitat_sdm_gbm", "learned_gbm"),
                ("habitat_sdm_gbm", "habitat_gbm"),
            ]
            extra_report["habitat_sdm_model"] = {
                "inputs": list(HABITAT_INPUTS),
                "gbm_iterations": int(smodels.gbm.n_iter_),
                "species_model_seconds": round(sdm_seconds, 1),
                "seconds": round(time.monotonic() - start, 1),
            }

    def summary(df: pl.DataFrame, scorers: tuple[str, ...]) -> dict:
        positives = int(df["label"].sum())
        return {
            "pairs": df.height,
            "cells": df.select("cx", "cy").unique().height,
            "new_records": positives,
            "base_rate": positives / df.height if df.height else float("nan"),
            "scores": score_table(df, cfg.ks, scorers),
        }

    report = {
        "holdout_year": cfg.holdout_year,
        "train_records": train.height,
        "holdout_records": holdout.height,
        "train_years": [int(train["year"].min()), int(train["year"].max())],
        "min_holdout_effort": cfg.min_holdout_effort,
        "seed": cfg.seed,
        "params": {k: getattr(cfg.params, k) for k in cfg.params.__dataclass_fields__},
        "learned_model": {
            "train_label_year": cfg.holdout_year - 1,
            "train_pairs": train_pairs.height,
            "train_positives": int(train_pairs["label"].sum()),
            "negative_rate": cfg.negative_rate,
            "features": list(learned.FEATURES),
            "gbm_iterations": int(models.gbm.n_iter_),
            "feature_importance": learned.feature_importance(models, revisited, cfg.seed),
        },
        **extra_report,
        "revisited": summary(revisited, scorers),
        "all": summary(pairs, SCORERS),
        "comparisons_revisited": [
            paired_bootstrap(revisited, a, b, cfg.bootstrap, cfg.seed) for a, b in comparisons
        ],
    }
    if habitat is not None:
        within = ["learned_gbm", "habitat_gbm", "neighbours_only"]
        within_pairs = [("habitat_gbm", "learned_gbm")]
        if habitat_sdm:
            within[2:2] = ["habitat_sdm_gbm", "habitat_sdm"]
            within_pairs += [("habitat_sdm_gbm", "learned_gbm"), ("habitat_sdm_gbm", "habitat_gbm")]
        report["within_species_revisited"] = {
            "scores": [per_species_auc(revisited, s) for s in within],
            "comparisons": [
                per_species_compare(revisited, a, b, seed=cfg.seed) for a, b in within_pairs
            ],
        }
    return report


def format_report(report: dict) -> str:
    lines = [
        f"Hold-out year {report['holdout_year']}: trained on {report['train_records']:,} records "
        f"({report['train_years'][0]}-{report['train_years'][1]}), "
        f"tested on {report['holdout_records']:,}.",
    ]
    for setting, title in (
        ("revisited", f"Cells revisited in hold-out (>= {report['min_holdout_effort']} records)"),
        ("all", "All scored pairs"),
    ):
        s = report[setting]
        ks = [k for k in s["scores"][0] if k.startswith("precision_at_")]
        lines += [
            "",
            f"{title}: {s['pairs']:,} pairs in {s['cells']:,} cells, "
            f"{s['new_records']:,} new records (base rate {s['base_rate']:.2%})",
            f"{'scorer':<20}{'AUC':>7}{'AP':>8}"
            + "".join(f"{'P@' + k.split('_')[-1]:>9}" for k in ks),
        ]
        for r in s["scores"]:
            lines.append(
                f"{r['scorer']:<20}{r['auc']:>7.3f}{r['average_precision']:>8.3f}"
                + "".join(f"{r[k]:>9.3f}" for k in ks)
            )
    comps = report.get("comparisons_revisited", [])
    if comps:
        lines += ["", "AUC differences, revisited cells (95% interval, cells resampled):"]
        lines += [
            f"  {c['a']} - {c['b']:<18}{c['auc_difference']:>+8.3f}  "
            f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]  better in {c['share_a_better']:.0%}"
            for c in comps
        ]
    within = report.get("within_species_revisited")
    if within:
        lines += [
            "",
            "Within species, revisited cells (mean AUC over species with 3+ new records):",
        ]
        lines += [
            f"  {r['scorer']:<20}{r['mean_auc']:>7.3f}  ({r['species']} species)"
            for r in within["scores"]
        ]
        lines += [
            f"  {c['a']} - {c['b']:<18}{c['auc_difference']:>+8.3f}  "
            f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}], {c['species']} species"
            for c in within["comparisons"]
        ]
    m = report.get("learned_model")
    if m:
        lines += [
            "",
            f"Learned models trained on {m['train_pairs']:,} pairs "
            f"({m['train_positives']:,} new records in {m['train_label_year']}). "
            "GBM permutation importance (AUC drop, revisited cells):",
        ]
        lines += [f"  {r['feature']:<22}{r['auc_drop']:>8.3f}" for r in m["feature_importance"]]
    return "\n".join(lines)
