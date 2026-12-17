"""Spatial block cross-validation of the learned gap model.

The hold-out test (evaluate.py) trains on one year and tests on the next, in the
same places. Ecologists also ask a second question: does the model work in places
it has never seen? Nearby cells are alike (spatial autocorrelation), so a model
tested next to where it was trained can look better than it is, and confidence
intervals that treat 1 km cells as independent are too narrow.

Two checks answer this:

* **Blocked cross-validation.** The map is cut into square blocks (5, 10 or 25 km).
  Blocks are dealt at random into `folds` groups. For each group, the model is
  trained only on pairs in the other blocks and predicts pairs in this group's
  blocks. The pooled predictions (`learned_gbm_blocked`) never come from a model
  that saw labels from the same block. The features of a pair still use earlier
  records from anywhere, as they would for a real quest; only the training labels
  are held apart.
  A 1 km "block" is a single cell, which makes this ordinary random
  cross-validation: the control that shows how much of any drop comes from
  training on 4/5 of the data rather than from unseen places.
* **Block bootstrap.** Comparisons resample whole blocks instead of single cells,
  so the 95% intervals allow for neighbouring cells being alike.

With a habitat table (habitat.py), two more models are tested the same way: the
learned model with habitat inputs, and the habitat-only species model (sdm.py).
Every scorer is then also judged within species (evaluate.per_species_auc), which
asks only *where* a species will be found.

The model has no coordinates among its inputs, so a small gap between the blocked
and the 1 km (random) AUC is expected; a large one would mean the model learned
something local that does not transfer.
"""

from __future__ import annotations

import polars as pl

from . import learned
from .evaluate import (
    EvalConfig,
    average_precision,
    build_pairs,
    paired_bootstrap,
    per_species_auc,
    per_species_compare,
    roc_auc,
)
from .habitat import HABITAT_FEATURES
from .sdm import add_habitat_sdm

BLOCK_KM = (1.0, 5.0, 10.0, 25.0)  # 1 km = random cross-validation (control)
FOLDS = 5
SCORERS = (
    "learned_gbm",
    "learned_gbm_blocked",
    "learned_logistic",
    "learned_logistic_blocked",
    "gap_model",
    "neighbours_only",
    "common_species",
)
# With habitat (habitat.py): the learned model with habitat inputs, and the
# habitat-only species model (sdm.py).
HABITAT_SCORERS = ("habitat_gbm", "habitat_gbm_blocked", "habitat_logistic_blocked", "habitat_sdm")
HABITAT_INPUTS = (*HABITAT_FEATURES, "habitat_sdm_filled")
# Judged within species: can it tell *where* a species will be newly recorded?
PER_SPECIES = (
    "learned_gbm_blocked",
    "habitat_gbm_blocked",
    "habitat_sdm",
    "neighbours_only",
    "gap_model",
    "common_species",
)
KEYS = ["species_key", "cx", "cy"]


def add_blocks(pairs: pl.DataFrame, block_km: float, cell_km: float) -> pl.DataFrame:
    """Add block indices `bx`, `by`: which `block_km` square each cell falls in."""
    size = max(1, round(block_km / cell_km))
    return pairs.with_columns(
        (pl.col("cx") // size).alias("bx"),
        (pl.col("cy") // size).alias("by"),
    )


def fold_map(*frames: pl.DataFrame, folds: int, seed: int) -> pl.DataFrame:
    """Deal every block seen in `frames` at random into `folds` groups. One map is
    shared by training and test pairs, so a block is in the same fold in both."""
    return (
        pl.concat([f.select("bx", "by") for f in frames])
        .unique()
        .sort("bx", "by")
        .with_columns(pl.int_range(pl.len()).shuffle(seed=seed).alias("order"))
        .with_columns((pl.col("order") % folds).alias("fold"))
        .drop("order")
    )


def _predict(models: learned.LearnedGapModels, pairs: pl.DataFrame, prefix: str, suffix: str):
    out = models.predict(pairs.select(*KEYS, *_inputs(models)))
    return out.select(
        *KEYS,
        pl.col("learned_gbm").alias(f"{prefix}_gbm{suffix}"),
        pl.col("learned_logistic").alias(f"{prefix}_logistic{suffix}"),
    )


def _inputs(models: learned.LearnedGapModels) -> list[str]:
    return [c for c in (*models.numeric, "group") if c not in KEYS]


def blocked_predictions(
    train_pairs: pl.DataFrame,
    test_pairs: pl.DataFrame,
    folds: int,
    seed: int,
    extra: tuple[str, ...] = (),
    prefix: str = "learned",
) -> pl.DataFrame:
    """Test pairs with `<prefix>_gbm_blocked` and `<prefix>_logistic_blocked`: each
    predicted by a model trained without labels from its own fold's blocks."""
    out = []
    for f in range(folds):
        test = test_pairs.filter(pl.col("fold") == f)
        if test.is_empty():
            continue
        models = learned.fit(train_pairs.filter(pl.col("fold") != f), seed, extra)
        out.append(_predict(models, test, prefix, "_blocked"))
    return test_pairs.join(pl.concat(out), on=KEYS, how="left")


def add_habitat(
    pairs: pl.DataFrame, train: pl.DataFrame, habitat: pl.DataFrame, lat0: float, cell_km: float
) -> pl.DataFrame:
    """Join habitat covariates (cells without them get the regional mean) and each
    species' habitat suitability from records in `train`."""
    means = habitat.select(HABITAT_FEATURES).mean().row(0, named=True)
    pairs = pairs.join(habitat.select("cx", "cy", *HABITAT_FEATURES), on=["cx", "cy"], how="left")
    pairs = pairs.with_columns(pl.col(f).fill_null(means[f]) for f in HABITAT_FEATURES)
    pairs = add_habitat_sdm(pairs, train, habitat, lat0, cell_km)
    fill = pairs["habitat_sdm"].mean()
    return pairs.with_columns(
        pl.col("habitat_sdm")
        .fill_null(fill if fill is not None else 0.0)
        .alias("habitat_sdm_filled")
    )


def _compare(df: pl.DataFrame, a: str, b: str, by_block: bool, cfg: EvalConfig) -> dict:
    unit = ("bx", "by") if by_block else ("cx", "cy")
    return {
        "resample": "block" if by_block else "cell",
        **paired_bootstrap(df, a, b, cfg.bootstrap, cfg.seed, unit=unit),
    }


def _scores(df: pl.DataFrame, scorers: tuple[str, ...]) -> list[dict]:
    return [
        {
            "scorer": s,
            "auc": roc_auc(df[s].fill_null(float("-inf")), df["label"]),
            "average_precision": average_precision(df[s].fill_null(float("-inf")), df["label"]),
        }
        for s in scorers
    ]


def spatial_report(
    records: pl.DataFrame,
    lat0: float,
    cfg: EvalConfig,
    block_kms: tuple[float, ...] = BLOCK_KM,
    folds: int = FOLDS,
    habitat: pl.DataFrame | None = None,
) -> dict:
    """Blocked cross-validation and block-bootstrap comparisons for one hold-out
    year, at each block size. Training labels come from the year before, as in
    the standard hold-out test. With `habitat`, the habitat models are added and
    every scorer is also judged within species."""
    cell_km = cfg.params.cell_km
    effort = pl.col("holdout_effort") >= cfg.min_holdout_effort
    pairs, train_records, _ = build_pairs(records, lat0, cfg.holdout_year, cfg)
    train_pairs, older_records, _ = build_pairs(records, lat0, cfg.holdout_year - 1, cfg)
    pairs, train_pairs = pairs.filter(effort), train_pairs.filter(effort)
    pairs = pairs.join(_predict(learned.fit(train_pairs, cfg.seed), pairs, "learned", ""), on=KEYS)
    scorers = SCORERS
    if habitat is not None:
        pairs = add_habitat(pairs, train_records, habitat, lat0, cell_km)
        train_pairs = add_habitat(train_pairs, older_records, habitat, lat0, cell_km)
        model = learned.fit(train_pairs, cfg.seed, HABITAT_INPUTS)
        pairs = pairs.join(_predict(model, pairs, "habitat", ""), on=KEYS)
        scorers = SCORERS + HABITAT_SCORERS

    sizes = []
    for block_km in block_kms:
        test = add_blocks(pairs, block_km, cell_km)
        train = add_blocks(train_pairs, block_km, cell_km)
        folds_of = fold_map(test, train, folds=folds, seed=cfg.seed)
        test = test.join(folds_of, on=["bx", "by"], how="left")
        train = train.join(folds_of, on=["bx", "by"], how="left")
        test = blocked_predictions(train, test, folds, cfg.seed)
        pairs_compared = [
            ("learned_gbm_blocked", "common_species"),
            ("learned_gbm_blocked", "gap_model"),
            ("learned_gbm", "learned_gbm_blocked"),
        ]
        size = {"block_km": block_km, "blocks": test.select("bx", "by").unique().height}
        if habitat is not None:
            test = blocked_predictions(train, test, folds, cfg.seed, HABITAT_INPUTS, "habitat")
            pairs_compared += [
                ("habitat_gbm_blocked", "learned_gbm_blocked"),
                ("habitat_gbm_blocked", "common_species"),
            ]
            size["per_species"] = [per_species_auc(test, s) for s in PER_SPECIES]
            size["per_species_comparisons"] = [
                per_species_compare(test, a, b, seed=cfg.seed)
                for a, b in (
                    ("habitat_sdm", "neighbours_only"),
                    ("habitat_gbm_blocked", "learned_gbm_blocked"),
                    ("habitat_gbm_blocked", "neighbours_only"),
                )
            ]
        size["scores"] = _scores(test, scorers)
        size["comparisons"] = [
            _compare(test, a, b, by_block, cfg)
            for a, b in pairs_compared
            for by_block in (False, True)
        ]
        sizes.append(size)

    return {
        "holdout_year": cfg.holdout_year,
        "folds": folds,
        "min_holdout_effort": cfg.min_holdout_effort,
        "seed": cfg.seed,
        "habitat": habitat is not None,
        "pairs": pairs.height,
        "cells": pairs.select("cx", "cy").unique().height,
        "new_records": int(pairs["label"].sum()),
        "block_sizes": sizes,
    }


def format_spatial(report: dict) -> str:
    lines = [
        f"Spatial block CV, hold-out {report['holdout_year']}: {report['pairs']} pairs in "
        f"{report['cells']} revisited cells, {report['new_records']} new records, "
        f"{report['folds']} folds",
    ]
    for size in report["block_sizes"]:
        lines.append(f"\n{size['block_km']:g} km blocks ({size['blocks']} blocks)")
        lines.append(f"  {'scorer':<26}{'AUC':>7}{'AP':>8}")
        for row in size["scores"]:
            lines.append(f"  {row['scorer']:<26}{row['auc']:>7.3f}{row['average_precision']:>8.3f}")
        for c in size["comparisons"]:
            lo, hi = c["ci95"]
            lines.append(
                f"  {c['a']} - {c['b']} ({c['resample']}): {c['auc_difference']:+.3f} "
                f"[{lo:+.3f}, {hi:+.3f}]"
            )
        if "per_species" in size:
            lines.append("  within species (mean AUC over species with 3+ new records):")
            for row in size["per_species"]:
                lines.append(
                    f"    {row['scorer']:<26}{row['mean_auc']:>7.3f}  ({row['species']} species)"
                )
            for c in size["per_species_comparisons"]:
                lo, hi = c["ci95"]
                lines.append(
                    f"    {c['a']} - {c['b']}: {c['auc_difference']:+.3f} [{lo:+.3f}, {hi:+.3f}], "
                    f"{c['species']} species"
                )
    return "\n".join(lines)
