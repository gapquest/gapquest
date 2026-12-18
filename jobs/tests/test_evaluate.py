import math
import random

import polars as pl
import pytest
from gapquest_jobs.evaluate import (
    SCORERS,
    EvalConfig,
    average_precision,
    evaluate,
    paired_bootstrap,
    precision_at_k,
    roc_auc,
)

from .conftest import LAT0, cell_point


def test_auc_perfect_inverse_and_ties():
    y = pl.Series([0, 0, 1, 1])
    assert roc_auc(pl.Series([0.1, 0.2, 0.8, 0.9]), y) == pytest.approx(1.0)
    assert roc_auc(pl.Series([0.9, 0.8, 0.2, 0.1]), y) == pytest.approx(0.0)
    assert roc_auc(pl.Series([0.5, 0.5, 0.5, 0.5]), y) == pytest.approx(0.5)
    assert math.isnan(roc_auc(pl.Series([0.1, 0.2]), pl.Series([0, 0])))


def test_average_precision_and_precision_at_k():
    s = pl.Series([0.9, 0.8, 0.7, 0.6])
    y = pl.Series([1, 0, 1, 0])
    assert average_precision(s, y) == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert precision_at_k(s, y, 2) == pytest.approx(0.5)
    assert precision_at_k(s, y, 10) == pytest.approx(0.5)


def _records() -> pl.DataFrame:
    """Synthetic region: 12x12 cells, 30 species of very different commonness,
    2018-2022. Each species lives in a random subset of cells; each year every cell
    gets a few records drawn from the species living there, weighted by commonness.
    Common species therefore show up in new cells more often, which a learned model
    can pick up."""
    rng = random.Random(3)
    weight = {s: 0.8**s for s in range(1, 31)}
    lives = {
        (cx, cy): [s for s in weight if rng.random() < 0.15 + 0.6 * weight[s]]
        for cx in range(12)
        for cy in range(12)
    }
    rows = []
    for year in range(2018, 2023):
        for (cx, cy), present in lives.items():
            if not present:
                continue
            w = [weight[s] for s in present]
            for s in rng.choices(present, weights=w, k=rng.randint(2, 10)):
                lat, lon = cell_point(4000 + cx, 4500 + cy)
                rows.append((s, lat, lon, year, "Aves" if s % 2 else "Insecta"))
    return pl.DataFrame(
        rows, schema=["species_key", "lat", "lon", "year", "class_name"], orient="row"
    )


def test_evaluate_trains_and_compares_scorers():
    records = _records()
    cfg = EvalConfig(holdout_year=2022, min_holdout_effort=1, ks=(10, 50), bootstrap=20)
    report = evaluate(records, LAT0, cfg)
    assert report["train_records"] + report["holdout_records"] == records.height
    s = report["revisited"]
    assert s["new_records"] > 0
    assert [r["scorer"] for r in s["scores"]] == list(SCORERS)
    auc = {r["scorer"]: r["auc"] for r in s["scores"]}
    assert auc["learned_gbm"] > 0.6
    assert auc["learned_gbm"] > auc["random"]
    m = report["learned_model"]
    assert m["train_label_year"] == 2021 and m["train_positives"] > 0
    assert {r["feature"] for r in m["feature_importance"]} == set(m["features"])
    comp = report["comparisons_revisited"][0]
    assert comp["ci95"][0] <= comp["auc_difference"] <= comp["ci95"][1]


def test_paired_bootstrap_detects_a_clear_winner():
    rows = []
    for c in range(30):
        for i in range(20):
            y = int(i < 4)
            rows.append((c, 0, y, 10 * y - 0.1 * i, float(i % 7)))
    pairs = pl.DataFrame(rows, schema=["cx", "cy", "label", "good", "noise"], orient="row")
    out = paired_bootstrap(pairs, "good", "noise", n=50)
    assert out["auc_difference"] > 0.3 and out["ci95"][0] > 0 and out["share_a_better"] == 1.0


def _habitat_for(records):
    """Habitat that tracks the synthetic species: odd species' cells look wetter."""
    from gapquest_jobs.grid import add_cells
    from gapquest_jobs.habitat import HABITAT_FEATURES

    cells = (
        add_cells(records, LAT0, 1.0)
        .group_by("cx", "cy")
        .agg((pl.col("species_key") % 2).mean().alias("odd"))
    )
    return cells.with_columns(
        pl.col("odd").alias("land_wetland"),
        (1 - pl.col("odd")).alias("land_forest"),
        *[
            pl.lit(0.0).alias(f)
            for f in HABITAT_FEATURES
            if f not in ("land_wetland", "land_forest")
        ],
    ).drop("odd")


def test_evaluate_with_habitat_adds_the_challenger_and_its_comparisons():
    records = _records()
    cfg = EvalConfig(holdout_year=2022, min_holdout_effort=1, ks=(10,), bootstrap=10)
    report = evaluate(records, LAT0, cfg, habitat=_habitat_for(records), habitat_sdm=True)
    scorers = [r["scorer"] for r in report["revisited"]["scores"]]
    assert scorers == [*SCORERS, "habitat_gbm", "habitat_sdm_gbm"]
    pairs = {(c["a"], c["b"]) for c in report["comparisons_revisited"]}
    assert {("habitat_gbm", "gap_model"), ("habitat_gbm", "learned_gbm")} <= pairs
    assert ("habitat_sdm_gbm", "habitat_gbm") in pairs
    assert "land_forest" in report["habitat_model"]["inputs"]
    within = report["within_species_revisited"]
    assert {r["scorer"] for r in within["scores"]} >= {"learned_gbm", "habitat_gbm"}
