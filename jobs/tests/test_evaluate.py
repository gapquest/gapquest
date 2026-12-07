import math

import polars as pl
import pytest
from gapquest_jobs.evaluate import (
    SCORERS,
    EvalConfig,
    average_precision,
    evaluate,
    precision_at_k,
    roc_auc,
)

LAT0 = 40.0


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
    """A 7x7 block of ~1 km cells. Species 1 is everywhere in training except the
    centre cell; in the hold-out year it turns up in the centre."""
    rows = []
    step = 1.0 / 111.0
    for i in range(-3, 4):
        for j in range(-3, 4):
            lat, lon = LAT0 + i * step, -74.0 + j * step * 1.3
            for k in range(3):
                rows.append((2 if (i, j) == (0, 0) else 1, lat, lon, 2020 + k % 2))
                rows.append((3, lat, lon, 2020))
    rows += [(1, LAT0, -74.0, 2022)] * 2 + [(3, LAT0 + 3 * step, -74.0, 2022)] * 5
    return pl.DataFrame(
        rows, schema=["species_key", "lat", "lon", "year"], orient="row"
    ).with_columns(pl.lit("C").alias("class_name"))


def test_evaluate_finds_the_held_out_record():
    report = evaluate(_records(), LAT0, EvalConfig(holdout_year=2022, min_holdout_effort=1))
    assert report["train_records"] + report["holdout_records"] == _records().height
    s = report["revisited"]
    assert s["new_records"] == 1
    names = [r["scorer"] for r in s["scores"]]
    assert names == list(SCORERS)
    gap = next(r for r in s["scores"] if r["scorer"] == "gap_model")
    assert gap["precision_at_100"] > 0
