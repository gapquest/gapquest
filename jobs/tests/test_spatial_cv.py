import polars as pl
from gapquest_jobs.evaluate import EvalConfig, paired_bootstrap
from gapquest_jobs.spatial_cv import (
    SCORERS,
    add_blocks,
    blocked_predictions,
    fold_map,
    spatial_report,
)

from .conftest import LAT0
from .test_evaluate import _records


def test_blocks_group_neighbouring_cells():
    pairs = pl.DataFrame({"cx": [0, 4, 5, 9, 10, -1], "cy": [0, 0, 0, 0, 0, 0]})
    out = add_blocks(pairs, block_km=5, cell_km=1.0)
    assert out["bx"].to_list() == [0, 0, 1, 1, 2, -1]
    # one-cell blocks are the cells themselves (random cross-validation)
    assert add_blocks(pairs, 1, 1.0)["bx"].to_list() == pairs["cx"].to_list()


def test_fold_map_is_shared_and_balanced():
    a = pl.DataFrame({"bx": [0, 1, 2, 3], "by": [0, 0, 0, 0]})
    b = pl.DataFrame({"bx": [3, 4, 5], "by": [0, 0, 0]})
    folds = fold_map(a, b, folds=3, seed=1)
    assert folds.height == 6  # every block once, from both frames
    assert sorted(folds.group_by("fold").len()["len"].to_list()) == [2, 2, 2]
    assert folds.equals(fold_map(b, a, folds=3, seed=1))  # order of frames does not matter


def test_blocked_predictions_never_train_on_their_own_fold(monkeypatch):
    import gapquest_jobs.spatial_cv as sc

    seen = []

    class Model:
        numeric = ()

        def __init__(self, train):
            self.folds = set(train["fold"].to_list())

        def predict(self, test):
            seen.append((self.folds, set(fold_of[c] for c in test["cx"].to_list())))
            return test.with_columns(
                pl.lit(0.5).alias("learned_gbm"), pl.lit(0.5).alias("learned_logistic")
            )

    monkeypatch.setattr(sc.learned, "fit", lambda train, seed, extra=(): Model(train))
    pairs = pl.DataFrame(
        {"species_key": [1, 1, 1], "cx": [0, 1, 2], "cy": [0, 0, 0], "fold": [0, 1, 2]}
    ).with_columns(pl.lit("x").alias("group"))
    fold_of = dict(zip(pairs["cx"], pairs["fold"], strict=True))
    out = blocked_predictions(pairs, pairs, folds=3, seed=0)
    assert out["learned_gbm_blocked"].to_list() == [0.5, 0.5, 0.5]
    assert all(not (trained & tested) for trained, tested in seen) and len(seen) == 3


def test_block_bootstrap_widens_the_interval_when_blocks_are_alike():
    """Cells within a block share one outcome pattern, so resampling blocks sees
    fewer independent units than resampling cells: the interval is wider."""
    rows = []
    for b in range(8):
        good = b % 2 == 0  # in half the blocks, scorer a is right; in the others, wrong
        for c in range(10):
            for i in range(10):
                y = int(i < 3)
                rows.append((b * 10 + c, 0, b, 0, y, (y if good else 1 - y) + 0.01 * i))
    pairs = pl.DataFrame(rows, schema=["cx", "cy", "bx", "by", "label", "a"], orient="row")
    pairs = pairs.with_columns(pl.col("cx").cast(pl.Float64).alias("b"))
    cell = paired_bootstrap(pairs, "a", "b", n=100)
    block = paired_bootstrap(pairs, "a", "b", n=100, unit=("bx", "by"))
    width = lambda r: r["ci95"][1] - r["ci95"][0]  # noqa: E731
    assert width(block) > 2 * width(cell)


def test_spatial_report_runs_on_a_small_region():
    cfg = EvalConfig(holdout_year=2022, min_holdout_effort=1, bootstrap=10)
    report = spatial_report(_records(), LAT0, cfg, block_kms=(1, 3), folds=3)
    assert report["new_records"] > 0
    for size in report["block_sizes"]:
        assert [r["scorer"] for r in size["scores"]] == list(SCORERS)
        # too few new records here to judge quality; real regions do that
        assert all(0.0 <= r["auc"] <= 1.0 for r in size["scores"])
        assert {c["resample"] for c in size["comparisons"]} == {"cell", "block"}
    assert report["block_sizes"][1]["blocks"] < report["block_sizes"][0]["blocks"]


def test_spatial_report_with_habitat_adds_models_and_per_species_scores():
    import random

    from gapquest_jobs.habitat import HABITAT_FEATURES

    rng = random.Random(5)
    habitat = pl.DataFrame(
        [
            {"cx": 4000 + cx, "cy": 4500 + cy, **{f: rng.random() for f in HABITAT_FEATURES}}
            for cx in range(12)
            for cy in range(12)
        ]
    ).with_columns(pl.col("cx", "cy").cast(pl.Int32))
    cfg = EvalConfig(holdout_year=2022, min_holdout_effort=1, bootstrap=10)
    report = spatial_report(_records(), LAT0, cfg, block_kms=(3,), folds=3, habitat=habitat)
    size = report["block_sizes"][0]
    names = {r["scorer"] for r in size["scores"]}
    assert {"habitat_gbm_blocked", "habitat_sdm"} <= names
    per = {r["scorer"]: r for r in size["per_species"]}
    assert per["common_species"]["species"] == 0 or per["common_species"]["mean_auc"] == 0.5
    assert len(size["per_species_comparisons"]) == 3
