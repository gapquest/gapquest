import json
import math

import numpy as np
import polars as pl
import pytest
from gapquest_jobs import cli, ranker
from gapquest_jobs.cli import main
from gapquest_jobs.compare_rankers import paired_bootstrap
from gapquest_jobs.promotion import GateResult
from gapquest_jobs.ranker import (
    build_queries,
    fit_booster,
    format_ranker_test,
    grades_for,
    ranker_gate,
    ranker_test,
    train_ranker,
)
from gapquest_jobs.regions import get_region
from gapquest_ml import FEATURES, RankerModel

from .test_evaluate import _records

REGION = get_region("us-nj")


@pytest.fixture(scope="module")
def records() -> pl.DataFrame:
    return _records().with_columns(
        pl.lit("Animalia").alias("kingdom"),
        pl.format("Species {}", "species_key").alias("scientific_name"),
    )


@pytest.fixture(scope="module")
def queries(records):
    return build_queries(records.filter(pl.col("year") <= 2021), REGION, 2021)


def test_queries_use_only_labelled_rows_with_graded_relevance(queries):
    assert queries.queries >= 10 and queries.rows == sum(queries.groups)
    assert queries.x.shape == (queries.rows, len(FEATURES))
    assert set(np.unique(queries.grades)) <= {0, 1, 2, 3, 4}
    assert (queries.holdout_effort >= 5).all()  # revisited cells only
    assert queries.bits.min() >= 0
    # Grades follow realized bits, and every query has at least two grades.
    assert (np.diff(queries.grades[np.argsort(queries.bits, kind="stable")]) >= 0).all()
    start = 0
    for n in queries.groups:
        assert n >= 2 and len(set(queries.grades[start : start + n])) >= 2
        start += n
    assert queries.users == queries.queries + queries.dropped


def test_grades_cut_at_quantiles():
    assert grades_for(np.array([0.0, 0.1, 0.2, 0.5, 0.9]), (0.1, 0.2, 0.3, 0.6)).tolist() == [
        0,
        1,
        2,
        3,
        4,
    ]


def test_unvisited_variant_gives_grade_zero(records):
    q = build_queries(records.filter(pl.col("year") <= 2021), REGION, 2021, unvisited="zero")
    assert (q.grades[q.holdout_effort < 5] == 0).all()
    assert (q.grades[q.holdout_effort >= 5] >= 1).all()
    assert (q.holdout_effort < 5).any()


def test_model_file_matches_lightgbm(queries):
    model = train_ranker(queries)
    booster = fit_booster(queries)
    assert model["lightgbm"] == booster.dump_model()  # deterministic
    assert model["trained"]["label_year"] == 2021
    assert model["trained"]["rows"] == queries.rows
    loaded = RankerModel(json.loads(json.dumps(model)))  # survives a JSON round trip
    ours = np.array([loaded.predict(x) for x in queries.x])
    np.testing.assert_allclose(ours, booster.predict(queries.x), rtol=0, atol=1e-9)


def test_too_few_queries_raise(queries):
    small = ranker.Queries(
        "us-nj", 2021, queries.x[:4], queries.grades[:4], [2, 2], queries.bits[:4],
        queries.labels[:4], queries.holdout_effort[:4], users=2,
    )  # fmt: skip
    with pytest.raises(ValueError, match="usable queries"):
        train_ranker(small)


def _report(low, high=0.5, diff=0.2):
    return {
        "rankers": {
            "voi": {"realized_bits_per_user": 1.0},
            "learned": {"realized_bits_per_user": 1.0 + diff},
        },
        "learned_vs_voi": {
            "bits_per_user_difference": diff,
            "ci95": [low, high],
            "hit_rate_difference": -0.01,
            "km_difference": 2.0,
        },
    }


def test_ranker_gate():
    assert ranker_gate(_report(0.05)).passed
    g = ranker_gate(_report(-0.01))
    assert not g.passed and "does not beat VOI" in g.reasons[0]
    assert len(g.notes) == 2  # hit rate and distance are notes, not requirements
    assert not ranker_gate(_report(0.0)).passed
    assert not ranker_gate(_report(float("nan"))).passed
    assert not ranker_gate({"rankers": {}}).passed


def test_paired_bootstrap():
    diff, low, high = paired_bootstrap([0.3] * 50)
    assert diff == low == high == pytest.approx(0.3)
    diff, low, high = paired_bootstrap([-1.0, 1.0] * 50, resamples=500, seed=1)
    assert low < diff < high and abs(diff) < 1e-12
    assert all(math.isnan(v) for v in paired_bootstrap([]))


def test_ranker_test_adds_learned_arm(records):
    test = ranker_test(records, REGION, 2022)
    report = test.to_dict()
    assert {"weighted", "voi", "learned"} <= set(report["rankers"])
    c = report["learned_vs_voi"]
    assert c["ci95"][0] <= c["bits_per_user_difference"] <= c["ci95"][1]
    assert test.train["label_year"] == 2021
    assert test.model["gate"]["passed"] == test.gate.passed
    assert "Ranker gate" in format_ranker_test(test)


def _refresh(path, out):
    main(["refresh", "--skip-checks", "--records", str(path), "--out", str(out)])


def test_refresh_writes_and_removes_ranker(records, tmp_path, monkeypatch):
    path = tmp_path / "records.parquet"
    records.write_parquet(path)
    out = tmp_path / "out"
    ranker_file = out / "us-nj" / "ranker.json"
    # The ranker step only runs when quests use p_find, so let the p_find gate pass.
    monkeypatch.setattr(cli, "promotion_gate", lambda report: GateResult(True, [], {}))

    monkeypatch.setattr(ranker, "ranker_gate", lambda report: GateResult(True, [], {"x": 1.0}))
    _refresh(path, out)
    model = RankerModel(json.loads(ranker_file.read_text()))
    assert model.passed_gate
    assert model.data["trained"]["label_year"] == 2022  # latest label year
    assert model.data["gate"]["test_year"] == 2022  # trained on 2021, tested on 2022

    monkeypatch.setattr(ranker, "ranker_gate", lambda report: GateResult(False, ["no"]))
    _refresh(path, out)
    assert not ranker_file.exists()
