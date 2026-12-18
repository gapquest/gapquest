"""Weekly training, nightly scoring: the registry hand-off and negative sampling."""

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from gapquest_jobs import learned
from gapquest_jobs.cli import main

from .conftest import LAT0
from .test_evaluate import _habitat_for, _records


def _pairs(n: int = 20_000, seed: int = 0) -> pl.DataFrame:
    """Pairs whose chance of a positive rises with x (about 5% positives)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-3.3 + 1.2 * x)))
    return pl.DataFrame(
        {
            "species_key": rng.integers(0, 500, n),
            "cx": np.arange(n, dtype=np.int32),
            "cy": np.zeros(n, dtype=np.int32),
            "x": x,
            "label": (rng.random(n) < p).astype(np.int64),
        }
    )


def test_sample_negatives_keeps_positives_and_weights_negatives():
    pairs = _pairs()
    sample = learned.sample_negatives(pairs, 0.25)
    pos = int(pairs["label"].sum())
    assert int(sample["label"].sum()) == pos
    negatives = sample.filter(pl.col("label") == 0)
    share = negatives.height / (pairs.height - pos)
    assert 0.22 < share < 0.28
    assert set(negatives["weight"].unique()) == {4.0}
    assert set(sample.filter(pl.col("label") == 1)["weight"].unique()) == {1.0}
    # Weighted, the sample has about the same share of positives as all pairs.
    weighted = pos / float(sample["weight"].sum())
    assert abs(weighted - pos / pairs.height) < 0.005
    # The same pairs are kept every time; rate 1 changes nothing.
    assert sample.equals(learned.sample_negatives(pairs, 0.25))
    assert learned.sample_negatives(pairs, 1.0).equals(pairs)
    with pytest.raises(ValueError):
        learned.sample_negatives(pairs, 0.0)


def test_weights_keep_probabilities_calibrated():
    from sklearn.linear_model import LogisticRegression

    pairs = _pairs(60_000, seed=1)
    sample = learned.sample_negatives(pairs, 0.1)
    x, y = sample.select("x").to_numpy(), sample["label"].to_numpy()
    weighted = LogisticRegression().fit(x, y, sample_weight=sample["weight"].to_numpy())
    unweighted = LogisticRegression().fit(x, y)
    xs = pairs.select("x").to_numpy()
    base = float(pairs["label"].mean())
    assert abs(weighted.predict_proba(xs)[:, 1].mean() - base) < 0.01
    assert unweighted.predict_proba(xs)[:, 1].mean() > 2 * base  # biased without weights


def test_negative_sampling_report_on_synthetic_records():
    from gapquest_jobs.evaluate import EvalConfig
    from gapquest_jobs.negative_sampling import format_sampling, sampling_report

    records = _records()
    cfg = EvalConfig(holdout_year=2022, min_holdout_effort=1, bootstrap=5)
    report = sampling_report(records, LAT0, cfg, rates=(0.5,), habitat=_habitat_for(records))
    assert [a["arm"] for a in report["arms"]] == ["all", "rate_0.5"]
    assert "habitat_sdm_filled" in report["inputs"]
    arm = report["arms"][1]
    assert arm["train_pairs"] < report["arms"][0]["train_pairs"]
    assert len(arm["auc_difference_ci95"]) == 2 and 0 <= arm["brier"] <= 1
    assert "rate_0.5" in format_sampling(report)


def _setup(tmp_path, monkeypatch, habitat=False):
    mlflow = pytest.importorskip("mlflow")
    import gapquest_jobs.cli as cli
    from gapquest_jobs.promotion import GateResult

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "promotion_gate", lambda report: GateResult(True, [], {"x": 1.0}))
    records = _records().with_columns(
        pl.lit("Animalia").alias("kingdom"),
        pl.format("Species {}", "species_key").alias("scientific_name"),
    )
    path = tmp_path / "records.parquet"
    records.write_parquet(path)
    if habitat:
        (tmp_path / "data" / "habitat").mkdir(parents=True)
        _habitat_for(records).write_parquet(tmp_path / "data" / "habitat" / "us-nj.parquet")
    mlflow.set_tracking_uri(uri)
    return mlflow.MlflowClient(tracking_uri=uri), path


def _refresh(path, *extra):
    main(["refresh", "--skip-checks", "--track", "--records", str(path), "--out", "out", *extra])
    return json.loads(Path("out/us-nj/quests.json").read_text())


def _last_refresh(client):
    exp = client.get_experiment_by_name("gapquest/us-nj/refresh")
    return client.search_runs([exp.experiment_id], order_by=["start_time DESC"])[0]


def test_weekly_train_registers_and_nightly_scores_from_the_registry(tmp_path, monkeypatch):
    import gapquest_jobs.cli as cli
    from gapquest_jobs.promotion import GateResult

    client, path = _setup(tmp_path, monkeypatch, habitat=True)
    monkeypatch.setattr(
        cli, "habitat_gate", lambda report, c="habitat_gbm": GateResult(True, [], {"y": 1.0})
    )
    main(["train", "--track", "--records", str(path), "--out", "train.json"])
    info = json.loads((tmp_path / "train.json").read_text())
    assert info["habitat"] and info["registry_version"] == "1"
    mv = client.get_model_version_by_alias("gapquest-p-find-us-nj", "champion")
    assert json.loads(mv.tags["summary"])["inputs"] == info["inputs"]
    assert json.loads(mv.tags["gate"])["passed"]
    rm = client.get_registered_model("gapquest-p-find-us-nj")
    assert rm.tags["last_train_gate"] == "pass"

    # Nightly: no training, the champion scores; `why` and habitat notes still work.
    def no_training(*a, **k):
        raise AssertionError("the nightly job trained although a champion exists")

    monkeypatch.setattr(cli, "train_p_find", no_training)
    payload = _refresh(path)
    assert payload["model"]["registry_version"] == "1" and payload["model"]["habitat"]
    quests = payload["quests"]
    assert any(q["p_find"] is not None for q in quests)
    assert all("habitat_note" in q for q in quests)
    # The API's ranker still explains every quest.
    from gapquest_ml import rank_quests_voi

    q0 = next(q for q in quests if q["p_find"] is not None)
    ranked = rank_quests_voi(quests, q0["lat"], q0["lon"], radius_km=500)
    assert ranked and all(r["why"] for r in ranked)
    run = _last_refresh(client)
    assert run.data.tags["p_find_source"] == "registry"
    assert run.data.tags["p_find"] == "habitat"
    assert len(client.search_model_versions("name = 'gapquest-p-find-us-nj'")) == 1


def test_nightly_falls_back_to_training(tmp_path, monkeypatch):
    from gapquest_jobs import registry

    client, path = _setup(tmp_path, monkeypatch)
    _refresh(path)  # no champion yet: trains here and registers version 1
    run = _last_refresh(client)
    assert run.data.tags["p_find_source"] == "train"
    assert run.data.tags["p_find_fallback"] == "no registered model"

    payload = _refresh(path)  # the champion is served
    assert _last_refresh(client).data.tags["p_find_source"] == "registry"
    assert payload["model"]["registry_version"] == "1"

    # Too old: trains again.
    monkeypatch.setattr(registry, "MAX_AGE_DAYS", -1)
    _refresh(path)
    run = _last_refresh(client)
    assert run.data.tags["p_find_source"] == "train"
    assert "days old" in run.data.tags["p_find_fallback"]


def test_champion_with_other_inputs_is_not_served(tmp_path, monkeypatch):
    from gapquest_jobs.registry import load_champion

    client, path = _setup(tmp_path, monkeypatch)
    _refresh(path)
    loaded = load_champion("us-nj", [("something", "else")], None)
    assert loaded.model is None and "not computable" in loaded.reason
    loaded = load_champion("us-nj", [learned.FEATURES], None)
    assert loaded.model is not None and loaded.info["registry_version"] == "1"
    loaded = load_champion("us-nj", [learned.FEATURES], None, now=time.time() + 30 * 86_400)
    assert loaded.model is None and "days old" in loaded.reason


def test_failed_weekly_gate_serves_no_p_find(tmp_path, monkeypatch):
    import gapquest_jobs.cli as cli
    from gapquest_jobs.promotion import GateResult

    client, path = _setup(tmp_path, monkeypatch)
    main(["train", "--track", "--records", str(path)])
    assert client.get_model_version_by_alias("gapquest-p-find-us-nj", "champion")
    monkeypatch.setattr(cli, "promotion_gate", lambda report: GateResult(False, ["worse"], {}))
    main(["train", "--track", "--records", str(path)])
    rm = client.get_registered_model("gapquest-p-find-us-nj")
    assert rm.tags["last_train_gate"] == "fail" and "champion" not in (rm.aliases or {})

    payload = _refresh(path)
    assert all(q["p_find"] is None for q in payload["quests"])
    assert payload["model"]["gate"]["passed"] is False
    run = _last_refresh(client)
    assert run.data.tags["p_find_source"] == "registry" and run.data.tags["p_find"] == "none"


def test_batched_prediction_keeps_row_order(monkeypatch):
    from gapquest_jobs import predict
    from gapquest_jobs.evaluate import add_features
    from gapquest_jobs.gaps import score_gaps

    records = _records()
    model = predict.train_p_find(records, LAT0, min_label_effort=1)
    pairs = add_features(score_gaps(records, LAT0), records, LAT0, 1.0)
    whole = model.predict(pairs)
    monkeypatch.setattr(predict, "PREDICT_BATCH", 7)
    assert np.allclose(model.predict(pairs), whole)
    # Training on a weighted sample is the production default.
    assert model.negative_rate == learned.NEGATIVE_RATE
    assert model.summary()["negative_rate"] == learned.NEGATIVE_RATE


def test_weighted_auc_matches_the_rank_auc():
    from gapquest_jobs.evaluate import roc_auc
    from gapquest_jobs.negative_sampling import _WeightedAUC

    rng = np.random.default_rng(4)
    s = np.round(rng.random(500), 2)  # with ties
    y = (rng.random(500) < s).astype(int)
    auc = _WeightedAUC(s, y)
    assert abs(auc(np.ones(500)) - roc_auc(pl.Series(s), pl.Series(y))) < 1e-12
    # Integer weights are the same as repeating rows.
    w = rng.integers(0, 3, 500)
    rep = np.repeat(np.arange(500), w)
    assert abs(auc(w.astype(float)) - roc_auc(pl.Series(s[rep]), pl.Series(y[rep]))) < 1e-12


def test_nightly_serves_the_weekly_ranker(tmp_path, monkeypatch):
    import gapquest_jobs.cli as cli

    client, path = _setup(tmp_path, monkeypatch)
    ranker = {"gate": {"passed": True, "metrics": {"bits": 0.1}}, "trees": []}

    def fake_ranker(records, region, label_year, out_dir, t):
        (out_dir / "ranker.json").write_text(json.dumps(ranker))
        t.report(ranker, "ranker.json")
        return ranker, cli.GateResult(True, [], {})

    monkeypatch.setattr(cli, "nightly_ranker", fake_ranker)
    main(["train", "--track", "--records", str(path)])
    rm = client.get_registered_model("gapquest-p-find-us-nj")
    assert rm.tags["ranker_run_id"]

    def no_ranker(*a, **k):
        raise AssertionError("the nightly job trained the ranker")

    monkeypatch.setattr(cli, "nightly_ranker", no_ranker)
    _refresh(path)
    assert json.loads(Path("out/us-nj/ranker.json").read_text()) == ranker
    assert _last_refresh(client).data.tags["ranker_source"] == "registry"
