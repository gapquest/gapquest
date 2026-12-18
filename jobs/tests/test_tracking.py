import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from gapquest_jobs.cli import main
from gapquest_jobs.tracking import (
    DAY_MS,
    Tracker,
    flatten,
    metric_name,
    tracking_uri,
    versions_to_prune,
)

from .test_evaluate import _habitat_for, _records


def test_names_and_flatten():
    assert metric_name("revisited", "precision@100") == "revisited.precision_100"
    assert flatten({"a": {"b": 1, "c": {"d": 2}}, "e": 3}) == {"a.b": 1, "a.c.d": 2, "e": 3}


def test_disabled_tracker_does_nothing():
    t = Tracker(enabled=False)
    with t.run("x", "y") as run:
        run.params({"a": 1})
        run.metrics({"b": 2.0})
        assert run.model(object(), "m", input_example=None, registered_name="r") is None
    assert t.run_id is None


def test_tracked_refresh_gates_and_registers(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(tmp_path)  # artifacts go to ./mlruns
    records = _records().with_columns(
        pl.lit("Animalia").alias("kingdom"),
        pl.format("Species {}", "species_key").alias("scientific_name"),
    )
    path = tmp_path / "records.parquet"
    records.write_parquet(path)
    main(
        [
            "refresh",
            "--skip-checks",
            "--track",
            "--records",
            str(path),
            "--out",
            str(tmp_path / "out"),
        ]
    )

    payload = json.loads((tmp_path / "out" / "us-nj" / "quests.json").read_text())
    model = payload["model"]
    assert model["label_year"] == 2022 and "gate" in model
    has_p_find = any(q["p_find"] is not None for q in payload["quests"])
    assert has_p_find == model["gate"]["passed"]

    client = mlflow.MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("gapquest/us-nj/refresh")
    (run,) = client.search_runs([exp.experiment_id])
    assert run.data.tags["gate"] == ("pass" if model["gate"]["passed"] else "fail")
    assert run.data.tags["records_sha256"] and "git_commit" in run.data.tags
    assert run.data.metrics["quests"] == len(payload["quests"])
    if model["gate"]["passed"]:
        mv = client.get_model_version_by_alias("gapquest-p-find-us-nj", "champion")
        assert mv.version == model["registry_version"]

    mlflow.flush_trace_async_logging()
    (trace,) = mlflow.search_traces(
        locations=[exp.experiment_id], return_type="list", include_spans=True
    )
    spans = {s.name for s in trace.data.spans}
    assert {"refresh", "score_gaps", "train_p_find", "build_quests"} <= spans
    assert trace.info.request_metadata.get("mlflow.sourceRun") == run.info.run_id


def test_disabled_tracker_span_is_none():
    with Tracker(enabled=False).span("x", {"a": 1}) as s:
        assert s is None


def test_passing_gate_registers_a_loadable_champion(tmp_path, monkeypatch):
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
    main(
        [
            "refresh",
            "--skip-checks",
            "--track",
            "--records",
            str(path),
            "--out",
            str(tmp_path / "out"),
        ]
    )

    payload = json.loads((tmp_path / "out" / "us-nj" / "quests.json").read_text())
    assert payload["model"]["registry_version"] == "1"
    mlflow.set_tracking_uri(uri)
    est = mlflow.sklearn.load_model("models:/gapquest-p-find-us-nj@champion")
    p = est.predict_proba([[0.5, 0.1, 1.0, 0.2, 3.0, 2.0, 2.0, 0.0]])[:, 1]
    assert 0.0 <= p[0] <= 1.0


def test_refresh_serves_the_habitat_model_only_through_its_gate(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    import gapquest_jobs.cli as cli
    from gapquest_jobs.promotion import GateResult

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(tmp_path)  # data/habitat/us-nj.parquet below is this test's own
    records = _records().with_columns(
        pl.lit("Animalia").alias("kingdom"),
        pl.format("Species {}", "species_key").alias("scientific_name"),
    )
    path = tmp_path / "records.parquet"
    records.write_parquet(path)
    (tmp_path / "data" / "habitat").mkdir(parents=True)
    _habitat_for(records).write_parquet(tmp_path / "data" / "habitat" / "us-nj.parquet")
    calls = []

    def gate(report, candidate="habitat_gbm"):
        calls.append(candidate)
        return GateResult(True, [], {"lift_vs_learned_gbm": 0.01})

    monkeypatch.setattr(cli, "promotion_gate", lambda report: GateResult(True, [], {"x": 1.0}))
    monkeypatch.setattr(cli, "habitat_gate", gate)
    args = ["refresh", "--skip-checks", "--track", "--records", str(path), "--out", "out"]
    main(args)

    payload = json.loads((tmp_path / "out" / "us-nj" / "quests.json").read_text())
    model = payload["model"]
    assert calls == ["habitat_sdm_gbm"] and model["habitat"] and model["species_model"]
    assert "land_forest" in model["inputs"] and "habitat_sdm_filled" in model["inputs"]
    assert all("habitat_note" in q for q in payload["quests"])
    client = mlflow.MlflowClient(tracking_uri=uri)
    (run,) = client.search_runs(
        [client.get_experiment_by_name("gapquest/us-nj/refresh").experiment_id]
    )
    assert run.data.tags["p_find"] == "habitat" and run.data.tags["habitat_gate"] == "pass"
    assert "holdout.habitat_sdm_gbm.auc" in run.data.metrics
    mlflow.set_tracking_uri(uri)
    est = mlflow.sklearn.load_model("models:/gapquest-p-find-us-nj@champion")
    p = est.predict_proba([[0.5] * len(model["inputs"])])[:, 1]
    assert 0.0 <= p[0] <= 1.0

    # Without a habitat table (a new region), the same run serves the plain model.
    (tmp_path / "data" / "habitat" / "us-nj.parquet").unlink()
    calls.clear()
    main(args)
    model = json.loads((tmp_path / "out" / "us-nj" / "quests.json").read_text())["model"]
    assert calls == [] and not model["habitat"] and model["habitat_gate"] is None


def _v(version, day, aliases=()):
    return {"version": version, "created_ms": day * DAY_MS, "aliases": list(aliases)}


def test_versions_to_prune_keeps_recent_champion_and_first_of_month():
    # Day 0 is 1970-01-01; days 31 and 59 start February and March.
    versions = [
        _v("1", 0),  # first of January
        _v("2", 1),
        _v("3", 2, ["champion"]),
        _v("4", 31),  # first of February
        _v("5", 40),
        _v("6", 59),  # first of March, and recent
        _v("7", 70),  # recent
    ]
    assert versions_to_prune(versions, now_ms=75 * DAY_MS, keep_days=30) == ["2", "5"]
    assert versions_to_prune(versions, now_ms=75 * DAY_MS, keep_days=100) == []
    assert versions_to_prune([], now_ms=0) == []


def test_experiment_files_go_under_the_artifact_root(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    root = (tmp_path / "bucket").as_uri()
    t = Tracker(enabled=True, uri=f"sqlite:///{tmp_path / 'mlflow.db'}", artifacts=root + "/")
    with t.run("gapquest/us-md/refresh", "r1") as run:
        run.report({"a": 1}, "report.json")
    exp = mlflow.get_experiment_by_name("gapquest/us-md/refresh")
    assert exp.artifact_location == f"{root}/gapquest/us-md/refresh"
    assert (tmp_path / "bucket" / "gapquest" / "us-md" / "refresh").is_dir()
    with t.run("gapquest/us-md/refresh", "r2"):  # existing experiment: reused
        pass


def test_prune_models_deletes_old_files_but_keeps_runs(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from gapquest_jobs.tracking import _model_id, prune_models
    from sklearn.linear_model import LogisticRegression

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    t = Tracker(enabled=True, uri=uri, artifacts=(tmp_path / "bucket").as_uri())
    model = LogisticRegression().fit([[0.0], [1.0]], [0, 1])
    run_ids = []
    for i in range(3):
        with t.run("gapquest/us-nj/refresh", f"night-{i}") as run:
            run.metrics({"auc": 0.7 + i / 100})
            t.model(model, "p_find", np.array([[0.5]]), "gapquest-p-find-us-nj", "champion")
            run_ids.append(run.run_id)
    client = mlflow.MlflowClient(uri)
    files = {
        str(v.version): client.get_logged_model(_model_id(v)).artifact_location
        for v in client.search_model_versions("name = 'gapquest-p-find-us-nj'")
    }

    # Tomorrow, keeping nothing by age: v1 is the month's first, v3 the champion.
    tomorrow = int(1000 * time.time()) + DAY_MS
    assert prune_models(keep_days=0, dry_run=True, uri=uri, now_ms=tomorrow) == [
        ("gapquest-p-find-us-nj", "2")
    ]
    assert len(client.search_model_versions("name = 'gapquest-p-find-us-nj'")) == 3
    prune_models(keep_days=0, uri=uri, now_ms=tomorrow)

    left = {str(v.version) for v in client.search_model_versions("name = 'gapquest-p-find-us-nj'")}
    assert left == {"1", "3"}

    def path(location):
        return Path(location.removeprefix("file://"))

    assert not any(path(files["2"]).glob("*")) and any(path(files["3"]).glob("*"))
    for run_id in run_ids:  # every night's record stays
        assert client.get_run(run_id).data.metrics["auc"] > 0
    assert mlflow.sklearn.load_model("models:/gapquest-p-find-us-nj@champion") is not None


def test_tracking_uri_from_database_url():
    db = "postgresql://u:p@db.example.com:5432/postgres"
    assert tracking_uri({}) == "sqlite:///mlflow.db"
    assert tracking_uri({"DATABASE_URL": db}) == "sqlite:///mlflow.db"  # schema not asked for
    assert tracking_uri({"DATABASE_URL": db, "GAPQUEST_MLFLOW_DATABASE": "mlflow"}) == (
        "postgresql+psycopg://u:p@db.example.com:5432/mlflow"
    )
    assert tracking_uri(
        {"DATABASE_URL": "postgres://u:p@h/db?sslmode=require", "GAPQUEST_MLFLOW_DATABASE": "m"}
    ) == ("postgresql+psycopg://u:p@h/m?sslmode=require")
    with pytest.raises(SystemExit, match="must not be the app's database"):
        tracking_uri({"DATABASE_URL": db, "GAPQUEST_MLFLOW_DATABASE": "postgres"})
    explicit = {"MLFLOW_TRACKING_URI": "sqlite:///x.db", "DATABASE_URL": db}
    assert tracking_uri({**explicit, "GAPQUEST_MLFLOW_DATABASE": "mlflow"}) == "sqlite:///x.db"
