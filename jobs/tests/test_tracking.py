import json

import polars as pl
import pytest
from gapquest_jobs.cli import main
from gapquest_jobs.tracking import Tracker, flatten, metric_name

from .test_evaluate import _records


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
