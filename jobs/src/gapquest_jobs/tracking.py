"""Experiment tracking with MLflow, switched on with `--track`.

Every job run that trains or tests a model can record:

* params: the settings it ran with (gap model, GBM, calibration, test year);
* metrics: AUC, calibration error, bits per person, and so on;
* tags: the git commit and a fingerprint of the input records, so a run can be
  traced back to the exact code and data;
* artifacts: the full JSON report and, for the nightly job, the model itself.

MLflow is optional (`uv sync --all-packages --extra tracking`). Without `--track`
the tracker does nothing, so tests, CI and the nightly job do not need it.

Runs go to `MLFLOW_TRACKING_URI` if set, else to a local SQLite file `mlflow.db`
(see `tracking_uri`).
Browse them with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

In production the nightly job writes to a separate `mlflow` database on the
Supabase server, with no MLflow server in between, and its files (models, reports)
to the `mlflow` storage bucket: `GAPQUEST_MLFLOW_ARTIFACTS=s3://mlflow` makes each new
experiment keep its files there (S3 settings: `MLFLOW_S3_ENDPOINT_URL`,
`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`). Without it MLflow would write files
to a local `mlruns/` folder, which a CI machine throws away. See docs/mlops.md.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

DEFAULT_URI = "sqlite:///mlflow.db"
ARTIFACTS_ENV = "GAPQUEST_MLFLOW_ARTIFACTS"
DATABASE_ENV = "GAPQUEST_MLFLOW_DATABASE"


def tracking_uri(env: Mapping[str, str] | None = None) -> str:
    """Where runs go: `MLFLOW_TRACKING_URI` if set; else, with
    `GAPQUEST_MLFLOW_DATABASE`, that database on the `DATABASE_URL` server (same
    login, so the nightly job needs no second copy of the password); else
    `mlflow.db`.

    A separate database, not a schema: Supabase's connection pooler ignores the
    `search_path` startup option, so MLflow would create its tables among the
    app's (it has a `runs` table too)."""
    env = os.environ if env is None else env
    if env.get("MLFLOW_TRACKING_URI"):
        return env["MLFLOW_TRACKING_URI"]
    name, url = env.get(DATABASE_ENV), env.get("DATABASE_URL")
    if name and url:
        scheme, sep, rest = url.partition("://")
        if sep and scheme in ("postgres", "postgresql"):
            server, _, path = rest.partition("/")
            app_db, _, query = path.partition("?")
            if name == (app_db or "postgres"):
                raise SystemExit(f"{DATABASE_ENV} must not be the app's database ({name})")
            return f"postgresql+psycopg://{server}/{name}" + (f"?{query}" if query else "")
    return DEFAULT_URI


def check_not_app_database(uri: str) -> None:
    """Stop if a Postgres tracking database holds the app's tables: MLflow would
    create its own tables beside them."""
    if not uri.startswith("postgresql"):
        return
    import psycopg

    url = uri.replace("postgresql+psycopg://", "postgresql://", 1)
    with psycopg.connect(url, prepare_threshold=None) as db:
        db.execute("set transaction read only")
        (quests,) = db.execute("select to_regclass('public.quests') is not null").fetchone()
    if quests:
        raise SystemExit("the MLflow tracking database holds the app's tables; refusing")


_BAD = re.compile(r"[^A-Za-z0-9_\-. /]")


def metric_name(*parts: object) -> str:
    """Join parts into a name MLflow accepts (letters, digits, _ - . space /)."""
    return _BAD.sub("_", ".".join(str(p) for p in parts if p != ""))


def flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """{"a": {"b": 1}} -> {"a.b": 1}; lists and tuples become strings."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = metric_name(prefix, k) if prefix else metric_name(k)
        if isinstance(v, Mapping):
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def git_commit(repo: Path | None = None) -> dict[str, str]:
    """Current commit and whether the working tree has uncommitted changes."""
    cwd = repo or Path.cwd()
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown"}
    return {"git_commit": sha, "git_dirty": str(bool(dirty)).lower()}


def file_fingerprint(path: Path) -> str:
    """Short SHA-256 of a file, to tell which records a run used."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


class Tracker:
    """Thin wrapper around MLflow that does nothing when disabled."""

    def __init__(self, enabled: bool = False, uri: str | None = None, artifacts: str | None = None):
        self.enabled = enabled
        self.run_id: str | None = None
        self.artifacts = (artifacts or os.environ.get(ARTIFACTS_ENV) or "").rstrip("/")
        if not enabled:
            return
        try:
            import mlflow
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise SystemExit("--track needs MLflow: uv sync --all-packages --extra tracking") from e
        self._mlflow = mlflow
        mlflow.set_tracking_uri(uri or tracking_uri())

    @contextmanager
    def run(
        self, experiment: str, run_name: str, tags: Mapping[str, str] | None = None
    ) -> Iterator[Tracker]:
        if not self.enabled:
            yield self
            return
        self._experiment(experiment)
        with self._mlflow.start_run(run_name=run_name) as run:
            self.run_id = run.info.run_id
            self._mlflow.set_tags({**git_commit(), **(tags or {})})
            yield self

    def _experiment(self, name: str) -> None:
        """Make `name` the active experiment, creating it (with its files under
        `artifacts`, when set) if it does not exist yet."""
        if self.artifacts and self._mlflow.get_experiment_by_name(name) is None:
            location = f"{self.artifacts}/{metric_name(name).replace(' ', '_')}"
            self._mlflow.create_experiment(name, artifact_location=location)
        self._mlflow.set_experiment(name)

    @contextmanager
    def span(
        self, name: str, inputs: Mapping[str, Any] | None = None, span_type: str = "CHAIN"
    ) -> Iterator[Any]:
        """Time one step of the job as an MLflow trace span (nested spans make a
        tree). Pass small summaries as inputs and outputs, not whole DataFrames.
        Yields the span, or None when tracking is off."""
        if not self.enabled:
            yield None
            return
        with self._mlflow.start_span(name=name, span_type=span_type) as s:
            if inputs:
                s.set_inputs(dict(inputs))
            yield s

    def params(self, params: Mapping[str, Any], prefix: str = "") -> None:
        if self.enabled:
            flat = flatten(params, prefix)
            self._mlflow.log_params({k: str(v)[:500] for k, v in flat.items()})

    def metrics(
        self, metrics: Mapping[str, Any], prefix: str = "", step: int | None = None
    ) -> None:
        if not self.enabled:
            return
        flat = {
            k: float(v)
            for k, v in flatten(metrics, prefix).items()
            if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
        }
        self._mlflow.log_metrics(flat, step=step)

    def tags(self, tags: Mapping[str, Any]) -> None:
        if self.enabled:
            self._mlflow.set_tags({k: str(v) for k, v in tags.items()})

    def report(self, report: Mapping[str, Any], name: str) -> None:
        if self.enabled:
            self._mlflow.log_dict(dict(report), name)

    def model(
        self,
        model: Any,
        name: str,
        input_example: Any,
        registered_name: str | None = None,
        alias: str | None = None,
        trusted_types: list[str] | None = None,
    ) -> str | None:
        """Log a scikit-learn model; optionally register it and point `alias` at the
        new version. Returns the registered version, if any."""
        if not self.enabled:
            return None
        import mlflow.sklearn

        info = mlflow.sklearn.log_model(
            model,
            name=name,
            input_example=input_example,
            registered_model_name=registered_name,
            skops_trusted_types=trusted_types,
        )
        version = getattr(info, "registered_model_version", None)
        if registered_name and version is not None and alias:
            self._mlflow.MlflowClient().set_registered_model_alias(
                registered_name, alias, str(version)
            )
        return None if version is None else str(version)


# Model files: about 0.8 MB per region per night, so a year of nightly models would
# fill Supabase's free storage. Runs, metrics, params and gate results are kept for
# good (they are small and are the record of what was served); model files are
# kept for the last `keep_days`, for the version each `champion` alias points at,
# and for the first version of every month.
KEEP_DAYS = 30
DAY_MS = 86_400_000


def versions_to_prune(
    versions: list[dict[str, Any]], now_ms: int, keep_days: int = KEEP_DAYS
) -> list[str]:
    """Versions of one registered model whose files can go.

    Each version is {"version", "created_ms", "aliases"}."""
    from datetime import UTC, datetime

    def month(v: dict[str, Any]) -> tuple[int, int]:
        d = datetime.fromtimestamp(v["created_ms"] / 1000, UTC)
        return d.year, d.month

    first_of_month: dict[tuple[int, int], dict[str, Any]] = {}
    for v in sorted(versions, key=lambda v: (v["created_ms"], int(v["version"]))):
        first_of_month.setdefault(month(v), v)
    keep_from = now_ms - keep_days * DAY_MS
    return [
        str(v["version"])
        for v in versions
        if v["created_ms"] < keep_from
        and "champion" not in v["aliases"]
        and first_of_month[month(v)] is not v
    ]


def _model_id(version: Any) -> str | None:
    """The logged model behind a registry version. Searches leave `model_id` empty
    in some MLflow versions; the id is also in the source, `models:/<id>`."""
    model_id = getattr(version, "model_id", None)
    source = getattr(version, "source", "") or ""
    if not model_id and source.startswith("models:/m-"):
        model_id = source.removeprefix("models:/").split("/")[0]
    return model_id or None


def delete_files(location: str) -> None:
    """Delete everything under an artifact location. For s3:// locations each
    object is deleted on its own: Supabase Storage's S3 API rejects the batch
    delete (DeleteObjects) that MLflow uses."""
    if not location.startswith("s3://"):
        from mlflow.store.artifact.artifact_repository_registry import (
            get_artifact_repository,
        )

        get_artifact_repository(location).delete_artifacts()
        return
    import boto3

    bucket, _, prefix = location.removeprefix("s3://").partition("/")
    s3 = boto3.client("s3", endpoint_url=os.environ.get("MLFLOW_S3_ENDPOINT_URL"))
    prefix = prefix.rstrip("/") + "/"
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            s3.delete_object(Bucket=bucket, Key=obj["Key"])


def prune_models(
    prefix: str = "gapquest-",
    keep_days: int = KEEP_DAYS,
    dry_run: bool = False,
    uri: str | None = None,
    now_ms: int | None = None,
) -> list[tuple[str, str]]:
    """Delete the files and registry entries of old model versions (see
    `versions_to_prune`). Returns (model name, version) pairs pruned."""
    import time

    import mlflow

    mlflow.set_tracking_uri(uri or tracking_uri())
    client = mlflow.MlflowClient()
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    pruned: list[tuple[str, str]] = []
    for rm in client.search_registered_models(filter_string=f"name LIKE '{prefix}%'"):
        versions = client.search_model_versions(f"name = '{rm.name}'")
        by_number = {str(v.version): v for v in versions}
        try:  # searches do not always fill in aliases: ask for the champion
            champion = str(client.get_model_version_by_alias(rm.name, "champion").version)
        except mlflow.exceptions.MlflowException:
            champion = None
        rows = [
            {
                "version": v.version,
                "created_ms": v.creation_timestamp,
                "aliases": ["champion"] if str(v.version) == champion else list(v.aliases),
            }
            for v in versions
        ]
        for number in versions_to_prune(rows, now_ms, keep_days):
            pruned.append((rm.name, number))
            if dry_run:
                continue
            v = by_number[number]
            model_id = _model_id(v)
            if model_id:
                delete_files(client.get_logged_model(model_id).artifact_location)
            client.delete_model_version(rm.name, number)
            if model_id:
                client.delete_logged_model(model_id)
    return pruned
