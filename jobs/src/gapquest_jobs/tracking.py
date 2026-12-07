"""Experiment tracking with MLflow, switched on with `--track`.

Every job run that trains or tests a model can record:

* params: the settings it ran with (gap model, GBM, calibration, test year);
* metrics: AUC, calibration error, bits per person, and so on;
* tags: the git commit and a fingerprint of the input records, so a run can be
  traced back to the exact code and data;
* artifacts: the full JSON report and, for the nightly job, the model itself.

MLflow is optional (`uv sync --all-packages --extra tracking`). Without `--track`
the tracker does nothing, so tests, CI and the nightly job do not need it.

Runs go to `MLFLOW_TRACKING_URI` if set, else to a local SQLite file `mlflow.db`.
Browse them with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.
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

    def __init__(self, enabled: bool = False, uri: str | None = None):
        self.enabled = enabled
        self.run_id: str | None = None
        if not enabled:
            return
        try:
            import mlflow
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise SystemExit("--track needs MLflow: uv sync --all-packages --extra tracking") from e
        self._mlflow = mlflow
        mlflow.set_tracking_uri(uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))

    @contextmanager
    def run(
        self, experiment: str, run_name: str, tags: Mapping[str, str] | None = None
    ) -> Iterator[Tracker]:
        if not self.enabled:
            yield self
            return
        self._mlflow.set_experiment(experiment)
        with self._mlflow.start_run(run_name=run_name) as run:
            self.run_id = run.info.run_id
            self._mlflow.set_tags({**git_commit(), **(tags or {})})
            yield self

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
