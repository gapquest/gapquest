"""The registered `p_find` model: written by the weekly training, read nightly.

Training `p_find` and running its promotion gates is the heavy part of the nightly
refresh (several models, each on a million or more pairs). The weekly `train` job
does it once a week and registers the model that passed in the MLflow registry
(`gapquest-p-find-<region>`, alias `champion`), with its gate results and its
input list. The nightly refresh then loads that model and only scores
(`load_champion`).

The nightly job trains in-process instead, as before the split, when:

* there is no champion (first run, or tracking is off);
* the champion is older than `MAX_AGE_DAYS` (the weekly job stopped running);
* its inputs are not ones the nightly job can compute (the feature code changed,
  or the region's habitat table is missing);
* it cannot be loaded.

When the latest weekly training failed its gate (`last_train_gate` = fail, less
than `MAX_AGE_DAYS` ago), there is no champion to serve: quests fall back to the
gap score, as they would after a failed gate in the nightly job, without
training again.

Registered-model tags (`last_train_*`) record each weekly training, passed or
not. Model-version tags hold what the nightly job needs to serve the model:
`summary` (training summary with `inputs`), `gate`, `habitat_gate`.
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from .predict import TRUSTED_TYPES, PFindModel

log = logging.getLogger(__name__)

ALIAS = "champion"
# The weekly job runs every 7 days; one missed run is tolerated.
MAX_AGE_DAYS = 14
DAY_S = 86_400
# MLflow keeps model-version tag values up to 5,000 characters.
TAG_LIMIT = 5000


def model_name(region_slug: str) -> str:
    return f"gapquest-p-find-{region_slug}"


def _tag(value: dict | None) -> str:
    text = json.dumps(value, sort_keys=True)
    if len(text) > TAG_LIMIT and value is not None:  # drop the long texts, keep numbers
        text = json.dumps({k: value[k] for k in ("passed", "metrics") if k in value})
    return text[:TAG_LIMIT]


def record_training(
    region_slug: str,
    info: dict,
    passed: bool,
    version: str | None,
    run_id: str | None,
    now: float | None = None,
) -> None:
    """After a training (weekly, or the nightly fallback): tag the registered model
    with the outcome, tag the new champion version with what the nightly job needs,
    and drop the champion alias when the gate failed (so a stale model is never
    served after a failed gate)."""
    import mlflow

    client = mlflow.MlflowClient()
    name = model_name(region_slug)
    try:
        client.get_registered_model(name)
    except mlflow.exceptions.MlflowException:
        client.create_registered_model(name)
    now = time.time() if now is None else now
    tags = {
        "last_train_at": f"{now:.0f}",
        "last_train_gate": "pass" if passed else "fail",
        "last_train_run_id": run_id or "",
        "last_train_info": _tag(info),
        # Set again by `record_ranker` once the weekly ranker has been gated.
        "ranker_run_id": "",
    }
    for k, v in tags.items():
        client.set_registered_model_tag(name, k, v)
    if passed and version is not None:
        summary = {k: v for k, v in info.items() if k not in ("gate", "habitat_gate")}
        for k, v in {
            "summary": summary,
            "gate": info.get("gate"),
            "habitat_gate": info.get("habitat_gate"),
        }.items():
            client.set_model_version_tag(name, version, k, _tag(v))
    elif not passed:
        with contextlib.suppress(mlflow.exceptions.MlflowException):
            client.delete_registered_model_alias(name, ALIAS)


def record_ranker(region_slug: str, run_id: str) -> None:
    """After the weekly training: the run whose `ranker.json` the nightly refresh
    serves, or "" when the learned ranker failed its gate."""
    import mlflow

    mlflow.MlflowClient().set_registered_model_tag(model_name(region_slug), "ranker_run_id", run_id)


@dataclass
class Loaded:
    """Outcome of `load_champion`. `model` is None when nothing is served from the
    registry; `serve_none` means the weekly gate failed, so serve no `p_find`."""

    model: PFindModel | None
    info: dict | None
    reason: str
    serve_none: bool = False
    # MLflow run holding the weekly learned ranker's ranker.json ("" = none passed).
    ranker_run_id: str = ""


def _load_estimator(name: str, version: str):
    """The champion's estimator, loaded with skops and only the types in
    `predict.TRUSTED_TYPES` (not the list stored inside the model)."""
    import mlflow
    import skops.io

    local = Path(mlflow.artifacts.download_artifacts(f"models:/{name}/{version}"))
    (path,) = local.rglob("model.skops")
    return skops.io.load(path, trusted=TRUSTED_TYPES)


def load_champion(
    region_slug: str,
    allowed_inputs: list[tuple[str, ...]],
    habitat: pl.DataFrame | None,
    max_age_days: float | None = None,
    now: float | None = None,
) -> Loaded:
    """The region's champion, if it can be served tonight (see the module text)."""
    import mlflow

    max_age_days = MAX_AGE_DAYS if max_age_days is None else max_age_days
    client = mlflow.MlflowClient()
    name = model_name(region_slug)
    now = time.time() if now is None else now
    try:
        registered = client.get_registered_model(name)
    except mlflow.exceptions.MlflowException:
        return Loaded(None, None, "no registered model")
    tags = registered.tags or {}
    trained_at = float(tags.get("last_train_at") or 0)
    if tags.get("last_train_gate") == "fail" and now - trained_at < max_age_days * DAY_S:
        info = json.loads(tags.get("last_train_info") or "null")
        return Loaded(None, info, "the latest weekly training failed its gate", serve_none=True)
    try:
        mv = client.get_model_version_by_alias(name, ALIAS)
    except mlflow.exceptions.MlflowException:
        return Loaded(None, None, "no champion")
    age_days = (now - mv.creation_timestamp / 1000) / DAY_S
    if age_days > max_age_days:
        return Loaded(None, None, f"champion is {age_days:.1f} days old")
    vtags = mv.tags or {}
    if "summary" not in vtags:
        return Loaded(None, None, "champion has no training summary")
    summary = json.loads(vtags["summary"])
    inputs = tuple(summary.get("inputs") or ())
    if inputs not in [tuple(a) for a in allowed_inputs]:
        return Loaded(None, None, f"champion inputs {list(inputs)} are not computable tonight")
    uses_habitat = bool(summary.get("habitat"))
    try:
        estimator = _load_estimator(name, mv.version)
    except Exception as e:  # noqa: BLE001 - any failure falls back to training
        return Loaded(None, None, f"could not load the champion: {e}")
    model = PFindModel(
        estimator=estimator,
        inputs=inputs,
        label_year=int(summary["label_year"]),
        train_pairs=int(summary.get("train_pairs", 0)),
        train_positives=int(summary.get("train_positives", 0)),
        habitat=habitat if uses_habitat else None,
        species_model=bool(summary.get("species_model")),
        gbm_iterations=int(summary.get("gbm_iterations", 0)),
        negative_rate=float(summary.get("negative_rate", 1.0)),
    )
    info = {
        **summary,
        "gate": json.loads(vtags.get("gate") or "null"),
        "habitat_gate": json.loads(vtags.get("habitat_gate") or "null"),
        "mlflow_run_id": mv.run_id,
        "registry_version": str(mv.version),
        "trained_days_ago": round(age_days, 1),
    }
    return Loaded(
        model,
        info,
        f"champion version {mv.version}, {age_days:.1f} days old",
        ranker_run_id=tags.get("ranker_run_id", ""),
    )
