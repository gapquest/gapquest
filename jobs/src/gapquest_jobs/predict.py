"""Nightly `p_find`: the learned model's chance that a visit records the species.

The hold-out test (`evaluate.py`) showed that the trained classifier ranks new
records better than the hand-built gap score. This module uses the same model in
production:

1. Train on the most recent year that has labels: features from records before
   year Y, labels = new species-in-cell records in Y, revisited cells only.
2. Recompute the features from all records up to now and predict for every
   current gap.

3. Calibrate: the model trained one year earlier (labels from Y-1) is scored on
   year Y, and an isotonic map (an increasing step function) learns how its
   probabilities compare with what was found. The model's errors repeat from year
   to year, so the same map is applied to the new model's predictions. The map
   changes the numbers, not the order of the pairs (some neighbours may tie).
   Isotonic beat Platt scaling where the ranker picks, in the far upper tail
   (see `calibration.py` and docs/gap-scoring.md).
   Needs three years of records; with fewer, `p_find` is left uncalibrated.

The result, `p_find`, answers "if someone looks in this cell, will they record this
species?". The app's value-of-information ranking turns it into a presence
probability and an expected information gain (see `gapquest_ml.voi_ranking`).
"""

from __future__ import annotations

import logging

import polars as pl

from . import learned
from .calibration import fit_calibrator, labelled_pairs
from .evaluate import add_features
from .gaps import GapParams

log = logging.getLogger(__name__)


def predict_p_find(
    gaps: pl.DataFrame,
    records: pl.DataFrame,
    lat0: float,
    params: GapParams | None = None,
    min_label_effort: int = 5,
    seed: int = 7,
    calibration: str | None = "isotonic",
) -> pl.DataFrame:
    """Add `p_find` to `gaps` (scored from all `records`). Returns `gaps` with `p_find`
    null if there is too little history to train on. `calibration` is "isotonic",
    "platt" or None."""
    params = params or GapParams()
    skip = gaps.with_columns(pl.lit(None, dtype=pl.Float64).alias("p_find"))
    years = records["year"].drop_nulls().n_unique() if "year" in records.columns else 0
    if years < 2:
        log.warning("records span less than two years; skipping the learned model")
        return skip
    label_year = int(records["year"].max())

    train = labelled_pairs(records, label_year, lat0, params, min_label_effort)
    try:
        models = learned.fit(train, seed)
    except ValueError as e:
        log.warning("skipping the learned model: %s", e)
        return skip
    log.info(
        "learned model: trained on %d pairs (%d new records in %d)",
        train.height,
        int(train["label"].sum()),
        label_year,
    )

    current = models.predict(add_features(gaps, records, lat0, params.cell_km))
    p_find = current["learned_gbm"].to_numpy()

    if calibration and years >= 3:
        try:
            older = learned.fit(
                labelled_pairs(records, label_year - 1, lat0, params, min_label_effort), seed
            )
            scores = older.predict(train)["learned_gbm"].to_numpy()
            cal = fit_calibrator(scores, train["label"].to_numpy(), calibration)
            p_find = cal.apply(p_find)
            log.info("calibrated p_find (%s) on %d", calibration, label_year)
        except ValueError as e:
            log.warning("p_find left uncalibrated: %s", e)

    return gaps.join(
        current.select("species_key", "cx", "cy").with_columns(pl.Series("p_find", p_find)),
        on=["species_key", "cx", "cy"],
        how="left",
    )
