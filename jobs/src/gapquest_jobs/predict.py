"""Nightly `p_find`: the learned model's chance that a visit records the species.

The hold-out test (`evaluate.py`) showed that the trained classifier ranks new
records better than the hand-built gap score. This module uses the same model in
production:

1. Train on the most recent year that has labels: features from records before
   year Y, labels = new species-in-cell records in Y, revisited cells only.
2. Recompute the features from all records up to now and predict for every
   current gap.

The result, `p_find`, answers "if someone looks in this cell, will they record this
species?". The app's value-of-information ranking turns it into a presence
probability and an expected information gain (see `gapquest_ml.voi_ranking`).
"""

from __future__ import annotations

import logging

import polars as pl

from . import learned
from .evaluate import add_features, label_pairs
from .gaps import GapParams, score_gaps

log = logging.getLogger(__name__)


def predict_p_find(
    gaps: pl.DataFrame,
    records: pl.DataFrame,
    lat0: float,
    params: GapParams | None = None,
    min_label_effort: int = 5,
    seed: int = 7,
) -> pl.DataFrame:
    """Add `p_find` to `gaps` (scored from all `records`). Returns `gaps` unchanged,
    with `p_find` null, if there is too little history to train on."""
    params = params or GapParams()
    skip = gaps.with_columns(pl.lit(None, dtype=pl.Float64).alias("p_find"))
    if "year" not in records.columns or records["year"].drop_nulls().n_unique() < 2:
        log.warning("records span less than two years; skipping the learned model")
        return skip
    label_year = int(records["year"].max())
    before = records.filter(pl.col("year") < label_year)

    train = label_pairs(
        score_gaps(before, lat0, params),
        records.filter(pl.col("year") == label_year),
        lat0,
        params.cell_km,
    ).filter(pl.col("holdout_effort") >= min_label_effort)
    train = add_features(train, before, lat0, params.cell_km)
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
    return gaps.join(
        current.select("species_key", "cx", "cy", pl.col("learned_gbm").alias("p_find")),
        on=["species_key", "cx", "cy"],
        how="left",
    )
