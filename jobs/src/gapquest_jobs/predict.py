"""Nightly `p_find`: the learned model's chance that a visit records the species.

The hold-out test (`evaluate.py`) showed that the trained classifier ranks new
records better than the hand-built gap score. This module uses the same model in
production:

1. Train on the most recent year that has labels: features from records before
   year Y, labels = new species-in-cell records in Y, revisited cells only.
2. Recompute the features from all records up to now and predict for every
   current gap.

3. Calibrate: the model trained one year earlier (labels from Y-1) is scored on
   year Y, and a Platt map (a logistic regression on the score's log-odds, two
   numbers) learns how its probabilities compare with what was found. The
   model's errors repeat from year to year, so the same map is applied to the new
   model's predictions. The map changes the numbers, not the order of the pairs,
   and does not tie neighbours. Across 12 region-years (three states, 2023-2026)
   it had the lowest log loss, Brier score and calibration error, and its top
   predictions were the closest to what was found; the centred isotonic map served
   before bent too far at the top when the new model scored higher than the old
   one (Maryland 2026). See `calibration.py` and docs/gap-scoring.md.
   Needs three years of records; with fewer, `p_find` is left uncalibrated.

The result, `p_find`, answers "if someone looks in this cell, will they record this
species?". The app's value-of-information ranking turns it into a presence
probability and an expected information gain (see `gapquest_ml.voi_ranking`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, ClassifierMixin

from . import learned
from .calibration import Calibrator, fit_calibrator, labelled_pairs
from .evaluate import add_features
from .gaps import GapParams

log = logging.getLogger(__name__)


# Types inside a saved PFindEstimator that are not standard scikit-learn estimators.
# MLflow stores scikit-learn models with skops, which only loads types it is told to
# trust; this is that list.
# The map production serves; `calibration_report` compares all of them.
SERVED_CALIBRATION = "platt"

TRUSTED_TYPES = [
    "gapquest_jobs.predict.PFindEstimator",
    "gapquest_jobs.calibration.Calibrator",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
    "functools.partial",
]


class PFindEstimator(ClassifierMixin, BaseEstimator):
    """The served model as one scikit-learn estimator: boosted trees, then the
    calibration map. Input: the `learned.FEATURES` columns, with the taxon group
    already coded by `groups` (unseen groups = -1). This is what MLflow stores."""

    def __init__(self, gbm=None, calibrator: Calibrator | None = None, groups=None):
        self.gbm = gbm
        self.calibrator = calibrator
        self.groups = groups

    @property
    def classes_(self) -> np.ndarray:
        return np.array([0, 1])

    def predict_proba(self, x) -> np.ndarray:
        p = self.gbm.predict_proba(np.asarray(x, dtype=float))[:, 1]
        if self.calibrator is not None:
            p = np.clip(self.calibrator.apply(p), 0.0, 1.0)
        return np.column_stack([1 - p, p])

    def predict(self, x) -> np.ndarray:
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)


@dataclass
class PFindModel:
    """A trained `p_find` model and what it was trained on."""

    models: learned.LearnedGapModels
    calibrator: Calibrator | None
    label_year: int
    train_pairs: int
    train_positives: int

    @property
    def estimator(self) -> PFindEstimator:
        return PFindEstimator(self.models.gbm, self.calibrator, self.models.groups)

    def features(self, pairs: pl.DataFrame) -> np.ndarray:
        """Feature matrix for `pairs` (which must have the `add_features` columns)."""
        return self.models.group_codes(pairs).select(learned.FEATURES).to_numpy().astype(float)

    def predict(self, pairs: pl.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(self.features(pairs))[:, 1]

    def summary(self) -> dict:
        return {
            "label_year": self.label_year,
            "train_pairs": self.train_pairs,
            "train_positives": self.train_positives,
            "gbm_iterations": int(self.models.gbm.n_iter_),
            "calibration": self.calibrator.method if self.calibrator else "none",
        }


def train_p_find(
    records: pl.DataFrame,
    lat0: float,
    params: GapParams | None = None,
    min_label_effort: int = 5,
    seed: int = 7,
    calibration: str | None = SERVED_CALIBRATION,
) -> PFindModel | None:
    """Train on the latest year and calibrate with the previous model's errors on it.
    Returns None if there is too little history."""
    params = params or GapParams()
    years = records["year"].drop_nulls().n_unique() if "year" in records.columns else 0
    if years < 2:
        log.warning("records span less than two years; skipping the learned model")
        return None
    label_year = int(records["year"].max())

    train = labelled_pairs(records, label_year, lat0, params, min_label_effort)
    try:
        models = learned.fit(train, seed)
    except ValueError as e:
        log.warning("skipping the learned model: %s", e)
        return None
    log.info(
        "learned model: trained on %d pairs (%d new records in %d)",
        train.height,
        int(train["label"].sum()),
        label_year,
    )

    cal = None
    if calibration and years >= 3:
        try:
            older = learned.fit(
                labelled_pairs(records, label_year - 1, lat0, params, min_label_effort), seed
            )
            scores = older.predict(train)["learned_gbm"].to_numpy()
            cal = fit_calibrator(scores, train["label"].to_numpy(), calibration)
            log.info("calibrated p_find (%s) on %d", calibration, label_year)
        except ValueError as e:
            log.warning("p_find left uncalibrated: %s", e)

    return PFindModel(models, cal, label_year, train.height, int(train["label"].sum()))


def predict_p_find(
    gaps: pl.DataFrame,
    records: pl.DataFrame,
    lat0: float,
    params: GapParams | None = None,
    min_label_effort: int = 5,
    seed: int = 7,
    calibration: str | None = SERVED_CALIBRATION,
    model: PFindModel | None = None,
) -> pl.DataFrame:
    """Add `p_find` to `gaps` (scored from all `records`). Trains a model unless one is
    given. `p_find` is null if there is too little history to train on.
    `calibration` is "platt", "centred", "isotonic" or None."""
    params = params or GapParams()
    model = model or train_p_find(records, lat0, params, min_label_effort, seed, calibration)
    if model is None:
        return gaps.with_columns(pl.lit(None, dtype=pl.Float64).alias("p_find"))
    current = add_features(gaps, records, lat0, params.cell_km)
    return gaps.join(
        current.select("species_key", "cx", "cy").with_columns(
            pl.Series("p_find", model.predict(current))
        ),
        on=["species_key", "cx", "cy"],
        how="left",
    )
