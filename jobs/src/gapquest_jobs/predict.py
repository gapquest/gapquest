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

4. Habitat (optional): with a habitat table for the region (habitat.py), the model
   can also take the cell's land cover and elevation, and each species' habitat
   model score (sdm.py, `HABITAT_SPECIES_MODEL`), as inputs. The nightly job
   serves that version only when it beats both the gap model and the model without
   habitat on the hold-out test (promotion.py). A region without a habitat table
   gets the model without habitat.

5. Train weekly, score nightly: the weekly `train` job runs steps 1-4 and registers
   the model in MLflow (registry.py); the nightly refresh loads it and only scores.
   Training keeps every new record and a weighted sample of the other pairs
   (learned.sample_negatives).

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
from .habitat import HABITAT_FEATURES, add_habitat_covariates
from .sdm import HABITAT_INPUTS, add_habitat

log = logging.getLogger(__name__)


# Types inside a saved PFindEstimator that are not standard scikit-learn estimators.
# MLflow stores scikit-learn models with skops, which only loads types it is told to
# trust; this is that list.
# The map production serves; `calibration_report` compares all of them.
SERVED_CALIBRATION = "platt"

# With a habitat table, the served challenger also takes each species' habitat model
# score (sdm.py) as an input. See "Habitat in the served model" in docs/gap-scoring.md.
HABITAT_SPECIES_MODEL = True

# Rows scored at once by `PFindModel.predict`.
PREDICT_BATCH = 500_000

TRUSTED_TYPES = [
    "gapquest_jobs.predict.PFindEstimator",
    "gapquest_jobs.calibration.Calibrator",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.utils.validation.check_array",
    "functools.partial",
]


class PFindEstimator(ClassifierMixin, BaseEstimator):
    """The served model as one scikit-learn estimator: boosted trees, then the
    calibration map. Input: the model's feature columns (`PFindModel.inputs`: the
    `learned` numeric features, then any habitat covariates, then the taxon group
    already coded by `groups`, unseen groups = -1). This is what MLflow stores."""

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


def add_habitat_inputs(
    pairs: pl.DataFrame,
    records: pl.DataFrame,
    habitat: pl.DataFrame | None,
    species_model: bool,
    lat0: float,
    cell_km: float = 1.0,
) -> pl.DataFrame:
    """Add habitat inputs to `pairs`: nothing without `habitat`; else the cell's
    covariates and, with `species_model`, each species' habitat score fitted on
    `records`."""
    if habitat is None:
        return pairs
    if species_model:
        return add_habitat(pairs, records, habitat, lat0, cell_km)
    return add_habitat_covariates(pairs, habitat)


@dataclass
class PFindModel:
    """A `p_find` model ready to score, and what it was trained on. Built by
    `train_p_find`, or loaded from the MLflow registry (registry.py)."""

    estimator: PFindEstimator
    # Feature columns, in the estimator's order (learned.LearnedGapModels.features).
    inputs: tuple[str, ...]
    label_year: int
    train_pairs: int
    train_positives: int
    # Habitat table whose covariates the model takes as inputs (None: no habitat).
    habitat: pl.DataFrame | None = None
    # Also each species' habitat model score (sdm.py), fitted on the records given.
    species_model: bool = False
    gbm_iterations: int = 0
    # Share of "not found" training pairs kept (learned.sample_negatives).
    negative_rate: float = 1.0
    # A few rows of inputs, stored with the model in MLflow.
    example: np.ndarray | None = None

    def prepare(
        self, pairs: pl.DataFrame, records: pl.DataFrame, lat0: float, cell_km: float = 1.0
    ) -> pl.DataFrame:
        """Add the habitat inputs the model uses (see `add_habitat_inputs`)."""
        return add_habitat_inputs(pairs, records, self.habitat, self.species_model, lat0, cell_km)

    def features(self, pairs: pl.DataFrame) -> np.ndarray:
        """Feature matrix for `pairs`, which must have the `add_features` columns and
        the habitat inputs from `prepare`."""
        coded = learned.group_codes(pairs, self.estimator.groups)
        return coded.select(self.inputs).to_numpy().astype(float)

    def predict(self, pairs: pl.DataFrame) -> np.ndarray:
        """`p_find` for each row of `pairs`, in order. Scored in batches, so the
        float64 feature matrix of all current gaps (millions of rows) never exists
        at once."""
        out = np.empty(pairs.height)
        for start in range(0, pairs.height, PREDICT_BATCH):
            part = pairs.slice(start, PREDICT_BATCH)
            out[start : start + part.height] = self.estimator.predict_proba(self.features(part))[
                :, 1
            ]
        return out

    def summary(self) -> dict:
        cal = self.estimator.calibrator
        return {
            "label_year": self.label_year,
            "train_pairs": self.train_pairs,
            "train_positives": self.train_positives,
            "negative_rate": self.negative_rate,
            "gbm_iterations": self.gbm_iterations,
            "calibration": cal.method if cal else "none",
            "habitat": self.habitat is not None,
            "species_model": self.species_model,
            "inputs": list(self.inputs),
        }


def served_inputs(habitat_available: bool) -> list[tuple[str, ...]]:
    """Input lists the nightly job can compute: without a habitat table only the
    learned features; with one, also the habitat versions (`train_p_find`)."""
    out = [learned.FEATURES]
    if habitat_available:
        for extra in (HABITAT_FEATURES, HABITAT_INPUTS):
            out.append((*learned.NUMERIC_FEATURES, *extra, *learned.CATEGORICAL_FEATURES))
    return out


def train_p_find(
    records: pl.DataFrame,
    lat0: float,
    params: GapParams | None = None,
    min_label_effort: int = 5,
    seed: int = 7,
    calibration: str | None = SERVED_CALIBRATION,
    habitat: pl.DataFrame | None = None,
    species_model: bool = False,
    negative_rate: float = learned.NEGATIVE_RATE,
) -> PFindModel | None:
    """Train on the latest year and calibrate with the previous model's errors on it.
    With `habitat`, the cell's habitat covariates are extra inputs, and with
    `species_model` also each species' habitat model score (fitted, like the other
    features, only on records before the label year). Training keeps every new
    record and a share `negative_rate` of the other pairs, weighted
    (learned.sample_negatives). Returns None if there is too little history."""
    params = params or GapParams()
    species_model = species_model and habitat is not None
    extra = () if habitat is None else HABITAT_INPUTS if species_model else HABITAT_FEATURES

    def pairs_for(year: int) -> pl.DataFrame:
        pairs = labelled_pairs(records, year, lat0, params, min_label_effort)
        pairs = learned.sample_negatives(pairs, negative_rate, seed)
        before = records.filter(pl.col("year") < year)
        return add_habitat_inputs(pairs, before, habitat, species_model, lat0, params.cell_km)

    years = records["year"].drop_nulls().n_unique() if "year" in records.columns else 0
    if years < 2:
        log.warning("records span less than two years; skipping the learned model")
        return None
    label_year = int(records["year"].max())

    train = pairs_for(label_year)
    try:
        models = learned.fit(train, seed, extra)
    except ValueError as e:
        log.warning("skipping the learned model: %s", e)
        return None
    log.info(
        "learned model: trained on %d pairs (%d new records in %d, negatives kept: %g)",
        train.height,
        int(train["label"].sum()),
        label_year,
        negative_rate,
    )

    cal = None
    if calibration and years >= 3:
        try:
            older = learned.fit(pairs_for(label_year - 1), seed, extra)
            scores = older.predict(train)["learned_gbm"].to_numpy()
            weights = train[learned.WEIGHT].to_numpy() if learned.WEIGHT in train.columns else None
            cal = fit_calibrator(scores, train["label"].to_numpy(), calibration, weights)
            log.info("calibrated p_find (%s) on %d", calibration, label_year)
        except ValueError as e:
            log.warning("p_find left uncalibrated: %s", e)

    positives = int(train["label"].sum())
    return PFindModel(
        estimator=PFindEstimator(models.gbm, cal, models.groups),
        inputs=models.features,
        label_year=label_year,
        train_pairs=train.height,
        train_positives=positives,
        habitat=habitat,
        species_model=species_model,
        gbm_iterations=int(models.gbm.n_iter_),
        negative_rate=negative_rate,
        example=models.group_codes(train.head(5)).select(models.features).to_numpy().astype(float),
    )


def predict_p_find(
    gaps: pl.DataFrame,
    records: pl.DataFrame,
    lat0: float,
    params: GapParams | None = None,
    min_label_effort: int = 5,
    seed: int = 7,
    calibration: str | None = SERVED_CALIBRATION,
    model: PFindModel | None = None,
    habitat: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Add `p_find` to `gaps` (scored from all `records`). Trains a model unless one is
    given (with `habitat` inputs if a table is given). `p_find` is null if there is
    too little history to train on. `calibration` is "platt", "centred", "isotonic"
    or None."""
    params = params or GapParams()
    model = model or train_p_find(
        records, lat0, params, min_label_effort, seed, calibration, habitat
    )
    if model is None:
        return gaps.with_columns(pl.lit(None, dtype=pl.Float64).alias("p_find"))
    # Only the columns the model reads: gaps can have millions of rows.
    inputs = gaps.select("species_key", "cx", "cy", "psi", "detect", "effort", "gap")
    current = model.prepare(
        add_features(inputs, records, lat0, params.cell_km), records, lat0, params.cell_km
    )
    return gaps.join(
        current.select("species_key", "cx", "cy").with_columns(
            pl.Series("p_find", model.predict(current))
        ),
        on=["species_key", "cx", "cy"],
        how="left",
    )
