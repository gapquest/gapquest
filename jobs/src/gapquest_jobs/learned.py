"""A learned gap model: combine the gap model's signals with a trained classifier.

The hand-built gap model fixes how neighbour evidence, survey effort and
detectability trade off. The hold-out test showed that this trade-off is off:
species commonness alone predicts new records better. Here a classifier learns the
trade-off from history instead.

Time split, so nothing from the future leaks into training:

* training pairs: features from records before year Y-1, labels = new
  species-in-cell records in Y-1;
* test pairs: features from records before Y, labels = new records in Y.

Both use only cells that people revisited in the label year, so the model learns
"if someone looks here, will they record this species?". That is the probability
a quest needs.

Models: a gradient-boosted tree classifier (scikit-learn's histogram GBM, the same
family as LightGBM) and a logistic regression as the simple learned baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

NUMERIC_FEATURES = (
    "psi",
    "detect",
    "log_effort",
    "gap",
    "log_species_records",
    "log_species_cells",
    "log_cell_richness",
)
CATEGORICAL_FEATURES = ("group_code",)
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Gradient-boosted trees settings, shared by training and experiment tracking.
GBM_PARAMS = {
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": "auto",  # on above 10,000 rows
    "validation_fraction": 0.15,
}


@dataclass
class LearnedGapModels:
    gbm: HistGradientBoostingClassifier
    logistic: object
    groups: list[str]
    # Extra numeric inputs (e.g. habitat covariates, spatial_cv.py). Empty in
    # production, where the inputs are exactly FEATURES.
    extra: tuple[str, ...] = ()

    @property
    def numeric(self) -> tuple[str, ...]:
        return NUMERIC_FEATURES + self.extra

    @property
    def features(self) -> tuple[str, ...]:
        return self.numeric + CATEGORICAL_FEATURES

    def group_codes(self, pairs: pl.DataFrame) -> pl.DataFrame:
        """Encode taxon groups with the training vocabulary; unseen groups get -1."""
        mapping = pl.DataFrame({"group": self.groups, "group_code": range(len(self.groups))})
        return pairs.join(mapping, on="group", how="left").with_columns(
            pl.col("group_code").fill_null(-1)
        )

    def predict(self, pairs: pl.DataFrame) -> pl.DataFrame:
        coded = self.group_codes(pairs)
        x_all = coded.select(self.features).to_numpy().astype(float)
        x_num = coded.select(self.numeric).to_numpy().astype(float)
        return coded.drop("group_code").with_columns(
            pl.Series("learned_gbm", self.gbm.predict_proba(x_all)[:, 1]),
            pl.Series("learned_logistic", self.logistic.predict_proba(x_num)[:, 1]),
        )


def fit(train_pairs: pl.DataFrame, seed: int = 7, extra: tuple[str, ...] = ()) -> LearnedGapModels:
    groups = (
        train_pairs.group_by("group")
        .len()
        .sort(["len", "group"], descending=[True, False])
        .head(30)["group"]
        .to_list()
    )
    models = LearnedGapModels(gbm=None, logistic=None, groups=groups, extra=tuple(extra))  # type: ignore[arg-type]
    # Joins do not keep row order, and the GBM's early-stopping split depends on it:
    # sort so the same data always gives the same model.
    coded = models.group_codes(train_pairs).sort("species_key", "cx", "cy")
    y = coded["label"].to_numpy()
    if coded.height < 50 or y.sum() < 5 or y.sum() == len(y):
        raise ValueError(
            f"Too little training data for the learned model: {coded.height} pairs, "
            f"{int(y.sum())} positives."
        )

    models.gbm = HistGradientBoostingClassifier(
        **GBM_PARAMS,
        categorical_features=[len(models.numeric)],
        random_state=seed,
    ).fit(coded.select(models.features).to_numpy().astype(float), y)

    models.logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)).fit(
        coded.select(models.numeric).to_numpy().astype(float), y
    )
    return models


def feature_importance(
    models: LearnedGapModels, test_pairs: pl.DataFrame, seed: int = 7
) -> list[dict]:
    """Permutation importance of the GBM on the test pairs: how much ROC AUC drops
    when one feature is shuffled."""
    coded = models.group_codes(test_pairs)
    result = permutation_importance(
        models.gbm,
        coded.select(models.features).to_numpy().astype(float),
        coded["label"].to_numpy(),
        scoring="roc_auc",
        n_repeats=5,
        random_state=seed,
    )
    rows = [
        {"feature": f, "auc_drop": float(m), "std": float(s)}
        for f, m, s in zip(
            models.features, result.importances_mean, result.importances_std, strict=True
        )
    ]
    return sorted(rows, key=lambda r: r["auc_drop"], reverse=True)
