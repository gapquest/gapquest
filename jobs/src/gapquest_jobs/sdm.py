"""A per-species habitat model (species distribution model, SDM).

For each species, a regularised logistic regression separates the cells where it
was recorded (presences) from all other cells where people recorded anything
(target-group background). Inputs are the habitat covariates of habitat.py and
their squares, so a species can prefer a middle elevation or a middle amount of
forest. This is the MaxEnt family of models: presence-background logistic
regression with linear and quadratic features approximates MaxEnt (Fithian &
Hastie 2013, Annals of Applied Statistics 7:1917). Using only surveyed cells as
background corrects for where people look (Phillips et al. 2009, Ecological
Applications 19:181).

It uses habitat only: no neighbours, no effort, no commonness. Its scores are
comparable within a species, not across species, so it is judged with the
per-species AUC (evaluate.per_species_auc).
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .grid import add_cells
from .habitat import HABITAT_FEATURES, add_habitat_covariates

MIN_PRESENCE_CELLS = 20  # fewer and the species gets no model (score null)
# Inputs of the learned model with habitat and the species model's score.
HABITAT_INPUTS = (*HABITAT_FEATURES, "habitat_sdm_filled")


def _design(h: pl.DataFrame) -> np.ndarray:
    x = h.select(HABITAT_FEATURES).to_numpy().astype(float)
    return np.hstack([x, x * x])


def add_habitat_sdm(
    pairs: pl.DataFrame,
    train: pl.DataFrame,
    habitat: pl.DataFrame,
    lat0: float,
    cell_km: float = 1.0,
    min_cells: int = MIN_PRESENCE_CELLS,
) -> pl.DataFrame:
    """Add `habitat_sdm`: each species' habitat suitability in each pair's cell,
    from a model fitted on `train` records. Null where the species has fewer than
    `min_cells` presence cells or the cell has no habitat data."""
    habitat = habitat.drop_nulls(HABITAT_FEATURES)
    rec = add_cells(train.select("species_key", "lat", "lon"), lat0, cell_km)
    surveyed = rec.select("cx", "cy").unique().join(habitat, on=["cx", "cy"], how="inner")
    background = surveyed.sort("cx", "cy").with_row_index("row")
    if background.is_empty():  # no recorded cell has habitat data: no species model
        return pairs.with_columns(pl.lit(None, dtype=pl.Float64).alias("habitat_sdm"))
    scaler = StandardScaler().fit(_design(background))
    x_bg = scaler.transform(_design(background))

    presence = (
        rec.select("species_key", "cx", "cy")
        .unique()
        .join(background.select("cx", "cy", "row"), on=["cx", "cy"], how="inner")
    )
    counts = presence.group_by("species_key").len().filter(pl.col("len") >= min_cells)
    wanted = set(pairs["species_key"].unique().to_list())
    targets = (
        pairs.select("species_key", "cx", "cy")
        .unique()
        .join(habitat, on=["cx", "cy"], how="inner")
        .partition_by("species_key", as_dict=True)
    )

    out = []
    for (species,), rows in presence.join(counts, on="species_key").group_by(
        "species_key", maintain_order=True
    ):
        cells = targets.get((species,))
        if species not in wanted or cells is None:
            continue
        y = np.zeros(background.height)
        y[rows["row"].to_numpy()] = 1
        model = LogisticRegression(C=1.0, max_iter=500).fit(x_bg, y)
        score = model.predict_proba(scaler.transform(_design(cells)))[:, 1]
        out.append(
            cells.select("species_key", "cx", "cy").with_columns(pl.Series("habitat_sdm", score))
        )

    scores = (
        pl.concat(out)
        if out
        else pl.DataFrame(
            schema={
                "species_key": pl.Int64,
                "cx": pl.Int32,
                "cy": pl.Int32,
                "habitat_sdm": pl.Float64,
            }
        )
    )
    return pairs.join(
        scores.with_columns(pl.col("species_key").cast(pairs.schema["species_key"])),
        on=["species_key", "cx", "cy"],
        how="left",
    )


def add_habitat(
    pairs: pl.DataFrame, train: pl.DataFrame, habitat: pl.DataFrame, lat0: float, cell_km: float
) -> pl.DataFrame:
    """Join habitat covariates (cells without them get the regional mean) and each
    species' habitat suitability from records in `train` (`habitat_sdm`, and
    `habitat_sdm_filled` with the mean where a species has no model)."""
    pairs = add_habitat_sdm(add_habitat_covariates(pairs, habitat), train, habitat, lat0, cell_km)
    fill = pairs["habitat_sdm"].mean()
    return pairs.with_columns(
        pl.col("habitat_sdm")
        .fill_null(fill if fill is not None else 0.0)
        .alias("habitat_sdm_filled")
    )
