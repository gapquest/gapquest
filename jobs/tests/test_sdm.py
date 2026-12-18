import numpy as np
import polars as pl
import pytest
from gapquest_jobs.evaluate import per_species_auc, per_species_compare
from gapquest_jobs.grid import cell_centroids
from gapquest_jobs.habitat import HABITAT_FEATURES
from gapquest_jobs.sdm import add_habitat_sdm

from .conftest import LAT0


def _habitat(n=30):
    """A strip of cells whose forest share rises from west to east."""
    rows = []
    for cx in range(n):
        for cy in range(4):
            forest = cx / (n - 1)
            row = {f: 0.0 for f in HABITAT_FEATURES}
            row.update(cx=7000 + cx, cy=4400 + cy, land_forest=forest, land_developed=1 - forest)
            row.update(elev_mean=50.0 + cy, elev_sd=1.0)
            rows.append(row)
    return pl.DataFrame(rows).with_columns(pl.col("cx", "cy").cast(pl.Int32))


def _records(habitat):
    """Species 1 lives in forest (eastern cells), species 2 in towns (western);
    every cell was surveyed."""
    cells = cell_centroids(habitat.select("cx", "cy", "land_forest"), LAT0)
    rows = []
    for c in cells.iter_rows(named=True):
        rows.append((99, c["lat"], c["lon"]))  # effort everywhere (background)
        if c["land_forest"] > 0.6:
            rows.append((1, c["lat"], c["lon"]))
        if c["land_forest"] < 0.4:
            rows.append((2, c["lat"], c["lon"]))
    return pl.DataFrame(rows, schema=["species_key", "lat", "lon"], orient="row")


def test_sdm_learns_each_species_habitat():
    habitat = _habitat()
    pairs = pl.DataFrame(
        {"species_key": [1, 1, 2, 2], "cx": [7002, 7027, 7002, 7027], "cy": [4401] * 4}
    ).with_columns(pl.col("cx", "cy").cast(pl.Int32))
    out = add_habitat_sdm(pairs, _records(habitat), habitat, LAT0, min_cells=5)
    s = {(k, x): v for k, x, v in out.select("species_key", "cx", "habitat_sdm").iter_rows()}
    assert s[(1, 7027)] > s[(1, 7002)]  # forest species: forest cell scores higher
    assert s[(2, 7002)] > s[(2, 7027)]  # town species: the opposite


def test_sdm_skips_rare_species_and_cells_without_habitat():
    habitat = _habitat()
    pairs = pl.DataFrame(
        {"species_key": [1, 3], "cx": [99999, 7002], "cy": [1, 4401]}
    ).with_columns(pl.col("cx", "cy").cast(pl.Int32))
    out = add_habitat_sdm(pairs, _records(habitat), habitat, LAT0, min_cells=5)
    assert out["habitat_sdm"].null_count() == 2  # no habitat there; species 3 never recorded


def test_per_species_auc_ignores_ranking_between_species():
    # species 1 is common (high score everywhere) but its score has no "where" signal
    rows = [(1, i, 0, int(i < 3), 10.0, float(i < 3)) for i in range(10)]
    rows += [(2, i, 0, int(i < 3), 1.0, float(i < 3)) for i in range(10)]
    pairs = pl.DataFrame(
        rows, schema=["species_key", "cx", "cy", "label", "common", "where"], orient="row"
    )
    assert per_species_auc(pairs, "common")["mean_auc"] == pytest.approx(0.5)
    assert per_species_auc(pairs, "where")["mean_auc"] == pytest.approx(1.0)
    c = per_species_compare(pairs, "where", "common", n=200)
    assert c["auc_difference"] == pytest.approx(0.5) and c["species"] == 2


def test_per_species_auc_needs_enough_new_records():
    pairs = pl.DataFrame(
        {
            "species_key": [1] * 5,
            "cx": range(5),
            "cy": [0] * 5,
            "label": [1, 1, 0, 0, 0],
            "s": np.arange(5.0),
        }
    )
    assert per_species_auc(pairs, "s")["species"] == 0  # 2 new records < 3


def test_sdm_without_any_overlap_gives_null_scores():
    habitat = _habitat()
    records = _records(habitat).with_columns(pl.col("lat") + 5.0)  # far from every cell
    pairs = habitat.select("cx", "cy").with_columns(pl.lit(1).alias("species_key"))
    out = add_habitat_sdm(pairs, records, habitat, LAT0)
    assert out.height == pairs.height and out["habitat_sdm"].null_count() == out.height
