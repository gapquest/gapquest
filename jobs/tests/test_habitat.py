import io

import numpy as np
import polars as pl
import pytest
from gapquest_jobs.habitat import (
    HABITAT_FEATURES,
    Raster,
    add_habitat_covariates,
    albers_conus,
    cell_points,
    dominant_land,
    habitat_notes,
    read_geotiff,
    region_cells,
    summarise,
)
from gapquest_jobs.regions import get_region

from .conftest import LAT0


def test_albers_matches_the_reference_projection():
    # EPSG:4326 -> EPSG:5070 from PROJ (pyproj), Trenton and Washington State
    x, y = albers_conus(np.array([40.05, 48.9]), np.array([-74.75, -122.0]))
    assert np.allclose(x, [1782040.884, -1905287.049], atol=0.01)
    assert np.allclose(y, [2092651.724, 3139506.543], atol=0.01)


def test_raster_sample_uses_the_nearest_pixel_and_marks_outside_and_nodata():
    r = Raster(np.array([[1, 2], [3, 0]]), x0=0.0, y0=20.0, dx=10.0, dy=10.0, nodata=0)
    got = r.sample(np.array([5.0, 15.0, 5.0, 15.0, -1.0]), np.array([15.0, 15.0, 5.0, 5.0, 5.0]))
    assert got[:3].tolist() == [1.0, 2.0, 3.0]
    assert np.isnan(got[3]) and np.isnan(got[4])  # no-data, then outside


def test_read_geotiff_with_a_model_transformation():
    tifffile = pytest.importorskip("tifffile")
    buf = io.BytesIO()
    transform = (120.0, 0, 0, 1000.0, 0, -120.0, 0, 2000.0, 0, 0, 0, 0, 0, 0, 0, 1)
    tifffile.imwrite(
        buf,
        np.array([[11, 41], [82, 0]], dtype=np.uint8),
        extratags=[
            (34264, 12, 16, transform),  # ModelTransformation
            (34735, 3, 8, (1, 1, 0, 1, 3072, 0, 1, 5070)),  # GeoKeys: EPSG:5070
        ],
    )
    r = read_geotiff(buf.getvalue(), nodata=0)
    assert (r.x0, r.y0, r.dx, r.dy) == (1000.0, 2000.0, 120.0, 120.0)
    assert r.sample(np.array([1130.0]), np.array([1950.0])).tolist() == [41.0]


def test_cell_points_fill_each_cell():
    cells = pl.DataFrame(
        {"cx": [-7000, -6999], "cy": [4400, 4400]}, schema={"cx": pl.Int32, "cy": pl.Int32}
    )
    idx, lat, lon = cell_points(cells, LAT0, k=4)
    assert idx.tolist() == [0] * 16 + [1] * 16
    from gapquest_jobs.grid import add_cells

    back = add_cells(pl.DataFrame({"lat": lat, "lon": lon}), LAT0)
    assert back["cx"].to_list() == [-7000] * 16 + [-6999] * 16
    assert set(back["cy"].to_list()) == {4400}


def test_region_cells_cover_the_bounding_box():
    cells = region_cells(get_region("us-nj"))
    assert 30_000 < cells.height < 50_000  # New Jersey's box is about 150 x 270 km


def test_summarise_shares_diversity_and_elevation():
    cells = pl.DataFrame({"cx": [0, 1, 2], "cy": [0, 0, 0]})
    idx = np.repeat([0, 1, 2], 4)
    land = np.array([41, 41, 82, 82, 21, 22, 23, 24, np.nan, np.nan, np.nan, np.nan])
    elev = np.array([10, 20, 30, 40, 5, 5, 5, 5, 0, 0, 0, 0], dtype=float)
    out = summarise(cells, idx, land, elev)
    assert out["cx"].to_list() == [0, 1]  # the cell without land data is dropped
    a, b = out.row(0, named=True), out.row(1, named=True)
    assert a["land_forest"] == pytest.approx(0.5) and a["land_agriculture"] == pytest.approx(0.5)
    assert a["land_diversity"] == pytest.approx(np.log(2), abs=1e-3)
    assert a["elev_mean"] == pytest.approx(25.0) and a["elev_sd"] == pytest.approx(11.18, abs=0.01)
    assert b["land_developed"] == pytest.approx(1.0) and b["land_diversity"] == pytest.approx(0.0)
    assert set(HABITAT_FEATURES) <= set(out.columns)


def test_saved_habitat_files_are_complete():
    for slug in ("us-nj", "us-ma", "us-md"):
        h = pl.read_parquet(f"data/habitat/{slug}.parquet")
        assert h.height > 30_000 and h.select("cx", "cy").is_duplicated().sum() == 0
        shares = h.select(
            [f for f in HABITAT_FEATURES if f.startswith("land_") and f != "land_diversity"]
        )
        assert (shares.sum_horizontal() - 1).abs().max() < 0.01


def _cells(rows):
    """rows: (cx, cy, {group: share}) -> a habitat table."""
    out = []
    for cx, cy, shares in rows:
        row = {f: 0.0 for f in HABITAT_FEATURES}
        row.update({f"land_{g}": v for g, v in shares.items()}, cx=cx, cy=cy, elev_mean=10.0)
        out.append(row)
    return pl.DataFrame(out).with_columns(pl.col("cx", "cy").cast(pl.Int32))


def test_covariates_fill_cells_without_habitat_with_the_mean():
    habitat = _cells([(0, 0, {"forest": 1.0}), (1, 0, {"forest": 0.5})])
    pairs = pl.DataFrame({"species_key": [1, 1], "cx": [0, 5], "cy": [0, 0]}).with_columns(
        pl.col("cx", "cy").cast(pl.Int32)
    )
    out = add_habitat_covariates(pairs, habitat)
    assert out.height == 2 and out["land_forest"].to_list() == [1.0, 0.75]
    # Joining twice replaces the columns instead of failing.
    assert add_habitat_covariates(out, habitat).columns == out.columns


def test_dominant_land_needs_half_the_cell():
    habitat = _cells([(0, 0, {"forest": 0.7, "wetland": 0.3}), (1, 0, {"forest": 0.4})])
    assert dominant_land(habitat)["land"].to_list() == ["forest", None]


def test_habitat_note_only_when_cell_and_species_agree(make_records):
    # 30 forest cells (x 0-29) and 30 farmland cells (x 30-59) in one row.
    habitat = _cells(
        [(x, 0, {"forest": 0.9, "agriculture": 0.1}) for x in range(30)]
        + [(x, 0, {"agriculture": 0.8, "forest": 0.2}) for x in range(30, 60)]
    )
    records = make_records(
        [(1, x, 0, 1) for x in range(25)]  # species 1: forest cells only
        + [(2, x, 0, 1) for x in range(0, 60, 2)]  # species 2: everywhere
        + [(3, x, 0, 1) for x in range(5)]  # species 3: too few cells
        + [(9, x, 0, 1) for x in range(60)]  # effort everywhere
    )
    pairs = pl.DataFrame(
        {"species_key": [1, 1, 2, 3], "cx": [28, 40, 28, 28], "cy": [0, 0, 0, 0]}
    ).with_columns(pl.col("cx", "cy").cast(pl.Int32))
    out = habitat_notes(pairs, records, habitat, LAT0).sort("species_key", "cx")
    assert out["habitat_note"].to_list() == [
        "Good habitat: mostly forest, like most places it has been recorded",
        None,  # farmland cell: not what species 1 is recorded in
        None,  # species 2 is recorded in forest no more than records in general
        None,  # species 3 has too few recorded cells to say
    ]


def test_habitat_note_never_praises_built_up_land(make_records):
    habitat = _cells(
        [(x, 0, {"developed": 0.9, "forest": 0.1}) for x in range(30)]
        + [(x, 0, {"forest": 0.9, "developed": 0.1}) for x in range(30, 90)]
    )
    records = make_records([(1, x, 0, 1) for x in range(25)] + [(9, x, 0, 1) for x in range(90)])
    pairs = pl.DataFrame({"species_key": [1], "cx": [10], "cy": [0]}).with_columns(
        pl.col("cx", "cy").cast(pl.Int32)
    )
    assert habitat_notes(pairs, records, habitat, LAT0)["habitat_note"].to_list() == [None]
