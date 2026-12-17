import io

import numpy as np
import polars as pl
import pytest
from gapquest_jobs.habitat import (
    HABITAT_FEATURES,
    Raster,
    albers_conus,
    cell_points,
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
