"""A simple ~1 km square grid.

We use a local equirectangular projection anchored at the region's centre latitude.
Within one US state the distortion is well under 1%, which is plenty for ranking
where to go next. Cells are identified by integer (cx, cy) and a string id
"<region>:<cx>:<cy>" so they are stable across nightly runs.
"""

from __future__ import annotations

import math

import polars as pl

KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON_EQUATOR = 111.320


def km_per_deg_lon(lat0: float) -> float:
    return KM_PER_DEG_LON_EQUATOR * math.cos(math.radians(lat0))


def add_cells(df: pl.DataFrame, lat0: float, cell_km: float = 1.0) -> pl.DataFrame:
    """Add integer cell coordinates `cx`, `cy` to a frame with `lat`/`lon` columns."""
    kx = km_per_deg_lon(lat0) / cell_km
    ky = KM_PER_DEG_LAT / cell_km
    return df.with_columns(
        (pl.col("lon") * kx).floor().cast(pl.Int32).alias("cx"),
        (pl.col("lat") * ky).floor().cast(pl.Int32).alias("cy"),
    )


def cell_centroids(df: pl.DataFrame, lat0: float, cell_km: float = 1.0) -> pl.DataFrame:
    """Add `lat`/`lon` of each cell's centre to a frame with `cx`/`cy` columns."""
    kx = km_per_deg_lon(lat0) / cell_km
    ky = KM_PER_DEG_LAT / cell_km
    return df.with_columns(
        ((pl.col("cy") + 0.5) / ky).alias("lat"),
        ((pl.col("cx") + 0.5) / kx).alias("lon"),
    )


def neighbour_offsets(radius_cells: int, sigma_cells: float) -> pl.DataFrame:
    """Gaussian-weighted offsets within a disc, excluding the centre cell itself."""
    rows = []
    for dx in range(-radius_cells, radius_cells + 1):
        for dy in range(-radius_cells, radius_cells + 1):
            d2 = dx * dx + dy * dy
            if d2 == 0 or d2 > radius_cells * radius_cells:
                continue
            rows.append((dx, dy, math.exp(-d2 / (2 * sigma_cells * sigma_cells))))
    return pl.DataFrame(rows, schema=["dx", "dy", "w"], orient="row").with_columns(
        pl.col("dx").cast(pl.Int32), pl.col("dy").cast(pl.Int32)
    )
