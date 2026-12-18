"""Habitat covariates for every 1 km cell of a region.

The gap and `p_find` models learn only from past records, so they know where people
have looked, not what the land is like. Species live where their habitat is, so a
scientific model of where species live needs habitat inputs. This module builds
them once per region and saves a small table, `data/habitat/<region>.parquet`
(one row per cell); the nightly job reads that file and never calls these servers.

Sources (both US government, public domain; see docs/data-sources.md):

* **Land cover:** National Land Cover Database 2021 (NLCD, USGS/MRLC), 30 m classes,
  read at 120 m from the MRLC web coverage service in its own Albers projection
  (EPSG:5070). Each cell gets the share of each habitat group and a habitat
  diversity index.
* **Elevation:** USGS 3D Elevation Program (3DEP), read at about 250 m. Each cell
  gets its mean elevation and the spread within it (ruggedness).

Each cell is sampled at a k x k grid of points (8 x 8 by default, about 125 m
apart); a cell's values are summaries of its points. Points are converted to
Albers with the standard formulas (Snyder 1987) on the GRS80 ellipsoid. NAD83 and
WGS84 differ by about a metre, far below the 120 m sampling.
"""

from __future__ import annotations

import io
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from .grid import KM_PER_DEG_LAT, add_cells, km_per_deg_lon
from .regions import Region

log = logging.getLogger(__name__)

HABITAT_DIR = Path("data/habitat")

NLCD_WCS = "https://www.mrlc.gov/geoserver/mrlc_download/wcs"
NLCD_COVERAGE = "mrlc_download__NLCD_2021_Land_Cover_L48"
NLCD_SCALE = 0.25  # 30 m pixels read at 120 m
NLCD_TILE_M = 100_000  # Albers metres per request
DEM_URL = (
    "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
)
DEM_DEG = 0.0025  # about 250 m
DEM_TILE_DEG = 1.0  # degrees per request; a whole state at once times out

# NLCD classes grouped into habitat types. 0 = no data (outside the US, open sea).
LAND_GROUPS = {
    "water": (11, 12),
    "developed": (21, 22, 23, 24),
    "barren": (31,),
    "forest": (41, 42, 43),
    "shrub_grass": (51, 52, 71, 72, 73, 74),
    "agriculture": (81, 82),
    "wetland": (90, 95),
}
LAND_FEATURES = tuple(f"land_{g}" for g in LAND_GROUPS)
HABITAT_FEATURES = (*LAND_FEATURES, "land_diversity", "elev_mean", "elev_sd")


# --- Albers equal-area (EPSG:5070, NAD83 / Conus Albers) ---------------------

_A = 6378137.0
_F = 1 / 298.257222101
_E2 = 2 * _F - _F * _F
_E = math.sqrt(_E2)


def _q(phi: np.ndarray) -> np.ndarray:
    s = np.sin(phi)
    return (1 - _E2) * (s / (1 - _E2 * s * s) - np.log((1 - _E * s) / (1 + _E * s)) / (2 * _E))


def _m(phi: float) -> float:
    s = math.sin(phi)
    return math.cos(phi) / math.sqrt(1 - _E2 * s * s)


def albers_conus(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Degrees to EPSG:5070 metres: standard parallels 29.5 and 45.5 N, origin 23 N 96 W."""
    p1, p2, p0, l0 = (math.radians(d) for d in (29.5, 45.5, 23.0, -96.0))
    m1, m2 = _m(p1), _m(p2)
    q1, q2, q0 = (float(_q(np.array(p))) for p in (p1, p2, p0))
    n = (m1 * m1 - m2 * m2) / (q2 - q1)
    c = m1 * m1 + n * q1
    rho0 = _A * math.sqrt(c - n * q0) / n
    rho = _A * np.sqrt(c - n * _q(np.radians(np.asarray(lat, float)))) / n
    theta = n * (np.radians(np.asarray(lon, float)) - l0)
    return rho * np.sin(theta), rho0 - rho * np.cos(theta)


# --- Rasters ----------------------------------------------------------------


@dataclass
class Raster:
    """A north-up grid: the value at column i, row j covers x0 + i*dx, y0 - j*dy."""

    values: np.ndarray
    x0: float
    y0: float
    dx: float
    dy: float
    nodata: float | None = None

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Nearest pixel at each point; NaN outside the grid or on no-data."""
        col = np.floor((np.asarray(x) - self.x0) / self.dx).astype(np.int64)
        row = np.floor((self.y0 - np.asarray(y)) / self.dy).astype(np.int64)
        h, w = self.values.shape
        ok = (col >= 0) & (col < w) & (row >= 0) & (row < h)
        out = np.full(col.shape, np.nan)
        out[ok] = self.values[row[ok], col[ok]]
        if self.nodata is not None:
            out[out == self.nodata] = np.nan
        return out


def read_geotiff(data: bytes, nodata: float | None = None) -> Raster:
    """A single-band, north-up GeoTIFF from bytes."""
    import tifffile  # optional dependency: uv sync --extra habitat

    # MRLC writes no-data as "0.0", which tifffile warns about; the value is set here.
    logging.getLogger("tifffile").setLevel(logging.ERROR)

    with tifffile.TiffFile(io.BytesIO(data)) as tif:
        geo = tif.geotiff_metadata or {}
        values = tif.pages[0].asarray()
    if "ModelTransformation" in geo:
        t = geo["ModelTransformation"]
        x0, dx, y0, dy = t[0][3], t[0][0], t[1][3], -t[1][1]
    else:
        scale, tie = geo["ModelPixelScale"], geo["ModelTiepoint"]
        x0, y0, dx, dy = tie[3] - tie[0] * scale[0], tie[4] + tie[1] * scale[1], scale[0], scale[1]
    return Raster(values, float(x0), float(y0), float(dx), float(dy), nodata)


def _get(client: httpx.Client, url: str, params: dict) -> bytes:
    for attempt in range(4):
        try:
            resp = client.get(url, params=params, timeout=120)
            resp.raise_for_status()
            if not resp.headers.get("content-type", "").startswith("image/"):
                raise ValueError(f"not an image: {resp.text[:200]}")
            return resp.content
        except (httpx.HTTPError, ValueError):
            if attempt == 3:
                raise
            log.warning("habitat download failed, retrying")
            time.sleep(5 * 2**attempt)
    raise RuntimeError("unreachable")


def nlcd_tiles(client: httpx.Client, xmin: float, ymin: float, xmax: float, ymax: float):
    """NLCD land cover rasters covering an Albers box, one per 100 km tile."""
    step = NLCD_TILE_M
    for x in np.arange(math.floor(xmin / step) * step, xmax, step):
        for y in np.arange(math.floor(ymin / step) * step, ymax, step):
            params = [
                ("service", "WCS"),
                ("version", "2.0.1"),
                ("request", "GetCoverage"),
                ("coverageId", NLCD_COVERAGE),
                ("subset", f"X({x:.0f},{x + step:.0f})"),
                ("subset", f"Y({y:.0f},{y + step:.0f})"),
                ("format", "image/geotiff"),
                ("scalefactor", str(NLCD_SCALE)),
            ]
            yield read_geotiff(_get(client, NLCD_WCS, params), nodata=0)


def dem_tiles(client: httpx.Client, bbox: tuple[float, float, float, float]):
    """3DEP elevation rasters covering a lat/lon box, one per 1-degree tile."""
    w, s, e, n = bbox
    for x in np.arange(w, e, DEM_TILE_DEG):
        for y in np.arange(s, n, DEM_TILE_DEG):
            yield dem_raster(client, (x, y, min(x + DEM_TILE_DEG, e), min(y + DEM_TILE_DEG, n)))


def dem_raster(client: httpx.Client, bbox: tuple[float, float, float, float]) -> Raster:
    w, s, e, n = bbox
    params = {
        "bbox": f"{w},{s},{e},{n}",
        "bboxSR": 4326,
        "imageSR": 4326,
        "size": f"{math.ceil((e - w) / DEM_DEG)},{math.ceil((n - s) / DEM_DEG)}",
        "format": "tiff",
        "pixelType": "F32",
        "interpolation": "RSP_BilinearInterpolation",
        "f": "image",
    }
    return read_geotiff(_get(client, DEM_URL, params))


# --- Cells ------------------------------------------------------------------


def region_cells(region: Region, cell_km: float = 1.0) -> pl.DataFrame:
    """Every grid cell whose centre is inside the region's bounding box."""
    w, s, e, n = region.bbox
    kx = km_per_deg_lon(region.center[0]) / cell_km
    ky = KM_PER_DEG_LAT / cell_km
    cx = np.arange(math.floor(w * kx), math.floor(e * kx) + 1, dtype=np.int32)
    cy = np.arange(math.floor(s * ky), math.floor(n * ky) + 1, dtype=np.int32)
    gx, gy = np.meshgrid(cx, cy)
    return pl.DataFrame({"cx": gx.ravel(), "cy": gy.ravel()})


def cell_points(cells: pl.DataFrame, lat0: float, cell_km: float = 1.0, k: int = 8):
    """k x k sample points per cell: (cell index per point, lat, lon)."""
    kx = km_per_deg_lon(lat0) / cell_km
    ky = KM_PER_DEG_LAT / cell_km
    offsets = (np.arange(k) + 0.5) / k
    ox, oy = np.meshgrid(offsets, offsets)
    cx = cells["cx"].to_numpy()[:, None] + ox.ravel()[None, :]
    cy = cells["cy"].to_numpy()[:, None] + oy.ravel()[None, :]
    idx = np.repeat(np.arange(cells.height), k * k)
    return idx, (cy / ky).ravel(), (cx / kx).ravel()


def summarise(
    cells: pl.DataFrame, idx: np.ndarray, land: np.ndarray, elev: np.ndarray
) -> pl.DataFrame:
    """Per-cell habitat from point samples: share of each land group among points
    with land data, Shannon diversity of the groups, and elevation mean and spread.
    Cells with no land data (open sea, outside the US) get nulls."""
    n = cells.height
    valid = ~np.isnan(land)
    counts = np.bincount(idx[valid], minlength=n).astype(float)
    shares = {}
    for group, classes in LAND_GROUPS.items():
        hit = valid & np.isin(land, classes)
        shares[group] = np.bincount(idx[hit], minlength=n) / np.where(counts > 0, counts, np.nan)
    stacked = np.vstack(list(shares.values()))
    with np.errstate(divide="ignore", invalid="ignore"):
        diversity = -np.nansum(np.where(stacked > 0, stacked * np.log(stacked), 0.0), axis=0)
    diversity[counts == 0] = np.nan

    ok = ~np.isnan(elev)
    m = np.bincount(idx[ok], minlength=n).astype(float)
    s1 = np.bincount(idx[ok], weights=elev[ok], minlength=n)
    s2 = np.bincount(idx[ok], weights=elev[ok] ** 2, minlength=n)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(m > 0, s1 / m, np.nan)
        sd = np.sqrt(np.maximum(np.where(m > 0, s2 / m - mean * mean, np.nan), 0.0))

    cols = {f"land_{g}": v for g, v in shares.items()}
    cols.update({"land_diversity": diversity, "elev_mean": mean, "elev_sd": sd})
    out = cells.with_columns(
        [pl.Series(k, np.round(v, 3), dtype=pl.Float32, nan_to_null=True) for k, v in cols.items()]
    )
    return out.filter(pl.col("land_forest").is_not_null())


def build_habitat(region: Region, cell_km: float = 1.0, k: int = 8) -> pl.DataFrame:
    """Download land cover and elevation for a region and summarise them per cell."""
    cells = region_cells(region, cell_km)
    idx, lat, lon = cell_points(cells, region.center[0], cell_km, k)
    x, y = albers_conus(lat, lon)
    land = np.full(lat.shape, np.nan)
    with httpx.Client(headers={"User-Agent": "gapquest-jobs/0.1 (open source)"}) as client:
        for tile in nlcd_tiles(client, x.min(), y.min(), x.max(), y.max()):
            got = tile.sample(x, y)
            land = np.where(np.isnan(land), got, land)
        log.info(
            "land cover: %d cells, %.0f%% of points on land data",
            cells.height,
            100 * np.mean(~np.isnan(land)),
        )
        elev = np.full(lat.shape, np.nan)
        for tile in dem_tiles(client, region.bbox):
            elev = np.where(np.isnan(elev), tile.sample(lon, lat), elev)
    return summarise(cells, idx, land, elev)


def habitat_path(region_slug: str, root: Path = HABITAT_DIR) -> Path:
    return root / f"{region_slug}.parquet"


def load_habitat(region_slug: str, root: Path = HABITAT_DIR) -> pl.DataFrame | None:
    path = habitat_path(region_slug, root)
    return pl.read_parquet(path) if path.exists() else None


def add_habitat_covariates(pairs: pl.DataFrame, habitat: pl.DataFrame) -> pl.DataFrame:
    """Join the habitat covariates to (species, cell) pairs. Cells without habitat data
    (open sea, outside the habitat table) get the regional mean, so no pair is lost."""
    means = habitat.select(HABITAT_FEATURES).mean().row(0, named=True)
    pairs = pairs.drop([f for f in HABITAT_FEATURES if f in pairs.columns])
    pairs = pairs.join(habitat.select("cx", "cy", *HABITAT_FEATURES), on=["cx", "cy"], how="left")
    return pairs.with_columns(pl.col(f).fill_null(means[f]) for f in HABITAT_FEATURES)


# --- A plain habitat reason for a quest --------------------------------------

LAND_NAMES = {
    "water": "open water",
    "developed": "built-up land",
    "barren": "bare ground",
    "forest": "forest",
    "shrub_grass": "shrub and grassland",
    "agriculture": "farmland",
    "wetland": "wetland",
}
NOTE_MIN_SHARE = 0.5  # "mostly": the group covers at least half of the cell
NOTE_MIN_CELLS = 20  # recorded cells a species needs before we say what it likes
NOTE_LIFT = 1.25  # the species is found there more often than records in general
# Never called "good habitat": records pile up in towns because people live there, so
# a species "mostly recorded on built-up land" says more about recorders than habitat.
NOTE_SKIP = ("developed",)


def dominant_land(habitat: pl.DataFrame, min_share: float = NOTE_MIN_SHARE) -> pl.DataFrame:
    """`cx`, `cy`, `land`: the land group covering at least `min_share` of each cell
    (null when no group does)."""
    groups = list(LAND_GROUPS)
    shares = pl.concat_list([pl.col(f"land_{g}").fill_null(0.0) for g in groups])
    return habitat.select(
        "cx",
        "cy",
        pl.when(shares.list.max() >= min_share)
        .then(shares.list.arg_max().replace_strict(dict(enumerate(groups)), return_dtype=pl.Utf8))
        .otherwise(None)
        .alias("land"),
    )


def habitat_notes(
    pairs: pl.DataFrame,
    records: pl.DataFrame,
    habitat: pl.DataFrame,
    lat0: float,
    cell_km: float = 1.0,
    min_cells: int = NOTE_MIN_CELLS,
    lift: float = NOTE_LIFT,
) -> pl.DataFrame:
    """Add `habitat_note` to (species, cell) pairs: a short, checkable reason such as
    "Good habitat: mostly forest, like most places it has been recorded".

    It is set only when all of these hold, and is null otherwise:

    * one land group covers at least half of the quest's cell;
    * the species has records in at least `min_cells` cells with habitat data, and at
      least half of those cells are mostly that same land group;
    * that share is at least `lift` times the share among all recorded cells, so the
      note says something about this species, not about where people record anything;
    * the group is not built-up land (`NOTE_SKIP`).
    """
    land = dominant_land(habitat)
    rec = add_cells(records.select("species_key", "lat", "lon"), lat0, cell_km)
    cells = rec.select("species_key", "cx", "cy").unique().join(land, on=["cx", "cy"])
    background = (
        cells.select("cx", "cy", "land")
        .unique()
        .group_by("land")
        .len()
        .with_columns((pl.col("len") / pl.col("len").sum()).alias("background"))
        .drop("len")
        .drop_nulls("land")
    )
    liked = (
        cells.with_columns(pl.len().over("species_key").alias("n"))
        .filter(pl.col("n") >= min_cells)
        .drop_nulls("land")
        .group_by("species_key", "land")
        .agg((pl.len() / pl.col("n").first()).alias("share"))
        .join(background, on="land")
        .filter(
            (pl.col("share") >= NOTE_MIN_SHARE)
            & (pl.col("share") >= lift * pl.col("background"))
            & ~pl.col("land").is_in(NOTE_SKIP)
        )
        .select("species_key", "land")
    )
    names = pl.col("land").replace_strict(LAND_NAMES, return_dtype=pl.Utf8)
    notes = (
        pairs.select("species_key", "cx", "cy")
        .unique()
        .join(land, on=["cx", "cy"])
        .join(
            liked.with_columns(pl.col("species_key").cast(pairs.schema["species_key"])),
            on=["species_key", "land"],
        )
        .select(
            "species_key",
            "cx",
            "cy",
            pl.format(
                "Good habitat: mostly {}, like most places it has been recorded", names
            ).alias("habitat_note"),
        )
    )
    return pairs.drop("habitat_note", strict=False).join(
        notes, on=["species_key", "cx", "cy"], how="left"
    )
