import polars as pl
import pytest
from gapquest_jobs.grid import KM_PER_DEG_LAT, km_per_deg_lon

LAT0 = 40.0


def cell_point(cx: int, cy: int) -> tuple[float, float]:
    """(lat, lon) at the centre of 1 km cell (cx, cy)."""
    return ((cy + 0.5) / KM_PER_DEG_LAT, (cx + 0.5) / km_per_deg_lon(LAT0))


@pytest.fixture
def make_records():
    def _make(rows: list[tuple[int, int, int, int]]) -> pl.DataFrame:
        """rows: (species_key, cx, cy, n_records) -> synthetic record frame."""
        out = []
        for sk, cx, cy, n in rows:
            lat, lon = cell_point(cx, cy)
            out += [
                {
                    "species_key": sk,
                    "scientific_name": f"Species {sk}",
                    "kingdom": "Animalia",
                    "class_name": "Aves",
                    "lat": lat,
                    "lon": lon,
                }
            ] * n
        return pl.DataFrame(out)

    return _make
