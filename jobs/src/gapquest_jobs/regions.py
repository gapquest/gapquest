"""Supported regions. Start small: one region, then add more by appending here."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Region:
    slug: str
    name: str
    # GADM level-1 id used by GBIF's `gadmGid` filter (exact state boundary).
    gadm_gid: str
    # (min_lon, min_lat, max_lon, max_lat); used for map framing and sanity checks.
    bbox: tuple[float, float, float, float]
    # US Census state code (STATEFP), for the state outline used with the GBIF
    # snapshot (gbif_snapshot.py), which has no GADM ids. Empty outside the US.
    census_state: str = ""

    @property
    def center(self) -> tuple[float, float]:
        """(lat, lon) of the bbox centre."""
        min_lon, min_lat, max_lon, max_lat = self.bbox
        return ((min_lat + max_lat) / 2, (min_lon + max_lon) / 2)


REGIONS: dict[str, Region] = {
    "us-nj": Region(
        slug="us-nj",
        name="New Jersey, USA",
        gadm_gid="USA.31_1",
        bbox=(-75.56, 38.93, -73.89, 41.36),
        census_state="34",
    ),
    # Second region: similar size and recorder density to New Jersey, so the same
    # download cap gives comparable data; used to test whether results carry over.
    "us-ma": Region(
        slug="us-ma",
        name="Massachusetts, USA",
        gadm_gid="USA.22_1",
        bbox=(-73.51, 41.18, -69.86, 42.89),
        census_state="25",
    ),
    # Third region: close to partners we can meet in person. Its box overlaps
    # south-west New Jersey (and Delaware); the API settles overlaps by the nearest
    # box centre, so people there still get New Jersey quests.
    "us-md": Region(
        slug="us-md",
        name="Maryland, USA",
        gadm_gid="USA.21_1",
        bbox=(-79.49, 37.89, -75.05, 39.73),
        census_state="24",
    ),
}


def get_region(slug: str) -> Region:
    try:
        return REGIONS[slug]
    except KeyError as exc:  # pragma: no cover - trivial
        known = ", ".join(sorted(REGIONS))
        raise SystemExit(f"Unknown region '{slug}'. Known regions: {known}") from exc
