# Data sources and attribution

| Source | What we use | Access | Licence |
|---|---|---|---|
| [GBIF](https://www.gbif.org) occurrence API | Species occurrence records | Public API, no key | Per record: CC0, CC BY or CC BY-NC, set by the publisher |
| [iNaturalist](https://www.inaturalist.org) | Research-grade observations | Via GBIF dataset `50c9509d-22c7-4a22-a47d-8c48425ef4a7` | Per observation, set by the observer |
| [eBird](https://ebird.org) | Bird checklists | Via GBIF (EOD dataset); direct eBird API later | eBird terms of use |
| [OpenFreeMap](https://openfreemap.org) | Base map tiles | Public, no key | OpenStreetMap ODbL |
| [NLCD 2021](https://www.mrlc.gov/data/nlcd-2021-land-cover-conus) (USGS / MRLC) | Land cover, summarised per 1 km cell in `data/habitat/` | MRLC web coverage service, no key | Public domain (US government) |
| [3DEP](https://www.usgs.gov/3d-elevation-program) (USGS) | Elevation, mean and spread per 1 km cell in `data/habitat/` | National Map image service, no key | Public domain (US government) |

## Rules we follow

* Quests are aggregated, derived data (a species name and a 1 km cell). We do not
  redistribute raw records in the app.
* The nightly refresh downloads only the two newest years from GBIF and keeps the
  older years from the night before (stored in the GitHub Actions cache). Every
  Sunday, or when run by hand with `full`, it downloads every year again, so
  corrections GBIF makes to older records arrive within a week. Kept records keep
  their dataset key, so their credit is unchanged.
* Published analyses must cite GBIF with a download DOI. The production pipeline will
  switch from the paged search API to the GBIF download API, which issues one.
* Sightings that GapQuest users make are uploaded to iNaturalist under the user's own
  account and licence choice, so they flow back to GBIF and the science community
  ([inaturalist.md](inaturalist.md)). GapQuest's own Darwin Core export leaves these
  finds out, so they are not shared twice.

## Habitat covariates

`gapquest-jobs habitat --region <slug>` (needs `uv sync --extra habitat`) builds
`data/habitat/<region>.parquet` once: for every 1 km cell, the share of water,
developed land, barren land, forest, shrub and grass, agriculture and wetland (NLCD
2021, read at 120 m), a habitat diversity index, and the mean and spread of
elevation (3DEP, about 250 m). The files are in the repository, so the nightly job
does not call these services. Rebuild them when a new NLCD release comes out. Cite
as: U.S. Geological Survey, *NLCD 2021 Land Cover (CONUS)*, and
U.S. Geological Survey, *3D Elevation Program*.
