# Data sources and attribution

| Source | What we use | Access | Licence |
|---|---|---|---|
| [GBIF](https://www.gbif.org) occurrence API | Species occurrence records | Public API, no key | Per record: CC0, CC BY or CC BY-NC, set by the publisher |
| [iNaturalist](https://www.inaturalist.org) | Research-grade observations | Via GBIF dataset `50c9509d-22c7-4a22-a47d-8c48425ef4a7` | Per observation, set by the observer |
| [eBird](https://ebird.org) | Bird checklists | Via GBIF (EOD dataset); direct eBird API later | eBird terms of use |
| [OpenFreeMap](https://openfreemap.org) | Base map tiles | Public, no key | OpenStreetMap ODbL |
| [NLCD 2021](https://www.mrlc.gov/data/nlcd-2021-land-cover-conus) (USGS / MRLC) | Land cover, summarised per 1 km cell in `data/habitat/` | MRLC web coverage service, no key | Public domain (US government) |
| [GBIF snapshot on AWS](https://registry.opendata.aws/gbif/) | Every occurrence, monthly, as Parquet; one DOI per snapshot | Public bucket `gbif-open-data-us-east-1`, no account or key | As GBIF records above |
| [US Census state outlines](https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html) (1:500,000, 2023) | State boundaries for the snapshot | Public download, no key | Public domain (US government) |
| [3DEP](https://www.usgs.gov/3d-elevation-program) (USGS) | Elevation, mean and spread per 1 km cell in `data/habitat/` | National Map image service, no key | Public domain (US government) |

## Rules we follow

* Quests are aggregated, derived data (a species name and a 1 km cell). We do not
  redistribute raw records in the app.
* The nightly refresh downloads only the two newest years from GBIF and keeps the
  older years from the night before (stored in the GitHub Actions cache). Every
  Sunday, or when run by hand with `full`, it downloads every year again, so
  corrections GBIF makes to older records arrive within a week. Kept records keep
  their dataset key, so their credit is unchanged.
* Published analyses must cite GBIF with a download DOI. Each monthly GBIF snapshot
  has one (see below); analyses should use snapshot records and cite that DOI.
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

## GBIF snapshot (DuckDB)

`gapquest-jobs snapshot` (needs `uv sync --extra snapshot`) reads GBIF's monthly
snapshot of all occurrences, published as Parquet on the AWS Open Data Sponsorship
Program, with DuckDB, a library that runs inside the job (no server, no AWS
account). One pass over about 255 GB takes about 13 minutes on a laptop and writes
`data/processed/<region>/records.parquet` for every region, with **no cap per year**,
plus `snapshot.json` with the snapshot date, citation and DOI.

* **Same filters as the search API:** human observations, present (GBIF now calls
  this `DETECTED`), coordinates accurate to 1 km or better, no geospatial issue,
  a species. State boundaries come from the Census outlines, since the snapshot has
  no GADM ids. Record counts match the API's to within 0.1-2.3% per year; New
  Jersey is about 2% lower, as the Census coastline leaves out points just offshore.
* **Species keys.** The snapshot classifies records with GBIF's newer taxonomy
  (Catalogue of Life based, keys like `59R5F`); the app, its quests and search
  reports use GBIF Backbone keys (numbers). Records are mapped to Backbone keys by
  species name: names already known from API records first, then GBIF's name match
  service (exact matches; synonyms go to the accepted species). Where the newer
  taxonomy moved a species to another genus (green frog: *Aquarana* here,
  *Lithobates* in the Backbone), the species key the API gives one of that name's
  records is used; if that record only reaches genus (Cooper's hawk: *Astur
  cooperii*), the same epithet is looked up in the record's family and kept only
  if it points to one species. Newly split species follow the API, so *Atalopedes
  huron* records count as *A. campestris*, as they do in API data. Results,
  including names with no match, are cached in
  `data/cache/backbone-names.parquet`. Records whose name has no Backbone species
  are dropped and counted in `snapshot.json`: 0.16-0.23% of records (76-91 names)
  per region in the December 2026 snapshot.
* **Cite as:** the citation line in `snapshot.json`, for example "GBIF.org
  (1 December 2026) GBIF Occurrence Download https://doi.org/10.15468/dl.kbnnz3",
  and "accessed via the AWS Open Data Sponsorship Program".
