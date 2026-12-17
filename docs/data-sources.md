# Data sources and attribution

| Source | What we use | Access | Licence |
|---|---|---|---|
| [GBIF](https://www.gbif.org) occurrence API | Species occurrence records | Public API, no key | Per record: CC0, CC BY or CC BY-NC, set by the publisher |
| [iNaturalist](https://www.inaturalist.org) | Research-grade observations | Via GBIF dataset `50c9509d-22c7-4a22-a47d-8c48425ef4a7` | Per observation, set by the observer |
| [eBird](https://ebird.org) | Bird checklists | Via GBIF (EOD dataset); direct eBird API later | eBird terms of use |
| [OpenFreeMap](https://openfreemap.org) | Base map tiles | Public, no key | OpenStreetMap ODbL |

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
