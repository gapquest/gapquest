# GapQuest

**Go find what science is missing.** GapQuest is an open source app for iOS, Android
and the web that sends nature lovers to photograph the species that are probably
near them but have never been recorded there. Every sighting goes to iNaturalist and
on to [GBIF](https://www.gbif.org), where researchers use it.

[![CI](https://github.com/gapquest/gapquest/actions/workflows/ci.yml/badge.svg)](https://github.com/gapquest/gapquest/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Created and maintained by **Shashi** ([@shashishekhar37](https://github.com/shashishekhar37)).

## Why

Biodiversity records pile up where people already go: popular parks, trails near
cities, charismatic birds. Gaps elsewhere make species maps and conservation decisions
less reliable. Citizen-science apps tell you *what* you saw. GapQuest tells you *where
your next observation would add the most scientific value*, and ranks those options
for you.

## How it works

1. **Nightly job** takes every record of the last 10 years for a region from a
   monthly GBIF download (which includes iNaturalist and eBird, cited by its DOI),
   adds the newest weeks from GBIF's search API, and snaps them to a ~1 km grid
   (without a monthly download: the search API alone, up to 10,000 records a year).
2. **Gap model** estimates, for each species and cell, the probability that the
   species is there but still unrecorded, using neighbouring cells and survey effort.
   See [docs/gap-scoring.md](docs/gap-scoring.md).
3. **Ranker** orders quests for one person by scientific value, distance, the taxa
   they like and rarity, and says why each quest is ranked where it is.
4. **App** shows quests on a map and in a list.

```mermaid
flowchart LR
  GBIF[(GBIF + iNaturalist + eBird)] --> J[jobs: gap model] --> Q[(quests)]
  Q --> A[API: ranker] --> M[App: iOS · Android · Web]
  M -. new sightings .-> GBIF
```

![GapQuest architecture](docs/diagrams/architecture.png)

Full diagram and design notes: [docs/architecture.md](docs/architecture.md).
ML/AI, MLOps, the recommendation method and what is new: [docs/system-design.md](docs/system-design.md).
What is new about the recommender, with a worked example: [docs/novelty.md](docs/novelty.md).

Regions: **New Jersey**, **Massachusetts** and **Maryland**, USA. The API answers
from the region the person is in (or the nearest one).

## Repository layout

```
apps/mobile/      Expo + React Native + TypeScript app (iOS, Android, web), MapLibre maps
services/api/     FastAPI service: quests, regions, search reports, events
jobs/             Nightly data job: fetch, grid, gap scores, quests (Python, Polars)
ml/               Quest ranking: weighted score, VOI formula, learned ranker (LightGBM)
supabase/         Postgres + PostGIS schema (migrations), local config, email template
data/sample/      Committed quest snapshots (one folder per region) so everything runs offline
docs/             Architecture, gap model, data sources
Dockerfile        One container: the API plus the web app it serves (Fly.io, see docs/hosting.md)
```

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Node 22.

```bash
# 1. API, using the committed snapshots (all regions in data/sample/)
uv sync
uv run uvicorn gapquest_api.main:app --reload
# → http://localhost:8000/docs

# 2. App (in another terminal)
cd apps/mobile
npm install
npm run web          # browser
# iOS/Android maps use native MapLibre, so they need a development build:
# npx expo run:ios   or   npx expo run:android
```

Refresh the data yourself (takes about 15 minutes for one state):

```bash
uv run gapquest-jobs refresh --region us-nj   # or us-ma, us-md
GAPQUEST_QUESTS_PATH=data/processed uv run uvicorn gapquest_api.main:app
```

`GAPQUEST_QUESTS_PATH` takes one `quests.json` (one region) or a folder holding
`<region>/quests.json` (every region in it).

Optional: serve quests from Supabase (Postgres + PostGIS), keep reports and events
there, and turn on sign-in and favourite groups in the app. Everything above works
without it. Setup, local and cloud: [docs/supabase.md](docs/supabase.md).

```bash
supabase start
export DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:54322/postgres
uv run gapquest-jobs load --region us-nj --snapshot data/sample/us-nj
uv run uvicorn gapquest_api.main:app --reload
```

Every refresh checks the records it downloads and the quests it builds (Pandera) and
stops before publishing if anything is wrong.

Track experiments with MLflow (optional):

```bash
uv sync --all-packages --extra tracking
uv run gapquest-jobs evaluate --track      # also: calibration, compare-rankers, refresh
uv run mlflow ui --port 5001 --backend-store-uri sqlite:///mlflow.db   # → http://localhost:5001
```

In production every nightly refresh is tracked in Supabase: [docs/mlops.md](docs/mlops.md).
What runs when, and how to recover when it fails: [docs/maintenance.md](docs/maintenance.md).

All records for every region, with no cap per year, from GBIF's monthly snapshot
(DuckDB, about 13 minutes; [details](docs/data-sources.md#gbif-snapshot-duckdb)):

```bash
uv sync --all-packages --extra snapshot
uv run gapquest-jobs snapshot --regions us-nj,us-ma,us-md
```

In production the records come from a monthly GBIF download, with a DOI for each
(needs a free GBIF account; [details](docs/data-sources.md#gbif-monthly-download-production)):

```bash
GBIF_USER=... GBIF_PWD=... uv run gapquest-jobs gbif-download --regions us-nj
uv run gapquest-jobs refresh --region us-nj --monthly data/gbif-download
```

Every refresh runs a promotion gate first: the learned model is used only if it
beats the baselines on the hold-out test.

## API

`GET /v1/quests?lat=40.36&lon=-74.67&radius_km=25&limit=50&groups=Birds&ranker=voi`

Returns ranked quests with `distance_km`, `score`, `points`, `gap` (probability the
species is present and unrecorded), `p_find` (learned chance that a visit records
it), `info_gain` (expected bits one visit adds) and `why` (`value`, `near`, `taste`
or `rare`). `ranker` is `voi` (information gain, the default) or `weighted` (the
original score). The region is chosen from `lat`/`lon`: the one whose box holds the
point, else the nearest.

`GET /v1/regions` lists the regions served.

With `client_id` (a random id the app makes each time it starts), the API logs the
list it serves as impressions and returns a `list_id`. `POST /v1/events` records
what the person did next (`open`, `start`) with that `list_id`. These events are
what a learned ranker will train on ([docs/supabase.md](docs/supabase.md#quest-events)).

`POST /v1/reports` records "found it" or "searched, not found" for a quest
(`quest_id`, `outcome`, `minutes`, optional `lat`/`lon` for the on-site check, and a
random `client_id`). On-site reports change the quests at once: a find removes the
quest, and each miss lowers its probability. See
[docs/search-reports.md](docs/search-reports.md).
Interactive docs at `/docs` when the API is running.

## Roadmap

- [x] Gap model, quests and ranked API (New Jersey, Massachusetts and Maryland)
- [x] Map + list app on iOS, Android and web
- [x] Supabase storage and PostGIS queries, data checks (Pandera), versioned loads ([setup](docs/supabase.md))
- [x] "Found it" / "Searched, not found" reports: quests update at once, absences export as Darwin Core ([how it works](docs/search-reports.md))
- [x] Sign-in with an emailed code, favourite species groups saved to the account
- [x] Event logging (impressions, opens, directions, search outcomes) for a learned ranker
- [x] Quest completion through iNaturalist: a find's photo goes to the person's own account, then is followed to research grade ([how it works](docs/inaturalist.md))
- [x] Hold-out evaluation of the gap model ([results](docs/gap-scoring.md#hold-out-evaluation-new-jersey-2026))
- [x] Learned gap model: gradient-boosted trees beat all hand-built scores on the 2026 hold-out (AUC 0.78)
- [x] Value-of-information scoring module (`ml/src/gapquest_ml/voi.py`)
- [x] Calibrated `p_find`: probabilities checked against what was found ([results](docs/gap-scoring.md#calibration-of-p_find-new-jersey-2026))
- [x] Information-gain ranking live in the app, compared with the weighted ranker ([results](docs/gap-scoring.md#information-gain-ranking-vs-weighted-ranking-new-jersey-2026))
- [x] MLflow tracking, model registry and a promotion gate for the learned model
- [x] Detectability per species, relative to its class ([results](docs/gap-scoring.md#detectability-per-species-new-jersey-2026))
- [x] Backtest over six hidden years, 2021–2026 ([results](docs/gap-scoring.md#backtest-across-years-new-jersey-20212026))
- [x] Second region, Massachusetts: the same tests, compared claim by claim with New Jersey ([results](docs/gap-scoring.md#second-region-massachusetts-20212026))
- [x] Learned ranker (LightGBM LambdaRank, promotion gate, MLflow): trained on past records it does not beat the VOI formula (1 of 12 region-years), so the gate keeps VOI ([results](docs/gap-scoring.md#learned-ranker-vs-the-voi-formula-20212026))
- [ ] Hosted: API and web app in one container on Fly.io, Supabase cloud, deploy on merge ([setup](docs/hosting.md))
- [ ] iOS and Android releases: build setup and store answers ready, internal testing first ([steps](docs/app-release.md))
- [ ] Learned ranker trained on app events from a pilot
- [ ] AI helpers: similar-species image embeddings, pgvector matching, species-ID helper

## Data and credit

Records come from [GBIF.org](https://www.gbif.org) and its publishers, including
iNaturalist and eBird. See [docs/data-sources.md](docs/data-sources.md) for licences
and citation rules. Map tiles by [OpenFreeMap](https://openfreemap.org), © OpenStreetMap contributors.

## Contributing

Issues and pull requests are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md).
How the scheduled jobs and the hosted app are run and fixed:
[docs/maintenance.md](docs/maintenance.md). How the iOS and Android apps are
built and released: [docs/app-release.md](docs/app-release.md).

## License

[Apache License 2.0](LICENSE). Copyright 2026 Shashi and GapQuest contributors.
