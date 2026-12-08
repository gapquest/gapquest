# Architecture

This page shows the first slice. For the full target design (ML/AI, MLOps,
recommendation method, novelty and stack) see [system-design.md](system-design.md).

```mermaid
flowchart LR
  subgraph Sources["Open biodiversity data"]
    GBIF[(GBIF API)]
    INAT[(iNaturalist)]
    EBIRD[(eBird)]
  end
  INAT -- research grade --> GBIF
  EBIRD -- EOD dataset --> GBIF

  subgraph Jobs["jobs/ (nightly, Python + Polars)"]
    FETCH[Fetch records<br/>per region]
    GRID[Snap to ~1 km grid]
    GAP[Gap model<br/>P(present, unrecorded)]
    QUESTS[Build quests]
    FETCH --> GRID --> GAP --> QUESTS
  end
  GBIF --> FETCH

  subgraph Store["Storage"]
    JSON[(quests.json<br/>offline mode)]
    PG[(Supabase Postgres<br/>+ PostGIS)]
  end
  QUESTS --> JSON
  JSON -- gapquest-jobs load --> PG

  subgraph API["services/api (FastAPI)"]
    EP["GET /v1/quests?lat&lon"]
    RANK["ml/ ranker<br/>weighted score → LightGBM"]
    EP --> RANK
  end
  JSON --> EP
  PG -.-> EP

  subgraph Client["apps/mobile (Expo, one codebase)"]
    IOS[iOS]
    AND[Android]
    WEB[Web]
  end
  EP --> Client
  Client -. sightings .-> INAT
```

Solid lines exist in this first slice; dotted lines are the next milestones.

## Components

| Path | What it does | Tech |
|---|---|---|
| `jobs/` | Pulls records, computes gap scores per species and cell, writes quests | Python, Polars, httpx |
| `ml/` | Ranks quests for one person: VOI formula, or the learned ranker when it has passed its gate | Python (the learned model runs without LightGBM) |
| `services/api/` | Serves ranked quests near a location | FastAPI, Pydantic |
| `apps/mobile/` | Map and list of quests for iOS, Android and web | Expo, React Native, TypeScript, MapLibre |
| `supabase/` | Database schema (PostGIS, row-level security), local stack config | Supabase Postgres, Auth |
| `.github/workflows/` | CI and the daily data refresh | GitHub Actions |

## Design choices

* **One region first (New Jersey), then a second (Massachusetts).** One region kept
  the pipeline small enough to validate by hand; the second, run with the same
  code, checks that the results are not specific to one state. Each region is one
  `quests.json`; the API picks the region from the person's location.
* **GBIF as the single source.** It already merges iNaturalist and eBird, with one
  taxonomy (the GBIF backbone) and one licence model.
* **Explainable ranking before learned ranking.** Every quest carries a `why` field.
  A learned ranker only replaces it once it beats this baseline on logged outcomes.
* **Works with or without a database.** With `DATABASE_URL` the API reads quests
  from PostGIS and writes reports and events to Postgres; without it, it serves the
  `quests.json` snapshots and uses a local SQLite file. Same API, same tests.
* **No secrets in the client.** The app knows the API URL and Supabase's
  publishable key, which is meant to be public: row-level security limits each
  person to their own favourites, and reports and events have no public access.
  `DATABASE_URL` stays in the job and API environments. See
  [supabase.md](supabase.md).

## Roadmap

1. Done: job output loaded into Supabase; `PostgresQuestStore` with PostGIS radius
   queries; sign-in (Supabase Auth) and favourite taxa; event logging.
2. Done: quest completion via iNaturalist upload (see [inaturalist.md](inaturalist.md)).
3. Done: hold-out evaluation of the gap model (see [gap-scoring.md](gap-scoring.md)).
4. Done: LightGBM ranker with a promotion gate, tracked in MLflow. On past records
   it does not beat the VOI formula, so VOI is served; next, train it on app events
   (see [gap-scoring.md](gap-scoring.md#learned-ranker-vs-the-voi-formula-20212026)).
5. AI features: image embeddings for "similar species", pgvector quest matching,
   and a small species-ID helper.
6. More regions; eBird API for richer bird effort data.
