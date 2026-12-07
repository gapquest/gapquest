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
    JSON[(quests.json<br/>first slice)]
    PG[(Supabase Postgres<br/>+ PostGIS, next)]
  end
  QUESTS --> JSON
  QUESTS -.-> PG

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
| `ml/` | Ranks quests for one person; later a learned ranker | Python (LightGBM + MLflow later) |
| `services/api/` | Serves ranked quests near a location | FastAPI, Pydantic |
| `apps/mobile/` | Map and list of quests for iOS, Android and web | Expo, React Native, TypeScript, MapLibre |
| `supabase/` | Database schema (PostGIS) for the next milestone | Supabase Postgres |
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
* **No secrets in the client.** The app only knows the API URL. Supabase service keys
  stay in the job and API environments.

## Roadmap

1. Load job output into Supabase; `PostgresQuestStore` with PostGIS radius queries.
2. Sign-in (Supabase Auth), favourite taxa, quest completion via iNaturalist upload.
3. Hold-out evaluation of the gap model (see [gap-scoring.md](gap-scoring.md)).
4. LightGBM ranker trained on quest outcomes, tracked in MLflow.
5. AI features: image embeddings for "similar species", pgvector quest matching,
   and a small species-ID helper.
6. More regions; eBird API for richer bird effort data.
