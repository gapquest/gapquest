# GapQuest system design

This document covers what GapQuest is built with, where machine learning (ML) and AI are
used, where MLOps fits, how recommendations work, and what is new about the approach.

**In one sentence:** GapQuest recommends, to each person, the nature observation that
would teach science the most, counting both "found it" and "searched and didn't find
it", while making sure people don't crowd onto the same gap.

How it is run day to day (schedules, failure alerts, recovery, migrations, secrets,
onboarding a maintainer): [maintenance.md](maintenance.md).

---

## 1. Technology stack

| Layer | Technology | Why this choice |
|---|---|---|
| Mobile + web app | **Expo + React Native + TypeScript**, Expo Router | One codebase for the App Store, Play Store and web |
| Maps | **MapLibre** (native and web), OpenFreeMap tiles | Free and open source, no per-request fees |
| App builds and releases | **EAS Build + EAS Submit**, EAS Update | Builds and publishes to both stores from the command line ([release steps](app-release.md)) |
| API | **Python 3.12 + FastAPI + Pydantic** | Same language as the ML code, auto-generated API docs |
| Database | **Supabase Postgres + PostGIS** | Location queries ("quests within 25 km"), plus auth and storage in one service |
| Vectors | **pgvector** (inside the same Postgres) | Taste embeddings without a separate vector database |
| Auth | **Supabase Auth** + iNaturalist OAuth | Users' sightings go into their own iNaturalist accounts |
| Photo storage | **Supabase Storage** (S3-compatible) | Temporary photo copies and ML artifacts |
| Cache | **Redis** (Upstash) | Cached ranked quest lists per map tile |
| Data jobs | **Python + Polars + httpx**, run by **GitHub Actions** cron | Fast dataframes, free scheduler to start |
| Gap model | Bayesian occupancy-style model (NumPy/Polars), later + habitat covariates | Explainable and publishable |
| Ranker | Weighted baseline → **LightGBM** (LambdaRank and completion classifier) | Strong on small tabular data, fast to serve |
| Exploration | **Thompson sampling** contextual bandit | Learns what new users like without hurting science value |
| Species ID helper | **BioCLIP** (open model) on the server + iNaturalist suggestions after upload | Checks the photo matches the quest |
| Experiment tracking | **MLflow** (tracking + model registry) | Every model version, metric and dataset is recorded: the paper's evidence |
| Data checks | **Pandera** | Stops bad GBIF pulls before they reach users |
| Monitoring | **Evidently** (data/model drift), **Sentry** (errors), **PostHog** (product events) | Catches drift, crashes and engagement drops |
| Hosting | **Fly.io**: one container serves the API and the web app ([hosting.md](hosting.md)). Supabase cloud, which also holds MLflow's runs (a separate `mlflow` database on the same server) and model files (Storage) ([mlops.md](mlops.md)) | Free or low-cost tiers; one address, no CORS |
| CI/CD | **GitHub Actions** | Tests, lint, data refresh, training, model promotion gate |
| Python tooling | uv, pytest, ruff | One lockfile for the workspace |

---

## 2. Full architecture

Colour key: **green** = app, **blue** = data and API, **purple** = ML/AI, **orange** = MLOps, **grey** = external open data.

![GapQuest system architecture](diagrams/architecture.png)

Source: [diagrams/architecture.py](diagrams/architecture.py) draws [architecture.svg](diagrams/architecture.svg).

**How to read it:** read the layers from the bottom up. Each night, open data (layer 6)
flows through the pipeline (5) into Supabase (4). When a person opens the app (1), the
API (2) asks the recommendation engine (3) to rank quests for them, and their actions flow
back as events that train the next model. Sightings return to GBIF through iNaturalist,
which closes the loop.

---

## 3. Where ML/AI is needed (and where it isn't)

| # | Component | Question it answers | Method | Phase |
|---|---|---|---|---|
| ML 1 | **Gap model** | Is species *s* probably in cell *c* but unrecorded? | Bayesian occupancy-style model over neighbouring cells and survey effort ([gap-scoring.md](gap-scoring.md)); later adds habitat covariates (land cover, elevation, season) with a spatial gradient-boosted model | Built ✅, covariates in month 4 |
| ML 2 | **Detectability model** | If the species is there, would *this person* find and photograph it? | Logistic / LightGBM model on person × taxon group × season × past success | Month 4 |
| ML 3 | **Completion model** | Will this person actually go and do this quest? | LightGBM classifier on distance, time of day, weather, past behaviour, taste | Month 4 |
| ML 4 | **Ranker** | In what order should quests be shown? | Value-of-information score (section 4), then LightGBM LambdaRank tuned on it | Baseline built ✅; learned ranker built with a gate ✅, not promoted: on past records it does not beat the baseline ([results](gap-scoring.md#learned-ranker-vs-the-voi-formula-20212026)); retrain on app events |
| ML 5 | **Exploration** | What does a new person like? | Thompson sampling bandit over taxon groups and distances | Month 5 |
| ML 6 | **Species ID check** | Does the photo show the quest's species? | BioCLIP zero-shot on the server, then iNaturalist's own suggestions after upload | Month 3 |
| ML 7 | **Taste embeddings** | Which other species would this person enjoy? | Person and species vectors learned from completions, stored in pgvector | Month 5 |
| AI 8 | **Quest field tips** (optional) | "Look on milkweed leaves near the creek in July" | LLM writes short tips **only** from structured facts (season, habitat, host plant); never invents records | Later |

**No ML needed:** sign-in, maps, points and badges, citation tracking (exact dataset
lookups), and photo upload. Simple rules are cheaper and easier to trust there.

---

## 4. How recommendation works

### The idea

Most recommenders maximise clicks. GapQuest maximises **expected new scientific
knowledge per person**, then keeps it fun.

For person *u* and quest *q* (species *s* in cell *c*):

```
value(u, q) = P(u completes q)                          ← completion model (ML 3)
            × InfoGain( gap(s,c), P(u detects s) )      ← gap model (ML 1) + detectability (ML 2)
            × coordination discount for others on q
```

**Information gain** ([`ml/src/gapquest_ml/voi.py`](../ml/src/gapquest_ml/voi.py)) is
the expected drop in uncertainty about "is *s* in *c*?". It counts **both outcomes**:

* **Found it:** the gap is confirmed. A new species-in-cell record.
* **Searched, didn't find it:** the gap probability drops. This is a recorded
  *non-detection* (an absence record), which occupancy models need and citizen
  science almost never collects.

So a quest is worth most when the answer is genuinely uncertain *and* the person is
likely to spot the species if it is there. Quests where the answer is already known
are worth nothing, however close they are.

### Step by step

![How a recommendation is made](diagrams/recommendation-flow.png)

<details><summary>Mermaid source</summary>

```mermaid
flowchart TB
  classDef ml fill:#6b3fa0,stroke:#3b2159,color:#fff
  classDef data fill:#1f4e8c,stroke:#0f2a4d,color:#fff
  classDef product fill:#1f6f43,stroke:#0f3d24,color:#fff

  A[Person opens app<br/>location, favourite taxa]:::product --> B[1 · Candidates<br/>PostGIS: quests within radius]:::data
  B --> C[2 · Features<br/>gap, distance, taxon, season,<br/>person history, weather]:::data
  C --> D[[3 · Predict<br/>P complete · P detect]]:::ml
  D --> E[[4 · Score<br/>value = P complete × info gain]]:::ml
  E --> F[[5 · Coordinate<br/>discount quests others hold]]:::ml
  F --> G[[6 · Diversify + explore<br/>mix cells, taxa; bandit slot]]:::ml
  G --> H[7 · Explain<br/>why: value, near, taste, rare]:::product
  H --> I[Ranked quests on map]:::product
  I -- shown, opened, done,<br/>not found, skipped --> J[(Events)]:::data
  J -- weekly retrain --> D
  J -- nightly --> K[[Gap model update<br/>finds and non-finds]]:::ml
  K --> B
```

</details>

1. **Candidates.** PostGIS returns open quests within the person's radius (about 500).
2. **Features.** Gap probability, distance, taxon group, season fit, the person's past
   completions and finds, and weather.
3. **Predict.** The completion model and the detectability model give two probabilities.
   Until enough events exist, the current weighted baseline stands in for them.
4. **Score.** `value = P(complete) × info gain`. This is the scientific objective.
5. **Coordinate.** If other people already hold the same quest, their likely visits are
   applied first (`coordinated_info_gain`), so the crowd spreads out over many gaps.
   Built in the VOI ranker: someone holds a quest from when they ask for directions
   until they report a search there (at most 7 days), and is assumed to visit with
   probability 0.5. The card then says how many others are on the quest. It runs
   only for installs in the "on" arm of the `coordination-2027` experiment.
6. **Diversify and explore.** Greedy selection avoids five quests in one cell; one slot
   in ten is chosen by Thompson sampling to learn new tastes.
7. **Explain.** Every quest keeps a one-word `why` shown in the app. When the served
   model uses habitat, a quest may also carry a short `habitat_note` that says which
   habitat the cell and the species' records share.
8. **Learn.** Every outcome is logged. Finds and non-finds update the gap model
   overnight; completions retrain the personal models weekly.

---

## 5. What is new (the research contribution)

Full write-up with a worked example and evaluation plan: [novelty.md](novelty.md).

**Closest prior work, to cite honestly:**
* **Avicaching** (Xue et al., Cornell, AAMAS 2016) gave eBird birders points for
  visiting under-sampled *locations*. That was birds only, used one score per location
  for everyone, and was a time-limited study.
* **eBird Targets** and iNaturalist's "species you haven't seen" lists recommend for the
  person's own life list, not for science's gaps.
* **DECIDE** (UKCEH) suggests places to record butterflies and moths from model
  uncertainty, the same for everyone (Mondain-Monval et al., MEE 2024).
  **Callaghan et al.** (2019, 2023) valued single checklists and used priority maps.
* **Bragg et al.** (HCOMP 2014) route crowdsourcing tasks by information gain and worker
  skill, and prove the multi-worker objective is submodular; so N4's diminishing
  returns are known, not new.

**What GapQuest adds:**

| # | Contribution | Why it is new | How we will measure it |
|---|---|---|---|
| N1 | **Value-of-information recommender** for citizen science | Ranks by expected information gain about species-in-cell occupancy, not clicks or location effort | Information gained per recommendation vs. distance-only, effort-only and Avicaching-style baselines |
| N2 | **Personal detectability** in the objective | Uses imperfect detection from ecology (occupancy models) *per person*, so a beetle expert gets beetle gaps | Calibration of P(detect); lift in confirmed finds. Per-species step built: see gap-scoring.md |
| N3 | **Non-detection quests** | Turns "searched and didn't find" into structured absence data with effort, which opportunistic apps lack | Number of absence records; gain in occupancy-model accuracy (AUC) with them |
| N4 | **Multi-user coordination** | Discounts quests others hold by their exact extra information, so the crowd covers more gaps instead of herding (the objective's properties are known; the use for volunteer quests is not) | Distinct cells and species covered per 100 quests, A/B against no coordination |
| N5 | **Closed impact loop** | Tracks each sighting through GBIF downloads to the papers that cite them | Records → downloads → citing papers per user, shown in the app |
| N6 | **All taxa, every region, open source** | Species-level quests for plants, insects, fungi and birds; any region GBIF covers | Regions live; external contributors |

**Paper plan:** "Recommending Observations by Value of Information: Personalised,
Detection-Aware Quests for Citizen Science." Offline results (spatial-temporal hold-out
and a six-year backtest on New Jersey, repeated on Massachusetts) first, then a field pilot with one park or university. Venues: *Methods
in Ecology and Evolution*, *Ecological Informatics*, or a KDD / RecSys applied track.

---

## 6. MLOps

![MLOps lifecycle](diagrams/mlops.png)

<details><summary>Mermaid source</summary>

```mermaid
flowchart TB
  classDef ops fill:#c8691c,stroke:#6e3a10,color:#fff
  classDef ml fill:#6b3fa0,stroke:#3b2159,color:#fff
  classDef data fill:#1f4e8c,stroke:#0f2a4d,color:#fff

  A[Ingest GBIF + events]:::data --> B{{Validate<br/>Pandera}}:::ops
  B -- fail --> X[Stop + alert,<br/>keep yesterday's quests]:::ops
  B -- pass --> C[(Versioned snapshot<br/>dated Parquet)]:::ops
  C --> D[Build features]:::data
  D --> E[[Train]]:::ml
  E --> F[(MLflow run<br/>params, metrics, data version)]:::ops
  F --> G{{Gate: beats champion<br/>offline?}}:::ops
  G -- no --> H[Keep champion]:::ops
  G -- yes --> I[Registry: challenger]:::ops
  I --> J{{Online test<br/>10% interleaving}}:::ops
  J -- wins --> K[Promote to champion]:::ops
  J -- loses --> H
  K --> L[API loads champion<br/>baseline as fallback]:::ml
  L --> M{{Monitor<br/>drift, latency, completion rate}}:::ops
  M -- drift or decay --> E
```

</details>

| Stage | What happens | Tool |
|---|---|---|
**Built so far** (MLflow records every nightly run in production: [mlops.md](mlops.md)):

* `gapquest-jobs evaluate | calibration | compare-rankers | refresh --track` logs
  each run to MLflow: settings, metrics, the full JSON report, the git commit and a
  SHA-256 fingerprint of the input records
  ([`tracking.py`](../jobs/src/gapquest_jobs/tracking.py)).
* Promotion gate in every training of `p_find`
  ([`promotion.py`](../jobs/src/gapquest_jobs/promotion.py)). The job first re-runs
  the hold-out test with the same recipe. The learned `p_find` model is used only
  if its AUC beats the hand-built gap model, which is the fallback, with a 95%
  interval above zero. Species commonness is reported with each run but is not
  required (the backtest showed that requiring it would have served the weaker gap
  model in 2021–2023). Otherwise quests fall back to the gap score and the API to
  the weighted ranker. This runs with or without `--track`.
  With a habitat table for the region, the same test also trains a challenger with
  habitat inputs. It is served only if it beats both the gap model and the model
  without habitat; MLflow logs both comparisons and which model was served.
* `gapquest-jobs backtest` repeats all offline tests for every hidden year from
  2021 to 2026 and counts in how many years each claim held. It runs per region;
  New Jersey and Massachusetts are compared claim by claim in
  [gap-scoring.md](gap-scoring.md#second-region-massachusetts-20212026).
* `gapquest-jobs spatial-cv` tests the learned model on 5–25 km blocks of the map it
  never trained on, with intervals that resample whole blocks
  ([results](gap-scoring.md#spatial-block-cross-validation-20242026)).
* Habitat covariates per 1 km cell (NLCD land cover, 3DEP elevation) in
  `data/habitat/`, built by `gapquest-jobs habitat`, and a per-species habitat model
  (`sdm.py`). The nightly `p_find` model takes both as inputs when the region has a
  habitat file and the habitat version passes its gate; a region without one gets
  the model without habitat
  ([results](gap-scoring.md#habitat-in-the-served-p_find-model-20242026)). Quests
  from the habitat model can carry a plain `habitat_note` ("Good habitat: mostly
  forest, like most places it has been recorded"), shown in the app under the main
  reason and set only when it is true for the cell and the species.
* `gapquest-jobs snapshot` reads GBIF's monthly snapshot on AWS with DuckDB: every
  region in one pass, no cap per year, with the snapshot's DOI. Species are mapped to
  GBIF Backbone keys by name. Used for the offline evaluation on all records
  (8–15 times more than the API's 10,000 a year), where the learned model beats
  species commonness in every region-year
  ([results](gap-scoring.md#more-data-the-uncapped-gbif-snapshot-20242026)). Not
  used by the nightly refresh: it reads the whole world to find three states.
* Uncapped data in production: a monthly workflow
  ([`gbif-download.yml`](../.github/workflows/gbif-download.yml)) asks GBIF's
  occurrence download API for every record of each region (same filters, GBIF
  Backbone keys, one DOI per download) and hands them to the nightly refresh
  through the Actions cache. The nightly refresh (`refresh --monthly`) adds the
  newest weeks from the search API and cites the download in `source`. Without a
  download younger than two months it falls back to the search API alone (10,000
  records a year). The two workflows share a concurrency group, so they never run
  at once ([data-sources.md](data-sources.md#gbif-monthly-download-production)).
* Three regions are live: New Jersey, Massachusetts and Maryland. The nightly
  workflow refreshes each one (a matrix job), and the API loads every
  `<region>/quests.json` in its data folder and answers from the region whose box
  holds the person, or the nearest one (`GET /v1/regions` lists them). Boxes can
  overlap (Maryland's covers south-west New Jersey); then the box whose centre is
  nearest wins. Search reports are kept per region.
* A model that passes is registered as `gapquest-p-find-<region>` with the alias
  `champion`. It is one scikit-learn estimator (boosted trees plus a Platt
  calibration map),
  saved with skops and an explicit list of trusted types, not pickle.
* **Train weekly, score nightly** ([mlops.md](mlops.md#weekly-training-nightly-scoring)).
  A weekly workflow (`gapquest-jobs train`) trains `p_find` and the learned ranker,
  runs their gates and registers the champion with its gate results and input list.
  The nightly refresh loads the champion and only scores, so it fits GitHub's
  16 GB runners with all records and habitat. It trains in-process, as before, only
  when there is no champion, it is more than 14 days old, or its inputs do not
  match, and it logs which path it took (`p_find_source`). Training uses all pairs;
  weighted sampling of the "not found" pairs is built in but off, as the saving was
  small ([results](gap-scoring.md#sampling-the-training-pairs-20242026)).
* Operations: a runbook ([maintenance.md](maintenance.md)) lists what runs when and
  a fix for each common failure. Failed scheduled runs and deploys open a GitHub
  issue that closes itself when a later run passes (`scheduled-failure.yml`), and
  Dependabot proposes grouped weekly updates for uv, npm and Actions.
* Each `quests.json` names the model behind it: training year, pair counts,
  calibration, gate result, and the MLflow run and registry version when tracked.
* Data checks (Pandera) on the downloaded records and the built quests stop the
  nightly job before it publishes bad data
  ([`validate.py`](../jobs/src/gapquest_jobs/validate.py)).
* `gapquest-jobs load` puts a snapshot into Supabase Postgres + PostGIS in one
  transaction and records it as a run; the API then serves quests with a spatial
  index, and logs impressions and actions to `quest_events`
  ([supabase.md](supabase.md)). CI tests the migrations, row-level security and the
  whole API against a fresh local Supabase database.
* Online experiments for the pilot ([plan](experiment-plan.md))
  ([`experiments.py`](../services/api/src/gapquest_api/experiments.py)). Each
  experiment is fixed in code before any result is seen, and switched on with the
  `GAPQUEST_EXPERIMENTS` setting. `coordination-2027` (claim N4, exploratory) gives
  each install coordination on or off. `ranker-2027` mixes the VOI and weighted rankers in
  every list by team-draft interleaving
  ([`interleaving.py`](../ml/src/gapquest_ml/interleaving.py)): each quest keeps the
  ranker that picked it, and what people do with it is credited to that ranker. A
  split experiment gives each install one arm from a hash of its id. Every event
  carries the install's arms, and every impression keeps what the VOI model believed
  at the time (`p_present`, `p_detect`, `info_gain`) and its run, so the bits each
  outcome taught can be computed after the quest is replaced.

The table below is the full plan.

| Data validation | Schema, coordinate ranges, record counts within ±50% of last run, no duplicate IDs | Pandera, in `jobs/` |
| Data versioning | Each load adds a `runs` row (time, source, model, gate result, SHA-256 of the snapshot) and every quest points to its run (built); every model logs which records it used (built) | Postgres `runs`, MLflow tags |
| Event logging | `impression`, `open`, `start`, `found`, `not_found`, `skip`, `uploaded` with quest, list, time, rank position, experiment arms and the VOI model's belief, keyed by a random install id that stays the same across launches (built) | Postgres `quest_events` table |
| Feature pipeline | Nightly SQL/Polars job builds person and quest features; same code for training and serving | `ml/features.py` (planned) |
| Training | Weekly GitHub Actions job; fixed seeds (built for `p_find` and the learned ranker: `p-find-train.yml`; the nightly job loads the champion) | scikit-learn boosted trees now, LightGBM later |
| Tracking | Every run: parameters, metrics, data version, git commit (built: every nightly run, per region) | MLflow, no server: a separate `mlflow` database on the Supabase server, model files in Supabase Storage, kept 30 days plus champions and one a month ([mlops.md](mlops.md)) |
| Offline evaluation | Gap model: hide the latest year, measure AUC and precision@k of new records. Ranker: NDCG@10 and information gain per recommendation, on time-split events | `ml/eval.py` (planned) |
| Promotion gate | A model is promoted only if it beats the baselines on offline metrics (built), then wins an online interleaving test (interleaving built; first test in the pilot) | `promotion.py` + MLflow alias `champion`; `challenger` later |
| Serving | API loads the `champion` model at startup; if loading fails it falls back to the weighted baseline | FastAPI |
| Monitoring | Feature and prediction drift, completion rate, API latency, app crashes | Evidently, PostHog, Sentry |
| Reproducibility | uv lockfile, pinned data snapshot, MLflow run ID in each API response header | uv, MLflow |

---

## 7. Impact tracking (evidence of use)

![Impact tracking loop](diagrams/impact-loop.png)

<details><summary>Mermaid source</summary>

```mermaid
sequenceDiagram
  participant U as Person
  participant App as GapQuest app
  participant iN as iNaturalist
  participant G as GBIF
  participant R as Researcher
  participant J as Nightly job

  U->>App: Completes quest, takes photo
  App->>iN: Uploads observation (person's own account)
  iN->>G: Research-grade record joins GBIF dataset
  R->>G: Downloads data (gets a DOI)
  R->>R: Publishes paper citing the download DOI
  J->>G: Literature API: which papers cite downloads with our records?
  J->>App: Updates impact profile and project dashboard
```

</details>

The public **impact dashboard** (records added, gaps closed, absence records, downloads,
citing papers) is the measurable proof that the project is used by science.

---

## 8. Build plan with ML and MLOps

| When | Product | ML / AI | MLOps |
|---|---|---|---|
| Done | Map + list app, quests API, second region (Massachusetts), "searched, not found" reports | Gap model, learned and calibrated `p_find` model, per-species detectability (relative to class), information-gain ranking (default) with weighted fallback, learned LambdaRank ranker (built, gated, not promoted) | CI, daily data refresh, hold-out, calibration and ranker comparison reports, MLflow tracking + registry, promotion gates for the `p_find` model and the ranker |
| Month 2 (done) | Supabase storage, sign-in, favourite taxa | — | Pandera checks, versioned loads, events table |
| Month 3 | Camera, iNaturalist upload (built: [inaturalist.md](inaturalist.md)), "searched, not found" button (built: [search-reports.md](search-reports.md)) | BioCLIP species check | MLflow server, gap-model hold-out evaluation, nightly iNaturalist quality-grade check (built) |
| Month 4 | Impact profile, citation tracker | Habitat covariates, detectability + completion models | Weekly training, promotion gate |
| Month 5 | Store releases (EAS), pilot partner | Value-of-information ranking live, coordination, bandit, embeddings | Interleaving test, Evidently, Sentry, PostHog |
| Month 6 | More regions | LambdaRank tuned on information gain | Drift-triggered retraining; results written up for the paper |

---

## 9. Serving under load (scaling)

**What runs.** One Fly.io machine (shared-cpu-1x, 512 MB) runs one uvicorn process.
The API's endpoints are plain functions, so each request gets one of about 40 worker
threads. Postgres is reached through a pool of 5 connections
(`GAPQUEST_DB_POOL_SIZE`).

**The quest cache.** Quests change once a night, but each `/v1/quests` request used
to make two database round trips for them (the region list, then a PostGIS search).
With only 5 connections, those round trips set the limit. Now the API keeps each
region's current snapshot (its quests and learned ranker) in memory
(`CachedQuestStore` in `services/api/src/gapquest_api/store.py`):

- At most every 5 minutes (`GAPQUEST_QUEST_CACHE_SECONDS`, default 300), one request
  checks a small marker: each region's `current_run`, which the nightly
  `gapquest-jobs load` moves. If it changed, only that region is read again, and
  the new copy replaces the old one in a single step. Other requests keep being
  served from the old copy while the check runs.
- If the check fails (database down, or a load happening at that moment), the old
  copy keeps serving and the check is tried again after 30 seconds.
- `near()` filters the quests in memory (a box around the person; the ranker then
  applies the exact radius, as with the JSON snapshots).
- Memory is bounded: one copy per region, about **1 KB per quest**. Three regions of
  3,000 quests take **8.6 MB** (measured with `loadtest/cache_memory.py`). A region
  with more than 50,000 quests is not copied; it is served from PostGIS as before.
- Per-person data stays live: "found it" and "not found" reports, events and quest
  holders (coordination) are read from the database on every request, so a find
  still removes its quest at once.
- `GAPQUEST_QUEST_CACHE_SECONDS=0` turns the cache off (every request queries
  PostGIS, the old behaviour).

**What one machine handles.** Measured on a laptop, with the API in Docker limited
to 1 CPU and 512 MB, three regions of 3,000 quests, and 5 ms added each way between
the API and the database (closer to production than a local database). Each level
ran for 20 seconds with no pause between requests. Full numbers:
[results/api-loadtest-2026-12-18.json](results/api-loadtest-2026-12-18.json).

| Requests in flight | Before: req/s | Before: p50 / p95 ms | After: req/s | After: p50 / p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 19 | 53 / 66 | 39 | 28 / 39 |
| 10 | 104 | 98 / 120 | 350 | 30 / 48 |
| 25 | 107 | 240 / 290 | 357 | 81 / 110 |
| 50 | 109 | 470 / 550 | 332 | 170 / 210 |

Before, throughput stopped at about 105 requests a second, held back by the 5
database connections. After, it is about 3.3 times higher and limited by the CPU
(ranking and JSON); the one database query left per request is the reports lookup.
With no added delay the gain is smaller (about 270 to 470-510 req/s), because the
database was then cheap anyway. Be careful with these numbers: a laptop core is
faster than Fly's shared CPU, which runs at full speed only in short bursts, so a
real machine will handle less. The whole API process stayed under 100 MB of its
512 MB. No request failed in any run.

**Limits.** `fly.toml` sets `[http_service.concurrency]` with `type = "requests"`,
`soft_limit = 20` and `hard_limit = 40`. Throughput stops growing between 10 and 25
requests in flight; past that, requests only wait longer. Above the soft limit,
Fly's proxy sends new requests to another machine (and starts it if it is asleep).
The hard limit matches the 40 worker threads: more requests would only queue inside
the process, so Fly's proxy holds them instead.

**When to scale, in this order.**

1. **A second machine.** The owner runs:

   ```bash
   fly scale count 2
   ```

   Why: with one machine, a crash or a slow restart means downtime, and the soft
   limit has nowhere to send extra requests. With two, Fly's proxy spreads load
   past 20 requests in flight, and with `auto_stop_machines` the second machine
   sleeps (and costs very little) when it is not needed. Each machine keeps its own
   quest cache (about 10 MB) and its own 5 database connections, well within what
   Supabase's pooler allows.
2. **More machines** when both are often above the soft limit (`fly scale count 3`,
   and so on). The API keeps no state of its own (everything per person is in
   Postgres), so machines can be added freely.
3. **More memory** (`fly scale memory 1024`) only when a machine gets near 512 MB,
   for example with many more regions. Today the process uses under 100 MB.

**Why not Kubernetes.** At this scale (a few machines, one stateless API, one
database) Fly already does what Kubernetes would: health checks, restarts, rolling
deploys, load balancing and scale to zero. Kubernetes would add a cluster to run and
pay for, with no gain until there are many services or far more traffic.

How to run the load test: [mlops.md](mlops.md#load-test).
