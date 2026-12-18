# MLflow in production

Every night the data refresh trains a `p_find` model for each region, tests it
against the hand-built gap model (the promotion gate), and tests the learned
ranker against the VOI formula. MLflow keeps a permanent record of each of those
runs, so for any day we can say which model served, how it scored, and on what
code and data it was built.

## What is kept, and where

| What | Where | Kept |
|---|---|---|
| Each night's run, per region: settings, metrics (AUC, gate lift, ranker bits), tags (git commit, fingerprint of the records, gate pass/fail), reports | Supabase Postgres, a separate database `mlflow` | For good (about 100 rows a run) |
| Registered model `gapquest-p-find-<region>`, alias `champion` | Supabase Postgres, database `mlflow` | For good |
| Model files (about 0.8 MB a region a night) | Supabase Storage, private bucket `mlflow` | Last 30 days, every `champion`, and the first model of each month |

There is no MLflow server. The nightly job writes to the database and the bucket
directly. The `mlflow` database is separate from the app's (`postgres`): the app's
API cannot reach it, and app users have no access to it or to the bucket.

Why a separate database and not a schema: Supabase's connection pooler ignores the
`search_path` startup option, so MLflow, told to use a schema, tried to create its
tables in the app's `public` schema. That first attempt failed because the app
also has a `runs` table, and nothing was created. Two checks now stop this:
`GAPQUEST_MLFLOW_DATABASE` may not name the app's database, and `mlflow-init`
refuses any tracking database that holds the app's tables.

The retention keeps storage small: about 100 MB in a steady state for three
regions, against 1 GB on Supabase's free plan. The run records (the evidence) are
never deleted. A pruned model can be rebuilt from its run: the run records the git
commit and the records' fingerprint.

## How the nightly job uses it

In [`.github/workflows/data-refresh.yml`](../.github/workflows/data-refresh.yml):

1. `mlflow-init` creates or upgrades MLflow's tables once, before the region jobs.
2. Each region's `refresh` runs with `--track`. Regions run one after another,
   because GBIF refuses many more requests when several download at once.
3. `mlflow-prune` deletes model files that are no longer kept.

The records come from the monthly GBIF download when there is one
([`gbif-download.yml`](../.github/workflows/gbif-download.yml), restored from the
Actions cache), plus the newest weeks from the search API; otherwise from the search
API alone ([data-sources.md](data-sources.md#gbif-monthly-download-production)).
Each refresh run is tagged `download` (`monthly`, `incremental` or `full`) and, for
monthly records, `gbif_download_doi`. The monthly job does not touch Supabase or
MLflow, and it shares a concurrency group with the nightly workflow, so the two never
run at the same time and the pooler and MLflow limits above still hold.

What all records cost, measured on 17 December 2026 with Massachusetts, the largest
region (1,450,207 records from the December 2026 GBIF snapshot, a stand-in for the
monthly download, which has the same filters): a full `refresh` without common names
took 4.6 minutes on a 15-core laptop (about 48 CPU-minutes, peak memory 8.3 GB); both
promotion gates passed. GitHub's runners have 4 cores and 16 GB, so expect roughly
10-15 minutes per region, inside the 120-minute limit (not yet measured on a
runner). The region's map has 18,619 cells with records instead of 6,904, so each
load into Supabase is about 2.7 times larger; quests stay at 3,000. The records file
is about 23 MB per region in the Actions cache.

**Habitat challenger.** When `data/habitat/<region>.parquet` exists, the refresh's
promotion test also trains the `p_find` model with habitat inputs (the cell's land
cover and elevation, and each species' habitat model score). Each refresh run logs:

| What | MLflow name |
|---|---|
| Gate of the model without habitat against the gap model | tag `gate`, metrics `gate.*` |
| Gate of the habitat model against the gap model and the model without habitat | tag `habitat_gate`, metrics `habitat_gate.lift_vs_gap_model`, `habitat_gate.lift_vs_learned_gbm` (and `_ci_low`) |
| Hold-out AUC of each version | `holdout.learned_gbm.auc`, `holdout.habitat_gbm.auc`, `holdout.habitat_sdm_gbm.auc` |
| AUC within species, and the habitat − no-habitat difference | `within_species.*` |
| Which model was served | tag `p_find`: `habitat`, `learned` or `none`; param `model.inputs` |

The registered `gapquest-p-find-<region>` model takes 19 inputs when the habitat
version is served (8 without). A region without a habitat file is unchanged.
Habitat makes the refresh slower and larger: on New Jersey with all records, 251
seconds and 7.1 GB peak memory instead of 107 seconds and 4.8 GB (15-core laptop,
without common names or the learned ranker). Massachusetts was not measured with
habitat; watch the runner's memory on the first nightly runs. `refresh
--no-habitat` switches it off.

Tracking is on only when the two storage key secrets are set. If MLflow is not
ready (for example, the `mlflow` database is missing), `mlflow-init` fails, GitHub emails the
owner, and quests still refresh without tracking.

Settings (in the workflow):

| Name | Value |
|---|---|
| `GAPQUEST_MLFLOW_DATABASE` | `mlflow`: runs go to this database on the `DATABASE_URL` server, with the same login, so no second copy of the database password is needed |
| `GAPQUEST_MLFLOW_ARTIFACTS` | `s3://mlflow`: each experiment keeps its files under this bucket |
| `MLFLOW_S3_ENDPOINT_URL` | `<Supabase project URL>/storage/v1/s3` |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | from the secrets `MLFLOW_S3_ACCESS_KEY_ID`, `MLFLOW_S3_SECRET_ACCESS_KEY` |
| `MLFLOW_SQLALCHEMYSTORE_POOLCLASS` | `NullPool`: the Supabase pooler allows only 15 clients per database, and MLflow's default pool can hold 15 connections on its own. With `NullPool` a connection is open only while MLflow writes |

Supabase Storage's S3 API rejects batch deletes, so pruning deletes files one by
one (`tracking.delete_files`).

## Set it up (once)

1. Apply the migrations (they create the bucket):
   `supabase db push --remote`
   ([`20261217000000_mlflow.sql`](../supabase/migrations/20261217000000_mlflow.sql),
   [`20261218000000_mlflow_database.sql`](../supabase/migrations/20261218000000_mlflow_database.sql)).
   Then, in Supabase's **SQL Editor**, create the database once:
   `create database mlflow;`
2. In Supabase, **Storage > S3 Configuration > Access keys > New access key**.
   Name it `github-mlflow`. Copy the key ID and the secret (the secret is shown
   once).
3. In GitHub, **gapquest/gapquest > Settings > Secrets and variables > Actions**,
   add two secrets: `MLFLOW_S3_ACCESS_KEY_ID` and `MLFLOW_S3_SECRET_ACCESS_KEY`.
4. Run **Actions > Data refresh > Run workflow**, and check that `mlflow-init`,
   the three `refresh` jobs and `mlflow-prune` pass.

## Look at the runs

On your computer, with `DATABASE_URL` in `.env` and the same S3 key:

```bash
uv sync --all-packages --extra tracking
set -a; source .env; set +a
export GAPQUEST_MLFLOW_DATABASE=mlflow
export MLFLOW_S3_ENDPOINT_URL=https://<project-ref>.supabase.co/storage/v1/s3
export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... AWS_DEFAULT_REGION=us-east-1
export MLFLOW_SQLALCHEMYSTORE_POOLCLASS=NullPool
uv run mlflow ui --port 5001 --backend-store-uri "$(uv run python -c \
  'from gapquest_jobs.tracking import tracking_uri; print(tracking_uri())')"
```

Then open http://localhost:5001 (on a Mac, port 5000 belongs to AirPlay).
Each region has an experiment
`gapquest/<region>/refresh`; the model registry lists `gapquest-p-find-<region>`.

## Local development

Without these settings, `--track` writes to a local `mlflow.db` and `mlruns/`, as
before. To test the production setup on your computer, start local Supabase
(`supabase start`): it has the same Storage S3 API, and `supabase status` shows its
S3 keys.

## Load test

`loadtest/` measures how many `/v1/quests` requests one API process serves
(results and limits: [system-design.md](system-design.md#9-serving-under-load-scaling)).
**Run it against a local API only**, never against getgapquest.com or Fly: the
scripts refuse any host or database that is not this computer.

```bash
supabase start            # local database (only the database is needed)
uv run python loadtest/seed_local_db.py postgresql://postgres:postgres@127.0.0.1:54322/postgres

# Optional: 5 ms each way between the API and the database, like a real network.
uv run python loadtest/latency_proxy.py 54390 54322 5 &

# The API as in production, limited like Fly's shared-cpu-1x: 1 CPU, 512 MB.
docker build -f loadtest/Dockerfile -t gapquest-api-loadtest .
docker run --rm --cpus=1 --memory=512m -p 127.0.0.1:8090:8080 \
  -e DATABASE_URL=postgresql://postgres:postgres@host.docker.internal:54390/postgres \
  gapquest-api-loadtest    # add -e GAPQUEST_QUEST_CACHE_SECONDS=0 for "before"

uv run --group loadtest python loadtest/run.py --host http://127.0.0.1:8090 \
  --users 1 10 25 50 --seconds 20
```

`run.py` prints requests per second and p50/p95/p99 latency for each number of
requests in flight. Use port 54322 in `DATABASE_URL` to skip the added delay.
`loadtest/cache_memory.py` prints how much memory the quest cache takes. Without
Docker, `uv run uvicorn gapquest_api.main:app --port 8090 --no-access-log` also
works, but it is not limited to one CPU. The seed script adds a made-up third region
(`us-md`, New Jersey's quests moved into Maryland's box) to the local database only.
