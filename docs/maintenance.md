# Maintenance runbook

How GapQuest runs day to day: what runs when, how to see that something failed, and
how to fix the common failures. It also lists the steps only the owner can take and
how a second maintainer gets started.

GapQuest was created by Shashi ([@shashishekhar37](https://github.com/shashishekhar37)),
who is the lead maintainer and reviews every change. A second maintainer helps with
the work below, but production access (database, Fly.io, secrets) stays with the
owner unless the owner decides otherwise.

All times are UTC.

## 1. What runs when

| What | When | Workflow | What it does |
| --- | --- | --- | --- |
| Nightly refresh | Every day 06:17; also on push to `jobs/**`; by hand | [`data-refresh.yml`](../.github/workflows/data-refresh.yml) | For each region (one at a time): fetch records, check them, score gaps with the weekly `p_find` champion, build quests, load them into Supabase, upload `quests-<region>` as an artifact (kept 30 days). Also updates iNaturalist quality grades, checks the database size and prunes old MLflow model files. |
| Weekly training | Saturdays 03:41; by hand | [`p-find-train.yml`](../.github/workflows/p-find-train.yml) | For each region: train `p_find` (with habitat) and the learned ranker, run the promotion gates, register the model that passed as `gapquest-p-find-<region>`, alias `champion` ([mlops.md](mlops.md#weekly-training-nightly-scoring)). |
| Monthly GBIF download | 2nd of each month 12:00; by hand | [`gbif-download.yml`](../.github/workflows/gbif-download.yml) | Asks GBIF's download API for every record of each region (last 10 years), each download with its own DOI, and hands the records to the nightly refresh through the Actions cache ([data-sources.md](data-sources.md#gbif-monthly-download-production)). |
| Deploy | Every push to `main`, except changes to docs and `.md` files only; by hand | [`deploy.yml`](../.github/workflows/deploy.yml) | Builds the one container (API + web app) and deploys it to Fly.io ([hosting.md](hosting.md)). |
| CI | Every pull request and every push to `main` | [`ci.yml`](../.github/workflows/ci.yml) | Python lint and tests; migrations applied to a fresh Postgres, linted and tested; app lint, types, tests and web export. |
| App build | By hand only | [`eas-build.yml`](../.github/workflows/eas-build.yml) | Starts an iOS or Android build on Expo's build service (EAS Build). Does nothing without the `EXPO_TOKEN` secret; never submits to a store ([app-release.md](app-release.md)). |
| Failure alert | After any scheduled run of the three data workflows, and after any Deploy | [`scheduled-failure.yml`](../.github/workflows/scheduled-failure.yml) | Opens an issue when the run failed, or comments on the open one; closes it when a later run passes (section 3). |

Things worth knowing:

* **The three data workflows never run at the same time.** They share the
  concurrency group `gbif-data-<branch>`, so one waits for the other. GitHub keeps
  only one waiting run per group: if a third starts, the older waiting one is
  cancelled ("higher priority waiting request"). That is expected, not a failure.
* **The nightly refresh trains on its own** only when there is no champion, the
  champion is more than 14 days old, or its inputs no longer match the code. Then it
  is slower and uses more memory (MLflow tag `p_find_fallback` says why).
* **On Sundays** (when there is no monthly download) the nightly refresh downloads
  every year again instead of only the two newest.
* **Records live in the Actions cache**, not in the repo: `gbif-records-<region>-*`
  (saved by the nightly refresh, read by the weekly training) and `gbif-download-*`
  (saved by the monthly download). GitHub deletes cache entries not used for 7 days.
  The weekly training does nothing when it finds no records.
* **The API notices new quests by itself.** Each machine checks every 5 minutes
  (`GAPQUEST_QUEST_CACHE_SECONDS`) whether a region's `current_run` moved, and
  reloads that region. No restart is needed after a load.
* **GitHub turns off scheduled workflows** in a public repository after 60 days with
  no commits. If the schedules stop, open **Actions**, pick the workflow and click
  **Enable workflow**.

## 2. Where to look

| Question | Where |
| --- | --- |
| Did last night's refresh pass? | GitHub **Actions > Data refresh**. Green = quests loaded for every region; the **Load into Supabase** step prints the run id and the number of quests. |
| Which `p_find` model is served, and how did its gate go? | The weekly run's job summary (`p_find.json` per region), or MLflow (registered model `gapquest-p-find-<region>`; refresh runs carry the tags `p_find`, `p_find_source`, `p_find_fallback`). How to open MLflow: [mlops.md](mlops.md#look-at-the-runs). |
| Which GBIF download is used, and its DOI? | The monthly run's job summary (table with records, key and citation), and the MLflow tag `gbif_download_doi` on refresh runs. |
| Is the site up? | `https://getgapquest.com/health` answers `{"status":"ok"}`. `fly status` and `fly logs` show the machines. |
| Is the database healthy? | Supabase dashboard: **Database** (size, connections) and **Logs**. The nightly `db-size` job prints the size. |
| What do the quests in the database come from? | Table `runs` (one row per load: time, source, model, gate, SHA-256 of the snapshot); `regions.current_run` is the run being served ([supabase.md](supabase.md)). |

GitHub emails the person whose account is tied to each scheduled workflow (the one
who last changed its `cron` line or re-enabled it) when a scheduled run fails.
Others learn about it from the issue the failure-alert workflow opens: watch the
repository (**Watch > Custom > Issues**) to get those by email.

Error tracking (Sentry) and drift checks are planned but not set up yet: today the
signals are the workflow results, Fly's logs and Supabase's dashboard.

## 3. Failure alerts

[`scheduled-failure.yml`](../.github/workflows/scheduled-failure.yml) runs when a
**Data refresh**, **Weekly p_find training** or **GBIF monthly download** run that was
started by its schedule ends, and when any **Deploy** run ends:

* If it failed or timed out, it opens an issue titled
  `Run failed: <workflow>` with a link to the run, or adds a comment to that
  issue if one is already open.
* If it passed and such an issue is open, it comments with the passing run and
  closes the issue.

Runs started by hand or by a push to `jobs/**` are not reported: the person who
started them is watching. The alert uses only the workflow's own `GITHUB_TOKEN`
(permission `issues: write`); no secret is needed.

## 4. General recovery tools

### Re-run

Most failures are temporary (GBIF busy, a network error, a runner that died). Open
the failed run and click **Re-run failed jobs**. For one region only, use **Run
workflow** with the `region` input (Data refresh, Weekly p_find training) or
`regions` (GBIF monthly download).

### Serve the last good quests

If a refresh fails its data checks, it stops before loading, and the API keeps
serving the previous quests. Nothing to do but fix the cause.

If bad quests passed the checks and were loaded, put an earlier snapshot back
(needs `DATABASE_URL` in your `.env`, so this is the owner's step):

1. **Actions > Data refresh**, open the last good run, and download the artifact
   `quests-<region>` (kept 30 days). Unzip it into a folder, for example
   `restore/us-nj/`; it holds `quests.json` and `cells.parquet`.
2. Load it:

   ```bash
   uv run --env-file .env gapquest-jobs load --region us-nj --snapshot restore/us-nj
   ```

   This adds a new `runs` row and replaces the region's quests in one transaction.
   The API picks it up within 5 minutes. The artifact has no learned ranker, so the
   region is ranked by the VOI formula until the next good load.
3. Stop the nightly refresh from loading bad quests again: **Actions > Data refresh
   > ··· > Disable workflow**. Enable it again once the fix is merged. (Re-enabling
   makes you the account GitHub emails about that schedule.)

### Roll back the `p_find` champion

The API does not load models: each night's quests carry the `p_find` scores, so a
change to the champion takes effect at the next nightly refresh (start one by hand
to apply it at once). Open MLflow as in [mlops.md](mlops.md#look-at-the-runs) (needs
`DATABASE_URL` and the MLflow storage key, so this is the owner's step), then:

```bash
uv run python - <<'EOF'
import mlflow
from gapquest_jobs.tracking import tracking_uri

mlflow.set_tracking_uri(tracking_uri())
client = mlflow.MlflowClient()
name = "gapquest-p-find-us-nj"          # gapquest-p-find-<region>
for v in client.search_model_versions(f"name='{name}'"):
    print(v.version, v.creation_timestamp, v.aliases)
# Point `champion` at an earlier version that passed its gate:
# client.set_registered_model_alias(name, "champion", "<version>")
EOF
```

What the nightly refresh then does (from `registry.load_champion`):

* The new champion is served if it is at most 14 days old and its inputs match the
  code. An older version is not served: the refresh trains a fresh model instead.
* If the latest weekly training failed its gate (in the last 14 days), no `p_find`
  is served at all, whatever the alias says, and quests use the gap score.
* The next Saturday training replaces the champion if its new model passes.

The workflow has no switch to serve quests without `p_find`. To do that for a
while, build the quests on your own computer with
`gapquest-jobs refresh --region <slug> --no-model`, load them with
`gapquest-jobs load --region <slug>`, and disable the nightly workflow as above.

### Roll back or scale the Fly app

* **Roll back a bad deploy.** The simplest way: revert the change on `main` with a
  pull request; the merge deploys the reverted code. Faster, from your computer:

  ```bash
  fly releases --image                # earlier releases and their images
  fly deploy --image <image of the last good release>
  ```

  The next merge to `main` deploys again from the code.
* **A machine is down or stuck.** `fly status`, `fly logs`, then
  `fly machine restart <id>` (ids from `fly machine list`). Fly also restarts a
  machine whose `/health` check fails.
* **More machines.** `fly scale count 2` (owner; see
  [system-design.md](system-design.md#9-serving-under-load-scaling) for when to add
  more, and why one shared CPU and 512 MB are enough today).

## 5. Fix recipes

### GBIF refused requests (HTTP 429 or 503) in the nightly refresh

The search API limits requests per caller. Regions already run one at a time and
pages are retried. If a region still fails: wait an hour and **Re-run failed jobs**.
Yesterday's quests stay served meanwhile. If it happens every night, check GBIF's
status (https://www.gbif.org/system-health) before changing any code.

### The monthly GBIF download failed

Read the log of the **Download from GBIF** step:

* `GBIF rejected the credentials`: the `GBIF_USER` (the username, not the email) or
  `GBIF_PWD` secret is wrong. Owner: update the secret, then **Run workflow**.
* `GBIF download request failed: HTTP 400 ...`: GBIF refused the filter (predicate).
  The response text in the log says which part; the filter is built in
  `jobs/src/gapquest_jobs/gbif_download.py`. Fix it in a pull request and test it
  with `uv run pytest jobs`.
* `GBIF download <key> ended as KILLED / FAILED / CANCELLED`, or `still RUNNING
  after ... min`: GBIF's queue was busy. If GBIF finished the download later, reuse
  it instead of asking again: **Run workflow** with `keys`, for example
  `us-nj=0001234-261214114630708` (the key is in the log).
* `GBIF_USER and GBIF_PWD secrets are not set` (a warning, not a failure): no
  monthly download; the nightly refresh uses the search API (10,000 records a year).

Until a new download works, the nightly refresh keeps using the last one for two
months, then falls back to the search API alone. Quests keep being served.

### Out of memory or time limit on a runner

Shows as "The runner has received a shutdown signal", "lost communication with the
server", exit code 137, or "exceeded the maximum execution time". GitHub's free
runners have 16 GB.

* Nightly refresh: it normally only scores (under 5 GB in the largest region). If it
  ran out of memory, it was most likely training in-process: check the run's MLflow
  tag `p_find_fallback`. Fix the cause (usually a weekly training that has not run
  for two weeks): run **Weekly p_find training** by hand, then re-run the refresh.
* Weekly training: Massachusetts needs about 8 GB. Re-run for that region only. If
  it keeps failing, `train --negative-rate 0.25` uses less memory, but it changes
  the model and needs a promotion-gate check first
  ([gap-scoring.md](gap-scoring.md#sampling-the-training-pairs-20242026)).

### Supabase database near 500 MB

The nightly `db-size` job fails above 400 MB (all databases on the server, the
app's and MLflow's, count toward the free plan's 500 MB). See which tables are big
in the Supabase **SQL Editor**:

```sql
select relname, pg_size_pretty(pg_total_relation_size(relid))
from pg_catalog.pg_statio_user_tables order by pg_total_relation_size(relid) desc limit 10;
```

Then follow [experiment-plan.md](experiment-plan.md#database-size): move to
Supabase Pro (owner, paid) or export old events to files and delete them. Never
delete pilot events before the analysis is done. Quests and cells are replaced at
every load, so they do not grow.

### Supabase connection pool full

Shows as "max clients reached" or "remaining connection slots" in the API or job
logs. The pooler allows 15 clients per database. Today: each Fly machine keeps up
to 5 (`GAPQUEST_DB_POOL_SIZE`), the data jobs run one region at a time and MLflow
opens a connection only while writing (`NullPool`). So:

* Do not raise `GAPQUEST_DB_POOL_SIZE`; with more machines, each adds 5.
* Check that no extra data workflow is running by hand at the same time (they share
  one concurrency group, but a local `gapquest-jobs load` does not).
* Look at the open connections in Supabase's dashboard (database reports), and
  restart the Fly machines if the API holds them.

### A promotion gate failed

Not an outage. When the weekly `p_find` model does not beat the gap model, the
champion alias is removed and the nightly refresh serves quests ranked by the gap
score (no `p_find`), exactly as designed. When the learned ranker fails its gate,
the API uses the VOI formula. Check the gate numbers in the weekly run's summary.
Do not force a model past the gate: a learned model replaces the baseline only
after it beats it offline, with the result in MLflow. Usually the next weekly run
passes; if it fails several weeks in a row, look at the records (counts, years) and
open an issue with the gate numbers.

### Stale model

The nightly refresh trains in-process when the champion is more than 14 days old
(MLflow tag `p_find_fallback`). Usually the weekly training did not run: its
schedule was turned off, it found no records in the cache, or it failed. Run
**Weekly p_find training** by hand and check that it registered a new champion.

### Data checks failed

The refresh stops with every problem listed (Pandera) and nothing is loaded.
Common causes: the record count moved more than 50% from the last run (GBIF had a
partial outage, or the monthly download changed source), or GBIF changed a column.
Re-run once; if it fails again, look at the listed problems before changing a
threshold in `jobs/src/gapquest_jobs/validate.py`.

### MLflow not ready (`mlflow-init` failed)

Quests still refresh, without tracking, and without the weekly champion (the
refresh then uses its own training). Usual causes: the `mlflow` database is missing,
or the `MLFLOW_S3_*` storage key was revoked. Setup steps: [mlops.md](mlops.md#set-it-up-once).

### The site is down or slow

1. `https://getgapquest.com/health`. If it does not answer: `fly status`,
   `fly logs`. A stopped machine starts on the next request (a few seconds).
2. If the deploy is the cause, roll back (section 4).
3. If the API answers but quests are empty or old: the database. Check Supabase's
   dashboard (paused project, pool full, size). Free Supabase projects pause after a
   week without use; the nightly refresh normally keeps it awake.
4. Sign-in codes not arriving: the emails go through the custom SMTP server set
   in Supabase's Authentication settings. Check Supabase's Auth logs and the email
   provider's log.

## 6. Database migrations

The schema is in [`supabase/migrations/`](../supabase/migrations), one SQL file per
change, applied in name order.

1. Add a new file, `supabase/migrations/<YYYYMMDDHHMMSS>_<what>.sql`. Never edit a
   file that is already on `main`: production has applied it.
2. Keep changes additive (new tables, new nullable columns) so the code still runs
   against the old schema for a while. For example, `gapquest-jobs load` checks
   whether `quests.habitat_note` exists before writing it.
3. Turn on row-level security for every new table and add its policies; CI runs
   `supabase db lint` and the database tests (`pytest -m postgres`) on a fresh
   database with every migration.
4. After the pull request is merged, the **owner** applies it to production from
   their computer:

   ```bash
   supabase link --project-ref <ref>   # once
   supabase db push --dry-run          # lists what will be applied
   supabase db push
   ```

   Migrations are not applied by the deploy. Apply them before the nightly refresh
   or deploy that needs them.

## 7. Secrets and settings

Names only. Values are never written in the repo, in issues or in logs.

| Name | Kind | Where it lives | Used by |
| --- | --- | --- | --- |
| `DATABASE_URL` | Secret | GitHub Actions secret; Fly.io secret (`fly secrets set`); the owner's local `.env` | Nightly refresh, weekly training, `load`; the API |
| `MLFLOW_S3_ACCESS_KEY_ID`, `MLFLOW_S3_SECRET_ACCESS_KEY` | Secret | GitHub Actions secrets (a Supabase Storage S3 key) | MLflow model files |
| `GBIF_USER`, `GBIF_PWD` | Secret | GitHub Actions secrets; optional local `.env` | Monthly GBIF download |
| `FLY_API_TOKEN` | Secret | GitHub Actions secret (`fly tokens create deploy`) | Deploy |
| `EXPO_TOKEN` | Secret | GitHub Actions secret (an Expo access token) | App build ([app-release.md](app-release.md)) |
| `GITHUB_TOKEN` | Automatic | Made by GitHub for each run | Failure alert |
| `EXPO_PUBLIC_SUPABASE_URL`, `EXPO_PUBLIC_SUPABASE_PUBLISHABLE_KEY`, `EXPO_PUBLIC_INATURALIST_CLIENT_ID` | Public | GitHub Actions **variables**; `apps/mobile/.env` locally | Built into the web app; the Supabase URL also gives the MLflow storage address |
| `GAPQUEST_DB_POOL_SIZE`, `PORT` | Setting | `fly.toml` `[env]` | The API |
| `GAPQUEST_EXPERIMENTS` | Setting | `fly.toml` `[env]`, only during the pilot | The API ([experiment-plan.md](experiment-plan.md)) |
| `GAPQUEST_QUEST_CACHE_SECONDS`, `GAPQUEST_QUESTS_PATH`, `GAPQUEST_CORS_ORIGINS` | Setting | Defaults in code; `.env.example` lists them | The API |
| SMTP login for sign-in emails | Secret | Supabase **Authentication** settings only | Supabase Auth |

Rules: never print `.env` or `DATABASE_URL`, never pass a secret as a build
argument, and never put the database URL or a Supabase secret key in the app. If a
secret may have leaked, tell the owner at once: only the owner rotates secrets.

## 8. Owner-only steps

These change production, cost money or need the owner's accounts. A maintainer may
prepare them (a pull request, a written plan), but only the owner does them:

* Merging pull requests (always **Squash and merge**).
* Adding, changing or rotating any secret (GitHub, Fly.io, Supabase, GBIF).
* Applying migrations to the Supabase project (`supabase db push`).
* Anything on Fly.io beyond reading logs: `fly deploy` by hand, rollbacks,
  `fly scale`, `fly secrets`, certificates and DNS for getgapquest.com.
* Loading quests into production by hand, and moving the MLflow `champion` alias.
* Supabase settings: Auth, SMTP, email templates, plan upgrades.
* Repository settings: branch protection, collaborators, enabling workflows after
  GitHub turned them off.
* App releases: the Expo account, `eas init`, app signing, builds sent to
  TestFlight or Google Play, and store listings ([app-release.md](app-release.md)).
* Paid accounts (app stores, Supabase Pro), the iNaturalist application, and
  contact with partners or researchers.

## 9. Onboarding a second maintainer

### Access

| Access | Who gives it | Why |
| --- | --- | --- |
| GitHub: **Write** role on `gapquest/gapquest` | Owner | Re-run workflows, label and triage issues, review pull requests. Merging stays with the owner. |
| Watch the repository (issues) | The maintainer | Get failure alerts by email (section 3). |
| Fly.io, Supabase, GBIF, MLflow storage | Not by default | Production access is the owner's decision. Without it, a maintainer can still read every workflow log and job summary, and run everything locally. |

### Read first

1. [README.md](../README.md): what GapQuest is, quick start.
2. [system-design.md](system-design.md): architecture, the ML and MLOps parts.
3. This runbook, then [mlops.md](mlops.md) (weekly training, nightly scoring,
   MLflow) and [hosting.md](hosting.md).
4. [supabase.md](supabase.md) (tables, row-level security) and
   [data-sources.md](data-sources.md) (licences and how GBIF data is cited).
5. [gap-scoring.md](gap-scoring.md) and [novelty.md](novelty.md) when working on
   the models.
6. [CONTRIBUTING.md](../CONTRIBUTING.md) for how changes are made.

### First week

1. Run everything locally: `uv sync`, `uv run pytest`, the API on the sample data,
   the app in the browser (`npm run web`), and local Supabase (`supabase start`)
   with the sample quests loaded ([supabase.md](supabase.md#run-it-locally)).
2. Run one region's refresh on your computer:
   `uv run gapquest-jobs refresh --region us-nj` (about 15 minutes), and serve it
   with `GAPQUEST_QUESTS_PATH=data/processed`.
3. Read the last week of **Data refresh** and **Weekly p_find training** runs: find
   which `p_find` model each night served and whether the gates passed.
4. Pick one issue labelled `good first issue` (ideas in
   [CONTRIBUTING.md](../CONTRIBUTING.md#good-first-issues)) and open a pull request.
5. Review one open pull request, Dependabot's included (weekly, grouped: see
   [`.github/dependabot.yml`](../.github/dependabot.yml)).
6. Walk through one fix recipe above with the owner, for example "Serve the last
   good quests", so both know the steps before they are needed.

### Weekly routine

* Monday: check that the nightly runs since Friday and Saturday's training passed;
  triage any `Run failed` issue.
* Review the grouped Dependabot pull requests; CI must pass. Expo and React Native
  are not updated by Dependabot: they move together with the Expo SDK, by hand with
  `npx expo install --fix` (see [apps/mobile/AGENTS.md](../apps/mobile/AGENTS.md)).
  Nor are major versions of any app package (TypeScript 7 and ESLint 10 broke
  `expo lint`): upgrade those by hand, with the Expo SDK.
* After the 2nd of each month: check that the monthly download passed and that its
  DOI shows in the job summary.
