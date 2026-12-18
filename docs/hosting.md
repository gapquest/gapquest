# Hosting

GapQuest runs as **one container** on [Fly.io](https://fly.io): the API, plus the
web app, which the API serves at `/`. The database, sign-in and storage are a
[Supabase](https://supabase.com) cloud project. The nightly data jobs run in GitHub
Actions.

```
browser / phone ──https──> Fly.io: gapquest container ──> Supabase Postgres + PostGIS
                            ├─ /          web app (Expo export)
                            ├─ /v1/...    API
                            └─ /health
GitHub Actions: nightly refresh ─> Supabase     push to main ─> deploy to Fly.io
```

Why one container: the app and the API share one address, so the browser needs no
CORS rules, the web app needs no API address, and the iNaturalist sign-in has one
redirect address. It also means one thing to deploy and pay for.

## What it costs

* **Fly.io**: a `shared-cpu-1x` machine with 512 MB. It stops when nobody uses it
  and starts again on the next request (a few seconds), so a quiet pilot costs
  little. Fly.io asks for a card. The API uses about 60 MB of memory.
* **Supabase**: the free plan is enough for a pilot. Free projects pause after a
  week with no use; the nightly data refresh keeps it in use.

## First deploy

You need accounts on Fly.io and Supabase. Do these steps on your own computer;
they sign you in through your browser.

### 1. The database (Supabase)

Follow [supabase.md: Run it on Supabase cloud](supabase.md#run-it-on-supabase-cloud):
create the project, `supabase link` and `supabase db push`, set the email template,
then load the quests for each region:

```bash
uv run --env-file .env gapquest-jobs load --region us-nj
uv run --env-file .env gapquest-jobs load --region us-ma
uv run --env-file .env gapquest-jobs load --region us-md
```

In **Authentication > URL Configuration**, set the **Site URL** to the Fly.io
address from step 2 (for example `https://gapquest.fly.dev`).

### 2. The server (Fly.io)

```bash
brew install flyctl
fly auth login
fly launch --no-deploy --copy-config   # creates the app from fly.toml
```

`fly launch` keeps the settings in `fly.toml`. If the name `gapquest` is taken, it
asks for another one; the address is then `https://<name>.fly.dev`.

Give the server the database address. It is a secret: Fly.io stores it encrypted
and it never goes in a file in the repo.

```bash
fly secrets set DATABASE_URL='postgresql://...'   # the session pooler string
```

Deploy, with the public settings for the web app:

```bash
fly deploy \
  --build-arg EXPO_PUBLIC_SUPABASE_URL=https://<ref>.supabase.co \
  --build-arg EXPO_PUBLIC_SUPABASE_PUBLISHABLE_KEY=<publishable key> \
  --build-arg EXPO_PUBLIC_INATURALIST_CLIENT_ID=<application id, or leave out>
```

These three values are public: they end up in the web app, where anyone can read
them. Never pass `DATABASE_URL` or a secret key as a build argument.

Check it: `https://<name>.fly.dev/health` answers `{"status":"ok"}`, and
`https://<name>.fly.dev` opens the app.

Without `DATABASE_URL` the server still works: it serves the sample quests in
`data/sample/` and keeps reports in a SQLite file inside the machine. That file is
lost on every deploy, so set `DATABASE_URL` before real people use it.

### 3. Deploy on every merge (GitHub Actions)

In the GitHub repository, **Settings > Secrets and variables > Actions**:

| Kind | Name | Value |
| --- | --- | --- |
| Secret | `FLY_API_TOKEN` | output of `fly tokens create deploy` |
| Secret | `DATABASE_URL` | the session pooler string (for the nightly jobs) |
| Secret | `MLFLOW_S3_ACCESS_KEY_ID`, `MLFLOW_S3_SECRET_ACCESS_KEY` | a Supabase Storage S3 access key, for MLflow tracking ([mlops.md](mlops.md)); optional |
| Variable | `EXPO_PUBLIC_SUPABASE_URL` | `https://<ref>.supabase.co` |
| Variable | `EXPO_PUBLIC_SUPABASE_PUBLISHABLE_KEY` | the publishable key |
| Variable | `EXPO_PUBLIC_INATURALIST_CLIENT_ID` | the iNaturalist application id, if any |

From then on, every merge to `main` builds and deploys (`.github/workflows/deploy.yml`),
except changes to docs only. Without `FLY_API_TOKEN` the workflow does nothing.

### 4. iNaturalist

When the iNaturalist application is registered ([inaturalist.md](inaturalist.md)),
add `https://<name>.fly.dev/inaturalist` to its redirect addresses.

## Phones

The phone apps (EAS builds, later) talk to the same server: build them with
`EXPO_PUBLIC_API_URL=https://<name>.fly.dev`.

## Day to day

What runs when, failure alerts and how to recover (rollback, scaling, restoring
quests): [maintenance.md](maintenance.md).

```bash
fly logs           # what the server is doing
fly status         # machines and checks
fly deploy         # deploy by hand (the workflow does it on merge)
```

To run the production container on your own computer:

```bash
docker build -t gapquest .
docker run -p 8080:8080 gapquest     # then open http://localhost:8080
```
