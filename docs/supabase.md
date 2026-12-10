# Supabase: quests in PostGIS, events, sign-in

GapQuest runs in two modes:

* **No infrastructure (default).** The API serves the `quests.json` snapshots in
  `data/sample/` and keeps reports and events in a local SQLite file. Nothing to set up.
* **Supabase.** Set `DATABASE_URL` and the API serves quests from Postgres + PostGIS,
  writes reports and events there, and the app can offer sign-in and favourites.

Both modes give the same answers; the tests run the same API calls against both.

## What is stored where

| Table | What it holds | Written by | Who can read it |
| --- | --- | --- | --- |
| `regions` | Each region's name and bounding box, and the run being served | `gapquest-jobs load` | Anyone |
| `runs` | One row per load: when the data was built, the source credit, record count, gap-model settings, the learned model and its promotion-gate result, the learned ranker when it passed its gate (`ranker`), and a SHA-256 of the snapshot | `gapquest-jobs load` | Anyone |
| `quests` | The served quests, with a spatial index on their location | `gapquest-jobs load` | Anyone |
| `cells` | The 1 km grid cells behind the quests | `gapquest-jobs load` | Anyone |
| `search_reports` | "Found it" / "Searched, not found" reports, and the iNaturalist observation that completes a find, with its quality grade | The API; the grade by the nightly job | Only the server |
| `quest_events` | What the app showed and what people did (below) | The API | Only the server |
| `user_preferences` | A signed-in person's favourite species groups | The app, as that person | Only that person |

Row-level security is on for every table. Quests are public data. Reports and events
have no public access at all: only the API and the nightly job, which connect as the
database owner, can read them. Favourites are read and written by the app with the
person's own sign-in, and a policy limits each person to their own row.

**Data versioning.** Each load adds a `runs` row and replaces the region's quests and
cells in one transaction, so the API never sees half a snapshot. Every quest points
to the run it came from, and the run records the model behind it and the hash of the
exact file loaded.

## Quest events

The data a learned ranker trains on, and the input to an interleaving test.

| Event | Meaning | Logged by |
| --- | --- | --- |
| `impression` | The quest was in a list the API served, at rank `rank` (0 = top), by `ranker` (`learned`, `voi` or `weighted`; in an interleaved list, the ranker that picked it), with its `score` and what the VOI model believed (`p_present`, `p_detect`, `info_gain`, `distance_km`, `run_id`) | The API, when the app sends its `client_id` |
| `open` | The person opened the quest card | The app |
| `start` | They asked for directions | The app |
| `found` / `not_found` | An on-site search report | The API, with the report |
| `uploaded` | The find was added to iNaturalist ([inaturalist.md](inaturalist.md)) | The API, when the app links the observation |
| `skip` | They dismissed the quest (reserved; not in the app yet) | The app |

Impressions are logged by the API, not the app, so the record is exactly what was
served. Each served list gets a `list_id`, which the app sends back with `open` and
`start`, so every action can be joined to the list and rank it came from. Every
event also carries `arms`: the install's arm in each running experiment (see
[system-design.md](system-design.md), section 6).

**Privacy.** Events are logged only for people who agreed to take part in the
study ([privacy.md](privacy.md)). Events and reports carry a random install id,
made on the device and kept there so an experiment can follow one install over
time, and nothing else about the person: not their account, not their position
(reports keep only the distance from the quest). Favourites are tied to the account,
but nothing links an account to events.

## Data checks

The nightly job checks the data with [Pandera](https://pandera.readthedocs.io)
before it publishes anything ([`validate.py`](../jobs/src/gapquest_jobs/validate.py)):

* **records** from GBIF: required columns present and not null, record ids unique,
  species keys positive, coordinates inside the region's box, years in the requested
  range, and a record count within ±50% of the last run (taken from the last
  snapshot, or from the last run in Supabase when the job starts from a clean
  checkout, as it does in CI);
* **quests** before they are written, and again before they are loaded: ids unique
  and well formed, every probability between 0 and 1, information gain between 0 and
  1 bit, points between 10 and 100, coordinates inside the region's box, and at
  least one quest.

If a check fails, the job stops with every problem listed, and the app keeps the
previous quests.

## Run it locally

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) and the
[Supabase CLI](https://supabase.com/docs/guides/local-development)
(`brew install supabase/tap/supabase`).

```bash
supabase start                      # Postgres, Auth, Studio and a test mail inbox
# Load both regions' committed snapshots
export DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:54322/postgres
uv run gapquest-jobs load --region us-nj --snapshot data/sample/us-nj
uv run gapquest-jobs load --region us-ma --snapshot data/sample/us-ma
uv run uvicorn gapquest_api.main:app --reload   # now serves from PostGIS
```

For sign-in in the app, put the local values in `apps/mobile/.env`
(`supabase status` prints the publishable key):

```
EXPO_PUBLIC_SUPABASE_URL=http://127.0.0.1:54321
EXPO_PUBLIC_SUPABASE_PUBLISHABLE_KEY=<publishable key from supabase status>
```

Sign in with any email address. The code arrives in the local test inbox at
http://127.0.0.1:54324, not in a real mailbox.

The database tests run against the local stack:

```bash
GAPQUEST_TEST_DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:54322/postgres \
  uv run pytest -m postgres
```

CI starts a fresh local database the same way, applies the migrations, lints them
and runs these tests on every pull request.

## Run it on Supabase cloud

1. Create a project at [supabase.com](https://supabase.com) (the free plan is enough).
2. Apply the migrations: `supabase link --project-ref <ref>`, then `supabase db push`.
3. **Auth > Email templates**: in "Magic link" and "Confirm signup", show the code
   with `{{ .Token }}` instead of a link (copy
   [`supabase/templates/sign-in-code.html`](../supabase/templates/sign-in-code.html)).
   The app signs in with this code, so it needs no deep link back into the app.
4. Put `DATABASE_URL` (Project Settings > Database > Connection string, the
   session pooler) in the git-ignored `.env` and run `gapquest-jobs load` for each
   region. Commands read it with `uv run --env-file .env ...`.
5. Add `DATABASE_URL` as a GitHub Actions repository secret. The nightly data
   refresh then reads search reports from Supabase, loads each night's quests and
   updates the quality grade of finds added to iNaturalist.
6. Put the project URL and publishable key in `apps/mobile/.env` (for the hosted
   web app, see [hosting.md](hosting.md)). The publishable
   key is meant to be public; row-level security protects the data. Never put
   `DATABASE_URL` or the secret (service-role) key in the app.

Supabase's built-in email sender is rate-limited and meant for testing. Before a
pilot, set up your own SMTP server in Auth settings.
