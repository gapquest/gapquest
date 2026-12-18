# Contributing to GapQuest

Thanks for helping. GapQuest is early, so small, focused pull requests are best.

## Set up

```bash
# Python (jobs, api, ml): needs uv (https://docs.astral.sh/uv/)
uv sync
uv run pytest

# App: needs Node 22
cd apps/mobile && npm install && npm run web
```

## Before you open a pull request

* `uv run ruff check . && uv run ruff format --check . && uv run pytest`
* `cd apps/mobile && npm run lint && npm run typecheck && npm test`
* Tests must not read git-ignored files under `data/` (`data/processed/`,
  `data/cache/`, `data/sample/*/records.parquet`): CI does not have them.
* Explain *why* in the description, and link an issue if there is one.
* Never commit secrets. Use `.env` (ignored) and update `.env.example` if you add a setting.

## Who reviews

GapQuest was created by Shashi ([@shashishekhar37](https://github.com/shashishekhar37)),
the lead maintainer. Every pull request is reviewed by the lead maintainer
([CODEOWNERS](.github/CODEOWNERS)) and merged with **Squash and merge**. Other
maintainers help with reviews, triage and the scheduled jobs; changes to production
(database, hosting, secrets) stay with the lead maintainer.

How the project runs day to day, and how to fix the usual failures:
[docs/maintenance.md](docs/maintenance.md).

## Rules for changes

* Every quest stays explainable: keep the `why` field when you change ranking.
* A learned model replaces the baseline only after it beats it on the offline
  evaluation, with the result logged in MLflow.
* GBIF records keep their dataset and licence ([docs/data-sources.md](docs/data-sources.md)).
* Database changes are new files in `supabase/migrations/`, never edits to old ones
  ([docs/maintenance.md](docs/maintenance.md#6-database-migrations)).
* In the app, add packages with `npx expo install`, not plain npm
  ([apps/mobile/AGENTS.md](apps/mobile/AGENTS.md)).
* Keep docs in plain, simple English.

## Good first issues

Small, useful pieces of work. They are filed as issues with the label
`good first issue`; if one is not filed yet, open an issue first to say you are
taking it.

* **A `skip` button on quest cards.** The `skip` event is reserved but the app does
  not send it yet ([docs/supabase.md](docs/supabase.md#quest-events)). Files:
  `apps/mobile/src`.
* **Keep the learned ranker in the nightly artifact.** The `quests-<region>`
  artifact in `data-refresh.yml` holds `quests.json` and `cells.parquet` but not
  `ranker.json`, so a snapshot loaded back from it is ranked by the VOI formula.
* **A command to list and move the MLflow champion.** Today the runbook uses a short
  Python snippet ([docs/maintenance.md](docs/maintenance.md#roll-back-the-p_find-champion));
  a `gapquest-jobs champion --region <slug> [--set <version>]` command, with tests,
  would be safer.
* **A new region** in `jobs/src/gapquest_jobs/regions.py`, with its sample snapshot.
* **Better taxon-group mapping** in `jobs/src/gapquest_jobs/quests.py`.
* **Accessibility**: labels and roles for buttons and map markers in `apps/mobile/src`.

By contributing you agree your work is licensed under Apache-2.0 and that you follow
the [Code of Conduct](CODE_OF_CONDUCT.md).
