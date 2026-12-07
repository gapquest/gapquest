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
* Explain *why* in the description, and link an issue if there is one.
* Never commit secrets. Use `.env` (ignored) and update `.env.example` if you add a setting.

## Good first areas

* A new region in `jobs/src/gapquest_jobs/regions.py`
* Better taxon-group mapping in `jobs/src/gapquest_jobs/quests.py`
* UI polish and accessibility in `apps/mobile/src`

By contributing you agree your work is licensed under Apache-2.0 and that you follow
the [Code of Conduct](CODE_OF_CONDUCT.md).
