"""Connection to Supabase Postgres, used when `DATABASE_URL` is set.

Without `DATABASE_URL` the API runs with no infrastructure: quests come from the
`quests.json` snapshots and reports and events go to a local SQLite file. With it,
quests are read from PostGIS (loaded by `gapquest-jobs load`) and reports and
events are written to Postgres.

`DATABASE_URL` is a server-side secret (it holds the database password): keep it
in the git-ignored `.env`, never in the app.
"""

from __future__ import annotations

import os
from functools import lru_cache

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


def database_url() -> str | None:
    return os.environ.get("DATABASE_URL") or None


@lru_cache(maxsize=4)
def get_pool(url: str) -> ConnectionPool:
    """One small pool per database URL, opened on first use."""
    return ConnectionPool(
        url,
        min_size=1,
        max_size=int(os.environ.get("GAPQUEST_DB_POOL_SIZE", "5")),
        # prepare_threshold=None: Supabase's pooler (transaction mode, port 6543)
        # does not support prepared statements.
        kwargs={"row_factory": dict_row, "autocommit": True, "prepare_threshold": None},
        open=True,
    )
