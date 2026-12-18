"""How much memory the quest cache takes, on a LOCAL database.

    uv run python loadtest/cache_memory.py postgresql://postgres:postgres@127.0.0.1:54322/postgres

Load the regions first (loadtest/seed_local_db.py). Prints the Python memory the
cached copy holds (tracemalloc) and the process's peak resident size.
"""

from __future__ import annotations

import resource
import sys
import time
import tracemalloc
from urllib.parse import urlparse

from gapquest_api.db import get_pool
from gapquest_api.store import CachedQuestStore, CachedRegion, PostgresQuestStore


def main(url: str) -> None:
    if urlparse(url).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("local databases only")
    store = CachedQuestStore(PostgresQuestStore(get_pool(url)))
    store.regions()  # open the pool before measuring
    store._version = None  # noqa: SLF001 - measure a fresh copy
    store._regions = {}  # noqa: SLF001
    tracemalloc.start()
    started = time.perf_counter()
    regions = store._current()  # noqa: SLF001
    seconds = time.perf_counter() - started
    held, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    quests = sum(len(r) for r in regions.values() if isinstance(r, CachedRegion))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 2**20 if sys.platform == "darwin" else rss / 2**10
    print(f"regions: {len(regions)}, quests held: {quests}, loaded in {seconds:.2f} s")
    print(f"cache holds {held / 2**20:.1f} MB (peak while loading {peak / 2**20:.1f} MB)")
    print(f"{held / quests / 1024:.2f} KB per quest; process peak RSS {rss_mb:.0f} MB")
    get_pool(url).close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
