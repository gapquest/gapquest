"""Where quests come from.

Two backends with the same methods:

* `PostgresQuestStore` (when `DATABASE_URL` is set): quests in Supabase Postgres +
  PostGIS, loaded by `gapquest-jobs load`. The API serves it through
  `CachedQuestStore`: each region's quests are kept in memory and read again only
  when the nightly job loads a new snapshot (`GAPQUEST_QUEST_CACHE_SECONDS`, default
  300, says how often to check; 0 turns the cache off and queries PostGIS each time).
* `JsonQuestStore` / `MultiRegionStore` (otherwise): the `quests.json` snapshots
  written by the nightly job, so everything runs offline with no infrastructure.
  `GAPQUEST_QUESTS_PATH` may name one `quests.json` file, or a folder holding one
  sub-folder per region (default: data/sample, i.e. data/sample/<region>/quests.json).

Each request is answered from the region that contains the person, or the nearest.

Each region may also carry a learned ranker (`ranker.json` beside `quests.json`, or
`runs.ranker` in Postgres), written by the nightly job only when it beat the VOI
formula offline. A model that does not load or has not passed its gate is ignored
with a warning, and the API serves the VOI formula instead.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from gapquest_ml import RankerModel

from .db import database_url, get_pool

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_PATH = REPO_ROOT / "data" / "sample"


class RegionQuests(Protocol):
    """One region's served snapshot."""

    def meta(self) -> dict[str, Any]: ...
    def near(self, lat: float, lon: float, radius_km: float) -> list[dict[str, Any]]: ...
    def ranker(self) -> RankerModel | None: ...


def ranker_model(data: Mapping[str, Any] | None, source: str) -> RankerModel | None:
    """The learned ranker in `data`, or None (with a warning) if it does not load or
    has not passed its offline gate. Never raises: a bad model must not break serving."""
    if data is None:
        return None
    try:
        model = RankerModel(data)
        # Walk the trees once on a zero input, so a broken dump fails here, not mid-request.
        model.predict([0.0] * len(model.data["features"]))
    except Exception as e:  # noqa: BLE001 - any bad file means "no model"
        log.warning("ignoring learned ranker from %s: %s", source, e)
        return None
    if not model.passed_gate:
        log.warning("ignoring learned ranker from %s: it did not pass its gate", source)
        return None
    return model


class QuestStore(Protocol):
    def get(self, quest_id: str) -> dict[str, Any] | None: ...
    def pick(self, lat: float, lon: float) -> RegionQuests: ...
    def regions(self) -> list[dict[str, Any]]: ...


def _within_box(quests: list[dict[str, Any]], lat: float, lon: float, radius_km: float) -> list:
    """Quests inside a box around the point; the ranker applies the exact radius."""
    dlat = radius_km / 110.5
    dlon = radius_km / (111.3 * max(math.cos(math.radians(lat)), 0.01))
    return [q for q in quests if abs(q["lat"] - lat) <= dlat and abs(q["lon"] - lon) <= dlon]


class JsonQuestStore:
    def __init__(self, path: Path):
        path = Path(path)
        payload = json.loads(path.read_text())
        self._quests: list[dict[str, Any]] = payload.pop("quests")
        self._by_id = {q["id"]: q for q in self._quests}
        self._meta = payload
        self._ranker = self._load_ranker(path.parent / "ranker.json")

    @staticmethod
    def _load_ranker(path: Path) -> RankerModel | None:
        """Read once, with the snapshot; the folder's ranker.json if there is one."""
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as e:
            log.warning("ignoring learned ranker %s: %s", path, e)
            return None
        return ranker_model(data if isinstance(data, dict) else None, str(path))

    def ranker(self) -> RankerModel | None:
        return self._ranker

    def meta(self) -> dict[str, Any]:
        return self._meta

    def all(self) -> list[dict[str, Any]]:
        return self._quests

    def near(self, lat: float, lon: float, radius_km: float) -> list[dict[str, Any]]:
        return _within_box(self._quests, lat, lon, radius_km)

    def get(self, quest_id: str) -> dict[str, Any] | None:
        return self._by_id.get(quest_id)

    def pick(self, lat: float, lon: float) -> JsonQuestStore:
        return self

    def regions(self) -> list[dict[str, Any]]:
        return [self._meta["region"]]


def _distance_to_bbox(lat: float, lon: float, bbox: list[float]) -> float:
    """0 inside the box, else a rough distance in degrees to its edge."""
    min_lon, min_lat, max_lon, max_lat = bbox
    dlon = max(min_lon - lon, 0.0, lon - max_lon) * math.cos(math.radians(lat))
    dlat = max(min_lat - lat, 0.0, lat - max_lat)
    return math.hypot(dlon, dlat)


def _region_order(lat: float, lon: float, bbox: list[float]) -> tuple[float, float]:
    """Sort key for picking a region: the box holding the point (or the nearest box);
    where boxes overlap (Maryland's covers south-west New Jersey), the nearest centre."""
    min_lon, min_lat, max_lon, max_lat = bbox
    dlon = (lon - (min_lon + max_lon) / 2) * math.cos(math.radians(lat))
    dlat = lat - (min_lat + max_lat) / 2
    return _distance_to_bbox(lat, lon, bbox), math.hypot(dlon, dlat)


class MultiRegionStore:
    def __init__(self, stores: list[JsonQuestStore]):
        if not stores:
            raise ValueError("no regions to serve")
        self._stores = {s.meta()["region"]["slug"]: s for s in stores}

    def pick(self, lat: float, lon: float) -> JsonQuestStore:
        """The region containing the point; if none does, the nearest one."""
        return min(
            self._stores.values(),
            key=lambda s: _region_order(lat, lon, s.meta()["region"]["bbox"]),
        )

    def get(self, quest_id: str) -> dict[str, Any] | None:
        store = self._stores.get(quest_id.split(":", 1)[0])
        return store.get(quest_id) if store else None

    def meta(self) -> dict[str, Any]:
        return next(iter(self._stores.values())).meta()

    def all(self) -> list[dict[str, Any]]:
        return [q for s in self._stores.values() for q in s.all()]

    def regions(self) -> list[dict[str, Any]]:
        return [s.meta()["region"] for s in self._stores.values()]


# Quest columns, in the shape of a quests.json entry. `habitat_note` is read through
# the row's JSON, so the query also works before its migration (null then).
_QUEST_SQL = """
select id, region, species_key, scientific_name, common_name, taxon_group,
       st_y(location::geometry) as lat, st_x(location::geometry) as lon,
       gap, psi, p_find, p_detect, info_gain, effort, region_records, points,
       to_jsonb(quests) ->> 'habitat_note' as habitat_note
from public.quests
"""


class PostgresRegion:
    def __init__(self, pool: Any, meta: dict[str, Any], ranker: RankerModel | None = None):
        self._pool = pool
        self._meta = meta
        self._ranker = ranker

    def meta(self) -> dict[str, Any]:
        return self._meta

    def ranker(self) -> RankerModel | None:
        return self._ranker

    def near(self, lat: float, lon: float, radius_km: float) -> list[dict[str, Any]]:
        with self._pool.connection() as db:
            return db.execute(
                _QUEST_SQL + "where region = %(region)s and st_dwithin(location, "
                "st_setsrid(st_makepoint(%(lon)s, %(lat)s), 4326)::geography, %(metres)s)",
                {
                    "region": self._meta["region"]["slug"],
                    "lat": lat,
                    "lon": lon,
                    "metres": radius_km * 1000,
                },
            ).fetchall()


class PostgresQuestStore:
    """Quests from Supabase Postgres + PostGIS (see supabase/migrations), read live:
    every call queries the database. The API wraps it in `CachedQuestStore`."""

    def __init__(self, pool: Any):
        self._pool = pool
        # Learned rankers by run id: a run never changes, so each is read and
        # parsed once, when a region first serves that run.
        self._rankers: dict[int, RankerModel | None] = {}

    def _ranker(self, run_id: int) -> RankerModel | None:
        if run_id not in self._rankers:
            self._rankers[run_id] = self.load_ranker(run_id)
        return self._rankers[run_id]

    def load_ranker(self, run_id: int) -> RankerModel | None:
        """The run's learned ranker, read and checked now (None if it has none)."""
        with self._pool.connection() as db:
            row = db.execute("select ranker from public.runs where id = %s", (run_id,)).fetchone()
        data = row["ranker"] if row else None
        return ranker_model(data if isinstance(data, dict) else None, f"run {run_id}")

    def region_rows(self) -> list[dict[str, Any]]:
        with self._pool.connection() as db:
            return db.execute(
                """
                select r.slug, r.name, r.west, r.south, r.east, r.north,
                       u.generated_at, u.source, u.records_used, u.params, u.model, u.id as run_id
                from public.regions r join public.runs u on u.id = r.current_run
                order by r.slug
                """
            ).fetchall()

    def version(self) -> tuple[tuple[str, int], ...]:
        """The served run of each region: a cheap marker that changes when the nightly
        job loads a new snapshot (`gapquest-jobs load` moves `current_run`)."""
        with self._pool.connection() as db:
            rows = db.execute(
                "select slug, current_run from public.regions "
                "where current_run is not null order by slug"
            ).fetchall()
        return tuple((r["slug"], r["current_run"]) for r in rows)

    def region_quests(self, slug: str, run_id: int) -> list[dict[str, Any]]:
        """All of a region's quests. They must all belong to `run_id`: if a new
        snapshot was loaded in between, this raises and the caller tries later."""
        with self._pool.connection() as db:
            rows = db.execute(
                _QUEST_SQL.replace("\nfrom public.quests", ", run_id\nfrom public.quests")
                + "where region = %s",
                (slug,),
            ).fetchall()
        if any(r["run_id"] != run_id for r in rows):
            raise RuntimeError(f"{slug}: quests changed while reading run {run_id}")
        for r in rows:
            del r["run_id"]
        return rows

    @staticmethod
    def _region(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "slug": row["slug"],
            "name": row["name"],
            "bbox": [row["west"], row["south"], row["east"], row["north"]],
        }

    @classmethod
    def region_meta(cls, row: dict[str, Any]) -> dict[str, Any]:
        """A region row (from `region_rows`) in the shape of a quests.json header."""
        return {
            "region": cls._region(row),
            "generated_at": row["generated_at"].isoformat(timespec="seconds"),
            "source": row["source"],
            "records_used": row["records_used"],
            "params": row["params"],
            "model": row["model"],
            "run_id": row["run_id"],
        }

    def live_region(self, meta: dict[str, Any], ranker: RankerModel | None) -> PostgresRegion:
        return PostgresRegion(self._pool, meta, ranker)

    def regions(self) -> list[dict[str, Any]]:
        return [self._region(r) for r in self.region_rows()]

    def pick(self, lat: float, lon: float) -> PostgresRegion:
        rows = self.region_rows()
        if not rows:
            raise LookupError("no regions loaded: run `gapquest-jobs load`")
        row = min(rows, key=lambda r: _region_order(lat, lon, self._region(r)["bbox"]))
        return self.live_region(self.region_meta(row), self._ranker(row["run_id"]))

    def get(self, quest_id: str) -> dict[str, Any] | None:
        with self._pool.connection() as db:
            return db.execute(_QUEST_SQL + "where id = %s", (quest_id,)).fetchone()


class CachedRegion:
    """One region's quests held in memory: `near()` filters them with no query."""

    def __init__(
        self, meta: dict[str, Any], quests: list[dict[str, Any]], ranker: RankerModel | None
    ):
        self._meta = meta
        self._quests = quests
        self._by_id = {q["id"]: q for q in quests}
        self._ranker = ranker

    def meta(self) -> dict[str, Any]:
        return self._meta

    def ranker(self) -> RankerModel | None:
        return self._ranker

    def near(self, lat: float, lon: float, radius_km: float) -> list[dict[str, Any]]:
        return _within_box(self._quests, lat, lon, radius_km)

    def get(self, quest_id: str) -> dict[str, Any] | None:
        return self._by_id.get(quest_id)

    def __len__(self) -> int:
        return len(self._quests)


class CachedQuestStore:
    """The Postgres quests, copied into memory and served from there.

    Quests change once a night, but every request used to read them from the
    database (the region list, then a PostGIS query) through a pool of 5
    connections. Now each region's current snapshot (its quests and learned ranker)
    is read once and kept. At most every `check_seconds`, one request checks a cheap
    marker (each region's `current_run`); if it changed, only the changed regions
    are read again and the whole set is swapped at once, so a request never sees
    half a snapshot. If the check or the reload fails, the old copy keeps serving
    and the check is tried again after `retry_seconds`.

    Memory is bounded: one copy per region (two for a moment while a region is
    swapped). A region with more than `max_quests` quests is not copied; it is
    served live from PostGIS as before, with a warning.

    Per-person data is not cached: reports, events and quest holders are read live
    by their own stores on every request.
    """

    def __init__(
        self,
        source: PostgresQuestStore,
        check_seconds: float = 300.0,
        retry_seconds: float = 30.0,
        max_quests: int = 50_000,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._source = source
        self._check_seconds = check_seconds
        self._retry_seconds = retry_seconds
        self._max_quests = max_quests
        self._clock = clock
        self._lock = threading.Lock()
        # Replaced whole, never changed in place, so readers need no lock.
        self._regions: dict[str, RegionQuests] = {}
        self._version: tuple[tuple[str, int], ...] | None = None
        self._next_check = 0.0

    def invalidate(self) -> None:
        """Check the marker on the next request instead of waiting for the timer."""
        self._next_check = 0.0

    def _current(self) -> dict[str, RegionQuests]:
        if self._version is not None and self._clock() < self._next_check:
            return self._regions
        if self._version is None:
            # No copy yet: requests wait for the first one (and see its error, if any).
            with self._lock:
                if self._version is None:
                    self._refresh()
        elif self._lock.acquire(blocking=False):  # one request checks, the rest go on
            try:
                self._refresh_or_keep()
            finally:
                self._lock.release()
        return self._regions

    def _refresh_or_keep(self) -> None:
        try:
            self._refresh()
        except Exception as e:  # noqa: BLE001 - a failed check must not stop serving
            log.warning("quest cache: still serving runs %s: %s", self._version, e)
            self._next_check = self._clock() + self._retry_seconds

    def _refresh(self) -> None:
        version = self._source.version()
        if version != self._version:
            self._regions = self._load(version)
            self._version = version
        self._next_check = self._clock() + self._check_seconds

    def _load(self, version: tuple[tuple[str, int], ...]) -> dict[str, RegionQuests]:
        """The regions of `version`, reusing the copies whose run did not change."""
        rows = {r["slug"]: r for r in self._source.region_rows()}
        regions: dict[str, RegionQuests] = {}
        for slug, run_id in version:
            old = self._regions.get(slug)
            if old is not None and old.meta()["run_id"] == run_id:
                regions[slug] = old
                continue
            row = rows.get(slug)
            if row is None or row["run_id"] != run_id:
                raise RuntimeError(f"{slug}: its run changed while reading it")
            meta = PostgresQuestStore.region_meta(row)
            ranker = self._source.load_ranker(run_id)
            quests = self._source.region_quests(slug, run_id)
            if len(quests) > self._max_quests:
                log.warning(
                    "quest cache: %s has %d quests (more than %d): serving it live",
                    slug,
                    len(quests),
                    self._max_quests,
                )
                regions[slug] = self._source.live_region(meta, ranker)
            else:
                regions[slug] = CachedRegion(meta, quests, ranker)
            log.info("quest cache: %s run %s, %d quests", slug, run_id, len(quests))
        return regions

    def regions(self) -> list[dict[str, Any]]:
        return [r.meta()["region"] for r in self._current().values()]

    def pick(self, lat: float, lon: float) -> RegionQuests:
        regions = self._current()
        if not regions:
            raise LookupError("no regions loaded: run `gapquest-jobs load`")
        return min(
            regions.values(),
            key=lambda r: _region_order(lat, lon, r.meta()["region"]["bbox"]),
        )

    def get(self, quest_id: str) -> dict[str, Any] | None:
        region = self._current().get(quest_id.split(":", 1)[0])
        if region is None:
            return None
        if isinstance(region, CachedRegion):
            return region.get(quest_id)
        return self._source.get(quest_id)  # a region too big to copy: read it live


def load_store(path: Path) -> QuestStore:
    path = Path(path)
    if path.is_file():
        return JsonQuestStore(path)
    files = sorted(path.glob("*/quests.json"))
    return MultiRegionStore([JsonQuestStore(f) for f in files])


@lru_cache(maxsize=1)
def get_store() -> QuestStore:
    url = database_url()
    if url:
        source = PostgresQuestStore(get_pool(url))
        seconds = float(os.environ.get("GAPQUEST_QUEST_CACHE_SECONDS", "300"))
        if seconds <= 0:  # 0: no cache, every request queries the database
            return source
        return CachedQuestStore(source, check_seconds=seconds)
    return load_store(Path(os.environ.get("GAPQUEST_QUESTS_PATH", DEFAULT_PATH)))
