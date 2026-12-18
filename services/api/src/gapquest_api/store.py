"""Where quests come from.

Two backends with the same methods:

* `PostgresQuestStore` (when `DATABASE_URL` is set): quests in Supabase Postgres +
  PostGIS, loaded by `gapquest-jobs load`. Nearby quests come from a spatial index.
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
from collections.abc import Mapping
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
    """Quests from Supabase Postgres + PostGIS (see supabase/migrations)."""

    def __init__(self, pool: Any):
        self._pool = pool
        # Learned rankers by run id: a run never changes, so each is read and
        # parsed once, when a region first serves that run.
        self._rankers: dict[int, RankerModel | None] = {}

    def _ranker(self, run_id: int) -> RankerModel | None:
        if run_id not in self._rankers:
            with self._pool.connection() as db:
                row = db.execute(
                    "select ranker from public.runs where id = %s", (run_id,)
                ).fetchone()
            data = row["ranker"] if row else None
            self._rankers[run_id] = ranker_model(
                data if isinstance(data, dict) else None, f"run {run_id}"
            )
        return self._rankers[run_id]

    def _region_rows(self) -> list[dict[str, Any]]:
        with self._pool.connection() as db:
            return db.execute(
                """
                select r.slug, r.name, r.west, r.south, r.east, r.north,
                       u.generated_at, u.source, u.records_used, u.params, u.model, u.id as run_id
                from public.regions r join public.runs u on u.id = r.current_run
                order by r.slug
                """
            ).fetchall()

    @staticmethod
    def _region(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "slug": row["slug"],
            "name": row["name"],
            "bbox": [row["west"], row["south"], row["east"], row["north"]],
        }

    def regions(self) -> list[dict[str, Any]]:
        return [self._region(r) for r in self._region_rows()]

    def pick(self, lat: float, lon: float) -> PostgresRegion:
        rows = self._region_rows()
        if not rows:
            raise LookupError("no regions loaded: run `gapquest-jobs load`")
        row = min(rows, key=lambda r: _region_order(lat, lon, self._region(r)["bbox"]))
        meta = {
            "region": self._region(row),
            "generated_at": row["generated_at"].isoformat(timespec="seconds"),
            "source": row["source"],
            "records_used": row["records_used"],
            "params": row["params"],
            "model": row["model"],
            "run_id": row["run_id"],
        }
        return PostgresRegion(self._pool, meta, self._ranker(row["run_id"]))

    def get(self, quest_id: str) -> dict[str, Any] | None:
        with self._pool.connection() as db:
            return db.execute(_QUEST_SQL + "where id = %s", (quest_id,)).fetchone()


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
        return PostgresQuestStore(get_pool(url))
    return load_store(Path(os.environ.get("GAPQUEST_QUESTS_PATH", DEFAULT_PATH)))
