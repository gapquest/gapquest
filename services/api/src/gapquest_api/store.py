"""Where quests come from.

`JsonQuestStore` reads one region's `quests.json`, written by the nightly job.
`MultiRegionStore` holds several regions and answers each request from the region
that contains the person (or the nearest one). This keeps the first slice runnable
with zero infrastructure. A `PostgresQuestStore` backed by Supabase/PostGIS (see
supabase/migrations) will implement the same methods.

`GAPQUEST_QUESTS_PATH` may name one `quests.json` file, or a folder holding one
sub-folder per region (default: data/sample, i.e. data/sample/<region>/quests.json).
"""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_PATH = REPO_ROOT / "data" / "sample"


class QuestStore(Protocol):
    def meta(self) -> dict[str, Any]: ...
    def all(self) -> list[dict[str, Any]]: ...
    def get(self, quest_id: str) -> dict[str, Any] | None: ...
    def pick(self, lat: float, lon: float) -> QuestStore: ...
    def regions(self) -> list[dict[str, Any]]: ...


class JsonQuestStore:
    def __init__(self, path: Path):
        payload = json.loads(Path(path).read_text())
        self._quests: list[dict[str, Any]] = payload.pop("quests")
        self._by_id = {q["id"]: q for q in self._quests}
        self._meta = payload

    def meta(self) -> dict[str, Any]:
        return self._meta

    def all(self) -> list[dict[str, Any]]:
        return self._quests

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


class MultiRegionStore:
    def __init__(self, stores: list[JsonQuestStore]):
        if not stores:
            raise ValueError("no regions to serve")
        self._stores = {s.meta()["region"]["slug"]: s for s in stores}

    def pick(self, lat: float, lon: float) -> JsonQuestStore:
        """The region containing the point; if none does, the nearest one."""
        return min(
            self._stores.values(),
            key=lambda s: _distance_to_bbox(lat, lon, s.meta()["region"]["bbox"]),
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


def load_store(path: Path) -> QuestStore:
    path = Path(path)
    if path.is_file():
        return JsonQuestStore(path)
    files = sorted(path.glob("*/quests.json"))
    return MultiRegionStore([JsonQuestStore(f) for f in files])


@lru_cache(maxsize=1)
def get_store() -> QuestStore:
    return load_store(Path(os.environ.get("GAPQUEST_QUESTS_PATH", DEFAULT_PATH)))
