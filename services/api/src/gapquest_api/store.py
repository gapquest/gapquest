"""Where quests come from.

`JsonQuestStore` reads the `quests.json` file written by the nightly job. It keeps
the first slice runnable with zero infrastructure. A `PostgresQuestStore` backed
by Supabase/PostGIS (see supabase/migrations) will implement the same methods.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_PATH = REPO_ROOT / "data" / "sample" / "us-nj" / "quests.json"


class QuestStore(Protocol):
    def meta(self) -> dict[str, Any]: ...
    def all(self) -> list[dict[str, Any]]: ...
    def get(self, quest_id: str) -> dict[str, Any] | None: ...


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


@lru_cache(maxsize=1)
def get_store() -> QuestStore:
    return JsonQuestStore(Path(os.environ.get("GAPQUEST_QUESTS_PATH", DEFAULT_PATH)))
