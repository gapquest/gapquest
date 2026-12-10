"""Team-draft interleaving: compare two rankers inside one list.

Instead of showing half the people ranker A and the other half ranker B, every
list mixes both. Each round, the ranker with fewer picks so far (a coin flip
when they are level) adds its best quest that is not in the list yet. Every
quest remembers which ranker picked it (its `team`), and what people then do
with it (open, start, found, not found) is credited to that ranker.

Each person compares both rankers in every list, so far fewer people are needed
than for an A/B split. See Radlinski, Kurup and Joachims (2008), "How does
clickthrough data reflect retrieval quality?".
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any


def team_draft(
    lists: Mapping[str, Sequence[Mapping[str, Any]]],
    limit: int,
    rng: random.Random,
    key: str = "id",
) -> list[dict[str, Any]]:
    """Interleave exactly two ranked lists (name -> list). Returns up to `limit`
    items, each a copy of the picking ranker's item with `team` set to its name."""
    if len(lists) != 2:
        raise ValueError("team-draft interleaving needs exactly two rankers")
    names = list(lists)
    pos = dict.fromkeys(names, 0)
    picks = dict.fromkeys(names, 0)
    seen: set[Any] = set()
    out: list[dict[str, Any]] = []

    def next_free(name: str) -> int | None:
        items = lists[name]
        while pos[name] < len(items) and items[pos[name]][key] in seen:
            pos[name] += 1
        return pos[name] if pos[name] < len(items) else None

    while len(out) < limit:
        free = {n: next_free(n) for n in names}
        left = [n for n in names if free[n] is not None]
        if not left:
            break
        a, b = names
        if len(left) == 1:
            team = left[0]
        elif picks[a] != picks[b]:
            team = a if picks[a] < picks[b] else b
        else:
            team = a if rng.random() < 0.5 else b
        item = lists[team][free[team]]
        seen.add(item[key])
        picks[team] += 1
        out.append({**item, "team": team})
    return out
