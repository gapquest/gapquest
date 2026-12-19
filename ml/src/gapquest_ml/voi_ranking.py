"""Rank quests for one person by value of information.

    value(person, quest) = P(person goes) x expected information gain

* P(present) comes from the learned model's `p_find` (see presence_from_find).
* P(detect) is the quest's per-species `p_detect` when the nightly job provides it
  (see jobs/detectability.py), else TYPICAL_DETECT. Per-person detectability
  comes later.
* Each on-site "searched, not found" report (`misses`) lowers P(present) with the
  same Bayes update the information gain assumes (`posterior_after_miss`), so a
  searched quest becomes less certain or less worth a visit, right away.
* P(person goes) falls with distance and rises for species groups they like.
* Information gain (voi.py) counts both a find and a search that finds nothing.
* Coordination (optional): `holders` gives, per quest id, how many other people
  hold the quest now. Their likely visits are applied first
  (`coordinated_info_gain`), each completing with probability
  `holder_completes`, so a quest others already chase is worth less and the crowd
  spreads over more gaps. Each quest then says how many others hold it.

Then a diversity pass: each extra quest for a species already in the list has its
value multiplied by `same_species_decay`, so one species cannot fill the top.
Every quest keeps a one-word `why` for the app: "value" when its information
gain is at least 60% of the best gain among the nearby candidates, else "taste"
for a favourite group, else "near".
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from .ranking import haversine_km
from .voi import (
    TYPICAL_DETECT,
    coordinated_info_gain,
    expected_info_gain,
    observer_detectability,
    posterior_after_miss,
    presence_from_find,
)


@dataclass(frozen=True)
class VoiWeights:
    near_km: float = 8.0  # distance at which P(go) falls to 1/e of its base
    base_go: float = 0.6  # P(go) for a quest at your doorstep
    taste_boost: float = 1.5  # P(go) multiplier for a favourite species group
    same_species_decay: float = 0.35
    p_detect: float = TYPICAL_DETECT
    # Chance that someone who started a quest (asked for directions) visits it.
    holder_completes: float = 0.5


def max_info_gain(p_detect: float) -> float:
    """Largest information gain one visit can give at this detection rate."""
    return max(expected_info_gain(i / 200, p_detect) for i in range(1, 200))


def p_go(distance_km: float, favourite: bool, w: VoiWeights) -> float:
    p = w.base_go * math.exp(-distance_km / w.near_km)
    return min(1.0, p * (w.taste_boost if favourite else 1.0))


def voi_candidates(
    quests: Iterable[Mapping[str, Any]],
    lat: float,
    lon: float,
    radius_km: float = 25.0,
    favourite_groups: Iterable[str] = (),
    weights: VoiWeights | None = None,
    holders: Mapping[str, int] | None = None,
    skill_offsets: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Every quest within `radius_km`, scored by value of information but not yet
    ordered. Adds `distance_km`, `favourite`, `p_present`, `info_gain`, `p_go`,
    `voi_value` (P(go) x gain) and `why`; with `holders`, also `holders`.
    When `skill_offsets` maps taxon groups to log-odds offsets, the cell's
    presence belief still uses population detectability while this observer's
    information gain uses `observer_detectability(p_detect, offset)`.
    Quests need `p_find`."""
    w = weights or VoiWeights()
    favs = set(favourite_groups)
    pool: list[dict[str, Any]] = []
    for q in quests:
        d = haversine_km(lat, lon, q["lat"], q["lon"])
        if d > radius_km:
            continue
        group = q.get("taxon_group")
        fav = group in favs
        p_detect = float(q.get("p_detect") or w.p_detect)
        p_present = presence_from_find(float(q["p_find"]), p_detect)
        for _ in range(int(q.get("misses") or 0)):
            p_present = posterior_after_miss(p_present, p_detect)
        p_obs = (
            observer_detectability(p_detect, float(skill_offsets.get(group, 0.0)))
            if skill_offsets
            else p_detect
        )
        if holders is None:
            gain = expected_info_gain(p_present, p_obs)
        else:
            n = int(holders.get(q["id"], 0))
            others = [(w.holder_completes, p_detect)] * n
            gain = coordinated_info_gain(p_present, p_obs, others)
        go = p_go(d, fav, w)
        pool.append(
            {
                **q,
                "distance_km": round(d, 2),
                "favourite": fav,
                "p_present": round(p_present, 4),
                "info_gain": round(gain, 4),
                "p_go": round(go, 4),
                "voi_value": go * gain,
                "why": "taste" if fav else "near",
                **({"holders": int(holders.get(q["id"], 0))} if holders is not None else {}),
            }
        )
    best_gain = max((q["info_gain"] for q in pool), default=0.0)
    for q in pool:
        if best_gain > 0 and q["info_gain"] >= 0.6 * best_gain:
            q["why"] = "value"
    return pool


def diversify(
    pool: list[dict[str, Any]], value_key: str, decay: float, limit: int
) -> list[dict[str, Any]]:
    """Greedy diversity: each extra quest for a species already picked is worth
    `decay` times less. `value_key` must hold a value >= 0. Sets `score`."""
    pool = list(pool)
    picked: list[dict[str, Any]] = []
    seen: Counter[int] = Counter()
    while pool and len(picked) < limit:
        best = max(
            range(len(pool)),
            key=lambda i: pool[i][value_key] * decay ** seen[pool[i]["species_key"]],
        )
        q = pool.pop(best)
        q["score"] = round(q[value_key] * decay ** seen[q["species_key"]], 5)
        seen[q["species_key"]] += 1
        picked.append(q)
    return picked


def rank_quests_voi(
    quests: Iterable[Mapping[str, Any]],
    lat: float,
    lon: float,
    radius_km: float = 25.0,
    favourite_groups: Iterable[str] = (),
    weights: VoiWeights | None = None,
    limit: int = 50,
    holders: Mapping[str, int] | None = None,
    skill_offsets: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Best `limit` quests within `radius_km` by value of information. Quests need
    `p_find`. Adds `distance_km`, `p_present`, `info_gain`, `p_go`, `score`, `why`
    (and `holders` when coordinating: see the module notes)."""
    w = weights or VoiWeights()
    pool = voi_candidates(quests, lat, lon, radius_km, favourite_groups, w, holders, skill_offsets)
    picked = diversify(pool, "voi_value", w.same_species_decay, limit)
    for q in picked:  # keep the response as it was
        q.pop("voi_value")
        q.pop("favourite")
    return picked
