"""Rank quests for one person.

Version 1 is a transparent weighted score so that every ranking can be explained
in one sentence ("high scientific value, 3 km away, a bird you like"). It also
produces the features a learned ranker will use: once we log which quests people
open and complete, a LightGBM LambdaRank model replaces `score` while keeping the
same inputs and output, and MLflow tracks each model against this baseline.

    score = w_value * gap
          + w_near  * exp(-distance_km / near_km)
          + w_taste * [taxon_group in person's favourite groups]
          + w_rare  * rarity
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

EARTH_RADIUS_KM = 6371.0088


@dataclass(frozen=True)
class RankWeights:
    value: float = 0.55
    near: float = 0.30
    taste: float = 0.10
    rare: float = 0.05
    near_km: float = 8.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def rarity(region_records: int | None) -> float:
    """1.0 for a species with a handful of records, toward 0 for very common ones."""
    if not region_records:
        return 0.0
    return 1.0 / (1.0 + math.log10(max(region_records, 1)))


def rank_quests(
    quests: Iterable[Mapping[str, Any]],
    lat: float,
    lon: float,
    radius_km: float = 25.0,
    favourite_groups: Iterable[str] = (),
    weights: RankWeights | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return the best `limit` quests within `radius_km`, each with `distance_km`,
    `score` and `why` (the largest score component, for the UI)."""
    w = weights or RankWeights()
    favs = set(favourite_groups)
    ranked: list[dict[str, Any]] = []
    for q in quests:
        d = haversine_km(lat, lon, q["lat"], q["lon"])
        if d > radius_km:
            continue
        parts = {
            "value": w.value * float(q.get("gap", 0.0)),
            "near": w.near * math.exp(-d / w.near_km),
            "taste": w.taste * (1.0 if q.get("taxon_group") in favs else 0.0),
            "rare": w.rare * rarity(q.get("region_records")),
        }
        ranked.append(
            {
                **q,
                "distance_km": round(d, 2),
                "score": round(sum(parts.values()), 4),
                "why": max(parts, key=parts.get),
            }
        )
    ranked.sort(key=lambda r: r["score"], reverse=True)
    return ranked[:limit]
