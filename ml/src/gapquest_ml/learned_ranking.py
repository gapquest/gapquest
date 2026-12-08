"""Learned ranker: a LightGBM LambdaRank model re-orders the VOI candidates.

The value-of-information ranker (`voi_ranking.py`) is a formula: P(go) x expected
information gain. The learned ranker keeps its candidates and their `why`, and
learns the order from outcomes instead: it is trained (in `jobs/ranker.py`) to put
first the quests whose visits taught the most. It replaces the VOI order only when
it beats it on the offline test and the result is logged in MLflow; otherwise the
API keeps using the formula.

This module is the shared contract between training and serving:

* `FEATURES` and `features(q)`: the model's inputs, computed the same way in both.
* `RankerModel`: the saved model. It is LightGBM's own JSON dump, evaluated here in
  plain Python, so the API does not need LightGBM installed.
* `rank_quests_learned`: VOI candidates -> model score -> the same diversity pass.

Model file (`ranker.json` beside `quests.json`, and `runs.ranker` in Supabase):

    {
      "format": "gapquest-ranker/1",
      "features": [... FEATURES at training time ...],
      "lightgbm": { ... Booster.dump_model() ... },
      "trained": { "region": ..., "label_year": ..., "queries": ..., ... },
      "gate": { "passed": true, ... }
    }
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .voi_ranking import VoiWeights, diversify, voi_candidates

FORMAT = "gapquest-ranker/1"

# The model re-orders the formula's best CANDIDATES quests for a person (by VOI
# value). Training uses the same cut, so the model never scores quests unlike the
# ones it learned from.
CANDIDATES = 100

# One-hot taxon groups (others are all zero). Fixed list, so features never move.
GROUPS = ("Birds", "Plants", "Insects", "Mammals", "Fungi")

FEATURES: tuple[str, ...] = (
    "p_find",  # learned chance one visit records the species
    "p_detect",  # chance a visit records it if it is there
    "p_present",  # chance it lives in the cell, after any misses
    "info_gain",  # expected bits from one visit
    "voi_value",  # the formula's own value, P(go) x gain
    "p_go",  # the formula's chance the person goes
    "log_distance_km",
    "gap",
    "psi",
    "log_effort",  # past recording effort in the cell
    "log_region_records",  # how common the species is in the region
    "misses",  # on-site "searched, not found" reports
    "favourite",  # 1 if in the person's favourite groups
    *(f"group_{g.lower()}" for g in GROUPS),
)


def _f(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(x) else x


def features(q: Mapping[str, Any]) -> list[float]:
    """Model inputs for one candidate from `voi_candidates` (in `FEATURES` order)."""
    group = q.get("taxon_group")
    return [
        _f(q.get("p_find")),
        _f(q.get("p_detect"), 0.5),
        _f(q.get("p_present")),
        _f(q.get("info_gain")),
        _f(q.get("voi_value")),
        _f(q.get("p_go")),
        math.log1p(_f(q.get("distance_km"))),
        _f(q.get("gap")),
        _f(q.get("psi")),
        math.log1p(_f(q.get("effort"))),
        math.log1p(_f(q.get("region_records"))),
        _f(q.get("misses")),
        1.0 if q.get("favourite") else 0.0,
        *(1.0 if group == g else 0.0 for g in GROUPS),
    ]


class RankerModel:
    """A LightGBM model from `Booster.dump_model()`, evaluated without LightGBM.

    Supports numerical splits (`decision_type` "<="), which is all the ranker uses
    (taxon groups are one-hot, not categorical)."""

    def __init__(self, data: Mapping[str, Any]):
        if data.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file")
        if tuple(data["features"]) != FEATURES:
            raise ValueError("model was trained on different features")
        try:
            self.trees = [t["tree_structure"] for t in data["lightgbm"]["tree_info"]]
        except (KeyError, TypeError) as e:
            raise ValueError("model file has no LightGBM trees") from e
        self.data = dict(data)

    @property
    def passed_gate(self) -> bool:
        return bool(self.data.get("gate", {}).get("passed"))

    @staticmethod
    def _leaf(node: Mapping[str, Any], x: Sequence[float]) -> float:
        while "leaf_value" not in node:
            if node.get("decision_type", "<=") != "<=":
                raise ValueError(f"unsupported split {node.get('decision_type')}")
            v = x[node["split_feature"]]
            missing = node.get("missing_type", "None")
            if math.isnan(v):
                if missing in ("NaN", "Zero"):
                    go_left = node["default_left"]
                else:
                    v = 0.0  # LightGBM reads NaN as 0 when no missing values were seen
                    go_left = v <= node["threshold"]
            elif missing == "Zero" and v == 0.0:
                go_left = node["default_left"]
            else:
                go_left = v <= node["threshold"]
            node = node["left_child"] if go_left else node["right_child"]
        return float(node["leaf_value"])

    def predict(self, x: Sequence[float]) -> float:
        """Raw ranking score (higher = better) for one feature vector."""
        return sum(self._leaf(t, x) for t in self.trees)


def rank_quests_learned(
    quests: Iterable[Mapping[str, Any]],
    lat: float,
    lon: float,
    model: RankerModel,
    radius_km: float = 25.0,
    favourite_groups: Iterable[str] = (),
    weights: VoiWeights | None = None,
    limit: int = 50,
    candidates: int = CANDIDATES,
) -> list[dict[str, Any]]:
    """Best `limit` quests by the learned model, with the VOI ranker's candidates
    (its best `candidates` by VOI value, as in training), `why` labels and diversity
    pass. Raw scores become positive with exp(), so the same multiplicative species
    decay applies."""
    w = weights or VoiWeights()
    pool = voi_candidates(quests, lat, lon, radius_km, favourite_groups, w)
    pool.sort(key=lambda q: (-q["voi_value"], q["id"]))
    pool = pool[:candidates]
    if not pool:
        return []
    raw = [model.predict(features(q)) for q in pool]
    top = max(raw)
    for q, s in zip(pool, raw, strict=True):
        q["_learned"] = math.exp(s - top)  # in (0, 1]; same order as the raw score
    picked = diversify(pool, "_learned", w.same_species_decay, limit)
    for q in picked:
        q.pop("_learned")
        q.pop("voi_value")
        q.pop("favourite")
    return picked
