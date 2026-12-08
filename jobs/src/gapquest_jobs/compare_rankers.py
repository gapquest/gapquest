"""Compare quest rankers on a past year: weighted (gap score), VOI with one fixed
detectability of 0.5 (`voi_fixed`), and VOI with per-species detectability (`voi`).

Set-up, with nothing from the test year used to build the quests:

1. Score gaps from records before year Y and predict `p_find` with a model
   trained on year Y-1 (as `predict.py` does every night), and estimate each
   species' detectability from years before Y (`detectability.py`).
2. Build each ranker's quest pool the way the nightly job would: the weighted
   pool by gap score, the VOI pools by information gain.
3. Place simulated users at the centres of cells that people revisited in Y
   (at least `min_effort` records), and rank each pool for them.
4. Score each user's top `k` with what happened in Y.

Metrics per top-k list, averaged over users:

* `hit_rate`: share of quests in revisited cells whose species was recorded
  there in Y (the "found" outcome; a direct check of the probabilities).
* `mean_p_find`: the model's average chance of a find for those same quests,
  to check calibration against `hit_rate`.
* `realized_bits`: for quests in revisited cells, what the actual outcome taught
  under the shared belief: a find removes all uncertainty (H(pi) bits), a miss
  removes H(pi) - H(pi after a miss). The shared belief is the learned `p_find`
  with per-species detectability, which predicts re-finds far better than a fixed
  0.5 (see `detectability.py`); `realized_bits_per_user_fixed_belief` repeats the
  sum under the old 0.5 for transparency.
* `realized_bits_per_user`: the same, summed over each person's list and
  averaged over people: how much one person's list taught in total.
* `predicted_bits`: expected information gain per visit, under the same shared
  belief, so all lists are judged alike.
* `unique_species`: distinct species in the list (variety for the person).
* `share_birds`, `share_plants`: taxonomic balance of the lists.
* `mean_distance_km`: how far the person must go.

With a trained ranker model (`ranker.py`), a `learned` arm re-orders the VOI pool
with the learned ranker and is scored the same way; `learned_vs_voi` then holds the
paired difference in realized bits per user with a 95% bootstrap interval (users
resampled), which the ranker promotion gate reads.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import polars as pl
from gapquest_ml import RankerModel, rank_quests, rank_quests_learned, rank_quests_voi
from gapquest_ml.voi import (
    TYPICAL_DETECT,
    binary_entropy,
    expected_info_gain,
    posterior_after_miss,
    presence_from_find,
)

from .detectability import add_detectability
from .evaluate import label_pairs
from .gaps import GapParams, score_gaps
from .grid import add_cells, cell_centroids
from .predict import predict_p_find
from .quests import build_quests
from .regions import Region


def realized_bits(p_find: float, found: int, p_detect: float = TYPICAL_DETECT) -> float:
    """Entropy removed by the actual outcome of one visit, under the model's belief."""
    pi = presence_from_find(p_find, p_detect)
    if found:
        return binary_entropy(pi)
    return binary_entropy(pi) - binary_entropy(posterior_after_miss(pi, p_detect))


@dataclass(frozen=True)
class CompareConfig:
    test_year: int
    k: int = 10
    radius_km: float = 25.0
    min_effort: int = 5
    users: int = 300
    min_gap: float = 0.15  # the weighted pool's cut-off, as in the nightly job
    seed: int = 7


ARMS = ("weighted", "voi_fixed", "voi")


@dataclass
class YearSetup:
    """Everything one test year shares between the rankers: the quest pools (with the
    shared belief and the year's outcome joined on) and the simulated users."""

    test_year: int
    pools: dict[str, pl.DataFrame]
    users: list[tuple[float, float]]


def prepare_year(
    records: pl.DataFrame,
    region: Region,
    cfg: CompareConfig,
    arms: tuple[str, ...] = ARMS,
) -> YearSetup:
    """Steps 1-3 of the set-up above for `cfg.test_year`, building only `arms`."""
    lat0 = region.center[0]
    params = GapParams()
    before = records.filter(pl.col("year") < cfg.test_year)
    test = records.filter(pl.col("year") == cfg.test_year)

    gaps = predict_p_find(score_gaps(before, lat0, params), before, lat0, params)
    if gaps["p_find"].null_count() == gaps.height:
        raise ValueError("the learned model could not be trained on this history")
    gaps, _ = add_detectability(gaps, before, lat0)
    outcome = label_pairs(gaps, test, lat0, params.cell_km).select(
        "species_key", "cx", "cy", "label", "holdout_effort"
    )

    builders = {
        "weighted": lambda: build_quests(
            gaps.drop("p_find", "p_detect"), before, region, min_gap=cfg.min_gap
        ),
        "voi_fixed": lambda: build_quests(gaps.drop("p_detect"), before, region),
        "voi": lambda: build_quests(gaps, before, region),
    }
    belief = gaps.select(
        "species_key", "cx", "cy", "p_find", pl.col("p_detect").alias("belief_detect")
    )
    pools = {}
    for name in arms:
        # One shared belief for scoring every list: the learned p_find of each pair
        # and its species' detectability. Each pool keeps the p_detect its ranker uses
        # (none for weighted, 0.5 for voi_fixed, per species for voi).
        pools[name] = (
            builders[name]()
            .drop("p_find", "info_gain")
            .with_columns(
                pl.col("id").str.split(":").list.get(1).cast(pl.Int32).alias("cx"),
                pl.col("id").str.split(":").list.get(2).cast(pl.Int32).alias("cy"),
            )
            .join(belief, on=["species_key", "cx", "cy"])
            .join(outcome, on=["species_key", "cx", "cy"], how="left")
        )

    looked = cell_centroids(
        add_cells(test.select("lat", "lon"), lat0, params.cell_km)
        .group_by("cx", "cy")
        .len()
        .filter(pl.col("len") >= cfg.min_effort)
        .sort("cx", "cy")
        .select("cx", "cy"),
        lat0,
        params.cell_km,
    )
    cells = list(looked.select("lat", "lon").iter_rows())
    users = random.Random(cfg.seed).sample(cells, min(cfg.users, len(cells)))
    return YearSetup(cfg.test_year, pools, users)


def paired_bootstrap(
    diffs: list[float], resamples: int = 1000, seed: int = 7
) -> tuple[float, float, float]:
    """Mean of paired per-user differences and its 95% percentile interval
    (users resampled with replacement)."""
    d = np.asarray(diffs, dtype=float)
    if d.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(resamples, d.size))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(low), float(high)


def compare_rankers(
    records: pl.DataFrame,
    region: Region,
    cfg: CompareConfig,
    model: RankerModel | None = None,
    setup: YearSetup | None = None,
    arms: tuple[str, ...] = ARMS,
    bootstrap: int = 1000,
) -> dict:
    """Score each ranker's top `k` on `cfg.test_year`. With `model`, adds a `learned`
    arm (the learned ranker over the VOI pool) and `learned_vs_voi`: the paired
    difference in realized bits per user, with a 95% bootstrap interval."""
    if model is not None and "voi" not in arms:
        arms = (*arms, "voi")
    setup = setup or prepare_year(records, region, cfg, arms)
    pools, users = setup.pools, setup.users

    rankers: dict[str, tuple[Callable, str]] = {
        "weighted": (rank_quests, "weighted"),
        "voi_fixed": (rank_quests_voi, "voi_fixed"),
        "voi": (rank_quests_voi, "voi"),
    }
    rankers = {a: rankers[a] for a in arms}
    if model is not None:
        rankers["learned"] = (partial(rank_quests_learned, model=model), "voi")
    results = {}
    per_user: dict[str, dict[int, float]] = {}
    for name, (rank, pool_name) in rankers.items():
        pool = pools[pool_name].to_dicts()
        rows = []
        per_user[name] = {}
        for u, (lat, lon) in enumerate(users):
            top = rank(pool, lat, lon, radius_km=cfg.radius_km, limit=cfg.k)
            if not top:
                continue
            seen = [q for q in top if (q["holdout_effort"] or 0) >= cfg.min_effort]
            realized = sum(realized_bits(q["p_find"], q["label"], q["belief_detect"]) for q in seen)
            per_user[name][u] = realized
            rows.append(
                {
                    "hits": sum(q["label"] for q in seen),
                    "seen": len(seen),
                    "p_find_seen": sum(q["p_find"] for q in seen),
                    "realized": realized,
                    "realized_fixed": sum(realized_bits(q["p_find"], q["label"]) for q in seen),
                    "bits": sum(
                        expected_info_gain(
                            presence_from_find(q["p_find"], q["belief_detect"]),
                            q["belief_detect"],
                        )
                        for q in top
                    )
                    / len(top),
                    "species": len({q["species_key"] for q in top}),
                    "birds": sum(q["taxon_group"] == "Birds" for q in top) / len(top),
                    "plants": sum(q["taxon_group"] == "Plants" for q in top) / len(top),
                    "distance": sum(q["distance_km"] for q in top) / len(top),
                }
            )
        n = len(rows)
        seen = sum(r["seen"] for r in rows)
        results[name] = {
            "users_with_quests": n,
            "quests_in_revisited_cells": seen,
            "hit_rate": sum(r["hits"] for r in rows) / seen if seen else float("nan"),
            "mean_p_find": sum(r["p_find_seen"] for r in rows) / seen if seen else float("nan"),
            "realized_bits": sum(r["realized"] for r in rows) / seen if seen else float("nan"),
            "realized_bits_per_user": sum(r["realized"] for r in rows) / n if n else float("nan"),
            "realized_bits_per_user_fixed_belief": (
                sum(r["realized_fixed"] for r in rows) / n if n else float("nan")
            ),
            "predicted_bits": sum(r["bits"] for r in rows) / n if n else float("nan"),
            "unique_species": sum(r["species"] for r in rows) / n if n else float("nan"),
            "share_birds": sum(r["birds"] for r in rows) / n if n else float("nan"),
            "share_plants": sum(r["plants"] for r in rows) / n if n else float("nan"),
            "mean_distance_km": sum(r["distance"] for r in rows) / n if n else float("nan"),
        }

    report = {
        "region": region.slug,
        "test_year": cfg.test_year,
        "k": cfg.k,
        "radius_km": cfg.radius_km,
        "users": len(users),
        "pool_sizes": {name: pool.height for name, pool in pools.items()},
        "rankers": results,
    }
    if model is not None:
        # Both arms rank the same candidates, so the same users have lists; pair them.
        a, b = per_user["learned"], per_user["voi"]
        both = sorted(a.keys() & b.keys())
        diff, low, high = paired_bootstrap([a[u] - b[u] for u in both], bootstrap, cfg.seed)
        learned, voi = results["learned"], results["voi"]
        report["learned_vs_voi"] = {
            "users": len(both),
            "bits_per_user_difference": diff,
            "ci95": [low, high],
            "bootstrap": bootstrap,
            "hit_rate_difference": learned["hit_rate"] - voi["hit_rate"],
            "km_difference": learned["mean_distance_km"] - voi["mean_distance_km"],
        }
    return report


def format_comparison(report: dict) -> str:
    lines = [
        f"Ranker comparison, {report['region']}, test year {report['test_year']}, "
        f"top {report['k']} for {report['users']} simulated users",
        f"{'ranker':<10}{'seen':>6}{'hit rate':>10}{'p_find':>8}{'bits':>7}{'bits/user':>11}"
        f"{'expected':>10}"
        f"{'species':>9}{'km':>7}",
    ]
    for name, r in report["rankers"].items():
        lines.append(
            f"{name:<10}{r['quests_in_revisited_cells']:>6}{r['hit_rate']:>10.3f}"
            f"{r['mean_p_find']:>8.3f}{r['realized_bits']:>7.3f}{r['realized_bits_per_user']:>11.3f}"
            f"{r['predicted_bits']:>10.3f}"
            f"{r['unique_species']:>9.1f}{r['mean_distance_km']:>7.1f}"
        )
    if "learned_vs_voi" in report:
        c = report["learned_vs_voi"]
        lines.append(
            f"learned - voi: {c['bits_per_user_difference']:+.3f} bits per user "
            f"(95% interval {c['ci95'][0]:+.3f} to {c['ci95'][1]:+.3f}, {c['users']} users), "
            f"hit rate {c['hit_rate_difference']:+.3f}, km {c['km_difference']:+.1f}"
        )
    return "\n".join(lines)
