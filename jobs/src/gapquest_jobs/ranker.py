"""Train and test the learned quest ranker (LightGBM LambdaRank).

The VOI ranker orders quests by a formula: P(go) x expected information gain. The
learned ranker (`gapquest_ml.learned_ranking`) re-orders the same candidates with a
model trained on what past visits actually taught.

Training data for label year Y, built exactly like the ranker comparison
(`compare_rankers.py`), so nothing from after Y is used:

1. Quests from records before Y (learned `p_find`, per-species `p_detect`, the VOI
   pool the nightly job would publish).
2. Simulated users at the centres of cells people revisited in Y. Each user is one
   query: the VOI candidates within reach, best `candidates` by VOI value.
3. Only candidates in revisited cells have a known outcome, so only they become
   training rows. Relevance is what the visit taught under the shared belief
   (`realized_bits`), cut into grades 0-4 at the quintiles of that year's rows
   (`GRADE_QUANTILES`), so each grade holds about a fifth of the rows.
   A variant (`unvisited="zero"`) keeps every candidate and gives those in cells
   nobody revisited grade 0, as the comparison counts them: they taught nothing.

The offline test for year Y trains on label year Y-1 and adds a `learned` arm to
the ranker comparison on Y. The ranker promotion gate (`ranker_gate`) passes only
if the 95% interval of (learned - VOI) realized bits per user is above zero. VOI is
what the API falls back to, so it is the required baseline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from gapquest_ml import FEATURES, RankerModel, features
from gapquest_ml.learned_ranking import CANDIDATES, FORMAT
from gapquest_ml.voi_ranking import voi_candidates

from .compare_rankers import CompareConfig, YearSetup, compare_rankers, prepare_year, realized_bits
from .promotion import GateResult
from .regions import Region

log = logging.getLogger(__name__)

# Realized bits -> grade 0..4, cut at these quantiles of the training year's rows.
# Fixed cut-points in bits do not work: a miss of an easy-to-detect species teaches
# 0.3-0.45 bits and a find 0.55-0.7, so most rows would share one grade. Quantiles
# come from the training year only, never the test year.
GRADE_QUANTILES = (0.2, 0.4, 0.6, 0.8)
# Small, deterministic LambdaRank model. Chosen up front, not tuned on test years.
PARAMS: dict[str, Any] = {
    "objective": "lambdarank",
    "num_leaves": 15,
    "min_data_in_leaf": 20,
    "learning_rate": 0.05,
    "feature_fraction": 0.9,
    "lambda_l2": 1.0,
    "deterministic": True,
    "force_row_wise": True,
    "seed": 7,
    "num_threads": 1,
    "verbose": -1,
}
ROUNDS = 200
MIN_QUERIES = 10  # fewer usable queries than this: too little to train on


@dataclass
class Queries:
    """Training rows for one label year, grouped by simulated user (query)."""

    region: str
    label_year: int
    x: np.ndarray  # rows x FEATURES
    grades: np.ndarray  # int 0..4
    groups: list[int]  # rows per query, in order
    bits: np.ndarray  # realized bits behind each grade
    labels: np.ndarray  # 1 if the species was recorded in the cell that year
    holdout_effort: np.ndarray  # records in the cell that year
    users: int  # simulated users before dropping unusable queries
    dropped: int = 0  # queries dropped (fewer than 2 rows or one grade)
    candidates: int = CANDIDATES
    cuts: tuple[float, ...] = ()  # realized-bits cut-points between grades
    unvisited: str = "drop"  # "drop": revisited cells only; "zero": others are grade 0

    @property
    def rows(self) -> int:
        return int(self.grades.size)

    @property
    def queries(self) -> int:
        return len(self.groups)


def grade_cuts(bits: np.ndarray, quantiles: tuple[float, ...] = GRADE_QUANTILES) -> tuple:
    """Cut-points between grades: quantiles of the training rows' realized bits."""
    if bits.size == 0:
        return ()
    return tuple(float(c) for c in np.quantile(bits, quantiles))


def grades_for(bits: np.ndarray, cuts: tuple[float, ...]) -> np.ndarray:
    """Grade 0..len(cuts) for each value: the number of cut-points at or below it."""
    return np.searchsorted(np.asarray(cuts, dtype=float), bits, side="right").astype(int)


def build_queries(
    records: pl.DataFrame,
    region: Region,
    label_year: int,
    cfg: CompareConfig | None = None,
    candidates: int = CANDIDATES,
    setup: YearSetup | None = None,
    unvisited: str = "drop",
) -> Queries:
    """Learning-to-rank data for `label_year` (history = records before it).

    `unvisited="drop"` (default): only candidates in revisited cells are rows.
    `unvisited="zero"` (variant): every candidate is a row; those in cells nobody
    revisited taught nothing in the simulation, so they get grade 0 and the visited
    ones grades 1-4 (quartiles of their realized bits)."""
    if unvisited not in ("drop", "zero"):
        raise ValueError(f"unvisited must be 'drop' or 'zero', not {unvisited!r}")
    cfg = cfg or CompareConfig(test_year=label_year)
    if cfg.test_year != label_year:
        cfg = CompareConfig(**{**cfg.__dict__, "test_year": label_year})
    setup = setup or prepare_year(records, region, cfg, ("voi",))
    pool = setup.pools["voi"].to_dicts()

    queries = []  # (rows, realized bits) per user with at least one labelled row
    for lat, lon in setup.users:
        cands = voi_candidates(pool, lat, lon, cfg.radius_km)
        cands.sort(key=lambda q: (-q["voi_value"], q["id"]))
        rows = cands[:candidates]
        visited = [(q["holdout_effort"] or 0) >= cfg.min_effort for q in rows]
        if unvisited == "drop":
            rows = [q for q, v in zip(rows, visited, strict=True) if v]
            visited = [True] * len(rows)
        b = [
            realized_bits(q["p_find"], q["label"], q["belief_detect"]) if v else 0.0
            for q, v in zip(rows, visited, strict=True)
        ]
        queries.append((rows, np.asarray(b, dtype=float), np.asarray(visited, dtype=bool)))
    seen = [b[v] for _, b, v in queries]
    quantiles = GRADE_QUANTILES if unvisited == "drop" else (0.25, 0.5, 0.75)
    cuts = grade_cuts(np.concatenate(seen) if seen else np.empty(0), quantiles)

    xs: list[list[float]] = []
    grades: list[int] = []
    bits: list[float] = []
    labels: list[int] = []
    effort: list[int] = []
    groups: list[int] = []
    dropped = 0
    for rows, b, v in queries:
        g = grades_for(b, cuts) if unvisited == "drop" else np.where(v, 1 + grades_for(b, cuts), 0)
        if len(rows) < 2 or len(set(g.tolist())) < 2:
            dropped += 1
            continue
        xs += [features(q) for q in rows]
        grades += g.tolist()
        bits += b.tolist()
        labels += [int(q["label"] or 0) for q in rows]
        effort += [int(q["holdout_effort"] or 0) for q in rows]
        groups.append(len(rows))
    return Queries(
        region=region.slug,
        label_year=label_year,
        x=np.asarray(xs, dtype=float).reshape(-1, len(FEATURES)),
        grades=np.asarray(grades, dtype=int),
        groups=groups,
        bits=np.asarray(bits, dtype=float),
        labels=np.asarray(labels, dtype=int),
        holdout_effort=np.asarray(effort, dtype=int),
        users=len(setup.users),
        dropped=dropped,
        candidates=candidates,
        cuts=cuts,
        unvisited=unvisited,
    )


def fit_booster(queries: Queries, params: dict | None = None, rounds: int = ROUNDS) -> lgb.Booster:
    if queries.queries < MIN_QUERIES:
        raise ValueError(
            f"only {queries.queries} usable queries for {queries.label_year} (need {MIN_QUERIES})"
        )
    p = {**PARAMS, **(params or {})}
    data = lgb.Dataset(
        queries.x,
        label=queries.grades,
        group=queries.groups,
        feature_name=list(FEATURES),
        params={"verbose": -1},
        free_raw_data=False,
    )
    return lgb.train(p, data, num_boost_round=rounds)


def train_ranker(queries: Queries, params: dict | None = None, rounds: int = ROUNDS) -> dict:
    """Train LambdaRank on `queries`; returns the model file (contract format).
    `gate` is left empty: the caller fills it with the gate result."""
    booster = fit_booster(queries, params, rounds)
    return {
        "format": FORMAT,
        "features": list(FEATURES),
        "lightgbm": booster.dump_model(),
        "trained": {
            "region": queries.region,
            "label_year": queries.label_year,
            "queries": queries.queries,
            "rows": queries.rows,
            "users": queries.users,
            "dropped_queries": queries.dropped,
            "candidates_per_query": queries.candidates,
            "unvisited_candidates": queries.unvisited,
            "grade_cuts_bits": [round(c, 4) for c in queries.cuts],
            "grade_counts": np.bincount(queries.grades, minlength=5).tolist(),
            "params": {**PARAMS, **(params or {})},
            "rounds": rounds,
        },
        "gate": {},
    }


def ranker_gate(report: dict, min_lift: float = 0.0) -> GateResult:
    """Pass only if the 95% interval of (learned - VOI) realized bits per user starts
    above `min_lift`. Hit-rate and distance differences are notes, not requirements."""
    c = report.get("learned_vs_voi")
    if c is None:
        return GateResult(False, ["no comparison of the learned ranker with VOI"])
    low, high = (float(v) for v in c["ci95"])
    diff = float(c["bits_per_user_difference"])
    metrics = {
        "bits_per_user_difference": diff,
        "bits_per_user_ci_low": low,
        "bits_per_user_ci_high": high,
        "learned_bits_per_user": report["rankers"]["learned"]["realized_bits_per_user"],
        "voi_bits_per_user": report["rankers"]["voi"]["realized_bits_per_user"],
        "hit_rate_difference": float(c["hit_rate_difference"]),
        "km_difference": float(c["km_difference"]),
    }
    reasons = []
    if not low > min_lift:  # also fails on NaN
        reasons.append(
            f"learned ranker does not beat VOI: {diff:+.3f} bits per user, "
            f"95% interval starts at {low:+.3f}"
        )
    notes = [
        f"hit rate learned - VOI: {c['hit_rate_difference']:+.3f}",
        f"mean distance learned - VOI: {c['km_difference']:+.1f} km",
    ]
    return GateResult(passed=not reasons, reasons=reasons, metrics=metrics, notes=notes)


@dataclass
class RankerTest:
    """Offline test of the learned ranker on one year."""

    report: dict
    gate: GateResult
    model: dict | None
    train: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {**self.report, "train": self.train, "gate": self.gate.to_dict()}


def ranker_test(
    records: pl.DataFrame,
    region: Region,
    test_year: int,
    cfg: CompareConfig | None = None,
    arms: tuple[str, ...] = ("weighted", "voi_fixed", "voi"),
    test_setup: YearSetup | None = None,
    unvisited: str = "drop",
) -> RankerTest:
    """Train on label year `test_year - 1`, then compare on `test_year` (nothing from
    `test_year` is used to train) and run the gate. If there is too little data to
    train, the gate fails and `model` is None."""
    cfg = cfg or CompareConfig(test_year=test_year)
    if cfg.test_year != test_year:
        cfg = CompareConfig(**{**cfg.__dict__, "test_year": test_year})
    upto = records.filter(pl.col("year") <= test_year)
    try:
        queries = build_queries(upto, region, test_year - 1, cfg, unvisited=unvisited)
        model = train_ranker(queries)
    except ValueError as e:
        log.warning("learned ranker not trained: %s", e)
        report = compare_rankers(upto, region, cfg, setup=test_setup, arms=arms)
        return RankerTest(report, GateResult(False, [f"not trained: {e}"]), None)
    report = compare_rankers(
        upto, region, cfg, model=RankerModel(model), setup=test_setup, arms=arms
    )
    gate = ranker_gate(report)
    model["gate"] = {**gate.to_dict(), "test_year": test_year}
    return RankerTest(report, gate, model, model["trained"])


def format_ranker_test(test: RankerTest) -> str:
    from .compare_rankers import format_comparison

    t = test.train
    lines = [format_comparison(test.report)]
    if t:
        lines.append(
            f"trained on label year {t['label_year']}: {t['queries']} queries, {t['rows']} rows, "
            f"grades {t['grade_counts']}"
        )
    g = test.gate
    lines.append(f"Ranker gate: {'PASS' if g.passed else 'FAIL'} {'; '.join(g.reasons)}")
    lines += [f"  note: {n}" for n in g.notes]
    return "\n".join(lines)
