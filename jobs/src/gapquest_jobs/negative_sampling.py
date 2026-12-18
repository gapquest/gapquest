"""Does sampling the "not found" training pairs change the model?

Most training pairs are negatives: about 1.5% of (species, cell) pairs in revisited
cells get a new record. Training on all of them costs memory and time; training on
a sample is cheaper. `learned.sample_negatives` keeps every positive and a share
`rate` of the negatives, and weights the kept negatives by 1/rate, so the weighted
data has the same share of positives as the full data. With these
inverse-probability weights the predicted probabilities should stay calibrated.

This test checks that on the hold-out year, for each rate:

* the learned model is trained on the year before (as in evaluate.py), once on
  all pairs and once on each sample;
* all are scored on the same, unsampled hold-out pairs (revisited cells);
* AUC (ranking) and Brier score (calibration) are compared with the unsampled
  model, with 95% intervals from resampling cells (pairs in one cell are not
  independent). Log loss, the mean predicted probability against the share
  found, and the calibration error (ECE) are reported too.

The model tested is the one production serves: with a habitat table, the learned
model with the habitat inputs and each species' habitat model score (sdm.py).
Scores are the trees' own probabilities, before the Platt map, so the check is of
the weighting itself.
"""

from __future__ import annotations

import time

import numpy as np
import polars as pl

from . import learned
from .calibration import brier, ece, log_loss
from .evaluate import EvalConfig, build_pairs, roc_auc
from .sdm import HABITAT_INPUTS, add_habitat

RATES = (0.5, 0.25, 0.1, 0.05)
KEYS = ["species_key", "cx", "cy"]


def _name(rate: float) -> str:
    return "all" if rate >= 1 else f"rate_{rate:g}"


def _metrics(p: np.ndarray, y: np.ndarray) -> dict:
    return {
        "auc": roc_auc(pl.Series(p), pl.Series(y)),
        "brier": brier(p, y),
        "log_loss": log_loss(p, y),
        "ece": ece(p, y),
        "mean_predicted": float(p.mean()),
        "share_found": float(y.mean()),
    }


class _WeightedAUC:
    """ROC AUC of one score under many cell weightings. A bootstrap resample of cells
    is the same as weighting each pair by how often its cell was drawn, so the
    scores are sorted once and each resample costs one pass (ties count half)."""

    def __init__(self, scores: np.ndarray, labels: np.ndarray):
        self.order = np.argsort(scores, kind="stable")
        s = scores[self.order]
        self.starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        self.y = labels[self.order].astype(float)

    def __call__(self, weights: np.ndarray) -> float:
        w = weights[self.order]
        pos = np.add.reduceat(w * self.y, self.starts)
        neg = np.add.reduceat(w * (1 - self.y), self.starts)
        below = np.cumsum(neg) - neg
        n_pos, n_neg = pos.sum(), neg.sum()
        if n_pos == 0 or n_neg == 0:
            return float("nan")
        return float((pos * (below + 0.5 * neg)).sum() / (n_pos * n_neg))


def _bootstrap(pairs: pl.DataFrame, names: list[str], n: int, seed: int) -> dict:
    """Differences from the unsampled model (`all`) in AUC and Brier score, with 95%
    intervals from resampling whole cells (as weights: see `_WeightedAUC`)."""
    cell = pairs.select(pl.struct("cx", "cy").rank("dense") - 1)
    idx = cell.to_series().to_numpy()
    n_cells = int(idx.max()) + 1
    y = pairs["label"].to_numpy().astype(float)
    arms = ["all", *names]
    p = {m: pairs[m].to_numpy() for m in arms}
    auc = {m: _WeightedAUC(p[m], y) for m in arms}
    sq = {m: (p[m] - y) ** 2 for m in arms}
    rng = np.random.default_rng(seed)
    diffs: dict[str, dict[str, list[float]]] = {m: {"auc": [], "brier": []} for m in names}
    for _ in range(n):
        w = np.bincount(rng.integers(0, n_cells, n_cells), minlength=n_cells)[idx].astype(float)
        total = w.sum()
        base_auc, base_brier = auc["all"](w), float(w @ sq["all"]) / total
        for m in names:
            diffs[m]["auc"].append(auc[m](w) - base_auc)
            diffs[m]["brier"].append(float(w @ sq[m]) / total - base_brier)
    out = {}
    for m in names:
        out[m] = {}
        for metric, values in diffs[m].items():
            d = np.array(values)
            d = d[np.isfinite(d)]
            out[m][metric] = [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
    return out


def sampling_report(
    records: pl.DataFrame,
    lat0: float,
    cfg: EvalConfig,
    rates: tuple[float, ...] = RATES,
    habitat: pl.DataFrame | None = None,
) -> dict:
    """Unsampled against sampled training on hold-out year `cfg.holdout_year`."""
    pairs, train, _ = build_pairs(records, lat0, cfg.holdout_year, cfg)
    pairs = pairs.filter(pl.col("holdout_effort") >= cfg.min_holdout_effort)
    train_pairs, older, _ = build_pairs(records, lat0, cfg.holdout_year - 1, cfg)
    train_pairs = train_pairs.filter(pl.col("holdout_effort") >= cfg.min_holdout_effort)
    extra: tuple[str, ...] = ()
    if habitat is not None:
        pairs = add_habitat(pairs, train, habitat, lat0, cfg.params.cell_km)
        train_pairs = add_habitat(train_pairs, older, habitat, lat0, cfg.params.cell_km)
        extra = HABITAT_INPUTS
    cols = [c for c in (*learned.NUMERIC_FEATURES, *extra, "group") if c not in KEYS]
    test = pairs.select(*KEYS, "label", *cols)
    del pairs
    y = test["label"].to_numpy()

    arms = []
    scores = test.select(*KEYS, "label")
    for rate in (1.0, *rates):
        sample = learned.sample_negatives(train_pairs, rate, cfg.seed)
        start = time.monotonic()
        models = learned.fit(sample, cfg.seed, extra)
        seconds = time.monotonic() - start
        p = models.predict(test)["learned_gbm"].to_numpy()
        scores = scores.with_columns(pl.Series(_name(rate), p))
        arms.append(
            {
                "arm": _name(rate),
                "rate": rate,
                "train_pairs": sample.height,
                "train_positives": int(sample["label"].sum()),
                "gbm_iterations": int(models.gbm.n_iter_),
                "fit_seconds": round(seconds, 1),
                **_metrics(p, y),
            }
        )
    names = [_name(r) for r in rates]
    intervals = _bootstrap(scores, names, cfg.bootstrap, cfg.seed)
    base = arms[0]
    for arm in arms[1:]:
        ci = intervals[arm["arm"]]
        arm["auc_difference"] = arm["auc"] - base["auc"]
        arm["auc_difference_ci95"] = ci["auc"]
        arm["brier_difference"] = arm["brier"] - base["brier"]
        arm["brier_difference_ci95"] = ci["brier"]
    return {
        "holdout_year": cfg.holdout_year,
        "train_label_year": cfg.holdout_year - 1,
        "test_pairs": test.height,
        "test_new_records": int(y.sum()),
        "inputs": [*learned.NUMERIC_FEATURES, *extra, *learned.CATEGORICAL_FEATURES],
        "habitat": habitat is not None,
        "bootstrap": cfg.bootstrap,
        "arms": arms,
    }


def format_sampling(report: dict) -> str:
    lines = [
        f"Hold-out year {report['holdout_year']} (trained on {report['train_label_year']}): "
        f"{report['test_pairs']:,} test pairs, {report['test_new_records']:,} new records.",
        f"{'arm':<12}{'train pairs':>12}{'AUC':>8}{'dAUC [95%]':>26}{'Brier':>10}"
        f"{'dBrier [95%]':>30}{'mean p':>9}{'found':>8}{'fit s':>7}",
    ]
    for a in report["arms"]:
        d_auc = d_brier = ""
        if "auc_difference" in a:
            lo, hi = a["auc_difference_ci95"]
            d_auc = f"{a['auc_difference']:+.4f} [{lo:+.4f},{hi:+.4f}]"
            lo, hi = a["brier_difference_ci95"]
            d_brier = f"{a['brier_difference']:+.6f} [{lo:+.6f},{hi:+.6f}]"
        lines.append(
            f"{a['arm']:<12}{a['train_pairs']:>12,}{a['auc']:>8.4f}{d_auc:>26}"
            f"{a['brier']:>10.5f}{d_brier:>30}{a['mean_predicted']:>9.4f}"
            f"{a['share_found']:>8.4f}{a['fit_seconds']:>7.1f}"
        )
    return "\n".join(lines)
