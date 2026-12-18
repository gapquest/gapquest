"""Calibration of `p_find`: make "18%" mean 18%.

The ranker comparison showed that the learned model's probabilities were too high
for the quests the information-gain ranker picks (18.5% predicted, 11.7% found).
Two reasons: picking the highest predictions also picks the ones that are too high,
and each year differs a little from the one the model learned from.

Fix: learn a map from the model's score to the observed rate on a year the model
did not train on. Three maps are compared:

* isotonic regression: any increasing step function (flexible, can overfit);
* centred isotonic: the same fit, but with straight lines joining the centres of
  its flat steps, so it rises everywhere (served until December 2026);
* Platt scaling: a logistic regression on the score's log-odds (smooth, 2 numbers;
  served now, see below).

All are increasing, so they never reverse the model's order of pairs.

Why centred isotonic was served: the plain isotonic map ties neighbours, and its
top step is the widest because few pairs score that high. Quests come from the
top, so in Massachusetts 2026 all 3,000 quests got the same `p_find` (0.169) and
the model no longer told them apart; the top 1,000 test pairs held only 3 to 13
different values in every year tested. Joining the step centres keeps the
isotonic level (same calibration error, within 0.001) and the model's full order
(the same AUC as no map), and its top-1,000 prediction was the closest to what
was found in both regions.

Why Platt is served now: in Maryland 2026 the newest model scored its top pairs
higher than the older model did, and the centred map, learned on the older
model's scores, pushed them higher still (30% predicted, 12% found). Across 12
region-years (New Jersey, Massachusetts and Maryland, 2023-2026) Platt had the
lowest mean log loss (best in 8 of 12), Brier score and calibration error, the
smallest top-1,000 gap between predicted and found, and as many distinct top
values as no map. Being two numbers, it cannot bend at the top.

Result on New Jersey 2026: training a model one year older and calibrating it
loses more ranking quality than calibration gains. Best is the newest model with
the map learned from the previous model's errors on the latest year, which is
what production does (see `predict.py`).

The experiment (`calibration_report`) tests every option on a hidden year Y:

* `current`: model trained on Y-1, no calibration (what the app served before);
* `older_raw`: model trained on Y-2, no calibration;
* `isotonic`, `centred`, `platt`: model trained on Y-2, map learned on Y-1;
* `current_isotonic`, `current_centred`, `current_platt`: model trained on Y-1,
  with the map learned from the Y-2 model's errors on Y-1 (assumes the errors
  repeat year to year). `current_<SERVED_CALIBRATION>` (see `predict.py`) is what
  production serves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from . import learned
from .evaluate import add_features, label_pairs, roc_auc
from .gaps import GapParams, score_gaps

EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def centred_knots(iso: IsotonicRegression) -> tuple[np.ndarray, np.ndarray]:
    """One knot per flat step of a fitted isotonic map, at the step's centre."""
    x, y = np.asarray(iso.X_thresholds_), np.asarray(iso.y_thresholds_)
    starts = np.flatnonzero(np.r_[True, y[1:] != y[:-1]])
    ends = np.r_[starts[1:] - 1, len(y) - 1]
    return (x[starts] + x[ends]) / 2, y[starts]


@dataclass
class Calibrator:
    method: str
    model: object

    def apply(self, scores) -> np.ndarray:
        s = np.asarray(scores, dtype=float)
        if self.method == "isotonic":
            return self.model.predict(s)
        if self.method == "centred":
            kx, ky = centred_knots(self.model)
            return np.interp(s, kx, ky)
        return self.model.predict_proba(_logit(s).reshape(-1, 1))[:, 1]


def fit_calibrator(scores, labels, method: str = "platt", weights=None) -> Calibrator:
    """Fit a calibration map; `weights` are the sampled pairs' inverse-probability
    weights (learned.sample_negatives), if any."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    if method in ("isotonic", "centred"):
        model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
            s, y, sample_weight=weights
        )
    elif method == "platt":
        model = LogisticRegression(C=1e6, max_iter=1000).fit(
            _logit(s).reshape(-1, 1), y, sample_weight=weights
        )
    else:
        raise ValueError(f"unknown calibration method {method!r}")
    return Calibrator(method, model)


def brier(p, y) -> float:
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    return float(np.mean((p - y) ** 2))


def log_loss(p, y) -> float:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability(p, y, bins: int = 10) -> list[dict]:
    """Equal-count bins of the prediction: mean predicted vs observed rate."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    order = np.argsort(p, kind="stable")
    rows = []
    for chunk in np.array_split(order, bins):
        if len(chunk):
            rows.append(
                {
                    "n": int(len(chunk)),
                    "predicted": float(p[chunk].mean()),
                    "observed": float(y[chunk].mean()),
                }
            )
    return rows


def ece(p, y, bins: int = 10) -> float:
    """Expected calibration error: count-weighted gap between predicted and observed."""
    rows = reliability(p, y, bins)
    n = sum(r["n"] for r in rows)
    return sum(r["n"] * abs(r["predicted"] - r["observed"]) for r in rows) / n


def top_check(p, y, k: int) -> dict:
    """The selection check: for the k highest predictions, predicted vs found."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    top = np.argsort(-p, kind="stable")[:k]
    return {"k": k, "predicted": float(p[top].mean()), "observed": float(y[top].mean())}


def top_distinct(p, k: int) -> int:
    """How many different values the k highest predictions take (ties hide order)."""
    p = np.asarray(p, dtype=float)
    return int(len(np.unique(np.round(np.sort(p)[::-1][:k], 6))))


def labelled_pairs(
    records: pl.DataFrame,
    label_year: int,
    lat0: float,
    params: GapParams,
    min_label_effort: int,
) -> pl.DataFrame:
    """Pairs scored from records before `label_year`, with features and labels from
    `label_year`, in cells revisited that year."""
    before = records.filter(pl.col("year") < label_year)
    pairs = label_pairs(
        score_gaps(before, lat0, params),
        records.filter(pl.col("year") == label_year),
        lat0,
        params.cell_km,
    ).filter(pl.col("holdout_effort") >= min_label_effort)
    return add_features(pairs, before, lat0, params.cell_km).sort("species_key", "cx", "cy")


def _gbm(models: learned.LearnedGapModels, pairs: pl.DataFrame) -> np.ndarray:
    return models.predict(pairs)["learned_gbm"].to_numpy()


def calibration_report(
    records: pl.DataFrame,
    lat0: float,
    test_year: int,
    params: GapParams | None = None,
    min_label_effort: int = 5,
    seed: int = 7,
    top_k: int = 1000,
) -> dict:
    params = params or GapParams()
    pairs = {
        y: labelled_pairs(records, y, lat0, params, min_label_effort)
        for y in (test_year - 2, test_year - 1, test_year)
    }
    older = learned.fit(pairs[test_year - 2], seed)
    newer = learned.fit(pairs[test_year - 1], seed)

    older_on_cal = _gbm(older, pairs[test_year - 1])
    y_cal = pairs[test_year - 1]["label"].to_numpy()
    maps = {m: fit_calibrator(older_on_cal, y_cal, m) for m in ("isotonic", "centred", "platt")}

    older_on_test = _gbm(older, pairs[test_year])
    newer_on_test = _gbm(newer, pairs[test_year])
    arms = {
        "current": newer_on_test,
        "older_raw": older_on_test,
        "isotonic": maps["isotonic"].apply(older_on_test),
        "centred": maps["centred"].apply(older_on_test),
        "platt": maps["platt"].apply(older_on_test),
        "current_isotonic": maps["isotonic"].apply(newer_on_test),
        "current_centred": maps["centred"].apply(newer_on_test),
        "current_platt": maps["platt"].apply(newer_on_test),
    }

    y = pairs[test_year]["label"].to_numpy()
    labels = pl.Series(y)
    results = []
    for name, p in arms.items():
        results.append(
            {
                "arm": name,
                "auc": roc_auc(pl.Series(p), labels),
                "brier": brier(p, y),
                "log_loss": log_loss(p, y),
                "ece": ece(p, y),
                "mean_predicted": float(np.mean(p)),
                "top": top_check(p, y, top_k),
                "top_distinct": top_distinct(p, top_k),
                "reliability": reliability(p, y),
            }
        )
    platt = maps["platt"].model
    return {
        "test_year": test_year,
        "calibration_year": test_year - 1,
        "test_pairs": len(y),
        "base_rate": float(np.mean(y)),
        "platt": {"slope": float(platt.coef_[0][0]), "intercept": float(platt.intercept_[0])},
        "arms": results,
    }


def format_calibration(report: dict) -> str:
    lines = [
        f"Calibration of p_find, test year {report['test_year']} "
        f"({report['test_pairs']:,} pairs, base rate {report['base_rate']:.2%}); "
        f"maps learned on {report['calibration_year']}",
        f"{'arm':<18}{'AUC':>7}{'Brier':>9}{'logloss':>9}{'ECE':>8}{'mean p':>8}"
        f"{'top pred':>10}{'top found':>10}{'distinct':>9}",
    ]
    for r in report["arms"]:
        lines.append(
            f"{r['arm']:<18}{r['auc']:>7.3f}{r['brier']:>9.5f}{r['log_loss']:>9.4f}"
            f"{r['ece']:>8.4f}{r['mean_predicted']:>8.3f}"
            f"{r['top']['predicted']:>10.3f}{r['top']['observed']:>10.3f}"
            f"{r.get('top_distinct', 0):>9}"
        )
    p = report["platt"]
    lines.append(
        f"Platt map: logit(p) = {p['slope']:.3f} * logit(score) + {p['intercept']:.3f}"
        + ("" if math.isfinite(p["slope"]) else " (failed)")
    )
    return "\n".join(lines)
