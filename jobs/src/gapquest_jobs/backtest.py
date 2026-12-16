"""Backtest: repeat every offline test for several hidden years.

One hidden year can be lucky. Here the hold-out test (`evaluate.py`), the
calibration test (`calibration.py`) and the ranker comparison
(`compare_rankers.py`, with the learned ranker from `ranker.py` trained on label
year Y-1) run once per test year Y, each seeing only records up to Y
(they hide Y themselves). The summary counts in how many years each claim held,
so a single good year cannot carry the result.

Each test year needs two earlier label years (the model trains on Y-1, the
calibration map learns from the Y-2 model's errors) plus history before them.
Earlier test years therefore have less history to learn from; with records from
2017, the first fair test year is 2021.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import polars as pl

from .calibration import calibration_report
from .detectability import DetectParams, detectability_report
from .evaluate import EvalConfig, evaluate
from .predict import SERVED_CALIBRATION
from .promotion import promotion_gate
from .ranker import ranker_test
from .regions import Region

log = logging.getLogger(__name__)

# The claims checked in every year: (name, description, test on one year's row).
CLAIMS: list[tuple[str, str, Callable[[dict], bool]]] = [
    (
        "gbm_beats_common",
        "Learned model beats species commonness (95% interval above zero)",
        lambda r: r["lift_vs_common_ci_low"] > 0,
    ),
    (
        "gbm_beats_gap",
        "Learned model beats the hand-built gap model (95% interval above zero)",
        lambda r: r["lift_vs_gap_ci_low"] > 0,
    ),
    (
        "gate_passes",
        "Promotion gate passes (must beat the gap model, the fallback)",
        lambda r: r["gate_passed"],
    ),
    (
        "calibration_helps",
        "Served calibration map lowers calibration error (ECE)",
        lambda r: r["ece_served"] < r["ece_raw"],
    ),
    (
        "calibration_keeps_auc",
        "Calibration costs at most 0.005 AUC",
        lambda r: r["auc_served"] >= r["auc_gbm"] - 0.005,
    ),
    (
        "calibration_keeps_top_apart",
        "Served map keeps the top 1,000 predictions apart (at least 80% as many values as raw)",
        lambda r: r["top_distinct_served"] >= 0.8 * r["top_distinct_raw"],
    ),
    (
        "isotonic_ties_top",
        "Plain isotonic ties the top 1,000 predictions (fewer than 50 different values)",
        lambda r: r["top_distinct_isotonic"] < 50,
    ),
    (
        "detect_beats_fixed",
        "Per-species detectability predicts re-finds better than a fixed 0.5 (Brier)",
        lambda r: r["detect_brier_species"] < r["detect_brier_fixed"],
    ),
    (
        "detect_beats_group",
        "Per-species detectability predicts re-finds better than one rate per class (Brier)",
        lambda r: r["detect_brier_species"] < r["detect_brier_group"],
    ),
    (
        "voi_teaches_more",
        "VOI lists teach more per person than weighted lists",
        lambda r: r["voi_bits_per_user"] > r["weighted_bits_per_user"],
    ),
    (
        "detect_sorts_within_group",
        "Per-species detectability sorts easy from hard species within a group (AUC >= 0.6)",
        lambda r: r["detect_within_group_auc"] >= 0.6,
    ),
    (
        "voi_species_beats_fixed",
        "VOI with per-species detectability teaches more than VOI with a fixed 0.5",
        lambda r: r["voi_bits_per_user"] > r["voi_fixed_bits_per_user"],
    ),
    (
        "voi_species_more_per_visit",
        "VOI with per-species detectability teaches more per visited quest than fixed 0.5",
        lambda r: r["voi_bits_per_visit"] > r["voi_fixed_bits_per_visit"],
    ),
    (
        "no_shift_to_birds",
        "Per-species detectability does not shift lists toward birds (at most +5 points)",
        lambda r: r["voi_share_birds"] <= r["voi_fixed_share_birds"] + 0.05,
    ),
    (
        "voi_more_species",
        "VOI lists hold more different species",
        lambda r: r["voi_species"] > r["weighted_species"],
    ),
    (
        "weighted_found_more",
        "Weighted quests are found more often",
        lambda r: r["weighted_hit_rate"] > r["voi_hit_rate"],
    ),
    (
        "learned_ranker_teaches_more",
        "Learned ranker teaches more per person than VOI (95% interval above zero)",
        lambda r: r["learned_minus_voi_ci_low"] > 0,
    ),
    (
        "learned_ranker_ahead",
        "Learned ranker teaches more per person than VOI (point estimate)",
        lambda r: r["learned_minus_voi_bits"] > 0,
    ),
    (
        "learned_ranker_found_more",
        "Learned ranker's quests are found more often than VOI's",
        lambda r: r["learned_hit_rate"] > r["voi_hit_rate"],
    ),
]


def one_year(records: pl.DataFrame, region: Region, year: int) -> dict:
    """All three tests for one hidden year, as one flat row."""
    upto = records.filter(pl.col("year") <= year)
    lat0 = region.center[0]

    ev = evaluate(upto, lat0, EvalConfig(holdout_year=year))
    auc = {r["scorer"]: r["auc"] for r in ev["revisited"]["scores"]}
    comps = {c["b"]: c for c in ev["comparisons_revisited"]}
    gate = promotion_gate(ev)

    cal = {a["arm"]: a for a in calibration_report(upto, lat0, year)["arms"]}
    raw, iso, cen = cal["current"], cal["current_isotonic"], cal["current_centred"]
    served = cal[f"current_{SERVED_CALIBRATION}"]

    # The ranker comparison, with the learned ranker trained on label year Y-1.
    lt = ranker_test(upto, region, year)
    rk = lt.report["rankers"]
    w, vf, v = rk["weighted"], rk["voi_fixed"], rk["voi"]
    nan = float("nan")
    lr = rk.get("learned", {})
    lv = lt.report.get("learned_vs_voi", {})

    det = {a["arm"]: a for a in detectability_report(upto, lat0, year)["arms"]}
    species_arm = f"species_m{DetectParams().prior_strength:g}"

    return {
        "year": year,
        "train_records": ev["train_records"],
        "test_pairs": ev["revisited"]["pairs"],
        "new_records": ev["revisited"]["new_records"],
        "auc_gbm": auc["learned_gbm"],
        "auc_logistic": auc["learned_logistic"],
        "auc_common": auc["common_species"],
        "auc_gap": auc["gap_model"],
        "auc_random": auc["random"],
        "lift_vs_common": comps["common_species"]["auc_difference"],
        "lift_vs_common_ci_low": comps["common_species"]["ci95"][0],
        "lift_vs_gap": comps["gap_model"]["auc_difference"],
        "lift_vs_gap_ci_low": comps["gap_model"]["ci95"][0],
        "gate_passed": gate.passed,
        "ece_raw": raw["ece"],
        "ece_isotonic": iso["ece"],
        "auc_isotonic": iso["auc"],
        "ece_centred": cen["ece"],
        "auc_centred": cen["auc"],
        "top_distinct_raw": raw["top_distinct"],
        "top_distinct_isotonic": iso["top_distinct"],
        "top_distinct_centred": cen["top_distinct"],
        "top_predicted_centred": cen["top"]["predicted"],
        "ece_served": served["ece"],
        "auc_served": served["auc"],
        "log_loss_served": served["log_loss"],
        "top_distinct_served": served["top_distinct"],
        "top_predicted_served": served["top"]["predicted"],
        "top_predicted_raw": raw["top"]["predicted"],
        "top_predicted_isotonic": iso["top"]["predicted"],
        "top_found": raw["top"]["observed"],
        "detect_brier_fixed": det["fixed_0.5"]["brier"],
        "detect_brier_group": det["group"]["brier"],
        "detect_brier_species": det[species_arm]["brier"],
        "detect_auc_species": det[species_arm]["auc"],
        "detect_within_group_auc": det[species_arm]["within_group_auc"],
        "voi_share_birds": v["share_birds"],
        "voi_bits_per_visit": v["realized_bits"],
        "voi_fixed_bits_per_visit": vf["realized_bits"],
        "voi_fixed_share_birds": vf["share_birds"],
        "weighted_share_birds": w["share_birds"],
        "weighted_bits_per_user": w["realized_bits_per_user"],
        "voi_fixed_bits_per_user": vf["realized_bits_per_user"],
        "voi_bits_per_user": v["realized_bits_per_user"],
        "weighted_hit_rate": w["hit_rate"],
        "voi_hit_rate": v["hit_rate"],
        "voi_predicted": v["mean_p_find"],
        "weighted_species": w["unique_species"],
        "voi_species": v["unique_species"],
        "weighted_km": w["mean_distance_km"],
        "voi_km": v["mean_distance_km"],
        "learned_bits_per_user": lr.get("realized_bits_per_user", nan),
        "learned_bits_per_visit": lr.get("realized_bits", nan),
        "learned_hit_rate": lr.get("hit_rate", nan),
        "learned_species": lr.get("unique_species", nan),
        "learned_km": lr.get("mean_distance_km", nan),
        "learned_minus_voi_bits": lv.get("bits_per_user_difference", nan),
        "learned_minus_voi_ci_low": lv.get("ci95", [nan, nan])[0],
        "learned_minus_voi_ci_high": lv.get("ci95", [nan, nan])[1],
        "learned_train_queries": lt.train.get("queries", 0),
        "learned_gate_passed": lt.gate.passed,
    }


def summarise(rows: list[dict]) -> dict:
    claims = []
    for name, text, test in CLAIMS:
        held = [r["year"] for r in rows if test(r)]
        claims.append(
            {
                "claim": name,
                "description": text,
                "years_held": len(held),
                "years": len(rows),
                "held_in": held,
            }
        )
    means = {
        k: sum(r[k] for r in rows) / len(rows)
        for k in rows[0]
        if k != "year" and not isinstance(rows[0][k], bool)
    }
    return {"claims": claims, "means": means}


def history_check(records: pl.DataFrame, region: Region, year: int, first: int) -> dict:
    """The hold-out test for `year` using only records from `first` on, to separate
    the effect of history length from the effect of the year itself."""
    upto = records.filter(pl.col("year").is_between(first, year))
    ev = evaluate(upto, region.center[0], EvalConfig(holdout_year=year))
    auc = {r["scorer"]: r["auc"] for r in ev["revisited"]["scores"]}
    c = {x["b"]: x for x in ev["comparisons_revisited"]}["common_species"]
    return {
        "year": year,
        "history_from": first,
        "history_years": year - first,
        "auc_gbm": auc["learned_gbm"],
        "auc_common": auc["common_species"],
        "lift_vs_common": c["auc_difference"],
        "lift_vs_common_ci_low": c["ci95"][0],
    }


def backtest(records: pl.DataFrame, region: Region, years: list[int]) -> dict:
    rows = []
    for year in years:
        log.info("backtest: test year %d", year)
        rows.append(one_year(records, region, year))
    # Same test years, but with only as much history as the first test year had.
    depth = years[0] - int(records["year"].min())
    history = [history_check(records, region, y, y - depth) for y in years[1:]]
    return {
        "region": region.slug,
        "served_calibration": SERVED_CALIBRATION,
        "years": years,
        "rows": rows,
        **summarise(rows),
        "history_check": history,
    }


def format_backtest(report: dict) -> str:
    lines = [
        f"Backtest, {report['region']}, test years {report['years'][0]}-{report['years'][-1]}",
        "",
        f"{'year':<6}{'GBM':>6}{'common':>8}{'gap':>6}{'lift (95% low)':>17}{'gate':>6}"
        f"{'ECE raw':>9}{'ECE cal':>9}{'det Brier':>10}{'bits W':>8}{'bits VF':>8}{'bits V':>8}"
        f"{'hit W':>7}{'hit V':>7}{'bits L':>8}{'L-V (95% low)':>16}{'hit L':>7}",
    ]
    for r in report["rows"]:
        lines.append(
            f"{r['year']:<6}{r['auc_gbm']:>6.3f}{r['auc_common']:>8.3f}{r['auc_gap']:>6.3f}"
            f"{r['lift_vs_common']:>+9.3f} ({r['lift_vs_common_ci_low']:+.3f})"
            f"{'pass' if r['gate_passed'] else 'FAIL':>6}"
            f"{r['ece_raw']:>9.4f}{r['ece_served']:>9.4f}{r['detect_brier_species']:>10.4f}"
            f"{r['weighted_bits_per_user']:>8.3f}{r['voi_fixed_bits_per_user']:>8.3f}"
            f"{r['voi_bits_per_user']:>8.3f}"
            f"{r['weighted_hit_rate']:>7.3f}{r['voi_hit_rate']:>7.3f}"
            f"{r['learned_bits_per_user']:>8.3f}"
            f"{r['learned_minus_voi_bits']:>+8.3f} ({r['learned_minus_voi_ci_low']:+.3f})"
            f"{r['learned_hit_rate']:>7.3f}"
        )
    if report.get("history_check"):
        lines += ["", "Same years with short history (as much as the first test year had):"]
        for h in report["history_check"]:
            full = next(r for r in report["rows"] if r["year"] == h["year"])
            lines.append(
                f"  {h['year']}: {h['history_years']} yrs -> GBM {h['auc_gbm']:.3f}, lift "
                f"{h['lift_vs_common']:+.3f} (low {h['lift_vs_common_ci_low']:+.3f}); "
                f"full history -> GBM {full['auc_gbm']:.3f}, lift {full['lift_vs_common']:+.3f}"
            )
    lines += ["", "Claims (years held / years tested):"]
    for c in report["claims"]:
        lines.append(f"  {c['years_held']}/{c['years']}  {c['description']}")
    return "\n".join(lines)
