import polars as pl
from gapquest_jobs.backtest import CLAIMS, backtest, format_backtest, summarise
from gapquest_jobs.regions import get_region

from .test_evaluate import _records


def _row(year, **over):
    row = {
        "year": year,
        "lift_vs_common_ci_low": 0.01,
        "lift_vs_gap_ci_low": 0.1,
        "gate_passed": True,
        "ece_raw": 0.01,
        "ece_isotonic": 0.005,
        "auc_gbm": 0.75,
        "auc_isotonic": 0.749,
        "ece_centred": 0.004,
        "auc_centred": 0.75,
        "top_distinct_raw": 900,
        "top_distinct_isotonic": 8,
        "top_distinct_centred": 880,
        "ece_served": 0.004,
        "auc_served": 0.75,
        "top_distinct_served": 880,
        "voi_bits_per_user": 0.6,
        "weighted_bits_per_user": 0.3,
        "voi_fixed_bits_per_user": 0.4,
        "detect_brier_fixed": 0.25,
        "detect_brier_group": 0.1,
        "detect_brier_species": 0.09,
        "detect_within_group_auc": 0.7,
        "voi_share_birds": 0.5,
        "voi_fixed_share_birds": 0.45,
        "voi_bits_per_visit": 0.4,
        "voi_fixed_bits_per_visit": 0.35,
        "voi_species": 10.0,
        "weighted_species": 6.0,
        "weighted_hit_rate": 0.2,
        "voi_hit_rate": 0.1,
        "learned_minus_voi_bits": 0.05,
        "learned_minus_voi_ci_low": -0.01,
        "learned_hit_rate": 0.12,
    }
    return row | over


def test_summarise_counts_years_each_claim_held():
    rows = [_row(2024), _row(2025, lift_vs_common_ci_low=-0.01, voi_hit_rate=0.3)]
    claims = {c["claim"]: c for c in summarise(rows)["claims"]}
    assert len(claims) == len(CLAIMS)
    assert claims["gbm_beats_common"]["held_in"] == [2024]
    assert claims["weighted_found_more"]["years_held"] == 1
    assert claims["voi_teaches_more"]["years_held"] == 2
    assert claims["calibration_keeps_top_apart"]["years_held"] == 2
    assert claims["isotonic_ties_top"]["years_held"] == 2
    assert claims["learned_ranker_teaches_more"]["years_held"] == 0
    assert claims["learned_ranker_ahead"]["years_held"] == 2
    assert claims["learned_ranker_found_more"]["held_in"] == [2024]


def test_backtest_runs_end_to_end():
    records = _records().with_columns(
        pl.lit("Animalia").alias("kingdom"),
        pl.format("Species {}", "species_key").alias("scientific_name"),
    )
    report = backtest(records, get_region("us-nj"), [2022])
    assert [r["year"] for r in report["rows"]] == [2022]
    assert report["history_check"] == []
    assert "Claims" in format_backtest(report)
