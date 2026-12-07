from gapquest_jobs.promotion import promotion_gate


def _report(**lifts):
    return {
        "comparisons_revisited": [
            {"a": "learned_gbm", "b": b, "auc_difference": d, "ci95": [low, d + 0.01]}
            for b, (d, low) in lifts.items()
        ]
    }


def test_gate_passes_when_every_interval_is_above_zero():
    gate = promotion_gate(_report(common_species=(0.03, 0.01), gap_model=(0.16, 0.13)))
    assert gate.passed and not gate.reasons
    assert gate.metrics["lift_vs_common_species_ci_low"] == 0.01


def test_gate_fails_on_an_interval_touching_zero_or_a_missing_baseline():
    gate = promotion_gate(_report(common_species=(0.01, -0.002), gap_model=(0.16, 0.13)))
    assert not gate.passed and "common_species" in gate.reasons[0]
    assert not promotion_gate(_report(gap_model=(0.16, 0.13))).passed
