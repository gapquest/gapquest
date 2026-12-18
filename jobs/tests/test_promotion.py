from gapquest_jobs.promotion import promotion_gate


def _report(**lifts):
    return {
        "comparisons_revisited": [
            {"a": "learned_gbm", "b": b, "auc_difference": d, "ci95": [low, d + 0.01]}
            for b, (d, low) in lifts.items()
        ]
    }


def test_gate_passes_when_the_fallback_is_beaten():
    gate = promotion_gate(_report(common_species=(0.03, 0.01), gap_model=(0.16, 0.13)))
    assert gate.passed and not gate.reasons and not gate.notes
    assert gate.metrics["lift_vs_common_species_ci_low"] == 0.01


def test_reference_baseline_is_reported_not_required():
    gate = promotion_gate(_report(common_species=(-0.01, -0.024), gap_model=(0.08, 0.06)))
    assert gate.passed
    assert "common_species" in gate.notes[0]


def test_gate_fails_without_beating_the_fallback():
    gate = promotion_gate(_report(common_species=(0.03, 0.01), gap_model=(0.01, -0.002)))
    assert not gate.passed and "gap_model" in gate.reasons[0]
    assert not promotion_gate(_report(common_species=(0.03, 0.01))).passed


def _habitat_report(gap_model, learned_gbm):
    report = _report(common_species=(0.03, 0.01), gap_model=(0.16, 0.13))
    report["comparisons_revisited"] += [
        {"a": "habitat_gbm", "b": b, "auc_difference": d, "ci95": [low, d + 0.01]}
        for b, (d, low) in (("gap_model", gap_model), ("learned_gbm", learned_gbm))
    ]
    return report


def test_habitat_gate_needs_the_gap_model_and_the_model_without_habitat():
    from gapquest_jobs.promotion import habitat_gate

    assert habitat_gate(_report(gap_model=(0.16, 0.13))) is None  # no habitat model tested
    gate = habitat_gate(_habitat_report(gap_model=(0.18, 0.15), learned_gbm=(0.02, 0.01)))
    assert gate.passed and gate.metrics["lift_vs_learned_gbm"] == 0.02
    gate = habitat_gate(_habitat_report(gap_model=(0.18, 0.15), learned_gbm=(0.004, -0.003)))
    assert not gate.passed and "learned_gbm" in gate.reasons[0]
