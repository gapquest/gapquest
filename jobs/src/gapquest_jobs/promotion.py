"""Promotion gate: the learned model replaces the hand-built baseline only after it
beats it on the hold-out test.

The gate reads the `comparisons_revisited` part of an `evaluate` report. The
learned model passes if, for every *required* baseline, its AUC is higher and the
lower end of the 95% interval (cells resampled) is above `min_lift`. The nightly job
runs the test before every refresh; if the gate fails, quests fall back to the gap
score and the API uses the weighted ranker.

Required: the hand-built gap model, because that is what the app falls back to.
Reported but not required: species commonness. It is a strong reference, but the
app cannot serve it, so failing to beat it is no reason to fall back to something
worse. The backtest showed why this matters: from 2021 to 2023 the learned model
tied species commonness yet beat the gap model by 0.08 to 0.12 AUC; requiring both
would have served the weaker model in those years.

Habitat challenger: when the region has a habitat table, the same report also holds
the learned model with habitat inputs (`habitat_gbm`). `habitat_gate` requires it to
beat both the gap model (the fallback) and the learned model without habitat (the
current production recipe), on the same hold-out pairs. Only then is it served; if
it fails, the model without habitat is served if it passed its own gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

REQUIRED = ("gap_model",)
REFERENCES = ("common_species",)
HABITAT_CANDIDATE = "habitat_gbm"
HABITAT_REQUIRED = ("gap_model", "learned_gbm")


@dataclass
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "reasons": self.reasons,
            "metrics": self.metrics,
            "notes": self.notes,
        }


def promotion_gate(
    report: dict,
    candidate: str = "learned_gbm",
    required: tuple[str, ...] = REQUIRED,
    references: tuple[str, ...] = REFERENCES,
    min_lift: float = 0.0,
) -> GateResult:
    comps = {c["b"]: c for c in report.get("comparisons_revisited", []) if c.get("a") == candidate}
    reasons: list[str] = []
    notes: list[str] = []
    metrics: dict[str, float] = {}
    for b in (*required, *references):
        c = comps.get(b)
        if c is None:
            if b in required:
                reasons.append(f"no comparison of {candidate} with {b}")
            continue
        low = float(c["ci95"][0])
        metrics[f"lift_vs_{b}"] = float(c["auc_difference"])
        metrics[f"lift_vs_{b}_ci_low"] = low
        if low <= min_lift:
            text = (
                f"{candidate} does not beat {b}: AUC difference {c['auc_difference']:+.3f}, "
                f"95% interval starts at {low:+.3f}"
            )
            (reasons if b in required else notes).append(text)
    return GateResult(passed=not reasons, reasons=reasons, metrics=metrics, notes=notes)


def habitat_gate(
    report: dict, candidate: str = HABITAT_CANDIDATE, min_lift: float = 0.0
) -> GateResult | None:
    """Gate of a habitat challenger (`habitat_gbm`, or `habitat_sdm_gbm` with the
    species model's score); None when the report has no such model."""
    if not any(c.get("a") == candidate for c in report.get("comparisons_revisited", [])):
        return None
    return promotion_gate(report, candidate, HABITAT_REQUIRED, REFERENCES, min_lift)
