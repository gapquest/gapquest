import numpy as np
import pytest
from gapquest_jobs.calibration import (
    brier,
    calibration_report,
    ece,
    fit_calibrator,
    reliability,
    top_check,
)

from .conftest import LAT0
from .test_evaluate import _records


def _overconfident(n=4000, seed=1):
    """Scores that are twice the true probability."""
    rng = np.random.default_rng(seed)
    truth = rng.uniform(0.0, 0.3, n)
    y = (rng.uniform(size=n) < truth).astype(int)
    return np.minimum(2 * truth, 0.99), y


@pytest.mark.parametrize("method", ["isotonic", "centred", "platt"])
def test_calibrator_fixes_overconfidence(method):
    s, y = _overconfident()
    cal = fit_calibrator(s, y, method)
    s2, y2 = _overconfident(seed=2)
    fixed = cal.apply(s2)
    assert ece(fixed, y2) < ece(s2, y2) / 2
    assert brier(fixed, y2) < brier(s2, y2)
    assert np.all(np.diff(fixed[np.argsort(s2)]) >= -1e-12)  # order kept


def test_reliability_and_top_check():
    p = np.array([0.1, 0.2, 0.8, 0.9])
    y = np.array([0, 0, 1, 1])
    rows = reliability(p, y, bins=2)
    assert [r["n"] for r in rows] == [2, 2]
    assert rows[1]["observed"] == 1.0
    assert top_check(p, y, 2) == {"k": 2, "predicted": pytest.approx(0.85), "observed": 1.0}


def test_unknown_method():
    with pytest.raises(ValueError):
        fit_calibrator([0.1, 0.2], [0, 1], "magic")


def test_calibration_report_runs():
    report = calibration_report(_records(), LAT0, 2022, min_label_effort=1)
    arms = {r["arm"] for r in report["arms"]}
    assert {"current", "isotonic", "platt", "current_isotonic", "current_platt"} <= arms
    assert {"centred", "current_centred"} <= arms
    for r in report["arms"]:
        assert 0 <= r["brier"] <= 1 and 0 <= r["ece"] <= 1


def test_centred_isotonic_breaks_ties_but_keeps_the_level():
    rng = np.random.default_rng(0)
    s = rng.uniform(0, 1, 4000)
    y = (rng.uniform(0, 1, 4000) < s * 0.3).astype(int)
    iso = fit_calibrator(s, y, "isotonic")
    cen = fit_calibrator(s, y, "centred")
    grid = np.linspace(0.05, 0.95, 200)
    assert len(np.unique(iso.apply(grid))) < 60  # steps tie neighbours
    assert np.all(np.diff(cen.apply(grid)) >= 0)  # still increasing
    assert len(np.unique(cen.apply(grid))) > 150  # but tells them apart
    assert abs(cen.apply(grid).mean() - iso.apply(grid).mean()) < 0.01
