import math

import pytest
from gapquest_ml.voi import (
    binary_entropy,
    coordinated_info_gain,
    expected_info_gain,
    expected_value,
    observer_detectability,
    posterior_after_miss,
)


def test_entropy_bounds():
    assert binary_entropy(0.0) == 0.0
    assert binary_entropy(1.0) == 0.0
    assert binary_entropy(0.5) == pytest.approx(1.0)


def test_miss_lowers_belief():
    assert posterior_after_miss(0.5, 0.8) < 0.5
    assert posterior_after_miss(0.5, 0.0) == pytest.approx(0.5)
    assert posterior_after_miss(0.5, 1.0) == 0.0


def test_perfect_detector_resolves_all_uncertainty():
    for pi in (0.1, 0.3, 0.5, 0.9):
        assert expected_info_gain(pi, 1.0) == pytest.approx(binary_entropy(pi))


def test_no_information_without_detection_or_uncertainty():
    assert expected_info_gain(0.5, 0.0) == pytest.approx(0.0)
    assert expected_info_gain(0.0, 0.9) == pytest.approx(0.0)
    assert expected_info_gain(1.0, 0.9) == pytest.approx(0.0)


def test_better_detector_learns_more():
    gains = [expected_info_gain(0.4, p) for p in (0.1, 0.3, 0.6, 0.9)]
    assert gains == sorted(gains)
    assert all(g >= 0 for g in gains)


def test_non_detection_still_has_value():
    # Even if the species is unlikely to be found, a search that misses is informative.
    assert expected_info_gain(0.3, 0.5) > 0.0


def test_others_reduce_value_of_same_quest():
    alone = coordinated_info_gain(0.5, 0.7)
    with_one = coordinated_info_gain(0.5, 0.7, [(0.8, 0.7)])
    with_three = coordinated_info_gain(0.5, 0.7, [(0.8, 0.7)] * 3)
    assert alone == pytest.approx(expected_info_gain(0.5, 0.7))
    assert alone > with_one > with_three > 0.0


def test_certain_finder_ahead_leaves_nothing():
    assert coordinated_info_gain(1.0, 0.7, [(1.0, 1.0)]) == 0.0


def test_expected_value_scales_with_completion():
    assert expected_value(0.5, 0.7, 0.0) == 0.0
    assert math.isclose(expected_value(0.5, 0.7, 0.5), 0.5 * expected_info_gain(0.5, 0.7))


def test_observer_detectability_logit_shift():
    assert observer_detectability(0.5, 0.0) == pytest.approx(0.5)
    assert observer_detectability(0.5, 1.0) > 0.5 > observer_detectability(0.5, -1.0)
    # Symmetry around 0.5 in log-odds space
    assert observer_detectability(0.5, 1.2) + observer_detectability(0.5, -1.2) == pytest.approx(
        1.0
    )
    assert 0.01 <= observer_detectability(0.001, -10.0) <= 0.99
    assert 0.01 <= observer_detectability(0.999, 10.0) <= 0.99
