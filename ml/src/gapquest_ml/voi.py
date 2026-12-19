"""Value of information for a quest: how much one visit would teach science.

The gap model gives a belief ``pi`` = P(species is in the cell but unrecorded).
A visit by a person who would detect the species with probability ``p_detect``
(if it is there) has two outcomes, and *both* are useful:

* **Found** (probability ``pi * p``): the belief becomes 1. Uncertainty gone.
* **Searched, not found** (probability ``1 - pi * p``): the belief drops to
  ``pi * (1 - p) / (1 - pi * p)``. That is a non-detection, the kind of record
  citizen science rarely produces and occupancy models need most.

The expected information gain (EIG, in bits) is the expected drop in the
entropy of the belief. It is highest for genuinely uncertain gaps visited by
someone likely to spot the species, and zero when the answer is already known
(``pi`` near 0 or 1) or the visitor cannot detect it (``p = 0``).

``coordinated_info_gain`` accounts for other people who already hold the same
quest: their likely visits are applied first, so the same gap is not sent to a
crowd. Visits are treated as independent.
"""

from __future__ import annotations

import math
from collections.abc import Iterable


def _clip(x: float) -> float:
    return min(max(float(x), 0.0), 1.0)


def binary_entropy(pi: float) -> float:
    """Entropy in bits of a yes/no belief with probability ``pi``."""
    pi = _clip(pi)
    if pi in (0.0, 1.0):
        return 0.0
    return -(pi * math.log2(pi) + (1.0 - pi) * math.log2(1.0 - pi))


def posterior_after_miss(pi: float, p_detect: float) -> float:
    """Belief that the species is present after one search that did not find it."""
    pi, p = _clip(pi), _clip(p_detect)
    miss = 1.0 - pi * p
    return 0.0 if miss <= 0.0 else pi * (1.0 - p) / miss


def expected_info_gain(pi: float, p_detect: float) -> float:
    """Expected entropy reduction (bits) from one visit."""
    pi, p = _clip(pi), _clip(p_detect)
    p_miss = 1.0 - pi * p
    return binary_entropy(pi) - p_miss * binary_entropy(posterior_after_miss(pi, p))


def coordinated_info_gain(
    pi: float,
    p_detect: float,
    others: Iterable[tuple[float, float]] = (),
) -> float:
    """Expected information gain of this visit after the visits of others who hold
    the same quest. ``others`` holds ``(p_complete, p_detect)`` per person.

    If anyone else finds the species first, this visit adds nothing. Otherwise the
    others' misses have already lowered the belief.
    """
    pi = _clip(pi)
    q_none = 1.0
    for p_complete, p_other in others:
        q_none *= 1.0 - _clip(p_complete) * _clip(p_other)
    q = 1.0 - q_none  # chance the others, together, would detect it if present
    p_nobody_found = 1.0 - pi * q
    if p_nobody_found <= 0.0:
        return 0.0
    return p_nobody_found * expected_info_gain(posterior_after_miss(pi, q), p_detect)


def expected_value(
    pi: float,
    p_detect: float,
    p_complete: float,
    others: Iterable[tuple[float, float]] = (),
) -> float:
    """Expected bits of new knowledge if this quest is recommended to this person:
    P(they go) x information gained if they go, after others' claims."""
    return _clip(p_complete) * coordinated_info_gain(pi, p_detect, others)


# Until the per-person detectability model exists, every visitor is assumed to
# spot a species that is there half the time.
TYPICAL_DETECT = 0.5


def presence_from_find(p_find: float, p_detect: float = TYPICAL_DETECT, cap: float = 0.95) -> float:
    """Turn the learned P(recorded | someone looks) into a presence belief.

    P(recorded) = P(present) x P(detect), so P(present) = P(recorded) / P(detect),
    capped below 1 because the model never sees a confirmed absence.
    """
    p_detect = _clip(p_detect)
    if p_detect <= 0.0:
        return 0.0
    return min(cap, _clip(p_find) / p_detect)


def observer_detectability(
    p_species: float,
    skill_logit: float = 0.0,
    floor: float = 0.01,
    cap: float = 0.99,
) -> float:
    """Adjust a species' base detectability by an observer's taxon-group skill offset
    in log-odds space: logit(p_{u,s}) = logit(p_species) + skill_logit.

    When ``skill_logit`` is 0, returns the clipped species detectability unchanged.
    """
    p = _clip(p_species)
    if skill_logit == 0.0:
        return p
    p = min(max(p, floor), cap)
    z = math.log(p / (1.0 - p)) + float(skill_logit)
    out = 1.0 / (1.0 + math.exp(-z))
    return min(max(out, floor), cap)
