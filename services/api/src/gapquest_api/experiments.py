"""Online experiments for the pilot (see docs/system-design.md, section 6).

An experiment is defined here, in code, so its design is fixed in git before any
result is seen. It runs only when its name is listed in the GAPQUEST_EXPERIMENTS
environment variable (comma-separated), so it can be switched on for the pilot
and off again without a code change.

Two kinds:

* `interleave`: every list mixes two rankers by team-draft interleaving
  (gapquest_ml.interleaving). Everyone is in it; the arm is "interleaved".
* `split`: each person gets one arm, from a hash of the experiment name and their
  random install id. The same id always gets the same arm, and nothing is stored
  to remember it.

Every logged event carries the person's arms, so each outcome can be traced to
the experiment conditions it happened under.
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
from dataclasses import dataclass
from typing import Literal

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Experiment:
    name: str
    kind: Literal["interleave", "split"]
    arms: tuple[str, ...]
    claim: str


EXPERIMENTS: dict[str, Experiment] = {
    e.name: e
    for e in (
        # Claim N1: value-of-information ranking teaches more per person than the
        # transparent weighted score. Arms are the two rankers being interleaved.
        Experiment("ranker-2027", "interleave", ("voi", "weighted"), "N1"),
        # Claim N4 (exploratory: a small pilot rarely puts two people on one gap).
        # "on": quests other people hold are worth less to the VOI ranker.
        Experiment("coordination-2027", "split", ("off", "on"), "N4"),
    )
}


def active(env: str | None = None) -> list[Experiment]:
    """The experiments switched on in GAPQUEST_EXPERIMENTS, in the order defined above."""
    raw = os.environ.get("GAPQUEST_EXPERIMENTS", "") if env is None else env
    names = {n.strip() for n in raw.split(",") if n.strip()}
    for unknown in sorted(names - EXPERIMENTS.keys()):
        log.warning("GAPQUEST_EXPERIMENTS names an unknown experiment: %s", unknown)
    return [e for e in EXPERIMENTS.values() if e.name in names]


def split_arm(experiment: Experiment, client_id: str) -> str:
    """The arm of a split experiment for this install id: stable, roughly even."""
    digest = hashlib.sha256(f"{experiment.name}:{client_id}".encode()).digest()
    return experiment.arms[int.from_bytes(digest[:8], "big") % len(experiment.arms)]


def arms_for(client_id: str, experiments: list[Experiment]) -> dict[str, str]:
    """The person's arm in each active experiment."""
    return {
        e.name: "interleaved" if e.kind == "interleave" else split_arm(e, client_id)
        for e in experiments
    }


def list_rng(list_id: str) -> random.Random:
    """The coin flips of one interleaved list, seeded by its id so it can be rebuilt."""
    return random.Random(list_id)
