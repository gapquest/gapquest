import random

import pytest
from gapquest_ml.interleaving import team_draft


def items(*ids):
    return [{"id": i} for i in ids]


def test_each_ranker_contributes_and_no_item_repeats():
    a = items(1, 2, 3, 4, 5)
    b = items(5, 4, 3, 2, 1)
    out = team_draft({"voi": a, "weighted": b}, 4, random.Random(0))
    ids = [q["id"] for q in out]
    assert len(ids) == len(set(ids)) == 4
    teams = [q["team"] for q in out]
    assert teams.count("voi") == teams.count("weighted") == 2


def test_each_team_picks_its_own_best_free_item():
    out = team_draft({"voi": items(1, 2, 3), "weighted": items(1, 9, 8)}, 3, random.Random(1))
    by_team = {}
    for q in out:
        by_team.setdefault(q["team"], []).append(q["id"])
    # Whoever went first took 1; the other team skips it and takes its next item.
    if by_team["voi"][0] == 1:
        assert by_team["weighted"][0] == 9
    else:
        assert by_team["weighted"][0] == 1 and by_team["voi"][0] == 2


def test_team_counts_stay_balanced_over_many_lists():
    rng = random.Random(42)
    firsts = [
        team_draft({"voi": items(1, 2), "weighted": items(3, 4)}, 4, rng)[0]["team"]
        for _ in range(400)
    ]
    assert 160 < firsts.count("voi") < 240  # a fair coin decides who starts


def test_short_list_is_filled_from_the_other_ranker():
    out = team_draft({"voi": items(1), "weighted": items(2, 3, 4)}, 4, random.Random(3))
    assert sorted(q["id"] for q in out) == [1, 2, 3, 4]
    assert [q["team"] for q in out if q["id"] in (3, 4)] == ["weighted", "weighted"]


def test_same_seed_gives_the_same_list():
    lists = {"voi": items(1, 2, 3, 4), "weighted": items(4, 3, 2, 1)}
    assert team_draft(lists, 4, random.Random(7)) == team_draft(lists, 4, random.Random(7))


def test_needs_exactly_two_rankers():
    with pytest.raises(ValueError):
        team_draft({"voi": items(1)}, 1, random.Random(0))
