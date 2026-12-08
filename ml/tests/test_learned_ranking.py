import math

import pytest
from gapquest_ml import FEATURES, RankerModel, features, rank_quests_learned, rank_quests_voi

P_FIND = FEATURES.index("p_find")
DIST = FEATURES.index("log_distance_km")


def _model(trees, passed=True):
    return RankerModel(
        {
            "format": "gapquest-ranker/1",
            "features": list(FEATURES),
            "lightgbm": {"tree_info": [{"tree_structure": t} for t in trees]},
            "gate": {"passed": passed},
        }
    )


def _split(feature, threshold, left, right, missing="None", default_left=True):
    return {
        "split_feature": feature,
        "threshold": threshold,
        "decision_type": "<=",
        "missing_type": missing,
        "default_left": default_left,
        "left_child": {"leaf_value": left},
        "right_child": {"leaf_value": right},
    }


def _quest(i, p_find, lat=40.0, species=None, group="Plants"):
    return {
        "id": f"us-nj:{i}:0:{species or i}",
        "region": "us-nj",
        "species_key": species or i,
        "taxon_group": group,
        "lat": lat,
        "lon": -74.5,
        "p_find": p_find,
        "p_detect": 0.5,
        "gap": 0.3,
        "psi": 0.4,
        "effort": 3,
        "region_records": 50,
    }


def test_features_follow_the_feature_list():
    q = {"p_find": 0.2, "distance_km": math.e - 1, "taxon_group": "Birds", "favourite": True}
    x = features(q)
    assert len(x) == len(FEATURES)
    assert x[P_FIND] == 0.2 and x[DIST] == pytest.approx(1.0)
    assert x[FEATURES.index("group_birds")] == 1.0 and x[FEATURES.index("group_plants")] == 0.0
    assert x[FEATURES.index("favourite")] == 1.0
    assert x[FEATURES.index("p_detect")] == 0.5  # missing -> typical detectability


def test_tree_walk_and_missing_values():
    m = _model([_split(P_FIND, 0.1, -1.0, 1.0), _split(P_FIND, 0.5, 0.0, 2.0)])
    x = [0.0] * len(FEATURES)
    assert m.predict(x) == -1.0
    x[P_FIND] = 0.3
    assert m.predict(x) == 1.0
    x[P_FIND] = 0.9
    assert m.predict(x) == 3.0
    nan = _model([_split(P_FIND, 0.1, -1.0, 1.0, missing="NaN", default_left=False)])
    x[P_FIND] = float("nan")
    assert nan.predict(x) == 1.0


def test_bad_model_files_are_refused():
    with pytest.raises(ValueError):
        RankerModel({"format": "other", "features": list(FEATURES), "lightgbm": {}})
    with pytest.raises(ValueError):
        RankerModel(
            {"format": "gapquest-ranker/1", "features": ["x"], "lightgbm": {"tree_info": []}}
        )
    assert not _model([], passed=False).passed_gate


def test_learned_order_follows_the_model_and_keeps_why():
    quests = [_quest(1, 0.05), _quest(2, 0.3), _quest(3, 0.6)]
    # A model that prefers LOW p_find: the reverse of what it sees.
    model = _model([_split(P_FIND, 0.1, 2.0, 0.0), _split(P_FIND, 0.4, 1.0, 0.0)])
    ranked = rank_quests_learned(quests, 40.0, -74.5, model)
    assert [q["species_key"] for q in ranked] == [1, 2, 3]
    assert all(q["why"] in {"value", "near", "taste"} for q in ranked)
    assert all(0 < q["score"] <= 1 for q in ranked)
    assert "voi_value" not in ranked[0] and "favourite" not in ranked[0]
    # Same keys as the VOI ranker's answer.
    assert set(ranked[0]) == set(rank_quests_voi(quests, 40.0, -74.5)[0])


def test_learned_ranker_keeps_species_variety_and_radius():
    quests = [_quest(1, 0.6, species=7), _quest(2, 0.6, species=7), _quest(3, 0.2, species=8)]
    quests.append(_quest(4, 0.9, lat=45.0))  # far away
    model = _model([_split(P_FIND, 0.4, 0.0, 0.5)])  # small edge for high p_find
    ranked = rank_quests_learned(quests, 40.0, -74.5, model, radius_km=25)
    assert [q["species_key"] for q in ranked] == [7, 8, 7]  # repeat species pushed down
    assert rank_quests_learned([], 40.0, -74.5, model) == []


def test_only_the_best_voi_candidates_are_scored():
    # The model prefers low p_find, but only the 2 best VOI candidates are eligible.
    quests = [_quest(1, 0.02), _quest(2, 0.3), _quest(3, 0.4)]
    model = _model([_split(P_FIND, 0.1, 5.0, 0.0)])
    ranked = rank_quests_learned(quests, 40.0, -74.5, model, candidates=2)
    assert 1 not in {q["species_key"] for q in ranked} and len(ranked) == 2
