import pytest
from gapquest_ml.voi import expected_info_gain, presence_from_find
from gapquest_ml.voi_ranking import VoiWeights, p_go, rank_quests_voi

LAT, LON = 40.36, -74.67


def quest(i: int, species: int, p_find: float, dlat: float = 0.0, group: str = "Plants"):
    return {
        "id": f"q{i}",
        "species_key": species,
        "taxon_group": group,
        "lat": LAT + dlat,
        "lon": LON,
        "p_find": p_find,
    }


def test_presence_from_find():
    assert presence_from_find(0.1, 0.5) == pytest.approx(0.2)
    assert presence_from_find(0.9, 0.5) == pytest.approx(0.95)  # capped
    assert presence_from_find(0.2, 0.0) == 0.0


def test_uncertain_quest_beats_near_certain_one():
    # p_find 0.25 -> P(present) 0.5 (most uncertain); 0.02 -> 0.04 (answer nearly known)
    ranked = rank_quests_voi([quest(1, 1, 0.02), quest(2, 2, 0.25)], LAT, LON)
    assert [q["id"] for q in ranked] == ["q2", "q1"]
    assert ranked[0]["info_gain"] == pytest.approx(expected_info_gain(0.5, 0.5), abs=1e-4)
    assert ranked[0]["why"] == "value"


def test_distance_and_radius():
    near, far = quest(1, 1, 0.2), quest(2, 2, 0.2, dlat=0.1)  # ~11 km north
    ranked = rank_quests_voi([far, near], LAT, LON, radius_km=25)
    assert [q["id"] for q in ranked] == ["q1", "q2"]
    assert ranked[1]["distance_km"] == pytest.approx(11.1, abs=0.2)
    assert rank_quests_voi([far], LAT, LON, radius_km=5) == []


def test_favourite_group_raises_p_go():
    w = VoiWeights()
    assert p_go(2.0, True, w) == pytest.approx(min(1.0, p_go(2.0, False, w) * w.taste_boost))
    birds = quest(1, 1, 0.2, group="Birds")
    plants = quest(2, 2, 0.2, group="Plants")
    assert rank_quests_voi([plants, birds], LAT, LON, favourite_groups=["Birds"])[0]["id"] == "q1"


def test_same_species_is_spread_out():
    same = [quest(i, 7, 0.25, dlat=0.001 * i) for i in range(3)]
    other = quest(9, 8, 0.15, dlat=0.002)
    ranked = rank_quests_voi([*same, other], LAT, LON)
    # The second copy of species 7 is discounted below the different species.
    assert [q["species_key"] for q in ranked[:2]] == [7, 8]
    assert ranked == sorted(ranked, key=lambda q: q["score"], reverse=True)


def test_limit():
    quests = [quest(i, i, 0.1 + 0.01 * i) for i in range(10)]
    assert len(rank_quests_voi(quests, LAT, LON, limit=4)) == 4


def test_per_quest_detectability_is_used():
    # Same p_find; a species that is easy to spot gives a more informative visit.
    easy = {**quest(1, 1, 0.1), "p_detect": 0.4}
    hard = {**quest(2, 2, 0.1), "p_detect": 0.12}
    ranked = rank_quests_voi([hard, easy], LAT, LON)
    assert ranked[0]["id"] == "q1"
    assert ranked[0]["info_gain"] == pytest.approx(
        expected_info_gain(presence_from_find(0.1, 0.4), 0.4), abs=1e-4
    )


def test_misses_lower_presence_with_the_bayes_update():
    from gapquest_ml.voi import posterior_after_miss

    fresh = {**quest(1, 1, 0.2), "p_detect": 0.6}
    searched = {**quest(2, 2, 0.2), "p_detect": 0.6, "misses": 2}
    ranked = {q["id"]: q for q in rank_quests_voi([fresh, searched], LAT, LON)}
    p0 = presence_from_find(0.2, 0.6)
    expected = posterior_after_miss(posterior_after_miss(p0, 0.6), 0.6)
    assert ranked["q2"]["p_present"] == pytest.approx(expected, abs=1e-4)
    assert ranked["q2"]["p_present"] < ranked["q1"]["p_present"]


def test_coordination_moves_a_held_quest_down_and_says_so():
    from gapquest_ml.voi_ranking import rank_quests_voi as rank

    quests = [
        {
            "id": "a",
            "species_key": 1,
            "lat": 40.0,
            "lon": -74.5,
            "p_find": 0.2,
            "taxon_group": "Birds",
        },
        {
            "id": "b",
            "species_key": 2,
            "lat": 40.0,
            "lon": -74.5,
            "p_find": 0.15,
            "taxon_group": "Birds",
        },
    ]
    alone = rank(quests, 40.0, -74.5)
    assert [q["id"] for q in alone] == ["a", "b"] and "holders" not in alone[0]
    crowded = rank(quests, 40.0, -74.5, holders={"a": 3})
    assert [q["id"] for q in crowded] == ["b", "a"]
    assert {q["id"]: q["holders"] for q in crowded} == {"a": 3, "b": 0}
    # Nobody holding anything changes nothing but the count.
    same = rank(quests, 40.0, -74.5, holders={})
    assert [(q["id"], q["score"]) for q in same] == [(q["id"], q["score"]) for q in alone]


def test_skill_offsets_personalise_without_changing_presence_belief():
    from gapquest_ml.voi import observer_detectability

    bird = {**quest(1, 1, 0.2, group="Birds"), "p_detect": 0.5}
    plant = {**quest(2, 2, 0.2, group="Plants"), "p_detect": 0.5}
    base = rank_quests_voi([bird, plant], LAT, LON)
    assert rank_quests_voi([bird, plant], LAT, LON, skill_offsets={}) == base

    birder = rank_quests_voi(
        [bird, plant], LAT, LON, skill_offsets={"Birds": 1.2, "Plants": -0.8}
    )
    botanist = rank_quests_voi(
        [bird, plant], LAT, LON, skill_offsets={"Birds": -0.8, "Plants": 1.2}
    )
    assert [q["id"] for q in birder] == ["q1", "q2"]
    assert [q["id"] for q in botanist] == ["q2", "q1"]
    # Cell presence belief depends on population detectability, not who is looking.
    assert birder[0]["p_present"] == pytest.approx(presence_from_find(0.2, 0.5), abs=1e-4)
    p_bird = observer_detectability(0.5, 1.2)
    assert birder[0]["info_gain"] == pytest.approx(
        expected_info_gain(presence_from_find(0.2, 0.5), p_bird), abs=1e-4
    )
