import pytest
from gapquest_ml import RankWeights, haversine_km, rank_quests


def q(id_, lat, lon, gap, group="Birds", recs=100):
    return {
        "id": id_,
        "lat": lat,
        "lon": lon,
        "gap": gap,
        "taxon_group": group,
        "region_records": recs,
    }


def test_haversine_known_distance():
    # Newark to Trenton is roughly 72 km.
    assert haversine_km(40.7357, -74.1724, 40.2206, -74.7597) == pytest.approx(75, abs=5)


def test_radius_filters():
    out = rank_quests(
        [q("near", 40.0, -74.0, 0.5), q("far", 41.0, -74.0, 0.9)], 40.0, -74.0, radius_km=25
    )
    assert [r["id"] for r in out] == ["near"]


def test_value_beats_small_distance_difference():
    out = rank_quests([q("a", 40.0, -74.0, 0.2), q("b", 40.01, -74.0, 0.9)], 40.0, -74.0)
    assert out[0]["id"] == "b" and out[0]["why"] == "value"


def test_favourite_group_breaks_tie():
    out = rank_quests(
        [q("bird", 40.0, -74.0, 0.5), q("plant", 40.0, -74.0, 0.5, "Plants")],
        40.0,
        -74.0,
        favourite_groups=["Plants"],
    )
    assert out[0]["id"] == "plant"


def test_limit_and_fields():
    out = rank_quests(
        [q(str(i), 40.0, -74.0, i / 10) for i in range(10)],
        40.0,
        -74.0,
        limit=3,
        weights=RankWeights(),
    )
    assert len(out) == 3 and {"distance_km", "score", "why"} <= out[0].keys()
