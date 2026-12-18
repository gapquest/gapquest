import polars as pl
from gapquest_jobs.gaps import score_gaps
from gapquest_jobs.predict import predict_p_find
from gapquest_jobs.quests import build_quests
from gapquest_jobs.regions import get_region

from .conftest import LAT0
from .test_evaluate import _habitat_for, _records


def test_predict_p_find_and_voi_quests():
    records = _records().with_columns(
        pl.lit("Animalia").alias("kingdom"),
        pl.format("Species {}", "species_key").alias("scientific_name"),
    )
    gaps = predict_p_find(score_gaps(records, LAT0), records, LAT0, min_label_effort=1)
    assert gaps["p_find"].null_count() == 0
    assert gaps["p_find"].is_between(0, 1).all()

    quests = build_quests(gaps, records, get_region("us-nj"), min_p_find=0.0)
    assert quests["info_gain"].null_count() == 0
    # Points follow the information gain, not the hand-built gap score.
    by_gain = quests.sort("info_gain", descending=True)
    assert by_gain["points"].to_list() == sorted(by_gain["points"].to_list(), reverse=True)


def test_predict_p_find_skips_without_years():
    records = _records().drop("year")
    gaps = score_gaps(records, LAT0)
    out = predict_p_find(gaps, records, LAT0)
    assert out["p_find"].null_count() == out.height


def test_compare_rankers_reports_both():
    from gapquest_jobs.compare_rankers import CompareConfig, compare_rankers

    records = _records().with_columns(
        pl.lit("Animalia").alias("kingdom"),
        pl.format("Species {}", "species_key").alias("scientific_name"),
    )
    region = get_region("us-nj")
    cfg = CompareConfig(test_year=2022, k=5, radius_km=500, min_effort=1, users=20, min_gap=0.0)
    report = compare_rankers(records, region, cfg)
    assert set(report["rankers"]) == {"weighted", "voi_fixed", "voi"}
    for r in report["rankers"].values():
        assert r["users_with_quests"] > 0 and 0 <= r["hit_rate"] <= 1


def test_p_find_with_habitat_inputs():
    from gapquest_jobs.evaluate import add_features
    from gapquest_jobs.predict import train_p_find

    records = _records()
    habitat = _habitat_for(records)
    model = train_p_find(records, LAT0, min_label_effort=1, habitat=habitat)
    assert model.summary()["habitat"] and "land_wetland" in model.inputs
    gaps = score_gaps(records, LAT0)
    # Cells missing from the habitat table still get a prediction (regional mean).
    some = model.prepare(add_features(gaps, records, LAT0, 1.0), records, LAT0)
    assert model.features(some).shape == (some.height, len(model.inputs))
    out = predict_p_find(gaps, records, LAT0, model=model)
    assert out["p_find"].null_count() == 0 and out["p_find"].is_between(0, 1).all()
