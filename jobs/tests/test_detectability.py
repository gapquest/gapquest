import polars as pl
import pytest
from gapquest_jobs.detectability import (
    DetectParams,
    add_detectability,
    detectability_report,
    fit_detectability,
    repeat_pairs,
)

from .conftest import LAT0, cell_point


def _rec(rows):
    out = []
    for species, cx, year, cls in rows:
        lat, lon = cell_point(4000 + cx, 4500)
        out.append((species, lat, lon, year, cls))
    return pl.DataFrame(
        out, schema=["species_key", "lat", "lon", "year", "class_name"], orient="row"
    )


def _visits(year, cx, n=5):
    return [(999, cx, year, "Aves")] * n  # filler records so the cell counts as revisited


def test_repeat_pairs_needs_known_presence_and_a_revisit():
    rows = [(1, 0, 2020, "Aves"), (2, 1, 2020, "Aves")]
    rows += _visits(2021, 0) + [(1, 0, 2021, "Aves")]  # cell 0 revisited, species 1 again
    rows += [(2, 1, 2021, "Aves")]  # cell 1 not revisited enough
    pairs = repeat_pairs(_rec(rows), 2021, LAT0)
    assert pairs.filter(pl.col("species_key") == 1)["label"].to_list() == [1]
    assert pairs.filter(pl.col("species_key") == 2).is_empty()


def test_species_rates_shrink_toward_their_group():
    rows = []
    for cx in range(10):  # species 1 lives in 10 cells, re-found in every one
        rows += [(1, cx, 2020, "Aves")] + _visits(2021, cx) + [(1, cx, 2021, "Aves")]
    for cx in range(10, 12):  # species 2: 2 cells, never re-found
        rows += [(2, cx, 2020, "Aves")] + _visits(2021, cx)
    det = fit_detectability(_rec(rows), 2021, LAT0, DetectParams(window=1, prior_strength=5))
    p = dict(det.species.select("species_key", "p_detect").iter_rows())
    assert p[1] > 0.8 and 0.01 < p[2] < 0.6  # few pairs: pulled up toward the group
    raw = fit_detectability(_rec(rows), 2021, LAT0, DetectParams(window=1, prior_strength=0))
    assert dict(raw.species.select("species_key", "p_detect").iter_rows())[2] == pytest.approx(0.01)


def test_add_detectability_falls_back_for_unseen_species():
    rows = []
    for cx in range(4):
        rows += [(1, cx, 2020, "Aves")] + _visits(2021, cx) + [(1, cx, 2021, "Aves")]
    rows += [(3, 9, 2021, "Insecta")]
    records = _rec(rows)
    gaps = pl.DataFrame({"species_key": [1, 3, 42], "cx": [0, 0, 0], "cy": [0, 0, 0]})
    out, summary = add_detectability(gaps, records, LAT0)
    assert out["p_detect"].null_count() == 0
    assert summary["species_estimated"] >= 1


def test_report_compares_arms():
    from .test_evaluate import _records

    report = detectability_report(_records(), LAT0, 2022)
    arms = {a["arm"] for a in report["arms"]}
    assert {"fixed_0.5", "overall", "group", "species_m5"} <= arms
    fixed = next(a for a in report["arms"] if a["arm"] == "fixed_0.5")
    assert fixed["brier"] == pytest.approx(0.25)
