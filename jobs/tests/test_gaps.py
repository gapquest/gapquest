import polars as pl
from gapquest_jobs.gaps import GapParams, cell_summary, score_gaps
from gapquest_jobs.grid import add_cells

from .conftest import LAT0, cell_point

BASE_X, BASE_Y = 4000, 4500
RING = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]


def ring_records(centre_effort: int) -> list[tuple[int, int, int, int]]:
    """Species 1 is seen in all 8 neighbours of the centre cell; species 2 is a
    common filler seen everywhere, including `centre_effort` times in the centre."""
    rows = [(1, BASE_X + dx, BASE_Y + dy, 2) for dx, dy in RING]
    rows += [(2, BASE_X + dx, BASE_Y + dy, 6) for dx, dy in RING]
    rows += [(2, BASE_X, BASE_Y, centre_effort)]
    return rows


def gap_at_centre(gaps: pl.DataFrame, species: int) -> float:
    row = gaps.filter(
        (pl.col("species_key") == species) & (pl.col("cx") == BASE_X) & (pl.col("cy") == BASE_Y)
    )
    return row["gap"][0] if row.height else 0.0


def test_point_lands_in_expected_cell():
    lat, lon = cell_point(BASE_X, BASE_Y)
    df = add_cells(pl.DataFrame({"lat": [lat], "lon": [lon]}), LAT0)
    assert (df["cx"][0], df["cy"][0]) == (BASE_X, BASE_Y)


def test_under_surveyed_cell_has_high_gap(make_records):
    gaps = score_gaps(make_records(ring_records(centre_effort=1)), LAT0)
    assert gap_at_centre(gaps, 1) > 0.5


def test_well_surveyed_cell_has_low_gap(make_records):
    low = gap_at_centre(score_gaps(make_records(ring_records(centre_effort=1)), LAT0), 1)
    high = gap_at_centre(score_gaps(make_records(ring_records(centre_effort=60)), LAT0), 1)
    assert high < 0.1 < low


def test_recorded_pairs_are_never_gaps(make_records):
    records = make_records(ring_records(centre_effort=3))
    gaps = score_gaps(records, LAT0)
    recorded = add_cells(records, LAT0).select("species_key", "cx", "cy").unique()
    assert gaps.join(recorded, on=["species_key", "cx", "cy"]).height == 0


def test_cells_without_effort_are_skipped(make_records):
    gaps = score_gaps(
        make_records(ring_records(centre_effort=1)), LAT0, GapParams(min_cell_effort=1)
    )
    # Cells two steps out have no records at all, so they must not appear.
    assert gaps.filter((pl.col("cx") - BASE_X).abs() > 1).height == 0


def test_rare_species_dropped(make_records):
    rows = ring_records(centre_effort=1) + [(99, BASE_X + 1, BASE_Y, 1)]
    gaps = score_gaps(make_records(rows), LAT0, GapParams(min_species_records=3))
    assert 99 not in gaps["species_key"].to_list()


def test_cell_summary_counts(make_records):
    records = make_records(ring_records(centre_effort=1))
    gaps = score_gaps(records, LAT0)
    cells = cell_summary(records, gaps, LAT0)
    centre = cells.filter((pl.col("cx") == BASE_X) & (pl.col("cy") == BASE_Y))
    assert centre["records"][0] == 1
    assert centre["expected_new_species"][0] > 0.5


def test_effort_by_class_ignores_other_groups():
    """A plant common in the neighbours, absent from a centre cell full of bird
    records. Counting all records as effort says the plant was ruled out; counting
    only plant records says nobody looked for it."""
    rows = []
    for dx, dy in RING:
        lat, lon = cell_point(BASE_X + dx, BASE_Y + dy)
        rows += [(1, lat, lon, "Plants"), (3, lat, lon, "Plants")]
    lat, lon = cell_point(BASE_X, BASE_Y)
    rows += [(2, lat, lon, "Aves")] * 80 + [(3, lat, lon, "Plants")]
    records = pl.DataFrame(rows, schema=["species_key", "lat", "lon", "class_name"], orient="row")

    all_effort = gap_at_centre(score_gaps(records, LAT0, GapParams()), 1)
    plant_effort = gap_at_centre(score_gaps(records, LAT0, GapParams(effort_group="class_name")), 1)
    assert plant_effort > 5 * all_effort
