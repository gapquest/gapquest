import json

import polars as pl
import pytest
from gapquest_jobs.cli import main
from gapquest_jobs.load import cell_rows, quest_rows
from gapquest_jobs.regions import get_region
from gapquest_jobs.validate import DataCheckError, check_quests, check_records

NJ = get_region("us-nj")


def _records(n=50, **over):
    frame = pl.DataFrame(
        {
            "gbif_id": list(range(1, n + 1)),
            "species_key": [7] * n,
            "scientific_name": ["Sp"] * n,
            "lat": [40.3] * n,
            "lon": [-74.6] * n,
            "year": [2024] * n,
        }
    )
    return frame.with_columns(**over) if over else frame


def _quests(**over):
    frame = pl.DataFrame(
        {
            "id": ["us-nj:1:2:7", "us-nj:1:3:7"],
            "region": ["us-nj", "us-nj"],
            "species_key": [7, 7],
            "taxon_group": ["Birds", "Birds"],
            "lat": [40.3, 40.31],
            "lon": [-74.6, -74.6],
            "gap": [0.2, 0.3],
            "psi": [0.4, 0.5],
            "p_find": [0.1, None],
            "p_detect": [0.5, None],
            "info_gain": [0.4, None],
            "points": [10, 100],
        }
    )
    return frame.with_columns(**over) if over else frame


def test_good_data_passes():
    check_records(_records(), NJ, 2017, 2026, previous=50)
    check_quests(_quests(), NJ)


@pytest.mark.parametrize(
    "over",
    [
        {"lat": pl.lit(10.0)},  # outside New Jersey
        {"year": pl.lit(2030)},  # outside the requested years
        {"gbif_id": pl.lit(1)},  # duplicated record ids
        {"species_key": pl.lit(0)},
    ],
)
def test_bad_records_fail(over):
    with pytest.raises(DataCheckError):
        check_records(_records(**over), NJ, 2017, 2026)


def test_record_count_must_stay_within_half_of_last_run():
    check_records(_records(60), NJ, previous=100)  # -40%: fine
    with pytest.raises(DataCheckError, match="failed download"):
        check_records(_records(40), NJ, previous=100)  # -60%


@pytest.mark.parametrize(
    "over",
    [
        {"gap": pl.lit(1.5)},
        {"p_find": pl.lit(-0.1)},
        {"points": pl.lit(150)},
        {"id": pl.lit("us-nj:1:2:7")},  # duplicated
        {"id": pl.Series(["us-ma:1:2:7", "us-nj:1:3:7"])},  # another region's id
    ],
)
def test_bad_quests_fail(over):
    with pytest.raises(DataCheckError):
        check_quests(_quests(**over), NJ)


def test_no_quests_fails():
    with pytest.raises(DataCheckError, match="at least one quest"):
        check_quests(_quests().head(0), NJ)


def test_refresh_runs_the_checks(tmp_path, make_records):
    # Synthetic records sit near (0, 0), far outside New Jersey: refresh must refuse
    # them and publish nothing.
    path = tmp_path / "records.parquet"
    make_records([(1, 0, 0, 20)]).write_parquet(path)
    with pytest.raises(DataCheckError):
        main(["refresh", "--records", str(path), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out" / "us-nj" / "quests.json").exists()


def test_load_rows_carry_cell_and_geography():
    quest = json.loads(
        '{"id":"us-nj:-3:12:7","region":"us-nj","species_key":7,"scientific_name":"Sp",'
        '"common_name":null,"taxon_group":"Birds","lat":40.1,"lon":-74.2,"gap":0.2,'
        '"psi":0.4,"effort":1.0,"region_records":5,"points":50,"p_find":0.1,'
        '"p_detect":0.5,"info_gain":0.3}'
    )
    (row,) = quest_rows([quest], run_id=9)
    assert row[0] == "us-nj:-3:12:7" and row[-1] == 9
    # With the habitat_note column (after its migration), the note comes last.
    (with_note,) = quest_rows([{**quest, "habitat_note": "Good habitat"}], 9, notes=True)
    assert with_note[:-1] == row and with_note[-1] == "Good habitat"
    assert row[6] == "SRID=4326;POINT(-74.2 40.1)"
    assert (row[12], row[13]) == (-3, 12)
    cells = pl.DataFrame(
        {
            "cx": [1],
            "cy": [2],
            "records": [3],
            "species_recorded": [2],
            "expected_new_species": [0.5],
            "lat": [40.0],
            "lon": [-74.0],
        }
    )
    assert cell_rows(cells, "us-nj", 9) == [
        ("us-nj", 1, 2, "SRID=4326;POINT(-74.0 40.0)", 3, 2, 0.5, 9)
    ]
