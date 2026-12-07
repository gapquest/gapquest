import sqlite3

import polars as pl
import pytest
from gapquest_jobs.cli import main
from gapquest_jobs.grid import add_cells
from gapquest_jobs.reports import export_darwin_core, load_reports, targeted_detectability

from .conftest import LAT0, cell_point

COLS = (
    "id, created_at, quest_id, region, species_key, cx, cy, outcome, minutes, "
    "distance_m, on_site, client_id"
)


def _db(path, rows):
    with sqlite3.connect(path) as db:
        db.execute(f"create table reports ({COLS})")
        db.executemany(f"insert into reports ({COLS}) values ({', '.join('?' * 12)})", rows)
    return path


def _row(i, species, cx, cy, outcome, on_site=1):
    return (
        f"r{i}",
        "2026-06-01T10:00:00+00:00",
        f"us-nj:{cx}:{cy}:{species}",
        "us-nj",
        species,
        cx,
        cy,
        outcome,
        20,
        150 if on_site else 5000,
        on_site,
        "install-0001",
    )


def _records():
    lat, lon = cell_point(4000, 4500)
    return pl.DataFrame({"species_key": [7], "lat": [lat], "lon": [lon], "year": [2024]})


def _cell():
    cell = add_cells(_records(), LAT0, 1.0)
    return int(cell["cx"][0]), int(cell["cy"][0])


def test_missing_file_gives_no_reports(tmp_path):
    assert load_reports(tmp_path / "none.sqlite").height == 0


def test_targeted_level_moves_from_the_prior_with_evidence(tmp_path):
    cx, cy = _cell()
    rows = [_row(i, 7, cx, cy, "found") for i in range(30)]
    rows += [_row(100, 7, cx, cy, "not_found", on_site=0)]  # off site: ignored
    rows += [_row(101, 8, cx, cy, "not_found")]  # species not known there: ignored
    reports = load_reports(_db(tmp_path / "r.sqlite", rows))
    out = targeted_detectability(reports, _records(), LAT0)
    assert out["known_present_searches"] == 30 and out["found"] == 30
    assert out["level"] == pytest.approx((30 + 20 * 0.5) / (30 + 20))
    none = targeted_detectability(reports.head(0), _records(), LAT0)
    assert none["level"] == 0.5


def test_darwin_core_export_uses_cell_centres_and_no_ids(tmp_path):
    cx, cy = _cell()
    rows = [
        _row(1, 7, cx, cy, "found"),
        _row(2, 7, cx, cy, "not_found"),
        _row(3, 7, cx, cy, "not_found", on_site=0),
    ]
    reports = load_reports(_db(tmp_path / "r.sqlite", rows))
    quests = pl.DataFrame({"species_key": [7], "scientific_name": ["Sp seven"]})
    dwc = export_darwin_core(reports, quests, LAT0)
    assert dwc.height == 2
    assert sorted(dwc["occurrenceStatus"].to_list()) == ["absent", "present"]
    assert set(dwc["scientificName"]) == {"Sp seven"}
    assert "client_id" not in dwc.columns and dwc["coordinateUncertaintyInMeters"][0] == 710


def test_export_command(tmp_path, capsys):
    cx, cy = _cell()
    db = _db(tmp_path / "r.sqlite", [_row(1, 7, cx, cy, "not_found")])
    quests = tmp_path / "quests.json"
    quests.write_text('{"quests": [{"species_key": 7, "scientific_name": "Sp seven"}]}')
    out = tmp_path / "dwc.csv"
    main(["export-reports", "--reports", str(db), "--quests", str(quests), "--out", str(out)])
    assert "1 absences" in capsys.readouterr().out
    assert pl.read_csv(out)["occurrenceStatus"].to_list() == ["absent"]
