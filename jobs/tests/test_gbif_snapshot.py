import httpx
import polars as pl
import pytest
from gapquest_jobs.gbif import COLUMNS
from gapquest_jobs.gbif_snapshot import Snapshot, backbone_keys, query, to_backbone
from gapquest_jobs.regions import get_region


def test_snapshot_doi_and_paths():
    snap = Snapshot(
        "2026-12-01",
        "GBIF.org (1 December 2026) GBIF Occurrence Download https://doi.org/10.15468/dl.kbnnz3",
    )
    assert snap.doi == "10.15468/dl.kbnnz3"
    assert snap.files.endswith("/occurrence/2026-12-01/occurrence.parquet/*")


def _row(**kw):
    row = {
        "gbifid": "1",
        "specieskey": "59R5F",
        "species": "Tursiops truncatus",
        "scientificname": "Tursiops truncatus (Montagu, 1821)",
        "kingdom": "Animalia",
        "class": "Mammalia",
        "decimallatitude": 40.0,
        "decimallongitude": -74.5,
        "year": 2025,
        "datasetkey": "d1",
        "countrycode": "US",
        "occurrencestatus": "DETECTED",
        "basisofrecord": "HUMAN_OBSERVATION",
        "coordinateuncertaintyinmeters": 30.0,
        "issue": [],
    }
    row.update(kw)
    return row


def test_query_applies_the_search_api_filters(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    rows = [
        _row(gbifid="1"),  # kept
        _row(gbifid="2", occurrencestatus="PRESENT"),  # kept: the older name
        _row(gbifid="3", countrycode="CA"),
        _row(gbifid="4", occurrencestatus="ABSENT"),
        _row(gbifid="5", basisofrecord="PRESERVED_SPECIMEN"),
        _row(gbifid="6", coordinateuncertaintyinmeters=5000.0),
        _row(gbifid="7", coordinateuncertaintyinmeters=None),
        _row(gbifid="8", issue=["ZERO_COORDINATE"]),
        _row(gbifid="9", issue=["COORDINATE_ROUNDED"]),  # kept: not a geospatial issue
        _row(gbifid="10", year=2010),
        _row(gbifid="11", decimallongitude=-80.0),  # outside the box
        _row(gbifid="12", species=None),
    ]
    path = tmp_path / "part.parquet"
    pl.DataFrame(rows).write_parquet(path)
    sql = query([get_region("us-nj")], 2017, 2026, str(path))
    got = duckdb.connect().sql(sql).pl()
    assert sorted(got["gbif_id"].to_list()) == [1, 2, 9]
    assert got["snapshot_species_key"][0] == "59R5F"
    assert got["scientific_name"][0] == "Tursiops truncatus"


def test_backbone_keys_use_known_names_then_the_match_service(monkeypatch):
    import gapquest_jobs.gbif_snapshot as gs

    monkeypatch.setattr(gs, "MATCH_PAUSE", 0)
    asked = []

    def handler(request):
        if request.url.path == "/v1/occurrence/42":
            asked.append(request.url.path)
            return httpx.Response(200, json={"speciesKey": 2427008})  # Lithobates clamitans
        if request.url.path.startswith("/v1/occurrence/"):
            asked.append(request.url.path)
            return httpx.Response(200, json={"speciesKey": None, "familyKey": 2877})
        if request.url.path == "/v1/species/search":
            asked.append("search " + request.url.params["q"])
            assert request.url.params["highertaxonKey"] == "2877"
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"canonicalName": "Accipiter cooperii", "speciesKey": 2480621},
                        {"canonicalName": "Falco cooperii", "speciesKey": 2480621},
                        {"canonicalName": "Buteo lineatus", "speciesKey": 2480529},
                    ]
                },
            )
        name = request.url.params["name"]
        asked.append(name)
        if name == "Mobula birostris":
            return httpx.Response(200, json={"matchType": "EXACT", "speciesKey": 9548142})
        return httpx.Response(200, json={"matchType": "HIGHERRANK", "speciesKey": None})

    known = pl.DataFrame(
        {
            "scientific_name": ["Tursiops truncatus", "Tursiops truncatus", "Gone sp"],
            "species_key": [2440447, 2440447, None],
        },
        schema={"scientific_name": pl.Utf8, "species_key": pl.Int64},
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    names = [
        "Tursiops truncatus",
        "Mobula birostris",
        "Nomen nudum",
        "Gone sp",
        "Aquarana clamitans",
        "Astur cooperii",
    ]
    samples = {"Aquarana clamitans": 42, "Astur cooperii": 43}
    keys = backbone_keys(names, client, known, samples=samples)
    got = dict(keys.iter_rows())
    assert got == {
        "Tursiops truncatus": 2440447,
        "Gone sp": None,  # looked up before without a match: not asked again
        "Mobula birostris": 9548142,
        "Nomen nudum": None,  # no match and no sample record
        "Aquarana clamitans": 2427008,  # renamed genus: the API's key for its record
        "Astur cooperii": 2480621,  # record stops at genus: same epithet, same family
    }
    assert sorted(asked) == sorted(
        [
            "Mobula birostris",
            "Nomen nudum",
            "Aquarana clamitans",
            "/v1/occurrence/42",
            "Astur cooperii",
            "/v1/occurrence/43",
            "search cooperii",
        ]
    )


def test_to_backbone_drops_and_counts_unmatched_records():
    records = pl.DataFrame(
        {
            "gbif_id": [1, 2, 3],
            "snapshot_species_key": ["A", "A", "B"],
            "scientific_name": ["Sp a", "Sp a", "Sp b"],
            "kingdom": ["Plantae"] * 3,
            "class_name": ["Magnoliopsida"] * 3,
            "lat": [40.0] * 3,
            "lon": [-74.5] * 3,
            "year": [2025] * 3,
            "dataset_key": ["d"] * 3,
        }
    )
    keys = pl.DataFrame({"scientific_name": ["Sp a", "Sp b"], "species_key": [7, None]})
    out, stats = to_backbone(records, keys)
    assert out.schema == pl.Schema(COLUMNS)
    assert out["species_key"].to_list() == [7, 7]
    assert stats == {"records": 3, "records_unmatched": 1, "names": 2, "names_unmatched": 1}
