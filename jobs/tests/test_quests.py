import json

import httpx
import polars as pl
from gapquest_jobs.cli import main
from gapquest_jobs.gaps import score_gaps
from gapquest_jobs.gbif import fetch_vernacular_names, iter_occurrences
from gapquest_jobs.quests import build_quests, taxon_group
from gapquest_jobs.regions import get_region

from .conftest import LAT0
from .test_gaps import ring_records


def test_taxon_groups():
    assert taxon_group("Animalia", "Aves") == "Birds"
    assert taxon_group("Plantae", "Magnoliopsida") == "Plants"
    assert taxon_group("Animalia", "Unknownia") == "Other life"


def test_build_quests(make_records):
    records = make_records(ring_records(centre_effort=1))
    gaps = score_gaps(records, LAT0)
    quests = build_quests(gaps, records, get_region("us-nj"), common_names={1: "Test Warbler"})
    assert quests.height >= 1
    top = quests.row(0, named=True)
    assert top["species_key"] == 1 and top["common_name"] == "Test Warbler"
    assert top["taxon_group"] == "Birds"
    assert 10 <= top["points"] <= 100
    assert top["id"].startswith("us-nj:")


def test_cli_with_local_records(tmp_path, make_records):
    rec_path = tmp_path / "records.parquet"
    make_records(ring_records(centre_effort=1)).write_parquet(rec_path)
    main(["refresh", "--skip-checks", "--records", str(rec_path), "--out", str(tmp_path / "out")])
    payload = json.loads((tmp_path / "out" / "us-nj" / "quests.json").read_text())
    assert payload["region"]["slug"] == "us-nj"
    assert payload["quests"]


def test_gbif_paging_and_parsing():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(dict(request.url.params))
        offset = int(request.url.params["offset"])
        results = [
            {
                "key": offset + 1,
                "speciesKey": 7,
                "species": "Sp a",
                "kingdom": "Plantae",
                "decimalLatitude": 40.1,
                "decimalLongitude": -74.5,
                "year": 2025,
            },
            {"key": offset + 2, "decimalLatitude": 40.1},  # no species: skipped
        ]
        return httpx.Response(200, json={"results": results, "endOfRecords": offset >= 300})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    rows = list(iter_occurrences(client, get_region("us-nj"), 2025, cap=10_000))
    assert len(rows) == 2 and len(calls) == 2
    assert calls[0]["gadmGid"] == "USA.31_1"
    assert pl.DataFrame(rows)["species_key"].to_list() == [7, 7]


def test_vernacular_names_prefers_english():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {"vernacularName": "Rotkehlchen", "language": "deu"},
                    {"vernacularName": "American Robin", "language": "eng"},
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert fetch_vernacular_names([1], client) == {1: "American Robin"}


def test_vernacular_names_prefers_gbif_choice_over_vote():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/vernacularNames"):
            subspecies = {"vernacularName": "Florida Key Deer", "language": "eng"}
            return httpx.Response(200, json={"results": [subspecies, subspecies]})
        return httpx.Response(200, json={"key": 2440965, "vernacularName": "white-tailed deer"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert fetch_vernacular_names([2440965], client) == {2440965: "White-tailed deer"}


def test_vernacular_names_prefers_inaturalist_then_tidies_gbif():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.inaturalist.org":
            q = request.url.params["q"]
            results = [
                {"name": "Pinus strobus x", "preferred_common_name": "hybrid pine"},
                {"name": "Pinus strobus", "preferred_common_name": "eastern white pine"},
            ]
            return httpx.Response(200, json={"results": results if q == "Pinus strobus" else []})
        if request.url.path.endswith("/species/2"):
            return httpx.Response(200, json={"vernacularName": "Canada Goose (canadensis Group)"})
        return httpx.Response(200, json={"vernacularName": "red maple, swamp maple"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    names = fetch_vernacular_names(
        [1, 2, 3],
        client,
        scientific_names={1: "Pinus strobus", 2: "Branta canadensis", 3: "Acer rubrum"},
        inat_delay_s=0,
    )
    assert names == {1: "Eastern white pine", 2: "Canada Goose", 3: "Red maple"}
