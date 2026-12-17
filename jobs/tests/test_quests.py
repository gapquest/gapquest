import json

import httpx
import polars as pl
import pytest
from gapquest_jobs.cli import main
from gapquest_jobs.gaps import score_gaps
from gapquest_jobs.gbif import (
    fetch_region,
    fetch_vernacular_names,
    iter_occurrences,
    years_to_fetch,
)
from gapquest_jobs.quests import build_quests, group_quotas, select_quests, taxon_group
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


def test_group_quotas_share_slots_by_candidates():
    assert group_quotas({"Birds": 600, "Plants": 300, "Fungi": 100}, 10) == {
        "Birds": 6,
        "Plants": 3,
        "Fungi": 1,
    }
    q = group_quotas({"Birds": 5, "Plants": 3, "Fungi": 2}, 7)  # 3.5, 2.1, 1.4
    assert sum(q.values()) == 7 and q["Birds"] == 4
    assert group_quotas({"Birds": 2, "Plants": 1}, 10) == {"Birds": 2, "Plants": 1}


def _ranked(groups: list[str], cells: list[int] | None = None) -> pl.DataFrame:
    """Candidates already in best-first order."""
    cells = cells or list(range(len(groups)))
    return pl.DataFrame({"cx": cells, "cy": [0] * len(groups), "taxon_group": groups})


def test_select_quests_keeps_a_group_from_taking_every_slot():
    ranked = _ranked(["Birds"] * 6 + ["Plants"] * 4)  # birds rank first
    before = select_quests(ranked, per_cell=3, limit=5, balance=False)
    assert before["taxon_group"].to_list() == ["Birds"] * 5
    after = select_quests(ranked, per_cell=3, limit=5)
    assert after["taxon_group"].value_counts().sort("taxon_group").rows() == [
        ("Birds", 3),
        ("Plants", 2),
    ]
    assert after["taxon_group"].to_list() == ["Birds"] * 3 + ["Plants"] * 2  # still best first


def test_select_quests_fills_slots_the_cell_limit_frees():
    # Plants' quota is 2, but both plants share cell 9 with per_cell=1: one is
    # skipped and its slot goes to the next best bird.
    ranked = _ranked(["Birds", "Plants", "Plants", "Birds", "Birds"], [0, 9, 9, 1, 2])
    picked = select_quests(ranked, per_cell=1, limit=4)
    assert picked.height == 4
    assert picked["taxon_group"].to_list() == ["Birds", "Plants", "Birds", "Birds"]
    assert picked.select("cx", "cy").is_unique().all()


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


def _one_record_per_year(calls):
    def handler(request: httpx.Request) -> httpx.Response:
        year = int(request.url.params["year"])
        calls.append(year)
        result = {
            "key": year * 10,
            "speciesKey": 7,
            "species": "Sp a",
            "decimalLatitude": 40.1,
            "decimalLongitude": -74.5,
            "year": year,
            "datasetKey": "fresh",
        }
        return httpx.Response(200, json={"results": [result], "endOfRecords": True})

    return handler


def test_years_to_fetch():
    assert years_to_fetch(None, 2026, 4) == [2026, 2025, 2024, 2023]
    earlier = pl.DataFrame({"year": [2026, 2025, 2023, 2022]})
    # the two newest years always, plus 2024, which the earlier records lack
    assert years_to_fetch(earlier, 2026, 4) == [2026, 2025, 2024]


def test_incremental_download_keeps_older_years(monkeypatch):
    import gapquest_jobs.gbif as gbif

    monkeypatch.setattr(gbif.time, "sleep", lambda s: None)
    earlier = fetch_region(
        get_region("us-nj"),
        years=4,
        this_year=2026,
        client=httpx.Client(transport=httpx.MockTransport(_one_record_per_year([]))),
    ).with_columns(dataset_key=pl.lit("earlier"))
    # a new year starts: 2022 leaves the window, 2027 joins it
    calls = []
    client = httpx.Client(transport=httpx.MockTransport(_one_record_per_year(calls)))
    records = fetch_region(
        get_region("us-nj"), years=4, this_year=2027, client=client, previous=earlier
    )
    assert calls == [2027, 2026]
    assert records["year"].to_list() == [2027, 2026, 2025, 2024]
    # downloaded years are replaced, older years keep their earlier records and credit
    assert records["dataset_key"].to_list() == ["fresh", "fresh", "earlier", "earlier"]
    assert records.schema == earlier.schema


def test_gbif_waits_out_rate_limits(monkeypatch):
    import gapquest_jobs.gbif as gbif

    waits = []
    monkeypatch.setattr(gbif.time, "sleep", waits.append)
    monkeypatch.setattr(gbif.random, "uniform", lambda a, b: 0.0)
    replies = iter(
        [
            httpx.Response(429, headers={"Retry-After": "30"}),
            httpx.Response(429),
            httpx.Response(503),
            httpx.Response(200, json={"ok": True}),
        ]
    )
    client = httpx.Client(transport=httpx.MockTransport(lambda request: next(replies)))
    assert gbif._get(client, "https://api.gbif.org/v1/x", {}) == {"ok": True}
    # GBIF's Retry-After, then the 429 back-off (5 s x 2), then the error back-off (4 s).
    assert waits == [30.0, 10.0, 4.0]


def test_gbif_short_retry_after_still_backs_off(monkeypatch):
    """GBIF asks for 3 s each time; taking it at its word gave up within ~25 s."""
    import gapquest_jobs.gbif as gbif

    waits = []
    monkeypatch.setattr(gbif.time, "sleep", waits.append)
    monkeypatch.setattr(gbif.random, "uniform", lambda a, b: 0.0)
    limited = httpx.Response(429, headers={"Retry-After": "3"})
    client = httpx.Client(transport=httpx.MockTransport(lambda request: limited))
    with pytest.raises(httpx.HTTPStatusError):
        gbif._get(client, "https://api.gbif.org/v1/x", {}, retries=8)
    assert waits == [5.0, 10.0, 20.0, 40.0, 60.0, 60.0, 60.0]


def test_gbif_gives_up_after_the_last_try(monkeypatch):
    import gapquest_jobs.gbif as gbif

    waits = []
    monkeypatch.setattr(gbif.time, "sleep", waits.append)
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(429)))
    with pytest.raises(httpx.HTTPStatusError):
        gbif._get(client, "https://api.gbif.org/v1/x", {}, retries=8)
    assert len(waits) == 7 and max(waits) <= gbif.MAX_WAIT * 1.25
    assert sum(waits) >= 5 * (1 + 2 + 4 + 8) + 3 * 60  # about five minutes in all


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
