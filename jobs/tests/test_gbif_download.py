import base64
import io
import json
import zipfile
from datetime import date

import httpx
import polars as pl
import pytest
from gapquest_jobs import gbif_download as gd
from gapquest_jobs.cli import main
from gapquest_jobs.gbif import COLUMNS
from gapquest_jobs.regions import get_region
from gapquest_jobs.validate import previous_record_count, source_kind

NJ = get_region("us-nj")
KEY = "0001234-261214114630708"
META = {
    "key": KEY,
    "doi": "10.15468/dl.abc123",
    "license": "http://creativecommons.org/licenses/by-nc/4.0/legalcode",
    "created": "2026-12-02T12:05:00.000+00:00",
    "status": "SUCCEEDED",
    "downloadLink": f"https://api.gbif.org/v1/occurrence/download/request/{KEY}.zip",
    "totalRecords": 4,
    "numberDatasets": 2,
}


def _simple(n=4, **over):
    """Rows as GBIF's simple format has them (lower-case Parquet names)."""
    rows = {
        "gbifid": [str(i) for i in range(1, n + 1)],
        "datasetkey": ["d1"] * n,
        "kingdom": ["Animalia"] * n,
        "class": ["Aves"] * n,
        "species": ["Cardinalis cardinalis"] * n,
        "specieskey": ["9510564"] * n,
        "decimallatitude": [40.3] * n,
        "decimallongitude": [-74.6] * n,
        "year": [2025] * n,
        "countrycode": ["US"] * n,
        "issue": [""] * n,
    }
    rows.update(over)
    return pl.DataFrame(rows)


def _parquet_zip(frame: pl.DataFrame) -> bytes:
    part = io.BytesIO()
    frame.write_parquet(part)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("occurrence.parquet/", b"")
        z.writestr("occurrence.parquet/000000", part.getvalue())
        z.writestr("occurrence.parquet/_SUCCESS", b"")
    return buf.getvalue()


def test_predicate_matches_the_search_api_filters():
    body = gd.request_body(NJ, 2017, 2026)
    assert body["format"] == "SIMPLE_PARQUET"
    assert "checklistKey" not in body  # GBIF Backbone keys
    preds = {
        (p["type"], p["key"]): p.get("value", p.get("values"))
        for p in body["predicate"]["predicates"]
    }
    assert preds[("equals", "COUNTRY")] == "US"
    assert preds[("equals", "GADM_GID")] == "USA.31_1"
    assert preds[("greaterThanOrEquals", "YEAR")] == "2017"
    assert preds[("lessThanOrEquals", "YEAR")] == "2026"
    assert preds[("equals", "BASIS_OF_RECORD")] == "HUMAN_OBSERVATION"
    assert preds[("in", "OCCURRENCE_STATUS")] == ["PRESENT", "DETECTED"]
    assert preds[("equals", "HAS_GEOSPATIAL_ISSUE")] == "false"
    assert preds[("lessThanOrEquals", "COORDINATE_UNCERTAINTY_IN_METERS")] == "1000"


def test_credentials_come_from_env_and_are_never_echoed(monkeypatch):
    monkeypatch.delenv("GBIF_USER", raising=False)
    monkeypatch.setenv("GBIF_PWD", "s3cret-value")
    with pytest.raises(SystemExit) as e:
        gd.credentials()
    assert "s3cret-value" not in str(e.value)
    monkeypatch.setenv("GBIF_USER", "someone")
    assert gd.credentials() == ("someone", "s3cret-value")


def test_submit_posts_with_basic_auth():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(201, text=KEY)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        key = gd.submit(client, gd.request_body(NJ, 2017, 2026), ("u", "p"))
    assert key == KEY
    assert seen["auth"] == "Basic " + base64.b64encode(b"u:p").decode()
    assert seen["body"]["predicate"]["type"] == "and"


def test_submit_reports_bad_credentials_without_them():
    transport = httpx.MockTransport(lambda r: httpx.Response(401, text="Unauthorized"))
    with httpx.Client(transport=transport) as client, pytest.raises(gd.DownloadError) as e:
        gd.submit(client, {}, ("u", "hunter2"))
    assert "hunter2" not in str(e.value)


def test_wait_polls_until_succeeded_and_stops_on_failure():
    states = iter(["PREPARING", "RUNNING", "SUCCEEDED"])
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, json={**META, "status": next(states)})
    )
    waits = []
    with httpx.Client(transport=transport) as client:
        meta = gd.wait_for(client, KEY, poll_s=5, sleep=waits.append)
    assert meta["doi"] == META["doi"]
    assert waits == [5, 5]
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, json={**META, "status": "KILLED"})
    )
    with (
        httpx.Client(transport=transport) as client,
        pytest.raises(gd.DownloadError, match="KILLED"),
    ):
        gd.wait_for(client, KEY, sleep=waits.append)


def test_citation_line():
    assert gd.citation(META) == (
        "GBIF.org (2 December 2026) GBIF Occurrence Download https://doi.org/10.15468/dl.abc123"
    )


def test_to_records_keeps_valid_rows_once():
    raw = _simple(
        6,
        gbifid=["1", "1", "2", "3", "4", "5"],
        species=["A a", "A a", "", "B b", "C c", "D d"],
        year=[2025, 2025, 2025, 2010, 2024, 2026],
        decimallatitude=[40.3, 40.3, 40.3, 40.3, None, 40.3],
    )
    records, stats = gd.to_records(gd._select(raw).cast(pl.Utf8), 2017, 2026)
    assert records["gbif_id"].to_list() == [5, 1]  # newest year first
    assert records.schema == pl.Schema(COLUMNS)
    assert stats["taxonomy"] == "backbone"


def test_to_records_maps_catalogue_of_life_keys_by_name():
    raw = gd._select(_simple(2, specieskey=["59R5F", "59R5F"])).cast(pl.Utf8)
    with pytest.raises(gd.DownloadError):
        gd.to_records(raw, 2017, 2026)

    def map_names(frame):
        keys = pl.DataFrame(
            {"scientific_name": ["Cardinalis cardinalis"], "species_key": [9510564]}
        )
        out = frame.join(keys, on="scientific_name")
        return out, {"records_unmatched": 0}

    records, stats = gd.to_records(raw, 2017, 2026, map_names)
    assert records["species_key"].to_list() == [9510564, 9510564]
    assert stats["mapping_records_unmatched"] == 0


def test_read_zip_reads_csv_with_camel_case_headers(tmp_path):
    header = "\t".join(
        [
            "gbifID",
            "datasetKey",
            "kingdom",
            "class",
            "species",
            "speciesKey",
            "decimalLatitude",
            "decimalLongitude",
            "year",
        ]
    )
    row = "7\td1\tPlantae\tMagnoliopsida\tAcer rubrum\t3189859\t40.1\t-74.5\t2024"
    path = tmp_path / "x.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{KEY}.csv", f"{header}\n{row}\n")
    raw = gd.read_zip(path)
    assert raw.row(0, named=True)["scientific_name"] == "Acer rubrum"


def test_download_region_end_to_end(tmp_path, monkeypatch):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "POST":
            return httpx.Response(201, text=KEY)
        if request.url.path.endswith(".zip"):
            return httpx.Response(200, content=_parquet_zip(_simple()))
        return httpx.Response(200, json=META)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        info = gd.download_region(
            NJ, 10, tmp_path, client, ("u", "p"), this_year=2026, sleep=lambda s: None
        )
    assert calls[0] == ("POST", "/v1/occurrence/download/request")
    assert info["doi"] == "10.15468/dl.abc123"
    assert info["records"] == 4
    assert info["years"] == [2017, 2026]
    saved = json.loads((tmp_path / "us-nj" / "download.json").read_text())
    assert saved["citation"].endswith("https://doi.org/10.15468/dl.abc123")
    assert pl.read_parquet(tmp_path / "us-nj" / "records.parquet").height == 4

    # Reusing a key does not request a new download (and needs no credentials).
    calls.clear()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        gd.download_region(NJ, 10, tmp_path, client, None, key=KEY, this_year=2026)
    assert all(method == "GET" for method, _ in calls)


def _monthly(folder, created="2026-12-02T12:05:00.000+00:00", n=40):
    folder.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "gbif_id": list(range(1, n + 1)),
            "species_key": [7] * n,
            "scientific_name": ["Sp"] * n,
            "kingdom": ["Animalia"] * n,
            "class_name": ["Aves"] * n,
            "lat": [40.3] * n,
            "lon": [-74.6] * n,
            "year": [2025] * n,
            "dataset_key": ["d1"] * n,
        },
        schema=COLUMNS,
    ).write_parquet(folder / "records.parquet")
    info = {"key": KEY, "doi": META["doi"], "citation": gd.citation(META), "created": created}
    (folder / "download.json").write_text(json.dumps(info))


def test_load_monthly_ignores_old_downloads(tmp_path):
    _monthly(tmp_path)
    assert gd.load_monthly(tmp_path, today=date(2026, 12, 17)) is not None
    assert gd.load_monthly(tmp_path, today=date(2027, 3, 1)) is None
    assert gd.load_monthly(tmp_path / "missing") is None


def test_combine_prefers_the_newer_api_copy():
    base = {"species_key": 7, "scientific_name": "Sp", "kingdom": "Animalia"}
    base |= {"class_name": "Aves", "lat": 40.3, "lon": -74.6, "dataset_key": "d1"}
    monthly = pl.DataFrame(
        [{**base, "gbif_id": 1, "year": 2016}, {**base, "gbif_id": 2, "year": 2025}], schema=COLUMNS
    )
    fresh = pl.DataFrame(
        [{**base, "gbif_id": 2, "year": 2026}, {**base, "gbif_id": 3, "year": 2026}], schema=COLUMNS
    )
    out = gd.combine(monthly, fresh, 2017, 2026)
    assert sorted(out.select("gbif_id", "year").rows()) == [(2, 2026), (3, 2026)]


def test_top_up_asks_for_recent_event_dates():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        return httpx.Response(200, json={"results": [], "endOfRecords": True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        gd.top_up(NJ, date(2026, 11, 2), client, today=date(2026, 12, 17))
    assert seen[0]["eventDate"] == "2026-11-02,2026-12-17"
    assert seen[0]["gadmGid"] == "USA.31_1"


def _nj_records(n: int = 3000, seed: int = 7) -> pl.DataFrame:
    """Synthetic records spread over central New Jersey and the last 10 years (the
    sample records file is not in the repo, so CI cannot read it)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    lat0, lon0 = NJ.center
    this_year = date.today().year
    species = rng.integers(1, 60, n)
    return pl.DataFrame(
        {
            "gbif_id": np.arange(1, n + 1, dtype=np.int64),
            "species_key": species.astype(np.int64),
            "scientific_name": [f"Species {k}" for k in species],
            "kingdom": "Animalia",
            "class_name": "Aves",
            "lat": lat0 + rng.uniform(-0.3, 0.3, n),
            "lon": lon0 + rng.uniform(-0.3, 0.3, n),
            "year": rng.integers(this_year - 9, this_year + 1, n).astype(np.int32),
            "dataset_key": "50c9509d-22c7-4a22-a47d-8c48425ef4a7",
        }
    )


def test_refresh_uses_the_monthly_download(tmp_path, monkeypatch):
    sample = _nj_records()
    monthly_dir = tmp_path / "monthly" / "us-nj"
    monthly_dir.mkdir(parents=True)
    sample.write_parquet(monthly_dir / "records.parquet")
    created = date.today().isoformat() + "T00:00:00+00:00"
    info = {"key": KEY, "doi": META["doi"], "citation": gd.citation(META), "created": created}
    (monthly_dir / "download.json").write_text(json.dumps(info))
    asked = []

    def fake_top_up(region, since, *a, **k):
        asked.append(since)
        return sample.head(0)

    monkeypatch.setattr(gd, "top_up", fake_top_up)
    out = tmp_path / "out"
    main(
        [
            "refresh",
            "--monthly",
            str(tmp_path / "monthly"),
            "--out",
            str(out),
            "--no-model",
            "--no-names",
        ]
    )
    payload = json.loads((out / "us-nj" / "quests.json").read_text())
    assert payload["records_used"] == sample.filter(pl.col("year") >= date.today().year - 9).height
    assert payload["source"].startswith("GBIF occurrence download " + KEY)
    assert "https://doi.org/10.15468/dl.abc123" in payload["source"]
    assert len(asked) == 1
    # The next run compares counts only with runs of the same kind of source.
    assert source_kind(payload["source"]) == "download"
    assert previous_record_count(out / "us-nj", "download") == payload["records_used"]
    assert previous_record_count(out / "us-nj", "search") is None


def test_one_failed_region_does_not_stop_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(gd, "POLL_S", 0.0)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".zip"):
            return httpx.Response(200, content=_parquet_zip(_simple()))
        status = "KILLED" if request.url.path.endswith("bad") else "SUCCEEDED"
        return httpx.Response(200, json={**META, "status": status})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        summary = gd.download_regions(
            [NJ, get_region("us-ma")], 10, tmp_path, {"us-nj": "bad", "us-ma": KEY}, client
        )
    assert "KILLED" in summary["us-nj"]["error"]
    assert summary["us-ma"]["records"] == 4
    assert not (tmp_path / "us-nj").exists()
