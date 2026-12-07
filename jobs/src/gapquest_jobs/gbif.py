"""Fetch occurrence records from the GBIF occurrence search API.

GBIF already aggregates iNaturalist research-grade observations and eBird's EOD
dataset, so one source covers the three communities we care about first. For a
full-state refresh in production we will switch to GBIF's asynchronous download
API (needs an account and returns a DOI to cite); the paged search API below needs
no credentials, which keeps the first version easy to run for any contributor.

Docs: https://techdocs.gbif.org/en/openapi/v1/occurrence
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from datetime import date

import httpx
import polars as pl

from .regions import Region

log = logging.getLogger(__name__)

API = "https://api.gbif.org/v1"
PAGE = 300  # GBIF maximum page size
MAX_OFFSET = 100_000  # search API hard limit on offset + limit

COLUMNS = {
    "gbif_id": pl.Int64,
    "species_key": pl.Int64,
    "scientific_name": pl.Utf8,
    "kingdom": pl.Utf8,
    "class_name": pl.Utf8,
    "lat": pl.Float64,
    "lon": pl.Float64,
    "year": pl.Int32,
    "dataset_key": pl.Utf8,
}


def _row(r: dict) -> dict | None:
    if r.get("speciesKey") is None or r.get("decimalLatitude") is None:
        return None
    return {
        "gbif_id": r.get("key"),
        "species_key": r["speciesKey"],
        "scientific_name": r.get("species") or r.get("scientificName"),
        "kingdom": r.get("kingdom"),
        "class_name": r.get("class"),
        "lat": r["decimalLatitude"],
        "lon": r["decimalLongitude"],
        "year": r.get("year"),
        "dataset_key": r.get("datasetKey"),
    }


def _get(client: httpx.Client, url: str, params: dict, retries: int = 4) -> dict:
    for attempt in range(retries):
        try:
            resp = client.get(url, params=params, timeout=60)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise httpx.HTTPStatusError("retryable", request=resp.request, response=resp)
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError):
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def iter_occurrences(client: httpx.Client, region: Region, year: int, cap: int) -> Iterator[dict]:
    params = {
        "gadmGid": region.gadm_gid,
        "year": year,
        "hasCoordinate": "true",
        "hasGeospatialIssue": "false",
        "occurrenceStatus": "PRESENT",
        "basisOfRecord": "HUMAN_OBSERVATION",
        "coordinateUncertaintyInMeters": "0,1000",
        "limit": PAGE,
    }
    offset = 0
    while offset < min(cap, MAX_OFFSET):
        page = _get(client, f"{API}/occurrence/search", {**params, "offset": offset})
        for r in page.get("results", []):
            row = _row(r)
            if row:
                yield row
        if page.get("endOfRecords", True):
            break
        offset += PAGE


def fetch_region(
    region: Region,
    years: int = 10,
    per_year_cap: int = 10_000,
    client: httpx.Client | None = None,
) -> pl.DataFrame:
    """Fetch up to `per_year_cap` records for each of the last `years` years."""
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": "gapquest-jobs/0.1 (open source)"})
    try:
        this_year = date.today().year
        rows: list[dict] = []
        for year in range(this_year, this_year - years, -1):
            before = len(rows)
            rows.extend(iter_occurrences(client, region, year, per_year_cap))
            log.info("GBIF %s %s: %d records", region.slug, year, len(rows) - before)
        return pl.DataFrame(rows, schema=COLUMNS)
    finally:
        if own:
            client.close()


def fetch_vernacular_names(
    species_keys: list[int], client: httpx.Client | None = None
) -> dict[int, str]:
    """Best-effort English common names, one request per species."""
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": "gapquest-jobs/0.1 (open source)"})
    names: dict[int, str] = {}
    try:
        for key in species_keys:
            try:
                data = _get(client, f"{API}/species/{key}/vernacularNames", {"limit": 50})
            except httpx.HTTPError:
                continue
            english = [
                v["vernacularName"]
                for v in data.get("results", [])
                if v.get("language") == "eng" and v.get("vernacularName")
            ]
            if english:
                # Prefer the most common spelling across checklists.
                names[key] = max(set(english), key=english.count).strip()
        return names
    finally:
        if own:
            client.close()
