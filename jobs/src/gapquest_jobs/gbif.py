"""Fetch occurrence records from the GBIF occurrence search API.

GBIF already aggregates iNaturalist research-grade observations and eBird's EOD
dataset, so one source covers the three communities we care about first. The paged
search API below needs no credentials, which keeps it easy to run for any
contributor, but it stops at 10,000 records a year here. In production a monthly
GBIF download (gbif_download.py, needs an account, returns a DOI to cite) gives
every record, and this API only adds the newest weeks on top.

Docs: https://techdocs.gbif.org/en/openapi/v1/occurrence
"""

from __future__ import annotations

import contextlib
import logging
import random
import re
import time
from collections.abc import Iterator
from datetime import date

import httpx
import polars as pl

from .regions import Region

log = logging.getLogger(__name__)

API = "https://api.gbif.org/v1"
INAT_API = "https://api.inaturalist.org/v1"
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


MAX_WAIT = 60.0  # seconds, longest single wait between retries
PAGE_PAUSE = 0.5  # seconds between pages, to stay under GBIF's rate limit


def _wait(resp: httpx.Response | None, attempt: int) -> float:
    """Seconds to wait before retrying. A rate limit (429) backs off from 5 s,
    doubling each time, and never waits less than GBIF asks (Retry-After): GBIF
    asks for only 3-4 s, and taking that at its word gave up after about 25 s of
    refusals, which failed every region one night. Other errors back off from
    1 s. Up to a quarter is added at random, so parallel region jobs do not retry
    in step."""
    if resp is not None and resp.status_code == 429:
        base = 5.0 * 2**attempt
        with contextlib.suppress(ValueError):
            base = max(base, float(resp.headers.get("Retry-After", "")))
    else:
        base = float(2**attempt)
    base = min(base, MAX_WAIT)
    return base + random.uniform(0, base / 4)


def _get(client: httpx.Client, url: str, params: dict, retries: int = 8) -> dict:
    """GET JSON, retrying rate limits, server errors and network errors. Eight
    tries wait up to about five minutes in all: GBIF rate-limits bursts (three
    regions download at once), and one refusal used to fail the whole night."""
    for attempt in range(retries):
        resp = None
        try:
            resp = client.get(url, params=params, timeout=60)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise httpx.HTTPStatusError(
                    f"HTTP {resp.status_code}", request=resp.request, response=resp
                )
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError):
            if attempt == retries - 1:
                raise
            wait = _wait(resp, attempt)
            log.warning(
                "GBIF %s, retrying in %.0f s",
                resp.status_code if resp is not None else "error",
                wait,
            )
            time.sleep(wait)
    raise RuntimeError("unreachable")


def iter_occurrences(client: httpx.Client, region: Region, year: int, cap: int) -> Iterator[dict]:
    return iter_search(client, region, {"year": year}, cap)


def iter_search(client: httpx.Client, region: Region, extra: dict, cap: int) -> Iterator[dict]:
    """Records in the region matching the standard filters and `extra` (for
    example a year, or an eventDate range), at most `cap` (and the API's
    100,000)."""
    params = {
        "gadmGid": region.gadm_gid,
        **extra,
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
        time.sleep(PAGE_PAUSE)


RECENT_YEARS = 2  # years downloaded again on an incremental run


def years_to_fetch(
    previous: pl.DataFrame | None, this_year: int, years: int, recent: int = RECENT_YEARS
) -> list[int]:
    """Years to download, newest first. Without earlier records: every year in
    the window. With them: the `recent` newest years (still growing as people
    upload) and any older year the earlier records lack."""
    window = range(this_year, this_year - years, -1)
    if previous is None:
        return list(window)
    have = set(previous["year"].unique().to_list())
    return [y for y in window if y > this_year - recent or y not in have]


def fetch_region(
    region: Region,
    years: int = 10,
    per_year_cap: int = 10_000,
    client: httpx.Client | None = None,
    previous: pl.DataFrame | None = None,
    this_year: int | None = None,
) -> pl.DataFrame:
    """Records for each of the last `years` years, up to `per_year_cap` a year.
    With `previous` (an earlier download), only the recent years and missing
    years are downloaded; the other years are kept from `previous`."""
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": "gapquest-jobs/0.1 (open source)"})
    this_year = this_year or date.today().year
    fetch = years_to_fetch(previous, this_year, years)
    try:
        rows: list[dict] = []
        for year in fetch:
            before = len(rows)
            rows.extend(iter_occurrences(client, region, year, per_year_cap))
            log.info("GBIF %s %s: %d records", region.slug, year, len(rows) - before)
    finally:
        if own:
            client.close()
    fresh = pl.DataFrame(rows, schema=COLUMNS)
    if previous is None:
        return fresh
    first_year = this_year - years + 1
    kept = (
        previous.select(list(COLUMNS))
        .cast(COLUMNS)
        .filter(pl.col("year").is_between(first_year, this_year) & ~pl.col("year").is_in(fetch))
    )
    log.info("kept %d earlier records for the years not downloaded again", kept.height)
    return pl.concat([fresh, kept]).sort("year", descending=True, maintain_order=True)


def _tidy_name(name: str) -> str:
    """First of a comma-separated list, without "(... Group)" notes, capitalised."""
    name = re.sub(r"\s*\([^)]*\)", "", name.split(",")[0]).strip()
    return name[:1].upper() + name[1:]


def _inat_name(client: httpx.Client, scientific_name: str) -> str | None:
    data = _get(
        client,
        f"{INAT_API}/taxa",
        {"q": scientific_name, "rank": "species", "per_page": 5, "locale": "en"},
    )
    for taxon in data.get("results", []):
        if taxon.get("name") == scientific_name and taxon.get("preferred_common_name"):
            return taxon["preferred_common_name"]
    return None


def _gbif_name(client: httpx.Client, key: int) -> str | None:
    preferred = _get(client, f"{API}/species/{key}", {}).get("vernacularName")
    if preferred and preferred.strip():
        return preferred
    data = _get(client, f"{API}/species/{key}/vernacularNames", {"limit": 50})
    english = [
        v["vernacularName"]
        for v in data.get("results", [])
        if v.get("language") == "eng" and v.get("vernacularName")
    ]
    # Last resort: the most common spelling across checklists.
    return max(set(english), key=english.count) if english else None


def fetch_vernacular_names(
    species_keys: list[int],
    client: httpx.Client | None = None,
    scientific_names: dict[int, str] | None = None,
    inat_delay_s: float = 1.0,
) -> dict[int, str]:
    """Best-effort English common names, in this order:

    1. iNaturalist's preferred name for the scientific name (US English, the names
       users see when they upload). Rate-limited to one request per second.
    2. The name GBIF picks for the species.
    3. A vote across GBIF checklist names. These lists mix in subspecies and regional
       names (white-tailed deer can come out as "Florida Key Deer"), so it is last.
    """
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": "gapquest-jobs/0.1 (open source)"})
    scientific_names = scientific_names or {}
    names: dict[int, str] = {}
    try:
        for key in species_keys:
            name = None
            sci = scientific_names.get(key)
            if sci:
                try:
                    name = _inat_name(client, sci)
                except httpx.HTTPError:
                    name = None
                time.sleep(inat_delay_s)
            if not name:
                try:
                    name = _gbif_name(client, key)
                except httpx.HTTPError:
                    name = None
            if name and _tidy_name(name):
                names[key] = _tidy_name(name)
        return names
    finally:
        if own:
            client.close()
