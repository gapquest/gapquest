"""Monthly GBIF occurrence downloads: every record of a region, with a DOI.

The search API (gbif.py) stops at 10,000 records a year per region, and the AWS
snapshot (gbif_snapshot.py) reads the whole world to find one state. GBIF's
download API does the filtering on GBIF's side: we send the filters once, GBIF
prepares a file with every matching record, and the download gets its own DOI,
which is how GBIF asks users to cite the data.

Steps (`gapquest-jobs gbif-download`, monthly in GitHub Actions):

1. POST the filters to /occurrence/download/request (needs a free GBIF account:
   GBIF_USER and GBIF_PWD in the environment, never in the repo).
2. Poll /occurrence/download/<key> until the status is SUCCEEDED.
3. Fetch the zip (SIMPLE_PARQUET), keep the columns of gbif.COLUMNS and write
   <out>/<region>/records.parquet and download.json (key, DOI, citation, licence).

The nightly `refresh --monthly <out>` uses those records and adds the newest weeks
from the search API (`top_up`). Without a recent monthly download it falls back
to the search API alone.

Taxonomy: a download without a `checklistKey` uses the GBIF Backbone Taxonomy
(GBIF's API docs, checked 2026-12-17), the same numeric species keys the search
API, the quests and the search reports use. If a download ever carries the newer
Catalogue of Life keys (like "59R5F"), names are mapped to Backbone keys with the
snapshot module's `backbone_keys`, as for the AWS snapshot.

Docs: https://techdocs.gbif.org/en/data-use/api-downloads
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
import zipfile
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import polars as pl

from .gbif import API, COLUMNS, _get, iter_search
from .regions import Region
from .validate import DOWNLOAD_SOURCE

log = logging.getLogger(__name__)

REQUEST_URL = f"{API}/occurrence/download/request"
STATUS_URL = f"{API}/occurrence/download"
FORMAT = "SIMPLE_PARQUET"  # the same columns as SIMPLE_CSV, about 5 times smaller
POLL_S = 60.0  # seconds between status checks
WAIT_S = 2 * 3600.0  # give up on a download after two hours (GBIF can queue them)
FAILED = {"CANCELLED", "KILLED", "FAILED", "SUSPENDED", "FILE_ERASED"}
MAX_AGE_DAYS = 62  # an older monthly download is not used (the top-up would be too big)
TOP_UP_OVERLAP_DAYS = 30  # the top-up starts this long before the download was made
TOP_UP_CAP = 100_000  # the search API's limit per query
USER_AGENT = "gapquest-jobs/0.1 (open source)"

# Simple-format columns (lower case) -> our records columns.
SIMPLE_COLUMNS = {
    "gbifid": "gbif_id",
    "specieskey": "species_key",
    "species": "scientific_name",
    "kingdom": "kingdom",
    "class": "class_name",
    "decimallatitude": "lat",
    "decimallongitude": "lon",
    "year": "year",
    "datasetkey": "dataset_key",
}


class DownloadError(RuntimeError):
    """GBIF did not produce the download."""


def credentials() -> tuple[str, str]:
    """GBIF username and password from GBIF_USER and GBIF_PWD. The values are
    never logged or printed."""
    user, pwd = os.environ.get("GBIF_USER", ""), os.environ.get("GBIF_PWD", "")
    if not user or not pwd:
        raise SystemExit(
            "gbif-download needs a GBIF account: set GBIF_USER (username, not email) "
            "and GBIF_PWD in the environment"
        )
    return user, pwd


def country_code(region: Region) -> str:
    """ISO 3166 code from the GADM id ("USA.31_1" -> "US")."""
    iso3 = region.gadm_gid.split(".")[0]
    codes = {"USA": "US"}
    if iso3 not in codes:
        raise SystemExit(f"No country code for {region.slug} ({region.gadm_gid})")
    return codes[iso3]


def predicate(region: Region, first_year: int, last_year: int) -> dict:
    """The search API's filters (gbif.iter_search) as a download predicate."""

    def eq(key: str, value: str) -> dict:
        return {"type": "equals", "key": key, "value": value}

    return {
        "type": "and",
        "predicates": [
            eq("COUNTRY", country_code(region)),
            eq("GADM_GID", region.gadm_gid),
            {"type": "greaterThanOrEquals", "key": "YEAR", "value": str(first_year)},
            {"type": "lessThanOrEquals", "key": "YEAR", "value": str(last_year)},
            eq("BASIS_OF_RECORD", "HUMAN_OBSERVATION"),
            # GBIF renamed PRESENT to DETECTED in 2026; ask for both.
            {"type": "in", "key": "OCCURRENCE_STATUS", "values": ["PRESENT", "DETECTED"]},
            eq("HAS_COORDINATE", "true"),
            eq("HAS_GEOSPATIAL_ISSUE", "false"),
            {
                "type": "greaterThanOrEquals",
                "key": "COORDINATE_UNCERTAINTY_IN_METERS",
                "value": "0",
            },
            {
                "type": "lessThanOrEquals",
                "key": "COORDINATE_UNCERTAINTY_IN_METERS",
                "value": "1000",
            },
        ],
    }


def request_body(region: Region, first_year: int, last_year: int, fmt: str = FORMAT) -> dict:
    # No checklistKey: the download uses the GBIF Backbone (numeric species keys).
    return {
        "format": fmt,
        "sendNotification": False,
        "description": f"GapQuest monthly records, {region.name}, {first_year}-{last_year}",
        "predicate": predicate(region, first_year, last_year),
    }


def submit(client: httpx.Client, body: dict, auth: tuple[str, str], retries: int = 5) -> str:
    """Send a download request; returns its key. Retries only when GBIF refused
    the request outright (429 or 503), so a retry cannot start a second download."""
    for attempt in range(retries):
        resp = client.post(REQUEST_URL, json=body, auth=auth, timeout=120)
        if resp.status_code in (429, 503) and attempt < retries - 1:
            wait = min(60.0 * 2**attempt, 900.0)
            log.warning(
                "GBIF refused the download request (%s), retrying in %.0f s", resp.status_code, wait
            )
            time.sleep(wait)
            continue
        if resp.status_code == 401:
            raise DownloadError("GBIF rejected the credentials (check GBIF_USER and GBIF_PWD)")
        if resp.status_code >= 400:
            raise DownloadError(
                f"GBIF download request failed: HTTP {resp.status_code} {resp.text[:300]}"
            )
        key = resp.text.strip()
        if not key:
            raise DownloadError("GBIF returned no download key")
        return key
    raise DownloadError("GBIF refused the download request")


def wait_for(
    client: httpx.Client,
    key: str,
    poll_s: float = POLL_S,
    max_wait_s: float = WAIT_S,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Poll until the download SUCCEEDED; returns GBIF's download record."""
    waited = 0.0
    while True:
        meta = _get(client, f"{STATUS_URL}/{key}", {})
        status = meta.get("status")
        if status == "SUCCEEDED":
            return meta
        if status in FAILED:
            raise DownloadError(f"GBIF download {key} ended as {status}")
        if waited >= max_wait_s:
            raise DownloadError(f"GBIF download {key} still {status} after {waited / 60:.0f} min")
        log.info("download %s: %s, checking again in %.0f s", key, status, poll_s)
        sleep(poll_s)
        waited += poll_s


def fetch_zip(client: httpx.Client, meta: dict, dest: Path) -> Path:
    """Stream the download's zip to `dest`."""
    url = meta.get("downloadLink") or f"{REQUEST_URL}/{meta['key']}.zip"
    with client.stream("GET", url, follow_redirects=True, timeout=600) as resp:
        resp.raise_for_status()
        with dest.open("wb") as f:
            for chunk in resp.iter_bytes(1 << 20):
                f.write(chunk)
    log.info("fetched %s (%.0f MB)", dest.name, dest.stat().st_size / 1e6)
    return dest


def _select(frame: pl.DataFrame) -> pl.DataFrame:
    frame = frame.rename({c: c.lower() for c in frame.columns})
    missing = [c for c in SIMPLE_COLUMNS if c not in frame.columns]
    if missing:
        raise DownloadError(f"download lacks columns: {', '.join(missing)}")
    return frame.select(pl.col(c).alias(n) for c, n in SIMPLE_COLUMNS.items())


def read_zip(path: Path) -> pl.DataFrame:
    """Records from a SIMPLE_PARQUET zip (a folder of Parquet parts) or a
    SIMPLE_CSV zip (one tab-separated file), as strings in our column names."""
    parts = []
    with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory() as tmp:
        for info in z.infolist():
            if info.is_dir() or info.file_size == 0:
                continue
            with z.open(info) as f:
                head = f.read(4)
            if head == b"PAR1":
                part = Path(tmp) / f"part-{len(parts)}.parquet"
                with z.open(info) as src, part.open("wb") as dst:
                    while chunk := src.read(1 << 20):
                        dst.write(chunk)
                wanted = {c.lower(): c for c in pl.read_parquet_schema(part)}
                cols = [wanted[c] for c in SIMPLE_COLUMNS if c in wanted]
                parts.append(_select(pl.read_parquet(part, columns=cols)).cast(pl.Utf8))
                part.unlink()
            elif info.filename.endswith(".csv"):
                with z.open(info) as f:
                    frame = pl.read_csv(
                        f.read(), separator="\t", quote_char=None, infer_schema=False
                    )
                parts.append(_select(frame))
    if not parts:
        raise DownloadError(f"no Parquet or CSV records in {path.name}")
    return pl.concat(parts)


def to_records(
    raw: pl.DataFrame,
    first_year: int,
    last_year: int,
    map_names: Callable[[pl.DataFrame], tuple[pl.DataFrame, dict]] | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Download rows (strings) -> records in gbif.COLUMNS. Rows without a species,
    coordinates or a year in range are dropped; each record id is kept once.
    Non-numeric species keys (Catalogue of Life) go through `map_names`."""
    frame = raw.with_columns(
        pl.col("gbif_id").cast(pl.Int64, strict=False),
        pl.col("lat").cast(pl.Float64, strict=False),
        pl.col("lon").cast(pl.Float64, strict=False),
        pl.col("year").cast(pl.Float64, strict=False).cast(pl.Int32, strict=False),
    ).filter(
        pl.col("gbif_id").is_not_null()
        & pl.col("species_key").is_not_null()
        & (pl.col("species_key") != "")
        & pl.col("scientific_name").is_not_null()
        & (pl.col("scientific_name") != "")
        & pl.col("lat").is_not_null()
        & pl.col("lon").is_not_null()
        & pl.col("year").is_between(first_year, last_year)
    )
    frame = frame.unique("gbif_id", keep="first", maintain_order=True)
    numeric = frame["species_key"].cast(pl.Float64, strict=False)
    stats = {"rows": raw.height, "records": frame.height, "taxonomy": "backbone"}
    if numeric.null_count() == 0:
        records = frame.with_columns(species_key=numeric.cast(pl.Int64))
    else:
        if map_names is None:
            raise DownloadError("the download has non-Backbone species keys and no name mapping")
        stats["taxonomy"] = "catalogue-of-life, mapped to backbone by name"
        records, mapped = map_names(frame.drop("species_key"))
        stats |= {f"mapping_{k}": v for k, v in mapped.items()}
    records = (
        records.select(list(COLUMNS))
        .cast(COLUMNS)
        .sort(["year", "gbif_id"], descending=[True, False])
    )
    stats["records"] = records.height
    return records, stats


def citation(meta: dict) -> str:
    """GBIF's citation line for a download, e.g. "GBIF.org (17 December 2026) GBIF
    Occurrence Download https://doi.org/10.15468/dl.abc123"."""
    made = datetime.fromisoformat(meta["created"].replace("Z", "+00:00"))
    when = f"{made.day} {made:%B %Y}"
    return f"GBIF.org ({when}) GBIF Occurrence Download https://doi.org/{meta['doi']}"


def _name_mapper(client: httpx.Client, names_cache: Path):
    def map_names(frame: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
        from .gbif_snapshot import backbone_keys, to_backbone

        known = pl.read_parquet(names_cache) if names_cache.exists() else None
        names = sorted(frame["scientific_name"].unique().to_list())
        samples = dict(
            frame.select("scientific_name", "gbif_id")
            .unique("scientific_name", keep="first")
            .iter_rows()
        )
        keys = backbone_keys(names, client, known, samples)
        names_cache.parent.mkdir(parents=True, exist_ok=True)
        if known is not None:
            keys = pl.concat([known, keys]).unique("scientific_name", keep="last")
        keys.write_parquet(names_cache)
        return to_backbone(frame, keys)

    return map_names


def download_region(
    region: Region,
    years: int,
    out: Path,
    client: httpx.Client,
    auth: tuple[str, str] | None,
    key: str | None = None,
    this_year: int | None = None,
    names_cache: Path | None = None,
    poll_s: float = POLL_S,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Request (or, with `key`, reuse) a download for `region`, wait for it and
    write <out>/<region>/records.parquet and download.json. Returns download.json."""
    from .gbif_snapshot import NAMES_CACHE

    last_year = this_year or date.today().year
    first_year = last_year - years + 1
    if key is None:
        if auth is None:
            raise SystemExit("a new download needs GBIF_USER and GBIF_PWD")
        key = submit(client, request_body(region, first_year, last_year), auth)
        log.info("%s: requested GBIF download %s", region.slug, key)
    meta = wait_for(client, key, poll_s=poll_s, sleep=sleep)
    folder = out / region.slug
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw = read_zip(fetch_zip(client, meta, Path(tmp) / f"{key}.zip"))
    records, stats = to_records(
        raw, first_year, last_year, _name_mapper(client, names_cache or NAMES_CACHE)
    )
    records.write_parquet(folder / "records.parquet")
    info = {
        "key": key,
        "doi": meta.get("doi"),
        "citation": citation(meta),
        "created": meta.get("created"),
        "license": meta.get("license"),
        "total_records": meta.get("totalRecords"),
        "datasets": meta.get("numberDatasets"),
        "years": [first_year, last_year],
        **stats,
    }
    (folder / "download.json").write_text(json.dumps(info, indent=2) + "\n")
    log.info(
        "%s: %d records from download %s (DOI %s)", region.slug, records.height, key, info["doi"]
    )
    return info


def download_regions(
    regions: list[Region],
    years: int,
    out: Path,
    keys: dict[str, str] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, dict]:
    """One download per region, one after another (GBIF limits how many run at
    once per account). `keys` reuses downloads already requested. A region that
    fails is reported as {"error": ...} and the others still run; its earlier
    files in `out` are left as they were."""
    keys = keys or {}
    auth = credentials() if any(r.slug not in keys for r in regions) else None
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": USER_AGENT})
    summary: dict[str, dict] = {}
    try:
        for r in regions:
            try:
                summary[r.slug] = download_region(r, years, out, client, auth, key=keys.get(r.slug))
            except (
                DownloadError,
                httpx.HTTPError,
                zipfile.BadZipFile,
                pl.exceptions.PolarsError,
            ) as e:
                log.error("%s: GBIF download failed: %s", r.slug, e)
                summary[r.slug] = {"error": str(e)}
    finally:
        if own:
            client.close()
    return summary


def load_monthly(folder: Path, today: date | None = None) -> tuple[pl.DataFrame, dict] | None:
    """The monthly records and download.json in `folder`, or None if there are
    none or they are more than MAX_AGE_DAYS old (the nightly job then falls back
    to the search API)."""
    records, info_path = folder / "records.parquet", folder / "download.json"
    if not records.exists() or not info_path.exists():
        return None
    info = json.loads(info_path.read_text())
    made = datetime.fromisoformat(info["created"].replace("Z", "+00:00")).date()
    age = ((today or datetime.now(UTC).date()) - made).days
    if age > MAX_AGE_DAYS:
        log.warning("monthly GBIF download %s is %d days old: not used", info.get("key"), age)
        return None
    return pl.read_parquet(records), info


def top_up_since(info: dict) -> date:
    made = datetime.fromisoformat(info["created"].replace("Z", "+00:00")).date()
    return made - timedelta(days=TOP_UP_OVERLAP_DAYS)


def top_up(
    region: Region,
    since: date,
    client: httpx.Client | None = None,
    today: date | None = None,
    cap: int = TOP_UP_CAP,
) -> pl.DataFrame:
    """Records observed since `since`, from the search API: the weeks the monthly
    download does not have yet."""
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": USER_AGENT})
    until = today or date.today()
    try:
        rows = list(
            iter_search(
                client, region, {"eventDate": f"{since.isoformat()},{until.isoformat()}"}, cap
            )
        )
    finally:
        if own:
            client.close()
    if len(rows) >= cap:
        log.warning("top-up reached the search API's limit of %d records", cap)
    return pl.DataFrame(rows, schema=COLUMNS)


def combine(
    monthly: pl.DataFrame, fresh: pl.DataFrame, first_year: int, last_year: int
) -> pl.DataFrame:
    """Monthly records plus the top-up; a record in both keeps the newer API copy."""
    return (
        pl.concat(
            [fresh.select(list(COLUMNS)).cast(COLUMNS), monthly.select(list(COLUMNS)).cast(COLUMNS)]
        )
        .filter(pl.col("year").is_between(first_year, last_year))
        .unique("gbif_id", keep="first", maintain_order=True)
        .sort("year", descending=True, maintain_order=True)
    )


def source_text(info: dict, since: date) -> str:
    """The data credit stored with the quests."""
    return (
        f"{DOWNLOAD_SOURCE} {info['key']}: {info['citation']}; records observed since "
        f"{since.isoformat()} from the GBIF occurrence search API "
        "(includes iNaturalist research-grade and eBird)"
    )
