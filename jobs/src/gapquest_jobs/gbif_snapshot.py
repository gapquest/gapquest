"""Read GBIF records from GBIF's monthly snapshot on AWS, with DuckDB.

The search API (gbif.py) pages through 300 records at a time, is rate-limited,
and caps each year at 10,000 records. GBIF also publishes every occurrence as
Parquet files on the AWS Open Data programme, once a month, free to read without
an account: s3://gbif-open-data-us-east-1/occurrence/<YYYY-MM-01>/. Each snapshot
has its own DOI, which is how analyses should cite GBIF.

The snapshot is about 255 GB in about 10,000 files, not sorted by place, so every
query reads the whole world. DuckDB keeps that fast: it reads the small country
column first and fetches coordinates only for US rows, so a pass takes minutes on
one machine, not a cluster. One pass serves every region at once.

Filters match the search API's (gbif.py): human observations, present,
coordinates accurate to 1 km or better, no geospatial issue, a species key. The
snapshot has no GADM ids, so the state boundary is the US Census 1:500,000 state
outline (public domain); GADM and Census coastlines differ slightly, so counts
differ a little from the API's.
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx
import polars as pl

from .gbif import COLUMNS
from .regions import Region

log = logging.getLogger(__name__)

BUCKET = "gbif-open-data-us-east-1"
LISTING = f"https://{BUCKET}.s3.amazonaws.com"
CENSUS_STATES = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_500k.zip"
CENSUS_LAYER = "cb_2023_us_state_500k.shp"
CACHE = Path("data/cache")

# The issues behind the search API's hasGeospatialIssue=true.
GEOSPATIAL_ISSUES = (
    "ZERO_COORDINATE",
    "COORDINATE_INVALID",
    "COORDINATE_OUT_OF_RANGE",
    "COUNTRY_COORDINATE_MISMATCH",
)


@dataclass(frozen=True)
class Snapshot:
    date: str  # YYYY-MM-DD
    citation: str  # GBIF's citation line, with the DOI

    @property
    def doi(self) -> str | None:
        m = re.search(r"10\.15468/[\w.]+", self.citation)
        return m.group(0) if m else None

    @property
    def files(self) -> str:
        return f"s3://{BUCKET}/occurrence/{self.date}/occurrence.parquet/*"

    @property
    def source(self) -> str:
        return f"GBIF snapshot {self.date} on AWS Open Data, {self.citation}"


def latest_snapshot(client: httpx.Client) -> Snapshot:
    resp = client.get(
        LISTING, params={"list-type": 2, "prefix": "occurrence/", "delimiter": "/"}, timeout=60
    )
    resp.raise_for_status()
    dates = re.findall(r"<Prefix>occurrence/(\d{4}-\d{2}-\d{2})/</Prefix>", resp.text)
    if not dates:
        raise RuntimeError("no GBIF snapshots listed")
    return snapshot(client, max(dates))


def snapshot(client: httpx.Client, date: str) -> Snapshot:
    resp = client.get(f"{LISTING}/occurrence/{date}/citation.txt", timeout=60)
    resp.raise_for_status()
    return Snapshot(date=date, citation=resp.text.strip())


def census_states(client: httpx.Client, cache: Path = CACHE) -> Path:
    """The Census state outlines (3 MB zip), downloaded once into `cache`."""
    path = cache / Path(CENSUS_STATES).name
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        resp = client.get(CENSUS_STATES, timeout=120, follow_redirects=True)
        resp.raise_for_status()
        path.write_bytes(resp.content)
    return path


def _connect(threads: int | None = None):
    import duckdb  # optional dependency: uv sync --extra snapshot

    con = duckdb.connect()
    for ext in ("httpfs", "spatial"):
        con.install_extension(ext)
        con.load_extension(ext)
    con.sql("SET s3_region = 'us-east-1'")
    if threads:
        con.sql(f"SET threads = {int(threads)}")
    return con


def query(regions: list[Region], first_year: int, last_year: int, files: str) -> str:
    """SQL selecting records inside each region's bounding box from `files`, before
    the state outline test. Every value is an internal constant or number."""
    boxes = " OR ".join(
        f"(decimallongitude BETWEEN {w} AND {e} AND decimallatitude BETWEEN {s} AND {n})"
        for w, s, e, n in (r.bbox for r in regions)
    )
    issues = ", ".join(f"'{i}'" for i in GEOSPATIAL_ISSUES)
    return f"""
        SELECT
            CAST(gbifid AS BIGINT) AS gbif_id,
            specieskey AS snapshot_species_key,
            species AS scientific_name,
            kingdom,
            class AS class_name,
            decimallatitude AS lat,
            decimallongitude AS lon,
            CAST(year AS INTEGER) AS year,
            datasetkey AS dataset_key
        FROM read_parquet('{files}')
        WHERE countrycode = 'US'
          AND occurrencestatus IN ('PRESENT', 'DETECTED')  -- GBIF renamed PRESENT in 2026
          AND basisofrecord = 'HUMAN_OBSERVATION'
          AND year BETWEEN {int(first_year)} AND {int(last_year)}
          AND specieskey IS NOT NULL
          AND species IS NOT NULL
          AND coordinateuncertaintyinmeters BETWEEN 0 AND 1000
          AND ({boxes})
          AND NOT list_has_any(coalesce(issue, []), [{issues}])
    """


def fetch_snapshot(
    regions: list[Region],
    first_year: int,
    last_year: int,
    snap: Snapshot,
    states_zip: Path,
    files: str | None = None,
    threads: int | None = None,
) -> dict[str, pl.DataFrame]:
    """Records for each region from one pass over the snapshot (or over `files`,
    a glob or list for tests), keyed by region slug, in gbif.COLUMNS order."""
    missing = [r.slug for r in regions if not r.census_state]
    if missing:
        raise SystemExit(f"No Census state outline for: {', '.join(missing)}")
    con = _connect(threads)
    codes = ", ".join(f"'{r.census_state}'" for r in regions)
    con.sql(
        f"""CREATE TABLE states AS
            SELECT STATEFP AS state, geom
            FROM ST_Read('/vsizip/{states_zip.resolve()}/{CENSUS_LAYER}')
            WHERE STATEFP IN ({codes})"""
    )
    log.info("reading %s", files or snap.files)
    con.sql(f"CREATE TABLE boxed AS {query(regions, first_year, last_year, files or snap.files)}")
    log.info(
        "%d records inside the regions' boxes",
        con.sql("SELECT count(*) FROM boxed").fetchall()[0][0],
    )
    out = {}
    for r in regions:
        df = con.sql(
            """SELECT b.* FROM boxed b JOIN states s
               ON s.state = ? AND ST_Contains(s.geom, ST_Point(b.lon, b.lat))
               WHERE b.lon BETWEEN ? AND ? AND b.lat BETWEEN ? AND ?
               ORDER BY b.year DESC, b.gbif_id""",
            params=[r.census_state, r.bbox[0], r.bbox[2], r.bbox[1], r.bbox[3]],
        ).pl()
        out[r.slug] = df
        log.info("%s: %d records", r.slug, df.height)
    return out


MATCH_URL = "https://api.gbif.org/v1/species/match"
OCCURRENCE_URL = "https://api.gbif.org/v1/occurrence"
SEARCH_URL = "https://api.gbif.org/v1/species/search"
BACKBONE = "d7dddbf4-2cf0-4f39-9b2a-bb099caae36c"  # GBIF Backbone Taxonomy dataset
MATCH_PAUSE = 0.1  # seconds after each name lookup, per worker
MATCH_WORKERS = 4  # lookups at once; the shared client retries GBIF's 429s


def backbone_keys(
    names: list[str],
    client: httpx.Client,
    known: pl.DataFrame | None = None,
    samples: dict[str, int] | None = None,
) -> pl.DataFrame:
    """Map species names to GBIF Backbone species keys.

    The snapshot classifies records with GBIF's newer taxonomy (Catalogue of Life
    based, keys like "59R5F"), while the search API, the app's quests and its
    search reports use Backbone keys (numbers). Names are mapped through `known`
    (scientific_name, species_key pairs from API records) first, then GBIF's name
    match service, keeping exact matches at species rank. A synonym maps to its
    accepted species, as the API does.

    Name matching fails where the newer taxonomy moved a species to another genus
    (green frog: Aquarana clamitans here, Lithobates clamitans in the Backbone). For
    those, `samples` gives one record id per name, and the species key the API gives
    that same record is used. If that record only reaches genus, the same epithet is
    searched for in the record's family. Names still unmatched get a null key."""
    import time

    from .gbif import _get

    mapping: dict[str, int | None] = {}
    if known is not None and known.height:
        # A null key means "looked up before, no match" (names cache), so it is not
        # looked up again; a real key wins over a null for the same name.
        top = (
            known.drop_nulls("scientific_name")
            .group_by("scientific_name", "species_key")
            .len()
            .sort(pl.col("species_key").is_null(), pl.col("len"), descending=[False, True])
            .unique("scientific_name", keep="first")
        )
        mapping.update(zip(top["scientific_name"], top["species_key"], strict=True))
    todo = [n for n in dict.fromkeys(names) if n not in mapping]
    log.info("%d names known from API records, %d to look up", len(names) - len(todo), len(todo))

    def lookup(name: str) -> tuple[str, int | None]:
        m = _get(client, MATCH_URL, {"name": name, "rank": "SPECIES", "strict": "true"})
        time.sleep(MATCH_PAUSE)
        if m.get("matchType") == "EXACT" and m.get("speciesKey") is not None:
            return name, int(m["speciesKey"])
        record = (samples or {}).get(name)
        if record is None:
            return name, None
        occ = _get(client, f"{OCCURRENCE_URL}/{record}", {})
        time.sleep(MATCH_PAUSE)
        if occ.get("speciesKey") is not None:
            return name, int(occ["speciesKey"])
        if occ.get("familyKey") is None or " " not in name:
            return name, None
        # The API record stopped at genus (Astur cooperii: the Backbone has no genus
        # Astur species, only Accipiter cooperii). Look for the same epithet in the
        # same family and keep it only if it points to exactly one species.
        epithet = name.split()[-1]
        found = _get(
            client,
            SEARCH_URL,
            {
                "datasetKey": BACKBONE,
                "rank": "SPECIES",
                "highertaxonKey": occ["familyKey"],
                "q": epithet,
                "limit": 50,
            },
        )
        time.sleep(MATCH_PAUSE)
        keys = {
            r["speciesKey"]
            for r in found.get("results", [])
            if (r.get("canonicalName") or "").split()[-1:] == [epithet] and r.get("speciesKey")
        }
        return name, (int(keys.pop()) if len(keys) == 1 else None)

    # A few lookups at once: one at a time took about 5 minutes per 1,000 names.
    with ThreadPoolExecutor(max_workers=MATCH_WORKERS) as pool:
        for i, (name, key) in enumerate(pool.map(lookup, todo)):
            mapping[name] = key
            if (i + 1) % 1000 == 0:
                log.info("looked up %d of %d names", i + 1, len(todo))
    return pl.DataFrame(
        {"scientific_name": list(mapping), "species_key": list(mapping.values())},
        schema={"scientific_name": pl.Utf8, "species_key": pl.Int64},
    )


def to_backbone(records: pl.DataFrame, keys: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Snapshot records with Backbone species keys, in gbif.COLUMNS order. Records
    whose name has no Backbone species are dropped and counted."""
    joined = records.join(keys, on="scientific_name", how="left")
    kept = joined.filter(pl.col("species_key").is_not_null())
    stats = {
        "records": records.height,
        "records_unmatched": records.height - kept.height,
        "names": records["scientific_name"].n_unique(),
        "names_unmatched": joined.filter(pl.col("species_key").is_null())[
            "scientific_name"
        ].n_unique(),
    }
    return kept.select(list(COLUMNS)).cast(COLUMNS), stats


NAMES_CACHE = CACHE / "backbone-names.parquet"


def download_regions(
    regions: list[Region],
    years: int,
    out: Path,
    date: str | None = None,
    threads: int | None = None,
    names_cache: Path = NAMES_CACHE,
) -> dict:
    """Write <out>/<region>/records.parquet for each region from one snapshot pass,
    with Backbone species keys, and <out>/<region>/snapshot.json with the snapshot
    date, DOI and match counts. Earlier records in <out> (from the API) and the
    names cache seed the name mapping, so few names need a lookup."""
    from datetime import date as day

    last_year = day.today().year
    first_year = last_year - years + 1
    with httpx.Client(headers={"User-Agent": "gapquest-jobs/0.1 (open source)"}) as client:
        snap = snapshot(client, date) if date else latest_snapshot(client)
        log.info("snapshot %s, DOI %s", snap.date, snap.doi)
        raw = fetch_snapshot(
            regions, first_year, last_year, snap, census_states(client), threads=threads
        )
        known = [pl.read_parquet(names_cache)] if names_cache.exists() else []
        for r in regions:
            earlier = out / r.slug / "records.parquet"
            if earlier.exists():
                known.append(pl.read_parquet(earlier).select("scientific_name", "species_key"))
        names = sorted({n for df in raw.values() for n in df["scientific_name"].unique()})
        first = pl.concat(df.select("scientific_name", "gbif_id") for df in raw.values())
        samples = dict(first.unique("scientific_name", keep="first").iter_rows())
        keys = backbone_keys(names, client, pl.concat(known) if known else None, samples)
    names_cache.parent.mkdir(parents=True, exist_ok=True)
    keys.write_parquet(names_cache)

    summary = {"snapshot": snap.date, "doi": snap.doi, "citation": snap.citation, "regions": {}}
    for r in regions:
        records, stats = to_backbone(raw[r.slug], keys)
        folder = out / r.slug
        folder.mkdir(parents=True, exist_ok=True)
        records.write_parquet(folder / "records.parquet")
        meta = {
            "snapshot": snap.date,
            "doi": snap.doi,
            "citation": snap.citation,
            "years": [first_year, last_year],
            **stats,
        }
        (folder / "snapshot.json").write_text(json.dumps(meta, indent=2) + "\n")
        log.info(
            "%s: %d records (%d dropped, no Backbone species)",
            r.slug,
            records.height,
            stats["records_unmatched"],
        )
        summary["regions"][r.slug] = stats
    return summary
