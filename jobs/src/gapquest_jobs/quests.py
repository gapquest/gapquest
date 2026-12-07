"""Turn (species, cell) gaps into quests the app can show."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from .gaps import GapParams
from .regions import Region

TAXON_GROUPS = {
    "Aves": "Birds",
    "Insecta": "Insects",
    "Arachnida": "Spiders and kin",
    "Amphibia": "Amphibians",
    "Squamata": "Reptiles",
    "Testudines": "Reptiles",
    "Reptilia": "Reptiles",
    "Mammalia": "Mammals",
    "Actinopterygii": "Fish",
    "Gastropoda": "Snails and slugs",
    "Bivalvia": "Mussels and clams",
}
KINGDOM_GROUPS = {"Plantae": "Plants", "Fungi": "Fungi"}


def taxon_group(kingdom: str | None, class_name: str | None) -> str:
    if class_name in TAXON_GROUPS:
        return TAXON_GROUPS[class_name]
    if kingdom in KINGDOM_GROUPS:
        return KINGDOM_GROUPS[kingdom]
    return "Other life"


def build_quests(
    gaps: pl.DataFrame,
    records: pl.DataFrame,
    region: Region,
    common_names: dict[int, str] | None = None,
    min_gap: float = 0.15,
    per_cell: int = 3,
    limit: int = 3000,
) -> pl.DataFrame:
    species = records.group_by("species_key").agg(
        pl.col("scientific_name").drop_nulls().first(),
        pl.col("kingdom").drop_nulls().first(),
        pl.col("class_name").drop_nulls().first(),
        pl.len().alias("region_records"),
    )
    top = (
        gaps.filter(pl.col("gap") >= min_gap)
        .sort("gap", descending=True)
        .group_by("cx", "cy", maintain_order=True)
        .head(per_cell)
        .head(limit)
        .join(species, on="species_key", how="left")
    )
    names = common_names or {}
    return top.with_columns(
        pl.format("{}:{}:{}:{}", pl.lit(region.slug), "cx", "cy", "species_key").alias("id"),
        pl.lit(region.slug).alias("region"),
        pl.struct("kingdom", "class_name")
        .map_elements(lambda r: taxon_group(r["kingdom"], r["class_name"]), return_dtype=pl.Utf8)
        .alias("taxon_group"),
        pl.col("species_key")
        .map_elements(lambda k: names.get(k), return_dtype=pl.Utf8)
        .alias("common_name"),
        (10 + 90 * pl.col("gap")).round(0).cast(pl.Int32).alias("points"),
    ).select(
        "id",
        "region",
        "species_key",
        "scientific_name",
        "common_name",
        "taxon_group",
        "lat",
        "lon",
        "gap",
        "psi",
        "effort",
        "region_records",
        "points",
    )


def write_outputs(
    out_dir: Path,
    region: Region,
    quests: pl.DataFrame,
    cells: pl.DataFrame,
    params: GapParams,
    n_records: int,
    source: str,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    quests.write_parquet(out_dir / "quests.parquet")
    cells.write_parquet(out_dir / "cells.parquet")
    payload = {
        "region": {"slug": region.slug, "name": region.name, "bbox": list(region.bbox)},
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": source,
        "records_used": n_records,
        "params": asdict(params),
        "quests": [
            {
                **q,
                "lat": round(q["lat"], 5),
                "lon": round(q["lon"], 5),
                "gap": round(q["gap"], 4),
                "psi": round(q["psi"], 4),
            }
            for q in quests.to_dicts()
        ],
    }
    path = out_dir / "quests.json"
    path.write_text(json.dumps(payload, indent=1))
    return path
