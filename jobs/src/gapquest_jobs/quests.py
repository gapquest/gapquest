"""Turn (species, cell) gaps into quests the app can show."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from gapquest_ml.voi import TYPICAL_DETECT, expected_info_gain, presence_from_find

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


def group_quotas(counts: dict[str, int], limit: int) -> dict[str, int]:
    """Share `limit` among groups in proportion to `counts` (largest remainder), never
    more than a group has."""
    total = sum(counts.values())
    if total <= limit:
        return dict(counts)
    exact = {g: limit * n / total for g, n in counts.items()}
    quota = {g: int(x) for g, x in exact.items()}
    by_remainder = sorted(counts, key=lambda g: (quota[g] - exact[g], g))
    for g in by_remainder[: limit - sum(quota.values())]:
        quota[g] += 1
    return {g: min(q, counts[g]) for g, q in quota.items()}


def select_quests(
    ranked: pl.DataFrame, per_cell: int, limit: int, balance: bool = True
) -> pl.DataFrame:
    """Best first, at most `per_cell` per cell, at most `limit` in all.

    With `balance`, each taxon group also gets at most its share of the candidates
    (see `group_quotas`). The gain the ranking uses comes from `p_find`, which is
    learned from what people already record: where they record mostly birds, birds
    look easier to find and would take nearly every slot (82% of Maryland's quests,
    from 42% of its records). Sharing slots by the gaps each group has keeps that
    recording habit from deciding what people are sent to look for; within a group
    the order is still by gain. If quotas and the per-cell limit leave slots free,
    the best remaining candidates fill them."""
    quota = (
        group_quotas(dict(ranked.group_by("taxon_group").len().iter_rows()), limit)
        if balance
        else None
    )
    in_cell: dict[tuple[int, int], int] = {}
    in_group: dict[str, int] = {}
    chosen: list[int] = []
    left: list[int] = []
    rows = ranked.select("cx", "cy", "taxon_group").iter_rows()
    for i, (cx, cy, group) in enumerate(rows):
        if len(chosen) == limit:
            break
        if in_cell.get((cx, cy), 0) >= per_cell:
            continue
        if quota is not None and in_group.get(group, 0) >= quota[group]:
            left.append(i)
            continue
        in_cell[(cx, cy)] = in_cell.get((cx, cy), 0) + 1
        in_group[group] = in_group.get(group, 0) + 1
        chosen.append(i)
    for i in left:  # fill free slots, best first
        if len(chosen) == limit:
            break
        cx, cy = ranked["cx"][i], ranked["cy"][i]
        if in_cell.get((cx, cy), 0) < per_cell:
            in_cell[(cx, cy)] = in_cell.get((cx, cy), 0) + 1
            chosen.append(i)
    return ranked[sorted(chosen)]


def build_quests(
    gaps: pl.DataFrame,
    records: pl.DataFrame,
    region: Region,
    common_names: dict[int, str] | None = None,
    min_gap: float = 0.15,
    per_cell: int = 3,
    limit: int = 3000,
    min_p_find: float = 0.02,
    balance: bool = True,
) -> pl.DataFrame:
    """Pick the quests to publish.

    With `p_find` from the learned model (see `predict.py`), quests are the pairs
    with the highest expected information gain per visit, and points follow that
    gain. Without it, they are the pairs with the highest gap score, as before.
    Either way, `balance` shares the slots among taxon groups (`select_quests`).
    A `habitat_note` column in `gaps` (habitat.habitat_notes) is kept; without it
    every quest's note is null.
    """
    if "habitat_note" not in gaps.columns:
        gaps = gaps.with_columns(pl.lit(None, dtype=pl.Utf8).alias("habitat_note"))
    species = records.group_by("species_key").agg(
        pl.col("scientific_name").drop_nulls().first(),
        pl.col("kingdom").drop_nulls().first(),
        pl.col("class_name").drop_nulls().first(),
        pl.len().alias("region_records"),
    )
    use_voi = "p_find" in gaps.columns and gaps["p_find"].null_count() < gaps.height
    if use_voi:
        if "p_detect" not in gaps.columns:
            gaps = gaps.with_columns(pl.lit(TYPICAL_DETECT).alias("p_detect"))
        gaps = gaps.filter(pl.col("p_find") >= min_p_find).with_columns(
            pl.struct("p_find", "p_detect")
            .map_elements(
                lambda r: expected_info_gain(
                    presence_from_find(r["p_find"], r["p_detect"]), r["p_detect"]
                ),
                return_dtype=pl.Float64,
            )
            .alias("info_gain")
        )
        rank_by = "info_gain"
        # Published quests are all close to the best gain, so points use the rank
        # within the published set: still ordered by gain, but spread over 10-100.
        points = 10 + 90 * pl.col("info_gain").rank("average") / pl.len()
    else:
        gaps = gaps.filter(pl.col("gap") >= min_gap).with_columns(
            pl.lit(None, dtype=pl.Float64).alias("p_find"),
            pl.lit(None, dtype=pl.Float64).alias("p_detect"),
            pl.lit(None, dtype=pl.Float64).alias("info_gain"),
        )
        rank_by = "gap"
        points = 10 + 90 * pl.col("gap")
    ranked = (
        gaps.sort([rank_by, "species_key", "cx", "cy"], descending=[True, False, False, False])
        .join(species, on="species_key", how="left", maintain_order="left")
        .with_columns(
            pl.struct("kingdom", "class_name")
            .map_elements(
                lambda r: taxon_group(r["kingdom"], r["class_name"]), return_dtype=pl.Utf8
            )
            .alias("taxon_group")
        )
    )
    top = select_quests(ranked, per_cell, limit, balance)
    names = common_names or {}
    return top.with_columns(
        pl.format("{}:{}:{}:{}", pl.lit(region.slug), "cx", "cy", "species_key").alias("id"),
        pl.lit(region.slug).alias("region"),
        pl.col("species_key")
        .map_elements(lambda k: names.get(k), return_dtype=pl.Utf8)
        .alias("common_name"),
        points.round(0).cast(pl.Int32).alias("points"),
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
        "p_find",
        "p_detect",
        "info_gain",
        "effort",
        "region_records",
        "points",
        "habitat_note",
    )


def write_outputs(
    out_dir: Path,
    region: Region,
    quests: pl.DataFrame,
    cells: pl.DataFrame,
    params: GapParams,
    n_records: int,
    source: str,
    model: dict | None = None,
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
        # The p_find model behind the quests (None: gap score only).
        "model": model,
        "quests": [
            {
                **q,
                "lat": round(q["lat"], 5),
                "lon": round(q["lon"], 5),
                "gap": round(q["gap"], 4),
                "psi": round(q["psi"], 4),
                "p_find": None if q["p_find"] is None else round(q["p_find"], 4),
                "p_detect": None if q["p_detect"] is None else round(q["p_detect"], 4),
                "info_gain": None if q["info_gain"] is None else round(q["info_gain"], 4),
            }
            for q in quests.to_dicts()
        ],
    }
    path = out_dir / "quests.json"
    path.write_text(json.dumps(payload, separators=(",", ":")))
    return path
