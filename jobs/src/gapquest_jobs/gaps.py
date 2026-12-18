"""Gap scoring: where is a species probably present but not yet recorded?

For every species s and grid cell c we estimate

    psi(s, c)  prior chance s occurs in c, from how often s was recorded in the
               *surveyed* neighbouring cells (Gaussian-weighted, Beta-smoothed);
    d(s)       chance that one random record from a cell where s lives is s
               (its share of records in cells where it was found);
    E(c)       survey effort in c, i.e. how many records c has for any species.

If s were present in c, the chance that all E(c) records missed it is
(1 - d(s)) ** E(c). Bayes' rule then gives the probability that s is present but
still unrecorded in c:

    gap(s, c) = psi * miss / (psi * miss + 1 - psi),   miss = (1 - d) ** E

This is the "expected minus recorded" signal in probabilistic form: it is high
when neighbours say the species should be there and the cell has had too little
effort to rule it out, and it decays toward 0 as a cell gets well surveyed.
We only score pairs where s has *not* been recorded in c.

The expected number of new species in a cell, sum_s gap(s, c), is the cell's
overall gap score.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from .grid import add_cells, cell_centroids, neighbour_offsets


@dataclass(frozen=True)
class GapParams:
    cell_km: float = 1.0
    radius_cells: int = 3
    sigma_cells: float = 1.5
    # Beta prior on occupancy. Mean 0.05 keeps psi low unless neighbours agree.
    prior_alpha: float = 0.1
    prior_beta: float = 1.9
    # Ignore cells with no records at all: no evidence anyone can get there
    # (open water, private land). Revisit with land-cover and access layers.
    min_cell_effort: int = 1
    # Drop species with fewer records than this region-wide (likely misIDs).
    min_species_records: int = 3
    # Survey effort counted per taxonomic class ("class_name") instead of across all
    # records (None). With per-class effort, bird checklists no longer count as a
    # search for plants ("target-group" effort in species-distribution modelling).
    effort_group: str | None = None


def _with_group(records: pl.DataFrame, effort_group: str | None) -> pl.DataFrame:
    """species_key, lat, lon and an effort-group column `g`."""
    if effort_group and effort_group in records.columns:
        fallback = [c for c in ("kingdom",) if c in records.columns]
        g = pl.coalesce([pl.col(effort_group), *map(pl.col, fallback), pl.lit("other")])
    else:
        g = pl.lit("all")
    return records.select("species_key", "lat", "lon", g.alias("g"))


def score_gaps(records: pl.DataFrame, lat0: float, params: GapParams | None = None) -> pl.DataFrame:
    """Return one row per (species, cell) gap with columns
    species_key, cx, cy, lat, lon, psi, detect, effort, gap."""
    p = params or GapParams()
    rec = add_cells(_with_group(records, p.effort_group), lat0, p.cell_km)

    # Species with too few records are dropped before anything else.
    keep = (
        rec.group_by("species_key")
        .len()
        .filter(pl.col("len") >= p.min_species_records)
        .select("species_key")
    )
    rec = rec.join(keep, on="species_key")

    # Each species belongs to one effort group (its most common one).
    species_group = rec.group_by("species_key").agg(pl.col("g").mode().first())
    rec = rec.drop("g").join(species_group, on="species_key")

    effort = rec.group_by("g", "cx", "cy").agg(pl.len().cast(pl.Float64).alias("effort"))
    occ = rec.group_by("species_key", "g", "cx", "cy").agg(pl.len().alias("n"))

    # Detectability d(s): share of records (of its group) in the cells where s was found.
    detect = (
        occ.join(effort, on=["g", "cx", "cy"])
        .group_by("species_key")
        .agg((pl.col("n").sum() / pl.col("effort").sum()).alias("detect"))
    )

    offsets = neighbour_offsets(p.radius_cells, p.sigma_cells)

    # Only cells with enough effort can hold a candidate, so neighbour weights are
    # summed only there. The spread (every record cell times every offset) is the
    # largest table in the job; Polars' streaming engine builds and sums it in
    # batches instead of holding it all in memory.
    targets = effort.filter(pl.col("effort") >= p.min_cell_effort).select("g", "cx", "cy").lazy()

    def spread(df: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
        return (
            df.lazy()
            .join(offsets.lazy(), how="cross")
            .with_columns(
                (pl.col("cx") + pl.col("dx")).alias("cx"), (pl.col("cy") + pl.col("dy")).alias("cy")
            )
            .join(targets, on=["g", "cx", "cy"], how="semi")
            .group_by(*keys, "cx", "cy")
            .agg(pl.col("w").sum())
            .collect(engine="streaming")
        )

    surveyed_w = spread(effort.select("g", "cx", "cy"), ["g"]).rename({"w": "surveyed_w"})
    occupied_w = spread(occ.select("species_key", "g", "cx", "cy"), ["species_key", "g"]).rename(
        {"w": "occupied_w"}
    )

    cand = (
        occupied_w.join(surveyed_w, on=["g", "cx", "cy"])
        .join(effort.filter(pl.col("effort") >= p.min_cell_effort), on=["g", "cx", "cy"])
        .join(occ.select("species_key", "cx", "cy"), on=["species_key", "cx", "cy"], how="anti")
        .join(detect, on="species_key")
    )

    a, b = p.prior_alpha, p.prior_beta
    scored = (
        cand.with_columns(
            ((a + pl.col("occupied_w")) / (a + b + pl.col("surveyed_w"))).alias("psi"),
        )
        .with_columns(
            ((1 - pl.col("detect")) ** pl.col("effort")).alias("miss"),
        )
        .with_columns(
            (
                pl.col("psi")
                * pl.col("miss")
                / (pl.col("psi") * pl.col("miss") + 1 - pl.col("psi"))
            ).alias("gap")
        )
    )

    # Parallel sums add in no fixed order, so values differ in the last bits between
    # runs; round them so downstream models see identical inputs every time.
    return cell_centroids(
        scored.select(
            "species_key",
            "cx",
            "cy",
            pl.col("psi").round(12),
            pl.col("detect").round(12),
            "effort",
            pl.col("gap").round(12),
        ),
        lat0,
        p.cell_km,
    ).sort(["gap", "species_key", "cx", "cy"], descending=[True, False, False, False])


def cell_summary(
    records: pl.DataFrame, gaps: pl.DataFrame, lat0: float, cell_km: float = 1.0
) -> pl.DataFrame:
    """Per-cell effort, recorded richness and expected undiscovered species."""
    rec = add_cells(records.select("species_key", "lat", "lon"), lat0, cell_km)
    recorded = rec.group_by("cx", "cy").agg(
        pl.len().alias("records"), pl.col("species_key").n_unique().alias("species_recorded")
    )
    expected = gaps.group_by("cx", "cy").agg(pl.col("gap").sum().alias("expected_new_species"))
    out = recorded.join(expected, on=["cx", "cy"], how="left").with_columns(
        pl.col("expected_new_species").fill_null(0.0)
    )
    return cell_centroids(out, lat0, cell_km).sort("expected_new_species", descending=True)
