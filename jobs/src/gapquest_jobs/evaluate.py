"""Hold-out evaluation of the gap model.

Question: when the model says "species s is probably in cell c but unrecorded",
is it right? We cannot visit every cell, so we use time as the test:

1. Fit the gap model on records before the hold-out year.
2. Label each scored (species, cell) pair 1 if s was recorded in c during the
   hold-out year (a *new* species-in-cell record), else 0.
3. Rank the pairs by each scorer and measure how well the new records rise to the
   top: ROC AUC, average precision and precision@k.

New records also depend on where people happened to look. The main setting
("revisited") therefore keeps only cells with at least `min_holdout_effort`
records in the hold-out year, so the question becomes: when someone did look,
did they find what the model predicted? The "all" setting keeps every pair.

Baselines, all scored on the same candidate pairs:

* random: a seeded random score.
* least_surveyed: cells with the fewest records first, the classic effort-only
  "go where nobody has looked" rule used by incentive schemes such as Avicaching.
* neighbours_only: the model's prior psi, ignoring how much the cell was surveyed.
* common_species: species with the most records region-wide first.

Two versions of the gap model are compared: `gap_model` counts every record in a
cell as survey effort; `gap_model_by_class` counts only records of the species'
own taxonomic class (bird checklists are not a search for plants). Pairs that
the per-class model does not score (no records of that class in the cell) get 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import polars as pl

from .gaps import GapParams, score_gaps
from .grid import add_cells

SCORERS = (
    "gap_model_by_class",
    "gap_model",
    "neighbours_only",
    "common_species",
    "least_surveyed",
    "random",
)


@dataclass(frozen=True)
class EvalConfig:
    holdout_year: int
    min_holdout_effort: int = 5
    ks: tuple[int, ...] = (100, 500, 1000)
    seed: int = 7
    params: GapParams = field(default_factory=GapParams)


def label_pairs(
    gaps: pl.DataFrame, holdout: pl.DataFrame, lat0: float, cell_km: float
) -> pl.DataFrame:
    """Add `label` (new record in hold-out) and `holdout_effort` to scored pairs."""
    rec = add_cells(holdout.select("species_key", "lat", "lon"), lat0, cell_km)
    found = rec.select("species_key", "cx", "cy").unique().with_columns(pl.lit(1).alias("label"))
    effort = rec.group_by("cx", "cy").agg(pl.len().alias("holdout_effort"))
    return (
        gaps.join(found, on=["species_key", "cx", "cy"], how="left")
        .join(effort, on=["cx", "cy"], how="left")
        .with_columns(pl.col("label").fill_null(0), pl.col("holdout_effort").fill_null(0))
    )


def add_baseline_scores(pairs: pl.DataFrame, train: pl.DataFrame, seed: int) -> pl.DataFrame:
    counts = train.group_by("species_key").agg(pl.len().cast(pl.Float64).alias("species_records"))
    return (
        pairs.join(counts, on="species_key", how="left")
        .with_columns(
            pl.col("gap").alias("gap_model"),
            pl.col("psi").alias("neighbours_only"),
            pl.col("species_records").fill_null(0.0).alias("common_species"),
            (-pl.col("effort")).alias("least_surveyed"),
        )
        .with_columns(
            pl.int_range(pl.len()).shuffle(seed=seed).cast(pl.Float64).alias("random"),
        )
    )


def roc_auc(scores: pl.Series, labels: pl.Series) -> float:
    """Rank-based ROC AUC (Mann-Whitney U), ties get average ranks."""
    df = pl.DataFrame({"s": scores, "y": labels}).with_columns(
        pl.col("s").rank("average").alias("r")
    )
    n_pos = int(df["y"].sum())
    n_neg = df.height - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = float(df.filter(pl.col("y") == 1)["r"].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def average_precision(scores: pl.Series, labels: pl.Series) -> float:
    df = (
        pl.DataFrame({"s": scores, "y": labels})
        .sort("s", descending=True, maintain_order=True)
        .with_columns(pl.col("y").cum_sum().alias("tp"), pl.int_range(1, pl.len() + 1).alias("k"))
    )
    n_pos = int(df["y"].sum())
    if n_pos == 0:
        return float("nan")
    return (
        float(df.filter(pl.col("y") == 1).select((pl.col("tp") / pl.col("k")).sum()).item()) / n_pos
    )


def precision_at_k(scores: pl.Series, labels: pl.Series, k: int) -> float:
    df = pl.DataFrame({"s": scores, "y": labels}).sort("s", descending=True, maintain_order=True)
    k = min(k, df.height)
    return float(df.head(k)["y"].sum()) / k if k else float("nan")


def score_table(pairs: pl.DataFrame, ks: tuple[int, ...]) -> list[dict]:
    rows = []
    for name in SCORERS:
        row = {
            "scorer": name,
            "auc": roc_auc(pairs[name], pairs["label"]),
            "average_precision": average_precision(pairs[name], pairs["label"]),
        }
        for k in ks:
            row[f"precision_at_{k}"] = precision_at_k(pairs[name], pairs["label"], k)
        rows.append(row)
    return rows


def evaluate(records: pl.DataFrame, lat0: float, cfg: EvalConfig) -> dict:
    """Fit on years before `cfg.holdout_year`, test on that year."""
    train = records.filter(pl.col("year") < cfg.holdout_year)
    holdout = records.filter(pl.col("year") == cfg.holdout_year)
    gaps = score_gaps(train, lat0, cfg.params)
    by_class = score_gaps(train, lat0, replace(cfg.params, effort_group="class_name")).select(
        "species_key", "cx", "cy", pl.col("gap").alias("gap_model_by_class")
    )
    pairs = (
        add_baseline_scores(label_pairs(gaps, holdout, lat0, cfg.params.cell_km), train, cfg.seed)
        .join(by_class, on=["species_key", "cx", "cy"], how="left")
        .with_columns(pl.col("gap_model_by_class").fill_null(0.0))
    )
    revisited = pairs.filter(pl.col("holdout_effort") >= cfg.min_holdout_effort)

    def summary(df: pl.DataFrame) -> dict:
        positives = int(df["label"].sum())
        return {
            "pairs": df.height,
            "cells": df.select("cx", "cy").unique().height,
            "new_records": positives,
            "base_rate": positives / df.height if df.height else float("nan"),
            "scores": score_table(df, cfg.ks),
        }

    return {
        "holdout_year": cfg.holdout_year,
        "train_records": train.height,
        "holdout_records": holdout.height,
        "train_years": [int(train["year"].min()), int(train["year"].max())],
        "min_holdout_effort": cfg.min_holdout_effort,
        "seed": cfg.seed,
        "params": {k: getattr(cfg.params, k) for k in cfg.params.__dataclass_fields__},
        "revisited": summary(revisited),
        "all": summary(pairs),
    }


def format_report(report: dict) -> str:
    lines = [
        f"Hold-out year {report['holdout_year']}: trained on {report['train_records']:,} records "
        f"({report['train_years'][0]}-{report['train_years'][1]}), "
        f"tested on {report['holdout_records']:,}.",
    ]
    for setting, title in (
        ("revisited", f"Cells revisited in hold-out (>= {report['min_holdout_effort']} records)"),
        ("all", "All scored pairs"),
    ):
        s = report[setting]
        ks = [k for k in s["scores"][0] if k.startswith("precision_at_")]
        lines += [
            "",
            f"{title}: {s['pairs']:,} pairs in {s['cells']:,} cells, "
            f"{s['new_records']:,} new records (base rate {s['base_rate']:.2%})",
            f"{'scorer':<16}{'AUC':>7}{'AP':>8}"
            + "".join(f"{'P@' + k.split('_')[-1]:>9}" for k in ks),
        ]
        for r in s["scores"]:
            lines.append(
                f"{r['scorer']:<16}{r['auc']:>7.3f}{r['average_precision']:>8.3f}"
                + "".join(f"{r[k]:>9.3f}" for k in ks)
            )
    return "\n".join(lines)
