"""Detectability per species: how likely a visit is to record a species that is there.

The information-gain maths needs P(record | present, visit). It used to be one
number, 0.5, for every species. The data say otherwise: in New Jersey a species
already recorded in a cell is recorded there again, in a year when people revisit
the cell, only about 12% of the time, and species differ widely (from 0% to over
30%) in a way that is stable from year to year.

Estimate, per species:

* repeat pairs: (species, cell) where the species was recorded before year Y (so it
  is known to live there) and the cell was revisited in Y (at least `min_effort`
  records, the same "visit" as the learned model's labels); label 1 if it was
  recorded again in Y;
* pooled over the last `window` label years;
* shrunk toward its taxonomic class's rate (empirical Bayes, a Beta prior with
  `prior_strength` pseudo-visits), so species with few repeat pairs borrow from
  their group, and unseen species get the group or overall rate.

This assumes a species does not vanish from a cell between years, so the estimate
is a lower bound on true detectability (some misses are real absences).

**What is served: detectability relative to the species' group.** The raw rate
measures how often the people already recording (in GBIF mostly eBird birders)
record a species again, not how hard it is to see. Between groups that mostly
reflects who records: birds are re-recorded about 0.21 of the time, flowering
plants about 0.08. Serving raw rates moved quests from plants to birds (birds rose
from 40% to 88% of quests), the very recording bias GapQuest exists to correct.
Within a group the estimate does sort easy from hard species (AUC about 0.7).

So the served `p_detect` keeps each species' odds relative to its group and puts
every group at the same level, `targeted_level`, the assumed chance that someone
searching for the species spots it:

    logit(p_detect) = logit(targeted_level) + logit(rate_species) - logit(rate_group)

`targeted_level` (0.5) is still an assumption: GBIF cannot measure targeted
searches. GapQuest's "searched, not found" reports are meant to measure it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from .calibration import brier, ece, log_loss
from .evaluate import roc_auc
from .grid import add_cells


@dataclass(frozen=True)
class DetectParams:
    window: int = 3
    prior_strength: float = 5.0  # best or near-best Brier score in 2024-2026
    min_effort: int = 5
    floor: float = 0.01
    cap: float = 0.95
    cell_km: float = 1.0
    targeted_level: float = 0.5
    mode: str = "relative"  # "relative" (served) or "raw" (the recording rate itself)


def _species_groups(records: pl.DataFrame) -> pl.DataFrame:
    group = pl.col("class_name") if "class_name" in records.columns else pl.lit("all")
    return records.group_by("species_key").agg(
        group.fill_null("other").mode().sort().first().alias("group")
    )


def repeat_pairs(
    records: pl.DataFrame, year: int, lat0: float, params: DetectParams | None = None
) -> pl.DataFrame:
    """(species, cell) known before `year`, in cells revisited in `year`, with
    `label` = recorded again in `year`."""
    p = params or DetectParams()
    rec = add_cells(records.select("species_key", "lat", "lon", "year"), lat0, p.cell_km)
    known = rec.filter(pl.col("year") < year).select("species_key", "cx", "cy").unique()
    now = rec.filter(pl.col("year") == year)
    revisited = (
        now.group_by("cx", "cy").len().filter(pl.col("len") >= p.min_effort).select("cx", "cy")
    )
    found = now.select("species_key", "cx", "cy").unique().with_columns(pl.lit(1).alias("label"))
    return (
        known.join(revisited, on=["cx", "cy"])
        .join(found, on=["species_key", "cx", "cy"], how="left")
        .with_columns(pl.col("label").fill_null(0), pl.lit(year).alias("label_year"))
        .sort("species_key", "cx", "cy")
    )


@dataclass
class Detectability:
    species: pl.DataFrame  # species_key, group, n, k, p_detect (raw rate)
    groups: pl.DataFrame  # group, n, k, rate
    overall: float
    params: DetectParams

    def relative(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Add `p_detect` relative to the species' group (see the module notes): the
        species' odds ratio against its group, placed at `targeted_level`."""
        raw = self.for_species(frame)
        if "group" in frame.columns:
            raw = raw.join(
                self.groups.select("group", pl.col("rate").alias("_g")), on="group", how="left"
            )
        else:
            raw = raw.with_columns(pl.lit(None, dtype=pl.Float64).alias("_g"))
        p = self.params

        def logit(x: pl.Expr) -> pl.Expr:
            x = x.clip(p.floor, p.cap)
            return (x / (1 - x)).log()

        level = np.log(p.targeted_level / (1 - p.targeted_level))
        z = level + logit(pl.col("p_detect")) - logit(pl.col("_g").fill_null(self.overall))
        return raw.with_columns((1 / (1 + (-z).exp())).clip(p.floor, p.cap).alias("p_detect")).drop(
            "_g"
        )

    def for_species(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Add `p_detect` to a frame with `species_key` (and optionally `group`)."""
        out = frame.join(
            self.species.select("species_key", "p_detect"), on="species_key", how="left"
        )
        if "group" in frame.columns:
            out = (
                out.join(
                    self.groups.select("group", pl.col("rate").alias("_g")), on="group", how="left"
                )
                .with_columns(pl.coalesce("p_detect", "_g").alias("p_detect"))
                .drop("_g")
            )
        return out.with_columns(
            pl.col("p_detect").fill_null(self.overall).clip(self.params.floor, self.params.cap)
        )


def fit_detectability(
    records: pl.DataFrame,
    last_label_year: int,
    lat0: float,
    params: DetectParams | None = None,
) -> Detectability:
    """Estimate from label years `last_label_year - window + 1` .. `last_label_year`."""
    p = params or DetectParams()
    years = [
        y
        for y in range(last_label_year - p.window + 1, last_label_year + 1)
        if records.filter(pl.col("year") < y).height
    ]
    pairs = pl.concat([repeat_pairs(records, y, lat0, p) for y in years])
    pairs = pairs.join(_species_groups(records), on="species_key", how="left").with_columns(
        pl.col("group").fill_null("other")
    )
    overall = float(pairs["label"].mean()) if pairs.height else 0.1
    m = p.prior_strength
    groups = (
        pairs.group_by("group")
        .agg(pl.len().alias("n"), pl.col("label").sum().alias("k"))
        .with_columns(((pl.col("k") + m * overall) / (pl.col("n") + m)).alias("rate"))
    )
    species = (
        pairs.group_by("species_key", "group")
        .agg(pl.len().alias("n"), pl.col("label").sum().alias("k"))
        .join(groups.select("group", pl.col("rate").alias("group_rate")), on="group")
        .with_columns(
            ((pl.col("k") + m * pl.col("group_rate")) / (pl.col("n") + m))
            .clip(p.floor, p.cap)
            .alias("p_detect")
        )
        .drop("group_rate")
        .sort("species_key")
    )
    return Detectability(species, groups.sort("group"), overall, p)


def add_detectability(
    gaps: pl.DataFrame,
    records: pl.DataFrame,
    lat0: float,
    params: DetectParams | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Add per-species `p_detect` to `gaps`, estimated from the latest label years of
    `records`. Returns the frame and a short summary for the snapshot metadata."""
    p = params or DetectParams()
    years = records["year"].drop_nulls().n_unique() if "year" in records.columns else 0
    if years < 2:
        return gaps.with_columns(pl.lit(None, dtype=pl.Float64).alias("p_detect")), {}
    det = fit_detectability(records, int(records["year"].max()), lat0, p)
    with_group = gaps.join(_species_groups(records), on="species_key", how="left")
    served = det.relative(with_group) if p.mode == "relative" else det.for_species(with_group)
    out = served.drop("group")
    summary = {
        "mode": p.mode,
        "targeted_level": p.targeted_level,
        "species_estimated": det.species.height,
        "overall_rate": round(det.overall, 4),
        "prior_strength": p.prior_strength,
        "window_years": p.window,
    }
    return out, summary


def within_group_auc(p: np.ndarray, y: np.ndarray, groups: list, min_pairs: int = 300) -> float:
    """AUC computed inside each group (with at least `min_pairs` pairs and both
    outcomes), averaged with weights by size: does the estimate sort easy from hard
    species *within* a group?"""
    frame = pl.DataFrame({"p": p, "y": y, "g": groups})
    total, weight = 0.0, 0
    for _, part in frame.group_by("g"):
        if part.height >= min_pairs and 0 < part["y"].sum() < part.height:
            total += part.height * roc_auc(part["p"], part["y"])
            weight += part.height
    return total / weight if weight else float("nan")


def detectability_report(
    records: pl.DataFrame,
    lat0: float,
    test_year: int,
    strengths: tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 20.0, 50.0),
) -> dict:
    """Fit on label years before `test_year`, predict who is recorded again in it.

    Arms: fixed 0.5 (the old assumption), one overall rate, one rate per taxonomic
    class, and per species with several prior strengths (0 = raw rates)."""
    test = repeat_pairs(records, test_year, lat0).join(
        _species_groups(records.filter(pl.col("year") < test_year)),
        on="species_key",
        how="left",
    )
    y = test["label"].to_numpy()
    before = records.filter(pl.col("year") < test_year)
    arms: dict[str, np.ndarray] = {"fixed_0.5": np.full(len(y), 0.5)}
    base = fit_detectability(before, test_year - 1, lat0)
    arms["overall"] = np.full(len(y), base.overall)
    arms["group"] = (
        test.join(base.groups.select("group", "rate"), on="group", how="left")["rate"]
        .fill_null(base.overall)
        .to_numpy()
    )
    for m in strengths:
        d = fit_detectability(before, test_year - 1, lat0, DetectParams(prior_strength=m))
        arms[f"species_m{m:g}"] = d.for_species(test)["p_detect"].to_numpy()

    labels = pl.Series(y)
    groups = test["group"].fill_null("other").to_list()
    rows = [
        {
            "arm": name,
            "brier": brier(p, y),
            "log_loss": log_loss(p, y),
            "ece": ece(p, y),
            "auc": roc_auc(pl.Series(p), labels),
            "within_group_auc": within_group_auc(p, y, groups),
            "mean_predicted": float(np.mean(p)),
        }
        for name, p in arms.items()
    ]
    return {
        "test_year": test_year,
        "test_pairs": len(y),
        "repeat_rate": float(np.mean(y)),
        "species_estimated": base.species.height,
        "arms": rows,
    }


def format_detectability(report: dict) -> str:
    lines = [
        f"Detectability, test year {report['test_year']}: {report['test_pairs']:,} known "
        f"(species, cell) pairs in revisited cells, recorded again {report['repeat_rate']:.1%}",
        f"{'arm':<16}{'Brier':>9}{'logloss':>9}{'ECE':>8}{'AUC':>7}{'in-group':>9}{'mean':>7}",
    ]
    for r in report["arms"]:
        lines.append(
            f"{r['arm']:<16}{r['brier']:>9.4f}{r['log_loss']:>9.4f}{r['ece']:>8.4f}"
            f"{r['auc']:>7.3f}{r['within_group_auc']:>9.3f}{r['mean_predicted']:>7.3f}"
        )
    return "\n".join(lines)
