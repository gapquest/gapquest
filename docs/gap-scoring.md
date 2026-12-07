# How GapQuest scores data gaps

GapQuest answers one question for every species *s* and every ~1 km grid cell *c*
in a region: **how likely is it that *s* lives in *c* but nobody has recorded it yet?**
High answers become quests. The code is in
[`jobs/src/gapquest_jobs/gaps.py`](../jobs/src/gapquest_jobs/gaps.py).

## Inputs

Occurrence records from GBIF (which already includes iNaturalist research-grade
observations and eBird), filtered to human observations with coordinates accurate
to 1 km or better, from the last 10 years.

## Model

| Symbol | Meaning | How we estimate it |
|---|---|---|
| E(c) | Survey effort in cell *c* | Number of records in *c*, any species |
| ψ(s, c) | Prior chance *s* occurs in *c* | Share of *surveyed* neighbouring cells (radius 3 km, Gaussian weights, σ = 1.5 km) where *s* was recorded, smoothed with a Beta(0.1, 1.9) prior |
| d(s) | Chance one record from a cell where *s* lives is *s* | Records of *s* divided by all records in the cells where *s* was found |

If *s* were present in *c*, the chance that all E(c) records missed it is
`miss = (1 − d(s))^E(c)`. Bayes' rule gives the probability that *s* is present
but still unrecorded:

```
gap(s, c) = ψ·miss / (ψ·miss + 1 − ψ)
```

This is the classic *expected minus recorded* idea in probabilistic form. It is high
when the neighbours say the species should be there and the cell has had too little
effort to rule it out. It falls toward zero as a cell gets well surveyed, so the
app stops sending people where the answer is already known.

A cell's **expected number of undiscovered species** is the sum of `gap(s, c)` over
all species, and is written to `cells.parquet`.

## Guards

* Pairs where *s* is already recorded in *c* are never scored.
* Cells with zero records are skipped for now: no evidence anyone can reach them
  (open water, private land). Land-cover and public-access layers will replace this.
* Species with fewer than 3 records region-wide are dropped (likely misidentifications).

## From gaps to quests

The job keeps the top 3 species per cell with `gap ≥ 0.15`, up to 3,000 quests per
region, and adds names and taxon groups. Points are `10 + 90·gap`.

The API then ranks quests for a person
([`ml/src/gapquest_ml/ranking.py`](../ml/src/gapquest_ml/ranking.py)) by combining
scientific value (gap), distance, their favourite taxon groups and species rarity.

## Hold-out evaluation (New Jersey, 2026)

Run it with `uv run gapquest-jobs evaluate --region us-nj` (about 5 seconds). Full
report: [results/gap-holdout-us-nj-2026.json](results/gap-holdout-us-nj-2026.json);
code: [`evaluate.py`](../jobs/src/gapquest_jobs/evaluate.py) and
[`learned.py`](../jobs/src/gapquest_jobs/learned.py).

**Setup.** Score gaps from 89,905 GBIF records from 2017–2025 and hide 2026 (10,069
records). A (species, cell) pair is a hit if that species was recorded in that cell
for the first time in 2026. Every scorer ranks the same pairs. The main setting keeps
cells with at least 5 records in 2026, so a miss means people looked and did not
record the species, not that nobody went.

**Learned models, trained without seeing 2026.** Features come from records before
2025 and labels from new records in 2025 (39,530 pairs, 1,147 new records); the
fitted models then score the 2026 pairs. Features: the gap model's neighbour prior
(psi), detectability, survey effort, the gap score itself, how many records and cells
the species has, how many species the cell has, and the species' taxonomic class.
Models: scikit-learn's histogram gradient-boosted trees (the LightGBM family) and a
logistic regression.

**Revisited cells:** 47,983 pairs in 396 cells, 1,119 new records (base rate 2.3%).

| Scorer | AUC | Avg. precision | Precision@100 | Precision@1000 |
| --- | --- | --- | --- | --- |
| **Learned, gradient-boosted trees** | **0.784** | 0.082 | 0.15 | 0.132 |
| **Learned, logistic regression** | 0.774 | **0.086** | **0.21** | **0.136** |
| Most common species | 0.753 | 0.069 | 0.12 | 0.130 |
| Neighbours only (psi) | 0.663 | 0.061 | 0.19 | 0.105 |
| Gap model (hand-built) | 0.616 | 0.050 | **0.21** | 0.099 |
| Gap model, effort per class | 0.593 | 0.040 | 0.11 | 0.063 |
| Least-surveyed cells | 0.596 | 0.036 | 0.15 | 0.046 |
| Random | 0.509 | 0.025 | 0.02 | 0.032 |

**Is the gain real?** AUC differences with 95% intervals from 200 resamples of whole
cells (pairs in one cell are not independent):

| Comparison | AUC difference | 95% interval |
| --- | --- | --- |
| Boosted trees − most common species | +0.031 | +0.017 to +0.045 |
| Boosted trees − hand-built gap model | +0.168 | +0.142 to +0.197 |
| Boosted trees − logistic regression | +0.010 | −0.002 to +0.024 (not significant) |

**What drives the learned model** (drop in AUC when a feature is shuffled): species
record count 0.075, detectability 0.050, taxonomic class 0.033, neighbour prior 0.029;
effort, cell richness and the gap score itself matter little (≤ 0.011).

**What it shows**

* **Learning the trade-off works.** Both learned models beat every hand-built score,
  and the boosted trees beat the strongest baseline (species commonness) by a margin
  whose 95% interval excludes zero.
* **The hand-built gap model's top picks are good, its full ranking is not.** Its top
  100 are right 21% of the time, 10× random and better than least-surveyed cells
  (15%), the rule behind effort-only incentive schemes. Over the whole ranking its
  effort term pushes down common species, which are exactly what people newly record.
* **Rejected idea:** counting effort per taxonomic class made the hand-built model
  worse (AUC 0.59), so it stays off by default (`GapParams.effort_group`).
* **Simple is nearly as good.** Logistic regression is within noise of the boosted
  trees and has the best average precision, so it is a reasonable model to serve
  first.

**Caveats.** One region and one hold-out year. The records are a sample: the job caps
downloads at about 10,000 records per year. A pair counts as a hit only if someone
recorded the species, so "not recorded" mixes "absent" with "missed"; GapQuest's
"searched, not found" reports are meant to separate the two.

**Next.** Serve the learned probability as P(found | visit) inside the
value-of-information ranking ([novelty.md](novelty.md)); repeat the test for other
hold-out years and a second region; track runs in MLflow.

## Further evaluation

1. **Field impact.** Count new species-by-cell records and their GBIF downloads and
   citations attributable to GapQuest users, compared with matched regions.
2. **Learned ranking.** Replace the weighted ranker with LightGBM LambdaRank trained
   on quest opens and completions, tracked in MLflow against the baseline above.
