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

## Planned evaluation

1. **Hold-out validation.** Hide the most recent year of records, score gaps from the
   rest, and measure how many hidden first-records land in high-gap cells
   (precision@k, AUC) against baselines: random cells, least-surveyed cells, and
   species-distribution-model hot spots.
2. **Field impact.** Count new species-by-cell records and their GBIF downloads and
   citations attributable to GapQuest users, compared with matched regions.
3. **Learned ranking.** Replace the weighted ranker with LightGBM LambdaRank trained
   on quest opens and completions, tracked in MLflow against the baseline above.
