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

Run it with `uv run gapquest-jobs evaluate --region us-nj`. Full report:
[results/gap-holdout-us-nj-2026.json](results/gap-holdout-us-nj-2026.json); code:
[`evaluate.py`](../jobs/src/gapquest_jobs/evaluate.py).

**Setup.** Fit the model on 89,905 GBIF records from 2017–2025 and hide 2026
(10,069 records). A (species, cell) pair the model scored is a hit if that species was
recorded in that cell for the first time in 2026. Every scorer ranks the same pairs.
The main setting keeps cells with at least 5 records in 2026, so a miss means people
looked and did not record the species, not that nobody went.

**Revisited cells:** 47,983 pairs in 396 cells, 1,119 new records (base rate 2.3%).

| Scorer | AUC | Avg. precision | Precision@100 | Precision@1000 |
| --- | --- | --- | --- | --- |
| Gap model | 0.616 | 0.050 | **0.21** | 0.099 |
| Gap model, effort per class | 0.593 | 0.040 | 0.11 | 0.063 |
| Neighbours only (psi) | 0.663 | 0.061 | 0.19 | 0.105 |
| Most common species | **0.753** | **0.069** | 0.12 | **0.130** |
| Least-surveyed cells | 0.596 | 0.036 | 0.15 | 0.046 |
| Random | 0.509 | 0.025 | 0.02 | 0.032 |

**What it shows**

* The gap model's top 100 predictions are right 21% of the time, **10× random** and
  better than sending people to the least-surveyed cells (15%), the rule behind
  effort-only incentive schemes.
* Over the whole ranking it is **beaten by two simple baselines**: neighbours only
  (AUC 0.66) and, most strongly, species commonness (AUC 0.75). New records in
  revisited cells are mostly common species that had simply not been logged there.
  The model's effort term pushes those down, because many records in a cell make a
  common species look "ruled out".
* **Rejected idea:** counting effort per taxonomic class (bird checklists are not a
  search for plants) made the main result worse (AUC 0.59), so it stays off by default
  (`GapParams.effort_group`).

**Next.** Learn the combination instead of fixing it by hand: a model trained on the
same inputs (neighbour prior, effort, detectability, species commonness, taxon group)
with a time split (features from 2017–2024 predicting 2025, tested on 2026), compared
with the table above.

**Caveats.** The records are a sample: the job caps downloads at about 10,000 records
per year. Results are for one region and one hold-out year.

## Further evaluation

1. **Field impact.** Count new species-by-cell records and their GBIF downloads and
   citations attributable to GapQuest users, compared with matched regions.
2. **Learned ranking.** Replace the weighted ranker with LightGBM LambdaRank trained
   on quest opens and completions, tracked in MLflow against the baseline above.
