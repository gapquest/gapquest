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

Each night the job also trains the learned model (see the hold-out evaluation below)
on the latest year and predicts `p_find` for every gap: the chance that a visit to the
cell records the species ([`predict.py`](../jobs/src/gapquest_jobs/predict.py)).
From it, the job works out:

* `P(present) = min(0.95, p_find / 0.5)`, assuming a typical visitor spots a present
  species half the time;
* `info_gain`, the expected information gain of one visit, in bits
  ([`voi.py`](../ml/src/gapquest_ml/voi.py)).

It keeps the top 3 species per cell by `info_gain` (with `p_find ≥ 0.02`), up to
3,000 quests per region, and adds names and taxon groups. Points follow `info_gain`:
the published quest with the most gain gets 100, the least gets 10.

If the model cannot be trained (for example, less than two years of records), the
job falls back to the original rule: the top 3 per cell with `gap ≥ 0.15`, points
`10 + 90·gap`.

The API then ranks quests for a person. The default `ranker=voi`
([`voi_ranking.py`](../ml/src/gapquest_ml/voi_ranking.py)) scores each quest as
`info_gain × P(person goes)`. P(person goes) falls with distance and is higher for
their favourite taxon groups. Each further quest for a species already in the list
counts for less, so one common species cannot fill the list. `ranker=weighted`
([`ranking.py`](../ml/src/gapquest_ml/ranking.py)) is the original score: gap,
distance, favourite groups and rarity. The API uses it automatically when a snapshot
has no `p_find`.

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
| **Learned, gradient-boosted trees** | **0.779** | 0.079 | 0.12 | **0.137** |
| **Learned, logistic regression** | 0.774 | **0.086** | **0.21** | 0.136 |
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
| Boosted trees − most common species | +0.026 | +0.013 to +0.041 |
| Boosted trees − hand-built gap model | +0.163 | +0.137 to +0.192 |
| Boosted trees − logistic regression | +0.005 | −0.007 to +0.018 (not significant) |

**What drives the learned model** (drop in AUC when a feature is shuffled): species
record count 0.063, detectability 0.063, neighbour prior 0.031, taxonomic class 0.029;
effort, cell richness, species range and the gap score itself matter less (≤ 0.016).

**Reproducible.** The same records give the same numbers on every run. Training rows
are sorted before fitting, and gap scores are rounded to 12 decimals, because
parallel sums otherwise differ in the last bits and shift the trees' splits. The
first published run, before this fix, had boosted-tree AUC 0.784; the conclusions
did not change.

**What it shows**

* **Learning the trade-off works.** Both learned models beat every hand-built score,
  and the boosted trees beat the strongest baseline (species commonness) by a margin
  whose 95% interval excludes zero. The backtest below shows this edge over
  commonness needs about 7 years of history; the edge over the gap model holds in
  every year.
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

## Calibration of `p_find` (New Jersey, 2026)

Run it with `uv run gapquest-jobs calibration --region us-nj`. Full report:
[results/calibration-us-nj-2026.json](results/calibration-us-nj-2026.json); code:
[`calibration.py`](../jobs/src/gapquest_jobs/calibration.py).

**Why.** The information-gain ranker uses `p_find` as a real probability, not just to
sort quests, so "18%" must mean 18%. Without calibration, the model's 1,000 most
confident pairs in 2026 were predicted at 20.1% and found at 13.7%.

**How.** A calibration map takes the model's score and returns the rate actually
seen. It is learned on a year the model did not train on, and two kinds are tested:
isotonic regression (any increasing step function) and Platt scaling (a logistic
regression on the log-odds). Both keep the model's order of pairs. All options are
tested on 2026 (47,983 pairs in revisited cells, base rate 2.33%):

| Option | AUC | Brier | Calibration error (ECE) | Top 1,000: predicted / found |
| --- | --- | --- | --- | --- |
| Newest model (2025 labels), no map, as served before | 0.779 | 0.02229 | 0.0056 | 20.1% / 13.7% |
| Model one year older (2024 labels), no map | 0.761 | 0.02264 | 0.0070 | 20.6% / 10.2% |
| One year older + isotonic map learned on 2025 | 0.761 | 0.02236 | 0.0067 | 13.4% / 10.9% |
| One year older + Platt map learned on 2025 | 0.761 | 0.02239 | 0.0066 | 15.9% / 10.2% |
| **Newest model + isotonic map from the older model's 2025 errors** | 0.778 | **0.02211** | 0.0037 | **13.7% / 12.6%** |
| Newest model + Platt map from the older model's 2025 errors | **0.779** | 0.02213 | **0.0035** | 15.6% / 13.7% |

**What it shows**

* **Do not give up recent data to calibrate.** Training one year back costs more
  ranking quality (AUC 0.779 → 0.761) than calibration can repair.
* **The model's errors repeat from year to year.** A map learned from last year's
  model's mistakes also corrects this year's model. Calibration error falls by about
  a third, Brier score improves, and AUC stays the same.
* **Isotonic is used.** Platt is a straight line on the log-odds scale, so it cannot
  correct the far upper tail. That tail is where the information-gain ranker picks
  its quests (`p_find` near 0.25, where a visit is most informative). In the ranker
  comparison below, the gap between predicted and found on VOI's picks is +3 points
  with isotonic, +7 with Platt and +7 with no map. Each person's list also teaches
  the most with isotonic: 0.58 bits, against 0.50 with Platt and 0.57 with no map.

The nightly job therefore trains on the latest year L and learns the map from the
model trained on L-1, scored on L ([`predict.py`](../jobs/src/gapquest_jobs/predict.py)).
It needs three years of records; with fewer, `p_find` is not calibrated.

## Information-gain ranking vs weighted ranking (New Jersey, 2026)

Run it with `uv run gapquest-jobs compare-rankers --region us-nj`. Full report:
[results/ranker-comparison-us-nj-2026.json](results/ranker-comparison-us-nj-2026.json);
code: [`compare_rankers.py`](../jobs/src/gapquest_jobs/compare_rankers.py).

**Setup.** Build both quest pools from records before 2026, exactly as the nightly
job would have on 1 January 2026. The learned model is trained on 2025 labels, and
the isotonic map from the 2024 model's errors on 2025 calibrates `p_find`. Place
300 simulated people at the centres of cells that real people revisited in 2026
(≥ 5 records). Rank each pool for each person and take the top 10. Then check what
happened in 2026.

| Top 10 per person | Weighted | Information gain (VOI) |
| --- | --- | --- |
| Quests in cells people revisited in 2026 | 213 | **601** |
| Found rate in those cells | **20.7%** | 12.8% |
| Model's predicted find rate for the same quests | 10.3% | 15.7% |
| Bits learned per visited quest (actual outcome) | **0.318** | 0.288 |
| Bits learned per person (whole list) | 0.226 | **0.577** |
| Expected bits per quest | 0.261 | **0.308** |
| Different species in the list | 6.3 | **10.0** |
| Mean distance | 4.9 km | **3.2 km** |

"Bits learned" uses the actual 2026 outcome. A find removes all doubt about the
pair. A miss in a visited cell lowers the belief that the species is there. Both
are measured against the same learned belief for both rankers.

**What it shows**

* **Each person's list teaches about 2.5× more with VOI** (0.58 vs 0.23 bits). This
  is mostly because its quests are close by, in places people really go, and do not
  repeat one species.
* **Each weighted quest that does get visited is found more often in 2026** (21% vs
  13%), and teaches a little more per visit. The backtest shows this is not general:
  it held in only 3 of 6 years.
* **Calibration narrowed the gap on VOI's picks** from 18.5% predicted / 11.7% found
  (before) to 15.7% / 12.8%. Some over-confidence remains: picking the pairs with the
  highest predictions also picks some whose predictions are too high.
* **The model under-rates the weighted ranker's picks** (10% predicted, 21% found).
  Those are lightly surveyed cells that got many visits in 2026. The model cannot
  know how many visits a cell will get next year, and visits drive new records.

**Caveats.** Expected bits favour VOI by design, because VOI maximises them. People
are placed in revisited cells, which favours nearby quests. Detectability is a fixed
0.5. This is one year in one region. The real test is in the field: an interleaving
test with real users.

The app uses VOI by default, and `ranker=weighted` stays available for comparison.

**Next.** Learn detectability per species instead of a fixed 0.5; repeat the tests in
a second region (see the backtest below for other years). All reports can be logged
to MLflow with `--track`.

## Backtest across years (New Jersey, 2021–2026)

Run it with `uv run gapquest-jobs backtest --region us-nj` (about 1 minute). Full
report: [results/backtest-us-nj-2021-2026.json](results/backtest-us-nj-2021-2026.json);
code: [`backtest.py`](../jobs/src/gapquest_jobs/backtest.py).

**Why.** Every result above comes from one hidden year, 2026, and one year can be
lucky. The backtest repeats all three tests (hold-out, calibration, ranker
comparison) with each year from 2021 to 2026 hidden in turn, each seeing only
records up to that year. 2021 is the first fair year: it needs two earlier label
years plus some history before them, and the records start in 2017.

| Hidden year | AUC learned | AUC commonness | AUC gap model | Lift over commonness (95% low) | ECE raw → calibrated | Bits per person, weighted / VOI | Found rate, weighted / VOI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2021 | 0.717 | 0.727 | 0.641 | -0.010 (-0.024) | 0.0193 → 0.0105 | 0.65 / **0.83** | 16% / 14% |
| 2022 | 0.709 | 0.703 | 0.587 | +0.006 (-0.009) | 0.0147 → 0.0061 | 0.35 / **0.65** | 11% / 15% |
| 2023 | 0.705 | 0.715 | 0.585 | -0.010 (-0.028) | 0.0115 → 0.0073 | 0.25 / **0.60** | 11% / 15% |
| 2024 | 0.735 | 0.722 | 0.618 | +0.014 (+0.002) | 0.0041 → 0.0076 | 0.32 / **0.54** | 20% / 10% |
| 2025 | 0.750 | 0.720 | 0.578 | +0.031 (+0.015) | 0.0042 → 0.0036 | 0.32 / **0.66** | 14% / 16% |
| 2026 | 0.779 | 0.753 | 0.616 | +0.026 (+0.013) | 0.0056 → 0.0037 | 0.23 / **0.58** | 21% / 13% |

**How often each claim held:**

| Claim | Years |
| --- | --- |
| Learned model beats species commonness (95% interval above zero) | 3 of 6 |
| Learned model beats the hand-built gap model (95% interval above zero) | 6 of 6 |
| Promotion gate passes (must beat the gap model, the fallback) | 6 of 6 |
| Isotonic map lowers calibration error (ECE) | 5 of 6 |
| Calibration costs at most 0.005 AUC | 6 of 6 |
| VOI lists teach more per person than weighted lists | 6 of 6 |
| VOI lists hold more different species | 6 of 6 |
| Weighted quests are found more often | 3 of 6 |

**Is it the year or the amount of history?** Hiding later years also gives the
model more years of history to learn from. Rerunning each year with only 4 years of
history (as much as 2021 had) separates the two:

| Hidden year | 4 years of history: AUC, lift (95% low) | All history: AUC, lift (95% low) |
| --- | --- | --- |
| 2022 | 0.689, -0.000 (-0.018) | 0.709, +0.006 (-0.009) |
| 2023 | 0.652, -0.027 (-0.046) | 0.705, -0.010 (-0.028) |
| 2024 | 0.694, +0.011 (-0.005) | 0.735, +0.014 (+0.002) |
| 2025 | 0.689, +0.006 (-0.015) | 0.750, +0.031 (+0.015) |
| 2026 | 0.739, +0.014 (-0.001) | 0.779, +0.026 (+0.013) |

**What it shows**

* **Solid in every year:**
  * the learned model beats the hand-built gap model;
  * VOI lists teach more per person (1.3× to 2.6×) and hold more different species;
  * calibration never costs ranking quality.
* **The edge over species commonness needs history.** The learned model beats
  commonness in 3 of 6 years (2024–2026). With only 4 years of history it never
  does, in any year. With 7 or more years it does in every year tested. A new
  region with little history should not expect it at first.
* **"Weighted quests are found more often" is not a general result.** It held in 3
  of 6 years; the 2026 result alone overstated it.
* **Calibration helps in 5 of 6 years.** In 2024 the raw model was already well
  calibrated (ECE 0.0041) and the map made it slightly worse (0.0076).

**The backtest changed the promotion gate.** The gate first required the learned
model to beat species commonness *and* the gap model. In 2021–2023 that would have
failed and sent the app back to the gap score, a model the learned one beats by
0.08 to 0.12 AUC. The gate now requires beating the gap model, which is what the
app falls back to. Species commonness is still reported with every run, as a
reference ([`promotion.py`](../jobs/src/gapquest_jobs/promotion.py)).

## Further evaluation

1. **Field impact.** Count new species-by-cell records and their GBIF downloads and
   citations attributable to GapQuest users, compared with matched regions.
2. **Learned ranking.** Replace the weighted ranker with LightGBM LambdaRank trained
   on quest opens and completions, tracked in MLflow against the baseline above.
