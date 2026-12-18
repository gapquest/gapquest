# How GapQuest scores data gaps

GapQuest answers one question for every species *s* and every ~1 km grid cell *c*
in a region: **how likely is it that *s* lives in *c* but nobody has recorded it yet?**
High answers become quests. The code is in
[`jobs/src/gapquest_jobs/gaps.py`](../jobs/src/gapquest_jobs/gaps.py).

## Inputs

Occurrence records from GBIF (which already includes iNaturalist research-grade
observations and eBird), filtered to human observations with coordinates accurate
to 1 km or better, from the last 10 years. Each night only the two newest years
are downloaded again; the full 10 years are downloaded every Sunday
([data-sources.md](data-sources.md)).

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

* `p_detect`, the chance that someone searching for the species spots it if it is
  there, per species ([`detectability.py`](../jobs/src/gapquest_jobs/detectability.py);
  see "Detectability per species" below);
* `P(present) = min(0.95, p_find / p_detect)`;
* `info_gain`, the expected information gain of one visit, in bits
  ([`voi.py`](../ml/src/gapquest_ml/voi.py)).

It keeps the best quests by `info_gain` (with `p_find ≥ 0.02`): at most 3 per cell,
up to 3,000 per region, and each taxon group gets at most its share of the
candidates (see "Quests shared among taxon groups" below). It adds names and taxon
groups. Points follow `info_gain`: the published quest with the most gain gets 100,
the least gets 10.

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
  every year. *Later check:* with intervals over 10 km blocks instead of cells, the
  edge over commonness is not significant in New Jersey
  ([spatial block cross-validation](#spatial-block-cross-validation-20242026)).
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
seen. It is learned on a year the model did not train on, and three kinds are
tested:

* isotonic regression: any increasing step function;
* centred isotonic: the same steps, with straight lines joining the centre of each
  step, so neighbours are not tied;
* Platt scaling: a logistic regression on the log-odds.

None of them reverses the model's order of pairs. All options are tested on 2026
(47,983 pairs in revisited cells, base rate 2.33%). "Different values" counts how
many different `p_find` values the 1,000 most confident pairs get:

| Option | AUC | Brier | Calibration error (ECE) | Top 1,000: predicted / found | Different values in top 1,000 |
| --- | --- | --- | --- | --- | --- |
| Newest model (2025 labels), no map | 0.779 | 0.02229 | 0.0056 | 20.1% / 13.7% | 933 |
| Model one year older (2024 labels), no map | 0.761 | 0.02264 | 0.0070 | 20.6% / 10.2% | 951 |
| One year older + isotonic map learned on 2025 | 0.761 | 0.02236 | 0.0067 | 13.4% / 10.9% | 10 |
| One year older + Platt map learned on 2025 | 0.761 | 0.02239 | 0.0066 | 15.9% / 10.2% | 945 |
| Newest model + isotonic map from the older model's 2025 errors | 0.778 | **0.02211** | 0.0037 | 13.7% / 12.6% | 5 |
| **Newest model + centred isotonic map (served)** | **0.779** | 0.02213 | **0.0034** | **12.8% / 13.7%** | 928 |
| Newest model + Platt map from the older model's 2025 errors | **0.779** | 0.02213 | 0.0035 | 15.6% / 13.7% | 936 |

**What it shows**

* **Do not give up recent data to calibrate.** Training one year back costs more
  ranking quality (AUC 0.779 → 0.761) than calibration can repair.
* **The model's errors repeat from year to year.** A map learned from last year's
  model's mistakes also corrects this year's model. Calibration error falls by about
  a third, Brier score improves, and AUC stays the same.
* **Platt is too high at the top.** It is a straight line on the log-odds scale,
  so it cannot correct the far upper tail, which is where the information-gain
  ranker picks its quests. On the top 1,000 it predicted 15.6% against 13.7% found.
* **Plain isotonic ties the top quests.** Its top step is its widest, because few
  pairs score that high. The 1,000 most confident pairs got only 5 different
  values, and in Massachusetts all 3,000 published quests got the same `p_find`
  (0.169), so the model no longer told them apart. This held in every year and
  both regions of the backtest (3 to 17 values in the top 1,000).
* **Centred isotonic was served** (until December 2026; see the update below). It keeps the isotonic level (calibration error
  0.0034 against 0.0037) and the model's full order (AUC 0.779, as with no map),
  and its top 1,000 were the closest to what was found (12.8% against 13.7%; in
  Massachusetts 8.9% against 9.0%). Above the centre of the top step there is no
  evidence that higher scores are found more often, so the map stays flat there:
  in Massachusetts 388 of 3,000 quests share the top value, and detectability and
  the gap order them.

The nightly job therefore trains on the latest year L and learns the map from the
model trained on L-1, scored on L ([`predict.py`](../jobs/src/gapquest_jobs/predict.py)).
Run the comparison with `uv run gapquest-jobs calibration --region us-nj` (or `us-ma`,
`us-md`).

### Update, December 2026: Platt is served

Maryland showed a weakness of the centred map. In 2026 the newest model scored its
top pairs higher than the older model had, and the map, learned on the older
model's scores, pushed them higher still: its top 1,000 were predicted at 30% and
found at 12%, worse than no map (25%). The comparison was repeated on 12
region-years (New Jersey, Massachusetts and Maryland, 2023–2026), newest model
plus each map:

| Map | Mean log loss | Best log loss | Mean ECE | Mean top-1,000 gap (predicted − found) | Different values in top 1,000 |
| --- | --- | --- | --- | --- | --- |
| None | 0.1044 | 3 of 12 | 0.0057 | 0.071 | 915 |
| Centred isotonic (served before) | 0.1064 | 1 of 12 | 0.0050 | 0.033 | 867 |
| **Platt (served now)** | **0.1040** | **8 of 12** | **0.0048** | **0.030** | 913 |
| Isotonic | 0.1066 | 0 of 12 | 0.0049 | 0.032 | 3–36 |

AUC is the same for all (the maps keep the order). Platt's Brier score was also
best (7 of 12). Being two numbers, it cannot bend at the top. That is why it
looked too high in New Jersey 2026 alone (above), but over 12 region-years it was
closer at the top than the centred map, and it never pushed predictions the wrong
way.

Effect on recommendations (compare-rankers, VOI bits per person's top 10, centred
→ Platt): Maryland 0.658 → 0.690, 0.761 → 0.830, 0.529 → 0.627 (2024–2026); New
Jersey 0.679 → 0.721, 0.894 → 0.982, 0.811 → 0.784; Massachusetts 0.789 → 0.814,
0.583 → 0.613, 0.523 → 0.547. Better in 8 of 9.

Still open: the quests a person is shown remain too optimistic (Maryland 2026:
mean `p_find` 0.21 shown, 8.4% found; 0.195 and 5.0% with the centred map). Part
is selection: picking the highest predictions also picks the ones that are too high.

The served map is one setting, `SERVED_CALIBRATION` in
[`predict.py`](../jobs/src/gapquest_jobs/predict.py); the backtest's calibration
claims follow it. Full rows:
[results/calibration-platt-vs-centred-2023-2026.json](results/calibration-platt-vs-centred-2023-2026.json).
Sections below that name the centred map report results from before this change.
It needs three years of records; with fewer, `p_find` is not calibrated.

## Detectability per species (New Jersey, 2026)

Run it with `uv run gapquest-jobs detectability --region us-nj`. Full report:
[results/detectability-us-nj-2026.json](results/detectability-us-nj-2026.json);
code: [`detectability.py`](../jobs/src/gapquest_jobs/detectability.py).

**Why.** The information-gain maths needs the chance that a visit spots a species
that is there. It used to be 0.5 for every species. A miss on an easy species
(a beech tree) says much more than a miss on a hard one (a sedge), so this number
decides which quests are worth a visit.

**Estimate.** Take (species, cell) pairs where the species was already recorded, so
it is known to live there, and the cell was revisited in a later year (at least 5
records). The share of those revisits that recorded it again, over the last three
years, estimates how often it gets recorded. Species with few such pairs are pulled
toward their taxonomic class's rate (empirical Bayes, a prior worth 5 visits).

**Test on 2026** (14,641 known pairs in revisited cells, re-recorded
11.2% of the time), using only years before 2026:

| Estimate | Brier | AUC | AUC within a class |
| --- | --- | --- | --- |
| Fixed 0.5 (old) | 0.250 | 0.500 | 0.500 |
| One rate per class | 0.097 | 0.674 | 0.500 |
| **Per species, shrunk to its class** | **0.093** | **0.747** | **0.711** |

Per species beats the fixed 0.5 and one rate per class in every year from 2021 to
2026, and sorts easy from hard species within a class (AUC 0.68–0.71) in every year
(see the backtest below). It runs a little high (about 15% predicted against 11%
found in 2026), as re-recording rates drift down over the years.

**The first version was rejected: it moved quests to birds.** Served as they are,
the rates raised birds from 40% to 88% of quests and cut plants from 52% to 8%. The
reason: the rate measures how often *the people already recording* log a species
again, and in GBIF that is mostly eBird birders, who log every bird. Birds are
re-recorded about 21% of the time, flowering plants about 8%. Between classes the
rate mostly shows who records, not how hard a species is to see. Serving it would
have repeated the recording bias GapQuest exists to correct.

**Served: detectability relative to the class.** Each species keeps its odds against
its class, and every class is placed at the same level, the assumed chance that
someone *searching* for the species spots it (0.5):

    logit(p_detect) = logit(0.5) + logit(rate_species) − logit(rate_class)

So an easy plant scores high against other plants, and plants as a whole are not
marked down for being recorded less. The 0.5 level is still an assumption, because
GBIF cannot measure targeted searches; GapQuest's "searched, not found" reports are
meant to measure it.

**Effect.** The published quests now lean to plants (71% plants, 23% birds), led by
plants that are easy to spot, such as American beech, American holly and skunk
cabbage. Plants are under-recorded compared with birds, so this fits GapQuest's
purpose. Each person's top 10 stays close to the weighted ranker's mix (see below).

## Information-gain ranking vs weighted ranking (New Jersey, 2026)

Run it with `uv run gapquest-jobs compare-rankers --region us-nj`. Full report:
[results/ranker-comparison-us-nj-2026.json](results/ranker-comparison-us-nj-2026.json);
code: [`compare_rankers.py`](../jobs/src/gapquest_jobs/compare_rankers.py).

**Setup.** Build each quest pool from records before 2026, exactly as the nightly
job would have on 1 January 2026. The learned model is trained on 2025 labels, the
centred isotonic map from the 2024 model's errors on 2025 calibrates `p_find`, and
detectability comes from 2023–2025. Place 300 simulated people at the centres of
cells that real people revisited in 2026 (≥ 5 records). Rank each pool for each
person and take the top 10. Then check what happened in 2026. Three rankers:
weighted (the original), VOI with the old fixed detectability of 0.5, and VOI with
per-species detectability (what the app serves).

| Top 10 per person | Weighted | VOI, fixed 0.5 | VOI, per-species (served) |
| --- | --- | --- | --- |
| Quests in cells people revisited in 2026 | 213 | **685** | 557 |
| Found rate in those cells | **20.7%** | 13.7% | 16.0% |
| Model's predicted find rate for the same quests | 9.8% | 13.4% | 14.5% |
| Bits learned per visited quest (actual outcome) | 0.333 | 0.348 | **0.391** |
| Bits learned per person (whole list) | 0.236 | **0.795** | 0.726 |
| Expected bits per quest | 0.303 | 0.358 | **0.387** |
| Different species in the list | 6.3 | **10.0** | 9.9 |
| Mean distance | 4.9 km | **3.3 km** | 4.0 km |
| Birds / plants in the lists | 35% / 51% | 45% / 37% | 33% / 50% |

"Bits learned" uses the actual 2026 outcome. A find removes all doubt about the
pair. A miss in a visited cell lowers the belief that the species is there. All
three lists are scored against the same belief: the learned `p_find` with
per-species detectability. Under the old fixed 0.5 the per-person bits are
0.22, 0.69 and 0.54.

**What it shows**

* **Both VOI rankers teach far more per person than the weighted ranker**
  (0.80 and 0.73 against 0.24 bits), with 10 different species instead of 6.
* **Per-species detectability makes each visit more informative** (0.391 against
  0.348 bits per visited quest; more in all 6 backtest years in both regions). It
  also keeps the lists balanced (33% birds against 45% with the fixed 0.5).
* **Per person, the two VOI rankers are about even.** In 2026 the fixed 0.5 teaches
  more per person, because more of its quests sit in the busy cells where 2026's
  recorders happened to go; across six years each version wins three (four of six
  in Massachusetts). Whether
  GapQuest users go where a quest sends them is what the field test will show.
* **The weighted ranker's quests are found most often in 2026**
  (21% against 14% and 16%), but only in 4 of 6 years (6 of 6 in Massachusetts).

**Caveats.** Expected bits favour VOI by design, because VOI maximises them. People
are placed in revisited cells, which favours quests in busy places. The level of
detectability for a targeted search (0.5) is assumed. The real test is in the field:
an interleaving test with real users.

The app uses VOI with per-species detectability by default, and `ranker=weighted`
stays available for comparison.

**Next.** Measure targeted detectability with "searched, not found" reports. All
reports can be logged to MLflow with `--track`. The same tests in a second region:
[Massachusetts](#second-region-massachusetts-20212026).

## Backtest across years (New Jersey, 2021–2026)

Run it with `uv run gapquest-jobs backtest --region us-nj` (about 1 minute). Full
report: [results/backtest-us-nj-2021-2026.json](results/backtest-us-nj-2021-2026.json);
code: [`backtest.py`](../jobs/src/gapquest_jobs/backtest.py).

**Why.** Every result above comes from one hidden year, 2026, and one year can be
lucky. The backtest repeats all three tests (hold-out, calibration, ranker
comparison) with each year from 2021 to 2026 hidden in turn, each seeing only
records up to that year. 2021 is the first fair year: it needs two earlier label
years plus some history before them, and the records start in 2017.

| Hidden year | AUC learned | AUC commonness | AUC gap model | Lift over commonness (95% low) | ECE raw → calibrated | Detectability AUC within class | Bits per person: weighted / VOI 0.5 / VOI per species | Bits per visited quest: VOI 0.5 / per species |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2021 | 0.717 | 0.727 | 0.641 | -0.010 (-0.024) | 0.0193 → 0.0102 | 0.71 | 0.82 / 1.20 / 1.39 | 0.36 / **0.45** |
| 2022 | 0.709 | 0.703 | 0.587 | +0.006 (-0.009) | 0.0147 → 0.0061 | 0.69 | 0.45 / 0.77 / 0.95 | 0.40 / **0.45** |
| 2023 | 0.705 | 0.715 | 0.585 | -0.010 (-0.028) | 0.0115 → 0.0072 | 0.69 | 0.29 / 0.72 / 0.67 | 0.36 / **0.38** |
| 2024 | 0.735 | 0.722 | 0.618 | +0.014 (+0.002) | 0.0041 → 0.0074 | 0.68 | 0.32 / 0.58 / 0.56 | 0.28 / **0.32** |
| 2025 | 0.750 | 0.720 | 0.578 | +0.031 (+0.015) | 0.0042 → 0.0027 | 0.69 | 0.37 / 0.74 / 0.88 | 0.35 / **0.43** |
| 2026 | 0.779 | 0.753 | 0.616 | +0.026 (+0.013) | 0.0056 → 0.0034 | 0.71 | 0.24 / 0.79 / 0.73 | 0.35 / **0.39** |

**How often each claim held:**

| Claim | Years |
| --- | --- |
| Learned model beats species commonness (95% interval above zero) | 3 of 6 |
| Learned model beats the hand-built gap model (95% interval above zero) | 6 of 6 |
| Promotion gate passes (must beat the gap model, the fallback) | 6 of 6 |
| Served calibration map (centred isotonic) lowers calibration error (ECE) | 5 of 6 |
| Calibration costs at most 0.005 AUC | 6 of 6 |
| Served map keeps the top 1,000 predictions apart (at least 80% as many values as raw) | 6 of 6 |
| Plain isotonic ties the top 1,000 predictions (fewer than 50 different values) | 6 of 6 |
| Per-species detectability predicts re-finds better than a fixed 0.5 (Brier) | 6 of 6 |
| Per-species detectability predicts re-finds better than one rate per class (Brier) | 6 of 6 |
| VOI lists teach more per person than weighted lists | 6 of 6 |
| Per-species detectability sorts easy from hard species within a group (AUC >= 0.6) | 6 of 6 |
| VOI with per-species detectability teaches more than VOI with a fixed 0.5 | 3 of 6 |
| VOI with per-species detectability teaches more per visited quest than fixed 0.5 | 6 of 6 |
| Per-species detectability does not shift lists toward birds (at most +5 points) | 6 of 6 |
| VOI lists hold more different species | 6 of 6 |
| Weighted quests are found more often | 4 of 6 |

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
  * VOI lists teach more per person than weighted lists and hold more different
    species;
  * calibration never costs ranking quality;
  * per-species detectability predicts re-finds better than a fixed 0.5 or one rate
    per class, sorts easy from hard species within a class, makes each visited quest
    more informative, and does not push lists toward birds.
* **The edge over species commonness needs history.** The learned model beats
  commonness in 3 of 6 years (2024–2026). With only 4 years of history it never
  does, in any year. With 7 or more years it does in every year tested. In
  Massachusetts it wins even with 4 years in most years, so this is about New
  Jersey's data, not a rule (see the second region below).
* **"Weighted quests are found more often" is not a general result in New
  Jersey.** It held in 4 of 6 years; the 2026 result alone overstated it.
* **Per person, VOI with per-species detectability and VOI with the fixed 0.5 are
  even** (each wins 3 of 6 years), though per-species wins every year per visited
  quest.
* **Calibration helps in 5 of 6 years.** In 2024 the raw model was already well
  calibrated (ECE 0.0041) and the map made it slightly worse (0.0074).

**The backtest changed the promotion gate.** The gate first required the learned
model to beat species commonness *and* the gap model. In 2021–2023 that would have
failed and sent the app back to the gap score, a model the learned one beats by
0.08 to 0.12 AUC. The gate now requires beating the gap model, which is what the
app falls back to. Species commonness is still reported with every run, as a
reference ([`promotion.py`](../jobs/src/gapquest_jobs/promotion.py)).

## Second region: Massachusetts (2021–2026)

Every result above comes from New Jersey. To check that the methods carry over,
the same code ran unchanged on Massachusetts (`us-ma`): a state of similar size
with a similar number of GBIF records (about 10,000 a year from 2017 to 2026).
Run it with `uv run gapquest-jobs backtest --region us-ma`. Full reports:
[backtest](results/backtest-us-ma-2021-2026.json),
[hold-out](results/gap-holdout-us-ma-2026.json),
[calibration](results/calibration-us-ma-2026.json),
[detectability](results/detectability-us-ma-2026.json),
[ranker comparison](results/ranker-comparison-us-ma-2026.json).

| Hidden year | AUC learned | AUC commonness | AUC gap model | Lift over commonness (95% low) | ECE raw → calibrated | Detectability AUC within class | Bits per person: weighted / VOI 0.5 / VOI per species | Bits per visited quest: VOI 0.5 / per species |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2021 | 0.763 | 0.724 | 0.600 | +0.039 (+0.028) | 0.0061 → 0.0065 | 0.69 | 0.49 / 0.96 / 0.94 | 0.31 / **0.35** |
| 2022 | 0.767 | 0.736 | 0.589 | +0.031 (+0.016) | 0.0082 → 0.0051 | 0.69 | 0.35 / 1.09 / 1.21 | 0.37 / **0.43** |
| 2023 | 0.766 | 0.720 | 0.613 | +0.046 (+0.032) | 0.0046 → 0.0025 | 0.72 | 0.43 / 1.05 / 1.06 | 0.30 / **0.37** |
| 2024 | 0.748 | 0.714 | 0.604 | +0.034 (+0.019) | 0.0059 → 0.0035 | 0.72 | 0.22 / 0.59 / 0.66 | 0.29 / **0.40** |
| 2025 | 0.788 | 0.756 | 0.634 | +0.032 (+0.015) | 0.0054 → 0.0052 | 0.73 | 0.16 / 0.47 / 0.54 | 0.31 / **0.40** |
| 2026 | 0.771 | 0.729 | 0.598 | +0.043 (+0.027) | 0.0069 → 0.0060 | 0.72 | 0.33 / 0.58 / 0.40 | 0.32 / **0.34** |

**Each claim, in both regions** (years held out of 6):

| Claim | New Jersey | Massachusetts |
| --- | --- | --- |
| Learned model beats species commonness (95% interval above zero) | 3 | **6** |
| Learned model beats the hand-built gap model (95% interval above zero) | 6 | 6 |
| Promotion gate passes (must beat the gap model, the fallback) | 6 | 6 |
| Served calibration map (centred isotonic) lowers calibration error (ECE) | 5 | 5 |
| Calibration costs at most 0.005 AUC | 6 | 6 |
| Served map keeps the top 1,000 predictions apart | 6 | 6 |
| Plain isotonic ties the top 1,000 predictions | 6 | 6 |
| Per-species detectability predicts re-finds better than a fixed 0.5 (Brier) | 6 | 6 |
| Per-species detectability predicts re-finds better than one rate per class (Brier) | 6 | 6 |
| VOI lists teach more per person than weighted lists | 6 | 6 |
| Per-species detectability sorts easy from hard species within a group (AUC >= 0.6) | 6 | 6 |
| VOI with per-species detectability teaches more than VOI with a fixed 0.5 | 3 | 4 |
| VOI with per-species detectability teaches more per visited quest than fixed 0.5 | 6 | 6 |
| Per-species detectability does not shift lists toward birds (at most +5 points) | 6 | 6 |
| VOI lists hold more different species | 6 | 6 |
| Weighted quests are found more often | 4 | 6 |

**What it shows**

* **The core results carry over.** Everything that held in every New Jersey year
  also holds in every Massachusetts year: the learned model beats the gap model
  (by 0.14 to 0.18 AUC), VOI lists teach more per person than weighted lists
  (1.2 to 3.4 times as much), and per-species detectability predicts better, sorts species
  within a class (AUC 0.69–0.73) and makes each visited quest more informative.
* **The learned model beats commonness in every Massachusetts year**, and with
  only 4 years of history in 4 of 5 years. The New Jersey finding that this
  "needs about 7 years of history" was about New Jersey's data, not a rule.
* **The two VOI versions are still about even per person** (4 of 6 years here,
  3 of 6 in New Jersey); per visited quest, per-species detectability wins every
  year in both.
* **Weighted quests are found more often in every Massachusetts year.** VOI trades
  find rate for information, by design; the field test will show which matters
  more to users.
* **The quests follow the region's records.** Birds are 43% of Massachusetts
  records (31% in New Jersey), and 60% of its published quests (23% in New
  Jersey). Per-species detectability does not add to that: VOI with it holds no
  more birds than VOI with the fixed 0.5 in any year.
* **It found a bug that New Jersey hid.** With the plain isotonic map every
  Massachusetts quest had the same `p_find`; that is why the centred map is now
  served (see the calibration section).

## Learned ranker vs the VOI formula (2021–2026)

Run it with `uv run gapquest-jobs ranker --region us-nj` (one year, about
15 seconds) or `uv run gapquest-jobs backtest --region us-nj` (all years, about
8 minutes). Full reports:
[New Jersey](results/learned-ranker-backtest-us-nj-2021-2026.json),
[Massachusetts](results/learned-ranker-backtest-us-ma-2021-2026.json); code:
[`ranker.py`](../jobs/src/gapquest_jobs/ranker.py) (training and gate) and
[`learned_ranking.py`](../ml/src/gapquest_ml/learned_ranking.py) (serving).

**The question.** The VOI ranker is a formula: P(go) x expected information gain.
Can a model trained on what past visits actually taught order the same quests
better?

**Set-up.** Nothing from the test year Y is used for training:

1. **Training data, label year Y-1.** The same simulated people as the ranker
   comparison (at cells revisited in Y-1). For each person, the formula's best 100
   quests are the candidates. Only candidates in revisited cells have a known
   outcome, so only they are training rows. Each row's relevance is what the visit
   taught (realized bits, the comparison's own measure), cut into 5 grades at the
   training year's quintiles.
2. **Model.** LightGBM LambdaRank on 18 features: the formula's own inputs and
   value (`p_find`, `p_detect`, `p_present`, information gain, P(go), VOI value),
   distance, gap, effort, how common the species is, misses, favourite and taxon
   group. Small and fixed in advance (15 leaves, 200 trees, learning rate 0.05);
   nothing was tuned on the test years.
3. **Test, year Y.** The model re-orders each person's best 100 VOI candidates, with
   the same `why` labels and species-variety pass, and is scored like the other
   rankers.
4. **Gate.** The learned ranker replaces the formula only if it teaches more per
   person, with the 95% interval (people resampled 1,000 times) above zero.

**Results.** Bits per person, the formula against the learned ranker:

| Hidden year | NJ: VOI / learned | NJ: difference (95% interval) | MA: VOI / learned | MA: difference (95% interval) |
| --- | --- | --- | --- | --- |
| 2021 | 1.39 / 0.88 | −0.50 (−0.65 to −0.36) | 0.94 / 0.95 | +0.01 (−0.07 to +0.09) |
| 2022 | 0.95 / 0.58 | −0.36 (−0.48 to −0.24) | 1.21 / 1.05 | −0.16 (−0.27 to −0.06) |
| 2023 | 0.67 / 0.45 | −0.22 (−0.31 to −0.15) | 1.06 / 0.96 | −0.10 (−0.21 to −0.00) |
| 2024 | 0.56 / 0.23 | −0.33 (−0.41 to −0.26) | 0.67 / 0.85 | **+0.18 (+0.11 to +0.27)** |
| 2025 | 0.88 / 0.95 | +0.07 (−0.04 to +0.19) | 0.54 / 0.57 | +0.03 (−0.05 to +0.12) |
| 2026 | 0.73 / 0.51 | −0.22 (−0.30 to −0.12) | 0.40 / 0.12 | −0.28 (−0.33 to −0.23) |

The learned ranker passes the gate in 1 of 12 region-years (Massachusetts 2024) and
is ahead on the point estimate in 4. **The gate keeps the formula**: the nightly
job writes no model, and the API serves VOI.

**Why it loses.** Per visited quest the learned ranker teaches about as much as the
formula (New Jersey 0.32–0.52 bits against 0.32–0.45). It loses on which quests
get visited at all: its lists are 7.5–10 km away on average, against 3–5 km for the
formula. The training rows are only quests in cells someone revisited, so the model
never sees a quest nobody went to, and cannot learn that far quests are less often
visited. The formula has that knowledge built in (P(go) falls with distance).

Two things were tried along the way, and both are reported:

* **A mismatch, fixed.** The first version trained on each person's best 100
  candidates but scored every quest within 25 km when ranking. Scoring the same
  100 brought the lists from 14–17 km to 7.5–10 km; it passed 3 of 12 years before
  and 1 of 12 after. The fix is kept because training and serving must match.
* **Unvisited quests as grade 0.** Keeping every candidate and giving those in cells
  nobody revisited the lowest grade passed in all 12 years. It is not used: it wins
  by learning a weakness of the simulation, which counts a quest as visited if
  anyone recorded in its cell, however far it is from the simulated person. Its
  lists were 10–15 km away and taught no more per visit.

**What this means.** Past GBIF records say what a visit teaches, but not whether
a person would make the visit. That needs data from the app: which quests people
open, start, search and find (the quest events). The pipeline, gate and MLflow
logging are in place, so retraining on those events is a change of training data,
not a new system.

## Quests shared among taxon groups (Maryland and New Jersey, 2024–2026)

**Problem.** Maryland's first run published 82% bird quests, though birds are 42%
of its records. Two things add up:

* `p_find` is learned from what people already record. On Maryland's 2026 hold-out
  the top predictions over-promised: birds 19% predicted, 10% found; plants 33%
  predicted, 0.6% found. New Jersey's top predictions were close for both. So in
  Maryland the label mostly says "a birder logged it", not "a searcher can find it"
  (the same recording habit the detectability section corrects for).
* Only the top 3,000 of about 260,000 candidates are published, and at that
  extreme a small edge decides the mix. New Jersey's balance was luck of the cut:
  its top 3,000 were 76% plants, but its top 50,000 were 58% birds.

**Fix.** Each taxon group gets at most its share of the candidates (largest
remainder), at most 3 per cell as before, and within a group the order is still
by `info_gain`. Slots that quotas and the cell limit leave free go to the best
remaining candidates ([`quests.py`](../jobs/src/gapquest_jobs/quests.py),
`select_quests`).

**Effect on the published mix (2026).** Maryland: birds 82% → 52%, plants 4% →
36%, and 2,012 cells instead of 1,870. New Jersey: plants 76% → 43%, birds 23% →
41%. Mean expected gain per quest falls 3–6%.

**Effect on the offline test.** Realized bits per person's top 10 (compare-rankers,
VOI ranker), without → with the shares. Its labels lean to birds the same way, so
this is a strict test of the change:

| Region | 2024 | 2025 | 2026 |
|---|---|---|---|
| Maryland | 0.604 → 0.658 | 0.773 → 0.761 | 0.535 → 0.529 |
| New Jersey | 0.635 → 0.679 | 0.906 → 0.894 | 0.688 → 0.811 |

Three years up (7–18%), three slightly down (1–2%): a more even mix costs nothing
measurable. The weighted ranker barely moves. Full rows:
[results/quest-mix-us-md-us-nj-2024-2026.json](results/quest-mix-us-md-us-nj-2024-2026.json).
Earlier sections report mixes from before this change.

## Spatial block cross-validation (2024–2026)

Every test above trains on one year and tests on the next, **in the same places**.
Ecologists also ask: does the model work in places it has never seen? Nearby cells
are alike, so a model tested next to where it learned can look better than it is,
and intervals that treat 1 km cells as independent are too narrow.

**Method** ([`spatial_cv.py`](../jobs/src/gapquest_jobs/spatial_cv.py),
`gapquest-jobs spatial-cv`):

* The map is cut into square blocks of 5, 10 or 25 km, dealt at random into 5 folds.
  For each fold, the model is trained only on labels from the other folds' blocks and
  predicts this fold's blocks. 1 km blocks (single cells) give ordinary random
  cross-validation, the control for the smaller training set.
* Comparisons resample **whole blocks** (block bootstrap, 200 resamples), so the 95%
  intervals allow for neighbouring cells being alike.
* Three regions, hidden years 2024–2026. Results:
  [spatial-cv-us-ma-us-md-us-nj-2024-2026.json](results/spatial-cv-us-ma-us-md-us-nj-2024-2026.json).

**10 km blocks** (AUC on revisited cells; "blocked" = never trained on the block):

| Region, year | Learned (standard) | Learned (blocked) | Logistic (blocked) | Commonness | Gap model | Blocked − commonness, 95% interval over blocks |
| --- | --- | --- | --- | --- | --- | --- |
| New Jersey 2024 | 0.735 | 0.714 | 0.740 | 0.722 | 0.618 | −0.008 (−0.026 to +0.015) |
| New Jersey 2025 | 0.750 | 0.728 | 0.744 | 0.720 | 0.578 | +0.009 (−0.011 to +0.036) |
| New Jersey 2026 | 0.779 | 0.761 | 0.771 | 0.753 | 0.616 | +0.008 (−0.015 to +0.034) |
| Massachusetts 2024 | 0.748 | 0.739 | 0.745 | 0.714 | 0.604 | +0.025 (−0.002 to +0.052) |
| Massachusetts 2025 | 0.788 | 0.778 | 0.777 | 0.756 | 0.634 | **+0.022 (+0.003 to +0.043)** |
| Massachusetts 2026 | 0.771 | 0.770 | 0.743 | 0.729 | 0.598 | **+0.041 (+0.015 to +0.060)** |
| Maryland 2024 | 0.797 | 0.788 | 0.780 | 0.765 | 0.608 | **+0.022 (+0.008 to +0.033)** |
| Maryland 2025 | 0.820 | 0.815 | 0.803 | 0.787 | 0.618 | **+0.028 (+0.019 to +0.042)** |
| Maryland 2026 | 0.802 | 0.799 | 0.810 | 0.800 | 0.615 | −0.001 (−0.011 to +0.011) |

**What it shows**

* **The model carries over to unseen places.** Trained without a block's labels, it
  loses 0.00–0.02 AUC (largest in New Jersey, about 0.02). The model has no
  coordinates among its inputs, so it learns general patterns, not local ones.
* **It beats the hand-built gap model everywhere.** In all 9 region-years, at every
  block size, the 95% interval over blocks starts at +0.06 AUC or more. The promotion
  gate, which asks exactly this, stands.
* **Its edge over species commonness is small and not always real.** Treating nearby
  cells as dependent, the blocked model beats commonness in 4 of 9 region-years at
  10 km (none in New Jersey). With 1 km cells as the unit, the earlier tests reported
  New Jersey 2024–2026 as wins; those intervals were too narrow. The honest summary:
  the learned model is about as good as "most common species first", sometimes
  slightly better.
* **Logistic regression is as good as the boosted trees** under blocking (within
  0.03 either way), which supports serving the simpler model if it ever matters.

With all records instead of 10,000 a year, the edge over commonness becomes clear
in all 9 region-years ([More data](#more-data-the-uncapped-gbif-snapshot-20242026)).

**Why this matters.** A model that mostly learns "common species get recorded" is a
good recommender input but a weak scientific model of where species live. Its inputs
are all records, so it cannot know about habitat. The next section adds habitat.

## Habitat covariates (2024–2026)

**Inputs** ([`habitat.py`](../jobs/src/gapquest_jobs/habitat.py),
[data sources](data-sources.md#habitat-covariates)): for every 1 km cell, the share of
seven land cover groups (NLCD 2021), a habitat diversity index, and the mean and
spread of elevation (USGS 3DEP). Climate is not included yet.

**Two new models**, tested with the same 10 km blocks:

* **Habitat species model** ([`sdm.py`](../jobs/src/gapquest_jobs/sdm.py)). For each
  species with 20+ recorded cells, a regularised logistic regression separates its
  cells from all other surveyed cells, on the habitat inputs and their squares. This
  is the MaxEnt family (presence-background regression, Fithian & Hastie 2013), with
  surveyed cells as background to correct for where people look (Phillips et al.
  2009). It uses habitat only.
* **Learned model + habitat.** The learned model with the habitat inputs and the
  species model's score added.

**A second metric: AUC within species.** Pooled AUC rewards knowing *which* species
get recorded, which commonness does well. AUC within each species, averaged over
species with 3+ new records, asks only *where* a species will be found; commonness
scores exactly 0.5 on it. This is the question a species distribution model answers.

**10 km blocks** (blocked = never trained on the block; differences with 95%
intervals over blocks, or over species for "within species"):

| Region, year | Pooled AUC: learned / + habitat / commonness | + habitat − commonness | Within species: learned / + habitat / habitat model / neighbours | + habitat − learned, within species |
| --- | --- | --- | --- | --- |
| New Jersey 2024 | 0.714 / 0.726 / 0.722 | +0.005 (−0.017 to +0.039) | 0.550 / 0.585 / 0.613 / 0.587 | **+0.036 (+0.016 to +0.056)** |
| New Jersey 2025 | 0.729 / 0.754 / 0.720 | **+0.034 (+0.016 to +0.058)** | 0.545 / 0.614 / 0.604 / 0.590 | **+0.070 (+0.046 to +0.093)** |
| New Jersey 2026 | 0.771 / 0.781 / 0.753 | **+0.028 (+0.010 to +0.049)** | 0.564 / 0.607 / 0.604 / 0.606 | **+0.043 (+0.015 to +0.072)** |
| Massachusetts 2024 | 0.740 / 0.770 / 0.714 | **+0.056 (+0.034 to +0.076)** | 0.598 / 0.655 / 0.649 / 0.634 | **+0.057 (+0.034 to +0.082)** |
| Massachusetts 2025 | 0.785 / 0.801 / 0.756 | **+0.045 (+0.025 to +0.072)** | 0.594 / 0.625 / 0.661 / 0.583 | **+0.031 (+0.001 to +0.061)** |
| Massachusetts 2026 | 0.758 / 0.784 / 0.729 | **+0.055 (+0.031 to +0.081)** | 0.568 / 0.670 / 0.649 / 0.615 | **+0.102 (+0.072 to +0.129)** |
| Maryland 2024 | 0.786 / 0.803 / 0.765 | **+0.038 (+0.019 to +0.052)** | 0.550 / 0.615 / 0.626 / 0.607 | **+0.065 (+0.044 to +0.087)** |
| Maryland 2025 | 0.817 / 0.828 / 0.787 | **+0.040 (+0.029 to +0.057)** | 0.583 / 0.614 / 0.643 / 0.604 | **+0.031 (+0.007 to +0.055)** |
| Maryland 2026 | 0.802 / 0.814 / 0.800 | **+0.014 (+0.001 to +0.026)** | 0.534 / 0.600 / 0.629 / 0.600 | **+0.065 (+0.038 to +0.096)** |

Results: [habitat-us-ma-us-md-us-nj-2024-2026.json](results/habitat-us-ma-us-md-us-nj-2024-2026.json).
(The learned model's numbers differ slightly from the table above because blocks are
dealt among revisited cells only here; a different random deal moves AUC by about
0.01.)

**What it shows**

* **Habitat makes the learned model beat commonness.** With habitat, it beats species
  commonness in 8 of 9 region-years with intervals over blocks (without habitat: 4 of
  9). It beats the learned model without habitat in all 9 (significant in 7).
* **The learned model alone barely knows *where*.** Within species it scores 0.53–0.60:
  it had learned mostly *which* species get recorded. Habitat raises this in all 9
  region-years, by +0.03 to +0.10, every interval above zero.
* **The habitat-only species model is the best at *where* in most years.** It has the
  highest within-species AUC in 5 of 9 region-years and beats neighbouring records in
  all 9 (significant in 2). So habitat alone predicts where a species will turn up at
  least as well as nearby sightings do.
* **The numbers are modest.** Within-species AUC of 0.60–0.67 is typical for
  predicting new records from opportunistic data, where a species can live in a cell
  for years before anyone records it there. The test labels still come from where
  people chose to look.

**What is not done yet.** Climate (PRISM moved its download service) and finer habitat
classes. Serving habitat in the nightly `p_find` model is described in
[Habitat in the served `p_find` model](#habitat-in-the-served-p_find-model-20242026).

## More data: the uncapped GBIF snapshot (2024–2026)

All tests above used at most **10,000 records per year** per region, the most the
GBIF search API pages through. GBIF's monthly snapshot
([`gapquest-jobs snapshot`](data-sources.md#gbif-snapshot-duckdb)) has no such cap.
This section repeats the habitat test above on **all** records of the last 10 years
(2017–2026), to see which results were caused by the cap.

**Data.** GBIF snapshot of 1 December 2026, cited as GBIF.org (1 December 2026) GBIF
Occurrence Download https://doi.org/10.15468/dl.kbnnz3. Same filters as the API
download; records whose name has no GBIF Backbone species are dropped (0.1–0.2%).

| Region | Records, capped | Records, uncapped | Records in 2026, capped → uncapped |
| --- | --- | --- | --- |
| New Jersey | 99,974 | 854,672 | 10,069 → 120,948 |
| Massachusetts | 99,867 | 1,450,207 | 10,064 → 237,168 |
| Maryland | 100,388 | 1,146,250 | 10,082 → 189,620 |

**Method.** Exactly as in the habitat section: `gapquest-jobs spatial-cv` with blocks
of 1, 5, 10 and 25 km, 5 folds, habitat on, hidden years 2024–2026, block bootstrap
(200 resamples) for pooled AUC and species bootstrap (1000) for AUC within species.
The capped numbers below come from the habitat results file, which deals blocks the
same way. Results:
[spatial-cv-uncapped-us-ma-us-md-us-nj-2024-2026.json](results/spatial-cv-uncapped-us-ma-us-md-us-nj-2024-2026.json).

The test is much larger with all records. In a typical year it has 17,000–48,000 new
species-in-cell records instead of about 1,000, 230–340 blocks of 10 km instead of
about 100–130, and 1,100–1,800 species with 3+ new records instead of 80–150. The
test set changes too: it now holds many rare species the capped sample never saw, so
**AUC levels are not comparable** between capped and uncapped. The differences
between models on the same data are.

**Pooled AUC, 10 km blocks** (blocked models; differences with 95% intervals over
blocks; **bold** = interval excludes zero):

| Region, year | Learned − commonness, capped | Learned − commonness, uncapped | + habitat − commonness, capped | + habitat − commonness, uncapped | Uncapped AUC: learned / + habitat / commonness |
| --- | --- | --- | --- | --- | --- |
| New Jersey 2024 | −0.007 (−0.028 to +0.022) | **+0.048 (+0.035 to +0.058)** | +0.005 (−0.017 to +0.039) | **+0.058 (+0.045 to +0.073)** | 0.747 / 0.758 / 0.700 |
| New Jersey 2025 | +0.010 (−0.013 to +0.038) | **+0.042 (+0.032 to +0.049)** | **+0.034 (+0.016 to +0.058)** | **+0.059 (+0.049 to +0.068)** | 0.758 / 0.775 / 0.716 |
| New Jersey 2026 | **+0.018 (+0.001 to +0.042)** | **+0.038 (+0.030 to +0.045)** | **+0.028 (+0.010 to +0.049)** | **+0.056 (+0.046 to +0.065)** | 0.758 / 0.776 / 0.720 |
| Massachusetts 2024 | **+0.026 (+0.001 to +0.047)** | **+0.046 (+0.037 to +0.055)** | **+0.056 (+0.034 to +0.076)** | **+0.068 (+0.059 to +0.080)** | 0.765 / 0.787 / 0.719 |
| Massachusetts 2025 | **+0.029 (+0.013 to +0.048)** | **+0.049 (+0.042 to +0.057)** | **+0.045 (+0.025 to +0.072)** | **+0.070 (+0.063 to +0.079)** | 0.774 / 0.794 / 0.725 |
| Massachusetts 2026 | **+0.029 (+0.005 to +0.052)** | **+0.042 (+0.037 to +0.047)** | **+0.055 (+0.031 to +0.081)** | **+0.064 (+0.058 to +0.070)** | 0.782 / 0.805 / 0.741 |
| Maryland 2024 | **+0.021 (+0.008 to +0.031)** | **+0.051 (+0.042 to +0.060)** | **+0.038 (+0.019 to +0.052)** | **+0.068 (+0.061 to +0.077)** | 0.759 / 0.776 / 0.707 |
| Maryland 2025 | **+0.029 (+0.020 to +0.043)** | **+0.045 (+0.038 to +0.052)** | **+0.040 (+0.029 to +0.057)** | **+0.060 (+0.053 to +0.067)** | 0.770 / 0.785 / 0.725 |
| Maryland 2026 | +0.002 (−0.010 to +0.012) | **+0.043 (+0.038 to +0.048)** | **+0.014 (+0.001 to +0.026)** | **+0.058 (+0.052 to +0.064)** | 0.778 / 0.793 / 0.735 |

**Within species, 10 km blocks** (mean AUC over species with 3+ new records, capped →
uncapped; difference with 95% interval over species):

| Region, year | Species | Learned | + habitat | Habitat model | Neighbours | + habitat − learned, capped | + habitat − learned, uncapped |
| --- | --- | --- | --- | --- | --- | --- | --- |
| New Jersey 2024 | 152 → 1,103 | 0.550 → 0.649 | 0.585 → 0.677 | 0.613 → 0.605 | 0.587 → 0.624 | **+0.036 (+0.016 to +0.056)** | **+0.028 (+0.023 to +0.033)** |
| New Jersey 2025 | 137 → 1,211 | 0.545 → 0.654 | 0.614 → 0.690 | 0.604 → 0.622 | 0.590 → 0.626 | **+0.070 (+0.046 to +0.093)** | **+0.036 (+0.032 to +0.041)** |
| New Jersey 2026 | 127 → 1,234 | 0.564 → 0.643 | 0.607 → 0.684 | 0.604 → 0.619 | 0.606 → 0.619 | **+0.043 (+0.015 to +0.072)** | **+0.041 (+0.037 to +0.046)** |
| Massachusetts 2024 | 137 → 1,661 | 0.598 → 0.681 | 0.655 → 0.729 | 0.649 → 0.643 | 0.634 → 0.639 | **+0.057 (+0.034 to +0.082)** | **+0.048 (+0.045 to +0.052)** |
| Massachusetts 2025 | 82 → 1,781 | 0.594 → 0.683 | 0.625 → 0.726 | 0.661 → 0.637 | 0.583 → 0.633 | **+0.031 (+0.001 to +0.061)** | **+0.042 (+0.039 to +0.045)** |
| Massachusetts 2026 | 91 → 1,770 | 0.568 → 0.683 | 0.670 → 0.728 | 0.649 → 0.644 | 0.615 → 0.641 | **+0.102 (+0.072 to +0.129)** | **+0.045 (+0.042 to +0.048)** |
| Maryland 2024 | 136 → 1,488 | 0.550 → 0.674 | 0.615 → 0.706 | 0.626 → 0.600 | 0.607 → 0.621 | **+0.065 (+0.044 to +0.087)** | **+0.032 (+0.028 to +0.035)** |
| Maryland 2025 | 104 → 1,562 | 0.583 → 0.679 | 0.614 → 0.710 | 0.643 → 0.613 | 0.604 → 0.626 | **+0.031 (+0.007 to +0.055)** | **+0.031 (+0.028 to +0.035)** |
| Maryland 2026 | 101 → 1,562 | 0.534 → 0.676 | 0.600 → 0.711 | 0.629 → 0.618 | 0.600 → 0.628 | **+0.065 (+0.038 to +0.096)** | **+0.035 (+0.032 to +0.038)** |

**What changed**

* **The learned model beats commonness without habitat, everywhere.** With all
  records it beats species commonness in all 9 region-years, by +0.04 to +0.05 AUC at
  10 km, and at every other block size (1, 5 and 25 km: +0.03 to +0.05), with every
  interval over blocks above zero. On the capped
  sample it did so in only 4 of 9 region-years in the first spatial test and 6 of 9
  in the habitat run's deal of blocks. New Jersey's capped result never beat
  commonness without habitat in the first test, and only just in 2026 in the second
  (lower end +0.001). The weak edge over commonness was mostly a result of too little
  data, not of a model that only learns commonness.
* **The model now knows much more about *where*.** Without habitat, its AUC within
  species rises from 0.53–0.60 to 0.64–0.68 in every region-year. With habitat it
  reaches 0.68–0.73, and it beats neighbouring records within species in all 9
  region-years (capped: 2 of 9).
* **Holding out whole blocks costs almost nothing.** The model trained without a
  block's labels loses 0.001–0.006 AUC at 10 km and at most 0.009 at 25 km (capped:
  up to 0.02). More training places make it carry over better to unseen ones.
* **The gap between the learned and the hand-built gap model grows**, from +0.10 to
  +0.20 AUC to +0.19 to +0.23. The gap model gains little from more records.

**What did not change**

* **Habitat still helps**, by about the same amount: +0.011 to +0.023 pooled AUC on
  top of the learned model (capped: +0.010 to +0.030, significant in 7 of 9), and
  +0.03 to +0.05 within species, in all 9 region-years with intervals above zero. The capped within-species gains were larger in some years
  (up to +0.10) but very uncertain; the uncapped ones are smaller and much more
  certain.
* **The order of models** is the same: learned + habitat first, then learned, then
  commonness, then the gap model, in all 9 uncapped region-years (capped: 8 of 9;
  in New Jersey 2024 commonness was ahead of the learned model).

**What got worse**

* **The habitat-only species model no longer beats neighbouring records.** Capped, it
  had the best within-species AUC in 5 of 9 region-years. Uncapped, it is never the
  best: it ties with neighbours in 5 region-years and is worse in 4 (New Jersey 2024
  and all three Maryland years, by 0.010–0.020). With more records, nearby sightings
  carry more information, and the uncapped test includes many rare species whose
  habitat model rests on few cells. Habitat helps as an input to the learned model,
  not on its own.

**Limits**

* Intervals within species are over species, which are not independent of place;
  with 1,100–1,800 species they are narrow and likely too narrow.
* The test labels still come from where people chose to look, and 2025 and 2026 will
  keep growing as late records reach GBIF.
* Cost: the full grid took 28 minutes and 4.5 GB of memory for New Jersey, 65 minutes
  and 6.5 GB for Massachusetts, and 47 minutes and 5.0 GB for Maryland, on a laptop.
* These runs were not logged in MLflow; no served model changes here. Habitat in
  nightly training, behind the promotion gate, is described in the next section.

## Habitat in the served `p_find` model (2024–2026)

**Question.** The tests above show that habitat helps the learned model. Should the
nightly `p_find` model use it, and is the habitat species model's score
([`sdm.py`](../jobs/src/gapquest_jobs/sdm.py)) worth adding as an input, now that it no
longer beats neighbouring records on its own?

**Method.** The nightly promotion test itself (`gapquest-jobs evaluate --habitat-sdm`):
train on year Y−1, test on new records in year Y, cells revisited with 5+ records,
all GBIF records 2017–2026 (snapshot of 1 December 2026,
https://doi.org/10.15468/dl.kbnnz3). Three versions of the learned model, trained and
tested on exactly the same pairs:

* **learned**: the model served until now (no habitat);
* **+ habitat**: plus the 10 habitat covariates of the cell (land cover shares,
  habitat diversity, elevation mean and spread);
* **+ habitat + species model**: plus each species' habitat model score in the cell,
  fitted only on records before the label year, like every other input.

Intervals are 95% over 200 resamples of cells (pooled) or 1,000 of species (within
species). Results:
[habitat-p-find-uncapped-us-ma-us-md-us-nj-2024-2026.json](results/habitat-p-find-uncapped-us-ma-us-md-us-nj-2024-2026.json).

| Region, year | Pooled AUC: learned / + habitat / + species model | + habitat − learned | + species model − + habitat | + species model − learned (gate) | Within species: learned / + habitat / + species model | + species model − + habitat, within species |
| --- | --- | --- | --- | --- | --- | --- |
| New Jersey 2024 | 0.751 / 0.764 / 0.770 | **+0.013 (+0.011 to +0.016)** | **+0.006 (+0.003 to +0.008)** | **+0.019 (+0.016 to +0.022)** | 0.652 / 0.676 / 0.694 | **+0.018 (+0.014 to +0.021)** |
| New Jersey 2025 | 0.762 / 0.775 / 0.788 | **+0.013 (+0.010 to +0.016)** | **+0.013 (+0.011 to +0.015)** | **+0.026 (+0.023 to +0.029)** | 0.660 / 0.683 / 0.713 | **+0.030 (+0.027 to +0.034)** |
| New Jersey 2026 | 0.764 / 0.784 / 0.793 | **+0.020 (+0.014 to +0.027)** | **+0.009 (+0.007 to +0.011)** | **+0.029 (+0.023 to +0.036)** | 0.658 / 0.691 / 0.717 | **+0.025 (+0.022 to +0.029)** |
| Massachusetts 2024 | 0.768 / 0.784 / 0.793 | **+0.015 (+0.012 to +0.019)** | **+0.009 (+0.007 to +0.011)** | **+0.024 (+0.021 to +0.028)** | 0.687 / 0.713 / 0.740 | **+0.027 (+0.025 to +0.030)** |
| Massachusetts 2025 | 0.776 / 0.787 / 0.800 | **+0.011 (+0.009 to +0.013)** | **+0.013 (+0.011 to +0.014)** | **+0.024 (+0.022 to +0.026)** | 0.687 / 0.708 / 0.735 | **+0.026 (+0.024 to +0.029)** |
| Massachusetts 2026 | 0.785 / 0.798 / 0.812 | **+0.013 (+0.011 to +0.014)** | **+0.015 (+0.013 to +0.016)** | **+0.027 (+0.025 to +0.029)** | 0.688 / 0.713 / 0.741 | **+0.028 (+0.026 to +0.031)** |
| Maryland 2024 | 0.761 / 0.772 / 0.782 | **+0.011 (+0.009 to +0.013)** | **+0.010 (+0.009 to +0.012)** | **+0.022 (+0.020 to +0.024)** | 0.678 / 0.697 / 0.718 | **+0.021 (+0.018 to +0.023)** |
| Maryland 2025 | 0.772 / 0.782 / 0.791 | **+0.010 (+0.008 to +0.011)** | **+0.009 (+0.007 to +0.010)** | **+0.019 (+0.017 to +0.021)** | 0.684 / 0.703 / 0.722 | **+0.020 (+0.017 to +0.022)** |
| Maryland 2026 | 0.779 / 0.790 / 0.800 | **+0.011 (+0.009 to +0.013)** | **+0.010 (+0.009 to +0.011)** | **+0.021 (+0.019 to +0.023)** | 0.678 / 0.700 / 0.723 | **+0.023 (+0.021 to +0.026)** |

**What it shows**

* **Habitat helps in every region-year**, by +0.010 to +0.020 pooled AUC and +0.019
  to +0.033 within species, every interval above zero. This repeats the spatial test
  above on the nightly job's own test.
* **The species model's score is worth keeping as an input.** On top of the habitat
  covariates it adds +0.006 to +0.015 pooled AUC and +0.018 to +0.030 within species,
  every interval above zero. Together, habitat adds +0.019 to +0.029 pooled AUC over
  the model served until now (the habitat gate's test), with every interval above
  zero, so the habitat version passes its gate in all 9 region-years. On its own the species model is still weak: within
  species it scores 0.60–0.64, a little above neighbouring records in Massachusetts
  and below them in Maryland and New Jersey 2024 and 2025. But the learned model
  can combine it with the neighbour, effort and commonness signals, which a single
  covariate table cannot express per species.
* **The habitat version beats the hand-built gap model** by +0.21 to +0.25 AUC.

**What it costs.** Fitting the species models took 20–48 seconds per test year in
these runs (three ran at once on a 15-core laptop). A full nightly `refresh` on New
Jersey with all records (854,672, without common names or the learned ranker, alone
on the same laptop) took 107 seconds and 4.8 GB of peak memory without habitat, and
251 seconds and 7.1 GB with it: the habitat gate trains two more models, the
served model is trained again with habitat, and every current gap gets a species
model score. Massachusetts, the largest region, was not measured with habitat; it
already needed 8.3 GB without it ([mlops.md](mlops.md)), so the nightly job on
GitHub's 16 GB runners should be watched for memory. Training has since moved to a weekly
job and the nightly job only scores: Massachusetts with habitat now needs 4.8 GB at
night and 7.8 GB in the weekly job
([mlops.md](mlops.md#weekly-training-nightly-scoring)).

**In production** ([`cli.py`](../jobs/src/gapquest_jobs/cli.py) `_gate_p_find`,
[`promotion.py`](../jobs/src/gapquest_jobs/promotion.py)). When
`data/habitat/<region>.parquet` exists, the nightly promotion test trains all three
versions. The habitat version (with the species model score) is served only if its
AUC beats both the gap model (the fallback) and the model without habitat (the
current production recipe), each with the lower end of the 95% interval above zero.
If it fails, the model without habitat is served if it passed its own gate; if that
fails too, quests use the gap score. A region without a habitat file gets the model
without habitat, as before. Both gates, the pooled and within-species comparisons,
and which model was served (tag `p_find`: `habitat`, `learned` or `none`) are logged
in MLflow.

**Habitat reason on the quest.** When the served model uses habitat, a quest can carry
a short `habitat_note`, for example "Good habitat: mostly forest, like most places it
has been recorded". It is set only when all three are true: one land group covers at
least half of the quest's cell; at least half of the species' recorded cells (it
needs 20 or more) are mostly that same group; and that share is at least 1.25 times
the share among all recorded cells, so the note is about this species, not about
where people record anything. Built-up land never gets a note: in a first New Jersey
run, 625 of 786 notes said "mostly built-up land", which mostly shows that people
record near where they live. Otherwise the note is null. It describes the evidence;
it does not claim the species is there.

**Limits**

* Intervals resample cells, not 10 km blocks, so they are narrower than the spatial
  test's; the spatial test above found the habitat gain holds on unseen blocks too.
* The labels still come from where people chose to look.
* The learned ranker (`ranker.py`) and the calibration and backtest reports still use
  the model without habitat.
* Climate is not included yet.

## Sampling the training pairs (2024–2026)

**Question.** With all GBIF records, the `p_find` model trains on 0.9 to 2.9 million
(species, cell) pairs, and only about 1.5% of them are new records. Can it train on
every new record and only a share of the "not found" pairs, without losing ranking
quality or calibration? This makes training cheaper, which matters on GitHub's
4-core, 16 GB runners ([mlops.md](mlops.md#weekly-training-nightly-scoring)).

**Method** (`gapquest-jobs negative-sampling`,
[`negative_sampling.py`](../jobs/src/gapquest_jobs/negative_sampling.py)). Keep every
positive pair and a share *r* of the negatives, chosen by a hash of (species, cell);
give each kept negative the weight 1/*r* (inverse-probability weights), so the
weighted data has the same share of positives as all pairs. Train the served recipe
(learned model with habitat covariates and the species habitat model score) on year
Y−1, once on all pairs and once for each *r*, and score the same unsampled hold-out
pairs of year Y (cells revisited with 5+ records). Compare AUC (ranking) and Brier
score (calibration) with the unsampled model; 95% intervals from 200 resamples of
cells. Scores are the trees' own probabilities, before the Platt map, so this tests
the weighting itself. All records 2017–2026 (GBIF snapshot of 1 December 2026,
https://doi.org/10.15468/dl.kbnnz3). Results:
[negative-sampling-us-ma-us-md-us-nj-2024-2026.json](results/negative-sampling-us-ma-us-md-us-nj-2024-2026.json).

**AUC difference from training on all pairs** (**bold** = interval excludes zero):

| Region, year | Training pairs, all | AUC, all | *r* = 0.5 | *r* = 0.25 | *r* = 0.1 | *r* = 0.05 |
| --- | --- | --- | --- | --- | --- | --- |
| New Jersey 2024 | 883,537 | 0.770 | −0.0008 (−0.0022 to +0.0006) | **−0.0028 (−0.0043 to −0.0012)** | **−0.0037 (−0.0056 to −0.0021)** | **−0.0068 (−0.0090 to −0.0048)** |
| New Jersey 2025 | 997,014 | 0.788 | **−0.0015 (−0.0029 to −0.0002)** | **−0.0025 (−0.0039 to −0.0012)** | **−0.0046 (−0.0068 to −0.0026)** | **−0.0038 (−0.0052 to −0.0024)** |
| New Jersey 2026 | 1,257,610 | 0.793 | −0.0007 (−0.0017 to +0.0002) | −0.0001 (−0.0019 to +0.0016) | **−0.0041 (−0.0054 to −0.0028)** | **−0.0030 (−0.0044 to −0.0013)** |
| Massachusetts 2024 | 1,901,314 | 0.793 | +0.0001 (−0.0007 to +0.0006) | −0.0003 (−0.0011 to +0.0004) | **−0.0010 (−0.0018 to −0.0002)** | **−0.0035 (−0.0044 to −0.0025)** |
| Massachusetts 2025 | 2,335,067 | 0.800 | **+0.0007 (+0.0002 to +0.0012)** | −0.0000 (−0.0007 to +0.0006) | −0.0005 (−0.0012 to +0.0002) | **−0.0022 (−0.0030 to −0.0015)** |
| Massachusetts 2026 | 2,859,367 | 0.812 | **−0.0010 (−0.0016 to −0.0004)** | −0.0002 (−0.0008 to +0.0004) | −0.0006 (−0.0012 to +0.0001) | **−0.0015 (−0.0022 to −0.0007)** |
| Maryland 2024 | 1,440,006 | 0.782 | +0.0002 (−0.0006 to +0.0009) | **+0.0009 (+0.0000 to +0.0018)** | **−0.0016 (−0.0026 to −0.0007)** | **−0.0027 (−0.0037 to −0.0017)** |
| Maryland 2025 | 1,750,423 | 0.791 | +0.0006 (−0.0002 to +0.0014) | +0.0000 (−0.0007 to +0.0008) | **−0.0012 (−0.0021 to −0.0003)** | **−0.0013 (−0.0022 to −0.0004)** |
| Maryland 2026 | 2,132,395 | 0.800 | +0.0007 (−0.0001 to +0.0015) | **+0.0016 (+0.0006 to +0.0024)** | −0.0003 (−0.0013 to +0.0008) | −0.0004 (−0.0015 to +0.0006) |

**Brier score change, relative to training on all pairs** (lower Brier is better,
so a positive change is worse), with the mean predicted probability against the
share found:

| Region, year | Brier, all | Mean predicted / found, all | *r* = 0.5 | *r* = 0.25 | *r* = 0.1 | *r* = 0.05 | Mean predicted, *r* = 0.25 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| New Jersey 2024 | 0.01702 | 0.0213 / 0.0176 | +0.1% (−0.0% to +0.3%) | **+0.4% (+0.3% to +0.6%)** | **+2.1% (+1.6% to +2.7%)** | **+2.5% (+2.2% to +3.0%)** | 0.0221 |
| New Jersey 2025 | 0.01613 | 0.0183 / 0.0168 | **+0.1% (+0.0% to +0.2%)** | **+0.2% (+0.1% to +0.4%)** | **+1.5% (+1.2% to +1.9%)** | **+1.7% (+1.3% to +2.2%)** | 0.0189 |
| New Jersey 2026 | 0.01472 | 0.0184 / 0.0153 | +0.1% (−0.0% to +0.1%) | **+0.3% (+0.2% to +0.4%)** | **+1.5% (+1.2% to +2.0%)** | **+2.3% (+1.6% to +3.3%)** | 0.0189 |
| Massachusetts 2024 | 0.01583 | 0.0217 / 0.0164 | **+0.2% (+0.1% to +0.3%)** | **+0.4% (+0.3% to +0.5%)** | **+1.1% (+0.9% to +1.3%)** | **+2.7% (+2.3% to +3.1%)** | 0.0221 |
| Massachusetts 2025 | 0.01440 | 0.0184 / 0.0149 | −0.0% (−0.1% to +0.1%) | +0.1% (−0.0% to +0.2%) | **+0.7% (+0.5% to +0.9%)** | **+2.0% (+1.7% to +2.4%)** | 0.0186 |
| Massachusetts 2026 | 0.01339 | 0.0165 / 0.0139 | **+0.1% (+0.0% to +0.2%)** | **+0.1% (+0.1% to +0.2%)** | **+0.5% (+0.4% to +0.5%)** | **+1.8% (+1.6% to +2.0%)** | 0.0166 |
| Maryland 2024 | 0.01621 | 0.0223 / 0.0168 | **+0.2% (+0.1% to +0.3%)** | **+0.2% (+0.1% to +0.3%)** | **+1.3% (+1.1% to +1.6%)** | **+2.1% (+1.8% to +2.4%)** | 0.0227 |
| Maryland 2025 | 0.01564 | 0.0185 / 0.0163 | **−0.1% (−0.2% to −0.0%)** | +0.1% (−0.0% to +0.2%) | **+0.6% (+0.5% to +0.7%)** | **+1.3% (+1.1% to +1.6%)** | 0.0187 |
| Maryland 2026 | 0.01430 | 0.0183 / 0.0149 | **+0.1% (+0.0% to +0.2%)** | +0.1% (−0.0% to +0.2%) | **+0.7% (+0.5% to +0.8%)** | **+2.9% (+2.6% to +3.2%)** | 0.0186 |

**What it shows**

* **The weights keep the probabilities in place.** Without weights, a model trained
  on a share of the negatives predicts far too many finds (the unit test
  `test_weights_keep_probabilities_calibrated` shows it). With them, the mean
  predicted probability moves by less than 0.001 at *r* = 0.25.
* **Down to a quarter of the negatives, almost nothing changes.** At *r* = 0.25 the
  AUC changes by −0.0028 to +0.0016 and the Brier score by +0.1% to +0.4%. The
  losses are real in New Jersey (2024 and 2025: about −0.003 AUC, intervals below
  zero), and there are small gains in Maryland. For scale, habitat inputs add
  +0.019 to +0.029 AUC.
* **Below that, calibration suffers first.** At *r* = 0.1 the Brier score is 0.5% to
  2.1% worse in every region-year, and the model predicts more finds than happen
  (the unsampled model already predicts too many: the Platt map corrects this in
  production). At *r* = 0.05, AUC drops in eight of nine region-years.
* **The time saved in fitting is small.** Fitting the trees on all pairs took 6 to
  19 seconds; most of the cost of training is building the pairs and their
  features, not the fit.

**Chosen rate: 1.0, sampling off** (`learned.NEGATIVE_RATE`). A share of 0.25 was
the smallest that kept the AUC loss under 0.005 and the Brier rise under 1% in all
nine region-years, but the loss in New Jersey 2024 and 2025 is real, the saving
below is small, and more than half of New Jersey's quests change. Moving training to
a weekly job already makes both jobs fit, so production trains on all pairs. The
sampling code and this test stay, for a region whose weekly job no longer fits; any
lower rate must pass the same test first. The promotion gate trains its models the
same way as production, so every served model has passed the gate as it was
trained.

**What it saves.** On the weekly training job with all records and habitat (4 threads, see
[mlops.md](mlops.md#weekly-training-nightly-scoring)): New Jersey 377 s and 4.24 GB
peak memory footprint instead of 413 s and 4.98 GB on all pairs; Massachusetts 847 s
and 7.79 GB instead of 998 s and 8.10 GB. That is 9–15% less time and 4–15% less
memory: useful headroom, but not what makes the nightly job fit (moving training to
a weekly job does that). The cost is small, as above, but the served quests do
change: in New Jersey, 1,320 of the 3,000 quests are the same as with the model
trained on all pairs (a model trained on all pairs with the new code gives the same
3,000 as before), and their mean `p_find` is 0.162 instead of 0.147. Quests near the
cut-off have almost the same value, so a small change in `p_find` reorders them; a
weekly retrain on new records does the same.

**Limits.** One seed and one way of choosing the sample; three regions; the test
scores raw tree probabilities, and production applies the Platt map on top.

## Further evaluation

1. **Field impact.** Count new species-by-cell records and their GBIF downloads and
   citations attributable to GapQuest users, compared with matched regions.
2. **Learned ranking on app events.** The learned ranker above, trained on what
   people did with their quests (opens, starts, finds, misses) instead of past
   GBIF records, and passed through the same gate.
