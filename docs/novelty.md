# GapQuest: what is new in its recommendation engine

*As of 17 December 2026, after a prior-art search.* See also [system-design.md](system-design.md) and [gap-scoring.md](gap-scoring.md).

## Summary

GapQuest is an open source app (iOS, Android, web) with a new kind of recommendation engine: it recommends to each person the nature observation that would add the most new scientific knowledge, instead of what they are most likely to click.

Most recommenders optimise engagement. GapQuest optimises **expected information gain about where species live**, adjusted for each person's chance of going and of spotting the species. It also counts a search that finds nothing as useful data, and it spreads people across different gaps instead of sending everyone to the same place.

The method combines ideas from two fields that have not been joined in a consumer product: **occupancy modelling** from ecology (how likely a species is present, given imperfect detection) and **personalised ranking** from recommender systems. The core scoring is implemented and tested in [`ml/src/gapquest_ml/voi.py`](../ml/src/gapquest_ml/voi.py).

## The problem: biodiversity data is lopsided

Citizen scientists now produce most new records of where species live, but they record what is easy, not what is needed. Records cluster near cities, popular trails and roads, and on birds and showy plants. Insects, fungi, rural land and poorer areas stay nearly blank.

This bias matters because the same data drives real decisions:

- **Endangered species listings** depend on where a species is still found.
- **Climate research** compares where species occur over decades.
- **Invasive species response** depends on early sightings in new areas.
- **Land-use planning** checks records before roads and housing are approved.

A thousandth photo of a common bird in a city park adds almost nothing. One careful search in an unrecorded area can change a species map. No mainstream tool tells a volunteer where their next observation would add the most value.

## What existed before

Every part of GapQuest has close earlier work. What we did not find, in a search of
about 80 queries across recommender systems, crowdsourcing and ecology, is all the
parts together. "Not found" means not found in that search, not proof that nothing
exists.

**Steering volunteers to useful places.** Avicaching (Cornell) gave eBird birders
points for visiting under-sampled locations; in its New York pilot, 19% of
observations moved to the target locations ([Xue et al., AAMAS 2016](https://www.cs.cornell.edu/gomes/pdf/2016_xue_aamas_avicaching.pdf)).
The UK's DECIDE tool (UKCEH) suggests places to record butterflies and moths where
species models are most uncertain, and a simulation found this improves the models
even when only 1% of recorders follow it ([Mondain-Monval et al. 2024](https://besjournals.onlinelibrary.wiley.com/doi/full/10.1111/2041-210X.14355)).
In FrogID (Australia), priority maps and a leaderboard moved recordings into
high-priority cells ([Callaghan et al. 2023](https://academic.oup.com/bioscience/article/73/4/302/7084951)).

**Valuing one observation.** Callaghan et al. gave each eBird checklist a "marginal
value" for species trend models and mapped where future value lies
([Proc R Soc B 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6790778)). Isaac and
Pocock described the varying information content of biological records
([2015](https://nora.nerc.ac.uk/id/eprint/511158/)). Lange et al. used active
learning to pick locations that most reduce uncertainty about a species' range,
assuming a perfect observer ([NeurIPS 2023](https://arxiv.org/abs/2311.02061)).

**Routing tasks by information gain.** In crowdsourcing, Bragg et al. send tasks to
workers of different skill by expected entropy reduction, name citizen science as a
use, and prove the objective is submodular with a greedy guarantee
([HCOMP 2014](https://www.jonathanbragg.com/files/bragg-hcomp14.pdf)), building on
[Krause & Guestrin 2005](https://arxiv.org/abs/1207.1394).

**Observer skill and absences.** Observer expertise improves species models when used
as a detection covariate ([Kelling et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4599805);
[Johnston et al. 2018](https://research-portal.st-andrews.ac.uk/en/publications/estimates-of-observer-expertise-improve-species-distributions-fro/)),
but only in analysis, after the data are collected. Volunteer absences come mainly
from complete checklists, where every species not reported is inferred absent
([Kelling et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6422830)).

**Tracking use of the data.** GBIF links papers to download DOIs, so use is tracked
per dataset, not per record, and tracking misses most uses of iNaturalist data
([Mason et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12650526)).

| Prior work | What it does | What it does not do |
| --- | --- | --- |
| Avicaching (AAMAS 2016) | Points for low-effort locations, the same for everyone | Scores places, not species; models preference, not skill; no absence records |
| DECIDE and Mondain-Monval et al. 2024 | Suggests places to record from model uncertainty | Not per person; detection not part of the ranking |
| Callaghan et al. 2019, 2023 | Values checklists; priority maps by cell | Same map for everyone; no personal detection |
| Lange et al. 2023 | Active learning of species ranges | Assumes a perfect observer who always goes |
| Bragg et al. 2014 | Routes tasks by information gain and worker skill | Assigned tasks that workers always do; labels, not field visits |
| eBird Targets, Map of Life | Species the person has not yet seen | Serves the person's own list, not science's gaps |
| SciStarter recommender (AAAI 2021) | Projects matched to interests | Optimises engagement, not data value |
| GBIF literature tracking | Papers citing download DOIs | Not per record, not shown to volunteers |

The gap: no tool we found ranks **species-level targets for each person** by
expected information gain about occupancy, using **that person's own chance of going
and of detecting the species**, asks for targeted "searched, not found" records, and
shows volunteers where their records were used.

## How the recommendation engine works

Every quest is "find species S in map square C", and the engine scores it by how much new knowledge it would produce if recommended to this specific person.

![How a recommendation is made](diagrams/recommendation-flow.png)

### Three models feed one score

1. **Gap model (runs nightly).** For every species and every 1 km square, it estimates the probability that the species lives there but has never been recorded. It uses records from neighbouring squares and how much survey effort the square has had. Public data comes from GBIF, which includes iNaturalist and eBird.
2. **Detectability model (per person).** If the species is there, how likely is *this person* to find and photograph it? A beetle expert scores high on beetles; a beginner scores low. It learns from each person's past finds.
3. **Completion model (per person).** How likely is this person to actually go? It uses distance, season, time of day and past behaviour.

### The scoring formula

```math
\text{value}(u, q) = P(\text{complete} \mid u, q) \times \text{InfoGain}\big(\text{gap}(q),\, P(\text{detect} \mid u, q)\big) \times \text{coordination}(q)
```

Information gain is the expected drop in uncertainty, in bits, about "is species S in square C?". Both outcomes of a visit count:

- **Found it:** the gap is confirmed. A new record.
- **Searched and did not find it:** the probability drops. For example, a 50% gap visited by someone with a 70% chance of spotting the species falls to 23%. That is an absence record, which ecologists need and volunteer data almost never has.

With gap probability π and detection probability p, a miss leaves π(1 − p) / (1 − πp), and

```math
\text{InfoGain}(\pi, p) = H(\pi) - (1 - \pi p)\, H\!\left(\frac{\pi(1-p)}{1-\pi p}\right), \qquad H(x) = -x\log_2 x - (1-x)\log_2(1-x)
```

The coordination term lowers a quest's value when other people already hold it, because their likely visits answer part of the question first.

### Worked example

Five quests scored by the implemented code ([`voi.py`](../ml/src/gapquest_ml/voi.py)). Others holding the quest are each assumed to have a 50% chance of going and a 70% chance of spotting the species.

| Quest | Gap probability | P(detect) | P(complete) | Others holding it | Information gain (bits) | Value |
| --- | --- | --- | --- | --- | --- | --- |
| 1. Uncertain gap, skilled person | 0.50 | 0.70 | 0.40 | 0 | 0.49 | **0.197** |
| 5. Small gap next door | 0.05 | 0.70 | 0.90 | 0 | 0.17 | 0.157 |
| 3. Same as 1, three others hold it | 0.50 | 0.70 | 0.40 | 3 | 0.27 | 0.108 |
| 4. Species almost certainly absent | 0.02 | 0.70 | 0.40 | 0 | 0.09 | 0.035 |
| 2. Same gap, beginner | 0.50 | 0.10 | 0.40 | 0 | 0.05 | 0.021 |

The same gap is worth about ten times more to a skilled person than to a beginner (0.197 vs 0.021). Three other people holding it cut its value roughly in half. An easy nearby quest can still rank high because the person is likely to go.

### Serving a request

When a person opens the app, the engine takes the quests within their radius, predicts the two probabilities, computes the value above, discounts shared quests, mixes in variety (different squares and species groups, plus one exploratory pick to learn new interests), and shows each quest with a one-word reason: value, near, taste or rare. Every outcome (opened, found, not found, skipped) is logged. Finds and non-finds update the gap model overnight, and the personal models retrain weekly.

## What is new

Six contributions. Each is worded against the earlier work above; the narrow wording
is deliberate, because the broad versions are not new.

| # | Contribution | What is new | Why it matters |
| --- | --- | --- | --- |
| N1 | **Value-of-information recommender** | Ranks species-in-a-square targets by expected information gain about occupancy under imperfect detection. This extends place-level adaptive sampling (DECIDE) and information-gain task routing (Bragg et al.) to personal, species-level field quests; ranking by information gain is not new on its own | Turns a recommender's objective into a scientific one; every recommendation has a measurable knowledge value in bits |
| N2 | **Personal detectability in the ranking** | Uses the person's own detection and completion probabilities *inside the ranking*, so a skilled person's likely miss counts as stronger evidence of absence. Earlier ecology work used observer skill only in analysis; crowdsourcing work assumes assigned tasks always get done | Sends each person the gaps they can actually resolve; a beginner and an expert get different quests |
| N3 | **Targeted absence records** | Each quest asks for a result either way, so a miss becomes an effort-logged, single-species non-detection that updates the gap model. Unlike complete checklists, which infer absence for every species not reported | Volunteer data rarely records absences; occupancy models need them to separate "not there" from "not looked" |
| N4 | **Multi-person coordination** | A quest's value is the exact extra information it adds after the likely visits of others who hold it. That this objective has diminishing returns (it is submodular) follows from Krause & Guestrin and Bragg et al.; it is not a new result | Spreads volunteers over more gaps instead of herding them to one hotspot |
| N5 | **Closed impact loop** | Shows each volunteer which GBIF downloads included their records and which papers cited those downloads. GBIF tracks use only per dataset. Two limits are stated: tracking misses many papers, and being in a download does not prove a record was used | Shows volunteers and funders the real scientific use of each contribution |
| N6 | **All species groups, any region, open source** | Species-level quests for plants, insects, fungi and birds anywhere GBIF has data; Apache-2.0 licence | Others can reuse, check and extend the method |

In one line: earlier work asked *"where has nobody looked?"* GapQuest asks *"which observation, by this person, would teach science the most?"*

The core idea that is not in earlier work: **the value of a quest depends on who does
it.** A skilled observer's miss is worth more bits, and a person unlikely to go is
worth less. The combination of all six parts in one working app is also new, as far
as we found.

## Open research questions

The standard proofs assume tasks are assigned, always done, and chosen independently
of the answer. GapQuest breaks each assumption, which is where new results can come
from:

1. **Choice from a list.** People pick from a ranked list, so whether they do one
   quest depends on what else is shown. The list-level objective may lose the
   diminishing-returns property.
2. **Re-ranking as results arrive.** Information-gain routing that adapts to answers
   has no general guarantee (Bragg et al., Theorem 4); [adaptive submodularity](https://arxiv.org/pdf/1003.3967v5.pdf)
   is the starting point.
3. **Visits that follow occupancy.** People go where they expect to find a species,
   which breaks the independence the proofs need.
4. **Bias the recommender creates.** Data collected where the app sends people are
   not a random sample, and models that ignore this give biased maps
   ([Henrys et al. 2024](https://nora.nerc.ac.uk/id/eprint/537821/)). GapQuest logs
   every list shown, what was chosen and what was found or missed, which is the data
   needed to correct for its own selection. This is the most promising new problem.

## How each claim will be proven

Each claim is tested against simpler methods, first on historical New Jersey data, then in a field pilot with a park or university.

| Claim | Test | Compared against | Success looks like |
| --- | --- | --- | --- |
| Gap model finds real gaps (basis for N1) | Hide the most recent year of GBIF records, score gaps from older data, check where new species-in-square records appeared | Random squares; least-surveyed squares; Avicaching-style effort scoring | Higher AUC and precision@k for new records |
| N1 Value-of-information ranking | Replay logged quests and simulate outcomes | Distance-only, effort-only and engagement-only rankers | More information gained per 100 recommendations |
| N2 Personal detectability | Predict who finds what on held-out quests | One detection rate for everyone | Better calibrated predictions; more confirmed finds |
| N3 Absence records | Count non-detections logged; refit the occupancy model with and without them | Same model on presence-only data | More accurate species maps with absences included |
| N4 Coordination | A/B test in the pilot ([plan](experiment-plan.md); built: experiment `coordination-2027`). Exploratory: a small pilot rarely puts two people on one gap | Same ranker without coordination | More distinct squares and species covered per 100 quests |
| N5 Impact | Track GBIF downloads and citing papers for GapQuest records | Matched records not from GapQuest | Records downloaded and cited in peer-reviewed work |

First results on historical data from New Jersey, with 2026 held out ([details](gap-scoring.md#hold-out-evaluation-new-jersey-2026)), repeated for every year from 2021 to 2026 and in a second region, Massachusetts ([details](gap-scoring.md#second-region-massachusetts-20212026)):

* **Gap model.** A learned model (gradient-boosted trees) beats the hand-built gap model in every year from 2021 to 2026. It also works in places it was not trained on: tested on 10 km blocks it never saw, it loses at most 0.02 AUC and still beats the gap model in all 9 region-years (New Jersey, Massachusetts, Maryland, 2024–2026). On the 10,000-records-a-year sample its edge over species commonness was small: with intervals that treat neighbouring cells as dependent, it was significant in 4 of those 9 region-years and in none in New Jersey ([spatial cross-validation](gap-scoring.md#spatial-block-cross-validation-20242026)). That was mostly too little data. On all records from GBIF's monthly snapshot (8–15 times more), it beats commonness in all 9 region-years at every block size, by +0.04 to +0.05 AUC at 10 km, and loses at most 0.01 AUC on unseen blocks ([more data](gap-scoring.md#more-data-the-uncapped-gbif-snapshot-20242026)). Adding habitat (land cover and elevation per cell) helps further in all 9 region-years, on both samples ([habitat](gap-scoring.md#habitat-covariates-20242026)). Its ability to say *where* a species will be found, measured within each species, rises from 0.53–0.60 AUC on the capped sample to 0.64–0.68 with all records, and to 0.68–0.73 with habitat. In 2026, with all records and habitat: AUC 0.776 against 0.720 for commonness in New Jersey, 0.805 against 0.741 in Massachusetts, and 0.793 against 0.735 in Maryland, every 95% interval of the difference above zero. A habitat-only species model, by contrast, does no better than nearby records once all records are used.
* **Calibration.** The learned probabilities are calibrated with a map learned from the previous year's errors. Calibration error falls in 5 of 6 years in both regions, and ranking quality is unchanged. A plain isotonic map gave every Massachusetts quest the same probability, so a centred isotonic map was served; Maryland later showed it can over-bend at the top, and a Platt map (two numbers) did better across 12 region-years in three states and is served now.
* **N1.** The information-gain ranking, using the calibrated model, beats the weighted ranker on what each person's top 10 actually taught in 2026: 0.73 bits against 0.24 in New Jersey, with 10 different species instead of 6. It taught more per person in all 6 years from 2021 to 2026, in both regions. The weighted ranker's quests were found more often in 4 of 6 years in New Jersey and in all 6 in Massachusetts: VOI trades find rate for information.
* **N2 (first step, per species).** Detectability is now estimated per species instead of a fixed 0.5. It predicts which known species get recorded again better than a fixed rate or one rate per class, in all 6 years in both regions. Served relative to each species' class, it makes every visited quest more informative (all 6 years, both regions) without pushing quests toward birds. Served as raw rates, it had moved 88% of quests to birds, because GBIF's re-recording rates mostly reflect eBird birders. Per-*person* detectability, and the level for a targeted search, need GapQuest's own "searched, not found" reports.

* **N3 (built, waiting for data).** The app now records "searched, not found" with effort and place. Each on-site miss lowers the quest's probability at once, the nightly job uses the reports to measure detectability for a targeted search, and reports export as Darwin Core absence records ([how it works](search-reports.md)). The test in the table above needs real reports from a pilot.

Results go into one peer-reviewed paper. Draft title: *Recommending Observations by Value of Information: Personalised, Detection-Aware Quests for Citizen Science.* Candidate venues: Methods in Ecology and Evolution, Ecological Informatics, or an applied track at KDD or RecSys. Every model version and metric is logged in MLflow so the results can be reproduced.

## Limits and what is not claimed

- **Not the first to steer volunteers or to rank by information gain.** Avicaching, DECIDE, Callaghan et al. and Bragg et al. came first (see above). The claim is the personal, species-level, detection-aware ranking and the combination.
- **Status today.** The gap model, the baseline ranker, the information-gain scoring and the New Jersey data pipeline are built and tested. Coordination in the live app and the pilot experiments are built and switched off until the pilot. The per-person detectability and completion models and the pilot itself are planned. Until they run, the claims in "What is new" are design claims, not results.
- **Prior-art check.** Done in December 2026 (about 80 searches). Still to check by hand before submission: the Biome app (Japan), reported to offer species- or place-specific quests; the full text of Mondain-Monval et al. 2024 and any DECIDE field results; how far Bragg et al. 2014 already covers coordination; whether the GBIF API can list the downloads containing a given record (N5 depends on it); and apps not yet searched (iRecord, NBN Atlas, Observation.org, ALA, Natusfera).
- **Model assumptions.** Visits are treated as independent, and detection is estimated per person and species group, not per individual species.
- **Audience size.** The users are a passionate niche (iNaturalist and eBird users, schools, nature groups). The case for significance rests on scientific use of the data, not on millions of downloads.
