# GapQuest: what is new in its recommendation engine

*As of 7 December 2026.* See also [system-design.md](system-design.md) and [gap-scoring.md](gap-scoring.md).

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

The closest earlier work is **Avicaching** (Cornell, 2015–2016), which gave eBird birders points for visiting under-sampled locations in a pilot in two New York counties. It showed the idea works: 19% of observations in the pilot counties shifted to the target locations ([Xue et al., AAMAS 2016](https://www.cs.cornell.edu/gomes/pdf/2016_xue_aamas_avicaching.pdf); [Cornell news](https://news.cornell.edu/node/285434)). GapQuest builds on that result and goes further in the ways listed below.

| Prior work | What it recommends | What it does not do |
| --- | --- | --- |
| [Avicaching](https://www.cs.cornell.edu/gomes/pdf/2016_xue_aamas_avicaching.pdf) (Cornell, AAMAS 2016) | Locations with low survey effort, the same reward for everyone | Birds only; scores places, not species; not personalised; no detection or absence modelling; a research pilot, not a maintained app |
| eBird Targets | Bird species the person has not yet seen nearby | Serves the person's own list, not science's gaps |
| iNaturalist and Seek | Identifies what you photograph; projects and challenges | Does not tell you where to go to fill a gap |
| BioBlitz and City Nature Challenge | Time-limited group events | Not personalised; crowds the same sites |
| Adaptive sampling research (ecology) | Where professional surveyors should sample next | Built for paid survey teams, not for ranking options for each volunteer |

The gap: no tool ranks species-level observation targets for each person by their scientific value, using that person's own likelihood of going and of detecting the species.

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

Six contributions, of which the first three are the core research claims.

| # | Contribution | What is new | Why it matters |
| --- | --- | --- | --- |
| N1 | **Value-of-information recommender** | Ranks options by expected information gain about where species live, not by clicks or by survey effort alone | Turns a recommender's objective into a scientific one; every recommendation has a measurable knowledge value in bits |
| N2 | **Personal detectability in the ranking** | Brings imperfect detection, a standard idea in ecological occupancy models, into each person's ranking | Sends each person the gaps they can actually resolve; a beginner and an expert get different quests |
| N3 | **Absence records by design** | A "searched, not found" outcome is logged with effort, time and place, and it updates the gap model | Volunteer data rarely records absences; occupancy models need them to separate "not there" from "not looked" |
| N4 | **Multi-person coordination** | A quest's value drops when others already hold it, computed exactly from their likely visits | Spreads volunteers over more gaps instead of herding them to one hotspot |
| N5 | **Closed impact loop** | Each sighting is traced through iNaturalist and GBIF to dataset downloads and the papers that cite them | Shows volunteers and funders the real scientific use of each contribution |
| N6 | **All species groups, any region, open source** | Species-level quests for plants, insects, fungi and birds anywhere GBIF has data; Apache-2.0 licence | Others can reuse, check and extend the method |

In one line: earlier work asked *"where has nobody looked?"* GapQuest asks *"which observation, by this person, would teach science the most?"*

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

* **Gap model.** A learned model (gradient-boosted trees) beats the hand-built gap model in every year from 2021 to 2026. In New Jersey it beats species commonness only in 2024–2026, once it has about 7 years of history ([backtest](gap-scoring.md#backtest-across-years-new-jersey-20212026)); in Massachusetts it beats commonness in all 6 years. In 2026: AUC 0.779 against 0.753 in New Jersey, 0.771 against 0.729 in Massachusetts, and both 95% intervals of the difference exclude zero.
* **Calibration.** The learned probabilities are calibrated with a map learned from the previous year's errors. Calibration error falls in 5 of 6 years in both regions, and ranking quality is unchanged. A plain isotonic map gave every Massachusetts quest the same probability, so a centred isotonic map was served; Maryland later showed it can over-bend at the top, and a Platt map (two numbers) did better across 12 region-years in three states and is served now.
* **N1.** The information-gain ranking, using the calibrated model, beats the weighted ranker on what each person's top 10 actually taught in 2026: 0.73 bits against 0.24 in New Jersey, with 10 different species instead of 6. It taught more per person in all 6 years from 2021 to 2026, in both regions. The weighted ranker's quests were found more often in 4 of 6 years in New Jersey and in all 6 in Massachusetts: VOI trades find rate for information.
* **N2 (first step, per species).** Detectability is now estimated per species instead of a fixed 0.5. It predicts which known species get recorded again better than a fixed rate or one rate per class, in all 6 years in both regions. Served relative to each species' class, it makes every visited quest more informative (all 6 years, both regions) without pushing quests toward birds. Served as raw rates, it had moved 88% of quests to birds, because GBIF's re-recording rates mostly reflect eBird birders. Per-*person* detectability, and the level for a targeted search, need GapQuest's own "searched, not found" reports.

* **N3 (built, waiting for data).** The app now records "searched, not found" with effort and place. Each on-site miss lowers the quest's probability at once, the nightly job uses the reports to measure detectability for a targeted search, and reports export as Darwin Core absence records ([how it works](search-reports.md)). The test in the table above needs real reports from a pilot.

Results go into one peer-reviewed paper. Draft title: *Recommending Observations by Value of Information: Personalised, Detection-Aware Quests for Citizen Science.* Candidate venues: Methods in Ecology and Evolution, Ecological Informatics, or an applied track at KDD or RecSys. Every model version and metric is logged in MLflow so the results can be reproduced.

## Limits and what is not claimed

- **Not the first to steer volunteers.** Avicaching did that for birders in 2015. The claim is the personalised, species-level, detection-aware objective, plus absence data and coordination.
- **Status today.** The gap model, the baseline ranker, the information-gain scoring and the New Jersey data pipeline are built and tested. Coordination in the live app and the pilot experiments are built and switched off until the pilot. The per-person detectability and completion models and the pilot itself are planned. Until they run, the claims in "What is new" are design claims, not results.
- **Prior-art check.** A full literature search should be done before the paper is submitted, covering active learning for species distribution models and citizen-science incentive design.
- **Model assumptions.** Visits are treated as independent, and detection is estimated per person and species group, not per individual species.
- **Audience size.** The users are a passionate niche (iNaturalist and eBird users, schools, nature groups). The case for significance rests on scientific use of the data, not on millions of downloads.
