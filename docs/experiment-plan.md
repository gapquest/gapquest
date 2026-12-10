# Pilot experiment plan

This is the plan for the GapQuest field pilot, written before the pilot starts.
The experiments, the metrics and the analysis code are fixed here and in git. Any
change after launch is listed in "Changes after launch" at the end, with the
reason, and reported in the paper.

At launch: tag the commit `pilot-2027-start` and register this plan on
[OSF](https://osf.io/registries), so its date can be checked.

## Questions

| Claim ([novelty.md](novelty.md)) | Question | Experiment | Status |
| --- | --- | --- | --- |
| N1 | Does ranking by value of information teach science more per person than the transparent weighted score? | `ranker-2027` | Confirmatory: the one primary test |
| N4 | Does coordination spread people over more gaps? | `coordination-2027` | Exploratory: a small pilot rarely puts two people on one gap |

Both run at the same time and are independent: every list is interleaved, and
each install is also in one coordination arm.

## Participants

* Adults in New Jersey recruited through nature groups, naturalist clubs and
  universities, using the web app or a test build of the phone app.
* Only installs whose owner chose "Take part" are recorded
  ([privacy.md](privacy.md)). An install is the unit: one random id per device.
* Left out of the analysis: ids not made by the app (not starting `gq-`), and the
  maintainer's and testers' ids, listed here at launch:
  * _(fill in at launch)_

## Design

**`ranker-2027`: team-draft interleaving.** Every list mixes the VOI ranker and the
weighted ranker ([interleaving.py](../ml/src/gapquest_ml/interleaving.py)). Each
round, the ranker with fewer picks (a coin flip when level, seeded by the list id)
adds its best quest not yet in the list, so both rankers get the same share of
top places. Each quest remembers which ranker picked it (its team). Each person
compares both rankers in every list, which needs far fewer people than an A/B
split.

**`coordination-2027`: split by install.** Each install gets "off" or "on" from a
hash of its id, about half each, and keeps it. With "on", quests that other people
started (asked for directions) in the last 7 days, and have not reported yet, are
worth less to the VOI ranker, and the card says how many others are on them.

## Metrics

### Primary (ranker-2027)

**Bits learned per install, VOI minus weighted.**

1. Each on-site search report (`found` or `not_found`) is credited to the team of
   that install's latest interleaved impression of the same quest, if it was at
   most 7 days earlier. Reports without such an impression are not credited.
2. What the report taught is measured in bits, with the belief logged at the
   impression (`p_present`, `p_detect`): a find teaches H(p); a miss teaches
   H(p) − H(p′), where p′ is the belief after a miss. H is binary entropy.
3. For each install with at least one credited report: bits credited to VOI minus
   bits credited to weighted.
4. Result: the mean of that difference over installs, with a 95% bootstrap
   interval (10,000 resamples of installs, seed 2027), and a two-sided exact sign
   test on how many installs had VOI ahead versus weighted ahead.

VOI "wins" if the sign test gives p < 0.05 and the mean difference is above zero.
This is the only test the pilot is judged on.

### Secondary (reported, not tested for significance)

* Interleaving preference: in each list with at least one `start`, which team's
  quests got more starts.
* Per team: start rate per impression, credited reports, find rate, bits per
  report.
* For `coordination-2027`, by arm: distinct cells and distinct species per 100
  starts, and the share of starts on a quest another install had started in the
  7 days before.

## Size and length

* Run for **6 weeks** from the launch date, then stop. The length is fixed in
  advance; the results are not looked at to decide when to stop.
* Aim: 80–100 installs taking part, so that enough of them go out and search.
* Power: the primary test is paired over installs. To detect a medium effect
  (standardised difference 0.5) with 80% power at α = 0.05, the sign test needs
  about 52 installs with credited reports (a paired t-test would need about 34,
  but assumes more about the data). Offline, VOI taught about three times more than the
  weighted ranker (0.73 against 0.24 bits per person's top 10 in New Jersey,
  2026), so the effect may be larger. The risk is too few search reports, not too
  small an effect.
* If fewer than 20 installs have credited reports, the result is reported as a
  descriptive pilot result only, without a test.

## Analysis

The analysis is code, written before launch:
[`pilot.py`](../jobs/src/gapquest_jobs/pilot.py), with tests.

```bash
uv run gapquest-jobs pilot-report --exclude <maintainer and tester ids> \
  --out docs/results/pilot-2027.json
```

It reads `quest_events` from Supabase (`DATABASE_URL`).

## Known limits

* **Sparse outcomes.** Most people open quests; few go and search. The primary
  metric uses only search reports, so it depends on enough people going out.
* **Only on-site reports count.** A report counts only within 1 km of the quest,
  so a few honest reports may be lost to GPS error.
* **Distance affects choices.** Both rankers favour near quests, but differently.
  The logged distance lets the paper check how much distance explains.
* **Coordination needs overlap.** With few people spread over a state, few quests
  are held by two people at once; that is why N4 is exploratory.
* **The learned ranker is not tested.** The pilot compares VOI and weighted only.
  Its events are the training data for the learned ranker afterwards.

## Launch checklist

1. Ethics: decide whether the pilot needs an ethics (IRB) review for the paper's
   venue, and get it before recruiting.
2. The privacy address in [`privacyInfo.ts`](../apps/mobile/src/lib/privacyInfo.ts)
   receives mail.
3. List the maintainer's and testers' install ids above (shown on each device's
   privacy page).
4. Tag `pilot-2027-start` and register this plan on OSF.
5. Switch the experiments on in `fly.toml`:

   ```toml
   [env]
     GAPQUEST_EXPERIMENTS = "ranker-2027,coordination-2027"
   ```

6. After the deploy, check that new impressions carry
   `{"ranker-2027": "interleaved", "coordination-2027": ...}`.
7. Six weeks later, remove the setting and run the analysis.

## Database size

The nightly workflow fails its `db-size` job when the database passes 400 MB (the
free plan allows 500 MB), and GitHub emails the owner. Then either move to
Supabase Pro, or export events older than 90 days to Parquet files in object
storage (for example Cloudflare R2) and delete them from the table. Never delete
pilot events before the analysis is done.

## Changes after launch

_None yet._
