# "Found it" and "Searched, not found"

Every quest card in the app has two buttons. A person who goes to a quest reports
what happened and how long they searched. Both answers are useful data.

## Why a search that finds nothing matters

Volunteer records say where a species *was* seen. They almost never say where
someone looked and did not find it. Occupancy models need those non-detections
to tell "not there" apart from "nobody looked". GapQuest asks for them on purpose:
a quest is a targeted search, so its outcome is a clean presence or absence.

## What happens to a report

1. **On-site check.** The app sends the phone's position once. The API works out
   the distance to the quest and keeps only that distance. A report counts when it
   is made within 1 km of the quest (quests are 1 km cells). Reports from further
   away are saved but change nothing.
2. **The quest changes at once.**
   * *Found it:* the gap is filled, so the quest leaves everyone's list. The app
     asks the person to add their photo to iNaturalist, which reaches GBIF
     ([inaturalist.md](inaturalist.md)).
   * *Searched, not found:* the chance that the species lives there drops, using
     the same Bayes rule the ranking already assumes:

         P(present after a miss) = P(present) × (1 − p_detect) / (1 − P(present) × p_detect)

     For an easy-to-spot species the drop is large. In a local test, two on-site
     misses for lesser celandine took it from 19% to 1%, and the quest fell down
     the list. The card shows "Searched 2 times, not found yet".
3. **The nightly job learns from them.** On-site reports for a species already
   recorded in that cell are targeted searches of a species known to be there. The
   share that found it measures detectability for a targeted search: the level that
   is an assumed 0.5 in [gap-scoring.md](gap-scoring.md#detectability-per-species-new-jersey-2026).
   The estimate starts at 0.5 and moves as reports arrive (a prior worth 20 reports),
   and each snapshot records the evidence behind it.
4. **Export as open data.** `uv run gapquest-jobs export-reports` writes on-site
   reports as Darwin Core presence/absence rows (`occurrenceStatus` present or
   absent, `samplingProtocol` targeted search, `samplingEffort` in minutes). The
   location is the 1 km cell centre with a 710 m uncertainty, never a person's
   position. A licence must be chosen before sharing them with GBIF.

## Privacy

* No position is stored: only the distance from the quest.
* The app sends a random id made fresh each time it starts. It contains nothing
  about the person; the API uses it only to ignore a second report of the same
  quest within an hour.
* No sign-in is needed. Sign-in, and reports tied to a person for personal
  detectability, come later and will need consent.

## Limits

* Without sign-in, one person could report many times by restarting the app. The
  one-hour rule stops double taps, not abuse; real use needs sign-in and rate limits.
* A miss is only as good as the search. Minutes searched are recorded so that
  short searches can count for less later.
* Reports are stored in Supabase (`search_reports`) when `DATABASE_URL` is set, and
  the nightly job reads them from there; otherwise in a local SQLite file
  (`GAPQUEST_REPORTS_DB`, default `data/reports/reports.sqlite`). See
  [supabase.md](supabase.md).

## Code

* API: [`reports.py`](../services/api/src/gapquest_api/reports.py) and
  `POST /v1/reports` in [`main.py`](../services/api/src/gapquest_api/main.py).
* Ranking update: [`voi_ranking.py`](../ml/src/gapquest_ml/voi_ranking.py) (`misses`).
* Nightly job and export: [`reports.py`](../jobs/src/gapquest_jobs/reports.py).
* App: [`ReportPanel.tsx`](../apps/mobile/src/components/ReportPanel.tsx).
