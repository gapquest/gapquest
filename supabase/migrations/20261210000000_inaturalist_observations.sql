-- Quest completion through iNaturalist.
--
-- After a "found it" report, the app uploads the person's photo to their own
-- iNaturalist account (directly, with their own sign-in: GapQuest never sees their
-- iNaturalist token or exact position) and sends back the observation id. The
-- nightly job then follows the observation until the community confirms it
-- (research grade), which is when iNaturalist shares it with GBIF.

alter table public.search_reports
  add column inat_observation_id bigint check (inat_observation_id > 0),
  add column inat_quality_grade  text
             check (inat_quality_grade in ('casual', 'needs_id', 'research')),
  add column inat_checked_at     timestamptz;

-- One iNaturalist observation completes at most one report.
create unique index search_reports_inat_obs_idx
  on public.search_reports (inat_observation_id) where inat_observation_id is not null;

-- New event: the find was uploaded to iNaturalist (the strongest signal a quest worked).
alter table public.quest_events drop constraint quest_events_event_check;
alter table public.quest_events add constraint quest_events_event_check
  check (event in ('impression', 'open', 'start', 'found', 'not_found', 'skip', 'uploaded'));
