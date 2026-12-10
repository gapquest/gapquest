-- Online experiments for the pilot (see docs/system-design.md, section 6).
--
-- * arms: the person's arm in each active experiment, e.g.
--   {"ranker-2027": "interleaved"}. In an interleaved list, `ranker` is the ranker
--   that picked the quest (its team), so outcomes can be credited to it.
-- * What the value-of-information model believed when the quest was shown, and the
--   run it came from. Quests are replaced every night, so without these the bits
--   an outcome taught could not be computed later.

alter table public.quest_events
  add column arms        jsonb check (arms is null or jsonb_typeof(arms) = 'object'),
  add column p_present   double precision check (p_present between 0 and 1),
  add column p_detect    double precision check (p_detect between 0 and 1),
  add column info_gain   double precision check (info_gain >= 0),
  add column distance_km double precision check (distance_km >= 0),
  -- No foreign key: old runs may be pruned, their events are kept.
  add column run_id      bigint;

comment on column public.quest_events.arms is
  'Experiment arms of the person when the event happened (experiment name -> arm).';
comment on column public.quest_events.info_gain is
  'Expected information gain (bits) of one visit, as the VOI model saw it when served.';

create index quest_events_client_idx on public.quest_events (client_id, created_at);
