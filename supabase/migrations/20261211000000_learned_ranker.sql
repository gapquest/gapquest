-- Learned quest ranker.
--
-- The nightly job trains a LightGBM LambdaRank model that re-orders the VOI
-- candidates, and writes it beside the snapshot (ranker.json) only when it beat the
-- VOI formula on the offline test. `gapquest-jobs load` stores that file with the
-- run, so the API serves the learned order for exactly the snapshot it was trained
-- for. No model (null) means the API uses the VOI formula.

alter table public.runs
  add column ranker jsonb;

comment on column public.runs.ranker is
  'Learned quest ranker (gapquest-ranker/1: LightGBM dump, features, training info) '
  'that passed its offline gate for this run; null when there is none and the API '
  'serves the VOI formula.';

-- Impressions served by the learned ranker are logged under its own name.
alter table public.quest_events drop constraint quest_events_ranker_check;
alter table public.quest_events add constraint quest_events_ranker_check
  check (ranker in ('learned', 'voi', 'weighted'));
