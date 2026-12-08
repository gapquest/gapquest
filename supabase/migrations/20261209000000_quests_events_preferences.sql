-- Supabase slice: the API serves quests from PostGIS, logs what people do with them,
-- and signed-in people keep their favourite species groups.
--
-- * regions get their bounding box and the metadata of the snapshot being served;
-- * runs: one row per nightly load, so every served quest can be traced to the
--   job output (and the model) it came from;
-- * quests get the learned model's columns (p_find, p_detect, info_gain) and the
--   grid cell, and point to the run that produced them;
-- * quest_events: what the app showed and what people did, the training data for
--   a learned ranker and the input to an interleaving test;
-- * user_preferences: favourite species groups, read and written by the app
--   itself with the person's own sign-in (row-level security).

-- Regions -------------------------------------------------------------------

alter table public.regions
  add column west  double precision,
  add column south double precision,
  add column east  double precision,
  add column north double precision,
  add constraint regions_bbox_ok check (
    (west is null and south is null and east is null and north is null)
    or (west < east and south < north)
  );

-- Runs (data versioning) ----------------------------------------------------

create table public.runs (
  id              bigint generated always as identity primary key,
  region          text not null references public.regions(slug),
  generated_at    timestamptz not null,           -- when the nightly job built it
  loaded_at       timestamptz not null default now(),
  source          text not null,                  -- data source and licence credit
  records_used    integer not null check (records_used >= 0),
  quests          integer not null check (quests >= 0),
  cells           integer not null check (cells >= 0),
  params          jsonb not null default '{}'::jsonb,
  model           jsonb,                          -- learned model, gate and detectability
  snapshot_sha256 text not null                   -- of the quests.json that was loaded
);

create index runs_region_loaded_idx on public.runs (region, loaded_at desc);

alter table public.regions
  add column current_run bigint references public.runs(id);

-- Quests and cells: the served snapshot of each region ----------------------

alter table public.quests
  add column cx        integer,
  add column cy        integer,
  add column p_find    double precision check (p_find between 0 and 1),
  add column p_detect  double precision check (p_detect between 0 and 1),
  add column info_gain double precision check (info_gain >= 0),
  add column run_id    bigint references public.runs(id) on delete set null;

alter table public.cells
  add column run_id bigint references public.runs(id) on delete set null;

create index cells_location_gix on public.cells using gist (centroid);
-- So that pruning old runs does not scan the quest and cell tables.
create index quests_run_idx on public.quests (run_id);
create index cells_run_idx on public.cells (run_id);

alter table public.runs enable row level security;
create policy "public read" on public.runs for select using (true);

-- Quest events --------------------------------------------------------------

-- impression: the API served the quest in a list (with its rank);
-- open: the person opened the quest card; start: they asked for directions;
-- found / not_found: an on-site search report; skip: they dismissed it.
create table public.quest_events (
  id          bigint generated always as identity primary key,
  created_at  timestamptz not null default now(),
  client_id   text not null check (client_id ~ '^[A-Za-z0-9_-]{8,64}$'),
  list_id     uuid,                                -- one served list, for impressions
  event       text not null
              check (event in ('impression', 'open', 'start', 'found', 'not_found', 'skip')),
  quest_id    text not null,
  region      text references public.regions(slug),
  rank        integer check (rank >= 0),           -- 0 = top of the list
  ranker      text check (ranker in ('voi', 'weighted')),
  score       double precision
);

create index quest_events_quest_idx on public.quest_events (quest_id, event);
create index quest_events_created_idx on public.quest_events (created_at);
create index quest_events_list_idx on public.quest_events (list_id) where list_id is not null;

-- Written only by the API (it checks the quest exists and rate-limits); nobody
-- reads events through the public API.
alter table public.quest_events enable row level security;

-- Favourite species groups ---------------------------------------------------

create table public.user_preferences (
  user_id          uuid primary key references auth.users(id) on delete cascade,
  favourite_groups text[] not null default '{}'
                   check (cardinality(favourite_groups) <= 20),
  updated_at       timestamptz not null default now()
);

alter table public.user_preferences enable row level security;

-- Each person reads and writes only their own row.
create policy "own preferences: read" on public.user_preferences
  for select to authenticated using ((select auth.uid()) = user_id);
create policy "own preferences: insert" on public.user_preferences
  for insert to authenticated with check ((select auth.uid()) = user_id);
create policy "own preferences: update" on public.user_preferences
  for update to authenticated
  using ((select auth.uid()) = user_id) with check ((select auth.uid()) = user_id);
create policy "own preferences: delete" on public.user_preferences
  for delete to authenticated using ((select auth.uid()) = user_id);

-- Only signed-in people use this table; anonymous visitors get no access at all.
revoke all on public.user_preferences from anon;
