-- GapQuest initial schema (Supabase Postgres + PostGIS).
-- Not used by the first slice yet: the API reads quests.json. The next milestone
-- loads job output into these tables and adds a PostgresQuestStore.

-- In the `extensions` schema, as Supabase recommends: keeps PostGIS's own functions
-- out of `public` (and out of the public API and its linter). Its types are written
-- as `extensions.geography`: `supabase db push --remote` runs migrations without
-- `extensions` on the search path.
create extension if not exists postgis with schema extensions;

create table public.regions (
  slug        text primary key,
  name        text not null,
  boundary    extensions.geography(MultiPolygon, 4326),
  created_at  timestamptz not null default now()
);

-- One row per ~1 km grid cell per nightly run.
create table public.cells (
  region               text not null references public.regions(slug),
  cx                   integer not null,
  cy                   integer not null,
  centroid             extensions.geography(Point, 4326) not null,
  records              integer not null,
  species_recorded     integer not null,
  expected_new_species double precision not null,
  computed_at          timestamptz not null default now(),
  primary key (region, cx, cy)
);

create table public.quests (
  id               text primary key,          -- "<region>:<cx>:<cy>:<species_key>"
  region           text not null references public.regions(slug),
  species_key      bigint not null,           -- GBIF backbone taxon key
  scientific_name  text,
  common_name      text,
  taxon_group      text not null,
  location         extensions.geography(Point, 4326) not null,
  gap              double precision not null check (gap between 0 and 1),
  psi              double precision not null,
  effort           double precision not null,
  region_records   integer,
  points           integer not null,
  computed_at      timestamptz not null default now()
);

create index quests_location_gix on public.quests using gist (location);
create index quests_region_gap_idx on public.quests (region, gap desc);

-- Quests and cells are public, read-only data. Writes happen with the service role
-- from the nightly job, which bypasses RLS.
alter table public.regions enable row level security;
alter table public.cells enable row level security;
alter table public.quests enable row level security;
create policy "public read" on public.regions for select using (true);
create policy "public read" on public.cells for select using (true);
create policy "public read" on public.quests for select using (true);
