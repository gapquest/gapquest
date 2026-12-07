-- "Found it" / "Searched, not found" reports from the app.
-- Same columns as the API's local SQLite store (services/api/src/gapquest_api/reports.py).
-- Privacy: no position is stored, only the distance from the quest, and a random
-- per-install id with no personal data.

create table public.search_reports (
  id           uuid primary key default gen_random_uuid(),
  created_at   timestamptz not null default now(),
  quest_id     text not null,
  region       text not null references public.regions(slug),
  species_key  bigint not null,
  cx           integer not null,
  cy           integer not null,
  outcome      text not null check (outcome in ('found', 'not_found')),
  minutes      integer not null check (minutes between 1 and 600),
  distance_m   integer,
  on_site      boolean not null,
  client_id    text not null check (client_id ~ '^[A-Za-z0-9_-]{8,64}$')
);

create index search_reports_quest_idx on public.search_reports (quest_id);
create index search_reports_cell_idx on public.search_reports (region, cx, cy, species_key);

-- Reports are written by the API (service role) after its on-site check, and read
-- by the nightly job. Nobody reads them through the public API.
alter table public.search_reports enable row level security;
