-- Quests get a short habitat reason, shown in the app under the main reason, e.g.
-- "Good habitat: mostly forest, like most places it has been recorded".
-- Set by the nightly job only when the served p_find model uses habitat inputs and
-- the statement is true for the cell and the species (habitat.habitat_notes); null
-- otherwise. Nullable, so older snapshots and the API work before and after this.

alter table public.quests
  add column habitat_note text check (char_length(habitat_note) <= 200);

comment on column public.quests.habitat_note is
  'Plain habitat reason for the quest (null when none is true or habitat is not served).';
