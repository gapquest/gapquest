/** Mirrors the API's `RankedQuest` model (services/api/src/gapquest_api/main.py). */
export interface Quest {
  id: string;
  region: string;
  species_key: number;
  scientific_name: string | null;
  common_name: string | null;
  taxon_group: string;
  lat: number;
  lon: number;
  /** Probability the species is present but not yet recorded in this ~1 km cell. */
  gap: number;
  psi: number;
  /** Learned chance that one visit records the species here (null if the model was skipped). */
  p_find?: number | null;
  /** Expected information gain of one visit, in bits. */
  /** Chance a visit records this species if it is there (per-species estimate). */
  p_detect?: number | null;
  info_gain?: number | null;
  effort: number;
  region_records: number | null;
  points: number;
  gbif_url: string;
  /** A plain habitat reason ("Good habitat: mostly forest, like most places it has
   *  been recorded"); null or missing unless the served model uses habitat. */
  habitat_note?: string | null;
  distance_km: number;
  score: number;
  why: "value" | "near" | "taste" | "rare";
  /** On-site "searched, not found" reports so far. */
  misses?: number;
  /** Chance the species lives in the cell, after any search reports. */
  p_present?: number | null;
  /** In an interleaved list (a pilot experiment): the ranker that picked it. */
  team?: "voi" | "weighted" | null;
  /** With coordination on (a pilot experiment): other people holding it now. */
  holders?: number | null;
}

export interface QuestList {
  region: { slug: string; name: string; bbox: [number, number, number, number] };
  generated_at: string;
  source: string;
  count: number;
  /** Ranker used: "learned" (trained on outcomes), "voi" (information gain),
   *  "weighted" (original score) or "interleaved" (both of the last two, mixed
   *  for an experiment; each quest's `team` says which). */
  ranker?: "learned" | "voi" | "weighted" | "interleaved";
  /** Id of this served list, when the request carried a client id (for events). */
  list_id?: string | null;
  quests: Quest[];
}

export interface LatLon {
  lat: number;
  lon: number;
}
