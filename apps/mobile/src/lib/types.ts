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
  effort: number;
  region_records: number | null;
  points: number;
  gbif_url: string;
  distance_km: number;
  score: number;
  why: "value" | "near" | "taste" | "rare";
}

export interface QuestList {
  region: { slug: string; name: string; bbox: [number, number, number, number] };
  generated_at: string;
  source: string;
  count: number;
  quests: Quest[];
}

export interface LatLon {
  lat: number;
  lon: number;
}
