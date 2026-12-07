import type { LatLon, Quest } from "../lib/types";

export interface QuestMapProps {
  quests: Quest[];
  center: LatLon;
  selectedId: string | null;
  onSelect: (id: string) => void;
}
