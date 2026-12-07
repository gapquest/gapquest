import type { Quest } from "./types";

export function questTitle(q: Pick<Quest, "common_name" | "scientific_name">): string {
  return q.common_name ?? q.scientific_name ?? "Unknown species";
}

export function formatDistance(km: number): string {
  if (km < 1) return `${Math.round(km * 1000)} m`;
  return `${km < 10 ? km.toFixed(1) : Math.round(km)} km`;
}

/** One short reason the quest is ranked where it is, for the card subtitle. */
export function whyLabel(q: Pick<Quest, "why" | "gap" | "taxon_group" | "p_find">): string {
  switch (q.why) {
    case "value":
      if (q.p_find != null) {
        // Information-gain ranking: the answer is uncertain, so found or not, the visit teaches.
        return `${Math.round(q.p_find * 100)}% chance a visit records it; either answer helps`;
      }
      return `${Math.round(q.gap * 100)}% chance it's here, unrecorded`;
    case "near":
      return "Close to you";
    case "taste":
      return `You like ${q.taxon_group.toLowerCase()}`;
    case "rare":
      return "Rarely recorded in this region";
  }
}

export function groupsOf(quests: Pick<Quest, "taxon_group">[]): string[] {
  const counts = new Map<string, number>();
  for (const q of quests) counts.set(q.taxon_group, (counts.get(q.taxon_group) ?? 0) + 1);
  return [...counts.entries()].sort((a, b) => b[1] - a[1]).map(([g]) => g);
}
