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

/** The habitat reason under the main one, if the snapshot has one (older ones do not). */
export function habitatLabel(note: string | null | undefined): string | null {
  const text = note?.trim();
  return text ? text : null;
}

/** Shown on a quest that people have searched without finding it. */
export function missesLabel(misses: number | undefined): string | null {
  if (!misses) return null;
  return misses === 1 ? "Searched once, not found yet" : `Searched ${misses} times, not found yet`;
}

/** Shown when coordination is on and other people already hold the quest, which is
 * why it sits lower in the list. */
export function holdersLabel(holders: number | null | undefined): string | null {
  if (!holders) return null;
  return holders === 1 ? "1 other person is on this quest" : `${holders} others are on this quest`;
}

export function groupsOf(quests: Pick<Quest, "taxon_group">[]): string[] {
  const counts = new Map<string, number>();
  for (const q of quests) counts.set(q.taxon_group, (counts.get(q.taxon_group) ?? 0) + 1);
  return [...counts.entries()].sort((a, b) => b[1] - a[1]).map(([g]) => g);
}

/** A link that opens walking or driving directions to the quest in the maps app. */
export function directionsUrl(lat: number, lon: number): string {
  return `https://www.google.com/maps/dir/?api=1&destination=${lat.toFixed(5)},${lon.toFixed(5)}`;
}
