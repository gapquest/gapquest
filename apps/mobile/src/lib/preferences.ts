/** Favourite species groups, kept in Supabase (`public.user_preferences`).
 * Row-level security lets each signed-in person read and write only their own row. */
import type { SupabaseClient } from "@supabase/supabase-js";

/** The quest groups the nightly job produces (jobs/src/gapquest_jobs/quests.py). */
export const GROUP_CHOICES = [
  "Birds",
  "Plants",
  "Insects",
  "Fungi",
  "Mammals",
  "Reptiles",
  "Amphibians",
  "Fish",
  "Spiders and kin",
  "Snails and slugs",
  "Mussels and clams",
] as const;

/** Known groups only, without repeats, in the order they are offered. */
export function cleanGroups(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const wanted = new Set(raw.filter((g): g is string => typeof g === "string"));
  return GROUP_CHOICES.filter((g) => wanted.has(g));
}

export function toggleGroup(groups: string[], group: string): string[] {
  return groups.includes(group)
    ? groups.filter((g) => g !== group)
    : cleanGroups([...groups, group]);
}

export async function loadFavourites(client: SupabaseClient, userId: string): Promise<string[]> {
  const { data, error } = await client
    .from("user_preferences")
    .select("favourite_groups")
    .eq("user_id", userId)
    .maybeSingle();
  if (error) throw new Error(error.message);
  return cleanGroups(data?.favourite_groups);
}

export async function saveFavourites(
  client: SupabaseClient,
  userId: string,
  groups: string[],
): Promise<void> {
  const { error } = await client.from("user_preferences").upsert({
    user_id: userId,
    favourite_groups: cleanGroups(groups),
    updated_at: new Date().toISOString(),
  });
  if (error) throw new Error(error.message);
}
