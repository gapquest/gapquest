import type { LatLon, QuestList } from "./types";

/** Set EXPO_PUBLIC_API_URL in apps/mobile/.env (see .env.example). On a phone,
 * use your computer's LAN IP, since "localhost" there means the phone itself. */
export const API_URL = process.env.EXPO_PUBLIC_API_URL ?? "http://localhost:8000";

export async function fetchQuests(
  where: LatLon,
  opts: { radiusKm?: number; limit?: number; groups?: string[]; clientId?: string } = {},
): Promise<QuestList> {
  const params = new URLSearchParams({
    lat: String(where.lat),
    lon: String(where.lon),
    radius_km: String(opts.radiusKm ?? 25),
    limit: String(opts.limit ?? 60),
  });
  for (const g of opts.groups ?? []) params.append("groups", g);
  // With a client id the API logs the list it serves (impressions) and returns its list_id.
  if (opts.clientId) params.set("client_id", opts.clientId);
  const res = await fetch(`${API_URL}/v1/quests?${params}`);
  if (!res.ok) throw new Error(`API returned ${res.status}`);
  return (await res.json()) as QuestList;
}
