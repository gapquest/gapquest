/** "Found it" / "Searched, not found" reports (POST /v1/reports). */
import type { LatLon } from "./types";

export type ReportOutcome = "found" | "not_found";

export interface ReportResult {
  id: string;
  on_site: boolean;
  distance_m: number | null;
  counted: boolean;
  message: string;
  p_present_before?: number | null;
  p_present_after?: number | null;
}

/** Search lengths offered in the app, in minutes. */
export const MINUTE_OPTIONS = [5, 15, 30, 60] as const;

/** A new random install id (see clientId.ts, which keeps it across launches). It
 * holds nothing about the person. */
export function makeClientId(now: number = Date.now(), rand: () => number = Math.random): string {
  return `gq-${now.toString(36)}${rand().toString(36).slice(2, 10)}`;
}

/** The line shown after a report, with the belief change when there is one. */
export function reportSummary(r: ReportResult): string {
  if (r.counted && r.p_present_before != null && r.p_present_after != null) {
    const before = Math.round(r.p_present_before * 100);
    const after = Math.round(r.p_present_after * 100);
    return `${r.message} Chance it lives here: ${before}% → ${after}%.`;
  }
  return r.message;
}

export async function sendReport(
  apiUrl: string,
  body: {
    quest_id: string;
    outcome: ReportOutcome;
    minutes: number;
    client_id: string;
    /** false: the person is not taking part in the study, log no event. */
    research?: boolean;
  },
  where: LatLon | null,
): Promise<ReportResult> {
  const res = await fetch(`${apiUrl}/v1/reports`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(where ? { ...body, lat: where.lat, lon: where.lon } : body),
  });
  if (res.status === 409) throw new Error("You already reported this quest in the last hour.");
  if (!res.ok) throw new Error(`The API returned ${res.status}.`);
  return (await res.json()) as ReportResult;
}
