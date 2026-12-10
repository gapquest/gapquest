/** Add a find to the person's own iNaturalist account.
 *
 * The app talks to iNaturalist directly, signed in as the person (OAuth with PKCE).
 * Their iNaturalist token and exact position go only to iNaturalist; the GapQuest
 * API receives just the new observation's id, to link it to the "found it" report.
 * Once the iNaturalist community confirms the species (research grade), iNaturalist
 * shares the observation with GBIF, and the gap the quest pointed at is filled.
 *
 * This file has no Expo imports, so its logic can be unit tested with Node. */
import type { LatLon, Quest } from "./types";

export const INAT = {
  authorize: "https://www.inaturalist.org/oauth/authorize",
  token: "https://www.inaturalist.org/oauth/token",
  apiToken: "https://www.inaturalist.org/users/api_token",
  api: "https://api.inaturalist.org/v1",
  upload: "https://www.inaturalist.org/observations/upload",
} as const;

/** The app's iNaturalist application id (public: it identifies the app, not a
 * person). Empty means "not set up": the app then links to iNaturalist's own upload
 * page instead. See docs/inaturalist.md. */
export const INAT_CLIENT_ID = process.env.EXPO_PUBLIC_INATURALIST_CLIENT_ID ?? "";

/** Half the diagonal of a 1 km quest cell: the accuracy when only the cell is known. */
export const CELL_ACCURACY_M = 710;

type Fetch = typeof fetch;

export interface Taxon {
  id: number;
  name: string;
  rank: string;
  preferred_common_name?: string;
}

/** A photo to upload: a web File/Blob, or a native file URI. */
export type Photo = Blob | { uri: string; name: string; type: string };

export interface Where extends LatLon {
  /** Accuracy in metres, when known. */
  accuracy?: number | null;
}

export function observationUrl(id: number): string {
  return `https://www.inaturalist.org/observations/${id}`;
}

/** The species from an iNaturalist taxa search that is exactly the quest's species.
 * Only an exact scientific-name match counts, never the first "similar" result. */
export function pickTaxon(results: Taxon[], scientificName: string): Taxon | null {
  const want = scientificName.trim().toLowerCase();
  return results.find((t) => t.name.toLowerCase() === want && t.rank === "species") ?? null;
}

/** "2026-12-07 14:03" in the phone's local time, as iNaturalist expects. */
export function observedOn(now: Date): string {
  const p = (n: number) => String(n).padStart(2, "0");
  return (
    `${now.getFullYear()}-${p(now.getMonth() + 1)}-${p(now.getDate())} ` +
    `${p(now.getHours())}:${p(now.getMinutes())}`
  );
}

/** The new observation. Uses the person's position when the phone gave one, else
 * the quest's 1 km cell (with a matching accuracy). */
export function observationBody(
  quest: Pick<Quest, "lat" | "lon" | "scientific_name" | "common_name">,
  taxon: Taxon | null,
  where: Where | null,
  now: Date,
) {
  const at = where ?? { lat: quest.lat, lon: quest.lon, accuracy: CELL_ACCURACY_M };
  return {
    observation: {
      ...(taxon ? { taxon_id: taxon.id } : {}),
      species_guess: quest.scientific_name ?? quest.common_name ?? undefined,
      latitude: Number(at.lat.toFixed(6)),
      longitude: Number(at.lon.toFixed(6)),
      ...(at.accuracy ? { positional_accuracy: Math.round(at.accuracy) } : {}),
      observed_on_string: observedOn(now),
      description:
        "Found on a GapQuest quest: this species had not been recorded in this 1 km " +
        "square in GBIF.",
    },
  };
}

async function json<T>(res: Response, what: string): Promise<T> {
  if (!res.ok) throw new Error(`iNaturalist ${what} failed (${res.status}).`);
  return (await res.json()) as T;
}

/** Swap the OAuth access token for the short-lived (24 h) token the API takes. */
export async function getApiToken(accessToken: string, fetchFn: Fetch = fetch): Promise<string> {
  const res = await fetchFn(INAT.apiToken, {
    headers: { Authorization: `Bearer ${accessToken}` },
  });
  if (res.status === 401) throw new SignedOut();
  return (await json<{ api_token: string }>(res, "sign-in")).api_token;
}

/** Thrown when the saved iNaturalist sign-in no longer works. */
export class SignedOut extends Error {
  constructor() {
    super("Your iNaturalist sign-in has expired. Please sign in again.");
  }
}

export async function findTaxon(scientificName: string, fetchFn: Fetch = fetch): Promise<Taxon | null> {
  const params = new URLSearchParams({ q: scientificName, rank: "species", per_page: "10" });
  const res = await fetchFn(`${INAT.api}/taxa?${params}`);
  const body = await json<{ results: Taxon[] }>(res, "species search");
  return pickTaxon(body.results ?? [], scientificName);
}

export async function createObservation(
  apiToken: string,
  body: ReturnType<typeof observationBody>,
  fetchFn: Fetch = fetch,
): Promise<number> {
  const res = await fetchFn(`${INAT.api}/observations`, {
    method: "POST",
    headers: { Authorization: apiToken, "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const out = await json<{ id: number }>(res, "upload");
  if (!Number.isInteger(out.id) || out.id <= 0) throw new Error("iNaturalist gave no observation id.");
  return out.id;
}

export async function addPhoto(
  apiToken: string,
  observationId: number,
  photo: Photo,
  fetchFn: Fetch = fetch,
): Promise<void> {
  const form = new FormData();
  form.append("observation_photo[observation_id]", String(observationId));
  // React Native's FormData takes {uri, name, type} for a file on the phone.
  form.append("file", photo as Blob);
  const res = await fetchFn(`${INAT.api}/observation_photos`, {
    method: "POST",
    headers: { Authorization: apiToken },
    body: form,
  });
  await json(res, "photo upload");
}

/** Tell the GapQuest API which observation completes the "found it" report.
 * `research` false: the person is not taking part in the study, log no event. */
export async function linkObservation(
  apiUrl: string,
  reportId: string,
  clientId: string,
  observationId: number,
  fetchFn: Fetch = fetch,
  research = true,
): Promise<void> {
  const res = await fetchFn(`${apiUrl}/v1/reports/${encodeURIComponent(reportId)}/observation`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ client_id: clientId, inat_observation_id: observationId, research }),
  });
  if (!res.ok) throw new Error(`The GapQuest API returned ${res.status}.`);
}

/** The whole upload: species lookup, observation, photo, then the link to the report.
 * `step` reports progress for the screen. Returns the observation id. */
export async function uploadFind(opts: {
  accessToken: string;
  quest: Pick<Quest, "lat" | "lon" | "scientific_name" | "common_name">;
  photo: Photo;
  where: Where | null;
  apiUrl: string;
  reportId: string;
  clientId: string;
  /** false: the person is not taking part in the study. */
  research?: boolean;
  now?: Date;
  fetchFn?: Fetch;
  step?: (s: string) => void;
}): Promise<number> {
  const f = opts.fetchFn ?? fetch;
  const step = opts.step ?? (() => {});
  step("Signing in to iNaturalist…");
  const apiToken = await getApiToken(opts.accessToken, f);
  step("Finding the species…");
  const taxon = opts.quest.scientific_name ? await findTaxon(opts.quest.scientific_name, f) : null;
  step("Creating the observation…");
  const body = observationBody(opts.quest, taxon, opts.where, opts.now ?? new Date());
  const id = await createObservation(apiToken, body, f);
  step("Uploading the photo…");
  await addPhoto(apiToken, id, opts.photo, f);
  step("Linking it to your quest…");
  await linkObservation(opts.apiUrl, opts.reportId, opts.clientId, id, f, opts.research ?? true);
  return id;
}
