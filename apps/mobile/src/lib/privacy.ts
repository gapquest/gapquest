/** Who may be recorded, app-wide. Usage (which quests were shown and what the
 * person did with them) is sent only after they agreed to take part in the study,
 * and stops as soon as they change their mind. */
import { useSyncExternalStore } from "react";

import { CONSENT_KEY, type Consent, makeConsent, parseConsent, takesPart } from "./consent";
import { deviceStore } from "./deviceStore";
import { CLIENT_ID, LAUNCH_ID } from "./session";

function read(): Consent | null {
  try {
    return parseConsent(deviceStore.get(CONSENT_KEY));
  } catch {
    return null;
  }
}

let current = read();
const listeners = new Set<() => void>();

export function getConsent(): Consent | null {
  return current;
}

export function chooseConsent(research: boolean): void {
  current = makeConsent(research);
  try {
    deviceStore.set(CONSENT_KEY, JSON.stringify(current));
  } catch {
    // remembered for this launch only
  }
  listeners.forEach((l) => l());
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useConsent(): Consent | null {
  return useSyncExternalStore(subscribe, getConsent, getConsent);
}

/** The id to log usage under, or null: nothing is logged. */
export function usageId(c: Consent | null = current): string | null {
  return takesPart(c) ? CLIENT_ID : null;
}

/** The id sent with a search report: the install id for people taking part, else
 * an id for this launch only, so reports cannot be linked to each other. */
export function reportId(c: Consent | null = current): string {
  return takesPart(c) ? CLIENT_ID : LAUNCH_ID;
}
