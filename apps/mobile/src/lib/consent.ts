/** The pilot study's consent choice, kept on the device (see privacy.ts). */

/** Raise this when what is recorded changes: everyone is asked again. */
export const CONSENT_VERSION = 1;
export const CONSENT_KEY = "gapquest-consent";

export interface Consent {
  version: number;
  /** true: take part (usage is recorded under the install id); false: don't. */
  research: boolean;
  /** When the choice was made (ISO time). */
  at: string;
}

export function parseConsent(raw: string | null): Consent | null {
  if (!raw) return null;
  try {
    const c = JSON.parse(raw) as Partial<Consent>;
    if (typeof c.version !== "number" || typeof c.research !== "boolean" || typeof c.at !== "string") {
      return null;
    }
    return { version: c.version, research: c.research, at: c.at };
  } catch {
    return null;
  }
}

/** Ask when there is no choice yet, or it was made for an older version. */
export function needsAsking(c: Consent | null): boolean {
  return !c || c.version < CONSENT_VERSION;
}

/** Usage is recorded only after a "yes" to the current version. */
export function takesPart(c: Consent | null): boolean {
  return !!c && c.research && c.version >= CONSENT_VERSION;
}

export function makeConsent(research: boolean, now: Date = new Date()): Consent {
  return { version: CONSENT_VERSION, research, at: now.toISOString() };
}
