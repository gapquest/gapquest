/** A random install id that stays the same across app launches, so the pilot's
 * experiments can follow one install over time (see docs/system-design.md, section 6).
 * It is made on the device, holds nothing about the person and is not linked to
 * their account. */
export interface IdStorage {
  get(): string | null;
  set(value: string): void;
}

const VALID = /^[A-Za-z0-9_-]{8,64}$/;
export const CLIENT_ID_KEY = "gapquest-client-id";

/** The saved id, or a new one that is saved for next time. A storage that fails
 * (private browsing, no keychain) still gives an id, just not a lasting one. */
export function stableClientId(
  storage: IdStorage | null,
  make: () => string,
): string {
  try {
    const saved = storage?.get();
    if (saved && VALID.test(saved)) return saved;
  } catch {
    // fall through to a new id
  }
  const id = make();
  try {
    storage?.set(id);
  } catch {
    // keep the id for this launch only
  }
  return id;
}
