/** Sign-in helpers that do not depend on React Native (unit-tested in node). */

export interface SupabaseSettings {
  url: string;
  key: string;
}

/** Supabase is optional: without a URL and publishable key the app runs signed
 * out, with no account features. */
export function supabaseSettings(url?: string, key?: string): SupabaseSettings | null {
  const u = url?.trim();
  const k = key?.trim();
  if (!u || !k || !/^https?:\/\//.test(u)) return null;
  return { url: u.replace(/\/+$/, ""), key: k };
}

export function normaliseEmail(text: string): string {
  return text.trim().toLowerCase();
}

export function isEmail(text: string): boolean {
  return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(normaliseEmail(text));
}

/** The emailed sign-in code: 6 digits by default (Supabase allows up to 10). */
export function isCode(text: string): boolean {
  return /^\d{6,10}$/.test(text.trim());
}
