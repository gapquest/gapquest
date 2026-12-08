/** Web version: the browser's local storage for this site (there is no secure
 * storage on the web). The token never leaves the browser except to go to
 * iNaturalist. */
const KEY = "inaturalist-access-token";

const store = (): Storage | null => (typeof window === "undefined" ? null : window.localStorage);

export const loadInatToken = async (): Promise<string | null> => store()?.getItem(KEY) ?? null;
export const saveInatToken = async (token: string): Promise<void> => store()?.setItem(KEY, token);
export const clearInatToken = async (): Promise<void> => store()?.removeItem(KEY);
