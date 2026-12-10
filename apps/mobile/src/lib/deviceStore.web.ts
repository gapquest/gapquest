/** Web version: this site's local storage in the browser. */
const store = (): Storage | null => (typeof window === "undefined" ? null : window.localStorage);

export const deviceStore = {
  get: (key: string): string | null => store()?.getItem(key) ?? null,
  set: (key: string, value: string): void => store()?.setItem(key, value),
};
