import { CLIENT_ID_KEY, stableClientId } from "./clientId";
import { makeClientId } from "./reports";

/** Web version: the id is kept in this site's local storage. It holds nothing
 * about the person and is not linked to their account. */
const store = (): Storage | null =>
  typeof window === "undefined" ? null : window.localStorage;

export const CLIENT_ID = stableClientId(
  {
    get: () => store()?.getItem(CLIENT_ID_KEY) ?? null,
    set: (value) => store()?.setItem(CLIENT_ID_KEY, value),
  },
  makeClientId,
);
