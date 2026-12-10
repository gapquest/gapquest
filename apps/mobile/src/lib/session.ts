import * as SecureStore from "expo-secure-store";
import { CLIENT_ID_KEY, stableClientId } from "./clientId";
import { makeClientId } from "./reports";

/** The random install id sent with reports and events. It stays the same across
 * launches (kept in the device keychain), holds nothing about the person and is
 * not linked to their account. */
export const CLIENT_ID = stableClientId(
  {
    get: () => SecureStore.getItem(CLIENT_ID_KEY),
    set: (value) => SecureStore.setItem(CLIENT_ID_KEY, value),
  },
  makeClientId,
);
