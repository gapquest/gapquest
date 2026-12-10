/** Small values kept on this device (phone keychain). Synchronous, so they can be
 * read before the first screen draws. Errors are left to the caller. */
import * as SecureStore from "expo-secure-store";

export const deviceStore = {
  get: (key: string): string | null => SecureStore.getItem(key),
  set: (key: string, value: string): void => SecureStore.setItem(key, value),
};
