/** The person's iNaturalist sign-in, kept in the phone's secure storage (Keychain /
 * Keystore). It never leaves the phone except to go to iNaturalist. */
import * as SecureStore from "expo-secure-store";

const KEY = "inaturalist-access-token";

export const loadInatToken = (): Promise<string | null> => SecureStore.getItemAsync(KEY);
export const saveInatToken = (token: string): Promise<void> => SecureStore.setItemAsync(KEY, token);
export const clearInatToken = (): Promise<void> => SecureStore.deleteItemAsync(KEY);
