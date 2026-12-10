import { CLIENT_ID_KEY, stableClientId } from "./clientId";
import { deviceStore } from "./deviceStore";
import { makeClientId } from "./reports";

/** The random install id. It stays the same across launches, holds nothing about
 * the person and is not linked to their account. Sent only by people who agreed
 * to take part in the study (see privacy.ts). */
export const CLIENT_ID = stableClientId(
  { get: () => deviceStore.get(CLIENT_ID_KEY), set: (v) => deviceStore.set(CLIENT_ID_KEY, v) },
  makeClientId,
);

/** A random id for this launch only: used for reports by people who did not agree
 * to take part, so their reports cannot be linked to each other. */
export const LAUNCH_ID = makeClientId();
