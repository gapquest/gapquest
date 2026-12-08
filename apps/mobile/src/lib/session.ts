import { makeClientId } from "./reports";

/** A random id for this app session, sent with reports and events. It holds
 * nothing about the person and is not linked to their account. */
export const CLIENT_ID = makeClientId();
