/** What people do with quests, logged for the learned ranker (POST /v1/events).
 * The API logs impressions and search outcomes itself; the app sends the rest. */

export type AppEvent = "open" | "start" | "skip";

export interface EventBody {
  client_id: string;
  events: { event: AppEvent; quest_id: string; list_id?: string }[];
}

export function eventBody(
  clientId: string,
  event: AppEvent,
  questId: string,
  listId?: string | null,
): EventBody {
  return {
    client_id: clientId,
    events: [{ event, quest_id: questId, ...(listId ? { list_id: listId } : {}) }],
  };
}

/** Fire and forget: a lost event must never get in the person's way. */
export function sendEvent(
  apiUrl: string,
  clientId: string,
  event: AppEvent,
  questId: string,
  listId?: string | null,
): void {
  fetch(`${apiUrl}/v1/events`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(eventBody(clientId, event, questId, listId)),
  }).catch(() => {});
}
