/// <reference types="node" />
import assert from "node:assert/strict";
import { test } from "node:test";

import { eventBody } from "./events.ts";
import { directionsUrl } from "./format.ts";

test("eventBody carries the list id only when there is one", () => {
  assert.deepEqual(eventBody("gq-abc12345", "open", "us-nj:1:2:3", "L1"), {
    client_id: "gq-abc12345",
    events: [{ event: "open", quest_id: "us-nj:1:2:3", list_id: "L1" }],
  });
  assert.deepEqual(eventBody("gq-abc12345", "start", "us-nj:1:2:3", null).events, [
    { event: "start", quest_id: "us-nj:1:2:3" },
  ]);
});

test("directionsUrl points at the quest", () => {
  assert.equal(
    directionsUrl(40.123456, -74.5),
    "https://www.google.com/maps/dir/?api=1&destination=40.12346,-74.50000",
  );
});
