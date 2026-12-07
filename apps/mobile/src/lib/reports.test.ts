/// <reference types="node" />
import assert from "node:assert/strict";
import { test } from "node:test";

import { makeClientId, MINUTE_OPTIONS, reportSummary } from "./reports.ts";

test("client id matches the API's pattern", () => {
  const id = makeClientId(1_700_000_000_000, () => 0.123456789);
  assert.match(id, /^[A-Za-z0-9_-]{8,64}$/);
});

test("reportSummary shows the belief change for a counted miss", () => {
  const base = { id: "x", on_site: true, distance_m: 120, counted: true, message: "Thanks." };
  assert.equal(
    reportSummary({ ...base, p_present_before: 0.42, p_present_after: 0.18 }),
    "Thanks. Chance it lives here: 42% → 18%.",
  );
  assert.equal(reportSummary({ ...base, counted: false, message: "Saved." }), "Saved.");
});

test("minute options are sensible", () => {
  assert.deepEqual([...MINUTE_OPTIONS], [5, 15, 30, 60]);
});
