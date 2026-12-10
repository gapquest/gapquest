import assert from "node:assert/strict";
import { test } from "node:test";
import { CONSENT_VERSION, makeConsent, needsAsking, parseConsent, takesPart } from "./consent.ts";

test("a saved choice round-trips", () => {
  const c = makeConsent(true, new Date("2026-12-10T12:00:00Z"));
  assert.deepEqual(parseConsent(JSON.stringify(c)), {
    version: CONSENT_VERSION,
    research: true,
    at: "2026-12-10T12:00:00.000Z",
  });
});

test("missing or damaged choices are asked again and record nothing", () => {
  for (const raw of [null, "", "{", '{"version":1}', '{"version":"1","research":true,"at":"x"}']) {
    const c = parseConsent(raw);
    assert.equal(c, null);
    assert.equal(needsAsking(c), true);
    assert.equal(takesPart(c), false);
  }
});

test("only a yes to the current version takes part", () => {
  assert.equal(takesPart(makeConsent(true)), true);
  assert.equal(takesPart(makeConsent(false)), false);
  assert.equal(needsAsking(makeConsent(false)), false);
  const old = { ...makeConsent(true), version: CONSENT_VERSION - 1 };
  assert.equal(needsAsking(old), true);
  assert.equal(takesPart(old), false);
});
