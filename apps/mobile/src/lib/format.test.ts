/// <reference types="node" />
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  formatDistance,
  groupsOf,
  habitatLabel,
  holdersLabel,
  missesLabel,
  questTitle,
  whyLabel,
} from "./format.ts";

test("questTitle prefers the common name", () => {
  assert.equal(questTitle({ common_name: "Wood Frog", scientific_name: "Lithobates sylvaticus" }), "Wood Frog");
  assert.equal(questTitle({ common_name: null, scientific_name: "Lithobates sylvaticus" }), "Lithobates sylvaticus");
});

test("formatDistance", () => {
  assert.equal(formatDistance(0.42), "420 m");
  assert.equal(formatDistance(3.26), "3.3 km");
  assert.equal(formatDistance(14.6), "15 km");
});

test("whyLabel explains the top reason", () => {
  assert.equal(whyLabel({ why: "value", gap: 0.734, taxon_group: "Birds" }), "73% chance it's here, unrecorded");
  assert.equal(whyLabel({ why: "near", gap: 0.2, taxon_group: "Birds" }), "Close to you");
  assert.equal(
    whyLabel({ why: "value", gap: 0.3, taxon_group: "Birds", p_find: 0.184 }),
    "18% chance a visit records it; either answer helps",
  );
});

test("missesLabel", () => {
  assert.equal(missesLabel(0), null);
  assert.equal(missesLabel(1), "Searched once, not found yet");
  assert.equal(missesLabel(3), "Searched 3 times, not found yet");
});

test("groupsOf orders by frequency", () => {
  const qs = [{ taxon_group: "Plants" }, { taxon_group: "Birds" }, { taxon_group: "Plants" }];
  assert.deepEqual(groupsOf(qs), ["Plants", "Birds"]);
});

test("holdersLabel", () => {
  assert.equal(holdersLabel(undefined), null);
  assert.equal(holdersLabel(null), null);
  assert.equal(holdersLabel(0), null);
  assert.equal(holdersLabel(1), "1 other person is on this quest");
  assert.equal(holdersLabel(3), "3 others are on this quest");
});

test("habitatLabel shows a note and hides missing or empty ones", () => {
  const note = "Good habitat: mostly forest, like most places it has been recorded";
  assert.equal(habitatLabel(note), note);
  assert.equal(habitatLabel(null), null);
  assert.equal(habitatLabel(undefined), null);
  assert.equal(habitatLabel("  "), null);
});
