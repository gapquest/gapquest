/// <reference types="node" />
import assert from "node:assert/strict";
import { test } from "node:test";

import { cleanGroups, GROUP_CHOICES, toggleGroup } from "./preferences.ts";

test("cleanGroups keeps known groups once, in the offered order", () => {
  assert.deepEqual(cleanGroups(["Fungi", "Birds", "Dragons", "Birds", 3]), ["Birds", "Fungi"]);
  assert.deepEqual(cleanGroups(null), []);
});

test("toggleGroup adds and removes", () => {
  assert.deepEqual(toggleGroup([], "Plants"), ["Plants"]);
  assert.deepEqual(toggleGroup(["Plants"], "Birds"), ["Birds", "Plants"]);
  assert.deepEqual(toggleGroup(["Birds", "Plants"], "Birds"), ["Plants"]);
  assert.deepEqual(toggleGroup([], "Dragons"), []);
});

test("every group the job produces can be chosen", () => {
  // Mirrors TAXON_GROUPS / KINGDOM_GROUPS in jobs/src/gapquest_jobs/quests.py.
  for (const g of ["Birds", "Plants", "Fungi", "Insects", "Spiders and kin", "Mussels and clams"]) {
    assert.ok((GROUP_CHOICES as readonly string[]).includes(g), g);
  }
});
