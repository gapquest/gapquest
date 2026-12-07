/// <reference types="node" />
import assert from "node:assert/strict";
import { test } from "node:test";

import { insideBBox, shouldUseDemoLocation, type BBox } from "./region.ts";

const NJ: BBox = [-75.56, 38.93, -73.89, 41.36];

test("insideBBox", () => {
  assert.equal(insideBBox({ lat: 40.36, lon: -74.67 }, NJ), true); // Princeton
  assert.equal(insideBBox({ lat: 37.77, lon: -122.42 }, NJ), false); // San Francisco
});

test("demo location only when outside the region with nothing nearby", () => {
  const sf = { lat: 37.77, lon: -122.42 };
  const princeton = { lat: 40.36, lon: -74.67 };
  assert.equal(shouldUseDemoLocation(sf, NJ, 0), true);
  assert.equal(shouldUseDemoLocation(sf, NJ, 3), false);
  assert.equal(shouldUseDemoLocation(princeton, NJ, 0), false);
});
