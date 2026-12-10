import assert from "node:assert/strict";
import { test } from "node:test";
import { type IdStorage, stableClientId } from "./clientId.ts";

function memory(
  start: string | null = null,
): IdStorage & { value: string | null } {
  return {
    value: start,
    get() {
      return this.value;
    },
    set(v: string) {
      this.value = v;
    },
  };
}

test("a new install gets an id that is saved and reused", () => {
  const store = memory();
  const first = stableClientId(store, () => "gq-first0001");
  assert.equal(first, "gq-first0001");
  assert.equal(store.value, "gq-first0001");
  assert.equal(
    stableClientId(store, () => "gq-other0002"),
    "gq-first0001",
  );
});

test("a damaged saved value is replaced", () => {
  const store = memory("bad id!");
  assert.equal(
    stableClientId(store, () => "gq-fresh0003"),
    "gq-fresh0003",
  );
  assert.equal(store.value, "gq-fresh0003");
});

test("storage that fails still gives an id", () => {
  const broken: IdStorage = {
    get() {
      throw new Error("no storage");
    },
    set() {
      throw new Error("no storage");
    },
  };
  assert.equal(
    stableClientId(broken, () => "gq-temp00004"),
    "gq-temp00004",
  );
  assert.equal(
    stableClientId(null, () => "gq-temp00005"),
    "gq-temp00005",
  );
});
