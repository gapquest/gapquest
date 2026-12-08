/// <reference types="node" />
import assert from "node:assert/strict";
import { test } from "node:test";

import { isCode, isEmail, normaliseEmail, supabaseSettings } from "./auth.ts";

test("supabaseSettings needs both a URL and a key", () => {
  assert.equal(supabaseSettings(undefined, "k"), null);
  assert.equal(supabaseSettings("https://x.supabase.co", ""), null);
  assert.equal(supabaseSettings("not a url", "k"), null);
  assert.deepEqual(supabaseSettings(" https://x.supabase.co/ ", " pk "), {
    url: "https://x.supabase.co",
    key: "pk",
  });
});

test("email and code checks", () => {
  assert.equal(normaliseEmail("  Ana@Example.ORG "), "ana@example.org");
  assert.equal(isEmail("ana@example.org"), true);
  assert.equal(isEmail("ana@example"), false);
  assert.equal(isCode("123456"), true);
  assert.equal(isCode(" 12345678 "), true);
  assert.equal(isCode("12345"), false);
  assert.equal(isCode("12a456"), false);
});
