/// <reference types="node" />
import assert from "node:assert/strict";
import { test } from "node:test";

import {
  CELL_ACCURACY_M,
  observationBody,
  observedOn,
  pickTaxon,
  SignedOut,
  uploadFind,
} from "./inaturalist.ts";

const quest = { lat: 40.1, lon: -74.2, scientific_name: "Fagus grandifolia", common_name: "American beech" };
const now = new Date(2026, 11, 7, 9, 5);

test("pickTaxon takes only an exact species match", () => {
  const results = [
    { id: 1, name: "Fagus", rank: "genus" },
    { id: 2, name: "Fagus sylvatica", rank: "species" },
    { id: 49202, name: "Fagus grandifolia", rank: "species" },
  ];
  assert.equal(pickTaxon(results, " fagus grandifolia ")?.id, 49202);
  assert.equal(pickTaxon(results, "Fagus orientalis"), null);
});

test("observation uses the person's position, else the quest cell", () => {
  const here = observationBody(quest, { id: 49202, name: "Fagus grandifolia", rank: "species" }, { lat: 40.1234567, lon: -74.2, accuracy: 8.4 }, now);
  assert.deepEqual(
    { ...here.observation, description: undefined },
    {
      taxon_id: 49202,
      species_guess: "Fagus grandifolia",
      latitude: 40.123457,
      longitude: -74.2,
      positional_accuracy: 8,
      observed_on_string: "2026-12-07 09:05",
      description: undefined,
    },
  );
  assert.match(here.observation.description, /GapQuest/);
  const cell = observationBody(quest, null, null, now).observation;
  assert.equal(cell.positional_accuracy, CELL_ACCURACY_M);
  assert.equal("taxon_id" in cell, false);
  assert.equal(observedOn(now), "2026-12-07 09:05");
});

function fakeFetch(calls: { url: string; init?: RequestInit }[], status: Record<string, number> = {}) {
  return (async (url: string | URL, init?: RequestInit) => {
    const u = String(url);
    calls.push({ url: u, init });
    const code = Object.entries(status).find(([k]) => u.includes(k))?.[1] ?? 200;
    const body = u.includes("api_token")
      ? { api_token: "jwt-1" }
      : u.includes("/taxa")
        ? { results: [{ id: 49202, name: "Fagus grandifolia", rank: "species" }] }
        : u.endsWith("/observations")
          ? { id: 777 }
          : {};
    return new Response(JSON.stringify(body), { status: code });
  }) as typeof fetch;
}

test("uploadFind signs in, creates the observation, adds the photo and links the report", async () => {
  const calls: { url: string; init?: RequestInit }[] = [];
  const steps: string[] = [];
  const id = await uploadFind({
    accessToken: "oauth-1",
    quest,
    photo: new Blob(["jpeg"], { type: "image/jpeg" }),
    where: null,
    apiUrl: "http://api.test",
    reportId: "r1",
    clientId: "gq-abc12345",
    now,
    fetchFn: fakeFetch(calls),
    step: (s) => steps.push(s),
  });
  assert.equal(id, 777);
  assert.equal(steps.length, 5);
  const [token, taxa, obs, photo, link] = calls;
  assert.equal((token.init?.headers as Record<string, string>).Authorization, "Bearer oauth-1");
  assert.match(taxa.url, /taxa\?q=Fagus\+grandifolia&rank=species/);
  assert.equal((obs.init?.headers as Record<string, string>).Authorization, "jwt-1");
  assert.equal(JSON.parse(String(obs.init?.body)).observation.taxon_id, 49202);
  const form = photo.init?.body as FormData;
  assert.equal(form.get("observation_photo[observation_id]"), "777");
  assert.ok(form.get("file"));
  assert.equal(link.url, "http://api.test/v1/reports/r1/observation");
  assert.deepEqual(JSON.parse(String(link.init?.body)), {
    client_id: "gq-abc12345",
    inat_observation_id: 777,
    research: true,
  });
});

test("an expired sign-in is reported as SignedOut", async () => {
  const run = uploadFind({
    accessToken: "old",
    quest,
    photo: new Blob(["x"]),
    where: null,
    apiUrl: "http://api.test",
    reportId: "r1",
    clientId: "gq-abc12345",
    fetchFn: fakeFetch([], { api_token: 401 }),
  });
  await assert.rejects(run, SignedOut);
});
