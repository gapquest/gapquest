// MapLibre finds its worker file next to its own script via import.meta.url, which
// Metro does not provide on web. Copy the worker into public/ so Expo serves it at
// /maplibre-gl-worker.mjs, and QuestMap.web.tsx points MapLibre there.
import { copyFileSync, mkdirSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

const require = createRequire(import.meta.url);
const dist = dirname(require.resolve("maplibre-gl/dist/maplibre-gl-worker.mjs"));
mkdirSync("public", { recursive: true });
copyFileSync(join(dist, "maplibre-gl-worker.mjs"), join("public", "maplibre-gl-worker.mjs"));
