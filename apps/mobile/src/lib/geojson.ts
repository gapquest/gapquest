import type { Quest } from "./types";

/** Quests as a GeoJSON FeatureCollection, shared by the native and web maps. */
export function questsToGeoJSON(quests: Quest[], selectedId: string | null): GeoJSON.FeatureCollection {
  return {
    type: "FeatureCollection",
    features: quests.map((q) => ({
      type: "Feature",
      id: q.id,
      geometry: { type: "Point", coordinates: [q.lon, q.lat] },
      properties: { id: q.id, gap: q.gap, selected: q.id === selectedId },
    })),
  };
}

export const MAP_STYLE_URL =
  process.env.EXPO_PUBLIC_MAP_STYLE_URL ?? "https://tiles.openfreemap.org/styles/dark";

/** Circle paint shared by both renderers: bigger, brighter dots for bigger gaps. */
export const questCirclePaint = {
  "circle-radius": ["case", ["get", "selected"], 11, ["interpolate", ["linear"], ["get", "gap"], 0, 5, 1, 9]],
  "circle-color": ["case", ["get", "selected"], "#FFB547", "#C6F432"],
  "circle-opacity": ["interpolate", ["linear"], ["get", "gap"], 0, 0.55, 1, 0.95],
  "circle-stroke-width": ["case", ["get", "selected"], 3, 1],
  "circle-stroke-color": "#0B1A13",
} as const;
