import type { LatLon } from "./types";

/** bbox is [west, south, east, north], as the API returns it. */
export type BBox = [number, number, number, number];

export function insideBBox(p: LatLon, [west, south, east, north]: BBox): boolean {
  return p.lon >= west && p.lon <= east && p.lat >= south && p.lat <= north;
}

/** True when the person is outside the region that has data and nothing is nearby,
 * so the app should show the demo location instead of an empty list. */
export function shouldUseDemoLocation(p: LatLon, bbox: BBox, questsFound: number): boolean {
  return questsFound === 0 && !insideBBox(p, bbox);
}
