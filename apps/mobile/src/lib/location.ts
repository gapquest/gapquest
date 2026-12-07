import * as Location from "expo-location";

import type { LatLon } from "./types";

/** Used when location is denied or unavailable: Princeton, in central New Jersey. */
export const FALLBACK: LatLon & { label: string } = {
  lat: 40.3573,
  lon: -74.6672,
  label: "Princeton, NJ (demo location)",
};

export async function getStartLocation(): Promise<LatLon & { label: string }> {
  try {
    const { status } = await Location.requestForegroundPermissionsAsync();
    if (status !== "granted") return FALLBACK;
    const pos = await Location.getCurrentPositionAsync({ accuracy: Location.Accuracy.Balanced });
    return { lat: pos.coords.latitude, lon: pos.coords.longitude, label: "Your location" };
  } catch {
    return FALLBACK;
  }
}
