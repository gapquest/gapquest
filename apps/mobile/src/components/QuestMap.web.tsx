/** Web map using maplibre-gl. Same props as the native QuestMap. */
import "maplibre-gl/dist/maplibre-gl.css";

import * as maplibregl from "maplibre-gl";
import { useEffect, useRef, useState } from "react";
import { View } from "react-native";

import { MAP_STYLE_URL, questCirclePaint, questsToGeoJSON } from "../lib/geojson";
import type { QuestMapProps } from "./QuestMap.types";

// Metro cannot resolve MapLibre's worker next to its script, so it is served from
// public/ (copied there on npm install by scripts/copy-maplibre-worker.mjs).
maplibregl.setWorkerUrl("/maplibre-gl-worker.mjs");

export default function QuestMap({ quests, center, selectedId, onSelect }: QuestMapProps) {
  const container = useRef<HTMLDivElement | null>(null);
  const map = useRef<maplibregl.Map | null>(null);
  const [ready, setReady] = useState(false);
  const onSelectRef = useRef(onSelect);
  useEffect(() => {
    onSelectRef.current = onSelect;
  }, [onSelect]);

  useEffect(() => {
    if (!container.current) return;
    const m = new maplibregl.Map({
      container: container.current,
      style: MAP_STYLE_URL,
      center: [center.lon, center.lat],
      zoom: 9.5,
      attributionControl: { compact: true },
    });
    m.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
    m.on("load", () => {
      m.addSource("quests", { type: "geojson", data: questsToGeoJSON([], null) });
      m.addLayer({ id: "quest-dots", type: "circle", source: "quests", paint: questCirclePaint as never });
      m.on("click", "quest-dots", (e) => {
        const id = e.features?.[0]?.properties?.id;
        if (typeof id === "string") onSelectRef.current(id);
      });
      m.on("mouseenter", "quest-dots", () => (m.getCanvas().style.cursor = "pointer"));
      m.on("mouseleave", "quest-dots", () => (m.getCanvas().style.cursor = ""));
      setReady(true);
    });
    map.current = m;
    return () => m.remove();
    // The map is created once; later prop changes are applied below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!ready || !map.current) return;
    const src = map.current.getSource("quests") as maplibregl.GeoJSONSource | undefined;
    src?.setData(questsToGeoJSON(quests, selectedId));
  }, [ready, quests, selectedId]);

  useEffect(() => {
    const q = quests.find((x) => x.id === selectedId);
    if (q && map.current) map.current.easeTo({ center: [q.lon, q.lat], zoom: 12, duration: 600 });
  }, [selectedId, quests]);

  useEffect(() => {
    map.current?.jumpTo({ center: [center.lon, center.lat] });
  }, [center.lat, center.lon]);

  return (
    <View style={{ flex: 1 }}>
      <div ref={container} style={{ position: "absolute", inset: 0 }} />
    </View>
  );
}
