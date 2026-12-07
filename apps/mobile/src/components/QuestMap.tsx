/** Native (iOS/Android) map using MapLibre Native. Needs a development build,
 * not Expo Go: `npx expo run:ios` / `npx expo run:android`. Web uses QuestMap.web.tsx. */
import { Camera, GeoJSONSource, Layer, Map } from "@maplibre/maplibre-react-native";
import { useMemo } from "react";
import { StyleSheet } from "react-native";

import { MAP_STYLE_URL, questCirclePaint, questsToGeoJSON } from "../lib/geojson";
import type { QuestMapProps } from "./QuestMap.types";

export default function QuestMap({ quests, center, selectedId, onSelect }: QuestMapProps) {
  const data = useMemo(() => questsToGeoJSON(quests, selectedId), [quests, selectedId]);
  const selected = quests.find((q) => q.id === selectedId);

  return (
    <Map style={StyleSheet.absoluteFill} mapStyle={MAP_STYLE_URL} logo={false}>
      <Camera
        initialViewState={{ center: [center.lon, center.lat], zoom: 10 }}
        {...(selected ? { center: [selected.lon, selected.lat] as [number, number], zoom: 12, duration: 600 } : {})}
      />
      <GeoJSONSource
        id="quests"
        data={data}
        onPress={(e) => {
          const id = e.nativeEvent.features[0]?.properties?.id;
          if (typeof id === "string") onSelect(id);
        }}
      >
        <Layer id="quest-dots" type="circle" paint={questCirclePaint as never} />
      </GeoJSONSource>
    </Map>
  );
}
