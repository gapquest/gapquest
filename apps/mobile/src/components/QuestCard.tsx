import { Linking, Pressable, StyleSheet, Text, View } from "react-native";

import {
  directionsUrl,
  formatDistance,
  habitatLabel,
  holdersLabel,
  missesLabel,
  questTitle,
  whyLabel,
} from "../lib/format";
import type { Quest } from "../lib/types";
import { colors, radius } from "../theme";
import { ReportPanel } from "./ReportPanel";

interface Props {
  quest: Quest;
  selected: boolean;
  onPress: () => void;
  /** Called after a counted report, so the list can refresh. */
  onReported?: () => void;
  /** Called when the person asks for directions (logged as a "start" event). */
  onDirections?: () => void;
}

export function QuestCard({ quest, selected, onPress, onReported, onDirections }: Props) {
  const searched = missesLabel(quest.misses);
  const others = holdersLabel(quest.holders);
  const habitat = habitatLabel(quest.habitat_note);
  return (
    <Pressable
      onPress={onPress}
      accessibilityRole="button"
      accessibilityLabel={`${questTitle(quest)}, ${formatDistance(quest.distance_km)} away, ${quest.points} points`}
      style={[styles.card, selected && styles.selected]}
    >
      <View style={styles.row}>
        <View style={{ flex: 1 }}>
          <Text style={styles.title} numberOfLines={1}>
            {questTitle(quest)}
          </Text>
          {quest.common_name && quest.scientific_name ? (
            <Text style={styles.sci} numberOfLines={1}>
              {quest.scientific_name}
            </Text>
          ) : null}
        </View>
        <View style={styles.points}>
          <Text style={styles.pointsText}>+{quest.points}</Text>
        </View>
      </View>
      <View style={[styles.row, { marginTop: 10, gap: 8 }]}>
        <Text style={styles.chip}>{quest.taxon_group}</Text>
        <Text style={styles.meta}>{formatDistance(quest.distance_km)}</Text>
        <Text style={styles.dot}>·</Text>
        <Text style={[styles.meta, { flex: 1 }]} numberOfLines={1}>
          {whyLabel(quest)}
        </Text>
      </View>
      {habitat ? <Text style={styles.habitat}>{habitat}</Text> : null}
      {searched ? <Text style={styles.searched}>{searched}</Text> : null}
      {others ? <Text style={styles.searched}>{others}</Text> : null}
      {selected ? (
        <>
          <ReportPanel quest={quest} onCounted={() => onReported?.()} />
          <Text
            style={styles.link}
            accessibilityRole="link"
            onPress={() => {
              onDirections?.();
              Linking.openURL(directionsUrl(quest.lat, quest.lon));
            }}
          >
            Directions →
          </Text>
          <Text style={styles.link} onPress={() => Linking.openURL(quest.gbif_url)}>
            About this species on GBIF →
          </Text>
        </>
      ) : null}
    </Pressable>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.surface,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    padding: 14,
    marginBottom: 10,
  },
  selected: { borderColor: colors.amber, backgroundColor: colors.surfaceRaised },
  row: { flexDirection: "row", alignItems: "center" },
  title: { color: colors.text, fontSize: 17, fontWeight: "700" },
  sci: { color: colors.muted, fontSize: 13, fontStyle: "italic", marginTop: 2 },
  points: { backgroundColor: colors.lime, borderRadius: radius.sm, paddingHorizontal: 10, paddingVertical: 4 },
  pointsText: { color: colors.bg, fontWeight: "800", fontSize: 14 },
  chip: {
    color: colors.lime,
    borderColor: colors.border,
    borderWidth: 1,
    borderRadius: 999,
    paddingHorizontal: 8,
    paddingVertical: 2,
    fontSize: 12,
    overflow: "hidden",
  },
  meta: { color: colors.muted, fontSize: 13 },
  dot: { color: colors.muted },
  link: { color: colors.amber, marginTop: 10, fontSize: 13, fontWeight: "600" },
  searched: { color: colors.amber, fontSize: 12, marginTop: 8 },
  habitat: { color: colors.muted, fontSize: 12, marginTop: 8 },
});
