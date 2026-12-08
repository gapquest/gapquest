/** Home screen: nearby data-gap quests on a map, with a ranked list below. */
import { useEffect, useMemo, useRef, useState } from "react";
import {
  ActivityIndicator,
  FlatList,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  useWindowDimensions,
  View,
} from "react-native";
import { SafeAreaView } from "react-native-safe-area-context";

import QuestMap from "../components/QuestMap";
import { QuestCard } from "../components/QuestCard";
import { API_URL, fetchQuests } from "../lib/api";
import { groupsOf } from "../lib/format";
import { FALLBACK, getStartLocation } from "../lib/location";
import { shouldUseDemoLocation } from "../lib/region";
import type { QuestList } from "../lib/types";
import { colors, radius } from "../theme";

type Where = typeof FALLBACK;

export default function QuestsScreen() {
  const { width, height } = useWindowDimensions();
  const wide = width >= 900;
  const [where, setWhere] = useState<Where | null>(null);
  const [data, setData] = useState<QuestList | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [group, setGroup] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const list = useRef<FlatList>(null);

  useEffect(() => {
    getStartLocation().then(setWhere);
  }, []);

  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (!where) return;
    let live = true;
    fetchQuests(where).then(
      (d) => {
        if (!live) return;
        // Outside the region with data and nothing nearby: show the demo area instead
        // of an empty list.
        if (where !== FALLBACK && shouldUseDemoLocation(where, d.region.bbox, d.quests.length)) {
          setWhere({
            ...FALLBACK,
            label: `${FALLBACK.label}; no quests near you yet (nearest region: ${d.region.name})`,
          });
          return;
        }
        setData(d);
      },
      (e: Error) => live && setError(`Couldn't reach the GapQuest API at ${API_URL}. ${e.message}`),
    );
    return () => {
      live = false;
    };
  }, [where, attempt]);

  const retry = () => {
    setError(null);
    setAttempt((n) => n + 1);
  };

  const quests = useMemo(
    () => (data?.quests ?? []).filter((q) => !group || q.taxon_group === group),
    [data, group],
  );
  const groups = useMemo(() => groupsOf(data?.quests ?? []), [data]);

  const select = (id: string) => {
    setSelectedId(id);
    const index = quests.findIndex((q) => q.id === id);
    if (index >= 0) list.current?.scrollToIndex({ index, viewPosition: 0.1, animated: true });
  };

  const header = (
    <View style={styles.header}>
      <Text style={styles.brand}>
        Gap<Text style={{ color: colors.lime }}>Quest</Text>
      </Text>
      <Text style={styles.subtitle}>
        Species scientists are missing data on, near {where?.label ?? "you"}.
      </Text>
      <ScrollView horizontal showsHorizontalScrollIndicator={false} style={{ marginTop: 12 }}>
        {[null, ...groups].map((g) => (
          <Pressable
            key={g ?? "all"}
            onPress={() => setGroup(g)}
            style={[styles.filter, group === g && styles.filterOn]}
          >
            <Text style={[styles.filterText, group === g && { color: colors.bg }]}>{g ?? "All"}</Text>
          </Pressable>
        ))}
      </ScrollView>
    </View>
  );

  const body = !where || (!data && !error) ? (
    <ActivityIndicator color={colors.lime} style={{ marginTop: 40 }} />
  ) : error ? (
    <View style={styles.error}>
      <Text style={styles.errorText}>{error}</Text>
      <Pressable onPress={retry} style={[styles.filter, styles.filterOn, { alignSelf: "flex-start" }]}>
        <Text style={[styles.filterText, { color: colors.bg }]}>Try again</Text>
      </Pressable>
    </View>
  ) : (
    <FlatList
      ref={list}
      data={quests}
      keyExtractor={(q) => q.id}
      contentContainerStyle={{ padding: 16, paddingTop: 4 }}
      onScrollToIndexFailed={() => {}}
      ListEmptyComponent={<Text style={styles.subtitle}>No quests within 25 km yet.</Text>}
      ListFooterComponent={
        data ? (
          <Text style={styles.footer}>
            {data.count} quests · data {data.generated_at.slice(0, 10)} · {data.source}
          </Text>
        ) : undefined
      }
      renderItem={({ item }) => (
        <QuestCard
          quest={item}
          selected={item.id === selectedId}
          onPress={() => select(item.id)}
          onReported={() => setAttempt((n) => n + 1)}
        />
      )}
    />
  );

  const map = where ? (
    <QuestMap quests={quests} center={where} selectedId={selectedId} onSelect={select} />
  ) : null;

  if (wide) {
    return (
      <View style={[styles.root, { flexDirection: "row" }]}>
        <SafeAreaView style={{ width: 420, borderRightWidth: 1, borderColor: colors.border }}>
          {header}
          {body}
        </SafeAreaView>
        <View style={{ flex: 1 }}>{map}</View>
      </View>
    );
  }
  return (
    <SafeAreaView style={styles.root} edges={["top"]}>
      {header}
      <View style={[styles.mapBox, { height: Math.round(height * 0.36) }]}>{map}</View>
      {body}
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.bg },
  header: { paddingHorizontal: 16, paddingTop: 12, paddingBottom: 12 },
  brand: { color: colors.text, fontSize: 28, fontWeight: "800", letterSpacing: -0.5 },
  subtitle: { color: colors.muted, fontSize: 14, marginTop: 4 },
  filter: {
    borderWidth: 1,
    borderColor: colors.border,
    borderRadius: 999,
    paddingHorizontal: 12,
    paddingVertical: 6,
    marginRight: 8,
  },
  filterOn: { backgroundColor: colors.lime, borderColor: colors.lime },
  filterText: { color: colors.text, fontSize: 13, fontWeight: "600" },
  mapBox: {
    marginHorizontal: 16,
    marginBottom: 12,
    borderRadius: radius.lg,
    overflow: "hidden",
    borderWidth: 1,
    borderColor: colors.border,
  },
  error: { padding: 16, gap: 12 },
  errorText: { color: colors.danger, fontSize: 14 },
  footer: { color: colors.muted, fontSize: 12, textAlign: "center", marginTop: 8, marginBottom: 24 },
});
