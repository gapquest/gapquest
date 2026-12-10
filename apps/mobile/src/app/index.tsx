/** Home screen: nearby data-gap quests on a map, with a ranked list below. */
import type { Session } from "@supabase/supabase-js";
import { Link } from "expo-router";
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

import { AccountPanel } from "../components/AccountPanel";
import QuestMap from "../components/QuestMap";
import { QuestCard } from "../components/QuestCard";
import { API_URL, fetchQuests } from "../lib/api";
import { sendEvent } from "../lib/events";
import { groupsOf } from "../lib/format";
import { FALLBACK, getStartLocation } from "../lib/location";
import { loadFavourites } from "../lib/preferences";
import { shouldUseDemoLocation } from "../lib/region";
import { usageId, useConsent } from "../lib/privacy";
import { supabase } from "../lib/supabase";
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
  const [session, setSession] = useState<Session | null>(null);
  // Favourites with the account they belong to, so signing out hides them at once.
  const [prefs, setPrefs] = useState<{ userId: string | null; groups: string[] }>({
    userId: null,
    groups: [],
  });
  const [showAccount, setShowAccount] = useState(false);
  // Usage is logged (under the install id) only for people taking part in the study.
  const consent = useConsent();
  const logId = usageId(consent);

  useEffect(() => {
    getStartLocation().then(setWhere);
  }, []);

  // Sign-in state (only when Supabase is configured).
  useEffect(() => {
    if (!supabase) return;
    supabase.auth.getSession().then(({ data }) => setSession(data.session));
    const { data } = supabase.auth.onAuthStateChange((_event, s) => setSession(s));
    return () => data.subscription.unsubscribe();
  }, []);

  // Favourite groups follow the account: loaded on sign-in, cleared on sign-out.
  const userId = session?.user.id ?? null;
  useEffect(() => {
    if (!supabase || !userId) return;
    let live = true;
    loadFavourites(supabase, userId).then(
      (groups) => live && setPrefs({ userId, groups }),
      () => live && setPrefs({ userId, groups: [] }),
    );
    return () => {
      live = false;
    };
  }, [userId]);
  const favourites = useMemo(
    () => (userId && prefs.userId === userId ? prefs.groups : []),
    [prefs, userId],
  );
  const setFavourites = (groups: string[]) => setPrefs({ userId, groups });
  const favouritesKey = favourites.join("|");

  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (!where) return;
    let live = true;
    fetchQuests(where, { groups: favourites, clientId: logId ?? undefined }).then(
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
    // favouritesKey stands for favourites (a new array on every change).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [where, attempt, favouritesKey, logId]);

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
    if (id !== selectedId && logId) sendEvent(API_URL, logId, "open", id, data?.list_id);
    setSelectedId(id);
    const index = quests.findIndex((q) => q.id === id);
    if (index >= 0) list.current?.scrollToIndex({ index, viewPosition: 0.1, animated: true });
  };

  const header = (
    <View style={styles.header}>
      <View style={styles.titleRow}>
        <Text style={styles.brand}>
          Gap<Text style={{ color: colors.lime }}>Quest</Text>
        </Text>
        {supabase ? (
          <Pressable
            accessibilityRole="button"
            onPress={() => setShowAccount((v) => !v)}
            style={[styles.filter, showAccount && styles.filterOn]}
          >
            <Text style={[styles.filterText, showAccount && { color: colors.bg }]}>
              {session ? `★ Favourites${favourites.length ? ` (${favourites.length})` : ""}` : "Sign in"}
            </Text>
          </Pressable>
        ) : null}
      </View>
      <Text style={styles.subtitle}>
        Species scientists are missing data on, near {where?.label ?? "you"}.
      </Text>
      {showAccount ? (
        <AccountPanel session={session} favourites={favourites} onFavouritesChange={setFavourites} />
      ) : null}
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
            {data.count} quests · data {data.generated_at.slice(0, 10)} · {data.source} ·{" "}
            <Link href="/privacy" style={{ color: colors.lime }}>
              Privacy
            </Link>
          </Text>
        ) : undefined
      }
      renderItem={({ item }) => (
        <QuestCard
          quest={item}
          selected={item.id === selectedId}
          onPress={() => select(item.id)}
          onReported={() => setAttempt((n) => n + 1)}
          onDirections={() => logId && sendEvent(API_URL, logId, "start", item.id, data?.list_id)}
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
  titleRow: { flexDirection: "row", alignItems: "center", justifyContent: "space-between" },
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
