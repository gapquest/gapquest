/** "Found it" / "Searched, not found" for the selected quest. After a find, offers
 * to add a photo to iNaturalist. */
import { useState } from "react";
import { ActivityIndicator, Pressable, StyleSheet, Text, View } from "react-native";

import { API_URL } from "../lib/api";
import type { Where } from "../lib/inaturalist";
import { getCurrentLatLon } from "../lib/location";
import {
  MINUTE_OPTIONS,
  type ReportOutcome,
  reportSummary,
  sendReport,
} from "../lib/reports";
import { getConsent, reportId as idForReports } from "../lib/privacy";
import { takesPart } from "../lib/consent";
import type { Quest } from "../lib/types";
import { colors, radius } from "../theme";
import { InatUpload } from "./InatUpload";

interface Props {
  quest: Quest;
  /** Called after a report the API counted, so the list can refresh. */
  onCounted: () => void;
}

export function ReportPanel({ quest, onCounted }: Props) {
  const [outcome, setOutcome] = useState<ReportOutcome | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<string | null>(null);
  // After a find: the report to complete on iNaturalist, and where it was found.
  // The same id and choice go with the iNaturalist link, which the API checks.
  const [find, setFind] = useState<{
    reportId: string;
    where: Where | null;
    clientId: string;
    research: boolean;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const send = async (minutes: number) => {
    if (!outcome) return;
    setBusy(true);
    setError(null);
    try {
      const where = await getCurrentLatLon();
      const consent = getConsent();
      const clientId = idForReports(consent);
      const research = takesPart(consent);
      const r = await sendReport(
        API_URL,
        { quest_id: quest.id, outcome, minutes, client_id: clientId, research },
        where,
      );
      setResult(reportSummary(r));
      if (outcome === "found") {
        // A counted find removes the quest from the list, so refresh only once the
        // person is done with the iNaturalist step.
        setFind({ reportId: r.id, where, clientId, research });
      } else if (r.counted) onCounted();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  if (result) {
    return (
      <View>
        <Text style={styles.result}>{result}</Text>
        {find ? (
          <InatUpload
            quest={quest}
            reportId={find.reportId}
            clientId={find.clientId}
            research={find.research}
            where={find.where}
            onDone={() => {
              setFind(null);
              onCounted();
            }}
          />
        ) : null}
      </View>
    );
  }

  return (
    <View style={styles.box}>
      {!outcome ? (
        <View style={styles.row}>
          <Pressable
            accessibilityRole="button"
            onPress={() => setOutcome("found")}
            style={[styles.button, styles.found]}
          >
            <Text style={[styles.buttonText, { color: colors.bg }]}>Found it</Text>
          </Pressable>
          <Pressable
            accessibilityRole="button"
            onPress={() => setOutcome("not_found")}
            style={styles.button}
          >
            <Text style={styles.buttonText}>Searched, not found</Text>
          </Pressable>
        </View>
      ) : (
        <View>
          <Text style={styles.ask}>
            {outcome === "found" ? "How long did it take?" : "How long did you search?"}
          </Text>
          <View style={styles.row}>
            {MINUTE_OPTIONS.map((m) => (
              <Pressable
                key={m}
                accessibilityRole="button"
                accessibilityLabel={`${m} minutes`}
                disabled={busy}
                onPress={() => send(m)}
                style={styles.chip}
              >
                <Text style={styles.chipText}>{m === 60 ? "1 h+" : `${m} min`}</Text>
              </Pressable>
            ))}
            {busy ? <ActivityIndicator color={colors.lime} /> : null}
          </View>
          <Text style={styles.note}>
            Your position is checked to confirm you are at the quest, then discarded.
          </Text>
        </View>
      )}
      {error ? <Text style={styles.error}>{error}</Text> : null}
    </View>
  );
}

const styles = StyleSheet.create({
  box: { marginTop: 12, gap: 8 },
  row: { flexDirection: "row", flexWrap: "wrap", alignItems: "center", gap: 8 },
  button: {
    borderWidth: 1,
    borderColor: colors.border,
    borderRadius: radius.sm,
    paddingHorizontal: 12,
    paddingVertical: 8,
  },
  found: { backgroundColor: colors.lime, borderColor: colors.lime },
  buttonText: { color: colors.text, fontWeight: "700", fontSize: 14 },
  ask: { color: colors.text, fontSize: 14, marginBottom: 8 },
  chip: {
    borderWidth: 1,
    borderColor: colors.amber,
    borderRadius: 999,
    paddingHorizontal: 12,
    paddingVertical: 6,
  },
  chipText: { color: colors.amber, fontWeight: "600", fontSize: 13 },
  note: { color: colors.muted, fontSize: 12, marginTop: 8 },
  result: { color: colors.lime, fontSize: 14, marginTop: 12 },
  error: { color: colors.danger, fontSize: 13 },
});
