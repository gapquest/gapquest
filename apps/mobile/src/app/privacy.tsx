/** Privacy page (also at /privacy on the web): what GapQuest records, why, and the
 * person's choice about the study. Keep it in step with docs/privacy.md. */
import { Link } from "expo-router";
import type { ReactNode } from "react";
import { Linking, Pressable, ScrollView, StyleSheet, Text, View } from "react-native";
import { SafeAreaView } from "react-native-safe-area-context";

import { takesPart } from "../lib/consent";
import { chooseConsent, useConsent } from "../lib/privacy";
import { PRIVACY_EMAIL, PRIVACY_UPDATED } from "../lib/privacyInfo";
import { CLIENT_ID } from "../lib/session";
import { colors, radius } from "../theme";

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <View style={{ gap: 8 }}>
      <Text style={styles.h2}>{title}</Text>
      {children}
    </View>
  );
}

const P = ({ children }: { children: ReactNode }) => <Text style={styles.p}>{children}</Text>;

export default function PrivacyScreen() {
  const consent = useConsent();
  const inStudy = takesPart(consent);
  const email = () => Linking.openURL(`mailto:${PRIVACY_EMAIL}`);
  return (
    <SafeAreaView style={styles.root}>
      <ScrollView contentContainerStyle={styles.page}>
        <Link href="/" style={styles.back}>
          ← Back to quests
        </Link>
        <Text style={styles.h1}>Privacy</Text>
        <Text style={styles.muted}>Last updated {PRIVACY_UPDATED}</Text>

        <View style={styles.choice}>
          <Text style={styles.p}>
            {consent == null
              ? "You have not chosen yet whether to take part in the study."
              : inStudy
                ? "You are taking part in the study. Thank you."
                : "You are not taking part in the study. Nothing about how you use the app is recorded."}
          </Text>
          <Pressable
            accessibilityRole="button"
            onPress={() => chooseConsent(!inStudy)}
            style={[styles.button, !inStudy && styles.primary]}
          >
            <Text style={[styles.buttonText, !inStudy && { color: colors.bg }]}>
              {inStudy ? "Stop taking part" : "Take part in the study"}
            </Text>
          </Pressable>
          <Text style={styles.muted}>Your random id on this device: {CLIENT_ID}</Text>
        </View>

        <Section title="What GapQuest is">
          <P>
            GapQuest suggests places and species that are missing from biodiversity records, so that
            your observations fill real gaps. It is also a research project: we are testing which
            way of ranking quests helps science most, and plan to publish the results.
          </P>
        </Section>

        <Section title="If you take part in the study">
          <P>
            We record, under a random id made on your device: which quests the app showed you and
            in what order, what you did with them (opened, asked for directions, found it, searched
            but did not find it, added it to iNaturalist), and which test group you are in. Some
            people see quests in a slightly different order; that is the test.
          </P>
          <P>
            For each quest shown we also keep how far it was from you. Together with the quest’s
            place, this could show roughly where you were. We use it only to study how distance
            affects which quests people choose.
          </P>
        </Section>

        <Section title="Always, whether you take part or not">
          <P>
            Your location is sent to our server to find quests near you. It is used for that request
            and is not stored.
          </P>
          <P>
            When you report “found it” or “searched, not found”, we keep the quest, the outcome, how
            long you searched and your distance from the quest (not your position). These reports
            improve the quests for everyone and may be shared as open biodiversity data without any
            id. If you are not taking part, each report gets a new random id, so your reports
            cannot be linked to each other.
          </P>
        </Section>

        <Section title="Your account (optional)">
          <P>
            To save favourite species groups you can sign in with your email address. We send you a
            sign-in code by email. Your account is never linked to the study data.
          </P>
        </Section>

        <Section title="iNaturalist">
          <P>
            If you add a photo to iNaturalist, it goes straight from your device to your own
            iNaturalist account, under iNaturalist’s terms. We only keep the observation number, to
            follow whether it is confirmed. Please keep iNaturalist’s default licence on, so your
            records reach GBIF and scientists can use them.
          </P>
        </Section>

        <Section title="Who handles the data">
          <P>
            Fly.io runs our server and Supabase our database, both in the United States. Resend
            sends the sign-in emails. We do not sell data, show ads or use tracking cookies.
          </P>
        </Section>

        <Section title="How long we keep it">
          <P>
            Study data is kept until the study’s results are published, and for at most 3 years,
            then deleted or reduced to totals that cannot identify anyone.
          </P>
        </Section>

        <Section title="Your choices">
          <P>
            You can stop taking part at any time with the button above; nothing more is recorded
            from then on. To have your study data deleted, email us your random id (shown above). To
            delete your account, email us from its address.
          </P>
          <P>GapQuest is not meant for children under 13.</P>
          <P>
            Questions:{" "}
            <Text style={styles.link} onPress={email} accessibilityRole="link">
              {PRIVACY_EMAIL}
            </Text>
          </P>
        </Section>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.bg },
  page: { padding: 20, gap: 20, maxWidth: 720, width: "100%", alignSelf: "center" },
  back: { color: colors.lime, fontSize: 15, fontWeight: "600" },
  h1: { color: colors.text, fontSize: 28, fontWeight: "800" },
  h2: { color: colors.text, fontSize: 18, fontWeight: "700" },
  p: { color: colors.text, fontSize: 15, lineHeight: 22 },
  muted: { color: colors.muted, fontSize: 13 },
  link: { color: colors.lime, textDecorationLine: "underline" },
  choice: {
    backgroundColor: colors.surface,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    padding: 16,
    gap: 12,
  },
  button: {
    borderWidth: 1,
    borderColor: colors.border,
    borderRadius: radius.md,
    paddingVertical: 12,
    alignItems: "center",
  },
  primary: { backgroundColor: colors.lime, borderColor: colors.lime },
  buttonText: { color: colors.text, fontSize: 15, fontWeight: "700" },
});
