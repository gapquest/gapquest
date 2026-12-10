/** First-launch question: take part in the GapQuest study or not. Shown again when
 * CONSENT_VERSION is raised. Either answer leaves the whole app working. */
import { Link } from "expo-router";
import { Modal, Pressable, ScrollView, StyleSheet, Text, View } from "react-native";

import { chooseConsent } from "../lib/privacy";
import { colors, radius } from "../theme";

export function ConsentSheet() {
  return (
    <Modal transparent animationType="fade" onRequestClose={() => {}}>
      <View style={styles.backdrop}>
        <View style={styles.sheet}>
          <ScrollView contentContainerStyle={{ gap: 12 }}>
            <Text style={styles.title}>Help us test GapQuest</Text>
            <Text style={styles.body}>
              GapQuest is a research project. We are testing which way of ranking quests helps
              science most. If you take part, we record which quests the app showed you and what you
              did with them: opened, asked for directions, found or not found.
            </Text>
            <Text style={styles.body}>
              We use a random id made on this device. We do not record your name, your email or your
              location, and your account (if you make one) is never linked to this data. Some people
              see quests in a slightly different order; that is the test.
            </Text>
            <Text style={styles.body}>
              If you add photos to iNaturalist, please keep its default licence on, so your records
              reach GBIF and scientists can use them.
            </Text>
            <Text style={styles.body}>
              You can change your mind at any time on the privacy page.{" "}
              <Link href="/privacy" style={styles.link}>
                Read what we record
              </Link>
            </Text>
          </ScrollView>
          <Pressable
            accessibilityRole="button"
            onPress={() => chooseConsent(true)}
            style={[styles.button, styles.primary]}
          >
            <Text style={[styles.buttonText, { color: colors.bg }]}>Take part</Text>
          </Pressable>
          <Pressable accessibilityRole="button" onPress={() => chooseConsent(false)} style={styles.button}>
            <Text style={styles.buttonText}>Use GapQuest without taking part</Text>
          </Pressable>
        </View>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    backgroundColor: "rgba(0,0,0,0.6)",
    justifyContent: "center",
    alignItems: "center",
    padding: 16,
  },
  sheet: {
    width: "100%",
    maxWidth: 480,
    maxHeight: "90%",
    backgroundColor: colors.surface,
    borderRadius: radius.lg,
    borderWidth: 1,
    borderColor: colors.border,
    padding: 20,
    gap: 10,
  },
  title: { color: colors.text, fontSize: 22, fontWeight: "800" },
  body: { color: colors.text, fontSize: 15, lineHeight: 22 },
  link: { color: colors.lime, textDecorationLine: "underline" },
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
