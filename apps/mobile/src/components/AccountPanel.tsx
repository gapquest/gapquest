/** Sign in with an emailed code, then pick favourite species groups.
 * Favourites are saved to Supabase and raise matching quests in the ranking. */
import type { Session } from "@supabase/supabase-js";
import { useState } from "react";
import { ActivityIndicator, Pressable, StyleSheet, Text, TextInput, View } from "react-native";

import { isCode, isEmail, normaliseEmail } from "../lib/auth";
import { GROUP_CHOICES, saveFavourites, toggleGroup } from "../lib/preferences";
import { supabase } from "../lib/supabase";
import { colors, radius } from "../theme";

interface Props {
  session: Session | null;
  favourites: string[];
  onFavouritesChange: (groups: string[]) => void;
}

export function AccountPanel({ session, favourites, onFavouritesChange }: Props) {
  const [email, setEmail] = useState("");
  const [code, setCode] = useState("");
  const [sentTo, setSentTo] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!supabase) return null;
  const client = supabase;

  const run = async (work: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await work();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const sendCode = () =>
    run(async () => {
      const to = normaliseEmail(email);
      const { error: e } = await client.auth.signInWithOtp({
        email: to,
        options: { shouldCreateUser: true },
      });
      if (e) throw new Error(e.message);
      setSentTo(to);
    });

  const verify = () =>
    run(async () => {
      const { error: e } = await client.auth.verifyOtp({
        email: sentTo ?? "",
        token: code.trim(),
        type: "email",
      });
      if (e) throw new Error(e.message);
      setSentTo(null);
      setCode("");
    });

  const toggle = (group: string) => {
    if (!session) return;
    const next = toggleGroup(favourites, group);
    const before = favourites;
    onFavouritesChange(next); // show it at once; roll back if saving fails
    saveFavourites(client, session.user.id, next).catch((e: Error) => {
      onFavouritesChange(before);
      setError(e.message);
    });
  };

  if (session) {
    return (
      <View style={styles.box}>
        <Text style={styles.title}>Favourite groups</Text>
        <Text style={styles.note}>Quests for these come first. Saved to your account.</Text>
        <View style={styles.chips}>
          {GROUP_CHOICES.map((g) => {
            const on = favourites.includes(g);
            return (
              <Pressable
                key={g}
                accessibilityRole="checkbox"
                accessibilityState={{ checked: on }}
                onPress={() => toggle(g)}
                style={[styles.chip, on && styles.chipOn]}
              >
                <Text style={[styles.chipText, on && { color: colors.bg }]}>{g}</Text>
              </Pressable>
            );
          })}
        </View>
        {error ? <Text style={styles.error}>{error}</Text> : null}
        <View style={styles.row}>
          <Text style={[styles.note, { flex: 1 }]} numberOfLines={1}>
            Signed in as {session.user.email}
          </Text>
          <Pressable accessibilityRole="button" onPress={() => client.auth.signOut()}>
            <Text style={styles.link}>Sign out</Text>
          </Pressable>
        </View>
      </View>
    );
  }

  return (
    <View style={styles.box}>
      <Text style={styles.title}>{sentTo ? "Enter your code" : "Sign in"}</Text>
      <Text style={styles.note}>
        {sentTo
          ? `We emailed a code to ${sentTo}.`
          : "Save your favourite species groups. We email you a code; no password."}
      </Text>
      {sentTo ? (
        <TextInput
          value={code}
          onChangeText={setCode}
          placeholder="123456"
          placeholderTextColor={colors.muted}
          keyboardType="number-pad"
          autoComplete="one-time-code"
          textContentType="oneTimeCode"
          maxLength={10}
          style={styles.input}
          accessibilityLabel="Sign-in code"
        />
      ) : (
        <TextInput
          value={email}
          onChangeText={setEmail}
          placeholder="you@example.com"
          placeholderTextColor={colors.muted}
          keyboardType="email-address"
          autoCapitalize="none"
          autoComplete="email"
          textContentType="emailAddress"
          style={styles.input}
          accessibilityLabel="Email address"
        />
      )}
      {error ? <Text style={styles.error}>{error}</Text> : null}
      <View style={styles.row}>
        {busy ? (
          <ActivityIndicator color={colors.lime} />
        ) : (
          <Pressable
            accessibilityRole="button"
            disabled={sentTo ? !isCode(code) : !isEmail(email)}
            onPress={sentTo ? verify : sendCode}
            style={[styles.button, (sentTo ? !isCode(code) : !isEmail(email)) && styles.disabled]}
          >
            <Text style={styles.buttonText}>{sentTo ? "Sign in" : "Email me a code"}</Text>
          </Pressable>
        )}
        {sentTo && !busy ? (
          <Pressable accessibilityRole="button" onPress={() => setSentTo(null)}>
            <Text style={styles.link}>Use another email</Text>
          </Pressable>
        ) : null}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  box: {
    marginTop: 12,
    padding: 14,
    gap: 8,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.border,
    backgroundColor: colors.surface,
  },
  title: { color: colors.text, fontSize: 16, fontWeight: "700" },
  note: { color: colors.muted, fontSize: 13 },
  row: { flexDirection: "row", alignItems: "center", gap: 14, marginTop: 4 },
  input: {
    borderWidth: 1,
    borderColor: colors.border,
    borderRadius: radius.sm,
    paddingHorizontal: 12,
    paddingVertical: 10,
    color: colors.text,
    fontSize: 16,
  },
  button: {
    backgroundColor: colors.lime,
    borderRadius: radius.sm,
    paddingHorizontal: 14,
    paddingVertical: 9,
  },
  disabled: { opacity: 0.4 },
  buttonText: { color: colors.bg, fontWeight: "700" },
  link: { color: colors.amber, fontWeight: "600", fontSize: 13 },
  error: { color: colors.danger, fontSize: 13 },
  chips: { flexDirection: "row", flexWrap: "wrap", gap: 8 },
  chip: {
    borderWidth: 1,
    borderColor: colors.border,
    borderRadius: 999,
    paddingHorizontal: 12,
    paddingVertical: 6,
  },
  chipOn: { backgroundColor: colors.lime, borderColor: colors.lime },
  chipText: { color: colors.text, fontSize: 13, fontWeight: "600" },
});
