/** After "found it": add a photo of the find to the person's own iNaturalist account.
 * Once the iNaturalist community confirms the species, iNaturalist shares the
 * observation with GBIF, which is what actually fills the data gap. */
import * as ImagePicker from "expo-image-picker";
import { useState } from "react";
import { ActivityIndicator, Linking, Platform, Pressable, StyleSheet, Text, View } from "react-native";

import { API_URL } from "../lib/api";
import {
  INAT,
  INAT_CLIENT_ID,
  observationUrl,
  type Photo,
  SignedOut,
  uploadFind,
  type Where,
} from "../lib/inaturalist";
import type { Quest } from "../lib/types";
import { useInatAuth } from "../lib/useInatAuth";
import { colors, radius } from "../theme";

interface Props {
  quest: Quest;
  reportId: string;
  /** The id and study choice the report was sent with. */
  clientId: string;
  research: boolean;
  /** Where the person was when they reported the find (sent only to iNaturalist). */
  where: Where | null;
  /** Called when the person is finished here (uploaded or skipped). */
  onDone: () => void;
}

function toPhoto(asset: ImagePicker.ImagePickerAsset): Photo {
  if (Platform.OS === "web" && asset.file) return asset.file;
  return { uri: asset.uri, name: asset.fileName ?? "find.jpg", type: asset.mimeType ?? "image/jpeg" };
}

export function InatUpload(props: Props) {
  const { onDone } = props;
  if (!INAT_CLIENT_ID) {
    // Not set up for this build: point to iNaturalist's own upload page.
    return (
      <View style={styles.box}>
        <Text style={styles.note}>
          Add your photo to iNaturalist: once the community confirms it, it fills this gap in GBIF.
        </Text>
        <View style={styles.row}>
          <Text style={styles.link} accessibilityRole="link" onPress={() => Linking.openURL(INAT.upload)}>
            Upload on iNaturalist →
          </Text>
          <Pressable accessibilityRole="button" onPress={onDone}>
            <Text style={styles.muted}>Done</Text>
          </Pressable>
        </View>
      </View>
    );
  }
  return <SignedInUpload {...props} />;
}

function SignedInUpload({ quest, reportId, clientId, research, where, onDone }: Props) {
  const auth = useInatAuth();
  const [step, setStep] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [uploaded, setUploaded] = useState<number | null>(null);

  const pick = async (camera: boolean) => {
    if (!auth.token) return;
    setError(null);
    try {
      if (camera) {
        const perm = await ImagePicker.requestCameraPermissionsAsync();
        if (!perm.granted) throw new Error("Camera access was not allowed.");
      }
      const options: ImagePicker.ImagePickerOptions = { mediaTypes: ["images"], quality: 0.8 };
      const result = camera
        ? await ImagePicker.launchCameraAsync(options)
        : await ImagePicker.launchImageLibraryAsync(options);
      if (result.canceled || !result.assets[0]) return;
      const id = await uploadFind({
        accessToken: auth.token,
        quest,
        photo: toPhoto(result.assets[0]),
        where,
        apiUrl: API_URL,
        reportId,
        clientId,
        research,
        step: setStep,
      });
      setUploaded(id);
    } catch (e) {
      if (e instanceof SignedOut) await auth.signOut();
      setError((e as Error).message);
    } finally {
      setStep(null);
    }
  };

  if (uploaded) {
    return (
      <View style={styles.box}>
        <Text style={styles.done}>
          Added to iNaturalist. It fills the gap once the community confirms the species.
        </Text>
        <View style={styles.row}>
          <Text
            style={styles.link}
            accessibilityRole="link"
            onPress={() => Linking.openURL(observationUrl(uploaded))}
          >
            See your observation →
          </Text>
          <Pressable accessibilityRole="button" onPress={onDone}>
            <Text style={styles.muted}>Done</Text>
          </Pressable>
        </View>
      </View>
    );
  }

  return (
    <View style={styles.box}>
      <Text style={styles.note}>
        Add a photo to iNaturalist. Once the community confirms the species, it fills this gap
        in GBIF. Your exact position goes only to iNaturalist.
      </Text>
      {step ? (
        <View style={styles.row}>
          <ActivityIndicator color={colors.lime} />
          <Text style={styles.note}>{step}</Text>
        </View>
      ) : !auth.token ? (
        <View style={styles.row}>
          <Pressable
            accessibilityRole="button"
            disabled={!auth.ready}
            onPress={auth.signIn}
            style={[styles.button, !auth.ready && styles.disabled]}
          >
            <Text style={styles.buttonText}>Sign in to iNaturalist</Text>
          </Pressable>
          <Pressable accessibilityRole="button" onPress={onDone}>
            <Text style={styles.muted}>Not now</Text>
          </Pressable>
        </View>
      ) : (
        <View style={styles.row}>
          {Platform.OS !== "web" ? (
            <Pressable accessibilityRole="button" onPress={() => pick(true)} style={styles.button}>
              <Text style={styles.buttonText}>Take photo</Text>
            </Pressable>
          ) : null}
          <Pressable
            accessibilityRole="button"
            onPress={() => pick(false)}
            style={Platform.OS === "web" ? styles.button : styles.outline}
          >
            <Text style={Platform.OS === "web" ? styles.buttonText : styles.outlineText}>
              Choose photo
            </Text>
          </Pressable>
          <Pressable accessibilityRole="button" onPress={onDone}>
            <Text style={styles.muted}>Not now</Text>
          </Pressable>
        </View>
      )}
      {error || auth.error ? <Text style={styles.error}>{error ?? auth.error}</Text> : null}
      {auth.token && !step ? (
        <Pressable accessibilityRole="button" onPress={auth.signOut}>
          <Text style={styles.muted}>Sign out of iNaturalist</Text>
        </Pressable>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  box: {
    marginTop: 10,
    padding: 12,
    gap: 8,
    borderRadius: radius.sm,
    borderWidth: 1,
    borderColor: colors.border,
  },
  row: { flexDirection: "row", flexWrap: "wrap", alignItems: "center", gap: 12 },
  note: { color: colors.muted, fontSize: 13 },
  done: { color: colors.lime, fontSize: 14 },
  button: {
    backgroundColor: colors.lime,
    borderRadius: radius.sm,
    paddingHorizontal: 12,
    paddingVertical: 8,
  },
  outline: {
    borderWidth: 1,
    borderColor: colors.lime,
    borderRadius: radius.sm,
    paddingHorizontal: 12,
    paddingVertical: 8,
  },
  disabled: { opacity: 0.4 },
  buttonText: { color: colors.bg, fontWeight: "700", fontSize: 14 },
  outlineText: { color: colors.lime, fontWeight: "700", fontSize: 14 },
  link: { color: colors.amber, fontWeight: "600", fontSize: 13 },
  muted: { color: colors.muted, fontSize: 13, textDecorationLine: "underline" },
  error: { color: colors.danger, fontSize: 13 },
});
