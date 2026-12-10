import { Stack, usePathname } from "expo-router";
import { StatusBar } from "expo-status-bar";

import { ConsentSheet } from "../components/ConsentSheet";
import { needsAsking } from "../lib/consent";
import { useConsent } from "../lib/privacy";
import { colors } from "../theme";

// Pages where the study question would get in the way: the privacy page itself
// (it has the same choice) and the iNaturalist sign-in popup.
const NO_CONSENT_SHEET = ["/privacy", "/inaturalist"];

export default function RootLayout() {
  const consent = useConsent();
  const path = usePathname();
  const ask = needsAsking(consent) && !NO_CONSENT_SHEET.includes(path);
  return (
    <>
      <StatusBar style="light" />
      <Stack screenOptions={{ headerShown: false, contentStyle: { backgroundColor: colors.bg } }} />
      {ask ? <ConsentSheet /> : null}
    </>
  );
}
