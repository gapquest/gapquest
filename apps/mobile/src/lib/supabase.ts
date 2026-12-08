/** Supabase client for iOS and Android (web: supabase.web.ts).
 * Follows the Expo guide (docs.expo.dev/guides/using-supabase): expo-sqlite's
 * localStorage keeps the session, and token refresh runs only while the app is in
 * the foreground. Null when EXPO_PUBLIC_SUPABASE_URL / _PUBLISHABLE_KEY are unset. */
import "expo-sqlite/localStorage/install";

import { createClient, type SupabaseClient } from "@supabase/supabase-js";
import { AppState } from "react-native";

import { supabaseSettings } from "./auth";

const settings = supabaseSettings(
  process.env.EXPO_PUBLIC_SUPABASE_URL,
  process.env.EXPO_PUBLIC_SUPABASE_PUBLISHABLE_KEY,
);

export const supabase: SupabaseClient | null = settings
  ? createClient(settings.url, settings.key, {
      auth: {
        storage: localStorage,
        autoRefreshToken: true,
        persistSession: true,
        detectSessionInUrl: false,
      },
    })
  : null;

if (supabase) {
  AppState.addEventListener("change", (state) => {
    if (state === "active") supabase.auth.startAutoRefresh();
    else supabase.auth.stopAutoRefresh();
  });
}
