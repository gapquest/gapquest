/** Supabase client for the web build: the browser's own localStorage keeps the
 * session. Sign-in uses an emailed code, so there is no session in the URL. */
import { createClient, type SupabaseClient } from "@supabase/supabase-js";

import { supabaseSettings } from "./auth";

const settings = supabaseSettings(
  process.env.EXPO_PUBLIC_SUPABASE_URL,
  process.env.EXPO_PUBLIC_SUPABASE_PUBLISHABLE_KEY,
);

export const supabase: SupabaseClient | null = settings
  ? createClient(settings.url, settings.key, {
      auth: {
        storage: typeof window === "undefined" ? undefined : window.localStorage,
        autoRefreshToken: true,
        persistSession: true,
        detectSessionInUrl: false,
      },
    })
  : null;
