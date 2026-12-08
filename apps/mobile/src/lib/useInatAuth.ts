/** Sign in to iNaturalist with OAuth (authorization code + PKCE, no client secret
 * in the app). The access token is saved on the device and does not expire;
 * signing out forgets it. */
import { exchangeCodeAsync, makeRedirectUri, ResponseType, useAuthRequest } from "expo-auth-session";
import * as WebBrowser from "expo-web-browser";
import { useCallback, useEffect, useState } from "react";

import { INAT, INAT_CLIENT_ID } from "./inaturalist";
import { clearInatToken, loadInatToken, saveInatToken } from "./inatToken";

// On the web the sign-in opens in a popup; this closes it when it lands back here.
WebBrowser.maybeCompleteAuthSession();

const discovery = { authorizationEndpoint: INAT.authorize, tokenEndpoint: INAT.token };

export function useInatAuth() {
  // gapquest://inaturalist on a phone; <this site>/inaturalist on the web.
  const redirectUri = makeRedirectUri({ scheme: "gapquest", path: "inaturalist" });
  const [request, response, promptAsync] = useAuthRequest(
    { clientId: INAT_CLIENT_ID, redirectUri, responseType: ResponseType.Code, usePKCE: true },
    discovery,
  );
  const [token, setToken] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadInatToken()
      .then(setToken)
      .catch(() => setToken(null));
  }, []);

  useEffect(() => {
    if (response?.type === "error") {
      setTimeout(() => setError(response.error?.message ?? "iNaturalist sign-in failed."), 0);
    }
    if (response?.type !== "success" || !request?.codeVerifier) return;
    exchangeCodeAsync(
      {
        clientId: INAT_CLIENT_ID,
        code: response.params.code,
        redirectUri,
        extraParams: { code_verifier: request.codeVerifier },
      },
      discovery,
    )
      .then(async (t) => {
        await saveInatToken(t.accessToken);
        setToken(t.accessToken);
        setError(null);
      })
      .catch((e: Error) => setError(`iNaturalist sign-in failed: ${e.message}`));
  }, [response, request, redirectUri]);

  const signIn = useCallback(() => {
    setError(null);
    return promptAsync();
  }, [promptAsync]);

  const signOut = useCallback(async () => {
    await clearInatToken();
    setToken(null);
  }, []);

  return { ready: !!request, token, error, signIn, signOut };
}
