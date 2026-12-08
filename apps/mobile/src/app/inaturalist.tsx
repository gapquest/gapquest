/** Where iNaturalist sends the person back after sign-in (the OAuth redirect).
 * On the web this page opens in the sign-in popup: it hands the result to the app
 * and closes. If someone opens it directly, it goes to the quest list. */
import { Redirect } from "expo-router";
import * as WebBrowser from "expo-web-browser";

const completed = WebBrowser.maybeCompleteAuthSession();

export default function INaturalistRedirect() {
  if (completed.type === "success") return null; // the popup is closing
  return <Redirect href="/" />;
}
