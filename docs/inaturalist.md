# Completing a quest through iNaturalist

A quest asks people to record a species where GBIF has no record of it. A "found it"
tap only fills the gap in GBIF itself once there is a record with evidence:
a photo, confirmed by other people. iNaturalist does exactly that. It shares
research-grade observations with GBIF, so GapQuest sends finds there.

## How it works

1. The person taps **Found it** on a quest. The API saves the report as usual
   ([search-reports.md](search-reports.md)).
2. The app offers to **add a photo to iNaturalist**. The first time, the person signs
   in to iNaturalist in a browser window and allows GapQuest to post for them.
3. The app, signed in as the person, talks to iNaturalist directly:
   * looks up the quest's species by its exact scientific name;
   * creates an observation with that species, the date and time, and where the
     person was (or the quest's 1 km square, with a 710 m accuracy, if the phone gave
     no position);
   * uploads the photo.
4. The app sends the new observation's id to the GapQuest API
   (`POST /v1/reports/{report_id}/observation`). The API links it to the report and
   logs an `uploaded` event, the strongest sign that a quest worked.
5. Each night, `gapquest-jobs inat-status` looks up the quality grade of every linked
   observation that is not yet research grade:

   | Grade | Meaning |
   | --- | --- |
   | `needs_id` | Waiting for the community to agree on the species |
   | `research` | Confirmed. iNaturalist shares it with GBIF: the gap is filled |
   | `casual` | Missing a photo, date or location, or marked as captive |

   A find that is on iNaturalist is left out of GapQuest's own Darwin Core export,
   so it does not reach GBIF twice.

## Privacy

* The person's iNaturalist sign-in stays on their device (the phone's secure storage,
  or the browser's local storage on the web). It goes only to iNaturalist, never to
  the GapQuest API.
* Their exact position goes only to iNaturalist, as part of their own observation.
  GapQuest still keeps only the distance from the quest.
* The API receives only the observation id, and accepts it only from the same app
  session (the random `client_id`) that sent the report.
* The observation is the person's own, under their iNaturalist licence choice.
  iNaturalist hides the exact location of threatened species by itself.

## Set it up

The app needs an iNaturalist application id. Without one, it links to iNaturalist's
own upload page instead.

1. Sign in at [inaturalist.org](https://www.inaturalist.org), then open
   [inaturalist.org/oauth/applications/new](https://www.inaturalist.org/oauth/applications/new).
   iNaturalist may ask for an account with some history before it lets you
   create an application.
2. Fill in:
   * **Name**: GapQuest (or your fork's name);
   * **Confidential**: leave it **unticked**. The app is a public client: it cannot
     keep a secret, so it signs in with PKCE instead of a client secret;
   * **Redirect URI**, one per line:
     ```
     gapquest://inaturalist
     http://localhost:8081/inaturalist
     ```
     Add your web app's address too (for example `https://<your-site>/inaturalist`).
3. Put the application id in `apps/mobile/.env`:
   ```
   EXPO_PUBLIC_INATURALIST_CLIENT_ID=<application id>
   ```
   The id is public: it names the app, not a person. Never put the application's
   secret in the app.
4. On a phone, use a development build (`npx expo run:ios` or `npx expo run:android`).
   Expo Go cannot return to the `gapquest://` address after sign-in. The web app
   works with `npm run web`.

## Not done yet

* The species is taken from the quest. Checking that the photo shows it (BioCLIP,
  [system-design.md](system-design.md)) comes later; until then, the iNaturalist
  community's identifications are the check.
* The nightly job records the grade but does not yet check that the confirmed
  species and place match the quest.
