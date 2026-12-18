# App release: iOS and Android

How the GapQuest app goes from this repository to phones: first to a few testers
(internal testing), later to the App Store and Google Play. The web app is
deployed separately ([hosting.md](hosting.md)).

Nothing here has been built or submitted yet. The repository holds the
configuration; the accounts, the first build and every store step belong to the
owner (section 2).

App id on both platforms: **`com.getgapquest.app`** (iOS bundle identifier and
Android package). It cannot be changed once the app is in a store.

## 1. What is in the repository

| File | What it does |
| --- | --- |
| [`apps/mobile/app.json`](../apps/mobile/app.json) | App name, version (`0.1.0`), app id, first build numbers (`ios.buildNumber` `"1"`, `android.versionCode` `1`), icons, permission texts, iOS privacy manifest, export compliance (`usesNonExemptEncryption: false`). |
| [`apps/mobile/eas.json`](../apps/mobile/eas.json) | Build profiles for Expo's build service (EAS Build): `development`, `preview`, `production`, and a `production` submit profile for the Play internal track. |
| [`.github/workflows/eas-build.yml`](../.github/workflows/eas-build.yml) | Manual workflow **App build (EAS)**: starts a build on Expo's servers. It never runs on its own, and does nothing without the `EXPO_TOKEN` secret. It does not submit to any store. |

### Build profiles

| Profile | For | Android | iOS |
| --- | --- | --- | --- |
| `development` | Developers, with live reload | Debug APK | Debug build for registered devices |
| `preview` | Internal testers | Release **APK**, installed from a link | Ad hoc build for registered devices |
| `production` | TestFlight and the stores | App bundle (`.aab`) for Google Play | Store build for TestFlight and the App Store |

* `preview` and `production` set `EXPO_PUBLIC_API_URL=https://getgapquest.com`
  (the live API). The other public values (`EXPO_PUBLIC_SUPABASE_URL`,
  `EXPO_PUBLIC_SUPABASE_PUBLISHABLE_KEY`, `EXPO_PUBLIC_INATURALIST_CLIENT_ID`)
  are not in the repository; the owner adds them as EAS environment variables
  (section 3). Without them the app still works, but without sign-in and with a
  link to iNaturalist's upload page instead of the in-app upload.
* `development` needs `expo-dev-client`, which the app does not have yet. Before
  the first development build: `cd apps/mobile && npx expo install expo-dev-client`
  (in a pull request). Testers do not need this profile.
* **Versions.** `cli.appVersionSource` is `remote`: Expo's servers keep the build
  numbers and `production` raises them by one on every build. They start from the
  values in `app.json`; after that the values in `app.json` are ignored. The
  version people see (`version`, now `0.1.0`) is changed by hand in `app.json`
  before each store release.

## 2. Owner checklist

Only the owner does these. Prices and rules were checked on the official pages on
2026-12-18; check again before paying.

### Accounts and costs

- [ ] **Expo account** (free). Free plan: 15 Android and 15 iOS builds, low queue
      priority, 45-minute build limit; the cheapest paid plan is $19 a month
      ([expo.dev/pricing](https://expo.dev/pricing)). The free plan is enough.
- [ ] **Apple Developer Program**: 99 USD per membership year
      ([enroll](https://developer.apple.com/programs/enroll/)). Needed for
      TestFlight, ad hoc builds and the App Store. Needs an Apple Account with
      two-factor authentication.
      * As an **individual**: your legal name becomes the seller name shown in the
        App Store.
      * As an **organisation**: needs a legal entity (not a trade name), a
        **D-U-N-S number** from Dun & Bradstreet, an email on the organisation's
        domain and a working public website. Apple's enrolment page explains how
        to look up or request a D-U-N-S number.
      * Nonprofits, accredited schools and government bodies can ask for a fee
        waiver.
- [ ] **Google Play Console**: US$25 once
      ([sign up](https://support.google.com/googleplay/android-developer/answer/6112435)).
      Needs a government ID and a credit card in your legal name. A **personal**
      account must also verify an Android phone with the Play Console app and,
      for accounts made after 13 November 2023, run a **closed test with at least
      12 testers opted in for the last 14 days** before it can publish to
      production ([rules](https://support.google.com/googleplay/android-developer/answer/14151465)).
      An organisation account also needs a D-U-N-S number.

### One-time setup (section 3 has the commands)

- [ ] Link the app to an Expo project (`eas init`) and commit the change to
      `app.json` in a pull request.
- [ ] Add the EAS environment variables for `preview` and `production`.
- [ ] First build of each platform from your own computer, to create the signing
      keys on Expo's servers.
- [ ] Make an Expo access token and add it as the GitHub secret `EXPO_TOKEN`.
- [ ] In the iNaturalist application (once it exists, see
      [inaturalist.md](inaturalist.md)), keep the redirect address
      `gapquest://inaturalist`. It uses the app's scheme, not the app id, so the
      new app id changes nothing there.

### Before the public store release (not needed for internal testing)

- [ ] **Account deletion inside the app.** Both stores require it for apps where
      people can make an account. Apple: people must be able to *start* deleting
      their account in the app; asking them to send an email is not enough
      ([Apple](https://developer.apple.com/support/offering-account-deletion-in-your-app/)).
      Google: an in-app path *and* a web page where people can ask for deletion
      ([Google](https://support.google.com/googleplay/android-developer/answer/13327111)).
      Today the privacy page says "email us". This needs a code change (a
      "Delete my account" button that calls the API, which removes the Supabase
      user and their favourites) and a matching sentence on the privacy page.
- [ ] **Real artwork.** `icon.png`, `splash-icon.png` and the three
      `android-icon-*.png` files in `apps/mobile/assets/` are still Expo's
      template pictures (the Expo logo and a grid). They must be replaced with
      GapQuest's own icon before any store listing (section 8 lists the sizes).
- [ ] **Splash screen.** After the artwork exists, add it with
      `npx expo install expo-splash-screen` and the `expo-splash-screen` plugin
      in `app.json` (background `#0E1F17`, the app's dark green). Until then the
      phone shows a plain screen while the app starts.
- [ ] **iPad.** `ios.supportsTablet` is `true`, so the App Store also asks for
      iPad screenshots. Either make them, or set it to `false` to ship for iPhone
      only (iPhone apps still run on iPads in a phone-sized window).
- [ ] Fill in App Privacy (Apple) and Data safety (Google) with section 6.
- [ ] Store listings and screenshots (sections 7 and 8), content rating
      questionnaires, the privacy policy address `https://getgapquest.com/privacy`
      and a support address.
- [ ] Ethics review (IRB) if the pilot's results will be published, before
      people outside the team use the app ([privacy.md](privacy.md)).

## 3. One-time setup

Run these on your own computer, in `apps/mobile`, signed in to your Expo account.
EAS CLI runs with `npx eas-cli@latest`.

1. `npx eas-cli@latest login`, then `npx eas-cli@latest init`. This writes
   `extra.eas.projectId` (and `owner`) into `app.json`. Commit that in a pull
   request: the build workflow stops with a clear error until it is there.
2. On expo.dev, project **Environment variables**: add
   `EXPO_PUBLIC_SUPABASE_URL`, `EXPO_PUBLIC_SUPABASE_PUBLISHABLE_KEY` and, if
   there is one, `EXPO_PUBLIC_INATURALIST_CLIENT_ID`, for the `preview` and
   `production` environments, with the same values as the GitHub Actions
   variables of the same names. These are public values (they end up in the
   app), so plain-text visibility is fine. Never add a secret key or the database
   URL: everything `EXPO_PUBLIC_*` is readable inside the app.
3. First build of each platform, answering the questions about signing:
   `npx eas-cli@latest build --platform android --profile preview` and
   `npx eas-cli@latest build --platform ios --profile production`. Let Expo make
   and keep the Android upload key and the iOS certificates. After this, builds
   can run without questions, which the GitHub workflow needs.
4. expo.dev, **Account settings > Access tokens**: make a token and add it in
   GitHub (**Settings > Secrets and variables > Actions**) as `EXPO_TOKEN`.

After that, builds can be started from GitHub: **Actions > App build (EAS) > Run
workflow**, pick the platform and profile. The workflow starts the build and
ends; the build itself shows on expo.dev, with a download link or install QR code
when it is done.

## 4. Internal testing first

Test with a few people before anything goes to a store listing.

**Android, simplest:** build with `preview`. Expo gives a link to an `.apk`;
testers open it on their phone and allow installing from the browser. No Play
Console needed.

**Android through Google Play:** build with `production` (an `.aab`), then
`npx eas-cli@latest submit --platform android --profile production`. The
submit profile sends it to the **internal** testing track as a **draft**; you
release it to your testers in the Play Console. This needs the app created in
the Play Console first, and a Google service account key uploaded to Expo
([Expo's guide](https://docs.expo.dev/submit/android/)). A personal account then
needs the closed test (12 testers, 14 days) before going public.

**iOS, recommended: TestFlight.** Build with `production`, then
`npx eas-cli@latest submit --platform ios` (it asks for the App Store Connect
app the first time). Internal testers are up to 100 people on your App Store
Connect team, with no review. External testers (up to 10,000, by email or a
public link) need a short Beta App Review first
([TestFlight](https://developer.apple.com/testflight/)).

**iOS, ad hoc (`preview`):** only for devices registered first with
`npx eas-cli@latest device:create`, and each new device needs a new build. Up
to 100 iPhones a year. Simpler for one or two phones, TestFlight is better for
more.

What testers should check: location prompt and the quests near them, the map,
"Found it" and "Searched, not found", the iNaturalist photo upload (camera and
photo library), sign-in by emailed code, the privacy page and the study choice.

## 5. Permissions

What the app asks for, and why (from the code, December 2026):

| Permission | When it is asked | What it is used for | Text shown on iPhone |
| --- | --- | --- | --- |
| Location, while using the app (`expo-location`, [`location.ts`](../apps/mobile/src/lib/location.ts)) | At start, and when someone reports a search | Quests near the person; the distance to the quest kept with a report; the place of an iNaturalist observation. If refused, the app uses a demo place (Princeton, NJ). | "GapQuest uses your location while you use the app, to show nearby species that are missing from biodiversity records and to note how far you were from a quest when you report a search. Your position is not stored by GapQuest. If you add a find to iNaturalist, it goes with your photo to your iNaturalist account." |
| Camera (`expo-image-picker`, [`InatUpload.tsx`](../apps/mobile/src/components/InatUpload.tsx)) | Only when the person taps to take a photo of a find | The photo for their iNaturalist observation | "GapQuest uses the camera when you choose to photograph a species you found, to add the photo to your own iNaturalist account." |
| Photo library (same) | Only when the person chooses an existing photo | Same | "GapQuest lets you choose a photo of a species you found, to add it to your own iNaturalist account. Only the photo you choose is used." |

* No background location, no microphone (`microphonePermission: false`), no
  motion data (`motionUsagePermission: false`), no contacts, no notifications,
  no tracking.
* The libraries also put a few texts into the iPhone app that the app never
  shows, because it never asks for those things. Apple can flag an upload when
  a library could ask and the text is missing, so they are kept, and say what
  the app really does: "always" location ("GapQuest uses
  your location only while you use the app, to show nearby quests. It does not
  use your location in the background."), Face ID ("GapQuest does not use Face
  ID.") and a one-time request for precise location if someone chose
  approximate location ("GapQuest uses your precise location to check that you
  are at a quest when you report a search, and to place your iNaturalist
  observation.").
* Android has no permission texts; the app asks at the same moments.
  Permissions in the Android build: fine and coarse location, camera, internet,
  vibrate, and the older storage permissions (`READ_EXTERNAL_STORAGE`,
  `WRITE_EXTERNAL_STORAGE`) that the build template and `expo-image-picker` add
  for old Android versions. `SYSTEM_ALERT_WINDOW` (drawing over other apps) and
  `RECORD_AUDIO` are removed. Check the final list in the first `preview` APK
  (for example `aapt dump permissions <file>.apk`, from the Android build
  tools); block any that are not needed with `android.blockedPermissions` in
  `app.json`, then test the photo picker again on an older phone.

## 6. Privacy answers for the stores

From what the app and API actually send and keep (the code, the Supabase
migrations and [privacy.md](privacy.md)). Keep this section, `privacy.md`, the
in-app privacy page and the iOS privacy manifest in step: change all four when
what is recorded changes.

### What leaves the phone

| Data | Sent to | Kept? |
| --- | --- | --- |
| Position (latitude and longitude) | GapQuest API, with each quest request and report | No. Used for the request only; the server keeps no access log. |
| Distance to a quest (`distance_km` on impressions, `distance_m` on reports) | GapQuest API | Yes, in `quest_events` (study only) and `search_reports` (always). With the quest's place it shows roughly where the person was. |
| Random install id (`client_id`) | GapQuest API | Yes, with study data. People not in the study send a new id each launch with reports. |
| Quests shown, opened, started, skipped; study group | GapQuest API | Yes, only for people who agreed to take part in the study. |
| Search reports: found / not found, minutes searched, on-site check, iNaturalist observation number | GapQuest API | Yes. |
| Email address | Supabase Auth (sign-in code sent through Resend) | Yes, only if the person makes an account. Supabase Auth also keeps sign-in records. |
| Favourite species groups | Supabase, under the account | Yes, only with an account. |
| Photo of a find, exact position, date, species | iNaturalist, to the person's own account, when they choose to upload | Not by GapQuest. GapQuest keeps only the observation number. |

No advertising, no tracking, no data sold, no third-party analytics or crash
reporting in the app. All traffic is HTTPS.

### Apple: App Privacy (App Store Connect)

Apple counts data as "collected" when it is kept longer than needed to answer the
request ([definitions](https://developer.apple.com/app-store/app-privacy-details/)).
So the position sent with each request is not collected; the distance kept with
quests is. These answers are on the careful side: Apple treats data tied to a
device id as linked to the person, so the study data is marked "linked".

| Data type | Collected | Linked to the person | Tracking | Purposes |
| --- | --- | --- | --- | --- |
| Contact Info > Email Address | Yes (only with an account) | Yes | No | App Functionality |
| Identifiers > Device ID (the random install id) | Yes | Yes | No | App Functionality, Analytics |
| Location > Coarse Location (distance to a quest) | Yes | Yes | No | App Functionality, Analytics |
| Usage Data > Product Interaction (quests shown, opened, skipped) | Yes (study only) | Yes | No | Analytics |
| User Content > Other User Content (search reports, favourite groups) | Yes | Yes | No | App Functionality, Analytics |
| Location > Precise Location | No: used for the request, not kept | | | |
| Photos or Videos | No: the photo goes from the phone to the person's own iNaturalist account; GapQuest never receives it | | | |

"Analytics" here is the research study (which ranking helps science most).
"Does this app track?" **No.** These rows match `ios.privacyManifests` in
`app.json`.

The iOS privacy manifest also lists the "required reason" system APIs that the
app's libraries use (from their own `PrivacyInfo.xcprivacy` files: React Native,
`expo-constants`, `expo-file-system` and others): user defaults (`CA92.1`), file
times (`C617.1`, `0A2A.1`, `3B52.1`), system boot time (`35F9.1`) and disk space
(`E174.1`, `85F4.1`). Expo's guide says Apple does not always read the files of
libraries, so the app repeats them. If Apple emails about a missing reason after
an upload, add it in `app.json`.

### Google Play: Data safety

Google counts everything that leaves the phone as "collected", and lets you mark
data that is used for the request only as "processed ephemerally"
([Data safety](https://support.google.com/googleplay/android-developer/answer/10787469)).

| Category > type | Collected | Shared | Ephemeral | Required or optional | Purposes |
| --- | --- | --- | --- | --- | --- |
| Location > Precise location | Yes | No | Yes | Optional (the app works with a demo place) | App functionality |
| Location > Approximate location (distance to a quest) | Yes | No | No | Optional | App functionality, Analytics |
| Personal info > Email address | Yes | No | No | Optional (only for an account) | Account management |
| App activity > App interactions | Yes | No | No | Optional (study only) | Analytics |
| App activity > Other user-generated content (search reports, favourites) | Yes | No | No | Optional | App functionality, Analytics |
| Device or other IDs (the random install id) | Yes | No | No | Optional | App functionality, Analytics |
| Photos and videos | Yes (sent to iNaturalist when the person uploads) | No: sent by the person's own action to their own account, which Google exempts | No | Optional | App functionality |

* Fly.io, Supabase and Resend work for GapQuest (service providers), so sending
  data to them is not "sharing".
* Encrypted in transit: **Yes**.
* People can ask for their data to be deleted: **Yes** (today by email to the
  address on the privacy page; see the account deletion item in section 2).
* Target age: 13 and over (the privacy page says the app is not meant for
  children under 13). No ads.

## 7. Store listing draft

Check the length limits in each store's form when you paste.

**Name:** GapQuest

**Apple subtitle (30 characters):** Find what science is missing

**Google short description (80 characters):**
Photograph the species missing from biodiversity records near you.

**Description (both stores):**

> GapQuest shows you where your nature photos matter most.
>
> Biodiversity records have big gaps: some species are photographed again and
> again in a few popular places, while others nearby are hardly recorded at all.
> GapQuest looks at the public records on GBIF and suggests "quests": a species
> and a place near you where a new record would fill a real gap.
>
> * See quests near you on a map or in a list, with a short reason for each,
>   such as how likely the species is there but unrecorded.
> * Choose the species groups you like: birds, plants, fungi, insects and more.
> * Report "Found it" or "Searched, not found". Both help: a search with no find
>   is useful data too.
> * Add your photo to your own iNaturalist account. Once the community confirms
>   the species, iNaturalist shares it with GBIF, where scientists can use it.
>
> GapQuest starts with New Jersey, Massachusetts and Maryland.
>
> GapQuest is also a research project about which way of suggesting quests helps
> science most. Taking part in the study is your choice, and the app works fully
> either way. No ads, no tracking.
>
> Records come from GBIF.org and its publishers, including iNaturalist and eBird.

**Keywords (Apple, 100 characters):**
`biodiversity,citizen science,nature,species,wildlife,birds,plants,insects,iNaturalist,GBIF`

**Category:** Education (both stores); second category on Apple: Reference.

**Links:** website `https://getgapquest.com`, privacy policy
`https://getgapquest.com/privacy`, contact `privacy@getgapquest.com` (or a
support address the owner chooses).

**Notes for Apple's reviewer:** location is optional (the app falls back to a
demo place in New Jersey); sign-in is optional; the iNaturalist upload needs an
iNaturalist account, so describe how to test it or say it is optional.

## 8. Artwork and screenshots plan

Artwork the owner provides (nothing here is made up; the current files are Expo
template pictures):

| File | Size | Notes |
| --- | --- | --- |
| `assets/icon.png` | 1024 × 1024 PNG | iOS and default icon. Square, no transparency, no rounded corners. |
| `assets/android-icon-foreground.png` | 512 × 512 or larger PNG | The logo on a transparent background, inside the centre safe area. |
| `assets/android-icon-background.png` | Same size as the foreground | Or remove it and keep `backgroundColor` `#0E1F17`. |
| `assets/android-icon-monochrome.png` | Same size as the foreground | One colour, for Android 13+ themed icons (now 432 × 432, a different size from the foreground). |
| `assets/splash-icon.png` | 1024 × 1024 PNG, transparent background | Shown at about 200 points wide on `#0E1F17`. |
| Google Play icon | 512 × 512 PNG, up to 1 MB | Upload in the Play Console. |
| Google Play feature graphic | 1024 × 500, JPEG or PNG without transparency | Upload in the Play Console. |

Screenshots: 5 per platform, taken from a `preview` build on a real phone in New
Jersey (or with the demo place), in this order:

1. The map with quests near you (headline: "Quests where your photo fills a gap").
2. A quest card with its reason (`why`), for example "73% chance it's here, unrecorded".
3. Choosing favourite species groups.
4. "Found it" / "Searched, not found" report.
5. Adding the photo to iNaturalist.

Sizes ([Apple](https://developer.apple.com/help/app-store-connect/reference/app-information/screenshot-specifications),
[Google](https://support.google.com/googleplay/android-developer/answer/9866151)):

* **iPhone:** the size App Store Connect marks as required, for example
  1320 × 2868 (large iPhone with Dynamic Island) or 1206 × 2622 (medium). PNG or
  JPEG without transparency, 1 to 10 per size.
* **iPad** (only while `supportsTablet` is `true`): 2064 × 2752 or 2048 × 2732.
* **Google Play phone:** 2 to 8, portrait 9:16, each side between 320 and 3,840
  pixels, for example 1080 × 1920.

Show only real quests and real records; leave out anyone's email address or
install id.
