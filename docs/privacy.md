# Privacy and the study consent

What GapQuest records, and how the app asks people whether they take part in the
pilot study. The page people read is in the app at `/privacy`
([`privacy.tsx`](../apps/mobile/src/app/privacy.tsx)); keep the two in step.

## The choice

On first launch the app asks one question
([`ConsentSheet.tsx`](../apps/mobile/src/components/ConsentSheet.tsx)): take part in
the study, or use GapQuest without taking part. Both answers leave the whole app
working. The answer is kept on the device with the version it was given for
([`consent.ts`](../apps/mobile/src/lib/consent.ts)). People can change it at any
time on the privacy page.

When what is recorded changes, raise `CONSENT_VERSION`: everyone is asked again,
and nothing is recorded until they answer.

## What is recorded

| Data | Taking part | Not taking part |
| --- | --- | --- |
| Quests shown (`impression`) with rank, ranker, the VOI model's belief and distance | Yes, under the install id | No: the app sends no id, the API logs nothing |
| `open`, `start`, `skip` | Yes | No: the app does not send them |
| Search reports (`found`, `not_found`, minutes, distance from the quest) | Yes, under the install id, plus an event | Yes (the app needs them), under an id for this launch only, and no event (`research: false`) |
| iNaturalist observation number | Yes, plus an `uploaded` event | Yes, no event |
| The person's position | Never stored: it is used for the request only, and the server keeps no access log | Same |
| Email address and favourites (only with an account) | Supabase Auth; never linked to events | Same |

The install id is random, made on the device and kept there
([`clientId.ts`](../apps/mobile/src/lib/clientId.ts)). People can read it on the
privacy page and email it to have their study data deleted:

```sql
delete from public.quest_events where client_id = '<id>';
delete from public.search_reports where client_id = '<id>';
```

## Keeping it true

* The distance kept with each impression, together with the quest's place, can
  show roughly where someone was. The page says so. Do not add the person's
  position to any table.
* The server runs with `--no-access-log` (see the Dockerfile), because request
  addresses carry the position.
* Study data is kept until the results are published, and for at most 3 years.
* Publishing results from people may need an ethics review (an IRB) first,
  depending on the venue and the researcher's institution. Check before the pilot.
* Contact address: `PRIVACY_EMAIL` in
  [`privacyInfo.ts`](../apps/mobile/src/lib/privacyInfo.ts).
