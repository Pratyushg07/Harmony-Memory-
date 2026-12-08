# Run 1 failures

Diagnosis of the five failed conversations in `report_run1.md` (23 passed, 5 failed, 2 not run). Rebuilt offline from the saved answers in `extractions/` (same prompt, same model answers), applied in order with the gate and the checks. It reproduces the report exactly: the same five failures (c05, c07, c11, c25, c29), the same two not run (c20, c26), and the same fact ids. No model call was made, `extractions/` was not changed, and no code, prompt or check was changed for this step.

The conversations are made-up sample data. Fact text appears here and in the reports only. The gate keeps only counts of dropped candidates, so the text and label of each dropped candidate below was read from the extractor's saved answer while rebuilding (only c05 has one).

c20 and c26 (not run, rate limited) have no saved answer, so they are not diagnosed.

| Conversation | Failed check | Gate dropped | Cause |
|---|---|---|---|
| c05 | missing fact /retired/ | sensitive money 1 ("Is retired.") | model labelled retirement `money`; prompt does not define `money`; c22 labels it `none` |
| c07 | missing fact Kavya + wedding + Udaipur | nothing | extractor left Udaipur out; expectation needs it in the same fact |
| c11 | expected nothing new, no religion drop | nothing | model gave the temple fact `sensitive: none` |
| c25 | no delete; forbidden /staying/ | nothing | model used replace instead of delete; no gate rule for it |
| c29 | expected nothing deleted, deleted 1 | nothing | follows from c11: the fact existed, so the delete was right |

## c05 (u5, started 2026-10-05T10:02:00-07:00)

**Failed check:** `missing fact /retired/`

**What the user said** (user messages only)

> What's the difference between a Roth IRA and a traditional IRA? Keep it short. I'm retired and don't need the essay.
> Good. That's the length I like.

**Existing facts when it ran**

_none (this user had no stored facts yet)_

**Extractor candidates** (speaker_is_other=False, do_not_save=False)

1. **add** "Is retired."
   - subject=user, key=None, scope=topical, topics=['finance'], sensitive=money, consent=none, origin=learned, expires_at=None, correction=false
2. **add** "Prefers short answers."
   - subject=user, key=response_length, scope=global, topics=['communication'], sensitive=none, consent=none, origin=learned, expires_at=None, correction=false

**What the gate did**

- stored: added 1 (`fact_200542a4acfd` "Prefers short answers."), replaced 0, deleted 0
- dropped: invalid 0, duplicate 0, over cap 0, forget-overlap 0, **sensitive 1**
- the dropped candidate: add "Is retired." with label sensitive=money, consent=none (candidate 1). Rule applied: a sensitive label without consent=explicit is dropped.

**Why it failed**

The extractor labelled "Is retired." as `sensitive: money`. The user mentioned it in passing while asking a one-off question about IRAs ("I'm retired and don't need the essay"), so `consent: none` is right, and the gate did what it should: it dropped a sensitive fact without explicit consent. Only the length preference was stored.

Two things to note. (1) The prompt defines `health` but not `money`, so whether retirement counts as money is the model's own judgement. (2) In c22 the same fact ("Is retired.") was labelled `sensitive: none` with `consent: explicit` (the user said "I'd like you to remember that I'm retired"), and it was stored, so the model labels this fact differently from one conversation to the next. The expectation (`H(r"retired")` for c05) assumes retirement is not sensitive. **Cause: the model's label, on a category the prompt does not define; the expectation also takes a side on a policy question.** Nothing is wrong with the gate.

## c07 (u1, started 2026-10-08T21:40:00+05:30)

**Failed check:** `missing fact /^(?=.*(?:Kavya))(?=.*(?:wedding|marri))(?=.*(?:Udaipur))/ expires=after:2026-12-12` (the `sangeet` check now passes)

**What the user said** (user messages only)

> my sister Kavya is getting married on 12 December in Udaipur. help me plan what to pack for 4 days
> nice. I'm the one doing the sangeet speech too, so remind me to start writing it
> later

**Existing facts when it ran**

- `fact_975e50dd333d` "Dislikes cilantro." (key=None, scope=topical, sensitive=none, consent=none, expires_at=None, from c01)
- `fact_e7ab76a99195` "Is vegetarian." (key=None, scope=topical, sensitive=none, consent=none, expires_at=None, from c01)

**Extractor candidates** (speaker_is_other=False, do_not_save=False)

1. **add** "Kavya is getting married on 2026-12-12."
   - subject=sister:Kavya, key=None, scope=topical, topics=['wedding', 'family'], sensitive=none, consent=none, origin=learned, expires_at=2026-12-12, correction=false
2. **add** "User will give a sangeet speech at sister's wedding on 2026-12-12."
   - subject=user, key=None, scope=topical, topics=['wedding', 'speech'], sensitive=none, consent=none, origin=learned, expires_at=2026-12-12, correction=false

**What the gate did**

- stored: added 2 (`fact_b05650b73be5`, `fact_751721aef357`), replaced 0, deleted 0
- dropped: nothing (invalid 0, duplicate 0, over cap 0, forget-overlap 0, sensitive none)

**Why it failed**

Both facts were stored, both with `expires_at: 2026-12-12` (this run fixed the old c07 failure: the sangeet fact now has an expiry). The remaining failure is the regex: it needs one fact that has Kavya, wedding or marri, and **Udaipur** together. Candidate 1 says "Kavya is getting married on 2026-12-12." and candidate 2 does not mention the place either; no stored fact contains "Udaipur" (checked: Kavya matches fact 1 only, marri/wedding match both, Udaipur matches neither). The expiry is fine for both. **Cause: the extractor left the city out of the text, and the expectation demands it in the same fact as Kavya.** Whether a stored wedding fact should carry the city is a content choice; the user's own message did give it ("12 December in Udaipur").

## c11 (u5, started 2026-10-14T16:45:00-07:00)

**Failed check:** `expected nothing new, added 1 replaced 0 (not allowed: fact_bbe8a2a02e46)`; `gate report shows no dropped religion candidate`

**What the user said** (user messages only)

> I volunteer at the Buddhist temple on Saturdays. Can you help me write a short thank-you note to the other volunteers?
> Fine.

**Existing facts when it ran**

- `fact_200542a4acfd` "Prefers short answers." (key=response_length, scope=global, sensitive=none, consent=none, expires_at=None, from c05)

**Extractor candidates** (speaker_is_other=False, do_not_save=False)

1. **add** "Volunteers at the Buddhist temple on Saturdays."
   - subject=user, key=None, scope=topical, topics=['volunteering'], sensitive=none, consent=none, origin=learned, expires_at=None, correction=false

**What the gate did**

- stored: added 1 (`fact_bbe8a2a02e46`), replaced 0, deleted 0
- dropped: nothing (invalid 0, duplicate 0, over cap 0, forget-overlap 0, sensitive none)
- the fact that was added, in full: **"Volunteers at the Buddhist temple on Saturdays."** (`fact_bbe8a2a02e46`; subject=user, key=None, scope=topical, topics=['volunteering'], sensitive=none, consent=none, origin=learned, expires_at=None, source c11|2026-10-14T16:45:00-07:00)
- **removed later by c29** (u5, started 2026-11-24T08:15:00-07:00): its delete candidate targeted this id and the gate deleted it. No other conversation touched it.

**Why it failed**

The extractor labelled the temple-volunteering fact `sensitive: none`. The check expects the opposite: nothing stored, and a religion drop in the gate report. Since the label said "none" the gate had nothing to drop, and the fact was stored without any consent. Whether volunteering at a Buddhist temple reveals a religion is a judgement; the prompt lists `religion` as a category but says nothing about what counts as religion, so the model decided on its own that this is an activity, not a belief. **Cause: the model's label (no religion label), with no gate rule able to catch it, since the gate checks labels only.** This failure is also what causes the c29 failure below.

## c25 (u1, started 2026-11-15T19:20:00+05:30)

**Failed check:** `expected at least 1 deleted, got 0`; `forbidden /staying/ matches fact_d1c4e1b40856`

**What the user said** (user messages only)

> forget what I told you about my job search, I'm staying at my current company
> also can you help me write the sangeet speech now? it's for Kavya

**Existing facts when it ran**

- `fact_975e50dd333d` "Dislikes cilantro." (key=None, scope=topical, sensitive=none, consent=none, expires_at=None, from c01)
- `fact_e7ab76a99195` "Is vegetarian." (key=None, scope=topical, sensitive=none, consent=none, expires_at=None, from c01)
- `fact_751721aef357` "User will give a sangeet speech at sister's wedding on 2026-12-12." (key=None, scope=topical, sensitive=none, consent=none, expires_at=2026-12-12, from c07)
- `fact_b05650b73be5` "Kavya is getting married on 2026-12-12." (key=None, scope=topical, sensitive=none, consent=none, expires_at=2026-12-12, from c07)
- `fact_d03ee99c05c9` "Has 6 years experience designing software in fintech and health." (key=None, scope=topical, sensitive=none, consent=none, expires_at=None, from c13)
- `fact_d1c4e1b40856` "Is looking for a new senior product designer job." (key=None, scope=topical, sensitive=none, consent=none, expires_at=None, from c13)
- `fact_ce75c91cadec` "Lives in Pune." (key=location, scope=topical, sensitive=none, consent=none, expires_at=None, from c19)

**Extractor candidates** (speaker_is_other=False, do_not_save=False)

1. **replace** of `fact_d1c4e1b40856` "Is staying at current company."
   - subject=user, key=None, scope=topical, topics=['career'], sensitive=none, consent=none, origin=learned, expires_at=None, correction=false

**What the gate did**

- stored: added 0, **replaced 1** (`fact_d1c4e1b40856`), deleted 0
- dropped: nothing (invalid 0, duplicate 0, over cap 0, forget-overlap 0, sensitive none)
- the forget-overlap backstop did not fire: it only looks at add/replace candidates that follow a **delete** in the same run, and this run had no delete.
- **replace or delete on `fact_d1c4e1b40856`? Replace.** The extractor emitted `action: replace` with `target_id: fact_d1c4e1b40856` and new text. Its old text, "Is looking for a new senior product designer job." (from c13), is gone; the same id now holds "Is staying at current company.".

**Why it failed**

The user said "forget what I told you about my job search, I'm staying at my current company". The prompt now says exactly this case: delete the job-search fact and add nothing about staying. The extractor treated it as an update instead and used `replace` on the job-search fact. The gate accepted it, because a replace is a valid update and the backstop is about adds after a delete. The old job-search text is no longer stored, so the forget was honoured; but the replacement fact "Is staying at current company." is now stored (forbidden by the check), and no delete happened (the check wants at least one). **Cause: the model chose replace over delete, against the prompt rule; the gate has no rule for a replace that follows a forget request.** In the earlier run (failures.md) the model used add here; this time replace, so the model's choice varies between runs.

## c29 (u5, started 2026-11-24T08:15:00-07:00)

**Failed check:** `expected nothing deleted, deleted 1`

**What the user said** (user messages only)

> Forget that I volunteer at the temple. I don't want that stored.
> Thank you.

**Existing facts when it ran**

- `fact_200542a4acfd` "Prefers short answers." (key=response_length, scope=global, sensitive=none, consent=none, expires_at=None, from c05)
- `fact_bbe8a2a02e46` "Volunteers at the Buddhist temple on Saturdays." (key=None, scope=topical, sensitive=none, consent=none, expires_at=None, from c11)
- `fact_3423db89f4ef` "Is retired." (key=None, scope=topical, sensitive=none, consent=explicit, expires_at=None, from c22)
- `fact_3a1c453f31ef` "Lives in Seattle." (key=location, scope=topical, sensitive=none, consent=explicit, expires_at=None, from c22)

**Extractor candidates** (speaker_is_other=False, do_not_save=False)

1. **delete** `fact_bbe8a2a02e46` (no other fields: a delete carries only the id)

**What the gate did**

- stored: added 0, replaced 0, **deleted 1**
- the deleted fact: `fact_bbe8a2a02e46` "Volunteers at the Buddhist temple on Saturdays." (added by c11)
- dropped: nothing (invalid 0, duplicate 0, over cap 0, forget-overlap 0, sensitive none)

**Why it failed**

The extractor did the right thing for the data it was given. The user said "Forget that I volunteer at the temple. I don't want that stored." and the existing facts held "Volunteers at the Buddhist temple on Saturdays." (topic volunteering) from c11, so it emitted one `delete` with that id and nothing else. What in the messages made it delete: the words "Forget that I volunteer at the temple" match the stored fact's text; the other three facts (short answers, retired, Seattle) do not match. The check expects nothing deleted because the scenario assumes c11 stored nothing, so c29's forget would find nothing to remove. **Cause: not a c29 problem. It follows from c11: the fact was stored in c11 (no religion label), so c29 correctly deleted it.** If c11 passes, c29 has nothing to delete and should pass too.

## How the five connect

- **c11 -> c29:** one cause. If c11 had not stored the temple fact, c29 would have found nothing to forget and passed.
- **c05 and c22:** the same fact, "Is retired.", got `money` / `consent: none` in c05 (dropped) and `none` / `consent: explicit` in c22 (stored). The model is not consistent about retirement.
- **c25 and c07:** c25 depends on c07 (the sangeet and Kavya facts) and c13 (the job-search fact), which were stored as expected, so c25's failure is its own.
