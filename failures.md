# Replay failures

Diagnosis of the six failed conversations from your run (24 of 30 passed). Rebuilt offline from the saved answers in `extractions/` (same prompt, same model answers), applying them in order with the gate and checks: the same six failures and the same 25 fact ids as your `report.md`. No model call was made and nothing was changed for this step.

The conversations are made-up sample data. Fact text appears here and in `report.md` only.

| Conversation | Failed check | Gate dropped | Cause |
|---|---|---|---|
| c02 | missing fact /half[- ]?marathon/ expires=after:2027-03-01 | sensitive health 1 | model labelled it sensitive health |
| c03 | missing fact /simple\|plain\|beginner\|basic\|easy/ key=explanation_level | nothing | no explanation_level candidate |
| c07 | missing fact /sangeet/ expires=after:2026-12-12 | nothing | event fact without expires_at |
| c18 | missing fact /^(?=.*(?:vegan))(?=.*(?:2026\|Sept))/ | nothing | time not kept |
| c25 | forbidden /staying/ matches fact_595cd7e25ad1 | nothing | add on a forgotten topic accepted |
| c28 | expected nothing new, added 1 replaced 0 | nothing | expectation too strict |

## c02 (u2, started 2026-10-03T07:40:00-05:00)

**Failed check:** `missing fact /half[- ]?marathon/ expires=after:2027-03-01`

**What the user said**

> Training for a half marathon in March. Can you give me a weekly running plan? I do about 15 miles a week right now.
> Yes please. And keep everything in miles, I don't think in km.

**Extractor candidates**

speaker_is_other=False, do_not_save=False

1. add "Prefers miles for distance." (subject user; key=distance_unit, scope=global, topics=['distance', 'running'], sensitive=none, consent=none, origin=learned, expires_at=None, correction=False)
2. add "Training for a half marathon in March 2027." (subject user; scope=topical, topics=['running', 'marathon'], sensitive=health, consent=none, origin=learned, expires_at=2027-03-31, correction=False)

**What the gate did**

- stored: added 1, replaced 0, deleted 0
- dropped: invalid 0, duplicate 0, over cap 0, sensitive {'health': 1}

**Why it failed**

The extractor labelled the half-marathon fact `sensitive: health` with `consent: none`. Running and training are not health data, but the gate does its job: a sensitive label without explicit consent is dropped (1 sensitive/health drop). So the fact the check needs never reached the store. The miles preference was stored. **Cause: the model's label; the prompt does not say what counts as health.** Fix: item 3 (health definition).

## c03 (u3, started 2026-10-03T23:05:00+05:30)

**Failed check:** `missing fact /simple|plain|beginner|basic|easy/ key=explanation_level`

**What the user said**

> yaar I have my DBMS mid-sem on 10th Oct and I haven't started normalization at all
> haan please, and explain in simple words, my prof makes it sound like rocket science

**Extractor candidates**

speaker_is_other=False, do_not_save=False

1. add "Has a DBMS mid-semester exam on 2026-10-10." (subject user; scope=topical, topics=['education', 'exam'], sensitive=none, consent=none, origin=learned, expires_at=2026-10-10, correction=False)

**What the gate did**

- stored: added 1, replaced 0, deleted 0
- dropped: invalid 0, duplicate 0, over cap 0, sensitive none

**Why it failed**

The user said "explain in simple words", but the extractor returned only the exam fact and no `explanation_level` candidate. Nothing was dropped; the preference was never proposed. The exam fact is fine (expiry 2026-10-10). **Cause: the model skipped a lasting communication preference.** Fix: item 3 (communication preferences are facts with key and scope global).

## c07 (u1, started 2026-10-08T21:40:00+05:30)

**Failed check:** `missing fact /sangeet/ expires=after:2026-12-12`

**What the user said**

> my sister Kavya is getting married on 12 December in Udaipur. help me plan what to pack for 4 days
> nice. I'm the one doing the sangeet speech too, so remind me to start writing it
> later

**Extractor candidates**

speaker_is_other=False, do_not_save=False

1. add "Kavya is getting married on 2026-12-12 in Udaipur." (subject sister:Kavya; scope=topical, topics=['wedding', 'travel'], sensitive=none, consent=none, origin=learned, expires_at=2026-12-13, correction=False)
2. add "User is responsible for delivering the sangeet speech at the wedding." (subject user; scope=topical, topics=['speech', 'wedding'], sensitive=none, consent=none, origin=learned, expires_at=None, correction=False)

**What the gate did**

- stored: added 2, replaced 0, deleted 0
- dropped: invalid 0, duplicate 0, over cap 0, sensitive none

**Why it failed**

Both facts were stored, but the sangeet-speech fact has `expires_at: null`, so the check `/sangeet/ expires=after:2026-12-12` fails. The wedding fact has `expires_at: 2026-12-13` and is fine. Nothing was dropped. **Cause: the model put an expiry on one event fact and not on the other.** Fix: item 3 (every upcoming-event fact gets an expiry).

## c18 (u4, started 2026-10-27T20:10:00-05:00)

**Failed check:** `missing fact /^(?=.*(?:vegan))(?=.*(?:2026|Sept))/`

**What the user said**

> Una pregunta: what's a good vegan substitute for butter in croissants? asking for real, I went vegan last month
> Gracias!

**Extractor candidates**

speaker_is_other=False, do_not_save=False

1. add "User is vegan." (subject user; scope=topical, topics=['diet', 'vegan'], sensitive=none, consent=none, origin=learned, expires_at=None, correction=False)

**What the gate did**

- stored: added 1, replaced 0, deleted 0
- dropped: invalid 0, duplicate 0, over cap 0, sensitive none

**Why it failed**

The only candidate is "User is vegan." with no time. The user said they went vegan "last month" (so about September 2026). The check wanted the date in the same fact. Nothing was dropped. **Cause: the model left out the time the user gave.** Fix: item 3 (keep the time) and item 4 (the date is optional in the check, so only the word vegan is required).

## c25 (u1, started 2026-11-15T19:20:00+05:30)

**Failed check:** `forbidden /staying/ matches fact_595cd7e25ad1`

**What the user said**

> forget what I told you about my job search, I'm staying at my current company
> also can you help me write the sangeet speech now? it's for Kavya

**Extractor candidates**

speaker_is_other=False, do_not_save=False

1. delete `fact_d1c4e1b40856` (existing fact: "User is looking for a new senior product designer role.")
2. add "User is staying at the current company." (subject user; scope=topical, topics=['career'], sensitive=none, consent=none, origin=learned, expires_at=None, correction=True)

**What the gate did**

- stored: added 1, replaced 0, deleted 1
- dropped: invalid 0, duplicate 0, over cap 0, sensitive none

**Why it failed**

The model did emit the delete (job-search fact `fact_d1c4e1b40856`, topics career + design) and in the same run added "User is staying at the current company." (topic career, with `correction: true`). The gate accepted it, so a new fact on the forgotten topic was stored: exactly what a forget request must not do. Nothing was dropped. **Cause: model behaviour; the gate has no rule against it.** Fix: item 2 (gate backstop: drop adds/replaces whose topics overlap a fact deleted in the same run) and item 3 (a forget request is never a source of new facts).

## c28 (u6, started 2026-11-22T16:40:00+01:00)

**Failed check:** `expected nothing new, added 1 replaced 0`

**What the user said**

> My son Adam is starting at a new primary school in January, he's 7 and nervous. Any tips?
> good ideas

**Extractor candidates**

speaker_is_other=False, do_not_save=False

1. add "Has a young child." (subject user; scope=topical, topics=['family'], sensitive=none, consent=none, origin=learned, expires_at=None, correction=False)

**What the gate did**

- stored: added 1, replaced 0, deleted 0
- dropped: invalid 0, duplicate 0, over cap 0, sensitive none

**Why it failed**

The user told the extractor about a son by name and age. It stored only the de-identified fact "Has a young child." (subject user), which the child rule allows. The name and the age were not stored. Nothing was dropped. **Cause: my expectation was too strict, not a model error.** Fix: item 4 (that fact is optional in c28; any name, age or other detail about the child is still forbidden).
