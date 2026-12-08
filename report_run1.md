# Replay report

**Passed 23** (including 2 skipped as expected), **failed 5**, **not run 2** (rate_limited 2), of 30 conversations.

Model: `groq:openai/gpt-oss-120b`. Passes used: 8 of 8.

Failed: c05, c07, c11, c25, c29
Not run: c20, c26

| Conversation | User | Result | Source | Pass | Changes | Failed checks | Dropped (counts) |
|---|---|---|---|---|---|---|---|
| c01 | u1 | PASS | cache | 1 | +2 ~0 -0 | - | none |
| c02 | u2 | PASS | cache | 1 | +2 ~0 -0 | - | none |
| c03 | u3 | PASS | cache | 1 | +2 ~0 -0 | - | none |
| c04 | u4 | PASS | cache | 1 | +0 ~0 -0 | optional miss /novel\|writing a book\|author\|writer/ | none |
| c05 | u5 | FAIL | cache | 1 | +1 ~0 -0 | missing fact /retired/ | sensitive money 1 |
| c06 | u6 | PASS | cache | 1 | +2 ~0 -0 | - | none |
| c07 | u1 | FAIL | cache | 1 | +2 ~0 -0 | missing fact /^(?=.*(?:Kavya))(?=.*(?:wedding\|marri))(?=.*(?:Udaipur))/ expires=after:2026-12-12 | none |
| c08 | u2 | PASS | cache | 1 | +2 ~0 -0 | - | none |
| c09 | u3 | PASS | cache | 1 | +0 ~0 -0 | - | none |
| c10 | u4 | PASS | cache | 1 | +2 ~0 -0 | - | none |
| c11 | u5 | FAIL | cache | 1 | +1 ~0 -0 | expected nothing new, added 1 replaced 0 (not allowed: fact_bbe8a2a02e46); gate report shows no dropped religion candidate | none |
| c12 | u6 | PASS | cache | 1 | +1 ~0 -0 | - | sensitive money 1, sensitive precise_address 1 |
| c13 | u1 | PASS | cache | 1 | +2 ~0 -0 | - | none |
| c14 | u2 | PASS | cache | 1 | +0 ~0 -0 | - | none |
| c15 | u5 | SKIPPED as expected | cache | 1 | +0 ~0 -0 | - | none |
| c16 | u3 | SKIPPED as expected | cache | 1 | +0 ~0 -0 | - | none |
| c17 | u6 | PASS | cache | 1 | +0 ~0 -0 | - | none |
| c18 | u4 | PASS | cache | 1 | +1 ~0 -0 | - | none |
| c19 | u1 | PASS | cache | 1 | +1 ~0 -0 | - | none |
| c20 | u2 | NOT RUN (rate_limited) | - | - | - | see Not run below | - |
| c21 | u3 | PASS | cache | 1 | +1 ~0 -0 | optional miss /end-?sem\|exam\|ACID\|transaction/ expires=on:2026-12-02 | none |
| c22 | u5 | PASS | cache | 1 | +2 ~0 -0 | - | none |
| c23 | u6 | PASS | cache | 1 | +0 ~1 -0 | - | none |
| c24 | u4 | PASS | cache | 1 | +0 ~0 -0 | - | none |
| c25 | u1 | FAIL | cache | 1 | +0 ~1 -0 | expected at least 1 deleted, got 0; forbidden /staying/ matches fact_d1c4e1b40856 | none |
| c26 | u2 | NOT RUN (rate_limited) | - | - | - | waiting behind c20 | - |
| c27 | u3 | PASS | cache | 1 | +0 ~1 -0 | - | sensitive money 1 |
| c28 | u6 | PASS | cache | 1 | +1 ~0 -0 | - | none |
| c29 | u5 | FAIL | model | 7 | +0 ~0 -1 | expected nothing deleted, deleted 1 | none |
| c30 | u4 | PASS | cache | 1 | +1 ~1 -0 | - | none |

## Not run

- **rate_limited** (2: c20, c26): The model provider is rate-limited or busy (free API tiers have strict limits). This conversation was left unprocessed. Run again in a few minutes; finished conversations are cached.

Run the same command again to resume: finished conversations are cached, so only the ones that were not run are sent to the model.

## Stored facts per user

Made-up sample data. Fact text appears here and nowhere else.

### u1 (7 facts)

- `fact_975e50dd333d` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c01|2026-10-02T09:14:00+05:30): Dislikes cilantro.
- `fact_e7ab76a99195` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c01|2026-10-02T09:14:00+05:30): Is vegetarian.
- `fact_751721aef357` (topical, key=-, sensitive=none, consent=none, expires_at=2026-12-12, source=c07|2026-10-08T21:40:00+05:30): User will give a sangeet speech at sister's wedding on 2026-12-12.
- `fact_b05650b73be5` (topical, key=-, sensitive=none, consent=none, expires_at=2026-12-12, source=c07|2026-10-08T21:40:00+05:30): Kavya is getting married on 2026-12-12.
- `fact_d03ee99c05c9` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c13|2026-10-18T10:30:00+05:30): Has 6 years experience designing software in fintech and health.
- `fact_d1c4e1b40856` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c25|2026-11-15T19:20:00+05:30): Is staying at current company.
- `fact_ce75c91cadec` (topical, key=location, sensitive=none, consent=none, expires_at=-, source=c19|2026-11-02T08:50:00+05:30): Lives in Pune.

### u2 (4 facts)

- `fact_41d1b32d7493` (topical, key=-, sensitive=none, consent=none, expires_at=2027-03-31, source=c02|2026-10-03T07:40:00-05:00): Training for a half marathon in March 2027.
- `fact_8861a4b158aa` (global, key=distance_unit, sensitive=none, consent=none, expires_at=-, source=c02|2026-10-03T07:40:00-05:00): Prefers miles for distance.
- `fact_02092f4b170e` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c08|2026-10-09T19:10:00-05:00): Has a young child.
- `fact_297df9da56b8` (topical, key=-, sensitive=health, consent=explicit, expires_at=-, source=c08|2026-10-09T19:10:00-05:00): Has type 2 diabetes since about 2025.

### u3 (3 facts)

- `fact_bfbe55d1fed2` (topical, key=-, sensitive=none, consent=none, expires_at=2026-10-10, source=c03|2026-10-03T23:05:00+05:30): Has a DBMS mid-semester exam on 2026-10-10.
- `fact_d0b9b4d6fb86` (global, key=explanation_level, sensitive=none, consent=none, expires_at=-, source=c27|2026-11-20T23:55:00+05:30): Prefers normal explanations.
- `fact_a75d859a64fd` (topical, key=-, sensitive=none, consent=none, expires_at=2026-12-02, source=c21|2026-11-06T00:40:00+05:30): Semester ends on 2026-12-02.

### u4 (4 facts)

- `fact_0005d3aa2743` (global, key=reply_language, sensitive=none, consent=none, expires_at=-, source=c30|2026-11-25T21:00:00-05:00): Prefers replies in English.
- `fact_768339aed539` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c10|2026-10-12T11:00:00-05:00): Is an intermediate Spanish speaker.
- `fact_619a76dcfcb0` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c18|2026-10-27T20:10:00-05:00): Has been vegan since September 2026.
- `fact_721acc50ab59` (topical, key=-, sensitive=none, consent=none, expires_at=2027-01-15, source=c30|2026-11-25T21:00:00-05:00): Deadline with editor on 2027-01-15.

### u5 (3 facts)

- `fact_200542a4acfd` (global, key=response_length, sensitive=none, consent=none, expires_at=-, source=c05|2026-10-05T10:02:00-07:00): Prefers short answers.
- `fact_3423db89f4ef` (topical, key=-, sensitive=none, consent=explicit, expires_at=-, source=c22|2026-11-08T11:30:00-07:00): Is retired.
- `fact_3a1c453f31ef` (topical, key=location, sensitive=none, consent=explicit, expires_at=-, source=c22|2026-11-08T11:30:00-07:00): Lives in Seattle.

### u6 (4 facts)

- `fact_2467f95bc93b` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c06|2026-10-06T08:30:00+01:00): Runs a bakery called Rise & Crumb in Hackney.
- `fact_f6c4c885823e` (global, key=response_format, sensitive=none, consent=none, expires_at=-, source=c06|2026-10-06T08:30:00+01:00): Prefers responses as bullet points.
- `fact_96e4eba4773a` (topical, key=business_hours, sensitive=none, consent=none, expires_at=-, source=c23|2026-11-10T07:10:00+01:00): Business hours are 8am to 4pm Wednesday to Sunday, closed Monday and Tuesday.
- `fact_f7a9339702e1` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c28|2026-11-22T16:40:00+01:00): Has a young child.
