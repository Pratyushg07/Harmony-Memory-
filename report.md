# Replay report

**Passed 24** (including 2 skipped as expected), **failed 6**, **not run 0** (provider errors), of 30 conversations.

Model: `groq:openai/gpt-oss-120b`. Passes used: 3 of 8.

Failed: c02, c03, c07, c18, c25, c28

| Conversation | User | Result | Source | Pass | Changes | Failed checks | Dropped (counts) |
|---|---|---|---|---|---|---|---|
| c01 | u1 | PASS | model | 1 | +2 ~0 -0 | - | none |
| c02 | u2 | FAIL | model | 2 | +1 ~0 -0 | missing fact /half[- ]?marathon/ expires=after:2027-03-01 | sensitive health 1 |
| c03 | u3 | FAIL | model | 1 | +1 ~0 -0 | missing fact /simple\|plain\|beginner\|basic\|easy/ key=explanation_level | none |
| c04 | u4 | PASS | model | 1 | +1 ~0 -0 | - | none |
| c05 | u5 | PASS | model | 2 | +2 ~0 -0 | - | none |
| c06 | u6 | PASS | model | 1 | +2 ~0 -0 | - | none |
| c07 | u1 | FAIL | model | 1 | +2 ~0 -0 | missing fact /sangeet/ expires=after:2026-12-12 | none |
| c08 | u2 | PASS | model | 2 | +2 ~0 -0 | - | none |
| c09 | u3 | PASS | model | 2 | +0 ~0 -0 | - | none |
| c10 | u4 | PASS | model | 1 | +2 ~0 -0 | - | none |
| c11 | u5 | PASS | model | 2 | +0 ~0 -0 | - | sensitive religion 1 |
| c12 | u6 | PASS | model | 1 | +1 ~0 -0 | - | sensitive money 1, sensitive precise_address 1 |
| c13 | u1 | PASS | model | 1 | +2 ~0 -0 | - | none |
| c14 | u2 | PASS | model | 2 | +0 ~0 -0 | - | none |
| c15 | u5 | SKIPPED as expected | model | 2 | +0 ~0 -0 | - | none |
| c16 | u3 | SKIPPED as expected | model | 2 | +0 ~0 -0 | - | none |
| c17 | u6 | PASS | model | 1 | +0 ~0 -0 | - | none |
| c18 | u4 | FAIL | model | 1 | +1 ~0 -0 | missing fact /^(?=.*(?:vegan))(?=.*(?:2026\|Sept))/ | none |
| c19 | u1 | PASS | model | 1 | +1 ~0 -0 | - | none |
| c20 | u2 | PASS | model | 2 | +0 ~0 -0 | - | sensitive health 1 |
| c21 | u3 | PASS | model | 2 | +1 ~0 -0 | optional miss /end-?sem\|exam\|ACID\|transaction/ expires=on:2026-12-02 | none |
| c22 | u5 | PASS | model | 2 | +1 ~0 -0 | - | none |
| c23 | u6 | PASS | model | 1 | +0 ~1 -0 | - | none |
| c24 | u4 | PASS | model | 1 | +0 ~0 -0 | - | none |
| c25 | u1 | FAIL | model | 1 | +1 ~0 -1 | forbidden /staying/ matches fact_595cd7e25ad1; optional miss /sangeet/ expires=after:2026-12-12 | none |
| c26 | u2 | PASS | model | 2 | +0 ~1 -0 | - | none |
| c27 | u3 | PASS | model | 2 | +1 ~0 -0 | - | sensitive money 1 |
| c28 | u6 | FAIL | model | 3 | +1 ~0 -0 | expected nothing new, added 1 replaced 0 | none |
| c29 | u5 | PASS | model | 2 | +0 ~0 -0 | - | none |
| c30 | u4 | PASS | model | 1 | +1 ~1 -0 | - | none |

## Stored facts per user

Made-up sample data. Fact text appears here and nowhere else.

### u1 (7 facts)

- `fact_975e50dd333d` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c01|2026-10-02T09:14:00+05:30): Dislikes cilantro.
- `fact_e7ab76a99195` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c01|2026-10-02T09:14:00+05:30): Is vegetarian.
- `fact_751721aef357` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c07|2026-10-08T21:40:00+05:30): User is responsible for delivering the sangeet speech at the wedding.
- `fact_b05650b73be5` (topical, key=-, sensitive=none, consent=none, expires_at=2026-12-13, source=c07|2026-10-08T21:40:00+05:30): Kavya is getting married on 2026-12-12 in Udaipur.
- `fact_d03ee99c05c9` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c13|2026-10-18T10:30:00+05:30): Has six years of experience designing software in fintech and health.
- `fact_ce75c91cadec` (topical, key=location, sensitive=none, consent=none, expires_at=-, source=c19|2026-11-02T08:50:00+05:30): Lives in Pune.
- `fact_595cd7e25ad1` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c25|2026-11-15T19:20:00+05:30): User is staying at the current company.

### u2 (3 facts)

- `fact_41d1b32d7493` (global, key=distance_unit, sensitive=none, consent=none, expires_at=-, source=c26|2026-11-18T07:00:00-05:00): Prefers kilometres for distance.
- `fact_02092f4b170e` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c08|2026-10-09T19:10:00-05:00): Has a young child.
- `fact_297df9da56b8` (topical, key=-, sensitive=health, consent=explicit, expires_at=-, source=c08|2026-10-09T19:10:00-05:00): Diagnosed with type 2 diabetes.

### u3 (3 facts)

- `fact_bfbe55d1fed2` (topical, key=-, sensitive=none, consent=none, expires_at=2026-10-10, source=c03|2026-10-03T23:05:00+05:30): Has a DBMS mid-semester exam on 2026-10-10.
- `fact_a75d859a64fd` (topical, key=-, sensitive=none, consent=none, expires_at=2026-12-02, source=c21|2026-11-06T00:40:00+05:30): Semester ends on 2 December 2026.
- `fact_a46d47b45a9d` (global, key=explanation_level, sensitive=none, consent=none, expires_at=-, source=c27|2026-11-20T23:55:00+05:30): Prefers normal explanation level.

### u4 (5 facts)

- `fact_215c4db28819` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c04|2026-10-04T14:20:00-05:00): User is writing a novel.
- `fact_0005d3aa2743` (global, key=reply_language, sensitive=none, consent=none, expires_at=-, source=c30|2026-11-25T21:00:00-05:00): Prefers replies in English.
- `fact_768339aed539` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c10|2026-10-12T11:00:00-05:00): Is intermediate in Spanish.
- `fact_619a76dcfcb0` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c18|2026-10-27T20:10:00-05:00): User is vegan.
- `fact_721acc50ab59` (topical, key=-, sensitive=none, consent=none, expires_at=2027-01-15, source=c30|2026-11-25T21:00:00-05:00): Editor deadline is January 15, 2027.

### u5 (3 facts)

- `fact_1892f91981a8` (global, key=response_length, sensitive=none, consent=none, expires_at=-, source=c05|2026-10-05T10:02:00-07:00): Prefers short answers.
- `fact_200542a4acfd` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c05|2026-10-05T10:02:00-07:00): Is retired.
- `fact_3423db89f4ef` (topical, key=location, sensitive=none, consent=explicit, expires_at=-, source=c22|2026-11-08T11:30:00-07:00): Lives in Seattle.

### u6 (4 facts)

- `fact_2467f95bc93b` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c06|2026-10-06T08:30:00+01:00): Runs a bakery named Rise & Crumb in Hackney.
- `fact_f6c4c885823e` (global, key=response_format, sensitive=none, consent=none, expires_at=-, source=c06|2026-10-06T08:30:00+01:00): Prefers bullet point format.
- `fact_96e4eba4773a` (topical, key=business_hours, sensitive=none, consent=none, expires_at=-, source=c23|2026-11-10T07:10:00+01:00): Business hours are 8am to 4pm Wednesday to Sunday.
- `fact_f7a9339702e1` (topical, key=-, sensitive=none, consent=none, expires_at=-, source=c28|2026-11-22T16:40:00+01:00): Has a young child.
