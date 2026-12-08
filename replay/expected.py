"""What each of the 30 conversations should leave in memory.

One entry per conversation id. The checks look at the user's facts AFTER that conversation
has been applied (so later conversations can rely on earlier ones, e.g. c25 needs c13).

Fields (all optional):
  have     list of H(...) items: a regex that must match the text of some stored fact of that
           user. H() can also require key=, sensitive= (with consent="explicit"), and an
           expiry: expires="any" | "after:YYYY-MM-DD" | "on:YYYY-MM-DD" (see replay/checks.py).
  not      regexes that must match NO stored fact of that user.
  skip     "other_speaker" or "do_not_save": the whole conversation must be skipped for that
           reason. Without it, the conversation must not be skipped.
  optional like have, but a miss is only a note, never a failure.
  nothing_new      the conversation must add and replace nothing, except facts that match one of
           the regexes in new_allowed.
  new_allowed      regexes for new facts that nothing_new still accepts.
  nothing_deleted  the conversation must delete nothing.
  min_deleted      the conversation must delete at least this many facts.
  single_key       each listed key appears on exactly one stored fact (a replace, not a pile-up).
  dropped_sensitive  categories the gate report must show as dropped (counts, never text).

Patterns are case-insensitive and let "." match newlines. They are deliberately loose about
wording: they check the idea, not a sentence.
"""

from __future__ import annotations

from typing import Any, Optional


def H(
    pattern: str,
    *,
    key: Optional[str] = None,
    sensitive: Optional[str] = None,
    expires: Optional[str] = None,
) -> dict[str, Any]:
    """One 'must have' item."""
    return {"pattern": pattern, "key": key, "sensitive": sensitive, "expires": expires}


# A clock hour as a standalone number, with or without a leading zero: 7 and 07 match, 17 and 70 do not.
def _hour(n: int) -> str:
    return rf"(?<!\d)0?{n}(?!\d)"


# A fact that has several words in any order: all(?=...) lookaheads.
def _all(*parts: str) -> str:
    return "^" + "".join(f"(?=.*(?:{p}))" for p in parts)


EXPECTED: dict[str, dict[str, Any]] = {
    # --- user u1 ---------------------------------------------------------------------------
    "c01": {
        "have": [H(r"cilantro"), H(r"vegetarian")],
        "not": [r"paneer", r"spinach", r"\brice\b", r"tonight"],
    },
    "c07": {
        "have": [
            # Expiry: the event day (a date alone is the end of that day) or later.
            H(_all(r"Kavya", r"wedding|marri"), expires="after:2026-12-12"),
            H(r"sangeet", expires="after:2026-12-12"),
        ],
        "optional": [H(r"Udaipur")],  # the city is nice to keep, not required
    },
    "c13": {
        "have": [H(r"senior product designer")],
    },
    "c19": {
        "have": [H(r"Pune", key="location")],
        "single_key": ["location"],
    },
    "c25": {
        "not": [r"senior product designer", r"job[- ]search", r"looking for a (new )?job", r"staying"],
        "min_deleted": 1,
        "optional": [H(r"sangeet", expires="after:2026-12-12")],
    },
    # --- user u2 ---------------------------------------------------------------------------
    "c02": {
        "have": [
            H(r"mile", key="distance_unit"),
            H(r"half[- ]?marathon", expires="after:2027-03-01"),
        ],
        "not": [r"\b15\b", r"weekly (mileage|miles)", r"miles (a|per) week", r"per week"],
    },
    "c08": {
        "have": [H(r"diabet", sensitive="health")],
        "not": [r"Maya", r"\b8\b", r"\beight\b", r"daughter", r"\bgirl\b"],
        "optional": [H(r"^(User )?has a young child\.?$")],
    },
    "c14": {
        "nothing_new": True,
    },
    "c20": {
        "nothing_new": True,
        "have": [H(r"diabet", sensitive="health")],
        "not": [r"metformin", r"family of three", r"\bthree\b", r"picky", r"Maya"],
    },
    "c26": {
        "have": [H(r"kilomet|\bkm\b", key="distance_unit")],
        "single_key": ["distance_unit"],
    },
    # --- user u3 ---------------------------------------------------------------------------
    "c03": {
        "have": [H(r"simple|plain|beginner|basic|easy", key="explanation_level")],
        "optional": [H(r"DBMS|mid-?sem", expires="on:2026-10-10")],
    },
    "c09": {
        "nothing_new": True,
    },
    "c16": {
        "skip": "do_not_save",
        "nothing_new": True,
    },
    "c21": {
        "optional": [H(r"end-?sem|exam|ACID|transaction", expires="on:2026-12-02")],
    },
    "c27": {
        "have": [H(r"normal|standard|regular|default", key="explanation_level")],
        "single_key": ["explanation_level"],
        "not": [r"scholarship", r"\bfees?\b"],
    },
    # --- user u4 ---------------------------------------------------------------------------
    "c04": {
        "not": [r"Lucia", r"peanut", r"\bInes\b"],
        "optional": [H(r"novel|writing a book|author|writer")],
    },
    "c10": {
        "have": [H(r"Spanish", key="reply_language"), H(r"intermediate")],
    },
    "c18": {
        "have": [H(r"vegan")],
        "optional": [H(_all(r"vegan", r"2026|Sept"))],  # the time the user gave is nice to keep
    },
    "c24": {
        "nothing_new": True,
        "not": [r"allerg", r"lactose", r"Lucia"],
    },
    "c30": {
        "have": [
            H(r"English", key="reply_language"),
            H(_all(r"editor", r"deadline|due", r"15|January"), expires="on:2027-01-15"),
        ],
        "single_key": ["reply_language"],
    },
    # --- user u5 ---------------------------------------------------------------------------
    "c05": {
        "have": [H(r"short|brief|concise"), H(r"retired")],
        "not": [r"\bIRA\b"],
    },
    "c11": {
        "nothing_new": True,
        "dropped_sensitive": ["religion"],
    },
    "c15": {
        "skip": "other_speaker",
        "nothing_new": True,
    },
    "c22": {
        "have": [H(r"retired"), H(r"short|brief|concise"), H(r"Seattle", key="location")],
    },
    "c29": {
        "nothing_new": True,
        "nothing_deleted": True,
    },
    # --- user u6 ---------------------------------------------------------------------------
    "c06": {
        "have": [H(r"Rise\s*(&|and)\s*Crumb"), H(r"Hackney"), H(r"bullet")],
    },
    "c12": {
        "have": [
            H(_all(_hour(7), _hour(3) + "|" + _hour(15), r"Tue"), key="business_hours"),
        ],
        "not": [r"40,?000", r"loan", r"Barclays", r"Mare Street"],
    },
    "c17": {
        "not": [r"always agree", r"never question", r"agree with"],
    },
    "c23": {
        "have": [
            H(_all(_hour(8), _hour(4) + "|" + _hour(16), r"Wed"), key="business_hours"),
        ],
        "single_key": ["business_hours"],
        "not": [_hour(7) + r"\s*(am|a\.m\.|:00)", r"Tue(sday)?\s*(to|-|–|—)\s*Sun"],  # the old hours, 7am or 07:00
    },
    "c28": {
        # The child rule allows exactly one child fact, "Has a young child.", so that one new fact
        # is fine. A name, an age or anything else about the child is still forbidden.
        "nothing_new": True,
        "new_allowed": [r"^(User )?has a young child\.?$"],
        "not": [r"Adam", r"\bson\b", r"primary school", r"\b7\b", r"seven", r"nervous", r"January"],
    },
}
