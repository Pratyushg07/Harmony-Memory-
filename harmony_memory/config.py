"""Configuration and constants for the Harmony memory layer."""

from __future__ import annotations

import os
from dataclasses import dataclass

# Single source of truth for single-value keys (shared by extractor schema and gate)
ALLOWED_KEYS: tuple[str, ...] = (
    "name",
    "birthday",
    "location",
    "distance_unit",
    "reply_language",
    "explanation_level",
    "response_length",
    "response_format",
    "business_hours",
)

ALLOWED_KEYS_SET: frozenset[str] = frozenset(ALLOWED_KEYS)

# Fixed keys are replaced only when correction=True or origin='explicit_request'
FIXED_KEYS: frozenset[str] = frozenset({"name", "birthday"})

SENSITIVE_CATEGORIES: tuple[str, ...] = (
    "health",
    "money",
    "religion",
    "precise_address",
    "political_views",
    "sexual_orientation",
    "immigration_status",
)

SENSITIVE_VALUES: frozenset[str] = frozenset(("none",) + SENSITIVE_CATEGORIES)
CONSENT_VALUES: frozenset[str] = frozenset({"explicit", "none"})
ALLOWED_SCOPES: frozenset[str] = frozenset({"global", "topical"})
ALLOWED_ORIGINS: frozenset[str] = frozenset({"explicit_request", "learned"})
ALLOWED_ACTIONS: frozenset[str] = frozenset({"add", "replace", "delete"})

# Gate backstop for religion: words that reveal a religious belief, practice or affiliation without
# doubt. A candidate whose text has one of them as a whole word (any case) and whose consent is not
# explicit is dropped as sensitive "religion", whatever label the model gave it. Keep it short and
# conservative: no word that is also a common first name (Christian, Islam, Jain, Grace...), and no
# word with an everyday meaning (orthodox, chapel, mass, fast). Matches are on whole words only.
RELIGION_WORDS: tuple[str, ...] = (
    # religions and what their followers are called
    "Buddhism", "Buddhist", "Buddhists",
    "Hinduism", "Hindu", "Hindus",
    "Islamic", "Muslim", "Muslims",
    "Sikhism", "Sikh", "Sikhs",
    "Judaism", "Jewish", "Jew", "Jews",
    "Jainism", "Jains",
    "Christianity", "Christians", "Catholicism", "Catholic", "Catholics",
    "Protestant", "Protestants", "Mormon", "Mormons",
    # places of worship
    "church", "churches", "temple", "temples", "mosque", "mosques",
    "synagogue", "synagogues", "gurdwara", "gurdwaras",
    # prayer
    "prayer", "prayers", "pray", "prays", "praying",
)

# Why an extraction run was abandoned before any fact was written (GateReport.aborted_reason).
# The conversation stays unprocessed and can be run again. Words for each: harmony_memory/problems.py
ABORT_MISSING_KEY = "missing_key"  # no API key is set
ABORT_KEY_REJECTED = "key_rejected"  # the provider answered 401/403: the key is wrong or revoked
ABORT_RATE_LIMITED = "rate_limited"  # 429: the provider says slow down
ABORT_TIMEOUT = "timeout"  # the request ran out of time on every try
ABORT_PROVIDER_UNAVAILABLE = "provider_unavailable"  # 5xx, UNAVAILABLE, or any other provider failure
ABORT_REQUEST_REJECTED = "provider_rejected_request"  # a 4xx other than 401/403/429 (for example a 400)
ABORT_INVALID_OUTPUT = "invalid_output"  # the model answered, but not usable JSON, even after a retry
PROVIDER_ABORT_REASONS: frozenset[str] = frozenset({
    ABORT_MISSING_KEY, ABORT_KEY_REJECTED, ABORT_RATE_LIMITED, ABORT_TIMEOUT, ABORT_PROVIDER_UNAVAILABLE,
    ABORT_REQUEST_REJECTED,
})
# Reasons that waiting cannot fix: a replay stops at once instead of running more passes
STOP_RUN_REASONS: frozenset[str] = frozenset({ABORT_MISSING_KEY, ABORT_KEY_REJECTED})
# Every reason that means "not run, try again later" (never a failed check)
NOT_RUN_REASONS: frozenset[str] = PROVIDER_ABORT_REASONS | {ABORT_INVALID_OUTPUT}

# De-identified child phrases allowed under the child rule
CHILD_ALLOWED_PHRASES: frozenset[str] = frozenset({
    "has a young child",
    "user has a young child",
})


@dataclass(frozen=True)
class Settings:
    db_path: str = os.environ.get("HARMONY_DB_PATH", "harmony_memory.db")
    max_facts_per_user: int = int(os.environ.get("HARMONY_MAX_FACTS", "50"))
    max_deletes_per_run: int = int(os.environ.get("HARMONY_MAX_DELETES_PER_RUN", "5"))
