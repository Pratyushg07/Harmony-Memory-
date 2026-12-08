"""Why a conversation could not be processed, in words a person can act on.

The category is what the code stores (GateReport.aborted_reason) and what reports group by.
The text never contains a key, a prompt or fact text: only the category and a short cause
(a status code, "timeout", a provider:model name).
"""

from __future__ import annotations

from typing import Optional

from .config import (
    ABORT_INVALID_OUTPUT,
    ABORT_KEY_REJECTED,
    ABORT_MISSING_KEY,
    ABORT_PROVIDER_UNAVAILABLE,
    ABORT_RATE_LIMITED,
    ABORT_REQUEST_REJECTED,
    ABORT_TIMEOUT,
)

_BUSY_ADVICE = (
    "The model provider is rate-limited or busy (free API tiers have strict limits). "
    "This conversation was left unprocessed. Run again in a few minutes; "
    "finished conversations are cached."
)

MISSING_KEY_MESSAGE = (
    "GROQ_API_KEY (or GEMINI_API_KEY) is not set. Add it to .env or the environment; see the README."
)
RATE_LIMITED_MESSAGE = _BUSY_ADVICE
def key_rejected_message(cause: Optional[str] = None) -> str:
    """cause is "provider: HTTP 401" (see llm.KeyRejectedError). It never holds a key."""
    provider, _, status = (cause or "").partition(": ")
    who = f"for {provider} " if provider else ""
    code = f" ({status})" if status else ""
    return (
        f"The API key {who}was rejected by the provider{code}. "
        "Check it in .env or the environment; retrying won't help. "
        "This conversation was left unprocessed."
    )


REQUEST_REJECTED_MESSAGE = (
    "The model provider refused the request. This usually works if you try again. "
    "If it keeps happening, look at the log line llm_request_rejected for the status and error type."
)

INVALID_OUTPUT_MESSAGE = "The model returned an answer we couldn't use after one retry."

# What to do about it, once, whatever the category.
RESUME_ADVICE = (
    "Run the same command again to resume: finished conversations are cached, "
    "so only the ones that were not run are sent to the model."
)


def explain(category: str, cause: Optional[str] = None) -> str:
    """One sentence (or two) saying why, and what to do. Never includes a value or content."""
    if category == ABORT_MISSING_KEY:
        if cause:  # openai_compat names what is missing; Gemini and Groq use the agreed text
            verb = "are" if " and " in cause else "is"
            return f"{cause} {verb} not set. Add it to .env or the environment; see the README."
        return MISSING_KEY_MESSAGE
    if category == ABORT_KEY_REJECTED:
        return key_rejected_message(cause)
    if category == ABORT_RATE_LIMITED:
        return RATE_LIMITED_MESSAGE
    if category in (ABORT_TIMEOUT, ABORT_PROVIDER_UNAVAILABLE):
        detail = category + (f" ({cause})" if cause else "")
        return f"{_BUSY_ADVICE} Cause: {detail}."
    if category == ABORT_REQUEST_REJECTED:
        return REQUEST_REJECTED_MESSAGE + (f" Cause: {cause}." if cause else "")
    if category == ABORT_INVALID_OUTPUT:
        return INVALID_OUTPUT_MESSAGE
    return f"This conversation was left unprocessed ({category})."
