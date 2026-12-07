"""End-of-conversation LLM extractor for Harmony memory."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from . import llm
from .config import ABORT_INVALID_OUTPUT, ALLOWED_KEYS
from .models import CandidateAction, ExtractionOutput, Fact

logger = logging.getLogger("harmony_memory.extractor")

_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "extractor.md"
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)


def load_extractor_system_prompt() -> str:
    """Load prompts/extractor.md and inject ALLOWED_KEYS from config."""
    template = _PROMPT_PATH.read_text(encoding="utf-8")
    return template.replace("{{ALLOWED_KEYS}}", ", ".join(ALLOWED_KEYS))


def build_extractor_user_prompt(
    messages: list[dict[str, str]],
    existing_facts: list[Fact],
    started_at: str,
) -> str:
    """Build the user message with now, existing facts (with ids), and JSON transcript."""
    facts_payload = [
        {
            "id": f.id,
            "text": f.text,
            "subject": f.subject,
            "key": f.key,
            "scope": f.scope,
            "expires_at": f.expires_at,
        }
        for f in existing_facts
    ]

    transcript_payload: list[dict[str, str]] = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "assistant":
            labeled_role = "assistant (context only)"
        else:
            labeled_role = role
        transcript_payload.append({"role": labeled_role, "content": content})

    return (
        f"now: {started_at}\n\n"
        f"existing_facts:\n{json.dumps(facts_payload, ensure_ascii=False, indent=2)}\n\n"
        f"transcript:\n{json.dumps(transcript_payload, ensure_ascii=False, indent=2)}"
    )


def strip_code_fences(raw: str) -> str:
    """Strip surrounding markdown code fences if present."""
    stripped = raw.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def parse_extraction_json(raw: str) -> Optional[ExtractionOutput]:
    """Parse top-level JSON shape into ExtractionOutput; leave label validation to the gate."""
    cleaned = strip_code_fences(raw)
    try:
        data = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(data, dict):
        return None

    speaker_is_other = data.get("speaker_is_other")
    do_not_save = data.get("do_not_save")
    raw_candidates = data.get("candidates")

    if (
        not isinstance(speaker_is_other, bool)
        or not isinstance(do_not_save, bool)
        or not isinstance(raw_candidates, list)
    ):
        return None

    # Only the top-level shape can fail the run. Every candidate, however malformed,
    # becomes a CandidateAction so the gate can drop it on its own.
    candidates = [_parse_candidate_shape(item) for item in raw_candidates]

    return ExtractionOutput(
        speaker_is_other=speaker_is_other,
        do_not_save=do_not_save,
        candidates=tuple(candidates),
    )


def _label(value: Any) -> Optional[str]:
    """Return a label value if it is a string, else None (None is never a valid label)."""
    return value if isinstance(value, str) else None


def _key_label(value: Any) -> Optional[str]:
    """Keep None (no key) and strings; map any other type to "", which no allowed key matches.

    Mapping to None instead would turn a bad key into "no key" and let the candidate through.
    """
    if value is None or isinstance(value, str):
        return value
    return ""


def _parse_candidate_shape(item: Any) -> CandidateAction:
    """Turn any candidate into a CandidateAction without ever failing the run.

    Nothing is defaulted. A non-object item, or a missing or invalid label (action,
    sensitive, consent, scope, origin, key), is passed on as None or an unmatchable
    value so the gate drops that one candidate and keeps the rest. Label values are
    always str or None so the gate's set-membership checks cannot raise.
    """
    if not isinstance(item, dict):
        return CandidateAction(action=None)  # type: ignore[arg-type]

    raw_topics = item.get("topics", [])
    topics = tuple(raw_topics) if isinstance(raw_topics, list) else raw_topics

    return CandidateAction(
        action=_label(item.get("action")),  # type: ignore[arg-type]
        target_id=item.get("target_id"),
        text=item.get("text"),
        subject=item.get("subject"),
        key=_key_label(item.get("key")),
        scope=_label(item.get("scope")),
        topics=topics,
        sensitive=_label(item.get("sensitive")),
        consent=_label(item.get("consent")),
        origin=_label(item.get("origin")),
        expires_at=item.get("expires_at"),
        correction=item.get("correction", False),
    )


@dataclass(frozen=True)
class ExtractionStatus:
    """Result of one extractor run. On failure: reason is a category from config.py
    (missing_key, rate_limited, timeout, provider_unavailable, invalid_output) and cause is a
    short content-free detail ("" when there is none)."""

    output: Optional[ExtractionOutput]
    reason: Optional[str] = None
    cause: str = ""


def extract_with_status(
    messages: list[dict[str, str]],
    existing_facts: list[Fact],
    started_at: str,
    *,
    complete: Optional[Callable[[str, str], str]] = None,
) -> tuple[Optional[ExtractionOutput], Optional[str]]:
    """Same as extract_with_detail, as an (output, reason) pair."""
    status = extract_with_detail(messages, existing_facts, started_at, complete=complete)
    return status.output, status.reason


def extract_with_detail(
    messages: list[dict[str, str]],
    existing_facts: list[Fact],
    started_at: str,
    *,
    complete: Optional[Callable[[str, str], str]] = None,
) -> ExtractionStatus:
    """Run the extractor once (with 1 retry on invalid JSON/shape) and say why it failed.

    On failure the reason is missing_key, rate_limited, timeout or provider_unavailable if the
    model never gave a usable response (every call raised), or invalid_output if it answered but
    the answer was not valid, even after the retry. Logs only the error type.

    complete: the function that talks to the model, (system, user) -> raw text. Defaults to
    llm.complete; the replay runner passes a wrapper that keeps the raw answer for its cache.
    """
    complete_fn = complete or llm.complete
    system_prompt = load_extractor_system_prompt()
    user_prompt = build_extractor_user_prompt(messages, existing_facts, started_at)

    answered = False
    for attempt in range(2):
        prompt_to_send = user_prompt
        if attempt == 1:
            prompt_to_send = (
                user_prompt
                + "\n\nIMPORTANT: Your previous response was not valid JSON matching the schema. "
                "Output ONLY the raw JSON object with no markdown or extra text."
            )
        try:
            raw = complete_fn(system_prompt, prompt_to_send)
        except Exception as exc:
            logger.error("extractor_failed error_type=%s", type(exc).__name__)
            # A provider failure is not worth a second call: llm.complete already retried.
            if answered:
                return ExtractionStatus(None, ABORT_INVALID_OUTPUT)
            category, cause = llm.classify_failure(exc)
            return ExtractionStatus(None, category, cause)
        answered = True

        parsed = parse_extraction_json(raw)
        if parsed is not None:
            return ExtractionStatus(parsed)

    return ExtractionStatus(None, ABORT_INVALID_OUTPUT)


def extract_conversation(
    messages: list[dict[str, str]],
    existing_facts: list[Fact],
    started_at: str,
) -> Optional[ExtractionOutput]:
    """Run the extractor; return None on invalid output or provider failure.

    Use extract_with_status when the caller needs to know which of the two it was.
    """
    return extract_with_status(messages, existing_facts, started_at)[0]
