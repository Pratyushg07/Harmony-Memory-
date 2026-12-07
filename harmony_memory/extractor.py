"""End-of-conversation LLM extractor for Harmony memory."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from . import llm
from .config import (
    ALLOWED_ACTIONS,
    ALLOWED_KEYS,
    ALLOWED_KEYS_SET,
    ALLOWED_ORIGINS,
    ALLOWED_SCOPES,
    CONSENT_VALUES,
    SENSITIVE_VALUES,
)
from .models import CandidateAction, ExtractionOutput, Fact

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
    """Build the user message for the extractor with now, existing facts (with ids), and transcript."""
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

    transcript_lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            transcript_lines.append(f"[USER]: {content}")
        elif role == "assistant":
            transcript_lines.append(f"[ASSISTANT (context only)]: {content}")
        else:
            transcript_lines.append(f"[{role.upper()}]: {content}")

    return (
        f"now: {started_at}\n\n"
        f"existing_facts:\n{json.dumps(facts_payload, ensure_ascii=False, indent=2)}\n\n"
        f"transcript:\n" + "\n".join(transcript_lines)
    )


def strip_code_fences(raw: str) -> str:
    """Strip surrounding markdown code fences if present."""
    stripped = raw.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def parse_extraction_json(raw: str) -> Optional[ExtractionOutput]:
    """Parse and validate raw LLM text into ExtractionOutput; return None on any error."""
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

    candidates: list[CandidateAction] = []
    for item in raw_candidates:
        parsed = _parse_candidate(item)
        if parsed is None:
            return None
        candidates.append(parsed)

    return ExtractionOutput(
        speaker_is_other=speaker_is_other,
        do_not_save=do_not_save,
        candidates=tuple(candidates),
    )


def _parse_candidate(item: Any) -> Optional[CandidateAction]:
    if not isinstance(item, dict):
        return None

    action = item.get("action")
    if action not in ALLOWED_ACTIONS:
        return None

    target_id = item.get("target_id")
    if target_id is not None and not isinstance(target_id, str):
        return None

    if action == "delete":
        if not target_id:
            return None
        return CandidateAction(action="delete", target_id=target_id)

    if action == "replace" and not target_id:
        return None

    text = item.get("text")
    subject = item.get("subject")
    key = item.get("key")
    scope = item.get("scope")
    topics = item.get("topics", [])
    sensitive = item.get("sensitive", "none")
    consent = item.get("consent", "none")
    origin = item.get("origin")
    expires_at = item.get("expires_at")
    correction = item.get("correction", False)

    if not isinstance(text, str) or not text.strip():
        return None
    if not isinstance(subject, str) or not subject.strip():
        return None
    if key is not None and key not in ALLOWED_KEYS_SET:
        return None
    if scope not in ALLOWED_SCOPES:
        return None
    if not isinstance(topics, list) or any(not isinstance(t, str) for t in topics):
        return None
    if sensitive not in SENSITIVE_VALUES:
        return None
    if consent not in CONSENT_VALUES:
        return None
    if origin not in ALLOWED_ORIGINS:
        return None
    if expires_at is not None and not isinstance(expires_at, str):
        return None
    if not isinstance(correction, bool):
        return None

    return CandidateAction(
        action=action,
        target_id=target_id,
        text=text,
        subject=subject,
        key=key,
        scope=scope,
        topics=tuple(t.strip() for t in topics if t.strip()),
        sensitive=sensitive,
        consent=consent,
        origin=origin,
        expires_at=expires_at,
        correction=correction,
    )


def extract_conversation(
    messages: list[dict[str, str]],
    existing_facts: list[Fact],
    started_at: str,
) -> Optional[ExtractionOutput]:
    """Run the extractor once (with 1 retry on invalid JSON/schema).

    Returns None if both attempts fail so the gate leaves the conversation unprocessed.
    """
    system_prompt = load_extractor_system_prompt()
    user_prompt = build_extractor_user_prompt(messages, existing_facts, started_at)

    for attempt in range(2):
        prompt_to_send = user_prompt
        if attempt == 1:
            prompt_to_send = (
                user_prompt
                + "\n\nIMPORTANT: Your previous response was not valid JSON matching the schema. "
                "Output ONLY the raw JSON object with no markdown or extra text."
            )
        raw = llm.complete(system_prompt, prompt_to_send)
        parsed = parse_extraction_json(raw)
        if parsed is not None:
            return parsed

    return None
