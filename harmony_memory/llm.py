"""Provider-isolated LLM completion interface (Gemini + fake test provider)."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Callable, Optional

_DEFAULT_MODEL = "gemini-3.1-flash-lite"
_MAX_TRANSIENT_RETRIES = 4
_RETRY_BACKOFF_SECONDS = (2.0, 5.0, 10.0, 20.0)
_TRANSIENT_STATUS_CODES = frozenset({429, 500, 503, 504})
_STATUS_CODE_RE = re.compile(r"\b(429|500|503|504)\b")

_fake_responder: Optional[Callable[[str, str], str]] = None
_sleep_fn: Callable[[float], None] = time.sleep


class TransientLLMError(RuntimeError):
    """Raised when the LLM provider fails with a transient status (429/500/503/504)."""


# Alias kept for backwards compatibility
RateLimitError = TransientLLMError


def set_fake_responder(fn: Optional[Callable[[str, str], str]]) -> None:
    """Register a test callback for the fake provider (pass None to clear)."""
    global _fake_responder
    _fake_responder = fn


def _load_dotenv_if_needed() -> None:
    """Load GEMINI_API_KEY, HARMONY_MODEL, HARMONY_FALLBACK_MODEL from .env individually if unset."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return
    allowed = ("GEMINI_API_KEY", "HARMONY_MODEL", "HARMONY_FALLBACK_MODEL")
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if key not in allowed:
            continue
        if os.environ.get(key, "").strip():
            continue
        val = val.strip().strip("\"'")
        if val:
            os.environ[key] = val


def _extract_transient_status(exc: Exception) -> Optional[str]:
    """Return transient status label ('429', '500', '503', '504', 'UNAVAILABLE') or None."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if val in _TRANSIENT_STATUS_CODES:
            return str(val)
    msg = str(exc)
    match = _STATUS_CODE_RE.search(msg)
    if match:
        return match.group(1)
    if "UNAVAILABLE" in msg:
        return "UNAVAILABLE"
    if "RESOURCE_EXHAUSTED" in msg:
        return "429"
    return None


def _call_fake(system: str, user: str, *, model_override: Optional[str] = None) -> str:
    if _fake_responder is not None:
        return _fake_responder(system, user)
    return os.environ.get("HARMONY_FAKE_RESPONSE", "{}")


def _call_gemini(system: str, user: str, *, model_override: Optional[str] = None) -> str:
    _load_dotenv_if_needed()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing required environment variable: GEMINI_API_KEY")

    model = model_override or os.environ.get("HARMONY_MODEL", "").strip() or _DEFAULT_MODEL

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=0.0,
        response_mime_type="application/json",
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.MINIMAL,
        ),
    )
    response = client.models.generate_content(
        model=model,
        contents=user,
        config=config,
    )
    return response.text or ""


def complete(system: str, user: str) -> str:
    """Call the configured LLM provider and return the raw text response."""
    _load_dotenv_if_needed()
    provider = os.environ.get("HARMONY_LLM_PROVIDER", "gemini").strip().lower()
    caller = _call_fake if provider == "fake" else _call_gemini

    last_status: Optional[str] = None
    for attempt in range(_MAX_TRANSIENT_RETRIES + 1):
        try:
            return caller(system, user)
        except Exception as exc:
            status = _extract_transient_status(exc)
            if status is None:
                raise
            last_status = status
            if attempt >= _MAX_TRANSIENT_RETRIES:
                break
            delay = _RETRY_BACKOFF_SECONDS[attempt]
            _sleep_fn(delay)

    fallback_model = os.environ.get("HARMONY_FALLBACK_MODEL", "").strip()
    if fallback_model:
        try:
            return caller(system, user, model_override=fallback_model)
        except Exception as exc:
            fallback_status = _extract_transient_status(exc)
            if fallback_status is not None:
                raise TransientLLMError(
                    f"Provider failed with status {last_status} after {_MAX_TRANSIENT_RETRIES} retries "
                    f"and fallback failed with status {fallback_status}"
                ) from exc
            raise

    raise TransientLLMError(
        f"Provider failed with status {last_status} after {_MAX_TRANSIENT_RETRIES} retries"
    )
