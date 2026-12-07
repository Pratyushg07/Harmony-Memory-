"""Provider-isolated LLM completion interface (Gemini + fake test provider)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Optional

_DEFAULT_MODEL = "gemini-3.1-flash-lite"
_MAX_RATE_LIMIT_RETRIES = 3
_RETRY_BACKOFF_SECONDS = (1.0, 2.0, 4.0)

_fake_responder: Optional[Callable[[str, str], str]] = None
_sleep_fn: Callable[[float], None] = time.sleep


class RateLimitError(RuntimeError):
    """Raised when the LLM provider returns HTTP 429 / resource exhausted."""


def set_fake_responder(fn: Optional[Callable[[str, str], str]]) -> None:
    """Register a test callback for the fake provider (pass None to clear)."""
    global _fake_responder
    _fake_responder = fn


def _load_dotenv_if_needed() -> None:
    """Load GEMINI_API_KEY and HARMONY_MODEL from .env if not already set."""
    if os.environ.get("GEMINI_API_KEY"):
        return
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if key not in ("GEMINI_API_KEY", "HARMONY_MODEL"):
            continue
        if key in os.environ and os.environ[key]:
            continue
        val = val.strip().strip("\"'")
        if val:
            os.environ[key] = val


def _is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, RateLimitError):
        return True
    if getattr(exc, "code", None) == 429 or getattr(exc, "status_code", None) == 429:
        return True
    msg = str(exc)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


def _call_fake(system: str, user: str) -> str:
    if _fake_responder is not None:
        return _fake_responder(system, user)
    return os.environ.get("HARMONY_FAKE_RESPONSE", "{}")


def _call_gemini(system: str, user: str) -> str:
    _load_dotenv_if_needed()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing required environment variable: GEMINI_API_KEY")

    model = os.environ.get("HARMONY_MODEL", "").strip() or _DEFAULT_MODEL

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
    provider = os.environ.get("HARMONY_LLM_PROVIDER", "gemini").strip().lower()
    caller = _call_fake if provider == "fake" else _call_gemini

    for attempt in range(_MAX_RATE_LIMIT_RETRIES + 1):
        try:
            return caller(system, user)
        except Exception as exc:
            if not _is_rate_limit_error(exc):
                raise
            if attempt >= _MAX_RATE_LIMIT_RETRIES:
                raise RateLimitError(
                    f"Rate limit (429) persisted after {_MAX_RATE_LIMIT_RETRIES} retries"
                ) from exc
            delay = _RETRY_BACKOFF_SECONDS[min(attempt, len(_RETRY_BACKOFF_SECONDS) - 1)]
            _sleep_fn(delay)

    raise RuntimeError("Unreachable")
