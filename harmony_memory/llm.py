"""Provider-isolated LLM completion interface (Gemini, Groq, any OpenAI-compatible API, and a fake)."""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .config import (
    ABORT_KEY_REJECTED,
    ABORT_MISSING_KEY,
    ABORT_PROVIDER_UNAVAILABLE,
    ABORT_RATE_LIMITED,
    ABORT_REQUEST_REJECTED,
    ABORT_TIMEOUT,
)
from .problems import MISSING_KEY_MESSAGE

logger = logging.getLogger("harmony_memory.llm")

PROVIDERS: tuple[str, ...] = ("gemini", "groq", "openai_compat", "fake")

# Model used when HARMONY_MODEL is not set (or, for a fallback provider, when
# HARMONY_FALLBACK_MODEL is not set). HARMONY_MODEL only ever applies to the main provider.
_DEFAULT_MODELS = {
    "gemini": "gemini-3.1-flash-lite",
    "groq": "openai/gpt-oss-120b",
    # openai_compat has no default: the model name belongs to whichever server HARMONY_OPENAI_BASE_URL
    # points at, so HARMONY_MODEL (main) or HARMONY_FALLBACK_MODEL (fallback) must name it.
    "openai_compat": "",
    "fake": "fake",
}
_DEFAULT_MODEL = _DEFAULT_MODELS["gemini"]  # kept for older imports

_GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

# Plan for one complete() call (this layer is the ONLY retry layer; SDK retries are off):
#   for each stage (main provider+model, then the fallback pair if one is configured):
#       attempt 1 -> on a transient failure wait 2 s -> attempt 2 -> on failure, next stage
#   -> then give up. Transient = timeout, 429, 500, 503, 504. Other errors are raised at once.
# Worst case with the defaults: 2 stages x (20 s + 2 s + 20 s) = 84 s. Normal case: a few seconds.
_DEFAULT_REQUEST_TIMEOUT_SECONDS = 20.0
# Gemini rejects any deadline under 10 s with 400 INVALID_ARGUMENT, so never send less.
_MIN_REQUEST_TIMEOUT_SECONDS = 10.0
_ATTEMPTS_PER_MODEL = 2
_RETRY_WAIT_SECONDS = 2.0
# After a 429 (rate limit) wait the delay the provider asked for (Retry-After header, or the
# "try again in 12.03s" in the error) plus 1 s, never less than 5 s and never more than 65 s; if
# it gave no number wait 30 s. If the request is larger than the limit itself (Requested above
# Limit) retrying cannot help, so the stage is abandoned at once with no wait. If every provider
# stays rate limited the call fails with TransientLLMError, which the extractor reports as
# rate_limited, so the replay runner can try that conversation again in a later pass.
_DEFAULT_RATE_LIMIT_WAIT_SECONDS = 30.0
_RATE_LIMIT_EXTRA_SECONDS = 1.0
_MIN_RATE_LIMIT_WAIT_SECONDS = 5.0
_MAX_RATE_LIMIT_WAIT_SECONDS = 65.0
# A request always gets the full timeout. If less than a full timeout is left in this budget
# (or less than wait + a full timeout before a retry), that attempt is skipped, never shortened.
_TOTAL_BUDGET_SECONDS = 90.0

# HARMONY_MAX_RPM: at most this many requests per minute to each provider, by spacing request
# starts 60 / RPM seconds apart. Unset, empty, zero or invalid = no limit; never below 1.
_MIN_MAX_RPM = 1.0

_TRANSIENT_STATUS_CODES = frozenset({429, 500, 503, 504})
_KEY_REJECTED_STATUS_CODES = frozenset({401, 403})
_STATUS_CODE_RE = re.compile(r"\b(429|500|503|504)\b")

_fake_responder: Optional[Callable[[str, str], str]] = None
_sleep_fn: Callable[[float], None] = time.sleep
_clock: Callable[[], float] = time.monotonic
# When the last request to each provider started (for HARMONY_MAX_RPM). Retries count too.
_last_request_at: dict[str, float] = {}


class MissingKeyError(RuntimeError):
    """No API key (or, for openai_compat, no base URL) is set. The message says what to do and
    never contains a value. variables names what is missing when the generic text would not
    say it (openai_compat); it is empty for Gemini and Groq."""

    def __init__(self, message: str = "", *, variables: str = "") -> None:
        super().__init__(message)
        self.variables = variables


class KeyRejectedError(RuntimeError):
    """The provider answered 401 or 403. The message holds the provider name and status only:
    never the key, any part of it, or the provider's own error text."""

    def __init__(self, provider: str, status: int) -> None:
        self.provider = provider
        self.status = status
        self.cause = f"{provider}: HTTP {status}"
        super().__init__(f"API key rejected by {provider} (HTTP {status})")


def _clean_error_type(value: object) -> str:
    """A provider's short error code or type (invalid_request_error, INVALID_ARGUMENT) reduced to
    letters, digits and _.- : never any of the provider's message text."""
    return re.sub(r"[^A-Za-z0-9_.-]", "", value)[:60] if isinstance(value, str) else ""


def _rejected_cause(provider: str, status: int, error_type: str = "") -> str:
    where = f"{provider}: " if provider else ""
    return f"{where}HTTP {status}" + (f" ({error_type})" if error_type else "")


class TransientLLMError(RuntimeError):
    """Raised when the provider keeps failing with a transient error (timeout/429/500/503/504).

    category is one of rate_limited, timeout, provider_unavailable (config.py); cause is a short,
    content-free text such as "503 (groq:openai/gpt-oss-120b, 2 tries)". Without an explicit
    category it is read from the message.
    """

    def __init__(self, message: str = "", *, category: Optional[str] = None, cause: str = "") -> None:
        super().__init__(message)
        if category is None:
            if re.search(r"\b429\b|RESOURCE_EXHAUSTED", message):
                category = ABORT_RATE_LIMITED
            elif "timeout" in message.lower():
                category = ABORT_TIMEOUT
            else:
                category = ABORT_PROVIDER_UNAVAILABLE
        self.category = category
        self.cause = cause or message.removeprefix("Provider failed: ")


# Alias kept for backwards compatibility
RateLimitError = TransientLLMError


@dataclass(frozen=True)
class RateLimitInfo:
    """Numbers read from a 429 message such as "Rate limit reached ... on tokens per minute
    (TPM): Limit 8000, Used 6409, Requested 3195. Please try again in 12.03s." Only numbers and
    the short kind are kept, never the text. kind is TPM, TPD, RPM, RPD or "other"."""

    delay: Optional[float] = None
    limit: Optional[int] = None
    used: Optional[int] = None
    requested: Optional[int] = None
    kind: str = "other"


class ProviderHTTPError(RuntimeError):
    """An HTTP error answer from a provider. Carries the status and any Retry-After seconds.

    The message holds the status and the provider's short error type only: never the
    response body, the prompt or the key. rate_info holds the numbers read from a 429 body.
    """

    def __init__(
        self,
        message: str,
        *,
        code: int,
        retry_after: Optional[float] = None,
        rate_info: Optional[RateLimitInfo] = None,
        error_type: str = "",
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retry_after = retry_after
        self.rate_info = rate_info
        self.error_type = error_type


def set_fake_responder(fn: Optional[Callable[[str, str], str]]) -> None:
    """Register a test callback for the fake provider (pass None to clear)."""
    global _fake_responder
    _fake_responder = fn


def _load_dotenv_if_needed() -> None:
    """Load the known HARMONY_*/API-key settings from .env individually if unset in the environment."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return
    allowed = (
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "HARMONY_OPENAI_API_KEY",
        "HARMONY_OPENAI_BASE_URL",
        "HARMONY_LLM_PROVIDER",
        "HARMONY_MODEL",
        "HARMONY_FALLBACK_PROVIDER",
        "HARMONY_FALLBACK_MODEL",
        "HARMONY_REQUEST_TIMEOUT",
        "HARMONY_MAX_RPM",
    )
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


def _request_timeout() -> float:
    """Per-request timeout in seconds: HARMONY_REQUEST_TIMEOUT if valid, else 20; never below 10."""
    raw = os.environ.get("HARMONY_REQUEST_TIMEOUT", "").strip()
    value = _DEFAULT_REQUEST_TIMEOUT_SECONDS
    if raw:
        try:
            parsed = float(raw)
            if parsed == parsed and parsed != float("inf"):  # reject nan and inf
                value = parsed
        except ValueError:
            pass
    return max(value, _MIN_REQUEST_TIMEOUT_SECONDS)


def _request_spacing() -> Optional[float]:
    """Seconds between request starts implied by HARMONY_MAX_RPM, or None for no limit."""
    raw = os.environ.get("HARMONY_MAX_RPM", "").strip()
    if not raw:
        return None
    try:
        rpm = float(raw)
    except ValueError:
        return None
    if not (0 < rpm < float("inf")):  # rejects zero, negatives, nan and inf
        return None
    return 60.0 / max(rpm, _MIN_MAX_RPM)


def _pace_wait(provider: str, spacing: Optional[float], now: float) -> float:
    """Seconds to wait before the next request to this provider may start."""
    last = _last_request_at.get(provider)
    if spacing is None or last is None:
        return 0.0
    return max(0.0, last + spacing - now)


def _is_timeout(exc: BaseException) -> bool:
    """True for a request timeout from any HTTP stack (builtin, httpx, requests, grpc)."""
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen and len(seen) < 5:
        seen.add(id(cur))
        if isinstance(cur, TimeoutError):
            return True
        if any("timeout" in cls.__name__.lower() for cls in type(cur).__mro__):
            return True
        msg = str(cur).lower()
        if "timed out" in msg or "deadline_exceeded" in msg or "deadline exceeded" in msg:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _http_status(exc: BaseException) -> Optional[int]:
    """The HTTP status carried by the exception (SDK errors set .code), if any."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and 100 <= val <= 599:
            return val
    return None


def _error_type_of(exc: BaseException) -> str:
    """The provider's short error code or type from an exception, cleaned. For Groq and the
    OpenAI-compatible provider that is error.type; for Gemini the status word (INVALID_ARGUMENT).
    Never the provider's message."""
    cleaned = _clean_error_type(getattr(exc, "error_type", None))
    if cleaned:
        return cleaned
    status = getattr(exc, "status", None)  # Gemini: a single word such as INVALID_ARGUMENT
    if isinstance(status, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,59}", status):
        return status
    return ""


def _is_rejected_status(status: Optional[int]) -> bool:
    """A 4xx that is not a key problem (401, 403) and not a rate limit (429)."""
    return (
        status is not None
        and 400 <= status < 500
        and status not in _KEY_REJECTED_STATUS_CODES
        and status != 429
    )


def _extract_transient_status(exc: Exception) -> Optional[str]:
    """Return 'timeout', '429', '500', '503', '504', 'UNAVAILABLE' for a transient error, else None.

    An exception that carries a definite non-transient HTTP status (e.g. 400) is never
    transient, whatever its message or its cause chain says.
    """
    status = _http_status(exc)
    if status is not None:
        return str(status) if status in _TRANSIENT_STATUS_CODES else None
    if _is_timeout(exc):
        return "timeout"
    msg = str(exc)
    match = _STATUS_CODE_RE.search(msg)
    if match:
        return match.group(1)
    if "UNAVAILABLE" in msg:
        return "UNAVAILABLE"
    if "RESOURCE_EXHAUSTED" in msg:
        return "429"
    return None


def _outcome_label(exc: Exception) -> str:
    """Short, content-free label for a failed call: 'timeout', an HTTP status, or the error type."""
    transient = _extract_transient_status(exc)
    if transient is not None:
        return transient
    status = _http_status(exc)
    if status is not None:
        return str(status)
    return type(exc).__name__


_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)(?![a-z])", re.IGNORECASE)
_RETRY_IN_RE = re.compile(
    r"(?:try again|retry)\s+in\s+((?:\d+(?:\.\d+)?\s*(?:ms|h|m|s)\s*)+)"
    r"|retry_?delay\W+((?:\d+(?:\.\d+)?\s*(?:ms|h|m|s)\s*)+)",
    re.IGNORECASE,
)
_UNIT_SECONDS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def _retry_delay_from_text(text: object) -> Optional[float]:
    """Seconds named by 'try again in 7.2s', 'retry in 18s', 'retryDelay: 18s', '1m3.5s'; else None."""
    if not isinstance(text, str):
        return None
    match = _RETRY_IN_RE.search(text[:2000])
    if match is None:
        return None
    duration = match.group(1) or match.group(2)
    total = sum(float(n) * _UNIT_SECONDS[u.lower()] for n, u in _DURATION_PART_RE.findall(duration))
    return total if 0 <= total < float("inf") else None


_KIND_RE = re.compile(r"\((TPM|TPD|RPM|RPD)\)", re.IGNORECASE)
_LIMIT_RE = re.compile(r"\bLimit\s+(\d{1,12})\b", re.IGNORECASE)
_USED_RE = re.compile(r"\bUsed\s+(\d{1,12})\b", re.IGNORECASE)
_REQUESTED_RE = re.compile(r"\bRequested\s+(\d{1,12})\b", re.IGNORECASE)


def _parse_rate_limit_text(text: object) -> RateLimitInfo:
    """Read the delay, Limit/Used/Requested numbers and kind out of a 429 message."""
    if not isinstance(text, str):
        return RateLimitInfo()
    head = text[:2000]

    def number(pattern: "re.Pattern[str]") -> Optional[int]:
        match = pattern.search(head)
        return int(match.group(1)) if match else None

    kind_match = _KIND_RE.search(head)
    return RateLimitInfo(
        delay=_retry_delay_from_text(head),
        limit=number(_LIMIT_RE),
        used=number(_USED_RE),
        requested=number(_REQUESTED_RE),
        kind=kind_match.group(1).upper() if kind_match else "other",
    )


def _rate_limit_info(exc: BaseException) -> RateLimitInfo:
    """Numbers for a 429: from rate_info on the error if it has one, else from its message."""
    info = getattr(exc, "rate_info", None)
    if isinstance(info, RateLimitInfo):
        return info
    return _parse_rate_limit_text(str(exc))


def _request_exceeds_limit(info: RateLimitInfo) -> bool:
    """True when the request alone is larger than the limit: no wait can make it fit."""
    return info.limit is not None and info.requested is not None and info.requested > info.limit


def _wait_before_retry(exc: Exception) -> float:
    """Seconds to wait before the next attempt on the same provider.

    Normally 2 s. After a 429: the delay the provider gave (Retry-After on the error, else the
    "try again in ..." in the message) plus 1 s, at least 5 s and at most 65 s; 30 s if it gave
    no number.
    """
    if _extract_transient_status(exc) != "429":
        return _RETRY_WAIT_SECONDS
    delay: Optional[float] = None
    retry_after = getattr(exc, "retry_after", None)
    if (
        isinstance(retry_after, (int, float))
        and not isinstance(retry_after, bool)
        and 0 <= retry_after < float("inf")  # false for nan, negatives and inf
    ):
        delay = float(retry_after)
    if delay is None:
        delay = _rate_limit_info(exc).delay
    if delay is None:
        delay = _DEFAULT_RATE_LIMIT_WAIT_SECONDS - _RATE_LIMIT_EXTRA_SECONDS  # 30 s in total
    return max(_MIN_RATE_LIMIT_WAIT_SECONDS,
               min(delay + _RATE_LIMIT_EXTRA_SECONDS, _MAX_RATE_LIMIT_WAIT_SECONDS))


_MAX_LOGGED_ERROR_CHARS = 300
_MAX_SCRUBBED_INPUT_CHARS = 2000  # scrub this much, then cut to the logged length
_FRAGMENT_CHARS = 32  # a run this long that also appears in the request counts as request content
_SECRET_PATTERNS = (
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+"),
    re.compile(r"\bgsk_[A-Za-z0-9]+"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    # key=..., "api_key": ..., token: ..., authorization=... (a name followed by = or :)
    re.compile(r"""(?i)\b(api[_-]?key|key|token|authorization)(["']?\s*[=:]\s*["']?)[^\s&,;'"}]+"""),
)
_SECRET_ENV_VARS = ("GEMINI_API_KEY", "GROQ_API_KEY", "HARMONY_OPENAI_API_KEY")
# user:password@ inside any URL
_URL_CREDENTIALS_RE = re.compile(r"(?i)(\b[a-z][a-z0-9+.-]*://)[^/\s@]+@")


def _base_url_secrets() -> list[str]:
    """Pieces of HARMONY_OPENAI_BASE_URL that must never reach a log: the whole value (it may carry
    credentials or a token in its query), the user name, the password and the query string."""
    base = os.environ.get("HARMONY_OPENAI_BASE_URL", "").strip()
    if not base:
        return []
    pieces = [base]
    try:
        parsed = urllib.parse.urlsplit(base)
        pieces += [parsed.password or "", parsed.username or "", parsed.query]
    except ValueError:
        pass
    return [piece for piece in pieces if len(piece) >= 4]


def _scrub_error_text(exc: BaseException, *request_texts: str) -> str:
    """The exception's message as one short line, with API keys and request content removed.

    Removed: the configured API keys, the configured base URL's credentials (and the URL itself
    when it carries any), any user:password@ in a URL, key-looking tokens (Bearer ..., gsk_..., AIza..., key=...),
    the prompts themselves, and any 32+ character run copied from them. The result is cut to
    300 characters. Meant for logs only.
    """
    text = str(exc)[:_MAX_SCRUBBED_INPUT_CHARS]
    for var in _SECRET_ENV_VARS:
        secret = os.environ.get(var, "").strip()
        if len(secret) >= 6:
            text = text.replace(secret, "[key]")
    for piece in _base_url_secrets():
        text = text.replace(piece, "[base-url]")
    text = _URL_CREDENTIALS_RE.sub(r"\1[credentials]@", text)
    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 2:
            text = pattern.sub(lambda m: f"{m.group(1)}{m.group(2)}[key]", text)
        else:
            text = pattern.sub("[key]", text)

    sources = [t for t in request_texts if isinstance(t, str) and len(t) >= 8]
    for source in sources:
        text = text.replace(source, "[request content]")
    if sources and len(text) >= _FRAGMENT_CHARS:
        covered = [False] * len(text)
        for i in range(len(text) - _FRAGMENT_CHARS + 1):
            fragment = text[i : i + _FRAGMENT_CHARS]
            if any(fragment in source for source in sources):
                for j in range(i, i + _FRAGMENT_CHARS):
                    covered[j] = True
        if any(covered):
            out: list[str] = []
            previous = False
            for ch, hidden in zip(text, covered):
                if hidden:
                    if not previous:
                        out.append("[request content]")
                else:
                    out.append(ch)
                previous = hidden
            text = "".join(out)

    text = " ".join(text.split())  # one line
    if len(text) > _MAX_LOGGED_ERROR_CHARS:
        text = text[: _MAX_LOGGED_ERROR_CHARS - 3] + "..."
    return text


@functools.lru_cache(maxsize=1)
def _ssl_context() -> Optional[ssl.SSLContext]:
    """TLS settings for the Groq request: certifi's CA bundle, like the Gemini SDK's HTTP client.

    Python's own default can have no usable CA certificates (typical for a macOS Python), which
    fails every HTTPS request at once with CERTIFICATE_VERIFY_FAILED while curl and httpx work.
    An explicit SSL_CERT_FILE / SSL_CERT_DIR wins, and without certifi the default is kept.
    """
    if os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
        return None
    try:
        import certifi
    except ImportError:
        return None
    return ssl.create_default_context(cafile=certifi.where())


def _model_for(provider: str, model_override: Optional[str]) -> str:
    """The model a provider call uses: the explicit override, else HARMONY_MODEL, else its default."""
    return model_override or os.environ.get("HARMONY_MODEL", "").strip() or _DEFAULT_MODELS[provider]


def _call_fake(
    system: str,
    user: str,
    *,
    model_override: Optional[str] = None,
    timeout: float = _DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> str:
    if _fake_responder is not None:
        return _fake_responder(system, user)
    return os.environ.get("HARMONY_FAKE_RESPONSE", "{}")


def _call_gemini(
    system: str,
    user: str,
    *,
    model_override: Optional[str] = None,
    timeout: float = _DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> str:
    _load_dotenv_if_needed()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise MissingKeyError(MISSING_KEY_MESSAGE)

    model = _model_for("gemini", model_override)

    from google import genai
    from google.genai import types

    # HttpOptions.timeout is in milliseconds and applies to this one HTTP request. Gemini
    # refuses deadlines under 10 s, so clamp here too, whatever the caller passed.
    timeout = max(timeout, _MIN_REQUEST_TIMEOUT_SECONDS)
    http_kwargs: dict = {"timeout": int(timeout * 1000)}
    # Turn off the SDK's own retry layer (tenacity): complete() is the only place that retries.
    retry_options_cls = getattr(types, "HttpRetryOptions", None)
    if retry_options_cls is not None:
        http_kwargs["retry_options"] = retry_options_cls(attempts=1)

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(**http_kwargs))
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


def _parse_retry_after(value: object) -> Optional[float]:
    """Retry-After as seconds, or None if absent or not a plain number (dates are ignored)."""
    if not isinstance(value, str):
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return seconds if 0 <= seconds < float("inf") else None


def _groq_error(exc: urllib.error.HTTPError) -> ProviderHTTPError:
    """Turn an HTTP error answer into ProviderHTTPError, keeping only status, type, Retry-After."""
    err_type = ""
    rate_info = RateLimitInfo()
    try:
        error = json.loads(exc.read().decode("utf-8", errors="replace"))["error"]
        rate_info = _parse_rate_limit_text(error.get("message"))  # before the type: it may be absent
        raw_type = error.get("type")
        if isinstance(raw_type, str):
            err_type = re.sub(r"[^A-Za-z0-9_.-]", "", raw_type)[:60]
    except Exception:  # noqa: BLE001 - the body is optional detail, never required
        pass
    finally:
        exc.close()
    retry_after = _parse_retry_after(exc.headers.get("retry-after")) if exc.headers else None
    if retry_after is None:
        retry_after = rate_info.delay  # only numbers are kept; the message text is dropped
    label = f"Groq API error {exc.code}" + (f" ({err_type})" if err_type else "")
    return ProviderHTTPError(
        label, code=exc.code, retry_after=retry_after, rate_info=rate_info, error_type=err_type
    )


def _call_groq(
    system: str,
    user: str,
    *,
    model_override: Optional[str] = None,
    timeout: float = _DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> str:
    """One request to Groq's OpenAI-compatible chat API, with no hidden SDK retries."""
    _load_dotenv_if_needed()
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise MissingKeyError(MISSING_KEY_MESSAGE)

    payload = json.dumps(
        {
            "model": _model_for("groq", model_override),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        _GROQ_CHAT_URL,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "harmony-memory/0.1",  # the default Python-urllib agent is often blocked
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=_ssl_context()) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        raise _groq_error(exc) from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise TimeoutError("Groq request timed out") from None
        # The reason (certificate, DNS, refused, proxy...) is what tells you what is wrong, and it
        # holds no key or request content, so keep it in the message.
        raise ConnectionError(
            f"Groq connection failed ({type(exc.reason).__name__}: {exc.reason})"
        ) from None

    try:
        content = json.loads(raw)["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise RuntimeError("Unexpected response shape from Groq") from None
    return content if isinstance(content, str) else ""


def _openai_error(exc: BaseException) -> ProviderHTTPError:
    """Turn an openai library status error into ProviderHTTPError: status, short type, Retry-After
    and the numbers of a 429. The provider's message text, the body and the URL are dropped."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    message = None
    err_type = ""
    if isinstance(body, dict):
        message = body.get("message")
        raw_type = body.get("type")
        if isinstance(raw_type, str):
            err_type = re.sub(r"[^A-Za-z0-9_.-]", "", raw_type)[:60]
    rate_info = _parse_rate_limit_text(message)

    retry_after: Optional[float] = None
    try:
        headers = exc.response.headers  # type: ignore[attr-defined]
        retry_after = _parse_retry_after(headers.get("retry-after"))
        if retry_after is None:
            ms = _parse_retry_after(headers.get("retry-after-ms"))
            retry_after = ms / 1000.0 if ms is not None else None
    except Exception:  # noqa: BLE001 - headers are optional detail
        pass
    if retry_after is None:
        retry_after = rate_info.delay

    code = _http_status(exc) or 500
    label = f"OpenAI-compatible API error {code}" + (f" ({err_type})" if err_type else "")
    return ProviderHTTPError(
        label, code=code, retry_after=retry_after, rate_info=rate_info, error_type=err_type
    )


def _call_openai_compat(
    system: str,
    user: str,
    *,
    model_override: Optional[str] = None,
    timeout: float = _DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> str:
    """One chat request to any OpenAI-compatible server through the openai library.

    Needs HARMONY_OPENAI_API_KEY and HARMONY_OPENAI_BASE_URL (environment first, then .env) and a
    model name (HARMONY_MODEL for the main provider, HARMONY_FALLBACK_MODEL for the fallback). The
    library's own retries are off: complete() is the only retry layer. Neither the key nor the base
    URL is ever put in a message or a log line.
    """
    _load_dotenv_if_needed()
    api_key = os.environ.get("HARMONY_OPENAI_API_KEY", "").strip()
    base_url = os.environ.get("HARMONY_OPENAI_BASE_URL", "").strip()
    missing = [
        name for name, value in (("HARMONY_OPENAI_API_KEY", api_key), ("HARMONY_OPENAI_BASE_URL", base_url))
        if not value
    ]
    if missing:
        names = " and ".join(missing)
        raise MissingKeyError(
            f"{names} {'is' if len(missing) == 1 else 'are'} not set. "
            "Add it to .env or the environment; see the README.",
            variables=names,
        )
    model = _model_for("openai_compat", model_override)
    if not model:
        raise RuntimeError("No model named for openai_compat: set HARMONY_MODEL (or HARMONY_FALLBACK_MODEL)")

    try:
        import openai
    except ImportError:
        raise RuntimeError(
            "The openai package is not installed; the openai_compat provider needs it (pip install openai)"
        ) from None

    try:
        client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
    except openai.APIStatusError as exc:
        raise _openai_error(exc) from None
    except openai.APITimeoutError:
        raise TimeoutError("OpenAI-compatible request timed out") from None
    except openai.APIConnectionError as exc:
        # The underlying reason (certificate, DNS, refused...) says what is wrong; scrubbed so it
        # holds no key and no credentials from the base URL.
        reason = _scrub_error_text(exc.__cause__ or exc)
        raise ConnectionError(f"OpenAI-compatible connection failed ({reason})") from None

    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        raise RuntimeError("Unexpected response shape from the OpenAI-compatible provider") from None
    return content if isinstance(content, str) else ""


def _caller_for(provider: str) -> Callable[..., str]:
    """The request function for a provider, looked up at call time so tests can patch it."""
    if provider == "gemini":
        return _call_gemini
    if provider == "groq":
        return _call_groq
    if provider == "openai_compat":
        return _call_openai_compat
    return _call_fake


@dataclass(frozen=True)
class _Stage:
    provider: str
    model_name: str  # what the log line shows
    model_override: Optional[str]  # None = the provider call resolves HARMONY_MODEL / its default


def _check_provider(name: str, variable: str) -> str:
    provider = name.strip().lower()
    if provider not in PROVIDERS:
        raise RuntimeError(f"Unsupported {variable}: use one of {', '.join(PROVIDERS)}")
    return provider


def _build_stages() -> list[_Stage]:
    """Main provider+model first, then the fallback pair if one is configured and different.

    HARMONY_FALLBACK_PROVIDER defaults to the main provider; HARMONY_FALLBACK_MODEL defaults to
    that provider's own default model when the provider differs (HARMONY_MODEL names a model of
    the main provider, so it is never reused). A fallback identical to the main stage is dropped.
    """
    provider = _check_provider(os.environ.get("HARMONY_LLM_PROVIDER", "gemini"), "HARMONY_LLM_PROVIDER")
    primary = _Stage(provider, _model_for(provider, None), None)
    if not primary.model_name:
        raise RuntimeError(f"HARMONY_MODEL must name the model for {provider} (it has no default model)")
    stages = [primary]

    fb_provider_raw = os.environ.get("HARMONY_FALLBACK_PROVIDER", "").strip()
    fb_model = os.environ.get("HARMONY_FALLBACK_MODEL", "").strip()
    if fb_provider_raw or fb_model:
        fb_provider = (
            _check_provider(fb_provider_raw, "HARMONY_FALLBACK_PROVIDER") if fb_provider_raw else provider
        )
        if not fb_model and fb_provider != provider:
            fb_model = _DEFAULT_MODELS[fb_provider]
            if not fb_model:
                raise RuntimeError(
                    f"HARMONY_FALLBACK_MODEL must name the model for {fb_provider} (it has no default model)"
                )
        if fb_model and (fb_provider, fb_model) != (primary.provider, primary.model_name):
            stages.append(_Stage(fb_provider, fb_model, fb_model))
    return stages


def main_model_label() -> str:
    """'provider:model' of the main stage (for cache keys and reports). Never includes a key."""
    _load_dotenv_if_needed()
    stage = _build_stages()[0]
    return f"{stage.provider}:{stage.model_name}"


def _timed_call(
    caller: Callable[..., str],
    system: str,
    user: str,
    *,
    stage: _Stage,
    timeout: float,
) -> str:
    """Make one provider request and log one line: provider, model, seconds taken, outcome.

    A failed call also logs the error message, scrubbed of API keys and request content (see
    _scrub_error_text). Prompts and responses are never logged.
    """
    started = _clock()
    try:
        if stage.model_override is None:
            result = caller(system, user, timeout=timeout)
        else:
            result = caller(system, user, model_override=stage.model_override, timeout=timeout)
    except Exception as exc:
        if _extract_transient_status(exc) == "429":
            # A rate-limit message is never logged; complete() logs its numbers as integers.
            logger.info(
                "llm_call provider=%s model=%s seconds=%.1f outcome=%s",
                stage.provider, stage.model_name, _clock() - started, _outcome_label(exc),
            )
            raise
        logger.info(
            "llm_call provider=%s model=%s seconds=%.1f outcome=%s error=%r",
            stage.provider,
            stage.model_name,
            _clock() - started,
            _outcome_label(exc),
            _scrub_error_text(exc, system, user),
        )
        raise
    logger.info(
        "llm_call provider=%s model=%s seconds=%.1f outcome=ok",
        stage.provider,
        stage.model_name,
        _clock() - started,
    )
    return result


def complete(system: str, user: str) -> str:
    """Call the configured LLM provider and return the raw text response.

    HARMONY_LLM_PROVIDER picks the provider (gemini, groq, openai_compat or fake). Each stage (the main
    provider+model, then the optional HARMONY_FALLBACK_PROVIDER / HARMONY_FALLBACK_MODEL pair)
    gets at most 2 attempts with a 2 s wait between them. Every request gets the full timeout
    (20 s, or HARMONY_REQUEST_TIMEOUT, never below 10 s). Only timeouts and 429/500/503/504
    move on to the next attempt or stage; any other error is raised at once. After a 429 the
    wait is the delay the provider asked for plus 1 s (5 s to 65 s), or 30 s if it gave none;
    if the request is larger than the limit, the next provider is tried at once.
    HARMONY_MAX_RPM, if set, spaces request starts to each provider 60 / RPM seconds apart.
    Raises TransientLLMError when every attempt failed or the time budget ran out.
    """
    _load_dotenv_if_needed()
    stages = _build_stages()
    timeout = _request_timeout()

    spacing = _request_spacing()
    deadline = _clock() + _TOTAL_BUDGET_SECONDS
    failures: list[str] = []
    seen_statuses: set[str] = set()

    for stage in stages:
        caller = _caller_for(stage.provider)
        last_status: Optional[str] = None
        request_too_large = False
        wait = _RETRY_WAIT_SECONDS
        tries = 0
        for attempt in range(_ATTEMPTS_PER_MODEL):
            now = _clock()
            left = deadline - now
            pace = _pace_wait(stage.provider, spacing, now)
            # Before a retry the normal wait and the rate-limit spacing overlap: wait the longer.
            pause = pace if attempt == 0 else max(wait, pace)
            if left < pause + timeout:
                break  # no room for the pause plus a full request: skip, never shorten
            if pause > 0:
                if pace > 0:
                    logger.info("llm_pace provider=%s seconds=%.1f", stage.provider, pause)
                _sleep_fn(pause)
            _last_request_at[stage.provider] = _clock()
            tries += 1
            try:
                return _timed_call(caller, system, user, stage=stage, timeout=timeout)
            except Exception as exc:
                status = _extract_transient_status(exc)
                if status is None:
                    http_status = _http_status(exc)
                    if http_status in _KEY_REJECTED_STATUS_CODES:
                        _log_rejected_key(stage, http_status)
                        raise KeyRejectedError(stage.provider, http_status) from None
                    raise
                last_status = status
                seen_statuses.add(status)
                wait = _wait_before_retry(exc)
                if status == "429":
                    info = _rate_limit_info(exc)
                    too_large = _request_exceeds_limit(info)
                    _log_rate_limit(stage, info, 0.0 if too_large else wait)
                    if too_large:
                        # The request alone is bigger than the limit: waiting and retrying the
                        # same request cannot work. Go to the next provider now.
                        logger.warning(
                            "llm_request_too_large provider=%s model=%s limit=%d requested=%d "
                            "action=next_provider_without_waiting",
                            stage.provider, stage.model_name, info.limit, info.requested,
                        )
                        request_too_large = True
                        break
        where = f"{stage.provider}:{stage.model_name}"
        if last_status is not None:
            note = ", request larger than the limit" if request_too_large else ""
            failures.append(f"{last_status} ({where}, {tries} {'try' if tries == 1 else 'tries'}{note})")
        else:
            failures.append(f"no time left ({where})")

    # One category for the whole call: a 429 anywhere wins (that is the one to wait out), then
    # all-timeouts, otherwise the provider was unavailable.
    if "429" in seen_statuses:
        category = ABORT_RATE_LIMITED
    elif seen_statuses and seen_statuses == {"timeout"}:
        category = ABORT_TIMEOUT
    else:
        category = ABORT_PROVIDER_UNAVAILABLE
    cause = "; ".join(failures)
    raise TransientLLMError("Provider failed: " + cause, category=category, cause=cause)


def _log_rate_limit(stage: "_Stage", info: RateLimitInfo, wait: float) -> None:
    """One line for a 429: kind and the three integers from the message. Never the message."""

    def show(value: Optional[int]) -> str:
        return str(int(value)) if value is not None else "-"

    logger.warning(
        "llm_rate_limited provider=%s model=%s kind=%s limit=%s used=%s requested=%s wait=%.1f",
        stage.provider, stage.model_name, info.kind, show(info.limit), show(info.used),
        show(info.requested), wait,
    )


def _log_rejected_key(stage: "_Stage", status: int) -> None:
    logger.error("llm_key_rejected provider=%s status=%s", stage.provider, status)


def classify_failure(exc: BaseException) -> tuple[str, str]:
    """(category, cause) for an exception raised by complete(). The cause never has content."""
    if isinstance(exc, MissingKeyError):
        return ABORT_MISSING_KEY, exc.variables
    if isinstance(exc, KeyRejectedError):
        return ABORT_KEY_REJECTED, exc.cause
    if isinstance(exc, TransientLLMError):
        return exc.category or ABORT_PROVIDER_UNAVAILABLE, exc.cause
    http_status = _http_status(exc) if isinstance(exc, Exception) else None
    if _is_rejected_status(http_status):  # a 4xx: complete() raises it unchanged, at once, no retry
        return ABORT_REQUEST_REJECTED, _rejected_cause("", http_status, _error_type_of(exc))  # type: ignore[arg-type]
    status = _extract_transient_status(exc) if isinstance(exc, Exception) else None
    if status == "429" or status == "RESOURCE_EXHAUSTED":
        return ABORT_RATE_LIMITED, status
    if status == "timeout":
        return ABORT_TIMEOUT, "timeout"
    return ABORT_PROVIDER_UNAVAILABLE, _outcome_label(exc) if isinstance(exc, Exception) else type(exc).__name__
