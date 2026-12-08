"""Live conversations: when one has ended, and how its extraction runs (exactly once).

A conversation ends when (a) the code calls end_conversation(), (b) it has been idle for
HARMONY_IDLE_MINUTES (default 30), or (c) the sweep finds it (harmony_memory.sweep). Its messages
live in SQLite only until the extraction has succeeded; then they are wiped.

Every public function here opens its own database connection and closes it before returning, so
a web server can call them from several threads. Nothing here logs message or fact text.
"""

from __future__ import annotations

import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Optional

from .extractor import extract_with_detail
from .gate import apply_extraction_run
from .models import ExtractionOutput
from .store import FactStore, parse_iso

logger = logging.getLogger("harmony_memory.lifecycle")

DEFAULT_IDLE_MINUTES = 30.0
# A claim that is older than this belongs to a process that died; another caller may take it over.
CLAIM_STALE_SECONDS = 600.0
# The sweep gives up on a conversation after this many failed extractions (HARMONY_MAX_EXTRACT_ATTEMPTS).
DEFAULT_MAX_ATTEMPTS = 5

STATUS_PROCESSED = "processed"
STATUS_SKIPPED = "skipped"  # another speaker, or do_not_save (asked, or a child): nothing learned, on purpose
STATUS_FAILED = "failed"
STATUS_ALREADY = "already_processed"
STATUS_BUSY = "busy"  # another caller is extracting it right now
STATUS_NOT_FOUND = "not_found"
STATUS_WAITING = "waiting"  # an earlier chat of this user failed its extraction: this one goes after it


class ConversationClosed(Exception):
    """The conversation has ended (explicitly or by being idle) or was already processed:
    start a new one. Carries no message text."""


def default_db_path() -> str:
    return os.environ.get("HARMONY_DB_PATH", "").strip() or "harmony_memory.db"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_conversation_id() -> str:
    return f"conv_{uuid.uuid4().hex[:12]}"


def idle_minutes() -> float:
    """HARMONY_IDLE_MINUTES: how long a conversation may sit idle. Default 30; 0 means at once;
    anything unreadable or negative means the default."""
    raw = os.environ.get("HARMONY_IDLE_MINUTES", "").strip()
    if not raw:
        return DEFAULT_IDLE_MINUTES
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_IDLE_MINUTES
    return value if 0 <= value < float("inf") else DEFAULT_IDLE_MINUTES


def max_attempts() -> int:
    raw = os.environ.get("HARMONY_MAX_EXTRACT_ATTEMPTS", "").strip()
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_ATTEMPTS
    return value if value >= 1 else DEFAULT_MAX_ATTEMPTS


def is_idle(last_activity: str, now_iso: str, minutes: Optional[float] = None) -> bool:
    limit = idle_minutes() if minutes is None else minutes
    return (parse_iso(now_iso) - parse_iso(last_activity)).total_seconds() >= limit * 60


def is_ended(conversation: dict, now_iso: str, minutes: Optional[float] = None) -> bool:
    """Ended by a call, or idle long enough. A processed conversation counts as ended."""
    return bool(
        conversation["processed"]
        or conversation["ended"]
        or is_idle(str(conversation["last_activity"]), now_iso, minutes)
    )


@dataclass(frozen=True)
class ExtractionResult:
    conversation_id: str
    status: str
    reason: Optional[str] = None  # a failure category (config.py) or a skip reason
    cause: str = ""  # short, content-free detail for a failure
    added: int = 0
    replaced: int = 0
    deleted: int = 0
    dropped_forget_overlap: int = 0
    dropped_sensitive: int = 0
    dropped_invalid: int = 0
    dropped_duplicate: int = 0
    dropped_over_cap: int = 0
    dropped_sensitive_by_category: tuple[tuple[str, int], ...] = ()  # (health, 1): labels, never text


def start_conversation(
    db_path: str, user_id: str, *, conversation_id: Optional[str] = None,
    now_fn: Optional[Callable[[], str]] = None,
) -> str:
    """Open a new conversation for a user and return its id. started_at is now."""
    cid = conversation_id or new_conversation_id()
    with FactStore(db_path) as store:
        store.start_conversation(cid, user_id, (now_fn or utc_now_iso)())
    logger.info("conversation_started conv=%s user=%s", cid, user_id)
    return cid


def process_conversation(
    db_path: str,
    conversation_id: str,
    *,
    complete: Optional[Callable[[str, str], str]] = None,
    now_fn: Optional[Callable[[], str]] = None,
) -> ExtractionResult:
    """Extract one conversation, at most once.

    Whoever claims it first does the work; a second caller gets busy or already_processed and
    makes no model call. The extractor gets the messages, the user's facts loaded fresh now, and
    the conversation's started_at as "now". On success the messages are wiped. On failure they
    stay, the failure is counted, and a later call (or the sweep) tries again. A conversation
    flagged as another speaker is skipped without any model call. The same goes for one without a
    message from the user.
    """
    now_iso = (now_fn or utc_now_iso)()
    with FactStore(db_path) as store:
        row = store.get_conversation(conversation_id)
        if row is None:
            return ExtractionResult(conversation_id, STATUS_NOT_FOUND)
        if row["processed"]:
            return ExtractionResult(conversation_id, STATUS_ALREADY)
        # Extraction order only: a chat whose extraction has failed holds the later ones of the same
        # user back until it succeeds or is given up. Chatting never waits for anything.
        if store.earlier_failed_conversations(conversation_id, max_attempts()):
            return ExtractionResult(conversation_id, STATUS_WAITING, "earlier_failed")
        if not store.claim_conversation(conversation_id, now_iso, CLAIM_STALE_SECONDS):
            return ExtractionResult(conversation_id, STATUS_BUSY)
        try:
            return _extract_claimed(store, row, complete)
        except Exception as exc:  # noqa: BLE001 - a bug must not leave the claim held
            logger.error("extraction_error conv=%s error_type=%s", conversation_id, type(exc).__name__)
            store.record_failure(conversation_id, "internal_error")
            return ExtractionResult(conversation_id, STATUS_FAILED, "internal_error", type(exc).__name__)


def process_in_order(
    db_path: str,
    conversation_id: str,
    *,
    complete: Optional[Callable[[str, str], str]] = None,
    now_fn: Optional[Callable[[], str]] = None,
) -> ExtractionResult:
    """Extract this conversation, after any earlier failed one of the same user has been retried.

    The earlier ones are tried oldest first. If one fails again, this conversation is not
    extracted: the result is waiting, carrying that failure's category and cause so the caller can
    say why. Nothing is lost; the sweep goes on from there."""
    with FactStore(db_path) as store:
        earlier = store.earlier_failed_conversations(conversation_id, max_attempts())
    for earlier_id in earlier:
        result = process_conversation(db_path, earlier_id, complete=complete, now_fn=now_fn)
        if result.status == STATUS_FAILED:
            return ExtractionResult(conversation_id, STATUS_WAITING, result.reason, result.cause)
        if result.status in (STATUS_BUSY, STATUS_WAITING):
            return ExtractionResult(conversation_id, STATUS_WAITING, "earlier_failed")
    return process_conversation(db_path, conversation_id, complete=complete, now_fn=now_fn)


def _extract_claimed(
    store: FactStore, row: dict, complete: Optional[Callable[[str, str], str]]
) -> ExtractionResult:
    cid, user_id, started_at = str(row["conversation_id"]), str(row["user_id"]), str(row["started_at"])
    messages = store.get_messages(cid)
    failure_reason: Optional[str] = None
    cause = ""
    skipped: Optional[str] = None

    if row["other_speaker"]:
        extraction: Optional[ExtractionOutput] = ExtractionOutput(True, False, ())
        skipped = "other_speaker"
    elif not any(m["role"] == "user" for m in messages):
        extraction = ExtractionOutput(False, False, ())  # nothing was said: no model call
    else:
        status = extract_with_detail(
            messages, store.get_all_facts(user_id), started_at, complete=complete
        )  # the user's facts, loaded fresh now
        extraction, failure_reason, cause = status.output, status.reason, status.cause

    report = apply_extraction_run(
        store, user_id, cid, started_at, extraction,  # type: ignore[arg-type]
        failure_reason=failure_reason,
        forgotten_topics=row["forgotten_topics"],
    )
    skipped = skipped or report.skipped_reason  # the extractor can skip too: do_not_save, a child, another speaker
    if store.is_conversation_processed(cid):
        store.finish_conversation(cid)
        logger.info(
            "extraction_done conv=%s user=%s status=%s added=%d replaced=%d deleted=%d forget_overlap=%d",
            cid, user_id, STATUS_SKIPPED if skipped else STATUS_PROCESSED, len(report.added_ids),
            len(report.replaced_ids), len(report.deleted_ids), report.dropped_forget_overlap,
        )
        return ExtractionResult(
            cid, STATUS_SKIPPED if skipped else STATUS_PROCESSED, skipped,
            added=len(report.added_ids), replaced=len(report.replaced_ids), deleted=len(report.deleted_ids),
            dropped_forget_overlap=report.dropped_forget_overlap,
            dropped_sensitive=sum(report.dropped_sensitive.values()),
            dropped_invalid=report.dropped_invalid_count,
            dropped_duplicate=report.dropped_duplicate_count,
            dropped_over_cap=report.dropped_over_cap_count,
            dropped_sensitive_by_category=tuple(sorted(report.dropped_sensitive.items())),
        )

    reason = report.aborted_reason or failure_reason or "unknown"
    store.record_failure(cid, reason)
    logger.warning("extraction_failed conv=%s user=%s reason=%s", cid, user_id, reason)
    return ExtractionResult(cid, STATUS_FAILED, reason, cause)


def end_conversation(
    db_path: str,
    conversation_id: str,
    *,
    extract: bool = True,
    complete: Optional[Callable[[str, str], str]] = None,
    now_fn: Optional[Callable[[], str]] = None,
) -> ExtractionResult:
    """End a conversation now. With extract=True (the default) its extraction runs right away;
    with extract=False it is only marked ended and the sweep extracts it."""
    with FactStore(db_path) as store:
        store.mark_ended(conversation_id)
    logger.info("conversation_ended conv=%s", conversation_id)
    if not extract:
        return ExtractionResult(conversation_id, "ended")
    return process_in_order(db_path, conversation_id, complete=complete, now_fn=now_fn)
