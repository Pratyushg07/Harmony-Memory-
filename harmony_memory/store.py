"""SQLite persistence layer for Harmony memory."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Iterable, Optional

from .models import Fact
from .schema import get_connection, init_db

_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def parse_iso(ts: str) -> datetime:
    """Parse an ISO-8601 date or timestamp into a UTC-aware datetime.

    Handles date-only ('2027-01-15'), trailing 'Z', naive timestamps, and offsets.
    """
    normalized = ts.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_expiry_iso(ts: str) -> datetime:
    """Parse an expiry timestamp; date-only values resolve to the end of that UTC day."""
    dt = parse_iso(ts)
    if _DATE_ONLY_RE.match(ts.strip()):
        return dt.replace(hour=23, minute=59, second=59, microsecond=999999)
    return dt


def is_expired(expires_at: Optional[str], now_iso: str) -> bool:
    """Return True if expires_at is set and at or before now_iso."""
    if not expires_at:
        return False
    return parse_expiry_iso(expires_at) <= parse_iso(now_iso)


def _row_to_fact(row: sqlite3.Row) -> Fact:
    return Fact(
        id=row["id"],
        user_id=row["user_id"],
        text=row["text"],
        subject=row["subject"],
        key=row["key"],
        scope=row["scope"],
        topics=tuple(json.loads(row["topics"])),
        sensitive=row["sensitive"],
        consent=row["consent"],
        origin=row["origin"],
        expires_at=row["expires_at"],
        source=row["source"],
        created_at=row["created_at"],
    )


def select_facts_for_prompt(
    facts: list[Fact],
    now_iso: str,
) -> list[Fact]:
    """Select active (non-expired) facts for prompt injection.

    Kept as a single function so a relevance filter can be added later.
    """
    return [f for f in facts if not is_expired(f.expires_at, now_iso)]


class FactStore:
    """SQLite-backed store for user facts and conversation processing state."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self.conn = init_db(db_path)

    def close(self) -> None:
        self.conn.close()

    # A store is one connection. The live chat opens one per call (`with FactStore(path) as store`)
    # and closes it again, so several threads never share a connection.
    def __enter__(self) -> "FactStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def reconnect(self) -> sqlite3.Connection:
        self.conn = get_connection(self.db_path)
        return self.conn

    def get_all_facts(self, user_id: str) -> list[Fact]:
        """Return all stored facts for a user, ordered oldest-first."""
        rows = self.conn.execute(
            "SELECT * FROM facts WHERE user_id = ? ORDER BY created_at ASC, id ASC",
            (user_id,),
        ).fetchall()
        return [_row_to_fact(r) for r in rows]

    def get_active_facts(self, user_id: str, now_iso: str) -> list[Fact]:
        """Return all non-expired facts for a user."""
        return select_facts_for_prompt(self.get_all_facts(user_id), now_iso)

    def get_fact_by_id(self, user_id: str, fact_id: str) -> Optional[Fact]:
        """Fetch a single fact by id scoped to user_id."""
        row = self.conn.execute(
            "SELECT * FROM facts WHERE user_id = ? AND id = ?",
            (user_id, fact_id),
        ).fetchone()
        return _row_to_fact(row) if row else None

    def delete_fact(self, user_id: str, fact_id: str) -> Optional[Fact]:
        """Hard-delete a single fact by id. Returns the deleted Fact or None."""
        fact = self.get_fact_by_id(user_id, fact_id)
        if fact is None:
            return None
        with self.conn:
            self.conn.execute(
                "DELETE FROM facts WHERE user_id = ? AND id = ?",
                (user_id, fact_id),
            )
        return fact

    def delete_all_facts(self, user_id: str) -> int:
        """Hard-delete all facts for a user."""
        with self.conn:
            cur = self.conn.execute(
                "DELETE FROM facts WHERE user_id = ?",
                (user_id,),
            )
        return cur.rowcount

    def _record_forgotten_topics_for_user(self, user_id: str, topics: Iterable[str]) -> int:
        """Inside an open transaction: add these topic words (never text) to every unprocessed
        conversation of the user, so a chat that is still open cannot bring the facts back at its
        extraction. Returns how many conversations were touched."""
        new = sorted({t.strip().lower() for t in topics if isinstance(t, str) and t.strip()})
        if not new:
            return 0
        rows = self.conn.execute(
            "SELECT conversation_id, forgotten_topics FROM conversations WHERE user_id = ? AND processed = 0",
            (user_id,),
        ).fetchall()
        for row in rows:
            merged = list(json.loads(row["forgotten_topics"] or "[]"))
            merged += [t for t in new if t not in merged]
            self.conn.execute(
                "UPDATE conversations SET forgotten_topics = ? WHERE conversation_id = ?",
                (json.dumps(merged), row["conversation_id"]),
            )
        return len(rows)

    def forget_fact_everywhere(self, user_id: str, fact_id: str) -> Optional[Fact]:
        """Delete one fact for good (the Memory page's Delete) and, in the same transaction, record
        its topic words in this user's unprocessed conversations. Returns the deleted Fact, or None
        if this user has no such fact."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            fact = self.get_fact_by_id(user_id, fact_id)
            if fact is None:
                self.conn.rollback()
                return None
            self.conn.execute("DELETE FROM facts WHERE user_id = ? AND id = ?", (user_id, fact_id))
            self._record_forgotten_topics_for_user(user_id, fact.topics)
            self.conn.commit()
            return fact
        except Exception:
            self.conn.rollback()
            raise

    def delete_everything_for_user(self, user_id: str) -> tuple[int, int]:
        """The Memory page's Delete all, in one transaction: every fact of this user, and the
        stored messages of all this user's conversations. The topic words of the deleted facts go to
        the user's unprocessed conversations. Returns (facts deleted, messages wiped)."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            topics: list[str] = []
            for fact in self.get_all_facts(user_id):
                topics.extend(fact.topics)
            facts = self.conn.execute("DELETE FROM facts WHERE user_id = ?", (user_id,)).rowcount
            messages = self.conn.execute(
                "DELETE FROM messages WHERE conversation_id IN "
                "(SELECT conversation_id FROM conversations WHERE user_id = ?)",
                (user_id,),
            ).rowcount
            self._record_forgotten_topics_for_user(user_id, topics)
            self.conn.commit()
            return facts, messages
        except Exception:
            self.conn.rollback()
            raise

    def is_conversation_processed(self, conversation_id: str) -> bool:
        """Return True if the conversation has already been processed."""
        row = self.conn.execute(
            "SELECT processed FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        return bool(row and row["processed"] == 1)

    def get_conversation_state(self, conversation_id: str) -> Optional[dict[str, object]]:
        """Return conversation processing flags if present."""
        row = self.conn.execute(
            "SELECT conversation_id, user_id, started_at, processed, other_speaker "
            "FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "conversation_id": row["conversation_id"],
            "user_id": row["user_id"],
            "started_at": row["started_at"],
            "processed": bool(row["processed"]),
            "other_speaker": bool(row["other_speaker"]),
        }

    # ---- live chat: conversations and their messages ------------------------------------------
    # A conversation row stays after its extraction (processed=1); its messages and forgotten
    # topics are wiped as soon as the extraction has succeeded.

    def start_conversation(self, conversation_id: str, user_id: str, started_at: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO conversations "
                "(conversation_id, user_id, started_at, processed, other_speaker, last_activity, ended) "
                "VALUES (?, ?, ?, 0, 0, ?, 0)",
                (conversation_id, user_id, started_at, started_at),
            )

    def get_conversation(self, conversation_id: str) -> Optional[dict[str, object]]:
        """All state of one conversation (never its messages), or None."""
        row = self.conn.execute(
            "SELECT * FROM conversations WHERE conversation_id = ?", (conversation_id,)
        ).fetchone()
        if row is None:
            return None
        return {
            "conversation_id": row["conversation_id"],
            "user_id": row["user_id"],
            "started_at": row["started_at"],
            "last_activity": row["last_activity"] or row["started_at"],
            "processed": bool(row["processed"]),
            "ended": bool(row["ended"]),
            "other_speaker": bool(row["other_speaker"]),
            "attempts": row["attempts"],
            "last_failure": row["last_failure"],
            "claimed_at": row["claimed_at"],
            "forgotten_topics": list(json.loads(row["forgotten_topics"] or "[]")),
        }

    def append_message(self, conversation_id: str, user_id: str, role: str, content: str, now_iso: str) -> bool:
        """Add a message to an open conversation of this user and note the activity time.
        False if the conversation is not open (unknown, someone else's, ended or processed)."""
        with self.conn:
            cur = self.conn.execute(
                "UPDATE conversations SET last_activity = ? "
                "WHERE conversation_id = ? AND user_id = ? AND processed = 0 AND ended = 0",
                (now_iso, conversation_id, user_id),
            )
            if cur.rowcount != 1:
                return False
            self.conn.execute(
                "INSERT INTO messages (conversation_id, seq, role, content) "
                "SELECT ?, COALESCE(MAX(seq), -1) + 1, ?, ? FROM messages WHERE conversation_id = ?",
                (conversation_id, role, content, conversation_id),
            )
        return True

    def discard_last_user_message(self, conversation_id: str, user_id: str) -> bool:
        """Take back the newest message if it is a user message with no answer after it: used when
        a turn failed, so that sending the same text again does not store it twice. The conversation
        must be this user's. True if a message was removed."""
        with self.conn:
            cur = self.conn.execute(
                "DELETE FROM messages WHERE conversation_id = ? AND role = 'user' AND seq = "
                "(SELECT MAX(seq) FROM messages WHERE conversation_id = ?) "
                "AND EXISTS (SELECT 1 FROM conversations WHERE conversation_id = ? AND user_id = ?)",
                (conversation_id, conversation_id, conversation_id, user_id),
            )
        return cur.rowcount == 1

    def get_messages(self, conversation_id: str) -> list[dict[str, str]]:
        rows = self.conn.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY seq ASC",
            (conversation_id,),
        ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in rows]

    def count_messages(self, conversation_id: str) -> int:
        return self.conn.execute(
            "SELECT COUNT(*) FROM messages WHERE conversation_id = ?", (conversation_id,)
        ).fetchone()[0]

    def mark_ended(self, conversation_id: str) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE conversations SET ended = 1 WHERE conversation_id = ? AND processed = 0",
                (conversation_id,),
            )

    def mark_other_speaker(self, conversation_id: str, user_id: str) -> None:
        """Flag a conversation so that its extraction is skipped (the writer is not the owner)."""
        with self.conn:
            self.conn.execute(
                "UPDATE conversations SET other_speaker = 1 "
                "WHERE conversation_id = ? AND user_id = ? AND processed = 0",
                (conversation_id, user_id),
            )

    def add_forgotten_topics(self, conversation_id: str, topics: Iterable[str]) -> None:
        """Remember the topics (never the text) of a fact the user had forgotten in this chat."""
        new = [t.strip().lower() for t in topics if isinstance(t, str) and t.strip()]
        if not new:
            return
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            row = self.conn.execute(
                "SELECT forgotten_topics FROM conversations WHERE conversation_id = ?", (conversation_id,)
            ).fetchone()
            if row is None:
                self.conn.rollback()
                return
            merged = list(json.loads(row["forgotten_topics"] or "[]"))
            merged += [t for t in new if t not in merged]
            self.conn.execute(
                "UPDATE conversations SET forgotten_topics = ? WHERE conversation_id = ?",
                (json.dumps(merged), conversation_id),
            )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def claim_conversation(self, conversation_id: str, now_iso: str, stale_seconds: float) -> bool:
        """Take the right to extract this conversation: True for exactly one caller at a time.
        A claim older than stale_seconds (a crashed process) can be taken over."""
        now = parse_iso(now_iso)
        cutoff = (now - timedelta(seconds=stale_seconds)).isoformat()
        with self.conn:
            cur = self.conn.execute(
                "UPDATE conversations SET claimed_at = ? "
                "WHERE conversation_id = ? AND processed = 0 AND (claimed_at IS NULL OR claimed_at <= ?)",
                (now.isoformat(), conversation_id, cutoff),
            )
        return cur.rowcount == 1

    def record_failure(self, conversation_id: str, reason: str) -> None:
        """An extraction failed: keep the messages, count the attempt, give the claim back."""
        with self.conn:
            self.conn.execute(
                "UPDATE conversations SET attempts = attempts + 1, last_failure = ?, claimed_at = NULL "
                "WHERE conversation_id = ? AND processed = 0",
                (reason[:80], conversation_id),
            )

    def finish_conversation(self, conversation_id: str) -> None:
        """Its extraction succeeded: wipe the messages and the forgotten topics (secure_delete is on)."""
        with self.conn:
            self.conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            self.conn.execute(
                "UPDATE conversations SET ended = 1, forgotten_topics = '[]', claimed_at = NULL, "
                "last_failure = NULL WHERE conversation_id = ?",
                (conversation_id,),
            )

    def earlier_failed_conversations(self, conversation_id: str, max_attempts: int) -> list[str]:
        """Ids of this user's conversations that started before this one, are not processed, and
        have failed an extraction (and not yet failed max_attempts times: one that has is given up
        and no longer holds anything back). Oldest first. Only extraction order depends on them:
        nothing about chatting does."""
        rows = self.conn.execute(
            "SELECT o.conversation_id FROM conversations o JOIN conversations c "
            "ON c.conversation_id = ? AND o.user_id = c.user_id "
            "WHERE o.processed = 0 AND o.last_failure IS NOT NULL AND o.attempts < ? "
            "AND (o.started_at < c.started_at OR (o.started_at = c.started_at AND o.conversation_id < c.conversation_id)) "
            "ORDER BY o.started_at, o.conversation_id",
            (conversation_id, max_attempts),
        ).fetchall()
        return [r["conversation_id"] for r in rows]

    def list_unprocessed(self, user_id: Optional[str] = None) -> list[dict[str, object]]:
        """Conversations whose extraction has not succeeded yet, oldest first (no messages)."""
        if user_id is None:
            rows = self.conn.execute(
                "SELECT conversation_id FROM conversations WHERE processed = 0 ORDER BY started_at, conversation_id"
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT conversation_id FROM conversations WHERE processed = 0 AND user_id = ? "
                "ORDER BY started_at, conversation_id",
                (user_id,),
            ).fetchall()
        found = [self.get_conversation(r["conversation_id"]) for r in rows]
        return [c for c in found if c is not None]
