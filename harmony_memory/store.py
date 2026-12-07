"""SQLite persistence layer for Harmony memory."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from typing import Optional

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
