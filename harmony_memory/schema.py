"""SQLite schema and connection management for Harmony memory."""

from __future__ import annotations

import sqlite3

SCHEMA_SQL = """
PRAGMA secure_delete = ON;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS facts (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    text TEXT NOT NULL,
    subject TEXT NOT NULL,
    key TEXT,
    scope TEXT NOT NULL CHECK (scope IN ('global', 'topical')),
    topics TEXT NOT NULL DEFAULT '[]',
    sensitive TEXT NOT NULL DEFAULT 'none' CHECK (
        sensitive IN (
            'none',
            'health',
            'money',
            'religion',
            'precise_address',
            'political_views',
            'sexual_orientation',
            'immigration_status'
        )
    ),
    consent TEXT NOT NULL DEFAULT 'none' CHECK (consent IN ('explicit', 'none')),
    origin TEXT NOT NULL CHECK (origin IN ('explicit_request', 'learned')),
    expires_at TEXT,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_facts_user_id ON facts(user_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_facts_user_key_unique
    ON facts(user_id, key) WHERE key IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_facts_user_expires ON facts(user_id, expires_at);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    processed INTEGER NOT NULL DEFAULT 0 CHECK (processed IN (0, 1)),
    other_speaker INTEGER NOT NULL DEFAULT 0 CHECK (other_speaker IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_conversations_user_id ON conversations(user_id);
"""


def get_connection(db_path: str) -> sqlite3.Connection:
    """Open a SQLite connection with secure_delete=ON and Row factory."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA secure_delete = ON;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str) -> sqlite3.Connection:
    """Initialize database schema and return an open connection."""
    conn = get_connection(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn
