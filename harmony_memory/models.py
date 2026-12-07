"""Data models for Harmony memory."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Fact:
    id: str
    user_id: str
    text: str
    subject: str
    key: Optional[str]
    scope: str
    topics: tuple[str, ...]
    sensitive: str
    consent: str
    origin: str
    expires_at: Optional[str]
    source: str
    created_at: str


@dataclass(frozen=True)
class CandidateAction:
    action: str  # 'add' | 'replace' | 'delete'
    target_id: Optional[str] = None
    text: Optional[str] = None
    subject: Optional[str] = None
    key: Optional[str] = None
    scope: Optional[str] = None
    topics: object = ()
    sensitive: Optional[str] = None
    consent: Optional[str] = None
    origin: Optional[str] = None
    expires_at: Optional[str] = None
    correction: object = False


@dataclass(frozen=True)
class ExtractionOutput:
    speaker_is_other: bool
    do_not_save: bool
    candidates: tuple[CandidateAction, ...] = ()


@dataclass(frozen=True)
class KeyConflictReport:
    key: str
    existing_fact_id: str
    count: int


@dataclass
class GateReport:
    conversation_id: str
    user_id: str
    added_ids: list[str] = field(default_factory=list)
    replaced_ids: list[str] = field(default_factory=list)
    deleted_ids: list[str] = field(default_factory=list)
    evicted_ids: list[str] = field(default_factory=list)
    dropped_invalid_count: int = 0
    dropped_duplicate_count: int = 0
    dropped_over_cap_count: int = 0
    # add/replace candidates dropped because their topics overlap a fact deleted in the same run
    dropped_forget_overlap: int = 0
    intra_run_key_clashes: dict[str, int] = field(default_factory=dict)
    key_conflicts: list[KeyConflictReport] = field(default_factory=list)
    dropped_sensitive: dict[str, int] = field(default_factory=dict)
    skipped_reason: Optional[str] = None
    aborted_reason: Optional[str] = None

    def format_dropped_sensitive(self) -> str:
        """Format dropped sensitive candidates by category only, with no content."""
        total = sum(self.dropped_sensitive.values())
        if total == 0:
            return "dropped 0"
        parts = [f"{cat} {count}" for cat, count in sorted(self.dropped_sensitive.items())]
        return f"dropped {total}: {', '.join(parts)}"
