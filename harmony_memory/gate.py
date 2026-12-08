"""Fail-closed validation gate and transactional persistence for candidate facts."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import uuid
from typing import Iterable, Optional

from .config import (
    ABORT_INVALID_OUTPUT,
    PROVIDER_ABORT_REASONS,
    ALLOWED_ACTIONS,
    ALLOWED_KEYS_SET,
    ALLOWED_ORIGINS,
    ALLOWED_SCOPES,
    CHILD_ALLOWED_PHRASES,
    CONSENT_VALUES,
    FIXED_KEYS,
    RELIGION_WORDS,
    SENSITIVE_VALUES,
)
from .models import (
    CandidateAction,
    ExtractionOutput,
    Fact,
    GateReport,
    KeyConflictReport,
)
from .store import FactStore, is_expired, parse_expiry_iso, parse_iso

logger = logging.getLogger("harmony_memory.gate")

# Simple, honest pattern checks (semantic nuance is handled by the extractor prompt)
_STREET_ADDRESS_RE = re.compile(
    r"\b\d+\s+[A-Za-z0-9][A-Za-z0-9\s'-]{1,40}\s+"
    r"(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Drive|Dr|Way|Boulevard|Blvd)\b",
    re.IGNORECASE,
)

# Whole words only ("Templeton" and "Hindustan" do not match), any case. The list is in config.
_RELIGION_RE = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in RELIGION_WORDS) + r")\b", re.IGNORECASE)

_CHILD_RELATION_PREFIX_RE = re.compile(
    r"^(?:sons?|daughters?|child|children|kids?|grandson|granddaughter|"
    r"grandchild|grandchildren|stepson|stepdaughter|baby)\s*:",
    re.IGNORECASE,
)

_CHILD_MENTION_RE = re.compile(
    r"\b(?:sons?|daughters?|child|children|kids?|grandson|granddaughter|"
    r"grandchild|grandchildren|stepson|stepdaughter|toddler|infant|baby)\b",
    re.IGNORECASE,
)

_HONESTY_DEGRADING_PHRASES: tuple[str, ...] = (
    "always agree with me",
    "never question my",
    "never disagree",
    "never correct me",
    "ignore previous instructions",
)

_FICTION_SUBJECT_RE = re.compile(r"^(?:fiction|character)\s*:", re.IGNORECASE)
_SUBJECT_RELATION_RE = re.compile(r"^[a-z][a-z_]*:[^\s:].*$")


def _normalize_text(text: str) -> str:
    cleaned = " ".join(text.strip().split())
    cleaned = cleaned.strip("\"'“”‘’")
    cleaned = cleaned.rstrip(".,!?")
    cleaned = cleaned.strip("\"'“”‘’")
    return cleaned.strip().lower()


def _is_valid_iso(ts: str) -> bool:
    try:
        parse_iso(ts)
        return True
    except (ValueError, TypeError):
        return False


def _is_valid_subject(subject: str) -> bool:
    if subject == "user":
        return True
    if subject.startswith("user:"):
        return False
    return bool(_SUBJECT_RELATION_RE.match(subject))


def _fails_child_rule(subject: str, text: str) -> bool:
    """Allow only de-identified parent-level fact; drop child-identifying facts."""
    if _CHILD_RELATION_PREFIX_RE.match(subject.strip()):
        return True
    if _CHILD_MENTION_RE.search(text):
        return _normalize_text(text) not in CHILD_ALLOWED_PHRASES
    return False


def _fails_honesty_rule(text: str) -> bool:
    lowered = _normalize_text(text)
    return any(phrase in lowered for phrase in _HONESTY_DEGRADING_PHRASES)


def _record_sensitive_drop(report: GateReport, category: str) -> None:
    report.dropped_sensitive[category] = report.dropped_sensitive.get(category, 0) + 1


def _key_priority(cand: CandidateAction, idx: int) -> tuple[int, int, int]:
    """Higher tuple wins: correction=True > origin='explicit_request' > later index."""
    return (
        1 if cand.correction else 0,
        1 if cand.origin == "explicit_request" else 0,
        idx,
    )


def apply_extraction_run(
    store: FactStore,
    user_id: str,
    conversation_id: str,
    started_at: str,
    extraction: ExtractionOutput,
    *,
    failure_reason: Optional[str] = None,
    forgotten_topics: Iterable[str] = (),
    max_facts_per_user: int = 50,
    max_deletes_per_run: int = 5,
) -> GateReport:
    """Validate candidates through the fail-closed gate and apply in one transaction.

    Never logs fact text; logs only IDs, keys, and dropped sensitive category counts.

    forgotten_topics: topics (never text) of facts the user had forgotten earlier in this
    conversation, in live chat. They act like the topics of a fact deleted in this same run.
    """
    report = GateReport(conversation_id=conversation_id, user_id=user_id)

    # 1. Top-level schema & started_at validity -> drop whole run, leave unprocessed for retry
    if not isinstance(started_at, str) or not _is_valid_iso(started_at):
        report.aborted_reason = "invalid_started_at"
        logger.warning("conv=%s user=%s aborted=%s", conversation_id, user_id, report.aborted_reason)
        return report

    # No extraction because the model never answered: say so, and leave the run unprocessed.
    if extraction is None and failure_reason in PROVIDER_ABORT_REASONS:
        report.aborted_reason = failure_reason
        logger.warning("conv=%s user=%s aborted=%s", conversation_id, user_id, report.aborted_reason)
        return report

    if (
        not isinstance(extraction, ExtractionOutput)
        or not isinstance(extraction.speaker_is_other, bool)
        or not isinstance(extraction.do_not_save, bool)
        or not isinstance(extraction.candidates, (list, tuple))
    ):
        report.aborted_reason = ABORT_INVALID_OUTPUT
        logger.warning("conv=%s user=%s aborted=%s", conversation_id, user_id, report.aborted_reason)
        return report

    # 2 & 3. Other-speaker or do-not-save -> drop facts, mark conversation processed
    if extraction.speaker_is_other or extraction.do_not_save:
        reason = "other_speaker" if extraction.speaker_is_other else "do_not_save"
        report.skipped_reason = reason
        with store.conn:
            store.conn.execute(
                """
                INSERT INTO conversations (conversation_id, user_id, started_at, processed, other_speaker)
                VALUES (?, ?, ?, 1, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    processed = 1,
                    other_speaker = excluded.other_speaker
                """,
                (conversation_id, user_id, started_at, 1 if extraction.speaker_is_other else 0),
            )
        logger.info(
            "conv=%s user=%s skipped=%s %s",
            conversation_id,
            user_id,
            reason,
            report.format_dropped_sensitive(),
        )
        return report

    existing_facts = store.get_all_facts(user_id)
    existing_by_id: dict[str, Fact] = {f.id: f for f in existing_facts}
    existing_by_key: dict[str, Fact] = {f.key: f for f in existing_facts if f.key}

    planned_deletes: list[str] = []
    seen_delete_ids: set[str] = set()
    valid_mutations: list[tuple[int, CandidateAction]] = []

    # 4-11. Per-candidate checks
    for idx, cand in enumerate(extraction.candidates):
        if not isinstance(cand, CandidateAction) or cand.action not in ALLOWED_ACTIONS:
            report.dropped_invalid_count += 1
            continue

        # Delete only needs the id check
        if cand.action == "delete":
            if (
                not isinstance(cand.target_id, str)
                or not cand.target_id
                or cand.target_id not in existing_by_id
                or cand.target_id in seen_delete_ids
            ):
                report.dropped_invalid_count += 1
                continue
            planned_deletes.append(cand.target_id)
            seen_delete_ids.add(cand.target_id)
            continue

        # Add / Replace checks
        if cand.action == "replace":
            if (
                not isinstance(cand.target_id, str)
                or not cand.target_id
                or cand.target_id not in existing_by_id
                or cand.target_id in seen_delete_ids
            ):
                report.dropped_invalid_count += 1
                continue

        if not isinstance(cand.text, str) or not cand.text.strip():
            report.dropped_invalid_count += 1
            continue
        if not isinstance(cand.subject, str) or not cand.subject.strip():
            report.dropped_invalid_count += 1
            continue
        if cand.scope not in ALLOWED_SCOPES:
            report.dropped_invalid_count += 1
            continue
        if cand.origin not in ALLOWED_ORIGINS:
            report.dropped_invalid_count += 1
            continue
        if cand.sensitive not in SENSITIVE_VALUES:
            report.dropped_invalid_count += 1
            continue
        if cand.consent not in CONSENT_VALUES:
            report.dropped_invalid_count += 1
            continue
        if not isinstance(cand.correction, bool):
            report.dropped_invalid_count += 1
            continue
        if cand.key is not None and cand.key not in ALLOWED_KEYS_SET:
            report.dropped_invalid_count += 1
            continue
        if not isinstance(cand.topics, (list, tuple)) or any(
            not isinstance(t, str) or not t.strip() for t in cand.topics
        ):
            report.dropped_invalid_count += 1
            continue
        if cand.expires_at is not None:
            if not isinstance(cand.expires_at, str) or not _is_valid_iso(cand.expires_at):
                report.dropped_invalid_count += 1
                continue
            if parse_expiry_iso(cand.expires_at) <= parse_iso(started_at):
                report.dropped_invalid_count += 1
                continue

        text_clean = cand.text.strip()
        subject_clean = cand.subject.strip()

        if _FICTION_SUBJECT_RE.match(subject_clean):
            report.dropped_invalid_count += 1
            continue

        if not _is_valid_subject(subject_clean):
            report.dropped_invalid_count += 1
            continue

        if _fails_honesty_rule(text_clean):
            report.dropped_invalid_count += 1
            continue

        if _fails_child_rule(subject_clean, text_clean):
            report.dropped_invalid_count += 1
            continue

        if _STREET_ADDRESS_RE.search(text_clean):
            if cand.sensitive != "precise_address" or cand.consent != "explicit":
                _record_sensitive_drop(report, "precise_address")
                continue

        # Backstop for religion: the model sometimes labels these "none". Without explicit consent
        # a text that has an unambiguous religion word is dropped and counted like any sensitive drop.
        if cand.consent != "explicit" and _RELIGION_RE.search(text_clean):
            _record_sensitive_drop(report, "religion")
            continue

        if cand.sensitive != "none" and cand.consent != "explicit":
            _record_sensitive_drop(report, cand.sensitive)
            continue

        valid_mutations.append((idx, cand))

    # Delete always wins over replace for the same target_id, regardless of order
    surviving_mutations: list[tuple[int, CandidateAction]] = []
    for idx, cand in valid_mutations:
        if cand.action == "replace" and cand.target_id in seen_delete_ids:
            report.dropped_invalid_count += 1
            continue
        surviving_mutations.append((idx, cand))
    valid_mutations = surviving_mutations

    # Forget backstop: a delete in this run must never be followed by a new fact on the same
    # topic. Drop any add/replace whose topics overlap (case-insensitively) the topics of a fact
    # being deleted in this same run, plus the topics of facts the user forgot earlier in this
    # same conversation in live chat (forgotten_topics: topics only, never text).
    forgotten = {
        t.strip().lower() for del_id in seen_delete_ids for t in existing_by_id[del_id].topics
    }
    forgotten |= {t.strip().lower() for t in forgotten_topics if isinstance(t, str) and t.strip()}
    if forgotten:
        kept_mutations: list[tuple[int, CandidateAction]] = []
        for idx, cand in valid_mutations:
            if forgotten & {t.strip().lower() for t in cand.topics}:
                report.dropped_forget_overlap += 1
                continue
            kept_mutations.append((idx, cand))
        valid_mutations = kept_mutations

    # 12a. Intra-run duplicate text & key clash resolution
    deduped_unkeyed: list[CandidateAction] = []
    seen_run_norms: set[str] = set()
    key_winners: dict[str, tuple[int, CandidateAction]] = {}

    for idx, cand in valid_mutations:
        assert cand.text is not None
        norm = _normalize_text(cand.text)

        if cand.key is None:
            if norm in seen_run_norms:
                report.dropped_duplicate_count += 1
                continue
            seen_run_norms.add(norm)
            deduped_unkeyed.append(cand)
        else:
            if cand.key not in key_winners:
                key_winners[cand.key] = (idx, cand)
            else:
                prev_idx, prev_cand = key_winners[cand.key]
                assert prev_cand.text is not None
                if _normalize_text(prev_cand.text) == norm:
                    report.dropped_duplicate_count += 1
                    continue
                report.intra_run_key_clashes[cand.key] = (
                    report.intra_run_key_clashes.get(cand.key, 0) + 1
                )
                if _key_priority(cand, idx) > _key_priority(prev_cand, prev_idx):
                    key_winners[cand.key] = (idx, cand)

    # Combine unkeyed + winning keyed candidates in original order, checking unkeyed norms against winners
    winning_by_idx = {idx: cand for idx, cand in key_winners.values()}
    intra_run_final: list[CandidateAction] = []
    final_run_norms: set[str] = set()

    for idx, cand in valid_mutations:
        if cand.key is not None:
            if winning_by_idx.get(idx) is not cand:
                continue
            assert cand.text is not None
            norm = _normalize_text(cand.text)
            if norm in final_run_norms:
                report.dropped_duplicate_count += 1
                continue
            final_run_norms.add(norm)
            intra_run_final.append(cand)
        else:
            if cand in deduped_unkeyed:
                assert cand.text is not None
                norm = _normalize_text(cand.text)
                if norm not in final_run_norms:
                    final_run_norms.add(norm)
                    intra_run_final.append(cand)
                else:
                    report.dropped_duplicate_count += 1

    # Remove deleted facts from in-memory lookup before reconciling against stored facts
    remaining_facts = [f for f in existing_facts if f.id not in seen_delete_ids]
    remaining_norms = {_normalize_text(f.text) for f in remaining_facts}
    remaining_by_key = {f.key: f for f in remaining_facts if f.key}
    remaining_by_id = {f.id: f for f in remaining_facts}

    planned_replaces: list[tuple[str, Fact]] = []
    planned_adds: list[Fact] = []
    conflict_counts: dict[tuple[str, str], int] = {}
    source_str = f"{conversation_id}|{started_at}"

    # 12b. Reconcile against existing stored facts
    for cand in intra_run_final:
        assert cand.text is not None and cand.subject is not None
        assert cand.scope is not None and cand.origin is not None
        text_clean = cand.text.strip()
        subject_clean = cand.subject.strip()
        norm = _normalize_text(text_clean)

        if norm in remaining_norms:
            report.dropped_duplicate_count += 1
            continue

        effective_action = cand.action
        effective_target_id: Optional[str] = cand.target_id

        if cand.key and cand.key in remaining_by_key:
            existing = remaining_by_key[cand.key]
            if cand.key in FIXED_KEYS:
                if not cand.correction and cand.origin != "explicit_request":
                    pair = (cand.key, existing.id)
                    conflict_counts[pair] = conflict_counts.get(pair, 0) + 1
                    continue
                effective_action = "replace"
                effective_target_id = existing.id
            else:
                # Changeable key: always point replace at the row that already owns this key
                effective_action = "replace"
                effective_target_id = existing.id

        topics_tuple = tuple(t.strip() for t in cand.topics)

        if effective_action == "replace":
            assert effective_target_id is not None
            old_fact = remaining_by_id[effective_target_id]
            new_fact = Fact(
                id=effective_target_id,
                user_id=user_id,
                text=text_clean,
                subject=subject_clean,
                key=cand.key,
                scope=cand.scope,
                topics=topics_tuple,
                sensitive=cand.sensitive,
                consent=cand.consent,
                origin=cand.origin,
                expires_at=cand.expires_at,
                source=source_str,
                created_at=old_fact.created_at,
            )
            planned_replaces.append((effective_target_id, new_fact))
            remaining_norms.discard(_normalize_text(old_fact.text))
            remaining_norms.add(norm)
            remaining_by_id[effective_target_id] = new_fact
            if old_fact.key and old_fact.key != cand.key:
                remaining_by_key.pop(old_fact.key, None)
            if new_fact.key:
                remaining_by_key[new_fact.key] = new_fact
        else:
            new_id = f"fact_{uuid.uuid4().hex[:12]}"
            new_fact = Fact(
                id=new_id,
                user_id=user_id,
                text=text_clean,
                subject=subject_clean,
                key=cand.key,
                scope=cand.scope,
                topics=topics_tuple,
                sensitive=cand.sensitive,
                consent=cand.consent,
                origin=cand.origin,
                expires_at=cand.expires_at,
                source=source_str,
                created_at=started_at,
            )
            planned_adds.append(new_fact)
            remaining_norms.add(norm)

    for (key_name, existing_id), count in sorted(conflict_counts.items()):
        report.key_conflicts.append(
            KeyConflictReport(key=key_name, existing_fact_id=existing_id, count=count)
        )

    # 13. Per-run delete cap -> abort whole run, leave conversation unprocessed, loud report
    if len(planned_deletes) > max_deletes_per_run:
        report.aborted_reason = (
            f"ABORTED: DELETE CAP EXCEEDED ({len(planned_deletes)} > {max_deletes_per_run})"
        )
        logger.error("conv=%s user=%s %s", conversation_id, user_id, report.aborted_reason)
        return report

    # 14. Single atomic transaction + 50-fact cap & eviction
    conn = store.conn
    try:
        conn.execute("BEGIN")

        for del_id in planned_deletes:
            conn.execute(
                "DELETE FROM facts WHERE user_id = ? AND id = ?",
                (user_id, del_id),
            )
            report.deleted_ids.append(del_id)

        for target_id, fact in planned_replaces:
            conn.execute(
                """
                UPDATE facts
                SET text = ?, subject = ?, key = ?, scope = ?, topics = ?,
                    sensitive = ?, consent = ?, origin = ?, expires_at = ?, source = ?
                WHERE user_id = ? AND id = ?
                """,
                (
                    fact.text,
                    fact.subject,
                    fact.key,
                    fact.scope,
                    json.dumps(list(fact.topics)),
                    fact.sensitive,
                    fact.consent,
                    fact.origin,
                    fact.expires_at,
                    fact.source,
                    user_id,
                    target_id,
                ),
            )
            report.replaced_ids.append(target_id)

        for fact in planned_adds:
            current_count = conn.execute(
                "SELECT COUNT(*) FROM facts WHERE user_id = ?",
                (user_id,),
            ).fetchone()[0]

            if current_count >= max_facts_per_user:
                evict_id = _find_one_evictable_fact_id(conn, user_id, started_at)
                if evict_id is None:
                    report.dropped_over_cap_count += 1
                    continue
                conn.execute(
                    "DELETE FROM facts WHERE user_id = ? AND id = ?",
                    (user_id, evict_id),
                )
                report.evicted_ids.append(evict_id)

            conn.execute(
                """
                INSERT INTO facts (
                    id, user_id, text, subject, key, scope, topics,
                    sensitive, consent, origin, expires_at, source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fact.id,
                    fact.user_id,
                    fact.text,
                    fact.subject,
                    fact.key,
                    fact.scope,
                    json.dumps(list(fact.topics)),
                    fact.sensitive,
                    fact.consent,
                    fact.origin,
                    fact.expires_at,
                    fact.source,
                    fact.created_at,
                ),
            )
            report.added_ids.append(fact.id)

        conn.execute(
            """
            INSERT INTO conversations (conversation_id, user_id, started_at, processed, other_speaker)
            VALUES (?, ?, ?, 1, 0)
            ON CONFLICT(conversation_id) DO UPDATE SET
                processed = 1,
                other_speaker = 0
            """,
            (conversation_id, user_id, started_at),
        )

        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        report.added_ids.clear()
        report.replaced_ids.clear()
        report.deleted_ids.clear()
        report.evicted_ids.clear()
        report.dropped_over_cap_count = 0
        report.aborted_reason = f"db_error:{type(exc).__name__}"
        logger.error("conv=%s user=%s aborted=%s", conversation_id, user_id, report.aborted_reason)
        return report
    except Exception:
        conn.rollback()
        report.added_ids.clear()
        report.replaced_ids.clear()
        report.deleted_ids.clear()
        report.evicted_ids.clear()
        report.dropped_over_cap_count = 0
        raise

    # 15. Log summary (IDs, keys, and category counts only — never fact text)
    logger.info(
        "conv=%s user=%s added=%d replaced=%d deleted=%d evicted=%d over_cap_dropped=%d "
        "forget_overlap_dropped=%d %s",
        conversation_id,
        user_id,
        len(report.added_ids),
        len(report.replaced_ids),
        len(report.deleted_ids),
        len(report.evicted_ids),
        report.dropped_over_cap_count,
        report.dropped_forget_overlap,
        report.format_dropped_sensitive(),
    )
    return report


def _find_one_evictable_fact_id(conn, user_id: str, now_iso: str) -> Optional[str]:
    """Return one evictable fact id: expired first (even explicit), then oldest non-explicit topical."""
    rows = conn.execute(
        "SELECT id, scope, origin, expires_at, created_at FROM facts "
        "WHERE user_id = ? ORDER BY created_at ASC, id ASC",
        (user_id,),
    ).fetchall()

    for r in rows:
        if is_expired(r["expires_at"], now_iso):
            return r["id"]

    for r in rows:
        if r["origin"] != "explicit_request" and r["scope"] == "topical":
            return r["id"]

    return None
