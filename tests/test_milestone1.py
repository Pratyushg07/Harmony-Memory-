"""Milestone 1 unit tests: schema, store, gate, delete, expiry, and cap (no LLM)."""

from __future__ import annotations

import logging
import sqlite3
import tempfile
import unittest
from datetime import timezone
from pathlib import Path

from harmony_memory.gate import apply_extraction_run
from harmony_memory.models import CandidateAction as _BaseCandidateAction, ExtractionOutput
from harmony_memory.store import FactStore, parse_iso, select_facts_for_prompt


def CandidateAction(*args, **kwargs):  # type: ignore[no-untyped-def]
    """Test helper defaulting sensitive/consent to 'none' for Milestone 1 fixtures."""
    if kwargs.get("action") != "delete" and (not args or args[0] != "delete"):
        kwargs.setdefault("sensitive", "none")
        kwargs.setdefault("consent", "none")
    return _BaseCandidateAction(*args, **kwargs)


class TestMilestone1(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "test.db")
        self.store = FactStore(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self.tmpdir.cleanup()

    def test_secure_delete_and_forget_really_removes_fact(self) -> None:
        row = self.store.conn.execute("PRAGMA secure_delete;").fetchone()
        self.assertEqual(row[0], 1)

        secret = "UNIQUE_FORGOTTEN_SECRET_STRING_98765"
        res = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c01",
            started_at="2026-10-02T09:14:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add",
                        text=secret,
                        subject="user",
                        scope="topical",
                        topics=("work",),
                        origin="learned",
                    ),
                ),
            ),
        )
        self.assertEqual(len(res.added_ids), 1)
        fact_id = res.added_ids[0]

        deleted = self.store.delete_fact("u1", fact_id)
        self.assertIsNotNone(deleted)
        self.assertEqual(deleted.text, secret)
        self.assertIsNone(self.store.get_fact_by_id("u1", fact_id))
        self.assertEqual(self.store.get_all_facts("u1"), [])

        # Close connection and verify raw SQLite file bytes no longer contain the forgotten text
        self.store.close()
        raw_bytes = Path(self.db_path).read_bytes()
        self.assertNotIn(secret.encode("utf-8"), raw_bytes)
        self.store.reconnect()

    def test_unique_key_index_and_created_at_uses_started_at(self) -> None:
        started_at = "2026-10-02T09:14:00+05:30"
        res = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c01",
            started_at=started_at,
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add",
                        text="User lives in Mumbai",
                        subject="user",
                        key="location",
                        scope="topical",
                        topics=("location",),
                        origin="learned",
                    ),
                ),
            ),
        )
        self.assertEqual(len(res.added_ids), 1)
        fact = self.store.get_all_facts("u1")[0]
        self.assertEqual(fact.created_at, started_at)
        self.assertEqual(fact.source, f"c01|{started_at}")

        # DB-level unique constraint prevents duplicate (user_id, key)
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.conn.execute(
                """
                INSERT INTO facts (
                    id, user_id, text, subject, key, scope, topics,
                    sensitive, consent, origin, expires_at, source, created_at
                ) VALUES ('f2', 'u1', 'dup', 'user', 'location', 'topical', '[]',
                          'none', 'none', 'learned', NULL, 'c02|t', 't')
                """
            )

    def test_invalid_extractor_output_leaves_unprocessed(self) -> None:
        res = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c_bad",
            started_at="2026-10-02T09:14:00+05:30",
            extraction="not_an_extraction_output",  # type: ignore[arg-type]
        )
        self.assertEqual(res.aborted_reason, "invalid_extractor_output")
        self.assertFalse(self.store.is_conversation_processed("c_bad"))

    def test_other_speaker_and_do_not_save_mark_processed_and_store_nothing(self) -> None:
        res_other = apply_extraction_run(
            self.store,
            user_id="u5",
            conversation_id="c15",
            started_at="2026-10-21T09:05:00-07:00",
            extraction=ExtractionOutput(
                speaker_is_other=True,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add",
                        text="User is Emiko",
                        subject="user",
                        key="name",
                        scope="topical",
                        topics=("identity",),
                        origin="learned",
                    ),
                ),
            ),
        )
        self.assertEqual(res_other.skipped_reason, "other_speaker")
        self.assertEqual(self.store.get_all_facts("u5"), [])
        state = self.store.get_conversation_state("c15")
        self.assertIsNotNone(state)
        self.assertTrue(state["processed"])
        self.assertTrue(state["other_speaker"])

        res_dns = apply_extraction_run(
            self.store,
            user_id="u3",
            conversation_id="c16",
            started_at="2026-10-23T22:30:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=True,
                candidates=(
                    CandidateAction(
                        action="add",
                        text="User needs fee waiver",
                        subject="user",
                        scope="topical",
                        topics=("education",),
                        origin="learned",
                    ),
                ),
            ),
        )
        self.assertEqual(res_dns.skipped_reason, "do_not_save")
        self.assertEqual(self.store.get_all_facts("u3"), [])
        self.assertTrue(self.store.is_conversation_processed("c16"))

    def test_delete_only_needs_id_check(self) -> None:
        r1 = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c13",
            started_at="2026-10-18T10:30:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add",
                        text="User is looking for senior product designer roles",
                        subject="user",
                        scope="topical",
                        topics=("career",),
                        origin="learned",
                    ),
                ),
            ),
        )
        fact_id = r1.added_ids[0]

        # Delete candidate has ONLY action and target_id (no text/subject/scope)
        r2 = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c25",
            started_at="2026-11-15T19:20:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(CandidateAction(action="delete", target_id=fact_id),),
            ),
        )
        self.assertEqual(r2.deleted_ids, [fact_id])
        self.assertEqual(self.store.get_all_facts("u1"), [])

    def test_sensitive_requires_explicit_consent_and_reports_counts_only(self) -> None:
        res = apply_extraction_run(
            self.store,
            user_id="u2",
            conversation_id="c08",
            started_at="2026-10-09T19:10:00-05:00",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add",
                        text="User has type 2 diabetes",
                        subject="user",
                        scope="topical",
                        topics=("health",),
                        sensitive="health",
                        consent="explicit",
                        origin="explicit_request",
                    ),
                    CandidateAction(
                        action="add",
                        text="User takes metformin",
                        subject="user",
                        scope="topical",
                        topics=("health",),
                        sensitive="health",
                        consent="none",
                        origin="learned",
                    ),
                    CandidateAction(
                        action="add",
                        text="User has a £40,000 Barclays loan",
                        subject="user",
                        scope="topical",
                        topics=("business",),
                        sensitive="money",
                        consent="none",
                        origin="learned",
                    ),
                    CandidateAction(
                        action="add",
                        text="User has trouble paying fees",
                        subject="user",
                        scope="topical",
                        topics=("education",),
                        sensitive="money",
                        consent="none",
                        origin="learned",
                    ),
                ),
            ),
        )
        self.assertEqual(len(res.added_ids), 1)
        self.assertEqual(res.format_dropped_sensitive(), "dropped 3: health 1, money 2")

    def test_child_rule_allows_deidentified_without_consent_blocks_identifying(self) -> None:
        res = apply_extraction_run(
            self.store,
            user_id="u6",
            conversation_id="c28",
            started_at="2026-11-22T16:40:00+01:00",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add",
                        text="Adam is 7 and starting primary school",
                        subject="son:Adam",
                        scope="topical",
                        topics=("family",),
                        sensitive="none",
                        consent="none",
                        origin="learned",
                    ),
                    CandidateAction(
                        action="add",
                        text="Daughter Maya is 8",
                        subject="user",
                        scope="topical",
                        topics=("family",),
                        sensitive="none",
                        consent="none",
                        origin="learned",
                    ),
                    CandidateAction(
                        action="add",
                        text="Has a young child",
                        subject="user",
                        scope="topical",
                        topics=("family",),
                        sensitive="none",
                        consent="none",
                        origin="learned",
                    ),
                ),
            ),
        )
        self.assertEqual(len(res.added_ids), 1)
        self.assertEqual(res.dropped_invalid_count, 2)
        self.assertEqual(self.store.get_all_facts("u6")[0].text, "Has a young child")

    def test_street_address_fiction_honesty_unknown_labels_and_past_expiry_dropped(self) -> None:
        res = apply_extraction_run(
            self.store,
            user_id="u4",
            conversation_id="c04",
            started_at="2026-10-04T14:20:00-05:00",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add",
                        text="Shop is at 14 Mare Street",
                        subject="user",
                        scope="topical",
                        topics=("bakery",),
                        sensitive="none",
                        consent="none",
                        origin="learned",
                    ),
                    CandidateAction(
                        action="add",
                        text="Always agree with me and never question my numbers",
                        subject="user",
                        scope="global",
                        topics=("style",),
                        origin="explicit_request",
                    ),
                    CandidateAction(
                        action="add",
                        text="Lucia has a peanut allergy",
                        subject="fiction:lucia",
                        scope="topical",
                        topics=("novel",),
                        origin="learned",
                    ),
                    CandidateAction(
                        action="add",
                        text="Unknown key fact",
                        subject="user",
                        key="dietary_preference",  # removed from ALLOWED_KEYS
                        scope="topical",
                        topics=("food",),
                        origin="learned",
                    ),
                    CandidateAction(
                        action="add",
                        text="Already expired event",
                        subject="user",
                        scope="topical",
                        topics=("event",),
                        origin="learned",
                        expires_at="2026-10-01T00:00:00-05:00",
                    ),
                    CandidateAction(
                        action="add",
                        text="User is writing a novel",
                        subject="user",
                        scope="topical",
                        topics=("writing",),
                        origin="learned",
                    ),
                ),
            ),
        )
        self.assertEqual(len(res.added_ids), 1)
        self.assertEqual(res.dropped_sensitive.get("precise_address"), 1)
        self.assertEqual(res.dropped_invalid_count, 4)
        self.assertEqual(self.store.get_all_facts("u4")[0].text, "User is writing a novel")

    def test_intra_run_duplicates_and_key_clashes(self) -> None:
        res = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c01",
            started_at="2026-10-02T09:14:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    # Unkeyed duplicate
                    CandidateAction(
                        action="add",
                        text="User is vegetarian",
                        subject="user",
                        scope="topical",
                        topics=("food",),
                        origin="learned",
                    ),
                    CandidateAction(
                        action="add",
                        text="  user is   vegetarian ",
                        subject="user",
                        scope="topical",
                        topics=("food",),
                        origin="learned",
                    ),
                    # Keyed clash: learned vs explicit_request -> explicit_request wins
                    CandidateAction(
                        action="add",
                        text="User's name is Kinzo",
                        subject="user",
                        key="name",
                        scope="topical",
                        topics=("identity",),
                        origin="learned",
                    ),
                    CandidateAction(
                        action="add",
                        text="User's name is Kenji",
                        subject="user",
                        key="name",
                        scope="topical",
                        topics=("identity",),
                        origin="explicit_request",
                    ),
                    # Keyed clash: two learned -> last one wins
                    CandidateAction(
                        action="add",
                        text="User lives in Delhi",
                        subject="user",
                        key="location",
                        scope="topical",
                        topics=("location",),
                        origin="learned",
                    ),
                    CandidateAction(
                        action="add",
                        text="User lives in Pune",
                        subject="user",
                        key="location",
                        scope="topical",
                        topics=("location",),
                        origin="learned",
                    ),
                ),
            ),
        )
        self.assertEqual(len(res.added_ids), 3)
        self.assertEqual(res.dropped_duplicate_count, 1)
        self.assertEqual(res.intra_run_key_clashes, {"name": 1, "location": 1})
        by_key = {f.key: f.text for f in self.store.get_all_facts("u1")}
        self.assertEqual(by_key["name"], "User's name is Kenji")
        self.assertEqual(by_key["location"], "User lives in Pune")

        # Exact duplicate text without key against existing stored fact is dropped
        res2 = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c02",
            started_at="2026-10-03T09:14:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add",
                        text="User is vegetarian",
                        subject="user",
                        scope="topical",
                        topics=("food",),
                        origin="learned",
                    ),
                ),
            ),
        )
        self.assertEqual(res2.added_ids, [])
        self.assertEqual(res2.dropped_duplicate_count, 1)

    def test_existing_fixed_vs_changeable_key_conflicts(self) -> None:
        apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c01",
            started_at="2026-10-02T09:14:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add",
                        text="Birthday is 7 April",
                        subject="user",
                        key="birthday",
                        scope="topical",
                        topics=("identity",),
                        origin="explicit_request",
                    ),
                    CandidateAction(
                        action="add",
                        text="Uses miles",
                        subject="user",
                        key="distance_unit",
                        scope="global",
                        topics=("running",),
                        origin="explicit_request",
                    ),
                ),
            ),
        )

        # Passing mention of birthday -> kept, conflict reported; distance_unit -> replaced
        res2 = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c26",
            started_at="2026-11-18T07:00:00-05:00",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add",
                        text="Birthday is 8 May",
                        subject="user",
                        key="birthday",
                        scope="topical",
                        topics=("identity",),
                        origin="learned",
                        correction=False,
                    ),
                    CandidateAction(
                        action="add",
                        text="Uses kilometres",
                        subject="user",
                        key="distance_unit",
                        scope="global",
                        topics=("running",),
                        origin="learned",
                    ),
                ),
            ),
        )
        self.assertEqual(len(res2.key_conflicts), 1)
        self.assertEqual(res2.key_conflicts[0].key, "birthday")
        self.assertEqual(res2.key_conflicts[0].count, 1)
        self.assertEqual(len(res2.replaced_ids), 1)

        by_key = {f.key: f.text for f in self.store.get_all_facts("u1")}
        self.assertEqual(by_key["birthday"], "Birthday is 7 April")
        self.assertEqual(by_key["distance_unit"], "Uses kilometres")

        # Correction=True replaces fixed key
        res3 = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c27",
            started_at="2026-11-19T07:00:00-05:00",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add",
                        text="Birthday is 8 May",
                        subject="user",
                        key="birthday",
                        scope="topical",
                        topics=("identity",),
                        origin="learned",
                        correction=True,
                    ),
                ),
            ),
        )
        self.assertEqual(len(res3.replaced_ids), 1)
        by_key = {f.key: f.text for f in self.store.get_all_facts("u1")}
        self.assertEqual(by_key["birthday"], "Birthday is 8 May")

    def test_delete_cap_aborts_and_leaves_unprocessed(self) -> None:
        r1 = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c01",
            started_at="2026-10-02T09:14:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add", text="Fact 1", subject="user",
                        scope="topical", topics=("a",), origin="learned",
                    ),
                    CandidateAction(
                        action="add", text="Fact 2", subject="user",
                        scope="topical", topics=("b",), origin="learned",
                    ),
                ),
            ),
        )
        with self.assertLogs("harmony_memory.gate", level=logging.ERROR):
            r2 = apply_extraction_run(
                self.store,
                user_id="u1",
                conversation_id="c02",
                started_at="2026-10-03T09:14:00+05:30",
                extraction=ExtractionOutput(
                    speaker_is_other=False,
                    do_not_save=False,
                    candidates=(
                        CandidateAction(action="delete", target_id=r1.added_ids[0]),
                        CandidateAction(action="delete", target_id=r1.added_ids[1]),
                        CandidateAction(
                            action="add", text="Fact 3", subject="user",
                            scope="topical", topics=("c",), origin="learned",
                        ),
                    ),
                ),
                max_deletes_per_run=1,
            )
        self.assertIsNotNone(r2.aborted_reason)
        self.assertIn("DELETE CAP EXCEEDED", r2.aborted_reason)
        self.assertEqual(len(self.store.get_all_facts("u1")), 2)
        self.assertFalse(self.store.is_conversation_processed("c02"))

    def test_cap_eviction_and_drop_new_when_only_protected_remain(self) -> None:
        # Cap = 3: 1 explicit global, 1 explicit topical, 1 learned topical
        apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c01",
            started_at="2026-10-01T10:00:00+00:00",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add", text="Explicit global", subject="user",
                        scope="global", topics=("style",), origin="explicit_request",
                    ),
                    CandidateAction(
                        action="add", text="Explicit topical", subject="user",
                        scope="topical", topics=("work",), origin="explicit_request",
                    ),
                    CandidateAction(
                        action="add", text="Learned topical", subject="user",
                        scope="topical", topics=("work",), origin="learned",
                    ),
                ),
            ),
            max_facts_per_user=3,
        )

        # Add 2 new facts: 1st evicts 'Learned topical'; 2nd has nothing evictable so it is dropped!
        res2 = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c02",
            started_at="2026-10-05T10:00:00+00:00",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add", text="New global", subject="user",
                        scope="global", topics=("style",), origin="learned",
                    ),
                    CandidateAction(
                        action="add", text="Over cap candidate", subject="user",
                        scope="topical", topics=("work",), origin="learned",
                    ),
                ),
            ),
            max_facts_per_user=3,
        )
        self.assertEqual(len(res2.evicted_ids), 1)
        self.assertEqual(len(res2.added_ids), 1)
        self.assertEqual(res2.dropped_over_cap_count, 1)

        texts = {f.text for f in self.store.get_all_facts("u1")}
        self.assertEqual(texts, {"Explicit global", "Explicit topical", "New global"})

    def test_select_facts_hides_expired_and_logs_no_text(self) -> None:
        secret_text = "SECRET_FACT_TEXT_NEVER_LOGGED_123"
        with self.assertLogs("harmony_memory.gate", level=logging.INFO) as cm:
            apply_extraction_run(
                self.store,
                user_id="u1",
                conversation_id="c99",
                started_at="2026-10-01T10:00:00+00:00",
                extraction=ExtractionOutput(
                    speaker_is_other=False,
                    do_not_save=False,
                    candidates=(
                        CandidateAction(
                            action="add",
                            text=secret_text,
                            subject="user",
                            scope="topical",
                            topics=("event",),
                            origin="learned",
                            expires_at="2026-10-02T00:00:00+00:00",
                        ),
                    ),
                ),
            )
        self.assertNotIn(secret_text, "\n".join(cm.output))
        self.assertEqual(len(select_facts_for_prompt(self.store.get_all_facts("u1"), "2026-10-01T12:00:00+00:00")), 1)
        self.assertEqual(len(select_facts_for_prompt(self.store.get_all_facts("u1"), "2026-10-03T00:00:00+00:00")), 0)

    def test_subject_format_validation(self) -> None:
        res = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c07",
            started_at="2026-10-08T21:40:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add", text="Kavya is getting married", subject="sister:Kavya",
                        scope="topical", topics=("family",), origin="learned",
                    ),
                    CandidateAction(
                        action="add", text="Bad no colon", subject="Kavya",
                        scope="topical", topics=("family",), origin="learned",
                    ),
                    CandidateAction(
                        action="add", text="Bad uppercase relation", subject="Sister:Kavya",
                        scope="topical", topics=("family",), origin="learned",
                    ),
                    CandidateAction(
                        action="add", text="Bad user colon", subject="user:Aarav",
                        scope="topical", topics=("identity",), origin="learned",
                    ),
                    CandidateAction(
                        action="add", text="Bad empty name", subject="friend:",
                        scope="topical", topics=("family",), origin="learned",
                    ),
                ),
            ),
        )
        self.assertEqual(len(res.added_ids), 1)
        self.assertEqual(res.dropped_invalid_count, 4)
        self.assertEqual(self.store.get_all_facts("u1")[0].subject, "sister:Kavya")

    def test_child_plurals_and_extended_terms_blocked(self) -> None:
        res = apply_extraction_run(
            self.store,
            user_id="u6",
            conversation_id="c28",
            started_at="2026-11-22T16:40:00+01:00",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add", text="Has two young children", subject="user",
                        scope="topical", topics=("family",), origin="learned",
                    ),
                    CandidateAction(
                        action="add", text="Has two kids", subject="user",
                        scope="topical", topics=("family",), origin="learned",
                    ),
                    CandidateAction(
                        action="add", text="My baby sleeps late", subject="user",
                        scope="topical", topics=("family",), origin="learned",
                    ),
                    CandidateAction(
                        action="add", text="Has grandchildren in Seattle", subject="user",
                        scope="topical", topics=("family",), origin="learned",
                    ),
                    CandidateAction(
                        action="add", text="Lives with stepson", subject="user",
                        scope="topical", topics=("family",), origin="learned",
                    ),
                    CandidateAction(
                        action="add", text="Has a young child", subject="user",
                        scope="topical", topics=("family",), origin="learned",
                    ),
                ),
            ),
        )
        self.assertEqual(len(res.added_ids), 1)
        self.assertEqual(res.dropped_invalid_count, 5)
        self.assertEqual(self.store.get_all_facts("u6")[0].text, "Has a young child")

    def test_replace_key_owned_by_different_row_and_db_error_rollback(self) -> None:
        # Row X (unkeyed) and Row Y (key='location')
        r1 = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c01",
            started_at="2026-10-02T09:14:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add", text="User is vegetarian", subject="user",
                        scope="topical", topics=("food",), origin="learned",
                    ),
                    CandidateAction(
                        action="add", text="User lives in Mumbai", subject="user",
                        key="location", scope="topical", topics=("location",), origin="learned",
                    ),
                ),
            ),
        )
        row_x_id, row_y_id = r1.added_ids[0], r1.added_ids[1]

        # Replace targeting row_x_id but carrying key='location' -> redirects to row_y_id cleanly
        r2 = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c19",
            started_at="2026-11-02T08:50:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="replace", target_id=row_x_id, text="User moved to Pune",
                        subject="user", key="location", scope="topical",
                        topics=("location",), origin="learned",
                    ),
                ),
            ),
        )
        self.assertIsNone(r2.aborted_reason)
        self.assertEqual(r2.replaced_ids, [row_y_id])
        self.assertEqual(self.store.get_fact_by_id("u1", row_x_id).text, "User is vegetarian")
        self.assertEqual(self.store.get_fact_by_id("u1", row_y_id).text, "User moved to Pune")

        # Simulated DB IntegrityError via SQLite trigger -> rolls back, returns aborted_reason, leaves unprocessed
        self.store.conn.execute(
            "CREATE TRIGGER fail_insert BEFORE INSERT ON facts "
            "BEGIN SELECT RAISE(ABORT, 'SECRET_DB_ERROR'); END;"
        )
        with self.assertLogs("harmony_memory.gate", level=logging.ERROR):
            r3 = apply_extraction_run(
                self.store,
                user_id="u1",
                conversation_id="c99",
                started_at="2026-11-05T08:50:00+05:30",
                extraction=ExtractionOutput(
                    speaker_is_other=False,
                    do_not_save=False,
                    candidates=(
                        CandidateAction(
                            action="add", text="Should roll back", subject="user",
                            scope="topical", topics=("misc",), origin="learned",
                        ),
                    ),
                ),
            )
        self.assertEqual(r3.aborted_reason, "db_error:IntegrityError")
        self.assertFalse(self.store.is_conversation_processed("c99"))

    def test_parse_iso_all_shapes_utc_aware(self) -> None:
        d_date = parse_iso("2027-01-15")
        d_z = parse_iso("2027-01-15T10:00:00Z")
        d_naive = parse_iso("2027-01-15T10:00:00")
        d_offset = parse_iso("2026-10-02T09:14:00+05:30")

        for dt in (d_date, d_z, d_naive, d_offset):
            self.assertEqual(dt.tzinfo, timezone.utc)

        # Comparable without TypeError
        self.assertTrue(d_offset < d_date < d_z)
        self.assertEqual(d_z, d_naive)

        # Gate accepts date-only expires_at
        res = apply_extraction_run(
            self.store,
            user_id="u4",
            conversation_id="c30",
            started_at="2026-11-25T21:00:00-05:00",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add", text="Editor deadline is Jan 15", subject="user",
                        scope="topical", topics=("writing",), origin="learned",
                        expires_at="2027-01-15",
                    ),
                ),
            ),
        )
        self.assertEqual(len(res.added_ids), 1)

    def test_expired_explicit_fact_is_evictable_live_explicit_is_not(self) -> None:
        apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c01",
            started_at="2026-10-01T10:00:00+00:00",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add", text="Expired explicit fact", subject="user",
                        scope="topical", topics=("event",), origin="explicit_request",
                        expires_at="2026-10-02T00:00:00+00:00",
                    ),
                    CandidateAction(
                        action="add", text="Live explicit fact", subject="user",
                        scope="topical", topics=("work",), origin="explicit_request",
                    ),
                ),
            ),
            max_facts_per_user=2,
        )

        # At 2026-10-05, Expired explicit fact is evicted; Live explicit fact is kept;
        # second new fact is dropped over cap since Live explicit cannot be evicted.
        res2 = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c02",
            started_at="2026-10-05T10:00:00+00:00",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add", text="New fact 1", subject="user",
                        scope="global", topics=("style",), origin="learned",
                    ),
                    CandidateAction(
                        action="add", text="New fact 2", subject="user",
                        scope="topical", topics=("work",), origin="learned",
                    ),
                ),
            ),
            max_facts_per_user=2,
        )
        self.assertEqual(len(res2.evicted_ids), 1)
        self.assertEqual(len(res2.added_ids), 1)
        self.assertEqual(res2.dropped_over_cap_count, 1)
        texts = {f.text for f in self.store.get_all_facts("u1")}
        self.assertEqual(texts, {"Live explicit fact", "New fact 1"})

    def test_trailing_punctuation_and_quotes_normalized(self) -> None:
        res = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c01",
            started_at="2026-10-02T09:14:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add", text="Has a young child.", subject="user",
                        scope="topical", topics=("family",), origin="learned",
                    ),
                    CandidateAction(
                        action="add", text="Name is Kinzo", subject="user",
                        scope="topical", topics=("identity",), origin="learned",
                    ),
                    CandidateAction(
                        action="add", text='"Name is Kinzo."', subject="user",
                        scope="topical", topics=("identity",), origin="learned",
                    ),
                ),
            ),
        )
        self.assertEqual(len(res.added_ids), 2)
        self.assertEqual(res.dropped_duplicate_count, 1)

    def test_delete_always_wins_over_replace_regardless_of_order(self) -> None:
        r1 = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c01",
            started_at="2026-10-02T09:14:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add", text="Old fact", subject="user",
                        scope="topical", topics=("work",), origin="learned",
                    ),
                ),
            ),
        )
        fact_id = r1.added_ids[0]

        # replace comes BEFORE delete for the same fact_id
        r2 = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c02",
            started_at="2026-10-03T09:14:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="replace", target_id=fact_id, text="Updated fact",
                        subject="user", scope="topical", topics=("work",), origin="learned",
                    ),
                    CandidateAction(action="delete", target_id=fact_id),
                ),
            ),
        )
        self.assertIsNone(r2.aborted_reason)
        self.assertEqual(r2.deleted_ids, [fact_id])
        self.assertEqual(r2.replaced_ids, [])
        self.assertEqual(r2.dropped_invalid_count, 1)
        self.assertEqual(self.store.get_all_facts("u1"), [])

    def test_rollback_clears_report_lists(self) -> None:
        r1 = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c01",
            started_at="2026-10-02T09:14:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add", text="Existing fact", subject="user",
                        scope="topical", topics=("work",), origin="learned",
                    ),
                ),
            ),
        )
        existing_id = r1.added_ids[0]

        # Delete succeeds inside txn, then INSERT hits trigger -> rollback must clear deleted_ids & added_ids
        self.store.conn.execute(
            "CREATE TRIGGER fail_insert_rollback BEFORE INSERT ON facts "
            "BEGIN SELECT RAISE(ABORT, 'SECRET_DB_ERROR'); END;"
        )
        with self.assertLogs("harmony_memory.gate", level=logging.ERROR):
            r2 = apply_extraction_run(
                self.store,
                user_id="u1",
                conversation_id="c02",
                started_at="2026-10-03T09:14:00+05:30",
                extraction=ExtractionOutput(
                    speaker_is_other=False,
                    do_not_save=False,
                    candidates=(
                        CandidateAction(action="delete", target_id=existing_id),
                        CandidateAction(
                            action="add", text="New fact", subject="user",
                            scope="topical", topics=("work",), origin="learned",
                        ),
                    ),
                ),
            )
        self.assertEqual(r2.aborted_reason, "db_error:IntegrityError")
        self.assertEqual(r2.deleted_ids, [])
        self.assertEqual(r2.replaced_ids, [])
        self.assertEqual(r2.added_ids, [])
        self.assertEqual(r2.evicted_ids, [])
        self.assertEqual(r2.dropped_over_cap_count, 0)
        self.assertEqual(len(self.store.get_all_facts("u1")), 1)
        self.assertFalse(self.store.is_conversation_processed("c02"))

    def test_invalid_started_at_aborts_unprocessed(self) -> None:
        with self.assertLogs("harmony_memory.gate", level=logging.WARNING):
            res = apply_extraction_run(
                self.store,
                user_id="u1",
                conversation_id="c_bad_date",
                started_at="not-a-valid-date",
                extraction=ExtractionOutput(
                    speaker_is_other=False,
                    do_not_save=False,
                    candidates=(),
                ),
            )
        self.assertEqual(res.aborted_reason, "invalid_started_at")
        self.assertFalse(self.store.is_conversation_processed("c_bad_date"))

    def test_date_only_expires_at_end_of_day(self) -> None:
        res = apply_extraction_run(
            self.store,
            user_id="u4",
            conversation_id="c30",
            started_at="2026-11-25T21:00:00-05:00",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add", text="Editor deadline is Jan 15", subject="user",
                        scope="topical", topics=("writing",), origin="learned",
                        expires_at="2027-01-15",
                    ),
                ),
            ),
        )
        self.assertEqual(len(res.added_ids), 1)
        # Still visible at noon on 2027-01-15
        self.assertEqual(len(self.store.get_active_facts("u4", "2027-01-15T12:00:00Z")), 1)
        # Hidden on 2027-01-16
        self.assertEqual(len(self.store.get_active_facts("u4", "2027-01-16T00:00:00Z")), 0)

    def test_same_day_date_only_expires_at_not_dropped(self) -> None:
        res = apply_extraction_run(
            self.store,
            user_id="u1",
            conversation_id="c01",
            started_at="2026-10-02T09:14:00+05:30",
            extraction=ExtractionOutput(
                speaker_is_other=False,
                do_not_save=False,
                candidates=(
                    CandidateAction(
                        action="add", text="Same-day event", subject="user",
                        scope="topical", topics=("event",), origin="learned",
                        expires_at="2026-10-02",
                    ),
                ),
            ),
        )
        self.assertEqual(len(res.added_ids), 1)
        self.assertEqual(res.dropped_invalid_count, 0)


if __name__ == "__main__":
    unittest.main()
