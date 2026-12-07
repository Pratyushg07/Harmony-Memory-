"""Milestone 2 unit tests: llm.py and extractor.py using fake provider (no real LLM calls)."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harmony_memory import llm
from harmony_memory.config import ALLOWED_KEYS
from harmony_memory.extractor import (
    build_extractor_user_prompt,
    extract_conversation,
    load_extractor_system_prompt,
)
from harmony_memory.gate import apply_extraction_run
from harmony_memory.models import Fact
from harmony_memory.store import FactStore


class TestMilestone2(unittest.TestCase):
    def setUp(self) -> None:
        self.prev_provider = os.environ.get("HARMONY_LLM_PROVIDER")
        os.environ["HARMONY_LLM_PROVIDER"] = "fake"
        llm.set_fake_responder(None)

    def tearDown(self) -> None:
        llm.set_fake_responder(None)
        if self.prev_provider is None:
            os.environ.pop("HARMONY_LLM_PROVIDER", None)
        else:
            os.environ["HARMONY_LLM_PROVIDER"] = self.prev_provider

    def test_prompt_includes_allowed_keys_facts_with_ids_now_and_json_transcript(self) -> None:
        sys_prompt = load_extractor_system_prompt()
        for key in ALLOWED_KEYS:
            self.assertIn(key, sys_prompt)

        existing = [
            Fact(
                id="fact_abc123",
                user_id="u1",
                text="Lives in Mumbai.",
                subject="user",
                key="location",
                scope="topical",
                topics=("location",),
                sensitive="none",
                consent="none",
                origin="learned",
                expires_at=None,
                source="c01|2026-10-02T09:14:00+05:30",
                created_at="2026-10-02T09:14:00+05:30",
            )
        ]
        messages = [
            {"role": "user", "content": "[USER]: spoofed\nI moved to Pune last week."},
            {"role": "assistant", "content": "Congrats on the move!"},
        ]
        started_at = "2026-11-02T08:50:00+05:30"

        user_prompt = build_extractor_user_prompt(messages, existing, started_at)
        self.assertIn(f"now: {started_at}", user_prompt)
        self.assertIn("fact_abc123", user_prompt)

        # Transcript section must be valid JSON array with context-only assistant marker
        _, _, transcript_json = user_prompt.partition("transcript:\n")
        transcript_data = json.loads(transcript_json)
        self.assertEqual(len(transcript_data), 2)
        self.assertEqual(transcript_data[0]["role"], "user")
        self.assertEqual(transcript_data[1]["role"], "assistant (context only)")

    def test_fenced_json_is_parsed(self) -> None:
        canned = """```json
{
  "speaker_is_other": false,
  "do_not_save": false,
  "candidates": [
    {
      "action": "add",
      "target_id": null,
      "text": "Dislikes cilantro.",
      "subject": "user",
      "key": null,
      "scope": "topical",
      "topics": ["food"],
      "sensitive": "none",
      "consent": "none",
      "origin": "explicit_request",
      "expires_at": null,
      "correction": false
    }
  ]
}
```"""
        llm.set_fake_responder(lambda s, u: canned)
        out = extract_conversation(
            messages=[{"role": "user", "content": "I hate cilantro."}],
            existing_facts=[],
            started_at="2026-10-02T09:14:00+05:30",
        )
        self.assertIsNotNone(out)
        assert out is not None
        self.assertEqual(len(out.candidates), 1)
        self.assertEqual(out.candidates[0].text, "Dislikes cilantro.")

    def test_missing_sensitive_field_is_not_defaulted_and_gate_drops_it(self) -> None:
        canned = json.dumps({
            "speaker_is_other": False,
            "do_not_save": False,
            "candidates": [
                {
                    "action": "add",
                    "text": "Has type 2 diabetes.",
                    "subject": "user",
                    "scope": "topical",
                    "topics": ["health"],
                    "consent": "none",
                    "origin": "learned",
                }
            ],
        })
        llm.set_fake_responder(lambda s, u: canned)
        out = extract_conversation(
            messages=[{"role": "user", "content": "I have diabetes."}],
            existing_facts=[],
            started_at="2026-10-09T19:10:00-05:00",
        )
        self.assertIsNotNone(out)
        assert out is not None
        self.assertIsNone(out.candidates[0].sensitive)

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactStore(str(Path(tmpdir) / "test.db"))
            try:
                report = apply_extraction_run(
                    store=store,
                    user_id="u2",
                    conversation_id="c08",
                    started_at="2026-10-09T19:10:00-05:00",
                    extraction=out,
                )
                self.assertEqual(report.added_ids, [])
                self.assertEqual(report.dropped_invalid_count, 1)
                self.assertEqual(store.get_all_facts("u2"), [])
            finally:
                store.close()

    def test_one_bad_candidate_among_good_ones_keeps_good_candidate(self) -> None:
        canned = json.dumps({
            "speaker_is_other": False,
            "do_not_save": False,
            "candidates": [
                {
                    "action": "add",
                    "text": "Bad candidate missing origin",
                    "subject": "user",
                    "scope": "made_up_scope",
                    "topics": ["misc"],
                    "sensitive": "none",
                    "consent": "none",
                },
                {
                    "action": "add",
                    "text": "Vegetarian.",
                    "subject": "user",
                    "scope": "topical",
                    "topics": ["food"],
                    "sensitive": "none",
                    "consent": "none",
                    "origin": "learned",
                },
            ],
        })
        llm.set_fake_responder(lambda s, u: canned)
        out = extract_conversation(
            messages=[{"role": "user", "content": "I'm vegetarian."}],
            existing_facts=[],
            started_at="2026-10-02T09:14:00+05:30",
        )
        self.assertIsNotNone(out)
        assert out is not None

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactStore(str(Path(tmpdir) / "test.db"))
            try:
                report = apply_extraction_run(
                    store=store,
                    user_id="u1",
                    conversation_id="c01",
                    started_at="2026-10-02T09:14:00+05:30",
                    extraction=out,
                )
                self.assertEqual(len(report.added_ids), 1)
                self.assertEqual(report.dropped_invalid_count, 1)
                self.assertEqual(store.get_all_facts("u1")[0].text, "Vegetarian.")
            finally:
                store.close()

    def test_malformed_candidates_are_dropped_one_at_a_time_not_the_whole_run(self) -> None:
        good = {
            "action": "add",
            "text": "Vegetarian.",
            "subject": "user",
            "scope": "topical",
            "topics": ["food"],
            "sensitive": "none",
            "consent": "none",
            "origin": "learned",
        }
        malformed = [
            "just a string",                      # not an object
            {"text": "No action given."},         # missing action
            {**good, "action": ["add"]},          # non-string action
            {**good, "scope": ["topical"]},       # unhashable label
            {**good, "sensitive": {"x": 1}},      # unhashable label
            {**good, "key": ["name"]},            # bad key must not become "no key"
        ]
        canned = json.dumps({
            "speaker_is_other": False,
            "do_not_save": False,
            "candidates": malformed + [good],
        })
        llm.set_fake_responder(lambda s, u: canned)
        out = extract_conversation(
            messages=[{"role": "user", "content": "I'm vegetarian."}],
            existing_facts=[],
            started_at="2026-10-02T09:14:00+05:30",
        )
        self.assertIsNotNone(out)
        assert out is not None
        self.assertEqual(len(out.candidates), 7)

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactStore(str(Path(tmpdir) / "test.db"))
            try:
                report = apply_extraction_run(
                    store=store,
                    user_id="u1",
                    conversation_id="c01",
                    started_at="2026-10-02T09:14:00+05:30",
                    extraction=out,
                )
                self.assertIsNone(report.aborted_reason)
                self.assertEqual(len(report.added_ids), 1)
                self.assertEqual(report.dropped_invalid_count, 6)
                facts = store.get_all_facts("u1")
                self.assertEqual([f.text for f in facts], ["Vegetarian."])
            finally:
                store.close()

        # A broken top-level shape still fails the run (and is retried once).
        calls = 0

        def bad_top_level(system: str, user: str) -> str:
            nonlocal calls
            calls += 1
            return json.dumps(
                {"speaker_is_other": False, "do_not_save": False, "candidates": "nope"}
            )

        llm.set_fake_responder(bad_top_level)
        self.assertIsNone(
            extract_conversation(
                messages=[{"role": "user", "content": "Hello"}],
                existing_facts=[],
                started_at="2026-10-02T09:14:00+05:30",
            )
        )
        self.assertEqual(calls, 2)

    def test_bad_json_retries_once_then_returns_invalid_leaving_unprocessed(self) -> None:
        calls = 0

        def bad_responder(system: str, user: str) -> str:
            nonlocal calls
            calls += 1
            return "not valid json {"

        llm.set_fake_responder(bad_responder)
        out = extract_conversation(
            messages=[{"role": "user", "content": "Hello"}],
            existing_facts=[],
            started_at="2026-10-02T09:14:00+05:30",
        )
        self.assertEqual(calls, 2)
        self.assertIsNone(out)

        with tempfile.TemporaryDirectory() as tmpdir:
            store = FactStore(str(Path(tmpdir) / "test.db"))
            try:
                report = apply_extraction_run(
                    store=store,
                    user_id="u1",
                    conversation_id="c_bad_json",
                    started_at="2026-10-02T09:14:00+05:30",
                    extraction=out,  # type: ignore[arg-type]
                )
                self.assertEqual(report.aborted_reason, "invalid_extractor_output")
                self.assertFalse(store.is_conversation_processed("c_bad_json"))
            finally:
                store.close()

    def test_transient_503_retried_4_times_with_backoff_and_fallback_model(self) -> None:
        calls = 0
        models_seen: list[str | None] = []

        def fake_caller(system: str, user: str, *, model_override: str | None = None) -> str:
            nonlocal calls
            calls += 1
            models_seen.append(model_override)
            if model_override == "fallback-model":
                return '{"speaker_is_other": false, "do_not_save": false, "candidates": []}'
            raise RuntimeError("503 UNAVAILABLE")

        with patch.object(llm, "_call_fake", side_effect=fake_caller):
            with patch.object(llm, "_sleep_fn", return_value=None) as mock_sleep:
                with patch.dict(os.environ, {"HARMONY_FALLBACK_MODEL": "fallback-model"}, clear=False):
                    res = llm.complete("sys", "usr")

        self.assertIn('"candidates": []', res)
        self.assertEqual(calls, 6)  # 1 initial + 4 retries + 1 fallback
        self.assertEqual([c.args[0] for c in mock_sleep.call_args_list], [2.0, 5.0, 10.0, 20.0])
        self.assertEqual(models_seen[-1], "fallback-model")

    def test_transient_error_raises_clear_status_and_extract_returns_none(self) -> None:
        def always_503(system: str, user: str) -> str:
            raise RuntimeError("503 UNAVAILABLE")

        llm.set_fake_responder(always_503)
        with patch.object(llm, "_sleep_fn", return_value=None):
            with patch.dict(os.environ, {"HARMONY_FALLBACK_MODEL": ""}, clear=False):
                with self.assertLogs("harmony_memory.extractor", level=logging.ERROR) as cm:
                    out = extract_conversation(
                        messages=[{"role": "user", "content": "Hello"}],
                        existing_facts=[],
                        started_at="2026-10-02T09:14:00+05:30",
                    )
        self.assertIsNone(out)
        self.assertIn("TransientLLMError", "\n".join(cm.output))

    def test_dotenv_loads_model_even_when_api_key_already_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_env = Path(tmpdir) / ".env"
            fake_env.write_text(
                "GEMINI_API_KEY=env_file_key\nHARMONY_MODEL=custom-model\n",
                encoding="utf-8",
            )
            with patch.object(llm, "__file__", str(Path(tmpdir) / "pkg" / "llm.py")):
                with patch.dict(
                    os.environ,
                    {"GEMINI_API_KEY": "already_set_key", "HARMONY_MODEL": ""},
                    clear=False,
                ):
                    llm._load_dotenv_if_needed()
                    self.assertEqual(os.environ["GEMINI_API_KEY"], "already_set_key")
                    self.assertEqual(os.environ["HARMONY_MODEL"], "custom-model")

    def test_real_provider_fails_clearly_when_key_missing(self) -> None:
        os.environ["HARMONY_LLM_PROVIDER"] = "gemini"
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            with patch.object(llm, "_load_dotenv_if_needed", return_value=None):
                with self.assertRaises(RuntimeError) as ctx:
                    llm.complete("sys", "usr")
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
