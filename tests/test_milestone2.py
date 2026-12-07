"""Milestone 2 unit tests: llm.py and extractor.py using fake provider (no real LLM calls)."""

from __future__ import annotations

import json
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

    def test_prompt_includes_allowed_keys_facts_with_ids_now_and_context_marker(self) -> None:
        sys_prompt = load_extractor_system_prompt()
        for key in ALLOWED_KEYS:
            self.assertIn(key, sys_prompt)

        existing = [
            Fact(
                id="fact_abc123",
                user_id="u1",
                text="User lives in Mumbai.",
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
            {"role": "user", "content": "I moved to Pune last week."},
            {"role": "assistant", "content": "Congrats on the move!"},
        ]
        started_at = "2026-11-02T08:50:00+05:30"

        user_prompt = build_extractor_user_prompt(messages, existing, started_at)
        self.assertIn(f"now: {started_at}", user_prompt)
        self.assertIn("fact_abc123", user_prompt)
        self.assertIn("[USER]: I moved to Pune last week.", user_prompt)
        self.assertIn("[ASSISTANT (context only)]: Congrats on the move!", user_prompt)

    def test_fenced_json_is_parsed(self) -> None:
        canned = """```json
{
  "speaker_is_other": false,
  "do_not_save": false,
  "candidates": [
    {
      "action": "add",
      "target_id": null,
      "text": "User dislikes cilantro.",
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
        calls = 0

        def responder(system: str, user: str) -> str:
            nonlocal calls
            calls += 1
            return canned

        llm.set_fake_responder(responder)
        out = extract_conversation(
            messages=[{"role": "user", "content": "I hate cilantro."}],
            existing_facts=[],
            started_at="2026-10-02T09:14:00+05:30",
        )
        self.assertEqual(calls, 1)
        self.assertIsNotNone(out)
        assert out is not None
        self.assertEqual(len(out.candidates), 1)
        self.assertEqual(out.candidates[0].text, "User dislikes cilantro.")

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

    def test_429_retried_up_to_3_times_then_raises(self) -> None:
        calls = 0

        def rate_limited(system: str, user: str) -> str:
            nonlocal calls
            calls += 1
            raise llm.RateLimitError("429 RESOURCE_EXHAUSTED")

        llm.set_fake_responder(rate_limited)
        with patch.object(llm, "_sleep_fn", return_value=None) as mock_sleep:
            with self.assertRaises(llm.RateLimitError) as ctx:
                llm.complete("sys", "usr")

        self.assertEqual(calls, 4)  # initial + 3 retries
        self.assertEqual(mock_sleep.call_count, 3)
        self.assertIn("3 retries", str(ctx.exception))

    def test_real_provider_fails_clearly_when_key_missing(self) -> None:
        os.environ["HARMONY_LLM_PROVIDER"] = "gemini"
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            with patch.object(llm, "_load_dotenv_if_needed", return_value=None):
                with self.assertRaises(RuntimeError) as ctx:
                    llm.complete("sys", "usr")
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
