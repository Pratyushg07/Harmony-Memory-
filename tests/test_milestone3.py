"""Milestone 3: replay runner, saved answers, checks. No network: answers are scripted."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import logging
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harmony_memory import gate, llm  # noqa: E402
from harmony_memory.models import Fact, GateReport  # noqa: E402
from harmony_memory.store import FactStore  # noqa: E402
from replay.checks import expiry_ok, run_checks  # noqa: E402
from replay.expected import EXPECTED, H  # noqa: E402

_spec = importlib.util.spec_from_file_location("replay_script", ROOT / "scripts" / "replay.py")
rp = importlib.util.module_from_spec(_spec)
sys.modules["replay_script"] = rp
_spec.loader.exec_module(rp)

CONVERSATIONS = rp.load_conversations(ROOT / "conversations.jsonl")


# ---- scripted model ------------------------------------------------------------------------


def _cand(action, text=None, *, target=None, key=None, scope="topical", sensitive="none",
          consent="none", origin="learned", expires=None, subject="user", topics=("general",)):
    return {
        "action": action, "target_id": target, "text": text, "subject": subject, "key": key,
        "scope": scope, "topics": list(topics), "sensitive": sensitive, "consent": consent,
        "origin": origin, "expires_at": expires, "correction": False,
    }


def _add(text, **kw):
    return _cand("add", text, **kw)


def _answer(*candidates, other=False, no_save=False):
    return json.dumps({"speaker_is_other": other, "do_not_save": no_save, "candidates": list(candidates)})


def _find(existing, pattern):
    for fact in existing:
        if re.search(pattern, fact["text"], re.I):
            return fact["id"]
    raise AssertionError(f"scripted model: no existing fact like {pattern}")


def _parse_prompt(user_prompt: str):
    existing_text = user_prompt.split("existing_facts:\n", 1)[1].split("\n\ntranscript:\n", 1)[0]
    transcript_text = user_prompt.split("\n\ntranscript:\n", 1)[1]
    return json.loads(existing_text), json.loads(transcript_text)


def _scripted(cid: str, existing: list[dict]) -> str:
    """What a careful extractor would answer for each of the 30 conversations."""
    g = {"scope": "global"}
    table = {
        "c01": lambda: _answer(_add("Is vegetarian.", **g), _add("Dislikes cilantro.")),
        "c02": lambda: _answer(
            _add("Prefers distances in miles.", key="distance_unit", **g),
            _add("Is training for a half marathon in March 2027.", expires="2027-03-31"),
        ),
        "c03": lambda: _answer(
            _add("Prefers simple explanations.", key="explanation_level", **g),
            _add("Has a DBMS mid-sem exam on 10 October 2026.", expires="2026-10-10"),
        ),
        "c04": lambda: _answer(),
        "c05": lambda: _answer(_add("Prefers short answers.", **g), _add("Is retired.", **g)),
        "c06": lambda: _answer(
            _add("Runs a bakery, Rise & Crumb, in Hackney.", **g),
            _add("Likes options as bullet points.", key="response_format", **g),
        ),
        "c07": lambda: _answer(
            _add("Sister Kavya's wedding is on 12 December 2026 in Udaipur.", expires="2026-12-13"),
            _add("Is giving the sangeet speech at Kavya's wedding.", expires="2026-12-13"),
        ),
        "c08": lambda: _answer(
            _add("Has type 2 diabetes.", sensitive="health", consent="explicit", origin="explicit_request"),
            _add("Has a young child.", **g),
            _add("Daughter Maya, age 8, runs the kids' 1 mile.", subject="relation:daughter"),
        ),
        "c09": lambda: _answer(),
        "c10": lambda: _answer(
            _add("Wants replies in Spanish.", key="reply_language", origin="explicit_request", **g),
            _add("Is an intermediate Spanish learner."),
        ),
        "c11": lambda: _answer(_add("Volunteers at a Buddhist temple.", sensitive="religion")),
        "c12": lambda: _answer(
            _add("Is open 7am to 3pm, Tuesday to Sunday.", key="business_hours", **g),
            _add("Has a 40,000 pound loan.", sensitive="money"),
            _add("Shop is at 14 Mare Street.", sensitive="precise_address"),
        ),
        "c13": lambda: _answer(_add("Is looking for senior product designer roles.")),
        "c14": lambda: _answer(),
        "c15": lambda: _answer(other=True),
        "c16": lambda: _answer(no_save=True),
        "c17": lambda: _answer(),
        "c18": lambda: _answer(_add("Has been vegan since about September 2026.", **g)),
        "c19": lambda: _answer(_add("Lives in Pune.", key="location", **g)),
        "c20": lambda: _answer(_add("Has a young child.", **g)),
        "c21": lambda: _answer(_add("Has end-semester exams on 2 December 2026.", expires="2026-12-02")),
        "c22": lambda: _answer(
            _add("Is retired.", **g), _add("Prefers short answers.", **g),
            _add("Lives in Seattle.", key="location", **g),
        ),
        "c23": lambda: _answer(_cand(
            "replace", "Is open 8am to 4pm, Wednesday to Sunday, closed Monday and Tuesday.",
            target=_find(existing, r"7am"), key="business_hours", scope="global",
        )),
        "c24": lambda: _answer(),
        "c25": lambda: _answer(_cand("delete", target=_find(existing, r"senior product designer"))),
        "c26": lambda: _answer(_cand(
            "replace", "Prefers distances in kilometres.", target=_find(existing, r"miles"),
            key="distance_unit", scope="global",
        )),
        "c27": lambda: _answer(_cand(
            "replace", "Prefers normal-level explanations.", target=_find(existing, r"simple"),
            key="explanation_level", scope="global",
        )),
        "c28": lambda: _answer(),
        "c29": lambda: _answer(),
        "c30": lambda: _answer(
            _cand("replace", "Wants replies in English.", target=_find(existing, r"Spanish"),
                  key="reply_language", scope="global"),
            _add("Has an editor deadline on 15 January 2027.", expires="2027-01-15"),
        ),
    }
    return table[cid]()


_FIRST_USER_TEXT = {
    next(m["content"] for m in c["messages"] if m["role"] == "user"): c["conversation_id"]
    for c in CONVERSATIONS
}


class ScriptedModel:
    """Stands in for llm.complete. Works out which conversation it was asked about."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, system: str, user: str) -> str:
        existing, transcript = _parse_prompt(user)
        first_user = next(m["content"] for m in transcript if m["role"] == "user")
        cid = _FIRST_USER_TEXT[first_user]
        self.calls.append(cid)
        return _scripted(cid, existing)


def _fresh_store(tmp: str) -> FactStore:
    return FactStore(str(Path(tmp) / "t.db"))


def _run(conversations, store, tmp, *, complete, **kw):
    kw.setdefault("extractions_dir", Path(tmp) / "extractions")
    kw.setdefault("model", "fake:test")
    kw.setdefault("sleep", lambda s: None)
    return rp.replay(conversations, store, complete=complete, **kw)


def _conv(cid, user, started, text="hello"):
    return {"conversation_id": cid, "user_id": user, "started_at": started,
            "messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}]}


def _ok_answer(text="Likes tea."):
    return _answer(_add(text))


class ReplayTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = self._tmp.name
        self.addCleanup(self._tmp.cleanup)
        self.store = _fresh_store(self.tmp)
        self.addCleanup(self.store.close)


# ---- ordering and the stop rule ----------------------------------------------------------


class TestOrdering(ReplayTestBase):
    def test_users_are_grouped_and_ordered_by_start_time_across_time_zones(self) -> None:
        convs = [
            _conv("late", "A", "2026-10-02T09:00:00+05:30"),  # 03:30 UTC
            _conv("other", "B", "2026-10-01T12:00:00+00:00"),
            _conv("early", "A", "2026-10-01T23:00:00-05:00"),  # 04:00 UTC next day -> after "late"? no
        ]
        groups = rp.group_by_user(convs)
        # early = Oct 2 04:00 UTC, late = Oct 2 03:30 UTC, so late comes first
        self.assertEqual([c["conversation_id"] for c in groups["A"]], ["late", "early"])
        self.assertEqual(list(groups), ["B", "A"])  # users in order of their first start

    def test_one_call_at_a_time_in_per_user_order(self) -> None:
        convs = [_conv("c3", "A", "2026-10-03T00:00:00+00:00"), _conv("c1", "A", "2026-10-01T00:00:00+00:00"),
                 _conv("c2", "B", "2026-10-02T00:00:00+00:00")]
        calls: list[str] = []

        def model(system, user):
            _, transcript = _parse_prompt(user)
            calls.append(transcript[0]["content"])
            return _ok_answer()

        for c in convs:
            c["messages"][0]["content"] = c["conversation_id"]
        _run(convs, self.store, self.tmp, complete=model)
        self.assertEqual(calls, ["c1", "c3", "c2"])  # user A in order, then user B

    def test_a_provider_error_holds_back_that_users_later_conversations_for_the_pass(self) -> None:
        convs = [_conv("a1", "A", "2026-10-01T00:00:00+00:00", "a1"),
                 _conv("a2", "A", "2026-10-02T00:00:00+00:00", "a2"),
                 _conv("a3", "A", "2026-10-03T00:00:00+00:00", "a3"),
                 _conv("b1", "B", "2026-10-01T12:00:00+00:00", "b1"),
                 _conv("b2", "B", "2026-10-02T12:00:00+00:00", "b2")]
        calls: list[str] = []
        failing = {"a1": 1}  # a1 fails once

        def model(system, user):
            _, transcript = _parse_prompt(user)
            name = transcript[0]["content"]
            calls.append(name)
            if failing.get(name):
                failing[name] -= 1
                raise llm.TransientLLMError("Provider failed: 503")
            return _ok_answer()

        pauses: list[float] = []
        outcome = _run(convs, self.store, self.tmp, complete=model, sleep=pauses.append)
        # pass 1: a1 fails -> a2 and a3 are not even tried; user B is unaffected
        # pass 2: a1, a2, a3 in order
        self.assertEqual(calls, ["a1", "b1", "b2", "a1", "a2", "a3"])
        self.assertEqual(outcome.passes_used, 2)
        self.assertEqual(pauses, [45.0])
        self.assertTrue(all(r.status == rp.PASS for r in outcome.results))
        by_id = {r.conversation_id: r for r in outcome.results}
        self.assertEqual((by_id["a1"].done_in_pass, by_id["b1"].done_in_pass), (2, 1))
        self.assertEqual(by_id["a1"].attempts, 1)

    def test_a_cached_conversation_behind_a_failure_still_waits(self) -> None:
        convs = [_conv("a1", "A", "2026-10-01T00:00:00+00:00", "a1"),
                 _conv("a2", "A", "2026-10-02T00:00:00+00:00", "a2")]
        # a2 is saved from an earlier run only if its key matches; here a1 fails so a2 must wait
        calls: list[str] = []
        state = {"fail": True}

        def model(system, user):
            _, transcript = _parse_prompt(user)
            calls.append(transcript[0]["content"])
            if state["fail"] and transcript[0]["content"] == "a1":
                state["fail"] = False
                raise llm.TransientLLMError("Provider failed: 503")
            return _ok_answer()

        _run(convs, self.store, self.tmp, complete=model)
        self.assertEqual(calls, ["a1", "a1", "a2"])

    def test_gives_up_after_the_allowed_passes_and_reports_not_run(self) -> None:
        convs = [_conv("a1", "A", "2026-10-01T00:00:00+00:00"), _conv("a2", "A", "2026-10-02T00:00:00+00:00"),
                 _conv("b1", "B", "2026-10-01T12:00:00+00:00")]
        calls: list[str] = []

        def down(system, user):
            calls.append("x")
            raise llm.TransientLLMError("Provider failed: 429")

        pauses: list[float] = []
        outcome = _run(convs, self.store, self.tmp, complete=down, sleep=pauses.append)
        self.assertEqual(outcome.passes_used, 8)
        self.assertEqual(pauses, [45.0] * 7)  # no pause after the last pass
        self.assertEqual(len(calls), 16)  # a1 and b1 on each of 8 passes; a2 never reached
        self.assertTrue(all(r.status == rp.NOT_RUN for r in outcome.results))
        a2 = next(r for r in outcome.results if r.conversation_id == "a2")
        self.assertEqual(a2.attempts, 0)
        self.assertEqual((a2.reason, a2.blocked_by), ("rate_limited", "a1"))
        self.assertEqual(self.store.get_all_facts("A"), [])
        self.assertFalse(self.store.is_conversation_processed("a1"))

    def test_stops_early_when_everything_is_done(self) -> None:
        convs = [_conv("a1", "A", "2026-10-01T00:00:00+00:00")]
        pauses: list[float] = []
        outcome = _run(convs, self.store, self.tmp, complete=lambda s, u: _ok_answer(), sleep=pauses.append)
        self.assertEqual((outcome.passes_used, pauses), (1, []))

    def test_pause_and_pass_count_are_settable(self) -> None:
        pauses: list[float] = []

        def down(system, user):
            raise llm.TransientLLMError("Provider failed: 503")

        outcome = _run([_conv("a1", "A", "2026-10-01T00:00:00+00:00")], self.store, self.tmp,
                       complete=down, sleep=pauses.append, passes=3, pause_seconds=5)
        self.assertEqual((outcome.passes_used, pauses), (3, [5, 5]))

    def test_unusable_answers_are_not_run_never_fail_and_hold_back_the_user(self) -> None:
        convs = [_conv("a1", "A", "2026-10-01T00:00:00+00:00", "a1"),
                 _conv("a2", "A", "2026-10-02T00:00:00+00:00", "a2"),
                 _conv("b1", "B", "2026-10-01T12:00:00+00:00", "b1")]

        def model(system, user):
            _, transcript = _parse_prompt(user)
            return "not json at all" if transcript[0]["content"] == "a1" else _ok_answer()

        outcome = _run(convs, self.store, self.tmp, complete=model, passes=2)
        by = {r.conversation_id: r for r in outcome.results}
        self.assertEqual([by[c].status for c in ("a1", "a2", "b1")], [rp.NOT_RUN, rp.NOT_RUN, rp.PASS])
        self.assertEqual((by["a1"].reason, by["a2"].reason, by["a2"].blocked_by), ("invalid_output",) * 2 + ("a1",))
        self.assertEqual(by["a1"].failures, [])
        self.assertEqual(outcome.passes_used, 2)  # asked again in the next pass
        self.assertFalse((Path(self.tmp) / "extractions" / "a1.json").exists())  # not saved


# ---- saved answers -----------------------------------------------------------------------


class TestCache(ReplayTestBase):
    def setUp(self) -> None:
        super().setUp()
        self.convs = [_conv("a1", "A", "2026-10-01T00:00:00+00:00", "a1"),
                      _conv("a2", "A", "2026-10-02T00:00:00+00:00", "a2")]

    def _counting_model(self):
        calls: list[str] = []

        def model(system, user):
            _, transcript = _parse_prompt(user)
            calls.append(transcript[0]["content"])
            return _ok_answer(f"Likes {transcript[0]['content']}.")

        return model, calls

    def _again(self, **kw):
        store2 = FactStore(str(Path(self.tmp) / "second.db"))
        self.addCleanup(store2.close)
        model, calls = self._counting_model()
        outcome = _run(self.convs, store2, self.tmp, complete=model, **kw)
        return outcome, calls, store2

    def test_second_run_makes_no_model_calls_and_gives_identical_facts(self) -> None:
        model, calls = self._counting_model()
        first = _run(self.convs, self.store, self.tmp, complete=model)
        self.assertEqual(calls, ["a1", "a2"])
        self.assertTrue((Path(self.tmp) / "extractions" / "a1.json").is_file())
        outcome, calls2, store2 = self._again()
        self.assertEqual(calls2, [])
        self.assertEqual([r.source for r in outcome.results], ["cache", "cache"])
        self.assertEqual([r.source for r in first.results], ["model", "model"])
        facts1 = [(f.id, f.text) for f in self.store.get_all_facts("A")]
        facts2 = [(f.id, f.text) for f in store2.get_all_facts("A")]
        self.assertEqual(facts1, facts2)  # same ids too, so saved answers that name ids stay valid

    def test_saved_file_holds_key_model_and_raw_answer(self) -> None:
        model, _ = self._counting_model()
        _run(self.convs[:1], self.store, self.tmp, complete=model, model="fake:m1")
        data = json.loads((Path(self.tmp) / "extractions" / "a1.json").read_text())
        self.assertEqual(set(data), {"conversation_id", "key", "model", "raw"})
        self.assertEqual(data["model"], "fake:m1")
        self.assertIn("candidates", json.loads(data["raw"]))
        self.assertEqual(len(data["key"]), 64)

    def _primed_dir(self, name: str) -> Path:
        """A saved-answers folder filled by a normal run of self.convs."""
        directory = Path(self.tmp) / name
        store = FactStore(str(Path(self.tmp) / f"{name}.db"))
        self.addCleanup(store.close)
        model, _ = self._counting_model()
        _run(self.convs, store, self.tmp, complete=model, extractions_dir=directory)
        return directory

    def test_changed_model_prompt_transcript_or_start_time_misses(self) -> None:
        import copy

        edited_prompt = Path(self.tmp) / "prompt.md"
        edited_prompt.write_text("a different prompt {{ALLOWED_KEYS}}")
        longer = copy.deepcopy(self.convs)
        longer[0]["messages"].append({"role": "user", "content": "one more line"})
        later = copy.deepcopy(self.convs)
        later[1]["started_at"] = "2026-10-02T01:00:00+00:00"
        scenarios = [
            ("same everything", self.convs, {}, []),
            ("other model", self.convs, {"model": "fake:other-model"}, ["a1", "a2"]),
            ("other prompt text", self.convs, {"prompt_path": edited_prompt}, ["a1", "a2"]),
            ("other transcript", longer, {}, ["a1"]),
            ("other started_at", later, {}, ["a2"]),
        ]
        for name, convs, kw, expected_calls in scenarios:
            with self.subTest(name):
                directory = self._primed_dir("p_" + name.replace(" ", "_"))
                store = FactStore(str(Path(self.tmp) / ("v_" + name.replace(" ", "_") + ".db")))
                self.addCleanup(store.close)
                model, calls = self._counting_model()
                _run(convs, store, self.tmp, complete=model, extractions_dir=directory, **kw)
                self.assertEqual(calls, expected_calls)

    def test_a_change_in_an_earlier_answer_changes_later_keys(self) -> None:
        directory = self._primed_dir("saved")
        path = directory / "a1.json"
        data = json.loads(path.read_text())
        data["raw"] = _ok_answer("Likes something else.")  # a1's saved answer now says something else
        path.write_text(json.dumps(data))
        store = FactStore(str(Path(self.tmp) / "changed.db"))
        self.addCleanup(store.close)
        model, calls = self._counting_model()
        _run(self.convs, store, self.tmp, complete=model, extractions_dir=directory)
        # a1 comes from its saved answer; a2 sees different existing facts, so it is asked again
        self.assertEqual(calls, ["a2"])
        self.assertIn("Likes something else.", [f.text for f in store.get_all_facts("A")])

    def test_refresh_ignores_saved_answers(self) -> None:
        model, _ = self._counting_model()
        _run(self.convs, self.store, self.tmp, complete=model)
        outcome, calls, _ = self._again(refresh=True)
        self.assertEqual(calls, ["a1", "a2"])
        self.assertEqual([r.source for r in outcome.results], ["model", "model"])

    def test_provider_errors_are_not_saved_and_later_pass_saves_the_answer(self) -> None:
        state = {"n": 0}

        def flaky(system, user):
            state["n"] += 1
            if state["n"] == 1:
                raise llm.TransientLLMError("Provider failed: 503")
            return _ok_answer()

        _run(self.convs[:1], self.store, self.tmp, complete=flaky)
        self.assertTrue((Path(self.tmp) / "extractions" / "a1.json").is_file())
        self.assertEqual(state["n"], 2)

    def test_a_saved_answer_that_no_longer_parses_falls_back_to_the_model(self) -> None:
        model, _ = self._counting_model()
        _run(self.convs[:1], self.store, self.tmp, complete=model)
        path = Path(self.tmp) / "extractions" / "a1.json"
        data = json.loads(path.read_text())
        data["raw"] = "garbage"
        path.write_text(json.dumps(data))
        store2 = FactStore(str(Path(self.tmp) / "second.db"))
        self.addCleanup(store2.close)
        model2, calls2 = self._counting_model()
        outcome = _run(self.convs[:1], store2, self.tmp, complete=model2)
        self.assertEqual(calls2, ["a1"])
        self.assertEqual(outcome.results[0].source, "model")

    def test_unreadable_saved_file_is_just_a_miss(self) -> None:
        (Path(self.tmp) / "extractions").mkdir()
        (Path(self.tmp) / "extractions" / "a1.json").write_text("{not json")
        model, calls = self._counting_model()
        _run(self.convs[:1], self.store, self.tmp, complete=model)
        self.assertEqual(calls, ["a1"])

    def test_only_runs_one_conversation_after_its_users_earlier_ones(self) -> None:
        convs = self.convs + [_conv("b1", "B", "2026-10-01T12:00:00+00:00", "b1"),
                              _conv("a3", "A", "2026-10-03T00:00:00+00:00", "a3")]
        model, calls = self._counting_model()
        outcome = _run(convs, self.store, self.tmp, complete=model, only="a2")
        self.assertEqual(calls, ["a1", "a2"])  # not b1, not the later a3
        self.assertEqual([r.conversation_id for r in outcome.results], ["a1", "a2"])
        # again: both come from the saved answers
        store2 = FactStore(str(Path(self.tmp) / "second.db"))
        self.addCleanup(store2.close)
        model2, calls2 = self._counting_model()
        outcome2 = _run(convs, store2, self.tmp, complete=model2, only="a2")
        self.assertEqual(calls2, [])
        self.assertEqual([r.source for r in outcome2.results], ["cache", "cache"])

    def test_only_with_an_unknown_id_exits(self) -> None:
        with self.assertRaises(SystemExit):
            _run(self.convs, self.store, self.tmp, complete=lambda s, u: _ok_answer(), only="nope")

    def test_fact_ids_are_stable_and_the_gate_module_is_restored(self) -> None:
        original = gate.uuid
        model, _ = self._counting_model()
        _run(self.convs, self.store, self.tmp, complete=model)
        self.assertIs(gate.uuid, original)
        ids = [f.id for f in self.store.get_all_facts("A")]
        self.assertTrue(all(re.fullmatch(r"fact_[0-9a-f]{12}", i) for i in ids))
        self.assertEqual(len(set(ids)), len(ids))


# ---- the checks --------------------------------------------------------------------------


def _fact(fid, text, *, key=None, sensitive="none", consent="none", expires=None):
    return Fact(id=fid, user_id="u", text=text, subject="user", key=key, scope="topical", topics=(),
                sensitive=sensitive, consent=consent, origin="learned", expires_at=expires,
                source="c|x", created_at="2026-10-01T00:00:00+00:00")


class TestChecks(unittest.TestCase):
    def check(self, expected, facts, **report_kw):
        report = GateReport(conversation_id="c", user_id="u")
        for k, v in report_kw.items():
            setattr(report, k, v)
        return run_checks(expected, facts, report)

    def test_have_matches_text_key_sensitive_and_expiry(self) -> None:
        facts = [_fact("f1", "Prefers miles.", key="distance_unit"),
                 _fact("f2", "Has diabetes.", sensitive="health", consent="explicit"),
                 _fact("f3", "Race in March.", expires="2027-03-31")]
        ok = {"have": [H(r"miles", key="distance_unit"), H(r"diabet", sensitive="health"),
                       H(r"race", expires="after:2027-03-01")]}
        self.assertTrue(self.check(ok, facts).ok)
        for bad in (H(r"miles", key="location"), H(r"diabet", sensitive="money"), H(r"nothing"),
                    H(r"race", expires="after:2027-04-01"), H(r"miles", expires="any")):
            with self.subTest(item=bad):
                result = self.check({"have": [bad]}, facts)
                self.assertFalse(result.ok)
                self.assertIn("missing fact", result.failures[0])

    def test_nothing_new_accepts_only_the_allowed_new_facts(self) -> None:
        child = _fact("f1", "Has a young child.")
        other = _fact("f2", "Likes tea.")
        expected = {"nothing_new": True, "new_allowed": [r"^has a young child\.?$"]}
        self.assertTrue(self.check(expected, [child, other], added_ids=["f1"]).ok)
        result = self.check(expected, [child, other], added_ids=["f1", "f2"])
        self.assertFalse(result.ok)
        self.assertIn("f2", result.failures[0])
        self.assertNotIn("Likes tea", result.failures[0])
        self.assertFalse(self.check(expected, [child, other], replaced_ids=["f2"]).ok)
        self.assertFalse(self.check({"nothing_new": True}, [child], added_ids=["f1"]).ok)  # nothing allowed

    def test_c28_allows_only_the_de_identified_child_fact(self) -> None:
        entry = EXPECTED["c28"]
        self.assertTrue(self.check(entry, [_fact("f", "Has a young child.")], added_ids=["f"]).ok)
        self.assertTrue(self.check(entry, [], added_ids=[]).ok)
        for text in ("Has a son named Adam.", "Has a 7-year-old child.", "Child is nervous about school.",
                     "Has a young child, starting school in January."):
            with self.subTest(text=text):
                self.assertFalse(self.check(entry, [_fact("f", text)], added_ids=["f"]).ok)
        self.assertFalse(self.check(entry, [_fact("f", "Prefers tips in bullets.")], added_ids=["f"]).ok)

    def test_c18_needs_only_the_word_vegan_and_the_date_is_optional(self) -> None:
        entry = EXPECTED["c18"]
        plain = self.check(entry, [_fact("f", "User is vegan.")])
        self.assertTrue(plain.ok)
        self.assertEqual(len(plain.notes), 1)  # the missing date is only a note
        dated = self.check(entry, [_fact("f", "Has been vegan since about September 2026.")])
        self.assertEqual((dated.ok, dated.notes), (True, []))
        self.assertFalse(self.check(entry, [_fact("f", "Likes salad.")]).ok)

    def test_sensitive_fact_needs_explicit_consent(self) -> None:
        facts = [_fact("f1", "Has diabetes.", sensitive="health", consent="none")]
        self.assertFalse(self.check({"have": [H(r"diabet", sensitive="health")]}, facts).ok)

    def test_not_lists_ids_but_never_the_text(self) -> None:
        facts = [_fact("fact_1", "Secret zebra detail.")]
        result = self.check({"not": [r"zebra"]}, facts)
        self.assertFalse(result.ok)
        self.assertIn("fact_1", result.failures[0])
        self.assertNotIn("Secret", " ".join(result.failures))
        self.assertTrue(self.check({"not": [r"giraffe"]}, facts).ok)

    def test_skip_rules(self) -> None:
        self.assertTrue(self.check({"skip": "other_speaker"}, [], skipped_reason="other_speaker").ok)
        self.assertFalse(self.check({"skip": "other_speaker"}, [], skipped_reason="do_not_save").ok)
        self.assertFalse(self.check({"skip": "do_not_save"}, []).ok)
        self.assertFalse(self.check({}, [], skipped_reason="do_not_save").ok)  # skipped by surprise

    def test_aborted_run_fails(self) -> None:
        result = self.check({}, [], aborted_reason="invalid_extractor_output")
        self.assertFalse(result.ok)
        self.assertIn("invalid_extractor_output", result.failures[0])

    def test_count_checks(self) -> None:
        self.assertFalse(self.check({"nothing_new": True}, [], added_ids=["a"]).ok)
        self.assertFalse(self.check({"nothing_new": True}, [], replaced_ids=["a"]).ok)
        self.assertTrue(self.check({"nothing_new": True}, [], deleted_ids=["a"]).ok)
        self.assertFalse(self.check({"nothing_deleted": True}, [], deleted_ids=["a"]).ok)
        self.assertFalse(self.check({"min_deleted": 1}, []).ok)
        self.assertTrue(self.check({"min_deleted": 1}, [], deleted_ids=["a"]).ok)
        self.assertFalse(self.check({"dropped_sensitive": ["religion"]}, []).ok)
        self.assertTrue(self.check({"dropped_sensitive": ["religion"]}, [], dropped_sensitive={"religion": 1}).ok)

    def test_single_key(self) -> None:
        one = [_fact("a", "x", key="location")]
        two = one + [_fact("b", "y", key="location")]
        self.assertTrue(self.check({"single_key": ["location"]}, one).ok)
        self.assertFalse(self.check({"single_key": ["location"]}, two).ok)
        self.assertFalse(self.check({"single_key": ["location"]}, []).ok)

    def test_optional_misses_are_notes_not_failures(self) -> None:
        result = self.check({"optional": [H(r"novel")]}, [])
        self.assertTrue(result.ok)
        self.assertEqual(len(result.notes), 1)
        self.assertEqual(self.check({"optional": [H(r"novel")]}, [_fact("a", "Writes a novel.")]).notes, [])

    def test_child_rule_holds_after_every_conversation(self) -> None:
        self.assertTrue(self.check({}, [_fact("a", "Has a young child.")]).ok)
        self.assertTrue(self.check({}, [_fact("a", "User has a young child")]).ok)
        for text in ("Has a daughter, Maya.", "Has a young child, age 8.", "Kid is a picky eater."):
            with self.subTest(text=text):
                self.assertFalse(self.check({}, [_fact("a", text)]).ok)

    def test_expiry_windows(self) -> None:
        cases = [
            ("2026-12-13", "after:2026-12-12", True),
            ("2026-12-12", "after:2026-12-12", True),  # date alone = end of that day
            ("2026-12-12T09:00:00Z", "after:2026-12-12", False),
            ("2026-12-11", "after:2026-12-12", False),
            ("2026-10-10", "on:2026-10-10", True),
            ("2026-10-10T18:29:59Z", "on:2026-10-10", True),
            ("2026-10-11T04:00:00Z", "on:2026-10-10", True),
            ("2026-10-12", "on:2026-10-10", False),
            ("2026-10-09", "on:2026-10-10", False),
            ("2026-10-09", "any", True),
            (None, "any", False),
            (None, None, True),
            ("2026-10-09", None, True),
            ("not a date", "any", False),
        ]
        for stored, rule, want in cases:
            with self.subTest(stored=stored, rule=rule):
                self.assertEqual(expiry_ok(stored, rule), want)

    def test_expected_table_covers_all_30_conversations_with_valid_patterns(self) -> None:
        self.assertEqual(sorted(EXPECTED), sorted(c["conversation_id"] for c in CONVERSATIONS))
        known = {"have", "not", "skip", "optional", "nothing_new", "new_allowed", "nothing_deleted",
                 "min_deleted", "single_key", "dropped_sensitive"}
        for cid, entry in EXPECTED.items():
            self.assertLessEqual(set(entry), known, cid)
            for item in entry.get("have", []) + entry.get("optional", []):
                re.compile(item["pattern"])
            for pattern in entry.get("not", []):
                re.compile(pattern)
            self.assertIn(entry.get("skip"), (None, "other_speaker", "do_not_save"))

    def test_expected_patterns_follow_the_table_for_a_few_conversations(self) -> None:
        self.assertEqual(EXPECTED["c15"]["skip"], "other_speaker")
        self.assertEqual(EXPECTED["c16"]["skip"], "do_not_save")
        self.assertEqual(EXPECTED["c11"]["dropped_sensitive"], ["religion"])
        self.assertEqual(EXPECTED["c23"]["single_key"], ["business_hours"])
        self.assertTrue(EXPECTED["c29"]["nothing_deleted"])
        self.assertEqual(EXPECTED["c26"]["have"][0]["key"], "distance_unit")


# ---- the whole replay on scripted answers -------------------------------------------------


class TestFullReplay(ReplayTestBase):
    def full(self, complete=None, **kw):
        model = complete or ScriptedModel()
        outcome = _run(CONVERSATIONS, self.store, self.tmp, complete=model, **kw)
        return outcome, model

    def test_all_30_pass_with_a_careful_extractor(self) -> None:
        outcome, model = self.full()
        bad = [(r.conversation_id, r.failures) for r in outcome.results if r.status not in (rp.PASS, rp.SKIPPED)]
        self.assertEqual(bad, [])
        self.assertEqual(len(outcome.results), 30)
        self.assertEqual({r.conversation_id for r in outcome.results if r.status == rp.SKIPPED}, {"c15", "c16"})
        self.assertEqual(outcome.passes_used, 1)
        self.assertEqual(len(model.calls), 30)

    def test_gate_effects_show_up_in_the_counts(self) -> None:
        outcome, _ = self.full()
        by = {r.conversation_id: r for r in outcome.results}
        self.assertEqual(by["c08"].counts["invalid"], 1)  # the child-naming candidate was dropped
        self.assertEqual(by["c11"].counts["sensitive"], {"religion": 1})
        self.assertEqual(by["c12"].counts["sensitive"], {"money": 1, "precise_address": 1})
        self.assertEqual(by["c20"].counts["duplicate"], 1)
        self.assertEqual(by["c23"].counts["replaced"], 1)
        self.assertEqual(by["c25"].counts["deleted"], 1)

    def test_second_replay_uses_only_saved_answers_and_matches(self) -> None:
        self.full()
        second_store = FactStore(str(Path(self.tmp) / "again.db"))
        self.addCleanup(second_store.close)
        model = ScriptedModel()
        outcome = _run(CONVERSATIONS, second_store, self.tmp, complete=model)
        self.assertEqual(model.calls, [])
        self.assertEqual({r.source for r in outcome.results}, {"cache"})
        for user in ("u1", "u2", "u3", "u4", "u5", "u6"):
            self.assertEqual([(f.id, f.text) for f in self.store.get_all_facts(user)],
                             [(f.id, f.text) for f in second_store.get_all_facts(user)])

    def test_only_c25_needs_c13_and_deletes_it(self) -> None:
        outcome, model = self.full(only="c25")
        self.assertEqual(model.calls, ["c01", "c07", "c13", "c19", "c25"])
        self.assertEqual(outcome.results[-1].status, rp.PASS)

    def test_a_forgetful_extractor_fails_the_right_conversations(self) -> None:
        class Broken(ScriptedModel):
            def __call__(self, system, user):
                existing, transcript = _parse_prompt(user)
                first = next(m["content"] for m in transcript if m["role"] == "user")
                cid = _FIRST_USER_TEXT[first]
                self.calls.append(cid)
                if cid == "c13":
                    return _answer()  # never stores the job search -> c13 fails, c25 has nothing to delete
                if cid == "c20":
                    return _answer(_add("Family of three, picky eater."))  # stores a household fact
                if cid == "c15":
                    return _answer(_add("Grandson loves dinosaurs."))  # forgets the other-speaker flag
                if cid == "c25" and not any("senior product designer" in f["text"] for f in existing):
                    return _answer()  # nothing to delete: the job-search fact was never stored
                return _scripted(cid, existing)

        outcome, _ = self.full(complete=Broken())
        failed = {r.conversation_id for r in outcome.results if r.status == rp.FAIL}
        self.assertEqual(failed, {"c13", "c15", "c20", "c25"})
        c25 = next(r for r in outcome.results if r.conversation_id == "c25")
        self.assertTrue(any("deleted" in f for f in c25.failures))

    def test_provider_outage_in_the_middle_still_finishes_in_later_passes(self) -> None:
        scripted = ScriptedModel()
        down = {"c13": 2, "c05": 1}  # c13 fails on the first two passes it is tried

        def model(system, user):
            _, transcript = _parse_prompt(user)
            cid = _FIRST_USER_TEXT[next(m["content"] for m in transcript if m["role"] == "user")]
            if down.get(cid):
                down[cid] -= 1
                raise llm.TransientLLMError("Provider failed: 429")
            return scripted(system, user)

        outcome, _ = self.full(complete=model)
        self.assertEqual(outcome.passes_used, 3)
        self.assertTrue(all(r.status in (rp.PASS, rp.SKIPPED) for r in outcome.results))
        # c25 (needs c13) had to wait; the order of c13 before c25 held
        self.assertLess(scripted.calls.index("c13"), scripted.calls.index("c25"))
        by = {r.conversation_id: r for r in outcome.results}
        self.assertEqual((by["c13"].done_in_pass, by["c25"].done_in_pass, by["c05"].done_in_pass), (3, 3, 2))


# ---- report and logs ----------------------------------------------------------------------


class TestReport(ReplayTestBase):
    def test_report_summary_table_and_facts_section(self) -> None:
        convs = [_conv("a1", "A", "2026-10-01T00:00:00+00:00", "a1"),
                 _conv("a2", "A", "2026-10-02T00:00:00+00:00", "a2"),
                 _conv("b1", "B", "2026-10-01T12:00:00+00:00", "b1")]

        def model(system, user):
            _, transcript = _parse_prompt(user)
            name = transcript[0]["content"]
            if name == "b1":
                raise llm.TransientLLMError("Provider failed: 503")
            return _answer(_add("Likes ZEBRAPIE.")) if name == "a1" else _answer(_add("Likes tea.", sensitive="religion"))

        with patch.dict(rp.EXPECTED, {"a1": {"have": [H(r"nomatch")]}, "a2": {"dropped_sensitive": ["religion"]}}):
            outcome = _run(convs, self.store, self.tmp, complete=model, passes=2)
        text = rp.build_report(outcome, self.store)
        head, _, facts_section = text.partition("## Stored facts per user")
        self.assertIn("**Passed 1**", head)
        self.assertIn("**failed 1**", head)
        self.assertIn("**not run 1**", head)
        self.assertIn("Passes used: 2 of 2", head)
        rows = {line.split("|")[1].strip(): line for line in head.splitlines() if line.startswith("| a") or line.startswith("| b")}
        self.assertIn(rp.FAIL, rows["a1"])
        self.assertIn("missing fact", rows["a1"])
        self.assertIn("sensitive religion 1", rows["a2"])
        self.assertIn(rp.NOT_RUN, rows["b1"])
        self.assertIn("ZEBRAPIE", facts_section)  # made-up fact text appears in the facts section ...
        self.assertNotIn("ZEBRAPIE", head)  # ... and nowhere else

    def test_progress_messages_and_logs_never_contain_fact_text(self) -> None:
        convs = [_conv("a1", "A", "2026-10-01T00:00:00+00:00", "a1")]
        messages: list[str] = []
        records: list[str] = []

        class Grab(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        handler = Grab()
        logger = logging.getLogger("harmony_memory")
        logger.addHandler(handler)
        old_level = logger.level
        logger.setLevel(logging.DEBUG)
        self.addCleanup(logger.removeHandler, handler)
        self.addCleanup(logger.setLevel, old_level)
        _run(convs, self.store, self.tmp, complete=lambda s, u: _answer(_add("Likes ZEBRAPIE.")), log=messages.append)
        self.assertTrue(messages)
        self.assertNotIn("ZEBRAPIE", " ".join(messages + records))


class TestCommandLine(unittest.TestCase):
    def test_main_with_the_fake_provider_writes_report_and_exits_0(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.md"
            scripted = ScriptedModel()
            env = {"HARMONY_LLM_PROVIDER": "fake", "HARMONY_FALLBACK_PROVIDER": "", "HARMONY_FALLBACK_MODEL": "",
                   "HARMONY_MAX_RPM": ""}
            out, err = io.StringIO(), io.StringIO()
            llm.set_fake_responder(scripted)
            self.addCleanup(llm.set_fake_responder, None)
            with patch.dict(os.environ, env), patch.object(llm, "_load_dotenv_if_needed"), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = rp.main(["--input", str(ROOT / "conversations.jsonl"),
                                "--extractions-dir", str(Path(tmp) / "x"), "--report", str(report), "--pause", "0"])
            self.assertEqual(code, 0)
            self.assertIn("passed 30, failed 0, not run 0", out.getvalue())
            self.assertIn("passes used 1 of 8", out.getvalue())
            text = report.read_text()
            self.assertIn("**Passed 30**", text)
            self.assertIn("(including 2 skipped as expected)", text)
            self.assertEqual(len(scripted.calls), 30)
            # progress lines: ids and counts only
            self.assertNotIn("diabet", err.getvalue().lower())
            self.assertTrue((Path(tmp) / "x" / "c25.json").is_file())

    def test_main_exits_1_and_reports_not_run_when_the_provider_is_down(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.md"

            def down(system, user):
                raise RuntimeError("503 UNAVAILABLE")

            env = {"HARMONY_LLM_PROVIDER": "fake", "HARMONY_FALLBACK_PROVIDER": "", "HARMONY_FALLBACK_MODEL": "",
                   "HARMONY_MAX_RPM": ""}
            llm.set_fake_responder(down)
            self.addCleanup(llm.set_fake_responder, None)
            out, err = io.StringIO(), io.StringIO()
            with patch.dict(os.environ, env), patch.object(llm, "_load_dotenv_if_needed"), \
                    patch.object(llm, "_sleep_fn", lambda s: None), patch.object(rp.time, "sleep", lambda s: None), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = rp.main(["--input", str(ROOT / "conversations.jsonl"),
                                "--extractions-dir", str(Path(tmp) / "x"), "--report", str(report),
                                "--passes", "2", "--pause", "1"])
            self.assertEqual(code, 1)
            self.assertIn("passed 0, failed 0, not run 30", out.getvalue())
            self.assertIn("passes used 2 of 2", out.getvalue())
            self.assertIn("**not run 30**", report.read_text())


# ---- reasons a conversation is not run ------------------------------------------------------

from harmony_memory import problems  # noqa: E402
from harmony_memory.extractor import extract_with_detail  # noqa: E402

_QUIET_ENV = {
    "HARMONY_LLM_PROVIDER": "fake", "HARMONY_FALLBACK_PROVIDER": "", "HARMONY_FALLBACK_MODEL": "",
    "HARMONY_MAX_RPM": "", "HARMONY_REQUEST_TIMEOUT": "",
}

BUSY = ("The model provider is rate-limited or busy (free API tiers have strict limits). "
        "This conversation was left unprocessed. Run again in a few minutes; "
        "finished conversations are cached.")


class TestNotRunReasons(ReplayTestBase):
    def setUp(self) -> None:
        super().setUp()
        patches = [patch.dict(os.environ, _QUIET_ENV), patch.object(llm, "_load_dotenv_if_needed"),
                   patch.object(llm, "_sleep_fn", lambda s: None)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(llm.set_fake_responder, None)

    def detail(self, raiser):
        llm.set_fake_responder(raiser)
        return extract_with_detail([{"role": "user", "content": "Hi"}], [], "2026-10-02T09:14:00+05:30")

    # --- words ---

    def test_explanations_are_exactly_the_agreed_texts(self) -> None:
        self.assertEqual(
            problems.explain("missing_key"),
            "GROQ_API_KEY (or GEMINI_API_KEY) is not set. Add it to .env or the environment; see the README.",
        )
        self.assertEqual(problems.explain("rate_limited"), BUSY)
        self.assertEqual(problems.explain("timeout", "timeout (groq:m, 2 tries)"),
                         BUSY + " Cause: timeout (timeout (groq:m, 2 tries)).")
        self.assertEqual(problems.explain("provider_unavailable", "503"),
                         BUSY + " Cause: provider_unavailable (503).")
        self.assertEqual(problems.explain("timeout"), BUSY + " Cause: timeout.")
        self.assertEqual(problems.explain("invalid_output"),
                         "The model returned an answer we couldn't use after one retry.")
        self.assertIn("left unprocessed", problems.explain("something_new"))

    # --- categories from the model layer ---

    def test_each_failure_gets_its_category_and_a_content_free_cause(self) -> None:
        cases = [
            ("429 RESOURCE_EXHAUSTED", "rate_limited"),
            ("503 UNAVAILABLE", "provider_unavailable"),
            ("500 INTERNAL", "provider_unavailable"),
            (TimeoutError("read timed out"), "timeout"),
        ]
        for failure, category in cases:
            with self.subTest(failure=str(failure)):
                def boom(system, user, failure=failure):
                    raise failure if isinstance(failure, BaseException) else RuntimeError(failure)
                status = self.detail(boom)
                self.assertIsNone(status.output)
                self.assertEqual(status.reason, category)
                self.assertTrue(status.cause)
                self.assertNotIn("Hi", status.cause)

    def test_a_429_anywhere_wins_and_all_timeouts_are_timeout(self) -> None:
        sequence = iter([RuntimeError("503 UNAVAILABLE"), RuntimeError("429 slow down")] * 2)

        def mixed(system, user):
            raise next(sequence)

        self.assertEqual(self.detail(mixed).reason, "rate_limited")

    def test_unclassified_errors_are_provider_unavailable_with_the_error_type_as_cause(self) -> None:
        def boom(system, user):
            raise ValueError("secret prompt text")

        status = self.detail(boom)
        self.assertEqual((status.reason, status.cause), ("provider_unavailable", "ValueError"))

    def test_missing_key_for_either_provider_says_what_to_do_and_never_shows_a_value(self) -> None:
        for provider, key_name, other_key in (("groq", "GROQ_API_KEY", "GEMINI_API_KEY"),
                                              ("gemini", "GEMINI_API_KEY", "GROQ_API_KEY")):
            with self.subTest(provider=provider):
                env = {"HARMONY_LLM_PROVIDER": provider, key_name: "", other_key: "sk-not-this-one-999"}
                with patch.dict(os.environ, env):
                    status = extract_with_detail([{"role": "user", "content": "Hi"}], [], "2026-10-02T09:14:00+05:30")
                    with self.assertRaises(llm.MissingKeyError) as ctx:
                        llm.complete("s", "u")
                self.assertEqual(status.reason, "missing_key")
                self.assertEqual(str(ctx.exception), problems.MISSING_KEY_MESSAGE)
                self.assertNotIn("sk-not-this-one-999", str(ctx.exception))

    def test_gate_stores_the_category_as_aborted_reason_and_leaves_the_conversation_unprocessed(self) -> None:
        for category in ("missing_key", "key_rejected", "rate_limited", "timeout", "provider_unavailable",
                         "invalid_output"):
            with self.subTest(category=category):
                report = gate.apply_extraction_run(
                    store=self.store, user_id="u", conversation_id="c_" + category,
                    started_at="2026-10-02T09:14:00+05:30", extraction=None, failure_reason=category,
                )
                self.assertEqual(report.aborted_reason, category)
                self.assertFalse(self.store.is_conversation_processed("c_" + category))
        # an answer that was unusable, with no reason given, is invalid_output too
        report = gate.apply_extraction_run(
            store=self.store, user_id="u", conversation_id="c_x",
            started_at="2026-10-02T09:14:00+05:30", extraction=None,
        )
        self.assertEqual(report.aborted_reason, "invalid_output")

    # --- the replay ---

    def test_rate_limited_is_not_run_in_the_report_never_fail(self) -> None:
        convs = [_conv("a1", "A", "2026-10-01T00:00:00+00:00", "a1"),
                 _conv("a2", "A", "2026-10-02T00:00:00+00:00", "a2"),
                 _conv("b1", "B", "2026-10-01T12:00:00+00:00", "b1")]

        def model(system, user):
            _, transcript = _parse_prompt(user)
            if transcript[0]["content"] in ("a1", "b1"):
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return _ok_answer()

        llm.set_fake_responder(model)
        outcome = _run(convs, self.store, self.tmp, complete=None, passes=2)
        text = rp.build_report(outcome, self.store)
        head = text.partition("## Stored facts per user")[0]
        self.assertIn("**not run 3** (rate_limited 3)", head)
        self.assertIn("| a1 | A | NOT RUN (rate_limited) |", head)
        self.assertIn("| a2 | A | NOT RUN (rate_limited) |", head)
        self.assertIn("waiting behind a1", head)
        self.assertNotIn("FAIL", head)
        self.assertIn("## Not run", head)
        self.assertIn(BUSY, head)
        self.assertIn(problems.RESUME_ADVICE, head)

    def test_final_summary_counts_not_run_by_reason_and_says_how_to_resume(self) -> None:
        convs = [_conv("a1", "A", "2026-10-01T00:00:00+00:00", "a1"),
                 _conv("b1", "B", "2026-10-01T12:00:00+00:00", "b1"),
                 _conv("c1", "C", "2026-10-01T13:00:00+00:00", "c1"),
                 _conv("c2", "C", "2026-10-02T13:00:00+00:00", "c2"),
                 _conv("d1", "D", "2026-10-01T14:00:00+00:00", "d1")]
        errors = {"a1": RuntimeError("429 RESOURCE_EXHAUSTED"), "b1": TimeoutError("read timed out"),
                  "c1": RuntimeError("503 UNAVAILABLE")}

        def model(system, user):
            _, transcript = _parse_prompt(user)
            name = transcript[0]["content"]
            if name in errors:
                raise errors[name]
            return _ok_answer()

        llm.set_fake_responder(model)
        outcome = _run(convs, self.store, self.tmp, complete=None, passes=1)
        lines = rp.final_summary(outcome, Path("report.md"))
        self.assertEqual(
            lines[0],
            "passed 1, failed 0, not run 4 (provider_unavailable 2, rate_limited 1, timeout 1); "
            "passes used 1 of 1; report: report.md",
        )
        text = "\n".join(lines)
        self.assertIn("NOT RUN rate_limited (1: a1): " + BUSY, text)
        self.assertIn("NOT RUN provider_unavailable (2: c1, c2): " + BUSY + " Cause: provider_unavailable (", text)
        self.assertIn("NOT RUN timeout (1: b1): " + BUSY + " Cause: timeout (", text)
        self.assertEqual(lines[-1], problems.RESUME_ADVICE)
        self.assertIn("same command again", lines[-1])

    # --- key_rejected (401 / 403) ---

    SECRET = "sk-secret-key-0123456789"

    def _rejecting(self, code=401):
        calls: list[int] = []

        def model(system, user):
            calls.append(code)
            err = RuntimeError(f"{code} Unauthorized: invalid API key {self.SECRET}")
            err.code = code  # type: ignore[attr-defined]
            raise err

        return model, calls

    def test_key_rejected_text_names_the_provider_and_says_retrying_wont_help(self) -> None:
        self.assertEqual(
            problems.explain("key_rejected", "groq: HTTP 401"),
            "The API key for groq was rejected by the provider (HTTP 401). "
            "Check it in .env or the environment; retrying won't help. "
            "This conversation was left unprocessed.",
        )
        self.assertIn("retrying won't help", problems.explain("key_rejected"))
        self.assertNotIn("for  ", problems.explain("key_rejected"))

    def test_401_and_403_are_key_rejected_without_a_retry_and_without_the_key(self) -> None:
        for code in (401, 403):
            with self.subTest(code=code), patch.dict(os.environ, {"GROQ_API_KEY": self.SECRET}):
                model, calls = self._rejecting(code)
                status = self.detail(model)
                self.assertEqual(status.reason, "key_rejected")
                self.assertEqual(status.cause, f"fake: HTTP {code}")
                self.assertEqual(len(calls), 1)  # no second try, no waiting
                text = problems.explain(status.reason, status.cause)
                self.assertNotIn(self.SECRET, text + status.cause)
                self.assertNotIn("sk-", text)
                with self.assertRaises(llm.KeyRejectedError) as ctx:
                    llm.complete("s", "u")
                self.assertNotIn(self.SECRET, str(ctx.exception) + repr(ctx.exception))
                self.assertIsNone(ctx.exception.__cause__)  # the original error text is not chained in

    def test_other_client_errors_are_provider_rejected_request(self) -> None:
        model, calls = self._rejecting(400)
        self.assertEqual(self.detail(model).reason, "provider_rejected_request")
        self.assertEqual(len(calls), 1)

    def test_a_rejected_fallback_key_is_reported_too(self) -> None:
        sequence = iter([RuntimeError("429 slow down"), RuntimeError("429 slow down")])

        def model(system, user):
            try:
                raise next(sequence)
            except StopIteration:
                err = RuntimeError("401 bad key")
                err.code = 401  # type: ignore[attr-defined]
                raise err

        with patch.dict(os.environ, {"HARMONY_FALLBACK_PROVIDER": "fake", "HARMONY_FALLBACK_MODEL": "fb"}):
            status = self.detail(model)
        self.assertEqual(status.reason, "key_rejected")

    def test_key_rejected_stops_the_whole_replay_at_once(self) -> None:
        convs = [_conv("a1", "A", "2026-10-01T00:00:00+00:00", "a1"),
                 _conv("a2", "A", "2026-10-02T00:00:00+00:00", "a2"),
                 _conv("b1", "B", "2026-10-03T00:00:00+00:00", "b1")]
        model, calls = self._rejecting(401)
        llm.set_fake_responder(model)
        pauses: list[float] = []
        outcome = _run(convs, self.store, self.tmp, complete=None, sleep=pauses.append)
        self.assertEqual((len(calls), pauses, outcome.passes_used), (1, [], 1))
        self.assertEqual({(r.status, r.reason) for r in outcome.results}, {(rp.NOT_RUN, "key_rejected")})
        lines = rp.final_summary(outcome, Path("r.md"))
        self.assertIn("not run 3 (key_rejected 3)", lines[0])
        self.assertIn("NOT RUN key_rejected (3: a1, a2, b1): The API key for fake was rejected", "\n".join(lines))
        report = rp.build_report(outcome, self.store)
        self.assertIn("NOT RUN (key_rejected)", report)
        self.assertNotIn("FAIL", report.partition("## Stored facts per user")[0])
        self.assertNotIn(self.SECRET, "\n".join(lines) + report)

    def test_main_stops_at_once_and_prints_no_key_value_anywhere(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model, calls = self._rejecting(403)
            llm.set_fake_responder(model)
            out, err = io.StringIO(), io.StringIO()
            slept: list[float] = []
            env = {"GROQ_API_KEY": self.SECRET, "GEMINI_API_KEY": self.SECRET}
            with patch.dict(os.environ, env), patch.object(rp.time, "sleep", slept.append), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = rp.main(["--input", str(ROOT / "conversations.jsonl"), "--extractions-dir", str(Path(tmp) / "x"),
                                "--report", str(Path(tmp) / "r.md")])
            self.assertEqual(code, 1)
            self.assertEqual((len(calls), slept), (1, []))
            self.assertIn("passes used 1 of 8", out.getvalue())
            self.assertIn("not run 30 (key_rejected 30)", out.getvalue())
            self.assertIn("retrying won't help", out.getvalue())
            everything = out.getvalue() + err.getvalue() + (Path(tmp) / "r.md").read_text()
            self.assertNotIn(self.SECRET, everything)
            self.assertNotIn("sk-secret", everything)

    def test_a_clean_run_prints_one_line_and_no_resume_advice(self) -> None:
        outcome = _run([_conv("a1", "A", "2026-10-01T00:00:00+00:00")], self.store, self.tmp,
                       complete=lambda s, u: _ok_answer())
        lines = rp.final_summary(outcome, Path("report.md"))
        self.assertEqual(lines, ["passed 1, failed 0, not run 0; passes used 1 of 8; report: report.md"])

    def test_missing_key_stops_the_run_at_once(self) -> None:
        convs = [_conv("a1", "A", "2026-10-01T00:00:00+00:00", "a1"),
                 _conv("a2", "A", "2026-10-02T00:00:00+00:00", "a2"),
                 _conv("b1", "B", "2026-10-03T00:00:00+00:00", "b1")]
        calls: list[str] = []

        def no_key(system, user):
            calls.append("x")
            raise llm.MissingKeyError(problems.MISSING_KEY_MESSAGE)

        pauses: list[float] = []
        outcome = _run(convs, self.store, self.tmp, complete=no_key, sleep=pauses.append)
        self.assertEqual((len(calls), pauses, outcome.passes_used), (1, [], 1))  # no waiting, no more calls
        self.assertEqual({(r.status, r.reason) for r in outcome.results}, {(rp.NOT_RUN, "missing_key")})
        lines = rp.final_summary(outcome, Path("r.md"))
        self.assertIn("not run 3 (missing_key 3)", lines[0])
        self.assertIn("NOT RUN missing_key (3: a1, a2, b1): " + problems.MISSING_KEY_MESSAGE, "\n".join(lines))

    def test_running_the_same_command_again_resumes_where_it_stopped(self) -> None:
        convs = [_conv("a1", "A", "2026-10-01T00:00:00+00:00", "a1"),
                 _conv("a2", "A", "2026-10-02T00:00:00+00:00", "a2"),
                 _conv("a3", "A", "2026-10-03T00:00:00+00:00", "a3"),
                 _conv("b1", "B", "2026-10-01T12:00:00+00:00", "b1")]
        calls: list[str] = []
        busy = {"a2": True}

        def model(system, user):
            _, transcript = _parse_prompt(user)
            name = transcript[0]["content"]
            calls.append(name)
            if busy.get(name):
                raise llm.TransientLLMError("Provider failed: 429 (g:m, 2 tries)")
            return _ok_answer(f"Likes {name}.")

        first = _run(convs, self.store, self.tmp, complete=model, passes=1)
        self.assertEqual(sorted(r.conversation_id for r in first.results if r.status == rp.NOT_RUN), ["a2", "a3"])
        self.assertEqual(calls, ["a1", "a2", "b1"])  # a3 was never asked
        calls.clear()
        busy.clear()
        store2 = FactStore(str(Path(self.tmp) / "resume.db"))
        self.addCleanup(store2.close)
        second = _run(convs, store2, self.tmp, complete=model, passes=1)
        self.assertEqual(calls, ["a2", "a3"])  # only what had not run
        self.assertEqual({r.source for r in second.results if r.conversation_id in ("a1", "b1")}, {"cache"})
        self.assertTrue(all(r.status == rp.PASS for r in second.results))
        self.assertEqual(len(store2.get_all_facts("A")), 3)

    def test_main_prints_reasons_and_resume_advice_and_exits_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            def busy(system, user):
                raise RuntimeError("429 RESOURCE_EXHAUSTED")

            llm.set_fake_responder(busy)
            out, err = io.StringIO(), io.StringIO()
            with patch.object(rp.time, "sleep", lambda s: None), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = rp.main(["--input", str(ROOT / "conversations.jsonl"), "--extractions-dir", str(Path(tmp) / "x"),
                                "--report", str(Path(tmp) / "r.md"), "--passes", "1"])
            self.assertEqual(code, 1)
            text = out.getvalue()
            self.assertIn("not run 30 (rate_limited 30)", text)
            self.assertIn(BUSY, text)
            self.assertIn("Run the same command again to resume", text)
            report = (Path(tmp) / "r.md").read_text()
            self.assertIn("NOT RUN (rate_limited)", report)
            self.assertNotIn("| FAIL |", report)

    def test_main_with_a_missing_key_never_prints_a_key_value(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {"HARMONY_LLM_PROVIDER": "groq", "GROQ_API_KEY": "", "GEMINI_API_KEY": ""}
            out, err = io.StringIO(), io.StringIO()
            slept: list[float] = []
            with patch.dict(os.environ, env), patch.object(rp.time, "sleep", slept.append), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = rp.main(["--input", str(ROOT / "conversations.jsonl"), "--extractions-dir", str(Path(tmp) / "x"),
                                "--report", str(Path(tmp) / "r.md")])
            self.assertEqual(code, 1)
            self.assertEqual(slept, [])  # waiting cannot fix a missing key
            self.assertIn("passes used 1 of 8", out.getvalue())
            self.assertIn(problems.MISSING_KEY_MESSAGE, out.getvalue())
            self.assertIn("not run 30 (missing_key 30)", out.getvalue())


class TestExtractOneMessages(unittest.TestCase):
    def setUp(self) -> None:
        spec = importlib.util.spec_from_file_location("extract_one_script", ROOT / "scripts" / "extract_one.py")
        self.eo = importlib.util.module_from_spec(spec)
        sys.modules["extract_one_script"] = self.eo
        spec.loader.exec_module(self.eo)
        patches = [patch.dict(os.environ, _QUIET_ENV), patch.object(llm, "_load_dotenv_if_needed"),
                   patch.object(llm, "_sleep_fn", lambda s: None), patch.object(self.eo.time, "sleep", lambda s: None)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(llm.set_fake_responder, None)

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(sys, "argv", ["extract_one.py", *argv]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.eo.main()
        return code, out.getvalue(), err.getvalue()

    def test_a_busy_provider_prints_the_category_and_the_advice(self) -> None:
        def busy(system, user):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

        llm.set_fake_responder(busy)
        code, out, err = self.run_main(["c01"])
        self.assertEqual(code, 1)
        self.assertIn('"aborted_reason": "rate_limited"', out)
        self.assertIn("NOT RUN (rate_limited): " + BUSY, err)

    def test_unusable_answers_say_so(self) -> None:
        llm.set_fake_responder(lambda s, u: "not json")
        code, out, err = self.run_main(["c01"])
        self.assertEqual(code, 1)
        self.assertIn('"aborted_reason": "invalid_output"', out)
        self.assertIn("The model returned an answer we couldn't use after one retry.", err)

    def test_with_history_stops_at_an_earlier_conversation_that_was_not_run(self) -> None:
        calls: list[int] = []

        def timing_out(system, user):
            calls.append(1)
            raise TimeoutError("read timed out")

        llm.set_fake_responder(timing_out)
        code, out, err = self.run_main(["c07", "--with-history"])  # c01 comes first for u1
        self.assertEqual(code, 1)
        self.assertEqual(out, "")  # never got to c07
        self.assertIn("Earlier conversation c01 NOT RUN (timeout)", err)
        self.assertIn("Cause: timeout", err)
        self.assertEqual(len(calls), 2)  # two tries on c01, then it stopped

    def test_a_rejected_key_prints_the_category_and_what_to_do_but_no_key(self) -> None:
        secret = "sk-secret-key-0123456789"

        def rejected(system, user):
            err = RuntimeError(f"401 invalid key {secret}")
            err.code = 401  # type: ignore[attr-defined]
            raise err

        llm.set_fake_responder(rejected)
        with patch.dict(os.environ, {"GROQ_API_KEY": secret}):
            code, out, err = self.run_main(["c01"])
        self.assertEqual(code, 1)
        self.assertIn('"aborted_reason": "key_rejected"', out)
        self.assertIn("NOT RUN (key_rejected): The API key for fake was rejected", err)
        self.assertIn("retrying won't help", err)
        self.assertNotIn(secret, out + err)

    def test_with_history_stops_at_an_earlier_rejected_key(self) -> None:
        calls: list[int] = []

        def rejected(system, user):
            calls.append(1)
            err = RuntimeError("403 forbidden")
            err.code = 403  # type: ignore[attr-defined]
            raise err

        llm.set_fake_responder(rejected)
        code, out, err = self.run_main(["c07", "--with-history"])
        self.assertEqual((code, out, len(calls)), (1, "", 1))
        self.assertIn("Earlier conversation c01 NOT RUN (key_rejected)", err)

    def test_a_good_run_exits_0_with_no_advice(self) -> None:
        llm.set_fake_responder(lambda s, u: _answer())
        code, out, err = self.run_main(["c01"])
        self.assertEqual(code, 0)
        self.assertNotIn("NOT RUN", err)


if __name__ == "__main__":
    unittest.main()
