"""Milestone 4: the live chat core. Fake provider only, no network, no real .env."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import threading
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from harmony_memory import chat, lifecycle, llm, sweep as sweep_mod  # noqa: E402
from harmony_memory.chat import ChatError, ToolContext, chat_turn, read_path, run_tool  # noqa: E402
from harmony_memory.lifecycle import ConversationClosed  # noqa: E402
from harmony_memory.schema import init_db  # noqa: E402
from harmony_memory.store import FactStore, parse_iso  # noqa: E402

T0 = "2026-12-08T10:00:00+00:00"
EMPTY_EXTRACTION = json.dumps({"speaker_is_other": False, "do_not_save": False, "candidates": []})


class Clock:
    """A clock the test moves by hand. Returns ISO text like lifecycle.utc_now_iso."""

    def __init__(self, start: str = T0) -> None:
        self.t = parse_iso(start)

    def __call__(self) -> str:
        return self.t.isoformat(timespec="seconds")

    def advance(self, *, minutes: float = 0, days: float = 0) -> None:
        self.t += timedelta(minutes=minutes, days=days)


def reply(text: str) -> str:
    return json.dumps({"reply": text, "tool_calls": []})


def tools(*calls: dict) -> str:
    return json.dumps({"reply": "", "tool_calls": list(calls)})


def candidate(text: str, topics=("misc",), **kw) -> dict:
    base = {
        "action": "add", "target_id": None, "text": text, "subject": "user", "key": None,
        "scope": "topical", "topics": list(topics), "sensitive": "none", "consent": "none",
        "origin": "learned", "expires_at": None, "correction": False,
    }
    base.update(kw)
    return base


def extraction(*candidates: dict, **flags) -> str:
    return json.dumps({"speaker_is_other": False, "do_not_save": False, "candidates": list(candidates), **flags})


class Model:
    """Stands in for llm.complete: tells the chat assistant from the extractor by its system prompt."""

    def __init__(self, chat_replies=(), extract=EMPTY_EXTRACTION) -> None:
        self.chat_replies = list(chat_replies)
        self.extract = extract
        self.calls: list[tuple[str, str, str]] = []  # (kind, system, user)

    def __call__(self, system: str, user: str) -> str:
        kind = "extract" if "memory extraction component" in system else "chat"
        self.calls.append((kind, system, user))
        item = self.extract if kind == "extract" else self.chat_replies.pop(0)
        if callable(item):
            item = item(system, user)
        if isinstance(item, Exception):
            raise item
        return item

    def kinds(self) -> list[str]:
        return [k for k, _, _ in self.calls]


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = str(Path(self._tmp.name) / "h.db")
        self.clock = Clock()
        llm.set_fake_responder(None)
        self.addCleanup(llm.set_fake_responder, None)
        dotenv = patch.object(llm, "_load_dotenv_if_needed", return_value=None)
        dotenv.start()
        self.addCleanup(dotenv.stop)
        pause = patch.object(chat, "_sleep", lambda seconds: None)  # the retry after a refused request
        pause.start()
        self.addCleanup(pause.stop)
        for var in ("HARMONY_IDLE_MINUTES", "HARMONY_MAX_EXTRACT_ATTEMPTS"):
            patcher = patch.dict("os.environ", {var: ""})
            patcher.start()
            self.addCleanup(patcher.stop)

    # --- helpers ---

    def add_fact(self, fid, user, text, *, topics=("misc",), scope="topical", expires_at=None,
                 sensitive="none", consent="none", key=None) -> str:
        with FactStore(self.db) as store, store.conn:
            store.conn.execute(
                "INSERT INTO facts (id, user_id, text, subject, key, scope, topics, sensitive, consent, origin, "
                "expires_at, source, created_at) VALUES (?, ?, ?, 'user', ?, ?, ?, ?, ?, 'learned', ?, 'seed', ?)",
                (fid, user, text, key, scope, json.dumps(list(topics)), sensitive, consent, expires_at, T0),
            )
        return fid

    def texts(self, user="u1") -> list[str]:
        with FactStore(self.db) as store:
            return sorted(f.text for f in store.get_all_facts(user))

    def fact_ids(self, user="u1") -> list[str]:
        with FactStore(self.db) as store:
            return sorted(f.id for f in store.get_all_facts(user))

    def conv(self, cid):
        with FactStore(self.db) as store:
            return store.get_conversation(cid)

    def count_messages(self, cid) -> int:
        with FactStore(self.db) as store:
            return store.count_messages(cid)

    def start(self, user="u1", cid=None) -> str:
        return lifecycle.start_conversation(self.db, user, conversation_id=cid, now_fn=self.clock)

    def turn(self, cid, text, model, user="u1"):
        return chat_turn(self.db, user, cid, text, complete=model, now_fn=self.clock)

    def end(self, cid, model, **kw):
        return lifecycle.end_conversation(self.db, cid, complete=model, now_fn=self.clock, **kw)


# ===========================================================================================
# 1. read path
# ===========================================================================================


class TestReadPath(Base):
    def test_prompt_has_active_facts_with_id_and_label_and_no_expired_one(self) -> None:
        self.add_fact("fact_g", "u1", "Prefers short answers.", scope="global", key="response_length")
        self.add_fact("fact_t", "u1", "Likes jazz.", topics=("music",))
        self.add_fact("fact_s", "u1", "Has asthma.", sensitive="health", consent="explicit")
        self.add_fact("fact_x", "u1", "Exam on 1 December.", expires_at="2026-12-01")
        result = read_path(self.db, "u1", T0)
        prompt = result.system_prompt
        self.assertIn("id=fact_g [global] Prefers short answers.", prompt)
        self.assertIn("id=fact_t [topical] Likes jazz.", prompt)
        self.assertIn("id=fact_s [topical, sensitive: health] Has asthma.", prompt)
        self.assertNotIn("Exam on 1 December.", prompt)
        self.assertEqual(sorted(f.id for f in result.facts), ["fact_g", "fact_s", "fact_t"])
        self.assertNotIn("{{", prompt)  # every placeholder was filled
        self.assertIn("Use only if relevant, never volunteer", prompt)
        self.assertIn("2026-12-08", prompt)

    def test_a_date_only_expiry_means_the_end_of_that_day(self) -> None:
        self.add_fact("fact_e", "u1", "Deadline today.", expires_at="2026-12-08")
        during = read_path(self.db, "u1", "2026-12-08T23:30:00+00:00")
        after = read_path(self.db, "u1", "2026-12-09T00:00:00+00:00")
        self.assertEqual([f.id for f in during.facts], ["fact_e"])
        self.assertEqual(after.facts, ())
        self.assertNotIn("Deadline today.", after.system_prompt)

    def test_only_this_users_facts_are_loaded(self) -> None:
        self.add_fact("fact_1", "u1", "Mine.")
        self.add_fact("fact_2", "u2", "Not mine.")
        prompt = read_path(self.db, "u1", T0).system_prompt
        self.assertIn("Mine.", prompt)
        self.assertNotIn("Not mine.", prompt)
        self.assertIn("nothing is saved", read_path(self.db, "u3", T0).system_prompt)

    def test_no_model_call_happens_in_the_read_path(self) -> None:
        self.add_fact("fact_1", "u1", "Mine.")

        def boom(system, user):
            raise AssertionError("the read path must not call the model")

        llm.set_fake_responder(boom)
        with patch.object(llm, "complete", side_effect=boom):
            read_path(self.db, "u1", T0)

    def test_read_path_is_well_under_100_ms_with_50_facts_and_logs_the_time(self) -> None:
        for i in range(50):
            self.add_fact(f"fact_{i:02d}", "u1", f"SENTINEL-FACT-{i} is something the user likes a lot.",
                          topics=("t", str(i)))
        with self.assertLogs("harmony_memory.chat", level="INFO") as logs:
            timings = [read_path(self.db, "u1", T0, conversation_id="c1").ms for _ in range(20)]
        self.assertLess(max(timings), 100.0)
        self.assertLess(sorted(timings)[len(timings) // 2], 50.0)  # the typical call is far lower
        text = "\n".join(logs.output)
        self.assertIn("read_path conv=c1 user=u1 facts=50 ms=", text)
        self.assertNotIn("SENTINEL", text)

    def test_a_conversation_flagged_as_another_speaker_loads_no_facts(self) -> None:
        self.add_fact("fact_1", "u1", "Mine.")
        cid = self.start()
        with FactStore(self.db) as store:
            store.mark_other_speaker(cid, "u1")
        result = read_path(self.db, "u1", T0, conversation_id=cid)
        self.assertEqual(result.facts, ())
        self.assertNotIn("Mine.", result.system_prompt)


class TestAssistantPrompt(unittest.TestCase):
    def test_it_says_what_the_brief_asks(self) -> None:
        text = (ROOT / "prompts" / "assistant.md").read_text(encoding="utf-8")
        for phrase in (
            "{{MEMORY}}", "{{TODAY}}", "Use only if relevant, never volunteer", "I remember",
            "Never bring up a sensitive fact unless the question really needs it",
            "Settings, Memory", "offer once", "You save nothing yourself",
            "`forget`", "`list_memories`", "`flag_other_speaker`", "There is no tool for remembering",
            "ask which one they mean",
        ):
            self.assertIn(phrase, text)
        self.assertNotIn("remember(", text)


# ===========================================================================================
# 3. the three tools
# ===========================================================================================


class TestTools(Base):
    def ctx(self, user="u1", cid=None, facts=None) -> ToolContext:
        cid = cid or self.start(user)
        loaded = read_path(self.db, user, T0, conversation_id=cid).facts if facts is None else facts
        return ToolContext(self.db, user, cid, {f.id: f for f in loaded})

    def test_there_are_exactly_three_tools_and_no_remember(self) -> None:
        self.assertEqual(chat.TOOL_NAMES, ("forget", "list_memories", "flag_other_speaker"))
        ctx = self.ctx()
        for name in ("remember", "save", "add_memory", "delete_all", ""):
            out = run_tool(ctx, {"name": name, "text": "Likes tea."})
            self.assertEqual((out["ok"], out["error"]), (False, "unknown_tool"))
        for junk in (None, "forget", 5, [], {"id": "x"}):
            self.assertFalse(run_tool(ctx, junk)["ok"])
        self.assertEqual(self.texts(), [])

    def test_forget_hard_deletes_right_away_and_reports_what_was_deleted(self) -> None:
        self.add_fact("fact_a", "u1", "Volunteers at the temple.", topics=("volunteering",))
        self.add_fact("fact_b", "u1", "Likes tea.", topics=("drinks",))
        ctx = self.ctx()
        out = run_tool(ctx, {"name": "forget", "id": "fact_a"})
        self.assertEqual(out, {"ok": True, "deleted": {"id": "fact_a", "text": "Volunteers at the temple."}})
        self.assertEqual(self.fact_ids(), ["fact_b"])
        raw = sqlite3.connect(self.db).execute("SELECT COUNT(*) FROM facts WHERE id = 'fact_a'").fetchone()[0]
        self.assertEqual(raw, 0)  # a real delete: no tombstone, no soft delete
        again = run_tool(ctx, {"name": "forget", "id": "fact_a"})
        self.assertEqual((again["ok"], again["error"]), (False, "no_such_fact"))

    def test_forget_records_topics_only_for_this_conversation(self) -> None:
        self.add_fact("fact_a", "u1", "Volunteers at the SENTINEL temple.", topics=("Volunteering", "Weekend"))
        ctx = self.ctx()
        run_tool(ctx, {"name": "forget", "id": "fact_a"})
        self.assertEqual(self.conv(ctx.conversation_id)["forgotten_topics"], ["volunteering", "weekend"])
        row = sqlite3.connect(self.db).execute(
            "SELECT forgotten_topics FROM conversations WHERE conversation_id = ?", (ctx.conversation_id,)
        ).fetchone()
        self.assertNotIn("SENTINEL", row[0])
        other = self.start()
        self.assertEqual(self.conv(other)["forgotten_topics"], [])

    def test_unknown_id_is_refused_and_changes_nothing(self) -> None:
        self.add_fact("fact_a", "u1", "Likes tea.")
        ctx = self.ctx()
        for bad in ("fact_nope", "", None, 7, ["fact_a"], "FACT_A", "fact_a ' OR 1=1 --"):
            out = run_tool(ctx, {"name": "forget", "id": bad})
            self.assertEqual((out["ok"], out["error"]), (False, "no_such_fact"), bad)
        self.assertEqual(run_tool(ctx, {"name": "forget"})["error"], "no_such_fact")
        self.assertEqual(self.fact_ids(), ["fact_a"])
        self.assertEqual(self.conv(ctx.conversation_id)["forgotten_topics"], [])

    def test_someone_elses_id_is_refused_and_their_fact_stays(self) -> None:
        self.add_fact("fact_mine", "u1", "Mine.")
        self.add_fact("fact_theirs", "u2", "Theirs.")
        ctx = self.ctx()
        out = run_tool(ctx, {"name": "forget", "id": "fact_theirs"})
        self.assertEqual((out["ok"], out["error"]), (False, "no_such_fact"))
        self.assertNotIn("Theirs.", json.dumps(out))
        self.assertEqual(self.fact_ids("u2"), ["fact_theirs"])
        # even if the id had somehow been put among the loaded facts, the store call is scoped to the user
        theirs = FactStore(self.db).get_fact_by_id("u2", "fact_theirs")
        ctx.facts["fact_theirs"] = theirs
        out = run_tool(ctx, {"name": "forget", "id": "fact_theirs"})
        self.assertEqual(out["ok"], False)
        self.assertEqual(self.fact_ids("u2"), ["fact_theirs"])

    def test_an_id_that_was_not_loaded_this_turn_is_refused(self) -> None:
        self.add_fact("fact_old", "u1", "Expired.", expires_at="2026-12-01")
        ctx = self.ctx()  # the expired fact is not in the prompt
        self.assertEqual(run_tool(ctx, {"name": "forget", "id": "fact_old"})["error"], "no_such_fact")
        self.assertEqual(self.fact_ids(), ["fact_old"])
        self.add_fact("fact_new", "u1", "Added after the prompt was built.")
        self.assertEqual(run_tool(ctx, {"name": "forget", "id": "fact_new"})["error"], "no_such_fact")
        self.assertEqual(self.fact_ids(), ["fact_new", "fact_old"])

    def test_list_memories_is_read_only_and_lists_only_this_users_active_facts(self) -> None:
        self.add_fact("fact_1", "u1", "Likes tea.", topics=("drinks",))
        self.add_fact("fact_2", "u1", "Old.", expires_at="2026-12-01")
        self.add_fact("fact_3", "u2", "Not mine.")
        ctx = self.ctx()
        out = run_tool(ctx, {"name": "list_memories"})
        self.assertTrue(out["ok"])
        self.assertEqual([m["id"] for m in out["memories"]], ["fact_1"])
        self.assertNotIn("Not mine.", json.dumps(out))
        self.assertEqual(self.fact_ids(), ["fact_1", "fact_2"])
        self.assertEqual(self.conv(ctx.conversation_id)["forgotten_topics"], [])
        with patch.object(FactStore, "delete_fact", side_effect=AssertionError("read-only")):
            run_tool(ctx, {"name": "list_memories"})

    def test_list_memories_does_not_show_a_fact_forgotten_earlier_in_the_turn(self) -> None:
        self.add_fact("fact_1", "u1", "Likes tea.")
        ctx = self.ctx()
        run_tool(ctx, {"name": "forget", "id": "fact_1"})
        self.assertEqual(run_tool(ctx, {"name": "list_memories"})["memories"], [])

    def test_flag_other_speaker_marks_the_conversation_and_hides_the_facts(self) -> None:
        self.add_fact("fact_1", "u1", "Likes tea.")
        ctx = self.ctx()
        self.assertFalse(self.conv(ctx.conversation_id)["other_speaker"])
        self.assertEqual(run_tool(ctx, {"name": "flag_other_speaker"}), {"ok": True})
        self.assertTrue(self.conv(ctx.conversation_id)["other_speaker"])
        for call in ({"name": "list_memories"}, {"name": "forget", "id": "fact_1"}):
            self.assertEqual(run_tool(ctx, call), {"ok": False, "error": "not_available"})
        self.assertEqual(self.fact_ids(), ["fact_1"])

    def test_flag_other_speaker_only_marks_this_users_conversation(self) -> None:
        cid = self.start("u2")
        with FactStore(self.db) as store:
            store.mark_other_speaker(cid, "u1")  # wrong user
        self.assertFalse(self.conv(cid)["other_speaker"])


# ===========================================================================================
# a chat turn with the model in the loop
# ===========================================================================================


class TestChatTurn(Base):
    def test_a_plain_turn_stores_both_messages_and_makes_one_model_call(self) -> None:
        self.add_fact("fact_1", "u1", "Prefers short answers.", scope="global", key="response_length")
        cid = self.start()
        model = Model([reply("Hello!")])
        result = self.turn(cid, "hi", model)
        self.assertEqual((result.reply, result.model_calls, result.tools), ("Hello!", 1, []))
        with FactStore(self.db) as store:
            self.assertEqual(
                store.get_messages(cid),
                [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello!"}],
            )
        kind, system, user = model.calls[0]
        self.assertIn("id=fact_1 [global] Prefers short answers.", system)
        self.assertIn('"content": "hi"', user)

    def test_forget_by_the_model_deletes_then_the_model_confirms(self) -> None:
        self.add_fact("fact_1", "u1", "Volunteers at the temple.", topics=("volunteering",))
        cid = self.start()
        model = Model([
            tools({"name": "forget", "id": "fact_1"}),
            reply("Done: I deleted that you volunteer at the temple."),
        ])
        result = self.turn(cid, "forget that I volunteer", model)
        self.assertEqual(result.reply, "Done: I deleted that you volunteer at the temple.")
        self.assertEqual((result.model_calls, result.tools), (2, [("forget", True)]))
        self.assertEqual(self.fact_ids(), [])
        second_user_prompt = model.calls[1][2]
        self.assertIn("tool_results", second_user_prompt)
        self.assertIn("Volunteers at the temple.", second_user_prompt)  # so it can state what was deleted
        self.assertEqual(self.conv(cid)["forgotten_topics"], ["volunteering"])

    def test_forget_with_an_unknown_id_tells_the_model_nothing_matched(self) -> None:
        self.add_fact("fact_1", "u1", "Likes tea.")
        cid = self.start()
        model = Model([tools({"name": "forget", "id": "fact_zzz"}), reply("Nothing matched.")])
        result = self.turn(cid, "forget my job", model)
        self.assertEqual(result.tools, [("forget", False)])
        self.assertIn("no_such_fact", model.calls[1][2])
        self.assertEqual(self.fact_ids(), ["fact_1"])

    def test_list_memories_then_reply(self) -> None:
        self.add_fact("fact_1", "u1", "Likes tea.")
        cid = self.start()
        model = Model([tools({"name": "list_memories"}), reply("You like tea.")])
        result = self.turn(cid, "what do you know about me?", model)
        self.assertEqual((result.reply, result.tools), ("You like tea.", [("list_memories", True)]))
        self.assertIn("Likes tea.", model.calls[1][2])

    def test_flag_with_a_reply_needs_no_second_call_and_hides_facts_from_then_on(self) -> None:
        self.add_fact("fact_1", "u1", "SENTINEL-OWNER-FACT.")
        cid = self.start()
        model = Model([
            json.dumps({"reply": "Understood.", "tool_calls": [{"name": "flag_other_speaker"}]}),
            reply("Hi."),
        ])
        first = self.turn(cid, "this is his wife", model)
        self.assertEqual((first.reply, first.model_calls, first.flagged), ("Understood.", 1, True))
        self.assertTrue(self.conv(cid)["other_speaker"])
        self.turn(cid, "hello", model)
        self.assertNotIn("SENTINEL-OWNER-FACT", model.calls[1][1])  # not in the next turn's prompt

    def test_a_broken_answer_is_retried_once_then_it_is_invalid_output(self) -> None:
        cid = self.start()
        model = Model(["{not json", reply("Second try.")])
        self.assertEqual(self.turn(cid, "hi", model).reply, "Second try.")
        self.assertIn("IMPORTANT", model.calls[1][2])
        bad = Model(["{not json", "{still not"])
        with self.assertRaises(ChatError) as ctx:
            self.turn(cid, "again", bad)
        self.assertEqual(ctx.exception.category, "invalid_output")
        self.assertIn("couldn't use", ctx.exception.explanation)

    def test_plain_text_instead_of_json_is_taken_as_the_reply(self) -> None:
        cid = self.start()
        self.assertEqual(self.turn(cid, "hi", Model(["Just text."])).reply, "Just text.")

    def test_a_model_failure_gives_a_category_and_takes_the_user_message_back(self) -> None:
        cid = self.start()
        failure = llm.TransientLLMError("429", category="rate_limited", cause="429 (x)")
        with self.assertRaises(ChatError) as ctx:
            self.turn(cid, "hello there", Model([failure]))
        self.assertEqual(ctx.exception.category, "rate_limited")
        self.assertIn("rate-limited", ctx.exception.explanation)
        self.assertEqual(self.count_messages(cid), 0)  # sending it again must not store it twice
        with self.assertRaises(ChatError) as ctx:
            self.turn(cid, "x", Model([llm.MissingKeyError("no key")]))
        self.assertEqual(ctx.exception.category, "missing_key")

    def test_tool_use_is_capped_and_the_loop_ends_with_a_reply(self) -> None:
        self.add_fact("fact_1", "u1", "Likes tea.")
        cid = self.start()
        looping = [tools({"name": "list_memories"})] * (chat.MAX_TOOL_ROUNDS + 1)
        model = Model(looping)
        result = self.turn(cid, "hi", model)
        self.assertEqual(result.model_calls, chat.MAX_TOOL_ROUNDS + 1)
        self.assertTrue(result.reply)  # a fallback sentence, never an empty reply

    def test_a_closed_conversation_refuses_the_turn(self) -> None:
        model = Model([reply("x")] * 5)
        cid = self.start()
        with self.assertRaises(ConversationClosed):
            self.turn(cid, "hi", model, user="u2")  # not u2's conversation
        with self.assertRaises(ConversationClosed):
            self.turn("conv_missing", "hi", model)
        self.end(cid, model)
        with self.assertRaises(ConversationClosed):
            self.turn(cid, "hi", model)  # processed
        cid2 = self.start()
        self.end(cid2, model, extract=False)
        with self.assertRaises(ConversationClosed):
            self.turn(cid2, "hi", model)  # ended, not yet extracted
        self.assertEqual(model.calls, [])

    def test_a_turn_after_the_idle_time_ends_the_conversation(self) -> None:
        cid = self.start()
        self.turn(cid, "hi", Model([reply("Hello")]))
        self.clock.advance(minutes=31)
        model = Model([reply("never")])
        with self.assertRaises(ConversationClosed):
            self.turn(cid, "still there?", model)
        self.assertTrue(self.conv(cid)["ended"])
        self.assertEqual(model.calls, [])
        self.assertEqual(self.count_messages(cid), 2)  # the new text was not added

    def test_started_at_and_last_activity_are_recorded(self) -> None:
        cid = self.start()
        row = self.conv(cid)
        self.assertEqual((row["started_at"], row["last_activity"]), (T0, T0))
        self.clock.advance(minutes=5)
        self.turn(cid, "hi", Model([reply("Hello")]))
        row = self.conv(cid)
        self.assertEqual(row["started_at"], T0)
        self.assertEqual(row["last_activity"], "2026-12-08T10:05:00+00:00")


# ===========================================================================================
# 4 and 5. conversations, end of chat, the sweep
# ===========================================================================================


class TestEndOfChat(Base):
    def chat_once(self, cid, text="I like SENTINEL-TEA", answer="Nice.", user="u1"):
        self.turn(cid, text, Model([reply(answer)]), user=user)

    def test_end_conversation_extracts_now_and_wipes_the_messages(self) -> None:
        cid = self.start()
        self.chat_once(cid)
        model = Model(extract=extraction(candidate("Likes tea.", ["drinks"])))
        result = self.end(cid, model)
        self.assertEqual((result.status, result.added), ("processed", 1))
        self.assertEqual(self.texts(), ["Likes tea."])
        self.assertEqual(self.count_messages(cid), 0)
        row = self.conv(cid)
        self.assertTrue(row["processed"])
        self.assertEqual(row["forgotten_topics"], [])

    def test_the_extractor_gets_the_conversation_start_as_now_and_facts_loaded_fresh(self) -> None:
        cid = self.start()
        self.chat_once(cid)
        self.clock.advance(minutes=20)
        self.add_fact("fact_late", "u1", "Added by another chat while this one was open.")
        model = Model(extract=EMPTY_EXTRACTION)
        self.end(cid, model)
        (kind, system, user), = [c for c in model.calls if c[0] == "extract"]
        self.assertTrue(user.startswith(f"now: {T0}"))  # the conversation's start, not the clock now
        self.assertIn("fact_late", user)
        self.assertIn("SENTINEL-TEA", user)
        self.assertIn('"role": "user"', user)

    def test_a_conversation_is_extracted_once(self) -> None:
        cid = self.start()
        self.chat_once(cid)
        model = Model(extract=extraction(candidate("Likes tea.", ["drinks"])))
        first = self.end(cid, model)
        second = lifecycle.process_conversation(self.db, cid, complete=model, now_fn=self.clock)
        third = self.end(cid, model)
        self.assertEqual([first.status, second.status, third.status], ["processed", "already_processed", "already_processed"])
        self.assertEqual(model.kinds().count("extract"), 1)
        self.assertEqual(self.texts(), ["Likes tea."])

    def test_a_conversation_someone_else_is_extracting_is_left_alone(self) -> None:
        cid = self.start()
        self.chat_once(cid)
        with FactStore(self.db) as store:
            self.assertTrue(store.claim_conversation(cid, self.clock(), lifecycle.CLAIM_STALE_SECONDS))
        model = Model()
        self.assertEqual(self.end(cid, model).status, "busy")
        self.assertEqual(model.calls, [])
        self.clock.advance(minutes=lifecycle.CLAIM_STALE_SECONDS / 60 + 1)  # the claimer died
        self.assertEqual(lifecycle.process_conversation(self.db, cid, complete=Model(), now_fn=self.clock).status,
                         "processed")

    def test_idle_conversation_is_extracted_by_the_sweep_exactly_once(self) -> None:
        cid = self.start()
        self.chat_once(cid)
        model = Model(extract=extraction(candidate("Likes tea.", ["drinks"])))
        self.clock.advance(minutes=29)
        early = sweep_mod.sweep(self.db, complete=model, now_fn=self.clock)
        self.assertEqual((early.results, model.calls), ([], []))  # not idle yet
        self.assertEqual(self.texts(), [])
        self.clock.advance(minutes=2)  # 31 minutes since the last message
        first = sweep_mod.sweep(self.db, complete=model, now_fn=self.clock)
        second = sweep_mod.sweep(self.db, complete=model, now_fn=self.clock)
        self.assertEqual((first.processed, second.processed, second.results), (1, 0, []))
        self.assertEqual(model.kinds().count("extract"), 1)
        self.assertEqual(self.texts(), ["Likes tea."])
        self.assertEqual(self.count_messages(cid), 0)

    def test_idle_minutes_come_from_the_environment_and_zero_means_at_once(self) -> None:
        cid = self.start()
        self.chat_once(cid)
        model = Model()
        with patch.dict("os.environ", {"HARMONY_IDLE_MINUTES": "120"}):
            self.clock.advance(minutes=60)
            self.assertEqual(sweep_mod.sweep(self.db, complete=model, now_fn=self.clock).results, [])
        with patch.dict("os.environ", {"HARMONY_IDLE_MINUTES": "0"}):
            self.assertEqual(sweep_mod.sweep(self.db, complete=model, now_fn=self.clock).processed, 1)
        for bad in ("abc", "-5", "nan", "inf"):
            with patch.dict("os.environ", {"HARMONY_IDLE_MINUTES": bad}):
                self.assertEqual(lifecycle.idle_minutes(), 30.0, bad)

    def test_a_chat_that_was_ended_by_a_call_is_found_by_the_sweep(self) -> None:
        cid = self.start()
        self.chat_once(cid)
        self.end(cid, Model(), extract=False)
        model = Model(extract=extraction(candidate("Likes tea.", ["drinks"])))
        self.assertEqual(sweep_mod.sweep(self.db, complete=model, now_fn=self.clock).processed, 1)  # not idle, but ended
        self.assertEqual(self.texts(), ["Likes tea."])

    def test_a_chat_without_a_user_message_is_closed_without_a_model_call(self) -> None:
        cid = self.start()
        model = Model()
        result = self.end(cid, model)
        self.assertEqual(result.status, "processed")
        self.assertEqual(model.calls, [])

    def test_sweep_can_be_limited_to_one_user(self) -> None:
        a, b = self.start("u1"), self.start("u2")
        self.chat_once(a)
        self.chat_once(b, user="u2")
        self.clock.advance(minutes=31)
        model = Model()
        report = sweep_mod.sweep(self.db, user_id="u2", complete=model, now_fn=self.clock)
        self.assertEqual([r.conversation_id for r in report.results], [b])
        self.assertFalse(self.conv(a)["processed"])


class TestFailedExtraction(Base):
    def open_chat(self, user="u1"):
        cid = self.start(user)
        self.turn(cid, "I like SENTINEL-TEA", Model([reply("Nice.")]), user=user)
        return cid

    def test_a_failed_extraction_keeps_the_messages_and_a_later_retry_wipes_them(self) -> None:
        cid = self.open_chat()
        result = self.end(cid, Model(extract=llm.TransientLLMError("429", category="rate_limited", cause="429 (x)")))
        self.assertEqual((result.status, result.reason), ("failed", "rate_limited"))
        self.assertEqual(self.count_messages(cid), 2)
        row = self.conv(cid)
        self.assertEqual((row["processed"], row["attempts"], row["last_failure"], row["claimed_at"]),
                         (False, 1, "rate_limited", None))
        self.assertEqual(self.texts(), [])

        model = Model(extract=extraction(candidate("Likes tea.", ["drinks"])))
        self.clock.advance(minutes=1)
        report = sweep_mod.sweep(self.db, complete=model, now_fn=self.clock)  # the sweep retries it
        self.assertEqual((report.processed, len(report.failed)), (1, 0))
        self.assertEqual(self.count_messages(cid), 0)
        self.assertEqual(self.texts(), ["Likes tea."])
        row = self.conv(cid)
        self.assertEqual((row["processed"], row["last_failure"]), (True, None))

    def test_every_failure_category_keeps_the_messages(self) -> None:
        cases = {
            "missing_key": llm.MissingKeyError("x"),
            "key_rejected": llm.KeyRejectedError("groq", 401),
            "timeout": llm.TransientLLMError("t", category="timeout", cause="timeout"),
            "provider_unavailable": llm.TransientLLMError("u", category="provider_unavailable", cause="503"),
            "invalid_output": "this is not json",
        }
        for n, (category, behaviour) in enumerate(cases.items()):
            with self.subTest(category=category):
                cid = self.open_chat(f"user{n}")  # a failed chat holds back only the same user's later ones
                result = self.end(cid, Model(extract=behaviour))
                self.assertEqual((result.status, result.reason), ("failed", category))
                self.assertEqual(self.count_messages(cid), 2)
                self.assertFalse(self.conv(cid)["processed"])

    def test_a_bug_in_the_extraction_is_a_failure_that_gives_the_claim_back(self) -> None:
        cid = self.open_chat()
        with patch("harmony_memory.lifecycle.apply_extraction_run", side_effect=ValueError("boom SENTINEL")):
            result = self.end(cid, Model(extract=EMPTY_EXTRACTION))
        self.assertEqual((result.status, result.reason), ("failed", "internal_error"))
        self.assertNotIn("SENTINEL", repr(result))
        self.assertIsNone(self.conv(cid)["claimed_at"])
        self.assertEqual(self.end(cid, Model(extract=EMPTY_EXTRACTION)).status, "processed")

    def test_after_a_failure_the_users_later_chats_wait_and_other_users_go_on(self) -> None:
        first, second = self.open_chat("u1"), None
        self.clock.advance(minutes=1)
        second = self.open_chat("u1")
        other = self.open_chat("u2")
        self.clock.advance(minutes=40)
        outcomes = iter([llm.TransientLLMError("t", category="timeout", cause="timeout"), EMPTY_EXTRACTION])
        model = Model(extract=lambda s, u: next(outcomes))
        report = sweep_mod.sweep(self.db, complete=model, now_fn=self.clock)
        self.assertEqual([r.conversation_id for r in report.results], [first, other])
        self.assertEqual(report.waiting, 1)
        self.assertFalse(self.conv(second)["processed"])
        self.assertTrue(self.conv(other)["processed"])

    def test_a_missing_key_stops_the_sweep_at_once(self) -> None:
        a, b = self.open_chat("u1"), self.open_chat("u2")
        self.clock.advance(minutes=40)
        model = Model(extract=llm.MissingKeyError("x"))
        report = sweep_mod.sweep(self.db, complete=model, now_fn=self.clock)
        self.assertEqual(report.stopped_for, "missing_key")
        self.assertEqual(model.kinds().count("extract"), 1)
        lines = "\n".join(sweep_mod.summary_lines(report))
        self.assertIn("missing_key", lines)
        self.assertIn("GROQ_API_KEY", lines)

    def test_the_sweep_gives_up_after_the_attempt_limit(self) -> None:
        cid = self.open_chat()
        self.clock.advance(minutes=40)
        model = Model(extract="not json")
        with patch.dict("os.environ", {"HARMONY_MAX_EXTRACT_ATTEMPTS": "2"}):
            for _ in range(2):
                self.assertEqual(len(sweep_mod.sweep(self.db, complete=model, now_fn=self.clock).failed), 1)
            report = sweep_mod.sweep(self.db, complete=model, now_fn=self.clock)
        self.assertEqual((report.results, report.gave_up), ([], [cid]))
        self.assertEqual(self.conv(cid)["attempts"], 2)
        self.assertEqual(self.count_messages(cid), 2)  # still kept, for a person to look at


class TestForgetInChatStaysForgotten(Base):
    def forget_then_mention_again(self, model_extract):
        self.add_fact("fact_a", "u1", "Volunteers at the temple on Saturdays.", topics=("volunteering",))
        cid = self.start()
        self.turn(cid, "forget that I volunteer", Model([tools({"name": "forget", "id": "fact_a"}), reply("Deleted.")]))
        self.turn(cid, "I volunteer on Saturdays, SENTINEL-AGAIN", Model([reply("Ok.")]))
        return cid

    def test_a_forgotten_topic_blocks_a_re_add_at_extraction(self) -> None:
        cid = self.forget_then_mention_again(None)
        self.assertEqual(self.conv(cid)["forgotten_topics"], ["volunteering"])
        model = Model(extract=extraction(
            candidate("Volunteers on Saturdays.", ["Volunteering"]),
            candidate("Likes tea.", ["drinks"]),
        ))
        result = self.end(cid, model)
        self.assertEqual((result.status, result.added, result.dropped_forget_overlap), ("processed", 1, 1))
        self.assertEqual(self.texts(), ["Likes tea."])
        self.assertEqual(self.conv(cid)["forgotten_topics"], [])  # not needed any more: wiped

    def test_a_replace_on_a_forgotten_topic_is_blocked_too(self) -> None:
        self.add_fact("fact_k", "u1", "Likes jazz.", topics=("music",))
        cid = self.forget_then_mention_again(None)
        replace = candidate("Likes jazz and volunteering.", ["music", "volunteering"], action="replace", target_id="fact_k")
        result = self.end(cid, Model(extract=extraction(replace)))
        self.assertEqual((result.replaced, result.dropped_forget_overlap), (0, 1))
        self.assertEqual(self.texts(), ["Likes jazz."])

    def test_the_topics_survive_until_the_sweep_extracts_the_chat(self) -> None:
        cid = self.forget_then_mention_again(None)
        self.clock.advance(minutes=45)
        model = Model(extract=extraction(candidate("Volunteers on Saturdays.", ["volunteering"])))
        report = sweep_mod.sweep(self.db, complete=model, now_fn=self.clock)  # a different call, a new connection
        self.assertEqual((report.processed, report.results[0].dropped_forget_overlap, report.results[0].added), (1, 1, 0))
        self.assertEqual(self.texts(), [])

    def test_a_failed_extraction_keeps_the_topics_for_the_retry(self) -> None:
        cid = self.forget_then_mention_again(None)
        self.end(cid, Model(extract="not json"))
        self.assertEqual(self.conv(cid)["forgotten_topics"], ["volunteering"])
        result = self.end(cid, Model(extract=extraction(candidate("Volunteers on Saturdays.", ["volunteering"]))))
        self.assertEqual((result.added, result.dropped_forget_overlap), (0, 1))

    def test_other_conversations_are_not_affected(self) -> None:
        self.forget_then_mention_again(None)
        other = self.start()
        self.turn(other, "I volunteer on Saturdays", Model([reply("Ok.")]))
        result = self.end(other, Model(extract=extraction(candidate("Volunteers on Saturdays.", ["volunteering"]))))
        self.assertEqual((result.added, result.dropped_forget_overlap), (1, 0))


class TestFlaggedConversation(Base):
    def test_a_flagged_conversation_produces_no_facts_and_no_model_call(self) -> None:
        self.add_fact("fact_1", "u1", "Likes tea.")
        cid = self.start()
        self.turn(cid, "I am his wife, I love SENTINEL-HIKING", Model([
            json.dumps({"reply": "Understood.", "tool_calls": [{"name": "flag_other_speaker"}]}),
        ]))
        model = Model(extract=extraction(candidate("Loves hiking.", ["hobby"])))
        result = self.end(cid, model)
        self.assertEqual((result.status, result.reason, result.added), ("skipped", "other_speaker", 0))
        self.assertEqual(model.calls, [])  # the extractor was never asked
        self.assertEqual(self.texts(), ["Likes tea."])
        row = self.conv(cid)
        self.assertTrue(row["processed"] and row["other_speaker"])
        self.assertEqual(self.count_messages(cid), 0)

    def test_even_an_extractor_that_would_add_facts_cannot_when_the_chat_is_flagged(self) -> None:
        cid = self.start()
        self.turn(cid, "hello", Model([json.dumps({"reply": "Ok.", "tool_calls": [{"name": "flag_other_speaker"}]})]))
        self.clock.advance(minutes=40)
        model = Model(extract=extraction(candidate("Loves hiking.", ["hobby"])))
        report = sweep_mod.sweep(self.db, complete=model, now_fn=self.clock)
        self.assertEqual((report.skipped, report.processed, self.texts()), (1, 0, []))


# ===========================================================================================
# the database
# ===========================================================================================

OLD_SCHEMA = """
CREATE TABLE facts (
    id TEXT PRIMARY KEY, user_id TEXT NOT NULL, text TEXT NOT NULL, subject TEXT NOT NULL, key TEXT,
    scope TEXT NOT NULL CHECK (scope IN ('global', 'topical')), topics TEXT NOT NULL DEFAULT '[]',
    sensitive TEXT NOT NULL DEFAULT 'none', consent TEXT NOT NULL DEFAULT 'none',
    origin TEXT NOT NULL, expires_at TEXT, source TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE conversations (
    conversation_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, started_at TEXT NOT NULL,
    processed INTEGER NOT NULL DEFAULT 0 CHECK (processed IN (0, 1)),
    other_speaker INTEGER NOT NULL DEFAULT 0 CHECK (other_speaker IN (0, 1))
);
"""


class TestDatabase(Base):
    def test_an_existing_database_is_migrated_without_losing_anything(self) -> None:
        raw = sqlite3.connect(self.db)
        raw.executescript(OLD_SCHEMA)
        raw.execute("INSERT INTO facts VALUES ('fact_old', 'u1', 'Kept.', 'user', NULL, 'topical', '[]', 'none', 'none', "
                    "'learned', NULL, 'c1|x', '2026-01-01T00:00:00+00:00')")
        raw.execute("INSERT INTO conversations VALUES ('c_old', 'u1', '2026-01-01T00:00:00+00:00', 1, 0)")
        raw.commit()
        raw.close()
        for _ in range(2):  # twice: running it again changes nothing
            with FactStore(self.db) as store:
                cols = {r[1] for r in store.conn.execute("PRAGMA table_info(conversations)")}
                for needed in ("last_activity", "ended", "forgotten_topics", "claimed_at", "attempts", "last_failure"):
                    self.assertIn(needed, cols)
                tables = {r[0] for r in store.conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
                self.assertIn("messages", tables)
                self.assertEqual([f.text for f in store.get_all_facts("u1")], ["Kept."])
                old = store.get_conversation("c_old")
                self.assertEqual((old["processed"], old["ended"], old["attempts"], old["forgotten_topics"]),
                                 (True, False, 0, []))
                self.assertEqual(old["last_activity"], old["started_at"])  # an old row has no activity time
        cid = self.start()  # and the live chat works on the migrated database
        self.turn(cid, "hi", Model([reply("Hello")]))
        self.assertEqual(self.count_messages(cid), 2)

    def test_a_fresh_database_has_the_same_columns(self) -> None:
        with FactStore(self.db) as store:
            cols = [r[1] for r in store.conn.execute("PRAGMA table_info(conversations)")]
        self.assertEqual(cols, ["conversation_id", "user_id", "started_at", "processed", "other_speaker",
                                "last_activity", "ended", "forgotten_topics", "claimed_at", "attempts", "last_failure"])

    def test_a_connection_is_opened_and_closed_for_every_call_and_wal_stays_off(self) -> None:
        real_connect = sqlite3.connect
        opened: list[sqlite3.Connection] = []

        class Tracked(sqlite3.Connection):
            closed = False

            def close(self) -> None:
                self.closed = True
                super().close()

        def tracking(path, *args, **kwargs):
            conn = real_connect(path, *args, factory=Tracked, **kwargs)
            opened.append(conn)
            return conn

        self.add_fact("fact_1", "u1", "Likes tea.")
        with patch("harmony_memory.schema.sqlite3.connect", tracking):
            cid = self.start()
            read_path(self.db, "u1", T0, conversation_id=cid)
            self.turn(cid, "hi", Model([tools({"name": "list_memories"}), reply("Hello")]))
            self.end(cid, Model(extract=EMPTY_EXTRACTION))
            sweep_mod.sweep(self.db, complete=Model(), now_fn=self.clock)
        self.assertGreaterEqual(len(opened), 6)
        self.assertTrue(all(c.closed for c in opened))  # none is kept between calls
        with FactStore(self.db) as store:
            self.assertEqual(store.conn.execute("PRAGMA journal_mode").fetchone()[0].lower(), "delete")
            self.assertEqual(store.conn.execute("PRAGMA secure_delete").fetchone()[0], 1)

    def test_several_threads_can_chat_at_once(self) -> None:
        errors: list[BaseException] = []
        done: dict[str, str] = {}

        def worker(user: str) -> None:
            try:
                cid = lifecycle.start_conversation(self.db, user, now_fn=self.clock)
                for i in range(5):
                    chat_turn(self.db, user, cid, f"message {i}", complete=Model([reply(f"answer {i}")]), now_fn=self.clock)
                done[user] = cid
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        init_db(self.db).close()
        threads = [threading.Thread(target=worker, args=(f"u{i}",)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(done), 6)
        self.assertTrue(all(self.count_messages(cid) == 10 for cid in done.values()))

    def test_two_callers_extracting_the_same_chat_make_one_model_call(self) -> None:
        cid = self.start()
        self.turn(cid, "I like tea", Model([reply("Nice.")]))
        gate = threading.Event()
        calls: list[int] = []

        def slow_extract(system, user):
            calls.append(1)
            gate.wait(2)
            return extraction(candidate("Likes tea.", ["drinks"]))

        results: list[str] = []

        def run(model):
            results.append(lifecycle.process_conversation(self.db, cid, complete=model, now_fn=self.clock).status)

        first = threading.Thread(target=run, args=(slow_extract,))
        first.start()
        while not calls:  # wait until the first caller is inside the model call
            pass
        run(Model())  # the second caller arrives while the first holds the claim
        gate.set()
        first.join()
        self.assertEqual(sorted(results), ["busy", "processed"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.texts(), ["Likes tea."])


# ===========================================================================================
# logs
# ===========================================================================================


class TestLogs(Base):
    def test_no_fact_or_message_text_reaches_the_logs(self) -> None:
        self.add_fact("fact_1", "u1", "SENTINEL-FACT-TEXT likes jazz.", topics=("music",))
        self.add_fact("fact_2", "u1", "SENTINEL-OTHER-FACT.", topics=("misc",))
        model = Model([
            tools({"name": "forget", "id": "fact_1"}, {"name": "list_memories"}),
            reply("SENTINEL-REPLY done."),
            json.dumps({"reply": "SENTINEL-FLAG-REPLY", "tool_calls": [{"name": "flag_other_speaker"}]}),
        ], extract=extraction(candidate("SENTINEL-NEW-FACT.", ["music"]), candidate("SENTINEL-OTHER-NEW.", ["x"])))
        with self.assertLogs("harmony_memory", level="DEBUG") as logs:
            cid = self.start()
            self.turn(cid, "SENTINEL-USER-MESSAGE forget my jazz", model)
            self.turn(cid, "SENTINEL-SECOND-MESSAGE", model)
            self.end(cid, model)
            cid2 = self.start()
            self.turn(cid2, "SENTINEL-NEXT", Model(["{bad", "{bad2"]) if False else Model([reply("SENTINEL-OK")]))
            self.clock.advance(minutes=45)
            sweep_mod.sweep(self.db, complete=Model(extract="SENTINEL-NOT-JSON"), now_fn=self.clock)
        text = "\n".join(logs.output)
        self.assertGreater(len(logs.output), 5)
        self.assertNotIn("SENTINEL", text)
        self.assertIn("tool_forget", text)  # ids and tool names are logged
        self.assertIn("chat_turn", text)

    def test_a_failing_model_does_not_put_text_in_the_logs_either(self) -> None:
        cid = self.start()
        failing = Model([RuntimeError("503 SENTINEL-PROVIDER-ECHO of SENTINEL-USER-MESSAGE")])
        with self.assertLogs("harmony_memory", level="DEBUG") as logs:
            with self.assertRaises(ChatError):
                self.turn(cid, "SENTINEL-USER-MESSAGE", failing)
        self.assertNotIn("SENTINEL", "\n".join(logs.output))


# ===========================================================================================
# the sweep script and the terminal chat
# ===========================================================================================


class TestSweepScript(Base):
    def test_main_runs_the_sweep_and_prints_only_counts(self) -> None:
        cid = self.start()
        self.turn(cid, "I like SENTINEL-TEA", Model([reply("Nice.")]))
        lifecycle.end_conversation(self.db, cid, extract=False)
        printed: list[str] = []
        with patch.object(sweep_mod, "extract_with_detail", create=True), patch(
            "harmony_memory.lifecycle.extract_with_detail",
            return_value=type("S", (), {"output": None, "reason": "missing_key", "cause": ""})(),
        ):
            code = sweep_mod.main(["--db", self.db], out=printed.append)
        text = "\n".join(printed)
        self.assertEqual(code, 1)
        self.assertIn("failed 1", text)
        self.assertIn("missing_key", text)
        self.assertNotIn("SENTINEL", text)

    def test_main_is_runnable_as_a_module_and_has_help(self) -> None:
        import subprocess

        done = subprocess.run(
            [sys.executable, "-m", "harmony_memory.sweep", "--help"], cwd=ROOT, capture_output=True, text=True,
            env={"PATH": "/usr/bin:/bin", "HARMONY_LLM_PROVIDER": "fake"},
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("python -m harmony_memory.sweep", done.stdout)

    def test_the_default_database_comes_from_the_environment(self) -> None:
        with patch.dict("os.environ", {"HARMONY_DB_PATH": "/tmp/x.db"}):
            self.assertEqual(lifecycle.default_db_path(), "/tmp/x.db")
        with patch.dict("os.environ", {"HARMONY_DB_PATH": ""}):
            self.assertEqual(lifecycle.default_db_path(), "harmony_memory.db")


class TestChatCli(Base):
    def run_cli(self, lines, model, *, extra=()):
        import chat_cli

        feed = iter(lines)
        out: list[str] = []

        def input_fn(prompt):
            try:
                return next(feed)
            except StopIteration:
                raise EOFError

        code = chat_cli.run(["--user", "u1", "--db", self.db, *extra], input_fn=input_fn, out=out.append,
                            complete=model, now_fn=self.clock)
        return code, out

    def test_chat_then_end_shows_the_reply_and_what_was_saved(self) -> None:
        model = Model([reply("Tea is lovely.")], extract=extraction(candidate("Likes tea.", ["drinks"])))
        code, out = self.run_cli(["I like tea", "/end", "/facts", "/quit"], model)
        self.assertEqual(code, 0)
        text = "\n".join(out)
        self.assertIn("Tea is lovely.", out)
        self.assertIn("Saved: 1 added, 0 replaced, 0 deleted.", text)
        self.assertIn("New chat started.", text)
        self.assertTrue(any(line.endswith("Likes tea.") and "[topical]" in line for line in out))

    def test_quit_leaves_the_chat_open_and_the_next_start_extracts_it_once_idle(self) -> None:
        model = Model([reply("Hello")], extract=extraction(candidate("Likes tea.", ["drinks"])))
        code, out = self.run_cli(["hi", "/quit"], model)
        self.assertIn("Chat left open", "\n".join(out))
        self.assertEqual(self.texts(), [])
        self.clock.advance(minutes=40)
        code, out = self.run_cli(["/facts"], model)  # a new start for the same user runs the sweep first
        self.assertIn("Finished earlier chats", "\n".join(out))
        self.assertEqual(self.texts(), ["Likes tea."])
        self.assertEqual(model.kinds().count("extract"), 1)

    def test_a_model_problem_is_explained_and_the_chat_goes_on(self) -> None:
        model = Model([llm.MissingKeyError("x"), reply("Back again.")])
        code, out = self.run_cli(["hi", "hi again", "/quit"], model)
        text = "\n".join(out)
        self.assertIn("GROQ_API_KEY", text)
        self.assertIn("Back again.", out)

    def test_a_failed_end_keeps_the_chat_and_says_how_to_retry(self) -> None:
        model = Model([reply("Hello")], extract=llm.TransientLLMError("t", category="timeout", cause="timeout"))
        code, out = self.run_cli(["hi", "/end", "/quit"], model)
        text = "\n".join(out)
        self.assertIn("python -m harmony_memory.sweep", text)
        self.assertEqual(code, 0)

    def test_facts_help_blank_lines_and_unknown_commands(self) -> None:
        self.add_fact("fact_1", "u1", "Likes tea.", expires_at="2026-12-01")
        code, out = self.run_cli(["", "/facts", "/nope"], Model())
        text = "\n".join(out)
        self.assertIn("EXPIRED 2026-12-01", text)  # /facts shows stored facts, expired ones labelled
        self.assertIn("Commands:", text)
        self.assertEqual(code, 0)  # end of input = /quit


# ===========================================================================================
# extraction order: a failed chat never stops anyone chatting
# ===========================================================================================


class TestFailedChatNeverBlocksChatting(Base):
    def failed_chat(self, user="u1", text="I like SENTINEL-TEA"):
        cid = self.start(user)
        self.turn(cid, text, Model([reply("Nice.")]), user=user)
        result = self.end(cid, Model(extract=llm.TransientLLMError("t", category="timeout", cause="timeout")))
        self.assertEqual(result.status, "failed")
        return cid

    def test_a_failed_extraction_does_not_stop_a_new_chat(self) -> None:
        first = self.failed_chat()
        second = self.start()
        self.assertEqual(self.turn(second, "hello again", Model([reply("Hi!")])).reply, "Hi!")
        self.assertEqual(self.turn(second, "and again", Model([reply("Hi!!")])).reply, "Hi!!")
        self.assertEqual(self.count_messages(second), 4)
        self.assertEqual(self.count_messages(first), 2)  # the failed one still waits, untouched

    def test_the_chat_path_never_looks_at_other_conversations_extraction_state(self) -> None:
        self.failed_chat()
        cid = self.start()
        with patch.object(FactStore, "earlier_failed_conversations", side_effect=AssertionError("not for chatting")):
            self.assertEqual(self.turn(cid, "hello", Model([reply("Hi")])).reply, "Hi")
            read_path(self.db, "u1", self.clock(), conversation_id=cid)

    def test_a_later_chat_is_extracted_only_after_the_earlier_failed_one(self) -> None:
        first = self.failed_chat()
        self.clock.advance(minutes=5)
        second = self.start()
        self.turn(second, "I live in SENTINEL-PUNE", Model([reply("Ok.")]))
        provider_down = Model(extract=llm.TransientLLMError("t", category="timeout", cause="timeout"))
        result = self.end(second, provider_down)  # /end while the provider still fails
        self.assertEqual((result.status, result.reason), ("waiting", "timeout"))
        self.assertEqual(provider_down.kinds(), ["extract"])  # only the earlier chat was tried
        self.assertEqual(self.count_messages(second), 2)  # kept, nothing lost
        self.assertEqual(self.conv(first)["attempts"], 2)
        self.assertFalse(self.conv(second)["processed"])
        self.assertEqual(self.conv(second)["attempts"], 0)

        order: list[str] = []

        def record(system, user):
            order.append("TEA" if "SENTINEL-TEA" in user else "PUNE")
            return EMPTY_EXTRACTION

        provider_back = Model(extract=record)
        done = self.end(second, provider_back)
        self.assertEqual(done.status, "processed")
        self.assertEqual(order, ["TEA", "PUNE"])  # oldest first
        self.assertTrue(self.conv(first)["processed"] and self.conv(second)["processed"])
        self.assertEqual((self.count_messages(first), self.count_messages(second)), (0, 0))

    def test_process_conversation_alone_makes_no_model_call_while_an_earlier_one_has_failed(self) -> None:
        self.failed_chat()
        self.clock.advance(minutes=5)
        second = self.start()
        self.turn(second, "hi", Model([reply("Hi")]))
        self.end(second, Model(), extract=False)
        model = Model()
        result = lifecycle.process_conversation(self.db, second, complete=model, now_fn=self.clock)
        self.assertEqual((result.status, result.reason), ("waiting", "earlier_failed"))
        self.assertEqual(model.calls, [])

    def test_an_abandoned_earlier_chat_no_longer_holds_the_later_one_back(self) -> None:
        first = self.failed_chat()  # one failed attempt
        self.clock.advance(minutes=5)
        second = self.start()
        self.turn(second, "I like jazz", Model([reply("Ok.")]))
        with patch.dict("os.environ", {"HARMONY_MAX_EXTRACT_ATTEMPTS": "1"}):
            model = Model(extract=extraction(candidate("Likes jazz.", ["music"])))
            result = self.end(second, model)
        self.assertEqual(result.status, "processed")
        self.assertEqual(self.texts(), ["Likes jazz."])
        self.assertEqual(model.kinds().count("extract"), 1)  # the given-up chat was not tried again
        self.assertFalse(self.conv(first)["processed"])
        self.assertEqual(self.count_messages(first), 2)  # and it is kept, for a person to look at

    def test_another_users_failure_holds_nobody_back(self) -> None:
        self.failed_chat("u1")
        other = self.start("u2")
        self.turn(other, "I like jazz", Model([reply("Ok.")]), user="u2")
        result = self.end(other, Model(extract=extraction(candidate("Likes jazz.", ["music"]))))
        self.assertEqual(result.status, "processed")

    def test_the_sweep_retries_the_earlier_one_first_and_counts_the_rest_as_waiting(self) -> None:
        first = self.failed_chat()
        self.clock.advance(minutes=5)
        second = self.start()
        self.turn(second, "hi", Model([reply("Hi")]))
        self.clock.advance(minutes=40)
        failing = Model(extract=llm.TransientLLMError("t", category="timeout", cause="timeout"))
        report = sweep_mod.sweep(self.db, complete=failing, now_fn=self.clock)
        self.assertEqual(([r.conversation_id for r in report.results], report.waiting), ([first], 1))
        ok = sweep_mod.sweep(self.db, complete=Model(extract=EMPTY_EXTRACTION), now_fn=self.clock)
        self.assertEqual([r.conversation_id for r in ok.results], [first, second])
        self.assertEqual(ok.processed, 2)

    def test_the_terminal_chat_keeps_working_and_explains_the_wait(self) -> None:
        self.failed_chat()
        self.clock.advance(minutes=1)
        failing = llm.TransientLLMError("t", category="timeout", cause="timeout")
        model = Model([reply("Hello there")], extract=failing)
        code, out = TestChatCli.run_cli(self, ["hi", "/end", "/quit"], model)
        text = "\n".join(out)
        self.assertEqual(code, 0)
        self.assertIn("Hello there", out)  # the chat worked although an earlier one had failed
        self.assertIn("extracted after an earlier chat", text)
        self.assertIn("python -m harmony_memory.sweep", text)
        self.assertIn("New chat started.", text)


# ===========================================================================================
# a request the provider refuses (a 400)
# ===========================================================================================


def http_error(code=400, error_type="invalid_request_error", message="Groq API error 400 SENTINEL-PROVIDER-TEXT"):
    return llm.ProviderHTTPError(message, code=code, error_type=error_type)


class _GeminiLike(Exception):
    def __init__(self, code, status, message="SENTINEL-GEMINI-TEXT"):
        super().__init__(message)
        self.code, self.status = code, status


class TestProviderRejectedRequest(Base):
    def test_a_4xx_other_than_401_403_429_has_its_own_category_with_the_status_in_the_cause(self) -> None:
        for code in (400, 404, 413, 422):
            category, cause = llm.classify_failure(http_error(code))
            self.assertEqual((category, cause), ("provider_rejected_request", f"HTTP {code} (invalid_request_error)"))
        self.assertEqual(llm.classify_failure(http_error(400, error_type=""))[1], "HTTP 400")
        self.assertEqual(llm.classify_failure(_GeminiLike(400, "INVALID_ARGUMENT"))[1], "HTTP 400 (INVALID_ARGUMENT)")
        # a status that is not one plain word is not trusted: it could carry text
        self.assertEqual(llm.classify_failure(_GeminiLike(400, "bad: SENTINEL secret words"))[1], "HTTP 400")
        # the others keep their categories
        self.assertEqual(llm.classify_failure(http_error(429))[0], "rate_limited")
        self.assertEqual(llm.classify_failure(http_error(503))[0], "provider_unavailable")
        self.assertEqual(llm.classify_failure(llm.KeyRejectedError("groq", 401))[0], "key_rejected")

    def test_the_text_says_the_provider_refused_and_that_trying_again_usually_works(self) -> None:
        text = ChatError("provider_rejected_request", "HTTP 400 (invalid_request_error)").explanation
        self.assertIn("refused the request", text)
        self.assertIn("try again", text)
        self.assertIn("HTTP 400 (invalid_request_error)", text)
        self.assertNotIn("rate-limited", text)
        self.assertNotIn("busy", text)

    def test_complete_raises_a_4xx_at_once_without_retrying_and_it_classifies_as_rejected(self) -> None:
        calls = []

        def refuse(system, user):
            calls.append(1)
            raise http_error(400)

        llm.set_fake_responder(refuse)
        with self.assertRaises(llm.ProviderHTTPError) as ctx:
            llm.complete("s", "u")
        self.assertEqual(len(calls), 1)
        self.assertEqual(llm.classify_failure(ctx.exception)[0], "provider_rejected_request")

    def test_a_refused_turn_is_retried_once_and_the_person_sees_no_error(self) -> None:
        cid = self.start()
        model = Model([http_error(400), reply("Here you go.")])
        with self.assertLogs("harmony_memory.chat", level="INFO") as logs:
            result = self.turn(cid, "hello", model)
        self.assertEqual((result.reply, result.model_calls, len(model.calls)), ("Here you go.", 1, 2))
        with FactStore(self.db) as store:
            self.assertEqual([m["role"] for m in store.get_messages(cid)], ["user", "assistant"])
        self.assertIn("chat_retry category=provider_rejected_request", "\n".join(logs.output))

    def test_a_turn_refused_twice_shows_the_error_and_leaves_no_message_behind(self) -> None:
        cid = self.start()
        model = Model([http_error(400), http_error(400)])
        with self.assertRaises(ChatError) as ctx:
            self.turn(cid, "hello", model)
        self.assertEqual(len(model.calls), 2)  # one try and one retry, no more
        self.assertEqual(ctx.exception.category, "provider_rejected_request")
        self.assertIn("refused the request", ctx.exception.explanation)
        self.assertIn("HTTP 400", ctx.exception.cause)
        self.assertEqual(self.count_messages(cid), 0)

    def test_sending_the_same_message_again_after_a_failed_turn_stores_it_once(self) -> None:
        cid = self.start()
        with self.assertRaises(ChatError):
            self.turn(cid, "SAME TEXT", Model([http_error(400), http_error(400)]))
        again = Model([reply("Got it.")])
        self.turn(cid, "SAME TEXT", again)
        with FactStore(self.db) as store:
            self.assertEqual(
                store.get_messages(cid),
                [{"role": "user", "content": "SAME TEXT"}, {"role": "assistant", "content": "Got it."}],
            )
        self.assertEqual(again.calls[0][2].count("SAME TEXT"), 1)  # and the model saw it once

    def test_any_failed_turn_takes_its_message_back_whatever_the_cause(self) -> None:
        cid = self.start()
        self.turn(cid, "first", Model([reply("One.")]))
        for failure in (llm.MissingKeyError("x"), llm.TransientLLMError("t", category="timeout"), "{bad", ):
            with self.assertRaises(ChatError):
                self.turn(cid, "second", Model([failure, "{still bad"]))
        self.assertEqual(self.count_messages(cid), 2)  # only the first exchange

    def test_the_one_retry_is_per_turn_not_per_model_call(self) -> None:
        self.add_fact("fact_1", "u1", "Likes tea.")
        cid = self.start()
        model = Model([http_error(400), tools({"name": "list_memories"}), http_error(400)])
        with self.assertRaises(ChatError) as ctx:
            self.turn(cid, "what do you know?", model)
        self.assertEqual(ctx.exception.category, "provider_rejected_request")
        self.assertEqual(len(model.calls), 3)  # refused, retried, tool round, refused again: no second retry

    def test_other_failures_are_not_retried(self) -> None:
        cid = self.start()
        for failure in (http_error(429), http_error(503), llm.KeyRejectedError("groq", 401)):
            model = Model([failure, reply("never")])
            with self.assertRaises(ChatError):
                self.turn(cid, "hello", model)
            self.assertEqual(len(model.calls), 1)

    def test_a_tool_that_already_ran_stays_done_when_the_turn_then_fails(self) -> None:
        self.add_fact("fact_1", "u1", "Likes tea.")
        cid = self.start()
        model = Model([tools({"name": "forget", "id": "fact_1"}), http_error(400), http_error(400)])
        with self.assertRaises(ChatError):
            self.turn(cid, "forget my tea", model)
        self.assertEqual(self.fact_ids(), [])
        self.assertEqual(self.count_messages(cid), 0)

    def test_the_log_shows_status_and_error_type_but_never_the_providers_text(self) -> None:
        cid = self.start()
        with self.assertLogs("harmony_memory", level="DEBUG") as logs:
            with self.assertRaises(ChatError):
                self.turn(cid, "SENTINEL-USER-MESSAGE", Model([http_error(400), http_error(400)]))
        text = "\n".join(logs.output)
        self.assertIn("category=provider_rejected_request", text)
        self.assertIn("cause=HTTP 400 (invalid_request_error)", text)
        self.assertNotIn("SENTINEL", text)

    def test_through_the_real_complete_the_llm_call_line_has_the_status_and_no_text(self) -> None:
        def refuse(system, user):  # the label the real providers build: status and short type only
            raise http_error(400, message="Groq API error 400 (invalid_request_error)")

        llm.set_fake_responder(refuse)
        with self.assertLogs("harmony_memory.llm", level="DEBUG") as logs:
            with self.assertRaises(llm.ProviderHTTPError):
                llm.complete("s", "u")
        text = "\n".join(logs.output)
        self.assertIn("outcome=400", text)
        self.assertIn("invalid_request_error", text)

    def test_a_refused_extraction_is_kept_for_a_retry_and_named_correctly(self) -> None:
        cid = self.start()
        self.turn(cid, "I like tea", Model([reply("Nice.")]))
        result = self.end(cid, Model(extract=http_error(400)))
        self.assertEqual((result.status, result.reason), ("failed", "provider_rejected_request"))
        self.assertEqual(self.count_messages(cid), 2)
        self.assertEqual(self.end(cid, Model(extract=EMPTY_EXTRACTION)).status, "processed")

    def test_the_store_only_takes_back_an_unanswered_user_message_of_that_user(self) -> None:
        cid = self.start()
        with FactStore(self.db) as store:
            store.append_message(cid, "u1", "user", "a", self.clock())
            store.append_message(cid, "u1", "assistant", "b", self.clock())
            self.assertFalse(store.discard_last_user_message(cid, "u1"))  # the last one is an answer
            store.append_message(cid, "u1", "user", "c", self.clock())
            self.assertFalse(store.discard_last_user_message(cid, "u2"))  # not this user's conversation
            self.assertTrue(store.discard_last_user_message(cid, "u1"))
            self.assertEqual([m["content"] for m in store.get_messages(cid)], ["a", "b"])


# ===========================================================================================
# what /end prints about the gate
# ===========================================================================================


class TestEndPrintsDroppedCounts(Base):
    def test_dropped_line_has_every_category_and_only_numbers_and_labels(self) -> None:
        import chat_cli

        result = lifecycle.ExtractionResult(
            "c", "processed", dropped_invalid=1, dropped_duplicate=2, dropped_over_cap=3,
            dropped_forget_overlap=4, dropped_sensitive=5,
            dropped_sensitive_by_category=(("health", 2), ("religion", 3)),
        )
        self.assertEqual(
            chat_cli.dropped_line(result),
            "Dropped: invalid 1, duplicate 2, over cap 3, forget overlap 4, sensitive 5 (health 2, religion 3).",
        )
        zeros = chat_cli.dropped_line(lifecycle.ExtractionResult("c", "processed"))
        self.assertEqual(zeros, "Dropped: invalid 0, duplicate 0, over cap 0, forget overlap 0, sensitive 0.")

    def test_end_prints_the_saved_line_then_the_dropped_counts_from_the_real_gate(self) -> None:
        self.add_fact("fact_t", "u1", "Likes tea.", topics=("drinks",))
        model = Model(
            [reply("Ok.")],
            extract=extraction(
                candidate("Likes jazz.", ["music"]),                                       # stored
                candidate("SENTINEL-HEALTH-FACT has asthma.", ["health"], sensitive="health"),  # no consent
                candidate("Likes tea.", ["drinks"]),                                       # duplicate
                candidate("SENTINEL-BAD-SUBJECT.", ["misc"], subject="stranger"),          # invalid
            ),
        )
        code, out = TestChatCli.run_cli(self, ["I like jazz, and tea, and I have SENTINEL asthma", "/end", "/quit"], model)
        text = "\n".join(out)
        self.assertIn("Saved: 1 added, 0 replaced, 0 deleted.", out)
        dropped = [line for line in out if line.startswith("Dropped:")]
        self.assertEqual(
            dropped, ["Dropped: invalid 1, duplicate 1, over cap 0, forget overlap 0, sensitive 1 (health 1)."]
        )
        self.assertNotIn("SENTINEL-HEALTH-FACT", text)  # counts only, never the dropped text
        self.assertNotIn("SENTINEL-BAD-SUBJECT", text)
        self.assertLess(out.index("Saved: 1 added, 0 replaced, 0 deleted."), out.index(dropped[0]))

    def test_the_forget_overlap_count_shows_up_too(self) -> None:
        self.add_fact("fact_a", "u1", "Volunteers at the temple.", topics=("volunteering",))
        model = Model(
            [tools({"name": "forget", "id": "fact_a"}), reply("Deleted."), reply("Ok.")],
            extract=extraction(candidate("Volunteers on Saturdays.", ["volunteering"])),
        )
        code, out = TestChatCli.run_cli(self, ["forget that I volunteer", "I volunteer on Saturdays", "/end", "/quit"], model)
        self.assertIn("Dropped: invalid 0, duplicate 0, over cap 0, forget overlap 1, sensitive 0.", out)


class TestChildSpeaker(Base):
    CHILD_EXTRACTION = extraction(
        candidate("Is named Tia.", ["name"], key="name", scope="global"),
        candidate("Likes dinosaurs.", ["hobby"]),
        do_not_save=True,
    )

    def test_a_conversation_the_extractor_flags_as_a_child_stores_nothing_and_is_skipped(self) -> None:
        self.add_fact("fact_1", "u1", "Likes tea.")
        seen: list[str] = []

        def responder(system, user):  # the fake provider, used through llm.complete
            if "memory extraction component" in system:
                seen.append(user)
                return self.CHILD_EXTRACTION
            return reply("Hi Tia! Dinosaurs are great.")

        llm.set_fake_responder(responder)
        with patch.dict("os.environ", {"HARMONY_LLM_PROVIDER": "fake"}):
            cid = lifecycle.start_conversation(self.db, "u1", now_fn=self.clock)
            chat_turn(self.db, "u1", cid, "I am 2 years old and I like dinosaurs", now_fn=self.clock)
            result = lifecycle.end_conversation(self.db, cid, now_fn=self.clock)
        self.assertEqual(len(seen), 1)
        self.assertEqual((result.status, result.reason, result.added, result.replaced), ("skipped", "do_not_save", 0, 0))
        self.assertEqual(self.texts(), ["Likes tea."])  # nothing added, not even the name
        row = self.conv(cid)
        self.assertTrue(row["processed"])
        self.assertEqual(self.count_messages(cid), 0)

    def test_even_deletes_and_replaces_are_ignored_in_a_flagged_conversation(self) -> None:
        self.add_fact("fact_1", "u1", "Likes tea.")
        cid = self.start()
        self.turn(cid, "I'm in 5th grade", Model([reply("Hello!")]))
        both = extraction(
            candidate("", action="delete", target_id="fact_1"),
            candidate("Likes milk.", ["drinks"], action="replace", target_id="fact_1"),
            do_not_save=True,
        )
        self.assertEqual(self.end(cid, Model(extract=both)).status, "skipped")
        self.assertEqual(self.texts(), ["Likes tea."])

    def test_the_sweep_counts_it_as_skipped(self) -> None:
        cid = self.start()
        self.turn(cid, "my teacher says hello", Model([reply("Hi!")]))
        self.clock.advance(minutes=40)
        report = sweep_mod.sweep(self.db, complete=Model(extract=self.CHILD_EXTRACTION), now_fn=self.clock)
        self.assertEqual((report.skipped, report.processed, report.failed), (1, 0, []))
        self.assertEqual(self.texts(), [])

    def test_the_terminal_says_nothing_was_saved(self) -> None:
        model = Model([reply("Hi!")], extract=self.CHILD_EXTRACTION)
        code, out = TestChatCli.run_cli(self, ["I am 2 years old", "/end", "/quit"], model)
        self.assertIn("Nothing saved from this chat (it was marked do-not-save).", out)
        self.assertEqual(self.texts(), [])

    def test_an_adult_mentioning_a_child_is_saved_as_usual(self) -> None:
        cid = self.start()
        self.turn(cid, "my son is 7", Model([reply("Nice.")]))
        result = self.end(cid, Model(extract=extraction(candidate("Has a young child.", ["family"]))))
        self.assertEqual((result.status, result.added), ("processed", 1))
        self.assertEqual(self.texts(), ["Has a young child."])

    def test_both_prompts_carry_the_rule_in_the_right_direction(self) -> None:
        extractor = (ROOT / "prompts" / "extractor.md").read_text(encoding="utf-8")
        for phrase in ("child or under 18", "I am 2 years old", "5th grade", "my teacher says",
                       "not even a harmless fact such as their name", "my son is 7"):
            self.assertIn(phrase, extractor)
        assistant = (ROOT / "prompts" / "assistant.md").read_text(encoding="utf-8")
        for phrase in ("## If the person is a child", "age-appropriate", "Do not offer to remember anything",
                       "A parent or other adult talking about their child is a normal conversation"):
            self.assertIn(phrase, assistant)


if __name__ == "__main__":
    unittest.main()
