"""Milestone 5: the web server, the Memory page API and the sweep thread.

A real server on an ephemeral port (127.0.0.1, port 0), the fake provider, no network, no real .env.
"""

from __future__ import annotations

import http.client
import json
import re
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harmony_memory import chat, llm, server as server_mod  # noqa: E402
from harmony_memory.server import PAGE_PATH, SweepLoop, create_server  # noqa: E402
from harmony_memory.store import FactStore  # noqa: E402
from tests.test_milestone4 import EMPTY_EXTRACTION, T0, Clock, candidate, extraction, reply  # noqa: E402


class FakeModel:
    """The fake provider's responder: tells the chat assistant from the extractor by its system prompt."""

    def __init__(self) -> None:
        self.chat_prompts: list[str] = []
        self.chat_users: list[str] = []
        self.extract_users: list[str] = []
        self.extract_output = EMPTY_EXTRACTION
        self.chat_reply = reply("Hello!")
        self.lock = threading.Lock()

    def __call__(self, system: str, user: str) -> str:
        with self.lock:
            if "memory extraction component" in system:
                self.extract_users.append(user)
                out = self.extract_output
            else:
                self.chat_prompts.append(system)
                self.chat_users.append(user)
                out = self.chat_reply
        if isinstance(out, Exception):
            raise out
        return out


class ServerCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = str(Path(self._tmp.name) / "h.db")
        self.model = FakeModel()
        llm.set_fake_responder(self.model)
        self.addCleanup(llm.set_fake_responder, None)
        for patcher in (
            patch.dict("os.environ", {"HARMONY_LLM_PROVIDER": "fake", "HARMONY_IDLE_MINUTES": "", "HARMONY_MAX_EXTRACT_ATTEMPTS": ""}),
            patch.object(llm, "_load_dotenv_if_needed", return_value=None),
            patch.object(chat, "_sleep", lambda seconds: None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.clock = Clock()
        self.server = None

    # ---- the server

    def start(self, now_fn=None):
        self.server = create_server(self.db, "127.0.0.1", 0, now_fn=now_fn or self.clock)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()

        def stop() -> None:
            self.server.shutdown()
            self.server.server_close()
            thread.join(5)

        self.addCleanup(stop)
        self.port = self.server.server_address[1]
        return self.server

    def call(self, method, path, body=None, *, headers=None, raw=None, content_type="application/json"):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            hdrs = dict(headers or {})
            payload = raw
            if body is not None:
                payload = json.dumps(body).encode("utf-8")
            if payload is not None:
                hdrs.setdefault("Content-Type", content_type)
            conn.request(method, path, body=payload, headers=hdrs)
            res = conn.getresponse()
            data = res.read()
            ctype = res.getheader("Content-Type") or ""
            parsed = json.loads(data) if "json" in ctype else data
            return res.status, parsed, res
        finally:
            conn.close()

    def chat(self, user, message, conversation_id=None):
        body = {"user_id": user, "message": message}
        if conversation_id:
            body["conversation_id"] = conversation_id
        return self.call("POST", "/api/chat", body)

    def memories(self, user):
        status, data, _ = self.call("GET", f"/api/memories?user_id={user}")
        self.assertEqual(status, 200)
        return data["memories"]

    # ---- the database, read directly

    def add_fact(self, fid, user, text, *, topics=("misc",), scope="topical", expires_at=None,
                 sensitive="none", consent="none") -> None:
        with FactStore(self.db) as store, store.conn:
            store.conn.execute(
                "INSERT INTO facts (id, user_id, text, subject, key, scope, topics, sensitive, consent, origin, "
                "expires_at, source, created_at) VALUES (?, ?, ?, 'user', NULL, ?, ?, ?, ?, 'learned', ?, 'seed', ?)",
                (fid, user, text, scope, json.dumps(list(topics)), sensitive, consent, expires_at, T0),
            )

    def sql(self, query, *args):
        conn = sqlite3.connect(self.db)
        try:
            return conn.execute(query, args).fetchall()
        finally:
            conn.close()

    def conversation(self, cid):
        with FactStore(self.db) as store:
            return store.get_conversation(cid)


# ===========================================================================================
# chat, then list
# ===========================================================================================


class TestChatAndList(ServerCase):
    def test_chat_then_end_then_list(self) -> None:
        self.start()
        self.model.chat_reply = reply("Tea is lovely.")
        status, data, _ = self.chat("u1", "I like tea")
        self.assertEqual(status, 200)
        self.assertEqual(data["reply"], "Tea is lovely.")
        cid = data["conversation_id"]
        self.assertTrue(cid)
        self.assertTrue(data["started_new_conversation"])
        status, again, _ = self.chat("u1", "and green tea best", cid)
        self.assertEqual((status, again["conversation_id"], again["started_new_conversation"]), (200, cid, False))
        self.assertEqual(self.memories("u1"), [])  # learning happens at the end of the chat

        self.model.extract_output = extraction(candidate("Likes tea.", ["drinks"]))
        status, ended, _ = self.call("POST", "/api/end", {"user_id": "u1", "conversation_id": cid})
        self.assertEqual(status, 200)
        self.assertEqual((ended["status"], ended["added"], ended["dropped"]["sensitive"]), ("processed", 1, 0))
        listed = self.memories("u1")
        self.assertEqual([m["text"] for m in listed], ["Likes tea."])
        self.assertEqual((listed[0]["scope"], listed[0]["sensitive"], listed[0]["expired"]), ("topical", "none", False))
        self.assertTrue(listed[0]["id"].startswith("fact_"))
        self.assertEqual(self.memories("u2"), [])  # scoped to the user

    def test_the_next_chat_prompt_has_the_fact(self) -> None:
        self.start()
        self.add_fact("fact_1", "u1", "Likes tea.")
        self.chat("u1", "hello")
        self.assertIn("id=fact_1 [topical] Likes tea.", self.model.chat_prompts[-1])
        self.chat("u2", "hello")
        self.assertNotIn("Likes tea.", self.model.chat_prompts[-1])

    def test_expired_facts_are_listed_with_an_expired_flag_and_not_used_in_the_prompt(self) -> None:
        self.start()
        self.add_fact("fact_old", "u1", "Exam on 1 December.", expires_at="2026-12-01")
        self.add_fact("fact_new", "u1", "Trip on 20 December.", expires_at="2026-12-20")
        self.add_fact("fact_none", "u1", "Likes tea.")
        by_id = {m["id"]: m for m in self.memories("u1")}
        self.assertEqual([by_id[i]["expired"] for i in ("fact_old", "fact_new", "fact_none")], [True, False, False])
        self.assertEqual(by_id["fact_old"]["expires_at"], "2026-12-01")
        self.chat("u1", "hi")
        self.assertNotIn("Exam on 1 December.", self.model.chat_prompts[-1])
        self.assertIn("Trip on 20 December.", self.model.chat_prompts[-1])

    def test_a_new_conversation_starts_when_the_old_one_is_idle_or_not_the_users(self) -> None:
        self.start()
        _, first, _ = self.chat("u1", "hello")
        cid = first["conversation_id"]
        self.clock.advance(minutes=45)
        status, data, _ = self.chat("u1", "still there?", cid)
        self.assertEqual(status, 200)
        self.assertNotEqual(data["conversation_id"], cid)
        self.assertTrue(data["started_new_conversation"])
        self.assertTrue(self.conversation(cid)["ended"])  # left for the sweep
        status, other, _ = self.chat("u2", "hi", data["conversation_id"])  # someone else's id
        self.assertNotEqual(other["conversation_id"], data["conversation_id"])

    def test_a_model_failure_returns_the_category_and_the_conversation_and_stores_nothing(self) -> None:
        self.start()
        self.model.chat_reply = llm.MissingKeyError("x")
        status, data, _ = self.chat("u1", "hello SENTINEL")
        self.assertEqual((status, data["error"]), (503, "missing_key"))
        self.assertIn("API_KEY", data["message"])
        cid = data["conversation_id"]
        self.assertEqual(self.sql("SELECT COUNT(*) FROM messages WHERE conversation_id = ?", cid)[0][0], 0)
        self.model.chat_reply = reply("Back.")
        status, data, _ = self.chat("u1", "hello SENTINEL", cid)  # the same conversation, sent again
        self.assertEqual((status, data["conversation_id"]), (200, cid))
        rows = self.sql("SELECT role FROM messages WHERE conversation_id = ? ORDER BY seq", cid)
        self.assertEqual([r[0] for r in rows], ["user", "assistant"])

    def test_several_users_can_chat_at_the_same_time(self) -> None:
        self.start()
        results: dict[str, int] = {}

        def talk(user: str) -> None:
            status, data, _ = self.chat(user, f"hello from {user}")
            results[user] = status
            self.chat(user, "and again", data["conversation_id"])

        threads = [threading.Thread(target=talk, args=(f"u{i}",)) for i in range(1, 7)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
        self.assertEqual(results, {f"u{i}": 200 for i in range(1, 7)})
        self.assertEqual(self.sql("SELECT COUNT(*) FROM messages")[0][0], 24)

    def test_ending_someone_elses_or_an_unknown_conversation_is_refused(self) -> None:
        self.start()
        _, data, _ = self.chat("u1", "hello")
        status, body, _ = self.call("POST", "/api/end", {"user_id": "u2", "conversation_id": data["conversation_id"]})
        self.assertEqual((status, body["error"]), (404, "no_such_conversation"))
        status, body, _ = self.call("POST", "/api/end", {"user_id": "u1", "conversation_id": "conv_nope"})
        self.assertEqual(status, 404)
        self.assertEqual(self.model.extract_users, [])


# ===========================================================================================
# delete one, delete all
# ===========================================================================================


class TestDelete(ServerCase):
    def test_delete_one_removes_it_from_the_list_and_from_the_next_prompt(self) -> None:
        self.start()
        self.add_fact("fact_a", "u1", "Volunteers at the temple.", topics=("volunteering",))
        self.add_fact("fact_b", "u1", "Likes tea.", topics=("drinks",))
        self.chat("u1", "hello")
        self.assertIn("Volunteers at the temple.", self.model.chat_prompts[-1])

        status, data, _ = self.call("DELETE", "/api/memories/fact_a?user_id=u1")
        self.assertEqual((status, data), (200, {"deleted": "fact_a"}))
        self.assertEqual([m["id"] for m in self.memories("u1")], ["fact_b"])
        self.chat("u1", "hello again")
        self.assertNotIn("Volunteers at the temple.", self.model.chat_prompts[-1])
        self.assertIn("Likes tea.", self.model.chat_prompts[-1])
        self.assertEqual(self.sql("SELECT COUNT(*) FROM facts WHERE id = 'fact_a'")[0][0], 0)  # a real delete

        status, data, _ = self.call("DELETE", "/api/memories/fact_a?user_id=u1")
        self.assertEqual((status, data["error"]), (404, "no_such_fact"))

    def test_deleting_someone_elses_fact_is_refused_and_changes_nothing(self) -> None:
        self.start()
        self.add_fact("fact_theirs", "u2", "Theirs.")
        status, data, _ = self.call("DELETE", "/api/memories/fact_theirs?user_id=u1")
        self.assertEqual((status, data["error"]), (404, "no_such_fact"))
        self.assertEqual([m["id"] for m in self.memories("u2")], ["fact_theirs"])

    def test_delete_all_removes_the_users_facts_and_stored_messages_only(self) -> None:
        self.start()
        self.add_fact("fact_1", "u1", "One.")
        self.add_fact("fact_2", "u1", "Two.")
        self.add_fact("fact_3", "u2", "Not theirs.")
        _, mine, _ = self.chat("u1", "SENTINEL-MY-MESSAGE")
        _, theirs, _ = self.chat("u2", "SENTINEL-THEIR-MESSAGE")
        self.assertGreater(self.sql("SELECT COUNT(*) FROM messages")[0][0], 2)

        status, data, _ = self.call("DELETE", "/api/memories?user_id=u1")
        self.assertEqual((status, data["deleted"], data["messages_wiped"]), (200, 2, 2))
        self.assertEqual(self.memories("u1"), [])
        self.assertEqual(self.sql("SELECT COUNT(*) FROM facts WHERE user_id = 'u1'")[0][0], 0)
        self.assertEqual(
            self.sql("SELECT COUNT(*) FROM messages WHERE conversation_id = ?", mine["conversation_id"])[0][0], 0
        )
        self.assertEqual([m["id"] for m in self.memories("u2")], ["fact_3"])  # the other user is untouched
        self.assertEqual(
            self.sql("SELECT COUNT(*) FROM messages WHERE conversation_id = ?", theirs["conversation_id"])[0][0], 2
        )
        # the words are gone from the file, not only unlinked (secure_delete is on)
        self.assertNotIn(b"SENTINEL-MY-MESSAGE", Path(self.db).read_bytes())
        self.assertIn(b"SENTINEL-THEIR-MESSAGE", Path(self.db).read_bytes())

    def test_the_page_delete_records_topic_words_never_text_in_unprocessed_conversations(self) -> None:
        self.start()
        self.add_fact("fact_a", "u1", "Volunteers at the SENTINEL temple.", topics=("Volunteering", "weekend"))
        _, open_chat, _ = self.chat("u1", "hello")
        _, other_user, _ = self.chat("u2", "hello")
        done = self.chat("u1", "earlier chat")[1]["conversation_id"]
        self.call("POST", "/api/end", {"user_id": "u1", "conversation_id": done})  # processed: no longer needed

        self.call("DELETE", "/api/memories/fact_a?user_id=u1")
        self.assertEqual(self.conversation(open_chat["conversation_id"])["forgotten_topics"], ["volunteering", "weekend"])
        self.assertEqual(self.conversation(other_user["conversation_id"])["forgotten_topics"], [])
        self.assertEqual(self.conversation(done)["forgotten_topics"], [])
        raw = self.sql("SELECT forgotten_topics FROM conversations")
        self.assertNotIn("SENTINEL", json.dumps(raw))

    def test_a_chat_that_is_still_open_cannot_bring_a_deleted_fact_back(self) -> None:
        self.start()
        self.add_fact("fact_a", "u1", "Volunteers at the temple on Saturdays.", topics=("volunteering",))
        _, data, _ = self.chat("u1", "I volunteer on Saturdays")
        cid = data["conversation_id"]
        self.call("DELETE", "/api/memories/fact_a?user_id=u1")
        self.model.extract_output = extraction(
            candidate("Volunteers on Saturdays.", ["volunteering"]), candidate("Likes tea.", ["drinks"])
        )
        _, ended, _ = self.call("POST", "/api/end", {"user_id": "u1", "conversation_id": cid})
        self.assertEqual((ended["added"], ended["dropped"]["forget_overlap"]), (1, 1))
        self.assertEqual([m["text"] for m in self.memories("u1")], ["Likes tea."])

    def test_delete_all_records_the_topics_of_what_it_deleted_too(self) -> None:
        self.start()
        self.add_fact("fact_a", "u1", "Volunteers.", topics=("volunteering",))
        self.add_fact("fact_b", "u1", "Likes jazz.", topics=("music",))
        _, data, _ = self.chat("u1", "hello")
        self.call("DELETE", "/api/memories?user_id=u1")
        self.assertEqual(self.conversation(data["conversation_id"])["forgotten_topics"], ["music", "volunteering"])

    def test_the_delete_and_the_topic_record_are_one_transaction(self) -> None:
        self.start()
        self.add_fact("fact_a", "u1", "One.", topics=("a",))
        with patch.object(FactStore, "_record_forgotten_topics_for_user", side_effect=RuntimeError("boom")):
            status, data, _ = self.call("DELETE", "/api/memories/fact_a?user_id=u1")
        self.assertEqual((status, data["error"]), (500, "internal_error"))
        self.assertEqual([m["id"] for m in self.memories("u1")], ["fact_a"])  # rolled back as a whole

    def test_a_delete_through_the_page_and_a_chat_after_it_work_together(self) -> None:
        self.start()
        self.add_fact("fact_a", "u1", "Likes tea.", topics=("drinks",))
        _, data, _ = self.chat("u1", "hello")
        self.call("DELETE", "/api/memories?user_id=u1")
        status, data2, _ = self.chat("u1", "hello again", data["conversation_id"])  # the chat goes on
        self.assertEqual((status, data2["conversation_id"]), (200, data["conversation_id"]))
        self.assertNotIn("Likes tea.", self.model.chat_prompts[-1])


# ===========================================================================================
# the page and what it shows
# ===========================================================================================


class TestPage(ServerCase):
    def test_the_page_is_served_and_has_what_the_brief_asks_for(self) -> None:
        self.start()
        status, body, res = self.call("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", res.getheader("Content-Type"))
        text = body.decode("utf-8")
        for needle in (
            'name="viewport"', "u1", "u6", "New user", "there is no login", "Settings \u203A Memory",
            "/api/chat", "/api/end", "/api/memories", "Delete all", "expired", "Yes, delete all", 'id="confirm"',
        ):
            self.assertIn(needle, text)
        self.assertEqual(text, PAGE_PATH.read_text(encoding="utf-8"))

    def test_the_page_uses_textcontent_only_and_loads_nothing_from_outside(self) -> None:
        text = PAGE_PATH.read_text(encoding="utf-8")
        for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function", "srcdoc"):
            self.assertNotIn(banned, text)
        self.assertIsNone(re.search(r"https?://", text))  # no CDN, no external library, no tracker
        self.assertIsNone(re.search(r"<script[^>]+src=", text))
        self.assertIsNone(re.search(r"<link[^>]+href=", text))
        self.assertIn("textContent", text)
        self.assertGreater(text.count("textContent"), 10)

    def test_the_response_headers_lock_the_page_down(self) -> None:
        self.start()
        _, _, res = self.call("GET", "/")
        csp = res.getheader("Content-Security-Policy")
        self.assertIn("default-src 'none'", csp)
        self.assertIn("connect-src 'self'", csp)
        self.assertNotIn("http", csp)
        self.assertEqual(res.getheader("X-Content-Type-Options"), "nosniff")
        self.assertEqual(res.getheader("Cache-Control"), "no-store")

    def test_a_fact_with_html_comes_back_as_plain_text_in_json(self) -> None:
        self.start()
        evil = '<img src=x onerror="alert(1)"><script>alert(2)</script> & "quotes"'
        self.add_fact("fact_x", "u1", evil)
        status, data, res = self.call("GET", "/api/memories?user_id=u1")
        self.assertEqual(status, 200)
        self.assertIn("application/json", res.getheader("Content-Type"))
        self.assertEqual(res.getheader("X-Content-Type-Options"), "nosniff")
        self.assertEqual(data["memories"][0]["text"], evil)  # unchanged: the page shows it with textContent
        # and the page never turns a stored fact into markup
        self.assertNotIn("innerHTML", PAGE_PATH.read_text(encoding="utf-8"))

    @unittest.skipUnless(
        __import__("importlib").util.find_spec("playwright") is not None, "Playwright is not installed"
    )
    def test_in_a_real_browser_the_html_in_a_fact_is_shown_as_text(self) -> None:  # pragma: no cover
        from playwright.sync_api import sync_playwright

        self.start()
        evil = '<img src=x onerror="window.__pwned=1"><b>bold</b>'
        self.add_fact("fact_x", "u1", evil)
        with sync_playwright() as pw:
            try:
                browser = pw.chromium.launch()
            except Exception:
                self.skipTest("no browser available")
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{self.port}/")
            page.click("#tab-memory")
            page.wait_for_selector("#facts li")
            self.assertEqual(page.inner_text("#facts .fact-text"), evil)
            self.assertEqual(page.locator("#facts img, #facts b").count(), 0)
            self.assertIsNone(page.evaluate("window.__pwned"))
            browser.close()


# ===========================================================================================
# the server itself
# ===========================================================================================


class TestRequests(ServerCase):
    def test_bad_requests_are_refused_with_a_code_and_no_echo(self) -> None:
        self.start()
        cases = [
            ("POST", "/api/chat", {"user_id": "u1"}, 400, "empty_message"),
            ("POST", "/api/chat", {"user_id": "u 1!", "message": "hi"}, 400, "bad_user_id"),
            ("POST", "/api/chat", {"message": "hi"}, 400, "bad_user_id"),
            ("POST", "/api/chat", {"user_id": "u1", "message": "hi", "conversation_id": "../x"}, 400, "bad_conversation_id"),
            ("POST", "/api/chat", {"user_id": "u1", "message": "x" * 8001}, 413, "message_too_long"),
            ("POST", "/api/end", {"user_id": "u1"}, 400, "bad_conversation_id"),
            ("POST", "/api/nope", {}, 404, "not_found"),
            ("GET", "/api/memories", None, 400, "bad_user_id"),
            ("GET", "/api/memories?user_id=a&user_id=b", None, 400, "bad_user_id"),
            ("GET", "/nothing", None, 404, "not_found"),
            ("DELETE", "/api/memories", None, 400, "bad_user_id"),
            ("DELETE", "/api/memories/fact_1", None, 400, "bad_user_id"),
            ("DELETE", "/api/memories/a%20b?user_id=u1", None, 400, "bad_fact_id"),
            ("DELETE", "/api/memories/fact_1/x?user_id=u1", None, 404, "not_found"),
            ("PUT", "/api/memories", None, 405, "method_not_allowed"),
            ("OPTIONS", "/api/chat", None, 405, "method_not_allowed"),
        ]
        for method, path, body, status, code in cases:
            with self.subTest(method=method, path=path):
                got, data, _ = self.call(method, path, body)
                self.assertEqual((got, data["error"]), (status, code))

    def test_post_needs_json_and_a_sane_body(self) -> None:
        self.start()
        status, data, _ = self.call("POST", "/api/chat", raw=b'{"user_id":"u1","message":"hi"}', content_type="text/plain")
        self.assertEqual((status, data["error"]), (415, "json_required"))
        status, data, _ = self.call("POST", "/api/chat", raw=b"{not json")
        self.assertEqual((status, data["error"]), (400, "bad_json"))
        status, data, _ = self.call("POST", "/api/chat", raw=b"[1, 2]")
        self.assertEqual((status, data["error"]), (400, "bad_json"))
        status, data, _ = self.call("POST", "/api/chat", raw=b"x" * (server_mod.MAX_BODY_BYTES + 1))
        self.assertEqual((status, data["error"]), (413, "body_too_large"))
        self.assertEqual(self.model.chat_prompts, [])

    def test_a_loopback_server_refuses_other_host_names_and_other_origins(self) -> None:
        self.start()
        status, data, _ = self.call("GET", "/api/memories?user_id=u1", headers={"Host": "evil.example"})
        self.assertEqual((status, data["error"]), (403, "forbidden_host"))
        status, data, _ = self.call(
            "DELETE", "/api/memories?user_id=u1", headers={"Origin": "http://evil.example"}
        )
        self.assertEqual((status, data["error"]), (403, "forbidden_host"))
        status, _, _ = self.call("GET", "/api/memories?user_id=u1", headers={"Host": f"localhost:{self.port}"})
        self.assertEqual(status, 200)
        status, _, _ = self.call(
            "GET", "/api/memories?user_id=u1", headers={"Origin": f"http://127.0.0.1:{self.port}"}
        )
        self.assertEqual(status, 200)

    def test_it_listens_on_loopback_by_default(self) -> None:
        self.assertEqual(self.start().server_address[0], "127.0.0.1")
        import inspect
        self.assertEqual(inspect.signature(create_server).parameters["host"].default, "127.0.0.1")
        self.assertEqual(server_mod.DEFAULT_PORT, 8000)

    def test_no_message_reply_or_fact_text_reaches_the_logs(self) -> None:
        self.start()
        self.add_fact("fact_a", "u1", "SENTINEL-FACT-TEXT likes jazz.", topics=("music",))
        self.model.chat_reply = reply("SENTINEL-REPLY")
        self.model.extract_output = extraction(candidate("SENTINEL-NEW-FACT.", ["x"]))
        with self.assertLogs("harmony_memory", level="DEBUG") as logs:
            _, data, _ = self.chat("u1", "SENTINEL-USER-MESSAGE")
            self.call("GET", "/api/memories?user_id=u1")
            self.call("POST", "/api/end", {"user_id": "u1", "conversation_id": data["conversation_id"]})
            self.call("DELETE", "/api/memories/fact_a?user_id=u1")
            self.call("DELETE", "/api/memories?user_id=u1")
            self.call("POST", "/api/chat", raw=b"SENTINEL-BAD-BODY")
        text = "\n".join(logs.output)
        self.assertNotIn("SENTINEL", text)
        self.assertIn("http method=POST route=/api/chat user=- status=400", text)
        self.assertIn("route=/api/memories/<id> user=u1 status=200", text)
        self.assertIn("memory_deleted user=u1 fact=fact_a topics=1", text)
        self.assertRegex(text, r"memories_deleted_all user=u1 facts=\d+ messages=\d+")
        self.assertRegex(text, r"ms=\d+\.\d")

    def test_nothing_is_printed_to_stderr_by_the_request_logger(self) -> None:
        self.start()
        import io
        from contextlib import redirect_stderr

        buf = io.StringIO()
        with redirect_stderr(buf):
            self.call("GET", "/api/memories?user_id=SENTINEL-USER")
        self.assertEqual(buf.getvalue(), "")

    def test_a_connection_per_request(self) -> None:
        self.start()
        opened: list[sqlite3.Connection] = []
        real = sqlite3.connect

        class Tracked(sqlite3.Connection):
            closed = False

            def close(self) -> None:
                self.closed = True
                super().close()

        def tracking(path, *args, **kwargs):
            conn = real(path, *args, factory=Tracked, **kwargs)
            opened.append(conn)
            return conn

        with patch("harmony_memory.schema.sqlite3.connect", tracking):
            self.add_fact("fact_a", "u1", "One.")
            self.memories("u1")
            self.chat("u1", "hi")
            self.call("DELETE", "/api/memories/fact_a?user_id=u1")
            self.call("DELETE", "/api/memories?user_id=u1")
        self.assertGreaterEqual(len(opened), 5)
        self.assertTrue(all(c.closed for c in opened))
        with FactStore(self.db) as store:
            self.assertEqual(store.conn.execute("PRAGMA journal_mode").fetchone()[0].lower(), "delete")  # not WAL
            self.assertEqual(store.conn.execute("PRAGMA secure_delete").fetchone()[0], 1)


# ===========================================================================================
# the sweep thread
# ===========================================================================================


class TestSweepThread(ServerCase):
    def wait_for(self, condition, seconds=10.0) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if condition():
                return True
            time.sleep(0.05)
        return False

    def test_the_sweep_thread_extracts_an_idle_chat(self) -> None:
        self.start()
        _, data, _ = self.chat("u1", "I like tea")
        cid = data["conversation_id"]
        self.model.extract_output = extraction(candidate("Likes tea.", ["drinks"]))
        self.assertEqual(self.memories("u1"), [])

        later = Clock()
        later.advance(minutes=40)  # as the thread sees it, the chat has been idle for 40 minutes
        loop = SweepLoop(self.db, 0.1, now_fn=later)
        loop.start()
        self.addCleanup(loop.stop)
        self.assertTrue(self.wait_for(lambda: self.memories("u1") != []))
        self.assertEqual([m["text"] for m in self.memories("u1")], ["Likes tea."])
        self.assertEqual(self.sql("SELECT COUNT(*) FROM messages WHERE conversation_id = ?", cid)[0][0], 0)
        self.assertTrue(self.conversation(cid)["processed"])
        self.assertTrue(self.wait_for(lambda: loop.ticks >= 3))  # it keeps running
        self.assertEqual(len(self.model.extract_users), 1)  # and extracts the chat once

    def test_a_chat_that_is_not_idle_is_left_alone(self) -> None:
        self.start()
        self.chat("u1", "I like tea")
        loop = SweepLoop(self.db, 0.1, now_fn=self.clock)  # no time has passed
        loop.start()
        self.addCleanup(loop.stop)
        self.assertTrue(self.wait_for(lambda: loop.ticks >= 3))
        self.assertEqual((self.memories("u1"), self.model.extract_users), ([], []))

    def test_the_loop_survives_an_error_and_logs_only_the_type(self) -> None:
        loop = SweepLoop(self.db, 0.05)
        with patch.object(server_mod, "sweep", side_effect=RuntimeError("SENTINEL-TEXT")):
            with self.assertLogs("harmony_memory.server", level="INFO") as logs:
                loop.start()
                self.addCleanup(loop.stop)
                self.assertTrue(self.wait_for(lambda: loop.ticks >= 3))
        self.assertIn("sweep_tick_failed error_type=RuntimeError", "\n".join(logs.output))
        self.assertNotIn("SENTINEL", "\n".join(logs.output))

    def test_the_interval_is_60_seconds_and_main_wires_the_thread(self) -> None:
        self.assertEqual(server_mod.SWEEP_INTERVAL_SECONDS, 60.0)
        started: list[SweepLoop] = []
        real_start, real_stop = SweepLoop.start, SweepLoop.stop

        def fake_start(loop):
            started.append(loop)

        with patch.object(SweepLoop, "start", fake_start), patch.object(
            SweepLoop, "stop", lambda loop: started.append("stopped")
        ), patch.object(server_mod.HarmonyServer, "serve_forever", side_effect=KeyboardInterrupt):
            code = server_mod.main(["--port", "0", "--db", self.db])
        self.assertEqual(code, 0)
        self.assertEqual(started[0].interval, 60.0)
        self.assertEqual(started[0].db_path, self.db)
        self.assertEqual(started[1], "stopped")

    def test_main_has_help_and_the_module_runs_with_python_dash_m(self) -> None:
        import subprocess

        done = subprocess.run(
            [sys.executable, "-m", "harmony_memory.server", "--help"], cwd=ROOT, capture_output=True, text=True,
            env={"PATH": "/usr/bin:/bin"},
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("python -m harmony_memory.server", done.stdout)
        self.assertIn("127.0.0.1", done.stdout)


if __name__ == "__main__":
    unittest.main()
