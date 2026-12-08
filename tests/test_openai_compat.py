"""openai_compat provider: any OpenAI-compatible server through the openai library.

No network and no real openai package: a fake `openai` module is put in sys.modules, with the
same error classes the library uses. Nothing here reads the user's real .env.
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from harmony_memory import llm, problems

KEY = "sk-SENTINEL-KEY-12345"
BASE_URL = "https://alice:s3cretpw@llm.example.test/v1?token=tok-SENTINEL-999"
SECRETS = ("sk-SENTINEL-KEY-12345", "alice", "s3cretpw", "tok-SENTINEL-999", "llm.example.test")

TPM_BODY = {
    "message": (
        "Rate limit reached for model `m` on tokens per minute (TPM): Limit 8000, Used 6409, "
        "Requested 3195. Please try again in 12.03s. Need more tokens? Visit https://example.test"
    ),
    "type": "tokens",
}


class APIError(Exception):
    pass


class APIConnectionError(APIError):
    def __init__(self, message="Connection error."):
        super().__init__(message)


class APITimeoutError(APIConnectionError):
    def __init__(self):
        super().__init__("Request timed out.")


class APIStatusError(APIError):
    def __init__(self, message, *, response, body):
        super().__init__(message)
        self.status_code = response.status_code
        self.response = response
        self.body = body


def status_error(code, *, headers=None, body=None, message=None):
    """An error answer like the library raises: the text holds the body, .body is the parsed error."""
    response = SimpleNamespace(status_code=code, headers=headers or {})
    return APIStatusError(message or f"Error code: {code} - {body}", response=response, body=body)


def make_fake_openai(script):
    """A stand-in for the openai package. script: one item per chat request, in order: an
    Exception is raised, anything else is returned as the message content."""
    mod = types.ModuleType("openai")
    mod.clients = []  # keyword arguments of every OpenAI(...) construction
    mod.calls = []  # keyword arguments of every chat.completions.create(...)

    class _Completions:
        def create(self, **kwargs):
            mod.calls.append(kwargs)
            item = script[len(mod.calls) - 1]
            if isinstance(item, Exception):
                raise item
            message = SimpleNamespace(content=item)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    class OpenAI:
        def __init__(self, **kwargs):
            mod.clients.append(kwargs)
            self.chat = SimpleNamespace(completions=_Completions())

    mod.APIError, mod.APIConnectionError, mod.APITimeoutError = APIError, APIConnectionError, APITimeoutError
    mod.APIStatusError, mod.OpenAI = APIStatusError, OpenAI
    return mod


BASE_ENV = {
    "HARMONY_LLM_PROVIDER": "openai_compat",
    "HARMONY_OPENAI_API_KEY": KEY,
    "HARMONY_OPENAI_BASE_URL": BASE_URL,
    "HARMONY_MODEL": "my-model",
    "HARMONY_FALLBACK_PROVIDER": "",
    "HARMONY_FALLBACK_MODEL": "",
    "HARMONY_REQUEST_TIMEOUT": "",
    "HARMONY_MAX_RPM": "",
    "GEMINI_API_KEY": "",
    "GROQ_API_KEY": "",
}


class TestOpenAICompat(unittest.TestCase):
    def setUp(self) -> None:
        llm.set_fake_responder(None)
        llm._last_request_at.clear()
        self.addCleanup(llm._last_request_at.clear)
        self.real_dotenv_loader = llm._load_dotenv_if_needed
        patcher = patch.object(llm, "_load_dotenv_if_needed", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    @contextlib.contextmanager
    def session(self, script=(), *, env=None, gemini=None):
        """Run complete() against the fake openai module. Yields a namespace with the module, the
        waits, and the fake clock; gemini, if given, scripts the Gemini caller (for a fallback test)."""
        mod = make_fake_openai(list(script))
        now = [1000.0]
        sleeps: list[float] = []

        def fake_sleep(seconds):
            sleeps.append(seconds)
            now[0] += seconds

        environ = {**BASE_ENV, **(env or {})}
        gemini_calls: list[float] = []

        def fake_gemini(system, user, *, model_override=None, timeout=None):
            gemini_calls.append(timeout)
            item = gemini[len(gemini_calls) - 1]
            if isinstance(item, Exception):
                raise item
            return item

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {"openai": mod}))
            stack.enter_context(patch.dict(os.environ, environ, clear=False))
            stack.enter_context(patch.object(llm, "_sleep_fn", side_effect=fake_sleep))
            stack.enter_context(patch.object(llm, "_clock", side_effect=lambda: now[0]))
            if gemini is not None:
                stack.enter_context(patch.object(llm, "_call_gemini", side_effect=fake_gemini))
            yield SimpleNamespace(mod=mod, sleeps=sleeps, now=now, gemini_calls=gemini_calls)

    def run_complete(self, script=(), **kwargs):
        """(result, error, ns, log_text) for one complete() call."""
        with self.session(script, **kwargs) as ns:
            with self.assertLogs("harmony_memory.llm", level="DEBUG") as captured:
                try:
                    result, error = llm.complete("SYS PROMPT", "USER TEXT"), None
                except Exception as exc:  # noqa: BLE001
                    result, error = None, exc
                llm.logger.info("end of run")  # assertLogs needs at least one record
        return result, error, ns, "\n".join(captured.output)

    def assert_no_secrets(self, *texts: str) -> None:
        for text in texts:
            for secret in SECRETS:
                self.assertNotIn(secret, text)

    # ---- the request ---------------------------------------------------------------------------

    def test_openai_compat_is_a_known_provider(self) -> None:
        self.assertIn("openai_compat", llm.PROVIDERS)

    def test_main_provider_request_shape(self) -> None:
        result, error, ns, _ = self.run_complete(['{"a": 1}'])
        self.assertIsNone(error)
        self.assertEqual(result, '{"a": 1}')
        self.assertEqual(
            ns.mod.clients,
            [{"api_key": KEY, "base_url": BASE_URL, "timeout": 20.0, "max_retries": 0}],
        )
        self.assertEqual(
            ns.mod.calls,
            [
                {
                    "model": "my-model",
                    "messages": [
                        {"role": "system", "content": "SYS PROMPT"},
                        {"role": "user", "content": "USER TEXT"},
                    ],
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                }
            ],
        )
        self.assertEqual(ns.sleeps, [])

    def test_model_label_names_provider_and_model_never_the_url_or_key(self) -> None:
        with self.session():
            label = llm.main_model_label()
        self.assertEqual(label, "openai_compat:my-model")
        self.assert_no_secrets(label)

    def test_request_timeout_setting_applies_with_a_floor_of_ten_seconds(self) -> None:
        for setting, expected in (("25", 25.0), ("5", 10.0), ("", 20.0)):
            with self.subTest(setting=setting):
                _, _, ns, _ = self.run_complete(["ok"], env={"HARMONY_REQUEST_TIMEOUT": setting})
                self.assertEqual(ns.mod.clients[0]["timeout"], expected)
                self.assertEqual(ns.mod.clients[0]["max_retries"], 0)  # complete() is the only retry layer

    def test_an_answer_without_text_is_an_empty_string(self) -> None:
        for content in (None, 12, []):  # e.g. a refusal or a tool call: no usable text
            with self.subTest(content=content):
                result, error, _, _ = self.run_complete([content])
                self.assertEqual((result, error), ("", None))

    def test_unusable_response_shape_is_a_plain_error(self) -> None:
        mod = make_fake_openai([])

        class Broken:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: SimpleNamespace(choices=[])))

        mod.OpenAI = Broken
        with patch.dict(sys.modules, {"openai": mod}), patch.dict(os.environ, BASE_ENV, clear=False):
            with self.assertRaises(RuntimeError) as ctx:
                llm.complete("s", "u")
        self.assertIn("Unexpected response shape", str(ctx.exception))
        self.assert_no_secrets(str(ctx.exception))

    def test_package_not_installed_says_what_to_do(self) -> None:
        with patch.dict(sys.modules, {"openai": None}), patch.dict(os.environ, BASE_ENV, clear=False):
            with self.assertRaises(RuntimeError) as ctx:
                llm.complete("s", "u")
        self.assertIn("pip install openai", str(ctx.exception))
        self.assert_no_secrets(str(ctx.exception))

    # ---- main or fallback ----------------------------------------------------------------------

    def test_works_as_the_fallback_with_its_own_model_and_credentials(self) -> None:
        gemini_down = RuntimeError("503 UNAVAILABLE")
        env = {
            "HARMONY_LLM_PROVIDER": "gemini",
            "HARMONY_MODEL": "gemini-x",  # the main provider's model, never sent to the fallback
            "HARMONY_FALLBACK_PROVIDER": "openai_compat",
            "HARMONY_FALLBACK_MODEL": "fb-model",
        }
        result, error, ns, logs = self.run_complete(["from fallback"], env=env, gemini=[gemini_down, gemini_down])
        self.assertEqual((result, error), ("from fallback", None))
        self.assertEqual(len(ns.gemini_calls), 2)
        self.assertEqual([c["model"] for c in ns.mod.calls], ["fb-model"])
        self.assertEqual(ns.sleeps, [2.0])  # the normal wait between the two Gemini tries only
        self.assertIn("provider=openai_compat model=fb-model", logs)
        self.assert_no_secrets(logs)

    def test_main_openai_compat_falls_back_to_another_provider(self) -> None:
        down = self.fake_status(503)
        env = {"HARMONY_FALLBACK_PROVIDER": "gemini"}  # the fallback model defaults to Gemini's own
        result, error, ns, _ = self.run_complete([down, down], env=env, gemini=["gemini answer"])
        self.assertEqual((result, error), ("gemini answer", None))
        self.assertEqual(len(ns.mod.calls), 2)

    def test_a_second_openai_compat_model_can_be_the_fallback(self) -> None:
        down = self.fake_status(503)
        result, _, ns, _ = self.run_complete([down, down, "ok"], env={"HARMONY_FALLBACK_MODEL": "fb-model"})
        self.assertEqual(result, "ok")
        self.assertEqual([c["model"] for c in ns.mod.calls], ["my-model", "my-model", "fb-model"])

    def test_a_model_must_be_named_and_nothing_is_sent_without_one(self) -> None:
        _, error, ns, _ = self.run_complete(["never"], env={"HARMONY_MODEL": ""})
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("HARMONY_MODEL", str(error))
        self.assertEqual(ns.mod.calls, [])
        env = {"HARMONY_LLM_PROVIDER": "gemini", "HARMONY_FALLBACK_PROVIDER": "openai_compat"}
        _, error, ns, _ = self.run_complete([], env=env, gemini=["never"])
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("HARMONY_FALLBACK_MODEL", str(error))
        self.assertEqual(ns.gemini_calls, [])

    def test_the_model_label_check_fails_early_when_no_model_is_named(self) -> None:
        # replay.py and extract_one.py call this before any request and print "Model not configured".
        with self.session(env={"HARMONY_MODEL": ""}):
            with self.assertRaises(RuntimeError) as ctx:
                llm.main_model_label()
        self.assertIn("HARMONY_MODEL", str(ctx.exception))
        self.assertIn("no default model", str(ctx.exception))

    def test_settings_come_from_dotenv_and_the_environment_wins(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / ".env").write_text(
                f"HARMONY_OPENAI_API_KEY={KEY}\n"
                "HARMONY_OPENAI_BASE_URL=https://from-dotenv.example.test/v1\n"
                "HARMONY_MODEL=dotenv-model\n",
                encoding="utf-8",
            )
            blank = {"HARMONY_OPENAI_API_KEY": "", "HARMONY_OPENAI_BASE_URL": "", "HARMONY_MODEL": ""}
            with patch.object(llm, "__file__", str(Path(tmpdir) / "pkg" / "llm.py")):
                with patch.object(llm, "_load_dotenv_if_needed", self.real_dotenv_loader):
                    _, _, ns, _ = self.run_complete(["ok"], env=blank)
                    self.assertEqual(ns.mod.clients[0]["base_url"], "https://from-dotenv.example.test/v1")
                    self.assertEqual(ns.mod.clients[0]["api_key"], KEY)
                    self.assertEqual(ns.mod.calls[0]["model"], "dotenv-model")
                    env = {**blank, "HARMONY_OPENAI_BASE_URL": "https://from-env.example.test/v1"}
                    _, _, ns, _ = self.run_complete(["ok"], env=env)
                    self.assertEqual(ns.mod.clients[0]["base_url"], "https://from-env.example.test/v1")
                    self.assertEqual(ns.mod.clients[0]["api_key"], KEY)  # still from .env

    # ---- error categories ----------------------------------------------------------------------

    def fake_status(self, code, **kwargs):
        return status_error(code, **kwargs)

    def test_missing_key_or_base_url_is_missing_key_and_nothing_is_sent(self) -> None:
        cases = (
            ({"HARMONY_OPENAI_API_KEY": ""}, "HARMONY_OPENAI_API_KEY", "is"),
            ({"HARMONY_OPENAI_BASE_URL": ""}, "HARMONY_OPENAI_BASE_URL", "is"),
            ({"HARMONY_OPENAI_API_KEY": "", "HARMONY_OPENAI_BASE_URL": ""},
             "HARMONY_OPENAI_API_KEY and HARMONY_OPENAI_BASE_URL", "are"),
        )
        for env, names, verb in cases:
            with self.subTest(env=sorted(k for k, v in env.items() if not v)):
                _, error, ns, logs = self.run_complete(["never"], env=env)
                self.assertIsInstance(error, llm.MissingKeyError)
                self.assertEqual(error.variables, names)
                self.assertEqual(str(error), f"{names} {verb} not set. Add it to .env or the environment; see the README.")
                self.assertEqual((ns.mod.clients, ns.mod.calls, ns.sleeps), ([], [], []))
                category, cause = llm.classify_failure(error)
                self.assertEqual(category, "missing_key")
                self.assertEqual(problems.explain(category, cause), str(error))
                self.assert_no_secrets(str(error), logs)

    def test_the_agreed_missing_key_text_is_unchanged_for_gemini_and_groq(self) -> None:
        self.assertEqual(
            problems.explain("missing_key"),
            "GROQ_API_KEY (or GEMINI_API_KEY) is not set. Add it to .env or the environment; see the README.",
        )
        self.assertEqual(llm.classify_failure(llm.MissingKeyError(problems.MISSING_KEY_MESSAGE)), ("missing_key", ""))

    def test_401_and_403_are_key_rejected_with_no_retry_and_no_secret(self) -> None:
        for code in (401, 403):
            with self.subTest(code=code):
                body = {"message": f"Incorrect API key provided: {KEY}", "type": "invalid_request_error"}
                err = self.fake_status(code, body=body, message=f"Error code: {code} - {KEY} {BASE_URL}")
                _, error, ns, logs = self.run_complete([err, "never"])
                self.assertIsInstance(error, llm.KeyRejectedError)
                self.assertEqual(len(ns.mod.calls), 1)
                self.assertEqual(ns.sleeps, [])
                category, cause = llm.classify_failure(error)
                self.assertEqual((category, cause), ("key_rejected", f"openai_compat: HTTP {code}"))
                text = problems.explain(category, cause)
                self.assertIn("openai_compat", text)
                self.assertIn("retrying won't help", text)
                self.assert_no_secrets(str(error), text, logs)
                self.assertIn("llm_key_rejected provider=openai_compat", logs)

    def test_429_waits_the_retry_after_header_plus_one_second(self) -> None:
        err = self.fake_status(429, headers={"retry-after": "7"}, body={"message": "slow down", "type": "rate"})
        result, _, ns, _ = self.run_complete([err, "ok"])
        self.assertEqual(result, "ok")
        self.assertEqual(ns.sleeps, [8.0])
        ms = self.fake_status(429, headers={"retry-after-ms": "9000"}, body={"message": "x"})
        _, _, ns, _ = self.run_complete([ms, "ok"])
        self.assertEqual(ns.sleeps, [10.0])

    def test_429_wait_comes_from_the_message_and_defaults_to_thirty_seconds(self) -> None:
        cases = (
            ({"message": "Please try again in 12.03s."}, 13.03),
            ({"message": "Please try again in 120ms."}, 5.0),  # floor
            ({"message": "Please try again in 2m30s."}, 65.0),  # cap
            ({"message": "Too many requests"}, 30.0),  # no number
            (None, 30.0),
        )
        for body, expected in cases:
            with self.subTest(body=body):
                err = self.fake_status(429, body=body)
                _, _, ns, _ = self.run_complete([err, "ok"])
                self.assertEqual([round(x, 2) for x in ns.sleeps], [expected])

    def test_429_numbers_are_logged_as_integers_and_the_message_never(self) -> None:
        err = self.fake_status(429, body={"error": TPM_BODY}, message=f"Error code: 429 - {TPM_BODY} {KEY}")
        result, _, _, logs = self.run_complete([err, "ok"])
        self.assertEqual(result, "ok")
        self.assertIn("kind=TPM limit=8000 used=6409 requested=3195", logs)
        self.assertIn("wait=13.0", logs)
        self.assertNotIn("Need more tokens", logs)
        self.assertNotIn("Rate limit reached", logs)
        self.assert_no_secrets(logs)

    def test_429_request_larger_than_the_limit_goes_to_the_fallback_without_waiting(self) -> None:
        big = {"message": "on tokens per minute (TPM): Limit 8000, Used 0, Requested 9000. Please try again in 5s."}
        err = self.fake_status(429, body=big)
        env = {"HARMONY_FALLBACK_MODEL": "fb-model"}
        result, _, ns, logs = self.run_complete([err, "from fallback"], env=env)
        self.assertEqual(result, "from fallback")
        self.assertEqual(ns.sleeps, [])
        self.assertEqual([c["model"] for c in ns.mod.calls], ["my-model", "fb-model"])
        self.assertIn("llm_request_too_large", logs)

    def test_429_every_time_ends_as_rate_limited(self) -> None:
        err = self.fake_status(429, body={"message": "Please try again in 3s."})
        _, error, ns, _ = self.run_complete([err, err])
        self.assertIsInstance(error, llm.TransientLLMError)
        self.assertEqual(error.category, "rate_limited")
        self.assertEqual(len(ns.mod.calls), 2)

    def test_5xx_is_retried_after_two_seconds_and_400_is_not(self) -> None:
        for code in (500, 503, 504):
            with self.subTest(code=code):
                _, error, ns, _ = self.run_complete([self.fake_status(code, body={}), "ok"])
                self.assertIsNone(error)
                self.assertEqual((len(ns.mod.calls), ns.sleeps), (2, [2.0]))
        _, error, ns, _ = self.run_complete([self.fake_status(400, body={}), "never"])
        self.assertEqual(len(ns.mod.calls), 1)
        self.assertEqual(llm.classify_failure(error)[0], "provider_rejected_request")

    def test_5xx_every_time_is_provider_unavailable(self) -> None:
        err = self.fake_status(503, body={})
        _, error, _, _ = self.run_complete([err, err])
        self.assertIsInstance(error, llm.TransientLLMError)
        self.assertEqual(error.category, "provider_unavailable")
        self.assertIn("openai_compat:my-model", error.cause)

    def test_timeouts_are_retried_then_reported_as_timeout(self) -> None:
        def timeout():
            return APITimeoutError()

        result, _, ns, _ = self.run_complete([timeout(), "ok"])
        self.assertEqual((result, ns.sleeps), ("ok", [2.0]))
        _, error, _, _ = self.run_complete([timeout(), timeout()])
        self.assertIsInstance(error, llm.TransientLLMError)
        self.assertEqual(error.category, "timeout")

    def test_connection_error_is_raised_at_once_with_the_reason_but_no_secret(self) -> None:
        conn = APIConnectionError()
        conn.__cause__ = OSError(f"[Errno 61] Connection refused to {BASE_URL} using {KEY}")
        _, error, ns, logs = self.run_complete([conn, "never"])
        self.assertIsInstance(error, ConnectionError)
        self.assertIn("Connection refused", str(error))
        self.assertEqual(len(ns.mod.calls), 1)
        self.assert_no_secrets(str(error), logs)

    def test_pacing_applies_like_the_other_providers(self) -> None:
        with self.session(["a", "b"], env={"HARMONY_MAX_RPM": "30"}) as ns:  # 2 s between request starts
            self.assertEqual(llm.complete("s", "u"), "a")
            self.assertEqual(llm.complete("s", "u"), "b")
            self.assertEqual(ns.sleeps, [2.0])

    # ---- secrets -------------------------------------------------------------------------------

    def test_scrubbing_removes_the_key_and_the_base_url_credentials(self) -> None:
        text = f"failed {BASE_URL}/chat/completions with {KEY}; also https://bob:pw1234@other.test/x and key=abc12345"
        with patch.dict(os.environ, BASE_ENV, clear=False):
            scrubbed = llm._scrub_error_text(RuntimeError(text))
        for secret in ("sk-SENTINEL-KEY-12345", "alice", "s3cretpw", "tok-SENTINEL-999", "bob", "pw1234", "abc12345"):
            self.assertNotIn(secret, scrubbed)

    def test_an_unexpected_error_is_logged_scrubbed(self) -> None:
        weird = ValueError(f"bad value in {BASE_URL} with {KEY}")
        _, error, _, logs = self.run_complete([weird])
        self.assertIs(error, weird)  # not transient: raised at once, as for the other providers
        self.assert_no_secrets(logs)
        self.assertIn("llm_call provider=openai_compat model=my-model", logs)


if __name__ == "__main__":
    unittest.main()
