"""A small web server for the chat and the Memory page. Standard library only.

    python -m harmony_memory.server --port 8000        (listens on 127.0.0.1 unless --host says otherwise)

API (JSON):
    POST   /api/chat                 {user_id, message, conversation_id?}  -> {reply, conversation_id, ...}
    POST   /api/end                  {user_id, conversation_id}            -> what was saved and dropped (counts)
    GET    /api/memories?user_id=    -> every stored fact, expired ones too, with an "expired" flag
    DELETE /api/memories/<id>?user_id=   delete one fact at once
    DELETE /api/memories?user_id=        delete all of the user's facts and stored messages
    GET    /                         the page (harmony_memory/static/index.html)

There is no login: the user id in the request is trusted. This is a demo. Every request opens its own
database connection and closes it (threads never share one). A background thread runs the sweep
every 60 seconds so idle chats get extracted. Nothing here logs message text, reply text or fact
text: only ids, counts, status codes and timings.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urlsplit

from .chat import ChatError, chat_turn
from .lifecycle import (
    ConversationClosed,
    ExtractionResult,
    default_db_path,
    end_conversation,
    start_conversation,
    utc_now_iso,
)
from .schema import init_db
from .store import FactStore, is_expired
from .sweep import sweep

logger = logging.getLogger("harmony_memory.server")

PAGE_PATH = Path(__file__).resolve().parent / "static" / "index.html"
DEFAULT_PORT = 8000
SWEEP_INTERVAL_SECONDS = 60.0
MAX_BODY_BYTES = 64 * 1024
MAX_MESSAGE_CHARS = 8000
_USER_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,40}")
_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,80}")

_SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    # The page is one file with its own script and style and talks only to this server.
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
}


class ApiError(Exception):
    """A request that cannot be served: the status and a short code, never any user text."""

    def __init__(self, status: int, code: str, **extra: Any) -> None:
        super().__init__(code)
        self.status = status
        self.code = code
        self.extra = extra


class App:
    """What the handlers share. Holds no connection: each request opens its own."""

    def __init__(
        self,
        db_path: str,
        *,
        complete: Optional[Callable[[str, str], str]] = None,
        now_fn: Optional[Callable[[], str]] = None,
    ) -> None:
        self.db_path = db_path
        self.complete = complete
        self.now_fn = now_fn or utc_now_iso

    # ---- helpers

    def now(self) -> str:
        return self.now_fn()

    @staticmethod
    def user_id(value: Any) -> str:
        if not isinstance(value, str) or not _USER_ID_RE.fullmatch(value):
            raise ApiError(400, "bad_user_id")
        return value

    # ---- chat

    def chat(self, body: dict[str, Any]) -> dict[str, Any]:
        user_id = self.user_id(body.get("user_id"))
        message = body.get("message")
        if not isinstance(message, str) or not message.strip():
            raise ApiError(400, "empty_message")
        if len(message) > MAX_MESSAGE_CHARS:
            raise ApiError(413, "message_too_long")
        conversation_id = body.get("conversation_id")
        if conversation_id in (None, ""):
            conversation_id = None
        elif not isinstance(conversation_id, str) or not _ID_RE.fullmatch(conversation_id):
            raise ApiError(400, "bad_conversation_id")

        started_new = conversation_id is None
        if conversation_id is None:
            conversation_id = start_conversation(self.db_path, user_id, now_fn=self.now_fn)
        try:
            try:
                turn = chat_turn(
                    self.db_path, user_id, conversation_id, message, complete=self.complete, now_fn=self.now_fn
                )
            except ConversationClosed:
                # Ended, idle too long, extracted already, or not this user's: carry on in a new chat.
                conversation_id = start_conversation(self.db_path, user_id, now_fn=self.now_fn)
                started_new = True
                turn = chat_turn(
                    self.db_path, user_id, conversation_id, message, complete=self.complete, now_fn=self.now_fn
                )
        except ChatError as exc:
            status = 503 if exc.category in ("missing_key", "key_rejected") else 502
            raise ApiError(
                status, exc.category, message=exc.explanation, conversation_id=conversation_id
            ) from None
        return {
            "reply": turn.reply,
            "conversation_id": conversation_id,
            "started_new_conversation": started_new,
            "flagged_other_speaker": turn.flagged,
        }

    def end(self, body: dict[str, Any]) -> dict[str, Any]:
        user_id = self.user_id(body.get("user_id"))
        conversation_id = body.get("conversation_id")
        if not isinstance(conversation_id, str) or not _ID_RE.fullmatch(conversation_id):
            raise ApiError(400, "bad_conversation_id")
        with FactStore(self.db_path) as store:
            row = store.get_conversation(conversation_id)
        if row is None or row["user_id"] != user_id:
            raise ApiError(404, "no_such_conversation")
        result = end_conversation(self.db_path, conversation_id, complete=self.complete, now_fn=self.now_fn)
        return _result_json(result)

    # ---- memories

    def list_memories(self, user_id: str) -> dict[str, Any]:
        now = self.now()
        with FactStore(self.db_path) as store:
            facts = store.get_all_facts(user_id)
        return {
            "user_id": user_id,
            "memories": [
                {
                    "id": f.id,
                    "text": f.text,
                    "scope": f.scope,
                    "sensitive": f.sensitive,
                    "expires_at": f.expires_at,
                    "expired": is_expired(f.expires_at, now),
                }
                for f in facts
            ],
        }

    def delete_memory(self, user_id: str, fact_id: str) -> dict[str, Any]:
        with FactStore(self.db_path) as store:
            fact = store.forget_fact_everywhere(user_id, fact_id)
        if fact is None:
            raise ApiError(404, "no_such_fact")
        logger.info("memory_deleted user=%s fact=%s topics=%d", user_id, fact_id, len(fact.topics))
        return {"deleted": fact_id}

    def delete_all_memories(self, user_id: str) -> dict[str, Any]:
        with FactStore(self.db_path) as store:
            facts, messages = store.delete_everything_for_user(user_id)
        logger.info("memories_deleted_all user=%s facts=%d messages=%d", user_id, facts, messages)
        return {"deleted": facts, "messages_wiped": messages}


def _result_json(result: ExtractionResult) -> dict[str, Any]:
    """Counts and category names only."""
    return {
        "status": result.status,
        "reason": result.reason,
        "added": result.added,
        "replaced": result.replaced,
        "deleted": result.deleted,
        "dropped": {
            "invalid": result.dropped_invalid,
            "duplicate": result.dropped_duplicate,
            "over_cap": result.dropped_over_cap,
            "forget_overlap": result.dropped_forget_overlap,
            "sensitive": result.dropped_sensitive,
            "sensitive_by_category": dict(result.dropped_sensitive_by_category),
        },
    }


# ---- HTTP ---------------------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    server_version = "HarmonyMemory/0.1"
    sys_version = ""
    timeout = 30  # a client that stops sending does not hold a thread for ever

    @property
    def app(self) -> App:
        return self.server.app  # type: ignore[attr-defined]

    # The default logger prints the request line to stderr. Ours logs one line per request: method,
    # route (ids only), status and time. Never a body, a message or a fact.
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def log_error(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def _route(self) -> tuple[str, dict[str, list[str]]]:
        parts = urlsplit(self.path)
        return parts.path, parse_qs(parts.query)

    # ---- plumbing

    def _send(self, status: int, payload: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        for name, value in _SECURITY_HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)
        self._status = status

    def _json(self, status: int, data: Any) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _host_ok(self) -> bool:
        """A server on the loopback address answers only requests that name it: a web page on
        another site cannot reach it through a rebinding trick or a cross-site request."""
        if not self.server.loopback_only:  # type: ignore[attr-defined]
            return True
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        if host not in ("127.0.0.1", "localhost", "::1"):
            return False
        origin = self.headers.get("Origin")
        if origin:
            origin_host = urlsplit(origin).hostname or ""
            return origin_host.lower() in ("127.0.0.1", "localhost", "::1")
        return True

    def _body(self) -> dict[str, Any]:
        if not (self.headers.get("Content-Type") or "").lower().startswith("application/json"):
            raise ApiError(415, "json_required")
        try:
            length = int(self.headers.get("Content-Length") or "")
        except ValueError:
            raise ApiError(411, "length_required") from None
        if length < 0 or length > MAX_BODY_BYTES:
            raise ApiError(413, "body_too_large")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ApiError(400, "bad_json") from None
        if not isinstance(data, dict):
            raise ApiError(400, "bad_json")
        return data

    def _query_user(self, query: dict[str, list[str]]) -> str:
        values = query.get("user_id") or []
        return self.app.user_id(values[0] if len(values) == 1 else None)

    def _dispatch(self, handler: Callable[[str, dict[str, list[str]]], tuple[int, Any]]) -> None:
        started = time.perf_counter()
        self._status = 500
        route = "-"
        user = "-"
        try:
            if not self._host_ok():
                raise ApiError(403, "forbidden_host")
            path, query = self._route()
            route = re.sub(r"^(/api/memories/)[^/]+$", r"\1<id>", path)
            given = (query.get("user_id") or [""])[0]
            user = given if _USER_ID_RE.fullmatch(given) else "-"
            status, data = handler(path, query)
            if isinstance(data, bytes):
                self._send(status, data, "text/html; charset=utf-8")
            else:
                self._json(status, data)
        except ApiError as exc:
            self._json(exc.status, {"error": exc.code, **exc.extra})
        except Exception as exc:  # noqa: BLE001 - never echo the cause: it could hold text
            logger.error("request_failed method=%s route=%s error_type=%s", self.command, route, type(exc).__name__)
            try:
                self._json(500, {"error": "internal_error"})
            except Exception:  # noqa: BLE001 - the client has gone
                pass
        finally:
            logger.info(
                "http method=%s route=%s user=%s status=%s ms=%.1f",
                self.command, route, user, self._status, (time.perf_counter() - started) * 1000.0,
            )

    # ---- methods

    def do_GET(self) -> None:  # noqa: N802
        def handle(path: str, query: dict[str, list[str]]) -> tuple[int, Any]:
            if path in ("/", "/index.html"):
                return 200, PAGE_PATH.read_bytes()
            if path == "/api/memories":
                return 200, self.app.list_memories(self._query_user(query))
            raise ApiError(404, "not_found")

        self._dispatch(handle)

    do_HEAD = do_GET  # noqa: N815

    def do_POST(self) -> None:  # noqa: N802
        def handle(path: str, query: dict[str, list[str]]) -> tuple[int, Any]:
            if path == "/api/chat":
                return 200, self.app.chat(self._body())
            if path == "/api/end":
                return 200, self.app.end(self._body())
            raise ApiError(404, "not_found")

        self._dispatch(handle)

    def do_DELETE(self) -> None:  # noqa: N802
        def handle(path: str, query: dict[str, list[str]]) -> tuple[int, Any]:
            user_id = self._query_user(query)
            if path == "/api/memories":
                return 200, self.app.delete_all_memories(user_id)
            match = re.fullmatch(r"/api/memories/([^/]+)", path)
            if match:
                fact_id = match.group(1)
                if not _ID_RE.fullmatch(fact_id):
                    raise ApiError(400, "bad_fact_id")
                return 200, self.app.delete_memory(user_id, fact_id)
            raise ApiError(404, "not_found")

        self._dispatch(handle)

    def _not_allowed(self) -> None:
        def handle(path: str, query: dict[str, list[str]]) -> tuple[int, Any]:
            raise ApiError(405, "method_not_allowed")

        self._dispatch(handle)

    # No CORS: a browser's preflight (OPTIONS) and any other method get a refusal.
    def do_PUT(self) -> None:  # noqa: N802
        self._not_allowed()

    def do_PATCH(self) -> None:  # noqa: N802
        self._not_allowed()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._not_allowed()


class HarmonyServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], app: App, *, loopback_only: bool) -> None:
        self.app = app
        self.loopback_only = loopback_only
        super().__init__(address, Handler)


# ---- the sweep thread ---------------------------------------------------------------------------


class SweepLoop(threading.Thread):
    """Runs the sweep now and then every `interval` seconds, so idle chats get extracted."""

    def __init__(
        self,
        db_path: str,
        interval: float = SWEEP_INTERVAL_SECONDS,
        *,
        complete: Optional[Callable[[str, str], str]] = None,
        now_fn: Optional[Callable[[], str]] = None,
    ) -> None:
        super().__init__(name="harmony-sweep", daemon=True)
        self.db_path = db_path
        self.interval = interval
        self.complete = complete
        self.now_fn = now_fn
        self._stop_event = threading.Event()
        self.ticks = 0

    def run_once(self) -> None:
        started = time.perf_counter()
        try:
            report = sweep(self.db_path, complete=self.complete, now_fn=self.now_fn)
            logger.info(
                "sweep_tick processed=%d skipped=%d failed=%d waiting=%d ms=%.1f",
                report.processed, report.skipped, len(report.failed), report.waiting,
                (time.perf_counter() - started) * 1000.0,
            )
        except Exception as exc:  # noqa: BLE001 - the loop must survive anything
            logger.error("sweep_tick_failed error_type=%s", type(exc).__name__)
        self.ticks += 1

    def run(self) -> None:
        self.run_once()  # chats left over from before this start
        while not self._stop_event.wait(self.interval):
            self.run_once()

    def stop(self) -> None:
        self._stop_event.set()


def create_server(
    db_path: str,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    *,
    complete: Optional[Callable[[str, str], str]] = None,
    now_fn: Optional[Callable[[], str]] = None,
) -> HarmonyServer:
    """Build the server (port 0 picks a free one). The database is created and migrated now."""
    init_db(db_path).close()
    loopback = host in ("127.0.0.1", "localhost", "::1")
    return HarmonyServer((host, port), App(db_path, complete=complete, now_fn=now_fn), loopback_only=loopback)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m harmony_memory.server", description="Harmony chat and Memory page.")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--db", default=None, help="database file (default: HARMONY_DB_PATH or harmony_memory.db)")
    parser.add_argument("--sweep-interval", type=float, default=SWEEP_INTERVAL_SECONDS, help="seconds between sweeps")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    db_path = args.db or default_db_path()
    server = create_server(db_path, args.host, args.port)
    loop = SweepLoop(db_path, args.sweep_interval)
    loop.start()
    host, port = server.server_address[:2]
    print(f"Harmony is running at http://{host}:{port}/  (database: {db_path}; Ctrl-C to stop)", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        loop.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
