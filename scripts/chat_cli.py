"""Chat with the assistant from a terminal and watch the memory work.

    python scripts/chat_cli.py --user u1

Commands:
    /end    end this conversation and run its extraction now (then a new chat starts)
    /facts  list the facts stored for this user
    /quit   leave. The chat stays open; it is extracted when it has been idle for
            HARMONY_IDLE_MINUTES, by `python -m harmony_memory.sweep` or the next time you start this
            script for the same user.

Uses the model set in .env or the environment (HARMONY_LLM_PROVIDER and the key for it). This is
your own terminal: replies and /facts show text. The log lines never do.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harmony_memory import lifecycle  # noqa: E402
from harmony_memory.chat import ChatError, chat_turn  # noqa: E402
from harmony_memory.lifecycle import ConversationClosed  # noqa: E402
from harmony_memory.problems import explain  # noqa: E402
from harmony_memory.store import FactStore, is_expired  # noqa: E402
from harmony_memory.sweep import summary_lines, sweep  # noqa: E402

HELP = "Commands: /end (end the chat and extract now), /facts (list stored facts), /quit"


def _facts_lines(db_path: str, user_id: str, now_iso: str) -> list[str]:
    with FactStore(db_path) as store:
        facts = store.get_all_facts(user_id)
    if not facts:
        return ["(no facts stored)"]
    lines = []
    for fact in facts:
        extra = [fact.scope]
        if fact.sensitive != "none":
            extra.append(f"sensitive: {fact.sensitive}")
        if fact.expires_at:
            extra.append(("EXPIRED " if is_expired(fact.expires_at, now_iso) else "expires ") + fact.expires_at)
        lines.append(f"{fact.id}  [{', '.join(extra)}]  {fact.text}")
    return lines


def dropped_line(result: lifecycle.ExtractionResult) -> str:
    """What the gate dropped, by category: counts and category names only, never any fact text."""
    sensitive = f"sensitive {result.dropped_sensitive}"
    if result.dropped_sensitive_by_category:
        sensitive += " (" + ", ".join(f"{name} {n}" for name, n in result.dropped_sensitive_by_category) + ")"
    return (
        f"Dropped: invalid {result.dropped_invalid}, duplicate {result.dropped_duplicate}, "
        f"over cap {result.dropped_over_cap}, forget overlap {result.dropped_forget_overlap}, {sensitive}."
    )


def _result_line(result: lifecycle.ExtractionResult) -> str:
    if result.status == lifecycle.STATUS_PROCESSED:
        return (
            f"Saved: {result.added} added, {result.replaced} replaced, {result.deleted} deleted.\n"
            + dropped_line(result)
        )
    if result.status == lifecycle.STATUS_WAITING:
        why = explain(result.reason, result.cause) if result.reason and result.reason != "earlier_failed" else ""
        return (
            "This chat is kept and will be extracted after an earlier chat of yours that could not be "
            "extracted yet (nothing is lost, and you can keep chatting). " + why
            + " Run `python -m harmony_memory.sweep` to retry them in order."
        ).replace("  ", " ")
    if result.status == lifecycle.STATUS_SKIPPED:
        if result.reason == "other_speaker":
            return "Nothing saved: this chat was flagged as someone other than the account owner."
        return "Nothing saved from this chat (it was marked do-not-save)."
    if result.status == lifecycle.STATUS_FAILED:
        return (
            explain(result.reason or "", result.cause)
            + " The chat is kept; run `python -m harmony_memory.sweep` to try again."
        )
    return f"Extraction not run ({result.status})."


def _show(out: Callable[[str], None], text: str) -> None:
    for line in text.split("\n"):
        out(line)


def run(
    argv: Optional[list[str]] = None,
    *,
    input_fn: Callable[[str], str] = input,
    out: Callable[[str], None] = print,
    complete: Optional[Callable[[str, str], str]] = None,
    now_fn: Optional[Callable[[], str]] = None,
) -> int:
    parser = argparse.ArgumentParser(description="Terminal chat with memory.")
    parser.add_argument("--user", required=True, help="user id, e.g. u1")
    parser.add_argument("--db", default=None, help="database file (default: HARMONY_DB_PATH or harmony_memory.db)")
    parser.add_argument("--verbose", action="store_true", help="show log lines (ids, counts, timings)")
    args = parser.parse_args(argv)
    if args.verbose:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("  [%(name)s] %(message)s"))
        pkg = logging.getLogger("harmony_memory")
        pkg.setLevel(logging.INFO)
        pkg.addHandler(handler)

    db_path = args.db or lifecycle.default_db_path()
    user_id = args.user
    clock = now_fn or lifecycle.utc_now_iso

    earlier = sweep(db_path, user_id=user_id, complete=complete, now_fn=clock)
    if earlier.results or earlier.gave_up or earlier.waiting:
        out("Finished earlier chats: " + " ".join(summary_lines(earlier)))

    conversation_id = lifecycle.start_conversation(db_path, user_id, now_fn=clock)
    out(f"Chatting as {user_id}. {HELP}")

    while True:
        try:
            line = input_fn(f"{user_id}> ").strip()
        except EOFError:
            line = "/quit"
        if not line:
            continue
        if line == "/quit":
            out(
                f"Chat left open. It is extracted when idle for {lifecycle.idle_minutes():g} minute(s): "
                "python -m harmony_memory.sweep, or start this script again. (/end does it now.)"
            )
            return 0
        if line == "/facts":
            for fact_line in _facts_lines(db_path, user_id, clock()):
                out(fact_line)
            continue
        if line == "/end":
            result = lifecycle.end_conversation(db_path, conversation_id, complete=complete, now_fn=clock)
            _show(out, _result_line(result))
            conversation_id = lifecycle.start_conversation(db_path, user_id, now_fn=clock)
            out("New chat started.")
            continue
        if line.startswith("/"):
            out(HELP)
            continue

        for attempt in range(2):
            try:
                turn = chat_turn(db_path, user_id, conversation_id, line, complete=complete, now_fn=clock)
            except ConversationClosed:
                # Idle too long: that chat is ended. Extract it, then carry on in a new one.
                out("(That chat had been idle too long and has ended.)")
                _show(out, _result_line(lifecycle.process_in_order(db_path, conversation_id, complete=complete, now_fn=clock)))
                conversation_id = lifecycle.start_conversation(db_path, user_id, now_fn=clock)
                continue
            except ChatError as exc:
                out(exc.explanation)
                break
            out(turn.reply)
            break


if __name__ == "__main__":
    sys.exit(run())
