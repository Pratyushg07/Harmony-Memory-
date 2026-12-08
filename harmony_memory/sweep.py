"""Find ended conversations whose extraction has not succeeded yet, and extract them once.

    python -m harmony_memory.sweep              # every user
    python -m harmony_memory.sweep --user u1    # one user
    python -m harmony_memory.sweep --db path/to/harmony_memory.db

A conversation is due when it was ended by a call or has been idle for HARMONY_IDLE_MINUTES
(default 30). That covers new ones and ones whose earlier extraction failed (their messages were
kept). Per user they go in start order, and when one fails the user's later ones wait for the next
sweep, because the later ones build on the facts of the earlier ones. A conversation that failed
HARMONY_MAX_EXTRACT_ATTEMPTS times (default 5) is left alone and counted as given up. A missing or
rejected API key stops the sweep at once. Nothing here prints or logs message or fact text.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

from .config import STOP_RUN_REASONS
from .lifecycle import (
    STATUS_ALREADY,
    STATUS_BUSY,
    STATUS_FAILED,
    STATUS_PROCESSED,
    STATUS_SKIPPED,
    STATUS_WAITING,
    ExtractionResult,
    default_db_path,
    is_ended,
    max_attempts,
    process_conversation,
    utc_now_iso,
)
from .problems import RESUME_ADVICE, explain
from .store import FactStore

logger = logging.getLogger("harmony_memory.sweep")


@dataclass
class SweepReport:
    results: list[ExtractionResult] = field(default_factory=list)
    gave_up: list[str] = field(default_factory=list)
    waiting: int = 0  # due, but not tried: an earlier conversation of the same user failed
    stopped_for: Optional[str] = None  # missing_key / key_rejected: waiting cannot fix it

    def count(self, status: str) -> int:
        return sum(1 for r in self.results if r.status == status)

    @property
    def processed(self) -> int:
        return self.count(STATUS_PROCESSED)

    @property
    def skipped(self) -> int:
        return self.count(STATUS_SKIPPED)

    @property
    def failed(self) -> list[ExtractionResult]:
        return [r for r in self.results if r.status == STATUS_FAILED]


def sweep(
    db_path: str,
    *,
    user_id: Optional[str] = None,
    complete: Optional[Callable[[str, str], str]] = None,
    now_fn: Optional[Callable[[], str]] = None,
    idle_minutes: Optional[float] = None,
) -> SweepReport:
    """Extract every due conversation (of one user, or of all) that is not processed yet."""
    clock = now_fn or utc_now_iso
    now_iso = clock()
    limit = max_attempts()
    report = SweepReport()

    with FactStore(db_path) as store:
        due = [c for c in store.list_unprocessed(user_id) if is_ended(c, now_iso, idle_minutes)]

    blocked: set[str] = set()
    for conv in due:  # oldest first
        cid, uid = str(conv["conversation_id"]), str(conv["user_id"])
        if uid in blocked:
            report.waiting += 1
            continue
        if int(conv["attempts"]) >= limit:  # type: ignore[arg-type]
            report.gave_up.append(cid)
            continue
        result = process_conversation(db_path, cid, complete=complete, now_fn=clock)
        if result.status in (STATUS_ALREADY, STATUS_BUSY):
            continue  # someone else has it or has just finished it: not ours to count
        if result.status == STATUS_WAITING:
            report.waiting += 1  # an earlier chat of this user failed in another run: it goes first
            continue
        report.results.append(result)
        if result.status == STATUS_FAILED:
            blocked.add(uid)
            if result.reason in STOP_RUN_REASONS:
                report.stopped_for = result.reason
                break
    logger.info(
        "sweep_done processed=%d skipped=%d failed=%d waiting=%d gave_up=%d",
        report.processed, report.skipped, len(report.failed), report.waiting, len(report.gave_up),
    )
    return report


def summary_lines(report: SweepReport) -> list[str]:
    """What happened, in a few lines: counts, and for failures the category and what to do."""
    lines = [
        f"Extracted {report.processed} conversation(s); skipped {report.skipped} "
        f"(flagged as another speaker); failed {len(report.failed)}."
    ]
    if report.waiting:
        lines.append(f"{report.waiting} more are waiting behind a failed one of the same user.")
    if report.gave_up:
        lines.append(
            f"{len(report.gave_up)} gave up after {max_attempts()} failed attempts: "
            + ", ".join(report.gave_up)
        )
    seen: set[str] = set()
    for item in report.failed:
        reason = item.reason or "unknown"
        if reason in seen:
            continue
        seen.add(reason)
        lines.append(f"- {reason}: {explain(reason, item.cause)}")
    if report.failed or report.waiting:
        lines.append(RESUME_ADVICE)
    return lines


def _enable_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s", "%H:%M:%S"))
    pkg = logging.getLogger("harmony_memory")
    pkg.setLevel(logging.INFO)
    pkg.addHandler(handler)


def main(argv: Optional[list[str]] = None, *, out: Callable[[str], None] = print) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m harmony_memory.sweep",
        description="Extract ended or idle conversations that have not been processed, and retry failed ones.",
    )
    parser.add_argument("--db", default=None, help="database file (default: HARMONY_DB_PATH or harmony_memory.db)")
    parser.add_argument("--user", default=None, help="only this user's conversations")
    parser.add_argument("--verbose", action="store_true", help="show log lines (ids, counts, timings) on stderr")
    args = parser.parse_args(argv)
    if args.verbose:
        _enable_logging()
    report = sweep(args.db or default_db_path(), user_id=args.user)
    for line in summary_lines(report):
        out(line)
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
