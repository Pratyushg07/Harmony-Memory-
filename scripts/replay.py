"""Replay conversations.jsonl through the extractor and the gate, then check the results.

    python scripts/replay.py               # all 30 conversations, writes report.md
    python scripts/replay.py --only c25    # one conversation (its user's earlier ones run first)
    python scripts/replay.py --refresh     # ignore saved model answers and ask the model again

Each conversation makes one model call. The raw answer is saved in extractions/<id>.json together
with a key (prompt file text, model, transcript, existing facts, started_at); when the key still
matches, the saved answer is reused and the model is not called.

Run in passes: a user's conversations go in start-time order, one call at a time. When a
conversation cannot be processed (rate limited, timeout, provider unavailable, unusable answer)
it is NOT RUN, and the rest of that user's conversations wait for the next pass, because later
ones depend on earlier ones (c25 needs c13). Up to 8 passes, 45 s apart. A missing or rejected
API key stops the run at once (waiting cannot fix it). Run the same command again to resume: finished
conversations come from the saved answers, so only the NOT RUN ones call the model.

Logs and the console show ids, counts and timings only. Fact text appears in report.md (the
stored-facts section) and nowhere else.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harmony_memory import extractor, gate, llm  # noqa: E402
from harmony_memory.config import NOT_RUN_REASONS, STOP_RUN_REASONS  # noqa: E402
from harmony_memory.extractor import extract_with_detail  # noqa: E402
from harmony_memory.gate import apply_extraction_run  # noqa: E402
from harmony_memory.models import Fact, GateReport  # noqa: E402
from harmony_memory.problems import RESUME_ADVICE, explain  # noqa: E402
from harmony_memory.store import FactStore, parse_iso  # noqa: E402
from replay.checks import run_checks  # noqa: E402
from replay.expected import EXPECTED  # noqa: E402

DEFAULT_PASSES = 8
DEFAULT_PAUSE_SECONDS = 45.0

PASS = "PASS"
FAIL = "FAIL"
SKIPPED = "SKIPPED as expected"
NOT_RUN = "NOT RUN"


# --------------------------------------------------------------------------------------------
# input


def load_conversations(path: Path) -> list[dict[str, Any]]:
    conversations = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                conversations.append(json.loads(line))
    return conversations


def group_by_user(conversations: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """User -> that user's conversations in start-time order. Users in order of first start."""
    ordered = sorted(conversations, key=lambda c: (parse_iso(c["started_at"]), c["conversation_id"]))
    groups: dict[str, list[dict[str, Any]]] = {}
    for conv in ordered:
        groups.setdefault(conv["user_id"], []).append(conv)
    return groups


# --------------------------------------------------------------------------------------------
# saved model answers


def cache_key(prompt_file_text: str, model: str, conv: dict[str, Any], existing: list[Fact]) -> str:
    """Hash of everything that decides what the model is asked and by whom."""
    payload = {
        "prompt_file": prompt_file_text,
        "model": model,
        "transcript": conv["messages"],
        "existing_facts": [
            {"id": f.id, "text": f.text, "subject": f.subject, "key": f.key, "scope": f.scope,
             "expires_at": f.expires_at}
            for f in existing
        ],
        "started_at": conv["started_at"],
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_cached_answer(directory: Path, conversation_id: str, key: str) -> Optional[str]:
    path = directory / f"{conversation_id}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(data, dict) and data.get("key") == key and isinstance(data.get("raw"), str):
        return data["raw"]
    return None


def save_answer(directory: Path, conversation_id: str, key: str, model: str, raw: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{conversation_id}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"conversation_id": conversation_id, "key": key, "model": model, "raw": raw},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------
# fact ids that do not change between runs (the gate makes random ones; its file stays as is)


class _SequentialUuid:
    """Stands in for the uuid module inside gate.py: same conversation -> same ids."""

    def __init__(self) -> None:
        self.context = ""
        self.count = 0

    def start(self, context: str) -> None:
        self.context, self.count = context, 0

    def uuid4(self) -> Any:
        self.count += 1
        digest = hashlib.sha256(f"{self.context}:{self.count}".encode("utf-8")).hexdigest()
        return types.SimpleNamespace(hex=digest[:32])


@contextlib.contextmanager
def deterministic_fact_ids() -> Iterator[_SequentialUuid]:
    fake = _SequentialUuid()
    original = gate.uuid
    gate.uuid = fake  # type: ignore[assignment]
    try:
        yield fake
    finally:
        gate.uuid = original  # type: ignore[assignment]


# --------------------------------------------------------------------------------------------
# results


@dataclass
class ConvResult:
    conversation_id: str
    user_id: str
    status: str = NOT_RUN
    reason: str = ""  # for NOT RUN: missing_key, rate_limited, timeout, provider_unavailable, invalid_output
    cause: str = ""  # short, content-free detail for the reason
    blocked_by: str = ""  # NOT RUN only because this earlier conversation of the same user was not run
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    source: str = ""  # "model", "cache" or ""
    attempts: int = 0  # times the model was asked and the conversation still could not be processed
    done_in_pass: Optional[int] = None
    counts: dict[str, Any] = field(default_factory=dict)  # numbers only


def count_summary(report: GateReport) -> dict[str, Any]:
    return {
        "added": len(report.added_ids),
        "replaced": len(report.replaced_ids),
        "deleted": len(report.deleted_ids),
        "evicted": len(report.evicted_ids),
        "invalid": report.dropped_invalid_count,
        "duplicate": report.dropped_duplicate_count,
        "over_cap": report.dropped_over_cap_count,
        "forget_overlap": report.dropped_forget_overlap,
        "key_conflicts": len(report.key_conflicts),
        "key_clashes": sum(report.intra_run_key_clashes.values()),
        "sensitive": dict(report.dropped_sensitive),
    }


def format_counts(counts: dict[str, Any]) -> str:
    """'invalid 1, sensitive religion 1' or 'none'. Numbers and category names only."""
    if not counts:
        return ""
    parts = []
    for name, label in (("invalid", "invalid"), ("duplicate", "duplicate"), ("over_cap", "over cap"), ("forget_overlap", "forget overlap"),
                        ("key_conflicts", "key conflicts"), ("key_clashes", "key clashes")):
        if counts.get(name):
            parts.append(f"{label} {counts[name]}")
    for category, n in sorted(counts.get("sensitive", {}).items()):
        parts.append(f"sensitive {category} {n}")
    return ", ".join(parts) if parts else "none"


def format_changes(counts: dict[str, Any]) -> str:
    if not counts:
        return ""
    return f"+{counts['added']} ~{counts['replaced']} -{counts['deleted']}" + (
        f" evicted {counts['evicted']}" if counts.get("evicted") else ""
    )


# --------------------------------------------------------------------------------------------
# one conversation


def process_conversation(
    conv: dict[str, Any],
    store: FactStore,
    *,
    extractions_dir: Path,
    model: str,
    prompt_file_text: str,
    refresh: bool,
    ids: _SequentialUuid,
    complete: Optional[Callable[[str, str], str]] = None,
) -> ConvResult:
    """Extract, gate and check one conversation.

    If the conversation cannot be processed (missing key, rate limited, timeout, provider
    unavailable, unusable answer) the result is NOT RUN with that reason: nothing was applied
    and the conversation stays unprocessed. It is never a FAIL.
    """
    cid, uid = conv["conversation_id"], conv["user_id"]
    result = ConvResult(cid, uid)
    existing = store.get_all_facts(uid)
    key = cache_key(prompt_file_text, model, conv, existing)
    call = complete or llm.complete

    status = None
    cached_raw = None if refresh else load_cached_answer(extractions_dir, cid, key)
    if cached_raw is not None:
        status = extract_with_detail(
            conv["messages"], existing, conv["started_at"], complete=lambda _s, _u: cached_raw
        )
        if status.output is not None:
            result.source = "cache"

    if status is None or status.output is None:  # no usable saved answer: ask the model
        captured: list[str] = []

        def recording_complete(system: str, user: str) -> str:
            raw = call(system, user)
            captured.append(raw)
            return raw

        status = extract_with_detail(
            conv["messages"], existing, conv["started_at"], complete=recording_complete
        )
        result.source = "model"
        if status.output is not None and captured:
            save_answer(extractions_dir, cid, key, model, captured[-1])

    ids.start(cid)
    report = apply_extraction_run(
        store=store,
        user_id=uid,
        conversation_id=cid,
        started_at=conv["started_at"],
        extraction=status.output,  # type: ignore[arg-type]
        failure_reason=status.reason,
    )
    result.counts = count_summary(report)

    if report.aborted_reason in NOT_RUN_REASONS:
        result.status = NOT_RUN
        result.reason = report.aborted_reason
        result.cause = status.cause
        result.source = ""
        result.counts = {}
        return result

    expected = EXPECTED.get(cid)
    if expected is None:
        result.status = PASS
        result.notes.append("no expected entry")
        return result
    checked = run_checks(expected, store.get_all_facts(uid), report)
    result.failures = checked.failures
    result.notes = checked.notes
    if checked.failures:
        result.status = FAIL
    elif expected.get("skip"):
        result.status = SKIPPED
    else:
        result.status = PASS
    return result


# --------------------------------------------------------------------------------------------
# passes


@dataclass
class ReplayOutcome:
    results: list[ConvResult]
    passes_used: int
    passes_allowed: int
    model: str


def replay(
    conversations: list[dict[str, Any]],
    store: FactStore,
    *,
    extractions_dir: Path,
    model: str,
    prompt_path: Optional[Path] = None,
    only: Optional[str] = None,
    refresh: bool = False,
    passes: int = DEFAULT_PASSES,
    pause_seconds: float = DEFAULT_PAUSE_SECONDS,
    sleep: Optional[Callable[[float], None]] = None,
    complete: Optional[Callable[[str, str], str]] = None,
    log: Callable[[str], None] = lambda message: None,
) -> ReplayOutcome:
    groups = group_by_user(conversations)
    if only is not None:
        target = next((c for c in conversations if c["conversation_id"] == only), None)
        if target is None:
            raise SystemExit(f"Conversation not found: {only}")
        when = parse_iso(target["started_at"])
        groups = {
            target["user_id"]: [
                c for c in groups[target["user_id"]] if parse_iso(c["started_at"]) <= when
            ]
        }

    prompt_file_text = (prompt_path or extractor._PROMPT_PATH).read_text(encoding="utf-8")
    results: dict[str, ConvResult] = {
        c["conversation_id"]: ConvResult(c["conversation_id"], c["user_id"])
        for convs in groups.values()
        for c in convs
    }
    done: set[str] = set()
    last_pass = 0
    stopped_for: Optional[str] = None  # a reason that makes waiting pointless (missing_key)

    with deterministic_fact_ids() as ids:
        for pass_no in range(1, passes + 1):
            last_pass = pass_no
            blocked: set[str] = set()
            for user_id, convs in groups.items():
                for conv in convs:
                    cid = conv["conversation_id"]
                    if cid in done:
                        continue
                    if user_id in blocked:
                        continue  # an earlier conversation of this user is still waiting
                    result = process_conversation(
                        conv, store, extractions_dir=extractions_dir, model=model,
                        prompt_file_text=prompt_file_text, refresh=refresh, ids=ids,
                        complete=complete,
                    )
                    previous = results[cid]
                    if result.status == NOT_RUN:
                        previous.attempts += 1
                        previous.status, previous.reason, previous.cause = NOT_RUN, result.reason, result.cause
                        blocked.add(user_id)
                        log(f"pass {pass_no} {cid} {user_id}: NOT RUN ({result.reason}); "
                            f"later {user_id} conversations wait")
                        if result.reason in STOP_RUN_REASONS:
                            stopped_for = result.reason
                            break
                        continue
                    result.attempts = previous.attempts
                    result.done_in_pass = pass_no
                    results[cid] = result
                    done.add(cid)
                    log(f"pass {pass_no} {cid} {user_id}: {result.status} ({result.source})")
                if stopped_for:
                    break
            if len(done) == len(results):
                break
            if stopped_for:
                log(f"stopping: {stopped_for} cannot be fixed by waiting")
                break
            if pass_no < passes:
                log(f"pass {pass_no} done, {len(results) - len(done)} waiting; pausing {pause_seconds:.0f} s")
                (sleep or time.sleep)(pause_seconds)

    ordered = [results[c["conversation_id"]] for c in sorted(
        (c for convs in groups.values() for c in convs),
        key=lambda c: c["conversation_id"],
    )]
    # A conversation that was never asked inherits the reason of the earlier conversation of the
    # same user that held it back (or the reason the run stopped).
    for convs in groups.values():
        blocker = next((results[c["conversation_id"]] for c in convs if c["conversation_id"] not in done), None)
        for conv in convs:
            r = results[conv["conversation_id"]]
            if r.status != NOT_RUN or r.attempts:
                continue
            if blocker is not None and blocker is not r and blocker.reason:
                r.reason, r.cause, r.blocked_by = blocker.reason, blocker.cause, blocker.conversation_id
            else:
                r.reason = stopped_for or ""
    return ReplayOutcome(ordered, last_pass, passes, model)


# --------------------------------------------------------------------------------------------
# report


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def not_run_by_reason(results: list[ConvResult]) -> dict[str, list[ConvResult]]:
    """NOT RUN conversations grouped by reason, reasons in alphabetical order."""
    groups: dict[str, list[ConvResult]] = {}
    for r in results:
        if r.status == NOT_RUN:
            groups.setdefault(r.reason or "unknown", []).append(r)
    return dict(sorted(groups.items()))


def format_reason_counts(groups: dict[str, list[ConvResult]]) -> str:
    return ", ".join(f"{reason} {len(items)}" for reason, items in groups.items())


def _reason_explanation(reason: str, items: list[ConvResult]) -> str:
    cause = next((r.cause for r in items if r.cause), "")
    return explain(reason, cause)


def final_summary(outcome: ReplayOutcome, report_path: Path) -> list[str]:
    """The lines printed at the end of a run. Ids, counts and fixed advice only."""
    results = outcome.results
    n_pass = sum(r.status in (PASS, SKIPPED) for r in results)
    n_fail = sum(r.status == FAIL for r in results)
    groups = not_run_by_reason(results)
    n_not_run = sum(len(items) for items in groups.values())
    head = f"passed {n_pass}, failed {n_fail}, not run {n_not_run}"
    if groups:
        head += f" ({format_reason_counts(groups)})"
    lines = [f"{head}; passes used {outcome.passes_used} of {outcome.passes_allowed}; report: {report_path}"]
    for reason, items in groups.items():
        ids = ", ".join(r.conversation_id for r in items)
        lines.append(f"NOT RUN {reason} ({len(items)}: {ids}): {_reason_explanation(reason, items)}")
    if groups:
        lines.append(RESUME_ADVICE)
    return lines


def build_report(outcome: ReplayOutcome, store: FactStore) -> str:
    results = outcome.results
    passed = [r for r in results if r.status in (PASS, SKIPPED)]
    skipped = [r for r in results if r.status == SKIPPED]
    failed = [r for r in results if r.status == FAIL]
    not_run = [r for r in results if r.status == NOT_RUN]
    groups = not_run_by_reason(results)

    lines = ["# Replay report", ""]
    lines.append(
        f"**Passed {len(passed)}** (including {len(skipped)} skipped as expected), "
        f"**failed {len(failed)}**, **not run {len(not_run)}**"
        + (f" ({format_reason_counts(groups)})" if groups else "")
        + f", of {len(results)} conversations."
    )
    lines.append("")
    lines.append(f"Model: `{outcome.model}`. Passes used: {outcome.passes_used} of {outcome.passes_allowed}.")
    lines.append("")
    if failed:
        lines.append("Failed: " + ", ".join(r.conversation_id for r in failed))
    if not_run:
        lines.append("Not run: " + ", ".join(r.conversation_id for r in not_run))
    if failed or not_run:
        lines.append("")
    lines += [
        "| Conversation | User | Result | Source | Pass | Changes | Failed checks | Dropped (counts) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        failed_text = "; ".join(r.failures)
        if r.status == NOT_RUN:
            failed_text = f"waiting behind {r.blocked_by}" if r.blocked_by else "see Not run below"
        elif r.notes:
            failed_text = (failed_text + "; " if failed_text else "") + "; ".join(r.notes)
        lines.append(
            "| " + " | ".join([
                r.conversation_id, r.user_id,
                f"{r.status} ({r.reason or 'unknown'})" if r.status == NOT_RUN else r.status,
                r.source or "-",
                str(r.done_in_pass) if r.done_in_pass else "-",
                format_changes(r.counts) or "-", _cell(failed_text) or "-",
                format_counts(r.counts) or "-",
            ]) + " |"
        )
    if groups:
        lines += ["", "## Not run", ""]
        for reason, items in groups.items():
            lines.append(f"- **{reason}** ({len(items)}: {', '.join(r.conversation_id for r in items)}): "
                         f"{_reason_explanation(reason, items)}")
        lines += ["", RESUME_ADVICE]
    lines += ["", "## Stored facts per user", "",
              "Made-up sample data. Fact text appears here and nowhere else.", ""]
    for user_id in sorted({r.user_id for r in results}):
        facts = sorted(store.get_all_facts(user_id), key=lambda f: (f.created_at, f.id))
        lines.append(f"### {user_id} ({len(facts)} facts)")
        lines.append("")
        for f in facts:
            lines.append(
                f"- `{f.id}` ({f.scope}, key={f.key or '-'}, sensitive={f.sensitive}, "
                f"consent={f.consent}, expires_at={f.expires_at or '-'}, source={f.source}): {f.text}"
            )
        if not facts:
            lines.append("- (none)")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------------------------
# command line


def _enable_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s", "%H:%M:%S"))
    pkg_logger = logging.getLogger("harmony_memory")
    pkg_logger.setLevel(logging.INFO)
    pkg_logger.addHandler(handler)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Replay conversations through extractor + gate.")
    parser.add_argument("--input", default=str(ROOT / "conversations.jsonl"))
    parser.add_argument("--only", metavar="ID", help="run one conversation (e.g. c25) and its user's earlier ones")
    parser.add_argument("--refresh", action="store_true", help="ignore saved answers, call the model")
    parser.add_argument("--passes", type=int, default=DEFAULT_PASSES)
    parser.add_argument("--pause", type=float, default=DEFAULT_PAUSE_SECONDS, help="seconds between passes")
    parser.add_argument("--extractions-dir", default=str(ROOT / "extractions"))
    parser.add_argument("--report", default=None, help="default: report.md (report_<id>.md with --only)")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"Input file not found: {input_path}", file=sys.stderr)
        return 2
    _enable_logging()
    try:
        model = llm.main_model_label()
    except RuntimeError as exc:
        print(f"Model not configured: {exc}", file=sys.stderr)
        return 2

    conversations = load_conversations(input_path)
    report_path = Path(args.report) if args.report else ROOT / (
        f"report_{args.only}.md" if args.only else "report.md"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FactStore(str(Path(tmpdir) / "replay.db"))
        try:
            outcome = replay(
                conversations, store,
                extractions_dir=Path(args.extractions_dir), model=model, only=args.only,
                refresh=args.refresh, passes=max(1, args.passes), pause_seconds=max(0.0, args.pause),
                log=lambda message: print(message, file=sys.stderr, flush=True),
            )
            report_path.write_text(build_report(outcome, store), encoding="utf-8")
        finally:
            store.close()

    for line in final_summary(outcome, report_path):
        print(line)
    results = outcome.results
    return 0 if all(r.status in (PASS, SKIPPED) for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
