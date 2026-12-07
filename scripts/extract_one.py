"""Dev script: run extractor + gate for one conversation from conversations.jsonl."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
import time
from pathlib import Path

# Allow running directly as `python scripts/extract_one.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harmony_memory.extractor import extract_conversation
from harmony_memory.gate import apply_extraction_run
from harmony_memory.store import FactStore, parse_iso


def _run_one(store: FactStore, conv: dict) -> tuple[object, object]:
    user_id = conv["user_id"]
    started_at = conv["started_at"]
    existing = store.get_all_facts(user_id)
    extraction = extract_conversation(
        messages=conv["messages"],
        existing_facts=existing,
        started_at=started_at,
    )
    report = apply_extraction_run(
        store=store,
        user_id=user_id,
        conversation_id=conv["conversation_id"],
        started_at=started_at,
        extraction=extraction,  # type: ignore[arg-type]
    )
    return extraction, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract and gate a single conversation.")
    parser.add_argument("conversation_id", help="Conversation ID to process (e.g. c08)")
    parser.add_argument(
        "--input",
        default="conversations.jsonl",
        help="Path to conversations.jsonl (default: conversations.jsonl)",
    )
    parser.add_argument(
        "--with-history",
        action="store_true",
        help="First process all earlier conversations for the same user in start-time order",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Print extractor candidates and stored facts after running (off by default)",
    )
    args = parser.parse_args()

    jsonl_path = Path(args.input)
    if not jsonl_path.is_file():
        print(f"Input file not found: {jsonl_path}", file=sys.stderr)
        return 1

    all_convs: list[dict] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                all_convs.append(json.loads(line))

    target = next((c for c in all_convs if c.get("conversation_id") == args.conversation_id), None)
    if target is None:
        print(f"Conversation not found: {args.conversation_id}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / "throwaway.db")
        store = FactStore(db_path)
        try:
            if args.with_history:
                target_dt = parse_iso(target["started_at"])
                prior = [
                    c for c in all_convs
                    if c["user_id"] == target["user_id"]
                    and c["conversation_id"] != target["conversation_id"]
                    and parse_iso(c["started_at"]) <= target_dt
                ]
                prior.sort(key=lambda c: parse_iso(c["started_at"]))
                for conv in prior:
                    _run_one(store, conv)
                    time.sleep(4.0)

            extraction, report = _run_one(store, target)

            if args.show:
                print("=== Extractor Output ===")
                if extraction is None:
                    print("null (invalid or failed)")
                else:
                    print(json.dumps(dataclasses.asdict(extraction), indent=2, ensure_ascii=False))
                print()

            print("=== Gate Report ===")
            print(
                json.dumps(
                    {
                        "conversation_id": report.conversation_id,
                        "user_id": report.user_id,
                        "added_ids": report.added_ids,
                        "replaced_ids": report.replaced_ids,
                        "deleted_ids": report.deleted_ids,
                        "evicted_ids": report.evicted_ids,
                        "dropped_invalid_count": report.dropped_invalid_count,
                        "dropped_duplicate_count": report.dropped_duplicate_count,
                        "dropped_over_cap_count": report.dropped_over_cap_count,
                        "dropped_sensitive": report.format_dropped_sensitive(),
                        "skipped_reason": report.skipped_reason,
                        "aborted_reason": report.aborted_reason,
                    },
                    indent=2,
                )
            )

            if args.show:
                facts = store.get_all_facts(target["user_id"])
                print(f"\n=== Stored Facts ({len(facts)}) ===")
                for f in facts:
                    print(
                        f"- [{f.id}] ({f.scope}, key={f.key}, subject={f.subject}, "
                        f"sensitive={f.sensitive}, consent={f.consent}, origin={f.origin}, "
                        f"expires_at={f.expires_at}): {f.text}"
                    )
        finally:
            store.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
