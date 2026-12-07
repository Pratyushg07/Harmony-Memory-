"""Dev script: run extractor + gate for one conversation from conversations.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

# Allow running directly as `python scripts/extract_one.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harmony_memory.extractor import extract_conversation
from harmony_memory.gate import apply_extraction_run
from harmony_memory.store import FactStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract and gate a single conversation.")
    parser.add_argument("conversation_id", help="Conversation ID to process (e.g. c08)")
    parser.add_argument(
        "--input",
        default="conversations.jsonl",
        help="Path to conversations.jsonl (default: conversations.jsonl)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Print stored facts after running (off by default)",
    )
    args = parser.parse_args()

    jsonl_path = Path(args.input)
    if not jsonl_path.is_file():
        print(f"Input file not found: {jsonl_path}", file=sys.stderr)
        return 1

    target = None
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("conversation_id") == args.conversation_id:
                target = row
                break

    if target is None:
        print(f"Conversation not found: {args.conversation_id}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / "throwaway.db")
        store = FactStore(db_path)
        try:
            user_id = target["user_id"]
            started_at = target["started_at"]
            existing = store.get_all_facts(user_id)

            extraction = extract_conversation(
                messages=target["messages"],
                existing_facts=existing,
                started_at=started_at,
            )
            report = apply_extraction_run(
                store=store,
                user_id=user_id,
                conversation_id=target["conversation_id"],
                started_at=started_at,
                extraction=extraction,  # type: ignore[arg-type]
            )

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
                facts = store.get_all_facts(user_id)
                print(f"\nStored facts ({len(facts)}):")
                for f in facts:
                    print(
                        f"- [{f.id}] ({f.scope}, key={f.key}, sensitive={f.sensitive}, "
                        f"consent={f.consent}, origin={f.origin}, expires_at={f.expires_at}): {f.text}"
                    )
        finally:
            store.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
