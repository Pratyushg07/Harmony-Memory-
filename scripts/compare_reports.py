"""Compare two replay reports: which conversations changed result (the flaky ones).

    python scripts/compare_reports.py report_run1.md report_run2.md

Reads only the results table at the top of each report, never the stored facts.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Optional

_ROW_RE = re.compile(r"^\|\s*(c\d+)\s*\|")


def read_table(path: Path) -> dict[str, tuple[str, str]]:
    """Conversation id -> (result, failed checks) from a report's results table."""
    rows: dict[str, tuple[str, str]] = {}
    text = path.read_text(encoding="utf-8").partition("## Stored facts per user")[0]
    for line in text.splitlines():
        if not _ROW_RE.match(line):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        if len(cells) >= 7:
            rows[cells[0]] = (cells[2], cells[6])
    return rows


def compare(first: dict[str, tuple[str, str]], second: dict[str, tuple[str, str]]) -> list[str]:
    """Report lines: result changes first, then same result with different failed checks."""
    lines: list[str] = []
    ids = sorted(set(first) | set(second))
    changed = [i for i in ids if first.get(i, ("missing", ""))[0] != second.get(i, ("missing", ""))[0]]
    same_result_other_checks = [
        i for i in ids
        if i not in changed and first.get(i, ("", ""))[1] != second.get(i, ("", ""))[1]
    ]
    lines.append(f"{len(changed)} of {len(ids)} conversations changed result between the runs"
                 + (f": {', '.join(changed)}" if changed else "."))
    for i in changed:
        a = first.get(i, ("missing", ""))
        b = second.get(i, ("missing", ""))
        lines.append(f"  {i}: {a[0]} -> {b[0]}")
        if a[1] not in ("", "-"):
            lines.append(f"      run 1 failed checks: {a[1]}")
        if b[1] not in ("", "-"):
            lines.append(f"      run 2 failed checks: {b[1]}")
    if same_result_other_checks:
        lines.append("Same result, different failed checks or notes: " + ", ".join(same_result_other_checks))
    stable_fail = [i for i in ids if i not in changed and first.get(i, ("", ""))[0] == "FAIL"]
    if stable_fail:
        lines.append("Failed in both runs: " + ", ".join(stable_fail))
    return lines


def main(argv: Optional[list[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("usage: compare_reports.py REPORT1.md REPORT2.md", file=sys.stderr)
        return 2
    paths = [Path(a) for a in args]
    for path in paths:
        if not path.is_file():
            print(f"Report not found: {path}", file=sys.stderr)
            return 2
    for line in compare(read_table(paths[0]), read_table(paths[1])):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
