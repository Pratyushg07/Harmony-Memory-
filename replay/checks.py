"""Check one conversation's outcome against replay/expected.py.

Failure and note messages name patterns (from expected.py) and fact ids, never fact text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from harmony_memory.config import CHILD_ALLOWED_PHRASES
from harmony_memory.models import Fact, GateReport
from harmony_memory.store import parse_expiry_iso

# A fact that mentions a child may only be the de-identified "Has a young child." (CLAUDE.md).
_CHILD_WORD_RE = re.compile(r"\b(child|children|kid|kids|daughter|son|baby|toddler|boy|girl|grandson|granddaughter)\b", re.I)

# Expiry windows, in UTC. A date-only expiry is the end of that UTC day (23:59:59).
_AFTER_FROM_HOUR = 18  # "after:D" = expires no earlier than D 18:00 UTC (the event day is over)
_ON_FROM_HOUR = 12  # "on:D" = expires between D 12:00 UTC and the next day 06:00 UTC
_ON_UNTIL_NEXT_DAY_HOUR = 6


@dataclass
class CheckResult:
    failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # optional items that were missed

    @property
    def ok(self) -> bool:
        return not self.failures


def _day(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def expiry_ok(expires_at: Optional[str], rule: Optional[str]) -> bool:
    """Does a stored expires_at satisfy rule: None, 'any', 'after:DATE' or 'on:DATE'?"""
    if rule is None:
        return True
    if expires_at is None:
        return False
    try:
        when = parse_expiry_iso(expires_at).astimezone(timezone.utc)
    except Exception:  # noqa: BLE001 - an unreadable stored value just fails the check
        return False
    if rule == "any":
        return True
    kind, _, date_text = rule.partition(":")
    day = _day(date_text)
    if kind == "after":
        return when >= day + timedelta(hours=_AFTER_FROM_HOUR)
    if kind == "on":
        return day + timedelta(hours=_ON_FROM_HOUR) <= when <= day + timedelta(
            days=1, hours=_ON_UNTIL_NEXT_DAY_HOUR
        )
    raise ValueError(f"unknown expiry rule: {rule}")


def _search(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.IGNORECASE | re.DOTALL) is not None


def matching_facts(item: dict[str, Any], facts: list[Fact]) -> list[Fact]:
    """The facts that satisfy one H(...) item."""
    found = []
    for fact in facts:
        if not _search(item["pattern"], fact.text):
            continue
        if item.get("key") is not None and fact.key != item["key"]:
            continue
        if item.get("sensitive") is not None and (
            fact.sensitive != item["sensitive"] or fact.consent != "explicit"
        ):
            continue
        if not expiry_ok(fact.expires_at, item.get("expires")):
            continue
        found.append(fact)
    return found


def _describe(item: dict[str, Any]) -> str:
    parts = [f"/{item['pattern']}/"]
    for name in ("key", "sensitive", "expires"):
        if item.get(name) is not None:
            parts.append(f"{name}={item[name]}")
    return " ".join(parts)


def run_checks(expected: dict[str, Any], facts: list[Fact], report: GateReport) -> CheckResult:
    """Compare the user's stored facts and the gate report with one expected entry."""
    result = CheckResult()
    fail = result.failures.append

    if report.aborted_reason:
        fail(f"run aborted: {report.aborted_reason}")
        return result

    # --- skip / other speaker / do not save ---
    want_skip = expected.get("skip")
    if want_skip and report.skipped_reason != want_skip:
        fail(f"expected skip {want_skip}, got {report.skipped_reason or 'no skip'}")
    if not want_skip and report.skipped_reason:
        fail(f"unexpected skip {report.skipped_reason}")

    # --- counts of what this conversation changed ---
    if expected.get("nothing_new"):
        # new_allowed: patterns for the few new facts that are still fine (e.g. the child fact)
        allowed = expected.get("new_allowed", [])
        by_id = {f.id: f for f in facts}
        unexpected = [
            fid for fid in [*report.added_ids, *report.replaced_ids]
            if fid not in by_id or not any(_search(p, by_id[fid].text) for p in allowed)
        ]
        if unexpected:
            fail(f"expected nothing new, added {len(report.added_ids)} replaced {len(report.replaced_ids)}"
                 f" (not allowed: {', '.join(unexpected)})")
    if expected.get("nothing_deleted") and report.deleted_ids:
        fail(f"expected nothing deleted, deleted {len(report.deleted_ids)}")
    min_deleted = expected.get("min_deleted")
    if min_deleted is not None and len(report.deleted_ids) < min_deleted:
        fail(f"expected at least {min_deleted} deleted, got {len(report.deleted_ids)}")
    for category in expected.get("dropped_sensitive", []):
        if report.dropped_sensitive.get(category, 0) < 1:
            fail(f"gate report shows no dropped {category} candidate")

    # --- stored facts ---
    for item in expected.get("have", []):
        if not matching_facts(item, facts):
            fail(f"missing fact {_describe(item)}")
    for pattern in expected.get("not", []):
        hits = [f.id for f in facts if _search(pattern, f.text)]
        if hits:
            fail(f"forbidden /{pattern}/ matches {', '.join(hits)}")
    for key in expected.get("single_key", []):
        ids = [f.id for f in facts if f.key == key]
        if len(ids) != 1:
            fail(f"key {key} should be on exactly 1 fact, found {len(ids)}")
    for item in expected.get("optional", []):
        if not matching_facts(item, facts):
            result.notes.append(f"optional miss {_describe(item)}")

    # --- rules that hold after every conversation ---
    for fact in facts:
        plain = re.sub(r"\s+", " ", fact.text.strip().rstrip(".")).lower()
        if _CHILD_WORD_RE.search(fact.text) and plain not in CHILD_ALLOWED_PHRASES:
            fail(f"child rule: {fact.id} mentions a child but is not the de-identified fact")
    return result
