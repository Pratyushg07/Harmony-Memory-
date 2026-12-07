"""Gate backstop: a forget (delete) must never be followed, in the same run, by a new or
replaced fact on the same topic. No network."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harmony_memory.gate import apply_extraction_run  # noqa: E402
from harmony_memory.models import CandidateAction, ExtractionOutput  # noqa: E402
from harmony_memory.store import FactStore  # noqa: E402

STARTED = "2026-11-15T19:20:00+05:30"


def add(text, topics, **kw):
    return CandidateAction(action="add", text=text, subject="user", scope=kw.pop("scope", "topical"),
                           topics=tuple(topics), origin="learned", sensitive="none", consent="none", **kw)


def delete(target):
    return CandidateAction(action="delete", target_id=target)


class TestForgetOverlap(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = FactStore(str(Path(self._tmp.name) / "t.db"))
        self.addCleanup(self.store.close)

    def run_gate(self, cid, *candidates, user="u1", started=STARTED):
        return apply_extraction_run(
            self.store, user_id=user, conversation_id=cid, started_at=started,
            extraction=ExtractionOutput(False, False, tuple(candidates)),
        )

    def seed(self, text, topics, **kw):
        report = self.run_gate("seed_" + text[:6], add(text, topics, **kw), started="2026-10-18T10:30:00+05:30")
        return report.added_ids[0]

    def texts(self, user="u1"):
        return sorted(f.text for f in self.store.get_all_facts(user))

    # --- the c25 case ---

    def test_delete_job_search_and_add_staying_on_the_same_topic_drops_the_add(self) -> None:
        job = self.seed("Is looking for a new senior product designer role.", ["career", "design"])
        report = self.run_gate(
            "c25", delete(job), add("User is staying at the current company.", ["career"], correction=True)
        )
        self.assertEqual(report.deleted_ids, [job])
        self.assertEqual(report.added_ids, [])
        self.assertEqual(report.dropped_forget_overlap, 1)
        self.assertEqual(self.texts(), [])  # the forgotten fact is gone and nothing took its place
        self.assertIsNone(report.aborted_reason)

    def test_an_unrelated_add_in_the_same_run_still_goes_through(self) -> None:
        job = self.seed("Is looking for a new senior product designer role.", ["career", "design"])
        report = self.run_gate(
            "c25", delete(job),
            add("User is staying at the current company.", ["career"]),
            add("Is helping write the sangeet speech.", ["speech", "wedding"]),
        )
        self.assertEqual((len(report.added_ids), report.dropped_forget_overlap), (1, 1))
        self.assertEqual(self.texts(), ["Is helping write the sangeet speech."])

    # --- details of the rule ---

    def test_topics_are_compared_case_insensitively_and_ignoring_spaces(self) -> None:
        job = self.seed("Looking for a job.", [" Career "])
        report = self.run_gate("c25", delete(job), add("Happy at work.", ["CAREER"]))
        self.assertEqual((report.added_ids, report.dropped_forget_overlap), ([], 1))

    def test_one_shared_topic_is_enough(self) -> None:
        job = self.seed("Looking for a job.", ["career", "design", "portfolio"])
        report = self.run_gate("c25", delete(job), add("Updated the portfolio.", ["art", "portfolio"]))
        self.assertEqual(report.dropped_forget_overlap, 1)

    def test_a_replace_on_the_forgotten_topic_is_dropped_and_leaves_the_fact_alone(self) -> None:
        job = self.seed("Looking for a job.", ["career"])
        other = self.seed("Likes tea.", ["career", "drinks"])  # shares the forgotten topic
        report = self.run_gate(
            "c25", delete(job),
            CandidateAction(action="replace", target_id=other, text="Likes coffee.", subject="user",
                            scope="topical", topics=("drinks", "career"), origin="learned",
                            sensitive="none", consent="none"),
        )
        self.assertEqual((report.replaced_ids, report.dropped_forget_overlap), ([], 1))
        self.assertEqual(self.texts(), ["Likes tea."])

    def test_a_replace_on_another_topic_goes_through(self) -> None:
        job = self.seed("Looking for a job.", ["career"])
        other = self.seed("Likes tea.", ["drinks"])
        report = self.run_gate(
            "c25", delete(job),
            CandidateAction(action="replace", target_id=other, text="Likes coffee.", subject="user",
                            scope="topical", topics=("drinks",), origin="learned",
                            sensitive="none", consent="none"),
        )
        self.assertEqual((report.replaced_ids, report.dropped_forget_overlap), ([other], 0))
        self.assertEqual(self.texts(), ["Likes coffee."])

    def test_without_a_delete_in_the_run_nothing_is_dropped(self) -> None:
        self.seed("Looking for a job.", ["career"])
        report = self.run_gate("later", add("Enjoys the current company.", ["career"]))
        self.assertEqual((len(report.added_ids), report.dropped_forget_overlap), (1, 0))

    def test_a_later_run_may_add_on_a_topic_forgotten_earlier(self) -> None:
        job = self.seed("Looking for a job.", ["career"])
        self.run_gate("c25", delete(job))
        report = self.run_gate("c31", add("Started a new job at Acme.", ["career"]), started="2026-12-01T10:00:00+05:30")
        self.assertEqual((len(report.added_ids), report.dropped_forget_overlap), (1, 0))

    def test_a_delete_of_a_fact_without_topics_blocks_nothing(self) -> None:
        # topics may be empty on a stored fact
        report0 = self.run_gate("seed", CandidateAction(action="add", text="Odd fact.", subject="user", scope="topical",
                                                        topics=(), origin="learned", sensitive="none", consent="none"),
                                started="2026-10-18T10:30:00+05:30")
        report = self.run_gate("c25", delete(report0.added_ids[0]), add("Other fact.", ["career"]))
        self.assertEqual((len(report.added_ids), report.dropped_forget_overlap), (1, 0))

    def test_only_the_same_users_facts_count(self) -> None:
        job = self.seed("Looking for a job.", ["career"])  # user u1
        report = self.run_gate("c25", delete(job), add("Likes their job.", ["career"]), user="u1")
        self.assertEqual(report.dropped_forget_overlap, 1)
        other = self.run_gate("x1", add("Likes their job.", ["career"]), user="u2")  # another user: no delete
        self.assertEqual(len(other.added_ids), 1)

    def test_each_dropped_candidate_is_counted_once(self) -> None:
        job = self.seed("Looking for a job.", ["career"])
        report = self.run_gate("c25", delete(job), add("A.", ["career"]), add("B.", ["career", "x"]), add("C.", ["y"]))
        self.assertEqual((len(report.added_ids), report.dropped_forget_overlap), (1, 2))

    def test_counts_by_category_only_never_text(self) -> None:
        job = self.seed("Looking for a job at ZEBRACORP.", ["career"])
        with self.assertLogs("harmony_memory.gate", level="INFO") as logs:
            self.run_gate("c25", delete(job), add("Stays at ZEBRACORP.", ["career"]))
        joined = "\n".join(logs.output)
        self.assertIn("forget_overlap_dropped=1", joined)
        self.assertNotIn("ZEBRACORP", joined)


class TestReplayShowsTheCount(unittest.TestCase):
    def test_c25_passes_with_a_model_that_adds_the_staying_fact_and_the_report_counts_it(self) -> None:
        sys.path.insert(0, str(ROOT / "tests"))
        import tests.test_milestone3 as t3

        class Chatty(t3.ScriptedModel):
            def __call__(self, system, user):
                existing, transcript = t3._parse_prompt(user)
                cid = t3._FIRST_USER_TEXT[next(m["content"] for m in transcript if m["role"] == "user")]
                self.calls.append(cid)
                if cid == "c13":
                    return t3._answer(t3._add("Is looking for senior product designer roles.", topics=("career", "design")))
                if cid == "c25":
                    return t3._answer(
                        t3._cand("delete", target=t3._find(existing, r"senior product designer")),
                        t3._add("User is staying at the current company.", topics=("Career",)),
                    )
                return t3._scripted(cid, existing)

        with tempfile.TemporaryDirectory() as tmp:
            store = FactStore(str(Path(tmp) / "t.db"))
            try:
                outcome = t3.rp.replay(t3.CONVERSATIONS, store, extractions_dir=Path(tmp) / "x", model="fake:t",
                                       sleep=lambda s: None, complete=Chatty())
                by = {r.conversation_id: r for r in outcome.results}
                self.assertEqual(by["c25"].status, t3.rp.PASS)
                self.assertEqual(by["c25"].counts["forget_overlap"], 1)
                self.assertIn("forget overlap 1", t3.rp.format_counts(by["c25"].counts))
                self.assertFalse([f for f in store.get_all_facts("u1") if "staying" in f.text])
                report = t3.rp.build_report(outcome, store)
                self.assertIn("forget overlap 1", report.partition("## Stored facts per user")[0])
            finally:
                store.close()


class TestCompareReports(unittest.TestCase):
    def load(self):
        spec = importlib.util.spec_from_file_location("compare_reports_script", ROOT / "scripts" / "compare_reports.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["compare_reports_script"] = module
        spec.loader.exec_module(module)
        return module

    HEAD = ("# Replay report\n\n| Conversation | User | Result | Source | Pass | Changes | Failed checks | Dropped (counts) |\n"
            "|---|---|---|---|---|---|---|---|\n")

    def report(self, rows):
        body = "".join(f"| {c} | u | {res} | model | 1 | +1 ~0 -0 | {chk} | none |\n" for c, res, chk in rows)
        return self.HEAD + body + "\n## Stored facts per user\n\n- `fact_1` (x): | c99 | FAIL | secret fact text\n"

    def test_lists_conversations_whose_result_changed_and_stable_failures(self) -> None:
        mod = self.load()
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.md", Path(tmp) / "b.md"
            a.write_text(self.report([("c01", "PASS", "-"), ("c02", "FAIL", "missing fact /x/"), ("c03", "PASS", "-"),
                                      ("c04", "FAIL", "forbidden /y/ matches fact_1")]))
            b.write_text(self.report([("c01", "PASS", "-"), ("c02", "PASS", "-"), ("c03", "FAIL", "missing fact /z/"),
                                      ("c04", "FAIL", "forbidden /w/ matches fact_2")]))
            lines = mod.compare(mod.read_table(a), mod.read_table(b))
        text = "\n".join(lines)
        self.assertIn("2 of 4 conversations changed result between the runs: c02, c03", text)
        self.assertIn("c02: FAIL -> PASS", text)
        self.assertIn("c03: PASS -> FAIL", text)
        self.assertIn("run 2 failed checks: missing fact /z/", text)
        self.assertIn("Same result, different failed checks or notes: c04", text)
        self.assertIn("Failed in both runs: c04", text)
        self.assertNotIn("c01", text)
        self.assertNotIn("c99", text)  # rows after the table (the facts section) are ignored

    def test_identical_reports_and_missing_files(self) -> None:
        mod = self.load()
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.md"
            a.write_text(self.report([("c01", "PASS", "-")]))
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.assertEqual(mod.main([str(a), str(a)]), 0)
                self.assertEqual(mod.main([str(a), str(Path(tmp) / "none.md")]), 2)
                self.assertEqual(mod.main([str(a)]), 2)
            self.assertIn("0 of 1 conversations changed result between the runs.", out.getvalue())
            self.assertIn("Report not found", err.getvalue())

    def test_reads_a_real_replay_report(self) -> None:
        sys.path.insert(0, str(ROOT / "tests"))
        import tests.test_milestone3 as t3

        with tempfile.TemporaryDirectory() as tmp:
            store = FactStore(str(Path(tmp) / "t.db"))
            try:
                outcome = t3.rp.replay(t3.CONVERSATIONS, store, extractions_dir=Path(tmp) / "x", model="fake:t",
                                       sleep=lambda s: None, complete=t3.ScriptedModel())
                path = Path(tmp) / "r.md"
                path.write_text(t3.rp.build_report(outcome, store))
            finally:
                store.close()
            rows = self.load().read_table(path)
        self.assertEqual(len(rows), 30)
        self.assertEqual(rows["c15"][0], "SKIPPED as expected")
        self.assertEqual(rows["c01"][0], "PASS")


if __name__ == "__main__":
    unittest.main()
