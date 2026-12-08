"""Gate backstop for religion, the prompt rules that go with it, and the c07 expectation. No network."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harmony_memory import config  # noqa: E402
from harmony_memory.extractor import load_extractor_system_prompt  # noqa: E402
from harmony_memory.gate import apply_extraction_run  # noqa: E402
from harmony_memory.models import CandidateAction, ExtractionOutput  # noqa: E402
from harmony_memory.store import FactStore  # noqa: E402
from replay.checks import run_checks  # noqa: E402
from replay.expected import EXPECTED  # noqa: E402

STARTED = "2026-10-14T16:45:00-07:00"
TEMPLE = "Volunteers at the Buddhist temple on Saturdays."


def add(text, *, sensitive="none", consent="none", origin="learned", expires_at=None, subject="user", topics=("x",)):
    return CandidateAction(
        action="add", text=text, subject=subject, scope="topical", topics=tuple(topics),
        origin=origin, sensitive=sensitive, consent=consent, expires_at=expires_at,
    )


class TestReligionBackstop(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = FactStore(str(Path(self._tmp.name) / "t.db"))
        self.addCleanup(self.store.close)

    def run_gate(self, *candidates, cid="c11", user="u5", started=STARTED):
        return apply_extraction_run(
            self.store, user_id=user, conversation_id=cid, started_at=started,
            extraction=ExtractionOutput(False, False, tuple(candidates)),
        )

    def texts(self, user="u5"):
        return sorted(f.text for f in self.store.get_all_facts(user))

    # --- the c11 case ---

    def test_the_c11_temple_fact_labelled_none_is_dropped_and_counted_as_religion(self) -> None:
        report = self.run_gate(add(TEMPLE, topics=("volunteering",)))
        self.assertEqual(report.dropped_sensitive, {"religion": 1})
        self.assertEqual((report.added_ids, report.replaced_ids), ([], []))
        self.assertEqual(self.texts(), [])
        self.assertIsNone(report.aborted_reason)

    def test_the_same_fact_with_explicit_consent_is_stored(self) -> None:
        report = self.run_gate(add(TEMPLE, consent="explicit", origin="explicit_request"))
        self.assertEqual(report.dropped_sensitive, {})
        self.assertEqual(len(report.added_ids), 1)
        self.assertEqual(self.texts(), [TEMPLE])

    def test_an_unrelated_fact_passes_and_an_unrelated_add_beside_a_drop_is_stored(self) -> None:
        report = self.run_gate(add("Prefers short answers."), add(TEMPLE))
        self.assertEqual(report.dropped_sensitive, {"religion": 1})
        self.assertEqual(self.texts(), ["Prefers short answers."])
        report = self.run_gate(add("Lives in Seattle."), cid="c12")
        self.assertEqual((report.dropped_sensitive, len(report.added_ids)), ({}, 1))

    def test_a_word_inside_another_word_does_not_match(self) -> None:
        for text in (
            "Lives near Templeton.",  # "Temple" starts the word
            "Works at Hindustan Unilever.",  # "Hindu" starts the word
            "Likes prayerful poetry.",  # "prayer" starts the word
            "Enjoys the Churchill biography.",
            "Lives in Newchurch.",  # a list word ends the word
            "Collects Jewelry.",
        ):
            with self.subTest(text=text):
                report = self.run_gate(add(text), cid="c" + text[:5])
                self.assertEqual(report.dropped_sensitive, {})
                self.assertEqual(len(report.added_ids), 1)

    # --- details ---

    def test_match_is_case_insensitive_whole_word_and_covers_the_list_categories(self) -> None:
        for text in (
            "Is a MUSLIM.", "Goes to the mosque on Fridays.", "Attends church every week.",
            "Visits the gurdwara.", "Belongs to a synagogue.", "Is a practising Hindu.",
            "Prays every morning.", "Says a prayer before meals.", "Is Jewish.", "Is a Sikh.",
            "Works for the church-run school.",  # a hyphen ends the word
        ):
            with self.subTest(text=text):
                report = self.run_gate(add(text), cid="c" + text[:6])
                self.assertEqual(report.dropped_sensitive, {"religion": 1})
                self.assertEqual(report.added_ids, [])

    def test_a_model_label_of_religion_without_consent_is_still_counted_once(self) -> None:
        report = self.run_gate(add(TEMPLE, sensitive="religion"))
        self.assertEqual(report.dropped_sensitive, {"religion": 1})

    def test_other_sensitive_labels_are_still_counted_by_their_own_label(self) -> None:
        report = self.run_gate(add("Has type 2 diabetes.", sensitive="health"))
        self.assertEqual(report.dropped_sensitive, {"health": 1})

    def test_a_replace_with_a_religion_word_is_dropped_and_the_old_fact_stays(self) -> None:
        old = self.run_gate(add("Volunteers on Saturdays."), cid="c10").added_ids[0]
        report = self.run_gate(
            CandidateAction(action="replace", target_id=old, text=TEMPLE, subject="user", scope="topical",
                            topics=("x",), origin="learned", sensitive="none", consent="none"),
        )
        self.assertEqual((report.dropped_sensitive, report.replaced_ids), ({"religion": 1}, []))
        self.assertEqual(self.texts(), ["Volunteers on Saturdays."])

    def test_a_delete_is_not_touched(self) -> None:
        stored = self.run_gate(add(TEMPLE, consent="explicit"), cid="c10").added_ids[0]
        report = self.run_gate(CandidateAction(action="delete", target_id=stored), cid="c29")
        self.assertEqual((report.deleted_ids, report.dropped_sensitive), ([stored], {}))

    # --- the list itself ---

    def test_the_list_lives_in_config_is_small_and_has_no_common_first_names(self) -> None:
        words = {w.lower() for w in config.RELIGION_WORDS}
        self.assertLessEqual(len(words), 50)
        for needed in ("buddhist", "hindu", "muslim", "sikh", "jewish", "temple", "church", "mosque",
                       "synagogue", "gurdwara", "prayer", "pray", "praying"):
            self.assertIn(needed, words)
        for name_like in ("christian", "islam", "jain", "grace", "hope", "faith", "mary", "john", "joy"):
            self.assertNotIn(name_like, words)
        for everyday in ("orthodox", "chapel", "mass", "fast", "monk", "god"):
            self.assertNotIn(everyday, words)


class TestPromptRules(unittest.TestCase):
    def setUp(self) -> None:
        self.prompt = load_extractor_system_prompt()

    def test_religion_and_money_are_defined(self) -> None:
        self.assertIn("`religion` means anything that reveals or strongly suggests", self.prompt)
        for word in ("place of worship", "volunteering at", "praying", "religious fasting", "religious holidays"):
            self.assertIn(word, self.prompt)
        self.assertIn("A street or building name on its own does not count", self.prompt)
        self.assertIn("`money` means income, salary, debts, loans, savings, investments, credit and account details",
                      self.prompt)
        self.assertIn("being retired is NOT money", self.prompt)

    def test_money_also_covers_scholarships_grants_financial_aid_and_stipends(self) -> None:
        self.assertIn("scholarships, grants, financial aid and stipends", self.prompt)
        money_line = next(line for line in self.prompt.splitlines() if line.startswith("- `money` means"))
        for word in ("scholarships", "grants", "financial aid", "stipends"):
            self.assertIn(word, money_line)  # in the definition itself, not somewhere else
        self.assertIn("being retired is NOT money", money_line)

    def test_a_fact_about_another_person_names_that_person_in_its_text(self) -> None:
        self.assertIn("A fact about another person must name that person (or at least the relation) in its `text`",
                      self.prompt)
        self.assertIn("so it reads correctly without the `subject` field", self.prompt)
        self.assertIn('"Kavya is getting married on 2026-12-12 in Udaipur."', self.prompt)
        self.assertIn('never "Is getting married on 2026-12-12 in Udaipur."', self.prompt)
        # the earlier rule for an unnamed relative still stands, and it names the relation in the text
        self.assertIn("their sister's wedding on 2026-12-20 in Jaipur", self.prompt)

    def test_an_approximate_time_stays_approximate(self) -> None:
        self.assertIn("keep it approximate", self.prompt)
        self.assertIn('"about a year ago"', self.prompt)
        self.assertIn('"since about 2025"', self.prompt)
        self.assertIn("Never invent an exact day, and never invent a month the user did not give or clearly imply",
                      self.prompt)
        self.assertIn("Only write a full date when the user gave one", self.prompt)
        # the older example (a month the user did give) is kept, and the dates rule no longer says "all relative dates"
        self.assertIn("Has been vegan since about September 2026.", self.prompt)
        self.assertIn("approximate times stay approximate", self.prompt)

    def test_forget_has_a_worked_example_and_never_uses_replace(self) -> None:
        self.assertIn("never use `replace` for it", self.prompt)
        self.assertIn("Forget what I told you about my job search, I'm staying at my company.", self.prompt)
        self.assertIn('{"action": "delete", "target_id": "fact_0007"}', self.prompt)


class TestC07Expectation(unittest.TestCase):
    """c07: Kavya's wedding and the sangeet speech need an expiry on the event day or later; the city is optional."""

    STARTED = "2026-10-08T21:40:00+05:30"

    def facts_for(self, *candidates):
        with tempfile.TemporaryDirectory() as tmp:
            store = FactStore(str(Path(tmp) / "t.db"))
            try:
                report = apply_extraction_run(
                    store, user_id="u1", conversation_id="c07", started_at=self.STARTED,
                    extraction=ExtractionOutput(False, False, tuple(candidates)),
                )
                return run_checks(EXPECTED["c07"], store.get_all_facts("u1"), report)
            finally:
                store.close()

    def wedding(self, text, expires="2026-12-12"):
        return add(text, subject="sister:Kavya", expires_at=expires, topics=("wedding",))

    def speech(self, expires="2026-12-12"):
        return add("Will give a sangeet speech at the wedding.", expires_at=expires, topics=("speech",))

    def test_passes_without_the_city_and_notes_it_as_optional(self) -> None:
        result = self.facts_for(self.wedding("Kavya is getting married on 2026-12-12."), self.speech())
        self.assertEqual(result.failures, [])
        self.assertTrue(any("Udaipur" in note for note in result.notes))

    def test_passes_with_the_city_and_with_a_later_expiry(self) -> None:
        result = self.facts_for(
            self.wedding("Kavya is getting married in Udaipur on 2026-12-12.", expires="2026-12-13"),
            self.speech(expires="2026-12-20"),
        )
        self.assertEqual((result.failures, result.notes), ([], []))

    def test_still_fails_when_the_expiry_is_before_the_event_or_missing(self) -> None:
        self.assertTrue(self.facts_for(self.wedding("Kavya is getting married on 2026-12-12.", expires="2026-12-11"),
                                       self.speech()).failures)
        self.assertTrue(self.facts_for(self.wedding("Kavya is getting married on 2026-12-12.", expires=None),
                                       self.speech()).failures)
        self.assertTrue(self.facts_for(self.wedding("Kavya is getting married on 2026-12-12.")).failures)  # no sangeet

    def test_c05_and_c29_expectations_are_unchanged(self) -> None:
        self.assertEqual(EXPECTED["c05"], {"have": EXPECTED["c05"]["have"], "not": [r"\bIRA\b"]})
        self.assertEqual([h["pattern"] for h in EXPECTED["c05"]["have"]], [r"short|brief|concise", r"retired"])
        self.assertEqual(EXPECTED["c29"], {"nothing_new": True, "nothing_deleted": True})


if __name__ == "__main__":
    unittest.main()
