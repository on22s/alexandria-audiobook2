"""#2759: a guessed Auto quote role on a term does not bind; roles with evidence still do."""
import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

import pass_quality as pq
import three_pass_generate as tp
from generate_script import LLMGenParams


POLICY = tp.get_auto_quote_policy(tp.AUTO_QUOTE_CUT_PLAN)
# The issue's repro: the rules decide "Extreme" and the tagged speech. Nothing
# decides "Hell", and it is a label inside the sentence.
REPRO = ('The game offered three modes. Players could pick the “Extreme” mode after one clear, '
         'and the infamous “Hell” mode after a second clear.\n\n“Not again,” Mara said.')
REPRO_CORRECT = [{"type": "NARRATOR", "text": REPRO.split("\n\n")[0]},
                 {"type": "SPOKEN", "text": "Not again,"}, {"type": "NARRATOR", "text": "Mara said."}]
LEAD = 'Players could pick the “Extreme” mode. '
TAIL = '\n\n“Quiet,” Mara said.'


def analyze(text, policy=POLICY):
    return pq.analyze_outer_quote_regions(text, auto_quote_roles=policy)


def get_role(text, analysis, body):
    return next(role for start, end, role in analysis["auto_quote_spans"] if text[start + 1:end] == body)


def validate(text, entries, analysis=None):
    return pq.validate_segment_quality(text, entries, quote_analysis=analysis or analyze(text),
                                       auto_quote_roles=POLICY)


def narrate(text):
    """The reply the gate exists to stop: every line narrated, quote marks kept."""
    return [{"type": "NARRATOR", "text": paragraph} for paragraph in text.split("\n\n")]


class GuessedTermRoleTests(unittest.TestCase):
    def test_issue_repro_passes_and_the_guess_is_recorded(self):
        analysis = analyze(REPRO)
        self.assertEqual("NARRATOR", get_role(REPRO, analysis, "Extreme"))
        self.assertIsNone(get_role(REPRO, analysis, "Hell"))
        self.assertEqual("SPOKEN", get_role(REPRO, analysis, "Not again,"))
        start = REPRO.index("“Hell”")
        self.assertEqual(((start, start + 5, None),), analysis["auto_quote_defaults"])
        report = validate(REPRO, REPRO_CORRECT, analysis)
        self.assertTrue(report["passed"], report["findings"])
        # The model, not the guess, decides the label. Splitting it out still passes.
        split = [{"type": "NARRATOR", "text": REPRO[:start].rstrip()}, {"type": "SPOKEN", "text": "Hell"},
                 {"type": "NARRATOR", "text": REPRO[start + 7:].split("\n\n")[0]}, *REPRO_CORRECT[1:]]
        self.assertTrue(validate(REPRO, split, analysis)["passed"])
        self.assertEqual("auto_quote_role_undecided",
                         tp.quote_regions_decision("auto", REPRO, analysis, auto_quote_roles=POLICY,
                                                   with_reason=True)[2])

    def test_narrating_the_tagged_speech_still_fails(self):
        report = validate(REPRO, narrate(REPRO))
        self.assertFalse(report["passed"])
        self.assertEqual(["quote_region_misclassified"], [f["code"] for f in report["findings"]])

    def test_another_term_inside_a_noun_phrase_is_left_to_the_model(self):
        text = LEAD + "Then came the usual “Not again” chant from the back row." + TAIL
        analysis = analyze(text)
        self.assertIsNone(get_role(text, analysis, "Not again"))
        self.assertIn(None, [role for _, _, role in analysis["auto_quote_defaults"]])

    def test_clause_shaped_guesses_still_bind(self):
        cases = {
            "ends a clause": ("Then came the usual “Not again!” chant from the back row.", "Not again!"),
            "breaks off with a dash": ("Then came the captain’s “we hold the line until—” speech.",
                                       "we hold the line until—"),
            "ends a clause inside emphasis": ("The bear made the usual “_Help!_” noises in the jar.", "_Help!_"),
            "holds a clause break": ("They gave the usual “Oh, help” chant from the back row.", "Oh, help"),
            "ends a sentence": ("They gave the usual “We lose again.” chant from the back row.", "We lose again."),
            "ends a sentence inside emphasis": ("They gave the usual “_We lose again._” chant from the back row.",
                                                "_We lose again._"),
        }
        for label, (middle, body) in cases.items():
            with self.subTest(label):
                self.assert_guess_binds(LEAD + middle + TAIL, body)

    def test_guesses_outside_a_noun_phrase_still_bind(self):
        cases = {
            "no article before it": ("He kept saying “Hullo” to everyone.", "Hullo"),
            "a comma before it": ("He paused, “Ugh” on his lips, and left.", "Ugh"),
            "a possessive before it": ("He gave his usual “Not again” chant from the back row.", "Not again"),
            "a verb after it": ("A sharp “Come in” followed.", "Come in"),
            "a preposition after it": ("The sound of “Eleanor” in the hall woke him.", "Eleanor"),
            "a particle after it": ("They heard a sharp “Hullo” to everyone.", "Hullo"),
            "a conjunction after it": ("She gave the old “Hello” or a nod to everyone.", "Hello"),
            "an adverb after it": ("She gave the old “Hello” cheerfully to everyone.", "Hello"),
        }
        for label, (middle, body) in cases.items():
            with self.subTest(label):
                self.assert_guess_binds(LEAD + middle + TAIL, body)

    def assert_guess_binds(self, text, body):
        analysis = analyze(text)
        start = text.index("“" + body)
        self.assertEqual("SPOKEN", get_role(text, analysis, body))
        self.assertIn((start, start + len(body) + 1, "SPOKEN"), analysis["auto_quote_defaults"])
        self.assertFalse(validate(text, narrate(text), analysis)["passed"])

    def test_term_shaped_roles_with_evidence_still_bind(self):
        cases = {
            "grounded speech verb": ("Mara whispered “Hell” and left the room.", "Hell"),
            "older rules' speech verb inside a noun phrase": ("Then Tom said the word “Hell” twice.", "Hell"),
            "opens its paragraph": ("The door opened.\n\n“Ugh”\n\nNobody answered.", "Ugh"),
        }
        for label, (middle, body) in cases.items():
            with self.subTest(label):
                text = LEAD + middle + TAIL
                analysis = analyze(text)
                self.assertEqual("SPOKEN", get_role(text, analysis, body))
                self.assertNotIn(text.index("“" + body),
                                 [start for start, _, _ in analysis.get("auto_quote_defaults", ())])
                self.assertFalse(validate(text, narrate(text), analysis)["passed"])

    def test_saved_policies_keep_binding_the_guess(self):
        # A run admitted under an older plan resumes with the roles it was issued.
        analysis = analyze(REPRO, pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES)
        self.assertEqual("SPOKEN", get_role(REPRO, analysis, "Hell"))
        self.assertFalse(pq.validate_segment_quality(
            REPRO, REPRO_CORRECT, quote_analysis=analysis,
            auto_quote_roles=pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES)["passed"])

    def test_progress_saved_with_the_guess_still_resumes(self):
        # Before #2759 every role here was the default, so the marks settled the chunk.
        text = "The players picked the infamous “Hell” mode after a clear.\n\n“Not again,” Mara said."
        saved = [{"type": "NARRATOR", "text": "The players picked the infamous"},
                 {"type": "SPOKEN", "text": "Hell"}, {"type": "NARRATOR", "text": "mode after a clear."},
                 {"type": "SPOKEN", "text": "Not again,"}, {"type": "NARRATOR", "text": "Mara said."}]
        self.assertIsNone(get_role(text, analyze(text), "Hell"))
        self.assertTrue(pq.is_completed_prefix_matching(saved, [text], 1, auto_quote_roles=POLICY))

    def test_step1_accepts_the_correct_reply_on_the_first_attempt(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(REPRO_CORRECT, ensure_ascii=False)),
                finish_reason="stop")], usage=None)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        params = LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        params.auto_quote_roles = POLICY
        with redirect_stdout(io.StringIO()):
            entries = tp.segment_chunk(client, "stub", REPRO, params, quote_analysis=analyze(REPRO))
        self.assertEqual(REPRO_CORRECT, entries)
        self.assertEqual(1, len(calls))


class DisputedSpanFindingTests(unittest.TestCase):
    def test_finding_names_the_row_and_the_quote(self):
        entries = [{"type": "NARRATOR", "text": REPRO.split("\n\n")[0]},
                   {"type": "NARRATOR", "text": "“Not again,” Mara said."}]
        findings = validate(REPRO, entries)["findings"]
        start = REPRO.index("“Not again,”")
        self.assertEqual([{
            "code": "quote_region_misclassified", "entry_number": 2,
            "message": "Preserve the source text and order, keeping spoken quotations separate from narration.",
            "quote_span": "“Not again,”", "quote_offset": start, "quote_role": "SPOKEN"}], findings)

    def test_finding_in_narration_names_the_row_without_a_quote(self):
        entries = [{"type": "NARRATOR", "text": REPRO.split("\n\n")[0]}, {"type": "SPOKEN", "text": "Not again,"},
                   {"type": "SPOKEN", "text": "Mara said."}]
        findings = validate(REPRO, entries)["findings"]
        self.assertEqual(3, findings[0]["entry_number"])
        self.assertNotIn("quote_span", findings[0])

    def test_finding_names_the_last_row_when_the_rows_run_out(self):
        first, second = REPRO.split("\n\n")[0].split(", and ")
        entries = [{"type": "NARRATOR", "text": first + ","}, {"type": "NARRATOR", "text": "and " + second}]
        findings = pq._get_auto_quote_role_findings(REPRO, entries, analyze(REPRO)["auto_quote_spans"])
        self.assertEqual(2, findings[0]["entry_number"])
        self.assertEqual("“Not again,”", findings[0]["quote_span"])

    def test_long_quote_is_cut_to_the_limit(self):
        body = " ".join(["word"] * 40) + "."
        text = LEAD + "She read “" + body + "” aloud." + TAIL
        analysis = analyze(text)
        start = text.index("“" + body)
        spans = [(s, e, "SPOKEN" if s == start else r) for s, e, r in analysis["auto_quote_spans"]]
        entries = [{"type": "NARRATOR", "text": text.split("\n\n")[0]}, *narrate(text)[1:]]
        finding = pq._get_auto_quote_role_findings(text, entries, spans)[0]
        self.assertEqual(pq.SEGMENT_QUOTE_SPAN_CHARS, len(finding["quote_span"]))
        self.assertEqual(start, finding["quote_offset"])


if __name__ == "__main__":
    unittest.main()
