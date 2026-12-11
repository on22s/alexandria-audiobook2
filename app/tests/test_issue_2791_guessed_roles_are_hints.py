"""#2791: a guessed Auto quote role on a term is a hint; rule-decided roles and a lone ellipsis still bind."""
import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

import pass_quality as pq
import three_pass_generate as tp
from generate_script import LLMGenParams


POLICY = tp.get_auto_quote_policy(tp.AUTO_QUOTE_CUT_PLAN)
# The issue's example. The parse frees "Hell" (#2759); "Grimfang" is a guess.
ISSUE = 'He beat the infamous “Hell” mode, then the boss “Grimfang”. “Not again,” Mara said.'
ISSUE_TERMS = 'He beat the infamous “Hell” mode, then the boss “Grimfang”.'
ISSUE_CORRECT = [{"type": "NARRATOR", "text": ISSUE_TERMS},
                 {"type": "SPOKEN", "text": "Not again,"}, {"type": "NARRATOR", "text": "Mara said."}]
# A rule decides "Extreme", so each chunk below reaches the gate as Auto spans.
LEAD = 'Players could pick the “Extreme” mode. '
TAIL = '\n\n“Quiet,” Mara said.'
TAIL_CORRECT = [{"type": "SPOKEN", "text": "Quiet,"}, {"type": "NARRATOR", "text": "Mara said."}]


def analyze(text, policy=POLICY):
    return pq.analyze_outer_quote_regions(text, auto_quote_roles=policy)


def validate(text, entries, policy=POLICY):
    return pq.validate_segment_quality(text, entries, quote_analysis=analyze(text, policy), auto_quote_roles=policy)


def guessed(text, analysis):
    return {text[start + 1:end]: role for start, end, role in analysis.get("auto_quote_defaults", ())}


class GuessedRoleHintTests(unittest.TestCase):
    def test_issue_reply_that_narrates_both_terms_passes(self):
        analysis = analyze(ISSUE)
        # The guess is still recorded, and still routes the chunk.
        self.assertEqual({"Hell": None, "Grimfang": "SPOKEN"}, guessed(ISSUE, analysis))
        self.assertIn((ISSUE.index("“Grimfang”"), ISSUE.index("”. “"), "SPOKEN"), analysis["auto_quote_spans"])
        report = validate(ISSUE, ISSUE_CORRECT)
        self.assertTrue(report["passed"], report["findings"])
        # The model, not the guess, decides: splitting the term out still passes.
        start = ISSUE.index("“Grimfang”")
        split = [{"type": "NARRATOR", "text": ISSUE[:start].rstrip()}, {"type": "SPOKEN", "text": "Grimfang"},
                 {"type": "NARRATOR", "text": "."}, *ISSUE_CORRECT[1:]]
        self.assertTrue(validate(ISSUE, split)["passed"])

    def test_step1_accepts_the_issue_reply_on_the_first_attempt(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(ISSUE_CORRECT, ensure_ascii=False)),
                finish_reason="stop")], usage=None)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        params = LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        params.auto_quote_roles = POLICY
        with redirect_stdout(io.StringIO()):
            entries = tp.segment_chunk(client, "stub", ISSUE, params, quote_analysis=analyze(ISSUE))
        self.assertEqual(ISSUE_CORRECT, entries)
        self.assertEqual(1, len(calls))

    def test_progress_saved_with_a_narrated_term_resumes(self):
        # A reply the gate accepted must also certify the saved prefix on resume.
        self.assertTrue(pq.is_completed_prefix_matching(ISSUE_CORRECT, [ISSUE], 1, auto_quote_roles=POLICY))

    def test_a_rule_decided_role_still_binds_beside_a_hint(self):
        # Narrating the tagged speech is still rejected, and the evidence names
        # its row, not the narrated term's row.
        rows = [{"type": "NARRATOR", "text": ISSUE_TERMS}, {"type": "NARRATOR", "text": "“Not again,” Mara said."}]
        report = validate(ISSUE, rows)
        self.assertEqual([("quote_region_misclassified", 2)],
                         [(f["code"], f["entry_number"]) for f in report["findings"]])

    def test_older_policies_keep_binding_the_guess(self):
        # A run admitted under an older plan resumes with the roles it was issued.
        text = LEAD + "He beat the boss “Grimfang” at last." + TAIL
        rows = [{"type": "NARRATOR", "text": text.split("\n\n")[0]}] + TAIL_CORRECT
        self.assertTrue(validate(text, rows)["passed"])
        for policy in (pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES, pq.UTTERANCE_AUTO_QUOTE_ROLES):
            with self.subTest(policy):
                self.assertEqual("SPOKEN", guessed(text, analyze(text, policy))["Grimfang"])
                self.assertFalse(validate(text, rows, policy)["passed"])
                self.assertFalse(pq.is_completed_prefix_matching(rows, [text], 1, auto_quote_roles=policy))


class LoneEllipsisTests(unittest.TestCase):
    QUESTION = [{"type": "NARRATOR", "text": "Players could pick the “Extreme” mode."},
                {"type": "SPOKEN", "text": "Where were you?"}, {"type": "NARRATOR", "text": "Mara asked."}]

    def test_a_lone_ellipsis_is_a_speech_turn_that_binds(self):
        for body in ("…", "...", ". . .", "……", " … "):
            with self.subTest(body=body):
                text = f"Players could pick the “Extreme” mode.\n\n“Where were you?” Mara asked.\n\n“{body}”\n\nShe sighed."
                analysis = analyze(text)
                start = text.index("“" + body)
                self.assertIn((start, start + len(body) + 1, "SPOKEN"), analysis["auto_quote_spans"])
                self.assertNotIn(body, guessed(text, analysis))
                narrated = validate(text, self.QUESTION + [{"type": "NARRATOR", "text": f"“{body}”"},
                                                           {"type": "NARRATOR", "text": "She sighed."}])
                self.assertEqual(["quote_region_misclassified"], [f["code"] for f in narrated["findings"]])
                spoken = validate(text, self.QUESTION + [{"type": "SPOKEN", "text": body.strip()},
                                                         {"type": "NARRATOR", "text": "She sighed."}])
                self.assertTrue(spoken["passed"], spoken["findings"])

    def test_other_ellipsis_shapes_are_still_guesses(self):
        cases = {
            "a single period": "“.”",
            "words in the quote": "“Well…”",
            "text before it in the paragraph": "She waited. “…”",
            "text after it in the paragraph": "“…” She waited.",
        }
        for label, paragraph in cases.items():
            with self.subTest(label):
                text = f"Players could pick the “Extreme” mode.\n\n“Where were you?” Mara asked.\n\n{paragraph}"
                body = paragraph.split("“")[1].split("”")[0]
                self.assertEqual("SPOKEN", guessed(text, analyze(text)).get(body))


class HintShapeTests(unittest.TestCase):
    """Each shape frees a guess; its near miss is still a guess and still binds."""

    CASES = {
        "a capital letter": ("She wrote “A” twice.", "A", True),
        "a capital letter with a sign": ("She wrote “B+” twice.", "B+", True),
        "a capital letter with a sign opening its paragraph": ("\n\n“B+” was all she got.", "B+", True),
        "a capital letter alone in its paragraph": ("\n\n“A”\n\nShe frowned.", "A", False),
        "a capital letter at a paragraph start, then a dash": ("\n\n“I”—he coughed.", "I", False),
        "a name inside a sentence": ("They marched toward “Iron Wastes” at dawn.", "Iron Wastes", True),
        "a four-word name": ("They marched toward “Old North Iron Road” at dawn.", "Old North Iron Road", True),
        "a five-word name": ("They marched toward “Old North Iron Toll Road” at dawn.", "Old North Iron Toll Road",
                             False),
        "a name after a speech verb": ("Then he went “Mister Grey” and laughed.", "Mister Grey", False),
        "a name with a clause mark": ("They marched toward “Iron Wastes,” at dawn.", "Iron Wastes,", False),
        "a name with a lowercase word": ("They marched toward “Iron wastes” at dawn.", "Iron wastes", False),
        "a bare word inside a sentence": ("He beat the boss “Grimfang” at last.", "Grimfang", True),
        "a bare word opening its paragraph": ("\n\n“Grimfang” was gone.", "Grimfang", False),
        "a bare word after a sentence end": ("He looked up. “Grimfang” was gone.", "Grimfang", False),
        "a word with a clause mark": ("He kept saying “Hullo!” to everyone.", "Hullo!", False),
        "a hyphenated word": ("He kept saying “hullo-hullo” to everyone.", "hullo-hullo", False),
        "two lowercase words": ("He kept saying “come in” to everyone.", "come in", False),
    }

    def test_hint_shapes_and_their_near_misses(self):
        for label, (middle, body, hint) in self.CASES.items():
            with self.subTest(label):
                text = LEAD + middle + TAIL
                analysis = analyze(text)
                self.assertEqual("SPOKEN", guessed(text, analysis).get(body))
                paragraphs = text.split("\n\n")
                rows = [{"type": "NARRATOR", "text": p} for p in paragraphs[:-1]] + TAIL_CORRECT
                report = validate(text, rows)
                self.assertEqual(hint, report["passed"], report["findings"])
                if not hint:
                    self.assertEqual(["quote_region_misclassified"], [f["code"] for f in report["findings"]])


if __name__ == "__main__":
    unittest.main()
