"""#2735: Auto quote roles accept multi-paragraph speech and never certify unverified chunks."""
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pass_quality as pq
import three_pass_generate as tp
from generate_script import LLMGenParams
from routers import script
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads
import ruijerd_script_recovery_admission
import sylphiette_segment_step
import badigadi_artifacts
import badigadi_llm
import generate_script
from tests.refactor_patch_helpers import patch_family


POLICY = tp.get_auto_quote_policy(tp.NATIVE_AUTO_QUOTE_PLAN)
TAIL = 'He was known as “the Butcher” in the north. “Run,” Mara said.'
REPRO_LONG = '“We walked for days.\n\n“Then we stopped,” Tom said.\n\n' + TAIL
# A comma before the stray mark: #2807 reads `stop.“` before a blank line as a closer.
WRONG_WAY_REPAIRED = 'He said “wait,” and then “stop,“\n\n' + TAIL
WRONG_WAY_ZERO_REPAIRS = 'He said “stop.“ and “Run,” Mara said.'
NARRATION = 'The rain kept on through the night. Nobody in the house slept much at all.'
STYLES = (("curly", "“", "”"), ("straight", '"', '"'), ("full-width", "＂", "＂"), ("guillemet", "«", "»"),
          ("corner", "「", "」"), ("german", "„", "“"), ("polish", "„", "”"))


def spoken(text):
    return {"type": "SPOKEN", "text": text}


def narrator(text):
    return {"type": "NARRATOR", "text": text}


def analyze(text, **kwargs):
    return pq.analyze_outer_quote_regions(text, auto_quote_roles=POLICY, **kwargs)


def decide(text, analysis):
    return tp.quote_regions_decision("auto", text, analysis, auto_quote_roles=POLICY, with_reason=True)


def get_roles(text, analysis):
    return [(text[start + 1:end], role) for start, end, role in analysis.get("auto_quote_spans", ())]


def continued(text):
    """-> the continuation reading's intervals and the marks it skipped."""
    marks = []
    return pq._paired_quote_intervals(text, 0, len(text), marks), marks


def get_main_reading(text, single_spans, auto_quote_roles, before, after, *, abstention_sink=None, **_later_options):
    """The Auto reading of every build before #2735: strict pairing, else no spans, and none of the later options."""
    paired = pq._paired_quote_intervals(text, 0, len(text))
    spans = None if paired is None else pq._get_auto_quote_spans(
        text, paired, single_spans, auto_quote_roles, before, after, abstention_sink=abstention_sink)
    return {"auto_quote_spans": spans} if spans else {}


class UnpairedQuoteAutoRolesTests(unittest.TestCase):
    def test_issue_2735_repro_short_and_long_never_certified_by_old_rule(self):
        params = LLMGenParams(segmentation="auto", auto_quote_roles=POLICY)
        for label, text in (("short", TAIL), ("long_multi_paragraph", REPRO_LONG)):
            with self.subTest(case=label):
                analysis = analyze(text)
                self.assertFalse(analysis.get("auto_quote_unverified"))
                roles = get_roles(text, analysis)
                self.assertIn(("the Butcher", "NARRATOR"), roles)
                self.assertIn(("Run,", "SPOKEN"), roles)
                self.assertEqual((None, None, "auto_quote_roles_disagree"), decide(text, analysis))
                # The marks' own split voices "the Butcher" and must fail the gate.
                self.assertFalse(
                    tp.validate_segment_for_params(text, analysis["regions"], params, analysis)["passed"])

        # A truthful reply passes with the speech in one row or one row per paragraph.
        analysis = analyze(REPRO_LONG)
        tail = [narrator("Tom said.\n\nHe was known as “the Butcher” in the north."), spoken("Run,"),
                narrator("Mara said.")]
        for speech in ([spoken("We walked for days."), spoken("Then we stopped,")],
                       [spoken("We walked for days.\n\nThen we stopped,")]):
            with self.subTest(rows=len(speech)):
                self.assertTrue(
                    tp.validate_segment_for_params(REPRO_LONG, speech + tail, params, analysis)["passed"])

    def test_multi_paragraph_convention_gets_correct_spans_in_2_and_3_paragraph_forms(self):
        for name, o, c in STYLES:
            two_para = f"{o}First paragraph.\n\n{o}Second paragraph,{c} Tom said."
            three_para = f"{o}First paragraph.\n\n{o}Second paragraph.\n\n  {o}Third paragraph,{c} Tom said."
            for form, speech in (("2-para", two_para), ("3-para", three_para)):
                close = speech.rindex(c)
                reopened = [index for index in range(1, close) if speech[index] == o]
                # A straight 3-paragraph speech has an even number of marks, so the
                # strict pairing still balances by misreading the second opener as a
                # closer, while Auto now reads the reopening marks as continuing
                # the speech (#3260).
                self_paired_three = o in pq._SELF_PAIRED and form == "3-para"
                with self.subTest(style=name, form=form):
                    self.assertEqual(([(0, close)], reopened), continued(speech))
                    strict = pq._paired_quote_intervals(speech, 0, len(speech))
                    if self_paired_three:
                        self.assertEqual([(0, reopened[0]), (reopened[1], close)], strict)
                    else:
                        self.assertIsNone(strict)

                    # An all-SPOKEN speech needs no roles and certifies as before.
                    plain = analyze(speech)
                    self.assertNotIn("auto_quote_spans", plain)
                    self.assertFalse(plain.get("auto_quote_unverified"))
                    self.assertEqual((plain["regions"], "quote_presegmented"), decide(speech, plain)[:2])

                    # Followed by a quoted name, Auto reads every quote and asks the model.
                    # German marks share `“` with the name's English pair, so there
                    # the strict stack can also balance the 3-paragraph form.
                    with_term = speech + "\n\n" + TAIL
                    analysis = analyze(with_term)
                    if not self_paired_three and pq._paired_quote_intervals(with_term, 0, len(with_term)) is not None:
                        self.assertTrue(o == "„" and form == "3-para")
                        self.assertTrue(analysis["auto_quote_unverified"])
                        self.assertEqual((None, None, "auto_quote_unverified"), decide(with_term, analysis))
                        continue
                    self.assertFalse(analysis.get("auto_quote_unverified"))
                    self.assertTrue(analysis["auto_quote_strict_unbalanced"])
                    self.assertEqual(tuple(reopened), analysis["auto_quote_continuations"])
                    self.assertEqual((0, close, "SPOKEN"), analysis["auto_quote_spans"][0])
                    self.assertIn(("the Butcher", "NARRATOR"), get_roles(with_term, analysis))
                    self.assertEqual((None, None, "auto_quote_roles_disagree"), decide(with_term, analysis))

        # Without a blank line, with text before the mark, or with no closer, it is no continuation.
        for bad in ('“First line.\n“Second line,” Tom said.',
                    '“First paragraph.\n\nHe added “Second paragraph,” Tom said.',
                    '“First paragraph.\n\n“Second paragraph without closer.'):
            with self.subTest(bad=bad):
                self.assertIsNone(continued(bad)[0])
                self.assertEqual((None, None), decide(bad, analyze(bad))[:2])

    def test_the_default_pairing_is_strict(self):
        """Callers that never asked for the continuation reading keep the old stack."""
        for text in ('“A.\n\n“B,” he said.', '"A.\n\n"B," he said.', '「A。\n\n「B」と言った。'):
            with self.subTest(text=text):
                self.assertIsNone(pq._paired_quote_intervals(text, 0, len(text)))
                self.assertFalse(pq._has_balanced_inner_quotes(text, 0, len(text)))
                self.assertIsNotNone(continued(text)[0])
        self.assertIsNone(pq._paired_quote_intervals('The plank was 8” long. “Go.”', 0, 28))

    def test_a_missing_closer_is_never_read_as_a_continued_speech(self):
        """H1: the continuation reading must not certify a speech that lost its closer."""
        cases = {
            # The open paragraph is followed by narration, so the next mark closes it.
            "straight_then_narration": '"We walked.\n\n"Open the gate!\n\nHe was known as "the Butcher" in the '
                                       'north.\n\n"Run," Elin said.',
            "full_width_then_narration": '＂We walked.\n\n＂Open the gate!\n\nHe was known as ＂the Butcher＂ in '
                                         'the north.\n\n＂Run,＂ Elin said.',
            "curly_then_narration": '“We walked.\n\n“Open the gate!\n\nHe was known as “the Butcher” in the '
                                    'north.\n\n“Run,” Elin said.',
            # Every paragraph opens with a mark, but the strict stack balances too.
            "straight_missing_closer": '"Stay close, Bob said.\n\n"He told us, \'Go on,\' and left\n\n"Run," Bob '
                                       'added. "Keep moving."',
            "straight_closer_in_narration": '"A.\n\n"B.\n\nHe said "X.',
            "curly_closer_in_narration": '“A.\n\n“B.\n\nHe said X.”',
        }
        for label, text in cases.items():
            with self.subTest(case=label):
                analysis = analyze(text)
                self.assertTrue(analysis["auto_quote_unverified"])
                self.assertEqual((None, None, "auto_quote_unverified"), decide(text, analysis))
                # The gate keeps the spans the strict pairing gave before #2735.
                with patch_family(PASS_QUALITY_FAMILY, "_get_auto_quote_reading", side_effect=get_main_reading):
                    main = analyze(text)
                self.assertEqual(main.get("auto_quote_spans"), analysis.get("auto_quote_spans"))

    def test_a_speech_that_never_reopens_is_read_as_before(self):
        """A quoted verse or letter keeps its blank lines; only a reopened speech must reopen each one."""
        for text in ('“They must go by post.\n\nTo the Right Foot, near the Fender.\n\nOh dear, what nonsense!” '
                     'she said. He was known as “the Butcher”.',
                     '"From far, from eve and morning,\n\nHere am I.\n\nWe both know this," he said.'):
            with self.subTest(text=text):
                strict = pq._paired_quote_intervals(text, 0, len(text))
                self.assertIsNotNone(strict)
                self.assertEqual((strict, []), continued(text))
                analysis = analyze(text)
                self.assertNotIn("auto_quote_unverified", analysis)
                self.assertNotIn("auto_quote_strict_unbalanced", analysis)
                with patch_family(PASS_QUALITY_FAMILY, "_get_auto_quote_reading", side_effect=get_main_reading):
                    main = analyze(text)
                if text.startswith('"'):
                    self.assertEqual({**main, "auto_quote_straight_defaults": [(0, text.rindex('"'), "SPOKEN")]},
                                     analysis)
                else:
                    self.assertEqual(main, analysis)
        # Once it reopens, a paragraph without the mark means a closer went missing.
        text = '“A.\n\n“B.\n\nC.\n\n“D,” he said.'
        self.assertIsNone(continued(text)[0])

    def test_a_deferred_chunk_keeps_the_strict_spans_for_the_gate(self):
        """M1: the continuation reading failing must not drop the spans the gate had."""
        text = '＂Stay close,\n\n＂Run,\n\nThe notice read: “Keep clear.”'
        analysis = analyze(text)
        self.assertTrue(analysis["auto_quote_unverified"])
        self.assertIn(("Keep clear.", "NARRATOR"), get_roles(text, analysis))
        rows = [spoken("Stay close,"), spoken("Run,"), spoken("The notice read: Keep clear.")]
        quality = pq.validate_segment_quality(text, rows, auto_quote_roles=POLICY)
        self.assertFalse(quality["passed"])
        self.assertIn("quote_region_misclassified", {finding["code"] for finding in quality["findings"]})

    def test_rows_drop_the_reopening_marks_like_the_outer_ones(self):
        analysis = analyze(REPRO_LONG)
        spans, marks = analysis["auto_quote_spans"], analysis["auto_quote_continuations"]
        tail = [narrator("Tom said.\n\nHe was known as “the Butcher” in the north."), spoken("Run,"),
                narrator("Mara said.")]
        for speech, expected in (("We walked for days.\n\nThen we stopped,", True),
                                 ("We walked for days.\n\n“Then we stopped,", False),
                                 ("We walked for days.\n\nThen “we stopped,", False)):
            with self.subTest(speech=speech):
                rows = [spoken(speech)] + tail
                self.assertEqual(expected, pq.matches_auto_quote_roles(REPRO_LONG, rows, spans, marks))
        # Without the offsets a dropped mark is a missing word.
        self.assertFalse(pq.matches_auto_quote_roles(
            REPRO_LONG, [spoken("We walked for days.\n\nThen we stopped,")] + tail, spans))
        # Only the recorded offsets are skipped: a nested mark of the same kind is a word.
        nested = '“He said “go” and left,” Tom said. He was known as “the Butcher” there.'
        analysis = analyze(nested)
        self.assertEqual([("He said “go” and left,", "SPOKEN"), ("the Butcher", "NARRATOR")],
                         get_roles(nested, analysis))
        rest = [narrator("Tom said. He was known as “the Butcher” there.")]
        for speech, expected in (("He said “go” and left,", True), ("He said go” and left,", False)):
            with self.subTest(speech=speech):
                self.assertEqual(expected, pq.matches_auto_quote_roles(
                    nested, [spoken(speech)] + rest, analysis["auto_quote_spans"],
                    analysis.get("auto_quote_continuations", ())))

    def test_the_reopening_marks_are_skipped_wherever_rows_are_matched(self):
        """The decision, the gate and the repair all skip the same recorded marks."""
        agreed = '“We walked.\n\n“Then we stopped,” Tom said. The sign read ‘Keep out’ on the door.'
        analysis = analyze(agreed)
        self.assertEqual([("We walked.\n\n“Then we stopped,", "SPOKEN"), ("Keep out", "NARRATOR")],
                         get_roles(agreed, analysis))
        self.assertEqual((analysis["regions"], "quote_presegmented", "auto_quote_roles_agree"),
                         decide(agreed, analysis))

        # A truthful model reply for the repro survives the deterministic repair unchanged.
        truth = [spoken("We walked for days.\n\nThen we stopped,"),
                 narrator("Tom said.\n\nHe was known as “the Butcher” in the north."), spoken("Run,"),
                 narrator("Mara said.")]
        params = LLMGenParams(segmentation="auto", auto_quote_roles=POLICY)

        def create(**_kwargs):
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(truth)), finish_reason="stop")], usage=None)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with tempfile.TemporaryDirectory() as logs, patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=os.path.join(logs, "responses.log")):
            out = sylphiette_segment_step._call_segment(client, "fixture", REPRO_LONG, "Segment.", REPRO_LONG, params, "SEGMENT", 0,
                                   None, quote_analysis=analyze(REPRO_LONG))
        self.assertEqual(truth, out)

    def test_only_the_marks_the_reading_recorded_are_skipped(self):
        """A nested opener in a continued speech, and a NARRATOR quote's kept marks, stay in the rows."""
        nested = '“We walked.\n\n“He told us, “Go on,” and left,” Tom said. He was known as “the Butcher” in the north.'
        analysis = analyze(nested)
        self.assertEqual((13,), analysis["auto_quote_continuations"])
        self.assertTrue(pq.matches_auto_quote_roles(
            nested, [spoken("We walked.\n\nHe told us, “Go on,” and left,"),
                     narrator("Tom said. He was known as “the Butcher” in the north.")],
            analysis["auto_quote_spans"], analysis["auto_quote_continuations"]))

        sign = "The sign read: “Keep clear.\n\n“No entry.” Tom left."
        analysis = analyze(sign)
        self.assertEqual([("Keep clear.\n\n“No entry.", "NARRATOR")], get_roles(sign, analysis))
        self.assertTrue(pq.matches_auto_quote_roles(
            sign, [narrator(sign)], analysis["auto_quote_spans"], analysis["auto_quote_continuations"]))
        self.assertTrue(pq.validate_segment_quality(sign, [narrator(sign)], analysis, auto_quote_roles=POLICY)["passed"])

    def test_a_saved_grounded_policy_repair_skips_the_reopening_marks(self):
        """A saved non-attached policy checks the repaired rows, skipping the recorded marks."""
        policy = pq.GROUNDED_AUTO_QUOTE_ROLES
        self.assertFalse(pq.is_attached_auto_quote_policy(policy))
        analysis = pq.analyze_outer_quote_regions(REPRO_LONG, auto_quote_roles=policy)
        self.assertEqual((22,), analysis["auto_quote_continuations"])
        truth = [spoken("We walked for days.\n\nThen we stopped,"),
                 narrator("Tom said.\n\nHe was known as “the Butcher” in the north."), spoken("Run,"),
                 narrator("Mara said.")]
        params = LLMGenParams(segmentation="auto", auto_quote_roles=policy)

        def create(**_kwargs):
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(truth)), finish_reason="stop")], usage=None)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with tempfile.TemporaryDirectory() as logs, patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=os.path.join(logs, "responses.log")):
            out = sylphiette_segment_step._call_segment(client, "fixture", REPRO_LONG, "Segment.", REPRO_LONG, params, "SEGMENT", 0,
                                   None, quote_analysis=analysis)
        self.assertEqual(truth, out)

    def test_the_continuation_reading_counts_only_where_it_is_the_only_one(self):
        """Each reading guard decides which pairing Auto may certify."""
        # One reading nests `“The plank was 8”`, the other continues the
        # speech and reads `8”` as inches. Both close at the same marks, and
        # the chunk is still unverified, with the strict reading's spans.
        both = '“We walked.\n\n“The plank was 8” long.” Tom said. He was known as “the Butcher” in the north.'
        analysis = analyze(both)
        self.assertEqual((None, None, "auto_quote_unverified"), decide(both, analysis))
        self.assertNotIn("auto_quote_continuations", analysis)
        self.assertEqual([("We walked.\n\n“The plank was 8” long.", "SPOKEN"), ("the Butcher", "NARRATOR")],
                         get_roles(both, analysis))
        # A curly mark opening a paragraph inside straight speech is nested,
        # and a number-ended speech closes at its `”` by the shared predicate.
        # Each pairs as the strict stack does, so Auto reads it.
        for text, first in (('"We walked.\n\n“North” was the word," Tom said. He was known as “the Butcher” there.',
                             'We walked.\n\n“North” was the word,'),
                            ("“I am 12” she said. He was known as “the Butcher” in the north.", "I am 12")):
            with self.subTest(text=text):
                analysis = analyze(text)
                self.assertNotIn("auto_quote_unverified", analysis)
                self.assertEqual([(first, "SPOKEN"), ("the Butcher", "NARRATOR")], get_roles(text, analysis))
                self.assertEqual((None, None, "auto_quote_roles_disagree"), decide(text, analysis))
        # The second opener starts a Polish speech, so the English notice
        # no longer needs a repair (#2473). Its role still requires the model.
        notice = "The notice read: “Keep clear.” „Wait!” Tavi replied."
        self.assertEqual([], analyze(notice)["repairs"])
        self.assertEqual((None, None, "auto_quote_roles_disagree"), decide(notice, analyze(notice)))
        # A repaired chunk is unverified even when its marks pair.
        repaired = "“Wait. “No!” he said.”"
        analysis = analyze(repaired)
        self.assertEqual(["inferred_missing_close_quote"], [r["code"] for r in analysis["repairs"]])
        self.assertIsNotNone(pq._paired_quote_intervals(repaired, 0, len(repaired)))
        self.assertEqual((None, None, "auto_quote_unverified"), decide(repaired, analysis))

    def test_nested_marks_at_a_paragraph_start_open_a_level(self):
        """Only a mark at depth one continues a speech; a deeper one is nested."""
        for text in ('“He said "go.\n\n"Now," and left,” Tom said. He was “the Butcher”.',
                     '「彼は「行け。\n\n「今」と言った」と彼は言った。「肉屋」',
                     '„Er sagte „geh.\n\n„Jetzt“ und ging“, sagte er. „Ja“',
                     '"He said “go.\n\n“Now,” and left," Tom said. He was "the Butcher".'):
            with self.subTest(text=text):
                self.assertEqual([], continued(text)[1])
                analysis = analyze(text)
                self.assertNotIn("auto_quote_continuations", analysis)

    def test_inch_marks_do_not_send_clean_chunks_to_the_model(self):
        """L1: a curly inch mark reads as the analyzer reads it."""
        outside = 'The plank was 8” long. “Open the gate!” Tavi said.'
        analysis = analyze(outside)
        self.assertNotIn("auto_quote_unverified", analysis)
        self.assertEqual("quote_presegmented", decide(outside, analysis)[1])
        inside = '“The plank is 8” long,” Tavi said. He was known as “the Butcher” there.'
        analysis = analyze(inside)
        self.assertNotIn("auto_quote_unverified", analysis)
        self.assertEqual([("The plank is 8” long,", "SPOKEN"), ("the Butcher", "NARRATOR")],
                         get_roles(inside, analysis))
        self.assertEqual((None, None, "auto_quote_roles_disagree"), decide(inside, analysis))
        # A digit before the speech's own closer still closes it.
        closer = '“Count to 6” she said. He was known as “the Butcher” there.'
        self.assertEqual([("Count to 6", "SPOKEN"), ("the Butcher", "NARRATOR")],
                         get_roles(closer, analyze(closer)))

    def test_a_digit_before_a_nested_closer_is_no_inch_mark(self):
        """#2773: the inch skip reads only an outer or a first-level `”`.

        Inside a nested quotation the `”` after `8` closes it. Skipping it
        would pair the marks as one speech and certify that split; the marks
        have two readings, so Auto asks the model.
        """
        text = '“He said “it was 8” long” and left,” Tom said.'
        analysis = analyze(text)
        self.assertTrue(analysis["auto_quote_unverified"])
        self.assertNotIn("auto_quote_spans", analysis)
        self.assertEqual((None, None, "auto_quote_unverified"), decide(text, analysis))

    def test_a_blank_line_is_dialogue_spans_blank_line(self):
        """L2: whitespace-only and CRLF blank lines start a paragraph, as in #2709."""
        for blank in ("\n \n", "\n\t\n", "\r\n\r\n", "\n\n\n", "\n\xa0\n", "\u2028\u2028", "\u2029"):
            text = f"“We walked.{blank}“Then we stopped,” Tom said. He was known as “the Butcher” in the north."
            with self.subTest(blank=blank):
                self.assertTrue(pq._is_paragraph_continuation_opener(text, text.index("“", 1)))
                analysis = analyze(text)
                self.assertEqual([], analysis["repairs"])
                self.assertIn(("the Butcher", "NARRATOR"), get_roles(text, analysis))
                self.assertEqual((None, None, "auto_quote_roles_disagree"), decide(text, analysis))
        for text, index in (("A“", 1), ("A\n“", 2), ("A\n\nB “", 4), ("A\u2028“", 2)):
            with self.subTest(text=text):
                self.assertFalse(pq._is_paragraph_continuation_opener(text, index))
        self.assertTrue(pq._is_paragraph_continuation_opener("  “", 2))

    def test_every_blank_line_splits_the_regions_as_a_plain_one_does(self):
        """L2: the analyzer's lookahead and row split stop at the same blank line."""
        polish = "They called him „the Scout” then.\n\n„Stay close,” Mara asked."
        speech = "»Stay close,\n\n»We walked for days.« Dan asked."
        expected = {
            polish: [narrator("They called him"), spoken("the Scout"), narrator("then."),
                     spoken("Stay close,"), narrator("Mara asked.")],
            speech: [spoken("Stay close,"), spoken("We walked for days."), narrator("Dan asked.")],
        }
        for text, rows in expected.items():
            for blank in ("\n\n", "\n \n", "\n\t\n", "\r\n\r\n"):
                variant = text.replace("\n\n", blank)
                with self.subTest(text=variant):
                    analysis = analyze(variant)
                    self.assertEqual(rows, [{"type": r["type"], "text": r["text"]} for r in analysis["regions"]])
                    if text == polish:
                        # The nickname is a hint across every blank line (#3076).
                        self.assertEqual((None, None, "auto_quote_role_undecided"), decide(variant, analysis))
                        narrated = [narrator("They called him „the Scout” then."), *rows[3:]]
                        for reply in (rows, narrated):
                            self.assertTrue(pq.validate_segment_quality(
                                variant, reply, quote_analysis=analysis, auto_quote_roles=POLICY)["passed"])
                    else:
                        self.assertEqual((analysis["regions"], "quote_presegmented"), decide(variant, analysis)[:2])

    def test_the_reading_confirmations_read_only_the_prior_paragraph(self):
        """#2773: a rival in an earlier paragraph never blocks a reader's voice.

        Both confirmations keep only the paragraph before the reading clause,
        and every blank line `dialogue_spans.BLANK_LINE` reads ends it, not
        only a bare `\\n\\n`. In the same paragraph the rival still blocks.
        """
        def subjects(lead, policy):
            grammar = pq._AUTO_READING_GRAMMARS[policy]
            words = grammar.lead.search(lead)["subjects"]
            found, position = [], 0
            while position < len(words):
                subject = grammar.subject.match(words, position)
                found.append(subject)
                joined = pq._AUTO_CONJUNCTION.match(words, subject.end())
                position = joined.end() if joined else subject.end()
            return found

        guard = subjects("The guard read: ", True)
        guards = subjects("The guards read: ", pq.BOUND_AUTO_QUOTE_ROLES)
        for blank in ("\n\n", "\n \n", "\n\t\n", "\r\n\r\n"):
            with self.subTest(blank=blank):
                self.assertEqual("SPOKEN", pq._get_auto_reader_confirmation(
                    guard, f"Another guard waited.{blank}", "His voice carried.",
                    adjacent=False, grounded=False, body="Wait!"))
                self.assertEqual("SPOKEN", pq._get_auto_bound_confirmation(
                    guards, f"The musicians waited.{blank}",
                    "Their voices carried through the chapel."))
        self.assertIsNone(pq._get_auto_reader_confirmation(
            guard, "Another guard waited. ", "His voice carried.",
            adjacent=False, grounded=False, body="Wait!"))
        self.assertIsNone(pq._get_auto_bound_confirmation(
            guards, "The musicians waited. ", "Their voices carried through the chapel."))

        # The public analyzer reaches both helpers once a sentence sits
        # between the blank line and the reading clause (Q-E score 2, N1).
        public = (
            (True, "Another guard waited.{}It was dark. The guard read: “Wait!” His voice carried."),
            (pq.BOUND_AUTO_QUOTE_ROLES,
             "The musicians waited.{}It was dark. The guards read: “Wait!” Their voices carried through the chapel."),
        )
        for policy, shape in public:
            settled = "auto_quote_roles_skipped_no_auto_quote_spans"
            for blank, reason in (("\n \n", settled), ("\n\t\n", settled),
                                  ("\r\n\r\n", settled), ("\n", "auto_quote_role_undecided")):
                text = shape.format(blank)
                with self.subTest(policy=policy, blank=blank):
                    analysis = pq.analyze_outer_quote_regions(text, auto_quote_roles=policy)
                    decision = tp.quote_regions_decision(
                        "auto", text, analysis, auto_quote_roles=policy, with_reason=True)
                    self.assertEqual(reason, decision[-1])

    def test_wrong_way_closer_and_crossing_boundaries_defer_to_model(self):
        cases = (
            ("repaired_wrong_way", WRONG_WAY_REPAIRED, False),
            ("zero_repair_wrong_way", WRONG_WAY_ZERO_REPAIRS, False),
            ("wrong_way_plus_double_closer", 'He said “stop.“\n\n“Run,”” Mara said.', False),
            ("wrong_way_open_end_with_prior_quotes", TAIL + '\n\nHe said “wait,” and then “stop.“', True),
            ("wrong_way_open_end_alone", 'He said “stop.“', True),
            ("crossing_single_double", '‘Hello “world’ there” Tom said.', False),
            ("repaired_narrator_only_regions", 'First. “   ” Second. “', False),
        )
        for label, text, allow_open in cases:
            with self.subTest(case=label):
                analysis = analyze(text, allow_open_end=allow_open)
                self.assertTrue(analysis.get("auto_quote_unverified"))
                self.assertEqual((None, None, "auto_quote_unverified"), decide(text, analysis))

        # The repair after an unmarked paragraph cannot vouch for its narration.
        analysis = analyze(WRONG_WAY_REPAIRED)
        self.assertTrue(tp.is_marks_split_unvouched(analysis))
        self.assertEqual((analysis["regions"], "quote_forced"),
                         tp.quote_regions_decision("quotes", WRONG_WAY_REPAIRED, analysis))
        for mode in ("auto", "lexical", "llm"):
            self.assertEqual((None, None), tp.quote_regions_decision(
                mode, WRONG_WAY_REPAIRED, analysis, auto_quote_roles=False))

        # A marked next paragraph keeps the prior wrong-way repair.
        marked = WRONG_WAY_REPAIRED.replace("\n\n", "\n\n“")
        analysis = analyze(marked)
        for mode, roles in (("quotes", POLICY), ("auto", False)):
            with self.subTest(mode=mode, roles=roles):
                self.assertEqual((analysis["regions"], "quote_presegmented_repaired"), tp.quote_regions_decision(
                    mode, marked, analysis, auto_quote_roles=roles))

    def test_chunks_with_no_quote_marks_behave_as_on_main(self):
        for text in ("Alice stood by the window. Rain tapped against the shutter.",
                     "It wasn't clear who had left first.\n\nThe harbor bells fell silent.",
                     "He waited by the door -- and watched the road."):
            with self.subTest(text=text):
                analysis = analyze(text)
                self.assertEqual(pq.analyze_outer_quote_regions(text, auto_quote_roles=False), analysis)
                self.assertEqual((None, None, "no_quote_boundaries"), decide(text, analysis))
                self.assertEqual(([narrator(text)], "quote_forced"),
                                 tp.quote_regions_decision("quotes", text, analysis))

        # Strong dash dialogue (no quote marks) keeps its certification.
        dash = "— Buenos días, señor.\n— Buenos días.\n"
        analysis = analyze(dash)
        self.assertEqual(pq.analyze_outer_quote_regions(dash, auto_quote_roles=False), analysis)
        self.assertEqual("quote_presegmented", decide(dash, analysis)[1])

    def test_chunk_size_independence_with_unpaired_mark(self):
        plain = '“Walk slowly,” Kara said. “Stay close,” Mara replied. The road was quiet.\n\n'
        term = 'He was known as “the Butcher” in the north. “Run,” Mara said.\n\n'
        multi = '“We walked for days.\n\n“Then we stopped,” Tom said.\n\n'
        bad = 'He said “wait,” and then “stop.“\n\n'
        for book_name, book in (("unpaired", plain * 20 + term + bad + plain * 20 + term + plain * 10),
                                ("multi", plain * 20 + multi + term + plain * 20)):
            for chunk_size in (3000, 50000):
                chunks = [record["text"] for record in tp.split_into_chunk_records(book, max_size=chunk_size)]
                self.assertEqual(chunk_size == 50000, len(chunks) == 1)
                analyses = pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=POLICY)
                for index, (chunk, analysis) in enumerate(zip(chunks, analyses)):
                    with self.subTest(book=book_name, chunk_size=chunk_size, chunk=index):
                        regions, resolution, _reason = decide(chunk, analysis)
                        if "“stop.“" in chunk or "the Butcher" in chunk:
                            self.assertEqual((None, None), (regions, resolution))
                        self.assertNotEqual("quote_presegmented_repaired", resolution)
                        if book_name == "multi" and "the Butcher" in chunk:
                            self.assertIn(("the Butcher", "NARRATOR"), get_roles(chunk, analysis))

    def test_cross_chunk_continuation_distinguishes_pure_monologue_from_extra_quotes(self):
        for chunk, depth, allow_open in (("Still speaking here.” Then she left.", 1, False),
                                         ("Still speaking here.", 1, True),
                                         ("Narrator “Alice speaks across this boundary", 0, True)):
            with self.subTest(chunk=chunk):
                analysis = analyze(chunk, initial_depth=depth, allow_open_end=allow_open)
                self.assertFalse(analysis.get("auto_quote_unverified"))
                self.assertEqual("quote_presegmented_continuation", decide(chunk, analysis)[1])

        # A carried-depth chunk that also holds other quotes defers instead of skipping Auto.
        for chunk in ('Still speaking here.” ' + TAIL, 'Still speaking.” ‘Stay back,’ Tom said. The road was quiet.'):
            with self.subTest(chunk=chunk):
                analysis = analyze(chunk, initial_depth=1)
                self.assertTrue(analysis.get("auto_quote_unverified"))
                self.assertEqual((None, None, "auto_quote_unverified"), decide(chunk, analysis))
                self.assertIsNotNone(tp.quote_regions_decision(
                    "auto", chunk, analysis, auto_quote_roles=False)[1])

    def test_unverified_chunks_plan_with_the_marks_split(self):
        """The planner sizes later passes from the regions the marks give, not one row."""
        params = LLMGenParams(segmentation="auto", auto_quote_roles=POLICY)
        settings = {"segmentation": "auto", "chunk_size": 3000}
        chunks, entries, unresolved, _ = tp.get_three_pass_planning_entries(WRONG_WAY_REPAIRED, settings, params)
        self.assertEqual([WRONG_WAY_REPAIRED], unresolved)
        regions = pq.analyze_outer_quote_regions(WRONG_WAY_REPAIRED)["regions"]
        self.assertEqual(regions, entries)
        self.assertGreater(len(entries), 1)


class CheckpointBeforeUpgradeTests(unittest.TestCase):
    """M2: a run checkpointed before #2735 still resumes after it."""

    def test_saved_prefix_with_the_old_split_still_matches(self):
        # Built by the code before #2735: the repro chunk had no spans, so it
        # was certified with the marks' split, and the next chunk was the model's.
        with patch_family(PASS_QUALITY_FAMILY, "_get_auto_quote_reading", side_effect=get_main_reading):
            old_rows = pq.analyze_outer_quote_regions(REPRO_LONG, auto_quote_roles=POLICY)["regions"]
            self.assertEqual("quote_presegmented", decide(REPRO_LONG, analyze(REPRO_LONG))[1])
        self.assertEqual([spoken("We walked for days."), spoken("Then we stopped,"),
                          narrator("Tom said.\n\nHe was known as"), spoken("the Butcher"),
                          narrator("in the north."), spoken("Run,"), narrator("Mara said.")],
                         [{"type": row["type"], "text": row["text"].strip()} for row in old_rows])
        later = TAIL
        later_rows = [narrator("He was known as “the Butcher” in the north."), spoken("Run,"),
                      narrator("Mara said.")]
        chunks = [NARRATION, REPRO_LONG, later]
        rows = [narrator(NARRATION), *old_rows, *later_rows]
        self.assertTrue(analyze(REPRO_LONG)["auto_quote_strict_unbalanced"])
        for count, length in ((1, 1), (2, 1 + len(old_rows)), (3, len(rows))):
            with self.subTest(count=count):
                self.assertTrue(pq.is_completed_prefix_matching(rows[:length], chunks, count,
                                                                auto_quote_roles=POLICY))
        # The fallback reads the source words; it does not accept a changed word.
        changed = [*rows[:2], narrator("Tim said.\n\nHe was known as"), *rows[3:]]
        self.assertFalse(pq.is_completed_prefix_matching(changed, chunks, 3, auto_quote_roles=POLICY))
        # Nor rows that drop the later chunk's roles.
        wrong_later = [*rows[:-3], spoken("He was known as “the Butcher” in the north."), *rows[-2:]]
        self.assertFalse(pq.is_completed_prefix_matching(wrong_later, chunks, 3, auto_quote_roles=POLICY))
        # New rows for the repro chunk match too.
        new_rows = [narrator(NARRATION), spoken("We walked for days.\n\nThen we stopped,"),
                    narrator("Tom said.\n\nHe was known as “the Butcher” in the north."), spoken("Run,"),
                    narrator("Mara said.")]
        self.assertTrue(pq.is_completed_prefix_matching(new_rows, chunks[:2], 2, auto_quote_roles=POLICY))

    def test_saved_prefix_with_a_curly_inch_mark_still_matches(self):
        # #2773: the inch mark leaves the strict pairing unbalanced, so the
        # code before #2735 certified the marks' split with no spans. The
        # reading must say so even though no reopening mark was skipped.
        inch = 'The board was 6” wide. “Run,” She inspected the term “North”.'
        with patch_family(PASS_QUALITY_FAMILY, "_get_auto_quote_reading", side_effect=get_main_reading):
            old_rows = pq.analyze_outer_quote_regions(inch, auto_quote_roles=POLICY)["regions"]
            self.assertEqual("quote_presegmented", decide(inch, analyze(inch))[1])
        analysis = analyze(inch)
        self.assertTrue(analysis["auto_quote_strict_unbalanced"])
        self.assertNotIn("auto_quote_continuations", analysis)
        later_rows = [narrator("He was known as “the Butcher” in the north."), spoken("Run,"),
                      narrator("Mara said.")]
        chunks = [NARRATION, inch, TAIL]
        rows = [narrator(NARRATION), *old_rows, *later_rows]
        for count, length in ((1, 1), (2, 1 + len(old_rows)), (3, len(rows))):
            with self.subTest(count=count):
                self.assertTrue(pq.is_completed_prefix_matching(rows[:length], chunks, count,
                                                                auto_quote_roles=POLICY))

    def test_interrupted_run_from_the_old_code_resumes_through_retry(self):
        # The matrix transport answers every speech as MIRA, so MIRA speaks.
        source = REPRO_LONG.replace("Tom", "MIRA").replace("Mara", "MIRA")
        harness = _Harness({}, config=_config(custom_prompts=True), source_text=source)
        self.addCleanup(harness.close)
        calls = []
        with (patch_family(PASS_QUALITY_FAMILY, "_get_auto_quote_reading", side_effect=get_main_reading),
              patch.object(tp, "get_step1_reading_version", return_value=None)):
            command, _, _, receipt = harness.admit()
            self.assertEqual(1, harness.worker(command, _factory(_payloads(), fail=("attribute",), calls=calls),
                                               policy="fail"))
        self.assertNotIn("segment", calls)
        checkpoint_path = harness.artifact_paths()["checkpoint"]
        saved = tp.load_generation_delta_checkpoint(checkpoint_path)
        old_rows = pq.analyze_outer_quote_regions(source)["regions"]
        self.assertEqual(old_rows, saved["segmented"])
        # The upgraded code reads the chunk differently, yet keeps the saved rows.
        records = [{"text": source}]
        controls = {"segmentation": "auto", "quoted_must_be_spoken": True, "unquoted_must_be_narrator": True,
                    "auto_quote_roles": ruijerd_script_recovery_admission.get_spec_auto_quote_policy(receipt["spec"])}
        self.assertTrue(controls["auto_quote_roles"])
        self.assertIn("auto_quote_spans", analyze(source))
        tp.get_interrupted_checkpoint_cut(records, {**saved, "stage": "segment_incomplete"}, controls)
        response = harness.api("post", "/api/generate_script/retry", {})
        self.assertEqual(200, response.status_code, response.text)
        calls.clear()
        self.assertEqual(0, harness.worker(harness.scheduled[-1][4], _factory(_payloads(), calls=calls)))
        self.assertNotIn("segment", calls)
        self.assertEqual(old_rows, tp.load_generation_delta_checkpoint(checkpoint_path)["segmented"])


if __name__ == "__main__":
    unittest.main()
