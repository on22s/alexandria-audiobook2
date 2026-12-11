"""#2852: the quote gate certified the inverted split after a displayed exhibit.

In `‘Yes’ she said, holding up 'Exhibit «Q»' to the jurors’ faces. Mara yelled
‘Run!’ …` the marks `Yes’` and `jurors’` can each close the speech or be a
plural possessive. The scan read `Yes’` as a possessive because a paired quote
lies before `jurors’`, so the analysis adopted one span from `‘Yes` to
`jurors’`. Both gate paths, `/api/generate_script/inject` and native Pass 1
then refused the truthful rows and accepted the inverted ones, while Skip
refused the same split (#2700).

Now an opened span that closes on a possessive-shaped mark after skipping an
earlier one is `unresolved_single_boundary`, so every reader refuses both
readings. The displayed-object recognizer settles a later speech that its own
closing tag follows (`‘Run!’ Mara shouted.`). After a lead-in tag (`Mara
yelled ‘Run!’ …`) the quoted words can be a speech or a title, and a title can
end on speech punctuation (`‘Who Goes There?’`), so the recognizer settles
nothing and every reading is refused (owner decision, 2026-12-11). It also
settles nothing when the chunk ends where a destination may be cut, whether the
next chunk or the end of the book follows (#2571). All text is synthetic
(Rule 27).
"""
import contextlib
import io
import json
import unittest
from pathlib import Path

import pass_quality
from pass_quality import analyze_outer_quote_regions, validate_segment_quality
from routers import script
from three_pass_generate import three_pass_checkpoint_path
from generate_script import split_into_chunk_records
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads

HEAD = "‘Yes’ she said, holding up 'Exhibit «Q»' to the jurors’ faces."
REPORT = "she said, holding up 'Exhibit «Q»' to the jurors’ faces."
LEAD = " Mara yelled ‘Run!’ (her sole warning) and "
# The #2571 completed controls. The #2852 source is the first.
TAILS = {
    "2571a completed (#2852)": "dashed past the Rev. Green.",
    "2571b completed": "ran across the flooded road.",
}
# Owner decision 2026-12-11: after a lead-in the display settles nothing, so
# these speeches refuse the truthful paste as well as the inverted one.
LEAD_IN_SPEECH = {label: HEAD + LEAD + tail for label, tail in TAILS.items()}
LEAD_IN_SPEECH["2700"] = HEAD + " Mara yelled ‘Run!’ and left."
# A closing tag after the speech does not make the lead-in settle it.
LEAD_IN_SPEECH["closing tag too"] = HEAD + " Mara yelled ‘Run!’ she shouted."
# A later speech that its own closing tag follows is settled, as on main.
SETTLED = {
    "tagged after": HEAD + " ‘Run!’ Mara shouted.",
    "tagged after, comma": HEAD + " ‘Go,’ Mara said.",
    "after a sentence": HEAD + " He waited. ‘Run!’ Mara shouted.",
}
# The #2571 clipped endings, and the text a later chunk would continue with.
# Owner decision 2026-12-10: the end of the book is a cut like any other.
CLIPPED = {
    "2571a clipped": (HEAD + LEAD + "dashed past the Rev.", " Green,"),
    "2571b clipped": (HEAD + LEAD + "ran across the flooded.", " road,"),
}
# #2852 review: the words after a lead-in are a title, not a speech. Round 2
# settled the words that end on speech punctuation, so the last five were
# saved as SPOKEN.
TITLES = {
    "Hamlet": (HEAD + " The clerk said ‘Hamlet’ was sold out and left.", "Hamlet"),
    "called": (HEAD + " Mara called ‘The Crown’ a dump and left.", "The Crown"),
    "said": (HEAD + " Mara said ‘The Crown’ was shut and left.", "The Crown"),
    "question mark": (HEAD + " Mara said ‘Who Goes There?’ was sold out.", "Who Goes There?"),
    "comma": (HEAD + " Mara said ‘Hamlet,’ the play, was sold out.", "Hamlet,"),
    "exclamation mark": (HEAD + " Mara said ‘Oklahoma!’ was sold out.", "Oklahoma!"),
    "called, comma": (HEAD + " Mara called ‘Hamlet,’ her favourite, and left.", "Hamlet,"),
    "yelled, exclamation mark": (HEAD + " Mara yelled ‘Oklahoma!’ was sold out.", "Oklahoma!"),
    "closing tag too": (HEAD + " The clerk said ‘Oklahoma!’ Mara said.", "Oklahoma!"),
    # A lead-in that ends on a comma or colon is still a lead-in.
    "comma lead-in, closing tag": (HEAD + " Mara said, ‘Oklahoma!’ the clerk said.", "Oklahoma!"),
    "colon lead-in, closing tag": (HEAD + " Mara said: ‘Oklahoma!’ the clerk said.", "Oklahoma!"),
}
PASSWORD = HEAD + " She said the password ‘Silver birch’"
# #2569: the clipped chunk, the completed sentence, and the numbered
# handbook controls. The marks do not settle which `s’` closes `‘Yes`.
UNSETTLED_2569 = {
    "2569 clipped": PASSWORD + " from the old manual",
    "2569 completed": PASSWORD + " from the old manual.",
    "2569 Rev. 2": PASSWORD + " from the Rev. 2",
    "2569 Rev. 2 handbook": PASSWORD + " from the Rev. 2 handbook",
}
# The exhibit shape without the display grammar the recognizer knows: the
# marks give two readings and nothing settles them.
UNSETTLED_OTHER = {
    "raising": "‘Yes’ she said, raising 'Exhibit «Q»' to the jurors’ faces. Mara yelled ‘Run!’ and left.",
    "curly exhibit": "‘Yes’ she said, holding up ‘Exhibit «Q»’ to the jurors’ faces. Mara yelled ‘Run!’ and left.",
    "bare guillemets": "‘Yes’ she said, holding up «Q» to the jurors’ faces. Mara yelled ‘Run!’ and left.",
}
UNRESOLVED = {"code": "mixed_quote_region", "entry_number": 1, "rule": "unresolved_single_boundary",
              "message": "The source does not establish where the single-quoted speech ends."}


def _rows(*pairs):
    return [{"type": kind, "text": text} for kind, text in pairs]


def _truthful(source):
    """`Yes` and the later speech as SPOKEN, the rest as NARRATOR."""
    report, rest = source.split("’ ", 1)[1].split(" ‘", 1)
    speech, tail = rest.split("’", 1)
    return _rows(("SPOKEN", "Yes"), ("NARRATOR", report), ("SPOKEN", speech), ("NARRATOR", tail.strip()))


def _inverted(source):
    """The split the base tree certified: one span from `‘Yes` to `jurors’`."""
    span, rest = source[1:].split(" to the jurors’ ", 1)
    return _rows(("SPOKEN", span.replace("«", "").replace("»", "") + " to the jurors"), ("NARRATOR", rest))


def _password_readings(source):
    """#2569's two readings: the password as speech, and inside the narration."""
    ending = source.split("‘Silver birch’ ", 1)[1]
    return {
        "password spoken": _rows(("SPOKEN", "Yes"), ("NARRATOR", REPORT + " She said the password"),
                                 ("SPOKEN", "Silver birch"), ("NARRATOR", ending)),
        "password narrated": _rows(("SPOKEN", "Yes"),
                                   ("NARRATOR", REPORT + " She said the password ‘Silver birch’ " + ending)),
    }


def _title_readings(source, title):
    """The title as SPOKEN (the marks' reading), and inside the narration."""
    before, after = source.split(" ‘" + title + "’ ")
    report = before.split("’ ", 1)[1]
    return {
        "title spoken": _rows(("SPOKEN", "Yes"), ("NARRATOR", report), ("SPOKEN", title), ("NARRATOR", after)),
        "title narrated": _rows(("SPOKEN", "Yes"), ("NARRATOR", source.split("’ ", 1)[1])),
    }


def _gates(source, rows):
    analysis = analyze_outer_quote_regions(source)
    return (validate_segment_quality(source, rows),
            validate_segment_quality(source, rows, quote_analysis=analysis))


class SettledDisplayTests(unittest.TestCase):
    def test_the_truthful_rows_pass_both_gate_paths(self):
        for label, source in SETTLED.items():
            with self.subTest(source=label):
                for report in _gates(source, _truthful(source)):
                    self.assertTrue(report["passed"], report["findings"])
                    self.assertEqual("ran", report["quote_gate"])

    def test_the_inverted_rows_are_refused_by_both_gate_paths(self):
        for label, source in SETTLED.items():
            with self.subTest(source=label):
                free, backed = _gates(source, _inverted(source))
                for report in (free, backed):
                    self.assertFalse(report["passed"])
                    self.assertEqual([("quote_region_misclassified", "displayed_object")],
                                     [(f["code"], f.get("rule")) for f in report["findings"]])

    def test_the_analysis_settles_the_display_and_the_later_speech(self):
        for label, source in SETTLED.items():
            with self.subTest(source=label):
                analysis = analyze_outer_quote_regions(source)
                self.assertTrue(analysis["exact_displayed_object"])
                self.assertNotIn("unresolved_single_boundary", analysis)
                self.assertEqual(_truthful(source), analysis["regions"])

    def test_the_rows_may_split_at_whitespace_but_not_inside_the_display(self):
        source = SETTLED["after a sentence"]
        finer = _rows(("SPOKEN", "Yes"), ("NARRATOR", "she said, holding up 'Exhibit «Q»' to the jurors’ faces."),
                      ("NARRATOR", "He waited."), ("SPOKEN", "Run!"), ("NARRATOR", "Mara shouted."))
        for report in _gates(source, finer):
            self.assertTrue(report["passed"], report["findings"])
        inside = _rows(("SPOKEN", "Yes"), ("NARRATOR", "she said, holding up 'Exhibit"),
                       ("NARRATOR", "«Q»' to the jurors’ faces. He waited."), ("SPOKEN", "Run!"),
                       ("NARRATOR", "Mara shouted."))
        for report in _gates(source, inside):
            self.assertFalse(report["passed"])

    def test_a_speech_tagged_after_it_is_settled_as_before(self):
        # The existing order: the speech opens a sentence and its tag follows.
        source = HEAD + " ‘Run!’ Mara shouted."
        self.assertTrue(analyze_outer_quote_regions(source)["exact_displayed_object"])
        rows = _rows(("SPOKEN", "Yes"), ("NARRATOR", REPORT), ("SPOKEN", "Run!"), ("NARRATOR", "Mara shouted."))
        for report in _gates(source, rows):
            self.assertTrue(report["passed"], report["findings"])

    def test_the_later_speech_must_be_spoken(self):
        source = SETTLED["tagged after"]
        narrated = _rows(("SPOKEN", "Yes"), ("NARRATOR", REPORT + " ‘Run!’ Mara shouted."))
        for report in _gates(source, narrated):
            self.assertFalse(report["passed"])


class LeadInSpeechTests(unittest.TestCase):
    """Owner decision 2026-12-11: after a lead-in the display settles nothing.

    Round 2 settled these speeches and saved their truthful paste. A title
    after a lead-in can end on the same punctuation (`LeadInTitleTests`), so
    the truthful paste is refused again, as on main.
    """

    def test_a_lead_in_speech_settles_nothing(self):
        for label, source in LEAD_IN_SPEECH.items():
            with self.subTest(source=label):
                analysis = analyze_outer_quote_regions(source)
                self.assertNotIn("exact_displayed_object", analysis)
                self.assertTrue(analysis["unresolved_single_boundary"])
                self.assertTrue(analysis["uncertain_single_quoted_speech"])

    def test_both_readings_of_a_lead_in_speech_are_refused(self):
        for label, source in LEAD_IN_SPEECH.items():
            for reading, rows in (("truthful", _truthful(source)), ("inverted", _inverted(source))):
                with self.subTest(source=label, reading=reading):
                    for report in _gates(source, rows):
                        self.assertEqual([UNRESOLVED], report["findings"])


class LeadInTagTests(unittest.TestCase):
    def test_a_lead_in_is_a_whole_sentence_of_speaker_and_verb(self):
        for prefix, expected in (
                (" Mara yelled", True),
                (" She said", True),
                (" The clerk said", True),
                (" He waited. Mara yelled", True),
                (" Mara yelled,", True),
                (" Then Mara yelled", False),
                # The sentence must start at the tag, not after a comma or a
                # semicolon.
                (" He waited, Mara yelled", False),
                (" He waited; Mara yelled", False),
                # A role that can name a thing needs a vocal verb or manner.
                (" The guide said", False),
                (" The clerk saw that Mara yelled", False),
                (" Mara waved", False),
                (" The rock said", False),
                (" yelled", False),
                ("", False)):
            with self.subTest(prefix=prefix):
                self.assertIs(expected, pass_quality._is_display_lead_in_tag(prefix))

    def test_a_speech_inside_a_longer_clause_is_not_settled(self):
        source = HEAD + " The clerk saw that Mara yelled ‘Run!’ and left."
        analysis = analyze_outer_quote_regions(source)
        self.assertNotIn("exact_displayed_object", analysis)
        self.assertTrue(analysis["unresolved_single_boundary"])

    def test_the_tail_after_the_speech_must_end_a_sentence(self):
        analysis = analyze_outer_quote_regions(HEAD + " Mara yelled ‘Run!’ and left")
        self.assertNotIn("exact_displayed_object", analysis)
        self.assertTrue(analysis["unresolved_single_boundary"])

    def test_a_lead_in_the_display_does_not_know_settles_nothing(self):
        # A sentence that starts after a comma or a semicolon, a role that can
        # name a thing, and a speech in the other glyph from the reply.
        for tail in (" He waited, Mara yelled ‘Run!’ and left.",
                     " He waited; Mara yelled ‘Run!’ and left.",
                     " The guide said ‘Run!’ and left.",
                     " Mara yelled 'Run!' and left."):
            with self.subTest(tail=tail):
                analysis = analyze_outer_quote_regions(HEAD + tail)
                self.assertNotIn("exact_displayed_object", analysis)
                self.assertTrue(analysis["unresolved_single_boundary"])

    def test_a_tail_holding_a_quote_settles_nothing(self):
        # The tail after a lead-in speech must be quote-free narration.
        analysis = analyze_outer_quote_regions(HEAD + " Mara yelled ‘Run!’ and read “Exit” aloud.")
        self.assertNotIn("exact_displayed_object", analysis)


class LeadInTitleTests(unittest.TestCase):
    """#2852 review finding 1: a title after a lead-in is not certified as speech."""

    def test_a_title_after_a_lead_in_settles_nothing(self):
        for label, (source, _title) in TITLES.items():
            with self.subTest(source=label):
                analysis = analyze_outer_quote_regions(source)
                self.assertNotIn("exact_displayed_object", analysis)
                self.assertTrue(analysis["unresolved_single_boundary"])
                self.assertTrue(analysis["uncertain_single_quoted_speech"])

    def test_both_readings_of_a_title_are_refused(self):
        for label, (source, title) in TITLES.items():
            for reading, rows in _title_readings(source, title).items():
                with self.subTest(source=label, reading=reading):
                    for report in _gates(source, rows):
                        self.assertEqual([UNRESOLVED], report["findings"])

    def test_a_title_keeps_the_display_refusing_without_a_possessive_target(self):
        # The display is still recognized, so its title refuses every reading
        # even when no possessive-shaped mark could leave the closer in doubt.
        # Without the display the marks would certify SPOKEN `Exhibit Q`.
        for target in ("the window", "Mara’s face"):
            with self.subTest(target=target):
                source = ("‘Yes’ she said, holding up 'Exhibit «Q»' to " + target
                          + ". The clerk said ‘Hamlet’ was sold out and left.")
                analysis = analyze_outer_quote_regions(source)
                self.assertTrue(analysis["unresolved_single_boundary"])
                exhibit = _rows(("NARRATOR", "‘Yes’ she said, holding up"), ("SPOKEN", "Exhibit Q"),
                                ("NARRATOR", "to " + target + ". The clerk said ‘Hamlet’ was sold out and left."))
                for report in _gates(source, exhibit):
                    self.assertEqual([UNRESOLVED], report["findings"])

    def test_a_speech_ending_on_a_comma_after_a_lead_in_is_refused_too(self):
        # Owner decision 2026-12-11: round 2 settled `Go,` here. A title can
        # end on a comma (`‘Hamlet,’`), so every reading is refused.
        source = HEAD + " Mara said ‘Go,’ and left."
        analysis = analyze_outer_quote_regions(source)
        self.assertNotIn("exact_displayed_object", analysis)
        self.assertTrue(analysis["unresolved_single_boundary"])
        for report in _gates(source, _truthful(source)):
            self.assertEqual([UNRESOLVED], report["findings"])

    def test_speech_punctuation_is_the_adoption_rule(self):
        # One decision with `is_speech_shaped_single_span` (Rule 15).
        for words, expected in (("Run!", True), ("Go,", True), ("Wait.", True), ("Why?", True),
                                ("Well…", True), ("But—", True), ("But –", True), ("Stop --", True),
                                ("Run! ", True), ("Hamlet", False), ("The Crown", False),
                                ("a-", False), ("", False)):
            with self.subTest(words=words):
                text = "‘" + words + "’"
                self.assertIs(expected, pass_quality._ends_on_speech_punctuation(text, 1, len(text) - 1))
                span = (0, 1, len(text) - 1, len(text) - 1)
                self.assertIs(expected, pass_quality.is_speech_shaped_single_span(text, span))


class ClippedDestinationTests(unittest.TestCase):
    """#2571, owner decision 2026-12-10: the end of the book is a cut like any other."""

    def test_a_clipped_chunk_is_not_settled(self):
        for label, (source, _following) in CLIPPED.items():
            with self.subTest(source=label):
                analysis = analyze_outer_quote_regions(source)
                self.assertNotIn("exact_displayed_object", analysis)
                self.assertTrue(analysis["unresolved_single_boundary"])

    def test_both_pastes_of_a_clipped_chunk_are_refused(self):
        for label, (source, _following) in CLIPPED.items():
            with self.subTest(source=label):
                for rows in (_truthful(source), _inverted(source)):
                    for report in _gates(source, rows):
                        self.assertEqual([UNRESOLVED], report["findings"])

    def test_a_speech_tagged_after_it_is_not_settled_at_a_cut_either(self):
        analysis = analyze_outer_quote_regions(HEAD + " ‘Run!’ Mara shouted past the Rev.")
        self.assertNotIn("exact_displayed_object", analysis)
        self.assertTrue(analysis["unresolved_single_boundary"])

    def test_a_clipped_chunk_keeps_the_display_refusing_without_a_possessive_target(self):
        # The display is still recognized, so a clipped tail refuses every
        # reading even when no possessive-shaped mark could leave the closer
        # in doubt. Without the display the marks would certify SPOKEN
        # `Exhibit Q`; main flagged the tagged form unresolved.
        for target in ("the window", "Mara’s face"):
            for tail in (" Mara yelled ‘Run!’ and dashed past the Rev.",
                         " Mara yelled ‘Run!’ and ran across the flooded.",
                         " ‘Run!’ Mara shouted past the Rev."):
                with self.subTest(target=target, tail=tail):
                    report = "to " + target + "." + tail
                    source = "‘Yes’ she said, holding up 'Exhibit «Q»' " + report
                    analysis = analyze_outer_quote_regions(source)
                    self.assertTrue(analysis["unresolved_single_boundary"])
                    exhibit = _rows(("NARRATOR", "‘Yes’ she said, holding up"), ("SPOKEN", "Exhibit Q"),
                                    ("NARRATOR", report))
                    for gate in _gates(source, exhibit):
                        self.assertEqual([UNRESOLVED], gate["findings"])

    def test_an_ordinary_destination_after_a_lead_in_is_refused_too(self):
        # Owner decision 2026-12-11: round 2 settled this tail, which ends on
        # no cut. After a lead-in the display settles nothing, so the
        # truthful rows are refused as on main.
        source = HEAD + LEAD + "ran to the door."
        analysis = analyze_outer_quote_regions(source)
        self.assertNotIn("exact_displayed_object", analysis)
        for report in _gates(source, _truthful(source)):
            self.assertEqual([UNRESOLVED], report["findings"])

    def test_the_clippable_destination_is_the_planner_cut_rule(self):
        # The half of `get_risky_destination_cut` that reads only the text
        # before the cut: a capitalized title abbreviation, or an article and
        # a path condition.
        for left, expected in (
                ("dashed past the Rev.", ("the", "Rev")),
                ("ran over to Dr.", (None, "Dr")),
                ("ran across the flooded.", ("the", "flooded")),
                ("ran across a blocked.", ("a", "blocked")),
                ("dashed past the rev.", None),
                ("ran across flooded.", None),
                ("ran to the door.", None),
                ("dashed past the Rev. Green.", None),
                ("ran across the flooded road.", None),
                ("dashed past the Rev", None)):
            with self.subTest(left=left):
                self.assertEqual(expected, pass_quality._get_clippable_destination(left))
        for left, right, expected in (
                ("dashed past the Rev.", "Green.", ("Rev", "Green")),
                ("ran across the flooded.", "road.", ("flooded", "road")),
                ("dashed past the rev.", "Green.", None),
                ("ran across flooded.", "road.", None),
                ("ran across the flooded.", "road,", None),
                ("dashed past the Rev.", "The", None)):
            with self.subTest(left=left, right=right):
                self.assertEqual(expected, pass_quality.get_risky_destination_cut(left, right))


class UnsettledCloserTests(unittest.TestCase):
    def test_both_readings_of_2569_are_refused_as_unresolved(self):
        for label, source in UNSETTLED_2569.items():
            for reading, rows in _password_readings(source).items():
                with self.subTest(source=label, reading=reading):
                    for report in _gates(source, rows):
                        self.assertEqual([UNRESOLVED], report["findings"])

    def test_the_inverted_rows_of_2569_are_refused_as_unresolved(self):
        for label, source in UNSETTLED_2569.items():
            with self.subTest(source=label):
                for report in _gates(source, _inverted(source)):
                    self.assertEqual([UNRESOLVED], report["findings"])

    def test_an_unsettled_pairing_refuses_both_pastes(self):
        for label, source in UNSETTLED_OTHER.items():
            with self.subTest(source=label):
                for rows in (_truthful(source), _inverted(source)):
                    for report in _gates(source, rows):
                        self.assertEqual([UNRESOLVED], report["findings"])

    def test_the_quote_controls_still_govern_the_refusal(self):
        source = UNSETTLED_2569["2569 clipped"]
        rows = _password_readings(source)["password spoken"]
        report = validate_segment_quality(source, rows, unquoted_must_be_narrator=False)
        self.assertNotIn(UNRESOLVED, report["findings"])

    def test_where_the_closer_counts_as_unsettled(self):
        # (source, unresolved): the closer and an earlier mark of the same
        # glyph inside the span must both be `s` followed by whitespace.
        for source, expected in (
                ("‘Yes’ she said to the jurors’ faces about «Q». Mara left.", False),
                ("‘Yes’ she said «Q» to the jurors’ faces. Mara yelled ‘Run!’ and left.", True),
                ("‘YES’ she said «Q» to the JURORS’ faces. Mara yelled ‘Run!’ and left.", True),
                ("'Yes' she said «Q» to the jurors' faces. Mara yelled 'Run!' and left.", True),
                # The earlier mark is the other glyph, so only one reading closes here.
                ("‘Yes' she said «Q» to the jurors’ faces. Mara yelled ‘Run!’ and left.", False),
                # The closer is punctuated, so it is no possessive.
                ("‘The dogs’ “bones” are here,’ she said.", False),
                # An earlier `s’` before a letter is inside a word, not a possessive.
                ("‘The dogs’x «Q» to the jurors’ faces. Mara yelled ‘Run!’ and left.", False),
                # Only the closer is possessive-shaped.
                ("‘He said “run” to the boys’ she said.", False)):
            with self.subTest(source=source):
                analysis = analyze_outer_quote_regions(source)
                self.assertIs(expected, bool(analysis.get("unresolved_single_boundary")),
                              analysis.get("adopted_single_quote_spans"))

    def test_any_whitespace_after_the_mark_counts(self):
        # A hard-wrapped line puts a line break after `jurors’`.
        for space in ("\n", "\t"):
            with self.subTest(space=space):
                source = ("‘Yes’ she said, raising 'Exhibit «Q»' to the jurors’" + space
                          + "faces. Mara yelled ‘Run!’ and left.")
                self.assertTrue(analyze_outer_quote_regions(source)["unresolved_single_boundary"])
                self.assertTrue(pass_quality._is_possessive_shaped_mark(source, source.index("’" + space)))

    def test_the_check_runs_without_the_sibling_reading(self):
        source = UNSETTLED_2569["2569 clipped"]
        analysis = analyze_outer_quote_regions(source, mixed_siblings=False)
        self.assertTrue(analysis["unresolved_single_boundary"])
        self.assertTrue(analysis["uncertain_single_quoted_speech"])

    def test_a_contraction_before_the_possessive_does_not_hide_it(self):
        # The first same-glyph mark in the span is `Don’t`; the second,
        # `boys’`, is the one that can close the speech.
        source = "‘Don’t show the boys’ dad «Q» or the jurors’ faces. Mara yelled ‘Run!’ and left."
        self.assertTrue(analyze_outer_quote_regions(source)["unresolved_single_boundary"])
        inverted = _rows(("SPOKEN", "Don’t show the boys’ dad Q or the jurors"),
                         ("NARRATOR", "faces. Mara yelled ‘Run!’ and left."))
        for report in _gates(source, inverted):
            self.assertEqual([UNRESOLVED], report["findings"])

    def test_only_a_span_the_analysis_opens_is_checked(self):
        # A narration quotation in a double-quoted book is not adopted (#2568),
        # so its own pairing certifies nothing and main's regions stay.
        source = "He read ‘the dogs’ “bones” are the boys’ twice. “Let me in,” Mara said."
        analysis = analyze_outer_quote_regions(source)
        self.assertEqual([], analysis["adopted_single_quote_spans"])
        self.assertNotIn("unresolved_single_boundary", analysis)
        self.assertEqual("bones", analysis["regions"][1]["text"])

    def test_the_predicate_reads_the_closer_and_the_span_content(self):
        text = "‘Yes’ she said «Q» to the jurors’ faces."
        span = (0, 1, 32, 32)
        self.assertTrue(pass_quality._has_unsettled_possessive_closer(text, [span]))
        # The earlier mark lies outside the content the span is given.
        self.assertFalse(pass_quality._has_unsettled_possessive_closer(text, [(0, 5, 32, 32)]))
        self.assertTrue(pass_quality._has_unsettled_possessive_closer(text, [(0, 4, 32, 32)]))
        self.assertFalse(pass_quality._has_unsettled_possessive_closer(text, [(0, 1, 4, 32)]))
        self.assertFalse(pass_quality._has_unsettled_possessive_closer(text, []))
        for index, expected in ((4, True), (32, True), (len(text) - 1, False), (0, False)):
            with self.subTest(index=index):
                self.assertIs(expected, pass_quality._is_possessive_shaped_mark(text, index))
        # Nothing precedes the first mark and nothing follows the last one.
        self.assertFalse(pass_quality._is_possessive_shaped_mark("’ is",  0))
        self.assertFalse(pass_quality._is_possessive_shaped_mark("dogs’", 4))


class KnownLimitTests(unittest.TestCase):
    def test_a_closer_before_punctuation_is_not_in_doubt(self):
        # The walker reads `jurors’,` as a closer, not a possessive, so only
        # `Yes’` is in doubt and the scan keeps its nested reading. The marks'
        # split is still certified here; filed as a leftover of #2852.
        source = "‘Yes’ she said, holding «Q» up to the jurors’, and left. Mara yelled ‘Run!’ and left."
        analysis = analyze_outer_quote_regions(source)
        self.assertEqual([(0, 1, 44, 44)], analysis["adopted_single_quote_spans"])
        self.assertNotIn("unresolved_single_boundary", analysis)
        self.assertEqual("Yes’ she said, holding Q up to the jurors", analysis["regions"][0]["text"])


class KnownLimitNestedSpeechTests(unittest.TestCase):
    def test_a_nested_speech_ending_on_a_plural_possessive_is_refused(self):
        # Known limit (#2852 review finding 2): `Smiths’` and `Joneses’` can
        # each close the speech, so the truthful rows are refused with the
        # marks' split. Base passed the truthful rows. No measured corpus
        # holds this shape (0 chunks in 60 Gutenberg novels, PDNC and a
        # British-convention copy of PDNC).
        source = "‘We fixed the Smiths’ fence and shouted “Done!” for the Joneses’ she said. Mara left."
        analysis = analyze_outer_quote_regions(source)
        self.assertTrue(analysis["unresolved_single_boundary"])
        self.assertTrue(analysis["uncertain_single_quoted_speech"])
        truthful = _rows(("SPOKEN", "We fixed the Smiths’ fence and shouted Done! for the Joneses"),
                         ("NARRATOR", "she said. Mara left."))
        for report in _gates(source, truthful):
            self.assertEqual([UNRESOLVED], report["findings"])


class RecoveryRouteTests(unittest.TestCase):
    """The production paste and native Pass 1 follow the gate."""

    def _failed(self, source):
        case = {"case": "issue-2852", "inputs": {}, "order": [], "expected": {},
                "observed": {}, "artifacts": {}, "comparison": {}}
        harness = _Harness(case, config=_config(force_segment_llm=True), source_text=source)
        self.addCleanup(harness.close)
        command, *_ = harness.admit()
        with contextlib.redirect_stdout(io.StringIO()):
            harness.worker(command, _factory({}, fail=("segment", "attribute", "instruct")), policy="fail")
        path = Path(three_pass_checkpoint_path(str(harness.script_path)))
        checkpoint = json.loads(path.read_text())
        self.assertEqual("segment", checkpoint["failed"]["pass"])
        self.assertEqual(source, checkpoint["failed"]["source"])
        return harness, path, checkpoint

    def _paste(self, harness, checkpoint, rows):
        return harness.api("post", "/api/generate_script/inject",
                           {"chunk": checkpoint["failed"]["chunk"], "entries": rows})

    def _assert_refused(self, source, rows, findings):
        harness, path, checkpoint = self._failed(source)
        token = script.get_script_recovery_token(checkpoint)
        self.assertTrue(token)
        before = harness.snapshot()
        response = self._paste(harness, checkpoint, rows)
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual(findings, [(f["code"], f.get("rule")) for f in response.json()["detail"]["findings"]])
        after = json.loads(path.read_text())
        self.assertEqual(before, harness.snapshot())
        self.assertEqual(token, script.get_script_recovery_token(after))
        self.assertEqual("segment_failed", after["stage"])
        self.assertEqual(0, after.get("chunks_done", 0))
        self.assertTrue(harness.api("get", "/api/generate_script/recovery/detail").json()["recoverable"])

    def test_the_inverted_paste_is_refused_and_the_checkpoint_kept(self):
        source = SETTLED["tagged after"]
        self._assert_refused(source, _inverted(source), [("quote_region_misclassified", "displayed_object")])

    def test_the_truthful_paste_is_saved(self):
        # A later speech that its own closing tag follows: no lead-in.
        for label in ("tagged after", "after a sentence"):
            with self.subTest(source=label):
                source = SETTLED[label]
                harness, path, checkpoint = self._failed(source)
                token = script.get_script_recovery_token(checkpoint)
                response = self._paste(harness, checkpoint, _truthful(source))
                self.assertEqual(200, response.status_code, response.text)
                after = json.loads(path.read_text())
                self.assertEqual(_truthful(source), after["segmented"])
                self.assertNotEqual(token, script.get_script_recovery_token(after))

    def test_skip_saves_a_speech_without_a_lead_in(self):
        source = SETTLED["tagged after"]
        harness, path, checkpoint = self._failed(source)
        response = harness.api("post", "/api/generate_script/skip", {"chunk": checkpoint["failed"]["chunk"]})
        self.assertEqual(200, response.status_code, response.text)
        after = json.loads(path.read_text())
        self.assertEqual(_truthful(source), after["segmented"])
        self.assertIsNone(after["failed"])

    def test_both_pastes_after_a_lead_in_are_refused_and_the_checkpoint_kept(self):
        # Owner decision 2026-12-11: round 2 saved the truthful paste of these
        # sources with 200. After a lead-in the display settles nothing, so
        # both pastes are refused, as on main.
        unresolved = [("mixed_quote_region", "unresolved_single_boundary")]
        for label in ("2571a completed (#2852)", "2571b completed", "2700"):
            for reading, rows in (("truthful", _truthful(LEAD_IN_SPEECH[label])),
                                  ("inverted", _inverted(LEAD_IN_SPEECH[label]))):
                with self.subTest(source=label, reading=reading):
                    self._assert_refused(LEAD_IN_SPEECH[label], rows, unresolved)

    def test_both_readings_of_2569_are_refused_through_the_route(self):
        # #2854: each paste is refused with the unresolved-boundary finding,
        # and the five artifacts and the recovery token are unchanged.
        for label in ("2569 clipped", "2569 Rev. 2", "2569 Rev. 2 handbook"):
            for reading, rows in _password_readings(UNSETTLED_2569[label]).items():
                with self.subTest(source=label, reading=reading):
                    self._assert_refused(UNSETTLED_2569[label], rows,
                                         [("mixed_quote_region", "unresolved_single_boundary")])

    def test_an_unsettled_pairing_refuses_both_pastes_through_the_route(self):
        source = UNSETTLED_OTHER["raising"]
        for rows in (_truthful(source), _inverted(source)):
            with self.subTest(rows=rows[0]["text"]):
                self._assert_refused(source, rows, [("mixed_quote_region", "unresolved_single_boundary")])

    def _failed_mid_book(self, source, following):
        """Fail Pass 1 on `source` as the second chunk of a book that goes on."""
        filler = "The jury reviewed the documents and heard further details from the clerk. " * 5
        rest = following + " and they kept running" + " far along the wide and windy street" * 12 + " until dusk."
        book = filler.strip() + "\n\n" + source + rest
        self.assertEqual(source, split_into_chunk_records(book, 500)[1]["text"])
        harness = _Harness({}, config=_config(force_segment_llm=True, custom_chunk=500), source_text=book)
        self.addCleanup(harness.close)
        command, *_ = harness.admit()
        factory = _factory(dict(_payloads(), segment_by_source={source: _inverted(source)}))
        with contextlib.redirect_stdout(io.StringIO()):
            harness.worker(command, factory, policy="fail")
        path = Path(three_pass_checkpoint_path(str(harness.script_path)))
        checkpoint = json.loads(path.read_text())
        self.assertEqual(("segment", 2, source),
                         (checkpoint["failed"]["pass"], checkpoint["failed"]["chunk"], checkpoint["failed"]["source"]))
        return harness, path, checkpoint

    def _assert_kept(self, harness, path, checkpoint, response, findings):
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual(findings, [(f["code"], f.get("rule")) for f in response.json()["detail"]["findings"]])
        after = json.loads(path.read_text())
        self.assertEqual(script.get_script_recovery_token(checkpoint), script.get_script_recovery_token(after))
        self.assertEqual("segment_failed", after["stage"])
        self.assertEqual(checkpoint.get("segmented") or [], after.get("segmented") or [])

    def test_a_clipped_chunk_refuses_the_paste_at_the_end_of_the_book_and_mid_book(self):
        # The literal #2571 repro: `Yes` and `Run!` as speech. The chunk that
        # ends the book and the chunk a later chunk continues are refused alike.
        unresolved = [("mixed_quote_region", "unresolved_single_boundary")]
        for label, (source, following) in CLIPPED.items():
            with self.subTest(source=label, layout="end of book"):
                self._assert_refused(source, _truthful(source), unresolved)
            with self.subTest(source=label, layout="mid-book cut"):
                harness, path, checkpoint = self._failed_mid_book(source, following)
                before = harness.snapshot()
                response = self._paste(harness, checkpoint, _truthful(source))
                self._assert_kept(harness, path, checkpoint, response, unresolved)
                self.assertEqual(before, harness.snapshot())

    def test_a_clipped_chunk_refuses_skip_at_the_end_of_the_book_and_mid_book(self):
        unresolved = [("mixed_quote_region", "unresolved_single_boundary")]
        for label, (source, following) in CLIPPED.items():
            for layout, fail in (("end of book", lambda: self._failed(source)),
                                 ("mid-book cut", lambda: self._failed_mid_book(source, following))):
                with self.subTest(source=label, layout=layout):
                    # One harness at a time: they share the app's state.
                    harness, path, checkpoint = fail()
                    before = harness.snapshot()
                    response = harness.api("post", "/api/generate_script/skip",
                                           {"chunk": checkpoint["failed"]["chunk"]})
                    self._assert_kept(harness, path, checkpoint, response, unresolved)
                    self.assertEqual(before, harness.snapshot())

    def test_a_title_after_a_lead_in_is_not_saved_as_speech(self):
        # #2852 review finding 1: Skip saved SPOKEN `The Crown` with 200, and
        # the paste that made it speech rotated the token. Round 2 did the
        # same for a title that ends on `?`, `!` or `,` (`Who Goes There?`).
        unresolved = [("mixed_quote_region", "unresolved_single_boundary")]
        for label, (source, title) in TITLES.items():
            with self.subTest(source=label, action="skip"):
                harness, path, checkpoint = self._failed(source)
                before = harness.snapshot()
                response = harness.api("post", "/api/generate_script/skip",
                                       {"chunk": checkpoint["failed"]["chunk"]})
                self._assert_kept(harness, path, checkpoint, response, unresolved)
                self.assertEqual(before, harness.snapshot())
            for reading, rows in _title_readings(source, title).items():
                with self.subTest(source=label, action="paste", reading=reading):
                    self._assert_refused(source, rows, unresolved)

    def test_native_pass_1_follows_the_gate(self):
        # After a lead-in, native Pass 1 refuses the truthful rows too (owner
        # decision 2026-12-11).
        settled = SETTLED["tagged after"]
        lead_in = LEAD_IN_SPEECH["2571a completed (#2852)"]
        for source, rows, failed_pass in ((settled, _inverted(settled), "segment"),
                                          (settled, _truthful(settled), "attribute"),
                                          (lead_in, _inverted(lead_in), "segment"),
                                          (lead_in, _truthful(lead_in), "segment")):
            with self.subTest(source=source[len(HEAD):], rows=rows[0]["text"]):
                harness = _Harness({}, config=_config(force_segment_llm=True), source_text=source)
                self.addCleanup(harness.close)
                command, *_ = harness.admit()
                factory = _factory(dict(_payloads(), segment_by_source={source: rows}),
                                   fail=("attribute", "instruct"))
                with contextlib.redirect_stdout(io.StringIO()):
                    harness.worker(command, factory, policy="fail")
                checkpoint = json.loads(Path(three_pass_checkpoint_path(str(harness.script_path))).read_text())
                self.assertEqual(failed_pass, checkpoint["failed"]["pass"])
                if failed_pass == "attribute":
                    self.assertEqual(rows, checkpoint["segmented"])


if __name__ == "__main__":
    unittest.main()
