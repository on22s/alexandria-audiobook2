"""A closing tag names the speaker of its whole quotation, and of nothing else.

What this verifies, with synthetic text only:
- #4554: when Step 1 cuts one quotation into several rows, every row must have
  the speaker that the closing tag names, also when a request ends inside the
  quotation. A quotation that closes and opens again is a new one, and so may be
  a paragraph with its own opening mark, because the mark before it can be lost;
- #4546: a tag that leads into the next quotation proves nothing about the one
  before it, when that one was cut off by a dash or when a clause follows the
  tag. A sentence that goes on after the tag still has the same speaker.
"""
import contextlib
import copy
import io
import sys
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import three_pass_generate as tp
from generate_script import LLMGenParams
from pass_quality import (
    get_aligned_preceding_entries,
    get_attribution_tag_evidence,
    get_attribution_tag_evidence_projection,
    get_attribution_tag_proofs,
    get_preceding_entries,
    validate_attribution,
)
from tests import hypothesis_profile
from tests.test_issue_3225_pass2_quote_split import ScriptedModel, narrator, spoken
from tests.test_three_pass_generate import _load_orchestration_fixture_cast

CAST = {"MARA", "TOM"}
SOURCE = "“Hey, look under the stone,” Mara whispered."
ROWS = [spoken("Hey,"), spoken("look"), spoken("under the stone,"), narrator("Mara whispered.")]


def get_findings(rows, speakers, source, **options):
    """-> the 1-based rows whose answer contradicts a tag."""
    answers = [{"n": n, "speaker": speaker} for n, speaker in enumerate(speakers)]
    findings = validate_attribution(rows, answers, source, CAST, **options)["findings"]
    assert all(finding["code"] == "speaker_contradicts_source_tag" for finding in findings), findings
    return [finding["entry_number"] for finding in findings]


class WholeQuotationTests(unittest.TestCase):
    def test_every_row_of_a_tagged_quotation_needs_its_speaker(self):
        for speakers, wrong in ((("TOM", "TOM", "MARA"), [1, 2]), (("MARA", "TOM", "MARA"), [2]),
                                (("TOM", "MARA", "MARA"), [1]), (("MARA", "MARA", "TOM"), [3]),
                                (("MARA", "MARA", "MARA"), [])):
            for before in ("", "Dusk fell. ", "“No.” Tom said. "):
                with self.subTest(speakers=speakers, before=before):
                    self.assertEqual(wrong, get_findings(ROWS, (*speakers, "NARRATOR"), before + SOURCE))

    def test_a_quotation_that_closes_and_opens_again_is_a_new_one(self):
        # Two speakers may share one paragraph. A tag never reaches across a closing mark.
        for source, texts, speakers in (
                ("“Wait here.” “Not a chance, my friend,” Mara whispered.",
                 ("Wait here.", "Not a chance,", "my friend,"), {1: "MARA", 2: "MARA"}),
                ("“Wait here,” Tom said. “Not a chance, my friend,” Mara whispered.",
                 ("Wait here,", "Not a chance,", "my friend,"), {0: "TOM", 1: "MARA", 2: "MARA"}),
                ("“Wait here, all of you.” “No,” Mara whispered.",
                 ("Wait here,", "all of you.", "No,"), {2: "MARA"}),
                ("“Wait here, all of you,” Tom said. “No.”",
                 ("Wait here,", "all of you,", "No."), {0: "TOM", 1: "TOM", 2: "TOM"}),
                ("“Wait here, all of you.”\n\nMara whispered. “No.”",
                 ("Wait here,", "all of you.", "No."), {})):
            rows = [spoken(text) for text in texts]
            with self.subTest(source=source):
                self.assertEqual(speakers, get_attribution_tag_evidence(rows, source, CAST))
                for index in range(3):
                    answers = [speakers.get(i, "MARA") for i in range(3)]
                    answers[index] = "TOM" if answers[index] == "MARA" else "MARA"
                    self.assertEqual([index + 1] if index in speakers else [], get_findings(rows, answers, source))

    def test_a_paragraph_that_lost_its_closing_mark_keeps_its_own_speaker(self):
        # Printed books lose the closing mark of a line, and the next character
        # answers. The marks look the same as one speech of two paragraphs.
        for marks in ("“”", '""', "「」"):
            for end in (".", "!", "?", "…", "—", "--", ","):
                for gap in ("\n\n", "\r\n \r\n", "\u2029"):
                    line = "Leave all that to our host" + end
                    source = (f"{marks[0]}Is it far?{marks[1]} Tom asked.\n\n{marks[0]}{line}{gap}"
                              f"{marks[0]}Agreed, my friend,{marks[1]} Tom said.")
                    rows = [spoken("Is it far?"), narrator("Tom asked."), spoken(line),
                            spoken("Agreed,"), spoken("my friend,"), narrator("Tom said.")]
                    with self.subTest(marks=marks, end=end, gap=gap):
                        self.assertEqual({0: "TOM", 3: "TOM", 4: "TOM"},
                                         get_attribution_tag_evidence(rows, source, CAST))
                        # A request that ends before the tag says the same.
                        self.assertEqual({1: "TOM"}, get_attribution_tag_evidence(
                            rows[2:4], source, CAST, None, get_preceding_entries(rows, [2, 3])))
                        self.assertEqual([], get_findings(
                            rows, ("TOM", "NARRATOR", "MARA", "TOM", "TOM", "NARRATOR"), source))
                        self.assertEqual([4], get_findings(
                            rows, ("TOM", "NARRATOR", "MARA", "MARA", "TOM", "NARRATOR"), source))

    def test_only_the_last_paragraph_of_a_long_speech_has_the_speaker_of_its_tag(self):
        source = "“Hey, look\n\n“under the\n\n“old grey stone,” Mara whispered."
        rows = [*map(spoken, ("Hey,", "look", "under the", "old", "grey", "stone,")), narrator("Mara whispered.")]
        self.assertEqual({3: "MARA", 4: "MARA", 5: "MARA"}, get_attribution_tag_evidence(rows, source, CAST))
        # A word that the script left out still refuses the whole quotation.
        self.assertEqual({}, get_attribution_tag_evidence([rows[0], *rows[2:]], source, CAST))

    def test_a_request_that_ends_inside_the_quotation_reads_on(self):
        rows = [narrator("Dusk fell."), *ROWS, narrator("Rain came."), spoken("Go.")]
        source = f"Dusk fell. {SOURCE} Rain came. “Go.”"
        for indices, speakers in (
                ([0, 1], {1: "MARA"}), ([1, 2], {0: "MARA", 1: "MARA"}), ([2], {0: "MARA"}), ([1], {0: "MARA"}),
                ([1, 3], {0: "MARA", 1: "MARA"}), ([2, 5, 6], {0: "MARA"}), ([0, 6], {}),
                ([3], {0: "MARA"}), ([0, 1, 2, 3, 4], {1: "MARA", 2: "MARA", 3: "MARA"})):
            with self.subTest(indices=indices):
                batch = [rows[index] for index in indices]
                preceding = get_preceding_entries(rows, indices)
                self.assertEqual(speakers, get_attribution_tag_evidence(batch, source, CAST, None, preceding))
                proofs, continuations = get_attribution_tag_proofs(batch, source, CAST, None, iter(preceding))
                self.assertEqual({}, continuations)
                # Only the last row holds the exact offsets that a shift repair may use.
                self.assertEqual([indices.index(3)] if 3 in indices else [], list(proofs))
                # Production keeps the evidence in a plain dict.
                self.assertEqual(speakers, dict(get_attribution_tag_evidence_projection(proofs)))

    def test_reading_on_stops_where_the_quotation_is_in_doubt(self):
        for changed in ([ROWS[0], narrator("look"), *ROWS[2:]], [ROWS[0], None, *ROWS[2:]],
                        [*ROWS[:2], spoken(None), ROWS[3]], [*ROWS[:2], spoken("under a stone,"), ROWS[3]],
                        [*ROWS[:2], ROWS[3]], ROWS[:2], [ROWS[0], spoken("  "), *ROWS[2:]]):
            rows = [narrator("Dusk fell."), *changed]
            with self.subTest(rows=rows):
                self.assertEqual({}, get_attribution_tag_evidence(
                    [rows[1]], "Dusk fell. " + SOURCE, CAST, None, get_preceding_entries(rows, [1])))
        # The neighbors of another script say nothing about these rows.
        for other in (spoken("No,"), None, "Hey,"):
            script = [narrator("Dusk fell."), other, *ROWS[1:]]
            with self.subTest(other=other):
                self.assertEqual({}, get_attribution_tag_evidence(
                    [ROWS[0]], SOURCE, CAST, None, get_preceding_entries(script, [1])))
        self.assertEqual({}, get_attribution_tag_evidence([ROWS[0]], SOURCE, CAST))

    def test_the_same_words_in_an_earlier_quotation_do_not_stop_the_reading(self):
        source = f"“Hey,” Tom said. {SOURCE}"
        rows = [spoken("Hey,"), narrator("Tom said."), *ROWS]
        self.assertEqual({0: "MARA"}, get_attribution_tag_evidence(
            [ROWS[0]], source, CAST, None, get_preceding_entries(rows, [2])))

    def test_only_the_rows_that_finish_the_quotation_are_read(self):
        # Reading more changes no answer, but it costs time in every request.
        from pass_quality import _get_later_quote_rows, _get_tag_source_index

        source = f"Dusk fell. {SOURCE} “Wait.” “Go.”"
        script = [narrator("Dusk fell."), *ROWS, spoken("Wait."), spoken("Go."), spoken("  "), spoken("Go.")]
        _spans, span_index, folded_source, offsets, _undotted = _get_tag_source_index(source)
        for batch, later in (([1], [2, 3]), ([1, 2], [3]), ([1, 3], [2]), ([1, 2, 3], []), ([0], []), ([4], []),
                             ([5], []), ([6], []), ([7], []), ([8], []), (range(9), [])):
            with self.subTest(batch=batch):
                positions = {at: index for index, at in enumerate(batch)}
                self.assertEqual(later, _get_later_quote_rows(script, positions, folded_source, offsets, span_index))

    def test_the_other_rows_of_the_request_keep_their_own_evidence(self):
        source = f"{SOURCE} “And hurry.” “Go,” Tom said."
        rows = [*ROWS, spoken("And hurry."), spoken("Go,"), narrator("Tom said.")]
        self.assertEqual({0: "MARA", 1: "MARA", 2: "MARA", 4: "MARA", 5: "TOM"},
                         get_attribution_tag_evidence(rows, source, CAST))

    def test_a_title_that_names_nobody_refuses_the_wrong_title_in_every_row(self):
        source = "“Hey, look under the stone,” Mr. Vale whispered."
        cast = {"DR. VALE", "MARA"}
        parts = get_attribution_tag_evidence(ROWS[:3], source, cast)
        self.assertEqual(({}, dict.fromkeys(range(3), "Mr. Vale")), (parts, parts.unresolved_titles))
        answers = [{"n": n, "speaker": "DR. VALE"} for n in range(3)]
        findings = validate_attribution(ROWS[:3], answers, source, cast)["findings"]
        self.assertEqual([1, 2, 3], [finding["entry_number"] for finding in findings
                                     if finding["code"] == "speaker_contradicts_source_tag"])
        # A request holds only its own rows, also when it reads on.
        first = get_attribution_tag_evidence([ROWS[1]], source, cast, None, get_preceding_entries(ROWS, [1]))
        self.assertEqual({0: "Mr. Vale"}, first.unresolved_titles)

    def test_the_evidence_never_names_a_row_outside_the_request(self):
        # A damaged script: the row of the tag is missing, so the next quotation follows at once.
        source = "Dusk fell. “Hey, Tom,” Mara said. “Go.” The door shut. “Hey, Tom, look,” Tom said."
        rows = [narrator("Dusk fell."), spoken("Hey, Tom,"), spoken("Go.")]
        self.assertEqual({2: "MARA"}, get_attribution_tag_evidence(rows, source, CAST))
        self.assertEqual({}, get_attribution_tag_evidence(
            [rows[1]], source, CAST, None, get_preceding_entries(rows, [1])))

    def test_plain_proofs_still_make_evidence(self):
        self.assertEqual({0: "MARA", 1: "TOM"},
                         get_attribution_tag_evidence_projection({0: {"speaker": "MARA"}}, {1: "TOM"}))


class ScriptPositionTests(unittest.TestCase):
    """The first row has no row before it, so its place in the script must survive every split."""

    def test_the_first_row_reads_on_after_any_copy(self):
        whole = get_preceding_entries(ROWS, range(len(ROWS)))
        for name, rows in (("same", whole), ("slice", whole[:]), ("list", list(whole)), ("method", whole.copy()),
                           ("copy", copy.copy(whole)), ("deepcopy", copy.deepcopy(whole)), ("iterator", iter(whole)),
                           ("picked", [whole[at] for at in range(4)]), ("joined", whole[:2] + whole[2:])):
            with self.subTest(copy=name):
                aligned = get_aligned_preceding_entries(ROWS, rows)
                self.assertEqual([None, *ROWS[:-1]], aligned)
                for at in range(3):
                    self.assertEqual({0: "MARA"}, get_attribution_tag_evidence(
                        ROWS[at:at + 1], SOURCE, CAST, None, aligned[at:at + 1]))

    def test_rows_out_of_order_keep_their_own_place(self):
        for indices in ((0, 2), (2, 0), (2, 1, 0), (3, 0), (1, 3, 0)):
            batch, rows = [ROWS[index] for index in indices], get_preceding_entries(ROWS, indices)
            for copied in (rows, list(rows)):
                aligned = get_aligned_preceding_entries(batch, copied)
                for part in (slice(None), slice(None, None, -1), slice(None, None, 2), slice(-1, None), slice(1, 1)):
                    with self.subTest(indices=indices, part=part, plain=type(copied) is list):
                        self.assertEqual(
                            {at: "MARA" for at, index in enumerate(indices[part]) if index < 3},
                            get_attribution_tag_evidence(batch[part], SOURCE, CAST, None, aligned[part]))

    def test_a_caller_may_change_the_list_it_gets(self):
        whole = get_preceding_entries(ROWS, range(len(ROWS)))
        get_aligned_preceding_entries(ROWS, whole).clear()
        self.assertEqual([None, *ROWS[:-1]], whole)


class WholeQuotationRunTests(unittest.TestCase):
    """The model names the wrong character for an early row first, then the right one."""

    def test_the_first_script_row_is_checked_when_it_is_alone(self):
        source = "“Leave the lantern, near the gate, before sunrise,” Mara whispered."
        fragments = ("Leave the lantern,", "near the gate,", "before sunrise,")
        rows = [*map(spoken, fragments), narrator("Mara whispered.")]
        self.assertEqual({}, get_attribution_tag_evidence(rows[:1], source, CAST, None, [None]))
        opening = get_preceding_entries(rows, range(len(rows)))[:1]
        self.assertEqual([None], opening)
        self.assertEqual({0: "MARA"}, get_attribution_tag_evidence(rows[:1], source, CAST, None, opening))

        params = LLMGenParams(max_tokens=800, temperature=0.1, segmentation="llm", structured_output="off")
        answers = {fragments[0]: ["TOM", "MARA"], fragments[1]: ["MARA"], fragments[2]: ["MARA"]}
        client = ScriptedModel(rows, answers)
        with contextlib.redirect_stdout(io.StringIO()), patch("time.sleep"):
            result = tp.run_three_pass(client, "m", source, params, chunk_size=6000, attribute_batch_size=1,
                                       cast=_load_orchestration_fixture_cast(("MARA", "TOM")), on_exhaustion="fail")
        self.assertEqual(["MARA", "MARA", "MARA", "NARRATOR"], [row["speaker"] for row in result])
        self.assertEqual(2, client.requests.count([fragments[0]]))

    def test_the_first_script_row_is_checked_after_a_runtime_split(self):
        # Tom's tag settles his line without the model, so Pass 2 picks the other
        # rows one by one. The fallback runtime then cuts every longer reply off.
        source = "“Leave the lantern, near the gate,” Mara whispered. “We will,” Tom said."
        rows = [spoken("Leave the lantern,"), spoken("near the gate,"), narrator("Mara whispered."),
                spoken("We will,"), narrator("Tom said.")]
        params = LLMGenParams(max_tokens=800, temperature=0.1, segmentation="llm", structured_output="off")
        answers = {"Leave the lantern,": ["TOM", "MARA"], "near the gate,": ["MARA"]}
        client = ScriptedModel(rows, answers, cut_off=lambda texts: len(texts) > 1)
        with contextlib.redirect_stdout(io.StringIO()), patch("time.sleep"):
            result = tp.run_three_pass(client, "m", source, params, chunk_size=6000, attribute_batch_size=25,
                                       cast=_load_orchestration_fixture_cast(("MARA", "TOM")), on_exhaustion="fail")
        self.assertEqual(["MARA", "MARA", "NARRATOR", "TOM", "NARRATOR"], [row["speaker"] for row in result])
        self.assertEqual(2, client.requests.count(["Leave the lantern,"]))
        self.assertNotIn("We will,", [text for request in client.requests for text in request])

    def test_a_run_refuses_a_wrong_early_row_at_every_batch_size(self):
        source = f"Dusk fell. {SOURCE}"
        rows = [narrator("Dusk fell."), *ROWS]
        params = LLMGenParams(max_tokens=800, temperature=0.1, segmentation="llm", structured_output="off")
        for size in (2, 3, 25):
            for wrong in ("Hey,", "look"):
                answers = {"Hey,": ["MARA"], "look": ["MARA"], "under the stone,": ["MARA"], wrong: ["TOM", "MARA"]}
                client = ScriptedModel(rows, answers)
                with self.subTest(size=size, wrong=wrong), \
                        contextlib.redirect_stdout(io.StringIO()), patch("time.sleep"):
                    result = tp.run_three_pass(client, "m", source, params, chunk_size=6000, attribute_batch_size=size,
                                               cast=_load_orchestration_fixture_cast(("MARA", "TOM")))
                    self.assertEqual(["NARRATOR", "MARA", "MARA", "MARA", "NARRATOR"],
                                     [row["speaker"] for row in result])
                    self.assertEqual(2, sum(wrong in request for request in client.requests))

    def test_a_run_accepts_the_right_speaker_before_a_lost_closing_mark(self):
        # Mara speaks the first line, which lost its closing mark. Tom answers her.
        # A tag that reached back to her line refused every right answer.
        source = "Dusk fell. “Is it far?” Tom said.\n\n“Let us dine quietly.\n\n“Agreed,” Tom said. “But hurry.”"
        rows = [narrator("Dusk fell."), spoken("Is it far?"), narrator("Tom said."), spoken("Let us dine quietly."),
                spoken("Agreed,"), narrator("Tom said."), spoken("But hurry.")]
        answers = {"Is it far?": ["TOM"], "Let us dine quietly.": ["MARA"], "Agreed,": ["TOM"], "But hurry.": ["TOM"]}
        params = LLMGenParams(max_tokens=800, temperature=0.1, segmentation="llm", structured_output="off")
        for mode in ("fail", "keep"):
            client = ScriptedModel(rows, answers)
            with self.subTest(mode=mode), contextlib.redirect_stdout(io.StringIO()), patch("time.sleep"):
                result = tp.run_three_pass(client, "m", source, params, chunk_size=6000, attribute_batch_size=25,
                                           on_exhaustion=mode, cast=_load_orchestration_fixture_cast(("MARA", "TOM")))
                self.assertEqual(["NARRATOR", "TOM", "NARRATOR", "MARA", "TOM", "NARRATOR", "TOM"],
                                 [row["speaker"] for row in result])
                self.assertFalse(any(row.get("attribution_unchecked") for row in result))
                self.assertEqual(1, len(client.requests))


@st.composite
def cut_scripts(draw):
    """-> (source, rows, the speaker each row's tag proves, the rows of one request)."""
    words = iter("amber birch cedar delta ember flint grove heath inlet jolly knoll larch".split())
    blocks, rows, proven = [], [narrator("Dusk fell.")], {}
    for _ in range(draw(st.integers(1, 3))):
        pieces = [next(words) for _ in range(draw(st.integers(1, 4)))]
        name = draw(st.sampled_from(("Mara", "Tom", None)))
        tag = f"{name} whispered." if name else "The door shut."
        pieces[-1] += "," if name else "."
        if name:
            proven.update(dict.fromkeys(range(len(rows), len(rows) + len(pieces)), name.upper()))
        blocks.append(f"“{' '.join(pieces)}” {tag}")
        rows += [*map(spoken, pieces), narrator(tag)]
    start = draw(st.integers(0, len(rows) - 1))
    stop = draw(st.integers(start, len(rows) - 1)) + 1
    return "Dusk fell.\n\n" + "\n\n".join(blocks), rows, proven, range(start, stop)


class CutScriptPropertyTests(unittest.TestCase):
    def test_uses_the_shared_profile(self):
        for settings in hypothesis_profile.given_test_settings(sys.modules[__name__]).values():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, settings)

    @given(case=cut_scripts())
    @example(case=("Dusk fell. " + SOURCE, [narrator("Dusk fell."), *ROWS],
                   {1: "MARA", 2: "MARA", 3: "MARA"}, range(1, 3)))
    def test_no_request_window_changes_what_the_tag_proves(self, case):
        source, rows, proven, window = case
        batch = [rows[index] for index in window]
        preceding = get_preceding_entries(rows, window)
        self.assertEqual({at: proven[index] for at, index in enumerate(window) if index in proven},
                         dict(get_attribution_tag_evidence(batch, source, CAST, None, preceding)))
        for at, index in enumerate(window):
            if rows[index]["type"] == "SPOKEN":
                right = [proven.get(i, "TOM") if rows[i]["type"] == "SPOKEN" else "NARRATOR" for i in window]
                right[at] = "TOM" if right[at] == "MARA" else "MARA"
                self.assertEqual([at + 1] if index in proven else [],
                                 get_findings(batch, right, source, preceding_entries=preceding))


class TagBeforeTheNextQuotationTests(unittest.TestCase):
    PAIRS = ("“”", '""', "«»", "„“", "「」")

    def get_tagged(self, first, rest, marks="“”"):
        source = f"{marks[0]}{first}{marks[1]} {rest.replace('“', marks[0]).replace('”', marks[1])}"
        return get_attribution_tag_evidence([spoken(first)], source, CAST)

    def test_a_tag_after_a_cut_off_quotation_may_lead_into_the_next(self):
        for marks in self.PAIRS:
            for dash in ("-", "--", "–", "—", "――", "―"):
                for rest in ("Mara interrupted, “Don't make excuses!”", "Mara said: “Don't make excuses!”",
                             "Mara said,\n“Don't make excuses!”", "Mara said,\n\n“Don't make excuses!”",
                             "Mara said, turning to the door, “Don't make excuses!”"):
                    with self.subTest(marks=marks, dash=dash, rest=rest):
                        self.assertEqual({}, self.get_tagged("I was only trying to" + dash, rest, marks))

    def test_a_clause_after_the_tag_may_lead_into_the_next(self):
        for end in ".!?…—":
            for clause in ("turning to the door,", "turning to the door:", "turning to Mr. Vale,", "turning to J. Vale,",
                           "turning... to the door,", "at 5.30 by the clock,", "and shut the door,",
                           "turning\nto the door,", "turning to the door,\n"):
                with self.subTest(end=end, clause=clause):
                    self.assertEqual({}, self.get_tagged("I won't go" + end, f"Mara replied, {clause} “Then stay.”"))

    def test_a_later_quotation_does_not_change_the_answer(self):
        for rest in ("Mara replied, turning to the door, “Then stay.” The rain fell. “go on.”",
                     "Mara replied, turning to the door, “Then stay.” Tom left. The rain fell, “Go on.”"):
            with self.subTest(rest=rest):
                self.assertEqual({}, self.get_tagged("I won't go.", rest))

    def test_a_sentence_that_goes_on_keeps_its_speaker(self):
        for first, rest in (
                ("I was only trying to—", "Mara said, “help you.”"), ("I was only trying to--", "Mara said, “help you.”"),
                ("I was only trying to—", "Mara said, turning to the door, “help you.”"),
                # Only the first letter counts, and only the next quotation.
                ("I was only trying to—", "Mara said, “help you, Tom.”"),
                ("I won't go.", "Mara replied, turning to the door, “then stay, Tom.” The rain fell. “Go.”"),
                ("I won't go.", "Mara replied, turning to the door, “then stay.”"),
                ("I won't go,", "Mara replied, turning to the door, “Then stay.”"),
                ("I won't go,", "Mara replied, “Then stay.”")):
            with self.subTest(first=first, rest=rest):
                self.assertEqual({0: "MARA"}, self.get_tagged(first, rest))
        # Two whole sentences: the tag may belong to either, whatever the next one starts with.
        self.assertEqual({}, self.get_tagged("I won't go.", "Mara replied, “then stay.”"))

    def test_a_tag_that_ends_before_the_next_quotation_keeps_its_speaker(self):
        for first in ("I won't go.", "I was only trying to—"):
            for rest in ("Mara said.", "Mara said. “Then stay.”", "Mara said, and left.",
                         "Mara said, turning to the door. “Then stay.”", "Mara said, turning to the door! “Then stay.”",
                         "Mara said, turning to the door.\n\n“Then stay.”", "Mara said, turning to the door\n\n“Then stay.”",
                         *(f"Mara said, and Tom left{stop} He was angry, “Then stay.”" for stop in ".!?。！？"),
                         "Mara said, turning to the door\n\nTom came in,\n\n“Then stay.”",
                         "Mara said, and left (at last). Tom came in, “Then stay.”",
                         "Mara said, reading the word “Closed” aloud.", "said Mara, turning to the door, “Then stay.”"):
                with self.subTest(first=first, rest=rest):
                    self.assertEqual({0: "MARA"}, self.get_tagged(first, rest))
        # A comma after the closing mark ties the tag to the words before it.
        for source in ("“I won't go.”, Mara said, “Then stay.”", "“I won't go.”; Mara said: “Then stay.”"):
            with self.subTest(source=source):
                self.assertEqual({0: "MARA"}, get_attribution_tag_evidence([spoken("I won't go.")], source, CAST))

    def test_the_wrong_answer_is_no_longer_forced(self):
        source = "“I was only trying to—” Mara interrupted, “Don't make excuses!”"
        rows = [spoken("I was only trying to—"), narrator("Mara interrupted,"), spoken("Don't make excuses!")]
        self.assertEqual([], get_findings(rows, ("TOM", "NARRATOR", "MARA"), source))
        # A quotation cut into rows is freed as a whole too.
        cut = [spoken("I was only"), spoken("trying to—"), *rows[1:]]
        self.assertEqual({3: "MARA"}, get_attribution_tag_evidence(cut, source, CAST))


if __name__ == "__main__":
    unittest.main()
