"""Check carried delimiters and printed cues through the Step 1 reader (#4329)."""
import unittest

from hypothesis import example, given, strategies as st

import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams
from tests import hypothesis_profile  # noqa: F401 - use the bounded CI profile
from tests.test_issue_3784_long_single_quotes import read_rows


class CarriedStraightCloserProperties(unittest.TestCase):
    @given(gap=st.sampled_from((" ", "\xa0", "\u202f", "  ")), joined=st.booleans(),
           first=st.sampled_from(('"Wait', '"Please wait,')))
    @example(gap=" ", joined=False, first='"Please wait,')
    @example(gap=" ", joined=True, first='"Please wait,')
    def test_an_unpaired_pause_leaves_only_its_own_paragraph_to_the_reply(self, gap, joined, first):
        body = gap.join("...") + " Mira hesitated, then put the key back."
        middle, last = '"' + body, '"On second thought, go ahead," she said.'
        chunks = [first, *([middle + "\n\n" + last] if joined else [middle, last])]
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
        params = LLMGenParams(segmentation="auto")
        for role in ("-", "+"):
            rows = read_rows(role + body)
            if joined:
                rows += read_rows("+On second thought, go ahead,", "-she said.")
            report = worker.validate_segment_for_params(chunks[1], rows, params, analysis)
            self.assertTrue(report["passed"], report["findings"])

    @given(gap=st.sampled_from((" ", "\xa0", "\u202f", "  ")), joined=st.booleans())
    @example(gap=" ", joined=False)
    @example(gap="\xa0", joined=True)
    def test_a_pause_can_reopen_speech_that_closes_in_the_next_paragraph(self, gap, joined):
        speech = gap.join("...") + " I am still here."
        middle, last = '"' + speech, '"Stay close," she said.'
        chunks = ['"Wait', *([middle + "\n\n" + last] if joined else [middle, last])]
        analyses = list(pq.iter_chunk_quote_analyses(chunks))
        self.assertEqual(read_rows("+Wait", "+" + speech, "+Stay close,", "-she said."),
                         [row for a in analyses for row in a["regions"]])
        self.assertFalse(any(a["repairs"] for a in analyses))

    @given(padding=st.sampled_from((" ", "\t", "\xa0", "\u202f")), joined=st.booleans(),
           indent=st.sampled_from(("", " ", "\t")), mark=st.sampled_from(('"', "＂")))
    @example(padding=" ", joined=False, indent="", mark='"')
    @example(padding=" ", joined=True, indent="", mark='"')
    def test_padded_paragraphs_have_the_same_roles_across_a_cut(self, padding, joined, indent, mark):
        opening = indent + mark + padding
        middle = opening + "Before leaving, remember the key."
        last = opening + "And come straight home." + padding + mark + " she said."
        chunks = [opening + "Wait,", *([middle + "\n\n" + last] if joined else [middle, last])]
        analyses = list(pq.iter_chunk_quote_analyses(chunks))
        self.assertEqual(read_rows("+Wait,", "+Before leaving, remember the key.", "+And come straight home.",
                                   "-she said."), [row for a in analyses for row in a["regions"]])
        self.assertFalse(any(a["repairs"] for a in analyses))

    @given(indent=st.sampled_from(("", "  ", "\t", "\n\n")), gap=st.sampled_from((" ", "\n", "\n\n", "\xa0")),
           sign=st.sampled_from(("Closed", "Open", "Exit", "No visitors", "Keep out", " Closed ", "...Closed")))
    @example(indent="", gap=" ", sign="Closed")
    def test_a_cut_before_the_closer_preserves_the_roles_of_later_pairs(self, indent, gap, sign):
        narration = f'She left. The sign read "{sign}".'
        chunk = indent + '"' + gap + narration + ' "Yes" was the answer.'
        _, analysis = pq.iter_chunk_quote_analyses(['"Wait,', chunk])
        self.assertEqual(len(indent), analysis["outer_quote_closers"][0])
        self.assertEqual(read_rows("-" + narration, "+Yes", "-was the answer."),
                         worker.get_settled_marks_regions(chunk, analysis))

    @given(name=st.sampled_from(("Closed", "Mira", "Tomas")),
           marks=st.text(alphabet=".!?…—–", min_size=1, max_size=10))
    @example(name="Closed", marks=".")
    def test_punctuation_alone_cannot_turn_the_word_before_it_into_a_name(self, name, marks):
        analysis = pq.analyze_outer_quote_regions(f'{name} "{marks}"')
        self.assertEqual(read_rows("-" + name, "+" + marks), analysis["regions"])
