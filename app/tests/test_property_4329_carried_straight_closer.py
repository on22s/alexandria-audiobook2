"""Check carried delimiters and printed cues through the Step 1 reader (#4329)."""
import unittest

from hypothesis import example, given, strategies as st

import pass_quality as pq
import three_pass_generate as worker
from tests import hypothesis_profile  # noqa: F401 - use the bounded CI profile
from tests.test_issue_3784_long_single_quotes import read_rows


class CarriedStraightCloserProperties(unittest.TestCase):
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
