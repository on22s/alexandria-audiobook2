"""Changing only the separator can invalidate a quote continuation."""

import unittest
from dataclasses import replace

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile  # noqa: F401
from tests.test_admitted_speech_cuts import AUTO, LEFT, LEXICAL, get_chunks, get_prompt_sizes
from three_pass_generate import get_step1_quote_resolutions


class SpeechCutProperties(unittest.TestCase):
    @given(size=st.integers(72, 210), gap=st.sampled_from([" ", "  ", " \n", " \r\n", " \n\n"]),
           marks=st.sampled_from(["“”", '""']))
    @example(size=600, gap=" ", marks="“”")
    def test_only_one_physical_line_carries_speech(self, size, gap, marks):
        left = marks[0] + "Walk past the bridge slowly and watch the river " * (size // 48) + "and wait"
        right = "until we reach the other side." + marks[1]
        chunks = get_chunks(left + gap + right, len(left))
        self.assertEqual([left, right], chunks)
        self.assertEqual("quote_presegmented_continuation" if not gap.strip(" ") else None,
                         get_step1_quote_resolutions(chunks, AUTO)[1])

    @given(words=st.integers(154, 186), margin=st.integers(-8, 3))
    @example(words=175, margin=0)
    @example(words=175, margin=-1)
    def test_relocation_stops_exactly_at_the_full_request_limit(self, words, margin):
        tail = "Green. " + "go " * words + "home."
        original = [LEFT, tail]
        moved = [LEFT.rsplit(" Nora", 1)[0], "Nora hurried past the Rev. " + tail]
        required, = get_prompt_sizes(moved, LEXICAL)
        params = replace(LEXICAL, max_input_tokens=required + margin)
        result = get_chunks(LEFT + " " + tail, len(LEFT), params)
        self.assertEqual(original if margin < 0 else moved, result)
        self.assertLessEqual(max(get_prompt_sizes(result, params)), params.max_input_tokens)
