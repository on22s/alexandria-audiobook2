"""Changing only the separator can invalidate a quote continuation."""

import unittest
from dataclasses import replace
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import pass_quality as pq
import roxy_system_quotes as quotes
import sylphiette_segment_cut_plan as planner
import three_pass_generate as tp
from generate_script import split_into_chunk_records
from llm_request_budget import get_prompt_token_estimate
from lmstudio_settings import TokenBudgetError
from tests import hypothesis_profile  # noqa: F401
from tests.test_admitted_speech_cuts import AUTO, LEFT, LEXICAL, get_chunks, get_prompt_sizes
from three_pass_generate import get_step1_quote_resolutions

OWN_STYLES = ("‘’", "””", "''", "»»", "‚‘", "›‹")
SIZE = 470
# What a piece of a paragraph starts with. `<` and `>` stand for the marks of the book.
LEADS = {"plain": "", "closed": "<The paper fell.> ", "opening": "<Keep walking. ", "closing": "The door was shut.> "}


def get_book(paragraphs, style):
    """-> a book whose paragraphs are pieces of one chunk each. After `Rev.` a cut is risky, so the planner tries to move it."""
    texts = []
    for pieces in paragraphs:
        text, after_risky = "", False
        for lead, is_risky in pieces:
            start = ("Green. " if after_risky else "We walked on along the old road by the river. ") + LEADS[lead]
            last = "Nora hurried past the Rev. " if is_risky else ""
            # Without a risky cut of its own, a piece behind one leaves room for the sentence that can move there.
            room = SIZE - len(start) - len(last or after_risky * "Nora hurried past the Rev. ")
            text += start + "The road went on" + (" and on" * room)[:room - 18] + ". " + last  # Few places for another cut.
            after_risky = is_risky
        texts.append(text.strip())
    texts += [f"<Short turn {n},> said Alice." for n in range(6)]
    return "\n\n".join(texts).replace("<", style[0]).replace(">", style[1])


def get_fresh_size(chunks, index, start, params, is_last):
    """-> the largest request of the chunks from `index` on when each chunk is read again, or 0 without a request.

    `start` is the first chunk of their paragraph. Nothing is remembered from an earlier move.
    """
    largest = 0
    analyses = list(pq.iter_chunk_quote_analyses(chunks, earlier_reading=True, allow_open_end=not is_last))
    for at in range(index, len(chunks)):
        analysis = analyses[at]
        if params.quotation_style and any(map(quotes._LOOSE_MARK.search, chunks[start:at])):
            analysis = {**analysis, "previous_quote_tail": chunks[at - 1][-240:], "unmarked_start": True}
        if tp.quote_regions_decision("auto", chunks[at], analysis, auto_quote_roles=True)[0] is None:
            system, _ = tp.get_segment_request_prompts(params, chunk=chunks[at], quote_analysis=analysis)
            user = tp.get_segment_user_prompt(chunks[at], analysis)
            largest = max(largest, get_prompt_token_estimate([{"content": system}, {"content": user}]))
    return largest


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

    @given(style=st.sampled_from([*OWN_STYLES, "“”"]), context=st.sampled_from([None, 32768]),
           paragraphs=st.lists(st.lists(st.tuples(st.sampled_from(sorted(LEADS)), st.booleans()), min_size=3, max_size=5),
                               min_size=1, max_size=2))
    # The mark is in the second piece. Then no paragraph has one, or only an earlier one has. The last book has ordinary marks.
    @example(style="‘’", context=None,
             paragraphs=[[("plain", False), ("closed", False), ("plain", True), ("plain", False)]])
    @example(style="‘’", context=None, paragraphs=[[("plain", False), ("plain", True), ("plain", False)]] * 2)
    @example(style="‘’", context=32768, paragraphs=[[("plain", False), ("plain", True), ("plain", False)]] * 2)
    @example(style="‘’", context=None, paragraphs=[[("closed", False), ("plain", True), ("plain", False)],
                                                  [("plain", False), ("plain", True), ("plain", False)]])
    @example(style="»»", context=None, paragraphs=[[("closed", False), ("plain", True), ("plain", False)],
                                                  [("plain", False), ("plain", True), ("plain", False)]])
    @example(style="“”", context=None, paragraphs=[[("closed", False), ("plain", True), ("plain", False)]])
    def test_a_move_and_the_cuts_do_not_depend_on_what_was_read_before(self, style, context, paragraphs):
        """A move gets the answer of a fresh reading, and a change in the reader of the book's marks moves no cut (#3195)."""
        book = get_book(paragraphs, style)
        params = replace(AUTO, segment_system_prompt="Segment the source.", segment_user_prompt_template="{chunk}",
                         quotation_style=style if style in OWN_STYLES else "")
        needed = []

        def split(text, **options):
            def fits(pieces, index, prior_text, is_last, start):
                answer = options["fits_relocated_group"](pieces, index, prior_text, is_last, start)
                needed.append(get_fresh_size([prior_text(at) for at in range(index)] + list(pieces), index, start, params, is_last))
                self.assertEqual(params.max_input_tokens is None or needed[-1] <= params.max_input_tokens, answer)
                return answer

            return split_into_chunk_records(text, **{**options, "fits_relocated_group": fits})

        def plan():
            try:
                return get_chunks(book, SIZE, params)
            except TokenBudgetError:
                return None

        with patch.object(planner, "split_into_chunk_records", split):
            chunks = plan()
        # Only the fixed reading asks the model about the short turns, which are the last chunk.
        needed.append(get_fresh_size(chunks, len(chunks) - 1, len(chunks) - 1, params, True))
        # Each limit is what a move or that chunk needs, or one token less.
        for limit in sorted({size - less for size in needed if size for less in (0, 1)}):
            params = replace(params, max_input_tokens=limit, context_length=context)
            with patch.object(planner, "split_into_chunk_records", split):
                chunks = plan()
            with patch.object(quotes, "_get_chunk_marks", return_value=None):
                self.assertEqual(chunks, plan())
