"""Step 1 needs the source gap as well as the two sides of a cut (#3195, #3196)."""

import json
import unittest
from dataclasses import replace
from unittest.mock import patch

import pass_quality as pq
import roxy_system_quotes as quotes
import sylphiette_segment_cut_plan as planner
import sylphiette_segment_step as step
import three_pass_generate as tp
from generate_script import LLMGenParams, split_into_chunk_records
from llm_request_budget import get_prompt_token_estimate
from lmstudio_settings import TokenBudgetError
from quotation_style import KNOWN_STYLES, STYLE_CLOSERS, get_book_style
from three_pass_run_spec import canonical_spec

SPEECH = "“" + "The morning light moved across the floor slowly. " * 25 + "Now wait.”"
LEFT = "“Keep walking. " + "The clerks set the papers aside. " * 17 + "Nora hurried past the Rev."
BOOK = LEFT + " Green. " + "go " * 175 + "home."
AUTO = LLMGenParams(segmentation="auto")
LEXICAL = LLMGenParams(segmentation="lexical", max_input_tokens=186,
                       segment_system_prompt="Segment the source.", segment_user_prompt_template="{chunk}")
# The long prompt keeps a limit above the size of a Step 2 request. A wide window leaves no room for a rescue.
TIGHT = replace(AUTO, segment_system_prompt="Segment the source. " * 1000, segment_user_prompt_template="{chunk}",
                instruct_system_prompt="Instruct.", instruct_user_prompt_template="{batch}", context_length=32768)
OLD_AUTO = "context_binary_tail_parse_agreement_quote_roles_bounded_splits"
OLD_NATIVE = "context_parse_agreement_quote_roles_original_cuts"
OLD_RANK = "context_binary_tail_event_phrase_rank_bounded_splits"


def get_chunks(text, size, params=AUTO, plan=True):
    return [r["text"] for r in tp.get_segment_chunk_records(text, size, params, relocate_source_cuts=plan)]


def get_prompt_sizes(chunks, params, roles=False):
    sizes = []
    analyses = pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=roles, style=params.quotation_style)
    for chunk, analysis in zip(chunks, analyses, strict=True):
        if tp.quote_regions_decision(params.segmentation, chunk, analysis, auto_quote_roles=roles)[0] is None:
            system, template = tp.get_segment_request_prompts(params, chunk=chunk, quote_analysis=analysis)
            user = tp.get_segment_user_prompt(template.format(chunk=chunk), analysis)
            sizes.append(get_prompt_token_estimate([{"content": system}, {"content": user}]))
    return sizes


def get_open_speech_book(style, paragraph="We walked on along the old road by the river. "):
    """-> a book in which one speech has no closer. The reader of its marks carries that speech through the long paragraphs."""
    opener, closer = style
    return "\n\n".join([*(f"{opener}Short turn {n},{closer} said Alice." for n in range(6)),
                        f"{opener}Keep to the left, said Idris.", *[(paragraph * 30).strip()] * 2, (paragraph * 50).strip()])


def get_own_marks_book(style):
    """-> a book in its own marks that is one request for one reading of them and several for another."""
    walk = "Mira saw the dog sleeping by the old gate in the dark and she walked on. " * 4
    return "\n\n".join([f"{style[0]}Good morning, all of you.{style[1]} She sat down. {walk}".strip(),
                        f"{style[0]}The lamps are lit,{style[1]} said Idris. {walk}".strip()] * 21)


class AdmittedSpeechTests(unittest.TestCase):
    def test_proven_speech_keeps_every_word_and_makes_no_requests(self):
        for context in (None, 8192):
            params = replace(AUTO, context_length=context)
            for plan in (True, tp.NATIVE_AUTO_QUOTE_PLAN):
                with self.subTest(plan=plan, context=context):
                    chunks = get_chunks(SPEECH, 600, params, plan)
                    self.assertEqual([600, 599, 35], list(map(len, chunks)))
                    decisions = tp.get_step1_quote_decisions(chunks, params)
                    self.assertEqual(["quote_presegmented_continuation"] * 3, [d[1] for d in decisions])
                    rows = [row for entries, _, _ in decisions for row in entries]
                    self.assertEqual(["SPOKEN"] * 3, [r["type"] for r in rows])
                    self.assertEqual(SPEECH[1:-1], " ".join(r["text"] for r in rows))
                    settings = dict(chunk_size=600, segmentation="auto", relocate_source_cuts=plan)
                    self.assertEqual(0, tp.get_three_pass_planned_calls(SPEECH, settings, params)[1])

    def test_a_line_feed_between_complete_turns_is_not_continuation(self):
        text = '"Come in." said Jan.\n"No -- I won\'t."'
        records = split_into_chunk_records(text, 21)
        self.assertTrue(records[0]["continues_paragraph_to_next"])
        self.assertTrue(records[1]["continues_paragraph_from_previous"])
        self.assertIsNone(tp.get_step1_quote_resolutions(get_chunks(text, 21), AUTO)[1])

    def test_only_the_proven_run_in_a_book_inherits_speech(self):
        repeated = SPEECH[:600] + " \n" + SPEECH[601:]
        chunks = get_chunks("At noon.\n \nA bell rang.\n\n" + SPEECH + "\n\n" + repeated, 600)
        self.assertEqual(chunks[1:4], chunks[4:])
        decisions = tp.get_step1_quote_resolutions(chunks, AUTO)
        self.assertEqual(["quote_presegmented_continuation"] * 3, decisions[1:4])
        self.assertEqual([None, None], decisions[-2:])
        # An earlier speech lost its closing mark, so the marks after it prove nothing.
        unclosed = get_chunks("“" + "The gate stayed shut all day. " * 19 + "It rained.\n\n" + SPEECH, 600)
        self.assertEqual(chunks[1:4], unclosed[1:])
        self.assertEqual([None, None], tp.get_step1_quote_resolutions(unclosed, AUTO)[2:])
        straight = '"' + SPEECH[1:-1] + '"'
        pair = get_chunks(SPEECH + "\n\n" + straight, 600)
        self.assertEqual(["quote_presegmented_continuation"] * 6, tp.get_step1_quote_resolutions(pair, AUTO))
        for text in ("The sign read " + SPEECH, "The title was " + SPEECH + ".", "The book was called " + SPEECH,
                     SPEECH + " she said.", SPEECH.replace("light", "“light”", 1)):
            with self.subTest(opening=text[:30]):
                self.assertIsNone(tp.get_step1_quote_resolutions(get_chunks(text, 600), AUTO)[1])
        nested = ("“He muttered, ‘Go away now,’ and walked on. "
                  + "The morning light moved across the floor slowly. " * 24 + "Now wait.”")
        self.assertEqual([None, None, None], tp.get_step1_quote_resolutions(get_chunks(nested, 600), AUTO))

    def test_line_boundary_or_missing_closer_cannot_authorize_skip_or_fallback(self):
        left, tail = SPEECH[:600], SPEECH[601:]
        self.assertEqual(" ", SPEECH[600])
        for gap in ("\n", "\r\n", "\n \n", "\u2028", "\u2029", " "):
            with self.subTest(gap=gap):
                source = left + gap + (tail[:-1] if gap == " " else tail)
                chunks = get_chunks(source, 600)
                self.assertIsNone(tp.get_step1_quote_resolutions(chunks, AUTO)[1])
                analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
                self.assertTrue(tp.is_marks_split_unvouched(analysis))
                self.assertEqual([], step._get_marks_split(chunks[1], analysis, AUTO))

    def test_old_plans_and_plain_strings_have_no_proof(self):
        params = replace(AUTO, context_length=8192)
        chunks = get_chunks(SPEECH, 600, params)
        for plan in (OLD_NATIVE, OLD_AUTO, "parse_agreement_quote_roles_bounded_splits"):
            self.assertIs(True, tp.get_auto_quote_policy(plan))
            self.assertEqual(plan, tp.get_checkpoint_cut_plan(tp.get_saved_plan_fields(plan)))
            old = get_chunks(SPEECH, 600, params, plan)
            self.assertEqual(chunks, old)
            self.assertEqual([None, None], tp.get_step1_quote_resolutions(old, params)[1:])
        for plain in (json.loads(json.dumps(chunks)), chunks[:-1], [chunks[0], "Changed.", chunks[2]],
                      [chunks[0], "wrong words.", chunks[2]]):
            self.assertIsNone(tp.get_step1_quote_resolutions(plain, params)[1])
        verified = list(pq.iter_chunk_quote_analyses(chunks))[1]
        self.assertFalse(tp.is_marks_split_unvouched(verified))
        self.assertEqual([{"type": "SPOKEN", "text": chunks[1]}], step._get_marks_split(chunks[1], verified, params))
        self.assertFalse(tp.validate_segment_for_params(
            chunks[1], [{"type": "NARRATOR", "text": chunks[1]}], params, verified)["passed"])
        adaptive = next(pq.iter_chunk_quote_analyses(
            [chunks[1]], initial_depth=1, initial_outer_opener="“", previous_tail=chunks[0], allow_open_end=True))
        self.assertTrue(tp.is_marks_split_unvouched(adaptive))
        opted_in = replace(AUTO, model_system=True)
        self.assertTrue(tp.is_marks_split_unvouched(
            list(pq.iter_chunk_quote_analyses(get_chunks(SPEECH, 600, opted_in)))[1]))

    def test_proof_requires_both_flags_and_exact_source_offsets(self):
        records = split_into_chunk_records(SPEECH, 600)

        def resolutions(source, pieces):
            return tp.get_step1_quote_resolutions(
                [r["text"] for r in planner._get_speech_records(source, pieces)], AUTO)

        self.assertIsNotNone(resolutions(SPEECH, records)[1])
        self.assertIsNone(resolutions(SPEECH[:600] + " lost " + SPEECH[601:], records)[1])
        self.assertIsNone(resolutions(SPEECH + " lost", records)[1])
        for index, key in ((0, "continues_paragraph_to_next"), (1, "continues_paragraph_from_previous"),
                           (0, "cut_inside_quote"), (1, "cut_inside_quote")):
            for value in (None, 1):
                with self.subTest(index=index, key=key, value=value):
                    pieces = [dict(r) for r in records]
                    if value is None:
                        del pieces[index][key]
                    else:
                        pieces[index][key] = value
                    self.assertIsNone(resolutions(SPEECH, pieces)[1])
        parent = list(pq.iter_chunk_quote_analyses(get_chunks(SPEECH, 600), unverified_parent=True))
        self.assertTrue(tp.is_marks_split_unvouched(parent[1]))


class RelocationBudgetTests(unittest.TestCase):
    def test_only_fresh_short_input_limited_plans_get_the_new_rank_marker(self):
        marker = tp.get_context_cut_plan(True, 602, LEXICAL)
        self.assertIs(False, tp.get_auto_quote_policy(marker))
        self.assertEqual(marker, tp.get_context_cut_plan(True, 30000, LEXICAL))
        self.assertIs(True, tp.get_context_cut_plan(True, 30001, LEXICAL))
        self.assertIs(True, tp.get_context_cut_plan(True, 30000, replace(LEXICAL, segmentation="quotes")))
        self.assertIs(True, tp.get_context_cut_plan(True, 30000, replace(LEXICAL, max_input_tokens=None)))
        self.assertIs(False, tp.get_auto_quote_policy(1))
        self.assertIs(True, tp.get_auto_quote_policy(True))
        for plan in (tp.AUTO_QUOTE_CUT_PLAN, tp.CONTEXT_BINARY_AUTO_CUT_PLAN, tp.NATIVE_AUTO_QUOTE_PLAN):
            self.assertIs(True, tp.get_auto_quote_policy(plan))
            self.assertEqual(plan, tp.get_context_cut_plan(plan, 602, LEXICAL))
        self.assertIs(False, tp.get_context_cut_plan(False, 602, LEXICAL))

    def test_proposal_uses_the_runs_brackets_and_ending_with_the_fixed_reading(self):
        params = replace(LEXICAL, bracket_roles={"angle": "system"}, max_input_tokens=400)
        with (patch.object(planner, "iter_chunk_quote_analyses", wraps=pq.iter_chunk_quote_analyses) as reads,
              patch.object(planner, "get_segment_request_prompts", wraps=tp.get_segment_request_prompts) as prompts):
            pieces = get_chunks(BOOK, 602, params)
        self.assertEqual([575, 564], list(map(len, pieces)))
        self.assertEqual(params.bracket_roles, reads.call_args.kwargs["bracket_roles"])
        # A later quote reading must not move the cuts of a saved book.
        self.assertEqual({True}, {call.kwargs["earlier_reading"] for call in reads.call_args_list})
        analysis = prompts.call_args.kwargs["quote_analysis"]
        self.assertTrue(analysis["unmarked_start"])
        self.assertEqual(pieces[0][-240:], analysis["previous_quote_tail"])

    def test_short_proposal_includes_the_ending_even_without_a_context_size(self):
        original = [r["text"] for r in split_into_chunk_records(BOOK, 602)]
        moved = [r["text"] for r in split_into_chunk_records(BOOK, 602, relocate_source_cuts=True)]
        self.assertEqual([602, 537], list(map(len, original)))
        self.assertEqual([575, 564], list(map(len, moved)))
        self.assertEqual(moved, get_chunks(BOOK, 602, LEXICAL, tp.EVENT_PHRASE_RANK_CUT_PLAN))
        self.assertEqual(original, get_chunks(BOOK, 602, LEXICAL))
        limit, = get_prompt_sizes(moved, LEXICAL)
        original_limit, = get_prompt_sizes(original, LEXICAL)
        self.assertGreater(original_limit, 186)
        self.assertGreater(limit, original_limit)
        settings = dict(chunk_size=602, segmentation="lexical", max_tokens=4096)
        with self.assertRaisesRegex(TokenBudgetError, rf"segment prompt estimate \({original_limit}\).*186"):
            tp.build_three_pass_request_preflight(BOOK, settings, 0, 1, params=LEXICAL)
        for context in (None, 4096):
            for bound, expected in ((limit - 1, original), (limit, moved)):
                params = replace(LEXICAL, max_input_tokens=bound, context_length=context)
                with self.subTest(context=context, bound=bound):
                    chunks = get_chunks(BOOK, 602, params)
                    self.assertEqual(expected, chunks)
                    self.assertLessEqual(max(get_prompt_sizes(chunks, params)), bound)

    def test_a_move_in_a_book_with_its_own_marks_leaves_room_for_the_ending(self):
        book = ("‘Good morning, all of you.’ She sat down.\n\n" * 12 + "‘" + LEFT[1:] + " Green. " + "go " * 150 + "home.’")
        self.assertEqual("‘’", get_book_style(book))
        params = replace(AUTO, segment_system_prompt="Segment the source.", segment_user_prompt_template="{chunk}")
        original = [r["text"] for r in split_into_chunk_records(book, 602)]
        moved = get_chunks(book, 602, params)
        self.assertNotEqual(original, moved)
        limit, needed = (max(get_prompt_sizes(chunks, params, True)) for chunks in (original, moved))
        self.assertGreater(needed, limit)
        for plan in (True, tp.NATIVE_AUTO_QUOTE_PLAN):
            for style in (None, "‘’"):
                for bound in range(limit, needed + 1):
                    with self.subTest(plan=plan, style=style, bound=bound):
                        chunks = get_chunks(book, 602, replace(params, max_input_tokens=bound, quotation_style=style), plan)
                        self.assertLessEqual(max(get_prompt_sizes(chunks, params, True)), bound)

    def test_context_plan_keeps_the_limit_and_replays_older_layouts(self):
        params = replace(LEXICAL, context_length=4096)
        for plan in (OLD_RANK, True):
            with self.assertRaisesRegex(TokenBudgetError, "Pass-1"):
                get_chunks(BOOK, 602, params, plan)
        self.assertEqual(OLD_RANK, tp.get_checkpoint_cut_plan({"relocate_source_cuts": OLD_RANK}))
        for params in (LEXICAL, replace(LEXICAL, context_length=4096, max_input_tokens=340)):
            receipt = canonical_spec(prepared_text=BOOK, model_name="fixture", chunk_size=602, params=params,
                                     options={}, relocate_source_cuts=True)
            plan = tp.get_source_cut_plan(receipt["spec"])
            self.assertNotIn(plan, (OLD_RANK, tp.EVENT_PHRASE_RANK_CUT_PLAN))
            replay = tp.get_segment_chunk_records(BOOK, 602, params, relocate_source_cuts=plan)
            self.assertEqual(receipt["chunk_records"], replay)
            self.assertEqual(receipt["spec"]["chunk_digests"], tp.get_segment_chunk_digests(replay))

    def test_a_closed_turn_does_not_charge_the_next_move_for_an_ending(self):
        intro = "\n\n".join(f"‘Short turn {n},’ said Alice." for n in range(8))
        book = intro + "\n\n" + BOOK[1:]
        self.assertEqual("‘’", get_book_style(book))
        params = replace(AUTO, segment_system_prompt="Segment the source.", segment_user_prompt_template="{chunk}")
        original = [r["text"] for r in split_into_chunk_records(book, 601)]
        moved = [r["text"] for r in split_into_chunk_records(book, 601, relocate_source_cuts=True)]
        limit = max(get_prompt_sizes(moved, params, True))
        # With a context size every chunk has to fit, and the fixed reading also asks the model about the opening turns.
        opening, = get_prompt_sizes(moved[:1], replace(params, quotation_style=""), True)
        self.assertEqual(intro, moved[0])
        self.assertLess(max(limit, opening), max(get_prompt_sizes(original, params, True)))
        for context, bound in ((None, limit), (4096, max(limit, opening))):
            for style in ("‘’", None):
                with self.subTest(context=context, style=style):
                    tight = replace(params, quotation_style=style, max_input_tokens=bound, context_length=context)
                    self.assertEqual(moved, get_chunks(book, 601, tight))

    def test_a_later_reading_of_the_books_own_marks_does_not_move_its_cuts(self):
        for style in ("‘’", "””", "''", "»»", "‚‘", "›‹"):
            book = get_own_marks_book(style)
            self.assertEqual(style, get_book_style(book))
            for context, output, size in ((8192, 1024, 24000), (4096, 1024, 12000)):
                params = replace(AUTO, context_length=context, max_tokens=output, hard_max_tokens=output,
                                 quotation_style=style)
                for plan in (True, tp.NATIVE_AUTO_QUOTE_PLAN):
                    with self.subTest(style=style, context=context, plan=plan):
                        with patch.object(quotes, "_get_chunk_marks", return_value=None):
                            before = get_chunks(book, size, params, plan)
                        self.assertEqual(before, get_chunks(book, size, params, plan))

    def test_word_apostrophes_do_not_add_an_ending_to_narration(self):
        intro = "\n\n".join(f"‘Short turn {n},’ said Alice." for n in range(6))
        params = replace(AUTO, segment_system_prompt="Segment the source.", segment_user_prompt_template="{chunk}",
                         max_input_tokens=198)
        for sentence in ("Keep walking.", "Don't follow.", "Don’t follow."):
            book = intro + "\n\n" + BOOK[1:].replace("Keep walking.", sentence)
            self.assertEqual("‘’", get_book_style(book))
            moved = [r["text"] for r in split_into_chunk_records(book, 601, relocate_source_cuts=True)]
            self.assertEqual([172, 574, 564], list(map(len, moved)))
            self.assertEqual(params.max_input_tokens, max(get_prompt_sizes(moved, params, True)))
            for context in (None, 4096):
                with self.subTest(sentence=sentence, context=context):
                    self.assertEqual(moved, get_chunks(book, 601, replace(params, context_length=context)))

    def test_a_mark_before_the_proposed_pieces_counts_across_an_unmarked_chunk(self):
        params = replace(AUTO, segment_system_prompt="Segment the source. " * 25, segment_user_prompt_template="{chunk}")
        for style in ("‘’", "””", "''", "»»", "‚‘", "›‹"):
            intro = "\n\n".join(f"{style[0]}Short turn {n},{style[1]} said Alice." for n in range(6))
            opening = style[0] + "The paper fell. " * 28 + "The door was locked."
            middle = "We walked on. " + "The clerks set the papers aside. " * 13
            last = "Nora hurried past the Rev. Green. " + "go " * 130 + "home." + style[1]
            book = intro + "\n\n" + opening + " " + middle + last
            moved = [intro, opening, middle.strip(), last]
            limit = max(get_prompt_sizes(moved, params, True))
            with self.subTest(style=style), patch.object(
                    planner, "get_segment_request_prompts", wraps=tp.get_segment_request_prompts) as prompts:
                self.assertEqual(style, get_book_style(book))
                self.assertEqual(moved, get_chunks(book, 470, replace(params, max_input_tokens=limit)))
                endings = [call.kwargs["quote_analysis"]["previous_quote_tail"] for call in prompts.call_args_list]
                self.assertEqual([chunk[-240:] for chunk in moved[1:3]], endings)
                with self.assertRaisesRegex(TokenBudgetError, "Pass-1"):
                    get_chunks(book, 470, replace(params, max_input_tokens=limit - 1, context_length=4096))

    def test_only_an_earlier_mark_in_the_same_paragraph_adds_an_ending_to_a_move(self):
        fall, clerks = "The paper fell. ", "The clerks set the papers aside. "
        # Each piece fills a chunk. The last move is the only one that `limit` can stop.
        plain = fall * 28 + "The door was locked. "
        move = "We walked on. " + clerks * 13 + "Nora hurried past the Rev. Green. " + "go " * 130 + "home."
        first = "We walked on. " + clerks * 13 + "Nora hurried past the Rev. Hale. " + "run " * 90 + "home."
        params = replace(AUTO, segment_system_prompt="Segment the source.", segment_user_prompt_template="{chunk}")
        for style in ("‘’", "””", "''", "»»", "‚‘", "›‹", "“”"):
            opener, closer = style
            intro = "\n\n".join(f"{opener}Short turn {n},{closer} said Alice." for n in range(6))
            opening = opener + plain
            closed = f"{opener}The paper fell.{closer} " + fall * 27 + "The door was shut. "
            closing = f"The door was shut.{closer} " + fall * 28
            is_own = style != "“”"
            # The fixed reading pairs `»` with `«`, so in this style a turn leaves a speech open in all later chunks.
            is_open = style == "»»"
            for name, book, has_ending in (
                    ("a mark in the second piece", [intro, plain + closed + move], is_own),
                    ("a mark in the first and the third piece", [intro, closed + plain + closed + move], is_own),
                    ("a closing mark only", [intro, opening.strip(), closing + move], is_own),
                    ("no mark", [intro, plain + move], is_open),
                    ("no mark in the first paragraph", [plain + move, intro], False),
                    ("a mark before a move in an earlier paragraph", [intro, closed + first, plain + move], is_open)):
                book = "\n\n".join(book)
                original, moved = ([r["text"] for r in split_into_chunk_records(book, 470, relocate_source_cuts=relocate)]
                                   for relocate in (False, True))
                at, = (at for at, chunk in enumerate(moved) if chunk.startswith("Nora hurried past the Rev. Green."))
                self.assertNotIn(moved[at], original)
                sizes = []
                for before, chunk in ((moved[at - 2], moved[at - 1]), (moved[at - 1], moved[at])):
                    ending = {"previous_quote_tail": before[-240:] if has_ending else "", "unmarked_start": True}
                    system, _ = tp.get_segment_request_prompts(params, chunk=chunk, quote_analysis=ending)
                    sizes.append(get_prompt_token_estimate(
                        [{"content": system}, {"content": tp.get_segment_user_prompt(chunk, ending)}]))
                limit = max(sizes)
                for bound, is_moved in ((limit, True), (limit - 1, False)):
                    with self.subTest(style=style, case=name, bound=bound - limit):
                        chunks = get_chunks(book, 470, replace(params, quotation_style=style if is_own else "",
                                                               max_input_tokens=bound))
                        self.assertEqual(is_moved, moved[at] in chunks)

    def test_another_target_size_does_not_keep_the_marks_of_the_last_one(self):
        fall, clerks = "The paper fell. ", "The clerks set the papers aside. "
        intro = "\n\n".join(f"‘Short turn {n},’ said Alice." for n in range(6))
        # 1,200 characters are too many for one request. At 600 the planner moves a cut behind the mark of the last
        # paragraph. At 1,000 it moves one in the paragraph before, which has no mark.
        plain = "We walked on. " + clerks * 29 + "Nora hurried past the Rev. Green. " + fall * 38
        marked = ("‘" + fall * 35 + "The door was locked. It rained. He left. " + clerks * 17
                  + "Nora hurried past the Rev. Green. " + fall * 5 + "We went home.’")
        book = intro + "\n\n" + plain.strip() + "\n\n" + marked
        moved = [r["text"] for r in split_into_chunk_records(book, 1000, relocate_source_cuts=True)]
        self.assertEqual([172, 970, 641, 997, 293], list(map(len, moved)))
        # The long prompt keeps the limit above the size of a Step 2 request. A wide window leaves no room for a rescue.
        params = replace(AUTO, segment_system_prompt="Segment the source. " * 1000, segment_user_prompt_template="{chunk}",
                         quotation_style="‘’", context_length=32768)
        limit = max(get_prompt_sizes(moved, params, True)) + 12
        records = tp.get_segment_chunk_records(book, 1200, replace(params, max_input_tokens=limit),
                                               relocate_source_cuts=True, context_windows=[10000])
        self.assertEqual(moved, [record["text"] for record in records])

    def test_copy_style_proposals_keep_book_marks_past_the_first_chunk(self):
        for style in ("‘’", "””", "''", "»»", "‚‘", "›‹"):
            opener, closer = style
            intro = "\n\n".join(f"{opener}Short turn {n},{closer} said Alice." for n in range(6))
            left = f"{opener}Keep walking. " + "The clerks set the papers aside. " * 13 + "Nora hurried past the Rev."
            tail = "Green. " + "go " * 130 + f"home.{closer}"
            book = intro + "\n\n" + left + " " + tail
            self.assertEqual(style, get_book_style(book))
            base_params = LLMGenParams(
                segmentation="auto",
                quotation_style=style,
                segment_system_prompt="Segment the source. " * 25,
                segment_user_prompt_template="{chunk}",
                instruct_system_prompt="Instruct.",
                instruct_user_prompt_template="{batch}",
            )
            original = [r["text"] for r in split_into_chunk_records(book, len(left))]
            moved = [r["text"] for r in split_into_chunk_records(book, len(left), relocate_source_cuts=True)]
            self.assertNotEqual(original, moved)

            orig_est = max(get_prompt_sizes(original, base_params, True))
            moved_est = max(get_prompt_sizes(moved, base_params, True))
            self.assertGreater(moved_est, orig_est)
            for qstyle in (style, None):
                for context in (None, 4096):
                    for bound, expected in ((moved_est - 1, original), (moved_est, moved)):
                        params = replace(base_params, quotation_style=qstyle,
                                         max_input_tokens=bound, context_length=context)
                        with self.subTest(style=style, qstyle=qstyle, context=context, bound=bound):
                            chunks = get_chunks(book, len(left), params)
                            self.assertEqual(expected, chunks)
                            self.assertLessEqual(max(get_prompt_sizes(chunks, params, True)), bound)
                            if bound == moved_est - 1 and context is None:
                                settings = dict(
                                    chunk_size=len(left),
                                    segmentation="auto",
                                    max_tokens=4096,
                                    attribute_prompt_texts={"system": "Attribute.", "user": "{batch}", "example": ""},
                                )
                                tp.build_three_pass_request_preflight(book, settings, 0, 1, params=params)

    def test_an_unmarked_paragraph_keeps_an_earlier_paired_quote_ending(self):
        intro = "\n\n".join(f"‘Short turn {n},’ said Alice." for n in range(12))
        open_dq = "“Listen to what the letter said before the rain fell."
        left = "Keep walking. " + "The clerks set the papers aside. " * 10 + "Nora hurried past the Rev."
        tail = "Green. " + "go " * 105 + "home."
        book = intro + "\n\n" + open_dq + "\n\n" + left + " " + tail
        base_params = replace(
            AUTO, quotation_style="‘’",
            segment_system_prompt="Segment the source. " * 25,
            segment_user_prompt_template="{chunk}",
            instruct_system_prompt="Instruct.",
            instruct_user_prompt_template="{batch}",
        )
        moved = [r["text"] for r in split_into_chunk_records(book, len(left), relocate_source_cuts=True)]
        moved_est = max(get_prompt_sizes(moved, base_params, True))
        bound = moved_est - 1
        for context in (None, 4096):
            with self.subTest(case="continuation", context=context):
                params = replace(base_params, max_input_tokens=bound, context_length=context)
                chunks = get_chunks(book, len(left), params)
                self.assertLessEqual(max(get_prompt_sizes(chunks, params, True)), bound)
                settings = dict(
                    chunk_size=len(left),
                    segmentation="auto",
                    max_tokens=4096,
                    attribute_prompt_texts={"system": "Attribute.", "user": "{batch}", "example": ""},
                )
                tp.build_three_pass_request_preflight(book, settings, 0, 1, params=params)

        long_open_dq = "“" + "The old letter ran on and on across the page without a closing mark. " * 6
        left2 = "One sentence here. " * 22 + "Nora hurried past the Rev."
        right2 = "Green. Short end."
        book2 = intro + "\n\n" + long_open_dq + "\n\n" + left2 + " " + right2
        moved2 = [r["text"] for r in split_into_chunk_records(book2, len(left2), relocate_source_cuts=True)]
        bound2 = max(get_prompt_sizes(moved2, base_params, True)) - 1
        for context in (None, 4096):
            with self.subTest(case="paragraph_start", context=context):
                params = replace(base_params, max_input_tokens=bound2, context_length=context)
                chunks = get_chunks(book2, len(left2), params)
                self.assertLessEqual(max(get_prompt_sizes(chunks, params, True)), bound2)

        plain_chunks = ["Narration part one.", "Narration part two."]
        raw = list(pq.iter_chunk_quote_analyses(plain_chunks, auto_quote_roles=True, earlier_reading=True))
        wrapped = list(planner._iter_with_endings(raw, plain_chunks, [False, True]))
        self.assertEqual(raw, wrapped)

    def test_loose_mark_covers_every_book_style_and_cjk_single_quotes(self):
        for opener, closers in STYLE_CLOSERS.items():
            for closer in closers:
                if opener + closer not in KNOWN_STYLES:
                    self.assertIsNotNone(quotes._LOOSE_MARK.search(opener + "Hello"), opener + closer)
        for sample in ("他说'你好'", "彼は’こんにちは’と言った"):
            self.assertIsNotNone(quotes._LOOSE_MARK.search(sample), sample)
        for word in ("don't", "Don’t", "l'homme", "o'clock"):
            self.assertIsNone(quotes._LOOSE_MARK.search(f"Plain {word} narration."), word)
        # A new mark can move the cuts of a saved book, so this list is written out.
        marks = "\"＂″“”„‟'‘’‚«»‹›「」『』｢｣〝〞〟﹁﹂﹃﹄"
        self.assertEqual(set(marks), set("".join(STYLE_CLOSERS) + "".join(STYLE_CLOSERS.values())))
        for mark in marks:
            self.assertIsNotNone(quotes._LOOSE_MARK.search(f"The door was shut.{mark} "), mark)
        for sample in ("人々'你好", "Tom’说", "说’Tom"):  # A name in Latin letters beside a quotation.
            self.assertIsNotNone(quotes._LOOSE_MARK.search(sample), sample)

        base_params = replace(
            AUTO,
            segment_system_prompt="Segment the source. " * 25,
            segment_user_prompt_template="{chunk}",
            instruct_system_prompt="Instruct.",
            instruct_user_prompt_template="{batch}",
        )
        for style in ("‟”", "｢｣", "〝〟", "﹁﹂", "﹃﹄", "″″"):
            opener, closer = style
            intro = "\n\n".join(f"{opener}Short turn {n},{closer} said Alice." for n in range(12))
            left = f"{opener}Keep walking. " + "The clerks set the papers aside. " * 13 + "Nora hurried past the Rev."
            tail = "Green. " + "go " * 130 + f"home.{closer}"
            book = intro + "\n\n" + left + " " + tail
            params = replace(base_params, quotation_style=style)
            moved = [r["text"] for r in split_into_chunk_records(book, len(left), relocate_source_cuts=True)]
            bound = max(get_prompt_sizes(moved, params, True)) - 1
            for context in (None, 4096):
                with self.subTest(style=style, context=context):
                    tight = replace(params, max_input_tokens=bound, context_length=context)
                    chunks = get_chunks(book, len(left), tight)
                    self.assertLessEqual(max(get_prompt_sizes(chunks, tight, True)), bound)


class OpenSpeechBudgetTests(unittest.TestCase):
    """A speech can stay open behind its paragraph. Each later chunk then gets the ending of the one before (#4580)."""

    STYLES = ("‘’", "””", "''", "»»", "‚‘", "›‹")

    def get_layout(self, book, style, limit=None, plan=True, size=1500):
        """-> the chunks of the book, or None when the planner refuses it."""
        params = replace(TIGHT, quotation_style=style, max_input_tokens=limit)
        try:
            return [record["text"] for record in tp.get_segment_chunk_records(
                book, size, params, relocate_source_cuts=plan, context_windows=[10000])]
        except TokenBudgetError:
            return None

    def get_largest(self, chunks, style):
        return max(get_prompt_sizes(chunks, replace(TIGHT, quotation_style=style), True))

    def test_every_chunk_behind_an_open_speech_leaves_room_for_the_ending(self):
        for style in self.STYLES:
            book = get_open_speech_book(style)
            self.assertEqual(style, get_book_style(book))
            whole = self.get_layout(book, style)
            # Three chunks start a paragraph, and the last one is in the middle of one. The run sends an ending with each.
            self.assertEqual([1379, 1379, 1471, 827], list(map(len, whole[1:])))
            read = list(pq.iter_chunk_quote_analyses(whole, auto_quote_roles=True, style=style))
            self.assertEqual([min(240, len(chunk)) for chunk in whole[:-1]],
                             [len(analysis.get("previous_quote_tail") or "") for analysis in read[1:]])
            required = self.get_largest(whole, style)
            for spare in (0, -1, -140, -300):
                with self.subTest(style=style, spare=spare):
                    chunks = self.get_layout(book, style, required + spare)
                    self.assertEqual(spare == 0, chunks == whole)
                    self.assertLessEqual(self.get_largest(chunks, style), required + spare)

    def test_the_run_asks_about_a_chunk_that_a_speech_runs_into_whatever_its_own_marks_say(self):
        # The fixed reading knows the marks of this conversation, so it plans no request for the chunk behind the speech.
        book = get_open_speech_book("''", '"We walked on," she said, "along the road." ')
        whole = self.get_layout(book, "''")
        fixed = list(pq.iter_chunk_quote_analyses(whole, auto_quote_roles=True, mixed_siblings=True, earlier_reading=True))
        self.assertEqual("quote_presegmented", tp.quote_regions_decision("auto", whole[1], fixed[1], auto_quote_roles=True)[1])
        required = self.get_largest(whole, "''")
        for spare in (0, -1, -140):
            with self.subTest(spare=spare):
                self.assertLessEqual(self.get_largest(self.get_layout(book, "''", required + spare), "''"), required + spare)

    def test_a_move_behind_an_open_speech_leaves_room_for_the_ending(self):
        intro = "\n\n".join(f"‘Short turn {n},’ said Alice." for n in range(6))
        left = "Keep walking. " + "The clerks set the papers aside. " * 13 + "Nora hurried past the Rev."
        params = replace(AUTO, segment_system_prompt="Segment the source.", segment_user_prompt_template="{chunk}",
                         quotation_style="‘’")
        # The larger request is the one behind the cut, and then the one before it, which starts the paragraph.
        for closer, words in (("", 130), ("", 100), ("’", 130), ("’", 100)):
            book = f"{intro}\n\n‘Keep to the left,{closer} said Idris.\n\n{left} Green. " + "go " * words + "home."
            moved = [r["text"] for r in split_into_chunk_records(book, len(left), relocate_source_cuts=True)]
            self.assertTrue(moved[-1].startswith("Nora hurried past the Rev. Green."))
            last = list(pq.iter_chunk_quote_analyses(moved, auto_quote_roles=True, style="‘’"))[-1]
            self.assertEqual(None if closer else moved[-2][-240:], last.get("previous_quote_tail"))
            required = max(get_prompt_sizes(moved, params, True)[-2:])
            for spare in (0, -1):
                with self.subTest(closer=closer, words=words, spare=spare):
                    chunks = get_chunks(book, len(left), replace(params, max_input_tokens=required + spare))
                    self.assertEqual(spare == 0, chunks == moved)

    def test_another_target_size_does_not_keep_the_open_speech_of_the_last_one(self):
        fall, clerks = "The paper fell. ", "The clerks set the papers aside. "
        # 1,200 characters are too many for one request. At 600 the planner moves a cut in the last paragraph, inside a speech.
        # At 1,000 it moves one in the first paragraph, before any speech.
        plain = "We walked on. " + clerks * 29 + "Nora hurried past the Rev. Green. " + fall * 38
        spoken = ("‘" + fall * 35 + "The door was locked. It rained. He left. " + clerks * 17
                  + "Nora hurried past the Rev. Green. " + fall * 5 + "We went home.’")
        book = plain.strip() + "\n\n" + spoken
        moved = [record["text"] for record in split_into_chunk_records(book, 1000, relocate_source_cuts=True)]
        self.assertEqual([970, 641, 997, 293], list(map(len, moved)))
        self.assertEqual(moved, self.get_layout(book, "‘’", self.get_largest(moved, "‘’") + 12, size=1200))

    def test_a_book_with_no_room_for_the_ending_keeps_the_cuts_that_it_had(self):
        for style in ("‘’", "””"):
            book = get_open_speech_book(style)
            required = self.get_largest(self.get_layout(book, style), style)
            # No target leaves room for an ending here. The run splits a request that is too long.
            before = self.get_layout(book, style, required - 400, plan=step.SPEECH_CONTEXT_AUTO_PLAN)
            self.assertIsNotNone(before)
            self.assertGreater(self.get_largest(before, style), required - 400)
            self.assertEqual(before, self.get_layout(book, style, required - 400))
            self.assertIsNone(self.get_layout(book, style, required - 600))

    def test_only_a_layout_that_counts_open_speeches_is_planned_again(self):
        # `passed` is the style that the caller gives. With None the planner looks for it in the book.
        # Fresh #4588 plans also count open speeches above 30,000 and the Auto quoted-words note on quoted books,
        # while pre-#4588 OPEN_SPEECH_* plans keep their single-pass refusal outside <=30,000 own-marks layouts.
        for style, passed, plan, size, plans in (
                ("‘’", "‘’", True, 1500, 2), ("‘’", "‘’", True, 30000, 2), ("‘’", "‘’", True, 30001, 2),
                ("‘’", "‘’", step.OPEN_SPEECH_CONTEXT_AUTO_PLAN, 30001, 1),
                ("‘’", None, True, 1500, 2),
                ("‘’", "‘’", tp.CONTEXT_BINARY_AUTO_CUT_PLAN, 1500, 2), ("‘’", "‘’", tp.AUTO_QUOTE_CUT_PLAN, 1500, 2),
                ("‘’", "‘’", step.SPEECH_CONTEXT_AUTO_PLAN, 1500, 1), ("‘’", "‘’", step.SPEECH_AUTO_CUT_PLAN, 1500, 1),
                ("“”", "", True, 1500, 2), ("“”", None, True, 1500, 2),
                ("“”", "", step.OPEN_SPEECH_CONTEXT_AUTO_PLAN, 1500, 1),
                ("“”", None, step.OPEN_SPEECH_CONTEXT_AUTO_PLAN, 1500, 1)):
            with self.subTest(style=style, passed=passed, plan=plan, size=size), \
                    patch.object(planner, "_get_segment_layout", side_effect=TokenBudgetError("no room")) as layout:
                self.assertIsNone(self.get_layout(get_open_speech_book(style), passed, 100, plan, size))
                self.assertEqual(plans, layout.call_count)
        # A plain unquoted book never drops a note or open speech and is planned only once.
        with patch.object(planner, "_get_segment_layout", side_effect=TokenBudgetError("no room")) as layout:
            self.assertIsNone(self.get_layout("We walked along the stone road until dusk.", "", 100, True, 1500))
            self.assertEqual(1, layout.call_count)

    def test_a_saved_run_keeps_the_cuts_and_the_fields_that_it_has(self):
        # A run saved by the build before #4580 has these cuts at this limit. Both `・` and Chinese text save an output estimate.
        saved_cuts, estimate = [204, 1379, 1379, 1471, 827], tp.UNSPACED_OUTPUT_ESTIMATE
        for ending, saved_estimate in (("", None), ("The menu listed tea・rice.", estimate), ("他说：‘你好。’", estimate)):
            book = get_open_speech_book("‘’") + "\n\n" * bool(ending) + ending
            required = self.get_largest(self.get_layout(book, "‘’"), "‘’")

            def admit(plan, count=True, *, _book=book, _limit=required - 1):
                return canonical_spec(
                    prepared_text=_book, model_name="fixture", chunk_size=1500, options={}, relocate_source_cuts=plan,
                    params=replace(TIGHT, quotation_style="‘’", max_input_tokens=_limit), count_unspaced_scripts=count,
                    context_rescue={"context_rescue_windows": [10000]})

            fresh, before = admit(True), admit(step.SPEECH_CONTEXT_AUTO_PLAN)
            self.assertEqual(saved_cuts + [len(ending)] * bool(ending), [len(r["text"]) for r in before["chunk_records"]])
            self.assertNotEqual(before["spec"]["chunk_digests"], fresh["spec"]["chunk_digests"])
            for name, plan, spec in (("fresh", tp.CONTEXT_BINARY_AUTO_CUT_PLAN, fresh["spec"]),
                                     ("before", step.SPEECH_CONTEXT_AUTO_PLAN, before["spec"])):
                # A later build can read the marks of the book in another way, and even find another style.
                with self.subTest(run=name, ending=ending), patch.object(quotes, "_get_chunk_marks", return_value=None), \
                        patch.object(planner, "get_book_style", return_value=""):
                    self.assertEqual((plan, saved_estimate), (spec["relocate_source_cuts"], spec.get(tp.OUTPUT_ESTIMATE_KEY)))
                    self.assertEqual(spec, admit(tp.get_source_cut_plan(spec), tp.get_layout_output_estimate(spec))["spec"])

    def test_the_name_of_the_cut_plan_tells_whether_a_layout_counts_open_speeches(self):
        self.assertEqual((tp.AUTO_QUOTE_CUT_PLAN, tp.CONTEXT_BINARY_AUTO_CUT_PLAN), step.OPEN_SPEECH_CUT_PLANS)
        for plan, new_plan, name in (
                (step.SPEECH_AUTO_CUT_PLAN, tp.AUTO_QUOTE_CUT_PLAN, "speech_parse_agreement_quote_roles_bounded_splits"),
                (step.SPEECH_CONTEXT_AUTO_PLAN, tp.CONTEXT_BINARY_AUTO_CUT_PLAN,
                 "speech_context_binary_tail_parse_agreement_quote_roles_bounded_splits")):
            with self.subTest(plan=plan):
                self.assertEqual(name, plan)  # The name in the runs that are saved already.
                self.assertNotIn(plan, step.OPEN_SPEECH_CUT_PLANS)
                self.assertIn(plan, step.SPEECH_CUT_PLANS)
                self.assertIs(True, tp.get_auto_quote_policy(plan))
                for read_plan in (tp.get_source_cut_plan, tp.get_checkpoint_cut_plan):
                    self.assertEqual(plan, read_plan(tp.get_saved_plan_fields(plan)))
                # A book in ordinary marks has the same cuts under both names. Here one moves from behind `Rev.`.
                ordinary = BOOK.replace("Rev. Green.", "Rev. Green,")
                chunks = get_chunks(ordinary, len(LEFT), plan=plan)
                self.assertTrue(chunks[1].startswith("Nora hurried past the Rev. Green,"))
                self.assertEqual(get_chunks(ordinary, len(LEFT), plan=new_plan), chunks)
        # The output estimate says only how the reply is sized (#3433). It does not depend on the marks of the book.
        book = get_open_speech_book("‘’")
        self.assertEqual({}, tp.get_output_estimate_fields(True, book))
        self.assertEqual({tp.OUTPUT_ESTIMATE_KEY: tp.UNSPACED_OUTPUT_ESTIMATE},
                         tp.get_output_estimate_fields(True, book + "\n\n他说：‘你好。’"))

    def test_what_leaves_a_speech_open(self):
        # Each case is (style, is one open before?, chunk, does it run on into the chunk?, is one open behind the chunk?).
        for case in (
                ("‘’", False, "‘Keep left, said Idris.", False, True), ("‘’", False, "‘Keep left,’ said Idris.", False, False),
                ("‘’", True, "It rained.", True, True), ("‘’", False, "It rained.", False, False),
                ("‘’", True, "It rained.\n\nWe went home.", True, True), ("‘’", True, "Then go home.’ It rained.", True, False),
                ("‘’", True, "‘Then go,’ said Nora.", False, False), ("‘’", True, "It rained. ‘Then go,’ said Nora.", False, False),
                ("‘’", True, "It rained.\n\n‘Then go,’ said Nora.", True, False),
                ("‘’", True, "It rained.\n\n  ‘Then go,’ said Nora.", True, False),
                ("‘’", True, "It rained.\n \n\t‘Then go,’ said Nora.", True, False),
                ("‘’", True, "It rained.\n  ‘Then go,’ said Nora.", False, False),
                ("‘’", False, "‘ Keep left", False, False), ("»»", False, "»Wait—» he said.", False, False),
                ("‘’", True, "It rained.\n\nNora said, ‘Then go.", False, True),
                ("‘’", True, "Go.’\n\nNora said, ‘Then go.", True, True),
                ("‘’", True, "I don’t know. It’s late.", True, True), ("‘’", False, "The boys’ coats hung there.", False, False),
                ("‘’", False, "他说‘你好", False, True), ("‘’", True, "你好’他说", True, False), ("‘’", False, "Tom‘s dog", False, False),
                ("''", False, "'Keep left, said Idris.", False, True), ("''", True, "I don't know.", True, True),
                ("''", True, "Go home.' It rained.", True, False), ("''", False, "\"'Keep left\", he read.", False, True),
                ("''", True, "Go home.'—It rained.", True, False),
                ("””", False, "”Keep left, said Idris.", False, True), ("””", True, "Go home.” It rained.", True, False),
                ("»»", False, "– »Keep left, said Idris.", False, True), ("»»", True, "Go home.» It rained.", True, False),
                ("‚‘", False, "‚Keep left, said Idris.", False, True), ("‚‘", True, "Go home.‘ It rained.", True, False),
                ("›‹", False, "›Keep left, said Idris.", False, True), ("›‹", True, "Go home.‹ It rained.", True, False)):
            style, was_open, chunk, runs_on, is_open = case
            with self.subTest(style=style, was_open=was_open, chunk=chunk):
                self.assertEqual((runs_on, is_open), planner.get_open_speech(chunk, planner.get_open_speech_marks(style), was_open))
