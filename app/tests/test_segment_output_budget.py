"""Bound ordinary Pass 1's JSON overhead without bypassing request limits."""
import copy
import json
import tempfile
import unittest
from dataclasses import replace
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import generate_script as gs
import three_pass_generate as tp
from compact_pass1 import segment_chunk_compact, split_units
from generate_script import LLMGenParams
from llm_provider import ConfiguredOpenAI, FailoverClient
from llm_request_budget import get_prompt_token_estimate
from lmstudio_settings import TokenBudgetError
from pass_quality import iter_chunk_quote_analyses
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY
import sylphiette_segment_step
import badigadi_artifacts
import badigadi_llm
import generate_script


WALK = "Mira saw the dog sleeping by the old gate in the dark and she walked on."
SIGN_PARAGRAPH = " ".join(["{0}Good morning,{1} said Idris. The sign read {0}Keep out{1} in red letters.", *[WALK] * 4])


def read_turns(text, style):
    """-> the rows of paragraphs that each open with one speech in the marks of `style`."""
    rows = []
    for paragraph in text.split("\n\n"):
        speech, _, rest = paragraph.removeprefix(style[0]).partition(style[1])
        rows += [{"type": kind, "text": part.strip()} for kind, part in (("SPOKEN", speech), ("NARRATOR", rest)) if part]
    return rows


def get_voices(rows):
    """-> (role, text) for each voice in turn, however many rows one voice has."""
    return [(role, " ".join(row["text"] for row in turn)) for role, turn in groupby(rows, key=lambda row: row["type"])]


class SegmentOutputBudgetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.logs = Path(temporary.name)
        stack = ExitStack()
        stack.enter_context(patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(self.logs / "responses.log")))
        self.addCleanup(stack.close)
        self.source = "\n".join(f"Leaf{i} grows." for i in range(140))
        self.entries = [{"type": "NARRATOR", "text": line}
                        for line in self.source.splitlines()]
        self.params = LLMGenParams(
            max_tokens=4096, hard_max_tokens=16384, temperature=0,
            structured_output="off", segmentation="llm",
            segment_system_prompt="Segment the source.",
            segment_user_prompt_template="{chunk}")

    def test_chunk_fit_passes_analysis_only_under_the_auto_gate(self):
        for quoted, unquoted in ((True, False), (False, True), (True, True)):
            params = replace(self.params, segmentation="auto", context_length=64000,
                             quoted_must_be_spoken=quoted, unquoted_must_be_narrator=unquoted)
            with self.subTest(quoted=quoted, unquoted=unquoted), patch_family(
                    THREE_PASS_FAMILY, "quote_regions_decision", return_value=(None, None)), patch_family(
                    THREE_PASS_FAMILY, "get_segment_request_prompts", wraps=tp.get_segment_request_prompts) as prompts:
                tp.get_segment_chunk_records(self.source, 50000, params, relocate_source_cuts=True)
                self.assertTrue(prompts.called)
                self.assertEqual(quoted and unquoted, prompts.call_args.kwargs["quote_analysis"] is not None)

    def get_client(self, create):
        return NS(chat=NS(completions=NS(create=create)))

    def get_reply(self, entries, finish="stop"):
        return NS(choices=[NS(message=NS(content=json.dumps(entries)),
                              finish_reason=finish)], usage=None)

    def call_segment(self, client, params=None, retries=0, attempts=None):
        return sylphiette_segment_step._call_segment(
            client, "fixture", self.source, "Segment the source.", self.source,
            params or self.params, "SEGMENT", retries, None,
            attempt_observer=None if attempts is None else attempts.append)

    def test_known_line_shape_floor_and_prose_control(self):
        # Literal two-space JSON rows for 140 copies of "a b" occupy 7,142
        # characters: ceil(7142/3)=2381, versus the word-only allowance of840.
        source = "\n".join(["a b"] * 140)
        self.assertEqual(2381, tp.resolve_completion_ceiling(
            280, self.params, source_text=source))
        self.assertEqual(840, tp.resolve_completion_ceiling(
            280, self.params, source_text=" ".join(["a b"] * 140)))
        self.assertEqual(840, tp.resolve_completion_ceiling(280, self.params))
        self.assertEqual(3405, tp.resolve_completion_ceiling(
            280, self.params, 1024, source_text=source))

    def test_unicode_escaping_crlf_and_blank_line_arithmetic(self):
        # Japanese counts one token per character (#3433): 6 x 140 characters
        # at 1 instead of 1/3 add 560 to the old 2521.
        cases = [("他は言った。", 3081), ('A "quote" \\ path.', 3174)]
        for line, expected in cases:
            with self.subTest(line=line):
                source = "\r\n \t\r\n".join([line] * 140)
                self.assertEqual(expected, tp.resolve_completion_ceiling(
                    len(source.split()), self.params, source_text=source))
        for source in ("", " \t\r\n"):
            self.assertEqual(512, tp.resolve_completion_ceiling(
                0, self.params, source_text=source))

    def test_actual_sdk_receives_structural_budget_and_faithful_reply_passes(self):
        sent = []
        # The controlled provider needs 2858 tokens for this synthetic fixture.
        # This discriminates the old840 cap; it is not model token usage.
        def create(**kwargs):
            sent.append(kwargs["max_tokens"])
            return self.get_reply(self.entries if kwargs["max_tokens"] >= 2858 else [],
                                  "stop" if kwargs["max_tokens"] >= 2858 else "length")
        self.assertEqual(self.entries, self.call_segment(self.get_client(create)))
        self.assertEqual([2858], sent)

    def test_reasoning_is_added_once_to_actual_request(self):
        sent = []
        client = self.get_client(lambda **kw: sent.append(kw["max_tokens"])
                                 or self.get_reply(self.entries))
        params = replace(self.params, reasoning_allowance=1024)
        self.assertEqual(self.entries, self.call_segment(client, params))
        self.assertEqual([3882], sent)

    def test_profile_task_request_and_context_caps_remain_authoritative(self):
        for changes, profile, expected in (
                ({"hard_max_tokens": 700}, {}, 700),
                ({}, {"max_output_tokens": 600}, 600),
                ({"request_output_ceiling": 500}, {}, 500),
                ({"context_length": 1600}, {}, 418),
                ({"hard_max_tokens": 700, "request_output_ceiling": 500},
                 {"max_output_tokens": 600}, 500)):
            with self.subTest(changes=changes, profile=profile):
                sent = []
                raw = self.get_client(lambda **kw: sent.append(kw["max_tokens"])
                                      or self.get_reply([], "length"))
                client = ConfiguredOpenAI(raw, {}, limits=profile) if profile else raw
                self.assertEqual([], self.call_segment(client, replace(self.params, **changes)))
                self.assertEqual([expected], sent)

    def test_input_refusal_happens_before_sdk_dispatch(self):
        create = Mock()
        attempts = []
        self.assertEqual([], self.call_segment(
            self.get_client(create), replace(self.params, max_input_tokens=10),
            attempts=attempts))
        create.assert_not_called()
        self.assertEqual("context_budget", attempts[0]["error_category"])

    def test_blank_and_explicit_secondary_limits_keep_chunk_bound(self):
        client = Mock(spec=FailoverClient)
        params = replace(self.params, task_max_tokens=4096, task_hard_max_tokens=16384)
        original = copy.deepcopy(params)
        seen = []
        def dispatch(c, model, system, user, bounded, **kwargs):
            resolved = gs.ensure_run_request_params(c, bounded)
            seen.append((resolved.max_tokens, resolved.hard_max_tokens))
            return self.entries
        with patch_family(THREE_PASS_FAMILY, "call_llm_for_entries", side_effect=dispatch):
            for profile in ({}, {"max_output_tokens": 8000}, {"max_output_tokens": 300}):
                client.ensure_active_runtime_profile.return_value = {
                    "config": profile, "context_length": 16384}
                self.call_segment(client, params)
        self.assertEqual([(2858, 2858), (2858, 2858), (300, 300)], seen)
        self.assertEqual(original, params)

    def test_incomplete_and_duplicated_source_still_fail_fidelity(self):
        for entries in (self.entries[:10], self.entries + self.entries):
            with self.subTest(length=len(entries)):
                client = self.get_client(lambda **kw: self.get_reply(entries))
                self.assertEqual([], self.call_segment(client))

    def test_length_finish_retries_grow_only_to_finite_structural_ceiling(self):
        sent = []
        client = self.get_client(lambda **kw: sent.append(kw["max_tokens"])
                                 or self.get_reply([], "length"))
        attempts = []
        self.assertEqual([], self.call_segment(
            client, replace(self.params, max_tokens=1000), retries=2, attempts=attempts))
        self.assertEqual([1000, 1500, 2250], sent)
        self.assertTrue(all(a["finish_reason"] == "length" for a in attempts))
        self.assertLessEqual(max(sent), 2858)

    def test_preflight_and_execution_share_visible_estimate_with_reasoning_once(self):
        settings = {"chunk_size": 6000, "max_tokens": 4096,
                    "segment_output_ratio": 3.0, "segmentation": "llm"}
        for allowance in (0, 1024):
            with self.subTest(allowance=allowance):
                params = replace(self.params, reasoning_allowance=allowance)
                report = tp.build_three_pass_request_preflight(
                    self.source, settings, 0, 1, context_windows=[1], params=params)
                self.assertEqual(2858, report["largest_predicted_completion"])
                requests = [r for r in report["requests"]
                            if r["stage"] in ("segment", "segment_context_rescue")]
                self.assertTrue(requests)
                self.assertTrue(all(r["predicted_completion_tokens"] == 2858 + allowance
                                    for r in requests))
        report = tp.build_three_pass_request_preflight(
            self.source, settings, 0, 1,
            params=replace(self.params, hard_max_tokens=1000))
        self.assertTrue(report["exceeds_output_ceiling"])

    def test_length_exhaustion_still_uses_bounded_adaptive_split(self):
        sent = []
        def create(**kwargs):
            source = kwargs["messages"][-1]["content"].split(
                "\n\nYour previous response was rejected", 1)[0]
            sent.append((len(source), kwargs["max_tokens"]))
            if len(source) > 1200:
                return self.get_reply([], "length")
            return self.get_reply([{"type": "NARRATOR", "text": line}
                                   for line in source.splitlines()])
        resolution = []
        result = tp.segment_chunk_adaptively(
            self.get_client(create), "fixture", self.source, self.params,
            resolution_sink=resolution)
        self.assertEqual(self.entries, result)
        self.assertEqual(["adaptive_split"], resolution)
        self.assertGreaterEqual(len(sent), 3)
        self.assertLessEqual(len(sent), 7)
        self.assertTrue(all(budget <= 2858 for _, budget in sent))

    def test_context_rescue_uses_target_bound_and_refuses_bleed_or_full_context(self):
        context = "Earlier context contains additional unrelated information outside this source."
        sent = []
        def create(**kwargs):
            sent.append(kwargs["max_tokens"])
            return self.get_reply(self.entries)
        params = replace(self.params, context_length=16384, reasoning_allowance=1024)
        self.assertEqual(self.entries, tp.segment_chunk_with_context(
            self.get_client(create), "fixture", self.source, context, context,
            params, max_retries=0))
        self.assertEqual([3882], sent)
        create = Mock()
        self.assertEqual([], tp.segment_chunk_with_context(
            self.get_client(create), "fixture", self.source, context * 100, context,
            replace(params, context_length=1600), max_retries=0))
        create.assert_not_called()
        leaking = self.get_client(lambda **kw: self.get_reply(
            self.entries + [{"type": "NARRATOR", "text": context}]))
        self.assertEqual([], tp.segment_chunk_with_context(
            leaking, "fixture", self.source, context, "", params, max_retries=0))

    def run_live(self, chunks, params):
        """-> (requests, rows) with a model that reads every turn right if its reply has room.

        A request is (characters, how many tokens of the planned reply have no room).
        """
        requests, rows = [], []

        def create(**request):
            chunk = request["messages"][-1]["content"].split("Text: ")[1]
            reply = read_turns(chunk, params.quotation_style)
            requests.append((len(chunk), tp.resolve_completion_ceiling(len(chunk.split()), params, source_text=chunk)
                             - request["max_tokens"]))
            needed = get_prompt_token_estimate([{"content": json.dumps(reply, ensure_ascii=False)}])
            return self.get_reply(reply) if needed <= request["max_tokens"] else self.get_reply([], "length")

        analyses = iter_chunk_quote_analyses(chunks, auto_quote_roles=True, style=params.quotation_style)
        for chunk, analysis in zip(chunks, analyses, strict=True):
            rows += tp.segment_chunk_adaptively(self.get_client(create), "fixture", chunk, params, quote_analysis=analysis)
        return requests, rows

    def get_chunks(self, book, chunk_size, style, plan, **limits):
        """-> (chunks, live params) for a book with its own quotation marks."""
        params = replace(self.params, segmentation="auto", quotation_style=style, context_length=32768,
                         segment_user_prompt_template="Text: {chunk}")
        params = replace(params, **limits)
        records = tp.get_segment_chunk_records(book, chunk_size, params, relocate_source_cuts=plan)
        return [record["text"] for record in records], replace(params, auto_quote_roles=True)

    def test_the_run_reads_every_voice_where_the_cuts_leave_out_a_note_or_an_ending(self):
        """Saved pre-#4588 plans keep their exact cuts; fresh #4588 plans reserve the note and endings with zero shortfall."""
        speeches = "\n\n".join(
            "{0}Yes,{1} said Al. " + ("The sign read {0}Keep out{1} in red letters. " if n % 8 == 0 else "")
            + "Mira saw the dog sleeping by the old gate in the dark." for n in range(45))
        ending = "\n\n".join([*["{0}Short turn,{1} said Alice."] * 6, "{0}" + " ".join(
            f"The paper on desk {n} fell and nobody picked it up." for n in range(115)) + "{1} said Idris. " + WALK])
        notes = "\n\n".join([SIGN_PARAGRAPH] * 24)
        # Saved pre-#4588 plans keep their exact historical cuts and still read every voice.
        moved_pre_4588 = sylphiette_segment_step.OPEN_SPEECH_CONTEXT_AUTO_PLAN
        native_pre_4588 = sylphiette_segment_step.SPEECH_NATIVE_AUTO_PLAN
        # Each limit is the smallest one that gives these cuts. 119 tokens is the note. 83 is the ending (142) without
        # the 59 tokens that the chunk has left.
        for text, style, plan, fresh_plan, limit, tokens, sizes, requests in (
                (notes, "””", moved_pre_4588, True, "context_length", 3309, [2894] * 3, [(2894, 119)] * 3),
                (notes, "‚‘", native_pre_4588, tp.NATIVE_AUTO_QUOTE_PLAN, "context_length", 3309, [2894] * 3, [(2894, 119)] * 3),
                (ending, "›‹", native_pre_4588, tp.NATIVE_AUTO_QUOTE_PLAN, "context_length", 3467, [160, 2999, 2956], [(2956, 83)]),
                # Short speeches need the whole plan. This reply is cut off, so the run asks about the two halves.
                (speeches, "””", moved_pre_4588, True, "context_length", 3330, [2939, 543],
                 [(2939, 119), (1489, 0), (1448, 0), (543, 0)]),
                # It does the same with a chunk over the input limit.
                (notes, "›‹", moved_pre_4588, True, "max_input_tokens", 973, [2894] * 3, [(1446, 0)] * 6),
                (notes, "””", native_pre_4588, tp.NATIVE_AUTO_QUOTE_PLAN, "max_input_tokens", 973, [2894] * 3, [(1446, 0)] * 6),
                (ending, "‚‘", native_pre_4588, tp.NATIVE_AUTO_QUOTE_PLAN, "max_input_tokens", 1008, [160, 2999, 2956], [(1478, 0), (1477, 0)])):
            book = text.format(*style)
            with self.subTest(style=style, plan=plan, limit=limit), redirect_stdout(StringIO()):
                chunks, params = self.get_chunks(book, 3000, style, plan, **{limit: tokens})
                self.assertEqual(sizes, list(map(len, chunks)))
                self.assertNotEqual(chunks, self.get_chunks(book, 3000, style, plan, **{limit: tokens - 1})[0])
                sent, rows = self.run_live(chunks, params)
                self.assertEqual(requests, sent)
                self.assertEqual(get_voices(read_turns(book, style)), get_voices(rows))
                # Fresh #4588 plans reserve the note and repeated endings so every live request fits with 0 shortfall.
                fresh_chunks, fresh_params = self.get_chunks(book, 3000, style, fresh_plan, **{limit: tokens})
                if text is not ending:
                    fresh_sent, fresh_rows = self.run_live(fresh_chunks, fresh_params)
                    self.assertTrue(fresh_sent)
                    self.assertTrue(all(shortfall == 0 for _, shortfall in fresh_sent), fresh_sent)
                    self.assertEqual(get_voices(read_turns(book, style)), get_voices(fresh_rows))
                else:
                    fresh_analyses = list(iter_chunk_quote_analyses(fresh_chunks, auto_quote_roles=True, style=style))
                    for chunk, analysis in zip(fresh_chunks, fresh_analyses, strict=True):
                        if tp.quote_regions_decision("auto", chunk, analysis)[0] is not None:
                            continue
                        sys_p, usr_t = tp.get_segment_request_prompts(fresh_params, chunk=chunk, quote_analysis=analysis)
                        usr_p = tp.get_segment_user_prompt(usr_t.format(chunk=chunk), analysis)
                        needed = tp.resolve_completion_ceiling(len(chunk.split()), fresh_params, source_text=chunk)
                        self.assertTrue(tp.does_request_fit_context(
                            sys_p, usr_p, fresh_params, needed, allow_retry_growth=True))

    def test_a_short_chunk_over_the_input_limit_is_not_read(self):
        """Saved pre-#4588 plans keep the historical 722-char cuts; fresh #4588 plans size under 249 tokens and read every voice."""
        book = "\n\n".join([SIGN_PARAGRAPH] * 6).format(*"””")
        voices = get_voices(read_turns(book, "””"))
        old_plan = sylphiette_segment_step.OPEN_SPEECH_CONTEXT_AUTO_PLAN
        for tokens, expected in ((249, ([], [])), (249 + 119, ([(722, 0)] * 3, voices))):
            with self.subTest(plan="pre_4588", tokens=tokens), redirect_stdout(StringIO()):
                chunks, params = self.get_chunks(book, 800, "””", old_plan, max_input_tokens=tokens)
                self.assertEqual([722] * 3, list(map(len, chunks)))
                sent, rows = self.run_live(chunks, params)
                self.assertEqual(expected, (sent, get_voices(rows)))
        # Fresh #4588 plan accounts for the 119-token Auto note and reads every voice at max_input_tokens=249.
        with self.subTest(plan="fresh_4588", tokens=249), redirect_stdout(StringIO()):
            fresh_chunks, fresh_params = self.get_chunks(book, 800, "””", True, max_input_tokens=249)
            self.assertEqual([360] * 6, list(map(len, fresh_chunks)))
            fresh_sent, fresh_rows = self.run_live(fresh_chunks, fresh_params)
            self.assertEqual([(360, 0)] * 6, fresh_sent)
            self.assertEqual(voices, get_voices(fresh_rows))

    def test_large_target_context_admission_uses_source_aware_estimate(self):
        params = replace(self.params, context_length=16384)
        with patch_family(THREE_PASS_FAMILY, "resolve_completion_ceiling",
                          wraps=tp.resolve_completion_ceiling) as ceiling:
            records = tp.get_segment_chunk_records(self.source, 50000, params)
        self.assertEqual([self.source], [r["text"] for r in records])
        self.assertTrue(all(c.kwargs["source_text"] == self.source
                            for c in ceiling.call_args_list))
        with self.assertRaises(TokenBudgetError):
            tp.get_segment_chunk_records(self.source, 50000,
                                         replace(params, context_length=800))

    def test_optional_cut_move_keeps_the_original_layout_when_only_it_fits(self):
        left = ' '.join(['blackberries'] * 2600) + '. Mira hurried past the Rev.'
        right = 'Alder. ' + 'go ' * 8000 + 'home.'
        book, size = left + ' ' + right, len(left)
        original = gs.split_into_chunk_records(book, size)
        moved = gs.split_into_chunk_records(book, size, relocate_source_cuts=True)
        self.assertEqual([left, right], [record['text'] for record in original])
        self.assertNotEqual(original, moved)
        limit = tp.resolve_completion_ceiling(len(right.split()), self.params, source_text=right)
        for ceiling, expected in ((limit, original), (50000, moved)):
            params = replace(self.params, context_length=120000, max_tokens=ceiling, hard_max_tokens=ceiling)
            self.assertEqual(expected, tp.get_segment_chunk_records(
                book, size, params, relocate_source_cuts=True))

    def test_independent_cut_moves_respect_each_pair_budget_in_either_order(self):
        for words, short, long in ((2600, 4000, 8000), (1400, 2200, 4400)):
            left = ' '.join(['blackberries'] * words) + '. Mira hurried past the Rev.'
            tight = left + '   Alder. ' + 'go ' * long + 'home.'
            loose = left + '   Birch. ' + 'go ' * short + 'home.'
            right = tight[len(left):].strip()
            limit = tp.resolve_completion_ceiling(len(right.split()), self.params, source_text=right)
            params = replace(self.params, context_length=120000, max_tokens=limit, hard_max_tokens=limit)
            for paragraphs in ((tight, loose), (loose, tight)):
                with self.subTest(size=len(left), tight_first=paragraphs[0] == tight):
                    book = '\n\n'.join(paragraphs)
                    expected = [r for para in paragraphs for r in gs.split_into_chunk_records(
                        para, len(left), relocate_source_cuts=para == loose)]
                    records = tp.get_segment_chunk_records(book, len(left), params, relocate_source_cuts=True)
                    old_receipt = {'relocate_source_cuts': True}
                    original = gs.split_into_chunk_records(book, len(left))
                    sealed = tp.get_segment_chunk_records(
                        book, len(left), params, relocate_source_cuts=tp.get_source_cut_plan(old_receipt))
                    old_would_move = len(left) <= 30000
                    self.assertEqual(gs.split_into_chunk_records(book, len(left), relocate_source_cuts=True)
                                     if old_would_move else original, sealed)
                    self.assertEqual(expected, records)
                    self.assertEqual(4, len(records))
                    self.assertIn('past the Rev.   Birch.', next(
                        r['text'] for r in records if 'Birch.' in r['text']))

    def test_relocation_uses_real_pass_one_requests_and_preserves_prior_receipts(self):
        left = ('Her badge read Rev. Alder. “Go!” she said. '
                + 'Mira saw the dog sleeping by the old gate in the dark ' * 23
                + 'again. Mira ran past the Rev.')
        book = left + ' Alder. “Stop!” she cried.'
        original = gs.split_into_chunk_records(book, len(left))
        moved = gs.split_into_chunk_records(book, len(left), relocate_source_cuts=True)
        self.assertNotEqual(original, moved)
        for mode in ('llm', 'auto', 'quotes'):
            params = replace(self.params, segmentation=mode, max_tokens=512, hard_max_tokens=16384)
            plan = lambda p, version: tp.get_segment_chunk_records(book, len(left), p, relocate_source_cuts=version)
            self.assertEqual(original, plan(params, tp.get_source_cut_plan({'relocate_source_cuts': 'bounded_pairs'})))
            self.assertEqual(moved, plan(params, tp.get_source_cut_plan({'relocate_source_cuts': 'execution_bounded_pairs'})))
            self.assertEqual(moved, plan(params, True))
            tight = replace(params, max_input_tokens=10)
            self.assertEqual(original if mode == 'llm' else moved, plan(tight, True))
        # Overflowing right chunk: execution_bounded_pairs keeps 2 chunks while fresh splits to 3 under budget.
        full_right = (' Alder. “Stop!” she cried. “Wait!” she called as '
                      + ('waves ' * 250)[:len(left) - 55].rstrip() + ' rose.')
        bounded_book = left + full_right
        bounded_original = gs.split_into_chunk_records(bounded_book, len(left))
        bounded_split = gs.split_into_chunk_records(bounded_book, len(left), relocate_source_cuts=True)
        self.assertEqual(2, len(bounded_original))
        self.assertEqual(3, len(bounded_split))
        for mode in ('llm', 'auto', 'quotes'):
            params = replace(self.params, segmentation=mode, max_tokens=512, hard_max_tokens=16384)
            plan = lambda p, version: tp.get_segment_chunk_records(bounded_book, len(left), p, relocate_source_cuts=version)
            self.assertEqual(bounded_original, plan(params, tp.get_source_cut_plan({'relocate_source_cuts': 'execution_bounded_pairs'})))
            self.assertEqual(bounded_split, plan(params, True))
            tight = replace(params, max_input_tokens=10)
            self.assertEqual(bounded_original if mode == 'llm' else bounded_split, plan(tight, True))
        # When an overflowing split piece lacks quotes, auto also needs LLM budget and respects max_input_tokens.
        unquoted_right = ' Alder. ' + ('Waves ' * 250)[:len(left) - 16].rstrip() + ' rose.'
        unquoted_book = left + unquoted_right
        unquoted_original = gs.split_into_chunk_records(unquoted_book, len(left))
        unquoted_split = gs.split_into_chunk_records(unquoted_book, len(left), relocate_source_cuts=True)
        self.assertEqual(3, len(unquoted_split))
        for mode in ('llm', 'auto', 'quotes'):
            tight = replace(self.params, segmentation=mode, max_tokens=512, hard_max_tokens=16384, max_input_tokens=10)
            self.assertEqual(
                unquoted_split if mode == 'quotes' else unquoted_original,
                tp.get_segment_chunk_records(unquoted_book, len(left), tight, relocate_source_cuts=True))

    def test_split_preserves_witness_at_an_external_seam(self):
        left = 'The clerks set the papers aside. ' * 17 + 'Nora hurried past the Rev.'
        for surname in ('Rowan', 'Jasper'):
            middle = f'Green. Her badge read Rev. {surname}. Nora walked ' + 'past a gate ' * 44 + 'to the Rev.'
            right = 'Rowan. she waited ' + 'by the harbor ' * 39 + 'until dawn.'
            book = ' '.join((left, middle, right))
            with self.subTest(surname=surname):
                records = tp.get_segment_chunk_records(book, len(left), self.params, relocate_source_cuts=True)
                texts = [record['text'] for record in records]
                self.assertEqual(book, ' '.join(texts))
                self.assertTrue(all(len(t) <= len(left) for t in texts))
                self.assertTrue(any('past the Rev. Green.' in t for t in texts))
                seam = next(i for i, t in enumerate(texts) if t.endswith('to the Rev.'))
                self.assertTrue(texts[seam + 1].startswith('Rowan.'))
                self.assertEqual(surname == 'Rowan', bool(tp.get_admitted_segment_cut(
                    records, seam, quoted_must_be_spoken=True, unquoted_must_be_narrator=True)))

    def test_split_uses_sentence_ends_and_paired_speech_in_dash_books(self):
        left = 'The clerks set the papers aside. ' * 17 + 'Nora hurried past the Rev.'
        dash = '— Leave now.\n\n' * 5
        for opening, end, unsafe in (
                ('Green. The guide met Capt. Hale', 'at dawn.', 'Capt.'),
                ('Green. “The ship will leave. Nora must stay', 'and wait.”', 'leave.'),
                ('Green. The guide met Captain. Hale', 'at dawn.', None)):
            room = len(left) - len(opening) - len(end) - 2
            filler = (' by the harbor' * 50)[:room].rsplit(' ', 1)[0]
            book = dash + left + ' ' + opening + filler + ' ' + end
            with self.subTest(opening=opening):
                def plan(version):
                    return [r['text'] for r in tp.get_segment_chunk_records(
                        book, len(left), self.params, relocate_source_cuts=version)]
                old = plan(tp.EXECUTION_SPLIT_CUT_PLAN)
                new = plan(True)
                self.assertTrue(any('past the Rev. Green.' in t for t in new))
                if unsafe:
                    self.assertTrue(any(t.endswith(unsafe) for t in old))
                    self.assertFalse(any(t.endswith(unsafe) for t in new))
                else:
                    self.assertTrue(any(t.endswith('Captain.') for t in new))
                self.assertEqual(new, plan(tp.get_source_cut_plan(
                    {'relocate_source_cuts': tp.get_saved_cut_plan(True)})))

    def test_relocated_title_and_name_keep_prior_receipt_layout(self):
        left = 'The stewards counted crates beneath the light. ' * 14 + 'Etta rushed past the Rev.'
        for title, terminal in (('The dockhands greeted Cmdr.', False),
                                ('The commander saluted.', True),
                                ('They called him Captain.', True)):
            prefix = 'Ashby. ' + title + ' Rowan '
            filler = ('studied the cranes by the dock ' * 30)[:len(left) - len(prefix) - 6]
            book = left + ' ' + prefix + filler.rsplit(' ', 1)[0] + ' left.'
            with self.subTest(title=title):
                def plan(version):
                    return [r['text'] for r in tp.get_segment_chunk_records(
                        book, len(left), self.params, relocate_source_cuts=version)]
                old = plan(tp.VERIFIED_SPLIT_CUT_PLAN)
                self.assertTrue(any(piece.endswith(title) for piece in old))
                fresh = plan(True)
                self.assertEqual(book, ' '.join(fresh))
                self.assertEqual(3, len(fresh))
                self.assertIn('the Rev. Ashby.', fresh[1])
                self.assertEqual(terminal, fresh[1].endswith(title))
                if terminal:
                    self.assertEqual(old, fresh)
                else:
                    self.assertTrue(fresh[1].endswith('Ashby.'))
                    self.assertIn('Cmdr. Rowan', fresh[2])
                self.assertEqual(fresh, plan(tp.get_saved_cut_plan(True)))

    def test_explicit_stop_after_rank_is_an_eligible_replacement_only_on_fresh_plans(self):
        left = ('Her badge read Rev. Ashby. ' + 'The stewards counted crates beneath the light. ' * 13
                + 'Etta rushed past the Rev.')
        for stop in ('!', '?'):
            right = (f'Ashby. (The board had promoted Ives to Cmdr.{stop} She checked the cranes and '
                     + 'inspected the lanterns by the quay ' * 16 + 'went home.)')
            source = left + ' ' + right
            with self.subTest(stop=stop):
                old = tp.get_segment_chunk_records(
                    source, len(left), self.params, relocate_source_cuts=tp.TITLE_AWARE_CUT_PLAN)
                self.assertEqual([left, right], [row['text'] for row in old])
                fresh = tp.get_segment_chunk_records(source, len(left), self.params, relocate_source_cuts=True)
                chunks = [row['text'] for row in fresh]
                self.assertEqual(3, len(chunks))
                self.assertEqual(source, ' '.join(chunks))
                self.assertTrue(chunks[1].endswith('Cmdr.' + stop))
                self.assertTrue(chunks[2].startswith('She checked'))

    def test_relocation_scans_mixed_closed_and_unclosed_quotes_once(self):
        import pass_quality

        left = 'The stewards counted crates beneath the light. ' * 14 + 'Etta rushed past the Rev.'
        risk = left + ' Ashby. The clerk checked the docks and walked home.'
        paragraph = '‘I checked it,’ MIRA said. The other sentence began with ‘a damaged mark and ended there.'
        book = '\n\n'.join([risk] + [paragraph] * 320 + [risk])
        prepared, _, _ = tp.get_prepared_generation_text(book, True)
        self.assertEqual(book, prepared)
        limit = pass_quality._single_quote_span_limit
        comparisons = 0

        class CountedEnd(int):
            def __gt__(self, other):
                nonlocal comparisons
                comparisons += 1
                return super().__gt__(other)

        with patch_family(PASS_QUALITY_FAMILY, '_single_quote_span_limit',
                          side_effect=lambda *args: CountedEnd(limit(*args))), \
             patch_family(PASS_QUALITY_FAMILY, 'get_single_quoted_speech_spans',
                          wraps=pass_quality.get_single_quoted_speech_spans) as scan:
            records = tp.get_segment_chunk_records(prepared, len(left), self.params, relocate_source_cuts=True)
        scan.assert_called_once_with(prepared, mixed_siblings=True)
        self.assertGreater(comparisons, 0)
        self.assertLess(comparisons, len(prepared))
        self.assertEqual(2, sum('past the Rev. Ashby.' in r['text'] for r in records))
        expected = [(start, start + 1, start + 14, start + 14) for start in
                    (len(risk) + 2 + i * (len(paragraph) + 2) for i in range(320))]
        self.assertEqual(expected, pass_quality.get_single_quoted_speech_spans(prepared))

    def test_scene_continuation_preserves_the_issued_relocation(self):
        pad = ''.join(f'The sentry counted lantern {i} beside the wall. ' for i in range(12))
        left = pad + '‘The bell sounded. Mara hurried past the Rev.'
        book = left + " Vale. Rain fell.\n\n* * *\n\nThe hall emptied.’ 'Who called?' Ada asked."
        prepared = tp.get_prepared_generation_text(book, True)[0]
        self.assertEqual(book, prepared)
        for plan, first in ((tp.ATTACHMENT_RANK_CUT_PLAN, pad + '‘The bell sounded.'),
                            (True, pad[:pad.index('The sentry counted lantern 11')].rstrip())):
            with self.subTest(plan=plan):
                records = tp.get_segment_chunk_records(prepared, len(left), self.params,
                                                       relocate_source_cuts=plan)
                second = book[len(first):book.index('\n')].strip()
                self.assertEqual([first, second, book[book.index('*'):]], [r['text'] for r in records])

    def test_compact_label_schema_keeps_words_only_cap(self):
        seen = []
        def create(**kwargs):
            seen.append(kwargs["max_tokens"])
            units = split_units(self.source)
            return self.get_reply([{"n": n, "type": "NARRATOR"}
                                   for n in range(1, len(units) + 1)])
        result = segment_chunk_compact(self.get_client(create), "fixture",
                                       self.source, self.params)
        self.assertTrue(result)
        self.assertEqual([840], seen)


# Synthetic sentences written for #3433; no book text.
_ZH_NARRATION = ("小明走进院子，看了看天色，又低头整理桌上的书。", "风从山谷里吹来，树叶沙沙作响。",
                 "她把茶杯放回桌上，沉默了很久，才慢慢站起身来。")
_ZH_SPEECH = ("“今天的雨下得真大，我们明天再出发吧。”", "“你说的这些话，我一句也不相信。”")
_JA_NARRATION = ("少年は窓の外を眺めながら、静かにため息をついた。", "古い時計が三回鳴り、部屋はまた静かになった。",
                 "彼女は手紙を机の上に置いて、ゆっくりと立ち上がった。")
_JA_SPEECH = ("「明日は早く起きなければならない。」", "「そんなことは、誰にも分からないよ。」")
# Measured on a local Chinese set that is not in the repo (#3433): 691 Qwen4
# replies fit 0.60 tokens per Chinese character and 0.46 per other character of
# the visible reply. A budget must cover a reply priced at these rates.
_REPLY_TOKENS_PER_UNSPACED = 0.60
_REPLY_TOKENS_PER_OTHER = 0.46


def _unspaced_paragraph(narration, speech, sentences):
    # One quoted line after every three narration sentences: about the row
    # density of the measured replies (a median of 11 rows for 452 characters).
    return "".join(speech[index // 4 % 2] if index % 4 == 3 else narration[index % 4 % 3]
                   for index in range(sentences))


def _reply_rows(paragraph, opener, closer):
    rows, cursor = [], 0
    while (start := paragraph.find(opener, cursor)) >= 0:
        end = paragraph.index(closer, start) + 1
        if start > cursor:
            rows.append({"type": "NARRATOR", "text": paragraph[cursor:start]})
        rows.append({"type": "SPOKEN", "text": paragraph[start:end]})
        cursor = end
    if cursor < len(paragraph):
        rows.append({"type": "NARRATOR", "text": paragraph[cursor:]})
    return rows


def _expected_reply_tokens(rows):
    reply = json.dumps(rows, ensure_ascii=False)
    unspaced = sum(1 for character in reply if "\u3000" <= character <= "\u9fff" or "\uff00" <= character <= "\uffef")
    return unspaced * _REPLY_TOKENS_PER_UNSPACED + (len(reply) - unspaced) * _REPLY_TOKENS_PER_OTHER


class UnspacedScriptBudgetTests(unittest.TestCase):
    """#3433: Chinese and Japanese Step 1 budgets count characters, not split() words."""

    def setUp(self):
        self.params = LLMGenParams(
            max_tokens=4096, hard_max_tokens=16384, temperature=0,
            structured_output="off", segmentation="llm",
            segment_system_prompt="Segment the source.",
            segment_user_prompt_template="{chunk}")
        self.zh = _unspaced_paragraph(_ZH_NARRATION, _ZH_SPEECH, 40)
        self.ja = _unspaced_paragraph(_JA_NARRATION, _JA_SPEECH, 40)

    def get_budget(self, text, **kwargs):
        return tp.resolve_completion_ceiling(len(text.split()), self.params, source_text=text, **kwargs)

    def test_first_budget_covers_a_chinese_or_japanese_reply(self):
        for name, text, opener, closer in (("zh", self.zh, "“", "”"), ("ja", self.ja, "「", "」")):
            with self.subTest(language=name):
                self.assertEqual(1, len(text.split()))
                expected = _expected_reply_tokens(_reply_rows(text, opener, closer))
                self.assertGreater(expected, 512)
                # The old estimate (characters / 3) falls short of the reply;
                # the per-character estimate covers it.
                self.assertLess(self.get_budget(text, count_unspaced_scripts=False), expected)
                self.assertGreaterEqual(self.get_budget(text), expected)

    def test_english_budgets_are_unchanged(self):
        texts = ("\n".join(["a b"] * 140), " ".join(["a b"] * 140),
                 '"Run!" she said. "They are almost here."\n\nHe did not move.',
                 "Café naïve — “curly” quotes… and an em dash.", "")
        for text in texts:
            with self.subTest(text=text[:20]):
                self.assertEqual(self.get_budget(text, count_unspaced_scripts=False), self.get_budget(text))
                self.assertEqual((len(text) + 2) // 3, tp.get_unspaced_output_token_estimate(text))

    def test_mixed_paragraph_adds_only_for_its_unspaced_characters(self):
        english = '"The rain is heavy today," she said, and set the cup on the table. '
        chinese = "小明走进院子看了看天色又低头整理桌上的书"
        for repeat in (5, 20):
            mixed = "\n".join([chinese + english] * repeat)
            with self.subTest(repeat=repeat):
                # Each Chinese character moves from 1/3 to 1 token; the rest keep 1/3.
                gained = (tp.get_unspaced_output_token_estimate(mixed)
                          - tp.get_prompt_token_estimate([{"content": mixed}]))
                self.assertLessEqual(abs(gained - 2 * len(chinese) * repeat / 3), 1)
                # The English words' floor still applies, so the budget never shrinks.
                old = self.get_budget(mixed, count_unspaced_scripts=False)
                self.assertEqual(max(old, tp.get_unspaced_output_token_estimate(
                    json.dumps([{"type": "NARRATOR", "text": line} for line in mixed.splitlines()],
                               ensure_ascii=False, indent=2))), self.get_budget(mixed))

    def test_request_carries_the_larger_budget_within_context_and_refuses_oversized_input(self):
        sent = []
        def create(**kwargs):
            sent.append(kwargs["max_tokens"])
            return NS(choices=[NS(message=NS(content="[]"), finish_reason="length")], usage=None)
        client = NS(chat=NS(completions=NS(create=create)))
        budget = self.get_budget(self.zh)
        for changes, expected in (({}, budget), ({"context_length": 1200}, None)):
            with self.subTest(changes=changes):
                sent.clear()
                sylphiette_segment_step._call_segment(client, "fixture", self.zh, "Segment the source.", self.zh,
                                 replace(self.params, **changes), "SEGMENT", 0, None)
                self.assertEqual(1, len(sent))
                if expected is None:
                    # The context still bounds the request: never the full budget.
                    self.assertLess(sent[0], budget)
                else:
                    self.assertEqual(expected, sent[0])
        create_mock = Mock()
        attempts = []
        self.assertEqual([], sylphiette_segment_step._call_segment(
            NS(chat=NS(completions=NS(create=create_mock))), "fixture", self.zh,
            "Segment the source.", self.zh, replace(self.params, max_input_tokens=10),
            "SEGMENT", 0, None, attempt_observer=attempts.append))
        create_mock.assert_not_called()
        self.assertEqual("context_budget", attempts[0]["error_category"])

    def test_reply_that_cannot_fit_still_reaches_the_adaptive_split(self):
        source = "\n\n".join([self.zh] * 3)
        sent = []
        def create(**kwargs):
            chunk = kwargs["messages"][-1]["content"].split("\n\nYour previous response was rejected", 1)[0]
            sent.append((len(chunk), kwargs["max_tokens"]))
            if len(chunk) > len(self.zh) + 2:
                return NS(choices=[NS(message=NS(content="[]"), finish_reason="length")], usage=None)
            rows = [{"type": "NARRATOR", "text": line} for line in chunk.splitlines() if line.strip()]
            return NS(choices=[NS(message=NS(content=json.dumps(rows, ensure_ascii=False)),
                                  finish_reason="stop")], usage=None)
        resolution = []
        result = tp.segment_chunk_adaptively(
            NS(chat=NS(completions=NS(create=create))), "fixture", source, self.params,
            resolution_sink=resolution)
        self.assertEqual(["adaptive_split"], resolution)
        # Step 1 keeps speech as SPOKEN rows without its quote marks.
        letters = lambda text: "".join(ch for ch in text if ch not in "“” \n")
        self.assertEqual(letters(source), letters("".join(r["text"] for r in result)))
        self.assertTrue(all(budget <= self.get_budget(source) for _, budget in sent))

    def test_new_layout_plans_with_the_request_estimate_and_saved_layouts_replay_theirs(self):
        source = "\n\n".join([self.zh] * 12)
        params = replace(self.params, context_length=6000, hard_max_tokens=16384)
        fresh = tp.get_segment_chunk_records(source, 40000, params, relocate_source_cuts=True)
        # A layout saved before #3433 replays with characters / 3 and never
        # calls the per-character estimate, so its chunk digests still match.
        with patch_family(THREE_PASS_FAMILY, "get_unspaced_output_token_estimate",
                          side_effect=AssertionError("replay used the request estimate")):
            saved = tp.get_segment_chunk_records(source, 40000, params, relocate_source_cuts=True,
                                                 count_unspaced_scripts=False)
        self.assertNotEqual(tp.get_segment_chunk_digests(saved), tp.get_segment_chunk_digests(fresh))
        self.assertGreater(len(fresh), len(saved))
        # A new run's chunks are sized so the request budget it will ask for fits.
        prompt, template = tp.get_segment_request_prompts(params, chunk=fresh[0]["text"])
        for record in fresh:
            self.assertTrue(tp.does_request_fit_context(
                prompt, template.format(chunk=record["text"]), params, self.get_budget(record["text"]),
                allow_retry_growth=True))

    def test_saved_layout_records_its_estimate_only_where_the_estimates_differ(self):
        english = '"The rain is heavy today," she said.\n\nHe did not move.'
        self.assertEqual({tp.OUTPUT_ESTIMATE_KEY: tp.UNSPACED_OUTPUT_ESTIMATE},
                         tp.get_output_estimate_fields(True, english + self.zh))
        self.assertEqual({}, tp.get_output_estimate_fields(True, english))
        self.assertEqual({}, tp.get_output_estimate_fields(False, self.zh))
        self.assertTrue(tp.get_layout_output_estimate({tp.OUTPUT_ESTIMATE_KEY: tp.UNSPACED_OUTPUT_ESTIMATE}))
        for saved in (None, {}, {"relocate_source_cuts": "auto_quote_roles_bounded_splits"}):
            self.assertFalse(tp.get_layout_output_estimate(saved))
        # Values that sort either side of the known one are both refused.
        for unknown in ("unspaced_v2", "legacy", ""):
            with self.subTest(unknown=unknown), self.assertRaisesRegex(ValueError, "unknown output estimate"):
                tp.get_layout_output_estimate({tp.OUTPUT_ESTIMATE_KEY: unknown})

    def test_receipt_spec_replays_the_layout_it_was_admitted_with(self):
        import three_pass_run_spec
        source = "\n\n".join([self.zh] * 12)
        params = replace(self.params, context_length=6000)

        def admit(text, **kwargs):
            return three_pass_run_spec.canonical_spec(
                prepared_text=text, model_name="fixture", chunk_size=40000, params=params,
                options={}, relocate_source_cuts=True, **kwargs)
        fresh, before = admit(source), admit(source, count_unspaced_scripts=False)
        self.assertEqual(tp.UNSPACED_OUTPUT_ESTIMATE, fresh["spec"][tp.OUTPUT_ESTIMATE_KEY])
        self.assertNotIn(tp.OUTPUT_ESTIMATE_KEY, before["spec"])
        self.assertNotEqual(fresh["spec"]["chunk_digests"], before["spec"]["chunk_digests"])
        for admitted in (fresh, before):
            spec = admitted["spec"]
            replayed = tp.get_segment_chunk_records(
                source, 40000, params, relocate_source_cuts=tp.get_source_cut_plan(spec),
                count_unspaced_scripts=tp.get_layout_output_estimate(spec))
            self.assertEqual(spec["chunk_digests"], tp.get_segment_chunk_digests(replayed))
        # English receipts are byte-identical to those admitted before #3433.
        english = "\n\n".join(['"The rain is heavy today," she said, and set the cup down.'] * 120)
        self.assertEqual(three_pass_run_spec.spec_digest(admit(english)["spec"]),
                         three_pass_run_spec.spec_digest(admit(english, count_unspaced_scripts=False)["spec"]))

    def test_preflight_predicts_the_per_character_budget(self):
        settings = {"chunk_size": 100000, "max_tokens": 4096,
                    "segment_output_ratio": 3.0, "segmentation": "llm"}
        report = tp.build_three_pass_request_preflight(self.zh, settings, 0, 1, params=self.params)
        self.assertEqual(self.get_budget(self.zh), report["largest_predicted_completion"])
        limit = self.get_budget(self.zh, count_unspaced_scripts=False)
        report = tp.build_three_pass_request_preflight(
            self.zh, settings, 0, 1, params=replace(self.params, hard_max_tokens=limit))
        self.assertTrue(report["exceeds_output_ceiling"])

    def test_preflight_segment_request_carries_the_per_character_budget(self):
        settings = {"chunk_size": 100000, "max_tokens": 16384,
                    "segment_output_ratio": 3.0, "segmentation": "llm"}
        report = tp.build_three_pass_request_preflight(self.zh, settings, 0, 1, params=self.params)
        segment = [request for request in report["requests"] if request["stage"] == "segment"]
        self.assertEqual([self.get_budget(self.zh)], [r["predicted_completion_tokens"] for r in segment])
        self.assertGreater(self.get_budget(self.zh), self.get_budget(self.zh, count_unspaced_scripts=False))

    def _sizing(self, source, chunk_size, **settings):
        return tp.build_three_pass_request_preflight(source, {
            "chunk_size": chunk_size, "max_tokens": 4096, "profile_output_ceiling": 4096,
            "segment_output_ratio": 3.0, "segmentation": "llm", **settings}, 32768, 1)

    def test_context_sized_run_is_accepted_and_a_suggested_size_is_accepted_once(self):
        source = "\n\n".join([self.zh] * 40)
        report = self._sizing(source, 40000)
        self.assertFalse(report["exceeds_output_ceiling"])
        self.assertLessEqual(report["largest_predicted_completion"], 4096)
        # The layout the old planner made here is one the request estimate refuses:
        # planning and the check must use one estimate (#3433).
        saved = self._sizing(source, 40000, count_unspaced_scripts=False)
        old_chunks = [record["text"] for record in tp.get_segment_chunk_records(
            source, 40000, replace(self.params, context_length=32768, hard_max_tokens=4096, max_tokens=4096),
            relocate_source_cuts=True, count_unspaced_scripts=False)]
        self.assertGreater(tp.get_largest_segment_completion(old_chunks, self.params), 4096)
        # ...but a run saved with that layout is planned and admitted on the
        # estimate that planned it.
        self.assertEqual(len(old_chunks), saved["chunk_count"])
        self.assertFalse(saved["exceeds_output_ceiling"])
        for chunk_size in (6000, 12000, 25000):
            with self.subTest(chunk_size=chunk_size):
                refused = self._sizing(source, chunk_size)
                self.assertTrue(refused["exceeds_output_ceiling"])
                retry = self._sizing(source, refused["suggested_chunk_size"])
                self.assertFalse(retry["exceeds_output_ceiling"])
                self.assertLess(refused["suggested_chunk_size"], chunk_size)

    def test_suggested_size_is_checked_again_when_chunk_lengths_do_not_scale(self):
        # Chinese paragraphs of growing length among English ones: a size
        # scaled from the refused layout's longest chunk can still be refused.
        english = " ".join(["He waited by the door and did not answer her for a long time."] * 40)
        source = "\n\n".join([self.zh * count for count in (1, 2, 3, 4, 6, 8)] + [english] * 20)
        for chunk_size in (9000, 20000):
            with self.subTest(chunk_size=chunk_size):
                refused = self._sizing(source, chunk_size)
                self.assertTrue(refused["exceeds_output_ceiling"])
                self.assertFalse(self._sizing(source, refused["suggested_chunk_size"])["exceeds_output_ceiling"])

    def test_suggestion_steps_down_to_a_size_the_check_accepts(self):
        # Replanned chunks run 20% longer than the size asked for, and the
        # largest reply is a fixed share of the longest chunk: the search
        # scales once, then steps down 100 at a time, plans every candidate
        # fresh and on the request estimate, and stops at the 500 floor.
        def search(settings, open_length, tokens_per_char, ceiling):
            planned = []

            def plan(source_text, candidate, params):
                planned.append(candidate)
                if len(planned) > 60:
                    raise AssertionError("suggestion search does not terminate")
                return ["x" * int(candidate["chunk_size"] * 1.2)], None, {0: None}, None
            with patch_family(THREE_PASS_FAMILY, "_get_three_pass_quote_plan", side_effect=plan), \
                    patch_family(THREE_PASS_FAMILY, "get_largest_segment_completion",
                                 side_effect=lambda chunks, params: int(
                                     max(len(chunk) for chunk in chunks) * tokens_per_char)):
                size = tp.get_accepted_chunk_size("source", settings, self.params, ceiling, ["x" * open_length])
            return size, planned

        settings = {"chunk_size": 12000, "count_unspaced_scripts": False}
        size, planned = search(settings, 5000, 2, 4096)
        self.assertEqual((1700, [2000, 1900, 1800, 1700]), (size, [c["chunk_size"] for c in planned]))
        self.assertTrue(all(c["count_unspaced_scripts"] is True for c in planned))
        # A reply exactly at the ceiling is accepted without replanning.
        self.assertEqual((12000, []), search(settings, 2048, 2, 4096))
        # Sizes above 30000 come down to it first.
        size, planned = search({"chunk_size": 100000}, 50000, 0.1, 4096)
        self.assertEqual(30000, planned[0]["chunk_size"])
        # Nothing fits: the floor is returned.
        size, planned = search(settings, 5000, 100, 4096)
        self.assertEqual(500, size)
        self.assertEqual(500, planned[-1]["chunk_size"])

    def test_english_sizing_is_the_same_under_either_estimate(self):
        source = "\n\n".join(['"The rain is heavy today," she said, and set the cup on the table. '
                              'He waited by the door and did not answer her.'] * 400)
        for chunk_size in (3000, 15000, 40000):
            with self.subTest(chunk_size=chunk_size):
                fresh, saved = self._sizing(source, chunk_size), self._sizing(
                    source, chunk_size, count_unspaced_scripts=False)
                self.assertEqual(fresh, saved)

    def test_counted_ranges_cover_chinese_and_japanese_and_leave_korean_out(self):
        # Both ends of every counted block (#3433 N1, N4): radicals, CJK
        # punctuation, kana, Bopomofo, enclosed and compatibility squares,
        # Extension A, unified and compatibility ideographs, vertical and
        # compatibility forms, full-width forms, kana supplements, Extension B on.
        counted = ("\u2e80\u2fdf\u3000\u303f\u3040\u30ff\u3100\u312f\u31a0\u31bf\u31f0\u31ff"
                   "\u3220\u325f\u3280\u33ff\u3400\u4dbf\u4e00\u9fff\uf900\ufaff"
                   "\ufe10\ufe1f\ufe30\ufe4f\uff00\uff9f\uffe0\uffef"
                   "\U0001b000\U0001b16f\U00020000\U0002a6d6\U0002ebf0\U00031350\U0003ffff")
        # Korean is written with spaces and keeps the word estimate (N2):
        # syllables, jamo, compatibility jamo, enclosed and half-width Hangul.
        not_counted = ("\uac00\ud7a3\u1100\u3131\u318e\u3200\u321e\u3260\u327e\uffa0\uffdc"
                       "\u2e7f\u3130\ufe20\ufe50\ufb00\U0001b170\U0001f600\U00040000a\u2014\u2026\u201c\u201d")
        for character in counted:
            with self.subTest(counted=hex(ord(character))):
                self.assertEqual(3, tp.get_unspaced_output_token_estimate(character * 3))
                self.assertEqual(tp.UNSPACED_OUTPUT_ESTIMATE,
                                 tp.get_output_estimate_fields(True, character).get(tp.OUTPUT_ESTIMATE_KEY))
        for character in not_counted:
            with self.subTest(not_counted=hex(ord(character))):
                self.assertEqual(1, tp.get_unspaced_output_token_estimate(character * 3))
                self.assertEqual({}, tp.get_output_estimate_fields(True, character))

    def test_english_with_a_stray_cjk_mark_gains_only_for_that_mark(self):
        # N3, kept by design: a katakana middle dot in English text is priced
        # like the Japanese it comes from, two thirds of a token more each.
        english = "The menu listed tea\u30fbrice\u30fbsoup, and nothing else that day."
        plain = english.replace("\u30fb", ",")
        self.assertEqual(tp.get_prompt_token_estimate([{"content": plain}]) + 2,
                         tp.get_unspaced_output_token_estimate(english))
        self.assertEqual({tp.OUTPUT_ESTIMATE_KEY: tp.UNSPACED_OUTPUT_ESTIMATE},
                         tp.get_output_estimate_fields(True, english))

    def test_dialogue_dense_chunk_gets_a_budget_for_each_quoted_row(self):
        # F4: a Step 1 reply gives each quoted span and the narration around
        # it a row, so quote-dense paragraphs need more than one row per line.
        # Adaptive split cannot make up a shortfall that scales with the text
        # (each half is short by the same share), so the budget must cover it.
        cases = (("zh", "\n\n".join(f"{_ZH_SPEECH[0]}他说。{_ZH_SPEECH[1]}她摇头说。" for _ in range(30)), "“", "”"),
                 ("ja", "\n\n".join(f"{_JA_SPEECH[0]}と彼は言った。{_JA_SPEECH[1]}と彼女は答えた。"
                                     for _ in range(30)), "「", "」"))
        for name, dense, opener, closer in cases:
            with self.subTest(language=name):
                self.check_one_call_covers_quoted_rows(dense, opener, closer)

    def check_one_call_covers_quoted_rows(self, dense, opener, closer):
        rows = _reply_rows(dense.replace("\n\n", ""), opener, closer)
        self.assertEqual(4 * 30, len(rows))
        self.assertGreaterEqual(self.get_budget(dense), _expected_reply_tokens(rows))
        with patch_family(THREE_PASS_FAMILY, "get_unspaced_reply_rows", lambda line: [line]):
            self.assertLess(self.get_budget(dense), _expected_reply_tokens(rows))
        sent = []

        def create(**kwargs):
            sent.append(kwargs["max_tokens"])
            chunk = kwargs["messages"][-1]["content"]
            reply = [row for line in chunk.splitlines() for row in _reply_rows(line, opener, closer)]
            finish = "length" if _expected_reply_tokens(reply) > kwargs["max_tokens"] else "stop"
            return NS(choices=[NS(message=NS(content=json.dumps(reply, ensure_ascii=False)),
                                  finish_reason=finish)], usage=None)
        resolution = []
        result = tp.segment_chunk_adaptively(
            NS(chat=NS(completions=NS(create=create))), "fixture", dense, self.params,
            resolution_sink=resolution)
        self.assertEqual(1, len(sent))
        self.assertEqual(["clean"], resolution)
        marks = opener + closer + " \n"
        self.assertEqual("".join(ch for ch in dense if ch not in marks),
                         "".join(ch for row in result for ch in row["text"] if ch not in marks))

    def test_quoted_rows_are_counted_only_on_chinese_and_japanese_lines(self):
        self.assertEqual(["“走吧。”", "他说。", "「はい。」", "と答えた。"],
                         tp.get_unspaced_reply_rows("“走吧。”他说。「はい。」と答えた。"))
        # A title in 『』 is priced as its own row too: an over-estimate, not a cut.
        self.assertEqual(["『本』", "を読む。"], tp.get_unspaced_reply_rows("『本』を読む。"))
        self.assertEqual(["小明走了。"], tp.get_unspaced_reply_rows("小明走了。"))
        # Blank text between two quoted spans is no row of its own (S3).
        self.assertEqual(["“走吧。”", "“好。”"], tp.get_unspaced_reply_rows("“走吧。” “好。”"))
        self.assertEqual(["「はい。」", "「いいえ。」"], tp.get_unspaced_reply_rows("「はい。」\u3000「いいえ。」"))
        english = "\u201cRun,\u201d she said. \u201cNow.\u201d"
        self.assertEqual([english], tp.get_unspaced_reply_rows(english))
        self.assertEqual(self.get_budget(english, count_unspaced_scripts=False), self.get_budget(english))
