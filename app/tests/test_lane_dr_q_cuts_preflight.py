"""Regression tests for Lane DR-Q-Cuts-Preflight (#4760, #4588, #4268, #2772, #3107)."""

import contextlib
import io
import json
import unittest
from dataclasses import replace
from types import SimpleNamespace

import pass_quality as pq
import sylphiette_segment_step as step
import three_pass_generate as tp
from generate_script import LLMGenParams
from lmstudio_settings import TokenBudgetError
from tests.test_admitted_speech_cuts import get_open_speech_book, get_prompt_sizes
from tests.test_issue_3784_long_single_quotes import read_rows
from tests.test_segment_output_budget import SIGN_PARAGRAPH, WALK
from three_pass_run_spec import canonical_spec


def _spoken(text):
    return {"type": "SPOKEN", "text": text}


def _narrator(text):
    return {"type": "NARRATOR", "text": text}


class PreflightSplitAndReplyRoomTests(unittest.TestCase):
    """#4760: preflight accounts for runtime chunk splits and reserves adequate reply room."""

    def setUp(self):
        self.base_params = LLMGenParams(
            max_tokens=4096,
            hard_max_tokens=16384,
            temperature=0,
            structured_output="off",
            segmentation="auto",
            segment_system_prompt="Segment the source.",
            segment_user_prompt_template="Text: {chunk}",
        )

    def test_preflight_admits_splittable_chunk_exceeding_max_input_tokens(self):
        # A 2,894-char own-marks chunk exceeds max_input_tokens=973 when sent whole
        # (with the 119-token Auto quoted-words note), but runtime split_failed_chunk
        # splits it into halves (~1,446 chars) that fit cleanly under 973 tokens.
        book = "\n\n".join([SIGN_PARAGRAPH] * 24).format(*"›‹")
        params = replace(
            self.base_params,
            quotation_style="›‹",
            context_length=32768,
            max_input_tokens=973,
        )
        # Replay the saved pre-#4588 plan whose chunks are 2,894 chars so preflight
        # receives an unresolved over-limit chunk directly.
        settings = {
            "chunk_size": 3000,
            "max_tokens": 4096,
            "segment_output_ratio": 3.0,
            "segmentation": "auto",
            "relocate_source_cuts": "open_speech_context_binary_tail_parse_agreement_quote_roles_bounded_splits",
            "max_input_tokens": 973,
            "attribute_prompt_texts": {"system": "Attribute.", "user": "{batch}", "example": ""},
        }
        report = tp.build_three_pass_request_preflight(book, settings, 32768, 1, params=params)
        seg_requests = [r for r in report["requests"] if r["stage"] == "segment"]
        self.assertTrue(seg_requests)
        self.assertTrue(all(r["prompt_tokens"] <= 973 for r in seg_requests))
        # Each of the 3 chunks splits into at least 2 halves -> >= 6 segment calls.
        self.assertGreaterEqual(len(seg_requests), 6)

    def test_preflight_still_refuses_unsplittable_chunk_exceeding_max_input_tokens(self):
        # A short (<800-char) spaced-script chunk cannot be split by split_failed_chunk
        # and must still be refused with TokenBudgetError.
        book = "The lamp flickered beside the wooden gate while rain tapped on the glass."
        params = replace(self.base_params, segmentation="llm", max_input_tokens=15, context_length=0)
        settings = {
            "chunk_size": 500,
            "max_tokens": 4096,
            "segment_output_ratio": 3.0,
            "segmentation": "llm",
            "max_input_tokens": 15,
        }
        with self.assertRaisesRegex(TokenBudgetError, "exceeds the input ceiling"):
            tp.build_three_pass_request_preflight(book, settings, 0, 1, params=params)

    def test_chunk_only_asked_by_current_quote_reading_splits_before_starved_reply(self):
        # #4760 item 2: a large (~20k-char) chunk settled by earlier_reading=True
        # but questioned by the current quote reading (#2928 comma-quote hint) must
        # not dispatch a doomed LLM call with tiny reply room (~126 tokens) under an
        # 8,192-token context; segment_chunk_adaptively must split first so every
        # dispatched request has adequate reply room.
        dialogue = "“Keep walking along the stone path,” said Mara. " + WALK + "\n\n"
        hint_para = "She expected him, “live like a pig” all winter beside the harbor.\n\n"
        chunk = (dialogue * 75) + hint_para + (dialogue * 75)
        self.assertGreater(len(chunk), 18_000)
        self.assertLess(len(chunk), 22_000)

        # Confirm earlier_reading settles it while current reading asks the model.
        params = replace(
            self.base_params,
            context_length=8192,
            max_tokens=4096,
            hard_max_tokens=8192,
            auto_quote_roles=True,
        )
        now_analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=True))
        early_analysis = pq.get_earlier_quote_analysis(chunk, now_analysis)
        self.assertIsNotNone(tp.quote_regions_decision("auto", chunk, early_analysis)[0])
        self.assertIsNone(tp.quote_regions_decision("auto", chunk, now_analysis)[0])

        seen_calls = []

        def create(**kwargs):
            user_text = kwargs["messages"][-1]["content"].split("Text: ", 1)[1]
            seen_calls.append((len(user_text), kwargs["max_tokens"]))
            # Return a faithful mechanical split for whichever sub-chunk is sent.
            sub_analysis = pq.analyze_outer_quote_regions(user_text, auto_quote_roles=False)
            rows = sub_analysis["regions"] or [{"type": "NARRATOR", "text": user_text}]
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(rows)), finish_reason="stop")],
                usage=None,
            )

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        resolutions = []
        with contextlib.redirect_stdout(io.StringIO()):
            rows = tp.segment_chunk_adaptively(
                client, "fixture", chunk, params,
                quote_analysis=now_analysis, resolution_sink=resolutions,
            )
        self.assertTrue(rows)
        self.assertTrue(seen_calls)
        # No request was sent on the starved ~20k-char whole chunk, and every sent
        # request received full reply room (>= its verbatim token estimate).
        for sent_chars, sent_max_tokens in seen_calls:
            self.assertLess(sent_chars, len(chunk))
            self.assertGreaterEqual(sent_max_tokens, (sent_chars + 2) // 3)
            self.assertGreaterEqual(sent_max_tokens, 512)

    def test_presplit_does_not_short_circuit_carried_or_open_end_chunks_and_keeps_recursive_lexical_parity(self):
        # Presplitting a chunk with initial_depth or final_depth must split and
        # ask the model on the questioned half rather than short-circuiting to
        # quote_continuation_fallback with zero model calls.
        dialogue = "“Keep walking along the stone path,” said Mara. " + WALK + "\n\n"
        hint_para = "She expected him, “live like a pig” all winter beside the harbor.\n\n"
        lex_params = replace(
            self.base_params,
            segmentation="lexical",
            auto_quote_roles=False,
            context_length=8192,
            max_tokens=4096,
            hard_max_tokens=8192,
        )
        for label, chunks, idx in (
            ("carried_start", ["“We walked for days.", "“Still speaking here.”\n\n" + (dialogue * 75) + hint_para + (dialogue * 75)], 1),
            ("open_end", [(dialogue * 75) + hint_para + (dialogue * 75) + "“And we never stopped walking", "until dawn.”"], 0),
        ):
            with self.subTest(label=label):
                analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=False))[idx]
                seen_calls = []

                def create(_calls=seen_calls, **kwargs):
                    user_text = kwargs["messages"][-1]["content"].split("Text: ", 1)[1]
                    _calls.append((len(user_text), kwargs["max_tokens"]))
                    sub = pq.analyze_outer_quote_regions(user_text, auto_quote_roles=False)
                    rows = sub["regions"] or [{"type": "NARRATOR", "text": user_text}]
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(rows)), finish_reason="stop")],
                        usage=None,
                    )

                client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
                resolutions = []
                with contextlib.redirect_stdout(io.StringIO()):
                    rows = tp.segment_chunk_adaptively(
                        client, "fixture", chunks[idx], lex_params,
                        quote_analysis=analysis, resolution_sink=resolutions,
                    )
                self.assertTrue(rows)
                self.assertTrue(seen_calls, f"expected model calls after presplit for {label}, got {resolutions}")
                self.assertEqual(["adaptive_split"], resolutions)
                for sent_chars, sent_max_tokens in seen_calls:
                    self.assertLess(sent_chars, len(chunks[idx]))
                    self.assertGreaterEqual(sent_max_tokens, (sent_chars + 2) // 3)

        # Preflight recursive split of a lexical-asked chunk must preserve the
        # Auto params (including the ~118-token Auto quoted-words prompt note).
        book = "\n\n".join([SIGN_PARAGRAPH.format("“", "”")] * 8)
        p_reason = replace(
            self.base_params,
            segmentation="lexical",
            context_length=4500,
            reasoning_effort="medium",
            reasoning_allowance=2048,
            segment_system_prompt="Segment.",
            segment_user_prompt_template="T:{chunk}",
            instruct_system_prompt="I.",
            instruct_user_prompt_template="{batch}",
        )
        s_reason = {
            "chunk_size": 3000,
            "max_tokens": 4096,
            "segment_output_ratio": 3.0,
            "segmentation": "lexical",
            "relocate_source_cuts": False,
            "reasoning_effort": "medium",
            "reasoning_allowance": 2048,
            "attribute_prompt_texts": {"system": "A.", "user": "{batch}", "example": ""},
            "instruct_system_prompt": "I.",
            "instruct_user_prompt_template": "{batch}",
        }
        report = tp.build_three_pass_request_preflight(book, s_reason, 4500, 1, params=p_reason)
        seg_reqs = [r for r in report["requests"] if r["stage"] == "segment"]
        self.assertEqual(2, len(seg_reqs))
        # Verify the Auto quoted-words prompt note (~118 tokens) is retained on split halves.
        parts = tp.split_failed_chunk(book)
        top_a = next(pq.iter_chunk_quote_analyses([book], auto_quote_roles=False))
        asked, read = step.get_question_params(book, p_reason, top_a)
        _, part_analyses = step.get_split_part_analyses(book, parts, read, asked)
        sys_p, usr_t = step.get_segment_request_prompts(asked, chunk=parts[0], quote_analysis=part_analyses[0])
        usr_p = step.get_segment_user_prompt(usr_t.format(chunk=parts[0]), part_analyses[0])
        expected_prompt_tokens = (len(sys_p) + len(usr_p) + 2) // 3
        self.assertEqual(expected_prompt_tokens, seg_reqs[0]["prompt_tokens"])

        # Multi-level recursive split of a lexical-asked chunk preserves lexical_reading
        # so depth >= 1 halves also presplit instead of dispatching starved calls.
        deep_chunk = (dialogue * 90) + "She read ‘the sign said “closed”’ twice before leaving.\n\n" + (dialogue * 90)
        deep_params = replace(lex_params, context_length=4096, max_tokens=2048, hard_max_tokens=4096)
        deep_analysis = next(pq.iter_chunk_quote_analyses([deep_chunk], auto_quote_roles=False))
        deep_calls = []

        def create_deep(**kwargs):
            user_text = kwargs["messages"][-1]["content"].split("Text: ", 1)[1]
            deep_calls.append((len(user_text), kwargs["max_tokens"]))
            sub = pq.analyze_outer_quote_regions(user_text, auto_quote_roles=False)
            rows = sub["regions"] or [{"type": "NARRATOR", "text": user_text}]
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(rows)), finish_reason="stop")],
                usage=None,
            )

        deep_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_deep)))
        with contextlib.redirect_stdout(io.StringIO()):
            tp.segment_chunk_adaptively(deep_client, "fixture", deep_chunk, deep_params, quote_analysis=deep_analysis)
        self.assertTrue(deep_calls)
        self.assertTrue(all(chars < 3500 for chars, _ in deep_calls), deep_calls)

        # Preflight multi-level recursive split of a lexical-asked chunk also
        # preserves lexical_reading so depth >= 1 halves keep presplitting.
        short_d = "“Keep walking,” said Mara. She turned left at the corner.\n\n"
        deep_pre_chunk = (short_d * 28) + SIGN_PARAGRAPH.format("“", "”") + "\n\n" + (short_d * 28)
        p_pre = replace(
            p_reason,
            context_length=6000,
            reasoning_allowance=3800,
        )
        s_pre = dict(
            s_reason,
            chunk_size=len(deep_pre_chunk) + 100,
            reasoning_allowance=3800,
        )
        pre_report = tp.build_three_pass_request_preflight(deep_pre_chunk, s_pre, 6000, 1, params=p_pre)
        pre_seg = [r for r in pre_report["requests"] if r["stage"] == "segment"]
        self.assertTrue(pre_report["predicted_fits"], pre_report)
        self.assertEqual(1, len(pre_seg))
        self.assertLess(pre_seg[0]["prompt_tokens"], 600)


class CutPlannerNoteAndEndingBudgetTests(unittest.TestCase):
    """#4588: Auto quoted-words prompt note (~119 tokens) and large/native repeated endings."""

    def setUp(self):
        self.base_params = LLMGenParams(
            max_tokens=4096,
            hard_max_tokens=16384,
            temperature=0,
            structured_output="off",
            segmentation="auto",
            segment_system_prompt="Segment the source.",
            segment_user_prompt_template="Text: {chunk}",
        )

    def test_fresh_moved_and_native_plans_reserve_auto_quoted_words_note(self):
        # Under tight limits that previously left a 119-token shortfall on own-marks
        # notes books (and stopped a short 800-char book at max_input_tokens=249),
        # fresh #4588 moved and native plans size chunks to reserve the note.
        notes_book = "\n\n".join([SIGN_PARAGRAPH] * 24).format(*"””")
        for plan in (True, tp.NATIVE_AUTO_QUOTE_PLAN):
            with self.subTest(plan=plan):
                params = replace(
                    self.base_params,
                    quotation_style="””",
                    context_length=3309,
                )
                chunks = [
                    r["text"]
                    for r in tp.get_segment_chunk_records(
                        notes_book, 3000, params, relocate_source_cuts=plan
                    )
                ]
                analyses = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True, style="””"))
                for chunk, analysis in zip(chunks, analyses, strict=True):
                    if tp.quote_regions_decision("auto", chunk, analysis)[0] is not None:
                        continue
                    sys_p, usr_t = tp.get_segment_request_prompts(
                        replace(params, auto_quote_roles=True), chunk=chunk, quote_analysis=analysis
                    )
                    usr_p = tp.get_segment_user_prompt(usr_t.format(chunk=chunk), analysis)
                    needed = tp.resolve_completion_ceiling(len(chunk.split()), params, source_text=chunk)
                    self.assertTrue(
                        tp.does_request_fit_context(
                            sys_p, usr_p, replace(params, auto_quote_roles=True), needed, allow_retry_growth=True
                        ),
                        f"chunk len={len(chunk)} overflowed context with note on plan={plan}",
                    )

        # Short 800-char book under max_input_tokens=249 now fits AND reads every voice!
        short_book = "\n\n".join([SIGN_PARAGRAPH] * 6).format(*"””")
        short_params = replace(
            self.base_params,
            quotation_style="””",
            context_length=32768,
            max_input_tokens=249,
        )
        short_chunks = [
            r["text"]
            for r in tp.get_segment_chunk_records(short_book, 800, short_params, relocate_source_cuts=True)
        ]
        self.assertTrue(all(len(c) < 722 for c in short_chunks))
        live_params = replace(short_params, auto_quote_roles=True)
        self.assertLessEqual(max(get_prompt_sizes(short_chunks, live_params, True)), 249)

    def test_native_and_large_cut_plans_count_repeated_quotation_endings(self):
        # 1. Native plan counts open-speech repeated endings on own-marks books.
        ending = "\n\n".join([
            *["›Short turn,‹ said Alice."] * 6,
            "›" + " ".join(f"The paper on desk {n} fell and nobody picked it up." for n in range(115))
            + "‹ said Idris. " + WALK,
        ])
        params = replace(self.base_params, quotation_style="›‹", context_length=3467)
        native_chunks = [
            r["text"]
            for r in tp.get_segment_chunk_records(
                ending, 3000, params, relocate_source_cuts=tp.NATIVE_AUTO_QUOTE_PLAN
            )
        ]
        live_params = replace(params, auto_quote_roles=True)
        analyses = list(pq.iter_chunk_quote_analyses(native_chunks, auto_quote_roles=True, style="›‹"))
        for chunk, analysis in zip(native_chunks, analyses, strict=True):
            if tp.quote_regions_decision("auto", chunk, analysis)[0] is not None:
                continue
            sys_p, usr_t = tp.get_segment_request_prompts(live_params, chunk=chunk, quote_analysis=analysis)
            usr_p = tp.get_segment_user_prompt(usr_t.format(chunk=chunk), analysis)
            needed = tp.resolve_completion_ceiling(len(chunk.split()), params, source_text=chunk)
            self.assertTrue(
                tp.does_request_fit_context(sys_p, usr_p, live_params, needed, allow_retry_growth=True)
            )

        # 2. Large (>30,000) moved cut plan also counts repeated endings on own-marks open speeches.
        large_book = get_open_speech_book("‘’")
        large_params = replace(
            self.base_params,
            quotation_style="‘’",
            segment_system_prompt="Segment the source. " * 1000,
            segment_user_prompt_template="{chunk}",
            instruct_system_prompt="Instruct.",
            instruct_user_prompt_template="{batch}",
            context_length=32768,
        )
        # Compute prompt sizes for a multi-chunk large (>30,000) layout using a tight limit
        # derived from the actual prompt size (system prompt is ~6,667 tokens).
        mid_chunks = [
            r["text"]
            for r in tp.get_segment_chunk_records(
                large_book, 1500, large_params, relocate_source_cuts=True, context_windows=[10000]
            )
        ]
        tight_limit = max(get_prompt_sizes(mid_chunks, replace(large_params, auto_quote_roles=True), True))
        bounded = [
            r["text"]
            for r in tp.get_segment_chunk_records(
                large_book, 35000, replace(large_params, max_input_tokens=tight_limit),
                relocate_source_cuts=True, context_windows=[10000],
            )
        ]
        self.assertGreater(len(bounded), 1)
        self.assertLessEqual(
            max(get_prompt_sizes(bounded, replace(large_params, auto_quote_roles=True), True)),
            tight_limit,
        )

    def test_saved_pre_4588_plans_keep_their_exact_cuts_and_replay_cleanly(self):
        notes_book = "\n\n".join([SIGN_PARAGRAPH] * 24).format(*"””")
        params = replace(self.base_params, quotation_style="””", context_length=3309)
        old_plan = step.OPEN_SPEECH_CONTEXT_AUTO_PLAN
        old_chunks = [
            r["text"] for r in tp.get_segment_chunk_records(notes_book, 3000, params, relocate_source_cuts=old_plan)
        ]
        self.assertEqual([2894] * 3, list(map(len, old_chunks)))
        # Fresh canonical_spec replays identically with its own saved plan name.
        admitted = canonical_spec(
            prepared_text=notes_book, model_name="fixture", chunk_size=3000,
            params=params, options={}, relocate_source_cuts=True,
        )
        spec = admitted["spec"]
        replayed = tp.get_segment_chunk_records(
            notes_book, 3000, params, relocate_source_cuts=tp.get_source_cut_plan(spec)
        )
        self.assertEqual(spec["chunk_digests"], tp.get_segment_chunk_digests(replayed))


class CarriedDepthAutoCertificationTests(unittest.TestCase):
    """#2772: Auto certifies cleanly-paired carried-depth chunks with other quotes and keeps resume tamper-proof."""

    def test_clean_carried_depth_with_other_quotes_certifies_across_styles(self):
        cases = (
            ("curly_reopen", ["“We walked for days.", "“Still speaking here.” “Run,” Mara said."]),
            ("curly_multi_para", ["“We walked for days.", "“Still speaking here.\n\n“Then we stopped.” “Run,” Mara said."]),
            ("straight_reopen", ['"We walked for days.', '"Still speaking here." "Run," Mara said.']),
            ("straight_multi_para", ['"We walked for days.', '"Still speaking here.\n\n"More words." "Run," Mara said.']),
            ("german_clean", ["„Wir gingen los.", "„Noch im Gespräch.“ „Lauf!“ sagte Mara."]),
            ("german_digit_with_tag", ["„Wir gingen los.", "„es war 6“, sagte er. „Lauf!“ sagte Mara."]),
            ("straight_glued_cjk_stop", ['"We walked for days.', '"まだ話している。"と彼女は言った。"走れ。"']),
            ("fullwidth_reopen", ['＂We walked for days.', '＂Still speaking here.＂ ＂Run,＂ Mara said.']),
            ("fullwidth_glued_cjk_stop", ['＂We walked for days.', '＂まだ話している。＂と彼女は言った。＂走れ。＂']),
            ("guillemet_reopen", ["«We walked for days.", "«Still speaking here.» «Run,» Mara said."]),
            ("corner_reopen", ["「雨が降っていた。", "「まだ話している。」「走れ」と彼女は言った。"]),
            ("single_term_narration", ["“We walked for days.", "“Still speaking here.” The sign read ‘Keep out’. “Run,” Mara said."]),
        )
        for label, chunks in cases:
            with self.subTest(label=label):
                analyses = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))
                analysis = analyses[1]
                self.assertFalse(analysis.get("auto_quote_unverified"), analysis)
                regions, resolution, _reason = tp.quote_regions_decision(
                    "auto", chunks[1], analysis, auto_quote_roles=True, with_reason=True
                )
                self.assertEqual("quote_presegmented_continuation", resolution)
                self.assertEqual(analysis["regions"], regions)
                self.assertTrue(
                    pq.validate_segment_quality(chunks[1], regions, quote_analysis=analysis, auto_quote_roles=True)["passed"]
                )

    def test_carried_depth_with_title_hint_or_unmarked_start_still_defers(self):
        defer_cases = (
            ("title_disagrees", ["“We walked for days.", "“Still speaking here.” He was known as “the Butcher”. “Run,” Mara said."]),
            ("hint_undecided", ["“We walked for days.", "“Still speaking here.” Idris hummed “The Old Grey Mare” to the horse."]),
            ("single_speech_disagrees", ["“We walked for days.", "“Still speaking here.” ‘Stay back,’ Tom said. The road was quiet."]),
            ("unmarked_start", ["“We walked for days.", "Still speaking here.” “Run,” Mara said."]),
            ("open_end_with_other", ["“We walked for days.", "“Still speaking here.” “Run,” Mara said. “And keep walking"]),
            ("stray_closer_in_carried_para", ["“We walked for days.", "“Still speaking here.” She murmured Of course…”, folding the map again. “Then she left.”"]),
            ("stray_closer_no_verb_in_carried", ["“We walked for days.", "“Still speaking.” The room went cold.” “Run,” Mara said."]),
            ("multi_para_carry_with_stray_closer", ["“We walked for days.", "“Still speaking.\n\n“More speaking.” She murmured Of course…”. “Run,” Mara said."]),
            ("inch_or_reopen_at_carry_end", ["“We walked for days.", "“The pipe was 5” in diameter.\n\n“Then it broke.” “Run,” Mara said."]),
            ("inch_or_reopen_bare_end", ["“We walked for days.", "“The board measured 5”\n\n“Then it broke.” “Run,” Mara said."]),
            ("german_digit_no_tag", ["„Wir gingen los.", "„es war 6“ Er ging. „Lauf!“ sagte Mara."]),
            ("german_digit_measurement_tail", ["„Wir gingen los.", "„es war 6“ lang. „Lauf!“ sagte Mara."]),
            ("german_nested_inner_digit", ["„Wir gingen los.", "„Es war “6” lang.“ „Lauf!“ sagte Mara."]),
            ("straight_glued_closer_word", ['"We walked for days.', '"Still speaking"then she walked away. "Run," Mara said.']),
            ("straight_padded_opener", ['"We walked for days.', '" Still speaking." "Run," Mara said.']),
            ("straight_padded_closer", ['"We walked for days.', '"Still speaking " "Run," Mara said.']),
            ("straight_glued_cjk_no_stop", ['"We walked for days.', '"まだ話している"走れ。 "Run," Mara said.']),
            ("carried_read_the_sign", ["“Keep off the grass", "“and stay on the path,” read the sign. “Run,” Mara said."]),
            ("carried_written_on_wall", ["“Beware the hound", "“at the gate,” was written on the wall. “Run,” Mara said."]),
            ("bare_closer_padded_single_para", ['"We walked for days.', '" Still speaking here. "Run," Mara said.']),
            ("bare_closer_padded_multi_para", ['"We walked for days.', '" Still speaking here.\n\n"More words." "Run," Mara said.']),
            ("bare_closer_ellipsis_pause", ['"We walked for days.', '". . . Still speaking. "Run," Mara said.']),
            ("bare_closer_read_the_sign", ['"Keep off the grass,', '" read the sign. "Run," Mara said.']),
            ("bare_closer_written_on_wall", ['"Beware the hound,', '" was written on the wall. "Run," Mara said.']),
            ("bare_closer_fullwidth_padded", ['＂We walked for days.', '＂ Still speaking here.\n\n＂More words.＂ ＂Run,＂ Mara said.']),
            ("fullwidth_multi_padded_cont", ['＂We walked for days.', '＂Still speaking.\n\n＂ More words.＂ ＂Run,＂ Mara said.']),
            ("fullwidth_padded_opener", ['＂We walked for days.', '＂ Still speaking.＂ ＂Run,＂ Mara said.']),
            ("fullwidth_padded_closer", ['＂We walked for days.', '＂Still speaking ＂ ＂Run,＂ Mara said.']),
            ("fullwidth_glued_closer_word", ['＂We walked for days.', '＂Still speaking＂then she walked away. ＂Run,＂ Mara said.']),
            ("fullwidth_glued_cjk_no_stop", ['＂We walked for days.', '＂まだ話している＂走れ。 ＂Run,＂ Mara said.']),
            ("straight_multi_padded_cont", ['"We walked for days.', '"Still speaking here.\n\n" More words." "Run," Mara said.']),
            ("carried_single_letter_hint", ["“He graded it.", "“A” she told him. “Run,” Mara said."]),
        )
        for label, chunks in defer_cases:
            with self.subTest(label=label):
                analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))[1]
                regions, resolution, reason = tp.quote_regions_decision(
                    "auto", chunks[1], analysis, auto_quote_roles=True, with_reason=True
                )
                self.assertIsNone(regions)
                self.assertIsNone(resolution)
                self.assertTrue(analysis.get("auto_quote_unverified"))
                self.assertEqual("auto_quote_unverified", reason)

    def test_carried_depth_certification_keeps_checkpoint_resume_parity_and_refuses_tampering(self):
        chunks = ["“We walked for days.", "“Still speaking here.” “Run,” Mara said."]
        params = LLMGenParams(segmentation="auto", auto_quote_roles=True)
        marks = tp.get_step1_quote_resolutions(chunks, params)
        self.assertEqual(["quote_presegmented_continuation", "quote_presegmented_continuation"], marks)

        good_rows = read_rows("+We walked for days.", "+Still speaking here.", "+Run,", "-Mara said.")
        # 1. Fresh certified checkpoint resumes cleanly (counted and uncounted).
        for counts in ([1, 3], None):
            with self.subTest(kind="fresh", counts=counts):
                self.assertTrue(
                    pq.is_completed_prefix_matching(
                        good_rows, chunks, 2,
                        auto_quote_roles=True, segment_controls=params,
                        quote_resolutions=marks,
                        resolutions=["quote_presegmented_continuation", "quote_presegmented_continuation"],
                        segment_chunk_counts=counts,
                    )
                )

        # 2. Old pre-#2772 checkpoint (where chunk 2 was model-deferred with resolution="clean")
        # still resumes cleanly without discarding saved progress!
        for counts in ([1, 3], None):
            with self.subTest(kind="old_pre_2772", counts=counts):
                self.assertTrue(
                    pq.is_completed_prefix_matching(
                        good_rows, chunks, 2,
                        auto_quote_roles=True, segment_controls=params,
                        quote_resolutions=marks,
                        resolutions=["quote_presegmented_continuation", "clean"],
                        segment_chunk_counts=counts,
                    )
                )

        # 3. Tampered role flips (carried speech narrated, or second speech narrated, or tag voiced)
        # MUST be refused under both fresh and old resolution labels!
        tampered_cases = (
            ("carried_to_narrator", read_rows("+We walked for days.", "-Still speaking here.", "+Run,", "-Mara said.")),
            ("other_quote_to_narrator", read_rows("+We walked for days.", "+Still speaking here.", "-Run,", "-Mara said.")),
            ("tag_to_spoken", read_rows("+We walked for days.", "+Still speaking here.", "+Run,", "+Mara said.")),
        )
        for label, bad_rows in tampered_cases:
            for resolutions in (
                ["quote_presegmented_continuation", "quote_presegmented_continuation"],
                ["quote_presegmented_continuation", "clean"],
            ):
                for counts in ([1, 3], None):
                    with self.subTest(tampered=label, resolutions=resolutions[1], counts=counts):
                        self.assertFalse(
                            pq.is_completed_prefix_matching(
                                bad_rows, chunks, 2,
                                auto_quote_roles=True, segment_controls=params,
                                quote_resolutions=marks,
                                resolutions=resolutions,
                                segment_chunk_counts=counts,
                            )
                        )


if __name__ == "__main__":
    unittest.main()
