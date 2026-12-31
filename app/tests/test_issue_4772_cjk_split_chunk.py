"""Regression tests for #4772: CJK single-paragraph and tight-budget chunk splitting."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import badigadi_artifacts
import badigadi_llm
import elinalise_persona_llm
import generate_script
import review_script
import three_pass_generate as tp
from tests.refactor_patch_helpers import patch_family


def _chunk_entry(text, speaker="NARRATOR", instruct="Read naturally."):
    return {"speaker": speaker, "text": text, "instruct": instruct}


def _recursively_split(text, minimum_chars=None):
    """Repeatedly split until every leaf is unsplittable; guard against loops."""
    stack = [text]
    leaves = []
    steps = 0
    while stack:
        current = stack.pop()
        steps += 1
        if steps > 200:
            raise AssertionError("split_failed_chunk recursion did not terminate")
        parts = (badigadi_llm.split_failed_chunk(current)
                 if minimum_chars is None
                 else badigadi_llm.split_failed_chunk(current, minimum_chars=minimum_chars))
        if not parts:
            leaves.append(current)
            continue
        assert len(parts) == 2
        assert all(part and len(part) < len(current) for part in parts)
        stack.append(parts[1])
        stack.append(parts[0])
    return leaves


class SplitFailedChunkCjkAndFloorTests(unittest.TestCase):
    def test_issue_4772_repro_single_chinese_paragraph_splits_cleanly(self):
        cjk = "雨下在码头上，没有人说话。" * 92  # 1,196 chars, single paragraph
        parts = badigadi_llm.split_failed_chunk(cjk)
        self.assertEqual(2, len(parts))
        first, second = parts
        self.assertEqual(598, len(first))
        self.assertEqual(598, len(second))
        self.assertTrue(first.endswith("。"))
        self.assertEqual(cjk, first + second)

    def test_single_cjk_punctuation_variants_each_split_cleanly(self):
        for label, unit, expected_end in (
            ("ideographic_period", "静かな朝の光が石畳を照らす。", "。"),
            ("fullwidth_exclamation", "早く港の時計塔まで走れ！", "！"),
            ("fullwidth_question", "誰が古い灯台の鍵を持つ？", "？"),
            ("clustered_exclamation_question", "本当にこの道でいいのか！？", "！？"),
            ("ascii_bang_before_corner_bracket", "「急いで港へ走れ!」彼は叫んだ", "」"),
        ):
            with self.subTest(label=label):
                source = unit * 40
                parts = badigadi_llm.split_failed_chunk(source)
                self.assertEqual(2, len(parts))
                first, second = parts
                self.assertEqual(source, first + second)
                self.assertTrue(first.endswith(expected_end), first[-6:])
                self.assertLess(abs(len(first) - len(second)), len(unit) * 2)

    def test_single_japanese_paragraph_keeps_closing_brackets_and_clusters_intact(self):
        unit = "雨が降っていた。「待って！本当ですか！？」と彼は叫んだ。『大丈夫だよ。』彼女は（静かに。）頷いた。"
        source = unit * 18  # 900 chars, no ASCII whitespace
        parts = badigadi_llm.split_failed_chunk(source)
        self.assertEqual(2, len(parts))
        first, second = parts
        self.assertEqual(source, first + second)
        self.assertNotIn(second[0], "」』）】》〉〕］！？。")
        self.assertTrue(first.endswith(("。", "」", "』", "）")))
        self.assertEqual(first.count("「"), first.count("」"))
        self.assertEqual(first.count("『"), first.count("』"))
        self.assertEqual(second.count("「"), second.count("」"))
        self.assertEqual(second.count("『"), second.count("』"))

    def test_single_chinese_paragraph_with_curly_quotes_splits_outside_quotes(self):
        unit = "“别走！外面还在下雨。”她低声说。“没关系，我带了伞。”他轻轻回答。"
        source = unit * 24  # 840 chars, no ASCII whitespace
        parts = badigadi_llm.split_failed_chunk(source)
        self.assertEqual(2, len(parts))
        first, second = parts
        self.assertEqual(source, first + second)
        self.assertNotIn(second[0], "”’！？。")
        self.assertEqual(first.count("“"), first.count("”"))
        self.assertEqual(second.count("“"), second.count("”"))

    def test_nested_and_mismatched_brackets_preserve_quote_balance(self):
        # Closing bracket directly at the only valid boundary must stay attached to left.
        only_quoted = "「" + "あ" * 210 + "。」" + "「" + "い" * 210 + "。」"
        q_first, q_second = badigadi_llm.split_failed_chunk(only_quoted)
        self.assertEqual(only_quoted, q_first + q_second)
        self.assertTrue(q_first.endswith("。」"))
        self.assertTrue(q_second.startswith("「"))

        # Exact midpoint lies on an inside-quote 。; outside-quote preference must pick 。」.
        prefer_outside = "「" + "あ" * 200 + "。" + "い" * 40 + "。」" + "「" + "う" * 205 + "。」"
        o_first, o_second = badigadi_llm.split_failed_chunk(prefer_outside)
        self.assertEqual(prefer_outside, o_first + o_second)
        self.assertTrue(o_first.endswith("。」"))
        self.assertEqual(o_first.count("「"), o_first.count("」"))

        # Nested 「(...。) ...。」 keeps both pairs balanced.
        nested = "「（注記。）最初の一文。二番目の一文。」彼は頷いた。"
        source = nested * 23
        first, second = badigadi_llm.split_failed_chunk(source)
        self.assertEqual(source, first + second)
        self.assertEqual(first.count("「"), first.count("」"))
        self.assertEqual(first.count("（"), first.count("）"))

        # Mismatched closer ')' inside 「...」 must not pop '」' and expose inner 。.
        mismatched = "「" + "あ" * 160 + ")" + "い" * 60 + "。" + "う" * 40 + "。」" + "え" * 210 + "。"
        m_first, m_second = badigadi_llm.split_failed_chunk(mismatched)
        self.assertEqual(mismatched, m_first + m_second)
        self.assertTrue(m_first.endswith("。」"))
        self.assertEqual(m_first.count("「"), m_first.count("」"))

        # Closing '」' unwinds an unclosed inner '（' so the outer boundary stays eligible.
        unclosed_inner = "「（" + "あ" * 200 + "。」" + "「" + "い" * 25 + "。" + "う" * 220 + "。」"
        u_first, u_second = badigadi_llm.split_failed_chunk(unclosed_inner)
        self.assertEqual(unclosed_inner, u_first + u_second)
        self.assertTrue(u_first.endswith("。」"))
        self.assertTrue(u_second.startswith("「"))

    def test_japanese_dialogue_turns_without_period_before_closing_bracket(self):
        turns = "「おはよう」「今日は雨だね」「傘を忘れないで」「ありがとう」" * 20  # 600 chars
        parts = badigadi_llm.split_failed_chunk(turns)
        self.assertEqual(2, len(parts))
        first, second = parts
        self.assertEqual(turns, first + second)
        self.assertTrue(first.endswith("」"))
        self.assertTrue(second.startswith("「"))

    def test_single_newline_fallback_and_paragraph_priority(self):
        # Single newline lines with no terminal punctuation split cleanly via Tier 3.
        lines = [f"Line {i:02d} without terminal mark here" for i in range(30)]
        single_nl = "\n".join(lines)
        first, second = badigadi_llm.split_failed_chunk(single_nl)
        self.assertEqual(single_nl, first + "\n" + second)
        self.assertGreaterEqual(len(first), 400)
        self.assertGreaterEqual(len(second), 400)

        # Paragraph break (\n\n) takes priority over a closer-to-midpoint sentence break.
        para_a = "Alpha sentence here. " * 22  # ~460 chars
        para_b = "Beta sentence here. " * 32   # ~640 chars
        two_para = para_a.strip() + "\n\n" + para_b.strip()
        p_first, p_second = badigadi_llm.split_failed_chunk(two_para)
        self.assertEqual(para_a.strip(), p_first)
        self.assertEqual(para_b.strip(), p_second)

    def test_latin_closing_quote_sentence_boundary(self):
        # Every sentence boundary sits after '." ' (closing quote between '.' and space).
        unit = 'He whispered, "Hold the lantern steady." '
        source = (unit * 24).strip()  # 983 chars
        first, second = badigadi_llm.split_failed_chunk(source)
        self.assertTrue(first.endswith('."'))
        self.assertEqual(source, first + " " + second)

    def test_single_long_cjk_monologue_inside_quotes_falls_back_to_sentence_boundary(self):
        inner = "長い旅の途中で、彼は古い橋を渡った。" * 40
        source = f"「{inner}」"
        parts = badigadi_llm.split_failed_chunk(source)
        self.assertEqual(2, len(parts))
        first, second = parts
        self.assertEqual(source, first + second)
        self.assertTrue(first.endswith("。"))

    def test_heading_before_cjk_paragraph_splits_while_latin_edge_paragraphs_stay_intact(self):
        cjk_body = "雨下在码头上，没有人说话。" * 50
        cjk_source = "第一章\n\n" + cjk_body
        cjk_parts = badigadi_llm.split_failed_chunk(cjk_source)
        self.assertEqual(2, len(cjk_parts))
        self.assertEqual(cjk_source, cjk_parts[0] + cjk_parts[1])

        # Multi-paragraph Latin with edge-only \n\n preserves paragraph-only behavior
        # required by Step 1 quote_continuation_fallback and open-quote recovery.
        latin_body = ("First sentence here. " * 60).strip()
        latin_source = "Chapter One\n\n" + latin_body + "\n\nEnd."
        self.assertEqual([], badigadi_llm.split_failed_chunk(latin_source))

        # English prose with stray corner brackets or a couple of kanji stays spaced-script.
        english_with_brackets = ("Tile sentence here. " * 25).strip() + " The sign read 「Closed.」"
        self.assertFalse(badigadi_llm._is_cjk_dense(english_with_brackets))
        self.assertEqual([], badigadi_llm.split_failed_chunk(english_with_brackets))

    def test_short_chunks_under_800_chars_cjk_default_and_latin_explicit_budget(self):
        short_latin = "First sentence here. " * 25  # 525 chars (#4772 repro)
        short_latin_paras = ("Alpha sentence here. " * 11).strip() + "\n\n" + ("Beta sentence here. " * 11).strip()
        short_zh = "雨下在码头上，没有人说话。" * 40  # 520 chars
        short_ja = "雨が降っていた。「行こう。」と彼は言った。" * 22  # 462 chars

        # Default floor preserves 800-char Step 1 boundary for spaced Latin text.
        self.assertEqual([], badigadi_llm.split_failed_chunk(short_latin))
        self.assertEqual([], badigadi_llm.split_failed_chunk(short_latin_paras))

        # CJK-dense chunks (roughly 1 token/char) halve down to 400 chars by default.
        for label, source in (("chinese_single_para", short_zh), ("japanese_single_para", short_ja)):
            with self.subTest(label=label):
                self.assertLess(len(source), 800)
                first, second = badigadi_llm.split_failed_chunk(source)
                self.assertGreaterEqual(len(first), 200)
                self.assertGreaterEqual(len(second), 200)
                self.assertEqual(source, first + second)

        # Callers under tight token budgets pass explicit minimum_chars=200 for Latin too.
        for label, source in (("latin_single_para", short_latin), ("latin_two_paras", short_latin_paras)):
            with self.subTest(label=label):
                first, second = badigadi_llm.split_failed_chunk(source, minimum_chars=200)
                self.assertGreaterEqual(len(first), 200)
                self.assertGreaterEqual(len(second), 200)
                self.assertEqual(source.split(), (first + " " + second).split())

    def test_exact_floor_boundaries_and_explicit_minimum_chars(self):
        # CJK default floor: exact 200 + 200 = 400 splits; 399 does not.
        exact_400 = ("あ" * 199 + "。") + ("い" * 199 + "。")
        self.assertEqual(400, len(exact_400))
        self.assertEqual([exact_400[:200], exact_400[200:]], badigadi_llm.split_failed_chunk(exact_400))
        self.assertEqual([], badigadi_llm.split_failed_chunk(exact_400[1:]))

        # CJK density threshold: exactly 50% CJK counts as CJK-dense; below 50% uses 400 floor.
        half_cjk = ("a" * 100 + "あ" * 99 + "。") + ("b" * 100 + "い" * 99 + "。")  # 198/400 < 50%
        self.assertFalse(badigadi_llm._is_cjk_dense(half_cjk))
        self.assertEqual([], badigadi_llm.split_failed_chunk(half_cjk))
        at_half_cjk = ("a" * 99 + "あ" * 100 + "。") + ("b" * 99 + "い" * 100 + "。")  # 200/400 == 50%
        self.assertTrue(badigadi_llm._is_cjk_dense(at_half_cjk))
        self.assertEqual([at_half_cjk[:200], at_half_cjk[200:]], badigadi_llm.split_failed_chunk(at_half_cjk))
        self.assertFalse(badigadi_llm._is_cjk_dense("   \n\t  "))

        # Asymmetric boundary: one side meets floor, the other does not -> refused.
        self.assertEqual([], badigadi_llm.split_failed_chunk("あ" * 250 + "。" + "い" * 198 + "。"))
        self.assertEqual([], badigadi_llm.split_failed_chunk("あ" * 198 + "。" + "い" * 250 + "。"))

        # Paragraph exact floor and whitespace-padded paragraph edges.
        para_400 = "a" * 400 + "\n\n" + "b" * 400
        self.assertEqual(["a" * 400, "b" * 400], badigadi_llm.split_failed_chunk(para_400))
        self.assertEqual([], badigadi_llm.split_failed_chunk("a" * 399 + "\n\n" + "b" * 400))
        self.assertEqual([], badigadi_llm.split_failed_chunk("a" * 400 + "\n\n" + "b" * 399))
        self.assertEqual([], badigadi_llm.split_failed_chunk(" " * 400 + "a\n\n" + "b" * 400))
        self.assertEqual([], badigadi_llm.split_failed_chunk("a" * 400 + "\n\nb" + " " * 400))

        # Explicit minimum_chars=1 works; <= 0 returns [].
        self.assertEqual(["A.", "B."], badigadi_llm.split_failed_chunk("A. B.", minimum_chars=1))
        short_latin = "First sentence here. " * 25
        self.assertEqual([], badigadi_llm.split_failed_chunk(short_latin, minimum_chars=400))
        self.assertEqual([], badigadi_llm.split_failed_chunk(short_latin, minimum_chars=0))
        self.assertEqual([], badigadi_llm.split_failed_chunk(short_latin, minimum_chars=-10))

    def test_unsplittable_and_below_floor_chunks_return_empty_and_terminate(self):
        for label, source in (
            ("tiny", "short text"),
            ("single_latin_sentence", "Word " * 200 + "end."),
            ("single_cjk_sentence", "静かな朝の光が石畳の道を照らしていた" * 30 + "。"),
            ("boundaryless_latin", "x" * 2000),
            ("boundaryless_cjk", "あ" * 2000),
            ("below_floor_latin", "Short sentence. " * 40),  # 640 chars < 800
            ("below_floor_cjk", "雨下在码头上，没有人说话。" * 22),  # 286 chars < 400
            ("whitespace_padded_tiny", " " * 300 + "短文。次文。" + " " * 300),
            ("whitespace_padded_left_only", " " * 250 + "短文。" + "あ" * 200 + "。"),
            ("whitespace_padded_right_only", "あ" * 200 + "。" + "短文。" + " " * 250),
        ):
            with self.subTest(label=label):
                self.assertEqual([], badigadi_llm.split_failed_chunk(source))

        cjk_long = "雨下在码头上，没有人说话。" * 100  # 1,300 chars
        cjk_leaves = _recursively_split(cjk_long)
        self.assertGreater(len(cjk_leaves), 2)
        self.assertTrue(all(len(leaf) < 400 for leaf in cjk_leaves))
        self.assertEqual(cjk_long, "".join(cjk_leaves))

        latin_long = ("First sentence here. " * 100).strip()  # 2,099 chars
        latin_leaves = _recursively_split(latin_long)
        self.assertGreater(len(latin_leaves), 2)
        self.assertTrue(all(len(leaf) < 800 for leaf in latin_leaves))
        self.assertEqual(latin_long.split(), " ".join(latin_leaves).split())


class SplitFailedChunkCallerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._log = str(Path(self._tmp.name) / "responses.log")

    def test_process_chunk_adaptively_recovers_single_cjk_and_budget_exhausted_short_latin(self):
        # Single CJK paragraph splits cleanly on ordinary failure.
        cjk = "雨下在码头上，没有人说话。" * 92
        first, second = badigadi_llm.split_failed_chunk(cjk)
        with patch_family(
            (badigadi_llm, generate_script),
            "process_chunk",
            side_effect=[[], [_chunk_entry(first)], [_chunk_entry(second)]],
        ) as process:
            entries, split = badigadi_llm.process_chunk_adaptively(
                object(), "fixture", cjk, 1, 1, badigadi_llm.LLMGenParams(),
                previous_entries=[_chunk_entry("Earlier.")],
            )
        self.assertTrue(split)
        self.assertEqual([_chunk_entry(first), _chunk_entry(second)], entries)
        self.assertEqual(
            [_chunk_entry("Earlier."), _chunk_entry(first)],
            process.call_args_list[2].kwargs["previous_entries"],
        )
        self.assertTrue(badigadi_llm.validate_chunk_quality(cjk, entries)["passed"])

        # Sub-800-char Latin chunk splits when budget-exhausted (context_budget or length),
        # but does NOT split on ordinary quality failure.
        short_latin = ("First sentence here. " * 25).strip()  # 524 chars
        s_first, s_second = badigadi_llm.split_failed_chunk(short_latin, minimum_chars=200)

        for reason in ({"error_category": "context_budget"}, {"finish_reason": "length"}):
            with self.subTest(reason=reason):
                def fake_process(*args, _reason=reason, **kwargs):
                    chunk = args[2]
                    if chunk == short_latin:
                        if kwargs.get("attempt_observer"):
                            kwargs["attempt_observer"](dict(_reason))
                        return []
                    return [_chunk_entry(chunk)]

                with patch_family((badigadi_llm, generate_script), "process_chunk", side_effect=fake_process):
                    entries, split = badigadi_llm.process_chunk_adaptively(
                        object(), "fixture", short_latin, 1, 1, badigadi_llm.LLMGenParams(),
                    )
                self.assertTrue(split)
                self.assertEqual([_chunk_entry(s_first), _chunk_entry(s_second)], entries)

        # Ordinary non-budget failure on <800-char Latin keeps the 800-char floor.
        with patch_family((badigadi_llm, generate_script), "process_chunk", return_value=[]) as process:
            entries, split = badigadi_llm.process_chunk_adaptively(
                object(), "fixture", short_latin, 1, 1, badigadi_llm.LLMGenParams(),
            )
        self.assertEqual([], entries)
        self.assertFalse(split)
        self.assertEqual(1, process.call_count)

    def test_three_pass_segment_chunk_adaptively_preserves_cjk_offsets_and_recombines(self):
        cjk = "雨が静かに降っていた。石畳の道が濡れていた。" * 25  # 550 chars, single paragraph
        first, second = badigadi_llm.split_failed_chunk(cjk)
        self.assertEqual(cjk, first + second)

        calls = []

        def create(**kwargs):
            prompt = kwargs["messages"][-1]["content"]
            calls.append(prompt)
            if len(calls) == 1:
                content = '[{"type":'
                finish = "length"
            elif first in prompt:
                content = json.dumps([{"type": "NARRATOR", "text": first}], ensure_ascii=False)
                finish = "stop"
            else:
                content = json.dumps([{"type": "NARRATOR", "text": second}], ensure_ascii=False)
                finish = "stop"
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)],
                usage=None,
            )

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        params = generate_script.LLMGenParams(
            segmentation="llm", temperature=0, structured_output="off", api_retry_limit=0,
            max_tokens=1500, hard_max_tokens=1500,
        )
        resolution = []
        attempts = []
        with patch_family(
            (badigadi_artifacts, badigadi_llm, generate_script),
            "get_response_log_path",
            return_value=self._log,
        ), contextlib.redirect_stdout(io.StringIO()):
            rows = tp.segment_chunk_adaptively(
                client, "fixture", cjk, params,
                resolution_sink=resolution, attempt_sink=attempts,
            )
        self.assertEqual(["adaptive_split"], resolution)
        self.assertEqual([{"type": "NARRATOR", "text": first}, {"type": "NARRATOR", "text": second}], rows)
        self.assertEqual(cjk, "".join(row["text"] for row in rows))

        # Verify piece_start/piece_end offsets slice the exact original chunk with leading whitespace.
        padded = "  \u3000" + cjk + "\n"
        padded_attempts = []
        fail_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **_: SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="not json"), finish_reason="stop")],
                usage=None,
            )
        )))
        with patch_family(
            (badigadi_artifacts, badigadi_llm, generate_script),
            "get_response_log_path",
            return_value=self._log,
        ), contextlib.redirect_stdout(io.StringIO()):
            tp.segment_chunk_adaptively(
                fail_client, "fixture", padded, params, attempt_sink=padded_attempts,
            )
        self.assertEqual(3, len(padded_attempts))
        self.assertEqual(first, padded[padded_attempts[1]["piece_start"]:padded_attempts[1]["piece_end"]])
        self.assertEqual(second, padded[padded_attempts[2]["piece_start"]:padded_attempts[2]["piece_end"]])

    def test_review_batch_and_persona_evidence_split_short_and_cjk_chunks(self):
        # Review caller: sub-800-char Latin entry splits via minimum_chars=200 and recombines.
        short_latin = ("First sentence here. " * 25).strip()  # 524 chars
        latin_first, latin_second = badigadi_llm.split_failed_chunk(short_latin, minimum_chars=200)
        review_replies = iter([
            ('[{"speaker":', "length"),
            (json.dumps([_chunk_entry(latin_first)]), "stop"),
            (json.dumps([_chunk_entry(latin_second)]), "stop"),
        ])

        def review_create(**_kwargs):
            content, finish = next(review_replies)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)],
                usage=None,
            )

        review_client = SimpleNamespace(
            switched=True,
            chat=SimpleNamespace(completions=SimpleNamespace(create=review_create)),
        )
        review_params = generate_script.LLMGenParams(max_tokens=1000, hard_max_tokens=1000, temperature=0)
        with patch_family(
            (badigadi_artifacts, badigadi_llm, generate_script),
            "get_response_log_path",
            return_value=self._log,
        ), contextlib.redirect_stdout(io.StringIO()):
            reviewed = review_script.review_batch(
                review_client, "fixture", [_chunk_entry(short_latin)], 1, 1, review_params, max_retries=0,
            )
        self.assertIsNotNone(reviewed)
        self.assertEqual(short_latin.split(), " ".join(entry["text"] for entry in reviewed).split())

        # Persona evidence caller: single unspaced CJK paragraph AND sub-800 Latin both split cleanly.
        cjk = "雨下在码头上，没有人说话。" * 40  # 520 chars, single paragraph
        first, second = badigadi_llm.split_failed_chunk(cjk)
        self.assertEqual(cjk, first + second)
        for source, expected_parts in ((cjk, (first, second)), (short_latin, (latin_first, latin_second))):
            with self.subTest(prefix=source[:10]):
                seen_prompts = []

                def fake_call_object(client, model, system, prompt, params,
                                     _seen=seen_prompts, _parts=expected_parts, **kwargs):
                    _seen.append(prompt)
                    observer = kwargs.get("attempt_observer")
                    if len(_seen) == 1:
                        if observer:
                            observer({"finish_reason": "length", "error_category": "context_budget"})
                        return None
                    return {"description": "Calm narrator.", "ref_text": _parts[0][:20]}

                persona_client = SimpleNamespace(switched=True)
                persona_params = generate_script.LLMGenParams(max_tokens=400, temperature=0)
                with patch_family(
                    (elinalise_persona_llm, badigadi_llm, generate_script),
                    "call_llm_for_object",
                    side_effect=fake_call_object,
                ):
                    persona = elinalise_persona_llm.request_persona_with_evidence(
                        persona_client, "fixture", "System.",
                        lambda parts: "\n".join(text for _, text in parts),
                        [("sample_lines", source)],
                        persona_params, "PERSONA SPLIT",
                    )
                self.assertIsInstance(persona, dict)
                self.assertEqual(expected_parts[0], seen_prompts[1])
                self.assertEqual(expected_parts[1], seen_prompts[2])


if __name__ == "__main__":
    unittest.main()
