"""Cut German „…“ speeches that keep their closing “ or opening „ mark (#3790). Synthetic text only."""
import contextlib
import copy
import io
import json
import unittest
from types import SimpleNamespace as Box

import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams


def _params(segmentation="auto", *, model_system=False):
    params = LLMGenParams(
        segmentation=segmentation,
        quoted_must_be_spoken=True,
        unquoted_must_be_narrator=True,
        system_prompt="s",
        user_prompt_template="{chunk}",
        max_tokens=4000,
        temperature=0.0,
        model_system=model_system,
    )
    if segmentation == "auto":
        params.auto_quote_roles = worker.get_auto_quote_policy(worker.NATIVE_AUTO_QUOTE_PLAN)
    return params


def _run_segment(chunk, analysis, reply_rows, *, segmentation="auto", model_system=False):
    calls = []

    def create(**request):
        calls.append(request)
        message = Box(content=json.dumps(reply_rows))
        return Box(choices=[Box(message=message, finish_reason="stop")], usage=None)

    client = Box(chat=Box(completions=Box(create=create)))
    with contextlib.redirect_stdout(io.StringIO()):
        result = worker.segment_chunk_adaptively(
            client, "m", chunk, _params(segmentation, model_system=model_system), quote_analysis=analysis,
        )
    return len(calls), result


class GermanCutClosingMarkTests(unittest.TestCase):
    def test_issue_3790_repro_all_five_conventions_accept_in_one_request(self):
        for opener, closer in ("“”", "„“", "«»", "»«", "「」"):
            chunks = [f"Mara turned. {opener}Wait for me", f"by the gate.{closer} He left."]
            analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
            rows = [{"type": "SPOKEN", "text": f"by the gate.{closer}"}, {"type": "NARRATOR", "text": "He left."}]
            with self.subTest(convention=opener + closer):
                calls, result = _run_segment(chunks[1], analysis, rows, segmentation="auto")
                self.assertEqual(1, calls)
                self.assertTrue(result)
                if opener + closer == "„“":
                    self.assertEqual(
                        [{"type": "SPOKEN", "text": "by the gate."}, {"type": "NARRATOR", "text": "He left."}],
                        result,
                    )

    def test_german_cut_closing_mark_accepted_across_auto_llm_lexical_and_direct_gate(self):
        chunks = ["Mara turned. „Wait for me", "by the gate.“ He left."]
        rows = [{"type": "SPOKEN", "text": "by the gate.“"}, {"type": "NARRATOR", "text": "He left."}]
        for seg in ("auto", "llm", "lexical"):
            analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=(seg == "auto")))[1]
            with self.subTest(segmentation=seg):
                calls, result = _run_segment(chunks[1], analysis, rows, segmentation=seg)
                self.assertEqual(1, calls)
                self.assertTrue(result)
                snapshot = copy.deepcopy(rows)
                report = pq.validate_segment_quality(
                    chunks[1], rows, quote_analysis=analysis, auto_quote_roles=(seg == "auto"),
                )
                self.assertEqual(rows, snapshot)  # Rule 17: inputs untouched
                self.assertTrue(report["passed"], report["findings"])

    def test_german_cut_closing_mark_variants_split_trailing_comma_reopened_system_and_multiline(self):
        # 1. Carried speech split across two SPOKEN rows; second row keeps “
        chunks_split = ["Mara turned. „Wait for me", "by the gate. Stay still.“ He left."]
        a_split = list(pq.iter_chunk_quote_analyses(chunks_split, auto_quote_roles=True))[1]
        rows_split = [
            {"type": "SPOKEN", "text": "by the gate."},
            {"type": "SPOKEN", "text": "Stay still.“"},
            {"type": "NARRATOR", "text": "He left."},
        ]
        self.assertTrue(pq.validate_segment_quality(
            chunks_split[1], rows_split, quote_analysis=a_split, auto_quote_roles=True,
        )["passed"])
        spelled = pq.get_book_spelled_rows(chunks_split[1], rows_split, a_split)
        self.assertEqual("Stay still.", spelled[1]["text"])

        # 2. Trailing comma after closing “ (German reporting tag: „by the gate“, sagte er.)
        chunks_tag = ["Mara sagte: „Warte", "am Tor“, rief sie."]
        a_tag = list(pq.iter_chunk_quote_analyses(chunks_tag, auto_quote_roles=True))[1]
        rows_tag = [{"type": "SPOKEN", "text": "am Tor“"}, {"type": "NARRATOR", "text": ", rief sie."}]
        self.assertTrue(pq.validate_segment_quality(
            chunks_tag[1], rows_tag, quote_analysis=a_tag, auto_quote_roles=True,
        )["passed"])

        # 3. Reopened multi-paragraph carried speech keeping leading „ and/or closing “
        chunks_reopen = ["Mara turned. „First paragraph", "still going.\n\n„Second paragraph.“ He left."]
        a_reopen = list(pq.iter_chunk_quote_analyses(chunks_reopen, auto_quote_roles=True))[1]
        for second_text in ("Second paragraph.“", "„Second paragraph.", "„Second paragraph.“"):
            rows_reopen = [
                {"type": "SPOKEN", "text": "still going."},
                {"type": "SPOKEN", "text": second_text},
                {"type": "NARRATOR", "text": "He left."},
            ]
            with self.subTest(reopened=second_text):
                self.assertTrue(pq.validate_segment_quality(
                    chunks_reopen[1], rows_reopen, quote_analysis=a_reopen, auto_quote_roles=True,
                )["passed"])

        # 4. Carried German speech with model_system=True and SYSTEM row
        chunks_sys = ["Mara turned. „Wait for me", "by the gate.“\n\n[Quest updated.]\n\nHe left."]
        a_sys = list(pq.iter_chunk_quote_analyses(chunks_sys, auto_quote_roles=True))[1]
        rows_sys = [
            {"type": "SPOKEN", "text": "by the gate.“"},
            {"type": "SYSTEM", "text": "[Quest updated.]"},
            {"type": "NARRATOR", "text": "He left."},
        ]
        self.assertTrue(pq.validate_segment_quality(
            chunks_sys[1], rows_sys, quote_analysis=a_sys, auto_quote_roles=True, model_system=True,
        )["passed"])

        # 5. Wrapped line inside carried speech where reply collapsed newline to space
        chunks_wrap = ["Mara turned. „Wait for me", "by the\ngate.“ He left."]
        a_wrap = list(pq.iter_chunk_quote_analyses(chunks_wrap, auto_quote_roles=True))[1]
        rows_wrap = [{"type": "SPOKEN", "text": "by the gate.“"}, {"type": "NARRATOR", "text": "He left."}]
        self.assertTrue(pq.validate_segment_quality(
            chunks_wrap[1], rows_wrap, quote_analysis=a_wrap, auto_quote_roles=True,
        )["passed"])

        # 6. Hand-built analysis without outer_quote_closers still resolves carried closer
        bare = {k: v for k, v in a_split.items() if k != "outer_quote_closers"}
        self.assertTrue(pq.validate_segment_quality(
            chunks_split[1], rows_split, quote_analysis=bare, auto_quote_roles=True,
        )["passed"])

    def test_spelling_differences_in_preceding_rows_keep_the_cut_closer_in_place(self):
        for source, reply in (
            ("Warte — wirklich!", "Warte - wirklich!"),
            ("Warte … wirklich!", "Warte ... wirklich!"),
            ("rück die Kiste!", "Rück die Kiste!"),
            ("bis zum Tor!", "bis zum Tor !"),
            ("bis zum Tor.", "bis zum Tor ."),
            ("Warte,", "Warte ,"),
        ):
            chunks = ["Mara sagte: „Geh nicht", f"{source} Es ist spät. Jetzt komm.“ Sie ging."]
            rows = [
                {"type": "SPOKEN", "text": reply},
                {"type": "SPOKEN", "text": "Es ist spät."},
                {"type": "SPOKEN", "text": "Jetzt komm.“"},
                {"type": "NARRATOR", "text": "Sie ging."},
            ]
            for mode in ("auto", "llm", "lexical"):
                analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=(mode == "auto")))[1]
                with self.subTest(reply=reply, mode=mode):
                    calls, result = _run_segment(chunks[1], analysis, rows, segmentation=mode)
                    self.assertEqual(1, calls)
                    self.assertEqual("Jetzt komm." if mode == "auto" else "Jetzt komm.“", result[2]["text"])

    def test_repeated_narration_cannot_undo_an_earlier_verified_closer(self):
        chunks = ["Mara sagte: „Warte", "Dann geh.“ sie ging. Sie ging."]
        rows = [
            {"type": "SPOKEN", "text": "Dann geh.“"},
            {"type": "NARRATOR", "text": "Sie ging."},
            {"type": "NARRATOR", "text": "Sie ging."},
        ]
        for mode in ("auto", "llm", "lexical"):
            analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=(mode == "auto")))[1]
            with self.subTest(mode=mode):
                calls, result = _run_segment(chunks[1], analysis, rows, segmentation=mode)
                self.assertEqual(1, calls)
                expected = copy.deepcopy(rows)
                if mode == "auto":
                    expected[0]["text"] = "Dann geh."
                self.assertEqual(expected, result)

    def test_cut_closer_with_optional_inner_marks_omitted(self):
        for left, right in (("‚", "‘"), ("‹", "›")):
            chunks = ["Ada sagte: „Bitte", f"Frag {left}Ada{right}. Aber jetzt.“ Theo nickte."]
            rows = [
                {"type": "SPOKEN", "text": "Frag Ada."},
                {"type": "SPOKEN", "text": "Aber jetzt.“"},
                {"type": "NARRATOR", "text": "Theo nickte."},
            ]
            for mode in ("auto", "llm", "lexical"):
                with self.subTest(inner=left + right, mode=mode):
                    analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=(mode == "auto")))[1]
                    calls, result = _run_segment(chunks[1], analysis, rows, segmentation=mode)
                    expected = rows if mode != "auto" else [rows[0], {**rows[1], "text": "Aber jetzt."}, rows[2]]
                    self.assertEqual(1, calls)
                    self.assertEqual(expected, result)

    def test_punctuation_variant_in_the_marked_row_still_binds_the_right_repeat(self):
        chunks = ["Ada sagte: „Bitte", "Komm — jetzt. Komm — jetzt.“ Theo nickte."]
        for mode in ("auto", "llm", "lexical"):
            analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=(mode == "auto")))[1]
            marked = {"type": "SPOKEN", "text": "Komm - jetzt.“"}
            plain = {"type": "SPOKEN", "text": "Komm - jetzt."}
            narrator = {"type": "NARRATOR", "text": "Theo nickte."}
            with self.subTest(mode=mode):
                calls, result = _run_segment(chunks[1], analysis, [plain, marked, narrator], segmentation=mode)
                self.assertEqual(1, calls)
                self.assertEqual([plain, plain if mode == "auto" else marked, narrator], result)
                calls, result = _run_segment(chunks[1], analysis, [marked, plain, narrator], segmentation=mode)
                self.assertEqual(2, calls)
                self.assertFalse(result)

    def test_changed_punctuation_before_the_closer_stops_alignment(self):
        chunks = ["Ada sagte: „Bitte", "Komm schon! Geh jetzt.“ Theo nickte."]
        rows = [
            {"type": "SPOKEN", "text": "Komm schon."},
            {"type": "SPOKEN", "text": "Geh jetzt.“"},
            {"type": "NARRATOR", "text": "Theo nickte."},
        ]
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
        self.assertIs(rows, pq.get_book_spelled_rows(chunks[1], rows, analysis))
        self.assertFalse(pq.validate_segment_quality(chunks[1], rows, quote_analysis=analysis)["passed"])

    def test_verified_closer_does_not_excuse_a_wrong_role_earlier_in_the_speech(self):
        chunks = ["Ada sagte: „Bitte", "Komm schon. Geh jetzt.“ Theo nickte."]
        rows = [
            {"type": "NARRATOR", "text": "Komm schon."},
            {"type": "SPOKEN", "text": "Geh jetzt.“"},
            {"type": "NARRATOR", "text": "Theo nickte."},
        ]
        for auto in (False, True):
            with self.subTest(auto=auto):
                analysis = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=auto))[1]
                self.assertEqual("Geh jetzt.", pq.get_book_spelled_rows(chunks[1], rows, analysis)[1]["text"])
                report = pq.validate_segment_quality(chunks[1], rows, quote_analysis=analysis, auto_quote_roles=auto)
                self.assertFalse(report["passed"])

    def test_book_spelling_that_restores_the_german_closer_still_leaves_it_out_of_speech(self):
        chunks = ["Ada sagte: „Bitte", "Komm jetzt.“ Theo nickte."]
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
        # With a supplied span, book spelling changes the reply's straight quote to “.
        analysis = {**analysis, "auto_quote_spans": [(-1, chunks[1].index("“"), "SPOKEN")]}
        rows = [{"type": "SPOKEN", "text": 'Komm jetzt."'}, {"type": "NARRATOR", "text": "Theo nickte."}]
        spelled = pq.get_book_spelled_rows(chunks[1], rows, analysis)
        self.assertEqual([{"type": "SPOKEN", "text": "Komm jetzt."}, rows[1]], spelled)
        self.assertEqual('Komm jetzt."', rows[0]["text"])

    def test_wrapped_row_before_exact_repeat_keeps_both_rows_in_order(self):
        repeated_rows = [
            {"type": "SPOKEN", "text": "am Tor."},
            {"type": "SPOKEN", "text": "am Tor.“"},
            {"type": "NARRATOR", "text": "Sie ging."},
        ]
        for first in ("am\nTor.", "am Tor.", "Am Tor."):
            repeated = ["Mara sagte: „Warte", f"{first} am Tor.“ Sie ging."]
            for mode in ("auto", "llm", "lexical"):
                analysis = list(pq.iter_chunk_quote_analyses(repeated, auto_quote_roles=(mode == "auto")))[1]
                with self.subTest(first=first, mode=mode):
                    calls, result = _run_segment(repeated[1], analysis, repeated_rows, segmentation=mode)
                    self.assertEqual(1, calls)
                    expected = copy.deepcopy(repeated_rows)
                    if mode == "auto":
                        expected[1]["text"] = "am Tor."
                    self.assertEqual(expected, result)
                    misplaced = [repeated_rows[1], repeated_rows[0], repeated_rows[2]]
                    calls, result = _run_segment(repeated[1], analysis, misplaced, segmentation=mode)
                    self.assertEqual(2, calls)
                    self.assertFalse(result)

    def test_german_cut_opening_mark_at_chunk_end_is_stripped_and_accepted(self):
        chunks = ["Mara turned. „Wait for me", "by the gate.“ He left."]
        a0 = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))[0]
        rows0 = [{"type": "NARRATOR", "text": "Mara turned."}, {"type": "SPOKEN", "text": "„Wait for me"}]
        snapshot = copy.deepcopy(rows0)
        spelled = pq.get_book_spelled_rows(chunks[0], rows0, a0)
        self.assertEqual(rows0, snapshot)
        self.assertEqual("Wait for me", spelled[1]["text"])
        self.assertTrue(pq.validate_segment_quality(
            chunks[0], rows0, quote_analysis=a0, auto_quote_roles=True,
        )["passed"])
        self.assertTrue(pq.validate_segment_quality(
            chunks[0], rows0, quote_analysis=a0, auto_quote_roles=False,
        )["passed"])

        # Multi-paragraph unclosed German speech at chunk end
        chunks_mp = ["He left. „Para one.\n\n„Para two", "ends here.“ She ran."]
        a_mp = list(pq.iter_chunk_quote_analyses(chunks_mp, auto_quote_roles=True))[0]
        rows_mp = [
            {"type": "NARRATOR", "text": "He left."},
            {"type": "SPOKEN", "text": "„Para one."},
            {"type": "SPOKEN", "text": "„Para two"},
        ]
        self.assertTrue(pq.validate_segment_quality(
            chunks_mp[0], rows_mp, quote_analysis=a_mp, auto_quote_roles=True,
        )["passed"])

        # Chunk with BOTH a carried closing “ AND an unclosed opening „
        chunks_both = [
            "Mara turned. „Wait for me",
            "by the gate.“ He called. „Come",
            "back soon.“ She ran.",
        ]
        a_mid = list(pq.iter_chunk_quote_analyses(chunks_both, auto_quote_roles=True))[1]
        rows_mid = [
            {"type": "SPOKEN", "text": "by the gate.“"},
            {"type": "NARRATOR", "text": "He called."},
            {"type": "SPOKEN", "text": "„Come"},
        ]
        self.assertTrue(pq.validate_segment_quality(
            chunks_both[1], rows_mid, quote_analysis=a_mid, auto_quote_roles=True,
        )["passed"])
        spelled_mid = pq.get_book_spelled_rows(chunks_both[1], rows_mid, a_mid)
        self.assertEqual("by the gate.", spelled_mid[0]["text"])
        self.assertEqual("Come", spelled_mid[2]["text"])

    def test_cut_opener_does_not_remove_the_opener_of_an_earlier_complete_quote(self):
        chunks = ["Mara sagte: „Warte", "am\nTor.“ Sie rief: „am Tor.“ Dann sagte sie: „Ich", "komme.“"]
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
        rows = [
            {"type": "SPOKEN", "text": "am Tor.“"},
            {"type": "NARRATOR", "text": "Sie rief:"},
            {"type": "SPOKEN", "text": "„am Tor.“"},
            {"type": "NARRATOR", "text": "Dann sagte sie:"},
            {"type": "SPOKEN", "text": "„Ich"},
        ]
        spelled = pq.get_book_spelled_rows(chunks[1], rows, analysis)
        self.assertEqual("am Tor.", spelled[0]["text"])
        self.assertEqual("„am Tor.“", spelled[2]["text"])
        self.assertEqual("Ich", spelled[4]["text"])

    def test_cut_opener_after_speech_with_a_different_closer(self):
        mixed = ["Mara sagte: „Warte", "am Tor.” Dann sagte sie: „Ich komme", "gleich.“"]
        mixed_rows = [
            {"type": "SPOKEN", "text": "am Tor."},
            {"type": "NARRATOR", "text": "Dann sagte sie:"},
            {"type": "SPOKEN", "text": "„Ich komme"},
        ]
        for mode in ("auto", "llm", "lexical"):
            analysis = list(pq.iter_chunk_quote_analyses(mixed, auto_quote_roles=(mode == "auto")))[1]
            bare = {k: v for k, v in analysis.items() if k != "outer_quote_closers"}
            expected = copy.deepcopy(mixed_rows)
            if mode == "auto":
                expected[2]["text"] = "Ich komme"
            for info in (analysis, bare):
                with self.subTest(mode=mode, has_offsets="outer_quote_closers" in info):
                    calls, result = _run_segment(mixed[1], info, mixed_rows, segmentation=mode)
                    self.assertEqual(1, calls)
                    self.assertEqual(expected, result)

    def test_german_inch_mark_inside_carried_speech_is_preserved_not_stripped(self):
        chunks = ["Mara turned. „The board is", "6“ wide.“ He left."]
        a1 = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))[1]
        rows = [
            {"type": "SPOKEN", "text": "6“"},
            {"type": "SPOKEN", "text": "wide.“"},
            {"type": "NARRATOR", "text": "He left."},
        ]
        spelled = pq.get_book_spelled_rows(chunks[1], rows, a1)
        self.assertEqual("6“", spelled[0]["text"])  # inch mark stays intact
        self.assertEqual("wide.", spelled[1]["text"])  # carried closer stripped
        self.assertTrue(pq.validate_segment_quality(
            chunks[1], rows, quote_analysis=a1, auto_quote_roles=True,
        )["passed"])

    def test_english_and_non_german_opening_mark_never_treated_as_closer(self):
        # English “…” cut speech: initial_outer_opener is “ (NOT „), so trailing “ MUST fail!
        en_chunks = ["Mara turned. “Wait for me", "by the gate.” He said, “Come.”"]
        en_a1 = list(pq.iter_chunk_quote_analyses(en_chunks, auto_quote_roles=True))[1]
        en_bad = [
            {"type": "SPOKEN", "text": "by the gate.“"},
            {"type": "NARRATOR", "text": "He said,"},
            {"type": "SPOKEN", "text": "Come."},
        ]
        self.assertIs(en_bad, pq.get_book_spelled_rows(en_chunks[1], en_bad, en_a1))
        self.assertFalse(pq.validate_segment_quality(
            en_chunks[1], en_bad, quote_analysis=en_a1, auto_quote_roles=True,
        )["passed"])

        # English speech where reply wrongly attaches next speech's opening “ onto SPOKEN
        en_swallow = ["Mara turned. “Wait for me", "by the gate.” “Come.”"]
        en_a2 = list(pq.iter_chunk_quote_analyses(en_swallow, auto_quote_roles=True))[1]
        bad_swallow = [{"type": "SPOKEN", "text": "by the gate. “"}, {"type": "SPOKEN", "text": "Come."}]
        self.assertFalse(pq.validate_segment_quality(
            en_swallow[1], bad_swallow, quote_analysis=en_a2, auto_quote_roles=True,
        )["passed"])

        # Non-cut German chunk (initial_depth=0): direct gate does not strip arbitrary “
        uncut_src = "He left. „Come back,“ she called."
        uncut_a = pq.analyze_outer_quote_regions(uncut_src, auto_quote_roles=True, earlier_reading=False)
        uncut_rows = [
            {"type": "NARRATOR", "text": "He left."},
            {"type": "SPOKEN", "text": "Come back,“"},
            {"type": "NARRATOR", "text": "she called."},
        ]
        self.assertIs(uncut_rows, pq.get_book_spelled_rows(uncut_src, uncut_rows, uncut_a))
        self.assertFalse(pq.validate_segment_quality(
            uncut_src, uncut_rows, quote_analysis=uncut_a, auto_quote_roles=False,
        )["passed"])

    def test_negative_cases_mixed_narration_wrong_role_later_quote_mid_speech_and_empty_body(self):
        chunks = ["Mara turned. „Wait for me", "by the gate.“ He left. „Come back,“ she said."]
        a1 = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True))[1]

        # 1. Mixed speech + narration in SPOKEN row MUST fail
        mixed_rows = [
            {"type": "SPOKEN", "text": "by the gate.“ He left."},
            {"type": "SPOKEN", "text": "Come back,"},
            {"type": "NARRATOR", "text": "she said."},
        ]
        self.assertFalse(pq.validate_segment_quality(
            chunks[1], mixed_rows, quote_analysis=a1, auto_quote_roles=True,
        )["passed"])

        # 2. Swallowed narration + second speech ending in “ MUST fail
        swallowed = [
            {"type": "SPOKEN", "text": "by the gate.“ He left. „Come back,“"},
            {"type": "NARRATOR", "text": "she said."},
        ]
        self.assertFalse(pq.validate_segment_quality(
            chunks[1], swallowed, quote_analysis=a1, auto_quote_roles=True,
        )["passed"])

        # 3. Wrong role (NARRATOR keeping “) MUST fail and never be stripped
        wrong_role = [
            {"type": "NARRATOR", "text": "by the gate.“"},
            {"type": "NARRATOR", "text": "He left."},
            {"type": "SPOKEN", "text": "Come back,"},
            {"type": "NARRATOR", "text": "she said."},
        ]
        self.assertIs(wrong_role, pq.get_book_spelled_rows(chunks[1], wrong_role, a1))
        self.assertFalse(pq.validate_segment_quality(
            chunks[1], wrong_role, quote_analysis=a1, auto_quote_roles=True,
        )["passed"])

        # 4. Later UNCUT speech keeping “ or „ (not the cut boundary mark) is NOT stripped by cut rule
        later_kept = [
            {"type": "SPOKEN", "text": "by the gate."},
            {"type": "NARRATOR", "text": "He left."},
            {"type": "SPOKEN", "text": "Come back,“"},
            {"type": "NARRATOR", "text": "she said."},
        ]
        self.assertIs(later_kept, pq.get_book_spelled_rows(chunks[1], later_kept, a1))
        self.assertFalse(pq.validate_segment_quality(
            chunks[1], later_kept, quote_analysis=a1, auto_quote_roles=False,
        )["passed"])
        later_open_kept = [
            {"type": "SPOKEN", "text": "by the gate."},
            {"type": "NARRATOR", "text": "He left."},
            {"type": "SPOKEN", "text": "„Come back,"},
            {"type": "NARRATOR", "text": "she said."},
        ]
        self.assertIs(later_open_kept, pq.get_book_spelled_rows(chunks[1], later_open_kept, a1))
        self.assertFalse(pq.validate_segment_quality(
            chunks[1], later_open_kept, quote_analysis=a1, auto_quote_roles=False,
        )["passed"])

        # 5. Mid-speech chunk with NO closer at all: hallucinated “ is NOT stripped
        mid_chunks = ["Mara turned. „Wait for me", "by the gate until dark", "with a lantern.“ He left."]
        a_mid = list(pq.iter_chunk_quote_analyses(mid_chunks, auto_quote_roles=True))[1]
        hallucinated = [{"type": "SPOKEN", "text": "by the gate until dark“"}]
        self.assertIs(hallucinated, pq.get_book_spelled_rows(mid_chunks[1], hallucinated, a_mid))

        # 5b. Hallucinated “ on an earlier split SPOKEN row (not at carried closer) MUST fail
        split_chunks = ["Mara turned. „Wait for me", "by the gate.“ He left."]
        a_sp = list(pq.iter_chunk_quote_analyses(split_chunks, auto_quote_roles=True))[1]
        early_halluc = [
            {"type": "SPOKEN", "text": "by the“"},
            {"type": "SPOKEN", "text": "gate."},
            {"type": "NARRATOR", "text": "He left."},
        ]
        self.assertIs(early_halluc, pq.get_book_spelled_rows(split_chunks[1], early_halluc, a_sp))
        self.assertFalse(pq.validate_segment_quality(
            split_chunks[1], early_halluc, quote_analysis=a_sp, auto_quote_roles=True,
        )["passed"])

        # 6. Bare closer “ (at index 0 or standalone row at carried_close): never stripped to empty, and standalone row fails
        zero_chunks = ["Mara turned. „Wait for me.", "“ He left."]
        a_zero = list(pq.iter_chunk_quote_analyses(zero_chunks, auto_quote_roles=True))[1]
        self.assertEqual((None, ()), pq._get_german_cut_boundary_marks(zero_chunks[1], a_zero))
        bare_mark = [{"type": "SPOKEN", "text": "“"}, {"type": "NARRATOR", "text": "He left."}]
        self.assertIs(bare_mark, pq.get_book_spelled_rows(zero_chunks[1], bare_mark, a_zero))
        bare_row = [
            {"type": "SPOKEN", "text": "by the gate."},
            {"type": "SPOKEN", "text": "“"},
            {"type": "NARRATOR", "text": "He left."},
        ]
        self.assertIs(bare_row, pq.get_book_spelled_rows(split_chunks[1], bare_row, a_sp))
        self.assertFalse(pq.validate_segment_quality(
            split_chunks[1], bare_row, quote_analysis=a_sp, auto_quote_roles=True,
        )["passed"])

        # 6b. Nested „secret“ inside an unclosed carried speech (no carried closer) is NOT stripped
        nested_mid = ["Mara turned. „He told me", "about the „secret“ plan", "yesterday.“ He left."]
        a_nested = list(pq.iter_chunk_quote_analyses(nested_mid, auto_quote_roles=True))[1]
        nested_rows = [
            {"type": "SPOKEN", "text": "about the"},
            {"type": "SPOKEN", "text": "„secret“ plan"},
        ]
        self.assertIs(nested_rows, pq.get_book_spelled_rows(nested_mid[1], nested_rows, a_nested))

        # 6c. Repeated unclosed German opener after an earlier paired speech strips only the cut opener
        rep_chunks = ["He said, „Go.“ Then „Go", "away.“ She stayed."]
        a_rep = list(pq.iter_chunk_quote_analyses(rep_chunks, auto_quote_roles=True))[0]
        rep_rows = [
            {"type": "NARRATOR", "text": "He said,"},
            {"type": "SPOKEN", "text": "Go."},
            {"type": "NARRATOR", "text": "Then"},
            {"type": "SPOKEN", "text": "„Go"},
        ]
        rep_spelled = pq.get_book_spelled_rows(rep_chunks[0], rep_rows, a_rep)
        self.assertEqual("Go", rep_spelled[3]["text"])
        self.assertTrue(pq.validate_segment_quality(
            rep_chunks[0], rep_rows, quote_analysis=a_rep, auto_quote_roles=True,
        )["passed"])

        # 6d. Boundary-mark guards reject non-German openers, zero depths, paired-only closers, and non-“ closers
        self.assertEqual((None, ()), pq._get_german_cut_boundary_marks(
            "by the gate.“ He left.",
            {"initial_depth": 1, "initial_outer_opener": "“", "outer_quote_closers": [12]},
        ))
        self.assertEqual((None, ()), pq._get_german_cut_boundary_marks(
            "He said, “Wait for „me",
            {"final_depth": 1, "final_outer_opener": "“"},
        ))
        self.assertEqual((None, ()), pq._get_german_cut_boundary_marks(
            "by the gate.“ He left.",
            {"initial_depth": 0, "initial_outer_opener": "„", "outer_quote_closers": [12]},
        ))
        self.assertEqual((None, ()), pq._get_german_cut_boundary_marks(
            "He left. „Wait",
            {"final_depth": 0, "final_outer_opener": "„"},
        ))
        self.assertEqual((None, ()), pq._get_german_cut_boundary_marks(
            "by the gate. „Come back,“ she said.",
            {"initial_depth": 1, "initial_outer_opener": "„",
             "outer_quote_pairs": [(13, 24, ())], "outer_quote_closers": [24]},
        ))
        self.assertEqual((None, ()), pq._get_german_cut_boundary_marks(
            "by the gate.” He left.",
            {"initial_depth": 1, "initial_outer_opener": "„", "outer_quote_closers": [12]},
        ))

        # 7. Real word edit inside carried speech keeping “ MUST still fail
        bad_word = [{"type": "SPOKEN", "text": "by the river.“"}, {"type": "NARRATOR", "text": "He left."}]
        simple_chunks = ["Mara turned. „Wait for me", "by the gate.“ He left."]
        a_simple = list(pq.iter_chunk_quote_analyses(simple_chunks, auto_quote_roles=True))[1]
        self.assertFalse(pq.validate_segment_quality(
            simple_chunks[1], bad_word, quote_analysis=a_simple, auto_quote_roles=True,
        )["passed"])

        # 8. Unclosed cut opening: NARRATOR keeping „ or swallowed narration before „ MUST fail
        a0 = list(pq.iter_chunk_quote_analyses(simple_chunks, auto_quote_roles=True))[0]
        self.assertFalse(pq.validate_segment_quality(
            simple_chunks[0],
            [{"type": "NARRATOR", "text": "Mara turned."}, {"type": "NARRATOR", "text": "„Wait for me"}],
            quote_analysis=a0, auto_quote_roles=True,
        )["passed"])
        self.assertFalse(pq.validate_segment_quality(
            simple_chunks[0],
            [{"type": "SPOKEN", "text": "Mara turned. „Wait for me"}],
            quote_analysis=a0, auto_quote_roles=True,
        )["passed"])


if __name__ == "__main__":
    unittest.main()
