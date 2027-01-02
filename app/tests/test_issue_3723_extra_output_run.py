"""Inserted text must not survive Step 1 or single-pass retries. Synthetic text only."""
import contextlib
import difflib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import chunk_quality as cq
import generate_script as single
import pass_quality as pq
import three_pass_generate as worker
from recall_core import tokens
from tests import hypothesis_profile  # noqa: F401 - use the bounded CI profile
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests import test_generation_model_binding as binding
from tests import test_issue_3250_3098_step1_recovery as recovery
from tests.test_two_step import _ScriptedClient
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY
import sylphiette_segment_step
import badigadi_llm
import generate_script


WORDS = [f"w{i}" for i in range(100)]
SOURCE = " ".join(WORDS)
EXTRA = "A dragon burned ship zero in the harbor that night."


def _segments(*parts):
    return [{"type": "NARRATOR", "text": text} for text in parts]


def _entries(*parts):
    return [{"speaker": "NARRATOR", "text": text, "instruct": "Quiet."} for text in parts]


def _reports(source, *parts):
    return (pq.validate_segment_quality(source, _segments(*parts)),
            cq.validate_chunk_quality(source, _entries(*parts)))


def _codes(report):
    return {item["code"] for item in report["findings"]}


class ExtraOutputTests(unittest.TestCase):
    def test_invented_sentences_at_and_below_the_ratio_limit(self):
        words = [f"word{i}" for i in range(1300)]
        for count in (1, 5, 10, 15):
            output = " ".join(words[:650] + [EXTRA] * count + words[650:])
            for report in _reports(" ".join(words), output):
                with self.subTest(count=count):
                    self.assertFalse(report["passed"])
                    self.assertIn("extra_output_run", _codes(report))
                    self.assertEqual(count == 15, "output_source_ratio" in _codes(report))
                    span, = report["extra_output_spans"]
                    self.assertEqual((650, 10 * count, "words"),
                                     (span["start_token"], span["token_count"], span["unit"]))

    @given(at=st.integers(0, 100),
           added=st.lists(st.sampled_from("red blue green gold silver".split()), min_size=1, max_size=10))
    @example(at=50, added=EXTRA.split())
    @example(at=0, added="one two three four one".split())
    @example(at=100, added=["the"] * 10)
    @example(at=50, added=["the"] * 9)
    @example(at=30, added="one two three four".split())
    def test_inserted_words_at_any_position(self, at, added):
        output = " ".join(WORDS[:at] + added + WORDS[at:])
        reject = len(added) >= 10 or (len(added) >= 5 and len(set(added)) >= 4)
        for report in _reports(SOURCE, output):
            self.assertEqual({"extra_output_run"} if reject else set(), _codes(report))
            self.assertEqual(not reject, report["passed"])

    def test_character_thresholds_and_repeated_filler(self):
        for alphabet in ("甲乙丙丁戊己庚辛壬癸", "あいうえおかきくけこ", "アイウエオカキクケコ",
                         "가나다라마바사아자차", "กขคงจฉชซญด"):
            # The source supplies all the letters. Only the inserted run can fail.
            source = alphabet + " " + " ".join(f"x{i}" for i in range(300))
            for added, reject in ((alphabet * 2, True), (alphabet + alphabet[:-1], False),
                                  (alphabet[:9] * 3, False), (alphabet[0] * 29, False),
                                  (alphabet[0] * 30, True)):
                for report in _reports(source, source + " " + added):
                    with self.subTest(alphabet=alphabet, length=len(added)):
                        self.assertEqual({"extra_output_run"} if reject else set(), _codes(report))
                        if reject:
                            self.assertEqual("characters", report["extra_output_spans"][0]["unit"])

    def test_non_ascii_initials_are_words_and_a_digit_does_not_split_chinese(self):
        source = "á é í ó ú я 甲乙丙丁 " + SOURCE
        for added, reject in (("á é í ó ú", True), ("я " * 10, True), ("甲乙7丙丁", False)):
            for report in _reports(source, source + " " + added):
                self.assertEqual({"extra_output_run"} if reject else set(), _codes(report))

    def test_replacement_counts_net_growth_and_preserves_both_directions(self):
        for removed, added, reject in (
            (1, "a long new line " + EXTRA + " tonight", True),
            (1, "a new line of five", False),
            (1, "a new line of six words", True),
            (6, "one two three four five six", False),
            (5, EXTRA, True),
            (1, "the " * 10, False),
            (1, "the " * 11, True),
        ):
            output = " ".join(WORDS[:50] + [added] + WORDS[50 + removed:])
            with self.subTest(removed=removed, added=added):
                with patch.object(cq, "SequenceMatcher", wraps=difflib.SequenceMatcher) as matcher:
                    step, chunk = _reports(SOURCE, output)
                self.assertEqual(2, matcher.call_count)
                for call in matcher.call_args_list:
                    self.assertEqual((None, WORDS, tokens(output)), call.args)
                    self.assertEqual({"autojunk": False}, call.kwargs)
                for report in (step, chunk):
                    self.assertEqual(reject, "extra_output_run" in _codes(report))
                self.assertEqual(removed >= 5, "missing_source_run" in _codes(step))
                if removed == 5:
                    self.assertFalse(pq.is_segment_quality_accepted(step, allow_near_miss=True))
                    message = badigadi_llm._build_retry_feedback_message(step)
                    self.assertIn("Remove", message)
                    self.assertIn("w50 w51", message)
                    log = badigadi_llm._build_retry_feedback_message(step, for_log=True)
                    self.assertNotIn("w50", log)
                    self.assertNotIn("dragon", log)

    def test_duplicate_sentence_inside_one_row_and_faithful_repeat(self):
        line = "Mara saw two small birds fly over a red roof beside the old school."
        self.assertEqual(14, len(tokens(line)))
        prefix = SOURCE + " " + line
        source = prefix + " " + SOURCE
        repeated = prefix + " " + line + " " + SOURCE
        for report in _reports(source, repeated):
            self.assertEqual({"extra_output_run"}, _codes(report))
        with patch.object(cq, "SequenceMatcher", side_effect=AssertionError("identical tokens")):
            for report in _reports(repeated, repeated):
                self.assertTrue(report["passed"])

    def test_normalization_and_unspaced_sentence_splits(self):
        for source, parts in (
            ("An oﬃcer—alone… waited!", ["An officer — alone... waited."]),
            (SOURCE + " bookshelflamp lighthouse moonlight doorstep",
             [SOURCE + " book shelf lamp light house moon light door step"]),
            (SOURCE + " airmail well-known 12", [SOURCE + " air mail well known twelve"]),
            (SOURCE + "\n\n***\n\nBob watched.", [SOURCE, "**_", "Bob watched."]),
            ("王明走进屋子。桌上放着一本书。", ["王明走进屋子。", "桌上放着一本书。"]),
            ("雨が降る。猫が眠る。", ["雨が降る。", "猫が眠る。"]),
            ("비가왔다.고양이가잔다.", ["비가왔다.", "고양이가잔다."]),
        ):
            with self.subTest(source=source):
                for report in _reports(source, *parts):
                    self.assertTrue(report["passed"], report["findings"])
        chunks = ["Mara said, „Wait", "by the gate.“ He left."]
        analysis = list(pq.iter_chunk_quote_analyses(chunks))[1]
        rows = [{"type": "SPOKEN", "text": "by the gate."}, *_segments("He left.")]
        self.assertTrue(pq.validate_segment_quality(chunks[1], rows, quote_analysis=analysis)["passed"])

    def test_long_repeated_text_does_not_inflate_a_small_insert(self):
        # A repeated suffix can also match at the start of the source.
        source = "the " * 6000
        for extra, reject in (("one ", False), ("one two three four five ", True)):
            output = "the " * 1000 + extra + "the " * 5000
            for report in _reports(source, output):
                self.assertEqual({"extra_output_run"} if reject else set(), _codes(report))
                if reject:
                    self.assertEqual(5, report["extra_output_spans"][0]["token_count"])

        # Two separate additions must not send the untouched middle through
        # either alignment or lose either set of output coordinates.
        with patch.object(cq, "SequenceMatcher", side_effect=AssertionError("intact middle")), \
                patch.object(cq.Levenshtein, "opcodes", side_effect=AssertionError("intact middle")):
            for report in _reports(source, EXTRA + " " + source + EXTRA):
                self.assertEqual([0, 6010], [span["start_token"] for span in report["extra_output_spans"]])

    def test_short_insert_between_repetitions_does_not_duplicate_the_prefix(self):
        stanza = "wind blew above empty fields "
        for report in _reports(stanza * 50, stanza * 10 + "quietly " + stanza * 40):
            self.assertTrue(report["passed"], report["findings"])

    @given(parts=st.lists(st.tuples(
        st.sampled_from(("up stairs", "some one", "light house", "over head", "down town")),
        st.booleans(), st.booleans(),
    ), min_size=1, max_size=12))
    @example(parts=[("up stairs", True, False), ("some one", True, False),
                    ("light house", True, False), ("some one", False, False),
                    ("over head", True, False), ("down town", False, False)])
    def test_compound_spacing_with_a_repeated_phrase_adds_no_text(self, parts):
        prefix = SOURCE + " "
        suffix = " " + " ".join(f"end{i}" for i in range(100))
        source = prefix + " ".join(text.replace(" ", "") if joined else text
                                   for text, joined, _ in parts) + suffix
        reply = prefix + " ".join(text.replace(" ", "") if joined else text
                                  for text, _, joined in parts) + suffix
        for report in _reports(source, reply):
            self.assertNotIn("extra_output_run", _codes(report))

    def test_compound_spacing_does_not_inflate_a_local_replacement(self):
        source = SOURCE + " Pinewood snowdrift starbright footprint moonbeam 3."
        reflowed = SOURCE + " Pine wood snow drift star bright foot print moon beam three."
        step, single_pass = _reports(source, reflowed)
        self.assertEqual({"missing_source_run"}, _codes(step))
        self.assertTrue(single_pass["passed"], single_pass["findings"])
        for report in _reports(source, reflowed + " Copper owls carried bright crystals."):
            self.assertIn("extra_output_run", _codes(report))

    def test_compound_spacing_at_the_tail_does_not_inflate_a_replacement(self):
        source = SOURCE + " A B snowdrift"
        reply = SOURCE + " one two three four five six snow drift"
        for report in _reports(source, reply):
            self.assertEqual(set(), _codes(report))
            self.assertTrue(report["passed"])

    def test_separated_edits_in_repetitive_text_use_the_large_alignment(self):
        source = "same " * 16000
        parts = [("same " * 4000).strip()] * 4
        with patch.object(cq, "SequenceMatcher", side_effect=AssertionError("large repetitive alignment")):
            for separator, reject in ((" aside ", False), (" Copper owls carried bright crystals. ", True)):
                for report in _reports(source, separator.join(parts)):
                    self.assertEqual({"extra_output_run"} if reject else set(), _codes(report))

    @given(at=st.integers(100, 1100), shared=st.integers(0, 22), script=st.sampled_from(("characters", "words")))
    @example(at=600, shared=11, script="characters")
    @example(at=600, shared=3, script="words")
    def test_a_sentence_in_a_long_chunk_is_not_split_by_a_shared_token(self, at, shared, script):
        # One token of the sentence also opens the next one. The shortest edit
        # script can match it there, which leaves two runs below the limit.
        # A Chinese chunk of the default 3,000 characters has this many tokens.
        joined, size = ("", 23) if script == "characters" else (" ", 7)
        text = [chr(0x4E00 + 7 * i) if script == "characters" else f"x{i}" for i in range(1200)]
        run = [text[(at + 300 + 5 * i) % 1200] for i in range(size)]
        run[shared % size] = text[at]
        whole = text[:at] + run + text[at:]

        def one_change_near_each_end(tokens_):
            return joined.join([*tokens_[:3], tokens_[40], *tokens_[4:-4], tokens_[-40], *tokens_[-3:]])

        step, _ = _reports(joined.join(whole), one_change_near_each_end(text))
        self.assertEqual({"missing_source_run"}, _codes(step))
        for report in _reports(joined.join(text), one_change_near_each_end(whole)):
            self.assertEqual({"extra_output_run"}, _codes(report))

    def test_real_sized_chinese_and_english_chunks_pin_max_equal_token_pairs(self):
        # #4268: Realistic 3,000-char Chinese and 30,000-char Chinese/English chunks
        # exceed 20,000 equal token pairs but stay well below MAX_EQUAL_TOKEN_PAIRS,
        # so SequenceMatcher still catches dropped/added sentences that share a token
        # with the following sentence. Lowering the cap to 20,000 degrades 3,000-char
        # Chinese chunks onto Levenshtein.opcodes.
        zh_pool = (
            "的一是不了人我在有他这为之大来以个中上们到说国和地也子时道出而要于就下得可你年生自会那后能对着事其里所去行过家十用发天如然作方成者多日都三小军二无同么经法当起与好看学进种将还分此心前面又定见只主没公从"
            "明风山谷树叶茶杯院子天色桌上书籍门窗灯光走廊石阶河水桥梁村庄田野早晨夜晚钟声脚步声音雨水雾气天空云朵"
        )
        zh_sentences = [
            "".join(zh_pool[(i * 7 + j * 3) % len(zh_pool)] for j in range(18)) + "。"
            for i in range(160)
        ]
        zh_3k = "".join(zh_sentences)
        self.assertGreaterEqual(len(zh_3k), 3000)
        zh_tokens = tokens(zh_3k)
        zh_at = len(zh_tokens) // 2
        # Build a 23-character sentence using source characters whose middle token equals zh_tokens[zh_at].
        zh_unique = [zh_pool[i] for i in range(23)]
        zh_unique[11] = zh_tokens[zh_at]
        zh_with_sent = zh_tokens[:zh_at] + zh_unique + zh_tokens[zh_at:]

        def edge_edits(seq, sep):
            return sep.join([*seq[:3], seq[30], *seq[4:-4], seq[-30], *seq[-3:]])

        # Verify equal token pairs exceed 20,000 (pinning against lowering to 20_000)
        # while staying under MAX_EQUAL_TOKEN_PAIRS.
        zh_pairs = sum(cq.Counter(zh_tokens)[t] for t in zh_tokens)
        self.assertGreater(zh_pairs, 20_000)
        self.assertLess(zh_pairs, cq.MAX_EQUAL_TOKEN_PAIRS)
        self.assertFalse(cq._is_costly_alignment(zh_tokens, zh_tokens))
        with patch.object(cq, "MAX_EQUAL_TOKEN_PAIRS", 20_000):
            self.assertTrue(cq._is_costly_alignment(zh_tokens, zh_tokens))

        with patch.object(cq.Levenshtein, "opcodes", side_effect=AssertionError("3k Chinese fell back")):
            step, _ = _reports("".join(zh_with_sent), edge_edits(zh_tokens, ""))
            self.assertEqual({"missing_source_run"}, _codes(step))
            for report in _reports("".join(zh_tokens), edge_edits(zh_with_sent, "")):
                self.assertEqual({"extra_output_run"}, _codes(report))

        # 30,000-character realistic Chinese chunk stays below MAX_EQUAL_TOKEN_PAIRS.
        zh_30k_pool = [chr(0x4E00 + i) for i in range(600)]
        zh_30k_tokens = [zh_30k_pool[(i * 17 + (i // 13) * 5) % len(zh_30k_pool)] for i in range(30_000)]
        zh_30k_pairs = sum(cq.Counter(zh_30k_tokens)[t] for t in zh_30k_tokens)
        self.assertGreater(zh_30k_pairs, 1_000_000)
        self.assertLess(zh_30k_pairs, cq.MAX_EQUAL_TOKEN_PAIRS)
        self.assertFalse(cq._is_costly_alignment(zh_30k_tokens, zh_30k_tokens))

        # 30,000-character realistic English chunk stays below MAX_EQUAL_TOKEN_PAIRS
        # and catches a dropped and added sentence through SequenceMatcher.
        en_common = ("the", "and", "to", "of", "in", "that", "was", "she", "he", "with")
        en_tokens = [
            en_common[(i // 4) % len(en_common)] if i % 4 == 0 else f"word{i}"
            for i in range(4800)
        ]
        en_30k = " ".join(en_tokens)
        self.assertGreaterEqual(len(en_30k), 30_000)
        en_pairs = sum(cq.Counter(en_tokens)[t] for t in en_tokens)
        self.assertGreater(en_pairs, 100_000)
        self.assertLess(en_pairs, cq.MAX_EQUAL_TOKEN_PAIRS)
        en_at = len(en_tokens) // 2
        en_sent = ["copper", "lanterns", "glowed", en_tokens[en_at], "beside", "stone", "arches"]
        en_with_sent = en_tokens[:en_at] + en_sent + en_tokens[en_at:]
        with patch.object(cq.Levenshtein, "opcodes", side_effect=AssertionError("30k English fell back")):
            step, _ = _reports(" ".join(en_with_sent), edge_edits(en_tokens, " "))
            self.assertEqual({"missing_source_run"}, _codes(step))
            for report in _reports(" ".join(en_tokens), edge_edits(en_with_sent, " ")):
                self.assertEqual({"extra_output_run"}, _codes(report))

        # 30,000-character unspaced small-alphabet script (Thai) exceeds 20,000,000
        # equal token pairs and falls back to Levenshtein.opcodes cleanly.
        thai_alphabet = [chr(0x0E01 + i) for i in range(44)]
        thai_30k = [thai_alphabet[i % len(thai_alphabet)] for i in range(30_000)]
        thai_pairs = sum(cq.Counter(thai_30k)[t] for t in thai_30k)
        self.assertGreater(thai_pairs, cq.MAX_EQUAL_TOKEN_PAIRS)
        self.assertTrue(cq._is_costly_alignment(thai_30k, thai_30k))
        thai_mutated = [*thai_30k[:10], thai_alphabet[20], *thai_30k[11:-10], thai_alphabet[30], *thai_30k[-9:]]
        with patch.object(cq, "SequenceMatcher", side_effect=AssertionError("30k Thai must use fallback")):
            missing, extra = cq.get_token_diff_spans(thai_30k, thai_mutated)
        self.assertEqual(([], []), (missing, extra))

    def test_all_runs_are_checked_before_limiting_the_evidence(self):
        # Large low-diversity runs cannot hide a smaller, qualifying run.
        words = [f"x{i}" for i in range(500)]
        output = words.copy()
        for at in (400, 300, 200):
            output.insert(at, "the " * 9)
        output.insert(100, "one two three four five")
        for report in _reports(" ".join(words), " ".join(output)):
            self.assertEqual({"extra_output_run"}, _codes(report))
            self.assertEqual([100], [span["start_token"] for span in report["extra_output_spans"]])

    def test_an_invention_after_many_small_edits_is_found(self):
        words = [f"x{i}" for i in range(400)]
        output = [f"y{i}" if i % 30 == 5 else word for i, word in enumerate(words)]
        output[380:380] = EXTRA.split()
        for report in _reports(" ".join(words), " ".join(output)):
            self.assertIn("extra_output_run", _codes(report))

    def test_added_spoken_row_names_the_row_without_a_false_source_offset(self):
        rows = [*_segments(SOURCE), {"type": "SPOKEN", "text": EXTRA}]
        report = pq.validate_segment_quality(SOURCE, rows)
        self.assertEqual({"extra_output_run"}, _codes(report))
        evidence, = report["rejection_evidence"]
        self.assertEqual((2, "SPOKEN", None),
                         (evidence["entry_number"], evidence["entry_type"], evidence["offset"]))
        self.assertNotIn("dragon", " ".join(single.get_rejection_evidence_lines(report)))

    def test_an_insertion_in_one_row_has_no_source_offset(self):
        report = pq.validate_segment_quality(SOURCE, _segments(SOURCE + " " + EXTRA))
        evidence, = report["rejection_evidence"]
        self.assertEqual((1, None), (evidence["entry_number"], evidence["offset"]))

    def test_ratio_just_above_maximum_still_directs_removal(self):
        # Each extra word stands alone. The ratio is the only upper guard.
        words = [f"x{i}" for i in range(2009)]
        parts = [" ".join(words[:10]), " ".join(
            word + (" added" if i % 10 == 0 else "") for i, word in enumerate(words[10:])) + " last"]
        for report in _reports(" ".join(words), *parts):
            self.assertEqual(2210, report["metrics"]["output_tokens"])
            self.assertEqual(1.1, report["metrics"]["output_source_ratio"])
            self.assertIn("Remove", badigadi_llm._build_retry_feedback_message(report))
        step = pq.validate_segment_quality(" ".join(words), _segments(*parts))
        self.assertEqual(2, next(e["entry_number"] for e in step["rejection_evidence"]
                                 if e["check"] == "output_source_ratio"))


class ExtraOutputWorkerTests(unittest.TestCase):
    def setUp(self):
        self.params = single.LLMGenParams("system", "{chunk}", 2000, 0.1, 1, segmentation="llm")

    def test_both_workers_retry_and_use_only_the_corrected_text(self):
        for step, rows in ((True, _segments), (False, _entries)):
            client = _ScriptedClient(json.dumps(rows(SOURCE + " " + EXTRA)), json.dumps(rows(SOURCE)))
            with self.subTest(step=step), contextlib.redirect_stdout(io.StringIO()) as log:
                if step:
                    result = worker.segment_chunk_adaptively(client, "m", SOURCE, self.params)
                else:
                    result, _ = single.process_chunk_adaptively(client, "m", SOURCE, 1, 1, self.params)
                self.assertEqual(rows(SOURCE), result)
                self.assertEqual(2, len(client.seen))
                self.assertIn("Remove", client.seen[1]["messages"][-1]["content"])
                self.assertNotIn("dragon", log.getvalue())

    def test_step1_asks_again_when_a_long_chinese_chunk_loses_a_sentence(self):
        text = [chr(0x4E00 + 7 * i) for i in range(1200)]
        sentence = [*text[900:911], text[600], *text[920:931]]
        source = "".join(text[:600] + sentence + text[600:])
        reply = "".join([*text[:3], text[40], *text[4:-4], text[-40], *text[-3:]])
        client = _ScriptedClient(json.dumps(_segments(reply)), json.dumps(_segments(source)))
        with contextlib.redirect_stdout(io.StringIO()):
            result = worker.segment_chunk_adaptively(client, "m", source, self.params)
        self.assertEqual(2, len(client.seen))
        self.assertEqual(_segments(source), result)

    def test_exhaustion_never_publishes_or_salvages_the_added_text(self):
        extra = SOURCE + " " + EXTRA
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = str(Path(folder) / "book.json")
            client = _ScriptedClient(*[json.dumps(_segments(extra))] * 8)
            with patch_family(THREE_PASS_FAMILY, "instruct_batch", side_effect=AssertionError("reached Pass 3")), \
                    self.assertRaisesRegex(RuntimeError, "pass 1 .*extra_output_run"):
                worker.run_three_pass(client, "m", SOURCE, self.params, chunk_size=3000, output_path=path)
            self.assertGreater(len(client.seen), 1)
            self.assertFalse(Path(path).exists())

    def test_single_pass_exhaustion_returns_no_near_miss(self):
        extra = SOURCE + " " + EXTRA
        with contextlib.redirect_stdout(io.StringIO()):
            client = _ScriptedClient(*[json.dumps(_entries(extra))] * 8)
            sink = []
            result, split = single.process_chunk_adaptively(client, "m", SOURCE, 1, 1, self.params,
                                                            near_miss_out=sink)
            self.assertFalse(split)
            self.assertEqual([], result)
            self.assertEqual([], sink)
            self.assertGreater(len(client.seen), 1)

    def test_exhaustion_rechecks_candidates_with_an_extra_run(self):
        report = {"passed": False, "metrics": {"ordered_trigram_recall": 0.85},
                  "findings": [{"code": "low_ordered_trigram_recall"}, {"code": "extra_output_run"}]}
        self.assertFalse(cq.is_segment_near_miss(report))
        candidate = [(_entries(EXTRA), report)]
        sink = []
        badigadi_llm._report_near_miss(candidate, sink)
        self.assertEqual([], sink)
        self.assertEqual([], badigadi_llm._accept_near_miss(candidate, 1, 1))
        report["findings"].append({"code": "missing_source_run"})
        self.assertFalse(cq.is_segment_near_miss(report))
        self.assertEqual([], sylphiette_segment_step._accept_segment_near_miss([(_segments(EXTRA), report)]))

    def test_context_rescue_cannot_restore_a_rejected_candidate(self):
        def rejected(*args, near_miss_sink, **kwargs):
            near_miss_sink.append((_segments(EXTRA), {
                "passed": False, "metrics": {"ordered_trigram_recall": 1.0},
                "findings": [{"code": "extra_output_run"}]}))
            return []

        with patch_family(THREE_PASS_FAMILY, "segment_chunk_with_context", side_effect=rejected) as attempt, \
                contextlib.redirect_stdout(io.StringIO()):
            result = worker.rescue_chunk_with_context(
                None, "m", ["Before.", SOURCE], 1, self.params, windows=[30])
            attempt.assert_called_once()
            self.assertEqual([], result)


class SavedWorkTests(unittest.TestCase):
    """Work that a release before #3723 accepted, or that each chunk passed, is not discarded."""

    def test_saved_step1_progress_with_an_added_passage_still_resumes(self):
        paragraphs = [recovery._ledger_paragraph(index) for index in range(4)]

        def reply(chunk):
            rows = recovery._sentence_rows_one_word_changed(chunk)
            if chunk == paragraphs[1]:
                rows.insert(3, {"type": "NARRATOR", "text": EXTRA})
            return rows

        for segmentation in ("auto", "llm", "lexical"):
            with self.subTest(segmentation=segmentation):
                harness = recovery._Step1CancelHarness(
                    "\n\n".join(paragraphs), chunk_size=600,
                    config_overrides={"three_pass_segmentation": segmentation})
                self.addCleanup(harness.close)
                # A release before #3723 had no finding for the added row.
                with patch_family(PASS_QUALITY_FAMILY, "get_output_length_findings",
                                  side_effect=lambda count, ratio, extra: cq.get_output_length_findings(count, ratio, [])):
                    _, checkpoint, _ = harness.run_and_cancel(reply, cancel_after_chunks=3)
                self.assertEqual(["clean"] * 3, checkpoint["resolutions"])
                self.assertIn(EXTRA, [row["text"] for row in checkpoint["segmented"]])
                for counts in (True, False):
                    if not counts:
                        checkpoint.pop("segment_chunk_counts")
                    with self.subTest(counts=counts):
                        self.assertEqual(["checkpoint.segmented"], recovery._refusal_fields(harness, checkpoint))
                        unmarked = {k: v for k, v in checkpoint.items() if k != "step1_reading"}
                        self.assertEqual([], recovery._refusal_fields(harness, unmarked))
                        # Every other check on saved rows still refuses.
                        damaged = json.loads(json.dumps(unmarked))
                        row = next(row for row in damaged["segmented"] if "In watch 1 line 5" in row["text"])
                        row["text"] = "In watch 1."
                        self.assertEqual(["checkpoint.segmented"], recovery._refusal_fields(harness, damaged))
        # A pasted reply passes through the gate for new text.
        report = pq.get_segment_chunk_quality(paragraphs[1], reply(paragraphs[1]), None, {})
        self.assertEqual({"extra_output_run"}, _codes(report))
        self.assertFalse(pq.is_segment_quality_accepted(report))

    def test_tied_system_mask_views_forward_check_added_runs(self):
        # Multiple tied SYSTEM mask views recurse through _validate_typed_segment_quality.
        source = 'Skill „Mill"Mill"„“» done\n\nBob nodded.'
        rows = [
            {"type": "SYSTEM", "text": 'Skill „Mill"Mill"„“» done'},
            {"type": "NARRATOR", "text": "Bob nodded. " + EXTRA},
        ]
        analysis = pq.analyze_outer_quote_regions(source)
        views = pq.get_system_mask_views(
            pq.get_system_quote_analysis(source, rows, analysis, auto_quote_roles=False))
        self.assertGreater(len(views), 1)
        resumed = pq.validate_segment_quality(
            source, rows, quote_analysis=analysis, auto_quote_roles=False,
            model_system=True, check_added_runs=False)
        self.assertNotIn("extra_output_run", _codes(resumed))
        fresh = pq.validate_segment_quality(
            source, rows, quote_analysis=analysis, auto_quote_roles=False,
            model_system=True, check_added_runs=True)
        self.assertIn("extra_output_run", _codes(fresh))

    def test_whole_book_check_leaves_added_runs_to_the_chunks(self):
        # Low recall still names the missing text. High recall names none.
        half = _entries(" ".join(WORDS[:50]) + " " + EXTRA + " tonight" * 60)
        self.assertIn("extra_output_run", _codes(cq.validate_chunk_quality(SOURCE, half)))
        report = cq.validate_chunk_quality(SOURCE, half, check_added_runs=False)
        self.assertNotIn("extra_output_run", _codes(report))
        self.assertIn("low_source_token_recall", _codes(report))
        self.assertTrue(report["missing_source_spans"])
        report = cq.validate_chunk_quality(SOURCE, _entries(" ".join(WORDS[:-5])))
        self.assertEqual((True, []), (report["passed"], report["missing_source_spans"]))

    def test_single_pass_book_is_not_refused_after_every_chunk_passed(self):
        chunks = [" ".join(f"k{number}w{i}" for i in range(200)) + "." for number in range(3)]
        rows = [_entries(chunks[0], "The old gate creaked."), _entries("A dog barked twice.", chunks[1]),
                _entries(chunks[2])]
        for chunk, reply in zip(chunks, rows, strict=True):
            self.assertTrue(cq.validate_chunk_quality(chunk, reply)["passed"])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, output = root / "book.txt", root / "script.json"
            source.write_text("\n\n".join(chunks), encoding="utf-8")
            (root / "config.json").write_text(json.dumps(binding.config()), encoding="utf-8")
            with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": folder}), \
                    patch.object(sys, "argv", ["generate_script", str(source), "--output", str(output)]), \
                    patch.object(single, "split_into_chunks", return_value=chunks), \
                    patch.object(single, "ensure_ideal_settings", return_value=(
                        False, {"context_length": 8192, "parallel": 1}, "CPU fixture")), \
                    patch("llm_provider.make_llm_client", return_value=SimpleNamespace()), \
                    patch_family((badigadi_llm, generate_script), 'process_chunk_adaptively', side_effect=lambda c, m, chunk, number, *a, **k: (rows[number - 1], False)), \
                    patch.object(cq, "get_token_diff_spans", wraps=cq.get_token_diff_spans) as aligned, \
                    contextlib.redirect_stdout(io.StringIO()):
                single.main()
            self.assertEqual(5, len(json.loads(output.read_text(encoding="utf-8"))))
            # Only the chunks are aligned, not the assembled book.
            self.assertLessEqual(max(len(call.args[0]) for call in aligned.call_args_list), 200)
