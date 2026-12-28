import copy
import difflib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

from hypothesis import example, given, strategies as st

import chunk_quality
from chunk_quality import get_chunk_schema_findings, validate_chunk_quality
import generate_script
from source_normalization import (normalize_extreme_phrase_repetitions,
                                  normalize_homoglyph_words,
                                  normalize_known_source_corruptions)
from tests import hypothesis_profile
import badigadi_llm
from tests.refactor_patch_helpers import patch_family


def _entry(text, speaker="NARRATOR", instruct="Read naturally."):
    return {"speaker": speaker, "text": text, "instruct": instruct}


def generate_script_test_client(entry_lists):
    from types import SimpleNamespace
    import json
    responses = iter(entry_lists)

    def create(**_kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(next(responses))),
            finish_reason="stop")], usage=None)

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


class ChunkQualityTests(unittest.TestCase):
    def test_adaptive_split_recombines_and_carries_context(self):
        source = ("First section " + "word " * 200 + ".\n\n" +
                  "Second section " + "word " * 200 + ".")
        first, second = generate_script.split_failed_chunk(source)
        first_entries = [_entry(first)]
        second_entries = [_entry(second)]
        with patch_family((badigadi_llm, generate_script), 'process_chunk', side_effect=[[], first_entries, second_entries]) as process:
            entries, split = generate_script.process_chunk_adaptively(
                object(), "model", source, 1, 1, generate_script.LLMGenParams(),
                previous_entries=[_entry("Earlier")])
        self.assertTrue(split)
        self.assertEqual(first_entries + second_entries, entries)
        self.assertEqual([_entry("Earlier")] + first_entries,
                         process.call_args_list[2].kwargs["previous_entries"])

    def test_adaptive_split_refuses_short_or_boundaryless_chunk(self):
        self.assertEqual([], generate_script.split_failed_chunk("short text"))
        self.assertEqual([], generate_script.split_failed_chunk("x" * 2000))

    def test_adaptive_split_handles_seriesb_sized_failure(self):
        source = "\n\n".join((label + " " + "word " * 70).strip()
                              for label in ("First", "Second", "Third", "Fourth"))

        first, second = generate_script.split_failed_chunk(source)

        self.assertGreaterEqual(len(first), 400)
        self.assertGreaterEqual(len(second), 400)
        self.assertEqual(source, first + "\n\n" + second)

    def test_retry_action_splits_only_repeated_severe_truncation(self):
        severe = {"metrics": {"output_source_ratio": 0.2}, "findings": [
            {"code": "low_source_token_recall"},
            {"code": "low_ordered_trigram_recall"},
        ]}
        mild = {"metrics": {"output_source_ratio": 0.8}, "findings": [
            {"code": "low_source_token_recall"},
            {"code": "low_ordered_trigram_recall"},
        ]}

        self.assertEqual("retry", generate_script.get_chunk_retry_action(
            severe, 1, allow_early_split=True))
        self.assertEqual("split", generate_script.get_chunk_retry_action(
            severe, 2, allow_early_split=True))
        self.assertEqual("retry", generate_script.get_chunk_retry_action(
            severe, 2, allow_early_split=False))
        self.assertEqual("retry", generate_script.get_chunk_retry_action(
            mild, 2, allow_early_split=True))

    def test_adaptive_split_still_attempts_second_half_after_first_half_fails(self):
        # Regression: a real overnight batch run lost 71/78 remaining chunks of
        # one book because the first split half failed and the second half was
        # never even attempted, even though live reproduction testing showed
        # this content has a real (measured ~40%) per-attempt success rate --
        # one unlucky sample on half 1 must not forfeit half 2's independent
        # chance. The whole chunk is still reported as failed (checkpoint/
        # resume requires every accepted chunk to be gapless), but part 2 must
        # have been genuinely tried.
        source = ("First section " + "word " * 200 + ".\n\n" +
                  "Second section " + "word " * 200 + ".")
        with patch_family((badigadi_llm, generate_script), 'process_chunk', side_effect=[[], [], [_entry("second, tried anyway")]]) as process:
            entries, split = generate_script.process_chunk_adaptively(
                object(), "model", source, 1, 1, generate_script.LLMGenParams(),
                previous_entries=[_entry("Earlier")])
        self.assertEqual([], entries)
        self.assertTrue(split)
        # original + part 1 + part 2 -- part 2 must have been called.
        self.assertEqual(3, process.call_count)
        self.assertEqual([_entry("Earlier")],
                         process.call_args_list[2].kwargs["previous_entries"])

    def test_adaptive_split_fails_cleanly_when_both_halves_fail(self):
        source = ("First section " + "word " * 200 + ".\n\n" +
                  "Second section " + "word " * 200 + ".")
        with patch_family((badigadi_llm, generate_script), 'process_chunk', side_effect=[[], [], []]) as process:
            entries, split = generate_script.process_chunk_adaptively(
                object(), "model", source, 1, 1, generate_script.LLMGenParams())
        self.assertEqual([], entries)
        self.assertTrue(split)
        self.assertEqual(3, process.call_count)

    def test_adaptive_split_recurses_when_a_half_itself_needs_splitting(self):
        # Regression for a live 2026-07-19 failure: a chunk that still fails
        # after being split in half must have ITS failing half split again,
        # not given up on -- the same "a smaller target has an independent
        # chance" logic that justifies splitting at all, applied recursively.
        section = lambda label: f"{label} intro. " + "Word word word. " * 120
        source = section("First") + "\n\n" + section("Second")
        part1, part2 = generate_script.split_failed_chunk(source)
        part1a, part1b = generate_script.split_failed_chunk(part1)
        part1a_entries = [_entry(part1a)]
        part1b_entries = [_entry(part1b)]
        part2_entries = [_entry(part2)]
        with patch_family((badigadi_llm, generate_script), 'process_chunk', side_effect=[
                [],               # whole chunk fails
                [],               # part 1 (whole) fails
                part1a_entries,   # part 1's own first sub-split half succeeds
                part1b_entries,   # part 1's own second sub-split half succeeds
                part2_entries,    # part 2 (whole) succeeds, never needed a split
        ]) as process:
            entries, split = generate_script.process_chunk_adaptively(
                object(), "model", source, 1, 1, generate_script.LLMGenParams())
        self.assertTrue(split)
        self.assertEqual(part1a_entries + part1b_entries + part2_entries, entries)
        self.assertEqual(5, process.call_count)

    def test_book_request_preflight_uses_real_chunks_and_parallel_slots(self):
        report = generate_script.build_book_request_preflight(
            ["short text", "x" * 6000], "system", "{context}\n{chunk}",
            10000, 16384, 2)
        self.assertEqual(2, report["chunk_count"])
        self.assertEqual(8192, report["per_slot_context"])
        self.assertGreater(report["worst_predicted_tokens"], report["average_predicted_tokens"])
        self.assertEqual(report["worst_predicted_tokens"] * 3,
                         report["required_total_context"]["3"])

    def test_book_request_preflight_reports_context_miss(self):
        report = generate_script.build_book_request_preflight(
            ["x" * 6000], "s", "{context}{chunk}", 10000, 8192, 2)
        self.assertFalse(report["predicted_fits"])

    def test_final_gate_requires_whole_book_quality_and_zero_blockers(self):
        self.assertTrue(generate_script.passes_final_generation_gate(
            {"passed": True}, {"counts": {"blocking": 0}}))
        self.assertFalse(generate_script.passes_final_generation_gate(
            {"passed": False}, {"counts": {"blocking": 0}}))
        self.assertFalse(generate_script.passes_final_generation_gate(
            {"passed": True}, {"counts": {"blocking": 1}}))
        self.assertFalse(generate_script.passes_final_generation_gate(
            {"passed": True}, {"counts": {"blocking": 0}}, [{"reason": "unsafe"}]))

    def test_final_repair_removes_unique_duplicate_across_chunk_boundary(self):
        first = _entry("A sufficiently long first source line.")
        second = _entry("A sufficiently long second source line.")
        source = f"{first['text']} {second['text']}"

        repaired = generate_script.build_final_generation_repair(
            [first, second, copy.deepcopy(first), copy.deepcopy(second)], source)

        self.assertEqual([first, second], repaired["entries"])
        self.assertEqual("adjacent_duplicate_block", repaired["changes"][0]["type"])
        self.assertEqual([], repaired["unresolved"])

    def test_quality_manifest_summarizes_chunks_without_copying_entries(self):
        accepted = [{"chunk_number": 1, "source_sha256": "source",
                     "entries": [_entry("Text")], "quality": {"passed": True}}]
        manifest = generate_script.build_generation_quality_manifest(
            "verified", {"source_sha256": "book"}, accepted, [])
        self.assertEqual(1, manifest["accepted_chunk_count"])
        self.assertEqual(1, manifest["chunks"][0]["entry_count"])
        self.assertNotIn("entries", manifest["chunks"][0])
        self.assertEqual([], manifest["chunks"][0]["attempts"])
        # Near-miss telemetry defaults to False/0 when nothing was salvaged.
        self.assertFalse(manifest["chunks"][0]["near_miss_accepted"])
        self.assertEqual(0, manifest["near_miss_accepted_count"])

    def test_quality_manifest_persists_near_miss_accepted_chunks(self):
        accepted = [
            {"chunk_number": 1, "source_sha256": "a", "entries": [_entry("x")],
             "quality": {"passed": True}},
            {"chunk_number": 2, "source_sha256": "b", "entries": [_entry("y")],
             "quality": {"passed": False}, "near_miss_accepted": True},
        ]
        manifest = generate_script.build_generation_quality_manifest(
            "complete", {"source_sha256": "book"}, accepted, [])
        self.assertEqual(1, manifest["near_miss_accepted_count"])
        self.assertFalse(manifest["chunks"][0]["near_miss_accepted"])
        self.assertTrue(manifest["chunks"][1]["near_miss_accepted"])

    def test_adaptive_split_labels_full_and_split_attempt_telemetry(self):
        source = ("First section " + "word " * 200 + ".\n\n" +
                  "Second section " + "word " * 200 + ".")
        attempts = []

        def process(*_args, **kwargs):
            attempt = {"attempt": 1}
            kwargs["attempt_observer"](attempt)
            attempt["outcome"] = "quality_rejected"
            return []

        with patch_family((badigadi_llm, generate_script), 'process_chunk', side_effect=process):
            generate_script.process_chunk_adaptively(
                object(), "model", source, 1, 1, generate_script.LLMGenParams(),
                attempt_observer=attempts.append)

        self.assertEqual(["full", "split", "split"],
                         [attempt["phase"] for attempt in attempts])
        self.assertEqual([1, 2], [attempt["split_part"] for attempt in attempts[1:]])
        self.assertTrue(all(attempt["outcome"] == "quality_rejected"
                            for attempt in attempts))

    def test_known_source_corruption_normalizes_with_location_evidence(self):
        padding = "The narrator continued speaking calmly for a while. " * 40
        original = padding + "\nTake саге now."

        normalized, changes = normalize_known_source_corruptions(original)

        self.assertEqual(padding + "\nTake care now.", normalized)
        self.assertEqual(padding + "\nTake саге now.", original)
        self.assertEqual((2, 6, "саге", "care"),
                         (changes[0]["line"], changes[0]["column"],
                          changes[0]["before"], changes[0]["after"]))

    def test_known_source_nap_corruption_is_normalized(self):
        padding = "The narrator continued speaking calmly for a while. " * 40
        normalized, changes = normalize_known_source_corruptions(
            padding + "She intended to пар until their arrival.")

        self.assertEqual(padding + "She intended to nap until their arrival.", normalized)
        self.assertEqual("пар", changes[0]["before"])
        self.assertEqual("nap", changes[0]["after"])

    def test_inline_illustration_caption_is_removed_with_evidence(self):
        source = ("Narration before. Illustration from Volume 10, coloring by "
                  "Norvak (source) Vunaro continued speaking.")
        normalized, changes = normalize_known_source_corruptions(source)
        self.assertEqual("Narration before. Vunaro continued speaking.", normalized)
        self.assertEqual("illustration_caption", changes[0]["rule"])
        self.assertIn("Norvak", changes[0]["before"])

    def test_extreme_phrase_repetition_is_collapsed_with_evidence(self):
        source = "She cried, “" + " ".join(["to my someone"] * 43) + "!”"

        normalized, changes = normalize_extreme_phrase_repetitions(source)

        self.assertEqual(3, normalized.count("to my someone"))
        self.assertEqual(43, changes[0]["repetitions"])
        self.assertEqual(3, changes[0]["phrase_words"])
        self.assertEqual("extreme_phrase_repetition", changes[0]["rule"])
        self.assertTrue(normalized.endswith("someone…!”"))

    def test_normal_repetition_and_authorial_elongation_are_untouched(self):
        source = "No " * 13 + "deeeeeeeeeeeeeeeeeeep!"

        normalized, changes = normalize_extreme_phrase_repetitions(source)

        self.assertEqual(source, normalized)
        self.assertEqual([], changes)

    def test_homoglyph_word_normalizes_with_location_evidence(self):
        padding = "The narrator continued speaking calmly for a while. " * 10
        original = padding + "\nVunаro answered."  # Cyrillic а

        normalized, changes = normalize_homoglyph_words(original)

        self.assertEqual(padding + "\nVunaro answered.", normalized)
        self.assertEqual(1, len(changes))
        self.assertEqual(("Vunаro", "Vunaro", "homoglyph", 2, 1),
                         (changes[0]["before"], changes[0]["after"],
                          changes[0]["rule"], changes[0]["line"],
                          changes[0]["column"]))

    def test_homoglyph_all_cyrillic_lookalike_word_is_normalized(self):
        padding = "The narrator continued speaking calmly for a while. " * 40
        normalized, changes = normalize_homoglyph_words(
            padding + "He would саге for them.")  # all-Cyrillic lookalikes

        self.assertTrue(normalized.endswith("He would care for them."))
        self.assertEqual([("саге", "care")],
                         [(change["before"], change["after"]) for change in changes])

    def test_homoglyph_leaves_genuine_cyrillic_text_untouched(self):
        original = "Он сказал привет и ушёл домой рано утром."

        normalized, changes = normalize_homoglyph_words(original)

        self.assertEqual(original, normalized)
        self.assertEqual([], changes)

    def test_homoglyph_word_with_unmappable_character_is_untouched(self):
        padding = "The narrator continued speaking calmly for a while. " * 10
        original = padding + "Subжru answered."  # ж has no Latin homoglyph

        normalized, changes = normalize_homoglyph_words(original)

        self.assertEqual(original, normalized)
        self.assertEqual([], changes)

    def test_strip_known_front_matter_removes_manifesto_and_toc(self):
        # Regression for a live 2026-07-19 failure: every "wn" upload in the
        # corpus opens with this fan-compiler's translator's-note essay and
        # chapter listing, which isn't dialogue or narration -- the
        # annotation model can't handle it and chunk 1 failed near-zero
        # recall no matter how many times it was retried or split. Confirmed
        # across 5 real "wn" files that the first "Original ... Chapter -
        # Complete." / "Original Translation by ..." marker pair is always
        # immediately followed by the real chapter 1 prose.
        source = (
            "﻿Manifesto.\n\n"
            "Hello, this is a translator. Some notes about this project.\n\n"
            "P.S. Thanks to the volunteer who provided the diagrams.\n\n"
            "Table of Contents for Volume 1.\n\n"
            "Chapter 1 - The Beginning.\n\n"
            "Original Web Novel Chapter ― Complete.\n\n"
            "Original Translation by Someone ― Complete.\n\n"
            "A yellow tram rounded the bend behind the post office."
        )

        stripped, removed = generate_script.strip_known_front_matter(source)

        self.assertEqual(
            "A yellow tram rounded the bend behind the post office.",
            stripped)
        self.assertGreater(removed["removed_chars"], 0)
        self.assertTrue(source.startswith("﻿Manifesto."))

    def test_strip_known_front_matter_leaves_normal_books_untouched(self):
        source = "A yellow tram rounded the bend behind the post office."

        stripped, removed = generate_script.strip_known_front_matter(source)

        self.assertEqual(source, stripped)
        self.assertIsNone(removed)

    def test_strip_known_front_matter_leaves_unrecognized_manifesto_shape_untouched(self):
        source = "Manifesto.\n\nSome other kind of front matter with no known anchor.\n\nStory text."

        stripped, removed = generate_script.strip_known_front_matter(source)

        self.assertEqual(source, stripped)
        self.assertIsNone(removed)

    def test_generation_repairs_empty_silence_before_quality_acceptance(self):
        source = "First spoken line. Following spoken line."
        response_entries = [
            _entry("First spoken line."),
            _entry("", instruct="A beat of silence."),
            _entry("Following spoken line."),
        ]
        client = generate_script_test_client([response_entries])
        params = generate_script.LLMGenParams("system", "{chunk}")

        result = generate_script.process_chunk(client, "model", source, 1, 1, params)

        self.assertEqual(2, len(result))
        self.assertEqual(1000, result[0]["pause_after"])

    def test_generation_checkpoint_roundtrip_requires_validated_matching_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp, "book.json"))
            params = generate_script.LLMGenParams("system", "{chunk}")
            chunks = ["First source chunk.", "Second source chunk."]
            fingerprint = generate_script.get_generation_fingerprint(
                "\n".join(chunks), chunks, "model", "http://local", params, 6000)
            accepted = [{
                "chunk_number": 1,
                "source_sha256": fingerprint["chunk_sha256"][0],
                "entries": [_entry(chunks[0])],
                "quality": {"passed": True},
            }]

            generate_script.save_generation_checkpoint(output, fingerprint, accepted)

            self.assertEqual(accepted, generate_script.load_generation_checkpoint(output, fingerprint))
            changed = dict(fingerprint, source_sha256="changed")
            self.assertEqual([], generate_script.load_generation_checkpoint(output, changed))
            generate_script.clear_generation_checkpoint(output)
            self.assertFalse(Path(generate_script.get_generation_checkpoint_path(output)).exists())

    def test_generation_checkpoint_rejects_unvalidated_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp, "book.json"))
            params = generate_script.LLMGenParams("system", "{chunk}")
            fingerprint = generate_script.get_generation_fingerprint(
                "source", ["source"], "model", "http://local", params, 6000)
            rejected = [{"chunk_number": 1,
                         "source_sha256": fingerprint["chunk_sha256"][0],
                         "entries": [_entry("source")], "quality": {"passed": False}}]
            generate_script.save_generation_checkpoint(output, fingerprint, rejected)

            self.assertEqual([], generate_script.load_generation_checkpoint(output, fingerprint))

    def test_complete_resegmented_response_passes_without_mutation(self):
        source = "One complete sentence appears here. Another sentence follows it."
        entries = [_entry("One complete sentence appears here."),
                   _entry("Another sentence follows it.")]
        original = copy.deepcopy(entries)

        report = validate_chunk_quality(source, entries)

        self.assertTrue(report["passed"])
        self.assertEqual(1.0, report["metrics"]["source_token_recall"])
        self.assertEqual(original, entries)

    def test_volume_10_style_early_stop_fails_all_coverage_signals(self):
        source = " ".join(f"sourceword{index}" for index in range(1000))
        entries = [_entry(" ".join(f"sourceword{index}" for index in range(100)))]

        report = validate_chunk_quality(source, entries)

        self.assertFalse(report["passed"])
        self.assertEqual(
            {"low_source_token_recall", "low_ordered_trigram_recall", "output_source_ratio"},
            {finding["code"] for finding in report["findings"]},
        )

    def test_boundary_allows_lowest_calibrated_intact_coverage(self):
        source_words = [f"word{index}" for index in range(100)]
        source = " ".join(source_words)
        entries = [_entry(" ".join(source_words[:93]))]

        report = validate_chunk_quality(source, entries)

        self.assertTrue(report["passed"])

    def test_malformed_and_empty_entries_fail_structural_checks(self):
        report = validate_chunk_quality("A spoken line.", [
            {"speaker": "NARRATOR", "text": ""}, "bad entry",
        ])

        codes = {finding["code"] for finding in report["findings"]}
        self.assertIn("missing_fields", codes)
        self.assertIn("empty_text", codes)
        self.assertIn("invalid_entry", codes)

    def test_missing_speaker_matches_the_final_audit_for_invisible_only_labels(self):
        # The chunk gate and the book audit must share one emptiness rule: a
        # silent-only speaker has to fail here too, where a retry is possible.
        from script_preflight import audit_script

        for label in ("   ", "\u00ad", "\u00ad \u00ad", "\u2060"):
            with self.subTest(label=repr(label)):
                entries = [_entry("Hello there.", speaker=label)]
                chunk_finding = "missing_speaker" in {
                    finding["code"] for finding in get_chunk_schema_findings(entries)}
                audit_finding = "missing_speaker" in {
                    finding["code"] for finding in audit_script(entries, "Hello there.")["findings"]
                    if finding["severity"] == "blocking"}
                self.assertEqual(chunk_finding, audit_finding)
                self.assertTrue(chunk_finding)

    def test_cyrillic_case_changes_preserve_text_but_new_letters_and_transliteration_fail(self):
        for source, output in (('михаил', 'Михаил'), ('МИХАИЛ', 'михаил'),
                               ('ёлка', 'ЁЛКА')):
            with self.subTest(source=source, output=output):
                report = validate_chunk_quality(source, [_entry(output)])
                self.assertTrue(report['passed'], report['findings'])
                self.assertEqual(sorted(set(source)), report['source_cyrillic'])
        introduced = validate_chunk_quality('михаил', [_entry('Михаъил')])
        unsupported = next(row for row in introduced['findings'] if row['code'] == 'unsupported_cyrillic')
        self.assertEqual(['ъ'], unsupported['characters'])
        transliterated = validate_chunk_quality('михаил', [_entry('mikhail')])
        self.assertFalse(transliterated['passed'])
        self.assertIn('low_source_token_recall', {row['code'] for row in transliterated['findings']})

    def test_source_cyrillic_is_reported_but_only_new_cyrillic_blocks(self):
        copied = validate_chunk_quality("Take саге now.", [_entry("Take саге now.")])
        introduced = validate_chunk_quality("Take care now.", [_entry("Take саге now.")])

        self.assertTrue(copied["passed"])
        self.assertEqual(["а", "г", "е", "с"], copied["source_cyrillic"])
        self.assertIn("unsupported_cyrillic", {item["code"] for item in introduced["findings"]})

    def test_source_unsupported_adjacent_block_is_explicitly_reported(self):
        block = [_entry("A sufficiently long first line."),
                 _entry("A sufficiently long second line.")]
        source = "A sufficiently long first line. A sufficiently long second line."

        report = validate_chunk_quality(source, block + block)

        self.assertIn("source_unsupported_duplicate",
                      {item["code"] for item in report["findings"]})

    def test_complete_japanese_text_uses_character_units(self):
        source = "彼はありがとうと言った"
        report = validate_chunk_quality(source, [_entry(source)])
        self.assertTrue(report["passed"])
        self.assertGreater(report["metrics"]["source_tokens"], 3)

    def test_missing_japanese_span_fails_recall(self):
        source = "彼はありがとうと言った"
        report = validate_chunk_quality(source, [_entry("彼は言った")])
        self.assertFalse(report["passed"])
        self.assertIn("low_source_token_recall", {item["code"] for item in report["findings"]})

    def test_introduced_hiragana_reports_codepoint(self):
        report = validate_chunk_quality("Vunaro saw a cat", [_entry("Vunあro saw a cat")])
        finding = next(item for item in report["findings"]
                       if item["code"] == "unsupported_unicode_character")
        self.assertEqual("U+3042", finding["characters"][0]["codepoint"])

    def test_canonically_equivalent_accents_compare_equal(self):
        report = validate_chunk_quality("Caf\u00e9", [_entry("Cafe\u0301")])
        self.assertTrue(report["passed"])

    def test_dropped_middle_paragraph_reports_missing_span(self):
        first = [f"alpha{index}" for index in range(50)]
        dropped = [f"bravo{index}" for index in range(40)]
        last = [f"charlie{index}" for index in range(50)]
        source = " ".join(first + dropped + last)
        entries = [_entry(" ".join(first)), _entry(" ".join(last))]

        report = validate_chunk_quality(source, entries)

        self.assertFalse(report["passed"])
        span = report["missing_source_spans"][0]
        self.assertEqual(50, span["start_token"])
        self.assertEqual(40, span["token_count"])
        self.assertEqual(" ".join(dropped[:12]), span["preview"])

    def test_passing_report_has_no_missing_spans(self):
        source = "One complete sentence appears here. Another sentence follows it."
        report = validate_chunk_quality(source, [_entry(source)])
        self.assertTrue(report["passed"])
        self.assertEqual([], report["missing_source_spans"])

    def test_missing_japanese_span_reports_character_preview(self):
        report = validate_chunk_quality("\u5f7c\u306f\u3042\u308a\u304c\u3068\u3046\u3068\u8a00\u3063\u305f", [_entry("\u5f7c\u306f\u8a00\u3063\u305f")])
        self.assertFalse(report["passed"])
        span = report["missing_source_spans"][0]
        self.assertEqual(6, span["token_count"])
        self.assertEqual("\u3042 \u308a \u304c \u3068 \u3046 \u3068", span["preview"])


def _trigram_near_miss_text(word_count=100, swap_stride=25):
    """Reproduce every source word (unigram recall 1.0, ratio 1.0) but swap a
    few adjacent pairs so ordered-trigram recall lands in the near-miss band
    [ACCEPT_TRIGRAM_NEAR_MISS_FLOOR, MIN_ORDERED_TRIGRAM_RECALL). Deterministic."""
    words = [f"word{index}" for index in range(word_count)]
    index = 0
    while index + 1 < word_count:
        words[index], words[index + 1] = words[index + 1], words[index]
        index += swap_stride
    return " ".join(f"word{index}" for index in range(word_count)), " ".join(words)


def _always_returns(payload):
    from types import SimpleNamespace
    import json
    content = json.dumps(payload)

    def create(**_kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=content), finish_reason="stop")], usage=None)

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


class TrigramNearMissAcceptanceTests(unittest.TestCase):
    def test_predicate_accepts_only_trigram_only_failure_at_or_above_floor(self):
        from chunk_quality import (is_trigram_only_near_miss,
                                    ACCEPT_TRIGRAM_NEAR_MISS_FLOOR)

        def report(passed, codes, trigram):
            return {"passed": passed,
                    "findings": [{"code": code} for code in codes],
                    "metrics": {"ordered_trigram_recall": trigram}}

        self.assertFalse(is_trigram_only_near_miss(report(True, [], 0.99)))
        self.assertTrue(is_trigram_only_near_miss(
            report(False, ["low_ordered_trigram_recall"], ACCEPT_TRIGRAM_NEAR_MISS_FLOOR)))
        self.assertTrue(is_trigram_only_near_miss(
            report(False, ["low_ordered_trigram_recall"], 0.88)))
        self.assertFalse(is_trigram_only_near_miss(
            report(False, ["low_ordered_trigram_recall"],
                   ACCEPT_TRIGRAM_NEAR_MISS_FLOOR - 0.01)))
        # Any second defect (truncation, ratio, etc.) disqualifies it.
        self.assertFalse(is_trigram_only_near_miss(
            report(False, ["low_ordered_trigram_recall", "low_source_token_recall"], 0.88)))

    def test_near_miss_floor_uses_exact_recall_in_the_saved_report(self):
        import json
        from pathlib import Path
        import tempfile
        from chunk_quality import is_trigram_only_near_miss
        from utils import atomic_json_write
        for token_count, rotate, accepted in ((20003, True, False),
                                               (20002, False, True),
                                               (20003, False, True)):
            with self.subTest(token_count=token_count, rotate=rotate):
                words = [f"word{i}" for i in range(token_count)]
                output = words[1:] + words[:1] if rotate else words.copy()
                for index in range(4, 4 + 900 * 6, 6):
                    output[index], output[index + 1] = output[index + 1], output[index]
                expected = ((token_count - 2 - 3600 - int(rotate)) / (token_count - 2))
                from pass_quality import validate_segment_quality
                reports = [validate_chunk_quality(" ".join(words), [_entry(" ".join(output))]),
                           validate_segment_quality(" ".join(words),
                               [{"type": "NARRATOR", "text": " ".join(output)}])]
                for report in reports:
                    self.assertEqual({"low_ordered_trigram_recall"},
                                     {finding["code"] for finding in report["findings"]})
                    self.assertEqual(accepted, is_trigram_only_near_miss(report))
                    self.assertEqual(expected, report["metrics"]["ordered_trigram_recall"])
                    with tempfile.TemporaryDirectory() as tmp:
                        path = str(Path(tmp, "quality.json"))
                        atomic_json_write(report, path)
                        saved = json.loads(Path(path).read_text())
                    self.assertEqual(accepted, is_trigram_only_near_miss(saved))
                    self.assertEqual(expected, saved["metrics"]["ordered_trigram_recall"])

    def test_real_validator_produces_a_trigram_only_near_miss(self):
        from chunk_quality import is_trigram_only_near_miss
        source, near_miss = _trigram_near_miss_text()
        report = validate_chunk_quality(source, [_entry(near_miss)])

        self.assertTrue(is_trigram_only_near_miss(report))
        self.assertEqual({"low_ordered_trigram_recall"},
                         {finding["code"] for finding in report["findings"]})
        self.assertGreaterEqual(report["metrics"]["source_token_recall"], 0.90)

    def test_near_miss_accepted_only_after_full_and_split_exhaustion(self):
        # An unsplittable chunk (too short for split_failed_chunk) whose every
        # attempt is a trigram-only near-miss: full retries exhaust, no split is
        # possible, so the captured near-miss is accepted rather than failing.
        source, near_miss = _trigram_near_miss_text()
        self.assertEqual([], generate_script.split_failed_chunk(source))  # can't split
        client = _always_returns([_entry(near_miss)])
        params = generate_script.LLMGenParams("system", "{chunk}", 200, 0.1, 1)

        entries, adaptively_split = generate_script.process_chunk_adaptively(
            client, "model", source, 1, 1, params)

        self.assertTrue(entries)
        self.assertFalse(adaptively_split)
        self.assertFalse(validate_chunk_quality(source, entries)["passed"])
        from chunk_quality import is_trigram_only_near_miss
        self.assertTrue(is_trigram_only_near_miss(validate_chunk_quality(source, entries)))

    def test_near_miss_not_accepted_when_a_later_attempt_passes_cleanly(self):
        # Regression guard for zero blast radius: if a clean pass is still
        # reachable, the near-miss fallback must NOT pre-empt it.
        source, near_miss = _trigram_near_miss_text()
        clean = [_entry(source)]
        client = generate_script_test_client([[_entry(near_miss)], clean])
        params = generate_script.LLMGenParams("system", "{chunk}", 200, 0.1, 1)

        result = generate_script.process_chunk(
            client, "model", source, 1, 1, params, max_retries=1)

        self.assertEqual(clean, result)

    def test_split_recombination_accepted_as_near_miss(self):
        # The V23/V25 case: the full chunk never reaches near-miss quality (it
        # truncates), but each smaller split half does, and the recombined whole
        # lands as a trigram-only near-miss. Must be accepted, not forfeited.
        from types import SimpleNamespace
        import json
        import re
        # 300 words across sentence boundaries so split_failed_chunk can split.
        words = [f"word{index}" for index in range(300)]
        source = ". ".join(" ".join(words[i:i + 10]) for i in range(0, 300, 10)) + "."

        def create(**kwargs):
            chunk_words = re.findall(r"word\d+", kwargs["messages"][-1]["content"])
            if len(chunk_words) > 200:                 # the full chunk: truncate
                payload = [_entry(" ".join(chunk_words[:3]))]
            else:                                      # a split half: near-miss echo
                swapped = list(chunk_words)
                i = 0
                while i + 1 < len(swapped):
                    swapped[i], swapped[i + 1] = swapped[i + 1], swapped[i]
                    i += 30
                payload = [_entry(" ".join(swapped))]
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(payload)),
                finish_reason="stop")], usage=None)

        client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=create)))
        params = generate_script.LLMGenParams("system", "{chunk}", 400, 0.1, 1)

        entries, adaptively_split = generate_script.process_chunk_adaptively(
            client, "model", source, 1, 1, params)

        self.assertTrue(entries)
        self.assertTrue(adaptively_split)
        from chunk_quality import is_trigram_only_near_miss
        self.assertTrue(is_trigram_only_near_miss(validate_chunk_quality(source, entries)))

    def test_hard_failure_is_not_rescued_as_near_miss(self):
        # Severe truncation (fails source-token recall too) is never a near-miss,
        # so an unsplittable all-truncation chunk still fails outright.
        source = " ".join(f"word{index}" for index in range(100))
        truncated = [_entry("word0 word1 word2")]
        client = _always_returns(truncated)
        params = generate_script.LLMGenParams("system", "{chunk}", 200, 0.1, 1)

        entries, _ = generate_script.process_chunk_adaptively(
            client, "model", source, 1, 1, params)

        self.assertEqual([], entries)

    @staticmethod
    def _sequence_client(replies):
        from types import SimpleNamespace
        calls = []

        def create(**_kwargs):
            reply = replies[min(len(calls), len(replies) - 1)]
            calls.append(reply)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=reply),
                finish_reason="stop")], usage=None)

        client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=create)))
        return client, calls

    def test_temperature_zero_still_grants_the_near_miss_bonus_request(self):
        """#2376 gate 2: the bonus near-miss request stays at temperature 0.

        Main sent a fresh bonus request at 0.0, and that is a real retry on the
        client paths where a temperature-0 request is not deterministic: OpenAI
        reasoning models strip the sampling controls in
        `adapt_request_for_reasoning_model` (llm_provider.py), and the manual
        transport is answered by a human. #2336 does not need the removal, so
        main's request is restored. Stub replies: near miss, near miss, pass.
        At 0.0 that is three calls (the feedback retry, then the bonus call)
        and the passing reply is accepted.
        """
        import json

        source, near_miss = _trigram_near_miss_text()
        near_miss_reply = json.dumps([_entry(near_miss)])
        passing_reply = json.dumps([_entry(source)])
        client, calls = self._sequence_client(
            [near_miss_reply, near_miss_reply, passing_reply])
        params = generate_script.LLMGenParams("system", "{chunk}", 200, 0.0, 1)

        result = generate_script.process_chunk(
            client, "model", source, 1, 1, params, max_retries=1)

        self.assertEqual(3, len(calls))
        self.assertEqual([_entry(source)], result)




class NearMissAcrossSplitTests(unittest.TestCase):
    """A part that nearly succeeded must not be thrown away by its sibling.

    seriesb06 failed five times over two days on chunk 27. The full chunk never
    produced a trigram-only near-miss - its token recall was below 0.90 too, so
    two codes fired and nothing was captured. The adaptive split then produced
    one part at ordered_trigram_recall 0.8868, a clean trigram-only near-miss
    well over the 0.82 floor, and the sibling part failed outright. The
    any_part_failed path fell back to the TOP-level near-miss list, which was
    empty, and the whole book was forfeited.

    The 0.90 gate stays authoritative: the rebuilt chunk is accepted only if it
    is itself a trigram-only near-miss.
    """

    def test_a_failed_sibling_no_longer_discards_a_near_miss_part(self):
        source = ("First section " + "word " * 200 + ".\n\n" +
                  "Second section " + "word " * 200 + ".")
        first, second = generate_script.split_failed_chunk(source)
        # Part 1 fails outright; part 2 succeeds. Part 1 reports a near-miss,
        # which is what the old code dropped.
        near_miss_entries = [_entry(first)]

        def fake(client, model, chunk, num, total, params, previous_entries=None,
                 attempt_observer=None, near_miss_out=None):
            if chunk == source:
                return [], False
            if chunk == first:
                if near_miss_out is not None:
                    near_miss_out[:] = near_miss_entries
                return [], False
            return [_entry(second)], False

        with patch_family((badigadi_llm, generate_script), 'process_chunk', return_value=[]), \
             patch_family((badigadi_llm, generate_script), 'process_chunk_adaptively', side_effect=fake) as recursed:
            entries, split = _call_real_adaptive(source)
        self.assertTrue(split)
        self.assertEqual(near_miss_entries + [_entry(second)], entries)
        self.assertTrue(recursed.called)

    def test_a_rebuild_that_is_not_a_near_miss_is_still_refused(self):
        """The gate is not weakened: junk from a part must not get in."""
        source = ("First section " + "word " * 200 + ".\n\n" +
                  "Second section " + "word " * 200 + ".")
        first, second = generate_script.split_failed_chunk(source)

        def fake(client, model, chunk, num, total, params, previous_entries=None,
                 attempt_observer=None, near_miss_out=None):
            if chunk == source:
                return [], False
            if chunk == first:
                if near_miss_out is not None:
                    near_miss_out[:] = [_entry("nothing like the source")]
                return [], False
            return [_entry(second)], False

        with patch_family((badigadi_llm, generate_script), 'process_chunk', return_value=[]), \
             patch_family((badigadi_llm, generate_script), 'process_chunk_adaptively', side_effect=fake):
            entries, _ = _call_real_adaptive(source)
        self.assertEqual([], entries)

    def test_both_parts_failing_with_no_near_miss_still_fails(self):
        source = ("First section " + "word " * 200 + ".\n\n" +
                  "Second section " + "word " * 200 + ".")

        def fake(client, model, chunk, num, total, params, previous_entries=None,
                 attempt_observer=None, near_miss_out=None):
            return [], False

        with patch_family((badigadi_llm, generate_script), 'process_chunk', return_value=[]), \
             patch_family((badigadi_llm, generate_script), 'process_chunk_adaptively', side_effect=fake):
            entries, _ = _call_real_adaptive(source)
        self.assertEqual([], entries)


def _call_real_adaptive(source):
    """Call the real function while its recursive self-call is patched."""
    real = generate_script.process_chunk_adaptively.__wrapped__ \
        if hasattr(generate_script.process_chunk_adaptively, "__wrapped__") \
        else _ORIGINAL_ADAPTIVE
    return real(object(), "model", source, 1, 1, generate_script.LLMGenParams())


_ORIGINAL_ADAPTIVE = generate_script.process_chunk_adaptively


class AcceptedNearMissResumeTests(unittest.TestCase):
    def fixture(self, output):
        source, reordered = _trigram_near_miss_text()
        chunks = [source, " ".join("nextword" + str(i) for i in range(100))]
        params = generate_script.LLMGenParams("system", "{chunk}")
        book = "\n\n".join(chunks)
        fingerprint = generate_script.get_generation_fingerprint(book, chunks, "fixture", "http://fixture", params, 6000)
        entries = [_entry(reordered)]
        quality = validate_chunk_quality(chunks[0], entries)
        from chunk_quality import is_trigram_only_near_miss
        self.assertFalse(quality["passed"])
        self.assertTrue(is_trigram_only_near_miss(quality))
        accepted = [{"chunk_number": 1, "source_sha256": fingerprint["chunk_sha256"][0],
                     "entries": entries, "quality": quality, "near_miss_accepted": True,
                     "adaptively_split": True, "attempts": [{"outcome": "response_rejected"}]}]
        generate_script.save_generation_checkpoint(output, fingerprint, accepted)
        return book, chunks, params, fingerprint, accepted

    def test_roundtrip_keeps_explicitly_accepted_real_near_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / "book.json")
            book, chunks, params, fingerprint, accepted = self.fixture(output)
            checkpoint = Path(generate_script.get_generation_checkpoint_path(output))
            before = checkpoint.read_bytes()
            self.assertEqual(accepted, generate_script.load_generation_checkpoint(output, fingerprint))
            self.assertEqual(before, checkpoint.read_bytes())

    def test_actual_generation_resume_dispatches_only_remaining_chunk_and_preserves_failed_retry(self):
        import ast
        import io
        import json
        import time
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from script_preflight import audit_unicode_text
        tree = ast.parse(Path(generate_script.__file__).read_text())
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        start = next(i for i, node in enumerate(main.body) if isinstance(node, ast.Assign)
                     and any(isinstance(target, ast.Name) and target.id == "fingerprint" for target in node.targets))
        resume = compile(ast.Module(body=main.body[start:], type_ignores=[]), generate_script.__file__, "exec")
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / "book.json")
            book, chunks, params, fingerprint, accepted = self.fixture(output)
            source_path = Path(tmp) / "source.txt"
            source_path.write_text(book)
            source_hash = generate_script.get_file_sha256(str(source_path))
            checkpoint = Path(generate_script.get_generation_checkpoint_path(output))
            before = checkpoint.read_bytes()
            Path(output).write_bytes(b'[{"prior": true}]')
            def execute(process):
                namespace = dict(vars(generate_script), book_content=book, chunks=chunks, model_name="fixture",
                    base_url="http://fixture", gen_params=params, chunk_size=6000,
                    output_path=output, all_entries=[], chunk_times=[], start_time=time.monotonic(),
                    total_chunks=2, client=object(), source_normalizations=[], response_log="fixture.log",
                    data_dir=tmp, active_token=None, args=SimpleNamespace(output=output), source_unicode=audit_unicode_text(book),
                    input_file_path=str(source_path), input_sha256=source_hash,
                    request_preflight={})
                with patch_family((badigadi_llm, generate_script), 'process_chunk_adaptively', side_effect=process) as calls, \
                     redirect_stdout(io.StringIO()):
                    namespace["process_chunk_adaptively"] = generate_script.process_chunk_adaptively
                    exec(resume, namespace)
                return calls
            seen = []
            def fail(client, model, chunk, number, total, params, **kwargs):
                seen.append(number)
                self.assertEqual(accepted[0]["entries"], kwargs["previous_entries"])
                return [], False
            with self.assertRaises(SystemExit) as stopped:
                execute(fail)
            self.assertEqual(1, stopped.exception.code)
            self.assertEqual([2], seen)
            self.assertEqual(before, checkpoint.read_bytes())
            self.assertEqual(b'[{"prior": true}]', Path(output).read_bytes())
            seen.clear()
            def finish(client, model, chunk, number, total, params, **kwargs):
                seen.append(number)
                self.assertEqual(accepted[0]["entries"], kwargs["previous_entries"])
                return [_entry(chunks[1])], False
            execute(finish)
            self.assertEqual([2], seen)
            result = json.loads(Path(output).read_text())
            self.assertEqual([accepted[0]["entries"][0]["text"], chunks[1]], [entry["text"] for entry in result])
            manifest = json.loads(Path(generate_script.get_generation_quality_path(output)).read_text())
            self.assertEqual("complete", manifest["status"])
            self.assertEqual(1, manifest["near_miss_accepted_count"])
            self.assertFalse(checkpoint.exists())

    def test_marker_cannot_resume_hard_failures_wrong_source_or_malformed_quality(self):
        import copy
        from chunk_quality import ACCEPT_TRIGRAM_NEAR_MISS_FLOOR
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / "book.json")
            book, chunks, params, fingerprint, accepted = self.fixture(output)
            variants = [{"near_miss_accepted": False}, {"near_miss_accepted": "true"},
                        {"source_sha256": "other-source"}, {"quality": None},
                        {"quality": {"passed": "true"}},
                        {"quality": {"passed": False, "findings": [None]}},
                        {"quality": {"passed": False, "findings": [{"code": "low_ordered_trigram_recall"}], "metrics": []}}]
            for metric in (ACCEPT_TRIGRAM_NEAR_MISS_FLOOR - 0.01, float('nan'), "0.88"):
                quality = copy.deepcopy(accepted[0]["quality"])
                quality["metrics"]["ordered_trigram_recall"] = metric
                variants.append({"quality": quality})
            hard = copy.deepcopy(accepted[0]["quality"])
            hard["findings"].append({"code": "low_source_token_recall"})
            variants.append({"quality": hard})
            for changed in variants:
                with self.subTest(changed=changed):
                    rows = [{**copy.deepcopy(accepted[0]), **changed}]
                    generate_script.save_generation_checkpoint(output, fingerprint, rows)
                    checkpoint = Path(generate_script.get_generation_checkpoint_path(output))
                    before = checkpoint.read_bytes()
                    self.assertEqual([], generate_script.load_generation_checkpoint(output, fingerprint))
                    self.assertEqual(before, checkpoint.read_bytes())


_FILLER = (
    "amber birch cedar dune ember fjord glacier harbour island juniper kettle lantern "
    "meadow nectar orchard pebble quartz river saddle timber umber valley willow xenon "
    "yellow zephyr").split() * 12


class ContainedSeparateDuplicateGateTests(unittest.TestCase):
    LINE = "Where is the train?"

    def _source(self, occurrences=1):
        quotes = " ".join('"%s" she asked.' % self.LINE for _ in range(occurrences))
        return " ".join(_FILLER) + " " + quotes

    def _entries(self):
        return ([_entry(word) for word in _FILLER[:120]]
                + [_entry(self.LINE, "MARTA")]
                + [_entry(word) for word in _FILLER[120:]]
                + [_entry(self.LINE, "PORTER")])

    def test_separate_character_duplicate_fails_chunk_quality(self):
        report = validate_chunk_quality(self._source(), self._entries())

        codes = {finding["code"] for finding in report["findings"]}
        self.assertIn("source_unsupported_contained_duplicate", codes)
        self.assertEqual({"source_unsupported_contained_duplicate"}, codes)
        self.assertFalse(report["passed"])

    def test_source_backed_repeat_passes_chunk_quality(self):
        report = validate_chunk_quality(self._source(occurrences=2), self._entries())

        self.assertEqual([], report["findings"])
        self.assertTrue(report["passed"])

    def test_final_generation_gate_blocks_the_separate_duplicate(self):
        entries = self._entries()
        source = self._source()

        self.assertFalse(generate_script.passes_final_generation_gate(
            validate_chunk_quality(source, entries),
            generate_script.audit_script(entries, source)))
        self.assertTrue(generate_script.passes_final_generation_gate(
            validate_chunk_quality(self._source(occurrences=2), entries),
            generate_script.audit_script(entries, self._source(occurrences=2))))

    def test_mixed_unicode_normalisation_of_a_faithful_line_passes(self):
        composed, decomposed = "caf\u00e9", "cafe\u0301"
        source = (" ".join(_FILLER)
                  + ' "%s" she asked. "%s" he said.' % (composed, decomposed))
        entries = ([_entry(word) for word in _FILLER[:120]]
                   + [_entry(composed, "MARTA")]
                   + [_entry(word) for word in _FILLER[120:]]
                   + [_entry(composed, "PORTER")])

        report = validate_chunk_quality(source, entries)

        self.assertEqual([], report["findings"])
        self.assertTrue(report["passed"])

    def test_combining_marks_do_not_block_a_faithful_fused_thai_split(self):
        # The source fuses "\u0e41\u0e25\u0e49\u0e27" and
        # "\u0e40\u0e0a\u0e49\u0e32" (\u0e41\u0e25\u0e49\u0e27\u0e40\u0e0a\u0e49\u0e32)
        # beside the same marked word on its own; the split output reproduces
        # each copy once. A mark used to end the token, so the source looked
        # like it carried one copy and the faithful split blocked.
        source = " ".join(_FILLER) + " \u0e41\u0e25\u0e49\u0e27 \u0e41\u0e25\u0e49\u0e27\u0e40\u0e0a\u0e49\u0e32"
        entries = ([_entry(word) for word in _FILLER]
                   + [_entry("\u0e41\u0e25\u0e49\u0e27", "MARTA"),
                      _entry("\u0e41\u0e25\u0e49\u0e27", "PORTER"),
                      _entry("\u0e40\u0e0a\u0e49\u0e32", "ANNA")])

        report = validate_chunk_quality(source, entries)

        self.assertEqual([], report["findings"])
        self.assertTrue(report["passed"])

    def test_combining_marks_do_not_excuse_a_true_thai_repeat(self):
        source = " ".join(_FILLER) + " \u0e43\u0e0a\u0e48"
        entries = ([_entry(word) for word in _FILLER]
                   + [_entry("\u0e43\u0e0a\u0e48", "MARTA"),
                      _entry("\u0e43\u0e0a\u0e48", "PORTER")])

        report = validate_chunk_quality(source, entries)

        self.assertEqual({"source_unsupported_contained_duplicate"},
                         {finding["code"] for finding in report["findings"]})
        self.assertFalse(report["passed"])

    def test_unsegmented_reduplication_does_not_fail_chunk_quality(self):
        source = " ".join(_FILLER) + " \u306f\u3044 \u306f\u3044\u306f\u3044"
        # A faithful split of the fused token is adjacent; the old fixture was
        # non-adjacent because the whole-count rule ignored adjacency.
        entries = ([_entry(word) for word in _FILLER]
                   + [_entry("\u306f\u3044", "MARTA"), _entry("\u306f\u3044", "PORTER")])

        report = validate_chunk_quality(source, entries)

        self.assertNotIn("source_unsupported_contained_duplicate",
                         {finding["code"] for finding in report["findings"]})

    def test_final_generation_gate_blocks_a_duplicate_hidden_by_a_longer_word(self):
        source = (" ".join(_FILLER)
                  + " \u300c\u306f\u3044\u300d\u3068\u5f7c\u306f\u8a00\u3063\u305f\u3002 \u306f\u3044\u3051\u3044")
        entries = ([_entry(word) for word in _FILLER[:120]]
                   + [_entry("\u306f\u3044", "MARTA")]
                   + [_entry(word) for word in _FILLER[120:]]
                   + [_entry("\u306f\u3044", "PORTER")])

        chunk = validate_chunk_quality(source, entries)
        audit = generate_script.audit_script(entries, source)

        self.assertIn("source_unsupported_contained_duplicate",
                      {finding["code"] for finding in chunk["findings"]})
        self.assertEqual(1, audit["counts"]["blocking"])
        self.assertFalse(generate_script.passes_final_generation_gate(chunk, audit))

    def test_final_generation_gate_passes_a_faithful_fused_source_word(self):
        source = " ".join(_FILLER) + " \u5f7c\u306f\u306f\u3044\u3001\u306f\u3044\u3002"
        entries = ([_entry(word) for word in _FILLER]
                   + [_entry("\u5f7c\u306f"), _entry("\u306f\u3044", "MARTA"),
                      _entry("\u306f\u3044", "PORTER"), _entry("\u3002")])

        chunk = validate_chunk_quality(source, entries)
        audit = generate_script.audit_script(entries, source)

        self.assertNotIn("source_unsupported_contained_duplicate",
                         {finding["code"] for finding in chunk["findings"]})
        self.assertEqual(0, audit["counts"]["blocking"])
        self.assertTrue(generate_script.passes_final_generation_gate(chunk, audit))

    def test_final_generation_gate_blocks_a_run_emitted_whole_plus_split(self):
        source = " ".join(_FILLER) + " \u306f\u3044 \u306f\u3044\u306f\u3044"
        entries = ([_entry(word) for word in _FILLER]
                   + [_entry("\u306f\u3044", "MARTA"), _entry("\u306f\u3044", "PORTER"),
                      _entry("\u306f\u3044\u306f\u3044", "ANNA")])

        chunk = validate_chunk_quality(source, entries)
        audit = generate_script.audit_script(entries, source)

        self.assertIn("source_unsupported_contained_duplicate",
                      {finding["code"] for finding in chunk["findings"]})
        self.assertEqual(1, audit["counts"]["blocking"])
        self.assertFalse(generate_script.passes_final_generation_gate(chunk, audit))

    def test_final_generation_gate_blocks_a_dropped_word_hiding_a_duplicate(self):
        source = (" ".join(_FILLER)
                  + " he found nothing there and the thing was gone . No .")
        entries = ([_entry(word) for word in _FILLER]
                   + [_entry("he found there and the thing was gone"),
                      _entry("No.", "MARTA"), _entry("No.", "PORTER")])

        chunk = validate_chunk_quality(source, entries)
        audit = generate_script.audit_script(entries, source)

        self.assertIn("source_unsupported_contained_duplicate",
                      {finding["code"] for finding in chunk["findings"]})
        self.assertEqual(1, audit["counts"]["blocking"])
        self.assertFalse(generate_script.passes_final_generation_gate(chunk, audit))

    def test_final_generation_gate_blocks_a_remainder_emitted_elsewhere(self):
        source = (" ".join(_FILLER)
                  + " he went somit home with mit the dog . So .")
        entries = ([_entry(word) for word in _FILLER]
                   + [_entry("he went home with mit the dog"),
                      _entry("So.", "MARTA"), _entry("So.", "PORTER")])

        chunk = validate_chunk_quality(source, entries)
        audit = generate_script.audit_script(entries, source)

        self.assertIn("source_unsupported_contained_duplicate",
                      {finding["code"] for finding in chunk["findings"]})
        self.assertEqual(1, audit["counts"]["blocking"])
        self.assertFalse(generate_script.passes_final_generation_gate(chunk, audit))


def _reference_missing_source_spans(source_tokens, output_tokens):
    """Direct unguarded SequenceMatcher oracle for _missing_source_spans."""
    matcher = difflib.SequenceMatcher(None, source_tokens, output_tokens, autojunk=False)
    spans = []
    for tag, source_start, source_end, _output_start, _output_end in matcher.get_opcodes():
        if (tag in ("delete", "replace")
                and source_end - source_start >= chunk_quality.MIN_MISSING_SPAN_TOKENS):
            spans.append({
                "start_token": source_start,
                "token_count": source_end - source_start,
                "preview": " ".join(source_tokens[
                    source_start:min(source_end,
                                     source_start + chunk_quality.MISSING_SPAN_PREVIEW_TOKENS)]),
            })
    spans.sort(key=lambda span: (-span["token_count"], span["start_token"]))
    return spans[:chunk_quality.MAX_MISSING_SPANS]


_TOKEN_ALPHABET = st.one_of(
    st.sampled_from((
        "",
        "the",
        "and",
        "said",
        "harbor",
        "bridge",
        "caf\u00e9",
        "cafe\u0301",
        "\u5f7c",
        "\u306f",
        "\u3042",
        "\ud55c",
        "\u0e41",
        "\u043c\u0438\u0445\u0430\u0438\u043b",
        ".",
        ",",
        "!",
        "?",
        "\u2014",
        "\u201cquote\u201d",
    )),
    st.text(min_size=0, max_size=8),
)

_TOKEN_LIST = st.lists(_TOKEN_ALPHABET, min_size=0, max_size=40)


@st.composite
def _token_pair_strategy(draw):
    mode = draw(st.sampled_from((
        "equal",
        "replace_same_length",
        "reorder_same_set",
        "drop_slice",
        "independent",
    )))
    source = draw(_TOKEN_LIST)
    if mode == "equal":
        return source, list(source)
    if mode == "replace_same_length" and source:
        output = list(source)
        start = draw(st.integers(min_value=0, max_value=len(source) - 1))
        end = draw(st.integers(min_value=start + 1, max_value=len(source)))
        for index in range(start, end):
            output[index] = draw(_TOKEN_ALPHABET)
        return source, output
    if mode == "reorder_same_set" and len(source) >= 2:
        output = draw(st.permutations(source))
        return source, list(output)
    if mode == "drop_slice" and source:
        start = draw(st.integers(min_value=0, max_value=len(source) - 1))
        end = draw(st.integers(min_value=start + 1, max_value=len(source)))
        return source, source[:start] + source[end:]
    return source, draw(_TOKEN_LIST)


class SharedTokenPrefixTests(unittest.TestCase):
    def test_split_with_greater_source_character_keeps_the_extra_run(self):
        output = "a b one two three four five"
        # The z in az sorts after b, so the split is not an unchanged compound.
        _, extra = chunk_quality.get_token_diff_spans(["az", "old"], output.split())
        self.assertEqual([output], [span["preview"] for span in extra])

    def test_split_compounds_avoid_deprecated_path_comparison(self):
        source = ["snowdrift", "old"]
        output = "snow drift one two three four five".split()
        # Simulate Python 3.15 with warnings as errors, including the old direct import.
        with (warnings.catch_warnings(),
              patch("os.path.commonprefix", side_effect=DeprecationWarning, create=True) as deprecated,
              patch.object(chunk_quality, "commonprefix", deprecated, create=True)):
            warnings.simplefilter("error", DeprecationWarning)
            self.assertEqual(([], []), chunk_quality.get_token_diff_spans(source, output))
            self.assertEqual(([], []), chunk_quality.get_token_diff_spans(
                ["old", "snowdrift"], "one two three four five snow drift".split()))
            _, extra = chunk_quality.get_token_diff_spans(source, output + ["six"])
            self.assertEqual("one two three four five six", extra[0]["preview"])

    @given(pair=_token_pair_strategy())
    @example(pair=([], []))
    @example(pair=([], ["a"]))
    @example(pair=(["same"], ["same"]))
    @example(pair=(["snowdrift", "old"], "snow drift one two three four five".split()))
    @example(pair=(["az", "old"], "a b one two three four five".split()))
    @example(pair=(["a", "bc"], ["a", "bd"]))
    @example(pair=(["x", "abc"], ["y", "abc"]))
    @example(pair=(["a", "b"], ["ab", "c"]))
    def test_shared_prefix_matches_longest_equal_whole_token_prefixes(self, pair):
        source, output = pair
        matches = ((i, j) for i in range(1, len(source) + 1)
                   for j in range(1, len(output) + 1)
                   if "".join(source[:i]) == "".join(output[:j]))
        self.assertEqual(max(matches, default=(0, 0)), chunk_quality._get_shared_token_prefix(source, output))


class MissingSourceSpansFastPathTests(unittest.TestCase):
    """#4039: equal token lists skip SequenceMatcher with exact equivalence."""

    def test_property_tests_use_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(configured), 2)
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    def test_equal_token_lists_skip_sequence_matcher_and_match_reference(self):
        cases = (
            ("empty", []),
            ("single", ["alpha"]),
            ("distinct", [f"word{i}" for i in range(40)]),
            ("duplicates", ["warm", "rain", "fell", "over", "the", "bridge"] * 20),
            ("unicode_cjk_scripts", [
                "\u5f7c", "\u306f", "\u3042", "\u308a", "\u304c", "\u3068", "\u3046",
                "caf\u00e9", "cafe\u0301", "\u043c\u0438\u0445\u0430\u0438\u043b",
                "\ud55c", "\uae00", "\u0e41", "\u0e25", "\u0e49", "\u0e27",
            ]),
            ("punctuation_and_empty_tokens", ["", ".", ",", "!", "?", "\u2014", "\u201chi\u201d"]),
        )
        for label, tokens in cases:
            with self.subTest(case=label):
                expected = _reference_missing_source_spans(tokens, list(tokens))
                self.assertEqual([], expected)
                with patch.object(
                    chunk_quality,
                    "SequenceMatcher",
                    side_effect=AssertionError("SequenceMatcher must not run on equal tokens"),
                ) as matcher_mock:
                    # Distinct equal list copies (real caller shape) and aliased lists.
                    self.assertEqual(expected, chunk_quality._missing_source_spans(tokens, list(tokens)))
                    self.assertEqual(expected, chunk_quality._missing_source_spans(tokens, tokens))
                    self.assertEqual([], chunk_quality.get_missing_source_runs(tokens, list(tokens)))
                    matcher_mock.assert_not_called()

    def test_validate_segment_quality_skips_sequence_matcher_on_identical_chunk(self):
        from pass_quality import validate_segment_quality

        source = "Warm rain fell over the old stone harbor bridge tonight. " * 25
        with patch.object(
            chunk_quality,
            "SequenceMatcher",
            side_effect=AssertionError("SequenceMatcher must not run on identical text"),
        ) as matcher_mock:
            report = validate_segment_quality(source, [{"type": "NARRATOR", "text": source}])
        self.assertTrue(report["passed"], report["findings"])
        matcher_mock.assert_not_called()

    def test_differing_token_lists_call_sequence_matcher_and_preserve_exact_spans(self):
        long_drop = [f"miss{i}" for i in range(15)]
        tie_a = [f"tiea{i}" for i in range(6)]
        tie_b = [f"tieb{i}" for i in range(6)]
        tie_c = [f"tiec{i}" for i in range(6)]
        keep = [f"keep{i}" for i in range(3)]
        multi_source = keep + tie_a + keep + long_drop + keep + tie_b + keep + tie_c + keep
        multi_output = keep + keep + keep + keep + keep

        cases = (
            ("single_token_diff", ["one"], ["two"]),
            ("same_length_replacement", [f"src{i}" for i in range(10)], [f"out{i}" for i in range(10)]),
            ("same_set_reordered", ["a", "b", "c", "d", "e", "f", "g", "h"],
             ["h", "g", "f", "e", "d", "c", "b", "a"]),
            ("four_token_drop_under_min", ["k0", "d0", "d1", "d2", "d3", "k1"], ["k0", "k1"]),
            ("five_token_drop_at_min", ["k0", "d0", "d1", "d2", "d3", "d4", "k1"], ["k0", "k1"]),
            ("empty_source_nonempty_output", [], ["a", "b", "c", "d", "e"]),
            ("nonempty_source_empty_output", ["a", "b", "c", "d", "e", "f"], []),
            ("multiple_spans_ties_and_preview_cap", multi_source, multi_output),
            ("list_vs_tuple_equal_elements", ["a", "b", "c", "d", "e"], ("a", "b", "c", "d", "e")),
        )
        for label, source_tokens, output_tokens in cases:
            with self.subTest(case=label):
                expected = _reference_missing_source_spans(source_tokens, output_tokens)
                with patch.object(
                    chunk_quality, "SequenceMatcher", wraps=difflib.SequenceMatcher
                ) as matcher_spy:
                    actual = chunk_quality._missing_source_spans(source_tokens, output_tokens)
                self.assertEqual(expected, actual)
                self.assertEqual(1, matcher_spy.call_count)

        # Verify concrete span invariants for the multi-span case.
        multi_spans = chunk_quality._missing_source_spans(multi_source, multi_output)
        self.assertEqual(chunk_quality.MAX_MISSING_SPANS, len(multi_spans))
        self.assertEqual(15, multi_spans[0]["token_count"])
        self.assertEqual(" ".join(long_drop[:chunk_quality.MISSING_SPAN_PREVIEW_TOKENS]),
                         multi_spans[0]["preview"])
        self.assertEqual([6, 6], [span["token_count"] for span in multi_spans[1:]])
        self.assertLess(multi_spans[1]["start_token"], multi_spans[2]["start_token"])

    @given(tokens=_TOKEN_LIST)
    @example(tokens=[])
    @example(tokens=["warm", "rain", "fell", "over", "the", "old", "stone", "harbor", "bridge", "tonight"] * 10)
    @example(tokens=["same"] * 25)
    @example(tokens=["\u5f7c", "\u306f", "\u3042", "\u308a", "\u304c", "\u3068", "\u3046", "\u3068", "\u8a00", "\u3063", "\u305f"])
    @example(tokens=["", ".", "!", "?", "\u2014", "\u201cquote\u201d"])
    def test_property_equal_tokens_skip_sequence_matcher_and_match_reference(self, tokens):
        copy_tokens = list(tokens)
        expected = _reference_missing_source_spans(tokens, copy_tokens)
        with patch.object(
            chunk_quality, "SequenceMatcher", wraps=difflib.SequenceMatcher
        ) as matcher_spy:
            spans = chunk_quality._missing_source_spans(tokens, copy_tokens)
            runs = chunk_quality.get_missing_source_runs(tokens, copy_tokens)
        matcher_spy.assert_not_called()
        self.assertEqual([], expected)
        self.assertEqual(expected, spans)
        self.assertEqual([], runs)

    @given(pair=_token_pair_strategy())
    @example(pair=([], []))
    @example(pair=(
        ["warm", "rain", "fell", "over", "the", "old", "stone", "bridge"] * 8,
        ["warm", "rain", "fell", "over", "the", "old", "stone", "bridge"] * 8,
    ))
    @example(pair=(["a", "b", "c", "d", "e", "f"], ["x", "y", "z", "u", "v", "w"]))
    @example(pair=(["a", "b", "c", "d", "e", "f", "g", "h"], ["h", "g", "f", "e", "d", "c", "b", "a"]))
    @example(pair=(["k0", "m0", "m1", "m2", "m3", "m4", "m5", "k1"], ["k0", "k1"]))
    @example(pair=([], ["a", "b", "c", "d", "e"]))
    @example(pair=(
        ["\u5f7c", "\u306f", "\u3042", "\u308a", "\u304c", "\u3068", "\u3046", "\u3068", "\u8a00", "\u3063", "\u305f"],
        ["\u5f7c", "\u306f", "\u8a00", "\u3063", "\u305f"],
    ))
    def test_property_missing_source_spans_matches_sequence_matcher_for_all_pairs(self, pair):
        source_tokens, output_tokens = pair
        expected = _reference_missing_source_spans(source_tokens, output_tokens)
        with patch.object(
            chunk_quality, "SequenceMatcher", wraps=difflib.SequenceMatcher
        ) as matcher_spy:
            actual = chunk_quality._missing_source_spans(source_tokens, output_tokens)
        self.assertEqual(expected, actual)
        if source_tokens == output_tokens:
            matcher_spy.assert_not_called()
        else:
            self.assertEqual(1, matcher_spy.call_count)


if __name__ == "__main__":
    unittest.main()
