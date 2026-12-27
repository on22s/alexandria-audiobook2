import asyncio
import json
from collections import Counter
from pathlib import Path
import random
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from alexandria_alignment import is_same_number, is_spelled_number
from chunk_quality import validate_chunk_quality
from dialogue_spans import classify_german_high_marks, spoken_spans
import generate_script
from routers import scripts_library
from script_preflight import (audit_script, audit_unicode_text,
                              find_contained_source_duplicates,
                              find_seam_duplicate_narration,
                              get_boundary_insensitive_counter)
from zenith_contained_duplicates import (
    _build_number_spelling_digit_index,
    _claim_crosses_source_boundary,
    _number_spelling_digit_lines,
    _trusted_quotation_range,
)
from zenith_text_normalization import (
    _boundary_insensitive_key,
    _comparison_offset_map,
    _comparison_text,
    _raw_number_gap,
)
from script_repair import build_deterministic_repair
from speaker_repair import apply_speaker_selections, build_speaker_review
from content_repair import apply_content_selections, build_content_review


def _entry(text, speaker="Narrator", instruct="Read naturally"):
    return {"text": text, "speaker": speaker, "instruct": instruct}


class ScriptPreflightTests(unittest.TestCase):
    def test_non_string_entry_fields_are_blocking(self):
        report = audit_script([{"text": 123, "speaker": ["A"], "instruct": {}}])
        types = [f for f in report["findings"] if f["code"] == "invalid_field_type"]
        self.assertEqual({"text", "speaker", "instruct"},
                         {f["details"]["field"] for f in types})

    def test_content_review_is_selective_and_normalization_is_lossless(self):
        entries = [_entry("Copyright © Publisher", instruct="  Calm,   clear. "),
                   _entry("Chapter One", instruct="Dramatic and nuanced.")]
        review = build_content_review(entries)
        self.assertEqual([1], [item["entry_number"] for item in review["front_matter"]])
        self.assertEqual("Calm, clear.", review["direction_normalizations"][0]["suggested"])
        self.assertEqual(1, len(review["direction_normalizations"]))

    def test_content_apply_requires_expected_values_and_does_not_mutate(self):
        entries = [_entry("Copyright"), _entry("Story", instruct=" Old   direction ")]
        repair = apply_content_selections(entries,
            [{"entry_number": 1, "expected_text": "Copyright"}],
            [{"entry_number": 2, "expected_instruct": " Old   direction ",
              "new_instruct": "Old direction"}])
        self.assertEqual("Copyright", entries[0]["text"])
        self.assertEqual(["Story"], [entry["text"] for entry in repair["entries"]])
        self.assertEqual(" Old   direction ", entries[1]["instruct"])
        self.assertEqual("Old direction", repair["entries"][0]["instruct"])
        with self.assertRaises(ValueError):
            apply_content_selections(entries,
                [{"entry_number": 1, "expected_text": "Changed"}], [])
    def test_speaker_review_only_suggests_strong_third_person_case(self):
        entries = [_entry("Vunaro paused before he looked toward the door.", "VUNARO"),
                   _entry("She said she would return.", "VUNARO")]
        candidates = build_speaker_review(entries)
        self.assertEqual("NARRATOR", candidates[0]["suggested_speaker"])
        self.assertIsNone(candidates[1]["suggested_speaker"])
        self.assertEqual(2, candidates[0]["next"]["entry_number"])

    def test_speaker_apply_requires_expected_value_and_does_not_mutate(self):
        entries = [_entry("Vunaro looked around.", "VUNARO")]
        repaired = apply_speaker_selections(entries, [{"entry_number": 1,
            "expected_speaker": "VUNARO", "new_speaker": "NARRATOR"}])
        self.assertEqual("VUNARO", entries[0]["speaker"])
        self.assertEqual("NARRATOR", repaired["entries"][0]["speaker"])
        with self.assertRaises(ValueError):
            apply_speaker_selections(entries, [{"entry_number": 1,
                "expected_speaker": "NELORA", "new_speaker": "NARRATOR"}])
    def test_deterministic_repair_is_source_backed_and_does_not_mutate_input(self):
        entries = [_entry("Please take саге of it."), _entry("First repeated line."),
                   _entry("Second repeated line."), _entry("First repeated line."),
                   _entry("Second repeated line.")]
        original = json.loads(json.dumps(entries))
        source = "Please take саге of it. First repeated line. Second repeated line."

        repair = build_deterministic_repair(entries, source)

        self.assertEqual(original, entries)
        self.assertEqual("Please take care of it.", repair["entries"][0]["text"])
        self.assertEqual(3, len(repair["entries"]))
        self.assertEqual([], repair["unresolved"])

    def test_deterministic_repair_keeps_cyrillic_word_present_in_source(self):
        entries = [_entry("Он рос быстро.")]
        repair = build_deterministic_repair(entries, "Он рос быстро.")
        self.assertEqual(entries, repair["entries"])
        self.assertEqual([], repair["changes"])
        self.assertEqual([], repair["unresolved"])

    def test_deterministic_repair_refuses_unproven_unicode_and_keeps_source_duplicates(self):
        """Nothing is deleted here, and only the unicode token blocks.

        The source repeats this block, so emitting it twice is faithful
        transcription rather than a defect. It used to be reported as
        `unresolved`, which rejects the chunk: seriesb03 opens with its title
        eight times and could not be generated at all, failing chunk 1 of 49
        after 17 attempts in which the model was correct every time.

        The conservatism that matters is unchanged - the entries are still
        returned untouched, because deleting text the source supports would
        corrupt what the model was asked to reproduce. Only the BLOCKING
        changed, from rejecting the chunk to recording the decision.
        """
        entries = [_entry("Unknown жук token."), _entry("Repeated long first line."),
                   _entry("Repeated long second line."), _entry("Repeated long first line."),
                   _entry("Repeated long second line.")]
        source = "Repeated long first line. Repeated long second line. " * 2

        repair = build_deterministic_repair(entries, source)

        self.assertEqual(entries, repair["entries"])
        self.assertEqual(1, len(repair["unresolved"]))
        self.assertEqual("unsupported_cyrillic_character",
                         repair["unresolved"][0]["reason"])
        self.assertIn("adjacent_duplicate_block_kept",
                      [c.get("type") for c in repair["notes"]])

    def test_empty_entry_becomes_explicit_pause_on_previous_spoken_entry(self):
        entries = [_entry("Spoken line."), _entry("", instruct="A beat of silence."),
                   _entry("Following line.")]

        repair = build_deterministic_repair(entries, "Spoken line. Following line.")

        self.assertEqual(2, len(repair["entries"]))
        self.assertEqual(1000, repair["entries"][0]["pause_after"])
        self.assertEqual("empty_entry_to_pause", repair["changes"][0]["type"])
        self.assertNotIn("pause_after", entries[0])

    def test_empty_entry_repair_refuses_to_overwrite_existing_pause(self):
        previous = _entry("Spoken line.")
        previous["pause_after"] = 750
        entries = [previous, _entry("")]

        repair = build_deterministic_repair(entries, "Spoken line.")

        self.assertEqual(entries, repair["entries"])
        self.assertEqual("previous_pause_already_set", repair["unresolved"][0]["reason"])

    def test_empty_pause_is_attached_to_a_surviving_duplicate_block_row(self):
        block = [_entry("The first sufficiently long line."),
                 _entry("The second sufficiently long line.")]
        entries = block + [dict(entry) for entry in block] + [_entry("")]
        original = json.loads(json.dumps(entries))
        repair = build_deterministic_repair(entries, " ".join(e["text"] for e in block))
        self.assertEqual(2, len(repair["entries"]))
        self.assertEqual(1000, repair["entries"][1].get("pause_after"))
        self.assertEqual([], repair["unresolved"])
        pause = next(c for c in repair["changes"] if c["type"] == "empty_entry_to_pause")
        self.assertEqual(2, pause["pause_after_entry_number"])
        self.assertEqual(original, entries)

    def test_explicit_empty_pause_preserves_authored_duration_including_zero(self):
        for duration in (0, 500, 1500):
            with self.subTest(duration=duration):
                entries = [_entry("Spoken line."), {**_entry(""), "pause_after": duration},
                           _entry("Following line.")]
                original = json.loads(json.dumps(entries))
                repair = build_deterministic_repair(entries, "Spoken line. Following line.")
                self.assertEqual(2, len(repair["entries"]))
                self.assertEqual(duration, repair["entries"][0]["pause_after"])
                self.assertEqual(duration, repair["changes"][0]["pause_ms"])
                self.assertEqual([], repair["unresolved"])
                self.assertEqual(original, entries)

    def test_untransferable_empty_metadata_and_invalid_pause_are_not_discarded(self):
        for extra in ({"chapter": "Part Two"}, {"pause_after": -1},
                      {"pause_after": "500"}, {"pause_after": True}):
            with self.subTest(extra=extra):
                entries = [_entry("Spoken line."), {**_entry(""), **extra}]
                repair = build_deterministic_repair(entries, "Spoken line.")
                self.assertEqual(entries, repair["entries"])
                self.assertEqual([], repair["changes"])
                self.assertEqual(1, len(repair["unresolved"]))

    def test_saved_repair_preserves_pause_after_duplicate_removal_and_keeps_backup(self):
        block = [_entry("The first sufficiently long line."),
                 _entry("The second sufficiently long line.")]
        entries = block + [dict(entry) for entry in block] + [
            {**_entry(""), "pause_after": 500}, _entry("Following spoken line.")]
        with tempfile.TemporaryDirectory() as folder:
            scripts = Path(folder, "scripts"); scripts.mkdir()
            uploads = Path(folder, "uploads"); uploads.mkdir()
            script_path = scripts / "book.json"
            original = json.dumps(entries).encode()
            script_path.write_bytes(original)
            (uploads / "book.txt").write_text(
                " ".join(e["text"] for e in block) + " Following spoken line.")
            with patch.object(scripts_library, "SCRIPTS_DIR", str(scripts)), \
                 patch.object(scripts_library, "UPLOADS_DIR", str(uploads)):
                preview = asyncio.run(scripts_library.preview_deterministic_repair(
                    "book", scripts_library.ScriptRepairRequest(source_filename="book.txt")))
                result = asyncio.run(scripts_library.apply_deterministic_repair(
                    "book", scripts_library.ScriptRepairRequest(
                        source_filename="book.txt", expected_sha256=preview["sha256"])))
            saved = json.loads(script_path.read_bytes())
            self.assertEqual(3, len(saved))
            self.assertEqual(500, saved[1].get("pause_after"))
            self.assertEqual(original, (scripts / result["backup"]).read_bytes())
            from pydub import AudioSegment
            from tts import compute_timeline
            segment = AudioSegment(data=b"\x01\x10" * 2400, sample_width=2,
                                   frame_rate=24000, channels=1)
            timeline = compute_timeline([(entry, segment) for entry in saved],
                                        pause_ms=777, same_speaker_pause_ms=111)
            gap = AudioSegment.silent(duration=500).set_frame_rate(24000)
            self.assertAlmostEqual(gap.duration_seconds * 1000,
                timeline[2][2] - (timeline[1][2] + timeline[1][1].duration_seconds * 1000))

    def test_saved_repair_refuses_untransferable_empty_metadata_without_rewriting(self):
        entries = [_entry("Spoken line."), {**_entry(""), "chapter": "Part Two"}]
        with tempfile.TemporaryDirectory() as folder:
            scripts = Path(folder, "scripts"); scripts.mkdir()
            uploads = Path(folder, "uploads"); uploads.mkdir()
            path = scripts / "book.json"
            original = json.dumps(entries).encode()
            path.write_bytes(original)
            (uploads / "book.txt").write_text("Spoken line.")
            with patch.object(scripts_library, "SCRIPTS_DIR", str(scripts)), \
                 patch.object(scripts_library, "UPLOADS_DIR", str(uploads)):
                preview = asyncio.run(scripts_library.preview_deterministic_repair(
                    "book", scripts_library.ScriptRepairRequest(source_filename="book.txt")))
                self.assertTrue(preview["unresolved"])
                with self.assertRaises(HTTPException) as raised:
                    asyncio.run(scripts_library.apply_deterministic_repair(
                        "book", scripts_library.ScriptRepairRequest(
                            source_filename="book.txt", expected_sha256=preview["sha256"])))
            self.assertEqual(409, raised.exception.status_code)
            self.assertEqual(original, path.read_bytes())

    def test_saved_repair_cannot_use_embedded_source_tokens_to_authorize_deletion(self):
        block = [_entry("foo bar baz qux quux"),
                 _entry("another fabricated line fits five words")]
        entries = block + [dict(entry) for entry in block]
        with tempfile.TemporaryDirectory() as folder:
            scripts = Path(folder, "scripts"); scripts.mkdir()
            uploads = Path(folder, "uploads"); uploads.mkdir()
            path = scripts / "book.json"
            original = json.dumps(entries).encode()
            path.write_bytes(original)
            (uploads / "book.txt").write_text("pre" + " ".join(e["text"] for e in block))
            with patch.object(scripts_library, "SCRIPTS_DIR", str(scripts)), \
                 patch.object(scripts_library, "UPLOADS_DIR", str(uploads)):
                preview = asyncio.run(scripts_library.preview_deterministic_repair(
                    "book", scripts_library.ScriptRepairRequest(source_filename="book.txt")))
                with self.assertRaises(HTTPException) as raised:
                    asyncio.run(scripts_library.apply_deterministic_repair(
                        "book", scripts_library.ScriptRepairRequest(
                            source_filename="book.txt", expected_sha256=preview["sha256"])))
            self.assertEqual(409, raised.exception.status_code)
            self.assertTrue(preview["unresolved"])
            self.assertEqual(original, path.read_bytes())

    def test_reports_empty_text_and_cyrillic_homoglyphs_as_blocking(self):
        entries = [_entry(""), _entry("The саге was quiet.")]

        report = audit_script(entries)

        self.assertEqual(2, report["counts"]["blocking"])
        self.assertFalse(report["can_apply_repairs"])
        self.assertEqual(
            {"empty_text", "introduced_unicode_script"},
            {finding["code"] for finding in report["findings"]},
        )

    def test_nonprose_risk_is_manual_and_validation_state_is_explicit(self):
        report = audit_script([
            _entry("Reference AB-1234-Z"),
            _entry("Visit https://example.com/help"),
            _entry("One • Two • Three"),
            _entry("She arrived on 12 August 2026."),
        ])
        findings = [item for item in report["findings"]
                    if item["code"] == "nonprose_speech_risk"]
        self.assertEqual([1, 2, 3], [item["entry_numbers"][0] for item in findings])
        self.assertEqual(0, report["counts"]["blocking"])
        for finding in findings:
            validation = finding["details"]["validation"]
            self.assertTrue(validation["recommended"])
            self.assertEqual("not_run", validation["status"])
        identifier = findings[0]["details"]
        self.assertEqual("Reference AB-1234-Z.", identifier["normalized_preview"])
        self.assertEqual([{
            "type": "normalized_sentence_boundary", "trimmed_characters": 0,
            "appended_period": True}], identifier["transformations"])

    def test_legitimate_japanese_is_allowed_when_source_backed(self):
        report = audit_script([_entry("彼はありがとうと言った。")], "彼はありがとうと言った。")
        self.assertEqual(0, report["counts"]["blocking"])

    def test_introduced_hiragana_and_mixed_word_are_reported(self):
        report = audit_script([_entry("Vunあro saw a cat.")], "Vunaro saw a cat.")
        codes = {finding["code"] for finding in report["findings"]}
        self.assertIn("introduced_unicode_script", codes)
        self.assertIn("mixed_script_word", codes)

    def test_unicode_audit_reports_nfc_and_unsafe_characters(self):
        report = audit_unicode_text("Cafe\u0301\ufffd\x00")
        self.assertFalse(report["is_nfc"])
        self.assertEqual(1, report["replacement_character_count"])
        self.assertEqual(["U+0000"], report["unsafe_controls"])

    def test_reports_adjacent_multi_entry_duplicate_with_source_evidence(self):
        block = [_entry("A sufficiently long first line."), _entry("A sufficiently long second line.")]
        source = "A sufficiently long first line. A sufficiently long second line."

        report = audit_script(block + block, source)

        duplicate = next(f for f in report["findings"] if f["code"] == "adjacent_duplicate_block")
        self.assertEqual([1, 2, 3, 4], duplicate["entry_numbers"])
        self.assertEqual(1, duplicate["details"]["source_occurrences"])

    def test_does_not_flag_non_adjacent_or_short_repetition_as_duplicate_block(self):
        entries = [_entry("Yes."), _entry("Yes."), _entry("Long repeated phrase here."),
                   _entry("Intervening phrase here."), _entry("Long repeated phrase here.")]

        report = audit_script(entries)

        self.assertNotIn("adjacent_duplicate_block", {f["code"] for f in report["findings"]})

    def test_flags_paraphrased_adjacent_pair_as_non_blocking_manual_review(self):
        first = "The old sailor walked slowly down the narrow creaking wooden pier before dawn."
        second = "The old sailor walked slowly down the narrow creaking wooden dock before dawn."

        report = audit_script([_entry(first), _entry(second)], source_text=first)

        near_dup = next(f for f in report["findings"] if f["code"] == "adjacent_near_duplicate")
        self.assertEqual([1, 2], near_dup["entry_numbers"])
        self.assertEqual("manual_review", near_dup["severity"])
        self.assertGreaterEqual(near_dup["details"]["similarity"], 0.90)
        self.assertTrue(report["can_apply_repairs"])

    def test_flags_identical_adjacent_pair_too_short_for_block_detector(self):
        line = "A repeated sentence of decent length here."

        report = audit_script([_entry(line), _entry(line)], source_text=line)

        near_dup = next(f for f in report["findings"] if f["code"] == "adjacent_near_duplicate")
        self.assertEqual([1, 2], near_dup["entry_numbers"])
        self.assertEqual(1.0, near_dup["details"]["similarity"])

    def test_does_not_flag_near_duplicate_when_both_sides_are_source_backed(self):
        line = "The captain repeated the same warning twice."
        source = f"{line} {line}"

        report = audit_script([_entry(line), _entry(line)], source_text=source)

        self.assertNotIn("adjacent_near_duplicate", {f["code"] for f in report["findings"]})

    def test_does_not_flag_short_echo_as_near_duplicate(self):
        report = audit_script([_entry("No."), _entry("No.")])

        self.assertNotIn("adjacent_near_duplicate", {f["code"] for f in report["findings"]})

    def test_near_duplicate_skips_entries_already_covered_by_exact_block(self):
        block = [_entry("A sufficiently long first line."), _entry("A sufficiently long second line.")]
        source = "A sufficiently long first line. A sufficiently long second line."

        report = audit_script(block + block, source)

        codes = {f["code"] for f in report["findings"]}
        self.assertIn("adjacent_duplicate_block", codes)
        self.assertNotIn("adjacent_near_duplicate", codes)

    def test_does_not_flag_distinct_adjacent_entries_as_near_duplicate(self):
        entries = [_entry("The weather in the mountains was cold and clear this morning."),
                   _entry("My favorite recipe requires flour sugar eggs and melted butter today.")]

        report = audit_script(entries)

        self.assertNotIn("adjacent_near_duplicate", {f["code"] for f in report["findings"]})

    def test_audit_script_surfaces_near_duplicate_alongside_other_manual_review_findings(self):
        first = "The old sailor walked slowly down the narrow creaking wooden pier before dawn."
        second = "The old sailor walked slowly down the narrow creaking wooden dock before dawn."
        entries = [_entry(first), _entry(second), _entry("Some other line entirely.", instruct="")]

        report = audit_script(entries, source_text=first)

        codes = {f["code"] for f in report["findings"]}
        self.assertIn("adjacent_near_duplicate", codes)
        self.assertIn("missing_instruction", codes)
        near_dup = next(f for f in report["findings"] if f["code"] == "adjacent_near_duplicate")
        self.assertEqual([1, 2], near_dup["entry_numbers"])
        self.assertGreaterEqual(report["counts"]["manual_review"], 2)

    def test_reuses_generic_speaker_policy_and_only_reports_narration_for_character(self):
        import zenith_text_normalization

        # Keep the two configured name slots and all pronouns. Replace only
        # the names for this test, preserving the production boundaries and verbs.
        pattern = zenith_text_normalization._NARRATION_RE
        subjects = re.search(r"\(\?:([^()]*)\)", pattern.pattern)[1].split("|")
        pronouns = ["he", "she", "they"]
        self.assertEqual(pronouns, subjects[:3])
        self.assertEqual(2, len(set(subjects[3:])))
        synthetic = ["Sableton", "Orrivale"]
        configured = re.compile(pattern.pattern.replace(
            "|".join(subjects), "|".join(pronouns + synthetic), 1), pattern.flags)
        with patch.object(zenith_text_normalization, "_NARRATION_RE", configured):
            for subject in pronouns + synthetic:
                with self.subTest(subject=subject):
                    entries = [_entry(f"{subject} looked outside.", "Guard 2"),
                               _entry(f"{subject} looked outside.", "Narrator"),
                               _entry(f"{subject}stone looked outside.", "Reader")]
                    report = audit_script(entries, is_generic_speaker_fn=lambda name: name == "Guard 2")
                    generic = [f for f in report["findings"] if f["code"] == "generic_speaker"]
                    narration = [f for f in report["findings"]
                                 if f["code"] == "possible_misattributed_narration"]
                    self.assertEqual([[1]], [f["entry_numbers"] for f in generic])
                    self.assertEqual([[1]], [f["entry_numbers"] for f in narration])

    def test_endpoint_reads_saved_script_and_source_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp, "scripts")
            uploads = Path(tmp, "uploads")
            scripts.mkdir()
            uploads.mkdir()
            script_path = scripts / "book.json"
            source_path = uploads / "book.txt"
            original = json.dumps([_entry("The саге was quiet.")])
            script_path.write_text(original, encoding="utf-8")
            source_path.write_text("The sage was quiet.", encoding="utf-8")

            with patch.object(scripts_library, "SCRIPTS_DIR", str(scripts)), \
                 patch.object(scripts_library, "UPLOADS_DIR", str(uploads)):
                report = asyncio.run(scripts_library.preflight_saved_script(
                    "book", scripts_library.ScriptPreflightRequest(source_filename="book.txt")))

            self.assertEqual(1, report["counts"]["blocking"])
            self.assertEqual(original, script_path.read_text(encoding="utf-8"))

    def test_endpoint_rejects_non_text_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp, "scripts")
            scripts.mkdir()
            (scripts / "book.json").write_text("[]", encoding="utf-8")
            with patch.object(scripts_library, "SCRIPTS_DIR", str(scripts)):
                with self.assertRaises(HTTPException) as raised:
                    asyncio.run(scripts_library.preflight_saved_script(
                        "book", scripts_library.ScriptPreflightRequest(source_filename="book.epub")))
            self.assertEqual(400, raised.exception.status_code)

    def test_apply_requires_current_preview_and_creates_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp, "scripts")
            uploads = Path(tmp, "uploads")
            scripts.mkdir()
            uploads.mkdir()
            script_path = scripts / "book.json"
            script_path.write_text(json.dumps([_entry("Take саге.")]), encoding="utf-8")
            (uploads / "book.txt").write_text("Take саге.", encoding="utf-8")
            request = scripts_library.ScriptRepairRequest(source_filename="book.txt")

            with patch.object(scripts_library, "SCRIPTS_DIR", str(scripts)), \
                 patch.object(scripts_library, "UPLOADS_DIR", str(uploads)):
                preview = asyncio.run(scripts_library.preview_deterministic_repair("book", request))
                stale = scripts_library.ScriptRepairRequest(
                    source_filename="book.txt", expected_sha256="0" * 64)
                with self.assertRaises(HTTPException) as raised:
                    asyncio.run(scripts_library.apply_deterministic_repair("book", stale))
                apply_request = scripts_library.ScriptRepairRequest(
                    source_filename="book.txt", expected_sha256=preview["sha256"])
                result = asyncio.run(scripts_library.apply_deterministic_repair("book", apply_request))

            self.assertEqual(409, raised.exception.status_code)
            self.assertEqual("repaired", result["status"])
            self.assertEqual("Take care.", json.loads(script_path.read_text())[0]["text"])
            self.assertTrue((scripts / result["backup"]).exists())




class NearDuplicateNormalizationTests(unittest.TestCase):
    def test_case_and_punctuation_variants_need_two_source_occurrences(self):
        from script_preflight import find_adjacent_near_duplicate_entries
        first = 'The captain repeated the same warning twice.'
        variants = (first.upper(), 'The captain, repeated the same warning twice!',
                    'The captain repeated the same warning twice…')
        for second in variants:
            with self.subTest(second=second):
                direct = find_adjacent_near_duplicate_entries([first, second], first)
                self.assertEqual(1, len(direct))
                self.assertEqual([1, 2], direct[0]['entry_numbers'])
                self.assertEqual(1.0, direct[0]['details']['similarity'])
                self.assertEqual([False, False], direct[0]['details']['source_supported'])
                entries = [_entry(first), _entry(second)]
                before = json.loads(json.dumps(entries))
                report = audit_script(entries, first)
                findings = [f for f in report['findings'] if f['code'] == 'adjacent_near_duplicate']
                self.assertEqual(1, len(findings))
                self.assertEqual('manual_review', findings[0]['severity'])
                self.assertEqual(0, report['counts']['blocking'])
                self.assertEqual(before, entries)
                repeated_source = first + ' ' + first
                self.assertEqual([], find_adjacent_near_duplicate_entries([first, second], repeated_source))
                self.assertNotIn('adjacent_near_duplicate', {f['code'] for f in audit_script(entries, repeated_source)['findings']})

    def test_supported_distinct_near_lines_and_short_echoes_remain_unflagged(self):
        from script_preflight import find_adjacent_near_duplicate_entries
        first = 'The captain repeated the same warning twice before dawn today.'
        second = 'The captain repeated the same warning twice before sunset today.'
        self.assertEqual([], find_adjacent_near_duplicate_entries([first, second], first + ' ' + second))
        self.assertEqual([], find_adjacent_near_duplicate_entries(['No.', 'NO!'], 'No.'))
        self.assertEqual([], find_adjacent_near_duplicate_entries([
            first, 'Her favorite recipe calls for flour sugar and eggs.'], first))


class MixedSourceCyrillicRepairTests(unittest.TestCase):
    def test_source_backed_cyrillic_survives_mixed_prose_but_ocr_and_introductions_stay_guarded(self):
        import copy
        source = 'He said привет and left.'
        rows = [_entry(source), _entry('')]
        before = copy.deepcopy(rows)
        repair = build_deterministic_repair(rows, source)
        self.assertEqual([], repair['unresolved'])
        self.assertEqual(source, repair['entries'][0]['text'])
        self.assertTrue(any(row['type'] == 'empty_entry_to_pause' for row in repair['changes']))
        self.assertEqual(before, rows)
        introduced = build_deterministic_repair([_entry(source)], 'He said hello and left.')
        self.assertTrue(any(row['reason'] == 'unsupported_cyrillic_character' for row in introduced['unresolved']))
        corruption = build_deterministic_repair([_entry('Please take саге of it.')], 'Please take саге of it.')
        self.assertEqual('Please take care of it.', corruption['entries'][0]['text'])
        self.assertEqual([], corruption['unresolved'])


class MixedSourceRepairRouteTests(unittest.TestCase):
    def test_native_preview_apply_preserves_mixed_source_word_and_refuses_introduced_word(self):
        for source_backed in (True, False):
            with self.subTest(source_backed=source_backed), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); scripts = root / 'scripts'; scripts.mkdir(); uploads = root / 'uploads'; uploads.mkdir()
                rows = [_entry('He said привет and left.'), _entry(''), _entry('Following synthetic line.')]
                book = scripts / 'book.json'; book.write_text(json.dumps(rows)); before = book.read_bytes()
                source = uploads / 'source.txt'; source.write_text(('He said привет and left.' if source_backed else 'He said hello and left.') + ' Following synthetic line.', encoding='utf-8'); source_before = source.read_bytes()
                with patch.object(scripts_library, 'SCRIPTS_DIR', str(scripts)), patch.object(scripts_library, 'UPLOADS_DIR', str(uploads)):
                    preview = scripts_library._preview_deterministic_repair_sync('book', scripts_library.ScriptRepairRequest(source_filename='source.txt'))
                    request = scripts_library.ScriptRepairRequest(source_filename='source.txt', expected_sha256=preview['sha256'])
                    if source_backed:
                        result = scripts_library._apply_deterministic_repair_sync('book', request)
                        self.assertEqual('repaired', result['status'])
                        saved = json.loads(book.read_text())
                        self.assertEqual(rows[0]['text'], saved[0]['text'])
                        self.assertGreater(saved[0]['pause_after'], 0)
                        self.assertEqual(before, (scripts / result['backup']).read_bytes())
                    else:
                        with self.assertRaises(HTTPException) as refused:
                            scripts_library._apply_deterministic_repair_sync('book', request)
                        self.assertEqual(409, refused.exception.status_code)
                        self.assertEqual(before, book.read_bytes())
                self.assertEqual(source_before, source.read_bytes())


_SEPARATE_DUPLICATE_FILLER = (
    "amber birch cedar dune ember fjord glacier harbour island juniper kettle lantern "
    "meadow nectar orchard pebble quartz river saddle timber umber valley willow xenon "
    "yellow zephyr").split() * 5

# (as written with a typography variant, the same words plainly)
_TYPOGRAPHY_VARIANTS = (
    ("Wel\u00adcome", "Welcome"),   # soft hyphen
    ("Can\u0060t", "Can't"),        # grave accent
    ("Can\u00b4t", "Can't"),        # acute accent
    ("Can\u2018t", "Can't"),        # left single quotation mark
    ("Can\u02bct", "Can't"),        # modifier letter apostrophe
    ("\uff2f\uff2b", "OK"),         # full-width Latin letters
)


class ContainedSeparateDuplicateTests(unittest.TestCase):
    """A line repeated as separate character entries is still source-counted."""

    LINE = "Where is the train?"

    def _entries(self, line=None):
        before = [_entry(word) for word in _SEPARATE_DUPLICATE_FILLER[:60]]
        after = [_entry(word) for word in _SEPARATE_DUPLICATE_FILLER[60:]]
        return (before + [_entry(line or self.LINE, "MARTA")] + after
                + [_entry(line or self.LINE, "PORTER")])

    def _adjacent_entries(self, line, copies=2):
        """A faithful split of one fused source token: the copies are adjacent."""
        return ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER]
                + [_entry(line, "C%d" % k) for k in range(copies)])

    def _source(self, occurrences=1, extra=""):
        quotes = " ".join('"%s" she asked.' % self.LINE for _ in range(occurrences))
        return " ".join(_SEPARATE_DUPLICATE_FILLER) + extra + " " + quotes

    def _duplicate_findings(self, entries, source):
        return [finding for finding in find_contained_source_duplicates(entries, source)
                if finding["code"] == "contained_source_duplicate"]

    def test_separate_character_duplicate_is_reported(self):
        entries = self._entries()
        findings = self._duplicate_findings(entries, self._source())

        self.assertEqual(1, len(findings))
        duplicate = findings[0]
        self.assertEqual("blocking", duplicate["severity"])
        self.assertEqual([61, 132], duplicate["entry_numbers"])
        self.assertEqual(1, duplicate["details"]["source_occurrences"])
        self.assertEqual(2, duplicate["details"]["all_text_occurrences"])
        self.assertEqual(2, duplicate["details"]["output_quotation_occurrences"])

    def test_two_source_occurrences_are_a_legitimate_repeat(self):
        self.assertEqual([], self._duplicate_findings(self._entries(), self._source(2)))

    def test_short_line_repeated_as_often_as_the_source_is_not_reported(self):
        source = " ".join(_SEPARATE_DUPLICATE_FILLER) + ' "Yes." "Yes." "Yes."'
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER]
                   + [_entry("Yes.", "MARTA"), _entry("Yes.", "PORTER"),
                      _entry("Yes.", "ANNA")])

        self.assertEqual([], self._duplicate_findings(entries, source))

    def test_case_punctuation_and_quote_style_follow_the_source_count(self):
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER]
                   + [_entry("yes.", "MARTA"), _entry("Yes", "PORTER")])
        repeated = " ".join(_SEPARATE_DUPLICATE_FILLER) + " \u201cYES!\u201d he said. \u00abyes\u00bb she said."
        single = " ".join(_SEPARATE_DUPLICATE_FILLER) + " \u201cYES!\u201d he said."

        self.assertEqual([], self._duplicate_findings(entries, repeated))
        self.assertTrue(self._duplicate_findings(entries, single))

    def test_japanese_quoted_line_follows_the_source_count(self):
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER]
                   + [_entry("\u306f\u3044", "MARTA"), _entry("\u306f\u3044", "PORTER")])
        once = " ".join(_SEPARATE_DUPLICATE_FILLER) + " \u300c\u306f\u3044\u300d\u3068\u5f7c\u306f\u8a00\u3063\u305f\u3002"
        twice = once + " \u300c\u306f\u3044\u300d\u3068\u5f7c\u5973\u306f\u7b54\u3048\u305f\u3002"

        finding = self._duplicate_findings(entries, once)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual([], self._duplicate_findings(entries, twice))

    def test_line_split_across_two_entries_is_not_reported(self):
        source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                  + ' "Do not wait for me" she said.')
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER]
                   + [_entry("Do not wait", "MARTA"), _entry("for me", "MARTA")])

        self.assertEqual([], self._duplicate_findings(entries, source))

    def test_unrelated_line_is_not_downgraded_by_a_number_elsewhere(self):
        # "Where is the train?" cannot be the spelled form of "2", so a
        # chapter number rendered as words elsewhere must not excuse its repeat.
        findings = self._duplicate_findings(self._entries(),
                                            self._source(extra=" Chapter 2."))

        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertFalse(findings[0]["details"]["rendering_capacity_unknown"])
        self.assertEqual(0, findings[0]["details"]["unemitted_source_split_support"])

    def test_missing_source_abstains(self):
        entries = self._entries()

        self.assertEqual([], find_contained_source_duplicates(entries, None))
        self.assertNotIn("contained_source_duplicate",
                         {finding["code"] for finding in audit_script(entries)["findings"]})

    def test_mixed_unicode_normalisation_of_one_word_is_not_a_duplicate(self):
        composed, decomposed = "caf\u00e9", "cafe\u0301"
        source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                  + ' "%s" she said. "%s" he said.' % (composed, decomposed))

        self.assertEqual([], self._duplicate_findings(self._entries(composed), source))
        self.assertEqual([], self._duplicate_findings(self._entries(decomposed), source))

    def test_one_source_word_still_counts_an_extra_copy_in_either_spelling(self):
        composed, decomposed = "caf\u00e9", "cafe\u0301"
        for source_word, emitted in ((decomposed, composed), (composed, decomposed)):
            with self.subTest(source_word=source_word):
                source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                          + ' "%s" she said.' % source_word)
                findings = self._duplicate_findings(self._entries(emitted), source)

                self.assertEqual(1, len(findings))
                self.assertEqual("blocking", findings[0]["severity"])
                self.assertEqual(1, findings[0]["details"]["source_occurrences"])

    def test_audit_script_does_not_block_a_mixed_normalisation_copy(self):
        source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                  + ' "caf\u00e9" she said. "cafe\u0301" he said.')
        report = audit_script(self._entries("caf\u00e9"), source)

        self.assertEqual(0, report["counts"]["blocking"])

    def test_combining_marks_keep_a_faithful_fused_thai_split_unblocked(self):
        # _WORD_RE cannot match a combining mark, so "\u0e41\u0e25\u0e49\u0e27"
        # tokenized as "\u0e41\u0e25" + "\u0e27"; the fused source
        # "\u0e41\u0e25\u0e49\u0e27\u0e40\u0e0a\u0e49\u0e32" then looked
        # like one extra copy of a phrase the source carried once.
        source = "\u0e41\u0e25\u0e49\u0e27 \u0e41\u0e25\u0e49\u0e27\u0e40\u0e0a\u0e49\u0e32"
        entries = [_entry("\u0e41\u0e25\u0e49\u0e27", "MARTA"),
                   _entry("\u0e41\u0e25\u0e49\u0e27", "PORTER"),
                   _entry("\u0e40\u0e0a\u0e49\u0e32", "ANNA")]

        blocking = [finding for finding in self._duplicate_findings(entries, source)
                    if finding["severity"] == "blocking"]
        self.assertEqual([], blocking)
        self.assertEqual(0, audit_script(entries, source)["counts"]["blocking"])

    def test_marked_thai_words_with_different_tones_stay_distinct(self):
        # \u0e01\u0e48\u0e32 and \u0e01\u0e49\u0e32 differ only by a mark.
        # Dropping marks would merge them, so a source carrying both would look
        # like it carried two copies of whichever one the output repeated.
        source = "\u0e01\u0e48\u0e32 \u0e01\u0e49\u0e32"
        both_once = [_entry("\u0e01\u0e48\u0e32", "MARTA"),
                     _entry("\u0e01\u0e49\u0e32", "PORTER")]
        one_twice = [_entry("\u0e01\u0e48\u0e32", "MARTA"),
                     _entry("\u0e01\u0e48\u0e32", "PORTER")]

        self.assertEqual([], self._duplicate_findings(both_once, source))
        findings = self._duplicate_findings(one_twice, source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(1, audit_script(one_twice, source)["counts"]["blocking"])

    def test_casefold_produced_mark_agrees_with_the_decomposed_spelling(self):
        # "\u0130".casefold() is "i\u0307". A source "\u0130stanbul" and an
        # emitted "i\u0307stanbul" must be one word, so case folding happens
        # before any mark handling.
        entries = [_entry("i\u0307stanbul", "MARTA"),
                   _entry("i\u0307stanbul", "PORTER")]

        findings = self._duplicate_findings(entries, "\u0130stanbul")
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])

    def test_source_typography_variants_are_not_an_extra_copy(self):
        # The source carries the line twice, once in a typography variant. The
        # model wrote both copies plainly, which is the same line twice.
        for variant, plain in _TYPOGRAPHY_VARIANTS:
            with self.subTest(variant=variant):
                source = f'"{variant}." He left. "{plain}," she said.'
                entries = [_entry(f"{plain}.", "MARTA"), _entry("He left."),
                           _entry(f"{plain}.", "PORTER"), _entry("she said.")]

                self.assertEqual([], self._duplicate_findings(entries, source))

    def test_output_typography_variants_are_not_an_extra_copy(self):
        # The reverse: plain in the source twice, one emitted copy in a variant.
        for variant, plain in _TYPOGRAPHY_VARIANTS:
            with self.subTest(variant=variant):
                source = f'"{plain}." He left. "{plain}," she said.'
                entries = [_entry(f"{plain}.", "MARTA"), _entry("He left."),
                           _entry(f"{variant}.", "PORTER"), _entry("she said.")]

                self.assertEqual([], self._duplicate_findings(entries, source))

    def test_a_real_duplicate_differing_only_in_typography_still_blocks(self):
        # The source carries the line once; the two emitted copies differ only
        # by typography, which is not two different lines.
        for variant, plain in _TYPOGRAPHY_VARIANTS:
            with self.subTest(variant=variant):
                source = f'"{plain}," she said.'
                entries = [_entry(f"{variant}.", "MARTA"), _entry("she said."),
                           _entry(f"{plain}.", "PORTER")]

                finding = self._duplicate_findings(entries, source)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])
                self.assertEqual(2, finding["details"]["all_text_occurrences"])

    def test_a_source_word_boundary_accepts_the_spaced_and_fused_spelling(self):
        # U+200B is a word boundary (#2316): "Go\u200bhome" in the source is one
        # copy of the two words "Go home". Writing them twice is a duplicate
        # whether the model keeps the boundary, writes a space, or drops it; a
        # kept boundary in the output must compare equal to both source keys.
        source = '"Go\u200bhome," she said.'
        for line in ("Go home", "Gohome", "Go\u200bhome"):
            with self.subTest(line=line):
                entries = [_entry(line + ".", "MARTA"), _entry("she said."),
                           _entry(line + ".", "PORTER")]

                finding = self._duplicate_findings(entries, source)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])
                self.assertEqual(2, finding["details"]["all_text_occurrences"])

    def test_a_faithful_single_copy_is_clean_under_either_boundary_spelling(self):
        # The same one source copy, emitted once, is not a finding in any
        # spelling: spaced or kept must not be read as a repeat, and fused must
        # not lose the source's word coverage.
        source = '"Go\u200bhome," she said.'
        for line in ("Go home", "Gohome", "Go\u200bhome"):
            with self.subTest(line=line):
                entries = [_entry(line + ".", "MARTA"), _entry("she said.")]

                self.assertEqual([], self._duplicate_findings(entries, source))
                report = audit_script(entries, source)
                self.assertEqual(0, report["counts"]["blocking"])
                self.assertNotIn("low_source_word_coverage",
                                 {finding["code"] for finding in report["findings"]})

    def test_a_thai_boundary_character_accepts_the_spaced_spelling(self):
        # The reported failure: the source carries "สวัสดี\u200bครับ" once, the
        # model writes the two words with a space three times, and the fused
        # source key alone matched nothing.
        source = '"สวัสดี\u200bครับ" เธอพูด'
        spaced = "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35 \u0e04\u0e23\u0e31\u0e1a"
        fused = "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e04\u0e23\u0e31\u0e1a"

        finding = self._duplicate_findings(
            [_entry(spaced, "C%d" % index) for index in range(3)], source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(3, finding["details"]["all_text_occurrences"])
        self.assertEqual("blocking",
                         self._duplicate_findings(
                             [_entry(fused, "C%d" % index) for index in range(3)],
                             source)[0]["severity"])

    def test_a_source_with_two_boundary_copies_carries_both_into_capacity(self):
        # Two source copies of the same boundary-bearing line stay two copies
        # after the boundary is resolved, so a third written copy still blocks.
        source = "Go\u200bhome. Then the rain came. Go\u200bhome."
        faithful = [_entry("Go home.", "MARTA"), _entry("Then the rain came."),
                    _entry("Go home.", "PORTER")]

        self.assertEqual([], self._duplicate_findings(faithful, source))
        finding = self._duplicate_findings(faithful + [_entry("Go home.", "ANNA")],
                                           source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(2, finding["details"]["source_occurrences"])
        self.assertEqual(3, finding["details"]["all_text_occurrences"])

    def test_a_word_joiner_is_not_a_word_boundary(self):
        # U+2060 is the opposite of U+200B (#2316): it joins what it sits
        # between and is deleted, never turned into a space, so the fused
        # spelling is the source's one word. Both spellings share that single
        # copy of capacity (and that fused token must not be credited a second
        # time as unemitted split support), so two copies in either spelling
        # block.
        source = "Go\u2060home"
        fused = [_entry("Gohome", "MARTA"), _entry("Gohome", "PORTER")]
        spaced = [_entry("Go home", "MARTA"), _entry("Go home", "PORTER")]

        finding = self._duplicate_findings(fused, source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual([], self._duplicate_findings(spaced[:1], source))
        finding = self._duplicate_findings(spaced, source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(0, finding["details"]["unemitted_source_split_support"])

    def test_an_output_boundary_does_not_change_a_source_without_one(self):
        # A source with no boundary character has one spelling, so an output
        # that keeps a ZWSP keeps the previous treatment (deleted): the line is
        # the source's one word and two copies still block.
        source = '"Gohome," she said.'
        kept = "Go\u200bhome"
        duplicate = [_entry(kept + ".", "MARTA"), _entry("she said."),
                     _entry(kept + ".", "PORTER")]

        finding = self._duplicate_findings(duplicate, source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])
        self.assertEqual([], self._duplicate_findings(
            [_entry(kept + ".", "MARTA"), _entry("she said.")], source))

    def test_mixed_boundary_source_keeps_two_copies_for_every_output_spelling(self):
        # The source carries the line twice, once spaced and once with U+200B.
        # Capacity is per line, not per spelling, so either written spelling is
        # clean twice and blocks on a third copy. This is also the over-grant
        # example: two source copies must stay two, never three or four.
        source = '"Go home," she said. "Go\u200bhome," he said.'
        for line in ("Go home", "Gohome", "Go\u200bhome"):
            with self.subTest(line=line):
                faithful = [_entry(line + ".", "MARTA"), _entry("she said."),
                            _entry(line + ".", "PORTER"), _entry("he said.")]
                self.assertEqual([], self._duplicate_findings(faithful, source))
                finding = self._duplicate_findings(
                    faithful + [_entry(line + ".", "ANNA")], source)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(2, finding["details"]["source_occurrences"])
                self.assertEqual(3, finding["details"]["all_text_occurrences"])

    def test_a_kept_boundary_matches_a_spaced_source_without_one(self):
        # The source has no U+200B; a ZWSP the model kept is still a word break,
        # so it is one copy of the spaced line and a second copy blocks.
        cases = (
            ('"Go home," she said.', "Go\u200bhome", "."),
            ('"สวัสดี ครับ" เธอพูด', "สวัสดี\u200bครับ", ""),
        )
        for source, line, suffix in cases:
            with self.subTest(line=line):
                self.assertEqual([], self._duplicate_findings(
                    [_entry(line + suffix, "MARTA")], source))
                finding = self._duplicate_findings(
                    [_entry(line + suffix, "MARTA"),
                     _entry(line + suffix, "PORTER")], source)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])
                self.assertEqual(2, finding["details"]["all_text_occurrences"])

    def test_zwsp_positions_do_not_change_capacity(self):
        # Start, end, repeated and next-to-punctuation positions are all the
        # same word break, so the line still has one source copy.
        cases = (
            ('"\u200bGo home," she said.', "Go home"),
            ('"Go home\u200b," she said.', "Go home"),
            ('"Go\u200b\u200bhome," she said.', "Go home"),
            ('"Go home.\u200b" she said.', "Go home"),
        )
        for source, line in cases:
            with self.subTest(source=source):
                self.assertEqual([], self._duplicate_findings(
                    [_entry(line + ".", "MARTA"), _entry("she said.")], source))
                finding = self._duplicate_findings(
                    [_entry(line + ".", "MARTA"), _entry("she said."),
                     _entry(line + ".", "PORTER")], source)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])

    def test_a_cjk_word_with_an_internal_zwsp_is_one_word(self):
        # A line-break hint inside a CJK word must not make the word two.
        source = '"東\u200b京," she said.'
        self.assertEqual([], self._duplicate_findings(
            [_entry("東京", "MARTA"), _entry("she said.")], source))
        finding = self._duplicate_findings(
            [_entry("東京", "MARTA"), _entry("she said."),
             _entry("東京", "PORTER")], source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])

        # One spaced copy and one intra-word-ZWSP copy are two source copies
        # of the same fused line, not one.
        mixed = "東 京. Then the rain came. 東\u200b京."
        faithful = [_entry("東京", "MARTA"), _entry("Then the rain came."),
                    _entry("東京", "PORTER")]
        self.assertEqual([], self._duplicate_findings(faithful, mixed))

    def test_punctuation_still_separates_two_boundary_lines(self):
        # The spelling-independent count fuses tokens across whitespace, never
        # across punctuation: "Go. Home" is not one copy of "Gohome".
        source = "Go. Home\u200b."
        entries = [_entry("Gohome.", "MARTA"), _entry("Gohome.", "PORTER")]

        self.assertEqual([], self._duplicate_findings(entries, source))

    def test_a_boundary_line_is_not_counted_inside_a_longer_word(self):
        # A copy must start and end on token boundaries, so "Gohome" is not a
        # source copy of "Gohomework".
        source = "Gohomework\u200b."
        entries = [_entry("Gohome.", "MARTA"), _entry("Gohome.", "PORTER")]

        self.assertEqual([], self._duplicate_findings(entries, source))

    def test_boundary_capacity_counts_non_overlapping_copies_only(self):
        # "gogo" appears once (two "go" tokens) followed by another "go". The
        # overlapping second start must not turn one source copy into two and
        # let a genuine duplicate through.
        source = "go\u200bgo\u200bgo"
        finding = self._duplicate_findings(
            [_entry("Gogo", "MARTA"), _entry("Gogo", "PORTER")], source)[0]

        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])

    def test_capacity_is_per_line_not_per_spelling(self):
        # A plain source with no U+200B still spells one line two ways: "the
        # cat" and "thecat" are two copies. The spelling-independent count
        # gives each spelling capacity two without letting unemitted split
        # support credit the same fused token a second time, so a third copy in
        # either spelling blocks.
        source = '"the cat" sat. Then thecat left.'
        for line in ("the cat.", "thecat."):
            with self.subTest(line=line):
                faithful = [_entry(line, "MARTA"), _entry("sat."),
                            _entry(line, "PORTER"), _entry("Then left.")]
                self.assertEqual([], self._duplicate_findings(faithful, source))
                extra = faithful + [_entry(line, "ANNA")]
                finding = self._duplicate_findings(extra, source)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(2, finding["details"]["source_occurrences"])
                self.assertEqual(3, finding["details"]["all_text_occurrences"])
                self.assertEqual(0, finding["details"]["unemitted_source_split_support"])
                self.assertFalse(generate_script.passes_final_generation_gate(
                    validate_chunk_quality(source, extra),
                    audit_script(extra, source)))

    def test_fused_source_copies_are_not_counted_twice_in_support(self):
        # N fused whole-token copies counted into capacity by the
        # spelling-independent counter must never be credited again by
        # unspent_token_support (which otherwise allowed 2N spaced emissions).
        source = "The thecat sat. Then thecat ran."
        entries = [_entry("the cat", "C%d" % index) for index in range(4)]
        self.assertEqual([], self._duplicate_findings(entries[:2], source))
        for count in (3, 4):
            with self.subTest(count=count):
                finding = self._duplicate_findings(entries[:count], source)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(2, finding["details"]["source_occurrences"])
                self.assertEqual(count, finding["details"]["all_text_occurrences"])
                self.assertEqual(0, finding["details"]["unemitted_source_split_support"])

        # Four single-fused-copy shapes (1 source copy, 1 spaced emission clean,
        # 2 spaced emissions must block).
        single_cases = (
            ("word_joiner", "Go\u2060home", "Go home"),
            ("persian_plain", "میروم", "می روم"),
            ("persian_zwnj", "می\u200cروم", "می روم"),
            ("japanese", "はいそうです", "はい そうです"),
            ("thai", "สวัสดีครับ", "สวัสดี ครับ"),
        )
        for label, src, spaced in single_cases:
            with self.subTest(case=label):
                self.assertEqual([], self._duplicate_findings(
                    [_entry(spaced, "MARTA")], src))
                finding = self._duplicate_findings(
                    [_entry(spaced, "MARTA"), _entry(spaced, "PORTER")], src)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])
                self.assertEqual(2, finding["details"]["all_text_occurrences"])
                self.assertEqual(0, finding["details"]["unemitted_source_split_support"])

        # A multi-token span already counted by the boundary counter must not
        # be credited a second time through a straddle window either.
        straddle_finding = self._duplicate_findings(
            [_entry("a b c", "MARTA"), _entry("a b c", "PORTER")], "a bc")[0]
        self.assertEqual("blocking", straddle_finding["severity"])
        self.assertEqual(1, straddle_finding["details"]["source_occurrences"])
        self.assertEqual(0, straddle_finding["details"]["unemitted_source_split_support"])

    def test_a_soft_wrapped_copy_shares_capacity_with_a_fused_copy(self):
        # The project's paragraph definition decides fusion (#2293): a single
        # line ending is a soft wrap, so a wrapped source copy is the same line
        # as a fused one and the two copies share capacity two. A third emitted
        # copy blocks. The old r14 rule refused the wrap and reported the
        # faithful two-copy book.
        ja, ja_wrapped = "\u306f\u3044\u305d\u3046\u3067\u3059", "\u306f\u3044\u305d\u3046\n\u3067\u3059"
        th, th_wrapped = ("\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e04\u0e23\u0e31\u0e1a",
                          "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\n\u0e04\u0e23\u0e31\u0e1a")
        for label, line, wrapped in (("ja", ja, ja_wrapped), ("th", th, th_wrapped)):
            with self.subTest(case=label):
                source = ("「%s」と彼は言った。「%s」と彼女は言った。" % (line, wrapped)
                          if label == "ja" else
                          "%s เธอพูด %s เธอพูด" % (line, wrapped))
                faithful = [_entry(line, "C%d" % index) for index in range(2)]
                self.assertEqual([], self._duplicate_findings(faithful, source))
                finding = self._duplicate_findings(
                    faithful + [_entry(line, "C2")], source)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(2, finding["details"]["source_occurrences"])
                self.assertEqual(3, finding["details"]["all_text_occurrences"])

    def test_a_soft_wrap_gain_beside_a_heading_is_a_known_limit(self):
        # Known limit (#2293): a soft wrap makes the words on either side
        # candidate one fused word, so the real fused copy "Gohome" and the
        # heading-to-sentence "Go" + "Home" share capacity two. Pinned: two
        # emitted copies stay clean, a third blocks. The alternative - refusing
        # wrap fusion - false-blocks every faithfully wrapped book.
        source = '"Gohome," she said.\nChapter Two: Go\nHome was far away.'
        twice = [_entry("Gohome.", "C0"), _entry("Gohome.", "C1")]
        self.assertEqual([], self._duplicate_findings(twice, source))
        finding = self._duplicate_findings(
            twice + [_entry("Gohome.", "C2")], source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(2, finding["details"]["source_occurrences"])
        self.assertEqual(3, finding["details"]["all_text_occurrences"])

    def test_a_wrapped_copy_between_ordinary_characters_is_never_silently_dropped(self):
        # The capacity check skips a needle with zero capacity, but a wrapped
        # source copy between ordinary characters is counted by the
        # spelling-independent counter, so that skip is unreachable for it: one
        # wrapped copy blocks a second emission instead of being dropped. A wrap
        # immediately before a combining mark is the known limit pinned below.
        source = "\u300c\u306f\u3044\u305d\u3046\n\u3067\u3059\u300d\u3068\u5f7c\u306f\u8a00\u3063\u305f\u3002"
        needle = "\u306f\u3044\u305d\u3046\u3067\u3059"
        self.assertEqual(1, get_boundary_insensitive_counter(source)(needle))

        finding = self._duplicate_findings(
            [_entry(needle, "C0"), _entry(needle, "C1")], source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])

        # The same one wrapped copy spelled as two separate words.
        spaced = "\u306f\u3044\u305d\u3046 \u3067\u3059"
        finding = self._duplicate_findings(
            [_entry(spaced, "C0"), _entry(spaced, "C1")], source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])

    def test_a_soft_wrap_before_a_combining_mark_is_a_known_limit(self):
        # Known limit (#2293): when a soft wrap falls immediately before a
        # combining mark, the mark can no longer attach to the word it follows,
        # so neither source spelling fuses and the wrapped copy is not counted.
        # The same source without the wrap blocks the second emission, which
        # pins that this is the wrap shape and not the line. Kept for a
        # follow-up: the fix has to reattach a mark across a line ending, and
        # the six-language sweep is clean without it.
        cases = (
            ('"สวัสดีครับ" เขาพูด', '"สวัสด\nีครับ" เขาพูด', 'สวัสดีครับ'),
            ('"नमस्ते" वे बोले', '"नमस\n्ते" वे बोले', 'नमस्ते'),
        )
        for unwrapped, wrapped, line in cases:
            with self.subTest(line=line):
                self.assertEqual(
                    1, get_boundary_insensitive_counter(unwrapped)(line))
                self.assertEqual(
                    0, get_boundary_insensitive_counter(wrapped)(line))
                finding = self._duplicate_findings(
                    [_entry(line, "C0"), _entry(line, "C1")], unwrapped)[0]
                self.assertEqual("blocking", finding["severity"])
                # The known miss: the wrapped copy is invisible, so the second
                # emission is clean.
                self.assertEqual([], self._duplicate_findings(
                    [_entry(line, "C0"), _entry(line, "C1")], wrapped))

    def test_a_hyphen_at_a_line_break_joins_one_copy(self):
        # The model removed a hyphen the source kept at a hard wrap. "go-" and
        # "home" stay two tokens, so no per-view key sees the fused spelling.
        # This used to be a known limit (#2293): with no per-view copy the
        # single-spelling path never ran the fused-run pass, so two fused
        # emissions passed while the same two lines in mixed spellings blocked.
        # Both paths now count the wrapped copy once (#2701): one fused
        # emission is clean and two block 1/2.
        source = '"Let\'s go-\nhome," she said.'
        self.assertEqual([], self._duplicate_findings(
            [_entry("Let's gohome.", "C0")], source))
        for second in ("Let's gohome.", "Let's go\u200chome."):
            with self.subTest(second=second):
                finding, = self._duplicate_findings(
                    [_entry("Let's gohome.", "C0"), _entry(second, "C1")], source)
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])
                self.assertEqual(2, finding["details"]["all_text_occurrences"])
        spaced = [_entry("Let's go home.", "C0"), _entry("Let's go home.", "C1")]
        finding = self._duplicate_findings(spaced, source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])

    def test_a_blank_line_holding_only_an_invisible_character_is_a_break(self):
        # The paragraph decision used to run on the comparison key: a ZWNJ-only
        # blank line stayed a soft wrap (ZWNJ is kept lexical) while an LRM-only
        # one became a paragraph break (LRM is deleted). Both lines are blank,
        # so both are breaks. Neither shape may block a faithful single copy,
        # and two fused emissions are no copy of any source line.
        for character, name in (("\u200c", "ZWNJ"), ("\u200e", "LRM")):
            with self.subTest(character=name):
                source = "Z z go\n" + character + "\nhome z z rest"
                self.assertEqual([], self._duplicate_findings(
                    [_entry("Gohome.", "C0"), _entry("Gohome.", "C1")], source))
                self.assertEqual([], self._duplicate_findings(
                    [_entry("Gohome.", "C0")], source))
                # The primary key still sees one spaced line, so two spaced
                # emissions block.
                finding = self._duplicate_findings(
                    [_entry("Go home.", "C0"), _entry("Go home.", "C1")],
                    source)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])

    def test_a_source_with_a_wrapped_copy_and_a_spaced_emission_still_blocks(self):
        # One wrapped source copy, two fused emissions and one spaced emission:
        # all three are the same line, and only one is in the book.
        source = "\u300c\u306f\u3044\u305d\u3046\n\u3067\u3059\u300d\u3068\u5f7c\u306f\u8a00\u3063\u305f\u3002"
        fused = "\u306f\u3044\u305d\u3046\u3067\u3059"
        spaced = "\u306f\u3044\u305d\u3046 \u3067\u3059"
        entries = [_entry(fused, "C0"), _entry(fused, "C1"), _entry(spaced, "C2")]

        findings = self._duplicate_findings(entries, source)
        self.assertTrue(any(finding["severity"] == "blocking" for finding in findings))

    def test_every_single_line_ending_is_a_soft_wrap(self):
        # \n, \r\n, \r and a lone U+2028 are one line ending to the project's
        # paragraph definition: the wrapped words may fuse, so the fused needle
        # sees the copy.
        for separator in ("\n", "\r\n", "\r", "\u2028"):
            with self.subTest(separator=repr(separator)):
                source = "Z z go" + separator + "home z z rest"
                finding = self._duplicate_findings(
                    [_entry("Gohome.", "C0"), _entry("Gohome.", "C1")], source)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])
                self.assertEqual(2, finding["details"]["all_text_occurrences"])

    def test_a_paragraph_break_never_fuses(self):
        # A blank line and U+2029 end a paragraph: the words on either side are
        # separate lines, so no fused copy exists and the fused needle is not
        # counted. This is the r13 behaviour the decision keeps.
        for separator in ("\n\n", "\r\r", "\r\n\r\n", "\n \n", "\u2029"):
            with self.subTest(separator=repr(separator)):
                source = "Z z go" + separator + "home z z rest"
                entries = [_entry("Gohome.", "C0"), _entry("Gohome.", "C1")]
                self.assertEqual([], self._duplicate_findings(entries, source))

                # The spaced spelling is still the source's one line to the
                # primary key, so a second spaced copy blocks.
                spaced = [_entry("Go home.", "C0"), _entry("Go home.", "C1")]
                finding = self._duplicate_findings(spaced, source)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])

        # The B1 Japanese wrapped shape with a break instead of the soft wrap.
        line = "\u306f\u3044\u305d\u3046\u3067\u3059"
        spaced_line = "\u306f\u3044\u305d\u3046 \u3067\u3059"
        for separator in ("\n\n", "\u2029"):
            with self.subTest(language="ja", separator=repr(separator)):
                source = ("\u300c\u306f\u3044\u305d\u3046%s\u3067\u3059\u300d"
                          "\u3068\u5f7c\u306f\u8a00\u3063\u305f\u3002" % separator)
                self.assertEqual([], self._duplicate_findings(
                    [_entry(line, "C0"), _entry(line, "C1")], source))
                finding = self._duplicate_findings(
                    [_entry(spaced_line, "C0"), _entry(spaced_line, "C1")], source)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])

    def test_other_unicode_whitespace_follows_the_paragraph_definition(self):
        # L2: \x0b, \x0c, \x1c-\x1e and \x85 are whitespace but not a line
        # ending to iter_source_paragraph_ranges. Alone they behave like a lone
        # \n (the words fuse); inside a blank-line run they behave like the
        # blank line (the words do not fuse). A form feed is not special.
        for character in ("\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85"):
            with self.subTest(character=repr(character)):
                soft = "Z z go" + character + "home z z rest"
                finding = self._duplicate_findings(
                    [_entry("Gohome.", "C0"), _entry("Gohome.", "C1")], soft)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])

                blank = "Z z go\n" + character + "\nhome z z rest"
                self.assertEqual([], self._duplicate_findings(
                    [_entry("Gohome.", "C0"), _entry("Gohome.", "C1")], blank))

    def test_soft_wrapped_source_sweep_stays_faithful_and_catches_injection(self):
        # 72 deterministic wrapped-source cases (ja/zh/th; wrap inside a word
        # and at its word gap; every single line ending; one, two and three
        # source copies): every faithful script is clean and every injected
        # extra copy blocks.
        families = (
            ("ja", "\u6771\u4eac\u30bf\u30ef\u30fc",
             "\u6771\u4eac\u30bf\n\u30ef\u30fc", "\u6771\u4eac\n\u30bf\u30ef\u30fc",
             "\u591c\u306e\u9593\u306b\u96e8\u304c\u964d\u308a\u7d9a\u304d\u9053\u306f\u9759\u304b\u3060\u3063\u305f\u3002"),
            ("zh", "\u5317\u4eac\u996d\u5e97",
             "\u5317\u4eac\u996d\n\u5e97", "\u5317\u4eac\n\u996d\u5e97",
             "\u96e8\u4e0b\u4e86\u4e00\u6574\u591c\uff0c\u8def\u4e0a\u5f88\u5b89\u9759\u3002"),
            ("th", "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e04\u0e23\u0e31\u0e1a",
             "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e04\n\u0e23\u0e31\u0e1a",
             "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\n\u0e04\u0e23\u0e31\u0e1a",
             "\u0e1d\u0e19\u0e15\u0e01\u0e17\u0e31\u0e49\u0e07\u0e04\u0e37\u0e19\u0e16\u0e19\u0e19\u0e40\u0e07\u0e35\u0e22\u0e1a\u0e07\u0e31\u0e1a"),
        )
        for language, line, mid_word, at_gap, filler in families:
            for wrap, wrapped in (("mid_word", mid_word), ("at_gap", at_gap)):
                for separator in ("\n", "\r\n", "\r", "\u2028"):
                    shape = wrapped.replace("\n", separator)
                    copy = filler + "\u300c" + shape + "\u300d\u3068\u5f7c\u306f\u8a00\u3063\u305f\u3002"
                    for copies in (1, 2, 3):
                        with self.subTest(language=language, wrap=wrap,
                                          separator=repr(separator), copies=copies):
                            source = copy * copies + filler
                            faithful = [_entry(line, "C%d" % index)
                                        for index in range(copies)]
                            self.assertEqual([], self._duplicate_findings(faithful, source))
                            finding = self._duplicate_findings(
                                faithful + [_entry(line, "CX")], source)[0]
                            self.assertEqual("blocking", finding["severity"])
                            self.assertEqual(copies, finding["details"]["source_occurrences"])
                            self.assertEqual(copies + 1,
                                             finding["details"]["all_text_occurrences"])

    def test_hard_wrapped_source_stays_clean_once_and_blocks_at_two(self):
        # The primary comparison key still collapses a single newline to a word
        # separator for spaced output, so a hard-wrapped line stays faithful at
        # one copy and blocks at two.
        source = '"Go\nhome," she said.'
        once = [_entry("Go home.", "MARTA"), _entry("she said.")]
        self.assertEqual([], self._duplicate_findings(once, source))
        finding = self._duplicate_findings(
            once + [_entry("Go home.", "PORTER")], source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])

    def test_an_unrelated_zwsp_does_not_change_a_fused_capacity(self):
        # With the spelling-independent count built on demand for every source,
        # a U+200B in an unrelated entry no longer flips a fused duplicate from
        # missed to blocking: the spaced source is one copy of "Gohome" either
        # way.
        source = '"Go home," she said.'
        plain = [_entry("Gohome.", "MARTA"), _entry("Gohome.", "PORTER")]
        unrelated = plain + [_entry("z\u200bz", "Narrator")]

        first = self._duplicate_findings(plain, source)[0]
        second = self._duplicate_findings(unrelated, source)[0]
        self.assertEqual("blocking", first["severity"])
        self.assertEqual(first["severity"], second["severity"])
        self.assertEqual(first["details"]["source_occurrences"],
                         second["details"]["source_occurrences"])
        self.assertEqual(first["details"]["all_text_occurrences"],
                         second["details"]["all_text_occurrences"])

    def test_audit_coverage_uses_the_comparison_key_without_a_zwsp(self):
        # A ZWJ source with no U+200B: the comparison key deletes ZWJ, so the
        # faithful fused entry covers it. The old view split "Go\\u200dhome"
        # into two words and reported low coverage for one faithful copy.
        source = '"Go\u200dhome," she said.'
        entries = [_entry("Gohome.", "MARTA"), _entry("she said.")]

        report = audit_script(entries, source)
        self.assertNotIn("low_source_word_coverage",
                         {finding["code"] for finding in report["findings"]})

    def test_audit_coverage_tokenizes_both_sides_the_same_way(self):
        # Coverage's fallback comparison view must tokenize both source and
        # script with the same mark-aware, ZWNJ-insensitive comparison key so
        # Thai combining marks, Persian ZWNJ toggles, and ASCII apostrophe
        # folds never trip low_source_word_coverage on a faithful script.
        faithful_cases = (
            ("th_zwsp", '"คน\u200bดี" เธอพูด',
             [_entry("คนดี", "MARTA"), _entry("เธอพูด")]),
            ("th_zwj", '"คน\u200dดี" เธอพูด',
             [_entry("คนดี", "MARTA"), _entry("เธอพูด")]),
            ("fa_zwnj_to_plain", "می\u200cروم", [_entry("میروم", "MARTA")]),
            ("fa_plain_to_zwnj", "میروم", [_entry("می\u200cروم", "MARTA")]),
            ("ascii_apostrophe_dropped", "Don't stop.",
             [_entry("Dont stop.", "MARTA")]),
            ("ascii_apostrophe_added", "Dont stop.",
             [_entry("Don't stop.", "MARTA")]),
        )
        for label, source, entries in faithful_cases:
            with self.subTest(case=label):
                report = audit_script(entries, source)
                self.assertNotIn("low_source_word_coverage",
                                 {finding["code"] for finding in report["findings"]})

        # Genuinely missing content still reports low_source_word_coverage.
        missing = audit_script([_entry("คนดี", "MARTA")],
                               "คน\u200bดี สวัสดีครับ วันนี้ฝนตกทั้งคืน")
        self.assertIn("low_source_word_coverage",
                      {finding["code"] for finding in missing["findings"]})

    def test_one_source_copy_emitted_in_two_spellings_blocks(self):
        """One source copy emitted in two spellings exceeds its shared capacity (#2353)."""
        source = '"Go home," she said.'
        entries = [_entry("Gohome.", "MARTA"), _entry("Go home.", "PORTER"),
                   _entry("she said.")]

        findings = self._duplicate_findings(entries, source)
        self.assertEqual(1, len(findings))
        finding = findings[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual([1, 2], finding["entry_numbers"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])
        self.assertEqual(2, finding["details"]["output_quotation_occurrences"])

    def test_two_source_copies_emitted_in_two_spellings_stay_clean(self):
        """Two source copies emitted across two spellings fit the shared capacity (#2353)."""
        source = '"Go home," she said. "Go home," he said.'
        entries = [_entry("Gohome.", "MARTA"), _entry("she said."),
                   _entry("Go home.", "PORTER"), _entry("he said.")]

        self.assertEqual([], self._duplicate_findings(entries, source))

        # A third emission in either spelling exceeds the shared capacity of two.
        extra = entries + [_entry("Gohome.", "ANNA")]
        findings = self._duplicate_findings(extra, source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(2, findings[0]["details"]["source_occurrences"])
        self.assertEqual(3, findings[0]["details"]["all_text_occurrences"])

    def test_three_spellings_of_one_line_share_one_capacity(self):
        """Three spellings of a line sum against the line's shared capacity (#2353)."""
        # Persian: two source copies (ZWNJ and plain); three emitted spellings
        # (ZWNJ, plain, spaced) exceed capacity 2 and block.
        persian_source = "می\u200cروم و میروم"
        persian_entries = [_entry("می\u200cروم", "C0"), _entry("میروم", "C1"),
                           _entry("می روم", "C2")]
        findings = self._duplicate_findings(persian_entries, persian_source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual([1, 2, 3], findings[0]["entry_numbers"])
        self.assertEqual(2, findings[0]["details"]["source_occurrences"])
        self.assertEqual(3, findings[0]["details"]["all_text_occurrences"])

        # Latin three-way split of one source copy (spaced, fused, ZWNJ-split)
        # exceeds capacity 1 and blocks; three source copies stay clean.
        latin_one = '"Go home now," she said.'
        latin_entries = [_entry("Go home now.", "C0"),
                         _entry("Gohome now.", "C1"),
                         _entry("Go homenow.", "C2")]
        latin_findings = self._duplicate_findings(latin_entries, latin_one)
        self.assertEqual(1, len(latin_findings))
        self.assertEqual("blocking", latin_findings[0]["severity"])
        self.assertEqual(1, latin_findings[0]["details"]["source_occurrences"])
        self.assertEqual(3, latin_findings[0]["details"]["all_text_occurrences"])

        latin_three = '"Go home now," she said. "Go home now," he said. "Go home now," they said.'
        self.assertEqual([], self._duplicate_findings(latin_entries, latin_three))

    def test_group_excess_downgrades_to_manual_review(self):
        """A proven excess below the group's quoted proof stays manual review (#2353 review L2).

        Three source copies of one line, four emissions, but only two of them are
        quoted in the source. The group has exceeded its capacity, yet the quoted
        proof does not cover the excess, so the finding must stay review-only.
        A mutant that makes the proof vacuous turns this blocking.
        """
        source = '"Go home," she said. "Then go home and gohome," she said.'
        entries = [_entry("Go home.", "C0"), _entry("Gohome.", "C1"),
                   _entry("Then go home and gohome.", "C2"),
                   _entry("she said.")]

        findings = self._duplicate_findings(entries, source)
        self.assertEqual(1, len(findings))
        finding = findings[0]
        self.assertEqual("manual_review", finding["severity"])
        self.assertEqual([1, 2, 3], finding["entry_numbers"])
        self.assertEqual(3, finding["details"]["source_occurrences"])
        self.assertEqual(4, finding["details"]["all_text_occurrences"])
        self.assertEqual(2, finding["details"]["output_quotation_occurrences"])
        self.assertTrue(finding["details"]["rendering_capacity_unknown"])

    def test_disjoint_punctuated_and_fused_copies_share_union_capacity(self):
        """Capacity is the union of copies each spelling claims, not the max (#2353 review L1).

        The boundary matcher fuses "Now here" (a split matching neither emitted
        spelling) and refuses "No-where" across its hyphen, while "No where"
        claims the hyphenated copy. Counting only the boundary matches leaves
        one capacity for two faithful source copies, so the script false-blocked
        on a clean main. A third emission must still block.
        """
        source = '"Now here," she said. "No-where," he said.'
        faithful = [_entry("Nowhere.", "C0"), _entry("No where.", "C1")]
        self.assertEqual([], self._duplicate_findings(faithful, source))

        # Both copies fusable is the control that was already clean.
        control_source = '"Now here," she said. "No where," he said.'
        self.assertEqual([], self._duplicate_findings(faithful, control_source))

        # A second emission of one spelling exceeds the two-copy union.
        extra = faithful + [_entry("No where.", "C2")]
        findings = self._duplicate_findings(extra, source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(2, findings[0]["details"]["source_occurrences"])
        self.assertEqual(3, findings[0]["details"]["all_text_occurrences"])

    def test_invisible_character_spelling_claims_the_same_source_copy(self):
        """The union credits a copy whatever spelling the script emitted (#2462).

        One hyphenated and one ZWNJ source copy are two copies of one line. When
        the emitted spellings are "Andthen." and "And then." the primary-key
        union credits the hyphen copy, but a ZWNJ emission used to tokenize as a
        single fused word and leave the same source blocked. Both spellings now
        claim through one invisible-format-character normalizer, so the verdict
        no longer depends on which spelling was chosen. A third emission still
        exceeds the two copies.
        """
        source = '"And-then," she said. "And\u200cthen," he said.'
        spaced = [_entry("Andthen.", "C0"), _entry("And then.", "C1")]
        invisible = [_entry("Andthen.", "C0"), _entry("And\u200cthen.", "C1")]
        self.assertEqual([], self._duplicate_findings(spaced, source))
        self.assertEqual([], self._duplicate_findings(invisible, source))

        extra = invisible + [_entry("And then.", "C2")]
        findings = self._duplicate_findings(extra, source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(2, findings[0]["details"]["source_occurrences"])
        self.assertEqual(3, findings[0]["details"]["all_text_occurrences"])

    def test_real_duplicate_differing_only_by_invisible_character_blocks(self):
        """One copy emitted twice, the spellings differing only by a Cf character (#2462).

        The invisible character must not buy extra capacity: both emissions are
        the same line and the source carries it once, so the finding blocks.
        """
        source = '"And\u200cthen," she said.'
        findings = self._duplicate_findings(
            [_entry("And then.", "C0"), _entry("And\u200cthen.", "C1")], source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

        # The same holds when the single source copy is punctuated instead.
        hyphenated = '"And-then," she said.'
        hyphen_findings = self._duplicate_findings(
            [_entry("And then.", "C0"), _entry("And\u200cthen.", "C1")], hyphenated)
        self.assertEqual(1, len(hyphen_findings))
        self.assertEqual("blocking", hyphen_findings[0]["severity"])
        self.assertEqual(1, hyphen_findings[0]["details"]["source_occurrences"])

    def test_zero_primary_count_spelling_claims_punctuated_copies(self):
        """The normalized claim runs whatever a spelling's primary count (#2462).

        A ZWNJ spelling ("Go\\u200chome.") occurs zero times in the primary key
        when the source writes the line with a space and a hyphen, so skipping
        zero counts used to leave the hyphen copy uncredited and block a clean
        script. The claim now runs for every emitted spelling, so the verdict
        does not depend on which spelling variant was emitted. One source copy
        emitted in the same two spellings still blocks.
        """
        source = '"go home," she said. "go-home," he said.'
        fused_then_zwnj = [_entry("Gohome.", "C0"), _entry("Go\u200chome.", "C1")]
        zwnj_then_fused = [_entry("Go\u200chome.", "C0"), _entry("Gohome.", "C1")]
        spaced_then_fused = [_entry("Go home.", "C0"), _entry("Gohome.", "C1")]
        self.assertEqual([], self._duplicate_findings(fused_then_zwnj, source))
        self.assertEqual([], self._duplicate_findings(zwnj_then_fused, source))
        self.assertEqual([], self._duplicate_findings(spaced_then_fused, source))

        one_copy_source = '"go home," she said.'
        for entries in (fused_then_zwnj, zwnj_then_fused):
            findings = self._duplicate_findings(entries, one_copy_source)
            self.assertEqual(1, len(findings))
            self.assertEqual("blocking", findings[0]["severity"])
            self.assertEqual(1, findings[0]["details"]["source_occurrences"])
            self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

    def test_source_invisible_character_copy_keeps_its_capacity(self):
        """A ZWNJ inside a punctuated source copy is capacity, like its twin (#2462 gate B1).

        The source carries the line twice: once as "Ab, cd\u200cef," and once as
        "Ab, cd ef,". The claim normalizes the needle's words but used to read
        the raw source tokens, where the ZWNJ stays inside "cd\\u200cef", so it
        credited only one copy and blocked a faithful two-emission script that
        main leaves clean. Both sides now run through the one normalizer and the
        normalized source words map back to their original tokens. A third
        emission still exceeds the two copies, and one punctuated copy holding
        the ZWNJ emitted twice still blocks.
        """
        source = '"Ab, cd\u200cef," she said. "Ab, cd ef," he said.'
        mixed = [_entry("Abcd ef.", "C0"), _entry("Ab\u200ccd ef.", "C1"),
                 _entry("she said."), _entry("he said.")]
        self.assertEqual([], self._duplicate_findings(mixed, source))

        third = mixed + [_entry("Abcd ef.", "C2")]
        findings = self._duplicate_findings(third, source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(2, findings[0]["details"]["source_occurrences"])
        self.assertEqual(3, findings[0]["details"]["all_text_occurrences"])

        # The same two emissions against one copy that holds the ZWNJ.
        one_copy = '"Ab, cd\u200cef," she said.'
        duplicate = [_entry("Abcd ef.", "C0"), _entry("Ab\u200ccd ef.", "C1"),
                     _entry("she said.")]
        findings = self._duplicate_findings(duplicate, one_copy)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

    def test_invisible_characters_on_either_side_share_one_capacity(self):
        """ZWSP and ZWNJ in the source, the emission or both stay one line (#2462 gate B1).

        Each case has two source copies of one punctuated line and two emissions
        in different spellings, so the group shares capacity 2 and is clean. A
        third emission exceeds it and blocks; one source copy emitted in the
        same two spellings blocks at capacity 1.
        """
        copies = {"plain": "Ab, cd ef", "zwsp": "Ab, cd\u200bef",
                  "zwnj": "Ab, cd\u200cef"}
        emissions = {"plain": "Abcd ef.", "zwsp": "Ab\u200bcd ef.",
                     "zwnj": "Ab\u200ccd ef."}
        # (source spelling, emission spelling): the emission spelling whose Cf
        # character is compared with the source copy's Cf character. A plain
        # emission beside a boundary source flattens to the fused spelling and
        # never forms a group, so it is not a mixed-spelling case here.
        cases = (("plain", "zwnj"), ("zwsp", "zwsp"), ("zwsp", "zwnj"),
                 ("zwnj", "zwnj"))
        for source_kind, emission_kind in cases:
            with self.subTest(source=source_kind, emission=emission_kind):
                two_copies = '"%s," she said. "Ab, cd ef," he said.' % (
                    copies[source_kind])
                entries = [_entry("Abcd ef.", "C0"),
                           _entry(emissions[emission_kind], "C1"),
                           _entry("she said."), _entry("he said.")]
                self.assertEqual([], self._duplicate_findings(entries, two_copies))

                findings = self._duplicate_findings(
                    entries + [_entry("Abcd ef.", "C2")], two_copies)
                self.assertEqual(1, len(findings))
                self.assertEqual("blocking", findings[0]["severity"])
                self.assertEqual(2, findings[0]["details"]["source_occurrences"])
                self.assertEqual(3, findings[0]["details"]["all_text_occurrences"])

                one_copy = '"%s," she said.' % copies[source_kind]
                one_entries = [_entry("Abcd ef.", "C0"),
                               _entry(emissions[emission_kind], "C1"),
                               _entry("she said.")]
                findings = self._duplicate_findings(one_entries, one_copy)
                self.assertEqual(1, len(findings))
                self.assertEqual("blocking", findings[0]["severity"])
                self.assertEqual(1, findings[0]["details"]["source_occurrences"])
                self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

        # A Cf character in the SOURCE only: neither emitted spelling contains
        # one, so the normalized source view is the only thing that can credit
        # the Cf-split copy. Skipping the normalized pass when the needle is
        # itself unchanged leaves capacity 1 and false-blocks the two copies.
        for source_kind in ("zwsp", "zwnj"):
            with self.subTest(source_only=source_kind):
                two_copies = '"%s," she said. "Ab, cd ef," he said.' % (
                    copies[source_kind])
                entries = [_entry("Abcd ef.", "C0"), _entry("Ab cd ef.", "C1"),
                           _entry("she said."), _entry("he said.")]
                self.assertEqual([], self._duplicate_findings(entries, two_copies))
                findings = self._duplicate_findings(
                    entries + [_entry("Ab cd ef.", "C2")], two_copies)
                self.assertEqual(1, len(findings))
                self.assertEqual("blocking", findings[0]["severity"])
                self.assertEqual(2, findings[0]["details"]["source_occurrences"])
                self.assertEqual(3, findings[0]["details"]["all_text_occurrences"])

    def test_a_fused_run_of_source_words_keeps_its_capacity(self):
        """A punctuated copy every spelling fuses is still one copy (#2462 gate B1).

        The spelling key drops every punctuation separator, so two emissions
        that fuse different spots of one faithful copy share a group. The copy
        is real even though no emitted spelling's words reach it, so the group
        used to sum the emissions against a capacity of one and block. The
        fused-run pass credits the unclaimed source words that join to the
        group key, and the shared claimed set keeps it to one copy per run. A
        third emission still exceeds the two copies, and one copy emitted in the
        same two spellings still blocks.
        """
        cases = (
            # The gate's realistic case: Victorian hyphenation, modernized two
            # ways, one emission fusing only the second hyphen.
            ('"To-day or to-morrow," she said. "To day or to morrow," he said.',
             "Today or tomorrow.", "Today or to morrow."),
            # Consistency fuzz #566: an em dash and a Cf gap, emissions partly
            # fused and ZWJ, so neither matches a source copy's token sequence.
            ('"Tesaer—ersa\u200cloho," she said. "Tesaer\u200bersa\u200cloho," he said.',
             "Tesae rersaloho.", "Tesaerersa\u200dloho."),
            # Consistency fuzz #1904: NBSP and Cf copy, ZWJ and partly fused.
            ('"Ri\xa0te, 本気," she said. "Ri\u200b\u200cte 本気," he said.',
             "Ri\u200dte 本気.", "R ite 本気."),
            # Collision fuzz #839: two lines with the same letters split
            # differently, emitted fused at different spots.
            ('"Te—momena," she said. "T, emom-ena," he said.',
             "Te-momena.", "T\u200demom\u200dena."),
            # Each remaining separator the gate fuzz uses: em dash, comma,
            # newline. The first case above is the hyphen one.
            ('"To—day or to—morrow," she said. "To day or to morrow," he said.',
             "Today or tomorrow.", "Today or to morrow."),
            ('"To-day, or to-morrow," she said. "To day or to morrow," he said.',
             "Today or tomorrow.", "Today or to morrow."),
            ('"To-day or to-morrow," she said. "To day or to\nmorrow," he said.',
             "Today or tomorrow.", "Today or to morrow."),
        )
        for source, first, second in cases:
            with self.subTest(source=source[1:40], first=first):
                faithful = [_entry(first, "C0"), _entry(second, "C1"),
                            _entry("she said."), _entry("he said.")]
                self.assertEqual([], self._duplicate_findings(faithful, source))

                third = faithful + [_entry(first, "C2")]
                findings = self._duplicate_findings(third, source)
                self.assertEqual(1, len(findings))
                self.assertEqual("blocking", findings[0]["severity"])
                self.assertEqual(2, findings[0]["details"]["source_occurrences"])
                self.assertEqual(3, findings[0]["details"]["all_text_occurrences"])

        # One copy emitted in the two spellings is still a real duplicate.
        one_copy = '"To-day or to-morrow," she said.'
        findings = self._duplicate_findings(
            [_entry("Today or tomorrow.", "C0"),
             _entry("Today or to morrow.", "C1"), _entry("she said.")], one_copy)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

    def test_a_fused_run_does_not_cross_a_sentence_end(self):
        """The fused run stays inside one source line and one sentence (#2462).

        `"Now here," … "Now. Here,"` carries the line once. The second pair of
        words joins to the same group key, but the period ends a sentence, so
        the run must not count it as a copy: two spellings against the one real
        copy still block. A blank line is not one source line either, so it
        does not join a run across a paragraph break.
        """
        entries = [_entry("Nowhere.", "C0"), _entry("No where.", "C1"),
                   _entry("she said."), _entry("he said.")]
        for source in ('"Now here," she said. "Now. Here," he said.',
                       '"Now here," she said. "Now\n\nHere," he said.'):
            with self.subTest(source=source[1:40]):
                findings = self._duplicate_findings(entries, source)
                self.assertEqual(1, len(findings))
                self.assertEqual("blocking", findings[0]["severity"])
                self.assertEqual(1, findings[0]["details"]["source_occurrences"])
                self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])
        # The interrobang is a sentence end too (gate 3 N1). One source copy
        # whose only spelling fuses across it is not capacity, so two emitted
        # spellings cannot become a finding `origin/main` does not make.
        self.assertEqual([], self._duplicate_findings(entries, '"Now\u203dHere," he said.'))
        # The reversed question mark and the Ethiopic full stop are sentence
        # ends as well (gate 4 N2). Removing either from the set fuses
        # `Now<mark>Here` into the key `nowhere`, credits the copy, and turns
        # this clean faithful pair into a false block, so each is pinned here.
        for mark in ("\u2e2e", "\u1362"):
            with self.subTest(mark=hex(ord(mark))):
                self.assertEqual([], self._duplicate_findings(
                    entries, '"Now%sHere," he said.' % mark))
        # A paragraph break is never relaxed, even at a key offset where the
        # emitted line carries its own mark: "Mr." does not make two paragraphs
        # one line. If the break were credited, the one source copy would look
        # like a second and these two faithful spellings would block. The last
        # source also splits a word with a ZWNJ, so the paragraph decision is
        # mapped across a normalized word view that is not one-to-one.
        paragraphs = (
            ('"Mr.\n\nTo-day or to-morrow," she said.',
             "Mr. Today or tomorrow.", "Mr. Today or to morrow."),
            ('"Mr. \u200b\n\nTo-day or to-morrow," she said.',
             "Mr. Today or tomorrow.", "Mr. Today or to morrow."),
            ('"Mr.\n\nBrown\u200cson, to-day or to-morrow," she said.',
             "Mr. Brownson today or tomorrow.", "Mr. Brownson today or to morrow."),
        )
        for source, first, second in paragraphs:
            with self.subTest(paragraph=source[1:22]):
                self.assertEqual([], self._duplicate_findings(
                    [_entry(first, "C0"), _entry(second, "C1"),
                     _entry("she said.")], source))

    def test_a_fused_run_crosses_only_the_emitted_lines_own_marks(self):
        """A sentence mark inside the emitted line does not stop its run (gate 3 B1).

        The line's own period ("Mr.", "Stop.") belongs to every emitted spelling,
        so the run may cross at that key offset. `origin/main` is clean on all of
        these; the r5 head blocked them at 1/2 because the sentence rule was
        decided on the source gap alone. The sentences above still refuse a mark
        no emitted spelling carries, so `"Now. Here"` never becomes `Nowhere`.
        """
        cases = (
            # The gate's realistic case: Victorian hyphenation, modernized two
            # ways, with the line's abbreviation in the same spelling.
            ('"Mr. Brown, to-day or to-morrow," she said. "Mr. Brown, today or tomorrow," he said.',
             "Mr. Brown, today or tomorrow.", "Mr. Brown, today or to morrow."),
            # The abbreviation last: the mark is still at the same key offset.
            ('"To-day or to-morrow, Mr. Brown," she said. "Today or tomorrow, Mr. Brown," he said.',
             "Today or tomorrow, Mr. Brown.", "Today or to morrow, Mr. Brown."),
            # A sentence end that is the line's own first word.
            ('"Stop. To-day or to-morrow," she said. "Stop. Today or tomorrow," he said.',
             "Stop. Today or tomorrow.", "Stop. Today or to morrow."),
            # The gate's minimal abbreviation reproducer.
            ('"Mr. Abcd-ef," she said. "Mr. Ab cd ef," he said.',
             "Mr. Ab cd ef.", "Mr. Abcdef."),
        )
        for source, first, second in cases:
            with self.subTest(source=source[1:45]):
                entries = [_entry(first, "C0"), _entry(second, "C1"),
                           _entry("she said."), _entry("he said.")]
                self.assertEqual([], self._duplicate_findings(entries, source))
                findings = self._duplicate_findings(
                    entries + [_entry(first, "C2")], source)
                self.assertEqual(1, len(findings))
                self.assertEqual("blocking", findings[0]["severity"])
                self.assertEqual(2, findings[0]["details"]["source_occurrences"])
                self.assertEqual(3, findings[0]["details"]["all_text_occurrences"])

        # One source copy emitted in the two spellings is still a duplicate.
        findings = self._duplicate_findings(
            [_entry("Mr. Brown, today or tomorrow.", "C0"),
             _entry("Mr. Brown, today or to morrow.", "C1"),
             _entry("she said.")],
            '"Mr. Brown, to-day or to-morrow," she said.')
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

        # The offset is measured in key characters, not raw token length: a
        # ZWNJ inside the word before the line's own period must not move it.
        findings = self._duplicate_findings(
            [_entry("Brown\u200cson. Today or tomorrow.", "C0"),
             _entry("Brown\u200cson. Today or to morrow.", "C1"),
             _entry("she said.")],
            '"Brown\u200cson. To-day or to-morrow," she said.')
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

        # The mark may belong to any emitted spelling of the group, not only to
        # the first one scanned: here only the second spelling keeps the period.
        findings = self._duplicate_findings(
            [_entry("Mr Today.", "C0"), _entry("Mr. Tod-ay.", "C1"),
             _entry("she said.")],
            '"Mr. To-da-y," she said.')
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

    def test_a_fused_run_relaxes_only_at_the_emitted_lines_own_mark_offset(self):
        """Both halves of the gate-3 exception are load-bearing (gate 4 L-a).

        The run may cross a sentence gap only where an emitted spelling of the
        group carries its own mark at that same key offset, and only where the
        gap holds a sentence end. Dropping either half leaves a behaviour
        difference, so each case below fails if its half is removed.

        Case 1 pins the offset. The source's "Stop." sits at key offset 4, but
        neither emitted line has a mark there, so the second copy must not fuse.
        `Stop. Nowhere.` and `Stop. No where.` are one real copy in two
        spellings and block 1/2. Relaxing at any offset fuses the second copy,
        raises capacity to 2, and makes the pair clean.

        Case 2 pins the sentence-end requirement. Neither emitted spelling has a
        sentence mark anywhere, so the source's `Ab. Cd-ef` and `Ab. Cdef` stay
        two separate sentences. Treating any non-space gap as an emitted mark
        lets the run fuse first across the periods and then across the commas,
        credits one copy, and makes this pair clean instead of the blocking
        1/2 asserted here.
        """
        cases = (
            ('"Stop. Now here," she said. "Stop now. Here," he said.',
             "Stop. Nowhere.", "Stop. No where."),
            ('"Ab. Cd-ef," she said. "Ab. Cdef," he said.',
             "Ab, cdef.", "Abcd, ef."),
        )
        for source, first, second in cases:
            with self.subTest(source=source[1:40]):
                findings = self._duplicate_findings(
                    [_entry(first, "C0"), _entry(second, "C1"),
                     _entry("she said."), _entry("he said.")], source)
                self.assertEqual(1, len(findings))
                self.assertEqual("blocking", findings[0]["severity"])
                self.assertEqual(1, findings[0]["details"]["source_occurrences"])
                self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

    def test_a_coincidental_sentence_split_phrase_is_capacity(self):
        """The accepted union over-credit crosses the line's own sentence mark.

        The line is in the source once (`"Stop. Ab cd ef,"`). Two narration
        sentences repeat `stop. Abcd-ef` - the same key across the line's own
        sentence mark, so neither is a copy. The decided union counts them as
        capacity, so the one copy plus the two coincidental phrases is three and
        the three emissions fit. `origin/main` blocks 1/2. This is the accepted
        L1 over-credit one separator class further (gate 4 L-b): the measured
        effect on 11,309 injected real PDNC duplicates is zero, so it is pinned
        as accepted behaviour, not changed.
        """
        source = ('"Stop. Ab cd ef," she said. He came to a stop. Abcd-ef rose. '
                  'They came to a stop. Abcd-ef fell.')
        entries = [_entry("Stop. Ab cd ef.", "C0"),
                   _entry("Stop. Ab cd ef.", "C1"),
                   _entry("Stop. Abcdef.", "C2"), _entry("she said.")]
        self.assertEqual([], self._duplicate_findings(entries, source))

    def test_a_coincidental_separator_split_phrase_is_capacity(self):
        """A same-key phrase split by a comma is capacity, by decision (#2462 low L1).

        `"Nowhere,"` carries the line once, but the two coincidental
        `Now, here` phrases fuse to the same key, so the group's capacity is
        three and the three emissions fit. `origin/main` blocks 1/2 here. The
        union is the decided definition; the gate measured 0 effect on 11,309
        real injected duplicate shapes, so this accepted behaviour is pinned
        rather than changed.
        """
        source = ('"Nowhere," she said. Now, here we are, he thought. '
                  'Now, here is the road, he thought.')
        entries = [_entry("Nowhere.", "C0"), _entry("Nowhere.", "C1"),
                   _entry("No where.", "C2"), _entry("she said.")]
        self.assertEqual([], self._duplicate_findings(entries, source))

    def test_a_fused_run_claims_its_source_tokens_once(self):
        """A credited run also spends its tokens (#2462 low L2, M14).

        `"No-no-no,"` carries two adjacent runs of `no` that each fuse to the
        emitted key `nono`. Both would be credited if the pass did not add the
        first span to `claimed`, giving a capacity of two and letting the two
        emissions through. One unclaimed run is one copy.
        """
        findings = self._duplicate_findings(
            [_entry("Nono.", "C0"), _entry("Non o.", "C1")],
            '"No-no-no," she said.')
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

    def test_capacity_spans_include_the_fused_runs_tokens(self):
        """Capacity spans are every spent token, not only the boundary claim (#2462 L2).

        The source carries three copies of the line and four emissions exceed
        them. The fused run credits the hyphen- and comma-split copies, so its
        tokens must stay in `capacity_claimed`; otherwise their reuse as
        "unspent support" turns the proven blocking finding into
        `manual_review`.
        """
        source = ('"ta, da\'pepega," she said. "ta-da \u200cpepega," he said. '
                  '"ta-da\u2060pepega," she said.')
        findings = self._duplicate_findings(
            [_entry("Ta-da-pepega.", "C0"), _entry("Ta-da-pepega.", "C1"),
             _entry("Ta, da, pepega.", "C2"),
             _entry("Ta\u200cda\u200cpepega.", "C3")], source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(3, findings[0]["details"]["source_occurrences"])
        self.assertEqual(4, findings[0]["details"]["all_text_occurrences"])

    def test_punctuated_copy_kept_for_a_tokenization_no_spelling_matches(self):
        """The raw claim keeps the copy only its own tokenization can reach (#2462).

        The comma separates "and" from "then\u200cnow", so the boundary matcher
        refuses to fuse the copy and the normalized claim cannot split that
        token either. The raw primary-key claim still credits the one copy, so
        two emissions in two spellings block instead of falling back to
        single-needle checks that each see one emission.
        """
        source = '"and, then\u200cnow," she said.'
        findings = self._duplicate_findings(
            [_entry("And then\u200cnow.", "C0"), _entry("Andthennow.", "C1")],
            source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

    def test_a_claim_does_not_straddle_a_source_quotation_boundary(self):
        """A mixed-spelling claim stops at a source quotation boundary (#2462 gate 5 B1).

        The source `"Good-bye goodbye!" "Goodbye good-bye!"` carries the line
        twice, once per quotation. The emitted spelling `Goodbye goodbye!`
        repeats the two middle words; when it runs first, the raw pass reserves
        the end of one quotation and the start of the next, so neither real copy
        can be credited and two faithful emissions block 1/2. A recognized
        source quotation boundary is now hard in the raw and normalized claims
        and in the fused run, so the verdict does not depend on emission order.
        A paragraph break between the quotations is hard too. The two public
        gates see the same verdict, and a third emission still exceeds the two
        copies.
        """
        before = "Mara opened the door."
        after = "She closed it behind her."
        copies = ("Goodbye goodbye!", "Good-bye-goodbye!")
        for separator in (" ", "\n\n"):
            source = ('%s "Good-bye goodbye!"%s"Goodbye good-bye!" %s'
                      % (before, separator, after))
            for order in (copies, copies[::-1]):
                with self.subTest(separator=repr(separator), first=order[0]):
                    entries = [_entry(before), _entry(order[0], "C1"),
                               _entry(order[1], "C2"), _entry(after)]
                    self.assertEqual([], self._duplicate_findings(entries, source))
                    self.assertEqual(
                        [], [finding for finding in
                             validate_chunk_quality(source, entries)["findings"]
                             if finding["code"]
                             == "source_unsupported_contained_duplicate"])
                    self.assertNotIn(
                        "contained_source_duplicate",
                        {finding["code"]
                         for finding in audit_script(entries, source)["findings"]})

                    findings = self._duplicate_findings(
                        entries + [_entry(order[0], "C3")], source)
                    self.assertEqual(1, len(findings))
                    self.assertEqual("blocking", findings[0]["severity"])
                    self.assertEqual(
                        2, findings[0]["details"]["source_occurrences"])
                    self.assertEqual(
                        3, findings[0]["details"]["all_text_occurrences"])

    def test_a_spelling_match_across_sentences_does_not_spend_two_copies(self):
        raw_spellings = ("Goodbye goodbye!", "Good-bye-goodbye!")
        cases = (
            ("Good-bye goodbye! Goodbye good-bye!", raw_spellings),
            ('"Good-bye" goodbye! Goodbye "good-bye!"', raw_spellings),
            ("Good-bye goodbye? Goodbye good-bye!", raw_spellings),
            # The middle match needs ZWNJ normalization. Commas leave the
            # two complete copies to the fused pass.
            ("Goodbye, good\u200cbye! Good\u200cbye, goodbye!",
             ("Good bye good bye!", "Goodbye goodbye!")),
        )
        for source, spellings in cases:
            for order in (spellings, spellings[::-1]):
                with self.subTest(source=source, first=order[0]):
                    pair = [_entry(order[0], "Ada"), _entry(order[1], "Ben")]
                    for extra in (None, *spellings):
                        with self.subTest(extra=extra):
                            entries = pair if extra is None else pair + [_entry(extra, "Cora")]
                            findings = self._duplicate_findings(entries, source)
                            self.assertEqual(
                                [] if extra is None else [(2, 3)],
                                [(f["details"]["source_occurrences"],
                                  f["details"]["all_text_occurrences"])
                                 for f in findings])
                            chunk_codes = {f["code"] for f in
                                           validate_chunk_quality(source, entries)["findings"]}
                            audit_codes = {f["code"] for f in
                                           audit_script(entries, source)["findings"]}
                            self.assertEqual(
                                extra is not None,
                                "source_unsupported_contained_duplicate" in chunk_codes)
                            self.assertEqual(
                                extra is not None, "contained_source_duplicate" in audit_codes)

    def test_overlapping_deferred_claims_leave_room_for_a_second_copy(self):
        # The middle match would spend words from both other matches.
        source = "Well. Go home. Go home. Go home. Go home."
        spellings = ("Go home go home.", "Gohome gohome.")
        for first, second in (spellings, spellings[::-1]):
            with self.subTest(first=first):
                entries = [_entry("Well."), _entry(first, "Ada"), _entry(second, "Ben")]
                self.assertEqual([], self._duplicate_findings(entries, source))
                findings = self._duplicate_findings(entries + [_entry(second, "Cora")], source)
                self.assertEqual(
                    [(2, 3)], [(f["details"]["source_occurrences"],
                                f["details"]["all_text_occurrences"])
                               for f in findings])

    def test_short_fused_runs_do_not_crash_duplicate_checks(self):
        source = ("house-then bye{sep}then{sep}day-homeold. "
                  "housethen bye-thenday{sep}home-old!")
        spellings = (
            "house-then-byethen-day{sep}home old?",
            "house then-bye{sep}then-dayhomeold!",
            "house-then-bye-then day{sep}home-old?",
        )
        # U+2060 is a third invisible separator: the length guard does not
        # depend on which Cf character splits the run (#2525).
        for sep in ("\u200c", "\u200b", "\u2060"):
            with self.subTest(separator=hex(ord(sep))):
                text = source.format(sep=sep)
                entries = [_entry(spelling.format(sep=sep), f"C{i}")
                           for i, spelling in enumerate(spellings)]
                findings = self._duplicate_findings(entries, text)
                self.assertEqual(
                    [(2, 3, 0)], [(f["details"]["source_occurrences"],
                                   f["details"]["all_text_occurrences"],
                                   f["details"]["unemitted_source_split_support"])
                                  for f in findings])
                self.assertIn(
                    "source_unsupported_contained_duplicate",
                    {f["code"] for f in validate_chunk_quality(text, entries)["findings"]})
                self.assertIn(
                    "contained_source_duplicate",
                    {f["code"] for f in audit_script(entries, text)["findings"]})

    def test_a_straddling_claim_does_not_create_capacity(self):
        """A phrase across two quotations is not another source copy (gate 5 B1).

        The source `"Go home!" "Go" "home!"` carries the line once: the second
        and third quotations split its words. A raw claim for `Go home` matched
        the two middle tokens and raised capacity to two, so two emissions
        looked faithful. The quotation boundary is hard, so the one real copy
        blocks the second emission. A soft-wrapped copy inside one quotation is
        the control: a wrap is not a boundary, so two copies stay clean.
        """
        source = '"Go home!" "Go" "home!"'
        findings = self._duplicate_findings(
            [_entry("Gohome.", "C1"), _entry("Go home.", "C2")], source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

        control = '"Go\nhome," she said. "Go home," he said.'
        self.assertEqual([], self._duplicate_findings(
            [_entry("Gohome.", "C1"), _entry("Go home.", "C2"),
             _entry("she said."), _entry("he said.")], control))

        # The fused run has the same hard stop. The source carries the line
        # once in the first quotation; the second and third quotations split
        # `Abc def`. A run from `abc` joins `def` into the group key and would
        # add a copy, so two emissions would look faithful. With the boundary
        # hard, the one real copy blocks.
        split_source = '"Ab cdef!" "Abc" "def!"'
        findings = self._duplicate_findings(
            [_entry("Abcdef.", "C1"), _entry("Ab cdef.", "C2"),
             _entry("she said.")], split_source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

        # A single wrap or a reopened quotation keeps the copy together.
        # U+2028 followed by LF is a paragraph break (#2863). Without
        # a reopening mark, the first copy straddles that boundary.
        entries = [_entry("Abcd.", "C1"), _entry("Ab cd.", "C2"),
                   _entry("she said."), _entry("he said.")]
        for gap in ("\u2028", '\u2028\n"'):
            wrapped = f'"Ab{gap}cd," she said. "Ab cd," he said.'
            self.assertEqual([], self._duplicate_findings(entries, wrapped))
        split = '"Ab\u2028\ncd," she said. "Ab cd," he said.'
        findings = self._duplicate_findings(entries, split)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])

        # A paragraph break is hard for a claim too, not only for the fused
        # run: the same two words on either side of a blank line in narration
        # are not one source line, so they cannot supply a second copy.
        paragraph_source = '"Abc def!" she said. Abc\n\ndef appeared.'
        findings = self._duplicate_findings(
            [_entry("Abcdef.", "C1"), _entry("Abc def.", "C2"),
             _entry("she said.")], paragraph_source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

    def test_a_copy_that_contains_a_source_quotation_is_one_copy(self):
        """A line that embeds a quotation is still one source copy (#2462 r9 F1).

        The British-dialogue source carries the line twice and only the first
        copy keeps its inner quotation. A claim for the quoted copy contains
        that quotation's own two edges, so treating every quotation edge as a
        hard stop credited only the plain copy: two faithful emissions blocked
        1/2. A claim may now contain one complete body. Three source copies and
        three emissions stay clean, a third emission against two copies blocks
        2/3 instead of 1/3, and the fused, ZWNJ and OCR spellings of the same
        line are copies too. Both emission orders agree through both public
        gates.
        """
        quoted = "'He read \"Go home\" aloud,' she said."
        plain = "'He read Go home aloud,' she said."
        source = quoted + " " + plain
        copies = ("He read go home aloud, she said.",
                  "He read gohome aloud, she said.")
        for order in (copies, copies[::-1]):
            with self.subTest(first=order[0]):
                entries = [_entry(order[0], "C0"), _entry(order[1], "C1")]
                self.assertEqual([], self._duplicate_findings(entries, source))
                self.assertEqual(
                    [], [finding for finding in
                         validate_chunk_quality(source, entries)["findings"]
                         if finding["code"]
                         == "source_unsupported_contained_duplicate"])
                self.assertNotIn(
                    "contained_source_duplicate",
                    {finding["code"]
                     for finding in audit_script(entries, source)["findings"]})

                findings = self._duplicate_findings(
                    entries + [_entry(order[0], "C2")], source)
                self.assertEqual(1, len(findings))
                self.assertEqual("blocking", findings[0]["severity"])
                self.assertEqual(2, findings[0]["details"]["source_occurrences"])
                self.assertEqual(3, findings[0]["details"]["all_text_occurrences"])

        three_source = source + " " + plain
        three_entries = [_entry(copies[0], "C0"), _entry(copies[1], "C1"),
                         _entry(copies[0], "C2")]
        self.assertEqual([], self._duplicate_findings(three_entries, three_source))

        # The same line lost to OCR in one copy: the second quotation is opened
        # and never closed, so its body still holds the whole plain copy.
        ocr_source = ('He read "Go home" aloud, she said. '
                      'He read \u201cGo home aloud, she said.')
        self.assertEqual([], self._duplicate_findings(
            [_entry(copies[0], "C0"), _entry(copies[1], "C1")], ocr_source))

        # A ZWNJ spelling of the fused copy reaches the same normalized claim.
        self.assertEqual([], self._duplicate_findings(
            [_entry(copies[0], "C0"),
             _entry("He read go\u200chome aloud, she said.", "C1")], source))

    def test_a_copy_that_contains_two_quotation_bodies_is_one_copy(self):
        """A line with two separate quotations is still one copy (#2462 review 10 F1).

        The source `"go home," she said, "wait here."` has two bodies with the
        narration `she said` between them, so a claim for the whole copy contains
        two complete bodies plus source words outside them. Rejecting every
        second body made that copy unclaimable: one copy emitted in two spellings
        was missed, a plain copy beside a quoted one blocked 1/2, and a third
        emission over two quoted copies was missed. Complete bodies are now
        allowed when the claim also takes words outside them. B1 still holds:
        bodies that tile the whole claim are the `"Go home!" "Go" "home!"`
        fragment shape and are rejected. Both emission orders, all three gates,
        ZWNJ, typographic, OCR-unclosed and over-capacity cases are covered.
        """
        quoted = '"go home," she said, "wait here."'
        plain = "go home, she said, wait here."
        spellings = (("Go home, she said, wait here.",
                      "Gohome,shesaid,waithere."),
                     ("Gohome,shesaid,waithere.",
                      "Go home, she said, wait here."))
        for order in spellings:
            with self.subTest(case="one-copy", first=order[0]):
                entries = [_entry(order[0], "C0"), _entry(order[1], "C1")]
                findings = self._duplicate_findings(entries, quoted)
                self.assertEqual(1, len(findings))
                self.assertEqual("blocking", findings[0]["severity"])
                self.assertEqual(
                    1, findings[0]["details"]["source_occurrences"])
                self.assertEqual(
                    2, findings[0]["details"]["all_text_occurrences"])
                self.assertIn(
                    "source_unsupported_contained_duplicate",
                    {finding["code"] for finding in
                     validate_chunk_quality(quoted, entries)["findings"]})
                self.assertIn(
                    "contained_source_duplicate",
                    {finding["code"]
                     for finding in audit_script(entries, quoted)["findings"]})

        for order in spellings:
            with self.subTest(case="two-copies", first=order[0]):
                source = quoted + " " + plain
                entries = [_entry(order[0], "C0"), _entry(order[1], "C1")]
                self.assertEqual([], self._duplicate_findings(entries, source))
                self.assertEqual(
                    [], [finding for finding in
                         validate_chunk_quality(source, entries)["findings"]
                         if finding["code"]
                         == "source_unsupported_contained_duplicate"])
                self.assertNotIn(
                    "contained_source_duplicate",
                    {finding["code"]
                     for finding in audit_script(entries, source)["findings"]})

                findings = self._duplicate_findings(
                    entries + [_entry(order[0], "C2")], source)
                self.assertEqual(1, len(findings))
                self.assertEqual("blocking", findings[0]["severity"])
                self.assertEqual(
                    2, findings[0]["details"]["source_occurrences"])
                self.assertEqual(
                    3, findings[0]["details"]["all_text_occurrences"])

        two_quoted = quoted + " " + quoted
        for order in spellings:
            with self.subTest(case="two-quoted-copies", first=order[0]):
                entries = [_entry(order[0], "C0"), _entry(order[1], "C1")]
                self.assertEqual(
                    [], self._duplicate_findings(entries, two_quoted))
                excess = entries + [_entry(order[0], "C2")]
                findings = self._duplicate_findings(excess, two_quoted)
                self.assertEqual(1, len(findings))
                self.assertEqual(
                    2, findings[0]["details"]["source_occurrences"])
                self.assertEqual(
                    3, findings[0]["details"]["all_text_occurrences"])
                self.assertIn(
                    "source_unsupported_contained_duplicate",
                    {finding["code"] for finding in
                     validate_chunk_quality(two_quoted, excess)["findings"]})
                self.assertIn(
                    "contained_source_duplicate",
                    {finding["code"]
                     for finding in audit_script(excess, two_quoted)["findings"]})

        # The same line with the words joined by a ZWNJ, the source written in
        # typographic quotes, and a copy lost to OCR: each is still one copy.
        variants = (
            '"go\u200chome," she said, "wait\u200chere."',
            '\u201cgo home,\u201d she said, \u201cwait here.\u201d',
            '\u201cgo home, she said, wait here.',
        )
        for source in variants:
            with self.subTest(source=source):
                entries = [_entry("Go home, she said, wait here.", "C0"),
                           _entry("Gohome,shesaid,waithere.", "C1")]
                findings = self._duplicate_findings(entries, source)
                self.assertEqual(1, len(findings))
                self.assertEqual("blocking", findings[0]["severity"])
                self.assertEqual(
                    1, findings[0]["details"]["source_occurrences"])
                self.assertEqual(
                    2, findings[0]["details"]["all_text_occurrences"])

        # Adjacent bodies with narration after them are one line too, so the
        # copy is claimable; this is the case the adjacent-only rule missed.
        adjacent = '"Go home!" "Wait here." she said.'
        entries = [_entry("Go home, wait here, she said.", "C0"),
                   _entry("Gohome,waithere,shesaid.", "C1")]
        findings = self._duplicate_findings(entries, adjacent)
        self.assertEqual(1, len(findings))
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

    def test_each_claim_pass_credits_a_two_quotation_copy(self):
        """The raw, normalized and fused passes each credit a two-body line.

        A two-quotation line has to be found by every way the gate reaches a
        copy. The raw primary-key claim matches the source's own tokens; the
        normalized claim reaches a word a Cf character split out of one source
        token, where neither the raw claim nor the boundary matcher may start;
        and the fused run joins a quotation's words that the source separated
        with a hyphen. The raw and normalized sources drop the sentence mark the
        emitted spelling leaves out, so only that claim can credit the copy;
        the fused source keeps both emissions fused, so only the fused run can.
        Each shape is one copy emitted twice, which blocks 1/2, while the
        faithful two-copy control is clean, and both public gates agree.
        """
        shapes = [
            ('"go home." she said "wait here"',
             ["Go home she said wait here", "Gohome she said waithere"]),
            ('"x\u200cgo home." she said "wait here"',
             ["Go home she said wait here", "Gohome she said waithere"]),
            ('"go-home" she said "wait-here"',
             ["Gohomeshesaidwaithere", "Gohome shesaid waithere"]),
        ]
        for source, spellings in shapes:
            with self.subTest(source=source):
                entries = [_entry(spellings[0], "C0"),
                           _entry(spellings[1], "C1")]
                findings = self._duplicate_findings(entries, source)
                self.assertEqual(1, len(findings))
                self.assertEqual("blocking", findings[0]["severity"])
                self.assertEqual(
                    1, findings[0]["details"]["source_occurrences"])
                self.assertEqual(
                    2, findings[0]["details"]["all_text_occurrences"])
                self.assertIn(
                    "source_unsupported_contained_duplicate",
                    {finding["code"] for finding in
                     validate_chunk_quality(source, entries)["findings"]})
                self.assertIn(
                    "contained_source_duplicate",
                    {finding["code"]
                     for finding in audit_script(entries, source)["findings"]})

                faithful = [_entry(spellings[0], "C0"),
                            _entry(spellings[1], "C1")]
                self.assertEqual(
                    [], self._duplicate_findings(
                        faithful, source + " " + source))

    def test_a_mismatched_ocr_quote_pair_is_not_a_quotation_body(self):
        """A quote pair the parity joined across narration is dropped (#2462 review 10 F2).

        One OCR-mangled copy (`“gone away"`) leaves a straight mark unmatched, so
        the straight-quote parity pairs the closer of one copy with the opener of
        the next and `spoken_spans` returns the narration between them as a
        body. A faithful claim partially overlaps that body and was blocked 1/3
        while a fourth emission over three copies was missed. The duplicate gate
        now keeps a body only when its own marks read as a quotation; balanced
        straight and curly bodies and nested quotations still do. Since #2507
        the parser drops the straight mark the unpaired `“` owns, so it returns
        the balanced copy; the gate still refuses the old narration body.
        """
        mixed = ('She said gone away and left, he told them. '
                 'She said \u201cgone away" and left, he told them. '
                 'She said "gone away" and left, he told them.')
        narration = (mixed.index('"') + 1, mixed.index('"gone away"'))
        self.assertEqual(" and left, he told them. She said ",
                         mixed[narration[0]:narration[1]])
        self.assertIsNone(_trusted_quotation_range(mixed, *narration))
        body = spoken_spans(mixed, "paired_quotes", strip_edges=False)[0]
        self.assertEqual("gone away", mixed[body[0]:body[1]])
        self.assertEqual(body, _trusted_quotation_range(mixed, *body))
        balanced = 'She said "gone away" and left, he told them.'
        balanced_body = spoken_spans(balanced, "paired_quotes")[0]
        self.assertEqual(balanced_body, _trusted_quotation_range(balanced, *balanced_body))
        curly = 'She said \u201cgone away\u201d and left, he told them.'
        curly_body = spoken_spans(curly, "paired_quotes")[0]
        self.assertEqual(curly_body, _trusted_quotation_range(curly, *curly_body))
        nested = 'She said "gone \u00abaway\u00bb" and left, he told them.'
        nested_spans = spoken_spans(nested, "paired_quotes")
        self.assertTrue(nested_spans)
        for nested_body in nested_spans:
            self.assertEqual(nested_body, _trusted_quotation_range(nested, *nested_body))

        spellings = ("She said gone away and left, he told them.",
                     "Shesaidgoneawayandleft,hetoldthem.")
        entries = [_entry(spellings[0], "C0"), _entry(spellings[1], "C1"),
                   _entry(spellings[0], "C2")]
        self.assertEqual([], self._duplicate_findings(entries, mixed))
        self.assertEqual(
            [], [finding for finding in
                 validate_chunk_quality(mixed, entries)["findings"]
                 if finding["code"] == "source_unsupported_contained_duplicate"])
        self.assertNotIn(
            "contained_source_duplicate",
            {finding["code"] for finding in audit_script(entries, mixed)["findings"]})

        findings = self._duplicate_findings(
            entries + [_entry(spellings[1], "C3")], mixed)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(3, findings[0]["details"]["source_occurrences"])
        self.assertEqual(4, findings[0]["details"]["all_text_occurrences"])

        # The other spelling of the same OCR damage: a straight opener closed
        # by a curly mark. The bogus body starts at a real opener and ends at
        # the next copy's opener, so both shapes of the body are checked.
        straight_open = ('She said "gone away\u201d and left, he told them. '
                         'She said "gone away" and left, he told them. '
                         'She said "gone away" and left, he told them.')
        first = straight_open.index('"')
        bogus = (first + 1, straight_open.index('"', first + 1))
        self.assertEqual("gone away\u201d and left, he told them. She said ",
                         straight_open[bogus[0]:bogus[1]])
        self.assertIsNone(_trusted_quotation_range(straight_open, *bogus))
        body = spoken_spans(straight_open, "paired_quotes")[0]
        self.assertEqual("gone away", straight_open[body[0]:body[1]])
        self.assertEqual(body, _trusted_quotation_range(straight_open, *body))
        entries = [_entry(spellings[0], "C0"), _entry(spellings[1], "C1"),
                   _entry(spellings[0], "C2")]
        self.assertEqual(
            [], self._duplicate_findings(entries, straight_open))
        findings = self._duplicate_findings(
            entries + [_entry(spellings[1], "C3")], straight_open)
        self.assertEqual(1, len(findings))
        self.assertEqual(3, findings[0]["details"]["source_occurrences"])
        self.assertEqual(4, findings[0]["details"]["all_text_occurrences"])

    def test_ocr_closer_does_not_extend_a_distinct_pair_to_the_next_copy(self):
        spellings = ("She said gone away and left, he told them.",
                     "Shesaidgoneawayandleft,hetoldthem.")
        for opener, closer in (("«", "»"), ("„", "“"), ("„", "”"), ("“", "”"), ("»", "«")):
            wrong_closer = "”" if opener in "«»" else "»"
            damaged_endings = ('" and', '!" and', ' " and', '"and', ' and',
                               f'{wrong_closer} and')
            intact = f'She said {opener}gone away{closer} and left, he told them.'
            for ending in damaged_endings:
                damaged = f'She said {opener}gone away{ending} left, he told them.'
                for copies, emissions in ((3, 2), (3, 3), (2, 3)):
                    for order in (spellings, spellings[::-1]):
                        with self.subTest(pair=opener + closer, ending=ending,
                                          copies=copies, emissions=emissions, first=order[0]):
                            self._check_ocr_copy_claims(damaged, intact, copies, emissions, order)

    def _check_ocr_copy_claims(self, damaged, intact, copies, emissions, order):
        source = " ".join([damaged] + [intact] * (copies - 1))
        blocks = emissions > copies
        entries = [_entry(order[i % 2], f"C{i}") for i in range(emissions)]
        findings = self._duplicate_findings(entries, source)
        if blocks:
            self.assertEqual(1, len(findings))
            self.assertEqual(copies, findings[0]["details"]["source_occurrences"])
            self.assertEqual(emissions, findings[0]["details"]["all_text_occurrences"])
        else:
            self.assertEqual([], findings)
        self.assertEqual(blocks, "source_unsupported_contained_duplicate" in
                         {f["code"] for f in validate_chunk_quality(source, entries)["findings"]})
        self.assertEqual(blocks, "contained_source_duplicate" in
                         {f["code"] for f in audit_script(entries, source)["findings"]})

    def test_closers_in_the_later_copy_do_not_restore_an_unclosed_quote(self):
        spellings = ("She said gone away and left, he told them.",
                     "Shesaidgoneawayandleft,hetoldthem.")
        for opener, closer in (("«", "»"), ("„", "“"), ("„", "”"), ("“", "”"), ("»", "«")):
            wrong_closer = "”" if opener in "«»" else "»"
            endings = ('" and', '!" and', ' " and', '"and', ' and', f'{wrong_closer} and')
            intact_variants = (
                f'She said {opener}gone {opener}away{closer} and left, he told them.{closer}',
                f'She said {opener}gone away{closer}{closer} and left, he told them.',
            )
            for ending in endings:
                damaged = f'She said {opener}gone away{ending} left, he told them.'
                for intact in intact_variants:
                    for copies, emissions in ((3, 2), (3, 3), (2, 3)):
                        for order in (spellings, spellings[::-1]):
                            with self.subTest(pair=opener + closer, ending=ending, intact=intact,
                                              copies=copies, emissions=emissions, first=order[0]):
                                self._check_ocr_copy_claims(damaged, intact, copies, emissions, order)

    def test_distinct_quote_body_preserves_nesting_and_paragraph_reopenings(self):
        controls = (
            '«Use the 6" ruler, then say «gone away» aloud.»',
            '«She said "stay here" and then said «gone away» aloud.»',
            '«He said "I said "hi"" then «go» away»',
            '«Use the 6" ruler.\n\n«Then say gone away.»',
            '“She said „Stay here“ and then left.”',
        )
        for source in controls:
            with self.subTest(source=source):
                spans = spoken_spans(source, "paired_quotes")
                self.assertTrue(spans)
                roles = classify_german_high_marks(source)[:2]
                self.assertEqual([(1, len(source) - 1)],
                                 [_trusted_quotation_range(source, *span, roles)
                                  for span in spans])

    def test_narrowed_ocr_span_preserves_later_adjacent_quote_boundaries(self):
        source = '«First! «Go» «home!»'
        ranges = [_trusted_quotation_range(source, *span)
                  for span in spoken_spans(source, "paired_quotes")]
        self.assertEqual([(9, 11), (14, 19)], ranges)
        self.assertEqual(["Go", "home!"], [source[start:stop] for start, stop in ranges])
        self.assertIsNone(_trusted_quotation_range("««»", 1, 2))

    def test_recovered_nested_range_respects_measurements_and_other_quotes(self):
        source = '„Outer „Inner“ with a 6“ board before the end.“'
        span, = spoken_spans(source, "paired_quotes")
        roles = classify_german_high_marks(source)[:2]
        self.assertEqual((1, len(source) - 1),
                         _trusted_quotation_range(source, *span, roles))

        source = '„Outer „Inner“ and “English” before the end.“'
        inner, following = spoken_spans(source, "paired_quotes")
        roles = classify_german_high_marks(source)[:2]
        self.assertEqual((source.index("Inner"), inner[1]),
                         _trusted_quotation_range(source, *inner, roles, limit=following[0] - 1))

    def test_the_closing_scan_keeps_its_three_bounds(self):
        """A paragraph, surplus closers and a German opener end the scan (#2518).

        Each bound is checked on the helper itself, with the parser's span,
        because no gate verdict tells them apart today.
        """
        # A closer after a blank line never ends a body that opened before it.
        source = "«a «b» c\n\nd» e"
        self.assertEqual([(1, 5)], spoken_spans(source, "paired_quotes"))
        self.assertEqual((4, 5), _trusted_quotation_range(source, 1, 5))
        self.assertEqual((1, 10), _trusted_quotation_range("«a «b» c d» e", 1, 5))
        # Two openings take two closers. The surplus `»` closes nothing.
        source = "«a «b» c» d»"
        self.assertEqual([(1, 5)], spoken_spans(source, "paired_quotes"))
        self.assertEqual((1, 8), _trusted_quotation_range(source, 1, 5))
        # A German `“` that opens an English quotation closes nothing.
        source = "„Outer „Inner“ and “English” before the end.“"
        roles = classify_german_high_marks(source)[:2]
        self.assertEqual({source.index("“English")}, roles[1])
        inner = spoken_spans(source, "paired_quotes")[0]
        self.assertEqual((1, len(source) - 1),
                         _trusted_quotation_range(source, *inner, roles))

    def test_surplus_closers_after_a_multi_opener_body_keep_faithful_copies(self):
        """The duplicate gate reads a body with surplus closers (#2518).

        Two copies stay clean and a third emission blocks 2/3. Without the
        closer bound, the scan ran past the body's openings and raised.
        """
        for source, line in (('«Wait «go» home.» away» «Wait go home.»', "Wait go home."),
                             ('«Go «home» now» she said» «Go home now» he said.', "Go home now.")):
            with self.subTest(source=source):
                entries = [_entry(line, f"C{i}") for i in range(3)]
                self.assertEqual([], self._duplicate_findings(entries[:2], source))
                finding, = self._duplicate_findings(entries, source)
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(2, finding["details"]["source_occurrences"])
                self.assertEqual(3, finding["details"]["all_text_occurrences"])

    def test_a_claim_contains_whole_quotation_bodies(self):
        """The containment rule behind both gates, case by case (#2462 r9, r10).

        `_claim_crosses_source_boundary` is the one decision the raw claim, the
        normalized claim and the fused run share. A claim may sit inside a body,
        cover a body whole, or contain complete bodies together with the text
        around or between them; it may not take part of a body and spill out,
        and it may not consist only of one body after another, which is how
        `"Go home!" "Go" "home!"` would fabricate a third copy (#2462 gate 5
        B1). A body nested in another counts once.
        """
        bodies = ((1, 3), (4, 6))
        self.assertFalse(_claim_crosses_source_boundary(0, 2, (), ()))  # no body
        self.assertFalse(_claim_crosses_source_boundary(5, 6, (), bodies))  # inside
        self.assertFalse(_claim_crosses_source_boundary(1, 3, (), bodies))  # whole
        self.assertFalse(_claim_crosses_source_boundary(0, 4, (), bodies))  # contains
        self.assertTrue(_claim_crosses_source_boundary(2, 5, (), bodies))   # spills in
        self.assertTrue(_claim_crosses_source_boundary(2, 7, (), bodies))   # spills out
        self.assertFalse(_claim_crosses_source_boundary(0, 6, (), bodies))  # two + words
        # Two complete bodies with no claimed word outside them: adjacent
        # fragments of one written line, never a second copy.
        self.assertTrue(_claim_crosses_source_boundary(
            0, 4, (), ((0, 2), (2, 4))))
        self.assertFalse(_claim_crosses_source_boundary(
            0, 6, (), ((0, 2), (2, 4))))  # trailing narration is a line
        self.assertFalse(
            _claim_crosses_source_boundary(0, 6, (), ((0, 6), (1, 3))))
        self.assertTrue(_claim_crosses_source_boundary(2, 5, (3,), ()))
        # `first` is where the body scan starts (#2715). Starting at body 1
        # leaves only the whole body (4, 6) inside the claim.
        self.assertTrue(_claim_crosses_source_boundary(2, 7, (), bodies, first=0))
        self.assertFalse(_claim_crosses_source_boundary(2, 7, (), bodies, first=1))

    def test_a_quotation_body_is_placed_across_a_composed_fold(self):
        """A composed fold before the quotations keeps their bodies placed (#2462 r9 N4).

        The halfwidth katakana pair U+FF8A U+FF9F composes under NFKC but the
        second character is Lm, not a combining mark, so the offset map used to
        give up on the whole source and drop every quotation body. The raw
        claim then spanned the two bodies of `"Go" "home!"` and credited a
        second copy, so a faithful two-emission split looked clean. The cluster
        walk now asks the fold whether a pair composes, the bodies are placed,
        and the one real copy blocks.
        """
        source = '\uff8a\uff9f\u30f3 "Go home!" "Go" "home!"'
        entries = [_entry("Gohome.", "C0"), _entry("Go home.", "C1")]
        findings = self._duplicate_findings(entries, source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])
        self.assertIn(
            "source_unsupported_contained_duplicate",
            {finding["code"]
             for finding in validate_chunk_quality(source, entries)["findings"]})
        self.assertIn(
            "contained_source_duplicate",
            {finding["code"] for finding in audit_script(entries, source)["findings"]})

    def test_one_original_token_cannot_credit_two_normalized_copies(self):
        """A passcode token earns one incidental copy, never two (#2462 gate 5 B2).

        The source `"Go home!" she said. The invented passcode was
        go\\u200chome\\u200cgo\\u200chome\\u200cward.` carries the quoted line
        once. Both normalized `go home` matches fall inside the one passcode
        token, so the normalized claim used to credit it twice and the three
        emissions looked faithful. Rejecting a candidate that overlaps the
        copies this call already credited leaves one quoted copy plus one
        incidental copy, so the three emissions still block 2/3 through both
        public gates. The control splits the passcode into two original tokens,
        where two incidental credits are real and the same three emissions stay
        clean.
        """
        narration = ("she said. The invented passcode was "
                     "go\u200chome\u200cgo\u200chome\u200cward.")
        source = '"Go home!" ' + narration
        entries = [_entry("Go home.", "C1"), _entry("Go home.", "C2"),
                   _entry("Gohome.", "C3"), _entry(narration)]
        findings = self._duplicate_findings(entries, source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(2, findings[0]["details"]["source_occurrences"])
        self.assertEqual(3, findings[0]["details"]["all_text_occurrences"])
        self.assertIn(
            "source_unsupported_contained_duplicate",
            {finding["code"]
             for finding in validate_chunk_quality(source, entries)["findings"]})
        self.assertIn(
            "contained_source_duplicate",
            {finding["code"] for finding in audit_script(entries, source)["findings"]})

        control_narration = ("she said. The invented passcode was "
                             "go\u200chome and go\u200chome.")
        control = '"Go home!" ' + control_narration
        control_entries = [_entry("Go home.", "C1"), _entry("Go home.", "C2"),
                           _entry("Gohome.", "C3"), _entry(control_narration)]
        self.assertEqual([], self._duplicate_findings(control_entries, control))

    def test_single_spelling_counts_hyphenation_variants_and_keeps_numeric_controls(self):
        """Single-spelling path counts source hyphenation variants via the shared rule (#2484)."""
        cases = (
            ('"Mr. Abcd-ef," she said. "Mr. Ab cd ef," he said.', "Mr Ab cd ef."),
            ('"Mr. Abcd-ef," she said. "Mr. Ab cd ef," he said.', "Mr. Ab cd ef."),
            ('"To-day," she said. "Today," he said.', "Today."),
            ('"Abcd-ef," she said. "Ab cd ef," he said.', "Abcdef."),
        )
        for source, line in cases:
            with self.subTest(source=source, line=line):
                faithful = [_entry(line, "C0"), _entry(line, "C1"),
                            _entry("she said."), _entry("he said.")]
                self.assertEqual([], self._duplicate_findings(faithful, source))
                self.assertEqual([], [f for f in audit_script(faithful, source)["findings"]
                                      if f["code"] == "contained_source_duplicate"])
                self.assertEqual([], [f for f in validate_chunk_quality(source, faithful)["findings"]
                                      if f["code"] == "source_unsupported_contained_duplicate"])

                extra = faithful + [_entry(line, "C2")]
                findings = self._duplicate_findings(extra, source)
                self.assertEqual(1, len(findings))
                self.assertEqual("blocking", findings[0]["severity"])
                self.assertEqual(2, findings[0]["details"]["source_occurrences"])
                self.assertEqual(3, findings[0]["details"]["all_text_occurrences"])
                self.assertEqual(0, findings[0]["details"]["unemitted_source_split_support"])
                self.assertIn("source_unsupported_contained_duplicate",
                              {f["code"] for f in validate_chunk_quality(source, extra)["findings"]})
                self.assertIn("contained_source_duplicate",
                              {f["code"] for f in audit_script(extra, source)["findings"]})

        # Numeric-boundary negative controls: digit-punctuation pairs must not
        # fuse into a single-number copy on the single-spelling path.
        for source, line in (
            ('The range is 5-6. "56," she said.', "56."),
            ('At 5:30 he left. "530," she said.', "530."),
            ('Ratio 5/6 held. "56," she said.', "56."),
            ('Numbers 5, 6 fell. "56," she said.', "56."),
            ('He paid 1,000 coins. "1000," she said.', "1000."),
            # Roman numeral characters fold to Latin letters ("vi-vii") in
            # the comparison view, but they are still digits (#2701).
            ('"\u2165-\u2166," she said. "\u2165\u2166," he said.', "\u2165\u2166."),
            ('Pages \u216b-\u2160 fell. "\u216b\u2160," she said.', "\u216b\u2160."),
            # The small numerals and the end of the range are numerals too
            # (#2715).
            ('"\u2175-\u2176," she said. "\u2175\u2176," he said.', "\u2175\u2176."),
            ('Pages \u217b-\u2170 fell. "\u217b\u2170," she said.', "\u217b\u2170."),
            ('"\u2187-\u2188," she said. "\u2187\u2188," he said.', "\u2187\u2188."),
        ):
            with self.subTest(numeric=source):
                findings = self._duplicate_findings(
                    [_entry(line, "C0"), _entry(line, "C1")], source)
                self.assertEqual(1, len(findings))
                self.assertEqual(1, findings[0]["details"]["source_occurrences"])
                self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

        # Letters are not numerals: Latin "VI-VII" is a hyphenated word pair,
        # so it still joins and two faithful emissions stay clean.
        self.assertEqual([], self._duplicate_findings(
            [_entry("VIVII.", "C0"), _entry("VIVII.", "C1")],
            '"VI-VII," she said. "VIVII," he said.'))
        # Both sides must be numerals: a Roman numeral hyphenated to a word
        # still joins, on either side.
        for source, line in (('"\u2165-ab," she said. "\u2165ab," he said.', "\u2165ab."),
                             ('"ab-\u2165," she said. "ab\u2165," he said.', "ab\u2165.")):
            with self.subTest(mixed=source):
                self.assertEqual([], self._duplicate_findings(
                    [_entry(line, "C0"), _entry(line, "C1")], source))

    def test_numeral_guard_falls_back_to_digits_without_an_offset_map(self):
        """Without the offset map, only a digit is a numeral (#2715).

        A Roman numeral character is read through `_comparison_offset_map`.
        When that map cannot be built, the guard keeps `isdigit` alone: Arabic
        digits still never fuse across numeral punctuation, and a Roman pair
        joins like letters, as it did before #2701.
        """
        roman = '"Ⅵ-Ⅶ," she said. "ⅥⅦ," he said.'
        digits = 'The range is 5-6. "56," she said.'
        with patch("zenith_contained_duplicates._comparison_offset_map",
                   return_value=None) as offset_map:
            self.assertEqual([], self._duplicate_findings(
                [_entry("ⅥⅦ.", "C0"), _entry("ⅥⅦ.", "C1")], roman))
            self.assertTrue(offset_map.called)
            finding, = self._duplicate_findings(
                [_entry("56.", "C0"), _entry("56.", "C1")], digits)
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])
        # With the map, the same Roman pair is a numeral and blocks 1/2.
        finding, = self._duplicate_findings(
            [_entry("ⅥⅦ.", "C0"), _entry("ⅥⅦ.", "C1")], roman)
        self.assertEqual(1, finding["details"]["source_occurrences"])

    def test_single_spelling_counts_a_source_whose_every_copy_is_hyphenated(self):
        """No per-view copy still runs the shared capacity rule (#2701).

        `"To-day"` never reads as `today` in the per-view key, so the single
        spelling `Today.` started from a capacity of 0 and skipped the fused-run
        pass. A capacity of 0 is no finding, so any number of emissions passed,
        while the same lines in mixed spellings were counted against two copies.
        """
        source = '"To-day," she said. "To-day," he said.'
        for emitted in (["Today."], ["Today."] * 2):
            with self.subTest(emitted=len(emitted)):
                self.assertEqual([], self._duplicate_findings(
                    [_entry(text, f"C{i}") for i, text in enumerate(emitted)], source))
        for third in (["Today.", "Today.", "Today."], ["Today.", "To day.", "Today."]):
            with self.subTest(third=third):
                entries = [_entry(text, f"C{i}") for i, text in enumerate(third)]
                finding, = self._duplicate_findings(entries, source)
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(2, finding["details"]["source_occurrences"])
                self.assertEqual(3, finding["details"]["all_text_occurrences"])
                self.assertIn(
                    "source_unsupported_contained_duplicate",
                    {f["code"] for f in validate_chunk_quality(source, entries)["findings"]})
                self.assertIn(
                    "contained_source_duplicate",
                    {f["code"] for f in audit_script(entries, source)["findings"]})
        # A line the source does not carry at all is still no finding here.
        self.assertEqual([], self._duplicate_findings(
            [_entry("Tonight.", "C0"), _entry("Tonight.", "C1")], source))

    def test_dropped_sentence_mark_controls_keep_word_boundary_and_fusion_separate(self):
        """Dropped-mark capacity keeps faithful mark, word boundary, and fusion separate (#2485)."""
        source = '"Stop. To-day," she said. "Stop. Today," he said.'
        # Faithful mark and dropped mark preserving the word boundary both fit 2 copies.
        for line in ("Stop. Today.", "Stop today."):
            with self.subTest(line=line):
                faithful = [_entry(line, "C0"), _entry(line, "C1"),
                            _entry("she said."), _entry("he said.")]
                self.assertEqual([], self._duplicate_findings(faithful, source))
                extra = self._duplicate_findings(faithful + [_entry(line, "C2")], source)
                self.assertEqual(1, len(extra))
                self.assertEqual("blocking", extra[0]["severity"])
                self.assertEqual(2, extra[0]["details"]["source_occurrences"])
                self.assertEqual(3, extra[0]["details"]["all_text_occurrences"])

        # Mixed spellings that keep the word boundary also catch a third emission.
        mixed_source = '"Stop. To-day," she said. "Stop. To-day," he said.'
        mixed_extra = self._duplicate_findings(
            [_entry("Stop today.", "C0"), _entry("Stop to day.", "C1"),
             _entry("Stop today.", "C2"), _entry("she said."), _entry("he said.")],
            mixed_source)
        self.assertEqual(1, len(mixed_extra))
        self.assertEqual("blocking", mixed_extra[0]["severity"])
        self.assertEqual(2, mixed_extra[0]["details"]["source_occurrences"])
        self.assertEqual(3, mixed_extra[0]["details"]["all_text_occurrences"])

        # Fusing across an omitted sentence mark remains refused (consistent
        # with the pinned sentence-end invariants on main).
        fused_omitted = self._duplicate_findings(
            [_entry("Stop today.", "C0"), _entry("Stopto day.", "C1"),
             _entry("she said."), _entry("he said.")], source)
        self.assertEqual(1, len(fused_omitted))
        self.assertEqual("blocking", fused_omitted[0]["severity"])
        self.assertEqual(1, fused_omitted[0]["details"]["source_occurrences"])
        self.assertEqual(2, fused_omitted[0]["details"]["all_text_occurrences"])

        self.assertEqual([], self._duplicate_findings(
            [_entry("Stoptoday.", "C0"), _entry("Stoptoday.", "C1"),
             _entry("Stoptoday.", "C2"), _entry("she said."), _entry("he said.")],
            mixed_source))

        # A cross-sentence fused run at a common word boundary must be deferred
        # behind a real same-sentence copy so boundary spans cannot double-count.
        deferred_source = '"Ab ab," she said. A-b. A-b, a-b! A-b.'
        deferred_findings = self._duplicate_findings(
            [_entry("Ab ab.", "C0"), _entry("Ab ab.", "C1"),
             _entry("Ab ab.", "C2"), _entry("she said.")],
            deferred_source)
        self.assertEqual(1, len(deferred_findings))
        self.assertEqual("blocking", deferred_findings[0]["severity"])
        self.assertEqual(2, deferred_findings[0]["details"]["source_occurrences"])
        self.assertEqual(3, deferred_findings[0]["details"]["all_text_occurrences"])

    def test_adjacent_full_quotations_count_as_a_source_copy_without_crediting_fragments(self):
        """Adjacent complete-sentence quotations count as one copy; fragments stay rejected (#2510)."""
        one_copy = '"Go home!" "Wait here."'
        mixed_pair = [_entry("Go home! Wait here.", "C1"),
                      _entry("Go\u200bhome! Wait here.", "C2")]
        findings = self._duplicate_findings(mixed_pair, one_copy)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])
        self.assertIn("source_unsupported_contained_duplicate",
                      {f["code"] for f in validate_chunk_quality(one_copy, mixed_pair)["findings"]})
        self.assertIn("contained_source_duplicate",
                      {f["code"] for f in audit_script(mixed_pair, one_copy)["findings"]})

        self.assertFalse(_claim_crosses_source_boundary(0, 4, (), ((0, 2), (2, 4)), (2,)))
        self.assertTrue(_claim_crosses_source_boundary(0, 4, (), ((0, 2), (2, 4)), ()))
        self.assertTrue(_claim_crosses_source_boundary(0, 4, (), ((0, 2), (2, 3), (3, 4)), (2,)))

        two_copies = '"Go home!" "Wait here." "Go home!" "Wait here."'
        self.assertEqual([], self._duplicate_findings(mixed_pair, two_copies))
        third = self._duplicate_findings(
            mixed_pair + [_entry("Go home! Wait here.", "C3")], two_copies)
        self.assertEqual(1, len(third))
        self.assertEqual("blocking", third[0]["severity"])
        self.assertEqual(2, third[0]["details"]["source_occurrences"])
        self.assertEqual(3, third[0]["details"]["all_text_occurrences"])

        # Negative controls: adjacent fragments and bodies without an emitted
        # sentence mark between them must stay rejected.
        for fragment_source in ('"Go home!" "Go" "home!"', '"Go home!" "Go." "home!"'):
            with self.subTest(source=fragment_source):
                frag_findings = self._duplicate_findings(
                    [_entry("Gohome.", "C1"), _entry("Go home.", "C2")], fragment_source)
                self.assertEqual(1, len(frag_findings))
                self.assertEqual("blocking", frag_findings[0]["severity"])
                self.assertEqual(1, frag_findings[0]["details"]["source_occurrences"])
                self.assertEqual(2, frag_findings[0]["details"]["all_text_occurrences"])

        # Fragments are never a second copy beside a complete one (above). With
        # no complete copy they are the only place the source carries the line,
        # so they are its one copy: one emission is clean, and two emissions in
        # mixed spellings block 1/2 as two in one spelling already did (#2701).
        # Two fragment copies hold two emissions, and a third blocks 2/3.
        dropped_mark_pair = [_entry("Go home wait here.", "C1"),
                             _entry("Go\u200bhome wait here.", "C2")]
        for emitted, fragment_source in (
                (mixed_pair, '"Go home!" "Wait" "here."'),
                (dropped_mark_pair, one_copy)):
            with self.subTest(fragments=fragment_source, line=emitted[0]["text"]):
                self.assertEqual([], self._duplicate_findings(
                    emitted[:1], fragment_source))
                for pair in (emitted, [emitted[0], _entry(emitted[0]["text"], "C2")]):
                    finding, = self._duplicate_findings(pair, fragment_source)
                    self.assertEqual("blocking", finding["severity"])
                    self.assertEqual(1, finding["details"]["source_occurrences"])
                    self.assertEqual(2, finding["details"]["all_text_occurrences"])
                twice = fragment_source + " " + fragment_source
                self.assertEqual([], self._duplicate_findings(emitted, twice))
                finding, = self._duplicate_findings(
                    emitted + [_entry(emitted[0]["text"], "C3")], twice)
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(2, finding["details"]["source_occurrences"])
                self.assertEqual(3, finding["details"]["all_text_occurrences"])
        # A run that takes part of a body and spills into narration is not a
        # copy beside a run of whole bodies (#2715). When every run spills,
        # the spaced spelling's per-view key counts the spill once and blocks
        # 1/2, and the fused and mixed spellings get that one copy too, so the
        # verdict does not depend on the spelling. Spills never add up: three
        # spill sites are still one copy.
        spill = '"Ab cd ef" gh, she said.'
        self.assertEqual([], self._duplicate_findings([_entry("Efgh.", "C0")], spill))
        for source in (spill, '"Ab ef" gh. "Cd e-f" gh. "Xy e-f" gh.'):
            for pair in (["Ef gh.", "Ef gh."], ["Efgh.", "Efgh."],
                         ["Ef gh.", "Ef\u200bgh."], ["Ef\u200cgh.", "Ef-gh."]):
                with self.subTest(spill=pair, source=source):
                    finding, = self._duplicate_findings(
                        [_entry(text, f"C{i}") for i, text in enumerate(pair)], source)
                    self.assertEqual("blocking", finding["severity"])
                    self.assertEqual(1, finding["details"]["source_occurrences"])
                    self.assertEqual(2, finding["details"]["all_text_occurrences"])
        # Overlapping rejected runs share tokens, so they are one copy, not
        # two: `"No" "no" "no"` holds `nono` at words 0-1 and at words 1-2.
        finding, = self._duplicate_findings(
            [_entry("Nono.", "C0"), _entry("Nono.", "C1")], '"No" "no" "no"')
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])
        # Among overlapping runs of different lengths, the earliest ending run
        # leaves room for the most copies (#2715). `"No" "n" "o" "no" "no"`
        # holds `nono` at words 0-2, 1-3 and 3-4: words 0-2 and 3-4 are two
        # copies, while taking words 1-3 first would leave only one. The
        # narration prefix moves the runs to words 6-8, 7-9 and 9-10, where an
        # unsorted set yields the middle run first.
        for source in ('"No" "n" "o" "no" "no"', '"No" "no" "no" "no"',
                       'She waited by the old door. "No" "n" "o" "no" "no"'):
            with self.subTest(overlap=source):
                self.assertEqual([], self._duplicate_findings(
                    [_entry("Nono.", f"C{i}") for i in range(2)], source))
                finding, = self._duplicate_findings(
                    [_entry("Nono.", f"C{i}") for i in range(3)], source)
                self.assertEqual(2, finding["details"]["source_occurrences"])
                self.assertEqual(3, finding["details"]["all_text_occurrences"])
        self.assertIn(
            "source_unsupported_contained_duplicate",
            {f["code"] for f in validate_chunk_quality(
                '"Go home!" "Wait" "here."', mixed_pair)["findings"]})
        self.assertIn(
            "contained_source_duplicate",
            {f["code"] for f in audit_script(
                mixed_pair, '"Go home!" "Wait" "here."')["findings"]})

    def test_a_narration_spill_does_not_hide_a_duplicated_fragment_line(self):
        """A spill is never credited beside a run of whole bodies (#2715).

        `"Run" "go home."` holds the line once, as two adjacent fragments.
        `"r-un" go home` takes part of a body and spills into narration, which
        is not a copy. Crediting it raised the capacity to two, so a duplicated
        line passed in every spelling.
        """
        source = '"Run" "go home." She ran. "I had to r-un" go home, she said.'
        for pair in (["Run go home.", "Run go home."], ["Rungohome.", "Rungohome."],
                     ["Run go home.", "Rungohome."],
                     ["Run\u200bgo\u200chome.", "Run\u200bgo\u200chome."],
                     ["Run\u200cgo home.", "Run-go-home."]):
            with self.subTest(pair=pair):
                entries = [_entry(text, f"C{i}") for i, text in enumerate(pair)]
                self.assertEqual([], self._duplicate_findings(entries[:1], source))
                finding, = self._duplicate_findings(entries, source)
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])
                self.assertEqual(2, finding["details"]["all_text_occurrences"])
                self.assertIn(
                    "source_unsupported_contained_duplicate",
                    {f["code"] for f in validate_chunk_quality(source, entries)["findings"]})
                self.assertIn(
                    "contained_source_duplicate",
                    {f["code"] for f in audit_script(entries, source)["findings"]})
        # Spill sites alone add nothing to the one per-view copy.
        finding, = self._duplicate_findings(
            [_entry("Ef gh.", "C0"), _entry("Ef gh.", "C1")],
            '"Ab ef" gh. "Cd e-f" gh. "Xy e-f" gh.')
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])
        # A fragment copy beside a spill is the line's one copy, in every
        # spelling. Three emissions block 1/3 (#2715 round 2, L1).
        finding, = self._duplicate_findings(
            [_entry(text, f"C{i}") for i, text in
             enumerate(["Waitgo sir.", "Wait-go-sir!", "Wait gosir!"])],
            '"wait-go!" "sir." \n\n "now wait" go-sir, gh.')
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(3, finding["details"]["all_text_occurrences"])

    def test_a_fragment_copy_cut_at_a_dropped_mark_counts_in_every_spelling(self):
        """A mark between two quotation bodies is crossed for every spelling (#2715).

        `"Cd!" "run run."` holds the line `Cd run run!` once, as two adjacent
        fragments. The fused pass crossed the dropped `!` only where every
        emitted spelling kept a word boundary there, so a U+200B or fused
        spelling never reached the copy. Two such lines then passed against one
        copy, and two faithful lines against two copies were refused when the
        other copy was reachable.
        """
        one = '"Cd!" "run run."'
        two = '"Cd-run!" "run." "Cd!" "run run."'
        spill_and_two = '"Sir cd" run-run, she said. ' + two
        for line in ("Cd run run!", "Cdrunrun!", "Cd\u200brun\u200crun!",
                     "Cd\u200crun\u200crun!", "Cd\u200brun run!", "Cd-run run!"):
            with self.subTest(line=line):
                entries = [_entry(line, f"C{i}") for i in range(3)]
                self.assertEqual([], self._duplicate_findings(entries[:1], one))
                finding, = self._duplicate_findings(entries[:2], one)
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])
                self.assertEqual(2, finding["details"]["all_text_occurrences"])
                self.assertEqual([], self._duplicate_findings(entries[:2], two))
                self.assertEqual([], self._duplicate_findings(entries[:2], spill_and_two))
                finding, = self._duplicate_findings(entries, two)
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(2, finding["details"]["source_occurrences"])
                self.assertEqual(3, finding["details"]["all_text_occurrences"])
        # Only a mark between two bodies is crossed. A mark in narration, or
        # one between narration and a body, still divides two sentences, so
        # the fused line has no copy there (gate 3 B1).
        for source in ("Cd. Run run.", '"Ab" cd. "Run run."'):
            with self.subTest(source=source):
                self.assertEqual([], self._duplicate_findings(
                    [_entry("Cdrunrun!", f"C{i}") for i in range(2)], source))

    def test_a_zwnj_split_word_before_a_fragment_copy_keeps_the_body_cut(self):
        """The body cut is read at the body's own source token (#2727).

        A ZWNJ inside an earlier source word splits it into two normalized
        words, so every later normalized index is one ahead of its source
        token. Reading the cut at the normalized index then misses the dropped
        mark between `"Cd!"` and `"run run."`, and the fused and U+200B
        spellings lose the copy or gain a false block.
        """
        lines = ("Cdrunrun!", "Cd​run‌run!", "Cd​run run!")
        for prefix in ("She went to‌day. ", '"Ab‌cd." '):
            one = prefix + '"Cd!" "run run."'
            two = prefix + '"Cd-run!" "run." "Cd!" "run run."'
            for line in lines:
                with self.subTest(source=one, line=line):
                    self._assert_capacity(one, line, 1, 1)
                    self._assert_capacity(one, line, 2, 1)
                with self.subTest(source=two, line=line):
                    self._assert_capacity(two, line, 2, 2)
                    self._assert_capacity(two, line, 3, 2)

    INTERRUPTED_SPELLINGS = ("Go home.", "Gohome.", "Go​home.",
                             "Go‌home.", "Go-home.")

    def _assert_capacity(self, source, line, emissions, capacity):
        """Emissions up to `capacity` pass; one more blocks capacity/emissions."""
        entries = [_entry(line, f"C{i}") for i in range(emissions)]
        if emissions <= capacity:
            self.assertEqual([], self._duplicate_findings(entries, source))
            return
        findings = self._duplicate_findings(entries, source)
        self.assertEqual(1, len(findings), findings)
        finding, = findings
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(capacity, finding["details"]["source_occurrences"])
        self.assertEqual(emissions, finding["details"]["all_text_occurrences"])

    def test_an_interrupted_copy_is_one_source_copy_in_every_spelling(self):
        """Narration inside a quotation does not hide its line (#2724).

        `"Go," she said, "home?"` holds the line `Go home.` once. The gate
        never counted it, so the line had no copy at all: two emissions passed
        unchecked. Every quote style the parser pairs is covered, and a line
        that narration interrupts twice is one copy too.
        """
        sources = ('"Go," she said, "home?"',
                   '“Go,” she said, “home?”',
                   '«Go,» she said, «home?»',
                   '„Go,“ she said, „home?“')
        for source in sources:
            for line in self.INTERRUPTED_SPELLINGS:
                with self.subTest(source=source, line=line):
                    self._assert_capacity(source, line, 1, 1)
                    self._assert_capacity(source, line, 2, 1)
                    self._assert_capacity(source, line, 3, 1)
        twice = '"Go," she said, "home," he added, "now."'
        for line in ("Go home now.", "Gohomenow.", "Go‌home-now."):
            with self.subTest(source=twice, line=line):
                self._assert_capacity(twice, line, 1, 1)
                self._assert_capacity(twice, line, 2, 1)

    def test_an_interrupted_copy_beside_a_whole_copy_is_a_second_copy(self):
        """A whole copy and an interrupted copy are two copies (#2724).

        Narration of any length is skipped, and no sentence end lies in
        `the wind blew`, so the fused spelling counts both copies too.
        """
        for source in ('"Go home," she said. "Go," she said, "home?"',
                       '"Go home!" he said. "Go," the wind blew, "home."'):
            for line in self.INTERRUPTED_SPELLINGS:
                with self.subTest(source=source, line=line):
                    self._assert_capacity(source, line, 2, 2)
                    self._assert_capacity(source, line, 3, 2)

    def test_an_interrupted_copy_survives_a_change_of_quote_style(self):
        # The closing scan for “Wait must stop before the next quotation.
        # Otherwise the final ” swallows the break between Go and home (#3318).
        for ending in ('«home!»', '"home!"'):
            with self.subTest(ending=ending):
                source = f'“Go home!” “Wait “Go,” she said, {ending} She left.”'
                self._assert_capacity(source, "Go home.", 2, 2)
                self._assert_capacity(source, "Go home.", 3, 2)

    def test_a_closer_just_before_the_next_opener_prevents_an_extra_copy(self):
        # The outer ” keeps Go inside the longer quotation, separate from
        # home. Stopping one character early invents a second copy (#3318).
        for ending in ('«home!»', '"home!"'):
            with self.subTest(ending=ending):
                source = f'“Go home!” “Wait “Go,” she said,”{ending} She left.'
                self._assert_capacity(source, "Go home.", 1, 1)
                with patch("zenith_contained_duplicates._trusted_quotation_range",
                           wraps=_trusted_quotation_range) as scan:
                    self._assert_capacity(source, "Go home.", 2, 1)
                # Including the next opener alone leaves the count unchanged.
                limits = {call.kwargs.get("limit") for call in scan.call_args_list
                          if call.args[1] == source.index("Wait")}
                self.assertEqual({source.index(ending)}, limits)

    def test_two_interrupted_copies_whose_ends_touch_are_two_copies(self):
        """Touching ends never make a third copy or merge two into one (#2724).

        The end of the first copy and the start of the second spell
        `no no` too. That run is two adjacent fragments of different lines,
        and both its bodies already belong to the interrupted copies.
        """
        for source in ('"No," she said, "no!" "No," he said, "no."',
                       '"No," she said, "no!" He shook his head. "No," he said, "no."'):
            for line in ("No no.", "Nono.", "No​no.", "No‌no.", "No-no."):
                with self.subTest(source=source, line=line):
                    self._assert_capacity(source, line, 2, 2)
                    self._assert_capacity(source, line, 3, 2)

    def test_an_interrupted_copy_is_whole_words_in_one_paragraph(self):
        """A real duplicate still blocks beside runs that are not copies (#2724).

        Each of these sources holds the letters of `Go home` around
        narration without holding the line: the run starts or ends inside an
        invisible-split word, or crosses a paragraph break. None is a copy,
        so the duplicated line keeps its one real copy and blocks.
        """
        not_copies = ('"Ab‌go," she said, "home."',
                      '"Ab," go‌she said, "home."',
                      '"Go," she said, "home‌yy."',
                      '"Go,"\n\nshe said, "home."',
                      '"Go," she said,\n\n"home."')
        for source in not_copies:
            for line in ("Gohome.", "Go home."):
                with self.subTest(source=source, line=line):
                    self.assertEqual([], self._duplicate_findings(
                        [_entry(line, f"C{i}") for i in range(2)], source))
        real = " ".join(not_copies) + ' "Go," he said, "home."'
        for line in self.INTERRUPTED_SPELLINGS:
            with self.subTest(source=real, line=line):
                self._assert_capacity(real, line, 1, 1)
                self._assert_capacity(real, line, 2, 1)
        # The body after the narration must go on with the line's words:
        # `"Go," she said, "away."` is not a second copy of `Go home.`
        other_word = '"Go home!" he said. "Go," she said, "away."'
        for line in ("Go home.", "Gohome."):
            with self.subTest(source=other_word, line=line):
                self._assert_capacity(other_word, line, 2, 1)
        # A Cf-split word earlier in the source moves the normalized index of
        # every later body, so the skip must land on the body's own word.
        shifted = '"Ab‌cd." "Go," she said, "home."'
        self._assert_capacity(shifted, "Gohome.", 2, 1)

    def test_an_interrupted_copy_keeps_the_fused_run_rules(self):
        """Narration the line carries, numbers and sentence ends (#2724).

        A line whose words go on with the narration is read through it, as
        before. Two numbers are fused across the narration only where every
        emitted spelling keeps them apart (#2484). A sentence end between the
        bodies is read as a sentence end inside a run (gate 3 B1): crossed
        where the emitted line carries the mark, deferred where every spelling
        keeps a word boundary, and never fused otherwise. A deferred copy never
        takes the words of a copy that narration interrupts with a comma.
        """
        self._assert_capacity('"Go," she said, "home."', "Goshesaidhome.", 2, 1)
        # A run that has read into the narration never skips the rest of it,
        # even from the middle of an invisible-split word.
        self.assertEqual([], self._duplicate_findings(
            [_entry("Gonowhome.", f"C{i}") for i in range(2)],
            '"Go," now‌she said, "home."'))
        numbers = '"Room 56!" "Room 5," she said, "6."'
        fused, = self._duplicate_findings(
            [_entry("Room56.", f"C{i}") for i in range(2)], numbers)
        self.assertEqual(1, fused["details"]["source_occurrences"])
        self.assertEqual([], self._duplicate_findings(
            [_entry("Room 5 6.", f"C{i}") for i in range(2)], numbers))
        # The junction reads the last character of the first body and the
        # first character of the next, as the run's numeric breaks do. A
        # letter elsewhere in either word does not make it a junction of
        # words, so `a5` + `6` and `5` + `6b` are not fused either.
        for source, line in (('"Room a56!" he said. "Room a5," she said, "6."', "Room a56."),
                             ('"Room 56b!" he said. "Room 5," she said, "6b."', "Room 56b.")):
            with self.subTest(source=source):
                kept, = self._duplicate_findings(
                    [_entry(line, f"C{i}") for i in range(2)], source)
                self.assertEqual(1, kept["details"]["source_occurrences"])
        # Roman numerals are numerals by their source character, which NFKC
        # folds to letters (`\u2165` -> `vi`). The junction uses the same
        # rule as the run, so the interrupted `\u2165`, `\u2166` is no copy
        # of the fused line and the duplicate still blocks (#2701 item 8).
        roman = '"\u2165\u2166!" she said. "\u2165," she said, "\u2166."'
        self._assert_capacity(roman, "\u2165\u2166.", 2, 1)
        self._assert_capacity(roman, "\u2165 \u2166.", 2, 2)
        # The mark may close the first body or end the narration.
        for sentence in ('"Go!" she cried. "Home!"', '"Go!" she cried, "home!"',
                         '"Go," she said. "Home!"'):
            for line in ("Go home.", "Go! Home!"):
                with self.subTest(source=sentence, line=line):
                    self._assert_capacity(sentence, line, 2, 1)
            with self.subTest(source=sentence, line="Gohome."):
                self.assertEqual([], self._duplicate_findings(
                    [_entry("Gohome.", f"C{i}") for i in range(2)], sentence))
        # A sentence end inside the narration belongs to the narration, not
        # to the spoken line, so the fused spelling counts the copy too.
        for inside in ('"Go," said Mr. Brown, "home."',
                       '"Go," she said. Then she turned, "home."'):
            for line in ("Gohome.", "Go home."):
                with self.subTest(source=inside, line=line):
                    self._assert_capacity(inside, line, 1, 1)
                    self._assert_capacity(inside, line, 2, 1)
        # `No, no!` is the one comma-interrupted line. Read as sentences, the
        # outer bodies would pair with it into two copies instead of one.
        chain = '"No!" he cried. "No," she said, "no!" he cried. "No."'
        for line in ("Nono.", "No no."):
            with self.subTest(source=chain, line=line):
                self._assert_capacity(chain, line, 2, 1)
        # A line that carries the sentence mark crosses it directly.
        self._assert_capacity(chain, "No! No.", 2, 2)
        self._assert_capacity(chain, "No! No.", 3, 2)

    def test_narration_that_starts_with_the_lines_next_word_is_still_skipped(self):
        """Reading the narration first never hides the interrupted copy (#2724).

        In `"Yes," I said, "I will."` the narration opens with `I`, the
        line's next word. The run reads `I` from the narration, as it reads
        any narration the line carries, and then fails at `said`. It must go
        back and skip the narration instead, or the copy is lost: alone, the
        line had no copy and any number of emissions passed; beside a second
        copy, two faithful lines were refused.
        """
        alone = '"Yes," I said, "I will."'
        for line in ("Yes I will.", "YesIwill.", "Yes​I​will.", "Yes-I-will."):
            with self.subTest(source=alone, line=line):
                self._assert_capacity(alone, line, 1, 1)
                self._assert_capacity(alone, line, 2, 1)
        for source, line in (
                ('"Yes, I will," she said. "Yes," I said, "I will."', "Yes I will."),
                ('"No," he said, "I do not." She ran. "No," I said, "I do not."',
                 "No, I do not."),
                ('"No," I said, "I do not." She ran. "No," he said, "I do not."',
                 "No, I do not.")):
            for spelling in (line, line.replace(" ", "").replace(",", "")):
                with self.subTest(source=source, line=spelling):
                    self._assert_capacity(source, spelling, 2, 2)
                    self._assert_capacity(source, spelling, 3, 2)
        # The second interruption of a twice-interrupted line is skipped
        # after the first was read back.
        twice = '"Yes," I said, "I," he said, "will."'
        self._assert_capacity(twice, "Yes I will.", 2, 1)
        # A read through the narration that spells the whole line but ends
        # outside a body is no copy either, so the skip is tried there too.
        self._assert_capacity('"Go," she said, "home," I said, "I."', "Go home I.", 2, 1)
        # When neither reading spells the line, there is no copy, and the
        # run tries the skip only once.
        self.assertEqual([], self._duplicate_findings(
            [_entry("Yes I will.", f"C{i}") for i in range(2)], '"Yes," I said, "you will."'))

    def test_an_interrupted_copy_may_start_or_end_inside_a_body(self):
        """An interrupted line is a copy from any word to any word (#2724).

        `"Well," he said, "so long. I have to go."` holds `Well, so long.`,
        as a whole quotation `"Well, so long. I have to go."` does. A line
        may also start inside its first body (`"Aye, well," he said, "so
        long."`), and the words around it need not end a sentence. Without
        this, a shorter line beside a longer interrupted one had one copy,
        so two faithful lines were refused. A copy still never starts or
        ends inside an invisible-split word.
        """
        first = '"Well," he said, "so long." She ran. '
        for second in ('"Well," he said, "so long. I have to go."',
                       '"Well," he said, "so long.\n\n"I have to go."',
                       '"Well," he said, "so long and good luck."',
                       '"Aye. Well," he said, "so long."',
                       '"Aye, well," he said, "so long, I say."'):
            source = first + second
            for line in ("Well, so long.", "Wellsolong.", "Well​so​long."):
                with self.subTest(source=source, line=line):
                    self._assert_capacity(source, line, 2, 2)
                    self._assert_capacity(source, line, 3, 2)
        for alone in ('"Well," he said, "so long. I have to go."',
                      '"Xx well," she said, "so long."'):
            with self.subTest(source=alone):
                self._assert_capacity(alone, "Wellsolong.", 1, 1)
                self._assert_capacity(alone, "Wellsolong.", 2, 1)
        # A copy claims only the words it spells, not its whole first and
        # last bodies, so the remaining "home go," ... "home." is a copy too.
        for line in ("Go home.", "Gohome."):
            with self.subTest(source="claimed span", line=line):
                self._assert_capacity('"Go," she said, "home go," he said, "home."', line, 2, 2)
        # A sentence inside the narration means the story moved on, maybe to
        # another speaker. Whole bodies across it are still one line; part
        # of a body is not, so this splice of two remarks hides no duplicate.
        for second, capacity in (
                ('"Very well," he said. They waited, when she cried, "So long, sir."', 1),
                ('"Very well," he said, and waited, "so long, sir."', 2),
                ('"Well," he said. They waited, when he cried, "so long."', 2)):
            for line in ("Well, so long.", "Wellsolong."):
                with self.subTest(source=second, line=line):
                    self._assert_capacity(first + second, line, 2, capacity)
        for second in ('"Well," he said, "so long‌er. Go."',
                       '"Ab‌well," he said, "so long."'):
            for line in ("Well, so long.", "Wellsolong."):
                with self.subTest(source=second, line=line):
                    self._assert_capacity(first + second, line, 2, 1)

    def test_narration_with_its_own_sentence_keeps_the_copy_whole(self):
        """Only the sentence inside the narration limits a copy to whole bodies (#2724).

        A copy across such narration may not start or end inside a body, on
        either side, and the limit holds for the rest of the run, through a
        later interruption and through a skip tried after reading narration.
        A mark that closes the first body or ends the narration is not inside
        it: there the spaced spelling still counts a copy that starts inside
        its first body, and the fused one follows the run's sentence rule.
        """
        first = '"Well," he said, "so long." She ran. '
        cases = (
            (first + '"Well," he said. They waited, when she cried, "so long, sir."',
             "Well, so long.", 1, 1),
            (first + '"Very well," he said. They waited, when she cried, "so long."',
             "Well, so long.", 1, 1),
            (first + '"Very well," Bob. They waited, "so long."', "Well, so long.", 1, 1),
            ('"Go home now!" he said. "Go," he said. They waited, when she cried, '
             '"home," and he added, "now, sir."', "Go home now.", 1, 1),
            ('"Go home, I will!" he said. "Go," he said. They waited, when she cried, '
             '"home," I said, "I will, sir."', "Go home, I will.", 1, 1),
            (first + '"Very well." he said, "so long."', "Well, so long.", 2, 1),
            (first + '"Very well," he said. "So long."', "Well, so long.", 2, 1),
        )
        for source, line, spaced, fused in cases:
            for spelling, capacity in ((line, spaced),
                                       (line.replace(" ", "").replace(",", ""), fused)):
                with self.subTest(source=source, line=spelling):
                    self._assert_capacity(source, spelling, 2, capacity)

    def _assert_exact_capacity(self, source, words, capacity):
        """`capacity` emissions pass and one more blocks, in all five spellings."""
        for separator in (" ", "", "-", "​", "‌"):
            line = separator.join([words[0].capitalize()] + words[1:]) + "."
            with self.subTest(source=source, line=line):
                self._assert_capacity(source, line, capacity, capacity)
                self._assert_capacity(source, line, capacity + 1, capacity)

    def test_a_single_quoted_interrupted_copy_is_counted(self):
        """Single-quoted speech has quotation bodies too (#2887).

        The gate read bodies only from the double-quote parser, so
        `'Go,' he said, 'home.'` was never a copy of `Go home.`. Beside a
        double-quoted copy the line was one copy short and two faithful lines
        blocked, and a source with only single-quoted copies let any number of
        emissions pass. Straight and curly marks are covered.
        """
        single = "'Go,' he said, 'home.'"
        for source, capacity in (
                ('"Go," she said, "home." She ran. ' + single, 2),
                ('"Go," she said, "home." She ran. ‘Go,’ he said, ‘home.’', 2),
                (single, 1),
                ("'Go,' she said, 'home.' She ran. " + single, 2)):
            self._assert_exact_capacity(source, ["go", "home"], capacity)

    def test_only_a_trusted_reply_resolves_an_interrupted_possessive(self):
        # The apostrophe in Smiths' could end the speech. The later closer
        # needs a reporting tag and a real reply. A quote glued to the next
        # word is parsed but cannot supply that evidence (#3093).
        line = "Please go to the Smiths' house."
        start = "“Please,” he said, 'go to the Smiths' house,' she said, "
        for reply, copies in (('"Wait."', 2), ('"Wait."x', 1), ('“Wait."', 1)):
            with self.subTest(reply=reply):
                source = start + reply + "\n\n" + line
                self._assert_capacity(source, line, copies, copies)
                self._assert_capacity(source, line, copies + 1, copies)

    def test_the_attribution_window_ends_at_the_reply_opener(self):
        # At 160 characters the opening mark still fits but the first
        # letter of the reply does not. One more space puts both outside.
        body = "Go to the Smiths' house"
        line = body + " now."
        for distance, copies in ((160, 2), (161, 1)):
            with self.subTest(distance=distance):
                tag = " she said,".ljust(distance - 1)
                source = f"'{body},'{tag}“now.”\n\n{line}"
                self._assert_capacity(source, line, copies, copies)
                self._assert_capacity(source, line, copies + 1, copies)

    def test_german_closer_keeps_the_start_of_an_interrupted_english_copy(self):
        # Reading the high mark after "here" as a second English opener
        # cuts off the first half of the interrupted line (#3093).
        line = "She said Stay here and then left quickly."
        source = f'“She said „Stay here“ and then left,” he said, “quickly.”\n\n{line}'
        self._assert_capacity(source, line, 2, 2)
        self._assert_capacity(source, line, 3, 2)

    def test_a_later_closer_and_tag_support_an_interrupted_copy(self):
        for start in ("Go to the Smiths' house", "The dogs’ bones are here",
                      "I was goin' home", "Visit St. James' school"):
            left, right = ("‘", "’") if "’" in start else ("'", "'")
            source = f'{left}{start},{right} she said, {left}now.{right} "{start} now," he said.'
            with self.subTest(start=start):
                self._assert_capacity(source, start + " now.", 2, 2)
                self._assert_capacity(source, start + " now.", 3, 2)
                self._assert_capacity(source.replace("she said,", "the heading,"), start + " now.", 2, 1)

    def test_interrupted_possessives_count_like_plain_speech_across_quote_styles(self):
        for body in ("Go home", "Go to the Smiths' house"):
            line = body + " now."
            for tail in (".' she said. 'Now.'", "!' she said, 'now.'",
                         ",' she said, ‘now.’", ",' she said, \"now.\""):
                source = f"'{body}{tail}" + f' "{body} now," he said.'
                with self.subTest(source=source):
                    self._assert_capacity(source, line, 2, 2)
                    self._assert_capacity(source, line, 3, 2)
        # A distant speech cannot supply the second half of the copy.
        start = "Go to the Smiths' house"
        gap = " She walked to the door and waited for the rain to stop." * 3
        source = f"'{start},' she said.{gap} 'now.' " + f'"{start} now," he said.'
        self._assert_capacity(source, start + " now.", 2, 1)
        # A double-quoted speech before the copy must not hide the reply's opener.
        source = (f"\"Hi,\" he said. '{start},' she said, 'now.'\n\n"
                  f"{start} now, she thought.")
        self._assert_capacity(source, start + " now.", 2, 2)
        self._assert_capacity(source, start + " now.", 3, 2)

    def test_an_apostrophe_never_bounds_a_single_quoted_body(self):
        """Apostrophes stay inside a single-quoted body (#2887).

        Single-quoted bodies come from the apostrophe-aware parser that the
        quote analysis uses (#2331). A contraction or an elision inside the
        speech (`don't`, `'tis`, `'em`) neither opens nor closes a body, so
        each interrupted copy counts. A mark with two readings, a plural
        possessive (`the Smiths'`) or a dropped g (`goin'`), leaves its span
        out, so the line stays narration as before and both whole copies
        count. Single quotes inside a double-quoted body stay part of that
        body, so `'go,' then 'home.'` there is not a second copy.
        """
        for source, words in (
                ("'I don't,' she said, 'know.' ", ["i", "dont", "know"]),
                ("''Tis late,' she said, 'go.' ", ["tis", "late", "go"]),
                ("'Get 'em,' she said, 'out.' ", ["get", "em", "out"]),
                ("'Go to the Smiths' house,' she said. ",
                 ["go", "to", "the", "smiths", "house"]),
                ("'I was goin' home,' she said. ", ["i", "was", "goin", "home"])):
            self._assert_exact_capacity(source * 2, words, 2)
        for source in ('"He said \'go,\' then \'home.\'" She ran. "Go home!" he said.',
                       '“He said ‘go,’ then ‘home.’” She ran. '
                       '“Go home!” he said.'):
            self._assert_exact_capacity(source, ["go", "home"], 1)

    def test_a_single_quoted_body_must_read_as_speech(self):
        """Only a span shaped like speech is a single-quoted body (#2887).

        Each source opens with a real interrupted copy, which counts. The
        second pair is not speech: it opens straight after a word (`read
        'Go,'`), or its curly opener is the elision in `‘Tis` or `‘Em`. Read
        as bodies, those pairs would make a second interrupted copy.
        """
        for source, words in (
                ("‘Go,’ he said, ‘home.’ The sign read ‘Go,’ the map read ‘home.’",
                 ["go", "home"]),
                ("'Go,' he said, 'home.' The sign read 'Go,' the map read 'home.'",
                 ["go", "home"]),
                ("‘‘Tis late,’ she said, ‘now.’ ‘Tis late,’ he said, ‘now.’",
                 ["tis", "late", "now"]),
                ("‘‘Em lads ran,’ she said, ‘home.’ ‘Em lads ran,’ he said, ‘home.’",
                 ["em", "lads", "ran", "home"])):
            self._assert_exact_capacity(source, words, 1)

    def test_a_single_quoted_body_keeps_the_double_quotes_it_holds(self):
        """Nested speech belongs to its outer body, in both directions (#2887).

        A single-quoted body that holds a double-quoted one is kept, so
        `‘Go,’ she said, ‘I read “home.” …’` is not a copy of `Go home.`.
        A single-quoted span that opens inside a double-quoted body is left
        to that body: the double-quoted `“Go, ‘home.”` is the copy, and the
        `'Go,'` and `'home.'` inside the last source are not a second one.
        A span that closes inside one is left out too: in
        `‘“run,’ he said—‘fast!’”` the single-quoted `‘“run,’` crosses the
        double-quoted body, and counting it made a second copy of the joined
        line (a public Gutenberg book has this shape).
        """
        source = "“Go,” she said, ‘“run,’ he said—‘fast!’”"
        line = "Go run,’ he said—‘fast!"
        self._assert_capacity(source, line, 1, 1)
        self._assert_capacity(source, line, 2, 1)
        for source, words, capacity in (
                ("‘Go,’ he said, ‘home.’ ‘Go,’ she said, ‘I read “home.” Then I left.’",
                 ["go", "home"], 1),
                ("‘Go,’ she said, ‘home “now” then.’", ["go", "home", "now", "then"], 1),
                ("‘Go,’ he said, ‘home.’ “Go, ‘home.” Now,’ she said.", ["go", "home"], 2),
                ('"Go home," he said. "I told her, \'Go,\' then he said, \'home.\'"',
                 ["go", "home"], 1),
                # The first body holds the double quote: the copy runs from it to
                # the next body at the same depth, not from the inner quote.
                ("‘Sign it “Pickwick,” then,’ said Sam; ‘it is a good name.’",
                 ["sign", "it", "pickwick", "then", "it", "is", "a", "good", "name"], 1)):
            self._assert_exact_capacity(source, words, capacity)
        # A single span that opens on a double's first character is not a body,
        # so it makes no copy of the fused line to count against.
        self.assertEqual([], self._duplicate_findings(
            [_entry("Gohomeshesaidnowgo.", f"C{i}") for i in range(2)],
            "“‘Go home,” she said, now.’ ‘Go home,’ he said."))

    def test_seam_duplicate_narration_excludes_source_excluded_quotes_symmetrically(self):
        """Role-specific seam checks exclude source-excluded quotes from narrator counts (#2558)."""
        from pass_quality import analyze_outer_quote_regions, validate_segment_quality

        # Exact issue repro remains clean through validate_segment_quality.
        exhibit_source = (
            "\u2018Yes\u2019 she said, holding up 'Exhibit \u201cA\u201d' to the "
            "jurors\u2019 faces. The staff put a second copy of the list on the "
            "notice board before going home."
        )
        exhibit_entries = [
            {"type": "SPOKEN", "text": "Yes"},
            {"type": "NARRATOR",
             "text": "she said, holding up 'Exhibit \u201cA\u201d' to the "
                     "jurors\u2019 faces. The staff put a second copy of the "
                     "list on the notice board before going home."},
        ]
        exhibit_report = validate_segment_quality(
            exhibit_source, exhibit_entries,
            quote_analysis=analyze_outer_quote_regions(exhibit_source))
        self.assertTrue(exhibit_report["passed"], exhibit_report["findings"])
        self.assertEqual([], find_seam_duplicate_narration(exhibit_source, exhibit_entries))

        # Reachable asymmetry on HEAD: source_narration_text strips "A" as a
        # SPOKEN region while the narrator row carries it verbatim.
        placard_source = (
            '"Yes," she said, pointing at the placard marked "A" beside the '
            "door. The staff put a second copy of the list on the notice board "
            "before going home."
        )
        placard_narration = (
            "she said, pointing at the placard marked beside the door. The "
            "staff put a second copy of the list on the notice board before "
            "going home."
        )
        placard_entries = [
            {"type": "SPOKEN", "text": "Yes,"},
            {"type": "NARRATOR",
             "text": 'she said, pointing at the placard marked "A" beside the '
                     "door. The staff put a second copy of the list on the "
                     "notice board before going home."},
        ]
        self.assertEqual([], find_seam_duplicate_narration(
            placard_source, placard_entries, role_specific=True,
            source_narration_text=placard_narration))
        placard_report = validate_segment_quality(
            placard_source, placard_entries,
            quote_analysis=analyze_outer_quote_regions(placard_source))
        self.assertNotIn("source_unsupported_duplicate",
                         {f["code"] for f in placard_report["findings"]})

        # Single-quoted nested double quote excluded from source narration.
        plan_source = (
            "\u2018Yes,\u2019 she said, reading 'Plan \u201cA\u201d' from the "
            "page. The staff put a second copy of the list on the notice board "
            "before going home."
        )
        plan_entries = [
            {"type": "SPOKEN", "text": "Yes,"},
            {"type": "NARRATOR",
             "text": "she said, reading 'Plan \u201cA\u201d' from the page. "
                     "The staff put a second copy of the list on the notice "
                     "board before going home."},
        ]
        plan_report = validate_segment_quality(
            plan_source, plan_entries,
            quote_analysis=analyze_outer_quote_regions(plan_source))
        self.assertNotIn("source_unsupported_duplicate",
                         {f["code"] for f in plan_report["findings"]})

        # Genuine repeats still block: repeated quoted term in narration,
        # duplicated in both SPOKEN and NARRATOR, or repeated narration article.
        for label, bad_entries in (
            ("repeated_quoted_term", [
                {"type": "SPOKEN", "text": "Yes,"},
                {"type": "NARRATOR",
                 "text": 'she said, pointing at the placard marked "A" "A" '
                         "beside the door. The staff put a second copy of the "
                         "list on the notice board before going home."},
            ]),
            ("spoken_plus_narrator_copy", [
                {"type": "SPOKEN", "text": "Yes,"},
                {"type": "SPOKEN", "text": "A"},
                {"type": "NARRATOR",
                 "text": 'she said, pointing at the placard marked "A" beside '
                         "the door. The staff put a second copy of the list on "
                         "the notice board before going home."},
            ]),
            ("repeated_narration_article", [
                {"type": "SPOKEN", "text": "Yes,"},
                {"type": "NARRATOR",
                 "text": 'she said, pointing at the placard marked "A" beside '
                         "the door. The staff put a a second copy of the list "
                         "on the notice board before going home."},
            ]),
        ):
            with self.subTest(case=label):
                findings = find_seam_duplicate_narration(
                    placard_source, bad_entries, role_specific=True,
                    source_narration_text=placard_narration)
                self.assertEqual(1, len(findings))
                self.assertEqual("seam_duplicate_narration", findings[0]["code"])
                self.assertEqual("a", findings[0]["details"]["phrase"])
                self.assertEqual(1, findings[0]["details"]["source_occurrences"])
                self.assertEqual(2, findings[0]["details"]["output_occurrences"])

        # Quotes kept inside source_narration_text (lexical quotes in NARRATOR)
        # must NOT be stripped from narrator rows under role_specific=True.
        lexical_source = (
            'They called him the \u201cSilver Knight\u201d. '
            'He waited there quietly. A child whispered, "Go now."'
        )
        lexical_narration = (
            'They called him the \u201cSilver Knight\u201d. '
            'He waited there quietly. A child whispered,'
        )
        lexical_dup = find_seam_duplicate_narration(
            lexical_source, [
                {"type": "NARRATOR",
                 "text": "They called him the \u201cSilver Knight\u201d."},
                {"type": "NARRATOR",
                 "text": "Silver Knight. He waited there quietly. A child whispered,"},
                {"type": "SPOKEN", "text": "Go now."},
            ], role_specific=True, source_narration_text=lexical_narration)
        self.assertEqual(1, len(lexical_dup))
        self.assertEqual("silver knight", lexical_dup[0]["details"]["phrase"])
        self.assertEqual(1, lexical_dup[0]["details"]["source_occurrences"])
        self.assertEqual(2, lexical_dup[0]["details"]["output_occurrences"])

        # A default-argument call has no source narration text, so it strips
        # nothing and still counts the quoted term a narrator row repeats.
        default_dup = find_seam_duplicate_narration(lexical_source, [
            {"type": "NARRATOR",
             "text": "They called him the \u201cSilver Knight\u201d."},
            {"type": "NARRATOR",
             "text": "Silver Knight. He waited there quietly. A child whispered,"},
            {"type": "SPOKEN", "text": "Go now."},
        ])
        self.assertEqual(1, len(default_dup))
        self.assertEqual("silver knight", default_dup[0]["details"]["phrase"])
        self.assertEqual(2, default_dup[0]["details"]["output_occurrences"])

        # Permissive path (role_specific=False) keeps whole-source/whole-output counts.
        self.assertEqual([], find_seam_duplicate_narration(
            placard_source, placard_entries, role_specific=False,
            source_narration_text=placard_narration))
        permissive_dup = find_seam_duplicate_narration(
            placard_source, [
                {"type": "SPOKEN", "text": "Yes,"},
                {"type": "NARRATOR",
                 "text": 'she said, pointing at the placard marked "A" "A" '
                         "beside the door. The staff put a second copy of the "
                         "list on the notice board before going home."},
            ], role_specific=False, source_narration_text=placard_narration)
        self.assertEqual(1, len(permissive_dup))
        self.assertEqual(2, permissive_dup[0]["details"]["source_occurrences"])
        self.assertEqual(3, permissive_dup[0]["details"]["output_occurrences"])

    def test_spelling_key_treats_every_invisible_format_character_alike(self):
        """ONE normalizer for the key and copy claiming covers every Cf character (#2462)."""
        base = _boundary_insensitive_key("And then")
        for character in ("\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\u00ad"):
            self.assertEqual(base, _boundary_insensitive_key("And" + character + "then"))

    def test_the_boundary_counter_reads_every_listed_format_character_alike(self):
        """The counter's documented Cf list holds in the phrase and the source (#2486)."""
        for character in ("\u200b", "\u200c", "\u200d", "\u2060", "\ufeff", "\u00ad"):
            with self.subTest(character=hex(ord(character))):
                count = get_boundary_insensitive_counter(
                    "She said go%shome and left. Then gohome again. Then go home." % character)
                for phrase in ("go home", "gohome", "go%shome" % character):
                    self.assertEqual(3, count(phrase))

    def test_spelling_variant_of_a_different_line_is_not_summed(self):
        """Variants belonging to distinct lines must never be summed together (#2353)."""
        # Different line content ("Go home" vs "Go home now" / "Come home").
        source = '"Go home," she said. "Go home now," he said. "Come home," she added.'
        entries = [_entry("Gohome.", "C0"), _entry("Go homenow.", "C1"),
                   _entry("Comehome.", "C2")]
        self.assertEqual([], self._duplicate_findings(entries, source))

        # Punctuated separate line ("Go, home," beside "Gohome,"): the comma
        # keeps "Go, home," a distinct source copy rather than sharing one
        # capacity of 1 with "Gohome,".
        punctuated_source = '"Go, home," she said. "Gohome," he said.'
        punctuated_entries = [_entry("Go, home.", "C0"), _entry("Gohome.", "C1"),
                              _entry("she said."), _entry("he said.")]
        self.assertEqual([], self._duplicate_findings(punctuated_entries, punctuated_source))

        # Two punctuated copies are two source copies, so two emissions of any
        # fusable spelling fit their union capacity and stay clean.
        comma_two = '"Go, home," she said. "Go, home," he said.'
        self.assertEqual([], self._duplicate_findings(
            [_entry("Go, home.", "C0"), _entry("Gohome.", "C1")], comma_two))

        # Overlapping carrier tokens ("ab a ba" beside "ab a" and "a ba"):
        # one carrier must not be double-counted across both spellings.
        overlap_source = '"ab a ba." "ab a." "a ba."'
        overlap_entries = [_entry("ab a ba."), _entry("ab a.", "C0"), _entry("a ba.", "C1")]
        self.assertEqual([], self._duplicate_findings(overlap_entries, overlap_source))

    def test_one_punctuated_source_copy_emitted_in_two_spellings_blocks(self):
        """The #2353 summing also reaches a line with internal punctuation.

        The boundary matcher refuses to fuse across a comma, so this line used
        to fall back to per-needle checks and miss the duplicate. The primary-key
        union gives the punctuated copy capacity 1, which the two spellings share.
        """
        source = '"Go, home," she said.'
        findings = self._duplicate_findings(
            [_entry("Go, home.", "C0"), _entry("Gohome.", "C1")], source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

        # A third emission of either spelling exceeds the one copy.
        extra = [_entry("Go, home.", "C0"),
                 _entry("Gohome.", "C1"),
                 _entry("Go, home.", "C2")]
        third = self._duplicate_findings(extra, source)
        self.assertEqual(1, len(third))
        self.assertEqual("blocking", third[0]["severity"])
        self.assertEqual(3, third[0]["details"]["all_text_occurrences"])

    def test_zero_capacity_group_keeps_single_needle_checks(self):
        """A group with no shared source capacity still gets per-needle checks.

        The source writes the digits "20 minutes" once, so neither "Twenty
        minutes" nor "Twentyminutes" is a primary-key or spelling-independent
        copy. The fallback must still check each needle: the spelled-number
        capacity lets two emissions of one spelling block. One emission of each
        spelling stays clean.
        """
        source = '"20 minutes," she said.'
        clean = [_entry("Twenty minutes.", "C0"), _entry("Twentyminutes.", "C1")]
        self.assertEqual([], self._duplicate_findings(clean, source))

        repeated = clean + [_entry("Twenty minutes.", "C2")]
        findings = self._duplicate_findings(repeated, source)
        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

    def test_two_characters_saying_the_same_short_line_twice_stays_clean(self):
        """Two legitimate speakers repeating a short line twice do not false-block (#2353)."""
        cases = (
            ("same_spelling", '"No," she said. "No," he said.',
             [_entry("No.", "MARTA"), _entry("No.", "PORTER")]),
            ("short_two_word_two_spellings", '"Oh no," she said. "Oh no," he said.',
             [_entry("Oh no.", "MARTA"), _entry("Ohno.", "PORTER")]),
            ("mixed_source_spellings", '"Go\u200bhome," she said. "Go home," he said.',
             [_entry("Gohome.", "MARTA"), _entry("Go home.", "PORTER")]),
        )
        for label, source, entries in cases:
            with self.subTest(case=label):
                self.assertEqual([], self._duplicate_findings(entries, source))

    def test_an_okay_rewrite_beside_ok_still_blocks(self):
        # NIT kept (already under Limits): "OK" and "Okay" are different words,
        # not typography. The source carries each once; two OK entries exceed
        # the one OK copy and block, because the model may not rewrite the
        # Okay copy (same class as cannot/can't and Saint/St.).
        source = '"OK," she said. "Okay," he said.'
        entries = [_entry("OK", "C0"), _entry("OK", "C1")]

        finding = self._duplicate_findings(entries, source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])

    def test_the_zwsp_sweep_stays_clean_and_catches_each_injection(self):
        # Deterministic form of the ZWSP sweep: every language, both source
        # forms (boundary-bearing and spaced), and every model spelling are
        # checked without random sampling. Faithful once is clean; injected
        # twice in any spelling blocks.
        families = (
            ("en", "Go\u200bhome", "The rain fell all night and the road was quiet.",
             ("Go home", "Gohome", "Go\u200bhome")),
            ("th", "สวัสดี\u200bครับ", "ฝนตกทั้งคืนถนนเงียบงับ",
             ("สวัสดี ครับ", "สวัสดีครับ", "สวัสดี\u200bครับ")),
            ("ja", "東京\u200bタワー", "夜の間に雨が降り続き道は静かだった。",
             ("東京 タワー", "東京タワー", "東京\u200bタワー")),
            ("zh", "北\u200b京", "雨下了一整夜，路上很安静。",
             ("北 京", "北京", "北\u200b京")),
        )
        for language, line, filler, spellings in families:
            for source_line in (line, line.replace("\u200b", " ")):
                for spelling in spellings:
                    source = filler + ' "' + source_line + '," she said. ' + filler
                    with self.subTest(language=language, source=source_line,
                                      spelling=spelling):
                        self.assertEqual([], self._duplicate_findings(
                            [_entry(spelling + ".", "MARTA")], source))
                        finding = self._duplicate_findings(
                            [_entry(spelling + ".", "MARTA"),
                             _entry(spelling + ".", "PORTER")], source)[0]
                        self.assertEqual("blocking", finding["severity"])
                        self.assertEqual(1, finding["details"]["source_occurrences"])

    def test_a_zwnj_source_and_a_plain_output_share_one_capacity(self):
        # #2316 keeps ZWNJ lexical in the primary key: the ZWNJ spelling is a
        # word of its own. For capacity it is an optional separator, so the
        # plain spelling is the same line and a second copy blocks (#2293).
        plain, with_zwnj = "میروم", "می\u200cروم"
        source = "The rain fell. " + with_zwnj + " and the road was quiet."

        self.assertEqual([], self._duplicate_findings([_entry(plain, "MARTA")], source))
        finding = self._duplicate_findings(
            [_entry(plain, "MARTA"), _entry(plain, "PORTER")], source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])

    def test_a_plain_source_and_a_zwnj_output_share_one_capacity(self):
        # The reverse spelling: the source is plain and the model writes the
        # ZWNJ form. One source copy, so one emitted copy is clean and two block.
        plain, with_zwnj = "میروم", "می\u200cروم"
        source = "The rain fell. " + plain + " and the road was quiet."

        self.assertEqual([], self._duplicate_findings([_entry(with_zwnj, "MARTA")], source))
        finding = self._duplicate_findings(
            [_entry(with_zwnj, "MARTA"), _entry(with_zwnj, "PORTER")], source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])

    def test_each_zwnj_spelling_in_the_source_is_one_copy_of_the_same_line(self):
        # A source carrying both spellings holds two copies of one line. Plain,
        # ZWNJ, and spaced forms all get capacity two (without double-counting
        # the fused tokens in split support), so two emitted copies are
        # faithful and a third copy blocks in every spelling.
        plain, with_zwnj = "میروم", "می\u200cروم"
        source = plain + " " + with_zwnj
        for line in (plain, with_zwnj, "می روم"):
            with self.subTest(line=line):
                faithful = [_entry(line, "MARTA"), _entry(line, "PORTER")]
                self.assertEqual([], self._duplicate_findings(faithful, source))
                finding = self._duplicate_findings(
                    faithful + [_entry(line, "ANNA")], source)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(2, finding["details"]["source_occurrences"])
                self.assertEqual(0, finding["details"]["unemitted_source_split_support"])

    def test_zwnj_after_space_or_zwsp_is_fusable(self):
        # A leading ZWNJ after a space or U+200B sits in the gap between the
        # two tokens rather than trailing the first token; it is still an
        # optional separator and must fuse. A line ending is a soft wrap too
        # (#2293), so it fuses; punctuation and a paragraph break still
        # separate lines.
        for label, source in (
                ("space_then_zwnj", "Hello. می \u200cروم world."),
                ("zwsp_then_zwnj", "Hello. می\u200b\u200cروم world."),
                ("newline_then_zwnj", "Hello. می\n\u200cروم world.")):
            with self.subTest(case=label):
                self.assertEqual([], self._duplicate_findings(
                    [_entry("میروم", "MARTA")], source))
                finding = self._duplicate_findings(
                    [_entry("میروم", "MARTA"), _entry("میروم", "PORTER")], source)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])
                self.assertEqual(2, finding["details"]["all_text_occurrences"])

        for label, source in (
                ("punctuation_then_zwnj", "Hello. می.\u200cروم world."),
                ("blank_line_then_zwnj", "Hello. می\n\n\u200cروم world."),
                ("paragraph_separator_then_zwnj", "Hello. می\u2029\u200cروم world.")):
            with self.subTest(negative=label):
                self.assertEqual([], self._duplicate_findings(
                    [_entry("میروم", "MARTA"), _entry("میروم", "PORTER")], source))

    def test_a_zero_width_joiner_is_deleted_for_devanagari_conjuncts(self):
        # ZWJ is a glyph-joining hint: "क्\u200dष" and "क्ष" are the same
        # conjunct, so a source carrying both spellings holds two copies.
        plain, with_zwj = "क्ष", "क्\u200dष"
        source = plain + " " + with_zwj
        faithful = [_entry(plain, "MARTA"), _entry(plain, "PORTER")]

        self.assertEqual([], self._duplicate_findings(faithful, source))
        finding = self._duplicate_findings(faithful + [_entry(plain, "ANNA")], source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(2, finding["details"]["source_occurrences"])

    def test_audit_coverage_uses_the_duplicate_key_for_a_joined_word(self):
        # A ZWJ is deleted by the comparison key, so "Go\u200dhome" is one word
        # for capacity. Coverage must use the same key: the old inline fused
        # view stripped only U+200B, split the ZWJ into a second token, and
        # reported low coverage for a faithful single copy.
        source = '"Go\u200dhome\u200b," she said.'
        entries = [_entry("Gohome.", "MARTA"), _entry("she said.")]

        report = audit_script(entries, source)
        self.assertNotIn("low_source_word_coverage",
                         {finding["code"] for finding in report["findings"]})

    def test_source_spans_stay_indexed_to_the_primary_key(self):
        # The fused source key wins capacity, but its offsets index a different
        # string. Reported spans must stay indexed to the primary key, so a
        # needle absent from the primary key has none.
        source = '"Go\u200bhome," she said.'
        entries = [_entry("Gohome.", "MARTA"), _entry("she said."),
                   _entry("Gohome.", "PORTER")]
        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual([], finding["details"]["source_word_normalized_spans"])
        self.assertTrue(finding["details"]["source_spans_truncated"])

    def test_a_superscript_numeral_behaves_like_a_literal_one(self):
        # NFKC folds "x\u00b2" to "x2", so a superscript is a source numeral
        # exactly as a literal "x2" is. The digit rule therefore downgrades a
        # spelled-number repeat to manual_review instead of proving the extra
        # "Two" unrelated to it. Kept deliberately rather than narrowing the
        # rule to guess a numeral's written form: a literal "x2" already
        # behaves this way, and the two must not disagree. Emitting the numeral
        # removes the doubt and the repeat blocks.
        entries = [_entry("Two.", "MARTA"), _entry("x squared"),
                   _entry("Two.", "PORTER")]
        for numeral in ("x\u00b2", "x2"):
            with self.subTest(numeral=numeral):
                finding = self._duplicate_findings(
                    entries, '"Two." he said. "%s"' % numeral)[0]
                self.assertEqual("manual_review", finding["severity"])
                self.assertTrue(finding["details"]["rendering_capacity_unknown"])

        emitted = [_entry("Two.", "MARTA"), _entry("x\u00b2"),
                   _entry("Two.", "PORTER")]
        self.assertEqual("blocking", self._duplicate_findings(
            emitted, '"Two." he said. "x\u00b2"')[0]["severity"])

    def test_unsegmented_reduplication_downgrades_to_manual_review(self):
        # The fused source token is split into adjacent entries, which is what
        # the run rule credits; the old fixture was non-adjacent because the
        # whole-count rule ignored adjacency.
        source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                  + " \u300c\u306f\u3044\u300d\u3068\u5f7c\u306f\u8a00\u3063\u305f\u3002"
                  + " \u300c\u306f\u3044\u306f\u3044\u300d\u3068\u5f7c\u5973\u306f\u7b54\u3048\u305f\u3002")
        findings = self._duplicate_findings(self._adjacent_entries("\u306f\u3044"), source)

        self.assertEqual(1, len(findings))
        self.assertEqual("manual_review", findings[0]["severity"])
        self.assertFalse(findings[0]["details"]["rendering_capacity_unknown"])
        self.assertEqual(2, findings[0]["details"]["unemitted_source_split_support"])

    def test_unsegmented_phrase_inside_a_larger_entry_still_blocks(self):
        source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                  + " \u300c\u306f\u3044\u300d\u3068\u5f7c\u306f\u8a00\u3063\u305f\u3002"
                  + " \u306f\u3044\u306f\u3044")
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER[:60]]
                   + [_entry("\u306f\u3044\u3001\u305d\u3046\u3067\u3059", "MARTA")]
                   + [_entry(word) for word in _SEPARATE_DUPLICATE_FILLER[60:]]
                   + [_entry("\u306f\u3044", "PORTER"), _entry("\u306f\u3044", "ANNA")])
        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])

    def test_latin_phrase_is_not_counted_inside_longer_words(self):
        source = " ".join(_SEPARATE_DUPLICATE_FILLER) + ' "no" she said. I know.'
        findings = self._duplicate_findings(self._entries("no"), source)

        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])

    def test_a_longer_word_that_is_not_an_exact_repetition_still_blocks(self):
        cases = (
            ("\u306f\u3044", "\u306f\u3044\u3051\u3044"),
            ("\u306f\u3044", "\u306f\u3044\u306f\u3044\u3051\u3044"),
            ("\u30cf\u30a4", "\u30cf\u30a4\u30ad\u30f3\u30b0"),
            ("\u6771\u4eac", "\u6771\u4eac\u90fd"),
            ("\u3042\u308a\u304c\u3068\u3046", "\u3042\u308a\u304c\u3068\u3046\u3054\u3056\u3044\u307e\u3059"),
            ("\ub124", "\ub124\uac00"),
        )
        for needle, word in cases:
            with self.subTest(needle=needle, word=word):
                source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                          + ' "%s" she asked. %s' % (needle, word))
                findings = self._duplicate_findings(self._entries(needle), source)

                self.assertEqual(1, len(findings))
                self.assertEqual("blocking", findings[0]["severity"])

    def test_halfwidth_glued_repetition_downgrades_to_manual_review(self):
        source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                  + " \u300c\uff8a\uff72\u300d\u3068\u8a00\u3063\u305f\u3002 \uff8a\uff72\uff8a\uff72")
        findings = self._duplicate_findings(self._adjacent_entries("\uff8a\uff72"), source)

        self.assertEqual(1, len(findings))
        self.assertEqual("manual_review", findings[0]["severity"])

    def test_latin_glued_repetition_downgrades_to_manual_review(self):
        source = " ".join(_SEPARATE_DUPLICATE_FILLER) + ' "ha" she said. haha'
        findings = self._duplicate_findings(self._adjacent_entries("ha"), source)

        self.assertEqual(1, len(findings))
        self.assertEqual("manual_review", findings[0]["severity"])

    def test_thai_joined_repetition_does_not_block_a_faithful_split(self):
        source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                  + " \u0e40\u0e02\u0e32\u0e1e\u0e39\u0e14\u0e43\u0e0a\u0e48"
                  + " \u0e43\u0e0a\u0e48\u0e43\u0e0a\u0e48")
        findings = self._duplicate_findings(self._entries("\u0e43\u0e0a\u0e48"), source)

        self.assertFalse([finding for finding in findings
                          if finding["severity"] == "blocking"])

    def test_thai_mark_shifted_run_alone_abstains(self):
        source = " ".join(_SEPARATE_DUPLICATE_FILLER) + " \u0e2e\u0e48\u0e32\u0e2e\u0e48\u0e32"
        findings = self._duplicate_findings(self._entries("\u0e2e\u0e48\u0e32"), source)

        self.assertEqual([], findings)

    def test_a_glued_repetition_covers_exactly_its_own_entries(self):
        source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                  + " \u300c\u306f\u3044\u300d\u3068\u8a00\u3063\u305f\u3002 \u306f\u3044\u306f\u3044")
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER]
                   + [_entry("\u306f\u3044", speaker)
                      for speaker in ("MARTA", "PORTER", "ANNA")])
        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("manual_review", findings[0]["severity"])

    def test_each_glued_repetition_covers_its_own_entries(self):
        source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                  + " \u300c\u306f\u3044\u300d\u3068\u8a00\u3063\u305f\u3002"
                  + " \u306f\u3044\u306f\u3044 \u306f\u3044\u306f\u3044")
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER]
                   + [_entry("\u306f\u3044", "C%d" % k) for k in range(5)])
        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("manual_review", findings[0]["severity"])

    def test_a_three_copy_run_covers_the_extra_entries(self):
        source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                  + " \u300c\u306f\u3044\u300d\u3068\u8a00\u3063\u305f\u3002"
                  + " \u306f\u3044\u306f\u3044\u306f\u3044")
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER]
                   + [_entry("\u306f\u3044", "C%d" % k) for k in range(4)])
        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("manual_review", findings[0]["severity"])

    def test_a_glued_repetition_and_an_extra_copy_still_block(self):
        source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                  + " \u300c\u306f\u3044\u300d\u3068\u8a00\u3063\u305f\u3002 \u306f\u3044\u306f\u3044")
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER]
                   + [_entry("\u306f\u3044", "C%d" % k) for k in range(4)])
        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])

    def test_a_decomposed_repetition_token_explains_the_split(self):
        source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                  + ' "\u304c" she asked. ' + "\u304b\u3099" * 2)
        findings = self._duplicate_findings(self._adjacent_entries("\u304c"), source)

        self.assertEqual(1, len(findings))
        self.assertEqual("manual_review", findings[0]["severity"])

    def test_a_known_expansion_and_a_glued_repetition_both_cover_entries(self):
        source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                  + ' "and" she asked. & andand')
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER]
                   + [_entry("and", "C%d" % k) for k in range(4)])
        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("manual_review", findings[0]["severity"])

    def test_a_fused_source_word_split_faithfully_is_manual_review(self):
        source = "\u5f7c\u306f\u306f\u3044\u3001\u306f\u3044\u3002"
        entries = [_entry("\u5f7c\u306f"), _entry("\u306f\u3044", "MARTA"),
                   _entry("\u306f\u3044", "PORTER"), _entry("\u3002")]
        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("manual_review", findings[0]["severity"])
        self.assertFalse(findings[0]["details"]["rendering_capacity_unknown"])
        self.assertEqual(1, findings[0]["details"]["unemitted_source_split_support"])

    def test_a_fused_thai_source_word_split_faithfully_is_manual_review(self):
        source = "\u0e40\u0e02\u0e32\u0e1e\u0e39\u0e14\u0e27\u0e48\u0e32\u0e43\u0e0a\u0e48 \u0e43\u0e0a\u0e48"
        entries = [_entry("\u0e40\u0e02\u0e32\u0e1e\u0e39\u0e14\u0e27\u0e48\u0e32"),
                   _entry("\u0e43\u0e0a\u0e48", "MARTA"),
                   _entry("\u0e43\u0e0a\u0e48", "PORTER")]
        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("manual_review", findings[0]["severity"])

    def test_a_fused_thai_word_with_a_dropped_remainder_still_blocks(self):
        source = "\u0e01\u0e32\u0e02\u0e32\u0e27 \u0e01\u0e32"
        entries = [_entry("\u0e01\u0e32", "MARTA"),
                   _entry("\u0e01\u0e32", "PORTER")]
        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])

    def test_a_run_emitted_whole_does_not_excuse_an_extra_copy(self):
        source = "\u306f\u3044 \u306f\u3044\u306f\u3044"
        entries = [_entry("\u306f\u3044", "MARTA"), _entry("\u306f\u3044", "PORTER"),
                   _entry("\u306f\u3044\u306f\u3044", "ANNA")]
        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])

    def test_a_latin_run_emitted_whole_does_not_excuse_an_extra_copy(self):
        source = "ha haha"
        entries = [_entry("ha", "MARTA"), _entry("ha", "PORTER"),
                   _entry("haha", "ANNA")]
        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])

    def test_a_dropped_word_explains_a_split_only_when_its_remainder_was_emitted(self):
        source = "\u6771\u4eac \u6771\u4eac\u90fd"
        split = [_entry("\u6771\u4eac", "MARTA"), _entry("\u6771\u4eac", "PORTER"),
                 _entry("\u90fd", "ANNA")]
        dropped = [_entry("\u6771\u4eac", "MARTA"), _entry("\u6771\u4eac", "PORTER")]

        findings = self._duplicate_findings(split, source)
        self.assertEqual(1, len(findings))
        self.assertEqual("manual_review", findings[0]["severity"])
        self.assertEqual("blocking", self._duplicate_findings(dropped, source)[0]["severity"])

    def test_a_dropped_word_elsewhere_does_not_excuse_a_real_duplicate(self):
        source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                  + " he found nothing there and the thing was gone . No .")
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER]
                   + [_entry("he found there and the thing was gone"),
                      _entry("No.", "MARTA"), _entry("No.", "PORTER")])
        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(0, finding["details"]["unemitted_source_split_support"])

    def test_a_remainder_emitted_elsewhere_does_not_excuse_a_real_duplicate(self):
        source = (" ".join(_SEPARATE_DUPLICATE_FILLER)
                  + " he went somit home with mit the dog . So .")
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER]
                   + [_entry("he went home with mit the dog"),
                      _entry("So.", "MARTA"), _entry("So.", "PORTER")])
        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(0, finding["details"]["unemitted_source_split_support"])

    def test_a_remainder_inside_a_longer_output_word_does_not_count(self):
        source = " ".join(_SEPARATE_DUPLICATE_FILLER) + " nothing . No ."
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER]
                   + [_entry("something"), _entry("No.", "MARTA"),
                      _entry("No.", "PORTER")])
        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("blocking", finding["severity"])

    def test_a_fused_needle_run_still_completes_a_remainder_split(self):
        # The unspent "somit" is split as consecutive "so", "mit"; "mitmit" is
        # emitted whole. The old fixture placed the split beside the fused run,
        # which only the key*k expansion could credit.
        source = "mit somit mitmit"
        entries = [_entry("mit", "MARTA"), _entry("so"), _entry("mit", "PORTER"),
                   _entry("mitmit")]
        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("manual_review", finding["severity"])
        self.assertEqual(1, finding["details"]["unemitted_source_split_support"])

    def test_a_fused_word_split_at_a_different_offset_is_manual_review(self):
        source = ('Am Bahnhof wartete Marta . "ja ja" sagte er . Achjajaso .')
        entries = [_entry("Am Bahnhof wartete Marta ."), _entry("ja ja", "MARTA"),
                   _entry("Ach"), _entry("ja ja", "PORTER"), _entry("so")]
        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("manual_review", finding["severity"])
        self.assertEqual(1, finding["details"]["unemitted_source_split_support"])

        extra = entries + [_entry("ja ja", "ANNA")]
        self.assertEqual("blocking", self._duplicate_findings(extra, source)[0]["severity"])

    def test_a_run_may_cross_an_entry_boundary(self):
        source = "a ab"
        entries = [_entry("a", "MARTA"), _entry("a", "PORTER"), _entry("b", "ANNA")]
        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("manual_review", finding["severity"])
        self.assertEqual(1, finding["details"]["unemitted_source_split_support"])

    def test_a_scattered_remainder_does_not_excuse_a_duplicate(self):
        source = ('Am Bahnhof wartete Marta . "ja ja" sagte er . Achjajaso .')
        entries = [_entry("Ach"), _entry("Am Bahnhof wartete Marta ."),
                   _entry("ja ja", "MARTA"), _entry("so"), _entry("ja ja", "PORTER")]
        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(0, finding["details"]["unemitted_source_split_support"])

    def test_two_fused_words_split_in_either_source_order_are_both_credited(self):
        for source in ("damit somit mit", "mit somit damit"):
            with self.subTest(source=source):
                entries = [_entry("da"), _entry("mit", "MARTA"),
                           _entry("so"), _entry("mit", "PORTER")]
                finding = self._duplicate_findings(entries, source)[0]

                self.assertEqual("manual_review", finding["severity"])
                self.assertEqual(2, finding["details"]["unemitted_source_split_support"])

    def test_a_fused_only_source_with_no_whole_copy_reports_nothing(self):
        # capacity is 0, and reporting the excess would need every sub-word
        # needle to be scored, which adds review noise on faithful scripts.
        source = "jaja"
        entries = [_entry("ja", "C%d" % k) for k in range(5)]

        self.assertEqual([], self._duplicate_findings(entries, source))

    def test_a_run_must_end_on_a_word_boundary(self):
        # "ab" is unspent, but the second "a" is followed by "bcd", so the run
        # would stop inside that word; it must not be credited.
        source = "a ab"
        entries = [_entry("a", "MARTA"), _entry("a", "PORTER"), _entry("bcd", "ANNA")]
        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(0, finding["details"]["unemitted_source_split_support"])

    def test_competing_runs_are_chosen_to_avoid_a_false_block(self):
        # "zq" covers the first "q" only, while "qq" can cover a later pair.
        # Taking "qq" first exhausts it and leaves the last copy unexplained;
        # preferring the run that starts earlier finds all three.
        source = "q zq qq"
        entries = [_entry("z"), _entry("q", "C1"), _entry("q", "C2"),
                   _entry("q", "C3"), _entry("q", "C4")]
        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("manual_review", finding["severity"])
        self.assertEqual(3, finding["details"]["unemitted_source_split_support"])

    def test_two_unspent_splits_do_not_credit_the_same_output_words(self):
        source = " ".join(_SEPARATE_DUPLICATE_FILLER) + " so sox xso"
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER]
                   + [_entry("so", "MARTA"), _entry("x"), _entry("so", "PORTER"),
                      _entry("so", "ANNA")])
        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["unemitted_source_split_support"])

    def test_the_fused_run_pass_stops_once_every_emission_has_a_copy(self):
        """More copies cannot add a finding, so they are not checked (#2715).

        Every copy of `Go home now, sir` reaches `Gohome now sir.` only through
        the fused-run pass, which checked each run's quotation boundaries in
        turn. With thousands of copies that was quadratic in the source.
        """
        source = " ".join('"Go home now, sir," she said. The wind blew %d.' % index
                          for index in range(200))
        entries = [_entry("Gohome now sir.", f"C{index}") for index in range(3)]
        with patch("zenith_contained_duplicates._claim_crosses_source_boundary",
                   wraps=_claim_crosses_source_boundary) as boundary:
            self.assertEqual([], self._duplicate_findings(entries, source))
        self.assertLessEqual(boundary.call_count, 3)
        # The pass still counts every copy a finding needs.
        two_copies = '"Go home now, sir," she said. "Go home now, sir," he said.'
        finding, = self._duplicate_findings(entries, two_copies)
        self.assertEqual(2, finding["details"]["source_occurrences"])
        self.assertEqual(3, finding["details"]["all_text_occurrences"])

    def test_fragment_runs_skip_the_bodies_before_them(self):
        """Thousands of fragment runs do not rescan every body (#2715).

        Each `"Go!" "home now, sir."` copy reaches `Gohome now sir.` only as a
        run of adjacent fragments, which the fused pass rejects and the
        fallback credits. Each check read every body from the first, and the
        fallback checked every run, so the cost was quadratic in the source.
        Each check now starts at the first body that ends after the run's
        start, and the fallback stops once every emission has a copy.
        """
        copies = 200
        source = " ".join('"Go!" "home now, sir." The wind blew %d.' % index
                          for index in range(copies))
        entries = [_entry("Gohome now sir.", f"C{index}") for index in range(3)]
        with patch("zenith_contained_duplicates._claim_crosses_source_boundary",
                   wraps=_claim_crosses_source_boundary) as boundary:
            self.assertEqual([], self._duplicate_findings(entries, source))
        # One check per run in the fused pass, then at most one per emission.
        self.assertLessEqual(boundary.call_count, copies + 3)
        firsts = [call.kwargs["first"] for call in boundary.call_args_list]
        # Two bodies per copy, so the run at copy k skips the 2k bodies of the
        # copies before it, and no body that reaches the run is skipped.
        self.assertEqual(2 * (copies - 1), max(firsts))
        # Back to back, each run starts where the previous body ends, and that
        # body is skipped too.
        back_to_back = " ".join('"Go!" "home now, sir."' for _index in range(copies))
        with patch("zenith_contained_duplicates._claim_crosses_source_boundary",
                   wraps=_claim_crosses_source_boundary) as adjacent:
            self.assertEqual([], self._duplicate_findings(entries, back_to_back))
        for call in boundary.call_args_list + adjacent.call_args_list:
            start, ranges, first = call.args[0], call.args[3], call.kwargs["first"]
            self.assertTrue(all(stop <= start for _begin, stop in ranges[:first]))
            self.assertTrue(first == len(ranges) or ranges[first][1] > start)
        self.assertEqual(2 * (copies - 1),
                         max(call.kwargs["first"] for call in adjacent.call_args_list))
        # A source with one fragment copy still blocks the duplicate.
        finding, = self._duplicate_findings(entries[:2], '"Go!" "home now, sir."')
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])

    def test_a_long_unspent_token_does_not_repeat_work_per_candidate_copy(self):
        source = "a " + "b" * 300000
        entries = [_entry("a", "MARTA"), _entry("a", "PORTER")]
        lines = []

        def trace(frame, event, arg):
            if event == "line" and frame.f_code.co_filename.endswith((
                    "script_preflight.py",
                    "zenith_text_normalization.py",
                    "zenith_source_index.py",
                    "zenith_contained_duplicates.py",
                    "zenith_duplicate_checks.py")):
                lines.append(frame.f_lineno)
            return trace

        previous = sys.gettrace()
        sys.settrace(trace)
        try:
            findings = self._duplicate_findings(entries, source)
        finally:
            sys.settrace(previous)

        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertLess(len(lines), 50000)

    def test_a_multi_word_needle_fused_in_the_source_is_not_blocked(self):
        ja_fill = ("\u671d\u306f\u5bd2\u304f\u3066\u30db\u30fc\u30e0\u306f\u7a7a\u3063\u307d\u3060\u3063\u305f\u3002"
                   "\u30de\u30eb\u30bf\u306f\u53e4\u3044\u6642\u8a08\u306e\u305d\u3070\u3067\u5f85\u3063\u3066\u3044\u305f\u3002"
                   "\u8a70\u3081\u6240\u306f\u30e9\u30f3\u30d7\u3092\u6301\u3063\u3066\u8fd1\u3065\u3044\u3066\u304d\u305f\u3002")
        cases = (
            (ja_fill + "\u300c\u306f\u3044\u3001\u305d\u3046\u3067\u3059\u300d\u3068\u5f7c\u306f\u8a00\u3063\u305f\u3002"
             "\u300c\u306f\u3044\u305d\u3046\u3067\u3059\u300d\u3068\u5f7c\u5973\u306f\u8a00\u3063\u305f\u3002",
             [_entry(ja_fill), _entry("\u306f\u3044\u3001\u305d\u3046\u3067\u3059", "MARTA"),
              _entry("\u3068\u5f7c\u306f\u8a00\u3063\u305f\u3002"),
              _entry("\u306f\u3044\u3001\u305d\u3046\u3067\u3059", "PORTER"),
              _entry("\u3068\u5f7c\u5973\u306f\u8a00\u3063\u305f\u3002")],
             "\u306f\u3044\u3001\u305d\u3046\u3067\u3059"),
        )
        for source, entries, line in cases:
            with self.subTest(line=line):
                report = audit_script(entries, source)
                self.assertEqual([], [finding for finding in report["findings"]
                                      if finding["code"] == "contained_source_duplicate"])
                self.assertEqual(0, report["counts"]["blocking"])
                self.assertTrue(generate_script.passes_final_generation_gate(
                    validate_chunk_quality(source, entries), report))

                extra = entries + [_entry(line, "ANNA")]
                blocked = audit_script(extra, source)
                duplicate = next(finding for finding in blocked["findings"]
                                 if finding["code"] == "contained_source_duplicate")
                self.assertEqual("blocking", duplicate["severity"])
                self.assertEqual(2, duplicate["details"]["source_occurrences"])
                self.assertEqual(3, duplicate["details"]["all_text_occurrences"])
                self.assertEqual(1, blocked["counts"]["blocking"])
                self.assertFalse(generate_script.passes_final_generation_gate(
                    validate_chunk_quality(source, extra), blocked))

    def test_a_line_spelled_fused_and_spaced_in_the_source_carries_two_copies(self):
        # "ja ja" in a quotation and "jaja" as one word are two source copies of
        # one line, so two emitted copies are faithful and pass the final gate.
        # A third copy exceeds capacity and must block without crediting "jaja"
        # a second time in unspent split support.
        de_fill = ("Der Morgen war kalt und der Bahnsteig leer . Marta wartete neben der "
                   "alten Uhr und beobachtete die Gleise . Der Traeger ging langsam und "
                   "hielt eine Lampe . ")
        source = de_fill + '\u201eja ja\u201c sagte er . Und dann sagte sie nur: jaja .'
        faithful = [_entry(de_fill), _entry("ja ja", "MARTA"),
                    _entry("sagte er . Und dann sagte sie nur:"), _entry("ja ja", "PORTER")]

        self.assertEqual([], self._duplicate_findings(faithful, source))
        self.assertTrue(generate_script.passes_final_generation_gate(
            validate_chunk_quality(source, faithful),
            audit_script(faithful, source)))
        extra = faithful + [_entry("ja ja", "ANNA")]
        finding = self._duplicate_findings(extra, source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(2, finding["details"]["source_occurrences"])
        self.assertEqual(3, finding["details"]["all_text_occurrences"])
        self.assertEqual(0, finding["details"]["unemitted_source_split_support"])
        self.assertFalse(generate_script.passes_final_generation_gate(
            validate_chunk_quality(source, extra),
            audit_script(extra, source)))

    def test_a_multi_word_line_straddling_two_fused_tokens_is_not_blocked(self):
        # The second "はい はい" has one word at the tail of そうはい and one at
        # the head of はいですと答えた. Neither fused token contains the whole
        # line, but the consecutive source tokens do.
        source = ("\u5f7c\u306f\u300c\u306f\u3044\u300d\u300c\u306f\u3044\u300d\u3068\u8a00\u3063\u305f\u3002"
                  "\u5f7c\u5973\u306f\u305d\u3046\u306f\u3044\u3001\u306f\u3044\u3067\u3059\u3068\u7b54\u3048\u305f\u3002")
        entries = ([_entry("\u5f7c\u306f"), _entry("\u306f\u3044 \u306f\u3044", "C1"),
                    _entry("\u3068\u8a00\u3063\u305f"), _entry("\u5f7c\u5973\u306f"),
                    _entry("\u305d\u3046"), _entry("\u306f\u3044 \u306f\u3044", "C2"),
                    _entry("\u3067\u3059\u3068\u7b54\u3048\u305f")])

        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("manual_review", finding["severity"])
        self.assertEqual(1, finding["details"]["unemitted_source_split_support"])
        self.assertEqual(0, audit_script(entries, source)["counts"]["blocking"])
        # A third copy has no unemitted token left to explain it.
        extra = entries + [_entry("\u306f\u3044 \u306f\u3044", "C3")]
        self.assertEqual("blocking",
                         self._duplicate_findings(extra, source)[0]["severity"])

    def test_a_straddle_may_cover_a_whole_word_and_a_fused_token(self):
        # "a b" occurs once as whole tokens; "bc" and "abc" each render as
        # adjacent words, so the other two copies straddle a word boundary.
        source = "a b x a bc y abc z"
        entries = ([_entry("a b", "C1"), _entry("x"), _entry("a b", "C2"),
                    _entry("c"), _entry("y"), _entry("a b", "C3"),
                    _entry("c"), _entry("z")])

        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("manual_review", finding["severity"])
        self.assertEqual(2, finding["details"]["unemitted_source_split_support"])
        extra = entries + [_entry("a b", "C4")]
        self.assertEqual("blocking", self._duplicate_findings(extra, source)[0]["severity"])

    def test_a_run_shorter_than_the_line_supports_a_straddled_copy(self):
        # "cd" and "za" each render as two output words, one fewer than the
        # three-word line. Neither run can hold a whole copy, but each
        # completes the straddled one beside whole words, so the second
        # emission is explained and a third still blocks (#2525).
        for source, words in (("a b c x a b cd y", ("a b c", "x", "a b c", "d", "y")),
                              ("a b c x za b c y", ("a b c", "x", "z", "a b c", "y"))):
            with self.subTest(source=source):
                entries = [_entry(text, "C%d" % index if text == "a b c" else "Narrator")
                           for index, text in enumerate(words)]
                finding, = self._duplicate_findings(entries, source)
                self.assertEqual("manual_review", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])
                self.assertEqual(1, finding["details"]["unemitted_source_split_support"])
                self.assertEqual(0, audit_script(entries, source)["counts"]["blocking"])
                extra, = self._duplicate_findings(entries + [_entry("a b c", "C3")], source)
                self.assertEqual("blocking", extra["severity"])

    def test_one_fused_token_can_explain_a_copy_on_each_side(self):
        # それいいえ splits to それ いいえ; the line "いいえ それ" straddles it
        # on the left (one word before) and on the right (one word after).
        source = "\u3044\u3044\u3048 \u305d\u308c \u306f\u3044 \u3044\u3044\u3048 \u305d\u308c\u3044\u3044\u3048 \u305d\u308c"
        entries = ([_entry("\u3044\u3044\u3048 \u305d\u308c", "C0"), _entry("\u306f\u3044"),
                    _entry("\u3044\u3044\u3048 \u305d\u308c", "C3"),
                    _entry("\u3044\u3044\u3048 \u305d\u308c", "C5")])

        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("manual_review", finding["severity"])
        self.assertEqual(2, finding["details"]["unemitted_source_split_support"])

    def test_a_fused_token_can_explain_several_copies_beyond_the_first(self):
        # The source carries four copies of "정말 아니요": one spaced, one exact
        # fused ("정말아니요", counted into capacity = 2), one prefixed fused
        # ("오늘정말아니요") and one straddled ("정말" + "아니요오늘"). Four
        # emissions stay unblocked (capacity 2 + support 2), and a fifth blocks
        # because the exact fused copy is not credited twice.
        source = ("\ub0b4\uc77c \ub0b4\uc77c \uc815\ub9d0 \uc544\ub2c8\uc694 "
                  "\uc815\ub9d0\uc544\ub2c8\uc694 \uc624\ub298\uc815\ub9d0\uc544\ub2c8\uc694 "
                  "\uc815\ub9d0 \uc544\ub2c8\uc694\uc624\ub298 \uc624\ub298")
        entries = ([_entry("\ub0b4\uc77c"), _entry("\ub0b4\uc77c"),
                    _entry("\uc815\ub9d0 \uc544\ub2c8\uc694", "C2"),
                    _entry("\uc815\ub9d0 \uc544\ub2c8\uc694", "C4"),
                    _entry("\uc624\ub298"),
                    _entry("\uc815\ub9d0 \uc544\ub2c8\uc694", "C7"),
                    _entry("\uc815\ub9d0 \uc544\ub2c8\uc694", "C9"),
                    _entry("\uc624\ub298"), _entry("\uc624\ub298")])

        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("manual_review", finding["severity"])
        self.assertEqual(2, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["unemitted_source_split_support"])
        self.assertEqual(0, audit_script(entries, source)["counts"]["blocking"])
        extra = entries + [_entry("\uc815\ub9d0 \uc544\ub2c8\uc694", "C10")]
        self.assertEqual("blocking",
                         self._duplicate_findings(extra, source)[0]["severity"])

    def test_the_above_threshold_fallback_keeps_a_faithful_split_unblocked(self):
        # Both fixtures yield more window/run candidates (23 and 47) than the
        # exhaustive threshold, so the DP plus its greedy and retry fallbacks
        # decide. Their exact optima are 4 and 8. Returning the unconstrained
        # DP answer over-credits the first (8, hiding the duplicate); dropping
        # the coverage-descending greedy undershoots (3, blocking a faithful
        # split); dropping the DP retry undershoots the second (7).
        cases = (
            ("babaab b a bab aba",
             "a b a b a ba ab ab ab a b a b a b a b a b a b b a b", "b a", 4),
            ("aa aa aa aaaa aaaa a aaa a aaa aaaa",
             "a a a a y a a a a a a a a a a a a", "a a", 8),
        )
        for source, output, phrase, support in cases:
            with self.subTest(phrase=phrase):
                words = output.split()
                entries = [_entry(" ".join(words[index:index + 2]), "C%d" % index)
                           for index in range(0, len(words), 2)]
                findings = [finding for finding in self._duplicate_findings(entries, source)
                            if finding["details"]["phrase"] == phrase]

                self.assertEqual(1, len(findings))
                self.assertEqual("manual_review", findings[0]["severity"])
                self.assertEqual(support,
                                 findings[0]["details"]["unemitted_source_split_support"])
                self.assertEqual(0, audit_script(entries, source)["counts"]["blocking"])

    def test_a_left_expansion_must_match_its_source_token(self):
        # The word before the fused run has the source token's length but not
        # its characters, so it cannot complete a faithful window.
        source = "\u6211\u7684\u5417 \u662f\u5417\u662f \u5417 \u662f \u4e0d"
        entries = ([_entry("\u6211"), _entry("\u7684"),
                    _entry("\u5417 \u662f", "C2"), _entry("\u5417 \u662f", "C4"),
                    _entry("\u5417 \u662f", "C6"), _entry("\u4e0d")])

        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("manual_review", finding["severity"])
        self.assertEqual(2, finding["details"]["unemitted_source_split_support"])

    def test_a_long_unspaced_token_is_not_walked_per_output_word(self):
        # Every "a" word can begin the run, so this shape used to cost one
        # prefix walk per output word. Quadrupling the token must not cost
        # anything like the square of that.
        def trace_lines(size):
            source = "b " + "a" * size
            entries = [_entry("b", "C1"), _entry("b", "C2"),
                       _entry(" ".join(["a"] * size))]
            seen = []

            def trace(frame, event, arg):
                if event == "line" and frame.f_code.co_filename.endswith((
                        "script_preflight.py",
                        "zenith_text_normalization.py",
                        "zenith_source_index.py",
                        "zenith_contained_duplicates.py",
                        "zenith_duplicate_checks.py")):
                    seen.append(frame.f_lineno)
                return trace

            previous = sys.gettrace()
            sys.settrace(trace)
            try:
                self._duplicate_findings(entries, source)
            finally:
                sys.settrace(previous)
            return len(seen)

        small, large = trace_lines(2000), trace_lines(8000)
        self.assertLess(large, small * 6)

    def test_an_unadjacent_split_is_not_credited_in_either_source_order(self):
        for source in ("somit damit mit", "damit somit mit"):
            with self.subTest(source=source):
                entries = [_entry("da so"), _entry("mit", "MARTA"),
                           _entry("mit", "PORTER"), _entry("mit", "ANNA")]
                finding = self._duplicate_findings(entries, source)[0]

                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["unemitted_source_split_support"])

    def test_adjacent_repeated_splits_are_both_credited(self):
        source = "somit somit mit"
        entries = [_entry("so"), _entry("mit", "MARTA"),
                   _entry("so"), _entry("mit", "PORTER")]
        finding = self._duplicate_findings(entries, source)[0]

        self.assertEqual("manual_review", finding["severity"])
        self.assertEqual(2, finding["details"]["unemitted_source_split_support"])

    def test_a_fused_pair_split_around_a_standalone_copy_is_not_blocked(self):
        # Source: one standalone needle, a fused "needle+word" and a fused
        # "needle needle". A faithful script emits the standalone copy and
        # splits both fused tokens, so four needle rows are all explained.
        # A greedy choice that spends the "needle needle" token on the
        # standalone copy credits only two and blocks this faithful script.
        source = " ".join(_SEPARATE_DUPLICATE_FILLER) + " \u306f\u3044 \u306f\u3044\u305d\u3046 \u306f\u3044\u306f\u3044"
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER]
                   + [_entry("\u306f\u3044", "C1"), _entry("\u306f\u3044", "C2"),
                      _entry("\u305d\u3046"),
                      _entry("\u306f\u3044", "C3"), _entry("\u306f\u3044", "C4")])

        report = audit_script(entries, source)

        self.assertEqual(0, report["counts"]["blocking"])
        finding = self._duplicate_findings(entries, source)[0]
        self.assertEqual("manual_review", finding["severity"])
        self.assertEqual(3, finding["details"]["unemitted_source_split_support"])

    def test_audit_script_reports_a_casefold_mark_repeat(self):
        # "İ".casefold() is "i\u0307". The audit passes a word view tokenized
        # with the mark-dropping _WORD_RE, which would leave the source with
        # zero capacity while the direct check blocks. Both paths must agree.
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER[:60]]
                   + [_entry("\u0130stanbul", "MARTA")]
                   + [_entry(word) for word in _SEPARATE_DUPLICATE_FILLER[60:]]
                   + [_entry("\u0130stanbul", "PORTER")])
        source = " ".join(_SEPARATE_DUPLICATE_FILLER) + ' "\u0130stanbul" dedi.'

        report = audit_script(entries, source)

        self.assertEqual(1, report["counts"]["blocking"])
        self.assertEqual(1, self._duplicate_findings(entries, source)[0]
                         ["details"]["source_occurrences"])

    def test_audit_script_keeps_an_ascii_apostrophe_word_count(self):
        # The audit word view splits "can't" into "can" and "t"; canonical
        # keeps one token by dropping the apostrophe. Trusting the split view
        # for an ASCII source would give the source zero capacity and abstain.
        entries = ([_entry(word) for word in _SEPARATE_DUPLICATE_FILLER[:60]]
                   + [_entry("can't", "MARTA")]
                   + [_entry(word) for word in _SEPARATE_DUPLICATE_FILLER[60:]]
                   + [_entry("can't", "PORTER")])
        source = " ".join(_SEPARATE_DUPLICATE_FILLER) + ' "can\'t" she said.'

        report = audit_script(entries, source)

        self.assertEqual(1, report["counts"]["blocking"])

    def test_audit_script_folds_an_apostrophe_variant_word_count(self):
        # The source carries two copies of a word spelled with a grave accent,
        # an apostrophe variant and no ASCII "'; canonical folds it, while the
        # audit word view splits it and gives the source zero capacity. A guard
        # that only covers ASCII " would abstain and miss the third copy.
        source = '"Can`t." He left. "Can`t," she said.'
        entries = [_entry("Can't.", "MARTA"), _entry("He left."),
                   _entry("Can't.", "PORTER"), _entry("she said."),
                   _entry("Can't.", "ANNA")]

        report = audit_script(entries, source)

        self.assertEqual(1, report["counts"]["blocking"])
        self.assertEqual(2, self._duplicate_findings(entries, source)[0]
                         ["details"]["source_occurrences"])

    def test_support_counts_only_non_overlapping_needle_occurrences(self):
        # Words "a", "a a", "a a" make overlapping "a a" matches at 0 and 1.
        # Only the non-overlapping matches (0 and 2) may be credited.
        source = '"a a" aaa'
        entries = [_entry("a", "MARTA"), _entry("a a", "PORTER"),
                   _entry("a a", "ANNA")]
        finding = next(finding for finding in self._duplicate_findings(entries, source)
                       if finding["details"]["phrase"] == "a a")

        self.assertEqual("manual_review", finding["severity"])
        self.assertEqual(1, finding["details"]["unemitted_source_split_support"])

    def test_an_emitted_digit_does_not_downgrade_a_separate_duplicate(self):
        # The digit word reaches the output as written, so it cannot have been
        # spelled out as the extra words of this repeat.
        findings = self._duplicate_findings(
            self._entries() + [_entry("3\u4eba")], self._source(extra=" 3\u4eba"))

        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertFalse(findings[0]["details"]["rendering_capacity_unknown"])

    def test_a_number_rendered_as_words_downgrades_that_number(self):
        # The source carries "twelve" once and "12" once; emitting "twelve"
        # twice is the two spellings of one number, not a repeat.
        source = ' "twelve," she said. "12," he said.'
        entries = [_entry("twelve", "C1"), _entry("twelve", "C2")]

        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("manual_review", findings[0]["severity"])
        self.assertTrue(findings[0]["details"]["rendering_capacity_unknown"])

    def test_a_digit_spelled_source_line_is_capacity_for_its_word_spelling(self):
        # "Twenty minutes" and "20 minutes" are one line written two ways: one
        # source copy of each makes two spelled-out emissions faithful (the
        # second renders the digit line). A third copy exceeds the book and
        # still blocks, so the number spelling is capacity, not an excuse.
        source = ('"Twenty minutes!" she cried. He waited. '
                  '"20 minutes," he repeated.')
        entries = [_entry("Twenty minutes", "C%d" % index) for index in range(2)]

        self.assertEqual([], self._duplicate_findings(entries, source))
        self.assertEqual(0, audit_script(entries, source)["counts"]["blocking"])

        finding = self._duplicate_findings(
            entries + [_entry("Twenty minutes", "C2")], source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(2, finding["details"]["source_occurrences"])
        self.assertEqual(3, finding["details"]["all_text_occurrences"])

    def test_a_digit_copy_after_punctuation_is_not_capacity(self):
        # The digit and the rest of the line are separated by a full stop, so
        # "20. Minutes" is two lines, not a spelling of "Twenty minutes". The
        # source holds the line once; the script's two copies are an excess.
        source = '"Twenty minutes!" she cried. It was 20. Minutes passed.'

        finding = self._duplicate_findings(
            [_entry("Twenty minutes", "C0"), _entry("Twenty minutes", "C1")],
            source)[0]

        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])

    def test_a_digit_copy_across_a_paragraph_break_is_not_capacity(self):
        # A blank line ends the paragraph, so "20" and "minutes" on either side
        # of it are not the line "Twenty minutes" and cannot carry a copy.
        source = ('"Twenty minutes!" she cried.\n\nHe said 20\n\n'
                  "minutes passed.")

        finding = self._duplicate_findings(
            [_entry("Twenty minutes", "C0"), _entry("Twenty minutes", "C1")],
            source)[0]

        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])

    def test_a_digit_copy_the_script_also_emits_is_not_counted_twice(self):
        # Source: one "Twenty minutes" and two "20 minutes" copies (three
        # lines). The script emits the digit line once and the spelled line
        # three times: four emissions for three copies. The digit line's own
        # emission consumes one digit copy, so only the second digit copy is
        # capacity for the spelled line and the third spelled copy blocks.
        source = ('"Twenty minutes!" she cried. "20 minutes," he said. '
                  '"20 minutes," she said.')
        entries = ([_entry("Twenty minutes", "C%d" % index) for index in range(3)]
                   + [_entry("20 minutes", "C3")])

        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual("twenty minutes", findings[0]["details"]["phrase"])
        self.assertEqual(2, findings[0]["details"]["source_occurrences"])
        self.assertEqual(3, findings[0]["details"]["all_text_occurrences"])

        # One spelled copy plus one digit copy emitted as digits is faithful.
        self.assertEqual([], self._duplicate_findings(
            [_entry("Twenty minutes", "C0"), _entry("20 minutes", "C1")],
            source))

    def test_a_number_spelling_only_excuses_the_same_number_and_line(self):
        # A digit elsewhere cannot excuse a line whose number does not match:
        # "99 minutes" is not a spelling of "Twenty minutes".
        source = ('"Twenty minutes!" she cried. He waited. '
                  '"99 minutes," he repeated.')

        finding = self._duplicate_findings(
            [_entry("Twenty minutes", "C0"), _entry("Twenty minutes", "C1")],
            source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])

        # A different line in the source cannot be the digit spelling either.
        source = '"Twenty minutes!" she cried. He waited. "20 seconds," he said.'
        finding = self._duplicate_findings(
            [_entry("Twenty minutes", "C0"), _entry("Twenty minutes", "C1")],
            source)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])

    def test_a_number_does_not_downgrade_an_unrelated_line(self):
        findings = self._duplicate_findings(
            self._entries() + [_entry("12"), _entry("twelve")],
            self._source(extra=" 12 12"))

        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])

    def test_a_chapter_numeral_downgrades_only_a_spelled_number(self):
        related = self._duplicate_findings(
            [_entry("four", "C1"), _entry("four", "C2")],
            ' "four," she said. "Chapter IV," he said.')
        unrelated = self._duplicate_findings(
            self._entries() + [_entry("Chapter"), _entry("Four")],
            self._source(extra=" Chapter IV"))

        self.assertEqual("manual_review", related[0]["severity"])
        self.assertEqual(1, len(unrelated))
        self.assertEqual("blocking", unrelated[0]["severity"])

    def test_a_digit_bearing_needle_keeps_the_whole_source_rule(self):
        # The source carries two spellings of one line, "three" and "3".
        # Emitting "3." twice is those two copies, not a repeat, so a digit in
        # the needle must keep the conservative rendering rule.
        source = ' "three," she said. "3," he said.'
        entries = [_entry("3.", "C1"), _entry("3.", "C2")]

        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("manual_review", findings[0]["severity"])

    def test_a_bracket_keeps_the_whole_source_rule(self):
        findings = self._duplicate_findings(self._entries(), self._source(extra=" [note]"))

        self.assertEqual(1, len(findings))
        self.assertEqual("manual_review", findings[0]["severity"])
        self.assertTrue(findings[0]["details"]["rendering_capacity_unknown"])

    def test_an_over_emitted_digit_line_cannot_erase_the_spelled_finding(self):
        # An over-emitted digit line must not reduce the spelled line's
        # capacity below zero. Before the clamp, capacity landed on exactly 0
        # and `if not capacity: continue` dropped the finding entirely, even
        # though four emissions stand against two source copies.
        source = '"Twenty minutes!" she cried. "20 minutes," he said. Chapter 2.'
        entries = [_entry("Twenty minutes", "C0"), _entry("Twenty minutes", "C1"),
                   _entry("20 minutes", "C2"), _entry("20 minutes", "C3")]

        findings = self._duplicate_findings(entries, source)

        spelled = next(finding for finding in findings
                       if finding["details"]["phrase"] == "twenty minutes")
        self.assertEqual("blocking", spelled["severity"])
        self.assertEqual(1, spelled["details"]["source_occurrences"])
        self.assertEqual(2, spelled["details"]["all_text_occurrences"])
        self.assertTrue(all(finding["details"]["source_occurrences"] >= 0
                            for finding in findings))

    def test_a_fused_digit_spelling_cannot_erase_the_spelled_finding(self):
        # The source carries three copies (spelled, spaced digit, fused digit)
        # and the script emits two of each. The spaced digit line is emitted
        # beyond its one copy, which used to zero the spelled capacity and
        # silently accept the duplicate.
        source = ('"Twenty minutes!" she cried. "20 minutes," he said. '
                  '"20minutes," she said. Chapter 2.')
        entries = [_entry("Twenty minutes", "C0"), _entry("Twenty minutes", "C1"),
                   _entry("20 minutes", "C2"), _entry("20 minutes", "C3")]

        findings = self._duplicate_findings(entries, source)

        spelled = next(finding for finding in findings
                       if finding["details"]["phrase"] == "twenty minutes")
        self.assertEqual("blocking", spelled["severity"])
        self.assertEqual(1, spelled["details"]["source_occurrences"])
        self.assertEqual(2, spelled["details"]["all_text_occurrences"])
        self.assertTrue(all(finding["details"]["source_occurrences"] >= 0
                            for finding in findings))

    def test_an_over_emitted_digit_line_never_reports_a_negative_count(self):
        # Two spelled emissions and three digit emissions against one copy of
        # each. The unclamped subtraction reported source_occurrences=-1.
        source = '"Twenty minutes," she said. "20 minutes," he said. Chapter 2.'
        entries = ([_entry("Twenty minutes", "C0"), _entry("Twenty minutes", "C1")]
                   + [_entry("20 minutes", "C%d" % index) for index in range(2, 5)])

        findings = self._duplicate_findings(entries, source)
        spelled = next(finding for finding in findings
                       if finding["details"]["phrase"] == "twenty minutes")

        self.assertEqual("blocking", spelled["severity"])
        self.assertEqual(1, spelled["details"]["source_occurrences"])
        self.assertTrue(all(finding["details"]["source_occurrences"] >= 0
                            for finding in findings))

        # Three spelled copies plus one digit copy: the true source count is
        # three, so the clamp also stops the reported count sinking below it
        # when the digit line is over-emitted.
        source = ('"Twenty minutes!" a. "Twenty minutes!" b. '
                  '"Twenty minutes!" c. "20 minutes," d. Chapter 2.')
        entries = ([_entry("Twenty minutes", "C%d" % index) for index in range(4)]
                   + [_entry("20 minutes", "C%d" % index) for index in range(4, 7)])

        findings = self._duplicate_findings(entries, source)
        spelled = next(finding for finding in findings
                       if finding["details"]["phrase"] == "twenty minutes")

        self.assertEqual(3, spelled["details"]["source_occurrences"])
        self.assertEqual(4, spelled["details"]["all_text_occurrences"])
        self.assertTrue(all(finding["details"]["source_occurrences"] >= 0
                            for finding in findings))

    def test_a_decimal_fragment_is_not_a_whole_source_number(self):
        # "3.5" tokenizes as "3", "5". The "5" is part of one numeral, not a
        # whole source number, so it must not spell "Five minutes" and accept
        # a real duplicate of the line that the source carries once.
        source = '"Five minutes!" she cried. He waited. "3.5 minutes," he said.'
        finding = self._duplicate_findings(
            [_entry("Five minutes", "C0"), _entry("Five minutes", "C1")],
            source)[0]

        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])

    # (spelled line, digit spelling, credited, severity with 3 word emissions)
    _WHOLE_NUMBER_SHAPES = (
        ("Five minutes", "5 minutes", True, "blocking"),
        ("Zero minutes", "1,000 minutes", False, "blocking"),
        ("Zero minutes", "1 000 minutes", False, "blocking"),
        ("Zero minutes", "1\u00a0000 minutes", False, "blocking"),
        ("Zero minutes", "1\u2009000 minutes", False, "blocking"),
        ("Zero minutes", "1\u2007000 minutes", False, "blocking"),
        ("Zero minutes", "1 000 000 minutes", False, "blocking"),
        ("Twenty five", "twenty 5.", True, "manual_review"),
        ("Twenty five", "twenty 5, and more", True, "manual_review"),
        ("Five minutes", "5th minutes", False, "blocking"),
        ("Five percent of it", "5% of it", False, "blocking"),
        ("Five dollars", "$5 dollars", True, "blocking"),
        ("Five dollars each", "$5 each", False, "blocking"),
        ("Six minutes", "5-6 minutes", False, "blocking"),
        ("Five minutes", "5-6 minutes", False, "blocking"),
        ("Six minutes", "5--6 minutes", False, "blocking"),
        ("Six minutes", "5\u20136 minutes", False, "blocking"),
        ("Six minutes", "5\u20146 minutes", False, "blocking"),
        ("Six minutes", "5\u20126 minutes", False, "blocking"),
        ("Six minutes", "5\u22126 minutes", False, "blocking"),
        ("Six minutes", "5~6 minutes", False, "blocking"),
        ("Six minutes", "5\u301c6 minutes", False, "blocking"),
        ("Six minutes", "5\uff5e6 minutes", False, "blocking"),
        ("Six minutes", "5/6 minutes", False, "blocking"),
        ("Six minutes", "5 / 6 minutes", True, "blocking"),
        ("Thirty exactly", "5:30 exactly", False, "blocking"),
        ("Five minutes", "\u0665 minutes", True, "blocking"),
        ("Five minutes", "\uff15 minutes", True, "blocking"),
    )

    def test_a_whole_source_number_is_one_undivided_numeral(self):
        # One table for every whole-number shape the rule defines. Credited
        # means the source digit copy is capacity for the word spelling: two
        # word emissions are clean and the third blocks (blocking, or
        # manual_review when the digit spelling was not emitted and the needle
        # is a number word). Not credited means the digit spelling is not
        # capacity for the line (a fragment of a longer numeral, or a shape the
        # rule does not cover): the spelled word emissions block at src=1/out=2,
        # and a third emission also blocks.
        for spelled, digits, credited, severity in self._WHOLE_NUMBER_SHAPES:
            with self.subTest(shape=spelled, digits=digits):
                source = '"%s," she said. "%s," he said.' % (spelled, digits)
                entries = [_entry(spelled, "C0"), _entry(spelled, "C1")]

                findings = self._duplicate_findings(entries, source)
                if credited:
                    self.assertEqual([], findings)
                else:
                    self.assertEqual(1, len(findings))
                    self.assertEqual("blocking", findings[0]["severity"])
                    self.assertEqual(1, findings[0]["details"]["source_occurrences"])
                    self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

                third = self._duplicate_findings(
                    entries + [_entry(spelled, "C2")], source)
                self.assertEqual(1, len(third))
                self.assertEqual(severity, third[0]["severity"])
                self.assertEqual(2 if credited else 1,
                                 third[0]["details"]["source_occurrences"])
                self.assertEqual(3, third[0]["details"]["all_text_occurrences"])

    def test_a_line_break_is_never_a_numeral_separator(self):
        # Gate 3 B1 + gate 4 L4: a digit that opens a line after a line ending
        # in a number opens a NEW line, not the far half of one numeral. Every
        # line ending is pinned twice. The "- 12 -" page number is the review's
        # source (the old "12<br>5" row was already kept whole by the
        # three-digit rule, so it could not see the guard). The glued range
        # mark before a blank line is the row that only the guard keeps apart:
        # delete the guard and "-\n\n" becomes one numeral, so the faithful
        # source blocks; narrow the guard to "\n" and every other break type
        # does the same.
        entries = [_entry("Five minutes later", "C0"),
                   _entry("Five minutes later", "C1")]
        for line_break in ("\n", "\r", "\r\n", "\u2028", "\u2029",
                           "\x0b", "\x0c", "\x85"):
            with self.subTest(line_break=repr(line_break),
                              shape="page number"):
                source = ('"Five minutes later," she said.%s%s- 12 -%s%s'
                          '5 minutes later, he left.'
                          % (line_break, line_break, line_break, line_break))

                self.assertEqual([], self._duplicate_findings(entries, source))

                third = self._duplicate_findings(
                    entries + [_entry("Five minutes later", "C2")], source)
                self.assertEqual(1, len(third))
                self.assertEqual("blocking", third[0]["severity"])
                self.assertEqual(2, third[0]["details"]["source_occurrences"])
                self.assertEqual(3, third[0]["details"]["all_text_occurrences"])

            with self.subTest(line_break=repr(line_break), shape="glued mark"):
                # A range mark glued to the digit it follows, then a blank
                # line: one break would be a wrapped range, two are a page
                # number or a dash that ends a line, so the digits stay whole.
                source = ('"Five minutes later," she said.%s12-%s%s'
                          '5 minutes later, he left.'
                          % (line_break, line_break, line_break))

                self.assertEqual([], self._duplicate_findings(entries, source))

                third = self._duplicate_findings(
                    entries + [_entry("Five minutes later", "C2")], source)
                self.assertEqual(1, len(third))
                self.assertEqual("blocking", third[0]["severity"])
                self.assertEqual(2, third[0]["details"]["source_occurrences"])
                self.assertEqual(3, third[0]["details"]["all_text_occurrences"])

    def test_the_reviewed_line_break_sources_stay_clean(self):
        # The gate 3 B1 repro and the shapes the review named beside it: a
        # chapter heading, a year line, a numbered line, a "- 12 -" page
        # number and a hard-wrapped Gutenberg line. The source is faithful, so
        # two word emissions are clean and only a third blocks.
        entries = [_entry("Five minutes later", "C0"),
                   _entry("Five minutes later", "C1")]
        sources = (
            '"Five minutes later," she said.\n\nChapter 12\n\n'
            '5 minutes later, he left.',                      # the B1 repro
            '"Five minutes later," she said.\n\n1945\n\n'
            '5 minutes later, he left.',                      # year line
            '"Five minutes later," she said.\n\n3\n\n'
            '5 minutes later, he left.',                      # numbered line
            '"Five minutes later," she said.\n\n- 12 -\n\n'
            '5 minutes later, he left.',                      # page number
            '"Five minutes later," she said. It was room 12\n'
            '5 minutes later, he left.',                      # soft wrap
        )
        for source in sources:
            with self.subTest(source=source):
                self.assertEqual([], self._duplicate_findings(entries, source))

                third = self._duplicate_findings(
                    entries + [_entry("Five minutes later", "C2")], source)
                self.assertEqual(1, len(third))
                self.assertEqual("blocking", third[0]["severity"])
                self.assertEqual(2, third[0]["details"]["source_occurrences"])
                self.assertEqual(3, third[0]["details"]["all_text_occurrences"])

    def test_a_thousands_space_joins_only_a_three_digit_group(self):
        # Gate 3 L1: a space groups thousands only when the group after it is
        # exactly three digits. "1 000" is one numeral, so neither the "1" nor
        # the "000" can spell a word number ("1 000 000" joins all three
        # groups), while "In 1999 5 minutes later" is a year and a separate
        # number: the "5" is whole and carries the digit copy.
        # U+001F is horizontal spacing, not a line ending: moving it to the
        # line-break set would ungroup "1<US>000" and break this case.
        for digits in ("1 000 minutes", "1\u00a0000 minutes",
                       "1\u2009000 minutes", "1\u001f000 minutes",
                       "1 000 000 minutes"):
            with self.subTest(digits=digits):
                source = '"Zero minutes," she said. "%s," he said.' % digits
                self.assertEqual(1, len(self._duplicate_findings(
                    [_entry("Zero minutes", "C0"),
                     _entry("Zero minutes", "C1")], source)))
        # U+001E is a line ending in `str.splitlines`, so it ends the numeral
        # where U+001F does not: "000" is then a whole number that spells
        # "Zero", and the source holds two copies of the line (#2488).
        source = '"Zero minutes," she said. "1\u001e000 minutes," he said.'
        self.assertEqual([], self._duplicate_findings(
            [_entry("Zero minutes", "C0"), _entry("Zero minutes", "C1")], source))

        source = ('"Five minutes later," she said. In 1999 5 minutes later, '
                  'he left.')
        entries = [_entry("Five minutes later", "C0"),
                   _entry("Five minutes later", "C1")]
        self.assertEqual([], self._duplicate_findings(entries, source))
        third = self._duplicate_findings(
            entries + [_entry("Five minutes later", "C2")], source)
        self.assertEqual(1, len(third))
        self.assertEqual(2, third[0]["details"]["source_occurrences"])
        self.assertEqual(3, third[0]["details"]["all_text_occurrences"])

    def test_a_spaced_range_mark_is_sentence_punctuation(self):
        # Gate 4 L1: an em dash between digits is a range only when it touches
        # both of them. Spaced, it is the sentence's punctuation - a year and a
        # separate number - so the "5" stays whole and carries the digit copy.
        entries = [_entry("Five men died", "C0"),
                   _entry("Five men died", "C1")]
        for source in (
                '"Five men died," she said. '
                'It was 1914 \u2014 5 men died that day.',
                '"Five men died," she said. '
                'The count was 12 \u2014 5 men died that day.'):
            with self.subTest(source=source):
                self.assertEqual([], self._duplicate_findings(entries, source))

                third = self._duplicate_findings(
                    entries + [_entry("Five men died", "C2")], source)
                self.assertEqual(1, len(third))
                self.assertEqual("blocking", third[0]["severity"])
                self.assertEqual(2, third[0]["details"]["source_occurrences"])
                self.assertEqual(3, third[0]["details"]["all_text_occurrences"])

    def test_a_glued_range_mark_inside_a_year_is_a_known_limit(self):
        # Gate 4 L1 kept under Limits: a glued em dash touches both digits, so
        # it follows the one glued-mark rule even where the page means a year
        # and a new sentence. "1914-5" is therefore not capacity for "Five".
        source = ('"Five men died," she said. '
                  'It was 1914\u20145 men died that day.')
        entries = [_entry("Five men died", "C0"),
                   _entry("Five men died", "C1")]

        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

    def test_a_spaced_colon_is_sentence_punctuation(self):
        # Gate 4 L2: a colon joins only when it touches both digits ("5:30").
        # Spaced, it ends a clause, so "12: 5" is a count and a new number and
        # a verse reference stays a reference.
        entries = [_entry("Five men died", "C0"),
                   _entry("Five men died", "C1")]
        for source in (
                '"Five men died," she said. '
                'The count was 12: 5 men died that day.',
                '"Five men died," she said. '
                'See John 3:16. 5 men died that day.'):
            with self.subTest(source=source):
                self.assertEqual([], self._duplicate_findings(entries, source))

                third = self._duplicate_findings(
                    entries + [_entry("Five men died", "C2")], source)
                self.assertEqual(1, len(third))
                self.assertEqual("blocking", third[0]["severity"])
                self.assertEqual(2, third[0]["details"]["source_occurrences"])
                self.assertEqual(3, third[0]["details"]["all_text_occurrences"])

    def test_a_no_break_space_is_a_horizontal_space_for_a_mark(self):
        # Gate 5 N2: "spaced" means any Zs space, not just U+0020. A dash or a
        # colon separated by U+00A0 or U+202F is sentence punctuation, so the
        # far digit stays whole and carries the digit copy.
        entries = [_entry("Five men died", "C0"),
                   _entry("Five men died", "C1")]
        for space in ("\u00a0", "\u202f"):
            for mark, lead in (("\u2014", "It was 1914"), (":", "The count was 12")):
                with self.subTest(space=hex(ord(space)), mark=mark):
                    source = ('"Five men died," she said. %s%s%s%s'
                              '5 men died that day.' % (lead, space, mark, space))
                    self.assertEqual([], self._duplicate_findings(entries, source))

                    third = self._duplicate_findings(
                        entries + [_entry("Five men died", "C2")], source)
                    self.assertEqual(1, len(third))
                    self.assertEqual("blocking", third[0]["severity"])
                    self.assertEqual(2, third[0]["details"]["source_occurrences"])
                    self.assertEqual(3, third[0]["details"]["all_text_occurrences"])

    def test_a_c0_information_separator_is_spacing_not_a_glued_mark(self):
        # Gate 6 L1: Python's str.strip() removes U+001C-U+001F as whitespace,
        # but they were in neither spacing list, so a mark beside one looked
        # glued: the faithful "12-<separator>5" source blocked at src=1/out=2.
        # U+001C-U+001E are line endings (str.splitlines breaks on them) and
        # U+001F is horizontal spacing, so the "5" is whole and carries the
        # digit copy: two emissions clean, a third blocks, as on any other
        # break or space.
        entries = [_entry("Five men died", "C0"),
                   _entry("Five men died", "C1")]
        for separator in ("\x1c", "\x1d", "\x1e", "\x1f"):
            with self.subTest(separator=hex(ord(separator))):
                source = ('"Five men died," she said. 12-%s'
                          '5 men died that day.' % separator)

                self.assertEqual([], self._duplicate_findings(entries, source))

                third = self._duplicate_findings(
                    entries + [_entry("Five men died", "C2")], source)
                self.assertEqual(1, len(third))
                self.assertEqual("blocking", third[0]["severity"])
                self.assertEqual(2, third[0]["details"]["source_occurrences"])
                self.assertEqual(3, third[0]["details"]["all_text_occurrences"])

    def test_a_spaced_slash_is_sentence_punctuation(self):
        # Gate 5 L3: a slash follows the same glued-only rule as every other
        # mark. Glued "5/6" is one numeral, but the spaced "12 / 5" of a ratio
        # or a quoted verse is punctuation, so the far "5" stays whole and
        # carries the digit copy. The glued row is the contrast.
        entries = [_entry("Five men died", "C0"),
                   _entry("Five men died", "C1")]
        for source in (
                '"Five men died," she said. The ratio was 12 / 5 men died that day.',
                '"Five men died," she said. And there were 12 / 5 men died that day.'):
            with self.subTest(source=source):
                self.assertEqual([], self._duplicate_findings(entries, source))

                third = self._duplicate_findings(
                    entries + [_entry("Five men died", "C2")], source)
                self.assertEqual(1, len(third))
                self.assertEqual("blocking", third[0]["severity"])
                self.assertEqual(2, third[0]["details"]["source_occurrences"])
                self.assertEqual(3, third[0]["details"]["all_text_occurrences"])

        glued = ('"Five men died," she said. '
                 'The ratio was 12/5 men died that day.')
        finding = self._duplicate_findings(entries, glued)[0]
        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])
        self.assertEqual(2, finding["details"]["all_text_occurrences"])

    def test_a_range_split_across_a_line_break_is_credited_as_two_numbers(self):
        # Gate 5 governing rule: a false block stops the user's audiobook while
        # a missed duplicate does not, so the gate never joins digits across a
        # line break. "5-\n6" is therefore two whole numbers: the "6" credits
        # the spelled "Six" (two emissions clean, a third blocks). The trailing
        # space and the indented far digit are the same accepted under-block.
        entries = [_entry("Six men", "C0"), _entry("Six men", "C1")]
        for line_break in ("\n", "\r", "\r\n", "\u2028", "\u2029",
                           "\x0b", "\x0c", "\x85"):
            for shape in ('"Six men," she said. "5-%s6 men," he said.',
                          '"Six men," she said. "5%s-6 men," he said.',
                          '"Six men," she said. "5- %s6 men," he said.',
                          '"Six men," she said. "5-%s 6 men," he said.'):
                with self.subTest(line_break=repr(line_break), shape=shape):
                    source = shape % line_break
                    self.assertEqual([], self._duplicate_findings(entries, source))

                    third = self._duplicate_findings(
                        entries + [_entry("Six men", "C2")], source)
                    self.assertEqual(1, len(third))
                    self.assertEqual("blocking", third[0]["severity"])
                    self.assertEqual(2, third[0]["details"]["source_occurrences"])
                    self.assertEqual(3, third[0]["details"]["all_text_occurrences"])

    def test_the_gate5_line_break_sources_stay_clean(self):
        # Gate 5 L1 + N1 + N3: every source the review found blocking at r21 is
        # a line break, not a range. A line-opening em dash is the standard
        # dialogue mark in translated prose, a Gutenberg "--" is wrapped, and
        # "-12-" / "Total 12" / "-5" are page and list numbers. All are clean at
        # two emissions and block only the third.
        entries = [_entry("Five men died", "C0"),
                   _entry("Five men died", "C1")]
        sources = (
            '"Five men died," she said.\nChapter 12\n'
            '\u20145 men died, he said.',                      # em-dash dialogue
            '"Five men died," she said. It was 1914--\n'
            '5 men died that day.',                            # Gutenberg "--"
            '"Five men died," she said. It was 1914\u2014\n'
            '5 men died that day.',                            # em dash wrap
            '"Five men died," she said.\n-12-\n'
            '5 men died that day.',                            # glued page number
            '"Five men died," she said.\nTotal 12\n'
            '-5 men died that day.',                           # list number
        )
        for source in sources:
            with self.subTest(source=source):
                self.assertEqual([], self._duplicate_findings(entries, source))

                third = self._duplicate_findings(
                    entries + [_entry("Five men died", "C2")], source)
                self.assertEqual(1, len(third))
                self.assertEqual("blocking", third[0]["severity"])
                self.assertEqual(2, third[0]["details"]["source_occurrences"])
                self.assertEqual(3, third[0]["details"]["all_text_occurrences"])

    def test_a_far_group_of_three_makes_the_near_group_a_fragment(self):
        # Gate 4 N1: the thousands rule reads the group AFTER the space. In
        # "12 345" the FAR group is three digits, so the "12" is a fragment
        # and cannot spell "twelve" even when it is the needle's last word:
        # the far "345" then falls outside the two-word window, so only the
        # near group decides. Checking the NEAR group instead (the gate 4
        # mutant) leaves "12" whole and credits the duplicate.
        source = ('"Exactly twelve," she said. '
                  '"Exactly 12 345 times," he said.')
        entries = [_entry("Exactly twelve", "C0"),
                   _entry("Exactly twelve", "C1")]

        findings = self._duplicate_findings(entries, source)

        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

        third = self._duplicate_findings(
            entries + [_entry("Exactly twelve", "C2")], source)
        self.assertEqual(1, len(third))
        self.assertEqual("blocking", third[0]["severity"])
        self.assertEqual(1, third[0]["details"]["source_occurrences"])
        self.assertEqual(3, third[0]["details"]["all_text_occurrences"])

    def test_an_invisible_word_boundary_keeps_a_range_marked(self):
        # U+200B is a word boundary in the comparison key, so the key sees a
        # spaced mark. The raw source has no spacing: the mark touches both
        # digits, so the range still joins and blocks (gate 4 verified it).
        source = ('"Six men," she said. '
                  '"5\u200b\u20136\u200b men," he said.')
        findings = self._duplicate_findings(
            [_entry("Six men", "C0"), _entry("Six men", "C1")], source)

        self.assertEqual(1, len(findings))
        self.assertEqual("blocking", findings[0]["severity"])
        self.assertEqual(1, findings[0]["details"]["source_occurrences"])
        self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

    def test_an_invisible_range_rescue_survives_a_fold_anywhere_in_the_book(self):
        # Gate 5 L2: folding changes the source length (NFKC expands a ligature
        # and an ellipsis, casefold expands "ß" to "ss"), so comparison offsets
        # drift from source offsets. The rescue maps the positions back instead
        # of requiring equal lengths, so a fold BEFORE or AFTER the range cannot
        # turn it off. Each fold is tested on both sides of the same range.
        # "Don't wait…" is the input whose apostrophe _comparison_text removes
        # AFTER folding, so _comparison_offset_map has to reconcile that
        # removal as well; without it the rescue is off for the most common
        # English contraction (gate 6 L2).
        base = '"Six men," she said. "5\u200b\u20136\u200b men," he said.'
        folds = ("Wait\u2026", "Stra\u00dfe", "\ufb01ne", "\u0130stanbul",
                 "cafe\u0301", "Don't wait\u2026")
        entries = [_entry("Six men", "C0"), _entry("Six men", "C1")]
        for fold in folds:
            for source in (fold + ". " + base, base + " " + fold + "."):
                with self.subTest(fold=fold, source=source):
                    findings = self._duplicate_findings(entries, source)
                    self.assertEqual(1, len(findings))
                    self.assertEqual("blocking", findings[0]["severity"])
                    self.assertEqual(1, findings[0]["details"]["source_occurrences"])
                    self.assertEqual(2, findings[0]["details"]["all_text_occurrences"])

    def test_the_raw_gap_rescue_refuses_a_slice_the_map_put_one_off(self):
        # Gate 6 N1: the offset map can be accepted yet land one character off
        # when a fold composes across the cluster walk, and the re-fold check in
        # _raw_number_gap is what refuses the wrong slice. The walk now asks the
        # fold itself whether a pair composes (#2462 r9 N4), so the halfwidth
        # katakana pair in this source maps exactly; the guard still has to
        # refuse a map that is one off, which the last check builds by hand.
        source = "\uff8a\uff9f5-6'\u0345\uff9f"
        comparison = _comparison_text(source, word_boundaries="fused")
        start = comparison.index("5") + 1
        stop = comparison.index("6")
        gap = comparison[start:stop]
        offsets = _comparison_offset_map(source, comparison, "fused")

        self.assertIsNotNone(offsets)
        self.assertEqual("-", gap)
        self.assertEqual("-", source[offsets[start]:offsets[stop]])
        self.assertEqual("-", _raw_number_gap(
            source, comparison, start, stop, gap, "fused", offsets))

        one_off = list(offsets)
        one_off[start] -= 1
        one_off[stop] -= 1
        self.assertEqual("5", source[one_off[start]:one_off[stop]])
        self.assertIsNone(_raw_number_gap(
            source, comparison, start, stop, gap, "fused", one_off))

    def test_a_digit_used_as_an_identifier_is_a_known_limit(self):
        # The second F2 repro, kept and documented. "Route 1 more often" holds
        # the whole number "1" beside "more", one token different from "One
        # more", so the source is credited with two spellings and two word
        # emissions stay clean. Nothing in the text says whether "1" is a count
        # or a route number; separating them needs provenance, not a token rule.
        source = '"One more!" she cried. He waited. "Route 1 more often," he said.'

        self.assertEqual([], self._duplicate_findings(
            [_entry("One more", "C0"), _entry("One more", "C1")], source))

    _DOCUMENTED_BLOCK_SHAPES = (
        ("Twenty-one minutes", "21 minutes"),
        ("One hundred men", "100 men"),
        ("Second floor", "2nd floor"),
        ("Nineteen ninety, it was", "1990, it was"),
        ("Chapter four begins", "Chapter IV begins"),
        ("Three point five miles", "3.5 miles"),
        ("Zwanzig Minuten", "20 Minuten"),
        ("The nineties were loud", "The 1990s were loud"),
        ("Five percent of it", "5% of it"),
        ("Five dollars each", "$5 each"),
        ("One half of it", "0.5 of it"),
        ("Half past three exactly", "3:30 exactly"),
    )

    def test_documented_number_shapes_outside_the_table_still_block(self):
        # These shapes need variable-length number phrases, ordinals, decimals,
        # a fused digit spelling or another language's tables. Each is a
        # documented false block: a faithful 1 spelled + 1 digit source with the
        # word form emitted twice blocks at src=1/out=2, and a real third copy
        # still blocks. Pinned so a future widening cannot silently accept them.
        for spelled, digits in self._DOCUMENTED_BLOCK_SHAPES:
            with self.subTest(shape=spelled):
                source = '"%s," she said. "%s," he said.' % (spelled, digits)
                entries = [_entry(spelled, "C0"), _entry(spelled, "C1")]

                finding = self._duplicate_findings(entries, source)[0]
                self.assertEqual("blocking", finding["severity"])
                self.assertEqual(1, finding["details"]["source_occurrences"])
                self.assertEqual(2, finding["details"]["all_text_occurrences"])

                duplicate = self._duplicate_findings(
                    entries + [_entry(spelled, "C2")], source)[0]
                self.assertEqual("blocking", duplicate["severity"])
                self.assertEqual(3, duplicate["details"]["all_text_occurrences"])

    def test_a_fused_digit_spelling_still_blocks(self):
        # "20minutes" is one token, not a digit line, so it cannot be capacity
        # for "Twenty minutes"; the duplicate still blocks.
        source = '"Twenty minutes!" she cried. "20minutes," he said.'
        finding = self._duplicate_findings(
            [_entry("Twenty minutes", "C0"), _entry("Twenty minutes", "C1")],
            source)[0]

        self.assertEqual("blocking", finding["severity"])
        self.assertEqual(1, finding["details"]["source_occurrences"])

    def test_audit_script_surfaces_the_separate_duplicate_as_blocking(self):
        report = audit_script(self._entries(), self._source())

        duplicate = next(finding for finding in report["findings"]
                         if finding["code"] == "contained_source_duplicate")
        self.assertEqual("blocking", duplicate["severity"])
        self.assertFalse(report["can_apply_repairs"])
        self.assertEqual(1, report["counts"]["blocking"])


class NumberSpellingDigitIndexTests(unittest.TestCase):
    """The digit-context index must select exactly the full scan's windows."""

    @staticmethod
    def _brute_force(tokens, fusable, words, whole_number):
        accepted = Counter()
        next_free = 0
        for start in range(len(tokens) - len(words) + 1):
            if start < next_free:
                continue
            window = tokens[start:start + len(words)]
            differences = [index for index, (left, right)
                           in enumerate(zip(words, window)) if left != right]
            if len(differences) != 1:
                continue
            if not all(fusable[position]
                       for position in range(start + 1, start + len(words))):
                continue
            position = differences[0]
            digits = window[position]
            if not (digits.isdigit() and whole_number[start + position]
                    and is_spelled_number([words[position]])
                    and is_same_number([words[position]], [digits])):
                continue
            next_free = start + len(words)
            accepted[" ".join(window)] += 1
        return accepted

    def test_the_digit_context_index_selects_the_full_scan_windows(self):
        # P1: candidates come from digits beside the needle's own words instead
        # of every position of its first word. Each case plants a digit window
        # at the first, an interior or the last needle position, then pads it
        # with random words. Two decoy windows of the same needle follow it:
        # one behind a digit that is not a whole number (excluded from the
        # index) and one behind a non-fusable gap (rejected by the caller).
        # Both are otherwise acceptable, so the accepted set equals the full
        # scan's only if both filters survive, with the same non-overlap order.
        rng = random.Random(2293)
        spellings = {"1": "one", "2": "two", "5": "five",
                     "20": "twenty", "90": "ninety"}
        words_vocabulary = ["the", "she", "said", "minutes", "one",
                            "two", "five", "twenty", "ninety"]
        for case in range(300):
            mode = case % 3
            digit = rng.choice(sorted(spellings))
            spelled = spellings[digit]
            before = rng.choice(words_vocabulary)
            after = rng.choice(words_vocabulary)
            lead = [rng.choice(words_vocabulary) for _ in range(rng.randint(0, 3))]
            tail = [rng.choice(words_vocabulary) for _ in range(rng.randint(0, 3))]
            if mode == 0:
                tokens = lead + [before, digit, after] + tail
                words = [before, spelled, after]
            elif mode == 1:
                tokens = lead + [digit, after] + tail
                words = [spelled, after]
            else:
                tokens = lead + [before, digit] + tail
                words = [before, spelled]
            # Decoy windows: same shape as the needle, so only the whole-number
            # flag and the gap rule can stop the full scan accepting them.
            fragment_start = len(tokens)
            tokens += [before, digit, after]
            gap_start = len(tokens)
            tokens += [before, digit, after]
            fusable = [True] * len(tokens)
            whole_number = [True] * len(tokens)
            whole_number[fragment_start + 1] = False
            fusable[gap_start + 1] = False
            fusable[gap_start + 2] = False
            index = _build_number_spelling_digit_index(tokens, whole_number)
            expected = self._brute_force(tokens, fusable, words, whole_number)
            actual = _number_spelling_digit_lines(tokens, fusable, words, index)
            self.assertEqual(
                expected, actual,
                "tokens=%r words=%r fusable=%r whole=%r"
                % (tokens, words, fusable, whole_number))
            # The lead and tail hold no digit, and both decoys are filtered, so
            # the planted window is the only one a full scan can accept; a
            # candidate set that misses a first/interior/last digit, or an
            # index that credits a fragment or ignores a gap, differs here.
            self.assertEqual(1, sum(expected.values()),
                             "planted window was not accepted: %r %r"
                             % (tokens, words))


if __name__ == "__main__":
    unittest.main()
