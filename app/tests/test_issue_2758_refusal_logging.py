"""Refusals name the rule and the mismatched field (#2758). Synthetic text only.

Step 1: every check that can reject a segmentation logs a line naming its rule,
the row it blames with that row's type, the source text, cut to 80 characters,
and that text's character offset in the chunk. The message sent back to the
model does not change.

Recovery: an identity refusal names the field that differed in the diagnostics
record and in logs/api/script-latest.log, with the value the saved run recorded
as `expected` and the value read now as `found`, each as a 12-character prefix.
No local path reaches either log, and the user-facing detail is unchanged.
"""
import ast
import asyncio
from collections import Counter
import contextlib
import hashlib
import io
import json
import os
import re
import tempfile
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import core
import run_spec_receipt
import script_selection_binding
from fastapi import HTTPException
from routers import script

import generate_script
import pass_quality
import three_pass_generate as tp
from generate_script import LLMGenParams
from badigadi_llm import _build_retry_feedback_message
from pass_quality import analyze_outer_quote_regions, validate_segment_quality
from validation_reporting import get_text_fingerprint
import ruijerd_script_recovery_admission
import ruijerd_skip_source_check
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY
import badigadi_json_repair

# Read through the modules so each test fails on its own where they are absent.
SPAN_CHARS = 80

LAMP = "Mara set down the lamp."
DAWN = "We leave at dawn,"
WIND = "she said. The wind rose over the hill."
SOURCE = f'{LAMP} "{DAWN}" {WIND}'
TRUTH = [{"type": "NARRATOR", "text": LAMP}, {"type": "SPOKEN", "text": DAWN},
         {"type": "NARRATOR", "text": WIND}]


def narrator(text):
    return {"type": "NARRATOR", "text": text}


def spoken(text):
    return {"type": "SPOKEN", "text": text}


def logged_span(span):
    """The span as the task log shows it: a fingerprint and a length, never the text (#2744)."""
    return "span=none" if span is None else f"span={get_text_fingerprint(span)} span_chars={len(span)}"


def evidence_for(report, rule):
    """The one log line and evidence record for `rule`; fails if absent."""
    lines = generate_script.get_rejection_evidence_lines(report)
    records = [item for item in report.get("rejection_evidence") or [] if item["rule"] == rule]
    if len(records) != 1:
        raise AssertionError(f"expected one {rule} record, got {report.get('rejection_evidence')}")
    index = report["rejection_evidence"].index(records[0])
    return lines[index], records[0]


class SegmentRuleEvidenceTests(unittest.TestCase):
    def assert_line(self, report, rule, *, entry, entry_type, span, offset, source=SOURCE):
        self.assertFalse(report["passed"])
        line, record = evidence_for(report, rule)
        self.assertIn(f"rule={rule} ", line)
        self.assertIn(f"entry={'none' if entry is None else entry} ", line)
        self.assertIn(f"type={'none' if entry_type is None else entry_type} ", line)
        self.assertIn(f"offset={'none' if offset is None else offset} ", line)
        self.assertIn(logged_span(span), line)
        self.assertEqual((entry, entry_type, span, offset),
                         (record["entry_number"], record["entry_type"], record["span"],
                          record["offset"]))
        if offset is not None and offset < len(source):
            # A row that is not verbatim is placed at its first source word.
            first_word = re.search(r"\w+", span).group()
            self.assertTrue(source[offset:].startswith(span[:20])
                            or re.match(rf"{re.escape(first_word)}\b", source[offset:]),
                            (source, offset, span))
        return line

    def test_quoted_text_in_a_narrator_row_names_quoted_must_be_spoken(self):
        rows = [TRUTH[0], narrator(DAWN), TRUTH[2]]
        report = validate_segment_quality(SOURCE, rows)
        line = self.assert_line(report, "quoted_must_be_spoken", entry=2, entry_type="NARRATOR",
                                span=DAWN, offset=SOURCE.index(DAWN))
        self.assertIn("check=quote_region_misclassified", line)

    def test_unquoted_text_in_a_spoken_row_names_unquoted_must_be_narrator(self):
        rows = [spoken(LAMP), *TRUTH[1:]]
        report = validate_segment_quality(SOURCE, rows)
        self.assert_line(report, "unquoted_must_be_narrator", entry=1, entry_type="SPOKEN",
                         span=LAMP, offset=0)

    def test_a_row_across_the_quote_boundary_names_the_control_it_breaks(self):
        # The row is not verbatim in the chunk, so its offset is its first source word (N4).
        merged = f"{DAWN} {WIND}"
        report = validate_segment_quality(SOURCE, [TRUTH[0], spoken(merged)])
        line = self.assert_line(report, "unquoted_must_be_narrator", entry=2, entry_type="SPOKEN",
                                span=merged, offset=SOURCE.index(DAWN))
        self.assertIn("check=crosses_quote_boundary", line)

    def test_a_row_keeping_its_quote_marks_names_mixed_quote_region(self):
        with_mark = f'{LAMP} "{DAWN}'
        report = validate_segment_quality(SOURCE, [narrator(with_mark), narrator(WIND)])
        line = self.assert_line(report, "quoted_must_be_spoken", entry=1, entry_type="NARRATOR",
                                span=with_mark, offset=0)
        self.assertIn("check=mixed_quote_region", line)

    def test_auto_role_mismatch_names_the_diverging_row_not_entry_one(self):
        source = ('The “weatherproof” crate leaked from every seam. “Keep the spare dry,” Tavi said. '
                  'Nella yelled, ‘Open the west gate!’ “Bring the cart,” Tavi added.')
        truth = [narrator('The “weatherproof” crate leaked from every seam.'), spoken("Keep the spare dry,"),
                 narrator("Tavi said. Nella yelled,"), spoken("Open the west gate!"),
                 spoken("Bring the cart,"), narrator("Tavi added.")]
        params = LLMGenParams(segmentation="auto")
        analysis = analyze_outer_quote_regions(source)
        self.assertTrue(analysis.get("auto_quote_spans"))
        self.assertTrue(tp.validate_segment_for_params(source, truth, params, analysis)["passed"])
        wrong = [*truth[:3], narrator("Open the west gate!"), *truth[4:]]
        report = tp.validate_segment_for_params(source, wrong, params, analysis)
        # #2759: the finding the model sees names the same row as the log.
        self.assertEqual(4, report["findings"][0]["entry_number"])
        self.assert_line(report, "auto_quote_roles", entry=4, entry_type="NARRATOR",
                         span=source[source.index("Open"):][:SPAN_CHARS],
                         offset=source.index("Open"), source=source)
        merged = [*truth[:3], spoken("Open the west gate! Bring the cart,"), truth[5]]
        report = tp.validate_segment_for_params(source, merged, params, analysis)
        self.assert_line(report, "auto_quote_roles", entry=4, entry_type="SPOKEN",
                         span=source[source.index("Bring"):], offset=source.index("Bring"),
                         source=source)

    def test_unverified_dash_speech(self):
        chunk = "She smiled.\n— Wait — I forgot the keys."
        analysis = analyze_outer_quote_regions(chunk)
        self.assertTrue(analysis.get("unverified_dash"))
        row = "Wait I forgot the keys."
        report = validate_segment_quality(chunk, [narrator("She smiled."), narrator(row)],
                                          quote_analysis=analysis)
        self.assert_line(report, "unverified_dash_speech", entry=2, entry_type="NARRATOR",
                         span=row, offset=chunk.index("Wait"), source=chunk)

    def test_chunk_level_quote_checks_name_their_check_and_the_diverging_row(self):
        # Hand-built analyses switch each whole-chunk check on for SOURCE; the
        # gate trusts the analysis it is given, so this exercises the log only.
        regions = [narrator(LAMP), spoken(DAWN), narrator(WIND)]
        rows = [TRUTH[0], narrator(DAWN), TRUTH[2]]
        for flag, rule in (("unresolved_single_boundary", "unresolved_single_boundary"),
                           ("exact_displayed_object", "displayed_object"),
                           ("exact_sibling_regions", "sibling_regions")):
            with self.subTest(rule=rule):
                report = validate_segment_quality(
                    SOURCE, rows, quote_analysis={"regions": regions, flag: True})
                self.assertEqual(1, report["findings"][0]["entry_number"])
                self.assert_line(report, rule, entry=2, entry_type="NARRATOR",
                                 span=SOURCE[SOURCE.index(DAWN):], offset=SOURCE.index(DAWN))

    def test_nested_pair_only(self):
        report = validate_segment_quality(SOURCE, TRUTH)
        self.assertTrue(report["passed"])
        self.assertNotIn("rejection_evidence", report)
        chunk = "Mara said, ‘Read “North Gate” aloud now.’"
        analysis = analyze_outer_quote_regions(chunk)
        self.assertTrue(analysis.get("adopted_single_quote_spans"), analysis)
        rows = [narrator("Mara said, Read"), spoken("North Gate"), narrator("aloud now.")]
        report = validate_segment_quality(chunk, rows, quote_analysis=analysis)
        self.assert_line(report, "nested_pair_only", entry=2, entry_type="SPOKEN",
                         span="North Gate", offset=chunk.index("North Gate"), source=chunk)

    def test_row_shape_checks(self):
        for rows, rule, entry, entry_type, span, offset in (
                ([{"type": "NARR", "text": LAMP}, *TRUTH[1:]], "invalid_type", 1, "NARR", LAMP, 0),
                ([TRUTH[0], {"type": "SPOKEN", "text": "  "}, *TRUTH[1:]], "empty_text", 2, "SPOKEN",
                 "  ", None),
                ([{"text": LAMP}, *TRUTH[1:]], "missing_fields", 1, None, LAMP, 0),
                (["not a row", *TRUTH], "invalid_entry", 1, None, None, None)):
            with self.subTest(rule=rule):
                self.assert_line(validate_segment_quality(SOURCE, rows), rule, entry=entry,
                                 entry_type=entry_type, span=span, offset=offset)
        self.assert_line(validate_segment_quality(SOURCE, []), "missing_entries", entry=None,
                         entry_type=None, span=None, offset=None)

    def test_coverage_checks_point_at_the_largest_missing_run(self):
        prose = ("The morning bell rang across the courtyard and every student hurried toward the "
                 "great hall, where the instructors were already waiting in a long and silent line. ")
        clause = "The old guard was a man who could only ever whisper"
        source = prose * 4 + clause + ". " + prose * 4
        report = validate_segment_quality(source, [narrator(prose * 8)])
        # The run starts after "The", which the output still holds at that point.
        missing = source.index("old guard")
        self.assert_line(report, "missing_source_run", entry=None, entry_type=None,
                         span=source[missing:][:SPAN_CHARS],
                         offset=missing, source=source)
        report = validate_segment_quality(source, [narrator(prose * 2)])
        for rule in ("low_source_token_recall", "low_ordered_trigram_recall", "output_source_ratio"):
            with self.subTest(rule=rule):
                line, record = evidence_for(report, rule)
                self.assertIn(f"rule={rule} ", line)
                self.assertIsNotNone(record["offset"])
                self.assertEqual(source[record["offset"]:][:SPAN_CHARS],
                                 record["span"])

    def test_introduced_characters_name_the_row_and_the_characters(self):
        for rule, character in (("unsupported_cyrillic", "д"),
                                ("unsupported_unicode_character", "é")):
            with self.subTest(rule=rule):
                rows = [TRUTH[0], spoken(DAWN.replace("dawn", "d" + character + "wn")), TRUTH[2]]
                report = validate_segment_quality(SOURCE, rows)
                self.assert_line(report, rule, entry=2, entry_type="SPOKEN", span=character,
                                 offset=None)

    def test_unsupported_duplicate_names_the_repeated_row(self):
        rows = [*TRUTH, narrator(WIND)]
        report = validate_segment_quality(SOURCE, rows)
        self.assert_line(report, "source_unsupported_duplicate", entry=4, entry_type="NARRATOR",
                         span=WIND, offset=SOURCE.index(WIND))

    def test_unresolved_source_cut_names_the_chunk_end(self):
        cut = {"code": "unresolved_source_cut", "message": "The next chunk continues this destination."}
        report = validate_segment_quality(SOURCE, TRUTH, source_cut=cut)
        offset = len(SOURCE) - SPAN_CHARS
        self.assert_line(report, "unresolved_source_cut", entry=None, entry_type=None,
                         span=SOURCE[offset:], offset=offset)

    def test_literal_source_word_mismatch(self):
        params = LLMGenParams(segmentation="llm", literal_source_preserving=True)
        rows = [TRUTH[0], spoken("We leave at sunrise,"), TRUTH[2]]
        report = tp.validate_segment_for_params(SOURCE, rows, params)
        line, record = evidence_for(report, "literal_source_word_mismatch")
        self.assertIn(logged_span("dawn"), line)
        self.assertEqual(len(report["findings"]), len(report["rejection_evidence"]))

    def test_span_is_cut_to_eighty_characters(self):
        long_row = "Mara " * 40
        evidence = pass_quality.get_segment_finding_evidence(
            long_row, [{"type": "SPOKEN", "text": long_row}],
            {"code": "quote_region_misclassified", "entry_number": 1})
        self.assertEqual(SPAN_CHARS, pass_quality.SEGMENT_EVIDENCE_SPAN_CHARS)
        self.assertEqual(SPAN_CHARS, len(evidence["span"]))

    def test_evidence_never_reaches_the_model(self):
        rows = [TRUTH[0], narrator(DAWN), TRUTH[2]]
        report = validate_segment_quality(SOURCE, rows)
        self.assertTrue(report["rejection_evidence"])
        without = {key: value for key, value in report.items() if key != "rejection_evidence"}
        self.assertEqual(_build_retry_feedback_message(without), _build_retry_feedback_message(report))


def scripted_client(rows):
    def create(**_kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(rows)), finish_reason="stop")], usage=None)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


class SegmentLogLineTests(unittest.TestCase):
    def test_regex_salvage_logs_each_rejected_row(self):
        out = io.StringIO()
        rows = [spoken(LAMP), narrator(DAWN), narrator(WIND)]
        # Normal JSON repair already extracts complete objects. Force only
        # that parser to fail so the last-resort extractor and gate run.
        with patch_family((badigadi_json_repair, generate_script), 'get_json_array_parse_result', return_value=(None, {"method": "unparsed"})), contextlib.redirect_stdout(out):
            result = tp.segment_chunk(scripted_client(rows), "m", SOURCE,
                                      LLMGenParams(segmentation="llm"), max_retries=0)
        self.assertEqual([], result)
        lines = out.getvalue().splitlines()
        warning = lines.index("Regex-salvaged response failed quality validation: "
                              "quote_region_misclassified, quote_region_misclassified")
        self.assertEqual([
            "  Rejected by rule=unquoted_must_be_narrator check=quote_region_misclassified "
            f"entry=1 type=SPOKEN offset=0 {logged_span(LAMP)}",
            "  Rejected by rule=quoted_must_be_spoken check=quote_region_misclassified "
            f"entry=2 type=NARRATOR offset={SOURCE.index(DAWN)} {logged_span(DAWN)}",
        ], [line for line in lines[warning + 1:] if "Rejected by" in line])

    def test_the_failed_validation_warning_is_followed_by_the_rule_line(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            tp.segment_chunk(scripted_client([TRUTH[0], narrator(DAWN), TRUTH[2]]), "m", SOURCE,
                             LLMGenParams(max_tokens=2000, temperature=0.1, segmentation="llm"),
                             max_retries=0)
        lines = out.getvalue().splitlines()
        warning = next(i for i, line in enumerate(lines)
                       if line.startswith("Warning: SEGMENT failed quality validation"))
        self.assertEqual(
            f'  Rejected by rule=quoted_must_be_spoken check=quote_region_misclassified '
            f'entry=2 type=NARRATOR offset={SOURCE.index(DAWN)} {logged_span(DAWN)}',
            lines[warning + 1])


SAVED_PATH = "/srv/tester/books/saved-source.txt"
LIVE_PATH = "/srv/tester/books/other-source.txt"
IDENTITY_DETAIL = ("The recovery artifacts do not belong to the same saved run; "
                   "the checkpoint was preserved. Start a new run.")
# A spec with no `settings` member names no Setup row (#2760).
SETUP_FALLBACK_DETAIL = ("Setup changed after this run started: other run settings. Restore those "
                         "settings to resume, or click Start over. The checkpoint was preserved.")


def hashed(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()[:12]


class RefusalLogCase(unittest.TestCase):
    """Runs one refusal with the diagnostics and task logs in a temporary root."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.callback(lambda: __import__("shutil").rmtree(self.root, ignore_errors=True))
        stack.enter_context(patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": self.root}))
        stack.enter_context(patch.object(core, "API_LOG_DIR", self.root))

    def refuse(self, call, detail=IDENTITY_DETAIL):
        with self.assertRaises(HTTPException) as raised:
            call()
        self.assertEqual(409, raised.exception.status_code)
        self.assertEqual(detail, raised.exception.detail)
        path = Path(self.root, "logs", "api", "diagnostics-latest.log")
        diagnostics = path.read_text(encoding="utf-8")
        records = [json.loads(line)["run"] for line in diagnostics.splitlines()
                   if json.loads(line)["stage"] == "recovery_refused"]
        self.assertEqual(1, len(records), diagnostics)
        log = Path(self.root, "script-latest.log").read_text(encoding="utf-8")
        for text in (diagnostics, log):
            self.assertNotIn("/srv/tester", text)
        return records[0], log.splitlines()[-1]

    def assert_refusal(self, call, field, expected, found, refusal="identity", **kwargs):
        record, line = self.refuse(call, **kwargs)
        self.assertEqual({"refusal": refusal, "field": field, "expected": expected, "found": found},
                         record)
        shown = lambda value: json.dumps(value) if not isinstance(value, str) else value
        self.assertEqual(f"# recovery_refused refusal={refusal} field={field} "
                         f"expected={shown(expected)} found={shown(found)}", line)


class IdentityValueTests(unittest.TestCase):
    def test_prefixes_hide_paths_and_text(self):
        self.assertEqual("a" * 12, ruijerd_skip_source_check.get_identity_prefix("a" * 64))
        self.assertEqual(hashed(SAVED_PATH), ruijerd_skip_source_check.get_identity_prefix(SAVED_PATH))
        self.assertEqual(hashed({"b": 1, "a": "x"}), ruijerd_skip_source_check.get_identity_prefix({"a": "x", "b": 1}))
        self.assertEqual((None, True, 7), tuple(map(ruijerd_skip_source_check.get_identity_prefix, (None, True, 7))))

    def test_difference_names_identifier_members_only(self):
        self.assertEqual(("selection.book_token", "t1", "t2"), ruijerd_skip_source_check.get_identity_difference(
            "selection", {"book_token": "t1", "source_sha256": "a"}, {"book_token": "t2", "source_sha256": "a"}))
        self.assertEqual(("chunk_digests.1", "b", "c"),
                         ruijerd_skip_source_check.get_identity_difference("chunk_digests", ["a", "b"], ["a", "c"]))
        names = ({"Mara": 1}, {"Mara": 2})
        self.assertEqual(("cast", *names), ruijerd_skip_source_check.get_identity_difference("cast", *names))

    def test_a_failed_log_write_never_changes_the_refusal(self):
        with patch.object(ruijerd_skip_source_check, "record_run_event", side_effect=RuntimeError("sink")), \
                patch.object(ruijerd_skip_source_check, "report_diagnostic_sink_failure") as reported:
            with self.assertRaises(HTTPException) as raised:
                script._refuse_recovery_identity(field="run_id", expected="a", found="b")
        self.assertEqual(IDENTITY_DETAIL, raised.exception.detail)
        self.assertEqual("sink", str(reported.call_args.args[0]))


SAVED_SELECTION = {"source_path": SAVED_PATH, "source_sha256": "a" * 64, "book_token": "token-one"}


class SelectionRefusalTests(RefusalLogCase):
    def check(self, key, live_value, expected, found):
        live = dict(SAVED_SELECTION, **{key: live_value})
        state = {"input_file_path": SAVED_PATH, "script_generation_selection": SAVED_SELECTION}
        with patch_family(SCRIPT_ROUTER_FAMILY, "capture_generation_selection", return_value=live):
            self.assert_refusal(lambda: ruijerd_script_recovery_admission._ensure_current_recovery_selection(state),
                                f"selection.{key}", expected, found)

    def test_source_hash(self):
        self.check("source_sha256", "b" * 64, "a" * 12, "b" * 12)

    def test_book_token(self):
        self.check("book_token", "token-two", hashed("token-one"), hashed("token-two"))

    def test_upload_path(self):
        self.check("source_path", LIVE_PATH, hashed(SAVED_PATH), hashed(LIVE_PATH))


class ReceiptAndRunRefusalTests(RefusalLogCase):
    def test_receipt_digest_in_book_state(self):
        state = {run_spec_receipt.STATE_DIGEST: "d" * 64}
        with patch.object(script.run_spec_receipt, "load_receipt", return_value={"sha256": "c" * 64}):
            self.assert_refusal(lambda: script._load_recovery_receipt(state), "receipt.sha256",
                                "d" * 12, "c" * 12)

    def test_missing_receipt(self):
        state = {run_spec_receipt.STATE_DIGEST: "d" * 64}
        with patch.object(script.run_spec_receipt, "load_receipt", return_value=None):
            self.assert_refusal(lambda: script._load_recovery_receipt(state), "receipt.sha256",
                                "d" * 12, None)

    def test_run_id(self):
        state = {"script_generation_run_id": "e" * 32}
        missing = str(Path(self.root, "missing.json"))
        with patch_family(SCRIPT_ROUTER_FAMILY, "three_pass_manifest_path", return_value=missing):
            self.assert_refusal(lambda: script._get_recovery_provenance(None, None, state, {"run_id": "f" * 32}),
                                "run_id", hashed("f" * 32), hashed("e" * 32))


PREPARED = "Mara set down the lamp. The wind rose over the hill."
OPTIONS = {"strip_front_matter": True, "cast_sha256": None}
SPEC = {"chunk_size": 3000, "params": {"segmentation": "auto"}}
FINGERPRINT = {"model_name": "local-model", "settings_sha256": "5" * 64}


class VerifiedSourceRefusalTests(RefusalLogCase):
    """Each field get_receipt_mismatch compares is named when the receipt disagrees."""

    def run_check(self, *, state_selection=None, source_path=SAVED_PATH, prepared=PREPARED,
                  options=OPTIONS, fingerprint=FINGERPRINT, chunk_count=4, spec=SPEC):
        receipt = run_spec_receipt.build_receipt(
            book_token="token-one", source_path=SAVED_PATH, source_sha256="a" * 64,
            prepared_sha256=hashlib.sha256(PREPARED.encode()).hexdigest(), options=OPTIONS,
            settings={}, fingerprint=FINGERPRINT, chunk_count=4, run_id="e" * 32, spec=SPEC)
        state = {"input_file_path": source_path, "script_generation_options": options,
                 "script_generation_selection": state_selection or dict(SAVED_SELECTION),
                 "script_generation_run_id": "e" * 32}
        recomputed = {"fingerprint": fingerprint, "chunk_count": chunk_count, "spec": spec}

        def call():
            with patch_family(SCRIPT_ROUTER_FAMILY, "get_prepared_source", return_value=(prepared, None)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "resolve_authoritative_run_spec", return_value=recomputed):
                return ruijerd_script_recovery_admission._get_verified_recovery_source(state, receipt)
        return call

    def test_each_receipt_field(self):
        self.assertEqual(PREPARED, self.run_check()()[0])
        self.assertFalse(Path(self.root, "script-latest.log").exists())
        prepared = PREPARED.replace("lamp", "lantern")
        for kwargs, field, expected, found in (
                ({"state_selection": dict(SAVED_SELECTION, book_token="token-two")},
                 "receipt.book_token", hashed("token-one"), hashed("token-two")),
                ({"source_path": LIVE_PATH}, "receipt.source_path_sha256",
                 hashlib.sha256(SAVED_PATH.encode()).hexdigest()[:12],
                 hashlib.sha256(LIVE_PATH.encode()).hexdigest()[:12]),
                ({"state_selection": dict(SAVED_SELECTION, source_sha256="b" * 64)},
                 "receipt.source_sha256", "a" * 12, "b" * 12),
                ({"prepared": prepared}, "receipt.prepared_text_sha256",
                 hashlib.sha256(PREPARED.encode()).hexdigest()[:12],
                 hashlib.sha256(prepared.encode()).hexdigest()[:12]),
                ({"options": dict(OPTIONS, strip_front_matter=False)},
                 "receipt.options.strip_front_matter", True, False),
                ({"fingerprint": dict(FINGERPRINT, settings_sha256="6" * 64)},
                 "receipt.fingerprint.settings_sha256", "5" * 12, "6" * 12),
                ({"chunk_count": 5}, "receipt.chunk_count", 4, 5),
                ({"spec": dict(SPEC, chunk_size=2000)}, "receipt.spec.chunk_size", 3000, 2000)):
            # #2760: a changed spec is a Setup change, with its own message.
            refusal = "setup" if field.startswith("receipt.spec") else "identity"
            detail = SETUP_FALLBACK_DETAIL if refusal == "setup" else IDENTITY_DETAIL
            with self.subTest(field=field):
                for name in ("script-latest.log", "logs/api/diagnostics-latest.log"):
                    Path(self.root, name).unlink(missing_ok=True)
                self.assert_refusal(self.run_check(**kwargs), field, expected, found,
                                    refusal=refusal, detail=detail)

    def test_receipt_schema_and_seal(self):
        receipt = run_spec_receipt.build_receipt(
            book_token="t", source_path=SAVED_PATH, source_sha256="a" * 64, prepared_sha256="b" * 64,
            options={}, settings={}, fingerprint={}, chunk_count=1, run_id="e" * 32)
        arguments = dict(book_token="t", source_path=SAVED_PATH, source_sha256="a" * 64,
                         prepared_sha256="b" * 64, options={}, fingerprint={}, chunk_count=1)
        self.assertIsNone(run_spec_receipt.get_receipt_mismatch(receipt, **arguments))
        # N6: get_receipt_mismatch is the one receipt decision; the boolean wrapper is gone.
        self.assertFalse(hasattr(run_spec_receipt, "verify_receipt"))
        mismatch = run_spec_receipt.get_receipt_mismatch(dict(receipt, schema=0), **arguments)
        self.assertEqual({"field": "receipt.schema", "expected": run_spec_receipt.SCHEMA, "found": 0},
                         mismatch)
        mismatch = run_spec_receipt.get_receipt_mismatch(dict(receipt, sha256="0" * 64), **arguments)
        self.assertEqual(("receipt.sha256", "0" * 64, receipt["sha256"]),
                         (mismatch["field"], mismatch["expected"], mismatch["found"]))
        self.assert_refusal(lambda: script._refuse_recovery_receipt_mismatch(mismatch),
                            "receipt.seal", "0" * 12, receipt["sha256"][:12])


class BoundaryGuardRefusalTests(RefusalLogCase):
    """The publication guard compares the admission snapshot with live state."""

    def guard(self, *, admitted_digest="c" * 64, **changes):
        config = Path(self.root, "config.json")
        config.write_text("{}", encoding="utf-8")
        state = {"book_generation": 3, "script_generation_selection": dict(SAVED_SELECTION),
                 "input_file_path": SAVED_PATH, "script_generation_options": dict(OPTIONS)}
        snapshot = {"receipt_sha256": admitted_digest, "book_generation": 3,
                    "selection": dict(SAVED_SELECTION), "source_path": SAVED_PATH,
                    "options": dict(OPTIONS),
                    "config_sha256": hashlib.sha256(b"{}").hexdigest(),
                    "source_sha256": "a" * 64, "cast_sha256": "7" * 64, "task_running": False}
        live = {"receipt": {"sha256": "c" * 64}, "source_sha256": "a" * 64, "cast_sha256": "7" * 64,
                "running": False}
        for key, value in changes.items():
            if key in live:
                live[key] = value
            else:
                state[key] = value
        digests = {SAVED_PATH: live["source_sha256"], "cast": live["cast_sha256"]}
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "get_recovery_state", return_value=state))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "_load_recovery_receipt", return_value=live["receipt"]))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(config)))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "get_run_cast_path", return_value="cast"))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "_get_regular_file_sha256", side_effect=digests.get))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "is_task_running", return_value=live["running"]))
        return ruijerd_skip_source_check._recovery_boundary_guard(snapshot)

    def test_each_snapshot_field(self):
        self.guard()()
        for changes, field, expected, found in (
                ({"admitted_digest": None}, "receipt.sha256", None, "c" * 12),
                ({"receipt": {"sha256": "d" * 64}}, "receipt.sha256", "c" * 12, "d" * 12),
                ({"book_generation": 4}, "book_generation", 3, 4),
                ({"script_generation_selection": dict(SAVED_SELECTION, source_sha256="b" * 64)},
                 "state.selection.source_sha256", "a" * 12, "b" * 12),
                ({"input_file_path": LIVE_PATH}, "source_path", hashed(SAVED_PATH), hashed(LIVE_PATH)),
                ({"script_generation_options": dict(OPTIONS, cast_sha256="8" * 64)},
                 "options.cast_sha256", None, "8" * 12),
                ({"source_sha256": "b" * 64}, "source_sha256", "a" * 12, "b" * 12),
                ({"cast_sha256": None}, "cast", "7" * 12, None),
                ({"running": True}, "task_running", False, True)):
            with self.subTest(field=field):
                for name in ("script-latest.log", "logs/api/diagnostics-latest.log"):
                    Path(self.root, name).unlink(missing_ok=True)
                self.assert_refusal(self.guard(**changes), field, expected, found)

    def test_config(self):
        guard = self.guard()
        Path(self.root, "config.json").write_text('{"changed": true}', encoding="utf-8")
        self.assert_refusal(guard, "config", hashlib.sha256(b"{}").hexdigest()[:12],
                            hashlib.sha256(b'{"changed": true}').hexdigest()[:12])


class EvidenceRefusalTests(RefusalLogCase):
    def test_changed_chunk_is_named_by_index(self):
        spec = {"chunk_digests": ["1" * 64, "2" * 64], "params": {}}
        with patch.object(ruijerd_script_recovery_admission, "get_segment_chunk_digests", return_value=["1" * 64, "3" * 64]):
            self.assert_refusal(
                lambda: script._get_verified_checkpoint_cut({"chunks_done": 1}, [], spec),
                "chunk_digests.1", "2" * 12, "3" * 12, refusal="evidence",
                detail="Saved progress could not be verified for resume; the checkpoint was preserved. "
                       "Start over discards the saved progress and starts a new run.")

    def test_a_repeated_refusal_is_logged_once_in_the_script_log(self):
        for _ in range(2):
            with self.assertRaises(HTTPException):
                script._refuse_recovery_identity(field="run_id", expected="a", found="b")
        log = Path(self.root, "script-latest.log").read_text(encoding="utf-8").splitlines()
        self.assertEqual(1, len(log))


DETAILS = {
    "identity": IDENTITY_DETAIL,
    "evidence": ("Saved progress could not be verified for resume; the checkpoint was preserved. "
                 "Start over discards the saved progress and starts a new run."),
    "proof": "The failed batch source could not be verified; the checkpoint was preserved. Start a new run.",
    "destination": ("The failed batch does not map to unique saved rows; the checkpoint was preserved. "
                    "Start a new run."),
    "shape": ("The recovered checkpoint does not match the saved run shape; "
              "the checkpoint was preserved. Start a new run."),
}
_ONLY_FIELD = object()


class TableRefusalCase(RefusalLogCase):
    """Each row changes one input and names the refusal kind, field, expected and found."""

    def clear_logs(self):
        for name in ("script-latest.log", "logs/api/diagnostics-latest.log"):
            Path(self.root, name).unlink(missing_ok=True)

    def assert_named(self, call, field, expected=_ONLY_FIELD, found=_ONLY_FIELD, refusal="identity"):
        self.clear_logs()
        record, line = self.refuse(call, DETAILS[refusal])
        wanted = {"refusal": refusal, "field": field}
        shown = f"# recovery_refused refusal={refusal} field={field}"
        if expected is not _ONLY_FIELD:
            wanted.update(expected=expected, found=found)
            show = lambda value: value if isinstance(value, str) else json.dumps(value)
            shown += f" expected={show(expected)} found={show(found)}"
        self.assertEqual(wanted, record)
        self.assertEqual(shown, line)

    def assert_table(self, run, baseline, rows):
        """`run(case)` must accept the baseline, then refuse each changed row as named."""
        run(baseline())
        for change, field, *values in rows:
            refusal = values.pop() if len(values) in (1, 3) else "identity"
            with self.subTest(field=field, refusal=refusal):
                case = baseline()
                change(case)
                self.assert_named(lambda: run(case), field, *values, refusal=refusal)


class SiblingRefusalTests(TableRefusalCase):
    """Every refusal helper writes a recovery_refused record of its own kind (F1)."""

    def test_each_helper_records_its_kind(self):
        for helper, refusal in ((ruijerd_skip_source_check._refuse_recovery_proof, "proof"),
                                (ruijerd_script_recovery_admission._refuse_recovery_destination, "destination"),
                                (ruijerd_script_recovery_admission._refuse_recovery_shape, "shape"),
                                (script._refuse_recovery_identity, "identity"),
                                (script._refuse_recovery_evidence, "evidence")):
            with self.subTest(refusal=refusal):
                self.assert_named(lambda: helper(field="sample.member", expected=1, found=2),
                                  "sample.member", 1, 2, refusal=refusal)

    def test_a_real_call_site_of_each_kind(self):
        failed = {"pass": "attribute", "indices": [0], "entries": [spoken("We leave at dawn,")]}
        with patch.object(ruijerd_script_recovery_admission, "_worker_reopens", return_value=False):
            self.assert_named(lambda: ruijerd_script_recovery_admission.ensure_recovered_checkpoint_shape({}, None, 1),
                              "checkpoint.reopen", refusal="shape")
        self.assert_named(lambda: ruijerd_script_recovery_admission.get_pass2_recovery_destination(
            {"failed": failed, "named": None}, failed["entries"]), "checkpoint.named.shape",
            refusal="destination")
        self.assert_named(lambda: ruijerd_script_recovery_admission.get_pass2_recovery_source(
            {"failed": {"pass": "attribute", "entries": []}, "segmented": []}),
            "checkpoint.failed.entries.text", refusal="proof")


CAST_BYTES = b'{"alias_groups": []}'
CAST = hashlib.sha256(CAST_BYTES).hexdigest()
OTHER_CAST = "9" * 64
RUN_FP = {"model_name": "model-one", "source_sha256": "1" * 64, "settings_sha256": "2" * 64}
CHUNKS = ["Mara set down the lamp.", "We leave at dawn, she said."]


def _row(path, value):
    """-> a change that sets one nested member of the case: ('checkpoint', 'failed', 'pass')."""
    def change(case):
        target = case
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return change


class AdmissionRefusalTests(TableRefusalCase):
    def test_checkpoint_and_failed_unit_shape(self):
        attribute = {"pass": "attribute", "entries": [spoken(DAWN)], "indices": [0]}
        ruijerd_script_recovery_admission._ensure_checkpoint_admission_shape({"stage": "attribute_failed", "failed": attribute})
        for checkpoint, field, *values in (
                ([], "checkpoint.shape"),
                ({"stage": 1}, "checkpoint.stage"),
                ({"stage": "segment_failed", "failed": attribute}, "checkpoint.failed.pass",
                 hashed("segment"), hashed("attribute"))):
            with self.subTest(field=field):
                self.assert_named(partial(ruijerd_script_recovery_admission._ensure_checkpoint_admission_shape, checkpoint),
                                  field, *values)
        for changes, field in (
                ({"chunk": 0}, "chunk.shape"),
                ({"pass": "unknown"}, "pass.shape"),
                ({"chunk": 1}, "chunk.unexpected"),
                ({"pass": "segment", "chunk": 1, "source": ""}, "source.shape"),
                ({"entries": []}, "entries.shape"),
                ({"entries": [{"text": DAWN}]}, "entries.type"),
                ({"pass": "instruct"}, "entries.speaker"),
                ({"roster": [" "]}, "roster.shape"),
                ({"indices": [True]}, "indices.shape")):
            with self.subTest(field=field):
                checkpoint = {"failed": dict(attribute, **changes)}
                self.assert_named(partial(ruijerd_script_recovery_admission._ensure_failed_unit_shape, checkpoint),
                                  "checkpoint.failed." + field, refusal="evidence")

    def test_source_identity_and_read_errors(self):
        state = {"input_file_path": SAVED_PATH, "script_generation_selection": SAVED_SELECTION,
                 "script_generation_options": OPTIONS}
        with patch_family(SCRIPT_ROUTER_FAMILY, "get_prepared_source", side_effect=OSError):
            for changes, field in (({"script_generation_selection": {}}, "selection.shape"),
                                   ({"script_generation_options": []}, "options.shape"),
                                   ({}, "prepared_source.read")):
                with self.subTest(field=field):
                    self.assert_named(partial(ruijerd_script_recovery_admission._get_verified_recovery_source,
                                              dict(state, **changes), None), field)
        with patch_family(SCRIPT_ROUTER_FAMILY, "_read_selection_state", side_effect=ValueError):
            self.assert_named(script.get_recovery_state, "state", refusal="proof")
        with patch.object(run_spec_receipt, "load_receipt", side_effect=ValueError):
            self.assert_named(lambda: script._load_recovery_receipt(state), "receipt.read")
        with patch_family(SCRIPT_ROUTER_FAMILY, "capture_generation_selection", side_effect=OSError), \
                patch_family(SCRIPT_ROUTER_FAMILY, "get_recovery_state", return_value=state), \
                patch_family(SCRIPT_ROUTER_FAMILY, "get_recovery_admission",
                             return_value=(None, {"failed": {"pass": "attribute"}})):
            for call in (lambda: ruijerd_script_recovery_admission._ensure_current_recovery_selection(state),
                         ruijerd_script_recovery_admission.ensure_recovery_selection_unchanged,
                         lambda: script._require_failed_unit(None)):
                self.assert_named(call, "selection.read")
        self.assert_named(lambda: script.get_native_checkpoint_plan(
            {"fingerprint": {"auto_quote_policy": "unknown"}}), "checkpoint.fingerprint.plan")

    def test_interrupted_legacy_evidence(self):
        checkpoint = {"stage": "segment", "fingerprint": RUN_FP}
        state = {"script_generation_run_id": RUN_ID, "script_generation_selection": SAVED_SELECTION,
                 "script_generation_options": OPTIONS, "input_file_path": SAVED_PATH,
                 "script_generation_input_file": SAVED_PATH}
        verified = {"fingerprint": RUN_FP, "chunk_count": 1, "spec": SPEC}
        path = Path(self.root, "checkpoint.json")
        path.write_text("{", encoding="utf-8")

        def read():
            return script._get_interrupted_legacy_cut(checkpoint, state)

        with patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(Path(self.root, "script.json"))), \
                patch_family(SCRIPT_ROUTER_FAMILY, "three_pass_checkpoint_path", return_value=str(path)), \
                patch_family(SCRIPT_ROUTER_FAMILY, "capture_generation_selection", return_value=SAVED_SELECTION), \
                patch.object(ruijerd_script_recovery_admission, "_get_verified_recovery_source", return_value=(PREPARED, verified)):
            self.assert_named(read, "checkpoint.read")
            path.write_text(json.dumps(checkpoint), encoding="utf-8")
            self.assert_named(read, "checkpoint.invalid", refusal="evidence")
            with patch.object(ruijerd_script_recovery_admission, "validate_three_pass_checkpoint"), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "_get_admitted_chunk_records", return_value=[]), \
                    patch.object(ruijerd_script_recovery_admission, "get_interrupted_checkpoint_cut", side_effect=ValueError):
                self.assert_named(read, "checkpoint.segmented.cut", refusal="evidence")


class Pass2RefusalTests(TableRefusalCase):
    def test_prepared_source_proof(self):
        digest = hashlib.sha256(PREPARED.encode()).hexdigest()

        def read(value):
            return ruijerd_script_recovery_admission.get_pass2_recovery_source({"fingerprint": {"source_sha256": value}})

        with patch_family(SCRIPT_ROUTER_FAMILY, "get_recovery_state", return_value={}), \
                patch.object(ruijerd_script_recovery_admission, "get_source_preparation", return_value=(SAVED_PATH, False)), \
                patch_family(SCRIPT_ROUTER_FAMILY, "get_prepared_source", return_value=(PREPARED, None)) as prepare:
            self.assertEqual(PREPARED, read(digest))
            self.assert_named(lambda: read("bad"), "fingerprint.source_sha256", refusal="proof")
            self.assert_named(lambda: read("a" * 64), "prepared_source", "a" * 12, digest[:12], "proof")
            prepare.side_effect = OSError
            self.assert_named(lambda: read(digest), "prepared_source.read", refusal="proof")

    def test_destination_fields(self):
        frozen = [spoken(DAWN)]
        self.assert_table(lambda case: ruijerd_script_recovery_admission.get_pass2_recovery_destination(case, frozen),
                          lambda: {"failed": {"indices": [0]}, "segmented": frozen, "named": [None],
                                   "fingerprint": RUN_FP}, [
            (_row(("failed", "indices"), [1]), "checkpoint.failed.indices.destination", "destination"),
            (_row(("failed",), {}), "checkpoint.failed.indices.missing", "destination"),
            (_row(("segmented",), []), "checkpoint.segmented.range", "destination"),
            (_row(("segmented",), [narrator(DAWN)]), "checkpoint.segmented.row", "destination"),
            (_row(("named",), [{"speaker": "MARA"}]), "checkpoint.named.occupied", "destination"),
        ])

    def test_failed_roster_and_entry_evidence(self):
        self.assert_named(lambda: ruijerd_script_recovery_admission.get_pass2_recovery_evidence({"failed": {"roster": [1]}}),
                          "checkpoint.failed.roster.type", refusal="evidence")
        self.assert_named(lambda: ruijerd_script_recovery_admission.ensure_pass2_evidence_shape([spoken(DAWN)], [{"n": 0}]),
                          "entries.evidence", refusal="evidence")

    def test_injection_refuses_malformed_rows_before_publication(self):
        for stage, row, field in (("segment", {"type": "SPOKEN", "text": 1}, "entries.pass1"),
                                  ("attribute", {"n": True, "speaker": "MARA"}, "entries.pass2")):
            request = script.InjectSegmentationRequest(entries=[row])
            admission = ({"failed": {"pass": stage}}, None, {})
            with self.subTest(stage=stage), patch_family(SCRIPT_ROUTER_FAMILY, "_require_failed_unit",
                                                        return_value=admission):
                self.assert_named(partial(asyncio.run, script.generate_script_inject(request)),
                                  field, refusal="evidence")


class IdentityPairRefusalTests(TableRefusalCase):
    """ensure_recovery_identity_pair names every field it compares (F1).

    Provenance, source verification and the chunker are stubbed so each row
    reaches its own comparison; the baseline is accepted.
    """

    def baseline(self, stage="attribute"):
        binding = {"primary_model": "model-one", "failover_model": None}
        manifest = {"failed_pass": stage, "primary_model": "model-one",
                    "telemetry": {"model_name": "model-one", "cast": {"sha256": CAST}},
                    "fingerprint": dict(RUN_FP),
                    "chunks": [{"resolution": "clean"}, {"resolution": "clean"}]}
        checkpoint = {"stage": f"{stage}_failed", "fingerprint": dict(RUN_FP), "model_binding": binding,
                      "resolutions": ["clean", "clean"], "annotated": []}
        if stage == "segment":
            checkpoint.update(chunks_done=1, segmented=[narrator(CHUNKS[0])], named=[], failed={
                "pass": "segment", "chunk": 2, "source": CHUNKS[1], "quoted_must_be_spoken": True,
                "unquoted_must_be_narrator": True, "attempts": []})
            manifest.update(failed_chunk=2, progress={
                "chunks_total": 2, "chunks_attempted": 1, "chunks_completed": 1,
                "segmented_entries": 1, "attributed_entries": 0, "instructed_entries": 0})
        else:
            segmented = [narrator(CHUNKS[0]), spoken("We leave at dawn,")]
            named = [{"text": CHUNKS[0], "speaker": "NARRATOR"}, None]
            entries = [spoken("We leave at dawn,")]
            if stage == "instruct":
                named[1] = {"text": "We leave at dawn,", "speaker": "MARA"}
                entries = [dict(named[1])]
                checkpoint["annotated"] = [dict(named[0], instruct="Calm.")]
            checkpoint.update(chunks_done=2, segmented=segmented, named=named, failed={
                "pass": stage, "indices": [1], "entries": entries, "attempts": [],
                **({"cast_sha256": CAST} if stage == "attribute" else {})})
            manifest["progress"] = {
                "chunks_total": 2, "chunks_attempted": 2, "chunks_completed": 2,
                "segmented_entries": 2, "attributed_entries": sum(row is not None for row in named),
                "instructed_entries": len(checkpoint["annotated"])}
        return {"checkpoint": checkpoint, "manifest": manifest, "state": {"input_file_path": SAVED_PATH},
                "receipt": {"fingerprint": dict(RUN_FP), "chunk_count": 2}, "provenance": "current",
                "spec": {"secondary_model": None, "cast_sha256": CAST,
                         "params": {"quoted_must_be_spoken": True, "unquoted_must_be_narrator": True}},
                "allow_retry_only": True, "cast": CAST_BYTES, "artifact": None,
                "legacy_shape": True, "validate": None}

    def run_pair(self, case):
        cast_path = Path(self.root, "script_run_cast.json")
        cast_path.unlink(missing_ok=True)
        if case["cast"] is not None:
            cast_path.write_bytes(case["cast"])
        recomputed = {"fingerprint": dict(RUN_FP), "chunk_count": 2, "spec": case["spec"]}
        artifact = case["manifest"] if case["artifact"] is None else case["artifact"]
        with ExitStack() as stack:
            for name, value in (("_load_recovery_receipt", {"return_value": case["receipt"]}),
                                ("_get_recovery_provenance", {"return_value": case["provenance"]}),
                                ("_strict_artifact", {"return_value": artifact}),
                                ("_get_verified_recovery_source", {"return_value": ("", recomputed)}),
                                ("_get_admitted_chunk_records",
                                 {"return_value": [{"text": text} for text in CHUNKS]}),
                                ("_get_verified_checkpoint_cut", {"return_value": None}),
                                ("get_run_cast_path", {"return_value": str(cast_path)}),
                                ("_ensure_current_recovery_selection", {"return_value": None}),
                                ("_is_legacy_recovery_shape", {"return_value": case["legacy_shape"]}),
                                ("validate_three_pass_checkpoint", {"side_effect": case["validate"]})):
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, name, **value))
            return script.ensure_recovery_identity_pair(
                case["checkpoint"], case["manifest"], case["state"],
                allow_retry_only=case["allow_retry_only"])

    def test_unreadable_pair_artifacts(self):
        case = self.baseline()
        with patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(Path(self.root, "script.json"))), \
                patch_family(SCRIPT_ROUTER_FAMILY, "_get_recovery_provenance", return_value="legacy"), \
                patch_family(SCRIPT_ROUTER_FAMILY, "_load_recovery_receipt", return_value=None):
            def check():
                script.ensure_recovery_identity_pair(case["checkpoint"], case["manifest"], case["state"])

            path = Path(tp.three_pass_checkpoint_path(script.SCRIPT_PATH))
            path.write_text("{", encoding="utf-8")
            self.assert_named(check, "checkpoint.read")
            path.write_text(json.dumps(case["checkpoint"]), encoding="utf-8")
            Path(tp.three_pass_manifest_path(script.SCRIPT_PATH)).write_text("{", encoding="utf-8")
            self.assert_named(check, "manifest.read")

    def test_attribute_failure_fields(self):
        other_fp = dict(RUN_FP, settings_sha256="3" * 64)

        def legacy(change=None):
            def apply(case):
                case["receipt"] = None
                if change:
                    change(case)
            return apply

        def set_all(*changes):
            def apply(case):
                for change in changes:
                    change(case)
            return apply

        def pending(case):
            case["provenance"] = "pending"

        self.assert_table(self.run_pair, self.baseline, [
            (_row(("checkpoint", "x"), float("nan")), "checkpoint.nonfinite"),
            (_row(("manifest", "x"), float("inf")), "manifest.nonfinite"),
            (_row(("state", "x"), float("nan")), "state.nonfinite"),
            (legacy(_row(("manifest",), None)), "manifest.missing"),
            (legacy(_row(("artifact",), {"changed": True})), "manifest.changed"),
            (_row(("checkpoint", "failed"), "attribute"), "checkpoint.failed"),
            (_row(("checkpoint", "failed", "pass"), "instruct"), "checkpoint.failed.pass",
             hashed("attribute"), hashed("instruct")),
            (_row(("manifest", "failed_pass"), "segment"), "manifest.failed_pass",
             hashed("attribute"), hashed("segment")),
            (_row(("manifest", "failed_chunk"), 3), "manifest.failed_chunk", None, 3),
            (legacy(set_all(_row(("legacy_shape",), False), _row(("checkpoint", "fingerprint"), "fp"))),
             "checkpoint.fingerprint.legacy_shape"),
            (set_all(pending, _row(("allow_retry_only",), False)), "mode.retry_only"),
            (legacy(pending), "mode.retry_only.legacy"),
            (set_all(pending, _row(("checkpoint", "fingerprint"), "fp")), "mode.retry_only.fingerprint"),
            (set_all(pending, _row(("validate",), ValueError("invalid stage"))), "checkpoint.invalid"),
            (_row(("checkpoint", "fingerprint"), other_fp), "checkpoint.fingerprint.settings_sha256",
             "2" * 12, "3" * 12),
            (_row(("checkpoint", "fingerprint"), 7), "checkpoint.fingerprint.shape"),
            (set_all(_row(("receipt", "fingerprint", "model_name"), ""),
                     _row(("checkpoint", "fingerprint", "model_name"), "")), "fingerprint.shape"),
            (_row(("receipt", "fingerprint", "model_binding"), {"primary_model": "model-two"}),
             "fingerprint.model_binding.primary_model", hashed("model-one"), hashed("model-two")),
            (_row(("checkpoint", "fingerprint", "model_binding"), {"primary_model": "model-two"}),
             "checkpoint.fingerprint.model_binding.primary_model", hashed("model-one"),
             hashed("model-two")),
            (_row(("checkpoint", "model_binding", "failover_model"), "model-three"),
             "checkpoint.model_binding.failover_model", None, hashed("model-three")),
            (_row(("manifest", "telemetry", "model_name"), "model-two"), "manifest.telemetry.model_name",
             hashed("model-one"), hashed("model-two")),
            (_row(("manifest", "primary_model"), "model-two"), "manifest.primary_model",
             hashed("model-one"), hashed("model-two")),
            (_row(("checkpoint", "failed", "cast_sha256"), "not-a-digest"),
             "checkpoint.failed.cast_sha256.shape"),
            (_row(("manifest", "telemetry", "cast"), "cast"), "manifest.telemetry.cast"),
            (_row(("manifest", "telemetry", "cast", "sha256"), "not-a-digest"),
             "manifest.telemetry.cast.sha256"),
            (_row(("checkpoint", "failed", "cast_sha256"), OTHER_CAST), "checkpoint.failed.cast_sha256",
             CAST[:12], OTHER_CAST[:12]),
            (set_all(_row(("checkpoint", "failed", "cast_sha256"), None),
                     _row(("manifest", "telemetry", "cast"), None)), "cast.unbound", None, CAST[:12]),
            (_row(("manifest", "progress", "chunks_attempted"), 1), "manifest.progress.chunks_attempted",
             2, 1),
            (_row(("manifest", "fingerprint"), other_fp), "manifest.fingerprint.settings_sha256",
             "2" * 12, "3" * 12),
            (_row(("manifest", "recovered_units"), [{}]), "manifest.recovered_units"),
            (_row(("checkpoint", "failed", "attempts"), "none"), "checkpoint.failed.attempts", "evidence"),
            (_row(("checkpoint", "failed", "indices"), "1"), "checkpoint.failed.shape", "evidence"),
            (set_all(_row(("checkpoint", "failed", "indices"), [5])), "checkpoint.failed.indices.range",
             "evidence"),
            (_row(("checkpoint", "failed", "entries"), [spoken("We leave at noon,")]),
             "checkpoint.failed.entries", "evidence"),
            (_row(("checkpoint", "named"), [None]), "checkpoint.named.length", "evidence"),
            (set_all(_row(("checkpoint", "failed", "cast_sha256"), OTHER_CAST),
                     _row(("manifest", "telemetry", "cast", "sha256"), OTHER_CAST)),
             "spec.cast_sha256", CAST[:12], OTHER_CAST[:12]),
            (_row(("cast",), b"{}"), "cast", CAST[:12], hashlib.sha256(b"{}").hexdigest()[:12]),
            (_row(("cast",), None), "cast", CAST[:12], None),
            (_row(("manifest", "progress", "segmented_entries"), 5), "manifest.progress.segmented_entries",
             2, 5),
            (_row(("manifest", "progress", "attributed_entries"), 2),
             "manifest.progress.attributed_entries", 1, 2),
            (_row(("manifest", "progress", "chunks_completed"), 1), "manifest.progress.chunks_completed",
             2, 1),
            (_row(("manifest", "chunks"), [{"resolution": "fail"}, {"resolution": "clean"}]),
             "manifest.chunks"),
        ])

    def test_segment_failure_fields(self):
        def failed_chunk(number):
            def apply(case):
                case["checkpoint"]["failed"]["chunk"] = case["manifest"]["failed_chunk"] = number
            return apply

        self.assert_table(self.run_pair, lambda: self.baseline("segment"), [
            (failed_chunk(5), "checkpoint.failed.chunk.range", "evidence"),
            (failed_chunk(1), "checkpoint.failed.chunk", 2, 1, "evidence"),
            (_row(("checkpoint", "failed", "source"), "We leave at noon."), "checkpoint.failed.source",
             hashed(CHUNKS[1]), hashed("We leave at noon."), "evidence"),
            (_row(("checkpoint", "failed", "quoted_must_be_spoken"), False),
             "checkpoint.failed.quote_controls.quoted_must_be_spoken", True, False, "evidence"),
            (_row(("manifest", "progress", "chunks_attempted"), 2), "manifest.progress.chunks_attempted",
             1, 2),
        ])

    def test_instruct_failure_fields(self):
        class CountedNames(list):
            length_reads = 0

            def __len__(self):
                self.length_reads += 1
                return super().__len__()

        # Once the lists agree in length, no per-index named range scan is needed.
        lengths = []
        for count in (1, 2):
            case = self.baseline("instruct")
            checkpoint = case["checkpoint"]
            names = checkpoint["named"] = CountedNames(checkpoint["named"])
            checkpoint["failed"].update(indices=list(range(count)), entries=names[:count])
            self.run_pair(case)
            lengths.append(names.length_reads)
        self.assertEqual(*lengths)

        def check_unchanged(case):
            before = json.dumps(case["checkpoint"])
            try:
                return self.run_pair(case)
            finally:
                self.assertEqual(before, json.dumps(case["checkpoint"]))

        self.assert_table(check_unchanged, lambda: self.baseline("instruct"), [
            # The segmented range and equal-length checks run before named indexing.
            (_row(("checkpoint", "failed", "indices"), [2]),
             "checkpoint.failed.indices.range", "evidence"),
            (_row(("checkpoint", "named"), [None]), "checkpoint.named.length", "evidence"),
            (_row(("checkpoint", "annotated"), [{}, {}, {}]), "checkpoint.annotated", "evidence"),
            (_row(("checkpoint", "failed", "entries", 0, "speaker"), "TOM"), "checkpoint.named",
             "evidence"),
            (_row(("manifest", "progress", "instructed_entries"), 0),
             "manifest.progress.instructed_entries", 1, 0),
        ])


RUN_ID = "e" * 32
RECEIPT_SHA = "c" * 64


class ProvenanceRefusalTests(TableRefusalCase):
    """_get_recovery_provenance names every field it compares (F1)."""

    def baseline(self):
        return {"checkpoint": {"stage": "attribute_failed", "fingerprint": dict(RUN_FP)},
                "manifest": {"run_id": RUN_ID, "run_spec_sha256": RECEIPT_SHA, "status": "failed",
                             "progress": {}},
                "state": {"script_generation_run_id": RUN_ID},
                "receipt": {"sha256": RECEIPT_SHA, "run_id": RUN_ID, "fingerprint": dict(RUN_FP),
                            "chunk_count": 2},
                "files": None, "bound": True, "admission": True, "validate": None,
                "fingerprint_error": None, "expect": "current"}

    def run_provenance(self, case):
        manifest_path = Path(self.root, "annotated_script.three_pass_manifest.json")
        checkpoint_path = Path(self.root, "annotated_script.three_pass_checkpoint.json")
        files = case["files"] or {"manifest": case["manifest"], "checkpoint": case["checkpoint"]}
        for path, value in ((manifest_path, files["manifest"]), (checkpoint_path, files["checkpoint"])):
            path.unlink(missing_ok=True)
            if isinstance(value, str):
                path.write_text(value, encoding="utf-8")
            elif value is not None:
                path.write_text(json.dumps(value), encoding="utf-8")
        receipt_fingerprint = ({"side_effect": case["fingerprint_error"]} if case["fingerprint_error"]
                               else {"side_effect": lambda receipt: receipt["fingerprint"]})
        with ExitStack() as stack:
            for name, value in (("three_pass_manifest_path", {"return_value": str(manifest_path)}),
                                ("three_pass_checkpoint_path", {"return_value": str(checkpoint_path)}),
                                ("get_generation_checkpoint_artifacts", {"return_value": [None]}),
                                ("_ensure_checkpoint_admission_shape", {"return_value": None}),
                                ("is_checkpoint_bound_to_spec", {"return_value": case["bound"]}),
                                ("get_receipt_checkpoint_fingerprint", receipt_fingerprint),
                                ("validate_three_pass_checkpoint", {"side_effect": case["validate"]}),
                                ("_is_admission_manifest", {"return_value": case["admission"]})):
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, name, **value))
            result = script._get_recovery_provenance(
                case["checkpoint"], case["manifest"], case["state"], case["receipt"])
        self.assertEqual(case["expect"], result)
        return result

    def test_each_field(self):
        other_fp = dict(RUN_FP, settings_sha256="3" * 64)
        incomplete = {"status": "incomplete"}

        def set_all(*changes):
            def apply(case):
                for change in changes:
                    change(case)
            return apply

        legacy = _row(("receipt",), None)
        self.assert_table(self.run_provenance, self.baseline, [
            (legacy, "manifest.run_spec_sha256.legacy", None, RECEIPT_SHA[:12]),
            (set_all(legacy, _row(("manifest",), {"run_id": RUN_ID}), _row(("bound",), False)),
             "checkpoint.run_spec_sha256.legacy"),
            (set_all(legacy, _row(("manifest",), {"run_id": "f" * 32})), "manifest.run_id",
             hashed(RUN_ID), hashed("f" * 32)),
            (_row(("state", run_spec_receipt.STATE_DIGEST), "d" * 64), "receipt.sha256",
             "d" * 12, RECEIPT_SHA[:12]),
            (lambda case: case.update(files={"manifest": case["manifest"], "checkpoint": case["checkpoint"]},
                                      manifest=None), "manifest.read"),
            (_row(("files",), {"manifest": {"run_id": RUN_ID}, "checkpoint": {}}), "manifest.changed"),
            (_row(("files",), {"manifest": "{", "checkpoint": {}}), "manifest.read"),
            (_row(("state", "script_generation_run_id"), "not-a-run-id"), "run_id.shape",
             hashed(RUN_ID), hashed("not-a-run-id")),
            (_row(("state", "script_generation_run_id"), "f" * 32), "run_id", hashed(RUN_ID),
             hashed("f" * 32)),
            (_row(("receipt", "prior_manifest_sha256"), "pin"), "receipt.prior_manifest_sha256.shape"),
            (_row(("checkpoint",), None), "checkpoint.missing"),
            (lambda case: case.update(files={"manifest": case["manifest"], "checkpoint": "{"}),
             "checkpoint.read"),
            (_row(("fingerprint_error",), KeyError("fingerprint")), "receipt.fingerprint"),
            (_row(("bound",), False), "checkpoint.run_spec_sha256"),
            (_row(("checkpoint", "fingerprint"), other_fp), "fingerprint.settings_sha256",
             "2" * 12, "3" * 12),
            (set_all(_row(("checkpoint", "stage"), "attribute"),
                     _row(("validate",), ValueError("invalid chunks_done"))), "checkpoint.invalid"),
            (set_all(_row(("manifest",), incomplete), _row(("receipt", "prior_manifest_sha256"), "8" * 64)),
             "receipt.prior_manifest_sha256", None, "8" * 12),
            (set_all(_row(("manifest",), incomplete), _row(("receipt", "manifest_at_start"), None)),
             "receipt.manifest_at_start", None, hashed("marker")),
            (set_all(_row(("manifest",), incomplete), _row(("admission",), False)),
             "manifest.admission_marker"),
            (_row(("manifest", "run_id"), "f" * 32), "manifest.run_id", hashed(RUN_ID), hashed("f" * 32)),
            (_row(("manifest", "run_spec_sha256"), "d" * 64), "manifest.run_spec_sha256",
             RECEIPT_SHA[:12], "d" * 12),
        ])

    def test_manifest_with_a_nonfinite_value(self):
        case = self.baseline()
        case["manifest"]["progress"] = {"elapsed": float("nan")}
        with patch_family(SCRIPT_ROUTER_FAMILY, "_strict_artifact", return_value=case["manifest"]):
            self.assert_named(lambda: self.run_provenance(case), "manifest.nonfinite")


class StartRouteRefusalTests(TableRefusalCase):
    """The Retry admission in start_script_generation names every field it compares (F1).

    The run is a synthetic failed attribution run admitted through the real
    route; each row changes one input the route reads.
    """

    def setUp(self):
        super().setUp()
        from tests.test_script_recovery import ATTESTED, _long_source, _write_fingerprinted_attribute_run
        from tests.test_script_recovery import _write_run_receipt
        self.output = _write_fingerprinted_attribute_run(self.root, _long_source(ATTESTED), [
            spoken("Where is he?"), narrator("asked Holmes. Watson watched the door."), spoken("Gone,")])
        state_path = Path(self.root, "state.json")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        # A real admission always records the narrator option.
        state["script_generation_options"]["first_person_narrator"] = None
        state_path.write_text(json.dumps(state), encoding="utf-8")
        _write_run_receipt(self.root, None)
        self.receipt = run_spec_receipt.load_receipt(self.root)
        self.checkpoint_path = Path(tp.three_pass_checkpoint_path(self.output))
        self.manifest_path = Path(tp.three_pass_manifest_path(self.output))
        for path, key, value in (
                (self.checkpoint_path, run_spec_receipt.CHECKPOINT_DIGEST,
                 run_spec_receipt.get_checkpoint_spec_digest(self.receipt)),
                (self.manifest_path, "run_spec_sha256", self.receipt["sha256"])):
            document = json.loads(path.read_text(encoding="utf-8"))
            document[key] = value
            path.write_text(json.dumps(document), encoding="utf-8")
        self.book = state["input_file_path"]
        self.config = Path(self.root, "config.json")
        states = {name: dict(value, running=False) for name, value in core.process_state.items()}
        stack = ExitStack()
        self.addCleanup(stack.close)
        for target, name, value in ((core, "DATA_DIR", self.root), (script, "DATA_DIR", self.root),
                                    (script, "SCRIPT_PATH", self.output),
                                    (script, "CONFIG_PATH", str(self.config)),
                                    (core, "process_state", states), (script, "process_state", states),
                                    (core, "_task_claims", {}), (core, "_gpu_leases", {})):
            if target is script:
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, name, value))
            else:
                stack.enter_context(patch.object(target, name, value))
        stack.enter_context(patch.object(core, "acquire_gpu_lock", return_value=None))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort", return_value=None))
        self.scheduled = []
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "register_claimed_background_task",
                                         side_effect=lambda *args, **kwargs: self.scheduled.append(args)))

    def retry(self, *patches):
        with ExitStack() as stack:
            for target, name, kwargs in patches:
                if target is script:
                    stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, name, **kwargs))
                else:
                    stack.enter_context(patch.object(target, name, **kwargs))
            try:
                return script.start_script_generation(
                    script.BackgroundTasks(), self.book,
                    script.GenerateScriptRequest(strip_front_matter=False), require_recovery=True)
            finally:
                for task, claim in list(core._task_claims.items()):
                    core.release_gpu_task_claim(task, claim["id"])

    def after_resolve(self, action):
        """Run `action(receipt)` once the route has resolved the run spec; it may replace it."""
        resolve = script.resolve_authoritative_run_spec

        def wrapped(*args, **kwargs):
            receipt = resolve(*args, **kwargs)
            if kwargs.get("verify_runtime"):
                receipt = action(receipt) or receipt
            return receipt
        return (script, "resolve_authoritative_run_spec", {"side_effect": wrapped})

    def only_in(self, function, name, value):
        """Patch `script.name` to return `value` only when `function` calls it."""
        import sys
        owner = next(mod for mod in SCRIPT_ROUTER_FAMILY if name in vars(mod))
        original = getattr(owner, name)

        def wrapped(*args, **kwargs):
            caller = sys._getframe(1)
            while caller.f_code.co_filename.endswith("mock.py"):
                caller = caller.f_back
            if caller.f_code.co_name == function:
                return value(*args, **kwargs) if callable(value) else value
            return original(*args, **kwargs)
        return (script, name, {"side_effect": wrapped})

    def get_run_files(self):
        """The run's own files, not the logs the refusals write."""
        return {path: path.read_bytes() for path in Path(self.root).rglob("*")
                if path.is_file() and "logs" not in path.parts and path.name != "script-latest.log"}

    def restore_run_files(self, files):
        for path in set(self.get_run_files()) - set(files):
            path.unlink()
        for path, data in files.items():
            path.write_bytes(data)

    def test_failed_stage_and_retry_only_detail(self):
        checkpoint = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        with patch_family(SCRIPT_ROUTER_FAMILY, "get_current_generation_checkpoint", return_value=dict(checkpoint, stage=1)):
            self.assert_named(lambda: ruijerd_script_recovery_admission._read_failure_admission(manifest), "checkpoint.stage")
        with patch.object(ruijerd_script_recovery_admission, "_read_failure_admission", return_value=(checkpoint, True, None)):
            self.assert_named(lambda: script.ensure_script_recovery_response(detail_only=True),
                              "mode.detail_only")

    def test_saved_selection_refusals(self):
        saved = script.get_recovery_state()["script_generation_selection"]
        changed = dict(saved, source_sha256="b" * 64)
        for action, call in (
                ("generation", self.retry),
                ("recovery", lambda: ruijerd_script_recovery_admission.ensure_recovery_selection_unchanged(changed))):
            with self.subTest(action=action), patch.object(
                    script_selection_binding, "capture_generation_selection", return_value=changed):
                self.clear_logs()
                self.assert_refusal(call, "selection.source_sha256", saved["source_sha256"][:12],
                                    "b" * 12, refusal="selection",
                                    detail=f"The source or book selection changed since this {action} "
                                           "started; the checkpoint was preserved.")
                self.assertEqual([], self.scheduled)

    def test_manual_recovery_checks_the_live_selection_again_before_writing(self):
        selection = script.get_recovery_state()["script_generation_selection"]
        changed = dict(selection, source_sha256="b" * 64)
        entries = [{"n": 0, "speaker": "HOLMES"}, {"n": 1, "speaker": "NARRATOR"},
                   {"n": 2, "speaker": "WATSON"}]
        before = self.get_run_files()
        for live, field, values in ((changed, "selection.source_sha256",
                                     (selection["source_sha256"][:12], "b" * 12)),
                                    (OSError, "selection.read", ())):
            def capture(*args, live=live, **kwargs):
                if live is OSError:
                    raise OSError
                return live

            target, name, kwargs = self.only_in("apply_manual_recovery", "capture_generation_selection",
                                                capture)
            with self.subTest(field=field), patch_family(SCRIPT_ROUTER_FAMILY, name, **kwargs), \
                    patch_family(SCRIPT_ROUTER_FAMILY, "apply_book_state_locked") as publish:
                self.assert_named(lambda: script.apply_manual_recovery(
                    entries, "manual", admission_selection=selection), field, *values)
                publish.assert_not_called()
                self.assertEqual(before, {path: path.read_bytes() for path in before})

    def test_the_unchanged_run_is_admitted(self):
        self.assertEqual("resuming", self.retry()["status"])
        self.assertEqual(1, len(self.scheduled))

    def test_each_field(self):
        chunks = self.receipt["chunk_count"]
        old_config = hashlib.sha256(self.config.read_bytes()).hexdigest()
        new_config = hashlib.sha256(b'{"changed": true}').hexdigest()
        snapshot = script.get_three_pass_manifest_snapshot
        reads = []

        def manifest_snapshot(path):
            reads.append(path)
            digest, value = snapshot(path)
            return ("d" * 64, value) if len(reads) > 1 else (digest, value)

        def broken_snapshot(path):
            raise ValueError("unreadable manifest")

        manifest_text = self.manifest_path.read_text(encoding="utf-8")
        config_bytes = self.config.read_bytes()
        admitted_manifest = snapshot(self.output)[0]
        rows = [
            ([self.after_resolve(lambda receipt: dict(receipt, chunk_count=chunks + 1))],
             "receipt.chunk_count", chunks, chunks + 1),
            ([self.only_in("start_script_generation", "_get_recovery_attempt_id", "f" * 32)],
             "run_id", hashed(self.receipt["run_id"]), hashed("f" * 32)),
            ([self.after_resolve(lambda receipt: self.config.write_bytes(b'{"changed": true}') and None)],
             "config", old_config[:12], new_config[:12]),
            ([(script, "get_three_pass_manifest_snapshot", {"side_effect": broken_snapshot})],
             "manifest.read"),
            ([self.after_resolve(lambda receipt: self.manifest_path.write_text(
                manifest_text.replace('"status": "failed"', '"status": "changed"'),
                encoding="utf-8") and None)], "manifest.changed"),
            ([(script, "get_three_pass_manifest_snapshot", {"side_effect": manifest_snapshot})],
             "manifest.sha256", admitted_manifest[:12], "d" * 12),
        ]
        state_path = Path(self.root, "state.json")
        state_text = state_path.read_text(encoding="utf-8")

        def invalid_bracket_roles():
            state = json.loads(state_text)
            state["script_generation_options"]["bracket_roles"] = {"unknown": "spoken"}
            state_path.write_text(json.dumps(state), encoding="utf-8")

        def without_saved_cast(_case=None):
            state = json.loads(state_text)
            state["script_generation_options"].pop("cast_sha256")
            state_path.write_text(json.dumps(state), encoding="utf-8")

        def broken_resolve(*args, **kwargs):
            raise ValueError("unresolvable run spec")

        rows += [
            ([invalid_bracket_roles], "options.bracket_roles"),
            ([self.after_resolve(lambda receipt: self.manifest_path.write_text(
                "{", encoding="utf-8") and None)], "manifest.read"),
            ([self.only_in("guard_admission_source", "get_three_pass_manifest_snapshot",
                           broken_snapshot)], "manifest.read"),
            ([without_saved_cast, (script, "_load_recovery_receipt",
                                   {"return_value": dict(self.receipt, options=None)})],
             "receipt.options"),
            ([self.only_in("start_script_generation", "resolve_authoritative_run_spec", broken_resolve)],
             "run_spec"),
        ]
        for patches, field, *values in rows:
            with self.subTest(field=field):
                state_path.write_text(state_text, encoding="utf-8")
                for before in [item for item in patches if callable(item)]:
                    before()
                patches = [item for item in patches if not callable(item)]
                reads.clear()
                self.scheduled.clear()
                self.config.write_bytes(config_bytes)
                self.manifest_path.write_text(manifest_text, encoding="utf-8")
                self.assert_named(lambda: self.retry(*patches), field, *values)
                self.assertEqual([], self.scheduled)

    def test_every_receipt_key_is_a_known_identity_key(self):
        """N7: the receipt's own keys can be named, so a new key cannot slip past unnamed."""
        keys = set()

        def walk(value):
            if isinstance(value, dict):
                keys.update(value)
                for item in value.values():
                    walk(item)
            elif isinstance(value, list):
                for item in value:
                    walk(item)
        walk(self.receipt)
        self.assertEqual(set(), keys - ruijerd_skip_source_check._IDENTITY_KEYS)

    def test_a_setup_change_names_the_setting(self):
        """N8, the #2760 Setup case: the spec member is named, not the settings digest."""
        config = json.loads(self.config.read_text(encoding="utf-8"))
        config["generation"]["three_pass_chunk_size"] = 2000
        self.config.write_text(json.dumps(config), encoding="utf-8")
        record, line = self.refuse(self.retry, (
            "Setup changed after this run started: Step 1: text per request (was 3000, now 2000). "
            "Restore those settings to resume, or click Start over. The checkpoint was preserved."))
        self.assertEqual({"refusal": "setup", "field": "receipt.spec.chunk_size",
                          "expected": 3000, "found": 2000}, record)
        self.assertEqual("# recovery_refused refusal=setup field=receipt.spec.chunk_size "
                         "expected=3000 found=2000", line)

    def test_a_retry_without_its_checkpoint(self):
        self.checkpoint_path.unlink()
        self.manifest_path.unlink()
        self.assert_named(self.retry, "checkpoint.missing")

    def test_a_manifest_that_appears_during_admission(self):
        self.manifest_path.unlink()
        snapshot = (script, "get_three_pass_manifest_snapshot", {"return_value": ("d" * 64, None)})
        self.assert_named(lambda: self.retry(snapshot), "manifest.appeared", None, "d" * 12)

    def test_legacy_upgrade_fields(self):
        """A failed run from before receipts is upgraded on Retry; both of its checks name the field."""
        Path(run_spec_receipt.receipt_path(self.root)).unlink()
        for path, key in ((self.checkpoint_path, run_spec_receipt.CHECKPOINT_DIGEST),
                          (self.manifest_path, "run_spec_sha256")):
            document = json.loads(path.read_text(encoding="utf-8"))
            document.pop(key)
            path.write_text(json.dumps(document), encoding="utf-8")
        checkpoint = script.get_current_generation_checkpoint()
        legacy_identity = script.get_run_fingerprint_identity(checkpoint["fingerprint"])
        legacy_run = self.get_run_files()
        self.assertEqual("resuming", self.retry()["status"])
        self.assertIsNotNone(run_spec_receipt.load_receipt(self.root)["legacy_checkpoint_sha256"])
        changed = dict(legacy_identity, settings_sha256="3" * 64)
        rows = (
            ([self.only_in("start_script_generation", "get_receipt_checkpoint_fingerprint", changed)],
             "checkpoint.fingerprint.upgrade.settings_sha256",
             legacy_identity["settings_sha256"][:12], "3" * 12),
            ([self.only_in("guard_admission_source", "get_current_generation_checkpoint", {"changed": True})],
             "checkpoint.sha256", script.three_pass_run_spec.spec_digest(checkpoint)[:12],
             script.three_pass_run_spec.spec_digest({"changed": True})[:12]),
        )
        for patches, field, *values in rows:
            with self.subTest(field=field):
                self.restore_run_files(legacy_run)
                self.scheduled.clear()
                self.assert_named(lambda: self.retry(*patches), field, *values)
                self.assertEqual([], self.scheduled)


class ContinuedSpeechLocatorTests(unittest.TestCase):
    """The Auto locator skips the marks that reopen a continued speech, as the gate does (#2735)."""

    TEXT = ("“We crossed the river.\n\n“Then we rested,” Tavi said.\n\n"
            "The sign read “the Ferry” on the post. “Hurry,” Nella said.")
    TRUTH = [spoken("We crossed the river.\n\nThen we rested,"),
             narrator("Tavi said.\n\nThe sign read “the Ferry” on the post."), spoken("Hurry,"),
             narrator("Nella said.")]

    def test_a_later_flip_is_located_past_the_continued_speech(self):
        policy = tp.get_auto_quote_policy(tp.NATIVE_AUTO_QUOTE_PLAN)
        analysis = analyze_outer_quote_regions(self.TEXT, auto_quote_roles=policy)
        self.assertEqual((self.TEXT.index("“Then"),), analysis["auto_quote_continuations"])
        self.assertTrue(validate_segment_quality(self.TEXT, self.TRUTH, auto_quote_roles=policy)["passed"])
        wrong = [*self.TRUTH[:2], narrator("Hurry,"), self.TRUTH[3]]
        report = validate_segment_quality(self.TEXT, wrong, auto_quote_roles=policy)
        line, record = evidence_for(report, "auto_quote_roles")
        self.assertEqual((3, "NARRATOR", self.TEXT.index("Hurry")),
                         (record["entry_number"], record["entry_type"], record["offset"]))
        self.assertIn("entry=3 type=NARRATOR", line)
        # Without the recorded marks the walk stops at the reopening mark of entry 1.
        words = pass_quality._get_auto_span_words(self.TEXT, analysis["auto_quote_spans"])
        self.assertEqual((1, self.TEXT.index("“Then")),
                         pass_quality._get_first_role_divergence(wrong, words))


class RowOffsetTests(unittest.TestCase):
    """A row that is not verbatim is placed at its first source words (N4)."""

    def test_offsets(self):
        find = pass_quality._find_row_offset
        self.assertEqual(SOURCE.index(DAWN), find(SOURCE, DAWN))
        self.assertEqual(SOURCE.index(DAWN), find(SOURCE, "We leave at dawn she said"))
        self.assertEqual(SOURCE.index("set down"), find(SOURCE, "set down a lantern"))
        # One shared word is no evidence that the row came from the source.
        self.assertIsNone(find(SOURCE, "The ferryman pushed off."))
        self.assertIsNone(find(SOURCE, "Nothing here matches"))


    def test_a_row_is_placed_after_the_rows_before_it(self):
        # #2782: the reworded second row opens with words the first row also
        # holds. It is placed at the second copy, not at the first row's text.
        source = 'We leave at dawn, the guard said. Mara nodded. "We leave at dawn," she said.'
        rows = [narrator("We leave at dawn, the guard said. Mara nodded."), narrator("We leave at once, she said.")]
        report = validate_segment_quality(source, rows)
        line, record = evidence_for(report, "quoted_must_be_spoken")
        second = source.index('We leave at dawn,"')
        self.assertEqual((2, second), (record["entry_number"], record["offset"]))
        self.assertIn(f"entry=2 type=NARRATOR offset={second} ", line)
        self.assertEqual(0, pass_quality._find_row_offset(source, rows[1]["text"]))
        # A repeated row has no copy after the rows before it, so it points at the text it repeats.
        self.assertEqual(None, pass_quality._find_row_offset(SOURCE, WIND, len(SOURCE) - 3))

    def test_a_row_past_the_end_of_the_source_has_no_offset(self):
        # #2782: the Auto locator logs offset=none, not the chunk length.
        policy = tp.get_auto_quote_policy(tp.AUTO_QUOTE_CUT_PLAN)
        text = 'The “weatherproof” crate leaked. “Keep it dry,” Tavi said.'
        truth = [narrator("The “weatherproof” crate leaked."), spoken("Keep it dry,"), narrator("Tavi said.")]
        self.assertTrue(validate_segment_quality(text, truth, auto_quote_roles=policy)["passed"])
        for rows, number in (([*truth, narrator("Then she left.")], 4),
                             ([*truth[:2], narrator("Tavi said. Then she left.")], 3)):
            with self.subTest(number):
                report = validate_segment_quality(text, rows, auto_quote_roles=policy)
                line, record = evidence_for(report, "auto_quote_roles")
                self.assertEqual((number, None, rows[-1]["text"]),
                                 (record["entry_number"], record["offset"], record["span"]))
                self.assertIn(f"entry={number} type=NARRATOR offset=none ", line)


class ExtraTextTests(unittest.TestCase):
    def test_output_source_ratio_names_the_row_with_unsourced_words(self):
        invented = "Seven invented words never appear in this chunk at all whatsoever."
        report = validate_segment_quality(SOURCE, [*TRUTH, narrator(invented)])
        line, record = evidence_for(report, "output_source_ratio")
        self.assertEqual((4, "NARRATOR", invented, None),
                         (record["entry_number"], record["entry_type"], record["span"], record["offset"]))
        self.assertIn("entry=4 type=NARRATOR offset=none", line)
        # A repeated row is extra text too: the second copy is named.
        report = validate_segment_quality(SOURCE, [*TRUTH, narrator(WIND)])
        self.assertEqual(4, evidence_for(report, "output_source_ratio")[1]["entry_number"])
        # Missing text still points at the largest missing run.
        report = validate_segment_quality(SOURCE, [narrator(LAMP)])
        record = evidence_for(report, "output_source_ratio")[1]
        self.assertEqual((None, SOURCE.index(DAWN)), (record["entry_number"], record["offset"]))


class ContextBleedTests(unittest.TestCase):
    """The context rescue names the row that leaked from the reference context (F2)."""

    CHUNK = ("The cart creaked along the frozen road while the oxen breathed clouds of steam into the "
             "dark air. Nobody spoke until the village lights showed through the trees at the bottom "
             "of the long hill. Then the driver whistled, and the dogs in the yard began to bark at "
             "the wheels and the lantern. The innkeeper came out with a blanket over his shoulders "
             "and waved them into the warm stable. Inside, a kettle hissed on the stove, and somebody "
             "had already set out bread, cheese and two cups. They ate in silence while the snow "
             "piled up against the shutters and the fire burned low.")
    BEFORE = "The ferryman counted his coins and pushed off."

    def validate(self, rows):
        reports = []

        def call_segment(*args, validate=None, **kwargs):
            reports.append(validate(rows))
            return []
        with patch_family(THREE_PASS_FAMILY, "_call_segment", side_effect=call_segment):
            tp.segment_chunk_with_context(None, "model", self.CHUNK, self.BEFORE, "", LLMGenParams())
        return reports[0]

    def test_the_leaked_row_is_named(self):
        self.assertTrue(self.validate([narrator(self.CHUNK)])["passed"])
        report = self.validate([narrator(self.CHUNK), narrator(self.BEFORE)])
        self.assertEqual(["extra_output_run", "context_bleed"], [finding["code"] for finding in report["findings"]])
        for finding in report["findings"]:
            self.assertNotIn("entry_number", finding)
        line, record = evidence_for(report, "context_bleed")
        self.assertEqual({"rule": "context_bleed", "check": "context_bleed", "entry_number": 2,
                          "entry_type": "NARRATOR", "span": self.BEFORE, "offset": None}, record)
        self.assertEqual("  Rejected by rule=context_bleed check=context_bleed entry=2 type=NARRATOR "
                         f"offset=none {logged_span(self.BEFORE)}", line)

    def test_one_record_per_finding_when_the_gate_also_fails(self):
        report = self.validate([narrator(self.CHUNK), narrator(self.BEFORE + " " + self.BEFORE)])
        self.assertEqual(len(report["findings"]), len(report["rejection_evidence"]))
        self.assertEqual("context_bleed", report["rejection_evidence"][-1]["rule"])
        self.assertEqual(2, report["rejection_evidence"][-1]["entry_number"])

    def test_the_model_sees_the_same_retry_message(self):
        report = self.validate([narrator(self.CHUNK), narrator(self.BEFORE)])
        bare = dict(report, findings=[{key: value for key, value in finding.items() if key != "rule"}
                                      for finding in report["findings"]])
        bare.pop("rejection_evidence")
        self.assertEqual(_build_retry_feedback_message(bare), _build_retry_feedback_message(report))


class CheckpointCursorTests(TableRefusalCase):
    """The cursor check names what failed: a count out of range, or a stage past pass one (N1)."""

    def run_cut(self, checkpoint, *, prefix_matches=True):
        spec = {"chunk_digests": ["1" * 64, "2" * 64],
                "params": {"quoted_must_be_spoken": True, "unquoted_must_be_narrator": True}}
        with patch.object(ruijerd_script_recovery_admission, "get_segment_chunk_digests", return_value=spec["chunk_digests"]), \
                patch.object(ruijerd_script_recovery_admission, "_completed_prefix_matches", return_value=prefix_matches), \
                patch.object(ruijerd_script_recovery_admission, "get_spec_auto_quote_policy", return_value=False), \
                patch.object(ruijerd_script_recovery_admission, "get_checkpoint_segment_cut", return_value=None):
            return script._get_verified_checkpoint_cut(checkpoint, [{"text": "a"}, {"text": "b"}], spec)

    def test_cursor_fields(self):
        self.assertIsNone(self.run_cut({"stage": "segment", "chunks_done": 1}))
        self.assertIsNone(self.run_cut({"stage": "attribute", "chunks_done": 2}))
        self.assert_named(lambda: self.run_cut({"stage": "segment", "chunks_done": 1},
                                               prefix_matches=False), "checkpoint.segmented",
                          refusal="evidence")
        for checkpoint, field, found in (
                ({"stage": "segment", "chunks_done": 3}, "checkpoint.chunks_done.range", 3),
                ({"stage": "segment", "chunks_done": "1"}, "checkpoint.chunks_done.range", hashed("1")),
                ({"stage": "attribute", "chunks_done": 1}, "checkpoint.stage.partial_segment", 1)):
            with self.subTest(field=field, checkpoint=checkpoint):
                self.assert_named(lambda: self.run_cut(checkpoint), field, 2, found, refusal="evidence")


class FieldNameTests(TableRefusalCase):
    # Count the sites too. Reusing a shared name for a new check must fail (N2).
    SHARED = {
        "cast": (2, "the live cast file differs from the run's admitted cast"),
        "config": (2, "the live config file differs from the admitted config"),
        "checkpoint.failed.pass": (2, "the failed unit's pass differs from its stage"),
        "checkpoint.invalid": (3, "validate_three_pass_checkpoint rejects the checkpoint"),
        "checkpoint.missing": (2, "a run that must have a checkpoint has none"),
        "checkpoint.read": (3, "the checkpoint file cannot be read as strict JSON"),
        "checkpoint.stage": (2, "the stage is neither text nor absent"),
        "manifest.changed": (3, "the manifest file differs from the manifest already loaded"),
        "manifest.nonfinite": (2, "the manifest contains a nonfinite number"),
        "manifest.read": (6, "the manifest cannot be read"),
        "manifest.run_id": (2, "the manifest belongs to another attempt"),
        "prepared_source.read": (2, "the source cannot be prepared"),
        "receipt.fingerprint": (2, "the receipt fingerprint is invalid or differs"),
        "receipt.options": (2, "the receipt options are invalid or differ"),
        "receipt.sha256": (4, "the receipt differs from the saved or admitted digest"),
        "run_id": (2, "the receipt's run differs from the admitted attempt"),
        "selection": (4, "the selected book differs from the one admitted"),
        "selection.read": (4, "the selected book cannot be read"),
    }

    def test_each_check_has_its_own_field_name(self):
        names = []

        def get_local_calls(node):
            # Nested functions get their own scan, so count each refusal once.
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if isinstance(child, ast.Call):
                    yield child
                yield from get_local_calls(child)

        trees = [ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
                 for module in SCRIPT_ROUTER_FAMILY]
        for function in (node for tree in trees for node in ast.walk(tree)):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for call in get_local_calls(function):
                helper = getattr(call.func, "id", "")
                if helper in ("_strict_artifact", "record_recovery_refusal"):
                    field = call.args[1]
                elif helper.startswith("_refuse_recovery_") and helper != "_refuse_recovery_receipt_mismatch":
                    field = next(kw.value for kw in call.keywords if kw.arg == "field")
                else:
                    continue
                if isinstance(field, ast.Name) and field.id == "field":
                    # Forwarders get their names from callers. Receipt names
                    # are collected through the real dispatcher below.
                    self.assertTrue(function.name.startswith("_refuse_recovery_")
                                    or function.name == "_strict_artifact")
                elif isinstance(field, ast.IfExp):
                    names.extend([ast.literal_eval(field.body), ast.literal_eval(field.orelse)])
                elif ast.unparse(field) == "name + '.nonfinite'":
                    loop = next(node for node in ast.walk(function)
                                if isinstance(node, ast.For) and call in ast.walk(node))
                    names.extend(pair.elts[0].value + ".nonfinite" for pair in loop.iter.elts)
                elif ast.unparse(field) == "'manifest.progress.' + key":
                    counts = next(node.value for node in ast.walk(function)
                                  if isinstance(node, ast.Assign)
                                  and ast.unparse(node.targets[0]) == "expected_counts")
                    names.extend("manifest.progress." + key.value for key in counts.keys)
                else:
                    self.assertIsInstance(field, ast.Constant, ast.unparse(field))
                    self.assertIsInstance(field.value, str)
                    names.append(field.value)

        receipt = run_spec_receipt.build_receipt(
            book_token="t", source_path=SAVED_PATH, source_sha256="a" * 64, prepared_sha256="b" * 64,
            options={}, settings={}, fingerprint={}, chunk_count=1, run_id=RUN_ID)
        for key in (*run_spec_receipt.get_attempt_inputs(receipt), "receipt.sha256"):
            with patch_family(SCRIPT_ROUTER_FAMILY, "record_recovery_refusal") as log, self.assertRaises(HTTPException):
                script._refuse_recovery_receipt_mismatch({"field": key, "expected": {}, "found": {}})
            log.assert_called_once()
            names.append(log.call_args.args[1])
        shared = {name: count for name, count in Counter(names).items() if count > 1}
        self.assertEqual({key: count for key, (count, _) in self.SHARED.items()}, shared)
        self.assertNotIn("manifest", names)
        self.assertNotIn("checkpoint", names)

    def test_differences_are_named_only_by_known_keys(self):
        """N7: a key from the data never becomes part of a field name."""
        self.assertEqual(("cast", {"mara": 1}, {"mara": 2}),
                         ruijerd_skip_source_check.get_identity_difference("cast", {"mara": 1}, {"mara": 2}))
        self.assertEqual(("receipt.spec.attribution.attribute_target_chars", 0, 1500),
                         ruijerd_skip_source_check.get_identity_difference(
                             "receipt", {"spec": {"attribution": {"attribute_target_chars": 0}}},
                             {"spec": {"attribution": {"attribute_target_chars": 1500}}}))
        self.assertNotIn("mara", ruijerd_skip_source_check._IDENTITY_KEYS)

    def test_a_member_one_side_lacks_is_shown_as_absent(self):
        self.assert_named(lambda: script._refuse_recovery_identity(
            field="receipt.options", expected={"strip_front_matter": False},
            found={"strip_front_matter": False, "first_person_narrator": None}),
            "receipt.options.first_person_narrator", "absent", None)
        self.assert_named(lambda: script._refuse_recovery_identity(
            field="receipt.options", expected={"strip_front_matter": False, "first_person_narrator": None},
            found={"strip_front_matter": False}),
            "receipt.options.first_person_narrator", None, "absent")


if __name__ == "__main__":
    unittest.main()
