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
import contextlib
import hashlib
import io
import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import core
import run_spec_receipt
from fastapi import HTTPException
from routers import script

import generate_script
import pass_quality
import three_pass_generate as tp
from generate_script import LLMGenParams, _build_retry_feedback_message
from pass_quality import analyze_outer_quote_regions, validate_segment_quality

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
        self.assertIn(f"span={json.dumps(span, ensure_ascii=False)}", line)
        self.assertEqual((entry, entry_type, span, offset),
                         (record["entry_number"], record["entry_type"], record["span"],
                          record["offset"]))
        if offset is not None and offset < len(source):
            self.assertTrue(source[offset:].startswith(span[:20]), (source, offset, span))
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
        merged = f"{LAMP} {DAWN}"
        report = validate_segment_quality(SOURCE, [narrator(merged), TRUTH[2]])
        line = self.assert_line(report, "quoted_must_be_spoken", entry=1, entry_type="NARRATOR",
                                span=merged, offset=None)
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
        self.assertEqual(1, report["findings"][0]["entry_number"])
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
        row = "She smiled. Wait I forgot the keys."
        report = validate_segment_quality(chunk, [narrator(row)], quote_analysis=analysis)
        self.assert_line(report, "unverified_dash_speech", entry=1, entry_type="NARRATOR",
                         span=row, offset=None, source=chunk)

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
        self.assertIn('span="dawn"', line)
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
            f'entry=2 type=NARRATOR offset={SOURCE.index(DAWN)} span="{DAWN}"',
            lines[warning + 1])


SAVED_PATH = "/srv/tester/books/saved-source.txt"
LIVE_PATH = "/srv/tester/books/other-source.txt"
IDENTITY_DETAIL = ("The recovery artifacts do not belong to the same saved run; "
                   "the checkpoint was preserved. Start a new run.")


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
        self.assertEqual("a" * 12, script.get_identity_prefix("a" * 64))
        self.assertEqual(hashed(SAVED_PATH), script.get_identity_prefix(SAVED_PATH))
        self.assertEqual(hashed({"b": 1, "a": "x"}), script.get_identity_prefix({"a": "x", "b": 1}))
        self.assertEqual((None, True, 7), tuple(map(script.get_identity_prefix, (None, True, 7))))

    def test_difference_names_identifier_members_only(self):
        self.assertEqual(("selection.book_token", "t1", "t2"), script.get_identity_difference(
            "selection", {"book_token": "t1", "source_sha256": "a"}, {"book_token": "t2", "source_sha256": "a"}))
        self.assertEqual(("chunk_digests.1", "b", "c"),
                         script.get_identity_difference("chunk_digests", ["a", "b"], ["a", "c"]))
        names = ({"Mara": 1}, {"Mara": 2})
        self.assertEqual(("cast", *names), script.get_identity_difference("cast", *names))

    def test_a_failed_log_write_never_changes_the_refusal(self):
        with patch.object(script, "record_run_event", side_effect=RuntimeError("sink")), \
                patch.object(script, "report_diagnostic_sink_failure") as reported:
            with self.assertRaises(HTTPException) as raised:
                script._refuse_recovery_identity(field="run_id", expected="a", found="b")
        self.assertEqual(IDENTITY_DETAIL, raised.exception.detail)
        self.assertEqual("sink", str(reported.call_args.args[0]))


SAVED_SELECTION = {"source_path": SAVED_PATH, "source_sha256": "a" * 64, "book_token": "token-one"}


class SelectionRefusalTests(RefusalLogCase):
    def check(self, key, live_value, expected, found):
        live = dict(SAVED_SELECTION, **{key: live_value})
        state = {"input_file_path": SAVED_PATH, "script_generation_selection": SAVED_SELECTION}
        with patch.object(script, "capture_generation_selection", return_value=live):
            self.assert_refusal(lambda: script._ensure_current_recovery_selection(state),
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
            self.assert_refusal(lambda: script._load_recovery_receipt(state), "receipt", "d" * 12, "c" * 12)

    def test_missing_receipt(self):
        state = {run_spec_receipt.STATE_DIGEST: "d" * 64}
        with patch.object(script.run_spec_receipt, "load_receipt", return_value=None):
            self.assert_refusal(lambda: script._load_recovery_receipt(state), "receipt", "d" * 12, None)

    def test_run_id(self):
        state = {"script_generation_run_id": "e" * 32}
        missing = str(Path(self.root, "missing.json"))
        with patch.object(script, "three_pass_manifest_path", return_value=missing):
            self.assert_refusal(lambda: script._get_recovery_provenance(None, None, state, {"run_id": "f" * 32}),
                                "run_id", hashed("f" * 32), hashed("e" * 32))


PREPARED = "Mara set down the lamp. The wind rose over the hill."
OPTIONS = {"strip_front_matter": True, "cast_sha256": None}
SPEC = {"chunk_size": 3000, "params": {"segmentation": "auto"}}
FINGERPRINT = {"model_name": "local-model", "settings_sha256": "5" * 64}


class VerifiedSourceRefusalTests(RefusalLogCase):
    """Each field verify_receipt compares is named when the receipt disagrees."""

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
            with patch.object(script, "get_prepared_source", return_value=(prepared, None)), \
                    patch.object(script, "resolve_authoritative_run_spec", return_value=recomputed):
                return script._get_verified_recovery_source(state, receipt)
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
            with self.subTest(field=field):
                for name in ("script-latest.log", "logs/api/diagnostics-latest.log"):
                    Path(self.root, name).unlink(missing_ok=True)
                self.assert_refusal(self.run_check(**kwargs), field, expected, found)

    def test_receipt_schema_and_seal(self):
        receipt = run_spec_receipt.build_receipt(
            book_token="t", source_path=SAVED_PATH, source_sha256="a" * 64, prepared_sha256="b" * 64,
            options={}, settings={}, fingerprint={}, chunk_count=1, run_id="e" * 32)
        arguments = dict(book_token="t", source_path=SAVED_PATH, source_sha256="a" * 64,
                         prepared_sha256="b" * 64, options={}, fingerprint={}, chunk_count=1)
        self.assertIsNone(run_spec_receipt.get_receipt_mismatch(receipt, **arguments))
        self.assertTrue(run_spec_receipt.verify_receipt(receipt, **arguments))
        mismatch = run_spec_receipt.get_receipt_mismatch(dict(receipt, schema=0), **arguments)
        self.assertEqual({"field": "receipt.schema", "expected": run_spec_receipt.SCHEMA, "found": 0},
                         mismatch)
        mismatch = run_spec_receipt.get_receipt_mismatch(dict(receipt, sha256="0" * 64), **arguments)
        self.assertEqual(("receipt.sha256", "0" * 64, receipt["sha256"]),
                         (mismatch["field"], mismatch["expected"], mismatch["found"]))
        self.assertFalse(run_spec_receipt.verify_receipt(dict(receipt, sha256="0" * 64), **arguments))


class BoundaryGuardRefusalTests(RefusalLogCase):
    """The publication guard compares the admission snapshot with live state."""

    def guard(self, **changes):
        config = Path(self.root, "config.json")
        config.write_text("{}", encoding="utf-8")
        state = {"book_generation": 3, "script_generation_selection": dict(SAVED_SELECTION),
                 "input_file_path": SAVED_PATH, "script_generation_options": dict(OPTIONS)}
        snapshot = {"receipt_sha256": "c" * 64, "book_generation": 3,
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
        stack.enter_context(patch.object(script, "get_recovery_state", return_value=state))
        stack.enter_context(patch.object(script, "_load_recovery_receipt", return_value=live["receipt"]))
        stack.enter_context(patch.object(script, "CONFIG_PATH", str(config)))
        stack.enter_context(patch.object(script, "get_run_cast_path", return_value="cast"))
        stack.enter_context(patch.object(script, "_get_regular_file_sha256", side_effect=digests.get))
        stack.enter_context(patch.object(script, "is_task_running", return_value=live["running"]))
        return script._recovery_boundary_guard(snapshot)

    def test_each_snapshot_field(self):
        self.guard()()
        for changes, field, expected, found in (
                ({"receipt": {"sha256": "d" * 64}}, "receipt", "c" * 12, "d" * 12),
                ({"book_generation": 4}, "book_generation", 3, 4),
                ({"script_generation_selection": dict(SAVED_SELECTION, source_sha256="b" * 64)},
                 "selection.source_sha256", "a" * 12, "b" * 12),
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
        with patch.object(script, "get_segment_chunk_digests", return_value=["1" * 64, "3" * 64]):
            self.assert_refusal(
                lambda: script._get_verified_checkpoint_cut({"chunks_done": 1}, [], spec),
                "chunk_digests.1", "2" * 12, "3" * 12, refusal="evidence",
                detail="The failed batch evidence is malformed; the checkpoint was preserved. "
                       "Start a new run.")

    def test_a_repeated_refusal_is_logged_once_in_the_script_log(self):
        for _ in range(2):
            with self.assertRaises(HTTPException):
                script._refuse_recovery_identity(field="run_id", expected="a", found="b")
        log = Path(self.root, "script-latest.log").read_text(encoding="utf-8").splitlines()
        self.assertEqual(1, len(log))


if __name__ == "__main__":
    unittest.main()
