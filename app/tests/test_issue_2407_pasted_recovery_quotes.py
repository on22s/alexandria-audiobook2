"""#2407: the analysis-free quote gate must not certify the inside-out split.

Pasted recovery validates pass 1 without `quote_analysis`
(`routers/script.py`, `apply_manual_recovery`). That gate decided whether a
chunk had any dialogue from `_QUOTE_CHARS`, which omits single quotes and
guillemets, so `‘He said «run» and left,’ she said.` looked quote-free: the
gate skipped and main's inside-out row (SPOKEN `run`, NARRATOR the rest) was
accepted, while the analysis-backed gate rejected it. The shared gate now asks
the analysis for an adopted single-quoted span before it skips.
"""
import json
import unittest
from pathlib import Path

from dialogue_spans import detect_convention
from pass_quality import analyze_outer_quote_regions, validate_segment_quality
from routers import script
from three_pass_generate import three_pass_checkpoint_path
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests.test_recovery_validation_matrix import (
    _Harness, _config, _factory, _payloads)

CHUNK = ("\u2018He said \u00abrun\u00bb and left,\u2019 she said.")
TRUTHFUL = [
    {"type": "SPOKEN", "text": "He said \u00abrun\u00bb and left,"},
    {"type": "NARRATOR", "text": "she said."},
]
# main's inside-out row for the same chunk: the inner guillemets are taken as
# the speech and the outer single-quoted span as narration.
INSIDE_OUT = [
    {"type": "NARRATOR", "text": "\u2018He said"},
    {"type": "SPOKEN", "text": "run"},
    {"type": "NARRATOR", "text": "and left,\u2019 she said."},
]
FIVE_PAIR_CHUNK = "‘He said «run», «stop», «go», «wait» and «now»,’ she said."
FIVE_PAIR_INSIDE_OUT = [
    {"type": "NARRATOR", "text": "‘He said «run», «stop», «go», «wait»"},
    {"type": "SPOKEN", "text": "and «now»,"},
    {"type": "NARRATOR", "text": "’ she said."},
]
FIVE_PAIR_TRUTHFUL = [
    {"type": "SPOKEN", "text": "He said «run», «stop», «go», «wait» and «now»,"},
    {"type": "NARRATOR", "text": "she said."},
]


class AnalysisFreeQuoteGateTests(unittest.TestCase):
    def test_the_analysis_itself_certifies_the_truthful_split(self):
        analysis = analyze_outer_quote_regions(CHUNK)
        self.assertEqual(
            [{"type": "SPOKEN", "text": "He said run and left,"},
             {"type": "NARRATOR", "text": "she said."}],
            analysis["regions"])
        self.assertEqual(1, len(analysis["adopted_single_quote_spans"]))

    def test_analysis_free_gate_rejects_the_inside_out_split(self):
        straight_quotes = str.maketrans("‘’", "''")
        straight_rows = [
            dict(row, text=row["text"].translate(straight_quotes)) for row in INSIDE_OUT
        ]
        self.assertEqual("paired_quotes", detect_convention(FIVE_PAIR_CHUNK))
        for source, entries in (
            (CHUNK, INSIDE_OUT),
            (CHUNK.translate(straight_quotes), straight_rows),
            (FIVE_PAIR_CHUNK, FIVE_PAIR_INSIDE_OUT),
        ):
            with self.subTest(source=source):
                analysis = analyze_outer_quote_regions(source)
                free = validate_segment_quality(source, entries)
                backed = validate_segment_quality(source, entries, quote_analysis=analysis)
                self.assertFalse(free["passed"], free["findings"])
                self.assertEqual("ran", free["quote_gate"])
                self.assertIn("quote_region_misclassified",
                              [finding["code"] for finding in free["findings"]])
                self.assertEqual(backed["findings"], free["findings"])

    def test_adopted_span_obeys_quote_gate_controls(self):
        analysis = analyze_outer_quote_regions(CHUNK)
        for quoted, unquoted in ((False, True), (True, False), (False, False)):
            with self.subTest(quoted=quoted, unquoted=unquoted):
                options = {
                    "quoted_must_be_spoken": quoted,
                    "unquoted_must_be_narrator": unquoted,
                }
                free = validate_segment_quality(CHUNK, INSIDE_OUT, **options)
                backed = validate_segment_quality(CHUNK, INSIDE_OUT, quote_analysis=analysis,
                                                  **options)
                self.assertEqual(not (quoted or unquoted), free["passed"])
                self.assertEqual(backed["quote_gate"], free["quote_gate"])
                self.assertEqual(backed["findings"], free["findings"])

    def test_analysis_error_is_reported_without_details(self):
        with patch_family(PASS_QUALITY_FAMILY, "analyze_outer_quote_regions",
                          side_effect=ValueError("private detail")):
            report = validate_segment_quality(CHUNK, TRUTHFUL, unquoted_must_be_narrator=False)
        self.assertTrue(report["passed"], report["findings"])
        self.assertEqual("skipped:error:ValueError", report["quote_gate"])
        self.assertNotIn("private detail", str(report))

    def test_guillemets_without_an_outer_single_quote_keep_the_skip(self):
        source = "He said «run», «stop», «go», «wait» and «now»."
        report = validate_segment_quality(source, [{"type": "NARRATOR", "text": source}])
        self.assertTrue(report["passed"], report["findings"])
        self.assertEqual("skipped:paired_quotes", report["quote_gate"])

    def test_truthful_row_passes_both_gate_paths(self):
        analysis = analyze_outer_quote_regions(CHUNK)
        for label, kwargs in (("analysis-free", {}),
                              ("analysis-backed", {"quote_analysis": analysis})):
            with self.subTest(gate=label):
                report = validate_segment_quality(CHUNK, TRUTHFUL, **kwargs)
                self.assertTrue(report["passed"], report["findings"])

    def test_narration_with_an_apostrophe_still_skips_and_passes(self):
        # The new analysis probe must not turn every apostrophe into a quote
        # check: a narration-only chunk has to keep skipping and passing.
        source = "Anna\u2019s book was on the table."
        report = validate_segment_quality(
            source, [{"type": "NARRATOR", "text": source}])
        self.assertTrue(report["passed"], report["findings"])
        self.assertEqual("skipped:none_detected", report["quote_gate"])

    def test_single_quoted_speech_without_a_nested_pair_stays_unchecked(self):
        # The analyzer adopts only spans that nest a paired quote. A sibling
        # plain single-quoted speech is still outside this gate's model, so
        # the skip and its permissive result are unchanged (#2331 limit).
        source = "\u2018Were you afraid?\u2019 asked Ben."
        report = validate_segment_quality(
            source, [{"type": "NARRATOR", "text": source}])
        self.assertTrue(report["passed"], report["findings"])
        self.assertEqual("skipped:none_detected", report["quote_gate"])


class PastedRecoveryQuoteGateTests(unittest.TestCase):
    """The production path: a pass-1 paste through `apply_manual_recovery`."""

    def _failed_segment_harness(self, source=FIVE_PAIR_CHUNK):
        case = {"case": "issue-2407", "inputs": {}, "order": [], "expected": {},
                "observed": {}, "artifacts": {}, "comparison": {}}
        harness = _Harness(case, config=_config(force_segment_llm=True),
                           source_text=source)
        self.addCleanup(harness.close)
        command, _receipt_path, _digest, _receipt = harness.admit()
        harness.worker(command, _factory(_payloads(), fail=("segment",)),
                       policy="fail")
        return harness

    def test_unclosed_single_quote_refuses_both_pastes_without_advancing(self):
        lead = "I spoke before dawn.\u2029I told him"
        speech = f"{lead} «go away» again."
        harness = self._failed_segment_harness(f"‘{speech}\u2029‘Jo called out to us,’ she said.")
        path = Path(three_pass_checkpoint_path(str(harness.script_path)))
        before = harness.snapshot()
        token = script.get_script_recovery_token(json.loads(path.read_bytes()))
        tail = [{"type": "SPOKEN", "text": "Jo called out to us,"},
                {"type": "NARRATOR", "text": "she said."}]
        split = [{"type": "NARRATOR", "text": lead}, {"type": "SPOKEN", "text": "go away"},
                 {"type": "NARRATOR", "text": "again."}]
        for rows in (split, [{"type": "SPOKEN", "text": speech}]):
            with self.subTest(rows=rows):
                response = harness.api("post", "/api/generate_script/inject",
                                       {"chunk": 1, "entries": rows + tail})
                self.assertEqual(422, response.status_code, response.text)
                findings = response.json()["detail"]["findings"]
                self.assertIn("mixed_quote_region", [item["code"] for item in findings])
                self.assertEqual(before, harness.snapshot())
                checkpoint = json.loads(path.read_bytes())
                self.assertEqual(token, script.get_script_recovery_token(checkpoint))
                self.assertEqual("segment_failed", checkpoint["stage"])

    def test_refusal_keeps_the_checkpoint_then_accepts_the_truthful_paste(self):
        harness = self._failed_segment_harness()
        before = harness.snapshot()
        checkpoint_path = Path(three_pass_checkpoint_path(str(harness.script_path)))
        token = script.get_script_recovery_token(json.loads(checkpoint_path.read_text()))
        refused = script.apply_manual_recovery(
            FIVE_PAIR_INSIDE_OUT, "manual", expected_checkpoint_token=token)
        self.assertFalse(refused["accepted"], refused)
        findings = refused["report"]["findings"]
        self.assertIn("quote_region_misclassified",
                      [finding["code"] for finding in findings])
        self.assertEqual("ran", refused["report"]["quote_gate"])
        self.assertEqual(before, harness.snapshot())
        checkpoint = json.loads(checkpoint_path.read_text())
        self.assertEqual(token, script.get_script_recovery_token(checkpoint))
        self.assertEqual("segment_failed", checkpoint["stage"])
        self.assertEqual("segment", checkpoint["failed"].get("pass"))
        # The refused paste must not advance the failed unit, so the truthful
        # paste for the same chunk is still accepted.
        accepted = script.apply_manual_recovery(
            FIVE_PAIR_TRUTHFUL, "manual", expected_checkpoint_token=token)
        self.assertTrue(accepted["accepted"], accepted)


if __name__ == "__main__":
    unittest.main()
