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

from pass_quality import analyze_outer_quote_regions, validate_segment_quality
from routers import script
from three_pass_generate import three_pass_checkpoint_path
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


class AnalysisFreeQuoteGateTests(unittest.TestCase):
    def test_the_analysis_itself_certifies_the_truthful_split(self):
        analysis = analyze_outer_quote_regions(CHUNK)
        self.assertEqual(
            [{"type": "SPOKEN", "text": "He said run and left,"},
             {"type": "NARRATOR", "text": "she said."}],
            analysis["regions"])
        self.assertEqual(1, len(analysis["adopted_single_quote_spans"]))

    def test_analysis_free_gate_rejects_the_inside_out_split(self):
        analysis = analyze_outer_quote_regions(CHUNK)
        free = validate_segment_quality(CHUNK, INSIDE_OUT)
        backed = validate_segment_quality(CHUNK, INSIDE_OUT,
                                          quote_analysis=analysis)
        self.assertFalse(free["passed"], free["findings"])
        self.assertEqual("ran", free["quote_gate"])
        self.assertIn("quote_region_misclassified",
                      [finding["code"] for finding in free["findings"]])
        self.assertEqual(
            [(f["code"], f.get("entry_number")) for f in backed["findings"]],
            [(f["code"], f.get("entry_number")) for f in free["findings"]])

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

    def _failed_segment_harness(self):
        case = {"case": "issue-2407", "inputs": {}, "order": [], "expected": {},
                "observed": {}, "artifacts": {}, "comparison": {}}
        harness = _Harness(case, config=_config(force_segment_llm=True),
                           source_text=CHUNK)
        self.addCleanup(harness.close)
        command, _receipt_path, _digest, _receipt = harness.admit()
        harness.worker(command, _factory(_payloads(), fail=("segment",)),
                       policy="fail")
        return harness

    def test_refusal_keeps_the_checkpoint_then_accepts_the_truthful_paste(self):
        harness = self._failed_segment_harness()
        refused = script.apply_manual_recovery(INSIDE_OUT, "manual")
        self.assertFalse(refused["accepted"], refused)
        findings = refused["report"]["findings"]
        self.assertIn("quote_region_misclassified",
                      [finding["code"] for finding in findings])
        self.assertEqual("ran", refused["report"]["quote_gate"])
        checkpoint = json.loads(Path(three_pass_checkpoint_path(
            str(harness.script_path))).read_text())
        self.assertEqual("segment_failed", checkpoint["stage"])
        self.assertEqual("segment", checkpoint["failed"].get("pass"))
        # The refused paste must not advance the failed unit, so the truthful
        # paste for the same chunk is still accepted.
        accepted = script.apply_manual_recovery(TRUTHFUL, "manual")
        self.assertTrue(accepted["accepted"], accepted)


if __name__ == "__main__":
    unittest.main()
