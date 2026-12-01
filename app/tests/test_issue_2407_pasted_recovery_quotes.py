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
from unittest.mock import patch

from dialogue_spans import detect_convention
from pass_quality import analyze_outer_quote_regions, validate_segment_quality
from source_normalization import iter_source_paragraph_ranges
from routers import script
from three_pass_generate import three_pass_checkpoint_path
from tests.test_issue_2331_single_quote_nesting import MIXED_CONVENTION_UNCLOSED_CASES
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
        with patch("pass_quality.analyze_outer_quote_regions",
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

    def test_uncertain_quote_refusals_preserve_the_recovery_checkpoint(self):
        narration = "she said, displaying 'card “North”' to the guides’ faces."
        for lead, quote, suffix, wrong_role in (
                ("She added", "Who Goes There?", " to her reading list.", "SPOKEN"),
                ("She added", "The Odyssey", "\n to her reading list.", "SPOKEN"),
                ("She added", "The Odyssey", "\nwhich she had loved since childhood.", "SPOKEN"),
                ("She continued", "Go", "\nfrom the gallery.", "SPOKEN"),
                ("Then she turned and said", "Go", " from the steps.", "NARRATOR"),
                ("Then the woman turned and said", "Go", " from the steps.", "NARRATOR"),
                ("Then she paused, turned, and said", "Go", " from the steps.", "NARRATOR"),
                ("Anna and Ben said", "Go", " from the steps.", "NARRATOR"),
                ("Anna, Ben, and Cara said", "Go", " from the steps.", "NARRATOR"),
                ("Anna, Ben and Cara added", "The Odyssey", " and left.", "SPOKEN"),
                ("Anna, Ben and Cara added", "The Odyssey", ", and left.", "SPOKEN"),
                ("Anna, Ben, and Cara added", "The Odyssey", "; and left.", "SPOKEN"),
                ("She added", "The Odyssey.", "", "SPOKEN"),
                ("The woman added", "The Odyssey", " silently to the catalog.", "SPOKEN"),
                ("She added", "The Odyssey", ", he said, to her reading list.", "SPOKEN"),
                ("She added\n", "The Odyssey", " to her reading list.", "SPOKEN"),
                ("Their job was to enter titles into the catalog. She added",
                 "The Odyssey", " and filed the entry under Classics.", "SPOKEN"),
                ("Their job was to enter titles into the catalog. Anna and Ben added",
                 "The Odyssey", " and filed the entry under Classics.", "SPOKEN"),
                ("Their job was to enter titles into the catalog. Anna, Ben and Cara added",
                 "The Odyssey.", " And they shelved the book under Classics.", "SPOKEN"),
                ("Their job was to enter titles into the catalog. Anna, Ben and Cara added",
                 "The Odyssey", ". Then they shelved the book under Classics.", "SPOKEN"),
                ("She said", "Go.", "\nThe room fell silent.", "NARRATOR"),
                ("She said the password", "Silver birch", " from the Rev. 2", "SPOKEN"),
                ("She said the password", "Silver birch", " from Rev. 2", "SPOKEN"),
                ("She said the password", "Silver birch", " from the Rev. 2 handbook", "SPOKEN"),
                ("She said the password", "Silver birch", " from the Rev. 2 handbook…", "SPOKEN"),
                ("She said the password", "Silver birch", " from the Rev. 2 handbook...", "SPOKEN"),
                ("She said the password", "Silver birch", " from the Rev. 2 handbook was", "NARRATOR"),
                ("She said the password", "Silver birch", " from the Rev. 2 handbook was the", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work on", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work on \t", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… has changed because", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work if", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… had changed because she had", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… had changed because she hadn't", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work but", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work and then", "NARRATOR"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… Ready to open the?", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… Ready to give the guard the?", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… Ready to go with?", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… Is she ready to?", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… Any questions about?", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… Set to go with?", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… The guard gasped to open the.", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… The guard crouched to pick up the key and.", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… Are you waiting for the delivery to?", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… Can he speak to?", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… The guard crouched to reach for.", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… The guard crouched to compare the key against.", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… The guard crouched to let in.", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… When did you last speak to?", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… What did you order while waiting for the delivery to?", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… What did you buy and?", "SPOKEN"),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… Which letter did you send or?", "SPOKEN"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she hadn’t yet", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll soon", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll after the rehearsal", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll after the interview", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll after the rehearsal ends", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll at noon", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll when the bus arrives", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll when Ada gets home", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll when it gets dark", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll after Ada and Bea arrive", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll after Ada gets home and Bea arrives", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll when Ada and I get there", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll by the time you arrive", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll in a minute", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028is scheduled to", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028is booked to", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028is planning to", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028is pencilled in for", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028(per Dr. M. J. Vale Jr.) is booked to", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028(per Dr. M. J. Vale Jr. and Bea) is booked to", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028is planning on", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028is slated for", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028is booked for next", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028is scheduled to reopen its", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028(per Capt. Mara J. Vale) is scheduled to", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028(per Sgt. J.R. Vale) opens September 4 at", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll after they get home", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll when the bell rings", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll by the end of the day", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028opens September 4 but she’ll by Tuesday", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028might be opening next weekend at", "SPOKEN"),
                ("Mara said", "Hairspray!", "\u2028opens September 4 but she'll tomorrow night", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll tomorrow morning", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll right now", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she'll probably", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work" + " " * 43 + "because she had already", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028opens Sept. 4 at", "SPOKEN"),
                ("Mara said", "Hairspray!", "\u2028has not received an award but has already", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028(according to the playbill) opens September 4 at", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028won a Tony but she'll", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028will be opening on September 4 at", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028(per Dr. Vale) opens September 4 at", "NARRATOR"),
                ("Mara said", "Hairspray!", "\u2028opens Sept. 4 but she'll after lunch", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… did not work with either", "NARRATOR"),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… expired while", "NARRATOR"),
                ("She said the password", "Silver birch", " from the No. 2 training manual", "SPOKEN"),
                ("She said the password", "Silver birch", " from the Iss.", "NARRATOR"),
                ("She repeated", "Go", " to the reading list" + " " * 141 + "committee.",
                 "NARRATOR")):
            tail = f"{lead} ‘{quote}’{suffix}"
            source = f"‘Yes’ {narration} {tail}"
            with self.subTest(lead=lead, quote=quote, suffix=suffix):
                harness = self._failed_segment_harness(source)
                try:
                    before = harness.snapshot()
                    checkpoint = Path(three_pass_checkpoint_path(str(harness.script_path)))
                    token = script.get_script_recovery_token(json.loads(checkpoint.read_text()))
                    rows = [{"type": "SPOKEN", "text": "Yes"}]
                    if wrong_role == "SPOKEN":
                        rows.extend((
                            {"type": "NARRATOR", "text": f"{narration} {lead}"},
                            {"type": "SPOKEN", "text": quote},
                        ))
                        if suffix.strip():
                            rows.append({"type": "NARRATOR", "text": suffix.strip()})
                    else:
                        rows.append({"type": "NARRATOR", "text": f"{narration} {tail}"})
                    if suffix != suffix.rstrip():
                        analysis = analyze_outer_quote_regions(source)
                        for supplied in (None, analysis):
                            report = validate_segment_quality(source, rows, quote_analysis=supplied)
                            self.assertFalse(report["passed"], report["findings"])
                    refused = script.apply_manual_recovery(
                        rows, "manual", expected_checkpoint_token=token)
                    self.assertFalse(refused["accepted"], refused)
                    self.assertEqual(before, harness.snapshot())
                finally:
                    harness.close()

    def test_outer_continuation_never_accepts_the_provisional_split(self):
        cases = dict(MIXED_CONVENTION_UNCLOSED_CASES)
        first = cases["british multi-paragraph"]
        cases.update({
            "paragraph separator": first.replace("\n\n", "\u2029"),
            "paired line separators": first.replace("\n\n", "\u2028\u2028"),
            "plain final paragraph": first.replace("and he said “stop”", "And then sat down"),
            "intermediate paragraph": first.replace("and he said", "and that is the rule\n\n‘because he said"),
            "reporting adverb": first.replace("she said.", "she quietly explained."),
            "unicode indentation": first.replace("\n\n", "\u2029\u2003"),
            "new sentence after repeated opener": first.replace(
                "and he said “stop”", "We had practiced that command every morning"),
            "intermediate possessive": first.replace(
                "\n\n", "\u2029‘And the dogs’ owner heard the command\u2029"),
            "closing locative": first.replace("she said.", "she said at the door."),
        })
        for name, source in cases.items():
            with self.subTest(name=name):
                analysis = analyze_outer_quote_regions(source)
                paragraphs = [source[start:end].strip()
                              for start, end in iter_source_paragraph_ranges(source)]
                outer = [{"type": "SPOKEN", "text": para[1:]} for para in paragraphs[:-1]]
                if len(paragraphs) > 1:
                    speech, _, attribution = paragraphs[-1].rpartition(",")
                    attribution = attribution[1:].strip()
                    outer.extend(({"type": "SPOKEN", "text": speech[1:] + ","},
                                  {"type": "NARRATOR", "text": attribution}))
                else:
                    outer = [{"type": "SPOKEN", "text": source[1:]}]
                harness = self._failed_segment_harness(source)
                try:
                    before = harness.snapshot()
                    checkpoint = Path(three_pass_checkpoint_path(str(harness.script_path)))
                    token = script.get_script_recovery_token(json.loads(checkpoint.read_text()))
                    for rows, accepted in ((analysis["regions"], False), (outer, len(paragraphs) > 1)):
                        for supplied in (None, analysis):
                            report = validate_segment_quality(source, rows, quote_analysis=supplied)
                            self.assertEqual(accepted, report["passed"], report)
                        recovered = script.apply_manual_recovery(
                            rows, "manual", expected_checkpoint_token=token)
                        self.assertEqual(accepted, recovered["accepted"], recovered)
                        if not accepted:
                            self.assertEqual(before, harness.snapshot())
                finally:
                    harness.close()

    def test_a_completed_sibling_attribution_stays_in_narration(self):
        first = 'Tell “them” to call us'
        second = 'Walk “now”!'
        third = 'and he yelled “stop”,'
        tail = [{"type": "SPOKEN", "text": third}, {"type": "NARRATOR", "text": "she said."}]
        for opener, closer, inner_open, inner_close in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for tag in (
                    "she shouted.",
                    "she shouted at the person nearest the door.",
                    "she shouted below the balcony.",
                    "Łucja shouted.",
                    "Юлия shouted.",
                    "Dr. Vale shouted.",
                    "she quietly and urgently shouted.",
                    "she shouted, turned around, and stormed off.",
                    "she shouted; her brother bolted."):
                with self.subTest(opener=opener, tag=tag):
                    prefix = f"{opener}{first}{closer} {inner_open}{second}{inner_close} {tag}"
                    source = f"{prefix}\n\n{opener}{third}{closer} she said."
                    wrong = [{"type": "SPOKEN", "text": prefix[1:]}] + tail
                    correct = [{"type": "SPOKEN", "text": first}, {"type": "SPOKEN", "text": second},
                               {"type": "NARRATOR", "text": tag}] + tail
                    self._assert_wrong_quote_paste_keeps_truthful_retry(source, wrong, correct)

    def test_unmarked_unicode_paragraph_keeps_the_outer_speech(self):
        second = 'That was the last time I saw him,'
        before, after = "I told him", "before dawn."
        first = f'{before} “go” {after}'
        later_pair = "I met him before sunrise."
        samples = (
            ("\u2028", first, second, before, f"{after}\u2028{second}"),
            ("\u2029", first, second, before, f"{after}\u2029{second}"),
            ("\u2028\u2028", first, second, before, f"{after}\u2028\u2028{second}"),
            ("\u2029", first, f"Then I went home.\u2029{second}", before,
             f"{after}\u2029Then I went home.\u2029{second}"),
            ("\u2029", later_pair, f"{first}\u2029{second}", f"{later_pair}\u2029{before}",
             f"{after}\u2029{second}"),
        )
        for opener, closer in (("‘", "’"), ("'", "'")):
            for boundary, opening, closing, lead, tail in samples:
                with self.subTest(opener=opener, boundary=boundary, opening=opening, closing=closing):
                    speech = opening + boundary + closing
                    source = f"{opener}{speech}{closer} she said."
                    wrong = [{"type": "NARRATOR", "text": lead},
                             {"type": "SPOKEN", "text": "go"},
                             {"type": "NARRATOR", "text": f"{tail} she said."}]
                    correct = [{"type": "SPOKEN", "text": speech},
                               {"type": "NARRATOR", "text": "she said."}]
                    analysis = analyze_outer_quote_regions(source)
                    for supplied in (None, analysis):
                        self.assertFalse(validate_segment_quality(
                            source, wrong, quote_analysis=supplied)["passed"])
                        self.assertTrue(validate_segment_quality(
                            source, correct, quote_analysis=supplied)["passed"])
                    self._assert_wrong_quote_paste_keeps_truthful_retry(source, wrong, correct)

    def test_unmarked_continuation_uses_the_outer_closer(self):
        lead = "I told him"
        first = f'{lead} “go” before dawn.'
        end = "That was the last time I saw him"
        for opener, closer, inner_open, inner_close in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for body, tag in (
                    (f"before dawn.\u2029The dogs{closer} owner stayed put.\u2029{end},", "she said."),
                    (f"off the dogs{closer} trail before dawn.\u2029{end},", "she said."),
                    (f"before dawn.\u2029I called it {inner_open}last chance{inner_close}.\u2029{end},",
                     "she said."),
                    (f"before dawn.\u2029{inner_open}Last chance{inner_close} was the phrase we used."
                     f"\u2029{end},", "she said."),
                    (f"before dawn.\u2029{end},", "Łucja said."),
                    (f"before dawn.\u2029{end}.", "")):
                with self.subTest(opener=opener, body=body, tag=tag):
                    speech = f'{lead} “go” {body}'
                    source = f"{opener}{speech}{closer}" + (f" {tag}" if tag else "")
                    inverse = [{"type": "NARRATOR", "text": lead},
                               {"type": "SPOKEN", "text": "go"},
                               {"type": "NARRATOR", "text": f"{body} {tag}".rstrip()}]
                    truthful = [{"type": "SPOKEN", "text": speech}]
                    if tag:
                        truthful.append({"type": "NARRATOR", "text": tag})
                    analysis = analyze_outer_quote_regions(source)
                    self.assertEqual([(0, 1, len(speech) + 1, len(speech) + 1)],
                                     analysis["adopted_single_quote_spans"])
                    self._assert_wrong_quote_paste_keeps_truthful_retry(source, inverse, truthful)

            source = f"{opener}{first}\u2029{end}."
            inverse = [{"type": "NARRATOR", "text": lead}, {"type": "SPOKEN", "text": "go"},
                       {"type": "NARRATOR", "text": f"before dawn.\u2029{end}."}]
            analysis = analyze_outer_quote_regions(source)
            self.assertFalse(validate_segment_quality(source, inverse)["passed"])
            self.assertFalse(validate_segment_quality(source, inverse, quote_analysis=analysis)["passed"])

    def test_tagless_continuation_can_close_before_more_text(self):
        first = 'I told him “go” before dawn.'
        last = "That was the last time I saw him."
        speech = f"{first}\u2029{last}"
        narrator = "The room went quiet."
        for opener, closer in (("‘", "’"), ("'", "'")):
            for gap in (" ", "\u2029"):
                with self.subTest(opener=opener, gap=gap):
                    source = f"{opener}{speech}{closer}{gap}{narrator}"
                    wrong = [{"type": "NARRATOR", "text": "I told him"},
                             {"type": "SPOKEN", "text": "go"},
                             {"type": "NARRATOR",
                              "text": f"before dawn.\u2029That was the last time I saw him.{gap}{narrator}"}]
                    correct = [{"type": "SPOKEN", "text": speech},
                               {"type": "NARRATOR", "text": narrator}]
                    self._assert_wrong_quote_paste_keeps_truthful_retry(source, wrong, correct)
            for later_opener, later_closer, tag in (
                    ("‘", "’", "Jo said."), ("'", "'", "Jo said."),
                    ("‘", "’", "she said and stepped inside."),
                    ("‘", "’", "she said and quietly stepped inside."),
                    ("‘", "’", "she said and grabbed her coat."),
                    ("'", "'", "Mara and the guard said."),
                    ("'", "'", "Mara and Jo both said."),
                    ("'", "'", "Mara and Jo said in unison."),
                    ("'", "'", "Mara and Jo answered in chorus."),
                    ("'", "'", "Mara and Jo said in perfect unison."),
                    ("‘", "’", "Mara and Jo answered in one voice."),
                    ("‘", "’", "Mara and Jo answered almost at the same time."),
                    ("‘", "’", "Mara and Jo answered in almost perfect unison."),
                    ("‘", "’", "Mara and Jo answered in almost flawless unison."),
                    ("‘", "’", "Mara and Jo answered in utterly flawless unison."),
                    ("‘", "’", "Mara and Jo answered in a single very quiet voice."),
                    ("‘", "’", "Mara and Jo answered in almost perfectly synchronized unison."),
                    ("‘", "’", "Mara and Jo answered at very nearly the same time."),
                    ("‘", "’", "Mara and Jo answered at precisely the same time."),
                    ("‘", "’", "Mara and Jo answered at exactly the same time."),
                    ("‘", "’", "Mara and Jo said at the same time."),
                    ("‘", "’", "Mara and Jo answered together."),
                    ("‘", "’", "Mara and Jo each said."),
                    ("'", "'", "Mara and Jo said.")):
                with self.subTest(opener=opener, later_opener=later_opener, tag=tag):
                    source = f"{opener}{speech}{closer} {later_opener}Let me in,{later_closer} {tag}"
                    ending = [{"type": "SPOKEN", "text": "Let me in,"},
                              {"type": "NARRATOR", "text": tag}]
                    wrong = [{"type": "NARRATOR", "text": "I told him"},
                             {"type": "SPOKEN", "text": "go"},
                             {"type": "NARRATOR",
                              "text": "before dawn.\u2029That was the last time I saw him."}]
                    correct = [{"type": "SPOKEN", "text": first},
                               {"type": "SPOKEN", "text": last}]
                    self._assert_wrong_quote_paste_keeps_truthful_retry(
                        source, wrong + ending, correct + ending)

    def test_a_later_speech_does_not_certify_an_unclosed_earlier_quote(self):
        later = 'Then he “ran” at dawn,'
        ending = [{"type": "SPOKEN", "text": later}, {"type": "NARRATOR", "text": "Jo said."}]
        for opener, closer in (("‘", "’"), ("'", "'")):
            for inner, tail in (
                    ("go", "before dawn.\u2029That was the last time I saw him."),
                    ("go\u2029right away", "before dawn.")):
                with self.subTest(opener=opener, inner=inner):
                    first = f"I told him “{inner}” {tail}"
                    source = f"{opener}{first}\u2029{opener}{later}{closer} Jo said."
                    wrong = [{"type": "NARRATOR", "text": "I told him"},
                             {"type": "SPOKEN", "text": inner},
                             {"type": "NARRATOR", "text": tail}]
                    candidates = (wrong + ending, [{"type": "SPOKEN", "text": first}] + ending)
                    harness = self._failed_segment_harness(source)
                    try:
                        before = harness.snapshot()
                        checkpoint = Path(three_pass_checkpoint_path(str(harness.script_path)))
                        token = script.get_script_recovery_token(json.loads(checkpoint.read_text()))
                        analysis = analyze_outer_quote_regions(source)
                        self.assertTrue(analysis["adopted_single_quote_spans"])
                        for rows in candidates:
                            for supplied in (None, analysis):
                                self.assertFalse(validate_segment_quality(
                                    source, rows, quote_analysis=supplied)["passed"])
                            rejected = script.apply_manual_recovery(
                                rows, "manual", expected_checkpoint_token=token)
                            self.assertFalse(rejected["accepted"], rejected)
                            self.assertEqual(before, harness.snapshot())
                    finally:
                        harness.close()

    def test_possessive_and_joined_aside_stay_in_the_continuing_speech(self):
        ending = [{"type": "SPOKEN", "text": "Then I left,"}, {"type": "NARRATOR", "text": "she said."}]
        for opener, closer, inner_open, inner_close in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for lead, inner, join, aside in (
                    ("showed the", 'notice “to vacate”', " — ", "It was the last one on the table."),
                    ("showed the", 'notice “to vacate”', "; ", "it was the last one on the table."),
                    ("showed the", 'Notice “to Vacate”', " — ", "It was the last one on the table."),
                    ("saw both", 'Notice “to Vacate”', " — ", "It was the last one."),
                    ("signed the", 'Notice “to Vacate”', " — ", "It was the last one."),
                    ("borrowed both", 'Bring your “Best”', " — ", "The guard stepped aside."),
                    ("reviewed both", 'Open the “Red” Door', " — ", "The guard nodded."),
                    ("reviewed both", 'Open the “iPhone” Settings', " — ", "The guard nodded."),
                    ("saw both", 'Open the “iPhone” Settings', " — ", "The guard nodded."),
                    ("bought both", 'Open the “Red” Door', " — ", "The guard nodded."),
                    ("read both", 'Notice “to Vacate”', " — ", "It was the last one on the table."),
                    ("read several", 'Notice “to Vacate”', " — ", "It was the last one on the table.")):
                with self.subTest(opener=opener, lead=lead, inner=inner, join=join):
                    first = f'I {lead} “new” owners'
                    naming_sentences = ("",)
                    if inner == 'Open the “iPhone” Settings' and lead == "reviewed both":
                        naming_sentences = (
                            "Their book is titled Open the iPhone Settings. ",
                            "Their book is titled\u2028Open the iPhone Settings. ",
                            "Their handbook is titled Open the iPhone Settings. ",
                            "They published a book titled Open the iPhone Settings. ",
                            "The title of their handbook is Open the iPhone Settings. ",
                            "The editors published a handbook titled Open the iPhone Settings. ",
                            "Their handbook’s title is Open the iPhone Settings. ",
                            "Their handbook’s subtitle is Open the iPhone Settings. ",
                            "The handbook’s subtitle will soon be Open the iPhone Settings. ",
                            "The handbook’s subtitle is now Open the iPhone Settings. ",
                            "The handbook’s subtitle is going to be Open the iPhone Settings. ",
                            "The handbook’s subtitle is slated to be Open the iPhone Settings. ",
                            "The handbook’s subtitle is going eventually to be Open the iPhone Settings. ",
                            "The handbook’s subtitle will probably have to be Open the iPhone Settings. ",
                            "The handbook’s subtitle will probably have to formally be Open the iPhone Settings. ",
                            "The handbook’s subtitle will need to be Open the iPhone Settings. ",
                            "The handbook’s subtitle needs to be Open the iPhone Settings. ",
                            "The handbook’s subtitle has to be Open the iPhone Settings. ",
                            "The handbook’s subtitle had to be called Open the iPhone Settings. ",
                            "The handbook’s subtitle will probably have to be called Open the iPhone Settings. ",
                            "The handbook’s subtitle is on track to be Open the iPhone Settings. ",
                            "The handbook’s subtitle has been scheduled to be Open the iPhone Settings. ",
                            "The handbook’s subtitle was supposed to be Open the iPhone Settings. ",
                            "The handbook’s subtitle will have been Open the iPhone Settings. ",
                            "The handbook’s subtitle should be Open the iPhone Settings. ",
                            "The handbook’s title will be Open the iPhone Settings. ",
                            "Mara’s handbook’s title is Open the iPhone Settings. ",
                            "Their two handbooks’ title is Open the iPhone Settings. ",
                            "Their handbook’s full title is Open the iPhone Settings. ",
                            "The title of Mara’s handbook is Open the iPhone Settings. ",
                            "The editors have published their revised handbook titled Open the iPhone Settings。 ",
                            "The title of their new handbook is Open the iPhone Settings. ",
                            "The editors published their new handbook titled Open the iPhone Settings. ",
                        )
                    if inner == 'Open the “iPhone” Settings' and lead == "saw both":
                        naming_sentences = (
                            "A book is titled Open the iPhone Settings. ",
                            "A book is titled Open the iPhone Settings. I never gave the following order aloud. ",
                            "A book is titled Open the iPhone Settings. It is false they have never owned a copy. ",
                        )
                    for naming_sentence in naming_sentences:
                        with self.subTest(naming_sentence=naming_sentence):
                            opening = naming_sentence + first
                            speech = f"{opening}{closer} {inner_open}{inner}{inner_close}{join}{aside}"
                            source = f"{opener}{speech}\u2029{opener}Then I left,{closer} she said."
                            wrong = [{"type": "SPOKEN", "text": opening}, {"type": "SPOKEN", "text": inner},
                                     {"type": "NARRATOR", "text": aside}] + ending
                            correct = [{"type": "SPOKEN", "text": speech}] + ending
                            self._assert_wrong_quote_paste_keeps_truthful_retry(source, wrong, correct)

    def test_simple_repeated_opener_can_continue_to_its_closer(self):
        first = 'I told him “go” before dawn.'
        final = "That was the last time I saw him."
        for opener, closer in (("‘", "’"), ("'", "'")):
            with self.subTest(opener=opener):
                source = f"{opener}{first}\u2029{opener}{final}{closer} she said."
                wrong = [{"type": "NARRATOR", "text": "I told him"},
                         {"type": "SPOKEN", "text": "go"},
                         {"type": "NARRATOR", "text": f"before dawn.\u2029{final} she said."}]
                correct = [{"type": "SPOKEN", "text": first}, {"type": "SPOKEN", "text": final},
                           {"type": "NARRATOR", "text": "she said."}]
                joined = [{"type": "SPOKEN", "text": f"{first}\u2029{opener}{final}"}, correct[-1]]
                self.assertTrue(validate_segment_quality(source, joined)["passed"])
                self._assert_wrong_quote_paste_keeps_truthful_retry(source, wrong, correct)

    def test_an_unpunctuated_quote_can_end_before_an_action(self):
        final = "We can go, just wait,"
        ending = [{"type": "SPOKEN", "text": final}, {"type": "NARRATOR", "text": "she said."}]
        pronoun_speech = 'Tell “them” to call us'
        command = 'Walk “now”'
        actions = (
            (" ", "The officer stood still."), (" ", "she turned off the microphone."),
            (" ", "Dr. Vale raised one hand."), (" ", "(The officer stood still.)"),
            (" ", "N.-J. Vale raised one hand."), (" ", "N.–J. Vale raised one hand."),
            (" ", "N.-J. de la Cruz raised one hand."),
            (" ", "N.-J. d’Angelo raised one hand."),
            (" ", "N.-J. dʼAngelo raised one hand."),
            (" ", "N.-J. dʼÁngelo raised one hand."),
            (" ", "N.-J. dʹArcy raised one hand."),
            (" ", "N.-J. ten Brink raised one hand."),
            (" ", "N.-J. dos Santos raised one hand."),
            (" ", "N.-J. al-Haddad raised one hand."),
            (" ", "N.-J. el-Sayed raised one hand."),
            (" ", "N.-J. de los Ríos raised one hand."),
            (" ", "N.-J. ’t Hooft raised one hand."),
            (" ", "N.-J. ibn Saïd raised one hand."),
            (" ", "N.-J. bin Salman raised one hand."),
            (" ", "N.-J. ben Youssef raised one hand."),
            (" ", "N.-J. bint Salim raised one hand."),
            (" ", "N.-J. ap Rhys raised one hand."),
            (" ", "N.-J. ferch Rhys raised one hand."),
            (" ", "N.-J. bat Cohen raised one hand."),
            (" ", "N.-J. al Mansour raised one hand."),
            (" ", "N.-J. af Geijerstam raised one hand."),
            (" ", "N.-J. el Sayed raised one hand."),
            (" ", "N.-J. d'Orsay raised one hand."),
            (" ", "N.-J. van der Velde raised one hand."),
            (" — ", "The officer stood still."), ("; ", "The officer stood still."),
        )
        readings = [(pronoun_speech, command, join, action) for join, action in actions]
        readings.extend((
            ('I called the “new” owners', command, " — ", "The guard stepped aside."),
            ('I called the “new” owners', 'Never say “that” again', " — ", "The guard stepped aside."),
            ('I saw both “new” owners', 'Put your “new” keys on my desk', " — ", "The guard stepped aside."),
            ('I saw both “new” owners', 'Put YOUR “new” keys away', " — ", "The guard stepped aside."),
            ('I saw both “new” owners', 'Open the “old” gate', " — ", "The guard stepped aside."),
            ('I saw both “new” owners', command, " — ", "The guard stepped aside."),
            ('I called both “new” owners', command, " — ", "The guard opened the door."),
            ('I called both “new” owners', command, " — ", "The guard nodded."),
            ('I called both “new” owners', command, " — ", "The guard saluted."),
            ('I called both “new” owners', command, " — ", "The guard gasped."),
            ('I phoned both “new” owners', command, " — ", "The guard gasped in surprise."),
            ('I phoned both “new” owners', command, " — ", "The guard gasped for air."),
            ('I phoned both “new” owners', command, " — ", "The guard gasped for help."),
            ('I phoned both “new” owners', command, " — ", "The guard crouched to pick up the key."),
            ('A book is titled Open the iPhone Settings. I gave them the following order aloud. '
             'I saw both “new” owners', 'Open the “iPhone” Settings', " — ", "The guard nodded."),
            ('A book is titled Open the iPhone Settings. I gave them the following order aloud! '
             'I saw both “new” owners', 'Open the “iPhone” Settings', " — ", "The guard nodded."),
            ('A book is titled Open the iPhone Settings. The owners have never owned a copy. '
             'I saw both “new” owners', 'Open the “iPhone” Settings', " — ", "The guard nodded."),
            ('I phoned both “new” owners', 'Open the “red” door', " — ", "The guard saluted."),
            ('I called both “new” owners', command, " — ", "The guard turned toward the door."),
            ('I called both “new” owners', command, " — ", "The guard stepped aside near the door."),
            ('I called both “new” owners', 'Never say “that” again', " — ",
             "The guard stepped aside to let them pass."),
        ))
        for opener, closer, inner_open, inner_close in (("‘", "’", "'", "'"), ("'", "'", "‘", "’")):
            for first, second, join, action in readings:
                with self.subTest(opener=opener, first=first, second=second, join=join, action=action):
                    first_para = f"{first}{closer} {inner_open}{second}{inner_close}{join}{action}"
                    source = f"{opener}{first_para}\u2029{opener}{final}{closer} she said."
                    combined = [{"type": "SPOKEN", "text": first_para}] + ending
                    separate = [{"type": "SPOKEN", "text": first}, {"type": "SPOKEN", "text": second},
                                {"type": "NARRATOR", "text": action}] + ending
                    self._assert_wrong_quote_paste_keeps_truthful_retry(source, combined, separate)

    def test_an_action_after_a_completed_quote_does_not_confirm_continuation(self):
        final = "We can go, not yet,"
        ending = [{"type": "SPOKEN", "text": final}, {"type": "NARRATOR", "text": "she said."}]
        for first, second, join, action in (
                ('Tell “them” to call us', 'Walk “now”!', " ", "The officer stood still."),
                ('I phoned both “new” owners', 'Walk “now”', " — ", "The guard crouched to pick up the."),
                ('I phoned both “new” owners', 'Walk “now”', " — ", "The guard gasped to open the.")):
            with self.subTest(action=action):
                prefix = f"‘{first}’ '{second}'{join}{action}"
                source = f"{prefix}\u2029‘{final}’ she said."
                readings = (
                    [{"type": "SPOKEN", "text": prefix[1:]}] + ending,
                    [{"type": "SPOKEN", "text": first}, {"type": "SPOKEN", "text": second},
                     {"type": "NARRATOR", "text": action}] + ending,
                )
                analysis = analyze_outer_quote_regions(source)
                harness = self._failed_segment_harness(source)
                try:
                    before = harness.snapshot()
                    checkpoint = Path(three_pass_checkpoint_path(str(harness.script_path)))
                    token = script.get_script_recovery_token(json.loads(checkpoint.read_text()))
                    for rows in readings:
                        for supplied in (None, analysis):
                            self.assertFalse(validate_segment_quality(
                                source, rows, quote_analysis=supplied)["passed"])
                        refused = script.apply_manual_recovery(
                            rows, "manual", expected_checkpoint_token=token)
                        self.assertFalse(refused["accepted"], refused)
                        self.assertEqual(before, harness.snapshot())
                finally:
                    harness.close()

    def test_repeated_title_cannot_borrow_later_speech_during_recovery(self):
        narration = "she said, displaying 'card “North”' to the guides’ faces."
        lead = f"{narration} She entered the title"
        source = f"‘Yes’ {lead} ‘The Odyssey.’ in the catalog. Anna said ‘The Odyssey.’"
        first = {"type": "SPOKEN", "text": "Yes"}
        title = {"type": "SPOKEN", "text": "The Odyssey."}
        wrong = [first, {"type": "NARRATOR", "text": lead}, title,
                 {"type": "NARRATOR", "text": "in the catalog. Anna said"}, title]
        correct = [first, {"type": "NARRATOR",
                           "text": f"{lead} ‘The Odyssey.’ in the catalog. Anna said"}, title]
        self._assert_wrong_quote_paste_keeps_truthful_retry(source, wrong, correct)

    def _assert_wrong_quote_paste_keeps_truthful_retry(self, source, wrong, truthful):
        harness = self._failed_segment_harness(source)
        try:
            before = harness.snapshot()
            checkpoint = Path(three_pass_checkpoint_path(str(harness.script_path)))
            token = script.get_script_recovery_token(json.loads(checkpoint.read_text()))
            refused = script.apply_manual_recovery(
                wrong, "manual", expected_checkpoint_token=token)
            self.assertFalse(refused["accepted"], refused)
            self.assertEqual(before, harness.snapshot())
            accepted = script.apply_manual_recovery(
                truthful, "manual", expected_checkpoint_token=token)
            self.assertTrue(accepted["accepted"], accepted)
        finally:
            harness.close()

    def test_catalog_titles_and_reported_words_keep_their_source_roles(self):
        narration = (
            "she said, holding up 'Exhibit “A”' to the jurors’ faces. "
            "They silently entered book titles into the catalog.")
        for lead, quote, tail, spoken in (
                ("She entered the title", "Where Is Home?", "\nShe said nothing else that day.", False),
                ("She entered the title", "The Odyssey", ",\n he said.", False),
                ("She entered the title:", "Where Is Home?", ", he said.", False),
                ("She entered the title,", "The Odyssey", ", he said.", False),
                ("She sorted it under", "The Odyssey", ", he said, and returned it.", False),
                ("She recorded", "The Odyssey", ", he said, in the catalog.", False),
                ("She shouted the words", "Stop now", " to the waiting driver.", True),
                ("She said the word", "Stop", " quietly to him.", True),
                ("She whispered the password", "Silver birch", " into the microphone.", True)):
            with self.subTest(lead=lead, quote=quote, tail=tail):
                prefix = f"{narration} {lead}"
                continuation = f"{prefix} ‘{quote}’{tail}"
                first = {"type": "SPOKEN", "text": "Yes"}
                narration_rows = [first, {"type": "NARRATOR", "text": continuation}]
                speech_rows = [
                    first, {"type": "NARRATOR", "text": prefix},
                    {"type": "SPOKEN", "text": quote},
                    {"type": "NARRATOR", "text": tail.strip()},
                ]
                wrong, truthful = ((narration_rows, speech_rows) if spoken
                                   else (speech_rows, narration_rows))
                self._assert_wrong_quote_paste_keeps_truthful_retry(
                    f"‘Yes’ {continuation}", wrong, truthful)

    def test_complete_reporting_clauses_determine_later_quote_roles(self):
        stem = "she said, holding up 'Exhibit “A”' to the jurors’ faces."
        for lead, quote, tail, spoken in (
                ("She cataloged the book called", "Where Is Home?", ", he said, before shelving it.", False),
                ("She shelved the book named", "Where Is Home?", ", he said,\n before returning to the desk.", False),
                ("The book was called", "Where Is Home?", "\nShe said quietly that the catalog was complete.", False),
                ("The book was called", "Where Is Home?", ".\nShe said quietly that the catalog was complete.", False),
                ("She recorded", "Where Is Home?", "—he said—in the catalog.", False),
                ("She said the word", "Stop", " in this sentence was redundant.", False),
                ("She said the word", "Stop", " usually appears in legal notices.", False),
                ("She said the word", "Stop", "\n and its plural were banned from the signs.", False),
                ("She shouted the final words", "Stop now", " to the driver.", True),
                ("She screamed the words", "Stop now", " to the driver.", True),
                ("She repeated the exact words", "Stop now", " to the driver.", True),
                ("", "Stop!", " she said again.", True),
                ("", "Stop!", " she said very quietly.", True),
                ("", "Stop!", "—she said, louder this time.", True),
                ("She shouted", "Stop!", "—then fled the hall.", True)):
            with self.subTest(lead=lead, tail=tail):
                prefix = f"{stem} {lead}".rstrip()
                continuation = f"{prefix} ‘{quote}’{tail}"
                first = {"type": "SPOKEN", "text": "Yes"}
                narration = [first, {"type": "NARRATOR", "text": continuation}]
                speech = [first, {"type": "NARRATOR", "text": prefix},
                          {"type": "SPOKEN", "text": quote},
                          {"type": "NARRATOR", "text": tail.strip()}]
                wrong, correct = (narration, speech) if spoken else (speech, narration)
                self._assert_wrong_quote_paste_keeps_truthful_retry(
                    f"‘Yes’ {continuation}", wrong, correct)

    def test_reporting_modifiers_keep_the_quote_bound_to_its_clause(self):
        stem = "she said, holding up 'Exhibit “Q”' to the jurors’ faces."
        for lead, quote, tail, spoken in (
                ("She repeated the word", "Stop", " from the U.S. edition was misspelled.", False),
                ("She replied the word", "Stop", " from the U.S. edition was misspelled.", False),
                ("She said the password", "Silver birch", " from the No. 2 manual was obsolete.", False),
                ("She said the password", "Silver birch", " from the U.S.\u2028field guide was obsolete.", False),
                ("She said the password", "Silver birch", " from the v2.5.4 manual was obsolete.", False),
                ("She said the password", "Silver birch", " from the v2.2027 manual was obsolete.", False),
                ("She said the password", "Silver birch", " from the v2.5 3rd edition was obsolete.", False),
                ("She said the password", "Silver birch", " from the v2.5 No. 2 manual was obsolete.", False),
                ("She said the password", "Silver birch", " from the 2.718 training manual was obsolete.", False),
                ("She said the password", "Silver birch", " from the E.E.C. manual was obsolete.", False),
                ("Mara said", "Silver birch", "\u2028was the password she chose.", False),
                ("Mara said", "Silver birch", "\nwas the password she chose.", False),
                ("Mara said", "Silver birch", "\r\nwas the password she chose.", False),
                ("Mara said,", "Run…", "\u2028The door was closing.", True),
                ("Mara said", "Run…", "\nThe door was closing.", True),
                ("Mara said", "Run！", "\r\nThe door was closing.", True),
                ("Mara said", "Silver birch", "\u2028first became the password in April.", False),
                ("Mara said", "Silver birch", "\u2028in its original form was the password.", False),
                ("Mara said", "Hairspray!", "\u2028was the play she remembered.", False),
                ("Mara said", "Oh!", " had been the working title.", False),
                ("Mara said", "Run!", " was she serious?", True),
                ("Mara said,", "Run!", " then remained rooted to the spot.", True),
                ("Mara said", "Run!", " then remained standing.", True),
                ("They named their robot Freeze! yesterday. Mara said", "Freeze!",
                 " then remained motionless. Its servomotors had locked.", False),
                ("The museum lent out the painting Wow! yesterday. Mara said", "Wow!",
                 " then remained there. Its frame was broken during shipment.", False),
                ("Mara said,", "Run!", " then remained silent until daylight.", True),
                ("Mara said:", "Run", "\u2028was anyone outside the apartment?!", True),
                ("Mara said:", "Run", "\u2028did the guard hear her?!", True),
                ("Mara said:", "Run", "\u2028wasn’t the west door unlocked?!", True),
                ("Mara said:", "Run", " why did the guard stay behind?", True),
                ("Mara said:", "Run", "\u2028who opened the west door?", True),
                ("On Tuesday, Mara said:", "Run", "\u2028The door was closing.", True),
                ("At dawn, Mara said:", "Run", "\u2028The door was closing.", True),
                ("After the roll-call, Mara said:", "Run", "\u2028The door was closing.", True),
                ("Élodie said:", "Run", "\u2028The door was closing.", True),
                ("Łucja said:", "Run", "\u2028The door was closing.", True),
                ("Юлия said:", "Run", "\u2028The door was closing.", True),
                ("ǅana said:", "Run", "\u2028The door was closing.", True),
                ("Z\u030cofie said:", "Run", "\u2028The door was closing.", True),
                ("李明 said:", "Run", "\u2028The door was closing.", True),
                ("A\u0331na said:", "Run", "\u2028The door was closing.", True),
                ("", "Run?", " Łucja said. The door was closing.", True),
                ("With a sigh, Mara said:", "Run", "\u2028The door was closing.", True),
                ("With a sigh (her third), Mara said:", "Run", "\u2028The door was closing.", True),
                ("Near the U.S. booth, Mara said:", "Run", "\u2028The door was closing.", True),
                ("At the U.S. Embassy, Mara said:", "Run", "\u2028The door was closing.", True),
                ("At 8 a.m., Mara said:", "Run", "\u2028The door was closing.", True),
                ("With Dr. Vale nearby, Mara said:", "Run", "\u2028The door was closing.", True),
                ("After meeting Prof. Vale, Mara said:", "Run", "\u2028The guard left.", True),
                ("After meeting Prof. de Vale, Mara said:", "Run", "\u2028The guard left.", True),
                ("After meeting Prof. d’Arcy, Mara said:", "Run", "\u2028The guard left.", True),
                ("After meeting Prof. dʼArcy, Mara said:", "Run", "\u2028The guard left.", True),
                ("After visiting Apt. No. 7, Mara said:", "Run", "\u2028The guard left.", True),
                ("After reading Figs. 7 (b) – 9 (a), Mara said:", "Run", "\u2028The guard left.", True),
                ("After reading Figs. S7 (b) – S9 (a), Mara said:", "Run", "\u2028The guard left.", True),
                ("After driving 10 m., Mara said:", "Run", "\u2028The guard left.", True),
                ("After driving 1.5 km., Mara said:", "Run", "\u2028The guard left.", True),
                ("After looking up Fig. 7, Mara said:", "Run", "\u2028The guard left.", True),
                ("After reading Fig. 7(b), Mara said:", "Run", "\u2028The guard left.", True),
                ("After reading Fig. 7–9, Mara said:", "Run", "\u2028The guard left.", True),
                ("After reading Figs. 7b–9a, Mara said:", "Run", "\u2028The guard left.", True),
                ("After reading Figs. 7(b)–9(a), Mara said:", "Run", "\u2028The guard left.", True),
                ("After reading Figs. 7(b) – 9(a), Mara said:", "Run", "\u2028The guard left.", True),
                ("After reading Fig. 7(a)–(d), Mara said:", "Run", "\u2028The guard left.", True),
                ("After driving 2.5 km. uphill, Mara said:", "Run", "\u2028The guard left.", True),
                ("After driving 2.5 km. southeast, Mara said:", "Run", "\u2028The guard left.", True),
                ("The distance was 2.5 km. Outside, Mara said:", "Run", "\u2028The guard left.", True),
                ("They drove 2.5 km. East of the bridge, Mara said:", "Run", "\u2028The guard left.", True),
                ("The drawing was Fig. 7.2. Mara said:", "Run", "\u2028The guard left.", True),
                ("After measuring 30 mm., Mara said:", "Run", "\u2028The guard left.", True),
                ("We drove 10 km. Mara said:", "Run", "\u2028The guard left.", True),
                ("Long after they met Prof. Vale, Mara said:", "Run", "\u2028The guard left.", True),
                ("After travelling 5 km., Mara said:", "Run", "\u2028The guard left.", True),
                ("After leaving Apt. 7, Mara said:", "Run", "\u2028The guard left.", True),
                ("A little later, Mara said:", "Run", "\u2028The guard left.", True),
                ("The meeting ended at 8 a.m. Mara said:", "Run", "\u2028The guard left.", True),
                ("Once more, Mara said:", "Run", "\u2028The door was closing.", True),
                ("Very quietly, Mara said:", "Run", "\u2028The door was closing.", True),
                ("Suddenly, Mara said:", "Run", "\u2028The door was closing.", True),
                ("Early that morning, Mara said:", "Run", "\u2028The door was closing.", True),
                ("With a long, steady breath, Mara said:", "Run", "\u2028The door was closing.", True),
                ("At dawn, near the entrance, after the rehearsal, with a sigh, Mara said:",
                 "Run", "\u2028The door was closing.", True),
                ("Between the songs, Mara said:", "Run", "\u2028The door was closing.", True),
                ("At dawn, near the entrance, after the rehearsal, Mara said:",
                 "Run", "\u2028The door was closing.", True),
                ("During the rehearsal, Mara said:", "Run", "\u2028The door was closing.", True),
                ("After the annual rehearsal in the rented auditorium, Mara said:",
                 "Run", "\u2028The door was closing.", True),
                ("After the rehearsal, near the entrance, Mara said:",
                 "Run", "\u2028The door was closing.", True),
                ("They named their robot Freeze! yesterday.\u2029Mara said,", "Freeze!",
                 " then remained motionless. She refused to answer.", True),
                ("Mara said", "Hairspray!", "\u2028opens at a quarter past eight tonight.", False),
                ("Mara said", "Hairspray!", "\u2028opens at a quarter to eight tonight.", False),
                ("Mara said", "Hairspray!", "\u2028closes at noon tomorrow for renovation.", False),
                ("Mara said", "Hairspray!", "\u2028closed at eight after the evening show.", False),
                ("Mara said", "Hairspray!", "\u2028won three awards at the festival.", False),
                ("Mara said", "Hairspray!", "\u2028lost three awards at the festival.", False),
                ("Mara said", "Hairspray!", "\u2028opened last night after the rehearsal.", False),
                ("Mara said", "Hairspray!", "\u2028opens tomorrow night.", False),
                ("Mara said", "Hairspray!", "\u2028opens next week.", False),
                ("Mara said", "Hairspray!", "\u2028opened in October.", False),
                ("Mara said", "Hairspray!", "\u2028opened in 2025.", False),
                ("Mara said", "Hairspray!", "\u2028opens on Friday.", False),
                ("Mara said", "Hairspray!", "\u2028opens Friday.", False),
                ("Mara said", "Hairspray!", "\u2028opens next Friday.", False),
                ("Mara said", "Hairspray!", "\u2028does not open on Friday.", False),
                ("Mara said", "Hairspray!", "\u2028does open on Friday.", False),
                ("Mara said", "Hairspray!", "\u2028will not open until Friday.", False),
                ("Mara said", "Hairspray!", "\u2028opens on Fri.", False),
                ("Mara said", "Hairspray!", "\u2028opens on Thurs.", False),
                ("Mara said", "Hairspray!", "\u2028can open next Friday.", False),
                ("Mara said", "Hairspray!", "\u2028will open this coming Friday.", False),
                ("Mara said", "Hairspray!", "\u2028opens on Sept. 4.", False),
                ("Mara said", "Hairspray!", "\u2028opens Sept. 4.", False),
                ("Mara said", "Hairspray!", "\u2028opens by Sept. 4.", False),
                ("Mara said", "Hairspray!", "\u2028opens on the 4th of September.", False),
                ("Mara said", "Hairspray!", "\u2028will finally open September 4.", False),
                ("Mara said", "Hairspray!", "\u2028closes for renovations.", False),
                ("Mara said", "Hairspray!", "\u2028opens September 4. They decided to", False),
                ("Mara said", "Hairspray!", "\u2028opens its doors to the public on September 4.", False),
                ("Mara said", "Hairspray!", "\u2028(according to the playbill) opens September 4 at noon.", False),
                ("Mara said", "Hairspray!", "\u2028(per Dr. Vale) opens September 4 at noon.", False),
                ("Mara said", "Hairspray!", "\u2028(per Prof. Vale) opens September 4 at noon.", False),
                ("Mara said", "Hairspray!", "\u2028(per Prof. de Vries) opens September 4 at noon.", False),
                ("Mara said", "Hairspray!", "\u2028(per Prof. J. Vale) opens September 4 at noon.", False),
                ("Mara said", "Hairspray!", "\u2028(per Prof. J.R. Vale) opens September 4 at noon.", False),
                ("Mara said", "Hairspray!", "\u2028(per Prof. J.-P. Vale) opens September 4 at noon.", False),
                ("Mara said", "Hairspray!", "\u2028(per Prof. É. Vale) opens September 4 at noon.", False),
                ("Mara said", "Hairspray!", "\u2028(per Col. J. Vale) opens September 4 at noon.", False),
                ("Mara said", "Hairspray!", "\u2028(per Sgt. J.R. Vale) opens September 4 at noon.", False),
                ("Mara said", "Hairspray!", "\u2028(per Capt. Mara J. Vale) opens September 4 at noon.", False),
                ("Mara said", "Hairspray!", "\u2028(per Dr. M. J. Vale Jr.) opens at noon.", False),
                ("Mara said", "Hairspray!", "\u2028(per Dr. M. J. Vale Jr. and Bea) opens at noon.", False),
                ("Mara said", "Hairspray!", "\u2028(per Prof. J.R. Évain) opens September 4 at noon.", False),
                ("Mara said", "Hairspray!", "\u2028(per Sgt. J.R. Vale) is scheduled to open on September 4.", False),
                ("Mara said", "Hairspray!", "\u2028was originally expected to reopen.", False),
                ("Mara said", "Hairspray!", "\u2028was originally expected to reopen soon.", False),
                ("Mara said", "Hairspray!", "\u2028(per Prof. J. Vale) is slated to reopen.", False),
                ("Mara said", "Hairspray!", "\u2028is booked to open", False),
                ("Mara said", "Hairspray!", "\u2028was booked to reopen for her.", False),
                ("Mara said", "Hairspray!", "\u2028is booked to reopen without telling her.", False),
                ("Mara said", "Hairspray!", "\u2028is planning to reopen without consulting her.", False),
                ("Mara said", "Hairspray!", "\u2028is planning to reopen without first consulting her.", False),
                ("Mara said", "Hairspray!", "\u2028is set to close beside his.", False),
                ("Mara said", "Hairspray!", "\u2028is booked for next Tuesday.", False),
                ("Mara said", "Hairspray!", "\u2028is scheduled to close behind her.", False),
                ("Mara said", "Hairspray!", "\u2028is planning to reopen.", False),
                ("Mara said", "Hairspray!", "\u2028(per Dr. Vale) opens September 4. They plan to", False),
                ("Mara said", "Hairspray!", "\u2028will be opening on September 4 at noon.", False),
                ("Mara said", "Hairspray!", "\u2028might be opening next weekend at noon.", False),
                ("Mara said", "Hairspray!", "\u2028should have been opening next weekend at noon.", False),
                ("Mara said", "Hairspray!", "\u2028had already been opening at noon.", False),
                ("Mara said", "Hairspray!", "\u2028will have opened by Friday.", False),
                ("Mara said", "Hairspray!", "\u2028might have been reopened by Friday.", False),
                ("Mara said", "Hairspray!", "\u2028has closed for the season.", False),
                ("Mara said", "Hairspray!", "\u2028opens September 4, but she’ll come in.", False),
                ("Mara said", "Hairspray!", "\u2028opens September 4 and the audience will line up.", False),
                ("Mara said", "Hairspray!", "\u2028opens September 4 and the audience will queue up.", False),
                ("Mara said", "Hairspray!", "\u2028won a Tony. Tonight she'll", False),
                ("Mara said", "Hairspray!", "\u2028opens in two and a half weeks.", False),
                ("Mara said", "Hairspray!", "\u2028will open tomorrow.", False),
                ("Mara said", "Hairspray!", "\u2028opens in two minutes.", False),
                ("Mara said", "Hairspray!", "\u2028opened before noon.", False),
                ("Mara said", "Hairspray!", "\u2028opens this weekend.", False),
                ("Mara said", "Hairspray!", "\u2028opens at dusk.", False),
                ("Mara said", "Hairspray!", "\u2028wins several awards every year.", False),
                ("Mara said", "Hairspray!", "\u2028received three awards at the festival.", False),
                ("Mara said", "Hairspray!", "\u2028received the critics’ award at the festival.", False),
                ("Mara said", "Hairspray!", "\u2028received an Oscar at the festival.", False),
                ("Mara said", "Hairspray!", "\u2028received the Oscar.", False),
                ("Mara said", "Hairspray!", "\u2028received both Oscars.", False),
                ("Mara said", "Hairspray!", "\u2028received five Oscars.", False),
                ("Mara said", "Hairspray!", "\u2028received two Academy Awards.", False),
                ("Mara said", "Hairspray!", "\u2028received thirteen Tonys.", False),
                ("Mara said", "Hairspray!", "\u2028received a pair of Tonys.", False),
                ("Mara said", "Hairspray!", "\u2028did receive three Academy Awards.", False),
                ("Mara said", "Hairspray!", "\u2028had received thirteen Tonys.", False),
                ("Mara said", "Hairspray!", "\u2028had already received thirteen Tonys.", False),
                ("Mara said", "Hairspray!", "\u2028has not yet received a Tony.", False),
                ("Mara said", "Hairspray!", "\u2028missed out on a Tony.", False),
                ("Mara said", "Hairspray!", "\u2028did not miss out on a Tony.", False),
                ("Mara said", "Hairspray!", "\u2028has missed out on a Tony.", False),
                ("Mara said", "Hairspray!", "\u2028will miss out on a Tony.", False),
                ("Mara said", "Hairspray!", "\u2028should not miss out on a Tony.", False),
                ("Mara said", "Hairspray!", "\u2028ought to win a Tony.", False),
                ("Mara said", "Hairspray!", "\u2028could have been nominated for a Tony.", False),
                ("Mara said", "Hairspray!", "\u2028has already been nominated for a Tony.", False),
                ("Mara said", "Hairspray!", "\u2028must have missed out on a Tony.", False),
                ("Mara said", "Hairspray!", "\u2028had only just received a Tony.", False),
                ("Mara said", "Hairspray!", "\u2028received two more Tonys.", False),
                ("Mara said", "Hairspray!", "\u2028will receive an Oscar.", False),
                ("Mara said", "Hairspray!", "\u2028received exactly thirteen Tonys.", False),
                ("Mara said", "Hairspray!", "\u2028The play will be opening Friday.", True),
                ("Mara said", "Hairspray!", "\u2028opens at approximately eight tonight.", False),
                ("Mara said", "Hairspray!", "\u2028closed last night after forty shows.", False),
                ("Mara said", "Hairspray!", " has never been the working title.", False),
                ("Mara said", "Hairspray!", " isn’t the working title.", False),
                ("Mara didn’t say", "Hairspray!", " was the final showing, did she?", False),
                ("Mara did not actually say", "Hairspray!", " was the final showing, did she?", False),
                ("Mara didn’t tell Lena", "Hairspray!", " was the final showing, did she?", False),
                ("Mara said", "Hairspray!", " was a hit at the festival, wasn’t it?", False),
                ("Mara said:", "Hairspray!", "\u2028was a hit at the festival, wasn’t it?", False),
                ("Mara said", "Hairspray!", " will be revived this year, won’t it?", False),
                ("Mara said", "Hairspray!", " was the final showing, wasn’t it?", False),
                ("Mara said", "Hairspray!", " was the final showing， didn’t she？", False),
                ("Mara shouted the exact words", "Run", " then remained silent； she held her breath.", True),
                ("Mara shouted the exact words", "Run!", " from the Rev. 2 handbook.", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Then the guard left.", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… The guard nodded.", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Mara reached for the latch.", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Really?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… The guard saluted.", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… The guard gasped.", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… The guard gasped in surprise.", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… The guard crouched to look up.", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… The guard crouched to let them in.", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can you please move over?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can you move right over?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can you turn it right off?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can you turn the radio off?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can you switch both lamps off?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can you pick the towels up?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can you pick Ada and me up?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can you bring Ada Vale and me in?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can you bring Ada, Bea, and Cal in?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can you bring Ada and Bea in?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Could you have turned the radio off?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can you let Ada in?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can you come right in?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can you move it over?", True),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… Who did you speak to after lunch, and who did you travel with?", True),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… When did you leave, and which clerk did you travel with?", True),
                ("She said the exact words", "Run",
                 " from the Rev. 2 handbook… When did you leave, and which other night clerk did you travel with?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… The guard crouched to pick up the key and leave.", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… All set?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Ready to go?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Anybody home?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Any questions?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Anyone still here?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Ready for another round?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Ready to open the door?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Ready to go with Jo?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Ready to put the key on the shelf?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Ready to put it in?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Ready to give up?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can you hold on?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can you calm down?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… What did you compare the key against?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… What did you order while waiting for the delivery to arrive?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… The guard crouched to compare the key against the drawing.", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Ready to sign in?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Is there anybody to talk to?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… The guard crouched to reach for it.", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… What did you buy and then return?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Are you waiting for the delivery to arrive?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Can he speak to Jo?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Is anyone else still outside?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Anybody still waiting outside?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Any questions about it?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Anything wrong?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Anyone for tea?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Who did you go with?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… Is she ready to leave?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… No one else?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook… The guard?", True),
                ("She said the exact words", "Run", " from the Rev. 2 handbook... The guard left.", True),
                ("She said the exact words", "Run", " from the Sec. 2 bunker… Was the guard listening?", True),
                ("Mara shouted the exact words", "Run!", " from the No. 2 stage.", True),
                ("She said the password", "Silver birch",
                 " from the v2.5 No. 2 Owner’s Manual was obsolete.", False),
                ("She said the password", "Silver birch",
                 " from the Vol. 2 Owner’s Manual was obsolete.", False),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 Owner’s Manual was obsolete.", False),
                ("She said the password", "Silver birch", " from the Rev. 2 handbook… was obsolete.", False),
                ("She said the password", "Silver birch", " from the Rev. 2 handbook... was obsolete.", False),
                ("She said the password", "Silver birch", " from the Rev. 2 handbook… had changed.", False),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… had changed because she hadn't finished.", False),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she hadn’t yet changed it.", False),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll reset it.", False),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll soon reset it.", False),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work because she’ll tomorrow morning reset it.", False),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work on the side door.", False),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… didn't work if the latch was open.", False),
                ("She said the password", "Silver birch",
                 " from the Rev. 2 handbook… did not work with either switch.", False),
                ("She said the password", "Silver birch",
                 " from the Rev.2 Owner’s Manual was obsolete.", False),
                ("She said the password", "Silver birch",
                 " from the Iss. 2 Owner’s Manual was obsolete.", False),
                ("She said the password", "Silver birch",
                 " from the No. 2 Revised Owner’s Manual was obsolete.", False),
                ("She said the password", "Silver birch",
                 " from the v2.5 Vol． 2 Owner’s Manual was obsolete.", False),
                ("The display flashed Alert! at dawn. Mara said", "Alert!",
                 " then remained there for three days. The warning was still visible.", False),
                ("They named their robot Freeze! yesterday. Mara said:", "Freeze!",
                 " then remained motionless. She refused to answer.", True),
                ("Mara said,", "Run!",
                 " then remained silent until the first light of the next day.", True),
                ("Mara said", "Hairspray!", " hasn't been the working title since June.", False),
                ("Mara said", "Hairspray!", " didn't open until eight.", False),
                ("Mara said", "Hairspray!", "\u2028opened around eight.", False),
                ("Mara said", "Hairspray!", "\u2028opened at about eight.", False),
                ("Mara said", "Hairspray!", "\u2028opens at half past eight tonight.", False),
                ("At the door, Mara said:", "Run", "\u2028The door was closing.", True),
                ("That morning, Mara said:", "Run", "\u2028The door was closing.", True),
                ("Mara said：", "Run", "\u2028The door was closing.", True),
                ("Mara said，", "Run", "\u2028The door was closing.", True),
                ("Mara shouted the exact words", "Run!", " then remained silent.", True),
                ("", "Run!", " she said then remained silent.", True),
                ("Mara shouted the exact words", "Run", " then left。 The guards scattered.", True),
                ("Mara shouted the exact words", "Run", "... The guards scattered.", True),
                ("Mara said", "Hairspray!", " was the last showing, did she not?", False),
                ("She said the password", "Silver birch", " from the v2.5 No. 2 Manual was obsolete.", False),
                ("Mara said", "Hairspray!", " had not been the working title.", False),
                ("Mara said", "Hairspray!", "\u2028opened at eight.", False),
                ("Mara said", "Hairspray!", " was the last showing, didn't she?", False),
                ("Mara said", "Hairspray!", "\u2028was the last showing, didn’t she？", False),
                ("Outside, Mara said:", "Run", "\u2028The door was closing.", True),
                ("The glass cracked。Mara said,", "Run!", "\u2028The door was closing.", True),
                ("Mara shouted the exact words", "Run", "。 The guards scattered.", True),
                ("Mara shouted the exact words", "Run", " … then ran.", True),
                ("She said the password", "Silver birch",
                 " from the v2.5 Owner’s Manual was obsolete.", False),
                ("She said the password", "Silver birch",
                 " from the v2.5 User Guide was obsolete.", False),
                ("She said the password", "Silver birch",
                 " from the v2.5 API Reference was obsolete.", False),
                ("She said the password", "Silver birch",
                 " from the U.N.E.S.C.O. Report was obsolete.", False),
                ("Mara said", "Silver birch", " (and believed it) was the password.", False),
                ("Mara said", "Silver birch", " and its variants were forbidden.", False),
                ("She said the password", "Silver birch", " from the U.N.E.S.C.O. report was obsolete.", False),
                ("She said the password", "Silver birch", " from the U.N.I.C.E.F. handbook was obsolete.", False),
                ("She said the password", "Silver birch", " from the v2.5 owner's manual was obsolete.", False),
                ("She said the password", "Silver birch", " from the v2.5 service manual was obsolete.", False),
                ("She said the password", "Silver birch", " from the v2.5 user guide was obsolete.", False),
                ("She said the password", "Silver birch", " from the v2.5 API reference was obsolete.", False),
                ("She said the password", "Silver birch", " from the v2.1 manual no longer worked.", False),
                ("She screamed the two words", "Stop now", " to the driver.", True),
                ("She called out the words", "Stop now", " to the driver.", True),
                ("She\u00a0shouted\u00a0the\u00a0words", "Stop now", " to the driver.", True),
                ("She\u202fshouted\u202fthe\u202fwords", "Stop now", " to the driver.", True),
                ("", "Stop!", " she said quietly to Alice.", True),
                ("", "Stop!", " she said under her breath.", True),
                ("", "Stop!", " she said softly and clearly.", True),
                ("", "Stop!", " she very quietly said.", True),
                ("", "Stop!", " said Alice again.", True),
                ("", "Stop!", " she said and slammed the door.", True),
                ("", "Stop!", " she said then left.", True),
                ("She said the word", "Stop", " then left.", True),
                ("She shouted the words", "Stop now", " to get his attention.", True),
                ("She shelved the book formally titled", "Where Is Home?",
                 ", he said, before locking the door.", False),
                ("She filed the booklet entitled", "Where Is Home?", ", he said, under reports.", False),
                ("She reopened the project named", "Where Is Home?", ", he said, before leaving.", False)):
            with self.subTest(lead=lead, tail=tail):
                prefix = f"{stem} {lead}".rstrip()
                continuation = f"{prefix} ‘{quote}’{tail}"
                first = {"type": "SPOKEN", "text": "Yes"}
                # TXT source loading normalizes CRLF before recovery.
                narration = [first, {"type": "NARRATOR",
                                     "text": continuation.replace("\r\n", "\n")}]
                speech = [first, {"type": "NARRATOR", "text": prefix},
                          {"type": "SPOKEN", "text": quote},
                          {"type": "NARRATOR", "text": tail.strip()}]
                wrong, correct = (narration, speech) if spoken else (speech, narration)
                self._assert_wrong_quote_paste_keeps_truthful_retry(
                    f"‘Yes’ {continuation}", wrong, correct)

    def test_sentence_boundaries_preserve_pasted_speech(self):
        narration = "she said, holding up 'Exhibit «Q»' to the jurors’ faces."
        source = f"‘Yes’ {narration} ‘Run!’，she said. The door was closing."
        first = {"type": "SPOKEN", "text": "Yes"}
        wrong = [first, {"type": "NARRATOR",
                         "text": f"{narration} ‘Run!’，she said. The door was closing."}]
        correct = [first, {"type": "NARRATOR", "text": narration},
                   {"type": "SPOKEN", "text": "Run!"},
                   {"type": "NARRATOR", "text": "she said. The door was closing."}]
        self._assert_wrong_quote_paste_keeps_truthful_retry(source, wrong, correct)
        stem = "she said, holding up 'Exhibit “A”' to the jurors’ faces."
        for lead, quote, tail in (
                ("She repeated the word", "Stop", " from the stage. It was her last warning."),
                ("She repeated the word", "Stop", " from the stage.\r\nIt was her last warning."),
                ("She shouted the words", "Stop now", " from the balcony. Then she was quiet."),
                ("She said the password", "Silver birch", " from the doorway. It no longer worked."),
                ("(Everyone looked up. She repeated the word", "Stop", " from the stage.)"),
                ("(Everyone looked up. She repeated the word", "Stop",
                 " from the stage.) Everyone listened."),
                ("[Everyone looked up. She repeated the word", "Stop",
                 " from the stage.] Everyone listened."),
                ("[(Everyone looked up. She repeated the word", "Stop",
                 " from the stage.)] Everyone listened."),
                ("(Everyone looked up.", "Stop!", " she said.) Everyone listened.")):
            with self.subTest(lead=lead, tail=tail):
                prefix = f"{stem} {lead}"
                continuation = f"{prefix} ‘{quote}’{tail}"
                first = {"type": "SPOKEN", "text": "Yes"}
                wrong = [first, {"type": "NARRATOR", "text": continuation}]
                truthful = [
                    first, {"type": "NARRATOR", "text": prefix},
                    {"type": "SPOKEN", "text": quote},
                    {"type": "NARRATOR", "text": tail.strip()},
                ]
                self._assert_wrong_quote_paste_keeps_truthful_retry(
                    f"‘Yes’ {continuation}", wrong, truthful)

    def test_edited_title_cannot_reuse_the_utterance_evidence(self):
        first = {"type": "SPOKEN", "text": "Yes"}
        narration = "she said, holding up 'Exhibit “A”' to the jurors’ faces."
        pad = ("in the catalog. The librarian checked the accession numbers against the original ledger. "
               "Seven entries had been corrected that morning. The red marks on the margin "
               "corresponded to the corrections made while the building was closed.")
        title = "She entered the title ‘No Entry Before Dawn!’"
        spoken = "Anna shouted ‘No Entry After Dawn!’ from the hall."
        speech = {"type": "SPOKEN", "text": "No Entry After Dawn!"}
        for speech_first in (False, True):
            with self.subTest(speech_first=speech_first):
                if speech_first:
                    source = f"‘Yes’ {narration} {spoken} {title} {pad}"
                    prefix = {"type": "NARRATOR", "text": f"{narration} Anna shouted"}
                    truthful = [first, prefix, speech, {
                        "type": "NARRATOR", "text": f"from the hall. {title} {pad}"}]
                    wrong = [first, prefix, speech, {
                        "type": "NARRATOR", "text": "from the hall. She entered the title"},
                        speech, {"type": "NARRATOR", "text": pad}]
                else:
                    source = f"‘Yes’ {narration} {title} {pad} {spoken}"
                    tail = {"type": "NARRATOR", "text": "from the hall."}
                    truthful = [first, {
                        "type": "NARRATOR", "text": f"{narration} {title} {pad} Anna shouted"},
                        speech, tail]
                    wrong = [first, {
                        "type": "NARRATOR", "text": f"{narration} She entered the title"},
                        speech, {"type": "NARRATOR", "text": f"{pad} Anna shouted"}, speech, tail]
                self._assert_wrong_quote_paste_keeps_truthful_retry(source, wrong, truthful)

    def test_later_quotation_cannot_be_omitted_between_rows(self):
        stem = "she said, holding up 'Exhibit “A”' to the jurors’ faces."
        title = "She entered the title ‘No Entry!’ in the catalog."
        context = (
            "The librarian checked the accession numbers against the original ledger. "
            "Seven entries had been corrected that morning. The red marks on the margin "
            "corresponded to the corrections made while the building was closed.")
        first = {"type": "SPOKEN", "text": "Yes"}
        speech = {"type": "SPOKEN", "text": "No Entry!"}
        for speech_first in (False, True):
            if speech_first:
                before = f"{stem} Anna shouted"
                after = f"from the hall. {title} {context}"
            else:
                before = f"{stem} {title} {context} Anna shouted"
                after = "from the hall."
            source = f"‘Yes’ {before} ‘No Entry!’ {after}"
            truthful = [first, {"type": "NARRATOR", "text": before},
                        speech, {"type": "NARRATOR", "text": after}]
            without_title = []
            for row in truthful:
                if "‘No Entry!’" in row["text"]:
                    without_title.extend({"type": "NARRATOR", "text": text.strip()}
                                         for text in row["text"].split("‘No Entry!’"))
                else:
                    without_title.append(row)
            for missing, wrong in (("title", without_title),
                                   ("speech", [row for row in truthful if row is not speech])):
                with self.subTest(speech_first=speech_first, missing=missing):
                    self._assert_wrong_quote_paste_keeps_truthful_retry(source, wrong, truthful)


if __name__ == "__main__":
    unittest.main()
