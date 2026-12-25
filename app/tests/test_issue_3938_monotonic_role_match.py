"""Regression tests for #3938: monotonic token-order role matching in Step 1.

Synthetic text only (Rule 27). Covers both mislabeling directions (speech
labelled as NARRATOR and narration labelled as SPOKEN) when the opposite role
contains the same words elsewhere in the same chunk, across `llm` mode, `auto`
mode with an unclosed quotation, and `segment_chunk_adaptively`.
"""
import contextlib
import io
import json
from types import SimpleNamespace
import unittest

import generate_script as gs
import pass_quality as pq
import three_pass_generate as tp


PLAN = "parse_agreement_quote_roles_bounded_splits"


def _rows(*pairs):
    return [{"type": role, "text": text} for role, text in pairs]


def _codes(report):
    return [(finding["code"], finding.get("entry_number")) for finding in report["findings"]]


def _auto_params():
    params = gs.LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
    params.auto_quote_roles = tp.get_auto_quote_policy(PLAN)
    return params


def _llm_params():
    return gs.LLMGenParams(segmentation="llm", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)


def _stub_client(replies):
    iterator = iter(replies)

    def create(**_):
        rows = next(iterator)
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(rows, ensure_ascii=False)),
                finish_reason="stop",
            )],
            usage=None,
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


class Issue3938MonotonicRoleMatchTests(unittest.TestCase):
    """Pin both wrong directions and valid-flow preservation for #3938."""

    def test_issue_repro_speech_labelled_as_narrator_when_narration_repeats_words(self):
        source = "“Wait here.” Clara said.\n\nShe told him to wait here.\n\n“Move on.” Arthur said."
        wrong = _rows(
            ("NARRATOR", "Wait here."),
            ("NARRATOR", "Clara said."),
            ("NARRATOR", "She told him to wait here."),
            ("SPOKEN", "Move on."),
            ("NARRATOR", "Arthur said."),
        )
        truth = _rows(
            ("SPOKEN", "Wait here."),
            ("NARRATOR", "Clara said."),
            ("NARRATOR", "She told him to wait here."),
            ("SPOKEN", "Move on."),
            ("NARRATOR", "Arthur said."),
        )
        report = pq.validate_segment_quality(source, wrong)
        self.assertFalse(report["passed"], report)
        self.assertEqual([("quote_region_misclassified", 1)], _codes(report))
        self.assertTrue(pq.validate_segment_quality(source, truth)["passed"])

        # Control: non-repeating wording fails the same way on entry 1.
        other = source.replace("to wait here", "to stay")
        control_wrong = [
            wrong[0], wrong[1], {"type": "NARRATOR", "text": "She told him to stay."}, wrong[3], wrong[4],
        ]
        control_report = pq.validate_segment_quality(other, control_wrong)
        self.assertFalse(control_report["passed"])
        self.assertEqual([("quote_region_misclassified", 1)], _codes(control_report))

    def test_issue_repro_narration_labelled_as_spoken_when_speech_repeats_words(self):
        source = "“She waited by the gate.” Clara said.\n\nShe waited.\n\n“Move on.” Arthur said."
        wrong = _rows(
            ("SPOKEN", "She waited by the gate."),
            ("NARRATOR", "Clara said."),
            ("SPOKEN", "She waited."),
            ("SPOKEN", "Move on."),
            ("NARRATOR", "Arthur said."),
        )
        truth = _rows(
            ("SPOKEN", "She waited by the gate."),
            ("NARRATOR", "Clara said."),
            ("NARRATOR", "She waited."),
            ("SPOKEN", "Move on."),
            ("NARRATOR", "Arthur said."),
        )
        report = pq.validate_segment_quality(source, wrong)
        self.assertFalse(report["passed"], report)
        self.assertEqual([("quote_region_misclassified", 3)], _codes(report))
        self.assertTrue(pq.validate_segment_quality(source, truth)["passed"])

    def test_both_wrong_directions_refused_in_auto_with_unclosed_quote(self):
        cases = [
            (
                "speech_as_narrator_trailing_unclosed",
                "“Wait here.” Clara said.\n\nShe told him to wait here.\n\n“Move on.” Arthur said.\n\n“Still talking.",
                _rows(
                    ("NARRATOR", "Wait here."),
                    ("NARRATOR", "Clara said."),
                    ("NARRATOR", "She told him to wait here."),
                    ("SPOKEN", "Move on."),
                    ("NARRATOR", "Arthur said."),
                    ("SPOKEN", "Still talking."),
                ),
                _rows(
                    ("SPOKEN", "Wait here."),
                    ("NARRATOR", "Clara said."),
                    ("NARRATOR", "She told him to wait here."),
                    ("SPOKEN", "Move on."),
                    ("NARRATOR", "Arthur said."),
                    ("SPOKEN", "Still talking."),
                ),
                1,
            ),
            (
                "narration_as_spoken_trailing_unclosed",
                "“She waited by the gate.” Clara said.\n\nShe waited.\n\n“Move on.” Arthur said.\n\n“Still talking.",
                _rows(
                    ("SPOKEN", "She waited by the gate."),
                    ("NARRATOR", "Clara said."),
                    ("SPOKEN", "She waited."),
                    ("SPOKEN", "Move on."),
                    ("NARRATOR", "Arthur said."),
                    ("SPOKEN", "Still talking."),
                ),
                _rows(
                    ("SPOKEN", "She waited by the gate."),
                    ("NARRATOR", "Clara said."),
                    ("NARRATOR", "She waited."),
                    ("SPOKEN", "Move on."),
                    ("NARRATOR", "Arthur said."),
                    ("SPOKEN", "Still talking."),
                ),
                3,
            ),
            (
                "speech_as_narrator_leading_unclosed",
                "She called “Hold—“\n\n“Wait here.” Clara said.\n\nShe told him to wait here.\n\n“Move on.” Arthur said.",
                _rows(
                    ("NARRATOR", "She called"),
                    ("SPOKEN", "Hold—"),
                    ("NARRATOR", "Wait here."),
                    ("NARRATOR", "Clara said."),
                    ("NARRATOR", "She told him to wait here."),
                    ("SPOKEN", "Move on."),
                    ("NARRATOR", "Arthur said."),
                ),
                _rows(
                    ("NARRATOR", "She called"),
                    ("SPOKEN", "Hold—"),
                    ("SPOKEN", "Wait here."),
                    ("NARRATOR", "Clara said."),
                    ("NARRATOR", "She told him to wait here."),
                    ("SPOKEN", "Move on."),
                    ("NARRATOR", "Arthur said."),
                ),
                3,
            ),
        ]
        params = _auto_params()
        for label, source, wrong, truth, expected_entry in cases:
            with self.subTest(case=label):
                analysis = pq.analyze_outer_quote_regions(
                    source, auto_quote_roles=tp.get_segment_auto_quote_policy(params)
                )
                self.assertIsNone(analysis.get("auto_quote_spans"))
                self.assertTrue(analysis.get("auto_quote_unpaired_ranges"))
                bad_report = tp.validate_segment_for_params(source, wrong, params, quote_analysis=analysis)
                self.assertFalse(bad_report["passed"], bad_report)
                self.assertEqual([("quote_region_misclassified", expected_entry)], _codes(bad_report))
                good_report = tp.validate_segment_for_params(source, truth, params, quote_analysis=analysis)
                self.assertTrue(good_report["passed"], good_report["findings"])

    def test_segment_chunk_adaptively_refuses_wrong_reply_and_accepts_retry(self):
        """End-to-end check through segment_chunk_adaptively in both llm and Auto-with-unclosed-quote."""
        scenarios = [
            (
                "llm_speech_as_narrator",
                _llm_params(),
                "“Wait here.” Clara said.\n\nShe told him to wait here.\n\n“Move on.” Arthur said.",
                _rows(
                    ("NARRATOR", "Wait here."),
                    ("NARRATOR", "Clara said."),
                    ("NARRATOR", "She told him to wait here."),
                    ("SPOKEN", "Move on."),
                    ("NARRATOR", "Arthur said."),
                ),
                _rows(
                    ("SPOKEN", "Wait here."),
                    ("NARRATOR", "Clara said."),
                    ("NARRATOR", "She told him to wait here."),
                    ("SPOKEN", "Move on."),
                    ("NARRATOR", "Arthur said."),
                ),
            ),
            (
                "llm_narration_as_spoken",
                _llm_params(),
                "“She waited by the gate.” Clara said.\n\nShe waited.\n\n“Move on.” Arthur said.",
                _rows(
                    ("SPOKEN", "She waited by the gate."),
                    ("NARRATOR", "Clara said."),
                    ("SPOKEN", "She waited."),
                    ("SPOKEN", "Move on."),
                    ("NARRATOR", "Arthur said."),
                ),
                _rows(
                    ("SPOKEN", "She waited by the gate."),
                    ("NARRATOR", "Clara said."),
                    ("NARRATOR", "She waited."),
                    ("SPOKEN", "Move on."),
                    ("NARRATOR", "Arthur said."),
                ),
            ),
            (
                "auto_unclosed_speech_as_narrator",
                _auto_params(),
                "“Wait here.” Clara said.\n\nShe told him to wait here.\n\n“Move on.” Arthur said.\n\n“Still talking.",
                _rows(
                    ("NARRATOR", "Wait here."),
                    ("NARRATOR", "Clara said."),
                    ("NARRATOR", "She told him to wait here."),
                    ("SPOKEN", "Move on."),
                    ("NARRATOR", "Arthur said."),
                    ("SPOKEN", "Still talking."),
                ),
                _rows(
                    ("SPOKEN", "Wait here."),
                    ("NARRATOR", "Clara said."),
                    ("NARRATOR", "She told him to wait here."),
                    ("SPOKEN", "Move on."),
                    ("NARRATOR", "Arthur said."),
                    ("SPOKEN", "Still talking."),
                ),
            ),
            (
                "auto_unclosed_narration_as_spoken",
                _auto_params(),
                "“She waited by the gate.” Clara said.\n\nShe waited.\n\n“Move on.” Arthur said.\n\n“Still talking.",
                _rows(
                    ("SPOKEN", "She waited by the gate."),
                    ("NARRATOR", "Clara said."),
                    ("SPOKEN", "She waited."),
                    ("SPOKEN", "Move on."),
                    ("NARRATOR", "Arthur said."),
                    ("SPOKEN", "Still talking."),
                ),
                _rows(
                    ("SPOKEN", "She waited by the gate."),
                    ("NARRATOR", "Clara said."),
                    ("NARRATOR", "She waited."),
                    ("SPOKEN", "Move on."),
                    ("NARRATOR", "Arthur said."),
                    ("SPOKEN", "Still talking."),
                ),
            ),
        ]
        for label, params, source, wrong, truth in scenarios:
            with self.subTest(scenario=label):
                attempts = []
                client = _stub_client([wrong, truth])
                with contextlib.redirect_stdout(io.StringIO()):
                    result = tp.segment_chunk_adaptively(
                        client, "stub-model", source, params, attempt_sink=attempts
                    )
                self.assertEqual(truth, [{"type": row["type"], "text": row["text"]} for row in result])
                self.assertGreaterEqual(len(attempts), 2)
                self.assertEqual("quality_rejected", attempts[0]["outcome"])
                self.assertIn("quote_region_misclassified", attempts[0]["failure_codes"])
                self.assertEqual("accepted", attempts[1]["outcome"])

    def test_order_sensitive_edge_cases_and_swapped_identical_lines(self):
        def quote_codes(report):
            return [
                (finding["code"], finding.get("entry_number"))
                for finding in report["findings"]
                if finding["code"] in pq._ROW_QUOTE_CODES
            ]

        # Speech at end after identical narration.
        src_end = "She told him to wait here.\n\n“Wait here.”"
        bad_end = _rows(("NARRATOR", "She told him to wait here."), ("NARRATOR", "Wait here."))
        good_end = _rows(("NARRATOR", "She told him to wait here."), ("SPOKEN", "Wait here."))
        self.assertEqual([("quote_region_misclassified", 2)], quote_codes(pq.validate_segment_quality(src_end, bad_end)))
        self.assertTrue(pq.validate_segment_quality(src_end, good_end)["passed"])

        # Narration before identical speech with no intervening words, roles swapped.
        src_swap = "Wait here. “Wait here.”"
        bad_swap = _rows(("SPOKEN", "Wait here."), ("NARRATOR", "Wait here."))
        bad_both_spoken = _rows(("SPOKEN", "Wait here."), ("SPOKEN", "Wait here."))
        bad_both_narr = _rows(("NARRATOR", "Wait here."), ("NARRATOR", "Wait here."))
        good_swap = _rows(("NARRATOR", "Wait here."), ("SPOKEN", "Wait here."))
        self.assertEqual(
            [("quote_region_misclassified", 1), ("quote_region_misclassified", 2)],
            quote_codes(pq.validate_segment_quality(src_swap, bad_swap)),
        )
        self.assertEqual([("quote_region_misclassified", 1)], quote_codes(pq.validate_segment_quality(src_swap, bad_both_spoken)))
        self.assertEqual([("quote_region_misclassified", 2)], quote_codes(pq.validate_segment_quality(src_swap, bad_both_narr)))
        self.assertTrue(pq.validate_segment_quality(src_swap, good_swap)["passed"])

        # Narration after identical speech, no intervening words.
        src_adj = "“Wait here.” Wait here."
        bad_adj = _rows(("NARRATOR", "Wait here."), ("NARRATOR", "Wait here."))
        self.assertEqual([("quote_region_misclassified", 1)], quote_codes(pq.validate_segment_quality(src_adj, bad_adj)))

        # Repeated identical phrase in middle where first is narration, second is speech, third is narration.
        src_mid = "Wait here.\n\n“Wait here.” Clara said.\n\nShe told him to wait here."
        bad_mid = _rows(
            ("NARRATOR", "Wait here."),
            ("NARRATOR", "Wait here."),
            ("NARRATOR", "Clara said."),
            ("NARRATOR", "She told him to wait here."),
        )
        self.assertEqual([("quote_region_misclassified", 2)], quote_codes(pq.validate_segment_quality(src_mid, bad_mid)))

    def test_exempt_row_advances_cursor_past_earlier_matching_tokens(self):
        # When quoted_must_be_spoken=False, NARRATOR rows are exempt, yet must advance
        # past the speech so a later narration row cannot cheat by matching that earlier speech.
        source = "“Wait here.” Clara said.\n\nWait here."
        bad = _rows(
            ("NARRATOR", "Wait here."),
            ("NARRATOR", "Clara said."),
            ("SPOKEN", "Wait here."),
        )
        rep = pq.validate_segment_quality(
            source, bad, quoted_must_be_spoken=False, unquoted_must_be_narrator=True
        )
        self.assertFalse(rep["passed"], rep)
        self.assertEqual([("quote_region_misclassified", 3)], _codes(rep))

        # Unverified dash tail before a confident dash line must also advance the cursor.
        dash_src = "— Hello — she told him to wait here.\n\n— Wait here, said Clara."
        qa = pq.analyze_outer_quote_regions(dash_src, auto_quote_roles=False)
        self.assertTrue(qa.get("unverified_dash"))
        bad_dash = _rows(
            ("SPOKEN", "Hello"),
            ("NARRATOR", "she told him to wait here."),
            ("NARRATOR", "Wait here,"),
            ("NARRATOR", "said Clara."),
        )
        good_dash = _rows(
            ("SPOKEN", "Hello"),
            ("NARRATOR", "she told him to wait here."),
            ("SPOKEN", "Wait here,"),
            ("NARRATOR", "said Clara."),
        )
        rep_dash = pq.validate_segment_quality(dash_src, bad_dash, quote_analysis=qa)
        self.assertFalse(rep_dash["passed"], rep_dash)
        self.assertIn(("quote_region_misclassified", 3), _codes(rep_dash))
        self.assertTrue(pq.validate_segment_quality(dash_src, good_dash, quote_analysis=qa)["passed"])

    def test_valid_repeated_lines_and_splits_continue_to_pass(self):
        # Legitimately repeated speeches and narrations.
        cases = [
            (
                "“Wait here.” Clara said.\n\nShe told him to wait here.\n\n“Wait here.” Arthur said.",
                _rows(
                    ("SPOKEN", "Wait here."),
                    ("NARRATOR", "Clara said."),
                    ("NARRATOR", "She told him to wait here."),
                    ("SPOKEN", "Wait here."),
                    ("NARRATOR", "Arthur said."),
                ),
            ),
            (
                "“Run! Run! Run!” Clara shouted.",
                _rows(
                    ("SPOKEN", "Run!"),
                    ("SPOKEN", "Run!"),
                    ("SPOKEN", "Run!"),
                    ("NARRATOR", "Clara shouted."),
                ),
            ),
            (
                "“No.” “No.” “No.”",
                _rows(("SPOKEN", "No."), ("SPOKEN", "No."), ("SPOKEN", "No.")),
            ),
            # #2991 punctuation-glued sentence split inside one region.
            (
                "“Wait.—Go.” Clara said.",
                _rows(("SPOKEN", "Wait."), ("SPOKEN", "—Go."), ("NARRATOR", "Clara said.")),
            ),
            # #2991 repeated punctuation-glued sentences.
            (
                "“Wait!Wait!” Clara said.",
                _rows(("SPOKEN", "Wait!"), ("SPOKEN", "Wait!"), ("NARRATOR", "Clara said.")),
            ),
            # Quoted letter (#3482) with repeated phrase after an earlier non-letter speech.
            (
                '"Line one." he said. The note read:\n\n"Line one."',
                _rows(("SPOKEN", "Line one."), ("NARRATOR", "he said. The note read:"), ("NARRATOR", '"Line one."')),
            ),
        ]
        for source, rows in cases:
            with self.subTest(source=source):
                rep = pq.validate_segment_quality(source, rows)
                self.assertTrue(rep["passed"], rep["findings"])

        # Letter (#3482): earlier non-letter speech cannot cheat by matching the later letter.
        letter_src = '"Line one." he said. The note read:\n\n"Line one."'
        bad_letter = _rows(
            ("NARRATOR", "Line one."),
            ("NARRATOR", "he said. The note read:"),
            ("SPOKEN", "Line one."),
        )
        rep_letter = pq.validate_segment_quality(letter_src, bad_letter)
        self.assertFalse(rep_letter["passed"], rep_letter)
        self.assertEqual([("quote_region_misclassified", 1)], _codes(rep_letter))

    def test_multiple_quote_conventions_enforce_monotonic_roles(self):
        for opener, closer in (('"', '"'), ("“", "”"), ("„", "“"), ("«", "»"), ("「", "」")):
            source = (
                f"{opener}Wait here.{closer} Clara said.\n\n"
                f"She told him to wait here.\n\n"
                f"{opener}Move on.{closer} Arthur said."
            )
            wrong = _rows(
                ("NARRATOR", "Wait here."),
                ("NARRATOR", "Clara said."),
                ("NARRATOR", "She told him to wait here."),
                ("SPOKEN", "Move on."),
                ("NARRATOR", "Arthur said."),
            )
            truth = _rows(
                ("SPOKEN", "Wait here."),
                ("NARRATOR", "Clara said."),
                ("NARRATOR", "She told him to wait here."),
                ("SPOKEN", "Move on."),
                ("NARRATOR", "Arthur said."),
            )
            with self.subTest(style=(opener, closer)):
                qa = pq.analyze_outer_quote_regions(source)
                bad_rep = pq.validate_segment_quality(source, wrong, quote_analysis=qa)
                self.assertFalse(bad_rep["passed"], bad_rep)
                self.assertEqual([("quote_region_misclassified", 1)], _codes(bad_rep))
                self.assertTrue(pq.validate_segment_quality(source, truth, quote_analysis=qa)["passed"])


if __name__ == "__main__":
    unittest.main()
