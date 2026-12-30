"""Regression tests for #3938: monotonic token-order role matching in Step 1.

Synthetic text only (Rule 27). Covers both mislabeling directions (speech
labelled as NARRATOR and narration labelled as SPOKEN) when the opposite role
contains the same words elsewhere in the same chunk, across `llm` mode, `auto`
mode with an unclosed quotation, and `segment_chunk_adaptively`.
"""
import contextlib
import io
import itertools
import json
from types import SimpleNamespace
import unittest

import generate_script as gs
import pass_quality as pq
import three_pass_generate as tp
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family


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

    def test_printed_label_kept_as_a_narrator_row_still_passes(self):
        # The analysis takes `Mara:` out of its regions. The same name further on must not move the matcher there.
        for source, first, second in (
            ("Mara: “Wait here.”\n\nTomas: “No.”\n\nMara smiled at Tomas.", "Mara:", "Tomas:"),
            ('Mara: "Wait here."\n\nTomas: "No."\n\nMara smiled at Tomas.', "Mara:", "Tomas:"),
            ("Mara「Wait here.」\n\nTomas「No.」\n\nMara smiled at Tomas.", "Mara", "Tomas"),
        ):
            truth = _rows(("NARRATOR", first), ("SPOKEN", "Wait here."), ("NARRATOR", second), ("SPOKEN", "No."),
                          ("NARRATOR", "Mara smiled at Tomas."))
            for unclosed, params in (("", _llm_params()), ("\n\n“Still talking.", _auto_params())):
                rows = truth + (_rows(("SPOKEN", "Still talking.")) if unclosed else [])
                with self.subTest(source=source, unclosed=unclosed):
                    report = tp.validate_segment_for_params(source + unclosed, rows, params)
                    self.assertTrue(report["passed"], report["findings"])
                    for index, role in ((1, "NARRATOR"), (4, "SPOKEN")):
                        wrong = [dict(row) for row in rows]
                        wrong[index]["type"] = role
                        report = tp.validate_segment_for_params(source + unclosed, wrong, params)
                        self.assertEqual([("quote_region_misclassified", index + 1)], _codes(report))

    def test_label_row_needs_no_other_narration_with_its_words(self):
        # Before #4221 the gate refused the first row, because no narration has the name again.
        source = "Mara: “Wait here.”\n\nThe rain fell."
        rows = _rows(("NARRATOR", "Mara:"), ("SPOKEN", "Wait here."), ("NARRATOR", "The rain fell."))
        self.assertEqual([], _codes(pq.validate_segment_quality(source, rows)))
        for index, role, code in ((0, "SPOKEN", "crosses_quote_boundary"), (1, "NARRATOR", "quote_region_misclassified"),
                                  (2, "SPOKEN", "quote_region_misclassified")):
            wrong = [dict(row) for row in rows]
            wrong[index]["type"] = role
            self.assertEqual([(code, index + 1)], _codes(pq.validate_segment_quality(source, wrong)))

    def test_printed_label_keeps_a_later_letter_in_narration(self):
        source = "Mara: “Wait.”\n\nMara smiled. The note read:\n\n“Home now.”"
        rows = _rows(("NARRATOR", "Mara:"), ("SPOKEN", "Wait."), ("NARRATOR", "Mara smiled. The note read: Home now."))
        report = pq.validate_segment_quality(source, rows)
        self.assertTrue(report["passed"], report["findings"])

    def test_printed_label_can_recur_only_in_a_quoted_letter(self):
        source = "Mara: “Wait.”\n\nThe note read:\n\n“Mara went home.”"
        rows = _rows(("NARRATOR", "Mara:"), ("SPOKEN", "Wait."),
                     ("NARRATOR", "The note read:"), ("NARRATOR", "Mara went home."))
        report = pq.validate_segment_quality(source, rows)
        self.assertTrue(report["passed"], report["findings"])

    def test_row_with_quote_marks_still_consumes_its_words(self):
        rows = _rows(("SPOKEN", "“Go.”"), ("SPOKEN", "Go."), ("SPOKEN", "Stay."))
        report = pq.validate_segment_quality("“Go.” Go. “Stay.”", rows)
        self.assertEqual([("mixed_quote_region", 1), ("quote_region_misclassified", 2)], _codes(report))

    def test_carried_guillemets_in_either_direction_still_check_the_first_speech(self):
        rows = _rows(("SPOKEN", "Nein."), ("NARRATOR", "Arthur nickte."), ("SPOKEN", "Nein."),
                     ("NARRATOR", "Arthur nickte."), ("NARRATOR", "Sie wartete lange."))
        for opener, closer in (("«", "»"), ("»", "«")):
            with self.subTest(opener=opener):
                source = f"Nein.{closer} Arthur nickte. {closer}Nein.{opener} Arthur nickte.\n\nSie wartete lange."
                analysis = next(pq.iter_chunk_quote_analyses(
                    [source], auto_quote_roles=False, initial_depth=1, initial_outer_opener=opener, unverified_parent=True))
                self.assertTrue(pq.validate_segment_quality(source, rows, quote_analysis=analysis)["passed"])
                wrong = [dict(rows[0], type="NARRATOR"), *rows[1:]]
                report = pq.validate_segment_quality(source, wrong, quote_analysis=analysis)
                self.assertEqual([("quote_region_misclassified", 1)], _codes(report))
                # Once the outer marks are paired, they cannot extend the
                # uncertain range over the two narrator rows.
                paired = dict(analysis, outer_quote_pairs=[(source.index(closer), source.index(opener), ())],
                              outer_quote_closers=[source.index(opener)])
                for confirmed in (paired, dict(analysis, unverified_quote_split=False)):
                    report = pq.validate_segment_quality(source, rows, quote_analysis=confirmed)
                    self.assertEqual([("quote_region_misclassified", 2), ("quote_region_misclassified", 4)], _codes(report))

    def test_plain_single_quote_wins_a_role_tie_when_the_tag_is_wrong(self):
        source = "‘Wait here,’ she said. ‘He said “no”,’ he said."
        rows = _rows(("SPOKEN", "Wait here,"), ("SPOKEN", "she said."),
                     ("SPOKEN", "He said “no”,"), ("NARRATOR", "he said."))
        self.assertEqual([("quote_region_misclassified", 2)], _codes(pq.validate_segment_quality(source, rows)))

    def test_repeated_tagged_single_speech_has_its_own_position(self):
        for first, second in (("“Go.”", "‘Go.’"), ("‘Go.’", "“Go.”"), ('"Go."', "'Go.'")):
            for extra, params in (("", _llm_params()), ("\n\n“Still talking.", _auto_params())):
                with self.subTest(first=first, mode=params.segmentation):
                    source = f"{first} Mira said. {second} Tom said." + extra
                    rows = _rows(("SPOKEN", "Go."), ("NARRATOR", "Mira said."),
                                 ("SPOKEN", "Go."), ("NARRATOR", "Tom said."))
                    if extra:
                        rows += _rows(("SPOKEN", "Still talking."))
                    report = tp.validate_segment_for_params(source, rows, params)
                    self.assertTrue(report["passed"], report["findings"])
                    wrong = [rows[0], dict(rows[1], type="SPOKEN"), *rows[2:]]
                    self.assertIn(("quote_region_misclassified", 2),
                                  _codes(tp.validate_segment_for_params(source, wrong, params)))

    def test_next_quote_and_new_paragraph_cannot_supply_a_tag(self):
        for gap in (" Tom said: ", " Tom said, ", "\n\nTom said. ", "\n \nTom thought. "):
            with self.subTest(gap=gap):
                source = f"“Stay here.” Mira said. ‘Stay here.’{gap}“Go now.”"
                rows = _rows(("SPOKEN", "Stay here."),
                             ("NARRATOR", f"Mira said. Stay here. {gap.strip()}"),
                             ("SPOKEN", "Go now."))
                actual = tp.validate_segment_for_params(source, rows, _llm_params())
                self.assertTrue(actual["passed"], actual["findings"])
                wrong = _rows(("SPOKEN", "Stay here."), ("NARRATOR", "Mira said."),
                              ("SPOKEN", "Stay here."), ("NARRATOR", gap.strip()),
                              ("SPOKEN", "Go now."))
                actual = tp.validate_segment_for_params(source, wrong, _llm_params())
                self.assertIn(("quote_region_misclassified", 3), _codes(actual))

    def test_introduction_to_another_single_quote_stays_with_that_quote(self):
        for tail in ("Tom said: ‘Go now’", "Tom said, 'Go now'", "Tom said:\n\n‘Go now.’"):
            with self.subTest(tail=tail):
                source = f"“Stay here.” Mira said. ‘Stay here.’ {tail}"
                rows = _rows(("SPOKEN", "Stay here."), ("NARRATOR", "Mira said."),
                             ("NARRATOR", "Stay here."), ("NARRATOR", tail))
                good = pq.validate_segment_quality(source, rows)
                self.assertTrue(good["passed"], good["findings"])
                wrong = [*rows[:2], dict(rows[2], type="SPOKEN"), rows[3]]
                self.assertIn(("quote_region_misclassified", 3), _codes(pq.validate_segment_quality(source, wrong)))

    def test_single_quote_stays_in_narration_without_an_attached_tag(self):
        source = "“Stay here.” Mira said. Tom said:\n\n‘Stay here.’"
        rows = _rows(("SPOKEN", "Stay here."), ("NARRATOR", "Mira said. Tom said:"), ("NARRATOR", "Stay here."))
        good = pq.validate_segment_quality(source, rows)
        self.assertTrue(good["passed"], good["findings"])
        wrong = [*rows[:2], dict(rows[2], type="SPOKEN")]
        self.assertIn(("quote_region_misclassified", 3), _codes(pq.validate_segment_quality(source, wrong)))

        source = "“Stay here.” Mira said. Tom said: ‘Stay here.’"
        analysis = pq.analyze_outer_quote_regions(source)
        with patch_family(PASS_QUALITY_FAMILY, "_get_grounded_auto_quote_role", side_effect=pq.AutoQuoteRoleAbstention("uncertain")):
            self.assertTrue(pq.validate_segment_quality(source, rows, quote_analysis=analysis)["passed"])
            self.assertIn(("quote_region_misclassified", 3),
                          _codes(pq.validate_segment_quality(source, wrong, quote_analysis=analysis)))

    def test_repeated_mixed_quote_respects_leading_speech_and_trailing_thought_tags(self):
        for before, after in (("Tom said: ", ""), ("", " Tom thought.")):
            for extra, params in (("", _llm_params()), ("\n\n“Still talking.", _auto_params())):
                with self.subTest(before=before, after=after, mode=params.segmentation):
                    source = f"“Stay here.” Mira said. {before}‘Stay here.’{after}{extra}"
                    rows = _rows(("SPOKEN", "Stay here."), ("NARRATOR", f"Mira said. {before}".strip()),
                                 ("SPOKEN", "Stay"), ("SPOKEN", "here."))
                    if after:
                        rows += _rows(("NARRATOR", after.strip()))
                    if extra:
                        rows += _rows(("SPOKEN", "Still talking."))
                    actual = tp.validate_segment_for_params(source, rows, params)
                    self.assertTrue(actual["passed"], actual["findings"])

    def test_a_tagged_quote_cannot_combine_evidence_from_separate_speeches(self):
        source = "“Stay here.” Mira said. “Come back.” Tom said. ‘Stay back.’ Ada said."
        rows = _rows(("SPOKEN", "Stay here."), ("NARRATOR", "Mira said."),
                     ("SPOKEN", "Come back."), ("NARRATOR", "Tom said."),
                     ("SPOKEN", "Stay"), ("SPOKEN", "back."), ("NARRATOR", "Ada said."))
        self.assertEqual([("quote_region_misclassified", 5), ("quote_region_misclassified", 6)],
                         _codes(pq.validate_segment_quality(source, rows)))

    def test_a_mixed_tag_gap_distinguishes_an_introduction_from_an_interruption(self):
        cases = (
            ("Turn back.", "Ren said, after the bell rang,", "Look up.", False),
            ("Turn back.", "Ren said, pointing to the roof,", "Look up.", False),
            ("Turn back.", "Ren said, after Dr. Vale arrived,", "Look up.", False),
            ("Turn back.", "Ren said. Ada answered,", "Look up.", True),
            ("Turn back,", "Ren said,", "and close the door.", True),
        )
        for body, bridge, next_body, spoken in cases:
            for extra, params in (("", _llm_params()), ("\n\n“Still talking.", _auto_params())):
                with self.subTest(bridge=bridge, mode=params.segmentation):
                    source = f'“{body}” Ada said. ‘{body}’ {bridge} “{next_body}”{extra}'
                    first, rest = body.split(" ", 1)
                    speech = _rows(("SPOKEN", body), ("NARRATOR", "Ada said."),
                                   ("SPOKEN", first), ("SPOKEN", rest), ("NARRATOR", bridge),
                                   ("SPOKEN", next_body))
                    prose = _rows(("SPOKEN", body), ("NARRATOR", f"Ada said. {body} {bridge}"),
                                  ("SPOKEN", next_body))
                    if extra:
                        speech += _rows(("SPOKEN", "Still talking."))
                        prose += _rows(("SPOKEN", "Still talking."))
                    good, bad = (speech, prose) if spoken else (prose, speech)
                    result = tp.validate_segment_for_params(source, good, params)
                    self.assertTrue(result["passed"], result["findings"])
                    result = tp.validate_segment_for_params(source, bad, params)
                    self.assertFalse(result["passed"], result["findings"])

    def test_short_adjunct_can_finish_a_tag_for_split_repeated_dialogue(self):
        for tag, spoken in (("Ren whispered at last.", True), ("Ren said with a smile.", True),
                            ("Ren said the name aloud.", False), ("Ren said it was a title.", False)):
            for extra, params in (("", _llm_params()), ("\n\n“Still talking.", _auto_params())):
                with self.subTest(tag=tag, mode=params.segmentation):
                    source = f'“Turn back!” Ada said. ‘Turn back!’ {tag}{extra}'
                    speech = _rows(("SPOKEN", "Turn back!"), ("NARRATOR", "Ada said."),
                                   ("SPOKEN", "Turn"), ("SPOKEN", "back!"), ("NARRATOR", tag))
                    prose = _rows(("SPOKEN", "Turn back!"), ("NARRATOR", f"Ada said. Turn back! {tag}"))
                    if extra:
                        speech += _rows(("SPOKEN", "Still talking."))
                        prose += _rows(("SPOKEN", "Still talking."))
                    good, bad = (speech, prose) if spoken else (prose, speech)
                    result = tp.validate_segment_for_params(source, good, params)
                    self.assertTrue(result["passed"], result["findings"])
                    result = tp.validate_segment_for_params(source, bad, params)
                    self.assertFalse(result["passed"], result["findings"])

    def test_mixed_quotes_do_not_let_a_row_borrow_another_position(self):
        for tail, before, after in (("Go. Tom said.", "", "Tom said."),
                                   ("‘Go.’ Tom left.", "", "Tom left."),
                                   ("He read ‘Go.’ Tom said.", "He read", "Tom said."),
                                   ("‘Go now.’ Tom said.", "", "now. Tom said."),
                                   ("Go. ‘Go.’ Tom said.", "", "Go. Tom said.")):
            with self.subTest(tail=tail):
                source = f"“Go.” Mira said. {tail}"
                rows = _rows(("SPOKEN", "Go."), ("NARRATOR", f"Mira said. {before}".strip()),
                             ("SPOKEN", "Go."), ("NARRATOR", after))
                self.assertFalse(pq.validate_segment_quality(source, rows)["passed"])

        # A tagged single quote supplies a position only for words that
        # already have speech evidence. No two rows can use that position.
        source = "“Wait.” Mira said. ‘Go.’ Tom said."
        rows = _rows(("SPOKEN", "Wait."), ("NARRATOR", "Mira said."),
                     ("SPOKEN", "Go."), ("NARRATOR", "Tom said."))
        self.assertIn(("quote_region_misclassified", 3), _codes(pq.validate_segment_quality(source, rows)))
        source = "“Go.” Mira said. ‘Go.’ Tom said."
        findings, _ = pq._quote_region_findings(source, [rows[2], rows[1], rows[2], rows[2], rows[3]])
        self.assertEqual([4], [finding["entry_number"] for finding in findings])

    def test_only_the_nested_words_as_speech_still_names_the_inner_row(self):
        source = "‘He said “go”,’ he said. Ben left."
        rows = _rows(("NARRATOR", "He said"), ("SPOKEN", "go"), ("NARRATOR", "he said. Ben left."))
        findings, _ = pq._quote_region_findings(source, rows)
        self.assertIn(("nested_pair_only", 2), [(f.get("rule"), f["entry_number"]) for f in findings])

    def test_start_and_end_on_a_region_separator_use_opposite_sides(self):
        run = pq._build_region_run([0, 2], ["Wait.", "", "Go."])
        boundary = len("Wait.")
        self.assertEqual((0, boundary), pq._run_char_to_pos(run, boundary, is_end=True))
        self.assertEqual((2, 0), pq._run_char_to_pos(run, boundary))

    def test_literal_match_cannot_start_inside_a_word(self):
        findings, _ = pq._quote_region_findings("“Women stayed.” Mira said.", _rows(("SPOKEN", "men stayed.")))
        self.assertEqual([("crosses_quote_boundary", 1)], [(f["code"], f["entry_number"]) for f in findings])

    def test_dashes_allow_a_space_or_row_break(self):
        for original, speech in (("Wait—go.", ("Wait - go.",)), ("Wait–go.", ("Wait - go.",)),
                                 ("Stay--stay.", ("Stay--", "stay."))):
            with self.subTest(original=original):
                source = f"“{original}” Mira said."
                rows = _rows(*(("SPOKEN", text) for text in speech), ("NARRATOR", "Mira said."))
                report = pq.validate_segment_quality(source, rows)
                self.assertTrue(report["passed"], report["findings"])

    def test_single_mark_inside_a_word_is_not_a_row_break(self):
        for original, left, right in (("It's clear.", "It", "s clear."), ("Re-read.", "Re", "read.")):
            with self.subTest(original=original):
                source = f"“{original}” Mira said."
                rows = _rows(("SPOKEN", left), ("SPOKEN", right), ("NARRATOR", "Mira said."))
                self.assertIn(("crosses_quote_boundary", 1), _codes(pq.validate_segment_quality(source, rows)))

    def test_plain_single_quote_precedes_the_same_words_in_nested_speech(self):
        # Only the second speech gets its own region. The first still has
        # a position in the narration before the tag.
        source = "‘Wait here,’ she said. ‘Wait here, he said “no”,’ he said."
        rows = _rows(("SPOKEN", "Wait here,"), ("NARRATOR", "she said."),
                     ("SPOKEN", "Wait here, he said “no”,"), ("NARRATOR", "he said."))
        report = pq.validate_segment_quality(source, rows)
        self.assertTrue(report["passed"], report["findings"])

    def test_complete_single_quote_glued_to_a_dash_keeps_the_previous_tag(self):
        # A parenthesis after the dash prevents a normalized word break.
        # The complete single quote still counts without reassigning the
        # tag to the earlier "He said" inside the nested speech.
        rows = _rows(("NARRATOR", "he said."), ("SPOKEN", "Wait here!"))
        partial = [rows[0], dict(rows[1], text="Wait")]
        for tail in ("she smiled.", "(she smiled)."):
            with self.subTest(tail=tail):
                source = f"‘He said “go”,’ he said. ‘Wait here!’—{tail}"
                self.assertEqual(([], "ran"), pq._quote_region_findings(source, rows))
                findings, _ = pq._quote_region_findings(source, partial)
                self.assertIn(("quote_region_misclassified", 2), [(f["code"], f["entry_number"]) for f in findings])

    def test_crossing_row_advances_even_when_its_words_also_match_a_later_speech(self):
        source = "“Go now.” He ran. Go now. “Go now. He ran.”"
        rows = _rows(("SPOKEN", "Go now. He ran."), ("SPOKEN", "Go now."), ("SPOKEN", "Go now. He ran."))
        report = pq.validate_segment_quality(source, rows)
        self.assertEqual([("quote_region_misclassified", 1), ("quote_region_misclassified", 2)], _codes(report))

    def test_each_row_takes_the_nearest_copy_of_its_words(self):
        def codes(source, rows, **options):
            return [(f["code"], f["entry_number"]) for f in pq._quote_region_findings(source, rows, **options)[0]]

        # `Go.` is joined to `Wait!` first and stands alone later. The first copy is the row's own.
        self.assertEqual([], codes("“Wait!Go. Stay. Go.” Clara said.", _rows(
            ("SPOKEN", "Wait!"), ("SPOKEN", "Go."), ("SPOKEN", "Stay."), ("SPOKEN", "Go."), ("NARRATOR", "Clara said."))))
        # Parentheses around the first copy do not move it to the last position.
        self.assertEqual([], codes("“Wait!(Go.) Stay. (Go.)” Clara said.", _rows(
            ("SPOKEN", "Wait!"), ("SPOKEN", "(Go.)"), ("SPOKEN", "Stay."), ("SPOKEN", "(Go.)"), ("NARRATOR", "Clara said."))))
        # A SYSTEM row uses up its words, so the narration after it can't pass as that speech.
        self.assertEqual([("quote_region_misclassified", 2)], codes("“Level up.” Level up.", _rows(
            ("SYSTEM", "Level up."), ("SPOKEN", "Level up.")), model_system=True))
        # So does a row that crosses a boundary.
        self.assertEqual([("crosses_quote_boundary", 1), ("quote_region_misclassified", 2)], codes(
            "“Go now.” He ran. Go now. “Stop.”",
            _rows(("SPOKEN", "Go now. He ran."), ("SPOKEN", "Go now."), ("SPOKEN", "Stop."))))

    def test_normalized_glued_sentence_uses_its_earlier_copy(self):
        for first, word in (("Wait!", "GO."), ("Wait!", "Go."), ("Wait!", "Go"), ("Wait.", "Go.")):
            source = f"“{first}GO. Stay. GO.” Mira said. Go."
            rows = _rows(("SPOKEN", first), ("SPOKEN", word), ("SPOKEN", "Stay."),
                         ("SPOKEN", "GO."), ("NARRATOR", "Mira said. Go."))
            for extra, params in (("", _llm_params()), ("\n\n“Still talking.", _auto_params())):
                reply = rows + (_rows(("SPOKEN", "Still talking.")) if extra else [])
                with self.subTest(first=first, word=word, mode=params.segmentation):
                    self.assertTrue(tp.validate_segment_for_params(source + extra, reply, params)["passed"])
                    wrong = [reply[0], dict(reply[1], type="NARRATOR"), *reply[2:]]
                    report = tp.validate_segment_for_params(source + extra, wrong, params)
                    self.assertEqual([("quote_region_misclassified", 2)], _codes(report))

    def test_glued_word_matching_keeps_decimals_and_initials_together(self):
        for left, right in (("The distance was 12", "5 meters."), ("We saw the U", "S. flag.")):
            with self.subTest(left=left):
                source = f"“{left}.{right}” Mira said."
                rows = _rows(("SPOKEN", left), ("SPOKEN", right), ("NARRATOR", "Mira said."))
                self.assertIn(("crosses_quote_boundary", 1), _codes(pq.validate_segment_quality(source, rows)))

    def test_glued_sentence_alignment_preserves_earlier_wrapped_and_numbered_rows(self):
        for left, original, earlier, later in (
            ("Wait!", "(GO.)", "(Go.)", "(Go.)"),
            ("Wait!", "(GO.)", "(Go)", "(Go.)"),
            ("I.", "GO.", "Go.", "Go."),
            ("Wait.", "2 GO.", "2 Go.", "2 Go."),
        ):
            for extra, params in (("", _llm_params()), ("\n\n“Still talking.", _auto_params())):
                source = f"“{left}{original} Stay put. {later}” Lina said." + extra
                rows = _rows(("SPOKEN", left), ("SPOKEN", earlier), ("SPOKEN", "Stay put."),
                             ("SPOKEN", later), ("NARRATOR", "Lina said."))
                if extra:
                    rows += _rows(("SPOKEN", "Still talking."))
                with self.subTest(original=original, earlier=earlier, mode=params.segmentation):
                    report = tp.validate_segment_for_params(source, rows, params)
                    self.assertTrue(report["passed"], report["findings"])

    def test_glued_sentence_alignment_preserves_dotted_terms(self):
        for first, last in (("example", "com"), ("EXAMPLE", "COM")):
            for extra, params in (("", _llm_params()), ("\n\n“Still talking.", _auto_params())):
                source = f"“Visit {first}.{last}.” Lina said." + extra
                control = _rows(("SPOKEN", f"Visit {first}.{last}."))
                wrong_replies = (
                    _rows(("SPOKEN", f"Visit {first} {last}.")),
                    _rows(("SPOKEN", f"Visit {first}"), ("SPOKEN", f"{last}.")),
                )
                rest = _rows(("NARRATOR", "Lina said."))
                if extra:
                    rest += _rows(("SPOKEN", "Still talking."))
                self.assertTrue(tp.validate_segment_for_params(source, control + rest, params)["passed"])
                for rows in wrong_replies:
                    with self.subTest(first=first, mode=params.segmentation, rows=rows):
                        report = tp.validate_segment_for_params(source, rows + rest, params)
                        self.assertFalse(report["passed"])
                        self.assertIn(("crosses_quote_boundary", 1), _codes(report))

        # A later occurrence with a space cannot authorize that rewrite here.
        source = "“Visit example.com. Visit example com.” Lina said."
        rows = _rows(("SPOKEN", "Visit example com."), ("SPOKEN", "Visit example com."), ("NARRATOR", "Lina said."))
        self.assertFalse(pq.validate_segment_quality(source, rows)["passed"])

    def test_glued_sentence_fallback_does_not_cut_urls_or_decimals(self):
        cases = (
            ("Visit https://example.com now.", "Visit https", "example.com now."),
            ("Visit www.example.com?mode=short today.", "Visit www.example.com?", "MODE=SHORT today."),
            ("Visit example.com?mode=short today.", "Visit example.com?", "MODE=SHORT today."),
            ("Visit example.com/blue--green today.", "Visit example.com/blue", "GREEN today."),
            ("Visit www.example.com/a...b today.", "Visit www.example.com/a", "B today."),
            ("Use mailto:pat@example.com?subject=hello today.", "Use mailto:pat@example.com?", "SUBJECT=HELLO today."),
            ("Open //example.com/path?mode=short today.", "Open //example.com/path?", "MODE=SHORT today."),
            ("Visit https://example.com now.", "Visit https://", "example.com now."),
            ("Visit https://example.com?mode=short now.", "Visit https://example.com?", "MODE=SHORT now."),
            ("Visit https://example.com/page.", "Visit https", "example.com/page."),
            ("Visit https://example.com/page.", "Visit https://", "example.com/page."),
            ("Stay 12.5 meters away.", "STAY 12.", "5 meters away."),
            ("IT COST 3.14 THEN.", "It cost 3.", "14 then."),
            ("It cost 3.\u206014 then.", "IT COST 3.", "14 then."),
            ("Use v2.0.1 now.", "Use V2.", "0.1 now."),
            ("Visit example.com.", "Visit EXAMPLE.", "COM."),
            ("Visit BLUE.\u00adnet.", "Visit blue.", "net."),
            ("See www.example.com?help now.", "See www.example.com?", "HELP now."),
            ("See example.com?id=5 now.", "See example.com", "id=5 now."),
            ("See a.com/x--y now.", "See a.com/x", "y now."),
            ("See example.com:8080/x--y now.", "See example.com:8080/x", "y now."),
            ("See example.com#x--y now.", "See example.com#x", "y now."),
            ("See example.xn--p1ai/snow--rain now.", "See example.xn--p1ai/snow", "rain now."),
            ("See 192.0.2.1/snow--rain now.", "See 192.0.2.1/snow", "rain now."),
            ("See [2001:db8::1]/snow--rain now.", "See [2001:db8::1]/snow", "rain now."),
            ("See example.com./snow--rain now.", "See example.com./snow", "rain now."),
            ("Use /manual/part--index next.", "Use /manual/part", "index next."),
            ("See example.org?view&compact now.", "See example.org?", "VIEW&COMPACT now."),
            ("See demo.org?show now.", "See demo.org?", "SHOW now."),
            ("See demo.Org?show now.", "See demo.Org?", "SHOW now."),
            ("See example.com.?help now.", "See example.com.?", "HELP now."),
            ("See example.xn--p1ai now.", "See example.xn", "p1ai now."),
            ("See xn--site.test now.", "See xn", "site.test now."),
            ("See 192.0.2.1:8080?help now.", "See 192.0.2.1:8080", "help now."),
            ("See www.example.Org?Help now.", "See www.example.Org?", "HELP now."),
            ("Use mailto:red--blue now.", "Use mailto:red", "blue now."),
            ("See host:9000?info now.", "See host:9000?", "INFO now."),
            ("Use ../part--one now.", "Use ../part", "one now."),
            (r"Use C:\temp\part--one now.", r"Use C:\temp\part", "one now."),
            ("Use local/part...two now.", "Use local/part", "two now."),
            ("Use part--one/index now.", "Use part", "one/index now."),
            ("Read #chapter--two now.", "Read #chapter", "two now."),
            ("Use ?view=part--two now.", "Use ?view=part", "two now."),
            ("Use ?view&part--two now.", "Use ?view&part", "two now."),
            ("Open //host/x--y now.", "Open //host/x", "y now."),
            ("Use mailto:?subject=Hi now.", "Use mailto:?", "SUBJECT=Hi now."),
            ("Write to first--last@example.com now.", "Write to first", "last@example.com now."),
            ("Write to first--last@office now.", "Write to first", "last@office now."),
            ("Read Scope::value now.", "Read Scope", "value now."),
            ("Play rock-’n’-roll.", "Play rock", "’n’-roll."),
        )
        for text, first, last in cases:
            for extra, params in (("", _llm_params()), ("\n\n“Still talking.", _auto_params())):
                with self.subTest(text=text, first=first, mode=params.segmentation):
                    source = f"“{text}” Mira said." + extra
                    tail = _rows(("NARRATOR", "Mira said."))
                    if extra:
                        tail += _rows(("SPOKEN", "Still talking."))
                    intact = _rows(("SPOKEN", text)) + tail
                    broken = _rows(("SPOKEN", first), ("SPOKEN", last)) + tail
                    self.assertTrue(tp.validate_segment_for_params(source, intact, params)["passed"])
                    report = tp.validate_segment_for_params(source, broken, params)
                    self.assertFalse(report["passed"])
                    self.assertTrue(any(code == "crosses_quote_boundary" for code, _ in _codes(report)))

    def test_a_dash_between_digits_is_a_range_not_a_break(self):
        for dash in ("–", "—"):
            text = f"Read pages 10{dash}12 now."
            source = f"“{text}” Mira said."
            tail = _rows(("NARRATOR", "Mira said."))
            for speech in ((text,), (f"Read pages 10{dash}", "12 now.")):
                with self.subTest(speech=speech):
                    self.assertTrue(pq.validate_segment_quality(
                        source, _rows(*(("SPOKEN", row) for row in speech)) + tail)["passed"])
            for speech in (("Read pages 10", "12 now."), ("Read pages 10 12 now.",)):
                with self.subTest(speech=speech):
                    self.assertFalse(pq.validate_segment_quality(
                        source, _rows(*(("SPOKEN", row) for row in speech)) + tail)["passed"])

    def test_dash_spacing_respects_silent_marks_and_address_paths(self):
        for text, broken in (("Read 10\u2060–12 now.", "Read 10 12 now."),
                             ("Read 10–\u00ad12 now.", "Read 10 12 now."),
                             ("See a.com/x–y now.", "See a.com/x y now.")):
            with self.subTest(text=text):
                source = f"“{text}” Mira said."
                for row, expected in ((text, True), (broken, False)):
                    rows = _rows(("SPOKEN", row), ("NARRATOR", "Mira said."))
                    self.assertEqual(expected, pq.validate_segment_quality(source, rows)["passed"])

    def test_ambiguous_join_checks_legacy_evidence_once_per_run(self):
        text = " ".join(["blue.net"] * 40)
        run = pq._build_region_run([0], [text])
        with patch_family(PASS_QUALITY_FAMILY, "_region_contains_entry", wraps=pq._region_contains_entry) as check:
            contains = pq._make_region_check([text])
            self.assertIsNone(pq._find_earliest_run_place(run, "blue", (0, 0), contains=contains))
        check.assert_called_once()

    def test_url_protection_ends_before_the_next_joined_sentences(self):
        for address, mark in itertools.product(("https://example.com", "www.example.com", "me@example.com"), ("!", "...")):
            with self.subTest(address=address, mark=mark):
                source = f"“Visit {address}. WAIT{mark}go.” Mira said."
                rows = _rows(("SPOKEN", f"Visit {address}."), ("SPOKEN", f"Wait{mark}"),
                             ("SPOKEN", "Go."), ("NARRATOR", "Mira said."))
                report = pq.validate_segment_quality(source, rows)
                self.assertTrue(report["passed"], report["findings"])

    def test_a_time_or_joined_question_is_not_an_address(self):
        for text, first, second in (("At 10:30...go now.", "At 10:30...", "Go now."),
                                    ("See A.C.—go now.", "See A.C.—", "GO now."),
                                    ("Wait!Mr.Smith left.", "Wait!", "MR.Smith left."),
                                    ("Wait...go?now!", "Wait...go?", "NOW!"),
                                    ("Then we left.Why?Go!", "Then we left.Why?", "GO!")):
            with self.subTest(text=text):
                rows = _rows(("SPOKEN", first), ("SPOKEN", second), ("NARRATOR", "Mira said."))
                report = pq.validate_segment_quality(f"“{text}” Mira said.", rows)
                self.assertTrue(report["passed"], report["findings"])

    def test_opening_quote_after_dashes_still_requires_role_evidence(self):
        source = "“THE BOAT WAS OLD——‘GO NOW.” Mira said."
        rows = _rows(("SPOKEN", "The boat was old—"), ("SPOKEN", "Go now."), ("NARRATOR", "Mira said."))
        self.assertIn(("crosses_quote_boundary", 1), _codes(pq.validate_segment_quality(source, rows)))

    def test_a_looped_row_is_looked_up_once_per_role(self):
        source = " ".join(["“It’s late.” He’s here."] * 100)
        rows = _rows(*[("SPOKEN", "It"), ("NARRATOR", "He")] * 100)
        with (patch_family(PASS_QUALITY_FAMILY, "_region_contains_entry", wraps=pq._region_contains_entry) as contains,
              patch_family(PASS_QUALITY_FAMILY, "_find_earliest_run_place", wraps=pq._find_earliest_run_place) as places,
              patch_family(PASS_QUALITY_FAMILY, "_index_region_tokens", wraps=pq._index_region_tokens) as indexes):
            findings, _ = pq._quote_region_findings(source, rows)
        self.assertEqual(list(range(1, 201)), [finding["entry_number"] for finding in findings])
        # Two distinct rows, two roles each, including the diagnostic pass.
        self.assertLessEqual(contains.call_count, 4)
        # Each row may need one scan per role and a diagnostic placement.
        self.assertLessEqual(places.call_count, 650)
        self.assertEqual(2, indexes.call_count)

        # The diagnostic walk restarts earlier than the failed role-only walk.
        source = "Start. “Go.” “Start.”"
        rows = _rows(("SPOKEN", "Start."), ("SPOKEN", "Go."), ("SPOKEN", "Start."))
        findings, _ = pq._quote_region_findings(source, rows)
        self.assertEqual([("quote_region_misclassified", 1)],
                         [(finding["code"], finding["entry_number"]) for finding in findings])

    def test_token_search_tries_later_prefixes_and_keeps_spoken_regions_separate(self):
        findings, _ = pq._quote_region_findings("“Go slowly. GO NOW.” Mira said.",
                                               _rows(("SPOKEN", "Go now.")))
        self.assertEqual([], findings)
        findings, _ = pq._quote_region_findings("“Go.” Mira said. “Now.”", _rows(("SPOKEN", "Go. Now.")))
        self.assertEqual([1], [finding["entry_number"] for finding in findings])

    def test_a_row_stands_at_its_first_copy_whatever_joins_it(self):
        # Main accepts these right replies. Skipping the joined copy uses up the later one.
        cases = (
            ("“Wait...go now. Please stay. Go now.” Mira said.", ("Wait...", "Go now.", "Please stay.", "Go now.")),
            ("“Wait...go now. Please stay. Go now.” Mira said.", ("Wait...", "go now", "Please stay.", "Go now.")),
            ("“Go now. Please stay. Wait....go now.” Mira said.", ("Go now.", "Please stay.", "Wait....", "Go now.")),
            ("“So did I.go now. Please stay. Go now.” Mira said.", ("So did I.", "Go now.", "Please stay.", "Go now.")),
            ("“They left.5 men came. Please stay. 5 men came.” Mira said.",
             ("They left.", "5 men came", "Please stay.", "5 men came.")),
            ("“(Wait.)go now. Please stay. Go now.” Mira said.", ("(Wait.", "Go now.", "Please stay.", "Go now.")),
            ("“Wait.’go now. Please stay. Go now.” Mira said.", ("Wait.", "Go now.", "Please stay.", "Go now.")),
            ("“Stay. Stay.Go. Go.” Mira said.", ("Stay", "Stay", "Go.", "Go.")),
            # The word check drops the vowel signs, so they don't end a word.
            ("“रुको...जाओ। ठहरो। जाओ।” Mira said.", ("रुको...", "जाओ", "ठहरो।", "जाओ।")),
            # This reply copies the source exactly.
            ("“Stay--stay. Stay.” Mira said.", ("Stay--", "stay.", "Stay.")),
        )
        for source, speech in cases:
            rows = _rows(*(("SPOKEN", text) for text in speech), ("NARRATOR", "Mira said."))
            for extra, params in (("", _llm_params()), ("\n\n“Still talking.", _auto_params())):
                reply = rows + (_rows(("SPOKEN", "Still talking.")) if extra else [])
                with self.subTest(source=source, speech=speech, mode=params.segmentation):
                    report = tp.validate_segment_for_params(source + extra, reply, params)
                    self.assertTrue(report["passed"], report["findings"])

    def test_a_joined_copy_in_the_other_role_is_still_refused(self):
        source = "“Wait...go now. Please stay.” Mira said. Go now. “Go now.” Tom left."
        rows = _rows(("SPOKEN", "Wait..."), ("SPOKEN", "Go now."), ("SPOKEN", "Please stay."),
                     ("NARRATOR", "Mira said."), ("NARRATOR", "Go now."), ("SPOKEN", "Go now."), ("NARRATOR", "Tom left."))
        self.assertTrue(pq.validate_segment_quality(source, rows)["passed"])
        for index in (1, 4, 5):
            wrong = [dict(row) for row in rows]
            wrong[index]["type"] = "NARRATOR" if wrong[index]["type"] == "SPOKEN" else "SPOKEN"
            with self.subTest(index=index):
                self.assertIn(("quote_region_misclassified", index + 1), _codes(pq.validate_segment_quality(source, wrong)))

    def test_a_row_does_not_stand_inside_a_longer_word(self):
        # `men` in `women` is no place for the row, at either edge.
        for word in ("women", "menace"):
            source = f"“Men.” She saw {word}. “Stop.” She saw men."
            rows = _rows(("NARRATOR", "Men."), ("NARRATOR", f"She saw {word}."), ("SPOKEN", "Stop."), ("NARRATOR", "She saw men."))
            with self.subTest(word=word):
                self.assertIn(("quote_region_misclassified", 1), _codes(pq.validate_segment_quality(source, rows)))
        run = pq._build_region_run([0], ["women menace men now"])
        self.assertEqual(((0, 13), (0, 16)), pq._find_earliest_run_place(run, "Men.", (0, 0)))


if __name__ == "__main__":
    unittest.main()
