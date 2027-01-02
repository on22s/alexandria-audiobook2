"""Step 1 scene-divider symbol rewrites and drops (#3271). Synthetic text only."""
import copy
import json
import re
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams
from tests.test_issue_2928_comma_quotes import get_client
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY


def _rows(*pairs):
    return [{"type": kind, "text": text} for kind, text in pairs]


_LINES = ("Rain fell on the pier.", "Snow covered the boats.", "The wind blew through the gate.", "Bob walked home.")


def _narrate(*texts):
    return _rows(*(("NARRATOR", text) for text in texts))


def _get_pauses(rows):
    """-> (words before the pause, milliseconds) for each pause that the listener hears."""
    from project import group_into_chunks

    pauses, words = [], 0
    for chunk in group_into_chunks([{"speaker": row["type"], "text": row["text"]} for row in rows]):
        words += len(re.findall(r"[^\W_〇]+", chunk["text"]))
        if chunk.get("pause_after"):
            pauses.append((words, chunk["pause_after"]))
    return pauses


class DividerSymbolRewriteTests(unittest.TestCase):
    def _assert_passes_modes(self, source, plain_rows, system_source, system_rows,
                             auto_source=None, auto_rows=None):
        with self.subTest(mode="plain"):
            report = pq.validate_segment_quality(source, plain_rows)
            self.assertTrue(report["passed"], report["findings"])
        with self.subTest(mode="system"):
            report = pq.validate_segment_quality(system_source, system_rows, model_system=True)
            self.assertTrue(report["passed"], report["findings"])
        if auto_source is not None and auto_rows is not None:
            analysis = pq.analyze_outer_quote_regions(
                auto_source, auto_quote_roles=True, earlier_reading=False)
            with self.subTest(mode="auto"):
                report = pq.validate_segment_quality(
                    auto_source, auto_rows, quote_analysis=analysis, auto_quote_roles=True)
                self.assertTrue(report["passed"], report["findings"])

    def test_asterisk_divider_rewritten_as_markdown_underscore_passes(self):
        source = "Alice walked to the door.\n\n***\n\nBob opened the window."
        system_source = "Alice walked to the door.\n\n[Quest started.]\n\n***\n\nBob opened the window."
        auto_source = 'He read “The Book” aloud.\n\n***\n\n“Hello,” Alice said.\n\nBob opened the window.'
        for rewrite in ("***", "**_", "* * *", "---", r"\*\*\*", r"\* \* \*", "—", "◇", "＊ ＊ ＊"):
            with self.subTest(rewrite=rewrite):
                self._assert_passes_modes(
                    source,
                    _rows(("NARRATOR", "Alice walked to the door."),
                          ("NARRATOR", rewrite),
                          ("NARRATOR", "Bob opened the window.")),
                    system_source,
                    _rows(("NARRATOR", "Alice walked to the door."),
                          ("SYSTEM", "[Quest started.]"),
                          ("NARRATOR", rewrite),
                          ("NARRATOR", "Bob opened the window.")),
                    auto_source,
                    _rows(("NARRATOR", "He read “The Book” aloud."),
                          ("NARRATOR", rewrite),
                          ("SPOKEN", "Hello,"),
                          ("NARRATOR", "Alice said."),
                          ("NARRATOR", "Bob opened the window.")),
                )

    def test_asterisk_divider_dropped_passes_in_all_modes(self):
        source = "Alice walked to the door.\n\n***\n\nBob opened the window."
        system_source = "Alice walked to the door.\n\n[Quest started.]\n\n***\n\nBob opened the window."
        auto_source = 'He read “The Book” aloud.\n\n***\n\n“Hello,” Alice said.\n\nBob opened the window.'
        self._assert_passes_modes(
            source,
            _rows(("NARRATOR", "Alice walked to the door."),
                  ("NARRATOR", "Bob opened the window.")),
            system_source,
            _rows(("NARRATOR", "Alice walked to the door."),
                  ("SYSTEM", "[Quest started.]"),
                  ("NARRATOR", "Bob opened the window.")),
            auto_source,
            _rows(("NARRATOR", "He read “The Book” aloud."),
                  ("SPOKEN", "Hello,"),
                  ("NARRATOR", "Alice said."),
                  ("NARRATOR", "Bob opened the window.")),
        )

    def test_underscore_divider_edits_and_drops_pass(self):
        for source_div in ("_", "__", "___", "_ _ _"):
            source = f"Alice walked to the door.\n\n{source_div}\n\nBob opened the window."
            system_source = (
                f"Alice walked to the door.\n\n[Quest started.]\n\n{source_div}\n\nBob opened the window."
            )
            auto_source = (
                f'He read “The Book” aloud.\n\n{source_div}\n\n“Hello,” Alice said.\n\nBob opened the window.'
            )
            edits = (
                None,  # dropped
                source_div,
                source_div + "_",  # lengthened
                r"\_" if source_div == "_" else r"\_\_",  # escaped
                "-",
                "--",
                "---",
                "—",
                "***",
                "**_",
            )
            for edit in edits:
                mid = () if edit is None else (("NARRATOR", edit),)
                with self.subTest(source_div=source_div, edit=edit):
                    self._assert_passes_modes(
                        source,
                        _rows(("NARRATOR", "Alice walked to the door."), *mid,
                              ("NARRATOR", "Bob opened the window.")),
                        system_source,
                        _rows(("NARRATOR", "Alice walked to the door."),
                              ("SYSTEM", "[Quest started.]"), *mid,
                              ("NARRATOR", "Bob opened the window.")),
                        auto_source,
                        _rows(("NARRATOR", "He read “The Book” aloud."), *mid,
                              ("SPOKEN", "Hello,"),
                              ("NARRATOR", "Alice said."),
                              ("NARRATOR", "Bob opened the window.")),
                    )

    def test_ideographic_zero_divider_edits_and_drops_pass(self):
        for source_div in ("〇 〇 〇", "〇〇〇", "〇\u3000〇\u3000〇"):
            source = f"Alice walked to the door.\n\n{source_div}\n\nBob opened the window."
            system_source = (
                f"Alice walked to the door.\n\n[Quest started.]\n\n{source_div}\n\nBob opened the window."
            )
            auto_source = (
                f'He read “The Book” aloud.\n\n{source_div}\n\n“Hello,” Alice said.\n\nBob opened the window.'
            )
            for edit in (None, "〇〇〇", "〇 〇 〇", "○ ○ ○", "***", "---", "**_"):
                mid = () if edit is None else (("NARRATOR", edit),)
                with self.subTest(source_div=source_div, edit=edit):
                    self._assert_passes_modes(
                        source,
                        _rows(("NARRATOR", "Alice walked to the door."), *mid,
                              ("NARRATOR", "Bob opened the window.")),
                        system_source,
                        _rows(("NARRATOR", "Alice walked to the door."),
                              ("SYSTEM", "[Quest started.]"), *mid,
                              ("NARRATOR", "Bob opened the window.")),
                        auto_source,
                        _rows(("NARRATOR", "He read “The Book” aloud."), *mid,
                              ("SPOKEN", "Hello,"),
                              ("NARRATOR", "Alice said."),
                              ("NARRATOR", "Bob opened the window.")),
                    )

    def test_divider_positions_start_end_multiple_and_multiline_entry(self):
        # Start of chunk
        self.assertTrue(pq.validate_segment_quality(
            "***\n\nBob opened the window.",
            _rows(("NARRATOR", "**_"), ("NARRATOR", "Bob opened the window.")),
        )["passed"])
        self.assertTrue(pq.validate_segment_quality(
            "__\n\nBob opened the window.",
            _rows(("NARRATOR", "Bob opened the window.")),
        )["passed"])
        # End of chunk
        self.assertTrue(pq.validate_segment_quality(
            "Alice walked to the door.\n\n___",
            _rows(("NARRATOR", "Alice walked to the door."), ("NARRATOR", "---")),
        )["passed"])
        self.assertTrue(pq.validate_segment_quality(
            "Alice walked to the door.\n\n〇 〇 〇",
            _rows(("NARRATOR", "Alice walked to the door.")),
        )["passed"])
        # Divider-only chunk
        self.assertTrue(pq.validate_segment_quality(
            "***", _rows(("NARRATOR", "**_"))
        )["passed"])
        # Multiple dividers in one chunk (both consecutive and separated)
        source_multi = "Alice walked.\n\n***\n\nMiddle line.\n\n__\n\nBob ran."
        self.assertTrue(pq.validate_segment_quality(
            source_multi,
            _rows(("NARRATOR", "Alice walked."), ("NARRATOR", "**_"),
                  ("NARRATOR", "Middle line."), ("NARRATOR", "---"),
                  ("NARRATOR", "Bob ran.")),
        )["passed"])
        # Consecutive dividers collapsed or dropped
        source_consec = "Alice walked.\n\n***\n\n__\n\nBob ran."
        self.assertTrue(pq.validate_segment_quality(
            source_consec,
            _rows(("NARRATOR", "Alice walked."), ("NARRATOR", "**_"), ("NARRATOR", "Bob ran.")),
        )["passed"])
        # Single multiline NARRATOR entry with rewritten or dropped divider
        self.assertTrue(pq.validate_segment_quality(
            "Alice walked to the door.\n\n***\n\nBob opened the window.",
            _rows(("NARRATOR", "Alice walked to the door.\n\n**_\n\nBob opened the window.")),
        )["passed"])
        self.assertTrue(pq.validate_segment_quality(
            "Alice walked to the door.\n\n__\n\nBob opened the window.",
            _rows(("NARRATOR", "Alice walked to the door.\n\nBob opened the window.")),
        )["passed"])
        self.assertTrue(pq.validate_segment_quality(
            "Alice walked to the door.\n\n__\n\nBob opened the window.",
            _rows(("NARRATOR", "Alice walked to the door. Bob opened the window.")),
        )["passed"])

    def test_system_row_with_stray_quote_after_rewritten_or_dropped_divider(self):
        for source_div, edit in (("***", "**_"), ("__", None), ("〇 〇 〇", "〇〇〇")):
            source = (
                f'Alice walked to the door.\n\n{source_div}\n\n'
                'HP "+10\n\n“Ready?” Mara asked.'
            )
            mid = () if edit is None else (("NARRATOR", edit),)
            rows = _rows(
                ("NARRATOR", "Alice walked to the door."),
                *mid,
                ("SYSTEM", 'HP "+10'),
                ("SPOKEN", "Ready?"),
                ("NARRATOR", "Mara asked."),
            )
            for bracket_roles in (None, {"square": "speech"}):
                for auto_roles in (False, True):
                    with self.subTest(source_div=source_div, edit=edit,
                                      bracket_roles=bracket_roles, auto_roles=auto_roles):
                        report = pq.validate_segment_for_controls(
                            source, rows,
                            auto_quote_roles=auto_roles,
                            bracket_roles=bracket_roles,
                            model_system=True,
                        )
                        self.assertTrue(report["passed"], report["findings"])

    def test_get_book_spelled_rows_restores_rewritten_dividers_without_mutating(self):
        cases = (
            ("He read “The Book” aloud.\n\n***\n\n“Hello,” Alice said.",
             "**_", "***"),
            ("He read “The Book” aloud.\n\n__\n\n“Hello,” Alice said.",
             r"\_\_", "__"),
            ("He read “The Book” aloud.\n\n〇 〇 〇\n\n“Hello,” Alice said.",
             "〇〇〇", "〇 〇 〇"),
            ("Alice walked to the door.\n\n***\n\nBob opened the window.",
             "**_", "***"),
        )
        for source, bad_div, expected_div in cases:
            analysis = pq.analyze_outer_quote_regions(
                source, auto_quote_roles=True, earlier_reading=False)
            if "“Hello,”" in source:
                rows = _rows(("NARRATOR", "He read “The Book” aloud."),
                             ("NARRATOR", bad_div),
                             ("SPOKEN", "Hello,"),
                             ("NARRATOR", "Alice said."))
            else:
                rows = _rows(("NARRATOR", "Alice walked to the door."),
                             ("NARRATOR", bad_div),
                             ("NARRATOR", "Bob opened the window."))
            snapshot = copy.deepcopy(rows)
            with self.subTest(source=source[:40], bad_div=bad_div):
                spelled = pq.get_book_spelled_rows(source, rows, analysis)
                self.assertEqual(rows, snapshot)  # Rule 17: inputs untouched
                self.assertEqual(len(spelled), len(rows))
                self.assertEqual(spelled[1]["text"], expected_div)

    def test_censored_underscores_inside_quotes_stay_strict(self):
        for opener, closer in (("“", "”"), ('"', '"'), ("‘", "’"), ("「", "」"), ("«", "»")):
            source = f"Alice walked to the door.\n\n{opener}______{closer}\n\nBob opened the window."
            # Verbatim censored word inside quotes still passes.
            ok_rows = _rows(("NARRATOR", "Alice walked to the door."),
                            ("SPOKEN", "______"),
                            ("NARRATOR", "Bob opened the window."))
            with self.subTest(quotes=opener + closer, kind="verbatim"):
                self.assertTrue(pq.validate_segment_quality(source, ok_rows)["passed"])
            # Dropping, escaping, lengthening, or rewriting as dashes MUST fail.
            bad_variants = (
                (),
                (("SPOKEN", "_______"),),
                (("SPOKEN", r"\_\_\_\_\_\_"),),
                (("SPOKEN", "---"),),
                (("NARRATOR", "---"),),
            )
            for mid in bad_variants:
                rows = _rows(("NARRATOR", "Alice walked to the door."), *mid,
                             ("NARRATOR", "Bob opened the window."))
                with self.subTest(quotes=opener + closer, bad=mid):
                    self.assertFalse(pq.validate_segment_quality(source, rows)["passed"])
                    self.assertFalse(pq.validate_segment_quality(
                        source + "\n\n[Log entry.]",
                        [*rows, {"type": "SYSTEM", "text": "[Log entry.]"}],
                        model_system=True,
                    )["passed"])

    def test_censored_blank_and_real_divider_in_same_chunk(self):
        source = "Alice walked to the door.\n\n“______”\n\n___\n\nBob opened the window."
        # Keeping censored blank + rewriting or dropping real divider passes.
        for div_mid in ((("NARRATOR", "---"),), ()):
            rows = _rows(
                ("NARRATOR", "Alice walked to the door."),
                ("SPOKEN", "______"),
                *div_mid,
                ("NARRATOR", "Bob opened the window."),
            )
            with self.subTest(case="keep_censored", div_mid=div_mid):
                self.assertTrue(pq.validate_segment_quality(source, rows)["passed"])
        # Altering censored blank while keeping real divider MUST fail.
        for bad_blank in ("---", "_______", r"\_\_\_\_\_\_"):
            rows = _rows(
                ("NARRATOR", "Alice walked to the door."),
                ("SPOKEN", bad_blank),
                ("NARRATOR", "___"),
                ("NARRATOR", "Bob opened the window."),
            )
            with self.subTest(case="bad_censored", bad_blank=bad_blank):
                self.assertFalse(pq.validate_segment_quality(source, rows)["passed"])

    def test_real_word_edits_and_misplaced_or_wrong_role_dividers_stay_rejected(self):
        # 1. Real word edited alongside divider rewrite
        source = "Alice walked to the door.\n\n***\n\nBob opened the window."
        self.assertFalse(pq.validate_segment_quality(
            source,
            _rows(("NARRATOR", "Alice walked to the door."),
                  ("NARRATOR", "**_"),
                  ("NARRATOR", "Charlie closed the window.")),
        )["passed"])
        # 2. Divider replaced with real word
        for bad in ("Meanwhile.", "Scene break", "**_a", "1", "end"):
            with self.subTest(replacement=bad):
                self.assertFalse(pq.validate_segment_quality(
                    source,
                    _rows(("NARRATOR", "Alice walked to the door."),
                          ("NARRATOR", bad),
                          ("NARRATOR", "Bob opened the window.")),
                )["passed"])
        # 3. Hallucinated divider when source has none
        no_div_source = "Alice walked to the door.\n\nBob opened the window."
        for hallucinated in ("**_", "___", "〇 〇 〇"):
            with self.subTest(hallucinated=hallucinated):
                self.assertFalse(pq.validate_segment_quality(
                    no_div_source,
                    _rows(("NARRATOR", "Alice walked to the door."),
                          ("NARRATOR", hallucinated),
                          ("NARRATOR", "Bob opened the window.")),
                )["passed"])
        # 4. Divider moved to wrong position
        self.assertFalse(pq.validate_segment_quality(
            source,
            _rows(("NARRATOR", "**_"),
                  ("NARRATOR", "Alice walked to the door."),
                  ("NARRATOR", "Bob opened the window.")),
        )["passed"])
        # 5. Duplicate divider entry for a single source divider
        self.assertFalse(pq.validate_segment_quality(
            source,
            _rows(("NARRATOR", "Alice walked to the door."),
                  ("NARRATOR", "**_"),
                  ("NARRATOR", "**_"),
                  ("NARRATOR", "Bob opened the window.")),
        )["passed"])
        # 6. Wrong role (SPOKEN or SYSTEM) on narration divider
        quoted_source = "“Hello,” Alice said.\n\n___\n\nBob opened the window."
        self.assertFalse(pq.validate_segment_quality(
            quoted_source,
            _rows(("SPOKEN", "Hello,"),
                  ("NARRATOR", "Alice said."),
                  ("SPOKEN", "---"),
                  ("NARRATOR", "Bob opened the window.")),
        )["passed"])
        self.assertFalse(pq.validate_segment_quality(
            source,
            _rows(("NARRATOR", "Alice walked to the door."),
                  ("SYSTEM", "**_"),
                  ("NARRATOR", "Bob opened the window.")),
            model_system=True,
        )["passed"])
        # 7. Single standalone 〇 (numeral zero) is not a divider
        self.assertFalse(pq.validate_segment_quality(
            "Count down now.\n\n〇\n\nZero reached.",
            _rows(("NARRATOR", "Count down now."), ("NARRATOR", "Zero reached.")),
        )["passed"])
        # 8. Pause-only line (...) is not a divider
        self.assertFalse(pq.validate_segment_quality(
            "Alice waited.\n\n...\n\nBob waited.",
            _rows(("NARRATOR", "Alice waited."), ("NARRATOR", "**_"), ("NARRATOR", "Bob waited.")),
        )["passed"])
        # 9. Divider inside a multiline quotation is not a narration divider
        inside_quote = "“First line,\n___\nsecond line.”"
        self.assertFalse(pq.validate_segment_quality(
            inside_quote,
            _rows(("SPOKEN", "First line,\n---\nsecond line.")),
        )["passed"])
        # 10. Real word with inline underscore or 〇 is still strictly checked
        self.assertFalse(pq.validate_segment_quality(
            "The key user_name was accepted.",
            _rows(("NARRATOR", "The key username was accepted.")),
        )["passed"])
        self.assertFalse(pq.validate_segment_quality(
            "The year 二〇二六 arrived.",
            _rows(("NARRATOR", "The year 2026 arrived.")),
        )["passed"])
        # 11. Empty divider entry still fails empty_text
        report = pq.validate_segment_quality(
            source,
            _rows(("NARRATOR", "Alice walked to the door."),
                  ("NARRATOR", "   "),
                  ("NARRATOR", "Bob opened the window.")),
        )
        self.assertFalse(report["passed"])
        self.assertIn("empty_text", [f["code"] for f in report["findings"]])

    def test_failing_chunk_keeps_original_entry_numbers_when_divider_was_dropped(self):
        # Entry 2 has a quote misclassification; a dropped divider before it must
        # not shift the reported entry_number from 2 to 3.
        source = "Alice walked.\n\n__\n\n“Hello,” Bob said."
        rows = _rows(("NARRATOR", "Alice walked."), ("NARRATOR", "“Hello,” Bob said."))
        report = pq.validate_segment_quality(source, rows)
        self.assertFalse(report["passed"])
        quote_findings = [f for f in report["findings"] if f.get("entry_number") is not None]
        self.assertTrue(quote_findings)
        self.assertTrue(all(f["entry_number"] == 2 for f in quote_findings), quote_findings)

    def test_combined_divider_and_book_spelling_difference_in_auto_mode(self):
        source = "He read “The Book” aloud.\n\n__\n\n“I don’t know,” Alice said.\n\nBob opened the window."
        analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True, earlier_reading=False)
        for div_mid in ((("NARRATOR", "---"),), ()):
            rows = _rows(
                ("NARRATOR", "He read “The Book” aloud."),
                *div_mid,
                ("SPOKEN", "I don't know,"),
                ("NARRATOR", "Alice said."),
                ("NARRATOR", "Bob opened the window."),
            )
            with self.subTest(div_mid=div_mid):
                report = pq.validate_segment_quality(
                    source, rows, quote_analysis=analysis, auto_quote_roles=True)
                self.assertTrue(report["passed"], report["findings"])

    def test_neighbor_anchored_fallback_and_cjk_inline_drop(self):
        # A tolerable single-word spelling variant far from the divider in a
        # 24-word plain chunk: without reconciling **_, trigram recall drops to
        # 18/22 = 0.818 (< 0.90); with neighbor-anchored reconciliation it is
        # 20/22 = 0.909 (>= 0.90) and passes.
        first = "The grey lantern hung softly beside the quiet garden path for Mara."
        second = "Later that night Bob crossed the stone bridge beside the east gate."
        source = f"{first}\n\n***\n\n{second}"
        rows = _rows(
            ("NARRATOR", first.replace("grey", "gray")),
            ("NARRATOR", "**_"),
            ("NARRATOR", second),
        )
        self.assertTrue(pq.validate_segment_quality(source, rows)["passed"])
        # CJK single NARRATOR entry with dropped 〇 〇 〇 divider exercises CJK token offsets.
        jp_source = "太郎は静かに戸を閉めた。\n\n〇 〇 〇\n\n花子は窓を開けた。"
        jp_rows = _rows(("NARRATOR", "太郎は静かに戸を閉めた。花子は窓を開けた。"))
        self.assertTrue(pq.validate_segment_quality(jp_source, jp_rows)["passed"])
        # A ___ line inside a multiline quote or carried speech is never a narration divider,
        # even with unquoted_must_be_narrator=False.
        inside_quote = "“First line,\n___\nsecond line.”"
        self.assertFalse(pq.validate_segment_quality(
            inside_quote,
            _rows(("SPOKEN", "First line,\n---\nsecond line.")),
            unquoted_must_be_narrator=False,
        )["passed"])
        carried_source = "still talking.\n___\nstill talking.”\n\nNext paragraph."
        carried_analysis = list(pq.iter_chunk_quote_analyses(["“We began", carried_source]))[1]
        self.assertFalse(pq.validate_segment_quality(
            carried_source,
            _rows(("SPOKEN", "still talking.\n---\nstill talking."), ("NARRATOR", "Next paragraph.")),
            quote_analysis=carried_analysis,
            unquoted_must_be_narrator=False,
        )["passed"])
        # Wrong role SPOKEN "**_" on an unquoted *** divider MUST stay rejected.
        self.assertFalse(pq.validate_segment_quality(
            "“Hello,” Alice said.\n\n***\n\nBob opened the window.",
            _rows(("SPOKEN", "Hello,"), ("NARRATOR", "Alice said."),
                  ("SPOKEN", "**_"), ("NARRATOR", "Bob opened the window.")),
        )["passed"])
        # Music cues ♪♫ are never treated as scene dividers.
        self.assertFalse(pq.validate_segment_quality(
            "Alice walked to the door.\n\n♪ ♪\n\nBob opened the window.",
            _rows(("NARRATOR", "Alice walked to the door."), ("NARRATOR", "**_"),
                  ("NARRATOR", "Bob opened the window.")),
        )["passed"])
        # Dangling or non-divider backslash escapes are rejected.
        for bad_escape in ("\\", r"\a", r"\\", "***\\"):
            with self.subTest(bad_escape=bad_escape):
                self.assertFalse(pq.validate_segment_quality(
                    "Alice walked to the door.\n\n__\n\nBob opened the window.",
                    _rows(("NARRATOR", "Alice walked to the door."),
                          ("NARRATOR", bad_escape),
                          ("NARRATOR", "Bob opened the window.")),
                )["passed"])
        # Emoji ornament runs (>= 2) vs single emoji (not a source divider).
        self.assertTrue(pq.validate_segment_quality(
            "Alice walked to the door.\n\n🐉 🐉 🐉\n\nBob opened the window.",
            _rows(("NARRATOR", "Alice walked to the door."), ("NARRATOR", "**_"),
                  ("NARRATOR", "Bob opened the window.")),
        )["passed"])
        self.assertFalse(pq.validate_segment_quality(
            "Alice walked to the door.\n\n🐉\n\nBob opened the window.",
            _rows(("NARRATOR", "Alice walked to the door."), ("NARRATOR", "**_"),
                  ("NARRATOR", "Bob opened the window.")),
        )["passed"])
        # Bracket roles + two SYSTEM rows with stray quotes straddling a rewritten divider
        # where the second stray quote shares a paragraph with straight-quoted speech.
        two_sys_source = 'HP "+10\n\n***\n\nMP "+5. "Ready?" Mara asked.'
        two_sys_rows = _rows(
            ("SYSTEM", 'HP "+10'),
            ("NARRATOR", "**_"),
            ("SYSTEM", 'MP "+5.'),
            ("SPOKEN", "Ready?"),
            ("NARRATOR", "Mara asked."),
        )
        report = pq.validate_segment_for_controls(
            two_sys_source, two_sys_rows,
            bracket_roles={"square": "speech"}, model_system=True,
        )
        self.assertTrue(report["passed"], report["findings"])

    def test_valid_flow_exact_divider_and_unquoted_flag_variants(self):
        # Verify unquoted_must_be_narrator=False allows SPOKEN divider rewrite too,
        # and exact non-divider underscore token alongside real divider still works.
        source = "“______”\n\n***\n\nBob opened the window."
        rows = _rows(("NARRATOR", "______"), ("NARRATOR", "**_"), ("NARRATOR", "Bob opened the window."))
        report = pq.validate_segment_quality(
            source, rows, quoted_must_be_spoken=False, unquoted_must_be_narrator=False)
        self.assertTrue(report["passed"], report["findings"])
        # Standalone divider with whitespace padding restores cleanly.
        padded = "Alice walked to the door.\n\n   ***   \n\nBob opened the window."
        self.assertTrue(pq.validate_segment_quality(
            padded,
            _rows(("NARRATOR", "Alice walked to the door."),
                  ("NARRATOR", " **_ "),
                  ("NARRATOR", "Bob opened the window.")),
        )["passed"])


class DividerRestoreTests(unittest.TestCase):
    """Step 1 saves the divider of the book, so that the voice keeps the pause of a scene break."""

    def run_step1(self, source, rows, params):
        analysis = next(pq.iter_chunk_quote_analyses(
            [source], auto_quote_roles=worker.get_segment_auto_quote_policy(params), style=""))
        return worker.segment_chunk(get_client(rows), "stub", source, params, max_retries=0, quote_analysis=analysis)

    def test_a_rewritten_or_dropped_divider_is_saved_as_the_book_has_it(self):
        last = _rows(("SPOKEN", "Hello,"), ("NARRATOR", "Alice said."), ("NARRATOR", "Bob opened the window."))
        auto = LLMGenParams(segmentation="auto")
        title, plain = "He read “The Book” aloud.", "Alice walked to the door."  # Only Auto keeps a title in narration.
        for params, text in ((auto, title), (auto, plain), (replace(auto, model_system=True), title),
                             (replace(auto, segmentation="llm"), plain)):
            first = _rows(("NARRATOR", text))
            for divider in ("***", "■", "◇ ◇ ◇", "---", "___", "〇 〇 〇"):
                source = f"{text}\n\n{divider}\n\n“Hello,” Alice said.\n\nBob opened the window."
                for edit in (None, "**_", "—", "〇"):
                    mid = [] if edit is None else _rows(("NARRATOR", edit))
                    with self.subTest(segmentation=params.segmentation, system=params.model_system, text=text, divider=divider, edit=edit):
                        saved = self.run_step1(source, [*first, *mid, *last], params)
                        self.assertEqual([*first, *_rows(("NARRATOR", divider)), *last], saved)

    def test_a_quoted_blank_does_not_block_the_divider_before_it(self):
        for params in (LLMGenParams(segmentation="auto"), LLMGenParams(segmentation="llm"),
                       LLMGenParams(segmentation="llm", unquoted_must_be_narrator=False)):
            for before in (True, False):
                lines = ["___", "“______”"] if before else ["“______”", "___"]
                source = "\n\n".join(lines)
                expected = _rows(("NARRATOR", "___"), ("SPOKEN", "______"))
                with self.subTest(mode=params.segmentation, strict=params.unquoted_must_be_narrator, before=before):
                    saved = self.run_step1(source, _rows(("SPOKEN", "______")), params)
                    self.assertEqual(expected if before else expected[::-1], saved)
                    for bad in ("_______", "---", r"\_\_\_\_\_\_"):
                        self.assertFalse(self.run_step1(source, _rows(("SPOKEN", bad)), params))

    def test_a_permitted_spoken_divider_keeps_its_role_and_the_book_symbol(self):
        source = "Alice waited.\n\n***\n\nBob slept."
        rows = _rows(("NARRATOR", "Alice waited."), ("SPOKEN", "〇"), ("NARRATOR", "Bob slept."))
        params = LLMGenParams(segmentation="llm", unquoted_must_be_narrator=False)
        self.assertEqual([rows[0], {"type": "SPOKEN", "text": "***"}, rows[2]],
                         self.run_step1(source, rows, params))
        self.assertFalse(self.run_step1(source, rows, replace(params, unquoted_must_be_narrator=True)))

    def test_a_quoted_symbol_stays_spoken_on_its_side_of_a_dropped_divider(self):
        first, last = "Wind rose.", "Rain reached the pier."
        for mode in ("auto", "llm"):
            params = LLMGenParams(segmentation=mode, unquoted_must_be_narrator=False)
            for glyph in ("★", "★★", "❤", "○", "©", "®", "™", "♫", "…", "→", "[──✦──]"):
                for before in (True, False):
                    with self.subTest(mode=mode, glyph=glyph, before=before):
                        middle = ["***", f"“{glyph}”"]
                        expected = _rows(("NARRATOR", "***"), ("SPOKEN", glyph))
                        if not before:
                            middle.reverse()
                            expected.reverse()
                        source = "\n\n".join([first, *middle, last])
                        rows = _rows(("NARRATOR", first), ("SPOKEN", glyph), ("NARRATOR", last))
                        self.assertEqual([rows[0], *expected, rows[2]], self.run_step1(source, rows, params))

    def test_step1_distinguishes_a_literal_symbol_from_its_adjacent_divider(self):
        first, last = "Rain reached the harbor.", "The watchman shut the gate."
        for mode in ("auto", "llm", "lexical"):
            for glyph in ("©", "〇", "★", "→", "♫"):
                for reverse in (False, True):
                    for repeated in (False, True):
                        # A bare star is a scene break. Music and arrows cannot replace one.
                        if (not repeated and glyph == "★") or (repeated and glyph in ("→", "♫")):
                            continue
                        role = "SPOKEN" if repeated else "NARRATOR"
                        params = LLMGenParams(segmentation=mode, unquoted_must_be_narrator=not repeated)
                        book = ["***", f"“{glyph}”" if repeated else glyph]
                        expected = [(role, "***"), (role, glyph)]
                        reply = [(role, glyph)] * (2 if repeated else 1)
                        if reverse:
                            book.reverse()
                            expected.reverse()
                        source = "\n\n".join([first, *book, last])
                        prefix, suffix = ("NARRATOR", first), ("NARRATOR", last)
                        with self.subTest(mode=mode, glyph=glyph, reverse=reverse, repeated=repeated):
                            self.assertEqual(
                                _rows(prefix, *expected, suffix),
                                self.run_step1(source, _rows(prefix, *reply, suffix), params))

    def test_repeated_symbols_reserve_one_place_each_in_book_order(self):
        params = LLMGenParams(segmentation="llm", unquoted_must_be_narrator=False)
        first, last = ("NARRATOR", "Rain fell."), ("NARRATOR", "The bells rang.")
        for order in (("©", "***", "©"), ("***", "©", "©"), ("©", "©", "***")):
            for role in ("NARRATOR", "SPOKEN"):
                source = "\n\n".join([first[1], *(f"“{x}”" if x == "©" and role == "SPOKEN" else x for x in order), last[1]])
                for keep in (False, True):
                    rows = _rows(first, *[(role, "©")] * (3 if keep else 2), last)
                    expected = [(role if x == "©" or keep else "NARRATOR", x) for x in order]
                    with self.subTest(order=order, role=role, keep=keep):
                        self.assertEqual(_rows(first, *expected, last), self.run_step1(source, rows, params))

    def test_repairs_name_only_the_changed_rows_at_their_saved_numbers(self):
        source = "Rain fell.\n\n***\n\nThe bells rang.\n\n◆\n\nThe gates opened."
        rows = _rows(("NARRATOR", "Rain fell."), ("NARRATOR", "The bells rang."),
                     ("NARRATOR", "**_"), ("NARRATOR", "The gates opened."))
        with patch_family(THREE_PASS_FAMILY, "call_llm_for_entries") as call:
            self.run_step1(source, rows, LLMGenParams(segmentation="llm"))
        repaired = call.call_args.kwargs["transform_entries"](rows)
        self.assertEqual(source.split("\n\n"), [row["text"] for row in repaired["entries"]])
        self.assertEqual([{"entry_number": n, "code": "restored_book_spelling"} for n in (2, 4)], repaired["changes"])

    def test_a_restored_divider_leaves_opening_punctuation_with_the_next_sentence(self):
        for first, last in (("灯灭了。", "（铃响了。）"), ("The rain fell.", "(The fog lifted.)"),
                            ("The rain fell.", "(The fog lifted [by noon].)")):
            for gap in ("", " ", "\n"):
                with self.subTest(first=first, last=last, gap=gap):
                    source = f"{first}\n\n***\n\n{last}"
                    rows = _rows(("NARRATOR", first + gap + last))
                    saved = self.run_step1(source, rows, LLMGenParams(segmentation="auto"))
                    self.assertEqual(1, len(saved))
                    self.assertEqual([first, "***", last], [line for line in saved[0]["text"].splitlines() if line])
        # With the quote control off, the row keeps the opening quote too.
        params = LLMGenParams(segmentation="llm", quoted_must_be_spoken=False)
        source = "Rain fell.\n\n***\n\n«The fog lifted.»"
        rows = _rows(("NARRATOR", "Rain fell.«The fog lifted.»"))
        self.assertEqual(_rows(("NARRATOR", source)), self.run_step1(source, rows, params))

    def test_a_joined_row_keeps_ambiguous_punctuation_on_the_source_side(self):
        first = 'A witness wrote "The rain fell."'
        for mode in ("auto", "llm", "lexical"):
            params = LLMGenParams(segmentation=mode, quoted_must_be_spoken=False)
            for last in ('"The fog lifted."', "'The fog lifted.'", "—The fog lifted.", "…The fog lifted."):
                with self.subTest(mode=mode, last=last):
                    source = f"{first}\n\n***\n\n{last}"
                    self.assertEqual(_rows(("NARRATOR", source)),
                                     self.run_step1(source, _rows(("NARRATOR", first + last)), params))

    def test_a_restored_divider_stands_between_the_signs_that_the_book_puts_around_it(self):
        from project import group_into_chunks

        for first, last, gap in (("Où est-il ?", "La neige tombait.", " "), ("Il pleuvait\u00a0!", "La neige tombait.", " "),
                                 ("Rain fell —", "Snow fell.", " "), ("Wait . . .", "Snow fell.", " "),
                                 ("Rain fell. …", "Snow fell.", " "), ("Rain fell.", "¿Quién llamó?", ""),
                                 ("Rain fell.", "'Twas late.", ""), ("Er las „Zu“.", "Der Regen fiel.", " "),
                                 ("Er las »Zu«.", "Der Regen fiel.", " "), ("Il lut «\u202fFermé\u202f».", "La neige tombait.", " ")):
            with self.subTest(first=first, last=last):
                source = f"{first}\n\n***\n\n{last}"
                saved = self.run_step1(source, _rows(("NARRATOR", first + gap + last)), LLMGenParams(segmentation="auto"))
                self.assertEqual(_rows(("NARRATOR", source)), saved)
                chunks = group_into_chunks([{"speaker": "NARRATOR", "text": saved[0]["text"]}])
                self.assertEqual([" ".join(first.split()), last], [" ".join(chunk["text"].split()) for chunk in chunks])
        # Without the quote controls, and with a sign typed another way.
        for first, last, typed in (("Er las „Zu“.", "Der Regen fiel.", "Er las „Zu“. Der Regen fiel."),
                                   ("Rain fell. “No.”", "(Snow fell.)", 'Rain fell. "No."(Snow fell.)'),
                                   ("Rain fell…", "¿Quién?", "Rain fell...¿Quién?"),
                                   ("Où est “Zoé ?”", "La neige.", 'Où est “Zoé ?" La neige.')):
            with self.subTest(typed=typed):
                rows = _rows(("NARRATOR", typed))
                saved = pq.get_divider_reconciled_rows(f"{first}\n\n***\n\n{last}", rows)
                head, _, tail = saved[0]["text"].partition("\n\n***\n\n")
                self.assertEqual((typed[:-len(tail)].rstrip(), last), (head, tail))

    def test_a_symbol_that_the_book_prints_is_never_overwritten_by_the_divider_beside_it(self):
        first, last = ("NARRATOR", "Wind rose."), ("NARRATOR", "Rain reached the pier.")
        for mode in ("auto", "llm"):
            params = LLMGenParams(segmentation=mode)
            for glyph in ("©", "✓", "☎", "👍", "—", "+++", "…"):
                # Auto asks again when a quoted pause comes back as narration.
                for printed in (glyph,) if (mode, glyph) == ("auto", "…") else (glyph, f"“{glyph}”"):
                    for before in (True, False):
                        middle, expected = ["***", printed], _rows(("NARRATOR", "***"), ("NARRATOR", glyph))
                        if not before:
                            middle.reverse()
                            expected.reverse()
                        source = "\n\n".join([first[1], *middle, last[1]])
                        with self.subTest(mode=mode, printed=printed, before=before):
                            rows = _rows(first, ("NARRATOR", glyph), last)
                            self.assertEqual([rows[0], *expected, rows[2]], self.run_step1(source, rows, params))
                            if printed != glyph:
                                continue
                            one = _rows(("NARRATOR", f"{first[1]}\n\n{glyph}\n\n{last[1]}"))
                            saved = self.run_step1(source, one, params)
                            self.assertEqual([first[1], *(row["text"] for row in expected), last[1]],
                                             [line for row in saved for line in row["text"].splitlines() if line])
        # Two dashes for one: one of them stands for the divider.
        rows = _rows(first, ("NARRATOR", "—"), ("NARRATOR", "—"), last)
        saved = pq.get_divider_reconciled_rows(f"{first[1]}\n\n***\n\n—\n\n{last[1]}", rows)
        self.assertEqual([first[1], "***", "—", last[1]], [row["text"] for row in saved])

    def test_a_divider_that_the_reply_kept_beside_its_words_is_not_doubled(self):
        first, last = "Rain fell.", "Snow fell."
        for divider in ("***", "* * *", "◆", "■", "___", "〇 〇 〇"):
            source = f"{first}\n\n{divider}\n\n{last}"
            for texts in ([f"{first} {divider} {last}"], [f"{first} {divider}", last], [first, f"{divider} {last}"],
                          [f"{first}\n{divider} {last}"]):
                for mode in ("auto", "llm"):
                    with self.subTest(divider=divider, texts=texts, mode=mode):
                        saved = self.run_step1(source, _rows(*(("NARRATOR", text) for text in texts)), LLMGenParams(segmentation=mode))
                        self.assertEqual([first, divider, last],
                                         [line for row in saved for line in row["text"].splitlines() if line])
        source = "Press ■ to stop.\n\n■\n\nSnow fell."
        rows = _rows(("NARRATOR", "Press ■ to stop."), ("NARRATOR", "Snow fell."))
        self.assertEqual(["Press ■ to stop.", "■", "Snow fell."],
                         [row["text"] for row in pq.get_divider_reconciled_rows(source, rows)])
        for gap in ("", " "):
            joined = _rows(("NARRATOR", gap.join(source.split("\n\n"))))
            self.assertEqual(_rows(("NARRATOR", source)), self.run_step1(source, joined, LLMGenParams()))
            self.assertEqual(_rows(("NARRATOR", gap.join(source.split("\n\n")))), joined)
        for lead in ("Press ■.", "Pick ■", "Say “■”"):
            source = f"{lead}\n\n■\n\nSnow fell."
            for middle in (" ", " ■ "):
                joined = _rows(("NARRATOR", lead + middle + "Snow fell."))
                with self.subTest(lead=lead, middle=middle):
                    self.assertEqual(_rows(("NARRATOR", source)), pq.get_divider_reconciled_rows(source, joined))

    def test_a_divider_and_a_literal_symbol_on_the_same_line_keep_both(self):
        for book, reply in (("©\n\n***", "© ⁂"), ("***\n\n©", "*** ©"), ("***\n\n©", "© ©")):
            source = f"Rain fell.\n\n{book}\n\nSnow fell."
            rows = _rows(("NARRATOR", f"Rain fell.\n\n{reply}\n\nSnow fell."))
            with self.subTest(reply=reply):
                self.assertEqual(_rows(("NARRATOR", source)), self.run_step1(source, rows, LLMGenParams()))

    def test_a_mixed_symbol_line_keeps_all_the_book_literals(self):
        for printed, typed in (
            (("©", "***", "®"), "© *** ®"),
            (("©", "***", "®"), "©***®"),
            (("©", "***", "®"), "© ⁂ ®"),
            (("©", "***", "®"), "© ®"),
            (("©", "©", "***"), "© © ⁂"),
            (("©", "®", "***"), "© ® ***"),
            (("°", "°", "***"), "° ° ***"),
            (("***", "✓"), "**✓"),
            (("☎", "***"), "☎✦"),
            (("✓", "***"), "✓***"),
            (("—", "***"), "— ***"),
            (("***", "→"), "⁂ →"),
            (("❤️", "***", "®"), "❤️ *** ®"),
        ):
            source = "\n\n".join(("Rain fell.", *printed, "Snow fell."))
            for text in (("Rain fell.", typed, "Snow fell."), (f"Rain fell.\n\n{typed}\n\nSnow fell.",)):
                rows = _rows(*(("NARRATOR", line) for line in text))
                for mode in ("auto", "llm", "lexical"):
                    with self.subTest(printed=printed, typed=typed, text=text, mode=mode):
                        saved = self.run_step1(source, rows, LLMGenParams(segmentation=mode))
                        self.assertEqual(source.split("\n\n"), [part for row in saved for part in row["text"].split("\n\n")])
                        self.assertEqual(saved, pq.get_divider_reconciled_rows(source, saved))

    def test_speech_keeps_both_symbol_names_and_one_pause(self):
        from project import group_into_chunks
        from speech_text import normalize_for_speech

        source = "Rain fell.\n\n©\n\n***\n\n®\n\nSnow fell."
        rows = _rows(("NARRATOR", "Rain fell.\n© ⁂ ®\nSnow fell."))
        saved = self.run_step1(source, rows, LLMGenParams())
        chunks = group_into_chunks([{"speaker": row["type"], "text": row["text"]} for row in saved])
        self.assertEqual(["Rain fell. copyright.", "registered trademark Snow fell."],
                         [normalize_for_speech(chunk["text"]) for chunk in chunks])
        self.assertGreater(chunks[0]["pause_after"], 0)
        self.assertIsNone(chunks[1].get("pause_after"))

    def test_a_row_edge_still_obeys_the_order_of_the_book(self):
        for source, typed in (("Rain fell.\n\n***\n\n©", "Rain fell. ©"), ("©\n\n***\n\nRain fell.", "© Rain fell.")):
            with self.subTest(source=source):
                rows = _rows(("NARRATOR", typed))
                self.assertEqual(_rows(("NARRATOR", source)), self.run_step1(source, rows, LLMGenParams()))
        source = "Bob said “Run!”.\n\n***\n\nSnow fell."
        rows = _rows(("NARRATOR", "Bob said"), ("SPOKEN", "Run!"), ("NARRATOR", ". Snow fell."))
        saved = self.run_step1(source, rows, LLMGenParams(segmentation="llm"))
        self.assertEqual([*rows[:2], {"type": "NARRATOR", "text": ".\n\n***\n\nSnow fell."}], saved)

    def test_a_title_and_a_spoken_sign_have_separate_quote_boundaries(self):
        source = "The sign read “Gate closed”.\n\n“©”\n\n***\n\nSnow fell."
        rows = _rows(("NARRATOR", "The sign read “Gate closed”."), ("SPOKEN", "©"), ("NARRATOR", "Snow fell."))
        self.assertEqual([*rows[:2], {"type": "NARRATOR", "text": "***"}, rows[-1]],
                         pq.get_divider_reconciled_rows(source, rows))
        source = "Rain fell.\n\n■\n\n〇 〇 〇\n\n“■”\n\n***\n\nSnow fell."
        rows = _rows(("NARRATOR", "Rain fell."), ("NARRATOR", "■"), ("SPOKEN", "■"), ("NARRATOR", "Snow fell."))
        saved = self.run_step1(source, rows, LLMGenParams(segmentation="llm"))
        self.assertEqual([*rows[:2], {"type": "NARRATOR", "text": "〇 〇 〇"}, rows[2],
                          {"type": "NARRATOR", "text": "***"}, rows[3]], saved)

    def test_equivalent_punctuation_keeps_the_left_sentence_intact(self):
        for printed, typed, right, tail in (
            ("Où allez-vous ？", "Où allez-vous ?", "La neige tombait.", "La neige tombait."),
            ("Il hésita ...", "Il hésita …", "La neige tombait.", "La neige tombait."),
            ("Is it late ?!", "Is it late !?", "Snow fell.", "Snow fell."),
            ("Is it late…?", "Is it late ...?", "Snow fell.", "Snow fell."),
            ("Is it late?", "Is it late ???", "Snow fell.", "Snow fell."),
            ("Rain fell —", "Rain fell --", "Snow fell.", "Snow fell."),
            ("Rain fell", "Rain fell", "…Snow fell.", "...Snow fell."),
            ("I love ❤️", "I love ❤️", "¿Quién?", "¿Quién?"),
            ("Call 👩‍🚀", "Call 👩‍🚀", "¿Quién?", "¿Quién?"),
        ):
            source = f"{printed}\n\n***\n\n{right}"
            for mode in ("auto", "llm", "lexical"):
                rows = _rows(("NARRATOR", f"{typed} {tail}"))
                params = LLMGenParams(segmentation=mode, quoted_must_be_spoken=False)
                with self.subTest(printed=printed, mode=mode):
                    self.assertEqual(_rows(("NARRATOR", f"{typed}\n\n***\n\n{tail}")),
                                     self.run_step1(source, rows, params))

    def test_a_graphical_inline_rewrite_replaces_one_whole_run(self):
        source = "Rain fell.\n\n***\n\nSnow fell."
        for typed in ("****", "■", "⁂", "* * *", "**_"):
            with self.subTest(typed=typed):
                rows = _rows(("NARRATOR", f"Rain fell. {typed} Snow fell."))
                self.assertEqual(_rows(("NARRATOR", source)), self.run_step1(source, rows, LLMGenParams()))

    def test_white_space_beside_one_divider_does_not_move_the_next(self):
        for second in ("---", "* * *"):
            source = f"Rain fell.\n\n***\n\n{second}\n\nSnow fell."
            for size in (0, 1, 2, 3, 6, 8, 14, 20):
                space = " " * size
                for typed in (f"Rain fell.\n\n***{space}\n\n{second}\n\nSnow fell.", f"Rain fell. ■{space}\nSnow fell.",
                              f"Rain fell.{space} ■ {space}Snow fell.", f"Rain fell.\n■{space}\n■{space}\nSnow fell."):
                    for mode in ("auto", "llm", "lexical"):
                        with self.subTest(second=second, typed=typed, mode=mode):
                            saved = self.run_step1(source, _rows(("NARRATOR", typed)), LLMGenParams(segmentation=mode))
                            self.assertEqual(_rows(("NARRATOR", source)), saved)

    def test_only_the_space_next_to_a_divider_is_trimmed(self):
        source = "Rain fell.\n\n***\n\nSnow fell.\n\n---\n\nFog settled."
        typed = "  Rain fell.\n■   \n   Snow fell.  \n■\n   Fog settled.  "
        rows = _rows(("NARRATOR", typed))
        saved = pq.get_divider_reconciled_rows(source, rows)
        self.assertEqual(_rows(("NARRATOR", f"  {source}  ")), saved)
        self.assertEqual(_rows(("NARRATOR", typed)), rows)

    def test_signs_that_the_reply_types_another_way_or_leaves_out(self):
        for source, typed, expected in (
            ("Rain fell?\n\n***\n\nSnow fell.", "Rain fell Snow fell.", "Rain fell\n\n***\n\nSnow fell."),
            ("Rain fell⋯\n\n***\n\nSnow fell.", "Rain fell… Snow fell.", "Rain fell…\n\n***\n\nSnow fell."),
            ("Rain fell ❤️\n\n***\n\nSnow fell.", "Rain fell ❤ Snow fell.", "Rain fell ❤\n\n***\n\nSnow fell."),
            ("Rain fell\n\n©\n\n***\n\nSnow fell.", "Rain fell © Snow fell.", "Rain fell\n\n©\n\n***\n\nSnow fell."),
        ):
            with self.subTest(source=source):
                rows = _rows(("NARRATOR", typed))
                self.assertEqual(_rows(("NARRATOR", expected)), pq.get_divider_reconciled_rows(source, rows))
        # One sign cannot stand on both sides, and a speech row takes no divider.
        for source, role, typed in (("Rain fell?\n\n***\n\n?Snow fell.", "NARRATOR", "Rain fell? Snow fell."),
                                    ("Rain fell.\n\n***\n\nSnow fell.", "SPOKEN", "Rain fell. Snow fell.")):
            with self.subTest(source=source, role=role):
                rows = _rows((role, typed))
                self.assertIs(rows, pq.get_divider_reconciled_rows(source, rows))

    def test_glued_frames_each_need_a_divider_in_the_book(self):
        for pair in ("[──✦──]◆", "◆ [──✦──]", "[──✦──][──✦──]"):
            with self.subTest(pair=pair):
                rows = _rows(("NARRATOR", f"Rain fell. {pair} Snow fell."))
                source = "Rain fell.\n\n[──✦──]\n\n***\n\nSnow fell."
                self.assertEqual(_rows(("NARRATOR", source)), self.run_step1(source, rows, LLMGenParams()))
                self.assertIs(rows, pq.get_divider_reconciled_rows("Rain fell.\n\n***\n\nSnow fell.", rows))
        for text in ("[──✦──][♪]", "[──✦──]Run", "◆[──✦──)"):
            rows = _rows(("NARRATOR", f"Rain fell. {text} Snow fell."))
            self.assertIs(rows, pq.get_divider_reconciled_rows(source, rows))

    def test_a_divider_typed_with_copies_of_a_literal_symbol_stays_one_divider(self):
        source = "Rain fell.\n\n+\n\nSnow fell.\n\n***\n\nBob ran."
        for reply in ("+++", "+ + +"):
            with self.subTest(reply=reply):
                rows = _rows(("NARRATOR", "Rain fell."), ("NARRATOR", "+"), ("NARRATOR", "Snow fell."),
                             ("NARRATOR", reply), ("NARRATOR", "Bob ran."))
                saved = self.run_step1(source, rows, LLMGenParams())
                self.assertEqual(source.split("\n\n"), [row["text"] for row in saved])

    def test_a_wrapped_ornament_beside_a_quoted_sign_keeps_one_pause(self):
        from project import group_into_chunks

        first, last = "The sign read “Gate closed.”", "Rain reached the pier."
        for ornament in ("[──✦──]", "(── ✦ ──)", "【──✦──】", "[***]", "[◆]", "<──────>"):
            source = f"{first}\n\n{ornament}\n\n{last}"
            for edit in (None, "**_", "[◆]", ornament):
                with self.subTest(ornament=ornament, edit=edit):
                    mid = [] if edit is None else [("NARRATOR", edit)]
                    rows = _rows(("NARRATOR", first), *mid, ("NARRATOR", last))
                    saved = self.run_step1(source, rows, LLMGenParams(segmentation="auto"))
                    self.assertEqual(_rows(("NARRATOR", first), ("NARRATOR", ornament), ("NARRATOR", last)), saved)
                    chunks = group_into_chunks([{"speaker": "NARRATOR", "text": row["text"]} for row in saved])
                    self.assertEqual([first, last], [chunk["text"] for chunk in chunks])
                    self.assertGreater(chunks[0]["pause_after"], 0)
                    self.assertIsNone(chunks[1].get("pause_after"))

    def test_brackets_do_not_make_words_quotes_or_cues_into_dividers(self):
        rows = _rows(("NARRATOR", "Rain fell."), ("NARRATOR", "**_"), ("NARRATOR", "Snow fell."))
        for line in ("[──Chapter 3──]", "[──✦──)", "[♪──♪]", "[──?──]", "[〇]", "[〇〇]", "[]", "“──✦──”", "「──✦──」"):
            with self.subTest(line=line):
                source = f"Rain fell.\n\n{line}\n\nSnow fell."
                self.assertIs(rows, pq.get_divider_reconciled_rows(source, rows))

    def test_an_interior_divider_needs_matching_words_on_both_sides(self):
        source = "Rain fell.\n\n***\n\nSnow melted."
        for first, last in (("Rain stopped.", "Snow melted."), ("Rain fell.", "Ice melted.")):
            with self.subTest(first=first, last=last):
                rows = _rows(("NARRATOR", first), ("NARRATOR", last))
                self.assertIs(rows, pq.get_divider_reconciled_rows(source, rows))

    def test_literal_mode_checks_the_words_after_the_divider_is_restored(self):
        for mode in ("auto", "llm"):
            params = LLMGenParams(segmentation=mode, literal_source_preserving=True)
            for divider, edit in (("***", "**_"), ("__", None)):
                source = f"Alice waited.\n\n{divider}\n\nBob slept."
                first, last = ("NARRATOR", "Alice waited."), ("NARRATOR", "Bob slept.")
                mid = [] if edit is None else [("NARRATOR", edit)]
                with self.subTest(mode=mode, divider=divider):
                    self.assertEqual(_rows(first, ("NARRATOR", divider), last),
                                     self.run_step1(source, _rows(first, *mid, last), params))
                    self.assertFalse(self.run_step1(source, _rows(first, *mid, ("NARRATOR", "Bob left.")), params))

    def test_source_ornaments_require_a_scene_break_and_three_marks_for_a_rule(self):
        rows = _rows(("NARRATOR", "Rain fell."), ("NARRATOR", "**_"), ("NARRATOR", "Snow fell."))
        for line in ("---", "― ― ―", "🐉 🐉", "◆", "❤", "❤️", "★", "○", "〇〇", "〇--"):
            with self.subTest(divider=line):
                source = f"Rain fell.\n\n{line}\n\nSnow fell."
                self.assertEqual(line, pq.get_divider_reconciled_rows(source, rows)[1]["text"])
        for line in ("--", "― ―", "☎", "✓", "+++", "###", "〇", "〇-", "🐉", "♪", "♫", "“______”", "___?",
                     "\ufe0f◆", "◆ \ufe0f", "◆\\", "\\◆"):
            with self.subTest(protected=line):
                source = f"Rain fell.\n\n{line}\n\nSnow fell."
                self.assertIs(rows, pq.get_divider_reconciled_rows(source, rows))
        for cue in ("♪", "♫", "♪ ♪"):
            with self.subTest(reply=cue):
                reply = [rows[0], {"type": "NARRATOR", "text": cue}, rows[-1]]
                self.assertIs(reply, pq.get_divider_reconciled_rows("Rain fell.\n\n***\n\nSnow fell.", reply))

    def test_the_last_or_first_word_must_match_to_restore_a_divider_at_that_edge(self):
        for at_start in (True, False):
            source = "***\n\nRain fell." if at_start else "Rain fell.\n\n***"
            near = "Snow fell." if at_start else "Rain stopped."
            far = "Rain came down." if at_start else "Heavy snow fell."
            clipped = "Fell." if at_start else "Rain."
            extra = "More rain fell." if at_start else "Rain fell again."
            for reply in (near, clipped, extra, "Snow stopped."):
                rows = _rows(("NARRATOR", reply))
                with self.subTest(at_start=at_start, reply=reply):
                    self.assertIs(rows, pq.get_divider_reconciled_rows(source, rows))
            rows = _rows(("NARRATOR", far))
            saved = pq.get_divider_reconciled_rows(source, rows)
            self.assertEqual(["***", far] if at_start else [far, "***"], [row["text"] for row in saved])

    def test_a_divider_dropped_inside_one_row_comes_back_between_its_paragraphs(self):
        saved = self.run_step1("Alice walked to the door.\n\n***\n\nBob opened the window.",
                               _rows(("NARRATOR", "Alice walked to the door. Bob opened the window.")),
                               LLMGenParams(segmentation="auto"))
        self.assertEqual("Alice walked to the door.\n\n***\n\nBob opened the window.", saved[0]["text"])

    def test_a_moved_divider_is_not_doubled(self):
        first, last = _rows(("NARRATOR", "Alice walked to the door."), ("NARRATOR", "Bob opened the window."))
        for moved in ([first, last, *_rows(("NARRATOR", "***"))], [first, *_rows(("NARRATOR", "Bob opened the window.\n\n***"))]):
            saved = self.run_step1("Alice walked to the door.\n\n***\n\nBob opened the window.", moved, LLMGenParams(segmentation="auto"))
            self.assertEqual(1, sum(row["text"].count("***") for row in saved))

    def test_a_moved_inline_divider_does_not_add_a_pause(self):
        from project import group_into_chunks

        first, second, last = "Rain fell.", "Snow covered the pier.", "The wind blew through the gate."
        source = f"{first}\n\n***\n\n{second}\n\n{last}"
        for glyph in ("***", "* * *", "■"):
            for space in (" ", "\n\n"):
                reply = f"{first} {second}{space}{glyph} {last}"
                for mode in ("auto", "llm", "lexical"):
                    with self.subTest(glyph=glyph, space=space, mode=mode):
                        rows = self.run_step1(source, _rows(("NARRATOR", reply)), LLMGenParams(segmentation=mode))
                        self.assertEqual(_rows(("NARRATOR", reply)), rows)
                        chunks = group_into_chunks([{"speaker": row["type"], "text": row["text"]} for row in rows])
                        self.assertEqual([f"{first} {second}", last], [chunk["text"] for chunk in chunks])
                        self.assertGreater(chunks[0]["pause_after"], 0)
                        self.assertIsNone(chunks[1].get("pause_after"))

    def test_a_divider_moved_into_a_speech_row_does_not_add_a_pause(self):
        from project import DEFAULT_PAUSE_MS, EXPLICIT_SILENCE_MS, group_into_chunks

        source = "Rain fell.\n\n***\n\nSnow covered the pier.\n\n“Run now!”\n\nThe wind blew through the gate."
        for glyph in ("***", "* * *", "■", "◆"):
            for speech, pauses in (((f"Run now!\n\n{glyph}",), [None, EXPLICIT_SILENCE_MS, None]),
                                   ((f"{glyph}\n\nRun now!",), [EXPLICIT_SILENCE_MS, None, None]),
                                   ((f"Run now! {glyph}",), [None, EXPLICIT_SILENCE_MS, None]),
                                   (("Run now!", glyph), [None, DEFAULT_PAUSE_MS, None])):
                rows = _rows(("NARRATOR", "Rain fell. Snow covered the pier."), *(("SPOKEN", line) for line in speech),
                             ("NARRATOR", "The wind blew through the gate."))
                for mode in ("auto", "llm", "lexical"):
                    with self.subTest(speech=speech, mode=mode):
                        saved = self.run_step1(source, rows, LLMGenParams(segmentation=mode))
                        self.assertEqual(rows, saved)
                        chunks = group_into_chunks([{"speaker": row["type"], "text": row["text"]} for row in saved])
                        self.assertEqual(pauses, [chunk.get("pause_after") for chunk in chunks])

    def test_a_divider_typed_in_a_speech_row_at_its_own_place_does_not_hide_a_dropped_one(self):
        source = "Rain fell.\n\n***\n\n“Run now!”\n\nSnow fell.\n\n___\n\nThe wind blew through the gate."
        for speech in ("***\n\nRun now!", "◆ Run now!"):
            rows = _rows(("NARRATOR", "Rain fell."), ("SPOKEN", speech), ("NARRATOR", "Snow fell."),
                         ("NARRATOR", "The wind blew through the gate."))
            for mode in ("auto", "llm", "lexical"):
                with self.subTest(speech=speech, mode=mode):
                    saved = self.run_step1(source, rows, LLMGenParams(segmentation=mode))
                    self.assertEqual([*rows[:3], *_rows(("NARRATOR", "___")), rows[3]], saved)

    def test_signs_that_the_book_prints_beside_a_quotation_do_not_hide_a_dropped_divider(self):
        # The reply types all of them as the book does. Only a sign that the book does not have there moved.
        for printed, typed in (
                ("Mara stared. “…” Bob walked home.", (("NARRATOR", "Mara stared."), ("SPOKEN", "…"), ("NARRATOR", "Bob walked home."))),
                ("“?!” Mara jumped.", (("SPOKEN", "?!"), ("NARRATOR", "Mara jumped."))),
                ("「…」，「…」", (("SPOKEN", "…"), ("NARRATOR", "，"), ("SPOKEN", "…"))),
                ("「等一下」，「走吧！」", (("SPOKEN", "等一下"), ("NARRATOR", "，"), ("SPOKEN", "走吧！"))),
                ("Mara said “Run now”. Bob walked home.",
                 (("NARRATOR", "Mara said"), ("SPOKEN", "Run now"), ("NARRATOR", "."), ("NARRATOR", "Bob walked home."))),
                ("Mara said «Run now».", (("NARRATOR", "Mara said"), ("SPOKEN", "Run now"), ("NARRATOR", "."))),
                ("“Red” — “blue” — “green”",
                 (("SPOKEN", "Red"), ("NARRATOR", "—"), ("SPOKEN", "blue"), ("NARRATOR", "—"), ("SPOKEN", "green")))):
            for divider in ("***", "〇 〇 〇"):
                for mode in ("auto", "llm", "lexical"):
                    with self.subTest(printed=printed, divider=divider, mode=mode):
                        source = f"Rain fell on the pier.\n\n{divider}\n\nSnow covered the boats.\n\n{printed}"
                        rows = _rows(("NARRATOR", "Rain fell on the pier."), ("NARRATOR", "Snow covered the boats."), *typed)
                        saved = self.run_step1(source, rows, LLMGenParams(segmentation=mode))
                        self.assertEqual([rows[0], *_rows(("NARRATOR", divider)), *rows[1:]], saved)

    def test_a_divider_moved_beside_a_printed_ellipsis_still_blocks_a_second_pause(self):
        source = "Rain fell on the pier.\n\n***\n\nSnow covered the boats. “…” Bob walked home."
        rows = _rows(("NARRATOR", "Rain fell on the pier. Snow covered the boats."), ("SPOKEN", "…"),
                     ("NARRATOR", "***"), ("NARRATOR", "Bob walked home."))
        for mode in ("auto", "llm", "lexical"):
            with self.subTest(mode=mode):
                self.assertEqual(rows, self.run_step1(source, rows, LLMGenParams(segmentation=mode)))

    def test_a_moved_divider_leaves_the_other_ornament_in_place(self):
        from project import DEFAULT_PAUSE_MS, group_into_chunks

        first, second, last = "Rain fell on the pier.", "Snow covered the boats.", "The wind blew."
        for pair in ("***\n\n★", "★\n\n***"):
            source = f"{first}\n\n{pair}\n\n{second}\n\n{last}"
            kept = ("NARRATOR", f"{first} ★ {second}")
            for mode in ("auto", "llm", "lexical"):
                with self.subTest(pair=pair, mode=mode):
                    params = LLMGenParams(segmentation=mode)
                    moved = _rows(kept, ("NARRATOR", "***"), ("NARRATOR", last))
                    saved = self.run_step1(source, moved, params)
                    self.assertEqual(moved, saved)
                    chunks = group_into_chunks([{"speaker": row["type"], "text": row["text"]} for row in saved])
                    self.assertEqual([DEFAULT_PAUSE_MS, None], [chunk.get("pause_after") for chunk in chunks])

                    dropped = _rows(kept, ("NARRATOR", last))
                    expected = _rows(("NARRATOR", f"{first}\n\n{pair}\n\n{second}"), ("NARRATOR", last))
                    self.assertEqual(expected, self.run_step1(source, dropped, params))

    def test_an_inline_rewrite_does_not_add_a_pause_when_the_divider_moved(self):
        from project import DEFAULT_PAUSE_MS, group_into_chunks

        first, second, last = "The lantern went dark.", "Mara closed the window.", "The bell struck midnight."
        source = f"{first}\n\n***\n\n{second}\n\n{last}"
        for sign in ("★", "©", "---", "—"):
            rows = _rows(("NARRATOR", f"{first} {sign} {second}"), ("NARRATOR", "***"), ("NARRATOR", last))
            for mode in ("auto", "llm", "lexical"):
                with self.subTest(sign=sign, mode=mode):
                    params = LLMGenParams(segmentation=mode)
                    saved = self.run_step1(source, rows, params)
                    self.assertEqual(rows, saved)
                    chunks = group_into_chunks([{"speaker": row["type"], "text": row["text"]} for row in saved])
                    self.assertEqual([DEFAULT_PAUSE_MS, None], [chunk.get("pause_after") for chunk in chunks])
                    self.assertEqual(_rows(("NARRATOR", f"{first}\n\n***\n\n{second}"), ("NARRATOR", last)),
                                     self.run_step1(source, [rows[0], rows[-1]], params))

        # The same three stars can be inline text in a continuing clause.
        clause = "Fog covered the river\n\n***\n\nand held until dawn."
        rows = _rows(("NARRATOR", "Fog covered the river *** and held until dawn."), ("NARRATOR", "***"),
                     ("NARRATOR", last))
        self.assertEqual(rows, self.run_step1(f"{clause}\n\n{last}", rows, LLMGenParams()))

        leading = _rows(("NARRATOR", f"◆ {first} ★ {second}"), ("NARRATOR", last))
        expected = _rows(("NARRATOR", f"◆ {first}\n\n***\n\n{second}"), ("NARRATOR", last))
        self.assertEqual(expected, self.run_step1(source, leading, LLMGenParams()))

        prior = "John had already crossed the bridge."
        leading = _rows(("NARRATOR", "…"), ("NARRATOR", f"{first} ★ {second}"), ("NARRATOR", last))
        for mode in ("auto", "llm", "lexical"):
            with self.subTest(mode=mode, previous_chunk=True):
                params = LLMGenParams(segmentation=mode)
                _, analysis = pq.iter_chunk_quote_analyses(
                    [prior, source], auto_quote_roles=worker.get_segment_auto_quote_policy(params), style="")
                saved = worker.segment_chunk(
                    get_client(leading), "stub", source, params, max_retries=0, quote_analysis=analysis)
                self.assertEqual(leading, saved)
                chunks = group_into_chunks([
                    {"speaker": row["type"], "text": row["text"]}
                    for row in [*_rows(("NARRATOR", prior)), *saved]
                ])
                self.assertEqual([DEFAULT_PAUSE_MS, None], [chunk.get("pause_after") for chunk in chunks])

    def test_a_moved_divider_preserves_the_rest_of_a_run_in_a_long_chunk(self):
        first, second = "Rain fell on the pier.", "Snow covered the boats."
        last = " ".join(f"The watchman copied line {n} before the bell rang." for n in range(1, 13))
        for moved, kept in (("***", ("___",)), ("***", ("◆", "___")), ("***", ("___", "◆")),
                            ("***", ("⁂", "〇 〇 〇")), ("___", ("◆",))):
            source = "\n\n".join((first, moved, *kept, second, last))
            rows = _rows(("NARRATOR", first), *(("NARRATOR", sign) for sign in kept), ("NARRATOR", second),
                         ("NARRATOR", moved), ("NARRATOR", last))
            for mode in ("auto", "llm", "lexical"):
                with self.subTest(moved=moved, kept=kept, mode=mode):
                    self.assertEqual(rows, self.run_step1(source, rows, LLMGenParams(segmentation=mode)))

    def test_a_moved_numeral_divider_is_saved_once(self):
        first, second = "雨が港に降った。", "波が桟橋を洗った。"
        closing = "風が港の門を揺らしている。灯台の明かりが水面に映った。見張りは船が着くまで寒い埠頭で待っていた。"
        divider = "〇 〇 〇"
        source = "\n\n".join((first, divider, second, closing))
        moved = _rows(("NARRATOR", first), ("NARRATOR", second), ("NARRATOR", divider),
                      ("NARRATOR", closing))
        dropped = _rows(("NARRATOR", first), ("NARRATOR", second), ("NARRATOR", closing))
        restored = [dropped[0], moved[2], *dropped[1:]]
        for mode in ("auto", "llm", "lexical"):
            with self.subTest(mode=mode):
                params = LLMGenParams(segmentation=mode)
                self.assertEqual(moved, self.run_step1(source, moved, params))
                self.assertEqual(restored, self.run_step1(source, dropped, params))

    def test_a_numeral_replaced_at_another_divider_can_return_to_its_own_gap(self):
        first, second, last = "Rain fell on the pier.", "Snow covered the boats.", "The wind blew."
        zeros = "〇 〇 〇"
        for left, right in ((zeros, "***"), ("***", zeros)):
            lines = (first, left, second, right, last)
            source = "\n\n".join(lines)
            expected = _rows(*(("NARRATOR", line) for line in lines))
            for typed in ((), ("★",)):
                before, after = (typed, (zeros,)) if left == zeros else ((zeros,), typed)
                reply = _rows(*(("NARRATOR", line) for line in (first, *before, second, *after, last)))
                with self.subTest(left=left, typed=typed):
                    self.assertEqual(expected, self.run_step1(source, reply, LLMGenParams()))

    def test_a_matching_sign_only_counts_in_its_own_run(self):
        first, second, third, last = "The sun went down.", "Evening came.", "The stars rose.", "The wind blew."
        source = "\n\n".join((first, "***", "___", "◆", second, third, "___", last))
        rows = _rows(("NARRATOR", first), ("NARRATOR", "___"), ("NARRATOR", "◆"), ("NARRATOR", second),
                     ("NARRATOR", "***"), ("NARRATOR", third), ("NARRATOR", "**_"), ("NARRATOR", last))
        expected = [*rows[:-2], *_rows(("NARRATOR", "___")), rows[-1]]
        self.assertEqual(expected, pq.get_divider_reconciled_rows(source, rows))
        self.assertEqual(expected, self.run_step1(source, rows, LLMGenParams()))

        changed = [*_rows(("NARRATOR", "The moon went down.")), *rows[1:]]
        self.assertIs(changed, pq.get_divider_reconciled_rows(source, changed))
        self.assertFalse(self.run_step1(source, changed, LLMGenParams()))

    def test_a_moved_pause_still_allows_an_independent_divider_rewrite(self):
        for printed, typed in (("___", "**_"), ("---", "◆")):
            with self.subTest(printed=printed, typed=typed):
                source = f"Rain fell.\n\n***\n\nSnow fell.\n\nThe pier froze.\n\n{printed}\n\nBen left."
                rows = _rows(("NARRATOR", "Rain fell. Snow fell."), ("NARRATOR", "***"),
                             ("NARRATOR", "The pier froze."), ("NARRATOR", typed), ("NARRATOR", "Ben left."))
                expected = [*rows[:3], *_rows(("NARRATOR", printed)), rows[-1]]
                self.assertEqual(expected, self.run_step1(source, rows, LLMGenParams()))

    def test_a_retyped_ideographic_zero_divider_still_occupies_its_gap(self):
        source = "Rain fell.\n\n〇 〇 〇\n\n“Run now!”\n\nSnow fell.\n\n___\n\nBen left."
        rows = _rows(("NARRATOR", "Rain fell."), ("SPOKEN", "◆ Run now!"),
                     ("NARRATOR", "Snow fell."), ("NARRATOR", "Ben left."))
        expected = [*rows[:3], *_rows(("NARRATOR", "___")), rows[-1]]
        self.assertEqual(expected, pq.get_divider_reconciled_rows(source, rows))

    def test_a_partial_run_can_repair_tokens_without_adding_a_second_pause(self):
        source = "Rain fell.\n\n___\n\n★\n\nSnow fell.\n\nBen left."
        tail = _rows(("NARRATOR", "***"), ("NARRATOR", "Ben left."))
        inline = _rows(("NARRATOR", "Rain fell. ★ Snow fell.")) + tail
        self.assertIs(inline, pq.get_divider_reconciled_rows(source, inline))

        separate = _rows(("NARRATOR", "Rain fell."), ("NARRATOR", "**_"), ("NARRATOR", "Snow fell.")) + tail
        expected = [separate[0], *_rows(("NARRATOR", "___")), *separate[2:]]
        self.assertEqual(expected, pq.get_divider_reconciled_rows(source, separate))

        # A leading sign has no words to pause after. Only the restored break pauses.
        leading = _rows(("NARRATOR", "◆ Rain fell. ★ Snow fell."), ("NARRATOR", "Ben left."))
        expected = _rows(("NARRATOR", "◆ Rain fell.\n\n___\n\nSnow fell."), ("NARRATOR", "Ben left."))
        self.assertEqual(expected, pq.get_divider_reconciled_rows(source, leading))

        # A printed number remains text. Restoring it leaves the displaced pause alone.
        expected = _rows(("NARRATOR", "Rain fell.\n\n〇 〇 〇\n\nSnow fell.")) + tail
        self.assertEqual(expected, pq.get_divider_reconciled_rows(source.replace("___", "〇 〇 〇"), inline))

        # Both signs already pause. With no word change, keep the reply's spelling.
        rows = _rows(("NARRATOR", "Rain fell. ◆ Snow fell.")) + tail
        self.assertIs(rows, pq.get_divider_reconciled_rows(source.replace("___\n\n★", "***\n\n◆"), rows))

    def test_a_printed_inline_pause_does_not_hide_a_dropped_divider(self):
        first, second, last = "Rain fell.", "Snow covered the pier.", "The wind blew through the gate."
        for printed, typed in ((f"{second} ■ {last}", f"{second} ■ {last}"),
                               (f"{second} *** {last}", f"{second} ■ {last}"),
                               (f"{second}\n\n👍🏻\n\n{last}", f"{second} 👍🏻 {last}")):
            with self.subTest(printed=printed):
                source = f"{first}\n\n***\n\n{printed}"
                reply = _rows(("NARRATOR", f"{first} {typed}"))
                expected = _rows(("NARRATOR", f"{first}\n\n***\n\n{typed}"))
                self.assertEqual(expected, self.run_step1(source, reply, LLMGenParams()))

    def test_a_moved_standalone_speech_break_does_not_add_a_pause(self):
        from project import DEFAULT_PAUSE_MS, EXPLICIT_SILENCE_MS, group_into_chunks

        first, second, last = "The keeper waited.", "Rain covered the pier.", "The wind shook the windows."
        source = f"{first}\n\n***\n\n{second}\n\n{last}"
        for glyph in ("* * *.", "👍🏻 👍🏻 👍🏻", "👍🏻", "…"):
            # An ellipsis pauses on a row of its own, but is ordinary punctuation inside prose.
            variants = [(f"{first} {second}", glyph, last)]
            if glyph != "…":
                variants.append((f"{first}\n\n{second}\n\n{glyph}\n\n{last}",))
            for typed_rows in variants:
                reply = _rows(*(("NARRATOR", text) for text in typed_rows))
                for mode in ("auto", "llm", "lexical"):
                    with self.subTest(glyph=glyph, rows=len(reply), mode=mode):
                        saved = self.run_step1(source, reply, LLMGenParams(segmentation=mode))
                        self.assertEqual(reply, saved)
                        chunks = group_into_chunks([{"speaker": row["type"], "text": row["text"]} for row in saved])
                        self.assertEqual([f"{first} {second}", last], [chunk["text"] for chunk in chunks])
                        expected = EXPLICIT_SILENCE_MS if len(reply) == 1 else DEFAULT_PAUSE_MS
                        self.assertEqual([expected, None], [chunk.get("pause_after") for chunk in chunks])

    def test_a_wordless_wrap_does_not_count_as_a_separate_row(self):
        from project import DEFAULT_PAUSE_MS, group_into_chunks

        first, second, last = "The keeper waited.", "Rain covered the pier.", "The wind shook the windows."
        for glyph in ("…", ".", "©", "，"):
            source = f"{first}\n\n***\n\n{second}\n{glyph}\n{last}"
            reply = _rows(("NARRATOR", f"{first} {second}"), ("NARRATOR", "…"), ("NARRATOR", last))
            for mode in ("auto", "llm", "lexical"):
                with self.subTest(printed=glyph, mode=mode):
                    saved = self.run_step1(source, reply, LLMGenParams(segmentation=mode))
                    self.assertEqual(reply, saved)
                    chunks = group_into_chunks([{"speaker": row["type"], "text": row["text"]} for row in saved])
                    self.assertEqual([DEFAULT_PAUSE_MS, None], [chunk.get("pause_after") for chunk in chunks])

        source = f"{first}\n\n***\n\n“Keep watch!\n…\nI'll raise the alarm.”\n\n{last}"
        rows = _rows(("NARRATOR", first), ("SPOKEN", "Keep watch!"), ("SPOKEN", "…"),
                     ("SPOKEN", "I'll raise the alarm."), ("NARRATOR", last))
        self.assertEqual(rows, self.run_step1(source, rows, LLMGenParams()))

        for separator in ("\n\n", "\r\n \r\n", "\u2029"):
            with self.subTest(paragraph=separator):
                source = f"{first}\n\n***\n\n{second}{separator}…{separator}{last}"
                rows = _rows(("NARRATOR", first), ("NARRATOR", second), ("NARRATOR", "…"), ("NARRATOR", last))
                expected = [rows[0], *_rows(("NARRATOR", "***")), *rows[1:]]
                self.assertEqual(expected, pq.get_divider_reconciled_rows(source, rows))

    def test_a_pause_only_guards_its_own_gap_between_words(self):
        first, second, last = "The keeper waited.", "Rain covered the pier.", "The wind shook the windows."
        source = f"{first}\n\n***\n\n{second}\n\n* * *.\n\n{last}"
        reply = _rows(("NARRATOR", f"{first} {second}\n\n👍🏻\n\n{last}"))
        expected = _rows(("NARRATOR", f"{first}\n\n***\n\n{second}\n\n👍🏻\n\n{last}"))
        self.assertEqual(expected, self.run_step1(source, reply, LLMGenParams()))

        source = f"{first}\n\n***\n\n{second}\n\n{last}"
        reply = _rows(("NARRATOR", f"* * *.\n\n{first} {second} {last}"))
        expected = _rows(("NARRATOR", f"* * *.\n\n{first}\n\n***\n\n{second} {last}"))
        self.assertEqual(expected, self.run_step1(source, reply, LLMGenParams()))

        reply = _rows(("NARRATOR", f"{first} {second}\n\n…\n\n{last}"))
        expected = _rows(("NARRATOR", f"{first}\n\n***\n\n{second}\n\n…\n\n{last}"))
        self.assertEqual(expected, self.run_step1(source, reply, LLMGenParams()))

    def test_later_pauses_keep_their_word_positions_across_lines_and_sign_runs(self):
        first, second, third, last = "Rain fell.", "Snow covered the pier.", "Ben went home.", "The wind blew."
        for printed, typed in ((f"{second} ■ {third} ■ {last}", f"{second} ■ {third} ■ {last}"),
                               (f"{second} ■ {third}", f"{second} ◇ ◇ ◇ {third}"),
                               (f"{second}\n\n{third}\n\n* * *.\n\n{last}", f"{second} {third} ◆ {last}")):
            with self.subTest(printed=printed, typed=typed):
                source = f"{first}\n\n***\n\n{printed}"
                rows = _rows(("NARRATOR", f"{first} {typed}"))
                expected = _rows(("NARRATOR", f"{first}\n\n***\n\n{typed}"))
                self.assertEqual(expected, self.run_step1(source, rows, LLMGenParams()))

        source = f"{first}\n\n***\n\n{second} ◆ {third} ◆ {last}"
        rows = _rows(("NARRATOR", f"{first} {second} ◆ {third}"), ("NARRATOR", f"◆ {last}"))
        expected = _rows(("NARRATOR", f"{first}\n\n***\n\n{second} ◆ {third}"), ("NARRATOR", f"◆ {last}"))
        self.assertEqual(expected, self.run_step1(source, rows, LLMGenParams()))

    def test_a_sign_inside_the_books_quotes_keeps_its_pause_when_the_quotes_come_off(self):
        for printed, speech in (("◆ Run now!", "◆ Run now!"), ("Run now! ◆", "Run now! ◆"),
                                ("◆ Run now!", "■ Run now!")):
            with self.subTest(printed=printed, speech=speech):
                source = f"Rain fell.\n\n***\n\nSnow covered the pier.\n\n“{printed}”\n\nBen went home."
                rows = _rows(("NARRATOR", "Rain fell. Snow covered the pier."), ("SPOKEN", speech),
                             ("NARRATOR", "Ben went home."))
                expected = _rows(("NARRATOR", "Rain fell.\n\n***\n\nSnow covered the pier."))
                self.assertEqual([*expected, *rows[1:]], self.run_step1(source, rows, LLMGenParams()))

    def test_a_repaired_gap_with_a_literal_on_its_own_row_leaves_the_next_repair_available(self):
        source = "Rain fell.\n\n***\n\n© Snow covered the pier.\n\n___\n\nBen went home."
        rows = _rows(("NARRATOR", "Rain fell."), ("NARRATOR", "**_"), ("NARRATOR", "©"),
                     ("NARRATOR", "Snow covered the pier."), ("NARRATOR", "Ben went home."))
        saved = self.run_step1(source, rows, LLMGenParams())
        self.assertEqual(["Rain fell.", "***", "©", "Snow covered the pier.", "___", "Ben went home."],
                         [row["text"] for row in saved])

    def test_a_pause_next_to_changed_words_cannot_claim_a_printed_pause_by_number_alone(self):
        source = "Rain fell.\n\n***\n\nSnow covered the pier. ■ Ben went home."
        rows = _rows(("NARRATOR", "Rain fell. Snow covered the pier. ■ The wind blew."))
        self.assertIs(rows, pq.get_divider_reconciled_rows(source, rows))
        self.assertFalse(pq.validate_segment_quality(source, rows)["passed"])

    def test_joined_literal_lines_do_not_hide_a_second_consecutive_divider(self):
        source = "Rain fell.\n\n■\n\n■\n\nSnow fell.\n\n“Come in!”\n\n+\n\n+\n\n+"
        rows = _rows(("NARRATOR", "Rain fell. ■■ Snow fell."), ("SPOKEN", "Come in!"), ("NARRATOR", "+\n+ +"))
        saved = self.run_step1(source, rows, LLMGenParams(segmentation="llm"))
        self.assertEqual([{"type": "NARRATOR", "text": "Rain fell.\n\n■\n\n■\n\nSnow fell."}, *rows[1:]], saved)
        self.assertEqual(saved, pq.get_divider_reconciled_rows(source, saved))

    def test_an_extra_copy_cannot_claim_the_same_printed_sign(self):
        source = "Rain fell.\n\n***\n\nSnow fell.\n\n©\n\nThe wind blew."
        rows = _rows(("NARRATOR", "©"), ("NARRATOR", "Rain fell. Snow fell."),
                     ("NARRATOR", "©"), ("NARRATOR", "The wind blew."))
        self.assertIs(rows, pq.get_divider_reconciled_rows(source, rows))

    def check_modes(self, source, reply, expected, pauses=None):
        """Every mode saves `expected`, and a second reading keeps it. The pauses are `pauses`, or those of the reply."""
        for mode in ("auto", "llm", "lexical"):
            with self.subTest(source=source, reply=[row["text"] for row in reply], mode=mode):
                saved = self.run_step1(source, reply, LLMGenParams(segmentation=mode))
                self.assertEqual(expected, saved)
                self.assertEqual(expected, pq.get_divider_reconciled_rows(source, saved))
                self.assertEqual(pauses or _get_pauses(reply), _get_pauses(saved))

    def test_a_dropped_text_divider_returns_in_front_of_the_ornament_that_the_reply_kept(self):
        first, second, last, _ = _LINES
        for dropped in ("〇 〇 〇", "___"):
            for kept in ("◆", "***"):
                for moved in ("***", "…"):
                    self.check_modes("\n\n".join((first, dropped, kept, second, last)),
                                     _narrate(first, kept, second, moved, last),
                                     _narrate(first, dropped, kept, second, moved, last))

    def test_a_kept_ornament_keeps_its_place_in_each_layout_of_the_reply(self):
        first, second, last, _ = _LINES
        for run, typed, saved in (
                (("〇 〇 〇", "◆"), (f"{first}\n\n◆\n\n{second}",), (f"{first}\n\n〇 〇 〇\n\n◆\n\n{second}",)),
                (("〇 〇 〇", "◆"), (f"{first} ◆ {second}",), (f"{first}\n\n〇 〇 〇\n\n◆\n\n{second}",)),
                # The voice pauses at a respelled ornament too, but not at the numeral in front of it.
                (("〇 〇 〇", "◆"), (first, "***", second), (first, "〇 〇 〇", "◆", second)),
                (("〇 〇 〇", "◆"), (first, "—", second), (first, "〇 〇 〇", "◆", second)),
                (("〇 〇 〇", "◆", "***"), (first, "***", "◆", second), (first, "〇 〇 〇", "◆", "***", second)),
                (("***", "〇 〇 〇", "⁂", "◆"), (first, "⁂", "◆", second), (first, "〇 〇 〇", "⁂", "◆", second)),
                (("〇 〇 〇", "___", "◆"), (first, "◆", second), (first, "〇 〇 〇", "___", "◆", second)),
                (("___", "◆", "◆"), (first, "◆", "◆", second), (first, "___", "◆", "◆", second)),
                (("◆", "___", "[◆]"), (first, "◆ [◆]", second), (first, "◆\n\n___\n\n[◆]", second)),
                # Each typed sign stands for the same sign of the book, if the signs behind it still find a place.
                (("〇 〇 〇", "◆", "___", "■"), (first, "■", second), (first, "〇 〇 〇", "___", "■", second)),
                (("〇 〇 〇", "⁂", "___", "◆", "■"), (first, "◆", "■", second), (first, "〇 〇 〇", "___", "◆", "■", second)),
                (("〇 〇 〇", "___", "◆", "***"), (first, "***", "◆", second), (first, "〇 〇 〇", "___", "◆", second)),
                # The moved pause stands for the dropped `⁂`, so that one stays out.
                (("___", "⁂", "* * *"), (first, "***", second), (first, "___", "***", second)),
                (("〇 〇 〇", "⁂", "◆"), (first, "◆", second), (first, "〇 〇 〇", "◆", second)),
                # A complete run also gets its lines of literal signs back.
                (("©", "©", "___", "◆"), (first, "© ©", "◆", second), (first, "©\n\n©", "___", "◆", second)),
        ):
            source = "\n\n".join((first, *run, second, last))
            self.check_modes(source, _narrate(*typed, "***", last), _narrate(*saved, "***", last))

    def test_a_kept_ornament_keeps_its_place_at_the_edge_of_a_chunk(self):
        first, second, last, _ = _LINES
        self.check_modes("\n\n".join((first, second, "〇 〇 〇", "◆")), _narrate(first, "***", second, "◆"),
                         _narrate(first, "***", second, "〇 〇 〇", "◆"))
        self.check_modes("\n\n".join((first, second, "[◆]", "◆")), _narrate(first, "***", f"{second} [◆] ◆"),
                         _narrate(first, "***", f"{second}\n\n[◆]\n\n◆"))
        self.check_modes("\n\n".join(("Stop!", "〇 〇 〇", "◆", second, last)),
                         _narrate("Stop!", "◆", second, "***", last), _narrate("Stop!", "〇 〇 〇", "◆", second, "***", last))
        later = {"chunk_quote_context": {"previous_tail": "He waited."}}
        for run, typed, saved in ((("〇 〇 〇", "◆"), "◆", ("〇 〇 〇", "◆")),
                                  (("〇 〇 〇", "[◆]"), "〇 〇 〇 [◆]", ("〇 〇 〇 [◆]",))):
            with self.subTest(run=run):
                self.assertEqual(_narrate(*saved, first, "***", second), pq.get_divider_reconciled_rows(
                    "\n\n".join((*run, first, second)), _narrate(typed, first, "***", second), later))
        # No voice stands in front of the first sign of a book, so there the run is written as printed.
        for typed, saved in ((("[◆] ■", first), ("[◆]\n\n■", first)), ((f"[◆] ■ {first}",), (f"[◆]\n\n■\n\n{first}",))):
            self.check_modes("\n\n".join(("[◆]", "■", first, second)), _narrate(*typed, "***", second),
                             _narrate(*saved, "***", second))

    def test_a_run_that_lost_only_ornaments_stays_as_typed_beside_a_moved_pause(self):
        first, second, last, _ = _LINES
        for run, typed in ((("***", "〇 〇 〇", "⁂", "[◆]"), ("***", "〇 〇 〇 [◆]")),
                           (("◆", "[***]", "[◆]"), ("◆ [◆]",)), (("©", "©", "⁂", "◆"), ("© ©", "◆"))):
            reply = _narrate(first, *typed, second, "***", last)
            self.check_modes("\n\n".join((first, *run, second, last)), reply, reply)
        # An extra sign beside a printed divider can stand for the dropped one as well.
        reply = _narrate(first, "***", "■", second, last)
        self.check_modes("\n\n".join((first, "***", second, "◆", last)), reply, reply)

    def test_a_numeral_between_two_kept_ornaments_gives_both_pauses_of_the_book(self):
        first, second, last, _ = _LINES
        for kept in ("◆", "[◆]"):  # The numeral is text, so the two ornaments no longer share one pause.
            self.check_modes("\n\n".join((first, "***", "〇 〇 〇", kept, second, last)),
                             _narrate(first, "***", kept, second, "***", last),
                             _narrate(first, "***", "〇 〇 〇", kept, second, "***", last),
                             pauses=[(5, 500), (5, 500), (9, 500)])
        self.check_modes("\n\n".join((first, "◆", "〇 〇 〇", "***", second, last)),
                         _narrate(first, "◆", "■", second, "***", last),
                         _narrate(first, "◆", "〇 〇 〇", "***", second, "***", last),
                         pauses=[(5, 500), (5, 500), (9, 500)])
        # A reply can type the whole run inside one row. The numeral still goes between the two signs.
        self.check_modes("\n\n".join((first, "***", "〇 〇 〇", "◆", second, last)),
                         _narrate(f"{first}\n\n***\n\n◆\n\n{second}", "***", last),
                         _narrate(f"{first}\n\n***\n\n〇 〇 〇\n\n◆\n\n{second}", "***", last),
                         pauses=[(5, 1000), (5, 1000), (9, 500)])

    def test_an_ellipsis_typed_for_the_numeral_stays_and_adds_a_pause(self):
        first, second, last, _ = _LINES
        for moved in ((), ("***",)):  # Only a divider can be replaced. The numeral parts `…` and `◆`, so both pause.
            self.check_modes("\n\n".join((first, "〇 〇 〇", "◆", second, last)),
                             _narrate(first, "…", "◆", second, *moved, last),
                             _narrate(first, "…", "〇 〇 〇", "◆", second, *moved, last),
                             pauses=[(5, 500), (5, 500), *((9, 500) for _ in moved)])

    def test_a_silent_ornament_gives_its_place_to_the_dropped_numeral(self):
        first, second, last, _ = _LINES  # The voice skips `[◆]` in this sentence, so the pauses stay the same.
        self.check_modes("\n\n".join((first, "〇 〇 〇", "[◆]", second, last)),
                         _narrate(f"{first} [◆]", second, "***", last),
                         _narrate(f"{first}\n\n〇 〇 〇", second, "***", last))
        # An ornament cannot stand for two numerals. It gives its place to the first one, and Step 1 refuses the reply.
        self.assertEqual(_narrate(first, "〇 〇 〇", second, "***", last), pq.get_divider_reconciled_rows(
            "\n\n".join((first, "〇 〇 〇", "〇 〇 〇", second, last)), _narrate(first, "◆", second, "***", last)))

    def test_a_run_beside_a_moved_blank_gets_only_the_signs_that_the_book_has(self):
        first, second, last, _ = _LINES
        source = "\n\n".join((first, "___", "◆", "___", second, last))
        for typed, saved in ((("◆",), ("___", "◆")), (("◆", "—"), ("___", "◆", "___"))):
            with self.subTest(typed=typed):
                self.assertEqual(_narrate(first, *saved, second, "___", last), pq.get_divider_reconciled_rows(
                    source, _narrate(first, *typed, second, "___", last)))
        self.assertEqual(_narrate(first, "___", "◆", "—", second, "___", last), pq.get_divider_reconciled_rows(
            "\n\n".join((first, "___", "⁂", "◆", "___", second, last)), _narrate(first, "◆", "—", second, "___", last)))
        # The typed `***` stands for one of the two, and the other one moved.
        self.assertEqual(_narrate(first, "___", second, "___", last), pq.get_divider_reconciled_rows(
            "\n\n".join((first, "___", "___", second, last)), _narrate(first, "***", second, "___", last)))
        for source, reply in (((first, "___", "◆", second, last), (first, "◆", second, "___", last)),  # It moved.
                              # `___` counts as a word, so it stays. Step 1 refuses this reply without the numeral.
                              ((first, "◆", "〇 〇 〇", "___", second, last), (first, "◆", "___", second, "***", last)),
                              # The reply has one sign too many, or a second numeral.
                              ((first, "⁂", second), (first, "⁂", "—", second)),
                              ((first, "⁂", "〇 〇 〇", "___", second), ("〇 〇 〇", first, "〇 〇 〇", "***", second))):
            with self.subTest(source=source):
                reply = _narrate(*reply)
                self.assertIs(reply, pq.get_divider_reconciled_rows("\n\n".join(source), reply))

    def test_dividers_on_one_line_add_no_pause_beside_a_moved_one(self):
        first, second, last, _ = _LINES
        for run in (("〇 〇 〇", "[◆]"), ("[◆]", "〇 〇 〇")):
            source, line = "\n\n".join((first, *run, second, last)), " ".join(run)
            for typed, saved in (((f"{first} {line}", second), (f"{first}\n\n{line}", second)),
                                 ((f"{first} {line} {second}",), (f"{first}\n\n{line}\n\n{second}",)),
                                 ((first, f"{line} {second}"), (first, f"{line}\n\n{second}")),
                                 ((first, line, second), (first, line, second))):
                for moved in ("***", "…"):
                    reply = _narrate(*typed, moved, last)
                    self.assertEqual(1, len(_get_pauses(reply)))
                    self.check_modes(source, reply, _narrate(*saved, moved, last))
        # The moved `***` can stand in the same row. It is no pause of the line in front of it or behind it.
        for source, typed, saved in (((first, "〇 〇 〇", "[◆]", second, last), f"{first} 〇 〇 〇 [◆] {second} *** {last}",
                                      f"{first}\n\n〇 〇 〇 [◆]\n\n{second} *** {last}"),
                                     ((first, second, "〇 〇 〇", "[◆]", last), f"{first} *** {second} 〇 〇 〇 [◆] {last}",
                                      f"{first} *** {second}\n\n〇 〇 〇 [◆]\n\n{last}"),
                                     (("Stop!", "〇 〇 〇", "[◆]", second, last), f"Stop! 〇 〇 〇 [◆] {second} *** {last}",
                                      f"Stop!\n\n〇 〇 〇 [◆]\n\n{second} *** {last}"),
                                     # `◆ [***]` makes a pause of its own, the second one of its line.
                                     ((first, second, "◆", "[***]", last), f"{first} *** {second} ◆ [***] {last}",
                                      f"{first} *** {second}\n\n◆\n\n[***]\n\n{last}")):
            self.check_modes("\n\n".join(source), _narrate(typed), _narrate(saved))
        for run, typed, saved in (
                (("...", "〇 〇 〇", "[◆]"), (f"{first} ... 〇 〇 〇 [◆]",), (f"{first}\n\n...\n\n〇 〇 〇 [◆]",)),
                (("***", "〇 〇 〇", "[◆]"), (first, "***", "〇 〇 〇 [◆]"), (first, "***", "〇 〇 〇 [◆]")),
                (("***", "〇 〇 〇", "[◆]"), (first, "■", "〇〇〇 [◆]"), (first, "***", "〇 〇 〇 [◆]")),
                (("〇 〇 〇", "[◆]", "***"), (first, "〇 〇 〇 [◆]", "***"), (first, "〇 〇 〇 [◆]", "***")),
                # The line gets the words and the order of the book.
                (("〇 〇 〇", "[◆]"), (f"{first} — [◆]",), (f"{first}\n\n〇 〇 〇 [◆]",)),
                (("[◆]", "〇 〇 〇"), (f"{first} 〇 〇 〇 [◆]",), (f"{first}\n\n[◆] 〇 〇 〇",)),
                # `〇 〇 〇 ◆` makes a pause on one line too, so the typed signs stay.
                (("〇 〇 〇", "◆"), (f"{first} 〇 〇 〇 [◆]",), (f"{first} 〇 〇 〇 [◆]",)),
                (("〇 〇 〇", "◆", "***"), (f"{first} 〇 〇 〇 [◆]", "—"), (f"{first} 〇 〇 〇 [◆]", "***")),
                # A line that has its own pause keeps it.
                (("〇 〇 〇", "[◆]", "〇 〇 〇"), (f"{first} 〇 〇 〇 [◆] ***",), (f"{first}\n\n〇 〇 〇\n\n[◆]\n\n〇 〇 〇",)),
        ):
            self.check_modes("\n\n".join((first, *run, second, last)), _narrate(*typed, second, "***", last),
                             _narrate(*saved, second, "***", last))
        # A single sign gets its own line where the voice already pauses.
        self.check_modes("\n\n".join((first, "[***]", "___", second, last)),
                         _narrate(f"{first} [***]", "___", second, "***", last),
                         _narrate(f"{first}\n\n[***]", "___", second, "***", last), pauses=[(5, 1000), (9, 500)])
        # A single silent sign stays silent, also behind a paragraph of one word.
        reply = _narrate("Stop! [***]", second, "◆", last)
        self.check_modes("\n\n".join(("Stop!", "[***]", second, last)), reply, reply)

    def test_a_pause_that_moved_out_of_one_run_does_not_silence_another(self):
        first, second, third, last = _LINES
        for run in (("〇 〇 〇", "[◆]"), ("[◆]", "〇 〇 〇")):
            source, line, lines = "\n\n".join((first, *run, second, "***", third, last)), " ".join(run), "\n\n".join(run)
            for typed, saved in (((f"{first} {line}",), (f"{first}\n\n{lines}",)), ((first, line), (first, lines))):
                self.check_modes(source, _narrate(*typed, second, third, "***", last),
                                 _narrate(*saved, second, third, "***", last), pauses=[(5, 1000), (15, 500)])
                # The lost `***` explains only one of two moved pauses. The other one can stand for the typed line.
                self.check_modes(source, _narrate(*typed, second, third, "***", "Bob", "◆", "walked home."),
                                 _narrate(*(text.replace(lines, line) for text in saved), second, third, "***",
                                          "Bob", "◆", "walked home."))
        # The first run lost its pause, the second one lost only its numeral, and the third one is complete.
        self.check_modes("\n\n".join((first, "***", second, "〇 〇 〇", "◆", third, "〇 〇 〇", "[◆]", last)),
                         _narrate(first, second, "◆", f"{third} 〇 〇 〇 [◆]", "Bob", "***", "walked home."),
                         _narrate(first, second, "〇 〇 〇", "◆", f"{third}\n\n〇 〇 〇\n\n[◆]", "Bob", "***", "walked home."),
                         pauses=[(9, 500), (15, 1000), (16, 500)])
        # The book prints the first of these two pauses. The other one can be the pause of the typed line, which gets none.
        self.check_modes("\n\n".join((first, "〇 〇 〇", "[◆]", second, "***", third, last)),
                         _narrate(f"{first} 〇 〇 〇 [◆]", second, "***", "***", third, "***", last),
                         _narrate(f"{first}\n\n〇 〇 〇 [◆]", second, "***", "***", third, "***", last))

    def test_a_line_of_dividers_gets_a_pause_only_while_the_reply_has_fewer_than_the_book(self):
        first, second, third, last = _LINES
        run, line, lines = ("〇 〇 〇", "[◆]"), "〇 〇 〇 [◆]", "〇 〇 〇\n\n[◆]"
        moved, moved_twice = (third, "***", last), (third, "***", "Bob", "◆", "walked home.")
        for source, typed, saved, pauses in (
                # The other pause of the book moved, or its sign stands inside a row where the voice skips it.
                ((first, *run, second, "…", third, last), (f"{first} {line}", second, third, "…", last),
                 (f"{first}\n\n{lines}", second, third, "…", last), [(5, 1000), (15, 500)]),
                ((first, *run, second, "…", third, last), (f"{first} {line}", f"{second} … {third}", "***", last),
                 (f"{first}\n\n{lines}", f"{second} … {third}", "***", last), [(5, 1000), (15, 500)]),
                ((first, *run, second, "[◆]", third, last), (f"{first} {line}", f"{second} [◆]", *moved),
                 (f"{first}\n\n{lines}", f"{second} [◆]", *moved), [(5, 1000), (15, 500)]),
                ((first, "[◆]", second, *run, third, last), (f"{first} [◆]", f"{second} {line}", *moved),
                 (f"{first} [◆]", f"{second}\n\n{lines}", *moved), [(9, 1000), (15, 500)]),
                # A dash on a line of its own makes a pause only where it fills the row.
                ((first, *run, second, "◆", "[◆]", third, last), (f"{first} {line}", f"{second}\n\n—", *moved),
                 (f"{first}\n\n{lines}", f"{second}\n\n—", *moved), [(5, 1000), (15, 500)]),
                ((first, *run, second, "◆", "[◆]", third, last), (f"{first} {line}", second, "—", *moved),
                 (f"{first}\n\n{line}", second, "—", *moved), [(9, 500), (15, 500)]),
                # Of two such lines, the one that is nearer to the moved pause stays on one line.
                ((first, *run, second, *run, third, last), (f"{first} {line}", f"{second} {line}", *moved),
                 (f"{first}\n\n{lines}", f"{second}\n\n{line}", *moved), [(5, 1000), (15, 500)]),
                ((first, *run, second, *run, third, last), (f"{first} {line}", f"{second} {line}", *moved_twice),
                 (f"{first}\n\n{line}", f"{second}\n\n{line}", *moved_twice), [(15, 500), (16, 500)]),
                # Both lines can have a pause if the book has a third one that the reply lost.
                ((first, *run, second, *run, third, "***", last),
                 (f"{first} {line}", f"{second} {line}", third, "Bob", "***", "walked home."),
                 (f"{first}\n\n{lines}", f"{second}\n\n{lines}", third, "Bob", "***", "walked home."),
                 [(5, 1000), (9, 1000), (16, 500)]),
                # A pause can stand behind the first word of the book.
                (("Stop!", second, *run, third), ("Stop!", "***", f"{second} {line}", third),
                 ("Stop!", "***", f"{second}\n\n{line}", third), [(1, 500)]),
                (("Stop!", "***", second, *run, third, last), ("Stop!", f"{second} {line}", *moved),
                 ("Stop!", f"{second}\n\n{lines}", *moved), [(5, 1000), (11, 500)]),
                # No voice stands in front of the first divider of a book, so it had no pause to lose.
                (("***", first, *run, second, third), (first, line, second, "***", third),
                 (first, line, second, "***", third), [(9, 500)]),
                ((first, second, *run, third, "***", last), ("***", first, "***", f"{second} {line}", third, last),
                 ("***", first, "***", f"{second}\n\n{lines}", third, last), [(5, 500), (9, 1000)]),
                ((*run, first, *run, second, "***", third, last), (f"{line} {first}", f"{line} {second}", *moved),
                 (f"{lines}\n\n{first}", f"{lines}\n\n{second}", *moved), [(0, 1000), (5, 1000), (15, 500)]),
                # `〇 〇 〇 ◆` makes a pause on one line too.
                ((first, second, *run, third, "〇 〇 〇", "◆", last), (first, "***", second, line, third, "〇 〇 〇 ◆", last),
                 (first, "***", second, line, third, "〇 〇 〇 ◆", last), [(5, 500), (15, 1000)]),
        ):
            self.check_modes("\n\n".join(source), _narrate(*typed), _narrate(*saved), pauses=pauses)
        # An extra sign beside a printed pause is not a moved one.
        for gap in ("\n", "\n\n"):
            for extra in ("—", "***"):
                self.check_modes(gap.join((first, *run, second, "…", third)),
                                 _narrate(first, line, second, extra, "…", third),
                                 _narrate(first, lines, second, extra, "…", third), pauses=[(5, 1000), (9, 500)])
        self.check_modes("\n\n".join((first, "◆", *run, second, "…", third)),
                         _narrate(first, "◆", line, second, "…", "***", third),
                         _narrate(first, "◆", lines, second, "…", "***", third),
                         pauses=[(5, 500), (5, 1000), (9, 500)])
        # In a later chunk, the first divider follows a voice, so it lost a pause.
        later = {"chunk_quote_context": {"previous_tail": "He waited."}}
        self.assertEqual(_narrate(first, lines, second, "***", third), pq.get_divider_reconciled_rows(
            "\n\n".join(("***", first, *run, second, third)), _narrate(first, line, second, "***", third), later))
        self.assertEqual(_narrate("***", first, f"{second}\n\n{line}", third), pq.get_divider_reconciled_rows(
            "\n\n".join((first, second, *run, third)), _narrate("***", first, f"{second} {line}", third), later))

    def test_a_moved_pause_stands_for_the_nearest_line_of_dividers(self):
        first, second, third, last = _LINES
        run, line, lines = ("〇 〇 〇", "[◆]"), "〇 〇 〇 [◆]", "〇 〇 〇\n\n[◆]"
        in_first, in_second = ("Rain fell on", "***", "the pier."), ("Snow", "***", "covered the boats.")
        in_last, in_middle = ("Bob", "***", "walked home."), ("Snow covered", "***", "the boats.")
        moved_three_times = (third, "***", "Bob", "◆", "walked", "***", "home.")
        for source, typed, saved, pauses in (
                ((first, *run, second, *run, third), (*in_first, line, second, line, third),
                 (*in_first, line, second, lines, third), [(3, 500), (9, 1000)]),
                ((first, *run, second, *run, third), (first, line, *in_second, line, third),
                 (first, line, *in_second, lines, third), [(6, 500), (9, 1000)]),
                ((first, *run, second, *run, third, *run, last), (first, line, *in_second, line, third, line, *in_last),
                 (first, line, *in_second, lines, third, line, *in_last), [(6, 500), (9, 1000), (16, 500)]),
                ((first, *run, second, *run, third, *run, last), (*in_first, line, second, line, third, line, *in_last),
                 (*in_first, line, second, lines, third, line, *in_last), [(3, 500), (9, 1000), (16, 500)]),
                # At the same distance, the first line gets the pause.
                ((first, *run, second, *run, third), (first, line, *in_middle, line, third),
                 (first, lines, *in_middle, line, third), [(5, 1000), (7, 500)]),
                ((first, *run, second, *run, third, last), (first, line, second, line, *moved_three_times),
                 (first, line, second, line, *moved_three_times), [(15, 500), (16, 500), (17, 500)]),
        ):
            self.check_modes("\n\n".join(source), _narrate(*typed), _narrate(*saved), pauses=pauses)

    def test_each_moved_pause_accounts_for_a_distinct_printed_pause(self):
        first, second, third, last = _LINES
        numeral, ornament = "〇 〇 〇", "[◆]"
        joined = f"{numeral} {ornament}"
        split = f"{numeral}\n\n{ornament}"
        source = "\n\n".join((first, numeral, ornament, second, numeral, ornament, third, numeral, ornament, last))
        for lead, tail, moved, expected in (
                ("The wind", "blew through the gate.", 11, (joined, joined, split, 15)),
                ("The wind blew through the", "gate.", 14, (joined, split, joined, 9)),
        ):
            first_run, second_run, third_run, restored = expected
            self.check_modes(source, _narrate("Rain", "***", "fell on the pier.", joined, second, joined, lead, "***",
                                             tail, joined, last),
                             _narrate("Rain", "***", "fell on the pier.", first_run, second, second_run, lead, "***",
                                      tail, third_run, last), pauses=sorted([(1, 500), (moved, 500), (restored, 1000)]))

    def test_a_line_that_gets_no_pause_leaves_it_to_the_next_line(self):
        first, second, third, last = _LINES
        run, line, lines = ("〇 〇 〇", "[◆]"), "〇 〇 〇 [◆]", "〇 〇 〇\n\n[◆]"
        moved, in_last = (third, "***", last), (third, "Bob", "***", "walked home.")
        extra = (third, "***", *in_last[1:])
        for source, typed, saved, pauses in (
                # The voice already pauses in front of the first line.
                ((first, "◆", *run, second, *run, third, "***", last), (first, "◆", line, second, line, *in_last),
                 (first, "◆", line, second, lines, *in_last), [(5, 500), (9, 1000), (16, 500)]),
                # Two numerals make no pause.
                ((first, "〇 〇 〇", "〇 〇 〇", second, *run, third, "***", last), (first, "〇 〇 〇 [***]", second, line, *in_last),
                 (first, "〇 〇 〇\n\n〇 〇 〇", second, lines, *in_last), [(9, 1000), (16, 500)]),
                # Two lines in one place share their pause.
                ((first, *run, *run, second, *run, third, "***", last), (first, line, line, second, line, *in_last),
                 (first, lines, lines, second, lines, *in_last), [(5, 1000), (5, 1000), (9, 1000), (16, 500)]),
                # An ornament beside the words gets no pause back.
                ((first, *run, second, *run, third, "***", last), (first, "〇 〇 〇", f"[◆] {second}", line, *extra),
                 (first, "〇 〇 〇", f"[◆] {second}", lines, *extra), [(9, 1000), (15, 500), (16, 500)]),
                # Ornaments alone stay as typed.
                ((first, "[◆]", "[◆]", second, *run, third, last), (f"{first} [◆] [◆] {second}", line, *moved),
                 (f"{first} [◆] [◆] {second}", lines, *moved), [(9, 1000), (15, 500)]),
                # So does one line that stands for a longer run.
                ((first, "[◆]", "〇 〇 〇\n〇 〇 〇", second, *run, third, last), (first, "[◆] 〇 〇 〇 〇 〇 〇", second, line, *moved),
                 (first, "[◆] 〇 〇 〇 〇 〇 〇", second, lines, *moved), [(9, 1000), (15, 500)]),
        ):
            self.check_modes("\n\n".join(source), _narrate(*typed), _narrate(*saved), pauses=pauses)

    def test_known_limits_of_a_line_of_dividers_beside_a_moved_pause(self):
        first, second, third, _ = _LINES
        run, line, moved = ("〇 〇 〇", "[◆]"), "〇 〇 〇 [◆]", ("Snow", "***", "covered the boats.")
        # #4779: at the start of a book, `〇 〇 〇 [◆]` stays on one line beside a moved pause instead of adding a second pause.
        self.check_modes("\n\n".join((*run, first, second, third)), _narrate(line, first, *moved, third),
                         _narrate(line, first, *moved, third), pauses=[(6, 500)])
        # The book has one numeral here, so Step 1 refuses a reply that would read it twice.
        for mode in ("auto", "llm", "lexical"):
            with self.subTest(mode=mode):
                self.assertFalse(self.run_step1(
                    "\n\n".join((first, *run, "[◆]", second, third)),
                    _narrate(first, line, "〇 〇 〇", *moved, third), LLMGenParams(segmentation=mode)))

    def test_a_split_that_ends_a_pause_frame_restores_the_printed_pause(self):
        first, second, third, _ = _LINES
        framed = _narrate(f"*** {first} [◆] 〇 〇 〇 {second} [◆]")
        self.assertEqual([(9, 1000)], _get_pauses(framed))
        self.check_modes("\n\n".join((first, "[◆]", "〇 〇 〇", second)), framed,
                         _narrate(f"*** {first}\n\n[◆]\n\n〇 〇 〇\n\n{second} [◆]"), pauses=[(5, 1000)])
        # Both closing signs on the same line fall silent. A sign on another line still supplies the moved pause.
        source = "\n\n".join((first, "[◆]", "〇 〇 〇", second, third))
        self.check_modes(source, _narrate(f"*** {first} [◆] 〇 〇 〇 {second} [◆] [◆]", third),
                         _narrate(f"*** {first}\n\n[◆]\n\n〇 〇 〇\n\n{second} [◆] [◆]", third), pauses=[(5, 1000)])
        self.check_modes(source, _narrate(f"*** {first} [◆] 〇 〇 〇 {second} [◆]", "***", third),
                         _narrate(f"*** {first}\n\n[◆] 〇 〇 〇\n\n{second} [◆]", "***", third), pauses=[(9, 500)])

    def test_two_edited_frames_cannot_both_rely_on_the_same_moved_pause(self):
        first, second, third, last = _LINES
        run = "[◆]", "〇 〇 〇"
        inline = " ".join(run)
        printed = "\n\n".join(run)
        source = "\n\n".join((first, *run, second, third, *run, last))
        for closer in ("[◆]", "[◆] [◆]"):
            reply = _narrate(f"*** {first} {inline} {second} [◆]",
                             f"[◆] {third} {inline} {last} {closer}")
            self.assertEqual([(9, 1000), (18, 1000)], _get_pauses(reply))
            self.check_modes(source, reply,
                             _narrate(f"*** {first}\n\n{printed}\n\n{second} [◆]",
                                      f"[◆] {third}\n\n{printed}\n\n{last} {closer}"),
                             pauses=[(5, 1000), (15, 1000)])
        reply = _narrate(f"*** {first} {inline} {second} [◆]", f"◆ {third} {inline} {last} [◆]")
        self.check_modes(source, reply,
                         _narrate(f"*** {first}\n\n{inline}\n\n{second} [◆]",
                                  f"◆ {third}\n\n{printed}\n\n{last} [◆]"), pauses=[(9, 1000), (15, 1000)])
        reply = _narrate(f"{first} {inline} {second}", f"[◆] {third} {inline} {last} [◆]")
        self.check_modes(source, reply,
                         _narrate(f"{first}\n\n{printed}\n\n{second}",
                                  f"[◆] {third}\n\n{printed}\n\n{last} [◆]"), pauses=[(5, 1000), (15, 1000)])
        reply = _narrate(f"{first} {inline} {second}", f"[◆] {third} {inline} {last} ◆")
        self.check_modes(source, reply,
                         _narrate(f"{first}\n\n{printed}\n\n{second}",
                                  f"[◆] {third}\n\n{inline}\n\n{last} ◆"), pauses=[(5, 1000), (18, 1000)])
        # The second divider starts behind a line break, so its rewrite silences a frame on the next line.
        self.check_modes("\n\n".join((first, *run, second, *run, third)),
                         _narrate(f"{first} {inline}\n\n{second}\n{inline} {third} [◆] [◆]"),
                         _narrate(f"{first}\n\n{printed}\n\n{second}\n\n{printed}\n\n{third} [◆] [◆]"),
                         pauses=[(5, 1000), (9, 1000)])

    def test_a_rewrite_that_silences_a_printed_frame_pause_keeps_the_remaining_break(self):
        first, second, third, last = _LINES
        run = "[◆]", "〇 〇 〇"
        inline = " ".join(run)
        printed = "\n\n".join(run)
        # Splitting line 2 silences the printed frame pause after word 5 while the moved pause after word 15 survives.
        source = "\n\n".join((first, *run, second, *run, third))
        for reply, expected in (
                (_narrate(f"{first} {inline}", f"[◆] {second} {inline} {third} ◆"),
                 _narrate(f"{first} {inline}", f"[◆] {second}\n\n{printed}\n\n{third} ◆")),
                (_narrate(f"{first} {inline}\n[◆] {second} {inline} {third} ◆"),
                 _narrate(f"{first} {inline}\n[◆] {second}\n\n{printed}\n\n{third} ◆")),
        ):
            self.assertEqual([(5, 1000), (15, 1000)], _get_pauses(reply))
            self.check_modes(source, reply, expected, pauses=[(9, 1000), (15, 1000)])
        # The same loss happens when the edited line has only printed pauses and the moved pause sits on another line.
        source_three = "\n\n".join((first, *run, second, *run, third, "***", last))
        reply_three = _narrate(f"{first} {inline}", f"[◆] {second} {inline} {third} [◆]", f"{last} ***")
        self.assertEqual([(5, 1000), (15, 1000), (18, 1000)], _get_pauses(reply_three))
        self.check_modes(source_three, reply_three,
                         _narrate(f"{first} {inline}",
                                  f"[◆] {second}\n\n{printed}\n\n{third}\n\n***",
                                  f"{last} ***"),
                         pauses=[(9, 1000), (15, 1000), (18, 1000)])

    def test_dividers_on_one_line_get_the_pause_of_the_book_where_no_pause_moved(self):
        first, second, last, _ = _LINES
        self.check_modes("\n\n".join((first, "〇 〇 〇", "[◆]", second, last)),
                         _narrate(f"{first} 〇 〇 〇 [◆]", second, last),
                         _narrate(f"{first}\n\n〇 〇 〇\n\n[◆]", second, last), pauses=[(5, 1000)])
        # An extra sign beside a printed divider is not a moved pause.
        self.check_modes("\n\n".join((first, "***", second, "〇 〇 〇", "[◆]", last)),
                         _narrate(first, "***", "◆", f"{second} 〇 〇 〇 [◆]", last),
                         _narrate(first, "***", "◆", f"{second}\n\n〇 〇 〇\n\n[◆]", last), pauses=[(5, 500), (9, 1000)])

    def test_one_printed_line_keeps_its_own_pause_when_another_pause_moves(self):
        first, second, third, last = _LINES
        numeral = "〇 〇 〇"
        ornament = f"{numeral} ◆"
        source = "\n\n".join((first, ornament, second, "***", third, last))
        self.check_modes(source, _narrate(first, numeral, second, third, "***", last),
                         _narrate(first, ornament, second, third, "***", last), pauses=[(5, 1000), (15, 500)])

    def test_a_line_of_dividers_gets_the_words_of_the_book_beside_a_moved_pause(self):
        first, second, last, _ = _LINES
        for typed in ("— [◆]", "〇 〇 〇 〇 [◆]"):  # Here the right words are worth a second pause.
            self.check_modes("\n\n".join((first, "〇 〇 〇", "◆", second, last)),
                             _narrate(f"{first} {typed}", second, "***", last),
                             _narrate(f"{first}\n\n〇 〇 〇\n\n◆", second, "***", last), pauses=[(5, 1000), (9, 500)])

    def test_a_printed_ellipsis_line_does_not_stop_a_repair_in_a_book_that_starts_a_paragraph_on_every_line(self):
        first, second, third, last = _LINES
        for divider, pause in (("***", [(5, 500)]), ("___", [(5, 500)]), ("〇 〇 〇", [])):  # The numeral is text.
            for blank in ("", "\n"):
                self.check_modes(f"{first}\n{divider}\n{second}\n{blank}{third}\n…\n{last}",
                                 _narrate(first, second, third, "…", last),
                                 _narrate(first, divider, second, third, "…", last), pauses=[*pause, (15, 500)])
        # One divider between two lines of text shows the layout, also an indented or a later one.
        self.check_modes(f"{first}\n  ***\n{second}\n…\n{last}", _narrate(first, second, "…", last),
                         _narrate(first, "***", second, "…", last), pauses=[(5, 500), (9, 500)])
        self.check_modes(f"{first}\n\n◆\n\n{second}\n***\n{third}\n…\n{last}",
                         _narrate(first, "◆", second, third, "…", last),
                         _narrate(first, "◆", second, "***", third, "…", last), pauses=[(5, 500), (9, 500), (15, 500)])
        self.check_modes(f"Stop!\n***\n{second}\n…\n{last}", _narrate("Stop!", second, "…", last),
                         _narrate("Stop!", "***", second, "…", last), pauses=[(1, 500), (5, 500)])
        # Quotation marks do not hide the sign that the book prints first.
        self.check_modes(f"“◆”\n{first}\n〇 〇 〇\n{second}", _narrate("—", first, second),
                         _narrate("—", first, "〇 〇 〇", second))
        # A chunk can begin or end with the divider. No voice stands in front of the first sign of a book.
        for divider, pause in (("***", [(9, 500)]), ("___", [(9, 500)]), ("〇 〇 〇", [])):
            for lead in ("", f"{third}\n\n"):
                words = 6 * bool(lead)
                typed = (*((third,) if lead else ()), first, "…", second)
                self.check_modes(f"{divider}\n{lead}{first}\n…\n{second}", _narrate(*typed), _narrate(divider, *typed))
                self.check_modes(f"{lead}{first}\n…\n{second}\n{divider}", _narrate(*typed), _narrate(*typed, divider),
                                 pauses=[(words + 5, 500), *((words + at, ms) for at, ms in pause)])
        later = {"chunk_quote_context": {"previous_tail": "He waited."}}
        for texts in (("***", first, "…", second, last), ("…", first, "***", second, last)):
            with self.subTest(later=texts):
                self.assertEqual(_narrate(*texts), pq.get_divider_reconciled_rows(
                    "\n".join(texts), _narrate(*(text for text in texts if text != "***")), later))
        # The typed divider takes the pause of the printed ellipsis, as in a book with blank lines.
        for gap in ("\n", "\n\n"):
            self.check_modes(gap.join((first, "***", second, "…", third)), _narrate(first, second, "***", third),
                             _narrate(first, "***", second, "***", third), pauses=[(5, 500), (9, 500)])

    def test_a_divider_inside_a_verse_reads_each_line_as_a_row(self):
        first, _, _, last = _LINES
        verse, stanza = "Rain fell\n* * *\non the pier.", "Rain fell\n\n* * *\n\non the pier."
        source = "\n\n".join((verse, "Snow fell\n…\non the boats.", "***", last))
        # `***` is typed for the ellipsis here, so the printed one behind the verse still counts as dropped.
        for typed in ("…", "***"):
            self.check_modes(source, _narrate(verse, "Snow fell", typed, "on the boats.", last),
                             _narrate(stanza, "Snow fell", typed, "on the boats.", "***", last),
                             pauses=[(2, 1000), (7, 500), (10, 500)])

    def test_a_printed_ellipsis_line_does_not_double_a_moved_pause(self):
        first, second, third, last = _LINES
        for source, rest in ((f"{first}\n***\n{second}\n{third}", ()),
                             (f"{first}\n***\n{second}\n{third}\n…\n{last}", _narrate("…", last))):
            reply = [*_narrate(f"{first} {second}", "***", third), *rest]
            self.check_modes(source, reply, reply)
        # These books set their paragraphs off with blank lines, so `…` is a wrapped line and not a row.
        card = _rows(("SPOKEN", "The card read\n***\nand nothing else,"), ("NARRATOR", "said Bob."))
        for source, rest in ((f"{first}\n***\n\n{second}\n…\n{third}", ()),
                             (f"{first}\n\n***\n\n{second}\n…\n{third}\n\n"
                              "“The card read\n***\nand nothing else,” said Bob.", card)):
            reply = [*_narrate(f"{first} {second}", "…", third), *rest]
            self.check_modes(source, reply, reply)

    def test_bracket_roles_read_system_marks_behind_a_rewritten_divider(self):
        report = pq.validate_segment_for_controls(
            '◇\n\nHP "+10\n\n"Bob walked opened." Door slowly bob.',
            _rows(("NARRATOR", "__"), ("SYSTEM", 'HP "+10'), ("SPOKEN", "Bob walked opened."), ("NARRATOR", "Door slowly bob.")),
            auto_quote_roles=True, bracket_roles={"angle": "speech"}, model_system=True)
        self.assertTrue(report["passed"], report["findings"])


class DividerRecoveryTests(unittest.TestCase):
    def test_recorded_paste_distinguishes_quoted_punctuation_from_a_wrap(self):
        from routers import script
        from tests.test_issue_3250_3098_step1_recovery import ManualRecoveryAgreementTests

        first, second, last = "Rain fell on the pier.", "Snow covered the boats.", "The wind blew."
        for printed, role in ((" “…” ", "SPOKEN"), ("\n…\n", "NARRATOR")):
            with self.subTest(printed=printed), ExitStack() as stack:
                fixture = ManualRecoveryAgreementTests()
                stack.callback(fixture.doCleanups)
                source = f"{first}\n\n***\n\n{second}{printed}{last}"
                path, token, admitted = fixture._failed_segment(source)
                self.assertEqual(source, admitted)
                rows = _rows(("NARRATOR", first), ("NARRATOR", second), (role, "…"), ("NARRATOR", last))
                result = script.apply_manual_recovery(rows, "manual", expected_checkpoint_token=token)
                self.assertTrue(result["accepted"], result)
                expected = [rows[0], *_rows(("NARRATOR", "***")), *rows[1:]] if role == "SPOKEN" else rows
                self.assertEqual(expected, json.loads(path.read_bytes())["segmented"])
                self.assertTrue(script.ensure_script_recovery_response()["recoverable"])

    def test_a_moved_divider_leaves_the_divider_that_the_reply_kept_in_its_run(self):
        from routers import script
        from tests.test_issue_3250_3098_step1_recovery import ManualRecoveryAgreementTests

        first, second, last = "Rain fell on the pier.", "Snow covered the boats.", "The wind blew."
        for kept in (("___",), ("◆", "___"), ("___", "◆"), ("⁂", "〇 〇 〇")):
            source = "\n\n".join((first, "***", *kept, second, last))
            rows = _rows(("NARRATOR", first), *(("NARRATOR", sign) for sign in kept), ("NARRATOR", second),
                         ("NARRATOR", "***"), ("NARRATOR", last))
            with self.subTest(kept=kept), ExitStack() as stack:
                self.assertEqual(rows, pq.get_divider_reconciled_rows(source, rows))
                fixture = ManualRecoveryAgreementTests()
                stack.callback(fixture.doCleanups)
                path, token, _ = fixture._failed_segment(source)
                result = script.apply_manual_recovery(rows, "manual", expected_checkpoint_token=token)
                self.assertTrue(result["accepted"], result)
                self.assertEqual(rows, json.loads(path.read_bytes())["segmented"])

    def test_both_pastes_keep_a_printed_ornament_and_the_pauses_of_the_reply(self):
        from routers import script
        from tests.test_issue_3250_3098_step1_recovery import (
            ManualRecoveryAgreementTests,
            ManualRecoveryLegacyGateTests,
        )

        first, second, last, _ = _LINES
        cases = [("\n\n".join((first, dropped, "◆", second, last)), (first, "◆", second, "***", last),
                  (first, dropped, "◆", second, "***", last), 2) for dropped in ("〇 〇 〇", "___")]
        cases.append(("\n\n".join((first, "〇 〇 〇", "[◆]", second, last)), (f"{first} 〇 〇 〇 [◆]", second, "***", last),
                      (f"{first}\n\n〇 〇 〇 [◆]", second, "***", last), 1))
        cases.append(("\n".join((first, "***", second, "…", last)), (first, second, "…", last),
                      (first, "***", second, "…", last), 2))
        cases.append(("\n".join((first, "…", second, last, "〇 〇 〇")), (first, "…", second, last),
                      (first, "…", second, last, "〇 〇 〇"), 1))
        for source, typed, expected, pauses in cases:
            with self.subTest(source=source), ExitStack() as stack:
                legacy = ManualRecoveryLegacyGateTests()
                stack.callback(legacy.doCleanups)
                root, script_path = legacy._legacy(source)
                result = legacy._apply(root, script_path, _narrate(*typed))
                self.assertTrue(result["accepted"], result)
                saved = json.loads(Path(worker.three_pass_checkpoint_path(script_path)).read_bytes())["segmented"]
                self.assertEqual(_narrate(*expected), saved)
                self.assertEqual(pauses, len(_get_pauses(saved)))
            with self.subTest(source=source, recorded=True), ExitStack() as stack:
                recorded = ManualRecoveryAgreementTests()
                stack.callback(recorded.doCleanups)
                path, token, admitted = recorded._failed_segment(source)
                self.assertEqual(source, admitted)
                result = script.apply_manual_recovery(_narrate(*typed), "manual", expected_checkpoint_token=token)
                self.assertTrue(result["accepted"], result)
                self.assertEqual(_narrate(*expected), json.loads(path.read_bytes())["segmented"])
                self.assertTrue(script.ensure_script_recovery_response()["recoverable"])

    def test_recorded_paste_keeps_a_moved_standalone_speech_break(self):
        from project import DEFAULT_PAUSE_MS, EXPLICIT_SILENCE_MS, group_into_chunks
        from routers import script
        from tests.test_issue_3250_3098_step1_recovery import ManualRecoveryAgreementTests

        first, second, last = "The keeper waited.", "Rain covered the pier.", "The wind shook the windows."
        source = f"{first}\n\n***\n\n{second}\n\n{last}"
        cases = [(source, _rows(("NARRATOR", f"{first} {second}\n\n{glyph}\n\n{last}")), [EXPLICIT_SILENCE_MS, None])
                 for glyph in ("* * *.", "👍🏻 👍🏻 👍🏻")]
        cases.append((f"{first}\n\n***\n\n{second}\n\n“Run now!”\n\n{last}",
                      _rows(("NARRATOR", f"{first} {second}"), ("SPOKEN", "Run now!\n\n***"), ("NARRATOR", last)),
                      [None, EXPLICIT_SILENCE_MS, None]))
        cases.append((source, _rows(("NARRATOR", f"{first} {second}"), ("NARRATOR", "…"), ("NARRATOR", last)),
                      [DEFAULT_PAUSE_MS, None]))
        for book, rows, pauses in cases:
            with self.subTest(rows=rows), ExitStack() as stack:
                fixture = ManualRecoveryAgreementTests()
                stack.callback(fixture.doCleanups)
                path, token, admitted = fixture._failed_segment(book)
                self.assertEqual(book, admitted)
                result = script.apply_manual_recovery(rows, "manual", expected_checkpoint_token=token)
                self.assertTrue(result["accepted"], result)
                saved = json.loads(path.read_bytes())["segmented"]
                self.assertEqual(rows, saved)
                chunks = group_into_chunks([{"speaker": row["type"], "text": row["text"]} for row in saved])
                self.assertEqual(pauses, [chunk.get("pause_after") for chunk in chunks])
                self.assertTrue(script.ensure_script_recovery_response()["recoverable"])

    def test_a_recorded_paste_keeps_the_story_and_only_the_moved_pause(self):
        from project import group_into_chunks
        from routers import script
        from tests.test_issue_3250_3098_step1_recovery import ManualRecoveryAgreementTests

        first = "Mara left the lantern by the garden path and waited for the boat to return."
        second = "Snow covered the pier and the old wooden steps that led down to the water."
        third, last = "The tide came in.", "The wind blew through the gate."
        original = f"{first}\n\n***\n\n---\n\n{second}"
        moved = f"{second} {third} * * * {last}"
        source = f"{original}\n\n***\n\n{third}\n\n{last}"
        fixture = ManualRecoveryAgreementTests()
        self.addCleanup(fixture.doCleanups)
        path, token, chunk = fixture._failed_segment(source)
        self.assertEqual(source, chunk)
        typed = f"{first}\n\n***{' ' * 14}\n\n---\n\n{moved}"
        rows = _rows(("NARRATOR", typed))
        result = script.apply_manual_recovery(rows, "manual", expected_checkpoint_token=token)
        self.assertTrue(result["accepted"], result)
        saved = json.loads(path.read_bytes())["segmented"]
        self.assertEqual(_rows(("NARRATOR", f"{original} {third} * * * {last}")), saved)
        self.assertEqual(_rows(("NARRATOR", typed)), rows)
        chunks = group_into_chunks([{"speaker": row["type"], "text": row["text"]} for row in saved])
        self.assertEqual([first, f"{second} {third}", last], [chunk["text"] for chunk in chunks])
        self.assertEqual([True, True, False], [bool(chunk.get("pause_after")) for chunk in chunks])
        self.assertTrue(script.ensure_script_recovery_response()["recoverable"])

    def test_both_pastes_keep_a_moved_pause_without_rewriting_the_inline_sign(self):
        from routers import script
        from tests.test_issue_3250_3098_step1_recovery import (
            ManualRecoveryAgreementTests,
            ManualRecoveryLegacyGateTests,
        )

        first, second, last = "The lantern went dark.", "Mara closed the window.", "The bell struck midnight."
        source = f"{first}\n\n***\n\n{second}\n\n{last}"
        rows = _rows(("NARRATOR", f"{first} ★ {second}"), ("NARRATOR", "***"), ("NARRATOR", last))
        with ExitStack() as stack:
            raw = ManualRecoveryLegacyGateTests()
            stack.callback(raw.doCleanups)
            root, script_path = raw._legacy(source)
            result = raw._apply(root, script_path, rows)
            self.assertTrue(result["accepted"], result)
            path = Path(worker.three_pass_checkpoint_path(script_path))
            self.assertEqual(rows, json.loads(path.read_bytes())["segmented"])

        recorded = ManualRecoveryAgreementTests()
        self.addCleanup(recorded.doCleanups)
        path, token, admitted = recorded._failed_segment(source)
        self.assertEqual(source, admitted)
        result = script.apply_manual_recovery(rows, "manual", expected_checkpoint_token=token)
        self.assertTrue(result["accepted"], result)
        self.assertEqual(rows, json.loads(path.read_bytes())["segmented"])
        self.assertTrue(script.ensure_script_recovery_response()["recoverable"])

    def test_a_moved_numeral_divider_does_not_refuse_paste(self):
        from routers import script
        from tests.test_issue_3250_3098_step1_recovery import (
            ManualRecoveryAgreementTests,
            ManualRecoveryLegacyGateTests,
        )

        first, second = "Rain fell on the pier.", "Snow covered the boats."
        last = (
            "The wind blew through the gate and swept the empty street all the way up to the market. "
            "The harbor master left a light on in each room while the rest of the town slept. "
            "He set his coat on the chair and watched the water climb the steps near the boathouse. "
            "At dawn he brought a lamp to the pier and helped the sailors tie their boats to the posts."
        )
        divider = "〇 〇 〇"
        source = "\n\n".join((first, divider, second, last))
        for sign in ("—", "★"):
            rows = _rows(("NARRATOR", f"{first} {sign} {second}"), ("NARRATOR", divider), ("NARRATOR", last))
            with self.subTest(sign=sign, recorded=False), ExitStack() as stack:
                legacy = ManualRecoveryLegacyGateTests()
                stack.callback(legacy.doCleanups)
                root, script_path = legacy._legacy(source)
                result = legacy._apply(root, script_path, rows)
                self.assertTrue(result["accepted"], result)
                path = Path(worker.three_pass_checkpoint_path(script_path))
                self.assertEqual(rows, json.loads(path.read_bytes())["segmented"])
            with self.subTest(sign=sign, recorded=True), ExitStack() as stack:
                recorded = ManualRecoveryAgreementTests()
                stack.callback(recorded.doCleanups)
                path, token, admitted = recorded._failed_segment(source)
                self.assertEqual(source, admitted)
                result = script.apply_manual_recovery(rows, "manual", expected_checkpoint_token=token)
                self.assertTrue(result["accepted"], result)
                saved = json.loads(path.read_bytes())
                self.assertEqual(rows, saved["segmented"])
                self.assertEqual([len(rows)], saved["segment_chunk_counts"])
                self.assertTrue(script.ensure_script_recovery_response()["recoverable"])

    def test_a_leading_sign_can_pause_after_the_previous_chunk_in_recorded_paste(self):
        from project import DEFAULT_PAUSE_MS, group_into_chunks
        from routers import script
        from tests.test_issue_3250_3098_step1_recovery import ManualRecoveryAgreementTests

        prefix = " ".join(f"The watchman copied line {n} before the bell rang." for n in range(1, 13))
        first, second, last = "The lantern went dark.", "Mara closed the window.", "The bell struck midnight."
        source = f"{first}\n\n***\n\n{second}\n\n{last}"
        for mark in ("◆", "…"):
            with self.subTest(mark=mark), ExitStack() as stack:
                fixture = ManualRecoveryAgreementTests()
                stack.callback(fixture.doCleanups)
                harness, path, token, old = fixture._failed_step1_in_control(f"{prefix}\n\n{source}", first)
                stack.callback(harness.close)
                self.assertEqual(1, old["chunks_done"])
                self.assertEqual(source, old["failed"]["source"])
                rows = _rows(("NARRATOR", mark), ("NARRATOR", f"{first} — {second}"), ("NARRATOR", last))
                result = script.apply_manual_recovery(rows, "manual", expected_checkpoint_token=token)
                self.assertTrue(result["accepted"], result)
                saved = json.loads(Path(path).read_bytes())["segmented"]
                self.assertEqual([*old["segmented"], *rows], saved)
                chunks = group_into_chunks([{"speaker": row["type"], "text": row["text"]} for row in saved])
                self.assertEqual([DEFAULT_PAUSE_MS], [c["pause_after"] for c in chunks if c.get("pause_after")])
                self.assertTrue(script.ensure_script_recovery_response()["recoverable"])

    def test_a_paste_with_a_moved_inline_divider_does_not_add_a_pause(self):
        from tests.test_issue_3250_3098_step1_recovery import ManualRecoveryLegacyGateTests

        fixture = ManualRecoveryLegacyGateTests()
        self.addCleanup(fixture.doCleanups)
        source = "Rain fell.\n\n***\n\nSnow covered the pier.\n\nThe wind blew through the gate."
        rows = _rows(("NARRATOR", "Rain fell. Snow covered the pier. ■ The wind blew through the gate."))
        root, script_path = fixture._legacy(source)
        result = fixture._apply(root, script_path, rows)
        self.assertTrue(result["accepted"], result)
        saved = json.loads(Path(worker.three_pass_checkpoint_path(script_path)).read_bytes())
        self.assertEqual(rows, saved["segmented"])

    def test_a_paste_with_a_divider_moved_into_a_speech_row_does_not_add_a_pause(self):
        from tests.test_issue_3250_3098_step1_recovery import ManualRecoveryLegacyGateTests

        fixture = ManualRecoveryLegacyGateTests()
        self.addCleanup(fixture.doCleanups)
        source = "Rain fell.\n\n***\n\nSnow covered the pier.\n\n“Run now!”\n\nThe wind blew through the gate."
        rows = _rows(("NARRATOR", "Rain fell. Snow covered the pier."), ("SPOKEN", "Run now!\n\n***"),
                     ("NARRATOR", "The wind blew through the gate."))
        root, script_path = fixture._legacy(source)
        result = fixture._apply(root, script_path, rows)
        self.assertTrue(result["accepted"], result)
        saved = json.loads(Path(worker.three_pass_checkpoint_path(script_path)).read_bytes())
        self.assertEqual(rows, saved["segmented"])

    def test_a_paste_reads_the_books_quotation_marks_before_matching_symbols(self):
        from tests.test_issue_3250_3098_step1_recovery import ManualRecoveryLegacyGateTests

        fixture = ManualRecoveryLegacyGateTests()
        self.addCleanup(fixture.doCleanups)
        first = "Wind rose over the old harbor."
        speeches = ("©", "Look at the light.", "The watchman saw it.", "What happened last night?", "Give me the key.")
        source = "\n\n".join([first, "***", *(f"›{text}‹" for text in speeches)])
        root, path = fixture._legacy(source)
        rows = _rows(("NARRATOR", first), *(("SPOKEN", text) for text in speeches))
        result = fixture._apply(root, path, rows)
        self.assertTrue(result["accepted"], result)
        saved = json.loads(Path(worker.three_pass_checkpoint_path(path)).read_bytes())
        self.assertEqual([rows[0], {"type": "NARRATOR", "text": "***"}, *rows[1:]], saved["segmented"])

    def test_a_paste_keeps_a_literal_symbol_and_restores_the_pause(self):
        from tests.test_issue_3250_3098_step1_recovery import ManualRecoveryLegacyGateTests

        first, last = "Rain reached the harbor.", "The watchman shut the gate."
        for glyph in ("©", "〇"):
            fixture = ManualRecoveryLegacyGateTests()
            self.addCleanup(fixture.doCleanups)
            root, path = fixture._legacy(f"{first}\n\n***\n\n{glyph}\n\n{last}")
            rows = _rows(("NARRATOR", first), ("NARRATOR", glyph), ("NARRATOR", last))
            with self.subTest(glyph=glyph):
                result = fixture._apply(root, path, rows)
                self.assertTrue(result["accepted"], result)
                saved = json.loads(Path(worker.three_pass_checkpoint_path(path)).read_bytes())
                self.assertEqual([rows[0], {"type": "NARRATOR", "text": "***"}, *rows[1:]], saved["segmented"])

    def test_a_recorded_paste_keeps_all_literals_on_a_mixed_symbol_line(self):
        from routers import script
        from tests.test_issue_3250_3098_step1_recovery import ManualRecoveryAgreementTests

        fixture = ManualRecoveryAgreementTests()
        self.addCleanup(fixture.doCleanups)
        source = "Rain fell.\n\n©\n\n***\n\n®\n\nSnow fell."
        path, token, chunk = fixture._failed_segment(source)
        self.assertEqual(source, chunk)
        rows = _rows(("NARRATOR", "Rain fell."), ("NARRATOR", "© *** ®"), ("NARRATOR", "Snow fell."))
        result = script.apply_manual_recovery(rows, "manual", expected_checkpoint_token=token)
        self.assertTrue(result["accepted"], result)
        saved = json.loads(path.read_bytes())
        lines = [line for row in saved["segmented"] for line in row["text"].splitlines() if line.strip()]
        self.assertEqual(source.split("\n\n"), lines)
        self.assertTrue(script.ensure_script_recovery_response()["recoverable"])

    def test_a_joined_paste_keeps_the_original_sentence_and_symbols(self):
        from tests.test_issue_3250_3098_step1_recovery import ManualRecoveryLegacyGateTests

        for book, typed, expected in (
            ("Is it late ?!\n\n***\n\nSnow fell.", "Is it late !? Snow fell.", "Is it late !?\n\n***\n\nSnow fell."),
            ("Rain fell.\n\n***\n\n©", "Rain fell. ©", "Rain fell.\n\n***\n\n©"),
            ("Rain fell.\n\n***\n\n✓\n\nSnow fell.", "Rain fell. **✓ Snow fell.", "Rain fell.\n\n***\n\n✓\n\nSnow fell."),
        ):
            with self.subTest(typed=typed):
                fixture = ManualRecoveryLegacyGateTests()
                self.addCleanup(fixture.doCleanups)
                root, path = fixture._legacy(book)
                result = fixture._apply(root, path, _rows(("NARRATOR", typed)))
                self.assertTrue(result["accepted"], result)
                saved = json.loads(Path(worker.three_pass_checkpoint_path(path)).read_bytes())
                self.assertEqual(_rows(("NARRATOR", expected)), saved["segmented"])

    def test_a_legacy_paste_saves_the_book_divider_without_changing_the_reply(self):
        from tests.test_issue_3250_3098_step1_recovery import ManualRecoveryLegacyGateTests

        first, last = ("NARRATOR", "Wind rose over the pier."), ("NARRATOR", "Rain reached the pier.")
        for edit in (None, "〇", "**_", "***"):
            with self.subTest(edit=edit):
                fixture = ManualRecoveryLegacyGateTests()
                self.addCleanup(fixture.doCleanups)
                root, path = fixture._legacy(f"{first[1]}\n\n***\n\n{last[1]}")
                mid = [] if edit is None else [("NARRATOR", edit)]
                rows = _rows(first, *mid, last)
                untouched = copy.deepcopy(rows)
                result = fixture._apply(root, path, rows)
                self.assertTrue(result["accepted"], result)
                saved = json.loads(Path(worker.three_pass_checkpoint_path(path)).read_bytes())
                self.assertEqual(_rows(first, ("NARRATOR", "***"), last), saved["segmented"])
                self.assertEqual(untouched, rows)

    def test_a_paste_follows_the_speech_control_of_the_failed_run(self):
        from tests.test_issue_3250_3098_step1_recovery import ManualRecoveryLegacyGateTests

        source = "Wind rose over the pier.\n\n***\n\nRain reached the pier."
        rows = _rows(("NARRATOR", "Wind rose over the pier."), ("SPOKEN", "**_"), ("NARRATOR", "Rain reached the pier."))
        for strict in (False, True):
            with self.subTest(strict=strict):
                fixture = ManualRecoveryLegacyGateTests()
                self.addCleanup(fixture.doCleanups)
                root, path = fixture._legacy(
                    source, edit_checkpoint=lambda saved, strict=strict: saved["failed"].update(
                        unquoted_must_be_narrator=strict))
                self.assertEqual(not strict, fixture._apply(root, path, rows)["accepted"])
                saved = json.loads(Path(worker.three_pass_checkpoint_path(path)).read_bytes())
                self.assertEqual([] if strict else [rows[0], {"type": "SPOKEN", "text": "***"}, rows[2]],
                                 saved.get("segmented") or [])

    def test_a_paste_with_changed_words_leaves_the_checkpoint_intact(self):
        from tests.test_issue_3250_3098_step1_recovery import ManualRecoveryLegacyGateTests

        fixture = ManualRecoveryLegacyGateTests()
        self.addCleanup(fixture.doCleanups)
        root, path = fixture._legacy("Wind rose over the pier.\n\n***\n\nRain reached the pier.")
        checkpoint = Path(worker.three_pass_checkpoint_path(path))
        original = checkpoint.read_bytes()
        rows = _rows(("NARRATOR", "Wind rose over the pier."), ("NARRATOR", "〇"), ("NARRATOR", "Everyone left."))
        self.assertFalse(fixture._apply(root, path, rows)["accepted"])
        self.assertEqual(original, checkpoint.read_bytes())

    def test_a_recorded_paste_counts_the_restored_row_and_offers_resume(self):
        from routers import script
        from tests.test_issue_3250_3098_step1_recovery import ManualRecoveryAgreementTests

        fixture = ManualRecoveryAgreementTests()
        self.addCleanup(fixture.doCleanups)
        first = "The wind rose across the harbor as the keeper checked each of the brass lanterns on the wall."
        last = "Heavy rain reached the pier before the watchman locked the gate and turned back up the road."
        source = f"{first}\n\n[──✦──]\n\n{last}"
        path, token, chunk = fixture._failed_segment(source)
        self.assertEqual(source, chunk)
        rows = _rows(("NARRATOR", first), ("NARRATOR", last))
        result = script.apply_manual_recovery(rows, "manual", expected_checkpoint_token=token)
        self.assertTrue(result["accepted"], result)
        saved = json.loads(path.read_bytes())
        self.assertEqual(_rows(("NARRATOR", first), ("NARRATOR", "[──✦──]"), ("NARRATOR", last)), saved["segmented"])
        self.assertEqual([3], saved["segment_chunk_counts"])
        self.assertTrue(script.ensure_script_recovery_response()["recoverable"])


if __name__ == "__main__":
    unittest.main()
