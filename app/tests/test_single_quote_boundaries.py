"""Single-quote boundaries, reporting tags and repeated titles (#3191, #3245, #4525, #2445)."""
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import pass_quality as pq
import roxy_quote_marks as marks
import three_pass_generate as worker
from generate_script import LLMGenParams
from lara_auto_quote_spans import _get_auto_quote_spans
from roxy_quote_vocabulary import GROUNDED_AUTO_QUOTE_ROLES
from tests import hypothesis_profile  # noqa: F401
from tests.test_issue_4311_plain_dash_beside_quotation import _get_decision, _passes_gate, _resumes
from tests.test_nested_dash_dialogue import _rows


class SingleQuoteBoundaryTests(unittest.TestCase):
    @given(gap=st.sampled_from(("\n\n", "\r\n\r\n", "\r\r", "\n \t\n", "\u2028\u2028", "\u2029")),
           pair=st.sampled_from(("‘’", "''")), nested=st.sampled_from(("“run”", '"wait"', "«stay»")))
    @example(gap="\n\n", pair="‘’", nested="“run”")
    @example(gap="\u2029", pair="‘’", nested="“run”")
    def test_a_paragraph_break_does_not_promote_the_inner_quotation(self, gap, pair, nested):
        words = f"He said {nested} and ran.{gap}Then we left,"
        chunk = f"{pair[0]}{words}{pair[1]} she said. “Fine,” Ma said."
        end = _rows(("N", "she said."), ("S", "Fine,"), ("N", "Ma said."))
        right = _rows(("S", words)) + end
        wrong = _rows(("N", "He said"), ("S", nested[1:-1]), ("N", f"and ran.{gap}Then we left,")) + end
        for mode in ("lexical", "auto"):
            self.assertEqual((None, None), _get_decision(chunk, mode))
            self.assertTrue(_passes_gate(chunk, right, mode))
            self.assertFalse(_passes_gate(chunk, wrong, mode))

    def test_a_blank_line_does_not_join_independent_speeches_or_an_apostrophe(self):
        for tail in ("‘Then we left,’ she said.", "The boys’ hats fell.", "It's late.", "We left.",
                     "We left’ she said.", "We left.\n\nAt last,’ she said.", "x" * 500 + "!’"):
            chunk = f"‘He said “run” and ran.\n\n{tail} “Fine,” Ma said."
            with self.subTest(tail=tail):
                self.assertFalse(any(start == 0 for start, *_ in pq.get_single_quoted_speech_spans(chunk)))
        for chunk in ("‘Hello.\n\nWe left,’ she said. “Fine.”", "He read ‘Say “go”.\n\nWe left,’ twice. “Fine.”",
                      "‘He said “go”.\n\n* * *\n\nWe left,’ she said. “Fine.”"):
            self.assertEqual([], pq.get_single_quoted_speech_spans(chunk))
        chunk = "‘He said “go”.\n\nWe left,’ she said. “Fine.”"
        self.assertEqual([], pq.get_single_quoted_speech_spans(chunk, mixed_siblings=False))

    @given(verb=st.sampled_from(("said", "asked", "whispered", "stammered", "replied")),
           index=st.integers(1, 3), silent=st.sampled_from(("\u00ad", "\u2060", "\u2060\u00ad")),
           pair=st.sampled_from(("‘’", "''")))
    @example(verb="said", index=2, silent="\u00ad", pair="‘’")
    @example(verb="said", index=2, silent="\u2060", pair="‘’")
    def test_auto_checks_the_tag_without_moving_the_source_offsets(self, verb, index, silent, pair):
        tag = f"Bob {verb[:index]}{silent}{verb[index:]},"
        tail = "and left.\n\nTitle Hero earned."
        text = f"{tag} {pair[0]}now,{pair[1]} {tail}"
        params = LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        analysis = next(pq.iter_chunk_quote_analyses([text]))
        self.assertEqual([(len(tag) + 1, len(tag) + 6, "SPOKEN")], analysis.get("auto_quote_spans"))
        for kind in ("S", "N"):
            rows = _rows(("N", tag), (kind, "now,"), ("N", tail))
            report = worker.validate_segment_for_params(text, rows, params, analysis)
            self.assertEqual(kind == "S", report["passed"], report)
            self.assertEqual([] if kind == "S" else ["quote_region_misclassified"],
                             [finding["code"] for finding in report["findings"]])

    def test_a_silent_character_cannot_turn_a_label_or_an_action_into_speech(self):
        for lead, role in (("The sign sa\u00adid,", "NARRATOR"), ("Bob walk\u2060ed,", None),
                           ("Bob sa-id,", None), ("Bob sa\u200bid,", None)):
            with self.subTest(lead=lead):
                chunk = f"{lead} ‘now,’ and left.\n\nTitle Hero earned."
                analysis = next(pq.iter_chunk_quote_analyses([chunk]))
                self.assertEqual([(len(lead) + 1, len(lead) + 6, role)], analysis["auto_quote_spans"])

    def test_auto_reads_a_reporting_tag_after_the_speech_too(self):
        chunk = "‘Now,’ Bob whis\u2060pered.\n\nTitle Hero earned."
        analysis = next(pq.iter_chunk_quote_analyses([chunk]))
        self.assertEqual([(0, 5, "SPOKEN")], analysis["auto_quote_spans"])

    def test_an_older_auto_reading_keeps_its_original_choice(self):
        text = "Bob sa\u00adid, ‘now,’ and left.\n\nTitle Hero earned."
        for policy, earlier in ((GROUNDED_AUTO_QUOTE_ROLES, False), (True, True)):
            spans = _get_auto_quote_spans(text, [], [(11, 12, 16, 16)], policy, "", "",
                                          earlier_reading=earlier, keeps_defaults=True)
            self.assertEqual([(11, 16, None)], spans)

    @given(pair=st.sampled_from(("‘’", "''")), title=st.sampled_from(("“”", '""', "「」", "『』")),
           words=st.sampled_from(("Go!", "Wait here!", "Don't move!")), dash=st.sampled_from(("", "— Hello!\n")))
    @example(pair="‘’", title="“”", words="Go!", dash="")
    @example(pair="‘’", title="“”", words="Go!", dash="— Hello!\n")
    def test_a_tagged_single_and_a_title_use_their_own_positions(self, pair, title, words, dash):
        text = f"{dash}{pair[0]}{words}{pair[1]} Bob said.\nIt was named {title[0]}{words}{title[1]}"
        raw = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=False))
        reading = pq.classify_lexical_quote_regions(text, raw)
        repeated = [row for row in reading["regions"] if row["text"] == words]
        self.assertEqual([{"type": "SPOKEN", "text": words},
                          {"type": "NARRATOR", "text": words, "quote_role": "LEXICAL_QUOTE"}], repeated)
        self.assertEqual(reading["regions"], pq.classify_lexical_quote_regions(text, reading)["regions"])

    def test_the_certified_lexical_split_resumes_with_the_title_in_narration(self):
        chunk = "‘Go!’ Bob said.\nIt was named “Go!”"
        rows = _rows(("S", "Go!"), ("N", "Bob said.\nIt was named"), ("N", "Go!"))
        rows[-1]["quote_role"] = "LEXICAL_QUOTE"
        self.assertEqual((rows, "quote_presegmented"), _get_decision(chunk, "lexical"))
        self.assertTrue(_resumes(chunk, rows, "lexical", "quote_presegmented"))
        self.assertFalse(_resumes(chunk, [dict(rows[0], type="NARRATOR"), *rows[1:]], "lexical", "quote_presegmented"))
        # In the older dash split, only Hello! has a turn of its own.
        # The embedded Go! still counts in the saved order (#4466).
        chunk = "—He left. 'She yelled \"Go!\"'—said Paul.\n‘Hello!’ Bob said.\nIt was named “Go!”\nIt was named “Hello!”"
        saved = _rows(("S", "He left. 'She yelled \"Go!\"'"), ("N", "said Paul."), ("S", "Hello!"),
                      ("N", "Bob said.\nIt was named"), ("S", "Go!"), ("N", "It was named"), ("N", "Hello!"))
        self.assertTrue(_resumes(chunk, saved, "lexical", "quote_presegmented"))
        self.assertFalse(_resumes(chunk, [*saved[:4], dict(saved[4], type="NARRATOR"), *saved[5:]],
                                  "lexical", "quote_presegmented"))

    def test_a_mention_in_narration_does_not_consume_a_later_title(self):
        for lead, expected in (("She read ‘Go!’ twice.", ["LEXICAL_QUOTE", None]),
                               ("‘Go!’ Bob said. ‘She said “Go!” twice,’ Bob said.", [None, "LEXICAL_QUOTE", None])):
            chunk = f"{lead} It was named “Go!” Then “Go!” Bob said."
            analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=False))
            rows = pq.classify_lexical_quote_regions(chunk, analysis)["regions"]
            self.assertEqual(expected, [row.get("quote_role") for row in rows if row["text"] == "Go!"])

    def test_a_distant_quote_does_not_start_a_possessive_search(self):
        dense = "‘a s’ " * 100
        for text in (dense, "“Go!” " + dense, dense + " " * 510 + "“Go!”"):
            with patch.object(marks, "_walk_possessive_continuation", wraps=marks._walk_possessive_continuation) as walk:
                spans = pq.get_single_quoted_speech_spans(text)
            self.assertEqual(["a s"] * 100, [text[start:end] for _, start, end, _ in spans])
            self.assertEqual(0, walk.call_count)

    def test_local_lookahead_keeps_uncertain_marks_and_straddling_pairs(self):
        text = "‘Yes’ she said. ‘Stay,’ Bob said.\n\n‘He said “run” once.’"
        self.assertTrue(pq.analyze_outer_quote_regions(text)["uncertain_single_quoted_speech"])
        self.assertEqual((None, None), _get_decision(
            "‘“go” players’ 'told dogs' toys run Anna said. boys’ “go” Anna said. Ben'", "lexical"))
        # No sentence end here: only the pair before, across or after the
        # possessive can make the walker keep looking.
        for quote in ("‘The dogs’ “bones” fell,’", "‘He said “the dogs’ bones” fell,’", "‘“Go” to the dogs’ pen,’"):
            self.assertEqual([(0, 1, len(quote) - 1, len(quote) - 1)], pq.get_single_quoted_speech_spans(quote))
            self.assertFalse(marks._record_single_quote_closer(quote, quote.index("’"), len(quote), 0))
