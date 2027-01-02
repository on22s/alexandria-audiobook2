"""Single-quote boundaries, reporting tags and repeated titles (#3191, #3245, #4525, #2445)."""
from dataclasses import replace
import itertools
import json
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import pass_quality as pq
import roxy_checkpoint_legacy as prefix
import roxy_quote_marks as marks
import three_pass_generate as worker
from bracket_roles import get_model_system_rows
from dialogue_spans import apply_dialogue_map
from generate_script import LLMGenParams, split_into_chunk_records
from lara_auto_quote_spans import _get_auto_quote_spans
from lara_pause_readings import _get_uncut_reading
from roxy_quote_regions import _analyze_quote_remainder
from roxy_quote_vocabulary import GROUNDED_AUTO_QUOTE_ROLES
from sylphiette_annotate_steps import get_named_from_answer
from sylphiette_segment_step import get_segment_auto_quote_policy
from tests import hypothesis_profile  # noqa: F401
from tests import test_issue_2901_single_quote_doubts as recovery
from tests.test_issue_3091_straight_quote_reading import MODES, _passes, _read, _resumes as _resumes_book
from tests.test_issue_4311_plain_dash_beside_quotation import _get_decision, _get_params, _passes_gate, _resumes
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

    def test_a_reporting_tag_can_close_a_paragraph_without_a_comma(self):
        for gap in ("\n\n", "\u2029"):
            for closing in ("Then we left", "We left", "I saw the lights"):
                words = f"He said “run” and ran.{gap}{closing}"
                chunk = f"‘{words}’ she said. “Fine,” Ma said."
                suffix = _rows(("N", "she said."), ("S", "Fine,"), ("N", "Ma said."))
                good = _rows(("S", words)) + suffix
                bad = _rows(("N", "He said"), ("S", "run"), ("N", f"and ran.{gap}{closing}")) + suffix
                for mode in ("lexical", "auto"):
                    with self.subTest(gap=gap, closing=closing, mode=mode):
                        self.assertEqual((None, None), _get_decision(chunk, mode))
                        self.assertTrue(_passes_gate(chunk, good, mode))
                        self.assertFalse(_passes_gate(chunk, bad, mode))
                        self.assertTrue(_resumes(chunk, good, mode, "llm"))
                        self.assertFalse(_resumes(chunk, bad, mode, "llm"))

        plain = "‘We ran all night.\u2029Then we left’ she said. “Fine,” Ma said."
        for mode in ("lexical", "auto"):
            self.assertEqual((None, None), _get_decision(plain, mode))
        # A speech in one paragraph still needs its comma.
        self.assertEqual(_read("-‘He said", "+run", "-and ran’ she said.", "+Fine,", "-Ma said."),
                         _get_decision("‘He said “run” and ran’ she said. “Fine,” Ma said.", "quotes")[0])

    def test_the_quote_marks_alone_speak_the_whole_speech_across_the_paragraphs(self):
        words = "He said “run” and ran.\n\nThen we left,"
        chunk = f"‘{words}’ she said. “Fine,” Ma said."
        end = len(words) + 1
        self.assertEqual([(0, 1, end, end)], pq.get_single_quoted_speech_spans(chunk, joins_paragraphs=True))
        rows = _rows(("S", "He said run and ran.\n\nThen we left,"), ("N", "she said."), ("S", "Fine,"), ("N", "Ma said."))
        self.assertEqual((rows, "quote_presegmented"), _get_decision(chunk, "quotes"))
        self.assertTrue(_resumes(chunk, rows, "quotes", "quote_presegmented"))

    def test_a_split_saved_before_the_paragraph_join_still_resumes(self):
        # The second chunk is from "North and South" by Elizabeth Gaskell (public domain).
        short = "‘He said “run” and ran.\n\nThen we left,’ she said. “Fine,” Ma said."
        novel = ("'And so all material power must yield to science. Your boast reminds me of the old lines--\n\n"
                 "\"I've a hundred\n    captains in England,\" he said,\n    \"As good as ever was he.\"'\n\n"
                 "At her father's quotation Margaret looked suddenly up.")
        for chunk, modes in ((short, ("lexical", "auto", "quotes")), (novel, ("quotes",))):
            for mode in modes:
                with self.subTest(chunk=chunk[:20], mode=mode):
                    params = _get_params(mode)
                    before = next(pq.iter_chunk_quote_analyses(
                        [chunk], auto_quote_roles=get_segment_auto_quote_policy(params), before_paragraph_join=True))
                    rows, label = worker.quote_regions_decision(mode, chunk, before)[:2]
                    self.assertIn(label, ("quote_presegmented", "quote_forced"))
                    self.assertNotEqual((rows, label), _get_decision(chunk, mode))
                    self.assertTrue(_resumes(chunk, rows, mode, label))
                    # Any other rows are still refused.
                    spoken = next(i for i, row in enumerate(rows) if row["type"] == "SPOKEN")
                    self.assertFalse(_resumes(chunk, [*rows[:spoken], dict(rows[spoken], type="NARRATOR"),
                                                      *rows[spoken + 1:]], mode, label))
                    self.assertFalse(_resumes(chunk, rows[:-1], mode, label))
                    # That version took its own split under a stale label too.
                    self.assertTrue(_resumes(chunk, rows, mode, "accepted"))

    def test_a_reply_accepted_before_the_paragraph_join_still_resumes(self):
        # From the public-domain epitaph of Allan Ramsay. Before #3191 Lexical left this chunk to the model and
        # accepted a reply that speaks only the inner quotation.
        lead = "'He was born in 1686 and died in 1758.\n\nYour"
        chunk = f"{lead} \"Gentle Shepherd\" ne'er shall die.'\n\n\"He was a friend,\" said Sir John."
        reply = _rows(("N", lead), ("S", "Gentle Shepherd"), ("N", "ne'er shall die.'"), ("S", "He was a friend,"),
                      ("N", "said Sir John."))
        self.assertEqual((None, None), _get_decision(chunk, "lexical"))
        self.assertFalse(_passes_gate(chunk, reply, "lexical"))
        self.assertTrue(_resumes(chunk, reply, "lexical", "accepted"))
        self.assertFalse(_resumes(chunk, reply[:-1], "lexical", "accepted"))
        self.assertFalse(_resumes(chunk, [*reply[:-1], dict(reply[-1], type="SPOKEN")], "lexical", "accepted"))

    def test_a_blank_line_does_not_join_independent_speeches_or_an_apostrophe(self):
        for tail in ("‘Then we left,’ she said.", "The boys’ hats fell.", "It's late.", "We left.",
                     "We left’ and headed home.", "We left.\n\nAt last,’ she said.", "x" * 500 + "!’"):
            chunk = f"‘He said “run” and ran.\n\n{tail} “Fine,” Ma said."
            with self.subTest(tail=tail):
                self.assertFalse(any(start == 0 for start, *_ in pq.get_single_quoted_speech_spans(chunk, joins_paragraphs=True)))
        for chunk in ("‘Hello.\n\nWe left.’ “Fine.”", "He read ‘Say “go”.\n\nWe left,’ twice. “Fine.”",
                      "‘He said “go”.\n\n* * *\n\nWe left,’ she said. “Fine.”"):
            self.assertEqual([], pq.get_single_quoted_speech_spans(chunk, joins_paragraphs=True))
        chunk = "‘He said “go”.\n\nWe left,’ she said. “Fine.”"
        self.assertEqual([], pq.get_single_quoted_speech_spans(chunk, mixed_siblings=False, joins_paragraphs=True))
        # The other pair has to stand outside every single-quoted speech.
        chunk = "‘He said “run” and ran.\n\nThen we left,’ she said."
        self.assertEqual([], pq.get_single_quoted_speech_spans(chunk, joins_paragraphs=True))
        self.assertEqual([(50, 51, 60, 60)], pq.get_single_quoted_speech_spans(
            f"{chunk} ‘Say “go”,’ Ma said.", joins_paragraphs=True))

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

    def test_auto_checks_the_tag_in_a_book_with_single_quote_marks_too(self):
        """Auto reads such a book in its American copy, where the speech has double marks."""
        params = LLMGenParams(segmentation="auto", quotation_style="‘’")
        for verb in ("said", "sa\u00adid", "whis\u2060pered"):
            tag, tail = f"Bob {verb},", "and left.\n\nTitle Hero earned."
            analysis = next(pq.iter_chunk_quote_analyses([text := f"{tag} ‘now,’ {tail}"], style="‘’"))
            for kind in ("S", "N"):
                with self.subTest(verb=verb, kind=kind):
                    rows = _rows(("N", tag), (kind, "now,"), ("N", tail))
                    self.assertEqual(kind == "S", worker.validate_segment_for_params(text, rows, params, analysis)["passed"])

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

    def test_a_spoken_ellipsis_and_a_written_ellipsis_use_their_own_positions(self):
        for spoken, written, target, order in (
            ("‘...’ Bob said.", "It was named “...”", "...", (0, 1)),
            ("‘…’ Bob said.", "It was named “…”", "…", (1, 0)),
            ("‘?!’ Bob said.", "It was named “?!”", "?!", (0, 1)),
        ):
            pieces = (spoken, written)
            text = "\n".join(pieces[i] for i in order)
            with self.subTest(text=text):
                analysis = next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=False))
                reading = pq.classify_lexical_quote_regions(text, analysis)
                rows = [region for region in reading["regions"] if region["text"] == target]
                expected = ({"type": "SPOKEN", "text": target},
                            {"type": "NARRATOR", "text": target, "quote_role": "LEXICAL_QUOTE"})
                self.assertEqual([expected[i] for i in order], rows)

    def test_a_speech_with_marks_inside_it_does_not_move_a_later_ellipsis(self):
        """The row of such a speech leaves the inner marks out, so its text is not in the chunk as it stands."""
        for speech in ("‘He said “run” and ran,’ she said.", "‘It was named “…”.’"):
            chunk = f"{speech} ‘…’ Bob said.\nIt was named “…”"
            analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=False))
            rows = pq.classify_lexical_quote_regions(chunk, analysis)["regions"]
            self.assertEqual([("SPOKEN", None), ("NARRATOR", "LEXICAL_QUOTE")],
                             [(row["type"], row.get("quote_role")) for row in rows if row["text"] == "…"])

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
        # A narrated row can omit the marks around a title. Its words still locate the next ellipsis.
        chunk = "It was named “…” once. ‘…’ Bob said. It was named “…”"
        analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=False))
        analysis = replace(analysis, regions=_read("-It was named … once.", "+…", "-Bob said. It was named", "+…"))
        rows = pq.classify_lexical_quote_regions(chunk, analysis)["regions"]
        self.assertEqual(["NARRATOR", "SPOKEN", "NARRATOR", "NARRATOR"], [row["type"] for row in rows])

    def test_silent_character_cleanup_leaves_double_quotes_alone(self):
        chunk = SILENT_TAG.replace("‘", "“").replace("’", "”")
        analysis = next(pq.iter_chunk_quote_analyses([chunk], style=""))
        self.assertEqual([(chunk.index("“"), chunk.index("”"), "SPOKEN")], analysis.get("auto_quote_spans"))

    def test_a_pair_must_end_inside_the_possessive_window(self):
        text = "‘The dogs’ “bones” fell,’"
        end = text.index("”")
        for limit, expected in ((end, False), (end + 1, True)):
            self.assertEqual(expected, marks._needs_possessive_lookahead(text, text.index("’"), 0, limit, {}))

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


JOINED = "‘He said “run” and ran.\n\nThen we left,’ she said. “Fine,” Ma said."
# `+` is a SPOKEN row and `-` a NARRATOR row: the split of JOINED before #3191, and a reply that the live gate takes now.
OLD_SPLIT = ("-‘He said", "+run", "-and ran.\n\nThen we left,’ she said.", "+Fine,", "-Ma said.")
NEW_REPLY = ("+He said “run” and ran.\n\nThen we left,", "-she said.", "+Fine,", "-Ma said.")
MARKS, REPLY = "quote_presegmented", "clean"
SILENT_TAG = "Bob sa\u00adid, ‘now,’ and left.\n\nTitle Hero earned."
SILENT_NARRATED = ("-Bob sa\u00adid,", "-now,", "-and left.\n\nTitle Hero earned.")
# The gate took a long reply that lost one word.
RAIN = " ".join(["The rain fell on the road to the old mill."] * 8)
LOST_WORD = ("-" + RAIN.replace("old ", "", 1),)
# (mode, chunks, rows, labels) of saves that the version right before #3191, #3245 and #4525 resumed.
OLDER_SAVES = (
    *((mode, [JOINED], [OLD_SPLIT], [MARKS]) for mode in ("lexical", "auto", "quotes")),
    *(("llm", [JOINED], [OLD_SPLIT], [label]) for label in ("compact", REPLY)),
    ("quotes", [f"— ‘Go!’ — said Bob.\n\n{JOINED}"], [("-— ‘Go!’ — said Bob.\n\n‘He said", *OLD_SPLIT[1:])], [MARKS]),
    ("auto", ["Bob asked her ‘Ready?’ and sa\u00adid, ‘now.’"], [("-Bob asked her", "+Ready?", "-and sa\u00adid, now.")], [REPLY]),
    ("auto", [SILENT_TAG], [SILENT_NARRATED], [REPLY]),
    ("lexical", ["Bob sa\u00adid, ‘now’ and left. “Fine,” Ma said."],
     [("-Bob sa\u00adid, ‘now’ and left.", "+Fine,", "-Ma said.")], [MARKS]),
    ("lexical", ["She said, “We wait", "until dawn.” Bob sa\u00adid, ‘now,’ and left."],
     [("-She said,", "+We wait"), ("+until dawn.”", "-Bob sa\u00adid,", "-‘now,’ and left.")],
     ["quote_presegmented_continuation", REPLY]),
    ("lexical", ["— Hello!\n‘Go!’ Bob said.\nIt was named “Go!”"],
     [("-— Hello!", "-Go!", "-Bob said.\nIt was named", "+Go!")], [MARKS]),
    ("llm", [f"— ‘Go!’ — said Bob.\n\n{JOINED}"],
     [("-‘Go!’ said Bob. ‘He said", "+run", "-and ran. Then we left,’ she said.", "+Fine,", "-Ma said.")], ["compact"]),
    # Auto reads one part of these chunks on its own: behind a turn that runs in, before one that runs out, and between pauses.
    ("auto", ["He waited. «…", "?» ‘We wait.\n\n‘Go", "now,’ he said. Bob sa\u00adid, ‘now,’ and left."],
     [("+He waited. «…",), ("+?»", "+We wait.", "+Go"), ("+now,", "-he said. Bob sa\u00adid,", "-now,", "-and left.")], [REPLY] * 3),
    ("auto", ["He waited. «…", "?» Bob sa\u00adid, ‘now,’ and left. ‘We wait.\n\n‘Go", "now,’ he said."],
     [("+He waited. «…",), ("+?", "-Bob sa\u00adid,", "-now,", "-and left.", "+We wait.", "+Go"), ("+now,", "-he said.")], [REPLY] * 3),
    ("auto", ["He waited. ‘…", "?’ I heard the cry “Turn back!” twice. Bob sa\u00adid, ‘now,’ and left."],
     [("-He waited.", "+…"), ("+?", "-I heard the cry", "+Turn back!", "-twice. Bob sa\u00adid,", "-now,", "-and left.")], [REPLY] * 2),
    # So does the gate, between two speeches and behind a turn that runs in.
    *((mode, ["“We wait here,", "” he said.\n\nShe wrote “go” and left.\n\n‘He ran.\n\nThen he said “run,”’ she said. “Fine,” Ma said."],
       [("+We wait here,",), ("-he said.", "-She wrote go and left. He ran.", "-Then he said", "+run,", "-she said.", "+Fine,", "-Ma said.")],
       ["quote_presegmented_continuation", REPLY]) for mode in ("auto", "lexical")),
    ("llm", ["«We wait here,", f"» he said. {JOINED}"], [("+We wait here,",), ("-he said.", *OLD_SPLIT)], [REPLY] * 2),
)
WAYS = (("counted", True, True), ("uncounted", True, False), ("unlabelled", False, False))


def _flip(rows, index):
    return (*rows[:index], ("-" if rows[index][0] == "+" else "+") + rows[index][1:], *rows[index + 1:])


class JoinedSpeechTests(unittest.TestCase):
    """The gate takes a speech over a blank line in the forms in which it takes the same speech in one paragraph (#3191)."""

    def test_every_mode_takes_the_whole_speech_and_refuses_the_split_inside_it(self):
        speeches = (("He said “run” and ran.", "Then we left,", ("-‘He said", "+run", "-and ran. Then we left,’ she said.")),
                    ("He ran.", "Then he said “run,”", ("-‘He ran. Then he said", "+run,", "-’ she said.")))
        fine = (" “Fine,” Ma said.", ("+Fine,", "-Ma said."))
        for (first, second, split), (before, lead, lead_rows, (tail, tail_rows)), mode in itertools.product(speeches, (
                ([], "", (), fine),
                (["“We wait here,"], "” he said.\n\n", ("-he said.",), fine),  # the chunk starts with the closer alone
                (["“We wait here."], "“Then we go,” he said.\n\n", ("+Then we go,", "-he said."), ("", ())),
        ), MODES):
            chunks = [*before, f"{lead}‘{first}\n\n{second}’ she said.{tail}"]
            with self.subTest(chunk=chunks[-1], mode=mode):
                for speech in ([f"+{first} {second}"], [f"+{first}\n\n{second}"], [f"+{first}", f"+{second}"]):
                    self.assertTrue(_passes(chunks, (*lead_rows, *speech, "-she said.", *tail_rows), mode), speech)
                self.assertFalse(_passes(chunks, (*lead_rows, *split, *tail_rows), mode))

    def test_a_number_inside_it_or_a_silent_character_behind_it_does_not_split_it(self):
        number = JOINED.replace("run”", "in 1984”")  # A mark behind a number can also be an inch mark.
        for mode in ("auto", "lexical"):
            self.assertTrue(_passes([number], ("+He said “in 1984” and ran.\n\nThen we left,", *NEW_REPLY[1:]), mode))
            self.assertFalse(_passes([number], ("-‘He said", "+in 1984", *OLD_SPLIT[2:]), mode))
        for tag, mode in itertools.product(("she sa\u00adid.", "whis\u2060pered Ann."), MODES):
            with self.subTest(tag=tag, mode=mode):  # No comma, so the tag alone ends the speech.
                chunk = JOINED.replace("left,’ she said.", f"left’ {tag}")
                self.assertTrue(_passes([chunk], ("+He said “run” and ran.\n\nThen we left", f"-{tag}", *NEW_REPLY[2:]), mode))
                self.assertFalse(_passes([chunk], (*OLD_SPLIT[:2], f"-and ran.\n\nThen we left’ {tag}", *OLD_SPLIT[3:]), mode))

    def test_auto_takes_it_behind_a_turn_that_runs_into_the_chunk(self):
        chunks = ["He waited. «…", "?» ‘We wait.\n\n‘Go", f"now,’ he said. {JOINED}"]
        lead = ("+now,", "-he said.")
        for speech in (NEW_REPLY[:1], ("+He said “run” and ran.", "+Then we left,")):
            self.assertTrue(_passes(chunks, (*lead, *speech, *NEW_REPLY[1:]), "auto"), speech)
        for rows in ((*lead, *OLD_SPLIT), ("+now,", "-he said. ‘He said “run” and ran.\n\nThen we left,’ she said.", *NEW_REPLY[2:])):
            self.assertFalse(_passes(chunks, rows, "auto"), rows)
        # The only independent double pair can be on the other side of the cut.
        before = "“Then we go,” he said. "
        after = JOINED.split(" “Fine,”")[0]
        rest = _analyze_quote_remainder(before + after, len(before), {"chunk_quote_context": {"earlier_reading": False}}, True)
        self.assertEqual(_read("+He said run and ran.\n\nThen we left,", "-she said."), rest["regions"])

    def test_a_system_message_cannot_take_both_paragraphs_of_a_speech(self):
        for gap, mode, tag, kept in itertools.product(
                (" ", "\n\n", "\r\n\r\n"), ("auto", "lexical", "llm"), ("NARRATOR", "SYSTEM", None), (True, False)):
            chunk = JOINED.replace("\n\n", gap)
            params = _get_params(mode)
            params.model_system = True
            policy = get_segment_auto_quote_policy(params)
            analysis = next(pq.iter_chunk_quote_analyses([chunk], auto_quote_roles=policy, style=""))
            body = NEW_REPLY[0][1:].replace("\n\n", " ")
            message = f"‘{body}’" if kept else body
            rows = ([dict(type="SYSTEM", text=message), dict(type=tag, text="she said.")] if tag else
                    [dict(type="SYSTEM", text=message + " she said.")])
            rows.extend(_read(*NEW_REPLY[2:]))
            # A single-paragraph message drops its own delimiters and keeps internal quotation marks.
            valid = gap == " " and kept == (tag is None)
            with self.subTest(gap=gap, mode=mode, tag=tag, kept=kept):
                self.assertEqual(valid, worker.validate_segment_for_params(chunk, rows, params, analysis)["passed"])
                for counts in ([len(rows)], None):
                    self.assertEqual(valid, pq.is_completed_prefix_matching(
                        get_model_system_rows(rows), [chunk], 1, segment_controls=vars(params), auto_quote_roles=policy,
                        model_system=True, quote_resolutions=worker.get_step1_quote_resolutions([chunk], vars(params), 1),
                        resolutions=[REPLY], segment_chunk_counts=counts))

    def test_a_tag_after_the_second_paragraph_names_the_outer_speaker(self):
        first, last = "He shouted “fire” at us.", "Nobody came,"
        source = f"‘{first}\n\n{last}’ Tom said. “Fine,” Ma said."
        names = ["TOM", "MA", "BOB"]
        for speech in ((f"+{first}\n\n{last}",), (f"+{first}", f"+{last}")):
            rows = _read(*speech, "-Tom said.")
            proof, _ = pq.get_attribution_tag_proofs(rows, source, names)
            self.assertEqual({len(speech) - 1: "TOM"}, {i: item["speaker"] for i, item in proof.items()})
            tag = proof[len(speech) - 1]
            self.assertEqual((0, source.index("’")), (tag["opener_offset"], tag["closing_offset"]))
            self.assertEqual("Tom", source[slice(*tag["name_bounds"])])
        for rows in (_read(f"+{last}"), _read(f"-{first}", f"+{last}"), _read("+fire")):
            self.assertEqual(({}, {}), pq.get_attribution_tag_proofs(rows, source, names))

    @given(gap=st.sampled_from(("\n\n", "\r\n\r\n", "\n \t\n")), pair=st.sampled_from(("‘’", "''")),
           count=st.integers(min_value=0, max_value=15))
    @example(gap="\n\n", pair="‘’", count=0)
    @example(gap="\n\n", pair="‘’", count=12)
    def test_a_character_keeps_both_paragraphs_after_attribution(self, gap, pair, count):
        first = "He said “run” and ran" + " up the road" * count + "."
        last = "Then we left" + " in the rain" * count + ","
        chunk = f"{pair[0]}{first}{gap}{last}{pair[1]} she said. “Fine,” Ma said."
        rows = (f"+{first}", f"+{last}", *NEW_REPLY[1:])
        self.assertTrue(_passes([chunk], rows, "auto"))
        book = chunk + "\n\n" + "“Yes.” " * 6
        voices = ["ADA", "ADA", "NARRATOR", "MA", "NARRATOR"]
        entries = get_named_from_answer(_read(*rows), [{"speaker": voice} for voice in voices])
        result = apply_dialogue_map(entries, book)
        self.assertEqual(voices, [row["speaker"] for row in result["entries"]])
        self.assertEqual([True, True, False, True, False], [row.get("spoken") for row in result["entries"]])
        self.assertEqual([], result["narration_changes"])

    def test_the_map_requires_one_character_and_a_complete_joined_speech(self):
        book = JOINED + "\n\n" + "“Yes.” " * 6
        first = dict(text="He said “run” and ran.", speaker="ADA")
        last = dict(text="Then we left,", speaker="ADA")
        for rows in ([dict(first, speaker="BOB"), last], [dict(first, type="NARRATOR"), last],
                     [dict(first, text="He said “run”"), last], [first, dict(last, text="Then we")],
                     [first, dict(last, text="Then we left,’ she said.")], [first, dict(last, text="Missing."), last],
                     [dict(first, speaker="UNKNOWN"), dict(last, speaker="UNKNOWN")], [last]):
            with self.subTest(rows=rows):
                result = apply_dialogue_map(rows, book)
                self.assertEqual("NARRATOR", result["entries"][-1]["speaker"])
                self.assertEqual("ADA", last["speaker"])

    def test_only_the_current_reading_joins_the_paragraphs(self):
        """The cuts of a book and earlier checkpoints still read these chunks as before."""
        for chunk, old, new in (
                (JOINED, OLD_SPLIT, ("+He said run and ran.\n\nThen we left,", *NEW_REPLY[1:])),
                ("‘He said “run” and ran.\n\n— Then we left,’ she said. “Fine,” Ma said.",  # this dash opens no turn
                 ("-‘He said", "+run", "-and ran.", "+Then we left,", "-’ she said.", "+“Fine,” Ma said."),
                 ("+He said run and ran.\n\n— Then we left,", *NEW_REPLY[1:]))):
            for options, rows in (({"earlier_reading": False}, new), ({}, old), *(
                    ({"earlier_reading": False, name: True}, old)
                    for name in ("before_post_carry", "before_asked_her", "before_paragraph_join"))):
                with self.subTest(chunk=chunk, options=options):
                    self.assertEqual(_read(*rows), [{"type": region["type"], "text": region["text"]} for region in
                                                    pq.analyze_outer_quote_regions(chunk, **options)["regions"]])

    def test_skip_saves_the_whole_speech_where_the_model_fails(self):
        """The gate of the same run asks for this split, so Skip has to save it (#2700, #3215)."""
        speech = ("+He said run and ran.\n\nThen we left,", "-she said.")
        for (chunk, rows), mode in itertools.product((
                (JOINED, (*speech, *NEW_REPLY[2:])),
                ("“Fine,” Ma said. ‘He said “run” and ran.\n\nThen we left’ she said.", (*NEW_REPLY[2:], speech[0][:-1], speech[1])),
        ), ("auto", "lexical", "llm")):
            with self.subTest(chunk=chunk, mode=mode):
                harness, path, _ = recovery.RecoveryRouteTests._failed(self, chunk, mode)
                response = harness.api("post", "/api/generate_script/skip", {"chunk": 1})
                self.assertEqual(200, response.status_code, response.text)
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(_read(*rows), saved["segmented"])
                self.assertTrue(_resumes(chunk, saved["segmented"], mode, *saved["resolutions"]))


class OlderSaveTests(unittest.TestCase):
    """A book that stopped before #3191, #3245 and #4525 goes on with the rows it has."""

    def check_save(self, expected, mode, chunks, saved, labels, ways=WAYS):
        for way, has_labels, counted in ways:
            with self.subTest(mode=mode, chunk=chunks[-1][:40], labels=labels, way=way):
                self.assertEqual(expected, _resumes_book(
                    chunks, saved, mode, labels if has_labels else None, counted=counted))

    def test_a_save_from_before_these_fixes_resumes_with_its_own_rows_only(self):
        for mode, chunks, saved, labels in OLDER_SAVES:
            last = saved[-1]
            self.check_save(True, mode, chunks, saved, labels)
            self.check_save(False, mode, chunks, [*saved[:-1], _flip(last, len(last) - 1)], labels)
            self.check_save(False, mode, chunks, [*saved[:-1], last[:-1]], labels)
            self.check_save(False, mode, chunks, [*saved[:-1], (*last[:-1], last[-1] + " Gone.")], labels)
            if mode != "quotes":  # A run without the model loses no word.
                chunks, labels = [*chunks, RAIN], [*labels, REPLY]
                self.check_save(True, mode, chunks, [*saved, LOST_WORD], labels)
                self.check_save(False, mode, chunks, [*saved[:-1], _flip(last, len(last) - 1), LOST_WORD], labels)

    def test_a_save_that_a_later_version_went_on_with_resumes(self):
        rain = "The rain fell.", ("-The rain fell.",)
        for mode, new, labels, (between, middle) in (
                *((mode, NEW_REPLY, [*first, REPLY], line) for mode in ("lexical", "auto") for first in (
                    (MARKS, REPLY), ("resumed", "resumed"))  # the later version fills in the labels that a save does not have
                  for line in (rain, (RAIN, LOST_WORD))),
                ("quotes", ("+He said run and ran.\n\nThen we left,", *NEW_REPLY[1:]), [MARKS, "quote_forced", MARKS], rain)):
            chunks = [JOINED, between, JOINED]
            self.check_save(True, mode, chunks, [OLD_SPLIT, middle, new], labels, WAYS[:2])
            self.check_save(False, mode, chunks, [OLD_SPLIT, middle, _flip(new, 0)], labels, WAYS[:2])
            self.check_save(False, mode, chunks, [_flip(OLD_SPLIT, 1), middle, new], labels, WAYS[:2])
        # The marks settle the first chunk in both versions, each with its own split (#4525).
        title = ("-— Hello!", "-...", "-Bob said.\nIt was named", "+...")
        self.check_save(True, "lexical", ["— Hello!\n‘...’ Bob said.\nIt was named “...”", JOINED],
                        [title, NEW_REPLY], [MARKS, REPLY], WAYS[:2])

    def test_uncounted_saves_do_not_retry_the_book_at_each_changed_chunk(self):
        new = ("+He said run and ran.\n\nThen we left,", *NEW_REPLY[1:])
        for count in (4, 12):
            with patch.object(prefix, "_matches_completed_prefix", wraps=prefix._matches_completed_prefix) as match:
                damaged = (*OLD_SPLIT[:-1], "-Mai said.")
                self.check_save(False, "quotes", [JOINED] * count, [OLD_SPLIT] * (count - 1) + [damaged],
                                [MARKS] * count, WAYS[1:2])
                self.assertEqual(1, match.call_count)
                shortened = (*OLD_SPLIT[:-1], "-M said.")
                self.check_save(False, "quotes", [JOINED] * count, [OLD_SPLIT] * (count - 1) + [shortened],
                                [MARKS] * count, WAYS[1:2])
                self.assertLessEqual(match.call_count, 3)
            for cut in (1, count // 2, count - 1):
                self.check_save(True, "quotes", [JOINED] * count, [OLD_SPLIT] * cut + [new] * (count - cut),
                                [MARKS] * count, WAYS[1:2])
        # A model reply with a missing word leaves the row cuts unknown.
        for mode in ("auto", "lexical"):
            chunks = [JOINED, RAIN, JOINED, JOINED]
            self.check_save(True, mode, chunks, [OLD_SPLIT, LOST_WORD, OLD_SPLIT, NEW_REPLY],
                            [MARKS, REPLY, MARKS, REPLY], WAYS[1:2])
        # Auto fills in missing labels on restart. Only the older build can supply the unlabelled split.
        self.check_save(True, "auto", chunks, [OLD_SPLIT, LOST_WORD, OLD_SPLIT, NEW_REPLY],
                        ["resumed", REPLY, "resumed", REPLY], WAYS[1:2])
        self.check_save(False, "auto", chunks, [OLD_SPLIT, LOST_WORD, NEW_REPLY, OLD_SPLIT],
                        ["resumed", REPLY, REPLY, "resumed"], WAYS[1:2])

    def test_a_cut_pause_keeps_the_reading_of_its_save(self):
        for older, expected in ((True, OLD_SPLIT), (False, ("+He said run and ran.\n\nThen we left,", *NEW_REPLY[1:]))):
            context = {"earlier_reading": False, "before_paragraph_join": older}
            reading = _get_uncut_reading("?’ " + JOINED, "", "", "?’ ", "", None, {"chunk_quote_context": context})
            self.assertEqual(_read(*expected), reading["regions"])

    def test_a_restart_from_the_checkpoint_asks_for_no_new_proof(self):
        """This save has no labels, so nothing shows that the short line without "old" was a near miss of the model."""
        records = [{"text": JOINED}, {"text": "The rain fell on the old road."}]
        save = {"stage": "segment", "chunks_done": 2, "segmented": _read(*OLD_SPLIT, "-The rain fell on the road.")}
        self.assertIsNone(worker.get_interrupted_checkpoint_cut(records, save, vars(_get_params("llm"))))

    def test_a_silent_character_in_a_tag_has_the_older_rule_only_in_a_save(self):
        """#3245: an edited save with the narrated row is the same file as an older one, so a resume cannot refuse it."""
        for chunk, narrated, spoken in (
                (SILENT_TAG, SILENT_NARRATED, _flip(SILENT_NARRATED, 1)),
                ("Bob asked her ‘Ready?’ and sa\u00adid, ‘now.’", ("-Bob asked her", "+Ready?", "-and sa\u00adid, now."),
                 ("-Bob asked her", "+Ready?", "-and sa\u00adid,", "+now."))):
            for silent in ("\u00ad", "\u2060"):
                text, older, now, wrong = (
                    [part.replace("\u00ad", silent) for part in parts] for parts in ([chunk], narrated, spoken, _flip(spoken, 0)))
                self.assertFalse(_passes(text, older, "auto"))
                self.assertTrue(_passes(text, now, "auto"))
                self.assertFalse(_passes(text, wrong, "auto"))
                self.check_save(True, "auto", text, [older], [REPLY])
                self.check_save(True, "auto", text, [now], [REPLY])
                self.check_save(False, "auto", text, [now], [MARKS], WAYS[:2])  # the marks never settled this chunk
                self.check_save(False, "auto", text, [wrong], [REPLY])
            # Without the silent character no version narrated the speech.
            text, older = ([part.replace("\u00ad", "") for part in parts] for parts in ([chunk], narrated))
            self.assertFalse(_passes(text, older, "auto"))
            self.check_save(False, "auto", text, [older], [REPLY])

    def check_run(self, labels, chunk, rows, **settings):
        """Only with these `labels` does a save of this chunk resume in an Auto run with these settings."""
        controls = {"segmentation": "auto", "auto_quote_roles": True, **settings}
        settled = worker.get_step1_quote_resolutions([chunk], controls, 1)
        for label in (REPLY, MARKS):
            with self.subTest(rows=rows, label=label):
                self.assertEqual(label in labels, pq.is_completed_prefix_matching(
                    rows, [chunk], 1, segment_controls=controls, auto_quote_roles=True, model_system="model_system" in settings,
                    quote_resolutions=settled, resolutions=[label], segment_chunk_counts=[len(rows)]))

    def test_a_save_with_a_system_row_resumes_with_the_older_rule(self):
        """The gate reads such a chunk again without the marks of that row, and only then does #3245 find the tag."""
        head = "[Quest: «The Trail]"
        chunk = f"{head}\n\nBob asked her ‘Ready?’ and sa\u00adid, ‘now.’"
        for kinds, labels in (("-+--", [REPLY]), ("-+-+", [REPLY]), ("++--", []), ("-++-", [])):
            rows = [kind + text for kind, text in zip(kinds, ("Bob asked her", "Ready?", "and sa\u00adid,", "now."), strict=True)]
            self.check_run(labels, chunk, [{"type": "SYSTEM", "text": head}, *_read(*rows)], model_system=True)
        # A stray single mark in the message can hide the tag without leaving an unverified carry.
        head = "[Notice: ‘West]"
        chunk = f"{head} Bob asked her ‘Ready?’ and sa\u00adid, ‘now.’"
        rows = [dict(type="SYSTEM", text=head), *_read("-Bob asked her", "+Ready?", "-and sa\u00adid,", "-now.")]
        self.check_run([REPLY], chunk, rows, model_system=True)

    def test_a_save_of_a_book_with_single_quote_marks_resumes_with_the_older_rule(self):
        for chunk, rows, labels in (
                (SILENT_TAG, SILENT_NARRATED, [REPLY]), (SILENT_TAG, _flip(SILENT_NARRATED, 1), [REPLY, MARKS]),
                ("‘now’ sa\u2060id Bob.", ("-‘now’", "-sa\u2060id Bob."), [REPLY, MARKS])):
            self.check_run(labels, chunk, _read(*rows), quotation_style="‘’")

    def test_rows_that_no_version_saved_do_not_resume(self):
        """A version from before #3244 did not have the reading of #3191 or #4525, so the two readings do not mix."""
        two = "‘He said “run” and ran.\n\nThen we left!’ she said. ‘Go home,’ he said.\n\n“Fine,” Ma said."
        kept = ("+‘He said", "+“run”", "+and ran.\n\nThen we left!’", "-she said.", "+‘Go home,’", "-he said.", "+“Fine,”", "-Ma said.")
        for chunk, rows in ((two, kept), ("‘…’ Bob said.\nIt was named \"…\"", ("+‘…’", "-Bob said.\nIt was named \"…\""))):
            self.assertFalse(_passes([chunk], rows, "lexical"))
            for label in (MARKS, REPLY):
                self.check_save(False, "lexical", [chunk], [rows], [label])
        reply = ("+He said “run” and ran.\n\nThen we left!", "-she said.", "+Go home,", "-he said.", "+Fine,", "-Ma said.")
        self.assertTrue(_passes([two], reply, "lexical"))
        self.check_save(True, "lexical", [two], [reply], [REPLY], WAYS[:2])
        # The version that saved no labels took the split of the marks in Lexical, and never a reply like these.
        for chunk, rows in ((JOINED, NEW_REPLY), ("‘Go!’ Bob said.\n\nIt was named “Go!”\n\nHe left.",
                                                  ("+Go!", "-Bob said.\n\nIt was named “Go!”\n\nHe left."))):
            self.check_save(True, "lexical", [chunk], [rows], [REPLY], WAYS[:2])
            self.check_save(False, "lexical", [chunk], [rows], [REPLY], WAYS[2:])
        # So no later version went on with a save that has no labels.
        self.check_save(False, "lexical", [JOINED] * 2, [OLD_SPLIT, NEW_REPLY], [MARKS, REPLY], WAYS[2:])
        # Main read the dash line and the split of the speech together.
        line = "-—He left. 'Go!'—said Paul."
        self.assertFalse(_passes([f"{line[1:]}\n\n{JOINED}"], (line, *NEW_REPLY), "lexical"))
        self.check_save(False, "lexical", [f"{line[1:]}\n\n{JOINED}"], [(line, *NEW_REPLY)], [REPLY])

    def test_no_other_roles_resume_beside_a_speech_that_goes_on_in_a_new_paragraph(self):
        chunk = "‘He said “run” and ran.\n\nThen we left,’ she said.\n“He said ‘run’ and ran.\n\n“Then we left,” Ma said."
        end = ("+He said ‘run’ and ran.", "+Then we left,", "-Ma said.")
        for rows in ((*OLD_SPLIT[:3], *end), (*NEW_REPLY[:2], *end)):
            self.check_save(True, "auto", [chunk], [rows], [REPLY])
            for index in range(len(rows)):
                self.check_save(False, "auto", [chunk], [_flip(rows, index)], [REPLY])

    def test_a_carried_lexical_speech_keeps_the_roles_of_the_joined_turn(self):
        for separator, ending in itertools.product((" ", "\n\n"), ("left,", "left", "left.")):
            chunks = ["“We wait here.", f"“Then we go,” he said.{separator}"
                      f"‘He said “run” and ran.\n\nThen we {ending}’ she said. ‘Go home,’ he said."]
            head = ("+“Then we go,”", "-he said.")
            tail = ("-she said.", "+‘Go home,’", "-he said.")
            labels = ["quote_presegmented_continuation", REPLY]
            right = (*head, f"+‘He said “run” and ran.\n\nThen we {ending}’", *tail)
            wrong = (*head, "+‘He said", "+“run”", "-and ran.", f"-Then we {ending}’", *tail)
            self.check_save(True, "lexical", chunks, [("+We wait here.",), right], labels)
            self.check_save(False, "lexical", chunks, [("+We wait here.",), wrong], labels)

    def test_a_call_without_the_settings_of_the_run_still_takes_the_older_split(self):
        for rows, resumes in ((OLD_SPLIT, True), (_flip(OLD_SPLIT, 1), False)):
            self.assertEqual(resumes, pq.is_completed_prefix_matching(_read(*rows), [JOINED], 1, auto_quote_roles=True))

    def test_the_cuts_between_the_chunks_of_a_book_stay_where_they_were(self):
        """A save names its chunks by their text, so a moved cut would refuse it."""
        book = "The clerks set the papers aside. " * 17 + (
            "‘He said “run” and ran. The dogs barked. Nora hurried past the Rev. Green. We left\n\n"
            "then,’ she said. “Fine,” Ma said.")
        self.assertEqual([601, 41, 33], [len(record["text"]) for record in split_into_chunk_records(
            book, 630, relocate_source_cuts=True)])
        for mode in ("auto", "lexical"):
            self.assertEqual([601, 41, 33], [len(record["text"]) for record in worker.get_segment_chunk_records(
                book, 630, LLMGenParams(segmentation=mode), relocate_source_cuts=True)])
