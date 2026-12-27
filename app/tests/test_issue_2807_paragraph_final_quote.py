"""#2807: a closing quote printed as an opening quote at the end of a paragraph.

Synthetic text only (Rule 27).
"""
import contextlib
import io
import json
import time
import unittest
from types import SimpleNamespace

import generate_script
import pass_quality as pq
import three_pass_generate as tp
from dialogue_spans import dash_line_unverified_ranges
from generate_script import LLMGenParams
from script_preflight import find_seam_duplicate_narration
from validation_reporting import get_text_fingerprint
import sylphiette_segment_step


PLAN = "parse_agreement_quote_roles_bounded_splits"
# The issue's repro: `Encore.“` should have been `Encore.”`.
TYPO = ("The crowd called out “Bravo,” and “Encore.“\n\n"
        "The singer bowed and left the stage. The lights went down over the hall.\n\n"
        "The usher waited by the door until the last of the guests had gone.\n\n"
        "“We close at ten,” Mara said.")
TYPO_MARK = TYPO.index("“\n\n")
NARRATION = ("The singer bowed and left the stage. The lights went down over the hall.\n\n"
             "The usher waited by the door until the last of the guests had gone.")
def narrator(text):
    return {"type": "NARRATOR", "text": text}


def spoken(text):
    return {"type": "SPOKEN", "text": text}


TYPO_REPLY = [narrator("The crowd called out"), spoken("Bravo,"), narrator("and"), spoken("Encore."),
              narrator(NARRATION), spoken("We close at ten,"), narrator("Mara said.")]
def auto_params():
    params = LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
    params.auto_quote_roles = tp.get_auto_quote_policy(PLAN)
    return params


def analyze(text, **kwargs):
    return pq.analyze_outer_quote_regions(text, auto_quote_roles=tp.get_segment_auto_quote_policy(auto_params()),
                                          **kwargs)


def validate(text, entries, analysis=None):
    return tp.validate_segment_for_params(text, entries, auto_params(),
                                          quote_analysis=analysis if analysis is not None else analyze(text))


def codes(report):
    return [(finding["code"], finding.get("entry_number")) for finding in report["findings"]]


class ParagraphFinalCloserTests(unittest.TestCase):
    """F1: the walkers read the misprinted mark as the speech's closer."""

    def test_the_issue_repro_closes_the_speech_at_the_mark(self):
        analysis = analyze(TYPO)
        self.assertFalse(analysis.get("auto_quote_unverified"))
        self.assertEqual(TYPO_REPLY[:5] + [spoken("We close at ten,"), narrator("Mara said.")],
                         [{"type": r["type"], "text": r["text"]} for r in analysis["regions"]])
        self.assertNotEqual("auto_quote_unverified", tp.quote_regions_decision(
            "auto", TYPO, analysis, True, True, auto_quote_roles=tp.get_segment_auto_quote_policy(auto_params()),
            with_reason=True)[2])
        report = validate(TYPO, TYPO_REPLY, analysis)
        self.assertTrue(report["passed"], report["findings"])

    def test_a_reply_that_voices_the_narration_is_now_rejected(self):
        # Main accepted this reply: it copies the walker's misreading.
        voiced = TYPO_REPLY[:4] + [spoken(part) for part in NARRATION.split("\n\n")] + TYPO_REPLY[5:]
        self.assertEqual([("quote_region_misclassified", 5), ("quote_region_misclassified", 6)],
                         codes(validate(TYPO, voiced)))

    def test_both_pairings_close_at_the_mark(self):
        encore = TYPO.index("“Encore")
        for continuations in (None, []):
            with self.subTest(continuations=continuations):
                intervals = pq._paired_quote_intervals(TYPO, 0, len(TYPO), continuations)
                self.assertIn((encore, TYPO_MARK), intervals)
        self.assertTrue(pq.is_paragraph_final_closer(TYPO, TYPO_MARK))

    def test_only_that_shape_reads_as_a_closer(self):
        rejected = {
            "no sentence end before it": "She said “Encore,“\n\nThe lights went down.",
            "a space before it": "She said “Encore. “\n\nThe lights went down.",
            "text after it in the paragraph": "She said “Encore.“ The lights went down.\n\nLater.",
            "no blank line after it, as at a chunk cut": "She said “Encore.“",
            "blank line at end of text": "She said “Encore.“\n\n",
            "three line breaks at end of text": "She said “Encore.“\n\n\n",
            "a single line break after it": "She said “Encore.“\nThe lights went down.",
        }
        for label, text in rejected.items():
            with self.subTest(label):
                self.assertFalse(pq.is_paragraph_final_closer(text, text.rindex("“")))
        self.assertFalse(pq.is_paragraph_final_closer("She said “Encore.”\n\nThen.", 9))

        accepted = {
            "CRLF blank line": "She said “Encore.“\r\n\r\nThe lights went down.",
            "tab whitespace": "She said “Encore.“\t\n\t\nThe lights went down.",
            "question mark": "She called “Encore?“\n\nThe lights went down.",
            "exclamation mark": "She called “Encore!“\n\nThe lights went down.",
            "ellipsis": "She called “Encore…“\n\nThe lights went down.",
            "no later curly mark": "She said “Encore.“\n\nThe lights went down.",
        }
        for label, text in accepted.items():
            with self.subTest(label):
                self.assertTrue(pq.is_paragraph_final_closer(text, text.rindex("“")))

        with self.subTest("nested quote stays unclosed"):
            nested = "“He said “Go.“\n\nThe lights went down.\n\n“Wait,” she added.”"
            self.assertIsNone(pq._paired_quote_intervals(nested, 0, len(nested)))
            nested_analysis = analyze(nested)
            self.assertTrue(nested_analysis.get("auto_quote_unverified"))
            # W2: closing at depth 2 in analyze_outer_quote_regions would end
            # the outer speech early and turn `"The lights went down."` into NARRATOR.
            self.assertIn(("SPOKEN", "The lights went down."),
                          [(r["type"], r["text"]) for r in nested_analysis["regions"]])

    def test_the_mark_stays_an_opener_when_a_closer_ends_the_next_paragraph(self):
        # The speech runs on into the next paragraph, which a `”` closes.
        text = "Tom called out, “Go home.“\n\nAnd do not come back,” he added."
        self.assertFalse(pq.is_paragraph_final_closer(text, text.index("“\n\n")))
        regions = [(r["type"], r["text"]) for r in analyze(text)["regions"]]
        self.assertIn(("SPOKEN", "And do not come back,"), regions)
        self.assertEqual(("NARRATOR", "he added."), regions[-1])

    def test_the_closer_search_has_no_length_limit(self):
        # #2824: a continued speech of 500 characters still ends with the `”`
        # that keeps the paragraph-final mark an opener.
        speech = "And do not come back until the rain has stopped and the roads are dry again, " * 7
        self.assertGreater(len(speech), 500)
        text = f"Tom called out, “Go home.“\n\n{speech.strip()}” he added."
        self.assertFalse(pq.is_paragraph_final_closer(text, text.index("“\n\n")))

    def test_a_mark_opening_the_next_paragraph_is_read_as_the_next_mark(self):
        # A10: the search for the next mark starts at the next paragraph's first character.
        text = "Tom called out, “Go home.“\n\n“And do not come back,” he added."
        self.assertTrue(pq.is_paragraph_final_closer(text, text.index("“\n\n")))
        analysis = analyze(text)
        self.assertFalse(analysis.get("auto_quote_unverified"))
        self.assertEqual([("NARRATOR", "Tom called out,"), ("SPOKEN", "Go home."),
                          ("SPOKEN", "And do not come back,"), ("NARRATOR", "he added.")],
                         [(r["type"], r["text"]) for r in analysis["regions"]])

    def test_an_inch_mark_after_the_paragraph_is_not_a_closer(self):
        text = "Tom called out, “Go home.“\n\nThe board was 6” wide. “Stay,” Mara said."
        self.assertTrue(pq.is_paragraph_final_closer(text, text.index("“\n\n")))

    def test_the_repair_splits_a_narrator_row_at_the_mark(self):
        """The repair split reads the mark as the walkers do (Rule 15)."""
        reply = [narrator("The crowd called out “Bravo,” and “Encore.“"), *TYPO_REPLY[4:]]
        answer = json.dumps(reply, ensure_ascii=False)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **_: SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=answer), finish_reason="stop")], usage=None))))
        with contextlib.redirect_stdout(io.StringIO()):
            rows = tp.segment_chunk(client, "stub", TYPO, auto_params(), max_retries=0,
                                    quote_analysis=analyze(TYPO))
        self.assertEqual(TYPO_REPLY, [{"type": row["type"], "text": row["text"]} for row in rows])

    def test_the_repair_helper_requires_every_verbatim_copy_and_matching_opener(self):
        # Copy 1 is mid-paragraph, copy 2 is paragraph-final: not every copy qualifies (R1).
        row = "She called “Encore.“"
        mark = row.rindex("“")
        chunk = f"{row} The lights went down.\n\n{row}\n\nLater."
        self.assertFalse(sylphiette_segment_step._is_row_mark_paragraph_final_closer(chunk, row, mark))
        # The same copies in the other order: the later copy is checked too.
        chunk = f"{row}\n\nThe lights went down.\n\n{row} The usher left.\n\nLater."
        self.assertFalse(sylphiette_segment_step._is_row_mark_paragraph_final_closer(chunk, row, mark))
        self.assertTrue(sylphiette_segment_step._is_row_mark_paragraph_final_closer(f"{row}\n\nLater.\n\n{row}\n\nEnd.", row, mark))
        # A reworded row absent from the chunk is never treated as a closer (R2).
        self.assertFalse(sylphiette_segment_step._is_row_mark_paragraph_final_closer(TYPO, "She called “Brava.“", mark))
        # A `“` inside a row opened by straight `"` must not close the `"` speech (R3).
        straight_chunk = 'He read "Encore.“\n\nLater." aloud.'
        answer = json.dumps([narrator(straight_chunk)], ensure_ascii=False)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **_: SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=answer), finish_reason="stop")], usage=None))))
        with contextlib.redirect_stdout(io.StringIO()):
            rows = sylphiette_segment_step._call_segment(
                client, "stub", straight_chunk, "sys", straight_chunk, auto_params(),
                "test", 0, None, validate=lambda entries: {"passed": True, "findings": []})
        self.assertEqual([narrator("He read"), spoken("Encore.“\n\nLater."), narrator("aloud.")],
                         [{"type": item["type"], "text": item["text"]} for item in rows])


class UnverifiedRowPositionTests(unittest.TestCase):
    """M1: a row is left to the model by where it is, not by its words."""

    def test_a_dash_tail_exempts_only_the_rows_inside_it(self):
        # The tail of the first line says "nothing", which held `no` as a substring.
        text = "— Wait — she said nothing at all.\n\n— No, répondit-il."
        reply = [spoken("Wait"), narrator("she said nothing at all."), narrator("No,"), narrator("répondit-il.")]
        analysis = pq.analyze_outer_quote_regions(text)
        self.assertTrue(analysis.get("unverified_dash"))
        self.assertEqual([("quote_region_misclassified", 3)],
                         codes(pq.validate_segment_quality(text, reply, quote_analysis=analysis)))
        # Rows inside the tail stay the model's. It may split the tail, or keep
        # the break dash on its row.
        for reply in ([spoken("Wait"), spoken("she said"), narrator("nothing at all."),
                       spoken("No,"), narrator("répondit-il.")],
                      [spoken("Wait"), narrator("— she said nothing at all."), spoken("No,"),
                       narrator("répondit-il.")]):
            with self.subTest(reply=reply):
                report = pq.validate_segment_quality(text, reply, quote_analysis=analysis)
                self.assertTrue(report["passed"], report["findings"])

    def test_a_tail_row_with_another_apostrophe_form_stays_exempt(self):
        # L1: the source prints `‘` as the apostrophe; the reply types `'`.
        text = "— Wait — she said. I don‘t know.\n\n— No, répondit-il."
        reply = [spoken("Wait"), narrator("she said."), spoken("I don't know."), spoken("No,"),
                 narrator("répondit-il.")]
        report = pq.validate_segment_quality(text, reply, quote_analysis=pq.analyze_outer_quote_regions(text))
        self.assertTrue(report["passed"], report["findings"])

    def test_a_phrase_the_tail_repeats_is_placed_after_the_rows_before_it(self):
        text = "— Wait — she said we close at ten.\n\n— We close at ten, répondit-il."
        reply = [spoken("Wait"), narrator("she said we close at ten."), narrator("We close at ten,"),
                 narrator("répondit-il.")]
        analysis = pq.analyze_outer_quote_regions(text)
        self.assertEqual([("quote_region_misclassified", 3)],
                         codes(pq.validate_segment_quality(text, reply, quote_analysis=analysis)))

    def test_the_position_rule(self):
        source = "Mara said nothing at all. No, he said. Mara said nothing."
        tail = [(0, source.index(" No,"))]
        rows = [narrator("Mara said nothing at all."), narrator("No,"), narrator("he said."),
                narrator("Mara said nothing."), narrator("—")]
        # Row 4's words are also in the tail, but it comes after rows 2 and 3.
        # A row with no words is exempt, as before.
        self.assertEqual({1, 5}, pq._get_unverified_entry_numbers(source, rows, tail))
        # A row that reaches outside the tail is checked in full.
        self.assertEqual(set(), pq._get_unverified_entry_numbers(
            source, [narrator("Mara said nothing at all. No,")], tail))
        # A row the source does not hold is checked in full.
        self.assertEqual(set(), pq._get_unverified_entry_numbers(source, [narrator("Mara said all.")], tail))
        # Case and the apostrophe's form do not move a row.
        source = "Mara said she don’t know. No, he said."
        self.assertEqual({1}, pq._get_unverified_entry_numbers(
            source, [narrator("MARA SAID SHE DON'T KNOW.")], [(0, source.index(" No,"))]))
        # L1: every apostrophe form folds, on either side, and a dropped one too.
        for source_word, row_word in (("don‘t", "don't"), ("don`t", "don't"), ("don´t", "don't"),
                                      ("don’t", "dont"), ("dont", "don’t"), ("donʼt", "don't")):
            with self.subTest(source=source_word, row=row_word):
                source = f"Mara said she {source_word} know. No, he said."
                self.assertEqual({1}, pq._get_unverified_entry_numbers(
                    source, [narrator(f"Mara said she {row_word} know.")], [(0, source.index(" No,"))]))

    def test_the_position_rule_at_its_edges(self):
        # M6: a tail that ends on a word holds a row that ends with it.
        text = "— Wait — she said. Then she left\n\n— No, he said."
        rows = [spoken("Wait"), narrator("she said."), narrator("Then she left"), spoken("No,"),
                narrator("he said.")]
        ranges = dash_line_unverified_ranges(text)
        self.assertEqual(["Then she left"], [text[low:high] for low, high in ranges])
        self.assertEqual({3}, pq._get_unverified_entry_numbers(text, rows, ranges))
        # M8: a row is placed once, at its first position after the rows before it.
        text = "— No, he said.\n\n— Wait — she said no more."
        rows = [spoken("No,"), narrator("he said."), spoken("Wait"), narrator("she said no more.")]
        self.assertEqual({4}, pq._get_unverified_entry_numbers(text, rows, dash_line_unverified_ranges(text)))
        with self.subTest("a placed row outside every tail moves the cursor too"):
            # #2823: "She said" must land in the second tail, after "he said.",
            # not on the first line's "she said.".
            text = "— Wait — she said. Then he left\n\n— No — he said. She said nothing"
            rows = [spoken("Wait"), narrator("she said. Then he left"), spoken("No"), narrator("he said."),
                    spoken("She said"), narrator("nothing")]
            analysis = pq.analyze_outer_quote_regions(text)
            self.assertEqual({5, 6}, pq._get_unverified_entry_numbers(text, rows, dash_line_unverified_ranges(text)))
            report = pq.validate_segment_quality(text, rows, quote_analysis=analysis)
            self.assertTrue(report["passed"], report["findings"])

    def test_a_row_that_cannot_be_placed_stops_at_its_first_unequal_word(self):
        # #2825: a whole-chunk row with one altered word, starting with a word
        # every line holds, costs about as much as the row that matches.
        line = "— Wait — she said. Then the man went back to the house and the dog followed him to the door"
        text = "\n\n".join(line for _ in range(1500))
        ranges = dash_line_unverified_ranges(text)
        start = text.index("the man")
        timings = {}
        for label, row in (("matching", text[start:]), ("altered", text[start:].replace("door", "gate", 1))):
            began = time.perf_counter()
            pq._get_unverified_entry_numbers(text, [narrator(row)], ranges)
            timings[label] = time.perf_counter() - began
        # Main took about 50 times as long for the altered row.
        self.assertLess(timings["altered"], 5 * timings["matching"] + 0.05, timings)

    def test_words_compare_no_looser_than_normalize_text(self):
        # N1: main's `normalize_text` joins words that only punctuation
        # separates, and lowercases without casefolding.
        checked = {
            "a space where the source glues": ("сказала она.Пойдём. Нет.", "сказала она. Пойдём."),
            "glued where the source has a space": ("she said. Then she left. No.", "she said.Then she left."),
            "ß against SS": ("sagte sie zur Straße. Nein.", "sagte sie zur STRASSE."),
        }
        for label, (source, row) in checked.items():
            with self.subTest(label):
                tail = [(0, source.rindex(" "))]
                self.assertEqual(set(), pq._get_unverified_entry_numbers(source, [narrator(row)], tail))
        # A row may still start or end where the source glues words together.
        source = "she said—no more. Then he left. No."
        rows = [narrator("she said—"), narrator("no more. Then he left.")]
        self.assertEqual({1, 2}, pq._get_unverified_entry_numbers(source, rows, [(0, source.rindex(" "))]))
        source = "sagte sie zur Straße. Nein."
        self.assertEqual({1}, pq._get_unverified_entry_numbers(
            source, [narrator("SAGTE SIE ZUR STRAßE.")], [(0, source.rindex(" "))]))
        # As on main: a line break is whitespace, and a hyphen joins one word.
        exempt = {
            "a line break where the row has a space": ("she said.\nThen she left. No.", "she said. Then she left."),
            "a hyphenated word written fused": ("a well-known man came. No.", "a wellknown man came."),
        }
        for label, (source, row) in exempt.items():
            with self.subTest(label):
                self.assertEqual({1}, pq._get_unverified_entry_numbers(
                    source, [narrator(row)], [(0, source.rindex(" "))]))


class DuplicateMessageTests(unittest.TestCase):
    """F3: the finding says what it counted."""

    SOURCE = "Mara waited by the door. Tom waited by the door."
    REPLY = [narrator("Mara waited"), narrator("by the door."), narrator("by the door. Tom waited by the door.")]

    def test_the_message_names_the_phrase_and_both_counts(self):
        finding, = find_seam_duplicate_narration(self.SOURCE, self.REPLY, source_narration_text=self.SOURCE)
        self.assertEqual({"phrase": "by the door", "display_phrase": "by the door", "source_occurrences": 2,
                          "output_occurrences": 3}, finding["details"])
        self.assertEqual('The phrase "by the door" appears 3 times in narration rows but 2 times in the '
                         'source narration; remove the extra copy near a split seam or inside one entry.',
                         finding["message"])

    def test_a_quoted_term_is_still_called_one(self):
        source = "At the gate stood the [Silver Knight]. He waited there quietly."
        reply = [narrator("At the gate stood the [Silver Knight]."), narrator("Silver Knight"),
                 narrator(". He waited there quietly.")]
        finding, = find_seam_duplicate_narration(source, reply, role_specific=False)
        self.assertEqual("silver knight", finding["details"]["phrase"])
        self.assertEqual('The quoted term "Silver Knight" appears 2 times in the rows but once in the source; '
                         'remove the extra copy near a split seam or inside one entry.', finding["message"])

    def test_a_plain_phrase_uses_source_casing_in_the_message(self):
        source = "Mara waited by the West Gate. Tom waited by the West Gate."
        reply = [narrator("Mara waited"), narrator("by the West Gate."),
                 narrator("by the West Gate. Tom waited by the West Gate.")]
        finding, = find_seam_duplicate_narration(source, reply, source_narration_text=source)
        self.assertEqual("by the west gate", finding["details"]["phrase"])
        self.assertEqual('The phrase "by the West Gate" appears 3 times in narration rows but 2 times in the '
                         'source narration; remove the extra copy near a split seam or inside one entry.',
                         finding["message"])

    def test_the_message_shows_the_phrase_as_the_source_narration_spells_it(self):
        # N3: casing and spacing come from the first source spelling.
        cases = {
            "line break and double space in the source": (
                "Mara waited by the West\nGate. Tom waited by the West  Gate.",
                [narrator("Mara waited"), narrator("by the West Gate."),
                 narrator("by the West Gate. Tom waited by the West Gate.")], {}, "by the West Gate"),
            "the first of two quoted spellings": (
                "At the gate stood the [Silver Knight]. Later the [SILVER KNIGHT] left.",
                [narrator("At the gate stood the [Silver Knight]."), narrator("Silver Knight"),
                 narrator(". Later the [SILVER KNIGHT] left.")], {"role_specific": False}, "Silver Knight"),
            "a phrase that ends the source": (
                "Mara waited there. Tom waited by the West Gate",
                [narrator("Mara waited there. Tom waited"), narrator("by the West Gate"),
                 narrator("by the West Gate")], {}, "by the West Gate"),
            "the narration's spelling, not the speech's": (
                '"Meet me by the west gate," she said. Mara waited by the West Gate. Tom waited by the West Gate.',
                [narrator("Mara waited"), narrator("by the West Gate."),
                 narrator("by the West Gate. Tom waited by the West Gate.")],
                {"source_narration_text": "she said. Mara waited by the West Gate. Tom waited by the West Gate."},
                "by the West Gate"),
        }
        for label, (source, reply, options, shown) in cases.items():
            with self.subTest(label):
                if options.get("role_specific", True):
                    options = {"source_narration_text": source, **options}
                finding, = find_seam_duplicate_narration(source, reply, **options)
                self.assertEqual(shown, finding["message"].split('"')[1])

    def test_the_rejection_line_logs_the_phrase_and_counts(self):
        report = pq.validate_segment_quality(self.SOURCE, self.REPLY)
        index = [finding["code"] for finding in report["findings"]].index("source_unsupported_duplicate")
        line = generate_script.get_rejection_evidence_lines(report)[index]
        self.assertTrue(line.endswith(f' phrase={get_text_fingerprint("by the door")} '
                                      'source_occurrences=2 output_occurrences=3'), line)
        self.assertIn("check=source_unsupported_duplicate entry=3 ", line)

    def test_the_rejection_line_spells_the_phrase_as_the_message_does(self):
        # N4: the log and the message both show the source casing.
        source = "Mara waited by the West Gate. Tom waited by the West Gate."
        reply = [narrator("Mara waited"), narrator("by the West Gate."),
                 narrator("by the West Gate. Tom waited by the West Gate.")]
        report = pq.validate_segment_quality(source, reply)
        index = [finding["code"] for finding in report["findings"]].index("source_unsupported_duplicate")
        self.assertIn('"by the West Gate"', report["findings"][index]["message"])
        line = generate_script.get_rejection_evidence_lines(report)[index]
        self.assertTrue(line.endswith(f' phrase={get_text_fingerprint("by the West Gate")} '
                                      'source_occurrences=2 output_occurrences=3'), line)


if __name__ == "__main__":
    unittest.main()
