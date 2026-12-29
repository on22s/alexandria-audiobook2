"""Step 1 distinguishes a possible speech continuation from a written quotation."""
import sys
import unittest

from hypothesis import example, given, strategies as st

import dialogue_spans as ds
import pass_quality as pq
import three_pass_generate as tp
from tests import hypothesis_profile  # noqa: F401
from tests.test_issue_3938_monotonic_role_match import _auto_params, _llm_params, _stub_client


def _rows(*parts):
    return [{"type": role, "text": text} for role, text in parts]


def _params(mode):
    params = _auto_params()
    params.segmentation = mode
    params.quotation_style = ""
    return params


_COMMA_TAGS = (
    ("Да,", "ответил Кейн,", "чувствуя холод."),
    ("Да,", "ответил Кейн,", "и вышел."),
    ("Да!", "ответил Кейн,", "чувствуя холод."),
    ("Да?", "спросил Кейн,", "хмурясь."),
    ("Oui,", "répondit-il,", "en souriant."),
    ("Oui !", "répondit-il,", "en souriant."),
    ("Oui ?", "demanda-t-il,", "inquiet."),
    ("Sí,", "dijo Ana,", "sonriendo."),
    ("¡Sí!", "dijo Ana,", "sonriendo."),
    ("Tak,", "powiedział Jan,", "uśmiechając się."),
    ("Sì,", "disse Marco,", "sorridendo."),
    ("Yes,", "said Jo,", "smiling."),
    ("Yes!", "said Jo,", "smiling."),
    ("Why?", "asked Jo,", "frowning."),
    ("Well…", "whispered Jo,", "backing away."),
    ("Well...", "muttered Jo,", "stepping back."),
    ("Yes,", "he said,", "I will."),
    ("I heard him shout “Go!”", "said Jo,", "smiling."),
    ("I heard him say “Yes,”", "said Jo,", "smiling."),
    ("I heard him say “Well...”", "said Jo,", "reading “Emma.”"),
    ("I cried « Au feu ! »", "dit Paul,", "en riant."),
    ("Он крикнул «Стой!»", "сказал Кейн,", "хмурясь."),
)


class DashTagTailTests(unittest.TestCase):
    @given(st.sampled_from(_COMMA_TAGS), st.sampled_from(("—", "–")),
           st.sampled_from((" ", "\t", "\xa0", "\u202f")), st.sampled_from(("auto", "lexical")))
    @example(_COMMA_TAGS[0], "—", " ", "auto")
    @example(_COMMA_TAGS[1], "—", " ", "lexical")
    @example(_COMMA_TAGS[2], "—", " ", "auto")
    @example(_COMMA_TAGS[5], "—", " ", "lexical")
    @example(_COMMA_TAGS[13], "—", " ", "auto")
    @example(_COMMA_TAGS[14], "—", " ", "auto")
    @example(_COMMA_TAGS[15], "—", " ", "auto")
    @example(_COMMA_TAGS[17], "—", " ", "auto")
    @example(_COMMA_TAGS[18], "—", " ", "lexical")
    @example(_COMMA_TAGS[19], "—", " ", "auto")
    @example(_COMMA_TAGS[20], "—", " ", "lexical")
    @example(_COMMA_TAGS[21], "—", " ", "auto")
    def test_only_the_comma_tail_can_take_either_role(self, parts, dash, gap, mode):
        opening, tag, tail = parts
        source = gap.join((dash, opening, tag, tail))
        params = _params(mode)
        analysis = tp.get_segment_analysis(source, params)
        self.assertEqual((None, None), tp.quote_regions_decision(mode, source, analysis))
        tail_start = len(source) - len(tail)
        self.assertEqual([(tail_start, len(source), False)], analysis.get("reply_ranges"))
        self.assertEqual([opening, tail], [source[a:b] for a, b in ds.spoken_spans(source, "dash_lines")])

        def passes(rows):
            return pq.get_segment_chunk_quality(source, rows, analysis, params)["passed"]

        for role in ("NARRATOR", "SPOKEN"):
            self.assertTrue(passes(_rows(("SPOKEN", opening), ("NARRATOR", tag), (role, tail))))
        self.assertTrue(passes(_rows(("SPOKEN", opening), ("NARRATOR", f"{tag} {tail}"))))
        self.assertFalse(passes(_rows(("NARRATOR", opening), ("NARRATOR", tag), ("SPOKEN", tail))))
        self.assertFalse(passes(_rows(("SPOKEN", opening), ("SPOKEN", tag), ("NARRATOR", tail))))

    @given(st.sampled_from((
        ("That do?", "he asked,", "turning."),
        ("Look out!", "she cried,", "running."),
        ("Well…", "he muttered,", "stepping back."),
        ("Well...", "she whispered,", "backing away."),
        ("Really?", "they replied,", "smiling."),
        ("Ebbene!", "ella disse,", "eccolo!"),
    )), st.sampled_from(("—", "–")), st.sampled_from(("", " ", "\t", "\xa0", "\u202f")),
        st.sampled_from(("auto", "lexical")))
    @example(("That do?", "he asked,", "turning."), "—", "", "auto")
    @example(("That do?", "he asked,", "turning."), "—", "", "lexical")
    @example(("That do?", "he asked,", "turning."), "—", " ", "auto")
    @example(("Look out!", "she cried,", "running."), "—", "", "auto")
    @example(("Well…", "he muttered,", "stepping back."), "—", "", "auto")
    @example(("Well...", "she whispered,", "backing away."), "–", "", "lexical")
    @example(("Ebbene!", "ella disse,", "eccolo!"), "—", " ", "auto")
    def test_terminal_pronoun_tags_defer_the_comma_tail_spaced_or_unspaced(self, parts, dash, open_gap, mode):
        opening, tag, tail = parts
        source = f"{dash}{open_gap}{opening} {tag} {tail}"
        params = _params(mode)
        analysis = tp.get_segment_analysis(source, params)
        self.assertEqual((None, None), tp.quote_regions_decision(mode, source, analysis))
        tail_start = len(source) - len(tail)
        self.assertEqual([(tail_start, len(source), False)], analysis.get("reply_ranges"))
        self.assertEqual([opening, tail], [source[a:b] for a, b in ds.spoken_spans(source, "dash_lines")])

        def passes(rows):
            return pq.get_segment_chunk_quality(source, rows, analysis, params)["passed"]

        narrated = _rows(("SPOKEN", opening), ("NARRATOR", f"{tag} {tail}"))
        for role in ("NARRATOR", "SPOKEN"):
            self.assertTrue(passes(_rows(("SPOKEN", opening), ("NARRATOR", tag), (role, tail))))
        self.assertTrue(passes(narrated))
        self.assertFalse(passes(_rows(("SPOKEN", f"{opening} {tag} {tail}"))))
        self.assertFalse(passes(_rows(("NARRATOR", opening), ("NARRATOR", tag), ("SPOKEN", tail))))
        self.assertFalse(passes(_rows(("SPOKEN", opening), ("SPOKEN", tag), ("NARRATOR", tail))))
        if mode == "auto":
            saved = tp.segment_chunk_adaptively(
                _stub_client([narrated]), "stub", source, params,
                quote_analysis=analysis, resolution_sink=[])
            self.assertEqual(narrated, saved)

    def test_terminal_pronoun_tags_cover_bare_modified_and_negative_controls(self):
        # Bare period and end-of-line tags split cleanly on both unspaced and spaced dashes.
        for source, expected in (
                ("—Will you tell me now? he asked.",
                 _rows(("SPOKEN", "Will you tell me now?"), ("NARRATOR", "he asked."))),
                ("— Will you tell me now? he asked.",
                 _rows(("SPOKEN", "Will you tell me now?"), ("NARRATOR", "he asked."))),
                ("—That do? he asked",
                 _rows(("SPOKEN", "That do?"), ("NARRATOR", "he asked"))),
                ("— È lui! ella esclamò.",
                 _rows(("SPOKEN", "È lui!"), ("NARRATOR", "ella esclamò.")))):
            with self.subTest(bare=source):
                analysis = tp.get_segment_analysis(source, _params("auto"))
                self.assertEqual((expected, "quote_presegmented"),
                                 tp.quote_regions_decision("auto", source, analysis))

        # Period tag with continuation defers only the trailing clause.
        continued = "—Did I say so? he asked. Well? Why does it matter?"
        analysis = tp.get_segment_analysis(continued, _params("auto"))
        self.assertTrue(analysis.get("unverified_dash"))
        self.assertEqual((None, None), tp.quote_regions_decision("auto", continued, analysis))
        self.assertTrue(pq.validate_segment_quality(
            continued,
            _rows(("SPOKEN", "Did I say so?"), ("NARRATOR", "he asked."),
                  ("SPOKEN", "Well? Why does it matter?")),
            quote_analysis=analysis)["passed"])
        self.assertFalse(pq.validate_segment_quality(
            continued, _rows(("SPOKEN", continued[1:])), quote_analysis=analysis)["passed"])

        # Adverb- or phrase-modified pronoun tags defer without over-splitting speech.
        for source, speech, tag in (
                ("—Back inside! he said sternly.", "Back inside!", "he said sternly."),
                ("—Look here! he said in a calm voice, smiling.",
                 "Look here!", "he said in a calm voice, smiling.")):
            with self.subTest(modified=source):
                analysis = tp.get_segment_analysis(source, _params("auto"))
                self.assertTrue(analysis.get("unverified_dash"))
                self.assertEqual((None, None), tp.quote_regions_decision("auto", source, analysis))
                self.assertEqual([source[1:]], [source[a:b] for a, b in ds.spoken_spans(source, "dash_lines")])
                self.assertTrue(pq.validate_segment_quality(
                    source, _rows(("SPOKEN", speech), ("NARRATOR", tag)), quote_analysis=analysis)["passed"])

        # Credit range still attaches when a terminal pronoun comma tag narrates a title.
        titled = "—That do? he asked, reading “Emma.”"
        titled_analysis = tp.get_segment_analysis(titled, _params("auto"))
        self.assertEqual(["he asked, reading “Emma.”"],
                         [titled[a:b] for a, b in titled_analysis.get("dash_credit_ranges", ())])

        # Echo questions, non-third-person pronouns, and capitalized new sentences stay speech.
        for spoken in ("—What! he asked?", "—Really? she cried!", "—Wait! I asked, turning.",
                       "—Wait! you asked, turning.", "—Wait! He asked, turning.",
                       "—Wait! Mary asked, turning."):
            with self.subTest(spoken=spoken):
                parts, ambiguous = ds.split_dash_line(spoken, 1, len(spoken))
                self.assertFalse(ambiguous)
                self.assertEqual([("SPOKEN", spoken[1:].strip())], [(k, spoken[a:b]) for k, a, b in parts])

    def test_a_credit_range_names_only_a_narrated_row_with_its_whole_quotation(self):
        for source, credits in (
                ("— Go, — said Jo. — I read “Emma.”", []),
                ("— I said “Go!” — said Jo.", []),
                ("— Yes, he said, reading “Emma.”", ["he said, reading “Emma.”"]),
                ("— I heard “Go!” said Jo, reading “Emma.”", ["said Jo, reading “Emma.”"])):
            for mode in ("auto", "lexical"):
                with self.subTest(source=source, mode=mode):
                    analysis = tp.get_segment_analysis(source, _params(mode))
                    self.assertEqual(credits, [source[a:b] for a, b in analysis.get("dash_credit_ranges", ())])

    def test_a_reply_that_narrates_quoted_turns_is_split_back_into_speech(self):
        source = "— “Go!” — said Jo. — “Stay!”"
        params = _llm_params()
        params.quotation_style = ""
        saved = tp.segment_chunk_adaptively(
            _stub_client([_rows(("NARRATOR", source[2:]))]), "stub", source, params,
            quote_analysis=tp.get_segment_analysis(source, params), resolution_sink=[])
        self.assertEqual(_rows(("SPOKEN", "Go!"), ("NARRATOR", "— said Jo. —"), ("SPOKEN", "Stay!")), saved)

    def test_next_tag_and_next_line_still_have_to_match(self):
        source = "— Yes, he said, I will, she added.\r\n— Come here, said Ada."
        rows = _rows(("SPOKEN", "Yes,"), ("NARRATOR", "he said, I will,"),
                     ("NARRATOR", "she added."), ("SPOKEN", "Come here,"), ("NARRATOR", "said Ada."))
        analysis = pq.analyze_outer_quote_regions(source, auto_quote_roles=True)
        self.assertEqual([(source.index("I will"), source.index(", she") + 1, False)], analysis.get("reply_ranges"))
        self.assertTrue(pq.validate_segment_quality(source, rows, quote_analysis=analysis)["passed"])
        for index in (2, 3, 4):
            wrong = rows.copy()
            wrong[index] = dict(rows[index], type="NARRATOR" if index == 3 else "SPOKEN")
            self.assertFalse(pq.validate_segment_quality(source, wrong, quote_analysis=analysis)["passed"])

    def test_dashes_and_an_explicitly_quoted_opening_settle_the_tag(self):
        for source in ("— Yes, said Jo.", "— Yes, — said Jo, smiling — go on.",
                       "— Yes, he said — go on.", "— “Yes,” he said, smiling.",
                       "—“Yes”, — said Jo, “stay,” — he said.",
                       "— Yes, — said Jo, — go on.",
                       "— « Va ! », Paul a répondu. « Salut ! »",
                       "— “Go!” said Jo. “and stay,” she added, “with me.”",
                       "— I heard him say “Yes,” said Jo, “and he went.”"):
            with self.subTest(source=source):
                analysis = tp.get_segment_analysis(source, _params("auto"))
                self.assertEqual("quote_presegmented", tp.quote_regions_decision("auto", source, analysis)[1])
        source = "— Yes, said Jo, — go on."
        analysis = tp.get_segment_analysis(source, _params("auto"))
        self.assertTrue(analysis["unverified_dash"])
        self.assertNotIn("reply_ranges", analysis)

    def test_mask_distinguishes_the_first_quote_from_an_embedded_one(self):
        for pad in ("", " ", "\u202f"):
            first = f"—{pad}« Va ! » Paul a répondu."
            nested = f"—{pad}Quand j’ai dit « Non », Paul a répondu."
            continued = f"—{pad}« Va ! », Paul a répondu. « Salut ! »"
            for line, expected in ((first, ["« Va ! »", "Paul a répondu."]),
                                   (continued, ["« Va ! »,", "Paul a répondu.", "« Salut ! »"]),
                                   (nested, [nested[1:].strip()])):
                parts, _ = ds.split_dash_line(line, 1, len(line))
                self.assertEqual(expected, [line[a:b] for _, a, b in parts])

    @given(st.sampled_from(("read the sign.", "reads the old sign.", "read the notice by the door.",
                            "the sign read.", "read the placard.", "read the signs.",
                            "read these notices.", "read the brass plate.", "read the stone tablet.",
                            "read the sign on a post.", "read the sign above his door.",
                            "read the sign, faded with rain.", "read the sign from the gate.",
                            "read the dispatches.", "read the stories.", "the signs by her door read.",
                            "read the king’s letter.", "read his every letter.", "read the many signs.",
                            "read the several old notices.", "read the no entry sign.", "read the this-way sign.",
                            "read the No Smoking sign.", "read the No smoking sign.", "read the NO entry sign.",
                            "read both her letters.", "read both these signs.", "both her letters read.",
                            "read the This Way Up label.", "the This Way Up label read.",
                            "read the old warning sign.", "read the smiling king’s letter.",
                            "read the guest book.", "read the guard house sign.")),
           st.sampled_from(("!", "?", ".", "")), st.sampled_from(("", " “Come in!”")))
    @example("read the sign.", "!", "")
    @example("read the signs.", "!", "")
    @example("read the sign on a post.", "!", "")
    @example("read the sign, faded with rain.", "!", "")
    @example("read the sign from the gate.", "!", "")
    @example("read the brass plate.", "!", "")
    @example("read the brass plates.", "!", "")
    @example("read the stone tablet.", "!", "")
    @example("read the king’s letter.", "!", "")
    @example("read his every letter.", "!", "")
    @example("read the many signs.", "!", "")
    @example("read the several old notices.", "!", "")
    @example("read the no entry sign.", "!", "")
    @example("read the this-way sign.", "!", "")
    @example("read the No Smoking sign.", "!", "")
    @example("read the No smoking sign.", "!", "")
    @example("read the NO entry sign.", "!", "")
    @example("read both her letters.", "!", "")
    @example("read both these signs.", "!", "")
    @example("both her letters read.", "!", "")
    @example("read the This Way Up label.", "!", "")
    @example("the This Way Up label read.", "!", "")
    @example("read the old warning sign.", "!", "")
    @example("read the smiling king’s letter.", "!", "")
    @example("read the guest book.", "!", "")
    @example("read the guard house sign.", "!", "")
    def test_written_words_stay_in_the_tag_between_real_speeches(self, predicate, stop, ending):
        sentence = f"said Jo. “Welcome{stop}” {predicate}"
        source = f"— “Go!” {sentence}{ending}"
        truth = _rows(("SPOKEN", "“Go!”"), ("NARRATOR", sentence))
        wrong = _rows(("SPOKEN", "“Go!”"), ("NARRATOR", "said Jo."),
                      ("SPOKEN", f"“Welcome{stop}”"), ("NARRATOR", predicate))
        if ending:
            truth.extend(_rows(("SPOKEN", ending.strip())))
            wrong.extend(_rows(("SPOKEN", ending.strip())))
        analysis = tp.get_segment_analysis(source, _params("auto"))
        self.assertEqual((truth, "quote_presegmented"), tp.quote_regions_decision("auto", source, analysis))
        self.assertTrue(pq.validate_segment_quality(source, truth, quote_analysis=analysis)["passed"])
        self.assertFalse(pq.validate_segment_quality(source, wrong, quote_analysis=analysis)["passed"])

    def test_human_readers_and_separate_commands_keep_their_speech(self):
        for predicate in ("read Jo.", "read the guard.", "read the sign painter.", "read the sign aloud.",
                          "read the guard by the sign.", "read aloud the sign.", "read the sign to the children.",
                          "read the sign with a smile.", "read the note in a whisper.",
                          "read the sign from a distance.", "read the guard below his sign.",
                          "read the guard beneath his sign.",
                          "read the sign’s owner.", "The sign read something else.",
                          "Read the sign.", "said the man beside the sign."):
            with self.subTest(predicate=predicate):
                source = f"— “Go!” said Jo. “Welcome!” {predicate}"
                rows = _rows(("SPOKEN", "“Go!”"), ("NARRATOR", "said Jo."),
                             ("SPOKEN", "“Welcome!”"), ("NARRATOR", predicate))
                analysis = tp.get_segment_analysis(source, _params("auto"))
                self.assertEqual((rows, "quote_presegmented"), tp.quote_regions_decision("auto", source, analysis))

    @given(st.sampled_from(("boy", "old guard")),
           st.sampled_from(("holding", "wearing", "without", "BELOW", "Beneath")),
           st.sampled_from(("his", "her", "its", "my", "your", "our", "their", "this", "that", "these", "those",
                            "some", "any", "each", "both", "HIS")),
           st.sampled_from(("book", "badge", "signs")), st.booleans())
    @example("boy", "holding", "his", "book", False)
    @example("guard", "wearing", "its", "badge", True)
    @example("man", "without", "these", "signs", False)
    @example("man", "holding", "some", "signs", False)
    @example("boy", "holding", "HIS", "book", False)
    @example("guard", "BELOW", "his", "sign", False)
    @example("guard", "BELOW", "old", "sign", False)
    def test_the_words_a_reader_holds_do_not_read_themselves(self, reader, link, determiner, noun, subject_first):
        phrase = f"the {reader} {link} {determiner} {noun}"
        predicate = f"{phrase} read." if subject_first else f"read {phrase}."
        source = f"— “Go!” said Jo. “Welcome!” {predicate}"
        rows = _rows(("SPOKEN", "“Go!”"), ("NARRATOR", "said Jo."),
                     ("SPOKEN", "“Welcome!”"), ("NARRATOR", predicate))
        analysis = tp.get_segment_analysis(source, _params("auto"))
        self.assertEqual((rows, "quote_presegmented"), tp.quote_regions_decision("auto", source, analysis))

    @given(st.sampled_from((
        "the boy holding books",
        "the old guard holding books",
        "the captain holding dispatches",
        "the boy HOLDING books",
        "the guard holding Jo’s sign",
        "the figure holding Jo’s sign",
        "the boy carrying many books",
        "the figure carrying many books",
        "the man holding no sign",
        "the figure holding no sign",
        "the figure holding This Book",
        "the boy who held books",
        "the figure who held books",
        "the boy WHO held books",
        "the man without signs",
        "the boy WITHOUT books",
        "the man handed his note",
        "the boy given HIS book",
        "the figure given its badge",
        "the boy holding both her letters",
    )), st.booleans())
    @example("the boy holding books", False)
    @example("the boy holding books", True)
    @example("the guard holding Jo’s sign", False)
    @example("the figure holding Jo’s sign", False)
    @example("the boy carrying many books", False)
    @example("the figure carrying many books", False)
    @example("the man holding no sign", False)
    @example("the figure holding no sign", False)
    @example("the figure holding This Book", False)
    @example("the boy who held books", False)
    @example("the figure who held books", False)
    @example("the boy WHO held books", False)
    @example("the man without signs", False)
    @example("the old guard holding books", False)
    @example("the captain holding dispatches", False)
    @example("the boy HOLDING books", False)
    @example("the man handed his note", False)
    @example("the boy given HIS book", False)
    @example("the figure given its badge", False)
    @example("the boy holding both her letters", False)
    def test_postmodified_human_readers_keep_their_speech(self, phrase, subject_first):
        predicate = f"{phrase} read." if subject_first else f"read {phrase}."
        source = f"— “Go!” said Jo. “Welcome!” {predicate}"
        rows = _rows(("SPOKEN", "“Go!”"), ("NARRATOR", "said Jo."),
                     ("SPOKEN", "“Welcome!”"), ("NARRATOR", predicate))
        analysis = tp.get_segment_analysis(source, _params("auto"))
        self.assertEqual((rows, "quote_presegmented"), tp.quote_regions_decision("auto", source, analysis))

    def test_masking_many_inner_quotes_scans_a_linear_amount_of_text(self):
        # Count the size of the strings passed to strip, including slices of
        # the mask, which is a plain str even when the input subclasses str.
        line = "— I heard " + "“Go” and " * 400 + "“Stay” — said Jo."
        scanned = 0

        def count(frame, event, function):
            nonlocal scanned
            if event == "c_call" and function.__name__ in ("strip", "lstrip", "rstrip"):
                scanned += len(function.__self__)

        before = sys.getprofile()
        try:
            sys.setprofile(count)
            parts, ambiguous = ds.split_dash_line(line, 1, len(line))
        finally:
            sys.setprofile(before)
        self.assertFalse(ambiguous)
        self.assertEqual([("SPOKEN", line[2:-11]), ("NARRATOR", "said Jo.")],
                         [(kind, line[a:b]) for kind, a, b in parts])
        self.assertLess(scanned, 8 * len(line))
