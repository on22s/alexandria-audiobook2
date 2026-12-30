"""Step 1 distinguishes a possible speech continuation from a written quotation."""
import sys
import unittest
from unittest import mock

from hypothesis import example, given, strategies as st

import aisha_dash_dialogue as ad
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


# Each subject is synthetic. The last two are speech with the shape of a tag (`Enough said.`, `Least said, soonest mended.`).
_NOUN_TAGS = (
    ("Mary", "asked"), ("Mr Hale", "said"), ("Mr. Hale", "said"), ("A. B. O’Dell", "cried"), ("the editor", "cried"),
    ("a voice", "whispered"), ("his sharp voice", "said"), ("Mary and the editor", "shouted"),
    ("old Tom Reed’s quiet voice", "answered"), ("old Tom Reed and the editor", "said"),
    ("Enough", "said"), ("Least", "said"),
)
_NOUN_TAG_OPENINGS = ("About the boatman?", "Drink!", "Well…", "Well...", "Go home, I beg you!")

# (speech, tag, resumed speech)
_RESUMED = (
    ("Shakespeare?", "he said.", "I seem to know the name."),
    ("Shakespeare,", "he said.", "I seem to know the name."),
    ("Run!", "said Jo.", "The door is open."),
    ("Well…", "she muttered;", "leave it."),
    ("Yes,", "said Mr. Hale.", "I am sure."),
    ("Yes,", "said the Rev. Dr. Hale.", "Come in."),
    ("No,", "he said…", "I read “Emma” once."),
    ("Partez !", "dit Emma.", "Il est tard."),
    ("Oui,", "répondit M. Hale.", "Venez."),
    ("Sí,", "dijo el Sr. Hale.", "Es tarde."),
    ("Да,", "ответил Кейн.", "Я иду."),
    ("No,", "he said:", "he was hard of hearing."),
    ("Yes,", "he said....", "I will come."),
    ("Yes,", "he said.)", "I will come."),
    ("Quoi,", "dit-il ?!", "Venez."),
    ("Yes,", "he said....", "“I will come.”"),
    ("No,", "he said.", "“Go!” I cried."),
)


def _get_decision(mode, source):
    params = _params(mode)
    analysis = tp.get_segment_analysis(source, params)

    def passes(rows):
        return pq.get_segment_chunk_quality(source, rows, analysis, params)["passed"]
    return tp.quote_regions_decision(mode, source, analysis), passes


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

        # Echo questions, non-third-person pronouns, and capitalized pronouns stay speech.
        for spoken in ("—What! he asked?", "—Really? she cried!", "—Wait! I asked, turning.",
                       "—Wait! you asked, turning.", "—Wait! He asked, turning."):
            with self.subTest(spoken=spoken):
                parts, ambiguous = ds.split_dash_line(spoken, 1, len(spoken))
                self.assertFalse(ambiguous)
                self.assertEqual([("SPOKEN", spoken[1:].strip())], [(k, spoken[a:b]) for k, a, b in parts])

    @given(st.sampled_from(_NOUN_TAG_OPENINGS), st.sampled_from(_NOUN_TAGS),
           st.sampled_from(("", ".", ", turning.", " in a low voice.", ". Come here.")),
           st.sampled_from(("—", "–")), st.sampled_from(("", " ", "\u202f")), st.sampled_from(("auto", "lexical")))
    @example("Wait!", ("Mary", "asked"), ", turning.", "—", "", "auto")
    @example("About the boatman?", ("Mr Hale", "asked"), ".", "—", "", "auto")
    @example("About the boatman?", ("Mr. Hale", "asked"), ".", "—", "", "lexical")
    @example("Drink!", ("the editor", "cried"), ".", "—", "", "auto")
    @example("Drink!", ("the editor", "cried"), " in wonder.", "—", "", "auto")
    @example("Stop!", ("Enough", "said"), ".", "—", "", "auto")
    @example("Eh!", ("Least", "said"), ", soonest mended.", "—", " ", "auto")
    @example("Well...", ("Mary and the editor", "said"), "", "–", " ", "lexical")
    def test_a_noun_before_the_verb_behind_a_terminal_stop_leaves_the_line_to_the_reply(
            self, opening, words, ending, dash, gap, mode):
        clause = " ".join(words) + ending
        narration = "The door closed."
        source = f"{dash}{gap}{opening} {clause}\n\n{narration}"
        decision, passes = _get_decision(mode, source)
        self.assertEqual((None, None), decision)
        after = ("NARRATOR", narration)
        self.assertTrue(passes(_rows(("SPOKEN", opening), ("NARRATOR", clause), after)))
        self.assertTrue(passes(_rows(("SPOKEN", f"{opening} {clause}"), after)))
        self.assertFalse(passes(_rows(("NARRATOR", opening), ("NARRATOR", clause), after)))
        self.assertFalse(passes(_rows(("SPOKEN", f"{opening} {clause} {narration}"))))
        self.assertFalse(passes(_rows(("SPOKEN", opening), ("NARRATOR", clause), ("SPOKEN", narration))))
        if ending == ". Come here.":
            # The words behind the tag can be speech, and so can they alone.
            tag, tail = clause[:-len(ending) + 1], ending[2:]
            for role in ("NARRATOR", "SPOKEN"):
                self.assertTrue(passes(_rows(("SPOKEN", opening), ("NARRATOR", tag), (role, tail), after)))

    @given(st.sampled_from(_NOUN_TAG_OPENINGS), st.sampled_from((*_NOUN_TAGS, ("Nobody", "answered"))),
           st.sampled_from(("", ".")), st.sampled_from(("—", "– ")))
    @example("About the boatman?", ("Mr Hale", "asked"), ".", "—")
    @example("Drink!", ("the editor", "cried"), "", "—")
    @example("Stop!", ("Enough", "said"), ".", "—")
    @example("Listen!", ("Nobody", "answered"), ".", "—")
    def test_quote_marks_only_mode_narrates_only_a_lowercase_noun_tag(self, opening, words, stop, dash):
        tag = " ".join(words) + stop
        source = f"{dash}{opening} {tag}"
        # A capital can open a new sentence of the same speech, and this mode has no reply to ask.
        rows = (_rows(("SPOKEN", f"{opening} {tag}")) if tag[0].isupper()
                else _rows(("SPOKEN", opening), ("NARRATOR", tag)))
        self.assertEqual(rows, _get_decision("quotes", source)[0][0])
        self.assertEqual([*_rows(("SPOKEN", "No,"), ("NARRATOR", "he said.")), *rows],
                         _get_decision("quotes", f"{dash}No, he said. {opening} {tag}")[0][0])
        self.assertEqual([opening], [source[a:b] for a, b in ds.spoken_spans(source, "dash_lines")])
        book = f"{source}\n\n" + "\n\n".join(f"—Yes, said Jo {number}." for number in range(12))
        marked = ds.mark_entries(_rows(("SPOKEN", opening), ("NARRATOR", tag)), book, "dash_lines")
        self.assertIs(True, marked[0].get("spoken"))
        self.assertNotIn("spoken", marked[1])
        self.assertEqual("unverified_dash_tail", marked[1]["dialogue_ambiguity"])
        self.assertIs(True, ds.mark_entries(_rows(("SPOKEN", f"{opening} {tag}")), book, "dash_lines")[0].get("spoken"))

    def test_a_later_tag_does_not_settle_an_earlier_noun_tag(self):
        for source, rows in (
                ("—Good! Mary said. I will come, she added.",
                 _rows(("SPOKEN", "Good!"), ("NARRATOR", "Mary said."), ("SPOKEN", "I will come,"),
                       ("NARRATOR", "she added."))),
                ("— Go — he said — and hurry. Quick! Mary cried.",
                 _rows(("SPOKEN", "Go"), ("NARRATOR", "he said"), ("SPOKEN", "and hurry. Quick!"),
                       ("NARRATOR", "Mary cried."))),
                ("—Good! Mary said, turning. Quick! Tom cried.",
                 _rows(("SPOKEN", "Good!"), ("NARRATOR", "Mary said, turning."), ("SPOKEN", "Quick!"),
                       ("NARRATOR", "Tom cried.")))):
            with self.subTest(source=source):
                decision, passes = _get_decision("auto", source)
                self.assertEqual((None, None), decision)
                self.assertTrue(passes(rows))
                self.assertFalse(passes([dict(rows[0], type="NARRATOR"), *rows[1:]]))

    def test_other_clauses_behind_a_terminal_stop_stay_speech(self):
        for spoken in ("—Wait! The editor asked.", "—Wait! A voice asked, turning.", "—Wait! His voice said.",
                       "—Who? They said.", "—Why? I said.", "—What! Mary said?", "—Really? Mary cried!",
                       "—Stop! Then Mary said.", "—Stop! When Mary asked.", "—Go! Mary who said it.",
                       "—Go! Mary never said it.", "—Go! What he said.", "—Go! Mary. Tom said it.",
                       "—Go! The said man.", "—Go! the said man.", "—Go! Mary asked-for bread.",
                       "—Wait. Mary asked.", "—Oui ! Marie dit cela.", "—Go! and Mary said it.",
                       "—O, I say, here’s a man says he saw Ada.",
                       "—Go! One two three four five six seven said."):
            with self.subTest(spoken=spoken):
                source = f"{spoken}\n\nThe door closed."
                self.assertEqual((_rows(("SPOKEN", spoken[1:]), ("NARRATOR", "The door closed.")), "quote_presegmented"),
                                 _get_decision("auto", source)[0])
        # Quote marks only mode cannot tell who has the words behind a noun tag, so it does not split there.
        drain = "—Drain? Mary said. It was down."
        self.assertEqual(_rows(("SPOKEN", drain[1:])), _get_decision("quotes", drain)[0][0])
        emma = "—“Emma” is good! Tom said."
        self.assertEqual(_rows(("SPOKEN", emma[1:])), _get_decision("quotes", emma)[0][0])
        # The marks around a quotation that opens the line are proof, so the character cannot get the tag too.
        _, passes = _get_decision("auto", "—“Go!” I cried, Tom said.")
        self.assertFalse(passes(_rows(("SPOKEN", "“Go!” I cried, Tom said."))))
        # A quotation is not the subject of a tag. Its own marks decide the line.
        nested = "—Why ask? “Emma” said it all to me, and he agreed."
        parts, ambiguous = ds.split_dash_line(nested, 1, len(nested))
        self.assertEqual(([("SPOKEN", 1, len(nested))], False), (parts, ambiguous))

    @given(st.sampled_from(_RESUMED), st.sampled_from(("—", "–")), st.sampled_from(("", " ", "\u202f")))
    @example(_RESUMED[0], "—", "")
    @example(_RESUMED[1], "—", "")
    @example(_RESUMED[2], "—", "")
    @example(_RESUMED[3], "—", " ")
    @example(_RESUMED[4], "—", "")
    @example(_RESUMED[5], "—", "")
    @example(_RESUMED[6], "—", "")
    @example(_RESUMED[9], "–", " ")
    @example(_RESUMED[11], "—", "")
    @example(_RESUMED[12], "—", "")
    @example(_RESUMED[13], "—", "")
    @example(_RESUMED[14], "—", " ")
    @example(_RESUMED[15], "—", "")
    @example(_RESUMED[16], "—", "")
    def test_quote_marks_only_mode_keeps_resumed_speech_spoken(self, parts, dash, gap):
        speech, tag, tail = parts
        rows = _rows(("SPOKEN", speech), ("NARRATOR", tag), ("SPOKEN", tail))
        source = f"{dash}{gap}{speech} {tag} {tail}"
        self.assertEqual(rows, _get_decision("quotes", source)[0][0])
        for mode in ("auto", "lexical"):
            decision, passes = _get_decision(mode, source)
            self.assertEqual((None, None), decision)
            self.assertTrue(passes(rows))
            self.assertTrue(passes([*rows[:2], dict(rows[2], type="NARRATOR")]))
            self.assertTrue(passes(_rows(("SPOKEN", speech), ("NARRATOR", f"{tag} {tail}"))))
            self.assertFalse(passes([rows[0], dict(rows[1], type="SPOKEN"), rows[2]]))
            self.assertFalse(passes([dict(rows[0], type="NARRATOR"), *rows[1:]]))
        # The source map still does not vouch for either reading of the tail.
        self.assertEqual([speech], [source[a:b] for a, b in ds.spoken_spans(source, "dash_lines")])

    @given(st.sampled_from((("Yes,", "he said"), ("Oui,", "dit-il"), ("No,", "he said,", "I go,", "she added"))),
           st.sampled_from(".!?…;:"), st.text(".,;:!?…)]} \xa0", max_size=5),
           st.sampled_from(("I will come.", "“Go!” I cried.", "“…”", "")))
    @example(("Oui,", "dit-il"), ".", "...", "")
    @example(("Yes,", "he said"), ".", "... ", "I will come.")
    @example(("Yes,", "he said"), ".", ") ", "I will come.")
    @example(("Yes,", "he said"), ".", ".., ", "I will come.")
    @example(("Oui,", "dit Luc en lisant « Va, va »"), ".", ".., ", "Je viens.")
    @example(("Yes,", "he said"), ".", " …", "")
    @example(("Yes,", "he said"), ".", " ", "“…”")
    @example(("No,", "he said,", "I go,", "she added"), ".", " ", "I will come.")
    @example(("No,", "he said,", "I go,", "she added"), ".", " ", "“Go!” I cried.")
    def test_more_stops_behind_a_tag_stay_in_the_tag(self, words, stop, run, tail):
        line = "—" + " ".join(words) + stop + run
        texts = [*words[:-1], (words[-1] + stop + run).rstrip(" \xa0"), *([tail] if tail else [])]
        rows = _rows(*((("SPOKEN", "NARRATOR")[index % 2], text) for index, text in enumerate(texts)))
        self.assertEqual(rows, _get_decision("quotes", line + tail)[0][0])
        if tail:
            parts = ad.get_dash_line_reading(line + tail, 1, len(line + tail))[0]
            self.assertEqual(texts, [(line + tail)[start:end] for _, start, end in parts])
            # The reply still decides who has the words behind the tag, up to the end of the line.
            _, passes = _get_decision("auto", f"{line}{tail} Yes, said Jo.")
            for role in ("SPOKEN", "NARRATOR"):
                self.assertTrue(passes([*rows[:-1], {"type": role, "text": f"{tail} Yes, said Jo."}]))

    def test_a_bracket_in_front_of_the_stop_keeps_the_reply_range(self):
        for source, tail, stop in (("—Yes, said Jo (at last), I will come, she added.", "I will come,", " she added."),
                                   ("—Yes, said Jo (at last). I will come, she added.", "I will come, she added.", "")):
            with self.subTest(source=source):
                parts, _, _, _, nested = ad.get_dash_line_reading(source, 1, len(source))
                start = source.index(tail)
                self.assertEqual((source.index("said Jo"), start, len(source) - len(stop)),
                                 next(iter(ad.get_dash_comma_tails(source, parts, nested)), None))
                _, passes = _get_decision("auto", source)
                self.assertTrue(passes(_rows(("SPOKEN", "Yes,"), ("NARRATOR", source[6:start + len(tail)]),
                                             *([("NARRATOR", stop.strip())] if stop else []))))

    @given(st.sampled_from(("Mr. J.", "Ms. B.", "Dr.", "Jo Hale")),
           st.sampled_from(("she added.", "she added, if you ask.")))
    @example("Mr. J.", "she added.")
    @example("Dr.", "she added, if you ask.")
    def test_a_period_in_an_abbreviation_keeps_the_comma_tag_range(self, name, ending):
        tag = f"said {name},"
        source = f"—Yes, {tag} I will come, {ending}"
        start = source.index("I will")
        stop = source.index(" she added")
        parts, _, _, _, nested = ad.get_dash_line_reading(source, 1, len(source))
        ranges = list(ad.get_dash_comma_tails(source, parts, nested))
        self.assertEqual((source.index("said "), start, stop), ranges[0])

        opening = _rows(("SPOKEN", "Yes,"), ("NARRATOR", tag))
        correct = [*opening, *_rows(("SPOKEN", "I will come,"))]
        if ending.endswith("ask."):
            correct.extend(_rows(("NARRATOR", "she added,"), ("SPOKEN", "if you ask.")))
        else:
            correct.extend(_rows(("NARRATOR", ending)))
        for mode in ("auto", "lexical"):
            _, passes = _get_decision(mode, source)
            self.assertTrue(passes(correct))
            for role in ("SPOKEN", "NARRATOR"):
                self.assertFalse(passes([*opening, *_rows((role, source[start:]))]))

    def test_a_dash_behind_more_stops_leaves_the_words_to_the_narrator(self):
        for gap in ("....--", "....— ", ".) — "):
            with self.subTest(gap=gap):
                source = f"—Yes, he said{gap}I will come."
                self.assertEqual(_rows(("SPOKEN", "Yes,"), ("NARRATOR", source[6:])),
                                 _get_decision("quotes", source)[0][0])
        # An ornament behind the tag has no words to speak.
        self.assertEqual(_rows(("SPOKEN", "Yes,"), ("NARRATOR", "he said. * * *")),
                         _get_decision("quotes", "—Yes, he said. * * *")[0][0])

    def test_quote_marks_only_mode_reads_each_later_tag_in_resumed_speech(self):
        source = "—No, he said. I will not, he added. Never! said Jo; go, “Ada,” go."
        rows = _rows(("SPOKEN", "No,"), ("NARRATOR", "he said."), ("SPOKEN", "I will not,"), ("NARRATOR", "he added."),
                     ("SPOKEN", "Never!"), ("NARRATOR", "said Jo;"), ("SPOKEN", "go, “Ada,” go."))
        self.assertEqual(rows, _get_decision("quotes", source)[0][0])
        _, passes = _get_decision("auto", source)
        self.assertTrue(passes(rows))
        # Everything behind the first stopped tag stays the reply's choice, as one range.
        tail = source.index("I will")
        self.assertTrue(passes([*rows[:2], {"type": "NARRATOR", "text": source[tail:]}]))
        parts, _, _, _, nested = ad.get_dash_line_reading(source, 1, len(source))
        self.assertEqual([(source.index("he said"), tail, len(source))],
                         list(ad.get_dash_comma_tails(source, parts, nested)))

    def test_resumed_speech_reads_like_a_line_of_its_own(self):
        for tail, roles in (("I heard “Yes, said Jo. Go,” and left.", "S"), ("I heard “Run!” said Jo. Go.", "SNS"),
                            ("I heard “Run!” Jo said.", "S"), ("I go, said Jo reading “Go!” on the wall.", "SN")):
            with self.subTest(tail=tail):
                alone = _get_decision("quotes", f"—{tail}")[0][0]
                self.assertEqual(roles, "".join(row["type"][0] for row in alone))
                self.assertEqual([*_rows(("SPOKEN", "No,"), ("NARRATOR", "he said.")), *alone],
                                 _get_decision("quotes", f"—No, he said. {tail}")[0][0])

    def test_quote_marks_only_mode_keeps_narration_that_continues_the_tag(self):
        for source, rows in (
                ("—Hola —dijo Ana. Se levantó.", (("SPOKEN", "Hola"), ("NARRATOR", "dijo Ana. Se levantó."))),
                ("— Yes! — said Jo. The door closed.", (("SPOKEN", "Yes!"), ("NARRATOR", "said Jo. The door closed."))),
                # The stop belongs to the title, so the tag goes on.
                ("— Partons, dit Luc en lisant « Va ! » sur le mur.",
                 (("SPOKEN", "Partons,"), ("NARRATOR", "dit Luc en lisant « Va ! » sur le mur."))),
                ("—Yes, said Jo reading “Go!” on the wall. Come.",
                 (("SPOKEN", "Yes,"), ("NARRATOR", "said Jo reading “Go!” on the wall. Come."))),
                ("—“Halt!” Tom said. “Run!”",
                 (("SPOKEN", "“Halt!”"), ("NARRATOR", "Tom said."), ("SPOKEN", "“Run!”")))):
            with self.subTest(source=source):
                self.assertEqual(_rows(*rows), _get_decision("quotes", source)[0][0])
        # The marks still settle a line that a quotation opens.
        self.assertEqual("quote_presegmented", _get_decision("auto", "—“Halt!” Tom said. “Run!”")[0][1])

    def test_a_short_title_does_not_end_a_dash_tag(self):
        for tag in ("said Mr. Hale.", "Mr. Hale said.", "said Lt. Col. Ada Hale.", "said Gen. Hale.", "said Sen. Hale."):
            with self.subTest(tag=tag):
                self.assertEqual((_rows(("SPOKEN", "Yes,"), ("NARRATOR", tag)), "quote_presegmented"),
                                 _get_decision("auto", f"—Yes, {tag}")[0])
        # Without a capital the same letters end the tag.
        self.assertEqual(_rows(("SPOKEN", "Yes,"), ("NARRATOR", "said the rev."), ("SPOKEN", "I agree.")),
                         _get_decision("quotes", "—Yes, said the rev. I agree.")[0][0])

    def test_resumed_speech_masks_its_quotations_once(self):
        line = "—" + "He said “Go,” yes, he said. " * 60
        with mock.patch.object(ad, "_mask_inner_quotes", wraps=ad._mask_inner_quotes) as mask:
            parts = ad.get_dash_line_reading(line, 1, len(line))[0]
        self.assertEqual(120, len(parts))
        self.assertLessEqual(mask.call_count, 3)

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
                            "read the guest book.", "read the guard house sign.", "read the men working sign.",
                            "read the MEN WORKING sign.", "read the guest parking sign.",
                            "the children crossing sign read.", "read the soldier recruiting notice.",
                            "read the nurse training pass.", "read the WHO notice.", "read the new WHO notice.",
                            "read the old WHO health notice.", "read the new WHO health warning.",
                            "read the WHO notices.", "read the new WHO notices.", "read the without prejudice letter.",
                            "read the old without prejudice letter.",
                            "read the Who Goes There sign.", "read the old Who Goes signs.",
                            "read the boy king letters.", "read the guest Parking signs.",
                            "read the old warning road sign.", "read the old warning road signs.")),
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
    @example("read the men working sign.", "!", "")
    @example("read the men working sign.", "!", " “Come in!”")
    @example("read the MEN WORKING sign.", "!", "")
    @example("read the guest parking sign.", "!", "")
    @example("the children crossing sign read.", "!", "")
    @example("read the soldier recruiting notice.", "!", "")
    @example("read the nurse training pass.", "!", "")
    @example("read the WHO notice.", "!", "")
    @example("read the new WHO notice.", "!", "")
    @example("read the old WHO health notice.", "!", "")
    @example("read the new WHO health warning.", "!", "")
    @example("read the old without prejudice letter.", "!", "")
    @example("read the WHO notices.", "!", "")
    @example("read the new WHO notices.", "!", "")
    @example("read the without prejudice letter.", "!", "")
    @example("read the Who Goes There sign.", "!", "")
    @example("read the old Who Goes signs.", "!", "")
    @example("read the boy king letters.", "!", "")
    @example("read the guest Parking signs.", "!", "")
    @example("read the old warning road sign.", "!", "")
    @example("read the old warning road signs.", "!", "")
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
        "the men carrying signs",
        "the guest writing letters",
        "the old man without letters",
        "the boy who wrote letters",
        "the men working her sign",
        "the boy holding This book",
        "the boy holding HIS Book",
        "the woman collecting post",
        "the guard sorting paper",
        "the guest who wrote code",
        "the woman who signs",
        "the man who records",
        "the men carrying SIGNS",
        "the guard sorting PAPER",
        # Only a capital word in front of another one belongs to the title on a sign (`the This Way Up label`).
        "the old This sign",
        "the old HIS Way sign",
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
    @example("the men carrying signs", False)
    @example("the men carrying signs", True)
    @example("the guest writing letters", False)
    @example("the old man without letters", False)
    @example("the boy who wrote letters", False)
    @example("the men working her sign", False)
    @example("the boy holding This book", False)
    @example("the boy holding HIS Book", False)
    @example("the woman collecting post", False)
    @example("the woman collecting post", True)
    @example("the guard sorting paper", False)
    @example("the guest who wrote code", True)
    @example("the woman who signs", False)
    @example("the woman who signs", True)
    @example("the man who records", False)
    @example("the men carrying SIGNS", False)
    @example("the guard sorting PAPER", False)
    @example("the old This sign", False)
    @example("the old HIS Way sign", False)
    def test_postmodified_human_readers_keep_their_speech(self, phrase, subject_first):
        predicate = f"{phrase} read." if subject_first else f"read {phrase}."
        source = f"— “Go!” said Jo. “Welcome!” {predicate}"
        rows = _rows(("SPOKEN", "“Go!”"), ("NARRATOR", "said Jo."),
                     ("SPOKEN", "“Welcome!”"), ("NARRATOR", predicate))
        analysis = tp.get_segment_analysis(source, _params("auto"))
        self.assertEqual((rows, "quote_presegmented"), tp.quote_regions_decision("auto", source, analysis))

    def test_a_person_can_hold_each_bare_mass_noun(self):
        nouns = ("code", "court", "film", "judgment", "law", "news", "order", "paper", "play", "post", "press", "radio",
                 "stone", "tape", "text", "warning")
        for noun in nouns:
            for phrase in (f"the woman collecting {noun}", f"the old man without {noun}", f"the guest who wrote {noun}"):
                for mode in ("auto", "lexical", "quotes"):
                    with self.subTest(phrase=phrase, mode=mode):
                        source = f"— “Go!” said Jo. “Welcome!” read {phrase}."
                        self.assertEqual(_rows(("SPOKEN", "“Go!”"), ("NARRATOR", "said Jo."), ("SPOKEN", "“Welcome!”"),
                                               ("NARRATOR", f"read {phrase}.")), _get_decision(mode, source)[0][0])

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
