"""A book is read in one quotation style, found once for the whole book, through a copy with American marks (#3197, #3784)."""
import contextlib
import io
import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import aisha_dash_dialogue
import aisha_quote_conventions
import dialogue_spans
import lazy_regex
import pass_quality as pq
import quotation_style as qs
import three_pass_generate as worker
from generate_script import LLMGenParams
from routers import script
from tests import hypothesis_profile  # noqa: F401
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.test_issue_2928_comma_quotes import get_client
from tests.test_issue_3250_3098_step1_recovery import _Step1CancelHarness
from tests.test_issue_3784_long_single_quotes import read_rows
from tests.test_text_check_growth import count_calls
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY

# `[ ]` stands for the marks of a speech and `{ }` for the marks inside it.
STORY = (
    "[Good morning,] said Mara. [The boats are out.]",
    "[Who took the lamp?] Idris asked. He looked at the wall.",
    "The rain went on for an hour, and nobody came.",
    "[I heard {Stay away} from the yard,] she said.",
    "[Then we wait.]",
    "Mara put the kettle on. [Sit down,] she said, [and eat.]",
    "[No!] cried Idris. [I have {no time} for that.]",
)
# (outer marks, inner marks) of books that main does not read as speech, or only by a search in each chunk.
STYLES = (("‘’", "“”"), ("''", '""'), ("‚‘", "„“"), ("‚’", "„”"), ("›‹", "»«"), ("‹›", "«»"), ("””", "’’"), ("’’", "””"), ("»»", "’’"),
          ("″″", "““"), ("｢｣", "『』"), ("〝〟", "『』"), ("﹁﹂", "﹃﹄"), ('„"', "‚'"), ("”„", "’‚"), ("”“", "’‘"))
KNOWN = ("“”", "„“", "„”", "«»", "»«", "「」", "『』", "＂＂")


# What the study of other tools found to go wrong (#3994): (text, right rows, one wrong row and its place).
SHAPES = (
    ("[We went home.] She closed the door.", ("+We went home.", "-She closed the door."), (1, "+She closed the door.")),
    ("She said: [We went home.] She closed the door.", ("-She said:", "+We went home.", "-She closed the door."), (0, "+She said:")),
    ("[We went home], said Mara. [It was late], said Mara.", ("+We went home", "-said Mara.", "+It was late", "-said Mara."),
     (1, "+said Mara.")),
    ("[We went home!], said Mara. She closed the door.", ("+We went home!", "-said Mara. She closed the door."),
     (1, "+said Mara. She closed the door.")),
    ("[She said {run}. It was late.] She closed the door.", ("+She said {run}. It was late.", "-She closed the door."), (1, "+She closed the door.")),
    ("[We went home.\n\n[It was late.] She closed the door.", ("+We went home.", "+It was late.", "-She closed the door."), (2, "+She closed the door.")),
    ("[We went home.\n\n[It was late,] said Mara.\n\n[It was late.\n\n[We went home,] said Mara.",
     ("+We went home.", "+It was late,", "-said Mara.", "+It was late.", "+We went home,", "-said Mara."), (5, "+said Mara.")),
    # A lost closer: the reply decides where the speech ends.
    ("[We went home, said Mara.", ("+We went home,", "-said Mara."), None),
    ("[We went home, said Mara. [It was late.]", ("+We went home,", "-said Mara.", "+It was late."), None),
    ("[Who is there? asked Idris.", ("+Who is there?", "-asked Idris."), None),
    ("[We went home.", ("+We went home.",), None),
)


def write(paragraphs, style, inner):
    return "\n\n".join(paragraphs).translate(str.maketrans("[]{}", style + inner))


def get_rows(paragraphs, inner):
    """-> the right rows of a chunk"""
    return read_rows(*(("+" if part[0] == "[" else "-") + part.strip("[]").strip().translate(str.maketrans("{}", inner))
                       for paragraph in paragraphs for part in re.findall(r"\[[^\]]*\]|[^\[\]]+", paragraph) if part.strip()))


def get_analyses(chunks, style=None):
    return list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=True, style=style))


def is_accepted(chunk, rows, analysis):
    return worker.validate_segment_for_params(chunk, rows, LLMGenParams(segmentation="auto"), analysis)["passed"]


def get_types(chunks, style=None):
    """-> what the marks say about each chunk, whatever the marks are"""
    return [[(region["type"], region["start"], region["end"]) for region in analysis["regions"]]
            for analysis in get_analyses(chunks, style)]


class BookStyleTests(unittest.TestCase):
    def test_a_book_in_each_style_is_read_like_its_american_twin(self):
        rows = get_rows(STORY, "{}")
        for style, inner in STYLES:
            with self.subTest(style=style):
                book = write(STORY, style, inner)
                self.assertEqual(style, qs.get_book_style(book))
                analysis, = get_analyses([book])
                right = get_rows(STORY, inner)
                self.assertTrue(is_accepted(book, right, analysis))
                for number, row in enumerate(rows):
                    wrong = [dict(found, type="NARRATOR" if row["type"] == "SPOKEN" else "SPOKEN") if at == number else found
                             for at, found in enumerate(right)]
                    self.assertFalse(is_accepted(book, wrong, analysis), row["text"])

    def test_the_shapes_of_a_speech_in_each_style(self):
        for style, inner in STYLES:
            for text, right, wrong in SHAPES:
                with self.subTest(style=style, text=text):
                    chunk = write([text], style, inner)
                    analysis = get_analyses([write(STORY, style, inner), chunk])[1]
                    rows = [write([row], style, inner) for row in right]
                    self.assertTrue(is_accepted(chunk, read_rows(*rows), analysis))
                    if wrong:
                        rows[wrong[0]] = write([wrong[1]], style, inner)
                        self.assertFalse(is_accepted(chunk, read_rows(*rows), analysis), rows)

    def test_a_speech_with_a_lost_closer_ends_behind_a_punctuation_mark(self):
        chunk = "[Stay away from the pump, said Mara, [or you will slip.]"
        right = ("+Stay away from the pump,", "-said Mara,", "+or you will slip.")
        for style, inner in (("‘’", "“”"), ("''", '""'), ("‚’", "„”"), ("’’", "””")):
            found = write([chunk], style, inner)
            analysis = get_analyses([write(STORY, style, inner), found])[1]
            for rows, expected in ((right, True), (("+Stay away from the", "-pump, said Mara,", right[2]), False),
                                   (("-Stay away from the pump, said Mara, or you will slip.",), False)):
                with self.subTest(style=style, rows=rows):
                    self.assertEqual(expected, is_accepted(found, read_rows(*rows), analysis))

    def test_a_reply_can_keep_the_opener_of_a_speech_with_a_lost_closer(self):
        for style, inner in (("‘’", "“”"), ("''", '""'), ("‚’", "„”")):
            with self.subTest(style=style):
                chunk = write(["[We went home, said Mara."], style, inner)
                analysis = get_analyses([write(STORY, style, inner), chunk])[1]
                for end in ("", style[1]):  # The reply can also complete the speech.
                    self.assertTrue(is_accepted(chunk, read_rows(f"+{style[0]}We went home,{end}", "-said Mara."), analysis), end)
                    self.assertFalse(is_accepted(chunk, read_rows(f"+{style[0]}We went{end}", "-home, said Mara."), analysis), end)

    def test_a_space_inside_the_marks_changes_nothing(self):
        story = [paragraph.replace("[", "[\u202f").replace("]", "\u202f]") for paragraph in STORY]
        book = write(story, "‹›", "“”")
        self.assertEqual("‹›", qs.get_book_style(book))
        rows = get_rows(STORY, "“”")
        analysis, = get_analyses([book])
        self.assertTrue(is_accepted(book, rows, analysis))
        self.assertFalse(is_accepted(book, [*rows[:1], dict(rows[1], type="SPOKEN"), *rows[2:]], analysis))

    def test_a_style_that_the_reader_knows_gets_no_copy(self):
        for style in KNOWN:
            with self.subTest(style=style):
                book = write(STORY, style, "‚‘" if style != "『』" else "「」")
                self.assertEqual((style, ""), (qs.find_quotation_style(book), qs.get_book_style(book)))
                self.assertEqual(get_analyses([book], ""), get_analyses([book]))

    def test_a_book_without_one_clear_style_is_read_as_before(self):
        british, american = write(STORY, "‘’", "“”"), write(STORY, "“”", "‘’")
        dashes = "\n\n".join(f"— Good morning, said Mara {word}. The boats are out." for word in ("softly", "again", "twice", "then", "now"))
        for name, book in {
            "no text": "", "no marks": "The rain went on.\n\nNobody came.\n\n" * 9,
            "two styles": british + "\n\n" + american,
            "one paragraph in three has other marks": british + "\n\n" + write(STORY[:3], "“”", "‘’"),
            "four speeches": write(STORY[:2] + STORY[3:5], "‘’", "“”"),
            "dash dialogue with a few marks": dashes + "\n\n" + write(STORY[:2] + STORY[3:6], "‘’", "“”"),
            "Dutch apostrophes": "’t Was laat.\n\n’s Avonds kwam Mara.\n\n’n Boot lag er.\n\n’t Regende.\n\n’s Morgens niet.\n\n’t Is op.",
            "years and dropped letters": "’Twas late.\n\n’Tis cold.\n\nThe ’90s went by.\n\nThe ’80s too.\n\n’Em again.\n\n’Cause of rain.",
            "titles and reading aids": "《海》を読んだ。\n\n《山》も読んだ。\n\n《川》は長い。\n\n《空》は青い。\n\n《雨》が降る。\n\n《風》も。",
        }.items():
            with self.subTest(name=name):
                self.assertEqual("", qs.get_book_style(book))
                self.assertEqual(get_analyses([book], ""), get_analyses([book]))

    def test_the_share_and_the_count_that_make_a_style_clear(self):
        def get_style(first, second):
            return qs.find_quotation_style("\n\n".join(["‘Go home,’ said Mara."] * first + ["“Go home,” said Mara."] * second))
        self.assertEqual(["", "‘’"], [get_style(count, 0) for count in (4, 5)])
        self.assertEqual(["‘’", ""], [get_style(8, count) for count in (2, 3)])

    def test_an_apostrophe_inside_a_word_is_no_closer(self):
        self.assertEqual("‚‘", qs.find_quotation_style("\n\n".join(["‚Wie geht’s dir?‘ fragte Mara."] * 5)))

    def test_a_part_of_a_chunk_keeps_its_doubts(self):
        first, second = "‘Good,’ he said.\n\n", "‘Go to the boys’ boat, said Mara. The rain went on."
        book = write(STORY, "‘’", "“”")
        whole, alone = (get_analyses([book, chunk])[1]["marks"] for chunk in (first + second, second))
        self.assertEqual(1, len(alone.doubts))
        self.assertEqual(alone, whole.get_part(len(first), len(first + second)))
        cut, = whole.get_part(len(first), len(first + second) - 5).doubts
        self.assertEqual((len(second) - 5, True), (cut.stop, cut.runs_on))

    def test_dutch_words_with_an_apostrophe_are_no_speech(self):
        story = ("[’t Is laat,] zei Mara. [Kom ’s avonds.]", "Zo’n boot vaart ’s nachts.", "[Wie heeft foto’s van ’t huis?] vroeg Idris.",
                 "[Ik hoorde {’t is op} in de tuin,] zei ze.", "[Dan wachten we.]", "Mara zweeg. [Ga zitten,] zei ze, [en eet.]")
        book = write(story, "‘’", "“”")
        self.assertEqual("‘’", qs.get_book_style(book))
        analysis, = get_analyses([book])
        self.assertTrue(is_accepted(book, get_rows(story, "“”"), analysis))
        self.assertFalse(is_accepted(book, get_rows(story, "“”")[:-1] + read_rows("-en eet."), analysis))

    def test_a_speech_can_hold_the_marks_that_other_books_use_outside(self):
        story = ("[她说{走吧}。]马拉回答。", "[去哪里？]他问。", "雨下了一个小时。", "[回家。]", "[好。]她说。", "[走吧。]他说。")
        for style, inner in (("‘’", "“”"), ("﹁﹂", "﹃﹄"), ("｢｣", "『』")):
            with self.subTest(style=style):
                book = write(story, style, inner)
                self.assertEqual(style, qs.find_quotation_style(book))
                analysis, = get_analyses([book])
                self.assertTrue(is_accepted(book, get_rows(story, inner), analysis))
        # `『 』` inside `「 」` is no style of its own.
        self.assertEqual("「」", qs.find_quotation_style(write(story, "「」", "『』")))

    def test_a_chunk_in_other_marks_than_its_book_is_read_as_before(self):
        book = [write(STORY, "‘’", "“”"), "The letter lay there.\n\n“Dear Mara,” it began. “We are well.”\n\nShe read it twice.",
                write(STORY, "‘’", "“”")]
        self.assertEqual("‘’", qs.get_book_style("\n\n".join(book)))
        analyses = get_analyses(book)
        self.assertEqual([True, False, True], ["marks" in analysis for analysis in analyses])
        self.assertEqual(get_analyses(book[1:2], "")[0]["regions"], analyses[1]["regions"])

    def test_a_short_chunk_has_the_style_of_its_book(self):
        # On its own this chunk has two readings: a speech, or a word in single marks.
        chunk = "‘Tern.’"
        analyses = get_analyses([write(STORY, "‘’", "“”"), chunk])
        self.assertTrue(is_accepted(chunk, read_rows("+Tern."), analyses[1]))
        self.assertFalse(is_accepted(chunk, read_rows("-‘Tern.’"), analyses[1]))

    def test_the_reply_decides_about_a_term_in_the_narration(self):
        """Main saves both answers for the ones that can be a term, a title or a letter that somebody reads aloud."""
        cases = (  # (paragraph, right rows)
            ("She saw the {Tern}, the {Gull} and the {Heron}, and went home.", ("-She saw the {Tern}, the {Gull} and the {Heron}, and went home.",)),
            ("She looked up at the ... {Tern}, and went home.", ("-She looked up at the ... {Tern}, and went home.",)),
            ("She read the label: {_The Tern_} and went home.", ("-She read the label: {_The Tern_} and went home.",)),
            ("The sign said: {Keep out} and nothing else.", ("-The sign said: {Keep out} and nothing else.",)),
            ("The sign said: {Keep out.}", ("-The sign said:", "+Keep out.")),
        )
        for style, inner in (("‘’", "“”"), ("''", '""'), ("‚‘", "„“"), ("‚’", "„”")):
            marks = str.maketrans("{}", style)
            for paragraph, right in cases:
                with self.subTest(style=style, paragraph=paragraph):
                    chunk = paragraph.translate(marks)
                    analysis = get_analyses([write(STORY, style, inner), chunk])[1]
                    self.assertTrue(is_accepted(chunk, read_rows(*(row.translate(marks) for row in right)), analysis))

    def test_a_title_in_other_marks_changes_nothing_for_the_speech_beside_it(self):
        chunk = "Er las den Roman »Der Hafen« und schlief. ›Gut‹, sagte er."
        analysis = get_analyses([write(STORY, "›‹", "»«"), chunk])[1]
        self.assertTrue(is_accepted(chunk, read_rows("-Er las den Roman »Der Hafen« und schlief.", "+Gut", "-, sagte er."), analysis))
        self.assertFalse(is_accepted(chunk, read_rows("-" + chunk), analysis))

    def test_a_reply_that_narrates_the_only_term_can_type_a_dash_in_its_own_way(self):
        chunk = "At the word 'home' she sat down at her brothers' feet. She stayed for three weeks, but no letter came—nobody wrote."
        analysis = get_analyses([write(STORY, "''", '""'), chunk])[1]
        typed = chunk.replace("—", "--")
        for reply in (chunk, typed, typed.replace("'home'", '"home"')):
            with self.subTest(reply=reply):
                self.assertTrue(is_accepted(chunk, read_rows("-" + reply), analysis))
        self.assertFalse(is_accepted(chunk, read_rows("-" + typed.replace("three", "four")), analysis))

    def test_the_apostrophe_of_an_english_word_in_a_chinese_book_is_no_mark(self):
        story = ("[她说{走吧}。]马拉回答。", "[去哪里？]他问。", "雨下了一个小时。", "[回家。]", "[好。]她说。", "[走吧。]他说。")
        for style, inner in (("''", '""'), ("‘’", "“”")):
            with self.subTest(style=style):
                part = f"[Mara{style[1]}s Boat 在哪里？]他问。她在看 Idris{style[1]}s Garden。"
                book = write((*story, part), style, inner)
                analysis, = get_analyses([book])
                self.assertTrue(is_accepted(book, get_rows((*story, part), inner), analysis))
                self.assertFalse(is_accepted(book, get_rows((*story, part), inner)[:-1] + read_rows(
                    f"+他问。她在看 Idris{style[1]}s Garden。"), analysis))

    def test_a_japanese_speech_without_a_full_stop_is_speech(self):
        story = ("[行こう]とマラは言った。[もう遅い]", "[どこへ]と彼は聞いた。", "雨は一時間降った。", "[帰ろう]", "[いいよ]と彼女は言った。", "[行こう]と彼は言った。")
        for style, inner in (("''", '""'), ("‘’", "“”"), ("｢｣", "『』")):
            with self.subTest(style=style):
                chunk = write(("彼は戸を開けた。[明日出ていきます]彼女は黙った。",), style, inner)
                analysis = get_analyses([write(story, style, inner), chunk])[1]
                self.assertTrue(is_accepted(chunk, read_rows("-彼は戸を開けた。", "+明日出ていきます", "-彼女は黙った。"), analysis))
                self.assertFalse(is_accepted(chunk, read_rows("-" + chunk), analysis))
                for term in ("彼は[アジサシ]という船を見た。", "彼は戸を開けた。[アジサシ]は船の名だ。", "[アジサシ]という船が見えた。", "他開了門。[燕鷗]是一條船。"):
                    chunk = write((term,), style, inner)
                    analysis = get_analyses([write(story, style, inner), chunk])[1]
                    self.assertTrue(is_accepted(chunk, read_rows("-" + chunk), analysis), term)

    def test_a_japanese_line_with_many_english_words_is_japanese(self):
        part = "The Tern of the Harbour (1897) by Mara Idris (1857-1924)\n[港のアジサシ]高見訳（港文学大系所収）"
        for style, inner in (("''", '""'), ("‘’", "“”")):
            with self.subTest(style=style):
                chunk = write([part], style, inner)
                analysis = get_analyses([write(STORY, style, inner), chunk])[1]
                self.assertTrue(is_accepted(chunk, get_rows([part], inner), analysis))

    def test_a_line_break_in_a_chinese_paragraph_says_nothing_about_a_mark(self):
        """The lines of a scanned book break beside any mark. A copy that reads `\\n'` as an opener turns every later speech over."""
        story = ("[她说走吧。]马拉回答。", "[去哪里？]他问。", "雨下了一个小时。", "[回家。]", "[好。]她说。", "[走吧。]他说。")
        for style, inner in (("''", '""'), ("’’", "””")):
            for part in ("他问：[你去哪里？\n]她说：[我回家。]他走了。", "他问：[\n你去哪里？]她说：[我回家。]他走了。"):
                with self.subTest(style=style, part=part):
                    book = write((*story, part), style, inner)
                    analysis, = get_analyses([book])
                    self.assertTrue(is_accepted(book, get_rows((*story, part), inner), analysis))
                    self.assertFalse(is_accepted(book, get_rows((*story, part), inner)[:-1] + read_rows("+他走了。"), analysis))

    def test_a_copy_has_each_letter_in_its_place(self):
        for style, inner in STYLES:
            with self.subTest(style=style):
                book = write(STORY, style, inner)
                analysis, = get_analyses([book])
                copy = analysis["marks"].copy
                self.assertEqual(book, analysis["marks"].text)
                self.assertEqual(len(book), len(copy))
                self.assertEqual({}, {at: (old, new) for at, (old, new) in enumerate(zip(book, copy, strict=True))
                                      if old != new and old not in style + inner})


class CutSpeechTests(unittest.TestCase):
    """A speech that a chunk edge cuts goes on in the next chunk (#3197)."""
    CASES = (  # (the chunk behind the cut, its right rows, wrong rows)
        ("Then rest,] she said. The door shut.", ("+Then rest,", "-she said. The door shut."),
         (("+Then rest, she said.", "-The door shut."), ("-Then rest,] she said. The door shut.",))),
        ("The door is open. Then rest,] she said.", ("+The door is open. Then rest,", "-she said."),
         (("-The door is open.", "+Then rest,", "-she said."),)),
        ("[Then rest,] she said. The door shut.", ("+Then rest,", "-she said. The door shut."),
         (("+Then rest,", "+she said. The door shut."),)),
        ("Mara left. [Then rest,] she said.", ("-Mara left.", "+Then rest,", "-she said."),
         (("-Mara left.", "+Then rest,", "+she said."),)),
    )

    def test_the_rest_of_a_cut_speech_is_speech(self):
        head = write((*STORY, "[Go home."), "[]", "{}")
        for style, inner in (*STYLES, ("“”", "‘’")):
            for tail, right, wrong in self.CASES:
                with self.subTest(style=style, tail=tail):
                    chunks = [write([part], style, inner) for part in (head, tail)]
                    analysis = get_analyses(chunks)[1]
                    self.assertTrue(is_accepted(chunks[1], read_rows(*right), analysis))
                    for rows in wrong:
                        rows = [write([row], style, inner) for row in rows]
                        self.assertFalse(is_accepted(chunks[1], read_rows(*rows), analysis), rows)

    def test_a_possessive_in_the_rest_of_a_cut_speech_is_not_its_end(self):
        chunks = [write((*STORY, "[Go home."), "‘’", "“”"), "The dogs’ dinner is cold. Then rest,’ she said. The door shut."]
        analysis = get_analyses(chunks)[1]
        self.assertTrue(is_accepted(chunks[1], read_rows("+The dogs’ dinner is cold. Then rest,", "-she said. The door shut."), analysis))
        self.assertFalse(is_accepted(chunks[1], read_rows("-The dogs’ dinner is cold.", "+Then rest,", "-she said. The door shut."), analysis))

    def test_a_cut_right_behind_an_opener_asks_for_no_mark(self):
        for style, inner in STYLES:
            with self.subTest(style=style):
                chunks = [write([part], style, inner) for part in (write(STORY, "[]", "{}"), "[Yes.] Mara said: [", "I go home.] She left.")]
                analyses = get_analyses(chunks)
                for end in ("", " " + style[0]):
                    self.assertTrue(is_accepted(chunks[1], read_rows("+Yes.", "-Mara said:" + end), analyses[1]), end)
                self.assertFalse(is_accepted(chunks[1], read_rows("+Yes.", "+Mara said:"), analyses[1]))
                self.assertTrue(is_accepted(chunks[2], read_rows("+I go home.", "-She left."), analyses[2]))
                self.assertFalse(is_accepted(chunks[2], read_rows("-I go home.", "+She left."), analyses[2]))

    def test_a_cut_right_before_a_closer_leaves_nothing_open(self):
        story = ("[她说走吧。]马拉回答。", "[去哪里？]他问。", "雨下了一个小时。", "[回家。]", "[好。]她说。", "[走吧。]他说。")
        for style, inner in (("''", '""'), ("’’", "””")):
            for speech, told in (("我不去", "，然后哭了。"), ("我不去。", "，然后哭了。"), ("我不去", "是她说的。")):
                with self.subTest(style=style, speech=speech, told=told):
                    chunks = [write([part], style, inner) for part in (
                        write((*story, "她说：[" + speech), "[]", "{}"), "]" + told, "他说[好]就走了。")]
                    analyses = get_analyses(chunks)
                    self.assertTrue(is_accepted(chunks[1], read_rows("-" + told), analyses[1]))
                    self.assertEqual(["“好”"], re.findall("“.*?”", analyses[2]["marks"].copy))

    def test_a_cut_before_the_next_paragraph_of_an_open_speech_keeps_it_open(self):
        story = ("[她说走吧。]马拉回答。", "[去哪里？]他问。", "雨下了一个小时。", "[回家。]", "[好。]她说。", "[走吧。]他说。")
        for style, inner in (("''", '""'), ("’’", "””")):
            with self.subTest(style=style):
                chunks = [write([part], style, inner) for part in (
                    write((*story, "[我不去。"), "[]", "{}"), "[天太黑了，路也太远。", "[我怕黑。]\n她哭了。")]
                analyses = get_analyses(chunks)
                self.assertTrue(is_accepted(chunks[1], read_rows("+天太黑了，路也太远。"), analyses[1]))
                self.assertFalse(is_accepted(chunks[1], read_rows("-天太黑了，路也太远。"), analyses[1]))
                self.assertTrue(is_accepted(chunks[2], read_rows("+我怕黑。", "-她哭了。"), analyses[2]))

    def test_a_speech_can_fill_a_whole_chunk(self):
        story = ("[她说走吧。]马拉回答。", "[去哪里？]他问。", "雨下了一个小时。", "[回家。]", "[好。]她说。", "[走吧。]他说。")
        for style, inner in (("''", '""'), ("’’", "””"), ("‘’", "“”")):
            with self.subTest(style=style):
                chunks = [write([part], style, inner) for part in (
                    write((*story, "她说：[我不去。"), "[]", "{}"), "天太黑了。路也太远。", "我怕黑。]\n她哭了。[真的。]\n他走了。")]
                analyses = get_analyses(chunks)
                self.assertTrue(is_accepted(chunks[1], read_rows("+天太黑了。路也太远。"), analyses[1]))
                self.assertTrue(is_accepted(chunks[2], read_rows("+我怕黑。", "-她哭了。", "+真的。", "-他走了。"), analyses[2]))
                self.assertFalse(is_accepted(chunks[2], read_rows("-我怕黑。", "+她哭了。", "-真的。", "+他走了。"), analyses[2]))

    def test_a_cited_speech_in_a_chunk_that_a_cut_speech_fills_belongs_to_it(self):
        middle = "He looked at me. {Well, sir,} says he, {take the cab.} I took it."
        for style, inner in (("‘’", "“”"), ("‚‘", "„“")):
            with self.subTest(style=style):
                chunks = [write([part], style, inner) for part in (
                    write((*STORY, "[I went to the house."), "[]", "{}"), middle, "{Drive on!} says he. I did.] Mara laughed.")]
                analyses = get_analyses(chunks)
                self.assertTrue(is_accepted(chunks[1], read_rows("+" + write([middle], style, inner)), analyses[1]))
                self.assertTrue(is_accepted(chunks[2], read_rows(
                    "+" + write(["{Drive on!} says he. I did."], style, inner), "-Mara laughed."), analyses[2]))
                self.assertFalse(is_accepted(chunks[2], read_rows("+Drive on!", "-says he.", "+I did. Mara laughed."), analyses[2]))
                self.assertEqual([1, 1], [analyses[1]["final_depth"], analyses[2]["initial_depth"]])

    def test_a_cited_speech_behind_a_paragraph_break_does_not_belong_to_a_cut_speech(self):
        chunks = [write([part], "‘’", "“”") for part in (
            write((*STORY, "[I went to the house."), "[]", "{}"), "He looked at me.\n\nMara went home.", "{Closed,} said the sign.")]
        analysis = get_analyses(chunks)[2]
        self.assertTrue(is_accepted(chunks[2], read_rows("+Closed,", "-said the sign."), analysis))
        self.assertFalse(is_accepted(chunks[2], read_rows("+Closed, said the sign."), analysis))
        self.assertEqual(0, analysis["final_depth"])

    def test_a_shortened_word_in_the_rest_of_a_cut_speech_is_no_opener(self):
        chunks = [write((*STORY, "[Go home."), "‘’", "“”"), "We left the boat for ‘em to find. Do you--’"]
        analysis = get_analyses(chunks)[1]
        self.assertTrue(is_accepted(chunks[1], read_rows("+We left the boat for ‘em to find. Do you--"), analysis))
        self.assertFalse(is_accepted(chunks[1], read_rows("-We left the boat for ‘em to find.", "+Do you--"), analysis))

    def test_a_new_speech_ends_the_one_that_the_cut_left_open(self):
        for style, inner in STYLES:
            for part, wrong in (("[Yes.]\n\nBut the {Yes} was empty.", ("+Yes.", "+But the {Yes} was empty.")),
                                ("[Yes.]\n\nMara sat down. [Good.]", ("+Yes.", "+Mara sat down.", "+Good."))):
                with self.subTest(style=style, part=part):
                    chunk, right = write([part], style, inner), get_rows([part], inner)
                    closed, cut = (get_analyses([write(story, style, inner), chunk])[1] for story in (STORY, (*STORY, "[Go home.")))
                    self.assertEqual(is_accepted(chunk, right, closed), is_accepted(chunk, right, cut))
                    self.assertFalse(is_accepted(chunk, read_rows(*(row.translate(str.maketrans("{}", inner)) for row in wrong)), cut))
                    if style == "‘’":
                        self.assertTrue(is_accepted(chunk, right, cut))

    def test_a_speech_with_a_closer_does_not_go_on(self):
        chunks = [write(STORY, "‘’", "“”"), "The dogs’ dinner is cold. He left."]
        analysis = get_analyses(chunks)[1]
        self.assertTrue(is_accepted(chunks[1], read_rows("-The dogs’ dinner is cold. He left."), analysis))


class SavedStyleTests(unittest.TestCase):
    """A run saves the style of its book. A run that was saved without one keeps the reading that it had."""

    def get_harness(self):
        harness = _Step1CancelHarness(write(STORY * 4, "‘’", "“”"))
        self.addCleanup(harness.close)
        return harness

    @staticmethod
    def respond(chunk):
        parts = re.findall(r"‘(?:[^’]|’(?=\w))*’|[^‘]+", chunk)
        return [{"type": "SPOKEN" if part[0] == "‘" else "NARRATOR", "text": part.strip("‘’ \n") if part[0] == "‘" else part.strip()}
                for part in parts if part.strip()]

    def start_and_cancel(self, harness):
        receipt, _, cancelled = harness.run_and_cancel(self.respond)
        self.assertTrue(cancelled)
        self.assertGreater(receipt["chunk_count"], 1)
        return receipt["spec"]

    def resume(self, harness):
        """-> the styles with which the worker reads the book after Generate is pressed again"""
        styles = []

        def note(chunks, *args, real=pq.iter_chunk_quote_analyses, **options):
            if not options.get("earlier_reading"):  # The cuts of every run come from the earlier reading.
                styles.append(options.get("style"))
            return real(chunks, *args, **options)
        with patch_family(THREE_PASS_FAMILY, "iter_chunk_quote_analyses", note):
            harness.run_and_cancel(self.respond, cancel_after_chunks=2)
        return set(styles)

    def test_a_run_saves_the_style_and_resumes_in_it(self):
        harness = self.get_harness()
        self.assertEqual("‘’", self.start_and_cancel(harness).get(qs.QUOTATION_STYLE_KEY))
        with patch_family(THREE_PASS_FAMILY, "get_book_style", side_effect=AssertionError("a saved run looks for a style again")):
            self.assertEqual({"‘’"}, self.resume(harness))

    def test_a_run_saved_before_the_styles_resumes_without_one(self):
        harness = self.get_harness()
        with patch_family(THREE_PASS_FAMILY, "get_book_style", return_value=""):
            self.assertNotIn(qs.QUOTATION_STYLE_KEY, self.start_and_cancel(harness))
        self.assertEqual({""}, self.resume(harness))

    def test_the_style_of_a_saved_run_is_the_one_it_names(self):
        book, params = write(STORY, "‘’", "“”"), LLMGenParams(segmentation="auto")
        for saved, expected in ((None, "‘’"), ({}, ""), ({qs.QUOTATION_STYLE_KEY: "›‹"}, "›‹")):
            with self.subTest(saved=saved):
                self.assertEqual(expected, worker.get_run_quotation_style(book, worker.NATIVE_AUTO_QUOTE_PLAN, params, saved))
        for unknown in ("‘", "“”", "ab", ["‘’"], 3):
            with self.subTest(unknown=unknown), self.assertRaisesRegex(ValueError, "unknown quotation style"):
                worker.get_run_quotation_style(book, worker.NATIVE_AUTO_QUOTE_PLAN, params, {qs.QUOTATION_STYLE_KEY: unknown})
        self.assertEqual("", worker.get_run_quotation_style(book, worker.NATIVE_AUTO_QUOTE_PLAN, LLMGenParams(segmentation="llm")))

    def test_the_rows_of_a_finished_chunk_are_checked_in_the_saved_style(self):
        for style, inner in STYLES:
            chunks, rows = [write(STORY, style, inner)] * 2, get_rows(STORY, inner)
            controls = {"segmentation": "auto", "auto_quote_roles": True, qs.QUOTATION_STYLE_KEY: style}

            def matches(found, chunks=chunks, controls=controls):
                return pq.is_completed_prefix_matching(found, chunks, 1, segment_controls=controls, auto_quote_roles=True,
                                                       segment_chunk_counts=[len(found)])
            with self.subTest(style=style):
                self.assertTrue(matches(rows))
                self.assertFalse(matches([dict(rows[0], type="NARRATOR"), *rows[1:]]))
                self.assertFalse(matches(rows[:-1]))


    def test_the_halves_of_a_chunk_are_read_like_the_chunk(self):
        chunk, split = write(STORY * 6, "‘’", "“”"), worker.segment_chunk_adaptively
        for style in ("", "‘’"):
            seen = []

            def note(client, model, part, *args, seen=seen, **options):
                seen.append((part, options["quote_analysis"].get("marks")))
                return [{"type": "NARRATOR", "text": part}]
            with self.subTest(style=style), contextlib.redirect_stdout(io.StringIO()), \
                    patch_family(THREE_PASS_FAMILY, "segment_chunk", return_value=[]), patch_family(THREE_PASS_FAMILY, "_get_marks_split", return_value=None), \
                    patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", note):
                split(None, "stub", chunk, LLMGenParams(segmentation="auto"), quote_analysis=get_analyses([chunk], style)[0],
                      quote_decision=(None, None))
                self.assertEqual(2, len(seen))
                if style:
                    self.assertEqual([part for part, _ in seen], [marks.copy for _, marks in seen])
                    self.assertEqual(chunk, "\n\n".join(marks.text for _, marks in seen))
                else:
                    self.assertEqual([None] * 2, [marks for _, marks in seen])


class PromptTests(unittest.TestCase):
    """The model reads and writes the marks of the book. The copy stays inside the check."""

    def test_the_prompt_and_the_saved_rows_have_the_marks_of_the_book(self):
        params = LLMGenParams(segmentation="auto")
        for style, inner in STYLES:
            with self.subTest(style=style):
                chunk = write(STORY, style, inner)
                analysis, = get_analyses([chunk])
                rows = get_rows(STORY, inner)
                for ask, context, options in ((worker.segment_chunk_adaptively, (), {"quote_decision": (None, None)}),
                                              (worker.segment_chunk_with_context, ("Before.", "After."), {})):
                    client = get_client(rows)
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(rows, ask(client, "stub", chunk, *context, params, quote_analysis=analysis, **options))
                    sent = json.dumps(client.chat.completions.create.call_args.kwargs["messages"], ensure_ascii=False)
                    self.assertIn(json.dumps(chunk, ensure_ascii=False)[1:-1], sent)
                # The marks settle a chunk for which the model gives no answer.
                with contextlib.redirect_stdout(io.StringIO()):
                    settled = worker.segment_chunk_adaptively(get_client([]), "stub", chunk, params, quote_analysis=analysis)
                self.assertEqual(*([row for row in found if row["type"] == "SPOKEN"] for found in (rows, settled)))

    def test_the_marks_settle_each_chunk_that_they_settle_in_the_american_twin(self):
        params = LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        params.auto_quote_roles = worker.get_auto_quote_policy(worker.NATIVE_AUTO_QUOTE_PLAN)
        parts = (write(STORY, "[]", "{}"), "[Don't go o'er there, {he} said,] said Mara. She didn't look. [I can't.]",
                 "[Go home,] said Mara. The dogs' food was gone.", "Nobody came.")
        for style, inner in STYLES:
            with self.subTest(style=style):
                chunks, twin = ([write([part], *marks) for part in parts] for marks in ((style, inner), ("“”", "‘’")))
                analyses = get_analyses(chunks)
                settled, expected = ([resolution for _, resolution, _ in worker.get_step1_quote_decisions(found, params, read)]
                                     for found, read in ((chunks, analyses), (twin, get_analyses(twin, ""))))
                self.assertEqual(["quote_presegmented"] * 3 + [None], expected)
                if inner == "‚'":
                    self.assertEqual([expected[0], None, *expected[2:]], settled)  # The typed closer can be an apostrophe.
                    continue
                self.assertEqual(expected, settled)
                client = get_client([])
                with contextlib.redirect_stdout(io.StringIO()):
                    saved = worker.segment_chunk_adaptively(client, "stub", chunks[1], params, quote_analysis=analyses[1])
                client.chat.completions.create.assert_not_called()
                self.assertEqual(read_rows(write(["+Don't go o'er there, {he} said,"], style, inner),
                                           "-said Mara. She didn't look.", "+I can't."), saved)


class FailedReplyTests(unittest.TestCase):
    """Without a usable reply the marks may stand only where they leave nothing open. Main refused these chunks."""
    CASES = (  # (paragraphs, whether the closer is also the apostrophe that makes the end doubtful)
        ("[Go to the boys’ boat, said Mara. The rain went on.", True),
        ("[Go to the boys’ boat and the girls’ boat, said Mara. The rain went on.", True),
        ("[Go to the boys’ boat, said Mara. The rain went on.\n\n[Good,] he said.", True),
        ("She saw the [Tern] and went home. [Good,] he said.", False),
    )

    @staticmethod
    def get_saved(chunks, number, reply="no rows", **limits):
        """-> (analysis, rows, how Step 1 got them) of one chunk for which the model always gives `reply`"""
        params, labels = LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True, **limits), []
        params.auto_quote_roles = worker.get_auto_quote_policy(worker.NATIVE_AUTO_QUOTE_PLAN)
        analysis = get_analyses(chunks)[number]
        with contextlib.redirect_stdout(io.StringIO()):
            rows = worker.segment_chunk_adaptively(get_client(reply), "stub", chunks[number], params, resolution_sink=labels, quote_analysis=analysis)
        return analysis, rows, labels

    def test_a_doubtful_end_and_an_undecided_term_are_not_guessed(self):
        for style, inner in STYLES:
            for part, is_possessive in self.CASES:
                if is_possessive and style not in ("‘’", "''", "‚’"):
                    continue
                with self.subTest(style=style, part=part):
                    chunk = write([part.replace("’", style[1] if is_possessive else "’")], style, inner)
                    analysis, rows, labels = self.get_saved([write(STORY, style, inner), chunk], 1)
                    self.assertEqual(([], ["fail"]), (rows, labels))
                    self.assertEqual(is_possessive, worker.is_speech_end_doubtful(analysis))

    def test_a_doubtful_end_is_not_guessed_at_a_cut_or_in_a_piece_that_is_too_long_to_ask(self):
        doubt, filler = "[Go to the boys’ boat, said Mara. The rain went on.", "The rain went on and the boats lay still. " * 100
        small = {"max_tokens": 1024, "hard_max_tokens": 1024, "context_length": 4096}
        for style, inner in (("‘’", "“”"), ("''", '""'), ("‚’", "„”")):
            for parts, limits in (([f"{doubt}\n\nMara sat down. [We went home and then we", "waited.] The rain went on."], {}),
                                  ([f"{filler}\n\n{doubt}"], small)):
                with self.subTest(style=style, limits=limits):
                    chunks = [write(STORY, style, inner), *(write([part.replace("’", style[1])], style, inner) for part in parts)]
                    self.assertEqual(([], ["fail"]), self.get_saved(chunks, 1, **limits)[1:])

    def test_the_marks_still_settle_what_they_settle_in_the_american_twin(self):
        part = "He copied the old motto [We never close.] in blue paint.\n\nThen he looked up: [The shop is shut, my dear.] He left."
        for style, inner in (*STYLES, ("“”", "‘’")):
            with self.subTest(style=style):
                _, rows, labels = self.get_saved([write(STORY, style, inner), write([part], style, inner)], 1)
                self.assertEqual(["We never close.", "The shop is shut, my dear."], [row["text"] for row in rows if row["type"] == "SPOKEN"])
                self.assertEqual(["quote_continuation_fallback"], labels)

    def test_the_marks_still_settle_a_speech_that_only_the_chunk_edge_cuts(self):
        for style, inner in (("‘’", "“”"), ("””", "’’"), ("‚‘", "„“")):
            with self.subTest(style=style):
                chunks = [write([part], style, inner) for part in (
                    write(STORY, "[]", "{}"), "Mara sat down. [We went home and then we", "waited.] The rain went on.")]
                analysis, rows, _ = self.get_saved(chunks, 1)
                self.assertEqual(read_rows("-Mara sat down.", "+We went home and then we"), rows)
                self.assertFalse(worker.is_speech_end_doubtful(analysis))
                # In a British book the cut speech can also be a passage that the narrator quotes, so the model is asked first.
                self.assertEqual(style == "‘’", worker.quote_regions_decision("auto", chunks[1], analysis) == (None, None))


WORDS = ("Good morning,", "The boats are out.", "Who took it?", "No!", "I said {go home} twice.", "Then we wait.")
SPEECHES = st.sampled_from([f"[{words}]" for words in WORDS])
NARRATION = st.sampled_from(["The rain went on.", "He looked at the wall.", "Nobody came."])
PARAGRAPHS = st.one_of(
    SPEECHES, NARRATION, st.tuples(SPEECHES, st.sampled_from(["said Mara.", "Idris asked."])).map(" ".join),
    st.tuples(SPEECHES, st.just("she said."), SPEECHES).map(" ".join), st.tuples(NARRATION, SPEECHES).map(" ".join))


class SameReadingTests(unittest.TestCase):
    @given(st.lists(PARAGRAPHS, min_size=1, max_size=6), st.sampled_from(STYLES),
           st.data())
    def test_a_book_with_other_marks_has_the_same_reading(self, paragraphs, marks, data):
        story = [*STORY, *paragraphs]
        book, twin = write(story, *marks), write(story, "“”", "‘’")
        rows, twin_rows = get_rows(story, marks[1]), get_rows(story, "‘’")
        analysis, twin_analysis = get_analyses([book])[0], get_analyses([twin], "")[0]
        self.assertTrue(is_accepted(book, rows, analysis), book)
        for number in data.draw(st.lists(st.integers(0, len(rows) - 1), max_size=3)):
            for found in (rows, twin_rows):
                found[number] = dict(found[number], type="NARRATOR" if found[number]["type"] == "SPOKEN" else "SPOKEN")
        self.assertEqual(is_accepted(twin, twin_rows, twin_analysis), is_accepted(book, rows, analysis), (book, rows))


class SpeedTests(unittest.TestCase):
    def test_twice_the_book_takes_twice_the_steps(self):
        # Warm lazy regexes first so a cold compile never inflates the short count.
        for mod in PASS_QUALITY_FAMILY:
            lazy_regex.compile_all(mod)
        lazy_regex.compile_all(aisha_quote_conventions)
        lazy_regex.compile_all(aisha_dash_dialogue)
        lazy_regex.compile_all(dialogue_spans)
        for name, unit in {"a story": write(STORY, "‘’", "“”") + "\n\n", "only marks": "‘’" * 60, "openers": "‘a " * 60,
                           "closers": "a’ " * 60, "paragraphs of marks": "‘\n\n" * 60, "one-mark style": write(STORY, "””", "’’") + "\n\n"}.items():
            with self.subTest(name=name):
                short, long = (count_calls(lambda book=unit * size: qs.get_book_style(book)) for size in (20, 40))
                self.assertLess(long, 2.2 * short + 200)
                style = qs.get_book_style(unit * 20) or "‘’"
                short, long = (count_calls(lambda book=unit * size, style=style: pq.get_book_marks([book], style)) for size in (4, 8))
                self.assertLess(long, 2.6 * short + 500)
