"""Source preparation keeps the story exactly and cuts only what is not story (#4657, #4658, #4659).

Every book below is invented. The Project Gutenberg notices are shortened.
"""
import sys
import unittest

from hypothesis import example, given, strategies as st

from apostrophe_repair import looks_damaged, restore_stripped_apostrophes
from generate_script import get_preprocessed_source
from repair_source_encoding import check_source_health, preflight_source
from source_normalization import strip_known_front_matter, strip_publisher_matter
from tests import hypothesis_profile

STORY = [f"Mara counted lantern {i} and set it on the wall. Nobody asked her why." for i in range(60)]
CLEAN = "\n\n".join(f"“It’s nearly dawn,” she said by lantern {i}. “We don’t have long.”" for i in range(20))


def get_prepared(source, strip_front_matter=True):
    """The text generation reads: preparation, then the repair both generation paths share."""
    text, _report = get_preprocessed_source(source, strip_front_matter=strip_front_matter)
    return preflight_source(text)["text"]


class CleanTextKeepsItsWordsTests(unittest.TestCase):
    """#4657: the second apostrophe repair ran on every book."""

    LINES = (
        "Mara sat down, and she re-read the letter twice.",
        "They re-entered the hall by the side door.",
        "“If you re-open that gate, I’ll know,” said Tobin.",
        "Everyone in the guild feared that S-rank hunter.",
        "The prize was a sword that S rank hunters wanted.",
        "It was he D. Corrin had asked about.",
        "The form says that s/he must sign it.",
        "She once re‑read the note, and they re‐opened the gate.",
        "Elle s’irrita, puis Emma s’assit.",
        "L’avi i d’altres veïns van venir.",
    )

    def test_clean_lines_are_unchanged_in_a_clean_book(self):
        for line in self.LINES:
            with self.subTest(line=line):
                book = f"{CLEAN}\n\n{line}\n\n{CLEAN}"
                self.assertEqual(book, get_prepared(book))
                self.assertTrue(check_source_health(book)["healthy"])

    def test_a_clean_book_reports_no_repair(self):
        result = preflight_source(f"{CLEAN}\n\nThen she re-read the letter.")
        self.assertEqual({}, result["applied"])
        self.assertEqual([], result["messages"])

    def test_clean_text_without_any_apostrophe_is_unchanged(self):
        for text in ("The prize was a sword that S rank hunters wanted.",
                     "Don T. Corrin met the S rank hunters. He D. Marsh had sent them.",
                     "The can t-shirt stall was shut, so she re-read the sign.",
                     # "s" is the Czech word for "with".
                     "Petr s Janou odešel. Karel s Evou zůstal. Tomáš a Petr s bratrem mluvili."):
            with self.subTest(text=text):
                self.assertFalse(looks_damaged(text))
                self.assertEqual(text, get_prepared(text))

    @given(prefix=st.sampled_from(("once", "she", "They", "that", "you", "it", "I", "Miller", "can", "don")),
           clitic=st.sampled_from(("re", "s", "S", "d", "ll", "ve", "m", "t", "T")),
           hyphen=st.sampled_from("-‐‑"), tail=st.text("abcdefgh", min_size=1, max_size=6),
           damaged=st.booleans())
    @example(prefix="she", clitic="re", hyphen="-", tail="read", damaged=False)
    @example(prefix="can", clitic="t", hyphen="-", tail="shirt", damaged=True)
    def test_a_hyphenated_word_is_never_split(self, prefix, clitic, hyphen, tail, damaged):
        phrase = f"{prefix} {clitic}{hyphen}{tail}"
        rest = "I don t know. " * 3 if damaged else CLEAN
        self.assertIn(phrase, get_prepared(f"{rest}\n\nThen {phrase} again."))


class DamagedTextIsStillRepairedTests(unittest.TestCase):
    """The gate must not cost a book the repair it had."""

    def test_a_stripped_book_is_repaired(self):
        self.assertEqual("She's late, and I don't know why. It was Miller's house. They're here.",
                         get_prepared("She s late, and I don t know why. It was Miller s house. They re here."))

    def test_a_double_hyphen_is_a_dash_and_ends_the_word(self):
        self.assertEqual("I don't know. He's--gone! I'm--well, you can't--look, it's Miller's--there.",
                         get_prepared("I don t know. He s--gone! I m--well, you can t--look, it s Miller s--there."))
        for hidden in ("the d--d fool", "I d--n him", "the S--family", "the S----s"):
            with self.subTest(hidden=hidden):
                self.assertEqual(f"I don't know {hidden}.", get_prepared(f"I don t know {hidden}."))

    def test_a_lone_break_in_a_clean_book_is_repaired(self):
        # Clean public-domain novels hold a few of these. "can t" has no other reading.
        # The one break must not bring the other rules back: "that S rank" is right as it is.
        book = f"{CLEAN}\n\n“You can t make that S rank hunter wait,” said Tobin.\n\n{CLEAN}"
        self.assertEqual(book.replace("can t", "can’t"), get_prepared(book))
        self.assertEqual([{"issue": "stripped_apostrophes", "count": 1}],
                         [{key: finding[key] for key in ("issue", "count")}
                          for finding in check_source_health(book)["findings"]])

    def test_dialect_that_only_looks_broken_is_kept(self):
        book = f"{CLEAN}\n\n“I can t’ink without my hat,” he said."
        self.assertEqual(book, get_prepared(book))

    def test_capitals_keep_their_case(self):
        self.assertEqual("I DON’T KNOW.", preflight_source("I DON T KNOW.")["text"])

    def test_formal_prose_is_repaired_from_its_names_alone(self):
        # Older novels never say "don't", so a stripped copy shows only "Hester s letter".
        source = ("The governor of the town read Corrin s letter to the council. Then the clerk took "
                  "Mara s book to the hall. The mother of the boy kept Tobin s lantern in the house.")
        repaired = source.replace("Corrin s", "Corrin's").replace("Mara s", "Mara's").replace("Tobin s", "Tobin's")
        self.assertTrue(looks_damaged(source))
        self.assertEqual(repaired, restore_stripped_apostrophes(source)[0])
        self.assertEqual(repaired, get_prepared(source))

    def test_names_alone_need_three_breaks_and_english_text(self):
        for source in ("In the hall the clerk took Mara s book to the desk by the door. The boy kept Tobin s lantern.",
                       "In the list the clerk put the birds as Falco s. and Corvus s. and Turdus s. by the door.",
                       "Petr s nimi, Karel s nimi, Tomas s nimi."):
            with self.subTest(source=source):
                self.assertFalse(looks_damaged(source))

    def test_three_names_in_a_book_with_its_apostrophes_are_not_damage(self):
        book = f"{CLEAN}\n\nThe clerk saw that the Falco s was with the Turdus s and the Corvus s in the hall."
        self.assertFalse(looks_damaged(book))
        self.assertEqual(book, get_prepared(book))


class RightsPageTests(unittest.TestCase):
    """#4658: removal stopped at the first ordinary sentence of the rights page."""

    HEAD = ["Copyright", "Lantern Days", "Cover art by Tobin Ash",
            "This book is a work of fiction. The people in it are invented."]
    SENTENCE = "Lantern Press believes that writers should be paid."
    TAIL = ["All rights reserved.", "First published in 2019.", "ISBN: 978-0-00-000000-0"]

    def strip(self, paragraphs):
        source = "\n\n".join(paragraphs)
        text, report = strip_publisher_matter(source)
        self.assertEqual(text, get_preprocessed_source(source)[0])
        return text.strip().split("\n\n"), report

    def test_a_sentence_does_not_end_the_rights_page(self):
        for page in (self.HEAD + self.TAIL,
                     self.HEAD + [self.SENTENCE] + self.TAIL,
                     self.HEAD + ["© 2019 Tobin Ash", self.SENTENCE,
                                  "The press is not responsible for websites."] + self.TAIL,
                     ["Copyright", self.SENTENCE, "All rights reserved.", "First published in 2019."]):
            with self.subTest(page=page):
                self.assertEqual((STORY, {"front_paragraphs": len(page), "back_paragraphs": 0}),
                                 self.strip(page + STORY))
                self.assertEqual((STORY, {"front_paragraphs": 0, "back_paragraphs": len(page)}),
                                 self.strip(STORY + page))

    def test_a_loose_rights_line_still_counts_before_any_sentence(self):
        page = ["Copyright", "All rights reserved under every treaty"]
        self.assertEqual((STORY, {"front_paragraphs": 2, "back_paragraphs": 0}), self.strip(page + STORY))

    def test_the_story_after_a_rights_page_is_kept(self):
        # Each last item is not proof that the page goes on: no clear rights line follows
        # the sentence, or it comes too late, or the story has already begun.
        opening = "Mara read the notice on the gate."
        rights = "All rights reserved."
        for middle in (
                [opening],
                [opening, "Contents", "Two lanterns and a rope."],
                [opening, "Title: The Long Night", "Nobody had read it."],
                [opening, "Translation by moonlight was slow work."],
                [opening, "First published in 1987, the notice had made her famous."],
                [opening, "All rights reserved, the notice said."],
                [opening, "ISBN 978-0-00-000000-0 was written under it."],
                [opening, "She waited.", "Nobody came.", "The gate stayed shut.", "Dawn came.", rights],
                [opening, "“Who wrote this?”", rights],
                [opening, "She waited by the gate and counted. " * 12, rights],
                ["Chapter 1", opening, rights],
                ["CHAPTER I.", opening, rights],
                [opening, "Chapter 2", rights],
                ["Prologue", opening, rights]):
            with self.subTest(middle=middle):
                kept = [paragraph.strip() for paragraph in middle] + STORY
                got, report = self.strip(self.HEAD + kept)
                self.assertEqual(kept, got)
                self.assertEqual(len(self.HEAD), report["front_paragraphs"])
                got, report = self.strip(kept[::-1] + self.HEAD[::-1])
                self.assertEqual(kept[::-1], got)
                self.assertEqual(len(self.HEAD), report["back_paragraphs"])

    def test_a_story_that_opens_with_a_sentence_is_kept_whole(self):
        for source in ([self.SENTENCE] + self.TAIL + STORY, STORY + self.TAIL + [self.SENTENCE]):
            with self.subTest(first=source[0]):
                self.assertEqual((source, {"front_paragraphs": 0, "back_paragraphs": 0}), self.strip(source))

    @given(sentences=st.lists(st.sampled_from((SENTENCE, "Mara opened the door.", "Nobody spoke!", "Was it dawn?")),
                              max_size=6),
           rights=st.sampled_from(("All rights reserved.", "© 2019 Lantern Press", "ISBN: 978-0-00-000000-0")),
           reverse=st.booleans())
    @example(sentences=[SENTENCE], rights="All rights reserved.", reverse=False)
    def test_only_a_rights_line_within_four_paragraphs_carries_the_run(self, sentences, rights, reverse):
        page = ["© 2019 Lantern Press"] + sentences + [rights]
        source = STORY + page[::-1] if reverse else page + STORY
        removed = len(page) if len(sentences) < 5 else 1
        got, _report = self.strip(source)
        self.assertEqual(source[:len(source) - removed] if reverse else source[removed:], got)


NOTICE_TOP = ("The Project Gutenberg eBook of Lantern Days\n\n"
              "This ebook is for the use of anyone anywhere, under the terms\n"
              "of the Project Gutenberg License included with this ebook.\n\n"
              "Title: Lantern Days\n\nAuthor: Tobin Ash\n\nLanguage: English\n\n")
START = "*** START OF THE PROJECT GUTENBERG EBOOK LANTERN DAYS ***"
END = "*** END OF THE PROJECT GUTENBERG EBOOK LANTERN DAYS ***"
LICENCE = ("\n\nUpdated editions will replace the previous one.\n\n"
           "START: FULL LICENSE\n\nTHE FULL PROJECT GUTENBERG LICENSE\n\n"
           "1.A. By reading any part of this Project\nGutenberg work, you agree to the terms.\n\n"
           + "\n\n".join(f"1.E.{i}. You may charge a fee for copies." for i in range(1, 5))
           + "\n\nProject Gutenberg is a registered trademark.\n\n"
           + "\n\n".join(f"1.F.{i}. Keep this notice in every copy." for i in range(1, 6))
           + "\n\nThis website includes information about Project Gutenberg.\n")


class GutenbergNoticeTests(unittest.TestCase):
    """#4659: about 3,000 words of licence were read aloud after the story."""

    # A title page and an epigraph belong to the book. A contents heading must not take them away.
    BODY = ("\n\n\n\nLANTERN DAYS\n\nby Tobin Ash\n\n‘Who keeps the light?’\n\nContents\n\n"
            + "\n\n".join(STORY) + "\n\nTHE END\n\n\n\n")

    def test_the_notices_go_and_the_book_stays_exact(self):
        source = NOTICE_TOP + START + self.BODY + END + LICENCE
        text, report = get_preprocessed_source(source)
        self.assertEqual(self.BODY.strip(), text.strip())
        self.assertIs(str, type(text))
        self.assertEqual({"front_paragraphs": 0, "back_paragraphs": 0}, report["publisher_matter"])
        self.assertEqual({"removed_chars": len(source) - len(text),
                          "removed_lines": source.count("\n") - text.count("\n")},
                         report["front_matter_removed"])

    def test_the_front_matter_option_keeps_the_notices(self):
        source = NOTICE_TOP + START + self.BODY + END + LICENCE
        text, report = get_preprocessed_source(source, strip_front_matter=False)
        self.assertEqual(source, text)
        self.assertIsNone(report["front_matter_removed"])

    def test_older_markers(self):
        for start, end in (
                ("***START OF THE PROJECT GUTENBERG EBOOK LANTERN DAYS***",
                 "***END OF THE PROJECT GUTENBERG EBOOK LANTERN DAYS***"),
                ("*** START OF THIS PROJECT GUTENBERG EBOOK LANTERN DAYS ***",
                 "End of Project Gutenberg's Lantern Days, by Tobin Ash\n\n"
                 "*** END OF THIS PROJECT GUTENBERG EBOOK LANTERN DAYS ***"),
                ("*** START OF THE PROJECT GUTENBERG EBOOK LANTERN DAYS, OR,\nTHE LONG NIGHT ***",
                 "End of the Project Gutenberg EBook of Lantern Days, or,\nThe Long Night, by Tobin Ash\n\n\n"
                 "*** END OF THE PROJECT GUTENBERG EBOOK LANTERN DAYS, OR,\nTHE LONG NIGHT ***")):
            for newline in ("\n", "\r\n"):
                with self.subTest(start=start, newline=newline):
                    source = (NOTICE_TOP + start + self.BODY + end + LICENCE).replace("\n", newline)
                    self.assertEqual(self.BODY.strip().replace("\n", newline),
                                     strip_known_front_matter(source)[0].strip())

    def test_one_marker_is_enough_for_its_own_notice(self):
        for source in (NOTICE_TOP + START + self.BODY, self.BODY + END + LICENCE, self.BODY + END,
                       START + self.BODY):
            with self.subTest(start=source[:20], end=source[-20:]):
                self.assertEqual(self.BODY.strip(), get_preprocessed_source(source)[0].strip())

    def test_other_text_in_the_same_file_is_kept(self):
        # People join files. Text before the header or after the licence is not a notice.
        other = "\n\n".join(f"Tobin rowed past buoy {i}. The tide was slow." for i in range(30))
        mention = "The Project Gutenberg eBook of Lantern Days lay open on her desk."
        book = NOTICE_TOP + START + self.BODY + END + LICENCE
        for source, kept in ((other + "\n\n" + book, [other, self.BODY]),
                             (book + "\n\n" + other, [self.BODY, other]),
                             (book + "\n\n" + book, [self.BODY, self.BODY]),
                             (book + "\n\nTobin slept.\n\n" + book, [self.BODY, "Tobin slept.", self.BODY]),
                             (book + "\n\n" + other + "\n\n" + book, [self.BODY, other, self.BODY]),
                             (book + "\n\n" + other + "\n\n" + START + self.BODY, [self.BODY, other, self.BODY]),
                             (mention + "\n\n" + other + "\n\n" + book, [mention, other, self.BODY]),
                             (book + "\n\n" + other + "\n\n" + mention, [self.BODY, other, mention])):
            with self.subTest(kept=len(kept)):
                text, _report = get_preprocessed_source(source)
                self.assertEqual("\n\n".join(kept).split(), text.split())

    def test_books_without_the_notice_are_untouched(self):
        for line in ("*** START OF PART TWO ***", "*** END OF PART ONE ***",
                     "She typed *** END OF THE PROJECT GUTENBERG EBOOK *** and laughed.",
                     "She typed *** END OF THE PROJECT GUTENBERG EBOOK ***",
                     "*** END OF THE PROJECT GUTENBERG EBOOK was the last line she typed.",
                     "He found the file on Project Gutenberg.", "* * *"):
            with self.subTest(line=line):
                source = "\n\n".join(STORY[:30] + [line] + STORY[30:])
                self.assertEqual((source, None), strip_known_front_matter(source))
                self.assertEqual(source, get_preprocessed_source(source)[0])

    def test_a_file_that_holds_only_the_notices_is_left_for_the_later_checks(self):
        source = NOTICE_TOP + START + "\n\n" + END + LICENCE
        self.assertEqual((source, None), strip_known_front_matter(source))

    @given(paragraphs=st.lists(st.sampled_from((
               "Contents", "Copyright", "© 1905", "All rights reserved.", "CHAPTER I", "THE END", "***",
               "Mara opened the door.", "“Who is there?”", "Title: Lantern Days", "End of the first part.")),
               min_size=1, max_size=12))
    @example(paragraphs=["LANTERN DAYS", "by Tobin Ash", "‘Who keeps the light?’", "Contents", "CHAPTER I"])
    def test_everything_between_the_markers_survives(self, paragraphs):
        body = "\n\n" + "\n\n".join(paragraphs) + "\n\n"
        text, _report = get_preprocessed_source(NOTICE_TOP + START + body + END + LICENCE)
        self.assertEqual(body.strip(), text.strip())


class ProfileTests(unittest.TestCase):
    def test_the_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(3, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
