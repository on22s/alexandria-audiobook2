"""The pages before a story: contents lists (#4694), headings joined to a rights line (#4686), and
rights notices that go on with where to ask for permission (#4688).

Every book below is invented.
"""
import sys
import time
import unittest

from hypothesis import example, given, strategies as st

from generate_script import get_preprocessed_source
from source_normalization import strip_publisher_matter
from tests import hypothesis_profile, test_source_prep_clean_text as base

STORY = base.STORY
HEAD = base.RightsPageTests.HEAD
SENTENCE = base.RightsPageTests.SENTENCE
BY_MEANS = "".join(f"by means {i}, " for i in range(110))


class RightsNoticeTests(unittest.TestCase):
    def strip(self, paragraphs):
        source = "\n\n".join(paragraphs)
        text, report = strip_publisher_matter(source)
        self.assertEqual(text, get_preprocessed_source(source)[0])
        return text.strip().split("\n\n"), report

    # #4688: where to ask for permission, after the usual words.
    COPYING = "All rights reserved. No part of this book may be copied without permission."
    PERMISSIONS = ("For permissions contact:",
                   "For permissions contact: permissions@lantern.example.com",
                   "For permissions, please contact Lantern Press, Inc., 12 Harbor St., Oslo.",
                   "For information address Lantern Press, 12 Harbor Street, New York, N.Y. 10001.",
                   "For information, address: St. Alder Books, a division of Lantern Media, P.O. Box 12, Oslo.",
                   "For information about permission to reproduce parts of this book, write to Permissions, "
                   "Lantern Press, 12 Harbor Street, Oslo, or visit www.lantern.example/rights.",
                   "For permission requests, write to the publisher, addressed “Attention: Permissions Coordinator,” "
                   "at the address below.",
                   "Requests for permission should be sent to the Permissions Department, Lantern Press.",
                   "All inquiries should be addressed to Lantern Press.",
                   "If you would like to use material from the book (other than for review purposes), prior written "
                   "permission must be obtained by contacting the publisher at permissions@lantern.example.com. "
                   "Thank you for your support of the author’s rights.",
                   "Reprinted by permission.",
                   "For permissions contact Ash & Sons, c/o the copyright owner, or visit rights.example.com/ask.",
                   "For permissions contact Lantern Press, Tel:555-1234, or write to contact@lantern.example.com:Press.",
                   "For permission to copy excerpts write to contact@lantern.example.com",
                   # The period of "Inc.", "N.Y." and "Co." also ends the sentence here.
                   "Used by permission of Lantern Inc. For information about permission to copy excerpts, write to Ash, N.Y. "
                   "All requests should be sent to Ash & Co. Thank you for your support of the author’s rights.",
                   # Here the words that ask come twice.
                   "Requests for notes that should be made public should be sent to Lantern Press.",
                   "If you would like to use the book, please contact us or please contact Lantern Press.",
                   "If you would like to use the book, please contact us, or for a part of the work (other than for review "
                   "purposes, for a class at a school, or for any use that the law allows), please contact Lantern Press.")

    def test_a_notice_goes_on_with_where_to_ask(self):
        long_notice = f"{self.COPYING[:-1]}, {BY_MEANS[:300]}or at all. {self.PERMISSIONS[9]}"
        self.assertGreater(len(long_notice), 400)
        for notice in (*(f"{self.COPYING} {more}" for more in self.PERMISSIONS),
                       *(f"All rights reserved. {more}" for more in self.PERMISSIONS),
                       f"All rights reserved under copyright law. {self.PERMISSIONS[1]}",
                       f"{self.COPYING}\nFor permissions contact:\nLantern Press\n12 Harbor Street", long_notice):
            with self.subTest(notice=notice):
                page = ["Copyright", SENTENCE, notice]
                self.assertEqual((STORY, {"front_paragraphs": 3, "back_paragraphs": 0}), self.strip(page + STORY))
                self.assertEqual((STORY, {"front_paragraphs": 0, "back_paragraphs": 3}), self.strip(STORY + page))

    def test_a_story_sentence_after_a_notice_is_kept(self):
        contact = "For information address Lantern Press, 12 Harbor St."
        for more in ("Mara folded the letter.", f"{contact} Mara folded the letter.",
                     f"{self.PERMISSIONS[1]}. Mara folded the letter.",
                     "For information address Lantern Press, the notice said.",
                     "For information address Lantern Press, Mara read aloud.",
                     "For permissions contact the clerk at the gate.",
                     "For information Mara went to the gate.",
                     "For information about the lantern, contact Mara at the gate.",
                     "For information about the lantern, contact Mara.",
                     "Requests for bread should be sent to the baker.",
                     "If you would like to use the book, ask Mara for permission.",
                     "Thank you for your support of the harbor.",
                     "For permissions contact “Mara” at the press.",
                     "Reprinted by permission. Mara laughed.",
                     "For permissions contact Lantern Press. Under copyright law, Mara owed him a song."):
            for notice in (f"{self.COPYING} {more}", f"All rights reserved. {more}"):
                with self.subTest(notice=notice):
                    kept = [notice, "All rights reserved."] + STORY
                    self.assertEqual((kept, {"front_paragraphs": len(HEAD), "back_paragraphs": 0}),
                                     self.strip(HEAD + kept))

    def test_a_shout_is_no_notice(self):
        for shout in ("All rights reserved!", "All rights reserved! For permissions contact Lantern Press."):
            with self.subTest(shout=shout):
                self.assertEqual(shout, self.strip([*HEAD, shout, *STORY])[0][0])

    def test_a_legal_term_in_a_second_sentence_is_kept(self):
        kept = [f"{self.COPYING} Under copyright law, Mara owed him a song.", "All rights reserved."] + STORY
        self.assertEqual(kept, self.strip(HEAD + kept)[0])

    def test_a_notice_is_read_in_a_moment(self):
        # "U.S.," once matched in two ways, so each one more doubled the time. Fifty never finished.
        contact = "All rights reserved. For permissions contact "
        for notice in (f"{self.COPYING[:-1]} in the {'U.S., ' * 23}?", f"{contact}{'Press The Of And ' * 8}folded",
                       f"{contact}{'N.Y. ' * 30}folded", f"{contact}{'a.b.c@d.e.f ' * 25}folded"):
            with self.subTest(notice=notice[:70]):
                kept = [notice] + STORY
                started = time.process_time()
                self.assertEqual("\n\n".join(kept), strip_publisher_matter("\n\n".join(HEAD + kept))[0])
                self.assertLess(time.process_time() - started, 1)

    def test_a_long_story_paragraph_that_opens_like_a_notice_is_kept(self):
        for story in (f"{self.COPYING} {'Mara counted the lanterns again. ' * 15}".strip(),
                      f"{self.COPYING[:-1]}, {BY_MEANS}or at all."):
            with self.subTest(size=len(story)):
                kept = [story] + STORY
                self.assertEqual(kept, self.strip(HEAD + kept)[0])

    def test_a_heading_joined_to_a_rights_line_is_kept(self):
        # #4686: no blank line between the rights line and the start of the book.
        for rights in ("Copyright © 2019 Tobin Ash", "All rights reserved.", "© 2019 Tobin Ash\nLantern Press, Oslo"):
            for heading in ("Part One", "Part Twenty One", "Chapter One.", "Book Two", "Preface", "Foreword", "1", "12.",
                            "IV"):
                for opening in ([f"{rights}\n{heading}\nMara opened the gate."], [f"{rights}\n{heading}", "Mara ran."]):
                    with self.subTest(opening=opening):
                        kept = opening + STORY
                        self.assertEqual((kept, {"front_paragraphs": len(HEAD), "back_paragraphs": 0}),
                                         self.strip(HEAD + kept))

    def test_nothing_below_a_joined_heading_goes(self):
        kept = ["© 2019 Tobin Ash\nPart One", "Mara read the stone", "© 1889 Lantern Press", *STORY]
        self.assertEqual((kept, {"front_paragraphs": len(HEAD), "back_paragraphs": 0}), self.strip(HEAD + kept))

    def test_a_title_or_a_number_on_the_rights_page_is_not_a_heading(self):
        for page in (["© 2019 Tobin Ash\nPart One\nISBN: 978-0-00-000000-0"],
                     ["© 2019 Tobin Ash\nLantern Days\nPart One", "ISBN: 978-0-00-000000-0"],
                     ["Lantern Days\nPart One", "© 2019 Tobin Ash"],
                     ["Lantern Days\nPart One", "by Tobin Ash", "© 2019 Tobin Ash"],
                     ["Copyright ©\n2019\nTobin Ash"],
                     ["© 2019 Tobin Ash\nPart One of the Lantern Days"]):
            with self.subTest(page=page):
                self.assertEqual((STORY, {"front_paragraphs": len(page), "back_paragraphs": 0}),
                                 self.strip(page + STORY))

    def test_a_contents_page_is_no_joined_heading(self):
        # "Copyright" and "Contents" are entries here, and so are "Afterword" and "Part One" below them.
        entries = ["Cover", "Title Page", "Copyright", *(f"Chapter {i} The Gate" for i in range(1, 6)), "Afterword"]
        for page in (["Contents", "\n".join(entries), "Navigation\nTable of Contents"],
                     ["Contents\nPreface\n" + "\n".join(entries[3:])],
                     ["© 2019 Tobin Ash", "Contents\nPreface\nThe Gate\nThe Road", "The Harbor", "ISBN 978-1-2345-6789-7"]):
            with self.subTest(page=page):
                self.assertEqual((STORY, {"front_paragraphs": 0, "back_paragraphs": len(page)}), self.strip(STORY + page))

    def test_a_quoted_attention_line_is_story(self):
        kept = ["“Attention: Mara”", "Names: Tobin Ash, Mara Venn", *STORY]
        self.assertEqual((kept, {"front_paragraphs": len(HEAD), "back_paragraphs": 0}), self.strip(HEAD + kept))

    def test_no_page_takes_long(self):
        verses = "© 2019 Tobin Ash\n" + "\n".join(f"{i}\nMara lit lantern {i}" for i in range(4000))
        pair = ("One lantern", "Two lanterns")
        contents = "\n".join(["Contents", "Preface", *pair * 2000, "Preface", *(
            line for i in range(4000) for line in (*pair, f"Mara lit lantern {i} and went on."))])
        # Each of these had two readings or more, so every repeat doubled the time.
        requests = {
            "All rights reserved. For information, visit ": (
                "www.lantern.example.com, ", "Used by permission of Lantern Inc. ", "https://lantern.example.com:80/a, ",
                "https://lantern.example.com/a:Press, ", "lantern.example.com/a:Press, ", "www.lantern.example.com/a:The:Press "),
            "All rights reserved. ": (
                "For permission rights rights call Press. ", "For permission rights contact rights contact Press. ",
                "For information about permission to reproduce copies of excerpts, write to Permissions. ",
                "If you would like to use the book the book please contact please contact Press. ")}
        pages = [f"{start}{request * (1100 // len(request))}and she ran."
                 for start, words in requests.items() for request in words]
        started = time.process_time()
        for page in (verses, contents, *pages):
            strip_publisher_matter("\n\n".join([page, *STORY]))
        self.assertLess(time.process_time() - started, 5)


def get_chapters(headings, size=10):
    """A story of `size` paragraphs under each heading."""
    return [paragraph for index, heading in enumerate(headings)
            for paragraph in (heading, *(f"Mara lit lantern {index}.{i} and went on. Nobody saw her." for i in range(size)))]


class ContentsPageTests(unittest.TestCase):
    """#4694: a contents list with one line per chapter was read aloud."""

    TITLES = ["Chapter 1: The Gate", "Chapter 2: The Road", "Chapter 3: Who Is There?", "Epilogue"]

    def strip(self, source):
        text, report = strip_publisher_matter(source)
        self.assertEqual(text, get_preprocessed_source(source)[0])
        return text, report

    def check(self, page, body, before=(), front=None):
        """The page goes, and the rest stays exactly."""
        text, report = self.strip("\n\n".join([*before, *page, *body]))
        self.assertEqual([*before, *body], text.split("\n\n"))
        self.assertEqual({"front_paragraphs": len(page) if front is None else front, "back_paragraphs": 0}, report)

    def test_the_list_goes_and_the_book_stays(self):
        plain = ["The Gate", "The Road", "The Sea"]
        for heading in ("Contents", "CONTENTS.", "Table of Contents", "— Contents —", "Table of Contents Page"):
            for titles in (self.TITLES, plain, ["1. The Gate.", "2. The Road.", "3. The Sea."], ["I", "II", "III"],
                           ["I. The Gate.", "II. The Road.", "III. The Sea.", "IV. The End."], ["Chapter 1", "Chapter 2"],
                           ["Who Is There?", "Run!", "Stop!", "The Gate", "Who Ran?", "The Road"],
                           ["The Gate", "The Road", "The Road"],
                           ["Part One", "Chapter 1", "Part Two", "Chapter 1", "Chapter 2"],
                           ["Part One", "Chapter 1", "Chapter 2", "Part Two", "Chapter 1", "Chapter 2"]):
                with self.subTest(heading=heading, titles=titles):
                    self.check([heading, *titles], get_chapters(titles))

    def test_a_list_in_one_paragraph(self):
        body = get_chapters(["The Gate", "The Road", "The Sea"])
        for page in ("Contents\nThe Gate\nThe Road\nThe Sea", "Contents\n\nThe Gate\nThe Road\nThe Sea"):
            with self.subTest(page=page):
                self.check(page.split("\n\n"), body)

    def test_the_book_prints_an_entry_another_way(self):
        body = ["CHAPTER 1", "The Gate", *STORY[:8], "CHAPTER 2", "The Road to the Sea", *STORY[8:]]
        for page in (["Chapter 1: The Gate", "Chapter 2: The Road to the Sea"],
                     ["Chapter 1: The Gate ..... 5", "Chapter 2: The Road to the Sea   17"],
                     ["Chapter 1: The Gate v", "Chapter 2: The Road\nto the Sea 17"]):
            with self.subTest(page=page):
                self.check(["Contents", *page], body)
        # The book prints this title on two lines, below its number.
        body = [line for part in body for line in part.replace("The Road to", "The Road\n\nto").split("\n\n")]
        self.check(["Contents", "Chapter 1: The Gate", "Chapter 2: The Road to the Sea"], body)

    def test_lines_that_return_nowhere_go_with_the_list(self):
        # An EPUB names its pages. A title can also differ in the book, or have a summary below it.
        for page in (["Cover", "Insert", "Title Page", "Copyright", *self.TITLES, "Lantern Newsletter"],
                     ["Page", self.TITLES[0], "Chapter 2: The Rode", *self.TITLES[2:]],
                     [self.TITLES[0], "Mara finds the gate.—Tobin sleeps.", self.TITLES[1], "* * *", *self.TITLES[2:]]):
            with self.subTest(page=page):
                self.check(["Contents", *page], get_chapters(self.TITLES))
        titles = [f"Chapter {i}" for i in range(1, 13)] + ["The Sea"]
        page = [line for title in titles[:-2] for line in (title, f"Mara finds {title}.—Tobin sleeps.")] + titles[-2:]
        self.check(["Contents", *page], get_chapters(titles))

    def test_a_label_that_the_book_prints_less_often_than_the_list(self):
        page = ["1. The Gate", "Read by Mara", "2. The Road", "Read by Tobin", "3. The Sea", "Read by Mara",
                "4. The End", "Read by Mara"]
        self.check(["Contents", *page], get_chapters([*page[:5], *page[6:]]))

    def test_the_rights_page_on_either_side_still_goes(self):
        rights = ["Copyright", "Lantern Days", "Cover art by Tobin Ash", "All rights reserved."]
        contents = ["Contents", *self.TITLES]
        body = get_chapters(self.TITLES)
        for page in (rights + contents, contents + rights, ["LANTERN DAYS", "by Tobin Ash", *contents]):
            with self.subTest(first=page[0]):
                self.check(page, body)

    def test_the_rights_page_ends_where_the_book_starts(self):
        # No keyword marks "The Gate", but the list does.
        titles = ["The Gate", "The Road", "The Sea", "The Harbor", "The Storm", "The End"]
        body = ["The Gate", "Mara read the notice.", "All rights reserved.", *STORY, *get_chapters(titles[1:])]
        self.check(["Contents", *titles], body)

    def test_a_story_before_the_first_listed_heading_is_kept(self):
        # Every opening line returns in the last chapter, as an entry would.
        for titles in (self.TITLES, ["The Gate", "The Road", "The Sea"]):
            for opening in (["“Run!”"], ["Stop!"], ["“Who is there?”", "“Mara.”"], ["Mara ran.", "Nobody saw her."],
                            ["The harbor’s on fire, Mara!", "Ring the bell, Tobin Ash!", "Hold the lantern gate!"],
                            ["Dear Mara,", "Come home."], ["Wait—"], ["‘Yes’"], ["「はい」"], ["* * *", "Mara ran."]):
                with self.subTest(titles=titles, opening=opening):
                    self.check(["Contents", *titles], [*opening, *get_chapters(titles), *opening, "The end."])
        # "... 3" without its number is no word, and neither is "* * *".
        self.check(["Contents", *titles], ["... 3", *get_chapters(titles), "* * *", "The end."])

    def test_a_line_after_story_text_is_no_entry(self):
        titles = ["The Gate", "The Road", "The Sea"]
        for opening in (["Mara opened the book at the first page."], ["Mara opened the book.", "A light", "A voice"],
                        ["Mara opened the book and then she turned to the next page " * 3 + "and read"],
                        [f"lantern {i} on the wall" for i in range(9)]):
            with self.subTest(opening=opening):
                body = [*opening, "LANTERN DAYS", *get_chapters(titles), "LANTERN DAYS", "The end."]
                self.check(["Contents", *titles], body)

    def test_the_first_chapter_heading_is_kept_when_a_later_part_repeats_it(self):
        titles = ["Preface", "Chapter 1", "Chapter 2"]
        body = get_chapters(["Chapter 1", "Chapter 2", "Preface", "Chapter 1", "Chapter 2", "Chapter 1", "Chapter 2"])
        self.check(["Contents", *titles], body)

    def test_a_file_that_holds_the_book_twice_keeps_both(self):
        # Every line returns, story and all. Only a contents list that is one may go.
        titles = ["The Gate", "The Road", "The Sea"]
        for book in (["Contents", *STORY, "THE END"], ["Contents", *get_chapters(titles), "THE END"],
                     ["Contents", "Prologue", *(f"“Go {i}!”" for i in range(30)), "The Gate", *STORY]):
            with self.subTest(book=book[:3]):
                source = "\n\n".join(["It was dark.", *book, *book])
                self.assertEqual(source, self.strip(source)[0])
        book = get_chapters(titles)
        self.check(["Contents", *titles], [*book, "Contents", *titles, *book])

    def test_a_short_first_chapter_is_kept_when_the_numbers_start_again(self):
        body = [paragraph for i in range(4) for paragraph in (f"Chapter {i % 2 + 1}", *STORY[4 * i:4 * i + 4])]
        source = "\n\n".join(["It was dark.", "Contents", *body, *STORY])
        self.assertEqual(source, self.strip(source)[0])

    def test_a_chapter_that_only_a_later_part_repeats_is_kept(self):
        # "Part One" is a picture in this book. Its "Chapter 1" returns in Part Two.
        titles = ["Part One: The Gate", "Part Two: The Road", "Afterword"]
        body = get_chapters(["Chapter 1", "Part Two: The Road", "Chapter 1", "Afterword"])
        self.check(["Contents", *titles], body)

    def test_an_opening_that_returns_line_by_line_is_kept(self):
        titles = [f"Chapter {i}" for i in range(1, 7)]
        chapters = get_chapters(titles)
        for opening in (["The lamp is low", "The harbor sleeps", "And no boat is home"],
                        ["When the lamp burns low", "And the harbor sleeps,", "Take the road below", "And carry the light alone."],
                        ["THE RULES", "1. Keep the lamp lit", "2. Count the boats", "3. Never open the gate"]):
            with self.subTest(opening=opening):
                self.check(["Contents", *titles], [*opening, *chapters, *opening, "The end."])

    def test_the_list_ends_where_the_opening_starts(self):
        titles, chapters = ["The Gate", "The Road", "The Sea"], get_chapters(["Chapter 1", "Chapter 2"])
        play = [part for act in range(3) for part in (f"ACT {act}", *(
            line for i in range(6) for line in (("ASH.", "KEEPER.")[i % 2], f"Lantern {act}.{i} went out.")))]
        for name, page, body in (
                ("the second contents line stands right above chapter 1", ["Cover", "Chapter 1", "Chapter 2", "Table of Contents"],
                 [chapters[0], "The lantern stone", *chapters[1:], "The lantern stone", "The end.", "Cover"]),
                ("each heading has two lines", ["Part One", "The Gate", "Mara", "Part Two", "The Road", "Tobin"],
                 ["Part One", "The Gate", "Mara", *STORY, "Part Two", "The Road", "Tobin", *STORY]),
                ("the first heading has other words, and sections have numbers", titles,
                 ["THE GATES", *(line for title in (*titles[1:], "") for line in ("1", *STORY, "2", *STORY, title) if line)]),
                ("the first and the last heading have two lines", ["Part One", *titles, "Part Two", "The End"],
                 ["Part One", *get_chapters(titles), "Part Two", "The End", *STORY]),
                ("a cast list", ["ACT 0", "ACT 1", "ACT 2"], ["Persons of the Play", "ASH", "KEEPER", *play])):
            with self.subTest(name):
                self.check(["Contents", *page], body)

    def test_labels_that_end_the_book_one_below_the_other_go_with_the_list(self):
        titles, labels = ["The Gate", "The Road", "The Sea"], ["Appendix", "Afterword", "Harbor Newsletter"]
        self.check(["Contents", *titles, *labels], [*get_chapters(titles), *labels])
        self.check(["Contents", *titles, *labels], [*get_chapters(titles), *labels[:2]])

    def test_the_first_heading_is_kept_when_the_list_does_not_name_it(self):
        def get_book(*headings):
            """Chapters with a name or a place below each heading."""
            return [part for heading in headings
                    for part in (*heading, *(f"Mara lit lantern {heading[0]}.{j} and went on." for j in range(8)))]

        titles = ["The Gate", "The Road", "The Sea", "The End"]
        words = [[f"CHAPTER {word}", title, name]
                 for word, title, name in zip(("ONE", "TWO", "THREE", "FOUR"), titles, ("MARA", "TOBIN") * 2, strict=True)]
        numbers = [f"Chapter {i}" for i in range(1, 13)]
        named = [[number, ("MARA", "TOBIN")[i % 2]] for i, number in enumerate(numbers)]
        others = ["Other books by Tobin Ash", "The Harbor"]
        for page, body in (
                ([*(f"{i}. {title}" for i, title in enumerate(titles, 1)), "Epilogue"], get_book(*words, ["Epilogue", "MARA"])),
                ([others[0], *numbers, "Epilogue"], [*others, *get_book(*named, ["Epilogue", "MARA"]), *others]),
                (numbers, get_book(["Prologue", "TOBIN"], *named)),
                # A name that comes back only once, below the last heading.
                (["Chapter 1", "Chapter 2", "Epilogue"], get_book(["CHAPTER ONE", "MARA"], ["Chapter 2", "TOBIN"], ["Epilogue", "MARA"])),
                (["Chapter 1: The Gate", "Chapter 2: The Road", "Chapter 3: The Sea"],
                 get_book(["CHAPTER ONE", "THE GATES", "MARA"], ["Chapter 2", "The Road", "TOBIN"], ["Chapter 3", "The Sea", "MARA"])),
                (["Part One: The Gate", "Part Two: The Road", "Part Three: The Sea"],
                 get_book(["PART ONE: THE GATES", "Chapter 1"], ["Chapter 2"], ["Part Two: The Road", "Chapter 1"], ["Chapter 2"],
                          ["Part Three: The Sea", "Chapter 1"], ["Chapter 2"]))):
            with self.subTest(page=page):
                text = self.strip("\n\n".join(["Contents", *page, *body]))[0].split("\n\n")
                self.assertEqual(body, text[-len(body):])

    def test_a_heading_in_pieces_below_a_second_contents_line_is_kept(self):
        # A text file made from an EPUB: large first letters stand alone, and a link says "Table of Contents".
        entries = [f"Chapter {i} The {name}" for i, name in enumerate(("Gate", "Road", "Sea", "End"), 1)]
        page = ["Contents", "\n".join(["Cover", "Insert", "Title Page", "Copyright", *entries, "Afterword", "Newsletter"]),
                "Navigation", "Begin Reading", "Table of Contents"]
        for number in ("1", "I"):
            with self.subTest(number=number):
                body = [part for i, name in enumerate(("GATE", "ROAD", "SEA", "END"), 1)
                        for part in ("CHA", "PT", f"ER {i}", f"THE {name}", number,
                                     *(f"Mara lit lantern {i}.{j} and went on." for j in range(10)))]
                self.assertEqual(body, self.strip("\n\n".join([*page, *body]))[0].split("\n\n")[-len(body):])

    def test_a_listed_rights_page_does_not_stop_its_own_removal(self):
        titles = ["Copyright", "The Gate", "The Road"]
        page = ["Contents", *titles, "Copyright", "Lantern Days", "Cover art by Tobin Ash", "All rights reserved."]
        self.check(page, get_chapters(titles[1:]))

    def test_no_list_means_no_cut(self):
        chapters = get_chapters(["Chapter 1", "Chapter 2", "Chapter 1", "Chapter 2"])
        for source in (["LANTERN DAYS", "It was dark.", "Contents", *chapters],
                       ["It was dark.", "Contents", "The Gate", "Chapter 9", *chapters],          # nothing returns
                       ["It was dark.", "Contents", "The Gate", *STORY, "The Gate", *STORY],     # one entry
                       ["It was dark.", "Contents", "“Yes.”", "“No.”", *STORY, "“Yes.”", "“No.”", "The end."],
                       ["It was dark.", "Contents", "The Sea", "The Gate", *STORY, "The Gate", *STORY, "The Sea"],
                       [*STORY, "Contents", "The Gate", "The Road", *get_chapters(["The Gate", "The Road"])],
                       # Too little text to know a list by: 19 lines after it, and 7 paragraphs in all.
                       ["It was dark.", "Contents", "The Gate", "The Road", "The Gate", *STORY[:8], "The Road", *STORY[8:17]],
                       ["Contents", "The Gate", "The Road", "The Gate", "Mara ran.\n" * 20, "The Road", "Mara slept."]):
            with self.subTest(source=source[:5]):
                self.assertEqual(("\n\n".join(source), {"front_paragraphs": 0, "back_paragraphs": 0}),
                                 self.strip("\n\n".join(source)))

    def test_a_short_book_is_safe(self):
        titles = ["The Gate", "The Road"]
        self.check(["Contents", *titles], ["The Gate", *STORY[:8], "The Road", *STORY[8:18]])

    def test_a_title_joined_to_the_contents_heading_keeps_its_break(self):
        titles = ["The Gate", "The Road"]
        source = "It was dark.\n\nLANTERN DAYS\nContents\nThe Gate\nThe Road\n\n" + "\n\n".join(get_chapters(titles))
        text, report = self.strip(source)
        self.assertEqual(["It was dark.", "LANTERN DAYS", *get_chapters(titles)], text.split("\n\n"))
        self.assertEqual({"front_paragraphs": 1, "back_paragraphs": 0}, report)

    def test_a_rights_page_at_the_end_stops_at_the_list(self):
        rights = ["The Gate", "© 2019 Tobin Ash" + "\nLantern Press" * 16, "The Road", "ISBN: 978-0-00-000000-0", "All rights reserved."]
        text, report = self.strip("\n\n".join([*STORY[:6], "Contents", "The Gate", "The Road", *rights]))
        self.assertEqual([*STORY[:6], "The Gate"], text.strip().split("\n\n"))
        self.assertEqual({"front_paragraphs": 3, "back_paragraphs": 4}, report)

    def test_every_line_ending(self):
        body = get_chapters(self.TITLES)
        for separator in ("\r\n\r\n", "\r\r", "\n\u3000\n", "\u2028\u2028", "\u2029"):
            with self.subTest(separator=separator):
                source = separator.join(["Contents", *self.TITLES, *body])
                self.assertEqual(separator.join(body), strip_publisher_matter(source)[0])

    def test_a_list_below_another_contents_heading(self):
        titles = ["The Gate", "The Road", "The Sea"]
        pictures = ["Contents", *(f"lantern {i} on the wall" for i in range(9))]
        self.check(["Table of Contents", *titles], get_chapters(titles), before=["It was dark.", *pictures])

    def test_no_text_takes_long(self):
        titles = [f"Chapter {i}: The Lantern" for i in range(1400)]
        repeated = "\n\n".join(["It was dark.", *(["Contents", *STORY[:9]] * 3000)])
        dots = "\n\n".join(["It was dark.", "Contents", "The Gate", "." * 60_000, *STORY, "The Gate"])
        started = time.process_time()
        self.check(["Contents", *titles], get_chapters(titles, 2))
        for source in (repeated, dots):
            self.assertEqual(source, strip_publisher_matter(source)[0])
        self.assertLess(time.process_time() - started, 5)

    @given(style=st.sampled_from(("Chapter {}", "Chapter {}: The {} Gate", "{}. The Gate", "The {} Gate", "{}")),
           count=st.integers(2, 12), labels=st.lists(st.sampled_from(("Cover", "Insert", "Title Page")), unique=True),
           opening=st.lists(st.sampled_from(("“Run!”", "Stop!", "Mara ran.", "Dear Mara,", "“No,” she said.",
                                             "It was dark, and the lanterns were out.")), max_size=4),
           joined=st.booleans())
    @example(style="Chapter {}", count=3, labels=[], opening=[], joined=False)
    @example(style="The {} Gate", count=3, labels=["Cover"], opening=["Stop!", "Mara ran."], joined=False)
    def test_the_page_goes_and_no_story_line_does(self, style, count, labels, opening, joined):
        titles = [style.format(i, i) for i in range(1, count + 1)]
        body = [*opening, *get_chapters(titles), *opening, "The end."]
        page = ["Contents", ("\n" if joined else "\n\n").join([*labels, *titles])]
        text, _report = self.strip("\n\n".join(page + body))
        self.assertEqual(body, text.split("\n\n"))

    @given(count=st.integers(3, 12), opening=st.lists(st.sampled_from(
               ("The lamp is low", "The harbor sleeps,", "And no boat is home", "Oh, Mara", "MARA", "London, 1889", "Run home;")),
               min_size=2, max_size=7, unique=True))
    @example(count=3, opening=["The lamp is low", "The harbor sleeps,", "And no boat is home"])
    def test_no_line_of_an_opening_that_returns_is_lost(self, count, opening):
        titles = [f"Chapter {i}" for i in range(1, count + 1)]
        body = [*opening, *get_chapters(titles), *opening, "The end."]
        text, _report = self.strip("\n\n".join(["Contents", *titles, *body]))
        self.assertEqual(body, text.split("\n\n")[-len(body):])

    def test_the_contents_list_goes_and_the_title_page_stays(self):
        titles = ["STORY OF THE DOOR", "THE LAST NIGHT"]
        title_page = "LANTERN DAYS\n\nby Tobin Ash\n\n‘Who keeps the light?’\n\n"
        book = "\n\n".join(get_chapters(titles))
        source = (f"{base.NOTICE_TOP}{base.START}\n\n{title_page}Contents\n\n " + "\n\n ".join(titles)
                  + f"\n\n\n{book}\n\n{base.END}{base.LICENCE}")
        text, report = get_preprocessed_source(source)
        self.assertEqual(title_page + book, text.strip())
        self.assertEqual({"front_paragraphs": 3, "back_paragraphs": 0}, report["publisher_matter"])
        kept = get_preprocessed_source(source, strip_front_matter=False)
        self.assertEqual((source, {"front_paragraphs": 0, "back_paragraphs": 0}), (kept[0], kept[1]["publisher_matter"]))

    def test_the_front_matter_option_keeps_the_list_of_any_book(self):
        titles, book = ContentsPageTests.TITLES, "\n\n".join(get_chapters(ContentsPageTests.TITLES))
        listed = "\n\n".join(["Contents", *titles, book])
        self.assertEqual(book, get_preprocessed_source(listed)[0])
        self.assertEqual(listed, get_preprocessed_source(listed, strip_front_matter=False)[0])

    def test_the_front_matter_option_keeps_packed_lists(self):
        titles = [f"Chapter {i}" for i in range(1, 5)]
        book = "\n\n".join(get_chapters(titles))
        rights = "Copyright © 2026 Alder Press"
        back = "\n".join(["Contents", "Copyright", "Preface", *titles, "Afterword"])
        for page in ("\n".join(["Contents", *titles]),
                     "\n\n".join(["Contents", "\n".join(titles)]),
                     "\n".join(titles), " ".join(["Cover", *titles]), " ".join(f"■ {i} Lantern" for i in range(1, 5)),
                     "• Prologue • The Gate • The Road", "• Cover\n• The Gate\n• Chapter One", "• Cover • I • II • III"):
            with self.subTest(page=page):
                source = "\n\n".join([rights, page, book, back])
                enabled, _ = get_preprocessed_source(source)
                self.assertEqual(book, enabled.rstrip("\n"))
                retained, report = get_preprocessed_source(source, strip_front_matter=False)
                self.assertEqual(f"{page}\n\n{book}", retained.rstrip("\n"))
                self.assertEqual({"front_paragraphs": 1, "back_paragraphs": 1}, report["publisher_matter"])

    def test_everything_below_a_kept_list_stays(self):
        kept = ["Contents\nThe Gate\nThe Road", "ISBN: 978-0-00-000000-0", *STORY]
        text, _report = get_preprocessed_source("\n\n".join(["© 2019 Tobin Ash", *kept]), strip_front_matter=False)
        self.assertEqual(kept, text.split("\n\n"))

    def test_bullets_on_a_rights_page_are_no_list(self):
        for line in ("Visit us at lantern.example.com • ash.example.com/lantern • harbor.example.com • tobin.example.com",
                     "OSLO • ROME • CAIRO • LIMA", "10 • 9 • 8 • 7 • 6 • 5",
                     "Book design • Volume I • Volume II • Design and Printing",
                     "Permissions contact Chapter City Press • Oslo • Rome • Lima",
                     "Book design by Mara Venn • Part of Lantern Media • Section editor Ida Holm • Oslo"):
            page = ["© 2019 Tobin Ash", line, "First Lantern edition 2019", "ISBN: 978-0-00-000000-0"]
            for option in (True, False):
                with self.subTest(line=line, option=option):
                    text, report = get_preprocessed_source("\n\n".join(page + STORY), strip_front_matter=option)
                    self.assertEqual(STORY, text.split("\n\n"))
                    self.assertEqual({"front_paragraphs": 4, "back_paragraphs": 0}, report["publisher_matter"])

    @given(suffixes=st.lists(st.sampled_from(("", ".", ":")), min_size=4, max_size=4))
    @example(suffixes=["", "", "", "."])
    def test_a_printers_key_with_punctuation_does_not_stop_the_scan(self, suffixes):
        key = " • ".join(f"{number}{suffix}" for number, suffix in zip(range(10, 6, -1), suffixes, strict=True))
        rights = ["Copyright © 2026 Alder Press", key, "ISBN: 978-0-00-000000-0"]
        text, report = get_preprocessed_source("\n\n".join([*rights, "Contents", *STORY]), strip_front_matter=False)
        self.assertEqual(["Contents", *STORY], text.split("\n\n"))
        self.assertEqual({"front_paragraphs": 3, "back_paragraphs": 0}, report["publisher_matter"])

    def test_bulleted_titles_recur_in_the_order_of_the_book(self):
        rights = "Copyright © 2026 Alder Press"
        back = "Contents\nCopyright\nPreface\nChapter 1\nChapter 2\nChapter 3\nAfterword"
        for titles in (["The Gate", "The Road", "The Harbor", "The Sea"], ["Volume I", "Volume II"]):
            body = "\n\n".join([*get_chapters(titles), "Cover", *STORY[:2]])
            for entries, kept in ((titles, True), (titles[::-1], False)):
                page = "• Cover • " + " • ".join(entries)
                with self.subTest(titles=titles, kept=kept):
                    text, report = get_preprocessed_source("\n\n".join([rights, page, body, back]), strip_front_matter=False)
                    expected = f"{page}\n\n{body}" if kept else body
                    self.assertEqual(expected, text.rstrip("\n"))
                    self.assertEqual({"front_paragraphs": 1 if kept else 2, "back_paragraphs": 1}, report["publisher_matter"])

    def test_rights_lines_joined_to_retained_contents_are_removed(self):
        titles = [f"Chapter {i}" for i in range(1, 5)]
        book = "\n\n".join(get_chapters(titles))
        page = "Contents\n" + " • ".join(titles)
        for prefix in ("Copyright © 2026 Alder Press\nAll rights reserved.\n", "The Lantern\n"):
            with self.subTest(prefix=prefix):
                source = f"{prefix}{page}\n\n{book}"
                text, _ = get_preprocessed_source(source, strip_front_matter=False)
                expected = f"{page}\n\n{book}" if prefix.startswith("Copyright") else source
                self.assertEqual(expected, text)

    def test_what_proves_a_bulleted_list(self):
        gate, road, dots = "The Gate", "The Road", " ." * 80
        pair = f"• {gate} • {road} •"
        for line, headings, kept in (
                # A title can come more than once in the book.
                (pair, [gate, road, gate], True), (pair, [road, gate, road], True),
                ("The Gate (Chapter 1) • The Road (Chapter 2) • The Harbor (Chapter 3)", [gate, road], True),
                ("The gate in chapter I•Chapter II has the road•Chapter III has the harbor", [gate, road], True),
                # Only one title comes back below the line. The book's title stands above it, or in it.
                (f"The Lantern • {gate} • Oslo • Rome", [gate, road], False),
                (f"The Lantern\n• {gate} • Oslo • Rome", [gate, road], False),
                (f"— • {gate} • Oslo • Rome", [road, "* * *", gate], False),
                ("1 • 3. • 5: • 4 • 2", ["1", "2", "3", "4", "5"], False),
                # A line of more than 160 characters is no title.
                (f"• {gate}{dots} • {road} • Oslo", [gate, road], False), (pair, [f"{gate}{dots}", road], False)):
            page = [line, "ISBN: 978-0-00-000000-0"]
            body = get_chapters(headings)
            for option in (True, False):
                with self.subTest(line=line[:60], headings=headings, option=option):
                    text, report = get_preprocessed_source(
                        "\n\n".join(["The Lantern", "© 2019 Tobin Ash", *page, *body]), strip_front_matter=option)
                    self.assertEqual([*page, *body] if kept and not option else body, text.split("\n\n"))
                    self.assertEqual(2 if kept and not option else 4, report["publisher_matter"]["front_paragraphs"])

    def test_only_rights_lines_above_a_kept_contents_heading_go(self):
        rights, page = "Copyright © 2026 Alder Press", "Contents\nThe Gate\nThe Road"
        body = get_chapters(["The Gate", "The Road"])
        for front, option, kept, count, story in (
                ([rights, f"{rights}\nAll rights reserved.\n{page}"], False, [page], 2, body),
                ([f"© {BY_MEANS}\n{page}"], False, None, 0, body),             # too long for a rights line
                ([f"{rights}\nChapter 1"], False, None, 0, body),              # no contents page
                ([f"{rights}\nContents\nChapter 9"], True, None, 0, body),     # the option is on
                ([*[rights] * 4, f"{rights}\n{page}"], False, [f"{rights}\n{page}"], 4, body[:3])):  # past the front window
            with self.subTest(front=[part[:60] for part in front], option=option):
                text, report = get_preprocessed_source("\n\n".join([*front, *story]), strip_front_matter=option)
                self.assertEqual([*(front if kept is None else kept), *story], text.split("\n\n"))
                self.assertEqual({"front_paragraphs": count, "back_paragraphs": 0}, report["publisher_matter"])

    def test_many_bulleted_lines_are_read_in_a_moment(self):
        rights = ["© 2019 Tobin Ash", *["ISBN: 978-0-00-000000-0\nOslo • Rome • Cairo • Lima"] * 1000]
        body = get_chapters([f"The {i} Gate" for i in range(1000)])
        started = time.process_time()
        text, _report = strip_publisher_matter("\n\n".join([*rights, *body]), strip_contents=False)
        self.assertEqual(body, text.split("\n\n"))
        self.assertLess(time.process_time() - started, 5)


class ProfileTests(unittest.TestCase):
    def test_the_property_test_uses_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(3, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
