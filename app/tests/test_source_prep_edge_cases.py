"""Invented books with an advert, a long copyright page or chapters in one paragraph."""
import sys
import time
import unittest

from hypothesis import example, given, strategies as st

from generate_script import get_preprocessed_source
from source_normalization import strip_publisher_matter
from tests import hypothesis_profile
from tests.test_source_prep_clean_text import STORY

RIGHTS = ["Copyright © 2025 Gull Press", "All rights reserved.", "ISBN 9780000000000"]
CONTACTS = ["12 Harbor Street", "Port Gray, NY 10001", "Visit us at example.org",
            "example.org/shop", "https://books.example.org/", "www.example.org/news", "example.net/art"]
ADVERT = ["The Gull Letter", "Our small press hopes you enjoyed the voyage.",
          "Join our mailing list and hear first about new books.", "Join Now", "Our shop is at www.example.org/shop"]
BODY = "\n\n".join(STORY)


class PublisherPageTests(unittest.TestCase):
    def check(self, before, kept, after, option=True):
        source = "\n\n".join([*before, kept, *after])
        text, report = get_preprocessed_source(source, strip_front_matter=option)
        self.assertEqual(kept + ("\n\n" if after else ""), text)
        self.assertEqual({"front_paragraphs": len(before), "back_paragraphs": len(after)}, report["publisher_matter"])

    def test_newsletter_on_either_side_of_closing_rights(self):
        for tail in (ADVERT, RIGHTS + ADVERT, ADVERT + RIGHTS, RIGHTS):
            for option in (True, False):
                with self.subTest(tail=tail, option=option):
                    self.check([], BODY, tail, option)

    def test_newsletter_forms_and_retained_front_contents(self):
        page = "Chapter 1\nChapter 2\nChapter 3"
        for ad in (["Sign up for our newsletter!"],
                   ["Subscribe to our newsletter at https://example.org/join"],
                   ["Gull Newsletter", "Sign up for our newsletter.", "example.org/join"],
                   ["Sign up for our newsletter !", "Sign up", "Visit us at www.example.org"],
                   ["Sign up for our newsletter -", "Sign up", "Visit us at www.example.org"],
                   ["Sign up for our newsletter -\nSign up"],
                   ["To get news about the latest voyages, sign up for the Gull Press newsletter.",
                    "Sign up", "Or visit us at www.example.org/shop"],
                   ["Gull Newsletter", "Thank you for buying this ebook.",
                    "Sign up for our newsletter for updates and special offers.", "Sign Up", "Visit us at www.example.org"],
                   ["Get the latest news about your favorite authors and new releases:",
                    "sign up for our newsletter!", "Or visit us online:", "example.com/newsletter"],
                   ["Join our mailing list", "Sign up now!", "https://news.example.org/subscribe"],
                   ["Sign up for our newsletter!\nVisit us at example.org"],
                   ["\n".join(ADVERT)]):
            with self.subTest(ad=ad):
                self.check([], BODY, ad)
                self.check(RIGHTS + [page], BODY, RIGHTS + ad)
                self.check(RIGHTS, f"{page}\n\n{BODY}", RIGHTS + ad, False)

    def test_an_advert_must_be_at_the_back(self):
        for book in ("\n\n".join(ADVERT + STORY), "\n\n".join(STORY[:30] + ADVERT + STORY[30:])):
            self.check([], book, [])
        paragraph = " ".join(STORY[:10])
        self.check([], f"{BODY}\n\n{paragraph}\n\nhttps://example.org/letters", [])

    def test_link_labels_repeat_the_publisher_when_extraction_loses_urls(self):
        ad = ["About Gull Press", "Sign up for our mailing list at Gull Press to hear about new releases!",
              "Newsletter", "You can read more books in this series here:", "Gull Press Books"]
        self.check([], BODY, ad)
        self.check([], BODY, ad + RIGHTS)
        self.check([], BODY, RIGHTS + ad)
        for index, other in ((0, "Author's Note"), (1, "He asked about the mailing list at Gull Press."),
                             (1, ad[1].replace("Gull Press", "Oak Books")),
                             (2, "Her letter"), (3, "She read two books."), (4, "Other Books")):
            with self.subTest(index=index):
                altered = [*ad[:index], other, *ad[index + 1:]]
                self.check([], "\n\n".join([BODY, *altered]), [])

    def test_a_story_and_an_invitation_sharing_one_paragraph_stay_together(self):
        invitation = "Sign up for our newsletter!"
        for last in ("She read the notice.\n" + invitation, "I wrote the letter\nGull Newsletter\n" + invitation,
                     invitation + "\nThen the room fell silent.", "“Join our mailing list!”\nJoin now\nexample.org"):
            self.check([], f"{BODY}\n\n{last}", [])
        for last in ("I wrote the letter", "My Last Letter", "She printed the newsletter", "Thank you for reading!",
                     "She called it The Newsletter", "Thank you for buying this ebook. I wrote it for my sister."):
            self.check([], f"{BODY}\n\n{last}", [invitation])
        long_page = f"{BODY}\n\n" + "\n".join([invitation, *(["Sign Up"] * 60)])
        self.assertEqual(long_page, strip_publisher_matter(long_page)[0])

    def test_story_endings_are_kept_even_beside_an_advert(self):
        for ending in ("Thank you for reading!", "Afterword\n\nI wrote this at sea.\n\nThank you for reading!",
                       "Author's Note\n\nI still write the newsletter.\n\nThank you for reading!",
                       "Epilogue\n\nShe closed the newsletter and walked home.",
                       "“Sign up for our newsletter!”", '"Join our mailing list," he said.',
                       "‘Sign up for our newsletter!’", "Sign up for our newsletter, the poster said.",
                       "Sign up for our newsletter -",
                       "Sign up for our newsletter! She folded the sheet.",
                       "Visit us at the dock.\n\nJoin now", "The Newsletter", "Sign Up",
                       "“Visit us at www.example.org,” she said.", "https://example.org/newsletter"):
            for tail in ([], RIGHTS, ADVERT):
                with self.subTest(ending=ending, tail=tail):
                    self.check([], f"{BODY}\n\n{ending}", tail)

    @given(contacts=st.lists(st.sampled_from(CONTACTS), min_size=5, max_size=14),
           back=st.booleans(), option=st.booleans())
    @example(contacts=CONTACTS[:5], back=False, option=True)
    @example(contacts=CONTACTS, back=True, option=False)
    def test_addresses_between_rights_lines(self, contacts, back, option):
        page = RIGHTS[:2] + contacts + RIGHTS[2:] + ["First published in 2025."]
        self.check([] if back else page, BODY, page if back else [], option)

    def test_each_contact_format_can_continue_a_copyright_page(self):
        for line in [*CONTACTS, "12 Harbor St., Suite 10", "48 W. 2nd Street, 11th Floor", "12 Avenue of the Stars",
                     "Port Gray NY 10001-2345", "Visit us at https://example.org/shop."]:
            with self.subTest(line=line):
                page = RIGHTS[:2] + [line] * 6 + RIGHTS[2:]
                self.check(page, BODY, page)

    def test_contact_details_cannot_start_or_finish_a_cut(self):
        for lines in ([*CONTACTS, "Dear Jo,", "I found your letter."],
                      ["I found your letter.", "Yours,", "Jo", *CONTACTS], CONTACTS,
                      ["She waited.", "Visit us at the gate.", "12 South Street", "Port Gray, NY 10001"],
                      ["“I live at 12 Harbor Street.”", "Visit us at example.com", "https://example.org"]):
            for page in ([], RIGHTS):
                with self.subTest(lines=lines, page=page):
                    self.check(page, "\n\n".join([*lines, BODY, *lines]), page)

    def test_contact_lines_need_rights_evidence_at_both_ends_of_a_long_gap(self):
        weak = "Title: The Last Letter"
        for first, last in ((weak, RIGHTS[0]), (RIGHTS[0], weak)):
            self.check([first], "\n\n".join([*CONTACTS, last, BODY]), [])
        for line in ("Visit us at the gate.", "At 12 Harbor Street", "Port Gray, NY 10001 was home.",
                     "The shop at example.org", "12 Harbor Street was gone.", ("a" * 55 + ".") * 8 + "org"):
            self.check(RIGHTS, "\n\n".join([*([line] * 5), RIGHTS[0], BODY]), [])
        credits = ["First map", "Second map", "Cover artist", "Line drawings"]
        self.check([RIGHTS[0], *credits, RIGHTS[1], *CONTACTS, *credits, RIGHTS[2]], BODY, [])
        more = ["Printed on recycled paper.", "The author drew the maps.", "The artist drew the cover.", "Third edition"]
        self.check([*RIGHTS, *CONTACTS, *more, "Library of Congress Cataloging-in-Publication Data"], BODY, [])

    def test_long_near_matches_do_not_delay_or_extend_a_cut(self):
        started = time.process_time()
        for line in ("Visit us at " + "a." * 100_000 + "?", "1 " + "Main " * 40_000 + "stop",
                     "Sign up for our " + "weekly " * 30_000 + "newspaper"):
            source = "\n\n".join([BODY, line, *RIGHTS])
            self.assertEqual(BODY + "\n\n" + line + "\n\n", strip_publisher_matter(source)[0])
        self.assertLess(time.process_time() - started, 5)

    def test_a_whole_book_in_one_paragraph_is_never_navigation(self):
        chapters = "\n".join(f"Chapter {i}\n" + "Rain fell over the bay. " * 4500 for i in range(1, 4))
        for parts in ([chapters, *STORY[:9]], [*STORY[:7], chapters, "Home", "Fin"]):
            source = "\n\n".join(parts)
            self.assertGreater(len(chapters), 320_000)
            self.assertEqual((source, {"front_paragraphs": 0, "back_paragraphs": 0}), strip_publisher_matter(source))

    def test_long_contents_page_in_one_paragraph(self):
        for separator in (" ", "\n"):
            page = separator.join(f"Chapter {i}: The ferry" for i in range(1, 501))
            self.check([page], BODY, [page])
            self.check([], f"{page}\n\n{BODY}", [page], False)
        self.check([], "Chapter 1\nChapter 2\n\n" + BODY, [])

    def test_prose_between_chapters_and_a_dense_book_of_short_chapters_are_kept(self):
        for count, repeat in ((3, 30), (500, 5)):
            paragraph = "\n".join(f"Chapter {i}\n" + "Rain fell over the bay. " * repeat for i in range(count))
            source = "\n\n".join([BODY, paragraph, "Home", "Fin"])
            self.assertEqual(source, strip_publisher_matter(source)[0])

    def test_uses_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual([hypothesis_profile.ACTIVE_SETTINGS], list(configured.values()))
