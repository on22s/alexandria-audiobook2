"""Invented books with an advert, a long copyright page or chapters in one paragraph."""
import re
import sys
import time
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from generate_script import get_preprocessed_source
import source_normalization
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
        alternate = [*ad[:3], "To learn more about the books in this series, you can follow this link:", ad[-1]]
        self.check([], BODY, alternate + RIGHTS)
        self.check([], BODY, [*ad[:3], "And you can find more books at our store:", ad[-1]])
        self.check([], BODY, [*ad[:3], "Please browse our other books:", ad[-1]])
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

    def test_an_unlabelled_invitation_in_closing_text_is_kept(self):
        for section in (
                ["Afterword", "The volunteers still publish their own field reports.",
                 "Join our mailing list to receive their field reports.", "https://example.org/field-notes"],
                ["Afterword", *(f"The volunteers completed survey {n}." for n in range(45)),
                 "Join our mailing list to receive their field reports.", "https://example.org/field-notes"],
                ["Afterword: Field reports", "We publish the results each spring.", "Join our mailing list!"],
                ["Day seven\nEpilogue: One Year Later\nThe sign was still there.", "Sign up for our newsletter!"],
                ["Author’s Note:", "The volunteers kept in touch.", "Join our mailing list!"],
                ["[Epilogue]", "We opened the last letter.", "Join our mailing list!"],
                ["Epilogue", "The paper on the empty stall still showed its notice:",
                 "Sign up for our newsletter!", "https://example.org/join"],
                ["Epilogue", "She unfolded the sheet and read its heading:",
                 "Harbor Newsletter", "Sign up for our newsletter!", "https://example.org/join"],
                ["She stood up just as Theo began to speak:", "Sign up for our newsletter -",
                 "https://example.org/letters"],
                ["Author's Note", "The volunteers have my thanks.", "Sign up for our newsletter!"]):
            for option in (True, False):
                ending = "\n\n".join([BODY, *section])
                with self.subTest(section=section, option=option):
                    self.check([], ending, [], option)
                    self.check([], ending, RIGHTS, option)
                    self.check([], ending, ADVERT, option)
        note = f"{BODY}\n\nAfterword\n\nWe finished at dawn."
        invitation = ["Sign up for our newsletter!"]
        self.check([], note, ["Thank you for buying this ebook.", *invitation])
        self.check([], note, [*RIGHTS, *invitation])
        self.check([], note + "\n\nChapter 12\n\nShe waved.", invitation)
        self.check([], note + "\n\nShe read on.\nThank you for buying this ebook.\n\n" + invitation[0], [])

    def test_link_labels_do_not_turn_a_story_sentence_into_an_advert(self):
        ending = ["About Gull Press", "Sign up for our mailing list at Gull Press to hear about new releases!",
                  "Newsletter", "She wrote a note about the books and tapped on the screen:", "Gull Press Books"]
        self.check([], "\n\n".join([BODY, *ending]), [])
        for sentence in ("She thought of your books in the attic:", "She made you count the books on the shelf:",
                         "You carried the books down the stairs and paused:"):
            self.check([], "\n\n".join([BODY, *ending[:3], sentence, ending[-1]]), [])

    def test_closing_printed_text_keeps_its_invitation(self):
        invitation = ["Sign up for our newsletter!", "https://example.org/join"]
        link_labels = ["About Gull Press", "Sign up for our mailing list at Gull Press to hear about new releases!",
                       "Newsletter", "She carried the books you could see through the window:", "Gull Press Books"]
        for ending in (["Afterword The Lantern", "The old bell is still there.", *invitation],
                       ["She read the notice —", "Harbor Newsletter", *invitation], link_labels):
            for option in (True, False):
                with self.subTest(ending=ending, option=option):
                    self.check([], "\n\n".join([BODY, *ending]), RIGHTS, option)

    def test_notice_survives_soft_break_and_closing_title_variants(self):
        invitation = ["Sign up for our newsletter!", "https://example.org/join"]
        advert = ["Harbor Newsletter", *invitation]
        for option in (True, False):
            for ending in (
                    ["Mara read the notice —\nHarbor Newsletter", *invitation],
                    ["Mara read the notice:", "Harbor Newsletter\n" + invitation[0], invitation[1]],
                    ["Mara read the notice -", *advert],
                    ["Afterword 10 Years Later", "The old bell is still there.", *invitation],
                    ["Afterword Échos de la baie", "The old bell is still there.", *invitation],
                    ["Afterword Where Next?", "The old bell is still there.", *invitation]):
                with self.subTest(ending=ending, option=option):
                    for rights in ([], RIGHTS):
                        self.check([], "\n\n".join([BODY, *ending]), rights, option)
            self.check([], f"{BODY}\n\nMara stopped.\n——", [*advert, *RIGHTS], option)
            self.check([], f"{BODY}\n\nAfterword 10 Years Later\n\nThe bell rang.", [*advert, *RIGHTS], option)

    def test_closing_headings_and_separate_publisher_pages(self):
        invite = ["Join our mailing list!", "example.org/list"]
        for heading in ("Afterword  Where Next?!", "Author’s Note É. Moss: Why Now?",
                        "Epilogue 未来！", "Afterword (10 Years Later)", "[Author's Note: A new day]",
                        "Afterword—ten years later", "Epilogue - One Last Trip!", "Afterword!"):
            for option in (True, False):
                with self.subTest(heading=heading, option=option):
                    closing = f"{BODY}\n\n{heading}\n\nThe boat came home."
                    self.check([], "\n\n".join([closing, *invite]), RIGHTS, option)
                    self.check([], closing, ["Élan Newsletter", *invite, *RIGHTS], option)
                    self.check([], closing + "\n——", invite, option)
        for prose in ("Afterwords are hard to write.", "Epilogue was the name on the door."):
            self.check([], f"{BODY}\n\n{prose}", invite)
        for printed in ("She read:\nBay and Harbor Newsletter", "She read —\nHarbor Newsletter!",
                        "She read:\n\nBay and Harbor Newsletter", "Afterword\nHarbor Newsletter",
                        "Epilogue\nHarbor Newsletter", "Author’s Note\n\nCopyright 2025 was the clue she needed."):
            with self.subTest(printed=printed):
                self.check([], "\n\n".join([BODY, printed, *invite]), RIGHTS)

    @given(mark=st.sampled_from((":", " -", "–", "—")), title=st.sampled_from((
        "Harbor Newsletter", "Élan Newsletter", "The\nHarbor\nNewsletter", "2025 Newsletter")),
        joined=st.booleans(), option=st.booleans(), split_title=st.booleans())
    @example(mark=" -", title="The\nHarbor\nNewsletter", joined=True, option=False, split_title=True)
    @example(mark=":", title="Élan Newsletter", joined=False, option=True, split_title=False)
    def test_wrapping_a_notice_does_not_change_who_introduced_it(self, mark, title, joined, option, split_title):
        intro = "She turned the page\nand read the notice" + mark
        invite = "Sign up for our newsletter!\n\nhttps://example.org/join"
        displayed_title = title.replace("\n", "\n\n", 1) if split_title else title
        notice = displayed_title + "\n\n" + invite
        kept = f"{BODY}\n\n{intro}" + ("\n" if joined else "\n\n") + notice
        self.check([], kept, RIGHTS, option)
        self.check([], BODY, [title, *invite.split("\n\n")], option)

    def test_closing_label_must_be_a_whole_word(self):
        invite = "Sign up for our newsletter!"
        self.check([], f"{BODY}\n\nAfterwordPress", [invite])
        self.check([], f"{BODY}\n\nAfterword Press\n\n{invite}", [])

    def test_notice_title_across_paragraphs_keeps_its_introduction(self):
        invitation = ["Sign up for our newsletter!", "https://example.org/join"]
        for option in (True, False):
            for introduced in (
                    ["Mara read the notice:", "Harbor", "Newsletter"],
                    ["Mara read the notice:\nHarbor", "Newsletter"],
                    ["Mara read the notice -\nHarbor", "Newsletter!"],
                    ["Mara read the notice:\nHarbor Newsletter: Spring Edition"]):
                with self.subTest(introduced=introduced, option=option):
                    self.check([], "\n\n".join([BODY, *introduced, *invitation]), RIGHTS, option)

    def test_explicit_punctuated_advert_after_an_afterword_still_goes(self):
        afterword = f"{BODY}\n\nAfterword 10 Years Later\n\nThe bell rang."
        for option in (True, False):
            for title in ("Harbor Newsletter", "Harbor Newsletter!", "Harbor newsletter"):
                with self.subTest(title=title, option=option):
                    self.check([], afterword, [title, "Sign up for our newsletter!",
                                               "https://example.org/join", *RIGHTS], option)

            for kept_title in ("Newsletter!", "newsletter"):
                with self.subTest(kept_title=kept_title, option=option):
                    self.check([], "\n\n".join([afterword, kept_title, "Sign up for our newsletter!",
                                               "https://example.org/join"]), RIGHTS, option)

    def test_contact_bridges_keep_prose_at_both_ends(self):
        page = [RIGHTS[0], *CONTACTS[:2], "Title: The Lantern"]
        for option in (True, False):
            self.check(page, BODY, list(reversed(page)), option)
        for prose, contacts in (("Illustrated by the lighthouse she drew that first map", CONTACTS),
                                ("She read the addresses:", CONTACTS[:2])):
            ending = [RIGHTS[-1], prose, *contacts]
            for option in (True, False):
                with self.subTest(prose=prose, option=option):
                    self.check([], "\n\n".join([BODY, *ending]), RIGHTS, option)
                    self.check(RIGHTS, "\n\n".join([*reversed(ending), BODY]), [], option)

    def test_joined_contact_pages_require_complete_metadata_lines(self):
        contacts = [f"https://example.org/reference/reading-room/{n}" for n in range(12)]
        for lines in (contacts[:3], contacts):
            clean = "\n".join([RIGHTS[0], "Cover art by Mira Moss", *lines, RIGHTS[-1]])
            mixed = "\n".join([RIGHTS[0], "Copyright 2025 was what she read on the slip.", *lines, RIGHTS[-1]])
            for option in (True, False):
                with self.subTest(contacts=len(lines), option=option):
                    self.check([clean], BODY, [clean], option)
                    self.check([], "\n\n".join([mixed, BODY, mixed]), [], option)

    def test_joined_contact_page_keeps_complete_catalog_and_copyright_fields(self):
        links = [f"https://example.org/reference/reading-room/{n}" for n in range(12)]
        for option in (True, False):
            for count in (3, 12):
                for start, middle, end in (
                        (RIGHTS[0], "Cover art by Mira Moss", "LCCN 2025123456"),
                        (RIGHTS[0], "LCCN: 2025123456 (ebook)", RIGHTS[-1]),
                        ("Copyright © 2025 Gull Press, LLC", RIGHTS[1], RIGHTS[-1]),
                        ("Copyright © 2024–2025 Gull Press", RIGHTS[1], RIGHTS[-1])):
                    with self.subTest(option=option, count=count, start=start, middle=middle, end=end):
                        page = "\n".join([start, middle, *links[:count], end])
                        self.check([page], BODY, [page], option)
                mixed = "\n".join([RIGHTS[0], "LCCN 2025123456 was written above the door.", *links[:count], RIGHTS[-1]])
                self.check([], f"{mixed}\n\n{BODY}\n\n{mixed}", [], option)

    def test_catalog_numbers_and_owner_lists_on_joined_pages(self):
        for field in ("Library of Congress Control Number: 2024-123 (print).", "LCCN n 79012345",
                      "ISBN-10: 0-123-45678-X (paperback)", "ISBN 978 1 234 56789 0 (print)",
                      "ISSN 1234-567X", "ISSN: 12345678 (online)",
                      "Copyright (c) 2021, 2023–2025 by É. Moss, J.R. Lake & P. Hill",
                      "Copyright © 2019, 2021, 2024 Gull Press, Inc.",
                      "English translation © 2024 - 2025 by A. Moss and B. Lake",
                      "© M. Moss & Co., Ltd. 2022–2024",
                      "Copyright © 2024 Gull Books, an imprint of Gull Press, LLC"):
            for option in (True, False):
                with self.subTest(field=field, option=option):
                    page = "\n".join([field, *CONTACTS, RIGHTS[1]])
                    self.check([page], BODY, [page], option)
                    mixed = "\n".join([RIGHTS[0], field + " was the clue she needed.", *CONTACTS, RIGHTS[1]])
                    self.check([], f"{mixed}\n\n{BODY}\n\n{mixed}", [], option)
        for imprint in ("Published by Élan Press, Inc.", "An imprint of Gull Press, LLC"):
            page = "\n".join([RIGHTS[0], imprint, *CONTACTS, RIGHTS[-1]])
            self.check([page], BODY, [page])

    def test_catalog_and_copyright_prefixes_do_not_establish_a_rights_page(self):
        for line in ("Copyright 2025 was the clue she needed.", "Copyright © 2021–2025, she read.",
                     "Copyright 2025 was written on the door.\nShe stepped inside.",
                     "LCCN 2025123456 was printed on the key.", "ISBN 9780000000000 meant nothing to her.",
                     "ISSN 1234-567X was all she remembered.", "Library of Congress Control Number was the heading."):
            with self.subTest(line=line):
                self.check([], f"{line}\n\n{BODY}\n\n{line}", [])
        for field in ("ISBN 123456789", "ISBN 9781234567890123", "ISBN-13: 0-123-45678-X",
                      "ISSN 1234-56789", "LCCN 2025-1234567", "Published by Mara after the voyage.",
                      "Copyright 2025 by", "Copyright 2024 - 2025 Gull Press, she read."):
            with self.subTest(field=field):
                page = "\n".join([RIGHTS[0], field, *CONTACTS, RIGHTS[-1]])
                self.check([], f"{page}\n\n{BODY}\n\n{page}", [])

    def test_combined_catalog_fields_and_publisher_sentence_boundary(self):
        for option in (True, False):
            for field in ("LCCN 2025123456 (print) | LCCN 2025123457 (ebook)",
                          "Identifiers: LCCN 2025123456 (print) | ISBN 978-1-234-56789-0 (hardback)",
                          "ISBN 978-1-234-56789-0 (hardback)"):
                with self.subTest(field=field, option=option):
                    page = "\n".join([field, *CONTACTS, RIGHTS[1]])
                    self.check([page], BODY, [page], option)
                    mixed = "\n".join([field + " was printed on the key.", *CONTACTS, RIGHTS[1]])
                    self.check([], f"{mixed}\n\n{BODY}\n\n{mixed}", [], option)
            mixed = "\n".join(["Copyright © 2024–2025 Gull Press. I WILL FIND YOU.", *CONTACTS, RIGHTS[1]])
            self.check([], f"{mixed}\n\n{BODY}\n\n{mixed}", [], option)

    def test_company_suffix_cannot_extend_the_owner_into_a_sentence(self):
        for owner in ("Gull Press, Inc.", "Gull Press, Ltd.", "Moss & Co.", "Moss & Co., Ltd.", "Gull Press Co. Ltd.",
                      "Mary St. John.", "MARY ST. JOHN."):
            field = "Copyright © 2024–2025 " + owner
            page = "\n".join([field, *CONTACTS, RIGHTS[1]])
            mixed = page.replace(field, field + " I WILL FIND YOU.")
            for option in (True, False):
                with self.subTest(owner=owner, option=option):
                    self.check([page], BODY, [page], option)
                    self.check([], f"{mixed}\n\n{BODY}\n\n{mixed}", [], option)
        initials = "\n".join(["Copyright © 2025 A.B.", *CONTACTS, RIGHTS[1]])
        self.check([initials], BODY, [initials])

    def test_standalone_identifiers_label_cannot_hide_a_sentence(self):
        catalog = "Identifiers: LCCN 2025123456 (print) | LCCN 2025123457 (ebook)"
        sentence = catalog + " was printed on the key."
        self.check([catalog], BODY, [catalog])
        self.check([], f"{sentence}\n\n{BODY}\n\n{sentence}", [])

    def test_library_notes_do_not_leave_the_catalog_page(self):
        for note in ("(trade paperback)", "(v. 1 : pbk.)", "(hardcover) (alk. paper)",
                     "(trade paperback) (alk. paper)", "(paperback : alk. paper)."):
            field = f"Identifiers: LCCN 2025123456 (print) | ISBN 978-1-234-56789-0 {note}"
            page = [RIGHTS[0], "Names: Moss, Ada, author.", field, "Subjects: LCSH: Harbors--Fiction.",
                    "Classification: LCC PS3613 (print)"]
            for option in (True, False):
                with self.subTest(note=note, option=option):
                    self.check(page, BODY, page, option)
                    self.check([field], BODY, [field], option)
                    self.check([], BODY, ["\n".join([field, page[3]])], option)
        self.check(["Identifiers:", "ISBN 978-1-234-56789-0"], BODY, ["Identifiers:", "ISBN 978-1-234-56789-0"])
        self.check(["Identifiers:\nISBN 978-1-234-56789-0 (trade paperback)"], BODY,
                   ["Identifiers:\nISBN 978-1-234-56789-0 (trade paperback)"])
        wrapped_sentence = "Identifiers:\nISBN 978-1-234-56789-0 (trade paperback) was on the key."
        self.check([], f"{wrapped_sentence}\n\n{BODY}\n\n{wrapped_sentence}", [])
        many = "Identifiers: " + " | ".join(["ISBN 978-1-234-56789-0 (v. 1 : pbk.)"] * 9)
        self.check([many], BODY, [many])
        self.check([], f"{BODY}\n\n{many} was on the key.", [])
        for ending in (" was on the key.", "\nwas on the key.", ". Mara kept the key."):
            for note in ("(trade paperback)", "(v. 1 : pbk.)", "(hardcover) (alk. paper)",
                         "(trade paperback) (alk. paper)"):
                with self.subTest(note=note, ending=ending):
                    sentence = f"Identifiers: LCCN 2025123456 | ISBN 978-1-234-56789-0 {note}{ending}"
                    self.check([], f"{sentence}\n\n{BODY}\n\n{sentence}", [])

    def test_publisher_credits_can_exceed_the_ordinary_gap(self):
        page = ["Copyright © 2025 by Gull Press, Inc.", "All rights reserved.", "Gull Press", "1290 Harbor Street",
                "Boston, MA 02110", "gullpress.com", "Gull On is an imprint of Gull Press, Inc.",
                "The Gull On name and logo are trademarks of Gull Press, Inc.",
                "The publisher is not responsible for websites (or their content) that are not owned by the publisher.",
                "First Gull On ebook edition: July 2025", "ISBN 978-1-234-56789-0"]
        joined = [*page[:3], ", ".join(page[3:5]), *page[5:7],
                  "The Gull On name and logo are registered trademarks of Gull Press, LLC.", *page[8:]]
        for option in (True, False):
            for lines in (page, joined):
                with self.subTest(lines=len(lines), option=option):
                    self.check([], BODY, lines, option)
                    self.check(lines, BODY, [], option)
            for prose in ("She read the page twice.", "Mara is an imprint of nobody she had met",
                          "she is an imprint of Gull Press, Inc.",
                          "The Gull On name and logo are what she remembered"):
                with self.subTest(prose=prose, option=option):
                    self.check([], "\n\n".join([BODY, *page[:6], prose, *page[6:-1]]), page[-1:], option)
        many_credits = [f"Edited by Editor {chr(64 + n)}" for n in range(1, 10)]
        self.check([RIGHTS[0], *many_credits, RIGHTS[-1]], BODY, [RIGHTS[0], *many_credits, RIGHTS[-1]])
        too_many_credits = [f"Edited by Editor {chr(64 + n)}" for n in range(1, 14)]
        self.check([], "\n\n".join([BODY, RIGHTS[0], *too_many_credits]), [RIGHTS[-1]])

    def test_author_signature_is_not_part_of_an_advert_title(self):
        advert = ["Harbor Newsletter", "Thank you for buying this ebook, published by Gull Press.",
                  "Sign up for our newsletter!", "https://example.org/join"]
        for option in (True, False):
            for ending in ("On a cold, rainy spring day—", "With love:"):
                self.check([], "\n\n".join([BODY, "Afterword", ending, "Ada Moss"]), advert, option)
            self.check([], "\n\n".join([BODY, "Mara read the notice:", *advert]), RIGHTS, option)

    def test_contact_lines_do_not_bridge_ordinary_prose(self):
        for count in (5, 7, 12):
            links = [f"https://example.org/office/{n}" for n in range(count)]
            letter = ["ISBN 9780000000000", "She tucked the letter into her pocket.", *links]
            for option in (True, False):
                self.check([], "\n\n".join([BODY, *letter]), RIGHTS, option)
                opening = [*links, "She tucked the letter into her pocket.", "ISBN 9780000000000"]
                self.check(RIGHTS, "\n\n".join([*opening, BODY]), [], option)
        for prose in ("She read the following addresses:", "She folded the last letter", "She waited…",
                      "Printed on the door was a map.", "The author wrote the book in a truck."):
            with self.subTest(prose=prose):
                self.check([], "\n\n".join([BODY, RIGHTS[-1], prose, *CONTACTS]), RIGHTS)

    @given(contacts=st.lists(st.sampled_from(CONTACTS), min_size=5, max_size=14),
           back=st.booleans(), option=st.booleans())
    @example(contacts=CONTACTS[:5], back=False, option=True)
    @example(contacts=CONTACTS, back=True, option=False)
    def test_addresses_between_rights_lines(self, contacts, back, option):
        page = RIGHTS[:2] + contacts + RIGHTS[2:] + ["First published in 2025."]
        self.check([] if back else page, BODY, page if back else [], option)
        letter = [RIGHTS[-1], "She folded the letter.", *contacts]
        kept = [BODY, *letter] if back else [*reversed(letter), BODY]
        self.check([] if back else RIGHTS, "\n\n".join(kept), RIGHTS if back else [], option)

    def test_soft_breaks_keep_the_contact_lines_inside_one_rights_paragraph(self):
        contacts = [f"https://example.org/publisher/contact/department/{n}" for n in range(12)]
        page = "\n".join([*RIGHTS[:2], *contacts, RIGHTS[2]])
        mixed = "\n".join([*RIGHTS[:2], "She wrote down the last number.", *contacts, RIGHTS[2]])
        for option in (True, False):
            self.check([page], BODY, [page], option)
            self.check([], f"{BODY}\n\n{mixed}", [], option)
        short = "\n".join([*RIGHTS[:2], *contacts[:5], RIGHTS[-1]])
        self.check([short], BODY, [short])
        for lines in ([*RIGHTS[:2], *contacts[:5], "She waited.", RIGHTS[-1]],
                      ["She waited.", *contacts, RIGHTS[-1]], [RIGHTS[0], *contacts, "She waited."],
                      [RIGHTS[0], *contacts, *contacts, *contacts, RIGHTS[-1]],
                      [RIGHTS[0], *(f"ISBN 97800000000{n}" for n in range(10, 34)), RIGHTS[-1]]):
            paragraph = "\n".join(lines)
            self.check([], f"{paragraph}\n\n{BODY}\n\n{paragraph}", [])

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

    def test_a_domain_on_the_publisher_list_cannot_start_a_cut(self):
        domain = "fake-imprint.example"
        configured = source_normalization._PUBLISHER_SIGNATURES
        signatures = re.compile(rf"{configured.pattern}|^{re.escape(domain)}$", configured.flags)
        with patch.object(source_normalization, "_PUBLISHER_SIGNATURES", signatures):
            self.check([], f"{BODY}\n\nShe signed the letter.\n\n{domain}", [])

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
        details = ["Published in the United States", "First edition: May 2019", "Gull House"]
        contacts = [*CONTACTS, "desk@example.org\nwww.example.org"]
        page = [RIGHTS[0], *details, *contacts, RIGHTS[-1]]
        self.check(page, BODY, page)
        for gap in (["Gull House"], [*details, "She Returned"], [details[0], "Afterword"],
                    [*details, "She wrote to desk@example.org\nwww.example.org"],
                    ["Published in May, she sold her books."]):
            kept = "\n\n".join([BODY, RIGHTS[-1], *gap, *contacts])
            self.check([], kept, RIGHTS)

    def test_long_near_matches_do_not_delay_or_extend_a_cut(self):
        started = time.process_time()
        for line in ("Visit us at " + "a." * 100_000 + "?", "1 " + "Main " * 40_000 + "stop",
                     "Sign up for our " + "weekly " * 30_000 + "newspaper"):
            source = "\n\n".join([BODY, line, *RIGHTS])
            self.assertEqual(BODY + "\n\n" + line + "\n\n", strip_publisher_matter(source)[0])
        repeated_ids = "Identifiers: " + " | ".join(["ISBN 978-1-234-56789-0 (print)"] * 35) + " X"
        source = "\n\n".join(["1", repeated_ids, BODY])
        self.assertEqual(source, strip_publisher_matter(source)[0])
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
        self.check(["Chapter 1: Who came? Chapter 2: Rain! Chapter 3: We left."], BODY, [])
        self.check([], "Chapter 1\nChapter 2\n\n" + BODY, [])

    def test_prose_between_chapters_and_a_dense_book_of_short_chapters_are_kept(self):
        for count, repeat in ((3, 30), (500, 5)):
            paragraph = "\n".join(f"Chapter {i}\n" + "Rain fell over the bay. " * repeat for i in range(count))
            source = "\n\n".join([BODY, paragraph, "Home", "Fin"])
            self.assertEqual(source, strip_publisher_matter(source)[0])

    def test_flattened_contents_can_exceed_32768_characters(self):
        page = " ".join(f"Chapter {n}: A title that stretches through the length of the hallway"
                        for n in range(1, 501))
        self.assertGreater(len(page), 32_768)
        self.check([page], BODY, [page])
        self.check([], f"{page}\n\n{BODY}", [page], False)

    def test_short_chapters_with_two_sentences_each_are_kept(self):
        chapter_body = "\n".join(f"Chapter {n}\nThe door opened. A guard stepped inside."
                                 for n in range(1, 5))
        ending = "\n\n".join([BODY, chapter_body, "Home", "Fin"])
        for option in (True, False):
            self.check([], ending, [], option)
        long_sentence = ", ".join(f"she passed house {n}" for n in range(30)) + "."
        for prose in ("The door opened. A guard stepped inside.", long_sentence):
            for index in (0, 2, 3):
                parts = ["Chapter 1", "Chapter 2", "Chapter 3"]
                parts.insert(index, prose)
                self.check([], "\n\n".join([BODY, "\n".join(parts), "Home", "Fin"]), [])

    def test_uses_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual([hypothesis_profile.ACTIVE_SETTINGS] * 2, list(configured.values()))
