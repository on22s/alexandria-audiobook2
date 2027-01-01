"""The page rules behind the second look at Step 2 speakers (#4627, #4633). All pages are synthetic."""
import copy
import json
import re
import unittest
from unittest.mock import patch

import lilia_turn_slip as slips


def get_page_entries(page):
    """Split a page at its double quotation marks, as Step 1 does: speech without its marks, and narration."""
    entries = []
    for part in re.split(r"(“[^”“\n]*”?)", page):
        if part.startswith("“"):
            entries.append({"type": "SPOKEN", "text": part.strip("“”")})
        elif part.strip():
            entries.append({"type": "NARRATOR", "text": part.strip()})
    return entries


def get_speakers(entries, spoken):
    """One speaker per entry from the speakers of the spoken ones, in order."""
    names = iter(spoken)
    speakers = [next(names) if entry["type"] == "SPOKEN" else "NARRATOR" for entry in entries]
    assert not list(names), "more speakers than spoken entries"
    return speakers


class PageCase(unittest.TestCase):
    def build(self, page, spoken, groups=(), narrator=None, settled=()):
        """-> (page record, findings, indexes of the spoken entries)."""
        entries = get_page_entries(page)
        spoken_indexes = [index for index, entry in enumerate(entries) if entry["type"] == "SPOKEN"]
        record = slips.build_page(entries, page, {spoken_indexes[k] for k in settled})
        found = slips.find_turn_slips(record, get_speakers(entries, spoken), groups, narrator)
        return record, found, spoken_indexes

    def get_cues(self, page, spoken, **options):
        _, found, indexes = self.build(page, spoken, **options)
        return [sorted(found["cues"].get(index, ())) for index in indexes]

    def get_repaired(self, page, spoken, **options):
        """The spoken entries' speakers after the free repair."""
        record, found, indexes = self.build(page, spoken, **options)
        before = copy.deepcopy(found["speakers"])
        repairs = slips.get_split_repairs(record, found)
        self.assertEqual(before, found["speakers"])
        return [repairs.get(index, found["speakers"][index]) for index in indexes]


class CueTests(PageCase):
    THREE_TURNS = "“Is it far?” asked Nita.\n\n“Two miles.”\n\n“Then we walk,” said Nita.\n"

    def test_the_eleven_known_pages(self):
        pages = [
            ("right alternation", self.THREE_TURNS, ["NITA", "OLAF", "NITA"], []),
            ("collision", self.THREE_TURNS, ["NITA", "NITA", "NITA"], ["bounce"]),
            ("a paragraph of narration between", "“Is it far?” asked Nita.\n\nNobody spoke for a while.\n\n"
             "“Then I walk alone.”\n", ["NITA", "NITA"], []),
            ("narration before the second quotation", "“Is it far?”\n\nNita looked up again. “Then I walk alone.”\n",
             ["NITA", "NITA"], []),
            ("one speech over two paragraphs", "“It is far.\n\n“And it is cold,” said Nita.\n", ["NITA", "NITA"], []),
            ("split paragraph", "“It is far,” said Nita, “and it is cold.”\n", ["OLAF", "NITA"], ["para_split", "tag"]),
            ("two people in one paragraph", "“Stay here,” said Nita to the boy, who had already taken off his boots "
             "and coat, and Olaf only answered, “Never.”\n", ["NITA", "OLAF"], []),
            ("wrong tag", "“It is far,” said Nita.\n\n“It is not.”\n", ["OLAF", "NITA"], ["tag"]),
            ("a title before a plain name", "“It is far,” said Miss Berg.\n\n“It is not,” said Olaf.\n",
             ["NITA BERG", "OLAF"], []),
            ("wrong gender", "“It is far,” he said.\n\n“It is not,” said Olaf.\n", ["MRS. BERG", "OLAF"], ["tag"]),
            # A third voice breaks strict turns, but nothing on the page contradicts it: the calibration dropped
            # the cues that flagged this page, because they also flagged too many right lines.
            ("a third voice", "“One,” said Nita.\n\n“Two.”\n\n“Three.”\n\n“Four,” said Olaf.\n",
             ["NITA", "OLAF", "PETER", "OLAF"], []),
        ]
        for name, page, spoken, expected in pages:
            with self.subTest(name):
                self.assertEqual(expected, sorted(set().union(*map(set, self.get_cues(page, spoken)))))

    def test_a_collision_marks_both_paragraphs_and_nothing_else(self):
        page = "“One.”\n\n“Two.”\n\n“Three.”\n"
        self.assertEqual([["bounce"], ["bounce"], []], self.get_cues(page, ["NITA", "NITA", "OLAF"]))

    def test_the_word_limit_of_a_beat_is_eight(self):
        for words, expected in ((8, ["bounce"]), (9, [])):
            page = f"“One.” {' '.join(['so'] * words)}.\n\n“Two.”\n"
            with self.subTest(words=words):
                self.assertEqual([expected] * 2, self.get_cues(page, ["NITA", "NITA"]))
        for words, expected in ((8, ["para_split"]), (9, [])):
            page = f"“One.” {' '.join(['so'] * words)} “Two.”\n"
            with self.subTest(split=words):
                self.assertEqual([expected] * 2, self.get_cues(page, ["NITA", "OLAF"]))

    def test_an_unnamed_speaker_never_collides(self):
        for name in ("UNKNOWN", "NARRATOR", "SYSTEM", ""):
            with self.subTest(name):
                self.assertEqual([[], []], self.get_cues("“One.”\n\n“Two.”\n", [name, name]))

    def test_a_word_that_two_people_share_names_neither(self):
        page = "“It is far,” said Berg.\n\n“It is not.”\n"
        self.assertEqual([[], []], self.get_cues(page, ["NITA BERG", "OLAF BERG"]))
        # Nobody else is meant, but it cannot be Peter.
        self.assertEqual(["tag"], self.get_cues(page + "\nA pause.\n\n“Yes.”\n", ["PETER", "NITA BERG", "OLAF BERG"])[0])

    def get_anchored(self, page, spoken, **options):
        """Which spoken lines their own tag proves."""
        _, found, indexes = self.build(page, spoken, **options)
        return [index in found["anchors"] for index in indexes]

    def test_a_shared_surname_is_no_proof(self):
        page = "“It is far,” said Mr. Berg.\n\n“It is not,” said Mrs. Berg.\n"
        self.assertEqual([True, True], self.get_anchored(page, ["MR. BERG", "MRS. BERG"]))
        self.assertEqual([False, False], self.get_anchored(page, ["MRS. BERG", "MR. BERG"]))
        self.assertEqual([[], []], self.get_cues(page, ["MRS. BERG", "MR. BERG"]))

    def test_only_a_name_from_the_cast_list_is_proof(self):
        page = "“It is far,” said Vell.\n\n“No.”\n"
        self.assertEqual([False, False], self.get_anchored(page, ["VELLORAN", "OLAF"]))
        self.assertEqual([True, False], self.get_anchored(page, ["VELLORAN", "OLAF"], groups=[["VELLORAN", "VELL"]]))
        self.assertEqual([["tag"], []], self.get_cues(page, ["PETER", "OLAF"], groups=[["VELLORAN", "VELL"]]))
        # A longer name than the list has agrees with the speaker, but it is no proof.
        self.assertEqual([False, False], self.get_anchored(page.replace("Vell", "Nita Berg"), ["NITA", "OLAF"]))
        self.assertEqual([[], []], self.get_cues(page.replace("Vell", "Nita Berg"), ["NITA", "OLAF"]))

    def test_accents_and_case_do_not_make_a_second_person(self):
        self.assertEqual([[], []], self.get_cues("“Yes,” said José.\n\n“No.”\n", ["JOSE", "NITA"]))

    def test_a_gender_needs_more_than_twice_as_many_tags(self):
        for tags, expected in (("he she", [[], []]), ("he he she", [[], [], []]),
                               ("he he he she", [[], [], [], ["tag"]]), ("she she she he", [[], [], [], ["tag"]])):
            page = "\n\nA pause.\n\n".join(f"“Line {n},” {tag} said." for n, tag in enumerate(tags.split())) + "\n"
            with self.subTest(tags):
                self.assertEqual(expected, self.get_cues(page, ["OLAF"] * len(expected)))

    def test_the_teller_is_found_from_his_own_tags_or_named_by_the_user(self):
        told = "".join(f"“Line {n},” I said.\n\nA pause.\n\n" for n in range(3))
        page = told + "“It is far,” he said.\n"
        self.assertEqual([[], [], [], ["tag"]], self.get_cues(page, ["OLAF"] * 4))
        self.assertEqual([["tag"]] * 3 + [[]], self.get_cues(page, ["OLAF"] * 3 + ["PETER"], groups=[["NITA"]],
                                                             narrator="NITA"))
        # Two such tags are not enough to call somebody the teller.
        self.assertEqual([[], [], []], self.get_cues(page.replace("“Line 2,” I said.\n\nA pause.\n\n", ""),
                                                     ["OLAF"] * 3))

    def test_a_book_without_blank_lines_has_one_paragraph_per_line(self):
        filler = "The road went on over the hill and down to the water again.\n" * 60
        page = filler + "“Is it far?”\n“Two miles.”\n" + filler
        self.assertEqual([["bounce"], ["bounce"]], self.get_cues(page, ["NITA", "NITA"]))
        # A line that ends with an open quotation belongs to the first paragraph, not to the next one.
        page = filler + "“Is it far\n“and is it cold?”\n“No.”\n" + filler
        self.assertEqual([[], ["bounce"], ["bounce"]], self.get_cues(page, ["NITA", "OLAF", "OLAF"]))

    def test_a_tag_before_the_quotation_counts_only_at_the_start_of_the_paragraph(self):
        self.assertEqual([["tag"]], self.get_cues("Nita said, “It is far.”\n", ["OLAF"], groups=[["NITA"]]))
        self.assertEqual([True, False, False], self.get_anchored(
            "Nita said, “It is far.”\n\n“One,” and then Nita said: “Two.”\n", ["NITA", "OLAF", "NITA"]))

    def test_two_people_who_each_have_a_tag_can_share_a_paragraph(self):
        for page in ("“Come,” said Nita. “No,” said Olaf.\n", "“Come,” said Nita. Olaf yelled, “No!”\n"):
            with self.subTest(page):
                self.assertEqual([[], []], self.get_cues(page, ["NITA", "OLAF"]))
                self.assertEqual([[], ["tag"]], self.get_cues(page, ["NITA", "NITA"], groups=[["OLAF"]]))
                self.assertEqual([["para_split", "tag"]] * 2, self.get_cues(page, ["OLAF", "NITA"]))
        for page in ("“Come,” said Nita. Olaf turned. “No!”\n", "“Come.” Nita turned. “No,” said Olaf.\n",
                     "“Come,” said Nita. “No!” Olaf turned.\n", "Nita turned. “Come.” “No,” said Olaf.\n"):
            with self.subTest(page):
                self.assertEqual([[], []], self.get_cues(page, ["NITA", "OLAF"]))
        for page in ("“Come,” said Nita. “No.”\n", "“Come,” said Nita to Olaf. “No.”\n", "“Come.” Nita looked at Olaf. “No.”\n",
                     "“Come,” said Nita. The door shut. “No.”\n"):
            with self.subTest(page):
                self.assertEqual([["para_split"]] * 2, self.get_cues(page, ["NITA", "OLAF"]))
        self.assertEqual([["para_split"]] * 2, self.get_cues("“Come.” “No,” said Olaf.\n", ["NITA", "OLAF"]))
        self.assertEqual([["para_split"]] * 3, self.get_cues(
            "“Come,” said Nita. “No,” said Olaf. “So?”\n", ["NITA", "OLAF", "PETER"]))
        self.assertEqual([[]] * 3, self.get_cues("“Come,” said Nita. “No,” said Olaf. “So?”\n", ["NITA", "OLAF", "OLAF"]))
        for words, expected in ((8, []), (9, ["para_split"])):
            page = f"“Come,” said Nita. {' '.join(['So'] * (words - 4))} Olaf turned. “No.” A gull. “No,” said Peter.\n"
            with self.subTest(words=words):
                self.assertEqual(expected, self.get_cues(page, ["NITA", "OLAF", "PETER"])[0])

    def test_a_paragraph_with_two_speakers_is_never_settled(self):
        page = "“Come,” said Nita, “now.”\n"
        self.assertEqual([True, True], self.get_anchored(page, ["NITA", "NITA"]))
        self.assertEqual([False, False], self.get_anchored(page, ["NITA", "OLAF"]))

    def test_speech_without_quotation_marks_is_closed_at_the_end_of_its_paragraph(self):
        entries = [{"type": "SPOKEN", "text": "— One."}, {"type": "SPOKEN", "text": "— Two."}]
        found = slips.find_turn_slips(slips.build_page(entries, "— One.\n\n— Two.\n"), ["NITA", "NITA"])
        self.assertEqual({0: {"bounce"}, 1: {"bounce"}}, found["cues"])
        # A quoted word further back in the narration is not the opening mark of the speech.
        found = slips.find_turn_slips(slips.build_page(entries, "The sign read “Inn” that night. — One.\n\n— Two.\n"),
                                      ["NITA", "NITA"])
        self.assertEqual({0: {"bounce"}, 1: {"bounce"}}, found["cues"])

    def test_a_pronoun_between_the_quotations_can_bring_the_second_speaker_in(self):
        told = "".join(f"“Line {n},” I said.\n\nA pause.\n\n" for n in range(3))
        for who, other, tag, turned in (("NITA", "OLAF", "Nita", "He"), ("OLAF", "NITA", "Olaf", "She"), ("NITA", "PETER", "Nita", "I"),
                                        ("NITA", "ILSE", "Nita", "She")):
            page = f"{told}{SplitRepairTests.GENDERS}“Come,” said {tag}. {turned} turned. “No!”\n"
            with self.subTest(turned=turned, other=other):
                # "She" can be either of two women, so it brings neither of them in.
                self.assertEqual([[], []] if other != "ILSE" else [["para_split"]] * 2, self.get_cues(
                    page, ["PETER"] * 3 + ["OLAF"] * 3 + ["NITA", "NITA", "ILSE" if other == "ILSE" else "NITA"] + [who, other],
                    groups=[["ILSE", "MISS BERG"]])[9:])


class CastTests(unittest.TestCase):
    """Who a written name can be, and who is a man, a woman or the teller."""

    def test_a_title_picks_one_of_two_people_with_the_same_surname(self):
        names = slips.CastNames(frozenset({"MR. BERG", "MRS. BERG", "OLAF"}), ())
        for text, expected in {"Mr. Berg": {"MR. BERG"}, "Mrs. Berg": {"MRS. BERG"}, "Miss Berg": {"MRS. BERG"}, "Sir Berg": {"MR. BERG"},
                               "Dr. Berg": {"MR. BERG", "MRS. BERG"}, "Berg": {"MR. BERG", "MRS. BERG"}, "Mr.": set(),
                               "Mr. Olaf": {"OLAF"}, "Mrs. Olaf": {"OLAF"}, "O. Olaf": {"OLAF"}, "Olaf Berg": set(), "Peter": set()}.items():
            with self.subTest(text):
                self.assertEqual(expected, names.get_people(text))

    def test_a_person_with_both_titles_can_be_either(self):
        names = slips.CastNames(frozenset({"BERG"}), (("BERG", "MR. BERG", "MRS. BERG"),))
        self.assertEqual({"BERG"}, names.get_people("Miss Berg"))
        self.assertEqual({"BERG"}, names.get_people("Lord Berg"))
        self.assertEqual({}, slips.get_genders([], [], names)[0])

    def test_an_empty_group_or_a_group_that_is_not_a_person_is_left_out(self):
        names = slips.CastNames(frozenset({"NITA", "NARRATOR"}), ((), ("NARRATOR", "THE VOICE"), ("OLAF",)))
        self.assertEqual({"NITA", "OLAF"}, set(names.forms))

    def get_votes(self, votes, speakers=()):
        """`votes` = {speaker: tags}. -> (genders, teller)."""
        said = [(who, tag) for who, tags in votes.items() for tag in tags.split()]
        rows = [{"index": index, "tag": tag} for index, (_, tag) in enumerate(said)]
        names = slips.CastNames(frozenset(votes) | frozenset(speakers), ())
        return slips.get_genders(rows, [who for who, _ in said], names)

    def test_a_gender_comes_from_the_title_or_from_enough_tags(self):
        for he, she, expected in ((1, 0, None), (2, 0, 0), (2, 1, None), (3, 1, 0), (4, 2, None), (5, 2, 0)):
            for order in ((0, 1), (1, 0)):
                pair = ("he", "she") if order == (0, 1) else ("she", "he")
                genders, _ = self.get_votes({"BERG": " ".join([pair[0]] * he + [pair[1]] * she)})
                with self.subTest(he=he, she=she, order=order):
                    self.assertEqual(None if expected is None else pair[0], genders.get("BERG"))
        self.assertEqual({"MRS. BERG": "she", "MR. BERG": "he"},
                         self.get_votes({"MRS. BERG": "he he he", "MR. BERG": "she she she"})[0])

    def test_the_teller_needs_three_tags_and_more_than_half_of_them(self):
        for votes, expected in (({"NITA": "i i i"}, "NITA"), ({"NITA": "i i"}, None), ({}, None),
                                ({"NITA": "i i i", "OLAF": "i i"}, "NITA"),
                                ({"NITA": "i i i", "OLAF": "i i i"}, None),
                                ({"NITA": "i i i", "OLAF": "i i", "PETER": "i i"}, None), ({"NARRATOR": "i i i"}, None)):
            with self.subTest(votes):
                self.assertEqual(expected, self.get_votes(votes)[1])

    def test_what_a_tag_says_about_a_speaker(self):
        names = slips.CastNames(frozenset({"NITA", "OLAF"}), ())
        genders = {"NITA": "she", "OLAF": "he"}
        for tag, expected in {"the old woman": ("against", None), "the old man": ("fits", None), "she": ("against", None),
                              "he": ("fits", None), "the doctor": (None, None), None: (None, None), "I": (None, None),
                              "Olaf": ("own", "OLAF"), "Nita": ("against", "NITA"), "Peter": (None, None)}.items():
            with self.subTest(tag):
                self.assertEqual(expected, slips.read_tag(tag, "OLAF", names, genders, None))
        self.assertEqual(("against", "NITA"), slips.read_tag("I", "OLAF", names, genders, "NITA"))
        self.assertEqual(("own", "NITA"), slips.read_tag("I", "NITA", names, genders, "NITA"))
        self.assertEqual(("against", None), slips.read_tag("Nita", "NITA", names, genders, "NITA"))


class SpanTests(unittest.TestCase):
    def test_entries_are_found_in_order_and_a_far_repeat_is_not_the_entry(self):
        source = "“Yes.” Then rain. “Yes!” " + "x" * 5000 + " “No.”"
        entries = [{"text": "Yes"}, {"text": "Then rain."}, {"text": "Yes"}, {"text": "No"}, {"text": "…"}, {}]
        spans = slips.get_entry_spans(entries, source)
        self.assertEqual(["Yes", "Then rain", "Yes"], [source[start:end] for start, end in spans[:3]])
        self.assertLess(spans[0][0], spans[2][0])
        self.assertEqual([None, None, None], spans[3:])

    def test_the_search_limit_is_counted_in_letters(self):
        for gap, is_found in ((slips.SEARCH_CHARS + 4, True), (slips.SEARCH_CHARS + 5, False)):
            with self.subTest(gap=gap):
                span, = slips.get_entry_spans([{"text": "Done"}], "-" * 9000 + "x" * gap + "Done")
                self.assertEqual(is_found, span is not None)

    def test_a_letter_that_grows_in_lower_case_keeps_its_place(self):
        source = "İİ “İz.” end"
        self.assertEqual("İz", source[slice(*slips.get_entry_spans([{"text": "İİ"}, {"text": "İz"}], source)[1])])

    def test_an_entry_that_is_not_on_the_page_is_left_out(self):
        page = slips.build_page([{"type": "SPOKEN", "text": "Never written"}, {"type": "SPOKEN", "text": "Yes"}],
                                "“Yes.”")
        self.assertEqual([1], [row["index"] for row in page["rows"]])


class SplitRepairTests(PageCase):
    SPLIT = "“It is far,” said Nita, “and it is cold.”\n"
    # Three tags each, so that the page itself says who is he and who is she, whatever one wrong line adds.
    GENDERS = "".join(f"“{line},” {who} said.\n\nA pause.\n\n" for line, who in zip(
        ("One", "Two", "Three", "Four", "Five", "Six"), ("he",) * 3 + ("she",) * 3, strict=True))
    KNOWN = ["OLAF"] * 3 + ["NITA"] * 3

    def test_the_named_speaker_takes_the_whole_paragraph(self):
        for wrong in (["OLAF", "NITA"], ["NITA", "OLAF"]):
            with self.subTest(wrong=wrong):
                self.assertEqual(["NITA", "NITA"], self.get_repaired(self.SPLIT, wrong))

    def test_a_right_paragraph_is_left_alone(self):
        self.assertEqual(["NITA", "NITA"], self.get_repaired(self.SPLIT, ["NITA", "NITA"]))
        self.assertEqual(["OLAF", "OLAF"], self.get_repaired(self.SPLIT, ["OLAF", "OLAF"]))    # not split: asked, not repaired

    def test_a_tag_that_names_neither_speaker_repairs_nothing(self):
        page = "“It is far,” said Peter, “and it is cold.”\n\nA pause.\n\n“Yes,” said Peter.\n"
        self.assertEqual(["OLAF", "NITA", "PETER"], self.get_repaired(page, ["OLAF", "NITA", "PETER"]))

    def test_a_pronoun_decides_between_a_man_and_a_woman(self):
        for pronoun, spoken, expected in (("he", ["OLAF", "NITA"], "OLAF"), ("she", ["OLAF", "NITA"], "NITA"),
                                          ("he", ["NITA", "OLAF"], "OLAF"), ("she", ["NITA", "OLAF"], "NITA")):
            page = f"{self.GENDERS}“It is far,” {pronoun} said, “and it is cold.”\n"
            with self.subTest(pronoun=pronoun, spoken=spoken):
                self.assertEqual([expected] * 2, self.get_repaired(page, self.KNOWN + spoken)[6:])

    def test_a_pronoun_between_two_women_or_with_an_unknown_gender_decides_nothing(self):
        page = self.GENDERS.replace(" he ", " she ") + "“It is far,” she said, “and it is cold.”\n"
        self.assertEqual(["ILSE", "NITA"], self.get_repaired(page, ["ILSE"] * 3 + ["NITA"] * 3 + ["ILSE", "NITA"])[6:])
        page = self.GENDERS + "“It is far,” she said, “and it is cold.”\n"
        self.assertEqual(["NITA", "PETER"], self.get_repaired(page, self.KNOWN + ["NITA", "PETER"])[6:])

    def test_the_teller_is_never_she(self):
        told = "".join(f"“Line {n},” I said.\n\nA pause.\n\n" for n in range(3))
        page = told + self.GENDERS + "“It is far,” she said, “and it is cold.”\n"
        self.assertEqual(["NITA", "NITA"], self.get_repaired(page, ["PETER"] * 3 + self.KNOWN + ["NITA", "PETER"])[9:])

    def test_a_paragraph_that_two_tags_share_stays_shared(self):
        page = "“Come,” said Nita. “No,” said Olaf.\n"
        self.assertEqual(["NITA", "OLAF"], self.get_repaired(page, ["NITA", "OLAF"]))
        for last in ("he said", "she said"):
            page = f"{self.GENDERS}“Come,” {'she' if last == 'he said' else 'he'} said. “No,” {last}.\n"
            spoken = ["NITA", "OLAF"] if last == "he said" else ["OLAF", "NITA"]
            with self.subTest(last=last):
                self.assertEqual(spoken, self.get_repaired(page, self.KNOWN + spoken)[6:])

    def test_a_name_does_not_overrule_the_second_speakers_own_pronoun(self):
        page = self.GENDERS + "“Come,” said Nita. “No,” he said.\n"
        self.assertEqual(["NITA", "OLAF"], self.get_repaired(page, self.KNOWN + ["NITA", "OLAF"])[6:])
        # Nita's gender is unknown here, so nothing says that "he" cannot be her; Olaf keeps the line that fits him.
        page = "“A,” he said.\n\nA pause.\n\n“B,” he said.\n\nA pause.\n\n“Come,” said Nita. “No,” he said.\n"
        self.assertEqual(["NITA", "OLAF"], self.get_repaired(page, ["OLAF", "OLAF", "NITA", "OLAF"])[2:])

    def test_a_quotation_right_after_a_closed_one_can_be_an_answer(self):
        self.assertEqual(["NITA", "OLAF"], self.get_repaired("“Come.” “No,” said Olaf.\n", ["NITA", "OLAF"]))
        self.assertEqual(["NITA", "OLAF", "OLAF"], self.get_repaired(
            "“Come.” “No,” said Olaf, “never.”\n", ["NITA", "OLAF", "PETER"]))

    def test_one_quotation_that_step_1_cut_in_two_is_one_speaker(self):
        page = "“It is far. And it is cold,” said Nita.\n"
        entries = [{"type": "SPOKEN", "text": "It is far."}, {"type": "SPOKEN", "text": "And it is cold,"},
                   {"type": "NARRATOR", "text": "said Nita."}]
        record = slips.build_page(entries, page)
        found = slips.find_turn_slips(record, ["OLAF", "NITA", "NARRATOR"])
        self.assertEqual({0: "NITA"}, slips.get_split_repairs(record, found))
        self.assertEqual({}, slips.build_recheck_plan(entries[:2], ["OLAF", "NITA"], "“It is far. And it is cold.”\n")["repairs"])

    def test_a_long_stretch_of_narration_ends_what_the_tag_covers(self):
        page = ("“Stay,” said Nita, “right here.” The boy, who had already taken off his boots and his coat, only shook "
                "his head at this. “Never.”\n")
        self.assertEqual(["NITA", "NITA", "THE BOY"], self.get_repaired(page, ["NITA", "OLAF", "THE BOY"]))

    def test_the_tag_covers_a_beat_of_eight_words(self):
        for words, expected in ((8, ["NITA", "NITA"]), (9, ["NITA", "OLAF"])):
            page = f"“Stay,” said Nita {' '.join(['so'] * (words - 2))}, “right here.”\n"
            with self.subTest(words=words):
                self.assertEqual(expected, self.get_repaired(page, ["NITA", "OLAF"]))

    def test_a_line_that_the_narration_can_give_to_somebody_else_is_not_repaired(self):
        """Each page is right as it stands; the same patterns in real novels are why the rule is this narrow."""
        for page in (
                "“Go,” said Olaf. Nita yelled, “No!”", "“Go,” said Olaf. Nita turned. “No!”",
                "“Go,” said Olaf. She turned. “No!”", "“Go,” said Olaf. The door shut. “No!”",
                "“Go,” said Olaf, while Nita answered, “No!”", "“Go,” said Olaf; and she turned: “No!”",
                "“Go,” said Olaf to Nita, “No!”", "“Go,” said Olaf. “No!” Nita turned.", "“Go,” said Olaf. “No!” She turned.",
                "“Go,” said Olaf. “No!” said a voice.", "“Go,” said Olaf. “No!” she said.", "“Go,” said Olaf: “No!”", "Olaf asked, “Go?” Nita said, “No!”",
                "Olaf turned. “Go.” Nita said, “No!”", "“Go.” Nita said, “No!”", "Olaf said, … “Go?” Nita said, “No!”"):
            with self.subTest(page):
                self.assertEqual(["OLAF", "NITA"], self.get_repaired(
                    f"{self.GENDERS}{page}\n", self.KNOWN + ["OLAF", "NITA"])[6:])
        for page in ("“Go?” Olaf turned. “No,” said Nita.", "“Go?” He turned. “No,” said Nita.",
                     "“Go?” and a pause, “No,” said Nita.", "Olaf asked: “Go?” “No,” said Nita."):
            with self.subTest(page):
                self.assertEqual(["OLAF", "NITA"], self.get_repaired(
                    f"{self.GENDERS}{page}\n", self.KNOWN + ["OLAF", "NITA"])[6:])

    def test_one_plain_tag_covers_both_sides(self):
        for between in (", ", " quietly, ", " to Peter, ", " to Mr. Berg, ", " to Mrs. Berg, ", " to Dr. Berg, "):
            page = f"{self.GENDERS}“Go,” said Olaf{between}“no!”\n"
            with self.subTest(between):
                self.assertEqual(["OLAF", "OLAF"], self.get_repaired(page, self.KNOWN + ["OLAF", "ILSE"])[6:])
        for page in ("“Go?” Olaf said, “No!”\n", "“Go,” her Father said, “no!”\n", "“Go,” said Olaf, “…no!”\n"):
            with self.subTest(page):
                self.assertEqual(["OLAF", "OLAF"], self.get_repaired(self.GENDERS + page, self.KNOWN + ["OLAF", "NITA"])[6:])

    def test_a_reply_after_the_sentence_of_the_tag_keeps_its_speaker(self):
        """Two people can share a paragraph. Each page is right as it stands, so a repair would only break it."""
        for page in ("“Can you hear me?” asked Olaf. “Yes, I can hear you now.”", "“Go,” said Olaf. He sat down. “No!”",
                     "“Go.” Olaf said. “No!”", "“Go,” said Olaf.-- “No!”", "“Go,” said Olaf; “no!”", "“Go,” said Olaf—“no!”",
                     "“Go,” said Olaf “no!”", "“Go,” said Olaf; his sister, “No!”", "“Go,” said Olaf—his sister, “No!”",
                     "“Go,” said Olaf, and his sister, “No!”", "“Go,” said Olaf, but his sister, “No!”",
                     "“Go,” said Olaf: his sister, “No!”", "“Go,” said Olaf, right now,” “No!”"):       # a lost opening mark
            with self.subTest(page):
                self.assertEqual(["OLAF", "NITA"], self.get_repaired(
                    f"{self.GENDERS}{page}\n", self.KNOWN + ["OLAF", "NITA"])[6:])

    def test_a_tag_that_opens_the_next_quotation_does_not_hold_the_paragraph_together(self):
        for opens in ("and Nita said", "then Nita said", "but Miss Nita said", "and she said", "and I said"):
            page = f"{self.GENDERS}“Come,” said Olaf, “it is late,” {opens}, “No.”\n"
            with self.subTest(opens):
                self.assertEqual(["OLAF", "OLAF", "NITA"], self.get_repaired(page, self.KNOWN + ["OLAF", "OLAF", "NITA"])[6:])

    def test_a_dash_at_the_edge_of_a_quotation_can_mark_a_reply(self):
        for dash in ("-", "--", "‒", "–", "—", "―", "\u2060—", "—\u2060", "\u200b—", "\u00ad—"):     # the last four hold an invisible mark
            for page, names in (
                    (f"“Can I leave?” {dash} Olaf said, “Yes, you can.”", ["NITA", "OLAF"]),
                    (f"“Can I leave{dash}” Olaf said, “Yes, you can.”", ["NITA", "OLAF"]),
                    (f"“Can I leave?” {dash} Olaf said, “… Yes, you can.”", ["NITA", "OLAF"]),
                    (f"“I forbid it,” said Olaf, “{dash} You don’t get to decide!”", ["OLAF", "NITA"]),
                    (f"“I forbid it,” said Olaf {dash} “You don’t get to decide!”", ["OLAF", "NITA"])):
                with self.subTest(page=page):
                    self.assertEqual(names, self.get_repaired(page, names))
                    self.assertEqual([[], []], self.get_cues(page, names))

    def test_a_dash_after_a_silent_reply_still_marks_the_next_turn(self):
        page, names = f"{self.GENDERS}“Go,” said Olaf, “…” “—No!”", ["OLAF", "NITA", "NITA"]
        self.assertEqual(names, self.get_repaired(page, self.KNOWN + names)[6:])

    def test_a_dash_hides_only_the_tag_right_beside_it(self):
        for page, cues in (
                ("“Can I leave?” — Olaf said, “Yes, you can.”", [[], ["tag"]]),
                ("“Can I leave?” — Olaf said: “Yes, you can.”", [[], ["tag"]]),
                ("“Can I leave?” — Olaf said, —“Yes, you can.”", [[], ["tag"]]),
                ("“Can I leave?” – Olaf said, –“Yes, you can.”", [[], ["tag"]]),
                ("“Can I leave?” — Olaf said—, “Yes, you can.”", [[], ["tag"]]),
                ("“I forbid it,” Olaf said, “—You don’t get to decide!”", [["tag"], []]),
                ("“I forbid it,” said Olaf, “—You don’t get to decide!”", [["tag"], []])):
            with self.subTest(page=page):
                self.assertEqual(cues, self.get_cues(self.GENDERS + page, self.KNOWN + ["NITA", "NITA"])[6:])
        # A name can hold a mark and a hyphen; a tag that stands far away is not the quotation's own.
        for tail, name in ((",” said Will-o’-the-Wisp.", "Will-o’-the-Wisp"), (",” " + "* " * 200 + "said Olaf.", None)):
            with self.subTest(tail=tail):
                self.assertEqual(name, slips.get_tag_subject({"tail": tail, "beat": ""}))
        far = "—” " + "* " * 200 + "Olaf began, but Nita cut in, “"
        self.assertEqual((None, far), slips.get_lead_parts(far))
        # A hyphen inside the narration is not at the edge of a quotation.
        page = f"{self.GENDERS}“It is far,” said Olaf half-heartedly, “and it is cold.”"
        self.assertEqual(["OLAF", "OLAF"], self.get_repaired(page, self.KNOWN + ["OLAF", "NITA"])[6:])

    def test_an_interrupted_speakers_tag_is_not_the_next_speakers(self):
        for dash in ("-", "--", "‒", "–", "—", "―"):
            for tag in ("Olaf began, but Nita cut in,", "he began, but she shook her head at once,", "Olaf began; and Nita interposed gaily:",
                        "Olaf began, but somebody else cut in,",
                        "Olaf began, when Nita, who had been listening at the door, broke in,",
                        "Olaf murmured, while the young woman, smiling at her brother, replied:"):
                page = f"{self.GENDERS}“But I{dash}” {tag} “No!”"
                with self.subTest(page=page[len(self.GENDERS):]):
                    self.assertEqual([[], []], self.get_cues(page, self.KNOWN + ["OLAF", "NITA"])[6:])
        page = f"{self.GENDERS}“You speak in such terms—” Nita interrupted him. “I never heard the like.”"
        self.assertEqual([[], []], self.get_cues(page, self.KNOWN + ["OLAF", "NITA"])[6:])
        # Step 1 cut Nita's line in two and Step 2 got one half wrong. Olaf's tag is no reason to take the other half too.
        page = f"{self.GENDERS}“But I—” Olaf began, but Nita cut in, “No! Never again!”"
        entries = [*get_page_entries(page)[:-1], {"type": "SPOKEN", "text": "No!"}, {"type": "SPOKEN", "text": "Never again!"}]
        plan = slips.build_recheck_plan(entries, get_speakers(entries, self.KNOWN + ["OLAF", "NITA", "OLAF"]), page, asks=False)
        self.assertEqual({}, plan["repairs"])

    def test_a_dash_hides_no_tag_where_no_quotation_follows(self):
        for tag in ("said Olaf.", "Olaf began.", "said Olaf, as if he had more to say, and sat down.",
                    "Olaf began, and sat down.", "Olaf began, with the guard’s leave, and sat down."):
            with self.subTest(tag):
                self.assertEqual(["tag"], self.get_cues(f"{self.GENDERS}“But I—” {tag}\n", self.KNOWN + ["NITA"])[6])

    def get_asked(self, paragraph, spoken):
        """The spoken texts in the question about a wrong speaker right after `paragraph`."""
        page = f"{self.GENDERS}{paragraph}\n\n“Then go,” said Olaf.\n\n“Wait for me,” said Peter.\n"
        entries = get_page_entries(page)
        plan = slips.build_recheck_plan(entries, get_speakers(entries, self.KNOWN + spoken + ["PETER", "PETER"]), page)
        self.assertEqual({}, plan["repairs"])
        asked = {entries[index]["text"] for piece in plan["slices"] for index in piece["targets"]}
        self.assertIn("Then go,", asked)
        return asked - {"Then go,", "Wait for me,"}

    def test_a_dash_hides_no_tag_that_cannot_open_the_next_quotation(self):
        # The interrupted speaker goes on in the same paragraph. The tag settles both lines, so a question about the
        # slip in the next paragraph does not include them.
        for tag in ("began Nita.", "Nita began.", "said Nita,", "began Nita, and stopped."):
            for dash in ("--", "—", "\u2060—"):
                with self.subTest(tag=tag, dash=dash):
                    paragraph = f"“I was only{dash}” {tag} “Let me speak.”"
                    self.assertEqual(set(), self.get_asked(paragraph, ["NITA", "NITA"]))
                    # And it speaks against anybody else.
                    self.assertEqual(["tag"], self.get_cues(self.GENDERS + paragraph, self.KNOWN + ["OLAF", "OLAF"])[6])

    def test_an_unclear_tag_protects_a_speaker_but_doubts_nobody(self):
        # Nita goes on: her tag keeps both lines out of the question about the next paragraph.
        for words in ("looking at Olaf", "before Olaf could answer", "her hand trembling", "then continued", "as she looked at Olaf",
                      "while Olaf listened", "when Olaf looked up", "though Olaf shook his head", "the tears in her eyes",
                      "and she looked at Olaf", "Olaf’s hand in hers", "and stopped"):
            for paragraph in (f"“I was only—” Nita began, {words}, “trying to help.”",
                              f"“I was only—” Nita began, {words}. “Let me speak.”"):
                with self.subTest(paragraph):
                    self.assertEqual(set(), self.get_asked(paragraph, ["NITA", "NITA"]))
        self.assertEqual(set(), self.get_asked("“I was only asking” — Nita said — “for you.”", ["NITA", "NITA"]))
        # Olaf cuts in: her tag is no reason to doubt that the second line is his.
        for words in ("but Olaf cut in", "as Olaf cut in", "until Olaf broke in", "whereupon Olaf said", "and at once Olaf cried",
                      "but, before she could finish, Olaf interposed", "when Olaf, who had been listening, suddenly replied",
                      "only for Olaf to cut in", "and her brother cut in", "and a voice cried"):
            with self.subTest(words):
                page = f"{self.GENDERS}“I was only—” Nita began, {words}, “No!”"
                self.assertEqual([[], []], self.get_cues(page, self.KNOWN + ["NITA", "OLAF"])[6:])
        # If Step 2 gave her that line too, nothing protects the mistake where the page names him as the next speaker.
        for words in ("but Olaf cut in", "as Olaf cut in", "whereupon Olaf said", "and Olaf interposed",
                      "when Olaf, who had been listening, suddenly replied"):
            with self.subTest(words):
                self.assertEqual({"I was only—", "No!"}, self.get_asked(f"“I was only—” Nita began, {words}, “No!”", ["NITA", "NITA"]))

    def test_an_action_after_a_quotation_is_not_its_tag(self):
        for mark in ("—", "--", "\u2060—", "!", "?"):
            for action in (
                    "began to pack her suitcase", "began packing her bag", "began a long speech", "began slowly to pack", "began again to pack",
                    "began her letter", "Began to cry", "continued to pack", "continued walking", "continues the game", "continued on her way",
                    "went on packing", "went on with her work", "went on up the stairs", "resumed her seat", "resumes his walk",
                    "returned to her packing", "returned the letter", "returns home", "pursued him", "put in another log", "called a cab",
                    "called Peter over", "calls it a day", "snapped the lid shut", "said nothing", "said softly that it was late", "replied no more"):
                with self.subTest(mark=mark, action=action):
                    self.assertEqual([], self.get_cues(f"{self.GENDERS}“Do not go{mark}” Nita {action}.\n", self.KNOWN + ["OLAF"])[6])
                    # The one who acts is still the likely speaker, so her own line stays settled.
                    self.assertEqual(set(), self.get_asked(f"“Do not go{mark}” Nita {action}.", ["NITA"]))
        # Nor is it the tag of the quotation after it.
        page = f"{self.GENDERS}“Do not go—” Nita began to pack, “or I shall be sad.”"
        self.assertEqual([[], []], self.get_cues(page, self.KNOWN + ["OLAF", "OLAF"])[6:])

    def test_a_verb_that_can_also_be_an_action_is_still_a_tag(self):
        for tag in ("began", "began to say", "began again", "began slowly", "began in a low voice", "began, looking at Olaf", "began, and stopped",
                    "began with a smile", "went on", "went on after a pause", "continued", "continued to Olaf", "returned with a laugh",
                    "called", "called out", "called to Olaf", "called after him", "said to her brother"):
            for mark in ("—", "!"):
                with self.subTest(tag=tag, mark=mark):
                    self.assertEqual(["tag"], self.get_cues(f"{self.GENDERS}“I was only{mark}” Nita {tag}.\n", self.KNOWN + ["OLAF"])[6])

    def test_an_interruption_is_not_the_tag_of_the_line_that_it_cuts_off(self):
        for words in ("interrupted", "interrupted him", "interrupts him with a laugh", "suddenly interrupted"):
            with self.subTest(words):
                self.assertEqual([], self.get_cues(f"{self.GENDERS}“But if you—” Nita {words}.\n", self.KNOWN + ["OLAF"])[6])
                # It rather speaks against her, so it does not settle the line as hers.
                self.assertEqual({"But if you—"}, self.get_asked(f"“But if you—” Nita {words}.", ["NITA"]))
        for page in ("“Say no more,” Nita interrupted.\n", "“Say no more!” Nita interrupted him.\n", "“But if you—” interrupted Nita.\n"):
            with self.subTest(page):
                self.assertEqual(["tag"], self.get_cues(self.GENDERS + page, self.KNOWN + ["OLAF"])[6])

    def test_a_quote_embedded_in_a_narrative_clause_keeps_its_speaker(self):
        page = ("“Will you wait?” She leaned closer to hear what he had said; "
                "and after his saying “No,” she added, “Are you sure?”")
        names = ["MRS. HART", "MR. POND", "MRS. HART"]
        self.assertEqual(names, self.get_repaired(page, names))
        for before in ("Upon her saying “", "Upon her saying “…", "Upon her saying, “", "He laughed. Upon her saying “"):
            with self.subTest(before):
                self.assertEqual(["NITA", "OLAF"], self.get_repaired(
                    f"{self.GENDERS}{before}No,” he added, “Then I go.”\n", self.KNOWN + ["NITA", "OLAF"])[6:])
        for tag in ("said Olaf", "said Olaf quietly,"):
            with self.subTest(tag):
                self.assertEqual(["OLAF", "NITA", "OLAF"], self.get_repaired(
                    f"{self.GENDERS}“Go,” {tag} upon her saying “No,” he added, “Then I go.”\n",
                    self.KNOWN + ["OLAF", "NITA", "OLAF"])[6:])

    def test_a_sentence_before_the_paragraphs_first_quotation_does_not_stop_the_repair(self):
        for page, spoken in (("He turned. “Go,” he said, “now!”", 2), ("“Go,” said Olaf quietly, “now,” he added, “at once!”", 3)):
            with self.subTest(page):
                self.assertEqual(["OLAF"] * spoken, self.get_repaired(
                    f"{self.GENDERS}{page}\n", self.KNOWN + ["OLAF"] * (spoken - 1) + ["NITA"])[6:])

    def test_a_tag_that_rules_one_person_out_does_not_prove_the_other(self):
        """"She" is not Olaf. Nothing on these pages says that Peter is a woman, so the question has to decide."""
        page = self.GENDERS + "“It is far,” she said, “and it is cold.”\n"
        self.assertEqual(["OLAF", "PETER"], self.get_repaired(page, self.KNOWN + ["OLAF", "PETER"])[6:])
        self.assertEqual(["NITA", "NITA"], self.get_repaired(page, self.KNOWN + ["OLAF", "NITA"])[6:])
        # The tag that decides need not be the first one.
        page = self.GENDERS + "“It is far,” said the stranger, “and it is cold,” she said.\n"
        self.assertEqual(["NITA", "NITA"], self.get_repaired(page, self.KNOWN + ["NITA", "OLAF"])[6:])

    def test_a_pronoun_that_fits_both_does_not_stop_the_repair(self):
        women = self.GENDERS.replace(" he ", " she ")
        for turned, expected in (("She", "NITA"), ("Ilse", "ILSE")):
            with self.subTest(turned):
                self.assertEqual(["NITA", expected], self.get_repaired(
                    f"{women}“Go,” said Nita, “no!” {turned} turned.\n", ["ILSE"] * 3 + ["NITA"] * 3 + ["NITA", "ILSE"])[6:])

    def test_he_said_can_be_either_of_two_men(self):
        men = self.GENDERS.replace(" she ", " he ")
        self.assertEqual(["OLAF", "PETER"], self.get_repaired(
            f"{men}“Go,” said Olaf. “No,” he said.\n", ["OLAF"] * 3 + ["PETER"] * 3 + ["OLAF", "PETER"])[6:])

    def test_two_wrong_names_in_one_paragraph_are_left_to_the_question(self):
        self.assertEqual(["OLAF", "NITA"], self.get_repaired("“Come,” said Nita. “No,” said Olaf.\n", ["OLAF", "NITA"]))

    def test_a_paragraph_without_a_tag_or_with_three_speakers_is_left_alone(self):
        self.assertEqual(["NITA", "OLAF"], self.get_repaired("“One,” and a pause, “two.”\n", ["NITA", "OLAF"]))
        page = self.GENDERS + "“One,” he said, “two,” he said, “three.”\n"
        self.assertEqual(["NITA", "OLAF", "PETER"], self.get_repaired(page, self.KNOWN + ["NITA", "OLAF", "PETER"])[6:])

    def test_a_line_whose_speaker_the_source_states_is_never_repaired(self):
        self.assertEqual(["OLAF", "NITA"], self.get_repaired(self.SPLIT, ["OLAF", "NITA"], settled=[0]))
        self.assertEqual(["NITA", "NITA"], self.get_repaired(self.SPLIT, ["OLAF", "NITA"], settled=[1]))

    def test_a_repair_never_spreads_a_missing_name(self):
        for name in ("UNKNOWN", "NARRATOR", "SYSTEM"):
            page = self.GENDERS + "“It is far,” he said, “and it is cold.”\n"
            with self.subTest(name):
                self.assertEqual(["NITA", name], self.get_repaired(page, self.KNOWN + ["NITA", name])[6:])
                self.assertEqual(["NITA", "NITA"], self.get_repaired(self.SPLIT, [name, "NITA"]))


class SliceTests(PageCase):
    def get_targets(self, page, spoken, **options):
        """Slices as numbers of the spoken lines."""
        record, found, indexes = self.build(page, spoken, **options)
        return [[indexes.index(index) for index in piece["targets"]] for piece in slips.build_slices(record, found)]

    @staticmethod
    def get_exchange(count, tags=()):
        return "\n\n".join(f"“Line {n}.”" + (f" said {dict(tags)[n]}." if n in dict(tags) else "")
                           for n in range(count)) + "\n"

    def test_a_page_without_a_contradiction_has_no_slice(self):
        self.assertEqual([], self.get_targets(self.get_exchange(6), ["NITA", "OLAF"] * 3))

    def test_a_slice_reaches_two_paragraphs_to_each_side(self):
        # Three-speaker non-alternating prose stops at REACH = 2; two-speaker untagged runs extend (#4867).
        spoken = ["PETER", "OLAF", "NITA", "OLAF", "OLAF", "NITA", "PETER", "OLAF", "NITA"]
        self.assertEqual([[1, 2, 3, 4, 5, 6]], self.get_targets(self.get_exchange(9), spoken))

    def test_a_settled_tag_stops_the_slice_and_is_not_asked(self):
        spoken = ["NITA", "OLAF", "NITA", "OLAF", "OLAF", "NITA", "OLAF", "NITA", "OLAF"]
        page = self.get_exchange(9, {2: "Nita", 5: "Nita"})
        record, found, indexes = self.build(page, spoken)
        piece, = slips.build_slices(record, found)
        self.assertEqual([indexes[3], indexes[4]], piece["targets"])
        self.assertEqual((2, 5), (piece["left"], piece["right"]))

    def test_a_tag_inside_the_contradiction_is_asked_again(self):
        spoken = ["NITA", "OLAF", "OLAF", "NITA"]
        self.assertEqual([[0, 1, 2, 3]], self.get_targets(self.get_exchange(4, {2: "Olaf"}), spoken))

    def test_narration_between_two_exchanges_keeps_them_apart(self):
        page = self.get_exchange(2) + "\nNobody spoke for a while.\n\n" + self.get_exchange(2).replace("Line", "Word")
        self.assertEqual([[0, 1], [2, 3]], self.get_targets(page, ["NITA"] * 4))

    def test_slices_that_touch_become_one_up_to_the_size_limit(self):
        self.assertEqual([[0, 1, 2, 3, 4, 5, 6]], self.get_targets(
            self.get_exchange(7), ["NITA", "NITA", "OLAF", "NITA", "OLAF", "OLAF", "NITA"]))
        whole = self.get_targets(self.get_exchange(60), ["NITA"] * 60)
        self.assertEqual([(0, 23), (20, 43), (40, 59)], [(piece[0], piece[-1]) for piece in whole])
        self.assertLessEqual(max(map(len, whole)), slips.MAX_UNITS)

    def test_only_slices_that_share_a_paragraph_become_one(self):
        def get_ranges(*collisions):
            spoken, who = [], 0
            for n in range(24):
                who = who if n in collisions else (who + 1) % 3
                spoken.append(("NITA", "OLAF", "PETER")[who])
            return [(piece[0], piece[-1]) for piece in self.get_targets(self.get_exchange(24), spoken)]

        self.assertEqual([(0, 10)], get_ranges(3, 8))            # 0-5 and 5-10
        self.assertEqual([(0, 5), (6, 11)], get_ranges(3, 9))
        self.assertEqual([(0, 5), (11, 19)], get_ranges(3, 14, 17))

    def test_a_line_whose_speaker_the_source_states_is_not_asked(self):
        self.assertEqual([[1]], self.get_targets(self.get_exchange(2), ["NITA", "NITA"], settled=[0]))
        self.assertEqual([], self.get_targets(self.get_exchange(2), ["NITA", "NITA"], settled=[0, 1]))


class PassageTests(PageCase):
    def get_passage(self, page, spoken, **options):
        record, found, _ = self.build(page, spoken, **options)
        piece, = slips.build_slices(record, found)
        return slips.build_slice_passage(record, found, piece)

    def test_lines_are_numbered_and_settled_lines_are_named(self):
        page = ("The lamp was out.\n\n“Is it far?” asked Nita.\n\n“Two miles,” came the answer.\n\n“Then we walk.”\n\n"
                "“No.”\n\n“Come on,” said Olaf, “it is late.”\n\nThey went.\n")
        passage, turns = self.get_passage(page, ["NITA", "OLAF", "NITA", "NITA", "OLAF", "OLAF"])
        self.assertEqual(
            "The lamp was out.\n\n{NITA} “Is it far?” asked Nita.\n\n|0|“Two miles,”|0| came the answer.\n\n"
            "|1|“Then we walk.”|1|\n\n|2|“No.”|2|\n\n{OLAF} “Come on,” said Olaf, {OLAF} “it is late.”\n\nThey went.",
            passage)
        self.assertEqual("NITA (settled) > [0] > [1] > [2] > OLAF (settled)", turns)

    def test_lines_of_one_paragraph_share_a_step_and_an_open_line_is_counted(self):
        page = "“One.”\n\n“Two,” came the answer, “three.”\n\n“Four.”\n\n“Five.”\n\n“Six,” said Olaf.\n"
        _, turns = self.get_passage(page, ["NITA", "OLAF", "OLAF", "OLAF", "NITA", "OLAF"], settled=[4])
        self.assertEqual("[0] > [1] + [2] > [3] > (open) > OLAF (settled)", turns)

        passage, _ = self.get_passage(page, ["NITA", "OLAF", "OLAF", "OLAF", "NITA", "OLAF"], settled=[4])
        self.assertIn("|3|“Four.”|3|\n\n“Five.”\n\n{OLAF} “Six,” said Olaf.", passage)

    def test_the_book_cannot_write_the_marks_of_the_request(self):
        passage, _ = self.get_passage("A sign read {OLAF} |0|.\n\n“One |1| {x} here.”\n\n“Two.”\n", ["NITA", "NITA"])
        self.assertEqual("A sign read (OLAF) /0/.\n\n|0|“One /1/ (x) here.”|0|\n\n|1|“Two.”|1|", passage)

    def test_every_asked_line_is_marked_whatever_follows_its_quotation(self):
        # Without a closing mark of its own, the first line must not swallow the opening mark of the second.
        entries = [{"type": "SPOKEN", "text": "Wait"}, {"type": "SPOKEN", "text": "Élan is here"}]
        for source in ('"Wait. "Élan is here."\n', '"Wait." "Élan is here."\n', "'Wait' 'Élan is here'\n"):
            record = slips.build_page(entries, source)
            found = slips.find_turn_slips(record, ["NITA", "OLAF"])
            passage, _ = slips.build_slice_passage(record, found, slips.build_slices(record, found)[0])
            with self.subTest(source=source):
                self.assertEqual(["0", "0", "1", "1"], re.findall(r"\|(\d)\|", passage))
                self.assertEqual(source.strip(), re.sub(r"\|\d\|", "", passage))
        # A line without quotation marks starts at its first letter.
        record = slips.build_page(entries, "Wait.\n\nÉlan is here.\n")
        found = slips.find_turn_slips(record, ["NITA", "NITA"])
        passage, _ = slips.build_slice_passage(record, found, slips.build_slices(record, found)[0])
        self.assertEqual("|0|Wait|0|.\n\n|1|Élan is here|1|.", passage)

    def test_the_view_is_measured_from_the_edges_of_the_passage(self):
        page = ("Not shown.\n\nShown before.\n\n“One,” and a long pause, “two.”\n\n“Three,” and a long pause, “four.”\n\n"
                "Shown after.\n\nNot shown.\n")
        with patch.object(slips, "BEFORE_CHARS", 8), patch.object(slips, "AFTER_CHARS", 8):
            passage, _ = self.get_passage(page, ["NITA"] * 4)
        self.assertEqual("Shown before.\n\n|0|“One,”|0| and a long pause, |1|“two.”|1|\n\n|2|“Three,”|2| and a long pause, "
                         "|3|“four.”|3|\n\nShown after.", passage)

    def test_the_nearest_settled_line_stays_in_view_past_the_usual_limit(self):
        long_line = "“" + "word " * 400 + "end.”"
        asked = "“A.”\n\n“B.”\n\n“C.”\n\n“D.”"
        start = "It rained. " * 500 + "\n\n"
        for middle, is_shown in ((1, True), (3, False)):
            others = [long_line] * middle
            between = ["OLAF", "NITA", "OLAF"][:middle]
            page = start + "\n\n".join(["Far away.", "“Zero,” said Olaf.", "“First,” said Nita.", *others, asked]) + "\n"
            passage, turns = self.get_passage(page, ["OLAF", "NITA", *between, "PETER", "ILSE", "PETER", "PETER"])
            with self.subTest(before=middle):
                self.assertEqual(is_shown, "{NITA} “First,”" in passage)
                self.assertEqual(is_shown, turns.startswith("NITA (settled)"))
                self.assertNotIn("Zero", passage)
            page = start + "\n\n".join([asked, *others, "“Last,” said Nita.", "“After,” said Olaf.", "Far away."]) + "\n"
            passage, turns = self.get_passage(page, ["PETER", "PETER", "ILSE", "PETER", *between, "NITA", "OLAF"])
            with self.subTest(after=middle):
                self.assertEqual(is_shown, "{NITA} “Last,”" in passage)
                self.assertEqual(is_shown, turns.endswith("NITA (settled)"))
                self.assertNotIn("Far away", passage)


class AcceptanceTests(PageCase):
    PAGE = "“Is it far?” asked Nita.\n\n“Two miles.”\n\n“Then we walk.”\n\n“No.”\n\n“Come on,” said Olaf.\n"
    SPOKEN = ["NITA", "OLAF", "OLAF", "NITA", "OLAF"]
    ROSTER = ("NITA", "OLAF", "PETER")

    def judge(self, answer, roster=ROSTER, page=PAGE, spoken=None):
        record, found, indexes = self.build(page, spoken or self.SPOKEN)
        before = list(found["speakers"])
        piece, = slips.build_slices(record, found)
        after = slips.get_checked_speakers(record, found, piece, answer, roster)
        self.assertEqual(before, found["speakers"])
        return after is not found, [after["speakers"][index] for index in indexes]

    def test_an_answer_that_fits_the_page_is_used(self):
        self.assertEqual((True, ["NITA", "OLAF", "PETER", "NITA", "OLAF"]), self.judge(["OLAF", "PETER", "NITA"]))

    def test_an_answer_that_fits_no_better_is_refused(self):
        for name, answer in {"one voice for everybody": ["OLAF", "OLAF", "OLAF"], "the old speakers": ["OLAF", "OLAF", "NITA"],
                             "the collision moved": ["NITA", "OLAF", "NITA"]}.items():
            with self.subTest(name):
                self.assertEqual((False, self.SPOKEN), self.judge(answer))

    def test_a_missing_or_invented_name_never_replaces_a_speaker(self):
        for name in ("UNKNOWN", "NARRATOR", "SYSTEM", "", "SOMEBODY NEW"):
            with self.subTest(name):
                self.assertEqual((False, self.SPOKEN), self.judge(["OLAF", name, "NITA"]))
                self.assertEqual((False, self.SPOKEN), self.judge(["OLAF", name, "NITA"], roster=("NITA", "OLAF", "UNKNOWN",
                                                                                                  "NARRATOR", "SYSTEM", "")))
        self.assertEqual((True, ["NITA", "OLAF", "PETER", "NITA", "OLAF"]), self.judge(["UNKNOWN", "PETER", "UNKNOWN"]))

    def test_a_contradiction_that_only_moves_outside_the_slice_still_counts(self):
        # Line 5 is outside the slice (3-speaker prose stops at REACH = 2). Giving line 4 its speaker moves the collision there.
        page = "\n\n".join(f"“Line {n}.”" for n in range(8)) + "\n"
        spoken = ["NITA", "OLAF", "OLAF", "PETER", "OLAF", "NITA", "PETER", "NITA"]
        record, found, indexes = self.build(page, spoken)
        piece, = slips.build_slices(record, found)
        self.assertEqual(indexes[:5], piece["targets"])
        after = slips.get_checked_speakers(record, found, piece, ["NITA", "OLAF", "NITA", "PETER", "NITA"], self.ROSTER)
        self.assertIs(found, after)

        # The same on the other side: line 2 is before the slice of lines 3 to 7.
        spoken = ["NITA", "PETER", "NITA", "OLAF", "PETER", "OLAF", "OLAF", "NITA"]
        record, found, indexes = self.build(page, spoken)
        piece, = slips.build_slices(record, found)
        self.assertEqual(indexes[3:], piece["targets"])
        after = slips.get_checked_speakers(record, found, piece, ["NITA", "PETER", "NITA", "OLAF", "NITA"], self.ROSTER)
        self.assertIs(found, after)

    def test_the_judge_counts_one_paragraph_to_each_side(self):
        record, found, indexes = self.build("\n\n".join(f"“Line {n}.”" for n in range(7)) + "\n", ["NITA", "OLAF"] * 3 + ["NITA"])
        found = {**found, "cues": {index: {"tag"} for index in indexes}}
        for left, right, expected in ((3, 3, 3), (2, 4, 5), (0, 0, 2), (6, 6, 2), (0, 6, 7)):
            with self.subTest(left=left, right=right):
                self.assertEqual(expected, slips.count_contradictions(record, found, {"chain": 0, "left": left, "right": right}))

    def test_the_judge_knows_the_other_names_and_the_teller(self):
        """Without them these tags name nobody, and two wrong names would look like a page without a contradiction."""
        for tag, who, options in (("said Nita", "ILSE", {"alias_groups": (("ILSE", "NITA"),)}),
                                  ("I said", "ILSE", {"narrator": "ILSE"})):
            page = f"“One,” {tag}.\n\n“Two,” {tag}.\n\nA pause.\n\n“Three.”\n"
            entries = get_page_entries(page)
            with self.subTest(tag):
                plan = slips.build_recheck_plan(entries, get_speakers(entries, [who] * 3), page, **options)
                self.assertEqual(1, len(plan["slices"]))
                for given, taken in ((options, 0), ({}, 1)):
                    self.assertEqual(taken, slips.get_rechecked_speakers(
                        plan, [["OLAF", "PETER"]], (who, "OLAF", "PETER"), **given)[1])

    def test_the_plan_knows_them_after_a_repair_too(self):
        for tag, options in (("said Nita", {"alias_groups": (("ILSE", "NITA"),)}), ("I said", {"narrator": "ILSE"})):
            page = f"“It is far,” said Olaf, “and it is cold.”\n\nA pause.\n\n“Yes,” {tag}.\n\nA pause.\n\n“No.”\n"
            entries = get_page_entries(page)
            with self.subTest(tag):
                plan = slips.build_recheck_plan(entries, get_speakers(entries, ["OLAF", "PETER", "PETER", "ILSE"]), page, **options)
                self.assertEqual({2: "OLAF"}, plan["repairs"])
                self.assertEqual([["Yes,"]], [[entries[index]["text"] for index in piece["targets"]] for piece in plan["slices"]])

    def test_answers_are_judged_in_page_order_and_a_gap_changes_nothing(self):
        gap = "\nNobody spoke for a while.\n\n"
        page = "“A.”\n\n“B.”\n" + gap + "“C.”\n\n“D.”\n" + gap + "“E.”\n\n“F.”\n"
        entries = get_page_entries(page)
        plan = slips.build_recheck_plan(entries, get_speakers(entries, ["NITA"] * 6), page)
        self.assertEqual(3, len(plan["slices"]))
        speakers, taken = slips.get_rechecked_speakers(plan, [["NITA", "OLAF"], None, ["PETER", "NITA"]], self.ROSTER)
        self.assertEqual(2, taken)
        self.assertEqual(["NITA", "OLAF", "NITA", "NITA", "PETER", "NITA"],
                         [who for who, entry in zip(speakers, entries, strict=True) if entry["type"] == "SPOKEN"])

    def test_the_plan_starts_from_the_repaired_speakers(self):
        page = "“It is far,” said Nita, “and it is cold.”\n\n“Is it?”\n"
        entries = get_page_entries(page)
        plan = slips.build_recheck_plan(entries, get_speakers(entries, ["OLAF", "NITA", "OLAF"]), page)
        self.assertEqual({0: "NITA"}, plan["repairs"])
        self.assertEqual([], plan["slices"])
        self.assertEqual(["NITA", "NARRATOR", "NITA", "OLAF"], plan["found"]["speakers"])

    def test_an_empty_or_silent_book_has_nothing_to_ask(self):
        for entries, source in (([], ""), ([{"type": "NARRATOR", "text": "It rained."}], "It rained.")):
            plan = slips.build_recheck_plan(entries, ["NARRATOR"] * len(entries), source)
            self.assertEqual(({}, []), (plan["repairs"], plan["slices"]))
            self.assertEqual((["NARRATOR"] * len(entries), 0), slips.get_rechecked_speakers(plan, [], ()))


class SavedRecordTests(unittest.TestCase):
    ROW = {"text": "Yes.", "speaker": "NITA", "speaker_gender": "female", "speaker_age_group": "adult",
           "speaker_ageless": False, "attribution_confidence": 1.0, "html_choice": {"kind": "x"}}

    def test_a_new_speaker_does_not_keep_what_described_the_old_one(self):
        named = [self.ROW, {"text": "No.", "speaker": "OLAF", "speaker_gender": "male"}]
        before = copy.deepcopy(named)
        rows, changed = slips.get_rows_with_speakers(named, ["PETER", "OLAF"])
        self.assertEqual(before, named)
        self.assertEqual({"text": "Yes.", "speaker": "PETER", "html_choice": {"kind": "x"}}, rows[0])
        self.assertIs(named[1], rows[1])
        self.assertEqual({0: self.ROW}, changed)
        self.assertEqual(named, slips.get_restored_rows(rows, changed))

    def test_a_row_is_put_back_only_where_it_belongs(self):
        changed = {0: self.ROW, 1: self.ROW, 9: self.ROW}
        rows = [{"text": "Other.", "speaker": "PETER"}, None]
        self.assertEqual(rows, slips.get_restored_rows(rows, changed))

    def test_a_delivery_note_goes_when_its_line_gets_another_speaker(self):
        before = [{"speaker": "OLAF"}, {"speaker": "OLAF"}, {"speaker": "NITA"}, {"speaker": "OLAF"}]
        after = [{"speaker": "NITA"}, {"speaker": "OLAF"}, {"speaker": "NITA"}, {"speaker": "NITA"}]
        # Step 3 may itself have turned a line into narration; that note belongs to an unchanged row and stays.
        notes = [{"speaker": "OLAF"}, {"speaker": "NARRATOR"}, None]
        self.assertEqual([None, notes[1], None], slips.get_matching_annotations(notes, before, after))

    def test_a_saved_record_comes_back_and_a_damaged_one_costs_only_its_requests(self):
        answers = {"a": ["NITA"], "b": None}
        record = json.loads(json.dumps(slips.build_saved_record(answers, {3: self.ROW}, {5, 4})))
        self.assertEqual({"answers": answers, "changed": {3: self.ROW}, "by_hand": {4, 5}},
                         slips.get_saved_record(record))
        for damaged in (None, [], "x", {}, {"answers": [], "changed": 3, "by_hand": 7},
                        {"answers": {"a": "NITA", "b": [1]}, "changed": {"x": self.ROW, "1": {}, "2": 5},
                         "by_hand": ["1", True, None, [2]]}):
            with self.subTest(damaged=damaged):
                self.assertEqual({"answers": {}, "changed": {}, "by_hand": set()}, slips.get_saved_record(damaged))

    def test_an_entry_answered_by_hand_joins_the_record(self):
        record = slips.build_saved_record({"a": ["NITA"]}, {3: self.ROW}, [9])
        before = copy.deepcopy(record)
        # The speakers of that moment are the new starting point, so no Step 2 row waits to come back.
        self.assertEqual({"answers": {"a": ["NITA"]}, "changed": {}, "by_hand": [2, 4, 9]},
                         slips.get_record_with_hand_rows(record, [4, 2]))
        self.assertEqual(record, slips.get_record_with_hand_rows(record, [9]))
        self.assertEqual(before, record)
        self.assertEqual({"answers": {}, "changed": {}, "by_hand": [4]}, slips.get_record_with_hand_rows(None, [4]))

    def test_a_plan_that_may_not_ask_still_repairs(self):
        page = "“It is far,” said Nita, “and it is cold.”\n\n“Is it?”\n\n“It is.”\n"
        entries = get_page_entries(page)
        speakers = get_speakers(entries, ["OLAF", "NITA", "OLAF", "OLAF"])
        for asks in (True, False):
            plan = slips.build_recheck_plan(entries, speakers, page, asks=asks)
            with self.subTest(asks=asks):
                self.assertEqual({0: "NITA"}, plan["repairs"])
                self.assertEqual(asks, bool(plan["slices"]))

    def test_the_answer_key_changes_with_the_lines_and_with_every_word_of_the_request(self):
        keys = {slips.get_answer_key(*parts) for parts in (
            ([1, 2], ("system", "user")), ([1, 3], ("system", "user")), ([1, 2], ("system.", "user")),
            ([1, 2], ("system", "user.")), ([1, 2], ("systemu", "ser")))}
        self.assertEqual(5, len(keys))


if __name__ == "__main__":
    unittest.main()
