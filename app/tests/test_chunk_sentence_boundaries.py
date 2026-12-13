"""Chunks split between sentences, never at a comma or an abbreviation (#2465)."""

import unittest
from unittest.mock import patch

import qwen_align
from project import (MAX_CHUNK_CHARS, MIN_SENTENCE_CHUNK_CHARS, SENTENCE_CUT_LOOKAHEAD,
                     get_legacy_chunk_cut, get_sentence_chunk_cut, group_into_chunks)


def chunk_texts(text, max_chars, **kwargs):
    return [chunk["text"] for chunk in group_into_chunks(
        [{"speaker": "NARRATOR", "text": text, "instruct": ""}],
        max_chars=max_chars, **kwargs)]


LONG_SENTENCE = ("The long road went on past the hills and the river " * 25
                 + "at last.")


def junction_rows(rights):
    """Every company suffix before every "And" form, plain and after a stop."""
    for suffix in ("Co.", "Inc.", "Ltd.", "Corp.", "co.", "CORP."):
        for stop, opening in (("", ""), ("!", ""), ("?", ""), ("?!", ""),
                              ("”", "“"), ("?”", "“")):
            for joiner in ("And", "and", "&", "AND"):
                for right in rights:
                    yield f"They hired {opening}Vale {suffix}{stop}", right.format(joiner)


def place_at_tts_cap(left, right, mode):
    """Return (prior, source) where ``left`` ends at 479 under the 500 cap.

    ``stop`` puts an earlier sentence end at ``len(prior)``; ``nostop`` leaves
    no sentence end before ``left``.
    """
    if mode == "stop":
        prior = "We checked the forms. " * 18
        prior += "3" * (480 - len(prior + left + " ") - 2) + ". "
    else:
        size = 477 - len(left)
        prior = ("Then we counted, " + "we checked the forms, " * 30)[:size].rstrip(", ")
        prior += "y" * (size - len(prior)) + "; "
    assert len(prior + left + " ") == 480
    return prior, prior + left + " " + right + " The auditors met the following morning."


class SentenceChunkBoundaryTests(unittest.TestCase):
    def test_last_sentence_boundary_is_used_instead_of_the_last_space(self):
        text = ("The rain fell hard against the window while the old house "
                "settled. Mara counted every drop on the glass and waited for "
                "the storm to pass. Then she left.")
        self.assertEqual([
            "The rain fell hard against the window while the old house settled.",
            "Mara counted every drop on the glass and waited for the storm to pass.",
            "Then she left.",
        ], [chunk.strip() for chunk in chunk_texts(text, 80)])

    def test_abbreviation_period_is_not_a_sentence_end(self):
        for title in ('Mr.', 'Mrs.', 'Ms.', 'Dr.'):
            with self.subTest(title=title):
                self.assertEqual([
                    f"{title} Vale waited by the gate.",
                    "The rain kept falling.",
                ], [chunk.strip() for chunk in chunk_texts(
                    f"{title} Vale waited by the gate. The rain kept falling.",
                    35)])

    def test_commas_semicolons_and_colons_are_not_boundaries(self):
        chunks = chunk_texts(
            "She waited, listening; the house was quiet: no one moved. "
            "Then she left.", 60)
        self.assertEqual([
            "She waited, listening; the house was quiet: no one moved.",
            "Then she left.",
        ], [chunk.strip() for chunk in chunks])

    def test_question_and_exclamation_marks_end_sentences(self):
        self.assertEqual([
            "Who goes there?",
            "Nobody answered!",
            "The door closed.",
        ], [text.strip() for text in chunk_texts(
            "Who goes there? Nobody answered! The door closed.", 20)])

    def test_a_single_overlong_sentence_still_uses_the_bounded_fallback(self):
        # The issue prefers sentence boundaries, but a single sentence longer
        # than the TTS budget cannot be left unbounded. The fallback stays at
        # a word edge and never exceeds the limit.
        text = "word " * 30 + "end."
        chunks = chunk_texts(text, 40)
        self.assertTrue(len(chunks) > 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 40)
        self.assertEqual(" ".join(text.split()),
                         " ".join(" ".join(chunks).split()))

    def test_cut_includes_the_separator_after_the_current_sentence(self):
        # M4: dropping the separator scan returns 4 here, not 5.
        self.assertEqual(5, get_sentence_chunk_cut("One. Two three four.", 10))
        self.assertEqual(6, get_sentence_chunk_cut("One.  Two three four.", 10))
        self.assertEqual(5, get_sentence_chunk_cut("One.\nTwo three four.", 10))
        self.assertIsNone(get_sentence_chunk_cut("One two three", 10))

    def test_sentence_end_before_the_cap_is_usable_when_its_spaces_cross_it(self):
        # M5: without the cap the separator run would return 24 (> limit).
        text = "One." + " " * 20 + "Two words here."
        cut = get_sentence_chunk_cut(text, 10)
        self.assertEqual(10, cut)
        self.assertLessEqual(cut, 10)

    def test_tiny_leading_sentence_uses_the_bounded_fallback(self):
        # The review's five-character reproduction: "Yes. " alone is a new TTS
        # shape main never produced. Because the following sentence is itself
        # over the budget, the bounded fallback wins and the result matches
        # main's [495, 498, 295].
        text = "Yes. " + LONG_SENTENCE
        chunks = chunk_texts(text, 500)
        self.assertEqual([495, 498, 295], [len(chunk) for chunk in chunks])
        self.assertTrue(chunks[0].startswith("Yes. The long road"))
        self.assertGreaterEqual(min(len(chunk) for chunk in chunks),
                                MIN_SENTENCE_CHUNK_CHARS)

    def test_short_whole_sentence_is_kept_when_the_next_sentence_fits(self):
        text = ("Yes. The second sentence fits here. " + LONG_SENTENCE)
        chunks = chunk_texts(text, 200)
        self.assertEqual("Yes. The second sentence fits here. ", chunks[0])
        self.assertTrue(chunks[1].startswith("The long road"))

    def test_short_sentence_without_space_is_kept_when_next_sentence_fits(self):
        chunks = chunk_texts("Yes。The next sentence fits. " + LONG_SENTENCE, 24)
        self.assertEqual(["Yes。", "The next sentence fits. "], chunks[:2])

    def test_hard_caps_hold_for_sentence_and_fallback_cuts(self):
        for limit in (8, 20, 60, 200):
            with self.subTest(limit=limit):
                chunks = chunk_texts(
                    "Yes. " + LONG_SENTENCE + " No. " + LONG_SENTENCE, limit)
                self.assertTrue(chunks)
                self.assertLessEqual(max(len(chunk) for chunk in chunks), limit)

    def test_ambiguous_no_and_etc_end_a_sentence_before_a_confident_start(self):
        self.assertEqual([(0, 11), (11, 29)], qwen_align.split_sentences(
            "He said no. The road went on.", accept_ambiguous_starts=True))
        self.assertEqual([(0, 29)], qwen_align.split_sentences(
            "He said no. The road went on."))
        self.assertEqual([(0, 41), (41, 59)], qwen_align.split_sentences(
            "He packed the ropes, maps, and food, etc. The road went on.",
            accept_ambiguous_starts=True))
        no_text = "He said no. " + LONG_SENTENCE
        no_chunks = chunk_texts(no_text, 200)
        self.assertEqual("He said no. ", no_chunks[0])
        self.assertTrue(no_chunks[1].startswith("The long road"))
        etc_text = "He packed the ropes, maps, and food, etc. " + LONG_SENTENCE
        etc_chunks = chunk_texts(etc_text, 200)
        self.assertEqual("He packed the ropes, maps, and food, etc. ", etc_chunks[0])

    def test_ambiguous_starts_keep_names_numbers_decimals_and_acronyms_together(self):
        cases = {
            "St. John waited. He left.": 16,
            "No. 3 was empty. The road went on.": 16,
            "It cost 3.50 euros. Cheap.": 19,
            "The U.S. Army marched. He left.": 22,
        }
        for text, first_end in cases.items():
            with self.subTest(text=text):
                self.assertEqual(first_end,
                                 qwen_align.split_sentences(
                                     text, accept_ambiguous_starts=True)[0][1])
        # An honorific followed by a word that happens to be a sentence opener
        # is still an honorific: only no./etc. are promoted.
        for text, first_end in (("Mr. Then arrived. He left.", 17),
                                ("Dr. Vale waited. He left.", 16)):
            with self.subTest(text=text):
                self.assertEqual(first_end, qwen_align.split_sentences(
                    text, accept_ambiguous_starts=True)[0][1])
        # A lowercase opener is not high-confidence and stays in one sentence.
        self.assertEqual([(0, 29)], qwen_align.split_sentences(
            "He said no. the road went on.", accept_ambiguous_starts=True))
        # A dotted acronym with a confident starter still ends its sentence.
        self.assertEqual([(0, 8), (8, 22)], qwen_align.split_sentences(
            "The U.S. He was there.", accept_ambiguous_starts=True))

    def test_terminal_clock_and_company_abbreviations_split_at_exact_offsets(self):
        cases = {
            "She left at 5 p.m. The door closed.": [(0, 18), (18, 35)],
            "They hired Vale Co. The door closed.": [(0, 19), (19, 36)],
            "They hired Vale Inc. The door closed.": [(0, 20), (20, 37)],
            "We met at 9 a.m. The room was cold.": [(0, 16), (16, 35)],
            "Vale Ltd. The door closed.": [(0, 9), (9, 26)],
            "Vale Corp. The door closed.": [(0, 10), (10, 27)],
            "Vale Co. Ltd. The door closed.": [(0, 13), (13, 30)],
        }
        for text, ranges in cases.items():
            with self.subTest(text=text):
                self.assertEqual(ranges, qwen_align.split_sentences(
                    text, accept_ambiguous_starts=True))

    def test_terminal_abbreviations_leave_the_aligner_default_unchanged(self):
        for text in (
                "She left at 5 p.m. The door closed.",
                "They hired Vale Co. The door closed.",
                "They hired Vale Inc. The door closed."):
            with self.subTest(text=text):
                self.assertEqual([(0, len(text))], qwen_align.split_sentences(text))
                self.assertEqual([(0, len(text))], qwen_align.split_sentences(
                    text, accept_ambiguous_starts=True,
                    accept_terminal_abbreviations=False))

    def test_inline_clock_and_company_abbreviations_stay_together(self):
        # Inline abbreviations continue into a lowercase complement or another
        # name token. Only a high-confidence sentence starter plus (for a clock
        # mark) a preceding numeral may promote them.
        for text in (
                "The 5 p.m. train was late.",
                "Vale Co. supplies parts to the plant.",
                "Vale Inc. announced its results.",
                "Vale Co. Ltd. announced its results.",
                "She left at five p.m. The door closed.",
                "It was p.m. The door closed.",
                "Co. The door closed.",
                "Inc. The door closed."):
            with self.subTest(text=text):
                self.assertEqual([(0, len(text))], qwen_align.split_sentences(
                    text, accept_ambiguous_starts=True))
                self.assertIsNone(get_sentence_chunk_cut(text, len(text) - 1))

    def test_terminal_abbreviation_rule_keeps_titles_numbers_and_acronyms_protected(self):
        cases = {
            "Mr. Vale waited. The rain fell.": 16,
            "St. John waited. The rain fell.": 16,
            "No. 3 was empty. The road went on.": 16,
            "It cost 3.50 euros. Cheap.": 19,
            "The U.S. Army marched. He left.": 22,
        }
        for text, first_end in cases.items():
            with self.subTest(text=text):
                self.assertEqual(first_end, qwen_align.split_sentences(
                    text, accept_ambiguous_starts=True)[0][1])

    def test_chunk_budget_at_terminal_abbreviation_uses_the_sentence_cut(self):
        cases = {
            "She left at 5 p.m. The door closed.": (
                18, [17, 18, 19],
                ["She left at 5 p.m.", "The door closed."],
                ["She left at 5 ", "p.m. The door ", "closed."]),
            "They hired Vale Co. The door closed.": (
                19, [18, 19, 20],
                ["They hired Vale Co.", "The door closed."],
                ["They hired Vale ", "Co. The door ", "closed."]),
            "They hired Vale Inc. The door closed.": (
                20, [19, 20, 21],
                ["They hired Vale Inc.", "The door closed."],
                ["They hired Vale ", "Inc. The door ", "closed."]),
        }
        for text, (boundary, adjacent, chunks, below) in cases.items():
            with self.subTest(text=text):
                self.assertIsNone(get_sentence_chunk_cut(text, boundary - 1))
                self.assertEqual(boundary, get_sentence_chunk_cut(text, boundary))
                self.assertEqual(boundary + 1,
                                 get_sentence_chunk_cut(text, boundary + 1))
                self.assertEqual(chunks, [chunk.strip() for chunk in
                                          chunk_texts(text, boundary)])
                # One character below the boundary keeps the old word cut.
                # A suffix left at the start of the continuation must not
                # become a tiny chunk of its own.
                self.assertEqual(below, chunk_texts(text, boundary - 1))
                for limit in adjacent:
                    with self.subTest(limit=limit):
                        pieces = chunk_texts(text, limit)
                        self.assertLessEqual(max(map(len, pieces)), limit)
                        self.assertEqual(" ".join(text.split()),
                                         " ".join(" ".join(pieces).split()))

    def test_pre_2495_profile_reproduces_the_old_word_cut(self):
        # A chunks.json saved after #2465, before #2495, cut at the last space
        # instead of the missed abbreviation boundary. The historical profile
        # must reproduce those exact pieces at and around the boundary.
        cases = {
            "She left at 5 p.m. The door closed.": {
                18: ["She left at 5 ", "p.m. The door ", "closed."],
            },
            "They hired Vale Co. The door closed.": {
                19: ["They hired Vale ", "Co. The door ", "closed."],
            },
            "They hired Vale Inc. The door closed.": {
                20: ["They hired Vale ", "Inc. The door ", "closed."],
            },
        }
        for text, expected_by_limit in cases.items():
            for limit, expected in expected_by_limit.items():
                with self.subTest(text=text, limit=limit):
                    self.assertEqual(expected, chunk_texts(
                        text, limit, terminal_abbreviations=False))
                    self.assertNotEqual(expected, chunk_texts(text, limit))

    def test_company_suffix_before_and_keeps_the_company_name_together(self):
        # #2546: "And" opens sentences, but after a company suffix it usually
        # continues the name. Main cut after "Vale Co." although the budget
        # had room for "Vale Co. And Sons".
        for suffix in ("Co.", "Inc.", "Ltd.", "Corp."):
            text = f"They hired Vale {suffix} And Sons for a job. Then the door closed."
            name_end = text.index(" job.") + len(" job.")
            limit = name_end - 4
            with self.subTest(suffix=suffix):
                self.assertEqual([(0, name_end), (name_end, len(text))],
                                 qwen_align.split_sentences(
                                     text, accept_ambiguous_starts=True))
                self.assertIsNone(get_sentence_chunk_cut(text, limit))
                self.assertEqual([text[:limit], text[limit:]],
                                 chunk_texts(text, limit))
        self.assertEqual(["They hired Vale Co. And Sons for a ",
                          "job. Then the door closed."], chunk_texts(
            "They hired Vale Co. And Sons for a job. Then the door closed.", 35))
        # A real sentence after the suffix still ends it at the same budget.
        self.assertEqual(20, get_sentence_chunk_cut(
            "They hired Vale Co. The door closed.", 35))
        self.assertEqual(["They hired Vale Co. ", "The door closed."], chunk_texts(
            "They hired Vale Co. The door closed.", 35))
        # A clause after "Co. And" is not split off either (see below).
        for clause in ("And then the door closed.", "And we left immediately."):
            self.assertIsNone(get_sentence_chunk_cut("They hired Vale Co. " + clause, 30))
        self.assertIsNone(get_sentence_chunk_cut("They hired Vale Co. And Partners today.", 31))
        # The other ambiguous and terminal abbreviations keep "And".
        for text, first_end in (("He said no. And then left.", 11),
                                ("She left at 5 p.m. And then rain.", 18)):
            with self.subTest(text=text):
                self.assertEqual(first_end, qwen_align.split_sentences(
                    text, accept_ambiguous_starts=True)[0][1])

    def test_company_suffix_before_and_is_never_a_sentence_cut(self):
        # #2546: whether the words after "Co. And" start a new clause or
        # finish the company name is not decided. The junction never ends a
        # sentence, for any suffix, for "And", "and" or "&", and after an
        # explicit stop. A real sentence end there ends its chunk early; that
        # is the cost.
        self.assertEqual(500, MAX_CHUNK_CHARS)
        rights = ("{} Sons supplied copper wire by the crate.",
                  "{} then we left before anyone noticed.")
        for left, right in junction_rows(rights):
            for mode in ("stop", "nostop"):
                prior, source = place_at_tts_cap(left, right, mode)
                with self.subTest(left=left, right=right, mode=mode):
                    self.assertNotIn(len(prior + left), [end for _start, end in qwen_align.split_sentences(
                        source, accept_ambiguous_starts=True)])
                    if mode == "stop":
                        # The previous sentence end in the window takes the cut.
                        self.assertEqual(len(prior), get_sentence_chunk_cut(source, 500))
                        cut = len(prior)
                    else:
                        # No sentence end in the window: the bounded word cut.
                        self.assertIsNone(get_sentence_chunk_cut(source, 500))
                        cut = source.rindex(" ", 0, 500) + 1
                    # TTS text reads "&" as "and"; the cut is on the source.
                    self.assertEqual([source[:cut].replace("&", "and"), source[cut:].replace("&", "and")],
                                     chunk_texts(source, 500))

    def test_bounded_word_cut_can_still_land_at_the_company_and_junction(self):
        # The rule above governs sentence ends only. With no sentence end in
        # the window and "And" crossing the cap, the last space before the cap
        # is the junction itself, as on main.
        text = "we checked the forms, " * 21 + "x" * 14 + " They hired Vale Co. And Sons left."
        junction = text.index("And")
        self.assertEqual(497, junction)
        self.assertIsNone(get_sentence_chunk_cut(text, 500))
        self.assertEqual([text[:junction], text[junction:]], chunk_texts(text, 500))

    def test_neighbours_of_the_company_and_junction_still_cut(self):
        text = "They hired Vale Co.! Tom and I left."
        self.assertEqual([20, len(text)], [end for _, end in qwen_align.split_sentences(
            text, accept_ambiguous_starts=True)])
        # Paired controls for the rule above, in the same two layouts: another
        # word before "And", another word after the suffix, or a name that
        # only starts with "And". The refusal reads only the word directly
        # after the suffix, and only "and" or "&" (#2658): a later "and", an
        # "Or", or an opening quote after an explicit stop still cut. The
        # stop and the quote both end the name, as after "Ward!".
        for left, right in (
                ("They hired Vale Ward.", "And then we left before anyone noticed."),
                ("They hired Vale Ward!", "And then we left before anyone noticed."),
                ("They hired the Co-op.", "And then we left before anyone noticed."),
                ("She left at 5 p.m.", "And then we left before anyone noticed."),
                ("He said no.", "And then we left before anyone noticed."),
                ("They hired Vale Co.", "The door closed before anyone noticed."),
                ("They hired Vale Inc.!", "The door closed before anyone noticed."),
                ("They hired Vale Ltd.", "Then we left before anyone noticed."),
                ("They hired Vale Co.!", "Andrea left before anyone noticed."),
                ("They hired Vale Corp.?", "Anders left before anyone noticed."),
                ("They hired Vale Co.", "Then the clerk and the crew left before dawn."),
                ("They hired Vale Co.!", "Tom and I left before anyone noticed."),
                ("They hired Vale Co.!", "Or else we left before anyone noticed."),
                ("They hired Vale Co.!", "“And Sons left,” he said before anyone noticed."),
                ("They hired Vale Ward!", "“And Sons left,” he said before anyone noticed.")):
            for mode in ("stop", "nostop"):
                prior, source = place_at_tts_cap(left, right, mode)
                with self.subTest(left=left, right=right, mode=mode):
                    self.assertEqual(480, get_sentence_chunk_cut(source, 500))
                    self.assertEqual([source[:480], source[480:]], chunk_texts(source, 500))

    def test_company_suffix_after_an_opening_mark_is_not_promoted(self):
        # #2546: an opening quote or bracket is not the name a suffix follows.
        for text in ("“Co. The door closed.”", "(Co. The door closed.)",
                     "‘Inc. The door closed.’", '"Ltd. The door closed."',
                     "'Corp. The door closed.'", "[Co. The door closed.]",
                     "«Co. The door closed.»", "“ Co. The door closed.”",
                     "He said “Co. The door closed.”",
                     "She wrote (Inc. The door closed.)"):
            with self.subTest(text=text):
                self.assertEqual([(0, len(text))], qwen_align.split_sentences(
                    text, accept_ambiguous_starts=True))
        # Paired controls: a name inside the mark, or punctuation that is not
        # an opening mark, still lets the suffix end its sentence.
        for text, first_end in (("“Vale Co. The door closed.”", 9),
                                ("(Vale Co. The door closed.)", 9),
                                ("Acme, Inc. The door closed.", 10),
                                ("Vale & Co. The door closed.", 10),
                                ("Vale Co. Ltd. The door closed.", 13)):
            with self.subTest(text=text):
                self.assertEqual(first_end, qwen_align.split_sentences(
                    text, accept_ambiguous_starts=True)[0][1])

    def test_explicit_stop_after_company_abbreviation_at_the_default_tts_budget(self):
        for label, stop, following in (
                ("At daybreak, they hired Vale Co.", "!", "The clerk stocked the other brands."),
                ("At daybreak, they hired Vale Co.", "?", "May refused to answer the question."),
                ("【Co.", "?", "The clerk rejected that abbreviation.】"),
                ('"Ltd.', '?!"', "Nobody recognized the abbreviation on the label."),
                ("(Inc.", "!)", "someone had corrected the spelling in the ledger.")):
            left = "clerk " * 77 + label + stop + " "
            text = left + following + " The council reconvened the following morning."
            with self.subTest(label=label, stop=stop):
                self.assertEqual(len(left), get_sentence_chunk_cut(text, 500))
                self.assertEqual([left, text[len(left):]], chunk_texts(text, 500))

    def test_closed_company_label_and_terminal_question_at_the_default_tts_budget(self):
        for opening, closing, stop in (("“", "”", "?"), ("(", ")", "?"), ("「", "」", "！？")):
            left = "count " * 75 + f"They printed {opening}Co.{stop}{closing} "
            for following, terminal in (
                    ("labels for the items in the archive.", False),
                    ("labels had already arrived from the archive.", True),
                    ("The labels had already arrived from the archive.", True)):
                text = left + following + " The council reconvened the following morning."
                with self.subTest(opening=opening, following=following):
                    cut = len(left) if terminal else text.rindex(" ", 0, 500) + 1
                    self.assertEqual(len(left) if terminal else None, get_sentence_chunk_cut(text, 500))
                    self.assertEqual([text[:cut], text[cut:]], chunk_texts(text, 500))

        # Here the material before the label ends in a determiner. The
        # predicate after the label belongs to the surrounding sentence.
        left = "count " * 75 + "They said the “Vale Co.?” "
        text = left + "labels had already arrived before noon. The council reconvened."
        cut = text.rindex(" ", 0, 500) + 1
        self.assertIsNone(get_sentence_chunk_cut(text, 500))
        self.assertEqual([text[:cut], text[cut:]], chunk_texts(text, 500))

    def test_open_bracket_and_enclosed_name_at_the_default_tts_budget(self):
        prefix = "clerk " * 75
        for opening, closing in (("[", "]"), ("【", "】"), ("《", "》"), ("〔", "〕")):
            for name in ("", "Vale "):
                left = prefix + opening + name + "Co. "
                text = left + "The clerk entered every parcel into the ledger before noon." + closing
                with self.subTest(opening=opening, name=name):
                    cut = len(left) if name else text.rindex(" ", 0, 500) + 1
                    self.assertEqual(len(left) if name else None,
                                     get_sentence_chunk_cut(text, 500))
                    self.assertEqual([text[:cut], text[cut:]], chunk_texts(text, 500))

    def test_quoted_company_suffix_at_a_chunk_start_is_not_a_tiny_chunk(self):
        # #2546: main sent "“Co. " to TTS as a chunk of its own. The quoted
        # and bracketed forms now take the same bounded cut as the bare one.
        bare = "Co. The door closed behind the old clerk. Then rain fell."
        self.assertEqual(["Co. The door closed behind the old ",
                          "clerk. Then rain fell."], chunk_texts(bare, 39))
        for opening, closing in (("“", "”"), ("(", ")")):
            text = (f"{opening}Co. The door closed behind the old clerk."
                    f"{closing} Then rain fell.")
            with self.subTest(opening=opening):
                self.assertEqual([f"{opening}Co. The door closed behind the old ",
                                  f"clerk.{closing} Then rain fell."],
                                 chunk_texts(text, 40))
                for limit in range(8, len(text) + 1):
                    # The sentence cut never lands after the bare suffix.
                    self.assertNotEqual(5, get_sentence_chunk_cut(text, limit))
                    pieces = chunk_texts(text, limit)
                    self.assertLessEqual(max(map(len, pieces)), limit)
                    self.assertEqual(text.split(), " ".join(pieces).split())

    def test_pre_2546_profile_reproduces_the_2543_company_cuts(self):
        # Pieces saved by main before #2546 (68bd895). The historical profile
        # reproduces them exactly; current grouping does not.
        cases = {
            ("They hired Vale Co. And Sons for a job. Then the door closed.", 35):
                ["They hired Vale Co. ", "And Sons for a job. ",
                 "Then the door closed."],
            ("“Co. The door closed behind the old clerk.” Then rain fell.", 40):
                ["“Co. ", "The door closed behind the old clerk.” ",
                 "Then rain fell."],
            ("(Co. The door closed behind the old clerk.) Then rain fell.", 40):
                ["(Co. ", "The door closed behind the old clerk.) ",
                 "Then rain fell."],
        }
        legacy = qwen_align.TTS_UNGUARDED_COMPANY_SUFFIXES
        for (text, limit), expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(expected, chunk_texts(
                    text, limit, terminal_abbreviations=legacy))
                self.assertNotEqual(expected, chunk_texts(text, limit))
        # Controls the #2546 guards do not touch are identical in both.
        for text, limit in (("They hired Vale Co. The door closed.", 35),
                            ("“Vale Co. The door closed behind the clerk.” Then rain.", 40),
                            ("She left at 5 p.m. The door closed.", 18)):
            with self.subTest(text=text):
                self.assertEqual(chunk_texts(text, limit), chunk_texts(
                    text, limit, terminal_abbreviations=legacy))

    def test_terminal_abbreviation_policy_rejects_unknown_values(self):
        for value in ("unguarded", "", None, 1, 0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    qwen_align.split_sentences(
                        "They hired Vale Co. The door closed.",
                        accept_ambiguous_starts=True,
                        accept_terminal_abbreviations=value)

    def test_boundary_scan_is_bounded_per_piece_not_the_whole_suffix(self):
        lengths = []

        def record(text, *args, **kwargs):
            lengths.append(len(text))
            return original(text, *args, **kwargs)

        original = qwen_align.split_sentences
        for text, limit in (
                (("Sentence number one is here. " * 4000)[:100000], 200),
                (("The road " * 30000)[:225000], 500)):
            with self.subTest(length=len(text), limit=limit):
                lengths.clear()
                with patch.object(qwen_align, "split_sentences", side_effect=record):
                    chunks = chunk_texts(text, limit)
                self.assertTrue(lengths)
                self.assertTrue(chunks)
                self.assertLessEqual(max(lengths), limit + SENTENCE_CUT_LOOKAHEAD)
                # A whole-suffix scan would reach 100k/225k on the first call.
                self.assertLessEqual(sum(lengths), 3 * len(text))

    def test_legacy_profile_reproduces_the_pre_sentence_cuts(self):
        # Main's stored layout for this synthetic paragraph. The legacy profile
        # is the ONE implementation of the old cut, and delivery retry/scope
        # partition use it to recognise chunks saved before #2465.
        text = ("The rain fell hard against the window while the old house settled "
                "and the wind pushed at every shutter. Mara counted the drops on the "
                "glass and waited for the storm to pass before she lit the lamp. "
                "Then she left the room without a word, and the door closed behind "
                "her. Outside the road turned to mud and the last cart of the day "
                "rolled slowly toward the village, its wheels throwing water. "
                "Nobody followed her that night, and the house stayed quiet until "
                "morning. " * 3)
        entries = [{"speaker": "NARRATOR", "text": text, "instruct": ""}]
        legacy = [chunk["text"] for chunk in group_into_chunks(
            entries, max_chars=500, sentence_cuts=False)]
        current = chunk_texts(text, 500)
        self.assertEqual([495, 499, 397], [len(chunk) for chunk in legacy])
        self.assertNotEqual([len(chunk) for chunk in legacy],
                            [len(chunk) for chunk in current])
        for chunk in legacy:
            self.assertLessEqual(len(chunk), 500)

    def test_legacy_cut_ignores_punctuation_past_the_cap(self):
        self.assertEqual(10, get_legacy_chunk_cut("abcdefghij.klmnop", 10))


if __name__ == "__main__":
    unittest.main()
