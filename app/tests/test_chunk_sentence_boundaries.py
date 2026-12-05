"""Chunks split between sentences, never at a comma or an abbreviation (#2465)."""

import unittest
from unittest.mock import patch

import qwen_align
from project import (MIN_SENTENCE_CHUNK_CHARS, SENTENCE_CUT_LOOKAHEAD,
                     get_legacy_chunk_cut, get_sentence_chunk_cut, group_into_chunks)


def chunk_texts(text, max_chars, **kwargs):
    return [chunk["text"] for chunk in group_into_chunks(
        [{"speaker": "NARRATOR", "text": text, "instruct": ""}],
        max_chars=max_chars, **kwargs)]


LONG_SENTENCE = ("The long road went on past the hills and the river " * 25
                 + "at last.")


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
        for clause in ("And then the door closed.", "And we left immediately."):
            self.assertEqual(["They hired Vale Co. ", clause],
                             chunk_texts("They hired Vale Co. " + clause, 30))
        self.assertIsNone(get_sentence_chunk_cut("They hired Vale Co. And Partners today.", 31))
        # The other ambiguous and terminal abbreviations keep "And".
        for text, first_end in (("He said no. And then left.", 11),
                                ("She left at 5 p.m. And then rain.", 18)):
            with self.subTest(text=text):
                self.assertEqual(first_end, qwen_align.split_sentences(
                    text, accept_ambiguous_starts=True)[0][1])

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

    def test_company_names_and_new_sentences_at_the_default_tts_budget(self):
        prefix = "count " * 75 + "They hired Vale Co. "
        for continuation, terminal in (
                ("And Sons to supply copper wire by the crate.", False),
                ("And Daughters to supply copper wire by the crate.", False),
                ("And Ives to supply copper wire by the crate.", False),
                ("And North Shore Logistics to deliver the next shipment.", False),
                ("And May supplied copper wire by the crate.", False),
                ("And the board signed the contract.", True),
                ("And when the bell rang, the board signed the contract.", True),
                ("And business resumed the following Monday.", True),
                ("And I signed the delivery note for the company.", True),
                ("And then the board signed the contract.", True),
                ("And we left before anyone noticed.", True)):
            text = prefix + continuation + " The council reconvened the following morning."
            with self.subTest(continuation=continuation):
                # All later sentence ends exceed the budget. The only
                # alternatives are the suffix or the last whole word that fits.
                cut = len(prefix) if terminal else text.rindex(" ", 0, 500) + 1
                self.assertEqual(len(prefix) if terminal else None,
                                 get_sentence_chunk_cut(text, 500))
                self.assertEqual([text[:cut], text[cut:]], chunk_texts(text, 500))

    def test_company_suffix_before_an_and_clause_at_the_default_tts_budget(self):
        hired = "count " * 75 + "At daybreak, they hired Vale"
        subject = "count " * 75 + "At daybreak, Vale"
        cases = (
            (hired, "And, as expected, the clerk refused to sign.", True),
            (hired, "And — when the bell rang — the clerk left.", True),
            (hired, "And Mira expressly refused to sign the contract.", True),
            (hired, "And NASA immediately withdrew its bid.", True),
            (hired, "And 400 workers walked out of the hall.", True),
            (hired, "And, after lunch, we met in the courtyard.", True),
            (hired, "And, in a separate deal, Northwind Ltd. for cash.", False),
            (hired, "And, in a separate deal, they bought Northwind Ltd.", True),
            (hired, "And — in a separate deal — Northwind Ltd. for cash.", False),
            (hired, "And — in a separate deal — they bought Northwind Ltd.", True),
            (hired, "And, after lunch, they reopen the northern branch.", True),
            (hired, "And, after lunch, the northern branch for cash.", False),
            (hired, "And, after lunch, the northern branch filed an appeal.", True),
            (hired, "And Mira has already filed the contract.", True),
            (subject, "And Mira has already filed the contract.", False),
            (hired, "And 400 workers have now arrived at the warehouse.", True),
            (subject, "And 400 workers have now arrived at the warehouse.", False),
            (hired, "And O’Neill quietly rejected the offer.", True),
            (subject, "And O’Neill quietly rejected the offer.", False),
            (hired, "And Anne-Marie will now file the contract.", True),
            (subject, "And Anne-Marie will now file the contract.", False),
            (hired, "And Leila quietly accepted the invitation.", True),
            (hired, "And 32 pilots returned to the hangar.", True),
            (hired, "And May signed the shipping contract.", False),
            (hired, "And Sons stocked the other brands.", False),
            (hired, "And Long Beach for the summer project.", False),
            (hired, "And 400 North for the summer project.", False),
            (subject, "And Sons promptly delivered the tools.", False),
            (subject, "And May quietly accepted the invitation.", False),
        )
        for prefix, following, terminal in cases:
            left = prefix + " Co. "
            text = left + following + " The council reconvened the following morning."
            with self.subTest(prefix=prefix[-22:], following=following):
                expected = len(left) if terminal else text.rindex(" ", 0, 500) + 1
                self.assertEqual(len(left) if terminal else None, get_sentence_chunk_cut(text, 500))
                self.assertEqual([text[:expected], text[expected:]], chunk_texts(text, 500))

    def test_company_subject_and_object_attachments_at_the_default_tts_budget(self):
        bought = "They bought Vale Co."
        after = "And, after lunch, "
        partners = "And Partners has hired six clerks to handle invoicing."
        for left, following, terminal in (
                (bought, after + "Mara hasn’t filed the appeal.", True),
                (bought, after + "Mara Chen has not filed the appeal.", True),
                (bought, after + "Mara Chen’s already signed the appeal.", True),
                (bought, after + "Mara Chen’s already signed appeal for cash.", False),
                (bought, after + "the clerk's already filed the appeal.", True),
                (bought, after + "the junior clerk's already filed appeal for cash.", False),
                (bought, after + "hundreds of workers walked out of the hall.", True),
                (bought, after + "dozens of local artworks painted by the guild.", False),
                (bought, after + "dozens of local workers painted the mural.", True),
                ("During the merger the newly formed Vale Co.", partners, False),
                ("During the merger the board newly formed Vale Co.", partners, True),
                ("They bought the newly formed Vale Co.", partners, True),
                ("At noon, newly formed Vale Co.", partners, False),
                ("They paid for newly formed Vale Co.", partners, True),
                ("The family formed Vale Co.", partners, True)):
            # Align the candidate cut in each pair while keeping the real 500 cap.
            repeats, extra = divmod(479 - len(left), 6)
            prefix = "count" + "x" * extra + " " + "count " * (repeats - 1) + left + " "
            text = prefix + following + " The council reconvened the following morning."
            with self.subTest(left=left, following=following):
                cut = len(prefix) if terminal else text.rindex(" ", 0, 500) + 1
                self.assertEqual(len(prefix) if terminal else None, get_sentence_chunk_cut(text, 500))
                self.assertEqual([text[:cut], text[cut:]], chunk_texts(text, 500))

    def test_company_boundary_distinguishes_reduced_relatives_from_finite_verbs(self):
        acquired = "They acquired Alder Co."
        after = "And, after lunch, the dock "
        signed = "And Mira has signed the contract."
        for left, following, terminal in (
                (acquired, after + "equipment stored by the harbor master.", False),
                (acquired, after + "workers stored the equipment by the gate.", True),
                (acquired, after + "equipment was stored by the harbor master.", True),
                (acquired, after + "equipment stored in the warehouse went missing.", True),
                (acquired, after + "workers went by the warehouse.", True),
                (acquired, after + "workers arrived at the factory.", True),
                (acquired, after + "equipment stored securely by the harbor master.", False),
                (acquired, after + "equipment stored by the newly appointed harbor master.", False),
                (acquired, after + "equipment stored by the newly appointed harbor master has vanished.", True),
                (acquired, "And 40 retired employees hired by the city for bridge work.", False),
                (acquired, "And 40 retired employees hired a lawyer for the bridge work.", True),
                (acquired, "And 40 retired employees hired by the city have filed an appeal.", True),
                (acquired, "And 40 employees hired by the city for bridge work.", False),
                (acquired, "And 40 retired employees hired by the city resigned.", True),
                ("The directors, after a lengthy consultation, finally approved Alder Co.", signed, True),
                ("The directors in town — after lunch — finally approved Alder Co.", signed, True),
                ("At the meeting, after lunch, newly formed Alder Co.", signed, False),
                ("At the meeting — after lunch — newly formed Alder Co.", signed, False),
                (acquired, "And May signed the shipping contract.", False)):
            repeats, extra = divmod(479 - len(left), 6)
            prefix = "count" + "x" * extra + " " + "count " * (repeats - 1) + left + " "
            text = prefix + following + " The council reconvened the following morning."
            with self.subTest(left=left, following=following):
                expected = len(prefix) if terminal else text.rindex(" ", 0, 500) + 1
                self.assertEqual(len(prefix) if terminal else None, get_sentence_chunk_cut(text, 500))
                self.assertEqual([text[:expected], text[expected:]], chunk_texts(text, 500))

    def test_company_boundary_with_a_place_or_time_adjunct(self):
        acquired = "They acquired Alder Co."
        next_clause = "And Vera has renewed the license."
        company = "And Partners has renewed the license."
        for left, following, terminal in (
                (acquired, "And, after lunch, the backup lamps flickered in the depot.", True),
                (acquired, "And, after lunch, the backup lamps installed in the depot.", False),
                (acquired, "And, after lunch, the backup lamps installed in the depot flickered in the rain.", True),
                (acquired, "And — after lunch — the backup engine sputtered near the bridge.", True),
                (acquired, "And — after lunch — the backup engine replaced near the bridge.", False),
                (acquired, "And, after lunch, some of the lamps glimmered during the meeting.", True),
                (acquired, "And, after lunch, some of the lamps replaced during the meeting.", False),
                (acquired, "And, after lunch, the brass bells chimed by the new sexton.", False),
                ("During early May, after lunch, newly licensed Alder Co.", company, False),
                ("Between May and June, despite delays, newly licensed Alder Co.", company, False),
                ("The board selected an agent, and after lunch, newly licensed Alder Co.", company, False),
                ("The board selected agents, and after lunch, newly licensed Alder Co.", company, False),
                ("The board selected Vera, and the trustees, after lunch, finally licensed Alder Co.", next_clause, True),
                ("In May the trustees, after lunch, finally licensed Alder Co.", next_clause, True),
                ("The newly elected trustees, after lunch, finally licensed Alder Co.", next_clause, True),
                ("My trustees in the city — despite delays — finally licensed Alder Co.", next_clause, True)):
            repeats, extra = divmod(479 - len(left), 6)
            prefix = "b" * extra + "brick " * repeats + left + " "
            text = prefix + following + " They continued the inspection through the evening."
            with self.subTest(left=left, following=following):
                expected = len(prefix) if terminal else text.rindex(" ", 0, 500) + 1
                self.assertEqual(len(prefix) if terminal else None, get_sentence_chunk_cut(text, 500))
                self.assertEqual([text[:expected], text[expected:]], chunk_texts(text, 500))

    def test_interrupted_subjects_and_paired_objects_at_the_tts_budget(self):
        next_clause = "And Vera has filed the report."
        label = "And Partners has filed the report."
        bells = "And, after the auction, the brass bells chimed during the rehearsal."
        instrument = "And — after the auction — the brass bells chimed with iron rods."
        cases = (
            ("Mara Quinn and Eli Morse, after lunch, finally registered Linden Co.", next_clause, True),
            ("The board and its advisers, after lunch, finally registered Linden Co.", next_clause, True),
            ("My brother and sister — after lunch — finally registered Linden Co.", next_clause, True),
            ("The committee’s advisers, after lunch, finally registered Linden Co.", next_clause, True),
            ("The directors’ legal advisers, after lunch, finally registered Linden Co.", next_clause, True),
            ("Yesterday the board, after lunch, finally registered Linden Co.", next_clause, True),
            ("During the morning Mara Quinn, after lunch, finally registered Linden Co.", next_clause, True),
            ("Between Mara and Eli, after lunch, newly registered Linden Co.", label, False),
            ("During the visit to Mara Quinn, after lunch, newly registered Linden Co.", label, False),
            ("After the chair met the advisers, after lunch, newly registered Linden Co.", label, False),
            ("The board summoned Mara and Eli, after lunch, newly registered Linden Co.", label, False),
            ("They sold both Linden Co.", instrument, False),
            ("The board owns both North Linden Co.", instrument, False),
            ("They sold both the newly formed Linden Co.", instrument, False),
            ("They sold both newly registered Linden Co.", instrument, False),
            ("Buy both Linden Co.", instrument, False),
            ("They had both newly registered Linden Co.", bells, True),
            ("The clerks both newly registered Linden Co.", bells, True),
            ("They sold Linden Co.", bells, True),
            ("They both sold Linden Co.", bells, True),
            ("They sold both sets to Linden Co.", bells, True),
            ("They sold both North and South Linden Co.", bells, True),
            # A subject pronoun cannot complete the pair, so it starts a clause.
            ("They sold both Linden Co.", "And, after the auction, we counted the bells.", True),
            ("They sold both Linden Co.", "And we counted the bells.", True),
            ("They sold both Linden Co.", "And the brass bells from the old chapel.", False),
            # A complex preposition is not a subject, alone or coordinated.
            ("Thanks to the clerks and the trustees, after lunch, newly registered Linden Co.", label, False),
            ("Instead of Mara Quinn, after lunch, newly registered Linden Co.", label, False),
            ("The vote closed, and thanks to the advisers, after lunch, newly registered Linden Co.",
             label, False),
            ("Mara Quinn of the board, after lunch, finally registered Linden Co.", next_clause, True),
            # A list after a fronted preposition stays its object.
            ("Near the chair, the secretary and the treasurer, after lunch, newly registered Linden Co.",
             label, False),
            ("Near the chair, the secretary, and the treasurer, after lunch, newly registered Linden Co.",
             label, False),
            ("The chair, the secretary and the treasurer, after lunch, finally registered Linden Co.",
             next_clause, True),
            ("Later, the chair and the secretary, after lunch, finally registered Linden Co.", next_clause, True),
            ("The vote closed, and the chair and the secretary, after lunch, finally registered Linden Co.",
             next_clause, True),
            # A clause after the fronted phrase cannot be part of its object.
            ("In June, the vote closed, and the chair and the secretary, after lunch, finally registered "
             "Linden Co.", next_clause, True),
            ("In June the vote closed, and the chair and the secretary, after lunch, finally registered "
             "Linden Co.", next_clause, True),
            # Kept: one subject after a fronted phrase is not read as a list.
            ("During the winter, the board, after lunch, finally registered Linden Co.", next_clause, True),
            ("In the hall, the board, after lunch, finally registered Linden Co.", next_clause, True),
            # Lowercase "both" before a coordinated proper-name subject.
            ("Later both Mara Quinn and Eli Morse, after lunch, finally registered Linden Co.", next_clause, True),
            # A clause opener after "both ... And" still starts a sentence.
            ("They sold both Linden Co.", "And then we counted the bells.", True),
            ("They sold both Linden Co.", "And so we counted the bells.", True),
            ("They sold both Linden Co.", "And there was nothing left to count.", True),
            ("They sold both Linden Co.", "And, after the auction, later they counted the bells.", True),
            ("They sold both Linden Co.", "And everything we owned.", False),
            # Possessive, "of" and present-tense paired objects.
            ("They sold both their Linden Co.", "And the brass bells from the old chapel.", False),
            ("They sold both Bank of Linden Co.", bells, False),
            ("They sold Bank of Linden Co.", bells, True),
            ("The trust owns both newly formed Linden Co.", "And the brass bells from the old chapel.", False),
            ("The old clerks both newly registered Linden Co.", bells, True),
            # The participle after "both" must not pass for the governor.
            ("They sold both newly registered Linden Co.", label, False),
            # Kept: an unlisted intransitive verb reads like a passive participle.
            ("They acquired Linden Co.", "And, after lunch, the emergency lamps winked through the mist.", False),
            ("They acquired Linden Co.", "And, after lunch, the emergency lamps flickered through the mist.",
             True),
            # Fronted prepositions anywhere before a list and multi-word complex prepositions.
            ("Later, near the chair, the secretary and the treasurer, after lunch, newly registered Linden Co.",
             label, False),
            ("The vote closed, and near the chair, the secretary and the treasurer, after lunch, newly "
             "registered Linden Co.", label, False),
            ("The vote closed, but thanks to the chair, the secretary and the treasurer, after lunch, newly "
             "registered Linden Co.", label, False),
            ("The vote closed, and right next to the chair, the secretary and the treasurer, after lunch, "
             "newly registered Linden Co.", label, False),
            ("Right next to the chair, the secretary and the treasurer, after lunch, newly registered "
             "Linden Co.", label, False),
            ("In front of the chair, the secretary and the treasurer, after lunch, newly registered Linden Co.",
             label, False),
            ("Right in front of the chair, the secretary and the treasurer, after lunch, newly registered "
             "Linden Co.", label, False),
            ("Yesterday right next to the chair, the secretary and the treasurer, after lunch, newly "
             "registered Linden Co.", label, False),
            ("Thanks to the chair, the secretary and the treasurer, after lunch, newly registered Linden Co.",
             label, False),
            ("The clerk of the court, the chair and the secretary, after lunch, finally registered Linden Co.",
             next_clause, True),
            ("Mara Quinn of the board, the chair and the secretary, after lunch, finally registered Linden Co.",
             next_clause, True),
            ("They went to the hall, and the chair and the secretary, after lunch, finally registered "
             "Linden Co.", next_clause, True),
            ("Vera spoke to the chair, and the secretary and the treasurer, after lunch, finally registered "
             "Linden Co.", next_clause, True),
            ("Senior clerks from the bank, the chair and the secretary, after lunch, finally registered "
             "Linden Co.", next_clause, True),
            # Fronted time phrases exempt coordinated non-time subjects, not lists of times.
            ("In June, the chair and the secretary, after lunch, finally registered Linden Co.",
             next_clause, True),
            ("On Monday, Mara Quinn and Eli Morse, after lunch, finally registered Linden Co.",
             next_clause, True),
            ("After the meeting, the chair and the secretary, after lunch, finally registered Linden Co.",
             next_clause, True),
            ("During the winter, the chair and the secretary, after lunch, finally registered Linden Co.",
             next_clause, True),
            ("Prior to the vote, the clerks and the trustees, after supper, quietly registered Linden Co.",
             next_clause, True),
            ("In May, June and July, after lunch, newly registered Linden Co.", label, False),
            ("Near the chair of the meeting, the secretary and the treasurer, after lunch, newly registered "
             "Linden Co.", label, False),
            # Bare plural subjects and bare-word possessives keep qualifiers; complex prepositions do not.
            ("Officials from the bank, after supper, quietly registered Linden Co.", next_clause, True),
            ("Clerks of the court, after supper, quietly registered Linden Co.", next_clause, True),
            ("Officials from the bank and clerks of the court, after supper, quietly registered Linden Co.",
             next_clause, True),
            ("Members from the guild, the chair and the secretary, after lunch, finally registered Linden Co.",
             next_clause, True),
            ("Courtesy of the bank, after supper, newly registered Linden Co.", label, False),
            ("Indoors by the stove, after supper, newly registered Linden Co.", label, False),
            ("Mara’s partners, after supper, quietly registered Linden Co.", next_clause, True),
            # Independent clause openers after "both ... Co. And".
            ("They sold both Linden Co.", "And then finally we counted the bells.", True),
            ("They sold both Linden Co.", "And there's nothing left to count.", True),
            ("They sold both Linden Co.", "And there'd been no buyers left.", True),
            ("They sold both Linden Co.", "And it's raining over the harbor.", True),
            ("They sold both Linden Co.", "And it was raining over the harbor.", True),
            ("They sold both Linden Co.", "And here's the signed ledger.", True),
            ("They sold both Linden Co.", "And today we counted the bells.", True),
            ("They sold both Linden Co.", "And here we counted the bells.", True),
            ("They sold both Linden Co.", "And afterwards we counted the bells.", True),
            ("They sold both Linden Co.", "And yet, we counted the bells.", True),
            ("They sold both Linden Co.", "And so, after supper, we counted the bells.", True),
            ("They sold both Linden Co.", "And then, quietly, we counted the bells.", True),
            ("They sold both Linden Co.", "And then — after supper — we counted the bells.", True),
            ("They sold both Linden Co.", "And after supper, we counted the bells.", True),
            ("They sold both Linden Co.", "And when the bell rang, we counted the bells.", True),
            ("They sold both Linden Co.", "And you counted the bells.", True),
            ("They sold both Linden Co.", "And that's why we left.", True),
            ("They sold both Linden Co.", "And then all they owned.", False),
            ("They sold both Linden Co.", "And Northwind, they said.", False),
            ("They sold both Linden Co.", "And family we trusted.", False),
            ("They sold both Linden Co.", "And rewards we earned.", False),
            ("They sold both Linden Co.", "And you from the old southern office.", False),
            ("They sold both Linden Co.", "And it rained all night.", False),
            # Compound/numeral plural subjects float "both"; singular present governors pair it.
            ("The twin sisters both registered Linden Co.", "And the brass bells from the old chapel.", True),
            ("My two sons both newly registered Linden Co.", "And the brass bells from the old chapel.", True),
            ("The bank clerks both newly registered Linden Co.", bells, True),
            ("The estate lawyers both registered Linden Co.", "And the brass bells from the old chapel.", True),
            ("The guild trustees both newly registered Linden Co.", "And the brass bells from the old chapel.",
             True),
            ("The four boards both newly registered Linden Co.", "And the brass bells from the old chapel.",
             True),
            ("These bank trusts both newly registered Linden Co.", "And the brass bells from the old chapel.",
             True),
            ("The old boards both newly registered Linden Co.", bells, True),
            ("It holds both newly formed Linden Co.", "And the brass bells from the old chapel.", False),
            ("This means both newly formed Linden Co.", "And the brass bells from the old chapel.", False),
            ("The bank guards both newly formed Linden Co.", "And the brass bells from the old chapel.", False),
            ("The trust still owns both newly formed Linden Co.", "And the brass bells from the old chapel.",
             False),
        )
        for left, right, terminal in cases:
            # Put a competing sentence end before the subject. A false refusal
            # then chooses that earlier stop, as it does in a full paragraph.
            reps = 16
            address = "The parcel number was "
            while 477 - len("We checked the forms. " * reps + address + left) < 3:
                reps -= 1
            prior = "We checked the forms. " * reps
            prior += address + "3" * (477 - len(prior + address + left)) + ". "
            source = prior + left + " " + right + " The auditors met the following morning."
            with self.subTest(left=left, right=right):
                cut = 480 if terminal else len(prior)
                self.assertEqual(480, len(prior + left + " "))
                self.assertEqual(cut, get_sentence_chunk_cut(source, 500))
                self.assertEqual([source[:cut], source[cut:]], chunk_texts(source, 500))

    def test_list_check_ignores_a_word_cut_at_the_scan_limit(self):
        # The 256-character scan starts inside "begin". Its last two letters
        # must not open a fronted "in the count" phrase that the subject would
        # complete as a list.
        aside = ("after a long lunch in the old hall near the river where the band played every tune "
                 "they knew twice over and the cooks kept the stoves burning far into the cold grey "
                 "afternoon by the wharf")
        left = (f"The crews who arrived to begin the count, the chair and the secretary, {aside}, "
                "finally registered Linden Co.")
        name_end = left.index("Linden Co.") + len("Linden") - 1
        self.assertEqual("in the", left[name_end - 256:name_end - 250])
        prior = "We checked the forms. " * 8
        prior += "3" * (480 - len(prior + left + " ") - 2) + ". "
        source = prior + left + " And Vera has filed the report. The auditors met the following morning."
        self.assertEqual(480, len(prior + left + " "))
        self.assertEqual(480, get_sentence_chunk_cut(source, 500))
        self.assertEqual([source[:480], source[480:]], chunk_texts(source, 500))

    def test_explicit_stop_after_company_abbreviation_at_the_default_tts_budget(self):
        for label, stop, following in (
                ("At daybreak, they hired Vale Co.", "!", "And Sons stocked the other brands."),
                ("At daybreak, they hired Vale Co.", "?", "And May refused to answer the question."),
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
