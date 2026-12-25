"""Regression tests for #3437 (false NARRATOR on quoted speech) and #3260 (reopened multi-paragraph letters)."""

import unittest

import pass_quality as pq
import three_pass_generate as tp


def _seg(text, role="NARRATOR"):
    return {"type": role, "text": text}


class QuoteGate3437Tests(unittest.TestCase):
    def test_article_quote_with_positive_speech_evidence_accepts_spoken(self):
        cases = (
            (
                'And the "Oh! What a surprise this is!" which instantly broke out, shocked everyone.',
                [_seg("And the"), _seg("Oh! What a surprise this is!", "SPOKEN"),
                 _seg("which instantly broke out, shocked everyone.")],
            ),
            (
                'He marched off, regardless of the "Walking too fast! where have you been?" that was called after him.',
                [_seg("He marched off, regardless of the"), _seg("Walking too fast! where have you been?", "SPOKEN"),
                 _seg("that was called after him.")],
            ),
            (
                'He tried to emulate the "Very true, my love," which had been spoken before.',
                [_seg("He tried to emulate the"), _seg("Very true, my love,", "SPOKEN"),
                 _seg("which had been spoken before.")],
            ),
            (
                'And the "Indeed, miss, we cannot wait," which she whispered, startled him.',
                [_seg("And the"), _seg("Indeed, miss, we cannot wait,", "SPOKEN"),
                 _seg("which she whispered, startled him.")],
            ),
            (
                'And the "Oh! What a surprise this is!" being all she could say, she left.',
                [_seg("And the"), _seg("Oh! What a surprise this is!", "SPOKEN"),
                 _seg("being all she could say, she left.")],
            ),
            (
                'Observing that "it was a house she could admire," she added, "Now let us go."',
                [_seg("Observing that"), _seg("it was a house she could admire,", "SPOKEN"),
                 _seg("she added,"), _seg("Now let us go.", "SPOKEN")],
            ),
            (
                'And the "Don\'t go! Wait!" which instantly broke out, shocked everyone.',
                [_seg("And the"), _seg("Don't go! Wait!", "SPOKEN"),
                 _seg("which instantly broke out, shocked everyone.")],
            ),
            (
                'And the "Stop! don’t go!" which instantly broke out, shocked everyone.',
                [_seg("And the"), _seg("Stop! don’t go!", "SPOKEN"),
                 _seg("which instantly broke out, shocked everyone.")],
            ),
            (
                'She cried, "Don\'t go!"',
                [_seg("She cried,"), _seg("Don't go!", "SPOKEN")],
            ),
            (
                'And the "Стой! кто идёт?" which instantly broke out, shocked everyone.',
                [_seg("And the"), _seg("Стой! кто идёт?", "SPOKEN"),
                 _seg("which instantly broke out, shocked everyone.")],
            ),
            (
                "And the \"Stop! 'go' now!\" which instantly broke out, shocked everyone.",
                [_seg("And the"), _seg("Stop! 'go' now!", "SPOKEN"),
                 _seg("which instantly broke out, shocked everyone.")],
            ),
            (
                "And the \"Stop! Rock 'n' roll!\" which instantly broke out, shocked everyone.",
                [_seg("And the"), _seg("Stop! Rock 'n' roll!", "SPOKEN"),
                 _seg("which instantly broke out, shocked everyone.")],
            ),
            (
                'And the "Wait! n is small!" which instantly broke out, shocked everyone.',
                [_seg("And the"), _seg("Wait! n is small!", "SPOKEN"),
                 _seg("which instantly broke out, shocked everyone.")],
            ),
            # Round 8 L7-A: kills S7_19 (drop (?<!\w)) and S7_20 (drop (?!\w)) on 'n' elision regex.
            (
                "And the \"Wait! 1'n' Go!\" which instantly broke out, shocked everyone.",
                [_seg("And the"), _seg("Wait! 1'n' Go!", "SPOKEN"),
                 _seg("which instantly broke out, shocked everyone.")],
            ),
            (
                "And the \"Stop! 'n'Go!\" which instantly broke out, shocked everyone.",
                [_seg("And the"), _seg("Stop! 'n'Go!", "SPOKEN"),
                 _seg("which instantly broke out, shocked everyone.")],
            ),
        )
        for text, entries in cases:
            with self.subTest(text=text):
                qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                report = pq.validate_segment_quality(text, entries, qa, auto_quote_roles=True)
                self.assertTrue(report["passed"], report["findings"])

    def test_written_objects_titles_ship_names_and_terms_keep_narrator(self):
        controls = (
            ("Nela photocopied the", "Keep these panes shut!", "which occupied the center of the card."),
            ("Nela copied the", "Keep these panes shut!", "which occupied the center of the card."),
            ("Nela circled the", "Keep these panes shut!", "which occupied the center of the card."),
            ("Nela painted over the", "Keep these panes shut!", "which occupied the center of the card."),
            ("They put up a", "Sold", "which hung by the gate."),
            ("Over the gate was the", "Keep Out", "that her father had painted."),
            ("She pressed the", "Urgent!", "lever."),
            ("The", "Exit", "sign hung above the door."),
            ("On board the", "Starling,", "where he waited, all was quiet."),
            ("In the", "History of Storms", "you will find that tale."),
            ("He bought a", "turnout", "which drew every eye."),
            ("The", "malefactor", "who had been there left no trace."),
            ("He painted the", "Hello", "sign which hung over the door."),
            ("They watched the", "Good Morning America", "show every day."),
            ("We saw the", "Oh! Calcutta!", "revue which ran for years."),
            ("She sang the", "Hello Dolly", "number which closed the act."),
            ("He studied the", "Farewell Address", "which Washington gave."),
            ("They drank at the", "Well, Well", "inn which stood by the road."),
            ("He bought the", "Pray, Sir", "print which hung in the hall."),
            ("She read the", "Ah, Wilderness", "script which lay on the desk."),
            ("They boarded the", "Good Hope", "which sailed at noon."),
            ("She framed the", "Who Goes There?", "poster which he loved."),
            ("He hated the", "What? Again?", "label which they printed."),
            ("He hunted the", "Hawk,", 'also called "Ned", for years.'),
            ("The tale of the", "Red Fox,", 'also called "Colin Roy", was well known.'),
            ("We saw the", "Oh! Calcutta!", "that ran for years."),
            ("He hummed the", "Yes, Sir", "that played on the radio."),
            ("They sang the", "Yes! We Have No Bananas", "which was popular then."),
            ("She read the", "Goodbye, Mr. Chips", "that lay on her desk."),
            ("She read the", "Écoute! Être Ou Ne Pas", "which hung in the hall."),
            ("We read the", "Ὦ! Ζεῦ Πάτερ", "which was carved there."),
            ("She read the", "Oh! the Pity of It", "which hung in the hall."),
            ("They played the", "Stop! Don't Go", "that was a hit."),
            ("They played the", "Stop! Don’t Go", "that was a hit."),
            ("They played the", "Oh! O'Connor's Jig", "that was a hit."),
            ("They played the", "Stop! Rock 'n' Roll", "that was a hit."),
            ("They played the", "Stop! Rock ’n’ Roll", "that was a hit."),
            ("They played the", "Wait! Fish 'n' Chips", "that was a hit."),
            ("He printed the", "Wait! do not go!", "sign on the wall."),
        )
        for lead, quoted, tail in controls:
            for opener, closer in (('"', '"'), ("“", "”")):
                text = f"{lead} {opener}{quoted}{closer} {tail}"
                with self.subTest(text=text):
                    qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                    self.assertTrue(
                        pq.validate_segment_quality(text, [_seg(text)], qa, auto_quote_roles=True)["passed"]
                    )
                    self.assertFalse(
                        pq.validate_segment_quality(
                            text, [_seg(lead), _seg(quoted, "SPOKEN"), _seg(tail)], qa, auto_quote_roles=True
                        )["passed"]
                    )

    def test_possessive_before_multi_clause_speech_accepts_both_and_keeps_scare_quotes_narrated(self):
        spoken_cases = (
            ("He thought her", "much brighter today. Have you been resting well?", "She smiled."),
            ("In vain was her", "Please, sir, stop; please, Mr. Vale,", "repeated twice over."),
            ("They listened to his", "Turn the valve! Let the steam out!", "and ran."),
            ("They heard her", "Wait… do not go yet!", "from the hall."),
            ("Her", "Wait! Come back!", "surprised him."),
        )
        for lead, speech, tail in spoken_cases:
            text = f'{lead} "{speech}" {tail}'
            entries = [_seg(lead), _seg(speech, "SPOKEN"), _seg(tail)]
            with self.subTest(spoken=text):
                qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                self.assertEqual([None], [role for _, _, role in qa.get("auto_quote_spans") or ()])
                self.assertEqual(
                    (None, None, "auto_quote_role_undecided"),
                    tp.quote_regions_decision("auto", text, qa, with_reason=True),
                )
                report = pq.validate_segment_quality(text, entries, qa, auto_quote_roles=True)
                self.assertTrue(report["passed"], report["findings"])
                narr_report = pq.validate_segment_quality(text, [_seg(text)], qa, auto_quote_roles=True)
                self.assertTrue(narr_report["passed"], narr_report["findings"])

        # Controls: scare quotes, abbreviations, and comma-only terms stay NARRATOR.
        lexical_cases = (
            ('Mrs. Hale and Mrs. Moss had made their "party call." Edna was tired.', "party call."),
            ('He kept her "little notes." They filled a drawer.', "little notes."),
            ('He solved it using "science." Mostly luck.', "science."),
            ('Everyone admired his "masterpiece!" It was a mess.', "masterpiece!"),
            ('We had heard enough of his "theories;" they bored us.', "theories;"),
            ('When he first hailed her "Your Ladyship!" she laughed.', "Your Ladyship!"),
            ('She disliked his "Mr. Vale." tone.', "Mr. Vale."),
            ('He kept his "Vol. II" on the shelf.', "Vol. II"),
            ('They played their "rock, paper, scissors" game for hours.', "rock, paper, scissors"),
            ('She admired his "Pride, Wit and Folly" volume which he wrote.', "Pride, Wit and Folly"),
            ('He solved it using "trial, error" and patience.', "trial, error"),
            ('She spoke of her "sister, the vicar\'s lady," with pride.', "sister, the vicar's lady,"),
            ('He cited His "Mene, Mene, Tekel Upharsin" as a warning.', "Mene, Mene, Tekel Upharsin"),
            ('Orrin joined thanks to his "patience" in the guild.', "patience"),
            ('He allowed him to write to her "as a friend," and send notes.', "as a friend,"),
            ('She could use "light" magic easily.', "light"),
            ('She lost her "Oh! Calcutta!" tickets on the train.', "Oh! Calcutta!"),
            ('She lost her "Oh! Calcutta!" tickets', "Oh! Calcutta!"),
            ('She lost her "Oh! Calcutta!" tickets and his coat.', "Oh! Calcutta!"),
            ('She lost her "Oh! Calcutta!" tickets or the other train pass.', "Oh! Calcutta!"),
            ('He played their "Yes! We Have No Bananas" record all night.', "Yes! We Have No Bananas"),
            ('Her "Oh! Calcutta!" tickets were sold to a friend at the gate.', "Oh! Calcutta!"),
        )
        for text, term in lexical_cases:
            with self.subTest(lexical=text):
                qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                self.assertTrue(
                    pq.validate_segment_quality(text, [_seg(text)], qa, auto_quote_roles=True)["passed"]
                )
                lead, tail = text.split(f'"{term}"')
                spoken_rows = [_seg(lead.strip()), _seg(term, "SPOKEN"), _seg(tail.strip())]
                self.assertFalse(
                    pq.validate_segment_quality(text, spoken_rows, qa, auto_quote_roles=True)["passed"]
                )

    def test_lexical_label_before_paragraph_break_frees_clause_speech_and_keeps_split_labels_narrated(self):
        for label in ("word", "term", "title"):
            lead = f"The speaker paused after each weary {label}"
            speech = "Please do not think me abrupt; I advise you to alter those plans at once."
            text = f'{lead}\n\n"{speech}"'
            with self.subTest(clause_label=label):
                qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                self.assertTrue(
                    pq.validate_segment_quality(
                        text, [_seg(lead), _seg(speech, "SPOKEN")], qa, auto_quote_roles=True
                    )["passed"]
                )
                self.assertFalse(
                    pq.validate_segment_quality(text, [_seg(text)], qa, auto_quote_roles=True)["passed"]
                )

        # N1 / L2: a short label split across a paragraph break keeps main's NARRATOR verdict with or without a full stop.
        for lead in ("The title", "known as", "The word is"):
            for quoted in ("Fog", "Fog."):
                text = f'{lead}\n\n"{quoted}"'
                with self.subTest(split_label=lead, quoted=quoted):
                    qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                    self.assertTrue(
                        pq.validate_segment_quality(
                            text, [_seg(lead), _seg(f'"{quoted}"')], qa, auto_quote_roles=True
                        )["passed"]
                    )
                    self.assertFalse(
                        pq.validate_segment_quality(
                            text, [_seg(lead), _seg(quoted, "SPOKEN")], qa, auto_quote_roles=True
                        )["passed"]
                    )

    def test_mimicry_verb_with_personal_subject_requires_spoken_and_keeps_written_subjects_narrated(self):
        for subject, verb, label, speech in (
            ("She", "repeated", "word", "Selfish?"),
            ("He", "echoed", "word", "Never!"),
            ("I", "softly repeated", "word", "Selfish?"),
            ("You", "mimicked", "term", "Unworthy?"),
        ):
            lead = f"{subject} {verb} the {label}"
            tail = "in a sharp tone."
            text = f'{lead} "{speech}" {tail}'
            with self.subTest(spoken_mimic=text):
                qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                self.assertTrue(
                    pq.validate_segment_quality(
                        text, [_seg(lead), _seg(speech, "SPOKEN"), _seg(tail)], qa, auto_quote_roles=True
                    )["passed"]
                )
                self.assertFalse(
                    pq.validate_segment_quality(text, [_seg(text)], qa, auto_quote_roles=True)["passed"]
                )

        # L2: capitalized non-pronoun mimicry subjects with !/? accept either role (never newly refuse NARRATOR).
        for lead, quoted, tail in (
            ("Marianne mimicked the term", "Unworthy?", "in a sharp tone."),
            ("Marianne mimicked the term", "Unworthy？", "in a sharp tone."),
            ("Anne echoed the word", "Never!", "twice."),
            ("Reuters echoed the term", "recession!", "in every report."),
        ):
            for opener, closer in (('"', '"'), ("“", "”")):
                text = f"{lead} {opener}{quoted}{closer} {tail}"
                with self.subTest(ambiguous_mimic=text):
                    qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                    self.assertTrue(
                        pq.validate_segment_quality(text, [_seg(text)], qa, auto_quote_roles=True)["passed"]
                    )
                    self.assertTrue(
                        pq.validate_segment_quality(
                            text, [_seg(lead), _seg(quoted, "SPOKEN"), _seg(tail)], qa, auto_quote_roles=True
                        )["passed"]
                    )

        # L1/L2: written/inanimate subjects (with or without determiners) stay NARRATOR.
        for lead, quoted, tail in (
            ("The banner repeated the word", "Victory", "in red letters."),
            ("The banner repeated the word", "Sale!", "all day."),
            ("The Times echoed the word", "Crisis!", "all week."),
            ("The headline echoed the term", "crisis", "from the day before."),
            ("Each page repeated the title", "Notes on Rain", "at the top."),
            ("The poster repeated the word", "Welcome", "in six languages."),
            ("Banners echoed the word", "Victory", "in red letters."),
            ("Banners echoed the word", "Victory!", "in red letters."),
            ("Headlines repeated the word", "crisis", "all week."),
            ("Reuters echoed the term", "recession", "in every report."),
        ):
            text = f'{lead} "{quoted}" {tail}'
            with self.subTest(written_mimic=text):
                qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                self.assertTrue(
                    pq.validate_segment_quality(text, [_seg(text)], qa, auto_quote_roles=True)["passed"]
                )
                self.assertFalse(
                    pq.validate_segment_quality(
                        text, [_seg(lead), _seg(quoted, "SPOKEN"), _seg(tail)], qa, auto_quote_roles=True
                    )["passed"]
                )

    def test_lexical_segmentation_mode_keeps_main_verdicts(self):
        cases = (
            'He kept his "Vol. II" on the shelf.',
            'They played their "rock, paper, scissors" game for hours.',
            'In vain was her "Please, sir, stop; please, Mr. Vale," repeated twice over.',
            'Banners echoed the word "Victory" in red letters.',
            'She repeated the word "Selfish?" in a sharp tone.',
            'The word is\n\n"Fog."',
            'The speaker paused after each weary word\n\n"Please do not think me abrupt; I advise you to alter those plans at once."',
        )
        for text in cases:
            with self.subTest(lexical_mode=text):
                base_qa = pq.analyze_outer_quote_regions(text)
                lex_qa = pq.classify_lexical_quote_regions(text, base_qa)
                quoted_regions = [r for r in lex_qa["regions"] if r.get("quote_role") == "LEXICAL_QUOTE"]
                self.assertTrue(quoted_regions, lex_qa["regions"])
                self.assertTrue(all(r["type"] == "NARRATOR" for r in lex_qa["regions"]))
                narr_entries = [{"type": "NARRATOR", "text": r["text"]} for r in lex_qa["regions"]]
                self.assertTrue(
                    pq.validate_segment_quality(text, narr_entries, lex_qa, auto_quote_roles=False)["passed"]
                )
                regions, mode, _reason = tp.quote_regions_decision("lexical", text, base_qa, with_reason=True)
                self.assertEqual("quote_presegmented", mode)
                self.assertTrue(all(r["type"] == "NARRATOR" for r in regions))

    def test_legacy_auto_quote_roles_leaves_ambiguous_possessive_speech_unforced(self):
        text = 'In vain was her "Please, sir, stop; please, Mr. Vale," repeated twice over.'
        qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=pq.LEGACY_AUTO_QUOTE_ROLES)
        self.assertNotIn("NARRATOR", [role for _, _, role in qa.get("auto_quote_spans") or ()])
        lexical = 'He kept his "Vol. II" on the shelf.'
        qa_lex = pq.analyze_outer_quote_regions(lexical, auto_quote_roles=pq.LEGACY_AUTO_QUOTE_ROLES)
        self.assertIn("NARRATOR", [role for _, _, role in qa_lex.get("auto_quote_spans") or ()])


class QuoteGate3260Tests(unittest.TestCase):
    def test_reopened_multi_paragraph_letter_with_any_cue_accepts_both_roles_and_asks_model(self):
        leads = (
            "He opened the letter and read:",
            "He read as follows:",
            "She read, as follows:",
            "He read thus:",
            "And he read as follows:",
            "Then she read thus:",
            "The decree reads thus:",
            "The old decree reads thus:",
            "The royal decree reads thus:",
            # Issue #3565: internal -ed/-ing substrings pin trailing \b in _AUTO_DOC_MODIFIER.
            "The federal decree reads thus:",
            "The single decree reads thus:",
            "The letter reads as follows:",
            "The note read as follows:",
            "The ancient scroll read thus:",
            "The paper read as follows:",
            "The message read as follows:",
            "Mr. Hale's letter read as follows:",
            "Mr. John Hale read as follows:",
            "Before dawn\n\nHe read as follows:",
            "Chapter 1\n\nHe wrote to her:",
            "Note\n\nThe letter ran thus:",
            "The letter\nran thus:",
            "And this was what Dick read in Mr. Hobbs's letter:",
            "This is what Mr. Hobbs read in Dick's letter:",
            "That was what he read in the epistle:",
            "This was what she read in the letter:",
            "Then she read in the diary:",
            "So he read in the journal:",
            "Mr. Hale read in the diary:",
            "She wrote me:",
            "She wrote him:",
            "I wrote you:",
            "He wrote to her:",
            "He wrote to us:",
            "She wrote to them:",
            "And he wrote to her:",
            "Then she wrote to him:",
            "So he wrote to Prof. Hale:",
            "He wrote to O'Connor:",
            "He wrote to O’Connor:",
            "He wrote to Jean-Luc:",
            "He wrote to René-Luc:",
            "He wrote to José:",
            "He wrote to María:",
            "Then Mr. Hale wrote to her:",
            "Mr. Hale wrote to Jane:",
            "Her brother, who was abroad, wrote to her:",
            "She wrote to Captain John Smith:",
            "The letter ran thus:",
            "The old letter ran thus:",
            "The missive ran thus:",
            "Old Jolyon's letter ran thus:",
            "Captain Frederick Wentworth's letter ran thus:",
            "Her letter was as follows:",
            "The manuscript was as follows:",
            "The dispatch stated:",
            "His journal began:",
            "The memo from the clerk began:",
            "The document is as follows:",
            "My letter to him was this:",
            "The letter from you ran thus:",
            "The letter from Captain Wentworth ran thus:",
            "The letter to my dear wife ran thus:",
            "The dispatch of Mr. Hale ran thus:",
            "The letter of the Duke was as follows:",
            "This inventory I afterwards translated, and is, word for word, as follows:",
            "This inventory I afterwards translated, and was as follows:",
        )
        for lead in leads:
            for opener, closer in (('"', '"'), ("“", "”")):
                for para_count in (2, 3, 4, 5):
                    paras = [f"Paragraph {i} of the letter." for i in range(1, para_count + 1)]
                    quoted = "\n\n".join(f"{opener}{p}" for p in paras[:-1]) + f"\n\n{opener}{paras[-1]}{closer}"
                    text = f"{lead}\n\n{quoted}"
                    with self.subTest(lead=lead, opener=opener, para_count=para_count):
                        qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                        self.assertTrue(qa.get("auto_quote_strict_unbalanced"))
                        self.assertEqual(para_count - 1, len(qa.get("auto_quote_continuations") or ()))
                        self.assertEqual([(len(lead) + 2, len(text) - 1, None)], qa.get("auto_quote_spans"))

                        decision = tp.quote_regions_decision("auto", text, qa, with_reason=True)
                        self.assertEqual((None, None, "auto_quote_role_undecided"), decision)

                        spoken_many = [_seg(lead)] + [_seg(p, "SPOKEN") for p in paras]
                        spoken_one = [_seg(lead), _seg("\n\n".join(paras), "SPOKEN")]
                        narr_one = [_seg(text)]
                        for name, entries in (
                            ("spoken_many", spoken_many),
                            ("spoken_one", spoken_one),
                            ("narr_one", narr_one),
                        ):
                            report = pq.validate_segment_quality(text, entries, qa, auto_quote_roles=True)
                            self.assertTrue(report["passed"], f"{name}: {report['findings']}")

    def test_reopened_three_paragraph_straight_speech_with_lexical_quote_keeps_middle_paragraph_spoken(self):
        text = (
            'He was known as "the Fox".\n\n'
            '"First paragraph.\n\n'
            '"Second paragraph.\n\n'
            '"Third paragraph."\n\n'
            '"Done," she said.'
        )
        qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
        self.assertFalse(qa.get("auto_quote_unverified"))
        self.assertEqual(2, len(qa.get("auto_quote_continuations") or ()))

        good = [
            _seg('He was known as "the Fox".'),
            _seg("First paragraph.", "SPOKEN"),
            _seg("Second paragraph.", "SPOKEN"),
            _seg("Third paragraph.", "SPOKEN"),
            _seg("Done,", "SPOKEN"),
            _seg("she said."),
        ]
        bad_mid_narr = [
            _seg('He was known as "the Fox".'),
            _seg("First paragraph.", "SPOKEN"),
            _seg('"Second paragraph.'),
            _seg("Third paragraph.", "SPOKEN"),
            _seg("Done,", "SPOKEN"),
            _seg("she said."),
        ]
        self.assertTrue(pq.validate_segment_quality(text, good, qa, auto_quote_roles=True)["passed"])
        self.assertFalse(pq.validate_segment_quality(text, bad_mid_narr, qa, auto_quote_roles=True)["passed"])

    def test_stray_lone_quote_on_middle_paragraph_stays_unverified(self):
        text = '"First paragraph.\n\n"\n\n"Third paragraph."'
        qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
        self.assertTrue(qa.get("auto_quote_unverified"))

    def test_narration_between_quotes_and_truly_closed_quotes_keep_verdicts(self):
        between = '"First speech."\n\nShe paused by the window.\n\n"Second speech."'
        qa = pq.analyze_outer_quote_regions(between, auto_quote_roles=True)
        self.assertNotIn("auto_quote_continuations", qa)
        self.assertTrue(
            pq.validate_segment_quality(
                between,
                [_seg("First speech.", "SPOKEN"), _seg("She paused by the window."), _seg("Second speech.", "SPOKEN")],
                qa,
                auto_quote_roles=True,
            )["passed"]
        )
        self.assertFalse(
            pq.validate_segment_quality(
                between,
                [_seg("First speech.", "SPOKEN"), _seg("She paused by the window.", "SPOKEN"), _seg("Second speech.", "SPOKEN")],
                qa,
                auto_quote_roles=True,
            )["passed"]
        )

        closed = '"First speech."\n\n"Second speech," she said.'
        qa_closed = pq.analyze_outer_quote_regions(closed, auto_quote_roles=True)
        self.assertNotIn("auto_quote_continuations", qa_closed)
        self.assertTrue(
            pq.validate_segment_quality(
                closed,
                [_seg("First speech.", "SPOKEN"), _seg("Second speech,", "SPOKEN"), _seg("she said.")],
                qa_closed,
                auto_quote_roles=True,
            )["passed"]
        )
        self.assertFalse(
            pq.validate_segment_quality(closed, [_seg(closed)], qa_closed, auto_quote_roles=True)["passed"]
        )

        # Ordinary multi-paragraph dialogue after a speech cue still requires SPOKEN.
        dialogue = 'Then she said:\n\n"Line 1.\n\n"Line 2.\n\n"Line 3."'
        qa_dlg = pq.analyze_outer_quote_regions(dialogue, auto_quote_roles=True)
        self.assertTrue(
            pq.validate_segment_quality(
                dialogue,
                [_seg("Then she said:"), _seg("Line 1.", "SPOKEN"), _seg("Line 2.", "SPOKEN"), _seg("Line 3.", "SPOKEN")],
                qa_dlg,
                auto_quote_roles=True,
            )["passed"]
        )
        self.assertFalse(
            pq.validate_segment_quality(dialogue, [_seg(dialogue)], qa_dlg, auto_quote_roles=True)["passed"]
        )

    def test_speech_lead_with_document_word_or_earlier_clause_requires_spoken(self):
        speech_leads = (
            "He rose and addressed the meeting as follows:",
            "She answered him as follows:",
            "His words to the crew were as follows:",
            "The captain's speech ran thus:",
            "He spoke, and the gist of his reply ran thus:",
            "Then, on a note of warning:",
            "Please note:",
            "Then he spoke, the letter in his hand:",
            "He handed back the card and said:",
            "Holding up the letter, he said to them all:",
            "He took the note from her hand and shouted:",
            "She stood on the paper crate and cried:",
            "His message to the crowd was simple:",
            "He cleared his throat. His message was this:",
            "He opened the letter, then spoke to the room:",
            "He who once wrote poems spoke thus:",
            "The man who wrote the book replied as follows:",
            "The author who wrote it answered thus:",
            "The man who wrote to his mother spoke thus:",
            "She wrote and then spoke thus:",
            "His note of warning was this:",
            "Her note of triumph ran thus:",
            "His note of anger was as follows:",
            "The friend I wrote to the other day replied thus:",
            "The man she wrote to the week before replied thus:",
            "The boy you wrote to that summer answered as follows:",
            "Those he wrote to his friends about answered thus:",
            "The note of his answer was this:",
            "The note of the whole reply was this:",
            "A note of the deepest scorn ran thus:",
            "Her answer, a note of the old defiance:",
            "The note of the old man's voice ran thus:",
            "Then, a low note:",
            "The man who wrote to her:",
            "The man that wrote to her:",
            "The speech I wrote him:",
            "The words she wrote Jane:",
            "She wrote:",
            "He wrote to his mother:",
            "Elizabeth wrote to Jane as follows:",
            "He wrote to her,",
            "The letter from his brother:",
            "The letter of warning was this:",
            "He read in the room:",
            "He read as follows,",
            # Round 7 M6-A Hole 1: full-stop sentence crossing via '.' in proper names.
            "He wrote to London. Jane:",
            "He wrote to Paris. Mrs. Bennet:",
            "He wrote to Mr. Hale. Jane:",
            "The letter from London. Jane began:",
            "The letter from Mr. Hale. Margaret began:",
            "She held up a parcel, the letter from London. Jane began:",
            # Round 7 M6-A Hole 2: unanchored Shapes 1, 2, 3 under matrix speech verbs + subordinators.
            "Then she whispered, as she wrote to him:",
            "He muttered while he wrote to Jane:",
            "She asked why he wrote to her:",
            "She asked why Mr. Hobbs wrote to Jane:",
            "He shouted what he wrote to her:",
            "She answered before she wrote to him:",
            "He screamed after she wrote to you:",
            "She shouted about what she read in his letter:",
            "She shouted about what Mr. Hobbs read in his letter:",
            "She whispered while he read in the journal:",
            "He shouted after he read in Mr. Hobbs's letter:",
            "He shouted before he read thus:",
            "He shouted before Mr. Hale read as follows:",
            "She shouted after he read thus:",
            "She asked why he read as follows:",
            "He mocked how she reads thus:",
            "He objected to how she read, as follows:",
            "She cried when he read thus:",
            "He hissed while she read thus:",
            "She raged because he read thus:",
            "He asked if she read thus:",
            "She wondered whether he read as follows:",
            # Round 7 M6-A Hole 3: contact and restrictive relatives in Shape 3.
            "The long speech I wrote him:",
            "The exact words she wrote Jane:",
            "The speech Mary wrote him:",
            "The words Captain Wentworth wrote her:",
            "Those words he wrote her:",
            "He repeated everything she wrote him:",
            "She shouted all he wrote to her:",
            "He spoke of the lady about whom he wrote to Jane:",
            "The speech which I wrote him:",
            # Round 7 M6-A Hole 4: relative pronouns inside determined NP in Shape 4.
            "The letter from the clerk who began:",
            "The letter to the woman who stated:",
            "The diary of the girl who began:",
            # Round 7 M6-A Hole 5: -ing participles and polysemous notice in Shape 4.
            "The bailiff serving notice stated:",
            "The landlord giving notice began:",
            "His lawyer serving notice to him stated:",
            "Her notice of his speech was this:",
            "The clerk serving letter stated:",
            "His writing journal began:",
            "The man holding the letter began:",
            # Round 7 L6-A boundary witnesses for Shape 2.
            "He read in the letter,",
            "He spoke of bread in the letter:",
            # Round 8 L7-A & M7-B: non-spaced dot, word boundary, doc modifier, sentence-break guards.
            "He wrote to London.Jane:",
            "The bread thus:",
            "Heread thus:",
            "The on letter stated:",
            "The who letter began:",
            "The she letter stated:",
            # Round 8 M7-B Hole 1: Shape 1 (.fullmatch) rejects matrix speech verbs and subordinators.
            "Then she whispered, as he read thus:",
            "He muttered, as she read as follows:",
            "He shouted what she read thus:",
            "She shouted at the clerk who read thus:",
            "She scoffed that the decree reads thus:",
            "She cried out, quoting the line which read thus:",
            "He yelled, though she read as follows:",
            "She shouted, since he read thus:",
            "He cried out, until she read thus:",
            "She snapped, once he read as follows:",
            "He shouted, refusing to read thus:",
            "She mocked the way he read thus:",
            "She whispered, mimicking the judge who read, as follows:",
            # Round 8 M7-B Hole 2: initials and common/dotted abbreviations never split mid-clause.
            "Then she whispered, as J. Smith wrote to him:",
            "She asked why E. M. Forster wrote to her:",
            "The bitter words Mr. J. Hale wrote her:",
            "He muttered while C. S. Lewis read in the letter:",
            "She shouted because J. K. Rowling read as follows:",
            "He asked why Dr. J. Watson read thus:",
            "She asked why, e.g. he wrote to her:",
            "She asked why, e.g. Jane wrote to her:",
            "He shouted because, i.e. she wrote to him:",
            "She asked whether the U.S. court read as follows:",
            "She asked whether U.S. Marshals read as follows:",
            "She yelled while No. 2 read as follows:",
            "She yelled while No. Jane wrote to her:",
            "He screamed because Acme Inc. read thus:",
            "He screamed because Acme Inc. Jane wrote to him:",
            "He mocked how Fig. 1 reads thus:",
            "He shouted after Elm Ave. resident read thus:",
            "He shouted after Elm Ave. Jane wrote to her:",
            "She asked why, vs. Jane wrote to her:",
            "She asked why etc. Jane wrote to her:",
            # Round 8 M7-B Hole 3: ellipses, parenthesized punctuation, internal colons, lowercase after [.!?].
            "She asked why... he wrote to her:",
            "She asked why... He wrote to her:",
            "Then she whispered\u2026 she read in the diary:",
            "Then she whispered\u2026 He wrote to her:",
            "He shouted before... she read as follows:",
            "She asked why (etc.) he read as follows:",
            "She shouted why (wait!) he wrote to her:",
            "She shouted why (wait!) He wrote to her:",
            "He hissed why (no?) she read in his letter:",
            "He shouted at 3:15 He wrote to her:",
            "He shouted at x:He wrote to her:",
            "She asked why? he wrote to her:",
            "He paused. he wrote to her:",
            # Round 8 M7-B Hole 4: capitalized clause-initial non-name words and 1-char I in subject position.
            "She asked! Why Jane wrote to him:",
            "He cried out! Because I wrote to her:",
            "She yelled! While Tom wrote to Jane:",
            "He shouted! Words I wrote to him:",
            "She cried! Lies Tom wrote to her:",
            "Wait! Before I read in the letter:",
            "Listen! Why Jane read in the diary:",
            "No! Before I wrote to her:",
            "Wait! Tom I wrote to her:",
            # Round 9 M8-A: soft-wrap single \n, unlisted capitalized abbrevs, lowercase editorial abbrevs,
            # spaced/mixed ellipses, unspaced/double dots, and mid-clause colons/semicolons never split.
            "She asked why\nhe wrote to her:",
            "She shouted because\nJane wrote to her:",
            "Before dawn\nHe read as follows:",
            "Chapter 1\nHe wrote to her:",
            "Note\nThe letter ran thus:",
            "She shouted why Sen. Hale wrote to her:",
            "He asked why Gov. Adams read as follows:",
            "She mocked what Lieut. Hale wrote to her:",
            "He screamed because Acme Corp. Hale read as follows:",
            "He screamed because Acme Corp. He read as follows:",
            "She asked why, e.g. He read as follows:",
            "She asked why etc. He read as follows:",
            "She asked why vs. He read as follows:",
            "She asked why cf. He read as follows:",
            "She asked why et al. He read as follows:",
            "She asked why ed. He read as follows:",
            "She asked why vol. He read as follows:",
            "She asked why pp. He read as follows:",
            "She asked why . . . He wrote to her:",
            "She asked why...?! He wrote to her:",
            "She shouted why...!? He read as follows:",
            "She asked why\u2026! He wrote to her:",
            "Before noon.He read as follows:",
            "She asked why noon.. He read as follows:",
            "He shouted why, namely: he wrote to her:",
            "She yelled why; and he read as follows:",
            "He said: She read as follows:",
            # Round 9 M8-B & L8-A: bare sentence-initial words, contractions, ALL-CAPS, doc-modifier -ing guard.
            "Wait! Never read as follows:",
            "She cried! Don't read thus:",
            "Then Don't read thus:",
            "Then Who'll read as follows:",
            "She cried! Nobody wrote to her:",
            "She asked! Whenever Jane wrote to him:",
            "She cried! Her Speech read as follows:",
            "She shouted! The Words Jane wrote to her:",
            "She cried! Not Because Jane wrote to her:",
            "Then Not Because Jane wrote to her:",
            "SHE SHOUTED READ AS FOLLOWS:",
            "Then SHOUTED read as follows:",
            "The shouting decree reads thus:",
            "Elizabeth wrote to Jane:",
            # Round 10 M9-A: mid-paragraph sentence splitting deleted; multi-sentence leads stay SPOKEN-only.
            "Before dawn, he paused. He read as follows:",
            "Wait! He read as follows:",
            "He asked why, esp. Mr. Hale read as follows:",
            "She asked why after 5 min. I read as follows:",
            "She shouted why, alas! I read as follows:",
            "She asked why... ! He wrote to her:",
            "She shouted why\u2014! He wrote to her:",
            "He read as follows::",
            # Round 10 L9-A: connector + bare proper name dropped; -ed speech participles blocked in _AUTO_DOC_MODIFIER.
            "Then John wrote to Mary:",
            "So Tom read, as follows:",
            "Then Wait wrote to her:",
            "And Never read as follows:",
            "The shouted decree reads thus:",
            "The whispered note read as follows:",
            "The screamed message reads thus:",
            # Round 10 L9-B: hand-mutant boundary witnesses (S9_03, S9_07, S9_08, S9_12, ALL-CAPS/contraction in name).
            "He wrote to A:",
            "Mr.Hale read as follows:",
            "Mr. John Henry Hale read as follows:",
            "Mr. SHOUTED read as follows:",
            "Mr. Don't read thus:",
            "Mr. Who'll read as follows:",
            "AndHe read as follows:",
            "ThenMr. Hale read as follows:",
            # Issue #3565: pin '?' vs '*' in _AUTO_GROUNDED_SUBJECT and '-', "'", '’' in _AUTO_DOC_MODIFIER.
            "And then he read as follows:",
            "The half-whispered note read as follows:",
            "The o'erlooked note read as follows:",
            "The o’erlooked note read as follows:",
        )
        for lead in speech_leads:
            for opener, closer in (('"', '"'), ("“", "”")):
                for para_count in (1, 2, 3, 4, 5):
                    paras = [f"Part {i} of the speech." for i in range(1, para_count + 1)]
                    quoted = (
                        f"{opener}{paras[0]}{closer}"
                        if para_count == 1
                        else "\n\n".join(f"{opener}{p}" for p in paras[:-1]) + f"\n\n{opener}{paras[-1]}{closer}"
                    )
                    text = f"{lead}\n\n{quoted}"
                    with self.subTest(lead=lead, opener=opener, para_count=para_count):
                        qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                        decision = tp.quote_regions_decision("auto", text, qa, with_reason=True)
                        self.assertNotEqual("auto_quote_role_undecided", decision[2])
                        spoken_many = [_seg(lead)] + [_seg(p, "SPOKEN") for p in paras]
                        self.assertTrue(
                            pq.validate_segment_quality(text, spoken_many, qa, auto_quote_roles=True)["passed"]
                        )
                        self.assertFalse(
                            pq.validate_segment_quality(text, [_seg(text)], qa, auto_quote_roles=True)["passed"]
                        )

    def test_single_paragraph_letter_cue_and_nested_quote_letter_keep_main_verdicts(self):
        # Single-paragraph quote after a letter cue keeps main's SPOKEN verdict (kills R03).
        for lead in ("The letter ran thus:", "The note:", "He wrote:", "He read as follows:"):
            text = f'{lead}\n\n"Part 1 of the note."'
            with self.subTest(single_para=lead):
                qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                self.assertNotEqual(
                    "auto_quote_role_undecided",
                    tp.quote_regions_decision("auto", text, qa, with_reason=True)[2],
                )
                self.assertTrue(
                    pq.validate_segment_quality(
                        text, [_seg(lead), _seg("Part 1 of the note.", "SPOKEN")], qa, auto_quote_roles=True
                    )["passed"]
                )
                self.assertFalse(
                    pq.validate_segment_quality(text, [_seg(text)], qa, auto_quote_roles=True)["passed"]
                )

        # Multi-paragraph letter containing a nested paired quote keeps the established convention (kills R19).
        nested_text = (
            'The letter ran thus:\n\n'
            '"He met us at the gate and cried “Stop!” in the hall.\n\n'
            '"We left at dawn."'
        )
        qa_nested = pq.analyze_outer_quote_regions(nested_text, auto_quote_roles=True)
        self.assertNotEqual(
            "auto_quote_role_undecided",
            tp.quote_regions_decision("auto", nested_text, qa_nested, with_reason=True)[2],
        )
        self.assertFalse(
            pq.validate_segment_quality(nested_text, [_seg(nested_text)], qa_nested, auto_quote_roles=True)["passed"]
        )

        # Multi-paragraph letter containing inch marks keeps either-role (N3: preserves digit-before-quote check).
        inch_lead = "The letter ran thus:"
        inch_paras = ['The board measured 6" by 8" on the table.', "Yours, T."]
        inch_text = f"{inch_lead}\n\n“{inch_paras[0]}\n\n“{inch_paras[1]}”"
        qa_inch = pq.analyze_outer_quote_regions(inch_text, auto_quote_roles=True)
        self.assertEqual(
            (None, None, "auto_quote_role_undecided"),
            tp.quote_regions_decision("auto", inch_text, qa_inch, with_reason=True),
        )
        self.assertTrue(
            pq.validate_segment_quality(
                inch_text,
                [_seg(inch_lead), _seg(inch_paras[0], "SPOKEN"), _seg(inch_paras[1], "SPOKEN")],
                qa_inch,
                auto_quote_roles=True,
            )["passed"]
        )
        self.assertTrue(
            pq.validate_segment_quality(inch_text, [_seg(inch_text)], qa_inch, auto_quote_roles=True)["passed"]
        )

        # Single-paragraph quote after a letter cue stays SPOKEN even when another quote in the chunk has continuations.
        for sibling_text in (
            'The letter ran thus:\n\n"Part 1."\n\n"Later para 1.\n\n"Later para 2."',
            '"Earlier para 1.\n\n"Earlier para 2."\n\nThe letter ran thus:\n\n"Part 1."',
        ):
            with self.subTest(sibling_cont=sibling_text):
                qa_sib = pq.analyze_outer_quote_regions(sibling_text, auto_quote_roles=True)
                self.assertNotIn(None, [role for _, _, role in qa_sib.get("auto_quote_spans") or ()])

    def test_is_false_strict_continuation_pairing_boundaries(self):
        text = '"First.\n\n"Second.\n\n"Third."'
        pos2 = text.index('"Second')
        pos3 = text.index('"Third')
        end = len(text) - 1
        paired = [(0, end)]
        continuations = [pos2, pos3]

        # Valid false strict continuation pairing.
        self.assertTrue(
            pq._is_false_strict_continuation_pairing(text, [(0, pos2), (pos3, end)], paired, continuations)
        )
        # No strict pair closes at a continuation opener -> False.
        self.assertFalse(
            pq._is_false_strict_continuation_pairing(text, [(0, end)], paired, continuations)
        )
        # Extra unrelated strict pair not in paired_set and not using conts -> False.
        self.assertFalse(
            pq._is_false_strict_continuation_pairing(
                text, [(0, pos2), (1, 5), (pos3, end)], paired, continuations
            )
        )
        # Pair starting at continuation opener does not close at paired end (b < pb or b > pb) -> False.
        self.assertFalse(
            pq._is_false_strict_continuation_pairing(
                text, [(0, pos2), (pos3, end - 1)], paired, continuations
            )
        )
        self.assertFalse(
            pq._is_false_strict_continuation_pairing(
                text, [(0, pos2), (pos3, end)], [(0, end - 1)], continuations
            )
        )
        # Pair starting at continuation opener has no enclosing paired start (pa > a) -> False.
        self.assertFalse(
            pq._is_false_strict_continuation_pairing(
                text, [(0, pos2), (pos3, end)], [(pos3 + 1, end)], continuations
            )
        )

    def test_long_three_paragraph_continuation_and_mixed_unclosed_continuation_boundaries(self):
        # Round 8 L7-A: >256-char 3-paragraph straight-quoted passage kills Cosmic Ray #148 (b == pb -> b is pb).
        p1 = "A" * 100 + "."
        p2 = "B" * 100 + "."
        p3 = "C" * 100 + "."
        long_text = f'"{p1}\n\n"{p2}\n\n"{p3}"'
        qa_long = pq.analyze_outer_quote_regions(long_text, auto_quote_roles=True)
        self.assertFalse(qa_long.get("auto_quote_unverified"))
        self.assertTrue(
            pq.validate_segment_quality(
                long_text,
                [_seg(p1, "SPOKEN"), _seg(p2, "SPOKEN"), _seg(p3, "SPOKEN")],
                qa_long,
                auto_quote_roles=True,
            )["passed"]
        )
        self.assertFalse(
            pq.validate_segment_quality(long_text, [_seg(long_text)], qa_long, auto_quote_roles=True)["passed"]
        )

        # Round 8 L7-A: closed 3-para speech followed by unclosed 2-para speech produces strict!=None,
        # continuations!=[], paired=None; kills fermut none-to-value (paired is not None -> paired is not str()).
        unclosed_after_closed = '"P1.\n\n"P2.\n\n"P3."\n\n"Q1.\n\n"Q2.'
        qa_unclosed = pq.analyze_outer_quote_regions(unclosed_after_closed, auto_quote_roles=True)
        self.assertTrue(qa_unclosed.get("auto_quote_unverified"))
        reading_unclosed = pq._get_auto_quote_reading(unclosed_after_closed, [], True, "", "")
        self.assertTrue(reading_unclosed.get("auto_quote_unverified"))

        # Round 9 L8-A: mixed German+English continuations kill app/pass_quality.py:3975
        # (text[pos] in _SELF_PAIRED operand drop in _is_false_strict_continuation_pairing).
        mixed_de_en = "„G1.\n\n„G2.\n\n„G3.“\n\n“E1.\n\n“E2.\n\n“E3.”"
        qa_mixed = pq.analyze_outer_quote_regions(mixed_de_en, auto_quote_roles=True)
        self.assertTrue(qa_mixed.get("auto_quote_unverified"))
        reading_mixed = pq._get_auto_quote_reading(mixed_de_en, [], True, "", "")
        self.assertTrue(reading_mixed.get("auto_quote_unverified"))

        # Round 9 M8-A: inline quotes in the lead sentence stay visible (full paragraph lead, no prefix_floor truncation).
        for inline_lead in (
            'She asked why "at last" he read as follows:',
            'He shouted because "my friend" Tom wrote to her:',
            'She shouted because "once again" the letter ran thus:',
            "She asked why 'at last' he wrote to her:",
            "He asked why 'A.' Jane wrote to her:",
        ):
            inline_text = f'{inline_lead}\n\n"Paragraph 1.\n\n"Paragraph 2."'
            with self.subTest(inline_lead=inline_lead):
                qa_inline = pq.analyze_outer_quote_regions(inline_text, auto_quote_roles=True)
                spans = qa_inline.get("auto_quote_spans") or ()
                assert spans
                self.assertEqual("SPOKEN", spans[-1][2])

        # Round 10 M9-A: mid-paragraph leads after closing quotes stay SPOKEN-only under precision-first.
        for quoted_lead in (
            '“Wait!” He read as follows:',
            '"Stop!" The letter ran thus:',
            "She yelled, 'Wait!' He wrote to her:",
            "She yelled, ‘Wait!’ He wrote to her:",
            'He mocked the song "Help!" I wrote to her:',
            'She shouted about "Oklahoma!" Mr. Hale read as follows:',
        ):
            quoted_text = f'{quoted_lead}\n\n"Paragraph 1.\n\n"Paragraph 2."'
            with self.subTest(quoted_lead=quoted_lead):
                qa_quoted = pq.analyze_outer_quote_regions(quoted_text, auto_quote_roles=True)
                spans = qa_quoted.get("auto_quote_spans") or ()
                if spans:
                    self.assertEqual("SPOKEN", spans[-1][2])
                self.assertNotEqual(
                    "auto_quote_role_undecided",
                    tp.quote_regions_decision("auto", quoted_text, qa_quoted, with_reason=True)[2],
                )
                self.assertFalse(
                    pq.validate_segment_quality(quoted_text, [_seg(quoted_text)], qa_quoted, auto_quote_roles=True)["passed"]
                )


if __name__ == "__main__":
    unittest.main()
