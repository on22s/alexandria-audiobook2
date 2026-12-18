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
                'She gave a "Good morning to you!" being all that she had time for before leaving.',
                [_seg("She gave a"), _seg("Good morning to you!", "SPOKEN"),
                 _seg("being all that she had time for before leaving.")],
            ),
            (
                'He tried to emulate the "Very true, my love," which had been spoken before.',
                [_seg("He tried to emulate the"), _seg("Very true, my love,", "SPOKEN"),
                 _seg("which had been spoken before.")],
            ),
            (
                'Observing that "it was a house she could admire," she added, "Now let us go."',
                [_seg("Observing that"), _seg("it was a house she could admire,", "SPOKEN"),
                 _seg("she added,"), _seg("Now let us go.", "SPOKEN")],
            ),
            (
                'He offered a "Farewell, my friend!" having little time left to linger.',
                [_seg("He offered a"), _seg("Farewell, my friend!", "SPOKEN"),
                 _seg("having little time left to linger.")],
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
        )
        for lead, quoted, tail in controls:
            text = f'{lead} "{quoted}" {tail}'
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
        )
        for lead, speech, tail in spoken_cases:
            text = f'{lead} "{speech}" {tail}'
            entries = [_seg(lead), _seg(speech, "SPOKEN"), _seg(tail)]
            with self.subTest(spoken=text):
                qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                report = pq.validate_segment_quality(text, entries, qa, auto_quote_roles=True)
                self.assertTrue(report["passed"], report["findings"])
                narr_report = pq.validate_segment_quality(text, [_seg(text)], qa, auto_quote_roles=True)
                self.assertTrue(narr_report["passed"], narr_report["findings"])

        # Controls: scare quotes with or without trailing sentence punctuation stay NARRATOR.
        lexical_cases = (
            ('Mrs. Hale and Mrs. Moss had made their "party call." Edna was tired.', "party call."),
            ('He kept her "little notes." They filled a drawer.', "little notes."),
            ('He solved it using "science." Mostly luck.', "science."),
            ('Everyone admired his "masterpiece!" It was a mess.', "masterpiece!"),
            ('We had heard enough of his "theories;" they bored us.', "theories;"),
            ('When he first hailed her "Your Ladyship!" she laughed.', "Your Ladyship!"),
            ('She disliked his "Mr. Vale." tone.', "Mr. Vale."),
            ('Ian enrolled thanks to his "rarity" in the guild.', "rarity"),
            ('He allowed him to write to her "as a friend," and send notes.', "as a friend,"),
            ('She could use "light" magic easily.', "light"),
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

        # N1: a short label split across a paragraph break keeps main's NARRATOR verdict.
        for lead in ("The title", "known as", "The word is"):
            text = f'{lead}\n\n"Fog"'
            with self.subTest(split_label=lead):
                qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                self.assertTrue(
                    pq.validate_segment_quality(
                        text, [_seg(lead), _seg('"Fog"')], qa, auto_quote_roles=True
                    )["passed"]
                )
                self.assertFalse(
                    pq.validate_segment_quality(
                        text, [_seg(lead), _seg("Fog", "SPOKEN")], qa, auto_quote_roles=True
                    )["passed"]
                )

    def test_mimicry_verb_with_personal_subject_requires_spoken_and_keeps_written_subjects_narrated(self):
        for subject, verb, label, speech in (
            ("She", "repeated", "word", "Selfish?"),
            ("He", "echoed", "word", "Never!"),
            ("Marianne", "mimicked", "term", "Unworthy?"),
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

        # L2: written/inanimate subjects stay NARRATOR.
        for lead, quoted, tail in (
            ("The banner repeated the word", "Victory", "in red letters."),
            ("The headline echoed the term", "crisis", "from the day before."),
            ("Each page repeated the title", "Notes on Rain", "at the top."),
            ("The poster repeated the word", "Welcome", "in six languages."),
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


class QuoteGate3260Tests(unittest.TestCase):
    def test_reopened_multi_paragraph_letter_with_any_cue_accepts_both_roles_and_asks_model(self):
        leads = (
            "He opened the letter and read:",
            "The letter ran thus:",
            "It was as follows:",
            "She wrote:",
            "The note from his brother:",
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


if __name__ == "__main__":
    unittest.main()
