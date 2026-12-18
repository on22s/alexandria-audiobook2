"""Regression tests for #3437 (false NARRATOR on quoted speech) and #3260 (reopened multi-paragraph straight quotes)."""

import unittest

import pass_quality as pq


def _seg(text, role="NARRATOR"):
    return {"type": role, "text": text}


class QuoteGate3437Tests(unittest.TestCase):
    def test_article_quote_before_pronoun_or_participle_accepts_spoken(self):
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

    def test_possessive_before_clause_shaped_speech_accepts_spoken_and_keeps_short_scare_quotes_narrated(self):
        spoken_cases = (
            ("He thought her", "much brighter today. Have you been resting well?", "She smiled."),
            ("In vain was her", "Please, sir, stop; please, Mr. Vale,", "repeated twice over."),
            ("He told her", "Come inside at once.", "She obeyed."),
        )
        for lead, speech, tail in spoken_cases:
            text = f'{lead} "{speech}" {tail}'
            entries = [_seg(lead), _seg(speech, "SPOKEN"), _seg(tail)]
            with self.subTest(spoken=text):
                qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                report = pq.validate_segment_quality(text, entries, qa, auto_quote_roles=True)
                self.assertTrue(report["passed"], report["findings"])

        # Controls: short unpunctuated terms and trailing-comma scare quotes stay NARRATOR.
        lexical_cases = (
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

    def test_lexical_label_before_paragraph_break_does_not_force_next_speech_to_narrator(self):
        for label in ("word", "term", "title"):
            lead = f"The speaker paused after each weary {label}"
            speech = "Please do not think me abrupt; I advise you to alter those plans at once."
            text = f'{lead}\n\n"{speech}"'
            with self.subTest(label=label):
                qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                self.assertTrue(
                    pq.validate_segment_quality(
                        text, [_seg(lead), _seg(speech, "SPOKEN")], qa, auto_quote_roles=True
                    )["passed"]
                )
                self.assertFalse(
                    pq.validate_segment_quality(text, [_seg(text)], qa, auto_quote_roles=True)["passed"]
                )

    def test_mimicry_verb_with_lexical_label_keeps_mimicked_speech_spoken(self):
        for verb, label, speech in (
            ("repeated", "word", "Selfish?"),
            ("echoed", "word", "Coward!"),
            ("mimicked", "term", "Unworthy?"),
        ):
            lead = f"She {verb} the {label}"
            tail = "in a sharp tone."
            text = f'{lead} "{speech}" {tail}'
            with self.subTest(text=text):
                qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                self.assertTrue(
                    pq.validate_segment_quality(
                        text, [_seg(lead), _seg(speech, "SPOKEN"), _seg(tail)], qa, auto_quote_roles=True
                    )["passed"]
                )
                self.assertFalse(
                    pq.validate_segment_quality(text, [_seg(text)], qa, auto_quote_roles=True)["passed"]
                )

    def test_written_action_and_real_noun_head_controls_stay_narrator(self):
        controls = (
            ("Nela photocopied the", "Keep these panes shut!", "which occupied the center of the card."),
            ("She pressed the", "Urgent!", "lever."),
            ("The", "Exit", "sign hung above the door."),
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


class QuoteGate3260Tests(unittest.TestCase):
    def test_reopened_multi_paragraph_straight_letter_accepts_both_spoken_and_narrator(self):
        for para_count in (3, 4, 5):
            paras = [f"Paragraph {i} of the letter." for i in range(1, para_count + 1)]
            quoted = "\n\n".join(f'"{p}' for p in paras[:-1]) + f'\n\n"{paras[-1]}"'
            lead = "He opened the letter and read:"
            text = f"{lead}\n\n{quoted}"
            with self.subTest(para_count=para_count):
                qa = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                self.assertTrue(qa.get("auto_quote_strict_unbalanced"))
                self.assertEqual(para_count - 1, len(qa.get("auto_quote_continuations") or ()))
                self.assertEqual([(len(lead) + 2, len(text) - 1, None)], qa.get("auto_quote_spans"))

                spoken_many = [_seg(lead)] + [_seg(p, "SPOKEN") for p in paras]
                spoken_one = [_seg(lead), _seg("\n\n".join(paras), "SPOKEN")]
                narr_one = [_seg(text)]
                for name, entries in (("spoken_many", spoken_many), ("spoken_one", spoken_one), ("narr_one", narr_one)):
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


if __name__ == "__main__":
    unittest.main()
