"""One rule for a ‘…’ speech: where the marks show its end, one reading counts; where they do not, the reply decides (#3784).

Every case is a text, the right rows, and wrong rows that a listener would hear. The text is invented.
"""
import time
import unittest

import pass_quality as pq
from tests.test_issue_3784_long_single_quotes import WALK, Step1TestCase, put_straight, read_rows

LONG = (WALK * 7).strip()
GO = ("+Go,", "-said Mara.")


class SureAndOpenSpeechesTests(Step1TestCase):
    def assert_read(self, text, right, *wrong, spells=(str, put_straight)):
        for spell in spells:
            with self.subTest(text=text[:60], spell=spell.__name__):
                self.assert_replies(spell(text), *(tuple(map(spell, rows)) for rows in (right, *wrong)))

    def test_a_paragraph_that_the_next_one_explains_is_all_speech(self):
        self.assert_read("‘First. Second.\n\n‘Go,’ said Mara.", ("+First. Second.", *GO),
                         ("-First. Second.", *GO), ("+First.", "-Second.", *GO), ("-‘First. Second.", *GO))

    def test_an_apostrophe_is_never_lost(self):
        self.assert_read("‘’Tis late.\n\n‘Go,’ said Mara.", ("+’Tis late.", *GO), ("+Tis late.", *GO))
        # The last mark can also be the closer, so the row without it is the reply's own reading.
        self.assert_read("‘We were goin’\n\n‘Go,’ said Mara.", ("+We were goin’", *GO), ("+We were", "-goin’", *GO))
        self.assert_read("‘Tell the boys’ ’em again.\n\n‘Go,’ said Mara.", ("+Tell the boys’ ’em again.", *GO),
                         ("+Tell the boys ’em again.", *GO), ("+Tell the boys’ em again.", *GO))
        # The end of the next paragraph is open too.
        self.assert_read("‘We were goin’\n\n‘The boys’ boat sank. He sat.", ("+We were goin’", "+The boys’ boat sank. He sat."),
                         ("+We were", "-goin’", "+The boys’ boat sank. He sat."))
        self.assert_read(f"‘{LONG}’ said Mara.\n\n‘It is the boys’’\n\nHe left.",
                         (f"+{LONG}", "-said Mara.", "+It is the boys’", "-He left."),
                         (f"+{LONG}", "-said Mara.", "+It is the boys", "-He left."))

    def test_an_apostrophe_inside_a_sure_speech_is_no_border(self):
        for speech, *wrong in (
                ("I’m goin’ now.", ("+I’m goin’", "-now."), ("+I’m goin", "-now.")),
                ("Give ’em the boys’ boat.", ("+Give", "-em the boys’ boat."), ("+Give", "-’em the boys’ boat."),
                 ("+Give ’em the boys", "-boat.")),
                ("In the ’90s the boys’ boat sank.", ("+In the", "-90s the boys’ boat sank."))):
            self.assert_read(f"‘{speech}\n\n‘Go,’ said Mara.", ("+" + speech, *GO), *((*rows, *GO) for rows in wrong))

    def test_a_long_speech_is_no_narration_beside_another_speech(self):
        told = f"The boys’ father shouted, “Run!” while we stood on the quay. {LONG}"
        self.assert_read(f"‘{told}’ said Mara.\n\n‘And did you go?’ asked Idris.",
                         ("+" + told, "-said Mara.", "+And did you go?", "-asked Idris."),
                         (f"-‘{told}’ said Mara.", "+And did you go?", "-asked Idris."))
        plain = f"The boys’ boat was moored by the pier. {LONG}"
        self.assert_read(f"‘Go,’ said Mara.\n\n‘{plain}’ said Idris.", (*GO, "+" + plain, "-said Idris."),
                         (*GO, f"-‘{plain}’ said Idris."))

    def test_a_possessive_at_the_end_of_a_paragraph_ends_the_speech_or_not(self):
        # Both readings save every word and the apostrophe. The narrator reads a whole quotation without a tag by main's rule.
        self.assert_read("‘It is the boys’\n\n‘Go,’ said Mara.", ("+It is the boys’", *GO), ("+It is", "-the boys’", *GO))

    def test_a_quotation_told_inside_a_speech_keeps_its_marks(self):
        self.assert_read("‘ “Go,” he said.’", ("+“Go,” he said.",), ("-‘ “Go,” he said.’",), ("+Go,", "-he said."))
        self.assert_read("‘ “Go at once,” he told me, ’ said Idris.", ("+“Go at once,” he told me,", "-said Idris."),
                         ("-‘ “Go at once,” he told me, ’ said Idris.",))
        first, second = "“Hold fast!” cried the mate.", "The boys’ line parted a second later."
        self.assert_read(f"‘{first}\n\n‘{second}", ("+" + first, "+" + second), ("+" + first, "-‘" + second),
                         ("+Hold fast!", "-cried the mate.", "+" + second))
        self.assert_read("‘ “Go,” said I. “Now.”\n\n‘ “Stay,” said he.", ("+“Go,” said I. “Now.”", "+“Stay,” said he."))
        self.assert_read(f"‘He said, “Drink the milk.”’\n\n‘{LONG}’ said Mara.",
                         ("+He said, “Drink the milk.”", "+" + LONG, "-said Mara."),
                         ("+He said,", "+Drink the milk.", "+" + LONG, "-said Mara."))

    def test_two_speeches_without_a_space_are_two_speeches(self):
        self.assert_read("‘Ready?’‘Always.’", ("+Ready?", "+Always."), ("+Ready?’‘Always.",), spells=(str,))

    def test_a_tag_behind_a_lost_closer_is_the_model_s_to_find(self):
        self.assert_read("‘Where is James’ hat? asked Clara.\n\n‘On the hall chair,’ said Arthur.",
                         ("+Where is James’ hat?", "-asked Clara.", "+On the hall chair,", "-said Arthur."),
                         ("+Where is James’ hat? asked Clara.", "+On the hall chair,", "+said Arthur."),
                         ("+Where is", "-James’ hat? asked Clara.", "+On the hall chair,", "-said Arthur."))

    def test_an_aside_between_dashes_does_not_change_another_paragraph(self):
        aside = ("+We had the worst time. My brother", "-—she looked at Idris—", "+never came home.")
        told = ("+He told me a story. “The boat leaks.” That was all.",)
        texts = {aside: "‘We had the worst time. My brother’—she looked at Idris—‘never came home.’",
                 told: "‘He told me a story. “The boat leaks.” That was all.’"}
        wrong_aside = ("+We had the worst time. My brother", "+—she looked at Idris—", "+never came home.")
        for pair in ((aside, told), (told, aside)):
            self.assert_read("\n\n".join(texts[rows] for rows in pair), pair[0] + pair[1],
                             sum((wrong_aside if rows is aside else rows for rows in pair), ()))
        self.assert_read("‘We lost the boat’—she looked at Idris—‘I said “no” and left.’",
                         ("+We lost the boat", "-—she looked at Idris—", "+I said “no” and left."))
        self.assert_read("It was the ‘Swallow’—an old boat.\n\n" + texts[told], ("-It was the ‘Swallow’—an old boat.", *told))

    def test_a_long_open_speech_with_a_quotation_passes(self):
        self.assert_read(f"‘{LONG} “Go,” she said to me.", (f"+{LONG} “Go,” she said to me.",),
                         (f"+{LONG}", "+Go,", "+she said to me."))

    def test_a_typed_quote_inside_a_speech_opens_a_word_or_stands_for_a_letter(self):
        only = (str,)
        self.assert_read("'She said 'no,' and left,' said Mara.", ("+She said 'no,' and left,", "-said Mara."),
                         ("+She said", "-no,", "+and left,", "-said Mara."), spells=only)
        self.assert_read("'We can't stop,' said Mara, 'and I won't. He thinks we're 'fraid.'",
                         ("+We can't stop,", "-said Mara,", "+and I won't. He thinks we're 'fraid."),
                         ("+We can't stop,", "-said Mara,", "+and I won't. He thinks we're", "-'fraid."), spells=only)
        self.assert_read("'Now o' 'em again'—she looked up—'and go.'", ("+Now o' 'em again", "-—she looked up—", "+and go."),
                         ("+Now o'", "-'em again'—she looked up—", "+and go."), spells=only)
        # The first mark stands for a letter, and it hides no speech behind it.
        self.assert_read("She paused, 'ere the door shut. 'Go,' said Mara. She left.",
                         ("-She paused, 'ere the door shut.", *GO[:1], "-said Mara. She left."),
                         ("-She paused,", "+ere the door shut.", "+Go,", "-said Mara. She left."), spells=only)

    def test_a_term_that_ends_like_a_speech_leaves_two_ends(self):
        # The marks come out even at the second mark, so the reply may end the speech at either.
        speech = "I would write 'please.' Can you spell 'thorough'?"
        self.assert_read(f"'{speech}'\n\n'Go,' said Mara.", ("+" + speech, *GO),
                         ("+I would write 'please.' Can you", "-spell 'thorough'?'", *GO), spells=(str,))
        speech = "I told 'em to write 'please.' Can you spell 'thorough'?"
        self.assert_read(f"'{speech}'\n\n'Go,' said Mara.", ("+" + speech, *GO), spells=(str,))
        # A tag behind the first mark shows that the speech ended there.
        self.assert_read("'It rained' he said, 'but the boys' hat is dry.'",
                         ("+It rained", "-he said,", "+but the boys' hat is dry."),
                         ("+It rained' he said, 'but the boys' hat is dry.",), spells=(str,))
        # The apostrophe of `goin'` is no closer in that count.
        self.assert_read("'He was goin' home. Well, she'—his hand rose—'she fell.'",
                         ("+He was goin' home. Well, she", "-—his hand rose—", "+she fell."),
                         ("+He was goin", "-home. Well, she'—his hand rose—", "+she fell."), spells=(str,))

    def test_a_speech_may_have_lost_its_closer_before_the_next_one(self):
        rows = ("+It rained.", *GO, "+Then it stopped.")
        self.assert_read("‘It rained. ‘Go,’ said Mara.\n\n‘Then it stopped.’", rows,
                         ("-‘It rained. ‘Go,’ said Mara.", rows[-1]), ("+It rained.", "-‘Go,’ said Mara.", rows[-1]), spells=(str,))

    def test_a_letter_that_a_colon_announces_is_the_model_s_to_decide(self):
        text = "Mara read the letter:\n\n‘The boat is sold. Come home.’\n\n‘Go,’ said Mara."
        for sign in "+-":
            with self.subTest(sign=sign):
                self.assert_replies(text, ("-Mara read the letter:", sign + "The boat is sold. Come home.", *GO))

    def test_replies_that_stay_refused(self):
        """Each of them is right, but the marks show another reading. They were refused before #3784 as well."""
        for text, rows in (
                # The next paragraph reopens the speech, and that explains why the first one has no closer.
                ("‘I walked past the boys’ school. He nodded.\n\n‘Go,’ said Mara.",
                 ("+I walked past the boys’ school.", "-He nodded.", *GO)),
                # The closer stands behind the dash that belongs to the aside.
                ("‘We went home—’she looked up‘—and slept.’", ("+We went home—", "-she looked up", "+—and slept.")),
                # Typed marks do not show the border.
                ("'Ready?''Always.'", ("+Ready?", "+Always.")),
                # A typed mark before a word can be an apostrophe (`'It's late. 'Fraid so,' said Mara.`).
                ("'It rained. 'Go,' said Mara.\n\n'Then it stopped.'", ("+It rained.", *GO, "+Then it stopped."))):
            with self.subTest(text=text):
                self.assertFalse(self.run_step1(text, read_rows(*rows))[1])

    def test_a_long_text_takes_a_time_in_step_with_its_length(self):
        texts = ("‘The boys’ tide came in. ‘Go,’ said Mara, ‘and it’s late.\n\n", "She sat. 'Go,' said Mara. ",
                 "'I would write 'please.' and go. ", "‘It rained. “Go,” she said. The boys’ boat left.\n\n")

        def get_seconds(text):
            start = time.process_time()
            next(pq.iter_chunk_quote_analyses([text], auto_quote_roles=True))
            return time.process_time() - start

        for text in texts:
            text = (text * (40000 // len(text)))[:40000].strip()
            with self.subTest(text=text[:40]):
                short = min(get_seconds(text[:10000].strip()) for _ in range(3))
                # Four times the text: 4 when linear, 16 when each speech reads the whole text again.
                self.assertLess(min(get_seconds(text) for _ in range(3)), 10 * max(short, 0.01))


if __name__ == "__main__":
    unittest.main()
