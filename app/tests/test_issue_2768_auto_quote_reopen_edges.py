"""#2768, #2769, #2770: three ways Auto certified the wrong split around a
speech that the next paragraph reopens, or that quotes a term.

- #2768: a speech lost its closer before a reporting tag, and the next
  paragraph reopens a speech. The continuation reading swallowed the tag.
- #2769: a mark after a number closes the speech, or is an inch mark in a
  speech the next paragraph continues. The marks do not say which.
- #2770: a straight-quoted term inside a curly or guillemet speech was read
  as a closer and an opener, so the term was narrated.

Synthetic text only (Rule 27).
"""
import unittest

import pass_quality as pq
import three_pass_generate as tp
from generate_script import LLMGenParams


PLAN = "parse_agreement_quote_roles_bounded_splits"
# (opener, closer) for every style #2768 names.
STYLES = [("「", "」"), ("“", "”"), ("«", "»"), ("»", "«"), ("„", "“"), ("„", "”"), ("『", "』"),
          ('"', '"'), ("＂", "＂")]


def _rows(*pairs):
    return [{"type": kind, "text": text} for kind, text in pairs]


def auto_params():
    params = LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
    params.auto_quote_roles = tp.get_auto_quote_policy(PLAN)
    return params


def _policy():
    return tp.get_segment_auto_quote_policy(auto_params())


def analyze(text):
    return pq.analyze_outer_quote_regions(text, auto_quote_roles=_policy())


def certified(text):
    """-> the rows Auto certifies for `text`, or [] when it defers to the model."""
    rows = tp.quote_regions_decision("auto", text, analyze(text), True, True,
                                     auto_quote_roles=_policy(), with_reason=True)[0]
    return [(row["type"], row["text"]) for row in rows or []]


def codes(text, rows):
    report = tp.validate_segment_for_params(text, _rows(*rows), auto_params(), quote_analysis=analyze(text))
    return [(finding["code"], finding.get("entry_number")) for finding in report["findings"]]


def _lost_closer(opener, closer):
    return f"{opener}Go on, Tom asked.\n\n{opener}Then we stopped,\n\n{opener}Keep moving.{closer}"


LOST_TRUTH = [("SPOKEN", "Go on,"), ("NARRATOR", "Tom asked."), ("SPOKEN", "Then we stopped,"),
              ("SPOKEN", "Keep moving.")]


class LostCloserBeforeTagTests(unittest.TestCase):
    """#2768."""

    def test_auto_no_longer_certifies_the_tag_as_speech(self):
        for opener, closer in STYLES:
            text = _lost_closer(opener, closer)
            with self.subTest(opener=opener, closer=closer):
                # Base certified `S 'Go on, Tom asked.'` for the first seven styles.
                self.assertEqual([], certified(text))
                self.assertTrue(analyze(text)["auto_quote_unverified"])

    def test_the_broken_speech_is_left_to_the_model_and_the_rest_is_checked(self):
        for opener, closer in STYLES[:7]:
            text = _lost_closer(opener, closer)
            with self.subTest(opener=opener, closer=closer):
                self.assertEqual([(0, 20)], analyze(text).get("auto_quote_unpaired_ranges"))
                self.assertEqual([], codes(text, LOST_TRUTH))
                narrated = [*LOST_TRUTH[:3], ("NARRATOR", f"{opener}Keep moving.{closer}")]
                self.assertEqual([4], [number for _code, number in codes(text, narrated)][:1])

    def test_straight_marks_defer_and_keep_the_walker_reading(self):
        # The strict pairing balances straight marks, so no stretch is found
        # and the marks still read `Tom asked.` as speech. The truthful reply
        # passes all the same, because a clause in a speech that stays open
        # can be narration (#3295).
        for opener, closer in STYLES[7:]:
            text = _lost_closer(opener, closer)
            with self.subTest(opener=opener):
                self.assertNotIn("auto_quote_unpaired_ranges", analyze(text))
                self.assertEqual([], codes(text, LOST_TRUTH))
                for number, (kind, row) in enumerate(LOST_TRUTH):
                    if kind == "SPOKEN":
                        wrong = [*LOST_TRUTH[:number], ("NARRATOR", row), *LOST_TRUTH[number + 1:]]
                        self.assertIn(number + 1, [at for _code, at in codes(text, wrong)])

    def test_a_continued_speech_without_a_tag_is_still_certified(self):
        for text, rows in (
                ("“Go on,” Tom asked.\n\n“Then we stopped,\n\n“Keep moving.”",
                 [("SPOKEN", "Go on,"), ("NARRATOR", "Tom asked."), ("SPOKEN", "Then we stopped,"),
                  ("SPOKEN", "Keep moving.")]),
                ("“We walked on, he said, and we kept walking.\n\n“Then we stopped.”",
                 [("SPOKEN", "We walked on, he said, and we kept walking."), ("SPOKEN", "Then we stopped.")]),
                ("“Go on, Tom.\n\n“Then we stopped.”", [("SPOKEN", "Go on, Tom."), ("SPOKEN", "Then we stopped.")]),
                ("“I went on, said nothing.\n\n“Then.”", [("SPOKEN", "I went on, said nothing."), ("SPOKEN", "Then.")])):
            with self.subTest(text=text):
                self.assertEqual(rows, certified(text))

    def test_a_long_tag_is_left_out_of_the_continued_speech(self):
        text = "“Go on, the old man asked quietly.\n\n“Then.”"
        self.assertEqual([], certified(text))
        self.assertEqual([(0, text.rindex("“"))], analyze(text).get("auto_quote_unpaired_ranges"))
        self.assertEqual([], codes(text, [("SPOKEN", "Go on,"), ("NARRATOR", "the old man asked quietly."),
                                          ("SPOKEN", "Then.")]))

    def test_the_tag_must_be_the_last_clause_of_the_paragraph(self):
        for text, expected in (
                ("“Go on, Tom asked.\n\n“Then.”", True),
                ("“Go on! Tom asked.\n\n“Then.”", True),
                # The paragraph does not end a sentence.
                ("“Go on, Tom asked\n\n“Then.”", False),
                # The last clause holds a quote mark.
                ("“Go on, “Tom” asked.\n\n“Then.”", False),
                # No clause break before the tag.
                ("“Tom asked.\n\n“Then.”", False),
                # The last clause is not a reporting tag.
                ("“Go on, Tom.\n\n“Then.”", False)):
            with self.subTest(text=text):
                self.assertIs(expected, pq._is_reopen_after_attribution(text, text.rindex("“")))


class InchOrCloserTests(unittest.TestCase):
    """#2769."""

    def test_auto_defers_when_the_mark_has_two_readings(self):
        for text in ("“It was 8” long.\n\n“Then it broke,” Tom said.",
                     '"It was 8" long.\n\n"Then it broke," Tom said.'):
            with self.subTest(text=text):
                # Base certified `S 'It was 8'` and `N 'long.'`.
                self.assertEqual([], certified(text))
                self.assertTrue(pq._has_inch_or_reopen_mark(text))

    def test_one_reading_is_still_certified(self):
        for text, rows in (
                # A later closer in the paragraph: the mark is an inch mark.
                ("“It was 8” long,” he said.\n\n“Then.”",
                 [("SPOKEN", "It was 8” long,"), ("NARRATOR", "he said."), ("SPOKEN", "Then.")]),
                # No opener before the mark in its paragraph.
                ("It was 8” long.\n\n“Then it broke,” Tom said.",
                 [("NARRATOR", "It was 8” long."), ("SPOKEN", "Then it broke,"), ("NARRATOR", "Tom said.")]),
                # The mark does not follow a number.
                ("“It was 8 feet.” He sat.\n\n“Then it broke,” Tom said.",
                 [("SPOKEN", "It was 8 feet."), ("NARRATOR", "He sat."), ("SPOKEN", "Then it broke,"),
                  ("NARRATOR", "Tom said.")])):
            with self.subTest(text=text):
                self.assertFalse(pq._has_inch_or_reopen_mark(text))
                self.assertEqual(rows, certified(text))

    def test_only_a_first_curly_opener_settles_a_quoted_number(self):
        text = "He saw the big black number “21”, and crosses.\n\n“Oh, kisses,” he laughed."
        self.assertFalse(pq._has_inch_or_reopen_mark(text))
        # The quoted number may end its paragraph.
        self.assertFalse(pq._has_inch_or_reopen_mark(
            "He saw the number “21”\n\n“Oh, kisses,” he laughed."))
        # The marks settle the boundaries. The number itself may be a
        # mention (#3076), so Auto asks the model for its role.
        rows = [("NARRATOR", "He saw the big black number"), ("SPOKEN", "21"),
                ("NARRATOR", ", and crosses."), ("SPOKEN", "Oh, kisses,"), ("NARRATOR", "he laughed.")]
        self.assertEqual(_rows(*rows), analyze(text)["regions"])
        self.assertEqual([], certified(text))
        self.assertEqual([], codes(text, rows))
        self.assertEqual([], codes(text, [("NARRATOR", "He saw the big black number “21”, and crosses."), *rows[3:]]))
        for left, right in (("“", "”"), ('"', '"'), ("＂", "＂")):
            source = text.replace("“", left).replace("”", right)
            with self.subTest(source=source):
                self.assertTrue(pq._has_inch_or_reopen_mark(source.replace("21", "It was 21")))
                self.assertTrue(pq._has_inch_or_reopen_mark(source.replace(", and crosses.", " long.")))
                if left == right:
                    self.assertTrue(pq._has_inch_or_reopen_mark(source))
                    self.assertTrue(analyze(source)["auto_quote_unverified"])
                    self.assertEqual([], certified(source))

    def test_auto_defers_on_nested_numbers_and_misaligned_straight_marks(self):
        for text in (
                "He said, “Take bus “21”, then walk.\n\n“Or a cab,” he added.",
                "“Cut it at “21”, then stop.\n\n“Oh, kisses,” he laughed.",
                "“Number “21”. Then go.\n\n“Then.”",
                "“Room “21”, she said, is empty.\n\n“Go.”",
                "“It was “6”, she said.\n\n“Then.”",
                'It measured "21", or so.\n\n"Then," she said.',
                '"I was sure of it "21" before?" Tom asked. "We waited all night." she said.\n\n'
                '"We waited all night\n"Look at the sky" she sang.\n\nNobody moved for a\nwhile. The\n'
                'sign said "21".\n\n"Verse\none\n"You told\nme\n"Go home now" she sang.',
                '"Bring the lamp.\n\nThe rain kept on. The sign\nsaid\n"21",\n\n"Look at the sky," Tom asked. '
                '"Bring the lamp "21" again!" Dr. Hale said.\n\n"Verse one." Tom asked. "Keep moving." Dr. Hale said.',
                '"Look at the sky\n"Then we stopped\n"Go home now\n"Keep moving" she sang.\n\n'
                '"Go home now\n"You told me\n"Then we stopped\n"Keep\nmoving" she sang.\n\n'
                'Nobody moved for a while. The sign said "21".\n\n"Keep\nmoving!" Mara\ncalled.'):
            with self.subTest(text=text):
                self.assertTrue(pq._has_inch_or_reopen_mark(text))
                self.assertTrue(analyze(text).get("auto_quote_unverified"))
                self.assertEqual([], certified(text))

    def test_the_next_paragraph_must_reopen_with_the_same_opener(self):
        for text, expected in (
                ("“It was 8” long.\n\n“Then.”", True),
                ("“It was 8” long.\n\nTom left.", False),
                ("“It was 8” long.", False),
                # An odd count of straight marks before it: a speech is open.
                ('"A" and "It was 8" long.\n\n"Then."', True),
                # An even count: every speech before it closed.
                ('"A" and it was 8" long.\n\n"Then."', False)):
            with self.subTest(text=text):
                self.assertIs(expected, pq._has_inch_or_reopen_mark(text))


class NestedStraightTermTests(unittest.TestCase):
    """#2770."""

    def test_the_term_stays_in_the_speech(self):
        for text, rows in (
                ('“We walked.\n\n“He called it "home" then,” Tom said. She left.',
                 [("SPOKEN", "We walked."), ("SPOKEN", "He called it home then,"), ("NARRATOR", "Tom said. She left.")]),
                ('“He called it "home" then,” Tom said.',
                 [("SPOKEN", "He called it home then,"), ("NARRATOR", "Tom said.")]),
                ('«He called it "home" then,» Tom said.',
                 [("SPOKEN", "He called it home then,"), ("NARRATOR", "Tom said.")]),
                ('“It is 6" wide and "red" too,” Tom said.',
                 [("SPOKEN", 'It is 6" wide and red too,'), ("NARRATOR", "Tom said.")])):
            with self.subTest(text=text):
                self.assertEqual(_rows(*rows), analyze(text)["regions"])
                self.assertEqual([], codes(text, rows))

    def test_the_narrated_term_is_rejected(self):
        text = '“He called it "home" then,” Tom said.'
        rows = [("SPOKEN", "He called it"), ("NARRATOR", "home"), ("SPOKEN", "then,"), ("NARRATOR", "Tom said.")]
        self.assertEqual([("quote_region_misclassified", 2)], codes(text, rows))

    def test_a_straight_closer_glued_to_the_speech_still_closes_it(self):
        text = '“Hello," she said, "bye.”'
        self.assertEqual(_rows(("SPOKEN", "Hello,"), ("NARRATOR", "she said,"), ("SPOKEN", "bye.")),
                         analyze(text)["regions"])

    def test_an_inch_mark_cannot_close_a_nested_term(self):
        text = '“The "board is 6" wide,” Tom said.'
        self.assertFalse(pq._is_nested_straight_term(text, text.index('"'), "“"))
        self.assertIn('6" wide', analyze(text)["regions"][1]["text"])

    def test_the_predicate(self):
        text = '“He called it "home" then,” Tom said.'
        self.assertTrue(pq._is_nested_straight_term(text, text.index('"'), "“"))
        # The closing mark of the term is not an opener.
        self.assertFalse(pq._is_nested_straight_term(text, text.rindex('"'), "“"))
        # A straight speech is not nested in itself.
        self.assertFalse(pq._is_nested_straight_term(text, text.index('"'), '"'))
        # The pair must close in the same paragraph.
        broken = '“He called it "home\n\nthen," Tom said.”'
        self.assertFalse(pq._is_nested_straight_term(broken, broken.index('"'), "“"))


if __name__ == "__main__":
    unittest.main()
