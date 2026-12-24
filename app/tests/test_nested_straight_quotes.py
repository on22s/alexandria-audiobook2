"""Nested straight quotes at a line wrap and at a paragraph end keep the outer speech."""

import unittest

from dialogue_spans import spoken_spans

PAD = '"Good day," he said.\n\n"And to you," she said.\n\n' * 4


def get_speeches(paragraph):
    text = PAD + paragraph + "\n\n" + PAD
    first, last = len(PAD), len(PAD) + len(paragraph)
    return [text[a:b].strip('"') for a, b in spoken_spans(text) if first <= a < last]


class NestedStraightQuoteTests(unittest.TestCase):
    def test_a_hard_wrap_before_a_nested_quote_keeps_the_outer_speech(self):
        speech = ('I went to him that night. He said to me,\n'
                  '"You must go." So I left the house.\nI did not look back.')
        self.assertEqual(get_speeches(f'"{speech}"'), [speech])

    def test_one_mark_closes_both_quotes_at_a_paragraph_end(self):
        speech = 'I stood there, and he cried out to me, "Come back!'
        self.assertEqual(get_speeches(f'"{speech}"'), [speech])

    def test_a_space_may_part_the_two_closers(self):
        self.assertEqual(get_speeches('"She said "go." "'), ['She said "go.'])

    def test_narration_joined_to_a_closer_stays_narration(self):
        self.assertEqual(
            get_speeches('When he said, "I am ready to stay,"--it seemed to her\n'
                         'as if all was dreary. Or, "Should you like to go?"'),
            ["I am ready to stay,", "Should you like to go?"])

    def test_single_newline_continued_speech_with_nested_quote_keeps_outer_speech(self):
        speech = (
            'I said it was really a compliment to be "insulted." Well, maybe it is.\n'
            '"No, it was not my fault at all!\n'
            '"It happened after the opera when we walked home.\n'
            '"Or do you think I led him on, too?'
        )
        text = (
            '"Good day," he said.\n"And to you," she said.\n'
            f'"{speech}"\nHe waited quietly.\n"Fine," she said.'
        )
        self.assertEqual(
            ["Good day,", "And to you,", speech, "Fine,"],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
        )


if __name__ == "__main__":
    unittest.main()
