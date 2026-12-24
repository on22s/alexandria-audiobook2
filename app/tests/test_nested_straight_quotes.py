"""Nested straight quotes at a line wrap and at a paragraph end keep the outer speech."""

import unittest

from dialogue_spans import apply_dialogue_map, spoken_spans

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


class ChineseWordsInsideASpeechTests(unittest.TestCase):
    def test_a_line_that_looks_like_a_tag_does_not_end_a_speech(self):
        long_a = "我们已经在这里等了整整三天，谁也没有来过，外面一直在下雨，路也断了。"
        long_b = "村里的人都说桥已经不能走了，我不相信他们的话，所以一定要自己去看。"
        for line in ("你不要急，慢慢说。", "老师在等，快点回答！", "外面太吵，出去说。"):
            for opener, closer in ('""', "“”", "「」"):
                with self.subTest(line=line, opener=opener):
                    pairs = "".join(f"{opener}{word}{closer}李雷说。\n\n"
                                    for word in ("早上好。", "你也早。") * 5)
                    speech = ["你先坐下，听我把话讲完。", long_a, long_b + line, long_a,
                              "天黑以前我们一定要走。"]
                    text = pairs + opener + "\n\n".join(speech) + closer + "\n\n他站了起来。"
                    rows = [dict(text=part, speaker="李雷", type="SPOKEN") for part in speech]
                    mapped = apply_dialogue_map(rows, text)["entries"]
                    self.assertEqual({row["speaker"] for row in mapped}, {"李雷"})


if __name__ == "__main__":
    unittest.main()
