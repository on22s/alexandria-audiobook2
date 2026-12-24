"""Nested straight quotes at a line wrap and at a paragraph end keep the outer speech."""

import unittest

from dialogue_spans import apply_dialogue_map, spoken_spans
from pass_quality import iter_chunk_quote_analyses, validate_segment_quality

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

    def test_several_wrapped_quotes_in_one_speech_keep_the_outer_speech(self):
        for speech in (
            ('I went to him that night. He said to me,\n"You must go." So I left the house, and he told me,\n'
             '"Come back." I did not\nlook back.'),
            ('I went to him that night. He said to me,\n"You must go." So I left the house, and he told me,\n'
             '"Come back." I did not, and he cried,\n"Stop!" I did not\nlook back.'),
        ):
            with self.subTest(speech=speech):
                self.assertEqual(get_speeches(f'"{speech}"'), [speech])
        speech = 'It was late.\n\n"I met Tom. He said\n"empty" and then\n"full" and laughed.\n\n"Then I slept,'
        self.assertEqual(get_speeches(f'"{speech}" said Ben.'), [speech])

    def test_a_single_quote_after_the_last_closer_keeps_a_continued_speech(self):
        for quote in "'’":
            for paragraph in (
                f"'Know it! Why, what is \"Salt\" but a word? All were \"good.\"{quote}",
                f"'What is it? All of us were \"good.\"{quote}",
            ):
                with self.subTest(paragraph=paragraph):
                    speech = f'{paragraph}\n\n"Well, I laughed at it,'
                    self.assertEqual(get_speeches(f'"{speech}" said Ben.'), [speech])

    def test_a_continued_speech_can_end_a_paragraph_on_a_quoted_sentence(self):
        for paragraph in ('I ran home. "Stop!', 'I met Tom. He laughed. "Stop!" I cried. "Come home!'):
            with self.subTest(paragraph=paragraph):
                text = f'"{paragraph}"\n\n"Then I slept," said Ann.'
                self.assertEqual([paragraph, "Then I slept,"],
                                 [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_shared_closer_ends_the_line_before_the_next_speaker(self):
        text = '"He cried to me, "Come back!"\n"Did he?" said Ann.\n"Yes."'
        self.assertEqual(['He cried to me, "Come back!', "Did he?", "Yes."],
                         [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_usual_chinese_and_japanese_dialogue_is_read_in_order(self):
        # No space shows which mark opens, and no mark is missing.
        for text, spoken in (
                ('"好吧，"李雷笑着说："你上床去睡。"说着他就铺床。"天亮你就得走。"', ["好吧，", "你上床去睡。", "天亮你就得走。"]),
                ('"我真傻，真的，"她抬起眼睛说。"我只知道下雪。"', ["我真傻，真的，", "我只知道下雪。"]),
                ('他走了。"我知道，"她说。他又回来了。"坐吧。"', ["我知道，", "坐吧。"]),
                ('"はい、"と彼は言った。"もう帰ります。"と彼女が答えた。', ["はい、", "もう帰ります。"]),
                ('大混乱です。"負けるな！"――こういう声の中で、"弾け！"とわめいた。', ["負けるな！", "弾け！"])):
            with self.subTest(text=text):
                self.assertEqual(spoken, [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_colon_before_a_chinese_nested_quote_opens_it(self):
        text = '"他对我说："走吧。"我就走了。"她说。'
        self.assertEqual(['他对我说："走吧。"我就走了。'],
                         [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_raw_bounds_ignore_by_shape_verse_nested_extension(self):
        text = '"He said to me," so I left." yes\n"She went home.\n"No."'
        self.assertEqual(
            ['He said to me,', ' yes\n', 'No.'],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes", strip_edges=False)],
        )

    def test_glued_dash_ellipsis_period_and_footnote_closers_keep_outer_speech(self):
        for speech, suffix in (
            ('He said, "Step back."—"No!" I replied, "Stay here." So he did.', ''),
            ('She whispered, "Wait."… And I heard "Come now!"… So I ran.', ''),
            ('He called it "good". Next he met "folks". On we went.', ''),
            ('He cried, "My father!" like an actor.', '30'),
        ):
            with self.subTest(speech=speech, suffix=suffix):
                self.assertEqual(get_speeches(f'"{speech}"{suffix}'), [speech])
        # A glued ellipsis before a word still opens speech.
        self.assertEqual(get_speeches('He muttered"...no more."'), ['...no more.'])

    def test_glued_opener_carries_a_continued_speech_across_blank_lines(self):
        first = 'put your instruments away. They call it "gold"—or worse!'
        second = 'This is the rest of what I came to tell you.'
        text = PAD + f'"Well"—he turned to me—"{first}\n\n"{second}"\n\n' + PAD
        first_lo = len(PAD)
        first_hi = first_lo + len(f'"Well"—he turned to me—"{first}\n\n"{second}"')
        got = [text[a:b] for a, b in spoken_spans(text, "paired_quotes") if first_lo <= a < first_hi]
        self.assertEqual(got, ["Well", f'{first}\n\n"{second}'])

    def test_a_lost_space_after_a_closing_mark_does_not_swap_speech_and_narration(self):
        for words, tag in (("Go home,", "he said."), ("Go home.", "He left."), ("Really?", "she said."),
                           ("I never—", "he said."), ("Oh, Will,", "murmured Ann, but she got in.")):
            with self.subTest(words=words):
                text = f'"{words}"{tag}\n\n"Why?" she asked. "I like it here."'
                self.assertEqual([words, "Why?", "I like it here."],
                                 [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_lost_space_before_a_tag_keeps_both_halves_of_the_speech(self):
        self.assertEqual(["Go home,", "and rest."],
                         [text[a:b] for text in ('"Go home,"he said, "and rest."',)
                          for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_mark_between_two_dashes_can_open_or_close(self):
        for first, last in (("It was nothing--", "— Come down."), ("I was there—", "… But we left."),
                            ("I thought…", "no more.")):
            with self.subTest(first=first):
                text = PAD + f'"{first}"—he stopped—"{last}"\n\n' + PAD
                got = [text[a:b] for a, b in spoken_spans(text, "paired_quotes")]
                self.assertIn(first, got)
                self.assertIn(last, got)

    def test_three_marks_in_a_row_close_three_quotations(self):
        speech = "'What is \"Salt\" but a word? All were \"good.\"'"
        text = f'"{speech}"\n\n"Well, I laughed," said Ben.'
        self.assertEqual([speech, "Well, I laughed,"],
                         [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_dash_after_a_question_or_a_call_keeps_the_outer_speech(self):
        for stop in "?!":
            with self.subTest(stop=stop):
                text = f'"When he cries, "Let us fly{stop}"—you know—they stop him." Ada sat down.'
                self.assertEqual([f'When he cries, "Let us fly{stop}"—you know—they stop him.'],
                                 [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_the_chunk_cutter_can_read_raw_bounds_in_damaged_text(self):
        # A saved book is recognised by cutting its script again. A new reading
        # of the straight marks must not move those cuts.
        from dialogue_spans import get_other_speech_spans
        from project import get_chunk_quotations
        for text, expected, chunk_expected in (
                ('Why" “\n" go\n"Why', [], [(3, 8)]),
                ('" go\n"“ ",\n, go', [(7, 15)], [(0, 6), (6, 15)])):
            self.assertEqual(expected, get_other_speech_spans(text, "paired_quotes", by_shape=False), text)
            self.assertEqual(chunk_expected, get_chunk_quotations(text, 200), text)

    def test_a_note_in_brackets_after_a_closer_keeps_a_continued_speech(self):
        for note in ("[4]", "[a]", "*", "12"):
            with self.subTest(note=note):
                text = (f'"We went to the house."{note} It was old.\n'
                        '"I came to the river and I waited.\n"Nobody was there."')
                self.assertEqual(["We went to the house.",
                                  'I came to the river and I waited.\n"Nobody was there.'],
                                 [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_note_after_two_closers_keeps_both_speeches(self):
        text = '"I told him, "Go home!""[4]\n\n"And did he go?" said Ann.'
        self.assertEqual(['I told him, "Go home!"', "And did he go?"],
                         [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_long_run_of_marks_is_read_in_linear_time(self):
        # Measure growth over a deterministic sample of the 753 1-3 sign
        # straight-quote patterns (4x input size: linear ~4x, quadratic ~16x).
        import itertools
        import time

        alphabet = ('"', "\u2014", "-", ".", ",", "\u2026", "(", "a", " ", "'",
                    "[", "1", "_", "\n", "/", "\u300d")
        all_753 = [
            "".join(pat)
            for length in (1, 2, 3)
            for pat in itertools.product(alphabet, repeat=length)
            if '"' in pat
        ]
        self.assertEqual(753, len(all_753))
        sample = list(dict.fromkeys(
            ['\u2014"', '"/', '"[', '\n\n"', '\u2014"-', '\u2014"/'] + all_753[::10]
        ))

        def measure(size):
            total = 0.0
            worst = 0.0
            worst_pat = ""
            for unit in sample:
                text = (unit * (size // len(unit) + 1))[:size]
                began = time.process_time()
                spoken_spans(text, "paired_quotes")
                elapsed = time.process_time() - began
                total += elapsed
                if elapsed > worst:
                    worst = elapsed
                    worst_pat = unit
            return total, worst, worst_pat

        # Other work on the machine can only make a run look slower, so one good
        # run of three proves the growth.
        for _ in range(3):
            small_total, _small_worst, _ = measure(1000)
            large_total, large_worst, worst_pat = measure(4000)
            if large_total < 8.0 * max(small_total, 0.04) and large_worst < 0.25:
                break
        self.assertLess(
            large_total,
            8.0 * max(small_total, 0.04),
            f"super-linear growth across {len(sample)}/753 patterns: "
            f"1k={small_total:.3f}s 4k={large_total:.3f}s worst={worst_pat!r} ({large_worst:.3f}s)",
        )
        self.assertLess(
            large_worst,
            0.25,
            f"slow pattern {worst_pat!r} took {large_worst:.3f}s at 4000 chars",
        )
        # Also verify linear growth on the all-reopen / mostly-neutral patterns at 2k vs 8k.
        for unit in ('\n\n"', '\n"\n', '\u2014"', '"好\n', '好"好，', '"好。"\n\n好。\n\n'):
            for _ in range(3):
                began = time.process_time()
                spoken_spans((unit * (2000 // len(unit) + 1))[:2000], "paired_quotes")
                t2 = time.process_time() - began
                began = time.process_time()
                spoken_spans((unit * (8000 // len(unit) + 1))[:8000], "paired_quotes")
                t8 = time.process_time() - began
                if t8 < 8.0 * max(t2, 0.015):
                    break
            self.assertLess(
                t8,
                8.0 * max(t2, 0.015),
                f"super-linear growth on {unit!r}: 2k={t2:.3f}s 8k={t8:.3f}s",
            )

    def test_unspaced_cjk_note_marks_comma_dashes_and_inner_space_stay_intact(self):
        cases = (
            ('"高塔在春天倒了。"[4]向导停下脚步。"没有人受伤。"12', ["高塔在春天倒了。", "没有人受伤。"]),
            ('"高塔在春天倒了。"4向导停下脚步。"没有人受伤。"12', ["高塔在春天倒了。", "没有人受伤。"]),
            ('"高塔在春天倒了。"*向导停下脚步。"没有人受伤。"', ["高塔在春天倒了。", "没有人受伤。"]),
            ('他看了看日历。"4月1日出发。"他说。', ["4月1日出发。"]),
            ('"好吧，"——他说——"我们走吧。"', ["好吧，", "我们走吧。"]),
            ('"待って、"――彼女が叫んだ――"まだ早い。"', ["待って、", "まだ早い。"]),
            ('"塔は春に崩れた。"[4]案内人は黙った。"けが人はいなかった。"12', ["塔は春に崩れた。", "けが人はいなかった。"]),
            ('但是"差不多 "的事實又發生了，因爲他根據了他的"差不多說"，', ["差不多", "差不多說"]),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(expected, [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_japanese_single_newline_lost_closer_does_not_invert_following_narration(self):
        text = (
            '"今夜ここへ来た"\n'
            '"一人なのか"\n'
            '"いいや\n'
            '彼は"それじゃ駄目だ"\n'
            '"もう九時だ"と時計を見て言ったが"灯りを消せ"\n'
            'おれは机の上の灯りを消して黙って待った。\n'
            '"来たぞ"と小声で言ったが"静かにしろ"と答えた\n'
            '"よし"と言った"待て"'
        )
        got = [text[a:b] for a, b in spoken_spans(text, "paired_quotes")]
        self.assertIn("それじゃ駄目だ", got)
        self.assertIn("もう九時だ", got)
        self.assertIn("灯りを消せ", got)
        self.assertIn("来たぞ", got)
        self.assertFalse(any("彼は" in span or "時計を見て" in span or "机の上の灯り" in span for span in got), got)

    def test_doubled_opening_mark_skips_duplicate_while_keeping_real_nested_start(self):
        for text, expected in (
            ('""And so I went home," he said.\n\n"Why?" she asked.', ["And so I went home,", "Why?"]),
            ('""And so I went home," he said. She frowned. "Why?"', ["And so I went home,", "Why?"]),
            ('Clara looked up and said: ""Bring the lantern."\nTom answered: "I have it ready."',
             ["Bring the lantern.", "I have it ready."]),
            ('""Never!" he cried." She sighed. "Oh."', ['"Never!" he cried.', "Oh."]),
        ):
            with self.subTest(text=text):
                self.assertEqual(expected, [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_hindi_danda_and_arabic_semicolon_closers_stay_intact(self):
        for text, expected in (
            ('"मीनार गिर गई।"[4] गाइड रुका। "कोई चोट नहीं।" उसने कहा।', ["मीनार गिर गई।", "कोई चोट नहीं।"]),
            ('"रास्ता साफ है।"—मीरा ने कहा—"चलो चलते हैं।"', ["रास्ता साफ है।", "चलो चलते हैं।"]),
            ('"الطريق مفتوح؛" قالت سلمى. "لنمض الآن."', ["الطريق مفتوح؛", "لنمض الآن."]),
            ('"انتظر!"—صاحت—"ليس بعد."', ["انتظر!", "ليس بعد."]),
        ):
            with self.subTest(text=text):
                self.assertEqual(expected, [text[a:b] for a, b in spoken_spans(text, "paired_quotes")])

    def test_a_paragraph_that_starts_on_a_stop_is_part_of_the_speech(self):
        for start in (".45 men came", "?Quick as the squadrons fell"):
            with self.subTest(start=start):
                speech = f'{start}.\n\n"We ran.'
                self.assertEqual(get_speeches(f'"{speech}"'), [speech])

    def test_wrapped_nested_quote_after_full_stop_keeps_outer_speech_in_blank_line_text(self):
        speech = (
            'The officer gave evidence against me. "Limping badly," he\n'
            'said. "It was not," I replied, and the doctor bore me out.\n'
            '"The horse was well treated," he said.'
        )
        self.assertEqual(get_speeches(f'"{speech}"'), [speech])

    def test_single_newline_speaker_turn_after_full_stop_stays_separate(self):
        text = '"Good day.\n"Hello."\nThen he left."'
        self.assertEqual(
            ['Good day.\n"Hello.'],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
        )

    def test_mid_paragraph_line_break_before_narration_is_not_a_shared_closer(self):
        text = '"He cried, "Go!"\nThen he ran away.\n\nShe wept.'
        self.assertEqual(
            ["Go!"],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
        )

    def test_paragraph_start_after_blank_line_is_not_a_soft_wrap(self):
        text = (
            '"Good." "He went on, then waited.\n'
            'Then he walked on. "Fine." "Good."\n'
            'She paused\n\n'
            '"He said:" " She paused'
        )
        # Only the last mark stays unread. With `He went on` as narration two did.
        self.assertEqual(
            ["Good.", 'He went on, then waited.\nThen he walked on. "Fine." "Good."\nShe paused\n\n"He said:'],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
        )

    def test_verse_nested_first_line_requires_words_before_line_break(self):
        text = '"Come back!" "\n"Tom waited\n"Yes," he said."'
        self.assertEqual(
            ["Come back!", 'Tom waited\n"Yes," he said.'],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
        )

    def test_hard_wrapped_cjk_opener_keeps_neutral_shape(self):
        text = '"Go." 他寫著是"\n賈氏宗祠" "No."'
        self.assertEqual(
            ["Go.", "賈氏宗祠", "No."],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
        )

    def test_skip_tie_step_avoids_swallowing_following_broken_line(self):
        text = '"No." "He said to me,\n\n"Then he left.\n"She asked " "She asked'
        # The speech runs on over both lines that open with a mark.
        self.assertEqual(
            ["No.", 'He said to me,\n\n"Then he left.\n"She asked'],
            [text[a:b] for a, b in spoken_spans(text, "paired_quotes")],
        )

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
        # 爸爸说 is a real tag after a closing mark, so no word list can refuse it.
        for line in ("你不要急，慢慢说。", "老师在等，快点回答！", "外面太吵，出去说。",
                     "吃完饭，晚上说。", "这件事，爸爸说。"):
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

    def test_step_1_keeps_a_speech_whose_paragraph_ends_on_such_words(self):
        for line in ("晚上说。", "爸爸说。", "頭頭是道。", "趕快回答。"):
            for opener, closer in ('""', "“”", "「」"):
                with self.subTest(line=line, opener=opener):
                    first, last = f"你先坐下，别急……{line}", "天黑以前我们一定要走。"
                    text = (f"{opener}早上好。{closer}李雷说。\n\n{opener}{first}\n\n"
                            f"{opener}{last}{closer}他站了起来。")
                    analysis = next(iter(iter_chunk_quote_analyses([text])))
                    self.assertFalse(analysis.get("auto_quote_unverified"))
                    self.assertFalse(analysis.get("unverified_quote_split"))
                    rows = [dict(type=kind, text=words) for kind, words in (
                        ("SPOKEN", "早上好。"), ("NARRATOR", "李雷说。"), ("NARRATOR", first),
                        ("SPOKEN", last), ("NARRATOR", "他站了起来。"))]
                    self.assertFalse(validate_segment_quality(text, rows, quote_analysis=analysis)["passed"])


if __name__ == "__main__":
    unittest.main()
