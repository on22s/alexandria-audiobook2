import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import compare_attribution_arms as compare
import speech_policy
import speech_text


class RepeatedWorkEfficiencyTests(unittest.TestCase):
    def test_actual_comparison_cli_aligns_once_and_preserves_saved_report(self):
        left = [None, {'speaker': 'A', 'text': 'Hello'},
                {'speaker': 'A', 'text': 'Repeated'}, {'speaker': 'B', 'text': 'Repeated'},
                {'speaker': 'B', 'text': 'Goodbye'}]
        right = [{'speaker': 'C', 'text': 'hello'}, {'speaker': 'A', 'text': 'Repeated'},
                 {'speaker': 'B', 'text': 'Repeated'}, {'speaker': 'B', 'text': 'Goodbye'},
                 {'speaker': 'C', 'text': 'Unmatched'}]
        pairs, coverage = compare.align_arms(left, right)
        rows = compare.find_disagreements(left, right, pairs=pairs)
        expected = dict(entries_arm_a=len(left), entries_arm_b=len(right),
                        aligned=len(pairs), alignment_coverage=round(coverage, 4),
                        comparison_eligible=False,
                        disagreement_count=len(rows), sample=compare.sample_disagreements(rows, 1, 11))
        with tempfile.TemporaryDirectory() as tmp:
            a, b, output = [Path(tmp, name) for name in ('a.json', 'b.json', 'report.json')]
            a.write_text(json.dumps(left)); b.write_text(json.dumps(right))
            with patch('sys.argv', ['compare', str(a), str(b), '--size', '1', '--seed', '11', '--output', str(output)]), \
                 patch.object(compare, 'align_arms', wraps=compare.align_arms) as align, contextlib.redirect_stdout(io.StringIO()):
                compare.main()
            self.assertEqual(expected, json.loads(output.read_text()))
            self.assertEqual(1, align.call_count)

    def test_emoji_replacement_and_count_use_one_regex_pass(self):
        for text, expected in [('ordinary text', ('ordinary text', 0)),
                               ('😀😀 hi 😀😀😀', (speech_policy.SCENE_BREAK_MARKER+'hi '+speech_policy.SCENE_BREAK_MARKER, 2)),
                               ('one 😀 emoji', ('one 😀 emoji', 0))]:
            with self.subTest(text=text):
                regex = Mock(wraps=speech_policy._EMOJI_RUN)
                with patch.object(speech_policy, '_EMOJI_RUN', regex):
                    observed = speech_policy.strip_emoji_dividers(text)
                self.assertEqual(expected, observed)
                self.assertEqual(1, len(regex.method_calls))

    def test_spoken_text_spacing_is_linear_on_long_space_runs(self):
        """A long space run without punctuation must not backtrack quadratically (#3926)."""
        for source, expected in (
            ('Hello   , world   !', ('Hello, world!', 2)),
            ('Normal , prose.', ('Normal, prose.', 1)),
            ('a\t  ; b  ? c', ('a; b? c', 2)),
            ('   no punctuation', ('   no punctuation', 0)),
        ):
            with self.subTest(source=source):
                self.assertEqual(expected, speech_policy.get_spoken_text_spacing(source))

    def test_long_rows_of_signs_and_spaces_take_linear_time(self):
        """Twice the text may take twice the time. On quadratic rules it takes four times as long (#3926)."""
        spoken = speech_text.normalize_for_speech
        inline = speech_policy.get_inline_sign_text
        for rule, text in (
            (speech_policy.get_spoken_text_spacing, 'a{}b'), (spoken, 'He left.{}x'), (inline, '♪{}la'),
            *((inline, row) for row in ('_a! _ ', 'a. ─── ', '“a! ─── ', '“', 'a. ⭐⭐ B', '⭐ ', '❤️ ', '○', '█ a ', '* a ', '. ')),
            (spoken, '⭐ '), (spoken, '🧙\u200d'),
        ):
            with self.subTest(rule=rule.__name__, text=text):
                seconds = []
                for size in (4000, 8000, 16000):
                    long_text = text.format(' ' * size) if '{}' in text else 'He left. ' + text * (size // len(text)) + 'x'
                    times = []
                    for _ in range(3):
                        started = time.process_time()
                        rule(long_text)
                        times.append(time.process_time() - started)
                    seconds.append(min(times))
                self.assertLess(seconds[2], 8 * seconds[0] + 0.05, seconds)
