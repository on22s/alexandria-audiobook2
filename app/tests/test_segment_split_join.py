"""Real Step 1 retries, joins and saved progress with synthetic provider replies."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import generate_script as gs
import three_pass_generate as tp


def narrator(text):
    return {"type": "NARRATOR", "text": text}


def spoken(text):
    return {"type": "SPOKEN", "text": text}


def paragraph(word, count):
    return " ".join(f"{word} {i} fell." for i in range(count))


class SegmentSplitJoinTests(unittest.TestCase):
    left = paragraph("Tile", 34)
    first = paragraph("Bolt", 16)
    last = paragraph("Star", 17)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = str(Path(directory.name) / "book.json")
        logs = patch.object(gs, "get_response_log_path", return_value=self.output + ".log")
        logs.start()
        self.addCleanup(logs.stop)
        self.sent = []

    def run_segment(self, source, replies, mode="auto", **limits):
        def create(**request):
            self.sent.append(request)
            rows, reasoning = next(responses)
            message = SimpleNamespace(content=json.dumps(rows) if rows else '[{"type":',
                                      reasoning_content="x" * (4 * reasoning))
            choice = SimpleNamespace(message=message, finish_reason="stop" if rows else "length")
            return SimpleNamespace(choices=[choice], usage=None)

        responses = iter(replies)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        params = gs.LLMGenParams(segmentation=mode, temperature=0, structured_output="off",
                                 api_retry_limit=0, **limits)
        # Interrupt after the real Step 1 save, before assigning any speakers.
        with patch.object(tp, "get_deterministic_named_entry", side_effect=InterruptedError):
            tp.run_three_pass(client, "fixture", source, params, 6000, output_path=self.output)

    def checkpoint(self):
        return tp.load_generation_delta_checkpoint(tp.three_pass_checkpoint_path(self.output))

    def test_restore_only_missing_dividers_and_resume_the_saved_join(self):
        left = self.left + " The sign read 「Closed today.」"
        right = self.first + "\n\n■\n\n" + self.last + "\n\n◆\n\nNight fell."
        source = left + "\n\n" + right
        self.assertEqual([left, right], tp.split_failed_chunk(source))
        rows = [narrator(self.first), narrator(self.last), narrator("◆"), narrator("Night fell.")]
        with self.assertRaises(InterruptedError):
            self.run_segment(source, [(None, 0), ([narrator(left)], 0), (rows, 0)])
        saved = self.checkpoint()
        expected = [narrator(left), rows[0], narrator("■"), *rows[1:]]
        self.assertEqual(expected, saved["segmented"])
        self.assertEqual(["adaptive_split"], saved["resolutions"])
        self.assertEqual([len(expected)], saved["segment_chunk_counts"])
        self.assertEqual(3, len(self.sent))
        with self.assertRaises(InterruptedError):
            self.run_segment(source, [])
        self.assertEqual(3, len(self.sent))
        self.assertEqual(expected, self.checkpoint()["segmented"])

    def test_separate_a_default_speech_merged_with_the_following_narration(self):
        left = self.left + " She called “Wait—“\n\n“Stay,” he said."
        lead = "Nobody in our house could ever say"
        tail = self.first + " " + self.last
        right = lead + " “sorry” and mean it.\n\n“Walk with me...” " + tail
        source = left + "\n\n" + right
        self.assertEqual([left, right], tp.split_failed_chunk(source))
        first = [narrator(self.left + " She called"), spoken("Wait—"), spoken("Stay,"), narrator("he said.")]
        second = [narrator(lead), spoken("sorry"), narrator("and mean it."), narrator("Walk with me... " + tail)]
        with self.assertRaises(InterruptedError):
            self.run_segment(source, [(None, 0), (first, 0), (second, 0)])
        self.assertEqual(3, len(self.sent))
        self.assertEqual(first + second[:-1] + [spoken("Walk with me..."), narrator(tail)],
                         self.checkpoint()["segmented"])

    def test_duplicate_across_seam_still_fails_and_names_both_edges(self):
        duplicate = [narrator("Brightest"), narrator("Moonlight")]
        left = self.left + " Brightest Moonlight"
        right = self.first + " " + self.last
        source = left + "\n\n" + right
        replies = [(None, 0), ([narrator(self.left), *duplicate], 0), ([*duplicate, narrator(right)], 0)]
        with self.assertRaisesRegex(RuntimeError, "source_unsupported_duplicate"):
            self.run_segment(source, replies, mode="llm")
        failed = self.checkpoint()["failed"]
        self.assertEqual(["accepted", "accepted"], [a["outcome"] for a in failed["attempts"][-2:]])
        self.assertEqual("recombination_rejected", failed["stop_reason"])
        self.assertEqual([{"left_end": len(left), "right_start": source.index(right),
                           "failure_codes": ["source_unsupported_duplicate"]}], failed["split_seams"])

    def test_reasoning_retry_grows_once_on_the_same_chunk_and_obeys_limits(self):
        source = " ".join(f"word{i}" for i in range(399))
        context = 16384
        for bound, available, expected in ((4096, None, 3131), (1700, None, 1700), (1197, None, 1197),
                                           (4096, 1500, 1500), (4096, 1197, 1197)):
            with self.subTest(bound=bound, available=available):
                if available:
                    context = tp.get_prompt_token_estimate(self.sent[0]["messages"]) + 512 + available
                self.sent.clear()
                Path(tp.three_pass_checkpoint_path(self.output)).unlink(missing_ok=True)
                replies = [(None, 967), ([narrator(source)], 0)]
                with self.assertRaises(InterruptedError if expected > 1197 else RuntimeError):
                    self.run_segment(source, replies, mode="llm", context_length=context,
                                     hard_max_tokens=bound)
                self.assertEqual([1197, expected] if expected > 1197 else [1197],
                                 [call["max_tokens"] for call in self.sent])
                if expected > 1197:
                    self.assertEqual(self.sent[0]["messages"], self.sent[1]["messages"])
                    self.assertEqual(["clean"], self.checkpoint()["resolutions"])
                else:
                    self.assertEqual("token_budget_exhausted", self.checkpoint()["failed"]["stop_reason"])

    def test_second_truncated_trace_does_not_buy_another_escalation(self):
        with self.assertRaises(RuntimeError):
            self.run_segment("Rain fell.", [(None, 700), (None, 1400)], mode="llm",
                             context_length=16384)
        self.assertEqual([512, 1912], [call["max_tokens"] for call in self.sent])
        self.assertEqual("token_budget_exhausted", self.checkpoint()["failed"]["stop_reason"])
