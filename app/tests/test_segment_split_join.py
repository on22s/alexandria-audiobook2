"""Real Step 1 retries, joins and saved progress with synthetic provider replies."""
import json
from contextlib import ExitStack
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import generate_script as gs
import three_pass_generate as tp
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY
import sylphiette_segment_step
import badigadi_artifacts
import badigadi_llm
import generate_script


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
        stack = ExitStack()
        stack.enter_context(patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=self.output + ".log"))
        self.addCleanup(stack.close)
        self.sent = []

    def run_segment(self, source, replies, mode="auto", **limits):
        def create(**request):
            self.sent.append(request)
            reply = next(responses)
            if isinstance(reply, Exception):
                raise reply
            rows, reasoning = reply
            message = SimpleNamespace(content=json.dumps(rows) if rows else '[{"type":',
                                      reasoning_content="x" * (4 * reasoning))
            choice = SimpleNamespace(message=message, finish_reason="stop" if rows else "length")
            return SimpleNamespace(choices=[choice], usage=None)

        responses = iter(replies)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        params = gs.LLMGenParams(segmentation=mode, temperature=0, structured_output="off",
                                 api_retry_limit=0, **limits)
        # Interrupt after the real Step 1 save, before assigning any speakers.
        with patch_family(THREE_PASS_FAMILY, "get_deterministic_named_entry", side_effect=InterruptedError):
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

    def test_restore_standalone_dividers_at_part_edges_and_between_rows(self):
        left = self.left + " The sign read 「Closed today.」"
        for divider, position in (("■", 0), ("■", 2), ("* * *", 1), ("◇ ◇ ◇", 1)):
            with self.subTest(divider=divider, position=position):
                Path(tp.three_pass_checkpoint_path(self.output)).unlink(missing_ok=True)
                lines = [self.first, self.last]
                rows = [narrator(line) for line in lines]
                lines.insert(position, divider)
                right = "\n\n".join(lines)
                source = left + "\n\n" + right
                self.assertEqual([left, right], tp.split_failed_chunk(source))
                with self.assertRaises(InterruptedError):
                    self.run_segment(source, [(None, 0), ([narrator(left)], 0), (rows, 0)])
                saved = self.checkpoint()
                self.assertEqual([narrator(line) for line in [left, *lines]], saved["segmented"])
                self.assertEqual(["adaptive_split"], saved["resolutions"])

    def test_divider_repair_requires_whole_lines_and_rejects_the_entire_bad_gap(self):
        rows = [narrator("Rain fell."), narrator("Snow fell.")]
        for part in ("■ Rain fell.\nSnow fell.", "Rain fell.\nSnow fell. ■",
                     "Rain fell.\n■\nSnow fell.\n◆\nThe door shut.",
                     "Rain fell.\nBolt drew ◇ here.\nSnow fell."):
            with self.subTest(part=part):
                self.assertEqual(rows, sylphiette_segment_step._restore_split_dividers(part, rows))

    def test_missing_prose_still_refuses_and_records_chunk_relative_seams(self):
        left = self.left + " The sign read 「Closed today.」"
        right = self.first + "\n\nThe door shut.\n\n" + self.last
        inner = left + "\n\n" + right
        self.assertEqual([left, right], tp.split_failed_chunk(inner))
        for prefix in ("", paragraph("Moon", 75)):
            with self.subTest(nested=bool(prefix)):
                Path(tp.three_pass_checkpoint_path(self.output)).unlink(missing_ok=True)
                source = inner
                replies = [(None, 0), ([narrator(left)], 0), ([narrator(self.first), narrator(self.last)], 0)]
                if prefix:
                    source = prefix + "\n\n" + inner
                    self.assertEqual([prefix, inner], tp.split_failed_chunk(source))
                    replies = [(None, 0), ([narrator(prefix)], 0), *replies]
                with self.assertRaisesRegex(RuntimeError, "quote_region_misclassified"):
                    self.run_segment(source, replies)
                failed = self.checkpoint()["failed"]
                self.assertEqual("recombination_rejected", failed["stop_reason"])
                self.assertEqual(["accepted", "accepted"], [a["outcome"] for a in failed["attempts"][-2:]])
                self.assertEqual([{"left_end": source.index(left) + len(left), "right_start": source.index(right),
                                   "failure_codes": ["quote_region_misclassified"]}], failed["split_seams"])

    def test_split_speech_requires_parent_pair_and_verbatim_tail(self):
        part = "“Wait.” Rain fell."
        end = part.index("”")
        start = 13
        pair = (start, start + end, "“")
        crossing = [{"code": "crosses_quote_boundary", "entry_number": 1}]

        def repair(pairs, row, *, role="SPOKEN", findings=crossing, text=part):
            reading = {"auto_quote_defaults": [(0, end, role)]}
            return sylphiette_segment_step._repair_split_join([text], [(start, reading, [row])],
                                         {"outer_quote_pairs": pairs}, findings)

        merged = narrator("Wait. Rain fell.")
        self.assertEqual([spoken("Wait."), narrator("Rain fell.")], repair([pair], merged))
        self.assertEqual([merged], repair([], merged))
        changed = narrator("Wait. Snow fell.")
        self.assertEqual([changed], repair([pair], changed))
        self.assertEqual([merged], repair([pair], merged, role="NARRATOR"))
        self.assertEqual([merged], repair([pair], merged, findings=[]))
        speech = spoken(merged["text"])
        self.assertEqual([speech], repair([pair], speech))
        self.assertEqual([merged], repair([pair], merged, text=part + " Wait."))
        wrong = narrator("Stay. Rain fell.")
        self.assertEqual([wrong], repair([pair], wrong))

    def test_refuse_two_speeches_or_preceding_narration_in_one_row(self):
        left = self.left + " She called “Wait—“\n\n“Stay,” he said."
        first = [narrator(self.left + " She called"), spoken("Wait—"), spoken("Stay,"), narrator("he said.")]
        lead = "Nobody in our house could ever say"
        tail = self.first + " " + self.last
        for continuation, merged in (
                ("and mean it.\n\n“Walk with me...” “Run now.” ", ["and mean it.", "Walk with me... Run now. " + tail]),
                ("and mean it. “Walk with me...” ", ["and mean it. Walk with me... " + tail])):
            with self.subTest(continuation=continuation):
                Path(tp.three_pass_checkpoint_path(self.output)).unlink(missing_ok=True)
                right = lead + " “sorry” " + continuation + tail
                source = left + "\n\n" + right
                self.assertEqual([left, right], tp.split_failed_chunk(source))
                second = [narrator(lead), spoken("sorry"), *map(narrator, merged)]
                with self.assertRaisesRegex(RuntimeError, "crosses_quote_boundary"):
                    self.run_segment(source, [(None, 0), (first, 0), (second, 0)])
                failed = self.checkpoint()["failed"]
                self.assertEqual("recombination_rejected", failed["stop_reason"])
                self.assertEqual(["crosses_quote_boundary"], failed["split_seams"][0]["failure_codes"])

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

    def test_first_truncation_after_quality_failure_uses_run_allowance(self):
        source = " ".join(f"word{i}" for i in range(399))
        incomplete = [narrator(" ".join(source.split()[:200]))]
        for earlier, truncated, expected in ((300, 967, 3131), (1100, 400, 2297)):
            with self.subTest(earlier=earlier):
                Path(tp.three_pass_checkpoint_path(self.output)).unlink(missing_ok=True)
                self.sent.clear()
                replies = [(incomplete, earlier), (None, truncated), ([narrator(source)], 0)]
                with self.assertRaises(InterruptedError):
                    self.run_segment(source, replies, mode="llm", context_length=16384)
                self.assertEqual([1197, 1197, expected], [call["max_tokens"] for call in self.sent])
                self.assertEqual(["clean"], self.checkpoint()["resolutions"])

    def test_earlier_chunk_sets_the_next_chunks_retry_ceiling(self):
        first = " ".join(f"word{i}" for i in range(399))
        second = " ".join(f"line{i}" for i in range(399))
        source = first + "\n\n" + second
        self.assertEqual([first, second], gs.split_into_chunks(source, max_size=6000))
        replies = [(None, 900), ([narrator(first)], 0), (None, 600), ([narrator(second)], 0)]
        with self.assertRaises(InterruptedError):
            self.run_segment(source, replies, mode="llm", max_tokens=2100, context_length=16384)
        # The first trace gives both calls a ceiling of 1197 + 1800.
        self.assertEqual([1197, 2997, 2100, 2997], [call["max_tokens"] for call in self.sent])
        self.assertEqual([narrator(first), narrator(second)], self.checkpoint()["segmented"])

    def test_operator_resume_does_not_grant_a_second_learned_increase(self):
        replies = [(None, 700), TimeoutError("timeout"), (None, 1400)]
        with patch_family((badigadi_llm, generate_script), 'pause_for_operator', return_value=True) as pause:
            with self.assertRaises(RuntimeError):
                self.run_segment("Rain fell.", replies, mode="llm", context_length=16384,
                                 on_api_exhaustion="pause")
        pause.assert_called_once()
        self.assertEqual([512, 1912, 1912], [call["max_tokens"] for call in self.sent])
        self.assertEqual("token_budget_exhausted", self.checkpoint()["failed"]["stop_reason"])

    def test_operator_resume_before_any_truncation_keeps_learned_growth(self):
        replies = [TimeoutError("timeout"), (None, 700), ([narrator("Rain fell.")], 0)]
        with patch_family((badigadi_llm, generate_script), 'pause_for_operator', return_value=True) as pause, \
                self.assertRaises(InterruptedError):
            self.run_segment("Rain fell.", replies, mode="llm", context_length=16384,
                             on_api_exhaustion="pause")
        pause.assert_called_once()
        self.assertEqual([512, 512, 1912], [call["max_tokens"] for call in self.sent])
        self.assertEqual([narrator("Rain fell.")], self.checkpoint()["segmented"])
