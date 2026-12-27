"""Every long step of the Preparer reports real progress, because the batch stops a silent worker (#3944)."""
from collections import deque
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import alexandria_batch_processor as batch
from tests.test_preparer_run_state import preparer
from tests.refactor_patch_helpers import patch_family
import zanoba_preparer_annotation
import zanoba_preparer_runtime
import zanoba_preparer_transcription

# Stands in for whisper-cli: it prints a word for every minute of a book of two hours, and waits before each hour
# until the Preparer has reported the progress so far.
WHISPER_CPP = '''
import json, os, sys, time
output, seen = sys.argv[sys.argv.index("--output-file") + 1], os.environ["PROGRESS_SEEN"]
for minute in range(1, 121):
    if minute in (31, 91):
        while not os.path.exists(f"{seen}{minute - 1}"):
            time.sleep(.01)
    print(f"[{(minute - 1) // 60:02}:{(minute - 1) % 60:02}:00.000 --> {minute // 60:02}:{minute % 60:02}:00.320]   word", flush=True)
if "loudly" in os.environ.get("PROGRESS_END", ""):
    print("no memory left", file=sys.stderr)
if "fails" in os.environ.get("PROGRESS_END", ""):
    sys.exit(3)
with open(output + ".json", "w") as file:
    json.dump({"result": {"language": "en"}, "transcription": [{"text": "word", "offsets": {"from": 0, "to": 320}}]}, file)
'''


class ProgressOutputTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_whisper_cpp(self, end=""):
        """Run the real step with a stand-in program that goes on only after the log has its progress."""
        script, seen, lines = self.root / "whisper.py", self.root / "seen", []
        script.write_text(WHISPER_CPP, encoding="utf-8")

        def info(message):
            lines.append(message)
            for minutes, shown in ((30, "30m 0s of 2h 0m"), (90, "1h 30m of 2h 0m")):
                if shown in message:
                    Path(f"{seen}{minutes}").touch()

        class LongAudio:
            def __len__(self):
                return 2 * 3600 * 16000

        real_start = preparer.start_owned_subprocess
        with patch.object(zanoba_preparer_transcription, "get_whisper_cpp_model", return_value="model.bin"), \
                patch.object(preparer.sf, "write"), patch.object(preparer.logger, "info", info), \
                patch.dict(os.environ, {"PROGRESS_SEEN": str(seen), "PROGRESS_END": end}), \
                patch.object(zanoba_preparer_transcription, "WHISPER_CPP_SILENCE_LIMIT_SECONDS", 20), \
                patch.object(zanoba_preparer_transcription, "WHISPER_CPP_WATCHDOG_INTERVAL_SECONDS", 1), \
                patch.object(zanoba_preparer_transcription, "start_owned_subprocess", lambda command, **options: real_start(
                    [sys.executable, str(script), *command[1:]], **options)):
            try:
                return preparer.transcribe_with_whisper_cpp(LongAudio(), "en"), lines
            except RuntimeError as error:
                return error, lines

    def test_whisper_cpp_reports_its_progress_while_it_works(self):
        (words, language), lines = self.run_whisper_cpp()
        self.assertEqual(("en", ["word"]), (language, [word["word"].strip() for word in words]))
        progress = [line for line in lines if "transcribed" in line]
        self.assertEqual(12, len(progress), progress)  # Two hours, one line for each ten minutes.
        self.assertIn("2h 0m of 2h 0m transcribed", progress[-1])

    def test_a_failure_of_whisper_cpp_without_a_message_still_shows_its_last_output(self):
        error, lines = self.run_whisper_cpp("fails")
        self.assertIn("exited with code 3", str(error))
        self.assertIn("--> 02:00:00.320]", str(error))
        self.assertIn("transcribed", lines[-1])
        error, _ = self.run_whisper_cpp("fails loudly")
        self.assertIn("exited with code 3: no memory left", str(error))

    def test_whisper_cpp_lines_without_new_progress_are_not_reported(self):
        """A program that repeats itself has no progress, so the log must stay silent."""
        lines, last = ["[00:10:00.000 --> 00:10:01.000] word\n"] * 500 + ["no time here\n", "\n"], deque(maxlen=3)
        with patch.object(preparer.logger, "info") as info:
            preparer.log_whisper_cpp_progress(lines, 3600, last)
        self.assertEqual(1, info.call_count)
        self.assertEqual(lines[-3:], list(last))

    def test_whisperx_reports_its_progress_if_it_can(self):
        """The search for speech and the alignment print nothing useful in any version of WhisperX. A few old copies
        do not know the option of the transcription either. A line comes only after the model has done some work."""
        layer, now, lines = torch.nn.Linear(1, 1), [0.0], []
        clock = SimpleNamespace(**{**vars(time), "monotonic": lambda: now[0]})

        def work(minutes, steps):
            for _ in range(steps):
                now[0] += minutes * 60 / steps
                if steps > 1:
                    layer(torch.zeros(1))

        def new_transcribe(audio, batch_size=None, language=None, print_progress=False):
            shown.append(print_progress)
            work(240, 480)
            return {"segments": [], "language": "en"}

        def old_transcribe(audio, batch_size=None, language=None):
            return new_transcribe(audio)

        def align(segments, model, metadata, audio, device, return_char_alignments=False, steps=480):
            work(240, steps)
            return {"segments": [{"words": [{"word": "a", "start": 0, "end": 1}]}]}

        def hang(*args, **options):
            return align(*args, **options, steps=1)

        for transcribe, aligner, option, reports in ((new_transcribe, align, True, 240), (old_transcribe, align, False, 240),
                                                     (new_transcribe, hang, True, 0)):
            shown, lines[:] = [], []
            asr = SimpleNamespace(load_model=lambda *a, step=transcribe, **k: SimpleNamespace(transcribe=step))
            alignment = SimpleNamespace(load_align_model=lambda **k: (None, None), align=aligner)
            with self.subTest(transcribe=transcribe.__name__, align=aligner.__name__), \
                    patch.object(zanoba_preparer_runtime, "WHISPERX_AVAILABLE", True), patch.object(zanoba_preparer_runtime, "torch", None), \
                    patch.object(zanoba_preparer_runtime, "whisperx_asr", asr, create=True), patch.object(zanoba_preparer_runtime, "clear_vram"), \
                    patch.object(zanoba_preparer_runtime, "whisperx_alignment", alignment, create=True), \
                    patch.object(zanoba_preparer_transcription, "time", clock), patch.object(preparer.logger, "info", lines.append):
                words, _ = preparer.transcribe_with_whisperx_cpu(np.zeros(16000, dtype=np.float32))
                self.assertEqual(1, len(words))
                self.assertEqual([option], shown)
                for step, expected in (("Transcription", 240), ("Alignment", reports)):
                    self.assertEqual(expected, sum(f"{step}: still working" in line for line in lines), step)
                layer(torch.zeros(1))
                self.assertFalse(torch.nn.modules.module._global_forward_hooks, "the hook must not outlive the step")

    def test_a_progress_report_leaves_the_model_alone(self):
        """It does not change what a model returns, and it ends with its step, also after an error or Ctrl+C."""
        layer, now = torch.nn.Linear(1, 1), [0.0]
        clock, expected = SimpleNamespace(monotonic=lambda: now[0]), layer(torch.ones(1))
        for error in (RuntimeError, KeyboardInterrupt):
            with self.subTest(error=error.__name__), patch.object(zanoba_preparer_transcription, "time", clock):
                with self.assertRaises(error), self.assertLogs(preparer.logger, "INFO") as logs, \
                        preparer.report_whisperx_steps("Alignment"):
                    now[0] += 3600
                    self.assertEqual(expected, layer(torch.ones(1)))
                    raise error
                self.assertIn("still working after", logs.output[0])
                self.assertFalse(torch.nn.modules.module._global_forward_hooks)

    def test_slow_labelling_reports_every_chunk(self):
        """Without a graphics card, ten chunks can take hours. A fast computer still gets one line for ten chunks."""
        words = [{"word": word, "start": index * 1.2, "end": (index + 1) * 1.2, "confidence": 1}
                 for index, word in enumerate(("First.", "Second.", "Third."))]
        audio = np.sin(np.arange(86400) * 0.05).astype("float32") * 0.1
        previous = os.getcwd()
        self.addCleanup(os.chdir, previous)
        for minutes, expected in ((0, 0), (2, 3)):
            now = [0.0]
            clock = SimpleNamespace(**{**vars(time), "monotonic": lambda now=now: now[0]})

            def label(minutes=minutes, now=now, **request):
                now[0] += minutes * 60
                text = request["messages"][1]["content"].split("Annotate this segment:\n", 1)[1]
                return {"choices": [{"message": {"content": text}}]}

            os.chdir(tempfile.mkdtemp(dir=self.root))
            with self.subTest(minutes=minutes), patch_family((zanoba_preparer_annotation, preparer), "ensure_run_manifest"), \
                    patch.object(zanoba_preparer_annotation, "_load_llm", return_value=SimpleNamespace(create_chat_completion=label)), \
                    patch.object(zanoba_preparer_runtime, "log_gpu_stats"), patch.object(zanoba_preparer_annotation, "time", clock), \
                    patch.object(zanoba_preparer_annotation, "_calculate_chunk_snr", return_value=80), \
                    self.assertLogs(preparer.logger, "INFO") as logs:
                metadata = preparer.annotate_chunks(words, "model.gguf", 1, audio, min_chunk_duration=1,
                                                    run_identity={"audio": {"sha256": "a"}})
                self.assertEqual(3, len(metadata))
                self.assertEqual(expected, sum("Progress: " in line for line in logs.output), logs.output)
            os.chdir(previous)

    def test_a_worker_of_the_batch_shows_downloads_and_print_at_once(self):
        """A phase of the Preparer is a second Python process. The -u of the first one does not reach it."""
        (self.root / "alexandria_preparer_rocm_compatible.py").write_text(PHASES, encoding="utf-8")
        audio = self.root / "book.wav"
        audio.write_bytes(b"audio")
        processor = batch.BatchProcessor("model.gguf", skip_disk_check=True)
        previous, screen = os.getcwd(), io.StringIO()
        os.chdir(self.root)
        try:
            with patch.object(batch, "__file__", str(self.root / "alexandria_batch_processor.py")), \
                    patch("sys.stdout", screen), self.assertLogs(batch.logger):
                processor.process_file(str(audio), 1, 1)
        finally:
            os.chdir(previous)
        text = screen.getvalue()
        self.assertIn("printed before the end: True", text)
        self.assertRegex(text, r"model\.safetensors: +0%")
        self.assertLessEqual(float(re.search(r"seconds between two reports: ([\d.]+)", text)[1]), 600)
        self.assertNotIn("\x1b", text)


PHASES = '''
import os, subprocess, sys, threading
if "phase" not in sys.argv:
    phase = subprocess.Popen([sys.executable, __file__, "phase"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    first = []
    thread = threading.Thread(target=lambda: first.append(phase.stdout.readline()), daemon=True)
    thread.start()
    thread.join(20)
    print("printed before the end:", bool(first) and b"working" in first[0])
    phase.communicate(b"go on\\n")
else:
    print("working")
    sys.stdin.readline()  # A bar also flushes print(), so it starts after the check.
    from tqdm.auto import tqdm
    # huggingface_hub shows its bars on a pipe only with this variable.
    disabled = False if os.environ.get("TQDM_POSITION") == "-1" else None
    with tqdm(total=2, desc="model.safetensors", disable=disabled) as bar:
        print("seconds between two reports:", bar.mininterval, file=sys.stderr)
        bar.update(2)
'''


if __name__ == "__main__":
    unittest.main()
