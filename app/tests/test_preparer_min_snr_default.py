"""The noise limit is 25 dB everywhere, and work that began with the old 15 dB goes on with 15 (#3965).

The batch and its command line, the Preparer's main() and the run manifest are the real code (see KeptWorkCase).
The value of a test is what the annotation gets, not what a command line looks like.
"""
import inspect
import io
import json
import os
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import alexandria_batch_processor as batch
import alexandria_run_manifest as run_manifest
from routers.preparer import PreparerQualityConfig
from tests.test_preparer_kept_work import GOOD, LATE, KeptWorkCase
from tests.test_preparer_run_state import preparer
from tests.refactor_patch_helpers import patch_family
import zanoba_preparer_audio
import zanoba_preparer_runtime

GOES_ON = "goes on with --min-snr 15"


class MinSnrCase(KeptWorkCase):
    def setUp(self):
        super().setUp()
        self.commands = []
        for name, value in (("acquire_gpu_lock", lambda: None), ("release_gpu_lock", lambda lease: None),
                            ("log_gpu_stats", lambda *a: None), ("get_audio_duration_seconds", lambda path: 60)):
            replaced = patch.object(batch, name, value)
            replaced.start()
            self.addCleanup(replaced.stop)

    def run_phase(self, command, descriptor):
        self.commands.append(command)
        return super().run_phase(command, descriptor)

    def run_batch_command(self, audio, *options, outcome=GOOD):
        """Run the batch from its command line. Return its exit code."""
        self.outcome, previous = outcome, os.getcwd()
        arguments = ["batch", str(audio), "--model", str(self.model), "--skip-disk-check", *options]
        os.chdir(self.folder)
        try:
            with patch.object(sys, "argv", arguments), patch("sys.stdout", io.StringIO()) as screen, \
                    self.assertLogs(batch.logger), self.assertRaises(SystemExit) as stopped:
                batch.main()
        finally:
            os.chdir(previous)
        self.screen = screen.getvalue()
        return stopped.exception.code

    def get_limit(self, arguments=None, folder=None):
        """Start an annotation up to the point where it filters the clips, and return the limit that it uses."""
        limits, environment = [], {}

        def annotate(*_args, min_snr, **_options):
            limits.append(min_snr)
            raise SystemExit("annotated")

        if arguments is None:  # The last annotation that a run started, as that run starts it.
            arguments = self.commands[-1][2:]
            lock = run_manifest.acquire_run_lock((folder or self.folder) / "dataset_temp")  # The phase closes it.
            environment = {run_manifest.LOCK_ENV: str(lock)}
        with patch.dict(os.environ, environment), patch.object(preparer, "annotate_chunks", annotate), \
                patch_family((zanoba_preparer_audio, preparer), "_wav_overflow_info", return_value=(True, 1, 0)), \
                patch.object(preparer, "_ffmpeg_decode_to_wav",
                             lambda _source, target, *_a, **_k: Path(target).write_bytes(b"scratch")):
            self.assertEqual("annotated", self.run_preparer(arguments, folder=folder), self.log)
        return limits[0]


class MinSnrDefaultTests(MinSnrCase):
    def test_every_way_to_start_uses_the_same_limit(self):
        from preparer_numeric_settings import DEFAULT_MIN_SNR
        static = ROOT / "app/static"
        page = re.search(r'<input[^>]*id="prep-snr"[^>]*>', (static / "index.html").read_text(encoding="utf-8"))[0]
        script = (static / "js/app-kishirika-preparer.js").read_text(encoding="utf-8")
        contract = json.loads((ROOT / "app/api_contract/openapi.json").read_text(encoding="utf-8"))
        limits = {
            "page": int(re.search(r'value="(\d+)"', page)[1]),
            "page with an empty field": int(re.search(r"getNumFieldValue\('prep-snr', (\d+)", script)[1]),
            "route": PreparerQualityConfig.model_fields["min_snr"].default,
            "annotation": inspect.signature(preparer.annotate_chunks).parameters["min_snr"].default,
        }
        for name, schema in contract["components"]["schemas"].items():
            if "min_snr" in schema.get("properties", {}):
                limits[f"contract {name}"] = schema["properties"]["min_snr"]["default"]
        self.run_alone(self.one, outcome=LATE)
        limits["command"] = self.get_limit()
        self.run_batch_command(self.two, outcome=LATE)
        limits["batch"] = self.get_limit()
        for name, main in (("help of the command", preparer.main), ("help of the batch", batch.main)):
            with patch.object(sys, "argv", ["tool", "--help"]), patch("sys.stdout", io.StringIO()) as text, \
                    self.assertRaises(SystemExit):
                main()
            limits[name] = int(re.search(r"--min-snr \w+\s.*?default: (\d+)", text.getvalue(), re.S)[1])
        self.assertEqual(dict.fromkeys(limits, 25), limits)
        self.assertEqual(25, DEFAULT_MIN_SNR)

    def test_which_limit_a_run_uses_and_whether_it_goes_on(self):
        """Every saved limit x every limit on the command line, by the command and by the batch."""
        for start in (self.run_alone, self.run_batch_command):
            for saved in (None, 0, 15, 25):
                for given in (None, 0, 15, 25):
                    with self.subTest(start=start.__name__, saved=saved, given=given):
                        self.folder = self.make_folder()
                        if saved is not None:
                            # The old version also wrote 15 into the record when nobody gave a limit.
                            self.stop_book(self.one, "old clip", "--min-snr", str(saved))
                        expected = given if given is not None else 15 if saved == 15 else 25
                        options = [] if given is None else ["--min-snr", str(given)]
                        self.assertEqual(1, start(self.one, *options, outcome=LATE))
                        said = GOES_ON in (self.log if start == self.run_alone else self.screen)
                        goes_on = saved == expected
                        self.assertEqual([("annotate", True)] if goes_on else [("asr", False), ("annotate", False)],
                                         self.phases)
                        self.assertEqual(expected, self.get_limit())
                        self.assertEqual(saved == 15 and given is None, said)
                        # Work with another limit waits. It is not deleted.
                        self.assertEqual({"old clip"} if goes_on else {"new clip"} if saved is None else
                                         {"old clip", "new clip"}, self.get_clips())

    def test_the_log_says_how_to_get_the_new_limit(self):
        self.stop_book(self.one, "clip at 15", "--min-snr", "15")
        self.assertEqual(1, self.run_alone(self.one, outcome=LATE))
        self.assertIn("the default before", self.log)
        self.assertIn("use --min-snr 25", self.log)
        self.assertEqual(1, self.run_alone(self.one, "--min-snr", "25", outcome=LATE))
        self.assertEqual({"clip at 15", "new clip"}, self.get_clips())
        self.assertIn("with other settings (min_snr)", self.log)

    def test_resume_and_an_annotation_alone_find_the_old_work(self):
        for options in (("--resume",), ("--phase", "annotate"), ("--phase", "annotate", "--resume")):
            with self.subTest(options=options):
                self.folder = self.make_folder()
                self.stop_book(self.one, "clip at 15", "--min-snr", "15")
                arguments = ["--audio", self.one, "--model", self.model, *options]
                if "--phase" in options:
                    limit = self.get_limit(arguments)
                    self.assertIn(GOES_ON, self.log)
                else:
                    self.assertEqual(1, self.run_preparer(arguments, LATE), self.log)
                    self.assertIn(GOES_ON, self.log)
                    limit = self.get_limit()
                self.assertEqual(15, limit)
                self.assertEqual({"clip at 15"}, self.get_clips())

    def test_the_work_in_the_run_folder_goes_on_before_work_that_waits(self):
        """The page started this book with 25 and the command line with 15. Each goes on in its own folder."""
        page = self.project / "app"
        for here, limit in ((self.project, 15), (page, 25)):
            with self.subTest(here=here.name):
                self.stop_book(self.one, "clip at 25", "--min-snr", "25", folder=page)
                self.stop_book(self.one, "clip at 15", "--min-snr", "15", folder=self.project)
                self.stop_book(self.one, "clip at 25", "--min-snr", "25", folder=page)
                self.assertEqual({f"clip at {limit}"}, {(here / "dataset_temp/sample_0000.wav").read_text()})
                self.assertEqual(1, self.run_alone(self.one, outcome=LATE, folder=here))
                self.assertEqual([("annotate", True)], self.phases)
                self.assertEqual(limit, self.get_limit(folder=here))

    def test_if_both_wait_the_one_with_more_clips_goes_on(self):
        """The other one can be many hours of labelling behind."""
        for more, less in ((15, 25), (25, 15)):
            for first, second in ((more, less), (less, more)):
                with self.subTest(more=more, first=first):
                    self.folder = self.make_folder()
                    for limit in (first, second):
                        self.stop_book(self.one, f"clip at {limit}", "--min-snr", str(limit))
                        if limit == more:
                            (self.folder / "dataset_temp/sample_0001.wav").write_text(f"clip at {limit}")
                    self.stop_book(self.two, "clip of two", "--min-snr", "25")
                    self.assertEqual(1, self.run_alone(self.one, outcome=LATE))
                    self.assertEqual([("annotate", True)], self.phases)
                    self.assertEqual(more == 15, GOES_ON in self.log)
                    self.assertIn("with other settings (min_snr). It has 1 clips.", self.log)
                    self.assertEqual(more, self.get_limit())

    def test_of_two_equal_works_the_new_limit_goes_on(self):
        for first, second in ((15, 25), (25, 15)):
            with self.subTest(first=first):
                self.folder = self.make_folder()
                for limit in (first, second):
                    self.stop_book(self.one, f"clip at {limit}", "--min-snr", str(limit))
                self.stop_book(self.two, "clip of two", "--min-snr", "25")
                self.assertEqual(1, self.run_alone(self.one, outcome=LATE))
                self.assertEqual([("annotate", True)], self.phases)
                self.assertNotIn(GOES_ON, self.log)
                self.assertEqual(25, self.get_limit())

    def test_old_work_that_waits_somewhere_is_found(self):
        """Another book ran in between, or the work is in the start folder of the page."""
        for here in (self.folder, self.project / "app"):
            with self.subTest(here=here.name):
                began = self.project if here.name == "app" else here
                self.stop_book(self.one, "clip at 15", "--min-snr", "15", folder=began)
                self.stop_book(self.two, "clip of two", "--min-snr", "25", folder=began)
                self.assertEqual(1, self.run_alone(self.one, outcome=LATE, folder=here))
                self.assertIn(GOES_ON, self.log)
                self.assertEqual([("annotate", True)], self.phases)
                self.assertEqual(15, self.get_limit(folder=here))

    def test_old_work_that_cannot_go_on_does_not_lower_the_limit(self):
        for name, book, saved, options in (("another book", self.two, (), ()), ("another setting", self.one, ("--lang", "de"), ()),
                                           ("--force", self.one, (), ("--force",))):
            with self.subTest(name):
                self.folder = self.make_folder()
                self.stop_book(book, "clip at 15", "--min-snr", "15", *saved)
                self.assertEqual(1, self.run_alone(self.one, *options, outcome=LATE))
                self.assertEqual([("asr", False), ("annotate", False)], self.phases)
                self.assertNotIn(GOES_ON, self.log)
                self.assertEqual(25, self.get_limit())

    def test_a_new_transcription_alone_and_its_annotation_use_the_new_limit(self):
        self.stop_book(self.one, "clip at 15", "--min-snr", "15")
        with patch.object(zanoba_preparer_runtime, "_lazy_import_torch", side_effect=SystemExit("transcribing")):
            self.assertEqual("transcribing", self.run_alone(self.one, "--phase", "asr"))
        saved = run_manifest.get_manifest(self.folder / "dataset_temp")
        self.assertEqual(25, saved["identity"]["options"]["min_snr"])
        self.assertEqual({"clip at 15"}, self.get_clips())

    def test_a_dataset_that_is_finished_is_not_made_again(self):
        self.assertEqual(0, self.run_batch_command(self.one, "--min-snr", "15"))
        self.assertEqual("15", self.commands[-1][self.commands[-1].index("--min-snr") + 1])
        finished = {path: path.read_bytes() for path in self.folder.glob("*.zip")}
        self.assertEqual(1, len(finished))
        self.commands.clear()
        self.assertEqual(0, self.run_batch_command(self.one))
        self.assertEqual([], self.commands)
        self.assertEqual(finished, {path: path.read_bytes() for path in self.folder.glob("*.zip")})

    def test_the_batch_refuses_a_limit_that_the_preparer_refuses(self):
        with patch.object(sys, "argv", ["batch", str(self.one), "--model", str(self.model), "--min-snr", "-1"]), \
                patch("sys.stderr", io.StringIO()) as errors, self.assertRaises(SystemExit) as stopped:
            batch.main()
        self.assertEqual(2, stopped.exception.code)
        self.assertIn("--min-snr must be nonnegative", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
