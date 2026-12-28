"""The Preparer says what is missing for a language or for speaker detection before any long step (#3859, #3829)."""
import asyncio
from contextlib import ExitStack
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import alexandria_preparer_rocm_compatible as preparer
import preparer_speaker_packages
import whisper_cpp_runtime
import zanoba_preparer_runtime
import zanoba_preparer_transcription
from routers import preparer as routes
from tests.test_preparer_batch_settings import RouteCase
from tests.frontend_source import build_frontend_js_dir

ROOT = Path(__file__).resolve().parents[2]
ENGLISH, MULTILINGUAL, LARGE_V3 = 51864, 51865, 51866  # Read from the real model files.


def write_model(path, tokens, size=100, magic=0x67676d6c):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<2i", magic, tokens).ljust(size, b"\0"))
    return str(path)


class SpeechCase(unittest.TestCase):
    """An installation in a temporary folder, with whisper.cpp and its English model."""

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        shutil.copy(ROOT / "whisper_assets.json", self.root)
        self.program = self.root / "whisper.cpp/build/bin/whisper-cli"
        self.program.parent.mkdir(parents=True)
        self.program.write_text("never started")
        self.program.chmod(0o755)
        self.models = self.root / "models/whisper.cpp"
        self.english = write_model(self.models / "ggml-small.en.bin", ENGLISH, 900)
        environment = self.stack.enter_context(patch.dict(os.environ))
        for name in ("ALEXANDRIA_WHISPER_CPP_BIN", "ALEXANDRIA_WHISPER_CPP_MODEL"):
            environment.pop(name, None)
        for name, value in (("script_dir", str(self.root)), ("WHISPERX_AVAILABLE", False),
                            ("TRANSFORMERS_WHISPER_AVAILABLE", True), ("WHISPER_CPP_AVAILABLE", True),
                            ("WHISPER_CPP_MODEL", self.english), ("WHISPER_CPP_BIN", str(self.program)),
                            ("LLAMA_CPP_AVAILABLE", True)):
            self.stack.enter_context(patch.object(zanoba_preparer_runtime, name, value))


class InstalledModelTests(SpeechCase):
    def get_model(self, multilingual=True):
        runtime = whisper_cpp_runtime.get_whisper_cpp_runtime(self.root, multilingual)
        return runtime["model"] if runtime["available"] else None

    def test_only_a_model_file_with_many_languages_counts(self):
        cases = {"ggml-small.en.bin": (ENGLISH, 900), "for-tests-ggml-small.bin": (MULTILINGUAL, 900),
                 "ggml-silero-v6.2.0.bin": (16000, 900)}
        for name, (tokens, size) in cases.items():
            write_model(self.models / name, tokens, size)
        write_model(self.models / "ggml-other.bin", MULTILINGUAL, magic=0x46554747)
        (self.models / "ggml-empty.bin").write_bytes(b"")
        (self.models / "ggml-folder.bin").mkdir()
        self.assertIsNone(self.get_model())
        for tokens in (MULTILINGUAL, LARGE_V3):
            self.assertEqual(write_model(self.models / "ggml-small-q5_1.bin", tokens), self.get_model())

    def test_the_folder_of_the_message_comes_first_and_then_the_larger_model(self):
        large = write_model(self.root / "whisper.cpp/models/ggml-large-v3.bin", LARGE_V3, 3000)
        self.assertEqual(large, self.get_model())
        write_model(self.models / "ggml-base.bin", MULTILINGUAL, 200)
        small = write_model(self.models / "ggml-small.bin", MULTILINGUAL, 300)
        self.assertEqual(small, self.get_model())

    def test_a_model_from_the_settings_is_the_only_one(self):
        passed = write_model(self.root / "elsewhere/my-model.bin", MULTILINGUAL)
        write_model(self.models / "ggml-small.bin", MULTILINGUAL)
        with patch.dict(os.environ, ALEXANDRIA_WHISPER_CPP_MODEL=passed):
            self.assertEqual(passed, self.get_model())
            self.assertEqual(passed, self.get_model(multilingual=False))
        with patch.dict(os.environ, ALEXANDRIA_WHISPER_CPP_MODEL=self.english):
            self.assertIsNone(self.get_model())

    def test_english_keeps_its_model(self):
        write_model(self.models / "ggml-small.bin", MULTILINGUAL, 5000)
        self.assertEqual(self.english, self.get_model(multilingual=False))
        for language in ("en", "EN", "en-US"):
            self.assertEqual(self.english, preparer.get_whisper_cpp_model(language))

    def test_the_model_for_the_language_transcribes_with_the_code_that_whisper_cpp_knows(self):
        model = write_model(self.models / "ggml-small.bin", MULTILINGUAL)
        commands = []

        def start(command, **_options):
            commands.append(command)
            Path(command[command.index("--output-file") + 1] + ".json").write_text(json.dumps({
                "result": {"language": "ja"},
                "transcription": [{"text": "あ", "offsets": {"from": 100, "to": 900}}]}))
            return SimpleNamespace(pid=1, returncode=0, stdout=io.StringIO(""), stderr=io.StringIO(""),
                                   poll=lambda: 0, wait=lambda timeout=None: 0)

        for language in ("ja", "ja-JP", "JA"):
            with self.subTest(language=language), patch.object(zanoba_preparer_transcription, "start_owned_subprocess", start), \
                    self.assertLogs(preparer.logger, "INFO") as logs:
                words, detected = preparer.choose_and_transcribe(np.zeros(16000, np.float32), "cpu", language)
            self.assertEqual(([{"word": "あ", "start": 0.1, "end": 0.9}], "ja"), (words, detected))
            command = commands.pop()
            self.assertEqual((str(self.program), model, "ja"), (
                command[0], command[command.index("--model") + 1], command[command.index("--language") + 1]))
            self.assertIn("SUCCESS with whisper.cpp and ggml-small.bin", "\n".join(logs.output))
            self.assertNotIn("English-only", "\n".join(logs.output))


class MissingModelMessageTests(SpeechCase):
    def test_it_names_the_language_and_steps_that_make_the_language_work(self):
        message = preparer.get_missing_speech_model_message("ja-JP")
        self.assertIn("know only English, so they cannot transcribe Japanese (ja).", message)
        assets = json.loads((ROOT / "whisper_assets.json").read_text())
        url = (f"https://huggingface.co/{assets['model_repo']}/resolve/{assets['model_revision']}/ggml-small.bin")
        self.assertIn(f"1. Download {url}\n2. Put the file into the folder {self.models}\n", message)
        self.assertNotIn("missing too", message)
        self.assertNotIn("ALEXANDRIA_WHISPER_CPP_MODEL", message)
        # The batch command shows the last ten lines of a failed book.
        self.assertLessEqual(len(message.splitlines()), 8)
        # Do what the message says.
        write_model(self.models / "ggml-small.bin", MULTILINGUAL)
        self.assertIsNone(preparer.get_missing_speech_model_message("ja-JP"))

    def test_the_command_fits_the_computer(self):
        path = os.path.join(str(self.models), "ggml-small.bin")
        for system, program in (("win32", "curl.exe"), ("linux", "curl"), ("darwin", "curl")):
            with patch.object(preparer.sys, "platform", system):
                self.assertIn(f'\n{program} -fL --create-dirs -o "{path}" https://',
                              preparer.get_missing_speech_model_message("fr"))

    def test_it_also_names_a_missing_program_and_a_setting_in_the_way(self):
        with patch.dict(os.environ, ALEXANDRIA_WHISPER_CPP_MODEL=self.english):
            self.assertIn("remove the setting ALEXANDRIA_WHISPER_CPP_MODEL",
                          preparer.get_missing_speech_model_message("de"))
        self.program.unlink()
        message = preparer.get_missing_speech_model_message("de")
        self.assertIn("The program whisper.cpp is missing too. First stop Alexandria and click Reinstall in Pinokio.", message)
        write_model(self.models / "ggml-small.bin", MULTILINGUAL)
        message = preparer.get_missing_speech_model_message("de")
        self.assertIn("this program is not installed", message)
        self.assertNotIn("Download", message)

    def test_the_menu_of_an_installed_app_has_the_entry_that_the_message_names(self):
        menu = (ROOT / "pinokio.js").read_text(encoding="utf-8").split("// STATE: INSTALLED")[1]
        for entry in ("Reinstall", "Update"):
            self.assertIn(f'text: "{entry}"', menu)

    def test_cantonese_needs_a_large_model(self):
        # A smaller model reads the number of Cantonese as the order to translate.
        write_model(self.models / "ggml-small.bin", MULTILINGUAL, 300)
        message = preparer.get_missing_speech_model_message("yue")
        self.assertIn("cannot transcribe Cantonese (yue)", message)
        self.assertNotIn("ggml-small.bin", message)
        self.assertIsNone(preparer.get_whisper_cpp_model("yue"))
        large = write_model(self.models / "ggml-large-v3-turbo-q5_0.bin", LARGE_V3, 200)
        self.assertIn(Path(large).name, message)
        self.assertIsNone(preparer.get_missing_speech_model_message("yue"))
        self.assertEqual(large, preparer.get_whisper_cpp_model("yue-HK"))
        with patch.dict(os.environ, {"ALEXANDRIA_WHISPER_CPP_MODEL": str(self.models / "ggml-small.bin")}):
            self.assertIsNone(preparer.get_whisper_cpp_model("yue"))
            self.assertIn("remove the setting ALEXANDRIA_WHISPER_CPP_MODEL", preparer.get_missing_speech_model_message("yue"))

    def test_an_unknown_code_gets_no_download_advice(self):
        for has_model in (False, True):
            for language in ("xx", "english", "en_US", ""):
                with self.subTest(language=language, has_model=has_model):
                    message = preparer.get_missing_speech_model_message(language)
                    self.assertIn(f"do not know the language code '{language}'", message)
                    self.assertNotIn("Download", message)
            write_model(self.models / "ggml-small.bin", MULTILINGUAL)

    def test_an_installation_that_can_do_the_language_gets_no_message(self):
        self.assertIsNone(preparer.get_missing_speech_model_message("en-GB"))
        with patch.object(zanoba_preparer_runtime, "WHISPERX_AVAILABLE", True):
            self.assertIsNone(preparer.get_missing_speech_model_message("ja"))
        with patch.object(zanoba_preparer_runtime, "TRANSFORMERS_WHISPER_AVAILABLE", False):
            self.assertIsNone(preparer.get_missing_speech_model_message("en"))
            with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", False):
                self.assertIn("No speech model is installed", preparer.get_missing_speech_model_message("en"))

    def test_the_guide_has_the_section_that_the_message_names(self):
        guide = (ROOT / "docs/guides/PREPARER_GUIDE.md").read_text(encoding="utf-8")
        self.assertIn("\n### Other languages\n", guide)

    def test_a_model_that_failed_is_not_called_missing(self):
        with patch.object(zanoba_preparer_transcription, "transcribe_with_wav2vec2", side_effect=RuntimeError("broken")), \
                patch.object(zanoba_preparer_transcription, "transcribe_with_whisper_cpp", side_effect=RuntimeError("broken")), \
                self.assertLogs(preparer.logger, "WARNING") as logs, self.assertRaises(SystemExit) as stopped:
            preparer.choose_and_transcribe(np.zeros(16000, np.float32), "cpu", "en")
        self.assertEqual(1, stopped.exception.code)
        self.assertIn("No speech model could transcribe this audio.", "\n".join(logs.output))
        self.assertNotIn("Pinokio", "\n".join(logs.output))


class MainCase(SpeechCase):
    """The real main(). Only the phases that it would start are stand-ins."""

    def setUp(self):
        super().setUp()
        self.stack.enter_context(patch.object(zanoba_preparer_runtime, "ensure_preparer_logging", return_value="the log file"))
        self.stack.callback(os.chdir, os.getcwd())
        os.chdir(self.root)
        self.audio = self.root / "book.wav"
        self.audio.write_bytes(b"never decoded")
        (self.root / "model.gguf").write_bytes(b"never loaded")
        self.missing = []
        self.stack.enter_context(patch.object(zanoba_preparer_transcription, "get_missing_speaker_packages", lambda: self.missing))

    def run_main(self, *options, token="token"):
        phases, locks, acquire = [], [], preparer.acquire_run_lock

        def run_phase(command, _lock):
            phases.append(command[command.index("--phase") + 1])
            return SimpleNamespace(returncode=9)

        command = ["preparer", "--audio", str(self.audio), "--model", "model.gguf", *options]
        with patch.object(sys, "argv", command), patch.object(preparer, "run_phase_with_lock", run_phase), \
                patch.object(preparer, "acquire_run_lock", lambda *args: locks.append(acquire(*args)) or locks[-1]), \
                patch.dict(os.environ, {"HF_TOKEN": token}), self.assertLogs(preparer.logger, "INFO") as logs, \
                patch("sys.stderr") as stderr, self.assertRaises(SystemExit) as stopped:
            preparer.main()
        for lock in locks:
            os.close(lock)
        # argparse writes to stderr only.
        self.assertEqual([], stderr.write.call_args_list)
        return stopped.exception.code, phases, "\n".join(logs.output)


class EarlyStopTests(MainCase):
    def test_a_language_without_a_model_stops_before_the_first_phase(self):
        code, phases, text = self.run_main("--lang", "ja")
        self.assertEqual((2, []), (code, phases))
        self.assertIn("cannot transcribe Japanese (ja)", text)
        write_model(self.models / "ggml-small.bin", MULTILINGUAL)
        self.assertEqual((9, ["asr"]), self.run_main("--lang", "ja")[:2])

    def test_missing_speaker_packages_stop_before_the_first_phase(self):
        self.missing = ["pyannote.audio"]
        for option in ("--diarize", "--auto-detect-speakers"):
            for token in ("token", ""):
                with self.subTest(option=option, token=token):
                    code, phases, text = self.run_main(option, token=token)
                    self.assertEqual((2, []), (code, phases))
                    self.assertEqual(1, text.count("Speaker detection needs pyannote.audio."))
                    self.assertIn("click Update in Pinokio", text)
                    self.assertNotIn("skipped", text)
                    self.assertNotIn("requires --hf-token", text)
        self.missing = ["intervaltree"]
        code, phases, text = self.run_main("--diarize")
        self.assertEqual((2, []), (code, phases))
        self.assertIn(f"Install intervaltree==3.2.1 in this Python, then start again: {sys.executable}", text)
        self.assertEqual((9, ["asr"]), self.run_main()[:2])
        self.missing = []
        self.assertEqual((9, ["asr"]), self.run_main("--diarize")[:2])

    def test_an_output_folder_that_cannot_be_used_stops_before_the_first_phase(self):
        error = PermissionError(13, "Permission denied", "out")
        with patch.object(preparer, "ensure_zip_output_ready", side_effect=error):
            code, phases, text = self.run_main()
        self.assertEqual((2, []), (code, phases))
        self.assertIn("Permission denied: 'out'", text)

    def test_force_deletes_no_work_for_a_run_that_cannot_start(self):
        self.assertEqual((9, ["asr"]), self.run_main()[:2])
        transcript = self.root / "dataset_temp/asr_segments.json"
        transcript.write_text("{}")
        self.missing = ["pyannote.audio"]
        for options in (["--lang", "ja"], ["--diarize"], ["--phase", "asr", "--lang", "ja"]):
            with self.subTest(options=options):
                self.assertEqual((2, []), self.run_main("--force", *options)[:2])
                self.assertEqual("{}", transcript.read_text())
        self.assertEqual((9, ["asr"]), self.run_main("--force")[:2])
        self.assertFalse(transcript.exists())

    def test_a_finished_transcription_needs_no_speech_model_and_no_speaker_packages(self):
        write_model(self.models / "ggml-small.bin", MULTILINGUAL)
        options = ["--lang", "ja", "--diarize"]
        self.assertEqual((9, ["asr"]), self.run_main(*options)[:2])
        transcript = self.root / "dataset_temp/asr_segments.json"
        preparer.write_json_atomic({"detected_lang": "ja", "word_segments": []}, transcript)
        identity = json.loads((self.root / "dataset_temp/.run_manifest.json").read_text())["identity"]
        preparer.mark_artifact_complete("dataset_temp", identity, "asr", transcript)
        (self.models / "ggml-small.bin").unlink()
        self.missing = ["pyannote.audio"]
        self.assertEqual((9, ["annotate"]), self.run_main(*options)[:2])


class SpeakerPackageTests(unittest.TestCase):
    def get_missing(self, *packages):
        """Ask as the page does: another Python runs the file."""
        with tempfile.TemporaryDirectory() as folder:
            for package in packages:
                path = Path(folder, *package.split("."))
                path.mkdir(parents=True)
                # The check must not load the package, which takes many seconds.
                (path / "__init__.py").write_text("raise SystemExit('loaded')")
            result = subprocess.run(
                [sys.executable, "-S", preparer_speaker_packages.__file__], capture_output=True, text=True, timeout=60,
                env={**os.environ, "PYTHONPATH": folder}, check=True)
        return json.loads(result.stdout)

    def test_the_file_names_what_is_missing_in_the_python_that_runs_it(self):
        self.assertEqual(["pyannote.audio", "intervaltree"], self.get_missing())
        self.assertEqual(["pyannote.audio"], self.get_missing("pyannote.other", "intervaltree"))
        self.assertEqual(["intervaltree"], self.get_missing("pyannote.audio"))
        self.assertEqual([], self.get_missing("pyannote.audio", "intervaltree"))

    def test_a_package_that_does_not_load_is_named_with_the_reason(self):
        with patch.dict(sys.modules, {"pyannote": None, "pyannote.audio": None}), \
                self.assertRaisesRegex(RuntimeError, "pyannote.audio does not load: .+"):
            preparer.diarize_audio("book.wav", "token")


class SpeakerPackagesPageTests(RouteCase):
    """The page and both start routes ask the Python that will run the Preparer."""

    def ask(self, interpreter):
        with patch.object(routes, "BASE_DIR", str(ROOT / "app")), \
                patch.object(routes, "_resolve_preparer_interpreter", return_value=interpreter):
            answer = self.client.post("/api/preparer/speaker_packages")
        self.assertEqual(200, answer.status_code, answer.text)
        return answer.json()

    def test_the_route_answers_for_the_python_of_the_preparer(self):
        self.assertEqual({"missing": preparer_speaker_packages.get_missing_speaker_packages()}, self.ask(sys.executable))
        with self.assertLogs(routes.logger, "WARNING"):
            self.assertEqual({"missing": None}, self.ask(str(self.root / "no-python")))
        for printed in ("", "{}", "no json"):
            with self.subTest(printed=printed), patch.object(
                    routes.subprocess, "run", return_value=SimpleNamespace(stdout=printed)):
                self.assertEqual({"missing": None}, self.ask("python"))

    def test_another_website_cannot_start_the_program_of_the_check(self):
        # request_origin.py refuses a POST of another website, but no GET.
        with patch.object(routes.subprocess, "run") as run:
            self.assertEqual(405, self.client.get("/api/preparer/speaker_packages").status_code)
        run.assert_not_called()

    def test_a_start_that_must_fail_is_refused_before_an_upload_is_kept(self):
        for missing, allowed in ((["pyannote.audio"], False), (["intervaltree"], False), ([], True), (None, True)):
            for choice in ("diarize", "auto_detect_speakers", None):
                settings = {"model": "model.gguf", "hf_token": "token", **({choice: True} if choice else {})}
                for post in (lambda chosen=settings: self.post_single("one.wav", chosen),
                             lambda chosen=settings: self.post_batch(["one.wav"], chosen)):
                    with self.subTest(missing=missing, choice=choice), \
                            patch.object(routes, "get_missing_preparer_packages", return_value=missing) as probe:
                        self.runs.clear()
                        answer = post()
                        self.assertEqual(1 if choice else 0, probe.call_count)
                        if allowed or choice is None:
                            self.assertEqual((200, 1), (answer.status_code, len(self.runs)), answer.text)
                            for upload in Path(self.uploads).iterdir():
                                upload.unlink()
                        else:
                            self.assertEqual(503, answer.status_code)
                            self.assertIn("Speaker detection is not available", answer.json()["detail"])
                            self.assertEqual(([], []), (self.runs, list(Path(self.uploads).iterdir())))

    def test_missing_packages_are_named_before_a_token_that_would_not_help(self):
        """The Preparer has the same order. Else the user gets a token first, and only then hears that it is no use."""
        self.stack.enter_context(patch.dict(os.environ, HF_TOKEN=""))
        no_token = "Speaker diarization requires a Hugging Face token with Community-1 access."
        for missing, status, says in ((["pyannote.audio"], 503, "Speaker detection is not available"),
                                      ([], 400, no_token), (None, 400, no_token)):
            for choice in ("diarize", "auto_detect_speakers"):
                settings = {"model": "model.gguf", choice: True}
                for name, post in (("single", lambda chosen=settings: self.post_single("one.wav", chosen)),
                                   ("batch", lambda chosen=settings: self.post_batch(["one.wav"], chosen))):
                    with self.subTest(missing=missing, choice=choice, route=name), \
                            patch.object(routes, "get_missing_preparer_packages", return_value=missing) as probe:
                        answer = post()
                        self.assertIn(says, answer.json()["detail"])
                        self.assertEqual(status, answer.status_code)
                        probe.assert_called_once_with(sys.executable)
                        self.assertEqual(([], []), (self.runs, list(Path(self.uploads).iterdir())))

    def test_invalid_settings_and_batch_nul_names_fail_before_probing_packages(self):
        """Request-only 400 errors must not resolve the interpreter or spawn the package probe."""
        self.stack.enter_context(patch.dict(os.environ, HF_TOKEN=""))
        cases = (
            ("skip_annotation", {"model": "model.gguf", "skip_annotation": True}, "Skip annotation is not implemented."),
            ("missing_llm_path", {"model": "model.gguf", "enrich_with_llm": True}, "LLM model path is required for enrichment."),
            ("missing_enrichment_category", {"model": "model.gguf", "enrich_with_llm": True, "llm_model_path": "llm.gguf"},
             "Select at least one enrichment category."),
            ("missing_model_with_token", {"model": "", "hf_token": "token"}, "Enter the path of the primary GGUF model"),
            ("missing_model_no_token", {"model": ""}, "Enter the path of the primary GGUF model"),
        )
        for choice in ("diarize", "auto_detect_speakers"):
            for label, extra, expected in cases:
                settings = {**extra, choice: True}
                for route, post in (("single", lambda chosen=settings: self.post_single("one.wav", chosen)),
                                    ("batch", lambda chosen=settings: self.post_batch(["one.wav"], chosen))):
                    with self.subTest(choice=choice, case=label, route=route), \
                            patch.object(routes, "_resolve_preparer_interpreter",
                                         side_effect=AssertionError("must not resolve")) as resolve, \
                            patch.object(routes, "get_missing_preparer_packages",
                                         side_effect=AssertionError("must not probe")) as probe:
                        answer = post()
                        self.assertEqual(400, answer.status_code, answer.text)
                        self.assertIn(expected, answer.json()["detail"])
                        resolve.assert_not_called()
                        probe.assert_not_called()
                        self.assertEqual(([], []), (self.runs, list(Path(self.uploads).iterdir())))
            for token_settings in ({"hf_token": "token"}, {}):
                for task, expected in (
                    ({"audio_filename": "bad\x00.wav", "output_filename": "one.zip"}, "Invalid audio filename"),
                    ({"audio_filename": "one.wav", "output_filename": "bad\x00.zip"}, "Invalid output filename"),
                ):
                    payload = {"model": "model.gguf", choice: True, **token_settings, "tasks": [task]}
                    with self.subTest(choice=choice, token=bool(token_settings), detail=expected), \
                            patch.object(routes, "_resolve_preparer_interpreter",
                                         side_effect=AssertionError("must not resolve")) as resolve, \
                            patch.object(routes, "get_missing_preparer_packages",
                                         side_effect=AssertionError("must not probe")) as probe:
                        answer = self.client.post("/api/preparer/batch/start", json=payload)
                        self.assertEqual(400, answer.status_code, answer.text)
                        self.assertEqual(expected, answer.json()["detail"])
                        resolve.assert_not_called()
                        probe.assert_not_called()
                        self.assertEqual([], self.runs)

    def test_diarized_start_resolves_interpreter_once_and_launches_the_probed_one(self):
        """Probing and launching must share one resolved interpreter without a TOCTOU re-resolve."""
        launched = []
        run_book = self.run_book

        def capture(command, *args, **kwargs):
            launched.append(command[0])
            return run_book(command, *args, **kwargs)

        with patch.object(routes, "_stream_subprocess_to_logs", capture):
            for choice in ("diarize", "auto_detect_speakers"):
                settings = {"model": "model.gguf", "hf_token": "token", choice: True}
                for route, post in (("single", lambda chosen=settings: self.post_single("one.wav", chosen)),
                                    ("batch", lambda chosen=settings: self.post_batch(["one.wav"], chosen))):
                    launched.clear()
                    self.runs.clear()
                    with self.subTest(choice=choice, route=route), \
                            patch.object(routes, "_resolve_preparer_interpreter",
                                         side_effect=[sys.executable, "/unexpected/second-python"]) as resolve, \
                            patch.object(routes, "get_missing_preparer_packages", return_value=[]) as probe:
                        answer = post()
                        self.assertEqual(200, answer.status_code, answer.text)
                        resolve.assert_called_once_with()
                        probe.assert_called_once_with(sys.executable)
                        self.assertEqual([sys.executable], launched)
                        for upload in Path(self.uploads).iterdir():
                            upload.unlink()

    def test_the_page_turns_the_choices_off_and_says_why(self):
        static = ROOT / "app/static"
        source = (static / "js/app-kishirika-preparer.js").read_text(encoding="utf-8")
        start = source.index("async function loadPreparerSpeakerPackages(")
        function = source[start:source.index("async function loadPreparerOutputs(")]
        result = subprocess.run(["node", "-e", """
const run = async (answer, chosen) => {
  const select = {value: chosen, options: ['off', 'auto', 'full'].map(value => ({value, disabled: false})), attributes: {},
    setAttribute(name, value) { this.attributes[name] = value; }, removeAttribute(name) { delete this.attributes[name]; }};
  const note = {hidden: true}, console = {warn() {}};
  const document = {getElementById: id => ({'prep-diarization-mode': select, 'prep-diarization-missing': note})[id]};
  const API = {post: async url => { if (url !== '/api/preparer/speaker_packages' || !answer) { throw Error('no answer'); } return answer; }};
  FUNCTION
  await loadPreparerSpeakerPackages();
  const first = [select.value, select.options.map(option => option.disabled), note.hidden, {...select.attributes}];
  answer = {missing: []};
  await loadPreparerSpeakerPackages();
  return [first, [select.options.some(option => option.disabled), note.hidden, {...select.attributes}]];
};
(async () => console.log(JSON.stringify([
  await run({missing: ['pyannote.audio']}, 'auto'), await run({missing: []}, 'full'), await run({missing: null}, 'auto'),
  await run(null, 'full')])))();
""".replace("FUNCTION", function)], capture_output=True, text=True, timeout=30)
        self.assertEqual("", result.stderr)
        ready = [False, True, {}]
        self.assertEqual([
            [["off", [False, True, True], False, {"aria-describedby": "prep-diarization-missing"}], ready],
            [["full", [False, False, False], True, {}], ready],
            [["auto", [False, False, False], True, {}], ready],
            [["full", [False, False, False], True, {}], ready]], json.loads(result.stdout))
        core = ((build_frontend_js_dir() / 'app-core.js')).read_text(encoding="utf-8")
        opened = core.split("selectedLink.dataset.tab === 'preparer'")[1].split("} else if")[0]
        self.assertIn("loadPreparerSpeakerPackages();", opened)

    def test_the_page_and_the_server_say_the_same_in_every_language(self):
        with self.assertRaises(routes.AppError) as refused, \
                patch.object(routes, "get_missing_preparer_packages", return_value=["pyannote.audio"]):
            asyncio.run(routes.ensure_preparer_speaker_packages(routes.PreparerSettings(diarize=True), "python"))
        page = (ROOT / "app/static/index.html").read_text(encoding="utf-8")
        note = page.split('id="prep-diarization-missing" ')[1].split("</div>")[0]
        self.assertEqual(f'hidden data-i18n="{refused.exception.message_key}">{refused.exception.detail}', note)
        texts = {json.loads((ROOT / f"app/static/i18n/ui.{language}.json").read_text(encoding="utf-8"))[
            refused.exception.message_key] for language in ("en", "zh-CN", "ja", "es-419")}
        self.assertEqual(4, len(texts))
        for text in texts:
            for word in ("pyannote.audio", "intervaltree", "Linux", "AMD", "Update", "Pinokio"):
                self.assertIn(word, text)


if __name__ == "__main__":
    unittest.main()
