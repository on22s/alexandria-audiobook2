import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from tests.test_support import get_isolated_git_environment, requires_linux_queue_tools

REPO = Path(__file__).resolve().parents[2]


@requires_linux_queue_tools
class SubsetRunReceiptTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        shutil.copy2(REPO / "run_subset.sh", self.root)
        self.pairs = self.root / "run_subset.local.list"
        self.pairs.write_text("Synthetic Narrator Book One.wav|Synthetic Book.txt\n")
        shutil.copy2(REPO / "watch_subset.sh", self.root / "watch_subset.sh")
        helper = REPO / "run_chains/lib/subset_outputs.sh"
        if helper.exists():
            destination = self.root / "run_chains/lib/subset_outputs.sh"
            destination.parent.mkdir(parents=True)
            shutil.copy2(helper, destination)
        worker = self.root / "run_with_restart.sh"
        worker.write_text('#!' + sys.executable + '\nimport os,sys,zipfile\n'
                          'with open(os.environ["SUBSET_CALLS"], "a") as log:\n'
                          ' for flag in ("--audio", "--source"): print(sys.argv[sys.argv.index(flag)+1], file=log)\n'
                          'code=int(os.environ.get("SUBSET_PROBE_EXIT","0"))\n'
                          'if not code:\n'
                          ' with zipfile.ZipFile(sys.argv[sys.argv.index("--output")+1],"w") as archive:archive.writestr("fixture.txt","synthetic")\n'
                          'raise SystemExit(code)\n')
        worker.chmod(0o700)
        binary = self.root / "bin"
        binary.mkdir()
        for name, text in (("notify-send", '#!/bin/sh\nexit 0\n'),
                           ("tmux", '#!/bin/sh\nif [ ! -f "$SUBSET_TMUX_STATE" ]; then touch "$SUBSET_TMUX_STATE"; exit 0; fi; exit 1\n')):
            path = binary / name
            path.write_text(text)
            path.chmod(0o700)
        self.calls = self.root / "calls"
        self.env = dict(os.environ, AUDIO_DIR=str(self.root / "audio"), SOURCE_DIR=str(self.root / "sources"),
                        SUBSET_CALLS=str(self.calls),
                        PATH=str(binary) + os.pathsep + os.environ['PATH'],
                        SUBSET_TMUX_STATE=str(self.root / "tmux-seen"))
        self.output = self.root / "test_corpus_output"
        self.output.mkdir()
        for folder, files in (("audio", ["Synthetic Narrator Book One.wav", "One.wav", "Part one.wav",
                                          "Sample One.wav", "Sample Two.wav"]),
                              ("sources", ["Synthetic Book.txt", "One.txt", "Book one.txt", "Book $USER.txt",
                                            "Sample One.epub", "Sample Two.txt"])):
            (self.root / folder).mkdir()
            for name in files:
                (self.root / folder / name).touch()

    def run_script(self, script, **env):
        return subprocess.run(["bash", str(self.root / script)], env=dict(self.env, **env),
                              cwd=self.root.parent, capture_output=True, text=True, timeout=10)

    def test_missing_list_explains_format_before_requiring_directories(self):
        self.pairs.unlink()
        result = self.run_script("run_subset.sh", AUDIO_DIR="", SOURCE_DIR="")
        self.assertNotEqual(0, result.returncode)
        self.assertIn(self.pairs.name, result.stderr)
        self.assertIn("wav|source", result.stderr)
        self.assertFalse(self.calls.exists())
        self.assertFalse((self.output / "DONE.flag").exists())

    def test_invalid_list_never_starts_a_partial_run(self):
        first = "One.wav|One.txt\n"
        for content in ("", first + "Two.wav", first + "|Two.txt", first + "Two.wav|",
                        first + "Two.wav|Two.txt|extra"):
            with self.subTest(content=content):
                self.pairs.write_text(content)
                result = self.run_script("run_subset.sh")
                self.assertNotEqual(0, result.returncode)
                self.assertIn(self.pairs.name, result.stderr)
                self.assertFalse(self.calls.exists())
                self.assertFalse((self.output / "DONE.flag").exists())

    def test_refused_start_preserves_both_receipts(self):
        valid = "One.wav|One.txt\n"
        for content, settings in ((None, {}), (valid + "bad line", {}),
                                  (valid, {"AUDIO_DIR": ""}), (valid, {"SOURCE_DIR": ""})):
            with self.subTest(content=content, settings=settings):
                if content is None:
                    self.pairs.unlink()
                else:
                    self.pairs.write_text(content)
                flags = [self.output / name for name in ("DONE.flag", "ABORTED.flag")]
                for flag in flags:
                    flag.write_bytes(flag.name.encode())
                result = self.run_script("run_subset.sh", **settings)
                self.assertNotEqual(0, result.returncode)
                for key in settings:
                    field = key.removesuffix("_DIR").lower()
                    self.assertEqual(f"Invalid run_subset.local.list line 1 {field}. Set {key}.\n",
                                     result.stderr)
                self.assertFalse(self.calls.exists())
                for flag in flags:
                    self.assertTrue(flag.exists(), flag.name)
                    self.assertEqual(flag.name.encode(), flag.read_bytes())

    def test_preflight_collects_format_stem_duplicate_and_input_errors(self):
        receipt = self.output / "DONE.flag"
        receipt.write_text("prior")
        self.pairs.write_text("One.wav|One.txt\nwrong separator\n.wav|Missing.txt\n"
                              "other/One.wav|Absent.txt\nLater.wav|One.txt\n")
        result = self.run_script("run_subset.sh")
        self.assertEqual(1, result.returncode)
        for detail in ("line 2. Expected wav|source", "line 3 audio. Empty output stem",
                       "line 3 source", "Duplicate output on lines 1 and 4", "line 4 audio",
                       "line 4 source", "line 5 audio"):
            self.assertIn(detail, result.stderr)
        for private in ("wrong separator", "Missing", "Absent", "One.wav", str(self.root)):
            self.assertNotIn(private, result.stdout + result.stderr)
        self.assertFalse(self.calls.exists())
        self.assertEqual("prior", receipt.read_text())

    def test_duplicate_outputs_report_only_line_numbers_before_dispatch(self):
        for name in ("audio/a/Clip.wav", "audio/b/Clip.wav", "audio/Clip.flac",
                     "sources/a/Clip.txt", "sources/b/Clip.txt", "sources/Other.txt"):
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.touch()
        first = "a/Clip.wav|a/Clip.txt\n"
        for content, lines in ((first * 2, "1 and 2"),
                               (first + "b/Clip.wav|b/Clip.txt\n", "1 and 2"),
                               ("# list\n" + first + "\nClip.flac|Other.txt\n", "2 and 4")):
            with self.subTest(content=content):
                self.pairs.write_text(content)
                result = self.run_script("run_subset.sh")
                self.assertNotEqual(0, result.returncode)
                self.assertEqual(f"Duplicate output on lines {lines}.\n", result.stderr)
                self.assertEqual("", result.stdout)
                self.assertFalse(self.calls.exists())

    def test_invalid_fields_explain_separator_and_stop_before_dispatch(self):
        for row in ("One|Two.wav|Two.txt", "Two.wav|One|Two.txt", " \t|Two.txt", "Two.wav|\t "):
            with self.subTest(row=row):
                self.pairs.write_text("One.wav|One.txt\n" + row + "\n")
                result = self.run_script("run_subset.sh")
                self.assertNotEqual(0, result.returncode)
                self.assertIn("line 2", result.stderr)
                self.assertIn("'|' cannot appear in a path", result.stderr)
                self.assertFalse(self.calls.exists())

    def test_skip_blank_lines_and_comments_but_require_a_pair(self):
        notes = "  # example | comment\n\n \t\n"
        self.pairs.write_text(notes)
        result = self.run_script("run_subset.sh")
        self.assertNotEqual(0, result.returncode)
        self.assertFalse(self.calls.exists())
        self.pairs.write_text(notes + "One.wav|One.txt\n\n# end\n")
        result = self.run_script("run_subset.sh")
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertRegex((self.output / "DONE.flag").read_text(), r"(?m)^Books: +1$")

    def test_strip_initial_bom_and_trim_both_fields(self):
        self.pairs.write_bytes(b"\xef\xbb\xbf \tPart one.wav \t| \tBook one.txt\t \r\n"
                               b"\xef\xbb\xbfOne.wav|One.txt\r\r\n")
        result = self.run_script("run_subset.sh")
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertEqual(f"{self.root}/audio/Part one.wav\n{self.root}/sources/Book one.txt\n"
                         f"{self.root}/audio/One.wav\n{self.root}/sources/One.txt\n",
                         self.calls.read_bytes().decode())
        self.assertTrue((self.output / "dataset_One.zip").exists())
        self.assertTrue((self.output / "dataset_Part one.zip").exists())

    def test_missing_inputs_report_each_line_and_field_before_dispatch(self):
        receipt = self.output / "DONE.flag"
        receipt.write_text("prior")
        self.pairs.write_text("One.wav|One.txt\n# note\nMissing.wav|One.txt\nOther.wav # note|Absent.txt\n"
                              f"{self.root}/audio/|One.txt\n")
        result = self.run_script("run_subset.sh")
        self.assertNotEqual(0, result.returncode)
        for line, field in ((3, "audio"), (4, "audio"), (4, "source"), (5, "audio")):
            self.assertIn(f"line {line} {field}", result.stderr)
        for private in ("Missing", "Absent", "One.wav", str(self.root)):
            self.assertNotIn(private, result.stderr + result.stdout)
        self.assertFalse(self.calls.exists())
        self.assertEqual("prior", receipt.read_text())

        unreadable = self.root / "sources/Private.txt"
        unreadable.touch(mode=0)
        if not os.access(unreadable, os.R_OK):  # root can read mode 000
            self.pairs.write_text("One.wav|One.txt\nPart one.wav|Private.txt\n")
            result = self.run_script("run_subset.sh")
            self.assertNotEqual(0, result.returncode)
            self.assertIn("line 2 source", result.stderr)
            self.assertNotIn("Private", result.stderr)
            self.assertFalse(self.calls.exists())

    def test_empty_stem_is_refused_even_for_existing_file(self):
        (self.root / "audio/.wav").touch()
        self.pairs.write_text("One.wav|One.txt\n.wav|One.txt\n")
        result = self.run_script("run_subset.sh")
        self.assertNotEqual(0, result.returncode)
        self.assertIn("line 2", result.stderr)
        self.assertFalse(self.calls.exists())

    def test_literal_pairs_reach_worker_in_order(self):
        audio, source = self.root / "Two.wav", self.root / "Two.epub"
        audio.touch()
        source.touch()
        self.pairs.write_bytes(f"Part one.wav|Book $USER.txt\r\n{audio}|{source}".encode())
        result = self.run_script("run_subset.sh")
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertEqual([str(self.root / "audio/Part one.wav"), str(self.root / "sources/Book $USER.txt"),
                          str(audio), str(source), ""], self.calls.read_bytes().decode().split("\n"))
        self.assertRegex((self.output / "DONE.flag").read_text(), r"(?m)^Books: +2$")

    def test_only_the_local_list_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy2(REPO / ".gitignore", tmp)
            env = get_isolated_git_environment({"GIT_CONFIG_GLOBAL": os.devnull})
            subprocess.run(["git", "init", "-q"], cwd=tmp, env=env, check=True)
            example = REPO / "run_subset.example.list"
            result = subprocess.run(["git", "check-ignore", "--", self.pairs.name, example.name],
                                    cwd=tmp, env=env, capture_output=True, text=True)
            self.assertEqual([self.pairs.name], result.stdout.splitlines(), result.stderr)
            self.assertTrue(example.is_file())
        shutil.copy2(example, self.pairs)
        result = self.run_script("run_subset.sh")
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertTrue(self.calls.exists())

    def test_both_completion_receipts_preserve_full_zip_name_and_actual_size(self):
        result = self.run_script("run_subset.sh")
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        archive = self.output / "dataset_Synthetic Narrator Book One.zip"
        self.assertTrue(archive.exists())
        for script in (None, "watch_subset.sh"):
            if script:
                result = self.run_script(script)
                self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            receipt = (self.output / "DONE.flag").read_text()
            self.assertIn(archive.name, receipt)
            self.assertIn(str(archive.stat().st_size), receipt)

    def test_each_run_clears_prior_status_and_preserves_prior_zip_artifacts(self):
        previous = self.output / "prior.zip"
        previous.write_bytes(b"prior archive")
        for code in (1, 130, 0):
            with self.subTest(code=code):
                for name in ("DONE.flag", "ABORTED.flag"):
                    (self.output / name).write_text("previous status")
                result = self.run_script("run_subset.sh", SUBSET_PROBE_EXIT=str(code))
                self.assertEqual(code, result.returncode, result.stdout + result.stderr)
                self.assertEqual(code == 0, (self.output / "DONE.flag").exists())
                self.assertEqual(code == 130, (self.output / "ABORTED.flag").exists())
                self.assertEqual(b"prior archive", previous.read_bytes())
