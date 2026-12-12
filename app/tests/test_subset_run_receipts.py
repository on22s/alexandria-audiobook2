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

    def test_literal_pairs_reach_worker_in_order(self):
        self.pairs.write_bytes(b"Part one.wav|Book $USER.txt\r\n/fixture/Two.wav|/fixture/Two.epub")
        result = self.run_script("run_subset.sh")
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertEqual([str(self.root / "audio/Part one.wav"), str(self.root / "sources/Book $USER.txt"),
                          "/fixture/Two.wav", "/fixture/Two.epub"], self.calls.read_text().splitlines())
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
