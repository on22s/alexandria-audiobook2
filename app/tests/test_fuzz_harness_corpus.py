"""The fuzz harness argv builder keeps an explicit empty corpus from fuzzing blind.

An explicitly passed corpus directory used to suppress the checked-in seeds, so
a fresh empty scratch directory made libFuzzer start from random bytes. Random
bytes almost never parse as a ZIP container, so the run silently measured a
fraction of the real importer coverage. These tests pin the seed fallback and
its truthful warning, without importing Atheris.
"""
import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

COMMON_PATH = Path(__file__).parent.parent.parent / "tools" / "fuzz" / "_common.py"
spec = importlib.util.spec_from_file_location("aa2_fuzz_common", COMMON_PATH)
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)

HARNESS = ["fuzz_epub_raw.py"]
SEED_DIR = common.CORPUS_ROOT / "epub_raw"


def build(argv, corpus_name="epub_raw"):
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        result = common.default_fuzz_argv([*HARNESS, *argv], corpus_name=corpus_name)
    return result, err.getvalue()


class FuzzCorpusArgvTests(unittest.TestCase):
    def test_checked_in_epub_raw_corpus_keeps_its_synthetic_seeds(self):
        names = {path.name for path in SEED_DIR.iterdir() if path.is_file()}
        self.assertTrue(
            {
                "seed_epub2_ncx.epub",
                "seed_epub3_nav.epub",
                "seed_utf16_cdata.epub",
                "seed_corrupt_zip_central_directory.epub",
            }
            <= names,
            names,
        )

    def test_no_positional_corpus_uses_scratch_then_seeds(self):
        with patch.object(common.tempfile, "mkdtemp", return_value="/tmp/aa2-fuzz-fake"):
            argv, err = build([])
        self.assertEqual(str(SEED_DIR), argv[-1])
        self.assertEqual("/tmp/aa2-fuzz-fake", argv[-2])
        self.assertIn("writing grown corpus units", err)

    def test_explicit_empty_corpus_still_reaches_the_seeds(self):
        with tempfile.TemporaryDirectory() as scratch:
            empty = Path(scratch) / "empty"
            empty.mkdir()
            argv, err = build([str(empty)])
        self.assertIn(str(empty), argv)
        self.assertIn(str(SEED_DIR), argv)
        self.assertLess(argv.index(str(empty)), argv.index(str(SEED_DIR)))
        self.assertIn("is empty; adding checked-in synthetic seeds", err)

    def test_explicit_empty_corpus_after_double_dash_still_reaches_the_seeds(self):
        with tempfile.TemporaryDirectory() as scratch:
            empty = Path(scratch) / "empty"
            empty.mkdir()
            argv, err = build(["--", str(empty)])
        self.assertIn(str(SEED_DIR), argv)
        self.assertLess(argv.index(str(empty)), argv.index(str(SEED_DIR)))
        self.assertIn("is empty; adding checked-in synthetic seeds", err)

    def test_explicit_populated_corpus_is_left_alone(self):
        for relative in ("input.bin", "nested/input.bin"):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as scratch:
                corpus = Path(scratch) / "corpus"
                input_path = corpus / relative
                input_path.parent.mkdir(parents=True)
                input_path.write_bytes(b"seed")
                argv, err = build([str(corpus)])
                self.assertIn(str(corpus), argv)
                self.assertNotIn(str(SEED_DIR), argv)
                self.assertNotIn("aa2-fuzz:", err)

    def test_replay_file_does_not_gain_a_corpus(self):
        with tempfile.TemporaryDirectory() as scratch:
            crash = Path(scratch) / "crash-unit"
            crash.write_bytes(b"artifact")
            argv, err = build([str(crash)])
        self.assertNotIn(str(SEED_DIR), argv)
        self.assertNotIn("aa2-fuzz:", err)

    def test_empty_corpus_without_checked_in_seeds_warns_about_coverage(self):
        with tempfile.TemporaryDirectory() as scratch:
            empty = Path(scratch) / "empty"
            empty.mkdir()
            argv, err = build([str(empty)], corpus_name="missing_corpus")
        self.assertIn(str(empty), argv)
        self.assertNotIn(str(SEED_DIR), argv)
        self.assertIn("WARNING", err)
        self.assertIn("coverage will be limited", err)


if __name__ == "__main__":
    unittest.main()
