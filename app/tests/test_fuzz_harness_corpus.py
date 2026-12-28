"""The fuzz harness argv builder keeps an explicit empty corpus from fuzzing blind.

An explicitly passed corpus directory used to suppress the checked-in seeds, so
a fresh empty scratch directory made libFuzzer start from random bytes. Random
bytes almost never parse as a ZIP container, so the run silently measured a
fraction of the real importer coverage. These tests pin the seed fallback and
its truthful warning, without importing Atheris.
"""
import ast
import contextlib
import importlib.util
import io
from pathlib import Path
import signal
import struct
import tempfile
import unittest
from unittest.mock import patch
import zipfile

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


class FuzzAlarmDisarmTests(unittest.TestCase):
    def test_normal_return_leaves_alarm_timer_armed(self):
        seen = []

        def target(data: bytes) -> None:
            seen.append(data)

        wrapped = common.disarm_alarm_on_crash(target)
        with patch.object(common.signal, "setitimer", create=True) as setitimer, \
                patch.object(common.signal, "ITIMER_REAL", 0, create=True):
            wrapped(b"ok")
        self.assertEqual([b"ok"], seen)
        setitimer.assert_not_called()

        if hasattr(signal, "setitimer") and hasattr(signal, "ITIMER_REAL"):
            prev_rem, prev_iv = signal.setitimer(signal.ITIMER_REAL, 60.0, 3.0)
            try:
                wrapped(b"still-armed")
                rem, iv = signal.getitimer(signal.ITIMER_REAL)
                self.assertGreater(rem, 0.0)
                self.assertEqual(3.0, iv)
            finally:
                signal.setitimer(signal.ITIMER_REAL, prev_rem, prev_iv)

    def test_uncaught_exception_disarms_alarm_and_propagates(self):
        for exc_cls, msg in (
                (RuntimeError, "planted crash"),
                (AssertionError, "invariant broken"),
                (KeyboardInterrupt, "interrupted")):
            with self.subTest(exc=exc_cls.__name__):
                def boom(_data: bytes, cls=exc_cls, text=msg) -> None:
                    raise cls(text)

                wrapped = common.disarm_alarm_on_crash(boom)
                with patch.object(common.signal, "setitimer", create=True) as setitimer, \
                        patch.object(common.signal, "ITIMER_REAL", 42, create=True):
                    with self.assertRaises(exc_cls) as raised:
                        wrapped(b"crash-input")
                self.assertEqual((msg,), raised.exception.args)
                setitimer.assert_called_once_with(42, 0)

                if hasattr(signal, "setitimer") and hasattr(signal, "ITIMER_REAL"):
                    prev_rem, prev_iv = signal.setitimer(signal.ITIMER_REAL, 60.0, 3.0)
                    try:
                        with self.assertRaises(exc_cls):
                            wrapped(b"crash-input")
                        self.assertEqual((0.0, 0.0), signal.getitimer(signal.ITIMER_REAL))
                    finally:
                        signal.setitimer(signal.ITIMER_REAL, prev_rem, prev_iv)

    def test_every_fuzz_harness_wraps_setup_target_with_disarm_alarm_on_crash(self):
        fuzz_dir = COMMON_PATH.parent
        harnesses = sorted(fuzz_dir.glob("fuzz_*.py"))
        self.assertGreaterEqual(len(harnesses), 4, harnesses)
        for path in harnesses:
            with self.subTest(harness=path.name):
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                setup_calls = [
                    node for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "Setup"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "atheris"
                ]
                self.assertEqual(1, len(setup_calls), path.name)
                call = setup_calls[0]
                self.assertGreaterEqual(len(call.args), 2, path.name)
                target_arg = call.args[1]
                self.assertIsInstance(target_arg, ast.Call, path.name)
                self.assertIsInstance(target_arg.func, ast.Name, path.name)
                self.assertEqual("disarm_alarm_on_crash", target_arg.func.id, path.name)


class FuzzEpubPackageRefusalTests(unittest.TestCase):
    """#4347: accept exact package XML size/change refusals, not unexpected errors."""

    def test_changed_package_xml_size_refusal_is_expected(self):
        import epub_package  # noqa: F401
        from routers.script import extract_epub_text

        container = (
            b'<?xml version="1.0"?>'
            b'<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
            b'<rootfiles><rootfile full-path="c.opf" '
            b'media-type="application/oebps-package+xml"/></rootfiles></container>'
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("META-INF/container.xml", container)
        data = bytearray(buf.getvalue())
        fake_len = len(container) + 1
        data[22:26] = struct.pack("<I", fake_len)
        cd = data.find(b"PK\x01\x02")
        self.assertNotEqual(-1, cd)
        data[cd + 24:cd + 28] = struct.pack("<I", fake_len)

        try:
            extract_epub_text(
                "fuzz.epub",
                archive_bytes=bytes(data),
                include_report=True,
                include_navigation_only=True,
            )
        except ValueError as exc:
            self.assertEqual("EPUB package XML exceeds the review limit or changed", str(exc))
            self.assertTrue(common.is_expected_epub_extract_value_error(exc))
        else:
            self.fail("extract_epub_text did not refuse changed package XML size")

    def test_oversized_stored_package_xml_refusal_is_expected(self):
        import epub_package
        from routers.script import extract_epub_text

        big_container = (
            b'<?xml version="1.0"?>'
            + b" " * (epub_package.MAX_PACKAGE_XML_BYTES + 1)
            + b"<container/>"
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("META-INF/container.xml", big_container)

        try:
            extract_epub_text(
                "fuzz.epub",
                archive_bytes=buf.getvalue(),
                include_report=True,
                include_navigation_only=True,
            )
        except ValueError as exc:
            self.assertEqual("EPUB package XML exceeds the review limit", str(exc))
            self.assertTrue(common.is_expected_epub_extract_value_error(exc))
        else:
            self.fail("extract_epub_text did not refuse oversized stored package XML")

    def test_negative_controls_still_crash_harness(self):
        import epub_package

        # Same exact message raised from the wrong function/file is rejected.
        try:
            raise ValueError("EPUB package XML exceeds the review limit or changed")
        except ValueError as wrong_site:
            self.assertFalse(common.is_expected_epub_extract_value_error(wrong_site))

        # Same exact message raised from another _EXTRACT_SITES function
        # (parse_epub_xml, not _read_bounded_zip_member) is also rejected.
        with patch.object(
            epub_package,
            "get_epub_markup_refusal",
            return_value=ValueError("EPUB package XML exceeds the review limit or changed"),
        ):
            try:
                epub_package.parse_epub_xml(b"<package/>")
            except ValueError as wrong_extract_site:
                self.assertFalse(common.is_expected_epub_extract_value_error(wrong_extract_site))
            else:
                self.fail("parse_epub_xml did not raise patched refusal")

        # Unexpected message (or extra suffix) from the real function is rejected.
        for bad_message in (
                "planted unexpected valueerror",
                "EPUB package XML exceeds the review limit (extra)"):
            with self.subTest(message=bad_message):
                with patch.object(epub_package, "MAX_PACKAGE_XML_BYTES", 10):
                    buf = io.BytesIO()
                    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
                        zf.writestr("META-INF/container.xml", b"0123456789ABCDEF")
                    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as zf:
                        try:
                            epub_package._read_bounded_zip_member(
                                zf,
                                "META-INF/container.xml",
                                10,
                                size_error=bad_message,
                            )
                        except ValueError as exc:
                            self.assertFalse(common.is_expected_epub_extract_value_error(exc))
                        else:
                            self.fail(f"_read_bounded_zip_member did not raise {bad_message!r}")

        # Missing-element prefix from the wrong site is rejected for load_epub too.
        try:
            raise ValueError("Invalid EPUB: package document is missing manifest: 'book.opf'")
        except ValueError as wrong_load_site:
            self.assertFalse(common.is_expected_load_epub_value_error(wrong_load_site))


if __name__ == "__main__":
    unittest.main()
