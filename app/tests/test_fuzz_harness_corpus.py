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
import stat
import struct
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile

assert hypothesis_profile.ACTIVE_SETTINGS is not None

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
    """Match each package refusal to the function that raised it (#4347, #4360)."""

    @contextlib.contextmanager
    def _expect_package_refusal(self, message, *, parser_message=None):
        import epub_package

        try:
            yield
        except ValueError as exc:
            self.assertEqual(message, str(exc))
            self.assertTrue(common.is_expected_epub_extract_value_error(exc))
            if parser_message is not None:
                self.assertIs(type(exc), ValueError)
                self.assertIsInstance(exc.__cause__, epub_package.EpubXmlEncodingError)
                self.assertEqual(parser_message, str(exc.__cause__))
                self.assertTrue(common.is_expected_epub_extract_value_error(exc.__cause__))
            extra = ValueError(message + " (extra)").with_traceback(exc.__traceback__)
            self.assertFalse(common.is_expected_epub_extract_value_error(extra))
        else:
            self.fail(f"Expected a package refusal: {message!r}")

        # A plain ValueError in the XML parser must still reach the fuzzer.
        with patch.object(epub_package, "get_epub_markup_refusal", return_value=ValueError(message)):
            try:
                epub_package.parse_epub_xml(b"<package/>")
            except ValueError as wrong_site:
                self.assertFalse(common.is_expected_epub_extract_value_error(wrong_site))
            else:
                self.fail("parse_epub_xml did not raise the planted error")

    def _assert_package_refusal(self, data, message, *, parser_message=None):
        from routers.script import extract_epub_text

        with self._expect_package_refusal(message, parser_message=parser_message):
            extract_epub_text("fuzz.epub", archive_bytes=data, include_report=True,
                              include_navigation_only=True)

    @given(member=st.sampled_from(["META-INF/container.xml", "OEBPS/content.opf", "OEBPS/nav.xhtml"]),
           kind=st.sampled_from([stat.S_IFLNK, stat.S_IFDIR, stat.S_IFIFO]),
           permissions=st.integers(0, 0o7777))
    @example(member="META-INF/container.xml", kind=stat.S_IFLNK, permissions=0o777)
    @example(member="META-INF/container.xml", kind=stat.S_IFDIR, permissions=0o755)
    def test_nonregular_zip_member_refusal_ignores_permission_bits(self, member, kind, permissions):
        from tests.test_epub_readaloud_uri import make_epub3

        buf = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(make_epub3())) as source, zipfile.ZipFile(buf, "w") as target:
            for name in source.namelist():
                info = zipfile.ZipInfo(name)
                if name == member:
                    # Keep the exact member name, even for a directory without a trailing slash.
                    info.create_system = 3
                    info.external_attr = (kind | permissions) << 16
                target.writestr(info, source.read(name))
        subject = f"archive member: {member}" if member.endswith(".xhtml") else "package member"
        reason = {stat.S_IFLNK: "symlink", stat.S_IFDIR: "directory", stat.S_IFIFO: "not a regular file"}
        self._assert_package_refusal(buf.getvalue(), f"Unsafe EPUB {subject}: {reason[kind]}")

    def test_package_names_and_declarations_require_their_own_site(self):
        from tests.test_epub_readaloud import _put_member
        from tests.test_epub_readaloud_uri import make_epub3

        book = make_epub3()
        container = "META-INF/container.xml"
        with zipfile.ZipFile(io.BytesIO(book)) as source:
            for name, label in ((container, "container.xml"), ("OEBPS/content.opf", "package document")):
                xml = source.read(name)
                with self.subTest(member=name, declaration="misplaced"):
                    self._assert_package_refusal(
                        _put_member(book, name, b"<!--lead-->" + xml),
                        f"Invalid EPUB: {label}: XML declaration is not at the start of the document")
                with self.subTest(member=name, declaration="unknown"):
                    self._assert_package_refusal(
                        _put_member(book, name, xml.replace(b'UTF-8', b'idna')),
                        f"Invalid EPUB: {label} declares an unknown encoding")
            for path, reason in ((b"", "Invalid"), (b"../book.opf", "Unsafe")):
                with self.subTest(path=path):
                    xml = source.read(container).replace(b"OEBPS/content.opf", path)
                    self._assert_package_refusal(_put_member(book, container, xml), f"{reason} EPUB package member")
        self._assert_package_refusal(_put_member(book, container, b"<container/>"),
                                     "Invalid EPUB: no rootfile found in container.xml")

    def test_repaired_opf_keeps_the_typed_declaration_refusal(self):
        import epub_package
        from tests.test_epub_readaloud import _put_member
        from tests.test_epub_readaloud_uri import make_epub3

        book = make_epub3()
        # Sigil repair reports the same package error as the primary parse
        # and keeps the exact typed parser refusal as its cause.
        for label, opf, expected in (
                ("misplaced",
                 b'<package refines">"#pub-i"><?xml version="1.0"?></package>',
                 "XML declaration is not at the start of the document"),
                ("unusable_encoding",
                 b' refines">"#pub-i"<?xml version="1.0" encoding="idna"?><package/>',
                 "XML declaration names an unusable encoding: idna"),
                ("multibyte_encoding",
                 b' refines">"#pub-i"<?xml version="1.0" encoding="shift_jis"?><package/>',
                 "multi-byte encodings are not supported"),
                ("multibyte_inside_decl",
                 b'<?xml version="1.0" refines">"#pub-i" encoding="shift_jis"?><package/>',
                 "multi-byte encodings are not supported"),
                ("unterminated_decl",
                 b' refines">"#pub-i"<?xml ' + b" " * 70000,
                 "XML declaration does not end within the read limit")):
            with self.subTest(case=label):
                message = ("Invalid EPUB: package document: XML declaration is not at the start of the document"
                           if label == "misplaced" else "Invalid EPUB: package document declares an unknown encoding")
                self._assert_package_refusal(_put_member(book, "OEBPS/content.opf", opf), message,
                                             parser_message=expected)

        # Typed EpubXmlEncodingError refusals still reject unknown messages,
        # empty codec names, and extra suffixes on exact messages.
        for bad_encoding_msg in (
                "planted unexpected",
                "XML declaration is not at the start of the document (extra)",
                "XML declaration does not end within the read limit (extra)",
                "multi-byte encodings are not supported (extra)",
                "XML declaration names an unusable encoding: "):
            with self.subTest(bad_encoding_msg=bad_encoding_msg):
                with patch.object(
                    epub_package,
                    "get_epub_declaration_refusal",
                    return_value=epub_package.EpubXmlEncodingError(bad_encoding_msg),
                ):
                    try:
                        epub_package.parse_epub_xml(b"<package/>")
                    except epub_package.EpubXmlEncodingError as exc:
                        self.assertFalse(common.is_expected_epub_extract_value_error(exc))
                    else:
                        self.fail(f"parse_epub_xml did not raise {bad_encoding_msg!r}")

    def test_zip_checks_accept_only_their_own_refusals(self):
        import epub_package
        from tests.test_epub_readaloud_uri import make_epub3

        compression = "Invalid EPUB package member: unsupported or unavailable compression method"
        limit = "Invalid EPUB package member: exceeds 32-byte limit"
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("META-INF/container.xml", b"<container/>")
        with patch.object(epub_package, "MAX_EPUB_XML_MEMBER_BYTES", 32):
            self._assert_package_refusal(make_epub3(), limit)
            for attr, value, expected in (
                    ("flag_bits", 1, "Unsafe EPUB package member: encrypted"),
                    ("compress_type", 99, compression),
                    ("file_size", -1, "Invalid EPUB package member: invalid size"),
                    ("file_size", 31, limit + " or changed"),
                    ("open", None, compression)):
                with self.subTest(attr=attr, value=value), zipfile.ZipFile(buf) as zf:
                    info = zf.getinfo("META-INF/container.xml")
                    if attr == "open":
                        change = patch.object(zf, "open", side_effect=RuntimeError("missing codec"))
                    else:
                        change = patch.object(info, attr, value)
                    with change, self._expect_package_refusal(expected):
                        epub_package._read_bounded_zip_member(
                            zf, info.filename, 32, unsafe_prefix="Unsafe EPUB package member")

            # _validate_zip_member_entry requires either the exact package
            # subject or a non-empty archive member name.
            for bad_prefix in (
                    "Unsafe EPUB archive member",
                    "Unsafe EPUB archive member: ",
                    "Unsafe EPUB package member (extra)",
                    "Unexpected prefix"):
                with self.subTest(bad_prefix=bad_prefix), zipfile.ZipFile(buf) as zf:
                    info = zf.getinfo("META-INF/container.xml")
                    with patch.object(info, "flag_bits", 1):
                        try:
                            epub_package._validate_zip_member_entry(info, unsafe_prefix=bad_prefix)
                        except ValueError as exc:
                            self.assertFalse(common.is_expected_epub_extract_value_error(exc))
                        else:
                            self.fail(f"_validate_zip_member_entry did not raise for {bad_prefix!r}")

    def test_changed_package_xml_size_refusal_is_expected(self):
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

        # Same exact message raised from another extraction function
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
                "Unsafe EPUB package member: directory",
                "Invalid EPUB package member: exceeds 42-byte limit",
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

        # Direct parse_epub_xml markup refusals require both EpubMarkupRefusal
        # and a documented prefix.
        for candidate, accepted in (
                (epub_package.EpubMarkupRefusal("EPUB resource is UTF-32 encoded."), True),
                (epub_package.EpubMarkupRefusal("planted unexpected"), False),
                (ValueError("EPUB resource is UTF-32 encoded."), False)):
            with self.subTest(candidate=repr(candidate)):
                with patch.object(epub_package, "get_epub_markup_refusal", return_value=candidate):
                    try:
                        epub_package.parse_epub_xml(b"<package/>")
                    except ValueError as exc:
                        self.assertEqual(accepted, common.is_expected_epub_extract_value_error(exc))
                    else:
                        self.fail(f"parse_epub_xml did not raise {candidate!r}")

        # UnsafeEpubMember and EpubAmbiguousResourceError checks require their
        # documented type and exact message shape at their own sites.
        try:
            epub_package.validate_retained_member_name("../escape.xhtml")
        except epub_package.UnsafeEpubMember as exc:
            self.assertTrue(common.is_expected_epub_extract_value_error(exc))
            plain = ValueError(str(exc)).with_traceback(exc.__traceback__)
            self.assertFalse(common.is_expected_epub_extract_value_error(plain))
            extra = epub_package.UnsafeEpubMember("../escape.xhtml")
            extra.args = (str(exc) + " (extra)",)
            extra = extra.with_traceback(exc.__traceback__)
            self.assertFalse(common.is_expected_epub_extract_value_error(extra))
        else:
            self.fail("validate_retained_member_name did not reject '../escape.xhtml'")

        resolver = epub_package.EpubResourceResolver(["OEBPS/CH1.xhtml", "OEBPS/Ch1.xhtml"])
        try:
            resolver.resolve("OEBPS/ch1.xhtml")
        except epub_package.EpubAmbiguousResourceError as exc:
            self.assertTrue(common.is_expected_epub_extract_value_error(exc))
            plain = ValueError(str(exc)).with_traceback(exc.__traceback__)
            self.assertFalse(common.is_expected_epub_extract_value_error(plain))
        else:
            self.fail("resolver.resolve did not reject ambiguous resource")
        try:
            resolver.resolve("OEBPS/ch1.xhtml", context="navigation document")
        except epub_package.EpubAmbiguousResourceError as exc:
            self.assertFalse(common.is_expected_epub_extract_value_error(exc))
        else:
            self.fail("resolver.resolve did not reject ambiguous navigation document")

        # Missing-element prefix from the wrong site is rejected for load_epub too.
        try:
            raise ValueError("Invalid EPUB: package document is missing manifest: 'book.opf'")
        except ValueError as wrong_load_site:
            self.assertFalse(common.is_expected_load_epub_value_error(wrong_load_site))


if __name__ == "__main__":
    unittest.main()
