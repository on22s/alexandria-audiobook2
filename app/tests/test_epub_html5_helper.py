"""The process that runs the HTML parser. Whatever a page does to it, the app lives and reads the book.

The bad pages are real: each of them stopped the app, or took minutes or gigabytes,
when the parser ran inside the app. No test compares a time. A test waits until
something happened, and a limit only ends a test that failed. Synthetic text only.
Windows and macOS run this file too (xplat-native.yml).
"""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import epub_html5
import epub_html5_helper
import epub_readaloud
from routers.script import extract_epub_text
from tests.test_epub_readaloud_title_prefix import _build
from tests.test_readaloud_hidden_text_refusal import _book

HTML, XHTML = "text/html", "application/xhtml+xml"
GOOD = "<p>One <b>good</b> page.<p>Two."
ROOT = Path(epub_html5.__file__).parent
BAD_PAGES = {
    "characters that crash the library": "<p>" + "&nGt;" * 6000,
    "characters that crash it in an attribute": f"<p title='{'&nLt;' * 6000}'>w</p>",
    # A few KB that need gigabytes.
    "unclosed ids": "".join(f'<p><b id="b{i}">w{i}' for i in range(3000)),
    "unclosed fonts": "".join(f"<p><font size={i}>w{i}" for i in range(3000)),
    "wrong end tags": "".join(f"<p><b id=b{i}>w</i>" for i in range(1500)),
    "tags closed in a cell": "".join(f"<b id=b{i}><table><td></b>w</td></table><p>w" for i in range(1500)),
    "a long attribute on an open tag": f'<p><a title="{"word " * 12000}">' + "".join(f"<p>w{i}" for i in range(3000)),
}
# #4552: chapters exceeding the text/html nesting-depth or tag-count cap are
# refused early instead of stalling the parser.
REFUSED_BAD_PAGES = {
    "open tags": "<div>" * 300_000 + "w",
}


# For good pages, so that a slow computer reads them too.
_patient = patch.multiple(epub_html5, _MAX_SECONDS=1000, _MAX_BOOK_SECONDS=1_000_000)


@contextlib.contextmanager
def _started():
    """Give the processes that the block starts."""
    processes, start = [], epub_html5._Helper.__init__

    def init(helper):
        start(helper)
        processes.append(helper._process)

    with patch.object(epub_html5._Helper, "__init__", init):
        yield processes


def _import(raw):
    """Return the words of the book, and which of its chapters the older code read."""
    text, details = extract_epub_text("t.epub", archive_bytes=raw, include_navigation_only=True)[:2]
    notice = (details or {}).get("html_reader_warning", {"count": 0, "resource": ""})
    return " ".join(text.split()), notice["count"], notice["resource"]


def _read(html5_reader, page, **options):
    chapter = html5_reader.get_chapter(f"<html><body>{page}</body></html>".encode(), HTML, "ch1", **options)
    return chapter and chapter.xhtml.decode()


class BadPageTests(unittest.TestCase):
    """The older code reads the bad chapter as before, and the parser reads the chapters around it."""

    def test_each_bad_page_ends_only_its_helper(self):
        def read(name):
            raw = _book([GOOD, BAD_PAGES[name], GOOD], HTML)
            return raw, _import(raw)

        # Several imports at once, as in the server.
        with patch("epub_html5._log_fallback"), ThreadPoolExecutor(4) as pool:
            results = list(pool.map(read, BAD_PAGES))
        for name, (raw, (words, count, resource)) in zip(BAD_PAGES, results, strict=True):
            with self.subTest(name), patch("epub_html5._Helper", side_effect=ImportError):
                self.assertEqual(_import(raw)[0], words)
                # Another C library may survive the first two pages.
                self.assertIn((count, resource), [(1, "OEBPS/ch2.xhtml")] + [(0, "")] * ("crash" in name))
        for name, page in REFUSED_BAD_PAGES.items():
            raw = _book([GOOD, page, GOOD], HTML)
            for use_helper in (True, False):
                with self.subTest(name=name, use_helper=use_helper), (
                        contextlib.nullcontext() if use_helper
                        else patch("epub_html5._Helper", side_effect=ImportError)):
                    with self.assertRaisesRegex(ValueError, "nesting depth limit|tag count limit"):
                        _import(raw)

    def test_one_bad_page_in_a_long_book(self):
        pages = [f"<p>w{i}<p>x{i}" for i in range(300)]
        pages[150] = BAD_PAGES["wrong end tags"]
        with _started() as processes, patch("epub_html5._log_fallback"):
            words, count, resource = _import(_book(pages, HTML))
        self.assertEqual((1, "OEBPS/ch151.xhtml"), (count, resource))
        self.assertEqual([f"{letter}{i}" for i in range(300) if i != 150 for letter in "wx"],
                         [word for word in words.split() if word not in ("Zq", "w")])
        # The first one, another one because the first may have been damaged, and one for the rest.
        self.assertLessEqual(len(processes), 3)

    def test_a_good_book_uses_one_helper_and_leaves_none(self):
        raw = _book([GOOD, "<p>Three.", "<p>Four."], HTML)
        for read in (_import, lambda raw: _build(raw, ["One good page.", "Two.", "Three.", "Four."])):
            with _started() as processes:
                read(raw)
            self.assertEqual(1, len(processes))
            self.assertIsNotNone(processes[0].returncode)

    def test_a_book_without_html_chapters_starts_no_helper(self):
        raw = _book(["<p>One.</p>", "<p>Two.</p>"], XHTML)
        with _started() as processes:
            self.assertEqual("Zq One. Two.", _import(raw)[0])
            _build(raw, ["One.", "Two."])
        self.assertEqual([], processes)

    @_patient
    def test_ordinary_and_long_pages_go_to_the_parser(self):
        body = "".join(f'<p class="c" id="p{i}"><b>Word</b> <i>number</i> w{i}.</p>' for i in range(3000))
        words = "word " * 12
        rows = "".join(f'\n  <tr class="r">\n    <td class="c">{words}</td>\n    <td><b>w{i}</b></td>\n  </tr>' for i in range(20000))
        with epub_html5.Html5Reader() as html5_reader:
            for page in (body, body.replace("</b>", "", 40), "<table><tr><td>One.</td></tr></table>" + body,
                         "w</i class=c>" + "word <!-- c -->" * 6000,
                         f"<table>\n  <caption>{words}</caption>{rows}\n</table>", "<table><form>" + rows + "</form></table>",
                         f'<table class="t">\n  <tr>\n    <td>{words}</td>\n  </tr>\n</table>\n' * 6000,
                         "".join(f'<div><td class="c">{words}</td></div>' for _ in range(600)),
                         f"<table>{(words + '<!-- c -->') * 300}</table>",
                         f"<table><caption>{f'{words}<b>x</b>' * 6000}</caption></table>",
                         "".join(f'<p><b class="c"><a id="a{i}">w{i}' for i in range(6000)),
                         f"<font face='c'><font size='3'>{f'<p>{words}</p>' * 30_000}</font></font>", "<div>" * 2000 + body,
                         f"{'word ' * 200_000}{'</font>w' * 200}", f"{f'<p>{words}</p>' * 30_000}{'</i class=c>w' * 100}"):
                with self.subTest(page[:50]):
                    self.assertTrue(_read(html5_reader, page, on_warning=self.fail))


class LimitTests(unittest.TestCase):
    """What ends a helper, and when the reader stops trying."""

    def test_a_busy_helper_ends_at_the_deadline(self):
        with contextlib.closing(epub_html5._Helper()) as helper:
            with self.assertRaisesRegex(RuntimeError, "^it takes too long$"):
                helper.get_answer(b"[]", b"<div>" * 1_000_000, time.monotonic() + 1)
            self.assertIsNotNone(helper._process.wait(300))

    @_patient
    def test_a_page_may_not_fill_the_memory(self):
        page = '<p a="1" b="2" c="3">w</p>' * 100_000
        with epub_html5.Html5Reader() as html5_reader:
            self.assertTrue(_read(html5_reader, page, on_warning=self.fail))
        said = []
        with patch.object(epub_html5, "_MAX_MEMORY", 80 * 1024 * 1024), epub_html5.Html5Reader() as html5_reader:
            self.assertFalse(_read(html5_reader, page, on_warning=said.append))
            self.assertNotIn("too long", said[0])
            self.assertTrue(_read(html5_reader, GOOD, on_warning=self.fail))

    @_patient
    def test_a_page_may_not_grow_too_much_or_be_too_large(self):
        said = []
        with epub_html5.Html5Reader() as html5_reader:
            fonts = "".join(f"<font size={i}>" for i in range(20))
            self.assertFalse(_read(html5_reader, f"<p>{fonts}" + "<p>w" * 6000, on_warning=said.append))
            with patch.object(epub_html5, "_MAX_PAGE_BYTES", 1024 * 1024):
                self.assertFalse(_read(html5_reader, "word " * 250_000, on_warning=said.append))
        self.assertRegex(said[0], r"it gives \d{7} bytes, and the limit is \d{7}$")
        self.assertRegex(said[1], "it has more than 1 MB$")

    def test_the_older_reading_of_a_page_has_the_same_deadline(self):
        said = []
        with patch.object(epub_html5, "_MAX_SECONDS", -1), _started() as processes, epub_html5.Html5Reader() as html5_reader:
            self.assertFalse(_read(html5_reader, GOOD, on_warning=said.append))
        self.assertEqual((["ch1 is read with the older HTML reader: it takes too long"], []), (said, processes))

    def test_after_three_failures_the_older_code_reads_the_rest(self):
        raw = _book(["<p>One.", "<p>Two.", "<p>Three.", "<p>Four.", "<p>Five."], HTML)
        for name, change in (
                ("no process", patch.object(subprocess, "Popen", side_effect=OSError("no process"))),
                ("no file", patch.object(epub_html5, "_HELPER", ROOT / "missing.py")),
                ("another program", patch.object(epub_html5, "_HELPER", ROOT / "app" / "tests" / "__init__.py"))):
            with self.subTest(name), change, patch.object(epub_html5, "_Helper", side_effect=epub_html5._Helper) as start, \
                    patch.object(epub_html5, "_warned", set()), self.assertLogs("AlexandriaUI", "WARNING") as logs:
                self.assertEqual(("Zq One. Two. Three. Four. Five.", 5, "OEBPS/ch1.xhtml"), _import(raw))
                self.assertEqual(3, start.call_count)
                self.assertEqual(4, len(logs.output), logs.output)
                self.assertIn("The HTML chapters after OEBPS/ch3.xhtml are read with the older HTML reader: "
                              "the new one failed on 3 chapters", logs.output[3])

    def test_a_missing_package_is_asked_for_only_once_in_a_book(self):
        with patch.object(epub_html5, "_Helper", side_effect=ImportError("selectolax is not installed")) as start, \
                patch("epub_html5._log_fallback"):
            self.assertEqual(3, _import(_book(["<p>One.", "<p>Two.", "<p>Three."], HTML))[1])
        self.assertEqual(1, start.call_count)

    def test_the_second_try_has_the_deadline_of_the_first(self):
        helpers = [Mock(**{"get_answer.side_effect": side_effect}) for side_effect in (
            [(b"<p>One.</p>", "\0One.\0"), RuntimeError("damaged")], [RuntimeError("it takes too long")])]
        with patch.object(epub_html5, "_Helper", side_effect=helpers), patch("epub_html5._log_fallback"), \
                epub_html5.Html5Reader() as html5_reader:
            self.assertTrue(_read(html5_reader, "<p>One."))
            self.assertFalse(_read(html5_reader, "<p>One."))
        (_, first), (second,) = (helper.get_answer.call_args_list for helper in helpers)
        self.assertEqual(first, second)

    def test_a_lower_limit_of_the_system_stays(self):
        code = ("import resource as r, epub_html5_helper as h; r.setrlimit(r.RLIMIT_CPU, (500, 500))\n"
                "h._set_limit(r.RLIMIT_CPU, 900); print(*r.getrlimit(r.RLIMIT_CPU)); h._set_limit(r.RLIMIT_CPU, 90); print(*r.getrlimit(r.RLIMIT_CPU))")
        if sys.platform != "win32":
            paths = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "app")])}
            self.assertEqual(b"500 500\n90 500\n", subprocess.run([sys.executable, "-c", code], env=paths, capture_output=True, timeout=300).stdout)

    def test_a_book_that_takes_too_long_is_left_to_the_older_code(self):
        raw = _book([f"<p>w{i}" for i in range(9)], HTML)
        with patch.object(epub_html5, "_MAX_BOOK_SECONDS", 0), _started() as processes, \
                patch.object(epub_html5, "_warned", set()), self.assertLogs("AlexandriaUI", "WARNING") as logs:
            self.assertEqual((8, "OEBPS/ch2.xhtml"), _import(raw)[1:])
        self.assertEqual((1, 1), (len(processes), len(logs.output)))
        self.assertRegex(logs.output[0], "after OEBPS/ch1.xhtml .* failed on 0 chapters and took 0 seconds")


class HelperTests(unittest.TestCase):
    """One helper for each reader. It is replaced when it ends, and it ends with the app."""

    def test_two_threads_read_two_books_at_once(self):
        together, lost = threading.Barrier(2, timeout=60), []

        def read(name):
            with epub_html5.Html5Reader() as html5_reader:
                pages = [_read(html5_reader, f"<p>{name}{i}", on_warning=lost.append) for i in range(2)]
                process = html5_reader._helper._process
                together.wait()  # both of them run now
                if name == "a":
                    process.kill()
                    process.wait()
                together.wait()
                pages += [_read(html5_reader, f"<p>{name}{i}", on_warning=lost.append) for i in range(2, 30)]
                same = html5_reader._helper._process is process
                together.wait()
                return process.pid, same, pages

        with ThreadPoolExecutor(2) as pool:
            (first, first_same, first_pages), (second, second_same, second_pages) = pool.map(read, "ab")
        self.assertNotEqual(first, second)
        self.assertEqual((False, True, []), (first_same, second_same, lost))
        for name, pages in (("a", first_pages), ("b", second_pages)):
            self.assertEqual([f"<p>{name}{i}</p>" in page for i, page in enumerate(pages)], [True] * 30)

    def test_the_helper_ends_with_the_app_also_while_it_is_busy(self):
        # The helper gets the error pipe of the app, so the pipe ends only after both of them.
        code = """if True:
            import subprocess, sys, types, epub_html5 as e
            e.subprocess = types.SimpleNamespace(**{**vars(subprocess), "DEVNULL": 2})
            e._MAX_SECONDS, e._HELPER = int(sys.argv[1]), e.Path(sys.argv[2])
            send = e.send
            e.send = lambda *parts: (send(*parts), print("busy", flush=True))
            e._Helper().get_answer(b"[]", b"<div>" * 1_000_000, float("inf"))"""
        helper = ROOT / "epub_html5_helper.py"
        with tempfile.TemporaryDirectory() as folder:
            as_on_macos = Path(folder, "helper.py")
            as_on_macos.write_text(f"import runpy, sys\nsys.platform = 'darwin'\n"
                                   f"runpy.run_path({str(helper)!r}, run_name='__main__')", encoding="utf-8")
            # Linux and Windows end the helper at once. On macOS, the limit for its processor time does it.
            for name, seconds, file in {("native", 1 if sys.platform == "darwin" else 1_000_000, helper),
                                        *([("as on macOS", 1, as_on_macos)] if sys.platform == "linux" else [])}:
                paths = os.pathsep.join([str(ROOT), str(ROOT / "app"), os.environ.get("PYTHONPATH", "")])
                with self.subTest(name), subprocess.Popen(
                        [sys.executable, "-c", code, str(seconds), str(file)], env={**os.environ, "PYTHONPATH": paths},
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE) as app:
                    try:
                        self.assertEqual(b"busy", app.stdout.readline().strip())
                    finally:
                        app.kill()
                    app.communicate(timeout=300)

    def test_an_idle_helper_ends_with_the_app_and_ignores_an_interrupt(self):
        # A run in the background may ignore interrupts itself, and the helper would inherit that.
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))
        with epub_html5.Html5Reader() as html5_reader:
            self.assertIn("<b>good</b>", _read(html5_reader, GOOD))
            process = html5_reader._helper._process
            if sys.platform != "win32":  # there it has a console of its own
                process.send_signal(signal.SIGINT)
            self.assertIn("<p>Two.</p>", _read(html5_reader, GOOD))
            self.assertIs(process, html5_reader._helper._process)
            process.stdin.close()
            self.assertEqual(0, process.wait(300))

    def test_the_helper_gets_no_open_file_of_the_app(self):
        # A helper that had this pipe, or the file of a lock, would keep it open.
        source, target = os.pipe()
        os.set_inheritable(target, True)
        with open(source, "rb") as pipe, contextlib.closing(epub_html5._Helper()) as helper:
            os.close(target)
            closed = threading.Thread(target=pipe.read, daemon=True)
            closed.start()
            closed.join(60)
            self.assertFalse(closed.is_alive())
            self.assertIsNone(helper._process.poll())

    def test_linux_ends_the_helper_and_writes_no_copy_of_its_memory(self):
        code = ("import ctypes, os, sys, epub_html5_helper as h; h._apply_limits(int(sys.argv[1]) or os.getppid(), 10 ** 9)\n"
                "libc, sent = ctypes.CDLL(None), ctypes.c_int(); libc.prctl(2, ctypes.byref(sent)); print(sent.value, libc.prctl(3))")
        if sys.platform == "linux":
            paths = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "app")])}
            for parent, expected in (("0", b"9 0\n"), ("1", b"")):  # the second one lost its app before the call
                result = subprocess.run([sys.executable, "-c", code, parent], env=paths, stdout=subprocess.PIPE, timeout=300)
                self.assertEqual((0, expected), (result.returncode, result.stdout))

    def test_windows_gives_the_helper_a_job_before_it_gets_a_page(self):
        order, popen, handles = Mock(), subprocess.Popen, []

        def start(command, *, creationflags, **options):
            process = popen(command, **options)
            process._handle = getattr(process, "_handle", 77)
            handles.append(int(process._handle))
            return process

        modules = {"windows_subprocess_job": Mock(WindowsSubprocessJob=order.job),
                   "windows_subprocess_owner": Mock(_popen_owned_python=order.start)}
        order.start.side_effect, order.send.side_effect = start, epub_html5.send
        with patch.object(sys, "platform", "win32"), patch.dict(sys.modules, modules), \
                patch.object(subprocess, "CREATE_NO_WINDOW", 8, create=True), \
                patch.object(epub_html5, "send", order.send):
            with epub_html5.Html5Reader() as html5_reader:
                self.assertTrue(_read(html5_reader, GOOD, on_warning=self.fail))
            self.assertEqual(["job", "start", "job().apply_process_membership", "send", "job().close"],
                             [call[0] for call in order.mock_calls])
            order.job.assert_called_once_with(memory_limit=400 * 1024 * 1024)
            order.job().apply_process_membership.assert_called_once_with(*handles)
            self.assertEqual(8, order.start.call_args.kwargs["creationflags"])
            # A command-line tool starts without the folder of these modules.
            with patch.object(sys, "path", [str(ROOT)]):
                epub_html5._Helper().close()
                self.assertEqual([str(ROOT), str(ROOT / "app")], sys.path)
            # Without its limits, no helper may read a page.
            order.job().apply_process_membership.side_effect = OSError("refused")
            order.send.reset_mock(side_effect=False)
            with _started() as processes, epub_html5.Html5Reader() as html5_reader:
                self.assertFalse(_read(html5_reader, GOOD))
            order.send.assert_not_called()
            self.assertEqual([], processes)

    def test_macos_ends_a_helper_that_grows_too_much(self):
        # The first call checks that macOS has the function, before the helper starts.
        with patch.object(sys, "platform", "darwin"), \
                patch.object(epub_html5, "_get_mac_memory", side_effect=[0, 0, 0, 400 * 1024 * 1024 + 1]), \
                contextlib.closing(epub_html5._Helper()) as helper, self.assertRaisesRegex(RuntimeError, "^it needs too much memory$"):
            helper.get_answer(b"[]", b"<div>" * 1_000_000, float("inf"))
        if sys.platform == "darwin":
            self.assertGreater(epub_html5._get_mac_memory(os.getpid()), 1024 * 1024)

    def test_a_message_keeps_every_byte_and_its_limit(self):
        pipe = io.BytesIO()
        epub_html5_helper.send(pipe, b"", b"\n\r\x00\xff", b"x" * 100_000)
        pipe.seek(0)
        self.assertEqual([b"", b"\n\r\x00\xff"], [epub_html5_helper.receive(pipe, 4) for _ in range(2)])
        with self.assertRaises(ValueError):
            epub_html5_helper.receive(pipe, 99_999)
        with self.assertRaises(EOFError):
            epub_html5_helper.receive(io.BytesIO(b"\0" * 7), 9)
        with self.assertRaises(EOFError):
            epub_html5_helper.receive(io.BytesIO(b"\0" * 7 + b"\x02x"), 9)


if __name__ == "__main__":
    unittest.main()
