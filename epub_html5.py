"""Read a ``text/html`` EPUB chapter as a browser does, and write it as XHTML.

Import, alignment and the read-along export call :meth:`Html5Reader.get_chapter`
for each chapter, and give the XHTML to the code that reads XHTML chapters. So one
function decides which parser reads a chapter, and the readers agree on its words.

No word may get lost, joined to the next one, or moved on the way. If the library
is missing or fails, or if its tree lacks a letter or a pause that the older
HTML code reads, or has them in another order, that code reads the chapter as
before, and a warning says so.

The library runs in a process of its own (``epub_html5_helper.py``), because a
damaged page can make it crash, hang or fill the memory.
"""
from __future__ import annotations

from collections import Counter
from html import escape, unescape
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import alexandria_alignment as al
from epub_html5_helper import PAUSE, STYLESHEET, get_pause_tags, get_xml_text, receive, send

PAUSE_TAGS = get_pause_tags()
_SPECIAL_TEXT = al.HTML_SKIPPED_TAGS | al.HTML_RCDATA_TAGS | {
    "pre", "xmp", "iframe", "noembed", "noframes", "plaintext", "noscript",
}
_SPECIAL_MARKUP = re.compile(
    rb"<!|<(?:" + b"|".join(tag.encode() for tag in sorted(_SPECIAL_TEXT)) + rb")[\s/>]", re.I)

INSTALL_SELECTOLAX_COMMAND = "pip install --force-reinstall selectolax==1.0.2"
INSTALL_SELECTOLAX_HINT = (
    "Install selectolax==1.0.2 "
    f"(uv pip install --reinstall-package selectolax -r app/requirements.txt or {INSTALL_SELECTOLAX_COMMAND})."
)

_HELPER = Path(__file__).resolve().with_name("epub_html5_helper.py")
# For one chapter. The read-along export takes no larger chapter either.
_MAX_PAGE_BYTES = 8 * 1024 * 1024
_MAX_MEMORY = 400 * 1024 * 1024
_MAX_SECONDS = 10
# For one book. The older reader then reads the rest of it.
_MAX_FAILURES = 3
_MAX_BOOK_SECONDS = 60
_SELF_CLOSED_RE = re.compile(r"""(?:[\s"']|\A<[^\s/>]+)/>\Z""")
_STYLESHEET_RE = re.compile(STYLESHEET.encode() + b'([^"]*)')
_warned = set()


def _get_words(text):
    """Return the letters and digits, with only a space or a pause between two words."""
    return re.sub(r"[\W_]+", lambda match: f" {PAUSE} " if PAUSE in match[0] else " ", text).strip(" \0")


def _has_words_in_order(words, older):
    """Say whether ``words`` has each letter, space and pause of the older reading, in its order."""
    rest = iter(words)
    return all(char in rest for char in older)


class _OldReading(al.HtmlFlowParser):
    """What the older HTML code reads aloud, and what the new parser must know."""

    def __init__(self, **options):
        super().__init__(**options)
        self.deadline = time.monotonic() + _MAX_SECONDS
        self.shown = []
        self.ids = Counter()
        self.xhtml = b""
        self._self_closed = []  # (end offset, tag)

    def parse_starttag(self, i):
        if time.monotonic() > self.deadline:
            raise TimeoutError("it takes too long")
        end = super().parse_starttag(i)
        if end > 0 and self.lasttag not in al.HTML_VOID_TAGS and _SELF_CLOSED_RE.search(self.rawdata[i:end]):
            self._self_closed.append((end, self.lasttag))
        return end

    def handle_starttag(self, tag, attrs):
        self.ids.update({value for name, value in attrs if name in ("id", "xml:id") and value is not None})
        super().handle_starttag(tag, attrs)

    def on_start(self, tag, attrs):
        super().on_start(tag, attrs)
        if tag in PAUSE_TAGS:
            self.shown.append(PAUSE)

    def on_end(self, tag):
        super().on_end(tag)
        if tag in PAUSE_TAGS:
            self.shown.append(PAUSE)

    def on_text(self, data):
        super().on_text(data)
        if self.cdata_elem not in al.HTML_SKIPPED_TAGS:
            self.shown.append(get_xml_text(data))

    def close(self):
        # Python 3.10.11 reads a tag that the end of the file cuts as text.
        if self.cdata_elem or not self.rawdata.startswith("<"):
            super().close()

    def get_pages(self, markup):
        """Return the page for the new parser, then the page that this reader shows."""
        if self.cdata_elem in al.HTML_SKIPPED_TAGS:
            raise ValueError(f"<{self.cdata_elem}> has no end tag")
        # HTML5 ignores the slash of <script src="x"/>, and the rest of the
        # chapter would be a script. A book that writes this means an empty tag.
        parts, start = [], 0
        for end, tag in self._self_closed:
            parts += markup[start:end - 2], f"></{tag}>"
            start = end
        yield "".join(parts) + markup[start:]
        yield "".join(self.parts)


def _get_mac_memory(pid):
    """Return the memory that macOS counts for a process, or too much if it does not say."""
    import ctypes

    usage = (ctypes.c_uint64 * 12)()  # rusage_info_v0, and ri_phys_footprint is its tenth number
    failed = ctypes.CDLL("/usr/lib/libSystem.B.dylib").proc_pid_rusage(pid, 0, ctypes.byref(usage))
    return sys.maxsize if failed else usage[9]


class _Helper:
    """The process that runs ``epub_html5_helper.py``. It cannot outlive the app."""

    def __init__(self):
        self._is_ready = False
        self._reason = ""
        self._process = self._job = None
        command = [sys.executable, str(_HELPER), str(os.getpid()), str(_MAX_MEMORY), str(_MAX_SECONDS)]
        options = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL}
        if sys.platform != "win32":
            if sys.platform == "darwin":
                _get_mac_memory(os.getpid())  # an error must come here, and not in the thread that watches
            self._process = subprocess.Popen(command, **options)
            return
        # The command-line tools start with only the root on sys.path.
        app_dir = str(_HELPER.with_name("app"))
        if app_dir not in sys.path:
            sys.path.append(app_dir)
        from windows_subprocess_job import WindowsSubprocessJob
        from windows_subprocess_owner import _popen_owned_python

        try:
            # Windows ends the process when this job closes, so also when the app ends.
            self._job = WindowsSubprocessJob(memory_limit=_MAX_MEMORY)
            self._process = _popen_owned_python(command, creationflags=subprocess.CREATE_NO_WINDOW, **options)
            self._job.apply_process_membership(int(self._process._handle))
        except BaseException:
            self.close()
            raise

    def get_answer(self, ids, page, deadline):
        """Return the XHTML of the page, and the text that it shows."""
        done = threading.Event()
        watcher = threading.Thread(target=self._stop_at_limit, args=(done, deadline), daemon=True)
        watcher.start()
        try:
            return self._get_answer(ids, page)
        except (EOFError, OSError) as error:
            self._process.kill()
            raise RuntimeError(self._reason or f"it ended with code {self._process.wait()}") from error
        finally:
            done.set()
            watcher.join()

    def _get_answer(self, ids, page):
        source, target = self._process.stdout, self._process.stdin
        if not self._is_ready:
            receive(source, 0)
            try:
                reason = receive(source, 1000).decode("utf-8", "replace")
            except EOFError:
                if self._reason:
                    raise
                reason = "selectolax does not load"
            if reason:
                raise ImportError(reason)
            self._is_ready = True
        send(target, ids, page)
        reason = receive(source, 1000).decode("utf-8", "replace")
        if reason:
            raise ValueError(reason)
        # The app must hold and read this too. A good chapter hardly grows.
        limit = 2 * len(page) + 1024 * 1024
        return receive(source, limit), receive(source, limit).decode("utf-8")

    def _stop_at_limit(self, done, deadline):
        pause = 0.02 if sys.platform == "darwin" else _MAX_SECONDS
        while not done.wait(max(0, min(pause, deadline - time.monotonic()))):
            if time.monotonic() >= deadline:
                self._reason = "it takes too long"
            elif sys.platform == "darwin" and _get_mac_memory(self._process.pid) > _MAX_MEMORY:
                self._reason = "it needs too much memory"
            else:
                continue
            self._process.kill()
            return

    def close(self):
        if self._process is not None:
            self._process.kill()
            self._process.wait()
            for pipe in (self._process.stdin, self._process.stdout):
                try:
                    pipe.close()
                except OSError:  # a part of a page was still in it
                    pass
        if self._job is not None:
            self._job.close()


class Html5Reader:
    """Reads the ``text/html`` chapters of one book. Use it with ``with``, in one thread.

    The first such chapter starts the helper process, and the end of the book stops it.
    """

    def __init__(self):
        self.install_command = ""  # what the user must run if the package is missing
        self._helper = None
        self._event_helper = None
        self._event_seconds = 0.0
        self._failures = 0
        self._seconds = 0.0
        self._stopped = ""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._helper is not None:
            self._helper.close()
            self._helper = None
        if self._event_helper is not None:
            self._event_helper.close()
            self._event_helper = None

    def get_xhtml_events(self, page):
        """Return lossless start, end and text events for large XHTML pages.

        Keep this optional pass separate so it cannot use up the HTML
        reader's time or retries. A failed helper retires for this book.
        """
        # For sparse pages the pipe costs more than parsing the tags.
        if (len(page) < 16 * 1024 or len(page) > _MAX_PAGE_BYTES
                or not 512 <= page.count(b"<") <= 50_000 or _SPECIAL_MARKUP.search(page)
                or self._event_seconds >= _MAX_BOOK_SECONDS):
            return None
        start = time.monotonic()
        try:
            self._event_helper = self._event_helper or _Helper()
            events, _ = self._event_helper.get_answer(b"", page, start + _MAX_SECONDS)
            return json.loads(events) if events else None
        except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            self._event_seconds = _MAX_BOOK_SECONDS
            if self._event_helper is not None:
                self._event_helper.close()
                self._event_helper = None
            return None
        finally:
            self._event_seconds += time.monotonic() - start

    def get_chapter(self, data, media_type, resource, *, on_warning=None, get_stylesheet=None):
        """Return the old reading of a ``text/html`` chapter with its ``xhtml``.

        None means that the caller reads the chapter as it always did: it is XHTML,
        its bytes cannot be decoded, or the new parser cannot read it.
        ``on_warning`` then gets the sentence for the user. ``get_stylesheet`` gets
        the link to each stylesheet, and returns the link to write.
        """
        if not al._is_html_document(media_type) or al._normalized_media_type(media_type) == al._XHTML_MEDIA_TYPE:
            return None
        try:
            markup = al.decode_epub_markup(data, resource=resource)
        except ValueError:
            return None  # the older code refuses it and says why
        message = self._stopped
        if not message:
            start = time.monotonic()
            try:
                if len(data) > _MAX_PAGE_BYTES:
                    raise ValueError(f"it has more than {_MAX_PAGE_BYTES >> 20} MB")
                return self._read(markup, get_stylesheet)
            except Exception as error:  # whatever happens, the older code reads the chapter
                message = f"{resource} is read with the older HTML reader: {error}"
                if isinstance(error, ImportError):
                    self.install_command = INSTALL_SELECTOLAX_COMMAND
                    message = self._stopped = (
                        f"{error}; HTML chapters are read with the older HTML reader. {INSTALL_SELECTOLAX_HINT}")
                _log_fallback(message, error, resource)
            finally:
                self._seconds += time.monotonic() - start
                if self._failures >= _MAX_FAILURES or self._seconds > _MAX_BOOK_SECONDS:
                    self._stopped = (
                        f"The HTML chapters after {resource} are read with the older HTML reader: the new one "
                        f"failed on {self._failures} chapters and took {self._seconds:.0f} seconds")
                    _log_fallback(self._stopped, None, resource)
        if on_warning is not None:
            on_warning(message)
        return None

    def _read(self, markup, get_stylesheet):
        old = _OldReading.read_chapter(markup, omit_hidden=True)
        for page in old.get_pages(markup):
            xhtml, shown = self._get_answer(old, page)
            # U+FFFD marks a damaged byte. decode_epub_markup accepts it only
            # where the older code does not read it aloud.
            older = "".join(old.shown)
            if (_has_words_in_order(_get_words(shown), _get_words(older))
                    and shown.count("\ufffd") <= older.count("\ufffd")):
                old.xhtml = _get_linked_xhtml(xhtml, get_stylesheet)
                return old
        raise ValueError("the new one leaves out, joins or moves some of its words")

    def _get_answer(self, old, page):
        ids = json.dumps([value for value, count in old.ids.items() if count == 1]).encode()
        page = page.encode("utf-8", "surrogatepass")
        while True:
            used = self._helper is not None
            try:
                self._helper = self._helper or _Helper()
                return self._helper.get_answer(ids, page, old.deadline)
            except Exception as error:
                self.close()
                # An earlier page can have damaged the memory of a used process.
                if not used or time.monotonic() >= old.deadline:
                    self._failures += not isinstance(error, ImportError)
                    raise


def _get_linked_xhtml(xhtml, get_stylesheet):
    """Write the link that the caller wants for each stylesheet, and remove the marks."""
    def get_link(match):
        href = unescape(match[1].decode("utf-8"))
        return escape(get_xml_text(get_stylesheet(href) if get_stylesheet else href)).encode("utf-8")

    return _STYLESHEET_RE.sub(get_link, xhtml)


def _log_fallback(message, error, resource):
    """Write the reason to the app's log and its diagnostics, once per run."""
    if message in _warned:
        return
    _warned.add(message)
    logging.getLogger("AlexandriaUI").warning("%s", message)
    # The app's own log. A command-line tool has none.
    diagnostics = sys.modules.get("review_startup")
    if diagnostics is not None:
        missing = isinstance(error, ImportError)
        diagnostics.record_failure(
            "epub_html5_fallback", error, task="epub_html5",
            operation="missing_selectolax" if missing else "parse_error",
            category="install-selectolax" if missing else None,
            resource=resource, level=logging.WARNING)
