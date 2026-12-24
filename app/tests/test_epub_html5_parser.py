"""``text/html`` chapters are read as a browser reads them, by one function for every reader.

The XHTML that :func:`epub_html5.get_html5_chapter` writes goes to the code that
reads XHTML chapters. Without the parser, or if it fails, the older HTML code
reads the chapter. Synthetic text only.
"""
import contextlib
import hashlib
import io
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

from hypothesis import example, given, settings, strategies as st

import epub_html5
import epub_readaloud as reader
import review_startup
from routers.script import extract_epub_text
from tests import hypothesis_profile as _hypothesis_profile
from tests.test_epub_hidden_attribute import _is_legacy_tokenizer, _load_bytes, make_epub
from tests.test_epub_readaloud_title_prefix import _build, get_export_book
from tests.test_readaloud_hidden_text_refusal import _book

assert _hypothesis_profile.ACTIVE_SETTINGS is not None

HTML = "text/html"
XHTML = "application/xhtml+xml"
SVG_NS = "http://www.w3.org/2000/svg"
MATH_NS = "http://www.w3.org/1998/Math/MathML"
XHTML_NS = "http://www.w3.org/1999/xhtml"


def _norm(text: str) -> str:
    return " ".join(text.split())


def _import(raw):
    return extract_epub_text("t.epub", archive_bytes=raw)


def _read_along(raw):
    """Return the words that the export maps."""
    return reader.get_xhtml_segments(get_export_book(raw), "OEBPS/ch1.xhtml")[2]


def _get_exported_page(raw, chunks, *, qwen=False, name="OEBPS/ch1.xhtml"):
    built, _ = _build(raw, chunks, qwen=qwen)
    with zipfile.ZipFile(io.BytesIO(built)) as archive:
        return ET.fromstring(archive.read(name))


@contextlib.contextmanager
def _fresh_warnings():
    """Forget the warnings of this run, and give the log lines of the older reader."""
    epub_html5._warned.clear()
    logger, lines = logging.getLogger("AlexandriaUI"), []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    logger.addHandler(handler)
    try:
        yield lines
    finally:
        logger.removeHandler(handler)
        epub_html5._warned.clear()


class AriaHiddenAndCrossBoundaryTests(unittest.TestCase):
    """#3756 and #3758: badly nested text/html keeps its visible words in all three readers."""

    def test_issue_3756_aria_hidden_follows_html5_nesting_and_foster_parenting(self):
        cases = (
            ('<a aria-hidden="true">SEC<a>VIS</a></a>', "VIS"),
            ('<td aria-hidden="true">VIS</td>', "VIS"),
            ('<table aria-hidden="true"><p>VIS</p><tr><td>SEC</td></tr></table>', "VIS"),
            ('<keygen aria-hidden="true">VIS</keygen>', "VIS"),
        )
        for body, expected in cases:
            with self.subTest(body=body):
                raw = make_epub(body, media_type=HTML, toc_links=[])
                self.assertEqual(expected, _norm(_import(raw)))
                self.assertEqual(expected, _norm(_load_bytes(raw)))
                self.assertEqual(expected, _norm(_read_along(raw)))

    def test_issue_3758_end_tag_crossing_table_button_select_or_heading(self):
        cases = (
            ('<div><table><tr><td>A</td></tr></div><div hidden=""><table><tr><td>VIS</td></tr></table></div>', "A VIS"),
            ('<p>A <button>B</p><ul hidden=""><li>SEC<button>VIS</button></li></ul>', "A B VIS"),
            ('<p>A <select><option>B</p><div hidden=""><select><option>VIS</option></select></div>', "A B VIS"),
            ('<table><table></table><tr hidden=""><td>VIS</td></tr></table>', "VIS"),
            ('<h2 hidden="">SEC<td><h3>VIS</h3></td></h2>', "VIS"),
        )
        for body, expected in cases:
            with self.subTest(body=body):
                raw = make_epub(body, media_type=HTML, toc_links=[])
                self.assertEqual(expected, _norm(_import(raw)))
                self.assertEqual(expected, _norm(_load_bytes(raw)))
                self.assertEqual(expected, _norm(_read_along(raw)))


class OlderReaderTests(unittest.TestCase):
    """If the parser is missing or fails, the older HTML code reads the chapter, and the user can see it."""

    PAGE = "<p>Hello world.</p><p hidden=''>Secret.</p><p>Again.</p>"
    HINT = "uv pip install -r app/requirements.txt or pip install selectolax==1.0.2"

    def test_a_missing_package_warns_in_the_log_and_the_diagnostics(self):
        raw = make_epub(self.PAGE, media_type=HTML, toc_links=[])
        for read in (_import, _load_bytes):
            with self.subTest(read=read.__name__), tempfile.TemporaryDirectory() as folder, \
                    patch.dict(os.environ, ALEXANDRIA_DATA_DIR=folder), \
                    patch.object(epub_html5, "SELECTOLAX_AVAILABLE", False), _fresh_warnings() as lines:
                self.assertEqual("Hello world. Again.", _norm(read(raw)))
                self.assertEqual(1, len(lines), lines)
                self.assertIn("selectolax is not installed", lines[0])
                self.assertIn(self.HINT, lines[0])
                recorded = Path(review_startup.get_failure_log_path()).read_text(encoding="utf-8")
                for word in ("epub_html5_fallback", "missing_selectolax", "install-selectolax"):
                    self.assertIn(word, recorded)

    def test_the_import_result_names_the_package_once_for_all_chapters(self):
        raw = _book(["<p>One.</p>", "<p>Two.</p>", "<p>Three.</p>"], HTML)

        def get_notice(**options):
            result = extract_epub_text("t.epub", archive_bytes=raw, **options)
            self.assertEqual("Zq One. Two. Three.", _norm(result[0]))
            return result[1]

        for options in ({"include_navigation_only": True}, {"include_report": True},
                        {"include_navigation_only": True, "include_report": True}):
            with self.subTest(options=options):
                self.assertNotIn("readaloud_warning", get_notice(**options) or {})
                with patch.object(epub_html5, "SELECTOLAX_AVAILABLE", False), _fresh_warnings() as lines:
                    notice = get_notice(**options)
                self.assertEqual(1, len(lines), lines)
                self.assertEqual(lines[0] + " (3 chapters)", notice["readaloud_warning"])
                self.assertIn(self.HINT, notice["readaloud_warning"])
                self.assertNotIn("readaloud_warning_key", notice)
                # The page writes the sentence in the language of the app.
                reader = notice["html_reader_warning"]
                self.assertEqual((3, "OEBPS/ch1.xhtml"), (reader["count"], reader["resource"]))
                self.assertIn(reader["command"], self.HINT)
                self.assertTrue(reader["command"])

    def test_the_import_result_keeps_the_other_warnings(self):
        nav = ('<?xml version="1.0" encoding="GBK"?><html xmlns:epub="http://www.idpf.org/2007/ops"><nav epub:type="toc">'
               '<a href="ch1.xhtml">\u5c34\u5c2c</a></nav></html>')
        raw = make_epub("<p>One.</p>", media_type=HTML, nav_document=nav)
        options = {"archive_bytes": raw, "include_navigation_only": True}
        before = extract_epub_text("t.epub", **options)[1]
        self.assertEqual("script.upload.ambiguous-navigation", before["readaloud_warning_key"])
        with patch.object(epub_html5, "SELECTOLAX_AVAILABLE", False), _fresh_warnings() as lines:
            after = extract_epub_text("t.epub", **options)[1]
        self.assertEqual(f"{before['readaloud_warning']} {lines[0]}", after["readaloud_warning"])
        self.assertEqual(before["readaloud_warning_key"], after["readaloud_warning_key"])
        raw = make_epub("", raw_document="<html><body><td>One.</td><td>Two.</td></body></html>", media_type=HTML)
        with _fresh_warnings():
            notice = extract_epub_text("t.epub", archive_bytes=raw, include_navigation_only=True)[1]
        self.assertEqual({"count": 1, "resource": "OEBPS/ch1.xhtml", "command": ""}, notice["html_reader_warning"])

    def test_a_package_that_does_not_load_names_the_reason(self):
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder, "selectolax")
            package.mkdir()
            package.joinpath("__init__.py").touch()
            package.joinpath("lexbor.py").write_text("raise OSError('DLL load failed')", encoding="utf-8")
            code = ("import epub_html5 as e; e.get_html5_chapter(b'<p>One.</p>', 'text/html', 'ch1', on_warning=print)")
            paths = os.pathsep.join([folder, str(Path(epub_html5.__file__).parent)])
            result = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": paths},
                                    capture_output=True, text=True, check=True, timeout=60)
            package.joinpath("lexbor.py").unlink()
            missing = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": paths},
                                     capture_output=True, text=True, check=True, timeout=60)
        self.assertIn("selectolax does not load (DLL load failed);", result.stdout)
        self.assertIn(self.HINT, result.stdout)
        self.assertIn("selectolax is not installed;", missing.stdout)

    def test_a_fault_in_the_first_build_is_logged_and_the_book_still_exports(self):
        raw = make_epub("<p title='a\x01b'>One.</p>", media_type=HTML)
        _build(raw, ["One."])  # XML forbids the character
        raw, build = make_epub("<p>One.</p>", media_type=HTML), reader._build_epub_readaloud
        with patch.object(reader, "_build_epub_readaloud") as tries, self.assertLogs("AlexandriaUI", "WARNING") as logs:
            tries.side_effect = lambda **options: build(**options) if tries.call_count > 1 else {}["fault"]
            _build(raw, ["One."])
        self.assertIn("KeyError: 'fault'", logs.output[0])
        with self.assertNoLogs("AlexandriaUI", "WARNING"), self.assertRaises(ValueError):
            _build(raw, ["Two."])  # a script that does not fit is no fault

    def test_a_refused_export_names_the_package(self):
        raw = make_epub("", raw_document="<html><body><p>One.<p>Two.", media_type=HTML)
        _build(raw, ["One.", "Two."])
        with patch.object(epub_html5, "SELECTOLAX_AVAILABLE", False), _fresh_warnings(), \
                self.assertRaisesRegex(ValueError, r"malformed.*\(selectolax is not installed.*pip install selectolax==1\.0\.2"):
            _build(raw, ["One.", "Two."])

    def test_any_error_of_the_library_reads_the_page_as_before(self):
        class LibraryError(Exception):
            """selectolax's own error class derives from Exception."""

        raw = make_epub(self.PAGE, media_type=HTML)
        for error in (LibraryError("odd"), OSError("odd"), ValueError("odd"), MemoryError("odd"), RecursionError("odd")):
            with self.subTest(error=type(error).__name__), _fresh_warnings() as lines, \
                    patch.object(epub_html5, "LexborHTMLParser", side_effect=error):
                self.assertEqual("Chapter One Hello world. Again.", _norm(_import(raw)))
                self.assertEqual("Hello world. Again.", _norm(_load_bytes(raw)))
                _build(raw, ["Hello world.", "Again."])
                # The import and the export name the file in the archive, and the alignment the item.
                self.assertEqual(["OEBPS/ch1.xhtml is read with the older HTML reader: odd",
                                  "ch1.xhtml is read with the older HTML reader: odd"], sorted(lines))

    def test_a_reading_that_lacks_a_word_is_not_taken(self):
        raw = make_epub(self.PAGE, media_type=HTML)
        write = epub_html5._get_xhtml

        def lose_a_word(*args):
            xhtml, shown = write(*args)
            return xhtml.replace("world", ""), [text.replace("world", "") for text in shown]

        with patch.object(epub_html5, "_get_xhtml", side_effect=lose_a_word), _fresh_warnings() as lines:
            self.assertEqual("Chapter One Hello world. Again.", _norm(_import(raw)))
            self.assertEqual("Hello world. Again.", _norm(_load_bytes(raw)))
        self.assertIn("leaves out, joins or moves some of its words", lines[0])

    def test_only_html_chapters_go_to_the_parser(self):
        page = b"<html><body><p>One.<p>Two.</body></html>"
        for media_type, taken in (
                (HTML, True), ("TEXT/HTML; charset=utf-8", True), ("application/other-html", True),
                (XHTML, False), ("Application/XHTML+xml; charset=utf-8", False), ("text/plain", False),
                ("text/x-oeb1-document", False), ("image/svg+xml", False), ("", False), (None, False)):
            with self.subTest(media_type=media_type):
                self.assertEqual(taken, epub_html5.get_html5_chapter(page, media_type, "ch1") is not None)

    def test_a_chapter_with_damaged_bytes_is_refused_as_before(self):
        for damaged in (b"<html><body><p>One \xff\xfe day.</p></body></html>", b"<html><body><p>One \x00 day.</p></body></html>"):
            raw = make_epub("", raw_document=damaged, media_type=HTML)
            refusals = []
            for available in (True, False):
                for read in (_import, _load_bytes, lambda raw: _build(raw, ["One day."])):
                    with patch.object(epub_html5, "SELECTOLAX_AVAILABLE", available), _fresh_warnings(), \
                            self.assertRaises(ValueError) as refusal:
                        read(raw)
                    refusals.append(str(refusal.exception).partition(" (selectolax is not")[0])
            with self.subTest(damaged=damaged):
                self.assertEqual(refusals[:3], refusals[3:])
                self.assertIsNone(epub_html5.get_html5_chapter(damaged, HTML, "ch1", on_warning=self.fail))

    def test_an_error_in_the_converted_book_exports_the_book_as_it_is(self):
        raw = make_epub("<p>One.</p>", media_type=HTML)
        for error in (KeyError("x"), RecursionError(), MemoryError()):
            with self.subTest(error=error), patch.object(reader, "_get_xhtml_book", side_effect=error):
                reader.validate_epub_readaloud(_build(raw, ["One."])[0])

    def test_a_script_that_does_not_fit_is_refused_at_the_word_that_differs(self):
        # The older reader does not read "One.", and would name that word.
        raw = make_epub('<a aria-hidden="true">Sec<a>One.</a></a><p>Two.</p>', media_type=HTML)
        with self.assertRaisesRegex(ValueError, "EPUB 'two', spoken 'three'"):
            _build(raw, ["One.", "Three."])


class OldScriptAndDamagedPageTests(unittest.TestCase):
    """Pages that the older code reads in full stay readable, and their scripts stay exportable."""

    PAGE = '<html xmlns="http://www.w3.org/1999/xhtml">{}<body><p>One fine day.</p>{}<p>Two came home.</p></body></html>'

    def _page(self, head="<head><title>T</title></head>", middle=""):
        return self.PAGE.format(head, middle)

    def _export(self, page, chunks):
        return _build(make_epub("", raw_document=page, media_type=HTML), chunks)

    def test_a_self_closed_tag_is_empty_for_every_reader(self):
        for tag in ("script", 'script src="x.js"', "style", "title", "textarea", "iframe", "div hidden", 'div hidden="hidden" ',
                    "template", "xmp", "span", 'a id="p1"', "p", "b", "noscript"):
            for place in ("head", "body"):
                page = (self._page(head=f"<head><{tag}/></head>") if place == "head"
                        else self._page(middle=f"<{tag}/>"))
                with self.subTest(tag=tag, place=place):
                    raw = make_epub("", raw_document=page, media_type=HTML)
                    self.assertEqual("Chapter One One fine day. Two came home.", _norm(_import(raw)))
                    self.assertEqual("One fine day. Two came home.", _norm(_load_bytes(raw)))
                    self.assertEqual("One fine day. Two came home.", _norm(_read_along(raw)))
                    self._export(page, ["One fine day.", "Two came home."])

    def test_words_that_html5_moves_or_joins_are_read_as_before(self):
        # A browser shows the text of a table that lacks a tag before the table,
        # and cells outside a table as one word. The book's own order is right.
        for middle, words in (
                ("<table><tr><td>Cell.</td></tr>Tail words.</table>", "Cell. Tail words."),
                ("<table><tr><td>Tom:</td> Hello.</tr><tr><td>Ann:</td> Good day.</tr></table>", "Tom: Hello. Ann: Good day."),
                ("<table><tr><td><h1>Part</h1></td></tr>", "Part"),
                ("<table><tr><td>A</td></tr></table><tr><td>Name</td><td>Age</td></tr>", "A Name Age"),
                ("<tr><td>One.</td><td>Two.</td></tr>", "One. Two."),
                ("<td>Cell</td>Tail.", "Cell Tail."),
                ("<td><b>Name</b></td><td><b>Age</b></td>", "Name Age"),
                ("<div><tr>One.</tr><tr>Two.</tr></div>", "One. Two."),
                ("<select><option>One<br>Two</option></select><td>Name</td><td>Age</td>", "One Two Name Age"),
                # The readers skip the pause of a hidden element, and an empty graphic has none.
                ("Name<div hidden>No</div><td>Age</td>", "Name Age"),
                ("Name<math></math><td>Age</td>", "Name Age"),
                ("Name<svg></svg><td>Age</td>", "Name Age")):
            with self.subTest(middle), _fresh_warnings() as lines:
                page = self._page(middle=middle)
                raw = make_epub("", raw_document=page, media_type=HTML)
                self.assertEqual(f"Chapter One One fine day. {words} Two came home.", _norm(_import(raw)))
                self.assertEqual(f"One fine day. {words} Two came home.", _norm(_load_bytes(raw)))
                self.assertIn("leaves out, joins or moves some of its words", lines[0])

    def test_a_good_page_is_not_taken_for_a_damaged_one(self):
        for page in ("<html><body><td>Only.</td></body></html>", "<svg><text>One</text><text>Two</text></svg>",
                     "<p>Up\x01down.</p>", "<p>One\ufffe.</p>", "<select><option>One<option>Two</select>",
                     "<p>One<hr>Two", "<p hidden>No<p>One", "<table><tr><td>One<td>Two<tr><td>Three</table>",
                     "<p>\u4f60\u597d\uff0c<ruby>\u6f22<rt>\u304b\u3093<rt>\u3058</ruby>co&shy;op cafe\u0301</p>"):
            with self.subTest(page):
                chapter = epub_html5.get_html5_chapter(page.encode(), HTML, "ch1", on_warning=self.fail)
                self.assertIsNotNone(chapter)

    def test_a_script_of_the_old_reading_order_still_exports(self):
        page = self._page(middle="<table><tr><td>Cell.</td></tr>Tail words.</table>")
        self._export(page, ["One fine day.", "Cell.", "Tail words.", "Two came home."])
        with self.assertRaises(ValueError):
            self._export(page, ["One fine day.", "Cell.", "Two came home."])

    def test_an_old_script_exports_if_it_stops_fitting_in_a_later_chapter(self):
        # The older code hides the second word too.
        nested = '<p>Cell.</p><p><a aria-hidden="true">No<a>Tail.</a></a></p>'
        raw = _book(["<p>One.</p>", nested, "<p>Two.</p>"], HTML)
        for chunks in (["One.", "Cell.", "Two."], ["One.", "Cell.", "Tail.", "Two."], ["One. Cell.", "Two."]):
            with self.subTest(chunks=chunks):
                _build(raw, chunks, qwen=True)

    def test_the_report_names_the_book_that_the_user_gave(self):
        raw = make_epub("<p>One.</p>", media_type=HTML)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), _build(raw, ["One."])[1]["source_sha256"])

    def test_a_chapters_own_prefix_neither_refuses_nor_reaches_the_next_book(self):
        page = self._page().replace("<html ", '<html xmlns:ns1="http://www.idpf.org/2007/ops" '
                                    'xmlns:q="http://www.w3.org/XML/1998/namespace" ')
        before = dict(ET._namespace_map)
        self._export(page, ["One fine day.", "Two came home."])
        self.assertEqual({}, {uri: prefix for uri, prefix in ET._namespace_map.items()
                              if prefix not in ("", "epub", "svg", "m", "xlink") and before.get(uri) != prefix})

    def test_epub_and_language_attributes_keep_their_namespaces(self):
        raw = make_epub('<p epub:type="bridgehead" xml:lang="fr" ns1:type="x" Class="c">One.</p>', media_type=HTML)
        paragraph = _get_exported_page(raw, ["One."]).find(f".//{{{reader.XHTML_NS}}}p")
        self.assertEqual({"{http://www.idpf.org/2007/ops}type": "bridgehead",
                          "{http://www.w3.org/XML/1998/namespace}lang": "fr", "class": "c"},
                         {name: value for name, value in paragraph.attrib.items() if name != "id"})

    def test_a_deeply_nested_page_still_exports(self):
        for depth in (450, 900):
            deep = "<div>" * depth + "Deep." + "</div>" * depth
            with self.subTest(depth=depth):
                self._export(self._page(middle=deep), ["One fine day.", "Deep.", "Two came home."])


class ReadAloudHtml5ParityTests(unittest.TestCase):
    """#3703, #3757, #3760, #3762, and Item 4 cloned-id handling in read-along."""

    def test_issue_3703_bare_svg_and_math_get_real_xml_namespaces_and_case(self):
        body = (
            '<p>See <svg viewBox="0 0 9 9"><linearGradient gradientUnits="u"/>'
            '<text>Tag</text></svg> and <math><mrow definitionURL="u"><mi>x</mi></mrow></math>.</p>'
        )
        raw = make_epub(body, media_type=HTML, toc_links=[("ch1.xhtml", "Ch1")])
        for qwen in (False, True):
            root = _get_exported_page(raw, ["See Tag and x."], qwen=qwen)
            svg = root.find(f".//{{{SVG_NS}}}svg")
            self.assertIsNotNone(svg)
            self.assertEqual("0 0 9 9", svg.get("viewBox"))
            grad = root.find(f".//{{{SVG_NS}}}linearGradient")
            self.assertIsNotNone(grad)
            self.assertEqual("u", grad.get("gradientUnits"))
            math_el = root.find(f".//{{{MATH_NS}}}math")
            self.assertIsNotNone(math_el)
            mrow = root.find(f".//{{{MATH_NS}}}mrow")
            self.assertIsNotNone(mrow)
            self.assertEqual("u", mrow.get("definitionURL"))
        # Only this encoding puts HTML into a formula.
        for encoding, namespace in (("text/html", XHTML_NS), ("MathML-Content", MATH_NS)):
            body = f'<p>One.</p><math><annotation-xml encoding="{encoding}"><section>x</section></annotation-xml></math>'
            root = _get_exported_page(make_epub(body, media_type=HTML), ["One.", "x"])
            self.assertIsNotNone(root.find(f".//{{{namespace}}}section"), encoding)

    def test_pages_beside_the_story(self):
        """A side page keeps its bytes. A navigation page must be XHTML in the export."""
        side = b"<html><body><P>Side<p>note.</body></html>"
        source, raw = zipfile.ZipFile(io.BytesIO(make_epub("<p>One.<p>Two.", media_type=HTML))), io.BytesIO()
        with source, zipfile.ZipFile(raw, "w") as book:
            for name in source.namelist():
                data = source.read(name)
                if name.endswith(".opf"):
                    data = (data.replace(b'"nav.xhtml" media-type="application/xhtml+xml"', b'"nav.xhtml" media-type="text/html"')
                            .replace(b"</manifest>", b'<item id="s" href="side.html" media-type="text/html"/></manifest>')
                            .replace(b"<spine>", b'<spine><itemref idref="nav"/><itemref idref="s" linear="no"/>'))
                book.writestr(name, data)
            book.writestr("OEBPS/side.html", side)
        built, _ = _build(raw.getvalue(), ["One.", "Two."])
        reader.validate_epub_readaloud(built)
        with zipfile.ZipFile(io.BytesIO(built)) as book:
            self.assertEqual(side, book.read("OEBPS/side.html"))

    def test_issue_3757_textarea_markup_and_prefixed_svg_export_in_readaloud(self):
        cases = (
            ('<p>See <textarea><![CDATA[x]]></textarea>.</p>', ["See <![CDATA[x]]>."]),
            ('<p>A</p><textarea><p>x</p></textarea><p>B</p>', ["A", "<p>x</p>", "B"]),
            ('<p>A <s:svg><s:text hidden="">b</s:text></s:svg> c.</p>', ["A c."]),
            ('<p>A <s:title>b</s:title> c.</p>', ["A b c."]),
        )
        for body, chunks in cases:
            with self.subTest(body=body):
                raw = make_epub(body, media_type=HTML, toc_links=[("ch1.xhtml", "Ch1")])
                self.assertEqual(_norm(" ".join(chunks)), _norm(_load_bytes(raw)))
                self.assertEqual(_norm(" ".join(chunks)), _norm(_read_along(raw)))
                for qwen in (False, True):
                    out, _ = _build(raw, chunks, qwen=qwen)
                    reader.validate_epub_readaloud(out)

    def test_issue_3760_prefixed_html_tags_stay_plain_inline_in_readaloud(self):
        cases = (
            ('<div>A<h:p>B</h:p>C</div>', ["ABC"]),
            ('<p>One<h:br/>two.</p>', ["Onetwo."]),
            ('<p>A <h:head>label</h:head> end.</p>', ["A label end."]),
        )
        for body, chunks in cases:
            with self.subTest(body=body):
                raw = make_epub(body, media_type=HTML, toc_links=[("ch1.xhtml", "Ch1")])
                self.assertEqual(chunks[0], _norm(_load_bytes(raw)))
                self.assertEqual(chunks[0], _norm(_read_along(raw)))
                for qwen in (False, True):
                    out, _ = _build(raw, chunks, qwen=qwen)
                    reader.validate_epub_readaloud(out)

    def test_issue_3762_nested_ruby_parts_close_flat_in_readaloud(self):
        body = '<p><ruby><rb>kan<rt>r<rb>ji<rt>s</rt></rb></rt></rb></ruby> end.</p>'
        raw = make_epub(body, media_type=HTML, toc_links=[("ch1.xhtml", "Ch1")])
        self.assertEqual("kanji end.", _norm(_load_bytes(raw)))
        self.assertEqual("kanji end.", _norm(_read_along(raw)))
        for qwen in (False, True):
            out, _ = _build(raw, ["kanji end."], qwen=qwen)
            reader.validate_epub_readaloud(out)

    def test_cloned_formatting_id_dropped_only_when_id_occurs_once_in_source(self):
        # Single source id="chap01" cloned by HTML5 active formatting reconstruction:
        # keep the first id and drop later reconstructed copies (even if prose mentions id="chap01").
        pg_body = '<p>Note id="chap01" in prose.</p><h2><a id="chap01"/>Chapter I</h2><p>Body.</p>'
        raw_pg = make_epub(pg_body, media_type=HTML, toc_links=[("ch1.xhtml", "Chapter I")])
        for body in (pg_body, pg_body.replace("/>", ">"), '<p><b id="chap01">One<p>Two<p>Three'):
            raw = make_epub(body, media_type=HTML)
            root = reader.get_xhtml_segments(get_export_book(raw), "OEBPS/ch1.xhtml")[0]
            self.assertEqual(["chap01"], [el.get("id") for el in root.iter() if el.get("id") == "chap01"])
        out, _ = _build(raw_pg, ['Note id="chap01" in prose.', "Chapter I", "Body."], qwen=False)
        reader.validate_epub_readaloud(out)

        # Genuine source duplicates MUST still be refused (including formatting tags and entity-decoded ids).
        for dup_body in (
            '<p id="dup">A</p><p id="dup">B</p>',
            '<a id="dup">A</a><a id="dup">B</a>',
            '<a id="x&amp;1">A</a><a id="x&amp;1">B</a>',
            '<h2><a id="c1"/>Title</h2><div id="c1">Body</div>',
        ):
            with self.subTest(dup_body=dup_body):
                raw_dup = make_epub(dup_body, media_type=HTML, toc_links=[])
                with self.assertRaisesRegex(ValueError, "Duplicate element id"):
                    _build(raw_dup, _import(raw_dup).split("\n\n"))


class CssTypeSelectorRewriteTests(unittest.TestCase):
    """#3651: preserve uppercase HTML CSS type selectors when converting text/html to XHTML."""

    def test_rewriter_lowercases_html_type_selectors_and_preserves_case_sensitive_tokens(self):
        src = (
            '/* P { color: Red; } */\n'
            'P[DATA-STAGE="Lead"] { font-style: italic; font-family: "Times New Roman"; --MyVar: Red; }\n'
            '.ChapterTitle, #IntroHeading { color: Navy; background: url(Images/BG.png); }\n'
            'DIV > H1 + P:not(.Lead):is(SPAN, EM) { margin-top: 1em; }\n'
            '@media screen { BLOCKQUOTE P { padding-left: 1em; } }\n'
            'svg linearGradient, svg|text, SVG[viewBox="0 0 9 9"] { fill: Black; }\n'
        )
        out = epub_html5.get_xhtml_stylesheet(src)
        self.assertEqual(out, epub_html5.get_xhtml_stylesheet(out))
        self.assertIn('/* P { color: Red; } */', out)
        self.assertIn('p[data-stage="Lead"] { font-style: italic; font-family: "Times New Roman"; --MyVar: Red; }', out)
        self.assertIn('.ChapterTitle, #IntroHeading { color: Navy; background: url(Images/BG.png); }', out)
        self.assertIn('div > h1 + p:not(.Lead):is(span, em) { margin-top: 1em; }', out)
        self.assertIn('@media screen { blockquote p { padding-left: 1em; } }', out)
        self.assertIn('svg linearGradient, svg|text, svg[viewBox="0 0 9 9"] { fill: Black; }', out)

    def test_names_after_classes_and_in_nested_rules(self):
        for css, want in ((".A P{}", ".A p{}"), ("P.A>B,#X I{}", "p.A>b,#X i{}"), ("A:HOVER B{}", "a:HOVER b{}"),
                          ("DIV{P{color:RED}}", "div{p{color:RED}}"), ("P/*x*/B{}", "p/*x*/b{}"),
                          (":lang(EN) P{}", ":lang(EN) p{}"), ("LI:nth-child(2N of P.A){}", "li:nth-child(2N of p.A){}"), ('P[TITLE="A P{"] B{}', 'p[title="A P{"] b{}'),
                          ("@font-face{SRC:url(A;P{)}P{}", "@font-face{SRC:url(A;P{)}p{}"),
                          ("@keyframes Slide{FROM{}}P{}", "@keyframes Slide{from{}}p{}"),
                          ("P:NOT(" * 5000 + "P{}", "p:NOT(" * 5000 + "p{}")):
            with self.subTest(css=css[:30]):
                self.assertEqual(want, epub_html5.get_xhtml_stylesheet(css))

    def test_issue_3651_inline_style_rewritten_for_text_html_only_not_strict_xhtml(self):
        css = 'P[data-stage="Lead"] { font-style: italic; } .KeepCase { color: Red; }'
        html_doc = (
            f'<!DOCTYPE html><html><head><title>T</title><style>{css}</style></head>'
            '<body><P data-stage="Lead">Hello world.</P></body></html>'
        )
        raw_html = make_epub("", media_type=HTML, raw_document=html_doc.encode("utf-8"),
                             toc_links=[("ch1.xhtml", "Ch1")])
        built_html, _ = _build(raw_html, ["Hello world."], qwen=False)
        reader.validate_epub_readaloud(built_html)
        with zipfile.ZipFile(io.BytesIO(built_html)) as zf:
            ch = zf.read("OEBPS/ch1.xhtml").decode("utf-8")
        self.assertIn('p[data-stage="Lead"]', ch)
        self.assertIn('.KeepCase', ch)
        self.assertNotIn('P[data-stage="Lead"]', ch)

        # Strict application/xhtml+xml must NOT have its <style> rewritten.
        xhtml_doc = (
            '<?xml version="1.0" encoding="utf-8"?>'
            f'<html xmlns="{reader.XHTML_NS}"><head><title>T</title><style>{css}</style></head>'
            '<body><p data-stage="Lead">Hello world.</p></body></html>'
        )
        raw_xhtml = make_epub("", media_type=XHTML, raw_document=xhtml_doc.encode("utf-8"),
                              toc_links=[("ch1.xhtml", "Ch1")])
        built_xhtml, _ = _build(raw_xhtml, ["Hello world."], qwen=False)
        reader.validate_epub_readaloud(built_xhtml)
        with zipfile.ZipFile(io.BytesIO(built_xhtml)) as zf:
            ch_x = zf.read("OEBPS/ch1.xhtml").decode("utf-8")
        self.assertIn('P[data-stage="Lead"]', ch_x)

    def test_issue_3651_external_and_shared_css_stylesheets(self):
        # Build a 2-chapter EPUB sharing style.css: ch1 is text/html, ch2 is application/xhtml+xml.
        css_bytes = b'P[data-stage="Lead"] { font-style: italic; }\n.ClassStay { color: Red; }\n'
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
            zf.writestr(
                "META-INF/container.xml",
                '<?xml version="1.0"?><container version="1.0" '
                'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                '<rootfiles><rootfile full-path="OEBPS/content.opf" '
                'media-type="application/oebps-package+xml"/></rootfiles></container>',
            )
            zf.writestr(
                "OEBPS/content.opf",
                '<?xml version="1.0" encoding="utf-8"?>'
                '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">'
                '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
                '<dc:identifier id="id">urn:css:1</dc:identifier>'
                '<dc:title>CSS Test</dc:title><dc:language>en</dc:language>'
                '</metadata><manifest>'
                '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
                '<item id="css" href="style.css" media-type="text/css"/>'
                '<item id="c1" href="ch1.html" media-type="text/html"/>'
                '<item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>'
                '</manifest><spine><itemref idref="c1"/><itemref idref="c2"/></spine></package>',
            )
            zf.writestr(
                "OEBPS/nav.xhtml",
                f'<?xml version="1.0"?><html xmlns="{reader.XHTML_NS}" '
                'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Nav</title></head>'
                '<body><nav epub:type="toc"><ol>'
                '<li><a href="ch1.html">One</a></li><li><a href="ch2.xhtml">Two</a></li>'
                '</ol></nav></body></html>',
            )
            zf.writestr("OEBPS/style.css", css_bytes)
            zf.writestr("OEBPS/old.css", b"P {} /* \xe9 is not UTF-8 */")
            zf.writestr(
                "OEBPS/ch1.html",
                '<!DOCTYPE html><html><head><link rel="stylesheet" href="style.css"/>'
                '<link rel="stylesheet" href="https://example.org/OEBPS/style.css"/><link rel="stylesheet" href="old.css"/></head>'
                '<body><P data-stage="Lead">Chapter one.</P></body></html>',
            )
            zf.writestr(
                "OEBPS/ch2.xhtml",
                f'<?xml version="1.0"?><html xmlns="{reader.XHTML_NS}"><head>'
                '<link rel="stylesheet" href="style.css"/></head>'
                '<body><p>Chapter two.</p></body></html>',
            )
        built, _ = _build(buf.getvalue(), ["Chapter one.", "Chapter two."], qwen=False)
        reader.validate_epub_readaloud(built)
        with zipfile.ZipFile(io.BytesIO(built)) as zf:
            # Original shared style.css stays untouched for strict XHTML ch2.
            self.assertEqual(css_bytes, zf.read("OEBPS/style.css"))
            # Cloned style_2.css has lowercased selector and ch1 links to it.
            self.assertIn("OEBPS/style_2.css", zf.namelist())
            cloned = zf.read("OEBPS/style_2.css").decode("utf-8")
            self.assertIn('p[data-stage="Lead"]', cloned)
            self.assertIn('.ClassStay', cloned)
            page = ET.fromstring(zf.read("OEBPS/ch1.html"))
            self.assertEqual(["style_2.css", "https://example.org/OEBPS/style.css", "old.css"],
                             [link.get("href") for link in page.iter(f"{{{XHTML_NS}}}link")])
            self.assertIn('style.css', zf.read("OEBPS/ch2.xhtml").decode("utf-8"))
            # A reading app may load only what the manifest names.
            package = ET.fromstring(zf.read("OEBPS/content.opf"))
            self.assertIn("style_2.css", [item.get("href") for item in package.iter("{http://www.idpf.org/2007/opf}item")])


class UnclosedXmpTests(unittest.TestCase):
    """#3953: unclosed <xmp> keeps its literal text without expanding entities."""

    def test_issue_3953_unclosed_xmp_preserves_literal_text_with_and_without_selectolax(self):
        cases = (
            (b"<html><body><p>One.</p><xmp>tail words", "One. tail words"),
            (b"<html><body><p>One.</p><xmp>tail &amp; <b>raw</b> &am", "One. tail &amp; <b>raw</b> &am"),
        )
        for doc, expected in cases:
            raw = make_epub("", media_type=HTML, raw_document=doc, toc_links=[])
            with self.subTest(doc=doc, mode="selectolax"):
                self.assertEqual(expected, _norm(_import(raw)))
                self.assertEqual(expected, _norm(_load_bytes(raw)))
                self.assertEqual(expected, _norm(_read_along(raw)))
            with self.subTest(doc=doc, mode="fallback"), patch.object(epub_html5, "SELECTOLAX_AVAILABLE", False):
                if _is_legacy_tokenizer() and b"<b>" in doc:
                    expected = "One. tail & raw &am"  # Python 3.10.11 reads the tags in <xmp>
                self.assertEqual(expected, _norm(_import(raw)))
                self.assertEqual(expected, _norm(_load_bytes(raw)))


class BlockSeparatorParityTests(unittest.TestCase):
    """#3951: dialog, xmp, optgroup, and hr keep adjacent words separate in all readers."""

    def test_issue_3951_dialog_xmp_optgroup_and_hr_keep_words_apart(self):
        for media in (HTML, XHTML):
            for tag in ("dialog", "xmp", "optgroup"):
                body = f"<p>One<{tag}>two</{tag}>three</p>"
                with self.subTest(media=media, tag=tag):
                    raw = make_epub(body, media_type=media, toc_links=[("ch1.xhtml", "Ch1")])
                    self.assertEqual(["one", "two", "three"], reader.get_spoken_words(_import(raw).removeprefix("Ch1")))
                    self.assertEqual(["one", "two", "three"], reader.get_spoken_words(_load_bytes(raw)))
                    self.assertEqual(["one", "two", "three"], reader.get_spoken_words(_read_along(raw)))
                    # Both fresh scripts ("One two three") and older pre-#3951 scripts ("Onetwothree") export.
                    out_new, _ = _build(raw, ["One", "two", "three"], qwen=False)
                    reader.validate_epub_readaloud(out_new)
                    out_old, _ = _build(raw, ["Onetwothree"], qwen=False)
                    reader.validate_epub_readaloud(out_old)

            with self.subTest(media=media, tag="hr"):
                for hr_body in ("<p>A<hr/>B</p>", "<div><span>A<hr/>B</span></div>"):
                    raw_hr = make_epub(hr_body, media_type=media, toc_links=[("ch1.xhtml", "Ch1")])
                    self.assertEqual(["a", "b"], reader.get_spoken_words(extract_epub_text("t.epub", archive_bytes=raw_hr).removeprefix("Ch1")))
                    self.assertEqual(["a", "b"], reader.get_spoken_words(_load_bytes(raw_hr)))
                    self.assertEqual(["a", "b"], reader.get_spoken_words(_read_along(raw_hr)))
                    # An older version of the app read "AB".
                    for script, qwen in (("A B", False), ("A B", True), ("AB", False), ("AB", True)):
                        out_hr, _ = _build(raw_hr, [script], qwen=qwen)
                        reader.validate_epub_readaloud(out_hr)

            with self.subTest(media=media, tag="dialog", chunk="two paragraphs"):
                raw = make_epub("<dialog><p>One.</p><p>Two.</p></dialog><p>Three.</p>", media_type=media)
                self.assertIsNotNone(_get_exported_page(raw, ["One. Two.", "Three."]).find(f".//{{{XHTML_NS}}}dialog/{{{XHTML_NS}}}div"))

            # Inline controls: <label> and <object> stay inline as in browsers.
            for inline_tag in ("label", "object"):
                with self.subTest(media=media, inline_tag=inline_tag):
                    raw_in = make_epub(f"<p>One<{inline_tag}>two</{inline_tag}>three</p>", media_type=media, toc_links=[])
                    self.assertEqual(["onetwothree"], reader.get_spoken_words(extract_epub_text("t.epub", archive_bytes=raw_in)))
                    self.assertEqual(["onetwothree"], reader.get_spoken_words(_load_bytes(raw_in)))


class ConverterMarkupTests(unittest.TestCase):
    """Markup that other programs write. The sentences are our own."""

    PAGE = ('<html xmlns="http://www.w3.org/1999/xhtml" xmlns:o="urn:schemas-microsoft-com:office:office" '
            'xmlns:st1="urn:schemas-microsoft-com:office:smarttags">{}<body>{}</body></html>')
    HEAD = "<head><title>T</title></head>"
    TEXT = "<p>One.</p><p>Two.</p>"

    def test_converter_markup_reads_and_exports_as_the_older_reader_read_it(self):
        for name, head, body, words in (
                # "a self closed <title/>" gives blank pages: https://www.mobileread.com/forums/showthread.php?p=1904048
                ("self-closed title", "<head><title /></head>", self.TEXT, "One. Two."),
                # LibreOffice Writer: https://ask.libreoffice.org/t/121909
                ("two self-closed titles", '<head><title/><title/><link href="s.css" rel="stylesheet"/></head>', self.TEXT,
                 "One. Two."),
                # https://mobileread.com/forums/showthread.php?p=4444821
                ("self-closed script", '<head><title>T</title><script type="text/javascript" src="external.js" /></head>',
                 self.TEXT, "One. Two."),
                # A converted MOBI file: https://www.mobileread.com/forums/showthread.php?p=1808200
                ("Mobipocket anchors", self.HEAD, '<div><p>One.</p><mbp:pagebreak/></div><div><a id="filepos8568" />'
                 '<a id="filepos9001" /><p height="1em" width="0pt" align="center">Two.</p></div>', "One. Two."),
                # Microsoft Word: https://lists.w3.org/Archives/Public/html-tidy/2005AprJun/0007.html
                ("Word paragraphs", self.HEAD, "<P class=MsoNormal style=\"MARGIN: 0cm 0cm 0pt\"><B><SPAN lang=EN-GB "
                 "style=\"FONT-FAMILY: 'Trebuchet MS'; mso-bidi-font-size: 10.0pt\">One.<o:p></o:p></SPAN></B></P>"
                 "<P class=MsoNormal>Two.<o:p/></P>", "One. Two."),
                # https://lists.w3.org/Archives/Public/html-tidy/2005JulSep/0027.html, for the next two
                ("Word empty paragraph", self.HEAD, "<p>One.</p><p class=MsoNormal><![if !supportEmptyParas]>&nbsp;<![endif]>"
                 "<o:p></o:p></p><p>Two.</p>", "One. Two."),
                ("Word smart tags", self.HEAD, '<p class="MsoNormal">From <st1:place w:st="on"><st1:City w:st="on">Oldtown'
                 '</st1:City>, <st1:country-region w:st="on">Farland</st1:country-region></st1:place> home.</p><p>Two.</p>',
                 "From Oldtown, Farland home. Two."),
                ("Word list numbers", self.HEAD, '<p class="MsoListParagraph"><!--[if !supportLists]--><span>1.<span>&nbsp;&nbsp; '
                 "</span></span><!--[endif]-->One.</p><p>Two.</p>", "1. One. Two."),
                ("Word settings", "<head><title>T</title><!--[if gte mso 9]><xml><o:p>no</o:p></xml><![endif]--></head>",
                 self.TEXT, "One. Two."),
                ("Word namespace", self.HEAD, '<p>One.<?xml:namespace prefix = o ns = "urn:schemas-microsoft-com:office:office" />'
                 "<o:p></o:p></p><p>Two.</p>", "One. Two."),
                # https://www.mobileread.com/forums/showthread.php?p=3570274
                ("Word section break", self.HEAD, "<p>One.</p><span style='font-size:12.0pt'><br clear=all "
                 "style='page-break-before:always'></span><p>Two.</p>", "One. Two."),
                # https://community.adobe.com/questions-671/indesign-epub-exports-failing-epub-check-892757
                ("InDesign", self.HEAD, '<div id="_idContainer000" class="_idGenObjectLayout-1"><figure '
                 'class="_idGenObjectStyleOverride-1"><img src="a.jpg" alt=""/></figure><p class="Body ParaOverride-1">'
                 '<a id="_idTextAnchor000"></a>One.</p><p>Two.</p></div>', "One. Two."),
                ("paragraph in a layout table", self.HEAD, "<table><p>One.</p><tr><td><p>Two.</p></td></tr></table>", "One. Two."),
                ("crossed tags", self.HEAD, '<p><font size="3"><b>One.</p><p>Two.</b></font></p>', "One. Two."),
                ("words for a page without scripts", self.HEAD, "<p>One. <noscript>Not <b>here</b>.</noscript></p><p>Two.</p>",
                 "One. Not here. Two."),
                ("old HTML", self.HEAD, "<P>One.<BR><HR><P>Two.", "One. Two.")):
            with self.subTest(name):
                raw = make_epub("", raw_document=self.PAGE.format(head, body), media_type=HTML, toc_links=[("ch1.xhtml", "Zq")])
                text = _import(raw)
                self.assertEqual("Zq " + words, _norm(text.replace("■", "")))
                self.assertEqual(words, _norm(_load_bytes(raw)))
                for qwen in (False, True):
                    _build(raw, [part for part in text.split("\n\n")[1:] if part.strip(" \n\xa0■")], qwen=qwen)
                with patch.object(epub_html5, "SELECTOLAX_AVAILABLE", False), _fresh_warnings():
                    self.assertEqual(text, _import(raw))
                    self.assertEqual(words, _norm(_load_bytes(raw)))


class GrowthTests(unittest.TestCase):
    """A small file cannot make the reader slow or fill the memory. Each of these took seconds or gigabytes."""

    def test_the_older_reader_takes_pages_that_would_grow_too_much(self):
        words = "word " * 12
        for name, body in (
                ("unclosed ids", "".join(f'<p><b id="b{i}">w{i}' for i in range(3000))),
                ("unclosed fonts", "".join(f"<p><font size={i}>w{i}" for i in range(3000))),
                # The memory for these grew with the square of the rows: 1 MB took 2.4 GB.
                ("rows", "<table>" + "".join(f"<tr>{words}<td>w{i}</td></tr>" for i in range(3000)) + "</table>"),
                ("cells without a table", "".join(f'<tr class="r"><td class="c">{words}w{i}</td></tr>' for i in range(3000))),
                ("plain cells after a class", "".join(f'<tr class="r"><td>{words}w{i}</td></tr>' for i in range(3000))),
                ("forms in a table", "<table>" + "".join(f"<form>{words}</form><tr><td>w{i}</td></tr>" for i in range(3000)) + "</table>"),
                ("an open form in a table", "<table><form>" + "".join(f"{words}w{i}<!-- c -->" for i in range(3000))),
                ("forms in a form", "<form>" + "".join(f'<form class="c">{words}w{i}' for i in range(3000))),
                ("forms in dropped rows", "".join(f'{words}w{i}<tr class="c"><form class="c">' for i in range(3000))),
                ("columns", "".join(f'<col class="c">{words}w{i}' for i in range(3000))),
                ("text before the table", words * 3000 + "<table>" + "".join(f"<tr>x<td>w{i}</td></tr>" for i in range(3000))),
                ("text of an outer cell", f"<table><tr><td>{words * 3000}<table>" + "".join(f"<tr>x<td>w{i}</td></tr>" for i in range(3000))),
                ("end tags in a cell", f"<table><tr><td>{words * 3000}" + "".join(f'</i class="c">w{i}' for i in range(3000))),
                ("indented pictures", "<table>" + f'\n{" " * 24}<img src="a.png">' * 5000 + "<tr><td>w2999</td></tr></table>"),
                ("indented paragraphs", "<table>" + "".join(f'\n{" " * 24}<p>w{i}</p>' for i in range(5000)) + "</table>"),
                ("rows in a moved <div>", "<table><div>" + "".join(f'{words}w{i}<tr class="r"><td>c</td></tr>' for i in range(3000))),
                ("a table that </div> does not close", "<div><table></div>" + "".join(f'\n{" " * 24}<p>w{i}</p>' for i in range(5000))),
                ("blank text", words * 3000 + '\n</i class="c">' * 3000 + "w2999"),
                ("columns in a cell", "<table><td>" + "".join(f'{words}w{i}<col class="c">' for i in range(3000))),
                ("comments after </body>", "".join(f"{words}w{i}</body><!-- c -->" for i in range(3000))),
                ("rows in a template", "<template><thead>" + "".join(f"{words}w{i}<!-- c -->" for i in range(3000))),
                ("bodies", "".join(f'{words}w{i}<body class="c">' for i in range(3000))),
                ("end tags", "".join(f'{words}w{i}</i class="c">' for i in range(3000))),
                ("document types", "".join(f"{words}w{i}<!DOCTYPE html>" for i in range(3000))),
                ("attributes", "<p " + " ".join(f'a{i}="1"' for i in range(40000)) + ">w2999"),
                ("open tags", "<p " * 20000 + ">w2999")):
            raw = make_epub("", raw_document=f"<html><body>{body}</body></html>", media_type=HTML)
            with self.subTest(name), _fresh_warnings() as lines, \
                    patch.object(epub_html5, "LexborHTMLParser", side_effect=AssertionError) as parse:
                self.assertIn("w2999", _import(raw))
                self.assertIn("w2999", _load_bytes(raw))
                parse.assert_not_called()
                self.assertRegex(lines[0], "too (many (unclosed formatting tags|attributes)|much text between damaged tags)$")

    def test_a_long_book_of_ordinary_pages_goes_to_the_parser(self):
        body = "".join(f'<p class="c" id="p{i}"><b>Word</b> <i>number</i> w{i}.</p>' for i in range(3000))
        words = "word " * 12
        rows = "".join(f'\n  <tr class="r">\n    <td class="c">{words}</td>\n    <td><b>w{i}</b></td>\n  </tr>' for i in range(20000))
        for page in (body, body.replace("</b>", "", 40), "<table><tr><td>One.</td></tr></table>" + body,
                     "w</i class=c>" + "word <!-- c -->" * 6000,
                     # No text is loose here. The indentation of a long table does not count.
                     f"<table>\n  <caption>{words}</caption>{rows}\n</table>", "<table><form>" + rows + "</form></table>",
                     "".join(f'<div><td class="c">{words}</td></div>' for _ in range(600)),
                     "".join(f"<table>{words}<tr><td>w{i}</td></tr></table>" for i in range(600)),
                     f"<table>{(words + '<!-- c -->') * 300}</table>",
                     f"<html><body class='c'>{'word ' * 200_000}{'</font>w' * 200}</body></html>",
                     # The limit is the product. A long chapter may have some damage.
                     f"<html><body>{f'<p>{words}</p>' * 30_000}{'</i class=c>w' * 100}</body></html>"):
            self.assertIsNotNone(epub_html5.get_html5_chapter(page.encode(), HTML, "ch1"))


class UnclosedAndJoinedTests(unittest.TestCase):
    """An open tag silences no chapter, and scripts with the old word breaks still export."""

    def test_unclosed_template_keeps_words_and_exports_readaloud(self):
        # #3304: an unclosed <template> must not silence the rest of the chapter.
        raw = make_epub(
            "",
            media_type=HTML,
            raw_document=b"<html><body><p>Before.</p><template><p>Kept words.</p><p>After.</p></body></html>",
            toc_links=[("ch1.xhtml", "Ch1")],
        )
        self.assertEqual("Ch1 Before. Kept words. After.", _norm(_import(raw)))
        self.assertEqual("Before. Kept words. After.", _norm(_load_bytes(raw)))
        self.assertEqual("Before. Kept words. After.", _norm(_read_along(raw)))
        for qwen in (False, True):
            out, _ = _build(raw, ["Before.", "Kept words.", "After."], qwen=qwen)
            reader.validate_epub_readaloud(out)

    def test_legacy_3702_saved_script_fallback_exports_old_joined_reading(self):
        # Old scripts saved before #3702 joined words around <option> and
        # the ten #3702 tags; read-along keeps the old reading via legacy_joined=True.
        for body, joined in (
            ("<p>Pick<option>one</option><option>two</option>now.</p>", "Pickonetwonow."),
            ("<p>Start<details>mid</details>end.</p>", "Startmidend."),
            ("<p>Start<search>mid</search>end.</p>", "Startmidend."),
        ):
            with self.subTest(body=body):
                raw = make_epub(body, media_type=HTML, toc_links=[("ch1.xhtml", "Ch1")])
                out, _ = _build(raw, [joined], qwen=False)
                reader.validate_epub_readaloud(out)


class Html5ThreeReaderPropertyTests(unittest.TestCase):
    """Property test: import, alignment, and read-along agree on generated text/html chapters."""

    @settings(max_examples=60, deadline=None)
    @example([("p", ' aria-hidden="true"', "sec"), ("div", "", "vis")])
    @example([("table", ' aria-hidden="true"', "vis"), ("tr", "", "row")])
    @example([("h:p", "", "one"), ("h:p", "", "two")])
    @example([("s:svg", "", "label"), ("p", "", "end")])
    @example([("dialog", "", "mid"), ("xmp", "", "raw")])
    @example([("p", "", "a"), ("hr", "", "b")])
    @example([("b", ' id="dup"', "one"), ("p", "", "two")])
    @given(
        st.lists(
            st.tuples(
                st.sampled_from([
                    "p", "div", "span", "b", "i", "a", "table", "tr", "td",
                    "ul", "li", "dialog", "optgroup", "option", "xmp", "hr",
                    "svg", "math", "h:p", "s:svg",
                ]),
                st.sampled_from(["", ' hidden=""', ' aria-hidden="true"', "ID"]),
                st.sampled_from(["alpha", "beta", "gamma", "delta"]),
            ),
            min_size=1,
            max_size=5,
        )
    )
    def test_three_readers_agree_on_spoken_words_for_generated_text_html(self, items):
        parts = ["<p>Lead</p>"]
        for idx, (tag, attr, word) in enumerate(items):
            rendered_attr = f' id="k{idx}"' if attr == "ID" else attr
            if tag == "hr":
                parts.append(f"<hr{rendered_attr}/>{word}")
            elif tag == "svg":
                parts.append(f"<svg{rendered_attr}><text>{word}</text></svg>")
            elif tag == "math":
                parts.append(f"<math{rendered_attr}><mi>{word}</mi></math>")
            else:
                parts.append(f"<{tag}{rendered_attr}>{word}</{tag}>")
        parts.append("<p>Tail</p>")
        doc = "<!DOCTYPE html><html><body>" + " ".join(parts) + "</body></html>"
        raw = make_epub("", media_type=HTML, raw_document=doc.encode("utf-8"), toc_links=[("ch1.xhtml", "Zq")])
        title, *chunks = [part for part in _import(raw).split("\n\n") if part.strip()]
        self.assertEqual("Zq", title)
        spoken = reader.get_spoken_words(" ".join(chunks))
        self.assertEqual(spoken, reader.get_spoken_words(_load_bytes(raw)), doc)
        if reader._get_xhtml_book(raw) is None:
            return  # HTML5 moves or joins its words. The older code reads it, and can refuse the export.
        self.assertEqual(spoken, reader.get_spoken_words(_read_along(raw)), doc)
        _build(raw, chunks)


if __name__ == "__main__":
    unittest.main()
