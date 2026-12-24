"""Regression and contract tests for the shared selectolax HTML5 EPUB parser."""
import io
import logging
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

import alexandria_alignment as al
import epub_html5
import epub_readaloud as reader
import review_startup
from routers.script import extract_epub_text
from tests.test_epub_hidden_attribute import _load_bytes, make_epub
from tests.test_epub_readaloud_title_prefix import _build, _clips

HTML = "text/html"
XHTML = "application/xhtml+xml"


def _norm(text: str) -> str:
    return " ".join(text.split())


class ParserDispatchTableTests(unittest.TestCase):
    """Rule 15: one function decides which parser reads every EPUB chapter."""

    def test_single_dispatch_covers_xhtml_html_fallback_and_missing_package(self):
        self.assertEqual("xml", epub_html5.select_epub_chapter_parser(XHTML, xml_well_formed=True))
        self.assertEqual("xml", epub_html5.select_epub_chapter_parser("APPLICATION/XHTML+XML; charset=utf-8", xml_well_formed=True))
        self.assertEqual("xml", epub_html5.select_epub_chapter_parser(XHTML))
        self.assertEqual("legacy_html", epub_html5.select_epub_chapter_parser(XHTML, xml_well_formed=False))

        self.assertEqual("html5", epub_html5.select_epub_chapter_parser(HTML))
        self.assertEqual("html5", epub_html5.select_epub_chapter_parser("TEXT/HTML; charset=shift_jis"))
        self.assertEqual("html5", epub_html5.select_epub_chapter_parser("application/other-html"))
        self.assertEqual("legacy_html", epub_html5.select_epub_chapter_parser(HTML, legacy_fallback=True))

        with patch.object(epub_html5, "SELECTOLAX_AVAILABLE", False):
            self.assertEqual("legacy_html", epub_html5.select_epub_chapter_parser(HTML))
            self.assertEqual("xml", epub_html5.select_epub_chapter_parser(XHTML, xml_well_formed=True))


class AriaHiddenAndCrossBoundaryTests(unittest.TestCase):
    """#3756 and #3758: badly nested text/html keeps visible words across import and alignment."""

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
                self.assertEqual(expected, _norm(extract_epub_text("t.epub", archive_bytes=raw)))
                self.assertEqual(expected, _norm(_load_bytes(raw)))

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
                self.assertEqual(expected, _norm(extract_epub_text("t.epub", archive_bytes=raw)))
                self.assertEqual(expected, _norm(_load_bytes(raw)))


class MissingSelectolaxFallbackTests(unittest.TestCase):
    """Rule C / Item 6: missing selectolax falls back cleanly and warns in app log."""

    def test_missing_selectolax_warns_in_logger_and_diagnostics_log_and_reads_chapter(self):
        raw = make_epub("<p>Hello world.</p><p hidden=''>Secret.</p><p>Again.</p>",
                        media_type=HTML, toc_links=[])
        with tempfile.TemporaryDirectory() as tmp:
            old_data_dir = os.environ.get("ALEXANDRIA_DATA_DIR")
            os.environ["ALEXANDRIA_DATA_DIR"] = tmp
            epub_html5.reset_html5_fallback_warnings()
            try:
                with (
                    patch.object(epub_html5, "SELECTOLAX_AVAILABLE", False),
                    self.assertLogs("AlexandriaUI", level=logging.WARNING) as logs,
                ):
                    extracted = extract_epub_text("t.epub", archive_bytes=raw)
                    aligned = _load_bytes(raw)
                self.assertEqual("Hello world.\n\nAgain.", extracted)
                self.assertEqual("Hello world. Again.", _norm(aligned))
                self.assertTrue(
                    any("selectolax" in line and "install" in line.lower() for line in logs.output),
                    logs.output,
                )
                diag_path = Path(review_startup.get_failure_log_path())
                self.assertTrue(diag_path.exists(), "diagnostics.log should record fallback warning")
                diag_text = diag_path.read_text(encoding="utf-8")
                self.assertIn("epub_html5_fallback", diag_text)
                self.assertIn("missing_selectolax", diag_text)
                self.assertIn("install-selectolax", diag_text)
            finally:
                epub_html5.reset_html5_fallback_warnings()
                if old_data_dir is None:
                    os.environ.pop("ALEXANDRIA_DATA_DIR", None)
                else:
                    os.environ["ALEXANDRIA_DATA_DIR"] = old_data_dir


if __name__ == "__main__":
    unittest.main()
