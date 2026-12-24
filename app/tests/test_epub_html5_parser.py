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

import epub_html5
import epub_readaloud as reader
import review_startup
from routers.script import extract_epub_text
from tests.test_epub_hidden_attribute import _load_bytes, make_epub
from tests.test_epub_readaloud_title_prefix import _build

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


class ReadAloudHtml5ParityTests(unittest.TestCase):
    """#3703, #3757, #3760, #3762, and Item 4 cloned-id handling in read-along."""

    def test_issue_3703_bare_svg_and_math_get_real_xml_namespaces_and_case(self):
        body = (
            '<p>See <svg viewBox="0 0 9 9"><linearGradient gradientUnits="u"/>'
            '<text>Tag</text></svg> and <math><mrow definitionURL="u"><mi>x</mi></mrow></math>.</p>'
        )
        raw = make_epub(body, media_type=HTML, toc_links=[("ch1.xhtml", "Ch1")])
        for qwen in (False, True):
            out, _ = _build(raw, ["See Tag and x."], qwen=qwen)
            reader.validate_epub_readaloud(out)
            with zipfile.ZipFile(io.BytesIO(out)) as zf:
                root = ET.fromstring(zf.read("OEBPS/ch1.xhtml"))
            svg = root.find(f".//{{{epub_html5.SVG_NS}}}svg")
            self.assertIsNotNone(svg)
            self.assertEqual("0 0 9 9", svg.get("viewBox"))
            grad = root.find(f".//{{{epub_html5.SVG_NS}}}linearGradient")
            self.assertIsNotNone(grad)
            self.assertEqual("u", grad.get("gradientUnits"))
            math_el = root.find(f".//{{{epub_html5.MATH_NS}}}math")
            self.assertIsNotNone(math_el)
            mrow = root.find(f".//{{{epub_html5.MATH_NS}}}mrow")
            self.assertIsNotNone(mrow)
            self.assertEqual("u", mrow.get("definitionURL"))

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
                self.assertEqual(_norm(" ".join(chunks)), _norm(reader.get_xhtml_segments(raw, "OEBPS/ch1.xhtml")[2]))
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
                self.assertEqual(chunks[0], _norm(reader.get_xhtml_segments(raw, "OEBPS/ch1.xhtml")[2]))
                for qwen in (False, True):
                    out, _ = _build(raw, chunks, qwen=qwen)
                    reader.validate_epub_readaloud(out)

    def test_issue_3762_nested_ruby_parts_close_flat_in_readaloud(self):
        body = '<p><ruby><rb>kan<rt>r<rb>ji<rt>s</rt></rb></rt></rb></ruby> end.</p>'
        raw = make_epub(body, media_type=HTML, toc_links=[("ch1.xhtml", "Ch1")])
        self.assertEqual("kanji end.", _norm(_load_bytes(raw)))
        self.assertEqual("kanji end.", _norm(reader.get_xhtml_segments(raw, "OEBPS/ch1.xhtml")[2]))
        for qwen in (False, True):
            out, _ = _build(raw, ["kanji end."], qwen=qwen)
            reader.validate_epub_readaloud(out)

    def test_cloned_formatting_id_dropped_only_when_id_occurs_once_in_source(self):
        # Single source id="chap01" cloned by HTML5 active formatting reconstruction:
        # keep the first id and drop later reconstructed copies (even if prose mentions id="chap01").
        pg_body = '<p>Note id="chap01" in prose.</p><h2><a id="chap01"/>Chapter I</h2><p>Body.</p>'
        raw_pg = make_epub(pg_body, media_type=HTML, toc_links=[("ch1.xhtml", "Chapter I")])
        root, segs, _ = reader.get_xhtml_segments(raw_pg, "OEBPS/ch1.xhtml")
        ids = [el.get("id") for el in root.iter() if el.get("id") == "chap01"]
        self.assertEqual(["chap01"], ids)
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
                    reader.get_xhtml_segments(raw_dup, "OEBPS/ch1.xhtml")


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
        out = epub_html5.rewrite_html_css_type_selectors(src)
        self.assertIn('/* P { color: Red; } */', out)
        self.assertIn('p[data-stage="Lead"] { font-style: italic; font-family: "Times New Roman"; --MyVar: Red; }', out)
        self.assertIn('.ChapterTitle, #IntroHeading { color: Navy; background: url(Images/BG.png); }', out)
        self.assertIn('div > h1 + p:not(.Lead):is(span, em) { margin-top: 1em; }', out)
        self.assertIn('@media screen { blockquote p { padding-left: 1em; } }', out)
        self.assertIn('svg linearGradient, svg|text, svg[viewBox="0 0 9 9"] { fill: Black; }', out)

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
            f'<html xmlns="{epub_html5.XHTML_NS}"><head><title>T</title><style>{css}</style></head>'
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
                f'<?xml version="1.0"?><html xmlns="{epub_html5.XHTML_NS}" '
                'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Nav</title></head>'
                '<body><nav epub:type="toc"><ol>'
                '<li><a href="ch1.html">One</a></li><li><a href="ch2.xhtml">Two</a></li>'
                '</ol></nav></body></html>',
            )
            zf.writestr("OEBPS/style.css", css_bytes)
            zf.writestr(
                "OEBPS/ch1.html",
                '<!DOCTYPE html><html><head><link rel="stylesheet" href="style.css"/></head>'
                '<body><P data-stage="Lead">Chapter one.</P></body></html>',
            )
            zf.writestr(
                "OEBPS/ch2.xhtml",
                f'<?xml version="1.0"?><html xmlns="{epub_html5.XHTML_NS}"><head>'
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
            self.assertIn('style_2.css', zf.read("OEBPS/ch1.html").decode("utf-8"))
            self.assertIn('style.css', zf.read("OEBPS/ch2.xhtml").decode("utf-8"))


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
                self.assertEqual(expected, _norm(extract_epub_text("t.epub", archive_bytes=raw)))
                self.assertEqual(expected, _norm(_load_bytes(raw)))
                self.assertEqual(expected, _norm(reader.get_xhtml_segments(raw, "OEBPS/ch1.xhtml")[2]))
            with self.subTest(doc=doc, mode="fallback"), patch.object(epub_html5, "SELECTOLAX_AVAILABLE", False):
                epub_html5.reset_html5_fallback_warnings()
                self.assertEqual(expected, _norm(extract_epub_text("t.epub", archive_bytes=raw)))
                self.assertEqual(expected, _norm(_load_bytes(raw)))


class BlockSeparatorParityTests(unittest.TestCase):
    """#3951: dialog, xmp, optgroup, and hr keep adjacent words separate in all readers."""

    def test_issue_3951_dialog_xmp_optgroup_and_hr_keep_words_apart(self):
        for media in (HTML, XHTML):
            for tag in ("dialog", "xmp", "optgroup"):
                body = f"<p>One<{tag}>two</{tag}>three</p>"
                with self.subTest(media=media, tag=tag):
                    raw = make_epub(body, media_type=media, toc_links=[("ch1.xhtml", "Ch1")])
                    self.assertEqual(["one", "two", "three"], reader.get_spoken_words(extract_epub_text("t.epub", archive_bytes=raw).removeprefix("Ch1")))
                    self.assertEqual(["one", "two", "three"], reader.get_spoken_words(_load_bytes(raw)))
                    self.assertEqual(["one", "two", "three"], reader.get_spoken_words(reader.get_xhtml_segments(raw, "OEBPS/ch1.xhtml")[2]))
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
                    self.assertEqual(["a", "b"], reader.get_spoken_words(reader.get_xhtml_segments(raw_hr, "OEBPS/ch1.xhtml")[2]))
                    for qwen in (False, True):
                        out_hr, _ = _build(raw_hr, ["A B"], qwen=qwen)
                        reader.validate_epub_readaloud(out_hr)

            # Inline controls: <label> and <object> stay inline as in browsers.
            for inline_tag in ("label", "object"):
                with self.subTest(media=media, inline_tag=inline_tag):
                    raw_in = make_epub(f"<p>One<{inline_tag}>two</{inline_tag}>three</p>", media_type=media, toc_links=[])
                    self.assertEqual(["onetwothree"], reader.get_spoken_words(extract_epub_text("t.epub", archive_bytes=raw_in)))
                    self.assertEqual(["onetwothree"], reader.get_spoken_words(_load_bytes(raw_in)))


class PartTwoGuaranteesAndSafetyTests(unittest.TestCase):
    """Item 2 guards, depth limits, and runtime parse-error fallback (Rule C)."""

    def test_unclosed_template_keeps_words_and_exports_readaloud(self):
        # #3304 + Item 2: an unclosed <template> must not silence the rest of the chapter.
        raw = make_epub(
            "",
            media_type=HTML,
            raw_document=b"<html><body><p>Before.</p><template><p>Kept words.</p><p>After.</p></body></html>",
            toc_links=[("ch1.xhtml", "Ch1")],
        )
        self.assertEqual("Ch1 Before. Kept words. After.", _norm(extract_epub_text("t.epub", archive_bytes=raw)))
        self.assertEqual("Before. Kept words. After.", _norm(_load_bytes(raw)))
        self.assertEqual("Before. Kept words. After.", _norm(reader.get_xhtml_segments(raw, "OEBPS/ch1.xhtml")[2]))
        for qwen in (False, True):
            out, _ = _build(raw, ["Before.", "Kept words.", "After."], qwen=qwen)
            reader.validate_epub_readaloud(out)

    def test_legacy_3702_saved_script_fallback_exports_old_joined_reading(self):
        # Item 2: old scripts saved before #3702 joined words around <option> and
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

    def test_excessive_html5_nesting_refuses_readaloud_cleanly(self):
        deep = "<div>" * 450 + "Leaf." + "</div>" * 450
        raw = make_epub("", media_type=HTML, raw_document=deep.encode("utf-8"), toc_links=[])
        # Import and alignment walk iteratively and keep the leaf word.
        self.assertEqual("Leaf.", _norm(extract_epub_text("t.epub", archive_bytes=raw)))
        self.assertEqual("Leaf.", _norm(_load_bytes(raw)))
        # Read-along refuses cleanly before ElementTree recursion limits.
        with self.assertRaisesRegex(ValueError, "too deeply nested"):
            reader.get_xhtml_segments(raw, "OEBPS/ch1.xhtml")

    def test_runtime_lexbor_failure_falls_back_with_warning_without_losing_words(self):
        # Rule C: if selectolax raises unexpectedly at runtime, fall back to
        # the legacy parser and log an actionable warning rather than dropping words.
        raw = make_epub("<p>Hello world.</p>", media_type=HTML, toc_links=[("ch1.xhtml", "Ch1")])
        epub_html5.reset_html5_fallback_warnings()
        with patch.object(epub_html5, "_parse_lexbor", side_effect=RuntimeError("boom")), \
                self.assertLogs("AlexandriaUI", level="WARNING") as captured:
            self.assertEqual("Ch1 Hello world.", _norm(extract_epub_text("t.epub", archive_bytes=raw)))
            self.assertEqual("Hello world.", _norm(_load_bytes(raw)))
            self.assertEqual("Hello world.", _norm(reader.get_xhtml_segments(raw, "OEBPS/ch1.xhtml")[2]))
        self.assertTrue(any("selectolax==1.0.2" in msg for msg in captured.output), captured.output)


from hypothesis import example, given, settings, strategies as st
from tests import hypothesis_profile as _hypothesis_profile

assert _hypothesis_profile.ACTIVE_SETTINGS is not None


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
        raw = make_epub("", media_type=HTML, raw_document=doc.encode("utf-8"), toc_links=[])
        w_imp = reader.get_spoken_words(extract_epub_text("t.epub", archive_bytes=raw))
        w_aln = reader.get_spoken_words(_load_bytes(raw))
        w_ra = reader.get_spoken_words(reader.get_xhtml_segments(raw, "OEBPS/ch1.xhtml")[2])
        self.assertEqual(w_imp, w_aln, doc)
        self.assertEqual(w_imp, w_ra, doc)


if __name__ == "__main__":
    unittest.main()
