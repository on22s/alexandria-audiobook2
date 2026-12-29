"""Fail-first security and DoS regression tests for app/epub_readaloud.py (#4167).

Bare-Python CI safe: zero top-level hypothesis or third-party imports.
Synthetic inputs only.
"""
import io
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
import unittest
from unittest.mock import patch
import zipfile

import archive_utils
import epub_package
import epub_readaloud as er
import norn_epub_structure
import norn_epub_xml_safety
import norn_readaloud_markup
import norn_readaloud_navigation
import talhand_bounded_io
from tests.refactor_patch_helpers import patch_family


def _make_zip(entries):
    """Build a ZIP archive from (name, data, compress_type, unix_mode_or_0) tuples."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data, compress_type, unix_mode in entries:
            info = zipfile.ZipInfo(name)
            info.compress_type = compress_type
            if unix_mode:
                info.external_attr = unix_mode << 16
            zf.writestr(info, data)
    return buf.getvalue()


def _make_epub(
    *,
    chapter_name="OEBPS/ch1.xhtml",
    chapter_bytes=None,
    chapter_media_type="application/xhtml+xml",
    nav_bytes=None,
    nav_media_type="application/xhtml+xml",
    include_nav=True,
    extra_manifest="",
    extra_spine="",
    extra_entries=(),
    opf_bytes=None,
    container_bytes=None,
):
    if chapter_bytes is None:
        chapter_bytes = (
            b'<?xml version="1.0" encoding="utf-8"?>'
            b'<html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title></head>'
            b'<body><p id="p1">Hello world.</p></body></html>'
        )
    if nav_bytes is None:
        nav_bytes = (
            b'<?xml version="1.0" encoding="utf-8"?>'
            b'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            b'<head><title>Nav</title></head>'
            b'<body><nav epub:type="toc"><ol><li><a href="ch1.xhtml">One</a></li></ol></nav></body></html>'
        )
    nav_item = (
        f'<item id="nav" href="nav.xhtml" media-type="{nav_media_type}" properties="nav"/>'
        if include_nav
        else ""
    )
    if opf_bytes is None:
        href = chapter_name[len("OEBPS/"):] if chapter_name.startswith("OEBPS/") else chapter_name
        opf_bytes = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:identifier id="uid">urn:uuid:12345678-1234-1234-1234-123456789012</dc:identifier>'
            '<dc:title>Synthetic Book</dc:title><dc:language>en</dc:language>'
            '<meta property="dcterms:modified">2026-01-01T00:00:00Z</meta>'
            '</metadata>'
            f'<manifest><item id="ch1" href="{href}" media-type="{chapter_media_type}"/>'
            f'{nav_item}{extra_manifest}</manifest>'
            f'<spine><itemref idref="ch1"/>{extra_spine}</spine></package>'
        ).encode("utf-8")
    if container_bytes is None:
        container_bytes = (
            b'<?xml version="1.0" encoding="utf-8"?>'
            b'<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            b'<rootfiles><rootfile full-path="OEBPS/content.opf" '
            b'media-type="application/oebps-package+xml"/></rootfiles></container>'
        )
    entries = [
        ("mimetype", b"application/epub+zip", zipfile.ZIP_STORED, 0),
        ("META-INF/container.xml", container_bytes, zipfile.ZIP_DEFLATED, 0),
        ("OEBPS/content.opf", opf_bytes, zipfile.ZIP_DEFLATED, 0),
        (chapter_name, chapter_bytes, zipfile.ZIP_DEFLATED, 0),
    ]
    if include_nav:
        entries.append(("OEBPS/nav.xhtml", nav_bytes, zipfile.ZIP_DEFLATED, 0))
    entries.extend(extra_entries)
    return _make_zip(entries)


def _script_entries(text="Hello world."):
    return [{
        "index": 0,
        "prepared_text": text,
        "start_frame": 0,
        "end_frame": 24000,
        "sample_rate": 24000,
    }]


def _shift_utf7_markup(xml_text):
    """Encode an XML string as UTF-7 with `<`, `>`, `&`, and `"` shifted out of ASCII."""
    # Keep the XML declaration itself in ASCII (required for encoding sniff),
    # and UTF-7-shift the markup delimiters in the remainder.
    decl_end = xml_text.find("?>")
    if decl_end == -1:
        head, tail = "", xml_text
    else:
        head, tail = xml_text[:decl_end + 2], xml_text[decl_end + 2:]
    replacements = {"<": "+ADw-", ">": "+AD4-", "&": "+ACY-", '"': "+ACI-"}
    shifted = "".join(replacements.get(ch, ch) for ch in tail)
    return (head + shifted).encode("ascii")


class _CountingReader:
    """In-memory stream wrapper that fails if a reader pulls past an expected bound."""

    def __init__(self, header, repeat_chunk, total_bytes):
        self._header = header
        self._repeat = repeat_chunk
        self._total = total_bytes
        self.bytes_read = 0

    def read(self, size=-1):
        if size is None or size < 0:
            size = self._total - self.bytes_read
        if self.bytes_read >= self._total or size == 0:
            return b""
        remaining = min(size, self._total - self.bytes_read)
        out = bytearray()
        if self.bytes_read < len(self._header):
            take = min(remaining, len(self._header) - self.bytes_read)
            out.extend(self._header[self.bytes_read:self.bytes_read + take])
            self.bytes_read += take
            remaining -= take
        if remaining > 0:
            phase = (self.bytes_read - len(self._header)) % len(self._repeat)
            rotated = self._repeat[phase:] + self._repeat[:phase]
            reps = (remaining // len(self._repeat)) + 1
            chunk = (rotated * reps)[:remaining]
            out.extend(chunk)
            self.bytes_read += len(chunk)
        return bytes(out)


class RetainedLimitsAndZipBombTests(unittest.TestCase):
    def test_retained_xml_limit_is_bounded_well_below_20gib(self):
        limit = er._get_retained_xml_limit()
        self.assertEqual(er.MAX_EPUB_READALOUD_XML_BYTES, limit)
        self.assertLessEqual(limit, 8 * 1024 * 1024)
        with patch.object(archive_utils, "MAX_ARCHIVE_BYTES", 2 * 1024 * 1024):
            self.assertEqual(2 * 1024 * 1024, er._get_retained_xml_limit())

    def test_retained_css_and_svg_limits_are_tightly_bounded(self):
        self.assertLessEqual(er._get_retained_css_limit(), 2 * 1024 * 1024)
        self.assertGreater(er._get_retained_svg_limit(), 12 * 1024 * 1024)
        self.assertLessEqual(er._get_retained_svg_limit(), 32 * 1024 * 1024)

    def test_high_ratio_zip_bomb_rejected_before_build_and_stream(self):
        # 20 MiB whitespace compresses ~1028x (above EPUB_MAX_EXPANSION_RATIO=1000).
        bomb = b" " * (20 * 1024 * 1024)
        epub = _make_epub(extra_entries=[("OEBPS/bomb.bin", bomb, zipfile.ZIP_DEFLATED, 0)])
        with self.assertRaisesRegex(ValueError, "expansion ratio|archive limit"):
            er.get_spine_documents(epub)
        with self.assertRaisesRegex(ValueError, "expansion ratio|archive limit"):
            er.build_epub_readaloud(
                retained_epub_bytes=epub,
                audio_bytes=b"\xff\xfbx",
                audio_filename="audiobook.mp3",
                script_entries=_script_entries(),
            )
        with zipfile.ZipFile(io.BytesIO(epub)) as src, \
                zipfile.ZipFile(io.BytesIO(), "w", zipfile.ZIP_DEFLATED) as dst:
            with self.assertRaisesRegex(ValueError, "expansion ratio"):
                er._stream_retained_member(src, dst, "OEBPS/bomb.bin")
        with zipfile.ZipFile(io.BytesIO(epub)) as src:
            with self.assertRaisesRegex(ValueError, "expansion ratio"):
                er._read_archive_member_bounded(src, "OEBPS/bomb.bin", 32 * 1024 * 1024)

    def test_oversized_auxiliary_xhtml_nav_and_ncx_rejected_by_retained_xml_cap(self):
        # 9 MiB incompressible-ish payload (ratio ~10x, well under ratio cap, over 8 MiB XML cap).
        block = bytes(range(256))
        big_comment = (block * 40000)[:9 * 1024 * 1024]
        big_comment_ascii = big_comment.hex()[:9 * 1024 * 1024].encode("ascii")
        big_nav = (
            b'<?xml version="1.0" encoding="utf-8"?>'
            b'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            b'<body><nav epub:type="toc"><ol><li><a href="ch1.xhtml">One</a></li></ol></nav><!-- '
            + big_comment_ascii
            + b' --></body></html>'
        )
        epub_nav = _make_epub(nav_bytes=big_nav)
        with self.assertRaisesRegex(ValueError, "limit|exceeds"):
            er.get_spine_documents(epub_nav)

        # Oversized NCX (> 8 MiB) must be rejected without patching MAX_ARCHIVE_BYTES.
        big_ncx = b'<?xml version="1.0"?><ncx><!-- ' + big_comment_ascii + b' --></ncx>'
        ncx_zip = _make_zip([("OEBPS/toc.ncx", big_ncx, zipfile.ZIP_DEFLATED, 0)])
        manifest = {"ncx": {"path": "OEBPS/toc.ncx", "media_type": "application/x-dtbncx+xml"}}
        with self.assertRaisesRegex(ValueError, "limit|exceeds"):
            er.get_ncx_points(ncx_zip, manifest, "OEBPS/content.opf")

    def test_svg_has_text_enforces_byte_cap_without_reading_to_eof(self):
        limit = er._get_retained_svg_limit()
        # Simulate a 64 MiB streaming SVG without allocating 64 MiB.
        reader = _CountingReader(
            b'<svg xmlns="http://www.w3.org/2000/svg">',
            b'<path d="M0 0h1"/>',
            64 * 1024 * 1024,
        )
        with self.assertRaisesRegex(ValueError, "limit|exceeds"):
            er._svg_has_text(reader, resource="OEBPS/huge.svg")
        self.assertLessEqual(reader.bytes_read, limit + 64 * 1024 + 16)

    def test_svg_has_text_rejects_excessive_expansion_ratio(self):
        # First-chunk ratio violation must fail before creating an Expat parser.
        svg = b'<svg xmlns="http://www.w3.org/2000/svg">' + b'<g/>' * 5000 + b'</svg>'
        with patch.object(er.expat, "ParserCreate", wraps=er.expat.ParserCreate) as create_parser:
            with self.assertRaisesRegex(ValueError, "expansion ratio"):
                er._svg_has_text(io.BytesIO(svg), resource="OEBPS/bomb.svg", compress_size=5)
        self.assertEqual(0, create_parser.call_count)

        # Multi-chunk ratio violation (chunk 1 <= 1000x, chunk 2 > 1000x) must also fail.
        big_svg = b'<svg xmlns="http://www.w3.org/2000/svg">' + b'<g/>' * 25000 + b'</svg>'
        self.assertGreater(len(big_svg), er.EPUB_XML_DECL_MAX_BYTES + 3)
        with self.assertRaisesRegex(ValueError, "expansion ratio"):
            er._svg_has_text(io.BytesIO(big_svg), resource="OEBPS/bomb2.svg", compress_size=70)

    def test_svg_spine_item_over_limit_fails_closed_in_build(self):
        # 128 KiB SVG with patched small limit must fail closed (not silently skip).
        svg = b'<svg xmlns="http://www.w3.org/2000/svg">' + b'<g/>' * 2000 + b'</svg>'
        epub = _make_epub(
            extra_manifest='<item id="s1" href="pic.svg" media-type="image/svg+xml"/>',
            extra_spine='<itemref idref="s1"/>',
            extra_entries=[("OEBPS/pic.svg", svg, zipfile.ZIP_DEFLATED, 0)],
        )
        with patch.object(norn_epub_xml_safety, "MAX_EPUB_READALOUD_SVG_BYTES", 4096):
            with self.assertRaisesRegex(ValueError, "limit|exceeds"):
                er.build_epub_readaloud(
                    retained_epub_bytes=epub,
                    audio_bytes=b"\xff\xfbx",
                    audio_filename="audiobook.mp3",
                    script_entries=_script_entries(),
                )

    def test_stream_retained_member_rejects_oversized_and_special_modes(self):
        raw_zip = _make_zip([
            ("OEBPS/sym.bin", b"target", zipfile.ZIP_STORED, stat.S_IFLNK | 0o777),
            ("OEBPS/fifo.bin", b"data", zipfile.ZIP_STORED, stat.S_IFIFO | 0o600),
            ("OEBPS/big.bin", b"0123456789" * 200, zipfile.ZIP_STORED, 0),
        ])
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as src, \
                zipfile.ZipFile(io.BytesIO(), "w", zipfile.ZIP_DEFLATED) as dst:
            with self.assertRaises(ValueError):
                er._stream_retained_member(src, dst, "OEBPS/sym.bin")
            with self.assertRaises(ValueError):
                er._stream_retained_member(src, dst, "OEBPS/fifo.bin")
            with patch.object(src, "open", side_effect=AssertionError("must not open oversize member")):
                with self.assertRaises(ValueError):
                    er._stream_retained_member(src, dst, "OEBPS/big.bin", max_bytes=1024)

    def test_read_archive_member_bounded_rejects_symlink_and_fifo_entries(self):
        raw_zip = _make_zip([
            ("OEBPS/sym.xhtml", b"<html/>", zipfile.ZIP_STORED, stat.S_IFLNK | 0o777),
            ("OEBPS/fifo.xhtml", b"<html/>", zipfile.ZIP_STORED, stat.S_IFIFO | 0o600),
        ])
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as src:
            with self.assertRaises(ValueError):
                er._read_archive_member_bounded(src, "OEBPS/sym.xhtml", 1024)
            with self.assertRaises(ValueError):
                er._read_archive_member_bounded(src, "OEBPS/fifo.xhtml", 1024)

    def test_xhtml_book_caps_css_skips_remote_css_and_non_html_spine(self):
        # 9 MiB non-HTML SVG spine item must not fail _get_xhtml_book under 8 MiB chapter cap.
        # Use low-compressibility comments so ratio stays well under 1000x.
        svg_payload = b'<svg xmlns="http://www.w3.org/2000/svg"><!-- ' + (
            bytes(range(256)).hex().encode("ascii") * 18000
        )[:9 * 1024 * 1024] + b' --></svg>'
        epub_svg = _make_epub(
            extra_manifest='<item id="img" href="big.svg" media-type="image/svg+xml"/>',
            extra_spine='<itemref idref="img"/>',
            extra_entries=[("OEBPS/big.svg", svg_payload, zipfile.ZIP_DEFLATED, 0)],
        )
        self.assertIsNone(er._get_xhtml_book(epub_svg))

        # Remote stylesheet href must not trigger local member read; oversized local CSS must not rewrite.
        html_doc = (
            b'<!DOCTYPE html><html><head>'
            b'<link rel="stylesheet" href="https://example.invalid/style.css"/>'
            b'<link rel="stylesheet" href="big.css"/>'
            b'</head><body><p>Hello world.</p></body></html>'
        )
        big_css = (b"P { color: red; }\n" * 100)
        local_collision_css = b"BODY { color: blue; }\n"
        epub_css = _make_epub(
            chapter_name="OEBPS/ch1.html",
            chapter_bytes=html_doc,
            chapter_media_type="text/html",
            extra_manifest=(
                '<item id="css1" href="big.css" media-type="text/css"/>'
                '<item id="css2" href="style.css" media-type="text/css"/>'
            ),
            extra_entries=[
                ("OEBPS/big.css", big_css, zipfile.ZIP_DEFLATED, 0),
                ("OEBPS/style.css", local_collision_css, zipfile.ZIP_DEFLATED, 0),
                ("style.css", local_collision_css, zipfile.ZIP_DEFLATED, 0),
            ],
        )
        # Exercise get_stylesheet deterministically even without selectolax installed.
        seen_results = {}

        class _FakeChapter:
            xhtml = (
                b'<?xml version="1.0" encoding="utf-8"?>'
                b'<html xmlns="http://www.w3.org/1999/xhtml"><head>'
                b'<link rel="stylesheet" href="small.css"/></head>'
                b'<body><p>Hello world.</p></body></html>'
            )

        def _fake_get_chapter(_data, _media_type, _path, *, on_warning=None, get_stylesheet=None):
            seen_results["remote"] = get_stylesheet("https://example.invalid/style.css")
            seen_results["big"] = get_stylesheet("big.css")
            seen_results["small"] = get_stylesheet("small.css")
            return _FakeChapter()

        epub_css = _make_epub(
            chapter_name="OEBPS/ch1.html",
            chapter_bytes=html_doc,
            chapter_media_type="text/html",
            extra_manifest=(
                '<item id="css1" href="big.css" media-type="text/css"/>'
                '<item id="css2" href="style.css" media-type="text/css"/>'
                '<item id="css3" href="small.css" media-type="text/css"/>'
            ),
            extra_entries=[
                ("OEBPS/big.css", big_css, zipfile.ZIP_DEFLATED, 0),
                ("OEBPS/style.css", local_collision_css, zipfile.ZIP_DEFLATED, 0),
                ("style.css", local_collision_css, zipfile.ZIP_DEFLATED, 0),
                ("OEBPS/small.css", b"P { color: green; }\n", zipfile.ZIP_DEFLATED, 0),
            ],
        )
        with patch.object(norn_epub_xml_safety, "MAX_EPUB_READALOUD_CSS_BYTES", 64), \
                patch.object(er.Html5Reader, "get_chapter", side_effect=_fake_get_chapter):
            converted = er._get_xhtml_book(epub_css)
        self.assertIsNotNone(converted)
        self.assertEqual("https://example.invalid/style.css", seen_results["remote"])
        self.assertEqual("big.css", seen_results["big"])
        self.assertEqual("small_2.css", seen_results["small"])
        with zipfile.ZipFile(io.BytesIO(converted)) as zf:
            names = set(zf.namelist())
            # Remote URL and oversized CSS must stay untouched; valid small CSS rewrites.
            self.assertNotIn("OEBPS/big_2.css", names)
            self.assertNotIn("OEBPS/style_2.css", names)
            self.assertNotIn("style_2.css", names)
            self.assertIn("OEBPS/small_2.css", names)

    def test_corrupt_bzip2_members_raise_bad_zip_not_raw_oserror(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_BZIP2) as zf:
            zf.writestr("OEBPS/ch1.xhtml", b"A" * 200)
        corrupt = bytearray(buf.getvalue())
        corrupt[30 + len("OEBPS/ch1.xhtml") + 10] ^= 0xFF
        with zipfile.ZipFile(io.BytesIO(bytes(corrupt))) as zf:
            with self.assertRaises(zipfile.BadZipFile):
                er._read_archive_member_bounded(zf, "OEBPS/ch1.xhtml", 1024 * 1024)
            info = zf.getinfo("OEBPS/ch1.xhtml")
            with zf.open(info) as stream:
                with self.assertRaises(zipfile.BadZipFile):
                    er._svg_has_text(stream, resource="OEBPS/ch1.xhtml", member=info)
            with zipfile.ZipFile(io.BytesIO(), "w", zipfile.ZIP_DEFLATED) as out:
                with self.assertRaises(zipfile.BadZipFile):
                    er._stream_retained_member(zf, out, "OEBPS/ch1.xhtml")

    def test_validate_epub_readaloud_rejects_zip_bomb_symlink_and_entity_bomb_smil(self):
        valid_epub = _make_epub()
        built, _report = er.build_epub_readaloud(
            retained_epub_bytes=valid_epub,
            audio_bytes=b"\xff\xfbx" * 16,
            audio_filename="audiobook.mp3",
            script_entries=_script_entries(),
        )
        # 1. Add high-ratio ZIP bomb entry to a built EPUB.
        with zipfile.ZipFile(io.BytesIO(built)) as zf:
            base_entries = [
                (i.filename, zf.read(i.filename), i.compress_type, 0)
                for i in zf.infolist()
            ]
        bomb_built = _make_zip(
            base_entries + [("OEBPS/bomb.bin", b" " * (20 * 1024 * 1024), zipfile.ZIP_DEFLATED, 0)]
        )
        with self.assertRaisesRegex(ValueError, "expansion ratio|archive limit"):
            er.validate_epub_readaloud(bomb_built)

        # 2. Add symlink entry to a built EPUB.
        sym_built = _make_zip(
            base_entries + [("OEBPS/link.bin", b"../secret", zipfile.ZIP_STORED, stat.S_IFLNK | 0o777)]
        )
        with self.assertRaisesRegex(ValueError, "symlink"):
            er.validate_epub_readaloud(sym_built)

        # 3. Inject billion-laughs DTD into SMIL file.
        decls = ['<!ENTITY lol "lol">'] + [
            f'<!ENTITY lol{i} "{("&" + ("lol" if i == 1 else f"lol{i - 1}") + ";") * 10}">'
            for i in range(1, 7)
        ]
        smil_bomb = (
            '<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE smil [{"".join(decls)}]>'
            '<smil xmlns="http://www.w3.org/ns/SMIL" version="3.0"><body>'
            '<par id="p1"><text src="ch1.xhtml#p1"/><audio src="audio/audiobook.mp3" '
            'clipBegin="00:00:00.000" clipEnd="00:00:01.000"/></par></body></smil>'
        ).encode("utf-8")
        smil_entries = [
            (n, smil_bomb if n.endswith(".smil") else d, c, m)
            for n, d, c, m in base_entries
        ]
        with self.assertRaisesRegex(ValueError, "entity|entities"):
            er.validate_epub_readaloud(_make_zip(smil_entries))


class EntityExpansionAndShiftedEncodingTests(unittest.TestCase):
    def test_utf7_shifted_xhtml_keeps_internal_entity_literal(self):
        # Issue #4167 repro 1: shifted UTF-7 application/xhtml+xml (+ADw-!ENTITY ...).
        xml_text = (
            '<?xml version="1.0" encoding="UTF-7"?>'
            '<!DOCTYPE html [<!ENTITY x "EXPANDED">]>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>&x;</p></body></html>'
        )
        doc = _shift_utf7_markup(xml_text)
        self.assertNotIn(b"<!ENTITY", doc)
        self.assertIn(b"+ADw-!ENTITY", doc)
        epub = _make_epub(chapter_bytes=doc, chapter_media_type="application/xhtml+xml")
        _root, segments, full_text = er.get_xhtml_segments(
            epub, "OEBPS/ch1.xhtml", media_type="application/xhtml+xml"
        )
        self.assertEqual(["&x;"], [s["text"] for s in segments])
        self.assertEqual("&x;", full_text)

    def test_text_html_utf8_and_utf7_keep_internal_entity_literal(self):
        # Issue #4167 repro 2 & 3: UTF-8 and shifted UTF-7 text/html.
        doc = (
            '<?xml version="1.0" encoding="{enc}"?>'
            '<!DOCTYPE html [<!ENTITY x "EXPANDED">]>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>&x;</p></body></html>'
        )
        for enc, encode_fn in (
            ("utf-8", lambda s: s.encode("utf-8")),
            ("UTF-7", _shift_utf7_markup),
        ):
            with self.subTest(encoding=enc):
                raw_doc = encode_fn(doc.format(enc=enc))
                epub = _make_epub(
                    chapter_name="OEBPS/ch1.html",
                    chapter_bytes=raw_doc,
                    chapter_media_type="text/html",
                )
                _root, segments, full_text = er.get_xhtml_segments(
                    epub, "OEBPS/ch1.html", media_type="text/html"
                )
                self.assertEqual(["&x;"], [s["text"] for s in segments])
                self.assertEqual("&x;", full_text)

    def test_iso2022_jp_escape_split_entity_stays_literal(self):
        # Escape sequence \x1b(B splits "<!ENTITY" in raw bytes so latin-1 regex misses it.
        raw_doc = (
            b'<?xml version="1.0" encoding="iso-2022-jp"?>'
            b'<!DOCTYPE html [<!\x1b(BENTITY x "EXPANDED">]>'
            b'<html xmlns="http://www.w3.org/1999/xhtml"><body><p>&x;</p></body></html>'
        )
        self.assertNotIn(b"<!ENTITY", raw_doc)
        epub = _make_epub(chapter_bytes=raw_doc, chapter_media_type="application/xhtml+xml")
        _root, segments, _full = er.get_xhtml_segments(
            epub, "OEBPS/ch1.xhtml", media_type="application/xhtml+xml"
        )
        self.assertEqual(["&x;"], [s["text"] for s in segments])

    def test_billion_laughs_rejected_across_xhtml_html_utf7_svg_nav_ncx_and_package(self):
        decls = ['<!ENTITY lol "lol">']
        for i in range(1, 8):
            prev = "lol" if i == 1 else f"lol{i - 1}"
            decls.append(f'<!ENTITY lol{i} "{("&" + prev + ";") * 10}">')
        dtd = "<!DOCTYPE html [" + "".join(decls) + "]>"

        # 1. XHTML text and attribute (UTF-8 and UTF-7)
        for enc, codec, media in (
            ("utf-8", "utf-8", "application/xhtml+xml"),
            ("UTF-7", "utf-7", "application/xhtml+xml"),
            ("utf-8", "utf-8", "text/html"),
            ("UTF-7", "utf-7", "text/html"),
        ):
            for body in ('<p>&lol7;</p>', '<p title="&lol7;">hi</p>'):
                with self.subTest(site="chapter", enc=enc, media=media, body=body):
                    doc = (
                        f'<?xml version="1.0" encoding="{enc}"?>{dtd}'
                        f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{body}</body></html>'
                    ).encode(codec)
                    epub = _make_epub(chapter_bytes=doc, chapter_media_type=media)
                    with self.assertRaisesRegex(ValueError, "entity|entities"):
                        er.get_xhtml_segments(epub, "OEBPS/ch1.xhtml", media_type=media)

        # 2. get_literal_xhtml_markup
        doc_str = (
            f'<?xml version="1.0" encoding="utf-8"?>{dtd}'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><p title="&lol7;">hi</p></body></html>'
        )
        with self.assertRaisesRegex(ValueError, "entity|entities"):
            er.get_literal_xhtml_markup(doc_str)

        # 3. _svg_has_text
        svg_bomb = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE svg [{"".join(decls)}]>'
            '<svg xmlns="http://www.w3.org/2000/svg"><text>&lol7;</text></svg>'
        ).encode("utf-8")
        with self.assertRaisesRegex(ValueError, "entity|entities"):
            er._svg_has_text(io.BytesIO(svg_bomb), resource="OEBPS/pic.svg")

        # 4. nav.xhtml
        nav_bomb = (
            f'<?xml version="1.0" encoding="utf-8"?>{dtd}'
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            '<body><nav epub:type="toc"><ol><li><a href="ch1.xhtml">&lol7;</a></li></ol></nav></body></html>'
        ).encode("utf-8")
        epub_nav = _make_epub(nav_bytes=nav_bomb)
        with self.assertRaisesRegex(ValueError, "entity|entities"):
            er.get_spine_documents(epub_nav)

        # 5. NCX
        ncx_bomb = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE ncx [{"".join(decls)}]>'
            '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap>'
            '<navPoint id="n1"><navLabel><text>&lol7;</text></navLabel><content src="ch1.xhtml"/></navPoint>'
            '</navMap></ncx>'
        ).encode("utf-8")
        ncx_zip = _make_zip([("OEBPS/toc.ncx", ncx_bomb, zipfile.ZIP_DEFLATED, 0)])
        manifest = {"ncx": {"path": "OEBPS/toc.ncx", "media_type": "application/x-dtbncx+xml"}}
        with self.assertRaisesRegex(ValueError, "entity|entities"):
            er.get_ncx_points(ncx_zip, manifest, "OEBPS/content.opf")

        # 6. container.xml & content.opf
        container_bomb = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE container [{"".join(decls)}]>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
            '</rootfiles></container>'
        ).encode("utf-8")
        epub_container = _make_epub(container_bytes=container_bomb)
        with self.assertRaisesRegex(ValueError, "entity|entities"):
            er.get_spine_documents(epub_container)

        opf_bomb = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE package [{"".join(decls)}]>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:identifier id="uid">urn:uuid:1</dc:identifier><dc:title>&lol7;</dc:title>'
            '<dc:language>en</dc:language></metadata><manifest/><spine/></package>'
        ).encode("utf-8")
        epub_opf = _make_epub(opf_bytes=opf_bomb)
        with self.assertRaisesRegex(ValueError, "entity|entities"):
            er.get_spine_documents(epub_opf)

    def test_quadratic_attribute_entity_bomb_rejected_below_expat_8mb_threshold(self):
        # 50 KB entity referenced 150x = 7.5 MiB (passes stock Expat 8 MiB threshold!).
        big_entity = "A" * 50000
        refs = "&q;" * 150
        doc = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE html [<!ENTITY q "{big_entity}">]>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body><p title="{refs}">Hello</p></body></html>'
        ).encode("utf-8")
        epub = _make_epub(chapter_bytes=doc)
        with self.assertRaisesRegex(ValueError, "entity|entities"):
            er.get_xhtml_segments(epub, "OEBPS/ch1.xhtml", media_type="application/xhtml+xml")

        # Also test small entity (4000 bytes) repeated 200x = 800 KB in attribute (and in SVG).
        med_entity = "B" * 4000
        med_refs = "&m;" * 200
        doc2 = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE html [<!ENTITY m "{med_entity}">]>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body><p title="{med_refs}">Hello</p></body></html>'
        ).encode("utf-8")
        epub2 = _make_epub(chapter_bytes=doc2)
        with self.assertRaisesRegex(ValueError, "entity|entities"):
            er.get_xhtml_segments(epub2, "OEBPS/ch1.xhtml", media_type="application/xhtml+xml")

        svg_quad = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE svg [<!ENTITY m "{med_entity}">]>'
            f'<svg xmlns="http://www.w3.org/2000/svg"><path d="{med_refs}"/></svg>'
        ).encode("utf-8")
        with self.assertRaisesRegex(ValueError, "entity|entities"):
            er._svg_has_text(io.BytesIO(svg_quad), resource="OEBPS/pic.svg")

        # UTF-16LE quadratic attribute bomb in _svg_has_text must also be rejected.
        svg_quad_u16 = (
            f'<?xml version="1.0" encoding="utf-16"?>'
            f'<!DOCTYPE svg [<!ENTITY m "{med_entity}">]>'
            f'<svg xmlns="http://www.w3.org/2000/svg"><path d="{med_refs}"/></svg>'
        ).encode("utf-16")
        with self.assertRaisesRegex(ValueError, "entity|entities"):
            er._svg_has_text(io.BytesIO(svg_quad_u16), resource="OEBPS/pic_u16.svg")

        # Corrupt trailing byte inside a Shift_JIS comment must not bypass entity validation.
        corrupt_comment_sjis = (
            f'<?xml version="1.0" encoding="shift_jis"?>'
            f'<!DOCTYPE html [<!ENTITY m "{med_entity}">]>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body><p title="{med_refs}">hi</p><!-- '
        ).encode("ascii") + b"\x80" + b" --></body></html>"
        epub_sjis = _make_epub(chapter_bytes=corrupt_comment_sjis)
        with self.assertRaisesRegex(ValueError, "entity|entities"):
            er.get_xhtml_segments(epub_sjis, "OEBPS/ch1.xhtml", media_type="application/xhtml+xml")

        # Invalid UTF-8 trailing byte also fails closed without expanding entities.
        corrupt_tail_doc = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE html [<!ENTITY m "{med_entity}">]>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body><p title="{med_refs}">hi</p><p>'
        ).encode("utf-8") + b"\xff" + b"</p></body></html>"
        epub_tail = _make_epub(chapter_bytes=corrupt_tail_doc)
        with self.assertRaises(ValueError):
            er.get_xhtml_segments(epub_tail, "OEBPS/ch1.xhtml", media_type="application/xhtml+xml")

    def test_parameter_and_external_entities_rejected(self):
        for name, decl in (
            ("external_parameter", '<!ENTITY % p SYSTEM "x.ent">'),
            ("external_system", '<!ENTITY xxe SYSTEM "file:///etc/passwd">'),
            ("obfuscated_nested", '<!ENTITY a "x"><!ENTITY b "&#38;a;&#38;a;">'),
        ):
            with self.subTest(case=name):
                doc = (
                    f'<?xml version="1.0" encoding="utf-8"?>'
                    f'<!DOCTYPE html [{decl}]>'
                    '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Hello</p></body></html>'
                ).encode("utf-8")
                epub = _make_epub(chapter_bytes=doc)
                with self.assertRaisesRegex(ValueError, "entity|entities"):
                    er.get_xhtml_segments(epub, "OEBPS/ch1.xhtml", media_type="application/xhtml+xml")

    def test_utf8_members_with_a_contradicted_legacy_declaration_are_checked_as_utf8(self):
        # The accented name is malformed as windows-1252, but the readers recover UTF-8.
        dtds = {
            "attribute name": "<!ATTLIST b é CDATA '%s'>" % ("A" * 20000),
            "entity": "<!ENTITY é '%s'>" % ("A" * 4000),
        }
        for declared in ("windows-1252", "iso-8859-1", "utf-8"):
            for case, dtd in dtds.items():
                fill = "<b/>" * 2000 if case == "attribute name" else "<b title='&é;'/>" * 2000
                raw = (
                    f"<?xml version='1.0' encoding='{declared}'?><!DOCTYPE html [{dtd}]>"
                    "<html xmlns='http://www.w3.org/1999/xhtml'><head><title>T</title></head>"
                    f"<body><p>Hello</p>{fill}</body></html>"
                ).encode("utf-8")
                with self.subTest(declared=declared, case=case):
                    with self.assertRaises(er.UnsafeXmlEntityError):
                        er.get_xhtml_segments(_make_epub(chapter_bytes=raw), "OEBPS/ch1.xhtml")
                    for parse in (er._parse_safe_epub_xml, er._parse_safe_epub_xhtml_chapter):
                        with self.assertRaises(er.UnsafeXmlEntityError):
                            parse(raw, "OEBPS/ch1.xhtml")

    def test_expansion_is_refused_before_the_parser_materializes_it(self):
        value = "A" * 4000
        one_attribute = '<!DOCTYPE r [<!ENTITY x "%s">]><r a="%s"/>' % (value, "&x;" * 5000)
        tracemalloc.start()
        try:
            with self.assertRaises(er.UnsafeXmlEntityError):
                er._validate_xml_entities(one_attribute)
            self.assertLess(tracemalloc.get_traced_memory()[1], 4 * 1024 * 1024)
        finally:
            tracemalloc.stop()
        # Empty defaults add no bytes, so only the attribute count can refuse them.
        empty = "".join(f'a{i} CDATA "" ' for i in range(2000))
        with self.assertRaisesRegex(er.UnsafeXmlEntityError, "ATTLIST"):
            er._validate_xml_entities(f"<!DOCTYPE r [<!ATTLIST p {empty}>]><r>{'<p/>' * 500}</r>")

    def test_svg_reference_split_between_two_reads_is_counted(self):
        # 16 references stay under the 64 KiB limit and the 17th passes it.
        # Split across both the first-to-second read boundary (entity_decl tail)
        # and the second-to-third read boundary (_scan_entity_growth tail).
        first = er.EPUB_XML_DECL_MAX_BYTES + 3
        head = '<!DOCTYPE svg [<!ENTITY x "%s">]><svg>%s' % ("A" * 4000, '<g d="&x;"/>' * 16)
        for boundary in (first, first + 64 * 1024):
            for split in (1, 2):
                opening = '<g d="'
                padding = " " * (boundary - split - len(opening) - len(head))
                svg = f'{head}{padding}{opening}&x;"/></svg>'.encode("ascii")
                self.assertEqual(svg[boundary - split:boundary - split + 3], b"&x;")
                with self.subTest(boundary=boundary, split=split), self.assertRaises(er.UnsafeXmlEntityError):
                    er._svg_has_text(io.BytesIO(svg))

    def test_svg_growth_uses_bytes_read_across_the_whole_page(self):
        # Each reference adds 100 bytes. The complete page is exactly half
        # that growth, and the first read has fewer references per byte.
        head = b'<!DOCTYPE svg [<!ENTITY x "' + b"A" * 103 + b'">]><svg><!--'
        body = b'-->' + b'<path id="p" d="M0 0 L20 20 Z" style="&x;"/>' * 2000 + b'</svg>'
        padding = b"p" * (100_000 - len(head) - len(body))
        page = head + padding + body
        self.assertEqual(len(page), 100_000)
        self.assertFalse(er._svg_has_text(io.BytesIO(page)))
        stream = io.BytesIO(head + padding[1:] + body)
        with self.assertRaises(er.UnsafeXmlEntityError):
            er._svg_has_text(stream)
        self.assertEqual(stream.tell(), 99_999)

    def test_svg_references_are_counted_when_expat_would_delay_the_declaration(self):
        # Expat 2.6 waits for more input after a long comment, so without the fix the
        # entity handler runs after the read that holds the references.
        for comment in (140 * 1024, 200 * 1024, 700 * 1024):
            svg = '<!DOCTYPE svg [<!--%s--><!ENTITY x "%s">]><svg><g d="%s"/><!--%s--></svg>' % (
                "c" * comment, "A" * 4000, "&x;" * 40, " " * comment)
            # Expat's own limit, where Python can set it, must not be what refuses this.
            with self.subTest(comment=comment), patch_family(
                    (norn_epub_xml_safety, norn_readaloud_markup), "_tighten_expat_amplification"), \
                    self.assertRaises(er.UnsafeXmlEntityError):
                er._svg_has_text(io.BytesIO(svg.encode("ascii")))

    def test_svg_limits_hold_after_the_first_read(self):
        # The first 64 KiB get the whole-page check. The counters of the
        # streaming parser alone must refuse what comes after them.
        lead = f"<!--{' ' * 70 * 1024}-->"
        cases = {
            "long default": (f'<!ATTLIST b c CDATA "{"A" * 20000}">', "<b/>" * 5),
            "short default": (f'<!ATTLIST b c CDATA "{"A" * 60}">', "<b/>" * 20_000),
            "empty defaults": ("<!ATTLIST b %s>" % " ".join(f'a{i} CDATA ""' for i in range(2000)), "<b/>" * 40),
        }
        for case, (dtd, fill) in cases.items():
            svg = f"<!DOCTYPE svg [{dtd}]><svg>{lead}{fill}</svg>".encode()
            with self.subTest(case=case):
                stream = io.BytesIO(svg)
                with self.assertRaises(er.UnsafeXmlEntityError):
                    er._svg_has_text(stream)
                self.assertGreater(stream.tell(), er.EPUB_XML_DECL_MAX_BYTES + 3)
        late = {
            "nested": '<!ENTITY a "x"><!ENTITY b "&a;&a;">',
            "external": '<!ENTITY a SYSTEM "file:///nowhere">',
            "one default": f'<!ATTLIST b c CDATA "{"A" * 70_000}">',
        }
        for case, dtd in late.items():
            svg = f"{lead}<!DOCTYPE svg [{dtd}]><svg><g/></svg>".encode()
            with self.subTest(case=case), self.assertRaises(er.UnsafeXmlEntityError):
                er._svg_has_text(io.BytesIO(svg))

    def test_long_svg_token_is_read_in_linear_time(self):
        class _Reads(io.BytesIO):
            count = 0

            def read(self, size=-1):
                self.count += 1
                return super().read(size)

        stream = _Reads(b"<svg><!--%s--></svg>" % (b"c" * (15 * 1024 * 1024)))
        self.assertFalse(er._svg_has_text(stream))
        self.assertLess(stream.count, 40)

    def test_navigation_bomb_in_the_latin1_view_is_refused(self):
        # Byte F0 is a letter in Latin-1, a numero sign in ISO-8859-5 and broken UTF-8.
        # The valid UTF-8 title sends the page to the reader that forces Latin-1.
        dtds = {
            "attribute name": (b"<!ATTLIST b c CDATA '%s'>" % (b"A" * 20000), b"<b/>" * 400),
            "entity": (b"<!ENTITY x '%s'>" % (b"A" * 4000), b"<b c='%s'/>" % (b"&x;" * 2000)),
        }
        for case, (dtd, fill) in dtds.items():
            nav = (
                b"<?xml version='1.0' encoding='iso-8859-5'?><!DOCTYPE \xf0 [" + dtd + b"]>"
                b"<html xmlns='http://www.w3.org/1999/xhtml' xmlns:epub='http://www.idpf.org/2007/ops'>"
                b"<head><title>T \xc3\xa9</title></head><body>" + fill +
                b"<nav epub:type='toc'><ol><li><a href='ch1.xhtml'>One</a></li></ol></nav></body></html>"
            )
            with self.subTest(case=case), self.assertRaises(er.UnsafeXmlEntityError):
                er.build_epub_readaloud(
                    retained_epub_bytes=_make_epub(nav_bytes=nav), audio_bytes=b"ID3" + b"\0" * 200,
                    audio_filename="a.mp3", script_entries=_script_entries())

    def test_names_that_only_expats_latin1_table_accepts_do_not_hide_a_bomb(self):
        # Expat reads AA, B5 and BA as name letters in ISO-8859-1 and UTF-16, but not in UTF-8.
        for name in (b"\xaa", b"\xb5", b"\xba"):
            raw = (
                b"<?xml version='1.0' encoding='iso-8859-1'?><!DOCTYPE " + name
                + b" [<!ATTLIST b c CDATA '" + b"A" * 20000 + b"'>]>"
                b"<html xmlns='http://www.w3.org/1999/xhtml'><head><title>T</title></head>"
                b"<body><p>Hello</p>" + b"<b/>" * 40 + b"</body></html>"
            )
            wide = raw.decode("iso-8859-1").replace("iso-8859-1", "utf-16").encode("utf-16")
            for page in (raw, wide):
                with self.subTest(name=name, wide=page is wide), self.assertRaises(er.UnsafeXmlEntityError):
                    er.get_xhtml_segments(_make_epub(chapter_bytes=page), "OEBPS/ch1.xhtml")

    def test_damaged_byte_does_not_parse_a_bomb_before_the_check(self):
        # The tolerant decode parses a member that has an undecodable byte, here
        # in a comment, to learn whether a reader narrates it. 90 references stay
        # below the 100x at which Expat stops by itself.
        page = (
            '<?xml version="1.0" encoding="%s"?><!-- @ --><!DOCTYPE html [<!ENTITY a "' + 'A' * 400_000
            + '">]><html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            '<head><title>T</title></head><body><p title="' + '&a;' * 90 + '">Hello world.</p>'
            '<nav epub:type="toc"><ol><li><a href="ch1.xhtml">One</a></li></ol></nav></body></html>'
        )
        damaged = (page % 'utf-8').encode().replace(b'@', b'\xe9', 1)
        members = {
            "navigation": {"nav_bytes": damaged},
            "chapter": {"chapter_bytes": damaged},
            "HTML chapter": {"chapter_bytes": damaged, "chapter_name": "OEBPS/ch1.html",
                             "chapter_media_type": "text/html"},
            "UTF-16 chapter": {"chapter_bytes": b'\xff\xfe' + (page % 'utf-16').encode('utf-16-le').replace(
                b'@\0', b'\0\xd8', 1)},
        }
        for case, member in members.items():
            epub = _make_epub(**member)
            with self.subTest(case=case):
                tracemalloc.start()
                try:
                    with self.assertRaises(er.UnsafeXmlEntityError):
                        er.build_epub_readaloud(
                            retained_epub_bytes=epub, audio_bytes=b"ID3" + b"\0" * 200,
                            audio_filename="a.mp3", script_entries=_script_entries())
                    self.assertLess(tracemalloc.get_traced_memory()[1], 20 * 1024 * 1024)
                finally:
                    tracemalloc.stop()

        # Damaged byte inside an SVG first chunk must also refuse before get_epub_markup_refusal parses it.
        damaged_svg = (
            '<?xml version="1.0" encoding="utf-8"?><!-- @ -->'
            '<!DOCTYPE svg [<!ENTITY a "' + "A" * 60_000 + '">]>'
            '<svg xmlns="http://www.w3.org/2000/svg"><g d="' + "&a;" * 90 + '"/></svg>'
        ).encode("utf-8").replace(b"@", b"\xe9", 1)
        tracemalloc.start()
        try:
            with self.assertRaises(er.UnsafeXmlEntityError):
                er._svg_has_text(io.BytesIO(damaged_svg), resource="OEBPS/dmg.svg")
            self.assertLess(tracemalloc.get_traced_memory()[1], 4 * 1024 * 1024)
        finally:
            tracemalloc.stop()

    def test_source_bytes_and_decoded_text_are_both_checked(self):
        bomb = "[<!ATTLIST b c CDATA '%s'>]><html>%s</html>" % ("A" * 20000, "<b/>" * 40)
        cases = {
            # The last byte of the UTF-8 name and the bracket are one Shift JIS character.
            "UTF-8 declared as Shift JIS": (
                "<?xml version='1.0' encoding='shift_jis'?><!DOCTYPE ッ" + bomb).encode(),
            # Multi-pass recovery strips up to three leading BOMs before Expat parses.
            "two byte order marks": b"\xef\xbb\xbf" * 2 + b"<!DOCTYPE html " + bomb.encode(),
            "three UTF-8 byte order marks": b"\xef\xbb\xbf" * 3 + b"<!DOCTYPE html " + bomb.encode(),
            "three UTF-16-LE byte order marks": (
                b"\xff\xfe" * 3 + ("<!DOCTYPE html " + bomb).encode("utf-16-le")
            ),
            "three UTF-16-BE byte order marks": (
                b"\xfe\xff" * 3 + ("<!DOCTYPE html " + bomb).encode("utf-16-be")
            ),
            # Decoded UTF-8 collapses both invalid bytes (\xb5 and \xb6) to U+FFFD so
            # the tiny first declaration shadows the huge second one; only raw_view catches it.
            "three UTF-8 BOMs with replacement-shadowed raw entity": (
                b"\xef\xbb\xbf" * 3
                + b'<!DOCTYPE html [<!ENTITY \xb5 "x"><!ENTITY \xb6 "'
                + b"A" * 4000
                + b'">]><html>'
                + b"&\xb6;" * 60
                + b"</html>"
            ),
            "100k UTF-8 byte order marks": b"\xef\xbb\xbf" * 100_000 + b"<!DOCTYPE html " + bomb.encode(),
        }
        for case, raw in cases.items():
            with self.subTest(case=case):
                t0 = time.monotonic()
                with self.assertRaises(er.UnsafeXmlEntityError):
                    er._validate_raw_xml_entities(raw, "OEBPS/ch1.xhtml")
                self.assertLess(time.monotonic() - t0, 2.0)

    def test_repeated_boms_do_not_bypass_xhtml_chapter_or_build(self):
        att_body = (
            b'<!DOCTYPE html [<!ATTLIST b c CDATA "' + b"A" * 60000 + b'">]>'
            b'<html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title></head>'
            b'<body><p>Hello world.</p>' + b"<b/>" * 120 + b"</body></html>"
        )
        utf16_decl_att = b'<?xml version="1.0" encoding="utf-16"?>' + att_body
        for label, raw in (
            ("3x UTF-8 BOM", b"\xef\xbb\xbf" * 3 + att_body),
            ("3x UTF-8 BOM + utf-16 label", b"\xef\xbb\xbf" * 3 + utf16_decl_att),
            ("3x UTF-16-LE BOM", b"\xff\xfe" * 3 + att_body.decode("ascii").encode("utf-16-le")),
            ("3x UTF-16-BE BOM", b"\xfe\xff" * 3 + att_body.decode("ascii").encode("utf-16-be")),
        ):
            epub = _make_epub(chapter_bytes=raw)
            with self.subTest(case=label):
                with self.assertRaises(er.UnsafeXmlEntityError):
                    er._parse_safe_epub_xhtml_chapter(raw, "OEBPS/ch1.xhtml")
                with self.assertRaises(er.UnsafeXmlEntityError):
                    er.get_xhtml_segments(epub, "OEBPS/ch1.xhtml")
                with self.assertRaises(er.UnsafeXmlEntityError):
                    er.build_epub_readaloud(
                        retained_epub_bytes=epub,
                        audio_bytes=b"ID3" + b"\x00" * 200,
                        audio_filename="a.mp3",
                        script_entries=_script_entries(),
                    )

    def test_numeric_charref_entity_values_respect_utf8_byte_limit(self):
        # Numeric character references expand to multi-byte UTF-8 values even in byte-view mode,
        # including U+0410 which appears in _XML_BYTE_VIEW_HIGH.
        for charref, utf8_bytes in (("&#x1F600;", 4), ("&#x4E2D;", 3), ("&#x0410;", 2)):
            exact_count = 4096 // utf8_bytes
            with self.subTest(charref=charref):
                ok_raw = f"<!DOCTYPE html [<!ENTITY x '{charref * exact_count}'>]><html/>".encode("utf-8")
                er._validate_raw_xml_entities(ok_raw, "OEBPS/nav.xhtml")
                over_raw = f"<!DOCTYPE html [<!ENTITY x '{charref * (exact_count + 1)}'>]><html/>".encode("utf-8")
                with self.assertRaises(er.UnsafeXmlEntityError):
                    er._validate_raw_xml_entities(over_raw, "OEBPS/nav.xhtml")
        # Mixed literal non-ASCII bytes and numeric character references stay exact.
        mixed_ok = (
            "<!DOCTYPE html [<!ENTITY x '" + "А" * 1024 + "&#x1F600;" * 512 + "'>]><html/>"
        ).encode("utf-8")
        er._validate_raw_xml_entities(mixed_ok, "OEBPS/nav.xhtml")
        mixed_over = (
            "<!DOCTYPE html [<!ENTITY x '" + "А" * 1024 + "&#x1F600;" * 512 + "a'>]><html/>"
        ).encode("utf-8")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er._validate_raw_xml_entities(mixed_over, "OEBPS/nav.xhtml")
        # Parameter entities with numeric character references also keep exact UTF-8 byte counts.
        pe_over = f"<!DOCTYPE html [<!ENTITY % pe '{'&#x1F600;' * 1025}'>]><html/>".encode("utf-8")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er._validate_raw_xml_entities(pe_over, "OEBPS/nav.xhtml")
        over_opf = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<!DOCTYPE package [<!ENTITY x "' + "&#x1F600;" * 1025 + '">]>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:identifier id="uid">urn:uuid:12345678-1234-1234-1234-123456789012</dc:identifier>'
            '<dc:title>Book</dc:title><dc:language>en</dc:language>'
            '<meta property="dcterms:modified">2026-01-01T00:00:00Z</meta></metadata>'
            '<manifest><item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/></manifest>'
            '<spine><itemref idref="ch1"/></spine></package>'
        ).encode("utf-8")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er.build_epub_readaloud(
                retained_epub_bytes=_make_epub(opf_bytes=over_opf),
                audio_bytes=b"ID3" + b"\x00" * 200,
                audio_filename="a.mp3",
                script_entries=_script_entries(),
            )

    def test_get_epub_language_stream_works_without_readalong_export_loaded(self):
        valid_epub = _make_epub()
        with patch.dict(sys.modules, {"readalong_export": None}):
            self.assertEqual("en", er.get_epub_language_from_path(io.BytesIO(valid_epub)))
            with patch.object(talhand_bounded_io, "MAX_RETAINED_EPUB_BYTES", 64):
                with self.assertRaisesRegex(ValueError, "size bound"):
                    er.get_epub_language_from_path(io.BytesIO(valid_epub))
        with patch.object(talhand_bounded_io, "MAX_RETAINED_EPUB_BYTES", 64):
            with self.assertRaisesRegex(ValueError, "size bound"):
                er.get_epub_language_from_path(io.BytesIO(valid_epub))

    def test_entity_value_limit_counts_source_bytes(self):
        for encoding, bytes_per_letter in (("windows-1252", 1), ("utf-8", 2), ("utf-16", 2)):
            page = "<?xml version='1.0' encoding='%s'?><!DOCTYPE html [<!ENTITY x '%s'>]><html/>"
            letters = 4096 // bytes_per_letter
            with self.subTest(encoding=encoding):
                # The decoded text counts too, and there a letter has two bytes.
                raw = (page % (encoding, "é" * min(letters, 2048))).encode(encoding)
                er._validate_raw_xml_entities(raw, "OEBPS/ch1.xhtml")
                raw = (page % (encoding, "é" * (letters + 1))).encode(encoding)
                with self.assertRaises(er.UnsafeXmlEntityError):
                    er._validate_raw_xml_entities(raw, "OEBPS/ch1.xhtml")

    def test_byte_view_letters_are_distinct_names_in_expat(self):
        letters = er._XML_BYTE_VIEW[0x80:]
        self.assertEqual((len(er._XML_BYTE_VIEW), len(set(letters))), (256, 128))
        names = []
        parser = er.expat.ParserCreate("utf-8")
        parser.StartElementHandler = lambda name, _attrs: names.append(name)
        parser.Parse("<r>%s</r>" % "".join(f"<{letter}/>" for letter in letters), True)
        self.assertEqual(names, ["r", *letters])

    def test_internal_parameter_entities_are_accepted_and_never_expanded(self):
        # The form that MathML 2.0, appendix A, documents for prefixed MathML.
        mathml = '<!ENTITY % MATHML.prefixed "INCLUDE"><!ENTITY % MATHML.prefix "mml">'
        page = (
            '<?xml version="1.0" encoding="utf-8"?><!DOCTYPE html [%s]>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title></head>'
            '<body><p id="p1">Hello world.</p>%s</body></html>'
        )
        epub = _make_epub(chapter_bytes=(page % (mathml, "")).encode("utf-8"))
        _root, segments, _full = er.get_xhtml_segments(epub, "OEBPS/ch1.xhtml")
        self.assertEqual([segment["text"] for segment in segments], ["Hello world."])
        hidden = "<!ENTITY % d \"<!ATTLIST b t CDATA '{}'>\">%d;".format("A" * 4000)
        root = er._parse_safe_epub_xml((page % (hidden, "<b/>" * 2000)).encode("utf-8"), "d.xhtml")
        self.assertEqual([b.attrib for b in root.iter("{http://www.w3.org/1999/xhtml}b")], [{}] * 2000)
        # A parameter entity has its own namespace, and its value is never read.
        shared_name = '<!ENTITY %% x "%s &other;"><!ENTITY x "a">' % ("A" * 4000)
        er._validate_xml_entities(page % (shared_name, "&x;" * 2000))
        # A parameter entity sharing a name with a general entity in ATTLIST stays safe.
        shared_att = '<!ENTITY % a "AAAAAAAAAA"><!ENTITY a "x"><!ATTLIST p d CDATA "&a;">'
        er._validate_xml_entities(page % (shared_att, "<p/>"))
        svg = ('<!DOCTYPE svg [%s]><svg><g/></svg>' % mathml).encode("utf-8")
        self.assertFalse(er._svg_has_text(io.BytesIO(svg)))
        with self.assertRaises(er.UnsafeXmlEntityError):
            many = "".join(f'<!ENTITY % p{i} "a">' for i in range(257))
            er._validate_xml_entities(f"<!DOCTYPE r [{many}]><r/>")


class PathAndStreamSafetyTests(unittest.TestCase):
    def test_get_epub_language_from_path_rejects_bytes_symlink_and_fifo(self):
        valid_epub = _make_epub()
        with tempfile.TemporaryDirectory() as tmp:
            real_path = Path(tmp) / "book.epub"
            real_path.write_bytes(valid_epub)
            self.assertEqual("en", er.get_epub_language_from_path(real_path))
            self.assertEqual("en", er.get_epub_language_from_path(str(real_path)))
            self.assertEqual("en", er.get_epub_language_from_path(os.fsencode(real_path)))

            if hasattr(os, "symlink"):
                sym_path = Path(tmp) / "link.epub"
                try:
                    os.symlink(real_path, sym_path)
                except OSError as error:
                    # Windows needs Developer Mode or admin rights for a link (#4365).
                    if getattr(error, "winerror", None) != 1314:
                        raise
                else:
                    with self.assertRaises(ValueError):
                        er.get_epub_language_from_path(sym_path)
                    with self.assertRaises(ValueError):
                        er.get_epub_language_from_path(os.fsencode(sym_path))

            if hasattr(os, "mkfifo") and sys.platform != "win32":
                fifo_path = Path(tmp) / "pipe.epub"
                os.mkfifo(fifo_path)
                for candidate in (fifo_path, os.fsencode(fifo_path)):
                    done = threading.Event()

                    def _unblock_fifo(path=fifo_path, event=done):
                        if not event.wait(0.25):
                            try:
                                fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
                                os.close(fd)
                            except OSError:
                                pass

                    helper = threading.Thread(target=_unblock_fifo, daemon=True)
                    helper.start()
                    try:
                        with self.assertRaises(ValueError):
                            er.get_epub_language_from_path(candidate)
                    finally:
                        done.set()
                        helper.join(timeout=1.0)

        # Open pipe file descriptor (non-regular) and oversized in-memory stream must also refuse.
        if hasattr(os, "pipe"):
            r_fd, w_fd = os.pipe()
            try:
                os.close(w_fd)
                w_fd = -1
                with os.fdopen(r_fd, "rb") as pipe_stream:
                    r_fd = -1
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        er.get_epub_language_from_path(pipe_stream)
            finally:
                for fd in (r_fd, w_fd):
                    if fd >= 0:
                        os.close(fd)
        with patch.object(talhand_bounded_io, "MAX_RETAINED_EPUB_BYTES", 64):
            with self.assertRaisesRegex(ValueError, "size bound"):
                er.get_epub_language_from_path(io.BytesIO(valid_epub))

    def test_a_refused_windows_symlink_keeps_the_other_path_checks(self):
        refused = OSError(22, "A required privilege is not held by the client")
        refused.winerror = 1314
        with patch.object(os, "symlink", side_effect=refused) as link, patch.object(
                er, "get_epub_language_from_path", wraps=er.get_epub_language_from_path) as read:
            self.test_get_epub_language_from_path_rejects_bytes_symlink_and_fifo()
        link.assert_called_once()
        sources = [call.args[0] for call in read.call_args_list]
        names = [Path(os.fsdecode(source)).name for source in sources if isinstance(source, (str, bytes, Path))]
        self.assertEqual(3, names.count("book.epub"))
        self.assertNotIn("link.epub", names)
        self.assertIsInstance(sources[-1], io.BytesIO)
        # Any other failure to make the link is still an error.
        with patch.object(os, "symlink", side_effect=PermissionError(13, "denied")), \
                self.assertRaises(PermissionError):
            self.test_get_epub_language_from_path_rejects_bytes_symlink_and_fifo()

    def test_paths_and_streams_use_the_same_size_limit(self):
        raw = _make_epub()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.epub"
            path.write_bytes(raw)
            for limit, accepted in ((len(raw), True), (len(raw) - 1, False)):
                with patch.object(talhand_bounded_io, "MAX_RETAINED_EPUB_BYTES", limit), \
                        path.open("rb") as opened:
                    for source in (path, opened, io.BytesIO(raw)):
                        with self.subTest(source=type(source).__name__, accepted=accepted):
                            if accepted:
                                self.assertEqual("en", er.get_epub_language_from_path(source))
                            else:
                                with self.assertRaisesRegex(ValueError, "bound"):
                                    er.get_epub_language_from_path(source)

    def test_valid_epub_readaloud_roundtrip_and_benign_entities_preserved(self):
        # Benign DTD entities must keep working end-to-end with literal semantics.
        chapter = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<!DOCTYPE html [<!ENTITY nbsp "&#160;"><!ENTITY e "Substitute">]>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title></head>'
            '<body><p id="p1">&e; world.</p></body></html>'
        ).encode("utf-8")
        epub = _make_epub(chapter_bytes=chapter)
        built, report = er.build_epub_readaloud(
            retained_epub_bytes=epub,
            audio_bytes=b"\xff\xfbx" * 16,
            audio_filename="audiobook.mp3",
            script_entries=_script_entries(er.get_spoken_text("&e; world.")),
        )
        self.assertEqual(1, report["spine_documents"])
        er.validate_epub_readaloud(built)


class Round2PrecheckSecurityAndMutationTests(unittest.TestCase):
    def test_attlist_entity_and_fixed_quadratic_expansion_rejected_everywhere(self):
        big = "A" * 3500
        for default_clause in ('CDATA "&a;"', 'CDATA #FIXED "&a;"'):
            dtd = f'<!DOCTYPE html [<!ENTITY a "{big}"><!ATTLIST p d {default_clause}>]>'
            xml_text = (
                '<?xml version="1.0" encoding="{enc}"?>'
                f'{dtd}<html xmlns="http://www.w3.org/1999/xhtml">'
                f'<body>{"<p/>" * 500}<p>hi</p></body></html>'
            )
            for enc, encode_fn in (
                ("utf-8", lambda s: s.encode("utf-8")),
                ("UTF-7", _shift_utf7_markup),
            ):
                raw = encode_fn(xml_text.format(enc=enc))
                with self.subTest(clause=default_clause, enc=enc, site="parse"):
                    with self.assertRaises(er.UnsafeXmlEntityError):
                        er._parse_safe_epub_xml(raw, "OEBPS/ch1.xhtml")
                for media in ("application/xhtml+xml", "text/html"):
                    with self.subTest(clause=default_clause, enc=enc, media=media):
                        epub = _make_epub(chapter_bytes=raw, chapter_media_type=media)
                        with self.assertRaises(er.UnsafeXmlEntityError):
                            er.get_xhtml_segments(epub, "OEBPS/ch1.xhtml", media_type=media)

        # Direct get_literal_xhtml_markup, nav.xhtml, and SVG ATTLIST entity bombs.
        dtd_nav = f'<!DOCTYPE html [<!ENTITY a "{big}"><!ATTLIST span d CDATA "&a;">]>'
        nav_bomb = (
            f'<?xml version="1.0" encoding="utf-8"?>{dtd_nav}'
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            f'<body><nav epub:type="toc"><ol><li><a href="ch1.xhtml">{"<span/>" * 500}One</a>'
            '</li></ol></nav></body></html>'
        ).encode("utf-8")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er.get_literal_xhtml_markup(nav_bomb.decode("utf-8"))
        with self.assertRaises(er.UnsafeXmlEntityError):
            er.get_spine_documents(_make_epub(nav_bytes=nav_bomb))

        svg_bomb = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE svg [<!ENTITY a "{"A" * 4000}"><!ATTLIST g d CDATA "&a;">]>'
            f'<svg xmlns="http://www.w3.org/2000/svg">{"<g/>" * 1900}</svg>'
        ).encode("utf-8")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er._svg_has_text(io.BytesIO(svg_bomb), resource="OEBPS/att.svg")

        # In-DTD ATTLIST entity explosion must fail before Expat expands the default.
        in_dtd_xml = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE html [<!ENTITY a "{"A" * 4000}"><!ATTLIST p d CDATA "{"&a;" * 1900}">]>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><p/></body></html>'
        ).encode("utf-8")
        with self.assertRaisesRegex(er.UnsafeXmlEntityError, "ATTLIST default entity expansion is disallowed"):
            er._parse_safe_epub_xml(in_dtd_xml, "OEBPS/in_dtd.xhtml")
        # Even a small growing entity referenced inside ATTLIST is rejected pre-expansion.
        small_ent_attlist = (
            b'<?xml version="1.0" encoding="utf-8"?>'
            b'<!DOCTYPE html [<!ENTITY a "AAAAAAAAAA"><!ATTLIST p d CDATA "&a;">]>'
            b'<html xmlns="http://www.w3.org/1999/xhtml"><body><p/></body></html>'
        )
        with self.assertRaisesRegex(er.UnsafeXmlEntityError, "ATTLIST default entity expansion is disallowed"):
            er._parse_safe_epub_xml(small_ent_attlist, "OEBPS/small_ent_att.xhtml")
        in_dtd_svg = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE svg [<!ENTITY a "{"A" * 4000}"><!ATTLIST g d CDATA "{"&a;" * 1900}">]>'
            '<svg xmlns="http://www.w3.org/2000/svg"><g/></svg>'
        ).encode("utf-8")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er._svg_has_text(io.BytesIO(in_dtd_svg), resource="OEBPS/in_dtd.svg")

        # Non-ASCII entity name referenced inside ATTLIST.
        non_ascii_ent = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE html [<!ENTITY 章 "{big}"><!ATTLIST p d CDATA "&章;">]>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{"<p/>" * 500}</body></html>'
        ).encode("utf-8")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er._parse_safe_epub_xml(non_ascii_ent, "OEBPS/u_ent.xhtml")

    def test_attlist_literal_default_bombs_and_unicode_prefixes_rejected(self):
        # Pure literal ATTLIST defaults (no <!ENTITY>) across sizes, prefixes, and split tags.
        cases = [
            (
                "literal_3500",
                f'<!DOCTYPE html [<!ATTLIST p d CDATA "{"A" * 3500}">]>'
                f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{"<p/>" * 500}</body></html>',
            ),
            (
                "literal_100_sub256_below_64k_total",
                f'<!DOCTYPE html [<!ATTLIST p d CDATA "{"A" * 100}">]>'
                f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{"<p/>" * 200}</body></html>',
            ),
            (
                "literal_200_sub256",
                f'<!DOCTYPE html [<!ATTLIST p d CDATA "{"A" * 200}">]>'
                f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{"<p/>" * 500}</body></html>',
            ),
            (
                "literal_60_small",
                f'<!DOCTYPE html [<!ATTLIST p d CDATA "{"A" * 60}">]>'
                f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{"<p/>" * 2000}</body></html>',
            ),
            (
                "unicode_prefix",
                f'<!DOCTYPE html [<!ATTLIST 章:p d CDATA "{"A" * 3500}">]>'
                f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:章="urn:x">'
                f'<body>{"<章:p/>" * 500}</body></html>',
            ),
            (
                "multi_element_split",
                f'<!DOCTYPE html [<!ATTLIST a d CDATA "{"A" * 200}">'
                f'<!ATTLIST b d CDATA "{"A" * 200}">]>'
                f'<html xmlns="http://www.w3.org/1999/xhtml">'
                f'<body>{"<a/>" * 250}{"<b/>" * 250}</body></html>',
            ),
            (
                "stacked_attrs_over_64k",
                '<!DOCTYPE html [<!ATTLIST p '
                + " ".join(f'a{i} CDATA "{"A" * 4000}"' for i in range(18))
                + '>]><html xmlns="http://www.w3.org/1999/xhtml"><body><p/></body></html>',
            ),
        ]
        for label, body in cases:
            doc = f'<?xml version="1.0" encoding="utf-8"?>{body}'
            with self.subTest(case=label, site="parse"):
                with self.assertRaises(er.UnsafeXmlEntityError):
                    er._parse_safe_epub_xml(doc.encode("utf-8"), f"OEBPS/{label}.xhtml")
            with self.subTest(case=label, site="literal_markup"):
                with self.assertRaises(er.UnsafeXmlEntityError):
                    er.get_literal_xhtml_markup(doc)

        # Literal ATTLIST bomb in UTF-7 get_xhtml_segments and in _svg_has_text.
        utf7_lit = _shift_utf7_markup(
            f'<?xml version="1.0" encoding="UTF-7"?>'
            f'<!DOCTYPE html [<!ATTLIST p d CDATA "{"A" * 3500}">]>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{"<p/>" * 500}</body></html>'
        )
        for media in ("application/xhtml+xml", "text/html"):
            with self.assertRaises(er.UnsafeXmlEntityError):
                er.get_xhtml_segments(
                    _make_epub(chapter_bytes=utf7_lit, chapter_media_type=media),
                    "OEBPS/ch1.xhtml",
                    media_type=media,
                )

        for svg_label, svg_doc in (
            (
                "svg_lit_200",
                f'<!DOCTYPE svg [<!ATTLIST g d CDATA "{"A" * 200}">]>'
                f'<svg xmlns="http://www.w3.org/2000/svg">{"<g/>" * 500}</svg>',
            ),
            (
                "svg_lit_60",
                f'<!DOCTYPE svg [<!ATTLIST g d CDATA "{"A" * 60}">]>'
                f'<svg xmlns="http://www.w3.org/2000/svg">{"<g/>" * 3000}</svg>',
            ),
            (
                "svg_stacked_attrs",
                '<!DOCTYPE svg [<!ATTLIST g '
                + " ".join(f'a{i} CDATA "{"A" * 4000}"' for i in range(18))
                + '>]><svg xmlns="http://www.w3.org/2000/svg"><g/></svg>',
            ),
        ):
            with self.subTest(case=svg_label):
                with self.assertRaises(er.UnsafeXmlEntityError):
                    er._svg_has_text(io.BytesIO(svg_doc.encode("utf-8")), resource=f"OEBPS/{svg_label}.svg")

    def test_benign_and_commented_attlist_declarations_accepted(self):
        # Benign default attributes, duplicate ATTLIST (first wins), predefined/non-growing entities.
        benign = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<!DOCTYPE html ['
            '<!ENTITY nbsp "&#160;">'
            '<!ATTLIST p class CDATA "default-class">'
            '<!ATTLIST p class CDATA "ignored-second-decl">'
            '<!ATTLIST p title CDATA "&amp;">'
            '<!ATTLIST p data-sp CDATA "&nbsp;">'
            ']>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{"<p/>" * 2000}<p>Hello world.</p></body></html>'
        )
        root = er._parse_safe_epub_xml(benign.encode("utf-8"), "OEBPS/benign.xhtml")
        self.assertIsNotNone(root)
        benign_no_entity = benign.replace('<!ENTITY nbsp "&#160;">', "").replace(
            '<!ATTLIST p data-sp CDATA "&nbsp;">', ""
        )
        self.assertEqual(benign_no_entity, er.get_literal_xhtml_markup(benign_no_entity))
        _r, segments, _f = er.get_xhtml_segments(
            _make_epub(chapter_bytes=benign.encode("utf-8")),
            "OEBPS/ch1.xhtml",
            media_type="application/xhtml+xml",
        )
        self.assertEqual(["Hello world."], [s["text"] for s in segments])

        # Commented-out ATTLIST referencing a growing unused entity must still pass.
        commented = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE html [<!ENTITY a "{"A" * 3500}"><!-- <!ATTLIST p d CDATA "&a;"> -->]>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Safe text.</p></body></html>'
        ).encode("utf-8")
        self.assertIsNotNone(er._parse_safe_epub_xml(commented, "OEBPS/commented.xhtml"))

        # Benign SVG ATTLIST must pass and keep text detection accurate.
        benign_svg = (
            '<!DOCTYPE svg [<!ATTLIST g class CDATA "cls">]>'
            f'<svg xmlns="http://www.w3.org/2000/svg">{"<g/>" * 2000}<text>Label</text></svg>'
        ).encode("utf-8")
        self.assertTrue(er._svg_has_text(io.BytesIO(benign_svg), resource="OEBPS/benign.svg"))

    def test_corrupt_zstandard_and_extra_zip_errors_translated_to_bad_zip(self):
        # Cross-version check: any error registered in _EXTRA_CORRUPT_ZIP_ERRORS translates cleanly.
        class _FakeZstdError(Exception):
            pass

        sample_zip = _make_zip([("OEBPS/ch1.xhtml", b"<svg/>", zipfile.ZIP_DEFLATED, 0)])
        with patch_family((norn_epub_xml_safety, norn_readaloud_markup),
                          "_EXTRA_CORRUPT_ZIP_ERRORS", (_FakeZstdError,)):
            with zipfile.ZipFile(io.BytesIO(sample_zip)) as zf:
                with patch.object(norn_epub_xml_safety, "read_epub_member_chunk", side_effect=_FakeZstdError("bad frame")):
                    with self.assertRaises(er.EpubCorruptStreamError):
                        er._read_archive_member_bounded(zf, "OEBPS/ch1.xhtml", 1024)
                    with zipfile.ZipFile(io.BytesIO(), "w", zipfile.ZIP_DEFLATED) as out:
                        with self.assertRaises(er.EpubCorruptStreamError):
                            er._stream_retained_member(zf, out, "OEBPS/ch1.xhtml")
                    info = zf.getinfo("OEBPS/ch1.xhtml")
                    with zf.open(info) as stream:
                        with self.assertRaises(er.EpubCorruptStreamError):
                            er._svg_has_text(stream, resource="OEBPS/ch1.xhtml", member=info)

            class _BoomStream:
                def read(self, _size=-1):
                    raise _FakeZstdError("bad direct frame")

            with self.assertRaises(er.EpubCorruptStreamError):
                er._svg_has_text(_BoomStream(), resource="OEBPS/direct.svg")

            with patch_family((norn_epub_xml_safety, norn_epub_structure),
                              "_get_retained_package", side_effect=_FakeZstdError("bad container")):
                with self.assertRaisesRegex(ValueError, "malformed"):
                    er.get_epub_language_from_path(io.BytesIO(_make_epub()))

        # Native Python 3.14+ ZIP_ZSTANDARD corrupt stream verification (no skipTest).
        zstd_type = getattr(zipfile, "ZIP_ZSTANDARD", None)
        if zstd_type is not None:
            from compression.zstd import ZstdError
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zstd_type) as zf:
                zf.writestr("META-INF/container.xml", b"X" * 512)
            corrupt = bytearray(buf.getvalue())
            # Corrupt the Zstandard frame magic header so raw decompression raises ZstdError.
            corrupt[30 + len("META-INF/container.xml")] ^= 0xFF
            corrupt_bytes = bytes(corrupt)
            with zipfile.ZipFile(io.BytesIO(corrupt_bytes)) as zf:
                with self.assertRaises(ZstdError):
                    zf.read("META-INF/container.xml")
                with self.assertRaises(er.EpubCorruptStreamError):
                    er._read_archive_member_bounded(zf, "META-INF/container.xml", 1024 * 1024)
                with zipfile.ZipFile(io.BytesIO(), "w", zipfile.ZIP_DEFLATED) as out:
                    with self.assertRaises(er.EpubCorruptStreamError):
                        er._stream_retained_member(zf, out, "META-INF/container.xml")
                info = zf.getinfo("META-INF/container.xml")
                with zf.open(info) as stream:
                    with self.assertRaises(er.EpubCorruptStreamError):
                        er._svg_has_text(stream, resource="META-INF/container.xml", member=info)
                with zf.open(info) as stream:
                    with self.assertRaises(er.EpubCorruptStreamError):
                        er._svg_has_text(stream, resource="META-INF/container.xml")
            with self.assertRaisesRegex(ValueError, "malformed"):
                er.get_epub_language_from_path(io.BytesIO(corrupt_bytes))

    def test_ratio_checks_reject_non_finite_limits_and_huge_sizes_without_overflow(self):
        huge = zipfile.ZipInfo("OEBPS/huge.bin")
        huge.file_size = 10**310
        huge.compress_size = 10
        for ratio in (1000, 1000.0):
            with self.assertRaisesRegex(ValueError, "expansion ratio"):
                er._validate_zip_member_entry(huge, max_ratio=ratio)

        # Float multiply would overflow to inf on 1e308 * 100 or OverflowError on 10.5 * 10**310.
        huge_float = zipfile.ZipInfo("OEBPS/huge_float.bin")
        huge_float.file_size = 10**400
        huge_float.compress_size = 100
        with self.assertRaisesRegex(ValueError, "expansion ratio"):
            er._validate_zip_member_entry(huge_float, max_ratio=1e308)

        huge_compressed = zipfile.ZipInfo("OEBPS/huge_comp.bin")
        huge_compressed.file_size = 100
        huge_compressed.compress_size = 10**310
        er._validate_zip_member_entry(huge_compressed, max_ratio=10.5)

        sample = _make_zip([("OEBPS/a.bin", b"hello", zipfile.ZIP_STORED, 0)])
        with zipfile.ZipFile(io.BytesIO(sample)) as src, \
                zipfile.ZipFile(io.BytesIO(), "w", zipfile.ZIP_DEFLATED) as dst:
            info = src.getinfo("OEBPS/a.bin")
            for bad_ratio in (float("nan"), float("inf"), float("-inf"), 0, -1, True, False, "10"):
                with self.subTest(bad_ratio=bad_ratio):
                    with self.assertRaises(ValueError):
                        er._validate_zip_member_entry(info, max_ratio=bad_ratio)
                    with self.assertRaises(ValueError):
                        er._stream_retained_member(src, dst, "OEBPS/a.bin", max_ratio=bad_ratio)

        for bad_csize in (-1, True, "5"):
            with self.assertRaises(ValueError):
                er._svg_has_text(io.BytesIO(b"<svg/>"), compress_size=bad_csize)
        self.assertFalse(er._svg_has_text(io.BytesIO(b"<svg/>"), compress_size=10**310))

    def test_archive_limit_member_limit_and_preflight_audio_distinction(self):
        # Kills M05_archive_limit_20gib, M06_member_limit_disabled, M11_preflight_nonaudio_disabled.
        self.assertEqual(er.EPUB_MAX_EXPANDED_BYTES, er._get_retained_archive_limit())
        with patch.object(archive_utils, "MAX_ARCHIVE_BYTES", 1024 * 1024):
            self.assertEqual(1024 * 1024, er._get_retained_archive_limit())

        self.assertEqual(er.EPUB_MAX_MEMBERS, er._get_retained_member_limit())
        with patch.object(archive_utils, "MAX_ARCHIVE_MEMBERS", 123):
            self.assertEqual(123, er._get_retained_member_limit())

        over_archive = zipfile.ZipInfo("OEBPS/big.bin")
        over_archive.file_size = er.EPUB_MAX_EXPANDED_BYTES + 1
        over_archive.compress_size = er.EPUB_MAX_EXPANDED_BYTES + 1
        with self.assertRaisesRegex(ValueError, "archive limit"):
            er._preflight_readaloud_archive([over_archive])

        too_many = []
        for idx in range(er.EPUB_MAX_MEMBERS + 1):
            zi = zipfile.ZipInfo(f"OEBPS/f{idx}.bin")
            zi.file_size = 1
            zi.compress_size = 1
            too_many.append(zi)
        with self.assertRaisesRegex(ValueError, "too many members"):
            er._preflight_readaloud_archive(too_many)

        large_size = er.EPUB_MAX_EXPANDED_BYTES + (44 * 1024 * 1024)
        big_audio = zipfile.ZipInfo("OEBPS/audio/book.mp3")
        big_audio.file_size = large_size
        big_audio.compress_size = large_size
        er._preflight_readaloud_archive([big_audio], allow_large_audio=True)

        big_image = zipfile.ZipInfo("OEBPS/images/cover.jpg")
        big_image.file_size = large_size
        big_image.compress_size = large_size
        with self.assertRaisesRegex(ValueError, "archive limit"):
            er._preflight_readaloud_archive([big_image], allow_large_audio=True)

    def test_zip_entry_encrypted_directory_payload_preopen_and_nonseekable_guards(self):
        # Kills M10_zip_encrypted_disabled, M14_read_preopen_size_disabled, and Low notes.
        enc_info = zipfile.ZipInfo("OEBPS/secret.xhtml")
        enc_info.file_size = 10
        enc_info.compress_size = 10
        enc_info.flag_bits |= 0x1
        with self.assertRaisesRegex(ValueError, "encrypted"):
            er._validate_zip_member_entry(enc_info)

        raw_zip = _make_zip([("OEBPS/ch1.xhtml", b"0123456789" * 20, zipfile.ZIP_STORED, 0)])
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as src:
            info = src.getinfo("OEBPS/ch1.xhtml")
            info.flag_bits |= 0x1
            with self.assertRaisesRegex(ValueError, "encrypted"):
                er._read_archive_member_bounded(src, "OEBPS/ch1.xhtml", 1024)
            info.flag_bits &= ~0x1
            with patch.object(src, "open", side_effect=AssertionError("must not open oversize member")):
                with self.assertRaisesRegex(ValueError, "limit|exceeds"):
                    er._read_archive_member_bounded(src, "OEBPS/ch1.xhtml", 64)

        empty_dir = zipfile.ZipInfo("OEBPS/empty/")
        empty_dir.file_size = 0
        empty_dir.compress_size = 2
        er._validate_zip_member_entry(empty_dir, allow_directory=True)

        payload_dir = zipfile.ZipInfo("OEBPS/bad/")
        payload_dir.file_size = 50000
        payload_dir.compress_size = 1
        with self.assertRaisesRegex(ValueError, "directory"):
            er._validate_zip_member_entry(payload_dir, allow_directory=True)

        class _NonSeekable(io.RawIOBase):
            def readable(self):
                return True

            def seekable(self):
                return False

            def read(self, _size=-1):
                return b""

        with self.assertRaisesRegex(ValueError, "not seekable"):
            er.get_epub_language_from_path(_NonSeekable())

    def test_svg_skipped_entity_and_entity_count_value_boundaries(self):
        # Kills M21_svg_skipped_entity_disabled, M25_entity_count_limit_disabled,
        # and M26_entity_value_bytes_disabled.
        svg_ent = (
            b'<?xml version="1.0" encoding="utf-8"?>'
            b'<!DOCTYPE svg [<!ENTITY lbl "Hello">]>'
            b'<svg xmlns="http://www.w3.org/2000/svg"><text>&lbl;</text></svg>'
        )
        self.assertTrue(er._svg_has_text(io.BytesIO(svg_ent), resource="OEBPS/lbl.svg"))

        # 256 leaves room for a chapter that declares all 252 HTML 4 entities.
        decls_256 = "".join(f'<!ENTITY e{i} "a">' for i in range(256))
        er._validate_xml_entities(f'<!DOCTYPE r [{decls_256}]><r/>', "OEBPS/256.xhtml")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er._validate_xml_entities(
                f'<!DOCTYPE r [{decls_256}<!ENTITY e256 "a">]><r/>', "OEBPS/257.xhtml"
            )

        ok_4096 = f'<!DOCTYPE r [<!ENTITY v "{"A" * 4096}">]><r/>'
        er._validate_xml_entities(ok_4096, "OEBPS/4096.xhtml")
        bad_4097 = f'<!DOCTYPE r [<!ENTITY v "{"A" * 4097}">]><r/>'
        with self.assertRaises(er.UnsafeXmlEntityError):
            er._validate_xml_entities(bad_4097, "OEBPS/4097.xhtml")

    def test_xhtml_book_respects_retained_xml_limit_and_skips_scheme_only_css(self):
        # Kills M30_xhtml_book_remote_css_allowed and checks _get_xhtml_book uses _get_retained_xml_limit().
        html_doc = (
            b'<!DOCTYPE html><html><head>'
            b'<link rel="stylesheet" href="urn:style.css"/>'
            b'</head><body><p>Hello world.</p></body></html>'
        )
        epub = _make_epub(
            chapter_name="OEBPS/ch1.html",
            chapter_bytes=html_doc,
            chapter_media_type="text/html",
            extra_manifest='<item id="css1" href="style.css" media-type="text/css"/>',
            extra_entries=[("OEBPS/style.css", b"P { color: blue; }\n", zipfile.ZIP_DEFLATED, 0)],
        )
        seen = {}
        read_members = []
        orig_read = er._read_archive_member_bounded

        def _spy_read(archive, name, max_bytes, *, member_index=None):
            read_members.append(name)
            return orig_read(archive, name, max_bytes, member_index=member_index)

        class _FakeChapter:
            xhtml = (
                b'<?xml version="1.0" encoding="utf-8"?>'
                b'<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Hello world.</p></body></html>'
            )

        def _fake_get_chapter(_data, _media_type, _path, *, on_warning=None, get_stylesheet=None):
            seen["urn"] = get_stylesheet("urn:style.css")
            seen["https"] = get_stylesheet("https://example.invalid/style.css")
            seen["proto_rel"] = get_stylesheet("//example.invalid/style.css")
            seen["frag"] = get_stylesheet("#frag")
            return _FakeChapter()

        with patch_family((norn_epub_xml_safety, norn_epub_structure, norn_readaloud_navigation, er),
                          "_read_archive_member_bounded", side_effect=_spy_read), \
                patch.object(er.Html5Reader, "get_chapter", side_effect=_fake_get_chapter):
            converted = er._get_xhtml_book(epub)
        self.assertIsNotNone(converted)
        self.assertEqual("urn:style.css", seen["urn"])
        self.assertEqual("https://example.invalid/style.css", seen["https"])
        self.assertEqual("//example.invalid/style.css", seen["proto_rel"])
        self.assertEqual("#frag", seen["frag"])
        self.assertNotIn("OEBPS/style.css", read_members)

        # Patch archive_utils.MAX_ARCHIVE_BYTES below MAX_EPUB_READALOUD_XML_BYTES (above EPUB size)
        # to verify _get_xhtml_book passes _get_retained_xml_limit(), not MAX_EPUB_READALOUD_XML_BYTES.
        seen_caps = {}

        def _cap_spy_read(archive, name, max_bytes, *, member_index=None):
            seen_caps[name] = max_bytes
            return orig_read(archive, name, max_bytes, member_index=member_index)

        with patch.object(archive_utils, "MAX_ARCHIVE_BYTES", 65536), \
                patch_family((norn_epub_xml_safety, norn_epub_structure, norn_readaloud_navigation, er),
                             "_read_archive_member_bounded", side_effect=_cap_spy_read), \
                patch.object(er.Html5Reader, "get_chapter", side_effect=_fake_get_chapter):
            er._get_xhtml_book(epub)
        self.assertEqual(65536, seen_caps.get("OEBPS/ch1.html"))

    def test_build_epub_readaloud_enforces_cumulative_stream_budget(self):
        # Kills M35_build_cumulative_budget_disabled.
        a1 = b"A" * 1200
        a2 = b"B" * 1200
        epub = _make_epub(
            extra_entries=[
                ("OEBPS/a1.bin", a1, zipfile.ZIP_STORED, 0),
                ("OEBPS/a2.bin", a2, zipfile.ZIP_STORED, 0),
            ],
        )
        budgets = []
        orig_stream = er._stream_retained_member

        def _spy_stream(src, dst, name, cancel_check=None, *, max_bytes=None, max_ratio=er.EPUB_MAX_EXPANSION_RATIO):
            budgets.append((name, max_bytes))
            return orig_stream(src, dst, name, cancel_check=cancel_check, max_bytes=max_bytes, max_ratio=max_ratio)

        with patch.object(er, "_stream_retained_member", side_effect=_spy_stream):
            er.build_epub_readaloud(
                retained_epub_bytes=epub,
                audio_bytes=b"\xff\xfbx" * 16,
                audio_filename="audiobook.mp3",
                script_entries=_script_entries(),
            )
        self.assertEqual(["OEBPS/a1.bin", "OEBPS/a2.bin"], [name for name, _ in budgets])
        self.assertEqual(budgets[0][1] - len(a1), budgets[1][1])

        # Also verify cumulative exhaustion fails closed when the 2nd asset exceeds remaining budget.
        with patch_family((norn_epub_xml_safety, norn_readaloud_navigation),
                          "_preflight_readaloud_archive", lambda *_a, **_kw: None), \
                patch_family((norn_epub_xml_safety, norn_readaloud_markup, er),
                             "_get_retained_archive_limit", return_value=2000):
            with self.assertRaisesRegex(ValueError, "archive limit"):
                er.build_epub_readaloud(
                    retained_epub_bytes=epub,
                    audio_bytes=b"\xff\xfbx" * 16,
                    audio_filename="audiobook.mp3",
                    script_entries=_script_entries(),
                )


class ParserOutputLimitTests(unittest.TestCase):
    """The entity check follows what the parser emits, in linear time (#4167)."""

    @staticmethod
    def _page(dtd, body):
        return (
            f'<?xml version="1.0" encoding="utf-8"?>{dtd}'
            '<html xmlns="http://www.w3.org/1999/xhtml">'
            f'<head><title>T</title></head><body><p id="p1">Hello world.</p>{body}</body></html>'
        )

    @staticmethod
    def _build(epub):
        return er.build_epub_readaloud(
            retained_epub_bytes=epub,
            audio_bytes=b"\xff\xfbx" * 16,
            audio_filename="audiobook.mp3",
            script_entries=_script_entries(),
        )[0]

    def test_large_svg_spine_page_with_repeated_styles_exports_unchanged(self):
        style = "fill-rule:evenodd;clip-rule:evenodd;fill:#FFFFFF;stroke:#000000;"
        styles = "".join(f'<!ENTITY st{i} "{style}">' for i in range(4))
        paths = "".join(
            f'<path style="&st{i % 4};" d="M1{i},2c3.2,1.1,4.5,6.6,1.2,9.9z"/>'
            for i in range(1500))
        svg = (
            f'<?xml version="1.0" encoding="utf-8"?><!DOCTYPE svg [{styles}]>'
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9">{paths}</svg>'
        ).encode()
        self.assertGreater(len(svg), 85 * 1024)
        self.assertGreater((len(style) - len("&st0;")) * 1500, 64 * 1024)
        self.assertFalse(er._svg_has_text(io.BytesIO(svg)))
        epub = _make_epub(
            extra_manifest='<item id="s" href="s.svg" media-type="image/svg+xml"/>',
            extra_spine='<itemref idref="s"/>',
            extra_entries=[("OEBPS/s.svg", svg, zipfile.ZIP_DEFLATED, 0)])
        built = self._build(epub)
        er.validate_epub_readaloud(built)
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            self.assertEqual(svg, archive.read("OEBPS/s.svg"))
        self.assertTrue(er._svg_has_text(io.BytesIO(svg.replace(b"</svg>", b"<text>Label</text></svg>"))))

    def test_large_non_ascii_svg_spine_page_exports_across_chunk_boundary(self):
        first = er.EPUB_XML_DECL_MAX_BYTES + 3
        for label, value in (
            ("cyrillic", "П" * 40),
            ("cjk", "界" * 26),
            ("emoji", "🎶" * 20),
        ):
            styles = f'<!ENTITY st0 "{value}">'
            paths = "".join(
                f'<path style="&st0;" d="M1{i:04d},2c3.2,1.1,4.5,6.6,1.2,9.9z"/>'
                for i in range(1500))
            svg = (
                f'<?xml version="1.0" encoding="utf-8"?><!DOCTYPE svg [{styles}]>'
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9">{paths}</svg>'
            ).encode("utf-8")
            self.assertGreater(len(svg), first)
            with self.subTest(script=label):
                self.assertFalse(er._svg_has_text(io.BytesIO(svg), resource=f"OEBPS/{label}.svg"))
        cyr_style = f'<!ENTITY st0 "{"П" * 40}">'
        cyr_paths = "".join(
            f'<path style="&st0;" d="M1{i:04d},2c3.2,1.1,4.5,6.6,1.2,9.9z"/>'
            for i in range(1500))
        cyr_xml = (
            f'<?xml version="1.0" encoding="utf-16"?><!DOCTYPE svg [{cyr_style}]>'
            f'<svg xmlns="http://www.w3.org/2000/svg">{cyr_paths}</svg>'
        )
        self.assertFalse(er._svg_has_text(io.BytesIO(cyr_xml.encode("utf-16")), resource="OEBPS/u16le.svg"))
        self.assertFalse(
            er._svg_has_text(io.BytesIO(b"\xfe\xff" + cyr_xml.encode("utf-16-be")), resource="OEBPS/u16be.svg"))
        # Cut a two-byte UTF-8 character across the exact first-read boundary.
        head = (
            f'<?xml version="1.0" encoding="utf-8"?><!DOCTYPE svg [{cyr_style}]>'
            '<svg xmlns="http://www.w3.org/2000/svg">'
        ).encode("utf-8")
        chunk1 = "".join(
            f'<path style="&st0;" d="M1{i:04d},2c3.2,1.1,4.5,6.6,1.2,9.9z"/>'
            for i in range(1100)).encode("utf-8")
        pad = b"a" * (first - len(head) - len(chunk1) - len(b"<!--") - 1)
        tail = "".join(
            f'<path style="&st0;" d="M2{i:04d},2c3.2,1.1,4.5,6.6,1.2,9.9z"/>'
            for i in range(300)).encode("utf-8")
        split_svg = head + chunk1 + b"<!--" + pad + "П".encode("utf-8") + b"-->" + tail + b"</svg>"
        self.assertEqual(split_svg[first - 1:first + 1], "П".encode("utf-8"))
        epub = _make_epub(
            extra_manifest='<item id="s" href="s.svg" media-type="image/svg+xml"/>',
            extra_spine='<itemref idref="s"/>',
            extra_entries=[("OEBPS/s.svg", split_svg, zipfile.ZIP_DEFLATED, 0)])
        built = self._build(epub)
        er.validate_epub_readaloud(built)
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            self.assertEqual(split_svg, archive.read("OEBPS/s.svg"))

    def test_svg_burst_credit_uses_raw_source_bytes_across_encodings(self):
        cases = (
            (
                "windows-1252",
                b'<?xml version="1.0" encoding="windows-1252"?><!DOCTYPE svg [<!ENTITY x "'
                + b"A" * 4000
                + b'">]><!--'
                + b"a" * (512 * 1024)
                + b'--><svg><g a="'
                + (b"&x;" + b"\x80" * 685) * 300
                + b'"/></svg>',
            ),
            (
                "iso-8859-1",
                b'<?xml version="1.0" encoding="iso-8859-1"?><!DOCTYPE svg [<!ENTITY x "'
                + b"A" * 4000
                + b'">]><!--'
                + b"a" * (512 * 1024)
                + b'--><svg><g a="'
                + (b"&x;" + b"\xe9" * 1025) * 300
                + b'"/></svg>',
            ),
            (
                "utf-16-le-cjk",
                (
                    '<?xml version="1.0" encoding="utf-16"?><!DOCTYPE svg [<!ENTITY x "'
                    + "A" * 4000
                    + '">]><!--'
                    + "a" * (512 * 1024)
                    + '--><svg><g a="'
                    + ("&x;" + "界" * 670) * 200
                    + '"/></svg>'
                ).encode("utf-16-le"),
            ),
        )
        for label, svg in cases:
            with self.subTest(codec=label), self.assertRaises(er.UnsafeXmlEntityError):
                er._svg_has_text(io.BytesIO(svg), resource=f"OEBPS/{label}.svg")

    def test_svg_late_doctype_attlist_entity_expansion_refused_across_chunks(self):
        class _ExactSplit(io.BytesIO):
            def __init__(self, data, cuts):
                super().__init__(data)
                self._cuts = list(cuts)

            def read(self, size=-1):
                if self._cuts:
                    take = min(size, self._cuts.pop(0)) if size >= 0 else self._cuts.pop(0)
                    return super().read(take)
                return super().read(size)

        first = er.EPUB_XML_DECL_MAX_BYTES + 3
        lead = b"<!--" + b"a" * (first - 7) + b"-->"
        ent = b'<!DOCTYPE svg [<!ENTITY x "' + b"A" * 4000 + b'">'
        atts = b"".join(
            f'<!ATTLIST g{i} a CDATA "{"&x;" * 16}">'.encode("ascii")
            for i in range(4))
        pad = b"<!--" + b"b" * (65536 - len(ent) - len(atts) + 100) + b"-->"
        next_chunk_end = lead + ent + atts + pad + b"]><svg/>"
        with self.assertRaisesRegex(er.UnsafeXmlEntityError, "ATTLIST"):
            er._svg_has_text(io.BytesIO(next_chunk_end), resource="OEBPS/late_att.svg")
        epub = _make_epub(
            extra_manifest='<item id="s" href="s.svg" media-type="image/svg+xml"/>',
            extra_spine='<itemref idref="s"/>',
            extra_entries=[("OEBPS/s.svg", next_chunk_end, zipfile.ZIP_DEFLATED, 0)])
        with self.assertRaisesRegex(er.UnsafeXmlEntityError, "ATTLIST"):
            self._build(epub)

        for case, dtd_a, dtd_b in (
            ("split_attlist", ent + b"<!ATT", b'LIST g a CDATA "&x;">]><svg/>'),
            ("split_ref", ent + b'<!ATTLIST g a CDATA "&', b'x;">]><svg/>'),
            ("split_comment_close", ent + b"<!-- note --", b'><!ATTLIST g a CDATA "&x;">]><svg/>'),
        ):
            with self.subTest(case=case), self.assertRaisesRegex(er.UnsafeXmlEntityError, "ATTLIST"):
                er._svg_has_text(_ExactSplit(lead + dtd_a + dtd_b, [len(lead), len(dtd_a)]))

        u16_pre = ("<!--" + "a" * 35000 + "--><!DOCTYPE svg [").encode("utf-16")
        u16_post = ('<!ENTITY x "' + "A" * 4000 + '"><!ATTLIST g a CDATA "' + "&x;" * 20 + '">]><svg/>').encode("utf-16-le")
        with self.assertRaisesRegex(er.UnsafeXmlEntityError, "ATTLIST"):
            er._svg_has_text(_ExactSplit(u16_pre + u16_post, [first, len(u16_pre) - first - 1]))

        harmless_cdata = lead + b'<!DOCTYPE svg [<!ENTITY x "' + b"A" * 100 + b'">]><svg><![CDATA[<!ATTLIST g a CDATA "&x;">]]></svg>'
        harmless_comment = lead + b'<!DOCTYPE svg [<!ENTITY x "' + b"A" * 100 + b'"><!-- <!ATTLIST g a CDATA "&x;"> -->]><svg><g d="&x;"/></svg>'
        self.assertFalse(er._svg_has_text(io.BytesIO(harmless_cdata)))
        self.assertFalse(er._svg_has_text(io.BytesIO(harmless_comment)))

    def test_attlist_reference_with_a_long_name_is_found_across_reads(self):
        class _TwoReads(io.BytesIO):
            def read(self, size=-1):
                return super().read(size if self.tell() else split)

        # At 4,093 bytes a name can still grow: its value may hold 4,096.
        for length in (11, 4093):
            name = "n" * length
            head = f'<!DOCTYPE svg [<!ENTITY {name} "{"A" * 4096}"><!ATTLIST g a CDATA "'.encode()
            svg = head + f'&{name};">]><svg/>'.encode()
            for kept in (1, length // 2, length + 1):
                split = len(head) + kept
                with (self.subTest(length=length, kept=kept),
                      self.assertRaisesRegex(er.UnsafeXmlEntityError, "ATTLIST")):
                    er._svg_has_text(_TwoReads(svg))

    def test_attlist_reference_scan_keeps_memory_bounded_and_spans_its_slices(self):
        size = 4 * 1024 * 1024
        names = "".join(f"&n{i:06x};" for i in range(size // 9))
        lead = "<!--" + "a" * er.EPUB_XML_DECL_MAX_BYTES + "-->"
        # An external DTD makes Expat skip the undeclared names instead of failing.
        svg = f'{lead}<!DOCTYPE svg SYSTEM "x.dtd" [<!ATTLIST g a CDATA "{names}">]><svg/>'.encode()
        page = self._page('<!DOCTYPE html [<!ENTITY x "abc">]>', "<p>🎶" + "a" * size + "</p>").encode()
        for case, scan, limit in (
            ("distinct names", lambda: er._svg_has_text(io.BytesIO(svg)), 40),
            ("one wide character", lambda: norn_epub_xml_safety._get_attlist_entity_refs(
                page, page.index(b"[") + 1), 1),
        ):
            with self.subTest(case=case):
                tracemalloc.start()
                try:
                    self.assertFalse(scan())
                    self.assertLess(tracemalloc.get_traced_memory()[1], limit * 1024 * 1024)
                finally:
                    tracemalloc.stop()
        # The reference sits across the end of the scan's first slice.
        for shift in range(5):
            filler = "c" * (er.EPUB_XML_DECL_MAX_BYTES - len('<!----><!ATTLIST p a CDATA "') - shift)
            dtd = f'<!--{filler}--><!ATTLIST p a CDATA "&я;">]>'.encode()
            with self.subTest(shift=shift):
                self.assertEqual({"я".encode()}, norn_epub_xml_safety._get_attlist_entity_refs(dtd, 0))

    def test_mislabelled_utf8_chapter_preserves_non_ascii_text_and_literal_reference(self):
        raw = (
            '<?xml version="1.0" encoding="utf-16"?>'
            '<!DOCTYPE html [<!ENTITY x "expanded">]>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Café &x;</p></body></html>'
        ).encode()
        _, segments, full = er.get_xhtml_segments(_make_epub(chapter_bytes=raw), "OEBPS/ch1.xhtml")
        self.assertEqual(["Café &x;"], [s["text"] for s in segments])
        self.assertEqual("Café &x;", full)

    def test_unclosed_tokens_take_linear_time(self):
        cases = {
            "quote_22": '<!ATTLIST p ' + "a" * 22 + ' "]>',
            "quote_200": '<!ATTLIST p ' + "a" * 200 + ' "]>',
        }
        cases.update(
            {token: token * (48 * 1024 // len(token)) for token in ("<!--", "<?", "<!ATTLIST ")}
        )
        for name, tail in cases.items():
            with self.subTest(token=name):
                start = time.perf_counter()
                er._validate_xml_entities(
                    '<!DOCTYPE r [<!ENTITY a "x"><!ATTLIST p d CDATA "y">' + tail
                )
                self.assertLess(time.perf_counter() - start, 0.5)
        # Well-formed: an XML lesson whose apostrophes sit on both sides of a CDATA opener.
        lesson = self._page(
            "", "<p>don't</p><![CDATA[it's <!ENTITY a> <!ATTLIST " + "a" * 22 + ' " ]]>'
        )
        start = time.perf_counter()
        er.get_literal_xhtml_markup(lesson)
        self.assertLess(time.perf_counter() - start, 0.5)

    def test_defaults_inside_entities_empty_defaults_long_attnames_and_implied_cap(self):
        long_name = "a" * 4000
        carried = (
            f"<!DOCTYPE html [<!ENTITY e '{'<p/>' * 1000}'><!ATTLIST p d CDATA '{'A' * 30000}'>]>",
            "&e;" * 15,
        )
        empty = (
            "<!DOCTYPE html [<!ATTLIST p "
            + " ".join(f'a{i} CDATA ""' for i in range(1000))
            + ">]>",
            "<p/>" * 10000,
        )
        plain = (f"<!DOCTYPE html [<!ENTITY e '{'<p/>' * 1000}'>]>", "&e;" * 100)
        long_attr_val = (f'<!DOCTYPE html [<!ATTLIST p {long_name} CDATA "x">]>', "<p/>" * 1900)
        long_attr_empty = (f'<!DOCTYPE html [<!ATTLIST p {long_name} CDATA "">]>', "<p/>" * 1900)
        long_attr_stacked = (
            "<!DOCTYPE html [<!ATTLIST p "
            + " ".join(f'{long_name}_{i} CDATA ""' for i in range(18))
            + ">]>",
            "<p/>",
        )
        for name, (dtd, body) in {
            "carried": carried,
            "empty": empty,
            "plain": plain,
            "long_attr_val": long_attr_val,
            "long_attr_empty": long_attr_empty,
            "long_attr_stacked": long_attr_stacked,
        }.items():
            with self.subTest(case=name), self.assertRaises(er.UnsafeXmlEntityError):
                er._parse_safe_epub_xml(self._page(dtd, body).encode("utf-8"))

        # Single-attribute 80 MB bomb on 1 MB padded XML must fail fast before materialization.
        padded_single_attr = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE html [<!ENTITY m "{"A" * 4000}">]>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            f'<!-- {"p" * (1024 * 1024)} -->'
            f'<p title="{"&m;" * 20000}">hi</p></body></html>'
        ).encode("utf-8")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er._parse_safe_epub_xml(padded_single_attr, "OEBPS/padded_attr.xhtml")

        # #IMPLIED flood cap: 4096 accepted, 4097 rejected in both XML and SVG.
        ok_implied = (
            "<!DOCTYPE html [<!ATTLIST p "
            + " ".join(f"a{i} CDATA #IMPLIED" for i in range(4096))
            + ">]>"
        )
        self.assertIsNotNone(er._parse_safe_epub_xml(self._page(ok_implied, "").encode("utf-8")))
        too_many_implied = (
            "<!DOCTYPE html [<!ATTLIST p "
            + " ".join(f"a{i} CDATA #IMPLIED" for i in range(4097))
            + ">]>"
        )
        with self.assertRaisesRegex(er.UnsafeXmlEntityError, "too many attributes"):
            er._parse_safe_epub_xml(self._page(too_many_implied, "").encode("utf-8"))

        # Same SVG ATTLIST empty-default, long-attname, and #IMPLIED bounds.
        for svg_case, svg_bytes in (
            (
                "svg_empty_defaults",
                (
                    "<!DOCTYPE svg [<!ATTLIST g "
                    + " ".join(f'a{i} CDATA ""' for i in range(1000))
                    + '>]><svg xmlns="http://www.w3.org/2000/svg">'
                    + "<g/>" * 10000
                    + "</svg>"
                ).encode("utf-8"),
            ),
            (
                "svg_long_attname_val",
                (
                    f'<!DOCTYPE svg [<!ATTLIST g {long_name} CDATA "x">]>'
                    f'<svg xmlns="http://www.w3.org/2000/svg">{"<g/>" * 1900}</svg>'
                ).encode("utf-8"),
            ),
            (
                "svg_long_attname_empty",
                (
                    f'<!DOCTYPE svg [<!ATTLIST g {long_name} CDATA "">]>'
                    f'<svg xmlns="http://www.w3.org/2000/svg">{"<g/>" * 1900}</svg>'
                ).encode("utf-8"),
            ),
            (
                "svg_implied_4097",
                (
                    "<!DOCTYPE svg [<!ATTLIST g "
                    + " ".join(f"a{i} CDATA #IMPLIED" for i in range(4097))
                    + '>]><svg xmlns="http://www.w3.org/2000/svg"><g/></svg>'
                ).encode("utf-8"),
            ),
        ):
            with self.subTest(svg_case=svg_case), self.assertRaises(er.UnsafeXmlEntityError):
                er._svg_has_text(io.BytesIO(svg_bytes), resource=f"OEBPS/{svg_case}.svg")

    def test_mismatched_multibyte_and_unknown_declarations_checked_and_literal(self):
        bomb = self._page(f'<!DOCTYPE html [<!ENTITY a "{"A" * 4000}">]>', '<p title="&a;"/>' * 60)
        for codec in ("u16", "utf_32", "x-unknown", "utf-16-le", "utf-16-be", "utf_16", "utf-32", "utf-32-le"):
            with self.subTest(check="raw", codec=codec), self.assertRaises(er.UnsafeXmlEntityError):
                er._validate_raw_xml_entities(bomb.replace("utf-8", codec, 1).encode("utf-8"))

        # Mismatched multibyte declarations over 8-bit UTF-8 must keep benign entities literal
        # and reject ATTLIST / quadratic / billion-laughs bombs in get_xhtml_segments.
        decls = ['<!ENTITY lol "lol">'] + [
            f'<!ENTITY lol{i} "{("&" + ("lol" if i == 1 else f"lol{i - 1}") + ";") * 10}">'
            for i in range(1, 6)
        ]
        lol5_dtd = "<!DOCTYPE html [" + "".join(decls) + "]>"
        att_dtd = f'<!DOCTYPE html [<!ATTLIST p d CDATA "{"A" * 3500}">]>'
        quad_dtd = f'<!DOCTYPE html [<!ENTITY a "{"A" * 4000}">]>'
        for codec in ("utf-16", "UTF-16", "utf-16-le", "utf-16-be", "utf_16", "u16", "utf-32", "utf_32", "utf-32-le"):
            for media in ("application/xhtml+xml", "text/html"):
                benign = (
                    f'<?xml version="1.0" encoding="{codec}"?>'
                    '<!DOCTYPE html [<!ENTITY x "EXPANDED">]>'
                    '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>&x;</p></body></html>'
                ).encode("utf-8")
                with self.subTest(kind="literal", codec=codec, media=media):
                    _r, segments, full = er.get_xhtml_segments(
                        _make_epub(chapter_bytes=benign, chapter_media_type=media),
                        "OEBPS/ch1.xhtml",
                        media_type=media,
                    )
                    self.assertEqual(["&x;"], [s["text"] for s in segments])
                    self.assertEqual("&x;", full)
                for bomb_kind, dtd, body in (
                    ("attlist", att_dtd, "<p/>" * 500),
                    ("quad", quad_dtd, '<p title="&a;"/>' * 60),
                    ("lol5", lol5_dtd, "<p>&lol5;</p>"),
                ):
                    raw_bomb = (
                        f'<?xml version="1.0" encoding="{codec}"?>{dtd}'
                        f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{body}</body></html>'
                    ).encode("utf-8")
                    with self.subTest(kind=bomb_kind, codec=codec, media=media):
                        with self.assertRaises(er.UnsafeXmlEntityError):
                            er.get_xhtml_segments(
                                _make_epub(chapter_bytes=raw_bomb, chapter_media_type=media),
                                "OEBPS/ch1.xhtml",
                                media_type=media,
                            )

        # Opus L1 & N2: mislabelled UTF-16 UTF-8 XHTML chapter with nbsp exports cleanly,
        # while invalid UTF-8 with an entity keeps the unreadable-encoding refusal message.
        utf16_nbsp = (
            '<?xml version="1.0" encoding="utf-16"?>'
            '<!DOCTYPE html [<!ENTITY nbsp "&#160;">]>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title></head>'
            '<body><p>Hello world.</p></body></html>'
        ).encode("utf-8")
        built_utf16 = self._build(_make_epub(chapter_bytes=utf16_nbsp))
        er.validate_epub_readaloud(built_utf16)
        for bad_label in ("utf-16", "bogus-codec"):
            bad_utf8 = (
                f'<?xml version="1.0" encoding="{bad_label}"?>'
                '<!DOCTYPE html [<!ENTITY nbsp "&#160;">]>'
                '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>'
            ).encode("ascii") + b"\x80</p></body></html>"
            with self.subTest(unreadable=bad_label):
                with self.assertRaisesRegex(ValueError, "unreadable encoding"):
                    er.get_xhtml_segments(_make_epub(chapter_bytes=bad_utf8), "OEBPS/ch1.xhtml")

    def test_checked_package_matches_parsed_package_including_nested_rootfile_and_zstd(self):
        opf_bomb = (
            '<!DOCTYPE package [<!ENTITY a "' + "A" * 4000 + '">]>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:identifier id="uid">urn:uuid:1</dc:identifier>'
            '<dc:title>' + "&a;" * 1900 + "</dc:title><dc:language>en</dc:language>"
            "</metadata><manifest/><spine/></package>"
        ).encode("utf-8")
        containers = {
            "nested_wrapper": (
                b'<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><x>'
                b'<rootfile full-path="OEBPS/content.opf"/></x></container>'
            ),
            "foreign_root": (
                b'<root xmlns="urn:other">'
                b'<rootfile xmlns="urn:oasis:names:tc:opendocument:xmlns:container" '
                b'full-path="OEBPS/content.opf"/></root>'
            ),
        }
        for label, container in containers.items():
            epub = _make_epub(opf_bytes=opf_bomb, container_bytes=container)
            with self.subTest(container=label):
                with self.assertRaises(er.UnsafeXmlEntityError):
                    er.get_epub_language_from_path(io.BytesIO(epub))
                with self.assertRaises(er.UnsafeXmlEntityError):
                    er.get_spine_documents(epub)

        # Opus F8: validate_epub_readaloud must also run package entity validation on OPF.
        built = self._build(_make_epub())
        with zipfile.ZipFile(io.BytesIO(built)) as zf:
            entries = [
                (i.filename, opf_bomb if i.filename == "OEBPS/content.opf" else zf.read(i.filename), i.compress_type, 0)
                for i in zf.infolist()
            ]
        with self.assertRaises(er.UnsafeXmlEntityError):
            er.validate_epub_readaloud(_make_zip(entries))

        # Native Python 3.14+: corrupt ZIP_ZSTANDARD OPF via nested container must not leak ZstdError.
        zstd_type = getattr(zipfile, "ZIP_ZSTANDARD", None)
        if zstd_type is not None:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("META-INF/container.xml", containers["nested_wrapper"], compress_type=zipfile.ZIP_STORED)
                zf.writestr("OEBPS/content.opf", b"<package/>" * 80, compress_type=zstd_type)
            raw_zstd_zip = buf.getvalue()
            with zipfile.ZipFile(io.BytesIO(raw_zstd_zip)) as zf:
                opf_info = zf.getinfo("OEBPS/content.opf")
                opf_data_offset = opf_info.header_offset + 30 + len(opf_info.filename.encode("utf-8"))
            corrupt = bytearray(raw_zstd_zip)
            corrupt[opf_data_offset] ^= 0xFF
            corrupt_bytes = bytes(corrupt)
            with self.assertRaisesRegex(ValueError, "malformed"):
                er.get_epub_language_from_path(io.BytesIO(corrupt_bytes))
            with self.assertRaises(er.EpubCorruptStreamError):
                er.get_spine_documents(corrupt_bytes)

    def test_svg_non_ascii_entities_chunk_splits_code43_and_text_parity(self):
        def has_text(dtd, body, *, encoding="utf-8"):
            decl = f'<?xml version="1.0" encoding="{encoding}"?>'
            return er._svg_has_text(
                io.BytesIO(f'{decl}<!DOCTYPE svg {dtd}><svg xmlns="http://www.w3.org/2000/svg">{body}</svg>'.encode(encoding))
            )

        for name in ("é", "à", "章"):
            with self.subTest(name=name), self.assertRaises(er.UnsafeXmlEntityError):
                has_text(f'[<!ENTITY {name} "{"A" * 4000}">]', f'<g d="&{name};"/>' * 40)

        # Single-byte cp1251 Cyrillic entity name must also be caught.
        with self.assertRaises(er.UnsafeXmlEntityError):
            has_text(f'[<!ENTITY а "{"A" * 4000}">]', '<g d="&а;"/>' * 40, encoding="cp1251")

        # 2.1 MB padded UTF-8 SVG with non-ASCII entity name (spans chunks & tests mid-char split).
        pad = "<!-- " + ("p" * (65536 - 10)) + " -->"
        refs_u8 = '<g d="&章;"/>' * 40
        padded_utf8_svg = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE svg [<!ENTITY 章 "{"A" * 4000}">]>'
            f'<svg xmlns="http://www.w3.org/2000/svg">{pad * 33}'
            f'{refs_u8}</svg>'
        ).encode("utf-8")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er._svg_has_text(io.BytesIO(padded_utf8_svg), resource="OEBPS/padded_u8.svg")

        # Expat amplification breach (code 43) translates to UnsafeXmlEntityError and fails build closed.
        class _AmpParser:
            def Parse(self, _data, _is_final=False):
                err = er.expat.ExpatError("limit on input amplification factor (from DTD and entities) breached")
                err.code = er._EXPAT_AMPLIFICATION_ERROR
                err.lineno = 1
                err.offset = 1
                raise err

        with patch.object(er.expat, "ParserCreate", return_value=_AmpParser()):
            with self.assertRaises(er.UnsafeXmlEntityError):
                er._svg_has_text(io.BytesIO(b'<svg xmlns="http://www.w3.org/2000/svg"/>'), resource="OEBPS/amp.svg")

        svg_amp_epub = _make_epub(
            extra_manifest='<item id="s1" href="amp.svg" media-type="image/svg+xml"/>',
            extra_spine='<itemref idref="s1"/>',
            extra_entries=[("OEBPS/amp.svg", b'<svg xmlns="http://www.w3.org/2000/svg"/>', zipfile.ZIP_DEFLATED, 0)],
        )
        orig_parser_create = er.expat.ParserCreate

        def _amp_on_svg(*args, **kwargs):
            if kwargs.get("namespace_separator") == "}":
                return _AmpParser()
            return orig_parser_create(*args, **kwargs)

        with patch.object(er.expat, "ParserCreate", side_effect=_amp_on_svg):
            with self.assertRaises(er.UnsafeXmlEntityError):
                self._build(svg_amp_epub)

        # Text parity: whitespace-only entity -> False, predefined &amp; -> True, undeclared -> ParseError.
        self.assertFalse(has_text('[<!ENTITY sp " ">]', "<text>&sp;</text>"))
        self.assertTrue(has_text("", "<text>&amp;</text>"))
        with self.assertRaises(er.ET.ParseError):
            has_text('PUBLIC "-//W3C//DTD SVG 1.1//EN" "svg11.dtd"', "<text>&nbsp;</text>")

    def test_valid_books_with_252_html4_entities_and_blank_stored_files_export(self):
        names = "<!DOCTYPE html [" + "".join(f'<!ENTITY e{i} "&#{160 + i};">' for i in range(252)) + "]>"
        self._build(_make_epub(chapter_bytes=self._page(names, "").encode("utf-8")))
        blank = b"\0" * (3 << 20)
        built = self._build(
            _make_epub(
                extra_manifest='<item id="b" href="b.bin" media-type="application/octet-stream"/>',
                extra_entries=[("OEBPS/b.bin", blank, zipfile.ZIP_STORED, 0)],
            )
        )
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            self.assertEqual(blank, archive.read("OEBPS/b.bin"))

    def test_ratio_boundary_open_fd_size_bound_and_normalized_svg_media_type(self):
        # Opus F8: exact 1000:1 passes (> not >=), 1001:1 fails across entry, read, and stream.
        exact_1000 = zipfile.ZipInfo("OEBPS/exact.bin")
        exact_1000.file_size = 10000
        exact_1000.compress_size = 10
        er._validate_zip_member_entry(exact_1000, max_ratio=1000)

        over_1000 = zipfile.ZipInfo("OEBPS/over.bin")
        over_1000.file_size = 10001
        over_1000.compress_size = 10
        with self.assertRaisesRegex(ValueError, "expansion ratio"):
            er._validate_zip_member_entry(over_1000, max_ratio=1000)

        # Stored 20-byte member has exact ratio 1:1 (20/20): max_ratio=1 passes, max_ratio=0.99 fails.
        stored_zip = _make_zip([("OEBPS/r.bin", b"A" * 20, zipfile.ZIP_STORED, 0)])
        with zipfile.ZipFile(io.BytesIO(stored_zip)) as src:
            with patch_family((norn_epub_xml_safety, norn_readaloud_markup, er), "EPUB_MAX_EXPANSION_RATIO", 1):
                self.assertEqual(b"A" * 20, er._read_archive_member_bounded(src, "OEBPS/r.bin", 100))
                with zipfile.ZipFile(io.BytesIO(), "w", zipfile.ZIP_DEFLATED) as dst:
                    self.assertEqual(20, er._stream_retained_member(src, dst, "OEBPS/r.bin", max_ratio=1))
            with patch_family((norn_epub_xml_safety, norn_readaloud_markup, er), "EPUB_MAX_EXPANSION_RATIO", 0.99):
                with self.assertRaisesRegex(ValueError, "expansion ratio"):
                    er._read_archive_member_bounded(src, "OEBPS/r.bin", 100)
            with zipfile.ZipFile(io.BytesIO(), "w", zipfile.ZIP_DEFLATED) as dst:
                with self.assertRaisesRegex(ValueError, "expansion ratio"):
                    er._stream_retained_member(src, dst, "OEBPS/r.bin", max_ratio=0.99)

        # Neon Low 1 (N12): open regular file descriptor exceeding MAX_RETAINED_EPUB_BYTES fails closed.
        with tempfile.TemporaryFile() as fh:
            fh.write(_make_epub())
            fh.seek(0)
            with patch.object(talhand_bounded_io, "MAX_RETAINED_EPUB_BYTES", 64):
                with self.assertRaisesRegex(ValueError, "regular-file size bound"):
                    er.get_epub_language_from_path(fh)

        # Neon Low 1 (N13): mixed-case / parameterized SVG media type still hits streaming SVG probe.
        svg_with_text = b'<svg xmlns="http://www.w3.org/2000/svg"><text>Label</text></svg>'
        svg_no_text = b'<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10"/></svg>'
        epub_svg_text = _make_epub(
            extra_manifest='<item id="s1" href="pic.svg" media-type="IMAGE/SVG+XML; charset=utf-8"/>',
            extra_spine='<itemref idref="s1"/>',
            extra_entries=[("OEBPS/pic.svg", svg_with_text, zipfile.ZIP_DEFLATED, 0)],
        )
        with self.assertRaisesRegex(ValueError, "SVG spine documents with text"):
            self._build(epub_svg_text)

        epub_svg_clean = _make_epub(
            extra_manifest='<item id="s1" href="pic.svg" media-type="IMAGE/SVG+XML; charset=utf-8"/>',
            extra_spine='<itemref idref="s1"/>',
            extra_entries=[("OEBPS/pic.svg", svg_no_text, zipfile.ZIP_DEFLATED, 0)],
        )
        built_clean = self._build(epub_svg_clean)
        er.validate_epub_readaloud(built_clean)

    def test_utf8_recovery_sigil_opf_svg_entity_markup_and_attribute_density_guards(self):
        # High 1: Latin-1 / cp1252 UTF-8 recovery must not bypass DTD entity or ATTLIST checks.
        for enc in ("iso-8859-1", "cp1252"):
            att_doc = (
                f'<?xml version="1.0" encoding="{enc}"?>'
                f'<!DOCTYPE html [<!ATTLIST p d CDATA "{"A" * 30000}">]>'
                f'<html xmlns="http://www.w3.org/1999/xhtml"><body><é/>{"<p/>" * 500}<p>Hi</p></body></html>'
            ).encode("utf-8")
            for media in ("application/xhtml+xml", "text/html"):
                with self.subTest(case="utf8_recovery_attlist", enc=enc, media=media):
                    with self.assertRaises(er.UnsafeXmlEntityError):
                        er.get_xhtml_segments(
                            _make_epub(chapter_bytes=att_doc, chapter_media_type=media),
                            "OEBPS/ch1.xhtml",
                            media_type=media,
                        )

        decls = ['<!ENTITY lol "lol">'] + [
            f'<!ENTITY lol{i} "{("&" + ("lol" if i == 1 else f"lol{i - 1}") + ";") * 10}">'
            for i in range(1, 6)
        ]
        built = self._build(_make_epub())
        with zipfile.ZipFile(io.BytesIO(built)) as zf:
            base_entries = [(i.filename, zf.read(i.filename), i.compress_type, 0) for i in zf.infolist()]
        doctype_e_xhtml = (
            '<?xml version="1.0" encoding="iso-8859-1"?>'
            f'<!DOCTYPE é [{"".join(decls)}]>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title></head>'
            '<body><p id="p1" title="&lol5;">Hello world.</p></body></html>'
        ).encode("utf-8")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er.validate_epub_readaloud(
                _make_zip([
                    (n, doctype_e_xhtml if n == "OEBPS/ch1.xhtml" else d, c, m)
                    for n, d, c, m in base_entries
                ])
            )
        smil_entries = []
        for n, d, c, m in base_entries:
            if n.endswith(".smil"):
                body = d.decode("utf-8")
                if body.startswith("<?xml"):
                    body = body[body.find("?>") + 2:]
                d = (
                    '<?xml version="1.0" encoding="iso-8859-1"?>'
                    f'<!DOCTYPE é [{"".join(decls)}]>'
                    + body.replace("<body", '<body data-x="&lol5;"', 1)
                ).encode("utf-8")
            smil_entries.append((n, d, c, m))
        with self.assertRaises(er.UnsafeXmlEntityError):
            er.validate_epub_readaloud(_make_zip(smil_entries))

        # High 2: Sigil-repaired content.opf must be validated after stripping refines">"#pub-i",
        # including when the Sigil token splits <!ENTITY itself.
        sigil_lol_opf = (
            '<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE package [ refines">"#pub-i" {"".join(decls)}]>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:identifier id="uid">urn:uuid:12345678-1234-1234-1234-123456789012</dc:identifier>'
            '<dc:title>&lol5;</dc:title><dc:language>en</dc:language>'
            '<meta property="dcterms:modified">2026-01-01T00:00:00Z</meta>'
            '</metadata><manifest><item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/></manifest>'
            '<spine><itemref idref="ch1"/></spine></package>'
        ).encode("utf-8")
        sigil_epub = _make_epub(opf_bytes=sigil_lol_opf)
        with self.assertRaises(er.UnsafeXmlEntityError):
            er.get_spine_documents(sigil_epub)
        with self.assertRaises(er.UnsafeXmlEntityError):
            er.get_epub_language_from_path(io.BytesIO(sigil_epub))
        sigil_split_token_opf = (
            '<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE package [<!ENT refines">"#pub-i"ITY a "{"A" * 4000}">]>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            f'<dc:identifier id="uid">urn:uuid:1</dc:identifier>'
            f'<dc:title>{"&a;" * 1900}</dc:title><dc:language>en</dc:language>'
            '</metadata><manifest/><spine/></package>'
        ).encode("utf-8")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er.get_spine_documents(_make_epub(opf_bytes=sigil_split_token_opf))
        sigil_att_opf = (
            '<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE package [<!ATTLIST x d CDATA "{"A" * 30000}">]>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<meta refines">"#pub-i" property="p">v</meta>'
            '<dc:identifier id="uid">urn:uuid:1</dc:identifier>'
            f'<dc:title>T</dc:title><dc:language>en</dc:language>{"<x/>" * 500}'
            '</metadata><manifest/><spine/></package>'
        ).encode("utf-8")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er.get_spine_documents(_make_epub(opf_bytes=sigil_att_opf))

        # Medium 1: _svg_has_text preserves ET.XMLParser semantics for entities holding markup,
        # while still blocking elements-inside-entities + ATTLIST and text-entity bombs.
        svg_ent_text = (
            b'<?xml version="1.0" encoding="utf-8"?>'
            b'<!DOCTYPE svg [<!ENTITY lbl "<text>Hello</text>">]>'
            b'<svg xmlns="http://www.w3.org/2000/svg">&lbl;</svg>'
        )
        self.assertTrue(er._svg_has_text(io.BytesIO(svg_ent_text), resource="OEBPS/ent_text.svg"))
        svg_ent_comment = (
            b'<?xml version="1.0" encoding="utf-8"?>'
            b'<!DOCTYPE svg [<!ENTITY c "<!-- note -->">]>'
            b'<svg xmlns="http://www.w3.org/2000/svg"><text>&c;</text></svg>'
        )
        self.assertFalse(er._svg_has_text(io.BytesIO(svg_ent_comment), resource="OEBPS/ent_comment.svg"))
        svg_carried = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f"<!DOCTYPE svg [<!ENTITY e '{'<g/>' * 1000}'><!ATTLIST g d CDATA '{'A' * 30000}'>]>"
            '<svg xmlns="http://www.w3.org/2000/svg">&e;</svg>'
        ).encode("utf-8")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er._svg_has_text(io.BytesIO(svg_carried), resource="OEBPS/carried.svg")
        svg_text_quad = (
            f'<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE svg [<!ENTITY a "{"A" * 4000}">]>'
            f'<svg xmlns="http://www.w3.org/2000/svg"><text>{"&a;" * 40}</text></svg>'
        ).encode("utf-8")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er._svg_has_text(io.BytesIO(svg_text_quad), resource="OEBPS/text_quad.svg")

        # Medium 2: _get_attribute_limit bounds empty-default amplification on large padded docs.
        att_decl = " ".join(f'a{i:015d} CDATA ""' for i in range(4096))
        pad = "<!-- " + ("x" * (2 * 1024 * 1024 - 160000)) + " -->"
        padded_empty = (
            '<?xml version="1.0" encoding="utf-8"?>'
            f'<!DOCTYPE html [<!ATTLIST p {att_decl}>]>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{pad}{"<p/>" * 495}</body></html>'
        ).encode("utf-8")
        with self.assertRaises(er.UnsafeXmlEntityError):
            er._parse_safe_epub_xml(padded_empty, "OEBPS/padded_empty.xhtml")

        # Low 1 (R01): ATTLIST scanner stops at internal subset close `]` (body CDATA must not trigger).
        body_cdata_attlist = self._page(
            '<!DOCTYPE html [<!ENTITY greet "Hello from DTD">]>',
            '<![CDATA[<!ATTLIST p d CDATA "&greet;">]]>',
        ).encode("utf-8")
        self.assertIsNotNone(er._parse_safe_epub_xml(body_cdata_attlist, "OEBPS/cdata_att.xhtml"))



class NamespaceExpansionAndDepthTests(unittest.TestCase):
    """Long namespace URIs (#4192) and deep markup beside a repaired list (#4238)."""

    LONG = "u" * 1001
    PAGE = (
        '<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>T</title></head><body>%s</body></html>'
    )

    def test_svg_probe_refuses_namespace_expansion(self):
        lead = f"<!--{' ' * 70 * 1024}-->"
        names = "".join(f"<n{i}/>" for i in range(4200))
        attributes = " ".join(f'p:n{i}=""' for i in range(4200))
        cases = {
            "tag": f'<svg xmlns="{self.LONG}"/>',
            "attribute": f'<svg xmlns:p="{self.LONG}" p:a=""/>',
            "after the first read": f'<svg>{lead}<g xmlns="{self.LONG}"/></svg>',
            "total of tags": f'<svg xmlns="{"u" * 1000}">{lead}{names}</svg>',
            "total of attributes": f'<svg>{lead}<g xmlns:p="{"u" * 1000}" {attributes}/></svg>',
        }
        for case, svg in cases.items():
            for encoding in ("utf-8", "utf-16"):
                with self.subTest(case=case, encoding=encoding), self.assertRaisesRegex(
                        ValueError, "namespace names.*'pic.svg'"):
                    er._svg_has_text(io.BytesIO(svg.encode(encoding)), resource="pic.svg")
        # The byte order mark wins over the declaration for both parsers.
        marked = '<?xml version="1.0" encoding="windows-1252"?><svg><é/><g xmlns="%s"/><text>A</text></svg>'
        self.assertTrue(er._svg_has_text(io.BytesIO((marked % "u").encode("utf-8-sig"))))
        with self.assertRaisesRegex(ValueError, "namespace names"):
            er._svg_has_text(io.BytesIO((marked % self.LONG).encode("utf-8-sig")))
        # Normal prefixes and a URI at the limit still work, and text is still found.
        for uri in ("http://www.w3.org/2000/svg", "u" * 1000):
            for body, found in (("<s:text>A</s:text>", True), ("<s:g/>", False),
                                ('<s:g xmlns:x="http://www.w3.org/1999/xlink" x:href="#text"/>', False)):
                svg = f'<s:svg xmlns:s="{uri}">{lead}{body}</s:svg>'.encode()
                with self.subTest(uri=uri[:8], body=body):
                    self.assertIs(found, er._svg_has_text(io.BytesIO(svg)))

    def test_svg_names_never_reach_the_parser_that_expands_them(self):
        # Each name would need 40 KB, so one tag of this 56 KB file needed 40 MB.
        attributes = " ".join(f'p:n{i:x}=""' for i in range(1000))
        svg = f'<svg xmlns:p="{"u" * 40_000}" {attributes}/>'.encode()
        self.assertLess(len(svg), er.EPUB_XML_DECL_MAX_BYTES)
        tracemalloc.start()
        self.addCleanup(tracemalloc.stop)
        with self.assertRaisesRegex(ValueError, "namespace names"):
            er._svg_has_text(io.BytesIO(svg))
        self.assertLess(tracemalloc.get_traced_memory()[1], 4 * 1024 * 1024)

    def test_svg_dtd_limits_hold_in_the_first_parser(self):
        lead = f"<!--{' ' * 70 * 1024}-->"
        long_default = 'c CDATA "%s"' % ("A" * 20_000)
        empty_defaults = " ".join(f'a{i} CDATA ""' for i in range(2000))
        refused = {
            "prefixed element": f'<!DOCTYPE svg [<!ATTLIST p:b {long_default}>]><svg xmlns:p="u">{lead}{"<p:b/>" * 5}</svg>',
            "declared and used in one read": f'{lead}<!DOCTYPE svg [<!ATTLIST b {long_default}>]><svg>{"<b/>" * 5}</svg>',
            "entity and default in one read": (
                f'{lead}<!DOCTYPE svg [<!ENTITY e "sixteen letters!"><!ATTLIST b c CDATA "{"A" * 60}">]>'
                f'<svg>{"<b/>" * 1500}</svg>'),
            "attribute count": f'<!DOCTYPE svg [<!ATTLIST b {empty_defaults}>]><svg>{lead}{"<b/>" * 12}</svg>',
        }
        for case, svg in refused.items():
            with self.subTest(case=case), self.assertRaises(er.UnsafeXmlEntityError):
                er._svg_has_text(io.BytesIO(svg.encode()))
        # Each element has 2,000 defaults, and a file of this size may have about 21,000.
        accepted = refused["attribute count"].replace("<b/>", "", 4)
        self.assertFalse(er._svg_has_text(io.BytesIO(accepted.encode())))

    def test_import_and_export_refuse_namespace_expansion(self):
        from tests.test_epub_structure import _load_fuzz_common
        from routers.script import extract_epub_text
        fuzz_common = _load_fuzz_common()
        package = (
            f'<package xmlns="http://www.idpf.org/2007/opf" xmlns:p="{self.LONG}" version="3.0">'
            '<metadata/><manifest><item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest>'
            '<spine><itemref idref="ch1"/></spine></package>'
        ).encode()
        container = (
            f'<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" xmlns:p="{self.LONG}"><rootfiles>'
            '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
            '</rootfiles></container>'
        ).encode()
        chapter = (self.PAGE % f'<p id="p1" xmlns:p="{self.LONG}">Hello world.</p>').encode()
        for name, epub in (("OEBPS/content.opf", _make_epub(opf_bytes=package)),
                           ("META-INF/container.xml", _make_epub(container_bytes=container))):
            with self.subTest(member=name):
                with self.assertRaisesRegex(ValueError, f"namespace names.*{name}"):
                    try:
                        extract_epub_text("book.epub", archive_bytes=epub)
                    except ValueError as error:
                        self.assertTrue(fuzz_common.is_expected_epub_extract_value_error(error))
                        raise
                with self.assertRaisesRegex(ValueError, "namespace names"):
                    ParserOutputLimitTests._build(epub)
        with self.assertRaisesRegex(ValueError, "namespace names.*OEBPS/ch1.xhtml"):
            ParserOutputLimitTests._build(_make_epub(chapter_bytes=chapter))

    def test_export_writes_a_contents_page_beside_deep_markup(self):
        deep = "<h2>" * 2000 + "Edition" + "</h2>" * 2000
        ncx = (b'<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap><navPoint id="a"><navLabel>'
               b'<text>One</text></navLabel><content src="ch1.xhtml"/></navPoint></navMap></ncx>')
        cases = {
            "link repair": ('<?xml version="1.0" encoding="UTF-8"?>', '<ol><li><h2><a href="ch1.xhtml">One</a></h2></li></ol>', {}),
            "list from the NCX": ("<?xml version='1.0' encoding='utf-8'?>", "<ol></ol>", {
                "extra_manifest": '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
                "extra_entries": [("OEBPS/toc.ncx", ncx, zipfile.ZIP_DEFLATED, 0)]}),
        }
        for case, (declaration, contents, options) in cases.items():
            with self.subTest(case=case):
                page = self.PAGE % f'{deep}<nav epub:type="toc">{contents}</nav>'
                built = ParserOutputLimitTests._build(_make_epub(nav_bytes=page.encode(), **options))
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    written = archive.read("OEBPS/nav.xhtml").decode()
                self.assertTrue(written.startswith(declaration + "\n<!DOCTYPE html>\n<html "), written[:90])
                self.assertEqual(2000, written.count("<h2>"))
                self.assertRegex(written, r'<nav epub:type="toc"><ol>\s*<li>\s*<a href="ch1.xhtml">One</a>')

    def test_serialized_xml_is_what_elementtree_writes(self):
        html = "http://www.w3.org/1999/xhtml"
        pages = {
            "empty": "<r/>",
            "text": "<r>a &amp; &lt;b&gt; \"c\" 'd'</r>",
            "blank text": "<r> <b/>\n<c></c> tail </r>",
            "attributes": '<r b="1" a="&quot;&amp;&lt;&gt;&#10;&#13;&#9;\'é" />',
            "default namespace": f'<r xmlns="{html}"><b c="1">x</b>y<i/>z</r>',
            "several namespaces": f'<p:r xmlns:p="u:2" xmlns:q="u:1" q:a="1" xml:lang="en"><q:b/><c xmlns="{html}"/></p:r>',
            "escaped namespace": '<r xmlns="u?a=1&amp;b=&quot;2&quot;"><b/></r>',
            "siblings": "<r><a><b>1</b>2<b>3</b>4</a>5<a>6</a>7</r>",
        }
        for case, page in pages.items():
            root = er.ET.fromstring(page)
            root.tail = "after"
            with self.subTest(case=case):
                self.assertEqual(er.ET.tostring(root, encoding="unicode"),
                                 norn_readaloud_navigation.get_serialized_xml(root))
        # A repair can leave an empty string where the parser leaves None.
        root = er.ET.fromstring("<r><b/></r>")
        root.text = root[0].text = root[0].tail = ""
        self.assertEqual("<r><b /></r>", norn_readaloud_navigation.get_serialized_xml(root))
        # Comments, processing instructions, QName tags/attrs, and None-tag fragments match ET.tostring.
        rich = er.ET.Element(f"{{{html}}}html")
        body = er.ET.SubElement(rich, f"{{{html}}}body")
        comment = er.ET.Comment(" note & <tag> ")
        comment.tail = "after & <"
        body.append(comment)
        pi = er.ET.ProcessingInstruction("target", "data")
        pi.tail = "after-pi"
        body.append(pi)
        qnode = er.ET.SubElement(
            body, er.ET.QName(html, "span"), {er.ET.QName("urn:a", "k"): er.ET.QName("urn:a", "v")}
        )
        qnode.text = "q"
        frag = er.ET.Element(None)
        frag.text = "lead"
        frag.tail = "end"
        er.ET.SubElement(frag, "i").text = "mid"
        body.append(frag)
        self.assertEqual(er.ET.tostring(rich, encoding="unicode"),
                         norn_readaloud_navigation.get_serialized_xml(rich))

    def test_export_writes_deep_ncx_opf_and_container_without_recursion_error(self):
        # 500 nested NCX navPoints produce >1,000 nested <li><ol> elements in the generated nav.
        depth = 500
        open_np = "".join(
            f'<navPoint id="p{i}"><navLabel><text>L{i}</text></navLabel><content src="ch1.xhtml"/>'
            for i in range(depth)
        )
        ncx = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap>'
            + open_np + "</navPoint>" * depth + "</navMap></ncx>"
        ).encode("utf-8")
        opf2 = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="uid">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:title>T</dc:title><dc:language>en</dc:language><dc:identifier id="uid">id</dc:identifier>'
            "</metadata><manifest>"
            '<item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
            '</manifest><spine toc="ncx"><itemref idref="ch1"/></spine></package>'
        ).encode("utf-8")
        epub2_raw = _make_epub(
            opf_bytes=opf2,
            extra_entries=[("OEBPS/toc.ncx", ncx, zipfile.ZIP_DEFLATED, 0)],
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(epub2_raw)) as zin, zipfile.ZipFile(buf, "w") as zout:
            for info in zin.infolist():
                if info.filename != "OEBPS/nav.xhtml":
                    zout.writestr(info, zin.read(info.filename))
        built = ParserOutputLimitTests._build(buf.getvalue())
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            written_nav = archive.read("OEBPS/nav.xhtml").decode("utf-8")
        self.assertEqual(depth, written_nav.count("<li"))

        deep_opf = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:title>T</dc:title><dc:language>en</dc:language><dc:identifier id="uid">id</dc:identifier>'
            + "<x>" * 1500 + "hi" + "</x>" * 1500
            + "</metadata><manifest>"
            '<item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
            '</manifest><spine><itemref idref="ch1"/></spine></package>'
        ).encode("utf-8")
        deep_container = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
            "</rootfiles>" + "<x>" * 1500 + "</x>" * 1500 + "</container>"
        ).encode("utf-8")
        self.assertTrue(ParserOutputLimitTests._build(_make_epub(opf_bytes=deep_opf)))
        self.assertTrue(ParserOutputLimitTests._build(_make_epub(container_bytes=deep_container)))
        deep_html_opf = deep_opf.replace(b'media-type="application/xhtml+xml"/>', b'media-type="text/html"/>', 1)
        html_chapter = b"<!DOCTYPE html><html><head><title>T</title></head><body><p>Hello world.</p></body></html>"
        self.assertIsNotNone(er._get_xhtml_book(_make_epub(opf_bytes=deep_html_opf, chapter_bytes=html_chapter)))

    def test_export_of_the_deepest_markup_does_not_end_the_process(self):
        # copy.deepcopy(element) overflowed the C stack here. No test can catch
        # that, so each export runs in its own process.
        code = (
            "import sys\n"
            "from tests.test_epub_readaloud_dos_safety import NamespaceExpansionAndDepthTests as Tests\n"
            "print(*Tests.export_deepest_markup(sys.argv[1]))\n"
        )
        for case in ("package", "heading"):
            with self.subTest(case=case):
                child = subprocess.run(
                    [sys.executable, "-c", code, case], cwd=Path(__file__).parent.parent,
                    capture_output=True, text=True, timeout=300)
                self.assertEqual((0, "290000 False"), (child.returncode, child.stdout.strip()), child.stderr[-2000:])

    def test_copies_for_navigation_and_labels_leave_the_source_unchanged(self):
        package = ('<package xmlns="u" version="3.0"><metadata><x>a</x></metadata><manifest a="1"><item id="keep" />'
                   '<item id="drop" /></manifest>%s</package>')
        spine = '<spine toc="drop"><itemref idref="keep" /><itemref idref="drop" /></spine>'
        for case, kept in ((spine, spine.replace('<itemref idref="drop" />', "")), ("", "")):
            with self.subTest(spine=bool(case)):
                source = er.ET.fromstring(package % case)
                before = er.ET.tostring(source)
                expected = er.ET.fromstring((package % kept).replace('<item id="drop" />', ""))
                result = epub_package.get_package_without_nav(source, "{u}", {"drop"})
                written = er.ET.tostring(result)
                self.assertEqual(er.ET.tostring(expected), written)
                # Mutating attributes on the returned root, manifest, or spine must not mutate source.
                result.set("version", "2.0")
                result.find("{u}manifest").set("a", "2")
                if result.find("{u}spine") is not None:
                    result.find("{u}spine").attrib.pop("toc", None)
                self.assertEqual(before, er.ET.tostring(source))
        heading = er.ET.fromstring('<h1 id="h">A <em class="x">big <ruby>base<rt>reading</rt></ruby> day</em> out<b>side</b></h1>')
        before = er.ET.tostring(heading)
        self.assertEqual("A big base day outside", norn_epub_structure._get_visible_label_text(
            {"element": heading, "text": "unused"}, "application/xhtml+xml"))
        self.assertEqual(before, er.ET.tostring(heading))
        cloned_heading = norn_epub_xml_safety.copy_element_tree(heading)
        cloned_heading.set("id", "mutated")
        cloned_heading.find("em").set("class", "mutated")
        self.assertEqual(before, er.ET.tostring(heading))

    def test_written_package_and_container_keep_the_declaration_and_utf8_text(self):
        with zipfile.ZipFile(io.BytesIO(_make_epub())) as archive:
            package = archive.read("OEBPS/content.opf").replace(b"Synthetic Book", "Élan 本".encode())
            container = archive.read("META-INF/container.xml").replace(b"</rootfiles>", "</rootfiles><x>Élan 本</x>".encode())
        built = ParserOutputLimitTests._build(_make_epub(opf_bytes=package, container_bytes=container))
        html_book = er._get_xhtml_book(_make_epub(
            opf_bytes=package.replace(b'media-type="application/xhtml+xml"', b'media-type="text/html"', 1),
            chapter_bytes=b"<!DOCTYPE html><title>T</title><p>Hello world.</p>"))
        for case, book, name in (("export", built, "OEBPS/content.opf"), ("export", built, "META-INF/container.xml"),
                                 ("HTML book", html_book, "OEBPS/content.opf")):
            with self.subTest(case=case, name=name), zipfile.ZipFile(io.BytesIO(book)) as archive:
                written = archive.read(name).decode("utf-8")
                self.assertTrue(written.startswith("<?xml version='1.0' encoding='utf-8'?>\n<"), written[:90])
                self.assertIn(">Élan 本</", written)

    def test_serialized_fragment_escapes_text_and_keeps_the_order(self):
        root = er.ET.Element(None)
        root.text = "a & <"
        for tag in ("b", None, "i"):
            child = er.ET.SubElement(root, tag)
            child.text, child.tail = "x & y", "z & "
        self.assertEqual("a &amp; &lt;<b>x &amp; y</b>z &amp; x &amp; yz &amp; <i>x &amp; y</i>z &amp; ",
                         norn_readaloud_navigation.get_serialized_xml(root))
        self.assertEqual(er.ET.tostring(root, encoding="unicode"), norn_readaloud_navigation.get_serialized_xml(root))

    @classmethod
    def export_deepest_markup(cls, case):
        """Export nearly 2 MiB of nested elements. Return the depth written and if the NCX was kept."""
        deep = '<x xmlns="">' + "<x>" * 289_999 + "</x>" * 290_000
        options = {
            "extra_manifest": '<item id="ncx" href="t\\oc.ncx" media-type="application/x-dtbncx+xml"/>',
            "extra_entries": [("OEBPS/t\\oc.ncx", b"<ncx/>", zipfile.ZIP_DEFLATED, 0)],
        }
        if case == "package":
            with zipfile.ZipFile(io.BytesIO(_make_epub(**options))) as archive:
                package = archive.read("OEBPS/content.opf").decode()
            options["opf_bytes"] = package.replace("</metadata>", deep + "</metadata>").encode()
        elif case == "sentence_atom":
            deep200 = '<x xmlns="">' + "<x>" * 199_999 + "</x>" * 200_000
            page = (cls.PAGE % f"<p>Hello world.<script>{deep200}</script> Goodbye moon.</p>").encode()
            entries = [{
                "index": 0, "prepared_text": "Hello world. Goodbye moon.",
                "start_frame": 0, "end_frame": 48000, "sample_rate": 24000,
            }]
            tokens = [
                {"text": "Hello", "start_time": 0.0, "end_time": 0.4},
                {"text": "world", "start_time": 0.4, "end_time": 0.8},
                {"text": "Goodbye", "start_time": 1.0, "end_time": 1.4},
                {"text": "moon", "start_time": 1.4, "end_time": 1.8},
            ]
            built = er.build_epub_readaloud(
                retained_epub_bytes=_make_epub(chapter_bytes=page),
                audio_bytes=b"\xff\xfbx" * 16, audio_filename="audiobook.mp3",
                script_entries=entries, aligned_rows=[{"tokens": tokens}],
            )[0]
            with zipfile.ZipFile(io.BytesIO(built)) as archive:
                written = archive.read("OEBPS/ch1.xhtml")
                return written.count(b"<x"), False
        else:
            options["chapter_bytes"] = (
                cls.PAGE % f"<h1><ruby>Hello<rt>r</rt></ruby> world.<script>{deep}</script></h1>").encode()
        with zipfile.ZipFile(io.BytesIO(ParserOutputLimitTests._build(_make_epub(**options)))) as archive:
            written = archive.read("OEBPS/content.opf" if case == "package" else "OEBPS/ch1.xhtml")
            return written.count(b"<x"), any(name.endswith("oc.ncx") for name in archive.namelist())

    def test_sentence_alignment_handles_deep_excluded_atoms_without_recursion_or_crash(self):
        deep = '<x xmlns="">' + "<x>" * 1499 + "</x>" * 1500
        entries = [{
            "index": 0, "prepared_text": "Hello world. Goodbye moon.",
            "start_frame": 0, "end_frame": 48000, "sample_rate": 24000,
        }]
        tokens = [
            {"text": "Hello", "start_time": 0.0, "end_time": 0.4},
            {"text": "world", "start_time": 0.4, "end_time": 0.8},
            {"text": "Goodbye", "start_time": 1.0, "end_time": 1.4},
            {"text": "moon", "start_time": 1.4, "end_time": 1.8},
        ]
        for label, inner in (
            ("script", f"<p>Hello world.<script>{deep}</script> Goodbye moon.</p>"),
            ("style", f"<p>Hello world.<style>{deep}</style> Goodbye moon.</p>"),
            ("span_script", f"<p>Hello world.<span><script>{deep}</script></span> Goodbye moon.</p>"),
            ("span_hidden", f'<p>Hello world.<span><span hidden="">{deep}</span></span> Goodbye moon.</p>'),
        ):
            with self.subTest(case=label):
                built = er.build_epub_readaloud(
                    retained_epub_bytes=_make_epub(chapter_bytes=(self.PAGE % inner).encode()),
                    audio_bytes=b"\xff\xfbx" * 16, audio_filename="audiobook.mp3",
                    script_entries=entries, aligned_rows=[{"tokens": tokens}],
                )[0]
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    self.assertEqual(1500, archive.read("OEBPS/ch1.xhtml").count(b"<x"))
        # _clone_atom must clone iteratively without mutating the source element.
        source = er.ET.fromstring('<span id="dup"><b id="inner">x</b></span>')
        source.tail = "keep"
        before = er.ET.tostring(source)
        emitted = {"dup"}
        cloned = er._clone_atom(source, emitted)
        self.assertEqual(before, er.ET.tostring(source))
        self.assertIsNone(cloned.tail)
        self.assertNotIn("id", cloned.attrib)
        self.assertIn("inner", emitted)
        # 200,000-deep script atom stays under MAX_SENTENCE_CLONE_BYTES and must not crash _clone_atom.
        code = (
            "from tests.test_epub_readaloud_dos_safety import NamespaceExpansionAndDepthTests as Tests\n"
            "print(*Tests.export_deepest_markup('sentence_atom'))\n"
        )
        child = subprocess.run(
            [sys.executable, "-c", code], cwd=Path(__file__).parent.parent,
            capture_output=True, text=True, timeout=300)
        self.assertEqual((0, "200000 False"), (child.returncode, child.stdout.strip()), child.stderr[-2000:])

    def test_textless_check_reads_every_level(self):
        for page, textless in (
                ("<a/>", True), ("<a><b/><c><d/></c><e/></a>", True), ("<a>x<b/></a>", False), ("<a><b>x</b><c/></a>", False),
                ("<a><b/>x<c/></a>", False), ("<a><b/><c>x</c></a>", False), ("<a><b><c><d>x</d></c></b><e/></a>", False),
                ("<a><b/><c><d/>x</c></a>", False), ("<a>" * 3000 + "</a>" * 3000, True),
                ("<a>" * 3000 + "x" + "</a>" * 3000, False)):
            with self.subTest(page=page[:60], textless=textless):
                element = er.ET.fromstring(page)
                element.tail = "after"
                self.assertIs(textless, er._is_textless_element(element))

    def test_sentence_atom_is_charged_by_its_written_size(self):
        atom = '<script a="é &amp;">é' + "<b>" * 3000 + "x" + "</b>" * 3000 + "</script>"
        paragraph = er.ET.fromstring(f"<p>Hi{atom}</p>")
        span, used = norn_readaloud_markup._emit_sentence_span(
            paragraph, er._inline_events(paragraph), 0, 2, "s1", set())
        self.assertEqual(("Hi", [atom]),
                         (span.text, [norn_readaloud_navigation.get_serialized_xml(child) for child in span]))
        self.assertEqual((128 + len("s1")) + len("Hi") + (len(atom.encode()) + 128), used)


if __name__ == "__main__":
    unittest.main()
