"""Fail-first security and DoS regression tests for app/epub_readaloud.py (#4167).

Bare-Python CI safe: zero top-level hypothesis or third-party imports.
Synthetic inputs only.
"""
import io
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

import archive_utils
import epub_readaloud as er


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
        with patch.object(er, "MAX_EPUB_READALOUD_SVG_BYTES", 4096):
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
        with patch.object(er, "MAX_EPUB_READALOUD_CSS_BYTES", 64), \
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
            ("parameter", '<!ENTITY % p "x">'),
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
                os.symlink(real_path, sym_path)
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
        import readalong_export
        with patch.object(readalong_export, "MAX_RETAINED_EPUB_BYTES", 64):
            with self.assertRaisesRegex(ValueError, "size bound"):
                er.get_epub_language_from_path(io.BytesIO(valid_epub))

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


if __name__ == "__main__":
    unittest.main()
