"""Hypothesis property tests for app/epub_readaloud.py security invariants (#4167).

Kept in a separate module so test_epub_readaloud_dos_safety.py stays bare-Python CI safe.
Synthetic inputs only.
"""
from fractions import Fraction
import html
import io
import unittest
from unittest.mock import patch
import xml.parsers.expat as expat
import zipfile

from hypothesis import example, given, strategies as st

import epub_readaloud as er
import norn_epub_xml_safety
import norn_readaloud_markup
import norn_readaloud_navigation
from tests import hypothesis_profile as _hypothesis_profile
from tests.refactor_patch_helpers import patch_family
from tests.test_epub_readaloud_dos_safety import _make_epub, _shift_utf7_markup
from tests.test_property_alignment_dos import namespaced_xml

assert _hypothesis_profile.ACTIVE_SETTINGS is not None

_ENTITY_NAME = st.from_regex(r"[a-z][a-z0-9]{0,7}", fullmatch=True).filter(
    lambda name: name not in {"amp", "lt", "gt", "quot", "apos"}
)
_ENTITY_VALUE = st.from_regex(r"[A-Za-z0-9 ]{1,32}", fullmatch=True)


class EpubReadaloudSecurityProperties(unittest.TestCase):
    @given(
        letter=st.sampled_from(["A", "П", "é", "界", "🎶"]),
        name=st.sampled_from(["a", "й", "例"]),
        count=st.integers(min_value=160, max_value=220),
    )
    @example(letter="П", name="a", count=166)
    @example(letter="A", name="a", count=166)
    def test_xhtml_entity_growth_counts_each_utf8_byte_once(self, letter, name, count):
        """A long chapter may grow by twice its byte size, regardless of script."""
        ref = f"&{name};"
        value_size = len(ref.encode()) + 500
        copies, tail = divmod(value_size, len(letter.encode()))
        value = letter * copies + "a" * tail
        head = (
            f'<!DOCTYPE html [<!ENTITY {name} "{value}">]>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><!--'
        ).encode()
        body = ("--><p>" + " ".join([ref] * count) + "</p></body></html>").encode()
        # Put the padding first so Expat sees the source before the growth.
        size = 500 * count // 2
        padding = b"x" * (size - len(head) - len(body))
        page = head + padding + body
        self.assertEqual(size, len(page))
        _, _, full = er.get_xhtml_segments(_make_epub(chapter_bytes=page), "OEBPS/ch1.xhtml")
        self.assertEqual([ref] * count, full.split())
        with self.assertRaises(er.UnsafeXmlEntityError):
            er.get_xhtml_segments(_make_epub(chapter_bytes=head + padding[1:] + body), "OEBPS/ch1.xhtml")

    @given(
        letter=st.sampled_from(["A", "П", "é", "界", "🎶"]),
        tag=st.sampled_from(["path", "фигура", "界界"]),
        codec=st.sampled_from(["utf-8", "utf-16-le", "utf-16-be"]),
        shift=st.integers(min_value=0, max_value=80),
        count=st.integers(min_value=1200, max_value=1500),
    )
    @example(letter="П", tag="path", codec="utf-8", shift=0, count=1400)
    @example(letter="界", tag="path", codec="utf-8", shift=0, count=1400)
    @example(letter="🎶", tag="path", codec="utf-8", shift=0, count=1400)
    @example(letter="П", tag="path", codec="utf-16-le", shift=0, count=1400)
    @example(letter="П", tag="path", codec="utf-16-be", shift=2, count=1400)
    @example(letter="🎶", tag="界界", codec="utf-8", shift=27, count=1400)
    def test_svg_entity_growth_counts_each_utf8_byte_once_across_chunk_boundary(
        self, letter, tag, codec, shift, count
    ):
        """A harmless SVG passes in any script, wherever its first read ends."""
        ref = "&st0;"
        value_size = 80
        copies, tail = divmod(value_size, len(letter.encode()))
        value = letter * copies + "a" * tail
        paths = "".join(
            f'<{tag} style="{ref}" d="M1{i:04d},2c3.2,1.1,4.5,6.6,1.2,9.9z"/>'
            for i in range(count)
        )
        svg = (
            f'<?xml version="1.0" encoding="{codec[:6].rstrip("-")}"?>'
            f'<!DOCTYPE svg [<!ENTITY st0 "{value}">]>'
            f'<!--{" " * shift}--><svg xmlns="http://www.w3.org/2000/svg">{paths}</svg>'
        ).encode(codec)
        self.assertGreater(len(svg), er.EPUB_XML_DECL_MAX_BYTES + 3)
        self.assertFalse(er._svg_has_text(io.BytesIO(svg), resource="OEBPS/nonascii.svg"))

    @given(
        name=_ENTITY_NAME,
        value=_ENTITY_VALUE,
        media_type=st.sampled_from(["application/xhtml+xml", "text/html"]),
        codec=st.sampled_from(["utf-8", "utf-7", "utf-16"]),
    )
    @example(name="x", value="EXPANDED", media_type="application/xhtml+xml", codec="utf-7")
    @example(name="x", value="EXPANDED", media_type="text/html", codec="utf-8")
    @example(name="x", value="EXPANDED", media_type="text/html", codec="utf-7")
    def test_internal_entity_never_expands_in_get_xhtml_segments(
        self, name, value, media_type, codec
    ):
        """For any benign internal entity, media type, and encoding, &name; stays literal."""
        xml_decl_enc = {"utf-8": "utf-8", "utf-7": "UTF-7", "utf-16": "UTF-16"}[codec]
        xml_text = (
            f'<?xml version="1.0" encoding="{xml_decl_enc}"?>'
            f'<!DOCTYPE html [<!ENTITY {name} "{value}">]>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body><p>&{name};</p></body></html>'
        )
        doc = _shift_utf7_markup(xml_text) if codec == "utf-7" else xml_text.encode(codec)
        chapter_name = "OEBPS/ch1.html" if media_type == "text/html" else "OEBPS/ch1.xhtml"
        epub = _make_epub(
            chapter_name=chapter_name,
            chapter_bytes=doc,
            chapter_media_type=media_type,
        )
        _root, segments, full_text = er.get_xhtml_segments(
            epub, chapter_name, media_type=media_type
        )
        self.assertEqual([f"&{name};"], [s["text"] for s in segments])
        self.assertEqual(f"&{name};", full_text)

    @given(
        name=st.text(st.sampled_from("abcdeéàüñçøžа章"), min_size=1, max_size=6),
        declared=st.sampled_from([
            None, "utf-8", "iso-8859-1", "windows-1252", "iso-8859-15", "windows-1251",
            "shift_jis", "gb18030", "utf-16", "utf-16-le", "x-unknown",
        ]),
        kind=st.sampled_from(["attribute name", "entity"]),
    )
    @example(name="é", declared="windows-1252", kind="attribute name")
    @example(name="é", declared="windows-1252", kind="entity")
    def test_utf8_bombs_are_refused_whatever_codec_is_declared(self, name, declared, kind):
        """A wrong declaration never makes a UTF-8 expansion bomb pass a parser."""
        encoding = f" encoding='{declared}'" if declared else ""
        dtd, element = {
            "attribute name": (f"<!ATTLIST b {name} CDATA '{'A' * 20000}'>", "<b/>"),
            "entity": (f"<!ENTITY {name} '{'A' * 4000}'>", f"<b t='&{name};'/>"),
        }[kind]
        raw = (
            f"<?xml version='1.0'{encoding}?><!DOCTYPE html [{dtd}]>"
            f"<html xmlns='http://www.w3.org/1999/xhtml'><body>{element * 200}</body></html>"
        ).encode("utf-8")
        for parse in (er._parse_safe_epub_xml, er._parse_safe_epub_xhtml_chapter):
            with self.assertRaises((ValueError, SyntaxError)):  # ET.ParseError is a SyntaxError.
                parse(raw, "OEBPS/ch1.xhtml")

    @given(
        name=st.binary(min_size=1, max_size=3).filter(
            lambda value: all(byte >= 0x80 or chr(byte).isalpha() for byte in value)),
        declared=st.sampled_from([
            "utf-8", "iso-8859-1", "windows-1252", "windows-1251", "iso-8859-5", "iso-8859-7",
            "koi8-r", "cp437", "shift_jis", "gb18030", "x-unknown", "utf-16",
        ]),
        boms=st.integers(min_value=0, max_value=3),
    )
    @example(name=b"\xb5", declared="utf-16", boms=0)
    @example(name=b"\xf0", declared="iso-8859-5", boms=0)
    @example(name=b"\xaa", declared="iso-8859-1", boms=0)
    @example(name=b"\xc3\xa9", declared="windows-1252", boms=0)
    @example(name=b"html", declared="utf-8", boms=3)
    @example(name=b"html", declared="utf-16", boms=3)
    def test_a_bomb_that_any_shared_parser_view_expands_is_refused(self, name, declared, boms):
        """The shared readers follow the declaration, UTF-8 or Latin-1, even after repeated BOMs."""
        if boms and declared in ("utf-8", "utf-16"):
            raw = (
                b"<!DOCTYPE " + name
                + b" [<!ATTLIST b c CDATA '" + b"A" * 20000 + b"'>]><html>" + b"<b/>" * 40 + b"</html>"
            )
            if declared == "utf-16":
                raw = b"\xff\xfe" * boms + raw.decode("iso-8859-1").encode("utf-16-le")
            else:
                raw = b"\xef\xbb\xbf" * boms + raw
        else:
            raw = (
                b"<?xml version='1.0' encoding='" + declared.encode("ascii") + b"'?><!DOCTYPE " + name
                + b" [<!ATTLIST b c CDATA '" + b"A" * 20000 + b"'>]><html>" + b"<b/>" * 40 + b"</html>"
            )
            if declared == "utf-16":
                raw = raw.decode("iso-8859-1").encode("utf-16")

        def get_attribute_chars(encoding):
            total = 0

            def start(_tag, attrs):
                nonlocal total
                total += sum(map(len, attrs.values()))

            parser = expat.ParserCreate(encoding)
            parser.StartElementHandler = start
            try:
                parser.Parse(raw, True)
            except (expat.ExpatError, LookupError, ValueError):
                pass
            return total

        def chapter_parser_expands():
            try:
                root = er.parse_epub_xhtml_chapter(raw, "ch1.xhtml")
            except (SyntaxError, expat.ExpatError, LookupError, ValueError):
                return False
            return sum(len(v) for el in root.iter() for v in el.attrib.values()) > 100_000

        if (any(get_attribute_chars(view) > 100_000 for view in (None, "utf-8", "iso-8859-1"))
                or chapter_parser_expands()):
            with self.assertRaises(er.UnsafeXmlEntityError):
                er._validate_raw_xml_entities(raw, "nav.xhtml")

    @given(
        comment=st.integers(min_value=0, max_value=6000),
        padding=st.integers(min_value=0, max_value=6000),
        first_read=st.integers(min_value=1, max_value=3000),
        read_size=st.integers(min_value=1, max_value=3000),
    )
    @example(comment=4000, padding=5000, first_read=1000, read_size=1000)
    def test_svg_references_are_counted_for_any_split_into_reads(
        self, comment, padding, first_read, read_size
    ):
        """An SVG whose references pass 64 KiB is refused, however the bytes arrive."""
        class _ShortReads(io.BytesIO):
            def read(self, size=-1):
                return super().read(min(size, read_size if self.tell() else first_read))

        svg = '<!DOCTYPE svg [<!--%s--><!ENTITY x "%s">]><svg><g d="%s"/><!--%s--></svg>' % (
            "c" * comment, "A" * 4000, "&x;" * 17, " " * padding)
        with patch_family((norn_epub_xml_safety, norn_readaloud_markup), "_tighten_expat_amplification"), \
                self.assertRaises(er.UnsafeXmlEntityError):
            er._svg_has_text(_ShortReads(svg.encode("ascii")))

    @given(
        source=st.sampled_from([
            ("utf-8", "a"), ("utf-8", "é"), ("utf-8", "界"), ("utf-8", "🎶"), ("utf-8-sig", "a"),
            ("utf-16-le", "a"), ("utf-16-le", "界"), ("utf-16-be", "界"), ("utf-16-be", "🎶"),
            ("iso-8859-1", "é"), ("iso-8859-1", "\xa0"), ("windows-1252", "€"), ("koi8-r", "П"),
        ]),
        count=st.integers(min_value=0, max_value=450),
    )
    @example(source=("windows-1252", "€"), count=400)
    @example(source=("iso-8859-1", "\xa0"), count=400)
    @example(source=("utf-16-le", "界"), count=400)
    @example(source=("utf-8-sig", "a"), count=0)
    def test_svg_burst_limit_counts_source_bytes_in_every_codec(self, source, count):
        """References may outgrow twice their nonblank source bytes by 64 KiB, and by no more."""
        codec, letter = source
        text_codec = codec.removesuffix("-sig")
        step = "&x;" + letter * count
        excess = 300
        add = 2 * len(step.encode(text_codec)) + excess
        allowed = 1 + (64 * 1024 - add) // excess
        head = (
            f'<?xml version="1.0" encoding="{"utf-16" if "16" in codec else codec}"?>'
            f'<!DOCTYPE svg [<!ENTITY x "{"A" * (add + len("&x;"))}">]>'
            f'<!--{"a" * 100_000}--><svg><g a="'
        )
        within, over = (
            io.BytesIO((head + (step + " \t\r\n") * refs + '"/></svg>').encode(text_codec))
            for refs in (allowed, allowed + 1)
        )
        self.assertFalse(er._svg_has_text(within))
        with self.assertRaisesRegex(er.UnsafeXmlEntityError, "expansion exceeds"):
            er._svg_has_text(over)

    @given(
        first_read=st.integers(min_value=1, max_value=400),
        read_size=st.integers(min_value=1, max_value=400),
        codec=st.sampled_from(["utf-8", "utf-16"]),
    )
    @example(first_read=7, read_size=1, codec="utf-8")
    @example(first_read=7, read_size=400, codec="utf-8")
    @example(first_read=16, read_size=1, codec="utf-16")
    @example(first_read=1, read_size=1, codec="utf-16")
    @example(first_read=1, read_size=1, codec="utf-8")
    def test_svg_attlist_default_never_expands_an_entity_for_any_split_into_reads(
        self, first_read, read_size, codec
    ):
        """A default is refused only if an entity in it can grow, however the bytes arrive."""
        # The first ZIP read includes the full UTF-16 byte order mark. Later reads can split a code unit.
        if codec == "utf-16":
            first_read = max(2, first_read)

        class _ShortReads(io.BytesIO):
            def read(self, size=-1):
                return super().read(min(size, read_size if self.tell() else first_read))

        # Only the last default differs. A comment, an instruction and a parameter
        # entity expand nothing, and neither z nor the standard lt can grow a page.
        svg = """<!----><!DOCTYPE svg [<!ENTITY x "AAAAAAAA"><!ENTITY z "q"><!ENTITY lt "&#38;#60;">
            <!-- ' " ] <!ATTLIST g a CDATA "&x;"> --><?n ' " ] <!ATTLIST g a CDATA "&x;"> ?>
            <!ATTLIST g b CDATA 'z' a CDATA "%s"><!ENTITY %% p "&x;">]><svg/>"""
        self.assertFalse(er._svg_has_text(_ShortReads((svg % "&z;&lt;").encode(codec))))
        with self.assertRaisesRegex(er.UnsafeXmlEntityError, "ATTLIST"):
            er._svg_has_text(_ShortReads((svg % "&x;").encode(codec)))

    @given(
        payload_len=st.integers(min_value=64, max_value=4096),
        limit=st.integers(min_value=1, max_value=4096),
    )
    @example(payload_len=512, limit=64)
    @example(payload_len=128, limit=128)
    def test_svg_has_text_respects_max_bytes_boundary(self, payload_len, limit):
        """_svg_has_text rejects every valid SVG strictly above max_bytes and accepts at/below."""
        prefix = b'<svg xmlns="http://www.w3.org/2000/svg"><!-- '
        suffix = b' --></svg>'
        pad_len = max(0, payload_len - len(prefix) - len(suffix))
        svg = prefix + (b"a" * pad_len) + suffix
        if len(svg) > limit:
            with self.assertRaisesRegex(ValueError, "limit|exceeds"):
                er._svg_has_text(io.BytesIO(svg), max_bytes=limit)
        else:
            self.assertFalse(er._svg_has_text(io.BytesIO(svg), max_bytes=limit))

    @given(
        depth=st.integers(min_value=1, max_value=5),
        fanout=st.integers(min_value=2, max_value=6),
        codec=st.sampled_from(["utf-8", "utf-7"]),
    )
    @example(depth=2, fanout=4, codec="utf-8")
    @example(depth=2, fanout=4, codec="utf-7")
    def test_nested_entity_chains_are_always_rejected(self, depth, fanout, codec):
        """Any nested internal entity chain is refused before expansion."""
        xml_decl_enc = "UTF-7" if codec == "utf-7" else "utf-8"
        decls = ['<!ENTITY e0 "x">']
        for level in range(1, depth + 1):
            decls.append(f'<!ENTITY e{level} "{f"&e{level - 1};" * fanout}">')
        xml_text = (
            f'<?xml version="1.0" encoding="{xml_decl_enc}"?>'
            f'<!DOCTYPE html [{"".join(decls)}]>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body><p>&e{depth};</p></body></html>'
        )
        doc = _shift_utf7_markup(xml_text) if codec == "utf-7" else xml_text.encode(codec)
        epub = _make_epub(chapter_bytes=doc)
        with self.assertRaisesRegex(ValueError, "entity|entities"):
            er.get_xhtml_segments(epub, "OEBPS/ch1.xhtml", media_type="application/xhtml+xml")

    @given(
        size=st.integers(min_value=16, max_value=2048),
        budget=st.integers(min_value=1, max_value=2048),
    )
    @example(size=1024, budget=512)
    @example(size=256, budget=256)
    def test_stream_retained_member_enforces_byte_budget(self, size, budget):
        """_stream_retained_member refuses payloads above max_bytes and preserves exact bytes within."""
        payload = (b"abcdefghij" * ((size // 10) + 1))[:size]
        src_buf = io.BytesIO()
        with zipfile.ZipFile(src_buf, "w", zipfile.ZIP_STORED) as zf:
            zf.writestr("OEBPS/asset.bin", payload)
        out_buf = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(src_buf.getvalue())) as src, \
                zipfile.ZipFile(out_buf, "w", zipfile.ZIP_DEFLATED) as dst:
            if size > budget:
                with self.assertRaises(ValueError):
                    er._stream_retained_member(src, dst, "OEBPS/asset.bin", max_bytes=budget)
            else:
                er._stream_retained_member(src, dst, "OEBPS/asset.bin", max_bytes=budget)
        if size <= budget:
            with zipfile.ZipFile(io.BytesIO(out_buf.getvalue())) as check:
                self.assertEqual(payload, check.read("OEBPS/asset.bin"))

    @given(
        expanded=st.one_of(
            st.integers(min_value=0, max_value=10**9),
            st.integers(min_value=10**305, max_value=10**320),
        ),
        compressed=st.one_of(
            st.integers(min_value=0, max_value=10**9),
            st.integers(min_value=10**305, max_value=10**320),
        ),
        max_ratio=st.one_of(
            st.integers(min_value=1, max_value=10**6),
            st.floats(min_value=1e-6, max_value=1e308, allow_nan=False, allow_infinity=False),
        ),
    )
    @example(expanded=10**310, compressed=10, max_ratio=1000)
    @example(expanded=10**310, compressed=10, max_ratio=1000.0)
    @example(expanded=10**400, compressed=100, max_ratio=1e308)
    @example(expanded=100, compressed=10**310, max_ratio=10.5)
    def test_exceeds_expansion_ratio_matches_exact_fraction_without_overflow(
        self, expanded, compressed, max_ratio
    ):
        """_exceeds_expansion_ratio matches exact rational math for arbitrarily large sizes."""
        expected = Fraction(expanded, max(1, compressed)) > Fraction(max_ratio)
        self.assertEqual(expected, er._exceeds_expansion_ratio(expanded, compressed, max_ratio))


    @given(markup=namespaced_xml())
    @example(markup='<a xmlns="u">1<p:b xmlns:p="vv" p:c="&lt;"/>2<b>3</b>4</a>')
    def test_serialized_xml_equals_the_recursive_elementtree_writer(self, markup):
        """The iterative writer returns the same text as ElementTree for every page."""
        root = er.ET.fromstring(markup)
        for node in (root, *root):
            self.assertEqual(er.ET.tostring(node, encoding="unicode"),
                             norn_readaloud_navigation.get_serialized_xml(node))

    @given(
        kind=st.sampled_from(('dec', 'hex_lower', 'hex_upper', 'malformed_dec', 'malformed_hex', 'named')),
        leading_zeros=st.sampled_from((0, 1, 5, 640, 4500)),
        codepoint=st.one_of(
            st.sampled_from((0, 65, 99, 117, 128, 0xD800, 0x10FFFF, 0x110000, 9_999_999, 10_000_000)),
            st.integers(0, 0x120000),
        ),
        name_len=st.sampled_from((1, 4, 32, 33, 500)),
    )
    @example(kind='dec', leading_zeros=4500, codepoint=65, name_len=4)
    @example(kind='hex_lower', leading_zeros=4500, codepoint=0x10FFFF, name_len=4)
    @example(kind='malformed_dec', leading_zeros=4500, codepoint=65, name_len=4)
    @example(kind='named', leading_zeros=0, codepoint=0, name_len=500)
    def test_get_markup_char_matches_clamped_unescape_without_overflow(
        self, kind, leading_zeros, codepoint, name_len
    ):
        """_get_markup_char never overflows int_max_str_digits and matches clamped html.unescape."""
        zeros = '0' * leading_zeros
        if kind == 'dec':
            written = f'&#{zeros}{codepoint};'
            clamped = f'&#{min(codepoint, 0x110000)};'
            raw_expected = html.unescape(clamped)
            expected = raw_expected if len(raw_expected) == 1 else '\ufffd'
        elif kind in ('hex_lower', 'hex_upper'):
            prefix = 'x' if kind == 'hex_lower' else 'X'
            written = f'&#{prefix}{zeros}{codepoint:x};'
            clamped = f'&#x{min(codepoint, 0x110000):x};'
            raw_expected = html.unescape(clamped)
            expected = raw_expected if len(raw_expected) == 1 else '\ufffd'
        elif kind == 'malformed_dec':
            written = f'&#{zeros}{codepoint}_bad;'
            expected = '\ufffd'
        elif kind == 'malformed_hex':
            written = f'&#x{zeros}{codepoint:x}g;'
            expected = '\ufffd'
        else:
            written = '&quot;' if name_len == 4 else f'&{"a" * name_len};'
            expected = '"' if name_len == 4 else '\ufffd'

        seen = []
        real_unescape = norn_epub_xml_safety.unescape

        def spy(value):
            seen.append(value)
            return real_unescape(value)

        with patch.object(norn_epub_xml_safety, 'unescape', side_effect=spy):
            actual = norn_epub_xml_safety._get_markup_char(written)
        self.assertEqual(expected, actual, f'written={written[:32]!r} len={len(written)}')
        self.assertEqual(1, len(actual))
        for arg in seen:
            self.assertLessEqual(len(arg), 33)


if __name__ == "__main__":
    unittest.main()
