"""Regression and DoS safety tests for alexandria_alignment.py (#4162).

All fixtures are synthetic. This module intentionally does not import Hypothesis
so bare Python CI runs it without optional property-testing dependencies.
"""
import codecs
import contextlib
import encodings
import html
import io
import pkgutil
import sys
import time
import tracemalloc
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

import alexandria_alignment as alignment
import epub_package
import nanahoshi_epub_html_flow
import nanahoshi_epub_markup_cleanup
import nanahoshi_epub_navigation_text
import nanahoshi_epub_text_decode
import norn_epub_xml_safety


def _make_exponential_entity_doc(depth, leaf_value='x', fanout=2):
    """Build a small XML document with ``fanout ** depth`` logical expansions."""
    decls = [f'<!ENTITY e0 "{leaf_value}">']
    for level in range(1, depth + 1):
        refs = f'&e{level - 1};' * fanout
        decls.append(f'<!ENTITY e{level} "{refs}">')
    return f'<!DOCTYPE html [{"".join(decls)}]><p>&e{depth};</p>'


def _make_chain_entity_doc(steps, leaf_value='x'):
    """Build a linear entity reference chain of ``steps`` indirections."""
    decls = [f'<!ENTITY c0 "{leaf_value}">']
    for level in range(1, steps + 1):
        decls.append(f'<!ENTITY c{level} "&c{level - 1};">')
    return f'<!DOCTYPE html [{"".join(decls)}]><p>&c{steps};</p>'


def _make_deep_nav_xhtml(depth, *, inner_text='Café', heading_style='',
                         inner_span_style='', encoding='windows-1251'):
    """Build a deeply nested EPUB navigation XHTML document."""
    h1_attr = f' style="{heading_style}"' if heading_style else ''
    span_attr = f' style="{inner_span_style}"' if inner_span_style else ''
    return (
        f'<?xml version="1.0" encoding="{encoding}"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops">'
        '<body>'
        f'<nav epub:type="toc"><ol><li><a href="c1.xhtml">{inner_text}</a></li></ol></nav>'
        + '<div>' * depth
        + f'<h1{h1_attr}>'
        + f'<span{span_attr}>' * depth
        + inner_text
        + '</span>' * depth
        + '</h1>'
        + '</div>' * depth
        + '</body></html>'
    )


class EntityExpansionDosTests(unittest.TestCase):
    """Issue #4162 defect 1: count_damage exponential blowup, recursion, ReDoS."""

    def _count_python_calls(self, fn):
        calls = 0
        previous = sys.getprofile()

        def profiler(_frame, event, _arg):
            nonlocal calls
            if event == 'call':
                calls += 1

        sys.setprofile(profiler)
        try:
            result = fn()
        finally:
            sys.setprofile(previous)
        return result, calls

    def test_exponential_entity_chain_is_memoized_and_linear(self):
        doc_clean = _make_exponential_entity_doc(16, leaf_value='x', fanout=2)
        res_clean, calls_clean = self._count_python_calls(
            lambda: nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc_clean))
        self.assertFalse(res_clean)
        self.assertLess(calls_clean, 5000,
                        f'expected memoized entity scan, got {calls_clean} calls')

        doc_damaged = _make_exponential_entity_doc(
            16, leaf_value=nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK, fanout=2)
        res_damaged, calls_damaged = self._count_python_calls(
            lambda: nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc_damaged))
        self.assertTrue(res_damaged)
        self.assertLess(calls_damaged, 5000,
                        f'expected memoized entity scan, got {calls_damaged} calls')

    def test_deep_exponential_dag_within_depth_cap_resolves_fast(self):
        doc_clean = _make_exponential_entity_doc(40, leaf_value='ok', fanout=10)
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc_clean))
        doc_damaged = _make_exponential_entity_doc(
            40, leaf_value=nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK, fanout=10)
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc_damaged))

    def test_entity_chain_1200_does_not_raise_recursion_error(self):
        doc = _make_chain_entity_doc(1200, leaf_value='x')
        # Fail-closed when unresolved_is_narrated=True (default).
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc))
        # The limit applies even when malformed XML can fall back to HTML.
        self.assertTrue(
            nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
                doc, unresolved_is_narrated=False))

    def test_cyclic_entity_graph_bounded_and_small_cycles_exact(self):
        # Small direct and 2-node cycles preserve exact semantics.
        self_cycle_clean = '<!DOCTYPE html [<!ENTITY a "ok &a;">]><p>&a;</p>'
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(self_cycle_clean))
        mark = nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK
        two_cycle_damaged = (
            f'<!DOCTYPE html [<!ENTITY a "{mark}&b;"><!ENTITY b "&a;">]><p>&a;</p>'
        )
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(two_cycle_damaged))
        two_cycle_at_least_2 = (
            f'<!DOCTYPE html [<!ENTITY a "{mark}&b;"><!ENTITY b "{mark}&a;">]><p>&a;</p>'
        )
        self.assertTrue(
            nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(two_cycle_at_least_2, at_least=2))
        self.assertFalse(
            nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(two_cycle_at_least_2, at_least=3))

        # Adversarial branching cycle with distinct children must trip the work
        # budget instead of exploring 2**16 paths or recursing forever.
        decls = []
        for i in range(15):
            decls.append(f'<!ENTITY a{i} "&a{i + 1};&b{i + 1};">')
            decls.append(f'<!ENTITY b{i} "&a{i + 1};&b{i + 1};">')
        decls.append('<!ENTITY a15 "&a0;">')
        decls.append('<!ENTITY b15 "&a0;">')
        cyclic_bomb = f'<!DOCTYPE html [{"".join(decls)}]><p>&a0;</p>'
        t0 = time.perf_counter()
        res_closed = nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(cyclic_bomb)
        dt = time.perf_counter() - t0
        self.assertTrue(res_closed)
        self.assertLess(dt, 1.0)
        self.assertTrue(
            nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
                cyclic_bomb, unresolved_is_narrated=False))

    def test_entity_depth_boundary_at_limit(self):
        limit = nanahoshi_epub_html_flow._MAX_ENTITY_DEPTH
        mark = nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK
        # Chain of length ``limit`` (depth == limit): resolves cleanly.
        at_limit_clean = _make_chain_entity_doc(limit - 1, leaf_value='x')
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(at_limit_clean))
        at_limit_damaged = _make_chain_entity_doc(limit - 1, leaf_value=mark)
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(at_limit_damaged))
        # One deeper (depth == limit + 1): hits depth cap -> unresolved.
        over_limit_clean = _make_chain_entity_doc(limit, leaf_value='x')
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(over_limit_clean))
        self.assertTrue(
            nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
                over_limit_clean, unresolved_is_narrated=False))

    def test_wrong_declaration_is_refused_past_the_depth_limit(self):
        # The XML reader can expand references that the HTML readers ignore.
        for steps in (10, 63, 64, 70, 1200):
            with self.subTest(steps=steps):
                raw = ('<?xml version="1.0" encoding="windows-1251"?>'
                       + _make_chain_entity_doc(steps, leaf_value='café crème')).encode()
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'declares windows-1251'):
                    alignment.decode_epub_markup(raw, errors='strict')
                self.assertIsNone(alignment.get_epub_markup_refusal(
                    raw.replace(b'windows-1251', b'utf-8')))

    def test_two_child_entity_graph_resolves_exactly(self):
        # Each level names two different entities, so only the memo keeps it linear.
        for leaf, expected in (('x', False), (nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK, True)):
            decls = [f'<!ENTITY a0 "{leaf}"><!ENTITY b0 "{leaf}">']
            for i in range(1, 31):
                decls.append(f'<!ENTITY a{i} "&a{i - 1};&b{i - 1};"><!ENTITY b{i} "&b{i - 1};&a{i - 1};">')
            doc = f'<!DOCTYPE p [{"".join(decls)}]><p>&a30;</p>'
            self.assertIs(expected, nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc, at_least=2**30))
            self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc, at_least=2**30 + 1))

    def test_entity_declared_after_a_parameter_reference_is_counted(self):
        mark = nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            '<?xml version="1.0" standalone="yes"?><!DOCTYPE p [<!ENTITY a "&b;">'
            f'<!ENTITY % p "&a;"> %p; <!ENTITY b "{mark}">]><p>&a;</p>'))

    def test_repeated_unclosed_comment_and_pi_in_entity_are_linear(self):
        class SearchText(str):
            searches = 0

            def find(self, sub, *args):
                if sub in ('-->', '?>', ']]>'):
                    self.searches += 1
                return super().find(sub, *args)

        for prefix in ('<!-- ', '<? ', '<![CDATA[ '):
            with self.subTest(prefix=prefix):
                # Once the end is missing, no later opener can find it either.
                payload = SearchText(prefix * 40000)
                self.assertEqual(payload, nanahoshi_epub_html_flow._strip_entity_unspoken(payload))
                self.assertEqual(1, payload.searches)
                doc = f'<!DOCTYPE html [<!ENTITY r "{payload}">]><p>&r;</p>'
                self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc))

    def test_entity_unspoken_preserves_cdata_and_strips_comments_and_pis(self):
        mark = nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK
        inv = nanahoshi_epub_html_flow._INVALID_UTF8_BYTE_MARK
        # Comment and PI hide marks; CDATA keeps comment-like text narrated.
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY e "<!-- {mark} --><?pi {mark}?>">]><p>&e;</p>'))
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY e "<![CDATA[<!-- {mark} -->]]>">]><p>&e;</p>'))
        # Empty CDATA ends immediately at pos + 9 so a following comment is
        # stripped even when a later literal "]]>" appears.
        self.assertEqual(
            '<![CDATA[]]>  ]]>',
            nanahoshi_epub_html_flow._strip_entity_unspoken('<![CDATA[]]> <!-- drop --> ]]>'))
        # Negative marks cancel positive marks across nested entities.
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY a "{mark}{inv}"><!ENTITY b "&a;&a;">]><p>&b;</p>'))
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY a "{mark}{mark}{inv}"><!ENTITY b "&a;&a;">]><p>&b;</p>',
            at_least=2))
        # Multiplicity is preserved both on cached leaf hits and non-leaf pops.
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY a "{mark}"><!ENTITY b "&a;&a;&a;">]>'
            '<p>&a;&b;</p>',
            at_least=4))
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY a "{mark}"><!ENTITY b "&a;&a;&a;">]>'
            '<p>&a;&b;</p>',
            at_least=5))
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY a "{mark}"><!ENTITY b "&a;">'
            '<!ENTITY c "&b;&b;&b;">]><p>&c;</p>',
            at_least=3))
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY a "{mark}"><!ENTITY b "&a;">'
            '<!ENTITY c "&b;&b;&b;">]><p>&c;</p>',
            at_least=4))
        # Unclosed comment before closed PI still strips the PI.
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY e "<!-- open <?pi {mark}?>">]><p>&e;</p>'))
        # Parameter entity referencing a damaged general entity counts as narrated.
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY b "{mark}"><!ENTITY % p "&b;"> %p;]><p>ok</p>'))


class NavigationXmlSafetyTests(unittest.TestCase):
    """Protect both the navigation byte readers and the final chapter tree."""

    def assert_dtd_refused(self, raw):
        with patch.object(ET, 'fromstring', side_effect=AssertionError('unsafe tree build')):
            for errors in ('strict', 'replace'):
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal, "DTD.*'nav.xhtml'"):
                    epub_package.parse_epub_xhtml_chapter(raw, 'nav.xhtml', errors=errors)
            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, "DTD.*'nav.xhtml'"):
                alignment.parse_epub_tree(raw, 'nav.xhtml')
            self.assertEqual((None, []), alignment.get_epub_navigation_import_bytes(raw, 'nav.xhtml'))
            for retained_only in (False, True):
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal, "DTD.*'nav.xhtml'"):
                    alignment.get_epub_navigation_export_bytes(raw, 'nav.xhtml', retained_only=retained_only)

    def assert_dtd_kept(self, raw):
        root = epub_package.parse_epub_xhtml_chapter(raw, 'nav.xhtml')
        self.assertEqual((raw, []), alignment.get_epub_navigation_import_bytes(raw, 'nav.xhtml'))
        self.assertEqual(raw, alignment.get_epub_navigation_export_bytes(raw, 'nav.xhtml'))
        return root

    def test_nested_nav_entities_stop_before_tree_creation(self):
        subset, label = _make_exponential_entity_doc(9, leaf_value='lol', fanout=10).split('<p>')
        page = _make_deep_nav_xhtml(0, inner_text='Start', encoding='utf-8')
        page = page.replace('>Start</a>', '>' + label.removesuffix('</p>') + '</a>')
        raw = page.replace('<html', subset + '<html').encode().ljust(1400)
        self.assertEqual(1400, len(raw))
        tracemalloc.start()
        try:
            self.assert_dtd_refused(raw)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 2 * 1024**2)

    def test_unsafe_dtd_in_navigation_and_chapter_encodings(self):
        for kind, dtd, body in (
            ('nested', '[<!ENTITY a "A"><!ENTITY b "&#38;a;">]', '&b;'),
            ('quadratic', '[<!ENTITY a "' + 'a' * 1024 + '">]', '&a;' * 128),
            ('attribute', '[<!ENTITY a "' + 'a' * 1024 + '">]', '<p title="' + '&a;' * 128 + '"/>'),
            ('default attribute', '[<!ATTLIST p title CDATA "' + 'x' * 1024 + '">]', '<p/>' * 128),
            ('default entity', '[<!ENTITY a "' + 'a' * 100 + '"><!ATTLIST p title CDATA "&a;">]', '<p/>'),
            ('external entity', '[<!ENTITY e SYSTEM "chapter.txt">]', '&e;'),
            ('external parameter', '[<!ENTITY % p SYSTEM "local.dtd">%p;]', 'Text'),
            ('internal parameter', """[<!ENTITY % p "<!ENTITY x 'value'>">%p;]""", 'Text'),
        ):
            for codec in ('utf-8', 'utf-16', 'utf_16', 'utf-16-be', 'windows-1251', 'shift_jis'):
                with self.subTest(kind=kind, codec=codec):
                    page = (f'<?xml version="1.0" encoding="{codec}"?><!DOCTYPE html {dtd}>'
                            f'<html><body><nav>{body}</nav></body></html>')
                    self.assert_dtd_refused(page.encode(codec))
        # A non-ASCII XML name can be malformed in the byte-preserving Latin-1 view.
        self.assert_dtd_refused('<!DOCTYPE html [<!ENTITY 章 SYSTEM "other">]><html/>'.encode())
        legacy = ('<?xml version="1.0" encoding="windows-1251"?>'
                  '<!DOCTYPE html [<!ENTITY Я SYSTEM "other">]><html/>').encode('cp1251')
        with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'DTD'):
            alignment.get_epub_navigation_export_bytes(legacy, 'toc.ncx', retained_only=True)

    def test_no_encoding_or_damage_hides_an_unsafe_dtd(self):
        nested = '<!DOCTYPE html [<!ENTITY a "A"><!ENTITY b "&a;&a;">]><html><body>&b;</body></html>'
        growing = ('<!DOCTYPE html [<!ENTITY a "' + 'A' * 4000 + '">]><html><body><p title="'
                   + '&a;' * 30 + '">Hello</p></body></html>')
        for kind, dtd in (('nested', nested), ('growing', growing)):
            cases = {
                'bare UTF-16LE': (' ' + dtd).encode('utf-16-le'),
                'bare UTF-16BE': ('\r\n\t' + dtd).encode('utf-16-be'),
                'cut UTF-16LE': (' ' + dtd).encode('utf-16-le') + b' ',
                'cut UTF-16BE': (' ' + dtd).encode('utf-16-be') + b'\0',
                'UTF-7': b'<?xml version="1.0" encoding="utf-7"?>' + dtd.replace('<', '+ADw-').encode(),
                'UTF-7 and NUL': b'<?xml version="1.0" encoding="utf-7"?>' + dtd.replace('<', '+ADw-').encode() + b'\0',
                'damaged comment': b'<?xml version="1.0" encoding="utf-8"?><!-- \xe9 -->' + dtd.encode(),
                'no declaration': b'<!-- \xe9 -->' + dtd.encode(),
            }
            # Expat builds the tree up to a forbidden character. The shared decode reads the page as UTF-8.
            for codec, surrogate in (('utf-16-le', b'\0\xd8'), ('utf-16-be', b'\xd8\0')):
                for end, tail in (('control', '\x0b'.encode(codec)), ('NUL', b'\0\0'),
                                  ('surrogate', '<!-- '.encode(codec) + surrogate + ' -->'.encode(codec))):
                    cases[f'{codec} and {end}'] = (' ' + dtd).encode(codec) + tail
                    cases[f'cut {codec} and {end}'] = (' ' + dtd).encode(codec) + tail + b'x'
            for count in (1, 2, 3, 5):
                cases[f'{count} byte order marks'] = codecs.BOM_UTF8 * count + dtd.encode()
            # Expat's Latin-1 view refuses these letters as the start of a name.
            for codec, letter in (('windows-1251', 'Ё'), ('windows-1252', 'Š'), ('gb18030', '章')):
                cases[codec] = (f'<?xml version="1.0" encoding="{codec}"?>'
                                + dtd.replace('[', f'[<!ENTITY {letter} "x">')).encode(codec)
            for case, raw in cases.items():
                with self.subTest(kind=kind, case=case):
                    self.assert_dtd_refused(raw)
        # Text that decodes to a tree build needs the same check.
        with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'DTD'):
            alignment.parse_epub_tree('\ufeff' + nested)

    def test_simple_doctypes_and_character_entities_keep_text_and_bytes(self):
        for codec in ('utf-8', 'utf-16', 'windows-1251'):
            for doctype, label in (
                ('<!DOCTYPE html>', '&#160;&#x2014;'),
                ('<!DOCTYPE html SYSTEM "about:legacy-compat">', '&#160;&#x2014;'),
                ('<!DOCTYPE html SYSTEM "urn:html">', '&#160;&#x2014;'),
                ('<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" '
                 '"http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">', '&#160;&#x2014;'),
                # Expat never loads an external DTD, so every identifier is inert.
                ('<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" "xhtml11.dtd">', '&#160;&#x2014;'),
                ('<!DOCTYPE html PUBLIC "-//W3C//DTD SVG 1.1//EN" '
                 '"http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">', '&#160;&#x2014;'),
                ('<!DOCTYPE html PUBLIC "+//ISBN 0-9673008-1-9//DTD OEB 1.2 Document//EN" '
                 '"http://openebook.org/dtds/oeb-1.2/oebdoc12.dtd">', '&#160;&#x2014;'),
                ('<!DOCTYPE html SYSTEM "https://example.invalid/nav.dtd">', '&#160;&#x2014;'),
                ('<!DOCTYPE html [<!ENTITY nbsp "&#160;"><!ENTITY mdash "&#x2014;">]>', '&nbsp;&mdash;'),
            ):
                with self.subTest(codec=codec, doctype=doctype):
                    raw = (f'<?xml version="1.0" encoding="{codec}"?><!-- <!DOCTYPE x SYSTEM "x"> -->'
                           f'{doctype}<html><body><p>Я{label}&amp;A</p>'
                           '<![CDATA[<!ENTITY test "not a declaration">]]></body></html>').encode(codec)
                    root = epub_package.parse_epub_xhtml_chapter(raw, 'chapter.xhtml')
                    self.assertEqual('Я\xa0—&A', root.find('body/p').text)
                    self.assertEqual((raw, []), alignment.get_epub_navigation_import_bytes(raw, 'nav.xhtml'))
                    self.assertEqual(raw, alignment.get_epub_navigation_export_bytes(raw, 'nav.xhtml'))
        chapter = '<!DOCTYPE html><html><body><p>North&nbsp;&mdash; South&#33;</p></body></html>'
        flow = alignment.HtmlFlowParser.read_chapter(chapter, omit_hidden=True)
        self.assertIn('North\xa0— South!', ''.join(flow.parts))
        apostrophe = b'<!DOCTYPE html [<!ENTITY a "&apos;"><!ENTITY % flag "INCLUDE">]><html>&a;</html>'
        self.assertEqual("'", epub_package.parse_epub_xhtml_chapter(apostrophe).text)
        # DTD syntax in literal text alone must not trigger a refusal.
        page = b'<html><![CDATA[<!DOCTYPE html SYSTEM "external.dtd">]]></html>'
        self.assertEqual((page, []), alignment.get_epub_navigation_import_bytes(page, 'nav.xhtml'))
        self.assertEqual(page, alignment.get_epub_navigation_export_bytes(page))

    def test_ordinary_book_declarations_are_kept(self):
        page = '<!DOCTYPE html [%s]><html><body><p>%s</p></body></html>'
        for case, declarations, body, expected in (
            # Other references must not count as copies of the one long entity.
            ('publisher', '<!ENTITY pub "Standard Ebooks Press"><!ENTITY nbsp "&#160;">',
             '&pub;' + '&nbsp;' * 500, 'Standard Ebooks Press' + '\xa0' * 500),
            ('ampersand', '<!ENTITY co "Smith &amp; Sons">', '&co;', 'Smith & Sons'),
            ('predefined', '<!ENTITY lt "&#38;#60;"><!ATTLIST b title CDATA "a &lt; b">', '&lt;', '<'),
            ('namespaces', '<!ATTLIST html xmlns:epub CDATA "http://www.idpf.org/2007/ops" '
             'xmlns:xlink CDATA "http://www.w3.org/1999/xlink">', 'Ok', 'Ok'),
            # Expat never reads the value of a parameter entity.
            ('parameter', '<!ENTITY co "Standard Ebooks"><!ENTITY % q "&co;">', '&co;', 'Standard Ebooks'),
            ('same name twice', '<!ENTITY a "A"><!ENTITY a "' + 'a' * 4000 + '">', '&a;' * 100, 'A' * 100),
        ):
            for codec in ('utf-8', 'utf-16'):
                with self.subTest(case=case, codec=codec):
                    root = self.assert_dtd_kept((page % (declarations, body)).encode(codec))
                    self.assertEqual(expected, root.find('body/p').text)
        # A damaged comment costs a valid entity value nothing extra.
        value = 'Я' * 2000
        damaged = b'<!-- \xe9 -->' + (page % (f'<!ENTITY a "{value}">', '&a;')).encode()
        self.assertEqual(value, epub_package.parse_epub_xhtml_chapter(damaged).find('body/p').text)

    def test_dtd_limits_and_results_match_read_aloud(self):
        decode = nanahoshi_epub_text_decode
        for ours, theirs in (
            ('_MAX_DTD_ENTITY_DECLARATIONS', '_MAX_XML_ENTITY_DECLARATIONS'),
            ('_MAX_DTD_ATTRIBUTE_DECLARATIONS', '_MAX_XML_ATTRIBUTE_DECLARATIONS'),
            ('_MAX_DTD_ENTITY_VALUE_BYTES', '_MAX_XML_ENTITY_TOTAL_VALUE_BYTES'),
            ('_MAX_DTD_EXPANSION_BYTES', '_MAX_XML_ENTITY_EXPANSION_BYTES'),
            ('_MAX_DTD_AMPLIFICATION_FACTOR', '_MAX_XML_ENTITY_AMPLIFICATION_FACTOR'),
            ('_DTD_FREE_ATTRIBUTE_NAME_BYTES', '_XML_ATTLIST_FREE_NAME_BYTES'),
            ('_ASCII_MARKUP_CODECS', '_ASCII_PRESERVING_CODECS'),
            ('_DTD_BYTE_VIEW', '_XML_BYTE_VIEW'),
        ):
            with self.subTest(limit=ours):
                self.assertEqual(getattr(norn_epub_xml_safety, theirs), getattr(decode, ours))

        def make(declarations, body='', pad=0):
            return f'<!DOCTYPE html [{declarations}]><html>{body}{"x" * pad}</html>'

        def defaults(count, value='', name='a'):
            return '<!ATTLIST p ' + ' '.join(f'{name}{i} CDATA "{value}"' for i in range(count)) + '>'

        entity = '<!ENTITY a "' + 'v' * 1003 + '">'
        emoji = '\U0001F600' * 60
        # Each row passes with the first number and is refused with the second.
        for case, build, accepted, refused in (
            ('entities', lambda n: make(''.join(f'<!ENTITY e{i} "">' for i in range(n))), 256, 257),
            ('parameter entities', lambda n: make(''.join(f'<!ENTITY % e{i} "">' for i in range(n))), 256, 257),
            ('value bytes', lambda n: make(f'<!ENTITY a "{"v" * (n - 96)}"><!ENTITY % b "{"v" * 96}">'), 4096, 4097),
            ('value UTF-8 bytes', lambda n: make(f'<!ENTITY a "{emoji * 17}{"v" * (n - 4080)}">'), 4096, 4097),
            ('implied', lambda n: make('<!ATTLIST p ' + ' '.join(f'a{i} CDATA #IMPLIED' for i in range(n)) + '>'),
             4096, 4097),
            ('default bytes', lambda n: make(f'<!ATTLIST q a CDATA "{"v" * n}">'), 65536, 65537),
            ('repeated default', lambda n: make(f'<!ATTLIST q a CDATA "{"v" * 40000}">' * 2
                                                + f'<!ATTLIST r a CDATA "{"v" * n}">'), 65536, 65537),
            ('default name', lambda n: make(f'<!ATTLIST q {"n" * n} CDATA "">'), 65552, 65553),
            # A default may name an entity that is no longer than its reference.
            ('default reference', lambda n: make(f'<!ENTITY nb "{"v" * n}"><!ATTLIST p a CDATA "&nb;">', '<p/>'), 4, 5),
            # A document of n bytes may grow by 4 KiB, or by 4n while that is under 64 KiB.
            ('4 KiB text', lambda n: make('<!ENTITY a "' + 'v' * 515 + '">', '&a;' * n), 8, 9),
            ('4 KiB defaults', lambda n: make(f'<!ATTLIST p ab CDATA "{"v" * n}">', '<p/>' * 9), 518, 519),
            ('short text', lambda n: make(entity, '&a;' * n), 4, 5),
            ('short attribute', lambda n: make(entity, '<p title="' + '&a;' * n + '"/>'), 4, 5),
            ('64 KiB text', lambda n: make(entity, '&a;' * n, 20000), 65, 66),
            ('long attribute', lambda n: make(entity, '<p title="' + '&a;' * n + '"/>', 50000), 102, 103),
            # 64 empty defaults add 64 attributes for every four bytes.
            ('empty defaults', lambda n: make(defaults(64), '<p/>' * n), 256, 257),
            ('long empty defaults', lambda n: make(defaults(64), '<p/>' * n, 100000), 319, 320),
            ('long default name', lambda n: make(defaults(1, name='n' * 500), '<p/>' * n), 9, 10),
            ('markup in an entity', lambda n: make('<!ENTITY a "' + "<b t='1234567890'/>" * 50 + '">', '&a;' * n), 4, 5),
        ):
            for size, safe in ((accepted, True), (refused, False)):
                raw = build(size).encode()
                # Newer Expat builds add a check of their own to read-aloud. Compare the shared limits.
                with (self.subTest(case=case, size=size),
                      patch.object(norn_epub_xml_safety, '_tighten_expat_amplification')):
                    if safe:
                        norn_epub_xml_safety._validate_raw_xml_entities(raw, 'nav.xhtml')
                        epub_package.parse_epub_xml(raw, 'nav.xhtml')
                    else:
                        with self.assertRaises(norn_epub_xml_safety.UnsafeXmlEntityError):
                            norn_epub_xml_safety._validate_raw_xml_entities(raw, 'nav.xhtml')
                        self.assert_dtd_refused(raw)

    def test_growth_limit_counts_utf8_bytes_for_every_script(self):
        # Every value takes 240 bytes. The 40,000 filler bytes set the limit.
        for value in ('Y' * 240, 'Я' * 120, '章' * 80, '\U0001F600' * 60):
            for declaration, use in ((f'<!ENTITY a "{value}">', '&a;'), (f'<!ATTLIST p t CDATA "{value}">', '<p/>')):
                page = f'<!DOCTYPE html [{declaration}]><html>{"x" * 40000}%s</html>'
                with self.subTest(value=value[0], use=use):
                    self.assert_dtd_kept((page % (use * 348)).encode())
                    self.assert_dtd_refused((page % (use * 349)).encode())
                    # The limit stays the same if a damaged byte forces the byte view.
                    damaged = b'<!-- \xe9 -->' + (page % (use * 348)).encode()
                    self.assertIsNotNone(epub_package.parse_epub_xhtml_chapter(damaged))
                    self.assert_dtd_refused(b'<!-- \xe9 -->' + (page % (use * 349)).encode())
        # This reference takes six bytes, so a default may expand it to six.
        page = '<!DOCTYPE html [<!ENTITY éé "%s"><!ATTLIST p t CDATA "&éé;">]><html/>'
        self.assert_dtd_kept((page % ('v' * 6)).encode())
        self.assert_dtd_refused((page % ('v' * 7)).encode())

    def test_growth_limit_counts_utf8_bytes_of_latin_1_and_windows_1252(self):
        value = b'<!DOCTYPE html [<!ENTITY a "%b">]><html>&a;</html>'
        default = b'<!DOCTYPE html [<!ATTLIST p t CDATA "%b">]><html><p/></html>'
        reference = b'<!DOCTYPE html [<!ENTITY e "%b"><!ATTLIST p t CDATA "&e;">]><html><p/></html>'
        growth = b'<!DOCTYPE html [<!ENTITY a "%b">]><html>' + b'x' * 40000 + b'&a;' * 348 + b'</html>'
        # A Latin-1 letter takes two bytes in UTF-8, and the Windows-1252 euro sign takes three.
        for codec, char, page, accepted, refused in (
            (b'iso-8859-1', b'\xe9', value, 2048, 2049), (b'cp1252', b'\x80', value, 1365, 1366),
            (b'iso-8859-1', b'\xe9', default, 32768, 32769), (b'cp1252', b'\x80', default, 21845, 21846),
            (b'iso-8859-1', b'\xe9', reference, 1, 2), (b'cp1252', b'\x80', reference, 1, 2),
            (b'iso-8859-1', b'\xe9', growth, 120, 121), (b'cp1252', b'\x80', growth, 80, 81),
        ):
            head = b'<?xml version="1.0" encoding="' + codec + b'"?>'
            with self.subTest(codec=codec, page=page[16:40], size=refused):
                self.assert_dtd_kept(head + page % (char * accepted))
                self.assert_dtd_refused(head + page % (char * refused))
                with self.assertRaises(alignment.EpubMarkupRefusal):
                    epub_package.parse_epub_xml(head + page % (char * refused), package=True)

    def test_every_single_byte_codec_counts_its_utf8_bytes(self):
        # Expat reads a declared single-byte codec through a table of 256 characters.
        # It refuses a table in which ASCII bytes move or a high byte is an ASCII character.
        decode, tested = nanahoshi_epub_text_decode, set()
        for module in pkgutil.iter_modules(encodings.__path__):
            if decode.is_unusable_epub_codec(module.name):
                continue
            name = codecs.lookup(module.name).name
            table = bytes(range(256)).decode(name, 'replace')
            if (name in tested or len(table) != 256 or table[:128].encode() != bytes(range(128))
                    or min(table[128:]) < '\x80'):
                continue
            size, byte = max(((len(char.encode()), number) for number, char in enumerate(table)
                              if number > 127 and char != '\ufffd'), default=(0, 0))
            if not size:
                continue
            tested.add(name)
            head = f'<?xml version="1.0" encoding="{name}"?>'.encode()
            for page, limit in ((b'<!DOCTYPE r [<!ENTITY a "%b">]><r>&a;</r>', decode._MAX_DTD_ENTITY_VALUE_BYTES),
                                (b'<!DOCTYPE r [<!ATTLIST r t CDATA "%b">]><r/>', decode._MAX_DTD_EXPANSION_BYTES)):
                with self.subTest(codec=name, limit=limit):
                    count = limit // size
                    root = alignment.parse_epub_tree(head + page % (bytes([byte]) * count))
                    self.assertEqual(table[byte] * count, root.text or root.get('t'))
                    with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'DTD'):
                        alignment.parse_epub_tree(head + page % (bytes([byte]) * (count + 1)))
        self.assertLessEqual({'iso8859-1', 'cp1252', 'cp1251', 'iso8859-15', 'koi8-r', 'mac-roman'}, tested)

    def test_a_legacy_page_that_cannot_grow_is_not_decoded_again(self):
        decode, head = nanahoshi_epub_text_decode, b'<?xml version="1.0" encoding="cp1252"?>'
        with patch.object(decode, '_decode_epub_markup_text', side_effect=AssertionError('extra decode')):
            for page in (b'<html>\x80</html>', b'<!DOCTYPE html [<!ENTITY nbsp "&#160;">]><html>&nbsp;</html>'):
                with self.subTest(page=page):
                    decode.check_epub_xml_dtd(head + page)

    def test_byte_view_counts_a_numeric_reference_as_its_character(self):
        # The damaged comment forces the byte view. A reference can name one of its letters.
        letter, entity = b'&#x0410;', b'<!DOCTYPE html [<!ENTITY a "%b">]><html>&a;</html>'
        default = b'<!DOCTYPE html [<!ATTLIST p t CDATA "%b">]><html>%b</html>'
        for case, build, accepted, refused, same_as_read_aloud in (
            ('value', lambda n: entity % (letter * n), 2048, 2049, True),
            ('value with source bytes', lambda n: entity % (letter * 1000 + b'\xe9' * n), 2096, 2097, False),
            ('default', lambda n: default % (letter * n, b''), 32768, 32769, True),
            ('repeated default', lambda n: default % (letter * 100, b'<p/>' * n), 24, 25, True),
            ('name', lambda n: b'<!DOCTYPE html [<!ENTITY \xe9\xe9 "%b"><!ATTLIST p t CDATA "&\xe9\xe9;">]><html/>'
             % (b'v' * n), 4, 5, False),
        ):
            for size, safe in ((accepted, True), (refused, False)):
                raw = b'<!-- \xe9 -->' + build(size)
                with self.subTest(case=case, size=size):
                    if safe:
                        nanahoshi_epub_text_decode.check_epub_xml_dtd(raw)
                    else:
                        self.assert_dtd_refused(raw)
                    if same_as_read_aloud:
                        with contextlib.nullcontext() if safe else self.assertRaises(
                                norn_epub_xml_safety.UnsafeXmlEntityError):
                            norn_epub_xml_safety._validate_raw_xml_entities(raw)

    def test_large_attribute_growth_stops_early(self):
        names = [chr(code) for code in (*range(65, 91), *range(97, 123), 95, *range(0xE0, 0xEB))]
        empty = '<!ATTLIST p ' + ' '.join(f'{name} CDATA ""' for name in names) + '>'
        damaged = b'<?xml version="1.0" encoding="utf-8"?><!-- \xe9 -->'
        for case, raw in (
            ('empty defaults', f'<!DOCTYPE html [{empty}]><html>{"<p/>" * 100000}</html>'.encode()),
            ('damaged comment', damaged + b'<!DOCTYPE html [<!ENTITY a "' + b'A' * 4000 + b'">]><html><p title="'
             + b'&a;' * 9000 + b'"/></html>'),
        ):
            with self.subTest(case=case):
                tracemalloc.start()
                try:
                    self.assert_dtd_refused(raw)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                # The parent needed 231 MiB and 34 MiB for the chapter alone.
                self.assertLess(peak, 4 * 1024**2)

    def test_dtd_checks_release_their_parsers(self):
        handlers = ('StartDoctypeDeclHandler', 'EndDoctypeDeclHandler', 'EntityDeclHandler', 'AttlistDeclHandler',
                    'StartElementHandler', 'CharacterDataHandler')
        create = nanahoshi_epub_text_decode.expat.ParserCreate
        made = []
        for case, body, refused in (('read', '&a;', False), ('refused', '&a;' * 99, True), ('malformed', '<b>', False)):
            made.clear()
            with patch.object(nanahoshi_epub_text_decode.expat, 'ParserCreate',
                              side_effect=lambda *args: made.append(create(*args)) or made[-1]):
                try:
                    nanahoshi_epub_text_decode.check_epub_xml_dtd(
                        f'<!DOCTYPE a [<!ENTITY a "{"a" * 1000}"><!ATTLIST b c CDATA "">]><a>{body}</a>'.encode())
                    raised = False
                except alignment.EpubMarkupRefusal:
                    raised = True
            with self.subTest(case=case):
                self.assertEqual(refused, raised)
                self.assertEqual([[None] * 6], [[getattr(parser, name) for name in handlers] for parser in made])
        # Without a default, the scan ends at the root element.
        self.assertTrue(nanahoshi_epub_text_decode._scan_epub_dtd(b'<!DOCTYPE a [<!ENTITY a "letters">]><a><', None))
        guard = alignment.EpubNamespaceGuard()
        guard.parser.StartDoctypeDeclHandler = print
        guard.close()
        self.assertIsNone(guard.parser.StartDoctypeDeclHandler)

    def test_numeric_reference_conversion_and_visible_spans_are_bounded(self):
        decode = nanahoshi_epub_text_decode
        for prefix, digits, expected in (
            ('', '9' * 4500, None), ('x', 'f' * 4500, None),
            ('', '0' * 4500 + '65', 'A'), ('x', '0' * 4500 + '41', 'A'),
            ('', '1114111', chr(0x10FFFF)), ('x', '10FFFF', chr(0x10FFFF)),
            ('', '1114112', None), ('x', '110000', None), ('x', 'D800', None),
            ('', '10000000', None), ('x', '1000000', None), ('', '0000', '\0'),
        ):
            ref = f'&#{prefix}{digits};'
            with self.subTest(ref=ref[:20]), patch.object(decode, 'int', wraps=int, create=True) as convert:
                text, spans = decode._decode_xml_visible_chars(ref + '&amp;', decode._XML_NAMED_ENTITIES)
                self.assertEqual((expected if expected is not None else ref) + '&', text)
                self.assertEqual((len(ref), len(ref) + 5), spans[-1])
                self.assertEqual([(0, len(ref))] if expected is not None else
                                 [(i, i + 1) for i in range(len(ref))], spans[:-1])
                for call in convert.call_args_list:
                    self.assertLessEqual(len(call.args[0]), 6 if prefix else 7)
                # The byte-level declaration reader uses the same bounded captures.
                numeric = decode._XML_NUMERIC_CHAR_REF_RE.fullmatch(ref.encode())
                if len(digits.lstrip('0')) > (6 if prefix else 7):
                    self.assertIsNone(numeric)
                else:
                    self.assertEqual((digits.lstrip('0') or '0').encode(), numeric[1] or numeric[2])

    def test_mixed_windows_navigation_keeps_long_references(self):
        for ref in (b'&#' + b'9' * 4500 + b';', b'&#x' + b'f' * 4500 + b';',
                    b'&#' + b'0' * 4500 + b'65;', b'&#x' + b'0' * 4500 + b'41;'):
            for site in ('cdata', 'comment', 'paragraph', 'declaration'):
                if site in ('paragraph', 'declaration') and b'000' not in ref:
                    continue  # Out-of-range references are not legal XML outside literal text.
                with self.subTest(ref=ref[:6], site=site):
                    text = 'А'.encode() + b' ' + ref
                    subset = b''
                    if site == 'cdata':
                        text = b'<![CDATA[' + text + b']]>'
                    elif site == 'comment':
                        text = b'<!-- ' + text + b' -->'
                    elif site == 'declaration':
                        subset = b'<!DOCTYPE html [<!ENTITY az "' + ref + b'">]>'
                        text = b'&az; ' + 'А'.encode()
                    raw = (b'<?xml version="1.0" encoding="windows-1251"?>' + subset
                           + b'<html><body><p>' + text + b'</p><p>\xcf\xf0</p></body></html>')
                    # HTMLParser can convert the same reference during the encoding check.
                    with patch.object(html, 'int', wraps=int, create=True) as convert:
                        self.assertEqual((raw, []), alignment.get_epub_navigation_import_bytes(raw, 'nav.xhtml'))
                        self.assertEqual(raw, alignment.get_epub_navigation_export_bytes(raw, 'nav.xhtml'))
                    for call in convert.call_args_list:
                        self.assertLess(len(call.args[0]), 640)


class NamespaceStackDosTests(unittest.TestCase):
    """Issue #4162 defect 2: quadratic memory and CPU growth in cut_xml_subtrees."""

    def test_4000_nested_xmlns_uses_linear_memory(self):
        depth = 4000
        opens = ''.join(f'<d xmlns:p{i}="urn:p{i}">' for i in range(depth))
        xml = opens + 'hello' + '</d>' * depth
        tracemalloc.start()
        try:
            t0 = time.perf_counter()
            cut = alignment.cut_xml_subtrees(xml)
            dt = time.perf_counter() - t0
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(xml, cut.visible)
        self.assertTrue(cut.visible_text_remains)
        self.assertLess(
            peak, 25 * 1024 * 1024,
            f'expected linear memory (<25 MB), peaked at {peak / (1024 * 1024):.1f} MB')
        self.assertLess(dt, 2.0)

    def test_namespace_shadowing_rebinding_and_unbinding_parity(self):
        xhtml = 'http://www.w3.org/1999/xhtml'
        xml = (
            f'<root xmlns="{xhtml}" xmlns:a="urn:outer">'
            '<div hidden="">gone-xhtml</div>'
            '<foreign xmlns="urn:foreign" xmlns:a="urn:inner">'
            '<item hidden="">kept-foreign</item>'
            '<a:node hidden="">kept-inner-prefix</a:node>'
            f'<x:box xmlns:x="{xhtml}" hidden="">gone-prefixed-xhtml</x:box>'
            '<unbound xmlns=""><span hidden="">kept-unbound</span></unbound>'
            '</foreign>'
            '<div hidden="">gone-restored-xhtml</div>'
            '<p>kept-visible</p>'
            '</root>'
        )
        cut = alignment.cut_xml_subtrees(xml)
        self.assertNotIn('gone-xhtml', cut.visible)
        self.assertNotIn('gone-prefixed-xhtml', cut.visible)
        self.assertNotIn('gone-restored-xhtml', cut.visible)
        self.assertIn('kept-foreign', cut.visible)
        self.assertIn('kept-inner-prefix', cut.visible)
        self.assertIn('kept-unbound', cut.visible)
        self.assertIn('kept-visible', cut.visible)
        self.assertTrue(cut.saw_hidden)
        self.assertTrue(cut.hidden_text_removed)
        self.assertTrue(cut.visible_text_remains)

        # Popping a newly introduced prefix binding must restore absence (""),
        # not leave a non-string sentinel that breaks null-namespace skipping.
        xhtml_ns_doc = (
            f'<html xmlns="{xhtml}"><body>'
            '<span xmlns:p="urn:tmp"/>'
            '<p:script>drop-me</p:script><p>ok</p></body></html>'
        )
        cut_no_ns = alignment.cut_xml_subtrees(xhtml_ns_doc, skip_tags=('script',))
        self.assertNotIn('drop-me', cut_no_ns.visible)
        self.assertIn('<p>ok</p>', cut_no_ns.visible)


class NamespaceExpansionDosTests(unittest.TestCase):
    """Issue #4192: a long namespace URI multiplied by many short names."""

    LONG = 'u' * 1001

    def assert_refused(self, markup, **options):
        with self.assertRaisesRegex(alignment.EpubMarkupRefusal, "namespace names.*'a.opf'"):
            alignment.parse_epub_tree(markup, 'a.opf', **options)

    def test_every_way_to_declare_a_long_uri_is_refused(self):
        half = 'u' * 501
        cases = {
            'default': f'<r xmlns="{self.LONG}"/>',
            'prefix': f'<p:r xmlns:p="{self.LONG}"/>',
            'attribute': f'<r p:a="" xmlns:p="{self.LONG}"/>',
            'nested': f'<r xmlns="u"><b/><c><d xmlns="{self.LONG}"/></c></r>',
            'entity': f'<!DOCTYPE r [<!ENTITY u "{half}">]><r xmlns="&u;&u;"/>',
            'dtd_default': f'<!DOCTYPE r [<!ATTLIST r xmlns CDATA "{self.LONG}">]><r/>',
            'inside_entity': f"<!DOCTYPE r [<!ENTITY e '<b xmlns=\"{self.LONG}\"/>'>]><r>&e;</r>",
        }
        for label, markup in cases.items():
            for encoding in ('utf-8', 'utf-8-sig', 'utf-16'):
                with self.subTest(case=label, encoding=encoding):
                    self.assert_refused(markup.encode(encoding))
            with self.subTest(case=label, encoding='text'):
                self.assert_refused(markup)
        with self.subTest(case='explicit encoding'):
            self.assert_refused(f'<r a="\xe9" xmlns="{self.LONG}"/>'.encode('iso-8859-1'), encoding='iso-8859-1')

    def test_a_uri_at_the_limit_is_read(self):
        uri = self.LONG[1:]
        root = alignment.parse_epub_tree(f'<r xmlns="{uri}"/>')
        self.assertEqual(f'{{{uri}}}r', root.tag)
        # This attribute only looks like a declaration.
        self.assertEqual(['xmlnsa'], list(alignment.parse_epub_tree(f'<r xmlnsa="{self.LONG}"/>').attrib))
        # The caller's encoding reaches both parsers.
        root = alignment.parse_epub_tree('<r a="\xe9"/>'.encode('iso-8859-1'), encoding='iso-8859-1')
        self.assertEqual('\xe9', root.get('a'))

    def test_different_expanded_names_share_one_limit(self):
        # {u}r, {u}b, {u}ccc and {vv}x take 2 + 2 + 4 + 3 characters. The
        # repeated b, the plain attribute and the unbound d add nothing.
        markup = ('<r xmlns="u"><b/><b plain=""/><ccc xmlns:p="vv" p:x=""><p:x p:x=""/></ccc>'
                  '<d xmlns=""/><b/></r>')
        with patch.object(nanahoshi_epub_text_decode, 'EPUB_MAX_EXPANDED_NAME_CHARS', 11):
            self.assertEqual(7, len(list(alignment.parse_epub_tree(markup).iter())))
        with patch.object(nanahoshi_epub_text_decode, 'EPUB_MAX_EXPANDED_NAME_CHARS', 10):
            self.assert_refused(markup)
        # xml:lang always has a namespace, also without a declaration.
        with patch.object(nanahoshi_epub_text_decode, 'EPUB_MAX_EXPANDED_NAME_CHARS', 39):
            self.assert_refused('<r xml:lang="en"/>')
            self.assertEqual('r', alignment.parse_epub_tree('<r lang="en"/>').tag)

    def test_short_uris_cannot_add_up_without_a_limit(self):
        uri = 'u' * 1000
        tags = ''.join(f'<n{i}/>' for i in range(4200))
        attributes = ' '.join(f'p:n{i}=""' for i in range(4200))
        self.assert_refused(f'<r xmlns="{uri}">{tags}</r>')
        self.assert_refused(f'<r xmlns:p="{uri}" {attributes}/>')
        # The names alone never count: this page has no namespace.
        self.assertEqual(4200, len(alignment.parse_epub_tree(f'<r>{tags}</r>')))

    def test_standard_namespaces_build_the_same_tree_as_elementtree(self):
        page = (
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="en">'
            '<head><title>T</title></head><body epub:type="bodymatter"><p class="x">One &amp; two</p>'
            '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">'
            '<image xlink:href="a.png"/></svg>'
            '<m:math xmlns:m="http://www.w3.org/1998/Math/MathML"><m:mi>x</m:mi></m:math><p/></body></html>')
        package = (
            '<package xmlns="http://www.idpf.org/2007/opf"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/" '
            'xmlns:opf="http://www.idpf.org/2007/opf"><dc:creator opf:role="aut">A</dc:creator></metadata></package>')
        ncx = '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap><navPoint id="a"/></navMap></ncx>'
        for markup in (page, package, ncx, page.encode('utf-16'), b'<?xml version="1.0" encoding="iso-8859-1"?>'
                       + page.replace('two', 'caf\xe9').encode('iso-8859-1')):
            with self.subTest(markup=markup[:40]):
                self.assertEqual(ET.tostring(ET.fromstring(markup)),
                                 ET.tostring(alignment.parse_epub_tree(markup)))

    def test_parse_errors_stay_the_same(self):
        for markup in ('', '<r>', '<r><p:a/></r>', '<r a="" a=""/>', '<a:b:c xmlns:a="u"/>', '<r>\ud800</r>',
                       b'<?xml version="1.0" encoding="x-unknown"?><r/>',
                       b'<?xml version="1.0" encoding="shift_jis"?><r/>',
                       b'<?xml version="1.0" encoding="ascii"?><r>\xe9</r>'):
            with self.subTest(markup=markup):
                with self.assertRaises(Exception) as expected:
                    ET.fromstring(markup)
                with self.assertRaises(type(expected.exception)) as actual:
                    alignment.parse_epub_tree(markup)
                self.assertEqual(str(expected.exception), str(actual.exception))

    def test_finished_guard_is_freed_without_the_cycle_collector(self):
        # A book has hundreds of members, and each parser keeps its last buffer.
        import gc
        import weakref
        import norn_readaloud_markup
        made = []

        class RecordedGuard(alignment.EpubNamespaceGuard):
            def __init__(self, *args):
                super().__init__(*args)
                made.append(weakref.ref(self))

        gc.disable()
        self.addCleanup(gc.enable)
        with patch.object(nanahoshi_epub_text_decode, 'EpubNamespaceGuard', RecordedGuard), \
                patch.object(norn_readaloud_markup, 'EpubNamespaceGuard', RecordedGuard):
            alignment.parse_epub_tree('<r/>')
            norn_readaloud_markup._svg_has_text(io.BytesIO(b'<svg/>'))
        self.assertEqual([None, None], [guard() for guard in made])

    def test_stopped_guard_is_freed_without_the_cycle_collector(self):
        # The SVG reader feeds the guard in parts, so an error can come before its last part.
        import gc
        import weakref
        import norn_readaloud_markup
        made = []

        class RecordedGuard(alignment.EpubNamespaceGuard):
            def __init__(self, *args):
                super().__init__(*args)
                made.append(weakref.ref(self))

        filler = b'<svg><!--' + b' ' * 200_000 + b'-->'
        cancelled = iter((False, True))
        cases = {
            'cancelled': (filler, {'cancel_check': lambda: next(cancelled)}),
            'byte limit': (filler, {'max_bytes': 100_000}),
            'malformed': (b'<svg><a></svg>', {}),
            'cut off': (b'<svg>', {}),
            'undefined entity': (b'<!DOCTYPE svg SYSTEM "x"><svg>&nbsp;</svg>', {}),
            'unreadable codec': (b'<?xml version="1.0" encoding="shift_jis"?><svg/>', {}),
            'namespace names': (f'<svg xmlns="{self.LONG}"/>'.encode(), {}),
        }
        gc.disable()
        self.addCleanup(gc.enable)
        with patch.object(norn_readaloud_markup, 'EpubNamespaceGuard', RecordedGuard):
            for case, (markup, options) in cases.items():
                made.clear()
                refused = False
                # assertRaises clears the frames of the error, so it would hide a leak.
                try:
                    norn_readaloud_markup._svg_has_text(io.BytesIO(markup), **options)
                except (ValueError, ET.ParseError):
                    refused = True
                with self.subTest(case=case):
                    self.assertTrue(refused)
                    self.assertEqual([None], [guard() for guard in made])
        guard = alignment.EpubNamespaceGuard()
        handlers = ('StartElementHandler', 'EndElementHandler', 'EntityDeclHandler', 'AttlistDeclHandler')
        for name in handlers:
            setattr(guard.parser, name, print)
        guard.close()
        self.assertEqual([None] * 4, [getattr(guard.parser, name) for name in handlers])

    def test_every_epub_tree_reader_applies_the_limit(self):
        import epub_package
        page = f'<html xmlns="{self.LONG}"><body><nav/></body></html>'
        navigation = nanahoshi_epub_navigation_text
        gbk = b'<?xml version="1.0" encoding="gbk"?>' + page.encode()
        readers = {
            'package': lambda: epub_package.parse_epub_xml(page.encode(), 'a.opf', package=True),
            'utf-8 mark': lambda: epub_package.parse_epub_xml(page.encode('utf-8-sig'), 'a.opf', package=True),
            'utf-16 mark': lambda: epub_package.parse_epub_xml(page.encode('utf-16'), 'a.opf', package=True),
            'chapter': lambda: epub_package.parse_epub_xhtml_chapter(page.encode(), 'a.opf'),
            'multibyte chapter': lambda: epub_package.parse_epub_xhtml_chapter(gbk, 'a.opf'),
            'legacy navigation': lambda: navigation._is_legacy_navigation_structure_readable(gbk),
            'visible navigation': lambda: navigation._get_visible_navigation_root(page),
        }
        for label, read in readers.items():
            with self.subTest(reader=label), self.assertRaisesRegex(
                    alignment.EpubMarkupRefusal, 'namespace names'):
                read()
        # A decoded retry keeps its first parse error, and never builds the tree.
        retried = (b'<?xml version="1.0" encoding="iso-2022-jp"?><!-- '
                   + '\u5c3e'.encode('iso-2022-jp') + b' -->' + page.encode())
        with patch.object(ET, 'fromstring', wraps=ET.fromstring) as build, self.assertRaises(ET.ParseError):
            epub_package.parse_epub_xhtml_chapter(retried, 'a.opf')
        self.assertEqual(1, build.call_count)


class PackageNamespaceDosTests(unittest.TestCase):
    """Issue #4430: EbookLib keeps one expanded name for each metadata attribute."""

    LONG = 'u' * 100_000
    CREATORS = '<dc:creator p:a="x">A</dc:creator>' * 1200
    # Expat stops at each of these. lxml repairs it, or never sees a mistake, and reads on.
    EXPAT_STOPS = {
        'undefined entity': '<dc:rights>&nope;</dc:rights>',
        'repeated attribute': '<dc:rights id="r" id="r"/>',
        'name from XML 1.0 fifth edition': '<dc:rights><\U00010000/></dc:rights>',
        'bare less-than sign': '<dc:rights>1 < 2</dc:rights>',
    }

    def make_epub(self, metadata='', *, attributes='', prolog='', change=None, **members):
        files = {
            'container': '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
                         '<rootfile full-path="book.opf" media-type="application/oebps-package+xml"/>'
                         '</rootfiles></container>',
            'package': '<?xml version="1.0" encoding="utf-8"?>' + prolog
                       + f'<package xmlns="http://www.idpf.org/2007/opf" version="3.0"{attributes}>'
                       '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Synthetic</dc:title>'
                       f'{metadata}</metadata><manifest>'
                       '<item id="c" href="c.xhtml" media-type="application/xhtml+xml"/>'
                       '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
                       '</manifest><spine toc="ncx"><itemref idref="c"/></spine></package>',
            'ncx': '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap/></ncx>',
            'chapter': '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Prose.</p></body></html>',
        }
        files.update(members)
        if 'nav' in files:
            files['package'] = files['package'].replace(
                '</manifest>', '<item id="nav" href="nav.xhtml" properties="nav" '
                               'media-type="application/xhtml+xml"/></manifest>')
        if change is not None:
            files['package'] = change(files['package'])
        output = io.BytesIO()
        with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
            for key, name in (('container', 'META-INF/container.xml'), ('package', 'book.opf'),
                              ('ncx', 'toc.ncx'), ('chapter', 'c.xhtml'), ('nav', 'nav.xhtml')):
                if key in files:
                    archive.writestr(name, files[key])
        return output.getvalue()

    def load(self, raw):
        return ' '.join(alignment.load_epub(io.BytesIO(raw)).split())

    def get_peak(self, call):
        """Return the peak of traced memory while ``call`` runs, in MiB."""
        tracemalloc.start()
        try:
            call()
            return tracemalloc.get_traced_memory()[1] / 1024**2
        finally:
            tracemalloc.stop()

    def assert_refused(self, raw, member='book.opf'):
        self.load(self.make_epub())  # Imports are not part of the measurement.
        for read in (alignment.load_epub, alignment.read_epub_book):
            with self.subTest(read=read.__name__):
                def refuse(read=read):
                    with self.assertRaisesRegex(alignment.EpubMarkupRefusal, f'namespace names.*{member!r}'):
                        read(io.BytesIO(raw))
                self.assertLess(self.get_peak(refuse), 8)

    def test_long_uri_in_the_metadata_is_refused_with_little_memory(self):
        declared = f' xmlns:p="{self.LONG}"'
        packages = {
            'attribute': (self.CREATORS, {}),
            'meta': ('<meta name="n" content="c" p:a=""/>' * 1200, {}),
            'utf-16': (self.CREATORS, {'change': lambda text: text.replace('utf-8', 'utf-16').encode('utf-16')}),
            # Expat cannot read this encoding at all.
            'shift_jis': (self.CREATORS, {'change': lambda text: text.replace('utf-8', 'shift_jis')}),
            'line before the declaration': (self.CREATORS, {'change': lambda text: '\n' + text}),
            **{label: (stop + self.CREATORS, {}) for label, stop in self.EXPAT_STOPS.items()},
        }
        for label, (metadata, options) in packages.items():
            with self.subTest(package=label):
                self.assert_refused(self.make_epub(metadata, attributes=declared, **options))

    def test_long_uri_declared_on_each_metadata_child_is_refused(self):
        child = f'<dc:creator xmlns:p="{"u" * 5000}" p:a="" p:b="">A</dc:creator>'
        self.assert_refused(self.make_epub(child * 400))
        self.assert_refused(self.make_epub(self.EXPAT_STOPS['undefined entity'] + child * 400))

    def test_repeated_names_add_up_with_a_uri_inside_the_length_limit(self):
        # The names are equal, so the limit on different names does not see them.
        declared = f' xmlns:p="{"u" * nanahoshi_epub_text_decode.EPUB_MAX_NAMESPACE_URI_CHARS}"'
        self.assertEqual('Prose.', self.load(self.make_epub(self.CREATORS, attributes=declared)))
        self.assert_refused(self.make_epub(self.CREATORS * 2, attributes=declared))
        # EbookLib would keep 19 MB for this package, so the check has to come first.
        self.assert_refused(self.make_epub(self.CREATORS * 16, attributes=declared))
        one_child = '<dc:creator %s/>' % ' '.join(f'p:a{index}=""' for index in range(4200))
        self.assert_refused(self.make_epub(self.EXPAT_STOPS['undefined entity'] + one_child, attributes=declared))

    def test_many_declarations_are_not_copied_for_each_metadata_child(self):
        declared = ''.join(f' xmlns:n{index}="u"' for index in range(2000))
        self.assertEqual('Prose.', self.load(self.make_epub('<meta/>' * 100, attributes=declared)))
        self.assert_refused(self.make_epub('<meta/>' * 2200, attributes=declared))

    def test_metadata_budget_is_exact(self):
        from ebooklib.utils import parse_string
        # Each declaration in scope adds its prefix, its URI and 1: ``u`` 2, ``p`` 7 and
        # ``q`` 3. The longest URI has 5 characters, and an element adds that length once
        # more than it has attributes: a = 9 + 3 * 5, b = 12 + 5, c = 8 + 5. The comment
        # and the instruction add nothing.
        metadata = parse_string(
            '<m xmlns="u" xmlns:p="vvvvv"><a p:x="" y=""/><!--c--><?i i?>'
            '<b xmlns:q="w"/><c xmlns=""/></m>').getroot()
        limit = 'EPUB_MAX_EXPANDED_NAME_CHARS'
        with patch.object(nanahoshi_epub_text_decode, limit, 54):
            alignment.check_epub_metadata_names(metadata, 'a.opf')
        with patch.object(nanahoshi_epub_text_decode, limit, 53), \
                self.assertRaisesRegex(alignment.EpubMarkupRefusal, "namespace names.*'a.opf'"):
            alignment.check_epub_metadata_names(metadata, 'a.opf')

        # The check itself also stops at the limit, because it reads the map of each child.
        def children():
            yield metadata[0]
            self.fail('The check read a child after the limit.')
        with patch.object(nanahoshi_epub_text_decode, limit, 23), \
                self.assertRaises(alignment.EpubMarkupRefusal):
            alignment.check_epub_metadata_names(children())

    def test_long_uri_is_refused_before_lxml_reads_the_member(self):
        from ebooklib import utils
        long_attribute = f' xmlns:p="{self.LONG}"'

        def mark(text):
            # The mark says UTF-8, and Expat cannot read the declared encoding.
            return text.replace('"utf-8"', '"shift_jis"').encode('utf-8-sig')
        cases = {
            'container': ('META-INF/container.xml', self.make_epub(container=f'<container{long_attribute}/>')),
            'package': ('book.opf', self.make_epub(attributes=long_attribute)),
            'package with a UTF-8 mark': ('book.opf', self.make_epub(attributes=long_attribute, change=mark)),
        }
        reader_module = sys.modules[alignment.epub.EpubReader.__module__]
        for label, (member, raw) in cases.items():
            parsed = []

            def record(markup, parsed=parsed):
                parsed.append(markup)
                return utils.parse_string(markup)

            with self.subTest(case=label), patch.object(alignment, 'parse_string', record), \
                    patch.object(reader_module, 'parse_string', record):
                self.assert_refused(raw, member)
                self.assertTrue(parsed)
                self.assertFalse([name for name in parsed if self.LONG.encode() in name])

    def test_expat_does_not_expand_a_dtd_in_the_package(self):
        started = []

        class RecordedGuard(alignment.EpubNamespaceGuard):
            def _start_element(self, name, attributes):
                started.append(name)
                super()._start_element(name, attributes)

        entity = '<!DOCTYPE package [<!ENTITY e "<b/><b/>">]>'
        public = '<!DOCTYPE package PUBLIC "+//ISBN 0-9673008-1-9//DTD OEB 1.2 Package//EN" "oebpkg12.dtd">'
        with patch.object(nanahoshi_epub_text_decode, 'EpubNamespaceGuard', RecordedGuard):
            for prolog, reads_package in ((entity, False), (public, True)):
                with self.subTest(prolog=prolog):
                    started.clear()
                    self.assertEqual('Prose.', self.load(self.make_epub(prolog=prolog)))
                    self.assertIn('container', started)
                    self.assertEqual(reads_package, 'package' in started)
        # libxml2 applies attribute defaults itself. It cuts off this package, and
        # without its limit the metadata check would refuse it.
        default = f'<!DOCTYPE package [<!ATTLIST dc:creator xmlns:p CDATA "{self.LONG}" p:a CDATA "">]>'
        raw = self.make_epub('<dc:creator/>' * 1200, prolog=default)

        def refuse():
            with self.assertRaises(alignment.EpubMarkupRefusal):
                self.load(raw)
        self.assertLess(self.get_peak(refuse), 8)

    def test_long_uri_elsewhere_keeps_the_book_with_little_memory(self):
        declared = f' xmlns:p="{self.LONG}"'
        repeated = '<b p:a="x"/>' * 1200
        books = {
            'ncx': self.make_epub(ncx='<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"'
                                      f'{declared}><navMap>{repeated}</navMap></ncx>'),
            'chapter': self.make_epub(chapter='<html xmlns="http://www.w3.org/1999/xhtml"'
                                              f'{declared}><body><p>Prose.</p>{repeated}</body></html>'),
        }
        self.load(self.make_epub())
        for label, raw in books.items():
            with self.subTest(member=label):
                peak = self.get_peak(lambda raw=raw: self.assertEqual('Prose.', self.load(raw)))
                self.assertLess(peak, 8)

    def test_normal_and_recovered_metadata_stay_the_same(self):
        declared = (' xmlns:opf="http://www.idpf.org/2007/opf" xmlns:dcterms="http://purl.org/dc/terms/"'
                    ' xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"'
                    ' xmlns:calibre="http://calibre.kovidgoyal.net/2009/metadata"'
                    ' prefix="rendition: http://www.idpf.org/vocab/rendition/#" xml:lang="en"')
        metadata = (
            '<!--c--><dc:identifier id="i" opf:scheme="UUID">urn:x</dc:identifier>'
            '<dc:creator opf:role="aut" opf:file-as="B, A">A B</dc:creator>'
            '<dc:date xsi:type="dcterms:W3CDTF">2020</dc:date><dc:title xml:lang="fr">Titre</dc:title>'
            '<meta property="dcterms:modified">2020-01-01T00:00:00Z</meta>'
            '<meta property="rendition:layout">reflowable</meta><opf:meta name="cover" content="c"/>'
            '<meta name="calibre:series" content="S"/><dcterms:modified>2020</dcterms:modified>')
        cases = {'normal': '', **self.EXPAT_STOPS}
        for label, stop in cases.items():
            for encoding in ('utf-8', 'utf-8-sig', 'utf-16', 'shift_jis'):
                with self.subTest(case=label, encoding=encoding):
                    if encoding == 'shift_jis' and not stop.isascii():
                        continue

                    def encode(text, encoding=encoding):
                        return text.replace('"utf-8"', f'"{encoding.removesuffix("-sig")}"').encode(encoding)
                    raw = self.make_epub(stop + metadata, attributes=declared, change=encode)
                    self.assertEqual('Prose.', self.load(raw))
                    expected = alignment.epub.read_epub(io.BytesIO(raw)).metadata
                    self.assertEqual(expected, alignment.read_epub_book(io.BytesIO(raw)).metadata)
                    self.assertIn('http://purl.org/dc/elements/1.1/', expected)
        # Neither Python nor lxml knows this encoding name. lxml reads the package without it.
        raw = self.make_epub(metadata, attributes=declared, change=lambda text: text.replace('"utf-8"', '"x-unknown"'))
        self.assertEqual('Prose.', self.load(raw))

    def test_prefix_and_uri_have_a_length_limit_in_the_package(self):
        limit = nanahoshi_epub_text_decode.EPUB_MAX_NAMESPACE_URI_CHARS
        title = '<dc:title>Synthetic</dc:title>'
        # The place of the declaration, and a change to the package before that.
        places = {
            'package': ('<package', '', ''),
            'metadata': ('<metadata', '', ''),
            'metadata without children': ('<metadata', title, ''),
            'metadata child': ('<dc:title', '', ''),
            'manifest': ('<manifest', '', ''),
            'manifest of a package without metadata children': ('<manifest', title, ''),
        }
        # Expat stops at the repeated attribute, so only the checks of the lxml tree are left.
        for stop in ('', ' id="1" id="1"'):
            for label, (tag, old, new) in places.items():
                for declared in (' xmlns:{}="u"', ' xmlns:p="{}"'):
                    def make(size, stop=stop, tag=tag, old=old, new=new, declared=declared):
                        def change(text):
                            text = text.replace(old, new) if old else text
                            return text.replace(tag, tag + declared.format('n' * size), 1).replace(
                                '<package', f'<package{stop}', 1)
                        return self.make_epub(change=change)
                    with self.subTest(stop=stop, place=label, declared=declared):
                        self.assertEqual('Prose.', self.load(make(limit)))
                        self.assert_refused(make(limit + 1))

    def test_default_namespace_that_every_metadata_child_hides_is_refused(self):
        # EbookLib adds "meta" to this URI for each child, also when no child is in its scope.
        def change(text):
            text = text.replace('<package', '<package id="1" id="1"').replace(
                '<metadata', f'<o:metadata xmlns:o="http://www.idpf.org/2007/opf" xmlns="{self.LONG}"')
            return text.replace('</metadata>', '</o:metadata>').replace('<dc:title', '<dc:title xmlns="v"')
        self.assert_refused(self.make_epub('<o:meta xmlns="v"/>' * 10, change=change))

    def test_element_scope_is_measured_exactly(self):
        from ebooklib.utils import parse_string
        # The markup needs repair, and only some of its nodes can have a declaration.
        root = parse_string('<!--c--><a xmlns="" xmlns:qqqqqq="vvvvv" xmlns:p="u" id="1" id="1"><!--c--><?i i?>&nope;'
                            '<b xmlns="wwww" xmlns:p="xx"/><c>1 < 2</c></a>').getroot()
        found = {str(node.tag): alignment.check_epub_element_namespaces(node) for node in root.iter()}
        # a: '' 1, qqqqqq 12, p 3. b: the default 5, p 4, qqqqqq 12. The other nodes have no map.
        self.assertEqual({'a': (16, 5), '{wwww}b': (21, 5), 'c': (16, 5)},
                         {tag: size for tag, size in found.items() if size != (0, 0)})
        self.assertEqual(6, len(found))
        limit = 'EPUB_MAX_NAMESPACE_URI_CHARS'
        with patch.object(nanahoshi_epub_text_decode, limit, 6):
            alignment.check_epub_element_namespaces(root, 'a.opf')
        with patch.object(nanahoshi_epub_text_decode, limit, 5), \
                self.assertRaisesRegex(alignment.EpubMarkupRefusal, "namespace names.*'a.opf'"):
            alignment.check_epub_element_namespaces(root, 'a.opf')

    def test_copied_declarations_count_the_prefix_and_the_uri(self):
        size = nanahoshi_epub_text_decode.EPUB_MAX_NAMESPACE_URI_CHARS - 4
        declarations = {
            'uri': ''.join(f' xmlns:n{index}="{"u" * size}{index:04d}"' for index in range(500)),
            'prefix': ''.join(f' xmlns:{"n" * size}{index:04d}="u"' for index in range(500)),
        }
        for label, declared in declarations.items():
            for stop in ('', ' id="1" id="1"'):
                with self.subTest(declared=label, stop=stop):
                    # Each child copies about 0.5 million characters. The title is one more child.
                    fits = self.make_epub('<meta/>' * 6, attributes=declared + stop)
                    self.assertEqual('Prose.', self.load(fits))
                    self.assert_refused(self.make_epub('<meta/>' * 8, attributes=declared + stop))

    def test_many_ordinary_metadata_rows_are_read(self):
        # A read-along book has one duration for each chapter.
        declared = (' xmlns:opf="http://www.idpf.org/2007/opf" xmlns:dcterms="http://purl.org/dc/terms/"'
                    ' xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"')
        rows = ''.join(f'<meta property="media:duration" refines="#s{index}">0:00:01</meta>' for index in range(5000))
        raw = self.make_epub(rows, attributes=declared)
        self.assertEqual('Prose.', self.load(raw))
        self.assertEqual(alignment.epub.read_epub(io.BytesIO(raw)).metadata,
                         alignment.read_epub_book(io.BytesIO(raw)).metadata)

    def assert_opf_refused_before_parse(self, raw, reason):
        from ebooklib import utils
        from tools.fuzz import _common as common

        reader_module = sys.modules[alignment.epub.EpubReader.__module__]

        def parse(markup):
            self.assertNotIn(b'<package', markup[:256].replace(b'\0', b''))
            return utils.parse_string(markup)

        for read in (alignment.load_epub, alignment.read_epub_book, alignment._validate_epub_package_manifest_ids):
            with self.subTest(read=read.__name__), patch.object(alignment, 'parse_string', parse), \
                    patch.object(reader_module, 'parse_string', parse):
                with self.assertRaisesRegex(ValueError, reason):
                    try:
                        read(io.BytesIO(raw))
                    except ValueError as error:
                        self.assertTrue(common.is_expected_load_epub_value_error(error))
                        try:
                            raise ValueError(str(error))
                        except ValueError as wrong_site:
                            self.assertFalse(common.is_expected_load_epub_value_error(wrong_site))
                        raise

    def test_opf_byte_limit_precedes_both_package_parses(self):
        limit = 2 * 1024**2
        self.assertEqual('Prose.', self.load(self.make_epub(change=lambda xml: xml.ljust(limit))))
        oversized = self.make_epub(change=lambda xml: xml.ljust(limit + 1))
        self.assert_opf_refused_before_parse(oversized, 'package XML exceeds')

    def test_opf_read_checks_the_actual_byte_count(self):
        import epub_package

        raw = self.make_epub()

        def short_opf(source, member, size):
            if member.filename == 'book.opf':
                return b'<package/>'
            return alignment.read_epub_member_chunk(source, member, size)

        with patch.object(epub_package, 'read_epub_member_chunk', side_effect=short_opf) as read:
            self.assert_opf_refused_before_parse(raw, 'package XML exceeds the size limit or changed')
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            size = archive.getinfo('book.opf').file_size
        self.assertEqual('book.opf', read.call_args.args[1].filename)
        self.assertEqual(size + 1, read.call_args.args[2])

    def test_sigil_repair_is_checked_before_the_second_package_parse(self):
        raw = self.make_epub('<meta property="identifier" refines">"#pub-i">ID</meta>')
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            original = archive.read('book.opf')
        repaired = alignment.repair_sigil_opf_identifier(original)
        self.assertNotEqual(original, repaired)
        with patch.object(alignment, '_check_opf_names', wraps=alignment._check_opf_names) as check:
            alignment._validate_epub_package_manifest_ids(io.BytesIO(raw))
        self.assertEqual([original, repaired], [call.args[0] for call in check.call_args_list])

    def test_opf_guard_releases_handlers_on_success_recovery_and_refusal(self):
        for xml in (b'<package/>', b'<package>', f'<package xmlns:p="{self.LONG}"/>'.encode()):
            guard = alignment.EpubNamespaceGuard()
            with self.subTest(length=len(xml)), \
                    patch.object(nanahoshi_epub_text_decode, 'EpubNamespaceGuard', return_value=guard):
                if self.LONG.encode() in xml:
                    with self.assertRaises(alignment.EpubMarkupRefusal):
                        alignment._check_opf_names(xml, 'a.opf')
                else:
                    alignment._check_opf_names(xml, 'a.opf')
                self.assertIsNone(guard.parser.StartElementHandler)
                self.assertIsNone(guard.parser.EndElementHandler)

    def test_opf_attribute_limit_applies_before_recovery_and_on_each_element(self):
        attributes = ''.join(f' a{i}=""' for i in range(2048))
        fits = self.make_epub(f'<meta{attributes}/>')
        self.assertEqual('Prose.', self.load(fits))
        # Equals signs in a value or in character data are not attributes.
        self.assertEqual('Prose.', self.load(self.make_epub(
            f'<dc:rights id="{"=" * 3000}">{"=" * 66000}</dc:rights>')))
        for tag in ('meta ', 'metadata ', 'item ', 'package '):
            def change(xml, tag=tag):
                return xml.replace('<' + tag, f'<{tag}{attributes} extra="1" ', 1)
            with self.subTest(tag=tag):
                self.assert_opf_refused_before_parse(self.make_epub('<meta />', change=change),
                                                     'too many attributes')
        child = f'<meta{attributes} extra="1"/>'
        for label, options in (
                ('utf16', {'change': lambda xml: xml.replace('utf-8', 'utf-16').encode('utf-16')}),
                ('legacy', {'change': lambda xml: xml.replace('utf-8', 'shift_jis')}),
                ('repair', {'change': lambda xml: xml.replace('<package', '<package a="1" a="1"')}),
                ('dtd', {'prolog': '<!DOCTYPE package [<!ENTITY e "text">]>'})):
            with self.subTest(case=label):
                self.assert_opf_refused_before_parse(self.make_epub(child, **options), 'too many attributes')

    def test_opf_total_includes_the_manifest_and_spine(self):
        def make(count, repair):
            full, rest = divmod(count, 32)

            def row(width):
                return '<meta' + ''.join(f' a{i}=""' for i in range(width)) + '/>'

            # Make Expat stop after the many valid rows. Count those rows only once.
            stop = '<dc:rights>&unknown;</dc:rights>' if repair else ''
            return self.make_epub(row(32) * full + row(rest) + stop,
                                  change=lambda xml: xml.split('?>', 1)[1])

        # The package has 2 attributes, metadata 1, manifest items 6, spine and itemref 2.
        for repair in (False, True):
            with self.subTest(repair=repair):
                self.assertEqual('Prose.', self.load(make(65536 - 11, repair)))
                self.assert_opf_refused_before_parse(make(65536 - 10, repair), 'too many attributes')

    def test_metadata_ignores_non_elements_between_real_fields(self):
        before = '<dc:creator id="a">Ada</dc:creator>'
        after = '<dc:creator id="b">Bea</dc:creator><dc:title>Second</dc:title>'
        expected = alignment.read_epub_book(io.BytesIO(self.make_epub(before + after)))
        for node in ('<?i i?>', '&e;', '&unknown;', '<!--c--><?pi?>&e;<?end?>'):
            raw = self.make_epub(before + node + after, prolog='<!DOCTYPE package [<!ENTITY e "ignored">]>')
            with self.subTest(node=node):
                self.assertEqual('Prose.', self.load(raw))
                book = alignment.read_epub_book(io.BytesIO(raw))
                self.assertEqual(expected.metadata, book.metadata)
                self.assertEqual(['Ada', 'Bea'], [name for name, _ in book.get_metadata('DC', 'creator')])

    def test_metadata_removal_preserves_adjacent_fields_with_a_live_iterator(self):
        # ElementTree exposes the skipped sibling if we remove during iteration.
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True, insert_pis=True))
        root = ET.fromstring(
            '<package xmlns="http://www.idpf.org/2007/opf"><metadata>'
            '<?a?><?b?><meta id="a"/><!--c--><?d?><meta id="b"/></metadata></package>', parser)
        reader = alignment._NavigationReader('unused')
        reader.container = ET.ElementTree(root)
        reader.opf_file = 'a.opf'
        # This live-iterator stand-in has no lxml namespace events.
        with patch.object(alignment, '_check_opf_tree_attributes'), \
                patch.object(alignment, 'check_epub_element_namespaces'), \
                patch.object(alignment, 'check_epub_metadata_names'), \
                patch.object(alignment.epub.EpubReader, '_load_metadata'):
            reader._load_metadata()
        self.assertEqual(['a', 'b'], [child.get('id') for child in root[0]])

    def make_page_list(self, attributes='', inner='', prolog=''):
        return self.make_epub(nav=(
            f'{prolog}<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
            '<nav epub:type="toc"><ol><li><a href="c.xhtml">One</a></li></ol></nav>'
            f'<nav epub:type="page-list"><ol{attributes}>{inner}<li><a href="c.xhtml">7</a></li></ol></nav>'
            '</body></html>').encode('shift_jis' if 'shift_jis' in prolog else 'utf-8'))

    def test_text_only_load_skips_page_lists_with_and_without_a_toc(self):
        for toc in ('', '<nav epub:type="toc"><ol><li><a href="c.xhtml">One</a></li></ol></nav>'):
            for inner in ('<p:x/>', '<li><ol>' * 100 + '<li/>' + '</ol></li>' * 100):
                nav = ('<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                       f'<body>{toc}<nav epub:type="page-list"><ol>{inner}</ol></nav></body></html>')
                raw = self.make_epub(nav=nav)
                reader = alignment.epub.EpubReader
                with self.subTest(toc=bool(toc), inner=inner[:10]), \
                        patch.object(reader, '_parse_nav', autospec=True, side_effect=reader._parse_nav) as parse:
                    self.assertEqual('Prose.', self.load(raw))
                    parse.assert_not_called()

    def test_navigation_accepts_declared_unicode_as_utf8(self):
        raw = self.make_page_list(prolog='<?xml version="1.0" encoding="utf-8"?>')
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            text = archive.read('nav.xhtml').decode().replace('>7<', '>Séptimo<')
        reader = alignment._NavigationReader('unused')
        reader._parse_nav(text, '', navtype='pages')
        self.assertEqual(['Séptimo'], [page.title for page in reader.book.pages])

    def test_navigation_str_normalizes_non_utf8_declaration_for_namespace_guard(self):
        long_uri = 'u' * (nanahoshi_epub_text_decode.EPUB_MAX_NAMESPACE_URI_CHARS + 1)
        for encoding, label in (('ascii', 'Séptimo'), ('shift_jis', '第1頁')):
            benign = (
                f'<?xml version="1.0" encoding="{encoding}"?>'
                '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                f'<body><nav epub:type="page-list"><ol><li><a href="c.xhtml">{label}</a></li></ol></nav></body></html>'
            )
            guarded = benign.replace(
                'xmlns:epub="http://www.idpf.org/2007/ops"',
                f'xmlns:epub="http://www.idpf.org/2007/ops" xmlns:p="{long_uri}"',
            ).replace('<ol>', '<ol><p:x/>')
            with self.subTest(encoding=encoding):
                reader = alignment._NavigationReader('unused')
                reader._parse_nav(benign, '', navtype='pages')
                self.assertEqual([label], [page.title for page in reader.book.pages])

                blocked = alignment._NavigationReader('unused')
                with patch.object(alignment.epub.EpubReader, '_parse_nav') as super_parse:
                    blocked._parse_nav(guarded, '', navtype='pages')
                super_parse.assert_not_called()
                self.assertEqual([], blocked.book.pages)

    def test_opf_attribute_limit_keeps_quoted_angle_brackets_inside_one_tag(self):
        for name, quote in (('a', '"'), ('a', "'"), ('xmlns:p', '"')):
            chunks = []
            for index in range(2500):
                if index and index % 1000 == 0:
                    chunks.append(f' x{index}={quote}<{quote}')
                chunks.append(f' {name}{index}={quote}v{quote}')
            attrs = ''.join(chunks)
            if name == 'a':
                raw = self.make_epub(f'<meta{attrs}/>')
            else:
                raw = self.make_epub(
                    change=lambda xml, attrs=attrs: xml.replace('<metadata ', f'<metadata{attrs} ', 1))
            with self.subTest(name=name, quote=quote):
                self.assert_opf_refused_before_parse(raw, 'too many attributes')

    def test_recovered_opf_tree_is_checked_independently_before_ebooklib_copies_attributes(self):
        many = ''.join(f' a{index}="v"' for index in range(2049))
        raw_many = self.make_epub(f'<meta{many}/>')
        with patch.object(alignment, '_check_opf_names', return_value=None):
            for read in (alignment.load_epub, alignment.read_epub_book,
                         alignment._validate_epub_package_manifest_ids):
                with self.subTest(post_parse=read.__name__), \
                        self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'too many attributes'):
                    read(io.BytesIO(raw_many))

        root = alignment.parse_string('<a id="1"><?pi?><b x="2" y="3"/></a>').getroot()
        with patch.object(alignment, '_MAX_OPF_ATTRIBUTES', 3):
            alignment._check_opf_tree_attributes(root, 'book.opf')
        with patch.object(alignment, '_MAX_OPF_ATTRIBUTES', 2), \
                self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'too many attributes'):
            alignment._check_opf_tree_attributes(root, 'book.opf')

    def test_opf_recovery_counts_only_start_tags_even_in_incomplete_markup(self):
        ignored = '<fake a="1"/>'
        for fragment in (
                f'<!-- > {ignored}-->', f'<![CDATA[]> {ignored}]]>', f'<?pi {ignored}?>',
                f'<!DOCTYPE a [<!ELEMENT a EMPTY><!ENTITY e \'{ignored}\'>]>',
                f'<!DOCTYPE a [<!-- ]> --> <!ENTITY e \'{ignored}\'>]>',
                f'<!DOCTYPE a [<?pi ]> ?> <!ENTITY e \'{ignored}\'>]>',
                f'<!DOCTYPE a [<!ENTITY x "]>"> <!ENTITY e \'{ignored}\'>]>'):
            with self.subTest(fragment=fragment):
                if fragment.startswith('<!DOCTYPE'):
                    self.assertEqual(len(fragment), alignment._skip_opf_doctype(fragment + '<a/>', 2))
                counts = []
                alignment._count_opf_markup_attributes(fragment + '<a x="="/>', counts.append)
                self.assertEqual([1], counts)
        for text, expected in (
                ('<!--' + ignored, []), ('<!DOCTYPE a [' + ignored + ' more <b', []), ('<a b="unterminated', [1]),
                ('<a x=1 <b y="2" z="3"/>', [1, 2]), ('<a>===</a>', [0])):
            with self.subTest(text=text):
                counts = []
                alignment._count_opf_markup_attributes(text, counts.append)
                self.assertEqual(expected, counts)

    def test_recovered_opf_ignores_equals_outside_attribute_assignments(self):
        equals = '=' * 3000
        snippets = (
            ('comment', f'<!-- {equals} -->'),
            ('cdata', f'<dc:description><![CDATA[{equals}]]></dc:description>'),
            ('pi', f'<?pi {equals}?>'),
            ('text', f'<dc:description>{equals}</dc:description>'),
            ('attrval', f'<dc:rights id="{equals}">ok</dc:rights>'),
        )
        modes = (
            ('shift_jis', lambda xml: xml.replace('utf-8', 'shift_jis'), ''),
            ('dtd', None, '<!DOCTYPE package [<!ENTITY e "x">]>'),
            ('nbsp', lambda xml: xml.replace('</metadata>', '<dc:rights>&nbsp;</dc:rights></metadata>'), ''),
        )
        for kind, snippet in snippets:
            for mode, change, prolog in modes:
                with self.subTest(kind=kind, mode=mode):
                    raw_ok = self.make_epub(snippet, prolog=prolog, change=change)
                    self.assertEqual('Prose.', self.load(raw_ok))

    def test_stray_sigil_quote_keeps_separate_manifest_tags(self):
        items = ''.join(
            f'<item id="x{index}" href="c.xhtml" media-type="application/xhtml+xml"/>'
            for index in range(800))
        sigil_raw = self.make_epub(
            '<meta property="identifier" refines">"#pub-i">ID</meta>',
            change=lambda xml: xml.replace('</manifest>', items + '</manifest>'))
        with zipfile.ZipFile(io.BytesIO(sigil_raw)) as archive:
            opf = archive.read('book.opf')
        alignment._check_opf_names(opf, 'book.opf')
        # Count all 800 three-attribute items even after the malformed field.
        with patch.object(alignment, '_MAX_OPF_ATTRIBUTES', 2400), \
                self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'too many attributes'):
            alignment._check_opf_names(opf, 'book.opf')

    def test_opf_non_regular_zip_entry_refusals_are_classified_for_fuzzing(self):
        from tools.fuzz import _common as common

        for label, mode_bits, expected in (
                ('fifo', 0o010644, 'Unsafe EPUB archive member: not a regular file'),
                ('dir_mode', 0o040755, 'Unsafe EPUB archive member: directory')):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, 'w') as archive:
                archive.writestr(
                    'META-INF/container.xml',
                    '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    '<rootfiles><rootfile full-path="book.opf"'
                    ' media-type="application/oebps-package+xml"/></rootfiles></container>')
                info = zipfile.ZipInfo('book.opf')
                info.external_attr = mode_bits << 16
                archive.writestr(info, b'<package/>')
            with self.subTest(entry=label):
                with self.assertRaisesRegex(ValueError, expected):
                    try:
                        alignment.load_epub(io.BytesIO(buf.getvalue()))
                    except ValueError as error:
                        self.assertTrue(common.is_expected_load_epub_value_error(error))
                        other = ValueError(expected + ' suffix').with_traceback(error.__traceback__)
                        self.assertFalse(common.is_expected_load_epub_value_error(other))
                        try:
                            raise ValueError(str(error))
                        except ValueError as wrong_site:
                            self.assertFalse(common.is_expected_load_epub_value_error(wrong_site))
                        raise

    def test_navigation_parser_disables_entities_and_network_explicitly(self):
        from lxml import etree

        reader = alignment._NavigationReader('unused')
        xml_parser = etree.XMLParser(resolve_entities=False, no_network=True)
        with patch.object(alignment.epub.EpubReader, '_parse_nav') as parse, \
                patch.object(etree, 'XMLParser', return_value=xml_parser) as parser, \
                patch.object(etree, 'fromstring', wraps=etree.fromstring) as read:
            reader._parse_nav(b'<html/>', '', navtype='toc')
            parser.assert_not_called()  # The shared TOC reader already handled this.
            reader._parse_nav(b'<html/>', '', navtype='pages')
        parser.assert_called_once()
        self.assertIs(parser.call_args.kwargs['resolve_entities'], False)
        self.assertIs(parser.call_args.kwargs['no_network'], True)
        read.assert_called_once_with(b'<html/>', xml_parser)
        parse.assert_called_once_with(b'<html/>', '', navtype='pages')

    def test_page_list_with_a_long_name_is_left_out(self):
        limit = nanahoshi_epub_text_decode.EPUB_MAX_NAMESPACE_URI_CHARS
        reader = alignment.epub.EpubReader
        uri, prefix = ' xmlns:p="{}"', ' xmlns:{}="u"'
        cases = [
            (uri.format('u' * limit), '<p:x/>', True),
            (uri.format('u' * (limit + 1)), '<p:x/>', False),
            (uri.format(self.LONG), '<li><a href="c.xhtml"><!--c--><?i?><b><p:x/></b></a></li>', False),
            # EbookLib does not build a name from a URI without an element, or from a prefix.
            (uri.format(self.LONG), '<b p:a=""/>', True),
            (prefix.format('p' * (limit + 1)), '', True),
        ]
        # Expat cannot read this encoding, and lxml can.
        for prolog in ('', '<?xml version="1.0" encoding="shift_jis"?>'):
            for number, (declared, inner, reads_pages) in enumerate(cases):
                raw = self.make_page_list(declared, inner, prolog)
                with self.subTest(prolog=prolog, case=number):
                    self.assertEqual('Prose.', self.load(raw))
                    with patch.object(reader, '_parse_nav', autospec=True, side_effect=reader._parse_nav) as parse:
                        pages = alignment.read_epub_book(io.BytesIO(raw)).pages
                    # EbookLib builds the names, so it must not see this page at all.
                    self.assertEqual(reads_pages, parse.called)
                    self.assertEqual(['7'] if reads_pages else [], [page.title for page in pages if page.title.strip()])

    def test_page_list_that_is_not_xml_is_read_as_html(self):
        long_name = f'<li><a href="c.xhtml"><b xmlns="{self.LONG}">1 < 2</b></a></li>'
        for inner in ('<li>1 < 2</li>', '<li>&nope;</li>', '<b>', long_name):
            raw = self.make_page_list(inner=inner)
            with self.subTest(inner=inner[-20:]):
                expected = alignment.epub.read_epub(io.BytesIO(raw)).pages
                book = alignment.read_epub_book(io.BytesIO(raw))
                self.assertEqual([page.title for page in expected], [page.title for page in book.pages])
                self.assertEqual(inner != '<b>', '7' in [page.title for page in book.pages])
                self.assertEqual('Prose.', self.load(raw))

    def test_long_prefix_outside_the_package_keeps_the_book(self):
        declared = f' xmlns:{"p" * 5000}="u"'
        books = {
            'chapter': {'chapter': f'<html xmlns="http://www.w3.org/1999/xhtml"{declared}><body><p>Prose.</p></body></html>'},
            'ncx': {'ncx': f'<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"{declared}><navMap/></ncx>'},
        }
        for label, members in books.items():
            with self.subTest(member=label):
                self.assertEqual('Prose.', self.load(self.make_epub(**members)))
        # The book import reads its members with this function, which repeats no prefix.
        self.assertEqual('a', alignment.parse_epub_tree(f'<a{declared}/>').tag)

    def test_fuzz_harness_knows_only_these_refusals(self):
        from tools.fuzz import _common as common
        declared = f' xmlns:p="{"u" * nanahoshi_epub_text_decode.EPUB_MAX_NAMESPACE_URI_CHARS}"'
        sites = {
            '_refuse': self.make_epub(attributes=f' xmlns:p="{self.LONG}"'),
            'check_epub_element_namespaces': self.make_epub(attributes=f' id="1" id="1" xmlns:p="{self.LONG}"'),
            'check_epub_metadata_names': self.make_epub(self.CREATORS * 2, attributes=declared),
        }

        def raise_from(name, path, message):
            """Return the error of a function called ``name`` in the file ``path``."""
            space = {}
            exec(compile(f'def {name}(message):\n raise ValueError(message)', path, 'exec'), space)
            try:
                space[name](message)
            except ValueError as error:
                return error

        module = nanahoshi_epub_text_decode.__file__
        for name, raw in sites.items():
            with self.subTest(site=name):
                try:
                    alignment.load_epub(io.BytesIO(raw))
                except alignment.EpubMarkupRefusal as error:
                    message = str(error)
                    self.assertEqual(name, common._traceback_frames(error)[-1].tb_frame.f_code.co_name)
                    self.assertTrue(common.is_expected_load_epub_value_error(error))
                else:
                    self.fail('load_epub read the book.')
                # The harness takes this message from this function of this file, and nothing else.
                self.assertTrue(common.is_expected_load_epub_value_error(raise_from(name, module, message)))
                for wrong in (raise_from(name, module, 'Another problem: ' + message),
                              raise_from(name, module, 'invalid literal for int()'),
                              raise_from(name, alignment.__file__, message),
                              raise_from(name, __file__, message),
                              raise_from('get_epub_xml_parser_encoding', module, message),
                              raise_from('_get_namespace_refusal', module, message),
                              ValueError(message)):
                    self.assertFalse(common.is_expected_load_epub_value_error(wrong))
        # The book import never calls the two checks of lxml elements.
        for name, expected in (('_refuse', True), ('check_epub_element_namespaces', False),
                               ('check_epub_metadata_names', False)):
            error = raise_from(name, module, message)
            self.assertEqual(expected, common.is_expected_epub_extract_value_error(error))


class NavigationRecursionDosTests(unittest.TestCase):
    """Issue #4162 defect 3: uncaught RecursionError on deeply nested nav XML."""

    def test_deep_windows_1251_navigation_xml_does_not_raise_recursion_error(self):
        nav = _make_deep_nav_xhtml(1500, inner_text='Café', encoding='windows-1251')
        raw = nav.encode('utf-8')
        result, warnings = nanahoshi_epub_navigation_text._get_navigation_reading(
            raw, 'nav.xhtml', (), exporting=False)
        self.assertIsInstance(result, bytes)
        self.assertIsInstance(warnings, list)

        headings, labels = nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(nav)
        self.assertEqual(['Café'], headings)
        self.assertEqual([('Café', 'c1.xhtml', True)], labels)

    def test_nested_labels_are_refused_before_they_are_read_again(self):
        def nav(tag, depth):
            opens = f'<{tag} href="c1.xhtml">a' * depth
            return _make_deep_nav_xhtml(1).replace(
                '<ol>', f'<ol><li>{opens}{f"</{tag}>" * depth}</li>')

        limit = nanahoshi_epub_markup_cleanup._MAX_NAVIGATION_LABEL_NESTING
        for tag in ('h1', 'a'):
            with self.subTest(tag=tag):
                headings, labels = nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(nav(tag, limit))
                self.assertIn('a' * limit, headings if tag == 'h1' else [row[0] for row in labels])
                with self.assertRaisesRegex(ValueError, 'too deeply'):
                    nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(nav(tag, limit + 1))
                raw = nav(tag, 5000).encode()
                self.assertEqual((raw, []), alignment.get_epub_navigation_import_bytes(
                    raw, 'nav.xhtml'))
        ncx = '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/">{}a{}</ncx>'
        for opening, closing in (('<docTitle>', '</docTitle>'), ('<docAuthor>', '</docAuthor>'),
                                 ('<navPoint><navLabel><text>', '</text></navLabel></navPoint>')):
            with self.subTest(opening=opening):
                nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(
                    ncx.format(opening * limit, closing * limit))
                with self.assertRaisesRegex(ValueError, 'too deeply'):
                    nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(
                        ncx.format(opening * (limit + 1), closing * (limit + 1)))
        # The limit is for navigation. A chapter may nest its links deeper.
        chapter = nav('a', limit + 1)
        self.assertEqual(chapter, alignment.cut_xml_subtrees(chapter).visible)

    def test_label_limit_stops_both_readings_before_building_a_tree(self):
        nav = _make_deep_nav_xhtml(1, inner_text='été noël')
        nested = '<h2>' * 9 + 'Title' + '</h2>' * 9
        deep = nav.replace('<ol>', nested + '<ol>')
        with patch.object(ET, 'fromstring', side_effect=AssertionError('built an oversized tree')):
            with self.assertRaisesRegex(ValueError, 'too deeply'):
                nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(deep)
            self.assertFalse(nanahoshi_epub_navigation_text._is_short_cp1251_cyrillic_tie(
                deep, deep.encode().decode('cp1251')))
        hidden = nav.replace('<ol>', f'<div hidden="">{nested}</div><ol>')
        self.assertEqual(nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(nav),
                         nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(hidden))

    def test_iterative_navigation_helpers_match_visibility_and_tail_rules(self):
        xml = (
            '<div>'
            '<h1>A'
            '<span style="display: none">HIDDEN<b>DEEP</b></span>tail1'
            '<em>B<i style="display:none">NO</i>tail2</em>'
            'tail3</h1>'
            '<div style="display: none"><h2>SKIP</h2></div>'
            '<h2>Keep</h2>'
            '</div>'
        )
        root = ET.fromstring(xml)
        visible_tags = [
            el.tag for el in nanahoshi_epub_navigation_text._iter_visible_navigation_elements(root)
        ]
        self.assertEqual(['div', 'h1', 'em', 'h2'], visible_tags)

        h1 = root.find('h1')
        h1.tail = 'OUTSIDE_H1'
        self.assertEqual('Atail1Btail2tail3',
                         nanahoshi_epub_navigation_text._get_visible_navigation_text(h1))
        hidden_div = root.find('div')
        hidden_div.tail = 'OUTSIDE_HIDDEN'
        self.assertEqual('', nanahoshi_epub_navigation_text._get_visible_navigation_text(hidden_div))


if __name__ == '__main__':
    unittest.main()
