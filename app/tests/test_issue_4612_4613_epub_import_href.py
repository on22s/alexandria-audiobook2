"""Synthetic XHTML chapter text and bracketed EPUB member names (#4612, #4613)."""
import hashlib
import io
import unittest
import zipfile
from unittest.mock import patch
from urllib.parse import quote, unquote
import xml.etree.ElementTree as ET

from hypothesis import example, given, strategies as st

from alexandria_alignment import load_epub
from epub_package import _resolve_epub_href, split_epub_navigation_href
from epub_readaloud import get_spine_documents, validate_epub_readaloud
from ruijerd_epub_text_import import extract_epub_text, get_epub_resource_text_with_anchors
from tests import hypothesis_profile  # noqa: F401
from tests.test_epub_hidden_attribute import make_epub
from tests.test_epub_readaloud_uri import _build, _opf_items, _rewrite, make_epub2, make_epub3


def _chapter(body, prolog=''):
    return (f'<?xml version="1.0" encoding="utf-8"?>{prolog}'
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Chapter</title></head>'
            f'<body>{body}</body></html>')


class XhtmlEntityTests(unittest.TestCase):
    def test_bare_chapter_matches_alignment_with_or_without_a_title(self):
        for head in ('<head><title>Ch 1</title></head>', '',
                     '<head><title>A &amp; B</title><!-- &bogus; --></head>'):
            doc = f'<html>{head}<body><p>Copyright &copy; 2026.&nbsp;Hello.</p></body></html>'
            raw = make_epub('', raw_document=doc, toc_links=[])
            with self.subTest(head=head):
                text = extract_epub_text('', archive_bytes=raw)
                self.assertEqual('Copyright © 2026. Hello.', text)
                self.assertEqual(text, ' '.join(load_epub(io.BytesIO(raw)).split()))

    def test_only_one_direct_body_in_the_html_root_namespace_can_retry(self):
        ns = 'xmlns="http://www.w3.org/1999/xhtml"'
        for doc in (
                '<doc><body>&copy;</body></doc>',
                '<html xmlns="urn:other"><body>&copy;</body></html>',
                '<html title="&copy;"><body>Text.</body></html>',
                '<svg xmlns="http://www.w3.org/2000/svg"><body>&copy;</body></svg>',
                f'<doc {ns}><body>&copy;</body></doc>',
                f'<html><body {ns}>&copy;</body></html>',
                f'<html {ns}><body xmlns="">&copy;</body></html>',
                '<html><body xmlns="urn:foreign">&copy;</body></html>',
                '<html><head><body>&copy;</body></head></html>',
                '<html><section><body>&copy;</body></section></html>',
                '<html><body><body>&copy;</body></body></html>',
                '<html><body>One.</body><body>&copy;</body></html>'):
            raw = make_epub('', raw_document=doc, toc_links=[])
            with self.subTest(doc=doc), self.assertRaisesRegex(ValueError, 'undefined entity'):
                extract_epub_text('', archive_bytes=raw)

    def test_every_reference_must_be_in_body_flow(self):
        for ns in ('', ' xmlns="http://www.w3.org/1999/xhtml"'):
            for contents in (
                    '<head><title>A&nbsp;B</title></head><body title="&copy;">Text.</body>',
                    '<head><meta content="&copy;"/></head><body>&mdash;</body>',
                    '<head>&copy;</head><body>Text.</body>',
                    '<head title="&nbsp;"/><body>&copy;</body>',
                    '<body>é&copy;</body><footer>&nbsp;</footer>',
                    '<body>&copy;</body>&mdash;',
                    '<body>é&copy;<title>&copy;</title>&hellip;End.</body>',
                    '<body>é&copy;<title>&copy;</title><p>End.</p></body>',
                    '<body>&acE;&acE;&acE;<title>&copy;</title>&hellip;End.</body>',
                    '<body>&copy;<head>&nbsp;</head>&mdash;</body>',
                    '<body>&copy;<head><title>Ch 1</title>&copy;</head>&mdash;</body>',
                    '<body>&copy;<script title="&nbsp;"/>&mdash;</body>',
                    '<body><p>&copy;</p><p>&notarealentity;</p></body>'):
                doc = f'<html{ns}>{contents}</html>'
                raw = make_epub('', raw_document=doc, toc_links=[])
                with self.subTest(doc=doc), self.assertRaisesRegex(ValueError, 'undefined entity'):
                    extract_epub_text('', archive_bytes=raw)

    @example(refs=['&copy;', '&nbsp;', '&mdash;'])
    @given(refs=st.lists(st.sampled_from([
        '&nbsp;', '&copy;', '&mdash;', '&hellip;', '&ldquo;', '&eacute;', '&NotEqualTilde;',
        '&LT;', '&AMP;', '&QUOT;', '&gt;', '&amp;copy;', '&#169;']), min_size=1, max_size=8))
    def test_import_matches_alignment_and_hashes_source_bytes(self, refs):
        doc = _chapter('<p>Start' + 'word'.join(refs) + 'end.</p>')
        raw = make_epub('', raw_document=doc, toc_links=[])
        text, report = extract_epub_text('', archive_bytes=raw, include_report=True)
        self.assertEqual(' '.join(load_epub(io.BytesIO(raw)).split()), ' '.join(text.split()))
        row, = [r for r in report['rows'] if r['kind'] == 'spine']
        self.assertEqual(hashlib.sha256(doc.encode()).hexdigest(), row['resource_sha256'])

    def test_characters_are_decoded_once_and_never_become_markup(self):
        doc = _chapter('<p>Copyright &copy; 2026.&nbsp;Hello world. &mdash; &amp;copy; '
                       '&LT;script&GT; text &LT;/script&GT; &NotEqualTilde;</p>')
        raw = make_epub('', raw_document=doc, toc_links=[])
        self.assertEqual('Copyright © 2026. Hello world. — &copy; <script> text </script> ≂̸',
                         extract_epub_text('', archive_bytes=raw))

    def test_attribute_anchor_and_literal_regions(self):
        doc = _chapter('<!-- &copy; &bogus; --><?note &copy;?>'
                       '<p id="A&copy;&QUOT;" title="&LT;">A&nbsp;B.</p>'
                       '<p><![CDATA[&nbsp; &copy; &bogus;]]></p>')
        text, positions, counts, _ = get_epub_resource_text_with_anchors(
            doc.encode(), 'c.xhtml', 'application/xhtml+xml', {'A©"'})
        self.assertEqual('A B.', text.strip().replace('\xa0', ' '))
        self.assertEqual(1, counts['A©"'])
        self.assertEqual(0, positions['A©"'])
        raw = make_epub('', raw_document=doc, toc_links=[])
        self.assertEqual(' '.join(load_epub(io.BytesIO(raw)).split()),
                         ' '.join(extract_epub_text('', archive_bytes=raw).split()))
        # A well-formed chapter keeps literal XML CDATA even in prose.
        literal = _chapter('<p><![CDATA[&nbsp; &copy; &bogus;]]></p>')
        raw = make_epub('', raw_document=literal, toc_links=[])
        self.assertEqual('&nbsp; &copy; &bogus;', extract_epub_text('', archive_bytes=raw))

    def test_recovered_prose_cdata_matches_alignment_at_the_first_gt(self):
        for literal in ('x > this text appears', '<em>literal label</em>', '<title>literal label</title>',
                        'x > one > two &amp; three', 'x > first]]> and <![CDATA[y > second'):
            with self.subTest(literal=literal):
                doc = _chapter(f'<p>Before &copy; <![CDATA[{literal}]]> after.</p>')
                raw = make_epub('', raw_document=doc, toc_links=[])
                aligned = ' '.join(load_epub(io.BytesIO(raw)).split())
                self.assertIn(']]> after.', aligned)
                extracted = extract_epub_text('', archive_bytes=raw)
                self.assertEqual(aligned, ' '.join(extracted.split()))

    def test_recovered_cdata_uses_the_same_fallback_inside_formulas_and_text_areas(self):
        for markup in ('<math xmlns="http://www.w3.org/1998/Math/MathML">'
                       '<mi><![CDATA[formula]]></mi></math>',
                       '<textarea><![CDATA[literal]]></textarea>',
                       '<textarea><![CDATA[x > <script>literal]]></textarea>',
                       '<svg xmlns="http://www.w3.org/2000/svg">'
                       '<text><![CDATA[label]]></text></svg>'):
            with self.subTest(markup=markup):
                raw = make_epub('', raw_document=_chapter(f'<p>A &copy; B.</p>{markup}'), toc_links=[])
                aligned = ' '.join(load_epub(io.BytesIO(raw)).split())
                extracted = extract_epub_text('', archive_bytes=raw)
                self.assertEqual(aligned, ' '.join(extracted.split()))

    def test_cdata_recovery_keeps_visibility_and_refuses_exposed_skip_tags(self):
        for suffix, expected in (('', 'Before ©. Keep tail]]> after.'),
                                 ('<span aria-hidden="true">Omit.</span>', 'Before ©. Keep after.')):
            doc = _chapter('<!-- <script> &bogus; --><p hidden="">Before &copy;.</p>'
                           '<p>Keep <![CDATA[x > tail]]> after.</p>' + suffix)
            raw = make_epub('', raw_document=doc, toc_links=[])
            with self.subTest(suffix=suffix):
                self.assertEqual(expected, ' '.join(extract_epub_text('', archive_bytes=raw).split()))
                self.assertEqual(expected, ' '.join(load_epub(io.BytesIO(raw)).split()))
        for tail in ('<script>tail</script>', '<script>tail', '<style>tail', '<template>tail'):
            doc = _chapter(f'<p>Before &copy; <![CDATA[x > {tail}]]> after.</p>')
            raw = make_epub('', raw_document=doc, toc_links=[])
            with self.subTest(tail=tail), self.assertRaisesRegex(ValueError, 'invalid XML'):
                extract_epub_text('', archive_bytes=raw)

    def test_retry_uses_utf8_byte_offsets_and_validates_the_end_of_the_chapter(self):
        doc = _chapter('<p>Café &copy; <meta/>&mdash;words.</p><p>&copy; é.</p>')
        legacy = doc.replace('utf-8', 'windows-1252').encode('cp1252')
        raw = make_epub('', raw_document=legacy, toc_links=[])
        self.assertEqual('Café © —words.\n\n© é.', extract_epub_text('', archive_bytes=raw))
        for truncated in ('<html><body title="&copy;"><p>End.</p>', '<html><body><p>End &copy;.</p>'):
            raw = make_epub('', raw_document=truncated, toc_links=[])
            with self.subTest(doc=truncated), self.assertRaisesRegex(ValueError, 'undefined entity'):
                extract_epub_text('', archive_bytes=raw)

    def test_titleless_doctype_keeps_its_existing_html_fallback(self):
        doc = '<!DOCTYPE html><html><body><p>A&nbsp;B.</p></body></html>'
        raw = make_epub('', raw_document=doc, toc_links=[])
        self.assertEqual('A B.', extract_epub_text('', archive_bytes=raw))

    def test_body_metadata_attributes_stay_strict(self):
        for tag in ('base', 'link', 'meta', 'META'):
            doc = _chapter(f'<p>A &copy; B.</p><{tag} title="&copy;"/>')
            raw = make_epub('', raw_document=doc, toc_links=[])
            with self.subTest(tag=tag), self.assertRaisesRegex(ValueError, 'undefined entity'):
                extract_epub_text('', archive_bytes=raw)

    def test_body_attributes_and_text_keep_the_original_visibility_policy(self):
        doc = _chapter('<p>First.</p><p hidden="">Second.</p>'
                       '<p aria-hidden="true">Third.</p><p>Last.</p>')
        doc = doc.replace('Chapter', 'A&nbsp;B').replace('<body>', '<body title="&copy;">')
        raw = make_epub('', raw_document=doc, toc_links=[])
        with self.assertRaisesRegex(ValueError, 'undefined entity'):
            extract_epub_text('', archive_bytes=raw)
        doc = doc.replace('&nbsp;', '&#160;')
        raw = make_epub('', raw_document=doc, toc_links=[])
        text = extract_epub_text('', archive_bytes=raw)
        self.assertEqual('First.\n\nSecond.\n\nLast.', text)
        self.assertEqual(' '.join(text.split()), ' '.join(load_epub(io.BytesIO(raw)).split()))

    def test_retry_bounds_both_source_and_numeric_spelling(self):
        for name, numeric, expected in (('&nbsp;', '&#160;', ' '), ('&acE;', '&#8766;&#819;', '∾̳'),
                                        ('&CounterClockwiseContourIntegral;', '&#8755;', '∳')):
            doc = _chapter(f'<p>é{name}x</p>')
            raw = make_epub('', raw_document=doc, toc_links=[])
            limit = max(len(doc.encode()), len(doc.replace(name, numeric).encode()))
            with self.subTest(name=name):
                with patch('ruijerd_epub_text_import.MAX_EPUB_XML_MEMBER_BYTES', limit - 1):
                    with self.assertRaisesRegex(ValueError, 'undefined entity'):
                        extract_epub_text('', archive_bytes=raw)
                with patch('ruijerd_epub_text_import.MAX_EPUB_XML_MEMBER_BYTES', limit):
                    self.assertEqual(f'é{expected}x', extract_epub_text('', archive_bytes=raw))

    def test_invalid_xml_still_refuses(self):
        for body in ('<p>&notarealentity;</p>', '<p>&copy;&notarealentity;</p>',
                     '<p title="&bogus;">&copy;</p>', '<p>&nbsp; &copy</p>',
                     '<p>&copy;<b>broken</p>', '<p>&nbsp;&#0;</p>', '<p>&copy; A & B</p>'):
            raw = make_epub('', raw_document=_chapter(body), toc_links=[])
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, 'spine index 0: invalid XML'):
                extract_epub_text('', archive_bytes=raw)

    def test_doctype_rules_still_apply(self):
        for prolog, expected in (
                ('<!DOCTYPE html>', None),
                ('<!DOCTYPE html [<!ENTITY copy "Substitute">]>', '&copy;'),
                ('<!DOCTYPE html SYSTEM "https://example.invalid/unused.dtd">', '©')):
            raw = make_epub('', raw_document=_chapter('<p>A &copy; B.</p>', prolog), toc_links=[])
            with self.subTest(prolog=prolog):
                if expected is None:
                    with self.assertRaisesRegex(ValueError, 'undefined entity'):
                        extract_epub_text('', archive_bytes=raw)
                else:
                    self.assertEqual(f'A {expected} B.', extract_epub_text('', archive_bytes=raw))


class BracketedMemberTests(unittest.TestCase):
    @example(href='Text/Author - [Series 01] - Ch1.xhtml')
    @example(href='Text/[Part1].xhtml')
    @example(href='Text/[Part%20one] 50%25.xhtml')
    @given(href=st.from_regex(r'Text/\[[A-Za-z0-9]{1,8}\] [a-z]{1,8}\.xhtml', fullmatch=True))
    def test_manifest_and_navigation_name_the_same_member(self, href):
        member = 'OEBPS/' + unquote(href)
        raw = make_epub3(zip_path=member, href=href)
        *_, spine, meta = get_spine_documents(raw)
        self.assertEqual(member, spine[0]['path'])
        self.assertEqual(member, meta['toc'][0]['path'])
        text, report = extract_epub_text('', archive_bytes=raw, include_report=True)
        self.assertNotIn('readaloud_warning', report)
        self.assertEqual(' '.join(load_epub(io.BytesIO(raw)).split()), ' '.join(text.split()))

    def test_epub2_and_epub3_round_trip(self):
        name = 'Text/Author - [Series 01] - Ch1.xhtml'
        for make in (make_epub2, make_epub3):
            raw = make(zip_path='OEBPS/' + name, href=name)
            for generation in range(2):
                with self.subTest(version=make.__name__, generation=generation):
                    raw, _ = _build(raw)
                    self.assertEqual(1, validate_epub_readaloud(raw)['toc_links'])
                    items, names, files = _opf_items(raw, 'OEBPS/content.opf')
                    self.assertIn('OEBPS/' + name, names)
                    self.assertEqual(quote(name), items['c1'].get('href'))
                    nav = ET.fromstring(files['OEBPS/nav.xhtml'])
                    self.assertEqual(name, unquote(nav.find('.//{*}a').get('href')))
                    smil = ET.fromstring(files['OEBPS/' + name.replace('.xhtml', '.smil')])
                    self.assertEqual(quote(name.split('/')[-1]) + '#aa2-p-0001',
                                     smil.find('.//{*}text').get('src'))

    def test_parent_relative_manifest_and_toc_stay_inside_archive(self):
        for make in (make_epub2, make_epub3):
            for name in ('[Part1].xhtml', '[Part 1].xhtml'):
                with self.subTest(version=make.__name__, name=name):
                    path = f'Text/{name}'
                    raw = make(zip_path=path, href=f'../{path}')
                    *_, spine, meta = get_spine_documents(raw)
                    self.assertEqual(path, spine[0]['path'])
                    self.assertEqual(path, meta['toc'][0]['path'])
                    built, _ = _build(raw)
                    items, _, files = _opf_items(built, 'OEBPS/content.opf')
                    href = ET.fromstring(files['OEBPS/nav.xhtml']).find('.//{*}a').get('href')
                    self.assertEqual(f'../{path}', unquote(href))
                    self.assertNotIn(' ', href)
                    self.assertEqual(1, validate_epub_readaloud(built)['toc_links'])
                    if ' ' in name:
                        self.assertEqual(quote(f'../{path}'), items['c1'].get('href'))
                        corrupt = _rewrite(built, 'OEBPS/nav.xhtml', href.encode(), f'../{path}'.encode())
                        with self.assertRaisesRegex(ValueError, 'Invalid URI in nav href'):
                            validate_epub_readaloud(corrupt)

    def test_parent_links_resolve_from_the_navigation_directory(self):
        from tests.test_epub_readaloud import CaseInsensitiveReadaloudResolutionTests

        for make, member, key in ((make_epub2, 'toc.ncx', 'ncx_src'), (make_epub3, 'nav.xhtml', 'nav_href')):
            for name in ('Text/[Part1].xhtml', 'Text/[Part 1].xhtml'):
                raw = make(zip_path='OEBPS/' + name, href=quote(name), **{key: '../' + name})
                raw = _rewrite(raw, 'OEBPS/content.opf', member.encode(), b'Nav/' + member.encode())
                path = 'OEBPS/Nav/' + member
                raw = CaseInsensitiveReadaloudResolutionTests._rename_members(raw, {'OEBPS/' + member: path})
                with self.subTest(member=member, name=name):
                    self.assertEqual('OEBPS/' + name, get_spine_documents(raw)[-1]['toc'][0]['path'])
                    built, _ = _build(raw)
                    self.assertEqual(1, validate_epub_readaloud(built)['toc_links'])
                    if make is make_epub3:
                        self.assertEqual(('OEBPS/' + name, None), _resolve_epub_href(
                            path, '../' + name, epub3_navigation=True))
                        self.assertEqual((None, None), _resolve_epub_href(
                            path, '../../../OEBPS/' + name, epub3_navigation=True))
                    outside = _rewrite(raw, path, b'../Text/', b'../../../OEBPS/Text/')
                    with self.assertRaisesRegex(ValueError, 'escapes the archive'):
                        _build(outside)

    def test_damaged_source_label_keeps_the_heading_and_escapes_only_spaces(self):
        name = 'Text/[Part 1].xhtml'
        raw = make_epub3(zip_path='OEBPS/' + name, href=name)
        path = 'OEBPS/nav.xhtml'
        raw = _rewrite(raw, path, b'encoding="utf-8"', b'encoding="windows-1252"')
        raw = _rewrite(raw, path, b'>Chapter One<', b'>' + 'Café Noël'.encode() + b'\x92<')
        built, report = _build(raw)
        self.assertEqual(['mixed_navigation_label'], [w['reason'] for w in report['encoding_warnings']])
        link = ET.fromstring(_opf_items(built, 'OEBPS/content.opf')[2][path]).find('.//{*}a')
        self.assertEqual('Chapter One', link.text)
        self.assertEqual('Text/[Part%201].xhtml', link.get('href'))
        corrupt = _rewrite(built, path, link.get('href').encode(), name.encode())
        with self.assertRaisesRegex(ValueError, 'Invalid URI in nav href'):
            validate_epub_readaloud(corrupt)

    def test_safe_source_spelling_and_missing_advisory_items(self):
        for href in ('Text/[Part%201].xhtml', 'Text/[Part1].xhtml', './Text/[Part1].xhtml'):
            raw = make_epub3(zip_path='OEBPS/' + unquote(href).removeprefix('./'), href=href)
            with self.subTest(href=href):
                built, _ = _build(raw)
                self.assertEqual(href, _opf_items(built, 'OEBPS/content.opf')[0]['c1'].get('href'))
        for href in ('missing.png', '[missing].png'):
            raw = _rewrite(make_epub3(), 'OEBPS/content.opf', b'cover.png', href.encode())
            with self.subTest(href=href):
                self.assertEqual('OEBPS/' + href, get_spine_documents(raw)[3]['cover']['path'])
        name = 'Text/[A:B C].xhtml'
        for prefix in ('./', '../OEBPS/', '%2e%2e/OEBPS/'):
            raw = make_epub3(zip_path='OEBPS/' + name, href=prefix + name)
            with self.subTest(prefix=prefix):
                self.assertEqual('OEBPS/' + name, get_spine_documents(raw)[4][0]['path'])

    def test_bracket_recovery_checks_the_original_path_and_decoded_controls(self):
        for name in ('Text/Left[.xhtml', 'Text/Right].xhtml'):
            for href in ('&#9;' + name, ' ' + name, name + '?', name + '#'):
                raw = make_epub3(zip_path='OEBPS/' + name, href=href, nav_href=quote(name))
                with self.subTest(href=href), self.assertRaisesRegex(ValueError, 'Invalid URI in manifest href'):
                    get_spine_documents(raw)
        for href in ('Text/[Left 1.xhtml', 'Text/Right 1].xhtml', 'Text/[A B].xhtml ',
                     '[Bad%3Aone].xhtml', 'Text/Bad%C2%85.xhtml', 'Text/Bad\x85.xhtml',
                     'Text/%5BBad%C2%85%5D.xhtml', 'Text/[Part%FF].xhtml'):
            name = unquote(href)
            raw = make_epub3(zip_path='OEBPS/' + name, href=href, nav_href=quote(name))
            with self.subTest(href=href), self.assertRaisesRegex(ValueError, 'Invalid URI in manifest href'):
                get_spine_documents(raw)
        with self.assertRaisesRegex(ValueError, 'Invalid URI in nav href'):
            split_epub_navigation_href('chap one.xhtml?parts=[1]', allow_query=True)

    def test_old_smil_path_uses_the_validated_manifest_member(self):
        path = 'OEBPS/Text/[Old 1].smil'
        raw = _rewrite(make_epub3(), 'OEBPS/content.opf', b'</manifest>',
                       b'<item id="old" href="Text/[Old 1].smil" media-type="application/smil+xml"/></manifest>')
        source = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(raw)) as old, zipfile.ZipFile(source, 'w') as new:
            for item in old.infolist():
                new.writestr(item, old.read(item))
            new.writestr(path, '<smil/>')
        built, _ = _build(source.getvalue())
        manifest, names, _ = _opf_items(built, 'OEBPS/content.opf')
        self.assertNotIn('old', manifest)
        self.assertNotIn(path, names)
        self.assertEqual(1, validate_epub_readaloud(built)['toc_links'])

    def test_unsafe_or_missing_targets_still_refuse(self):
        name = 'Text/[Part 1].xhtml'
        for href in ('http://example.invalid/', 'file:///', '//host/', 'http://[/', '//[bad]/',
                     '../../OEBPS/', '%2e%2e/%2e%2e/OEBPS/', 'other/../', 'other%2f..%2f',
                     '/', '%2f', '%5C', '%0A', '%XX', '%FF', '&#9;', ' ', 'missing/'):
            raw = make_epub3(zip_path='OEBPS/' + name, href=href + name, nav_href=quote(name))
            with self.subTest(prefix=href), self.assertRaises(ValueError):
                get_spine_documents(raw)
        orphan = _rewrite(make_epub3(), 'OEBPS/content.opf', b'href="cover.png"',
                          b'href="[Missing 1].png"')
        with self.assertRaisesRegex(ValueError, 'Missing EPUB manifest resource'):
            get_spine_documents(orphan)

    def test_brackets_in_fragment_do_not_allow_raw_spaces(self):
        raw = make_epub3(nav_href='chap one.xhtml#[1]')
        with self.assertRaisesRegex(ValueError, 'Invalid URI in nav href'):
            get_spine_documents(raw)

    def test_bad_spelling_is_rejected_even_with_a_matching_member(self):
        for href in ('Text/[Bad %xx].xhtml', 'Text/[Bad ^].xhtml', 'Text/[Bad %FF].xhtml',
                     'Text/[Bad %00].xhtml', 'Text/[Bad %5C].xhtml', 'Text/[Bad%20].xhtml#bad',
                     'Text/[Bad \x85].xhtml', 'Text/[Bad %C2%85].xhtml'):
            raw = make_epub3(zip_path='OEBPS/' + unquote(href), href=href)
            with self.subTest(href=href), self.assertRaisesRegex(ValueError, 'Invalid|fragment|Unsafe'):
                get_spine_documents(raw)

    def test_generated_smil_and_manifest_still_require_escaped_spaces(self):
        name = '[Part 1].xhtml'
        built, _ = _build(make_epub3(zip_path='OEBPS/' + name, href=name))
        for target in ('OEBPS/content.opf', 'OEBPS/[Part 1].smil'):
            bad = _rewrite(built, target, quote(name).encode(), name.encode())
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, 'Invalid URI'):
                validate_epub_readaloud(bad)
