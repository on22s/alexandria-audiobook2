"""Upload warnings count and place what generation refuses, and only a root tag is repaired (#4681)."""
import io
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from hypothesis import given, strategies as st

import epub_package
import ruijerd_epub_text_import as text_import
from epub_readaloud import validate_epub_readaloud
from source_encoding import get_decoded_source_text
from tests import hypothesis_profile  # noqa: F401 - install the shared deterministic profile
from tests.test_epub_hidden_attribute import make_epub, make_multi_epub
from tests.test_epub_readaloud import _put_member
from tests.test_epub_readaloud_uri import _build, _rewrite, make_epub2, make_epub3
from tests.test_issue_4649_4651_epub_upload_links import CONTROL_KEY, OPF, OPF_XMLNS, _import, _open_package, _upload
from three_pass_generate import prepare_source_text

_PAGE = '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title></head><body>%s</body></html>'


def _get_places(raw):
    """Return each named place as (file, line, words), after a check against the imported text."""
    text, notice = _import(raw)
    values = notice['readaloud_warning_values']
    places = [place for place in values['places'].split('; ') if not place.startswith('and ')]
    result = []
    for place in places:
        file, rest = place.split(', line ', 1)
        line, words = rest.split(' of the imported text ', 1)
        result.append((file, int(line), words[2:-2]))
    return text, values, result


class RepairedMojibakeWarningTests(unittest.IsolatedAsyncioTestCase):
    """Generation repairs misread text first, and the repair can expose a hidden character."""
    CLEAN = ('Mara said, “It’s late.”', 'The café \u202ewas closed.', 'They left — “all\u202d of them” — at six.')

    def _patch_ftfy(self):
        # app/env can lack ftfy, and CI has it. Both must run the same decision.
        def fix(text, **_options):
            for codec in ('latin-1', 'cp1252'):
                try:
                    return SimpleNamespace(text=text.encode(codec).decode('utf-8'))
                except UnicodeError:
                    continue
            return SimpleNamespace(text=text)
        return patch.dict(sys.modules, ftfy=SimpleNamespace(fix_and_explain=fix))

    def _book(self, codec, lines=CLEAN):
        return make_epub(''.join(f'<p>{line.encode().decode(codec)}</p>' for line in lines), toc_links=[])

    def test_the_count_and_the_places_describe_the_repaired_text(self):
        for codec in ('latin-1', 'cp1252'):
            # Windows-1252 has no character for the last byte of a closing quote.
            lines = [line.replace('”', '’') for line in self.CLEAN] if codec == 'cp1252' else self.CLEAN
            with self.subTest(codec=codec), self._patch_ftfy():
                text, values, places = _get_places(self._book(codec, lines))
                self.assertNotIn('\u202e', text)
                self.assertEqual((2, 'U+202D, U+202E'), (values['count'], values['characters']))
                self.assertEqual([('OEBPS/ch1.xhtml', 3, lines[1].replace('\u202e', '[U+202E]')),
                                  ('OEBPS/ch1.xhtml', 5, lines[2].replace('\u202d', '[U+202D]'))], places)
                with self.assertRaisesRegex(ValueError, 'unsafe control characters'):
                    prepare_source_text(get_decoded_source_text(text.encode())[0])

    async def test_the_upload_never_reports_zero_characters(self):
        with self._patch_ftfy():
            response = await _upload(self._book('latin-1', self.CLEAN[:2]))
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(CONTROL_KEY, response.json()['readaloud_warning_key'])
        self.assertIn('because of 1 invisible control character (U+202E). It is in OEBPS/ch1.xhtml, line 3 ',
                      response.json()['readaloud_warning'])

    def test_a_repair_that_removes_every_control_gives_no_warning(self):
        with self._patch_ftfy():
            text, notice = _import(self._book('latin-1', ('Mara said, “It’s late.”', 'The café was closed.')))
        self.assertIn('\x80', text)
        self.assertNotEqual(CONTROL_KEY, notice.get('readaloud_warning_key'))


class AddedTitleFileTests(unittest.TestCase):
    """An added title comes from the contents file, whatever the page also holds."""

    def test_a_title_and_its_page_can_both_have_a_character(self):
        body = '<p>First \x9d words.</p><p>Second line.</p>'
        for raw, member, page in (
                (make_epub(body, toc_links=[('ch1.xhtml', 'The \x9dGate')]), 'OEBPS/nav.xhtml', 'OEBPS/ch1.xhtml'),
                (_rewrite(make_epub2(body=body), 'OEBPS/toc.ncx', b'>Chapter One<', '>The \x9dGate<'.encode()),
                 'OEBPS/toc.ncx', 'OEBPS/chap one.xhtml')):
            with self.subTest(member=member):
                _, values, places = _get_places(raw)
                self.assertEqual(2, values['count'])
                self.assertEqual([(member, 1, 'The [U+009D]Gate'), (page, 3, 'First [U+009D] words.')], places)

    def test_titles_inside_a_page_keep_their_own_file(self):
        body = ('<p>\u200b</p><p>Start\x9d.</p><p id="b">Middle.</p><p>\u200b</p><p id="c">Later\x85.</p><p>End.</p>')
        links = [('ch1.xhtml#c', 'Third \x9dgate'), ('ch1.xhtml#b', 'Second gate'), ('ch1.xhtml#b', 'Other\x9d gate')]
        text, values, places = _get_places(make_epub(body, toc_links=links))
        self.assertEqual(4, values['count'])
        self.assertEqual([('OEBPS/ch1.xhtml', 'Start[U+009D].'), ('OEBPS/nav.xhtml', 'Other[U+009D] gate'),
                          ('OEBPS/nav.xhtml', 'Third [U+009D]gate')], [(file, words) for file, _, words in places])
        for _, line, words in places:
            self.assertEqual(words.replace('[U+009D]', '\x9d'), text.split('\n')[line - 1])
        self.assertTrue(values['places'].endswith('; and 1 more'))

    def test_a_page_that_starts_with_a_removed_control_still_lines_up(self):
        # strip() removes U+0085 at the start of the page, before the first line.
        raw = make_multi_epub([('a.xhtml', _PAGE % '<p>\x85</p><p>\x85</p><p id="x">Calm.</p><p>Bad \x9d.</p>'),
                               ('b.xhtml', _PAGE % '<p>Also \x9d.</p>')])
        text, _, places = _get_places(raw)
        self.assertEqual({'OEBPS/a.xhtml': 'Bad [U+009D].', 'OEBPS/b.xhtml': 'Also [U+009D].'},
                         {file: words for file, _, words in places})
        for _, line, words in places:
            self.assertEqual(words.replace('[U+009D]', '\x9d'), text.split('\n')[line - 1])

    @given(body=st.lists(st.sampled_from(['Calm.', 'Bad \x9d.', '\x85', '\u200b', ' ', 'Two\nlines \x9d', '\x9d']),
                         min_size=1, max_size=7),
           titles=st.lists(st.tuples(st.integers(0, 7), st.sampled_from(['Gate', 'Bad \x9d gate', '\x9d'])), max_size=4))
    def test_every_line_belongs_to_the_part_that_wrote_it(self, body, titles):
        # Mark each part with its own letter, so the text itself says who wrote a line.
        text = '\n\n'.join(line.replace('.', '.B') for line in body)
        starts = [sum(len(line.replace('.', '.B')) + 2 for line in body[:number]) for number in range(len(body))]
        rows = [{'position': starts[min(place, len(starts) - 1)], 'label': 'N' + label, 'reason': 'insert_navigation_label'}
                for place, label in titles]
        rows.insert(len(rows) // 2, {'position': None, 'label': 'Near', 'reason': 'unresolved_anchor'})
        rows.append({'position': starts[-1], 'label': 'Near', 'reason': 'label_already_near_target'})
        added = text_import._insert_epub_toc_titles(text, {}, [], decisions=rows)
        lines = text_import._get_added_title_lines(text, added, rows)
        self.assertEqual([number for number, line in enumerate(added.strip().split('\n')) if line.startswith('N')],
                         sorted(lines))


class RootPackageTagTests(unittest.TestCase):
    REPEATED = OPF_XMLNS + b' ' + OPF_XMLNS

    def test_a_nested_package_tag_is_not_repaired(self):
        nested = b'<package ' + self.REPEATED + b'/>'
        for place, raw in (
                ('metadata', _rewrite(make_epub3(), OPF, b'</metadata>', nested + b'</metadata>')),
                ('after the metadata', _rewrite(make_epub3(), OPF, b'</metadata>', b'</metadata>' + nested)),
                ('under a repaired root', _rewrite(_rewrite(make_epub3(), OPF, b'</metadata>', nested + b'</metadata>'),
                                                   OPF, b'<package ' + OPF_XMLNS, b'<package ' + self.REPEATED))):
            with self.subTest(place=place), self.assertRaisesRegex(ET.ParseError, 'duplicate attribute'):
                _open_package(raw)

    def test_only_a_fault_in_the_root_tag_changes_the_bytes(self):
        root, nested = b'<package ' + self.REPEATED + b'>', b'<a:package ' + self.REPEATED + b'/>'
        fixed = b'<package ' + OPF_XMLNS + b'>'
        for start in (b'', b'<?xml version="1.0"?>\n', b'<!-- <package> --><?note <package?>'):
            with self.subTest(start=start):
                self.assertEqual(start + fixed + nested + b'</package>',
                                 epub_package.get_opf_without_repeated_xmlns(start + root + nested + b'</package>'))
                for sound in (b'<package>', fixed, b'<other>'):
                    raw = start + sound + nested + b'</package>'
                    self.assertEqual(raw, epub_package.get_opf_without_repeated_xmlns(raw))

    def test_a_finished_export_must_be_well_formed(self):
        built, _ = _build(make_epub3())
        self.assertEqual(1, validate_epub_readaloud(built)['toc_links'])
        with epub_package.zipfile.ZipFile(io.BytesIO(built)) as archive:
            opf = archive.read(OPF)
        start = opf.index(b' xmlns')
        end = opf.index(b'"', opf.index(b'"', start) + 1) + 1
        damaged = _put_member(built, OPF, opf[:end] + b' xmlns="urn:x" xmlns="urn:x"' + opf[end:])
        self.assertTrue(_open_package(damaged, include_details=True)[2]['repeated_xmlns_repair_applied'])
        with self.assertRaisesRegex(ET.ParseError, 'duplicate attribute'):
            validate_epub_readaloud(damaged)


if __name__ == '__main__':
    unittest.main()
