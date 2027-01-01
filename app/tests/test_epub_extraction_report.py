import hashlib
import io
import json
import tempfile
from pathlib import Path
import unittest
import zipfile

from epub_extraction_report import (EpubExtractionReport, MAX_REPORT_FIELD_CHARS,
                                   MAX_REPORT_ROWS_BYTES)


def _serialized_row_bytes(row):
    """The 128 KiB accounting unit: JSON bytes plus the ``", "`` separator."""
    return len(json.dumps(row, ensure_ascii=False).encode('utf-8')) + 2
from epub_package import EpubAmbiguousResourceError, EpubMissingSpineResourceError
from routers import script
from tests import test_upload_publication_source as uploads


def archive(*, navigation='epub3', body=None, extra_manifest='', extra_spine='', malformed_nav=False):
    content = body or ('<html><head><title>Repeated generic title</title></head><body>'
        '<p>Before the first target. Café 42.</p><p id="later">Later words.</p>'
        '<p id="first">First words.</p><p id="first">Duplicate anchor words.</p></body></html>')
    links = [('body.xhtml#first', 'First title'), ('body.xhtml#later', 'Later title'),
             ('body.xhtml#missing', 'Missing title'), ('body.xhtml#first', 'First title'),
             ('outside.xhtml', 'Outside title')]
    if navigation == 'epub3':
        nav_item = '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
        nav = '<html xmlns:epub="http://www.idpf.org/2007/ops"><nav epub:type="toc">' + ''.join(
            f'<a href="{target}">{label}</a>' for target, label in links) + '</nav></html>'
        nav_path = 'nav.xhtml'
    else:
        nav_item = '<item id="nav" href="nav.ncx" media-type="application/x-dtbncx+xml"/>'
        nav = '<ncx><navMap>' + ''.join(f'<navPoint><navLabel><text>{label}</text></navLabel>'
            f'<content src="{target}"/></navPoint>' for target, label in links) + '</navMap></ncx>'
        nav_path = 'nav.ncx'
    package = ('<package><manifest><item id="body" href="body.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="second" href="second.xhtml" media-type="application/xhtml+xml"/>' + nav_item + extra_manifest
        + '</manifest><spine toc="nav"><itemref idref="second"/><itemref idref="body"/>' + extra_spine + '</spine></package>')
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w') as target:
        for name, text in [('META-INF/container.xml', '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfile full-path="book.opf"/></container>'), ('book.opf', package),
            ('body.xhtml', content), ('second.xhtml', '<html><head><title>Repeated generic title</title></head><body><p>Spine starts here.</p></body></html>'),
            (nav_path, '<broken' if malformed_nav else nav)]:
            target.writestr(zipfile.ZipInfo(name), text)
    return output.getvalue()


class EpubExtractionReportTests(unittest.TestCase):
    def extract(self, raw, report=True):
        return script.extract_epub_text('not-on-disk.epub', archive_bytes=raw, include_report=report)

    def test_epub2_and_epub3_reports_preserve_exact_extraction_and_spine_order(self):
        for navigation in ('epub2', 'epub3'):
            with self.subTest(navigation=navigation):
                raw = archive(navigation=navigation)
                expected = self.extract(raw, False)
                text, report = self.extract(raw)
                self.assertEqual(expected.encode(), text.encode())
                self.assertTrue(text.startswith('Spine starts here.'))
                self.assertNotIn('Repeated generic title', text)
                self.assertIn('Before the first target. Café 42.', text)
                self.assertLess(text.index('Later title'), text.index('First title'))
                self.assertEqual(hashlib.sha256(raw).hexdigest(), report['source_sha256'])
                self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), report['extracted_text_sha256'])
                self.assertEqual(['second.xhtml', 'body.xhtml'], [row['resource'] for row in report['rows'] if row['kind'] == 'spine'])
                self.assertEqual([0, 1], [row['index'] for row in report['rows'] if row['kind'] == 'spine'])
                self.assertEqual(raw, archive(navigation=navigation))

    def test_unresolved_duplicate_and_outside_targets_are_explicit(self):
        text, report = self.extract(archive())
        targets = [row for row in report['rows'] if row['kind'] == 'navigation_target']
        self.assertEqual(1, text.count('First title'))
        self.assertNotIn('Missing title', text)
        self.assertNotIn('Outside title', text)
        self.assertIn('unresolved_anchor', [row['reason'] for row in targets])
        self.assertIn('duplicate_navigation_entry', [row['reason'] for row in targets])
        self.assertIn('missing_archive_resource', [row['reason'] for row in targets])
        resolved = next(row for row in targets if row['fragment'] == 'first' and row['reason'] == 'insert_navigation_label')
        self.assertEqual(2, resolved['anchor_occurrences'])
        self.assertGreater(resolved['position'], 0)
        self.assertIn('Duplicate anchor words.', text)

    def test_missing_resources_and_malformed_navigation_preserve_fallback(self):
        # Malformed navigation and deliberately non-text (image) spine entries
        # still import with the existing fallback.
        raw_nav_and_image = archive(
            malformed_nav=True,
            extra_manifest='<item id="image" href="image.png" media-type="image/png"/>',
            extra_spine='<itemref idref="image"/>')
        text, report = self.extract(raw_nav_and_image)
        self.assertEqual(self.extract(raw_nav_and_image, False), text)
        reasons = {row.get('reason') for row in report['rows']}
        self.assertTrue({'missing_or_malformed_navigation', 'non_html_resource',
                         'epub3_unavailable_or_empty_try_epub2'} <= reasons)
        self.assertNotIn('First title', text)

        # Missing spine resources now stop the import (#2324) instead of
        # silently dropping chapters, both for missing archive members and
        # for spine idrefs absent from the manifest.
        raw_missing_member = archive(
            malformed_nav=True,
            extra_manifest='<item id="lost" href="lost.xhtml" media-type="application/xhtml+xml"/>',
            extra_spine='<itemref idref="lost"/>')
        for include_report in (True, False):
            with self.subTest(case='missing_member', include_report=include_report):
                with self.assertRaises(EpubMissingSpineResourceError) as ctx:
                    self.extract(raw_missing_member, report=include_report)
                self.assertIn('spine index 2', str(ctx.exception))
                self.assertIn("'lost.xhtml'", str(ctx.exception))

        raw_missing_idref = archive(
            malformed_nav=True,
            extra_spine='<itemref idref="unknown"/>')
        for include_report in (True, False):
            with self.subTest(case='missing_idref', include_report=include_report):
                with self.assertRaises(EpubMissingSpineResourceError) as ctx:
                    self.extract(raw_missing_idref, report=include_report)
                self.assertIn('spine index 2', str(ctx.exception))
                self.assertIn("'unknown'", str(ctx.exception))

    def test_tolerant_xhtml_and_existing_title_suppression_are_reported_without_repair(self):
        raw = archive(body='<html><body><p>First title</p><p id="first">First title</p><p>Unclosed words &amp; 10')
        text, report = self.extract(raw)
        self.assertEqual(self.extract(raw, False), text)
        self.assertIn('Unclosed words & 10', text)
        self.assertIn('label_already_near_target', [row.get('reason') for row in report['rows']])
        self.assertIn('tolerant_html_parser', report['formatting'])

    def test_changed_text_and_archive_cannot_reuse_snapshot_identity(self):
        original, report = self.extract(archive())
        changed, newer = self.extract(archive(body='<p>Edited source.</p>'))
        self.assertNotEqual(report['source_sha256'], newer['source_sha256'])
        self.assertNotEqual(report['extracted_text_sha256'], newer['extracted_text_sha256'])
        self.assertNotEqual(report['extracted_text_sha256'], hashlib.sha256((original + ' edited').encode()).hexdigest())
        self.assertEqual('captured_archive_and_import_text_not_current_editor', report['identity_scope'])

    def test_report_budget_and_field_truncation_never_replace_text_identity(self):
        report = EpubExtractionReport(b'captured synthetic archive')
        for index in range(2000):
            report.apply_row('navigation_target', index=index, label='あ' * 2000)
        result = report.get_report('Unchanged source')
        self.assertGreater(result['omitted_rows'], 0)
        self.assertFalse(result['detail_complete'])
        self.assertEqual(result['omitted_rows'], result['omitted_rows_by_kind']['navigation_target'])
        self.assertEqual(2000, len(result['rows']) + result['omitted_rows'])
        self.assertEqual(['label'], result['rows'][0]['truncated_fields'])
        self.assertLess(len(json.dumps(result, ensure_ascii=False).encode()), MAX_REPORT_ROWS_BYTES + 4096)
        self.assertEqual(hashlib.sha256(b'Unchanged source').hexdigest(), result['extracted_text_sha256'])

    def test_identity_budget_is_reserved_after_navigation_detail_fills(self):
        report = EpubExtractionReport(b'archive')
        for index in range(2000):
            report.apply_row('navigation_target', label='x' * 512)
        for index in range(140):
            report.apply_row('spine', index=index, resource_sha256='a' * 64, text_sha256='b' * 64)
        result = report.get_report('text')
        self.assertEqual(140, sum(row['kind'] == 'spine' for row in result['rows']))
        self.assertNotIn('spine', result['omitted_rows_by_kind'])

    def test_merged_recovery_detail_cannot_exceed_the_group_or_report_budget(self):
        # #2480: a merge used to add contexts/fields after admission without
        # ever re-checking the detail budget. Fill that group to the brim, then
        # merge a large new field into an early row. The merge must be refused,
        # the admitted row (and its truncation report) must stay untouched, and
        # the counters must not claim completeness the bytes cannot back.
        half = MAX_REPORT_ROWS_BYTES // 2
        long_href = 'OPS/' + 'a' * 600 + '.xhtml'
        long_member = 'OPS/CASE-' + 'A' * 600 + '.XHTML'
        cases = (('ascii', 'x' * MAX_REPORT_FIELD_CHARS),
                 ('multibyte', '\U0001F600' * MAX_REPORT_FIELD_CHARS))
        for label, added in cases:
            with self.subTest(case=label):
                report = EpubExtractionReport(b'synthetic archive #2480')
                report.apply_resource_recovery(
                    context='spine', href=long_href, member=long_member)
                row = report.rows[0]
                self.assertEqual(['href', 'member'], row['truncated_fields'])
                detail_before = report.row_bytes_by_group['detail']

                index = 0
                while half - report.row_bytes_by_group['detail'] >= 400:
                    report.apply_row('navigation_target', index=index)
                    index += 1
                # Near-full identity keeps the whole-report bound in play too.
                while half - report.row_bytes_by_group['identity'] >= 400:
                    report.apply_row('spine', index=index, item_id=f'i{index}')
                    index += 1

                report.apply_resource_recovery(
                    context='navigation_target', href=long_href,
                    member=long_member, declared_href=added)

                self.assertEqual(['spine'], row['contexts'])
                self.assertNotIn('declared_href', row)
                self.assertEqual(['href', 'member'], row['truncated_fields'])
                self.assertEqual(1, report.omitted_detail_updates)
                self.assertEqual(0, report.omitted_rows)
                self.assertEqual(detail_before + sum(
                    _serialized_row_bytes(item)
                    for item in report.rows[1:]
                    if item['kind'] == 'navigation_target'), report.row_bytes_by_group['detail'])
                self.assertLessEqual(report.row_bytes_by_group['detail'], half)
                self.assertEqual(
                    report.row_bytes,
                    report.row_bytes_by_group['identity']
                    + report.row_bytes_by_group['detail'])
                self.assertEqual(
                    report.row_bytes,
                    sum(_serialized_row_bytes(item) for item in report.rows))
                self.assertLessEqual(
                    len(json.dumps(report.rows, ensure_ascii=False).encode('utf-8')),
                    MAX_REPORT_ROWS_BYTES)
                result = report.get_report('Unchanged source')
                self.assertEqual(1, result['omitted_detail_updates'])
                self.assertFalse(result['detail_complete'])
                self.assertEqual(hashlib.sha256(b'Unchanged source').hexdigest(),
                                 result['extracted_text_sha256'])

    def test_merged_recovery_detail_at_the_exact_boundary_is_admitted(self):
        # A merge whose serialized delta lands exactly on the half-budget line
        # is admitted, and the next byte is refused: the check is ``>`` like
        # ``apply_row``'s, not a stricter ``>=``.
        half = MAX_REPORT_ROWS_BYTES // 2
        report = EpubExtractionReport(b'boundary')
        report.apply_resource_recovery(context='spine', href='OPS/a.xhtml',
                                       member='OPS/A.xhtml')
        row = report.rows[0]

        index = 0
        while half - report.row_bytes_by_group['detail'] > 100:
            report.apply_row('navigation_target', index=index)
            index += 1
        remaining = half - report.row_bytes_by_group['detail']
        self.assertGreater(remaining, 0)

        def delta(value):
            candidate = dict(row)
            candidate['contexts'] = list(row['contexts']) + ['navigation_target']
            candidate['declared_href'] = value
            return _serialized_row_bytes(candidate) - _serialized_row_bytes(row)

        width = next(width for width in range(1, MAX_REPORT_FIELD_CHARS + 1)
                     if delta('x' * width) == remaining)
        report.apply_resource_recovery(context='navigation_target',
                                       href='OPS/a.xhtml', member='OPS/A.xhtml',
                                       declared_href='x' * width)
        self.assertEqual(0, report.omitted_detail_updates)
        self.assertEqual(half, report.row_bytes_by_group['detail'])
        self.assertEqual(['spine', 'navigation_target'], row['contexts'])
        self.assertEqual('x' * width, row['declared_href'])

        report.apply_resource_recovery(context='ncx', href='OPS/a.xhtml',
                                       member='OPS/A.xhtml', spine_index=1)
        self.assertEqual(1, report.omitted_detail_updates)
        self.assertEqual(['spine', 'navigation_target'], row['contexts'])
        self.assertNotIn('spine_index', row)
        self.assertLessEqual(report.row_bytes_by_group['detail'], half)

    def test_repeated_recovery_merges_accumulate_and_then_refuse_new_detail(self):
        # Repeated merges into one row keep the accounting exact until the
        # detail group is full; from then on new detail is refused, an
        # identical repeat is a no-op, and the original row order/context
        # order never changes.
        half = MAX_REPORT_ROWS_BYTES // 2
        report = EpubExtractionReport(b'repeated merges')
        report.apply_resource_recovery(context='spine', href='OPS/a.xhtml',
                                       member='OPS/A.xhtml')
        row = report.rows[0]
        report.apply_row('package', resource='OPS/content.opf')
        first_row_count = len(report.rows)

        accepted = []
        for index in range(1000):
            report.apply_resource_recovery(
                context='navigation_target', href='OPS/a.xhtml',
                member='OPS/A.xhtml', **{f'field_{index}': 'x' * 120})
            if f'field_{index}' in row:
                accepted.append(index)
            self.assertLessEqual(report.row_bytes_by_group['detail'], half)
        self.assertTrue(accepted)
        self.assertLess(len(accepted), 1000)
        self.assertEqual(first_row_count, len(report.rows))
        self.assertIs(row, report.rows[0])
        self.assertEqual(['spine', 'navigation_target'], row['contexts'])
        self.assertGreater(report.omitted_detail_updates, 0)
        self.assertLessEqual(report.row_bytes_by_group['detail'], half)
        self.assertEqual(
            report.row_bytes,
            sum(_serialized_row_bytes(item) for item in report.rows))

        refused_before = report.omitted_detail_updates
        report.apply_resource_recovery(
            context='navigation_target', href='OPS/a.xhtml',
            member='OPS/A.xhtml', **{f'field_{accepted[0]}': 'x' * 120})
        self.assertEqual(refused_before, report.omitted_detail_updates)
        self.assertEqual(['spine', 'navigation_target'], row['contexts'])

    def test_path_only_report_matches_captured_bytes(self):
        raw = archive()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.epub'
            path.write_bytes(raw)
            self.assertEqual(self.extract(raw), script.extract_epub_text(str(path), include_report=True))

    def test_skipped_spine_targets_and_empty_body_labels_are_explained(self):
        raw = archive(extra_manifest='<item id="lost" href="lost.xhtml" media-type="application/xhtml+xml"/><item id="image" href="image.png" media-type="image/png"/>',
                      extra_spine='<itemref idref="image"/>', body='<html><body></body></html>')
        output = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(raw)) as original, zipfile.ZipFile(output, 'w') as updated:
            for info in original.infolist():
                content = original.read(info)
                if info.filename == 'nav.xhtml':
                    content = content.replace(b'</nav>', b'<a href="lost.xhtml">Lost</a><a href="image.png">Image</a><a href="body.xhtml">Empty chapter</a><a href="https://example.org">External</a><a>Absent</a><a href="body.xhtml"></a></nav>')
                updated.writestr(info, content)
        raw = output.getvalue()
        text, report = self.extract(raw)
        self.assertEqual(self.extract(raw, False), text)
        targets = {row['label']: row['reason'] for row in report['rows'] if row['kind'] == 'navigation_target'}
        self.assertEqual('missing_archive_resource', targets['Lost'])
        self.assertEqual('non_html_resource', targets['Image'])
        self.assertIn('navigation_label_only', [row.get('reason') for row in report['rows']])
        self.assertTrue({'unsupported_target', 'missing_href', 'empty_label'} <= {row['reason'] for row in report['rows'] if row['kind'] == 'navigation_link'})


class EpubReportUploadTests(unittest.IsolatedAsyncioTestCase):
    async def test_upload_keeps_both_warning_translations_without_report(self):
        from tests.test_epub_readaloud import _put_member
        nav = ('<?xml version="1.0" encoding="GBK"?>'
               '<html xmlns:epub="http://www.idpf.org/2007/ops"><nav epub:type="toc">'
               '<a href="body.xhtml">尴尬</a></nav></html>')
        xhtml = 'xmlns="http://www.w3.org/1999/xhtml"'
        raw = _put_member(
            archive(body=f'<html {xhtml}><head><title>Repeated generic title</title></head><body>'
                         '<p>Before the first target. Café 42.</p><p id="later">Later words.</p>'
                         '<p id="first">First words.</p><p id="first">Duplicate anchor words.</p></body></html>'),
            'second.xhtml',
            (f'<html {xhtml}><head><title>Repeated generic title</title></head>'
             '<body><p>Spine starts here.</p></body></html>').encode(),
        )
        raw = _put_member(raw, 'nav.xhtml', nav.encode())
        for combined in (False, True):
            async with uploads.UploadPublicationSourceTests().environment() as (_, directory, client):
                book = _put_member(raw, 'OPS/./asset.css', b'') if combined else raw
                response = await client.post('/api/upload?select_active=false', files={'file': ('sample.epub', book)})
                self.assertEqual(200, response.status_code, response.text)
                data = response.json()
                self.assertNotIn('extraction_report', data)
                self.assertIn('two encodings', data['readaloud_warning'])
                if combined:
                    self.assertIn('OPS/./asset.css', data['readaloud_warning'])
                    self.assertEqual('script.upload.unsafe-member', data['readaloud_warning_key'])
                    self.assertEqual({'member': 'OPS/./asset.css'}, data['readaloud_warning_values'])
                    self.assertTrue(data['ambiguous_navigation_encoding'])
                else:
                    self.assertEqual('script.upload.ambiguous-navigation', data['readaloud_warning_key'])
                    self.assertEqual({}, data['readaloud_warning_values'])

    async def test_export_warning_is_visible_without_report_opt_in(self):
        from tests.test_epub_readaloud import _put_member
        raw = _put_member(archive(), 'OPS/./asset.css', b'')
        async with uploads.UploadPublicationSourceTests().environment() as (_, directory, client):
            for flag in ('false', 'true'):
                response = await client.post('/api/upload?select_active=false&include_extraction_report=' + flag,
                                             files={'file': ('sample.epub', raw)})
                self.assertEqual(200, response.status_code, response.text)
                data = response.json()
                self.assertIn('Read-along export', data.get('readaloud_warning', ''))
                self.assertEqual('script.upload.unsafe-member', data.get('readaloud_warning_key'))
                self.assertEqual({'member': 'OPS/./asset.css'}, data.get('readaloud_warning_values'))
                self.assertEqual(flag == 'true', 'extraction_report' in data)
                if flag == 'true':
                    self.assertEqual(data['readaloud_warning'], data['extraction_report']['readaloud_warning'])

    async def test_the_notice_of_the_older_html_reader_reaches_the_page(self):
        from tests.test_epub_hidden_attribute import make_epub
        raw = make_epub('', raw_document='<html><body><td>One.</td><td>Two.</td></body></html>', media_type='text/html')
        async with uploads.UploadPublicationSourceTests().environment() as (_, directory, client):
            response = await client.post('/api/upload?select_active=false', files={'file': ('sample.epub', raw)})
        self.assertEqual(200, response.status_code, response.text)
        data = response.json()
        self.assertEqual({'count': 1, 'resource': 'OEBPS/ch1.xhtml', 'command': ''}, data['html_reader_warning'])
        self.assertIn('older HTML reader', data['readaloud_warning'])  # for a client that does not know the field

    async def test_opt_in_response_matches_published_text_and_default_upload(self):
        async with uploads.UploadPublicationSourceTests().environment() as (_, directory, client):
            raw = archive()
            first = await client.post('/api/upload?select_active=false', files={'file': ('sample.epub', raw)})
            self.assertEqual(200, first.status_code, first.text)
            self.assertNotIn('extraction_report', first.json())
            path = Path(first.json()['path'])
            before = path.read_bytes()
            second = await client.post('/api/upload?select_active=false&include_extraction_report=true', files={'file': ('sample.epub', raw)})
            self.assertEqual(200, second.status_code, second.text)
            self.assertEqual(before, path.read_bytes())
            self.assertTrue(second.json()['reused'])
            self.assertEqual(hashlib.sha256(before).hexdigest(), second.json()['extraction_report']['extracted_text_sha256'])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), second.json()['extraction_report']['source_sha256'])
            captured = {item.name: item.read_bytes() for item in directory.iterdir()}
            failed = await client.post('/api/upload?select_active=false&include_extraction_report=true', files={'file': ('bad.epub', b'bad zip')})
            self.assertEqual(400, failed.status_code)
            self.assertEqual(captured, {item.name: item.read_bytes() for item in directory.iterdir()})

    async def test_upload_surfaces_missing_and_ambiguous_spine_refusals(self):
        missing = _three_chapter_epub(omit=('OPS/two.xhtml',))
        ambiguous = _three_chapter_epub(
            rename={'OPS/two.xhtml': 'OPS/Two.xhtml'},
            extra_members={'OPS/TWO.xhtml': '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Other.</p></body></html>'})
        async with uploads.UploadPublicationSourceTests().environment() as (_, directory, client):
            before = {item.name: item.read_bytes() for item in directory.iterdir()}
            res_missing = await client.post('/api/upload?select_active=false',
                                            files={'file': ('missing.epub', missing)})
            self.assertEqual(400, res_missing.status_code, res_missing.text)
            self.assertIn('Missing EPUB spine resource at spine index 1', res_missing.json()['detail'])
            self.assertIn("'OPS/two.xhtml'", res_missing.json()['detail'])

            res_ambig = await client.post('/api/upload?select_active=false',
                                          files={'file': ('ambig.epub', ambiguous)})
            self.assertEqual(400, res_ambig.status_code, res_ambig.text)
            self.assertIn('Ambiguous EPUB resource at spine index 1', res_ambig.json()['detail'])
            self.assertIn("'OPS/two.xhtml'", res_ambig.json()['detail'])
            self.assertIn("'OPS/Two.xhtml'", res_ambig.json()['detail'])
            self.assertIn("'OPS/TWO.xhtml'", res_ambig.json()['detail'])
            self.assertEqual(before, {item.name: item.read_bytes() for item in directory.iterdir()})


def _three_chapter_epub(*, navigation='epub3', rename=None, omit=(), extra_members=None,
                        spine_refs=None, extra_manifest='', nav_links=None,
                        nav_in_spine=False, hrefs=None, duplicate_members=None,
                        declare_ncx_toc=True, ncx_media_type='application/x-dtbncx+xml'):
    """Build a synthetic 3-chapter EPUB under OPS/ for #2324 and #2325 tests."""
    rename = dict(rename or {})
    hrefs = dict(hrefs or {})
    omit_set = set(omit)
    ch1 = '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Chapter one words.</p></body></html>'
    ch2 = '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Chapter two words.</p></body></html>'
    ch3 = '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Chapter three words.</p></body></html>'
    links = nav_links if nav_links is not None else [
        ('one.xhtml', 'First Heading'),
        ('two.xhtml', 'Second Heading'),
        ('three.xhtml', 'Third Heading'),
    ]
    if navigation == 'epub3':
        nav_item = '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
        nav_body = (
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            '<body><nav epub:type="toc"><ol>'
            + ''.join(f'<li><a href="{href}">{label}</a></li>' for href, label in links)
            + '</ol></nav></body></html>'
        )
        nav_member = 'OPS/nav.xhtml'
        spine_toc = ''
    else:
        nav_item = f'<item id="ncx" href="toc.ncx" media-type="{ncx_media_type}"/>'
        nav_body = (
            '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1"><navMap>'
            + ''.join(
                f'<navPoint id="n{i}"><navLabel><text>{label}</text></navLabel>'
                f'<content src="{href}"/></navPoint>'
                for i, (href, label) in enumerate(links, 1))
            + '</navMap></ncx>'
        )
        nav_member = 'OPS/toc.ncx'
        spine_toc = ' toc="ncx"' if declare_ncx_toc else ''
    manifest_xml = (
        nav_item
        + f'<item id="one" href="{hrefs.get("one", "one.xhtml")}" media-type="application/xhtml+xml"/>'
        + f'<item id="two" href="{hrefs.get("two", "two.xhtml")}" media-type="application/xhtml+xml"/>'
        + f'<item id="three" href="{hrefs.get("three", "three.xhtml")}" media-type="application/xhtml+xml"/>'
        + extra_manifest
    )
    if spine_refs is None:
        spine_xml = ('<itemref idref="nav"/>' if nav_in_spine and navigation == 'epub3' else '') + (
            '<itemref idref="one"/><itemref idref="two"/><itemref idref="three"/>'
        )
    else:
        spine_xml = ''.join(spine_refs)
    opf = (
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="u">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:identifier id="u">urn:test:2324-2325</dc:identifier>'
        '<dc:title>Synthetic</dc:title><dc:language>en</dc:language></metadata>'
        f'<manifest>{manifest_xml}</manifest>'
        f'<spine{spine_toc}>{spine_xml}</spine></package>'
    )
    members = {
        'OPS/one.xhtml': ch1,
        'OPS/two.xhtml': ch2,
        'OPS/three.xhtml': ch3,
        nav_member: nav_body,
    }
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w') as target:
        target.writestr('mimetype', 'application/epub+zip')
        target.writestr(
            'META-INF/container.xml',
            '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>')
        target.writestr('OPS/content.opf', opf)
        for name, data in members.items():
            if name in omit_set:
                continue
            target.writestr(rename.get(name, name), data)
        for name, data in (extra_members or {}).items():
            target.writestr(name, data)
        for name, data in (duplicate_members or {}).items():
            # A second member with the same name: zipfile reads the last one.
            target.writestr(name, data)
    return output.getvalue()


class EpubSpineResolutionAndMissingResourceTests(unittest.TestCase):
    def extract(self, raw, report=True):
        return script.extract_epub_text('synthetic.epub', archive_bytes=raw, include_report=report)

    def test_exact_match_is_unchanged_and_records_no_recovery(self):
        raw = _three_chapter_epub()
        text, report = self.extract(raw)
        self.assertEqual(self.extract(raw, False), text)
        self.assertEqual(
            'First Heading\n\nChapter one words.\n\n'
            'Second Heading\n\nChapter two words.\n\n'
            'Third Heading\n\nChapter three words.',
            text)
        self.assertEqual([], [row for row in report['rows'] if row['kind'] == 'resource_recovery'])
        for row in report['rows']:
            if row['kind'] == 'spine':
                self.assertNotIn('declared_href', row)
                self.assertNotIn('path_resolution', row)

    def test_unique_case_difference_is_recovered_and_reported_for_spine_and_epub3_nav(self):
        control_text, _ = self.extract(_three_chapter_epub(navigation='epub3'))
        raw = _three_chapter_epub(
            navigation='epub3',
            rename={'OPS/two.xhtml': 'OPS/Two.xhtml', 'OPS/nav.xhtml': 'OPS/Nav.xhtml'},
            nav_links=[('one.xhtml', 'First Heading'),
                       ('TWO.XHTML', 'Second Heading'),
                       ('three.xhtml', 'Third Heading')],
            nav_in_spine=True,
        )
        text, report = self.extract(raw)
        self.assertEqual(control_text, text)
        self.assertEqual(self.extract(raw, False), text)
        recoveries = [row for row in report['rows'] if row['kind'] == 'resource_recovery']
        by_href_member = {(r['href'], r['member']): r for r in recoveries}
        self.assertEqual(
            ['navigation_document', 'spine'],
            by_href_member[('OPS/nav.xhtml', 'OPS/Nav.xhtml')]['contexts'])
        self.assertEqual(
            ['navigation_target'],
            by_href_member[('OPS/TWO.XHTML', 'OPS/Two.xhtml')]['contexts'])
        self.assertEqual(
            ['spine'],
            by_href_member[('OPS/two.xhtml', 'OPS/Two.xhtml')]['contexts'])
        self.assertEqual(3, len(recoveries))
        spine_two = next(row for row in report['rows']
                         if row['kind'] == 'spine' and row['item_id'] == 'two')
        self.assertEqual('OPS/Two.xhtml', spine_two['resource'])
        self.assertEqual('OPS/two.xhtml', spine_two['declared_href'])
        self.assertEqual('normalized_full_path', spine_two['path_resolution'])

    def test_unique_case_difference_is_recovered_and_reported_for_epub2_ncx(self):
        control_text, _ = self.extract(_three_chapter_epub(navigation='epub2'))
        raw = _three_chapter_epub(
            navigation='epub2',
            rename={'OPS/two.xhtml': 'OPS/Two.xhtml', 'OPS/toc.ncx': 'OPS/Toc.ncx'},
            nav_links=[('one.xhtml', 'First Heading'),
                       ('TWO.XHTML', 'Second Heading'),
                       ('three.xhtml', 'Third Heading')],
        )
        text, report = self.extract(raw)
        self.assertEqual(control_text, text)
        self.assertEqual(self.extract(raw, False), text)
        recoveries = {(r['href'], r['member']): r for r in report['rows']
                      if r['kind'] == 'resource_recovery'}
        self.assertEqual(['ncx'], recoveries[('OPS/toc.ncx', 'OPS/Toc.ncx')]['contexts'])
        self.assertEqual(['navigation_target'],
                         recoveries[('OPS/TWO.XHTML', 'OPS/Two.xhtml')]['contexts'])
        self.assertEqual(['spine'], recoveries[('OPS/two.xhtml', 'OPS/Two.xhtml')]['contexts'])
        # The report's own `reason` default names the shared resolution rule.
        for recovery in recoveries.values():
            self.assertEqual('normalized_full_path', recovery['reason'])

    def test_epub2_ncx_fallback_tolerates_a_case_variant_media_type_without_toc_attribute(self):
        # The EPUB 2 fallback scan is reached only when spine@toc is absent or
        # names an unknown id. It must use the shared is_ncx_document rule, so
        # a case-variant media type still supplies the table of contents.
        raw = _three_chapter_epub(
            navigation='epub2', declare_ncx_toc=False,
            ncx_media_type='Application/X-DTBNCX+XML')
        text, report = self.extract(raw)
        self.assertEqual(self.extract(raw, False), text)
        self.assertEqual(
            'First Heading\n\nChapter one words.\n\n'
            'Second Heading\n\nChapter two words.\n\n'
            'Third Heading\n\nChapter three words.',
            text)
        sources = [(row['resource'], row['reason']) for row in report['rows']
                   if row['kind'] == 'navigation_source']
        self.assertIn(('OPS/toc.ncx', 'selected_epub2_navigation'), sources)

    def test_ambiguous_case_match_is_refused_naming_spine_href_and_candidates(self):
        raw = _three_chapter_epub(
            rename={'OPS/two.xhtml': 'OPS/Two.xhtml'},
            extra_members={
                'OPS/TWO.xhtml': '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Other two.</p></body></html>'
            },
        )
        for include_report in (True, False):
            with self.subTest(include_report=include_report):
                with self.assertRaises(EpubAmbiguousResourceError) as ctx:
                    self.extract(raw, report=include_report)
                message = str(ctx.exception)
                self.assertIn('spine index 1', message)
                self.assertIn("'OPS/two.xhtml'", message)
                self.assertIn("'OPS/Two.xhtml'", message)
                self.assertIn("'OPS/TWO.xhtml'", message)

    def test_file_in_different_folder_is_not_recovered_and_is_refused_as_missing(self):
        raw = _three_chapter_epub(rename={'OPS/two.xhtml': 'OPS/chapters/two.xhtml'})
        with self.assertRaises(EpubMissingSpineResourceError) as ctx:
            self.extract(raw)
        self.assertIn('spine index 1', str(ctx.exception))
        self.assertIn("'OPS/two.xhtml'", str(ctx.exception))

    def test_a_text_item_cannot_read_another_items_exact_file(self):
        # #2324 gate blocker: item `two` declares `OPS/ONE.xhtml` (absent),
        # while `OPS/one.xhtml` is item `one`'s exact file. Recovering it would
        # read chapter one twice and lose chapter two, so it stays missing.
        raw = _three_chapter_epub(hrefs={'two': 'ONE.xhtml'},
                                  omit=('OPS/two.xhtml',))
        for include_report in (True, False):
            with self.subTest(include_report=include_report):
                with self.assertRaises(EpubMissingSpineResourceError) as ctx:
                    self.extract(raw, report=include_report)
                message = str(ctx.exception)
                self.assertIn('spine index 1', message)
                self.assertIn("'OPS/ONE.xhtml'", message)

    def test_a_text_item_cannot_read_an_image_items_exact_file(self):
        # The same rule for a non-text item: an HTML item folding onto an
        # image's exact file must not read the image bytes as chapter text.
        raw = _three_chapter_epub(
            hrefs={'two': 'PLATE.PNG'},
            omit=('OPS/two.xhtml',),
            extra_manifest='<item id="plate" href="plate.png" media-type="image/png"/>',
            extra_members={'OPS/plate.png': b'\x89PNG\r\n\x1a\nsynthetic'},
        )
        with self.assertRaises(EpubMissingSpineResourceError) as ctx:
            self.extract(raw)
        self.assertIn('spine index 1', str(ctx.exception))
        self.assertIn("'OPS/PLATE.PNG'", str(ctx.exception))

    def test_two_missing_items_sharing_one_recovery_member_refuse_as_ambiguous(self):
        # Two absent manifest hrefs folding onto the same undeclared member
        # must not both read it. The member is shared, so neither may claim it.
        raw = _three_chapter_epub(
            hrefs={'one': 'Two.xhtml', 'two': 'TWO.xhtml'})
        for include_report in (True, False):
            with self.subTest(include_report=include_report):
                with self.assertRaises(EpubAmbiguousResourceError) as ctx:
                    self.extract(raw, report=include_report)
                message = str(ctx.exception)
                self.assertIn('spine index 0', message)
                self.assertIn("'OPS/Two.xhtml'", message)
                self.assertIn("'OPS/TWO.xhtml'", message)
                self.assertIn("'OPS/two.xhtml'", message)
                self.assertIn('both match', message)

    def test_three_missing_items_sharing_one_member_name_all_three(self):
        # The shared-member wording must name every claimant for 3+ items,
        # with "and" before the last and "all match", not "'A' and 'B', 'C'".
        raw = _three_chapter_epub(
            hrefs={'one': 'Two.xhtml', 'two': 'TWO.XHTML', 'three': 'tWo.xhtml'})
        with self.assertRaises(EpubAmbiguousResourceError) as ctx:
            self.extract(raw)
        message = str(ctx.exception)
        self.assertIn(
            "'OPS/Two.xhtml', 'OPS/TWO.XHTML' and 'OPS/tWo.xhtml' "
            "all match ['OPS/two.xhtml']", message)
        self.assertNotIn('both match', message)

    def test_navigation_target_cannot_recover_another_items_exact_file(self):
        # Navigation gets the same resolver rule: a target that only folds onto
        # another manifest item's exact file stays unresolved and is reported
        # with main's label, instead of labelling that item's file.
        raw = _three_chapter_epub(
            extra_manifest=('<item id="extra" href="Extra.xhtml" '
                            'media-type="application/xhtml+xml"/>'),
            extra_members={
                'OPS/Extra.xhtml': '<html xmlns="http://www.w3.org/1999/xhtml">'
                                   '<body><p>Extra words.</p></body></html>',
            },
            nav_links=[('one.xhtml', 'First Heading'),
                       ('EXTRA.XHTML', 'Extra Heading'),
                       ('three.xhtml', 'Third Heading')],
        )
        text, report = self.extract(raw)
        self.assertNotIn('Extra words.', text)
        target = next(row for row in report['rows']
                      if row['kind'] == 'navigation_target'
                      and row.get('label') == 'Extra Heading')
        self.assertEqual('OPS/EXTRA.XHTML', target['resource'])
        self.assertEqual('missing_archive_resource', target['reason'])
        self.assertFalse(any(
            row['kind'] == 'resource_recovery'
            and row.get('contexts') == ['navigation_target']
            and row.get('href') == 'OPS/EXTRA.XHTML'
            for row in report['rows']))

    def test_navigation_target_label_matches_main_when_no_item_declares_it(self):
        # L1 / main parity: a non-spine manifest item `extra` declares
        # `OPS/Extra.xhtml` while the archive stores `OPS/extra.xhtml`. That
        # recovered member must not make the navigation target look "in the
        # manifest": main called it target_not_in_manifest.
        raw = _three_chapter_epub(
            extra_manifest=('<item id="extra" href="Extra.xhtml" '
                            'media-type="application/xhtml+xml"/>'),
            extra_members={
                'OPS/extra.xhtml': '<html xmlns="http://www.w3.org/1999/xhtml">'
                                   '<body><p>Extra words.</p></body></html>',
            },
            nav_links=[('one.xhtml', 'First Heading'),
                       ('extra.xhtml', 'Extra Heading'),
                       ('three.xhtml', 'Third Heading')],
        )
        _text, report = self.extract(raw)
        target = next(row for row in report['rows']
                      if row['kind'] == 'navigation_target'
                      and row.get('label') == 'Extra Heading')
        self.assertEqual('OPS/extra.xhtml', target['resource'])
        self.assertEqual('target_not_in_manifest', target['reason'])

    def test_reserved_ocf_members_are_never_recovered_as_spine_chapters(self):
        # #2461 gate 2 blocker: ``mimetype``, every ``META-INF/`` member and
        # the package document are not manifest items, so the declared-path
        # guard does not cover them. A missing text chapter that declares a
        # case variant of one must refuse (#2324) instead of narrating the OPF
        # metadata, the OCF media type or container.xml.
        cases = (
            ('opf', 'CONTENT.OPF', 'OPS/CONTENT.OPF'),
            ('mimetype', '../MIMETYPE', 'MIMETYPE'),
            ('container', '../meta-inf/CONTAINER.XML',
             'meta-inf/CONTAINER.XML'),
        )
        for label, href, declared in cases:
            with self.subTest(case=label):
                raw = _three_chapter_epub(hrefs={'two': href})
                with self.assertRaises(EpubMissingSpineResourceError) as ctx:
                    self.extract(raw)
                self.assertIn('spine index 1', str(ctx.exception))
                self.assertIn(repr(declared), str(ctx.exception))

    def test_exact_references_to_reserved_ocf_members_behave_as_on_main(self):
        # An exact (non-recovered) reference is still read: main read these
        # members too. Only case recovery is excluded.
        cases = (
            ('opf', 'content.opf', 'OPS/content.opf', 'urn:test:2324-2325'),
            ('mimetype', '../mimetype', 'mimetype', 'application/epub+zip'),
            ('container', '../META-INF/container.xml', 'META-INF/container.xml', None),
        )
        for label, href, member, expected in cases:
            with self.subTest(case=label):
                text, report = self.extract(_three_chapter_epub(hrefs={'two': href}))
                spine_two = next(row for row in report['rows']
                                 if row['kind'] == 'spine' and row['item_id'] == 'two')
                self.assertEqual(member, spine_two['resource'])
                self.assertNotIn('declared_href', spine_two)
                if expected is None:
                    # container.xml carries no text: main reported the same row.
                    self.assertEqual('no_readable_text', spine_two['reason'])
                else:
                    self.assertIn(expected, text)

    def test_missing_spine_member_and_missing_idref_and_linear_no_are_refused(self):
        cases = (
            ('missing_member', _three_chapter_epub(omit=('OPS/two.xhtml',)), 1, "'OPS/two.xhtml'"),
            ('missing_idref', _three_chapter_epub(
                spine_refs=['<itemref idref="one"/>', '<itemref idref="ghost"/>', '<itemref idref="three"/>']),
             1, "'ghost'"),
            ('missing_linear_no', _three_chapter_epub(
                omit=('OPS/two.xhtml',),
                spine_refs=['<itemref idref="one"/>', '<itemref idref="two" linear="no"/>', '<itemref idref="three"/>']),
             1, "'OPS/two.xhtml'"),
        )
        for label, raw, expected_index, expected_resource in cases:
            with self.subTest(case=label):
                with self.assertRaises(EpubMissingSpineResourceError) as ctx:
                    self.extract(raw)
                message = str(ctx.exception)
                self.assertIn(f'spine index {expected_index}', message)
                self.assertIn(expected_resource, message)

    def test_image_spine_entry_still_imports_unchanged(self):
        raw = _three_chapter_epub(
            extra_manifest='<item id="plate" href="plate.png" media-type="image/png"/>',
            extra_members={'OPS/plate.png': b'\x89PNG\r\n\x1a\nsynthetic'},
            spine_refs=['<itemref idref="one"/>', '<itemref idref="plate"/>',
                        '<itemref idref="two"/>', '<itemref idref="three"/>'],
        )
        text, report = self.extract(raw)
        self.assertIn('Chapter one words.', text)
        self.assertIn('Chapter two words.', text)
        self.assertIn('Chapter three words.', text)
        plate_row = next(row for row in report['rows']
                         if row['kind'] == 'spine' and row['item_id'] == 'plate')
        self.assertEqual('non_html_resource', plate_row['reason'])

    def test_ambiguous_non_text_spine_entry_still_imports_and_records_the_row(self):
        # A deliberately non-text spine entry is never read, so its archive
        # ambiguity cannot change the text. main skipped it without an archive
        # check; the import continues and the declared path is recorded.
        raw = _three_chapter_epub(
            extra_manifest='<item id="plate" href="plate.png" media-type="image/png"/>',
            extra_members={
                'OPS/Plate.png': b'\x89PNG\r\n\x1a\nsynthetic',
                'OPS/PLATE.png': b'\x89PNG\r\n\x1a\nsynthetic',
            },
            spine_refs=['<itemref idref="one"/>', '<itemref idref="plate"/>',
                        '<itemref idref="two"/>', '<itemref idref="three"/>'],
        )
        text, report = self.extract(raw)
        self.assertEqual(self.extract(raw, False), text)
        self.assertIn('Chapter one words.', text)
        self.assertIn('Chapter two words.', text)
        self.assertIn('Chapter three words.', text)
        plate_row = next(row for row in report['rows']
                         if row['kind'] == 'spine' and row['item_id'] == 'plate')
        self.assertEqual('OPS/plate.png', plate_row['resource'])
        self.assertEqual('non_html_resource', plate_row['reason'])
        self.assertFalse(any(row['kind'] == 'resource_recovery'
                             for row in report['rows']))

    def test_non_text_item_declaring_nav_property_is_not_a_navigation_document(self):
        # Only an (X)HTML document can be the EPUB 3 navigation document. A
        # non-HTML item that also declares properties="nav" is not a table of
        # contents: it follows the non-text spine exception, so an ambiguous
        # or missing image still imports (as main did) and records the spine
        # row under that exception.
        cases = {
            'ambiguous': {
                'OPS/Plate.png': b'\x89PNG\r\n\x1a\nsynthetic',
                'OPS/PLATE.png': b'\x89PNG\r\n\x1a\nsynthetic',
            },
            'missing': {},
        }
        for label, members in cases.items():
            with self.subTest(case=label):
                raw = _three_chapter_epub(
                    extra_manifest=(
                        '<item id="plate" href="plate.png" media-type="image/png" properties="nav"/>'),
                    extra_members=members,
                    spine_refs=['<itemref idref="one"/>', '<itemref idref="plate"/>',
                                '<itemref idref="two"/>', '<itemref idref="three"/>'],
                )
                text, report = self.extract(raw)
                self.assertEqual(self.extract(raw, False), text)
                self.assertIn('Chapter one words.', text)
                self.assertIn('Chapter two words.', text)
                self.assertIn('Chapter three words.', text)
                plate_row = next(row for row in report['rows']
                                 if row['kind'] == 'spine' and row['item_id'] == 'plate')
                self.assertEqual('OPS/plate.png', plate_row['resource'])
                self.assertEqual('non_html_resource', plate_row['reason'])
                self.assertFalse(any(row['kind'] == 'resource_recovery'
                                     for row in report['rows']))

    def test_ambiguous_navigation_target_does_not_abort_an_intact_reading_order(self):
        raw = _three_chapter_epub(
            extra_members={
                'OPS/Two.xhtml': '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Other two.</p></body></html>',
                'OPS/TWO.xhtml': '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Third two.</p></body></html>',
            },
            nav_links=[('one.xhtml', 'First Heading'),
                       ('TWO.XHTML', 'Second Heading'),
                       ('three.xhtml', 'Third Heading')],
        )
        for include_report in (True, False):
            with self.subTest(include_report=include_report):
                result = self.extract(raw, report=include_report)
                text = result[0] if include_report else result
                self.assertIn('Chapter one words.', text)
                self.assertIn('Chapter two words.', text)
                self.assertIn('Chapter three words.', text)
                self.assertNotIn('Second Heading', text)
                self.assertNotIn('Other two.', text)
        text, report = self.extract(raw)
        ambiguous = [row for row in report['rows']
                     if row['kind'] == 'navigation_link'
                     and row.get('reason') == 'ambiguous_navigation_target']
        self.assertEqual(1, len(ambiguous))
        self.assertEqual('TWO.XHTML', ambiguous[0]['href'])
        self.assertEqual(['OPS/TWO.xhtml', 'OPS/Two.xhtml', 'OPS/two.xhtml'],
                         sorted(ambiguous[0]['candidates']))
        self.assertEqual(1, ambiguous[0]['spine_index'])

    def test_ambiguous_navigation_document_outside_the_spine_does_not_abort_import(self):
        raw = _three_chapter_epub(
            rename={'OPS/nav.xhtml': 'OPS/Nav.xhtml'},
            extra_members={
                'OPS/NAV.xhtml': '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Other nav.</p></body></html>',
            },
        )
        for include_report in (True, False):
            with self.subTest(include_report=include_report):
                result = self.extract(raw, report=include_report)
                text = result[0] if include_report else result
                self.assertIn('Chapter one words.', text)
                self.assertIn('Chapter two words.', text)
                self.assertIn('Chapter three words.', text)
                self.assertNotIn('First Heading', text)
        _text, report = self.extract(raw)
        sources = [(row['resource'], row['reason']) for row in report['rows']
                   if row['kind'] == 'navigation_source']
        self.assertIn(('OPS/nav.xhtml', 'missing_or_malformed_navigation'), sources)
        self.assertFalse(any(row['kind'] == 'resource_recovery'
                             for row in report['rows']))

    def test_ambiguous_navigation_document_in_the_spine_is_advisory(self):
        # Every navigation document is advisory (#2455's rule, decided for
        # #2461 r7), an in-spine (X)HTML nav included. An ambiguous nav loses
        # only the table of contents; the chapters import, as main did.
        raw = _three_chapter_epub(
            nav_in_spine=True,
            rename={'OPS/nav.xhtml': 'OPS/Nav.xhtml'},
            extra_members={
                'OPS/NAV.xhtml': '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Other nav.</p></body></html>',
            },
        )
        for include_report in (True, False):
            with self.subTest(include_report=include_report):
                result = self.extract(raw, report=include_report)
                text = result[0] if include_report else result
                self.assertIn('Chapter one words.', text)
                self.assertIn('Chapter two words.', text)
                self.assertIn('Chapter three words.', text)
                self.assertNotIn('First Heading', text)
                self.assertNotIn('Other nav.', text)
        _text, report = self.extract(raw)
        spine = [row for row in report['rows'] if row['kind'] == 'spine']
        self.assertEqual('missing_archive_resource', spine[0]['reason'])
        self.assertEqual('OPS/nav.xhtml', spine[0]['resource'])
        sources = [(row['resource'], row['reason']) for row in report['rows']
                   if row['kind'] == 'navigation_source']
        self.assertIn(('OPS/nav.xhtml', 'missing_or_malformed_navigation'), sources)

    def test_ambiguous_ncx_document_does_not_abort_import(self):
        raw = _three_chapter_epub(
            navigation='epub2',
            rename={'OPS/toc.ncx': 'OPS/Toc.ncx'},
            extra_members={'OPS/TOC.NCX': '<ncx><navMap></navMap></ncx>'},
        )
        text, report = self.extract(raw)
        self.assertIn('Chapter one words.', text)
        self.assertIn('Chapter two words.', text)
        self.assertIn('Chapter three words.', text)
        sources = [(row['resource'], row['reason']) for row in report['rows']
                   if row['kind'] == 'navigation_source']
        self.assertIn(('OPS/toc.ncx', 'missing_or_malformed_navigation'), sources)

    def test_case_recovered_non_html_spine_target_reports_non_html_resource(self):
        raw = _three_chapter_epub(
            extra_manifest='<item id="plate" href="plate.png" media-type="image/png"/>',
            extra_members={'OPS/Plate.png': b'\x89PNG\r\n\x1a\nsynthetic'},
            spine_refs=['<itemref idref="one"/>', '<itemref idref="plate"/>',
                        '<itemref idref="two"/>', '<itemref idref="three"/>'],
            nav_links=[('one.xhtml', 'First Heading'),
                       ('plate.png', 'Plate'),
                       ('two.xhtml', 'Second Heading'),
                       ('three.xhtml', 'Third Heading')],
        )
        text, report = self.extract(raw)
        self.assertIn('Chapter one words.', text)
        self.assertIn('Chapter three words.', text)
        plate_target = next(row for row in report['rows']
                            if row['kind'] == 'navigation_target'
                            and row.get('label') == 'Plate')
        self.assertEqual('OPS/Plate.png', plate_target['resource'])
        self.assertEqual('non_html_resource', plate_target['reason'])
        plate_spine = next(row for row in report['rows']
                           if row['kind'] == 'spine' and row['item_id'] == 'plate')
        self.assertEqual('OPS/Plate.png', plate_spine['resource'])
        self.assertEqual('non_html_resource', plate_spine['reason'])
        recovery = next(row for row in report['rows']
                        if row['kind'] == 'resource_recovery'
                        and row['member'] == 'OPS/Plate.png')
        self.assertEqual(['navigation_target', 'spine'], recovery['contexts'])

    def test_nfc_nfd_spine_member_is_recovered_and_reported_once(self):
        control_text, _ = self.extract(_three_chapter_epub())
        nfc_href = 'Caf\u00e9.xhtml'
        nfd_member = 'Cafe\u0301.xhtml'
        raw = _three_chapter_epub(
            hrefs={'two': nfc_href},
            rename={'OPS/two.xhtml': 'OPS/' + nfd_member},
            nav_links=[('one.xhtml', 'First Heading'),
                       (nfc_href, 'Second Heading'),
                       ('three.xhtml', 'Third Heading')],
        )
        text, report = self.extract(raw)
        self.assertEqual(control_text, text)
        recoveries = [row for row in report['rows']
                      if row['kind'] == 'resource_recovery']
        self.assertEqual(1, len(recoveries))
        self.assertEqual('OPS/' + nfc_href, recoveries[0]['href'])
        self.assertEqual('OPS/' + nfd_member, recoveries[0]['member'])
        self.assertEqual(['navigation_target', 'spine'],
                         recoveries[0]['contexts'])
        self.assertEqual('normalized_full_path', recoveries[0]['reason'])

    def test_long_recovered_href_still_merges_into_one_row(self):
        # The displayed href is shortened to 512 characters, but identity is
        # the full (href, member) pair: a longer path resolved from both a
        # navigation target and the spine must stay one merged row.
        declared = 'chapter-' + 'a' * 600 + '.xhtml'
        member = 'OPS/CHAPTER-' + 'A' * 600 + '.XHTML'
        raw = _three_chapter_epub(
            hrefs={'two': declared},
            rename={'OPS/two.xhtml': member},
            nav_links=[('one.xhtml', 'First Heading'),
                       (declared, 'Second Heading'),
                       ('three.xhtml', 'Third Heading')],
        )
        text, report = self.extract(raw)
        self.assertIn('Second Heading', text)
        self.assertIn('Chapter two words.', text)
        recoveries = [row for row in report['rows']
                      if row['kind'] == 'resource_recovery']
        self.assertEqual(1, len(recoveries))
        recovery = recoveries[0]
        self.assertEqual(['navigation_target', 'spine'], recovery['contexts'])
        self.assertEqual(('OPS/' + declared)[:MAX_REPORT_FIELD_CHARS],
                         recovery['href'])
        self.assertEqual(member[:MAX_REPORT_FIELD_CHARS], recovery['member'])
        self.assertEqual(['href', 'member'], recovery['truncated_fields'])
        self.assertFalse(report['detail_complete'])

    def test_dotted_capital_i_spine_member_stays_unrecovered_and_is_refused(self):
        raw = _three_chapter_epub(
            hrefs={'two': '\u0130STANBUL.xhtml'},
            rename={'OPS/two.xhtml': 'OPS/istanbul.xhtml'},
        )
        with self.assertRaises(EpubMissingSpineResourceError) as ctx:
            self.extract(raw)
        message = str(ctx.exception)
        self.assertIn('spine index 1', message)
        self.assertIn("'OPS/\u0130STANBUL.xhtml'", message)

    def test_external_or_missing_manifest_href_gets_its_own_message(self):
        cases = (
            ('external', '<item id="ext" href="http://example.com/ch.xhtml" '
                         'media-type="application/xhtml+xml"/>'),
            ('missing', '<item id="ext" media-type="application/xhtml+xml"/>'),
        )
        for label, extra_manifest in cases:
            with self.subTest(case=label):
                raw = _three_chapter_epub(
                    extra_manifest=extra_manifest,
                    spine_refs=['<itemref idref="one"/>', '<itemref idref="ext"/>',
                                '<itemref idref="two"/>', '<itemref idref="three"/>'],
                )
                with self.assertRaises(EpubMissingSpineResourceError) as ctx:
                    self.extract(raw)
                message = str(ctx.exception)
                self.assertIn('spine index 1', message)
                self.assertIn("manifest item 'ext' has no in-archive href", message)
                self.assertNotIn('not found', message)

    def test_duplicate_archive_member_reads_the_last_copy_and_is_reported(self):
        replacement = ('<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                       '<p>Chapter one replaced.</p></body></html>')
        raw = _three_chapter_epub(
            duplicate_members={'OPS/one.xhtml': replacement})
        text, report = self.extract(raw)
        self.assertIn('Chapter one replaced.', text)
        self.assertNotIn('Chapter one words.', text)
        duplicates = [row for row in report['rows']
                      if row['kind'] == 'duplicate_archive_member']
        self.assertEqual(1, len(duplicates))
        self.assertEqual('OPS/one.xhtml', duplicates[0]['member'])
        self.assertEqual(2, duplicates[0]['count'])

    def test_fuzz_closed_set_accepts_new_refusals_and_still_rejects_unexpected_value_error(self):
        import sys
        tools_fuzz = str(Path(__file__).resolve().parents[2] / 'tools' / 'fuzz')
        inserted = tools_fuzz not in sys.path
        if inserted:
            sys.path.insert(0, tools_fuzz)
        try:
            import _common as fuzz_common
            for raw, expected in (
                    (_three_chapter_epub(omit=('OPS/two.xhtml',)), EpubMissingSpineResourceError),
                    (_three_chapter_epub(rename={'OPS/two.xhtml': 'OPS/Two.xhtml'},
                                         extra_members={'OPS/TWO.xhtml': '<html/>'}),
                     EpubAmbiguousResourceError)):
                with self.assertRaises(expected):
                    try:
                        self.extract(raw)
                    except ValueError as error:
                        self.assertTrue(fuzz_common.is_expected_epub_extract_value_error(error))
                        raise
            self.assertFalse(fuzz_common.is_expected_epub_extract_value_error(
                ValueError('planted-unexpected-valueerror')))
        finally:
            if inserted and tools_fuzz in sys.path:
                sys.path.remove(tools_fuzz)
