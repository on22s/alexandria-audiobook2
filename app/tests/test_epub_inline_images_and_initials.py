"""Synthetic EPUBs with pictures in prose and initials in separate elements."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import unicodedata
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st
from PIL import Image

from ruijerd_epub_text_import import extract_epub_text
from tests import hypothesis_profile  # noqa: F401
from tests.frontend_source import build_frontend_js_dir
from tests.test_epub_hidden_attribute import make_epub, make_multi_epub
from tests.test_epub_readaloud import _put_member
from tests.test_epub_navigation_document import upload_client
from tests.test_epub_readaloud_title_prefix import _build
from tests.test_issue_4649_4651_epub_upload_links import _import
from tests.test_ui_help_js import DOM_FIXTURE
from three_pass_generate import get_prepared_generation_text


def _picture(width=48, height=10, fmt='PNG'):
    stream = io.BytesIO()
    Image.new('RGB', (width, height)).save(stream, format=fmt)
    return stream.getvalue()


def _book(body, label=None, **options):
    return make_epub(body, toc_links=[('ch1.xhtml', label)] if label else [], **options)


def _text(raw):
    return extract_epub_text('', archive_bytes=raw)


class InlineImageTests(unittest.TestCase):
    def test_a_wide_picture_reads_like_a_printed_dash_through_generation(self):
        sentence = 'Tomas carried the lamp—up all nine stairs.'
        expected = get_prepared_generation_text(sentence, True)[0]
        self.assertEqual(sentence, expected)
        for media in ('application/xhtml+xml', 'text/html'):
            for fmt in ('PNG', 'JPEG', 'GIF'):
                with self.subTest(media=media, fmt=fmt):
                    tag = f'<span><img alt="image" src="../Art/a%20rule.{fmt}#x"/></span>'
                    book = _book('<p>' + sentence.replace('—', tag) + '</p>', media_type=media)
                    raw = _put_member(book, f'Art/a rule.{fmt}', _picture(fmt=fmt))
                    text, notice = _import(raw)
                    self.assertEqual(sentence, text)
                    self.assertEqual(text, _text(raw))
                    self.assertEqual(expected, get_prepared_generation_text(text, True)[0])
                    self.assertNotIn('inline image', notice.get('readaloud_warning', ''))

    @given(width=st.integers(1, 120), height=st.integers(1, 20),
           alt=st.sampled_from(['', 'image', ' Image ', 'img', 'image 1', 'glyph.png', '../art/glyph.PNG']))
    @example(width=48, height=10, alt='image')
    @example(width=19, height=4, alt='image 1')
    @example(width=47, height=10, alt='')
    @example(width=28, height=10, alt='glyph.png')
    def test_only_wide_images_replace_the_gap_and_the_other_ones_warn(self, width, height, alt):
        raw = _put_member(_book(f'<p>We reached V<img src="glyph.png" alt="{alt}"/>rn.</p>'),
                          'OEBPS/glyph.png', _picture(width, height))
        text, notice = _import(raw)
        wide = width * 4 >= height * 19
        self.assertEqual('We reached V—rn.' if wide else 'We reached Vrn.', text)
        self.assertEqual(not wide, 'inline image' in notice.get('readaloud_warning', ''))

    def test_unreadable_images_preserve_the_letters_and_warn(self):
        for source, payload in (
                ('gone.png', None), ('bad.jpg', b'bad image'), ('short.png', _picture()[:27]),
                ('line.svg', b'<svg width="90" height="2"/>'), ('large.png', _picture() + bytes(range(256)) * 8192),
                ('https://example.org/file.png', None), ('http://[', None), ('../../line.png', None), ('', None)):
            with self.subTest(source=source):
                raw = _book(f'<p>We reached V<img src="{source}"/>rn.</p>')
                if payload:
                    raw = _put_member(raw, 'OEBPS/' + source, payload)
                text, notice = _import(raw)
                self.assertEqual('We reached Vrn.', text)
                self.assertIn('inline image', notice.get('readaloud_warning', ''))
                self.assertNotIn(source or '<img', notice['readaloud_warning'])

    def test_alt_text_takes_precedence_over_geometry(self):
        raw = _book('<p>We reached V<img alt="ō" src="dash.png"/>rn.</p>'
                    '<p>Turn <img alt="left &amp; down"/> now.</p>'
                    '<p>Take<img alt="the bridge"/>home.</p>'
                    '<p>Wait<img alt="…" src="absent"/>then go.</p>', 'We reached')
        text, notice = _import(_put_member(raw, 'OEBPS/dash.png', _picture()))
        self.assertEqual('We reached Vōrn.\n\nTurn left & down now.\n\nTake the bridge home.\n\nWait…then go.', text)
        self.assertNotIn('unreadable inline image', notice['readaloud_warning'])
        self.assertIn('Read-along export', notice['readaloud_warning'])

    def test_art_outside_prose_and_hidden_images_are_silent(self):
        pic = '<img src="rule.png" alt="image"/>'
        illustrated = ('<p>First.</p><p> ' + pic + ' </p><figure><img alt="A long road"/></figure>'
                       '<div>' + pic + '</div><p>' + pic + 'Next.' + pic + '</p>'
                       '<p>One <img style="display: block" src="rule.png"/>two.</p>'
                       '<p>One<br/>' + pic + '<br/>two.</p>'
                       '<p>Vis<img hidden="" alt="wrong"/>i<span aria-hidden="true">' + pic + '</span>ble.</p>')
        raw = _put_member(_book(illustrated, 'First'), 'OEBPS/rule.png', _picture())
        text, notice = _import(raw)
        self.assertEqual('First. Next. One two. One two. Visible.', ' '.join(text.split()))
        self.assertNotIn('readaloud_warning', notice)
        self.assertEqual('', _text(_book('<p><img alt="An illustrated page"/></p>')))

    def test_repeated_pictures_use_one_bounded_lookup_per_book(self):
        raw = _put_member(_book('<p>Day<img src="line.png"/>night.</p>' * 20), 'OEBPS/line.png', _picture())
        with patch.object(Image, 'open', wraps=Image.open) as probe:
            self.assertEqual(['Day—night.'] * 20, _text(raw).split('\n\n'))
        self.assertEqual(1, probe.call_count)
        other = _put_member(raw, 'OEBPS/line.png', _picture(8, 16))
        text, notice = _import(other)
        self.assertEqual(['Daynight.'] * 20, text.split('\n\n'))
        self.assertIn('20 unreadable inline images', notice['readaloud_warning'])

    def test_truncated_jpeg_is_not_guessed_to_be_a_dash(self):
        raw = _book('<p>We reached V<img src="rule.jpg"/>rn.</p>', 'We reached')
        truncated = _picture(fmt='JPEG')[:-2]
        text, notice = _import(_put_member(raw, 'OEBPS/rule.jpg', truncated))
        self.assertEqual('We reached Vrn.', text)
        self.assertIn('1 unreadable inline image', notice['readaloud_warning'])

    def test_a_jpeg_comment_cannot_supply_a_missing_end_marker(self):
        raw = _book('<p>Day<img src="rule.jpg"/>night.</p>', 'Day')
        picture = _picture(fmt='JPEG')
        # A COM segment stores two bytes that look like an end marker.
        damaged = picture[:2] + b'\xff\xfe\x00\x04\xff\xd9' + picture[2:-2]
        text, notice = _import(_put_member(raw, 'OEBPS/rule.jpg', damaged))
        self.assertEqual('Daynight.', text)
        self.assertIn('1 unreadable inline image.', notice['readaloud_warning'])

    def test_a_comment_after_a_jpeg_scan_cannot_supply_the_end_marker(self):
        raw = _book('<p>Day<img src="rule.jpg"/>night.</p>', 'Day')
        for progressive in (False, True):
            with self.subTest(progressive=progressive):
                stream = io.BytesIO()
                Image.new('RGB', (48, 10)).save(stream, format='JPEG', progressive=progressive)
                picture = stream.getvalue()
                comment = b'\xff\xfe\x00\x04\xff\xd9'
                damaged = picture[:-2] + comment
                self.assertEqual('Day—night.', _text(_put_member(raw, 'OEBPS/rule.jpg', damaged + picture[-2:])))
                text, notice = _import(_put_member(raw, 'OEBPS/rule.jpg', damaged))
                self.assertEqual('Daynight.', text)
                self.assertEqual({'count': 1}, notice['readaloud_warning_values'])

    def test_the_image_limit_includes_the_last_byte_and_excludes_the_next(self):
        raw = _book('<p>Day<img src="rule.jpg"/>night.</p>', 'Day')
        picture = _picture(fmt='JPEG')
        padded = picture + bytes(256 * 1024 - len(picture))
        self.assertEqual('Day—night.', _text(_put_member(raw, 'OEBPS/rule.jpg', padded)))
        text, notice = _import(_put_member(raw, 'OEBPS/rule.jpg', padded + b'\0'))
        self.assertEqual('Daynight.', text)
        self.assertIn('1 unreadable inline image.', notice['readaloud_warning'])

    def test_ambiguous_member_names_do_not_pick_an_arbitrary_image(self):
        raw = _book('<p>We reached V<img src="Line.png"/>rn.</p>', 'We reached')
        raw = _put_member(_put_member(raw, 'OEBPS/line.png', _picture()), 'OEBPS/LINE.png', _picture())
        text, notice = _import(raw)
        self.assertEqual('We reached Vrn.', text)
        self.assertIn('inline image', notice.get('readaloud_warning', ''))


class UploadTests(unittest.IsolatedAsyncioTestCase):
    def test_previous_recordings_still_map_and_new_words_carry_a_sync_notice(self):
        for body, old, new in (
                ('Day<img src="line.png"/>night.', 'Daynight.', 'Day—night.'),
                ('V<img alt="ō"/>rn.', 'Vrn.', 'Vōrn.'),
                ('<span>B</span> <span>EFORE dawn.</span>', 'B EFORE dawn.', 'BEFORE dawn.')):
            with self.subTest(body=body):
                raw = _put_member(_book(f'<p>Opening.</p><p>{body}</p>', 'Opening'), 'OEBPS/line.png', _picture())
                text, notice = _import(raw)
                self.assertEqual('Opening.\n\n' + new, text)
                self.assertIn('Read-along export', notice.get('readaloud_warning', ''))
                for aligned in (True, False):
                    _build(raw, ['Opening.', old], qwen=aligned)

    async def test_the_upload_warns_without_requesting_a_report(self):
        body = '<p>We reached V<img alt="image" src="lost.png"/>rn.</p><p>Day<img src="line.png"/>night.</p>'
        raw = _put_member(_book(body, 'We reached'), 'OEBPS/line.png', _picture())
        async with upload_client() as client:
            result = await client.post('/api/upload?select_active=false', files={'file': ('book.epub', raw)})
            self.assertEqual(200, result.status_code, result.text)
            self.assertEqual('We reached Vrn.\n\nDay—night.', Path(result.json()['path']).read_text(encoding='utf-8'))
        self.assertIn('inline image', result.json().get('readaloud_warning', ''))
        self.assertNotIn('extraction_report', result.json())

    async def test_upload_keeps_a_one_letter_word_even_when_its_suffix_occurs_once(self):
        support = ('<p><span class="initial">F</span> lint rolled.</p>'
                   '<p>Flint, flint. Apart from the rain, all was calm.</p>'
                   '<p><span class="initial">A</span>part from the fog, they could see.</p>')
        async with upload_client() as client:
            for index, rest in enumerate(('part of the frame fell.', 'part from the old frame fell.')):
                with self.subTest(rest=rest):
                    raw = _book(f'<p><span class="initial">A </span>{rest}</p>' + support)
                    response = await client.post('/api/upload?select_active=false&include_extraction_report=true',
                                                 files={'file': (f'book{index}.epub', raw)})
                    self.assertEqual(200, response.status_code)
                    saved = Path(response.json()['path']).read_text(encoding='utf-8')
                    expected = 'A ' + rest
                    self.assertEqual(expected, saved.split('\n\n')[0])
                    self.assertEqual(expected, get_prepared_generation_text(saved, True)[0].split('\n\n')[0])

    async def test_upload_and_report_count_each_use_of_an_unsupported_image(self):
        body = '<p>We reached V<img src="glyph.bmp"/>rn and V<img src="glyph.bmp"/>rn.</p>'
        raw = _put_member(_book(body, 'We reached'), 'OEBPS/glyph.bmp', _picture(fmt='BMP'))
        async with upload_client() as client:
            result = await client.post('/api/upload?select_active=false&include_extraction_report=true',
                                       files={'file': ('book.epub', raw)})
            self.assertEqual(200, result.status_code, result.text)
            response = result.json()
            self.assertEqual('We reached Vrn and Vrn.', Path(response['path']).read_text(encoding='utf-8'))
        for notice in (response, response['extraction_report']):
            self.assertEqual('script.upload.inline-text', notice['readaloud_warning_key'])
            self.assertEqual({'count': 2}, notice['readaloud_warning_values'])
            self.assertIn('2 unreadable inline images.', notice['readaloud_warning'])
            self.assertNotIn('Read-along export may fail', notice['readaloud_warning'])

    def test_the_page_shows_the_image_and_other_warnings_once(self):
        body = '<p>We reached V<img src="missing.png"/>rn.</p>'
        unsafe = 'OPS/./asset.css'
        raw = _put_member(_book(body, 'We reached'), unsafe, b'')
        older = _book(body, 'We reached', media_type='text/html')
        books = [raw, _book(body + '<p>Bad \x9d.</p>', 'We reached'), older]
        with patch('epub_html5.Html5Reader._get_answer', side_effect=ValueError('test fallback')):
            notices = [_import(book)[1] for book in books]
        code = DOM_FIXTURE + r'''
const source=fs.readFileSync(process.argv[1],'utf8');
const start=source.indexOf('function renderEpubExtractionReport(');
vm.runInContext(source.slice(start,source.indexOf('window.renderEpubExtractionReport =',start)),context);
context.t=(id,english,values)=>english.replace(/\{(\w+)\}/g,(all,name)=>values[name]);
process.stdout.write(JSON.stringify(JSON.parse(process.argv[2]).map(notice=>context.getReadaloudWarning(notice))));
'''
        result = subprocess.run(['node', '-e', code, str(build_frontend_js_dir() / 'app-core.js'), json.dumps(notices)],
                                capture_output=True, text=True, timeout=15, check=True)
        for warning, other in zip(json.loads(result.stdout), [unsafe, 'invisible control', 'older'], strict=True):
            self.assertEqual(1, warning.count('inline image'), warning)
            self.assertEqual(1, warning.count(other), warning)


class DropCapitalTests(unittest.TestCase):
    def test_small_caps_and_lowercase_after_an_initial(self):
        for media in ('application/xhtml+xml', 'text/html'):
            raw = _book('<p><span>B</span> <span>EFORE THE STORM</span> came.</p>'
                        '<p><span class="dropcap">T</span>\n<span>he</span> lamp went out.</p>',
                        media_type=media)
            expected = 'BEFORE THE STORM came.\n\nThe lamp went out.'
            self.assertEqual(expected, _text(raw))
            self.assertEqual(expected, get_prepared_generation_text(_text(raw), True)[0])

    def test_a_gap_can_start_inside_the_initial_span(self):
        for media in ('application/xhtml+xml', 'text/html'):
            for space in (' ', '\t\r\n', '\u00a0', '<!---->\u202f'):
                with self.subTest(media=media, space=space):
                    raw = _book(f'<p><span>B{space}</span><span>EFORE dawn</span> we left.</p>',
                                media_type=media)
                    self.assertEqual('BEFORE dawn we left.', _text(raw))

    def test_larger_word_count_does_not_override_a_standalone_word(self):
        evidence = '<p><span class="initial">F</span> lint broke.</p><p>Flint and flint.</p>'
        for letter, suffix, words in (
                ('A', 'way', ' home is open.'),
                ('A', 'part', ' of that fell.'),
                ('O', 'wing', ' of dusk!'),
                ('I', 'do', ' care.'),
        ):
            with self.subTest(letter=letter, suffix=suffix):
                start = f'<p><span class="initial">{letter}</span> {suffix}{words}</p>'
                votes = (f'<p>They said {letter} {suffix}. Meanwhile said '
                         + (letter.lower() + suffix + ' ') * 9 + 'again.</p>')
                raw = _book(start + evidence + votes)
                self.assertEqual(letter + ' ' + suffix + words, _text(raw).split('\n\n')[0])

    def test_a_different_unspaced_opening_does_not_override_the_gap(self):
        style = '<p><span class="initial">F</span> lint broke.</p><p>Flint and flint.</p>'
        for media_type in ('application/xhtml+xml', 'text/html'):
            for suffix, end in (('part', ' of the frame fell.'), ('PART', ' of the frame fell.')):
                with self.subTest(media_type=media_type, suffix=suffix):
                    body = f'<p><span class="initial">A</span> {suffix}{end}</p>'
                    votes = ('<p><span class="initial">A</span>part from the rain, we had good weather.</p>'
                             '<p>Apart from the fog, we could see.</p>')
                    raw = _book(body + style + votes, media_type=media_type)
                    self.assertEqual('A ' + suffix + end, _text(raw).split('\n\n')[0])

    @given(media_type=st.sampled_from(('application/xhtml+xml', 'text/html')), space_inside=st.booleans())
    @example(media_type='application/xhtml+xml', space_inside=False)
    def test_an_identical_unspaced_opening_does_not_override_the_gap(self, media_type, space_inside):
        spaced_cap = '<span class="initial">A </span>' if space_inside else '<span class="initial">A</span> '
        raw = _book(f'<p>{spaced_cap}way to the sea!</p>'
                    '<p><span class="initial">A</span>way to the sea!</p>'
                    '<p><span class="initial">F</span> lint broke.</p>'
                    '<p>Flint, flint. Away, they cried.</p>', media_type=media_type)
        self.assertEqual(['A way to the sea!', 'Away to the sea!'], _text(raw).split('\n\n')[:2])

    @given(media_type=st.sampled_from(('application/xhtml+xml', 'text/html')),
           opening=st.sampled_from((('A', 'part of the frame fell.'), ('I', 'do care.'), ('O', 'wing of dusk!'))),
           mark=st.sampled_from(('\u0332', '\u0333', '\u0305')), space_inside=st.booleans())
    @example(media_type='application/xhtml+xml', opening=('A', 'part of the frame fell.'),
             mark='\u0332', space_inside=True)
    def test_a_combining_line_does_not_override_the_gap(self, media_type, opening, mark, space_inside):
        letter, suffix = opening
        initial = letter + mark
        cap = f'<span class="initial">{initial} </span>' if space_inside else f'<span class="initial">{initial}</span> '
        raw = _book(f'<p>{cap}{suffix}</p>'
                    f'<p><span class="initial">{initial}</span>{suffix}</p>'
                    f'<p>{initial}{suffix}</p>'
                    '<p><span class="initial">F</span> lint broke.</p>'
                    '<p>Flint, flint.</p>', media_type=media_type)
        self.assertEqual([initial + ' ' + suffix, initial + suffix], _text(raw).split('\n\n')[:2])

    def test_combining_accents_vote_as_whole_words_and_keep_their_original_bytes(self):
        style = '<p><span class="initial">F</span> lint broke.</p><p>Flint, flint.</p>'
        for media_type in ('application/xhtml+xml', 'text/html'):
            cases = (('É', 'clair', 'Éclair'), ('E', 'lève', 'Elève'), ('Ọ̀', 'nà', 'Ọ̀nà'))
            for letter, suffix, whole in cases:
                for source_form, evidence_form in (('NFC', 'NFD'), ('NFD', 'NFC')):
                    with self.subTest(media_type=media_type, suffix=suffix, source_form=source_form):
                        first = unicodedata.normalize(source_form, letter)
                        rest = unicodedata.normalize(source_form, suffix)
                        spelling = unicodedata.normalize(evidence_form, whole)
                        body = f'<p><span class="initial">{first} </span>{rest}.</p>'
                        votes = f'<p>{spelling}, {spelling.lower()}.</p>'
                        raw = _book(body + style + votes, media_type=media_type)
                        self.assertEqual((first + rest + '.').encode(), _text(raw).split('\n\n')[0].encode())
            split = '<p><span>E</span> le\u0300ve tranquille.</p>'
            raw = _book(split + '<p>Ele et ele.</p>', media_type=media_type)
            self.assertEqual('E le\u0300ve tranquille.', _text(raw).split('\n\n')[0])

    def test_a_cased_accented_initial_and_suffix_can_join(self):
        body = ('<p><span class="initial">F</span> lint broke.</p>'
                '<p><span class="initial">É</span> clair tiède.</p>'
                '<p><span class="initial">E</span> lève attentive.</p>'
                '<p><span class="initial">À</span> Paris demain.</p>'
                '<p>Flint, flint. Éclair après éclair. Elève et elève.</p>')
        raw = _book(body)
        self.assertEqual(['Flint broke.', 'Éclair tiède.', 'Elève attentive.', 'À Paris demain.'],
                         _text(raw).split('\n\n')[:4])

    def test_later_chapters_supply_the_evidence_and_hash_the_repaired_words(self):
        first = '<p><span><b>“L</b></span>\u00a0<em>anterns</em>!”</p><p><i>W</i> iNdow.</p>'
        later = '<p>We lit lanterns. We carried lanterns. A window. Another window.</p>'
        raw = make_multi_epub([('first.xhtml', f'<html><body>{first}</body></html>'),
                               ('later.xhtml', f'<html><body>{later}</body></html>')])
        text, report = extract_epub_text('', archive_bytes=raw, include_report=True)
        expected = '“Lanterns!”\n\nWiNdow.'
        self.assertEqual(expected + '\n\n' + later[3:-4], text)
        self.assertEqual(text, _text(raw))
        first_row = next(row for row in report['rows'] if row['kind'] == 'spine')
        self.assertEqual(hashlib.sha256(expected.encode()).hexdigest(), first_row['text_sha256'])

    def test_an_accented_initial_cannot_confirm_its_own_style(self):
        body = ('<p><span class="initial">É</span> clair.</p>'
                '<p><span class="initial">A</span> way home.</p>'
                '<p>Éclair, éclair. Away, away.</p>')
        self.assertEqual(['É clair.', 'A way home.'], _text(_book(body)).split('\n\n')[:2])

    def test_an_anchor_in_the_gap_tracks_the_rejoined_suffix(self):
        def extract(before, after):
            body = f'<p><span>B{before}</span><span id="word">{after}EFORE dawn.</span></p>'
            raw = make_epub(body, toc_links=[('ch1.xhtml#word', 'EFORE dawn')])
            text, report = extract_epub_text('', archive_bytes=raw, include_report=True)
            policy = next(row for row in report['rows'] if row['kind'] == 'resource_policy')
            return text, policy['characters_before_first_resolved_anchor']

        control = extract('', '')
        self.assertEqual('BEFORE dawn.', control[0])
        self.assertEqual(control, extract(' ', '\u00a0 '))

    def test_chapter_warnings_stay_in_spine_order_after_the_word_count(self):
        first = '<html><body><p><span>F</span> lint.</p></body></html>'
        last = '<html><body><p>Flint, flint. A\ufffdB.</p></body></html>'
        raw = make_multi_epub([('first.xhtml', first), ('last.xhtml', last)])
        text, report = extract_epub_text('', archive_bytes=raw, include_report=True)
        self.assertEqual('Flint.\n\nFlint, flint. A\ufffdB.', text)
        rows = [row for row in report['rows'] if row['kind'] in {'spine', 'encoding_warning'}]
        self.assertEqual(['spine', 'encoding_warning', 'spine'], [row['kind'] for row in rows])
        self.assertEqual('OEBPS/last.xhtml', rows[1]['resource'])
        self.assertEqual('literal_replacement_character', rows[1]['reason'])
        self.assertEqual(1, rows[1]['count'])

    def test_styled_one_letter_words_keep_spaces_before_longer_suffixes(self):
        raw = _book('<div><span class="cap">F</span> <b>lint</b> rolls.</div>'
                    '<div><span class="cap">A</span> <b>FTER</b> dark.</div>'
                    '<div><span class="other">A</span> FTER that.</div>'
                    '<div><span class="cap">A</span> way home.</div>'
                    '<p>Flint flint. After after after. A way. Away away away.</p>'
                    '<div><span class="cap">A</span><b>fter</b> dark, we left.</div>')
        self.assertEqual(['Flint rolls.', 'A FTER dark.', 'A FTER that.', 'A way home.'],
                         _text(raw).split('\n\n')[:4])

    def test_a_single_letter_suffix_also_used_alone_needs_strong_evidence(self):
        body = ('<p><span class="cap">F</span> lint rolls.</p><p><span class="cap">I</span> n time.</p>'
                '<p>Flint flint. The symbol n. ')
        for repeats, expected in ((7, 'I n time.'), (8, 'In time.')):
            self.assertEqual(expected, _text(_book(body + 'in ' * repeats + 'time.</p>')).split('\n\n')[1])

    def test_a_gap_never_removes_an_unsafe_control_character(self):
        raw = _book('<p><span>B</span>\x85EFORE dawn.</p>', 'dawn')
        text, notice = _import(raw)
        self.assertEqual('B\x85EFORE dawn.', text)
        self.assertIn('U+0085', notice['readaloud_warning'])

    def test_keep_real_words_names_and_non_initials_even_with_similar_words(self):
        cases = ('<span>I</span> went home.', '<span>A</span> small dog.', '<span>O</span> River!',
                 '<span>I</span> <span>HAD</span> time.', '<span>A</span> way home.', '<span>I</span> do.',
                 '<span>O</span> ne friend.', '<span>J</span> Smith left.', '<span>B</span> Reed left.',
                 '<span>T</span>he lamp.', 'I saw <span>B</span> EFORE.', 'B EFORE.', '<span>b</span> efore.',
                 '<span>BE</span> FORE.', '<span>B</span><br/>EFORE.', '<span>B EFORE</span>.',
                 '<span>KB</span> EFORE.', '<span>K<!---->B</span> EFORE.')
        other = 'Away away away. Ido ido ido. One one one. Breed breed breed. Before before before.'
        for body in cases:
            with self.subTest(body=body):
                raw = _book(f'<p>{body}</p><p>{other}</p>')
                expected = body.replace('<span>', '').replace('</span>', '').replace('<br/>', '\n').replace('<!---->', '')
                self.assertEqual(expected + '\n\n' + other, _text(raw))

    @given(whole=st.integers(0, 5), rest=st.integers(0, 5))
    @example(whole=2, rest=0)
    @example(whole=1, rest=0)
    def test_only_visible_words_vote_and_a_tie_keeps_the_gap(self, whole, rest):
        body = ('<p><span>F</span> lint rolls.</p><p hidden="">Flint flint flint.</p>'
                '<p>Here ' + 'flint ' * whole + 'lint ' * rest + 'ends.</p>')
        expected = 'Flint' if whole > rest + 1 else 'F lint'
        self.assertEqual(expected + ' rolls.', _text(_book(body)).split('\n')[0])

    def test_title_anchors_stay_with_their_paragraph(self):
        raw = make_epub('<p><span>F</span> lint rolls.</p><p id="next">A flint. More flint.</p>',
                        toc_links=[('ch1.xhtml#next', 'New route')])
        text, report = extract_epub_text('', archive_bytes=raw, include_report=True)
        self.assertEqual('Flint rolls.\n\nNew route\n\nA flint. More flint.', text)
        row = next(row for row in report['rows'] if row['kind'] == 'navigation_target')
        # The raw chapter includes a leading line break from the body and the
        # first paragraph break. Compare against the same printed paragraph.
        control = make_epub('<p>Flint rolls.</p><p id="next">A flint. More flint.</p>',
                            toc_links=[('ch1.xhtml#next', 'New route')])
        _, reference = extract_epub_text('', archive_bytes=control, include_report=True)
        self.assertEqual(next(r for r in reference['rows'] if r['kind'] == 'navigation_target'), row)
