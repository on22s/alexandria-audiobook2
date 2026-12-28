"""Casting library routes (#1532) on a temporary designed_voices tree."""
from contextlib import ExitStack
from pathlib import Path
import json
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile


class CastingApiTests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import casting
        from routers import voice_library
        import core
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.dir = root / 'designed_voices'
        voice = self.dir / 'persona' / 'dh_1' / 'abel_1'
        voice.mkdir(parents=True)
        (voice / 'preview.wav').write_bytes(b'RIFF')
        (voice / 'meta.json').write_text(json.dumps({
            'book_id': 'DH', 'speaker': 'ABEL', 'description': 'Young male; calm.', 'ref_text': 'Hello there.',
            'preview': 'designed_voices/persona/dh_1/abel_1/preview.wav'}), encoding='utf-8')
        mute = self.dir / 'persona' / 'dh_1' / 'mute_1'
        mute.mkdir()
        (mute / 'meta.json').write_text(json.dumps({'speaker': 'MUTE', 'description': 'female'}), encoding='utf-8')
        self.marks = root / 'casting_marks.json'
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(casting, 'DESIGNED_VOICES_DIR', str(self.dir)))
        stack.enter_context(patch.object(casting, 'CASTING_MARKS_PATH', str(self.marks)))
        self.library = root / 'voice_library.json'
        self.config = root / 'voice_config.json'
        self.script = root / 'annotated_script.json'
        self.config.write_text(json.dumps({'ADAM': {'type': 'custom', 'voice': 'old'}, 'EVE': {'voice': 'preserve'}}))
        self.script.write_text(json.dumps([{'speaker': 'ADAM', 'text': 'A synthetic test line.'}]))
        (root / 'state.json').write_text(json.dumps({'active_book_id': 'test-book'}))
        for module in (core, voice_library):
            for key, value in [('VOICE_LIBRARY_PATH', self.library), ('VOICE_CONFIG_PATH', self.config),
                               ('SCRIPT_PATH', self.script), ('SCRIPTS_DIR', root / 'scripts')]:
                stack.enter_context(patch.object(module, key, str(value)))
        stack.enter_context(patch.object(core, 'DATA_DIR', str(root)))
        stack.enter_context(patch.object(voice_library, 'DESIGNED_VOICES_DIR', str(self.dir)))
        stack.enter_context(patch.object(voice_library, 'CHARACTER_ALIASES_PATH', str(root / 'aliases.json')))
        counts = core._script_line_counts
        stack.enter_context(patch.object(voice_library, '_script_line_counts', side_effect=lambda path=None: counts(path or str(self.script))))
        app = FastAPI()
        app.add_exception_handler(core.AppError, core.handle_app_error)
        app.include_router(casting.router)
        app.include_router(voice_library.router)
        self.client = stack.enter_context(TestClient(app))

    def test_catalog_member_storage_errors_leave_the_cast_intact(self):
        import errno
        from fastapi.testclient import TestClient
        from routers import voice_library
        self.client.post('/api/voice_library/casts', json={'name': 'Collection'}).raise_for_status()
        before = self.library.read_bytes()
        for method, error, status, key in (
                ('file_lock', TimeoutError('private path'), 409, 'error.voice.library_busy'),
                ('atomic_json_write', OSError(errno.ENOSPC, 'private path'), 507, 'error.voice.disk_full')):
            with self.subTest(method=method), patch.object(voice_library, method, side_effect=error), \
                    TestClient(self.client.app, raise_server_exceptions=False) as client:
                response = client.post('/api/voice_library/catalog_member', json={
                    'cast': 'Collection', 'voice_id': 'persona/dh_1/abel_1', 'name': 'ADAM'})
                self.assertEqual(status, response.status_code, response.text)
                self.assertEqual(key, response.json()['message_key'])
                self.assertNotIn('private path', response.text)
                self.assertEqual(before, self.library.read_bytes())

    def test_catalog_member_unreadable_marks_logs_cause_without_leaking_path(self):
        import errno
        import casting_catalog
        from fastapi.testclient import TestClient
        self.client.post('/api/voice_library/casts', json={'name': 'Collection'}).raise_for_status()
        self.marks.write_text('{}', encoding='utf-8')
        before = self.library.read_bytes()
        real_open = open

        def deny_marks(path, *args, **kwargs):
            if Path(path) == self.marks:
                raise PermissionError(errno.EACCES, 'Permission denied', str(self.marks))
            return real_open(path, *args, **kwargs)

        with patch.object(casting_catalog, 'open', deny_marks, create=True), \
                self.assertLogs('AlexandriaUI', level='WARNING') as captured, \
                TestClient(self.client.app, raise_server_exceptions=False) as client:
            response = client.post('/api/voice_library/catalog_member', json={
                'cast': 'Collection', 'voice_id': 'persona/dh_1/abel_1', 'name': 'ADAM'})
        self.assertEqual(500, response.status_code, response.text)
        body = response.json()
        self.assertEqual('error.voice.casting_marks_corrupt', body['message_key'])
        self.assertEqual(
            'Casting marks are unreadable or corrupt. Check the server log and repair the marks file.',
            body['detail'])
        self.assertNotIn(str(self.marks.parent), response.text)
        self.assertNotIn(str(self.marks), response.text)
        self.assertEqual(before, self.library.read_bytes())
        joined = '\n'.join(captured.output)
        self.assertIn('casting marks are unreadable', joined)
        self.assertIn('Permission denied', joined)

    def test_too_deep_marks_answer_422_and_other_damage_stays_500(self):
        # The casting page reads 409 as an edit made elsewhere, so 409 would hide the repair advice.
        self.client.post('/api/voice_library/casts', json={'name': 'Collection'}).raise_for_status()
        library = self.library.read_bytes()
        voice = 'persona/dh_1/abel_1'
        calls = (
            ('GET', '/api/casting/voices', {}),
            ('GET', '/api/casting/clone_config', {'params': {'voice_id': voice, 'speaker': 'ADAM'}}),
            ('POST', '/api/casting/marks', {'json': {'voice_id': voice, 'status': 'callback'}}),
            ('POST', '/api/casting/marks/batch', {'json': {'action': 'Set status', 'changes': [
                {'voice_id': voice, 'patch': {'status': 'callback'}, 'expected': {'status': 'unreviewed'}}]}}),
            ('POST', '/api/casting/lifecycle/batch', {'json': {'changes': [
                {'voice_id': voice, 'to': 'trashed', 'expected_lifecycle': 'active'}]}}),
            ('POST', '/api/voice_library/catalog_member', {'json': {
                'cast': 'Collection', 'voice_id': voice, 'name': 'ADAM'}}))
        deep = json.dumps({voice: {'tags': []}}).replace('[]', '[' * 1500 + ']' * 1500)
        for text, status in ((deep, 422), ('{"broken"', 500), ('[]', 500)):
            self.marks.write_text(text, encoding='utf-8')
            for method, path, request in calls:
                with self.subTest(path=path, text=text[:12]):
                    response = self.client.request(method, path, **request)
                    self.assertEqual(status, response.status_code, response.text)
                    self.assertEqual('error.voice.casting_marks_corrupt', response.json()['message_key'])
                    self.assertEqual(text, self.marks.read_text(encoding='utf-8'))
                    self.assertEqual(library, self.library.read_bytes())

    def test_casting_routes_unreadable_marks_log_cause_without_leaking_path(self):
        import errno
        import casting_catalog
        from fastapi.testclient import TestClient
        self.marks.write_text('{}', encoding='utf-8')
        voice = 'persona/dh_1/abel_1'
        real_open = open

        def deny_marks(path, *args, **kwargs):
            if Path(path) == self.marks:
                raise PermissionError(errno.EACCES, 'Permission denied', str(self.marks))
            return real_open(path, *args, **kwargs)

        cases = (
            ('GET /api/casting/voices', lambda c: c.get('/api/casting/voices')),
            ('POST /api/casting/marks', lambda c: c.post('/api/casting/marks', json={
                'voice_id': voice, 'status': 'callback'})),
            ('POST /api/casting/marks/batch', lambda c: c.post('/api/casting/marks/batch', json={
                'action': 'Set status',
                'changes': [{'voice_id': voice, 'patch': {'status': 'callback'}, 'expected': {'status': 'callback'}}]})),
            ('POST /api/casting/lifecycle/batch', lambda c: c.post('/api/casting/lifecycle/batch', json={
                'changes': [{'voice_id': voice, 'to': 'trashed', 'expected_lifecycle': 'active'}]})),
            ('GET /api/casting/clone_config', lambda c: c.get('/api/casting/clone_config', params={
                'voice_id': voice, 'speaker': 'ADAM'})),
        )
        with patch.object(casting_catalog, 'open', deny_marks, create=True), \
                TestClient(self.client.app, raise_server_exceptions=False) as client:
            for name, call in cases:
                with self.subTest(route=name), \
                        self.assertLogs('AlexandriaUI', level='WARNING') as captured:
                    response = call(client)
                self.assertEqual(500, response.status_code, response.text)
                body = response.json()
                self.assertEqual('error.voice.casting_marks_corrupt', body['message_key'])
                self.assertEqual(
                    'Casting marks are unreadable or corrupt. Check the server log and repair the marks file.',
                    body['detail'])
                self.assertNotIn(str(self.marks.parent), response.text)
                self.assertNotIn(str(self.marks), response.text)
                joined = '\n'.join(captured.output)
                self.assertTrue(
                    any(record.getMessage() == 'Casting marks are unreadable or corrupt' for record in captured.records),
                    joined)
                self.assertIn('casting marks are unreadable', joined)
                self.assertIn('Permission denied', joined)

        # Also cover get_casting_activity failing after get_casting_marks succeeded.
        from routers import casting
        with patch.object(casting, 'get_casting_activity',
                          side_effect=casting_catalog.CastingMarksCorrupt(
                              f'casting marks are unreadable: [Errno 13] Permission denied: {self.marks}')), \
                self.assertLogs('AlexandriaUI', level='WARNING') as captured, \
                TestClient(self.client.app, raise_server_exceptions=False) as client:
            response = client.get('/api/casting/voices')
        self.assertEqual(500, response.status_code, response.text)
        body = response.json()
        self.assertEqual('error.voice.casting_marks_corrupt', body['message_key'])
        self.assertNotIn(str(self.marks.parent), response.text)
        self.assertNotIn(str(self.marks), response.text)
        joined = '\n'.join(captured.output)
        self.assertTrue(
            any(record.getMessage() == 'Casting marks are unreadable or corrupt' for record in captured.records),
            joined)
        self.assertIn('Permission denied', joined)

    def test_casting_voices_unreadable_meta_logs_cause_without_leaking_path(self):
        import errno
        import casting_catalog
        from fastapi.testclient import TestClient

        target_meta = self.dir / 'persona' / 'dh_1' / 'abel_1' / 'meta.json'
        broken_dir = self.dir / 'persona' / 'dh_1' / 'broken_1'
        broken_dir.mkdir(parents=True)
        (broken_dir / 'meta.json').write_text('{not json', encoding='utf-8')
        leaked_path = '/synthetic/designed_voices/persona/dh_1/abel_1/meta.json'
        err_msg = 'Permission denied'
        real_open = open

        def deny_meta(path, *args, **kwargs):
            if Path(path) == target_meta:
                raise PermissionError(errno.EACCES, err_msg, leaked_path)
            return real_open(path, *args, **kwargs)

        with patch.object(casting_catalog, 'open', deny_meta, create=True), \
                self.assertLogs('AlexandriaUI', level='WARNING') as captured, \
                TestClient(self.client.app, raise_server_exceptions=False) as client:
            response = client.get('/api/casting/voices')
        self.assertEqual(200, response.status_code, response.text)
        body = response.json()
        skipped = {entry['id']: entry['reason'] for entry in body['skipped']}
        self.assertEqual('unreadable meta.json', skipped.get('persona/dh_1/abel_1'))
        self.assertIn('persona/dh_1/broken_1', skipped)
        self.assertNotEqual('unreadable meta.json', skipped['persona/dh_1/broken_1'])
        self.assertNotIn('/synthetic/', response.text)
        self.assertNotIn(leaked_path, response.text)
        self.assertNotIn(str(target_meta), response.text)
        self.assertNotIn('[Errno', response.text)
        self.assertNotIn(err_msg, response.text)
        joined = '\n'.join(captured.output)
        self.assertTrue(
            any(record.getMessage() == 'Could not read persona meta.json for persona/dh_1/abel_1'
                and record.exc_info for record in captured.records),
            joined)
        self.assertIn(err_msg, joined)
        self.assertIn(leaked_path, joined)

    def test_collection_saves_clone_and_applies_through_existing_book_fence(self):
        created = self.client.post('/api/voice_library/casts', json={'name': 'Collection'})
        self.assertEqual(200, created.status_code, created.text)
        saved = self.client.post('/api/voice_library/catalog_member', json={
            'cast': 'Collection', 'voice_id': 'persona/dh_1/abel_1', 'name': 'ADAM'})
        self.assertEqual(200, saved.status_code, saved.text)
        member = json.loads(self.library.read_text())['casts']['Collection']['members']['adam']
        built = self.client.get('/api/casting/clone_config', params={'voice_id': 'persona/dh_1/abel_1', 'speaker': 'ADAM'}).json()['config']
        self.assertEqual(built, member['config'])
        matched = self.client.post('/api/voice_library/match', json={'name': 'Collection'})
        self.assertEqual(200, matched.status_code, matched.text)
        before = self.config.read_bytes()
        stale = self.client.post('/api/voice_library/apply', json={
            'cast': 'Collection', 'mapping': {'ADAM': 'adam'}, 'book_token': '0' * 64})
        self.assertEqual(409, stale.status_code, stale.text)
        self.assertEqual(before, self.config.read_bytes())
        applied = self.client.post('/api/voice_library/apply', json={
            'cast': 'Collection', 'mapping': {'ADAM': 'adam'}, 'book_token': matched.json()['book_token']})
        self.assertEqual(200, applied.status_code, applied.text)
        self.assertEqual(['ADAM'], applied.json()['applied'])
        config = json.loads(self.config.read_text())
        self.assertEqual(built, config['ADAM'])
        self.assertEqual({'voice': 'preserve'}, config['EVE'])

    def test_collection_refusals_preserve_library(self):
        self.client.post('/api/voice_library/casts', json={'name': 'Collection'})
        request = {'cast': 'Collection', 'voice_id': 'persona/dh_1/abel_1', 'name': 'ADAM'}
        self.assertEqual(200, self.client.post('/api/voice_library/catalog_member', json=request).status_code)
        before = self.library.read_bytes()
        for patch, code in [({}, 409), ({'voice_id': 'persona/dh_1/mute_1'}, 409),
                            ({'voice_id': '../../secret'}, 404), ({'cast': 'Absent'}, 404),
                            ({'name': ' '}, 400), ({'cast': '__shared__'}, 400), ({'name': ''}, 422)]:
            with self.subTest(patch=patch):
                response = self.client.post('/api/voice_library/catalog_member', json={**request, **patch})
                self.assertEqual(code, response.status_code, response.text)
                self.assertEqual(before, self.library.read_bytes())

    def test_catalog_member_finds_a_member_stored_under_mains_key(self):
        # #2665: `Strauß` saved on main is stored as `strauß`; `STRAUSS` is the same speaker.
        for stored, name in (({'strauß': {'name': 'Strauß'}}, 'STRAUSS'),
                             ({'kılıç': {'name': 'Kılıç'}, 'kiliç': {'name': 'KILIÇ'}}, 'Kiliç')):
            with self.subTest(name=name):
                self.library.write_text(json.dumps({'favorites': [], 'shared': {},
                                                    'casts': {'Collection': {'members': stored}}}))
                before = self.library.read_bytes()
                response = self.client.post('/api/voice_library/catalog_member', json={
                    'cast': 'Collection', 'voice_id': 'persona/dh_1/abel_1', 'name': name})
                self.assertEqual(409, response.status_code, response.text)
                self.assertEqual(before, self.library.read_bytes())
        self.assertIn('"KILIÇ", "Kılıç"', response.json()['detail'])

    def test_catalog_member_stores_a_new_member_under_mains_key(self):
        # #2665 compares the fold but stores main's `lower()` key: `strauß`, not `strauss`.
        self.library.write_text(json.dumps({'favorites': [], 'shared': {}, 'casts': {'Collection': {
            'members': {'hero': {'name': 'Hero'}}}}}))
        response = self.client.post('/api/voice_library/catalog_member', json={
            'cast': 'Collection', 'voice_id': 'persona/dh_1/abel_1', 'name': 'Strauß'})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual('strauß', response.json()['key'])
        members = json.loads(self.library.read_text())['casts']['Collection']['members']
        self.assertEqual(['hero', 'strauß'], sorted(members))
        self.assertEqual('Strauß', members['strauß']['name'])

    def test_library_lists_voices_and_only_their_marks(self):
        self.marks.write_text(json.dumps({'persona/dh_1/abel_1': {'status': 'shortlist'},
                                          'persona/gone/voice': {'status': 'reject'}}), encoding='utf-8')
        body = self.client.get('/api/casting/voices').json()
        self.assertEqual(['persona/dh_1/abel_1', 'persona/dh_1/mute_1'], [v['id'] for v in body['voices']])
        self.assertEqual({'persona/dh_1/abel_1': {'status': 'shortlist'}}, body['marks'])

    def test_mark_round_trip_and_refusals(self):
        ok = self.client.post('/api/casting/marks', json={'voice_id': 'persona/dh_1/abel_1', 'status': 'callback'})
        self.assertEqual(200, ok.status_code, ok.text)
        self.assertEqual({'status': 'callback'}, ok.json()['mark'])
        self.assertEqual(400, self.client.post('/api/casting/marks', json={
            'voice_id': 'persona/dh_1/abel_1', 'status': 'maybe'}).status_code)
        self.assertEqual(404, self.client.post('/api/casting/marks', json={
            'voice_id': 'persona/dh_1/nobody', 'status': 'shortlist'}).status_code)
        self.assertEqual(422, self.client.post('/api/casting/marks', json={
            'voice_id': '../../etc/passwd', 'status': 'shortlist'}).status_code)
        self.assertEqual({'persona/dh_1/abel_1': {'status': 'callback'}}, json.loads(self.marks.read_text()))

    def test_mark_tag_colors_round_trip_and_refusals(self):
        voice = {'voice_id': 'persona/dh_1/abel_1'}
        saved = self.client.post('/api/casting/marks', json={**voice, 'tags': ['warm', 'mentor'],
                                                             'tag_colors': {'warm': 'red'}})
        self.assertEqual(200, saved.status_code, saved.text)
        self.assertEqual({'tags': ['warm', 'mentor'], 'tag_colors': {'warm': 'red'}}, saved.json()['mark'])
        self.assertEqual({'tags': ['warm', 'mentor'], 'tag_colors': {'warm': 'red'}},
                         json.loads(self.marks.read_text())['persona/dh_1/abel_1'])
        before = self.marks.read_bytes()
        self.assertEqual(400, self.client.post('/api/casting/marks', json={
            **voice, 'tag_colors': {'warm': 'pink'}}).status_code)
        self.assertEqual(400, self.client.post('/api/casting/marks', json={
            **voice, 'tag_colors': {'gone': 'red'}}).status_code)
        self.assertEqual(422, self.client.post('/api/casting/marks', json={
            **voice, 'tag_colors': {'warm': 5}}).status_code)
        self.assertEqual(before, self.marks.read_bytes())
        cleared = self.client.post('/api/casting/marks', json={**voice, 'tag_colors': {}})
        self.assertEqual(200, cleared.status_code, cleared.text)
        self.assertEqual({'tags': ['warm', 'mentor'], 'tag_colors': {}}, cleared.json()['mark'])

    def test_clone_config_for_a_voice_with_audio_and_refusals(self):
        body = self.client.get('/api/casting/clone_config',
                               params={'voice_id': 'persona/dh_1/abel_1', 'speaker': 'ADAM'}).json()
        self.assertEqual('clone', body['config']['type'])
        self.assertEqual('designed_voices/persona/dh_1/abel_1/preview.wav', body['config']['ref_audio'])
        self.assertEqual(409, self.client.get('/api/casting/clone_config',
                                              params={'voice_id': 'persona/dh_1/mute_1', 'speaker': 'ADAM'}).status_code)
        self.assertEqual(404, self.client.get('/api/casting/clone_config',
                                              params={'voice_id': 'persona/dh_1/nobody', 'speaker': 'ADAM'}).status_code)
        self.assertEqual(400, self.client.get('/api/casting/clone_config',
                                              params={'voice_id': '../x', 'speaker': 'ADAM'}).status_code)

    def _add_designer_and_unicode_persona(self):
        (self.dir / 'abc_1-2.3.wav').write_bytes(b'RIFF')
        (self.dir / 'manifest.json').write_text(json.dumps([{
            'id': 'abc_1-2.3', 'name': 'Designer One', 'description': 'Warm narrator.',
            'sample_text': 'Synthetic sample.', 'filename': 'abc_1-2.3.wav',
        }]), encoding='utf-8')
        uni = self.dir / 'persona' / '日本語' / '花子'
        uni.mkdir(parents=True)
        (uni / 'preview.wav').write_bytes(b'RIFF')
        (uni / 'meta.json').write_text(json.dumps({
            'book_id': '日本語', 'speaker': '花子', 'description': 'Clear voice.',
            'ref_text': 'Synthetic line.', 'preview': 'designed_voices/persona/日本語/花子/preview.wav',
        }), encoding='utf-8')

    def test_clone_config_rejects_trailing_and_embedded_newlines_directly(self):
        from fastapi import HTTPException
        from routers import casting

        bad_ids = (
            'designer/abc\n',
            'designer/abc\r',
            'designer/abc\r\n',
            '\ndesigner/abc',
            'persona/a/b\n',
            'persona/a/b\r',
            'persona/a/b\r\n',
            '\npersona/a/b',
            'persona/a\nb/c',
            'persona/a\rb/c',
            'persona/a/b\nc',
            'persona/a/b\rc',
        )
        with patch.object(casting, 'get_catalog_voice', side_effect=AssertionError('lookup must not run')):
            for bad_id in bad_ids:
                with self.subTest(voice_id=bad_id):
                    self.assertIsNone(re.match(casting.VOICE_ID_PATTERN, bad_id))
                    with self.assertRaises(HTTPException) as ctx:
                        casting.get_casting_clone_config(bad_id, 'ALICE')
                    self.assertEqual(400, ctx.exception.status_code)
                    self.assertEqual('Invalid voice id', ctx.exception.detail)
            with self.assertRaises(HTTPException) as ctx:
                casting.get_casting_clone_config(None, 'ALICE')
            self.assertEqual(400, ctx.exception.status_code)
            self.assertEqual('Invalid voice id', ctx.exception.detail)

    def test_clone_config_route_rejects_percent_encoded_newlines_with_400(self):
        encoded_cases = (
            'designer/abc%0a',
            'designer/abc%0d',
            'designer/abc%0d%0a',
            '%0adesigner/abc',
            'persona/a/b%0a',
            'persona/a/b%0d',
            'persona/a/b%0d%0a',
            '%0apersona/a/b',
            'persona/a%0ab/c',
            'persona/a%0db/c',
            'persona/a/b%0ac',
            'persona/a/b%0dc',
        )
        for encoded in encoded_cases:
            with self.subTest(encoded=encoded):
                response = self.client.get(f'/api/casting/clone_config?voice_id={encoded}&speaker=ALICE')
                self.assertEqual(400, response.status_code, response.text)
                self.assertEqual('Invalid voice id', response.json()['detail'])

    def test_clone_config_accepts_valid_shapes_and_rejects_bad_shapes(self):
        from routers import casting
        self._add_designer_and_unicode_persona()

        for voice_id, expected_audio in (
            ('designer/abc_1-2.3', 'designed_voices/abc_1-2.3.wav'),
            ('persona/dh_1/abel_1', 'designed_voices/persona/dh_1/abel_1/preview.wav'),
            ('persona/日本語/花子', 'designed_voices/persona/日本語/花子/preview.wav'),
        ):
            with self.subTest(valid_present=voice_id):
                direct = casting.get_casting_clone_config(voice_id, 'ALICE')
                self.assertEqual(voice_id, direct['voice_id'])
                self.assertEqual(expected_audio, direct['config']['ref_audio'])
                response = self.client.get('/api/casting/clone_config',
                                           params={'voice_id': voice_id, 'speaker': 'ALICE'})
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual(expected_audio, response.json()['config']['ref_audio'])

        for voice_id in ('designer/other_1-2.3', 'persona/book/char', 'persona/café/rené'):
            with self.subTest(valid_missing=voice_id):
                response = self.client.get('/api/casting/clone_config',
                                           params={'voice_id': voice_id, 'speaker': 'ALICE'})
                self.assertEqual(404, response.status_code, response.text)

        for bad_id in (
            'persona//b',
            'persona/a/',
            'persona/a/b/c',
            'persona/a\\b/c',
            'persona/a/b\\c',
            'designer/',
            'designer/a/b',
            'designer/a\\b',
            'designer/café',
            '../x',
            'other/a/b',
        ):
            with self.subTest(invalid=bad_id):
                response = self.client.get('/api/casting/clone_config',
                                           params={'voice_id': bad_id, 'speaker': 'ALICE'})
                self.assertEqual(400, response.status_code, response.text)
                self.assertEqual('Invalid voice id', response.json()['detail'])

    def test_casting_mark_and_lifecycle_routes_reject_newlines_with_422(self):
        self._add_designer_and_unicode_persona()
        for bad_id in (
            'designer/abc\n',
            'persona/a/b\n',
            'persona/a/b\r',
            'persona/a/b\r\n',
            'persona/a\nb/c',
            'persona/a\rb/c',
            'persona/a/b\nc',
        ):
            with self.subTest(bad_id=bad_id):
                self.assertEqual(422, self.client.post('/api/casting/marks', json={
                    'voice_id': bad_id, 'status': 'shortlist'}).status_code)
                self.assertEqual(422, self.client.post('/api/casting/marks/batch', json={
                    'action': 'Set status',
                    'changes': [{'voice_id': bad_id, 'patch': {'status': 'shortlist'}, 'expected': {}}],
                }).status_code)
                self.assertEqual(422, self.client.post('/api/casting/lifecycle/batch', json={
                    'changes': [{'voice_id': bad_id, 'to': 'trashed', 'expected_lifecycle': 'active'}],
                }).status_code)
        self.assertFalse(self.marks.exists())
        for valid_id in ('designer/abc_1-2.3', 'persona/日本語/花子'):
            with self.subTest(valid_id=valid_id):
                ok = self.client.post('/api/casting/marks', json={'voice_id': valid_id, 'status': 'shortlist'})
                self.assertEqual(200, ok.status_code, ok.text)


_DESIGNER_SEGMENT = st.text(
    alphabet='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-',
    min_size=1,
    max_size=40,
)
_PERSONA_SEGMENT = st.text(
    alphabet=st.characters(blacklist_categories=('Cs',), blacklist_characters='/\\\r\n'),
    min_size=1,
    max_size=40,
)
_LINEBREAK = st.sampled_from(['\n', '\r', '\r\n'])


class CastingVoiceIdPropertyTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertGreater(len(configured), 0)
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @given(
        voice_id=st.one_of(
            st.builds(lambda seg, lb: f'designer/{seg}{lb}', _DESIGNER_SEGMENT, _LINEBREAK),
            st.builds(lambda lb, seg: f'{lb}designer/{seg}', _LINEBREAK, _DESIGNER_SEGMENT),
            st.builds(lambda a, b, lb: f'persona/{a}/{b}{lb}', _PERSONA_SEGMENT, _PERSONA_SEGMENT, _LINEBREAK),
            st.builds(lambda lb, a, b: f'{lb}persona/{a}/{b}', _LINEBREAK, _PERSONA_SEGMENT, _PERSONA_SEGMENT),
            st.builds(
                lambda a1, lb, a2, b: f'persona/{a1}{lb}{a2}/{b}',
                _PERSONA_SEGMENT, _LINEBREAK, _PERSONA_SEGMENT, _PERSONA_SEGMENT,
            ),
            st.builds(
                lambda a, b1, lb, b2: f'persona/{a}/{b1}{lb}{b2}',
                _PERSONA_SEGMENT, _PERSONA_SEGMENT, _LINEBREAK, _PERSONA_SEGMENT,
            ),
        )
    )
    @example('designer/abc\n')
    @example('persona/a/b\n')
    @example('persona/a/b\r\n')
    @example('persona/a\nb/c')
    @example('persona/a\rb/c')
    def test_voice_ids_with_linebreaks_are_always_rejected(self, voice_id):
        from fastapi import HTTPException
        from pydantic import ValidationError
        from routers import casting

        self.assertIsNone(re.match(casting.VOICE_ID_PATTERN, voice_id))
        with patch.object(casting, 'get_catalog_voice', side_effect=AssertionError('lookup must not run')):
            with self.assertRaises(HTTPException) as ctx:
                casting.get_casting_clone_config(voice_id, 'ALICE')
        self.assertEqual(400, ctx.exception.status_code)
        self.assertEqual('Invalid voice id', ctx.exception.detail)
        with self.assertRaises(ValidationError):
            casting.CastingMarkRequest(voice_id=voice_id)

    @given(
        voice_id=st.one_of(
            _DESIGNER_SEGMENT.map(lambda seg: f'designer/{seg}'),
            st.builds(lambda book, char: f'persona/{book}/{char}', _PERSONA_SEGMENT, _PERSONA_SEGMENT),
        )
    )
    @example('designer/abc_1-2.3')
    @example('persona/book/char')
    @example('persona/日本語/花子')
    def test_valid_voice_ids_pass_validation_and_reach_catalog_lookup(self, voice_id):
        from fastapi import HTTPException
        from routers import casting

        self.assertIsNotNone(re.match(casting.VOICE_ID_PATTERN, voice_id))
        with patch.object(casting, 'get_catalog_voice', return_value=None):
            with self.assertRaises(HTTPException) as ctx:
                casting.get_casting_clone_config(voice_id, 'ALICE')
        self.assertEqual(404, ctx.exception.status_code)
        self.assertEqual(voice_id, casting.CastingMarkRequest(voice_id=voice_id).voice_id)

    @given(voice_id=st.text(min_size=1, max_size=400))
    @example('designer/abc\n')
    @example('persona/a/b\n')
    @example('persona/a\nb/c')
    @example('persona//b')
    @example('persona/a/b/c')
    @example('persona/a\\b/c')
    @example('designer/abc_1-2.3')
    @example('persona/日本語/花子')
    def test_clone_config_pattern_and_pydantic_agree_on_arbitrary_strings(self, voice_id):
        from fastapi import HTTPException
        from pydantic import ValidationError
        from routers import casting

        pattern_ok = re.match(casting.VOICE_ID_PATTERN, voice_id) is not None
        with patch.object(casting, 'get_catalog_voice', return_value=None):
            with self.assertRaises(HTTPException) as ctx:
                casting.get_casting_clone_config(voice_id, 'ALICE')
        clone_ok = ctx.exception.status_code == 404
        if not clone_ok:
            self.assertEqual(400, ctx.exception.status_code)
            self.assertEqual('Invalid voice id', ctx.exception.detail)
        try:
            casting.CastingMarkRequest(voice_id=voice_id)
            model_ok = True
        except ValidationError:
            model_ok = False
        self.assertEqual(pattern_ok, clone_ok)
        self.assertEqual(clone_ok, model_ok)
        if '\n' in voice_id or '\r' in voice_id:
            self.assertFalse(clone_ok)


if __name__ == '__main__':
    unittest.main()
