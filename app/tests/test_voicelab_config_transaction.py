"""Concurrent Voice Lab settings requests must retain both sets of edits."""
from tests.test_support import assert_file_lock_released
from contextlib import contextmanager
import errno
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st
import core
from file_access import FileRefusal
from json_depth import CONFIG_MAX_JSON_DEPTH
from routers import voicelab
from tests import hypothesis_profile  # noqa: F401
from utils import atomic_json_write, file_lock


class VoicelabConfigTransactionTests(unittest.TestCase):
    @contextmanager
    def config_client(self):
        app = FastAPI()
        app.add_exception_handler(core.AppError, core.handle_app_error)
        app.include_router(voicelab.router)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'voicelab_config.json')
            with patch.object(core, 'VOICELAB_CONFIG_PATH', str(path)), \
                 patch.object(voicelab, 'VOICELAB_CONFIG_PATH', str(path)), \
                 TestClient(app) as client:
                yield path, client

    def assert_save_refused(self, path, client, original):
        with patch.object(voicelab, 'atomic_json_write', wraps=atomic_json_write) as write:
            response = client.post('/api/voicelab/config', json={'zips_dir': 'new datasets'})
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual({
            'detail': f'The settings file {path.name} could not be read. Check its permissions, then try again.',
            'message_key': 'error.settings.unreadable',
            'message_values': {'name': path.name},
        }, response.json())
        self.assertEqual(original, path.read_bytes())
        write.assert_not_called()
        assert_file_lock_released(str(path))

    def test_bad_config_allows_read_only_defaults_but_refuses_save(self):
        with self.config_client() as (path, client):
            for original in (b'{"epub_dirs":["old books"],', b'', b'{"zips_dir":"\xff"}',
                             b'[]', b'null', b'false', b'42', b'"old"', b'{"zips_dir":NaN}'):
                with self.subTest(original=original):
                    path.write_bytes(original)
                    self.assertEqual(core.VOICELAB_DEFAULTS, core._load_voicelab_config())
                    self.assert_save_refused(path, client, original)

    def test_read_error_cannot_reset_saved_paths_and_retry_preserves_them(self):
        with self.config_client() as (path, client):
            original = b'{"epub_dirs":["old books"]}'
            path.write_bytes(original)
            for error in (PermissionError(str(path)), FileNotFoundError(str(path)), OSError(str(path))):
                with self.subTest(error=type(error)), patch('core.open', side_effect=error):
                    self.assert_save_refused(path, client, original)
            response = client.post('/api/voicelab/config', json={'zips_dir': 'new datasets'})
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(['old books'], json.loads(path.read_bytes())['epub_dirs'])

    def test_half_a_character_in_saved_paths_does_not_close_the_page(self):
        """JSON can hold a lone surrogate, but the answer to the page cannot (#4527)."""
        good = {'rocm_python': 'saved python', 'profiler_model': 'saved model',
                'epub_dirs': ['saved books'], 'zips_dir': 'saved datasets'}
        with self.config_client() as (path, client):
            for key, broken in (('rocm_python', 'python\ud800'), ('profiler_model', '\udfffmodel'),
                                ('epub_dirs', ['good books', 'books\udce9']), ('zips_dir', 'data\ud83d sets')):
                with self.subTest(key=key):
                    original = json.dumps({**good, key: broken, 'extra': 'also \ud800'}).encode('ascii')
                    path.write_bytes(original)
                    with self.assertLogs(core.logger, 'WARNING') as logs:
                        response = client.get('/api/voicelab/config')
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual({**good, key: core.VOICELAB_DEFAULTS[key]}, response.json()['config'])
                    self.assertTrue(any(key in line and path.name in line for line in logs.output), logs.output)
                    self.assert_save_refused(path, client, original)

    def test_a_whole_character_above_the_first_plane_is_kept(self):
        with self.config_client() as (path, client):
            path.write_bytes(json.dumps({'zips_dir': 'data \U0001f600', 'epub_dirs': ['本']}).encode('ascii'))
            with self.assertNoLogs(core.logger, 'WARNING'):
                config = client.get('/api/voicelab/config').json()['config']
            self.assertEqual(('data \U0001f600', ['本']), (config['zips_dir'], config['epub_dirs']))

    def test_a_request_with_half_a_character_is_refused_and_nothing_is_written(self):
        """Linux takes a path with \\udce9 in it, so the save itself could store what the page cannot show again."""
        with self.config_client() as (path, client):
            for key, value in (('zips_dir', 'data\ud800'), ('zips_dir', 'caf\udce9'), ('rocm_python', 'python\udce9'),
                               ('profiler_model', '\udce9model'), ('epub_dirs', ['good books', 'books\udce9'])):
                with self.subTest(key=key, value=ascii(value)):
                    response = client.post('/api/voicelab/config', content=json.dumps({key: value}).encode('ascii'),
                                           headers={'content-type': 'application/json'})
                    self.assertEqual((400, {'detail': f'{key} must not contain half of a character (a lone surrogate).'}),
                                     (response.status_code, response.json()))
                    self.assertFalse(path.exists())
                    assert_file_lock_released(str(path))

    def test_a_setting_of_the_wrong_type_is_named_and_never_replaced(self):
        """A save writes every setting, so it must not put a default over a value the user can still correct (#4527)."""
        cases = (({'epub_dirs': 'old books'}, 'epub_dirs'), ({'epub_dirs': ['old books', 7]}, 'epub_dirs'),
                 ({'epub_dirs': {}}, 'epub_dirs'), ({'zips_dir': ['old datasets']}, 'zips_dir'),
                 ({'zips_dir': 0}, 'zips_dir'), ({'zips_dir': False}, 'zips_dir'),
                 ({'profiler_model': {'path': 'old model'}}, 'profiler_model'), ({'rocm_python': 3}, 'rocm_python'),
                 ({'zips_dir': 7, 'rocm_python': []}, 'rocm_python, zips_dir'))
        with self.config_client() as (path, client):
            for wrong, settings in cases:
                saved = {'zips_dir': 'old datasets', 'epub_dirs': ['old books'], **wrong}
                original = json.dumps(saved).encode()
                for request in ({'profiler_model': ''}, {'zips_dir': 'new datasets', 'epub_dirs': ['new books']}):
                    with self.subTest(wrong=wrong, request=request):
                        path.write_bytes(original)
                        response = client.post('/api/voicelab/config', json=request)
                        self.assertEqual(409, response.status_code, response.text)
                        self.assertEqual({
                            'detail': f'The settings file {path.name} has a value for {settings} that cannot be used, '
                                      'so nothing was saved. Correct or remove that value in the file, then save again.',
                            'message_key': 'error.settings.unusable_value',
                            'message_values': {'name': path.name, 'settings': settings},
                        }, response.json())
                        self.assertEqual(original, path.read_bytes())
                        assert_file_lock_released(str(path))
                # The page still opens: the wrong value shows its default, the others stay.
                read = core._load_voicelab_config()
                for key, default in core.VOICELAB_DEFAULTS.items():
                    self.assertEqual(default if key in settings else saved.get(key, default), read[key], (wrong, key))

    def test_an_empty_setting_holds_nothing_and_a_save_keeps_the_others(self):
        with self.config_client() as (path, client):
            path.write_text(json.dumps({key: None for key in core.VOICELAB_DEFAULTS} | {'epub_dirs': ['old books']}))
            with self.assertNoLogs(core.logger, 'WARNING'):
                response = client.post('/api/voicelab/config', json={'zips_dir': 'new datasets'})
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual({**core.VOICELAB_DEFAULTS, 'epub_dirs': ['old books'], 'zips_dir': 'new datasets'},
                             json.loads(path.read_text()))

    def test_a_file_the_system_refuses_is_named_with_the_reason_and_not_called_damaged(self):
        with self.config_client() as (path, client):
            original = b'{"epub_dirs":["old books"]}'
            path.write_bytes(original)
            for refusal in (FileRefusal('The file is open.', 'error.file.in_use', {'name': path.name}),
                            FileRefusal('The path is too long.', 'error.file.path_too_long', {'length': 300, 'limit': 259})):
                error = PermissionError(errno.EACCES, 'Access is denied', str(path))
                with self.subTest(key=refusal.key), patch('core.open', side_effect=error), \
                     patch.object(core, 'get_file_refusal', return_value=refusal) as get_refusal, \
                     self.assertNoLogs(core.logger, 'WARNING'):
                    response = client.post('/api/voicelab/config', json={'zips_dir': 'new datasets'})
                self.assertEqual(409, response.status_code, response.text)
                self.assertEqual({'detail': refusal.message, 'message_key': refusal.key,
                                  'message_values': refusal.values}, response.json())
                get_refusal.assert_called_once_with(error, str(path))
                self.assertEqual(original, path.read_bytes())
                assert_file_lock_released(str(path))

    def test_a_path_that_is_too_long_is_reported_by_the_real_file_check(self):
        with self.config_client() as (path, client):
            error = OSError(errno.ENAMETOOLONG, 'File name too long', str(path))
            with patch('core.open', side_effect=error):
                body = client.post('/api/voicelab/config', json={'zips_dir': 'new datasets'}).json()
                self.assertEqual(core.VOICELAB_DEFAULTS, core._load_voicelab_config())
            self.assertIn(body['message_key'], ('error.file.path_too_long', 'error.file.path_too_long_unnamed'))
            self.assertFalse(path.exists())

    def test_missing_file_creates_config_with_defaults_and_requested_edits(self):
        with self.config_client() as (path, client):
            response = client.post('/api/voicelab/config', json={'zips_dir': ' new datasets '})
            self.assertEqual(200, response.status_code, response.text)
            saved = json.loads(path.read_bytes())
            self.assertEqual({**core.VOICELAB_DEFAULTS, 'zips_dir': 'new datasets'}, saved)
            self.assertEqual(saved, response.json()['config'])
            assert_file_lock_released(str(path))

    @given(depth=st.integers(min_value=2, max_value=2 * CONFIG_MAX_JSON_DEPTH))
    @example(depth=250)
    @example(depth=251)
    def test_save_respects_config_depth_including_the_root_object(self, depth):
        with self.config_client() as (path, client):
            nested = b'[' * (depth - 1) + b'0' + b']' * (depth - 1)
            original = b'{"epub_dirs":["old books"],"extra":' + nested + b'}'
            path.write_bytes(original)
            if depth > CONFIG_MAX_JSON_DEPTH:
                self.assert_save_refused(path, client, original)
            else:
                response = client.post('/api/voicelab/config', json={'zips_dir': 'new datasets'})
                self.assertEqual(200, response.status_code, response.text)
                saved = json.loads(path.read_bytes())
                self.assertEqual(['old books'], saved['epub_dirs'])
                self.assertEqual('new datasets', saved['zips_dir'])

    def test_actual_concurrent_settings_posts_merge_latest_config_under_one_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp,'voicelab_config.json')
            initial = {'rocm_python':'','profiler_model':'','epub_dirs':['old books'],'zips_dir':'old datasets'}
            path.write_text(json.dumps(initial))
            before = path.read_bytes()
            paused, release, second_reached = threading.Event(), threading.Event(), threading.Event()
            observed = {'loads':0,'locks':0}
            counter_lock = threading.Lock()
            responses, errors = {}, []
            load = voicelab._load_voicelab_config

            def observed_load(**kwargs):
                result = load(**kwargs)
                with counter_lock:
                    observed['loads'] += 1
                    if observed['loads'] == 2:
                        second_reached.set()
                return result

            @contextmanager
            def observed_lock(target):
                with counter_lock:
                    observed['locks'] += 1
                    if observed['locks'] == 2:
                        second_reached.set()
                with file_lock(target):
                    yield

            def publish(data, target, **kwargs):
                if data['zips_dir'] == 'new datasets' and data['epub_dirs'] == ['old books']:
                    paused.set()
                    if not release.wait(4):
                        raise AssertionError('Test did not release first settings publisher')
                return atomic_json_write(data,target)

            app = FastAPI()
            app.include_router(voicelab.router)
            def save(label,payload):
                try:
                    # Separate portals let us reproduce concurrent server workers too.
                    with TestClient(app) as client:
                        responses[label] = client.post('/api/voicelab/config',json=payload)
                except BaseException as exc:
                    errors.append(exc)

            first = threading.Thread(target=save,args=('first',{'zips_dir':' new datasets '}))
            second = threading.Thread(target=save,args=('second',{'epub_dirs':[' new books ','']}))
            with patch.object(core,'VOICELAB_CONFIG_PATH',str(path)), \
                 patch.object(voicelab,'VOICELAB_CONFIG_PATH',str(path)), \
                 patch.object(voicelab,'_load_voicelab_config',side_effect=observed_load), \
                 patch.object(voicelab,'atomic_json_write',side_effect=publish), \
                 patch.object(voicelab,'file_lock',observed_lock,create=True):
                first.start()
                try:
                    self.assertTrue(paused.wait(2))
                    second.start()
                    self.assertTrue(second_reached.wait(2))
                    second.join(0.1)
                    waited = second.is_alive()
                    preserved = path.read_bytes() == before
                finally:
                    release.set()
                    first.join(5)
                    if second.ident is not None:
                        second.join(5)
            self.assertFalse(first.is_alive())
            self.assertFalse(second.is_alive())
            self.assertEqual([],errors)
            for response in responses.values():
                self.assertEqual(200,response.status_code,response.text)
            self.assertEqual({'first','second'},set(responses))
            saved = json.loads(path.read_text())
            self.assertEqual('new datasets',saved['zips_dir'])
            self.assertEqual(['new books'],saved['epub_dirs'])
            self.assertEqual('',saved['rocm_python'])
            self.assertEqual('',saved['profiler_model'])
            self.assertTrue(waited,'Second publisher bypassed first request transaction')
            self.assertTrue(preserved,'Second request wrote before the first transaction completed')
            assert_file_lock_released(str(path))
            self.assertEqual('new datasets',responses['second'].json()['config']['zips_dir'])

    def test_write_failure_preserves_config_and_releases_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp,'voicelab_config.json')
            before = b'{"rocm_python":"","profiler_model":"","epub_dirs":["old books"],"zips_dir":"old datasets"}'
            path.write_bytes(before)
            app = FastAPI()
            app.include_router(voicelab.router)
            with patch.object(core,'VOICELAB_CONFIG_PATH',str(path)), \
                 patch.object(voicelab,'VOICELAB_CONFIG_PATH',str(path)), \
                 patch.object(voicelab,'atomic_json_write',side_effect=PermissionError('fixture denied')), \
                 TestClient(app,raise_server_exceptions=False) as client:
                response = client.post('/api/voicelab/config',json={'zips_dir':'new datasets'})
            self.assertEqual(500,response.status_code)
            self.assertEqual(before,path.read_bytes())
            assert_file_lock_released(str(path))
