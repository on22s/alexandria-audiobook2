"""Audiobookshelf routes: secret storage, server-bound preview/send, and status (#1727)."""
import asyncio
import contextlib
import errno
import hashlib
import json
import os
import stat
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
import tests.hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from hypothesis import given, strategies as st

from export_quality import get_export_file_version
from routers import editor
from tests.test_audiobookshelf_delivery import FakeKeyring, RawAbsServer
from tests.test_support import get_deep_json_array
import audiobookshelf_delivery as delivery
from tests.refactor_patch_helpers import get_editor_family, patch_family


class UnreadableKeyring(FakeKeyring):
    """A secure-looking backend whose read fails, like a locked store."""

    def __init__(self):
        super().__init__()
        self.get_keyring = lambda: object()

    def get_password(self, service, account):
        raise RuntimeError('locked: route-secret would leak here')


class UnwritableKeyring(UnreadableKeyring):
    def set_password(self, service, account, value):
        raise RuntimeError('locked: route-secret would leak here')


class PlaintextKeyringBackend:
    """A non-secure backend shape; delivery refuses to use it."""


class InsecureKeyring(FakeKeyring):
    def __init__(self):
        super().__init__()
        self.get_keyring = lambda: PlaintextKeyringBackend()


class AbsRouteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = self.tmp.name
        self.app = FastAPI()
        self.app.include_router(editor.router)
        self.fake = FakeKeyring()
        self.server = RawAbsServer().start()
        self.base = f'http://127.0.0.1:{self.server.port}'
        self.book_token = 'a' * 64
        self.export_path = os.path.join(self.data_dir, 'cloned_audiobook.mp3')
        # 200 KiB synthetic payload: exercises real transport above 64 KiB.
        self.payload = (b'synthetic-audiobook-bytes-' * 1) * 8500
        Path(self.export_path).write_bytes(self.payload)
        self.file_version = get_export_file_version(self.export_path)
        self.sha256 = hashlib.sha256(self.payload).hexdigest()
        self.report = {
            'status': 'verified', 'file': 'cloned_audiobook.mp3',
            'file_version': self.file_version, 'sha256': self.sha256,
            'output_bytes': len(self.payload), 'input_revision': 'rev_1',
            'input_binding': 'current', 'book_token': self.book_token,
        }

    def tearDown(self):
        self.server.stop()
        self.tmp.cleanup()

    def _client(self):
        return TestClient(self.app), patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), \
            patch.object(delivery, '_get_keyring', return_value=self.fake)

    def _flow_patches(self):
        import export_quality_session
        return [
            patch_family(get_editor_family(), '_abs_book_check', lambda token: None),
            patch.object(delivery, 'get_report_for_export', return_value=self.report),
            patch.object(export_quality_session, 'get_export_input_revision',
                         return_value={'revision': 'rev_1', 'scope': 'full'}),
            patch('project_scope_exports.require_scope_export_current', return_value=None),
        ]

    def _preview_body(self):
        return {'expected_book_token': self.book_token, 'export_file': 'cloned_audiobook.mp3',
                'library_id': 'lib_1', 'folder_id': 'fol_1', 'title': 'Route Book',
                'author': '', 'series': '', 'base_url': self.base}

    def test_config_stores_key_in_credential_store_only(self):
        client, patch_dir, patch_keyring = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            response = client.post('/api/abs/config',
                                   json={'base_url': self.base, 'api_key': 'route-secret'})
            self.assertEqual(200, response.status_code)
            body = response.json()
            self.assertTrue(body['has_key'])
            self.assertNotIn('route-secret', response.text)
            self.assertEqual(body['key_store'], 'OS credential store')
            # The config file on disk must not contain the key.
            stored = Path(self.data_dir, delivery.CONFIG_NAME).read_text()
            self.assertNotIn('route-secret', stored)
            self.assertEqual('route-secret', self.fake.get_password(
                delivery.CREDENTIAL_SERVICE, self.base))
            fetched = client.get('/api/abs/config')
            self.assertTrue(fetched.json()['has_key'])
            self.assertNotIn('route-secret', fetched.text)

    def test_config_read_reports_an_unknown_key_without_hiding_settings(self):
        delivery.save_server_config(self.data_dir, self.base, 'lib_1', 'fol_1')
        keyring = UnreadableKeyring()
        client, patch_dir, _ = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=keyring), client:
            response = client.get('/api/abs/config')
            self.assertEqual(200, response.status_code, response.text)
            body = response.json()
            self.assertEqual(self.base, body['base_url'], 'a key-store failure must not hide the saved server')
            self.assertEqual('lib_1', body['library_id'])
            self.assertEqual('fol_1', body['folder_id'])
            self.assertIsNone(body['has_key'], 'an unreadable store must not report the key as missing')
            self.assertEqual('credential-store-unavailable', body['key_status'])
            self.assertNotIn('route-secret', response.text)
            self.assertNotIn('locked:', response.text, 'keyring exception text must never be returned')

    def test_config_read_names_an_insecure_key_store_and_keeps_settings(self):
        delivery.save_server_config(self.data_dir, self.base, 'lib_1', 'fol_1')
        client, patch_dir, _ = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=InsecureKeyring()), client:
            response = client.get('/api/abs/config')
            self.assertEqual(200, response.status_code, response.text)
            body = response.json()
            self.assertEqual(self.base, body['base_url'])
            self.assertEqual('lib_1', body['library_id'])
            self.assertEqual('fol_1', body['folder_id'])
            self.assertIsNone(body['has_key'])
            self.assertEqual('credential-store-insecure', body['key_status'],
                             'a refused plaintext backend is not an unavailable store')
            self.assertNotIn('route-secret', response.text)

    def test_save_config_names_an_insecure_key_store_and_keeps_the_saved_settings(self):
        client, patch_dir, _ = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=InsecureKeyring()), client:
            response = client.post('/api/abs/config', json={
                'base_url': self.base, 'library_id': 'lib_1', 'folder_id': 'fol_1'})
            self.assertEqual(200, response.status_code, response.text)
            body = response.json()
            self.assertEqual(self.base, body['base_url'])
            self.assertEqual('lib_1', body['library_id'])
            self.assertEqual('fol_1', body['folder_id'])
            self.assertEqual('credential-store-insecure', body['key_status'])
            self.assertIsNone(body['has_key'])
        saved = delivery.get_server_config(self.data_dir)
        self.assertEqual(self.base, saved['base_url'], 'the settings were saved before the key check')

    def test_save_config_with_a_key_still_refuses_an_insecure_key_store(self):
        client, patch_dir, _ = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=InsecureKeyring()), client:
            response = client.post('/api/abs/config',
                                   json={'base_url': self.base, 'api_key': 'route-secret'})
            self.assertEqual(503, response.status_code, response.text)
            self.assertIn('secure OS keyring backend', response.text,
                          'the actionable refusal is still returned when a key is offered')
            self.assertNotIn('route-secret', response.text)
        self.assertFalse(Path(self.data_dir, delivery.CONFIG_NAME).exists(),
                         'a refused key must not save the settings either')

    def test_deep_server_config_is_not_reported_as_unconfigured(self):
        path = Path(self.data_dir, delivery.CONFIG_NAME)
        client, patch_dir, patch_keyring = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            self.assertIsNone(client.get('/api/abs/config').json()['base_url'])
            valid = json.dumps({'base_url': self.base}).encode()
            before = valid[:-1] + b',"extra":' + get_deep_json_array() + b'}'
            path.write_bytes(before)
            for route in ('config', 'libraries'):
                with self.subTest(route=route):
                    response = client.get('/api/abs/' + route)
                    self.assertEqual(409, response.status_code)
                    self.assertEqual(before, path.read_bytes())
            path.write_bytes(valid)
            self.assertEqual(self.base, client.get('/api/abs/config').json()['base_url'])

    def test_config_read_still_refuses_a_corrupt_saved_url(self):
        Path(self.data_dir, delivery.CONFIG_NAME).write_text(
            json.dumps({'base_url': 'not-a-url'}), encoding='utf-8')
        client, patch_dir, patch_keyring = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            response = client.get('/api/abs/config')
            self.assertEqual(400, response.status_code, response.text)

    def test_save_config_keeps_the_saved_settings_when_the_key_store_cannot_be_read(self):
        keyring = UnreadableKeyring()
        client, patch_dir, _ = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=keyring), client:
            response = client.post('/api/abs/config', json={
                'base_url': self.base, 'library_id': 'lib_1', 'folder_id': 'fol_1'})
            self.assertEqual(200, response.status_code, response.text)
            body = response.json()
            self.assertEqual(self.base, body['base_url'])
            self.assertEqual('lib_1', body['library_id'])
            self.assertEqual('fol_1', body['folder_id'])
            self.assertIsNone(body['has_key'])
            self.assertEqual('credential-store-unavailable', body['key_status'])
            self.assertNotIn('locked:', response.text)
        saved = delivery.get_server_config(self.data_dir)
        self.assertEqual(self.base, saved['base_url'], 'the settings were saved before the key check failed')

    def test_save_config_with_a_key_still_refuses_when_the_key_store_fails(self):
        client, patch_dir, _ = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), client:
            response = client.post('/api/abs/config',
                                   json={'base_url': self.base, 'api_key': 'route-secret'})
            self.assertEqual(503, response.status_code, response.text)
            self.assertNotIn('route-secret', response.text)
            self.assertNotIn('locked:', response.text)
        self.assertFalse(Path(self.data_dir, delivery.CONFIG_NAME).exists(),
                         'a refused key must not save the settings either')

    def test_config_refuses_credential_in_url(self):
        client, patch_dir, patch_keyring = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            response = client.post('/api/abs/config',
                                   json={'base_url': 'http://user:pass@host:13378',
                                         'api_key': 'route-secret'})
            self.assertEqual(400, response.status_code)
            self.assertNotIn('route-secret', response.text)

    def test_routes_return_400_for_malformed_ipv6_control_chars_userinfo_and_bad_ports(self):
        client = TestClient(self.app, raise_server_exceptions=False)
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), \
                patch.object(delivery, '_get_keyring', return_value=self.fake), client:
            for bad_query in (
                'http://%5B',
                'http://@127.0.0.1:8000',
                'http://127.0.0.1%09:8000',
                'http://127.0.0.1%0a:8000',
                'http://127.0.0.1:0',
                'http://127.0.0.1:99999',
                'https://example.com:abc',
                'http://127.0.0.1:',
            ):
                with self.subTest(route='libraries', base_url=bad_query):
                    response = client.get(f'/api/abs/libraries?base_url={bad_query}')
                    self.assertEqual(400, response.status_code, response.text)
            for bad_url in (
                'http://[',
                'http://@127.0.0.1:8000',
                'http://127.0.0.1\t:8000',
                'http://127.0.0.1\n:8000',
                'http://127.0.0.1:8000/abs\x7f',
                'http://127.0.0.1:0',
                'http://127.0.0.1:99999',
                'https://example.com:abc',
                'http://127.0.0.1:',
                'http://[::1]:',
                'http://127.0.0.1:13378?',
            ):
                with self.subTest(route='config', base_url=bad_url):
                    response = client.post('/api/abs/config', json={'base_url': bad_url})
                    self.assertEqual(400, response.status_code, response.text)
                    self.assertFalse(Path(self.data_dir, delivery.CONFIG_NAME).exists())

            saved = client.post('/api/abs/config',
                                json={'base_url': self.base, 'api_key': 'route-secret'})
            self.assertEqual(200, saved.status_code, saved.text)
            with patch_family(get_editor_family(), '_abs_book_check', lambda token: None):
                preview_body = dict(self._preview_body(), base_url='http://[')
                preview_resp = client.post('/api/abs/preview', json=preview_body)
                self.assertEqual(400, preview_resp.status_code, preview_resp.text)
                send_body = dict(preview_body, preview_id='p1',
                                 right_to_share=True, acknowledge_unknown=False)
                send_resp = client.post('/api/abs/send', json=send_body)
                self.assertEqual(400, send_resp.status_code, send_resp.text)

    def test_routes_accept_valid_loopback_ipv6_and_https_prefix_urls(self):
        client, patch_dir, patch_keyring = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            for valid_url in (
                'http://localhost:13378',
                'http://127.0.0.1:13378',
                'http://[::1]:13378',
                'https://abs.example.com',
                'https://[2001:db8::1]:443/prefix',
            ):
                with self.subTest(base_url=valid_url):
                    response = client.post('/api/abs/config', json={'base_url': valid_url})
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual(valid_url, response.json()['base_url'])
    def test_save_config_failure_does_not_leave_orphan_api_key(self):
        client, patch_dir, patch_keyring = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            for field, message in (
                ('library_id', 'Invalid library_id.'),
                ('folder_id', 'Invalid folder_id.'),
            ):
                with self.subTest(field=field):
                    with patch.object(delivery, 'save_server_config',
                                      side_effect=delivery.DeliveryError(message, 400)):
                        response = client.post('/api/abs/config', json={
                            'base_url': self.base,
                            'api_key': 'orphan-secret',
                            'library_id': 'bad_lib',
                            'folder_id': 'bad_fol',
                        })
                    self.assertEqual(400, response.status_code, response.text)
                    self.assertIn(message, response.text)
                    self.assertNotIn('orphan-secret', response.text)
                    self.assertEqual({}, self.fake.store)
                    self.assertIsNone(self.fake.get_password(delivery.CREDENTIAL_SERVICE, self.base))
                    self.assertFalse(Path(self.data_dir, delivery.CONFIG_NAME).exists())

    def test_save_config_failure_preserves_prior_api_key_and_server_config(self):
        delivery.save_server_config(self.data_dir, self.base, 'lib_1', 'fol_1')
        self.fake.set_password(delivery.CREDENTIAL_SERVICE, self.base, 'prior-secret')
        config_file = Path(self.data_dir, delivery.CONFIG_NAME)
        before_bytes = config_file.read_bytes()
        other_base = 'http://127.0.0.1:65534'
        client, patch_dir, patch_keyring = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            for target_base in (self.base, other_base):
                with self.subTest(target_base=target_base):
                    with patch.object(delivery, 'save_server_config',
                                      side_effect=delivery.DeliveryError('Invalid library_id.', 400)):
                        response = client.post('/api/abs/config', json={
                            'base_url': target_base,
                            'api_key': 'new-secret',
                            'library_id': 'bad_lib',
                            'folder_id': 'bad_fol',
                        })
                    self.assertEqual(400, response.status_code, response.text)
                    self.assertNotIn('new-secret', response.text)
                    self.assertNotIn('prior-secret', response.text)
                    self.assertEqual('prior-secret',
                                     self.fake.get_password(delivery.CREDENTIAL_SERVICE, self.base))
                    self.assertIsNone(self.fake.get_password(delivery.CREDENTIAL_SERVICE, other_base))
                    self.assertEqual(before_bytes, config_file.read_bytes())

    def test_save_config_write_oserror_does_not_store_api_key(self):
        self.fake.set_password(delivery.CREDENTIAL_SERVICE, self.base, 'prior-secret')
        other_base = 'http://127.0.0.1:65534'
        client = TestClient(self.app, raise_server_exceptions=False)
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), \
                patch.object(delivery, '_get_keyring', return_value=self.fake), client:
            for target_base in (self.base, other_base):
                with self.subTest(target_base=target_base):
                    with patch.object(delivery, 'save_server_config',
                                      side_effect=OSError('disk full')):
                        response = client.post('/api/abs/config', json={
                            'base_url': target_base,
                            'api_key': 'orphan-secret',
                            'library_id': 'lib_2',
                            'folder_id': 'fol_2',
                        })
                    self.assertEqual(500, response.status_code)
                    self.assertEqual('prior-secret',
                                     self.fake.get_password(delivery.CREDENTIAL_SERVICE, self.base))
                    self.assertIsNone(self.fake.get_password(delivery.CREDENTIAL_SERVICE, other_base))

    def test_save_config_key_failure_restores_prior_server_config(self):
        delivery.save_server_config(self.data_dir, self.base, 'lib_1', 'fol_1')
        self.fake.set_password(delivery.CREDENTIAL_SERVICE, self.base, 'prior-secret')
        config_file = Path(self.data_dir, delivery.CONFIG_NAME)
        before_bytes = config_file.read_bytes()
        new_base = 'http://127.0.0.1:65534'

        cases = [
            ('insecure', InsecureKeyring(), None, 503),
            ('unwritable', UnwritableKeyring(), None, 503),
            ('delivery-400', self.fake, delivery.DeliveryError('Key rejected.', 400), 400),
            ('unexpected-error', self.fake, RuntimeError('unexpected failure'), 500),
        ]
        for name, keyring_obj, key_error, expected_status in cases:
            with self.subTest(case=name):
                client = TestClient(self.app, raise_server_exceptions=False)
                with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), \
                        patch.object(delivery, '_get_keyring', return_value=keyring_obj), client:
                    if key_error is None:
                        response = client.post('/api/abs/config', json={
                            'base_url': new_base,
                            'api_key': 'new-secret',
                            'library_id': 'lib_2',
                            'folder_id': 'fol_2',
                        })
                    else:
                        with patch.object(delivery, 'save_api_key', side_effect=key_error):
                            response = client.post('/api/abs/config', json={
                                'base_url': new_base,
                                'api_key': 'new-secret',
                                'library_id': 'lib_2',
                                'folder_id': 'fol_2',
                            })
                    self.assertEqual(expected_status, response.status_code, response.text)
                    self.assertNotIn('new-secret', response.text)
                    self.assertNotIn('prior-secret', response.text)
                    self.assertNotIn('locked:', response.text)
                self.assertEqual(before_bytes, config_file.read_bytes())
                self.assertEqual({'base_url': self.base, 'library_id': 'lib_1', 'folder_id': 'fol_1'},
                                 delivery.get_server_config(self.data_dir))
                self.assertEqual('prior-secret',
                                 self.fake.get_password(delivery.CREDENTIAL_SERVICE, self.base))
                self.assertIsNone(self.fake.get_password(delivery.CREDENTIAL_SERVICE, new_base))
                stray_temps = [p.name for p in Path(self.data_dir).iterdir()
                               if p.name.startswith('.publication-')]
                self.assertEqual([], stray_temps)

        # An existing empty prior config file is restored atomically as empty, not deleted.
        config_file.write_bytes(b'')
        client, patch_dir, _ = self._client()
        replace_calls = []
        real_replace = os.replace

        def spy_replace(src, dst):
            replace_calls.append((src, dst))
            return real_replace(src, dst)

        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), \
                patch.object(os, 'replace', side_effect=spy_replace), client:
            response = client.post('/api/abs/config', json={
                'base_url': new_base,
                'api_key': 'new-secret',
                'library_id': 'lib_2',
                'folder_id': 'fol_2',
            })
            self.assertEqual(503, response.status_code, response.text)
        self.assertTrue(config_file.exists())
        self.assertEqual(b'', config_file.read_bytes())
        self.assertTrue(any(
            os.path.basename(src).startswith('.publication-')
            and os.path.abspath(dst) == os.path.abspath(config_file)
            for src, dst in replace_calls
        ))

        # Rolling back a previously absent config file ignores FileNotFoundError cleanly.
        config_file.unlink()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), \
                patch.object(delivery, 'save_server_config', return_value={'base_url': new_base}), client:
            response = client.post('/api/abs/config', json={
                'base_url': new_base,
                'api_key': 'new-secret',
            })
            self.assertEqual(503, response.status_code, response.text)
            self.assertNotIn('Previous server settings could not be restored', response.text)
        self.assertFalse(config_file.exists())

    def test_save_config_key_failure_reports_failed_config_rollback_without_leaking(self):
        delivery.save_server_config(self.data_dir, self.base, 'lib_1', 'fol_1')
        new_base = 'http://127.0.0.1:65534'
        real_replace = os.replace

        def fail_rollback_replace(src, dst):
            if os.path.basename(src).startswith('.publication-'):
                raise OSError('simulated-rollback-io-detail')
            return real_replace(src, dst)

        client, patch_dir, _ = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), \
                patch.object(os, 'replace', side_effect=fail_rollback_replace), \
                self.assertLogs(editor.logger, level='WARNING') as rollback_logs, client:
            response = client.post('/api/abs/config', json={
                'base_url': new_base,
                'api_key': 'route-secret',
                'library_id': 'lib_2',
                'folder_id': 'fol_2',
            })
            self.assertEqual(503, response.status_code, response.text)
            self.assertIn('Could not store the API key', response.text)
            self.assertIn('Previous server settings could not be restored', response.text)
            self.assertNotIn('route-secret', response.text)
            self.assertNotIn('locked:', response.text)
            self.assertNotIn('simulated-rollback-io-detail', response.text)
        joined_logs = '\n'.join(rollback_logs.output)
        self.assertIn('Could not restore Audiobookshelf server config', joined_logs)
        self.assertNotIn('route-secret', joined_logs)
        self.assertNotIn('simulated-rollback-io-detail', joined_logs)
        self.assertEqual([], [p.name for p in Path(self.data_dir).iterdir()
                              if p.name.startswith('.publication-')])

        # Temp cleanup OSError during failed rollback logs a sanitized warning and still reports 503.
        real_unlink = os.unlink

        def fail_temp_unlink(path):
            if os.path.basename(str(path)).startswith('.publication-'):
                raise OSError('simulated-temp-cleanup-detail')
            return real_unlink(path)

        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), \
                patch.object(os, 'replace', side_effect=fail_rollback_replace), \
                patch.object(os, 'unlink', side_effect=fail_temp_unlink), \
                self.assertLogs(editor.logger, level='WARNING') as cleanup_logs, client:
            response = client.post('/api/abs/config', json={
                'base_url': new_base,
                'api_key': 'route-secret',
                'library_id': 'lib_2',
                'folder_id': 'fol_2',
            })
            self.assertEqual(503, response.status_code, response.text)
            self.assertIn('Previous server settings could not be restored', response.text)
        joined_cleanup = '\n'.join(cleanup_logs.output)
        self.assertIn('Could not remove temporary Audiobookshelf config rollback file', joined_cleanup)
        self.assertNotIn('simulated-temp-cleanup-detail', joined_cleanup)
        for stray in Path(self.data_dir).glob('.publication-*'):
            real_unlink(str(stray))

        # Non-OSError raised by rollback itself is not swallowed by except OSError.
        def fail_rollback_unexpected(src, dst):
            if os.path.basename(src).startswith('.publication-'):
                raise RuntimeError('rollback-unexpected-bug')
            return real_replace(src, dst)

        delivery.save_server_config(self.data_dir, self.base, 'lib_1', 'fol_1')
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), \
                patch.object(os, 'replace', side_effect=fail_rollback_unexpected):
            req = editor.AbsConfigRequest(
                base_url=new_base, api_key='route-secret', library_id='lib_2', folder_id='fol_2')
            with self.assertRaisesRegex(RuntimeError, 'rollback-unexpected-bug'):
                editor._save_abs_config_sync(req)
        self.assertEqual([], [p.name for p in Path(self.data_dir).iterdir()
                              if p.name.startswith('.publication-')])

        # DeliveryError with status 400 preserves 400 and __cause__ when rollback fails.
        original_error = delivery.DeliveryError('Key rejected.', 400)
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=self.fake), \
                patch.object(delivery, 'save_api_key', side_effect=original_error), \
                patch.object(os, 'replace', side_effect=fail_rollback_replace), \
                self.assertLogs(editor.logger, level='WARNING'):
            req = editor.AbsConfigRequest(
                base_url=new_base, api_key='route-secret', library_id='lib_2', folder_id='fol_2')
            with self.assertRaises(HTTPException) as ctx:
                editor._save_abs_config_sync(req)
        self.assertEqual(400, ctx.exception.status_code)
        self.assertIn('Key rejected.', str(ctx.exception.detail))
        self.assertIn('Previous server settings could not be restored', str(ctx.exception.detail))
        self.assertIsInstance(ctx.exception.__cause__, delivery.DeliveryError)
        self.assertIs(original_error, ctx.exception.__cause__.__cause__)

        # Absent prior config file: unlink failure warns and says new settings could not be removed.
        Path(self.data_dir, delivery.CONFIG_NAME).unlink()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), \
                patch.object(os, 'unlink',
                             side_effect=PermissionError(errno.EACCES, 'simulated-unlink-detail')), \
                self.assertLogs(editor.logger, level='WARNING') as unlink_logs, client:
            response = client.post('/api/abs/config', json={
                'base_url': new_base,
                'api_key': 'route-secret',
                'library_id': 'lib_2',
                'folder_id': 'fol_2',
            })
            self.assertEqual(503, response.status_code, response.text)
            self.assertIn('New server settings could not be removed', response.text)
            self.assertNotIn('simulated-unlink-detail', response.text)
        self.assertIn('Could not restore Audiobookshelf server config', '\n'.join(unlink_logs.output))
        self.assertNotIn('simulated-unlink-detail', '\n'.join(unlink_logs.output))

        # Non-DeliveryError from save_api_key still propagates even when rollback fails.
        delivery.save_server_config(self.data_dir, self.base, 'lib_1', 'fol_1')
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=self.fake), \
                patch.object(delivery, 'save_api_key', side_effect=RuntimeError('unexpected-key-crash')), \
                patch.object(os, 'replace', side_effect=fail_rollback_replace), \
                self.assertLogs(editor.logger, level='WARNING'):
            req = editor.AbsConfigRequest(
                base_url=new_base, api_key='route-secret', library_id='lib_2', folder_id='fol_2')
            with self.assertRaisesRegex(RuntimeError, 'unexpected-key-crash'):
                editor._save_abs_config_sync(req)

        # BaseException (not Exception) also rolls back prior settings and removes newly created file.
        class _AbortSave(BaseException):
            pass

        cfg_path = Path(self.data_dir, delivery.CONFIG_NAME)
        before_bytes = cfg_path.read_bytes()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=self.fake), \
                patch.object(delivery, 'save_api_key', side_effect=_AbortSave('abort')):
            req = editor.AbsConfigRequest(
                base_url=new_base, api_key='route-secret', library_id='lib_2', folder_id='fol_2')
            with self.assertRaises(_AbortSave):
                editor._save_abs_config_sync(req)
        self.assertEqual(before_bytes, cfg_path.read_bytes())

        cfg_path.unlink()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=self.fake), \
                patch.object(delivery, 'save_api_key', side_effect=_AbortSave('abort')):
            req = editor.AbsConfigRequest(
                base_url=new_base, api_key='route-secret', library_id='lib_2', folder_id='fol_2')
            with self.assertRaises(_AbortSave):
                editor._save_abs_config_sync(req)
        self.assertFalse(cfg_path.exists())

    def test_save_config_snapshot_and_rollback_edge_cases(self):
        cfg_path = Path(self.data_dir, delivery.CONFIG_NAME)
        new_base = 'http://127.0.0.1:65534'
        client, patch_dir, patch_keyring = self._client()

        # Symlink to an external file: refused at lstat before os.open or touching disk/keyring.
        with tempfile.TemporaryDirectory() as external_dir:
            outside = Path(external_dir, 'outside.txt')
            outside.write_bytes(b'external-content-do-not-copy')
            os.symlink(str(outside), str(cfg_path))
            real_open_guard = os.open

            def forbid_cfg_open(path, flags, *args, **kwargs):
                if os.path.abspath(str(path)) == os.path.abspath(cfg_path):
                    raise AssertionError('os.open should not run when lstat rejects non-regular file')
                return real_open_guard(path, flags, *args, **kwargs)

            with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), \
                    patch.object(os, 'open', side_effect=forbid_cfg_open), \
                    self.assertLogs(editor.logger, level='WARNING') as sym_logs, client:
                response = client.post('/api/abs/config', json={
                    'base_url': new_base, 'api_key': 'route-secret',
                })
            self.assertEqual(503, response.status_code, response.text)
            self.assertIn(
                'Save the server once without the API key to replace the settings file, then add the key.',
                response.text,
            )
            self.assertTrue(cfg_path.is_symlink())
            self.assertEqual(b'external-content-do-not-copy', outside.read_bytes())
            self.assertNotIn('external-content-do-not-copy', '\n'.join(sym_logs.output))
            # Following the recovery hint replaces the symlink, then saving with a key succeeds.
            with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
                recovered = client.post('/api/abs/config', json={'base_url': new_base})
                self.assertEqual(200, recovered.status_code, recovered.text)
                self.assertFalse(cfg_path.is_symlink())
                self.assertEqual(b'external-content-do-not-copy', outside.read_bytes())
                with_key = client.post('/api/abs/config', json={
                    'base_url': new_base, 'api_key': 'route-secret',
                })
                self.assertEqual(200, with_key.status_code, with_key.text)
                self.assertEqual('route-secret',
                                 self.fake.get_password(delivery.CREDENTIAL_SERVICE, new_base))
            self.fake.store.clear()
            cfg_path.unlink()

        # Dangling symlink: refused and preserved intact.
        os.symlink(os.path.join(self.data_dir, 'missing-target.json'), str(cfg_path))
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), \
                self.assertLogs(editor.logger, level='WARNING'), client:
            response = client.post('/api/abs/config', json={
                'base_url': new_base, 'api_key': 'route-secret',
            })
        self.assertEqual(503, response.status_code, response.text)
        self.assertTrue(os.path.lexists(cfg_path))
        self.assertTrue(cfg_path.is_symlink())
        cfg_path.unlink()

        # Directory at config_path: invalid URL still returns 400; valid URL refuses with 503.
        cfg_path.mkdir()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            bad = client.post('/api/abs/config', json={
                'base_url': 'http://example.com:13378', 'api_key': 'route-secret',
            })
            self.assertEqual(400, bad.status_code, bad.text)
            with self.assertLogs(editor.logger, level='WARNING'):
                refused = client.post('/api/abs/config', json={
                    'base_url': new_base, 'api_key': 'route-secret',
                })
            self.assertEqual(503, refused.status_code, refused.text)
        self.assertTrue(cfg_path.is_dir())
        cfg_path.rmdir()

        # FIFO (named pipe) on POSIX: invalid URL returns 400; valid URL refuses without blocking.
        if hasattr(os, 'mkfifo'):
            os.mkfifo(str(cfg_path))
            with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
                bad = client.post('/api/abs/config', json={
                    'base_url': 'http://example.com:13378', 'api_key': 'route-secret',
                })
                self.assertEqual(400, bad.status_code, bad.text)
                with self.assertLogs(editor.logger, level='WARNING'):
                    refused = client.post('/api/abs/config', json={
                        'base_url': new_base, 'api_key': 'route-secret',
                    })
                self.assertEqual(503, refused.status_code, refused.text)
            cfg_path.unlink()

        # Oversized regular file: refused before modifying disk or keyring.
        cfg_path.write_bytes(b'x' * (editor._MAX_ABS_CONFIG_BYTES + 1))
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, self.assertLogs(editor.logger, level='WARNING') as size_logs, client:
            refused = client.post('/api/abs/config', json={
                'base_url': new_base, 'api_key': 'route-secret',
            })
        self.assertEqual(503, refused.status_code, refused.text)
        self.assertIn('Could not safely back up', refused.text)
        self.assertEqual({}, self.fake.store)
        self.assertIn('Could not snapshot Audiobookshelf server config', '\n'.join(size_logs.output))

        # Growing file past limit after fstat (st_size <= limit, read exceeds limit): also refused.
        real_fstat = os.fstat
        real_open = os.open
        opened_flags = []

        def spy_open(path, flags, *args, **kwargs):
            if os.path.abspath(str(path)) == os.path.abspath(cfg_path):
                opened_flags.append(flags)
            return real_open(path, flags, *args, **kwargs)

        def small_size_fstat(fd):
            st = real_fstat(fd)
            return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
                                   st.st_uid, st.st_gid, 10, st.st_atime, st.st_mtime, st.st_ctime))

        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, patch.object(os, 'open', side_effect=spy_open), \
                patch.object(os, 'fstat', side_effect=small_size_fstat), \
                self.assertLogs(editor.logger, level='WARNING'), client:
            refused = client.post('/api/abs/config', json={
                'base_url': new_base, 'api_key': 'route-secret',
            })
        self.assertEqual(503, refused.status_code, refused.text)
        self.assertTrue(opened_flags)
        if hasattr(os, 'O_NOFOLLOW'):
            self.assertTrue(opened_flags[-1] & os.O_NOFOLLOW)
        if hasattr(os, 'O_NONBLOCK'):
            self.assertTrue(opened_flags[-1] & os.O_NONBLOCK)
        cfg_path.unlink()

        # TOCTOU: fstat reports non-regular file after lstat succeeded -> refused and fd closed.
        delivery.save_server_config(self.data_dir, self.base, 'lib_1', 'fol_1')
        closed_fds = []
        real_close = os.close

        def spy_close(fd):
            closed_fds.append(fd)
            return real_close(fd)

        def fifo_fstat(fd):
            st = real_fstat(fd)
            return os.stat_result((stat.S_IFIFO | 0o600, st.st_ino, st.st_dev, st.st_nlink,
                                   st.st_uid, st.st_gid, 0, st.st_atime, st.st_mtime, st.st_ctime))

        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, patch.object(os, 'fstat', side_effect=fifo_fstat), \
                patch.object(os, 'close', side_effect=spy_close), \
                self.assertLogs(editor.logger, level='WARNING'), client:
            refused = client.post('/api/abs/config', json={
                'base_url': new_base, 'api_key': 'route-secret',
            })
        self.assertEqual(503, refused.status_code, refused.text)
        self.assertTrue(closed_fds)

        # Unreadable regular file (PermissionError on os.open): 503 with sanitized log and cause chain.
        perm_error = PermissionError(errno.EACCES, 'simulated-snapshot-perm-detail')

        def fail_snapshot_open(path, flags, *args, **kwargs):
            if os.path.abspath(str(path)) == os.path.abspath(cfg_path):
                raise perm_error
            return real_open(path, flags, *args, **kwargs)

        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, patch.object(os, 'open', side_effect=fail_snapshot_open), \
                self.assertLogs(editor.logger, level='WARNING') as perm_logs:
            req = editor.AbsConfigRequest(base_url=new_base, api_key='route-secret')
            with self.assertRaises(HTTPException) as perm_ctx:
                editor._save_abs_config_sync(req)
        self.assertEqual(503, perm_ctx.exception.status_code)
        self.assertNotIn('simulated-snapshot-perm-detail', str(perm_ctx.exception.detail))
        self.assertNotIn('simulated-snapshot-perm-detail', '\n'.join(perm_logs.output))
        self.assertIsInstance(perm_ctx.exception.__cause__, delivery.DeliveryError)
        self.assertIs(perm_error, perm_ctx.exception.__cause__.__cause__)

        # Exact _MAX_ABS_CONFIG_BYTES boundary succeeds (not rejected by >=).
        exact_bytes = cfg_path.read_bytes()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), \
                patch_family(get_editor_family(), '_MAX_ABS_CONFIG_BYTES', len(exact_bytes)), client:
            response = client.post('/api/abs/config', json={
                'base_url': new_base, 'api_key': 'route-secret', 'library_id': 'lib_2',
            })
        self.assertEqual(503, response.status_code, response.text)
        self.assertNotIn('Could not safely back up', response.text)
        self.assertEqual(exact_bytes, cfg_path.read_bytes())

        # TOCTOU: file vanishes between os.lstat and os.open -> treated as absent and unlinked on rollback.
        real_lstat = os.lstat
        unlink_synced = []
        real_sync_dir = editor._sync_abs_config_dir

        def spy_unlink_sync(directory):
            unlink_synced.append(directory)
            return real_sync_dir(directory)

        def vanish_on_open(path, flags, *args, **kwargs):
            if os.path.abspath(str(path)) == os.path.abspath(cfg_path):
                raise FileNotFoundError(errno.ENOENT, 'vanished')
            return real_open(path, flags, *args, **kwargs)

        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), \
                patch.object(os, 'lstat', side_effect=real_lstat), \
                patch.object(os, 'open', side_effect=vanish_on_open), \
                patch_family(get_editor_family(), '_sync_abs_config_dir', side_effect=spy_unlink_sync), client:
            response = client.post('/api/abs/config', json={
                'base_url': new_base, 'api_key': 'route-secret', 'library_id': 'lib_2',
            })
        self.assertEqual(503, response.status_code, response.text)
        self.assertFalse(cfg_path.exists())
        self.assertEqual([os.path.realpath(self.data_dir)],
                         [os.path.realpath(d) for d in unlink_synced])

        # Mode preservation, restored-file fsync, and best-effort directory fsync (EINVAL ignored).
        delivery.save_server_config(self.data_dir, self.base, 'lib_1', 'fol_1')
        os.chmod(cfg_path, 0o644)
        before_mode = stat.S_IMODE(cfg_path.stat().st_mode)
        real_fsync = os.fsync
        real_save_cfg = delivery.save_server_config
        rollback_reg_fsyncs = []
        in_rollback = False

        def track_save_cfg(*args, **kwargs):
            nonlocal in_rollback
            try:
                return real_save_cfg(*args, **kwargs)
            finally:
                in_rollback = True

        def fsync_dir_einval(fd):
            st_mode = os.fstat(fd).st_mode
            if stat.S_ISDIR(st_mode):
                raise OSError(errno.EINVAL, 'Invalid argument')
            if in_rollback and stat.S_ISREG(st_mode):
                rollback_reg_fsyncs.append(fd)
            return real_fsync(fd)

        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), \
                patch.object(delivery, 'save_server_config', side_effect=track_save_cfg), \
                patch.object(os, 'fsync', side_effect=fsync_dir_einval), client:
            response = client.post('/api/abs/config', json={
                'base_url': new_base, 'api_key': 'route-secret', 'library_id': 'lib_2',
            })
        self.assertEqual(503, response.status_code, response.text)
        self.assertNotIn('could not be restored', response.text)
        self.assertGreaterEqual(len(rollback_reg_fsyncs), 1)
        self.assertEqual(before_mode, stat.S_IMODE(cfg_path.stat().st_mode))
        self.assertEqual('lib_1', delivery.get_server_config(self.data_dir).get('library_id'))

        # Empty DATA_DIR rollback resolves parent directory cleanly instead of failing sync('').
        old_cwd = os.getcwd()
        os.chdir(self.data_dir)
        synced_dirs = []
        real_sync = editor._sync_abs_config_dir

        def spy_sync(directory):
            synced_dirs.append(directory)
            return real_sync(directory)

        try:
            with patch_family(get_editor_family(), 'DATA_DIR', ''), \
                    patch_family(get_editor_family(), '_sync_abs_config_dir', side_effect=spy_sync), \
                    patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), client:
                response = client.post('/api/abs/config', json={
                    'base_url': new_base, 'api_key': 'route-secret', 'library_id': 'lib_2',
                })
            self.assertEqual(503, response.status_code, response.text)
            self.assertNotIn('could not be restored', response.text)
            self.assertEqual('lib_1', delivery.get_server_config(self.data_dir).get('library_id'))
            self.assertEqual([os.path.realpath(self.data_dir)],
                             [os.path.realpath(d) for d in synced_dirs])
            self.assertTrue(all(d != '' for d in synced_dirs))
        finally:
            os.chdir(old_cwd)

    def test_failed_key_save_keeps_cancel_and_the_live_preview(self):
        delivery.save_server_config(self.data_dir, self.base, 'lib_1', 'fol_1')
        for rollback_fails in (False, True):
            with self.subTest(rollback_fails=rollback_fails):
                running, finished = threading.Event(), threading.Event()
                now = time.time()
                state = {
                    '_previews': {
                        'shown': {'preview_id': 'shown', 'created_at': now},
                        'uploading': {'preview_id': 'uploading', 'created_at': now},
                    },
                    '_cancel_events': {'uploading': running, 'ended': finished},
                    '_upload_progress': {'uploading': {'sent': 1, 'total': 9}},
                }

                def replace(src, dst, rollback_fails=rollback_fails, real_replace=os.replace):
                    if rollback_fails and os.path.basename(src).startswith('.publication-'):
                        raise OSError('rollback failed')
                    return real_replace(src, dst)

                client, patch_dir, _ = self._client()
                with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), \
                        patch.object(os, 'replace', side_effect=replace), \
                        patch.multiple(delivery, **state), client:
                    response = client.post('/api/abs/config', json={
                        'base_url': self.base, 'api_key': 'route-secret'})
                    self.assertEqual(503, response.status_code, response.text)
                    self.assertEqual(not rollback_fails, delivery.get_preview('shown') is not None)
                    self.assertIsNone(delivery.get_preview('uploading'))
                    cancelled = client.post('/api/abs/cancel', json={'preview_id': 'uploading'})
                    self.assertTrue(cancelled.json()['cancelling'])
                    self.assertTrue(running.is_set())
                    self.assertFalse(delivery.cancel_preview_upload('ended'))

    def test_config_rollback_retries_a_windows_sharing_violation(self):
        delivery.save_server_config(self.data_dir, self.base, 'lib_1', 'fol_1')
        config_file = Path(self.data_dir, delivery.CONFIG_NAME)
        before = config_file.read_bytes()
        real_replace = os.replace

        for winerror in (32, 5):
            with self.subTest(winerror=winerror):
                blocked = []
                sleeps = []

                def replace(src, dst, blocked=blocked, winerror=winerror):
                    if os.path.basename(src).startswith('.publication-') and len(blocked) < 2:
                        blocked.append(src)
                        error = PermissionError(errno.EACCES, 'in use')
                        error.winerror = winerror
                        raise error
                    return real_replace(src, dst)

                client, patch_dir, _ = self._client()
                with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), \
                        patch.object(os, 'replace', side_effect=replace), \
                        patch.object(editor.time, 'sleep', side_effect=sleeps.append), client:
                    response = client.post('/api/abs/config', json={
                        'base_url': 'http://127.0.0.1:65534', 'api_key': 'route-secret'})
                self.assertEqual(503, response.status_code, response.text)
                self.assertNotIn('could not be restored', response.text)
                self.assertEqual(2, len(blocked))
                self.assertEqual([0.05, 0.1], sleeps)
                self.assertEqual(before, config_file.read_bytes())

        # Exhausting all 5 attempts sleeps 4 times with exponential backoff and reports failure.
        exhausted_attempts = []
        exhausted_sleeps = []

        def always_locked(src, dst):
            if os.path.basename(src).startswith('.publication-'):
                exhausted_attempts.append(src)
                error = PermissionError(errno.EACCES, 'still locked')
                error.winerror = 32
                raise error
            return real_replace(src, dst)

        client, patch_dir, _ = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), \
                patch.object(os, 'replace', side_effect=always_locked), \
                patch.object(editor.time, 'sleep', side_effect=exhausted_sleeps.append), \
                self.assertLogs(editor.logger, level='WARNING'), client:
            response = client.post('/api/abs/config', json={
                'base_url': 'http://127.0.0.1:65534', 'api_key': 'route-secret'})
        self.assertEqual(503, response.status_code, response.text)
        self.assertIn('Previous server settings could not be restored', response.text)
        self.assertEqual(5, len(exhausted_attempts))
        self.assertEqual([0.05, 0.1, 0.2, 0.4], exhausted_sleeps)

        # Non-5/32 OSError raises immediately without sleeping.
        other_attempts = []
        other_sleeps = []

        def other_error(src, dst):
            if os.path.basename(src).startswith('.publication-'):
                other_attempts.append(src)
                error = OSError(errno.EEXIST, 'other')
                error.winerror = 183
                raise error
            return real_replace(src, dst)

        delivery.save_server_config(self.data_dir, self.base, 'lib_1', 'fol_1')
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), \
                patch.object(os, 'replace', side_effect=other_error), \
                patch.object(editor.time, 'sleep', side_effect=other_sleeps.append), \
                self.assertLogs(editor.logger, level='WARNING'), client:
            response = client.post('/api/abs/config', json={
                'base_url': 'http://127.0.0.1:65534', 'api_key': 'route-secret'})
        self.assertEqual(503, response.status_code, response.text)
        self.assertIn('Previous server settings could not be restored', response.text)
        self.assertEqual(1, len(other_attempts))
        self.assertEqual([], other_sleeps)

    def test_save_config_valid_variants_keep_existing_behavior(self):
        client, patch_dir, patch_keyring = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            # Save with trailing slash and padded key: canonical URL stored in config and keyring.
            with patch.object(delivery, 'save_api_key', wraps=delivery.save_api_key) as save_key_spy:
                saved = client.post('/api/abs/config', json={
                    'base_url': self.base + '/',
                    'api_key': '  route-secret  ',
                    'library_id': 'lib_1',
                    'folder_id': 'fol_1',
                })
            save_key_spy.assert_called_once_with(self.base, '  route-secret  ')
            self.assertEqual(200, saved.status_code, saved.text)
            body = saved.json()
            self.assertEqual(self.base, body['base_url'])
            self.assertTrue(body['has_key'])
            self.assertEqual('OS credential store', body['key_store'])
            self.assertEqual('lib_1', body['library_id'])
            self.assertEqual('fol_1', body['folder_id'])
            self.assertEqual('route-secret',
                             self.fake.get_password(delivery.CREDENTIAL_SERVICE, self.base))

            # Updating without an api_key (None, empty, or whitespace) keeps the stored key.
            for omitted_key in (None, '', '   ', '\t\n '):
                with self.subTest(omitted_key=repr(omitted_key)):
                    updated = client.post('/api/abs/config', json={
                        'base_url': self.base,
                        'api_key': omitted_key,
                        'library_id': 'lib_2',
                        'folder_id': None,
                    })
                    self.assertEqual(200, updated.status_code, updated.text)
                    ubody = updated.json()
                    self.assertEqual(self.base, ubody['base_url'])
                    self.assertTrue(ubody['has_key'])
                    self.assertIsNone(ubody['key_store'])
                    self.assertEqual('lib_2', ubody['library_id'])
                    self.assertIsNone(ubody['folder_id'])
                    self.assertEqual('route-secret',
                                     self.fake.get_password(delivery.CREDENTIAL_SERVICE, self.base))

            # Invalid URLs with a key fail with 400 and leave prior config and key intact.
            before_bytes = Path(self.data_dir, delivery.CONFIG_NAME).read_bytes()
            for bad_url in ('', '   ', 'http://example.com:13378'):
                with self.subTest(bad_url=repr(bad_url)):
                    rejected = client.post('/api/abs/config', json={
                        'base_url': bad_url,
                        'api_key': 'new-secret',
                        'library_id': 'lib_3',
                        'folder_id': 'fol_3',
                    })
                    self.assertEqual(400, rejected.status_code, rejected.text)
                    self.assertNotIn('new-secret', rejected.text)
                    self.assertEqual('route-secret',
                                     self.fake.get_password(delivery.CREDENTIAL_SERVICE, self.base))
                    self.assertEqual(before_bytes, Path(self.data_dir, delivery.CONFIG_NAME).read_bytes())

        # Write-only keyring: save_api_key succeeds, read-back fails with 503 -> 200 with key_store.
        write_only = UnreadableKeyring()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), \
                patch.object(delivery, '_get_keyring', return_value=write_only), client:
            saved_wo = client.post('/api/abs/config', json={
                'base_url': self.base,
                'api_key': 'write-only-secret',
                'library_id': 'lib_1',
                'folder_id': 'fol_1',
            })
            self.assertEqual(200, saved_wo.status_code, saved_wo.text)
            wo_body = saved_wo.json()
            self.assertEqual('OS credential store', wo_body['key_store'])
            self.assertIsNone(wo_body['has_key'])
            self.assertEqual('credential-store-unavailable', wo_body['key_status'])
            self.assertEqual('write-only-secret',
                             write_only.store[(delivery.CREDENTIAL_SERVICE, self.base)])

    def test_save_config_concurrent_failed_key_rollback_does_not_clobber_other_save(self):
        delivery.save_server_config(self.data_dir, self.base, 'lib_0', 'fol_0')
        in_key_save = threading.Event()
        release_key_save = threading.Event()
        thread_b_started = threading.Event()
        thread_b_entered_config = threading.Event()
        real_save_server_config = delivery.save_server_config
        results = {}

        def gated_save_server_config(data_dir, base_url, library_id=None, folder_id=None):
            if library_id == 'lib_winner':
                thread_b_entered_config.set()
            return real_save_server_config(data_dir, base_url, library_id, folder_id)

        def blocking_failed_save_api_key(server_url, token):
            in_key_save.set()
            release_key_save.wait(5)
            raise delivery.DeliveryError('Keyring locked.', 503)

        def run_a():
            try:
                editor._save_abs_config_sync(editor.AbsConfigRequest(
                    base_url=self.base, api_key='bad-secret',
                    library_id='lib_fail', folder_id='fol_fail'))
            except HTTPException as exc:
                results['a_status'] = exc.status_code

        def run_b():
            thread_b_started.set()
            results['b_response'] = editor._save_abs_config_sync(editor.AbsConfigRequest(
                base_url=self.base, api_key=None,
                library_id='lib_winner', folder_id='fol_winner'))

        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), \
                patch.object(delivery, '_get_keyring', return_value=self.fake), \
                patch.object(delivery, 'save_server_config', side_effect=gated_save_server_config), \
                patch.object(delivery, 'save_api_key', side_effect=blocking_failed_save_api_key):
            thread_a = threading.Thread(target=run_a)
            thread_b = threading.Thread(target=run_b)
            thread_a.start()
            try:
                self.assertTrue(in_key_save.wait(5), 'Thread A never reached save_api_key')
                thread_b.start()
                self.assertTrue(thread_b_started.wait(5), 'Thread B never started')
                self.assertFalse(
                    thread_b_entered_config.wait(0.15),
                    'Concurrent save entered save_server_config before rollback finished')
            finally:
                release_key_save.set()
                thread_a.join(timeout=5)
                if thread_b.is_alive():
                    thread_b.join(timeout=5)
        self.assertEqual(503, results.get('a_status'))
        self.assertEqual('lib_winner', results.get('b_response', {}).get('library_id'))
        saved = delivery.get_server_config(self.data_dir)
        self.assertEqual('lib_winner', saved.get('library_id'))
        self.assertEqual('fol_winner', saved.get('folder_id'))

    def test_libraries_listing_uses_stored_key(self):
        client, patch_dir, patch_keyring = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            client.post('/api/abs/config',
                        json={'base_url': self.base, 'api_key': 'route-secret'})
            response = client.get('/api/abs/libraries')
            self.assertEqual(200, response.status_code)
            self.assertEqual('lib_1', response.json()['libraries'][0]['id'])
            # The key travelled in the Authorization header only.
            method, path, header = self.server.requests_seen[-1]
            self.assertEqual('Bearer route-secret', header)
            self.assertNotIn('route-secret', path)

    def test_full_preview_send_deliveries_flow(self):
        client, patch_dir, patch_keyring = self._client()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        patches = self._flow_patches()
        for item in patches:
            stack.enter_context(item)
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            saved = client.post('/api/abs/config',
                                json={'base_url': self.base, 'api_key': 'route-secret'})
            self.assertEqual(200, saved.status_code)
            preview = client.post('/api/abs/preview', json=self._preview_body())
            self.assertEqual(200, preview.status_code, preview.text)
            body = preview.json()
            self.assertEqual(self.base, body['base_url'])
            self.assertEqual(self.sha256, body['sha256'])
            self.assertEqual(len(self.payload), body['output_bytes'])
            self.assertNotIn('route-secret', preview.text)
            send_body = dict(self._preview_body())
            send_body.update({'preview_id': body['preview_id'], 'right_to_share': True,
                              'acknowledge_unknown': False})
            sent = client.post('/api/abs/send', json=send_body)
            self.assertEqual(200, sent.status_code, sent.text)
            entry = sent.json()
            self.assertEqual('unknown', entry['status'])
            self.assertTrue(entry.get('verification_pending'))
            self.assertIsInstance(entry.get('upload_accepted_at'), float)
            self.assertEqual(self.base, entry['server'])
            # Full bytes reached the server (payload is 200 KiB, above 64 KiB).
            self.assertTrue(any(self.payload in blob for blob in self.server.received_uploads))
            parsed = self.server.parsed_uploads[-1]
            self.assertIsNotNone(parsed, 'real parser must recover the file part')
            self.assertEqual(self.payload, parsed['file'])
            self.assertEqual(self.sha256, parsed['file_sha256'])
            self.assertEqual(b'Route Book', parsed['fields'][b'title'])
            deliveries = client.get('/api/abs/deliveries',
                                    params={'expected_book_token': self.book_token})
            self.assertEqual(200, deliveries.status_code)
            records = deliveries.json()['deliveries']
            self.assertEqual(1, len(records))
            self.assertEqual('unknown', records[0]['status'])
            self.assertTrue(records[0].get('verification_pending'))
            progress = client.get('/api/abs/progress',
                                  params={'preview_id': body['preview_id']})
            self.assertEqual(200, progress.status_code)
            self.assertIn('progress', progress.json())

    def test_preview_rejects_server_mismatch(self):
        client, patch_dir, patch_keyring = self._client()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        patches = self._flow_patches()
        for item in patches:
            stack.enter_context(item)
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            client.post('/api/abs/config', json={'base_url': self.base, 'api_key': 'route-secret'})
            wrong = dict(self._preview_body())
            wrong['base_url'] = 'http://127.0.0.1:65534'
            response = client.post('/api/abs/preview', json=wrong)
            self.assertEqual(409, response.status_code)

    def test_preview_rejects_unknown_library_before_upload(self):
        client, patch_dir, patch_keyring = self._client()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        patches = self._flow_patches()
        for item in patches:
            stack.enter_context(item)
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            client.post('/api/abs/config', json={'base_url': self.base, 'api_key': 'route-secret'})
            body = dict(self._preview_body())
            body['library_id'] = 'lib_missing'
            response = client.post('/api/abs/preview', json=body)
            self.assertEqual(400, response.status_code)
            uploads = [path for _m, path, _h in self.server.requests_seen
                       if path.split('?', 1)[0] == '/api/upload']
            self.assertEqual([], uploads)

    def test_send_requires_right_to_share(self):
        client, patch_dir, patch_keyring = self._client()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        patches = self._flow_patches()
        for item in patches:
            stack.enter_context(item)
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            client.post('/api/abs/config', json={'base_url': self.base, 'api_key': 'route-secret'})
            preview = client.post('/api/abs/preview', json=self._preview_body())
            body = dict(self._preview_body())
            body.update({'preview_id': preview.json()['preview_id'], 'right_to_share': False})
            response = client.post('/api/abs/send', json=body)
            self.assertEqual(400, response.status_code)

    def test_send_unknown_stays_unknown_after_reconcile(self):
        self.server.mode = 'server-error'
        client, patch_dir, patch_keyring = self._client()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        patches = self._flow_patches()
        for item in patches:
            stack.enter_context(item)
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            client.post('/api/abs/config', json={'base_url': self.base, 'api_key': 'route-secret'})
            preview = client.post('/api/abs/preview', json=self._preview_body())
            body = dict(self._preview_body())
            body.update({'preview_id': preview.json()['preview_id'], 'right_to_share': True})
            sent = client.post('/api/abs/send', json=body)
            self.assertEqual(200, sent.status_code, sent.text)
            entry = sent.json()
            self.assertEqual('unknown', entry['status'])
            self.server.items = [{'id': 'li_9', 'folderId': 'fol_1',
                                 'media': {'size': len(self.payload),
                                           'metadata': {'title': 'Route Book'}}}]
            reconciled = client.post('/api/abs/reconcile', json={'delivery_id': entry['id']})
            self.assertEqual(200, reconciled.status_code, reconciled.text)
            updated = reconciled.json()
            self.assertEqual('unknown', updated['status'])
            self.assertIn('REMAINS unknown', updated['reconciliation'])

    def test_discard_requires_confirmation_and_releases_unknown(self):
        self.server.mode = 'server-error'
        client, patch_dir, patch_keyring = self._client()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        patches = self._flow_patches()
        for item in patches:
            stack.enter_context(item)
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            client.post('/api/abs/config', json={'base_url': self.base, 'api_key': 'route-secret'})
            preview = client.post('/api/abs/preview', json=self._preview_body())
            body = dict(self._preview_body())
            body.update({'preview_id': preview.json()['preview_id'], 'right_to_share': True})
            sent = client.post('/api/abs/send', json=body)
            self.assertEqual(200, sent.status_code, sent.text)
            entry = sent.json()
            self.assertEqual('unknown', entry['status'])

            for refusal in ({'delivery_id': entry['id']},
                            {'delivery_id': entry['id'], 'confirm': False}):
                response = client.post('/api/abs/discard', json=refusal)
                self.assertEqual(400, response.status_code, response.text)
            deliveries = client.get('/api/abs/deliveries',
                                    params={'expected_book_token': self.book_token})
            self.assertEqual('unknown', deliveries.json()['deliveries'][0]['status'])

            discarded = client.post('/api/abs/discard',
                                    json={'delivery_id': entry['id'], 'confirm': True})
            self.assertEqual(200, discarded.status_code, discarded.text)
            updated = discarded.json()
            self.assertEqual('failed', updated['status'])
            self.assertNotIn('discarded_from_status', updated)
            self.assertIn('discarded_at', updated)
            deliveries = client.get('/api/abs/deliveries',
                                    params={'expected_book_token': self.book_token})
            self.assertEqual('failed', deliveries.json()['deliveries'][0]['status'])

            # A new preview+send is allowed after the discard.
            self.server.mode = 'ok'
            fresh = client.post('/api/abs/preview', json=self._preview_body())
            self.assertEqual(200, fresh.status_code, fresh.text)
            body = dict(self._preview_body())
            body.update({'preview_id': fresh.json()['preview_id'], 'right_to_share': True})
            resent = client.post('/api/abs/send', json=body)
            self.assertEqual(200, resent.status_code, resent.text)
            self.assertNotEqual(entry['id'], resent.json()['id'])

    def test_discard_refuses_missing_and_non_unknown_records(self):
        client, patch_dir, patch_keyring = self._client()
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            missing = client.post('/api/abs/discard',
                                  json={'delivery_id': 'no-such-entry', 'confirm': True})
            self.assertEqual(404, missing.status_code, missing.text)
            delivery.get_ledger(self.data_dir)
            delivery.save_ledger_entry(self.data_dir, {
                'id': 'sent-entry', 'status': 'sent', 'created_at': 1,
                'book_token': self.book_token, 'sha256': self.sha256,
                'library_id': 'lib_1', 'folder_id': 'fol_1',
                'output_bytes': len(self.payload)})
            refused = client.post('/api/abs/discard',
                                  json={'delivery_id': 'sent-entry', 'confirm': True})
            self.assertEqual(409, refused.status_code, refused.text)
            persisted = {item['id']: item for item in delivery.get_ledger(self.data_dir)}
            self.assertEqual('sent', persisted['sent-entry']['status'])

    def test_cancel_without_active_upload_is_safe(self):
        client, patch_dir, patch_keyring = self._client()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        patches = self._flow_patches()
        for item in patches:
            stack.enter_context(item)
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            response = client.post('/api/abs/cancel', json={'preview_id': 'no-such-preview'})
            self.assertEqual(200, response.status_code)
            self.assertFalse(response.json()['cancelling'])

    def test_unexpected_fields_rejected(self):
        client, patch_dir, patch_keyring = self._client()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        patches = self._flow_patches()
        for item in patches:
            stack.enter_context(item)
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            client.post('/api/abs/config', json={'base_url': self.base, 'api_key': 'route-secret'})
            body = dict(self._preview_body())
            body['unexpected_field'] = 'boom'
            response = client.post('/api/abs/preview', json=body)
            self.assertEqual(422, response.status_code)

    def test_config_rejects_nonstring_api_key_without_echo(self):
        client, patch_dir, patch_keyring = self._client()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        patches = self._flow_patches()
        for item in patches:
            stack.enter_context(item)
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            for malicious in ({'token': 'supersecretvalue'}, ['secret', 'abc'], 12345):
                response = client.post('/api/abs/config',
                                       json={'base_url': self.base, 'api_key': malicious})
                self.assertEqual(400, response.status_code, response.text)
                self.assertNotIn('supersecretvalue', response.text)
                self.assertNotIn('secret', response.text)
                self.assertIn('must be a string', response.text)

    def test_full_preview_send_uses_real_parsed_file(self):
        client, patch_dir, patch_keyring = self._client()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        patches = self._flow_patches()
        for item in patches:
            stack.enter_context(item)
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            client.post('/api/abs/config', json={'base_url': self.base, 'api_key': 'route-secret'})
            preview = client.post('/api/abs/preview', json=self._preview_body())
            self.assertEqual(200, preview.status_code, preview.text)
            body = dict(self._preview_body())
            body.update({'preview_id': preview.json()['preview_id'], 'right_to_share': True})
            sent = client.post('/api/abs/send', json=body)
            self.assertEqual(200, sent.status_code, sent.text)
            self.assertEqual('unknown', sent.json()['status'])
            self.assertTrue(sent.json().get('verification_pending'))
            parsed = self.server.parsed_uploads[-1]
            self.assertIsNotNone(parsed)
            self.assertEqual(self.payload, parsed['file'])
            self.assertEqual(self.sha256, parsed['file_sha256'])
            self.assertEqual(len(self.payload), len(parsed['file']))
            self.assertEqual(b'Route Book', parsed['fields'][b'title'])
            self.assertEqual(b'lib_1', parsed['fields'][b'library'])
            self.assertEqual(b'fol_1', parsed['fields'][b'folder'])

    def test_reconcile_promotes_on_exact_bytes_via_api(self):
        self.server.mode = 'server-error'
        client, patch_dir, patch_keyring = self._client()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        patches = self._flow_patches()
        for item in patches:
            stack.enter_context(item)
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            client.post('/api/abs/config', json={'base_url': self.base, 'api_key': 'route-secret'})
            preview = client.post('/api/abs/preview', json=self._preview_body())
            body = dict(self._preview_body())
            body.update({'preview_id': preview.json()['preview_id'], 'right_to_share': True})
            sent = client.post('/api/abs/send', json=body)
            self.assertEqual(200, sent.status_code, sent.text)
            entry = sent.json()
            self.assertEqual('unknown', entry['status'])
            self.server.mode = 'ok'
            self.server.items = [{'id': 'li_route', 'libraryId': 'lib_1', 'folderId': 'fol_1',
                                  'media': {'size': len(self.payload),
                                            'metadata': {'title': 'Route Book'}}}]
            self.server.item_details = {'li_route': {
                'id': 'li_route', 'libraryId': 'lib_1', 'folderId': 'fol_1',
                'mediaType': 'book',
                'media': {'metadata': {'title': 'Route Book'},
                          'audioFiles': [{'ino': 'ino_route',
                                          'metadata': {'size': len(self.payload)}}]},
                'libraryFiles': [{'ino': 'ino_route',
                                  'metadata': {'filename': 'cloned_audiobook.mp3',
                                               'size': len(self.payload)}}]}}
            self.server.file_blobs = {('li_route', 'ino_route'): self.payload}
            reconciled = client.post('/api/abs/reconcile', json={'delivery_id': entry['id']})
            self.assertEqual(200, reconciled.status_code, reconciled.text)
            updated = reconciled.json()
            self.assertEqual('sent', updated['status'])
            self.assertEqual(self.sha256, updated['reconciled_sha256'])
            self.assertEqual('li_route', updated['reconciled_item_id'])
            deliveries = client.get('/api/abs/deliveries',
                                    params={'expected_book_token': self.book_token})
            self.assertEqual('sent', deliveries.json()['deliveries'][0]['status'])

    def test_accepted_upload_verify_flow_via_routes(self):
        # N6 route flow: HTTP 200 with nothing persisted must never read
        # as sent; only an explicit verify with exact server bytes promotes.
        self.server.mode = 'accepted-no-persist'
        client, patch_dir, patch_keyring = self._client()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        patches = self._flow_patches()
        for item in patches:
            stack.enter_context(item)
        with patch_family(get_editor_family(), 'DATA_DIR', self.data_dir), patch_keyring, client:
            client.post('/api/abs/config', json={'base_url': self.base, 'api_key': 'route-secret'})
            preview = client.post('/api/abs/preview', json=self._preview_body())
            self.assertEqual(200, preview.status_code, preview.text)
            body = dict(self._preview_body())
            body.update({'preview_id': preview.json()['preview_id'], 'right_to_share': True})
            before = Path(self.export_path).read_bytes()
            sent = client.post('/api/abs/send', json=body)
            self.assertEqual(200, sent.status_code, sent.text)
            entry = sent.json()
            self.assertEqual('unknown', entry['status'])
            self.assertTrue(entry.get('verification_pending'))
            self.assertIsInstance(entry.get('upload_accepted_at'), float)
            parsed = self.server.parsed_uploads[-1]
            self.assertIsNotNone(parsed)
            self.assertEqual(self.payload, parsed['file'])
            # Verify with no candidate: still unknown, never sent.
            self.server.mode = 'ok'
            self.server.items = []
            first = client.post('/api/abs/reconcile', json={'delivery_id': entry['id']})
            self.assertEqual(200, first.status_code, first.text)
            self.assertEqual('unknown', first.json()['status'])
            self.assertIn('cannot prove', first.json()['reconciliation'])
            # Verify with the exact persisted file: only now sent, with proof.
            self.server.items = [{'id': 'li_route', 'libraryId': 'lib_1', 'folderId': 'fol_1',
                                  'media': {'size': len(self.payload),
                                            'metadata': {'title': 'Route Book'}}}]
            self.server.item_details = {'li_route': {
                'id': 'li_route', 'libraryId': 'lib_1', 'folderId': 'fol_1',
                'mediaType': 'book',
                'media': {'metadata': {'title': 'Route Book'},
                          'audioFiles': [{'ino': 'ino_route',
                                          'metadata': {'size': len(self.payload)}}]},
                'libraryFiles': [{'ino': 'ino_route',
                                  'metadata': {'filename': 'cloned_audiobook.mp3',
                                               'size': len(self.payload)}}]}}
            self.server.file_blobs = {('li_route', 'ino_route'): self.payload}
            second = client.post('/api/abs/reconcile', json={'delivery_id': entry['id']})
            self.assertEqual(200, second.status_code, second.text)
            updated = second.json()
            self.assertEqual('sent', updated['status'])
            self.assertFalse(updated.get('verification_pending'))
            self.assertEqual(self.sha256, updated['reconciled_sha256'])
            self.assertEqual(before, Path(self.export_path).read_bytes())
            deliveries = client.get('/api/abs/deliveries',
                                    params={'expected_book_token': self.book_token})
            self.assertEqual('sent', deliveries.json()['deliveries'][0]['status'])


class AbsConfigAsyncRouteTests(unittest.IsolatedAsyncioTestCase):
    """The credential-store read must not run on the event loop (#2313)."""

    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.data_dir = self.directory.name
        self.base = 'http://127.0.0.1:13378'
        delivery.save_server_config(self.data_dir, self.base, 'lib_1', 'fol_1')
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch_family(get_editor_family(), 'DATA_DIR', self.data_dir))
        application = FastAPI()
        application.include_router(editor.router)

        @application.get('/fixture-ping')
        async def ping():
            return {'ready': True}

        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=application), base_url='http://fixture')
        self.addAsyncCleanup(self.client.aclose)

    async def test_config_read_answers_other_requests_while_the_store_is_blocked(self):
        entered, release, threads = threading.Event(), threading.Event(), []
        timer = threading.Timer(5, release.set)
        timer.start()

        def read(server_url):
            threads.append(threading.get_ident())
            entered.set()
            release.wait(10)
            return 'synthetic-key'

        request = asyncio.create_task(self.client.get('/api/abs/config'))
        try:
            with patch.object(delivery, 'get_api_key', side_effect=read):
                self.assertTrue(await asyncio.to_thread(entered.wait, 2),
                                'the credential-store read never started')
                # A generous ceiling: the release timer (5 s) still fires long
                # before it, so an inline read fails the done() assertion below
                # rather than this timeout on a loaded runner.
                response = await asyncio.wait_for(self.client.get('/fixture-ping'), 10)
                self.assertEqual({'ready': True}, response.json())
                self.assertFalse(request.done(),
                                 'the credential-store read blocked other requests until it finished')
                self.assertTrue(threads)
                self.assertNotEqual(threading.get_ident(), threads[0],
                                    'the credential-store read ran on the event-loop thread')
        finally:
            release.set()
            timer.cancel()
            timer.join()
            result = await asyncio.wait_for(request, 3)
        self.assertEqual(200, result.status_code, result.text)
        body = result.json()
        self.assertEqual(self.base, body['base_url'])
        self.assertTrue(body['has_key'])


class AbsConfigPropertyTests(unittest.TestCase):
    """Property: any refused POST /api/abs/config leaves prior state intact (#4083)."""

    @given(
        prior_bytes=st.one_of(st.none(), st.binary(max_size=128)),
        prior_mode=st.sampled_from((0o600, 0o644)),
        prior_key=st.one_of(
            st.none(),
            st.text(alphabet='abcdefgh0123456789-_', min_size=1, max_size=24).map(lambda s: f'prior-{s}'),
        ),
        has_preview=st.booleans(),
        has_running_upload=st.booleans(),
        has_ended_upload=st.booleans(),
        failure_kind=st.sampled_from(('config_delivery', 'config_oserror', 'key_503', 'key_400', 'key_abort')),
        new_key=st.text(alphabet='xyzXYZ0123456789-_', min_size=1, max_size=24).map(lambda s: f'newtok-{s}'),
        new_lib=st.one_of(st.none(), st.text(alphabet='lib_0123', min_size=1, max_size=12)),
        new_fol=st.one_of(st.none(), st.text(alphabet='fol_0123', min_size=1, max_size=12)),
    )
    def test_refused_save_leaves_config_mode_key_preview_and_cancel_intact(
        self,
        prior_bytes,
        prior_mode,
        prior_key,
        has_preview,
        has_running_upload,
        has_ended_upload,
        failure_kind,
        new_key,
        new_lib,
        new_fol,
    ):
        class _PropertyAbort(BaseException):
            pass

        base_url = 'http://127.0.0.1:13378'
        other_url = 'http://127.0.0.1:13379'
        with tempfile.TemporaryDirectory() as data_dir:
            cfg_path = Path(data_dir, delivery.CONFIG_NAME)
            expected_mode = None
            if prior_bytes is not None:
                cfg_path.write_bytes(prior_bytes)
                os.chmod(cfg_path, prior_mode)
                expected_mode = stat.S_IMODE(cfg_path.stat().st_mode)

            fake_keyring = UnwritableKeyring() if failure_kind == 'key_503' else FakeKeyring()
            if prior_key is not None:
                fake_keyring.store[(delivery.CREDENTIAL_SERVICE, base_url)] = prior_key
            before_store = dict(fake_keyring.store)

            now = time.time()
            previews = {}
            cancel_events = {}
            upload_progress = {}
            preview_obj = {'preview_id': 'pv_shown', 'created_at': now}
            running_event = threading.Event()
            ended_event = threading.Event()
            if has_preview:
                previews['pv_shown'] = preview_obj
            if has_running_upload:
                cancel_events['pv_running'] = running_event
                upload_progress['pv_running'] = {'sent': 1, 'total': 9}
            if has_ended_upload:
                cancel_events['pv_ended'] = ended_event

            req = editor.AbsConfigRequest(
                base_url=other_url,
                api_key=new_key,
                library_id=new_lib,
                folder_id=new_fol,
            )

            patches = [
                patch_family(get_editor_family(), 'DATA_DIR', data_dir),
                patch.object(delivery, '_get_keyring', return_value=fake_keyring),
                patch.multiple(
                    delivery,
                    _previews=previews,
                    _cancel_events=cancel_events,
                    _upload_progress=upload_progress,
                ),
            ]
            if failure_kind == 'config_delivery':
                patches.append(patch.object(
                    delivery, 'save_server_config',
                    side_effect=delivery.DeliveryError('Invalid library_id.', 400),
                ))
            elif failure_kind == 'config_oserror':
                patches.append(patch.object(
                    delivery, 'save_server_config',
                    side_effect=OSError('disk full'),
                ))
            elif failure_kind == 'key_400':
                patches.append(patch.object(
                    delivery, 'save_api_key',
                    side_effect=delivery.DeliveryError('Key rejected.', 400),
                ))
            elif failure_kind == 'key_abort':
                patches.append(patch.object(
                    delivery, 'save_api_key',
                    side_effect=_PropertyAbort('abort'),
                ))

            stack = contextlib.ExitStack()
            for item in patches:
                stack.enter_context(item)
            try:
                if failure_kind == 'config_oserror':
                    with self.assertRaises(OSError):
                        editor._save_abs_config_sync(req)
                elif failure_kind == 'key_abort':
                    with self.assertRaises(_PropertyAbort):
                        editor._save_abs_config_sync(req)
                else:
                    with self.assertRaises(HTTPException) as ctx:
                        editor._save_abs_config_sync(req)
                    detail = str(ctx.exception.detail)
                    self.assertNotIn(new_key, detail)
                    if prior_key is not None:
                        self.assertNotIn(prior_key, detail)

                if prior_bytes is None:
                    self.assertFalse(cfg_path.exists())
                else:
                    self.assertTrue(cfg_path.exists())
                    self.assertEqual(prior_bytes, cfg_path.read_bytes())
                    self.assertEqual(expected_mode, stat.S_IMODE(cfg_path.stat().st_mode))

                self.assertEqual([], [p.name for p in Path(data_dir).iterdir()
                                      if p.name.startswith('.publication-')])
                self.assertEqual(before_store, fake_keyring.store)
                self.assertEqual(has_preview, delivery.get_preview('pv_shown') == preview_obj)
                if has_running_upload:
                    self.assertTrue(delivery.cancel_preview_upload('pv_running'))
                    self.assertTrue(running_event.is_set())
                if has_ended_upload and failure_kind.startswith('key_'):
                    self.assertFalse(delivery.cancel_preview_upload('pv_ended'))
            finally:
                stack.close()


if __name__ == '__main__':
    unittest.main()
