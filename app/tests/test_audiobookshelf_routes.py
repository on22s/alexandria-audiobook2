"""Audiobookshelf routes: secret storage, server-bound preview/send, and status (#1727)."""
import asyncio
import hashlib
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from export_quality import get_export_file_version
from routers import editor
from tests.test_audiobookshelf_delivery import FakeKeyring, RawAbsServer
import audiobookshelf_delivery as delivery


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
        return TestClient(self.app), patch.object(editor, 'DATA_DIR', self.data_dir), \
            patch.object(delivery, '_get_keyring', return_value=self.fake)

    def _flow_patches(self):
        import export_quality_session
        return [
            patch.object(editor, '_abs_book_check', lambda token: None),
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
        with patch_dir, patch_keyring, client:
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
        with patch_dir, patch.object(delivery, '_get_keyring', return_value=keyring), client:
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
        with patch_dir, patch.object(delivery, '_get_keyring', return_value=InsecureKeyring()), client:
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
        with patch_dir, patch.object(delivery, '_get_keyring', return_value=InsecureKeyring()), client:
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
        with patch_dir, patch.object(delivery, '_get_keyring', return_value=InsecureKeyring()), client:
            response = client.post('/api/abs/config',
                                   json={'base_url': self.base, 'api_key': 'route-secret'})
            self.assertEqual(503, response.status_code, response.text)
            self.assertIn('secure OS keyring backend', response.text,
                          'the actionable refusal is still returned when a key is offered')
            self.assertNotIn('route-secret', response.text)
        self.assertFalse(Path(self.data_dir, delivery.CONFIG_NAME).exists(),
                         'a refused key must not save the settings either')

    def test_config_read_still_refuses_a_corrupt_saved_url(self):
        Path(self.data_dir, delivery.CONFIG_NAME).write_text(
            json.dumps({'base_url': 'not-a-url'}), encoding='utf-8')
        client, patch_dir, patch_keyring = self._client()
        with patch_dir, patch_keyring, client:
            response = client.get('/api/abs/config')
            self.assertEqual(400, response.status_code, response.text)

    def test_save_config_keeps_the_saved_settings_when_the_key_store_cannot_be_read(self):
        keyring = UnreadableKeyring()
        client, patch_dir, _ = self._client()
        with patch_dir, patch.object(delivery, '_get_keyring', return_value=keyring), client:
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
        with patch_dir, patch.object(delivery, '_get_keyring', return_value=UnwritableKeyring()), client:
            response = client.post('/api/abs/config',
                                   json={'base_url': self.base, 'api_key': 'route-secret'})
            self.assertEqual(503, response.status_code, response.text)
            self.assertNotIn('route-secret', response.text)
            self.assertNotIn('locked:', response.text)
        self.assertFalse(Path(self.data_dir, delivery.CONFIG_NAME).exists(),
                         'a refused key must not save the settings either')

    def test_config_refuses_credential_in_url(self):
        client, patch_dir, patch_keyring = self._client()
        with patch_dir, patch_keyring, client:
            response = client.post('/api/abs/config',
                                   json={'base_url': 'http://user:pass@host:13378',
                                         'api_key': 'route-secret'})
            self.assertEqual(400, response.status_code)
            self.assertNotIn('route-secret', response.text)

    def test_routes_return_400_for_malformed_ipv6_control_chars_userinfo_and_bad_ports(self):
        client = TestClient(self.app, raise_server_exceptions=False)
        with patch.object(editor, 'DATA_DIR', self.data_dir), \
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
            with patch.object(editor, '_abs_book_check', lambda token: None):
                preview_body = dict(self._preview_body(), base_url='http://[')
                preview_resp = client.post('/api/abs/preview', json=preview_body)
                self.assertEqual(400, preview_resp.status_code, preview_resp.text)
                send_body = dict(preview_body, preview_id='p1',
                                 right_to_share=True, acknowledge_unknown=False)
                send_resp = client.post('/api/abs/send', json=send_body)
                self.assertEqual(400, send_resp.status_code, send_resp.text)

    def test_routes_accept_valid_loopback_ipv6_and_https_prefix_urls(self):
        client, patch_dir, patch_keyring = self._client()
        with patch_dir, patch_keyring, client:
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

    def test_libraries_listing_uses_stored_key(self):
        client, patch_dir, patch_keyring = self._client()
        with patch_dir, patch_keyring, client:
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
        patches = self._flow_patches()
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        with patch_dir, patch_keyring, client:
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
        patches = self._flow_patches()
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        with patch_dir, patch_keyring, client:
            client.post('/api/abs/config', json={'base_url': self.base, 'api_key': 'route-secret'})
            wrong = dict(self._preview_body())
            wrong['base_url'] = 'http://127.0.0.1:65534'
            response = client.post('/api/abs/preview', json=wrong)
            self.assertEqual(409, response.status_code)

    def test_preview_rejects_unknown_library_before_upload(self):
        client, patch_dir, patch_keyring = self._client()
        patches = self._flow_patches()
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        with patch_dir, patch_keyring, client:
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
        patches = self._flow_patches()
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        with patch_dir, patch_keyring, client:
            client.post('/api/abs/config', json={'base_url': self.base, 'api_key': 'route-secret'})
            preview = client.post('/api/abs/preview', json=self._preview_body())
            body = dict(self._preview_body())
            body.update({'preview_id': preview.json()['preview_id'], 'right_to_share': False})
            response = client.post('/api/abs/send', json=body)
            self.assertEqual(400, response.status_code)

    def test_send_unknown_stays_unknown_after_reconcile(self):
        self.server.mode = 'server-error'
        client, patch_dir, patch_keyring = self._client()
        patches = self._flow_patches()
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        with patch_dir, patch_keyring, client:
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
        patches = self._flow_patches()
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        with patch_dir, patch_keyring, client:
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
        with patch_dir, patch_keyring, client:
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
        patches = self._flow_patches()
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        with patch_dir, patch_keyring, client:
            response = client.post('/api/abs/cancel', json={'preview_id': 'no-such-preview'})
            self.assertEqual(200, response.status_code)
            self.assertFalse(response.json()['cancelling'])

    def test_unexpected_fields_rejected(self):
        client, patch_dir, patch_keyring = self._client()
        patches = self._flow_patches()
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        with patch_dir, patch_keyring, client:
            client.post('/api/abs/config', json={'base_url': self.base, 'api_key': 'route-secret'})
            body = dict(self._preview_body())
            body['unexpected_field'] = 'boom'
            response = client.post('/api/abs/preview', json=body)
            self.assertEqual(422, response.status_code)

    def test_config_rejects_nonstring_api_key_without_echo(self):
        client, patch_dir, patch_keyring = self._client()
        patches = self._flow_patches()
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        with patch_dir, patch_keyring, client:
            for malicious in ({'token': 'supersecretvalue'}, ['secret', 'abc'], 12345):
                response = client.post('/api/abs/config',
                                       json={'base_url': self.base, 'api_key': malicious})
                self.assertEqual(400, response.status_code, response.text)
                self.assertNotIn('supersecretvalue', response.text)
                self.assertNotIn('secret', response.text)
                self.assertIn('must be a string', response.text)

    def test_full_preview_send_uses_real_parsed_file(self):
        client, patch_dir, patch_keyring = self._client()
        patches = self._flow_patches()
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        with patch_dir, patch_keyring, client:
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
        patches = self._flow_patches()
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        with patch_dir, patch_keyring, client:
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
        patches = self._flow_patches()
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        with patch_dir, patch_keyring, client:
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
        data_patch = patch.object(editor, 'DATA_DIR', self.data_dir)
        data_patch.start()
        self.addCleanup(data_patch.stop)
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


if __name__ == '__main__':
    unittest.main()
