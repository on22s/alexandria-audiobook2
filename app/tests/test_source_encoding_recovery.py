"""Old preparations remain replayable only with both saved source proofs."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

import ruijerd_script_recovery_admission as recovery
from script_recovery_guard import has_selected_source_recovery
from tests.test_recovery_validation_matrix import _Harness, _factory, _payloads, SOURCE
import three_pass_generate as worker


_BOOK = SOURCE + '\nMIRA walked to the cafÃ©.'
_API = '/api/generate_script'


class SourceEncodingRecoveryTests(unittest.TestCase):
    def _book(self):
        harness = _Harness({}, source_text=_BOOK, options={'strip_front_matter': False})
        self.addCleanup(harness.close)
        harness.source.write_bytes(_BOOK.encode())
        # Make the test deterministic even on a minimal install. The real
        # library's repair and switches are covered in test_source_encoding.
        if importlib.util.find_spec('ftfy') is None:
            def repair(text, **options):
                return SimpleNamespace(text=text.replace('cafÃ©', 'café'))
            installed = patch.dict(sys.modules, ftfy=SimpleNamespace(fix_and_explain=repair))
            installed.start()
            self.addCleanup(installed.stop)
        self.assertEqual(_BOOK.replace('cafÃ©', 'café'),
                         worker.get_prepared_source(str(harness.source), False)[0])
        return harness

    def test_worker_checkpoint_before_first_manifest_keeps_pass2_source_and_cast_fence(self):
        h = self._book()
        h.admit_legacy()
        fingerprint = worker.three_pass_fingerprint(_BOOK, 'fixture-model', 1000)
        worker._save_three_pass_checkpoint(
            str(h.script_path), fingerprint, 'segment', _payloads()['segment'], 1, [], [])
        checkpoint = recovery.get_current_generation_checkpoint()
        before = h.snapshot()
        self.assertIsNone(before['manifest'])
        self.assertTrue(has_selected_source_recovery(h.root))
        self.assertEqual(_BOOK, recovery.get_pass2_recovery_source(checkpoint))
        self.assertEqual(before, h.snapshot())

        forged = dict(checkpoint, fingerprint=dict(fingerprint, source_sha256='f' * 64))
        with self.assertRaises(HTTPException) as caught:
            recovery.get_pass2_recovery_source(forged)
        self.assertEqual(409, caught.exception.status_code)
        h.source.write_bytes(_BOOK.replace('\n', '\r\n').encode())
        self.assertFalse(has_selected_source_recovery(h.root))
        with self.assertRaises(HTTPException) as caught:
            recovery.get_pass2_recovery_source(checkpoint)
        self.assertEqual(409, caught.exception.status_code)
        self.assertEqual(before, h.snapshot())

    def test_generate_resumes_interrupted_worker_without_a_receipt(self):
        h = self._book()
        save = worker._save_three_pass_checkpoint

        class Interrupted(BaseException):
            pass

        def interrupt(*args, **kwargs):
            save(*args, **kwargs)
            if args[2] == 'segment' and args[4] == 1:
                raise Interrupted

        with patch.dict(sys.modules, ftfy=None), patch.object(worker, '_save_three_pass_checkpoint', interrupt), \
                self.assertRaises(Interrupted):
            h.worker(h.admit_legacy(), _factory(_payloads()))
        self.assertIsNone(h.snapshot()['receipt'])
        self.assertIsNone(h.snapshot()['manifest'])
        self.assertTrue(has_selected_source_recovery(h.root))
        response = h.api('post', _API, {'strip_front_matter': False})
        self.assertEqual(200, response.status_code, response.text)
        command = h.scheduled[-1][4]
        self.assertIn('--require-matching-checkpoint', command)
        self.assertNotIn('--run-spec-receipt', command)
        calls = []
        self.assertEqual(0, h.worker(command, _factory(_payloads(), calls=calls)))
        self.assertNotIn('segment', calls)
        self.assertIn('cafÃ©', ' '.join(row['text'] for row in h.rows()))

    def test_repaired_run_keeps_current_preparation_and_rejects_a_forged_fingerprint(self):
        h = self._book()
        current = _BOOK.replace('cafÃ©', 'café')
        command, _, _, receipt = h.admit()
        self.assertEqual(hashlib.sha256(current.encode()).hexdigest(), receipt['prepared_text_sha256'])
        self.assertEqual(1, h.worker(command, _factory(_payloads(), fail=('attribute',))))
        checkpoint = recovery.get_current_generation_checkpoint()
        self.assertEqual(current, recovery.get_pass2_recovery_source(checkpoint))
        self.assertEqual(200, h.api('get', _API + '/recovery/detail').status_code)
        # Even the actual old digest cannot override a receipt for the new text.
        checkpoint['fingerprint']['source_sha256'] = hashlib.sha256(_BOOK.encode()).hexdigest()
        with self.assertRaises(HTTPException) as caught:
            recovery.get_pass2_recovery_evidence(checkpoint)
        self.assertEqual(409, caught.exception.status_code)
        # Without the optional repair library, decoding now agrees with the
        # forgery. The saved receipt must still reject that prepared text.
        with patch.dict(sys.modules, ftfy=None), self.assertRaises(HTTPException) as caught:
            recovery.get_pass2_recovery_evidence(checkpoint)
        self.assertEqual(409, caught.exception.status_code)
        Path(h.artifact_paths()['checkpoint']).write_text(json.dumps(checkpoint), encoding='utf-8')
        before = h.snapshot()
        for method, path in (('get', '/recovery/detail'), ('post', '/inject'), ('post', '/retry')):
            response = h.api(method, _API + path, {'entries': []} if path == '/inject' else {})
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual(before, h.snapshot())

    def test_failed_attribution_replays_old_text_through_injection_retry_and_publication(self):
        h = self._book()
        raw = _BOOK.replace('\n', '\r\n').encode()
        h.source.write_bytes(raw)
        with patch.dict(sys.modules, ftfy=None):
            response = h.api('post', _API, {'strip_front_matter': False})
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(1, h.worker(h.scheduled[-1][4], _factory(_payloads(), fail=('attribute',))))
        checkpoint = recovery.get_current_generation_checkpoint()
        self.assertEqual('attribute_failed', checkpoint['stage'])
        self.assertEqual(hashlib.sha256(_BOOK.encode()).hexdigest(), checkpoint['fingerprint']['source_sha256'])
        self.assertNotEqual(hashlib.sha256(raw).hexdigest(), checkpoint['fingerprint']['source_sha256'])
        before = h.snapshot()
        detail = h.api('get', _API + '/recovery/detail')
        self.assertEqual(200, detail.status_code, detail.text)
        self.assertEqual(_BOOK, recovery.get_pass2_recovery_evidence(checkpoint)['source_text'])
        entries = [{'n': i, 'speaker': 'MIRA'} for i in detail.json()['batch_indices']]
        self.assertEqual(before, h.snapshot())

        # A change that normalizes away still invalidates the raw proof.
        h.source.write_bytes(_BOOK.encode())
        for method, path in (('get', '/recovery/detail'), ('post', '/inject'), ('post', '/retry')):
            response = h.api(method, _API + path, {'entries': entries} if path == '/inject' else {})
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual(before, h.snapshot())
        h.source.write_bytes(raw)
        response = h.api('post', _API + '/inject', {'entries': entries})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual('manual', response.json()['resolution'])
        after = h.snapshot()
        for name in ('checkpoint', 'manifest'):
            self.assertNotEqual(before[name], after[name])
        saved = json.loads(Path(h.artifact_paths()['checkpoint']).read_bytes())
        self.assertEqual('attribute', saved['stage'])
        self.assertEqual(checkpoint['fingerprint'], saved['fingerprint'])
        retry = h.api('post', _API + '/retry', {})
        self.assertEqual(200, retry.status_code, retry.text)
        self.assertEqual(0, h.worker(h.scheduled[-1][4], _factory(_payloads())))
        self.assertIn('cafÃ©', ' '.join(row['text'] for row in h.rows()))
        self.assertEqual(raw, h.source.read_bytes())
