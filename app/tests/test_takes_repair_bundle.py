"""Regression and invariant tests for #3326, #3097, and #2752."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

from audio_take_history import AudioTakeHistory, RETIRED_HISTORY_DIR
from book_state_transaction import (BOOK_STATE_BUSY_DETAIL, get_book_operation_token,
                                    reuse_book_state)
import core
import delivery_review
import editor_take_history
from project import ProjectManager
from routers import scripts_library
import script_selection_binding as ssb
import take_restoration


def _write_wav(path: Path, freq: float = 440.0) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = (0.2 * np.sin(np.arange(2400) * 2 * np.pi * freq / 24000)).astype('float32')
    sf.write(str(path), samples, 24000)
    return path.read_bytes()


class DeliveryRetryPronunciationWarningTests(unittest.TestCase):
    """#3326: delivery retry preserves unseen pronunciation-loss warnings."""

    def test_delivery_retry_preserves_unseen_warning_and_next_publication_keeps_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'state.json').write_text(json.dumps({'active_book_id': 'b1', 'book_generation': 'g1'}))
            old_entries = [
                {'speaker': 'NARRATOR', 'text': 'Line one.', 'instruct': 'Calm.'},
                {'speaker': 'NARRATOR', 'text': 'Line two.', 'instruct': 'Whispered.', 'instruct_unchecked': True},
            ]
            old_bytes = json.dumps(old_entries).encode()
            (root / 'annotated_script.json').write_bytes(old_bytes)
            token = get_book_operation_token(str(root))
            report = {
                'book_token': token,
                'script_sha256': hashlib.sha256(old_bytes).hexdigest(),
                'pronunciation_rule_losses': [{'line': 1, 'uid': 'uid-1', 'reason': 'no_unique_match'}],
            }
            (root / ssb.RULE_LOSSES_NAME).write_text(json.dumps(report))
            chunks = [
                {'id': 0, 'uid': 'uid-1', 'speaker': 'NARRATOR', 'text': 'Line one.',
                 'instruct': 'Calm.', 'status': 'pending', 'audio_path': None},
                {'id': 1, 'uid': 'uid-2', 'speaker': 'NARRATOR', 'text': 'Line two.',
                 'instruct': 'Whispered.', 'status': 'pending', 'audio_path': None},
            ]
            (root / 'chunks.json').write_text(json.dumps(chunks))
            snap = delivery_review.ensure_delivery_review_snapshot(str(root))

            retried_entries = [
                {'speaker': 'NARRATOR', 'text': 'Line one.', 'instruct': 'Calm.'},
                {'speaker': 'NARRATOR', 'text': 'Line two.', 'instruct': 'Softly whispered.'},
            ]
            delivery_review.apply_delivery_retry(str(root), snap, retried_entries)

            losses_after_retry, rev_after_retry = ssb.get_publication_rule_report(str(root), token)
            self.assertEqual([{'line': 1, 'uid': 'uid-1', 'reason': 'no_unique_match'}], losses_after_retry)
            self.assertIsNotNone(rev_after_retry)
            saved_report = json.loads((root / ssb.RULE_LOSSES_NAME).read_bytes())
            self.assertEqual(hashlib.sha256((root / 'annotated_script.json').read_bytes()).hexdigest(),
                             saved_report['script_sha256'])

            # A subsequent publication must carry the unseen warning rather than deleting it.
            next_entries = [
                {'speaker': 'NARRATOR', 'text': 'Line one.', 'instruct': 'Calm.'},
                {'speaker': 'NARRATOR', 'text': 'Line two.', 'instruct': 'Softly whispered.'},
                {'speaker': 'NARRATOR', 'text': 'Line three.', 'instruct': 'Calm.'},
            ]
            next_bytes = json.dumps(next_entries).encode()
            with reuse_book_state(str(root)):
                ssb._apply_active_publication_locked(
                    str(root), {'annotated_script.json': next_bytes}, None)
            losses_after_pub, _ = ssb.get_publication_rule_report(str(root), token)
            self.assertEqual([{'line': 1, 'uid': 'uid-1', 'reason': 'no_unique_match'}], losses_after_pub)

    def test_delivery_retry_without_report_creates_no_warning_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'state.json').write_text(json.dumps({'active_book_id': 'b1', 'book_generation': 'g1'}))
            old_entries = [
                {'speaker': 'NARRATOR', 'text': 'Line one.', 'instruct': 'Whispered.', 'instruct_unchecked': True},
            ]
            (root / 'annotated_script.json').write_text(json.dumps(old_entries))
            (root / 'chunks.json').write_text(json.dumps([
                {'id': 0, 'uid': 'uid-1', 'speaker': 'NARRATOR', 'text': 'Line one.',
                 'instruct': 'Whispered.', 'status': 'pending', 'audio_path': None},
            ]))
            snap = delivery_review.ensure_delivery_review_snapshot(str(root))
            delivery_review.apply_delivery_retry(
                str(root), snap, [{'speaker': 'NARRATOR', 'text': 'Line one.', 'instruct': 'Soft.'}])
            self.assertFalse((root / ssb.RULE_LOSSES_NAME).exists())

    def test_delivery_retry_removes_stale_report_and_carries_corrupt_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'state.json').write_text(json.dumps({'active_book_id': 'b1', 'book_generation': 'g1'}))
            old_entries = [
                {'speaker': 'NARRATOR', 'text': 'Line one.', 'instruct': 'Whispered.', 'instruct_unchecked': True},
            ]
            (root / 'annotated_script.json').write_text(json.dumps(old_entries))
            token = get_book_operation_token(str(root))
            (root / 'chunks.json').write_text(json.dumps([
                {'id': 0, 'uid': 'uid-1', 'speaker': 'NARRATOR', 'text': 'Line one.',
                 'instruct': 'Whispered.', 'status': 'pending', 'audio_path': None},
            ]))
            # Stale report (wrong script_sha256) is cleaned up on retry.
            (root / ssb.RULE_LOSSES_NAME).write_text(json.dumps({
                'book_token': token,
                'script_sha256': '0' * 64,
                'pronunciation_rule_losses': [{'line': 1, 'uid': 'uid-1', 'reason': 'no_unique_match'}],
            }))
            snap = delivery_review.ensure_delivery_review_snapshot(str(root))
            delivery_review.apply_delivery_retry(
                str(root), snap, [{'speaker': 'NARRATOR', 'text': 'Line one.', 'instruct': 'Soft.'}])
            self.assertFalse((root / ssb.RULE_LOSSES_NAME).exists())

            # Corrupt report is carried forward as unavailable.
            (root / 'annotated_script.json').write_text(json.dumps(old_entries))
            (root / 'chunks.json').write_text(json.dumps([
                {'id': 0, 'uid': 'uid-1', 'speaker': 'NARRATOR', 'text': 'Line one.',
                 'instruct': 'Whispered.', 'status': 'pending', 'audio_path': None},
            ]))
            (root / ssb.RULE_LOSSES_NAME).write_text('{not valid json')
            snap2 = delivery_review.ensure_delivery_review_snapshot(str(root))
            delivery_review.apply_delivery_retry(
                str(root), snap2, [{'speaker': 'NARRATOR', 'text': 'Line one.', 'instruct': 'Gentle.'}])
            losses, _ = ssb.get_publication_rule_report(str(root), token)
            self.assertEqual([{'reason': 'unavailable'}], losses)

    def test_carry_publication_rule_report_merges_distinct_uids_and_unbound_new_losses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'state.json').write_text(json.dumps({'active_book_id': 'b1', 'book_generation': 'g1'}))
            old_bytes = json.dumps([{'speaker': 'NARRATOR', 'text': 'Line one.', 'instruct': 'Calm.'}]).encode()
            (root / 'annotated_script.json').write_bytes(old_bytes)
            token = get_book_operation_token(str(root))
            (root / ssb.RULE_LOSSES_NAME).write_text(json.dumps({
                'book_token': token,
                'script_sha256': hashlib.sha256(old_bytes).hexdigest(),
                'pronunciation_rule_losses': [{'line': 1, 'uid': 'uid-1', 'reason': 'no_unique_match'}],
            }))
            new_bytes = json.dumps([{'speaker': 'NARRATOR', 'text': 'Line two.', 'instruct': 'Calm.'}]).encode()
            rep, rem = ssb.carry_publication_rule_report_locked(
                str(root), new_bytes, token=token,
                new_losses=[{'line': 2, 'uid': 'uid-2', 'reason': 'no_prior_binding'}])
            self.assertEqual([], rem)
            saved = json.loads(rep[ssb.RULE_LOSSES_NAME])
            self.assertEqual(2, len(saved['pronunciation_rule_losses']))
            self.assertEqual({'uid-1', 'uid-2'}, {row['uid'] for row in saved['pronunciation_rule_losses']})

            # Unbound publication passes new_losses from chunks with pronunciation_rules.
            (root / ssb.RULE_LOSSES_NAME).unlink()
            (root / 'chunks.json').write_text(json.dumps([
                {'id': 0, 'uid': 'uid-p1', 'speaker': 'NARRATOR', 'text': 'Line one.',
                 'instruct': 'Calm.', 'status': 'pending', 'audio_path': None,
                 'pronunciation_rules': [{'word': 'foo', 'spoken': 'bar'}]},
            ]))
            with reuse_book_state(str(root)):
                ssb._apply_active_publication_locked(
                    str(root), {'annotated_script.json': new_bytes}, None)
            losses_after, _ = ssb.get_publication_rule_report(str(root), token)
            self.assertEqual([{'line': 1, 'uid': 'uid-p1', 'reason': 'no_prior_binding'}], losses_after)


class RetiredTakeHistoryTests(unittest.TestCase):
    """#3097: retired takes go to a separate read-only bundle per book change."""

    def _patch_library(self, data_dir: Path, scripts_dir: Path):
        return [
            patch.object(core, 'DATA_DIR', str(data_dir)),
            patch.object(scripts_library, 'DATA_DIR', str(data_dir)),
            patch.object(scripts_library, 'SCRIPTS_DIR', str(scripts_dir)),
            patch.object(scripts_library, 'SCRIPT_PATH', str(data_dir / 'annotated_script.json')),
            patch.object(scripts_library, 'VOICE_CONFIG_PATH', str(data_dir / 'voice_config.json')),
            patch.object(scripts_library, 'CHUNKS_PATH', str(data_dir / 'chunks.json')),
            patch.object(scripts_library, 'AUDIOBOOK_PATH', str(data_dir / 'audiobook.wav')),
            patch.object(scripts_library, 'M4B_PATH', str(data_dir / 'audiobook.m4b')),
        ]

    def test_book_load_archives_retired_takes_auditionable_and_refuses_cross_book_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / 'data'
            scripts_dir = Path(tmp) / 'scripts'
            data_dir.mkdir()
            scripts_dir.mkdir()
            (data_dir / 'state.json').write_text(json.dumps({
                'active_book_id': 'bookA', 'book_generation': 'genA'}))
            old_token = get_book_operation_token(str(data_dir))
            wav_bytes = _write_wav(data_dir / 'voicelines' / 'chunk_0.wav', freq=440.0)
            (data_dir / 'chunks.json').write_text(json.dumps([
                {'id': 0, 'uid': 'uid-a0', 'speaker': 'NARRATOR', 'text': 'Old book line.',
                 'instruct': 'Calm.', 'status': 'done', 'audio_path': 'voicelines/chunk_0.wav',
                 'take': 1, 'audio_revision': 'rev1'},
                {'id': 1, 'uid': 'uid-a1', 'speaker': 'NARRATOR', 'text': 'Pending line.',
                 'instruct': 'Calm.', 'status': 'pending', 'audio_path': None},
            ]))
            (data_dir / 'annotated_script.json').write_text(json.dumps([
                {'speaker': 'NARRATOR', 'text': 'Old book line.', 'instruct': 'Calm.'},
            ]))
            (scripts_dir / 'bookB.json').write_text(json.dumps([
                {'speaker': 'NARRATOR', 'text': 'New book line.', 'instruct': 'Calm.'},
            ]))

            app = FastAPI()
            app.include_router(scripts_library.router)
            patches = self._patch_library(data_dir, scripts_dir)
            for p in patches:
                p.start()
            try:
                with TestClient(app) as client:
                    resp = client.post('/api/scripts/load', json={'name': 'bookB'})
            finally:
                for p in reversed(patches):
                    p.stop()
            self.assertEqual(200, resp.status_code, resp.text)
            new_token = resp.json()['book_identity_token']
            self.assertNotEqual(old_token, new_token)

            history = AudioTakeHistory(str(data_dir))
            bundles = history.list_retired_bundles()
            self.assertEqual(1, len(bundles))
            bundle = bundles[0]
            self.assertTrue(bundle['read_only'])
            self.assertEqual(old_token, bundle['book_token'])
            self.assertEqual('book_load', bundle['reason'])
            self.assertEqual(1, len(bundle['records']))
            rec = bundle['records'][0]
            self.assertEqual(old_token, rec['book_token'])
            self.assertEqual('uid-a0', rec['uid'])
            self.assertEqual('retired', rec['state'])
            self.assertTrue(rec['read_only'])
            self.assertIs(False, rec['has_restore_evidence'])
            self.assertEqual(bundle['bundle_id'], rec['bundle_id'])
            self.assertEqual('book_load', rec['retired_reason'])
            self.assertEqual(1, rec['take'])
            self.assertEqual('rev1', rec['audio_revision'])
            self.assertIsInstance(rec['shape'], dict)
            self.assertEqual('bookA', bundle['book_label'])
            self.assertEqual('bookA', rec['book_label'])

            # Filtering list_retired_bundles and list by book_token and uid
            self.assertEqual(1, len(history.list_retired_bundles(book_token=old_token, uid='uid-a0')))
            self.assertEqual(0, len(history.list_retired_bundles(book_token=new_token)))
            self.assertEqual(0, len(history.list_retired_bundles(book_token=old_token, uid='uid-other')))
            self.assertEqual(1, history.list(book_token=old_token, uid='uid-a0')['total'])
            self.assertEqual(0, history.list(book_token=old_token, uid='uid-other')['total'])
            self.assertIsNone(history.list(book_token=old_token)['next_offset'])

            # Wrong book_token or uid on open() refuses to open retired audio
            with self.assertRaises(ValueError):
                history.open(rec['version'], rec['sha256'], book_token=new_token, uid='uid-a0')
            with self.assertRaises(ValueError):
                history.open(rec['version'], rec['sha256'], book_token=old_token, uid='uid-other')

            # Listed via AudioTakeHistory.list and editor_take_history.get_editor_takes
            manager = ProjectManager(str(data_dir))
            all_takes = editor_take_history.get_editor_takes(manager, new_token, all_books=True)
            self.assertEqual(1, all_takes['total'])
            self.assertEqual(old_token, all_takes['records'][0]['book_token'])
            # Filtered to new_token excludes old book's retired take
            current_takes = editor_take_history.get_editor_takes(manager, new_token, all_books=False)
            self.assertEqual(0, current_takes['total'])

            # Auditionable via AudioTakeHistory.open and editor_take_history.open_editor_take
            stream, size, suffix = editor_take_history.open_editor_take(
                manager, new_token, rec['version'], rec['sha256'], old_token, 'uid-a0')
            with stream:
                self.assertEqual(wav_bytes, stream.read())
            self.assertEqual(len(wav_bytes), size)
            self.assertEqual('.wav', suffix)

            # Restoring into a different book is explicitly refused
            with self.assertRaisesRegex(ValueError, 'another book'):
                history.open_for_restore(rec['version'], rec['sha256'], new_token, 'uid-a0')

            # Restoring into same book is also refused as read-only
            with self.assertRaisesRegex(ValueError, 'read-only'):
                history.open_for_restore(rec['version'], rec['sha256'], old_token, 'uid-a0')

            # Mutating a retired bundle take is refused as read-only
            for action in ('delete', 'purge', 'protect', 'unprotect', 'undo'):
                with self.assertRaisesRegex(ValueError, 'read-only'):
                    history.change(rec['version'], rec['sha256'], action, lambda _p: False,
                                   book_token=old_token, uid='uid-a0')

            # take_restoration.capture_restore_target also refuses cross-book restore
            (data_dir / 'chunks.json').write_text(json.dumps([
                {'id': 0, 'uid': 'uid-a0', 'speaker': 'NARRATOR', 'text': 'New book line.',
                 'instruct': 'Calm.', 'status': 'pending', 'audio_path': None,
                 'take': 0, 'audio_revision': None},
            ]))
            class _Req:
                expected_book_token = new_token
                source_book_token = old_token
                expected_uid = 'uid-a0'
                expected_audio_revision = None
                expected_audio_path = None
                expected_take = 0
                version = rec['version']
                sha256 = rec['sha256']
            with patch('synthesis_workspace.is_synthesis_workspace_supported', return_value=True):
                with self.assertRaisesRegex(ValueError, 'another book'):
                    take_restoration.capture_restore_target(manager, 0, _Req())

    def test_multiple_changes_create_one_bundle_per_change_and_keep_mutable_history_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / 'data'
            scripts_dir = Path(tmp) / 'scripts'
            data_dir.mkdir()
            scripts_dir.mkdir()
            (data_dir / 'state.json').write_text(json.dumps({
                'active_book_id': 'book1', 'book_generation': 'gen1'}))
            token1 = get_book_operation_token(str(data_dir))
            wav1 = _write_wav(data_dir / 'voicelines' / 'c1.wav', freq=440.0)
            wav2 = _write_wav(data_dir / 'voicelines' / 'c2.wav', freq=660.0)
            # Mutable same-book archive entry stays restorable!
            history = AudioTakeHistory(str(data_dir))
            history.enable_automatic_format()
            mutable_rec = history.capture(
                str(data_dir / 'voicelines' / 'c1.wav'), token1, 'uid-m1',
                {'text': 'Mutable line', 'speaker': 'NARRATOR', 'take': 0, 'audio_revision': 'm1'})

            # Change 1: unbound script publication retires c1
            (data_dir / 'annotated_script.json').write_text(json.dumps([
                {'speaker': 'NARRATOR', 'text': 'Line A', 'instruct': 'Calm.'},
            ]))
            (data_dir / 'chunks.json').write_text(json.dumps([
                {'id': 0, 'uid': 'uid-1', 'speaker': 'NARRATOR', 'text': 'Line A',
                 'instruct': 'Calm.', 'status': 'done', 'audio_path': 'voicelines/c1.wav',
                 'take': 1, 'audio_revision': 'r1'},
            ]))
            with reuse_book_state(str(data_dir)):
                ssb._apply_active_publication_locked(
                    str(data_dir),
                    {'annotated_script.json': json.dumps([
                        {'speaker': 'NARRATOR', 'text': 'Line B', 'instruct': 'Calm.'},
                    ]).encode()},
                    None,
                )

            # Change 2: another unbound publication retires c2
            (data_dir / 'chunks.json').write_text(json.dumps([
                {'id': 0, 'uid': 'uid-2', 'speaker': 'NARRATOR', 'text': 'Line B',
                 'instruct': 'Calm.', 'status': 'done', 'audio_path': 'voicelines/c2.wav',
                 'take': 1, 'audio_revision': 'r2'},
            ]))
            with reuse_book_state(str(data_dir)):
                ssb._apply_active_publication_locked(
                    str(data_dir),
                    {'annotated_script.json': json.dumps([
                        {'speaker': 'NARRATOR', 'text': 'Line C', 'instruct': 'Calm.'},
                    ]).encode()},
                    None,
                )

            bundles = history.list_retired_bundles()
            self.assertEqual(2, len(bundles))
            self.assertNotEqual(bundles[0]['bundle_id'], bundles[1]['bundle_id'])
            # Mutable take_history inventory and open_for_restore remain completely intact
            row, stream = history.open_for_restore(
                mutable_rec['version'], mutable_rec['sha256'], token1, 'uid-m1')
            with stream:
                self.assertEqual(wav1, stream.read())
            self.assertEqual('uid-m1', row['uid'])

            # Both retired takes are auditionable
            all_retired_uids = {r['uid'] for b in bundles for r in b['records']}
            self.assertEqual({'uid-1', 'uid-2'}, all_retired_uids)
            for b in bundles:
                r = b['records'][0]
                s, _, _ = history.open(r['version'], r['sha256'], book_token=token1, uid=r['uid'])
                with s:
                    expected = wav1 if r['uid'] == 'uid-1' else wav2
                    self.assertEqual(expected, s.read())

    def test_retired_bundle_ignores_pending_crash_leftovers_and_blocks_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = Path(tmp) / 'outside.wav'
            _write_wav(outside)
            project_root = Path(tmp) / 'project'
            project_root.mkdir()
            valid_wav = project_root / 'voicelines' / 'ok.wav'
            wav_bytes = _write_wav(valid_wav)
            token = 'a' * 64
            history = AudioTakeHistory(str(project_root))

            # Crash leftover .pending- directory is ignored silently by readers
            pending_dir = project_root / RETIRED_HISTORY_DIR / ('.pending-' + 'b' * 32)
            pending_dir.mkdir(parents=True)
            (pending_dir / 'manifest.json').write_text('{incomplete')
            with self.assertNoLogs('audio_take_history', level='WARNING'):
                self.assertEqual([], history.list_retired_bundles())

            # Path traversal row is skipped while valid row is archived
            bundle = history.archive_retired_takes([
                {'uid': 'bad-traversal', 'status': 'done', 'audio_path': '../outside.wav'},
                {'uid': 'good-row', 'status': 'done', 'audio_path': 'voicelines/ok.wav',
                 'text': 'Good', 'speaker': 'NARRATOR', 'take': 1, 'audio_revision': 'rev'},
            ], token, reason='book_load')
            self.assertIsNotNone(bundle)
            self.assertEqual(1, len(bundle['records']))
            self.assertEqual('good-row', bundle['records'][0]['uid'])
            s, _, _ = history.open(
                bundle['records'][0]['version'], bundle['records'][0]['sha256'],
                book_token=token, uid='good-row')
            with s:
                self.assertEqual(wav_bytes, s.read())

            # No done rows produces None and does not create extra bundles
            self.assertIsNone(history.archive_retired_takes(
                [{'uid': 'p1', 'status': 'pending', 'audio_path': None}], token))
            self.assertEqual(1, len(history.list_retired_bundles()))

            # Corrupt committed bundle sorted BEFORE a valid bundle does not stop loading valid bundles
            bad_bundle = project_root / RETIRED_HISTORY_DIR / ('0' * 32)
            bad_bundle.mkdir(parents=True)
            (bad_bundle / 'manifest.json').write_text('{"version": 999}')
            self.assertEqual(1, len(history.list_retired_bundles()))

            # Invalid book_token is rejected by archive_retired_takes
            for bad_token in (None, 123, 'not-a-digest'):
                with self.assertRaises(ValueError):
                    history.archive_retired_takes([], bad_token)

            # Invalid/pending rows before a valid row are skipped rather than breaking the loop
            bundle2 = history.archive_retired_takes([
                'not-a-dict',
                {'uid': 'p-skip', 'status': 'pending', 'audio_path': 'voicelines/ok.wav'},
                {'uid': 'bad-ext', 'status': 'done', 'audio_path': 'voicelines/ok.txt'},
                {'uid': 'good-after-skips', 'status': 'done', 'audio_path': 'voicelines/ok.wav',
                 'text': 'After skips', 'speaker': 'NARRATOR', 'take': 2, 'audio_revision': 'rev2'},
            ], token, book_label='MyBook', reason='script_publication')
            self.assertIsNotNone(bundle2)
            self.assertEqual('script_publication', bundle2['reason'])
            self.assertEqual('MyBook', bundle2['book_label'])
            self.assertEqual(['good-after-skips'], [r['uid'] for r in bundle2['records']])

            # v1 mutable archive with non-existent version reports unsupported restoration evidence
            with self.assertRaisesRegex(ValueError, 'no supported restoration evidence'):
                history.open_for_restore('f' * 32, 'e' * 64, token, 'missing-uid')

    def test_validate_retired_manifest_rejects_malformed_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            history = AudioTakeHistory(tmp)
            bid = 'a' * 32
            tok = 'b' * 64
            ver = 'c' * 32
            sha = 'd' * 64
            valid_rec = dict(
                version=ver, bundle_id=bid, book_token=tok, book_label='L', uid='u1',
                sha256=sha, bytes=128, suffix='.wav', state='retired', read_only=True,
                protected=True, created=100.0, captured={}, take=1, audio_revision='r1', shape={},
            )
            valid_doc = dict(
                version=1, bundle_id=bid, read_only=True, created=100.0, reason='book_load',
                book_token=tok, book_label='L', records=[valid_rec],
            )
            self.assertEqual(valid_doc, history._validate_retired_manifest(valid_doc, bid))

            bad_docs = [
                {**valid_doc, 'version': 2},
                {**valid_doc, 'read_only': False},
                {**valid_doc, 'bundle_id': 'f' * 32},
                {**valid_doc, 'book_token': 'short'},
                {**valid_doc, 'reason': ''},
                {**valid_doc, 'created': -1},
                {**valid_doc, 'records': 'not-a-list'},
                {**valid_doc, 'records': [{**valid_rec, 'state': 'ready'}]},
                {**valid_doc, 'records': [{**valid_rec, 'read_only': False}]},
                {**valid_doc, 'records': [{**valid_rec, 'protected': False}]},
                {**valid_doc, 'records': [{**valid_rec, 'book_token': 'e' * 64}]},
                {**valid_doc, 'records': [{**valid_rec, 'uid': ''}]},
                {**valid_doc, 'records': [{**valid_rec, 'bytes': 0}]},
                {**valid_doc, 'records': [{**valid_rec, 'suffix': '.exe'}]},
                {**valid_doc, 'records': [valid_rec, dict(valid_rec)]},
            ]
            for bad in bad_docs:
                with self.assertRaises(ValueError):
                    history._validate_retired_manifest(bad, bid)

    def test_retired_publication_rows_excludes_kept_takes_and_failed_publish_creates_no_bundle(self):
        rows = [
            {'uid': 'u1', 'status': 'done', 'audio_path': 'voicelines/1.wav'},
            {'uid': 'u2', 'status': 'done', 'audio_path': 'voicelines/2.wav'},
            {'uid': 'u3', 'status': 'pending', 'audio_path': None},
            {'uid': 'u4', 'status': 'error', 'audio_path': 'voicelines/4.wav'},
        ]
        planned = [
            {'uid': 'u1', 'status': 'done', 'audio_path': 'voicelines/1.wav'},
            {'uid': 'u2', 'status': 'pending', 'audio_path': 'voicelines/2.wav'},
        ]
        retired = ssb._get_retired_publication_rows(rows, planned)
        self.assertEqual(['u2'], [r['uid'] for r in retired])
        self.assertEqual(['u1', 'u2'], [r['uid'] for r in ssb._get_retired_publication_rows(rows, None)])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'state.json').write_text(json.dumps({'active_book_id': 'b1', 'book_generation': 'g1'}))
            _write_wav(root / 'voicelines' / 'c1.wav')
            (root / 'annotated_script.json').write_text(json.dumps([
                {'speaker': 'NARRATOR', 'text': 'Line A', 'instruct': 'Calm.'},
            ]))
            (root / 'chunks.json').write_text(json.dumps([
                {'id': 0, 'uid': 'uid-1', 'speaker': 'NARRATOR', 'text': 'Line A',
                 'instruct': 'Calm.', 'status': 'done', 'audio_path': 'voicelines/c1.wav',
                 'take': 1, 'audio_revision': 'r1'},
            ]))
            def _boom(*_a, **_k):
                raise OSError('simulated commit failure')
            with reuse_book_state(str(root)), patch('book_state_transaction.apply_book_state_locked', side_effect=_boom):
                with self.assertRaises(OSError):
                    ssb._apply_active_publication_locked(
                        str(root),
                        {'annotated_script.json': json.dumps([
                            {'speaker': 'NARRATOR', 'text': 'Line B', 'instruct': 'Calm.'},
                        ]).encode()},
                        None,
                    )
            self.assertEqual([], AudioTakeHistory(root).list_retired_bundles())
            if (root / RETIRED_HISTORY_DIR).exists():
                self.assertEqual([], [p for p in (root / RETIRED_HISTORY_DIR).iterdir() if p.name.startswith('.pending-')])
            # Also verify script_publication sets reason='script_publication' and book_label
            with reuse_book_state(str(root)):
                ssb._apply_active_publication_locked(
                    str(root),
                    {'annotated_script.json': json.dumps([
                        {'speaker': 'NARRATOR', 'text': 'Line B', 'instruct': 'Calm.'},
                    ]).encode()},
                    None,
                )
            pub_bundles = AudioTakeHistory(root).list_retired_bundles()
            self.assertEqual(1, len(pub_bundles))
            self.assertEqual('script_publication', pub_bundles[0]['reason'])
            self.assertEqual('b1', pub_bundles[0]['book_label'])

    def test_source_change_via_apply_book_input_selection_archives_retired_takes(self):
        from book_state_transaction import apply_book_input_selection, get_book_operation_token
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            root.mkdir()
            src1 = Path(tmp) / 'book1.txt'
            src2 = Path(tmp) / 'book2.txt'
            src1.write_text('Chapter 1.\nHello world.', encoding='utf-8')
            src2.write_text('Chapter 1.\nCompletely different source.', encoding='utf-8')
            (root / 'state.json').write_text(json.dumps({
                'active_book_id': 'book1',
                'book_generation': 'gen-src1',
                'input_file_path': str(src1),
            }), encoding='utf-8')
            old_token = get_book_operation_token(str(root))
            wav = root / 'audio' / 'chunk_src1.wav'
            _write_wav(wav, freq=420.0)
            (root / 'chunks.json').write_text(json.dumps([
                {'id': 0, 'uid': 'uid-src1', 'status': 'done',
                 'audio_path': 'audio/chunk_src1.wav', 'text': 'Hello world.',
                 'speaker': 'NARRATOR', 'take': 1, 'audio_revision': 'r1'},
            ]), encoding='utf-8')

            new_token = apply_book_input_selection(str(root), str(src2), 'book2')
            self.assertNotEqual(old_token, new_token)
            history = AudioTakeHistory(root)
            bundles = history.list_retired_bundles()
            self.assertEqual(1, len(bundles))
            self.assertEqual('source_change', bundles[0]['reason'])
            self.assertEqual(old_token, bundles[0]['book_token'])
            self.assertEqual('book1', bundles[0]['book_label'])
            self.assertEqual(['uid-src1'], [r['uid'] for r in bundles[0]['records']])

    def test_retired_lock_symlink_outside_root_is_refused_without_creating_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            outside = Path(tmp) / 'outside'
            root.mkdir()
            outside.mkdir()
            wav = root / 'audio' / 'chunk_lock.wav'
            _write_wav(wav, freq=430.0)
            retired_dir = root / RETIRED_HISTORY_DIR
            retired_dir.mkdir()
            secret_target = outside / 'outside_secret.txt'
            (retired_dir / '.retired_history.lock').symlink_to(secret_target)
            history = AudioTakeHistory(root)
            with self.assertRaises(ValueError):
                history.archive_retired_takes(
                    [{'uid': 'u-lock', 'status': 'done', 'audio_path': 'audio/chunk_lock.wav',
                      'text': 'Line.', 'speaker': 'NARRATOR', 'take': 1}],
                    'a' * 64,
                )
            self.assertFalse(secret_target.exists())
            # Hardlink at .retired_history.lock must also be refused
            (retired_dir / '.retired_history.lock').unlink()
            other_file = root / 'other_lock_file.txt'
            other_file.write_text('x', encoding='utf-8')
            os.link(other_file, retired_dir / '.retired_history.lock')
            with self.assertRaises(ValueError):
                history.archive_retired_takes(
                    [{'uid': 'u-lock', 'status': 'done', 'audio_path': 'audio/chunk_lock.wav',
                      'text': 'Line.', 'speaker': 'NARRATOR', 'take': 1}],
                    'a' * 64,
                )

    def test_oversized_or_unserializable_row_does_not_abort_valid_takes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            root.mkdir()
            wav1 = root / 'audio' / 'good.wav'
            wav2 = root / 'audio' / 'huge.wav'
            _write_wav(wav1, freq=410.0)
            _write_wav(wav2, freq=450.0)
            history = AudioTakeHistory(root)
            bundle = history.archive_retired_takes(
                [
                    {'uid': 'good-row', 'status': 'done', 'audio_path': 'audio/good.wav',
                     'text': 'Short valid line.', 'speaker': 'NARRATOR', 'take': 2,
                     'audio_revision': 'rev-good', 'instruct': 'Warm.'},
                    {'uid': 'huge-text-row', 'status': 'done', 'audio_path': 'audio/huge.wav',
                     'text': 'X' * 150000, 'speaker': 'S' * 1000, 'take': 'bad-take',
                     'audio_revision': 'R' * 1000},
                ],
                'b' * 64,
                book_label='mixed',
                reason='book_load',
            )
            self.assertIsNotNone(bundle)
            uids = {r['uid'] for r in bundle['records']}
            self.assertIn('good-row', uids)
            self.assertIn('huge-text-row', uids)
            huge_rec = [r for r in bundle['records'] if r['uid'] == 'huge-text-row'][0]
            self.assertLessEqual(len(huge_rec['text']), 4096)
            self.assertLessEqual(len(huge_rec['speaker']), 256)
            # Also verify normal take preserves get_captured_take metadata (kills M24)
            # and fallback metadata bounds raw text/speaker in manifest.json
            manifest = json.loads((root / RETIRED_HISTORY_DIR / bundle['bundle_id'] / 'manifest.json').read_text())
            good_raw = [r for r in manifest['records'] if r['uid'] == 'good-row'][0]
            self.assertNotEqual('retired book-change snapshot', good_raw['captured'].get('provenance'))
            self.assertEqual(2, good_raw['captured'].get('take'))
            huge_raw = [r for r in manifest['records'] if r['uid'] == 'huge-text-row'][0]
            self.assertLessEqual(len(huge_raw['captured']['text']), 4096)
            self.assertLessEqual(len(huge_raw['captured']['speaker']), 256)

    def test_manifest_fsync_failure_does_not_double_close_fd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            root.mkdir()
            wav = root / 'audio' / 'fsync.wav'
            _write_wav(wav, freq=460.0)
            history = AudioTakeHistory(root)
            real_open = os.open
            real_fsync = os.fsync
            real_close = os.close
            real_rmtree = shutil.rmtree
            manifest_fds = set()
            explicit_close_calls = []

            def tracking_open(path, *args, **kwargs):
                fd = real_open(path, *args, **kwargs)
                if str(path).endswith('manifest.json'):
                    manifest_fds.add(fd)
                return fd

            def failing_fsync(fd):
                if fd in manifest_fds:
                    raise OSError('simulated manifest fsync failure')
                return real_fsync(fd)

            def tracking_close(fd):
                if fd in manifest_fds:
                    explicit_close_calls.append(fd)
                return real_close(fd)

            def tracking_rmtree(*args, **kwargs):
                manifest_fds.clear()
                return real_rmtree(*args, **kwargs)

            with patch('audio_take_history.os.open', side_effect=tracking_open), \
                 patch('audio_take_history.os.fsync', side_effect=failing_fsync), \
                 patch('audio_take_history.os.close', side_effect=tracking_close), \
                 patch('audio_take_history.shutil.rmtree', side_effect=tracking_rmtree):
                with self.assertRaises(OSError):
                    history.archive_retired_takes(
                        [{'uid': 'u-fsync', 'status': 'done', 'audio_path': 'audio/fsync.wav',
                          'text': 'Hello.', 'speaker': 'NARRATOR', 'take': 1}],
                        'c' * 64,
                    )
            self.assertEqual([], explicit_close_calls)

    def test_staging_failure_aborts_before_deleting_chunks_and_staged_exists_before_commit(self):
        from book_state_transaction import apply_book_input_selection, get_book_operation_token
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            scripts = Path(tmp) / 'scripts'
            root.mkdir()
            scripts.mkdir()
            src1 = Path(tmp) / 'a.txt'
            src2 = Path(tmp) / 'b.txt'
            src1.write_text('Book A.', encoding='utf-8')
            src2.write_text('Book B.', encoding='utf-8')
            (root / 'state.json').write_text(json.dumps({
                'active_book_id': 'bookA',
                'book_generation': 'genA',
                'input_file_path': str(src1),
            }), encoding='utf-8')
            wav = root / 'audio' / 'c0.wav'
            _write_wav(wav, freq=470.0)
            chunks_payload = json.dumps([
                {'id': 0, 'uid': 'u-stage', 'status': 'done',
                 'audio_path': 'audio/c0.wav', 'text': 'Line.', 'speaker': 'NARRATOR', 'take': 1},
            ])
            (root / 'chunks.json').write_text(chunks_payload, encoding='utf-8')
            (scripts / 'bookB.json').write_text(json.dumps([
                {'speaker': 'NARRATOR', 'text': 'New book line.', 'instruct': 'Calm.'},
            ]), encoding='utf-8')

            # 1. Staging failure during book load refuses with 409 and preserves chunks.json
            app = FastAPI()
            app.include_router(scripts_library.router)
            with TestClient(app) as client, \
                 patch.object(core, 'DATA_DIR', str(root)), \
                 patch.object(scripts_library, 'DATA_DIR', str(root)), \
                 patch.object(scripts_library, 'SCRIPTS_DIR', str(scripts)), \
                 patch.object(scripts_library, 'SCRIPT_PATH', str(root / 'annotated_script.json')), \
                 patch.object(scripts_library, 'CHUNKS_PATH', str(root / 'chunks.json')), \
                 patch.object(scripts_library, 'VOICE_CONFIG_PATH', str(root / 'voice_config.json')), \
                 patch.object(AudioTakeHistory, 'stage_retired_takes', side_effect=OSError('disk full')):
                resp = client.post('/api/scripts/load', json={'name': 'bookB'})
            self.assertEqual(409, resp.status_code, resp.text)
            self.assertTrue((root / 'chunks.json').exists())

            # 2. Staging failure during apply_book_input_selection aborts before deleting chunks.json
            with patch.object(AudioTakeHistory, 'stage_retired_takes', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    apply_book_input_selection(str(root), str(src2), 'bookB')
            self.assertTrue((root / 'chunks.json').exists())

            # 3. On normal commit, .pending-<bundle_id> with manifest.json is already on disk BEFORE apply_book_state_locked
            seen_pending = []
            def _check_before_pub():
                retired_dir = root / RETIRED_HISTORY_DIR
                pending_dirs = [p for p in retired_dir.iterdir() if p.name.startswith('.pending-')]
                seen_pending.extend(p.name for p in pending_dirs if (p / 'manifest.json').is_file())
            apply_book_input_selection(str(root), str(src2), 'bookB', before_publication=_check_before_pub)
            self.assertEqual(1, len(seen_pending))
            self.assertEqual(1, len(AudioTakeHistory(root).list_retired_bundles()))

    def test_512_old_bundles_do_not_hide_newest_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            root.mkdir()
            retired_dir = root / RETIRED_HISTORY_DIR
            retired_dir.mkdir()
            token = 'd' * 64
            for i in range(512):
                bid = f'{i:032x}'
                bdir = retired_dir / bid
                bdir.mkdir()
                (bdir / 'manifest.json').write_text(json.dumps({
                    'version': 1, 'bundle_id': bid, 'read_only': True,
                    'created': 100.0 + i, 'reason': 'book_load',
                    'book_token': token, 'book_label': f'old-{i}', 'records': [],
                }), encoding='utf-8')
            newest_bid = 'f' * 32
            newest_dir = retired_dir / newest_bid
            newest_dir.mkdir()
            (newest_dir / 'manifest.json').write_text(json.dumps({
                'version': 1, 'bundle_id': newest_bid, 'read_only': True,
                'created': 9999999999.0, 'reason': 'book_load',
                'book_token': token, 'book_label': 'newest',
                'records': [{
                    'version': 'e' * 32, 'bundle_id': newest_bid, 'book_token': token,
                    'book_label': 'newest', 'uid': 'u-newest', 'sha256': '1' * 64,
                    'bytes': 1234, 'suffix': '.wav', 'state': 'retired',
                    'read_only': True, 'protected': True, 'created': 9999999999.0,
                    'captured': {'text': 'Newest', 'speaker': 'N'}, 'take': 1,
                    'audio_revision': 'r1',
                    'shape': {'frames': 100, 'sample_rate': 24000, 'channels': 1},
                }],
            }), encoding='utf-8')
            history = AudioTakeHistory(root)
            loaded = history._load_retired_bundles()
            self.assertEqual(512, len(loaded))
            self.assertFalse(any(doc['bundle_id'] == '0' * 32 for _, doc in loaded))
            bundles = history.list_retired_bundles()
            self.assertTrue(any(b['bundle_id'] == newest_bid for b in bundles))
            # Also archive a fresh real bundle and confirm monotonic timestamp prefix + visibility
            wav = root / 'audio' / 'fresh.wav'
            _write_wav(wav, freq=480.0)
            created_bundle = history.archive_retired_takes(
                [{'uid': 'u-fresh', 'status': 'done', 'audio_path': 'audio/fresh.wav',
                  'text': 'Fresh.', 'speaker': 'N', 'take': 1}],
                token,
            )
            self.assertIsNotNone(created_bundle)
            bundles_after = history.list_retired_bundles()
            self.assertTrue(any(b['bundle_id'] == created_bundle['bundle_id'] for b in bundles_after))

    def test_list_ordering_pagination_multibook_filter_and_find_retired_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            root.mkdir()
            wav = root / 'audio' / 'multi.wav'
            _write_wav(wav, freq=490.0)
            history = AudioTakeHistory(root)
            token_a = 'a' * 64
            token_b = 'b' * 64
            # Archive 52 takes in book A (older), then 1 take in book B (newer)
            rows_a = [
                {'uid': f'uid-a-{i}', 'status': 'done', 'audio_path': 'audio/multi.wav',
                 'text': f'Line {i}', 'speaker': 'NARRATOR', 'take': 1}
                for i in range(52)
            ]
            with patch('audio_take_history.time.time', return_value=1700000100.0):
                bundle_a = history.archive_retired_takes(rows_a, token_a, book_label='Book A')
            with patch('audio_take_history.time.time', return_value=1700000200.0):
                bundle_b = history.archive_retired_takes(
                    [{'uid': 'uid-b-0', 'status': 'done', 'audio_path': 'audio/multi.wav',
                      'text': 'Line B', 'speaker': 'NARRATOR', 'take': 1}],
                    token_b, book_label='Book B',
                )
            # 1. Descending order across combined list (kills M20)
            page1 = history.list()
            self.assertEqual(53, page1['total'])
            self.assertEqual(50, len(page1['records']))
            self.assertEqual(50, page1['next_offset'])  # kills M21
            self.assertEqual('uid-b-0', page1['records'][0]['uid'])
            self.assertGreater(page1['records'][0]['created'], page1['records'][1]['created'])
            page2 = history.list(offset=50)
            self.assertEqual(3, len(page2['records']))
            self.assertIsNone(page2['next_offset'])

            # 2. Multi-book filter skips newer non-matching bundle B and still finds older A (kills M22)
            only_a = history.list(book_token=token_a)
            self.assertEqual(52, only_a['total'])
            self.assertEqual(50, only_a['next_offset'])
            self.assertEqual(1, len(history.list_retired_bundles(book_token=token_a)))
            self.assertEqual(1, len(history.list_retired_bundles(uid='uid-a-0')))

            # 3. _find_retired rejects malformed version / sha256
            self.assertEqual((None, None), history._find_retired('not-hex', 'a' * 64))
            self.assertEqual((None, None), history._find_retired('a' * 32, 'not-hex'))
            self.assertEqual((None, None), history._find_retired(123, 'a' * 64))
            self.assertEqual((None, None), history._find_retired('a' * 32, None))

            # 4. N1: change() calls _find_retired outside self._locked()
            rec_b = bundle_b['records'][0]
            in_lock = [False]
            real_locked = history._locked
            from contextlib import contextmanager
            @contextmanager
            def tracking_locked(*args, **kwargs):
                in_lock[0] = True
                try:
                    with real_locked(*args, **kwargs) as doc:
                        yield doc
                finally:
                    in_lock[0] = False
            real_find_retired = history._find_retired
            lock_state_during_find = []
            def tracking_find_retired(*args, **kwargs):
                lock_state_during_find.append(in_lock[0])
                return real_find_retired(*args, **kwargs)
            with patch.object(history, '_locked', side_effect=tracking_locked), \
                 patch.object(history, '_find_retired', side_effect=tracking_find_retired):
                with self.assertRaisesRegex(ValueError, 'read-only'):
                    history.change(rec_b['version'], rec_b['sha256'], 'delete', lambda _p: False)
            self.assertEqual([False], lock_state_during_find)

            # 5. N2: take_restoration._get_record reports read-only retired message for same-book retired take
            import take_restoration
            from types import SimpleNamespace
            req_same = SimpleNamespace(
                version=rec_b['version'], sha256=rec_b['sha256'],
                source_book_token=token_b, expected_uid='uid-b-0',
            )
            with self.assertRaisesRegex(ValueError, 'read-only'):
                take_restoration._get_record(history, req_same)
            req_other = SimpleNamespace(
                version=rec_b['version'], sha256=rec_b['sha256'],
                source_book_token=token_a, expected_uid='uid-b-0',
            )
            with self.assertRaisesRegex(ValueError, 'another book'):
                take_restoration._get_record(history, req_other)

    def test_load_script_with_malformed_prior_state_does_not_crash_or_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            scripts = Path(tmp) / 'scripts'
            root.mkdir()
            scripts.mkdir()
            (root / 'state.json').write_text('{not valid json', encoding='utf-8')
            wav = root / 'audio' / 'orphan.wav'
            _write_wav(wav, freq=500.0)
            (root / 'chunks.json').write_text(json.dumps([
                {'id': 0, 'uid': 'u-orphan', 'status': 'done',
                 'audio_path': 'audio/orphan.wav', 'text': 'Line.', 'speaker': 'N', 'take': 1},
            ]), encoding='utf-8')
            (scripts / 'fresh.json').write_text(json.dumps([
                {'speaker': 'NARRATOR', 'text': 'Fresh book.', 'instruct': 'Calm.'},
            ]), encoding='utf-8')
            app = FastAPI()
            app.include_router(scripts_library.router)
            patches = self._patch_library(root, scripts)
            for p in patches:
                p.start()
            try:
                with TestClient(app) as client:
                    resp = client.post('/api/scripts/load', json={'name': 'fresh'})
            finally:
                for p in reversed(patches):
                    p.stop()
            self.assertEqual(200, resp.status_code, resp.text)
            self.assertEqual([], AudioTakeHistory(root).list_retired_bundles())

    def test_hf_survivor_boundaries_and_rollback_invariants(self):
        """Kill non-equivalent HF mutation survivors across validation, bounds, staging, and filtering."""
        from book_state_transaction import apply_book_input_selection
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            root.mkdir()
            wav1 = root / 'audio' / 's1.wav'
            wav2 = root / 'audio' / 's2.wav'
            _write_wav(wav1, freq=410.0)
            _write_wav(wav2, freq=460.0)
            history = AudioTakeHistory(root)

            # 1. Monotonic bundle_id timestamp prefix + safe_label[:256] + safe_reason[:64] + default reason
            fixed_ts = 1700001234.5
            with patch('audio_take_history.time.time', return_value=fixed_ts):
                b_default = history.archive_retired_takes(
                    [{'uid': 'u-def', 'status': 'done', 'audio_path': 'audio/s1.wav',
                      'text': 'Line', 'speaker': 'N', 'take': 0, 'audio_revision': 'R' * 300}],
                    'a' * 64,
                    book_label='L' * 300,
                    reason='',
                )
            self.assertIsNotNone(b_default)
            self.assertEqual(f'{int(fixed_ts * 1_000_000):016x}', b_default['bundle_id'][:16])
            self.assertEqual(256, len(b_default['book_label']))
            self.assertEqual('book_change', b_default['reason'])
            rec0 = b_default['records'][0]
            self.assertEqual(0, rec0['take'])
            self.assertEqual(256, len(rec0['audio_revision']))

            # 2. Reason truncation to 64 + invalid take values (-1, True) sanitized to None
            b_trunc = history.archive_retired_takes(
                [
                    {'uid': 'u-neg', 'status': 'done', 'audio_path': 'audio/s1.wav',
                     'text': 'X' * 150000, 'speaker': 'S' * 400, 'take': -1, 'audio_revision': 'rev1'},
                    {'uid': 'u-bool', 'status': 'done', 'audio_path': 'audio/s2.wav',
                     'text': 'Ok', 'speaker': 'N', 'take': True, 'audio_revision': 12345},
                ],
                'b' * 64,
                reason='Z' * 100,
            )
            self.assertEqual(64, len(b_trunc['reason']))
            manifest_trunc = json.loads((root / RETIRED_HISTORY_DIR / b_trunc['bundle_id'] / 'manifest.json').read_text())
            by_uid = {r['uid']: r for r in manifest_trunc['records']}
            self.assertIsNone(by_uid['u-neg']['take'])
            self.assertEqual(4096, len(by_uid['u-neg']['captured']['text']))
            self.assertEqual(256, len(by_uid['u-neg']['captured']['speaker']))
            self.assertEqual('retired book-change snapshot', by_uid['u-neg']['captured']['provenance'])
            self.assertIsNone(by_uid['u-neg']['captured']['take'])
            self.assertEqual('rev1', by_uid['u-neg']['captured']['audio_revision'])
            self.assertIsNone(by_uid['u-bool']['take'])
            self.assertIsNone(by_uid['u-bool']['audio_revision'])

            # 3. _retired_summary forces has_restore_evidence=False even if _summary returns True
            with patch.object(AudioTakeHistory, '_summary', return_value={'has_restore_evidence': True}):
                s = AudioTakeHistory._retired_summary({'bundle_id': 'a' * 32}, {'reason': 'book_load'})
            self.assertIs(False, s['has_restore_evidence'])

            # 4. Bidirectional book_token filter & cross-book restore refusal (kills both < and > mutants)
            self.assertEqual(1, len(history.list_retired_bundles(book_token='a' * 64)))
            self.assertEqual(1, len(history.list_retired_bundles(book_token='b' * 64)))
            self.assertEqual(1, history.list(book_token='a' * 64)['total'])
            self.assertEqual(2, history.list(book_token='b' * 64)['total'])
            rec_a = b_default['records'][0]
            rec_b = b_trunc['records'][0]
            with self.assertRaisesRegex(ValueError, 'another book'):
                history.open_for_restore(rec_a['version'], rec_a['sha256'], 'b' * 64, rec_a['uid'])
            with self.assertRaisesRegex(ValueError, 'another book'):
                history.open_for_restore(rec_b['version'], rec_b['sha256'], 'a' * 64, rec_b['uid'])

            # 5. _StagedRetiredBundle commit idempotency & abort after commit preserves final_dir
            staged = history.stage_retired_takes(
                [{'uid': 'u-idem', 'status': 'done', 'audio_path': 'audio/s1.wav', 'text': 'Idem', 'speaker': 'N'}],
                'c' * 64,
            )
            self.assertIsNotNone(staged)
            first_commit = staged.commit()
            second_commit = staged.commit()
            self.assertEqual(first_commit['bundle_id'], second_commit['bundle_id'])
            staged.abort()
            self.assertTrue((root / RETIRED_HISTORY_DIR / first_commit['bundle_id']).is_dir())

            # 6. Running MAX_MANIFEST_BYTES stops cleanly after first record and unlinks excess wav
            import audio_take_history as ath_mod
            with patch.object(ath_mod, 'MAX_MANIFEST_BYTES', 1200):
                b_cap = history.archive_retired_takes(
                    [
                        {'uid': 'u-cap1', 'status': 'done', 'audio_path': 'audio/s1.wav', 'text': 'One', 'speaker': 'N'},
                        {'uid': 'u-cap2', 'status': 'done', 'audio_path': 'audio/s2.wav', 'text': 'Two', 'speaker': 'N'},
                    ],
                    'd' * 64,
                )
            self.assertIsNotNone(b_cap)
            self.assertEqual(['u-cap1'], [r['uid'] for r in b_cap['records']])
            cap_wavs = list((root / RETIRED_HISTORY_DIR / b_cap['bundle_id']).glob('*.wav'))
            self.assertEqual(1, len(cap_wavs))

            # 7. _validate_retired_manifest rejects boundary and field violations
            valid_bid = '1' * 32
            valid_rec = {
                'version': '2' * 32, 'bundle_id': valid_bid, 'book_token': '3' * 64,
                'book_label': 'B', 'uid': 'u1', 'sha256': '4' * 64, 'bytes': 10,
                'suffix': '.wav', 'state': 'retired', 'read_only': True, 'protected': True,
                'created': 0, 'captured': {}, 'take': 0, 'audio_revision': None,
                'shape': {'frames': 1, 'sample_rate': 24000, 'channels': 1},
            }
            valid_doc = {
                'version': 1, 'bundle_id': valid_bid, 'read_only': True, 'created': 0,
                'reason': 'book_load', 'book_token': '3' * 64, 'book_label': 'B',
                'records': [valid_rec],
            }
            self.assertIs(valid_doc, history._validate_retired_manifest(valid_doc, valid_bid))
            for bad_doc in (
                {**valid_doc, 'book_token': 123},
                {**valid_doc, 'book_token': 'not-hex'},
                {**valid_doc, 'book_label': 123},
                {**valid_doc, 'reason': ''},
                {**valid_doc, 'created': -1},
                {**valid_doc, 'created': 253402300800},
                {**valid_doc, 'records': [{**valid_rec, 'bundle_id': '9' * 32}]},
                {**valid_doc, 'records': [{**valid_rec, 'uid': ''}]},
                {**valid_doc, 'records': [{**valid_rec, 'uid': 'u' * 129}]},
                {**valid_doc, 'records': [{**valid_rec, 'created': -1}]},
                {**valid_doc, 'records': [{**valid_rec, 'bytes': 0}]},
            ):
                with self.assertRaises(ValueError):
                    history._validate_retired_manifest(bad_doc, valid_bid)

            # 8. apply_book_input_selection: legacy uid backfill + rollback cleanup on commit error
            root2 = Path(tmp) / 'data2'
            root2.mkdir()
            s1, s2 = Path(tmp) / 'leg1.txt', Path(tmp) / 'leg2.txt'
            s1.write_text('Legacy 1.', encoding='utf-8')
            s2.write_text('Legacy 2.', encoding='utf-8')
            (root2 / 'state.json').write_text(json.dumps({
                'active_book_id': 'leg1', 'book_generation': 'gleg', 'input_file_path': str(s1),
            }), encoding='utf-8')
            _write_wav(root2 / 'audio' / 'leg.wav', freq=430.0)
            # Legacy chunk row without 'uid'
            (root2 / 'chunks.json').write_text(json.dumps([
                {'id': 0, 'status': 'done', 'audio_path': 'audio/leg.wav', 'text': 'Legacy line.', 'speaker': 'N'},
            ]), encoding='utf-8')
            with patch('book_state_transaction.apply_book_state_locked', side_effect=OSError('commit boom')):
                with self.assertRaises(OSError):
                    apply_book_input_selection(str(root2), str(s2), 'leg2')
            self.assertEqual([], AudioTakeHistory(root2).list_retired_bundles())
            if (root2 / RETIRED_HISTORY_DIR).exists():
                self.assertEqual([], [p for p in (root2 / RETIRED_HISTORY_DIR).iterdir() if p.name.startswith('.pending-')])
            # Succeeding switch archives the legacy row cleanly
            apply_book_input_selection(str(root2), str(s2), 'leg2')
            self.assertEqual(1, len(AudioTakeHistory(root2).list_retired_bundles()))

            # 9. _apply_active_publication_locked forwards before_replace while .pending-<id> is staged
            root3 = Path(tmp) / 'data3'
            root3.mkdir()
            (root3 / 'state.json').write_text(json.dumps({
                'active_book_id': 'pub3', 'book_generation': 'g3',
            }), encoding='utf-8')
            _write_wav(root3 / 'audio' / 'p3.wav', freq=440.0)
            (root3 / 'chunks.json').write_text(json.dumps([
                {'id': 0, 'uid': 'u-p3', 'status': 'done', 'audio_path': 'audio/p3.wav',
                 'text': 'Old', 'speaker': 'N', 'take': 1},
            ]), encoding='utf-8')
            before_seen = []
            with reuse_book_state(str(root3)):
                ssb._apply_active_publication_locked(
                    str(root3),
                    {'annotated_script.json': json.dumps([
                        {'speaker': 'N', 'text': 'New', 'instruct': 'Calm.'},
                    ]).encode()},
                    None,
                    before_replace=lambda: before_seen.append(
                        len([p for p in (root3 / RETIRED_HISTORY_DIR).iterdir() if p.name.startswith('.pending-')])
                    ),
                )
            self.assertTrue(before_seen)
            self.assertTrue(all(n == 1 for n in before_seen))
            self.assertEqual(1, len(AudioTakeHistory(root3).list_retired_bundles()))

    def test_ensure_book_state_recovers_committed_and_aborted_pending_retired_bundles(self):
        from book_state_transaction import apply_book_input_selection, ensure_book_state
        # Case 1: commit fails after book switch -> next ensure_book_state commits pending bundle.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_bytes = _write_wav(root / 'voicelines' / 'one.wav')
            (root / 'first.txt').write_text('Chapter 1.\nFirst story.', encoding='utf-8')
            (root / 'second.txt').write_text('Chapter 1.\nSecond story.', encoding='utf-8')
            (root / 'state.json').write_text(json.dumps({
                'active_book_id': 'first', 'book_generation': 'g1',
                'input_file_path': str(root / 'first.txt'),
            }), encoding='utf-8')
            (root / 'chunks.json').write_text(json.dumps([{
                'id': 0, 'uid': 'u0', 'status': 'done', 'take': 1,
                'audio_path': 'voicelines/one.wav', 'audio_revision': 'r0',
                'text': 'Line one.', 'speaker': 'NARRATOR',
            }]), encoding='utf-8')
            with patch('audio_take_history._StagedRetiredBundle.commit', side_effect=OSError('simulated crash')):
                apply_book_input_selection(str(root), str(root / 'second.txt'), 'second')
            pending = list((root / RETIRED_HISTORY_DIR).glob('.pending-*'))
            self.assertEqual(1, len(pending))
            self.assertEqual([], AudioTakeHistory(root).list_retired_bundles())
            # recover=False must leave pending untouched.
            with ensure_book_state(str(root), recover=False):
                pass
            self.assertEqual(1, len(list((root / RETIRED_HISTORY_DIR).glob('.pending-*'))))
            # recover=True reconciles and lists the retired recording.
            with ensure_book_state(str(root), recover=True):
                pass
            self.assertEqual([], list((root / RETIRED_HISTORY_DIR).glob('.pending-*')))
            bundles = AudioTakeHistory(root).list_retired_bundles()
            self.assertEqual(1, len(bundles))
            rec = bundles[0]['records'][0]
            self.assertEqual('u0', rec['uid'])
            stream, _, _ = AudioTakeHistory(root).open(rec['version'], rec['sha256'], uid='u0')
            with stream:
                self.assertEqual(wav_bytes, stream.read())

        # Case 2: crash before book save (old book still active with matching bytes) -> discard duplicate.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_bytes = _write_wav(root / 'voicelines' / 'one.wav')
            (root / 'first.txt').write_text('Chapter 1.\nFirst story.', encoding='utf-8')
            (root / 'state.json').write_text(json.dumps({
                'active_book_id': 'first', 'book_generation': 'g1',
                'input_file_path': str(root / 'first.txt'),
            }), encoding='utf-8')
            rows = [{
                'id': 0, 'uid': 'u0', 'status': 'done', 'take': 1,
                'audio_path': 'voicelines/one.wav', 'audio_revision': 'r0',
                'text': 'Line one.', 'speaker': 'NARRATOR',
            }]
            (root / 'chunks.json').write_text(json.dumps(rows), encoding='utf-8')
            token = get_book_operation_token(str(root))
            staged = AudioTakeHistory(root).stage_retired_takes(rows, token, book_label='first', reason='source_change')
            self.assertIsNotNone(staged)
            with ensure_book_state(str(root), recover=True):
                pass
            self.assertEqual([], list((root / RETIRED_HISTORY_DIR).glob('.pending-*')))
            self.assertEqual([], AudioTakeHistory(root).list_retired_bundles())
            self.assertEqual(wav_bytes, (root / 'voicelines' / 'one.wav').read_bytes())

        # Case 3: same-book script publication replaced chunks.json before commit -> keep retired bundle.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_wav(root / 'voicelines' / 'one.wav')
            (root / 'first.txt').write_text('Chapter 1.\nFirst story.', encoding='utf-8')
            (root / 'state.json').write_text(json.dumps({
                'active_book_id': 'first', 'book_generation': 'g1',
                'input_file_path': str(root / 'first.txt'),
            }), encoding='utf-8')
            rows = [{
                'id': 0, 'uid': 'u0', 'status': 'done', 'take': 1,
                'audio_path': 'voicelines/one.wav', 'audio_revision': 'r0',
                'text': 'Line one.', 'speaker': 'NARRATOR',
            }]
            (root / 'chunks.json').write_text(json.dumps(rows), encoding='utf-8')
            token = get_book_operation_token(str(root))
            AudioTakeHistory(root).stage_retired_takes(rows, token, book_label='first', reason='script_publication')
            (root / 'chunks.json').write_text(json.dumps([{
                'id': 0, 'uid': 'u-new', 'status': 'pending', 'audio_path': None,
                'text': 'New line.', 'speaker': 'NARRATOR',
            }]), encoding='utf-8')
            with ensure_book_state(str(root), recover=True):
                pass
            self.assertEqual([], list((root / RETIRED_HISTORY_DIR).glob('.pending-*')))
            bundles = AudioTakeHistory(root).list_retired_bundles()
            self.assertEqual(['u0'], [r['uid'] for b in bundles for r in b['records']])

        # Case 4: manifestless pending bundle is removed; corrupt-WAV bundle is committed (good takes preserved); outside symlink skipped.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'project'
            root.mkdir()
            outside = Path(tmp) / 'outside_dir'
            outside.mkdir()
            sentinel = outside / 'keep.txt'
            sentinel.write_text('keep', encoding='utf-8')
            (root / 'state.json').write_text(json.dumps({'active_book_id': 'b1', 'book_generation': 'g1'}))
            bad_pending = root / RETIRED_HISTORY_DIR / ('.pending-' + 'c' * 32)
            bad_pending.mkdir(parents=True)
            _write_wav(root / 'voicelines' / 'one.wav')
            (root / 'chunks.json').write_text(json.dumps([{
                'id': 0, 'uid': 'u0', 'status': 'done', 'audio_path': 'voicelines/one.wav'}]), encoding='utf-8')
            (bad_pending / ('f' * 32 + '.wav')).write_bytes((root / 'voicelines' / 'one.wav').read_bytes()[:-9])
            tampered_rows = [{
                'id': 0, 'uid': 'u-bad', 'status': 'done', 'take': 1,
                'audio_path': 'voicelines/bad.wav', 'text': 'Line.', 'speaker': 'NARRATOR',
            }]
            _write_wav(root / 'voicelines' / 'bad.wav')
            staged_bad = AudioTakeHistory(root).stage_retired_takes(
                tampered_rows, 'd' * 64, book_label='b', reason='book_load')
            audio_files = [p for p in staged_bad.staging.iterdir() if p.suffix == '.wav']
            audio_files[0].write_bytes(b'corrupted-bytes')
            symlink_pending = root / RETIRED_HISTORY_DIR / ('.pending-' + 'e' * 32)
            symlink_created = False
            try:
                os.symlink(outside, symlink_pending, target_is_directory=True)
                symlink_created = True
            except OSError:
                pass
            with ensure_book_state(str(root), recover=True):
                pass
            self.assertFalse(bad_pending.exists())
            self.assertFalse(staged_bad.staging.exists())
            self.assertEqual(1, len(AudioTakeHistory(root).list_retired_bundles()))
            self.assertTrue(sentinel.exists())
            if symlink_created:
                self.assertTrue(os.path.lexists(symlink_pending))

    def _write_pending_of_three(self, root, *, switch, book_token_override=None):
        """Three finished takes; the copy is staged and the app dies. switch: the new book is saved."""
        from book_state_transaction import apply_book_input_selection
        for number in range(3):
            _write_wav(root / 'voicelines' / f'{number}.wav')
            path = root / 'voicelines' / f'{number}.wav'
            path.write_bytes(path.read_bytes()[:-2] + bytes([number, 1]))
        for name in ('first', 'second'):
            (root / f'{name}.txt').write_text(f'Chapter 1.\nThe {name} story.', encoding='utf-8')
        (root / 'state.json').write_text(json.dumps({
            'active_book_id': 'first', 'book_generation': 'g1', 'input_file_path': str(root / 'first.txt'),
        }), encoding='utf-8')
        rows = [{'id': n, 'uid': f'u{n}', 'status': 'done', 'take': 1, 'audio_path': f'voicelines/{n}.wav',
                 'audio_revision': f'r{n}', 'text': f'Line {n}.', 'speaker': 'NARRATOR'} for n in range(3)]
        (root / 'chunks.json').write_text(json.dumps(rows), encoding='utf-8')
        if switch:
            with patch('audio_take_history._StagedRetiredBundle.commit', side_effect=OSError('simulated crash')):
                apply_book_input_selection(str(root), str(root / 'second.txt'), 'second')
        else:
            token = book_token_override or get_book_operation_token(str(root))
            AudioTakeHistory(root).stage_retired_takes(rows, token, reason='source_change')
        return next((root / RETIRED_HISTORY_DIR).glob('.pending-*'))

    def _get_playable_uids(self, root):
        found = set()
        for bundle in AudioTakeHistory(root).list_retired_bundles():
            for row in bundle['records']:
                try:
                    AudioTakeHistory(root).open(row['version'], row['sha256'], uid=row['uid'])[0].close()
                except (OSError, ValueError, FileNotFoundError):
                    continue
                found.add(row['uid'])
        return found

    def test_recovery_never_deletes_the_good_takes_of_a_disturbed_bundle(self):
        import audio_take_history
        from book_state_transaction import ensure_book_state
        real, failed = audio_take_history._open_regular, []

        def fail_once(path, *args, **kwargs):
            if '.pending-' in str(path) and not failed:
                failed.append(path)
                raise PermissionError(13, 'in use by another program')
            return real(path, *args, **kwargs)

        def first(folder):
            return sorted(folder.glob('*.wav'))[0]

        cases = {
            'one take is damaged': (lambda folder: first(folder).write_bytes(b'x'), 2),
            'one take is missing': (lambda folder: first(folder).unlink(), 2),
            'the file manager left a file': (lambda folder: (folder / 'desktop.ini').write_bytes(b'x'), 3),
            'one read fails once': (None, 3),
        }
        for label, (disturb, playable) in cases.items():
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = self._write_pending_of_three(root, switch=True)
                if disturb:
                    disturb(folder)
                    with ensure_book_state(str(root)):
                        pass
                else:
                    with patch.object(audio_take_history, '_open_regular', fail_once), ensure_book_state(str(root)):
                        pass
                    self.assertEqual(1, len(failed))
                with ensure_book_state(str(root)):
                    pass
                self.assertEqual(playable, len(self._get_playable_uids(root)))

        # Unreadable/truncated manifest keeps the folder hidden on disk without deleting audio.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self._write_pending_of_three(root, switch=True)
            (folder / 'manifest.json').write_bytes(b'{cut')
            with ensure_book_state(str(root)):
                pass
            self.assertTrue(folder.exists())
            self.assertEqual(3, len(list(folder.glob('*.wav'))))

    def test_a_duplicate_is_discarded_only_while_every_take_is_live_and_identical(self):
        from book_state_transaction import ensure_book_state

        def change_row(root, old, new):
            path = root / 'chunks.json'
            path.write_text(path.read_text(encoding='utf-8').replace(old, new, 1), encoding='utf-8')

        def duplicate_uid_rows(root):
            path = root / 'chunks.json'
            rows = json.loads(path.read_text(encoding='utf-8'))
            # Put a pending row with the same uid first, then the matching done row second.
            rows.insert(0, {**rows[0], 'status': 'pending', 'audio_path': None})
            path.write_text(json.dumps(rows), encoding='utf-8')

        cases = {
            'unchanged': (lambda root: None, None, 0),
            'same size, other content': (lambda root: (root / 'voicelines/1.wav').write_bytes(
                (root / 'voicelines/1.wav').read_bytes()[:-1] + b'\x07'), None, 3),
            'live file is gone': (lambda root: (root / 'voicelines/1.wav').unlink(), None, 3),
            'line is pending again': (lambda root: change_row(root, '"done"', '"pending"'), None, 3),
            'line points to another take': (lambda root: change_row(root, 'voicelines/1.wav', 'voicelines/2.wav'), None, 3),
            'chunks.json is damaged': (lambda root: (root / 'chunks.json').write_text('{', encoding='utf-8'), None, 3),
            'different book token with identical live files': (lambda root: None, 'a' * 64, 3),
            # Every byte is still live, so there is no old take to list.
            'duplicate uid in chunks.json': (duplicate_uid_rows, None, 0),
        }
        for label, (change, token_override, playable) in cases.items():
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._write_pending_of_three(root, switch=False, book_token_override=token_override)
                change(root)
                with ensure_book_state(str(root)):
                    pass
                self.assertEqual([], list((root / RETIRED_HISTORY_DIR).glob('.pending-*')))
                self.assertEqual(playable, len(self._get_playable_uids(root)))

    def test_recovery_defends_against_read_errors_late_manifest_wav_race_target_collision_and_rename_lock(self):
        import errno
        import audio_take_history
        from book_state_transaction import ensure_book_state

        # 1. Reading directory/manifest fails with EACCES -> never mistaken for missing manifest.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self._write_pending_of_three(root, switch=True)
            real_lstat = os.lstat

            def deny_manifest(path, *args, **kwargs):
                if str(path).endswith('manifest.json'):
                    raise PermissionError(errno.EACCES, 'denied')
                return real_lstat(path, *args, **kwargs)

            with patch.object(audio_take_history, '_open_regular', side_effect=PermissionError(errno.EACCES, 'denied')), \
                 patch('os.lstat', deny_manifest):
                self.assertFalse(audio_take_history.AudioTakeHistory._is_manifest_confirmed_missing(folder))
                with ensure_book_state(str(root)):
                    pass
            self.assertEqual(3, len(list(folder.glob('*.wav'))))
            with ensure_book_state(str(root)):
                pass
            self.assertEqual(3, len(self._get_playable_uids(root)))

        # 2. Manifest appears after initial ENOENT, right before first unlink -> abort removal.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self._write_pending_of_three(root, switch=False)
            saved_manifest = (folder / 'manifest.json').read_bytes()
            (folder / 'manifest.json').unlink()
            real_missing = audio_take_history.AudioTakeHistory._is_manifest_confirmed_missing

            def appear_late(pending_dir):
                missing = real_missing(pending_dir)
                (pending_dir / 'manifest.json').write_bytes(saved_manifest)
                return missing

            with patch.object(audio_take_history.AudioTakeHistory, '_is_manifest_confirmed_missing', staticmethod(appear_late)):
                with ensure_book_state(str(root)):
                    pass
            self.assertTrue((folder / 'manifest.json').exists())
            self.assertEqual(3, len(list(folder.glob('*.wav'))))

        # 3. Live WAV mutates between duplicate check and unlink -> abort removal, keep manifest and audio.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self._write_pending_of_three(root, switch=False)
            real_sources = audio_take_history.AudioTakeHistory._get_live_sources

            def mutate_before_unlink(children, base, rows):
                proof = real_sources(children, base, rows)
                live = root / 'voicelines/1.wav'
                raw = live.read_bytes()
                live.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))
                return proof

            with patch.object(audio_take_history.AudioTakeHistory, '_get_live_sources', staticmethod(mutate_before_unlink)):
                with ensure_book_state(str(root)):
                    pass
            self.assertTrue(folder.exists() and (folder / 'manifest.json').exists())
            with ensure_book_state(str(root)):
                pass
            self.assertIn('u1', self._get_playable_uids(root))

        # 4. Existing target directory (even empty, which POSIX os.replace would overwrite) -> skipped.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self._write_pending_of_three(root, switch=True)
            bundle_id = folder.name.removeprefix('.pending-')
            existing_target = root / RETIRED_HISTORY_DIR / bundle_id
            existing_target.mkdir()
            with ensure_book_state(str(root)):
                pass
            self.assertEqual([], list(existing_target.iterdir()))
            self.assertTrue(folder.exists())

        # 5. Rename fails with Windows share lock -> tried once a minute, commits after that, syncs dir.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_pending_of_three(root, switch=True)
            real_replace = os.replace
            attempts = [0]

            def locked_replace(src, dst, *args, **kwargs):
                if '.pending-' in str(src):
                    attempts[0] += 1
                    raise PermissionError(13, 'in use')
                return real_replace(src, dst, *args, **kwargs)

            with patch('os.replace', locked_replace):
                for _ in range(4):
                    with ensure_book_state(str(root)):
                        pass
            self.assertEqual(1, attempts[0])
            audio_take_history._DEFERRED_PENDING.clear()
            with patch.object(audio_take_history, 'sync_adapter_directory', wraps=audio_take_history.sync_adapter_directory) as sync_spy:
                with ensure_book_state(str(root)):
                    pass
                self.assertTrue(any(RETIRED_HISTORY_DIR in str(call.args[0]) for call in sync_spy.call_args_list))
            self.assertEqual(3, len(self._get_playable_uids(root)))

    def test_a_bundle_without_manifest_is_removed_only_while_live_takes_hold_its_audio(self):
        """A backup or sync tool can put the recordings back before manifest.json."""
        import audio_take_history
        from book_state_transaction import ensure_book_state

        def recover(root):
            with ensure_book_state(str(root)):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self._write_pending_of_three(root, switch=True)
            manifest = (folder / 'manifest.json').read_bytes()
            (folder / 'manifest.json').unlink()
            for wav in (root / 'voicelines').glob('*.wav'):
                wav.unlink()
            recover(root)
            self.assertEqual(3, len(list(folder.glob('*.wav'))))
            (folder / 'manifest.json').write_bytes(manifest)
            recover(root)
            self.assertEqual(3, len(self._get_playable_uids(root)))

        # The app stopped while copying: the last copy is cut short and the book still has every take.
        for cut_files, removed in ((1, True), (2, False)):
            with self.subTest(cut_files=cut_files), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = self._write_pending_of_three(root, switch=False)
                (folder / 'manifest.json').unlink()
                for wav in sorted(folder.glob('*.wav'))[:cut_files]:
                    wav.write_bytes(wav.read_bytes()[:-7])
                recover(root)
                self.assertEqual(not removed, folder.exists())
                self.assertEqual(3, len(list((root / 'voicelines').glob('*.wav'))))

        # One byte differs, a live take changed after the comparison, or no finished line has the audio: nothing is removed.
        for case in ('copy differs', 'live changes', 'subfolder', 'line is pending again', 'the line plays the hidden file',
                     'a second line plays the hidden file'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = self._write_pending_of_three(root, switch=False)
                (folder / 'manifest.json').unlink()
                real = audio_take_history.AudioTakeHistory._get_live_sources

                def change_after(children, base, rows, real=real, case=case):
                    proof = real(children, base, rows)
                    if case == 'live changes':
                        for wav in (base / 'voicelines').glob('*.wav'):
                            wav.write_bytes(b'other')
                    return proof

                if case == 'subfolder':
                    (folder / 'zz').mkdir()
                if case in ('line is pending again', 'the line plays the hidden file', 'a second line plays the hidden file'):
                    rows = json.loads((root / 'chunks.json').read_text(encoding='utf-8'))
                    if case == 'line is pending again':
                        rows[0]['status'] = 'pending'
                    else:
                        live = root / rows[0]['audio_path']
                        hidden = next(wav for wav in folder.glob('*.wav') if wav.read_bytes() == live.read_bytes())
                        if case == 'a second line plays the hidden file':
                            rows.append({**rows[0], 'uid': 'second'})
                        else:
                            live.unlink()
                        rows[-1 if case.startswith('a second') else 0]['audio_path'] = str(hidden.relative_to(root))
                    (root / 'chunks.json').write_text(json.dumps(rows), encoding='utf-8')
                if case == 'copy differs':
                    wav = sorted(folder.glob('*.wav'))[1]
                    wav.write_bytes(wav.read_bytes()[:-1] + b'\x77')
                with patch.object(audio_take_history.AudioTakeHistory, '_get_live_sources', staticmethod(change_after)):
                    recover(root)
                self.assertEqual(3, len(list(folder.glob('*.wav'))))

    def test_a_duplicate_bundle_is_kept_when_a_copy_changes_or_a_foreign_file_is_inside(self):
        import audio_take_history
        from book_state_transaction import ensure_book_state
        real = audio_take_history.AudioTakeHistory._get_live_sources
        for case in ('copy changes', 'foreign file'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = self._write_pending_of_three(root, switch=False)
                if case == 'foreign file':
                    (folder / 'notes.wav').write_bytes(b'mine')

                def change_copies(children, base, rows, case=case):
                    proof = real(children, base, rows)
                    for wav in children if case == 'copy changes' else ():
                        wav.write_bytes(b'edited')
                    return proof

                with patch.object(audio_take_history.AudioTakeHistory, '_get_live_sources', staticmethod(change_copies)):
                    with ensure_book_state(str(root)):
                        pass
                kept = list((root / RETIRED_HISTORY_DIR).rglob('*.wav'))
                self.assertEqual(3 if case == 'copy changes' else 4, len(kept))

    def test_a_removal_that_stops_half_way_never_lists_takes_that_cannot_play(self):
        from book_state_transaction import ensure_book_state
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self._write_pending_of_three(root, switch=False)
            real_unlink, removed = Path.unlink, []

            def held(path, *args, **kwargs):
                if path.suffix == '.wav' and '.pending-' in str(path):
                    if removed:
                        raise PermissionError(13, 'in use')
                    removed.append(path)
                return real_unlink(path, *args, **kwargs)

            with patch.object(Path, 'unlink', held), ensure_book_state(str(root)):
                pass
            self.assertEqual(1, len(removed))
            # The user makes a line again whose copy is still there (the names of the copies are random).
            kept = next(folder.glob('*.wav')).read_bytes()
            _write_wav(next(live for live in (root / 'voicelines').glob('*.wav') if live.read_bytes() == kept))
            import audio_take_history
            audio_take_history._DEFERRED_PENDING.clear()
            with ensure_book_state(str(root)):
                pass
            self.assertEqual([], AudioTakeHistory(root).list_retired_bundles())

    def test_a_live_take_that_cannot_be_read_does_not_stop_the_comparison(self):
        import audio_take_history
        from book_state_transaction import ensure_book_state
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self._write_pending_of_three(root, switch=False)
            unreadable = root / 'voicelines/0.wav'
            next(copy for copy in folder.glob('*.wav') if copy.read_bytes() == unreadable.read_bytes()).unlink()
            real_open = audio_take_history._open_regular

            def refuse(path, *args, **kwargs):
                if Path(path).name == unreadable.name:
                    raise PermissionError(13, 'in use')
                return real_open(path, *args, **kwargs)

            with patch.object(audio_take_history, '_open_regular', refuse), ensure_book_state(str(root)):
                pass
            self.assertFalse(folder.exists())
            self.assertEqual([], AudioTakeHistory(root).list_retired_bundles())

    def test_a_take_that_changes_while_its_folder_is_removed_keeps_its_copy(self):
        from book_state_transaction import ensure_book_state
        real_unlink = Path.unlink
        for has_manifest in (True, False):
            with self.subTest(has_manifest=has_manifest), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = self._write_pending_of_three(root, switch=False)
                if not has_manifest:
                    (folder / 'manifest.json').unlink()

                def change_takes(path, *args, folder=folder, root=root, **kwargs):
                    real_unlink(path, *args, **kwargs)
                    if path.parent == folder and path.suffix == '.wav':
                        for live in (root / 'voicelines').glob('*.wav'):
                            live.write_bytes(live.read_bytes()[:-1] + b'\x55')

                with patch.object(Path, 'unlink', change_takes), ensure_book_state(str(root)):
                    pass
                self.assertEqual(2, len(list(folder.glob('*.wav'))))

    def test_a_leftover_that_stays_is_compared_once_and_each_live_take_is_read_once(self):
        import audio_take_history
        from book_state_transaction import ensure_book_state
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self._write_pending_of_three(root, switch=False)
            (folder / 'manifest.json').unlink()
            last = sorted(folder.glob('*.wav'))[-1]
            last.write_bytes(last.read_bytes()[:-1] + b'\x77')     # no live take has this one
            now, opened = [1000.0], []
            real_open = audio_take_history._open_regular
            with patch.object(audio_take_history.time, 'monotonic', lambda: now[0]), \
                 patch.object(audio_take_history, '_open_regular',
                              lambda path, *a, **k: opened.append(Path(path).name) or real_open(path, *a, **k)):
                for _ in range(4):
                    with ensure_book_state(str(root)):
                        pass
                    now[0] += 61
            self.assertEqual(3, len(list(folder.glob('*.wav'))))
            self.assertEqual({'0.wav': 1, '1.wav': 1, '2.wav': 1},
                             {name: opened.count(name) for name in ('0.wav', '1.wav', '2.wav')})

    def test_a_folder_that_cannot_be_removed_waits_longer_when_the_comparison_is_slow(self):
        import audio_take_history
        from book_state_transaction import ensure_book_state
        real_sources, real_unlink = AudioTakeHistory._get_live_sources, Path.unlink
        # A manifest folder is tried twice at once, then waits. Comparing takes 0.1 s or 8 s here.
        for has_manifest, seconds, wait in ((True, 0.1, 60), (True, 8, 800), (False, 0.1, 60), (False, 8, 800)):
            with self.subTest(has_manifest=has_manifest, seconds=seconds), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = self._write_pending_of_three(root, switch=False)
                if not has_manifest:
                    (folder / 'manifest.json').unlink()
                audio_take_history._DEFERRED_PENDING.clear()
                now, compared = [1000.0], []

                def compare(children, base, rows, now=now, compared=compared, seconds=seconds):
                    now[0] += seconds
                    compared.append(now[0])
                    return real_sources(children, base, rows)

                def held(path, *args, folder=folder, **kwargs):
                    if path.parent == folder:
                        raise PermissionError(13, 'in use')
                    return real_unlink(path, *args, **kwargs)

                with patch.object(audio_take_history.time, 'monotonic', lambda now=now: now[0]), \
                     patch.object(AudioTakeHistory, '_get_live_sources', staticmethod(compare)):
                    with patch.object(Path, 'unlink', held):
                        for _ in range(3):
                            with ensure_book_state(str(root)):
                                pass
                        tries = 2 if has_manifest else 1
                        self.assertEqual(tries, len(compared))
                        now[0] += wait - 1
                        with ensure_book_state(str(root)):
                            pass
                        self.assertEqual(tries, len(compared))
                    now[0] += 2
                    with ensure_book_state(str(root)):
                        pass
                self.assertEqual(tries + 1, len(compared))
                self.assertFalse(folder.exists())

    def test_a_bundle_that_stays_is_looked_at_once_a_minute_and_never_stops_the_book(self):
        import logging
        import audio_take_history
        from book_state_transaction import ensure_book_state
        for case, mutate in (
            ('cut', lambda doc, raw: raw[:-5]),
            ('suffix list', lambda doc, raw: json.dumps({**doc, 'records': [{**doc['records'][0], 'suffix': ['.wav']}]}).encode()),
            ('suffix dict', lambda doc, raw: json.dumps({**doc, 'records': [{**doc['records'][0], 'suffix': {}}]}).encode()),
            ('bool version', lambda doc, raw: json.dumps({**doc, 'version': True}).encode()),
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = self._write_pending_of_three(root, switch=True)
                manifest = folder / 'manifest.json'
                good = manifest.read_bytes()
                manifest.write_bytes(mutate(json.loads(good), good))
                now = [1000.0]
                with patch.object(audio_take_history.time, 'monotonic', lambda now=now: now[0]), \
                     patch.object(AudioTakeHistory, '_read_pending_retired_manifest', autospec=True,
                                  side_effect=AudioTakeHistory._read_pending_retired_manifest) as reads:
                    with self.assertLogs('audio_take_history', level=logging.WARNING) as logs:
                        for _ in range(6):
                            with ensure_book_state(str(root)):
                                pass
                        # First look only; ops 2..6 skip cleanly and write no extra log lines.
                        self.assertEqual(1, reads.call_count)
                        self.assertEqual(1, len(logs.output))
                        # Even after 61s with nothing changed, still one warning line per start.
                        now[0] += 61
                        with ensure_book_state(str(root)):
                            pass
                        self.assertEqual(2, reads.call_count)
                        self.assertEqual(1, len(logs.output))
                    # Repairing the manifest on disk changes its stat signature -> commits immediately.
                    manifest.write_bytes(good)
                    with ensure_book_state(str(root)):
                        pass
                self.assertEqual(3, len(self._get_playable_uids(root)))

    def test_deferred_pending_bundle_is_skipped_in_reconcile_loop_while_another_commits(self):
        import audio_take_history
        from book_state_transaction import ensure_book_state
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kept = self._write_pending_of_three(root, switch=True)
            kept_id = kept.name.removeprefix('.pending-')
            (kept / 'manifest.json').write_bytes(b'{cut')
            now = [2000.0]
            with patch.object(audio_take_history.time, 'monotonic', lambda now=now: now[0]):
                with ensure_book_state(str(root)):
                    pass
                # Add a second, valid pending bundle beside the deferred one.
                ready_id = 'b' * 32
                ready = root / RETIRED_HISTORY_DIR / ('.pending-' + ready_id)
                ready.mkdir(parents=True)
                ver = 'a' * 32
                _write_wav(ready / f'{ver}.wav')
                wav_bytes = (ready / f'{ver}.wav').read_bytes()
                (ready / 'manifest.json').write_text(json.dumps({
                    'version': 1, 'bundle_id': ready_id, 'read_only': True,
                    'created': 100.0, 'reason': 'source_change',
                    'book_token': '1' * 64, 'book_label': 'Other',
                    'records': [{
                        'version': ver, 'bundle_id': ready_id, 'uid': 'u-ready',
                        'book_token': '1' * 64, 'sha256': hashlib.sha256(wav_bytes).hexdigest(),
                        'bytes': len(wav_bytes), 'suffix': '.wav', 'state': 'retired',
                        'read_only': True, 'protected': True, 'created': 100.0,
                        'captured': {'text': 'Hi.', 'speaker': 'NARRATOR'},
                    }],
                }), encoding='utf-8')
                seen_ids = []
                real_read = AudioTakeHistory._read_pending_retired_manifest

                def spy_read(self_hist, pending_dir, bundle_id):
                    seen_ids.append(bundle_id)
                    return real_read(self_hist, pending_dir, bundle_id)

                with patch.object(AudioTakeHistory, '_read_pending_retired_manifest', spy_read):
                    with ensure_book_state(str(root)):
                        pass
                # Deferred kept bundle was skipped inside the loop; ready bundle was committed.
                self.assertEqual([ready_id], seen_ids)
                self.assertNotIn(kept_id, seen_ids)
                self.assertEqual({'u-ready'}, self._get_playable_uids(root))

    def test_pending_recovery_errors_log_warning_and_never_stop_book(self):
        import logging
        from book_state_transaction import ensure_book_state
        for exc in (OSError('disk hiccup'), ValueError('corrupt index'), RecursionError('too deep')):
            with self.subTest(exc=type(exc).__name__), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self._write_pending_of_three(root, switch=True)
                with patch.object(AudioTakeHistory, 'reconcile_pending_retired_bundles', side_effect=exc), \
                     self.assertLogs('book_state_transaction', level=logging.WARNING) as logs:
                    with ensure_book_state(str(root)) as opened:
                        self.assertEqual(str(root.resolve()), str(opened))
                self.assertTrue(any('Retired take history recovery' in line for line in logs.output))


class ContentRepairDeadlineTests(unittest.TestCase):
    """#2752: content-repair lock deadline is 1.0 s, busy book still refuses."""

    def test_constant_is_one_second_and_busy_book_still_refuses_after_deadline(self):
        import inspect
        self.assertEqual(1.0, scripts_library.CONTENT_REPAIR_LOCK_TIMEOUT)
        self.assertEqual(0.25, inspect.signature(scripts_library._saved_mutation_admission).parameters['timeout'].default)
        rows = [{'speaker': 'NARRATOR', 'text': 'Copyright Publisher', 'instruct': ' Neutral. '},
                {'speaker': 'NARRATOR', 'text': 'The story began.', 'instruct': ' Calm. '}]
        app = FastAPI()
        app.include_router(scripts_library.router)
        with tempfile.TemporaryDirectory() as tmp, TestClient(app) as client:
            data_dir = Path(tmp) / 'data'
            root = Path(tmp) / 'scripts'
            data_dir.mkdir()
            root.mkdir()
            script = root / 'book.json'
            original = json.dumps(rows).encode()
            script.write_bytes(original)
            body = {
                'expected_sha256': hashlib.sha256(original).hexdigest(),
                'direction_changes': [{'entry_number': 1, 'expected_instruct': ' Neutral. ',
                                       'new_instruct': 'Neutral.'}],
            }
            with patch.object(core, 'DATA_DIR', str(data_dir)), \
                 patch.object(scripts_library, 'DATA_DIR', str(data_dir)), \
                 patch.object(scripts_library, 'SCRIPTS_DIR', str(root)):
                with scripts_library.ensure_book_state(str(data_dir)):
                    started = time.monotonic()
                    resp = client.post('/api/scripts/book/repair/content/apply', json=body)
                    elapsed = time.monotonic() - started
            self.assertEqual(409, resp.status_code, resp.text)
            self.assertEqual(BOOK_STATE_BUSY_DETAIL, resp.json().get('detail'))
            self.assertGreaterEqual(elapsed, 0.9)
            self.assertLess(elapsed, 3.0)
            self.assertEqual(original, script.read_bytes())

    def test_persistent_saved_book_and_script_locks_refuse_within_one_second_deadline(self):
        rows = [{'speaker': 'NARRATOR', 'text': 'Copyright Publisher', 'instruct': ' Neutral. '},
                {'speaker': 'NARRATOR', 'text': 'The story began.', 'instruct': ' Calm. '}]
        app = FastAPI()
        app.include_router(scripts_library.router)
        with tempfile.TemporaryDirectory() as tmp, TestClient(app) as client:
            data_dir = Path(tmp) / 'data'
            root = Path(tmp) / 'scripts'
            data_dir.mkdir()
            root.mkdir()
            script = root / 'book.json'
            original = json.dumps(rows).encode()
            script.write_bytes(original)
            body = {
                'expected_sha256': hashlib.sha256(original).hexdigest(),
                'direction_changes': [{'entry_number': 1, 'expected_instruct': ' Neutral. ',
                                       'new_instruct': 'Neutral.'}],
            }
            with patch.object(core, 'DATA_DIR', str(data_dir)), \
                 patch.object(scripts_library, 'DATA_DIR', str(data_dir)), \
                 patch.object(scripts_library, 'SCRIPTS_DIR', str(root)):
                # 1. Persistent saved_book_state lock refuses near 1.0 s (kills M12)
                with scripts_library.ensure_saved_book_state(str(data_dir), str(root)):
                    started = time.monotonic()
                    resp_saved = client.post('/api/scripts/book/repair/content/apply', json=body)
                    elapsed_saved = time.monotonic() - started
                self.assertEqual(409, resp_saved.status_code, resp_saved.text)
                self.assertGreaterEqual(elapsed_saved, 0.9)
                self.assertLess(elapsed_saved, 3.0)

                # 2. Persistent script file lock refuses near 1.0 s (kills scripts_library.py:1232 survivor)
                with scripts_library.file_lock(str(script)):
                    started = time.monotonic()
                    resp_script = client.post('/api/scripts/book/repair/content/apply', json=body)
                    elapsed_script = time.monotonic() - started
                self.assertEqual(409, resp_script.status_code, resp_script.text)
                self.assertIn('busy', resp_script.json().get('detail', '').lower())
                self.assertGreaterEqual(elapsed_script, 0.9)
                self.assertLess(elapsed_script, 3.0)

                # 3. Brief saved_book_state release at 0.45 s succeeds
                acquired = threading.Event()
                def hold_saved_lock():
                    with scripts_library.ensure_saved_book_state(str(data_dir), str(root)):
                        acquired.set()
                        time.sleep(0.45)
                holder = threading.Thread(target=hold_saved_lock)
                holder.start()
                self.assertTrue(acquired.wait(5))
                try:
                    resp_ok = client.post('/api/scripts/book/repair/content/apply', json=body)
                finally:
                    holder.join(5)
                self.assertEqual(200, resp_ok.status_code, resp_ok.text)
                self.assertEqual('repaired', resp_ok.json().get('status'))

    def test_brief_script_file_lock_release_under_one_second_succeeds(self):
        rows = [{'speaker': 'NARRATOR', 'text': 'Copyright Publisher', 'instruct': ' Neutral. '},
                {'speaker': 'NARRATOR', 'text': 'The story began.', 'instruct': ' Calm. '}]
        app = FastAPI()
        app.include_router(scripts_library.router)
        with tempfile.TemporaryDirectory() as tmp, TestClient(app) as client:
            data_dir = Path(tmp) / 'data'
            root = Path(tmp) / 'scripts'
            data_dir.mkdir()
            root.mkdir()
            script = root / 'book.json'
            original = json.dumps(rows).encode()
            script.write_bytes(original)
            body = {
                'expected_sha256': hashlib.sha256(original).hexdigest(),
                'direction_changes': [{'entry_number': 1, 'expected_instruct': ' Neutral. ',
                                       'new_instruct': 'Neutral.'}],
            }
            acquired = threading.Event()
            def hold_script_lock():
                with scripts_library.file_lock(str(script)):
                    acquired.set()
                    time.sleep(0.45)
            holder = threading.Thread(target=hold_script_lock)
            holder.start()
            self.assertTrue(acquired.wait(5))
            try:
                with patch.object(core, 'DATA_DIR', str(data_dir)), \
                 patch.object(scripts_library, 'DATA_DIR', str(data_dir)), \
                     patch.object(scripts_library, 'SCRIPTS_DIR', str(root)):
                    resp = client.post('/api/scripts/book/repair/content/apply', json=body)
            finally:
                holder.join(5)
            self.assertEqual(200, resp.status_code, resp.text)
            self.assertEqual('repaired', resp.json().get('status'))


if __name__ == '__main__':
    unittest.main()
