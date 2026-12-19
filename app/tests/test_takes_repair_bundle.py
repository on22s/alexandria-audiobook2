"""Regression and invariant tests for #3326, #3097, and #2752."""
import hashlib
import json
import os
from pathlib import Path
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
            self.assertFalse((root / RETIRED_HISTORY_DIR).exists())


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
            with patch.object(scripts_library, 'DATA_DIR', str(data_dir)), \
                 patch.object(scripts_library, 'SCRIPTS_DIR', str(root)):
                with scripts_library.ensure_book_state(str(data_dir)):
                    started = time.monotonic()
                    resp = client.post('/api/scripts/book/repair/content/apply', json=body)
                    elapsed = time.monotonic() - started
            self.assertEqual(409, resp.status_code, resp.text)
            self.assertEqual(BOOK_STATE_BUSY_DETAIL, resp.json().get('detail'))
            self.assertGreaterEqual(elapsed, 0.9)
            self.assertEqual(original, script.read_bytes())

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
                with patch.object(scripts_library, 'DATA_DIR', str(data_dir)), \
                     patch.object(scripts_library, 'SCRIPTS_DIR', str(root)):
                    resp = client.post('/api/scripts/book/repair/content/apply', json=body)
            finally:
                holder.join(5)
            self.assertEqual(200, resp.status_code, resp.text)
            self.assertEqual('repaired', resp.json().get('status'))


if __name__ == '__main__':
    unittest.main()
