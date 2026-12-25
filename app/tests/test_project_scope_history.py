"""Retained history remains immutable and verified; empty browsing creates nothing."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch
import wave

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

from audio_take_history import AudioTakeHistory
from book_state_transaction import ensure_book_state, get_book_operation_token
from project import ProjectManager
from project_scope_history import get_scope_history_plan
from routers import voices as voices_module
import take_retention
from take_retention import KEY, POLICY, make_retained_take, preserve_retained_takes
from tests import hypothesis_profile  # noqa: F401 - installs shared profile
from tests.test_support import can_symlink


class ScopeHistoryTests(unittest.TestCase):
    def test_absent_history_does_not_initialize_archive_or_locks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            plan = get_scope_history_plan(root, 'a'*64, ['retained'])
            self.assertEqual([], plan['retained_versions'])
            self.assertFalse(plan['manifest']['exists'])
            self.assertEqual([], list(root.iterdir()))

    def test_retained_and_removed_versions_preserve_manifest_and_changed_payload_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); path = root/'selected.wav'
            with wave.open(str(path), 'wb') as out:
                out.setnchannels(1); out.setsampwidth(2); out.setframerate(8000)
                out.writeframes(b'\x01\x00'*800)
            history = AudioTakeHistory(root)
            first = history.capture(path, 'a'*64, 'retained', {'text': 'Synthetic retained line.'})
            history.capture(path, 'a'*64, 'removed', {'text': 'Synthetic removed line.'})
            before = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            plan = get_scope_history_plan(root, 'a'*64, ['retained'])
            self.assertEqual([first['version']], [r['version'] for r in plan['retained_versions']])
            self.assertEqual((1, 0), (plan['preserved_other_records'], plan['purged_records']))
            self.assertEqual(1, len(plan['preserved_payloads']))
            self.assertEqual(before, {p.relative_to(root).as_posix(): p.read_bytes()
                                    for p in root.rglob('*') if p.is_file()})
            archived = root/plan['retained_versions'][0]['path']
            raw = archived.read_bytes(); archived.write_bytes(raw[:-2] + b'\x02\x00')
            with self.assertRaisesRegex(ValueError, 'saved manifest'):
                get_scope_history_plan(root, 'a'*64, ['retained'])

    def test_retained_predecessor_slot_is_fenced_to_original_file_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); path = root/'prior.wav'; path.write_bytes(b'prior encoded bytes')
            row = {'uid':'retained', 'text':'Synthetic retained line.', 'audio_path':'prior.wav'}
            row['_retained_take'] = make_retained_take(root, row)
            token = get_book_operation_token(root)
            plan = get_scope_history_plan(root, token, ['retained'], retained_rows=[row])
            self.assertEqual('prior.wav', plan['predecessors'][0]['path'])
            legacy = {k: v for k, v in row['_retained_take'].items() if k != 'source_sha256'}
            legacy['version'] = 1
            legacy_plan = get_scope_history_plan(root, token, ['retained'],
                retained_rows=[{**row, '_retained_take': legacy}])
            self.assertEqual(plan['predecessors'], legacy_plan['predecessors'])
            self.assertNotIn('source_sha256', legacy)
            info = path.stat()
            path.write_bytes(b'other encoded bytes')
            os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
            self.assertEqual(path.stat().st_size, info.st_size)
            with self.assertRaisesRegex(ValueError, 'source slot changed'):
                get_scope_history_plan(root, token, ['retained'], retained_rows=[row])


_UID_STRATEGY = st.text(
    alphabet=st.characters(
        blacklist_categories=('Cs',),
        blacklist_characters=('/', '\\', '\0'),
        min_codepoint=33,
        max_codepoint=126,
    ),
    min_size=1,
    max_size=32,
)
_REL_AUDIO_STRATEGY = st.builds(
    lambda stem, ext: f'voicelines/{stem}{ext}',
    st.from_regex(r'[A-Za-z0-9][A-Za-z0-9._-]{0,15}', fullmatch=True),
    st.sampled_from(('.wav', '.flac', '.mp3', '.ogg')),
)


class PreserveRetainedTakesMissingAudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._prop_tmp = tempfile.TemporaryDirectory()
        cls._prop_root = Path(cls._prop_tmp.name).resolve()
        (cls._prop_root / 'state.json').write_text(
            json.dumps({'active_book_id': 'synthetic-prop', 'book_generation': 'gen-1'}),
            encoding='utf-8',
        )
        (cls._prop_root / POLICY).write_text(
            json.dumps({'version': 1, 'enabled': True}),
            encoding='utf-8',
        )
        (cls._prop_root / 'voicelines').mkdir(exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        cls._prop_tmp.cleanup()

    @staticmethod
    def _write_policy(root, enabled):
        (root / POLICY).write_text(
            json.dumps({'version': 1, 'enabled': enabled}),
            encoding='utf-8',
        )

    @staticmethod
    def _init_voice_book(root, stack, rows, *, enabled=True):
        script = root / 'annotated_script.json'
        config = root / 'voice_config.json'
        (root / 'state.json').write_text(
            json.dumps({'active_book_id': 'synthetic-book', 'book_generation': 'gen-1'}),
            encoding='utf-8',
        )
        script.write_text(
            json.dumps([{'speaker': row['speaker'], 'text': row['text']} for row in rows]),
            encoding='utf-8',
        )
        config.write_text(
            json.dumps({'Hero': {'type': 'custom', 'voice': 'Ryan'}}),
            encoding='utf-8',
        )
        (root / 'voicelines').mkdir(exist_ok=True)
        PreserveRetainedTakesMissingAudioTests._write_policy(root, enabled)
        manager = ProjectManager(str(root))
        manager.save_chunks(rows)
        api = FastAPI()
        api.include_router(voices_module.router)
        stack.enter_context(patch.object(voices_module, 'SCRIPT_PATH', str(script)))
        stack.enter_context(patch.object(voices_module, 'VOICE_CONFIG_PATH', str(config)))
        client = stack.enter_context(TestClient(api, raise_server_exceptions=False))
        return client, manager, config

    def test_missing_audio_skips_retention_preserves_siblings_and_allows_voice_save(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp).resolve()
            (root / 'voicelines').mkdir(exist_ok=True)
            kept_bytes = b'synthetic readable audio bytes'
            (root / 'voicelines/kept.wav').write_bytes(kept_bytes)
            rows = [
                {'id': 0, 'uid': 'u0', 'speaker': 'Hero', 'text': 'Synthetic missing line.',
                 'status': 'done', 'audio_path': 'voicelines/missing.wav', 'audio_revision': 'rev-0'},
                {'id': 1, 'uid': 'u1', 'speaker': 'Hero', 'text': 'Synthetic kept line.',
                 'status': 'done', 'audio_path': 'voicelines/kept.wav', 'audio_revision': 'rev-1'},
            ]
            client, manager, config = self._init_voice_book(root, stack, rows, enabled=True)
            expected_kept = make_retained_take(root, rows[1])
            snap = client.get('/api/voice_config/snapshot').json()
            resp = client.post('/api/voice_config/save', json={
                'voices': {'Hero': {'type': 'custom', 'voice': 'Serena'}},
                'revision': snap['revision'],
                'book_token': snap['book_token'],
            })
            self.assertEqual(200, resp.status_code, resp.text)
            self.assertEqual('Serena', json.loads(config.read_text(encoding='utf-8'))['Hero']['voice'])
            saved = manager.load_chunks()
            self.assertEqual('pending', saved[0]['status'])
            self.assertIsNone(saved[0]['audio_path'])
            self.assertNotIn(KEY, saved[0])
            self.assertEqual('pending', saved[1]['status'])
            self.assertIsNone(saved[1]['audio_path'])
            self.assertEqual(expected_kept, saved[1][KEY])
            self.assertEqual(hashlib.sha256(kept_bytes).hexdigest(), saved[1][KEY]['source_sha256'])

            # Skipping a missing file must still count and validate row receipt bytes.
            prev_pub = [{'uid': 'u2', 'text': 'Synthetic.', 'audio_path': 'voicelines/missing.wav'}]
            next_pub = [{'uid': 'u2', 'text': 'Synthetic.', 'audio_path': None, 'take_publication': 'invalid'}]
            with ensure_book_state(root), self.assertRaisesRegex(ValueError, 'publication'):
                preserve_retained_takes(root, prev_pub, next_pub)

    def test_permission_error_raises_value_error_with_uid_and_relative_path_and_400_on_voice_save(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp).resolve()
            (root / 'voicelines').mkdir(exist_ok=True)
            locked = root / 'voicelines/u0.wav'
            locked.write_bytes(b'synthetic protected audio bytes')
            rows = [
                {'id': 0, 'uid': 'chunk-alpha', 'speaker': 'Hero', 'text': 'Synthetic protected line.',
                 'status': 'done', 'audio_path': 'voicelines/u0.wav', 'audio_revision': 'rev-0'},
            ]
            client, manager, config = self._init_voice_book(root, stack, rows, enabled=True)
            config_before = config.read_bytes()
            chunks_before = Path(manager.chunks_path).read_bytes()

            real_open = take_retention._open_regular

            def deny_audio(path, *args, **kwargs):
                if Path(path).name == 'u0.wav':
                    raise PermissionError(13, 'Permission denied', str(path))
                return real_open(path, *args, **kwargs)

            with patch('take_retention._open_regular', side_effect=deny_audio):
                snap = client.get('/api/voice_config/snapshot').json()
                resp = client.post('/api/voice_config/save', json={
                    'voices': {'Hero': {'type': 'custom', 'voice': 'Serena'}},
                    'revision': snap['revision'],
                    'book_token': snap['book_token'],
                })
            self.assertEqual(400, resp.status_code, resp.text)
            detail = resp.json()['detail']
            self.assertIn('chunk-alpha', detail)
            self.assertIn('voicelines/u0.wav', detail)
            self.assertNotIn(str(root), detail)
            self.assertEqual(config_before, config.read_bytes())
            self.assertEqual(chunks_before, Path(manager.chunks_path).read_bytes())

            # Absolute raw_path inside root must still report only the relative path.
            prev_abs = [{'uid': 'chunk-alpha', 'text': 'Synthetic.', 'audio_path': str(locked)}]
            next_abs = [{'uid': 'chunk-alpha', 'text': 'Synthetic.', 'audio_path': None}]
            with ensure_book_state(root), patch('take_retention._open_regular', side_effect=deny_audio):
                with self.assertRaises(ValueError) as ctx:
                    preserve_retained_takes(root, prev_abs, next_abs)
            self.assertIn('chunk-alpha', str(ctx.exception))
            self.assertIn('voicelines/u0.wav', str(ctx.exception))
            self.assertNotIn(str(root), str(ctx.exception))

            if os.name != 'nt' and getattr(os, 'geteuid', lambda: 1)() != 0:
                os.chmod(locked, 0o000)
                try:
                    prev_rel = [{'uid': 'chunk-alpha', 'text': 'Synthetic.', 'audio_path': 'voicelines/u0.wav'}]
                    next_rel = [{'uid': 'chunk-alpha', 'text': 'Synthetic.', 'audio_path': None}]
                    with ensure_book_state(root), self.assertRaises(ValueError) as ctx:
                        preserve_retained_takes(root, prev_rel, next_rel)
                    self.assertIn('chunk-alpha', str(ctx.exception))
                    self.assertIn('voicelines/u0.wav', str(ctx.exception))
                    self.assertNotIn(str(root), str(ctx.exception))
                finally:
                    os.chmod(locked, 0o644)

    def test_broken_symlink_refused_history_off_skips_and_state_json_error_not_misattributed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / 'state.json').write_text(
                json.dumps({'active_book_id': 'synthetic-book', 'book_generation': 'gen-1'}),
                encoding='utf-8',
            )
            (root / 'voicelines').mkdir(exist_ok=True)
            self._write_policy(root, True)

            # Broken symlink must stay refused by _ensure_plain_path, never skipped.
            if can_symlink():
                broken = root / 'voicelines/broken.wav'
                broken.symlink_to(root / 'voicelines/nowhere.wav')
                prev_sym = [{'uid': 'u-sym', 'text': 'Synthetic.', 'audio_path': 'voicelines/broken.wav'}]
                next_sym = [{'uid': 'u-sym', 'text': 'Synthetic.', 'audio_path': None}]
                with ensure_book_state(root), self.assertRaisesRegex(ValueError, 'aliases'):
                    preserve_retained_takes(root, prev_sym, next_sym)
            # Also exercise _ensure_plain_path alias refusal without needing symlink privilege.
            from direct_path_admission import is_plain_path as real_is_plain_path
            prev_alias = [{'uid': 'u-alias', 'text': 'Synthetic.', 'audio_path': 'voicelines/alias.wav'}]
            next_alias = [{'uid': 'u-alias', 'text': 'Synthetic.', 'audio_path': None}]
            with ensure_book_state(root), patch(
                'direct_path_admission.is_plain_path',
                side_effect=lambda p: False if Path(p).name == 'alias.wav' else real_is_plain_path(p),
            ), self.assertRaisesRegex(ValueError, 'aliases'):
                preserve_retained_takes(root, prev_alias, next_alias)

            # Escape path must stay refused even when target is absent.
            prev_esc = [{'uid': 'u-esc', 'text': 'Synthetic.', 'audio_path': '../missing.wav'}]
            next_esc = [{'uid': 'u-esc', 'text': 'Synthetic.', 'audio_path': None}]
            with ensure_book_state(root), self.assertRaisesRegex(ValueError, 'stay inside the project'):
                preserve_retained_takes(root, prev_esc, next_esc)

            # PermissionError with an outside absolute raw_path falls back to basename only.
            prev_out = [{'uid': 'chunk-out', 'text': 'Synthetic.', 'audio_path': '/secret/dir/outside.wav'}]
            next_out = [{'uid': 'chunk-out', 'text': 'Synthetic.', 'audio_path': None}]
            with ensure_book_state(root), patch(
                'take_retention.make_retained_take',
                side_effect=PermissionError(13, 'Permission denied', '/secret/dir/outside.wav'),
            ):
                with self.assertRaises(ValueError) as ctx:
                    preserve_retained_takes(root, prev_out, next_out)
            self.assertIn('chunk-out', str(ctx.exception))
            self.assertIn('outside.wav', str(ctx.exception))
            self.assertNotIn('/secret/dir', str(ctx.exception))

            # Unreadable or vanished state.json must not be blamed on or skipped for audio_path.
            readable = root / 'voicelines/readable.wav'
            readable.write_bytes(b'synthetic readable bytes')
            prev_ok = [{'uid': 'chunk-ok', 'text': 'Synthetic.', 'audio_path': 'voicelines/readable.wav'}]
            next_ok = [{'uid': 'chunk-ok', 'text': 'Synthetic.', 'audio_path': None}]
            with ensure_book_state(root), patch(
                'project_scope_files._open_regular',
                side_effect=PermissionError(13, 'Permission denied', str(root / 'state.json')),
            ):
                with self.assertRaises(PermissionError):
                    preserve_retained_takes(root, prev_ok, next_ok)
            with ensure_book_state(root), patch(
                'project_scope_files._open_regular',
                side_effect=FileNotFoundError(2, 'No such file or directory', str(root / 'state.json')),
            ):
                with self.assertRaises(FileNotFoundError):
                    preserve_retained_takes(root, prev_ok, next_ok)
            for scope_exc in (
                PermissionError(13, 'Permission denied'),
                FileNotFoundError(2, 'No such file or directory'),
            ):
                with ensure_book_state(root), patch(
                    'project_scope_files._open_regular',
                    side_effect=scope_exc,
                ):
                    with self.assertRaises(type(scope_exc)):
                        preserve_retained_takes(root, prev_ok, [{'uid': 'chunk-ok', 'text': 'Synthetic.', 'audio_path': None}])
            for meta_exc in (
                PermissionError(13, 'Permission denied'),
                PermissionError(13, 'Permission denied', ''),
                PermissionError(13, 'Permission denied', os.fsencode(str(root / 'state.json'))),
                PermissionError(13, 'Permission denied', 'state.json'),
                PermissionError(13, 'Permission denied', str(root)),
                PermissionError(13, 'Permission denied', str(root / 'retained_takes/state.json.tmp')),
                PermissionError(13, 'Permission denied', str(root / POLICY)),
                PermissionError(13, 'Permission denied', 'voicelines/bad\0.wav'),
                FileNotFoundError(2, 'No such file or directory'),
                FileNotFoundError(2, 'No such file or directory', ''),
                FileNotFoundError(2, 'No such file or directory', os.fsencode(str(root / 'state.json'))),
                FileNotFoundError(2, 'No such file or directory', 'state.json'),
                FileNotFoundError(2, 'No such file or directory', str(root)),
                FileNotFoundError(2, 'No such file or directory', str(root / 'retained_takes/state.json.tmp')),
                FileNotFoundError(2, 'No such file or directory', str(root / POLICY)),
            ):
                with ensure_book_state(root), patch(
                    'take_retention.make_retained_take',
                    side_effect=meta_exc,
                ):
                    with self.assertRaises(type(meta_exc)):
                        preserve_retained_takes(root, prev_ok, [{'uid': 'chunk-ok', 'text': 'Synthetic.', 'audio_path': None}])

            # Relative and bytes filenames matching the audio path still map cleanly.
            for match_filename in ('voicelines/readable.wav', os.fsencode(str(readable))):
                with ensure_book_state(root), patch(
                    'take_retention.make_retained_take',
                    side_effect=PermissionError(13, 'Permission denied', match_filename),
                ):
                    with self.assertRaises(ValueError) as ctx:
                        preserve_retained_takes(root, prev_ok, [{'uid': 'chunk-ok', 'text': 'Synthetic.', 'audio_path': None}])
                self.assertIn('chunk-ok', str(ctx.exception))
                self.assertIn('voicelines/readable.wav', str(ctx.exception))
                self.assertNotIn(str(root), str(ctx.exception))

            # Relative dot-dot re-entry and traversal paths must not leak root basename or '..'.
            for dotdot_raw, expected_label, forbidden in (
                (f'../{root.name}/voicelines/readable.wav', 'voicelines/readable.wav', root.name),
                ('voicelines/../voicelines/readable.wav', 'voicelines/readable.wav', '..'),
                ('../secret/outside.wav', 'outside.wav', 'secret'),
                (r'..\secret\outside.wav', 'outside.wav', 'secret'),
                (r'voicelines/..\..\secret\outside.wav', 'outside.wav', 'secret'),
                (f'{root}/voicelines\\..\\..\\secret\\outside.wav', 'outside.wav', 'secret'),
            ):
                prev_dd = [{'uid': 'chunk-dd', 'text': 'Synthetic.', 'audio_path': dotdot_raw}]
                with ensure_book_state(root), patch(
                    'take_retention.make_retained_take',
                    side_effect=PermissionError(13, 'Permission denied', dotdot_raw),
                ):
                    with self.assertRaises(ValueError) as ctx:
                        preserve_retained_takes(root, prev_dd, [{'uid': 'chunk-dd', 'text': 'Synthetic.', 'audio_path': None}])
                self.assertIn('chunk-dd', str(ctx.exception))
                self.assertIn(expected_label, str(ctx.exception))
                self.assertNotIn(forbidden, str(ctx.exception))
                self.assertNotIn('..', str(ctx.exception))
                self.assertNotIn(str(root), str(ctx.exception))

            # Symlinked book root alias: audio matches via realpath, state.json still re-raises.
            if can_symlink():
                with tempfile.TemporaryDirectory() as link_parent:
                    root_link = Path(link_parent) / 'book_link'
                    root_link.symlink_to(root)
                    with ensure_book_state(root), patch(
                        'take_retention.make_retained_take',
                        side_effect=PermissionError(13, 'Permission denied', str(root_link / 'state.json')),
                    ):
                        with self.assertRaises(PermissionError):
                            preserve_retained_takes(root, prev_ok, [{'uid': 'chunk-ok', 'text': 'Synthetic.', 'audio_path': None}])
                    with ensure_book_state(root), patch(
                        'take_retention.make_retained_take',
                        side_effect=PermissionError(13, 'Permission denied', str(root_link / 'voicelines/readable.wav')),
                    ):
                        with self.assertRaises(ValueError) as ctx:
                            preserve_retained_takes(root, prev_ok, [{'uid': 'chunk-ok', 'text': 'Synthetic.', 'audio_path': None}])
                    self.assertIn('chunk-ok', str(ctx.exception))
                    self.assertIn('voicelines/readable.wav', str(ctx.exception))
                    self.assertNotIn(str(root_link), str(ctx.exception))
                    next_link_fnf = [{'uid': 'chunk-ok', 'text': 'Synthetic.', 'audio_path': None}]
                    with ensure_book_state(root), patch(
                        'take_retention.make_retained_take',
                        side_effect=FileNotFoundError(2, 'No such file or directory', str(root_link / 'voicelines/readable.wav')),
                    ):
                        preserve_retained_takes(root, prev_ok, next_link_fnf)
                    self.assertNotIn(KEY, next_link_fnf[0])

            # History off: missing and unreadable audio both pass without retaining.
            self._write_policy(root, False)
            prev_off = [
                {'uid': 'u0', 'text': 'Synthetic.', 'audio_path': 'voicelines/missing.wav'},
                {'uid': 'u1', 'text': 'Synthetic.', 'audio_path': 'voicelines/u1.wav'},
            ]
            next_off = [
                {'uid': 'u0', 'text': 'Synthetic.', 'audio_path': None},
                {'uid': 'u1', 'text': 'Synthetic.', 'audio_path': None},
            ]
            with ensure_book_state(root), patch(
                'take_retention.make_retained_take',
                side_effect=AssertionError('must not retain while history is off'),
            ):
                preserve_retained_takes(root, prev_off, next_off)
            self.assertNotIn(KEY, next_off[0])
            self.assertNotIn(KEY, next_off[1])

    @example(uid='u0', rel_path='voicelines/missing.wav', path_mode='relative')
    @example(uid='chunk-alpha', rel_path='voicelines/u0.wav', path_mode='relative')
    @example(uid='chunk-alpha', rel_path='voicelines/u0.wav', path_mode='absolute')
    @example(uid='chunk-alpha', rel_path='voicelines/u0.wav', path_mode='dotdot_reentry')
    @given(
        uid=_UID_STRATEGY,
        rel_path=_REL_AUDIO_STRATEGY,
        path_mode=st.sampled_from(('relative', 'absolute', 'dotdot_reentry')),
    )
    def test_property_missing_skips_and_permission_error_is_path_safe(self, uid, rel_path, path_mode):
        root = self._prop_root
        if path_mode == 'absolute':
            raw_path = str(root / rel_path)
        elif path_mode == 'dotdot_reentry':
            raw_path = f'../{root.name}/{rel_path}'
        else:
            raw_path = rel_path
        prev = [{'uid': uid, 'text': 'Synthetic line.', 'audio_path': raw_path}]
        next_missing = [{'uid': uid, 'text': 'Synthetic line.', 'audio_path': None}]
        with ensure_book_state(root):
            preserve_retained_takes(root, prev, next_missing)
        self.assertNotIn(KEY, next_missing[0])

        real_open = take_retention._open_regular

        def deny_audio(path, *args, **kwargs):
            if Path(path).name == Path(rel_path).name:
                raise PermissionError(13, 'Permission denied', str(path))
            return real_open(path, *args, **kwargs)

        next_denied = [{'uid': uid, 'text': 'Synthetic line.', 'audio_path': None}]
        with ensure_book_state(root), patch('take_retention._open_regular', side_effect=deny_audio):
            with self.assertRaises(ValueError) as ctx:
                preserve_retained_takes(root, prev, next_denied)
        msg = str(ctx.exception)
        self.assertIn(f"'{rel_path}'", msg)
        self.assertIn(f"'{uid}'", msg)
        self.assertNotIn(str(root), msg)
        self.assertNotIn('../', msg)
        self.assertNotIn('..\\', msg)
        if root.name not in uid:
            self.assertNotIn(root.name, msg)
