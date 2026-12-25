"""Real repair CLI reports describe publication, and failed writes preserve outputs."""
import contextlib
import errno
import io
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import repair_source_encoding as deterministic
import repair_source_llm as llm
import source_repair_paths as sr
from tests import hypothesis_profile
from tests.test_repair_source_llm import _Client
from tests.test_support import create_test_symlink_or_skip


class SourceRepairPublicationTests(unittest.TestCase):
    @contextlib.contextmanager
    def cli(self, module, root, source, apply=True):
        source_path = root / 'source.txt'; source_path.write_text(source, encoding='utf-8')
        output = root / 'output.txt'; output.write_text('Previous complete output.', encoding='utf-8')
        report = root / 'report.json'; (root / 'config.json').write_text('{}', encoding='utf-8')
        args = ['repair.py', str(source_path), '--out', str(output), '--report', str(report)] + (['--apply'] if apply else [])
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(sys, 'argv', args))
            stack.enter_context(patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}))
            stack.enter_context(patch('lmstudio_settings.get_active_llm_config', return_value={'model_name': 'fixture'}))
            stack.enter_context(patch('llm_provider.make_llm_client', return_value=_Client()))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            yield source_path, output, report

    def test_structural_refusal_reports_requested_but_not_applied(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.cli(deterministic, Path(tmp), '“Synthetic sentence—') as (source, output, report):
                before = output.read_bytes()
                self.assertEqual(1, deterministic.main())
                self.assertEqual(before, output.read_bytes())
                data = json.loads(report.read_text(encoding='utf-8'))
                self.assertFalse(data['applied'])
                self.assertTrue(data['apply_requested'])
                self.assertEqual('“Synthetic sentence—', source.read_text(encoding='utf-8'))

    def test_failed_output_write_or_replace_keeps_complete_output_and_false_report_then_retries(self):
        real_open = open; real_temp = tempfile.NamedTemporaryFile; real_replace = Path.replace
        class BrokenWriter:
            def __init__(self, stream): self.stream = stream
            def __enter__(self): self.stream.__enter__(); return self
            def __exit__(self, *args): return self.stream.__exit__(*args)
            def __getattr__(self, name): return getattr(self.stream, name)
            def write(self, text):
                self.stream.write(text[:5]); self.stream.flush()
                raise OSError('injected output write failure')
        for module in (deterministic, llm):
            for failure in ('write', 'replace'):
                with self.subTest(module=module.__name__, failure=failure), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    with self.cli(module, root, 'Synthetic clean text.') as (source, output, report):
                        before = output.read_bytes(); source_before = source.read_bytes()
                        real_save = sr.save_repair_text
                        active_target = [None]
                        def track_save(path, text, _save=real_save, _state=active_target):
                            previous = _state[0]
                            _state[0] = Path(path)
                            try:
                                return _save(path, text)
                            finally:
                                _state[0] = previous
                        def fail_open(path, mode='r', *args, _output=output, **kwargs):
                            stream = real_open(path, mode, *args, **kwargs)
                            return BrokenWriter(stream) if Path(path) == _output and mode == 'w' else stream
                        def fail_stage(*args, _output=output, _state=active_target, _fail_write=(failure == 'write'), **kwargs):
                            stream = real_temp(*args, **kwargs)
                            return BrokenWriter(stream) if _state[0] == _output and _fail_write else stream
                        def fail_replace(path, destination, _output=output):
                            if Path(destination) == _output: raise OSError('injected output replace failure')
                            return real_replace(path, destination)
                        with contextlib.ExitStack() as stack:
                            stack.enter_context(patch.object(sr, 'save_repair_text', side_effect=track_save))
                            stack.enter_context(patch('builtins.open', side_effect=fail_open))
                            stack.enter_context(patch.object(tempfile, 'NamedTemporaryFile', side_effect=fail_stage))
                            if failure == 'replace': stack.enter_context(patch.object(Path, 'replace', autospec=True, side_effect=fail_replace))
                            with self.assertRaisesRegex(OSError, 'injected'):
                                module.main()
                        self.assertEqual(before, output.read_bytes())
                        self.assertEqual(source_before, source.read_bytes())
                        self.assertFalse(json.loads(report.read_text(encoding='utf-8'))['applied'])
                        self.assertEqual([], list(root.glob('.*.tmp')))
                        module.main()
                        self.assertEqual('Synthetic clean text.', output.read_text(encoding='utf-8'))
                        self.assertTrue(json.loads(report.read_text(encoding='utf-8'))['applied'])
                        self.assertEqual([], list(root.glob('.*.tmp')))

    def test_dry_runs_and_successful_apply_have_truthful_reports(self):
        for module in (deterministic, llm):
            for apply in (False, True):
                with self.subTest(module=module.__name__, apply=apply), tempfile.TemporaryDirectory() as tmp:
                    with self.cli(module, Path(tmp), 'Synthetic clean text.', apply) as (source, output, report):
                        module.main(); data = json.loads(report.read_text(encoding='utf-8'))
                        self.assertEqual(apply, data['applied'])
                        self.assertEqual(apply, data['apply_requested'])
                        self.assertEqual('Synthetic clean text.' if apply else 'Previous complete output.', output.read_text(encoding='utf-8'))
                        self.assertEqual('Synthetic clean text.', source.read_text(encoding='utf-8'))

    def test_llm_review_sample_includes_repair_site_at_start_and_after_expanded_newlines(self):
        for prefix in ('', 'x' * llm.CONTEXT, '\n' * llm.CONTEXT):
            with self.subTest(prefix=repr(prefix)), tempfile.TemporaryDirectory() as tmp:
                with self.cli(llm, Path(tmp), prefix + '�' + 'x' * 200, False) as (source, output, report):
                    llm.main(); sample = json.loads(report.read_text(encoding='utf-8'))['samples'][0]
                    self.assertIn('�', sample['passage'])
                    self.assertEqual(len(prefix), sample['source_offset'])
                    self.assertEqual(1, sample['run_length'])
                    self.assertEqual('é', sample['chars'])


def _extended_root(tmp):
    root = Path(tmp).resolve()
    if os.name == 'nt':
        raw = str(root)
        if not raw.startswith('\\\\?\\'):
            return Path('\\\\?\\' + raw)
    return root


def _trim_utf8_stem(stem, max_bytes=251):
    kept = []
    used = 0
    for ch in stem:
        size = len(ch.encode('utf-8'))
        if used + size > max_bytes:
            break
        kept.append(ch)
        used += size
    return ''.join(kept) or 'f'


_SAFE_NAME_CHARS = st.sampled_from('abcdefghijklmnopqrstuvwxyz0123456789_-éあπ')
_LONG_FILENAME_ST = st.text(_SAFE_NAME_CHARS, min_size=1, max_size=251).map(
    lambda stem: _trim_utf8_stem(stem, 251) + '.txt'
)
_UTF8_TEXT_ST = st.text(
    st.characters(blacklist_categories=('Cs',), blacklist_characters=('\r',)),
    min_size=0,
    max_size=120,
)


class SourceRepairDurabilityTests(unittest.TestCase):
    def test_hypothesis_property_uses_shared_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured)
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    def test_long_ascii_and_utf8_filenames_up_to_255_bytes_save_and_backup_cleanly(self):
        names = (
            'a' * 241 + '.txt',      # 245 UTF-8 bytes
            'b' * 236 + '.txt',      # 240 UTF-8 bytes (backup case)
            'c' * 251 + '.txt',      # 255 UTF-8 bytes (ASCII max)
            'あ' * 83 + 'ab.txt',    # 255 UTF-8 bytes (3-byte UTF-8)
            'é' * 125 + 'a.txt',     # 255 UTF-8 bytes (2-byte UTF-8)
        )
        for filename in names:
            self.assertLessEqual(len(filename.encode('utf-8')), 255)
            with self.subTest(filename_bytes=len(filename.encode('utf-8')), sample=filename[:8]), \
                 tempfile.TemporaryDirectory() as tmp:
                root = _extended_root(tmp)
                source = root / 'source.txt'
                source.write_text('original', encoding='utf-8')
                destination = root / filename
                report = root / ('r' * 250 + '.json')
                sr.validate_repair_paths(source, destination, report)

                sr.save_repair_text(destination, 'prior content\n')
                self.assertEqual('prior content\n', destination.read_text(encoding='utf-8'))
                self.assertEqual([], list(root.glob('.*.tmp')))

                published = sr.save_source_repair_result(
                    report, {'runs': 1}, destination, 'repaired content\n'
                )
                self.assertTrue(published['applied'])
                self.assertEqual('repaired content\n', destination.read_text(encoding='utf-8'))
                self.assertTrue(json.loads(report.read_text(encoding='utf-8'))['applied'])
                self.assertEqual([], list(root.glob('.*.tmp')))

                real_save = sr.save_repair_text
                calls = []
                def fail_final(path, text, _calls=calls, _save=real_save):
                    _calls.append(path)
                    if len(_calls) == 3:
                        raise OSError('injected final report failure')
                    return _save(path, text)
                with patch.object(sr, 'save_repair_text', side_effect=fail_final), \
                     self.assertRaisesRegex(OSError, 'injected final report failure'):
                    sr.save_source_repair_result(report, {'runs': 2}, destination, 'rolled back\n')
                self.assertEqual('repaired content\n', destination.read_text(encoding='utf-8'))
                self.assertFalse(json.loads(report.read_text(encoding='utf-8'))['applied'])
                self.assertEqual([], list(root.glob('.*.tmp')))

    @given(filename=_LONG_FILENAME_ST, content=_UTF8_TEXT_ST)
    @example(filename='a' * 241 + '.txt', content='245-byte ASCII target')
    @example(filename='a' * 251 + '.txt', content='255-byte ASCII target')
    @example(filename='あ' * 83 + 'ab.txt', content='255-byte UTF-8 target')
    def test_property_any_valid_filename_up_to_255_utf8_bytes_publishes_without_temp_leaks(
        self, filename, content
    ):
        self.assertLessEqual(len(filename.encode('utf-8')), 255)
        with tempfile.TemporaryDirectory() as tmp:
            root = _extended_root(tmp)
            destination = root / filename
            created_temps = []
            real_temp = tempfile.NamedTemporaryFile
            def record_temp(*args, **kwargs):
                stream = real_temp(*args, **kwargs)
                created_temps.append(Path(stream.name).name)
                return stream
            with patch.object(tempfile, 'NamedTemporaryFile', side_effect=record_temp):
                sr.save_repair_text(destination, content)
            self.assertEqual(content, destination.read_text(encoding='utf-8'))
            self.assertEqual([], list(root.glob('.*.tmp')))
            self.assertEqual(1, len(created_temps))
            self.assertTrue(created_temps[0].startswith('.'))
            self.assertTrue(created_temps[0].endswith('.tmp'))
            self.assertLessEqual(len(created_temps[0].encode('utf-8')), 32)

    def test_save_repair_text_syncs_file_and_parent_directory_and_closes_fd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            destination = root / 'repaired.txt'
            events = []
            opened_dir_fds = []
            closed_fds = []
            real_open = os.open
            real_fsync = os.fsync
            real_close = os.close
            real_replace = Path.replace

            def spy_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if Path(path) == root:
                    opened_dir_fds.append((fd, flags))
                    events.append(('open_dir', fd))
                return fd

            def spy_fsync(fd):
                is_dir = any(d == fd for d, _ in opened_dir_fds)
                if not is_dir:
                    self.assertEqual(len('synced payload'.encode('utf-8')), os.fstat(fd).st_size)
                events.append(('fsync_dir' if is_dir else 'fsync_file', fd))
                return real_fsync(fd)

            def spy_close(fd):
                closed_fds.append(fd)
                if any(d == fd for d, _ in opened_dir_fds):
                    events.append(('close_dir', fd))
                return real_close(fd)

            def spy_replace(src, dst):
                events.append(('replace', Path(dst)))
                return real_replace(src, dst)

            with patch.object(os, 'open', side_effect=spy_open), \
                 patch.object(os, 'fsync', side_effect=spy_fsync), \
                 patch.object(os, 'close', side_effect=spy_close), \
                 patch.object(Path, 'replace', autospec=True, side_effect=spy_replace):
                sr.save_repair_text(destination, 'synced payload')

            self.assertEqual('synced payload', destination.read_text(encoding='utf-8'))
            if os.name != 'nt':
                expected_flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0)
                self.assertEqual(1, len(opened_dir_fds))
                dir_fd, flags = opened_dir_fds[0]
                self.assertEqual(expected_flags, flags)
                self.assertIn(dir_fd, closed_fds)
                kinds = [kind for kind, _ in events]
                self.assertEqual(['fsync_file', 'replace', 'open_dir', 'fsync_dir', 'close_dir'], kinds)

    def test_parent_directory_sync_handles_windows_open_errors_and_fsync_errors_without_fd_leak(self):
        class _OsProxy:
            def __init__(self, **overrides):
                self._overrides = overrides

            def __getattr__(self, name):
                if name in self._overrides:
                    return self._overrides[name]
                return getattr(os, name)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.subTest(case='windows_skips_dir_open'):
                destination = root / 'win.txt'
                dir_opens = []
                real_open = os.open
                def spy_open(path, flags, *args, **kwargs):
                    if Path(path) == root:
                        dir_opens.append(path)
                    return real_open(path, flags, *args, **kwargs)
                with patch.object(sr, 'os', _OsProxy(name='nt', open=spy_open)):
                    sr.save_repair_text(destination, 'windows payload')
                self.assertEqual([], dir_opens)
                self.assertEqual('windows payload', destination.read_text(encoding='utf-8'))

            with self.subTest(case='dir_open_oserror_ignored'):
                destination = root / 'open_err.txt'
                real_open = os.open
                def fail_dir_open(path, flags, *args, **kwargs):
                    if Path(path) == root:
                        raise PermissionError(errno.EACCES, 'directory open denied')
                    return real_open(path, flags, *args, **kwargs)
                with patch.object(sr, 'os', _OsProxy(name='posix', open=fail_dir_open)):
                    sr.save_repair_text(destination, 'open fallback')
                self.assertEqual('open fallback', destination.read_text(encoding='utf-8'))

            for err_no in (errno.EINVAL, errno.EBADF):
                with self.subTest(case='dir_fsync_oserror_closes_fd', err_no=err_no):
                    destination = root / f'fsync_err_{err_no}.txt'
                    fake_dir_fd = 98765
                    closed = []
                    real_open = os.open
                    real_fsync = os.fsync
                    real_close = os.close
                    def fake_open(path, flags, *args, _root=root, _fd=fake_dir_fd, _open=real_open, **kwargs):
                        if Path(path) == _root:
                            return _fd
                        return _open(path, flags, *args, **kwargs)
                    def fail_dir_fsync(fd, _fd=fake_dir_fd, _err=err_no, _fsync=real_fsync):
                        if fd == _fd:
                            raise OSError(_err, 'dir fsync unsupported')
                        return _fsync(fd)
                    def track_close(fd, _fd=fake_dir_fd, _closed=closed, _close=real_close):
                        if fd == _fd:
                            _closed.append(fd)
                            return None
                        return _close(fd)
                    proxy = _OsProxy(name='posix', open=fake_open, fsync=fail_dir_fsync, close=track_close)
                    with patch.object(sr, 'os', proxy):
                        sr.save_repair_text(destination, f'fallback {err_no}')
                    self.assertEqual([fake_dir_fd], closed)
                    self.assertEqual(f'fallback {err_no}', destination.read_text(encoding='utf-8'))

            with self.subTest(case='dir_close_oserror_does_not_rollback_applied_result'):
                output = root / 'close_err_out.txt'
                report = root / 'close_err_report.json'
                output.write_bytes(b'prior')
                real_open = os.open
                real_close = os.close
                dir_fds = set()
                def track_dir_open(path, flags, *args, _root=root, _fds=dir_fds, _open=real_open, **kwargs):
                    fd = _open(path, flags, *args, **kwargs)
                    if Path(path) == _root:
                        _fds.add(fd)
                    return fd
                def fail_dir_close(fd, _fds=dir_fds, _close=real_close):
                    if fd in _fds:
                        _fds.remove(fd)
                        _close(fd)
                        raise OSError(errno.EIO, 'dir close failed')
                    return _close(fd)
                proxy = _OsProxy(name='posix', open=track_dir_open, close=fail_dir_close)
                with patch.object(sr, 'os', proxy):
                    published = sr.save_source_repair_result(report, {'ok': True}, output, 'committed')
                self.assertTrue(published['applied'])
                self.assertTrue(json.loads(report.read_text(encoding='utf-8'))['applied'])
                self.assertEqual('committed', output.read_text(encoding='utf-8'))

    def test_backup_and_rollback_sync_parent_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / 'report.json'
            output = root / 'existing.txt'
            output.write_bytes(b'before')

            synced_parents = []
            real_sync = sr._sync_parent_directory
            def spy_sync(path):
                synced_parents.append(Path(path).name)
                return real_sync(path)

            real_save = sr.save_repair_text
            calls = []
            def fail_third(path, text):
                calls.append(Path(path))
                if len(calls) == 3:
                    raise OSError('report applied write failed')
                return real_save(path, text)

            with patch.object(sr, '_sync_parent_directory', side_effect=spy_sync), \
                 patch.object(sr, 'save_repair_text', side_effect=fail_third), \
                 self.assertRaisesRegex(OSError, 'report applied write failed'):
                sr.save_source_repair_result(report, {}, output, 'after')
            self.assertEqual(b'before', output.read_bytes())
            # 1: report(applied=False), 2: backup creation, 3: output, 4: rollback backup.replace(output)
            self.assertEqual(4, len(synced_parents))
            self.assertIn('.backup.', synced_parents[1])
            self.assertEqual('existing.txt', synced_parents[3])

            synced_parents.clear()
            calls.clear()
            fresh_output = root / 'fresh.txt'
            with patch.object(sr, '_sync_parent_directory', side_effect=spy_sync), \
                 patch.object(sr, 'save_repair_text', side_effect=fail_third), \
                 self.assertRaisesRegex(OSError, 'report applied write failed'):
                sr.save_source_repair_result(report, {}, fresh_output, 'new text')
            self.assertFalse(fresh_output.exists())
            # 1: report(applied=False), 2: fresh_output, 3: rollback unlink(fresh_output)
            self.assertEqual(['report.json', 'fresh.txt', 'fresh.txt'], synced_parents)

    def test_rollback_preserves_original_error_when_destination_already_absent_or_unlink_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / 'report.json'

            with self.subTest(case='destination_already_absent'):
                output = root / 'vanished.txt'
                real_save = sr.save_repair_text
                real_unlink = Path.unlink
                real_sync = sr._sync_parent_directory
                calls = []
                unlink_calls = []
                synced = []
                def vanish_then_fail(path, text):
                    calls.append(Path(path))
                    if len(calls) == 3:
                        output.unlink()
                        raise OSError('original final report failure')
                    return real_save(path, text)
                def spy_unlink(self_path, missing_ok=False):
                    if self_path == output:
                        unlink_calls.append(missing_ok)
                    return real_unlink(self_path, missing_ok=missing_ok)
                def spy_sync(path):
                    synced.append(Path(path))
                    return real_sync(path)
                with patch.object(sr, 'save_repair_text', side_effect=vanish_then_fail), \
                     patch.object(Path, 'unlink', autospec=True, side_effect=spy_unlink), \
                     patch.object(sr, '_sync_parent_directory', side_effect=spy_sync), \
                     self.assertRaises(OSError) as caught:
                    sr.save_source_repair_result(report, {}, output, 'repaired')
                self.assertNotIsInstance(caught.exception, FileNotFoundError)
                self.assertIn('original final report failure', str(caught.exception))
                self.assertEqual([False, True], unlink_calls)
                self.assertEqual([report, output, output], synced)
                self.assertFalse(output.exists())
                self.assertEqual([], list(root.glob('.*.tmp')))

            with self.subTest(case='rollback_unlink_permission_error_does_not_mask_original'):
                output = root / 'locked.txt'
                real_save = sr.save_repair_text
                real_unlink = Path.unlink
                calls = []
                synced = []
                def fail_final(path, text):
                    calls.append(Path(path))
                    if len(calls) == 3:
                        raise OSError('original disk full')
                    return real_save(path, text)
                def fail_output_unlink(self_path, missing_ok=False):
                    if self_path == output:
                        raise PermissionError(errno.EACCES, 'locked by another process')
                    return real_unlink(self_path, missing_ok=missing_ok)
                real_sync = sr._sync_parent_directory
                def track_sync(path):
                    synced.append(Path(path))
                    return real_sync(path)
                with patch.object(sr, 'save_repair_text', side_effect=fail_final), \
                     patch.object(Path, 'unlink', autospec=True, side_effect=fail_output_unlink), \
                     patch.object(sr, '_sync_parent_directory', side_effect=track_sync), \
                     self.assertRaises(OSError) as caught:
                    sr.save_source_repair_result(report, {}, output, 'repaired')
                self.assertNotIsInstance(caught.exception, PermissionError)
                self.assertIn('original disk full', str(caught.exception))
                # Sync runs for initial report and output write, NOT after the failed unlink.
                self.assertEqual([report, output], synced)

            with self.subTest(case='keyboard_interrupt_unmasked_when_absent'):
                output = root / 'interrupted.txt'
                real_save = sr.save_repair_text
                calls = []
                def vanish_then_interrupt(path, text):
                    calls.append(Path(path))
                    if len(calls) == 3:
                        output.unlink()
                        raise KeyboardInterrupt()
                    return real_save(path, text)
                with patch.object(sr, 'save_repair_text', side_effect=vanish_then_interrupt), \
                     self.assertRaises(KeyboardInterrupt):
                    sr.save_source_repair_result(report, {}, output, 'repaired')
                self.assertFalse(output.exists())

            with self.subTest(case='keyboard_interrupt_rolls_back_present_output_and_backup'):
                fresh = root / 'interrupted_fresh.txt'
                real_save = sr.save_repair_text
                calls = []
                def interrupt_final(path, text):
                    calls.append(Path(path))
                    if len(calls) == 3:
                        raise KeyboardInterrupt()
                    return real_save(path, text)
                with patch.object(sr, 'save_repair_text', side_effect=interrupt_final), \
                     self.assertRaises(KeyboardInterrupt):
                    sr.save_source_repair_result(report, {}, fresh, 'new text')
                self.assertFalse(fresh.exists())

                existing = root / 'interrupted_existing.txt'
                existing.write_bytes(b'prior bytes')
                calls.clear()
                with patch.object(sr, 'save_repair_text', side_effect=interrupt_final), \
                     self.assertRaises(KeyboardInterrupt):
                    sr.save_source_repair_result(report, {}, existing, 'new text')
                self.assertEqual(b'prior bytes', existing.read_bytes())
                self.assertEqual([], list(root.glob('.*.tmp')))

    def test_temp_and_backup_cleanup_on_write_fsync_replace_and_backup_failures_preserves_primary_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            destination = root / 'target.txt'
            destination.write_text('keep me', encoding='utf-8')
            report = root / 'report.json'

            with self.subTest(case='save_repair_text_fsync_failure_cleans_temp'):
                real_fsync = os.fsync
                def fail_fsync(_fd):
                    raise OSError('injected file fsync failure')
                with patch.object(os, 'fsync', side_effect=fail_fsync), \
                     self.assertRaisesRegex(OSError, 'injected file fsync failure'):
                    sr.save_repair_text(destination, 'partial')
                self.assertEqual('keep me', destination.read_text(encoding='utf-8'))
                self.assertEqual([], list(root.glob('.*.tmp')))
                self.assertIsNotNone(real_fsync)

            with self.subTest(case='save_repair_text_cleanup_unlink_error_does_not_mask_replace_error'):
                real_unlink = Path.unlink
                def fail_temp_unlink(self_path, missing_ok=False):
                    if self_path.name.startswith('.repair.') and self_path.suffix == '.tmp':
                        raise PermissionError('temp unlink blocked')
                    return real_unlink(self_path, missing_ok=missing_ok)
                with patch.object(Path, 'replace', autospec=True, side_effect=OSError('primary replace failure')), \
                     patch.object(Path, 'unlink', autospec=True, side_effect=fail_temp_unlink), \
                     self.assertRaisesRegex(OSError, 'primary replace failure'):
                    sr.save_repair_text(destination, 'new text')
                for leftover in root.glob('.*.tmp'):
                    real_unlink(leftover, missing_ok=True)
                self.assertEqual('keep me', destination.read_text(encoding='utf-8'))

            with self.subTest(case='backup_copy_failure_cleans_partial_backup_and_preserves_error'):
                with patch.object(shutil, 'copyfileobj', side_effect=OSError('backup copy failed')), \
                     self.assertRaisesRegex(OSError, 'backup copy failed'):
                    sr.save_source_repair_result(report, {}, destination, 'new text')
                self.assertEqual('keep me', destination.read_text(encoding='utf-8'))
                self.assertEqual([], list(root.glob('.*.tmp')))

            with self.subTest(case='backup_copy_failure_ignores_backup_unlink_error'):
                real_unlink = Path.unlink
                def fail_partial_backup_unlink(self_path, missing_ok=False):
                    if '.backup.' in self_path.name:
                        raise PermissionError('partial backup unlink blocked')
                    return real_unlink(self_path, missing_ok=missing_ok)
                with patch.object(shutil, 'copyfileobj', side_effect=OSError('backup copy failed')), \
                     patch.object(Path, 'unlink', autospec=True, side_effect=fail_partial_backup_unlink), \
                     self.assertRaisesRegex(OSError, 'backup copy failed'):
                    sr.save_source_repair_result(report, {}, destination, 'new text')
                for leftover in root.glob('.*.tmp'):
                    real_unlink(leftover, missing_ok=True)
                self.assertEqual('keep me', destination.read_text(encoding='utf-8'))

            with self.subTest(case='backup_fsync_failure_cleans_partial_backup'):
                real_fsync = os.fsync
                count = [0]
                def fail_backup_fsync(fd):
                    count[0] += 1
                    # 1: report file fsync, 2: report dir fsync (POSIX), or backup file fsync (nt)
                    if (os.name != 'nt' and count[0] == 3) or (os.name == 'nt' and count[0] == 2):
                        raise OSError('backup fsync failed')
                    return real_fsync(fd)
                with patch.object(os, 'fsync', side_effect=fail_backup_fsync), \
                     self.assertRaisesRegex(OSError, 'backup fsync failed'):
                    sr.save_source_repair_result(report, {}, destination, 'new text')
                self.assertEqual('keep me', destination.read_text(encoding='utf-8'))
                self.assertEqual([], list(root.glob('.*.tmp')))

            with self.subTest(case='backup_fdopen_failure_closes_prior_fd'):
                opened = []
                closed = []
                real_open = os.open
                real_close = os.close
                def track_open(path, flags, *args, **kwargs):
                    fd = real_open(path, flags, *args, **kwargs)
                    if Path(path) == destination:
                        opened.append(fd)
                    return fd
                def track_close(fd):
                    closed.append(fd)
                    return real_close(fd)
                with patch.object(os, 'open', side_effect=track_open), \
                     patch.object(os, 'close', side_effect=track_close), \
                     patch.object(os, 'fdopen', side_effect=OSError('fdopen failed')), \
                     self.assertRaisesRegex(OSError, 'fdopen failed'):
                    sr._create_output_backup(destination)
                self.assertEqual(1, len(opened))
                self.assertIn(opened[0], closed)
                self.assertEqual([], list(root.glob('.*.tmp')))

            with self.subTest(case='backup_interrupt_after_fdopen_closes_once_without_ebadf'):
                real_close = os.close
                real_fdopen = os.fdopen
                direct_closes = []
                opened_streams = []
                def track_direct_close(fd):
                    direct_closes.append(fd)
                    return real_close(fd)
                def track_fdopen(fd, *args, **kwargs):
                    handle = real_fdopen(fd, *args, **kwargs)
                    opened_streams.append(handle)
                    return handle
                with patch.object(os, 'close', side_effect=track_direct_close), \
                     patch.object(os, 'fdopen', side_effect=track_fdopen), \
                     patch.object(os, 'fstat', side_effect=KeyboardInterrupt()), \
                     self.assertRaises(KeyboardInterrupt):
                    sr._create_output_backup(destination)
                self.assertEqual([], direct_closes)
                self.assertEqual(1, len(opened_streams))
                self.assertTrue(opened_streams[0].closed)
                self.assertEqual([], list(root.glob('.*.tmp')))

            with self.subTest(case='backup_finally_unlink_error_does_not_mask_output_write_error'):
                real_save = sr.save_repair_text
                real_unlink = Path.unlink
                calls = []
                def fail_output_save(path, text):
                    calls.append(Path(path))
                    if len(calls) == 2:
                        raise OSError('output write failure')
                    return real_save(path, text)
                def fail_backup_unlink(self_path, missing_ok=False):
                    if '.backup.' in self_path.name:
                        raise PermissionError('backup unlink blocked')
                    return real_unlink(self_path, missing_ok=missing_ok)
                with patch.object(sr, 'save_repair_text', side_effect=fail_output_save), \
                     patch.object(Path, 'unlink', autospec=True, side_effect=fail_backup_unlink), \
                     self.assertRaisesRegex(OSError, 'output write failure'):
                    sr.save_source_repair_result(report, {}, destination, 'new text')
                for leftover in root.glob('.*.tmp'):
                    real_unlink(leftover, missing_ok=True)
                self.assertEqual('keep me', destination.read_text(encoding='utf-8'))

            with self.subTest(case='rollback_replace_failure_chains_errors_and_retains_backup'):
                real_save = sr.save_repair_text
                real_replace = Path.replace
                calls = []
                def fail_final(path, text):
                    calls.append(Path(path))
                    if len(calls) == 3:
                        raise OSError('final report failed')
                    return real_save(path, text)
                def fail_rollback(self_path, target):
                    if '.backup.' in self_path.name:
                        raise OSError('rollback replace failed')
                    return real_replace(self_path, target)
                with patch.object(sr, 'save_repair_text', side_effect=fail_final), \
                     patch.object(Path, 'replace', autospec=True, side_effect=fail_rollback), \
                     self.assertRaisesRegex(OSError, 'prior output preserved at') as caught:
                    sr.save_source_repair_result(report, {}, destination, 'new text')
                self.assertIsInstance(caught.exception.__cause__, OSError)
                self.assertIn('rollback replace failed', str(caught.exception.__cause__))
                self.assertIsInstance(caught.exception.__cause__.__context__, OSError)
                self.assertIn('final report failed', str(caught.exception.__cause__.__context__))
                backups = list(root.glob('.*.backup.*.tmp'))
                self.assertEqual(1, len(backups))
                self.assertEqual(b'keep me', backups[0].read_bytes())
                backups[0].unlink()

            with self.subTest(case='rollback_replace_keyboard_interrupt_retains_backup'):
                destination.write_text('keep me', encoding='utf-8')
                real_save = sr.save_repair_text
                real_replace = Path.replace
                calls = []
                def fail_final(path, text):
                    calls.append(Path(path))
                    if len(calls) == 3:
                        raise OSError('final report failed')
                    return real_save(path, text)
                def interrupt_rollback(self_path, target):
                    if '.backup.' in self_path.name:
                        raise KeyboardInterrupt()
                    return real_replace(self_path, target)
                with patch.object(sr, 'save_repair_text', side_effect=fail_final), \
                     patch.object(Path, 'replace', autospec=True, side_effect=interrupt_rollback), \
                     self.assertRaises(KeyboardInterrupt):
                    sr.save_source_repair_result(report, {}, destination, 'new text')
                backups = list(root.glob('.*.backup.*.tmp'))
                self.assertEqual(1, len(backups))
                self.assertEqual(b'keep me', backups[0].read_bytes())
                backups[0].unlink()

    def test_interrupt_during_directory_sync_keeps_report_and_output_in_agreement(self):
        for existing in (True, False):
            for interrupt_at in range(1, 5):
                with self.subTest(existing=existing, interrupt_at=interrupt_at), \
                     tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    output, report = root / 'output.txt', root / 'report.json'
                    if existing:
                        output.write_text('prior', encoding='utf-8')
                    real_sync = sr._sync_parent_directory
                    calls = []
                    def interrupt_sync(path, _calls=calls, _at=interrupt_at, _sync=real_sync):
                        _calls.append(Path(path).name)
                        _sync(path)
                        if len(_calls) == _at:
                            raise KeyboardInterrupt()
                    with patch.object(sr, '_sync_parent_directory', side_effect=interrupt_sync):
                        try:
                            sr.save_source_repair_result(report, {}, output, 'repaired')
                        except KeyboardInterrupt:
                            pass
                    applied = json.loads(report.read_text(encoding='utf-8'))['applied']
                    if applied:
                        self.assertEqual('repaired', output.read_text(encoding='utf-8'))
                    elif existing:
                        self.assertEqual('prior', output.read_text(encoding='utf-8'))
                    else:
                        self.assertFalse(output.exists())
                    self.assertEqual([], list(root.glob('.*.tmp')))

    def test_unusable_targets_are_refused_before_the_repair_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _extended_root(tmp)
            folder = root / 'folder'
            folder.mkdir()
            source, output, report = root / 'source.txt', root / 'out.txt', root / 'report.json'
            for bad in (folder, root / ('n' * 256)):
                with self.subTest(bad=bad.name[:8]):
                    with self.assertRaisesRegex(ValueError, 'output cannot be saved'):
                        sr.validate_repair_paths(source, bad, report)
                    with self.assertRaisesRegex(ValueError, 'report cannot be saved'):
                        sr.validate_repair_paths(source, output, bad)
            win206 = FileNotFoundError(errno.ENOENT, 'The filename or extension is too long')
            win206.winerror = 206
            real_lstat = os.lstat
            def raise_win206(path):
                if Path(path) == output:
                    raise win206
                return real_lstat(path)
            with patch.object(os, 'lstat', side_effect=raise_win206), \
                 self.assertRaisesRegex(ValueError, 'output cannot be saved'):
                sr.validate_repair_paths(source, output, report)

            target = root / 'target.txt'
            target.write_text('keep', encoding='utf-8')
            link = root / 'link.txt'
            create_test_symlink_or_skip(link, target)
            with self.assertRaisesRegex(ValueError, 'output cannot be saved'):
                sr.validate_repair_paths(source, link, report)
            with self.assertRaisesRegex(ValueError, 'report cannot be saved'):
                sr.validate_repair_paths(source, output, link)
            sr.validate_repair_paths(link, output, report)
            sr.validate_repair_paths(source, link, report, writes_output=False)

    def test_both_clis_refuse_symlink_targets_before_llm_calls_and_allow_dry_run_output_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source.txt'
            source.write_text('caf', encoding='utf-8')
            (root / 'config.json').write_text('{}', encoding='utf-8')
            outside = root / 'outside.txt'
            outside.write_text('precious outside', encoding='utf-8')
            link = root / 'link.txt'
            create_test_symlink_or_skip(link, outside)
            normal_out = root / 'out.txt'
            normal_report = root / 'report.json'

            for module in (deterministic, llm):
                for out_arg, report_arg, apply in (
                    (link, normal_report, True),
                    (normal_out, link, True),
                    (normal_out, link, False),
                ):
                    with self.subTest(module=module.__name__, out=out_arg.name, report=report_arg.name, apply=apply):
                        argv = ['repair.py', str(source), '--out', str(out_arg), '--report', str(report_arg)]
                        if apply:
                            argv.append('--apply')
                        with patch.object(sys, 'argv', argv), \
                             patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}), \
                             patch('lmstudio_settings.get_active_llm_config', return_value={'model_name': 'fixture'}), \
                             patch('llm_provider.make_llm_client', return_value=_Client()) as make_client, \
                             contextlib.redirect_stdout(io.StringIO()), \
                             contextlib.redirect_stderr(io.StringIO()), \
                             self.assertRaises(SystemExit) as raised:
                            module.main()
                        self.assertEqual(2, raised.exception.code)
                        self.assertEqual(0, make_client.call_count)
                        self.assertTrue(link.is_symlink())
                        self.assertEqual('precious outside', outside.read_text(encoding='utf-8'))
                        self.assertFalse(normal_report.exists())

            for module, expected_llm_calls in ((deterministic, 0), (llm, 1)):
                with self.subTest(dry_run_module=module.__name__):
                    normal_report.unlink(missing_ok=True)
                    dry_argv = ['repair.py', str(source), '--out', str(link), '--report', str(normal_report)]
                    with patch.object(sys, 'argv', dry_argv), \
                         patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}), \
                         patch('lmstudio_settings.get_active_llm_config', return_value={'model_name': 'fixture'}), \
                         patch('llm_provider.make_llm_client', return_value=_Client()) as make_client, \
                         contextlib.redirect_stdout(io.StringIO()):
                        module.main()
                    self.assertEqual(expected_llm_calls, make_client.call_count)
                    self.assertFalse(json.loads(normal_report.read_text(encoding='utf-8'))['applied'])
                    self.assertTrue(link.is_symlink())
                    self.assertEqual('precious outside', outside.read_text(encoding='utf-8'))

    def test_uncheckable_output_preserves_unapplied_report_and_helpers_handle_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _extended_root(tmp)
            report = root / 'report.json'
            overlong = root / ('n' * 256)
            with self.assertRaises(OSError):
                sr.save_source_repair_result(report, {'runs': 1}, overlong, 'repaired')
            data = json.loads(report.read_text(encoding='utf-8'))
            self.assertEqual({'runs': 1, 'applied': False}, data)
            self.assertEqual([], list(root.glob('.*.tmp')))

            bad_utf8 = root / 'invalid_utf8.json'
            bad_utf8.write_bytes(b'\xff\xfe')
            self.assertFalse(sr._is_published(bad_utf8, '{"applied": true}'))
            self.assertFalse(sr._is_published(root / 'missing.json', '{"applied": true}'))
            self.assertIsNone(sr._file_identity(root / 'missing.json'))

    def test_symlink_targets_are_rejected_without_touching_target_or_leaking_temps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / 'outside.txt'
            outside.write_text('precious outside content', encoding='utf-8')
            live_link = root / 'out_link.txt'
            create_test_symlink_or_skip(live_link, outside)
            broken_link = root / 'broken_link.txt'
            create_test_symlink_or_skip(broken_link, root / 'does_not_exist.txt')
            report_link = root / 'report_link.json'
            report_target = root / 'real_report.json'
            report_target.write_text('{"keep": true}', encoding='utf-8')
            create_test_symlink_or_skip(report_link, report_target)
            report = root / 'report.json'

            with self.subTest(case='save_repair_text_refuses_live_and_broken_symlink'):
                for link in (live_link, broken_link):
                    with self.assertRaisesRegex(OSError, 'symlink'):
                        sr.save_repair_text(link, 'overwrite attempt')
                self.assertTrue(live_link.is_symlink())
                self.assertTrue(broken_link.is_symlink())
                self.assertEqual('precious outside content', outside.read_text(encoding='utf-8'))
                self.assertEqual([], list(root.glob('.*.tmp')))

            with self.subTest(case='save_source_repair_result_refuses_symlink_output_and_keeps_report'):
                for link in (live_link, broken_link):
                    with self.assertRaisesRegex(OSError, 'symlink'):
                        sr.save_source_repair_result(report, {'runs': 1}, link, 'overwrite attempt')
                self.assertFalse(json.loads(report.read_text(encoding='utf-8'))['applied'])
                self.assertTrue(live_link.is_symlink())
                self.assertTrue(broken_link.is_symlink())
                self.assertEqual('precious outside content', outside.read_text(encoding='utf-8'))
                self.assertEqual([], list(root.glob('.*.tmp')))

            with self.subTest(case='save_source_repair_result_refuses_symlink_report'):
                output = root / 'output.txt'
                with self.assertRaisesRegex(OSError, 'symlink'):
                    sr.save_source_repair_result(report_link, {'runs': 1}, output, 'repaired')
                self.assertFalse(output.exists())
                self.assertTrue(report_link.is_symlink())
                self.assertEqual('{"keep": true}', report_target.read_text(encoding='utf-8'))
                self.assertEqual([], list(root.glob('.*.tmp')))

            with self.subTest(case='create_output_backup_refuses_broken_symlink'):
                with self.assertRaisesRegex(OSError, 'symlink'):
                    sr._create_output_backup(broken_link)
                self.assertTrue(broken_link.is_symlink())
                self.assertEqual([], list(root.glob('.*.tmp')))

    def test_non_regular_targets_and_backup_toctou_are_handled_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subdir = root / 'subdir'
            subdir.mkdir()
            report = root / 'report.json'

            with self.subTest(case='directory_rejected'):
                with self.assertRaisesRegex(OSError, 'non-regular'):
                    sr.save_repair_text(subdir, 'nope')
                with self.assertRaisesRegex(OSError, 'non-regular'):
                    sr.save_source_repair_result(report, {}, subdir, 'nope')
                self.assertFalse(json.loads(report.read_text(encoding='utf-8'))['applied'])
                self.assertTrue(subdir.is_dir())
                self.assertEqual([], list(root.glob('.*.tmp')))

            with self.subTest(case='backup_returns_none_if_file_vanishes_between_lstat_and_open'):
                vanishing = root / 'vanish.txt'
                vanishing.write_text('gone soon', encoding='utf-8')
                real_open = os.open
                def vanish_on_open(path, flags, *args, **kwargs):
                    if Path(path) == vanishing:
                        raise FileNotFoundError(errno.ENOENT, 'vanished')
                    return real_open(path, flags, *args, **kwargs)
                with patch.object(os, 'open', side_effect=vanish_on_open):
                    self.assertIsNone(sr._create_output_backup(vanishing))
                self.assertEqual([], list(root.glob('.*.tmp')))

            with self.subTest(case='backup_fstat_rejects_toctou_non_regular_and_uses_safe_flags'):
                regular = root / 'regular.txt'
                regular.write_text('hello', encoding='utf-8')
                seen_flags = []
                real_open = os.open
                real_fstat = os.fstat
                def spy_open(path, flags, *args, **kwargs):
                    if Path(path) == regular:
                        seen_flags.append(flags)
                    return real_open(path, flags, *args, **kwargs)
                class _FifoStat:
                    st_mode = stat.S_IFIFO | 0o600
                with patch.object(os, 'open', side_effect=spy_open), \
                     patch.object(os, 'fstat', return_value=_FifoStat()), \
                     self.assertRaisesRegex(OSError, 'non-regular'):
                    sr._create_output_backup(regular)
                expected_flags = (
                    os.O_RDONLY
                    | getattr(os, 'O_NOFOLLOW', 0)
                    | getattr(os, 'O_NONBLOCK', 0)
                    | getattr(os, 'O_BINARY', 0)
                )
                self.assertEqual([expected_flags], seen_flags)
                self.assertEqual([], list(root.glob('.*.tmp')))
                self.assertIsNotNone(real_fstat)

            with self.subTest(case='lstat_fifo_and_eacces_rejected_without_swallowing'):
                regular = root / 'regular_fifo_mock.txt'
                regular.write_text('hello', encoding='utf-8')
                class _FifoStat:
                    st_mode = stat.S_IFIFO | 0o600
                with patch.object(os, 'lstat', return_value=_FifoStat()), \
                     self.assertRaisesRegex(OSError, 'non-regular'):
                    sr.save_repair_text(regular, 'overwrite fifo')
                with patch.object(os, 'lstat', side_effect=PermissionError(errno.EACCES, 'denied')), \
                     self.assertRaises(PermissionError):
                    sr._reject_symlink_or_non_regular(regular)
                sizes_at_fsync = []
                real_fsync = os.fsync
                def spy_fsync(fd):
                    st_info = os.fstat(fd)
                    if stat.S_ISREG(st_info.st_mode):
                        sizes_at_fsync.append(st_info.st_size)
                    return real_fsync(fd)
                with patch.object(os, 'fsync', side_effect=spy_fsync):
                    backup = sr._create_output_backup(regular)
                try:
                    self.assertIsNotNone(backup)
                    self.assertEqual([5], sizes_at_fsync)
                finally:
                    if backup is not None:
                        backup.unlink(missing_ok=True)
