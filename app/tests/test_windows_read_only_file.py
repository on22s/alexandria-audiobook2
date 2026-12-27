"""A read-only file is deleted through the handle that checked it (#3836)."""
import contextlib
import ctypes
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

import geese_export_journals
import project_scope_exports as exports
from book_state_transaction import ensure_book_state
import windows_export_staging_directory as windows
import windows_read_only_file as read_only


_chmod, _unlink = os.chmod, os.unlink   # The real ones, also while a test refuses them.


class FakeWindowsError(PermissionError):
    def __init__(self, code):
        super().__init__(13, f'error {code}')
        self.winerror = code


class FakeKernel:
    """The delete rules of Windows, applied to a real file."""

    def __init__(self, path, *, unsupported=None, delete_error=None):
        self.path, self.error = Path(path), 0
        self.unsupported, self.delete_error = unsupported, delete_error
        self.requests = []

    def CreateFileW(self, *_arguments):
        return 7

    def CloseHandle(self, _handle):
        return 1

    def is_read_only(self):
        return not self.path.stat().st_mode & stat.S_IWRITE

    def GetFileInformationByHandle(self, _handle, info):
        info._obj.attributes = 0x1 if self.is_read_only() else 0x80
        return 1

    def GetFileInformationByHandleEx(self, *_arguments):
        return 0                                 # No long file ID, as on a FAT32 drive.

    def refuse(self, code):
        self.error = code
        return 0

    def SetFileInformationByHandle(self, _handle, kind, buffer, _size):
        self.requests.append(kind)
        if kind == 21:
            if self.unsupported is not None:
                return self.refuse(self.unsupported)
            if not buffer._obj.value & 0x10:
                return self.refuse(5)
        elif self.is_read_only():
            return self.refuse(5)
        if self.delete_error is not None:
            return self.refuse(self.delete_error)
        if os.name == 'nt':
            _chmod(self.path, stat.S_IWRITE)     # Or real Windows refuses the unlink below.
        _unlink(self.path)
        return 1


class ReadOnlyDeleteTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'old-0'
        self.path.write_bytes(b'the original book')

    def delete(self, **options):
        kernel = FakeKernel(self.path, **options)
        with patch.object(ctypes, 'WinError', FakeWindowsError, create=True), \
                patch.object(ctypes, 'get_last_error', lambda: kernel.error, create=True), \
                patch.object(read_only, '_get_handle_path', return_value=str(self.path)):
            handle = windows._Handle(kernel, self.path, delete=True)
            try:
                handle.delete()
            finally:
                handle.close()
                self.requests = kernel.requests

    def test_a_writable_file_is_deleted_as_before(self):
        self.delete()
        self.assertFalse(self.path.exists())
        self.assertEqual([4], self.requests)

    def test_a_read_only_file_is_deleted_without_a_change_of_its_flag(self):
        self.path.chmod(0o444)
        with patch.object(read_only.os, 'chmod', side_effect=AssertionError('the flag must stay')):
            self.delete()
        self.assertFalse(self.path.exists())
        self.assertEqual([4, 21], self.requests)

    def test_an_old_file_system_gets_the_flag_cleared_first(self):
        for code in (1, 50, 87):
            with self.subTest(code=code):
                self.path.write_bytes(b'the original book')
                self.path.chmod(0o444)
                self.delete(unsupported=code)
                self.assertFalse(self.path.exists())
                self.assertEqual([4, 21, 4], self.requests)

    def test_a_failed_delete_puts_the_flag_back(self):
        self.path.chmod(0o444)
        with self.assertRaises(PermissionError) as raised:
            self.delete(unsupported=87, delete_error=32)
        self.assertEqual(32, raised.exception.winerror)
        self.assertFalse(self.path.stat().st_mode & stat.S_IWRITE)

    def test_another_refusal_is_reported_as_it_is(self):
        self.path.chmod(0o444)
        for options in (dict(unsupported=32), dict(delete_error=32)):
            with self.subTest(options=options), self.assertRaises(PermissionError) as raised:
                self.delete(**options)
            self.assertEqual(32, raised.exception.winerror)
        self.path.chmod(0o644)
        with self.assertRaises(PermissionError) as raised:
            self.delete(delete_error=5)
        self.assertEqual(5, raised.exception.winerror)
        self.assertEqual([4], self.requests)
        self.assertTrue(self.path.exists())


class SyntheticHandle:
    def __init__(self, _api, path, *, delete):
        self.path = path

    def delete(self):
        _unlink(self.path)

    def close(self):
        pass


@contextlib.contextmanager
def refuse_read_only_deletes():
    """Linux and macOS: refuse a plain delete of a read-only file, as Windows does."""
    if os.name == 'nt':
        yield
        return
    def is_read_only(path):
        return os.path.exists(path) and not os.stat(path).st_mode & stat.S_IWRITE

    def refuse(operation):
        def run(path, *args, **options):
            if is_read_only(path):
                raise PermissionError(13, 'Access is denied', str(path))
            return operation(path, *args, **options)
        return run
    refused = refuse(_unlink)
    with patch.object(os, 'unlink', refused), patch.object(os, 'remove', refused), \
            patch.object(Path, 'unlink', refuse(Path.unlink)), \
            patch.object(os, 'supports_dir_fd', os.supports_dir_fd | {refused}), \
            patch.object(read_only, 'is_windows_read_only', is_read_only), \
            patch.object(windows, '_api'), patch.object(windows, '_Handle', SyntheticHandle):
        yield


class ReadOnlyBackupTests(unittest.TestCase):
    """A read-only export must not leave a journal that nothing can finish."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.backup = self.root / '.export-previous-0'
        self.backup.write_bytes(b'the earlier export')
        self.target = self.root / 'cloned_audiobook.mp3'
        os.chmod(self.backup, stat.S_IREAD)

    def test_the_backup_of_a_read_only_export_is_removed(self):
        proof, _raw = geese_export_journals._capture_proof(self.root, self.backup.name)
        with refuse_read_only_deletes():
            try:
                geese_export_journals._remove_publication_backup(self.root, self.backup.name, proof['sha256'])
            except PermissionError as error:
                self.fail(f'The backup stays: {error.strerror}')
        self.assertFalse(self.backup.exists())

    def test_a_journal_of_an_older_version_is_finished(self):
        self.target.write_bytes(b'the earlier export')
        digest = hashlib.sha256(b'the earlier export').hexdigest()
        exports.write_publication_journal(self.root, {
            'version': 2, 'phase': exports.JOURNAL_PHASES[0], 'target': self.target.name, 'backup': self.backup.name,
            'staged': 'staged', 'staged_sha256': '0' * 64, 'prior': None, 'prior_existed': True,
            'prior_sha256': digest, 'prior_eligible': False})
        with refuse_read_only_deletes():
            try:
                exports.recover_publication_journal(self.root)
            except PermissionError as error:
                self.fail(f'The journal stays: {error.strerror}')
        self.assertFalse(self.backup.exists())
        self.assertFalse((self.root / exports.PUBLICATION_JOURNAL).exists())
        self.assertEqual(b'the earlier export', self.target.read_bytes())

    def test_an_export_that_stopped_before_its_replacement_is_undone(self):
        (self.root / 'state.json').write_text(json.dumps({'active_book_id': 'book', 'book_generation': 'one'}))
        self.target.write_bytes(b'the earlier export')
        exports.record_export_publication(self.root, self.target)
        os.chmod(self.target, stat.S_IREAD)
        staged = self.root / 'staged'
        staged.write_bytes(b'the new export')
        found = []

        class Stopped(Exception):
            pass

        def install():
            # The journal and the backup are on disk and the export is not
            # replaced yet: the state that a crash leaves for the next start.
            record = exports.read_publication_journal(self.root)
            found.append(record['version'])
            os.chmod(self.root / record['backup'], stat.S_IREAD)
            with refuse_read_only_deletes():
                found.append(exports.recover_publication_journal(self.root))
            found.append((self.root / record['backup']).exists())
            raise Stopped
        with contextlib.suppress(Exception), ensure_book_state(self.root):
            exports.publish_export_with_receipt(self.root, staged, self.target, None, install)
        self.assertEqual([3, True, False], found)
        self.assertEqual(b'the earlier export', self.target.read_bytes())

    def test_a_changed_backup_is_kept(self):
        with self.assertRaisesRegex(ValueError, 'changed outside publication'):
            geese_export_journals._remove_publication_backup(self.root, self.backup.name, '0' * 64)
        self.assertTrue(self.backup.exists())

    def test_a_missing_file_is_refused_unless_the_caller_allows_it(self):
        with self.assertRaises(FileNotFoundError):
            read_only.unlink_read_only_file(self.root / 'none')
        read_only.unlink_read_only_file(self.root / 'none', missing_ok=True)


if __name__ == '__main__':
    unittest.main()
