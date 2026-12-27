"""#1660 (b): an artifact or journal that cannot be read is the module's
refusal (ValueError, original error as the cause), as the byte digest and
_move already report it; "not supported" stays an OSError."""
import contextlib
import errno
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import book_state_transaction as books
import ghislaine_book_path_identity
import ghislaine_book_journal
import ghislaine_book_workspace_cleanup
from tests.refactor_patch_helpers import patch_family


class BookIoErrorTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.journal = self.root / books.JOURNAL
        self.journal.write_text(json.dumps({'version': 3, 'phase': 'publishing'}), encoding='utf-8')

    def assert_refused(self, call, cause):
        with self.assertRaises(ValueError) as caught:
            call()
        self.assertIsInstance(caught.exception.__cause__, cause)
        return caught.exception

    def test_unreadable_journal_is_a_refusal_and_is_left_alone(self):
        before = self.journal.read_bytes()
        version, opened = ghislaine_book_path_identity._book_target_version, os.open
        def failing_lstat(path):
            if Path(path).name == books.JOURNAL:
                raise PermissionError(errno.EACCES, 'fixture')
            return version(path)
        def failing_open(path, *args, **kwargs):
            if Path(path).name == books.JOURNAL:
                raise PermissionError(errno.EACCES, 'fixture')
            return opened(path, *args, **kwargs)
        for label, target, replacement in (('lstat', '_book_target_version', failing_lstat),
                                           ('open', 'os', None)):
            with self.subTest(label):
                context = (patch_family((ghislaine_book_path_identity, ghislaine_book_journal, ghislaine_book_workspace_cleanup, books),
                                        target, side_effect=replacement) if replacement
                           else patch.object(books.os, 'open', side_effect=failing_open))
                with context:
                    error = self.assert_refused(lambda: ghislaine_book_journal._read_book_journal(self.journal),
                                                PermissionError)
                    self.assertIn('journal could not be read', str(error))
                    self.assert_refused(lambda: books.ensure_book_state(self.root).__enter__(),
                                        PermissionError)
                self.assertEqual(before, self.journal.read_bytes())

    def test_scan_io_error_is_a_refusal_but_unsupported_stays_oserror(self):
        artifact = self.root / 'audio.wav'
        artifact.write_bytes(b'bytes')
        budget = lambda: ghislaine_book_path_identity._BookScanBudget(1024, 8, None)
        with patch_family((ghislaine_book_path_identity, ghislaine_book_journal, ghislaine_book_workspace_cleanup, books), '_book_target_version', side_effect=OSError(errno.EIO, 'fixture')):
            self.assert_refused(lambda: ghislaine_book_path_identity._bounded_book_digest(artifact, budget()), OSError)
        for code in sorted(ghislaine_book_path_identity._UNSUPPORTED_BOOK_IO_ERRORS):
            with self.subTest(errno=code), patch_family((ghislaine_book_path_identity, ghislaine_book_journal, ghislaine_book_workspace_cleanup, books), '_book_target_version', side_effect=OSError(code, 'fixture')), \
                    self.assertRaises(OSError) as caught:
                ghislaine_book_path_identity._bounded_book_digest(artifact, budget())
            self.assertEqual(code, caught.exception.errno)

    def test_original_checks_report_io_errors_as_refusals(self):
        artifact = self.root / 'state.json'
        artifact.write_bytes(b'{}')
        info = artifact.lstat()
        row = {'old_sha256': 'x', 'old_file_identity': [info.st_dev, info.st_ino, info.st_size,
                                                         info.st_mtime_ns, info.st_mode, info.st_nlink]}
        budget = ghislaine_book_path_identity._BookScanBudget(1024, 8, None)
        with patch_family((ghislaine_book_path_identity, ghislaine_book_journal, ghislaine_book_workspace_cleanup, books), '_book_target_version', side_effect=OSError(errno.EIO, 'fixture')):
            self.assert_refused(lambda: ghislaine_book_path_identity._validate_byte_original(row, artifact), OSError)
            self.assert_refused(lambda: ghislaine_book_path_identity._validate_stream_original(row, artifact, budget), OSError)


class BookIoErrorCoverageTests(unittest.TestCase):
    """One check per decorated family, so dropping any decorator fails a test."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / 'artifact'
        self.path.write_bytes(b'bytes')
        info = self.path.lstat()
        identity = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_mode, info.st_nlink]
        self.row = {'path': 'artifact', 'existed': True, 'old_sha256': '0' * 64, 'new_sha256': '0' * 64,
                    'old_file_identity': identity, 'new_file_identity': identity}
        self.version = ghislaine_book_path_identity._book_info_version(info)
        # A stream row journals its replacement identity as [dev, ino].
        self.stream_row = {**self.row, 'new_file_identity': identity[:2]}

    def refused(self, call):
        failing = OSError(errno.EIO, 'fixture')
        with patch_family((ghislaine_book_path_identity, ghislaine_book_journal, ghislaine_book_workspace_cleanup, books), '_book_target_version', side_effect=failing), \
                self.assertRaises(ValueError) as caught:
            call()
        self.assertIs(failing, caught.exception.__cause__, caught.exception)

    def test_every_decorated_family_reports_io_errors_as_refusals(self):
        budget = lambda: ghislaine_book_path_identity._BookScanBudget(1024, 8, None)
        workspace = self.root / '.book-switch-fixture'
        workspace.mkdir()
        (workspace / 'old-0').write_bytes(b'bytes')
        stream_data = {'phase': 'committed', 'entries': [self.row],
                       'stream_limits': {'bytes': 1024, 'entries': 8}}
        calls = {
            'stream target': lambda: ghislaine_book_path_identity._validate_stream_target(self.row, self.path, self.version, budget()),
            'moved stream original': lambda: ghislaine_book_path_identity._validate_moved_stream_original(
                self.row, self.path, self.version, budget()),
            'moved byte original': lambda: ghislaine_book_path_identity._validate_moved_byte_original(self.row, self.path, self.version),
            'moved byte replacement': lambda: ghislaine_book_path_identity._validate_moved_byte_replacement(self.row, self.path),
            'byte replacement': lambda: ghislaine_book_path_identity._validate_byte_replacement(self.row, self.path),
            'stream replacement': lambda: ghislaine_book_path_identity._validate_stream_replacement(
                self.stream_row, self.path, budget()),
            'committed targets': lambda: ghislaine_book_workspace_cleanup._verify_committed_stream_targets(
                [self.stream_row], [self.path], budget()),
            'stream workspace': lambda: ghislaine_book_workspace_cleanup._validate_stream_workspace_for_cleanup(workspace, stream_data),
            'byte workspace': lambda: ghislaine_book_workspace_cleanup._validate_byte_workspace_for_cleanup(
                workspace, {'phase': 'committed', 'entries': [self.row]}),
        }
        for label, call in calls.items():
            with self.subTest(label):
                self.refused(call)

    def test_staging_reads_are_refusals(self):
        (self.root / 'state.json').write_bytes(b'old')
        failing = PermissionError(errno.EACCES, 'fixture')
        version = ghislaine_book_path_identity._book_target_version
        def unreadable_target(path):
            if Path(path).name == 'state.json':
                raise failing
            return version(path)
        with patch_family((ghislaine_book_path_identity, ghislaine_book_journal, ghislaine_book_workspace_cleanup, books), '_book_target_version', side_effect=unreadable_target), \
                self.assertRaisesRegex(ValueError, 'could not be read during staging') as caught:
            with books.ensure_book_state(self.root):
                books.apply_book_state_locked(self.root, {'state.json': b'new'}, [])
        self.assertIs(failing, caught.exception.__cause__)
        self.assertEqual(b'old', (self.root / 'state.json').read_bytes())
        self.assertFalse((self.root / books.JOURNAL).exists())

    def test_an_unreadable_workspace_is_not_treated_as_absent(self):
        # os.path.lexists reported EACCES as "absent", so cleanup retired the
        # journal while the workspace remained.
        workspace = self.root / '.book-switch-fixture'
        self.assertFalse(ghislaine_book_path_identity._is_book_workspace_present(workspace))
        self.assertFalse(ghislaine_book_path_identity._is_book_workspace_present(self.path / 'below-a-file'))
        workspace.mkdir()
        self.assertTrue(ghislaine_book_path_identity._is_book_workspace_present(workspace))
        lstat = os.lstat
        def denied(path, *args, **kwargs):
            if Path(path) == workspace:
                raise PermissionError(errno.EACCES, 'fixture')
            return lstat(path, *args, **kwargs)
        with patch.object(books.os, 'lstat', side_effect=denied):
            with self.assertRaisesRegex(ValueError, 'workspace could not be read'):
                ghislaine_book_path_identity._is_book_workspace_present(workspace)
            self.assertTrue(os.path.lexists(workspace) is False)   # what lexists used to report
        for code in sorted(ghislaine_book_path_identity._UNSUPPORTED_BOOK_IO_ERRORS):
            with self.subTest(errno=code), patch.object(
                    books.os, 'lstat', side_effect=OSError(code, 'fixture')), \
                    self.assertRaises(OSError) as caught:
                ghislaine_book_path_identity._is_book_workspace_present(workspace)
            self.assertEqual(code, caught.exception.errno)


class UnreadablePathTests(unittest.TestCase):
    """exists() and is_symlink() answer False for an unreadable path from Python 3.14 on (#3804).

    Earlier versions raise, which is what refused the operation. The fixture gives the 3.14
    answers on every version, so these tests fail on any version if a check goes back to them."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def deny(self, denied):
        def is_denied(path):
            return path == denied or denied in path.parents

        def denying(name):
            original = getattr(Path, name)

            def read(path, *args, **kwargs):
                if is_denied(path):
                    raise PermissionError(errno.EACCES, 'fixture', str(path))
                return original(path, *args, **kwargs)
            return read

        def answer(name):
            original = getattr(Path, name)
            return lambda path, *args, **kwargs: not is_denied(path) and original(path, *args, **kwargs)
        stack = contextlib.ExitStack()
        for name, replacement in (('exists', answer('exists')), ('is_symlink', answer('is_symlink')),
                                  ('stat', denying('stat')), ('lstat', denying('lstat'))):
            stack.enter_context(patch.object(Path, name, replacement))
        return stack

    def test_an_unreadable_target_is_not_a_missing_target(self):
        target = self.root / 'scripts' / 'Demo.json'
        target.parent.mkdir()
        row = {'path': 'scripts/Demo.json', 'existed': False}
        budget = ghislaine_book_path_identity._BookScanBudget(1024, 8, None)
        ghislaine_book_path_identity._validate_stream_target(row, target, None, budget)    # nothing there: accepted
        self.assertEqual(target, ghislaine_book_journal._get_path(self.root, row['path']))
        target.write_bytes(b'book')
        with self.assertRaisesRegex(ValueError, 'changed during stream staging'):
            ghislaine_book_path_identity._validate_stream_target(row, target, None, budget)    # something appeared: refused
        with self.deny(target.parent):
            with self.assertRaisesRegex(ValueError, 'could not be read') as caught:
                ghislaine_book_path_identity._validate_stream_target(row, target, None, budget)
            self.assertIsInstance(caught.exception.__cause__, PermissionError)
            with self.assertRaises(PermissionError):
                ghislaine_book_journal._get_path(self.root, row['path'])

    @unittest.skipIf(os.name == 'nt', 'needs a symlink')
    def test_a_link_is_still_refused_as_a_target(self):
        (self.root / 'real').write_bytes(b'book')
        for existed, destination in ((True, 'real'), (False, 'missing')):
            with self.subTest(destination):
                name = 'link-to-' + destination
                link = self.root / name
                link.symlink_to(self.root / destination)
                with self.assertRaisesRegex(ValueError, 'changed during stream staging'):
                    # With its own version, so the version check cannot refuse it first.
                    ghislaine_book_path_identity._validate_stream_target({'path': name, 'existed': existed}, link,
                                                  ghislaine_book_path_identity._book_target_version(link),
                                                  ghislaine_book_path_identity._BookScanBudget(1024, 8, None))
                with self.assertRaisesRegex(ValueError, 'Unsafe book artifact path'):
                    ghislaine_book_journal._get_path(self.root, name)

    def test_a_snapshot_never_reads_an_unreadable_file_as_an_empty_one(self):
        files = {'state.json': b'{"active_book_id":"book"}', 'annotated_script.json': b'[]',
                 'voice_config.json': b'{"ALICE":{}}'}
        empty = books.get_book_snapshot(self.root, allow_missing_script=True)
        self.assertIsNone(empty['script_sha256'])                  # really missing: allowed
        for name, content in files.items():
            (self.root / name).write_bytes(content)
        for name in files:
            with self.subTest(name), self.deny(self.root / name), self.assertRaises(PermissionError):
                books.get_book_snapshot(self.root, allow_missing_script=True)

    @unittest.skipIf(os.name == 'nt', 'needs a symlink')
    def test_a_broken_link_or_a_file_as_parent_is_still_missing(self):
        (self.root / 'file').write_bytes(b'book')
        self.assertIsNone(ghislaine_book_path_identity._get_book_path_info(self.root / 'file' / 'under'))
        empty = books.get_book_snapshot(self.root / 'file', allow_missing_script=True)
        self.assertEqual((None, {}, 'active_book'), (empty['script_bytes'], empty['voices'], empty['book_id']))
        with self.assertRaises(FileNotFoundError):
            books.get_book_snapshot(self.root / 'file')
        for name in ('state.json', 'annotated_script.json', 'voice_config.json'):
            link = self.root / name
            link.symlink_to(self.root / 'none')
            self.assertIsNone(ghislaine_book_path_identity._get_book_path_info(link, follow_symlinks=True))
        with self.assertRaisesRegex(ValueError, 'must be a regular file'):
            books.get_book_snapshot(self.root, allow_missing_script=True)
        with self.assertRaisesRegex(ValueError, 'must be a regular file'):
            books.get_book_snapshot(self.root)

    @unittest.skipIf(os.name == 'nt' or getattr(os, 'geteuid', lambda: 0)() == 0,
                     'needs folder permissions that apply to this user')
    def test_recovery_keeps_its_record_when_the_target_folder_is_unreadable(self):
        content = b'book'
        target = self.root / 'scripts' / 'Demo.json'
        target.parent.mkdir()
        target.write_bytes(content)
        version = ghislaine_book_path_identity._book_target_version(target)
        workspace = self.root / '.book-switch-fixture'
        workspace.mkdir()
        info = workspace.lstat()
        ghislaine_book_journal._save_journal(self.root, {
            'version': 2, 'phase': 'publishing', 'workspace': workspace.name,
            'workspace_identity': [info.st_dev, info.st_ino],
            'stream_limits': {'bytes': 1000, 'entries': 10},
            'entries': [{'path': 'scripts/Demo.json', 'existed': False, 'old_sha256': None,
                         'new_sha256': hashlib.sha256(content).hexdigest(),
                         'new_file_identity': list(version[:2])}]})
        journal = (self.root / books.JOURNAL).read_bytes()
        self.addCleanup(target.parent.chmod, 0o755)
        target.parent.chmod(0)
        with self.assertRaises((ValueError, PermissionError)):
            books.recover_book_state_locked(self.root)
        target.parent.chmod(0o755)
        self.assertEqual(journal, (self.root / books.JOURNAL).read_bytes())
        self.assertTrue(workspace.is_dir())
        self.assertEqual(content, target.read_bytes())


if __name__ == '__main__':
    unittest.main()
