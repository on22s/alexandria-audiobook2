"""The preparer, corpus CLI and ZIP publisher must lock only regular files."""
from contextlib import redirect_stderr
import errno
import io
import os
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile  # noqa: F401
from tests.test_support import skip_unless_symlink

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[2]), *sys.path]):
    import alexandria_file_lock as locks
    import alexandria_run_manifest as manifest
    import alexandria_zip_publication as publication
    import corpus_run_report as corpus


CLIENTS = {
    manifest: '.alexandria_preparer.lock',
    corpus: '.corpus.lock',
    publication: '.book.zip.volumes.lock',
}


class PreparerFileLockTests(unittest.TestCase):
    def run_client(self, client, root, while_locked):
        if client is manifest:
            fd = manifest.acquire_run_lock(root / 'dataset_temp')
            try:
                while_locked()
            finally:
                os.close(fd)
        elif client is publication:
            with publication.ensure_zip_family_readable(root / 'book.zip'):
                while_locked()
        else:
            argv = ['report', '--repo', str(root), '--output-dir', str(root), '--pairs', 'pairs.json']
            error = io.StringIO()
            with patch.object(sys, 'argv', argv), redirect_stderr(error), \
                    patch.object(corpus, 'run_corpus', side_effect=lambda *args: while_locked() or 0) as run:
                if corpus.main():
                    run.assert_not_called()
                    self.assertIn('Corpus report failed:', error.getvalue())
                    raise OSError(error.getvalue())
                run.assert_called_once()

    def assert_refused(self, client, root):
        with patch.object(client, 'acquire_exclusive_file_lock') as acquire:
            with self.assertRaises((OSError, manifest.RunStateError)) as caught:
                self.run_client(client, root, lambda: self.fail('entered with an unsafe lock'))
            self.assertNotIsInstance(caught.exception, publication.ZipFamilyBusyError)
            acquire.assert_not_called()

    @skip_unless_symlink
    @example(name='book', payload=None)
    @example(name='part_01', payload=b'keep')
    @given(name=st.text(alphabet='abc123_-', min_size=1, max_size=12),
           payload=st.one_of(st.none(), st.binary(max_size=64)))
    def test_lock_links_never_create_or_lock_the_target(self, name, payload):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / name
            if payload is not None:
                target.write_bytes(payload)
            for client, filename in CLIENTS.items():
                lock = root / filename
                lock.symlink_to(target.name)
                self.assert_refused(client, root)
                self.assertTrue(lock.is_symlink())
                if payload is None:
                    self.assertFalse(target.exists())
                else:
                    self.assertEqual(payload, target.read_bytes())

    @skip_unless_symlink
    def test_link_swap_at_open_and_inherited_alias_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / 'missing'
            for client, filename in CLIENTS.items():
                lock = root / filename
                lock.touch()
                api, function = (os, 'open')
                if os.name == 'nt':
                    import _winapi
                    api, function = _winapi, 'CreateFile'
                original = getattr(api, function)

                def swap(path, *args, lock=lock, original=original, **kwargs):
                    if Path(path) == lock:
                        lock.unlink()
                        lock.symlink_to(target)
                    return original(path, *args, **kwargs)

                with self.subTest(filename=filename), patch.object(api, function, swap):
                    self.assert_refused(client, root)
                    self.assertTrue(lock.is_symlink())
                    self.assertFalse(target.exists())
            with target.open('w+b') as stream, patch.dict(os.environ, {manifest.LOCK_ENV: str(stream.fileno())}):
                with self.assertRaises(manifest.RunStateError):
                    manifest.acquire_run_lock(root / 'dataset_temp')
                os.fstat(stream.fileno())

    @skip_unless_symlink
    def test_linked_directory_policy_matches_each_client(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / 'destination'
            target.mkdir()
            alias = root / 'alias'
            alias.symlink_to(target, target_is_directory=True)
            for client in (manifest, publication):
                with self.subTest(client=client.__name__):
                    self.assert_refused(client, alias)
                    self.assertEqual([], list(target.iterdir()))
            lock = target / CLIENTS[corpus]
            with patch.object(corpus, 'check_lock_directory', wraps=locks.check_lock_directory) as check:
                self.run_client(corpus, alias, lambda: self.assertTrue(lock.is_file()))
            check.assert_called_once_with(target.resolve())
            self.assertEqual([lock], list(target.iterdir()))

    def test_nonregular_files_are_refused_before_locking(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for client, filename in CLIENTS.items():
                lock = root / filename
                with self.subTest(filename=filename, kind='directory'):
                    lock.mkdir()
                    self.assert_refused(client, root)
                    lock.rmdir()
                if hasattr(os, 'mkfifo'):
                    with self.subTest(filename=filename, kind='fifo'):
                        os.mkfifo(lock)
                        # A reader lets a write-only open reach the descriptor check.
                        reader = os.open(lock, os.O_RDONLY | os.O_NONBLOCK)
                        try:
                            with patch.object(os, 'open', wraps=os.open) as opened:
                                self.assert_refused(client, root)
                        finally:
                            os.close(reader)
                        path, flags, _ = opened.call_args.args
                        self.assertEqual(path, lock)
                        if client is corpus:
                            self.assertEqual(flags & os.O_ACCMODE, os.O_WRONLY)
                            self.assertTrue(flags & os.O_APPEND)
                        self.assertTrue(flags & os.O_NONBLOCK)
                        self.assertTrue(flags & os.O_NOFOLLOW)
                        self.assertTrue(lock.is_fifo())

    def test_a_folder_with_the_name_of_a_zip_lock_is_named(self):
        """#4228: Linux calls the folder EISDIR, and Windows calls it access denied."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            lock = root / CLIENTS[publication]
            lock.mkdir()
            journal = root / 'book.zip.volumes.pending.json'
            journal.write_text('')  # Only an output with a record of a stopped run takes the lock at the start.
            denied = PermissionError(errno.EACCES, 'Permission denied', str(lock))
            for system, opening in (('this one', {'wraps': publication.open_lock_file}), ('Windows', {'side_effect': denied})):
                with self.subTest(system=system), patch.object(publication, 'open_lock_file', **opening):
                    for step in (lambda: self.run_client(publication, root, self.fail),
                                 lambda: publication.ensure_zip_output_ready(root / 'book.zip')):
                        with self.assertRaises(publication.ZipPublicationError) as caught:
                            step()
                        self.assertNotIsInstance(caught.exception, publication.ZipFamilyBusyError)
                        self.assertEqual(f'ZIP publication lock must be a regular file without links: {lock}',
                                         str(caught.exception))
            self.assertEqual([lock, journal], sorted(root.iterdir()))

    def test_a_zip_lock_that_this_user_may_not_open_keeps_the_error_of_the_system(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            lock = root / CLIENTS[publication]
            denied = PermissionError(errno.EACCES, 'Permission denied', str(lock))
            for exists in (False, True):
                if exists:
                    lock.touch()
                with self.subTest(exists=exists), patch.object(publication, 'open_lock_file', side_effect=denied), \
                        self.assertRaises(PermissionError) as caught:
                    self.run_client(publication, root, self.fail)
                self.assertIs(denied, caught.exception)

    def test_corpus_reuses_a_write_only_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            lock = root / '.corpus.lock'
            lock.write_bytes(b'keep')
            lock.chmod(0o200)
            with lock.open('ab') as other:
                def check_contention():
                    with self.assertRaises(OSError):
                        locks.acquire_exclusive_file_lock(other.fileno())

                self.run_client(corpus, root, check_contention)
                locks.acquire_exclusive_file_lock(other.fileno())
            lock.chmod(0o600)
            self.assertEqual(b'keep', lock.read_bytes())

    def test_windows_opens_the_link_itself_and_closes_an_unconverted_handle(self):
        api = SimpleNamespace(CreateFile=Mock(return_value=29), CloseHandle=Mock(),
                              GENERIC_READ=0x80000000, GENERIC_WRITE=0x40000000, NULL=0)
        runtime = SimpleNamespace(open_osfhandle=Mock(return_value=7))
        windows = SimpleNamespace(name='nt', O_RDWR=2, O_WRONLY=1, O_APPEND=8, O_BINARY=0x8000,
                                  O_NOINHERIT=0x80, fspath=os.fspath,
                                  fstat=Mock(return_value=SimpleNamespace(st_mode=stat.S_IFREG,
                                                                         st_file_attributes=0x400)),
                                  close=Mock())
        with patch.dict(sys.modules, _winapi=api, msvcrt=runtime), patch.object(locks, 'os', windows):
            with self.assertRaises(OSError):
                locks.open_lock_file('book.lock')
            api.CreateFile.assert_called_once_with('book.lock', 0xC0000000, 3, 0, 4, 0x00200000, 0)
            runtime.open_osfhandle.assert_called_once_with(29, 0x8082)
            windows.close.assert_called_once_with(7)
            api.CloseHandle.assert_not_called()
            runtime.open_osfhandle.side_effect = OSError('conversion failed')
            with self.assertRaisesRegex(OSError, 'conversion failed'):
                locks.open_lock_file('.corpus.lock', append=True)
            api.CreateFile.assert_called_with('.corpus.lock', 0x40000000, 3, 0, 4, 0x00200000, 0)
            runtime.open_osfhandle.assert_called_with(29, 0x8089)
            api.CloseHandle.assert_called_once_with(29)
            windows.close.assert_called_once_with(7)

    def test_invalid_descriptor_and_stat_error_close_the_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for failure in (SimpleNamespace(st_mode=stat.S_IFCHR),
                            SimpleNamespace(st_mode=stat.S_IFREG, st_file_attributes=0x400),
                            OSError('stat failed')):
                for client in CLIENTS:
                    with self.subTest(client=client.__name__, failure=failure):
                        with patch.object(os, 'fstat', side_effect=[failure]) as check:
                            self.assert_refused(client, root)
                        fd, = check.call_args.args
                        with self.assertRaises(OSError) as caught:
                            os.fstat(fd)
                        self.assertEqual(errno.EBADF, caught.exception.errno)

    def test_regular_file_excludes_contenders_and_releases_on_exit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for client, filename in CLIENTS.items():
                lock = root / filename
                lock.write_bytes(b'keep')

                def check_contention(client=client, lock=lock):
                    with lock.open('r+b') as other:
                        with self.assertRaises(OSError):
                            locks.acquire_exclusive_file_lock(other.fileno())
                    expected = {manifest: manifest.RunStateError, publication: publication.ZipFamilyBusyError,
                                corpus: OSError}
                    with self.assertRaises(expected[client]):
                        self.run_client(client, root, lambda: self.fail('second owner'))

                with self.subTest(filename=filename):
                    self.run_client(client, root, check_contention)
                    self.run_client(client, root, check_contention)
                    self.assertEqual(b'keep', lock.read_bytes())

    def test_invalid_volume_releases_the_family_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'book.zip'
            bad = output.parent / '.book_vol02.zip.volumes.lock'
            bad.mkdir()
            names = ['book_vol01.zip', 'book_vol02.zip']
            with self.assertRaises((OSError, publication.ZipPublicationError)):
                with publication.apply_zip_volume_set(output, names):
                    self.fail('staged with an invalid volume lock')
            bad.rmdir()
            with publication._ensure_locks(output) as acquire:
                acquire(names)
