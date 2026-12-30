"""One place says why the system refused a file (#3836 to #3840).

The Windows rows give the real function a Windows `os`, because a path of
Windows and its error numbers mean nothing to the `os` of Linux.
"""
import ctypes
import errno
import json
import ntpath
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import external_tts_design
import file_access
from book_state_transaction import get_book_fault_response
from core import AppError
from file_access import (DENIED, IN_USE, PATH_TOO_LONG, READ_ONLY, TakeCopyError, get_data_folder_warning,
                         get_file_problem, get_file_refusal, get_task_failure_text)
from generation_checkpoint_deltas import GenerationCheckpointDeltas
from generation_checkpoint_shards import GenerationCheckpointShards
from tests.test_files_in_use import build_deep_folder, locked_folder
from voice_storage import raise_book_fault
import ghislaine_book_path_identity

CATALOGS = Path(__file__).parent.parent / 'static' / 'i18n'
FOLDER = 'C:\\Users\\Synthetic Reader\\books'
BOOK = FOLDER + '\\Plain.json'
LIMIT = 4095 if sys.platform.startswith('linux') else 1023


def build_error(kind, number, filename=None, winerror=None, filename2=None, cause=None):
    error = kind(number, 'Access is denied') if filename is None else kind(
        number, 'Access is denied', filename, None, filename2)
    if winerror is not None:
        error.winerror = winerror
    error.__cause__ = cause
    return error


class WindowsAnswers(unittest.TestCase):
    """What Windows reports, and what the app makes of it."""

    def setUp(self):
        self.open_files, self.read_only, self.existing = set(), set(), set()
        # The real lexists of Windows asks the disk, and these files are not on it.
        paths = SimpleNamespace(**{**vars(ntpath), 'lexists': self.existing.__contains__})
        system = SimpleNamespace(name='nt', path=paths, fsdecode=os.fsdecode, PathLike=os.PathLike,
                                 walk=lambda path: iter(()))
        for name, value in dict(os=system, _is_open_elsewhere=self.open_files.__contains__,
                                is_windows_read_only=self.read_only.__contains__,
                                are_long_windows_paths_enabled=lambda: False).items():
            patcher = patch.object(file_access, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def assert_problem(self, kind, path, error, *paths):
        problem = get_file_problem(error, *paths)
        self.assertEqual((kind, path), (problem.kind, problem.path))

    def test_the_same_error_number_has_three_reasons(self):
        error = build_error(PermissionError, 13, BOOK, 5)
        self.assert_problem(DENIED, BOOK, error)
        self.read_only.add(BOOK)
        self.assert_problem(READ_ONLY, BOOK, error)
        self.open_files.add(BOOK)
        self.assert_problem(IN_USE, BOOK, error)

    def test_a_replacement_names_the_file_that_blocks_it(self):
        self.open_files.add(BOOK)
        refused = build_error(PermissionError, 13, BOOK + '.tmp', 5, BOOK)
        self.assert_problem(IN_USE, BOOK, refused)
        # export_file_io then tries ReplaceFileW, which gives a number and no name.
        for kind, number, winerror in ((PermissionError, 13, 32), (OSError, 22, 1175)):
            self.assert_problem(IN_USE, BOOK, build_error(kind, number, winerror=winerror, cause=refused))
        # The other program let go, or this user may not change the file. The app's own new version is not named.
        self.open_files.clear()
        for winerror, kind in ((32, IN_USE), (5, DENIED)):
            self.assert_problem(kind, BOOK, build_error(PermissionError, 13, winerror=winerror, cause=refused))
        # Unless that new version is the open one.
        self.open_files.add(BOOK + '.tmp')
        self.assert_problem(IN_USE, BOOK + '.tmp', build_error(PermissionError, 13, winerror=32, cause=refused))

    def test_a_direct_replacement_names_the_file_that_the_user_knows(self):
        """#3888: os.replace names the app's temporary file first and the user's file second."""
        temporary = FOLDER + '\\tmp4f2a.json'
        self.existing.add(BOOK)
        for kind, number, winerror, problem in ((PermissionError, 13, 5, DENIED), (PermissionError, 13, 32, IN_USE),
                                                (OSError, 22, 1224, IN_USE)):   # 1224: mapped into memory.
            with self.subTest(winerror=winerror):
                self.assert_problem(problem, BOOK, build_error(kind, number, temporary, winerror, BOOK))
        self.read_only.add(BOOK)
        refused = build_error(PermissionError, 13, temporary, 5, BOOK)
        self.assert_problem(READ_ONLY, BOOK, refused)
        # The open file is the reason, whichever of the two it is.
        self.open_files.add(temporary)
        self.assert_problem(IN_USE, temporary, refused)
        self.open_files.add(BOOK)
        self.assert_problem(IN_USE, BOOK, refused)

    def test_a_refused_new_name_is_not_named(self):
        """A backup moves the user's file to a name that is still free, so the first name is the one to show."""
        backup = FOLDER + '\\Plain.json.backup'
        self.existing.add(BOOK)
        for winerror, problem in ((5, DENIED), (32, IN_USE)):
            with self.subTest(winerror=winerror):
                self.assert_problem(problem, BOOK, build_error(PermissionError, 13, BOOK, winerror, backup))

    def test_a_sharing_violation_is_in_use_after_the_other_program_let_go(self):
        self.assert_problem(IN_USE, BOOK, build_error(PermissionError, 13, BOOK, 32))
        nameless = build_error(PermissionError, 13, winerror=32)
        self.assert_problem(IN_USE, None, nameless)
        self.assertEqual('error.file.in_use_unnamed', get_file_refusal(nameless).key)
        # A cleanup that failed too must not give its file name to a full disk or to another refusal.
        cleanup = build_error(PermissionError, 13, BOOK, 32)
        self.open_files.add(BOOK)
        self.assert_problem(IN_USE, BOOK, build_error(OSError, 22, BOOK, 1224))      # Mapped into memory.
        self.assertIsNone(get_file_problem(build_error(OSError, 28, BOOK, 112)))     # A full disk, whatever is open.
        gone = build_error(FileNotFoundError, 2, BOOK + '.tmp', 2, BOOK)
        for cause in (cleanup, gone):
            self.assertIsNone(get_file_problem(build_error(OSError, 28, winerror=112, cause=cause)))
        self.assert_problem(IN_USE, None, build_error(PermissionError, 13, winerror=32, cause=cleanup))
        other = build_error(PermissionError, 13, BOOK + '.tmp', 5, BOOK)
        self.assert_problem(DENIED, 'C:\\own.json', build_error(PermissionError, 13, 'C:\\own.json', 5, cause=other))

    def test_a_denied_file_without_a_name_is_not_called_in_use(self):
        self.assertIsNone(get_file_refusal(build_error(PermissionError, 13, winerror=5)))

    def test_unc_roots_hide_the_host_and_share_but_files_keep_their_name(self):
        roots = (
            r'\\server\share',
            r'\\?\UNC\server\share',
            r'\\?\unc\host\Music$',
            r'\\?\UNC/server/share',
            r'\\.\UNC\server\share',
            r'\\.\unc\host\alice',
            r'\\?\C:',
            r'\\.\C:',
            r'\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}',
            'C:',
        )
        suffixes = (
            ('', 'this folder'),
            ('\\', 'this folder'),
            ('\\.', 'this folder'),
            ('\\..', 'this folder'),
            ('\\sub\\..', 'this folder'),
            ('\\books\\', 'books'),
            ('\\book.txt', 'book.txt'),
        )
        cases = [(root + suffix, target) for root in roots for suffix, target in suffixes]
        cases.extend([
            ('//./UNC/server/share', 'this folder'),
            (r'\\server\\share', 'this folder'),
            ('\\\\?\\C:\\Users\\alice\\books\\', 'books'),
            (r'\\server', 'this folder'),
            (r'\\?\UNC\server', 'this folder'),
            (r'\\.\UNC\server', 'this folder'),
            (r'\\?\UNC', 'this folder'),
            (r'\\.\UNC', 'this folder'),
            (r'\\?\UNC\\server\share', 'this folder'),
            ('.', 'this folder'),
            ('..', 'this folder'),
        ])
        for path, target in cases:
            with self.subTest(path=path):
                error = build_error(PermissionError, 13, path, 5)
                refusal = get_file_refusal(error)
                self.assertEqual('error.file.denied', refusal.key)
                self.assertEqual({'name': target}, refusal.values)
                self.assertEqual(file_access.FILE_MESSAGES[refusal.key].format(name=target), refusal.message)

    def test_a_missing_file_is_too_long_only_past_the_limit(self):
        def missing(length, winerror):
            return build_error(FileNotFoundError, 2, 'C:\\' + 'd' * (length - 3), winerror)
        for length, winerror, limit in ((259, 2, None), (260, 2, 259), (247, 3, None), (248, 3, 247)):
            with self.subTest(length=length, winerror=winerror):
                problem = get_file_problem(missing(length, winerror))
                self.assertEqual(limit, problem and problem.limit)
        with patch.object(file_access, 'are_long_windows_paths_enabled', lambda: True):
            self.assertIsNone(get_file_problem(missing(300, 2)))

    def test_the_search_for_an_open_file_in_a_folder_has_a_limit(self):
        names = [f'{number}.wav' for number in range(5)]
        with patch.object(file_access, '_is_open_elsewhere', side_effect=lambda path: path.endswith('4.wav')) as asked, \
                patch.object(file_access.os, 'walk', return_value=[(FOLDER, [], names)]):
            self.assertEqual('4.wav', file_access._find_open_file(FOLDER)[-5:])
            asked.reset_mock()
            with patch.object(file_access, '_MAX_FOLDER_ENTRIES', 3):
                self.assertIsNone(file_access._find_open_file(FOLDER))
        self.assertEqual(4, asked.call_count)    # The folder itself and three files.

    def test_the_sentences_name_the_file_and_no_folder(self):
        cases = [(build_error(PermissionError, 13, BOOK, 32), 'error.file.in_use'),
                 (build_error(PermissionError, 13, BOOK, 5), 'error.file.denied'),
                 (build_error(FileNotFoundError, 2, FOLDER + 'x' * 300, 2), 'error.file.path_too_long')]
        for error, key in cases:
            with self.subTest(key=key):
                refusal = get_file_refusal(error)
                self.assertEqual(key, refusal.key)
                self.assertNotIn('Synthetic Reader', refusal.message + json.dumps(refusal.values))
                self.assertEqual(refusal.message, get_task_failure_text(error))
                self.assertEqual('Plain.json' in refusal.message, key != 'error.file.path_too_long')

    def test_the_start_warns_only_above_the_limit(self):
        self.assertIsNone(get_data_folder_warning('C:\\' + 'd' * 149))
        warning = get_data_folder_warning('C:\\' + 'd' * 150)
        self.assertIn('has 153 characters', warning)
        self.assertIn('more than 152', warning)
        with patch.object(file_access, 'are_long_windows_paths_enabled', lambda: True):
            self.assertIsNone(get_data_folder_warning('C:\\' + 'd' * 150))


class Catalogs(unittest.TestCase):
    def test_every_sentence_is_the_english_catalog_text(self):
        catalog = json.loads((CATALOGS / 'ui.en.json').read_text(encoding='utf-8'))
        problems = [file_access.FileProblem(IN_USE, BOOK.replace('\\', '/')), file_access.FileProblem(IN_USE),
                    file_access.FileProblem(READ_ONLY, '/books/Plain.json'),
                    file_access.FileProblem(DENIED, '/books/Plain.json'),
                    file_access.FileProblem(PATH_TOO_LONG, '/books/Plain.json', 300, 259),
                    file_access.FileProblem(PATH_TOO_LONG)]
        keys = set()
        for problem in problems:
            with self.subTest(problem=problem), patch.object(file_access, 'get_file_problem', return_value=problem), \
                    patch.object(file_access, 'os', SimpleNamespace(name='nt', path=os.path)):
                refusal = get_file_refusal(OSError())
                self.assertEqual(catalog[refusal.key].format(**refusal.values), refusal.message)
                keys.add(refusal.key)
        for take in ('take-1.wav', None):
            refusal = get_file_refusal(TakeCopyError(OSError(errno.EIO, 'Input/output error'), take))
            self.assertEqual(catalog[refusal.key].format(**refusal.values), refusal.message)
            keys.add(refusal.key)
        self.assertEqual({key for key in catalog if key.startswith('error.file.')}, keys)


@unittest.skipIf(os.name == 'nt', 'Windows has its own rows above and in test_files_in_use')
class PosixAnswers(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def test_a_denied_file_keeps_the_answer_of_the_caller(self):
        error = PermissionError(errno.EACCES, 'Permission denied', '/srv/books/Plain.json')
        self.assertEqual(DENIED, get_file_problem(error).kind)
        self.assertIsNone(get_file_refusal(error))
        self.assertEqual('PermissionError (Permission denied)', get_task_failure_text(error))

    def test_a_real_refused_replacement_names_the_file_that_the_user_knows(self):
        """#3888: a replacement that is refused gives both names, the app's temporary file first."""
        temporary, book, free = (self.root / name for name in ('tmp4f2a.json', 'Plain.json', 'Free.json'))
        temporary.write_text('new')
        book.write_text('old')
        with locked_folder(self.root):
            for target, named in ((book, book), (free, temporary)):
                with self.subTest(target=target.name), self.assertRaises(PermissionError) as caught:
                    os.replace(temporary, target)
                problem = get_file_problem(caught.exception)
                self.assertEqual((DENIED, str(named)), (problem.kind, problem.path))

    def test_a_name_and_a_path_have_their_own_limits(self):
        for path, limit in ((self.root / ('n' * 256), 255), (build_deep_folder(self.root, LIMIT + 1), LIMIT)):
            with self.subTest(limit=limit), self.assertRaises(OSError) as caught:
                path.touch()
            refusal = get_file_refusal(caught.exception)
            self.assertEqual({'length': limit + 1, 'limit': limit}, refusal.values)

    def test_other_failures_keep_their_reason_without_a_folder(self):
        self.assertIsNone(get_file_refusal(ValueError('no file')))
        self.assertIsNone(get_file_refusal(FileNotFoundError(2, 'No such file', '/srv/books/Plain.json')))
        self.assertEqual('Cannot read Plain.json', get_task_failure_text(ValueError('Cannot read /srv/books/Plain.json')))
        self.assertEqual('KeyError', get_task_failure_text(type('KeyError', (Exception,), {})()))
        # An error of our own code, with a sentence and no error number.
        self.assertEqual('launch of tool failed', get_task_failure_text(OSError('launch of /srv/PrivateShelf/tool failed')))

    def test_a_worker_that_cannot_write_its_checkpoint_gives_the_limit(self):
        # Room for the header and its lock, not for the folder of the parts.
        folder = build_deep_folder(self.root, LIMIT - 1 - 60)
        folder.mkdir(parents=True)
        for save in (lambda path: GenerationCheckpointShards(path, {}).save_chunks([{'a': 1}]),
                     lambda path: GenerationCheckpointDeltas(path).save_checkpoint({'a': 1})):
            with self.subTest(save=save), self.assertRaises(OSError) as caught:
                save(folder / 'annotated_script.json.threepass_checkpoint.json')
            self.assertEqual(errno.ENAMETOOLONG, caught.exception.errno)
            self.assertIn(f'This system allows {LIMIT}.', str(caught.exception))
            self.assertNotIn(str(self.root), str(caught.exception))

    def test_another_checkpoint_failure_is_not_changed(self):
        with self.assertRaises(FileNotFoundError):
            with file_access.explain_long_path():
                (self.root / 'missing' / 'part').touch()


class BookFaults(unittest.TestCase):
    """The routes of a book and of its voices give the reason with its values."""

    def test_the_answer_of_a_book_route_has_the_reason_and_its_values(self):
        path = os.path.abspath('d' * (file_access._MAX_POSIX_PATH + 1))
        error = OSError(errno.ENAMETOOLONG, 'File name too long', path)
        expected = get_file_refusal(error)
        self.assertEqual({'length', 'limit'}, set(expected.values))
        fault = get_book_fault_response(error)
        self.assertEqual((409, expected.message, expected.key, expected.values),
                         (fault.status_code, fault.detail, fault.key, fault.values))
        with self.assertRaises(AppError) as raised:
            raise_book_fault(error)
        self.assertEqual((expected.key, expected.values), (raised.exception.message_key, raised.exception.message_values))


class ShortNames(unittest.TestCase):
    """The names that limit how deep the data folder may be."""

    def test_the_preview_of_an_external_voice_is_not_the_longest_name(self):
        import numpy as np
        names = []

        def validate(path, _name):
            names.append('designed_voices/previews/' + os.path.basename(path))
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(external_tts_design, 'validate_generated_audio', validate):
            external_tts_design._write_design_preview(np.zeros(2400, dtype='float32'), folder)
        self.assertEqual(1, len(names))
        self.assertLessEqual(len(names[0]), 66)

    def test_the_temporary_files_of_a_book_change_fit_and_old_ones_are_still_found(self):
        import book_state_transaction as books
        names = [ghislaine_book_path_identity._get_journal_temporary_name(name) for name in (books.JOURNAL, *ghislaine_book_path_identity._BOOK_INTENTS)]
        self.assertLessEqual(max(map(len, names)), 58)
        old = [books.JOURNAL + '.new-' + '0' * 32]
        with tempfile.TemporaryDirectory() as folder:
            for name in names + old:
                Path(folder, name).write_bytes(b'{}')
            report = books.inspect_book_recovery_state(folder)
        self.assertEqual(sorted(names + old), sorted(row['name'] for row in report['journal_temporaries']))

    def test_the_stage_of_an_upload_fits(self):
        import source_upload_stage
        import windows_export_staging_directory as staging
        stage = source_upload_stage.OwnedSourceUploadStage.__new__(source_upload_stage.OwnedSourceUploadStage)
        stage.directory, stage._root_identity = Path('uploads'), (0, 0)
        api = Mock()
        api.CreateFileW.return_value = ctypes.c_void_p(-1).value
        with patch.object(staging, '_api', return_value=api), patch.object(staging, 'WindowsBookRoot'), \
                patch.dict(sys.modules, msvcrt=Mock()), \
                patch.object(ctypes, 'get_last_error', return_value=5, create=True), \
                patch.object(ctypes, 'WinError', lambda code: PermissionError(13, str(code)), create=True), \
                self.assertRaises(PermissionError):
            stage._open_windows()
        self.assertLessEqual(len(api.CreateFileW.call_args.args[0]), 57)

    def test_the_copy_of_a_long_external_line_fits(self):
        import tts
        names = []
        real_mkstemp = tempfile.mkstemp

        def record_mkstemp(*args, **kwargs):
            fd, path = real_mkstemp(*args, **kwargs)
            names.append(Path(path).relative_to(folder).as_posix())
            os.close(fd)
            os.remove(path)
            raise OSError('stop here')

        # A long line on Windows is rendered in parts, each under its own pending name.
        part = f'.synthesis-render-{"0" * 8}/window-1023.wav.pending.{"0" * 32}'
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder, 'answer.wav')
            source.write_bytes(b'RIFF')
            target = Path(folder, part)
            target.parent.mkdir(parents=True)
            with patch.object(tts.tempfile, 'mkstemp', side_effect=record_mkstemp), \
                    self.assertRaisesRegex(OSError, 'stop here'):
                tts.TTSEngine._save_external_audio(str(source), str(target))
        self.assertEqual(1, len(names))
        self.assertRegex(names[0], r'^\.synthesis-render-0{8}/\.ext-audio\.[^/\\]+\.tmp$')
        self.assertLessEqual(len(names[0]), file_access._LONGEST_DATA_NAME)

    def test_the_limit_counts_the_longest_name(self):
        import generation_checkpoint_shards as shards
        names, replace = [], os.replace

        def record(source, target):
            names.append(Path(source).relative_to(folder).as_posix())
            return replace(source, target)
        with tempfile.TemporaryDirectory() as folder, patch.object(os, 'replace', record):
            shards.GenerationCheckpointShards(
                Path(folder, 'annotated_script.json.generation_checkpoint.json'), {}).save_chunks([{'text': 'One.'}])
        self.assertEqual(file_access._LONGEST_DATA_NAME, max(map(len, names)), names)


if __name__ == '__main__':
    unittest.main()
