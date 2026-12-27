"""#3956: a disk error while the user opens another book never loses the older takes."""
import builtins
import contextlib
import errno
import io
import itertools
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import audio_take_history
from audio_take_history import AudioTakeHistory, RETIRED_HISTORY_DIR
import book_state_transaction as books
import core
import file_access
from file_access import TakeCopyError
from project import ProjectManager
from routers import scripts_library
import script_selection_binding as ssb
import ghislaine_book_transaction_recovery
from tests.refactor_patch_helpers import patch_family

TAKES = ['u0', 'u1', 'u2']
NEW_SCRIPT = [{'speaker': 'NARRATOR', 'text': 'New book line.', 'instruct': 'Calm.'}]


def _write_wav(path, tone):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes(bytes((i * tone) % 251 for i in range(4000)))


class _Library:
    """A data folder with an open book of three finished takes and a second book to open."""

    def __init__(self, folder):
        self.root = Path(os.path.realpath(folder)) / 'data'
        self.root.mkdir()
        for number, uid in enumerate(TAKES):
            _write_wav(self.root / 'voicelines' / f'{uid}.wav', 3 + number)
        for name in 'ab':
            (self.root / f'{name}.txt').write_text(f'Chapter 1.\nStory {name}.', encoding='utf-8')
        self._write('state.json', {'active_book_id': 'bookA', 'book_generation': 'gA',
                                   'input_file_path': str(self.root / 'a.txt')})
        self._write('annotated_script.json', [
            {'speaker': 'NARRATOR', 'text': f'Line {n}.', 'instruct': 'Calm.'} for n in range(3)])
        self._write('voice_config.json', {})
        self._write('chunks.json', [
            {'id': n, 'uid': uid, 'status': 'done', 'take': 1, 'audio_path': f'voicelines/{uid}.wav',
             'audio_revision': f'r{n}', 'text': f'Line {n}.', 'speaker': 'NARRATOR'}
            for n, uid in enumerate(TAKES)])
        (self.root / 'scripts').mkdir()
        self._write('scripts/bookB.json', NEW_SCRIPT)

    def _write(self, name, value):
        (self.root / name).write_text(json.dumps(value), encoding='utf-8')

    def open_input(self, **options):
        books.apply_book_input_selection(str(self.root), str(self.root / 'b.txt'), 'bookB', **options)

    def publish_script(self):
        with books.reuse_book_state(str(self.root)):
            ssb._apply_active_publication_locked(
                str(self.root), {'annotated_script.json': json.dumps(NEW_SCRIPT).encode()}, None)

    def revise_script(self):
        """A review or a new run publishes other lines for the book that is open."""
        with books.reuse_book_state(str(self.root)):
            ssb._apply_active_publication_locked(
                str(self.root), {'annotated_script.json': json.dumps(NEW_SCRIPT).encode()},
                (self.root / 'annotated_script.json').read_bytes())

    def publish_review(self):
        """This book has no script binding, like each book from before that file existed."""
        with books.ensure_book_state(str(self.root)):
            ssb.publish_controlled_script_edit(
                str(self.root), (self.root / 'annotated_script.json').read_bytes(), json.dumps(NEW_SCRIPT).encode())

    @contextlib.contextmanager
    def _library_paths(self):
        names = {'DATA_DIR': self.root, 'SCRIPTS_DIR': self.root / 'scripts',
                 'SCRIPT_PATH': self.root / 'annotated_script.json', 'CHUNKS_PATH': self.root / 'chunks.json',
                 'VOICE_CONFIG_PATH': self.root / 'voice_config.json',
                 'AUDIOBOOK_PATH': self.root / 'cloned_audiobook.mp3', 'M4B_PATH': self.root / 'audiobook.m4b'}
        with contextlib.ExitStack() as stack:
            for name, value in names.items():
                stack.enter_context(patch.object(scripts_library, name, str(value)))
            # The switch asks for the admission lock here; another test process may hold the shared one.
            stack.enter_context(patch.object(core, 'DATA_DIR', str(self.root)))
            yield

    def load_saved_book(self):
        with self._library_paths():
            scripts_library._load_script_sync(scripts_library.ScriptLoadRequest(name='bookB'))

    def post_load(self):
        app = FastAPI()
        app.include_router(scripts_library.router)
        with self._library_paths(), TestClient(app) as client:
            return client.post('/api/scripts/load', json={'name': 'bookB'})

    def start_again(self):
        with books.ensure_book_state(str(self.root)):
            pass

    def is_old_book_open(self):
        state = json.loads((self.root / 'state.json').read_text(encoding='utf-8'))
        script = json.loads((self.root / 'annotated_script.json').read_text(encoding='utf-8')) \
            if (self.root / 'annotated_script.json').exists() else []
        return state['active_book_id'] == 'bookA' and script != NEW_SCRIPT

    def get_live(self):
        path = self.root / 'chunks.json'
        rows = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
        return [row['uid'] for row in rows
                if row.get('status') == 'done' and (self.root / row['audio_path']).is_file()]

    def get_listed(self):
        found, history = [], AudioTakeHistory(str(self.root))
        for bundle in history.list_retired_bundles():
            for row in bundle['records']:
                history.open(row['version'], row['sha256'], uid=row['uid'])[0].close()
                found.append(row['uid'])
        return sorted(found)

    def get_pending(self):
        return list((self.root / RETIRED_HISTORY_DIR).glob('.pending-*'))

    def get_files(self):
        return {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob('*')
                if path.is_file() and not path.name.endswith('.lock')
                and RETIRED_HISTORY_DIR not in path.parts}


@contextlib.contextmanager
def _count_calls(fail_at=None, names=('fsync', 'replace')):
    """Number the file calls; the call `fail_at` gets an I/O error. -> the list of calls."""
    calls = []

    def make(name, real):
        def call(*args, **options):
            calls.append(name)
            if len(calls) - 1 == fail_at:
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real(*args, **options)
        return call

    with contextlib.ExitStack() as stack:
        for name in names:
            stack.enter_context(patch.object(os, name, make(name, getattr(os, name))))
        yield calls


@contextlib.contextmanager
def _refuse_opening(name, error=errno.EIO, times=None):
    """Every try to open a file of this name fails, or the first `times` tries."""
    tries = []

    def make(real):
        def call(path, *args, **options):
            if (isinstance(path, (str, os.PathLike)) and os.path.basename(os.fspath(path)) == name
                    and (times is None or len(tries) < times)):
                tries.append(1)
                raise OSError(error, os.strerror(error), os.fspath(path))
            return real(path, *args, **options)
        return call
    with patch.object(os, 'open', make(os.open)), patch.object(io, 'open', make(io.open)), \
            patch.object(builtins, 'open', make(builtins.open)):
        yield


@contextlib.contextmanager
def _damage_recording(recording, fault):
    """The history can't open this recording, or it opens and each read fails."""
    real_open, real_hash, damaged = audio_take_history._open_regular, audio_take_history._hash, []

    def open_regular(path, *args, **options):
        found = Path(path) == recording
        if found and fault == 'open':
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        stream, info = real_open(path, *args, **options)
        if found:
            damaged.append(stream)
        return stream, info

    def read_all(stream, *args, **options):
        if any(stream is one for one in damaged):
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real_hash(stream, *args, **options)
    with patch.object(audio_take_history, '_open_regular', open_regular), \
            patch.object(audio_take_history, '_hash', read_all):
        yield


@contextlib.contextmanager
def _replace_while_opening(recording):
    """Another program puts the same recording there again, between the look at the file and the opening."""
    real_open = os.open

    def replace_first(path, *args, **options):
        if isinstance(path, (str, os.PathLike)) and Path(path) == recording:
            copy = recording.with_suffix('.new')
            copy.write_bytes(recording.read_bytes())
            os.replace(copy, recording)
        return real_open(path, *args, **options)
    with patch.object(os, 'open', replace_first):
        yield


@contextlib.contextmanager
def _close_folder(folder):
    """Nobody may open the folder. Made up with a refused lstat, so it is the same for root and on Windows."""
    def refuse(real):
        def lstat(path, *args, **options):
            if os.path.dirname(os.fspath(path)) == str(folder):
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
            return real(path, *args, **options)
        return lstat
    with patch.object(Path, 'lstat', refuse(Path.lstat)), patch.object(os, 'lstat', refuse(os.lstat)):
        yield


class SwitchErrorTests(unittest.TestCase):
    PATHS = {'input': _Library.open_input, 'load': _Library.load_saved_book, 'publish': _Library.publish_script}

    @contextlib.contextmanager
    def _library(self):
        with tempfile.TemporaryDirectory() as folder, self.assertLogs(level='WARNING') as logs:
            audio_take_history.logging.getLogger('test').warning('start')
            yield _Library(folder)
        self.logs = '\n'.join(logs.output)

    def _check_error_at_every_call(self, switch):
        with self._library() as library, _count_calls() as calls:
            switch(library)
            self.assertEqual(TAKES, library.get_listed())
        self.assertGreater(len(calls), 30)
        for number, name in enumerate(calls):
            with self.subTest(call=number, name=name), self._library() as library:
                # Only what the next start finds counts, not how the switch answered.
                with _count_calls(number), contextlib.suppress(HTTPException, OSError, RuntimeError, ValueError):
                    switch(library)
                library.start_again()
                self.assertEqual(TAKES, library.get_live() if library.is_old_book_open() else library.get_listed())
                self.assertEqual([], library.get_pending())

    def test_an_error_at_any_call_keeps_every_take_when_a_source_is_opened(self):
        self._check_error_at_every_call(self.PATHS['input'])

    def test_an_error_at_any_call_keeps_every_take_when_a_saved_book_is_loaded(self):
        self._check_error_at_every_call(self.PATHS['load'])

    def test_an_error_at_any_call_keeps_every_take_when_a_script_is_published(self):
        self._check_error_at_every_call(self.PATHS['publish'])

    def test_an_error_at_any_call_keeps_every_take_when_the_same_book_gets_other_lines(self):
        self._check_error_at_every_call(_Library.revise_script)

    def test_a_take_that_cannot_be_read_stops_the_switch_and_is_named(self):
        for path, switch in self.PATHS.items():
            with self.subTest(path=path), self._library() as library:
                before = library.get_files()
                with _refuse_opening('u1.wav'), self.assertRaises(TakeCopyError) as caught:
                    switch(library)
                self.assertEqual(before, library.get_files())
                self.assertEqual([], library.get_pending())
                refusal = file_access.get_file_refusal(caught.exception)
                self.assertEqual(('error.file.take_copy', {'name': 'u1.wav'}), (refusal.key, refusal.values))
                self.assertIn('u1.wav', str(caught.exception))
                self.assertNotIn(str(library.root), str(caught.exception))

    def test_a_take_that_another_program_replaces_while_it_is_opened_stops_the_switch(self):
        for path, switch in self.PATHS.items():
            with self.subTest(path=path), self._library() as library:
                before = library.get_files()
                with _replace_while_opening(library.root / 'voicelines' / 'u1.wav'), \
                        self.assertRaises(TakeCopyError) as caught:
                    switch(library)
                self.assertEqual(('u1.wav', before, []), (caught.exception.take, library.get_files(), library.get_pending()))

    def test_a_recordings_folder_that_cannot_be_opened_stops_the_switch(self):
        for path, switch in self.PATHS.items():
            with self.subTest(path=path), self._library() as library:
                before = library.get_files()
                with _close_folder(library.root / 'voicelines'), self.assertRaises(TakeCopyError):
                    switch(library)
                self.assertEqual(before, library.get_files())
                switch(library)
                self.assertEqual(TAKES, library.get_listed())

    def test_a_copy_that_differs_from_the_take_stops_the_switch(self):
        real, seen = audio_take_history._hash, []

        def hash_copy_wrong(stream, limit, **options):
            seen.append(1)
            digest, size = real(stream, limit, **options)
            return ('0' * 64 if len(seen) == 4 else digest), size  # chunks.json, take, copy, take, copy ...
        with self._library() as library:
            with patch.object(audio_take_history, '_hash', hash_copy_wrong), self.assertRaises(TakeCopyError):
                library.open_input()
            self.assertTrue(library.is_old_book_open())
            self.assertEqual(TAKES, library.get_live())

    def test_both_routes_tell_the_user_which_take_it_was(self):
        import app as app_module
        with self._library() as library, _refuse_opening('u2.wav'):
            answers = [library.post_load()]
        server = FastAPI()
        server.add_exception_handler(OSError, app_module.handle_file_failure)
        self.assertIs(app_module.app.exception_handlers[OSError], app_module.handle_file_failure)

        @server.post('/select')
        def select():
            library.open_input()
        with self._library() as library, _refuse_opening('u2.wav'), TestClient(server) as client:
            answers.append(client.post('/select'))
        for answer in answers:
            body = answer.json()
            self.assertEqual(409, answer.status_code, body)
            self.assertIn('could not copy the finished recording u2.wav', body['detail'])
            self.assertEqual({'name': 'u2.wav'}, body.get('message_values', {'name': 'u2.wav'}))

    def test_a_full_disk_is_named_as_such(self):
        with self._library() as library, _refuse_opening('u2.wav', errno.ENOSPC):
            answer = library.post_load()
        self.assertEqual((507, 'The disk is full. Free up space and try again.'),
                         (answer.status_code, answer.json()['detail']))

    def test_a_take_that_another_windows_program_holds_is_named_as_in_use(self):
        held = PermissionError(errno.EACCES, 'in use', 'C:\\data\\voicelines\\u1.wav')
        with patch.object(file_access, 'get_file_problem',
                          lambda error, *paths: file_access.FileProblem(file_access.IN_USE, 'u1.wav')
                          if error is held else None):
            try:
                raise TakeCopyError(held, 'voicelines/u1.wav') from held
            except TakeCopyError as error:
                self.assertEqual('error.file.in_use', file_access.get_file_refusal(error).key)

    def test_a_line_list_that_cannot_be_read_stops_the_switch(self):
        for path in ('load', 'publish'):
            with self.subTest(path=path), self._library() as library:
                before = library.get_files()
                broken = patch.object(ProjectManager, '_get_saved_chunks_locked',
                                      side_effect=OSError(errno.EIO, os.strerror(errno.EIO)))
                with broken, self.assertRaises(OSError):
                    self.PATHS[path](library)
                self.assertEqual(before, library.get_files())

    def test_a_damaged_history_folder_stops_the_switch_too(self):
        for path, switch in self.PATHS.items():
            with self.subTest(path=path), self._library() as library:
                (library.root / RETIRED_HISTORY_DIR).write_text('not a folder', encoding='utf-8')
                with self.assertRaises(TakeCopyError):
                    switch(library)
                self.assertTrue(library.is_old_book_open())

    def test_a_hard_linked_take_is_copied_too(self):
        with self._library() as library:
            os.link(library.root / 'voicelines' / 'u1.wav', library.root / 'backup.wav')
            library.open_input()
            self.assertEqual(TAKES, library.get_listed())


class SameBookTests(unittest.TestCase):
    """A finished review must not be refused because one recording is bad (#3100)."""

    _library = SwitchErrorTests._library

    def test_a_recording_that_cannot_be_opened_or_read_is_left_out(self):
        for name, change in itertools.product(('open', 'read'), (_Library.revise_script, _Library.publish_review)):
            with self.subTest(fault=name, change=change.__name__), self._library() as library:
                recording = library.root / 'voicelines' / 'u1.wav'
                before = recording.read_bytes()
                with _damage_recording(recording, name):
                    change(library)
                self.assertFalse(library.is_old_book_open())
                self.assertEqual(['u0', 'u2'], library.get_listed())
                self.assertEqual([], library.get_pending())
                self.assertEqual(before, recording.read_bytes())
            self.assertIn('Skipping retired take u1', self.logs)

    def test_a_recordings_folder_that_cannot_be_opened_does_not_refuse_the_review(self):
        with self._library() as library:
            before = library.get_files()
            with _close_folder(library.root / 'voicelines'):
                library.revise_script()
            self.assertFalse(library.is_old_book_open())
            self.assertEqual([], library.get_listed())
            for name in ('voicelines/u0.wav', 'voicelines/u1.wav', 'voicelines/u2.wav'):
                self.assertEqual(before[name], library.get_files()[name])

    def test_another_book_still_waits_for_a_recording_that_cannot_be_read(self):
        for path, switch in SwitchErrorTests.PATHS.items():
            with self.subTest(path=path), self._library() as library:
                before = library.get_files()
                with _damage_recording(library.root / 'voicelines' / 'u1.wav', 'read'), \
                        self.assertRaises(TakeCopyError):
                    switch(library)
                self.assertEqual(before, library.get_files())

    def test_an_error_that_passes_leaves_no_recording_out(self):
        with self._library() as library:
            before = library.get_files()
            with _refuse_opening('u1.wav', times=1), self.assertRaises(TakeCopyError):
                library.revise_script()
            self.assertEqual(before, library.get_files())
            library.revise_script()
            self.assertEqual(TAKES, library.get_listed())

    def test_a_full_disk_still_stops_before_the_change(self):
        def fill_disk(fd):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        with self._library() as library:
            before = library.get_files()
            with patch.object(audio_take_history.os, 'fsync', fill_disk), self.assertRaises(TakeCopyError):
                library.revise_script()
            self.assertEqual(before, library.get_files())
            self.assertEqual([], library.get_pending())


class SwitchStaysTheSameTests(unittest.TestCase):
    """Near cases that must not change."""

    _library = SwitchErrorTests._library

    def test_a_missing_or_broken_recording_does_not_stop_the_switch(self):
        for name, damage in (('missing', Path.unlink), ('broken', lambda path: path.write_bytes(b'no audio' * 40)),
                             ('empty', lambda path: path.write_bytes(b''))):
            for path, switch in SwitchErrorTests.PATHS.items():
                with self.subTest(name=name, path=path), self._library() as library:
                    damage(library.root / 'voicelines' / 'u1.wav')
                    switch(library)
                    self.assertFalse(library.is_old_book_open())
                    self.assertEqual(['u0', 'u2'], library.get_listed())
                    self.assertEqual([], library.get_pending())

    def test_takes_that_cannot_be_listed_yet_do_not_fail_a_finished_switch(self):
        """The book is open by then. An error would send the user back to a book that is gone."""
        for path, switch in SwitchErrorTests.PATHS.items():
            with self.subTest(path=path), self._library() as library:
                with patch.object(audio_take_history._StagedRetiredBundle, 'commit',
                                  side_effect=OSError(errno.EIO, os.strerror(errno.EIO))):
                    switch(library)
                self.assertFalse(library.is_old_book_open())
                self.assertEqual([], library.get_listed())
                library.start_again()
                self.assertEqual(TAKES, library.get_listed())

    def test_the_copy_stays_while_the_record_of_the_switch_is_there(self):
        # chunks.json is still the old one, but nobody knows yet how the switch ends.
        with self._library() as library:
            rows = json.loads((library.root / 'chunks.json').read_text(encoding='utf-8'))
            for unfinished in (True, False):
                with self.assertRaises(OSError), \
                        audio_take_history.preserve_retired_takes(library.root, rows, 'a' * 64):
                    if unfinished:
                        (library.root / books.JOURNAL).write_bytes(b'{')
                    raise OSError(errno.EIO, 'Input/output error')
                self.assertEqual(int(unfinished), len(library.get_pending()))
                if unfinished:
                    (library.root / books.JOURNAL).unlink()
                    library.start_again()  # The old book is back, so its copy goes away.

    def test_the_copy_stays_when_nobody_can_tell_if_the_old_book_is_back(self):
        from chunk_status_journal import get_chunk_status_journal_path
        journal = lambda library: Path(get_chunk_status_journal_path(library.root / 'chunks.json'))
        unsure = {
            'the check itself fails': lambda library: patch_family((ghislaine_book_transaction_recovery, books), 'has_book_transaction', side_effect=OSError(errno.EIO, 'Input/output error')),
            'the line list was never readable': lambda library: patch.object(
                audio_take_history, '_get_live_takes_proof', return_value=None),
            'only the newest line states differ': lambda library: contextlib.nullcontext(
                journal(library).write_bytes(b'{"changed": true}')),
        }
        for name, make in unsure.items():
            before = name == 'the line list was never readable'
            with self.subTest(name), self._library() as library, contextlib.ExitStack() as doubt:
                rows = json.loads((library.root / 'chunks.json').read_text(encoding='utf-8'))
                if before:
                    doubt.enter_context(make(library))
                with self.assertRaises(OSError), \
                        audio_take_history.preserve_retired_takes(library.root, rows, 'a' * 64):
                    if not before:
                        doubt.enter_context(make(library))
                    raise OSError(errno.EIO, 'Input/output error')
                self.assertEqual(1, len(library.get_pending()))

    def test_a_refused_switch_leaves_no_copy_behind(self):
        def refuse():
            raise ValueError('changed')
        with self._library() as library:
            before = library.get_files()
            with self.assertRaisesRegex(ValueError, 'changed'):
                library.open_input(before_publication=refuse)
            self.assertEqual(before, library.get_files())
            self.assertEqual([], library.get_pending())
            self.assertEqual([], library.get_listed())

    def test_a_damaged_line_list_can_still_be_left_behind(self):
        with self._library() as library:
            (library.root / 'chunks.json').write_text('[{"id": 0,', encoding='utf-8')
            library.load_saved_book()
            self.assertFalse(library.is_old_book_open())


if __name__ == '__main__':
    unittest.main()
