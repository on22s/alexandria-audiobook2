"""The real app meets files that are read-only, in use or deep in a long folder.

The app runs in its own process with its own data folder, so a file that this
process holds open is open in another program. Windows then refuses to rename or
delete the file. Linux has no such refusal; there a folder without write
permission stops the same step (#3836 to #3840).
"""
import contextlib
import ctypes
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import wave

APP_DIR = Path(__file__).resolve().parent.parent
WINDOWS = os.name == 'nt'
JOURNAL = '.active_book_transaction.json'


def serve_app():
    """Child process: answer requests from stdin with the real app."""
    answers = os.fdopen(os.dup(1), 'w', encoding='utf-8')
    os.dup2(2, 1)
    from fastapi.testclient import TestClient
    import app as application
    import book_state_transaction as books
    import ghislaine_book_transaction_recovery
    import ghislaine_book_workspace_cleanup
    finish = ghislaine_book_workspace_cleanup._finish_transaction

    def stop_before_cleanup(*_args, **_kwargs):
        raise PermissionError(13, 'Access is denied')

    with TestClient(application.app, raise_server_exceptions=False,
                    base_url='http://127.0.0.1') as client:
        def answer(value):
            print(json.dumps(value), file=answers, flush=True)
        answer('ready')
        for line in sys.stdin:
            request = json.loads(line)
            target_finish = stop_before_cleanup if request.pop('stop_cleanup') else finish
            books._finish_transaction = ghislaine_book_transaction_recovery._finish_transaction = target_finish
            files = {name: (upload, data.encode('latin-1'), kind)
                     for name, (upload, data, kind) in (request.pop('files') or {}).items()}
            response = client.request(request.pop('method'), request.pop('path'),
                                      files=files or None, **request)
            answer([response.status_code, response.text])


class AppProcess:
    """One running app. `request` returns the status code and the JSON body."""

    def __init__(self, data):
        self.log = tempfile.TemporaryFile()
        environment = {**os.environ, 'ALEXANDRIA_DATA_DIR': str(data), 'CUDA_VISIBLE_DEVICES': '-1',
                       'PYTHONUTF8': '1'}
        self.process = subprocess.Popen(
            [sys.executable, '-c', 'from tests.test_files_in_use import serve_app; serve_app()'],
            cwd=APP_DIR, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log, encoding='utf-8')
        self.read()

    def read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'The app stopped: {self.get_log()[-3000:]}')
        return json.loads(line)

    def get_log(self):
        self.log.seek(0)
        return self.log.read().decode('utf-8', 'replace')

    def request(self, method, path, *, stop_cleanup=False, files=None, **options):
        print(json.dumps({'method': method, 'path': path, 'stop_cleanup': stop_cleanup,
                          'files': files, **options}), file=self.process.stdin, flush=True)
        status, text = self.read()
        try:
            return status, json.loads(text)
        except ValueError:
            return status, text

    def close(self):
        with contextlib.suppress(OSError):
            self.process.stdin.close()
        try:
            self.process.wait(60)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()
        self.log.close()


@contextlib.contextmanager
def hold_open(path, *, share=1):
    """Keep a file open as another program does. share=0 also blocks reading."""
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.CreateFileW.restype = ctypes.c_void_p
    api.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = api.CreateFileW(str(path), 0x80000000, share, None, 3, 0, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        api.CloseHandle(handle)


@contextlib.contextmanager
def locked_folder(path):
    """On Linux and macOS: nothing in this folder can be renamed or deleted."""
    path.chmod(0o500)
    try:
        yield
    finally:
        path.chmod(0o700)


def set_read_only(path, read_only=True):
    os.chmod(path, stat.S_IREAD if read_only else stat.S_IREAD | stat.S_IWRITE)


def build_script(text):
    return [{'speaker': 'NARRATOR', 'text': text, 'instruct': ''}]


def build_wav(seconds=1.5):
    stream = io.BytesIO()
    with wave.open(stream, 'wb') as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(24000)
        output.writeframes(b'\x10\x05\xf0\xfa' * int(seconds * 12000))
    return stream.getvalue().decode('latin-1')


def build_deep_folder(base, length):
    """-> a folder below `base` whose path has `length` characters."""
    while length - len(str(base)) > 200:
        base = base / ('d' * 180)
    return base / ('d' * (length - len(str(base)) - 1))


class RealAppCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(tempfile.mkdtemp(prefix='aa2-inuse-')).resolve()
        cls.addClassCleanup(shutil.rmtree, base, ignore_errors=True)
        cls.data = cls.get_data_folder(base)
        cls.data.mkdir(parents=True)
        cls.app = AppProcess(cls.data)
        cls.addClassCleanup(lambda: cls.app.close())

    @staticmethod
    def get_data_folder(base):
        return base / 'data'

    def request(self, method, path, expected=200, **options):
        status, body = self.app.request(method, path, **options)
        self.assertEqual(expected, status, body if status != 500 else self.app.get_log()[-4000:])
        return body

    def assert_refused(self, body, key):
        """The refusal has a reason and a translation, and names no folder."""
        self.assertEqual(key, body['message_key'])
        self.assertNotIn(self.data.name, json.dumps(body))
        self.assertNotIn(str(self.data.parent), body['detail'])


class ReadOnlyBookTests(RealAppCase):
    def write_script(self, text):
        (self.data / 'annotated_script.json').write_text(json.dumps(build_script(text)), encoding='utf-8')

    def save(self, name, text, expected=200, **options):
        self.write_script(text)
        return self.request('POST', '/api/scripts/save', expected, json={'name': name}, **options)

    def get_book(self, name):
        return self.data / 'scripts' / f'{name}.json'

    def assert_saved(self, name, text):
        self.assertIn(text, self.get_book(name).read_text(encoding='utf-8'))

    def assert_library_works(self, name):
        """The next list and the next save work, and no switch is left over."""
        listed = json.dumps(self.request('GET', '/api/scripts'))
        self.assertIn(name, listed)
        self.save('After ' + name, 'Another book.')
        self.assertEqual([], self.get_pending_switches())

    def get_pending_switches(self):
        return [path for pattern in (JOURNAL, '.book-switch-*') for path in self.data.rglob(pattern)
                if 'quarantine' not in str(path)]

    def leave_stuck(self, name):
        """The state that the reported bug left: the switch is done, its cleanup never was."""
        self.save(name, 'The old text.')
        set_read_only(self.get_book(name))
        self.save(name, 'The new text.', 500, stop_cleanup=True)
        self.assertTrue([path for path in self.get_pending_switches() if path.name == JOURNAL])
        backups = [path for path in self.data.rglob('.book-switch-*/*')
                   if not path.stat().st_mode & stat.S_IWRITE]
        self.assertTrue(backups, 'the read-only original waits in the switch folder')
        return backups

    def test_a_save_replaces_a_read_only_book(self):
        self.save('Plain', 'The old text.')
        set_read_only(self.get_book('Plain'))
        self.save('Plain', 'The new text.')
        self.assert_saved('Plain', 'The new text.')
        self.assert_library_works('Plain')
        self.save('Plain', 'The third text.')
        self.assert_saved('Plain', 'The third text.')

    def test_a_load_replaces_read_only_active_files(self):
        self.save('First', 'The first text.')
        self.save('Second', 'The second text.')
        self.request('POST', '/api/scripts/load', json={'name': 'First'})
        self.request('GET', '/api/chunks')
        active = [path for path in self.data.glob('*.json')
                  if path.name in ('annotated_script.json', 'voice_config.json', 'chunks.json', 'state.json')]
        self.assertGreaterEqual(len(active), 3)
        for path in active:
            set_read_only(path)
        self.request('POST', '/api/scripts/load', json={'name': 'Second'})
        self.assertIn('The second text.', (self.data / 'annotated_script.json').read_text(encoding='utf-8'))
        for path in active:
            if path.exists():
                set_read_only(path, False)
        self.assert_library_works('Second')

    def test_a_stuck_library_recovers_at_the_next_save(self):
        self.leave_stuck('Stuck save')
        self.save('Stuck save', 'The third text.')
        self.assert_saved('Stuck save', 'The third text.')
        self.assert_library_works('Stuck save')

    def test_a_stuck_library_recovers_at_the_next_start(self):
        self.leave_stuck('Stuck start')
        self.app.close()
        type(self).app = AppProcess(self.data)
        self.assertEqual([], self.get_pending_switches())
        self.assert_saved('Stuck start', 'The new text.')
        self.assert_library_works('Stuck start')

    def test_a_stuck_library_recovers_after_the_user_cleared_the_flag(self):
        for backup in self.leave_stuck('Stuck cleared'):
            set_read_only(backup, False)
        self.save('Stuck cleared', 'The third text.')
        self.assert_saved('Stuck cleared', 'The third text.')
        self.assert_library_works('Stuck cleared')


class NativeRunnerTests(unittest.TestCase):
    """The checks that only Windows can run have a step of their own in CI."""

    def test_ci_runs_every_native_check_and_other_systems_are_refused(self):
        script = APP_DIR / 'tests' / 'native_windows_files_in_use_checks.py'
        source = script.read_text(encoding='utf-8')
        self.assertIn(f"NATIVE_TEST_COUNT = {source.count('    def test_')}", source)
        workflow = (APP_DIR.parent / '.github' / 'workflows' / 'tests.yml').read_text(encoding='utf-8')
        # One command per step, and each step runs after a failed one, so one push shows every failure.
        steps = ''.join(
            f"      - name: {name}\n        if: ${{{{ !cancelled() }}}}\n        env:\n          PYTHONPATH: .\n"
            f"        run: python {command}\n" for name, command in (
                ('Verify the app with Windows files in use, read-only files and a long folder',
                 '-m unittest tests.test_files_in_use tests.test_windows_read_only_file tests.test_file_access -v'),
                ('Verify the app with Windows files in use that have no Linux counterpart',
                 'tests/native_windows_files_in_use_checks.py')))
        self.assertIn(steps + '      - name: ', workflow)     # Nothing follows `run`, such as continue-on-error.
        before = workflow[:workflow.index(steps)]
        # The merge checks need FFmpeg, which this job must install first.
        self.assertIn('        if: ${{ !cancelled() }}\n        run: pwsh -NoProfile -ExecutionPolicy Bypass -File '
                      '"${{ github.workspace }}/tools/ci/install_ffmpeg_windows.ps1"\n',
                      before[before.rindex('\n  windows-'):])
        probe = "import runpy,sys; sys.platform='darwin'; runpy.run_path(sys.argv[1],run_name='__main__')"
        result = subprocess.run([sys.executable, '-B', '-c', probe, str(script)],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(2, result.returncode, result.stderr)
        self.assertIn('nothing was verified', result.stderr)


class VoiceDeletionTests(RealAppCase):
    """The list of voices and their files change together (#3837)."""

    FOLDERS = {'clone': 'clone_voices', 'design': 'designed_voices'}
    ROUTES = {'clone': '/api/clone_voices', 'design': '/api/voice_design'}

    def add_voice(self, kind, name, **fields):
        """A listed voice whose sound file is in a folder of its own, so Linux can refuse its removal."""
        folder = self.data / self.FOLDERS[kind]
        (folder / name).mkdir()
        sound = folder / name / 'voice.wav'
        sound.write_bytes(b'RIFF')
        path = folder / 'manifest.json'
        rows = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
        rows.append({'id': name, 'name': name, 'filename': f'{name}/voice.wav', **fields})
        path.write_text(json.dumps(rows), encoding='utf-8')
        return sound

    def is_listed(self, kind, name):
        return name in [row['id'] for row in self.request('GET', self.ROUTES[kind] + '/list')]

    def assert_kept_then_deleted(self, kind, name, blocked, *others):
        """While `blocked` cannot be removed nothing changes. Then the same deletion works."""
        files = {path: path.read_bytes() for path in (blocked, *others)}
        with hold_open(blocked) if WINDOWS else locked_folder(blocked.parent):
            body = self.request('DELETE', f'{self.ROUTES[kind]}/{name}', 409)
        self.assert_refused(body, 'error.voice.file_in_use' if WINDOWS else 'error.voice.file_denied')
        self.assertIn('was not deleted', body['detail'])
        self.assertTrue(self.is_listed(kind, name))
        self.assertEqual(files, {path: path.read_bytes() for path in files if path.exists()})
        self.request('DELETE', f'{self.ROUTES[kind]}/{name}')
        self.assertFalse(self.is_listed(kind, name))
        self.assertEqual([], [path for path in files if path.exists()])
        self.assertEqual([], list(self.data.rglob('.del-*')))

    def test_a_voice_stays_listed_while_its_sound_file_cannot_be_removed(self):
        for kind in self.ROUTES:
            with self.subTest(kind=kind):
                sound = self.add_voice(kind, kind + '-open')
                self.assert_kept_then_deleted(kind, kind + '-open', sound)

    def test_a_cleaned_voice_keeps_its_cleanup_sources_while_one_cannot_be_removed(self):
        sound = self.add_voice('clone', 'cleaned', cleanup_receipt={'origin': 'affine-cleanup'})
        lineage = self.data / 'uploads' / '.reference-cleanup-lineage' / 'cleaned'
        lineage.mkdir(parents=True)
        sources = [lineage / 'original.wav', lineage / 'source.wav']
        for path in sources:
            path.write_bytes(b'RIFF source')
        if WINDOWS:
            self.assert_kept_then_deleted('clone', 'cleaned', sources[1], sources[0], sound)
        else:
            # The sound file is refused after the folder of sources was renamed.
            self.assert_kept_then_deleted('clone', 'cleaned', sound, *sources)

    def test_an_object_that_the_app_did_not_make_is_not_deleted_with_the_voice(self):
        own = b'a file of the user'
        for kind in self.ROUTES:
            with self.subTest(case='a folder in the place of the sound file', kind=kind):
                sound = self.add_voice(kind, kind + '-folder')
                sound.unlink()
                sound.mkdir()
                (sound / 'own.txt').write_bytes(own)
                self.request('DELETE', f'{self.ROUTES[kind]}/{kind}-folder', 500)
                self.assertTrue(self.is_listed(kind, kind + '-folder'))
                self.assertEqual(own, (sound / 'own.txt').read_bytes())
        sound = self.add_voice('clone', 'linked', cleanup_receipt={'origin': 'affine-cleanup'})
        target = self.data / 'own-folder'
        target.mkdir()
        (target / 'own.txt').write_bytes(own)
        lineage = self.data / 'uploads' / '.reference-cleanup-lineage' / 'linked'
        lineage.parent.mkdir(parents=True, exist_ok=True)
        with self.subTest(case='a link in the place of the folder of sources'):
            if WINDOWS:   # a junction needs no special right
                subprocess.run(['cmd', '/c', 'mklink', '/J', str(lineage), str(target)], check=True, capture_output=True)
            else:
                lineage.symlink_to(target, target_is_directory=True)
            self.request('DELETE', '/api/clone_voices/linked', 500)
            self.assertTrue(self.is_listed('clone', 'linked'))
            self.assertTrue(sound.exists())
            self.assertEqual(own, (target / 'own.txt').read_bytes())

    def test_a_designed_voice_and_its_delivery_clips_go_together(self):
        sound = self.add_voice('design', 'clips')
        clip = self.data / 'designed_voices' / 'clips__shout__0123456789ab.wav'
        clip.write_bytes(b'RIFF clip')
        if WINDOWS:
            self.assert_kept_then_deleted('design', 'clips', clip, sound)
        else:
            self.assert_kept_then_deleted('design', 'clips', sound, clip)

    def test_a_list_that_cannot_be_saved_keeps_the_files(self):
        for kind in self.ROUTES:
            with self.subTest(kind=kind):
                sound = self.add_voice(kind, kind + '-list')
                manifest = self.data / self.FOLDERS[kind] / 'manifest.json'
                with hold_open(manifest) if WINDOWS else locked_folder(manifest.parent):
                    status, body = self.app.request('DELETE', f'{self.ROUTES[kind]}/{kind}-list')
                self.assertEqual(409 if WINDOWS else 500, status, body)
                self.assertTrue(sound.exists())
                self.assertTrue(self.is_listed(kind, kind + '-list'))
                self.request('DELETE', f'{self.ROUTES[kind]}/{kind}-list')
                self.assertFalse(sound.exists())

    def test_a_read_only_sound_file_is_deleted(self):
        for kind in self.ROUTES:
            with self.subTest(kind=kind):
                sound = self.add_voice(kind, kind + '-read-only')
                set_read_only(sound)
                self.request('DELETE', f'{self.ROUTES[kind]}/{kind}-read-only')
                self.assertEqual([], list(sound.parent.iterdir()))
                self.assertFalse(self.is_listed(kind, kind + '-read-only'))

    def test_a_deletion_that_a_crash_interrupted_is_settled_at_the_next_start(self):
        listed = {'id': 'listed', 'name': 'Listed', 'filename': 'listed.wav'}
        manifests = [self.data / folder / 'manifest.json' for folder in self.FOLDERS.values()]
        for manifest in manifests:
            # A row that no app wrote must not stop the start.
            manifest.write_text(json.dumps([listed, {'id': ['odd'], 'filename': None}]), encoding='utf-8')
            for name in ('listed', 'deleted'):
                manifest.with_name(f'.del-{name}.wav').write_bytes(b'RIFF ' + name.encode())
        self.app.close()
        type(self).app = AppProcess(self.data)
        for manifest in manifests:
            with self.subTest(folder=manifest.parent.name):
                self.assertEqual(['listed.wav'], [path.name for path in manifest.parent.glob('*.wav')])
                self.assertEqual(b'RIFF listed', manifest.with_name('listed.wav').read_bytes())
            manifest.write_text(json.dumps([listed]), encoding='utf-8')


class SettingsFileTests(RealAppCase):
    """Settings that cannot be saved are reported as not saved, for the right reason (#3838)."""

    def setUp(self):
        self.config = self.data / 'config.json'
        self.config.write_text('{}', encoding='utf-8')
        self.settings = self.save(language='English')
        self.addCleanup(lambda: [path.unlink() for path in self.data.glob('config.json.damaged-*')])

    def get_settings(self):
        body = self.request('GET', '/api/config')
        return {key: body[key] for key in ('llm', 'llm_local', 'llm_remote', 'llm_mode', 'tts', 'prompts', 'generation')
                if key in body}

    def save(self, expected=200, **tts):
        settings = getattr(self, 'settings', None) or self.get_settings()
        settings = {**settings, 'tts': {**settings['tts'], **tts}}
        body = self.request('POST', '/api/config', expected, json=settings)
        return settings if expected == 200 else body

    def assert_not_saved(self, block, key):
        before = self.config.read_bytes()
        with block:
            body = self.save(409, language='German')
        self.assert_refused(body, key)
        self.assertIn('were not saved', body['detail'])
        self.assertIn('config.json', body['detail'])
        self.assertNotIn('damaged', body['detail'])
        self.assertEqual(before, self.config.read_bytes())
        self.assertEqual([], list(self.data.glob('config.json.damaged-*')))
        self.save(language='German')
        self.assertEqual('German', json.loads(self.config.read_text(encoding='utf-8'))['tts']['language'])

    @contextlib.contextmanager
    def unreadable(self):
        if WINDOWS:
            with hold_open(self.config, share=0):
                yield
        else:
            self.config.chmod(0)
            try:
                yield
            finally:
                self.config.chmod(0o600)

    def test_a_settings_file_that_cannot_be_replaced_is_not_saved(self):
        self.assert_not_saved(hold_open(self.config) if WINDOWS else locked_folder(self.data),
                              'error.settings.file_in_use' if WINDOWS else 'error.settings.file_denied')

    def test_a_settings_file_that_cannot_be_read_is_not_called_damaged(self):
        self.assert_not_saved(self.unreadable(),
                              'error.settings.file_in_use' if WINDOWS else 'error.settings.file_denied')

    def test_the_page_does_not_show_defaults_for_settings_it_could_not_read(self):
        self.save(language='German')
        with self.unreadable():
            shown = self.request('GET', '/api/config', 409)
            preview = self.request('POST', '/api/config/preview', 409, json=self.settings)
        for body in (shown, preview):
            self.assert_refused(body, 'error.file.in_use' if WINDOWS else 'error.settings.unreadable')
        self.assertEqual('German', self.request('GET', '/api/config')['tts']['language'])

    def test_a_read_only_settings_file(self):
        """Windows refuses to replace it. Linux and macOS replace it, as before."""
        if WINDOWS:
            @contextlib.contextmanager
            def read_only():
                set_read_only(self.config)
                try:
                    yield
                finally:
                    set_read_only(self.config, False)
            self.assert_not_saved(read_only(), 'error.settings.file_read_only')
        else:
            set_read_only(self.config)
            self.save(language='German')
            self.assertEqual('German', self.request('GET', '/api/config')['tts']['language'])

    def test_a_damaged_settings_file_is_kept_and_replaced(self):
        self.config.write_text('{"tts": ', encoding='utf-8')
        self.assertTrue(self.request('GET', '/api/config')['config_needs_backup'])
        self.save(language='German')
        copies = list(self.data.glob('config.json.damaged-*'))
        self.assertEqual(['{"tts": '], [path.read_text(encoding='utf-8') for path in copies])

    @unittest.skipIf(os.name == 'nt', 'Windows does not refuse new files in a read-only folder')
    def test_a_damaged_file_that_cannot_be_copied_names_no_folder(self):
        self.config.write_text('{"tts": ', encoding='utf-8')
        with locked_folder(self.data):
            body = self.save(409, language='German')
        self.assert_refused(body, 'error.settings.file_denied')
        self.assertEqual('{"tts": ', self.config.read_text(encoding='utf-8'))


class LongDataFolderTests(RealAppCase):
    """#3839. The old lock names, 99 characters below the data folder, do not fit into this one."""

    LIMIT = 259 if WINDOWS else 4095 if sys.platform.startswith('linux') else 1023
    # Windows: a folder of 200 characters. Elsewhere the folder of a book
    # switch has a name that is 24 characters longer.
    ROOM = 58 if WINDOWS else 70

    @classmethod
    def get_data_folder(cls, base):
        return build_deep_folder(base, cls.LIMIT - 1 - cls.ROOM)

    def upload(self, name, expected=200):
        return self.request('POST', '/api/upload', expected,
                            files={'file': [name, 'The river went down.', 'text/plain']})

    def save(self, name, expected=200):
        (self.data / 'state.json').unlink(missing_ok=True)  # The upload selected a source without a script.
        (self.data / 'annotated_script.json').write_text(
            json.dumps(build_script('The river went down.')), encoding='utf-8')
        return self.request('POST', '/api/scripts/save', expected, json={'name': name})

    def test_a_book_is_uploaded_saved_and_loaded(self):
        self.save('Plain')
        self.save('Plain')
        self.assertIn('Plain', [row['name'] for row in self.request('GET', '/api/scripts')])
        self.request('POST', '/api/scripts/load', json={'name': 'Plain'})
        self.assertIn('stored_filename', self.upload('book.txt'))

    def require_limit(self):
        from file_access import are_long_windows_paths_enabled
        if WINDOWS and are_long_windows_paths_enabled():
            self.skipTest('Long paths are on in this Windows, so no path is too long')

    def test_a_name_that_is_still_too_long_is_refused_with_the_limit(self):
        self.require_limit()
        body = self.save('A book with a much longer name', 409)
        self.assert_refused(body, 'error.file.path_too_long')
        self.assertEqual(self.LIMIT, body['message_values']['limit'])
        self.assertGreater(body['message_values']['length'], self.LIMIT)
        self.assertEqual([], [path.name for path in (self.data / 'scripts').glob('A book*')
                              if path.suffix != '.lock'])
        self.save('Plain')

    def test_the_start_names_the_limit_and_no_folder(self):
        self.require_limit()
        lines = [line for line in self.app.get_log().splitlines()
                 if 'The path of the data folder has' in line]
        self.assertEqual(1, len(lines), self.app.get_log()[-2000:])
        self.assertIn(f'more than {self.LIMIT - 107}', lines[0])
        self.assertNotIn(self.data.name, lines[0])


class MergeStatusTests(RealAppCase):
    """#3840. The status and the log give one reason, and no folder."""

    def setUp(self):
        voicelines = self.data / 'voicelines'
        voicelines.mkdir(exist_ok=True)
        (voicelines / 'line.wav').write_bytes(build_wav().encode('latin-1'))
        script = build_script('The river went down.')
        (self.data / 'annotated_script.json').write_text(json.dumps(script), encoding='utf-8')
        (self.data / 'chunks.json').write_text(json.dumps([
            {'id': 0, 'uid': 'a1b2c3d4e5f6', 'status': 'done', 'audio_path': 'voicelines/line.wav', **script[0]},
        ]), encoding='utf-8')
        self.result = self.data / 'cloned_audiobook.mp3'

    def merge(self):
        self.confirmation = None
        status, body = self.app.request('POST', '/api/merge')
        if status == 409:  # The page asks the user, who has no source file here.
            self.confirmation = body['detail']['snapshot']
            self.request('POST', '/api/merge', json={'integrity_confirmation': self.confirmation})
        return self.request('GET', '/api/status/audio')

    def assert_failed(self, status, reason):
        self.assertEqual('failed', status['status'], status)
        self.assertEqual(reason, status['error'])
        self.assertEqual(f'Merge error: {reason}', status['logs'][-1])
        self.assertNotIn(str(self.data.parent), json.dumps(status))
        self.assertNotIn(self.data.parent.name, json.dumps(status))

    @unittest.skipIf(os.name == 'nt', 'Windows does not refuse new files in a read-only folder')
    def test_a_merge_in_a_folder_without_permission_names_no_folder(self):
        self.assertEqual('done', self.merge()['status'])
        before = self.result.read_bytes()
        with locked_folder(self.data):
            self.assert_failed(self.merge(), 'PermissionError (Permission denied)')
            self.request('POST', '/api/merge_m4b', json={
                'integrity_confirmation': self.confirmation} if self.confirmation else {})
            status = self.request('GET', '/api/status/m4b_export')
            self.assertEqual({'status': 'failed', 'message': 'PermissionError (Permission denied)'}, status['result'])
            self.assertNotIn(self.data.parent.name, json.dumps(status))
        self.assertEqual(before, self.result.read_bytes())
        self.assertEqual('done', self.merge()['status'])



class LineFailureTests(RealAppCase):
    """#3885. The Editor shows why a line failed, and no folder. The saved text stays whole."""

    TEXTS = [  # speaker, saved text, text in the Editor
        ('NARRATOR', "[Errno 13] Permission denied: '/srv/anna smith/data/voice.wav'", "[Errno 13] Permission denied: 'voice.wav'"),
        ('NARRATOR', "[WinError 32] In use: 'D:\\\\anna smith\\\\a.tmp' -> 'D:\\\\anna smith\\\\a.mp3'", "[WinError 32] In use: 'a.mp3'"),
        ('NARRATOR', "Reference clip /srv/anna/voice.wav is gone. Restore the clone reference audio before retrying.",
         'Reference clip voice.wav is gone. Restore the clone reference audio before retrying.'),
        ('Guard/Soldier', "Reference audio not found for 'Guard/Soldier': /srv/anna/voice.wav",
         "Reference audio not found for 'Guard/Soldier': voice.wav"),
        ('Guard/Soldier', 'Chunk 3 (Guard/Soldier) is silent: /srv/anna/Guard/Soldier/voice.wav',
         'Chunk 3 (Guard/Soldier) is silent: voice.wav'),
        ('/', "Permission denied: '/srv/anna/voice.wav'", "Permission denied: 'voice.wav'"),
        ('NARRATOR', 'CUDA out of memory. Tried to allocate 20.00 MiB.', 'CUDA out of memory. Tried to allocate 20.00 MiB.'),
        ('NARRATOR', '', ''), ('NARRATOR', None, None),
    ]

    def setUp(self):
        # The dash ends an interrupted line, and the Editor suggests a gap only for such a line.
        script = [{'speaker': speaker, 'text': f'Line {index}—', 'instruct': ''}
                  for index, (speaker, _, _) in enumerate(self.TEXTS)]
        (self.data / 'annotated_script.json').write_text(json.dumps(script), encoding='utf-8')
        self.chunks = self.data / 'chunks.json'
        self.chunks.write_text(json.dumps([
            {'id': index, 'uid': f'{index:012x}', 'status': 'error', 'audio_path': None, 'error': error, **script[index]}
            for index, (_, error, _) in enumerate(self.TEXTS)]), encoding='utf-8')

    def test_no_answer_with_a_failed_line_names_a_folder(self):
        saved, shown = ([row[column] for row in self.TEXTS] for column in (1, 2))
        status = self.request('GET', '/api/chunks/status')
        for answer in (status['chunks'], self.request('GET', '/api/chunks')):
            self.assertEqual(shown, [row['error'] for row in answer])
        self.assertEqual(saved, [row['error'] for row in json.loads(self.chunks.read_bytes())])

        query = f"expected_book_token={status['book_token']}&expected_uid={4:012x}"
        gap = self.request('GET', f'/api/chunks/4/gap_suggestion?{query}')
        row = self.request('POST', f'/api/chunks/4/gap_suggestion?{query}', json={'expected_revision': gap['revision']})
        self.assertEqual((shown[4], gap['pause_after']), (row['error'], row['pause_after']))
        target = f"/api/chunks/0?expected_book_token={status['book_token']}&expected_uid={0:012x}"
        self.assertEqual(shown[0], self.request('POST', target, json={'pause_after': 500})['error'])
        self.assertEqual(shown[0], self.request('DELETE', target)['deleted']['error'])


if __name__ == '__main__':
    unittest.main()
