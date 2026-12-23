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
    finish = books._finish_transaction

    def stop_before_cleanup(*_args, **_kwargs):
        raise PermissionError(13, 'Access is denied')

    with TestClient(application.app, raise_server_exceptions=False,
                    base_url='http://127.0.0.1') as client:
        def answer(value):
            print(json.dumps(value), file=answers, flush=True)
        answer('ready')
        for line in sys.stdin:
            request = json.loads(line)
            books._finish_transaction = stop_before_cleanup if request.pop('stop_cleanup') else finish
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
        self.save(name, 'The new text.', 409 if WINDOWS else 500, stop_cleanup=True)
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


if __name__ == '__main__':
    unittest.main()
