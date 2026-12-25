"""Subprocess text decoding in train_lora must use explicit UTF-8 with replacement."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import train_lora

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
# Contains UTF-8 byte 0x9d (invalid in cp1252) plus non-ASCII scripts.
SENTENCE = 'He said \u201cgood morning\u201d \u2192 \u7530\u4e2d\u3055\u3093, \u00c1lvaro.'


def _non_utf8_env():
    env = {**os.environ, 'LC_ALL': 'C', 'PYTHONUTF8': '0', 'PYTHONCOERCECLOCALE': '0'}
    env.pop('PYTHONIOENCODING', None)
    return env


def _run_in_non_utf8_locale(script):
    env = _non_utf8_env()
    return subprocess.run(
        [sys.executable, '-c', script, str(APP), str(ROOT)],
        cwd=APP,
        env=env,
        capture_output=True,
        encoding='utf-8',
        errors='replace',
        timeout=60,
    )


class TrainLoraSubprocessEncodingTests(unittest.TestCase):
    def test_get_code_lineage_passes_utf8_replace_encoding_to_both_git_calls(self):
        captured = []

        def fake_run(command, **kwargs):
            captured.append((command, kwargs))
            if 'rev-parse' in command:
                return subprocess.CompletedProcess(command, 0, 'deadbeef\n', '')
            return subprocess.CompletedProcess(command, 0, ' M app/train_lora.py\n', '')

        with patch.object(train_lora.subprocess, 'run', side_effect=fake_run):
            lineage = train_lora.get_code_lineage()

        self.assertEqual({'code_commit': 'deadbeef', 'code_dirty': True}, lineage)
        self.assertEqual(2, len(captured))
        for command, kwargs in captured:
            with self.subTest(command=command):
                self.assertTrue(kwargs.get('text'))
                self.assertEqual('utf-8', kwargs.get('encoding'))
                self.assertEqual('replace', kwargs.get('errors'))

    def test_get_training_audio_duration_passes_utf8_replace_encoding_to_ffprobe(self):
        import librosa
        import soundfile as sf

        captured = []

        def fake_run(command, **kwargs):
            captured.append((command, kwargs))
            return subprocess.CompletedProcess(command, 0, '2.5\n', '')

        with patch.object(librosa, 'get_duration', side_effect=sf.SoundFileError('unsupported')), \
                patch.object(train_lora.subprocess, 'run', side_effect=fake_run):
            duration = train_lora.get_training_audio_duration('clip.m4a')

        self.assertEqual(2.5, duration)
        self.assertEqual(1, len(captured))
        kwargs = captured[0][1]
        self.assertTrue(kwargs.get('text'))
        self.assertEqual('utf-8', kwargs.get('encoding'))
        self.assertEqual('replace', kwargs.get('errors'))

    def test_get_code_lineage_decodes_utf8_and_invalid_bytes_under_non_utf8_locale(self):
        child_script = f'''
import json, subprocess, sys
from unittest.mock import patch
sys.path[:0] = sys.argv[1:3]
import train_lora

SENTENCE = {ascii(SENTENCE)}
BAD = b' \\xff\\n'
real_run = subprocess.run

def make_runner(responses):
    def run(command, **options):
        key = 'rev-parse' if 'rev-parse' in command else 'status'
        stdout, stderr, code = responses[key]
        body = (f'import sys; sys.stdout.buffer.write({{stdout!r}}); '
                f'sys.stderr.buffer.write({{stderr!r}}); sys.exit({{code}})')
        return real_run([sys.executable, '-I', '-S', '-c', body], **options)
    return run

# Case 1: rev-parse emits UTF-8 commit text + invalid bytes on stderr; status emits UTF-8 + invalid bytes on stdout/stderr.
responses_dirty = {{
    'rev-parse': ((SENTENCE + '\\n').encode('utf-8'), SENTENCE.encode('utf-8') + BAD, 0),
    'status': ((' M ' + SENTENCE + '\\n').encode('utf-8') + BAD, SENTENCE.encode('utf-8') + BAD, 0),
}}
with patch.object(train_lora.subprocess, 'run', side_effect=make_runner(responses_dirty)):
    dirty_result = train_lora.get_code_lineage()

# Case 2: status stdout is empty while stderr emits UTF-8 + invalid bytes.
responses_clean = {{
    'rev-parse': (b'abcdef0123456789\\n', SENTENCE.encode('utf-8') + BAD, 0),
    'status': (b'', SENTENCE.encode('utf-8') + BAD, 0),
}}
with patch.object(train_lora.subprocess, 'run', side_effect=make_runner(responses_clean)):
    clean_result = train_lora.get_code_lineage()

print(json.dumps({{'dirty': dirty_result, 'clean': clean_result}}, ensure_ascii=True))
'''
        result = _run_in_non_utf8_locale(child_script)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual({'code_commit': SENTENCE, 'code_dirty': True}, payload['dirty'])
        self.assertEqual({'code_commit': 'abcdef0123456789', 'code_dirty': False}, payload['clean'])

    def test_get_training_audio_duration_decodes_utf8_and_invalid_bytes_under_non_utf8_locale(self):
        child_script = f'''
import json, subprocess, sys
from unittest.mock import patch
sys.path[:0] = sys.argv[1:3]
import librosa
import soundfile as sf
import train_lora

SENTENCE = {ascii(SENTENCE)}
BAD = b' \\xff\\n'
real_run = subprocess.run

def run_bytes(stdout, stderr, code):
    def _run(command, **options):
        body = (f'import sys; sys.stdout.buffer.write({{stdout!r}}); '
                f'sys.stderr.buffer.write({{stderr!r}}); sys.exit({{code}})')
        return real_run([sys.executable, '-I', '-S', '-c', body], **options)
    return _run

with patch.object(librosa, 'get_duration', side_effect=sf.SoundFileError('unsupported')):
    with patch.object(train_lora.subprocess, 'run',
                      side_effect=run_bytes(b'1.25\\n', SENTENCE.encode('utf-8') + BAD, 0)):
        duration = train_lora.get_training_audio_duration('clip.m4a')

    err_stderr = None
    with patch.object(train_lora.subprocess, 'run',
                      side_effect=run_bytes(b'', SENTENCE.encode('utf-8') + BAD, 1)):
        try:
            train_lora.get_training_audio_duration('clip.m4a')
        except subprocess.CalledProcessError as exc:
            err_stderr = exc.stderr

print(json.dumps({{'duration': duration, 'err_stderr': err_stderr}}, ensure_ascii=True))
'''
        result = _run_in_non_utf8_locale(child_script)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(1.25, payload['duration'])
        self.assertIsNotNone(payload['err_stderr'])
        self.assertIn(SENTENCE, payload['err_stderr'])
        self.assertIn('\ufffd', payload['err_stderr'])


if __name__ == '__main__':
    unittest.main()
