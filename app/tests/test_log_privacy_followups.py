"""Capture synthetic launch, worker and Editor failures without a model."""
import asyncio
import hashlib
import io
import json
import os
import posixpath
import re
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st
import requests
from urllib3.connection import HTTPConnection
from urllib3.connectionpool import HTTPConnectionPool
from urllib3.exceptions import ConnectTimeoutError, MaxRetryError, NameResolutionError, NewConnectionError

import atofe_redaction_patterns
import atofe_ssh_redaction
import atofe_token_folding
import core
import lmstudio_settings as settings
import readalong_export
import render_failure_reason
import review_startup
import speaker_identity
import tts
from atofe_redaction_patterns import _LOG_TOKEN
from project import GENERATION_INPUTS_CHANGED
from review_startup import get_path_free_text, get_path_free_traceback, get_safe_error
from routers import editor, preparer, system
import julie_config_secrets
import julie_config_validation
import julie_gpu_stats
import julie_llm_diagnostics
from tests.lmstudio_settings_family import LMSTUDIO_SETTINGS_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests import hypothesis_profile  # noqa: F401  (loads the bounded profile)
from tests import test_private_task_logs
from tests.test_chunk_lock_journal_safety import editor_http_fixture
from validation_reporting import get_text_fingerprint
from tests.refactor_patch_helpers import get_editor_family, patch_family


PRIVATE = "PrivateShelf"
PATH = f"/srv/{PRIVATE} Books/voice.pt"
URL = "https://tts.invalid:7860/privateEndpoint"
MESSAGE = f"Cannot open {PATH} at {URL}"
SAFE_MESSAGE = 'Cannot open voice.pt at <redacted>'
WINDOWS_PATH = rf'C:\Users\{PRIVATE}\My Books\voice.pt'
TAKE_CHANGED = 'The selected audio take changed. Refresh Editor.'
SENTENCE = "A synthetic private sentence slipped into this reply."


class WorkerLogs(unittest.TestCase):
    def test_launch_command_and_missing_interpreter(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = dict(running=False, logs=[], status='idle')
            with patch.dict(core.process_state, persona=state), patch.object(core, 'API_LOG_DIR', tmp), \
                 self.assertLogs(core.logger, 'INFO') as captured:
                core.run_process([str(Path(tmp, PRIVATE, 'missing')), 'generate_personas.py', '--url', URL], 'persona')
            self.assertEqual('failed', state['status'])
            self.assertFalse(state['running'])
            log = '\n'.join(captured.output + state['logs'])
            self.assertNotIn(PRIVATE, log)
            self.assertNotIn('tts.invalid', log)
            self.assertNotIn('Traceback (most recent', log)
            self.assertIn('generate_personas.py', log)
            self.assertIn('FileNotFoundError', state['logs'][-1])

    def test_storage_and_report_warnings_keep_the_failure_type(self):
        with self.assertLogs(core.logger, 'WARNING') as captured, \
             patch.object(core.shutil, 'disk_usage', side_effect=OSError(MESSAGE)), \
             patch.object(core, '_make_llm_client', side_effect=RuntimeError(SENTENCE)):
            core._warn_corrupted_json('config', PATH, 'using default', ValueError(MESSAGE))
            self.assertEqual((False, 0), core.check_disk_space(PATH, 1))
            self.assertIsNone(core._llm_summarize_report('test'))
        self.assertEqual(3, len(captured.output))
        for reason, line in zip(('ValueError', 'OSError', 'RuntimeError'), captured.output):
            self.assertIn(reason, line)
            self.assertNotIn(PRIVATE, line)
            self.assertNotIn(SENTENCE, line)

    def test_storage_warnings_keep_parse_location_and_disk_reason(self):
        error = json.JSONDecodeError('Expecting value', SENTENCE + '\n  ', len(SENTENCE) + 3)
        with self.assertLogs(core.logger, 'WARNING') as captured, \
             patch.object(core.shutil, 'disk_usage', side_effect=OSError(28, 'No space left on device', PATH)):
            core._warn_corrupted_json('config', PATH, 'using default', error)
            self.assertEqual((False, 0), core.check_disk_space(PATH, 1))
            core._warn_corrupted_json('config', PATH, 'using default', ValueError(SENTENCE))
        self.assertIn('line 2 column 3', captured.output[0])
        self.assertIn('No space left on device', captured.output[1])
        self.assertTrue(captured.output[2].endswith('using default: ValueError'))
        self.assertNotIn(PRIVATE, str(captured.output))
        self.assertNotIn(SENTENCE, str(captured.output))

    def test_stream_cleanup_failure_keeps_frames_and_raises_original_error(self):
        process = SimpleNamespace(pid=123, stdout=io.StringIO())
        with patch.object(core, 'start_owned_subprocess', return_value=process), \
             patch.object(core.threading.Thread, 'start', side_effect=RuntimeError('stream failed')), \
             patch.object(core, 'ensure_failed_subprocess_stopped', side_effect=OSError(MESSAGE)), \
             self.assertLogs(core.logger, 'ERROR') as captured, self.assertRaisesRegex(RuntimeError, 'stream failed'):
            core._stream_subprocess_to_logs(['worker'], '.', {'logs': []})
        log = '\n'.join(captured.output)
        self.assertIn('Failed to stop subprocess', log)
        self.assertIn('OSError', log)
        self.assertIn('_stream_subprocess_to_logs', log)
        self.assertNotIn('Traceback (most recent', log)
        self.assertNotIn(PRIVATE, log)

    def test_history_failures_preserve_the_worker_result(self):
        for start_error in (None, OSError(MESSAGE)):
            state = dict(running=True, logs=[], status='running', artifacts=[{}])
            with self.subTest(start_error=start_error), self.assertLogs(core.logger, 'ERROR') as log, \
                 patch.dict(core.process_state, persona=state), patch.object(core, 'prune_runs'), \
                 patch.object(core, 'start_run', side_effect=start_error, return_value='run'), \
                 patch.object(core, 'record_artifact', side_effect=OSError(MESSAGE)), \
                 patch.object(core, 'finish_run', side_effect=OSError(MESSAGE)):
                core._run_claimed_background_task('persona', Mock(side_effect=PermissionError(13, 'denied', PATH)))
                self.assertEqual('failed', state['status'])
                self.assertNotIn(PRIVATE, str(log.output + state['logs']))
                self.assertIn('PermissionError', state['logs'][-1])
                self.assertIn('OSError', str(log.output))

    def test_malformed_manifest_keeps_valid_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, PRIVATE, 'manifest.json')
            path.parent.mkdir()
            path.write_text('[{}, 2]')
            with self.assertLogs(core.logger, 'WARNING') as captured:
                self.assertEqual([{}], core._load_manifest(str(path)))
            self.assertIn('manifest.json', captured.output[0])
            self.assertNotIn(PRIVATE, captured.output[0])

    def test_unreadable_and_unbound_saved_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp, PRIVATE, 'book.json')
            script.parent.mkdir()
            script.write_text('[]')
            meta = script.with_suffix('.meta.json')
            with self.assertLogs(readalong_export.logger, 'WARNING') as log:
                meta.write_text('{')
                self.assertEqual([], readalong_export.get_recorded_source_normalizations(None, str(script)))
                self.assertIsNone(readalong_export.get_refreshed_saved_script_metadata(str(script), b'[]'))
                meta.write_text(json.dumps({'source_normalizations': [{}]}))
                self.assertEqual([], readalong_export.get_recorded_source_normalizations(None, str(script)))
            self.assertEqual(3, len(log.output))
            for line in log.output:
                self.assertIn('book.meta.json', line)
                self.assertNotIn(PRIVATE, line)

    def test_alias_refusals_keep_the_reason_without_the_proposal(self):
        for maps, reason in [
                ([{'ELLA': SENTENCE}], 'not a roster'),
                ([{SENTENCE: 'NARRATOR'}], 'protected speaker'),
                ([{SENTENCE: 'ALICE'}, {SENTENCE: 'ELLA'}], 'conflicting automatic'),
                ([{SENTENCE: 'ELLA', 'ELLA': SENTENCE}], 'alias cycle')]:
            with self.subTest(reason=reason), redirect_stdout(io.StringIO()) as out:
                self.assertEqual({}, speaker_identity.get_safe_alias_proposals(maps, ['ELLA', 'ALICE']))
                self.assertIn(reason, out.getvalue())
                self.assertNotIn(SENTENCE, out.getvalue())
                self.assertIn(get_text_fingerprint(SENTENCE), out.getvalue())
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual({}, speaker_identity.get_resolved_speaker_merge_map(maps[0]))
        self.assertIn('alias cycle', out.getvalue())
        self.assertNotIn(SENTENCE, out.getvalue())


class DiagnosticLogs(unittest.TestCase):
    run_worker = test_private_task_logs.NicknameLogs.run_worker

    def test_decade_in_a_quoted_folder_keeps_the_file_only(self):
        for message, expected in [
                ("lock on 'Zq7 Rock '80s/a.mp3'", "lock on 'a.mp3'"),
                ("lock on 'Zq7 O'Brien '90s/a.mp3' failed", "lock on 'a.mp3' failed"),
                ('open "Zq7 Rock "80s/a.mp3" failed', 'open "a.mp3" failed'),
                ("open(b'1Zq7 Dir/a.epub')", "open(b'a.epub')"),
                ("'5' items in /srv/Zq7 Dir/a.mp3", "'5' items in a.mp3")]:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))

    def test_user_field_keeps_the_reason_and_file(self):
        for fields in ('user=zq7user host=zq7host', 'user = "Zq7 User" host=zq7host', 'user: zq7user host=zq7host',
                       "user='zq7user' host=zq7host"):
            with self.subTest(fields=fields):
                self.assertEqual('<redacted> <redacted>: Permission denied in a.mp3',
                                 get_path_free_text(fields + ': Permission denied in /srv/Zq7 Dir/a.mp3'))
        for text in ('user cancelled', 'current user is offline', 'superuser=ok', 'user name missing'):
            self.assertEqual(text, get_path_free_text(text))

    def test_peer_addresses_and_malformed_host_repeats(self):
        for message, expected in [
                ('peer 10.0.7.7 failed', 'peer <redacted> failed'),
                ('peer 2001:db8::7 failed', 'peer <redacted> failed'),
                ('peer 10.0.7.7:443 failed', 'peer <redacted> failed'),
                ('peer fe80::1%eth0 failed', 'peer <redacted> failed'),
                ('peer 10.0.7.7. failed', 'peer <redacted>. failed'),
                ("Connecting to 'atlas' failed; atlas down", 'Connecting to <redacted> failed; <redacted> down'),
                ('failed (10.0.7.7:443)', 'failed (<redacted>)'),
                ('(1e5%Connection to zq7host lost)', '(1e5%Connection to <redacted> lost)'),
                ('Connection refused by zq7host', 'Connection refused by <redacted>'),
                ('host="zq7 host" retry zq7 host', '<redacted> retry <redacted>'),
                ('host="zq7 host" retry zq7 or host', '<redacted> retry zq7 or host')]:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))
        for text in ('version 10.0.7.7', 'version (10.0.7.7)', 'peer 1.2.3 failed', 'peer 999.1.1.1 failed',
                     'peer 01:02:03:04', 'peer worker.py:42', 'peer review failed; review retry',
                     'Connection refused by the server', 'peer atlas failed'):
            self.assertEqual(text, get_path_free_text(text))

    def test_host_at_the_end_of_a_clause(self):
        self.assertEqual('<redacted> retry <redacted>', get_path_free_text("host='zq7host.example;' retry zq7host.example"))
        for phrase in ('Connection to ', 'connect to host ', 'Connection closed by ', 'Connecting to ', 'host='):
            for mark in (';', '!', '?', '.', '...'):
                with self.subTest(phrase=phrase, mark=mark):
                    prefix = '' if phrase == 'host=' else phrase
                    self.assertEqual(prefix + '<redacted>' + mark + ' retry <redacted> down',
                                     get_path_free_text(phrase + 'zq7host.example' + mark + ' retry zq7host.example down'))
        self.assertEqual('Connecting to database...', get_path_free_text('Connecting to database...'))

    def test_connection_reset_by_peer_stays_readable(self):
        self.assertEqual('ConnectionResetError (Connection reset by peer)',
                         get_safe_error(ConnectionResetError(104, 'Connection reset by peer')))
        for text in ('Connection reset by peer. The peer may be down.', 'Connection closed by peer',
                     'Connection reset by server', 'Connection reset by remote host'):
            with self.subTest(text=text):
                self.assertEqual(text, get_path_free_text(text))
        self.assertEqual('Connection reset by remote host <redacted> port 22',
                         get_path_free_text('Connection reset by remote host 10.0.7.7 port 22'))

    def test_two_lock_timeouts_on_one_line_stay_separate(self):
        line = ('Could not acquire file lock on /srv/Zq7 Dir/a.lock within 5 seconds. '
                'Could not acquire file lock on /srv/Zq7 Dir/b.lock within 7 seconds.')
        self.assertEqual('Could not acquire file lock on a.lock within 5 seconds. '
                         'Could not acquire file lock on b.lock within 7 seconds.', get_path_free_text(line))

    def test_openssh_addresses_keep_failure_and_filename(self):
        for message, expected in [
                ('Connection reset by 10.0.7.7 port 22', 'Connection reset by <redacted> port 22'),
                ('Connection reset by zq7host.example port 22', 'Connection reset by <redacted> port 22'),
                ("The authenticity of host 'zq7host.example (10.0.7.7)' can't be established.",
                 "The authenticity of host <redacted> can't be established."),
                ("The authenticity of host 'zq7host.example (10.0.7.7)' retry zq7host.example at 10.0.7.7",
                 "The authenticity of host <redacted> retry <redacted> at <redacted>"),
                ('Connection to zq7host.example (10.0.7.7) refused', 'Connection to <redacted> (<redacted>) refused'),
                ('Connection to zq7host.example (2001:db8::7) refused', 'Connection to <redacted> (<redacted>) refused'),
                ('Connection to zq7host.example (retry) refused', 'Connection to <redacted> (retry) refused')]:
            with self.subTest(message=message):
                self.assertEqual(expected + ' in a.mp3', get_path_free_text(message + ' in /srv/Zq7 Dir/a.mp3'))

    def test_plain_connection_status_does_not_hide_later_prose(self):
        for status in ('failed', 'closed', 'timed out', 'refused'):
            with self.subTest(status=status):
                self.assertEqual(f'Connection to <redacted> {status}; model not loaded',
                                 get_path_free_text(f'Connection to model {status}; model not loaded'))
        self.assertEqual('Connecting to <redacted> failed', get_path_free_text('Connecting to atlas failed'))
        self.assertEqual('Connection to <redacted> failed; <redacted> retry <redacted>',
                         get_path_free_text('Connection to atlas failed; host=atlas retry atlas'))

    def test_frame_comment_concatenation_and_nul(self):
        for line, expected in [
                ('x = 1  # ratio a/b in /srv/Zq7 Dir/a.epub', 'x = 1  # ratio a/b in a.epub'),
                ("x = ('/srv/Zq7 ' 'Dir/a.epub')", "x = ('' 'a.epub')"),
                ("x = ('Zq7 ' 'Dir/a.epub')", "x = ('' 'a.epub')"),
                ("x = a/b\x00c  # /srv/Zq7 Dir/a.epub", "x = a/b\x00c  # a.epub"),
                ("x = a/b\x00c  # host=zq7host", "x = a/b\x00c  # <redacted>"),
                ("x = ('one' 'two', 'Zq7 Dir/a.epub')", "x = ('one' 'two', 'a.epub')")]:
            with self.subTest(line=line):
                self.assertEqual('    ' + expected, get_path_free_text('    ' + line, syntax_source=True, frame_source=True))

    def test_frame_f_strings_are_cleaned_as_one_literal(self):
        # Python 3.12 splits an f-string into tokens. Each literal must still
        # hide the directory words in the fragments before it.
        for line, expected in [
                ("x = ('Zq7 ' f'Dir/{n}.epub')", "x = ('' f'{n}.epub')"),
                ("x = (f'Zq7 {k} ' 'Dir/a.epub')", "x = (f'' 'a.epub')"),
                ("x = (f'Zq7 ' f'Dir/a.epub')", "x = (f'' f'a.epub')"),
                ("x = (f'Zq7 {f\"{k}\"} ' 'Dir/a.epub')", "x = (f'' 'a.epub')"),
                ("x = ('Zq7 ' rf'Dir\\{n}.epub')", "x = ('' rf'{n}.epub')"),
                ("open(f'/srv/{u}/Zq7 Dir/{n}.epub', f'{m}')", "open(f'{n}.epub', f'{m}')"),
                ("x = f'{a/b} /srv/Zq7 Dir/{n}.epub'", "x = f'{n}.epub'")]:
            with self.subTest(line=line):
                self.assertEqual('    ' + expected, get_path_free_text('    ' + line, syntax_source=True, frame_source=True))

    def test_frame_lines_that_python_312_cannot_tokenize_keep_their_code(self):
        # A NUL, a lone surrogate, line continuations and an f-string with a
        # wrong bracket. Columns must not shift.
        for line, expected in [
                ("x = a\0/b + '/srv/Zq7 Dir/a.epub'", "x = a\0/b + 'a.epub'"),
                ("x = ('\ud800', '/srv/Zq7 Dir/a.epub')", "x = ('\ud800', 'a.epub')"),
                ("open('/srv/Zq7 Dir/a.epub', \\", "open('a.epub', \\"),
                ("x = '/srv/Zq7 Dir/a.epub' }f'{'a')", "x = 'a.epub' }f'{'a')"),
                # Only a backslash alone is a continuation. Python 3.12 stops at the first one here.
                ("\\it's{missing}'Zq7 '\\", "<redacted>")]:
            with self.subTest(line=ascii(line)):
                self.assertEqual('    ' + expected, get_path_free_text('    ' + line, syntax_source=True, frame_source=True))

    def test_connection_errors_hide_host_fields_and_ports_but_keep_file_names(self):
        host = 'zq7host.example'
        conn = HTTPConnection(host, 7860)
        pool = HTTPConnectionPool(host, 7860)
        for cause, reason in [
                (NameResolutionError(host, conn, socket.gaierror(-2, 'Name or service not known')),
                 'Name or service not known'),
                (ConnectTimeoutError(conn, f'Connection to {host} timed out. (connect timeout=5)'), 'timed out'),
                (NewConnectionError(conn, 'Failed to establish a new connection: [Errno 111] Connection refused'),
                 'Connection refused')]:
            with self.subTest(cause=type(cause).__name__):
                error = requests.exceptions.ConnectionError(MaxRetryError(pool, '/v1/chat', cause))
                log = get_safe_error(error)
                self.assertNotIn(host, log)
                self.assertIn(reason, log)
                self.assertIn('Max retries exceeded with url: chat', log)
        for message, expected in [
                ("host = 'x' failed at x", '<redacted> failed at <redacted>'),
                ('HOST = "x" failed at x', '<redacted> failed at <redacted>'),
                ("host='/' failed opening /srv/Zq7Private/a.mp3", '<redacted> failed opening a.mp3'),
                ("host='/' failed opening /srv/Zq7Private!/.cover.png", '<redacted> failed opening .cover.png'),
                ("host=' ' failed at chunk 3/4", '<redacted> failed at chunk 3/4'),
                ('host=api error: rapid api failure', '<redacted> error: rapid <redacted> failure'),
                ('host=api api-v2 my_api api2', '<redacted> api-v2 my_api api2'),
                ('host=zq7host.example retry ZQ7HOST.EXAMPLE', '<redacted> retry <redacted>'),
                ('host=None while loading None', '<redacted> while loading None'),
                ('host=1 chunk 1/12 of 11', '<redacted> chunk 1/12 of 11'),
                ("host='zq7host' host='zq7host.example' retry zq7host.example and zq7host",
                 '<redacted> <redacted> retry <redacted> and <redacted>'),
                ("host='red' was red", '<redacted> was <redacted>'),
                ("host='redacted' was redacted", '<redacted> was <redacted>'),
                ('host=redacted url=https://example.test/path', '<redacted> url=<redacted>'),
                ("host='[fe80::1%eth0]' retry [fe80::1%eth0]", '<redacted> retry <redacted>'),
                ("host='fe80::1' retry fe80::1", '<redacted> retry <redacted>'),
                ('connect to fe80::abcd:7860 refused', 'connect to <redacted> refused'),
                ('connect to 1:2:3:4:5:6:7:8:443 refused', 'connect to <redacted> refused'),
                ('connect to ::1:8080 refused', 'connect to <redacted> refused'),
                ('api.zq7host.com.py:443 refused', '<redacted> refused'),
                ("host='zq7host.py' retry zq7host.py:443", '<redacted> retry <redacted>:443'),
                ('name.example:42', '<redacted>'),
                ('name.example:42.', '<redacted>.'),
                ("host='.' retry ... at /srv/Zq7Private/a.mp3 . done", '<redacted> retry ... at a.mp3 . done'),
                ('host=api my-api', '<redacted> my-api'),
                ("host='fe80::1%eth0' retry fe80::1%eth0", '<redacted> retry <redacted>'),
                ("host='FE80::1' retry FE80::1", '<redacted> retry <redacted>'),
                # A dotted Python basename is indistinguishable from a multi-label .py host.
                ('worker.test.py:42 bad', '<redacted> bad'),
                ('zq7host.example:7', '<redacted>')]:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))
        for suffix in ('.)', ".'", '."', '...'):
            with self.subTest(suffix=suffix):
                self.assertEqual('failed at <redacted>' + suffix,
                                 get_path_free_text('failed at zq7host.example:7860' + suffix))
        for message, reason in [
                ("HTTPConnectionPool(host='zq7host.example', port=7860): Max retries exceeded with url: /v1/chat",
                 'Max retries exceeded with url: chat'),
                ('HTTPSConnectionPool(host="zq7host.example", port=443): timed out', 'timed out'),
                ('connect to zq7host.example:7860 refused', 'refused'),
                ('connect to zq7host:80 refused', 'refused'),
                ('connect to 9zq7host.example.:7860 refused', 'refused'),
                ('connect to 192.0.2.7:7860 refused', 'refused'),
                ('connect to [2001:db8::7]:7860 refused', 'refused')]:
            with self.subTest(message=message):
                log = get_safe_error(ConnectionError(message))
                self.assertIn('ConnectionError', log)
                self.assertIn(reason, log)
                self.assertIn('<redacted>', log)
                for private in ('zq7host', '192.0.2.7', '2001:db8'):
                    self.assertNotIn(private, log)
        for text in ('cannot open host.json: invalid', 'read zq7host.example failed', 'worker.py:42: bad value',
                     'File worker.py:42 in run', 'config.json:12', 'main.js:13', 'config.yaml:4', 'config.yml:5',
                     'seq 1:2:3:4:5:6:7:8 kept', 'my-worker.py:42 bad',
                     'loss:0.52 lr:0.0001', 'at 12:30:45 UTC', 'timecode 01:02:03:04 marker',
                     # A bare two-label .py domain looks like a Python source location.
                     'worker.py:42', 'zq7host.py:443 refused',
                     'file voice.wav: invalid at 12:34', 'manifest.json.lock'):
            with self.subTest(text=text):
                self.assertEqual(text, get_path_free_text(text))

    def test_connection_prose_does_not_hide_repeated_words(self):
        for text in ('Connecting to the server failed; the model is not loaded',
                     'connection to LM Studio lost; LM Studio may be down',
                     'Failed to resolve conflict in chunk 3; conflict kept',
                     'Connecting to database...', 'connection to backend refused: backend restarting',
                     'Connecting to TTS server...\nTTS is offline'):
            with self.subTest(text=text):
                self.assertEqual(text, get_path_free_text(text))

    def test_connection_hosts_need_address_or_hyphen_evidence(self):
        for text, expected in [
                ('Connection to fd::beef lost', 'Connection to <redacted> lost'),
                ('Connection to atlas:ssh lost', 'Connection to <redacted> lost'),
                ('Connection to my-host closed; my-host down', 'Connection to <redacted> closed; <redacted> down')]:
            with self.subTest(text=text):
                self.assertEqual(expected, get_path_free_text(text))

    def test_frame_lines_that_do_not_tokenize(self):
        # The tail of a multiline string or an unterminated quote is text, so
        # the whole line is cleaned. An unfinished call is still code.
        for line, expected in [
                ('/srv/alice/Zq7 Dir/a.epub""" + 1/0', '0'),
                ("x = '/srv/alice/Zq7 Dir/a.epub", "x = 'a.epub"),
                ("f(a/b, 'Zq7 Dir/a.epub", 'a.epub'),
                ("and/or the Zq7 Dir/a.epub'''", "a.epub'''"),
                ('x = compute(total/count,', 'x = compute(total/count,'),
                ('result = f(a//b, [', 'result = f(a//b, ['),
                ('x = total/count + \\', 'x = total/count + \\')]:
            with self.subTest(line=line):
                cleaned = get_path_free_text('    ' + line, syntax_source=True, frame_source=True)
                self.assertEqual('    ' + expected, cleaned)
                self.assertNotIn('Zq7', cleaned)

    def test_ssh_and_host_fields_keep_the_reason_and_file(self):
        for message, expected in [
                ('Could not resolve hostname zq7host:: unknown', 'Could not resolve hostname <redacted> unknown'),
                ("host='zq7host:' refused", '<redacted> refused'),
                ('Connection to atlas port 22 timed out', 'Connection to <redacted> port 22 timed out'),
                ('Connection to atlas closed by remote host.', 'Connection to <redacted> closed by remote host.'),
                ('Connecting to atlas failed; atlas down', 'Connecting to <redacted> failed; atlas down'),
                ('Connecting to host atlas failed; atlas down', 'Connecting to host <redacted> failed; <redacted> down'),
                ('Connection to atlas timed out', 'Connection to <redacted> timed out'),
                ('Connection to atlas refused', 'Connection to <redacted> refused'),
                ('Failed to resolve atlas.example', 'Failed to resolve <redacted>'),
                ('Connecting to zq7host lost', 'Connecting to <redacted> lost'),
                ('Connection to [atlas] lost', 'Connection to <redacted> lost'),
                ('Connection to atlas:22 lost', 'Connection to <redacted> lost'),
                ("Connection to 'atlas' lost", 'Connection to <redacted> lost'),
                ('ssh: connect to host zq7host.example port 22: Connection refused',
                 'ssh: connect to host <redacted> port 22: Connection refused'),
                ('ssh: Could not resolve hostname zq7host.example: unknown',
                 'ssh: Could not resolve hostname <redacted>: unknown'),
                ('ssh: Could not resolve hostname zq7host: retry zq7host',
                 'ssh: Could not resolve hostname <redacted>: retry <redacted>'),
                ('Connection closed by 10.0.7.7 port 22', 'Connection closed by <redacted> port 22'),
                ('kex_exchange_identification: Connection closed by remote host 10.0.7.7 port 22',
                 'kex_exchange_identification: Connection closed by remote host <redacted> port 22'),
                ('Connection to zq7host closed by remote host.', 'Connection to <redacted> closed by remote host.'),
                ('Connection to 10.0.7.7 port 22 timed out', 'Connection to <redacted> port 22 timed out'),
                ("Warning: Permanently added 'zq7host,10.0.7.7' (ED25519) to the list of known hosts.",
                 'Warning: Permanently added <redacted> (ED25519) to the list of known hosts.'),
                ('ssh -p 2222 zq7host failed', 'ssh -p 2222 <redacted> failed'),
                ('ssh zq7host failed', 'ssh <redacted> failed'),
                ('Host key verification failed for zq7host', 'Host key verification failed for <redacted>'),
                ('channel 0: open failed: connect failed: Connection refused zq7host',
                 'channel 0: open failed: connect failed: Connection refused <redacted>'),
                ("Failed to resolve 'zq7host.example'", 'Failed to resolve <redacted>'),
                ('getaddrinfo failed for zq7host.example', 'getaddrinfo failed for <redacted>'),
                ('Name or service not known: zq7host.example', 'Name or service not known: <redacted>'),
                ('Connection to host zq7host failed', 'Connection to host <redacted> failed'),
                ('SSH exit 255', 'SSH exit 255'),
                ("[Connect call failed ('10.0.7.7', 1234)]", '[Connect call failed (<redacted>, 1234)]'),
                ('connecting to 10.0.7.7 failed', 'connecting to <redacted> failed'),
                ('connecting to 2001:db8::7 failed', 'connecting to <redacted> failed'),
                ('connecting to fe80::7%eth0 failed', 'connecting to <redacted> failed'),
                ('server_hostname=zq7host remote_host=zq7host host_name=zq7host',
                 '<redacted> <redacted> <redacted>'),
                ("host_name=b'My Zq7 Books/a.mp3'", '<redacted>'),
                ("remote_host='Rock 80's Zq7 Books/a.mp3'", '<redacted>'),
                ('zq7user@zq7host: Permission denied; retry zq7host later',
                 '<redacted>: Permission denied; retry <redacted> later'),
                ('connect to zq7host.example:22 refused; zq7host.example down',
                 'connect to <redacted> refused; <redacted> down'),
                ('zq7user@[2001:db8::7]:22 retry 2001:db8::7', '<redacted> retry <redacted>'),
                ("host=' zq7host' retry zq7host", '<redacted> retry <redacted>'),
                ('worker.py:42 retry worker.py', 'worker.py:42 retry worker.py'),
                ('user@host format is required', '<redacted> format is required'),
                ("SSH to 'zq7host.example' failed", 'SSH to <redacted> failed'),
                ('zq7user@fe80::1: Permission denied', '<redacted>: Permission denied'),
                ('zq7user@zq7host.example: Permission denied (publickey).',
                 '<redacted>: Permission denied (publickey).'),
                ('connect to zq7user@zq7host.example:22 refused', 'connect to <redacted> refused'),
                ('zq7-user@[2001:db8::5]:22 refused', '<redacted> refused'),
                ("{'host': 'zq7host.example', 'port': 7860}", "{<redacted>, 'port': 7860}"),
                ('{"hostname": "zq7host.example"}', '{<redacted>}'),
                ('Host: zq7host.example', '<redacted>'),
                ('hostname=zq7host.example', '<redacted>'),
                ("host='zq7user@zq7host.example' retry zq7user@zq7host.example", '<redacted> retry <redacted>'),
                ("host='zq7user@zq7host.example' retry zq7host.example", '<redacted> retry <redacted>'),
                ("host='[2001:db8::5]' retry 2001:db8::5", '<redacted> retry <redacted>'),
                ("host='[2001:db8::5]:22' retry 2001:db8::5", '<redacted> retry <redacted>'),
                ("host='[.]' retry ...", '<redacted> retry ...'),
                ("host='zq7host.example:22' retry zq7host.example", '<redacted> retry <redacted>'),
                ('ghost=ok vhost: ready', 'ghost=ok vhost: ready')]:
            with self.subTest(message=message):
                self.assertEqual(expected + ' in a.mp3', get_path_free_text(message + ' in /srv/Zq7Private/a.mp3'))

    def test_login_scan_starts_only_at_a_user_boundary(self):
        # Retrying every suffix of a long identifier without an @ is quadratic.
        self.assertIsNone(_LOG_TOKEN.match('longidentifier', 1))
        self.assertIsNone(_LOG_TOKEN.match('longidentifier@host', 1))
        self.assertIsNotNone(_LOG_TOKEN.fullmatch('longidentifier@host'))

    def test_prefixed_paths_hide_folders_in_messages_and_tracebacks(self):
        for message, expected in [
                (OSError(2, 'No such file', b'My Zq7 Books/a.epub'), "[Errno 2] No such file: b'a.epub'"),
                (OSError(2, 'No such file', b'Zq7 Dir/a.epub', None, b'Zq7 Other/b.epub'),
                 "[Errno 2] No such file: b'b.epub'"),
                ("open(f'Zq7 Dir/{x}.epub') failed", "open(f'{x}.epub') failed"),
                ("open(b'1Zq7 Dir/a.epub')", "open(b'a.epub')"),
                ("x = b'Zq7 dir / x/a.epub", "x = b'a.epub"),
                ('host_name=b"My Zq7 Books/a.mp3', '<redacted>'),
                ("ssh: Could not resolve hostname b'My Zq7 Books/a.mp3", 'ssh: Could not resolve hostname <redacted>'),
                ("open(u'Zq7 dir / x/a.epub') failed", "open(u'a.epub') failed"),
                (r"x = r'C:\Users\bob\Zq7 Books\a.epub' + y", "x = r'a.epub' + y"),
                *((f"open({prefix}'Zq7 Books/a.epub')", f"open({prefix}'a.epub')")
                  for prefix in ('r', 'rb', 'Br', 'fr', 'RF', 'B', 'F', 'U', 't', 'tr', 'RT'))]:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))
                error = message if isinstance(message, OSError) else ValueError(message)
                self.assertEqual(f'{type(error).__name__}: {expected}\n', get_path_free_traceback(error))

    def test_apostrophes_preserve_prose_and_do_not_end_paths(self):
        for message, expected in [
                ("Can't open /srv/Zq7Private/a.mp3", "Can't open a.mp3"),
                ("Bob's voice is 3/10 done", "Bob's voice is 3/10 done"),
                ("Rob's book /home/alice/Zq7/a.epub ok", "Rob's book a.epub ok"),
                ("It's at /srv/Zq7Private/x.mp3", "It's at x.mp3"),
                ("It's O'Brien's turn in the 80's", "It's O'Brien's turn in the 80's"),
                ("the 80's were rock 'n' roll", "the 80's were rock 'n' roll"),
                ("'5' items in /srv/Zq7Private/x.mp3", "'5' items in x.mp3"),
                ("lock on 'Zq7 Rock 80's/a.mp3'", "lock on 'a.mp3'"),
                ("lock on 'Zq7 Rock 80's Disc 1/a.mp3'", "lock on 'a.mp3'"),
                ("lock on 'Zq7 Hits 1990's/01 Intro.mp3' (timeout 10s)", "lock on '01 Intro.mp3' (timeout 10s)"),
                ("lock on Zq7_80's/a.mp3", "lock on a.mp3"),
                ("lock on 'Zq7 R's/a.mp3'", "lock on 'a.mp3'"),
                ("Connection to 'Zq7 O'Brien Private Folder/a.epub' failed", "Connection to 'a.epub' failed"),
                ("remote_host=/srv/alice/My Zq7 Books/a.epub failed", "a.epub failed"),
                ("lock on 'Zq7 Rock 80's/01 Intro.mp3'", "lock on '01 Intro.mp3'"),
                ("lock on '/srv/alice/Zq7 80's/a.mp3'", "lock on 'a.mp3'"),
                ('cannot open "Zq7 Rock 80\'s/a.mp3"', 'cannot open "a.mp3"'),
                ("log_'Zq7 Books/a.mp3'", "log_'a.mp3'"),
                ("/srv/alice/Zq7'x/a.epub'", "a.epub'"),
                ("/srv/alice/Zq7-'x/a.epub'", "a.epub'"),
                ("'x/Zq7dir'/srv/alice/b.epub", "'b.epub"),
                ("'x/a' and 'b/c' /srv/alice/d.txt", "'d.txt"),
                ('/srv/alice/Zq7/a.epub:12: warning', '<redacted>: warning'),
                ("lock on 'Zq7Private O'Brien Disc 1/01 Intro.mp3'", "lock on '01 Intro.mp3'"),
                (r"lock on 'Zq7Private O'Brien Disc 1\01 Intro.mp3'", "lock on '01 Intro.mp3'"),
                ("run app/adapter_checkpoint_transaction.py --recover-output '/srv/O'\"'\"'Zq7/lora_models/voice'",
                 "run adapter_checkpoint_transaction.py --recover-output 'voice'"),
                ('lock on /srv/Zq7Private "foo/bar" /a.mp3', 'lock on a.mp3'),
                ("It's 3/4 done, see https://example.test/private", "It's 3/4 done, see <redacted>")]:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))

    def test_loader_handles_quotes_fractions_and_tabs(self):
        self.assertEqual('expected 3/4 entries in 4, got 2/4', get_path_free_text(
            'expected 3/4 entries in /srv/alice/Zq7 1/4, got 2/4'))
        # The final component can be a file name. We deliberately keep it
        # when the line has the complete expected/got count format.
        self.assertEqual('expected 3/4 entries in Zq7Private, got 1/2', get_path_free_text(
            'expected 3/4 entries in /srv/Zq7Private, got 1/2'))
        self.assertEqual('cannot open x.json\nchunk 3/4 done', get_path_free_text(
            'cannot open /srv/Zq7Private/x.json\nchunk 3/4 done'))
        self.assertEqual("Speaker 'Zq7 left\nchunk 3/4 done", get_path_free_text(
            "Speaker 'Zq7 left\nchunk 3/4 done"))
        self.assertEqual('loading\nexpected 3/4 entries in x.json, got 1/2', get_path_free_text(
            'loading\nexpected 3/4 entries in /srv/Zq7Private/x.json, got 1/2'))
        for message, expected in [
                ('cannot open /srv/Zq7Private, got 1/2 expected 3/4 in /srv/Zq7Other Disc, got 5/6',
                 'cannot open 6'),
                ("Speaker O'Brien finished 3/4", "Speaker O'Brien finished 3/4"),
                ("Speaker 'O'Brien' finished 3/4", "Speaker 'O'Brien' finished 3/4"),
                ("lock on 'O'Brien Zq7Private Disc 1/01 Intro.mp3'", "lock on '"),
                ('Chapter "One" progress 3/4', 'Chapter "One" progress 3/4'),
                ("speaker 'Alice' got 3/4 lines", "speaker 'Alice' got 3/4 lines"),
                ('ratio 3/4 too high and/or wrong', 'ratio 3/4 too high or wrong'),
                ("Timed out on '/srv/O'Brien/PrivateShelf/a.lock' after 5s", "Timed out on 'a.lock' after 5s"),
                (r"lock on C:\Users\Jane's Audiobooks\a.lock within 5s", "lock on a.lock within 5s"),
                ('lock on /srv/The "Gull" Books/a.lock within 5s', 'lock on a.lock within 5s'),
                ("lock on 'PrivateShelf Books/x.lock' for 'a'", "lock on 'x.lock' for 'a'"),
                ('cannot decode /srv/PrivateShelf Disc 1/01 Intro.mp3', 'cannot decode 01 Intro.mp3'),
                ('cannot decode /srv/PrivateShelf Disc 1/01.mp3', 'cannot decode 01.mp3'),
                ('cannot open /srv/PrivateShelf Shelf 7/12', 'cannot open 12'),
                ("lock on 'PrivateShelf Disc 1/01 Intro.mp3' for 'a'", "lock on '01 Intro.mp3' for 'a'"),
                ('cannot open /srv/PrivateShelf.json, got 7/12', 'cannot open 12'),
                ('cannot open /srv/PrivateShelf, got 7/12', 'cannot open 12'),
                ('cannot open /srv/PrivateShelf Shelf N/A', 'cannot open A'),
                ('cannot open /srv/PrivateShelf (1/12)', 'cannot open 12)'),
                (r'cannot open C:\Music\PrivateShelf Disc 1/02 Intro.mp3', 'cannot open 02 Intro.mp3'),
                ("lock on '/srv/PrivateShelf Vol 2/3 x.lock' after 5s", "lock on '3 x.lock' after 5s"),
                ('expected 3/4 entries in /srv/PrivateShelf/x.json, got 1/2', 'expected 3/4 entries in x.json, got 1/2'),
                ('ratio 1/2 of chunk 3/4 failed: N/A', 'ratio 1/2 of chunk 3/4 failed: N/A'),
                ('bad\tvalue x', 'bad value x'),
                (f'cannot connect {URL}', 'cannot connect <redacted>')]:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as tmp, \
                 patch('find_nicknames.get_existing_aliases', side_effect=ValueError(message)):
                log = self.run_worker(Path(tmp))
                self.assertIn('invalid alias registry: ' + expected, log)
                self.assertNotIn('Zq7', log)

    def test_llama_server_context_stays_visible_without_the_url(self):
        with patch.object(settings, 'get_current_status', return_value={
                'runtime': 'llama.cpp', 'context_length': 4096, 'parallel': 2}), \
             redirect_stdout(io.StringIO()) as out:
            print(settings.ensure_ideal_settings('remote', URL, 'fixture')[2])
        self.assertIn('4096', out.getvalue())
        self.assertNotIn('tts.invalid', out.getvalue())

    def test_local_and_remote_failures_keep_only_safe_reasons(self):
        status = dict(management_verified=True, management_port=1234, loaded=True, optimized=False)
        failure = SimpleNamespace(returncode=17, stderr=MESSAGE, stdout='')
        for remote, binary, result, expected in [
                (False, None, failure, 'lms_missing'),
                (False, 'lms', failure, 'lms_load_exit_17'),
                (False, 'lms', OSError(MESSAGE), 'lms_load_error:OSError'),
                (True, None, None, 'remote_server_start_failed'),
                (True, None, failure, 'ssh_exit_17'),
                (True, None, OSError(MESSAGE), 'ssh_error:OSError')]:
            with self.subTest(expected=expected), redirect_stdout(io.StringIO()) as out, \
                 patch.object(settings, 'get_current_status', return_value=status), \
                 patch_family(LMSTUDIO_SETTINGS_FAMILY, 'find_lms_binary', return_value=binary), \
                 patch_family(LMSTUDIO_SETTINGS_FAMILY, 'get_lmstudio_status', return_value=status), \
                 patch_family(LMSTUDIO_SETTINGS_FAMILY, 'get_safe_local_settings', return_value=settings.DEFAULT_SETTINGS), \
                 patch_family(LMSTUDIO_SETTINGS_FAMILY, 'ensure_remote_server_running', return_value=(result is not None, MESSAGE)), \
                 patch_family(LMSTUDIO_SETTINGS_FAMILY, '_ssh_run', side_effect=[result]), \
                 patch.object(settings.subprocess, 'run', side_effect=[failure, result]):
                if remote:
                    with tempfile.TemporaryDirectory() as tmp:
                        log = self.run_worker(Path(tmp))
                else:
                    print(settings.ensure_ideal_settings('local', 'http://localhost:1234', 'local')[2])
                    log = out.getvalue()
                self.assertIn(expected, log)
                self.assertNotIn(PRIVATE, log)
                self.assertNotIn('tts.invalid', log)

    def test_ssh_authenticated_and_invalid_user_connection_closed(self):
        cases = [
            ('Connection closed by authenticating user zq7user 10.0.7.7 port 22',
             'Connection closed by authenticating user <redacted> <redacted> port 22'),
            ('Connection closed by authenticating user zq7user 10.0.7.7 port 22 [preauth]',
             'Connection closed by authenticating user <redacted> <redacted> port 22 [preauth]'),
            ('Connection closed by invalid user zq7user 10.0.7.7 port 22',
             'Connection closed by invalid user <redacted> <redacted> port 22'),
            ('Connection closed by invalid user zq7user 2001:db8::7 port 22 [preauth]',
             'Connection closed by invalid user <redacted> <redacted> port 22 [preauth]'),
            ('Connection closed by authenticated user zq7user 10.0.7.7 port 22',
             'Connection closed by authenticated user <redacted> <redacted> port 22'),
            ('Connection closed by user zq7user 10.0.7.7 port 22',
             'Connection closed by user <redacted> <redacted> port 22'),
            ('Connection closed by user zq7user atlas port 22',
             'Connection closed by user <redacted> <redacted> port 22'),
            ('Connection closed by user zq7user [10.0.7.7]',
             'Connection closed by user <redacted> <redacted>'),
            ('Connection closed by user zq7user [atlas]',
             'Connection closed by user <redacted> <redacted>'),
            ('Connection closed by invalid user \'zq7 x\' 10.0.7.7 port 22',
             'Connection closed by invalid user <redacted> <redacted> port 22'),
            ('Connection closed by invalid user "zq7 x" atlas port 22',
             'Connection closed by invalid user <redacted> <redacted> port 22'),
            ('Connection closed by invalid user zq7user from 10.0.7.7 port 22',
             'Connection closed by invalid user <redacted> from <redacted> port 22'),
            ('Connection closed by invalid user zq7user from atlas port 22',
             'Connection closed by invalid user <redacted> from <redacted> port 22'),
            ('Connection closed by invalid user zq7user,10.0.7.7 port 22',
             'Connection closed by invalid user <redacted>,<redacted> port 22'),
            ('Connection closed by invalid user zq7user host: atlas',
             'Connection closed by invalid user <redacted> <redacted>'),
            ('Connection closed by authenticating user host: aborted?tnr-0',
             'Connection closed by authenticating user <redacted>'),
            ('Connection closed by invalid user host: atlas7',
             'Connection closed by invalid user <redacted>'),
            ('Connection closed by invalid user host: atlas7 port 22',
             'Connection closed by invalid user <redacted> port 22'),
            ('Connection closed by invalid user host= atlas7',
             'Connection closed by invalid user <redacted>'),
            ('Connection closed by invalid user hostname: atlas7 [preauth]',
             'Connection closed by invalid user <redacted> [preauth]'),
            ('Connection closed by user host: atlas7',
             'Connection closed by <redacted> <redacted>'),
            ('Connection closed by invalid user user: zq7user',
             'Connection closed by invalid user <redacted>'),
            ('Connection closed by authenticated user zq7 host: atlas7',
             'Connection closed by authenticated user <redacted> <redacted>'),
            ('Connection closed by user n\u00f6de2 host: 2001:db8::7',
             'Connection closed by <redacted> n\u00f6de2 <redacted>'),
            ('Connection closed by invalid user zq7user user=zq7',
             'Connection closed by invalid user <redacted> <redacted>'),
            ('Connection closed by invalid user zq7user [preauth]',
             'Connection closed by invalid user <redacted> [preauth]'),
            (r'Connection closed by invalid user CORP\zq7u 10.0.7.7 port 22 [preauth] retry /srv/q/f.mp3',
             'Connection closed by invalid user <redacted>'),
            ('Connection reset by authenticated user and.KQ9/x  (KQ9',
             'Connection reset by authenticated user <redacted>  (KQ9'),
            ('x 10.0.7.7 port 22', 'x <redacted> port 22'),
            ('x [2001:db8::7] port 22', 'x <redacted> port 22'),
            ('x 999.1.1.1 port 22', 'x 999.1.1.1 port 22'),
            ('Connection reset by authenticating user zq7user 10.0.7.7 port 22 in /srv/Zq7 Dir/a.mp3',
             'Connection reset by authenticating user <redacted> <redacted> port 22 in a.mp3'),
            ('Connection closed by authenticating user zq7user 10.0.7.7 port 22; retry zq7user at 10.0.7.7',
             'Connection closed by authenticating user <redacted> <redacted> port 22; retry <redacted> at <redacted>'),
            ('Connection closed by invalid user zq7user in /srv/Zq7 Dir/a.mp3',
             'Connection closed by invalid user <redacted> in a.mp3'),
            ('Connection closed by invalid user  10.0.7.7 port 22',
             'Connection closed by invalid user  <redacted> port 22'),
            ('Connection reset by authenticating user zq7user.',
             'Connection reset by authenticating user <redacted>.'),
            ('Connection reset by authenticating user zq7user.\nretry zq7user',
             'Connection reset by authenticating user <redacted>.\nretry <redacted>'),
            # Controls: prose "by user" stays readable while hosts starting with excluded words still redact.
            ('Connection closed by user', 'Connection closed by user'),
            ('Connection closed by user during handshake', 'Connection closed by user during handshake'),
            ('Connection closed by user: timeout', 'Connection closed by user: timeout'),
            ('Connection closed by user: timeout;zq7user', 'Connection closed by <redacted>: timeout;zq7user'),
            ('Connection closed by user during!atlas7', 'Connection closed by <redacted> during!atlas7'),
            ('Connection closed by user timeout', 'Connection closed by <redacted> timeout'),
            ('Connection reset by user!user.example.lan', 'Connection reset by <redacted>'),
            ('Connection closed by user;zq7box port 22', 'Connection closed by <redacted> port 22'),
            ('Connection closed by user?atlas.lan', 'Connection closed by <redacted>'),
            ('Connection closed by 10.0.7.7 port 22', 'Connection closed by <redacted> port 22'),
            ('Connection closed by user-pc port 22', 'Connection closed by <redacted> port 22'),
            ('Connection closed by user.example.lan port 22', 'Connection closed by <redacted> port 22'),
            ('Connection closed by invalid-host port 22', 'Connection closed by <redacted> port 22'),
            ('Connection reset by invalid.zq7.lan port 22', 'Connection reset by <redacted> port 22'),
            ('Connection closed by authenticated-gw port 22', 'Connection closed by <redacted> port 22'),
            ('Connection closed by authenticating.zq7 port 22', 'Connection closed by <redacted> port 22'),
            ('Connection closed by user-pc', 'Connection closed by <redacted>'),
            ('Connection closed by user port 22', 'Connection closed by <redacted> port 22'),
            ('Connection closed by remote host user-pc', 'Connection closed by remote host <redacted>'),
            ('Connection reset by remote host 10.0.7.7 port 22', 'Connection reset by remote host <redacted> port 22'),
        ]
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))

    def test_origin_main_host_repeats_are_not_split_by_additive_names(self):
        # H1: main's reused host is hidden in its own pass before additive user/host repeats.
        cases = [
            ('host=zq7.lan user=lan.ops1 retry zq7.lan.ops1',
             '<redacted> <redacted> retry <redacted>.ops1'),
            ('connect to host web.corp port 22\nuser=corp.admin1 failed: web.corp.admin1',
             'connect to host <redacted> port 22\n<redacted> failed: <redacted>.admin1'),
            ('Connection closed by invalid user lan.ops1 10.0.0.9 port 22; '
             'Permanently added zq7.lan; zq7.lan.ops1',
             'Connection closed by invalid user <redacted> <redacted> port 22; '
             'Permanently added <redacted>; <redacted>.ops1'),
        ]
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))

    def test_whitespace_runs_before_port_keep_the_port_guard(self):
        # L1: any whitespace run before `port N` counts the same as one space.
        cases = [
            ('connect to host failed  port 22', 'connect to host <redacted>  port 22'),
            ('connect to host failed\t\tport 22', 'connect to host <redacted>\t\tport 22'),
            ('Connection to host timed out  port 22', 'Connection to host <redacted> out  port 22'),
            ('Connection closed by invalid user zq7 failed  port 22',
             'Connection closed by invalid user <redacted> <redacted>  port 22'),
            ('connect to host failed \xa0port 22', 'connect to host <redacted> \xa0port 22'),
            ('connect to host failed \u2003port 22', 'connect to host <redacted> \u2003port 22'),
            ('connect to host failed \u2009port 22', 'connect to host <redacted> \u2009port 22'),
            ('connect to host failed \vport 22', 'connect to host <redacted> \vport 22'),
            ('connect to host failed \fport 22', 'connect to host <redacted> \fport 22'),
            ('connect to host failed \x85port 22', 'connect to host <redacted> \x85port 22'),
            ('connect to host failed \u2028port 22', 'connect to host <redacted> \u2028port 22'),
            ('connect to host failed\t\xa0port 22', 'connect to host <redacted>\t\xa0port 22'),
            ('connect to host failed port\xa022', 'connect to host <redacted> port\xa022'),
            ('connect to host failed port\u200322', 'connect to host <redacted> port\u200322'),
            ('connect to host failed PORT 22', 'connect to host <redacted> PORT 22'),
            ('connect to host failed port  22', 'connect to host <redacted> port  22'),
            ('connect to host failed port\t22', 'connect to host <redacted> port\t22'),
            ('Connection to host timed out \xa0port 22', 'Connection to host <redacted> out \xa0port 22'),
            ('Connection closed by invalid user zq7 failed \xa0port 22',
             'Connection closed by invalid user <redacted> <redacted> \xa0port 22'),
            ('Connection closed by invalid user bob port\nconnect to host failed port 22',
             'Connection closed by invalid user <redacted> <redacted>\n'
             'connect to host <redacted> port 22'),
        ]
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))

    def test_surviving_mutant_rows(self):
        # L3: rows that kill the five real-behaviour surviving mutants.
        cases = [
            ('Connecting to \uff12 workers', 'Connecting to <redacted> workers'),
            ('Connecting to 1234567 workers', 'Connecting to <redacted> workers'),
            ('Connection closed by user: atlas', 'Connection closed by <redacted>: atlas'),
            ('Connection closed by invalid user zq7 failed',
             'Connection closed by invalid user <redacted> failed'),
            ('Connecting to 2 Workers', 'Connecting to 2 Workers'),
        ]
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))

    def test_round5_surviving_mutant_rows(self):
        # L2: rows that kill the three real-behaviour surviving round 5 mutants.
        cases = [
            ('[2001:db8::7] port 22; retry 2001:db8::7',
             '<redacted> port 22; retry <redacted>'),
            ('Connecting to 123456 workers', 'Connecting to 123456 workers'),
            ('Connection closed by invalid user zq7 zq7.lan.',
             'Connection closed by invalid user <redacted> <redacted>.'),
        ]
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))

    def test_round6_surviving_mutant_rows(self):
        # L2b: rows that kill the six real-behaviour surviving round 6 mutants.
        cases = [
            ('host=a.a\nretry xa.a.a', '<redacted>\nretry xa.<redacted>'),
            ('host=zq7.lan\nretry Xzq7.lan', '<redacted>\nretry Xzq7.lan'),
            ('Connection closed by invalid user bob PORT\nconnect to host failed port 22',
             'Connection closed by invalid user <redacted> <redacted>\n'
             'connect to host <redacted> port 22'),
            ('Connection to host timed out port\xa022',
             'Connection to host <redacted> out port\xa022'),
            ('Connection closed by invalid user zq7 failed port\xa022',
             'Connection closed by invalid user <redacted> <redacted> port\xa022'),
            ('Connection to host timed out \u2003port 22',
             'Connection to host <redacted> out \u2003port 22'),
        ]
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))

    def test_host_port_repeats_do_not_defeat_port_guard(self):
        # L1b: Shape 2 and timed-out restores are decided before Pass 2d hides a port.
        cases = [
            ('host=port\nconnect to host failed port 22',
             '<redacted>\nconnect to host <redacted> <redacted> 22'),
            ('server_hostname=PORT\nConnection to host timed out port 22',
             '<redacted>\nConnection to host <redacted> out <redacted> 22'),
        ]
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))

    def test_equal_length_host_tie_order_is_fixed(self):
        # N1 / #3266: overlapping equal-length hosts merge completely with no label leak.
        text = '\n'.join(
            'host=a%d.b%d server_hostname=b%d.c%d x a%d.b%d.c%d' % (i, i, i, i, i, i, i)
            for i in range(10)
        )
        expected = '\n'.join('<redacted> <redacted> x <redacted>' for _ in range(10))
        self.assertEqual(expected, get_path_free_text(text))

    def test_distinct_known_tokens_skip_is_exact_and_fast(self):
        # M1: skipping absent tokens keeps exact re.I behavior and avoids per-token scans.
        self.assertEqual('<redacted>', review_startup.redact_known_tokens('Host.Example', ['host.example']))
        self.assertEqual('<redacted>', review_startup.redact_known_tokens('HOST.EXAMPLE', ['HOST.EXAMPLE']))
        self.assertEqual('<redacted>', review_startup.redact_known_tokens('\u017f', ['s']))
        self.assertEqual('<redacted>', review_startup.redact_known_tokens('caf\u00e9', ['CAF\u00c9']))
        self.assertEqual('alpha beta', review_startup.redact_known_tokens('alpha beta', ['gamma']))
        self.assertEqual('xhost.example', review_startup.redact_known_tokens('xhost.example', ['host.example']))
        self.assertEqual('host.examplex', review_startup.redact_known_tokens('host.examplex', ['host.example']))
        self.assertEqual('host-example', review_startup.redact_known_tokens('host-example', ['host.example']))
        self.assertEqual('\u00e9caf\u00e9', review_startup.redact_known_tokens('\u00e9caf\u00e9', ['CAF\u00c9']))
        self.assertEqual('caf\u00e9x', review_startup.redact_known_tokens('caf\u00e9x', ['CAF\u00c9']))
        # M1b: non-ASCII text keeps the ASCII fast path exact, with Unicode edges and fold chars.
        self.assertEqual('caf\u00e9 <redacted>',
                         review_startup.redact_known_tokens('caf\u00e9 Host.Example', ['host.example']))
        self.assertEqual('\u00e9host.example',
                         review_startup.redact_known_tokens('\u00e9host.example', ['host.example']))
        self.assertEqual('host.example\u00e9',
                         review_startup.redact_known_tokens('host.example\u00e9', ['host.example']))
        self.assertEqual('<redacted>', review_startup.redact_known_tokens('s', ['\u017f']))
        self.assertEqual('<redacted>', review_startup.redact_known_tokens('\u0130', ['i']))
        self.assertEqual('user=u1.x', review_startup.redact_known_tokens('user=u1.x', ['\u00fc2.x']))
        self.assertEqual('caf\u00e9 \u2039r\u203a',
                         review_startup.redact_known_tokens('caf\u00e9 HOST', ['host'], '\u2039r\u203a'))
        # Replacements that insert a later token keep the old second-file match behavior.
        self.assertEqual('<<redacted>>', review_startup.redact_known_tokens('longtoken', ['longtoken', 'redacted']))
        self.assertEqual('caf\u00e9 <<redacted>>',
                         review_startup.redact_known_tokens('caf\u00e9 longtoken', ['longtoken', 'redacted']))
        self.assertEqual('\u017f x x',
                         review_startup.redact_known_tokens('abc', ['abc', 's'], '\u017f x'))
        line = ('I\u015f\u0131k caf\u00e9 '
                + ''.join('user=\u00fc%d.x ' % index for index in range(4000)))
        reference = 'word ' * 20000
        ref_samples = []
        for _ in range(3):
            started = time.perf_counter()
            get_path_free_text(reference)
            ref_samples.append(time.perf_counter() - started)
        ref_time = sorted(ref_samples)[1]
        started = time.perf_counter()
        get_path_free_text(line)
        elapsed = time.perf_counter() - started
        self.assertLessEqual(
            elapsed, ref_time * 40,
            f'known_tokens_distinct took {elapsed:.3f}s vs linear reference {ref_time:.3f}s',
        )

        # The host pass already hid these names. None should need a regex scan.
        tokens = [f'\u03b9{i}.lan' for i in range(7000)]
        hosts = ''.join(f'host={token} ' for token in tokens)
        with self.subTest(case='s9_alias_many_absent'):
            started = time.perf_counter()
            result = get_path_free_text(hosts)
            elapsed = time.perf_counter() - started
            self.assertEqual(result, '<redacted> ' * len(tokens))
            self.assertLessEqual(elapsed, ref_time * 40)

        # Only the combining spelling occurs. Check both edges and keep the
        # cost of finding this one token independent of full regex scans.
        with self.subTest(case='iota_only_as_combining_mark'):
            prefix = 'x ' * 50000
            line = prefix + 'a\u03450.lan \u03450.lan \u03450.lanZ'
            started = time.perf_counter()
            result = review_startup.redact_known_tokens(line, tokens)
            elapsed = time.perf_counter() - started
            self.assertEqual(result, prefix + 'a\u03450.lan <redacted> \u03450.lanZ')
            self.assertLessEqual(elapsed, ref_time * 40)

    def test_fold_map_kelvin_dotless_and_numeric_edges(self):
        # L1c: Kelvin sign and dotless i fold with k and i, so repeats stay hidden.
        self.assertEqual('<redacted>\nretry <redacted>',
                         get_path_free_text('host=kvm.lan\nretry \u212avm.lan'))
        self.assertEqual('<redacted>\nretry <redacted>',
                         get_path_free_text('host=dbi.lan\nretry DB\u0131.lan'))
        # N1c: ½ is alphanumeric but not a digit, so it blocks a match inside the name like main.
        self.assertEqual('<redacted>\nretry \u00bdvx.lan',
                         get_path_free_text('host=vx.lan\nretry \u00bdvx.lan'))
        # N1d: folded Greek iota keeps its [\w-] edge, while U+0345 keeps its
        # non-word edge, matching main in both directions.
        self.assertEqual('<redacted>\nretry \u03b9x1.lan',
                         get_path_free_text('host=x1.lan\nretry \u03b9x1.lan'))
        self.assertEqual('<redacted>\nretry \u0399x1.lan',
                         get_path_free_text('host=x1.lan\nretry \u0399x1.lan'))
        self.assertEqual('<redacted>\nretry \u0345<redacted>',
                         get_path_free_text('host=x1.lan\nretry \u0345x1.lan'))
        # The split class is one token pattern class: iota and U+0345 match each other.
        self.assertEqual('<redacted>',
                         review_startup.redact_known_tokens('\u03b9\u03b9.lan', ['\u0345\u03b9.lan']))
        self.assertEqual('<redacted>',
                         review_startup.redact_known_tokens('\u0345\u03b9.lan', ['\u03b9\u03b9.lan']))

        # A later token must still find the combining spelling on either
        # side of a splice and inside the replacement itself.
        for text, replacement, expected in (
            ('\u0345 longtoken', '*', '* *'),
            ('longtoken \u0345', '*', '* *'),
            ('longtoken', '\u0345 x', '\u0345 x x'),
        ):
            self.assertEqual(expected, review_startup.redact_known_tokens(
                text, ['longtoken', '\u03b9'], replacement,
            ))

    def test_ignorecase_fold_table_agrees_with_re_ignorecase(self):
        # L1d: check the whole cased map, not a sample. Pattern-class
        # canonicalisation is the single-character re.I equivalence the token
        # pattern matches; the raw table keeps [\w-] edge membership instead.
        table = atofe_token_folding._get_ignorecase_fold_table()
        pattern_chars = atofe_token_folding._get_ignorecase_pattern_chars()

        def fold(value):
            folded = value.translate(table)
            return ''.join(pattern_chars.get(ch, ch) for ch in folded)

        chars = set()
        for ordinal in range(0x110000):
            if 0xD800 <= ordinal <= 0xDFFF:
                continue
            char = chr(ordinal)
            images = {char.lower(), char.upper(), char.title(), char.casefold()}
            if images == {char}:
                continue
            chars.add(char)
            for image in images:
                if len(image) == 1:
                    chars.add(image)
        groups = {}
        for char in chars:
            groups.setdefault(fold(char), set()).add(char)
            self.assertEqual(
                re.fullmatch(r'[\w-]', char) is not None,
                re.fullmatch(r'[\w-]', char.translate(table)) is not None,
                f'{ord(char):#x} changed [\\w-] membership',
            )
        all_chars = ''.join(sorted(chars))
        for char in sorted(chars):
            matched = set(re.findall(re.escape(char), all_chars, re.I))
            self.assertEqual(groups[fold(char)], matched, f'{ord(char):#x}')

    def test_fold_table_is_built_lazily_and_empty_tokens_skip_folding(self):
        # L2d/N3d: import does not build the table; an empty token list returns
        # before folding; the first real lookup builds the table once.
        script = (
            'import review_startup\n'
            'import atofe_token_folding as rs\n'
            'print(rs._get_ignorecase_fold_rules.cache_info().currsize)\n'
            "print(rs.redact_known_tokens('alpha', []))\n"
            'print(rs._get_ignorecase_fold_rules.cache_info().currsize)\n'
            "print(rs.redact_known_tokens('alpha', ['alpha']))\n"
            'print(rs._get_ignorecase_fold_rules.cache_info().currsize)\n'
        )
        completed = subprocess.run(
            [sys.executable, '-c', script],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(['0', 'alpha', '0', '<redacted>', '1'],
                         completed.stdout.splitlines())

    def test_additive_redaction_returns_new_names_without_mutating_inputs(self):
        # L2 (Rule 17): the additive pass returns new hosts/restorable ids instead of mutating inputs.
        cleaned, new_hosts, restorable_ids = atofe_ssh_redaction._get_additive_ssh_and_port_redactions(
            '10.0.0.1 port 22', '\x00', '\x00\x03\x00', [], re.compile(r'x'),
        )
        self.assertEqual('\x00\x03\x00 port 22', cleaned)
        self.assertEqual({'10.0.0.1'}, new_hosts)
        self.assertEqual(set(), restorable_ids)
        # N3: Shape A returns a restorable slot id without mutating the slots input.
        marker = '\x00'
        slot_marker = atofe_ssh_redaction._encode_slot_marker(marker, 0)
        plain_marker = marker + '\x03' + marker
        slots = [{
            'kind': 'ssh', 'is_bare': True, 'had_colon': False, 'suffix': '',
            'raw_value': 'invalid', 'raw_body': 'invalid',
            'ssh_prefix': 'Connection closed by ', 'escaped_quote': '',
        }]
        slot_re = re.compile(re.escape(marker) + r'([\x01\x02]+|\x03)' + re.escape(marker))
        line = 'Connection closed by ' + slot_marker + ' user ' + plain_marker
        before = [dict(slot) for slot in slots]
        cleaned, new_hosts, restorable_ids = atofe_ssh_redaction._get_additive_ssh_and_port_redactions(
            line, marker, plain_marker, slots, slot_re,
        )
        self.assertEqual(line, cleaned)
        self.assertEqual(set(), new_hosts)
        self.assertEqual({0}, restorable_ids)
        self.assertEqual(before, slots)

    def test_counts_host_failure_words_and_quoted_speakers_stay_readable(self):
        cases = [
            ('Connecting to 2 workers failed', 'Connecting to 2 workers failed'),
            ('Connecting to 1 worker', 'Connecting to 1 worker'),
            ('Connecting to 3 workers: done', 'Connecting to 3 workers: done'),
            ('Connecting to 12 servers', 'Connecting to 12 servers'),
            ('Connection to 2 hosts lost', 'Connection to 2 hosts lost'),
            ('Connecting to 2 nodes (retry)', 'Connecting to 2 nodes (retry)'),
            ('Failed to resolve 3 conflicts', 'Failed to resolve 3 conflicts'),
            ('Failed to resolve 3 speakers: Alice, Bob', 'Failed to resolve 3 speakers: Alice, Bob'),
            ('Connection to host failed; host may be down', 'Connection to host failed; host may be down'),
            ('Connection to host failed (10.0.7.7)', 'Connection to host failed (<redacted>)'),
            ('Connecting to 2 workers (10.0.7.7)', 'Connecting to 2 workers (<redacted>)'),
            ('Connecting to host failed', 'Connecting to host failed'),
            ('Connection to host closed', 'Connection to host closed'),
            ('Connection to host timed out', 'Connection to host timed out'),
            ('Connecting to host lost', 'Connecting to host lost'),
            ('connect to host failed; host may be down', 'connect to host failed; host may be down'),
            # Controls: glued punctuation (H1), count+log-word or singular/plural mismatches (H3),
            # explicit hosts, numeric/non-ASCII aliases and all quoted resolution targets still redact.
            ('connect to host failed!atlas7', 'connect to host <redacted>'),
            ('connect to host failed?atlas7', 'connect to host <redacted>'),
            ('connect to host failed;atlas7', 'connect to host <redacted>'),
            ('connect to host failed..atlas7', 'connect to host <redacted>'),
            ('connect to host failed)atlas7', 'connect to host <redacted>)atlas7'),
            ('connect to host failed,atlas7', 'connect to host <redacted>,atlas7'),
            ('Connection to host timed out port 22', 'Connection to host <redacted> out port 22'),
            ("Connection to host 'failed'", 'Connection to host <redacted>'),
            ("Connecting to '2' workers", 'Connecting to <redacted> workers'),
            ('Connecting to host interrupted!tnr-0', 'Connecting to host <redacted>'),
            ('Connection to 42 error: Connection refused', 'Connection to <redacted> error: Connection refused'),
            ('Connecting to 42 retry', 'Connecting to <redacted> retry'),
            ('Connection to 42 request timed out', 'Connection to <redacted> request timed out'),
            ('Connecting to 1 retry', 'Connecting to <redacted> retry'),
            ('Connecting to 42 worker', 'Connecting to <redacted> worker'),
            ('Connecting to 1 workers', 'Connecting to <redacted> workers'),
            ('Connecting to 2 workersX', 'Connecting to <redacted> workersX'),
            ('Connecting to 2 workers!atlas7', 'Connecting to <redacted> workers!atlas7'),
            ('Connecting to 2 workers2', 'Connecting to <redacted> workers2'),
            ('connect to host atlas port 22', 'connect to host <redacted> port 22'),
            ('connect to host failed port 22', 'connect to host <redacted> port 22'),
            ('connect to host reset: Connection refused', 'connect to host <redacted>: Connection refused'),
            ('Connection to host atlas failed', 'Connection to host <redacted> failed'),
            ('Connection to host 123 failed', 'Connection to host <redacted> failed'),
            ('Connecting to 123 failed', 'Connecting to <redacted> failed'),
            ('Connecting to 123 port 22', 'Connecting to <redacted> port 22'),
            ('Connection to 42 lost', 'Connection to <redacted> lost'),
            ('Connection to 42 reset', 'Connection to <redacted> reset'),
            ('Connection to 42 dropped', 'Connection to <redacted> dropped'),
            ('Connection to 42 unreachable', 'Connection to <redacted> unreachable'),
            ('Connection to 42 refused: x', 'Connection to <redacted> refused: x'),
            ('Connecting to 42 again', 'Connecting to <redacted> again'),
            ('Connecting to 42 now', 'Connecting to <redacted> now'),
            ('Connecting to n\u00f6de2 now', 'Connecting to <redacted> now'),
            ('Connection to n\u00f6de2 dropped', 'Connection to <redacted> dropped'),
            ('Connecting to tnr-0 failed', 'Connecting to <redacted> failed'),
            ('Connecting to node2 failed', 'Connecting to <redacted> failed'),
            ('Connecting to 10-0-7-7 failed', 'Connecting to <redacted> failed'),
            ('Connecting to 10.0.7.7 failed', 'Connecting to <redacted> failed'),
            ('Connection to host-alpha closed', 'Connection to <redacted> closed'),
            ('Failed to resolve 123', 'Failed to resolve <redacted>'),
            ('Failed to resolve 123: Name or service not known',
             'Failed to resolve <redacted>: Name or service not known'),
            ('Failed to resolve atlas failed; atlas down',
             'Failed to resolve <redacted> failed; atlas down'),
            ("Failed to resolve 'atlas'", 'Failed to resolve <redacted>'),
            ('Failed to resolve "atlas"', 'Failed to resolve <redacted>'),
            ("Failed to resolve 'atlas': Name or service not known",
             'Failed to resolve <redacted>: Name or service not known'),
            ("Failed to resolve 'gpubox'; retrying gpubox",
             'Failed to resolve <redacted>; retrying <redacted>'),
            ("HTTPConnectionPool(host='10.0.7.7', port=1234): Failed to resolve 'atlas'",
             'HTTPConnectionPool(<redacted>, port=1234): Failed to resolve <redacted>'),
            ("Failed to resolve 'atlas' ([Errno -2] Name or service not known)",
             'Failed to resolve <redacted> ([Errno -2] Name or service not known)'),
            ("Failed to resolve 'atlas' ([Errno -2] Name or service not known); atlas down",
             'Failed to resolve <redacted> ([Errno -2] Name or service not known); <redacted> down'),
            ("Failed to resolve 'zq7host.example'", 'Failed to resolve <redacted>'),
            ("Failed to resolve 'tnr-0'", 'Failed to resolve <redacted>'),
        ]
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))

    def test_prose_user_colon_user_repeats_curly_quotes_and_json_escapes(self):
        home_zq7 = posixpath.join('/', 'home', 'zq7')
        home_zq7a = posixpath.join('/', 'home', 'Zq7a\u2019w')
        cases = [
            # Only the exact Cancelled/Closed by user:/host: <status word> shape stays readable.
            ('Cancelled by user: timeout', 'Cancelled by user: timeout'),
            ('Cancelled by host: timeout', 'Cancelled by host: timeout'),
            ('Cancelled by user: request', 'Cancelled by user: request'),
            ('Closed by host: abort', 'Closed by host: abort'),
            ('x' * 30 + ' cancelled by user: timeout', 'x' * 30 + ' cancelled by user: timeout'),
            ('x' * 30 + 'uncancelled by user: timeout', 'x' * 30 + 'uncancelled by <redacted>'),
            ('uncancelled' + ' ' * 12 + 'by user: timeout', 'uncancelled' + ' ' * 12 + 'by <redacted>'),
            ('Cancelled by user: /srv/Zq7 Dir/a.mp3', 'Cancelled by <redacted> a.mp3'),
            ('Cancelled by user: zq7user@zq7host', 'Cancelled by <redacted>'),
            (r'Cancelled by user: CORP\alice', 'Cancelled by <redacted>'),
            ('Cancelled by user: deploy', 'Cancelled by <redacted>'),
            ('Cancelled by user: Zq7', 'Cancelled by <redacted>'),
            ("Cancelled by user: 'timeout'", 'Cancelled by <redacted>'),
            ('Cancelled by user: "timeout"', 'Cancelled by <redacted>'),
            ('Cancelled by user=timeout', 'Cancelled by <redacted>'),
            ('Cancelled by hostname: timeout', 'Cancelled by <redacted>'),
            ('Cancelled by user: timeout:atlas', 'Cancelled by <redacted>'),
            ('Closed by host: abort] user=tnr-0', 'Closed by <redacted> <redacted>'),
            ('Closed by host: abort?user-pc', 'Closed by <redacted>'),
            ('Closed by host: abort)atlas7', 'Closed by <redacted>)atlas7'),
            ('Cancelled by user: timeout;zq7user', 'Cancelled by <redacted>'),
            ('Cancelled by user: timeout,zq7user', 'Cancelled by <redacted>,zq7user'),
            ('Closed by host: timeout-gw', 'Closed by <redacted>'),
            ('Connection to host \u201c42\u201d/', 'Connection to host <redacted>'),
            ('Cancelled by user: timeout; host=atlas', 'Cancelled by user: timeout; <redacted>'),
            ('Authentication failed for user: deploy', 'Authentication failed for <redacted>'),
            ('Permission denied for user: root', 'Permission denied for <redacted>'),
            ('SSH for user: ubuntu failed', 'SSH for <redacted> failed'),
            ('login rejected by user: alice', 'login rejected by <redacted>'),
            ('Cannot reach remote host: atlas', 'Cannot reach remote <redacted>'),
            ('Cannot reach the host:gpubox', 'Cannot reach the <redacted>'),
            ('the host: atlas (10.0.7.7)', 'the <redacted> (<redacted>)'),
            ('user: zq7user host=zq7host', '<redacted> <redacted>'),
            ('Host: zq7host.example', '<redacted>'),
            ('Host: atlas', '<redacted>'),
            ('auth failed, user: alice', 'auth failed, <redacted>'),
            ('Cancelled by user: zq7user', 'Cancelled by <redacted>'),
            ('Error from host: zq7host.example', 'Error from <redacted>'),
            # User repeat reuse: values with letters plus a digit or dot repeat; plain words/numbers do not.
            ('user=zq7user retry zq7user', '<redacted> retry <redacted>'),
            ('user=zq7.user retry zq7.user', '<redacted> retry <redacted>'),
            ('user="Zq7 User" retry Zq7 User', '<redacted> retry <redacted>'),
            ('user=zq7@zq7host retry zq7host', '<redacted> retry <redacted>'),
            ('zq7user@zq7host: Permission denied; retry zq7user and zq7host',
             '<redacted>: Permission denied; retry <redacted> and <redacted>'),
            ('user=alice retry alice', '<redacted> retry alice'),
            ('user=error retry error', '<redacted> retry error'),
            ('user=123 chunk 123', '<redacted> chunk 123'),
            ('user=1.2 version 1.2', '<redacted> version 1.2'),
            # Curly-quoted paths: main's path spans hold (M1) while relative curly paths extend leftward.
            ('lock on \u2018Zq7 Rock \u201980s/a.mp3\u2019', 'lock on \u2018a.mp3\u2019'),
            ('lock on \u2018Zq7 Rock \u201980s Mix/a.mp3\u2019', 'lock on \u2018a.mp3\u2019'),
            ('lock on \u2018Zq7 O\u2019Brien \u201990s/a.mp3\u2019 failed', 'lock on \u2018a.mp3\u2019 failed'),
            ('\u2018O\u2019Brien and \u2018Zq7 Dir/a.mp3\u2019', '\u2018a.mp3\u2019'),
            ('lock on \u201cZq7 Dir/a.mp3\u201d failed', 'lock on \u201ca.mp3\u201d failed'),
            (f'open \u201c{home_zq7}/My Dir/a.mp3\u201d and {home_zq7}/Other/b.mp3',
             'open b.mp3'),
            (f'open \u201c{home_zq7}/My \u201cQ\u201d Dir/a.mp3\u201d', 'open a.mp3\u201d'),
            (f'open \u201c{home_zq7}/My \u201cQ\u201d Dir/a.mp3\u201d and {home_zq7}/Other/b.mp3',
             'open b.mp3'),
            (f'open \u2018{home_zq7}/My \u2018Q\u2019 Dir/a.mp3\u2019', 'open a.mp3\u2019'),
            (f'open \u201c{home_zq7}/My \u201d Dir/a.mp3\u201d', 'open a.mp3\u201d'),
            (f'open \u201c{home_zq7}/My \u201d and /Other/b.mp3\u201d', 'open b.mp3\u201d'),
            (f'open \u201c{home_zq7}/My \u201d Dir/a.mp3', 'open a.mp3'),
            ('\u2018O\u2019Brien and \u2018/srv/Zq7 Dir/a.mp3\u2019', '\u2018a.mp3\u2019'),
            (f'Cannot read \u2018{home_zq7}/Bob\u2019s Mix/Kids\u2019 Songs/a.mp3', 'Cannot read a.mp3'),
            (f"Cannot read \u2018{home_zq7}/Kids\u2019 Songs/Zoe's Dir/a.mp3", 'Cannot read a.mp3'),
            (f"Cannot read \u2018{home_zq7a}/Zq7bs\u2019 w/Zq7c'w/f.mp3 port 22", 'Cannot read f.mp3 port 22'),
            ('open \u2018Zq7s\u2019 Dir/a.mp3\u2019', 'open \u2018a.mp3\u2019'),
            ('open \u2018Zq7s\u2019 Dir/a.mp3', 'open \u2018a.mp3'),
            ('open \u201cZq7 \u201d Dir/a.mp3\u201d', 'open \u201ca.mp3\u201d'),
            ('Can\u2019t open /srv/Zq7 Dir/a.mp3', 'Can\u2019t open a.mp3'),
            ('the \u201980s in /srv/Zq7 Dir/a.mp3', 'the \u201980s in a.mp3'),
            # JSON, Python string escapes, trailing backslashes, and unclosed-escape H2 rows.
            ('{"user":"zq7\\"user"}', '{<redacted>}'),
            ('{"host":"zq7\\"host"}', '{<redacted>}'),
            ('{"user": "zq7\\"x", "host": "atlas"}', '{<redacted>, <redacted>}'),
            ('user="zq7\\"user" host="atlas"', '<redacted> <redacted>'),
            ('host="zq7\\"s host="atlas"', '<redacted>s <redacted>'),
            ('host="zq7\\"s host="atlas" msg="ok"', '<redacted>s <redacted> msg="ok"'),
            ('user="zq7\\\\"x"', '<redacted>x"'),
            ("user='CORP\\'s;host='atlas'", '<redacted>s;<redacted>'),
            ("user='CORP\\'s host='atlas' port 22", '<redacted>s <redacted> port 22'),
            ('user="zq7\\"x, "host": "atlas"', '<redacted>x, <redacted>'),
            ('host:"\\"r"host"=tnr-0', '<redacted>r<redacted>'),
            ('{"user":"zq7\\\\","next":"ok"}', '{<redacted>,"next":"ok"}'),
            ('{"host":"zq7\\\\\\"host","next":"ok"}', '{<redacted>,"next":"ok"}'),
            ('{"user": "zq7\\\\", "host": "atlas"}', '{<redacted>, <redacted>}'),
            ('{"user": "a\\\\\\"b", "host": "atlas"}', '{<redacted>, <redacted>}'),
            ("{'user': 'zq7\\'user', 'next': 'ok'}", "{<redacted>, 'next': 'ok'}"),
            ("{'host': 'zq7\\'host', 'next': 'ok'}", "{<redacted>, 'next': 'ok'}"),
            ("user='O\\'Brien'", '<redacted>'),
            ("user='zq7\\' host='atlas'", '<redacted> <redacted>'),
            ('user="zq7\\" host="atlas"', '<redacted> <redacted>'),
            ("user='zq7\\';host='atlas'", '<redacted>;<redacted>'),
            ('user="zq7\\";host="atlas"', '<redacted>;<redacted>'),
            ("[user='CORP\\'] [host='atlas']", '[<redacted>] [<redacted>]'),
            ('user="CORP\\"; host="atlas"', '<redacted>; <redacted>'),
            ("host='atlas\\'; user='zq7'", '<redacted>; <redacted>'),
            ("user='zq7\\'|host='atlas'", '<redacted>|<redacted>'),
            ("user='zq7\\'&host='atlas'", '<redacted>&<redacted>'),
            ("user='zq7\\':host='atlas'", '<redacted>:<redacted>'),
            ("user='zq7\\'.host='atlas'", '<redacted>.<redacted>'),
            ("user='zq7\\'/host='atlas'", '<redacted>'),
            ("user='zq7\\'host='atlas'", '<redacted><redacted>'),
            ("user='zq7 user\\' host='atlas'", '<redacted> <redacted>'),
            ('user="zq7 user\\" host="atlas"', '<redacted> <redacted>'),
            ('user="abc def\\', '<redacted>'),
            ("user='abc def\\", '<redacted>'),
        ]
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))

    def test_no_new_leak_table_redacts_every_synthetic_secret_shape(self):
        home_zq7 = posixpath.join('/', 'home', 'zq7')
        home_zq7user = posixpath.join('/', 'home', 'zq7user')
        home_zq8 = posixpath.join('/', 'home', 'zq8')
        cases = [
            # SSH user/host auth lines (#3157)
            ('Connection closed by authenticating user zq7user 10.0.7.7 port 22', ['zq7user', '10.0.7.7']),
            ('Connection closed by invalid user zq7user 10.0.7.7 port 22', ['zq7user', '10.0.7.7']),
            ('Connection closed by authenticated user zq7user 10.0.7.7 port 22 [preauth]', ['zq7user', '10.0.7.7']),
            ('Connection reset by invalid user deploy fe80::1%eth0 port 22', ['deploy', 'fe80::1']),
            ('Connection closed by invalid user  10.0.7.7 port 22', ['10.0.7.7']),
            ('Connection closed by user zq7user 10.0.7.7 port 22', ['zq7user', '10.0.7.7']),
            ('Connection closed by authenticating user zq7user [2001:db8::7] port 22', ['zq7user', '2001:db8::7']),
            ('Connection closed by user bob atlas port 22', ['bob', 'atlas']),
            ('Connection closed by invalid user bob', ['bob']),
            ('Connection closed by authenticating user bob in 3s', ['bob']),
            ('Connection closed by invalid user bob in-house', ['bob']),
            ('Connection closed by invalid user admin atlas port 22', ['admin', 'atlas']),
            ('Connection closed by invalid user admin atlas', ['admin', 'atlas']),
            ('Connection closed by invalid user zq7user/x 10.0.7.7 port 22', ['zq7user', '10.0.7.7']),
            # Host / connection / resolution shapes (#3158 & H2)
            ('ssh: connect to host atlas port 22: Connection refused', ['atlas']),
            ('ssh: connect to host tnr-0 port 22: Connection timed out', ['tnr-0']),
            ('ssh: connect to host node2 port 22: No route to host', ['node2']),
            ('ssh: connect to host 10.0.7.7 port 22: Connection refused', ['10.0.7.7']),
            ('ssh: Could not resolve hostname tnr-0: Name or service not known', ['tnr-0']),
            ('ssh: Could not resolve hostname gpubox: Temporary failure', ['gpubox']),
            ('Connection to 7 closed by remote host.', ['7']),
            ('Connection to 42 port 22 timed out', ['42']),
            ('Connecting to 7 failed', ['7']),
            ('Connecting to tnr-0 failed', ['tnr-0']),
            ('Connection to atlas closed.', ['atlas']),
            ('Connection to host atlas closed.', ['atlas']),
            ('connect to host atlas failed', ['atlas']),
            ('connect to host failed port 22', ['failed']),
            ('Connection refused by host atlas', ['atlas']),
            ('Connection closed by 10.0.7.7 port 22', ['10.0.7.7']),
            ('Connection closed by tnr-0 port 22', ['tnr-0']),
            ('Connection closed by atlas port 22', ['atlas']),
            ("Failed to resolve 'atlas' (NameResolutionError)", ['atlas']),
            ("Failed to resolve 'atlas'", ['atlas']),
            ('Failed to resolve "atlas"', ['atlas']),
            ("Failed to resolve 'atlas': Name or service not known", ['atlas']),
            ("Failed to resolve 'gpubox'; retrying gpubox", ['gpubox']),
            ("Failed to resolve 'tnr-0'", ['tnr-0']),
            ("Failed to resolve 'api.example.com' ([Errno -2] Name or service not known)", ['api.example.com']),
            ('Failed to resolve atlas.internal', ['atlas.internal']),
            ('Failed to resolve host atlas', ['atlas']),
            ("HTTPConnectionPool(host='atlas', port=1234): Max retries exceeded", ['atlas']),
            ("HTTPConnectionPool(host='10.0.7.7', port=1234): Failed to resolve 'atlas'", ['10.0.7.7', 'atlas']),
            # Prose and structured user:/host: fields (#3161 & H1)
            ('user=deploy', ['deploy']),
            ('user: deploy', ['deploy']),
            ('Authentication failed for user: deploy', ['deploy']),
            ('Permission denied for user: root', ['root']),
            ('SSH for user: ubuntu failed', ['ubuntu']),
            ('Login for user: ubuntu.', ['ubuntu']),
            ('login rejected by user: alice', ['alice']),
            ('Session opened for the user: alice', ['alice']),
            ('remote host: atlas', ['atlas']),
            ('Cannot reach remote host: atlas', ['atlas']),
            ('Cannot reach remote host: atlas.lan', ['atlas.lan']),
            ('Cannot reach the host: gpubox', ['gpubox']),
            ('Cannot reach the host:gpubox', ['gpubox']),
            ('Cannot reach target host: atlas', ['atlas']),
            ('Connected to the host: atlas', ['atlas']),
            ('Using local user: zq7user', ['zq7user']),
            ('by user: Zq7 Name', ['Zq7']),
            ('for user: deploy@atlas', ['deploy', 'atlas']),
            ('Retrying for host: atlas.', ['atlas']),
            ('each host: atlas, node2', ['atlas']),
            ('no user: root', ['root']),
            ('the host: atlas (10.0.7.7)', ['atlas', '10.0.7.7']),
            ('Cancelled by user: Zq7', ['Zq7']),
            # Escapes and trailing backslashes (H3)
            ("{'user': 'deploy', 'host': 'atlas'}", ['deploy', 'atlas']),
            ('{"user": "deploy", "host": "atlas"}', ['deploy', 'atlas']),
            ('{"user":"zq7\\"user"}', ['zq7', 'user"']),
            ('{"host":"zq7\\"host"}', ['zq7', 'host"']),
            ('{"user":"de\\\\ploy"}', ['de', 'ploy']),
            ('{"user":"a\\u0041b"}', ['a\\u0041b']),
            ('{"user": "zq7\\\\", "host": "atlas"}', ['zq7', 'atlas']),
            ('{"user": "a\\\\\\"b", "host": "atlas"}', ['atlas']),
            ("user='O\\'Brien'", ['Brien', 'O\\']),
            ("user='zq7\\' host='atlas'", ['zq7', 'atlas']),
            ('user="zq7\\" host="atlas"', ['zq7', 'atlas']),
            ('user="abc\\', ['abc']),
            ('user=\u201cdeploy\u201d', ['deploy']),
            ('host=\u2018atlas\u2019', ['atlas']),
            # Repeats, logins, URLs, IPs
            ('user=zq7user retry zq7user', ['zq7user']),
            ("user='zq7 user' then zq7 user", ['zq7 user']),
            ('deploy@atlas failed; retry deploy later', ['atlas']),
            ('zq7user@10.0.7.7: Permission denied (publickey). zq7user', ['zq7user', '10.0.7.7']),
            ('ssh -p 2222 zq7user@tnr-0', ['zq7user', 'tnr-0']),
            ('http://zq7user:pa55w0rd@atlas:1234/v1', ['zq7user', 'pa55w0rd', 'atlas']),
            ('https://user:secret@api.example.com/v1/models', ['secret', 'api.example.com']),
            ('peer 10.0.7.7 dropped', ['10.0.7.7']),
            ('peer [2001:db8::7]:22 dropped', ['2001:db8::7']),
            ('Connection closed by 2001:db8::7 port 22 [preauth]', ['2001:db8::7']),
            # Paths and curly quotes (H4)
            (f'{home_zq7user}/My Books/a b.epub missing', ['zq7user', 'My Books']),
            (r'C:\Users\Zq7 User\Desktop\a.wav missing', ['Zq7 User', 'Desktop']),
            ("lock on 'Zq7 Rock '80s/a.mp3'", ['Zq7 Rock']),
            ('lock on \u2018Zq7 Rock \u201980s/a.mp3\u2019', ['Zq7 Rock']),
            ('lock on \u201cZq7 Rock/a.mp3\u201d', ['Zq7 Rock']),
            (f'open \u201c{home_zq7}/My \u201cQ\u201d Dir/a.mp3\u201d', ['zq7', 'My']),
            (f'open \u2018{home_zq7}/My \u2018Q\u2019 Dir/a.mp3\u2019', ['zq7', 'My']),
            (f'open \u201c{home_zq7}/My \u201d Dir/a.mp3\u201d', ['zq7', 'My']),
            (f'open \u2018{home_zq7}/Rock\u2019n\u2019roll/a.mp3\u2019', ['zq7', 'Rock']),
            (f"open '{home_zq7}/Rock'n'roll/a.mp3'", ['zq7', 'Rock']),
            (f'Could not acquire file lock on {home_zq7}/x y/a.json.lock within 5 seconds.', ['zq7', 'x y']),
            (f'JSON {{"path": "{home_zq7}/a\\"b/c.json"}}', ['zq7']),
            ('JSON {"path": "C:\\\\Users\\\\zq7\\\\c.json"}', ['zq7']),
            ('JSON {"path": "C:\\\\Users\\\\zq7 x\\\\c.json", "user": "zq7u"}', ['zq7', 'zq7u']),
            (f"'{home_zq7}/a.txt' and \u2019{home_zq8}/b.txt\u2019", ['zq7', 'zq8']),
            (f'\u2019{home_zq8}/b.txt', ['zq8']),
            (f'\u201d{home_zq8} x/b.txt\u201d', ['zq8']),
            (f'open \u201c{home_zq7} x/a.mp3', ['zq7']),
            (f'open \u2018{home_zq7} x/a.mp3 and later', ['zq7']),
            # M1: separator inside SSH user value keeps main's path span intact.
            ("Connection closed by invalid user \u2019uZqs0x\\ then Connection closed by user "
             "\u2019nodeZqs1x.lan' [preauth] then \u2019/Zqs2x/f.mp3\u2019 port 22",
             ['uZqs0x', 'nodeZqs1x.lan', 'Zqs2x']),
        ]
        self.assertGreaterEqual(len(cases), 60)
        for line, secrets in cases:
            with self.subTest(line=line):
                cleaned = get_path_free_text(line)
                for secret in secrets:
                    self.assertNotIn(secret, cleaned, f'{secret!r} leaked in {cleaned!r}')

    def test_adversarial_long_lines_stay_linear(self):
        # Measure a linear same-size reference line in the same process so the
        # bound scales with machine load instead of using fixed wall-clock limits.
        reference = 'word ' * 20000
        ref_samples = []
        for _ in range(3):
            started = time.perf_counter()
            get_path_free_text(reference)
            ref_samples.append(time.perf_counter() - started)
        ref_time = sorted(ref_samples)[1]
        cases = [
            ('prose_user', 'for user: ' * 10000),
            ('prose_host', 'the host: a ' * 8333),
            ('prose_cancelled', 'Cancelled by user: timeout ' * 3704),
            ('resolve_unclosed', "Failed to resolve '" + 'a1_' * 33333),
            ('user_bs', 'user="' + '\\"' * 50000),
            ('user_sq', "user='" + "a'b" * 33333),
            ('curly', '\u2018\u2019' * 50000),
            ('curly_possessive', '\u2018a\u2019 ' * 25000),
        ]
        for label, line in cases:
            with self.subTest(case=label):
                started = time.perf_counter()
                get_path_free_text(line)
                elapsed = time.perf_counter() - started
                self.assertLessEqual(
                    elapsed, ref_time * 40,
                    f'{label} took {elapsed:.3f}s vs linear reference {ref_time:.3f}s '
                    f'({elapsed / max(ref_time, 1e-9):.1f}x)',
                )
        # Unclosed hyphenated Failed to resolve must not backtrack quadratically in match(0).
        hyphen_line = "Failed to resolve '" + 'a1-' * 33333
        started = time.perf_counter()
        self.assertIsNone(_LOG_TOKEN.match(hyphen_line, 0))
        elapsed = time.perf_counter() - started
        self.assertLessEqual(
            elapsed, ref_time * 20,
            f'resolve_quote match(0) took {elapsed:.3f}s vs linear reference {ref_time:.3f}s',
        )
        # L1: ssh_user_conn tail must stay linear on a 100 KB failing dotted word.
        dotted_tail = ' zq7 ' + 'a.' * 50000 + "'"
        started = time.perf_counter()
        self.assertIsNone(atofe_redaction_patterns._SSH_CONN_TAIL_RE.match(dotted_tail, 0))
        elapsed = time.perf_counter() - started
        self.assertLessEqual(
            elapsed, ref_time * 20,
            f'ssh_conn_tail_fail took {elapsed:.3f}s vs linear reference {ref_time:.3f}s',
        )


class EditorLogs(unittest.TestCase):
    def setUp(self):
        self.manager = Mock(voice_config_path=PATH)
        self.states = {key: dict(running=False, cancel=False, logs=[]) for key in core.process_state}
        self.jobs = []

        def schedule(*args, **kwargs):
            self.jobs.append(args[-1])
        from contextlib import ExitStack
        stack = ExitStack()
        self.addCleanup(stack.close)
        for name, value in dict(
                project_manager=self.manager, process_state=self.states,
                ensure_audio_generation_claim=lambda: nullcontext('claim'),
                ensure_audio_generation_requests=lambda *args: ([0], {0: {'text': 'Test'}}),
                check_global_gpu_lock=Mock(), load_app_config=Mock(return_value={}),
                register_claimed_background_task=schedule, schedule_claimed_background_task=schedule,
                update_claimed_task_state=Mock(return_value=None), reserve_background_task=Mock(return_value='claim'),
                _reserve_export_task=schedule, _require_export_chunks=Mock(return_value=Mock()),
                get_export_quality_attempt=Mock(return_value=Mock(kwargs={})),
                ensure_export_mastering_context=Mock(return_value={}),
                _assert_export_admission_locked=Mock(), ensure_book_state=lambda *args, **kwargs: nullcontext(), is_source_integrity_admitted=Mock(return_value=True),
                _ensure_editor_integrity_locked=Mock(return_value=({'snapshot': 'current'}, [])),
                _get_readalong_book_token=Mock(return_value='token')).items():
            stack.enter_context(patch_family(get_editor_family(), name, value))

    def start_patch(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_job(self, task):
        self.jobs.pop()()
        state = self.states[task]
        # The page shows the status and the log, so neither names a folder (#3840).
        self.assertNotIn(PRIVATE, str(state))
        self.assertNotIn('tts.invalid', str(state))
        self.assertNotIn('privateEndpoint', str(state))
        return state

    def test_render_workers_keep_the_reason_in_status_without_its_folder(self):
        for endpoint, method in [(editor.generate_chunk_endpoint, 'generate_chunk_audio'),
                                 (editor.generate_batch_endpoint, 'generate_chunks_parallel'),
                                 (editor.generate_batch_fast_endpoint, 'generate_chunks_batch')]:
            worker = getattr(self.manager, method)
            for raised in (False, True):
                with self.subTest(method=method, raised=raised):
                    worker.side_effect = RuntimeError(MESSAGE) if raised else None
                    worker.return_value = ((False, MESSAGE) if method == 'generate_chunk_audio'
                                           else {'completed': [], 'failed': [(0, MESSAGE)]})
                    request = 0 if method == 'generate_chunk_audio' else editor.BatchGenerateRequest(indices=[0])
                    asyncio.run(endpoint(request, None))
                    with self.assertLogs(editor.logger, 'ERROR') if raised else nullcontext() as captured:
                        state = self.run_job('audio')
                    self.assertEqual('failed', state['status'])
                    self.assertEqual(SAFE_MESSAGE, state['error'])
                    if raised:
                        self.assertNotIn(PRIVATE, str(captured.output))
                        self.assertIn('RuntimeError', str(captured.output))
                    else:
                        self.assertIn(get_text_fingerprint(MESSAGE), state['logs'][-1])

    def test_render_logs_distinguish_fixed_reasons_and_private_tts_failures(self):
        fixed = [editor.AUDIO_GENERATION_CANCELLED, GENERATION_INPUTS_CHANGED,
                 'TTS engine not initialized', 'Invalid chunk index', 'Generation returned False']
        cases = [(message, message) for message in fixed]
        for error, category in [(MemoryError(), 'out_of_memory'), (TimeoutError(), 'timeout'),
                                (FileNotFoundError(), 'missing_asset'), (tts.GeneratedAudioError(), 'invalid_audio'),
                                (tts.UnsupportedVoiceBackendError(), 'unsupported_backend')]:
            _, action = tts.get_tts_failure_classification(error)
            message = tts.TTSFailure(category, SENTENCE + ' ' + MESSAGE, action).get_message()
            cases.append((message, category + ' ' + get_text_fingerprint(message)))
        for message in (SENTENCE, 'Invalid chunk index ' + SENTENCE):
            cases.append((message, get_text_fingerprint(message)))
        for endpoint, method in [(editor.generate_chunk_endpoint, 'generate_chunk_audio'),
                                 (editor.generate_batch_endpoint, 'generate_chunks_parallel'),
                                 (editor.generate_batch_fast_endpoint, 'generate_chunks_batch')]:
            single = method == 'generate_chunk_audio'
            for message, expected in cases:
                with self.subTest(method=method, reason=expected):
                    getattr(self.manager, method).return_value = ((False, message) if single else
                        {'completed': [], 'failed': [(0, message)]})
                    request = 0 if single else editor.BatchGenerateRequest(indices=[0])
                    asyncio.run(endpoint(request, None))
                    state = self.run_job('audio')
                    cancelled = single and message == editor.AUDIO_GENERATION_CANCELLED
                    self.assertEqual('cancelled' if cancelled else 'failed', state['status'])
                    # The advice stays as written, also "voice/model asset".
                    self.assertEqual(None if cancelled else message.replace(MESSAGE, SAFE_MESSAGE), state['error'])
                    self.assertIn('failed: ' + expected, state['logs'][-1])
                    self.assertNotIn(SENTENCE, str(state['logs']))

    def test_every_fixed_tts_failure_in_tts_py_logs_a_category_or_its_text(self):
        import ast
        tree = ast.parse((Path(tts.__file__)).read_text(encoding='utf-8'))
        actions, details = {}, set()
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'apply_tts_failure'):
                continue
            literal = [arg.value if isinstance(arg, ast.Constant) else None for arg in node.args]
            if literal and isinstance(literal[0], str):
                details.add(literal[0])
            if len(literal) == 3 and literal[2] is not None:
                actions[literal[2]] = literal[1]
        self.assertGreaterEqual(len(actions), 7)
        for action, category in actions.items():
            with self.subTest(action=action):
                message = tts.TTSFailure(category, f"No voice configuration for '{SENTENCE}'.", action).get_message()
                self.assertEqual(category + ' ' + editor.get_log_safe_value(message, allow_label=False),
                                 editor._get_render_log_reason(message))
        for detail in details:
            with self.subTest(detail=detail):
                self.assertEqual(detail, editor._get_render_log_reason(detail))
        self.assertGreaterEqual(len(details), 4)
        message = 'TTS returned no audio. Check the TTS logs and voice settings before retrying.'
        self.assertIn('"Check the TTS logs and voice settings before retrying."', Path(tts.__file__).read_text(encoding='utf-8'))
        self.assertEqual(message, editor._get_render_log_reason(message))
        for message in ('Batch returned no waveform for this chunk', 'Row voice generation failed',
                        'Design voice generation failed', 'Internal synthesis window generation failed'):
            self.assertIn(message, Path(tts.__file__).read_text(encoding='utf-8'))
            self.assertEqual(message, editor._get_render_log_reason(message))
        bare = f"No voice configuration for '{SENTENCE}'."
        self.assertEqual(editor.get_log_safe_value(bare, allow_label=False), editor._get_render_log_reason(bare))
        self.assertNotIn(SENTENCE, editor._get_render_log_reason(bare))

    def test_the_console_gives_the_same_render_reason_as_the_task_log(self):
        """The Editor still has its own copy of these tables. They must not drift apart (#2969)."""
        self.assertEqual(editor._RENDER_ACTIONS, render_failure_reason.RENDER_ACTIONS)
        self.assertEqual(editor._FIXED_RENDER_REASONS,
                         render_failure_reason.FIXED_RENDER_REASONS | {GENERATION_INPUTS_CHANGED})
        for message in (*editor._FIXED_RENDER_REASONS, SENTENCE, 'Invalid chunk index ' + SENTENCE, '', None,
                        *editor._RENDER_ACTIONS, *(SENTENCE + ' ' + action for action in editor._RENDER_ACTIONS)):
            with self.subTest(message=message):
                self.assertEqual(editor._get_render_log_reason(message),
                                 render_failure_reason.get_render_failure_reason(message))

    def test_restore_refusal_has_frame_evidence_without_a_traceback(self):
        with patch('take_restoration.capture_restore_target'), \
             patch('take_restoration.restore_editor_take', side_effect=PermissionError(13, 'denied', PATH)), \
             self.assertLogs(editor.logger, 'ERROR') as captured:
            asyncio.run(editor.restore_take_snapshot(0, Mock(), None))
            state = self.run_job('audio')
        self.assertEqual('PermissionError (denied)', state['error'])
        self.assertEqual('Restoration refused: PermissionError (denied)', state['logs'][-1])
        self.assertIn('PermissionError', str(captured.output))
        self.assertIn('editor.py', str(captured.output))
        self.assertNotIn('Traceback (most recent', str(captured.output))
        self.assertNotIn(PRIVATE, str(captured.output))

    def test_export_workers_keep_progress_and_terminal_results(self):
        for key, method, endpoint, args in [
                ('audio', 'merge_audio', editor.merge_audio_endpoint, [None]),
                ('audacity_export', 'export_audacity', editor.export_audacity_endpoint, [None]),
                ('m4b_export', 'merge_m4b', editor.merge_m4b_endpoint, [editor.M4bExportRequest(), None]),
                ('chapter_export', 'export_chapters', editor.export_chapters, [editor.ChapterExportRequest(), None]),
                ('readalong_sidecar', 'build_sidecar_export', editor._start_readalong_sidecar, [None, None])]:
            for raised in (True, False):
                with self.subTest(method=method, raised=raised), patch.object(readalong_export, 'build_sidecar_export') as sidecar:
                    def fail(*args, **kwargs):
                        progress = args[2] if args else kwargs['progress_callback']
                        progress('Reading ' + PATH)
                        if key == 'chapter_export':
                            progress('Writing chapter 3 (1/12)')
                        if raised:
                            raise PermissionError(13, 'denied', PATH)
                        return False, MESSAGE
                    if key == 'readalong_sidecar':
                        sidecar.side_effect = fail
                        endpoint(*args)
                    else:
                        getattr(self.manager, method).side_effect = fail
                        asyncio.run(endpoint(*args))
                    state = self.run_job(key)
                    self.assertIn('Reading voice.pt', state['logs'])
                    if key == 'chapter_export':
                        self.assertIn('Writing chapter 3 (1/12)', state['logs'])
                    reason = 'PermissionError (denied)' if raised else SAFE_MESSAGE
                    self.assertEqual(reason, state['error'] if key == 'audio' else state['result']['message'])
                    self.assertTrue(state['logs'][-1].endswith(': ' + reason), state['logs'][-1])

    def test_epub_progress_is_safe_in_live_and_saved_logs(self):
        def build(manager, cancel, progress, **kwargs):
            progress('Reading ' + PATH)
            return False, MESSAGE

        with tempfile.TemporaryDirectory() as tmp, patch_family(get_editor_family(), 'DATA_DIR', tmp), \
             patch.object(core, 'API_LOG_DIR', tmp), patch.object(core, 'is_task_running', return_value=False), \
             patch.object(readalong_export, 'build_epub_export', side_effect=build):
            editor._start_readaloud_epub(None, None)
            state = self.run_job('readaloud_epub')
            self.assertIn('Reading voice.pt', state['logs'])
            self.assertEqual(SAFE_MESSAGE, state['result']['message'])
            saved = Path(tmp, 'readaloud_epub-latest.log').read_text(encoding='utf-8')
            self.assertIn('Reading voice.pt', saved)
            self.assertNotIn(PRIVATE, saved)
            self.assertNotIn('tts.invalid', saved)

    def get_worker_refusal(self, task, error):
        """-> the HTTP error of this route and its last log line, after its worker raised `error`."""
        async def run(task, callback, **kwargs):
            return callback()
        endpoint, worker = {
            'word_timing': (editor.create_chunk_word_timing, 'editor_word_timing.publish_word_timing'),
            'speech_verification': (editor.recheck_chunk_speech, 'editor_speech_verification.recheck_editor_speech'),
        }[task]
        runtime = dict(available=True, binary='test', model='test')
        with patch.object(editor, 'run_claimed_task_worker', run), patch.object(editor, '_validate_voicelab_path'), \
             patch('whisper_cpp_runtime.get_whisper_cpp_runtime', return_value=runtime), \
             patch('speech_verification_runtime.get_verification_runtime'), \
             patch(worker, side_effect=error), self.assertRaises(editor.HTTPException) as caught:
            asyncio.run(endpoint(0, Mock()))
        return caught.exception, self.states[task]['logs'][-1]

    def test_word_timing_and_speech_keep_the_http_detail(self):
        """The answer is the text of the log: no folder in it, and a refusal word for word (#3887)."""
        for task, prefix in [('word_timing', 'Timing failed: '), ('speech_verification', 'Speech check failed: ')]:
            for error, detail in [
                    (PermissionError(13, 'denied', PATH), 'PermissionError (denied)'),
                    (PermissionError(13, 'denied', WINDOWS_PATH), 'PermissionError (denied)'),
                    (FileNotFoundError(2, 'missing', PATH, None, WINDOWS_PATH), 'FileNotFoundError (missing)'),
                    (OSError(f'Cannot preserve {PATH}'), 'Cannot preserve voice.pt'),
                    (TimeoutError(f'Could not acquire lock for {WINDOWS_PATH} within 5s'),
                     'Could not acquire lock for voice.pt within 5s'),
                    (ValueError(MESSAGE), SAFE_MESSAGE),
                    (ValueError(f"Error opening '{WINDOWS_PATH}': System error."),
                     "Error opening 'voice.pt': System error."),
                    (ValueError(TAKE_CHANGED), TAKE_CHANGED)]:
                with self.subTest(task=task, error=error):
                    failure, log = self.get_worker_refusal(task, error)
                    self.assertEqual(409, failure.status_code)
                    self.assertEqual(detail, failure.detail)
                    self.assertEqual(prefix + detail, log)
                    self.assertIs(error, failure.__cause__)
                    self.assertNotIn(PRIVATE, str(self.states[task]['logs']))

    @given(folder=st.text(st.characters(exclude_categories=('Cs',)), min_size=1, max_size=40),
           separator=st.sampled_from('/\\'))
    @example(folder=f'{PRIVATE} Books', separator='/')
    @example(folder=f'{PRIVATE} Books', separator='\\')
    def test_no_folder_name_changes_the_word_timing_or_speech_answer(self, folder, separator):
        error = PermissionError(13, 'denied', separator.join(('', 'srv', folder, 'voice.pt')))
        for task in ('word_timing', 'speech_verification'):
            failure, _log = self.get_worker_refusal(task, error)
            self.assertEqual('PermissionError (denied)', failure.detail)

    def test_word_timing_audio_answer_names_no_folder(self):
        for error, detail in [(ValueError(MESSAGE), SAFE_MESSAGE), (ValueError(TAKE_CHANGED), TAKE_CHANGED)]:
            with self.subTest(error=error), patch('editor_word_timing.open_verified_word_audio', side_effect=error), \
                 self.assertRaises(editor.HTTPException) as caught:
                editor.get_word_timing_audio(0, 'token', 'uid', 'digest')
            self.assertEqual((409, detail), (caught.exception.status_code, caught.exception.detail))

    def test_drift_failure(self):
        with patch.object(editor, '_load_voicelab_config', return_value={}), patch_family(get_editor_family(), 'safe_load_json'), \
             patch.object(editor.voice_drift, 'get_speaker_model_python'), \
             patch.object(editor.voice_drift, 'check_voice_drift', return_value={'error': MESSAGE}):
            asyncio.run(editor.drift_check_endpoint(editor.DriftCheckRequest(), None))
            self.assertIn('NOT MEASURED: Cannot open voice.pt at <redacted>', self.run_job('drift_check')['logs'])

    def test_drift_flag_keeps_score_and_reference_name(self):
        report = {'error': None, 'results': [dict(index=7, flagged=True, score=0.3, reference=PATH)]}
        with patch.object(editor, '_load_voicelab_config', return_value={}), patch_family(get_editor_family(), 'safe_load_json'), \
             patch.object(editor.voice_drift, 'get_speaker_model_python'), \
             patch.object(editor.voice_drift, 'check_voice_drift', return_value=report), \
             patch.object(editor.voice_drift, 'apply_drift_results', return_value=1):
            asyncio.run(editor.drift_check_endpoint(editor.DriftCheckRequest(), None))
            self.assertIn('  Chunk 7 drifted: 0.3 vs voice.pt', self.run_job('drift_check')['logs'])

    def test_outlier_worker_does_not_log_private_paths(self):
        from chunk_outlier_check import OutlierCheckCancelled, OutlierCheckError
        for error in (OutlierCheckCancelled(MESSAGE), OutlierCheckError(MESSAGE), OSError(MESSAGE)):
            with self.subTest(error=error), patch_family(get_editor_family(), 'is_task_running', return_value=False), \
                 patch('chunk_outlier_check.get_outlier_snapshot', return_value={'chunks': []}), \
                 patch('chunk_outlier_check.check_chunk_outliers', side_effect=error), \
                 self.assertLogs(editor.logger, 'ERROR') if isinstance(error, OSError) else nullcontext() as captured:
                asyncio.run(editor.outlier_check_endpoint(Mock(), None))
                state = self.run_job('outlier_check')
                if isinstance(error, OutlierCheckCancelled):
                    self.assertEqual('cancelled', state['status'])
                    self.assertIsNone(state['error'])
                    self.assertIn('Cannot open voice.pt at <redacted>', state['logs'])
                else:
                    self.assertEqual('failed', state['status'])
                    self.assertEqual(state['logs'][-1], state['error'])
                if captured:
                    self.assertNotIn(PRIVATE, str(captured.output))

    def test_report_failure(self):
        with patch_family(get_editor_family(), '_get_report_path'), patch_family(get_editor_family(), 'get_review_report_info',
                return_value={'incomplete': False, 'content': ''}), patch_family(get_editor_family(), '_llm_summarize_report',
                side_effect=RuntimeError(MESSAGE)):
            asyncio.run(editor.explain_report('report.md', None))
            self.assertEqual(SAFE_MESSAGE, self.run_job('report_explanation')['error'])


class RouteRedactionTests(unittest.TestCase):
    def test_word_timing_answer_for_a_missing_model_names_no_folder(self):
        """A real file error over HTTP: the model file went away after the runtime check (#3887)."""
        rows = [{'id': 0, 'uid': 'line-0', 'speaker': 'A', 'text': 'Synthetic sentence.', 'status': 'done',
                 'audio_path': 'voicelines/line.wav', 'audio_revision': 'take1'}]
        with editor_http_fixture(rows) as (root, _manager, states, client):
            (root / 'voicelines').mkdir(exist_ok=True)
            for name in ('voicelines/line.wav', 'binary'):
                (root / name).write_bytes(b'fixture')
            runtime = dict(available=True, binary=str(root / 'binary'), model=str(root / 'model.bin'))
            body = {'expected_book_token': editor.get_snapshot_digest(editor.get_editor_book_identity(str(root))),
                    'expected_uid': 'line-0', 'expected_audio_revision': 'take1'}
            with patch('whisper_cpp_runtime.get_whisper_cpp_runtime', return_value=runtime):
                response = client.post('/api/chunks/0/word_timing', json=body)
            self.assertEqual(409, response.status_code, response.text)
            detail = response.json()['detail']
            self.assertTrue(detail.startswith('FileNotFoundError ('), detail)
            self.assertNotIn(root.name, response.text)
            self.assertEqual('Timing failed: ' + detail, states['word_timing']['logs'][-1])

    def test_remote_optimize_502_reports_category_and_keeps_bounded_diagnostic(self):
        ssh_alias = 'zq7-ssh-alias'
        ssh_stderr = (f'ssh: connect to host zq7host.invalid port 22: Permission denied '
                      f'on {ssh_alias} and {ssh_alias.upper()} in /srv/Zq7 Dir/lms')
        timeout_stderr = f"SSH to '{ssh_alias}' failed: timed out; retry {ssh_alias}"
        oversized_tail = 'TAIL_BEYOND_BOUND_MARKER'
        oversized_stderr = (
            'Permission denied in /srv/' + ('d/' * 1800) + 'a.mp3 '
            + ('retry ' * 85) + oversized_tail
        )
        cases = [
            (settings._SettingsFailure(ssh_stderr, 'ssh_exit_255'), 'ssh_exit_255', 255, 'Permission denied'),
            (settings._SettingsFailure(ssh_stderr, 'ssh_exit_-15'), 'ssh_exit_-15', -15, 'Permission denied'),
            (settings._SettingsFailure(ssh_stderr, 'remote_server_start_failed'),
             'remote_server_start_failed', None, 'Permission denied'),
            (settings._SettingsFailure(timeout_stderr, 'ssh_error:TimeoutExpired'),
             'ssh_error:TimeoutExpired', None, 'timed out'),
            (settings._SettingsFailure(oversized_stderr, 'ssh_exit_1'), 'ssh_exit_1', 1, 'Permission denied'),
            (ssh_stderr, 'reload_failed', None, 'Permission denied'),
        ]
        cfg = {
            'llm_mode': 'remote',
            'llm_remote_ssh': ssh_alias,
            'llm_remote': {'base_url': 'https://zq7host.invalid/v1', 'model_name': 'fixture-model'},
        }
        ownership = {'management_verified': True, 'management_port': 1234, 'loaded': True, 'optimized': False}
        saved_categories = {}
        for failure_value, expected_category, expected_exit_code, expected_excerpt in cases:
            with self.subTest(category=expected_category), tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                root = Path(tmp, 'Zq7Root')
                log_dir = root / 'logs' / 'api'
                log_dir.mkdir(parents=True)
                state = {'lmstudio_optimize': {'running': False, 'cancel': False, 'logs': []}}
                stack.enter_context(patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}))
                stack.enter_context(patch.object(core, 'API_LOG_DIR', str(log_dir)))
                stack.enter_context(patch.object(julie_llm_diagnostics, 'API_LOG_DIR', str(log_dir)))
                stack.enter_context(patch_family((system, julie_config_secrets, julie_config_validation, julie_gpu_stats), 'load_app_config', return_value=cfg))
                stack.enter_context(patch_family((system, julie_config_secrets), 'get_active_llm_config', return_value=cfg['llm_remote']))
                stack.enter_context(patch.object(system, 'get_current_status', return_value=ownership))
                stack.enter_context(patch.object(system, 'is_remote_llm', return_value=True))
                stack.enter_context(patch.object(system, 'apply_remote_lmstudio_settings',
                                                 return_value=(False, failure_value)))
                stack.enter_context(patch.object(system, 'reserve_background_task', return_value='claim-1'))
                stack.enter_context(patch.object(system, 'release_gpu_task_claim'))
                stack.enter_context(patch.object(system, '_run_owned_background_task',
                                                 side_effect=lambda _task, _claim, fn: fn()))
                stack.enter_context(patch.dict(core.process_state, state))
                api = FastAPI()
                api.include_router(system.router)
                client = stack.enter_context(TestClient(api))
                response = client.post('/api/lmstudio/optimize', json={'enable': True})

                self.assertEqual(502, response.status_code, response.text)
                detail = response.json()['detail']
                self.assertIn(expected_category, detail)
                self.assertIn('See the lmstudio_optimize log.', detail)
                for secret in ('zq7host.invalid', 'Permission denied', 'timed out', 'Zq7',
                               ssh_alias, ssh_alias.upper(), 'llm_optimize-latest.log',
                               'lmstudio_optimize-latest.log'):
                    self.assertNotIn(secret, detail)

                saved_mirror = log_dir / 'llm_optimize-latest.log'
                saved_central = review_startup.get_failure_log_path()
                self.assertTrue(saved_mirror.is_file())
                self.assertTrue(saved_central.is_file())
                expected_hash = hashlib.sha256(os.fsencode(ssh_alias)).hexdigest()[:16]
                for diag_file in (saved_mirror, saved_central):
                    text = diag_file.read_text(encoding='utf-8')
                    for secret in ('zq7host.invalid', 'Permission denied', 'timed out', 'Zq7',
                                   ssh_alias, ssh_alias.upper()):
                        self.assertNotIn(secret, text)
                    records = [json.loads(line) for line in text.splitlines() if line.strip()]
                    matching = [r for r in records if r.get('stage') == 'llm_optimize_failed']
                    self.assertEqual(1, len(matching))
                    self.assertEqual('llm', matching[0]['task'])
                    self.assertEqual('reload', matching[0]['operation'])
                    self.assertEqual(expected_category, matching[0].get('category'))
                    self.assertEqual(expected_hash, matching[0]['resource_id'])
                    if expected_exit_code is not None:
                        self.assertEqual(expected_exit_code, matching[0].get('exit_code'))
                    else:
                        self.assertNotIn('exit_code', matching[0])
                    saved_categories[expected_category] = matching[0]['category']

                # Redacted SSH stderr is kept locally via core._init_task_log / core._task_log_path.
                task_log = Path(core._task_log_path('lmstudio_optimize'))
                self.assertEqual(log_dir / 'lmstudio_optimize-latest.log', task_log)
                self.assertTrue(task_log.is_file())
                task_text = task_log.read_text(encoding='utf-8')
                self.assertIn('# lmstudio_optimize log \u2014 ', task_text)
                self.assertIn(f'# lmstudio_optimize failure ({expected_category})', task_text)
                self.assertIn(expected_excerpt, task_text)
                if expected_category == 'ssh_exit_1':
                    self.assertNotIn(oversized_tail, task_text)
                    self.assertLessEqual(len(task_text), julie_llm_diagnostics._OPTIMIZE_STDERR_MAX_CHARS + 256)
                elif expected_excerpt == 'Permission denied':
                    self.assertIn('lms', task_text)
                for secret in ('zq7host.invalid', 'Zq7', '/srv/', ssh_alias, ssh_alias.upper()):
                    self.assertNotIn(secret, task_text)

        self.assertNotEqual(saved_categories['remote_server_start_failed'],
                            saved_categories['ssh_error:TimeoutExpired'])
        # Shared category helper (Rule 15): public reader used by both modules; unsafe categories rejected.
        self.assertEqual('ssh_exit_255',
                         settings.get_settings_failure_category(settings._SettingsFailure('err', 'ssh_exit_255')))
        self.assertEqual('reload_failed', settings.get_settings_failure_category('plain error'))
        self.assertFalse(hasattr(system, '_SettingsFailure'))
        with tempfile.TemporaryDirectory() as tmp:
            trace = review_startup.ReviewStartupTrace(Path(tmp, 'diag.log'))
            trace.event('llm_optimize_failed', failure=True, task='llm', operation='reload',
                        category='unsafe /srv/Zq7 value')
            record = json.loads(Path(tmp, 'diag.log').read_text(encoding='utf-8').strip())
            self.assertNotIn('category', record)

    def test_local_optimize_failure_redacts_response_and_logs_excerpt(self):
        cases = (
            (settings._SettingsFailure('lms failed at /srv/Zq7/model.gguf on zq7host.invalid: Permission denied',
                                       'lms_load_exit_1'),
             'lms_load_exit_1', 1, 'Permission denied'),
            (settings._SettingsFailure('lms CLI not found on PATH', 'lms_missing'),
             'lms_missing', None, 'lms CLI not found'),
            ('plain error at /srv/Zq7/model.gguf on zq7host.invalid',
             'reload_failed', None, 'plain error'),
        )
        cfg = {
            'llm_mode': 'local',
            'llm_local': {'base_url': 'http://127.0.0.1:1234/v1', 'model_name': 'fixture-model'},
        }
        ownership = {'management_verified': True, 'management_port': 1234, 'loaded': True, 'optimized': False}
        for failure_value, expected_category, expected_exit_code, expected_excerpt in cases:
            with self.subTest(category=expected_category), tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                root = Path(tmp, 'Zq7Root')
                log_dir = root / 'logs' / 'api'
                log_dir.mkdir(parents=True)
                state = {'lmstudio_optimize': {'running': False, 'cancel': False, 'logs': []}}
                stack.enter_context(patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}))
                stack.enter_context(patch.object(core, 'API_LOG_DIR', str(log_dir)))
                stack.enter_context(patch.object(julie_llm_diagnostics, 'API_LOG_DIR', str(log_dir)))
                stack.enter_context(patch_family((system, julie_config_secrets, julie_config_validation, julie_gpu_stats), 'load_app_config', return_value=cfg))
                stack.enter_context(patch_family((system, julie_config_secrets), 'get_active_llm_config', return_value=cfg['llm_local']))
                stack.enter_context(patch.object(system, 'get_current_status', return_value=ownership))
                stack.enter_context(patch.object(system, 'is_remote_llm', return_value=False))
                stack.enter_context(patch.object(system, 'apply_lmstudio_settings',
                                                 return_value=(False, failure_value)))
                stack.enter_context(patch.object(system, 'reserve_background_task', return_value='claim-1'))
                stack.enter_context(patch.object(system, 'release_gpu_task_claim'))
                stack.enter_context(patch.object(system, '_run_owned_background_task',
                                                 side_effect=lambda _task, _claim, fn: fn()))
                stack.enter_context(patch.dict(core.process_state, state))
                api = FastAPI()
                api.add_exception_handler(core.AppError, core.handle_app_error)
                api.include_router(system.router)
                client = stack.enter_context(TestClient(api))
                response = client.post('/api/lmstudio/optimize', json={'enable': True})

                self.assertEqual(502, response.status_code, response.text)
                body = response.json()
                self.assertEqual('error.llm.local_optimize_failed', body['message_key'])
                self.assertEqual({'category': expected_category}, body['message_values'])
                detail = body['detail']
                self.assertEqual(
                    f'Could not apply local LM Studio settings ({expected_category}). See the lmstudio_optimize log.',
                    detail)
                for secret in ('zq7host.invalid', 'Permission denied', 'Zq7', '/srv/', 'model.gguf',
                               'llm_optimize-latest.log', 'lmstudio_optimize-latest.log'):
                    self.assertNotIn(secret, detail)

                saved_mirror = log_dir / 'llm_optimize-latest.log'
                self.assertTrue(saved_mirror.is_file())
                records = [json.loads(line) for line in saved_mirror.read_text(encoding='utf-8').splitlines() if line.strip()]
                matching = [r for r in records if r.get('stage') == 'llm_optimize_failed']
                self.assertEqual(1, len(matching))
                self.assertEqual('llm', matching[0]['task'])
                self.assertEqual('reload', matching[0]['operation'])
                expected_local_hash = hashlib.sha256(os.fsencode('local')).hexdigest()[:16]
                self.assertEqual(expected_local_hash, matching[0]['resource_id'])
                self.assertEqual(expected_category, matching[0].get('category'))
                if expected_exit_code is not None:
                    self.assertEqual(expected_exit_code, matching[0].get('exit_code'))
                else:
                    self.assertNotIn('exit_code', matching[0])

                task_log = Path(core._task_log_path('lmstudio_optimize'))
                self.assertTrue(task_log.is_file())
                task_text = task_log.read_text(encoding='utf-8')
                self.assertIn(f'# lmstudio_optimize failure ({expected_category})', task_text)
                self.assertIn(expected_excerpt, task_text)
                for secret in ('Zq7', '/srv/'):
                    self.assertNotIn(secret, task_text)

    def test_preparer_batch_logs_only_file_names_and_keeps_disk_lookup(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            uploads = root / 'uploads'
            outputs = root / 'outputs'
            uploads.mkdir()
            outputs.mkdir()
            present_audio = uploads / preparer.secure_filename('Zq7 Dir/b.wav')
            present_audio.write_bytes(b'audio fixture')
            state = {'batch_preparer': {'running': False, 'cancel': False, 'logs': []}}
            looked_up = []

            def fake_stream(command, cwd, proc_state, **kwargs):
                audio_arg = Path(command[command.index('--audio') + 1])
                looked_up.append(audio_arg)
                return (0 if len(looked_up) == 1 else 2), []

            for name, value in (('UPLOADS_DIR', str(uploads)),
                                ('PREPARER_OUTPUT_DIR', str(outputs)),
                                ('process_state', state)):
                stack.enter_context(patch.object(preparer, name, value))
            stack.enter_context(patch.object(preparer, '_resolve_preparer_interpreter', return_value=sys.executable))
            stack.enter_context(patch.object(preparer, '_revalidate_voicelab_paths', return_value=None))
            stack.enter_context(patch.object(preparer, 'check_disk_space', return_value=(True, 50)))
            stack.enter_context(patch.object(preparer, 'check_global_gpu_lock'))
            stack.enter_context(patch.object(preparer, 'reserve_background_task', return_value='claim-1'))
            stack.enter_context(patch.object(preparer, 'release_gpu_task_claim'))
            stack.enter_context(patch.object(preparer, '_stream_subprocess_to_logs', side_effect=fake_stream))
            stack.enter_context(patch.object(preparer, '_run_claimed_background_task',
                                             side_effect=lambda _name, run: run()))
            stack.enter_context(patch.object(preparer, 'register_claimed_background_task',
                                             side_effect=lambda _bg, _name, _claim, fn, *args: fn(*args)))
            api = FastAPI()
            api.include_router(preparer.router)
            client = stack.enter_context(TestClient(api))
            payload = {
                'tasks': [
                    {'audio_filename': 'Zq7 Dir/a.wav', 'output_filename': 'out_a.zip'},
                    {'audio_filename': 'Zq7 Dir/b.wav', 'output_filename': 'out_b.zip'},
                    {'audio_filename': 'Zq7 Dir/b.wav', 'output_filename': 'out_c.zip'},
                    {'audio_filename': 'Zq7 Dir/b.wav', 'output_filename': ''},
                    {'audio_filename': 'Zq7 Dir/b.wav', 'output_filename': '..'},
                    {'audio_filename': 'Zq7 Dir/b.wav', 'output_filename': 'Zq7 Out/dataset.zip'},
                ],
                'model': 'model.gguf',
                'lang': 'English',
                'min_confidence': 0.85,
                'min_snr': 25,
            }
            base_out = preparer.secure_filename('Zq7 Out/dataset.zip')
            stem, ext = os.path.splitext(base_out)
            for name in [base_out, *(f'{stem}_{n}{ext}' for n in range(1, 1002))]:
                (outputs / name).touch()
            response = client.post('/api/preparer/batch/start', json=payload)

            self.assertEqual(200, response.status_code, response.text)
            logs = '\n'.join(state['batch_preparer']['logs'])
            tasks = state['batch_preparer']['tasks']
            self.assertEqual(['a.wav', 'b.wav', 'b.wav', 'b.wav', 'b.wav', 'b.wav'], [t['audio'] for t in tasks])
            self.assertEqual(['failed', 'done', 'failed', 'failed', 'failed', 'failed'], [t['status'] for t in tasks])
            self.assertIn('Skipping — audio not found: a.wav', logs)
            self.assertIn('--- [2/6] b.wav ---', logs)
            self.assertIn('[2] Done: b.wav', logs)
            self.assertIn('[3] Failed (exit 2): b.wav', logs)
            self.assertIn('[4] Skipping — invalid output filename: (empty)', logs)
            self.assertIn('[5] Skipping — invalid output filename: ..', logs)
            self.assertIn('[6] Skipping — too many filename collisions for: dataset.zip', logs)
            self.assertNotIn('Zq7 Dir', logs)
            self.assertNotIn('Zq7 Out', logs)
            self.assertEqual([present_audio, present_audio], looked_up)
