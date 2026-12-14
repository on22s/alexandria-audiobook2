"""Capture synthetic launch, worker and Editor failures without a model."""
import asyncio
import hashlib
import io
import json
import os
import socket
import sys
from contextlib import ExitStack, nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import requests
from urllib3.connection import HTTPConnection
from urllib3.connectionpool import HTTPConnectionPool
from urllib3.exceptions import ConnectTimeoutError, MaxRetryError, NameResolutionError, NewConnectionError

import core
import lmstudio_settings as settings
import readalong_export
import review_startup
import speaker_identity
import tts
from project import GENERATION_INPUTS_CHANGED
from review_startup import _LOG_TOKEN, get_path_free_text, get_path_free_traceback, get_safe_error
from routers import editor, preparer, system
from tests import test_private_task_logs
from validation_reporting import get_text_fingerprint


PRIVATE = "PrivateShelf"
PATH = f"/srv/{PRIVATE} Books/voice.pt"
URL = "https://tts.invalid:7860/privateEndpoint"
MESSAGE = f"Cannot open {PATH} at {URL}"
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
                 patch.object(settings, 'find_lms_binary', return_value=binary), \
                 patch.object(settings, 'get_lmstudio_status', return_value=status), \
                 patch.object(settings, 'get_safe_local_settings', return_value=settings.DEFAULT_SETTINGS), \
                 patch.object(settings, 'ensure_remote_server_running', return_value=(result is not None, MESSAGE)), \
                 patch.object(settings, '_ssh_run', side_effect=[result]), \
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
            ('Connection reset by authenticating user zq7user 10.0.7.7 port 22 in /srv/Zq7 Dir/a.mp3',
             'Connection reset by authenticating user <redacted> <redacted> port 22 in a.mp3'),
            ('Connection closed by authenticating user zq7user 10.0.7.7 port 22; retry zq7user at 10.0.7.7',
             'Connection closed by authenticating user <redacted> <redacted> port 22; retry <redacted> at <redacted>'),
            ('Connection closed by invalid user zq7user in /srv/Zq7 Dir/a.mp3',
             'Connection closed by invalid user <redacted> in a.mp3'),
            ('Connection closed by invalid user  10.0.7.7 port 22',
             'Connection closed by invalid user  <redacted> port 22'),
            # Controls: prose "by user" stays readable while bare SSH hosts still redact.
            ('Connection closed by user', 'Connection closed by user'),
            ('Connection closed by user during handshake', 'Connection closed by user during handshake'),
            ('Connection closed by user: timeout', 'Connection closed by user: timeout'),
            ('Connection closed by 10.0.7.7 port 22', 'Connection closed by <redacted> port 22'),
            ('Connection reset by remote host 10.0.7.7 port 22', 'Connection reset by remote host <redacted> port 22'),
        ]
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))

    def test_counts_host_failure_words_and_quoted_speakers_stay_readable(self):
        cases = [
            ('Connecting to 2 workers failed', 'Connecting to 2 workers failed'),
            ('Failed to resolve 3 conflicts', 'Failed to resolve 3 conflicts'),
            ('Connection to host failed; host may be down', 'Connection to host failed; host may be down'),
            ('Connecting to host failed', 'Connecting to host failed'),
            ('Connection to host closed', 'Connection to host closed'),
            ('Connection to host timed out', 'Connection to host timed out'),
            ('connect to host failed; host may be down', 'connect to host failed; host may be down'),
            ("Failed to resolve 'Alice' in chunk 2; Alice kept",
             "Failed to resolve 'Alice' in chunk 2; Alice kept"),
            ('Failed to resolve "Alice" in chunk 2; Alice kept',
             'Failed to resolve "Alice" in chunk 2; Alice kept'),
            # Controls: explicit hosts, numeric aliases and real resolution failures still redact.
            ('connect to host atlas port 22', 'connect to host <redacted> port 22'),
            ('connect to host failed port 22', 'connect to host <redacted> port 22'),
            ('Connection to host atlas failed', 'Connection to host <redacted> failed'),
            ('Connection to host 123 failed', 'Connection to host <redacted> failed'),
            ('Connecting to 123 failed', 'Connecting to <redacted> failed'),
            ('Connecting to 123 port 22', 'Connecting to <redacted> port 22'),
            ('Connecting to tnr-0 failed', 'Connecting to <redacted> failed'),
            ('Connecting to node2 failed', 'Connecting to <redacted> failed'),
            ('Connecting to 10-0-7-7 failed', 'Connecting to <redacted> failed'),
            ('Connecting to 10.0.7.7 failed', 'Connecting to <redacted> failed'),
            ('Connection to host-alpha closed', 'Connection to <redacted> closed'),
            ('Failed to resolve 123', 'Failed to resolve <redacted>'),
            ('Failed to resolve 123: Name or service not known',
             'Failed to resolve <redacted>: Name or service not known'),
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
        cases = [
            # Prose user:/host: stays readable while paths/logins and real fields still redact.
            ('Cancelled by user: timeout', 'Cancelled by user: timeout'),
            ('Cancelled by host: timeout', 'Cancelled by host: timeout'),
            ('Cancelled by user: /srv/Zq7 Dir/a.mp3', 'Cancelled by user: a.mp3'),
            ('Cancelled by user: zq7user@zq7host', 'Cancelled by user: <redacted>'),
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
            ('zq7user@zq7host: Permission denied; retry zq7user and zq7host',
             '<redacted>: Permission denied; retry <redacted> and <redacted>'),
            ('user=alice retry alice', '<redacted> retry alice'),
            ('user=error retry error', '<redacted> retry error'),
            ('user=123 chunk 123', '<redacted> chunk 123'),
            ('user=1.2 version 1.2', '<redacted> version 1.2'),
            # Curly-quoted paths and apostrophes.
            ('lock on \u2018Zq7 Rock \u201980s/a.mp3\u2019', 'lock on \u2018a.mp3\u2019'),
            ('lock on \u2018Zq7 O\u2019Brien \u201990s/a.mp3\u2019 failed', 'lock on \u2018a.mp3\u2019 failed'),
            ('lock on \u201cZq7 Dir/a.mp3\u201d failed', 'lock on \u201ca.mp3\u201d failed'),
            ('Can\u2019t open /srv/Zq7 Dir/a.mp3', 'Can\u2019t open a.mp3'),
            ('the \u201980s in /srv/Zq7 Dir/a.mp3', 'the \u201980s in a.mp3'),
            # JSON and Python string escapes inside user/host fields.
            ('{"user":"zq7\\"user"}', '{<redacted>}'),
            ('{"host":"zq7\\"host"}', '{<redacted>}'),
            ('{"user":"zq7\\\\","next":"ok"}', '{<redacted>,"next":"ok"}'),
            ('{"host":"zq7\\\\\\"host","next":"ok"}', '{<redacted>,"next":"ok"}'),
            ("{'user': 'zq7\\'user', 'next': 'ok'}", "{<redacted>, 'next': 'ok'}"),
            ("{'host': 'zq7\\'host', 'next': 'ok'}", "{<redacted>, 'next': 'ok'}"),
        ]
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))


class EditorLogs(unittest.TestCase):
    def setUp(self):
        self.manager = Mock(voice_config_path=PATH)
        self.states = {key: dict(running=False, cancel=False, logs=[]) for key in core.process_state}
        self.jobs = []

        def schedule(*args, **kwargs):
            self.jobs.append(args[-1])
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
            self.start_patch(patch.object(editor, name, value))

    def start_patch(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_job(self, task):
        self.jobs.pop()()
        state = self.states[task]
        self.assertNotIn(PRIVATE, str(state['logs']))
        self.assertNotIn('tts.invalid', str(state['logs']))
        self.assertNotIn('privateEndpoint', str(state['logs']))
        return state

    def test_render_workers_keep_raw_error_only_in_status(self):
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
                    self.assertEqual(MESSAGE, state['error'])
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
                    self.assertEqual(None if cancelled else message, state['error'])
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

    def test_restore_refusal_has_frame_evidence_without_a_traceback(self):
        with patch('take_restoration.capture_restore_target'), \
             patch('take_restoration.restore_editor_take', side_effect=PermissionError(13, 'denied', PATH)), \
             self.assertLogs(editor.logger, 'ERROR') as captured:
            asyncio.run(editor.restore_take_snapshot(0, Mock(), None))
            state = self.run_job('audio')
        self.assertIn(PATH, state['error'])
        self.assertIn('Restoration refused:', state['logs'][-1])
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
                    self.assertIn(PATH, state['error'] if key == 'audio' else state['result']['message'])

    def test_epub_progress_is_safe_in_live_and_saved_logs(self):
        def build(manager, cancel, progress, **kwargs):
            progress('Reading ' + PATH)
            return False, MESSAGE

        with tempfile.TemporaryDirectory() as tmp, patch.object(editor, 'DATA_DIR', tmp), \
             patch.object(core, 'API_LOG_DIR', tmp), patch.object(core, 'is_task_running', return_value=False), \
             patch.object(readalong_export, 'build_epub_export', side_effect=build):
            editor._start_readaloud_epub(None, None)
            state = self.run_job('readaloud_epub')
            self.assertIn('Reading voice.pt', state['logs'])
            self.assertEqual(MESSAGE, state['result']['message'])
            saved = Path(tmp, 'readaloud_epub-latest.log').read_text(encoding='utf-8')
            self.assertIn('Reading voice.pt', saved)
            self.assertNotIn(PRIVATE, saved)
            self.assertNotIn('tts.invalid', saved)

    def test_word_timing_and_speech_keep_the_http_detail(self):
        async def run(task, callback, **kwargs):
            return callback()
        runtime = dict(available=True, binary='test', model='test')
        with patch.object(editor, 'run_claimed_task_worker', run), patch.object(editor, '_validate_voicelab_path'), \
             patch('whisper_cpp_runtime.get_whisper_cpp_runtime', return_value=runtime), \
             patch('speech_verification_runtime.get_verification_runtime'):
            for task, endpoint, worker in [
                    ('word_timing', editor.create_chunk_word_timing, 'editor_word_timing.publish_word_timing'),
                    ('speech_verification', editor.recheck_chunk_speech, 'editor_speech_verification.recheck_editor_speech')]:
                with self.subTest(task=task), patch(worker, side_effect=PermissionError(13, 'denied', PATH)), \
                     self.assertRaises(editor.HTTPException) as caught:
                    asyncio.run(endpoint(0, Mock()))
                self.assertIn(PATH, caught.exception.detail)
                self.assertNotIn(PRIVATE, str(self.states[task]['logs']))

    def test_drift_failure(self):
        with patch.object(editor, '_load_voicelab_config', return_value={}), patch.object(editor, 'safe_load_json'), \
             patch.object(editor.voice_drift, 'get_speaker_model_python'), \
             patch.object(editor.voice_drift, 'check_voice_drift', return_value={'error': MESSAGE}):
            asyncio.run(editor.drift_check_endpoint(editor.DriftCheckRequest(), None))
            self.assertIn('NOT MEASURED: Cannot open voice.pt at <redacted>', self.run_job('drift_check')['logs'])

    def test_drift_flag_keeps_score_and_reference_name(self):
        report = {'error': None, 'results': [dict(index=7, flagged=True, score=0.3, reference=PATH)]}
        with patch.object(editor, '_load_voicelab_config', return_value={}), patch.object(editor, 'safe_load_json'), \
             patch.object(editor.voice_drift, 'get_speaker_model_python'), \
             patch.object(editor.voice_drift, 'check_voice_drift', return_value=report), \
             patch.object(editor.voice_drift, 'apply_drift_results', return_value=1):
            asyncio.run(editor.drift_check_endpoint(editor.DriftCheckRequest(), None))
            self.assertIn('  Chunk 7 drifted: 0.3 vs voice.pt', self.run_job('drift_check')['logs'])

    def test_outlier_worker_does_not_log_private_paths(self):
        from chunk_outlier_check import OutlierCheckCancelled, OutlierCheckError
        for error in (OutlierCheckCancelled(MESSAGE), OutlierCheckError(MESSAGE), OSError(MESSAGE)):
            with self.subTest(error=error), patch.object(editor, 'is_task_running', return_value=False), \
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
                if captured:
                    self.assertNotIn(PRIVATE, str(captured.output))

    def test_report_failure(self):
        with patch.object(editor, '_get_report_path'), patch.object(editor, 'get_review_report_info',
                return_value={'incomplete': False, 'content': ''}), patch.object(editor, '_llm_summarize_report',
                side_effect=RuntimeError(MESSAGE)):
            asyncio.run(editor.explain_report('report.md', None))
            self.assertEqual(MESSAGE, self.run_job('report_explanation')['error'])


class RouteRedactionTests(unittest.TestCase):
    def test_remote_optimize_502_reports_category_and_keeps_bounded_diagnostic(self):
        ssh_alias = 'zq7-ssh-alias'
        ssh_stderr = 'ssh: connect to host zq7host.invalid port 22: Permission denied in /srv/Zq7 Dir/lms'
        cases = [
            (settings._SettingsFailure(ssh_stderr, 'ssh_exit_255'), 'ssh_exit_255', 255),
            (settings._SettingsFailure(ssh_stderr, 'remote_server_start_failed'), 'remote_server_start_failed', None),
            (settings._SettingsFailure(ssh_stderr, 'ssh_error:TimeoutExpired'), 'ssh_error:TimeoutExpired', None),
            (ssh_stderr, 'reload_failed', None),
        ]
        cfg = {
            'llm_mode': 'remote',
            'llm_remote_ssh': ssh_alias,
            'llm_remote': {'base_url': 'https://zq7host.invalid/v1', 'model_name': 'fixture-model'},
        }
        ownership = {'management_verified': True, 'management_port': 1234, 'loaded': True, 'optimized': False}
        for failure_value, expected_category, expected_exit_code in cases:
            with self.subTest(category=expected_category), tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                root = Path(tmp, 'Zq7Root')
                log_dir = root / 'logs' / 'api'
                log_dir.mkdir(parents=True)
                state = {'lmstudio_optimize': {'running': False, 'cancel': False, 'logs': []}}
                stack.enter_context(patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}))
                stack.enter_context(patch.object(system, 'API_LOG_DIR', str(log_dir)))
                stack.enter_context(patch.object(system, 'load_app_config', return_value=cfg))
                stack.enter_context(patch.object(system, 'get_active_llm_config', return_value=cfg['llm_remote']))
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
                for secret in ('zq7host.invalid', 'Permission denied', 'Zq7', ssh_alias, 'llm_optimize-latest.log'):
                    self.assertNotIn(secret, detail)

                saved_mirror = log_dir / 'llm_optimize-latest.log'
                saved_central = review_startup.get_failure_log_path()
                self.assertTrue(saved_mirror.is_file())
                self.assertTrue(saved_central.is_file())
                expected_hash = hashlib.sha256(os.fsencode(ssh_alias)).hexdigest()[:16]
                for diag_file in (saved_mirror, saved_central):
                    text = diag_file.read_text(encoding='utf-8')
                    for secret in ('zq7host.invalid', 'Permission denied', 'Zq7', ssh_alias):
                        self.assertNotIn(secret, text)
                    records = [json.loads(line) for line in text.splitlines() if line.strip()]
                    matching = [r for r in records if r.get('stage') == 'llm_optimize_failed']
                    self.assertEqual(1, len(matching))
                    self.assertEqual('llm', matching[0]['task'])
                    self.assertEqual('reload', matching[0]['operation'])
                    self.assertEqual(expected_hash, matching[0]['resource_id'])
                    if expected_exit_code is not None:
                        self.assertEqual(expected_exit_code, matching[0].get('exit_code'))
                    else:
                        self.assertNotIn('exit_code', matching[0])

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
                    {'audio_filename': 'Zq7 Dir/b.wav', 'output_filename': 'Zq7 Out/dataset.zip'},
                ],
                'lang': 'English',
                'min_confidence': 0.85,
                'min_snr': 25,
            }
            base_out = preparer.secure_filename('Zq7 Out/dataset.zip')
            stem, ext = os.path.splitext(base_out)
            existing = [SimpleNamespace(name=base_out, is_file=lambda: True)] + [
                SimpleNamespace(name=f'{stem}_{n}{ext}', is_file=lambda: True) for n in range(1, 1002)
            ]
            with patch.object(preparer.os, 'scandir', return_value=existing):
                response = client.post('/api/preparer/batch/start', json=payload)

            self.assertEqual(200, response.status_code, response.text)
            logs = '\n'.join(state['batch_preparer']['logs'])
            tasks = state['batch_preparer']['tasks']
            self.assertEqual(['a.wav', 'b.wav', 'b.wav', 'b.wav', 'b.wav'], [t['audio'] for t in tasks])
            self.assertEqual(['failed', 'done', 'failed', 'failed', 'failed'], [t['status'] for t in tasks])
            self.assertIn('Skipping — audio not found: a.wav', logs)
            self.assertIn('--- [2/5] b.wav ---', logs)
            self.assertIn('[2] Done: b.wav', logs)
            self.assertIn('[3] Failed (exit 2): b.wav', logs)
            self.assertIn('[4] Skipping — invalid output filename: <redacted>', logs)
            self.assertIn('[5] Skipping — too many filename collisions for: dataset.zip', logs)
            self.assertNotIn('Zq7 Dir', logs)
            self.assertNotIn('Zq7 Out', logs)
            self.assertEqual([present_audio, present_audio], looked_up)
