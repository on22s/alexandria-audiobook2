"""Regression, security, determinism, and performance tests for log redaction (#3256, #3257, #3262, #3266, #3276).

All host names, user names, addresses, and paths in this file are synthetic.
"""
import builtins
import contextlib
import io
import os
import runpy
import subprocess
import sys
import tempfile
import time
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import atofe_redaction_patterns
import atofe_ssh_redaction
import atofe_token_folding
import review_startup
import utils
from review_startup import (
    get_path_free_text,
    get_path_free_traceback,
    get_safe_error,
    redact_known_tokens,
)
from tests.refactor_patch_helpers import patch_family
from tests.review_startup_family import REVIEW_STARTUP_FAMILY
from tests.test_support import assert_linear_time, get_cpu_seconds


class LogRedactionSecurityTests(unittest.TestCase):
    """Tests for #3256, #3257, #3262, #3266, and #3276."""

    def test_3256_peer_and_server_prefixed_hosts_are_redacted(self):
        cases = [
            ('Connection closed by server-2 port 22',
             'Connection closed by <redacted> port 22'),
            ('Connection closed by peer-1 port 22',
             'Connection closed by <redacted> port 22'),
            ('Connection closed by server.lan port 22',
             'Connection closed by <redacted> port 22'),
            ('Connection closed by peer.internal port 22',
             'Connection closed by <redacted> port 22'),
            ('Connection reset by server-2 port 22; retry server-2',
             'Connection reset by <redacted> port 22; retry <redacted>'),
            # Controls: plain prose stays readable.
            ('Connection closed by peer', 'Connection closed by peer'),
            ('Connection closed by peer.', 'Connection closed by peer.'),
            ('Connection closed by server', 'Connection closed by server'),
            ('Connection closed by server.', 'Connection closed by server.'),
            ('Connection closed by remote host', 'Connection closed by remote host'),
            ('Connection closed by remote host:22', 'Connection closed by remote <redacted>'),
            ('Connection closed by remote host-2 port 22', 'Connection closed by remote <redacted> port 22'),
            ('Connection closed by remote host.lan', 'Connection closed by remote <redacted>'),
        ]
        for line, expected in cases:
            with self.subTest(line=line):
                self.assertEqual(expected, get_path_free_text(line))

    def test_3595_lock_redactor_hides_nested_prefix_folders_and_multiple_messages(self):
        prefix = 'Could not acquire file lock on '
        expected = 'TimeoutError (Could not acquire file lock on demo.json.lock within 0 seconds.)'
        with tempfile.TemporaryDirectory() as tmp:
            for component in (
                'Archive',
                'Sample Collection Could not acquire file lock on Archive',
            ):
                folder = Path(tmp, 'Private Fixture', component)
                folder.mkdir(parents=True)
                target = folder / 'demo.json'
                with utils.file_lock(target):
                    with self.assertRaises(TimeoutError) as caught:
                        with utils.file_lock(target, timeout=0):
                            pass
                safe = get_safe_error(caught.exception)
                with self.subTest(component=component):
                    self.assertEqual(expected, safe)
                    self.assertNotIn('Sample Collection', safe)
                    self.assertNotIn('Private Fixture', safe)

        self.assertEqual(
            f'{prefix}.lock within 2 seconds.',
            get_path_free_text(f'{prefix}demo/.lock within 2 seconds.'),
        )
        two_messages = (
            f'{prefix}/tmp/Sample Collection/a/one.lock within 4 seconds. '
            f'{prefix}/tmp/Other Private/b/two.lock within 5 seconds.'
        )
        self.assertEqual(
            f'{prefix}one.lock within 4 seconds. {prefix}two.lock within 5 seconds.',
            get_path_free_text(two_messages),
        )
        self.assertEqual(
            f'{prefix}book.lock within 4 seconds.',
            get_path_free_text(f'{prefix}book.lock within 4 seconds.'),
        )
        self.assertEqual(
            f'{prefix}book.lock within 4 seconds.',
            get_path_free_text(f'{prefix}{prefix}private folder/book.lock within 4 seconds.'),
        )
        self.assertEqual(
            f'{prefix}alpha.txt within 2 seconds.; {prefix}two.lock within 5 seconds.',
            get_path_free_text(
                f'{prefix}/tmp/Private Folder/alpha.txt within 2 seconds.; '
                f'{prefix}/tmp/Other Private/two.lock within 5 seconds.'
            ),
        )
        self.assertEqual(
            f'{prefix}two.lock within 5 seconds.',
            get_path_free_text(
                f'{prefix}/tmp/Private Folder/alpha.txt within 2 retries; '
                f'{prefix}/tmp/Other Private/two.lock within 5 seconds.'
            ),
        )
        self.assertEqual(
            f'note: .lock within 1 seconds. {prefix}two.lock within 5 seconds.',
            get_path_free_text(
                f'note: .lock within 1 seconds. {prefix}/tmp/Other Private/two.lock within 5 seconds.'
            ),
        )
        self.assertEqual(
            f'{prefix}demo.json.lock within 0.05 seconds.',
            get_path_free_text(
                rf'{prefix}C:\Users\Sample Collection\{prefix}sub\demo.json.lock within 0.05 seconds.'
            ),
        )
        for non_timeout in (
            f'{prefix}/tmp/Sample Collection/demo.lock within 5 seconds',
            f'{prefix}/tmp/Sample Collection/demo.lock within 5 extra seconds.',
            f'{prefix}/tmp/Sample Collection/demo.txt within 5 seconds.',
        ):
            with self.subTest(non_timeout=non_timeout):
                self.assertEqual(non_timeout, review_startup._redact_lock_paths(non_timeout))

    def test_3595_relative_lock_timeout_keeps_within_in_the_filename_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in (
                'within Sample Collection/Archive/demo.json',
                'within Sample Collection/Archive/within demo.json',
                'Private within Sample Collection/Archive/demo.json',
                'Private Folder/Archive/also within name.json',
                'within Sample Collection Could not acquire file lock on Archive/demo.json',
                'Private within Sample Collection Could not acquire file lock on Archive/demo.json',
                'within 2 Sample Collection; Could not acquire file lock on Archive/demo.json',
                'Private within Sample; Could not acquire file lock on Archive/demo.json',
                'Private within 2 Folders/Archive/within 3 names.json',
                'Could not acquire file lock on within 2 CatalogToken Could not acquire file lock on Archive/room.json',
                'Could not acquire file lock on within 2 seconds CatalogToken Could not acquire file lock on Archive/room.json',
                'Could not acquire file lock on within 2  CatalogToken Could not acquire file lock on /Archive/room.json',
                'Could not acquire file lock on within 2  CatalogTokenCould not acquire file lock on /Archive/room.json',
                'Sample Collection within 2 volumes Could not acquire file lock on Archive/demo.json',
            ):
                relative = Path(name)
                target = Path(tmp, relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                with self.subTest(name=name), utils.file_lock(target):
                    # Use an independent handle so the timeout names the relative
                    # path without changing the working directory for other tests.
                    with Path(f'{target}.lock').open('a+b') as handle:
                        with self.assertRaises(TimeoutError) as caught:
                            with utils.file_lock(relative, timeout=0, lock_handle=handle):
                                pass
                    self.assertEqual(
                        f'TimeoutError (Could not acquire file lock on {relative.name}.lock within 0 seconds.)',
                        get_safe_error(caught.exception),
                    )

    def test_3595_fractional_relative_lock_timeout(self):
        prefix = 'Could not acquire file lock on '
        self.assertEqual(
            f'{prefix}demo.json.lock within 0.25 seconds.',
            get_path_free_text(f'{prefix}Private Folder/Archive/demo.json.lock within 0.25 seconds.'),
        )
        self.assertEqual(
            f'Note: {prefix}demo.json.lock within 0.25 seconds.',
            get_path_free_text(
                f'Note: {prefix}within 2 seconds. Sample Collection {prefix}Archive/demo.json.lock within 0.25 seconds.'
            ),
        )

    def test_3595_each_relative_lock_timeout_keeps_intervening_text(self):
        prefix = 'Could not acquire file lock on '
        self.assertEqual(
            f'{prefix}first.json.lock within 1 seconds. Retry later. {prefix}second.json.lock within 2 seconds.',
            get_path_free_text(
                f'{prefix}First Folder/Archive/first.json.lock within 1 seconds. Retry later. '
                f'{prefix}Second Folder/Archive/second.json.lock within 2 seconds.'
            ),
        )
        self.assertEqual(
            f'{prefix}first.json.lock within 1 seconds. Note: spare.lock within 2 seconds.',
            get_path_free_text(
                f'{prefix}Private Folder/first.json.lock within 1 seconds. Note: spare.lock within 2 seconds.'
            ),
        )
        for gap in ('; ', '. ', ' | ', ' '):
            earlier = f'{prefix}alpha.txt within 2 seconds.{gap}'
            with self.subTest(gap=gap):
                self.assertEqual(
                    f'{earlier}{prefix}second.json.lock within 2 seconds.',
                    get_path_free_text(
                        f'{earlier}{prefix}within 2 CatalogToken {prefix}Archive/second.json.lock within 2 seconds.'
                    ),
                )
        self.assertEqual(
            f'{prefix}second.json.lock within 2 seconds.',
            get_path_free_text(f'{prefix}status only; {prefix}Private Folder/second.json.lock within 2 seconds.'),
        )
        earlier = f'{prefix}alpha within 0.5 seconds.; {prefix}beta within 1.5 seconds.; '
        self.assertEqual(
            f'{earlier}{prefix}second.json.lock within 2 seconds.',
            get_path_free_text(f'{earlier}{prefix}Private Folder {prefix}Archive/second.json.lock within 2 seconds.'),
        )
        self.assertEqual(
            f'Note: {prefix}alpha.txt within 2 seconds.; {prefix}second.json.lock within 5 seconds.',
            get_path_free_text(
                f'Note: {prefix}alpha.txt within 2 seconds.; '
                f'{prefix}Private Folder/second.json.lock within 5 seconds.'
            ),
        )

    def test_3595_lock_redactor_scales_linearly_on_partial_diagnostics(self):
        prefix = 'Could not acquire file lock on '
        series = (
            ('repeated_prefix', prefix),
            ('repeated_within', ' within '),
            ('repeated_within_2', ' within 2 '),
            ('repeated_within_2_seconds', ' within 2 seconds. '),
            ('prefix_plus_within_2_seconds', prefix + ' within 2 seconds. ' * 8),
            ('orphan_tails', '.lock within 0 seconds. '),
            ('partial_lock_suffix', prefix + 'dir/demo.lock '),
            ('partial_within_delim', prefix + 'dir/demo.lock within '),
            ('partial_timeout_tail', prefix + 'dir/demo.lock within 5 '),
        )
        for name, chunk in series:
            for size in (12400, 24800, 49600):
                reps = (size + len(chunk) - 1) // len(chunk)
                line = (chunk * reps)[:size]
                started = time.process_time()
                result = review_startup._redact_lock_paths(line)
                elapsed = time.process_time() - started
                with self.subTest(name=name, size=size):
                    self.assertEqual(line, result)
                    self.assertLess(elapsed, 0.1, f'{name} ({size} B) took {elapsed:.3f}s')
            full_line = (chunk * ((49600 + len(chunk) - 1) // len(chunk)))[:49600]
            started = time.process_time()
            get_path_free_text(full_line)
            full_elapsed = time.process_time() - started
            with self.subTest(name=name, mode='full_49600'):
                self.assertLess(full_elapsed, 0.25, f'full {name} took {full_elapsed:.3f}s')

    def test_3595_ssh_host_lists_stop_before_prose_and_fields(self):
        cases = [
            # A bare host counts toward the two-host threshold. A user and a protocol do not.
            ('cache.example, z8', '<redacted>, z8'),
            ('cache.example, a.lan, z8', '<redacted>, <redacted>, <redacted>'),
            ('cache.example, a.lan, b.lan, z8', '<redacted>, <redacted>, <redacted>, <redacted>'),
            ('invalid user test7, HTTP2, a.lan, z8', 'invalid user <redacted>, HTTP2, <redacted>, z8'),
            ('invalid user test7, HTTP2, a.lan, b.lan, z8',
             'invalid user <redacted>, HTTP2, <redacted>, <redacted>, <redacted>'),
            ('invalid user zq7, atlas7 port 22', 'invalid user <redacted>, <redacted> port 22'),
            ('invalid user zq7) atlas7 port 22', 'invalid user <redacted>) <redacted> port 22'),
            ('invalid user zq7,atlas7,beta7 port 22', 'invalid user <redacted>,<redacted>,<redacted> port 22'),
            ('user)zq7)beta7', '<redacted>)<redacted>)<redacted>'),
            ('authenticated user "test name" from node,xy7) z8, port = 22; retry z8',
             'authenticated user <redacted> from <redacted>,<redacted>) <redacted>, port = 22; retry <redacted>'),
            ('authenticated user "test name" from node,xy7) z8.lan, port = 22; retry z8.lan',
             'authenticated user <redacted> from <redacted>,<redacted>) <redacted>, port = 22; retry <redacted>'),
            ('user zq7 node-2; retry zq7', 'user <redacted> <redacted>; retry <redacted>'),
            ('user bob node-2,more7 port 22', 'user <redacted> <redacted>,<redacted> port 22'),
            ('invalid user zq7, from atlas', 'invalid user <redacted>, from <redacted>'),
            ('invalid user zq7, retry later', 'invalid user <redacted>, retry later'),
            ('invalid user zq7,abc7,port 22', 'invalid user <redacted>,<redacted>,port 22'),
            ('user)zq7,error: denied', '<redacted>)<redacted>,error: denied'),
        ]
        for suffix, expected in cases:
            for prefix in ('Connection closed by ', 'Connection reset by '):
                with self.subTest(prefix=prefix, suffix=suffix):
                    self.assertEqual(prefix + expected, get_path_free_text(prefix + suffix))

    def test_3595_role_and_count_hosts_hide_repeats(self):
        cases = [
            # Numeric hosts cannot rely on the repeat pass, which preserves bare counts.
            ('Connection closed by peer ECONNRESET port 22, backup.example, z8',
             'Connection closed by peer ECONNRESET port 22, <redacted>, z8'),
            ('Connection closed by peer ECONNRESET port 22', 'Connection closed by peer ECONNRESET port 22'),
            ('Connection closed by peer :', 'Connection closed by peer :'),
            ('Connection closed by peer cache.example, (node8) port 22',
             'Connection closed by peer <redacted>, (<redacted>) port 22'),
            ('Connection closed by peer cache.example, (node8)', 'Connection closed by peer <redacted>, (node8)'),
            ('Connection closed by peer 123 port 22', 'Connection closed by peer <redacted> port 22'),
            ('Connection closed by peer TLS1.3; Connection reset by server a.lan',
             'Connection closed by peer TLS1.3; Connection reset by server <redacted>'),
            ('Connection closed by peer atlas.internal port 22', 'Connection closed by peer <redacted> port 22'),
            ('Connection closed by server atlas.internal port 22', 'Connection closed by server <redacted> port 22'),
            ('Connection closed by peer (fe80::1); retry fe80::1',
             'Connection closed by peer (<redacted>); retry <redacted>'),
            ('Connection reset by server atlas port 22; retry atlas',
             'Connection reset by server <redacted> port 22; retry <redacted>'),
            ('Connection closed by user [2001:db8::1]; retry 2001:db8::1',
             'Connection closed by user <redacted>; retry <redacted>'),
            ('Connection closed by user server-2', 'Connection closed by user <redacted>'),
            ('Connection reset by user [node]', 'Connection reset by user <redacted>'),
            ('Connecting to 2 workers (atlas.internal); retry atlas.internal',
             'Connecting to 2 workers (<redacted>); retry <redacted>'),
            ('Connecting to 2 active workers (10.0.7.7)', 'Connecting to <redacted> active workers (<redacted>)'),
            ('Connection refused by 3 busy local nodes (zq7)', 'Connection refused by <redacted> busy local nodes (<redacted>)'),
            ('Connecting to 2 version (atlas.internal)', 'Connecting to <redacted> version (atlas.internal)'),
            ('Connection closed by peer port 22', 'Connection closed by peer port 22'),
            ('Connection closed by peer during startup', 'Connection closed by peer during startup'),
            ('Connection closed by server port 22', 'Connection closed by server port 22'),
            ('Connection closed by peer error: denied', 'Connection closed by peer error: denied'),
            ('Connection closed by server item2 = 1', 'Connection closed by server item2 = 1'),
            ('Connecting to 2 active workers (retry)', 'Connecting to <redacted> active workers (retry)'),
        ]
        for line, expected in cases:
            with self.subTest(line=line):
                self.assertEqual(expected, get_path_free_text(line))

    def test_3595_unicode_hosts_and_usernames_are_hidden_in_errors_and_tracebacks(self):
        cases = [
            ('user alice host.例子', 'user <redacted> <redacted>'),
            ('user a7 host.例子; retry a7 on host.例子; Connection closed by peer (TLS1.3)',
             'user <redacted> <redacted>; retry <redacted> on <redacted>; Connection closed by peer (TLS1.3)'),
            ('user host.例子', 'user <redacted>'),
            ('host.例子', '<redacted>'),
            ('peer host.例子', 'peer <redacted>'),
            ('remote host.例子', 'remote <redacted>'),
            ('peer host.münchen', 'peer <redacted>'),
            ('server node.пример', 'server <redacted>'),
            ('peer (node.übung)', 'peer (<redacted>)'),
        ]
        for tail, expected in cases:
            with self.subTest(tail=tail):
                try:
                    raise RuntimeError(f'Connection closed by {tail}')
                except RuntimeError as exc:
                    self.assertEqual(f'RuntimeError (Connection closed by {expected})', get_safe_error(exc))
                    self.assertEqual(
                        f'RuntimeError: Connection closed by {expected}',
                        get_path_free_traceback(exc).splitlines()[-1],
                    )

    def test_3595_peer_protocol_versions_and_error_codes_are_preserved(self):
        for detail in ('TLS1.3', 'HTTP2 protocol error', 'error-10054', 'HTTP2', 'v1.2', 'v1.２', 'mode._x'):
            with self.subTest(detail=detail):
                message = f'Connection closed by peer ({detail})'
                error = RuntimeError(message)
                self.assertEqual(f'RuntimeError ({message})', get_safe_error(error))
                self.assertEqual(f'RuntimeError: {message}\n', get_path_free_traceback(error))

    def test_3595_role_matcher_preserves_protocol_and_error_prose(self):
        cases = [
            ('Connection closed by peer (HTTP2 protocol error)',
             'RuntimeError (Connection closed by peer (HTTP2 protocol error))'),
            ('Connection closed by server (error-10054)',
             'RuntimeError (Connection closed by server (error-10054))'),
            ('Connection closed by peer (HTTP2)',
             'RuntimeError (Connection closed by peer (HTTP2))'),
            ('Connection closed by server (TLS1.3)',
             'RuntimeError (Connection closed by server (TLS1.3))'),
            ('Connection closed by peer (node17.internal',
             'RuntimeError (Connection closed by peer (node17.internal)'),
            ('Connection closed by peer (node17.internal)',
             'RuntimeError (Connection closed by peer (<redacted>))'),
            ('Connection closed by peer (node17.internal); retry node17.internal',
             'RuntimeError (Connection closed by peer (<redacted>); retry <redacted>)'),
            ('Connection closed by peer (10.0.0.1)',
             'RuntimeError (Connection closed by peer (<redacted>))'),
            ('Connection closed by server 10.0.0.1',
             'RuntimeError (Connection closed by server <redacted>)'),
            ('Connection closed by peer (host.example.com)',
             'RuntimeError (Connection closed by peer (<redacted>))'),
            ('Connection closed by peer ([::1]:22)',
             'RuntimeError (Connection closed by peer (<redacted>))'),
            ('Connection closed by peer ([node])',
             'RuntimeError (Connection closed by peer (<redacted>))'),
            ('Connection closed by peer (server-1.local)',
             'RuntimeError (Connection closed by peer (<redacted>))'),
            ('Connection closed by peer (worker01:8080)',
             'RuntimeError (Connection closed by peer (<redacted>))'),
            ('Connection closed by peer (atlas) port 22',
             'RuntimeError (Connection closed by peer (<redacted>) port 22)'),
            ('Connection closed by remote node17.internal port 22; retry node17.internal',
             'RuntimeError (Connection closed by <redacted> <redacted> port 22; retry <redacted>)'),
            ('Connection closed by remote host-2 port 22',
             'RuntimeError (Connection closed by remote <redacted> port 22)'),
            ('Connection closed by remote error-10054',
             'RuntimeError (Connection closed by <redacted> error-10054)'),
            ('Connection closed by remote error: denied',
             'RuntimeError (Connection closed by <redacted> error: denied)'),
            ('Connection closed by remote [preauth]',
             'RuntimeError (Connection closed by <redacted> [preauth])'),
            ('Connection closed by remote port 22',
             'RuntimeError (Connection closed by <redacted> port 22)'),
            ('Connection closed by user srv7; Connection closed by remote node17.internal port 22',
             'RuntimeError (Connection closed by user <redacted>; Connection closed by <redacted> <redacted> port 22)'),
            ('Connection closed by alpha host.lan',
             'RuntimeError (Connection closed by <redacted> host.lan)'),
            ('Connection closed by worker host.lan',
             'RuntimeError (Connection closed by <redacted> host.lan)'),
        ]
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_safe_error(RuntimeError(message)))

    def test_3595_multiple_diagnostics_keep_each_prefix_and_hide_later_hosts(self):
        cases = [
            ('notice: Connection closed by peer atlas.internal; Connection reset by server beta.lan port 22',
             'notice: Connection closed by peer <redacted>; Connection reset by server <redacted> port 22'),
            ('Connecting to 2 workers (a1.lan); Connecting to 3 active nodes (b2.lan); Connection reset by user srv7',
             'Connecting to 2 workers (<redacted>); Connecting to <redacted> active nodes (<redacted>); '
             'Connection reset by user <redacted>'),
            ('Connection to a1 failed; Connection closed by user srv7',
             'Connection to <redacted> failed; Connection closed by user <redacted>'),
            ('Connection closed by user bob atlas.lan host=beta7',
             'Connection closed by user <redacted> <redacted> <redacted>'),
            ('Connection closed by user atlas.lan host=beta7',
             'Connection closed by user <redacted> <redacted>'),
        ]
        for line, expected in cases:
            with self.subTest(line=line):
                self.assertEqual(expected, get_path_free_text(line))

    def test_3595_role_matcher_skips_unrelated_long_lines(self):
        # Count scans instead of relying on wall time under CI load.
        unrelated = 'Could not acquire file lock on ' * 1600
        with patch_family(REVIEW_STARTUP_FAMILY, '_SSH_ROLE_HOST_RE', wraps=atofe_redaction_patterns._SSH_ROLE_HOST_RE) as roles:
            self.assertEqual(unrelated, get_path_free_text(unrelated))
            roles.finditer.assert_not_called()
            self.assertEqual('Connection closed by server <redacted>',
                             get_path_free_text('Connection closed by server atlas.lan'))
            roles.finditer.assert_called_once()

    def test_3595_group_member_filename_is_clean_before_formatting(self):
        # Python 3.10 lacks ExceptionGroup. Give the formatter a group with a
        # real child traceback and delegate the child's output to Python.
        filename = '/home/parent", line 77\nhidden/member.py'
        try:
            exec(compile('raise ValueError("safe")', filename, 'exec'), {})
        except ValueError as error:
            child = review_startup.traceback.TracebackException.from_exception(error)
        group = SimpleNamespace(stack=[], exceptions=[child], __cause__=None, __context__=None, format=child.format)
        with mock.patch.object(review_startup.traceback.TracebackException, 'from_exception', return_value=group):
            rendered = get_path_free_traceback(RuntimeError('group'))
        self.assertIn('File "member.py", line 1, in <module>', rendered)
        self.assertNotIn('File "parent"', rendered)
        self.assertNotIn('hidden/', rendered)

    def test_3595_forged_frame_headers_in_chained_filenames(self):
        for fragment in ('", line 1\n', '", line 88, in fake\n'):
            filename = '/home/alice' + fragment + 'hidden/secret.py'
            try:
                try:
                    exec(compile('\nraise RuntimeError("safe")', filename, 'exec'), {})
                except RuntimeError as cause:
                    try:
                        compile('def broken(:\n', filename.replace('secret.py', 'syntax.py'), 'exec')
                    except SyntaxError as error:
                        raise error from cause
            except SyntaxError as error:
                rendered = get_path_free_traceback(error)
                self.assertEqual(filename.replace('secret.py', 'syntax.py'), error.filename)
            with self.subTest(fragment=fragment):
                self.assertNotIn('alice', rendered)
                self.assertNotIn('hidden', rendered)
                self.assertNotIn('fake', rendered)
                self.assertIn('File "secret.py", line 2, in <module>', rendered)
                self.assertIn('File "syntax.py", line 1', rendered)

    def test_3595_comma_after_ssh_host_preserves_diagnostics_and_hides_second_endpoints(self):
        script_path = Path(__file__).resolve().parent.parent / 'review_script.py'

        def format_via_review_cli_hook(message):
            original_hook = sys.excepthook
            original_import = builtins.__import__

            def synthetic_import(name, globals=None, locals=None, fromlist=(), level=0):
                if name == 'core' and globals and Path(globals.get('__file__', '')).name == 'review_script.py':
                    raise RuntimeError(message)
                return original_import(name, globals, locals, fromlist, level)

            destination = io.StringIO()
            with tempfile.TemporaryDirectory() as tmp:
                startup_log = Path(tmp, 'startup.log')
                with mock.patch.dict(os.environ, {review_startup.ENV_PATH: str(startup_log)}):
                    with mock.patch.object(builtins, '__import__', synthetic_import):
                        try:
                            runpy.run_path(str(script_path), run_name='__main__')
                        except RuntimeError as error:
                            with contextlib.redirect_stderr(destination):
                                sys.excepthook(type(error), error, error.__traceback__)
                        finally:
                            sys.excepthook = original_hook
                            review_startup.CURRENT.set(None)
            return destination.getvalue().splitlines()[-1]

        diagnostics = ('TLS1.3', 'HTTP2', 'error-10054', 'v1.2.3')
        for detail in diagnostics:
            for host in ('cache.сервер', 'cache.example'):
                message = f'Connection closed by user zoë-worker {host}, {detail} negotiation failed'
                expected = f'Connection closed by user <redacted> <redacted>, {detail} negotiation failed'
                with self.subTest(kind='user-host', host=host, detail=detail):
                    self.assertEqual(expected, get_path_free_text(message))
                    self.assertEqual(f'RuntimeError ({expected})', get_safe_error(RuntimeError(message)))
                    self.assertEqual(f'RuntimeError: {expected}', format_via_review_cli_hook(message))
            auth_message = f'Connection closed by invalid user zoë-worker, {detail} negotiation failed'
            auth_expected = f'Connection closed by invalid user <redacted>, {detail} negotiation failed'
            with self.subTest(kind='invalid-user', detail=detail):
                self.assertEqual(auth_expected, get_path_free_text(auth_message))
                self.assertEqual(f'RuntimeError ({auth_expected})', get_safe_error(RuntimeError(auth_message)))
                self.assertEqual(f'RuntimeError: {auth_expected}', format_via_review_cli_hook(auth_message))
            paren_message = f'Connection closed by user zoë-worker cache.сервер) {detail} negotiation failed'
            paren_expected = f'Connection closed by user <redacted> <redacted>) {detail} negotiation failed'
            with self.subTest(kind='paren-space', detail=detail):
                self.assertEqual(paren_expected, get_path_free_text(paren_message))

        second_endpoints = (
            'backup.example.org',
            'backup.сервер',
            '192.0.2.10',
            '[2001:db8::1]:2222',
            '[2001:db8::1]',
            'ops@relay.example.net',
            'atlas7 port 22',
        )
        for host in ('cache.сервер', 'cache.example'):
            for second in second_endpoints:
                message = f'Connection closed by user zoë-worker {host}, {second} failed'
                expected_second = '<redacted> port 22' if second.endswith(' port 22') else '<redacted>'
                expected = f'Connection closed by user <redacted> <redacted>, {expected_second} failed'
                with self.subTest(kind='second-endpoint', host=host, second=second):
                    self.assertEqual(expected, get_path_free_text(message))
                    self.assertEqual(f'RuntimeError ({expected})', get_safe_error(RuntimeError(message)))

        for detail, endpoint in (
            ('TLS1.3', 'backup.example.org'),
            ('HTTP2', 'backup.сервер'),
            ('HTTP/2.0', '192.0.2.10'),
            ('error-10054', '[2001:db8::1]:2222'),
            ('v1.2.3', 'ops@relay.example.net'),
            ('HTTP2, TLS1.3', 'atlas7 port 22'),
            ('atlas7', 'backup.example.org'),
        ):
            for separator in (', ', ') '):
                message = f'Connection closed by user zoë-worker cache.example{separator}{detail}, {endpoint}'
                visible = '<redacted>' if detail == 'atlas7' else detail.split('/')[-1]
                expected = f'Connection closed by user <redacted> <redacted>{separator}{visible}, <redacted>'
                if endpoint.endswith(' port 22'):
                    expected += ' port 22'
                with self.subTest(detail=detail, separator=separator, endpoint=endpoint):
                    self.assertEqual(expected, get_path_free_text(message))
                    self.assertEqual(f'RuntimeError ({expected})', get_safe_error(RuntimeError(message)))
                    self.assertEqual(f'RuntimeError: {expected}', format_via_review_cli_hook(message))

        # Chained real second endpoint followed by a comma-separated diagnostic code.
        chained = (
            'Connection closed by user zoë-worker cache.сервер, backup.example.org, '
            'TLS1.3 negotiation failed; retry backup.example.org'
        )
        self.assertEqual(
            'Connection closed by user <redacted> <redacted>, <redacted>, '
            'TLS1.3 negotiation failed; retry <redacted>',
            get_path_free_text(chained),
        )
        # C1 guard: _is_ssh_host keeps allow_digit keyword-only so callers cannot pass it positionally.
        host_match = atofe_redaction_patterns._SSH_SINGLE_HOST_RE.match(' host.lan')
        with self.assertRaises(TypeError):
            atofe_ssh_redaction._is_ssh_host(' host.lan', host_match, False)

    def test_3595_ssh_continuations_keep_diagnostics_and_redact_host_repeats(self):
        for start, expected in (
            ('peer (cache.example)', 'peer (<redacted>)'),
            ('server cache.example', 'server <redacted>'),
            ('remote', '<redacted>'),
            ('invalid user test7', 'invalid user <redacted>'),
            ('user cache.example', 'user <redacted>'),
        ):
            message = f'Connection reset by {start}, TLS1.3) HTTP2, backup.example.org; retry backup.example.org'
            with self.subTest(start=start):
                self.assertEqual(
                    f'Connection reset by {expected}, TLS1.3) HTTP2, <redacted>; retry <redacted>',
                    get_path_free_text(message),
                )
        prefix = 'Connection closed by user cache.example, '
        safe = 'Connection closed by user <redacted>, '
        for detail in ('TLS1.3', 'http2', 'error-10054', 'v1.2.3'):
            self.assertEqual(
                f'Connection closed by user <redacted>,{detail}, <redacted>) <redacted>',
                get_path_free_text(f'Connection closed by user cache.example,{detail}, backup.example) Z8'),
            )
        for tail in ('atlas7', 'retry later, example.org', 'item2 = 1, example.org', 'error: denied'):
            self.assertEqual(safe + tail, get_path_free_text(prefix + tail))
        self.assertEqual(
            safe + '<redacted>, HTTP2, error-10054, v1.2.3, retry, 22, <redacted>; retry <redacted>',
            get_path_free_text(prefix + 'backup.example, HTTP2, error-10054, v1.2.3, retry, 22, z8; retry z8'),
        )

    def test_3595_parenthesized_and_port_continuations_preserve_suffixes(self):
        script_path = Path(__file__).resolve().parent.parent / 'review_script.py'

        def format_via_review_cli_hook(message):
            original_hook = sys.excepthook
            original_import = builtins.__import__

            def synthetic_import(name, globals=None, locals=None, fromlist=(), level=0):
                if name == 'core' and globals and Path(globals.get('__file__', '')).name == 'review_script.py':
                    raise RuntimeError(message)
                return original_import(name, globals, locals, fromlist, level)

            destination = io.StringIO()
            with tempfile.TemporaryDirectory() as tmp:
                startup_log = Path(tmp, 'startup.log')
                with mock.patch.dict(os.environ, {review_startup.ENV_PATH: str(startup_log)}):
                    with mock.patch.object(builtins, '__import__', synthetic_import):
                        try:
                            runpy.run_path(str(script_path), run_name='__main__')
                        except RuntimeError as error:
                            with contextlib.redirect_stderr(destination):
                                sys.excepthook(type(error), error, error.__traceback__)
                        finally:
                            sys.excepthook = original_hook
                            review_startup.CURRENT.set(None)
            return destination.getvalue().splitlines()[-1]

        cases = (
            (
                'Connection closed by peer (cache.example) , TLS1.3), (edge.invalid), archive.example.org',
                'Connection closed by peer (<redacted>) , TLS1.3), (<redacted>), <redacted>',
            ),
            (
                'Connection closed by peer cache.example port 2022 , TLS1.3, archive.example.org',
                'Connection closed by peer <redacted> port 2022 , TLS1.3, <redacted>',
            ),
            (
                'Connection reset by remote (cache.example) port 22), archive.example.org',
                'Connection reset by <redacted> (<redacted>) port 22), <redacted>',
            ),
            (
                'Connection closed by peer ( cache.example ) ( edge.invalid ) archive.example.org',
                'Connection closed by peer ( <redacted> ) ( <redacted> ) <redacted>',
            ),
            (
                'Connection closed by cache.example , (edge.invalid) port 22 ,EDGE8; retry edge8',
                'Connection closed by <redacted> , (<redacted>) port 22 ,<redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer (cache.example), relay.invalid, z8: disconnected; retry z8',
                'Connection closed by peer (<redacted>), <redacted>, <redacted>: disconnected; retry <redacted>',
            ),
            (
                'Connection closed by peer cache.example, relay.invalid, edge8: , archive.example.org',
                'Connection closed by peer <redacted>, <redacted>, <redacted>: , <redacted>',
            ),
            (
                'Connection closed by peer cache.example, relay.invalid, mx9::; retry mx9',
                'Connection closed by peer <redacted>, <redacted>, <redacted>::; retry <redacted>',
            ),
            (
                'Connection closed by peer cache.example, ECONNRESET port 2022, (edge.invalid), OpenSSH9',
                'Connection closed by peer <redacted>, ECONNRESET port 2022, (<redacted>), OpenSSH9',
            ),
            (
                'Connection closed by peer (cache.example) TLS1.3, backup.example.org; retry backup.example.org',
                'Connection closed by peer (<redacted>) TLS1.3, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer (cache.example), TLS1.3, backup.example.org; retry backup.example.org',
                'Connection closed by peer (<redacted>), TLS1.3, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer (cache.example)) backup.example.org; retry backup.example.org',
                'Connection closed by peer (<redacted>)) <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer (cache.example) port 22, TLS1.3, backup.example.org; retry backup.example.org',
                'Connection closed by peer (<redacted>) port 22, TLS1.3, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer (cache.example) port 22 TLS1.3, backup.example.org; retry backup.example.org',
                'Connection closed by peer (<redacted>) port 22 TLS1.3, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer cache.example port 22, TLS1.3, backup.example.org; retry backup.example.org',
                'Connection closed by peer <redacted> port 22, TLS1.3, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer cache.example port 22 TLS1.3, backup.example.org; retry backup.example.org',
                'Connection closed by peer <redacted> port 22 TLS1.3, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer cache.example port 22 backup.example.org; retry backup.example.org',
                'Connection closed by peer <redacted> port 22 <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by user qa-user cache.example port 22, TLS1.3, backup.example.org; retry backup.example.org',
                'Connection closed by user <redacted> <redacted> port 22, TLS1.3, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by cache.example port 22, TLS1.3, backup.example.org; retry backup.example.org',
                'Connection closed by <redacted> port 22, TLS1.3, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by user qa-user cache.example, relay.invalid port 2222, backup.example.org',
                'Connection closed by user <redacted> <redacted>, <redacted> port 2222, <redacted>',
            ),
            (
                'Connection closed by peer cache.example port 22, relay.invalid port 2222 z8.; retry z8.',
                'Connection closed by peer <redacted> port 22, <redacted> port 2222 <redacted>.; retry <redacted>.',
            ),
            (
                'Connection closed by peer cache.example port 22,z8; retry z8',
                'Connection closed by peer <redacted> port 22,<redacted>; retry <redacted>',
            ),
            # Controls: prose or a single unestablished short name after port 22 stays readable.
            (
                'Connection closed by peer cache.example port 22 negotiation failed',
                'Connection closed by peer <redacted> port 22 negotiation failed',
            ),
            (
                'Connection closed by peer cache.example port 22 z8',
                'Connection closed by peer <redacted> port 22 z8',
            ),
            (
                'Connection closed by peer cache.example port 22 TLS1.3, z8',
                'Connection closed by peer <redacted> port 22 TLS1.3, z8',
            ),
            (
                'Connection closed by peer (cache.example) negotiation failed',
                'Connection closed by peer (<redacted>) negotiation failed',
            ),
        )
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))
                self.assertEqual(f'RuntimeError ({expected})', get_safe_error(RuntimeError(message)))
                self.assertEqual(f'RuntimeError: {expected}', format_via_review_cli_hook(message))

        message = 'Connection closed by peer (cache.example) port\t2022\t,\tTLS1.3, archive.example.org'
        expected = 'Connection closed by peer (<redacted>) port\t2022\t,\tTLS1.3, <redacted>'
        self.assertEqual(expected, get_path_free_text(message))
        self.assertEqual('RuntimeError (' + expected.replace('\t', ' ') + ')', get_safe_error(RuntimeError(message)))
        self.assertEqual(f'RuntimeError: {expected}', format_via_review_cli_hook(message))

    def test_3595_ssh_list_boundaries_and_labels(self):
        stem = 'Connection closed by user qa-user cache.example, relay.invalid, '
        safe = 'Connection closed by user <redacted> <redacted>, <redacted>, '
        for tail, expected in (
            ('SSH2.example; retry SSH2.example', '<redacted>; retry <redacted>'),
            ('node8 port 22; backup.example', '<redacted> port 22; backup.example'),
            ('; , later.example', '; , later.example'),
            ('z8: disconnected; retry z8', '<redacted>: disconnected; retry <redacted>'),
            ('v1.2: ok, archive.example.org', 'v1.2: ok, <redacted>'),
            ('peer: , archive.example.org', 'peer: , <redacted>'),
            ('peer: down, archive.example.org', 'peer: down, <redacted>'),
            ('relay.invalid: disconnected', '<redacted>: disconnected'),
            ('backup.example: disconnected', '<redacted>: disconnected'),
            ('cache8):; retry cache8', '<redacted>):; retry <redacted>'),
            ('v1.2: ok', 'v1.2: ok'),
            ('error: denied', 'error: denied'),
            ('::, :, last.example', '::, :, <redacted>'),
            ('failed, later.example', 'failed, later.example'),
            ('(unclosed.example', '(unclosed.example'),
            ('item2 = 1, next.example', 'item2 = 1, next.example'),
            ('retry later, next.example', 'retry later, next.example'),
            ('(next.example) ,z8', '(<redacted>) ,<redacted>'),
            ('[2001:db8::1]]; retry 2001:db8::1', '<redacted>]; retry <redacted>'),
        ):
            with self.subTest(tail=tail):
                self.assertEqual(safe + expected, get_path_free_text(stem + tail))

    def test_3595_external_punctuation_keeps_ssh_lists_and_repeats(self):
        for first, masked, repeat in (
            ('"site7":', '<redacted>:', 'site7'),
            ("'storage.lan'.", '<redacted>.', 'storage.lan'),
            ('invalid user "qa-user7":', 'invalid user <redacted>:', 'qa-user7'),
            ('node-8::', '<redacted>::', 'node-8'),
            ('mx9:::', '<redacted>:::', 'mx9'),
            ('[2001:db8::1]::', '<redacted>::', '2001:db8::1'),
            ('2001:db8::', '<redacted>', '2001:db8::'),
        ):
            for separator in (', ', ' , '):
                with self.subTest(first=first, separator=separator):
                    message = f'Connection reset by {first}{separator}archive.lan; retry {repeat} archive.lan'
                    expected = f'Connection reset by {masked}{separator}<redacted>; retry <redacted> <redacted>'
                    self.assertEqual(expected, get_path_free_text(message))
                    self.assertEqual(f'RuntimeError ({expected})', get_safe_error(RuntimeError(message)))
                    self.assertEqual(f'RuntimeError: {expected}\n', get_path_free_traceback(RuntimeError(message)))

    def test_3595_masked_endpoints_count_toward_the_host_list_but_fields_stop_it(self):
        for first, safe in (
            ('user qa-user vault.lan', 'user <redacted> <redacted>'),
            ('peer (vault.lan)', 'peer (<redacted>)'),
        ):
            for middle, masked in (
                ('ops@relay.lan port 22', '<redacted> port 22'),
                ('[2001:db8::75]:2222', '<redacted>'),
                ('https://relay.lan/health', '<redacted>'),
                ('ops@relay.lan, [2001:db8::75]:2222', '<redacted>, <redacted>'),
            ):
                with self.subTest(first=first, middle=middle):
                    self.assertEqual(
                        f'Connection closed by {safe}, {masked}, <redacted>; retry <redacted>',
                        get_path_free_text(f'Connection closed by {first}, {middle}, edge9; retry edge9'),
                    )
        for field in ('host=relay.lan', 'user=sam'):
            with self.subTest(field=field):
                self.assertEqual(
                    'Connection closed by <redacted>, <redacted>, public.example',
                    get_path_free_text(f'Connection closed by vault.lan, {field}, public.example'),
                )

    def test_3595_status_values_preserve_diagnostics_and_hide_host_labels(self):
        prefix = 'Connection closed by peer '
        for status, expected, repeat in (
            ('error: connection reset', 'error: connection reset', ''),
            ('v2.7: ok-ish', 'v2.7: ok-ish', ''),
            ('edge8: 404', '<redacted>: 404', ' edge8'),
            ('stage2: blocked', '<redacted>: blocked', ' stage2'),
            ('timed out, CLOSED', 'timed out, CLOSED', ''),
            ('OpenSSH9, TCP4, ECONNRESET', 'OpenSSH9, TCP4, ECONNRESET', ''),
        ):
            with self.subTest(status=status):
                message = f'{prefix}vault.lan, {status}, archive.lan; retry archive.lan{repeat}'
                safe = f'{prefix}<redacted>, {expected}, <redacted>; retry <redacted>'
                self.assertEqual(safe + (' <redacted>' if repeat else ''), get_path_free_text(message))

    def test_3595_traceback_keeps_host_repeats_private_across_message_lines(self):
        for newline in ('\n', '\r\n'):
            with self.subTest(newline=newline):
                message = 'Connection closed by user qa-user vault.lan, relay.invalid' + newline + 'retry relay.invalid'
                first = 'Connection closed by user <redacted> <redacted>, <redacted>'
                expected = first + newline + 'retry <redacted>'
                self.assertEqual(expected, get_path_free_text(message))
                self.assertEqual(f'RuntimeError ({first})', get_safe_error(RuntimeError(message)))
                self.assertEqual(f'RuntimeError: {expected}\n', get_path_free_traceback(RuntimeError(message)))

    def test_3595_long_host_list_stops_at_the_end_of_the_line(self):
        prefix = 'x' * 280 + ' Connection closed by peer '
        for tail in (',', ',   '):
            with self.subTest(tail=tail):
                try:
                    result = get_path_free_text(prefix + 'archive.lan' + tail)
                except IndexError as error:
                    self.fail(f'List scanner read past the last separator: {error}')
                self.assertEqual(prefix + '<redacted>' + tail, result)

    def test_3595_address_and_role_endpoint_slots_continue_ssh_lists_and_repeats(self):
        three_path_cases = (
            (
                'Connection closed by alpha.example (10.0.0.1), gamma.example; retry gamma.example',
                'Connection closed by <redacted> (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by alpha.example (2001:db8::1), gamma.example; retry gamma.example',
                'Connection closed by <redacted> (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by alpha.example (10.0.0.1) port 22, gamma.example; retry gamma.example',
                'Connection closed by <redacted> (<redacted>) port 22, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by alpha.example (10.0.0.1), edge9; retry edge9',
                'Connection closed by <redacted> (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection reset by alpha.example (10.0.0.1), gamma.example; retry gamma.example',
                'Connection reset by <redacted> (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by alpha.example (10.0.0.1), closed, gamma.example; retry gamma.example',
                'Connection closed by <redacted> (<redacted>), closed, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer 10.0.0.1, gamma.example; retry gamma.example',
                'Connection closed by peer <redacted>, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer 2001:db8::1, gamma.example; retry gamma.example',
                'Connection closed by peer <redacted>, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer 10.0.0.1:22, gamma.example; retry gamma.example',
                'Connection closed by peer <redacted>, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer ops@relay.example, gamma.example; retry gamma.example',
                'Connection closed by peer <redacted>, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer https://relay.example/x, gamma.example; retry gamma.example',
                'Connection closed by peer <redacted>, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by server 10.0.0.1:22, gamma.example; retry gamma.example',
                'Connection closed by server <redacted>, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer (10.0.0.1:22), gamma.example; retry gamma.example',
                'Connection closed by peer (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by (10.0.0.1:22), gamma.example; retry gamma.example',
                'Connection closed by (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer 10.0.0.1., gamma.example; retry gamma.example',
                'Connection closed by peer <redacted>., <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by alpha.example (10.0.0.1.), gamma.example; retry gamma.example',
                'Connection closed by <redacted> (<redacted>.), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by alpha.example, ops@relay.lan., gamma.example; retry gamma.example',
                'Connection closed by <redacted>, <redacted>., <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer 10.0.0.1, beta.example, edge9; retry edge9',
                'Connection closed by peer <redacted>, <redacted>, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer 10.0.0.1, edge9',
                'Connection closed by peer <redacted>, edge9',
            ),
            (
                'Connection closed by alpha.example (10.0.0.1), [2001:db8::1]http://relay.lan',
                'Connection closed by <redacted> (<redacted>), <redacted><redacted>',
            ),
            (
                'Connection closed by peer (alpha) port 22, gamma.example; retry gamma.example',
                'Connection closed by peer (<redacted>) port 22, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer (alpha), gamma.example',
                'Connection closed by peer (alpha), gamma.example',
            ),
        )
        for message, expected in three_path_cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))
                self.assertEqual(f'RuntimeError ({expected})', get_safe_error(RuntimeError(message)))
                self.assertEqual(f'RuntimeError: {expected}\n', get_path_free_traceback(RuntimeError(message)))

    def test_3595_unclosed_wrapped_slots_and_non_endpoint_markers_stop_ssh_lists(self):
        controls = (
            (
                'Connection closed by alpha.example (10.0.0.1:22, gamma.example; retry gamma.example',
                'Connection closed by <redacted> (<redacted>, gamma.example; retry gamma.example',
            ),
            (
                'Connection closed by alpha.example (10.0.0.1, gamma.example; retry gamma.example',
                'Connection closed by <redacted> (<redacted>, gamma.example; retry gamma.example',
            ),
            (
                'Connection closed by alpha.example (beta.example, gamma.example; retry gamma.example',
                'Connection closed by <redacted> (beta.example, gamma.example; retry gamma.example',
            ),
            (
                'Connection closed by peer (10.0.0.1:22, gamma.example; retry gamma.example',
                'Connection closed by peer (<redacted>, gamma.example; retry gamma.example',
            ),
            (
                'Connection closed by (10.0.0.1:22, gamma.example; retry gamma.example',
                'Connection closed by (<redacted>, gamma.example; retry gamma.example',
            ),
            (
                'Connection closed by peer host=alpha.example, gamma.example',
                'Connection closed by peer <redacted>, gamma.example',
            ),
            (
                'Connection closed by peer user=bob, gamma.example',
                'Connection closed by peer <redacted>, gamma.example',
            ),
            (
                'Connection closed by peer a.lan; Connection closed by peer 10.0.0.1, b.lan; Connection closed by peer c.lan',
                'Connection closed by peer <redacted>; Connection closed by peer <redacted>, <redacted>; Connection closed by peer <redacted>',
            ),
            (
                'Connection closed by peer host=a.lan; Connection closed by peer b.lan',
                'Connection closed by peer <redacted>; Connection closed by peer <redacted>',
            ),
            (
                'Connection closed by peer (node17.internal; Connection closed by peer b.lan',
                'Connection closed by peer (node17.internal; Connection closed by peer <redacted>',
            ),
        )
        for message, expected in controls:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))
                self.assertEqual(f'RuntimeError ({expected})', get_safe_error(RuntimeError(message)))
                self.assertEqual(f'RuntimeError: {expected}\n', get_path_free_traceback(RuntimeError(message)))

        plain_marker_boundary = (
            'Connection closed by foo.lan, bar: Connection closed by peer ECONNRESET, alpha.example, edge9'
        )
        try:
            result = get_path_free_text(plain_marker_boundary)
        except ValueError as error:
            self.fail(f'List scanner decoded a plain marker as a slot id: {error}')
        self.assertEqual(
            'Connection closed by <redacted>, bar: Connection closed by peer ECONNRESET, <redacted>, edge9',
            result,
        )

    def test_3595_scoped_ipv6_double_colon_host_count_and_long_user_boundaries(self):
        cases = (
            (
                'Connection closed by authenticating user bob fe80::1%eth0. and fe80::1%eth0',
                'Connection closed by authenticating user <redacted> <redacted>. and <redacted>',
            ),
            (
                'Connection closed by authenticating user bob box:: failed',
                'Connection closed by authenticating user <redacted> <redacted>:: failed',
            ),
            (
                'Connection closed by peer ECONNRESET, ops@relay.example, edge9',
                'Connection closed by peer ECONNRESET, <redacted>, edge9',
            ),
            (
                'x ' * 140 + 'Connection closed by user node7',
                'x ' * 140 + 'Connection closed by user <redacted>',
            ),
        )
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))
                self.assertEqual(f'RuntimeError ({expected})', get_safe_error(RuntimeError(message)))
                self.assertEqual(f'RuntimeError: {expected}\n', get_path_free_traceback(RuntimeError(message)))

    def test_3595_wrapped_url_delimiters_preserve_closing_parens_and_continue_ssh_lists(self):
        cases = (
            (
                'Connection closed by vault.example, (https://relay.example/check), archive.example; retry archive.example',
                'Connection closed by <redacted>, (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by vault.example, (https://relay.example/check ), archive.example; retry archive.example',
                'Connection closed by <redacted>, (<redacted> ), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by vault.example, ( https://relay.example/check), archive.example; retry archive.example',
                'Connection closed by <redacted>, ( <redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by vault.example, (https://relay.example/check(v2)), archive.example; retry archive.example',
                'Connection closed by <redacted>, (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by vault.example, (https://relay.example/a(b)c), archive.example; retry archive.example',
                'Connection closed by <redacted>, (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by vault.example, (https://relay.example/a)b(c)), archive.example; retry archive.example',
                'Connection closed by <redacted>, (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by vault.example, (https://relay.example/a(b(c)d)), archive.example; retry archive.example',
                'Connection closed by <redacted>, (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by vault.example, (https://relay.example/a(b(c))), archive.example; retry archive.example',
                'Connection closed by <redacted>, (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by vault.example, (https://relay.example/check), edge9; retry edge9',
                'Connection closed by <redacted>, (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer (https://relay.example/check), archive.example; retry archive.example',
                'Connection closed by peer (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer (https://relay.example/a(b)), archive.example; retry archive.example',
                'Connection closed by peer (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by server (https://relay.example/check), archive.example; retry archive.example',
                'Connection closed by server (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by (https://relay.example/check), archive.example; retry archive.example',
                'Connection closed by (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer (https://relay.example/check) port 22, archive.example; retry archive.example',
                'Connection closed by peer (<redacted>) port 22, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer (https://relay.example/check):, archive.example; retry archive.example',
                'Connection closed by peer (<redacted>):, <redacted>; retry <redacted>',
            ),
            (
                'See (https://relay.example/check).',
                'See (<redacted>).',
            ),
            (
                'See ((https://relay.example/check))',
                'See ((<redacted>))',
            ),
            (
                '(((((a://b)))))',
                '(((((<redacted>)))))',
            ),
            (
                'Connection closed by vault.example, (https://relay.example/a%20b?x=1&y=2#frag), archive.example; retry archive.example',
                'Connection closed by <redacted>, (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by vault.example, (https://relay.example/check(a&b)), archive.example; retry archive.example',
                'Connection closed by <redacted>, (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'https://relay.example/check(a%20b)',
                '<redacted>',
            ),
            (
                'Connection closed by vault.example, (https://relay.example/check); retry vault.example',
                'Connection closed by <redacted>, (<redacted>); retry <redacted>',
            ),
            (
                'Connection closed by vault.example, (https://relay.example/check, archive.example; retry archive.example',
                'Connection closed by <redacted>, (<redacted>, archive.example; retry archive.example',
            ),
            (
                'Connection closed by vault.example, (https://relay.example/check(v2), archive.example; retry archive.example',
                'Connection closed by <redacted>, (<redacted>, archive.example; retry archive.example',
            ),
            (
                'Connection closed by peer (https://relay.example/check, archive.example; retry archive.example',
                'Connection closed by peer (<redacted>, archive.example; retry archive.example',
            ),
            (
                'https://relay.example/check(v2)',
                '<redacted>',
            ),
            (
                'https://relay.example/check(v2).',
                '<redacted>',
            ),
            (
                'https://relay.example/a((b)..',
                '<redacted>',
            ),
            (
                'https://relay.example/a)X',
                '<redacted>',
            ),
            (
                'https://relay.example/aX',
                '<redacted>',
            ),
            (
                'Connection closed by vault.example, (relay.example:443), archive.example; retry archive.example',
                'Connection closed by <redacted>, (<redacted>), <redacted>; retry <redacted>',
            ),
        )
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))
                self.assertEqual(f'RuntimeError ({expected})', get_safe_error(RuntimeError(message)))
                self.assertEqual(f'RuntimeError: {expected}\n', get_path_free_traceback(RuntimeError(message)))

    def test_3595_wrapped_role_assignment_labels_stay_readable_while_endpoints_mask(self):
        cases = (
            (
                'Connection closed by peer (service.example) = blocked',
                'Connection closed by peer (service.example) = blocked',
            ),
            (
                'Connection closed by peer (service.example)=blocked',
                'Connection closed by peer (service.example)=blocked',
            ),
            (
                'Connection closed by server (region.test) = rejected, keep.example; retry keep.example',
                'Connection closed by server (region.test) = rejected, keep.example; retry keep.example',
            ),
            (
                'Connection closed by server (region.test)=rejected, keep.example; retry keep.example',
                'Connection closed by server (region.test)=rejected, keep.example; retry keep.example',
            ),
            (
                'Connection closed by (region.test) = rejected, keep.example; retry keep.example',
                'Connection closed by (region.test) = rejected, keep.example; retry keep.example',
            ),
            (
                'Connection closed by vault.example, (service.example) = blocked, keep.example; retry keep.example',
                'Connection closed by <redacted>, (service.example) = blocked, keep.example; retry keep.example',
            ),
            (
                'Connection closed by peer (198.51.100.7) = blocked, keep.example; retry keep.example',
                'Connection closed by peer (198.51.100.7) = blocked, keep.example; retry keep.example',
            ),
            (
                'Connection closed by peer (2001:db8::7) = blocked, keep.example; retry keep.example',
                'Connection closed by peer (2001:db8::7) = blocked, keep.example; retry keep.example',
            ),
            (
                'Connection closed by peer (service.example), host2.example; retry host2.example',
                'Connection closed by peer (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by server (region.test), host2.example; retry host2.example',
                'Connection closed by server (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by (region.test), host2.example; retry host2.example',
                'Connection closed by (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer (198.51.100.7), keep.example; retry keep.example',
                'Connection closed by peer (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer (2001:db8::7), keep.example; retry keep.example',
                'Connection closed by peer (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by server (203.0.113.7:2200) = rejected, keep.example; retry keep.example',
                'Connection closed by server (<redacted>) = rejected, keep.example; retry keep.example',
            ),
            (
                'Connection closed by peer (198.51.100.7:443)=blocked',
                'Connection closed by peer (<redacted>)=blocked',
            ),
            (
                'Connection closed by server ([2001:db8::7]:2200) = rejected, keep.example; retry keep.example',
                'Connection closed by server (<redacted>) = rejected, keep.example; retry keep.example',
            ),
            (
                'Connection closed by alpha.example (10.0.0.1) = blocked, keep.example; retry keep.example',
                'Connection closed by <redacted> (<redacted>) = blocked, keep.example; retry keep.example',
            ),
            (
                'Connection closed by server (https://relay.example/check) = rejected, keep.example; retry keep.example',
                'Connection closed by server (<redacted>) = rejected, keep.example; retry keep.example',
            ),
        )
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))
                self.assertEqual(f'RuntimeError ({expected})', get_safe_error(RuntimeError(message)))
                self.assertEqual(f'RuntimeError: {expected}\n', get_path_free_traceback(RuntimeError(message)))

        tab_message = 'Connection closed by peer (service.example)\t= blocked'
        self.assertEqual(tab_message, get_path_free_text(tab_message))
        self.assertEqual(
            'RuntimeError (Connection closed by peer (service.example) = blocked)',
            get_safe_error(RuntimeError(tab_message)),
        )
        self.assertEqual(f'RuntimeError: {tab_message}\n', get_path_free_traceback(RuntimeError(tab_message)))

    def test_3595_host_suffix_runs_preserve_punctuation_and_login_boundaries(self):
        for char in ('.', ']'):
            large_suffix = char * 320_000
            started = time.process_time()
            stripped = atofe_ssh_redaction._strip_host_suffix('cache.example' + large_suffix)
            strip_elapsed = time.process_time() - started

            suffix = char * 40_000
            started = time.process_time()
            result = get_path_free_text('Connection closed by peer cache.example' + suffix)
            elapsed = time.process_time() - started
            with self.subTest(char=char):
                self.assertEqual('cache.example', stripped)
                self.assertLess(strip_elapsed, 0.25)
                self.assertIsNotNone(atofe_redaction_patterns._LOG_TOKEN.fullmatch(suffix))
                self.assertEqual('Connection closed by peer <redacted>' + suffix, result)
                self.assertLess(elapsed, 0.5)
        dot_suffix = '.' * 40_000
        started = time.process_time()
        bare_result = get_path_free_text('Connection closed by cache.example' + dot_suffix)
        bare_elapsed = time.process_time() - started
        self.assertEqual('Connection closed by <redacted>' + dot_suffix, bare_result)
        self.assertLess(bare_elapsed, 0.5)
        self.assertEqual(']]<redacted>', get_path_free_text(']]..reader@cache.example'))

    def test_3595_colon_and_suffix_slot_continuations_and_user_hosts(self):
        script_path = Path(__file__).resolve().parent.parent / 'review_script.py'

        def format_via_review_cli_hook(message):
            original_hook = sys.excepthook
            original_import = builtins.__import__

            def synthetic_import(name, globals=None, locals=None, fromlist=(), level=0):
                if name == 'core' and globals and Path(globals.get('__file__', '')).name == 'review_script.py':
                    raise RuntimeError(message)
                return original_import(name, globals, locals, fromlist, level)

            destination = io.StringIO()
            with tempfile.TemporaryDirectory() as tmp:
                startup_log = Path(tmp, 'startup.log')
                with mock.patch.dict(os.environ, {review_startup.ENV_PATH: str(startup_log)}):
                    with mock.patch.object(builtins, '__import__', synthetic_import):
                        try:
                            runpy.run_path(str(script_path), run_name='__main__')
                        except RuntimeError as error:
                            with contextlib.redirect_stderr(destination):
                                sys.excepthook(type(error), error, error.__traceback__)
                        finally:
                            sys.excepthook = original_hook
                            review_startup.CURRENT.set(None)
            return destination.getvalue().splitlines()[-1]

        cases = (
            # Bug #1: bare SSH slots with colon or leading-dot suffix still scan continuations.
            (
                'Connection closed by edge8: , archive.example.org; retry archive.example.org',
                'Connection closed by <redacted>: , <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by edge8: , archive.example.org; retry edge8; retry archive.example.org',
                'Connection closed by <redacted>: , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by cache.example: , archive.example.org; retry archive.example.org',
                'Connection closed by <redacted>: , <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by cache.example. , archive.example.org; retry archive.example.org',
                'Connection closed by <redacted>. , <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by cache.example:. , archive.example.org; retry cache.example; retry archive.example.org',
                'Connection closed by <redacted>:. , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by cache.example.. , archive.example.org; retry cache.example; retry archive.example.org',
                'Connection closed by <redacted>.. , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by edge8: , TLS1.3, (edge.invalid) port 2022, archive.example.org; retry archive.example.org',
                'Connection closed by <redacted>: , TLS1.3, (<redacted>) port 2022, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by cache.example: port 2022, archive.example.org; retry archive.example.org',
                'Connection closed by <redacted>: port 2022, <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by cache.example:22. , archive.example.org; retry archive.example.org',
                'Connection closed by <redacted>. , <redacted>; retry <redacted>',
            ),
            (
                'Connection reset by edge8: , archive.example.org; retry edge8; retry archive.example.org',
                'Connection reset by <redacted>: , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by (cache.example) , archive.example.org; retry cache.example; retry archive.example.org',
                'Connection closed by (<redacted>) , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by (cache.example:) , archive.example.org; retry archive.example.org',
                'Connection closed by (<redacted>:) , <redacted>; retry <redacted>',
            ),
            (
                "Connection closed by 'cache.example', archive.example.org; retry archive.example.org",
                'Connection closed by <redacted>, <redacted>; retry <redacted>',
            ),
            # Bug #2: user + colon/suffix/paren host and sibling SSH forms redact all hosts and repeats.
            (
                'Connection closed by user qa-user cache.example: , archive.example.org; retry archive.example.org',
                'Connection closed by user <redacted> <redacted>: , <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by user qa7 cache.example: , archive.example.org; retry qa7; retry cache.example; retry archive.example.org',
                'Connection closed by user <redacted> <redacted>: , <redacted>; retry <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by user qa-user edge8: , archive.example.org; retry edge8; retry archive.example.org',
                'Connection closed by user <redacted> <redacted>: , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by user qa-user cache.example. , archive.example.org; retry cache.example; retry archive.example.org',
                'Connection closed by user <redacted> <redacted>. , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by user qa-user edge8:: , archive.example.org; retry edge8; retry archive.example.org',
                'Connection closed by user <redacted> <redacted>:: , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by user qa-user [2001:db8::1]: , archive.example.org; retry 2001:db8::1; retry archive.example.org',
                'Connection closed by user <redacted> <redacted>: , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by user qa-user @alpha: , archive.example.org; retry alpha; retry archive.example.org',
                'Connection closed by user <redacted> <redacted>: , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by user qa-user cache.example: port 2022, TLS1.3, (edge.invalid), archive.example.org; retry archive.example.org',
                'Connection closed by user <redacted> <redacted>: port 2022, TLS1.3, (<redacted>), <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by user qa-user (cache.example) , archive.example.org; retry cache.example; retry archive.example.org',
                'Connection closed by user <redacted> (<redacted>) , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by user cache.example: , archive.example.org; retry cache.example; retry archive.example.org',
                'Connection closed by user <redacted>: , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by user edge8: , archive.example.org; retry edge8; retry archive.example.org',
                'Connection closed by user <redacted>: , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection reset by user qa-user cache.example: , archive.example.org; retry archive.example.org',
                'Connection reset by user <redacted> <redacted>: , <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by peer cache.example: , archive.example.org; retry cache.example; retry archive.example.org',
                'Connection closed by peer <redacted>: , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by remote cache.example: , archive.example.org; retry cache.example; retry archive.example.org',
                'Connection closed by <redacted> <redacted>: , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by authenticating user qa-user cache.example: , archive.example.org; retry cache.example; retry archive.example.org',
                'Connection closed by authenticating user <redacted> <redacted>: , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by invalid user qa-user from edge8: , archive.example.org; retry edge8; retry archive.example.org',
                'Connection closed by invalid user <redacted> from <redacted>: , <redacted>; retry <redacted>; retry <redacted>',
            ),
            (
                'Connection closed by user qa-user cache.example: , OpenSSH9, TCP4, ECONNRESET, v1.2: ok, ::, :, archive.example.org; retry archive.example.org',
                'Connection closed by user <redacted> <redacted>: , OpenSSH9, TCP4, ECONNRESET, v1.2: ok, ::, :, <redacted>; retry <redacted>',
            ),
            # Controls: clause terminators, colon labels, diagnostics, and quoted keywords stay intact.
            (
                'Connection closed by cache.example; , later.example',
                'Connection closed by <redacted>; , later.example',
            ),
            (
                'Connection closed by cache.example.; , later.example',
                'Connection closed by <redacted>.; , later.example',
            ),
            (
                'Connection closed by cache.example! , later.example',
                'Connection closed by <redacted>! , later.example',
            ),
            (
                'Connection closed by cache.example? , later.example',
                'Connection closed by <redacted>? , later.example',
            ),
            (
                'Connection closed by user: timeout',
                'Connection closed by user: timeout',
            ),
            (
                'Connection closed by user: cancelled',
                'Connection closed by user: cancelled',
            ),
            (
                'Connection closed by user v1.2: ok',
                'Connection closed by <redacted> v1.2: ok',
            ),
            (
                'Connection closed by user qa-user v1.2: ok',
                'Connection closed by <redacted> qa-user v1.2: ok',
            ),
            (
                'Connection closed by user qa-user reason: timeout',
                'Connection closed by <redacted> qa-user reason: timeout',
            ),
            (
                'Connection closed by user qa-user ECONNRESET: peer',
                'Connection closed by <redacted> qa-user ECONNRESET: peer',
            ),
            (
                'Connection closed by user TLS1.3',
                'Connection closed by <redacted> TLS1.3',
            ),
            (
                'Connection closed by user ECONNRESET port 2022',
                'Connection closed by <redacted> ECONNRESET port 2022',
            ),
            (
                'Connection closed by remote ECONNRESET port 2022',
                'Connection closed by <redacted> ECONNRESET port 2022',
            ),
            (
                'Connection closed by user qa-user cache.example = 1',
                'Connection closed by <redacted> qa-user cache.example = 1',
            ),
            (
                'Connection closed by (TLS1.3)',
                'Connection closed by (TLS1.3)',
            ),
            (
                'Connection closed by (node8)',
                'Connection closed by (node8)',
            ),
            (
                'Connection closed by peer reason: timeout',
                'Connection closed by peer reason: timeout',
            ),
            (
                'Connection closed by peer reason::',
                'Connection closed by peer reason::',
            ),
            (
                'Connection closed by invalid user qa-user reason: timeout',
                'Connection closed by invalid user <redacted> reason: timeout',
            ),
            (
                'Connection closed by invalid user qa-user v1.2: ok',
                'Connection closed by invalid user <redacted> v1.2: ok',
            ),
            (
                "Connection closed by 'user' during startup",
                'Connection closed by <redacted> during startup',
            ),
        )
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))
                self.assertEqual(f'RuntimeError ({expected})', get_safe_error(RuntimeError(message)))
                self.assertEqual(f'RuntimeError: {expected}', format_via_review_cli_hook(message))

    def test_3595_ssh_survivor_hardening_guards(self):
        # Compressed IPv6 ending with login prefix and trailing punctuation (end=11, bit 1 set).
        self.assertEqual('ops@2001:db::', atofe_ssh_redaction._strip_host_suffix('ops@2001:db::.'))
        self.assertEqual('2001:db8::', atofe_ssh_redaction._strip_host_suffix('2001:db8:::'))
        self.assertEqual('[notahost', atofe_ssh_redaction._strip_host_suffix('[notahost.'))
        self.assertEqual('[2001:db8::1]', atofe_ssh_redaction._strip_host_suffix('[2001:db8::1]]'))
        self.assertEqual('[2001:db8::1]:22', atofe_ssh_redaction._strip_host_suffix('[2001:db8::1]:22.'))
        self.assertEqual('z8', atofe_ssh_redaction._strip_host_suffix('z8]'))
        self.assertEqual(
            'Connection closed by user <redacted> <redacted>.; retry <redacted>',
            get_path_free_text('Connection closed by user qa-user @2001:db8:a::.; retry 2001:db8:a::'),
        )
        with self.assertRaises(TypeError):
            atofe_ssh_redaction._has_host_evidence('edge8', False)

        # Separator, unclosed-paren, multi-role, diagnostic-start, and non-count guards.
        for message, expected in (
            (
                'Connection closed by peer cache.example X archive.example.org',
                'Connection closed by peer <redacted> X archive.example.org',
            ),
            (
                'Connection closed by user qa-user cache.example, (, archive.example.org)',
                'Connection closed by user <redacted> <redacted>, (, archive.example.org)',
            ),
            (
                'Connection closed by user qa-user cache.example, (unclosed.example, next.example',
                'Connection closed by user <redacted> <redacted>, (unclosed.example, next.example',
            ),
            (
                'Connection closed by peer a.lan; Connection reset by server TLS1.3',
                'Connection closed by peer <redacted>; Connection reset by server TLS1.3',
            ),
            (
                'Connection closed by peer TLS1.3, a.lan, b.lan, z8',
                'Connection closed by peer TLS1.3, <redacted>, <redacted>, <redacted>',
            ),
            (
                'Connection closed by peer (node8)',
                'Connection closed by peer (node8)',
            ),
            (
                'Connection closed by peer code42',
                'Connection closed by peer code42',
            ),
            (
                'Connection closed by peer during startup; Connection reset by server a.lan',
                'Connection closed by peer during startup; Connection reset by server <redacted>',
            ),
            (
                'Connection closed by peer : port 22',
                'Connection closed by peer : port 22',
            ),
            (
                "Connecting to '2' workers (atlas.internal)",
                'Connecting to <redacted> workers (atlas.internal)',
            ),
            (
                'Connecting to 2: workers (atlas.internal)',
                'Connecting to <redacted>: workers (atlas.internal)',
            ),
            (
                'Connecting to 2. workers (atlas.internal)',
                'Connecting to <redacted>. workers (atlas.internal)',
            ),
            (
                'Connecting to 2 workers (:) port 22',
                'Connecting to 2 workers (:) port 22',
            ),
            (
                'Connection closed by user qa-user (cache.example',
                'Connection closed by <redacted> qa-user (cache.example',
            ),
            (
                'Connection closed by (cache.example',
                'Connection closed by (cache.example',
            ),
            (
                'Connection closed by user qa-user cache.example, v1.2:: ok, archive.example.org',
                'Connection closed by user <redacted> <redacted>, v1.2:: ok, archive.example.org',
            ),
            (
                'Connection closed by peer [preauth]',
                'Connection closed by peer [preauth]',
            ),
            (
                'Connection closed by peer reason: port 22',
                'Connection closed by peer reason: port 22',
            ),
            (
                "Connection closed by 'user' qa-user cache.example",
                'Connection closed by <redacted> qa-user cache.example',
            ),
            (
                'Connection closed by remote code42',
                'Connection closed by <redacted> code42',
            ),
            (
                'Connection closed by peer [2001:db8::1]:22.; retry 2001:db8::1',
                'Connection closed by peer <redacted>.; retry <redacted>',
            ),
            (
                'Connection closed by invalid user alice ::',
                'Connection closed by invalid user <redacted> ::',
            ),
            (
                'Connection closed by peer :, archive.example.org',
                'Connection closed by peer :, <redacted>',
            ),
            (
                'Connection closed by user ( cache.example ) archive.example.org',
                'Connection closed by <redacted> ( <redacted> ) <redacted>',
            ),
        ):
            with self.subTest(message=message):
                self.assertEqual(expected, get_path_free_text(message))

    def test_3595_established_list_short_hosts_punctuation_hyphens_and_diagnostics(self):
        stem = 'Connection closed by user qa-user cache.example, relay.invalid, '
        safe = 'Connection closed by user <redacted> <redacted>, <redacted>, '

        for token, masked, repeat in (
            ('z8.', '<redacted>.', 'z8.'),
            ('z8..', '<redacted>..', 'z8'),
            ('z8]', '<redacted>]', 'z8'),
            ('z8].', '<redacted>].', 'z8'),
            ('z8:', '<redacted>:', 'z8'),
            ('EDGE8', '<redacted>', 'edge8'),
            ('EAST16', '<redacted>', 'EAST16'),
            ('EUWEST2', '<redacted>', 'euwest2'),
            ('ELB01', '<redacted>', 'ELB01'),
            ('EXCH1', '<redacted>', 'EXCH1'),
            ('node-8::', '<redacted>::', 'node-8'),
            ('node--8', '<redacted>', 'node--8'),
            ('node-8', '<redacted>', 'node-8'),
            ('node-8.', '<redacted>.', 'node-8.'),
            ('srv-2', '<redacted>', 'srv-2'),
            ('app-01.', '<redacted>.', 'app-01'),
            ('e8', '<redacted>', 'e8'),
            ('E8', '<redacted>', 'E8'),
            ('e104', '<redacted>', 'e104'),
            ('edge1', '<redacted>', 'edge1'),
            ('[2001:db8::1]', '<redacted>', '2001:db8::1'),
            ('2001:db8::', '<redacted>', '2001:db8::'),
        ):
            message = f'{stem}{token}; retry {repeat}'
            expected_repeat = '<redacted>.' if repeat.endswith('.') else '<redacted>'
            expected = f'{safe}{masked}; retry {expected_repeat}'
            with self.subTest(kind='short-host', token=token):
                self.assertEqual(expected, get_path_free_text(message))
                self.assertEqual(f'RuntimeError ({expected})', get_safe_error(RuntimeError(message)))

        # Non-hostname punctuation-only, numeric-only, or malformed hyphen tokens stay readable.
        for non_host in ('10-20', '22', 'retry', 'node8-', '-node8', 'node_8', 'ops-team'):
            with self.subTest(kind='non-host', token=non_host):
                self.assertEqual(safe + non_host, get_path_free_text(stem + non_host))
        self.assertEqual(
            'Connection closed by user <redacted> <redacted>,.',
            get_path_free_text('Connection closed by user qa-user cache.example,.'),
        )

        # Standard transport, protocol, and socket diagnostics stay visible even in established lists.
        diagnostics = (
            'OpenSSH9',
            'TCP4',
            'UDP6',
            'QUIC1',
            'IPv4',
            'IPv6',
            'E2BIG',
            'errno104',
            'error104',
            'ETIMEDOUT port 22',
            'ECONNRESET port 2022',
            'WSA10054',
            'WSA10054.',
            'wsa-10054',
            'SFTP3',
            'SSH2',
            'SSHv2',
            'TLS1.3',
            'TLS1.3.',
            'TLSv1.2',
            'SSL3',
            'SSLv3',
            'HTTP2',
            'SOCK5',
            'SOCKS5',
            'ERR104',
            'err104',
            'err-104',
            'errno-104',
            'error-10054',
            'ECONNRESET',
            'EAI2',
            'E104',
            'v1.2.3',
        )
        for detail in diagnostics:
            with self.subTest(kind='diagnostic', detail=detail):
                self.assertEqual(safe + detail, get_path_free_text(stem + detail))
                self.assertEqual(
                    f'RuntimeError ({safe}{detail})',
                    get_safe_error(RuntimeError(stem + detail)),
                )
        # Tightly attached diagnostics (including trailing period) also stay readable.
        for detail in ('TLS1.3.', 'WSA10054', 'SFTP3', 'ECONNRESET', 'EPIPE', 'EINVAL'):
            with self.subTest(kind='tight-diagnostic', detail=detail):
                self.assertEqual(
                    f'Connection closed by user <redacted> <redacted>,{detail}',
                    get_path_free_text(f'Connection closed by user qa-user cache.example,{detail}'),
                )
        # Diagnostics between hosts do not block masking a later short hyphenated/dotted host.
        self.assertEqual(
            'Connection closed by user <redacted> <redacted>, SFTP3, <redacted>, <redacted>.; retry <redacted>.',
            get_path_free_text(
                'Connection closed by user qa-user cache.example, SFTP3, relay.invalid, node-8.; retry node-8.'
            ),
        )

    def test_3595_group_frame_prefixes_restore_only_header_filenames(self):
        # Exercise Python's group layout even on 3.10.
        for prefix in ('  |   ', '  | |   ', '      |   '):
            frame = SimpleNamespace(filename='/private-fixture/child.py')

            def formatted(prefix=prefix, frame=frame):
                yield f'{prefix}File "{frame.filename}", line 7, in child\n{prefix}  return total / count\n'
                # A raw header can name a file already seen in a tokenized frame.
                yield f'{prefix}File "/private-fixture/child.py", line 8, in child\n'
                yield 'ValueError: bad input\n  |   File "/private-message/fake.py", line 90\n'

            group = SimpleNamespace(stack=[frame], __cause__=None, __context__=None, format=formatted)
            with self.subTest(prefix=prefix), mock.patch.object(
                    review_startup.traceback.TracebackException, 'from_exception', return_value=group):
                rendered = get_path_free_traceback(RuntimeError('group'))
                self.assertIn(f'{prefix}File "child.py", line 7, in child\n{prefix}  return total / count\n', rendered)
                self.assertIn(f'{prefix}File "child.py", line 8, in child\n', rendered)
                self.assertNotIn('private-', rendered)
                self.assertNotIn('\x00', rendered)

        if sys.version_info >= (3, 11):
            with tempfile.TemporaryDirectory(prefix='private-fixture') as directory:
                path = Path(directory, 'child.py')
                source = 'raise ValueError("inner")  # File "/private-source/fake.py", line 88'
                path.write_text(source, encoding='utf-8')
                try:
                    exec(compile(source, str(path), 'exec'), {})
                except ValueError as error:
                    child = error
                group_type = builtins.ExceptionGroup
                rendered = get_path_free_traceback(group_type('outer', [child, group_type('inner', [child])]))
                self.assertEqual(2, rendered.count('File "child.py", line 1'))
                self.assertEqual(2, rendered.count('raise ValueError("inner")'))
                self.assertNotIn('private-', rendered)
                self.assertNotIn('\x00', rendered)

    def test_3595_traceback_keeps_distinct_same_basename_frames_and_compacts_recursion(self):
        def stop():
            raise ValueError('synthetic failure at end of distinct calls')

        # 5 distinct directories sharing basename/function/line must not collapse.
        with tempfile.TemporaryDirectory() as tmp:
            next_call = stop
            for number in reversed(range(1, 6)):
                path = Path(tmp, f'private_dir_{number}', 'worker.py')
                path.parent.mkdir()
                name = f'branch_{number}'
                code = f'def invoke():\n    return {name}()\n'
                path.write_text(code, encoding='utf-8')
                env = {name: next_call}
                exec(compile(code, str(path), 'exec'), env)
                next_call = env['invoke']
            try:
                next_call()
            except ValueError as error:
                distinct_trace = get_path_free_traceback(error)

        for number in range(1, 6):
            self.assertIn(f'return branch_{number}()', distinct_trace)
            self.assertNotIn(f'private_dir_{number}', distinct_trace)
        self.assertEqual(5, distinct_trace.count('File "worker.py", line 2, in invoke'))
        self.assertNotIn('Previous line repeated', distinct_trace)

        # Genuine recursion (same file/line/name repeating 5 times) must still compact cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'private_recursive_dir', 'worker.py')
            path.parent.mkdir()
            code = (
                'def recurse(n):\n'
                '    if n <= 1:\n'
                '        raise ValueError("recursion bottom")\n'
                '    return recurse(n - 1)\n'
            )
            path.write_text(code, encoding='utf-8')
            env = {}
            exec(compile(code, str(path), 'exec'), env)
            try:
                env['recurse'](6)
            except ValueError as error:
                recursive_trace = get_path_free_traceback(error)

        self.assertEqual(3, recursive_trace.count('File "worker.py", line 4, in recurse'))
        self.assertIn('[Previous line repeated 2 more times]', recursive_trace)
        self.assertNotIn('private_recursive_dir', recursive_trace)

        # Forged frame headers in distinct dirs still stay separate and never leak directories.
        next_call = stop
        for number in reversed(range(1, 6)):
            forged = f'/home/private_{number}", line 88\nhidden/worker.py'
            name = f'branch_{number}'
            code = f'def invoke():\n    return {name}()\n'
            env = {name: next_call}
            exec(compile(code, forged, 'exec'), env)
            next_call = env['invoke']
        try:
            next_call()
        except ValueError as error:
            forged_distinct_trace = get_path_free_traceback(error)
        self.assertEqual(5, forged_distinct_trace.count('File "worker.py", line 2, in invoke'))
        self.assertNotIn('Previous line repeated', forged_distinct_trace)
        self.assertNotIn('private_', forged_distinct_trace)
        self.assertNotIn('hidden/', forged_distinct_trace)
        self.assertNotIn('line 88', forged_distinct_trace)

    def test_3256_curly_quoted_hosts_are_redacted(self):
        cases = [
            ('Connection to \u2018atlas\u2019 failed',
             'Connection to <redacted> failed'),
            ('Connection to \u201catlas\u201d failed',
             'Connection to <redacted> failed'),
            ('Connection to \u2018atlas\u2019 failed; retry atlas',
             'Connection to <redacted> failed; retry <redacted>'),
            ('Failed to resolve \u2018nodezq7.lan\u2019',
             'Failed to resolve <redacted>'),
            # Controls: curly-quoted paths and multi-word prose stay handled by path/prose rules.
            ('Connection to \u2018/srv/Zq7Secret/file.py\u2019 failed',
             'Connection to file.py\u2019 failed'),
            ('Connection to \u2018the server\u2019 failed',
             'Connection to \u2018the server\u2019 failed'),
            ('Connection to host \u201c42\u201d/',
             'Connection to host <redacted>'),
            ('host=\u201c42\u201d/sub',
             '<redacted>'),
            ('Connection to host \u201842\u2019/',
             'Connection to host <redacted>'),
            ('host=\u201842\u2019/sub',
             '<redacted>'),
            ('user=\u2018O\u2019Brien\u2019',
             '<redacted>'),
            ('user=\u2018O\u2019Brien Jr\u2019',
             '<redacted>'),
            ('user=\u2018O\u2019Brien',
             '<redacted>'),
            ('host=\u2018atlas\u2019.internal',
             '<redacted>'),
            ('host=\u201catlas\u201d.lan',
             '<redacted>'),
            ('host=\u201catlas\u201dsecret',
             '<redacted>'),
            ('user=\u2018alice\u2019bob',
             '<redacted>'),
            ('Closed by host: \u2018timeout\u2019',
             'Closed by <redacted>'),
            ('Closed by host: \u201ctimeout\u201d',
             'Closed by <redacted>'),
        ]
        for line, expected in cases:
            with self.subTest(line=line):
                self.assertEqual(expected, get_path_free_text(line))

    def test_3256_dotted_host_after_user_is_redacted(self):
        cases = [
            ('Connection closed by user nodezq7.lan.',
             'Connection closed by user <redacted>.'),
            ('Connection reset by user nodezq7.lan!; retry nodezq7.lan',
             'Connection reset by user <redacted>!; retry <redacted>'),
            ('Connection closed by user node1.lan; Connection closed by user node2.lan',
             'Connection closed by user <redacted>; Connection closed by user <redacted>'),
            # Controls: prose after user stays readable; non-host labels stay unchanged.
            ('Connection closed by user during startup',
             'Connection closed by user during startup'),
            ('Connection closed by user v1.2: ok',
             'Connection closed by <redacted> v1.2: ok'),
            ('Connection closed by user error: denied',
             'Connection closed by <redacted> error: denied'),
            ('Connection closed by user a.b = 1',
             'Connection closed by <redacted> a.b = 1'),
            ('Connection closed by user alice @atlas.lan; retry atlas.lan',
             'Connection closed by user <redacted> <redacted>; retry <redacted>'),
            ('Connection closed by user alice error: denied',
             'Connection closed by <redacted> alice error: denied'),
            ('Connection closed by user alice 10.0.0.1; Connection closed by user bob 10.0.0.2',
             'Connection closed by user <redacted> <redacted>; Connection closed by user <redacted> <redacted>'),
            ('Connection closed by user.',
             'Connection closed by user.'),
            ('Connection closed by user n\u00f6de2 host: 2001:db8::7',
             'Connection closed by <redacted> n\u00f6de2 <redacted>'),
        ]
        for line, expected in cases:
            with self.subTest(line=line):
                self.assertEqual(expected, get_path_free_text(line))

    def test_3256_host_after_closing_paren_or_comma_is_redacted(self):
        cases = [
            ('Connection closed by user)zq7',
             'Connection closed by <redacted>)<redacted>'),
            ('Connection closed by user)atlas!; retry atlas',
             'Connection closed by <redacted>)<redacted>!; retry <redacted>'),
            ('Connection closed by user)atlas.',
             'Connection closed by <redacted>)<redacted>.'),
            ('Connection closed by user,zq7 host=atlas',
             'Connection closed by <redacted>,<redacted> <redacted>'),
            ('Connection closed by user)atlas; Connection closed by host1)beta',
             'Connection closed by <redacted>)<redacted>; Connection closed by <redacted>)<redacted>'),
            ('Connection closed by user)@atlas.lan; retry atlas.lan',
             'Connection closed by <redacted>)<redacted>; retry <redacted>'),
            ('Connection closed by user',
             'Connection closed by user'),
            ('Connection closed by user)error: denied',
             'Connection closed by <redacted>)error: denied'),
            ('Connection closed by user,port = 22',
             'Connection closed by <redacted>,port = 22'),
            ('Connection closed by invalid user zq7,atlas7 port 22',
             'Connection closed by invalid user <redacted>,<redacted> port 22'),
            ('Connection closed by invalid user zq7,atlas7 port 22; retry atlas7',
             'Connection closed by invalid user <redacted>,<redacted> port 22; retry <redacted>'),
            ('Connection closed by invalid user zq7)atlas7 port 22',
             'Connection closed by invalid user <redacted>)<redacted> port 22'),
            # Controls: key=value or port after comma is not over-redacted.
            ('Connection closed by invalid user zq7,port=22',
             'Connection closed by invalid user <redacted>,port=22'),
            ('Connection closed by invalid user zq7,port = 22',
             'Connection closed by invalid user <redacted>,port = 22'),
            ('Connection closed by invalid user zq7, error: denied',
             'Connection closed by invalid user <redacted>, error: denied'),
        ]
        for line, expected in cases:
            with self.subTest(line=line):
                self.assertEqual(expected, get_path_free_text(line))

    def test_3256_parenthesized_address_after_count_is_redacted(self):
        cases = [
            ('Connecting to 2 workers (10.0.7.7)',
             'Connecting to 2 workers (<redacted>)'),
            ('Connecting to 1 worker (10.0.7.7); retry 10.0.7.7',
             'Connecting to 1 worker (<redacted>); retry <redacted>'),
            ('Connecting to 1 worker(10.0.7.7)',
             'Connecting to <redacted> worker(<redacted>)'),
            ('Connecting to alpha1 (10.0.7.7)',
             'Connecting to <redacted> (<redacted>)'),
            ('Connection closed by peer 10.0.7.7',
             'Connection closed by peer <redacted>'),
            ('Connection refused by 3 hosts (2001:db8::7)',
             'Connection refused by 3 hosts (<redacted>)'),
            # Controls: non-IP parenthesized text and unrelated parenthesized versions stay readable.
            ('Connecting to 2 nodes (retry)',
             'Connecting to 2 nodes (retry)'),
            ('Connecting to alpha1, version (1.2.3.4)',
             'Connecting to <redacted>, version (1.2.3.4)'),
            ('App (10.0.7.7)',
             'App (10.0.7.7)'),
            ('App version (1.2.3.4)',
             'App version (1.2.3.4)'),
            ('host=atlas.lan version (1.2.3.4)\nApp 1.2.3.4 ready',
             '<redacted> version (1.2.3.4)\nApp 1.2.3.4 ready'),
            ('Connecting to alpha1 version (1.2.3.4)',
             'Connecting to <redacted> version (1.2.3.4)'),
            ('alice@atlas.lan build (1.2.3.4)',
             '<redacted> build (1.2.3.4)'),
            ('atlas.lan:443 release (1.2.3.4)',
             '<redacted> release (1.2.3.4)'),
            ('Connecting to 2 version (1.2.3.4)',
             'Connecting to <redacted> version (1.2.3.4)'),
            ("Connecting to '2' workers (1.2.3.4)",
             'Connecting to <redacted> workers (1.2.3.4)'),
            ('Connecting to 2: workers (1.2.3.4)',
             'Connecting to <redacted>: workers (1.2.3.4)'),
            ('Connecting to 2. workers (1.2.3.4)',
             'Connecting to <redacted>. workers (1.2.3.4)'),
        ]
        for line, expected in cases:
            with self.subTest(line=line):
                self.assertEqual(expected, get_path_free_text(line))

    def test_3257_long_adversarial_lines_stay_fast_and_linear(self):
        cases = [
            ('conn_hyphen', 'Connection to ' + 'a-' * 50000 + 'b'),
            ('invalid_user_dots', 'Connection closed by invalid user zq7 ' + 'a.' * 50000 + "'"),
            ('resolve_unclosed', "Failed to resolve '" + 'a-' * 50000 + 'b'),
            ('many_hosts', ' '.join(f'host=h{i}.x' for i in range(9000))),
        ]
        for name, line in cases:
            with self.subTest(case=name):
                started = time.perf_counter()
                out = get_path_free_text(line)
                elapsed = time.perf_counter() - started
                self.assertLess(elapsed, 2.0, f'{name} took {elapsed:.3f}s on 100 KB line')
                if name == 'many_hosts':
                    self.assertNotIn('h0.x', out)
                    self.assertNotIn('h8999.x', out)
        # Verify URL redaction still works after digit-hyphen or dotted scheme boundaries.
        self.assertEqual('1-<redacted>', get_path_free_text('1-http://example.invalid/a'))
        self.assertEqual('<redacted>', get_path_free_text('prefix.https://example.invalid/b'))

    def test_3257_periodic_dotted_hosts_stay_linear(self):
        def check_path(prefix, *, present):
            host = prefix + ('1' if present else 'b')
            text = prefix * 5
            expected = '<redacted>.' if present else text
            self.assertEqual('<redacted> ' + expected, get_path_free_text('host=' + host + ' ' + text))

        def check_token(prefix, *, present):
            token = prefix + ('a' if present else 'b')
            text = prefix * 5
            expected = '<redacted>.' if present else text
            self.assertEqual(expected, redact_known_tokens(text, [token]))

        # Count CPU work, excluding scheduler delays and unrelated garbage collection.
        # Grow both the token and the text so rescanning each dotted suffix costs O(n²).
        for name, check, unit in (
            ('periodic_2k_absent', partial(check_path, present=False), '1.'),
            ('periodic_2k_present', partial(check_path, present=True), '1.'),
            ('tok_absent', partial(check_token, present=False), 'a.'),
            ('tok_present', partial(check_token, present=True), 'a.'),
        ):
            with self.subTest(case=name):
                self.assertLess(get_cpu_seconds(partial(check, unit * 2000)), 0.25)
                assert_linear_time(self, check, unit.__mul__, 2000)
        with self.subTest(case='periodic_3k_absent'):
            self.assertLess(get_cpu_seconds(partial(check_path, '1.' * 3000, present=False)), 0.25)

    def test_3262_traceback_redacts_folder_containing_newline(self):
        code = compile('raise RuntimeError("boom")', '/srv/Zq7Private\nHiddenFolder/Zq7Secret.py', 'exec')
        try:
            exec(code, {})
        except RuntimeError as error:
            rendered = get_path_free_traceback(error)
        self.assertNotIn('Zq7Private', rendered)
        self.assertNotIn('HiddenFolder', rendered)
        self.assertIn('File "Zq7Secret.py", line 1, in <module>', rendered)

    def test_3262_traceback_redacts_filename_with_newline_and_preserves_source(self):
        # Filename itself containing a newline becomes <redacted>.
        code = compile('raise ValueError("bad")', '/srv/Zq7Private/Zq7Secret\nEvil.py', 'exec')
        try:
            exec(code, {})
        except ValueError as error:
            rendered = get_path_free_traceback(error)
        self.assertNotIn('Zq7Private', rendered)
        self.assertNotIn('Zq7Secret', rendered)
        self.assertNotIn('Evil.py', rendered)
        self.assertIn('File "<redacted>", line 1, in <module>', rendered)

        # SyntaxError with a newline in the folder name still strips the folder.
        try:
            compile('def broken(:\n', '/srv/Zq7Private\nHiddenFolder/Zq7Syntax.py', 'exec')
        except SyntaxError as error:
            rendered_syntax = get_path_free_traceback(error)
        self.assertNotIn('Zq7Private', rendered_syntax)
        self.assertNotIn('HiddenFolder', rendered_syntax)
        self.assertIn('File "Zq7Syntax.py", line 1', rendered_syntax)

        # Non-greedy match stops at the real frame header, not a fake `", line 99` in source.
        fake_chunk = '  File "/srv/Zq7Private\nDir/Zq7Real.py", line 1, in <module>\n    msg = ", line 99\n'
        frame = atofe_redaction_patterns._TRACEBACK_FILE.match(fake_chunk)
        self.assertIsNotNone(frame)
        self.assertEqual('/srv/Zq7Private\nDir/Zq7Real.py', frame.group(2))

    def test_3266_overlapping_equal_length_hosts_do_not_leak_and_are_deterministic(self):
        sample = 'host=q1.q2 server_hostname=q2.q3 x q1.q2.q3'
        expected = '<redacted> <redacted> x <redacted>'
        self.assertEqual(expected, get_path_free_text(sample))
        self.assertEqual(
            '<redacted>',
            redact_known_tokens('q1.q2.q3', ['q1.q2', 'q2.q3']),
        )
        # Chain of three overlapping tokens merges completely.
        self.assertEqual(
            '<redacted>',
            redact_known_tokens('q1.q2.q3.q4', ['q1.q2', 'q2.q3', 'q3.q4']),
        )
        # Non-overlapping adjacent tokens stay separate; touching spans stay separate.
        self.assertEqual(
            '<redacted>.<redacted>',
            redact_known_tokens('q1.q2.q3.q4', ['q1.q2', 'q3.q4']),
        )
        self.assertEqual(
            '<redacted><redacted>',
            redact_known_tokens('a..b', ['a.', '.b']),
        )
        # Replacement containing shorter tokens keeps longest-first sequential behavior.
        self.assertEqual(
            '<<redacted>> <redacted>',
            redact_known_tokens('longtoken redacted', ['longtoken', 'redacted']),
        )
        self.assertEqual(
            '<<redacted>>',
            redact_known_tokens('longtoken', ['longtoken', 'redacted', 'act']),
        )
        self.assertEqual(
            '<redacted>',
            redact_known_tokens('a', ['a', 'redacted']),
        )
        self.assertEqual(
            '\u017f x x',
            redact_known_tokens('abc', ['abc', 's'], '\u017f x'),
        )
        # Longest-first replacement order, non-whole-token skip, repeated hits, and multi-pass f_cur.
        self.assertEqual(
            'a zz a zz zz',
            redact_known_tokens('long1234', ['long1234', 'zz', 'a'], 'a zz'),
        )
        self.assertEqual(
            'redacted redacted x',
            redact_known_tokens('longtoken', ['longtoken', 'act', 'x'], 'redacted x'),
        )
        self.assertEqual(
            'a x a x a x a',
            redact_known_tokens('longtoken', ['longtoken', 'a'], 'a x a'),
        )
        self.assertEqual(
            'a bb a a bb a bb a bb a a bb a',
            redact_known_tokens('longtoken', ['longtoken', 'bb', 'a'], 'a bb a'),
        )
        self.assertEqual(
            'bb x bb bb x bb c x bb x bb bb x bb c bb x bb c',
            redact_known_tokens('longtoken', ['longtoken', 'bb', 'c'], 'bb x bb c'),
        )
        # Overlapping merge preserves max(prev_len, tok_len) when a later overlapping token is longer.
        self.assertEqual(
            'abcd z z',
            redact_known_tokens('a.b.c.d', ['a.b', 'b.c.d', 'abcd'], 'abcd z'),
        )
        # Aho-Corasick: spans.sort() merges an earlier-starting longer match ending after a shorter match.
        self.assertEqual(
            '<redacted>',
            redact_known_tokens('a.b.c', ['a.b.c', 'b']),
        )
        # Aho-Corasick: failure-link transition and dict_link fallback (prefix & left-edge).
        self.assertEqual(
            'a.<redacted>',
            redact_known_tokens('a.b.c', ['a.b.x', 'b.c']),
        )
        self.assertEqual(
            'a.<redacted>',
            redact_known_tokens('a.b', ['a.b.c', 'b']),
        )
        self.assertEqual(
            'zx.<redacted>',
            redact_known_tokens('zx.a', ['x.a', 'a']),
        )
        self.assertEqual(
            '<redacted>.b',
            redact_known_tokens('c.d.b', ['a.b', 'c.d']),
        )
        self.assertEqual(
            '.b',
            redact_known_tokens('.b', ['a.b']),
        )
        self.assertEqual(
            '<redacted>',
            redact_known_tokens('x.a.b.z', ['x.a.b', 'a.y', 'b.z']),
        )
        self.assertEqual(
            '.c',
            redact_known_tokens('.c', ['a.c', 'z.a']),
        )

        # Subprocess check across multiple PYTHONHASHSEED values.
        app_dir = os.path.dirname(os.path.abspath(review_startup.__file__))
        script = (
            'import review_startup as rs\n'
            'print(rs.get_path_free_text("host=q1.q2 server_hostname=q2.q3 x q1.q2.q3"))\n'
        )
        outputs = set()
        for seed in ('0', '1', '7', '42', '12345', '999999'):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            completed = subprocess.run(
                [sys.executable, '-c', script],
                cwd=app_dir,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            outputs.add(completed.stdout.strip())
        self.assertEqual({expected}, outputs)

    def test_3276_thousands_of_repeated_iota_usernames_are_fast_and_exact(self):
        names_1fbe = [f'\u1fbe{i}' for i in range(5500)]
        line_1fbe = ' '.join(f'user={n}' for n in names_1fbe) + ' tail ' + ' '.join(names_1fbe)
        started = time.perf_counter()
        out = get_path_free_text(line_1fbe)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 1.5, f'5500 iota usernames took {elapsed:.3f}s')
        self.assertNotIn('\u1fbe0', out)
        self.assertNotIn('\u1fbe5499', out)
        self.assertIn(' tail ', out)

        # Cross-spelling iota match (U+0345 <-> U+03B9 <-> U+1FBE) via trie path (>32 tokens).
        tokens = [f'\u0345{i}' for i in range(50)]
        text = ' '.join(f'\u1fbe{i}' for i in range(50)) + ' x\u1fbe1 \u1fbe1extra keep_me'
        redacted = redact_known_tokens(text, tokens)
        self.assertEqual(' '.join(['<redacted>'] * 50) + ' x\u1fbe1 \u1fbe1extra keep_me', redacted)

        # The full scan (a Unicode version the table does not list) agrees exactly with the table.
        fast_rules = atofe_token_folding._build_ignorecase_fold_rules()
        for unlisted_version in ('0.0.0', '99.0.0'):
            with mock.patch.object(atofe_token_folding.unicodedata, 'unidata_version', unlisted_version):
                with mock.patch.object(atofe_token_folding, '_CASED_RANGES', ()):
                    fallback_rules = atofe_token_folding._build_ignorecase_fold_rules()
            self.assertEqual(fast_rules, fallback_rules)
        # Python 3.10, 3.11, 3.12, 3.13 and 3.14.
        for listed_version in ('13.0.0', '14.0.0', '15.0.0', '15.1.0', '16.0.0'):
            with mock.patch.object(atofe_token_folding.unicodedata, 'unidata_version', listed_version):
                with mock.patch.object(atofe_token_folding, '_CASED_RANGES', ()):
                    self.assertEqual(({}, {}, {}), atofe_token_folding._build_ignorecase_fold_rules())

        # Cold-start fold table build in a fresh process is well under 100 ms.
        app_dir = os.path.dirname(os.path.abspath(review_startup.__file__))
        script = (
            'import time, atofe_token_folding as rs\n'
            't0 = time.perf_counter()\n'
            'rs._get_ignorecase_fold_rules()\n'
            'print(f"{time.perf_counter() - t0:.6f}")\n'
        )
        completed = subprocess.run(
            [sys.executable, '-c', script],
            cwd=app_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        cold_s = float(completed.stdout.strip())
        self.assertLess(cold_s, 0.05, f'cold fold build took {cold_s:.3f}s')

    def test_round3_curly_close_end_glued_tails_and_clean_controls(self):
        glued_cases = (
            ('host=\u2018atlas\u2019;secret', '<redacted>'),
            ('host=\u201catlas\u201d;secret', '<redacted>'),
            ('user=\u2018alice\u2019;pass=zq7', '<redacted>'),
            ('host=\u2018atlas\u2019!secret', '<redacted>'),
            ('user=\u201calice\u201d!token', '<redacted>'),
            ('host=\u2018atlas\u2019?secret', '<redacted>'),
            ('host=\u201catlas\u201d?key=123', '<redacted>'),
            ('host=\u2018atlas\u2019..secret', '<redacted>'),
            ('host=\u201catlas\u201d..secret', '<redacted>'),
            ('host=\u2018atlas\u2019.-secret', '<redacted>'),
            ('host=\u2018atlas\u2019.$secret', '<redacted>'),
            ('host=\u2018atlas\u2019.[secret]', '<redacted>'),
            ('host=\u2018atlas\u2019./dir/secret', '<redacted>'),
            ('host=\u2018atlas\u2019:22', '<redacted>'),
            ('host=\u2018atlas\u2019::', '<redacted>'),
            ('SSH to \u2018atlas\u2019;secret', 'SSH to <redacted>'),
            ('SSH to \u2018atlas\u2019..secret', 'SSH to <redacted>'),
            ('hostname: \u2018atlas\u2019;secret', '<redacted>'),
            ('server_hostname=\u2018atlas\u2019;secret', '<redacted>'),
            ('remote_host=\u201catlas\u201d?token=Zq7Tok', '<redacted>'),
            ('host_name=\u2018atlas\u2019!Zq7Tok', '<redacted>'),
            (
                'Proxy error for host=\u2018proxy.internal\u2019;token=zq7 https://user:pw@atlas.lan:8443/api',
                'Proxy error for <redacted> <redacted>',
            ),
        )
        for sample, expected in glued_cases:
            with self.subTest(sample=sample):
                self.assertEqual(expected, get_path_free_text(sample))

        clean_controls = (
            ('host=\u2018atlas\u2019; ok', '<redacted>; ok'),
            ('host=\u2018atlas\u2019. ok', '<redacted>. ok'),
            ('host=\u2018atlas\u2019: ok', '<redacted>: ok'),
            ('host=\u2018atlas\u2019! ok', '<redacted>! ok'),
            ('host=\u2018atlas\u2019? ok', '<redacted>? ok'),
            ('(host=\u2018atlas\u2019) ok', '(<redacted>) ok'),
            ('host=\u2018atlas\u2019, ok', '<redacted>, ok'),
            ('host=\u2018atlas\u2019:', '<redacted>:'),
            ('host=\u2018atlas\u2019: retry atlas now', '<redacted>: retry <redacted> now'),
            ('host=\u201catlas\u201d; retry atlas now', '<redacted>; retry <redacted> now'),
        )
        for sample, expected in clean_controls:
            with self.subTest(sample=sample):
                self.assertEqual(expected, get_path_free_text(sample))

    def test_round3_redact_known_tokens_custom_replacement_cascade(self):
        # Single-step cascade: replacing long12345 -> b.aaaa.b -> b.b.aaaa.b.b -> redacts b.b.
        self.assertEqual(
            'b.aaaa.b.aaaa.b.aaaa.b',
            redact_known_tokens('long12345', ['long12345', 'aaaa', 'b.b'], 'b.aaaa.b'),
        )
        # Multi-step cascade: long12345 -> c.b.aaaa.b.c -> expands aaaa -> b.b -> c.c.
        multi = redact_known_tokens(
            'long12345',
            ['long12345', 'aaaa', 'b.b', 'c.c'],
            'c.b.aaaa.b.c',
        )
        self.assertNotIn('long12345', multi)
        self.assertNotIn('b.b', multi)
        self.assertNotIn('c.c', multi)
        # Shorter token matched directly when replacement contains a longer token does not over-expand.
        self.assertEqual(
            'b.aaaa.b',
            redact_known_tokens('b.b', ['long12345', 'aaaa', 'b.b'], 'b.aaaa.b'),
        )

    def test_round3_mutant_guards_aho_corasick_count_paren_and_ssh_shapes(self):
        # S2_05: dict_link hopping through a non-output fail state.
        self.assertEqual(
            'a.b.<redacted>',
            redact_known_tokens('a.b.c', ['a.b.c.d', 'b.c.x', 'c']),
        )
        # S2_08: multi-hop fail chain during Aho-Corasick scan.
        self.assertEqual(
            'a.b.c.<redacted>',
            redact_known_tokens('a.b.c.d', ['a.b.c.x', 'b.c.y', 'c.z', 'd']),
        )
        # S2_22: non-count text between host and parenthesized version must not redact version.
        self.assertEqual(
            '<redacted> ! (1.2.3.4)',
            get_path_free_text('host=atlas.lan ! (1.2.3.4)'),
        )
        # S2_26: attached host after `)` preserves trailing letters like `X` inside the redacted token.
        self.assertEqual(
            'Connection closed by <redacted>)<redacted>',
            get_path_free_text('Connection closed by user)atlasX'),
        )
        # S2_27 & S2_29: Shape B host detection accepts digit-bearing and dotted non-digit hosts.
        self.assertEqual(
            'Connection closed by user <redacted> <redacted>',
            get_path_free_text('Connection closed by user alice host2'),
        )
        self.assertEqual(
            'Connection closed by user <redacted> <redacted>',
            get_path_free_text('Connection closed by user alice box.lan'),
        )
        # S2_28: Shape B strips trailing sentence punctuation so repeat tracking catches bare IP.
        self.assertEqual(
            'Connection closed by user <redacted> <redacted>.; retry <redacted>',
            get_path_free_text('Connection closed by user alice 10.0.0.1.; retry 10.0.0.1'),
        )
        # S2_30: malformed unclosed `[` is not treated as a bracketed host; valid IPv6 bracketed host is.
        self.assertEqual(
            'Connection closed by <redacted> alice [notahost',
            get_path_free_text('Connection closed by user alice [notahost'),
        )
        self.assertEqual(
            'Connection closed by user <redacted> <redacted>',
            get_path_free_text('Connection closed by user alice [2001:db8::1]'),
        )

    def test_round3_hf_mutation_survivor_guards(self):
        # L821: _find_token_spans returns [] (not None) when no token matches.
        self.assertEqual([], atofe_token_folding._find_token_spans('abc', 'abc', ['zzz']))

        # L869: unmatched shorter token in _effective_replacement must continue, not break.
        self.assertEqual(
            'b.aaaa.b.aaaa.b.aaaa.b',
            redact_known_tokens('long12345', ['long12345', 'zzzzz', 'aaaa', 'b.b'], 'b.aaaa.b'),
        )

        # L1027: attached host right before another redacted marker stops at end_limit.
        self.assertEqual(
            'Connection closed by <redacted>)<redacted><redacted>',
            get_path_free_text('Connection closed by user)[2001:db8::1]http://atlas.lan'),
        )

        # L1097: empty/invalid brackets that fail _BRACKET_HOST_RE must not over-redact.
        self.assertEqual(
            'Connection closed by <redacted> alice []',
            get_path_free_text('Connection closed by user alice []'),
        )

        # L1098: Shape B host detection recognizes `:@%` without digits/dots and rejects plain `MAX`.
        self.assertEqual(
            'Connection closed by user <redacted> <redacted>',
            get_path_free_text('Connection closed by user alice fe::ab'),
        )
        self.assertEqual(
            'Connection closed by <redacted> alice MAX',
            get_path_free_text('Connection closed by user alice MAX'),
        )

        # L1103: Shape B rstrip must not strip trailing letters like `X`.
        self.assertEqual(
            'Connection closed by user <redacted> <redacted>',
            get_path_free_text('Connection closed by user alice host2X'),
        )

        # L1106: Shape B port-anchored plain-word host must track repeats with implicit=False.
        self.assertEqual(
            'Connection closed by user <redacted> <redacted> port 22; retry <redacted>',
            get_path_free_text('Connection closed by user alice alpha port 22; retry alpha'),
        )

        # L1171: _is_count_slot keeps its keyword-only boolean/suffix parameters.
        with self.assertRaises(TypeError):
            atofe_ssh_redaction._is_count_slot('Connecting to ', '2', True, False, '')

        # L1178: non-count SSH prefix (`SSH to`) must not restore `2` or treat following IP as count-paren.
        self.assertEqual(
            'SSH to <redacted> workers (10.0.7.7)',
            get_path_free_text('SSH to 2 workers (10.0.7.7)'),
        )

        # L1234 & L1235: count restoration requires had_colon=False and suffix=''.
        self.assertEqual(
            'Connecting to <redacted>: workers',
            get_path_free_text('Connecting to 2: workers'),
        )
        self.assertEqual(
            'Connecting to <redacted>. workers',
            get_path_free_text('Connecting to 2. workers'),
        )


if __name__ == '__main__':
    unittest.main()
