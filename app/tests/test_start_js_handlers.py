"""Pinokio start.js URL capture, failure detection, and crash-guard behavior."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import unittest
from urllib.request import urlopen

from hypothesis import example, given, strategies as st

import python_support
from tests import hypothesis_profile  # noqa: F401 - register bounded CI profile
from tests.test_support import read_fixture_pipe

ROOT = Path(__file__).resolve().parents[2]

_NODE_EVALUATOR = r"""
const path = require('node:path');
const readline = require('node:readline');

function compileEvent(raw, extraFlags = '') {
  const match = /^\/(.+)\/([a-z]*)$/s.exec(raw);
  if (!match) {
    throw new Error('Invalid Pinokio event regex: ' + raw);
  }
  let flags = match[2];
  for (const ch of extraFlags) {
    if (!flags.includes(ch)) flags += ch;
  }
  return new RegExp(match[1], flags);
}

function loadStartJs(filePath) {
  const resolved = path.resolve(filePath);
  delete require.cache[resolved];
  return require(resolved);
}

function collectBreakErrors(handlers, text) {
  // Mirror Pinokio 8.4.1 shells.js collectBreakErrors: strips \r\n before testing break handlers.
  const joined = text.replace(/[\r\n]/g, '');
  const hits = [];
  for (const handler of handlers) {
    if (handler.break === true) {
      const re = compileEvent(handler.event, 'g');
      let match;
      while ((match = re.exec(joined)) !== null) {
        hits.push(match[0]);
      }
    }
  }
  return hits;
}

function evaluateStream(filePath, chunks, mode) {
  const descriptor = loadStartJs(filePath);
  const steps = descriptor.run;
  const shellIndex = steps.findIndex(step => step.method === 'shell.run');
  const shell = steps[shellIndex];
  const handlers = (shell.params.on || []).map(handler => ({
    ...handler,
    regex: compileEvent(handler.event),
  }));

  if (mode === 'chunks') {
    let buffer = '';
    for (let idx = 0; idx < chunks.length; idx++) {
      buffer += chunks[idx];
      const breakHits = collectBreakErrors(handlers, buffer);
      const doneHit = handlers
        .filter(handler => handler.done === true)
        .map(handler => ({ handler, match: handler.regex.exec(buffer) }))
        .find(item => item.match);
      if (breakHits.length > 0 && doneHit) {
        return {
          outcome: 'overlap',
          url: doneHit.match[1] ?? null,
          chunk_index: idx,
          matched_errors: breakHits,
        };
      }
      if (breakHits.length > 0) {
        return {
          outcome: 'break',
          url: null,
          chunk_index: idx,
          matched_errors: breakHits,
        };
      }
      if (doneHit) {
        return {
          outcome: 'done',
          url: doneHit.match[1] ?? null,
          chunk_index: idx,
          matched_errors: [],
        };
      }
    }
    return { outcome: 'none', url: null, chunk_index: null, matched_errors: [] };
  }

  for (let idx = 0; idx < chunks.length; idx++) {
    const line = chunks[idx];
    const breakHits = collectBreakErrors(handlers, line);
    const doneHit = handlers
      .filter(handler => handler.done === true)
      .map(handler => ({ handler, match: handler.regex.exec(line) }))
      .find(item => item.match);
    if (breakHits.length > 0 && doneHit) {
      return {
        outcome: 'overlap',
        url: doneHit.match[1] ?? null,
        matched_line: line,
        matched_errors: breakHits,
      };
    }
    if (breakHits.length > 0) {
      return {
        outcome: 'break',
        url: null,
        matched_line: line,
        matched_errors: breakHits,
      };
    }
    if (doneHit) {
      return {
        outcome: 'done',
        url: doneHit.match[1] ?? null,
        matched_line: line,
        matched_errors: [],
      };
    }
  }
  return { outcome: 'none', url: null, matched_line: null, matched_errors: [] };
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', raw => {
  if (!raw.trim()) return;
  const payload = JSON.parse(raw);
  const result = evaluateStream(payload.path, payload.chunks, payload.mode || 'lines');
  process.stdout.write(JSON.stringify(result) + '\n');
});
"""

_NODE_STEP_RUNNER = r"""
const path = require('node:path');
const resolved = path.resolve(process.argv[1]);
delete require.cache[resolved];
const descriptor = require(resolved);
const steps = descriptor.run;
const event = JSON.parse(process.argv[2]);
const seedLocal = JSON.parse(process.argv[3]);
const nullShellInput = JSON.parse(process.argv[4] || 'false');

const port = 51842;
const local = { ...seedLocal };
let input = null;
const ran = [];
let stoppedWithError = null;
let setUrlCalls = [];

function render(value) {
  if (typeof value !== 'string') return value;
  return value.replace(/\{\{(.+?)\}\}/g, (_, code) => {
    try {
      const evaluated = eval(code);
      return evaluated === undefined ? '{{' + code + '}}' : String(evaluated);
    } catch {
      return '{{' + code + '}}';
    }
  });
}

function evalWhen(whenExpr) {
  if (!whenExpr) return true;
  if (typeof whenExpr === 'string' && whenExpr.startsWith('{{') && whenExpr.endsWith('}}')) {
    return Boolean(eval(whenExpr.slice(2, -2)));
  }
  return Boolean(whenExpr);
}

for (const step of steps) {
  if ('when' in step && !evalWhen(step.when)) {
    input = null;
    continue;
  }
  ran.push(step.method);
  if (step.method === 'local.set') {
    const rendered = Object.fromEntries(
      Object.entries(step.params || {}).map(([k, v]) => [k, render(v)])
    );
    if ('url' in rendered) {
      setUrlCalls.push(rendered.url);
    }
    Object.assign(local, rendered);
    input = rendered;
  } else if (step.method === 'local.rm') {
    for (const key of step.params || []) {
      delete local[key];
    }
    input = null;
  } else if (step.method === 'shell.run') {
    input = nullShellInput ? null : { id: 1, response: '', stdout: '', event: event ?? undefined };
  } else if (step.method === 'script.return') {
    input = step.params;
    // Pinokio stops only when the returned object carries a truthy error.
    if (step.params && step.params.error) {
      stoppedWithError = String(step.params.error);
      break;
    }
  }
}

process.stdout.write(JSON.stringify({
  daemon: descriptor.daemon,
  ran,
  local,
  setUrlCalls,
  stoppedWithError,
}));
"""

HEALTHY_STARTUP = (
    "INFO:     Started server process [12345]\n",
    "INFO:     Waiting for application startup.\n",
    "INFO:     Application startup complete.\n",
    "INFO:     Uvicorn running on http://127.0.0.1:4200 (Press CTRL+C to quit)\n",
)


class _NodeStartJsEvaluator:
    """Persistent Node.js worker that evaluates start.js handlers with V8 RegExp."""

    def __init__(self):
        self._process = subprocess.Popen(
            ['node', '-e', _NODE_EVALUATOR],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding='utf-8',
        )

    def evaluate(
        self,
        path: str,
        chunks: list[str] | tuple[str, ...],
        *,
        mode: str = 'lines',
    ) -> dict[str, object]:
        stdin, stdout = self._process.stdin, self._process.stdout
        if stdin is None or stdout is None:
            raise AssertionError('Node evaluator pipes are closed')
        stdin.write(json.dumps({'path': path, 'chunks': list(chunks), 'mode': mode}) + '\n')
        stdin.flush()
        raw = stdout.readline()
        if not raw:
            err = self._process.stderr.read() if self._process.stderr is not None else ''
            raise AssertionError(f'Node evaluator exited unexpectedly: {err}')
        return json.loads(raw)

    def close(self) -> None:
        if self._process.stdin is not None:
            self._process.stdin.close()
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=5)
        if self._process.stdout is not None:
            self._process.stdout.close()
        if self._process.stderr is not None:
            self._process.stderr.close()


def _read_bind_announcement(process, timeout=10):
    """Read raw pipe bytes until Uvicorn prints its listen announcement."""
    def read(stream):
        lines = []
        pending = b''
        while True:
            block = os.read(stream.fileno(), 4096)
            if not block:
                if pending:
                    lines.append(pending.decode('utf-8', errors='replace'))
                return lines
            pending += block
            while b'\n' in pending:
                line, pending = pending.split(b'\n', 1)
                decoded = (line + b'\n').decode('utf-8', errors='replace')
                lines.append(decoded)
                if 'Uvicorn running on ' in decoded:
                    return lines
    return read_fixture_pipe(process, process.stdout, read, timeout=timeout)


class StartJsHandlersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._evaluator = _NodeStartJsEvaluator()

    @classmethod
    def tearDownClass(cls):
        cls._evaluator.close()

    def start_js_path(self) -> str:
        return os.environ.get('START_JS_BASELINE', str(ROOT / 'start.js'))

    def evaluate_lines(self, *lines: str) -> dict[str, object]:
        return self._evaluator.evaluate(self.start_js_path(), lines, mode='lines')

    def evaluate_chunks(self, *chunks: str) -> dict[str, object]:
        return self._evaluator.evaluate(self.start_js_path(), chunks, mode='chunks')

    def run_steps(self, event, seed_local=None, *, null_shell_input=False) -> dict[str, object]:
        result = subprocess.run(
            [
                'node',
                '-e',
                _NODE_STEP_RUNNER,
                self.start_js_path(),
                json.dumps(event),
                json.dumps(seed_local or {}),
                json.dumps(null_shell_input),
            ],
            capture_output=True,
            text=True,
            encoding='utf-8',
            check=True,
            timeout=15,
        )
        return json.loads(result.stdout)

    def test_ansi_codes_around_or_after_url_are_never_captured(self):
        cases = (
            (
                'trailing_reset',
                'INFO:     Uvicorn running on http://127.0.0.1:4200\x1b[0m (Press CTRL+C to quit)\n',
                'http://127.0.0.1:4200',
            ),
            (
                'uvicorn_bold_color',
                'INFO:     Uvicorn running on \x1b[1mhttp://127.0.0.1:4200\x1b[0m (Press CTRL+C to quit)\n',
                'http://127.0.0.1:4200',
            ),
            (
                'multi_sgr_ipv6',
                'INFO:     Uvicorn running on \x1b[0m\x1b[32;1mhttp://[::1]:51842\x1b[0m\n',
                'http://[::1]:51842',
            ),
            (
                'colon_sgr_ipv4',
                'INFO:     Uvicorn running on \x1b[38:2::0:255:0mhttp://127.0.0.1:51842\x1b[0m\n',
                'http://127.0.0.1:51842',
            ),
            (
                'trailing_ansi_no_space',
                'INFO:     Uvicorn running on http://localhost:4200\x1b[0m',
                'http://localhost:4200',
            ),
        )
        for label, line, expected_url in cases:
            with self.subTest(label=label):
                result = self.evaluate_lines(line)
                self.assertEqual('done', result['outcome'], result)
                self.assertEqual(expected_url, result['url'])
                self.assertNotIn('\x1b', str(result['url']))

    def test_pty_chunk_split_port_waits_for_complete_port(self):
        split_cases = (
            (
                'plain_split',
                ('INFO:     Uvicorn running on http://127.0.0.1:51', '842 (Press CTRL+C to quit)\r\n'),
                'http://127.0.0.1:51842',
            ),
            (
                'ansi_bold_split',
                ('INFO:     Uvicorn running on \x1b[1mhttp://127.0.0.1:51', '842\x1b[0m (Press CTRL+C to quit)\n'),
                'http://127.0.0.1:51842',
            ),
            (
                'newline_only_split',
                ('INFO:     Uvicorn running on http://[::1]:80', '00\n'),
                'http://[::1]:8000',
            ),
        )
        for label, chunks, expected_url in split_cases:
            with self.subTest(label=label):
                first_only = self.evaluate_chunks(chunks[0])
                self.assertEqual('none', first_only['outcome'], first_only)
                self.assertIsNone(first_only['url'])
                combined = self.evaluate_chunks(*chunks)
                self.assertEqual('done', combined['outcome'], combined)
                self.assertEqual(1, combined['chunk_index'])
                self.assertEqual(expected_url, combined['url'])

    def test_valid_ipv4_ipv6_localhost_and_wildcard_urls_capture_cleanly(self):
        cases = (
            ('ipv4_loopback', 'INFO:     Uvicorn running on http://127.0.0.1:4200 (Press CTRL+C to quit)\n', 'http://127.0.0.1:4200'),
            ('localhost', 'INFO:     Uvicorn running on http://localhost:51842 (Press CTRL+C to quit)\n', 'http://localhost:51842'),
            ('ipv6_loopback', 'INFO:     Uvicorn running on http://[::1]:51842 (Press CTRL+C to quit)\n', 'http://[::1]:51842'),
            ('ipv6_uppercase', 'INFO:     Uvicorn running on http://[2001:DB8::1]:51842 (Press CTRL+C to quit)\n', 'http://[2001:DB8::1]:51842'),
            ('ipv4_wildcard', 'INFO:     Uvicorn running on http://0.0.0.0:4200 (Press CTRL+C to quit)\n', 'http://0.0.0.0:4200'),
            ('ipv4_mapped_ipv6', 'INFO:     Uvicorn running on http://[::ffff:127.0.0.1]:4200\n', 'http://[::ffff:127.0.0.1]:4200'),
            ('hostname_hyphen', 'INFO:     Uvicorn running on http://my-host.local:8080\r\n', 'http://my-host.local:8080'),
        )
        for label, line, expected_url in cases:
            with self.subTest(label=label):
                result = self.evaluate_lines(line)
                self.assertEqual('done', result['outcome'], result)
                self.assertEqual(expected_url, result['url'])

    def test_python_and_server_startup_failures_trigger_break(self):
        py_syntax = subprocess.run(
            [sys.executable, '-c', 'def (\n'],
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=15,
        )
        self.assertNotEqual(0, py_syntax.returncode)
        self.assertNotIn('Traceback', py_syntax.stderr)

        py_indent = subprocess.run(
            [sys.executable, '-c', 'if True:\npass\n'],
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=15,
        )
        self.assertNotEqual(0, py_indent.returncode)

        failure_cases = (
            ('real_python_syntax_error', py_syntax.stderr),
            ('real_python_indentation_error', py_indent.stderr),
            ('syntax_after_word_line_stripped_newline', '  File "app.py", line 1\n    foo\nSyntaxError: invalid syntax\n'),
            ('tab_error', '  File "app.py", line 4\n    x = 1\nTabError: inconsistent use of tabs and spaces in indentation\n'),
            ('winerror_10048', 'ERROR:    [WinError 10048] Only one usage of each socket address (protocol/network address/port) is normally permitted\n'),
            ('winerror_10013_bare', '[WinError 10013] An attempt was made to access a socket in a way forbidden by its access permissions\n'),
            ('winerror_10049_bare', '[WinError 10049] The requested address is not valid in its context\n'),
            ('errno_13_bind', "ERROR:    [Errno 13] error while attempting to bind on address ('127.0.0.1', 80): permission denied\n"),
            ('errno_2_standalone', "python: can't open file 'app.py': [Errno 2] No such file or directory\n"),
            ('errno_13_standalone', '[Errno 13] Permission denied\n'),
            ('errno_98_bind', "ERROR:    [Errno 98] error while attempting to bind on address ('127.0.0.1', 4200): address already in use\n"),
            ('address_in_use_lowercase', 'bind failed: address already in use\n'),
            ('bind_without_errno', "ERROR:    error while attempting to bind on address ('127.0.0.1', 4200)\n"),
            ('bash_command_not_found', 'bash: line 1: python: command not found\n'),
            ('bash_python314_not_found', 'bash: line 1: python3.14: command not found\n'),
            ('zsh_command_not_found', 'zsh:1: command not found: python\n'),
            ('sh_python_not_found', 'sh: 1: python: not found\n'),
            ('venv_python_no_such_file', 'app/env/bin/python: No such file or directory\n'),
            ('bash_venv_python_no_such_file', 'bash: app/env/bin/python: No such file or directory\n'),
            ('env_python_no_such_file', "/usr/bin/env: 'python': No such file or directory\n"),
            ('zsh_venv_python_no_such_file', 'zsh: no such file or directory: app/env/bin/python\n'),
            ('zsh_venv_python_permission_denied', 'zsh: permission denied: app/env/bin/python\n'),
            ('bash_venv_python_permission_denied', 'bash: app/env/bin/python: Permission denied\n'),
            ('windows_cmd_not_recognized', "'python' is not recognized as an internal or external command,\noperable program or batch file.\n"),
            ('windows_cmd_double_quoted', '"python.exe" is not recognized as an internal or external command,\n'),
            ('powershell_not_recognized', "python : The term 'python' is not recognized as the name of a cmdlet, function, script file, or operable program.\n"),
            ('fatal_python_error', 'Fatal Python error: Segmentation fault\n'),
            ('fatal_python_after_word_line', 'Booting\nFatal Python error: init_fs_encoding: failed to get the Python codec\n'),
            ('module_not_found', "ModuleNotFoundError: No module named 'fastapi'\n"),
            ('import_error', "ImportError: cannot import name 'FastAPI' from 'fastapi'\n"),
            ('application_startup_failed', 'ERROR:    Application startup failed. Exiting.\n'),
            ('traceback', 'Traceback (most recent call last):\n  File "app.py", line 1, in <module>\n'),
        )
        for label, payload in failure_cases:
            with self.subTest(label=label):
                result = self.evaluate_chunks(payload)
                self.assertEqual('break', result['outcome'], (label, payload, result))
                self.assertIsNone(result['url'])

    def test_healthy_startup_and_unsupported_python_notice_never_break(self):
        notice = python_support.get_unsupported_python_notice()
        healthy_lines = (
            *HEALTHY_STARTUP[:-1],
            'WARNING: documentation at http://docs.example.test/install\n',
            'INFO:     error_count=0\n',
            'INFO:     errno_count=0\n',
            'INFO:     WinError_helper=ok\n',
            'INFO:     SyntaxErrorHelper loaded\n',
            'INFO:     IndentationErrorHelper loaded\n',
            'INFO:     TabErrorHelper loaded\n',
            'INFO:     [WinError 100480] custom label\n',
            'INFO:     [Errno 13a] custom label\n',
            'WARNING:  Preserving state; startup step book_recovery was skipped: [WinError 32] file in use\n',
            'WARNING:  Preserving state; startup step book_recovery was skipped: [WinError 5] access denied\n',
            'bash: conda: command not found\n',
            'bash: conda: No such file or directory\n',
            'zsh:1: command not found: conda\n',
            'zsh:1: command not found: python-dotenv\n',
            'zsh:1: command not found: python3-config\n',
            "'conda' is not recognized as an internal or external command,\n",
            'WARNING:  no errors during startup\n',
            'Auth: HTTP Basic Auth enabled (ALEXANDRIA_AUTH_PASSWORD is set)\n',
            "Startup: reset 2 stuck 'generating' chunk(s) to 'pending'\n",
            'INFO:     Uvicorn running on http://127.0.0.1:420',
            *([] if notice is None else [notice + '\n']),
        )
        for line in healthy_lines:
            with self.subTest(line=line):
                result = self.evaluate_lines(line)
                self.assertEqual('none', result['outcome'], result)

        ready = self.evaluate_lines(HEALTHY_STARTUP[-1])
        self.assertEqual('done', ready['outcome'])
        self.assertEqual('http://127.0.0.1:4200', ready['url'])

    def test_silent_crash_stops_without_setting_template_or_empty_url(self):
        crash_lines = (
            'INFO:     Started server process [12345]\n',
            'Segmentation fault (core dumped)\n',
            'Killed\n',
            'Illegal instruction (core dumped)\n',
            'Aborted (core dumped)\n',
        )
        self.assertEqual('none', self.evaluate_lines(*crash_lines)['outcome'])

        # Even if a prior run left a stale local.url, start.js clears it via local.rm
        # and stops with a script.return error instead of keeping the stale URL or
        # writing literal "{{input.event[1]}}" or "".
        crashed = self.run_steps(None, seed_local={'url': 'http://127.0.0.1:9999'})
        self.assertTrue(crashed['daemon'])
        self.assertNotIn('url', crashed['local'])
        self.assertEqual([], crashed['setUrlCalls'])
        self.assertIn('script.return', crashed['ran'])
        self.assertIsNotNone(crashed['stoppedWithError'])
        self.assertNotEqual('', str(crashed['stoppedWithError']).strip())

        null_input = self.run_steps(None, null_shell_input=True)
        self.assertNotIn('url', null_input['local'])
        self.assertEqual([], null_input['setUrlCalls'])
        self.assertIn('script.return', null_input['ran'])
        self.assertIsNotNone(null_input['stoppedWithError'])

        empty_capture = self.run_steps(['Uvicorn running on ', ''])
        self.assertNotIn('url', empty_capture['local'])
        self.assertEqual([], empty_capture['setUrlCalls'])
        self.assertIn('script.return', empty_capture['ran'])
        self.assertIsNotNone(empty_capture['stoppedWithError'])

        ready = self.run_steps(
            ['Uvicorn running on http://127.0.0.1:51842 ', 'http://127.0.0.1:51842'],
            seed_local={'url': 'http://127.0.0.1:9999'},
        )
        self.assertEqual('http://127.0.0.1:51842', ready['local'].get('url'))
        self.assertEqual(['http://127.0.0.1:51842'], ready['setUrlCalls'])
        self.assertNotIn('script.return', ready['ran'])
        self.assertIsNone(ready['stoppedWithError'])

    def test_real_uvicorn_colored_and_plain_bind_and_conflict(self):
        for use_colors in (False, True):
            with self.subTest(use_colors=use_colors):
                ready_script = (
                    'import uvicorn\n'
                    "print('WARNING: help at http://127.0.0.1:9999/docs', flush=True)\n"
                    'async def app(scope, receive, send):\n'
                    "    await send({'type': 'http.response.start', 'status': 200, 'headers': []})\n"
                    "    await send({'type': 'http.response.body', 'body': b'start-js-ok'})\n"
                    f"uvicorn.run(app, host='127.0.0.1', port=0, lifespan='off', access_log=False, use_colors={use_colors!r})\n"
                )
                process = subprocess.Popen(
                    [sys.executable, '-u', '-c', ready_script],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    bufsize=0,
                )
                try:
                    lines = _read_bind_announcement(process, timeout=10)
                    result = self.evaluate_lines(*lines)
                    self.assertEqual('done', result['outcome'], lines)
                    url = result['url']
                    self.assertIsInstance(url, str)
                    if not isinstance(url, str):
                        return
                    self.assertTrue(url.startswith('http://127.0.0.1:'), url)
                    self.assertNotIn('\x1b', url)
                    self.assertNotEqual('http://127.0.0.1:9999', url)
                    with urlopen(url, timeout=3) as response:
                        self.assertEqual(b'start-js-ok', response.read())
                finally:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
                    if process.stdout is not None:
                        process.stdout.close()

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
            holder.bind(('127.0.0.1', 0))
            holder.listen(1)
            busy_port = holder.getsockname()[1]
            conflict_script = (
                'import uvicorn\n'
                'async def app(scope, receive, send):\n'
                '    pass\n'
                f"uvicorn.run(app, host='127.0.0.1', port={busy_port}, lifespan='off', access_log=False, use_colors=False)\n"
            )
            conflict = subprocess.run(
                [sys.executable, '-u', '-c', conflict_script],
                capture_output=True,
                text=True,
                encoding='utf-8',
                timeout=15,
            )
            self.assertNotEqual(0, conflict.returncode)
            combined = conflict.stdout + conflict.stderr
            result = self.evaluate_chunks(combined)
            self.assertEqual('break', result['outcome'], combined)
            self.assertIsNone(result['url'])

    @given(
        host=st.sampled_from(['127.0.0.1', 'localhost', '[::1]', '0.0.0.0', 'my-host.local']),
        port=st.integers(min_value=1024, max_value=65535),
        prefix_sgr=st.sampled_from(['', '\x1b[1m', '\x1b[0;32;1m']),
        suffix=st.sampled_from([' (Press CTRL+C to quit)\n', '\x1b[0m (Press CTRL+C to quit)\n', '\x1b[0m\n', '\n', '\r\n']),
        split_offset=st.integers(min_value=1, max_value=3),
    )
    @example(host='127.0.0.1', port=51842, prefix_sgr='', suffix=' (Press CTRL+C to quit)\r\n', split_offset=2)
    @example(host='127.0.0.1', port=4200, prefix_sgr='\x1b[1m', suffix='\x1b[0m (Press CTRL+C to quit)\n', split_offset=2)
    def test_split_port_with_or_without_ansi_always_captures_full_clean_url(
        self, host, port, prefix_sgr, suffix, split_offset
    ):
        url = f'http://{host}:{port}'
        port_text = str(port)
        cut = min(split_offset, len(port_text) - 1)
        chunk1 = f'INFO:     Uvicorn running on {prefix_sgr}http://{host}:{port_text[:cut]}'
        chunk2 = f'{port_text[cut:]}{suffix}'
        self.assertEqual('none', self.evaluate_chunks(chunk1)['outcome'])
        result = self.evaluate_chunks(chunk1, chunk2)
        self.assertEqual('done', result['outcome'], result)
        self.assertEqual(url, result['url'])
        self.assertNotIn('\x1b', str(result['url']))

    @given(
        early_prefix=st.sampled_from(['WARNING: docs at ', 'INFO: proxy ', 'Help: ']),
        early_port=st.integers(min_value=1024, max_value=65535),
        failure_line=st.sampled_from([
            'SyntaxError: invalid syntax\n',
            'ERROR:    [WinError 10048] Only one usage of each socket address\n',
            "ERROR:    [Errno 13] error while attempting to bind on address ('127.0.0.1', 80): permission denied\n",
            'bash: line 1: python: command not found\n',
            'Fatal Python error: Segmentation fault\n',
            'ERROR:    Application startup failed. Exiting.\n',
        ]),
    )
    def test_early_url_followed_by_startup_failure_always_breaks(
        self, early_prefix, early_port, failure_line
    ):
        early_line = f'{early_prefix}http://127.0.0.1:{early_port}\n'
        result = self.evaluate_lines(early_line, failure_line)
        self.assertEqual('break', result['outcome'], result)
        self.assertIsNone(result['url'])


if __name__ == '__main__':
    unittest.main()
