"""Selected launcher model and startup handlers reach the app cleanly."""
import copy
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import unittest
from urllib.request import urlopen

from hypothesis import example, given, strategies as st

from lmstudio_settings import get_active_llm_config
from tests import hypothesis_profile
from tests.test_support import read_fixture_pipe

ROOT = Path(__file__).resolve().parents[2]

_NODE_EVALUATOR = r"""
const path = require('node:path');
const readline = require('node:readline');

function compileEvent(raw) {
  const match = /^\/(.+)\/([a-z]*)$/s.exec(raw);
  if (!match) {
    throw new Error('Invalid Pinokio event regex: ' + raw);
  }
  return new RegExp(match[1], match[2]);
}

function loadStartLlm(filePath) {
  const resolved = path.resolve(filePath);
  delete require.cache[resolved];
  return require(resolved);
}

function evaluateLog(filePath, lines) {
  const descriptor = loadStartLlm(filePath);
  const steps = descriptor.run;
  const shellIndex = steps.findIndex(step => step.method === 'shell.run');
  const shell = steps[shellIndex];
  const handlers = (shell.params.on || []).map(handler => ({
    ...handler,
    regex: compileEvent(handler.event),
  }));
  const localSet = steps.slice(shellIndex + 1).find(step => step.method === 'local.set');
  const template = localSet && localSet.params && localSet.params.llm_url ? localSet.params.llm_url : null;

  for (const line of lines) {
    const breakHit = handlers.find(handler => handler.break === true && handler.regex.test(line));
    const doneHit = handlers
      .filter(handler => handler.done === true)
      .map(handler => ({ handler, match: handler.regex.exec(line) }))
      .find(item => item.match);
    if (breakHit && doneHit) {
      return {
        outcome: 'overlap',
        url: doneHit.match[1] ?? null,
        llm_url: null,
        matched_line: line,
      };
    }
    if (breakHit) {
      return {
        outcome: 'break',
        url: null,
        llm_url: null,
        matched_line: line,
      };
    }
    if (doneHit) {
      const captured = doneHit.match[1] ?? null;
      const llmUrl = template && captured !== null
        ? template.replace('{{input.event[1]}}', captured)
        : null;
      return {
        outcome: 'done',
        url: captured,
        llm_url: llmUrl,
        matched_line: line,
      };
    }
  }
  return { outcome: 'none', url: null, llm_url: null, matched_line: null };
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', raw => {
  if (!raw.trim()) return;
  const payload = JSON.parse(raw);
  process.stdout.write(JSON.stringify(evaluateLog(payload.path, payload.lines)) + '\n');
});
"""

HEALTHY_LLAMA_STARTUP = (
    "ggml_cuda_init: found 1 ROCm devices:",
    "llama_model_loader: loaded meta data with 24 key-value pairs and 291 tensors",
    "llm_load_tensors: offloading 40 repeating layers to GPU",
    "llama_new_context_with_model: n_ctx = 8192",
    "INFO:     Started server process [12345]",
    "INFO:     Waiting for application startup.",
    "INFO:     Application startup complete.",
    "INFO:     Uvicorn running on http://127.0.0.1:51842 (Press CTRL+C to quit)",
)


class _NodeStartLlmEvaluator:
    """Persistent Node.js worker that evaluates start_llm.js handlers with V8 RegExp."""

    def __init__(self):
        self._process = subprocess.Popen(
            ['node', '-e', _NODE_EVALUATOR],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding='utf-8',
        )

    def evaluate(self, path: str, lines: list[str] | tuple[str, ...]) -> dict[str, str | None]:
        stdin, stdout = self._process.stdin, self._process.stdout
        if stdin is None or stdout is None:
            raise AssertionError('Node evaluator pipes are closed')
        stdin.write(json.dumps({'path': path, 'lines': list(lines)}) + '\n')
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


class StartLlmModelProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._evaluator = _NodeStartLlmEvaluator()

    @classmethod
    def tearDownClass(cls):
        cls._evaluator.close()

    def start_llm_path(self):
        return os.environ.get('START_LLM_BASELINE', str(ROOT / 'start_llm.js'))

    def descriptor(self):
        path=self.start_llm_path()
        result=subprocess.run(['node','-e','process.stdout.write(JSON.stringify(require(process.argv[1])))',path],
            capture_output=True,text=True,check=True)
        return json.loads(result.stdout)

    def evaluate_lines(self, *lines: str) -> dict[str, str | None]:
        return self._evaluator.evaluate(self.start_llm_path(), lines)

    def test_selected_models_replace_stale_local_profile_and_mirror(self):
        descriptor=self.descriptor();steps=descriptor['run']
        shell=next(step for step in steps if step['method']=='shell.run')
        save=next(step for step in steps if step['method']=='json.set')
        self.assertGreater(steps.index(save),steps.index(shell))
        self.assertEqual(shell['when'],save['when'])
        self.assertIn('--model={{args.model}}',shell['params']['message']['_'])
        self.assertTrue(shell['params']['on'][0]['done'])
        for mode in ('local','remote'):
            for model in ('Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q8_K_P.gguf','Qwen2.5-14B-Instruct-Q6_K.gguf','models/another model.gguf'):
                with self.subTest(mode=mode,model=model):
                    config={'llm_mode':mode,'llm':{'model_name':'old','base_url':'old-url'},
                            'llm_local':{'model_name':'old-local','base_url':'old-local-url','temperature':.7},
                            'llm_remote':{'model_name':'cloud','base_url':'https://remote/v1'},'other':{'retain':1}}
                    remote=copy.deepcopy(config['llm_remote'])
                    updates=save['params']['app/config.json']
                    for key,value in updates.items():
                        value={'{{args.model}}':model,'{{local.llm_url}}':'http://127.0.0.1:51842/v1'}.get(value,value)
                        parts=key.split('.');target=config
                        for part in parts[:-1]:target=target.setdefault(part,{})
                        target[parts[-1]]=value
                    active=get_active_llm_config(config)
                    self.assertEqual(model,active['model_name'])
                    self.assertEqual('http://127.0.0.1:51842/v1',active['base_url'])
                    self.assertEqual(model,config['llm']['model_name'])
                    self.assertEqual('local',config['llm_mode'])
                    self.assertEqual(remote,config['llm_remote'])
                    self.assertEqual(.7,config['llm_local']['temperature'])
                    self.assertEqual({'retain':1},config['other'])

    def test_prerequisite_failure_returns_before_server_and_config_write(self):
        steps=self.descriptor()['run']
        failure=next(step for step in steps if step['method']=='script.return')
        self.assertLess(steps.index(failure),next(i for i,s in enumerate(steps) if s['method']=='shell.run'))
        self.assertIn("!exists(args.model)",failure['when'])
        self.assertIn("!exists('app/env')",failure['when'])
        self.assertEqual(1,sum(s['method']=='json.set' for s in steps))

    def test_on_handlers_define_anchored_ready_and_break_error_rules(self):
        steps = self.descriptor()['run']
        shell = next(step for step in steps if step['method'] == 'shell.run')
        handlers = shell['params']['on']
        done_handlers = [h for h in handlers if h.get('done') is True]
        break_handlers = [h for h in handlers if h.get('break') is True]
        self.assertEqual(1, len(done_handlers))
        self.assertGreaterEqual(len(break_handlers), 1)
        self.assertNotIn('break', done_handlers[0])
        self.assertTrue(all('done' not in h for h in break_handlers))
        local_set = next(step for step in steps[steps.index(shell) + 1:] if step['method'] == 'local.set')
        self.assertEqual('{{input.event[1]}}/v1', local_set['params']['llm_url'])

    def test_early_urls_before_bind_do_not_match_and_uvicorn_line_captures_bound_url(self):
        early_lines = (
            'WARNING: proxy configured at http://127.0.0.1:9999/docs',
            'llama_model_loader: - kv   5: general.source.url str = http://10.0.0.1:8080/model',
            'WARNING: documentation at http://docs.example.test/llama',
            'INFO: previous endpoint http://0.0.0.0:8000',
        )
        self.assertEqual('none', self.evaluate_lines(*early_lines)['outcome'])

        result = self.evaluate_lines(*early_lines, *HEALTHY_LLAMA_STARTUP)
        self.assertEqual('done', result['outcome'])
        self.assertEqual('http://127.0.0.1:51842', result['url'])
        self.assertEqual('http://127.0.0.1:51842/v1', result['llm_url'])

        # Multi-line Pinokio buffer check (matches Pinokio's matchAll(..., flags + 'g')).
        joined = self.evaluate_lines('\n'.join((*early_lines, *HEALTHY_LLAMA_STARTUP)))
        self.assertEqual('done', joined['outcome'])
        self.assertEqual('http://127.0.0.1:51842', joined['url'])
        self.assertEqual('http://127.0.0.1:51842/v1', joined['llm_url'])

        self.assertEqual('none', self.evaluate_lines('INFO:     Uvicorn running on unix socket /tmp/llm.sock')['outcome'])

        for line, expected_url in (
            ('INFO:     Uvicorn running on http://127.0.0.1:8000\n', 'http://127.0.0.1:8000'),
            ('INFO:     Uvicorn running on http://127.0.0.1:51842\r', 'http://127.0.0.1:51842'),
            ('INFO:     Uvicorn running on http://localhost:51842 (Press CTRL+C to quit)', 'http://localhost:51842'),
            ('INFO:     Uvicorn running on http://[::1]:51842 (Press CTRL+C to quit)', 'http://[::1]:51842'),
        ):
            with self.subTest(line=line):
                got = self.evaluate_lines(line)
                self.assertEqual('done', got['outcome'])
                self.assertEqual(expected_url, got['url'])
                self.assertEqual(f'{expected_url}/v1', got['llm_url'])

    def test_startup_error_lines_trigger_break_even_after_early_url(self):
        error_lines = (
            'Traceback (most recent call last):',
            "ModuleNotFoundError: No module named 'sse_starlette'",
            'ModuleNotFoundError during startup',
            "ImportError: cannot import name 'Llama' from 'llama_cpp'",
            'ImportError during startup',
            'OSError: [WinError 10048] Only one usage of each socket address is normally permitted',
            'OSError while loading shared library',
            'Error: failed to initialize llama backend',
            "ERROR:    [Errno 98] error while attempting to bind on address ('127.0.0.1', 51842): address already in use",
            '[Errno 98] address already in use',
            "[Errno 10048] error while attempting to bind on address ('127.0.0.1', 51842): only one usage of each socket address",
            'ERROR:    Application startup failed. Exiting.',
            'Application startup failed',
            'llama_load_model_from_file: failed to load model',
            'ValueError: Failed to load model from file: broken.gguf',
            '__main__.py: error: unrecognized arguments: --bogus',
        )
        for line in error_lines:
            with self.subTest(line=line):
                direct = self.evaluate_lines(line)
                self.assertEqual('break', direct['outcome'], line)
                self.assertIsNone(direct['url'])
                self.assertIsNone(direct['llm_url'])

                after_early = self.evaluate_lines('INFO: previous endpoint http://127.0.0.1:9000', line)
                self.assertEqual('break', after_early['outcome'], line)
                self.assertIsNone(after_early['url'])
                self.assertIsNone(after_early['llm_url'])

    def test_healthy_startup_lines_never_trigger_break_or_premature_done(self):
        non_terminal_lines = (
            *HEALTHY_LLAMA_STARTUP[:-1],
            'INFO:     error_count=0',
            'WARNING:  no errors during startup',
            'Booting...',
            'Nothing to serve, done.',
            'python -m llama_cpp.server --model=posError-7b.gguf',
            'llama_model_loader: loaded meta data from eoserror-fix.gguf',
            'python -m llama_cpp.server --model=my_OSError_test.gguf',
            'loading OSErrors-7b.gguf',
            # The terminal can deliver the line in two parts; the port is not complete yet.
            'INFO:     Uvicorn running on http://127.0.0.1:518',
        )
        for line in non_terminal_lines:
            with self.subTest(line=line):
                self.assertEqual('none', self.evaluate_lines(line)['outcome'], line)

        ready = self.evaluate_lines(HEALTHY_LLAMA_STARTUP[-1])
        self.assertEqual('done', ready['outcome'])
        self.assertEqual('http://127.0.0.1:51842', ready['url'])

    def steps_after_shell(self, event):
        """Run the steps after shell.run as Pinokio does; a skipped step passes null on."""
        script = """
const steps = require(process.argv[1]).run;
let input = {id: 1, event: JSON.parse(process.argv[2]) ?? undefined};
const exists = () => true, args = {model: 'model.gguf'}, local = {}, ran = [];
const render = value => typeof value !== 'string' ? value
  : value.replace(/{{(.+?)}}/g, (_, code) => eval(code));
Object.assign(local, steps.find(s => s.method === 'local.set').params);
for (const step of steps.slice(steps.findIndex(s => s.method === 'shell.run') + 1)) {
  if (step.when && !eval(step.when.slice(2, -2))) { input = null; continue; }
  ran.push(step.method);
  if (step.method === 'script.return') break;
  if (step.method === 'local.set') {
    input = Object.fromEntries(Object.entries(step.params).map(([k, v]) => [k, render(v)]));
    Object.assign(local, input);
  }
}
process.stdout.write(JSON.stringify({ran, llm_url: local.llm_url}));
"""
        result = subprocess.run(['node', '-e', script, self.start_llm_path(), json.dumps(event)],
            capture_output=True, text=True, check=True)
        return json.loads(result.stdout)

    def test_server_that_dies_without_a_known_error_line_leaves_the_config_alone(self):
        crash = ('llama_model_loader: loaded meta data', 'Segmentation fault (core dumped)', 'Killed',
                 'Illegal instruction (core dumped)')
        self.assertEqual('none', self.evaluate_lines(*crash)['outcome'])
        self.assertEqual({'ran': ['script.return'], 'llm_url': ''}, self.steps_after_shell(None))

        ready = self.steps_after_shell(['Uvicorn running on http://127.0.0.1:51842 ', 'http://127.0.0.1:51842'])
        self.assertEqual({'ran': ['local.set', 'json.set'], 'llm_url': 'http://127.0.0.1:51842/v1'}, ready)

    def test_real_uvicorn_bind_announcement_and_bind_conflict_match_js_handlers(self):
        ready_script = (
            "import uvicorn\n"
            "print('WARNING: proxy at http://127.0.0.1:9999/docs', flush=True)\n"
            "async def app(scope, receive, send):\n"
            "    await send({'type': 'http.response.start', 'status': 200, 'headers': []})\n"
            "    await send({'type': 'http.response.body', 'body': b'fixture-ready'})\n"
            "uvicorn.run(app, host='127.0.0.1', port=0, lifespan='off', access_log=False, use_colors=False)\n"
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
            self.assertIsNotNone(url)
            if url is None:
                return
            self.assertTrue(url.startswith('http://127.0.0.1:'), url)
            self.assertNotEqual('http://127.0.0.1:9999', url)
            self.assertEqual(f'{url}/v1', result['llm_url'])
            with urlopen(url, timeout=3) as response:
                self.assertEqual(b'fixture-ready', response.read())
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
                "import uvicorn\n"
                "async def app(scope, receive, send):\n"
                "    pass\n"
                f"uvicorn.run(app, host='127.0.0.1', port={busy_port}, lifespan='off', access_log=False, use_colors=False)\n"
            )
            conflict = subprocess.run(
                [sys.executable, '-u', '-c', conflict_script],
                capture_output=True,
                text=True,
                timeout=15,
            )
        self.assertNotEqual(0, conflict.returncode)
        conflict_lines = (conflict.stdout + '\n' + conflict.stderr).splitlines()
        outcome = self.evaluate_lines(*conflict_lines)
        self.assertEqual('break', outcome['outcome'], conflict_lines)


_IPV4_OCTET = st.integers(min_value=0, max_value=255)
_IPV4 = st.builds(lambda a, b, c, d: f'{a}.{b}.{c}.{d}', _IPV4_OCTET, _IPV4_OCTET, _IPV4_OCTET, _IPV4_OCTET)
_PORT = st.integers(min_value=1024, max_value=65535)
_PATH_SUFFIX = st.sampled_from(['', '/docs', '/v1', '/health', '/models/test'])
_EARLY_PREFIX = st.sampled_from([
    'WARNING: proxy at ',
    'INFO: previous endpoint ',
    'llama_model_loader: - kv 5: general.source.url str = ',
    'DEBUG: connecting to ',
])
_FAILURE_LINES = st.sampled_from([
    'Traceback (most recent call last):',
    "ModuleNotFoundError: No module named 'sse_starlette'",
    "ImportError: cannot import name 'Llama' from 'llama_cpp'",
    'OSError: [WinError 10048] Only one usage of each socket address is normally permitted',
    'Error: failed to load backend',
    "ERROR:    [Errno 98] error while attempting to bind on address ('127.0.0.1', 51842): address already in use",
    'ERROR:    Application startup failed. Exiting.',
    'llama_load_model_from_file: failed to load model',
])


class StartLlmHandlerPropertyTests(unittest.TestCase):
    """Property tests for start_llm.js ready-URL anchoring and error break handling."""

    @classmethod
    def setUpClass(cls):
        cls._evaluator = _NodeStartLlmEvaluator()

    @classmethod
    def tearDownClass(cls):
        cls._evaluator.close()

    def _start_llm_path(self) -> str:
        return os.environ.get('START_LLM_BASELINE', str(ROOT / 'start_llm.js'))

    def test_uses_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured)
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @given(
        early_prefix=_EARLY_PREFIX,
        early_ip=_IPV4,
        early_port=_PORT,
        early_path=_PATH_SUFFIX,
        bound_port=_PORT,
    )
    @example(
        early_prefix='WARNING: proxy at ',
        early_ip='127.0.0.1',
        early_port=9999,
        early_path='/docs',
        bound_port=51842,
    )
    def test_early_urls_never_hijack_bound_uvicorn_url(
        self, early_prefix, early_ip, early_port, early_path, bound_port
    ):
        early_line = f'{early_prefix}http://{early_ip}:{early_port}{early_path}'
        listen_line = f'INFO:     Uvicorn running on http://127.0.0.1:{bound_port} (Press CTRL+C to quit)'
        result = self._evaluator.evaluate(self._start_llm_path(), [early_line, listen_line])
        expected_url = f'http://127.0.0.1:{bound_port}'
        self.assertEqual('done', result['outcome'])
        self.assertEqual(expected_url, result['url'])
        self.assertEqual(f'{expected_url}/v1', result['llm_url'])

    @given(
        early_prefix=_EARLY_PREFIX,
        early_ip=_IPV4,
        early_port=_PORT,
        failure_line=_FAILURE_LINES,
    )
    @example(
        early_prefix='INFO: previous endpoint ',
        early_ip='127.0.0.1',
        early_port=9000,
        failure_line='ERROR:    Application startup failed. Exiting.',
    )
    def test_early_url_followed_by_failure_always_breaks(
        self, early_prefix, early_ip, early_port, failure_line
    ):
        early_line = f'{early_prefix}http://{early_ip}:{early_port}'
        result = self._evaluator.evaluate(self._start_llm_path(), [early_line, failure_line])
        self.assertEqual('break', result['outcome'])
        self.assertIsNone(result['url'])
        self.assertIsNone(result['llm_url'])
