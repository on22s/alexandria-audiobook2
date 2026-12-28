"""Regression tests for EXT-UI-MED bundle (#3228 Part 2, #3507, #3570, #3379)."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import external_tts_capabilities as capabilities
import external_tts_client as client_mod
from tests.test_external_tts_capabilities import (
    SIZE_ERROR_TEXT,
    clone_parameters,
    design_parameters,
    parameter,
    schema,
)
from utils import atomic_json_write
from tests.frontend_source import build_frontend_js_dir

APP_DIR = Path(__file__).resolve().parent.parent
APP_CORE_JS = (build_frontend_js_dir() / 'app-core.js')
APP_WORKBENCH_JS = APP_DIR / "static" / "js" / "app-kishirika-system-stats.js"
APP_TTS_CAP_JS = APP_DIR / "static" / "js" / "app-tts-capabilities.js"


class ScriptCancellationFailureJsTests(unittest.TestCase):
    """#3228 Part 2: failed or stalled Cancel keeps timer and status polling alive."""

    def _run_cancel_harness(self, body):
        harness = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const coreSource = fs.readFileSync(process.argv[1], 'utf8');
const wbSource = fs.readFileSync(process.argv[2], 'utf8');

const elements = new Map();
function el(id) {
    if (!elements.has(id)) {
        elements.set(id, {
            id,
            textContent: '',
            innerText: '',
            innerHTML: '',
            title: '',
            value: '',
            disabled: false,
            hidden: true,
            style: { display: '' },
            children: [],
            setAttribute(name, value) { this[name] = String(value); },
            removeAttribute(name) { delete this[name]; },
            classList: {
                _set: new Set(),
                add(c) { this._set.add(c); },
                remove(c) { this._set.delete(c); },
                contains(c) { return this._set.has(c); },
            },
            appendChild(child) { this.children.push(child); return child; },
        });
    }
    return elements.get(id);
}

const timers = [];
const deadlines = new Map();
const toasts = [];
const terminalEvents = [];
const pauseResets = [];
const context = {
    window: null,
    console: { log() {}, error() {}, warn() {} },
    document: {
        hidden: false,
        getElementById: el,
        createTextNode: text => ({ text }),
    },
    AbortController,
    Date,
    Math,
    Number,
    String,
    Array,
    Object,
    Map,
    Set,
    Promise,
    Error,
    JSON,
    URLSearchParams,
    setTimeout(fn, ms) {
        if (ms === 1000) {
            timers.push(fn);
        } else {
            deadlines.set(fn, ms);
        }
        return fn;
    },
    clearTimeout(fn) {
        deadlines.delete(fn);
    },
    t: (key, english, values = {}) => Object.keys(values).reduce(
        (text, name) => text.split('{' + name + '}').join(String(values[name])),
        String(english)
    ),
    escapeHtml: s => String(s),
    showToast: (msg, tone) => toasts.push({ msg, tone }),
    getActionErrorMessage: (prefix, err, recovery) => `${prefix}: ${err?.message || err}. ${recovery}`,
    _resetPauseBtn: id => pauseResets.push(id),
    _pollGen: {},
    currentTabName: 'script',
    notifyJobDone() {},
    onScriptTaskTerminal: state => terminalEvents.push(state.status),
    isCurrentScriptRecoveryRun: () => true,
    getScriptAdmissionByToken: () => null,
    isScriptStopped: s => !s?.running,
    syncPauseButton() {},
    createTaskLogRenderer: () => () => {},
    renderActivity() {},
    renderScriptTabProgress() {},
    renderManualRequest() {},
    getTaskCompletionOutcome: s => s?.status || 'finished',
};
context.window = context;
vm.createContext(context);

function evalSlice(src, startMarker, endMarker) {
    const start = src.indexOf(startMarker);
    const end = src.indexOf(endMarker, start);
    if (start < 0 || end < 0) {
        throw new Error(`Slice not found: ${startMarker} .. ${endMarker}`);
    }
    vm.runInContext(src.slice(start, end), context);
}

evalSlice(coreSource, 'const API = {', 'function getTaskLogUpdate(');
evalSlice(coreSource, 'async function cancelTask(', '// Same "unknown error" fallback');
evalSlice(coreSource, 'window.cancelScript =', 'window.pauseResumeScript');
evalSlice(coreSource, 'function _startPolling(', '// A run can pause ITSELF');
evalSlice(coreSource, 'function syncSnapshotButton(', '// Manual transport');
evalSlice(coreSource, 'async function pollLogs(', '// --- Script tab progress');
evalSlice(wbSource, 'function applySystemStatusText(', 'let _systemStatsPending');
evalSlice(wbSource, 'function formatDuration(', 'function pollLmStudioStatus()');

const settle = () => new Promise(resolve => setImmediate(resolve));
async function runPollTick() {
    const next = timers.shift();
    if (next) { await next(); }
    await settle();
}

(async () => {
""" + body + r"""
})().catch(err => {
    console.error(err);
    process.exitCode = 1;
});
"""
        result = subprocess.run(
            ["node", "-e", harness, str(APP_CORE_JS), str(APP_WORKBENCH_JS)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(0, result.returncode, result.stderr)

    def test_failed_cancel_network_and_http_400_503_keep_timer_and_polling_alive(self):
        self._run_cancel_harness(r"""
for (const failureMode of ['network', 'http400', 'http503']) {
    timers.length = 0;
    deadlines.clear();
    toasts.length = 0;
    terminalEvents.length = 0;
    el('sys-eta').style.display = 'none';
    el('sys-eta-val').textContent = '';
    el('btn-cancel-script').disabled = false;
    el('script-cancellation-status').hidden = true;
    el('script-cancellation-status').textContent = '';

    let worker = { running: true, logs: [], elapsed_seconds: 120, label: 'Script' };
    let cancelCalls = 0;
    context.fetch = async (url) => {
        if (url === '/api/generate_script/cancel') {
            cancelCalls++;
            if (failureMode === 'network') {
                throw new Error('ClientDisconnect network failure');
            }
            const status = failureMode === 'http400' ? 400 : 503;
            return {
                ok: false,
                status,
                statusText: status === 400 ? 'Bad Request' : 'Service Unavailable',
                json: async () => ({ detail: status === 400 ? 'ClientDisconnect' : 'Busy' }),
            };
        }
        assert(['/api/status/eta', '/api/status/script'].includes(url), 'unexpected url: ' + url);
        return { ok: true, status: 200, json: async () => worker };
    };

    context.pollScriptLogs('script', null, 0);
    await context.updateEtaStatus();
    await settle();
    assert.strictEqual(el('sys-eta').style.display, 'flex');
    assert.match(el('sys-eta-val').textContent, /2m 0s/);

    worker.elapsed_seconds = 135;
    const accepted = await context.cancelScript();
    await settle();
    assert.strictEqual(accepted, false, failureMode + ': cancel must report false');
    assert.strictEqual(cancelCalls, 1);
    assert.strictEqual(el('btn-cancel-script').disabled, false, failureMode + ': cancel button must re-enable');
    assert.strictEqual(el('script-cancellation-status').hidden, false);
    assert.match(el('script-cancellation-status').textContent, /not confirmed/i);
    assert.match(el('sys-eta-val').textContent, /2m 15s/, failureMode + ': timer must keep advancing');
    assert.strictEqual(toasts.length, 1, failureMode + ': user must get warning toast');
    assert.strictEqual(timers.length, 1, failureMode + ': status poll must remain scheduled');

    // Worker finishes cancelling on backend -> next poll observes it and clears timer/hint.
    worker = { running: false, logs: [], status: 'cancelled' };
    await runPollTick();
    await context.updateEtaStatus();
    assert.strictEqual(el('script-cancellation-status').hidden, true);
    assert.strictEqual(el('sys-eta').style.display, 'none');
    assert(terminalEvents.includes('cancelled'));
    assert.strictEqual(timers.length, 0);
}
""")

    def test_stalled_cancel_post_times_out_restores_button_and_allows_retry(self):
        self._run_cancel_harness(r"""
let worker = { running: true, logs: [], elapsed_seconds: 60, label: 'Script' };
let cancelAttempts = 0;
let abortedSignals = 0;
context.fetch = async (url, options) => {
    if (url === '/api/generate_script/cancel') {
        cancelAttempts++;
        if (cancelAttempts === 1) {
            assert(options && options.signal, 'cancel POST must carry an AbortSignal deadline');
            options.signal.addEventListener('abort', () => { abortedSignals++; });
            return new Promise(() => {});
        }
        return { ok: true, status: 200, json: async () => ({ status: 'cancelling' }) };
    }
    return { ok: true, status: 200, json: async () => worker };
};

context.pollScriptLogs('script', null, 0);
await context.updateEtaStatus();
await settle();

const firstCancel = context.cancelScript();
await settle();
assert.strictEqual(el('btn-cancel-script').disabled, true, 'button disabled while cancel is in flight');
// Duplicate click while pending is ignored.
assert.strictEqual(await context.cancelScript(), false);
assert.strictEqual(cancelAttempts, 1);

// Fire the 10s cancel deadline.
assert.strictEqual(deadlines.size, 1, 'cancel POST must register a deadline timer');
const [[expireFn, ms]] = [...deadlines.entries()];
assert.strictEqual(ms, 10000);
worker.elapsed_seconds = 70;
expireFn();
const accepted1 = await firstCancel;
await settle();

assert.strictEqual(accepted1, false);
assert.strictEqual(abortedSignals, 1, 'deadline must abort the hung fetch');
assert.strictEqual(el('btn-cancel-script').disabled, false, 'button must re-enable after timeout');
assert.match(el('script-cancellation-status').textContent, /not confirmed/i);
assert.match(toasts.at(-1).msg, /Cancellation of script generation was not confirmed/i);
assert(!toasts.at(-1).msg.includes('voice save'), 'cancel timeout must not show voice-save timeout text');
assert.match(el('sys-eta-val').textContent, /1m 10s/, 'ETA timer must keep advancing');

// Untimed cancelTask callers keep default untimed POST behavior (no deadline timer).
const untimedOk = await context.cancelTask('/api/generate_script/cancel');
assert.strictEqual(untimedOk, true);
assert.strictEqual(deadlines.size, 0);

// Retry now succeeds cleanly.
const accepted2 = await context.cancelScript();
assert.strictEqual(accepted2, true);
assert.strictEqual(cancelAttempts, 3);
assert.strictEqual(pauseResets.at(-1), 'btn-pause-script');
assert.match(el('script-cancellation-status').textContent, /Waiting for the worker to stop/);

worker = { running: false, logs: [], status: 'cancelled' };
await runPollTick();
await context.updateEtaStatus();
assert.strictEqual(el('script-cancellation-status').hidden, true);
assert.strictEqual(el('sys-eta').style.display, 'none');
""")

    def test_successful_cancel_preserves_normal_and_published_cleanup_hints(self):
        self._run_cancel_harness(r"""
for (const replyStatus of ['cancelling', 'published_cleanup_stop']) {
    timers.length = 0;
    deadlines.clear();
    pauseResets.length = 0;
    el('btn-cancel-script').disabled = false;
    el('script-cancellation-status').hidden = true;
    let worker = { running: true, logs: [], elapsed_seconds: 30, label: 'Script' };
    context.fetch = async (url) => {
        if (url === '/api/generate_script/cancel') {
            return { ok: true, status: 200, json: async () => ({ status: replyStatus }) };
        }
        return { ok: true, status: 200, json: async () => worker };
    };
    context.pollScriptLogs('script', null, 0);
    await settle();
    const accepted = await context.cancelScript();
    assert.strictEqual(accepted, true);
    assert.strictEqual(pauseResets.at(-1), 'btn-pause-script');
    if (replyStatus === 'published_cleanup_stop') {
        assert.match(el('script-cancellation-status').textContent, /already published/i);
    } else {
        assert.match(el('script-cancellation-status').textContent, /Waiting for the worker to stop/i);
    }
    worker = { running: false, logs: [], status: 'cancelled' };
    await runPollTick();
    assert.strictEqual(el('script-cancellation-status').hidden, true);
    assert.strictEqual(el('btn-cancel-script').disabled, false);
}
""")


class ExternalTtsIndentedRequestSizeTests(unittest.TestCase):
    """#3570: ExternalTTSClient._dispatch checks written indented UTF-8 bytes."""

    def test_precheck_rejects_when_compact_fits_but_indented_exceeds_limit(self):
        # 400 short strings: compact JSON is ~2.3 KiB, indented JSON is ~4.4 KiB.
        args = ["s" for _ in range(400)]
        sample_request = {
            "version": client_mod.PROTOCOL_VERSION,
            "id": "0" * 32,
            "url": "http://127.0.0.1:7860",
            "operation": "predict",
            "args": args,
            "kwargs": {},
        }
        compact_size = len(json.dumps(sample_request).encode("utf-8"))
        indented_size = capabilities.get_protocol_document_bytes(sample_request)
        self.assertLess(compact_size, indented_size)
        limit = (compact_size + indented_size) // 2
        self.assertLessEqual(compact_size, limit)
        self.assertGreater(indented_size, limit)

        tts_client = client_mod.ExternalTTSClient("http://127.0.0.1:7860", timeout=5.0)
        start_called = False

        def fail_start():
            nonlocal start_called
            start_called = True
            raise AssertionError("worker must not start for an oversized indented request")

        with patch.object(client_mod, "MAX_REQUEST_BYTES", limit), \
             patch.object(tts_client, "_start", side_effect=fail_start):
            with self.assertRaisesRegex(ValueError, "byte limit"):
                tts_client._dispatch("predict", args, {}, retire_worker=False)
        self.assertFalse(start_called)

    def test_exact_indented_boundary_and_non_ascii_utf8_match_atomic_json_write(self):
        # Include multibyte non-ASCII characters (ensure_ascii=False).
        non_ascii = "\u3042\u3044\u3046\u00e9"  # 11 UTF-8 bytes
        args = [non_ascii, "a" * 20]
        request_id = "f" * 32
        sample_request = {
            "version": client_mod.PROTOCOL_VERSION,
            "id": request_id,
            "url": "http://127.0.0.1:7860",
            "operation": "predict",
            "args": args,
            "kwargs": {},
        }
        with tempfile.TemporaryDirectory() as folder:
            req_path = os.path.join(folder, "request.json")
            atomic_json_write(sample_request, req_path, allow_nonatomic_fallback=False)
            exact_written = os.path.getsize(req_path)
        self.assertEqual(exact_written, capabilities.get_protocol_document_bytes(sample_request))

        tts_client = client_mod.ExternalTTSClient("http://127.0.0.1:7860", timeout=5.0)

        # At exact_written - 1: rejected before _start.
        with patch.object(client_mod, "MAX_REQUEST_BYTES", exact_written - 1), \
             patch.object(tts_client, "_start", side_effect=AssertionError("should not start")):
            with self.assertRaisesRegex(ValueError, "byte limit"):
                tts_client._dispatch("predict", args, {}, retire_worker=False)

        # At exact_written: pre-check passes and reaches _start.
        reached_start = False

        class _StopAfterStart(RuntimeError):
            pass

        def record_start():
            nonlocal reached_start
            reached_start = True
            raise _StopAfterStart("passed pre-check")

        with patch.object(client_mod, "MAX_REQUEST_BYTES", exact_written), \
             patch.object(tts_client, "_start", side_effect=record_start):
            with self.assertRaises(_StopAfterStart):
                tts_client._dispatch("predict", args, {}, retire_worker=False)
        self.assertTrue(reached_start)

    def test_postcheck_rejects_after_copy_external_inputs_before_writing_request_json(self):
        tts_client = client_mod.ExternalTTSClient("http://127.0.0.1:7860", timeout=5.0)
        args = ["hello"]
        expanded_args = ["x" for _ in range(120)]
        base_request = {
            "version": client_mod.PROTOCOL_VERSION,
            "id": "0" * 32,
            "url": "http://127.0.0.1:7860",
            "operation": "predict",
            "args": args,
            "kwargs": {},
        }
        expanded_request = {**base_request, "args": expanded_args}
        compact_expanded = len(json.dumps(expanded_request).encode("utf-8"))
        indented_expanded = capabilities.get_protocol_document_bytes(expanded_request)
        limit = (compact_expanded + indented_expanded) // 2
        self.assertLessEqual(capabilities.get_protocol_document_bytes(base_request), limit)
        self.assertLessEqual(compact_expanded, limit)
        self.assertGreater(indented_expanded, limit)

        with tempfile.TemporaryDirectory() as folder:
            class _FakeDir:
                name = folder

            class _FakeProcess:
                pid = None

                def poll(self):
                    return 0

            tts_client._resources.directory = _FakeDir()
            tts_client._resources.process = _FakeProcess()
            try:
                with patch.object(client_mod, "MAX_REQUEST_BYTES", limit), \
                     patch.object(tts_client, "_start", return_value=None), \
                     patch.object(tts_client._resources, "stop", return_value=None), \
                     patch.object(client_mod, "copy_external_inputs",
                                  return_value={"args": expanded_args, "kwargs": {}}):
                    with self.assertRaisesRegex(ValueError, "byte limit"):
                        tts_client._dispatch("predict", args, {}, retire_worker=False)
                self.assertFalse(os.path.exists(os.path.join(folder, "request.json")),
                                 "request.json must not be written when post-check fails")
            finally:
                tts_client._resources.process = None
                tts_client._resources.directory = None

    def test_postcheck_exact_boundary_allows_equal_and_rejects_one_byte_over(self):
        """Exact MAX_REQUEST_BYTES after copy_external_inputs writes request.json; +1 byte rejects."""
        tts_client = client_mod.ExternalTTSClient("http://127.0.0.1:7860", timeout=5.0)
        args = ["hello"]
        expanded_args = ["x" for _ in range(40)]
        expanded_request = {
            "version": client_mod.PROTOCOL_VERSION,
            "id": "0" * 32,
            "url": "http://127.0.0.1:7860",
            "operation": "predict",
            "args": expanded_args,
            "kwargs": {},
        }
        exact_bytes = capabilities.get_protocol_document_bytes(expanded_request)

        with tempfile.TemporaryDirectory() as folder:
            class _FakeDir:
                name = folder

            class _FakeProcess:
                pid = None

                def poll(self):
                    return 0

            class _StopAtWrite(RuntimeError):
                pass

            tts_client._resources.directory = _FakeDir()
            tts_client._resources.process = _FakeProcess()
            try:
                # At exact_bytes: post-check MUST pass and reach atomic_json_write.
                write_called = False

                def record_write(data, path, **kwargs):
                    nonlocal write_called
                    write_called = True
                    self.assertEqual(exact_bytes, capabilities.get_protocol_document_bytes(data))
                    raise _StopAtWrite("reached atomic_json_write")

                with patch.object(client_mod, "MAX_REQUEST_BYTES", exact_bytes), \
                     patch.object(tts_client, "_start", return_value=None), \
                     patch.object(tts_client._resources, "stop", return_value=None), \
                     patch.object(client_mod, "copy_external_inputs",
                                  return_value={"args": expanded_args, "kwargs": {}}), \
                     patch.object(client_mod, "atomic_json_write", side_effect=record_write):
                    with self.assertRaises(_StopAtWrite):
                        tts_client._dispatch("predict", args, {}, retire_worker=False)
                self.assertTrue(write_called, "exact MAX_REQUEST_BYTES post-copy must pass post-check")

                # At exact_bytes - 1: post-check MUST reject before atomic_json_write.
                with patch.object(client_mod, "MAX_REQUEST_BYTES", exact_bytes - 1), \
                     patch.object(tts_client, "_start", return_value=None), \
                     patch.object(tts_client._resources, "stop", return_value=None), \
                     patch.object(client_mod, "copy_external_inputs",
                                  return_value={"args": expanded_args, "kwargs": {}}), \
                     patch.object(client_mod, "atomic_json_write",
                                  side_effect=AssertionError("must not write oversized request")):
                    with self.assertRaisesRegex(ValueError, "byte limit"):
                        tts_client._dispatch("predict", args, {}, retire_worker=False)
            finally:
                tts_client._resources.process = None
                tts_client._resources.directory = None


class WorkingDesignCompactRowTests(unittest.TestCase):
    """#3379: Setup shows a working external design endpoint when its full row does not fit."""

    def test_working_design_row_compacts_instead_of_dropping_design_from_report(self):
        minimal_design = [
            parameter("description", "str"),
            parameter("sample_text", "str"),
            parameter("seed", "int"),
        ]
        maximal_design = design_parameters()

        for label, endpoint, entries in (
            ("minimal_working", "/voice_design", minimal_design),
            ("maximal_working", "/generate_voice_design", maximal_design),
        ):
            with self.subTest(label=label):
                base_meta = schema(design_endpoint=endpoint, design_entries=entries)
                full_report = capabilities.build_capability_report("http://fixture", base_meta)
                self.assertEqual("supported", full_report["operations"]["design"]["status"])
                self.assertEqual(endpoint, full_report["operations"]["design"]["endpoint"])

                full_size = capabilities.get_protocol_response_bytes({"capabilities": full_report})
                # Compute compact size directly.
                compact_design = capabilities._design_size_limited_report({endpoint: {}})
                compact_candidate = json.loads(json.dumps(full_report))
                compact_candidate["operations"]["design"] = compact_design
                for op in ("custom", "clone"):
                    compact_candidate["operations"][op]["features"]["design_preview"] = False
                compact_candidate["unsupported_operations"] = list(capabilities.UNSUPPORTED_OPERATIONS)
                compact_size = capabilities.get_protocol_response_bytes({"capabilities": compact_candidate})

                # Compact row must be strictly smaller than even the smallest working design row!
                self.assertLess(compact_size, full_size, f"{label}: compact row must be smaller than full working row")

                # 1. At exact full_size: full working row fits unchanged.
                with patch.object(capabilities, "MAX_PROTOCOL_RESPONSE_BYTES", full_size):
                    fits_full = capabilities.build_capability_report("http://fixture", base_meta)
                self.assertEqual("supported", fits_full["operations"]["design"]["status"])
                self.assertEqual(endpoint, fits_full["operations"]["design"]["endpoint"])

                # 2. One byte under full_size (and down to exact compact_size): compact row IS returned!
                for budget in (full_size - 1, compact_size):
                    with patch.object(capabilities, "MAX_PROTOCOL_RESPONSE_BYTES", budget):
                        compacted = capabilities.build_capability_report("http://fixture", base_meta)
                    self.assertLessEqual(capabilities.get_protocol_response_bytes({"capabilities": compacted}), budget)
                    self.assertIn("design", compacted["operations"])
                    self.assertTrue(capabilities.is_design_report_size_limited(compacted["operations"]["design"]))
                    self.assertEqual([endpoint], compacted["operations"]["design"]["declared_aliases"])
                    self.assertEqual(SIZE_ERROR_TEXT, compacted["operations"]["design"]["error"])

                # 3. One byte under compact_size: graceful fallback to main's report within budget.
                with patch.object(capabilities, "MAX_PROTOCOL_RESPONSE_BYTES", compact_size - 1):
                    fallback = capabilities.build_capability_report("http://fixture", base_meta)
                main_report = capabilities._build_main_capability_report("http://fixture", base_meta)[0]
                self.assertEqual(main_report, fallback)
                self.assertNotIn("design", fallback["operations"])

    def test_compact_working_design_row_validates_and_renders_in_setup_js(self):
        base_meta = schema(design_endpoint="/generate_voice_design", design_entries=design_parameters())
        full_report = capabilities.build_capability_report("http://fixture", base_meta)
        full_size = capabilities.get_protocol_response_bytes({"capabilities": full_report})
        with patch.object(capabilities, "MAX_PROTOCOL_RESPONSE_BYTES", full_size - 1):
            compact_report = capabilities.build_capability_report("http://fixture", base_meta)
        self.assertTrue(capabilities.is_design_report_size_limited(compact_report["operations"]["design"]))

        script = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const source = fs.readFileSync(process.argv[1], 'utf8');
const report = JSON.parse(process.argv[2]);
const sizeError = process.argv[3];

function makeEl(tag) {
    return {
        tagName: tag,
        textContent: '',
        children: [],
        replaceChildren(...items) { this.children = [...items]; },
        appendChild(child) { this.children.push(child); return child; },
    };
}
const results = makeEl('div');
const context = {
    document: {
        getElementById: id => (id === 'tts-external-capabilities-results' ? results : null),
        createElement: tag => makeEl(tag),
    },
    t: (_key, english, values = {}) => Object.keys(values).reduce(
        (text, name) => text.split('{' + name + '}').join(String(values[name])),
        String(english)
    ),
};
vm.createContext(context);
vm.runInContext(source, context);

assert.strictEqual(context.validateTtsExternalCapabilitiesReport(report), true);
context.renderTtsExternalCapabilitiesReport(report);
const lines = results.children.map(c => c.textContent);
const designLine = lines.find(l => l.startsWith('design:'));
assert(designLine, 'Setup must render the compact design row');
assert(designLine.includes(sizeError), designLine);
assert(designLine.includes('Declared aliases: /generate_voice_design.'), designLine);
"""
        res = subprocess.run(
            ["node", "-e", script, str(APP_TTS_CAP_JS), json.dumps(compact_report), SIZE_ERROR_TEXT],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(0, res.returncode, res.stderr)


if __name__ == "__main__":
    unittest.main()
