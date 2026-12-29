"""Regression tests for Frontend Bug Bundle B2-FE (#4137, #4121, #4122, #4123)."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from tests.frontend_source import build_frontend_js_dir
from tests.test_ui_help_js import DOM_FIXTURE

STATIC = Path(__file__).resolve().parent.parent / 'static'
JS_DIR = build_frontend_js_dir(STATIC)
I18N_DIR = STATIC / 'i18n'


def _run_node(script, *args, timeout=20):
    handle = tempfile.NamedTemporaryFile('w', suffix='.js', delete=False, encoding='utf-8')
    try:
        with handle:
            handle.write(script)
        result = subprocess.run(
            ['node', handle.name, *map(str, args)],
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=timeout,
        )
    finally:
        Path(handle.name).unlink(missing_ok=True)
    return result


BASE_ASYNC_PREAMBLE = r'''
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const JS_DIR = process.argv[2];
const I18N_DIR = process.argv[3];

function turn() {
    return new Promise(resolve => setImmediate(resolve));
}

async function bounded(promise, label = 'operation') {
    let timer;
    try {
        return await Promise.race([
            promise,
            new Promise((_, reject) => {
                timer = setTimeout(() => reject(new Error(`${label} did not settle after deadline`)), 300);
            }),
        ]);
    } finally {
        clearTimeout(timer);
    }
}

function makeFakeTimers() {
    const timers = new Map();
    const intervals = new Map();
    let seq = 0;
    return {
        timers,
        intervals,
        setTimeout(fn, delay = 0) {
            const id = ++seq;
            timers.set(id, { id, fn, delay });
            return id;
        },
        clearTimeout(id) {
            timers.delete(id);
        },
        setInterval(fn, delay = 0) {
            const id = ++seq;
            intervals.set(id, { id, fn, delay });
            return id;
        },
        clearInterval(id) {
            intervals.delete(id);
        },
    };
}

function sliceBetween(source, startMarker, endMarker) {
    const start = source.indexOf(startMarker);
    assert(start >= 0, `Missing start marker: ${startMarker}`);
    const end = endMarker ? source.indexOf(endMarker, start) : source.length;
    assert(end > start, `Missing end marker: ${endMarker}`);
    return source.slice(start, end);
}

function loadLocaleInto(ctx, locale) {
    const raw = JSON.parse(fs.readFileSync(path.join(I18N_DIR, `ui.${locale}.json`), 'utf8'));
    const messages = {};
    for (const [k, v] of Object.entries(raw)) {
        if (k !== '_meta') { messages[k] = v; }
    }
    vm.runInContext(
        `uiCatalogs.set(${JSON.stringify(locale)}, ${JSON.stringify({ meta: raw._meta, messages })});`,
        ctx,
    );
    return messages;
}

let finished = false;
const unhandled = [];
process.on('unhandledRejection', reason => { unhandled.push(reason); });
process.on('beforeExit', () => {
    assert(finished, 'async test must reach its final assertion');
    assert.deepStrictEqual(unhandled, [], 'no unhandled rejections may escape');
});
'''


class HungPollersAndCachedFetchesTests(unittest.TestCase):
    """#4137: Seven frontend pollers and cached fetches must time out, abort, and recover."""

    def run_js(self, body):
        script = (
            BASE_ASYNC_PREAMBLE
            + "\n(async () => {\n"
            + body
            + "\nawait turn();\nfinished = true;\n})().catch(error => { console.error(error); process.exitCode = 1; });\n"
        )
        result = _run_node(script, JS_DIR, I18N_DIR)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_workspace_monitor_times_out_hung_registry_and_task_status_and_recovers(self):
        self.run_js(r'''
const core = fs.readFileSync(path.join(JS_DIR, 'app-core.js'), 'utf8');
const ws = fs.readFileSync(path.join(JS_DIR, 'app-workspace.js'), 'utf8');
const fake = makeFakeTimers();
const elements = {};
const makeNode = (tag = 'div') => ({
    tagName: tag.toUpperCase(),
    textContent: '',
    hidden: false,
    disabled: false,
    open: false,
    className: '',
    children: [],
    style: { display: '' },
    append(...nodes) { this.children.push(...nodes); },
    appendChild(node) { this.children.push(node); return node; },
    replaceChildren(...nodes) { this.children = [...nodes]; },
    remove() { this.removed = true; },
    setAttribute() {},
    addEventListener() {},
    querySelector(sel) {
        if (sel === 'details') {
            return this.children.find(c => c.tagName === 'DETAILS') || { open: false };
        }
        return null;
    },
});
const getEl = id => (elements[id] ||= makeNode());
const ctx = {
    AbortController,
    DOMException,
    Map,
    Set,
    console: { error() {}, debug() {} },
    setTimeout: fake.setTimeout,
    clearTimeout: fake.clearTimeout,
    window: {},
    currentTabName: 'home',
    document: {
        hidden: false,
        getElementById: getEl,
        createElement: makeNode,
        querySelector: () => null,
        addEventListener: () => {},
    },
    t: (_k, english, values = {}) => String(english).replace(/\{(\w+)\}/g, (m, n) => (Object.hasOwn(values, n) ? String(values[n]) : m)),
    formatDuration: s => `${s}s`,
    applySystemStatusText: (id, text) => { getEl(id).textContent = text; },
    renderActivity: (el, state) => { el.textContent = state.running ? 'running' : 'idle'; },
    getTaskLabel: name => name,
    TASK_LABELS: { script: 'Script generation' },
    refreshBookWorkspace: () => {},
    openTaskScreen: () => {},
    cancelTask: () => {},
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(sliceBetween(core, 'const API = {', 'function getTaskLogUpdate('), ctx);
vm.runInContext(ws, ctx);

const calls = [];
let mode = 'hang-registry';
let releaseStaleRegistry;
let releaseStaleTask;
ctx.fetch = async (url, options) => {
    calls.push({ url, options });
    if (mode === 'hang-registry') {
        return await new Promise(resolve => {
            releaseStaleRegistry = () => resolve({ ok: true, json: async () => ({ script: { running: true, ownership_unconfirmed: false } }) });
        });
    }
    if (mode === 'hang-task') {
        if (url === '/api/status') {
            return { ok: true, json: async () => ({ script: { running: true, ownership_unconfirmed: false } }) };
        }
        return await new Promise(resolve => {
            releaseStaleTask = () => resolve({ ok: true, json: async () => ({ running: true, logs: ['late'] }) });
        });
    }
    if (url === '/api/status') {
        return { ok: true, json: async () => ({ script: { running: true, ownership_unconfirmed: false } }) };
    }
    return { ok: true, json: async () => ({ running: true, logs: ['live-ok'] }) };
};

// 1. Hung /api/status must arm a finite deadline, abort, clear timer, and release pending guard.
const p1 = ctx.refreshWorkspaceMonitor();
await turn();
assert.strictEqual(calls.length, 1);
assert(calls[0].options && calls[0].options.signal, '/api/status poll must carry an AbortSignal');
await ctx.refreshWorkspaceMonitor();
assert.strictEqual(calls.length, 1, 'single-flight guard suppresses overlap while hung');
const deadline1 = [...fake.timers.values()].find(t => t.delay === 10000);
assert(deadline1, 'hung /api/status must arm a 10000 ms deadline timer');
deadline1.fn();
await bounded(p1, 'hung /api/status timeout');
assert.strictEqual(calls[0].options.signal.aborted, true, 'deadline must abort hung /api/status');
assert.strictEqual([...fake.timers.values()].filter(t => t.delay === 10000).length, 0, 'deadline timer cleared');
assert(getEl('workspace-monitor-feedback').textContent.includes('unavailable'));
releaseStaleRegistry();
await turn();

// 2. Hung per-task /api/status/script must also time out, abort, render stale card, and recover on next poll.
mode = 'hang-task';
const p2 = ctx.refreshWorkspaceMonitor();
await turn();
await turn();
assert.strictEqual(calls.length, 3);
assert.strictEqual(calls[2].url, '/api/status/script');
assert(calls[2].options && calls[2].options.signal, '/api/status/script poll must carry an AbortSignal');
const deadline2 = [...fake.timers.values()].find(t => t.delay === 10000);
assert(deadline2, 'hung /api/status/script must arm a 10000 ms deadline timer');
deadline2.fn();
await bounded(p2, 'hung /api/status/script timeout');
assert.strictEqual(calls[2].options.signal.aborted, true);
assert.strictEqual([...fake.timers.values()].filter(t => t.delay === 10000).length, 0);
releaseStaleTask();
await turn();

// 3. Recovery poll succeeds after timeout.
mode = 'recover';
await bounded(ctx.refreshWorkspaceMonitor(), 'workspace monitor recovery');
assert.strictEqual(calls.length, 5);
assert(getEl('workspace-monitor-feedback').textContent.includes('1 task reported running'));
''')

    def test_benchmark_status_times_out_hung_fetch_and_recovers(self):
        self.run_js(r'''
const core = fs.readFileSync(path.join(JS_DIR, 'app-core.js'), 'utf8');
const reports = fs.readFileSync(path.join(JS_DIR, 'app-reports.js'), 'utf8');
const fake = makeFakeTimers();
const elements = {};
const getEl = id => (elements[id] ||= { textContent: '', style: { display: '' }, disabled: false });
const ctx = {
    AbortController,
    DOMException,
    console: { error() {} },
    setTimeout: fake.setTimeout,
    clearTimeout: fake.clearTimeout,
    document: { hidden: false, getElementById: getEl },
    showToast: () => {},
    restoreTab: () => {},
    t: (_k, english, values = {}) => String(english).replace(/\{(\w+)\}/g, (m, n) => (Object.hasOwn(values, n) ? String(values[n]) : m)),
    formatUiSafetyText: (_k, english) => english,
    getIntlUiLocale: () => 'en',
};
vm.createContext(ctx);
vm.runInContext(sliceBetween(core, 'function showActionError(', 'function showConfirm('), ctx);
vm.runInContext(sliceBetween(core, 'const API = {', 'function getTaskLogUpdate('), ctx);
vm.runInContext(sliceBetween(core, 'const _pollGen =', '// A run can pause ITSELF'), ctx);
vm.runInContext(sliceBetween(core, 'function getTaskOwnershipMessage(', 'function renderActivity('), ctx);
vm.runInContext(sliceBetween(reports, 'let _benchmarkPreflightId =', null), ctx);

const calls = [];
let hang = true;
let releaseStale;
ctx.fetch = async (url, options) => {
    calls.push({ url, options });
    if (hang) {
        return await new Promise(resolve => {
            releaseStale = () => resolve({ ok: true, json: async () => ({ running: false, status: 'stale' }) });
        });
    }
    return { ok: true, json: async () => ({ running: false, status: 'completed', tasks: [{ status: 'done' }], logs: ['ok'] }) };
};

const p1 = ctx.refreshBenchmarkStatus();
await turn();
assert.strictEqual(calls.length, 1);
assert(calls[0].options && calls[0].options.signal, '/api/benchmark/status must carry AbortSignal');
await ctx.refreshBenchmarkStatus();
assert.strictEqual(calls.length, 1, 'pending guard suppresses overlap while hung');
const deadline = [...fake.timers.values()].find(t => t.delay === 10000);
assert(deadline, 'hung benchmark poll must arm 10000 ms deadline');
deadline.fn();
await bounded(p1, 'benchmark timeout');
assert.strictEqual(calls[0].options.signal.aborted, true);
assert.strictEqual([...fake.timers.values()].filter(t => t.delay === 10000).length, 0);
assert(getEl('benchmark-status').textContent.includes('unavailable'));
releaseStale();
await turn();

hang = false;
await bounded(ctx.refreshBenchmarkStatus(), 'benchmark recovery');
assert.strictEqual(calls.length, 2);
assert.strictEqual(getEl('benchmark-status').textContent, 'completed');
''')

    def test_calibre_capture_poll_times_out_hung_fetch_and_recovers(self):
        self.run_js(r'''
const core = fs.readFileSync(path.join(JS_DIR, 'app-core.js'), 'utf8');
const calibre = fs.readFileSync(path.join(JS_DIR, 'app-calibre.js'), 'utf8');
const fake = makeFakeTimers();
const ctx = {
    AbortController,
    DOMException,
    console: { error() {} },
    setTimeout: fake.setTimeout,
    clearTimeout: fake.clearTimeout,
    setInterval: fake.setInterval,
    clearInterval: fake.clearInterval,
    document: { getElementById: () => null, addEventListener: () => {} },
    window: {},
    t: (_k, english, values = {}) => String(english).replace(/\{(\w+)\}/g, (m, n) => (Object.hasOwn(values, n) ? String(values[n]) : m)),
    formatUiSafetyText: (_k, english, values = {}) => String(english).replace(/\{(\w+)\}/g, (m, n) => (Object.hasOwn(values, n) ? String(values[n]) : m)),
    describeApiError: e => e?.message || String(e),
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(sliceBetween(core, 'const API = {', 'function getTaskLogUpdate('), ctx);
vm.runInContext(
    'let calibreCaptureJob = null;\n'
    + 'let calibrePollStops = 0, calibreRenders = 0, calibreStatuses = [];\n'
    + 'function stopCalibrePoll() { calibrePollStops++; }\n'
    + 'function startCalibrePoll() {}\n'
    + 'function renderCalibreJobPanel() { calibreRenders++; }\n'
    + 'function calibreSetJobStatus(msg) { calibreStatuses.push(msg); }\n'
    + 'function calibreErrorText(err) { return err?.message || String(err); }\n'
    + 'function handleCalibreCaptureStatus(job, res) { job.status = res.status; }\n'
    + sliceBetween(calibre, 'async function pollCalibreCapture(job)', 'async function cancelCalibreCaptureInternal(job)'),
    ctx,
);

const calls = [];
let hang = true;
let releaseStale;
ctx.fetch = async (url, options) => {
    calls.push({ url, options });
    if (hang) {
        return await new Promise(resolve => {
            releaseStale = () => resolve({ ok: true, json: async () => ({ status: 'failed' }) });
        });
    }
    return { ok: true, json: async () => ({ status: 'captured' }) };
};

const job = { jobToken: 'tok123', status: 'capturing', pollInFlight: false, message: '' };
vm.runInContext('calibreCaptureJob = job;', Object.assign(ctx, { job }));

const p1 = ctx.pollCalibreCapture(job);
await turn();
assert.strictEqual(calls.length, 1);
assert(calls[0].options && calls[0].options.signal, 'calibre poll must carry AbortSignal');
assert.strictEqual(job.pollInFlight, true);
await ctx.checkCalibreCaptureStatus();
assert.strictEqual(calls.length, 1, 'single-flight guard suppresses overlapping check');
const deadline = [...fake.timers.values()].find(t => t.delay === 10000);
assert(deadline, 'hung calibre poll must arm 10000 ms deadline');
deadline.fn();
await bounded(p1, 'calibre timeout');
assert.strictEqual(calls[0].options.signal.aborted, true);
assert.strictEqual(fake.timers.size, 0, 'deadline timer cleared');
assert.strictEqual(job.pollInFlight, false, 'pollInFlight must be released after timeout');
assert(job.message.includes('Status check failed'));
releaseStale();
await turn();
assert.strictEqual(job.status, 'capturing', 'late response must not mutate job');

hang = false;
await bounded(ctx.checkCalibreCaptureStatus(), 'calibre recovery');
assert.strictEqual(calls.length, 2);
assert.strictEqual(job.status, 'captured');
assert.strictEqual(job.pollInFlight, false);
''')

    def test_speaker_review_refresh_status_times_out_hung_fetch_and_recovers(self):
        self.run_js(r'''
const core = fs.readFileSync(path.join(JS_DIR, 'app-core.js'), 'utf8');
const sr = fs.readFileSync(path.join(JS_DIR, 'app-speaker-review.js'), 'utf8');
const fake = makeFakeTimers();
const elements = {};
const makeNode = (tag = 'div') => ({
    tagName: tag.toUpperCase(),
    textContent: '',
    value: '',
    checked: false,
    hidden: false,
    disabled: false,
    className: '',
    children: [],
    dataset: {},
    get firstChild() { return this.children[0] || null; },
    append(...nodes) { this.children.push(...nodes); },
    replaceChildren(...nodes) { this.children = [...nodes]; },
    querySelectorAll() { return []; },
    querySelector() { return null; },
    addEventListener(type, fn) { this['on_' + type] = fn; },
    setAttribute() {},
});
const getEl = id => (elements[id] ||= makeNode());
const ctx = {
    AbortController,
    DOMException,
    console: { error() {} },
    setTimeout: fake.setTimeout,
    clearTimeout: fake.clearTimeout,
    currentBookFilename: 'book.txt',
    window: {},
    document: {
        getElementById: getEl,
        createElement: makeNode,
        addEventListener: () => {},
    },
    renderUiMessage: (el, msg) => { el.textContent = typeof msg === 'string' ? msg : msg.english; },
    uiMessage: (key, english) => ({ key, english }),
    t: (_k, english, values = {}) => String(english).replace(/\{(\w+)\}/g, (m, n) => (Object.hasOwn(values, n) ? String(values[n]) : m)),
    formatUiSafetyText: (_k, english, values = {}) => String(english).replace(/\{(\w+)\}/g, (m, n) => (Object.hasOwn(values, n) ? String(values[n]) : m)),
    joinUiSentences: parts => parts.filter(Boolean).join(' '),
    showToast: () => {},
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(sliceBetween(core, 'function showActionError(', 'function showConfirm('), ctx);
vm.runInContext(sliceBetween(core, 'const API = {', 'function getTaskLogUpdate('), ctx);
// Wire up speaker-review module and seed a running review via its own load/preview/start buttons.
vm.runInContext(sr, ctx);

const calls = [];
let statusMode = 'hang';
let releaseStale;
ctx.fetch = async (url, options) => {
    calls.push({ url, options });
    if (url === '/api/speaker_review/options') {
        return {
            ok: true,
            json: async () => ({
                book_id: 'b1',
                sources: [{ id: 's1', label: 'Source', available: true, entries: 1, total: 1, complete: true }],
                references: [{ name: 'ref1' }],
                profile: { available: true, name: 'local', model: 'm' },
                active_run: { run_id: 'run1', book_id: 'b1', status: 'running', completed_pairs: 0, total_pairs: 1, results: [] },
            }),
        };
    }
    if (url === '/api/speaker_review/run1') {
        if (statusMode === 'hang') {
            return await new Promise(resolve => {
                releaseStale = () => resolve({ ok: true, json: async () => ({ run_id: 'run1', book_id: 'b1', status: 'failed', results: [] }) });
            });
        }
        return {
            ok: true,
            json: async () => ({ run_id: 'run1', book_id: 'b1', status: 'completed', completed_pairs: 1, total_pairs: 1, results: [] }),
        };
    }
    throw new Error('Unexpected fetch ' + url);
};

// Load options attaches active_run and triggers refreshStatus().
const loadP = getEl('speaker-review-load').on_click();
await turn();
await turn();
// Wait for options fetch to finish and trigger refreshStatus().
await turn();
const statusCalls = calls.filter(c => c.url === '/api/speaker_review/run1');
assert.strictEqual(statusCalls.length, 1);
assert(statusCalls[0].options && statusCalls[0].options.signal, 'speaker review status poll must carry AbortSignal');
assert.strictEqual(getEl('speaker-review-refresh').disabled, true, 'refresh disabled while polling');

// Trigger overlapping click: must stay single-flight.
await getEl('speaker-review-refresh').on_click();
assert.strictEqual(calls.filter(c => c.url === '/api/speaker_review/run1').length, 1);

const deadline = [...fake.timers.values()].find(t => t.delay === 10000);
assert(deadline, 'hung speaker review poll must arm 10000 ms deadline');
deadline.fn();
await bounded(loadP, 'speaker review timeout');
assert.strictEqual(statusCalls[0].options.signal.aborted, true);
assert.strictEqual([...fake.timers.values()].filter(t => t.delay === 10000).length, 0);
assert.strictEqual(getEl('speaker-review-refresh').disabled, false, 'polling flag released');
assert(getEl('speaker-review-status').textContent.includes('unavailable'));
releaseStale();
await turn();

// Verify finally clears any timer before arming the next 2000 ms poll (app-speaker-review.js:283).
assert(/finally\s*\{[\s\S]*?state\.polling\s*=\s*false;\s*syncControls\(\);\s*stopPolling\(\);\s*if\s*\(active\(\)\)\s*\{\s*state\.timer\s*=\s*setTimeout\(refreshStatus,\s*2000\);/.test(sr), 'refreshStatus finally must call stopPolling() before arming state.timer');
// Next scheduled poll recovers to completed.
statusMode = 'recover';
const nextPoll = [...fake.timers.values()].find(t => t.delay === 2000);
assert(nextPoll, 'active run must reschedule 2000 ms poll after timeout');
fake.timers.delete(nextPoll.id);
await bounded(nextPoll.fn(), 'speaker review recovery');
assert.strictEqual(calls.filter(c => c.url === '/api/speaker_review/run1').length, 2);
assert(getEl('speaker-review-status').textContent.includes('Review finished'));
''')

    def test_poll_logs_and_all_start_polling_callers_pass_finite_timeout(self):
        self.run_js(r'''
const core = fs.readFileSync(path.join(JS_DIR, 'app-core.js'), 'utf8');
const fake = makeFakeTimers();
const elements = {};
const getEl = id => (elements[id] ||= {
    style: { display: '' },
    hidden: false,
    innerText: '',
    innerHTML: '',
    textContent: '',
    scrollHeight: 0,
    clientHeight: 0,
    scrollTop: 0,
    appendChild() {},
});
const ctx = {
    AbortController,
    DOMException,
    Date,
    console: { error() {} },
    setTimeout: fake.setTimeout,
    clearTimeout: fake.clearTimeout,
    window: {},
    currentTabName: 'audio',
    document: { hidden: false, getElementById: getEl, createTextNode: s => ({ textContent: s }) },
    showToast: () => {},
    syncPauseButton: () => {},
    syncSnapshotButton: () => {},
    renderActivity: () => {},
    renderScriptTabProgress: () => {},
    renderManualRequest: () => {},
    notifyJobDone: () => {},
    getTaskCompletionOutcome: () => 'finished',
    loadFinalAudio: () => {},
    loadChunks: () => {},
    formatTaskLogLine: s => s,
    getTaskLabel: s => s,
    TASK_LABELS: { audio: 'Audio', review: 'Review' },
    t: (_k, english, values = {}) => String(english).replace(/\{(\w+)\}/g, (m, n) => (Object.hasOwn(values, n) ? String(values[n]) : m)),
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(sliceBetween(core, 'const API = {', 'const SCRIPT_LLM_ERROR_MESSAGES ='), ctx);
vm.runInContext(sliceBetween(core, 'const _pollGen =', '// A run can pause ITSELF'), ctx);
vm.runInContext(sliceBetween(core, 'async function pollLogs(', '// --- Script tab progress'), ctx);

for (const taskName of ['audio', 'review']) {
    const calls = [];
    let hang = true;
    let doneCalled = 0;
    ctx.fetch = async (url, options) => {
        calls.push({ url, options });
        if (hang) {
            return await new Promise(() => {});
        }
        return { ok: true, json: async () => ({ running: false, logs: ['done'] }) };
    };
    ctx.pollLogs(taskName, `${taskName}-logs`, () => { doneCalled++; });
    await turn();
    assert.strictEqual(calls.length, 1, `${taskName}: initial poll dispatched`);
    assert(calls[0].options && calls[0].options.signal, `${taskName}: pollLogs must pass AbortSignal`);
    const deadline = [...fake.timers.values()].find(t => t.delay === 10000);
    assert(deadline, `${taskName}: pollLogs must arm 10000 ms deadline`);
    deadline.fn();
    await turn();
    await turn();
    assert.strictEqual(calls[0].options.signal.aborted, true, `${taskName}: timeout must abort fetch`);
    assert.strictEqual([...fake.timers.values()].filter(t => t.delay === 10000).length, 0);

    hang = false;
    const retryTick = [...fake.timers.values()].find(t => t.delay === 1000);
    assert(retryTick, `${taskName}: _startPolling must schedule retry after timeout`);
    fake.timers.delete(retryTick.id);
    await bounded(retryTick.fn(), `${taskName} recovery tick`);
    assert.strictEqual(calls.length, 2);
    assert.strictEqual(doneCalled, 1, `${taskName}: recovery tick must reach onDone`);
}

// Static audit across every _startPolling call site to guarantee no caller drops timeoutMs.
const callerChecks = [
    ['app-core.js', "_startPolling('book_preflight', () => API.get(`/api/generate_script/preflight/${job}`, {timeoutMs: 10000})"],
    ['app-core.js', "const status = await API.get('/api/status/script', {timeoutMs: 10000});"],
    ['app-core.js', "_startPolling('batch_script', () => API.get('/api/status/batch_script', {timeoutMs: 10000})"],
    ['app-core.js', "_startPolling('batch_review', () => API.get('/api/status/batch_review', {timeoutMs: 10000})"],
    ['app-core.js', "_startPolling('persona', () => API.get('/api/status/persona', {timeoutMs: 10000})"],
    ['app-core.js', "_startPolling('logs:drift_check', () => API.get('/api/status/drift_check', {timeoutMs: 10000})"],
    ['app-core.js', "_startPolling('delivery_retry', () => API.get('/api/annotated_script/delivery_review/status/' + encodeURIComponent(claim), {timeoutMs: 10000})"],
    ['app-core.js', "const statusUrl = admitted ? '/api/status/audio' : `/api/status/audio?batch_token=${start.token}`;"],
    ['app-core.js', "const audio = await API.get(statusUrl, {timeoutMs: 10000});"],
    ['app-core.js', "const chunks = await ensureChunkRefresh(false, {timeoutMs: 10000, batchPoll});"],
    ['app-core.js', "_startPolling(taskName, () => API.get(`/api/status/${taskName}`, {timeoutMs: 10000})"],
    ['app-editor-review.js', "_startPolling('logs:outlier_check', () => API.get('/api/status/outlier_check', {timeoutMs: 10000})"],
    ['app-reports.js', "_startPolling('report_explanation', () => API.get('/api/status/report_explanation', {timeoutMs: 10000})"],
    ['app-take-history.js', "_startPolling('take_restore', () => API.get('/api/status/audio', {timeoutMs: 10000})"],
    ['app-training.js', "_startPolling('lora_training', () => API.get('/api/status/lora_training', {timeoutMs: 10000})"],
    ['app-voicelab.js', "_startPolling('voicelab', () => API.get('/api/status/voicelab?include_health=true', {timeoutMs: 10000})"],
    ['app-kishirika-dataset.js', "dsbPolling = _startPolling(`dataset_builder:${name}`, () => datasetFetchStatus(name, { timeoutMs: 10000 })"],
    ['app-kishirika-dataset.js', "const refresh = datasetFetchStatus(name, { timeoutMs: 10000 }).then(fresh => {"],
    ['app-workbench.js', "stopPolling = _startPolling(`reattach:${taskName}`, () => API.get(`/api/status/${encodeURIComponent(taskName)}`, {timeoutMs: 10000})"],
    ['app-kishirika-preparer.js', "_startPolling(taskName, () => API.get(`/api/status/${taskName}`, {timeoutMs: 10000})"],
];
for (const [file, snippet] of callerChecks) {
    const src = fs.readFileSync(path.join(JS_DIR, file), 'utf8');
    assert(src.includes(snippet), `${file} is missing timed poller call: ${snippet}`);
}

// Runtime check: an untimed-caller ensureChunkRefresh(false) (as in loadChunks)
// must still time out when render_batch joins it with {timeoutMs: 10000}.
{
    const chunkFake = makeFakeTimers();
    let chunkCalls = 0;
    let chunkMode = 'hang';
    const chunkCtx = {
        AbortController,
        DOMException,
        URLSearchParams,
        console: { log() {}, error() {} },
        setTimeout: chunkFake.setTimeout,
        clearTimeout: chunkFake.clearTimeout,
        currentBookFilename: 'b1',
        window: {},
        document: { getElementById: () => ({ rows: [{}], tHead: {}, replaceChildren() {}, insertAdjacentHTML() {} }), querySelector: () => null, querySelectorAll: () => [] },
        t: (_k, e) => e,
        escapeHtml: s => String(s),
        fetch: (_url, options) => {
            chunkCalls++;
            if (chunkMode === 'hang') {
                return new Promise((_resolve, reject) => {
                    options?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')));
                });
            }
            return Promise.resolve({
                ok: true,
                json: async () => ({ book_token: 'tok', revision: 'r1', full: true, total: 0, changed_ids: [], chunks: [] }),
            });
        },
    };
    chunkCtx.window = chunkCtx;
    vm.createContext(chunkCtx);
    vm.runInContext(sliceBetween(core, 'const API = {', 'function getTaskLogUpdate('), chunkCtx);
    vm.runInContext(
        'let chunkRefreshPromise = null, chunkRefreshAgain = false, chunkRefreshForced = false;'
        + 'let cachedChunks = [], chunkSnapshotBookToken = null, chunkSnapshotBook = "b1", chunkSnapshotRevision = null, loadChunksTimer = null;'
        + 'window._bookSelectionEpoch = 0; window._editorVoiceChangeEpoch = 0;'
        + 'function renderTexturedProgress() {} function cacheChunkSnapshot(c) { cachedChunks = c; }'
        + sliceBetween(core, 'function ensureChunkRefresh(', 'let deliveryReviewView =')
        + sliceBetween(core, 'async function refreshChunkSnapshot(', 'function finishRenderDeliveryRefresh('),
        chunkCtx,
    );
    const untimedLead = chunkCtx.ensureChunkRefresh(false);
    const timedJoiner = chunkCtx.ensureChunkRefresh(false, { timeoutMs: 10000 });
    assert.strictEqual(untimedLead, timedJoiner);
    const chunkTimer = [...chunkFake.timers.values()].find(t => t.delay === 10000);
    assert(chunkTimer, 'ensureChunkRefresh default timeout must arm 10000 ms deadline so untimed callers cannot deadlock render_batch');
    chunkTimer.fn();
    let chunkErr = null;
    try { await bounded(timedJoiner, 'ensureChunkRefresh hung untimed leader'); } catch (err) { chunkErr = err; }
    assert(chunkErr && /timed out/i.test(chunkErr.message));
    assert.strictEqual(chunkFake.timers.size, 0);
    assert.strictEqual(vm.runInContext('chunkRefreshPromise', chunkCtx), null);
    chunkMode = 'ok';
    const recovered = await bounded(chunkCtx.ensureChunkRefresh(false, { timeoutMs: 10000 }), 'ensureChunkRefresh retry');
    assert.deepStrictEqual(recovered, []);
    assert.strictEqual(chunkCalls, 2);

    // Timeout callback in API._withDeadline must swallow synchronous controller.abort() errors.
    const origAbortController = chunkCtx.AbortController;
    chunkCtx.AbortController = class extends origAbortController {
        abort() { super.abort(); throw new Error('abort failed'); }
    };
    chunkMode = 'hang';
    const pAbortThrow = vm.runInContext('API', chunkCtx)._withDeadline(signal => new Promise((_r, rej) => {
        signal.addEventListener('abort', () => rej(new DOMException('aborted', 'AbortError')));
    }), 10000, 'deadline hit');
    const tAbort = [...chunkFake.timers.values()].find(t => t.delay === 10000);
    assert(tAbort);
    assert.doesNotThrow(() => tAbort.fn(), 'API._withDeadline timeout callback must catch abort() throws');
    let abortThrowErr = null;
    try { await bounded(pAbortThrow, '_withDeadline abort throw'); } catch (err) { abortThrowErr = err; }
    assert(abortThrowErr && abortThrowErr.message === 'deadline hit');
    assert.strictEqual(chunkFake.timers.size, 0);
    chunkCtx.AbortController = origAbortController;
}
''')

    def test_load_ui_catalog_times_out_aborts_evicts_and_protects_newer_retry(self):
        self.run_js(r'''
const i18n = fs.readFileSync(path.join(JS_DIR, 'app-i18n.js'), 'utf8');
const fake = makeFakeTimers();
const ctx = {
    AbortController,
    DOMException,
    Map,
    WeakMap,
    Symbol,
    Intl,
    setTimeout: fake.setTimeout,
    clearTimeout: fake.clearTimeout,
    document: { documentElement: { setAttribute() {} }, getElementById: () => null, querySelectorAll: () => [] },
    window: {},
};
vm.createContext(ctx);
vm.runInContext(i18n, ctx);

// Scenario A: hung fetch() ignoring abort, then late resolve must not clobber retry.
const calls = [];
let releaseLateFetch;
let releaseRetryFetch;
ctx.fetch = (url, options) => {
    calls.push({ url, options });
    if (calls.length === 1) {
        return new Promise(resolve => {
            releaseLateFetch = () => resolve({
                ok: true,
                json: async () => ({ _meta: { locale: 'es-419' }, 'setup.finder.label': 'STALE' }),
            });
        });
    }
    return new Promise(resolve => {
        releaseRetryFetch = () => resolve({
            ok: true,
            json: async () => ({ _meta: { locale: 'es-419' }, 'setup.finder.label': 'Buscar un ajuste' }),
        });
    });
};

const p1 = ctx.loadUiCatalog('es-419');
const p1Dup = ctx.loadUiCatalog('es-419');
assert.strictEqual(p1, p1Dup, 'concurrent loads share in-flight promise');
await turn();
assert.strictEqual(calls.length, 1);
assert.strictEqual(calls[0].options.cache, 'no-store');
assert(calls[0].options.signal, 'loadUiCatalog fetch must carry AbortSignal');
const timer1 = [...fake.timers.values()].find(t => t.delay === 10000);
assert(timer1, 'loadUiCatalog must arm 10000 ms deadline');
timer1.fn();
const r1 = await bounded(p1, 'loadUiCatalog hung fetch timeout');
assert.strictEqual(r1, null, 'timed-out loadUiCatalog resolves to null');
assert.strictEqual(calls[0].options.signal.aborted, true, 'timeout must abort fetch');
assert.strictEqual(fake.timers.size, 0, 'timeout must clear deadline timer');
assert.strictEqual(vm.runInContext('uiCatalogLoads.has("es-419")', ctx), false, 'timed-out entry evicted');

// Start retry BEFORE releasing late first fetch; late first fetch must not poison cache or evict retry.
const p2 = ctx.loadUiCatalog('es-419');
await turn();
assert.strictEqual(calls.length, 2, 'eviction allows fresh retry fetch');
releaseLateFetch();
await turn();
await turn();
assert.strictEqual(vm.runInContext('uiCatalogs.has("es-419")', ctx), false, 'late timed-out fetch must not populate catalog');
assert.strictEqual(vm.runInContext('uiCatalogLoads.get("es-419")', ctx), p2, 'late timed-out fetch must not evict retry');
releaseRetryFetch();
const r2 = await bounded(p2, 'loadUiCatalog retry');
assert.strictEqual(r2.messages['setup.finder.label'], 'Buscar un ajuste');
assert.strictEqual(fake.timers.size, 0);
assert.strictEqual(vm.runInContext('uiCatalogLoads.has("es-419")', ctx), false);

// Scenario B: fetch resolves ok, but response.json() hangs AND abort listener rejects; retry succeeds cleanly.
let jsonCalls = 0;
ctx.fetch = (_url, options) => {
    jsonCalls++;
    if (jsonCalls === 1) {
        return Promise.resolve({
            ok: true,
            json: () => new Promise((_resolve, reject) => {
                options.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')));
            }),
        });
    }
    return Promise.resolve({
        ok: true,
        json: async () => ({ _meta: { locale: 'ja' }, 'setup.finder.label': '設定を検索' }),
    });
};
const j1 = ctx.loadUiCatalog('ja');
await turn();
const jTimer = [...fake.timers.values()].find(t => t.delay === 10000);
assert(jTimer, 'hung response.json() must keep 10000 ms deadline active');
jTimer.fn();
assert.strictEqual(await bounded(j1, 'hung json timeout'), null);
assert.strictEqual(fake.timers.size, 0);
assert.strictEqual(vm.runInContext('uiCatalogLoads.has("ja")', ctx), false);
const j2 = await bounded(ctx.loadUiCatalog('ja'), 'ja retry');
assert.strictEqual(j2.messages['setup.finder.label'], '設定を検索');

// Identity-checked eviction: if a newer entry replaces uiCatalogLoads before pending settles, finally must keep it.
const sentinel = Promise.resolve(null);
let releaseOld;
ctx.fetch = () => new Promise(resolve => { releaseOld = () => resolve({ ok: true, json: async () => ({ _meta: { locale: 'ja' } }) }); });
vm.runInContext('uiCatalogs.delete("ja");', ctx);
const pOld = ctx.loadUiCatalog('ja');
ctx._sentinel = sentinel;
vm.runInContext('uiCatalogLoads.set("ja", _sentinel);', ctx);
releaseOld();
await bounded(pOld, 'loadUiCatalog identity guard');
assert.strictEqual(vm.runInContext('uiCatalogLoads.get("ja")', ctx), sentinel, 'stale finally must not delete replacement entry');
vm.runInContext('uiCatalogLoads.delete("ja");', ctx);

// Timeout callback in loadUiCatalog must swallow synchronous controller.abort() errors.
const origI18nAbort = ctx.AbortController;
ctx.AbortController = class extends origI18nAbort {
    abort() { super.abort(); throw new Error('abort failed'); }
};
ctx.fetch = () => new Promise(() => {});
vm.runInContext('uiCatalogs.delete("ja");', ctx);
const pAbortThrow = ctx.loadUiCatalog('ja');
const tAbort = [...fake.timers.values()].find(t => t.delay === 10000);
assert(tAbort);
assert.doesNotThrow(() => tAbort.fn(), 'loadUiCatalog timeout callback must catch abort() throws');
assert.strictEqual(await bounded(pAbortThrow, 'loadUiCatalog abort throw'), null);
assert.strictEqual(fake.timers.size, 0);
assert.strictEqual(vm.runInContext('uiCatalogLoads.has("ja")', ctx), false);
ctx.AbortController = origI18nAbort;
''')

    def test_decode_editor_waveform_peaks_times_out_aborts_evicts_and_recovers(self):
        self.run_js(r'''
const editorReview = fs.readFileSync(path.join(JS_DIR, 'app-editor-review.js'), 'utf8');
const fake = makeFakeTimers();
const elements = {};
const makeNode = (tag = 'div') => ({
    tagName: tag.toUpperCase(),
    hidden: false,
    textContent: '',
    clientWidth: 200,
    clientHeight: 48,
    width: 0,
    height: 0,
    attrs: {},
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return this.attrs[k] ?? null; },
    addEventListener() {},
    getContext: () => ({ setTransform() {}, clearRect() {}, fillRect() {} }),
});
const getEl = id => (elements[id] ||= makeNode());
let activeTarget = {
    chunk: { id: 1, uid: 'u1', audio_revision: 'rev1' },
    row: { querySelector: () => ({ getAttribute: () => '/api/audio/1.wav', currentTime: 0, duration: 1 }) },
};
const ctx = {
    AbortController,
    DOMException,
    Map,
    Float32Array,
    ArrayBuffer,
    setTimeout: fake.setTimeout,
    clearTimeout: fake.clearTimeout,
    window: {
        devicePixelRatio: 1,
        AudioContext: class {
            async decodeAudioData() {
                const data = new Float32Array(320);
                data[0] = -0.5;
                data[319] = 0.75;
                return { getChannelData: () => data };
            }
        },
    },
    document: { documentElement: {}, getElementById: getEl, querySelectorAll: () => [] },
    getComputedStyle: () => ({ getPropertyValue: () => '#123456' }),
    getEditorReviewTarget: () => activeTarget,
    getEditorWaveformPosition: () => null,
    t: (_k, english, values = {}) => String(english).replace(/\{(\w+)\}/g, (m, n) => (Object.hasOwn(values, n) ? String(values[n]) : m)),
};
vm.createContext(ctx);
vm.runInContext(
    'let editorWaveformContext = null;\n'
    + 'let editorWaveformKey = "";\n'
    + 'let editorWaveformRequest = 0;\n'
    + 'const editorWaveformPeaks = new Map();\n'
    + 'const editorWaveformLoads = new Map();\n'
    + 'const editorWaveformFailures = new Map();\n'
    + 'function getEditorWaveformKey(target, src) { return `${target.chunk.uid}:${src}`; }\n'
    + 'function observeEditorWaveform() {}\n'
    + sliceBetween(editorReview, 'function retryEditorLineWaveform()', 'function getEditorToolPanels()'),
    ctx,
);

const calls = [];
let mode = 'hang-fetch';
let releaseStale;
ctx.fetch = (url, options) => {
    calls.push({ url, options });
    if (mode === 'hang-fetch') {
        return new Promise(resolve => {
            releaseStale = () => resolve({ ok: true, arrayBuffer: async () => new ArrayBuffer(0) });
        });
    }
    if (mode === 'hang-body') {
        return Promise.resolve({
            ok: true,
            arrayBuffer: () => new Promise((_resolve, reject) => {
                options.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')));
            }),
        });
    }
    return Promise.resolve({ ok: true, arrayBuffer: async () => new ArrayBuffer(0) });
};

// 1. Hung fetch() times out, aborts, clears timer, evicts editorWaveformLoads, reveals retry.
const p1 = ctx.renderEditorLineWaveform(activeTarget);
await turn();
assert.strictEqual(calls.length, 1);
assert(calls[0].options && calls[0].options.signal, 'decodeEditorWaveformPeaks must pass AbortSignal');
const t1 = [...fake.timers.values()].find(t => t.delay === 10000);
assert(t1, 'hung waveform fetch must arm 10000 ms deadline');
t1.fn();
await bounded(p1, 'hung waveform fetch timeout');
assert.strictEqual(calls[0].options.signal.aborted, true);
assert.strictEqual(fake.timers.size, 0);
assert.strictEqual(vm.runInContext('editorWaveformLoads.size', ctx), 0, 'timed-out load evicted');
assert.strictEqual(getEl('editor-line-waveform-retry').hidden, false, 'retry button shown');
assert.strictEqual(getEl('editor-line-waveform').hidden, true);
releaseStale();
await turn();
assert.strictEqual(vm.runInContext('editorWaveformPeaks.size', ctx), 0, 'late fetch must not poison peaks cache');

// 2. Clicking retry clears failure entry and succeeds cleanly.
mode = 'ok';
await bounded(ctx.retryEditorLineWaveform(), 'waveform retry');
assert.strictEqual(calls.length, 2);
assert.strictEqual(fake.timers.size, 0);
assert.strictEqual(getEl('editor-line-waveform').hidden, false);
assert.strictEqual(getEl('editor-line-waveform-retry').hidden, true);
assert.strictEqual(vm.runInContext('editorWaveformFailures.size', ctx), 0);

// 3. Hung arrayBuffer() on another line while user navigates away evicts load without caching failure.
activeTarget = {
    chunk: { id: 2, uid: 'u2', audio_revision: 'rev1' },
    row: { querySelector: () => ({ getAttribute: () => '/api/audio/2.wav', currentTime: 0, duration: 1 }) },
};
mode = 'hang-body';
const pBody = ctx.renderEditorLineWaveform(activeTarget);
await turn();
// User navigates away before timeout.
await ctx.renderEditorLineWaveform(null);
const tBody = [...fake.timers.values()].find(t => t.delay === 10000);
assert(tBody, 'hung arrayBuffer() must arm 10000 ms deadline');
tBody.fn();
await bounded(pBody, 'hung waveform arrayBuffer timeout');
assert.strictEqual(calls[2].options.signal.aborted, true);
assert.strictEqual(fake.timers.size, 0);
assert.strictEqual(vm.runInContext('editorWaveformLoads.size', ctx), 0);
assert.strictEqual(vm.runInContext('editorWaveformFailures.has("u2:/api/audio/2.wav")', ctx), false, 'abandoned line timeout must not pin failure cache');
mode = 'hang-fetch';
const pLine2Recover = ctx.renderEditorLineWaveform(activeTarget);
await turn();
vm.runInContext('editorWaveformFailures.set("u2:/api/audio/2.wav", "stale error");', ctx);
releaseStale();
await bounded(pLine2Recover, 'return to line 2 recovery');
assert.strictEqual(vm.runInContext('editorWaveformFailures.has("u2:/api/audio/2.wav")', ctx), false, 'successful load must clear stale failure entry');
assert.strictEqual(getEl('editor-line-waveform').hidden, false);

// Timeout callback in decodeEditorWaveformPeaks must swallow synchronous controller.abort() errors.
const origWfAbort = ctx.AbortController;
ctx.AbortController = class extends origWfAbort {
    abort() { super.abort(); throw new Error('abort failed'); }
};
mode = 'hang-fetch';
const pWfAbortThrow = ctx.decodeEditorWaveformPeaks('/api/audio/abort-throw.wav');
const tWfAbort = [...fake.timers.values()].find(t => t.delay === 10000);
assert(tWfAbort);
assert.doesNotThrow(() => tWfAbort.fn(), 'decodeEditorWaveformPeaks timeout callback must catch abort() throws');
let wfAbortErr = null;
try { await bounded(pWfAbortThrow, 'decodeEditorWaveformPeaks abort throw'); } catch (err) { wfAbortErr = err; }
assert(wfAbortErr && /timed out/i.test(wfAbortErr.message));
assert.strictEqual(fake.timers.size, 0);
ctx.AbortController = origWfAbort;
''')


class AppErrorTranslationAndPseudoLocaleTests(unittest.TestCase):
    """#4121 and #4122: AppError translation preservation and qps-ploc literal braces."""

    def run_js(self, body):
        script = (
            BASE_ASYNC_PREAMBLE
            + "\n(async () => {\n"
            + body
            + "\nawait turn();\nfinished = true;\n})().catch(error => { console.error(error); process.exitCode = 1; });\n"
        )
        result = _run_node(script, JS_DIR, I18N_DIR)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_format_server_values_pseudo_locale_handles_literal_braces_without_throwing(self):
        self.run_js(r'''
const i18n = fs.readFileSync(path.join(JS_DIR, 'app-i18n.js'), 'utf8');
const core = fs.readFileSync(path.join(JS_DIR, 'app-core.js'), 'utf8');
const ctx = {
    Map,
    WeakMap,
    Symbol,
    Intl,
    document: { documentElement: { setAttribute() {} }, getElementById: () => null, querySelectorAll: () => [] },
    window: {},
};
vm.createContext(ctx);
vm.runInContext(i18n, ctx);
vm.runInContext(sliceBetween(core, 'function formatServerValues(', 'function setFieldFeedback('), ctx);

ctx.applyUiLocale('qps-ploc');
const detail = "Step 1 prompt 'my {preset}' has unescaped braces. Allowed: {batch}.";
const rendered = ctx.formatServerValues(
    'error.prompts.unescaped_braces',
    detail,
    { step: 'Step 1', preset: 'my {preset}', allowed: '{batch}' },
    'qps-ploc',
);
assert(rendered.startsWith('[') && rendered.endsWith(']'), `expected pseudo brackets: ${rendered}`);
assert(rendered.includes('{batch}'), `literal {batch} must survive: ${rendered}`);
assert(rendered.includes('{preset}'), `literal {preset} must survive: ${rendered}`);
assert(rendered.includes('Steep 1'), `surrounding vowels should expand: ${rendered}`);

// Through describeApiError as well, including multiple literal tokens and safety prefix.
const err = new Error(detail);
err.messageKey = 'error.prompts.unescaped_braces';
err.messageValues = { step: 'Step 1', preset: 'my {preset}', allowed: '{batch}, {roster}' };
const described = ctx.describeApiError(err);
assert(described.startsWith('[') && described.includes('{batch}'));

const safetyErr = new Error('Saved book {name} has brace {unknown_token}.');
safetyErr.messageKey = 'safety.synthetic.braces';
safetyErr.messageValues = { name: '{name}' };
const safetyDescribed = ctx.describeApiError(safetyErr);
assert(safetyDescribed.includes('{unknown_token}') && safetyDescribed.includes('\nSaved book {name} has brace {unknown_token}.'));

// Plain message without braces still expands identically.
const plain = ctx.formatServerValues('error.task.already_running', 'Script is already running.', { task: 'Script' }, 'qps-ploc');
assert.strictEqual(plain, '[Scriipt iis aalreeaady ruunniing.]');
''')

    def test_raw_fetch_handlers_in_app_scripts_and_app_core_preserve_app_error_and_handle_non_json(self):
        self.run_js(r'''
const i18n = fs.readFileSync(path.join(JS_DIR, 'app-i18n.js'), 'utf8');
const core = fs.readFileSync(path.join(JS_DIR, 'app-core.js'), 'utf8');
const scripts = fs.readFileSync(path.join(JS_DIR, 'app-scripts.js'), 'utf8');

const fields = {};
const toasts = [];
const el = id => (fields[id] ||= {
    value: '',
    checked: false,
    disabled: false,
    hidden: false,
    textContent: '',
    className: '',
    files: [],
    onclick: null,
    listeners: {},
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
    pause() {},
    removeAttribute() {},
});
const ctx = {
    Map,
    WeakMap,
    Set,
    Symbol,
    Intl,
    FormData,
    File,
    AbortController,
    console: { error() {}, debug() {} },
    document: {
        documentElement: { setAttribute() {} },
        getElementById: el,
        querySelectorAll: () => [],
    },
    bootstrap: { Modal: { getOrCreateInstance: () => ({ show() {}, hide() {} }) } },
    window: {},
    showConfirm: async () => true,
    showToast: (...args) => toasts.push(args),
    loadDesignedVoices: async () => {},
    loadVoices: async () => {},
    loadChapterExports: () => {},
    cancelTask: () => {},
    claimTaskStart: () => true,
    releaseTaskStart: () => {},
    pollExport: () => {},
    createAudioChannelPicker: () => ({ getSelection: () => ({ channel: 'mix', token: 'a'.repeat(32) }), dispose() {} }),
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(i18n, ctx);
const es = loadLocaleInto(ctx, 'es-419');
ctx.applyUiLocale('es-419');
vm.runInContext(sliceBetween(core, 'function showActionError(', 'function showConfirm('), ctx);
vm.runInContext(sliceBetween(core, 'const API = {', 'function getTaskLogUpdate('), ctx);

// Load the 5 app-scripts.js handlers (deleteDesignedVoice, clone import/cleanup, deleteCloneVoice).
vm.runInContext(sliceBetween(scripts, 'const pendingLibraryVoiceRemovals =', 'window.openDesignedVoiceForEdit ='), ctx);
vm.runInContext(sliceBetween(scripts, 'function _cloneImportFields()', 'window.playCloneVoice ='), ctx);
vm.runInContext(sliceBetween(scripts, 'window.deleteCloneVoice =', '// --- LoRA Training ---'), ctx);

// Load M4B cover upload & remove handlers from app-core.js.
vm.runInContext(sliceBetween(core, '// Handle M4B cover image upload', 'window.cancelM4B ='), ctx);

const appErrorPayload = {
    detail: 'Audio is already running.',
    message_key: 'error.task.already_running',
    message_values: { task: 'Audio' },
};
const expectedEs = es['error.task.already_running'].replace('{task}', 'Audio');
assert(expectedEs !== appErrorPayload.detail, 'Spanish translation must differ from English');

const jsonRefusal = (status = 409) => ({
    ok: false,
    status,
    statusText: 'Conflict',
    json: async () => appErrorPayload,
});
const html502Refusal = () => ({
    ok: false,
    status: 502,
    statusText: 'Bad Gateway',
    json: async () => { throw new SyntaxError('Unexpected token < in JSON'); },
});

// 1. deleteDesignedVoice
ctx._designedVoicesCache = [{ id: 'v1', name: 'Voice 1' }];
ctx.fetch = async () => jsonRefusal(409);
await ctx.deleteDesignedVoice('v1', { disabled: false });
assert(toasts.at(-1)[0].includes(expectedEs), `deleteDesignedVoice dropped translation: ${toasts.at(-1)[0]}`);
ctx.fetch = async () => html502Refusal();
await ctx.deleteDesignedVoice('v1', { disabled: false });
assert(toasts.at(-1)[0].includes('Bad Gateway'), `deleteDesignedVoice failed non-JSON 502: ${toasts.at(-1)[0]}`);

// 2. _submitCloneImport
const wav = new File(['wav'], 'sample.wav', { type: 'audio/wav' });
ctx._openCloneImportModal(wav);
el('clone-import-ref-text').value = 'Synthetic words';
el('clone-import-rights-confirmed').checked = true;
ctx.fetch = async () => jsonRefusal(409);
await el('clone-import-submit').onclick();
assert(toasts.at(-1)[0].includes(expectedEs), `_submitCloneImport dropped translation: ${toasts.at(-1)[0]}`);
ctx.fetch = async () => html502Refusal();
await el('clone-import-submit').onclick();
assert(toasts.at(-1)[0].includes('Bad Gateway'), `_submitCloneImport failed non-JSON 502: ${toasts.at(-1)[0]}`);

// 3. clone-cleanup-prepare
ctx.fetch = async () => jsonRefusal(409);
await el('clone-cleanup-prepare').onclick();
assert(toasts.at(-1)[0].includes(expectedEs), `clone-cleanup-prepare dropped translation: ${toasts.at(-1)[0]}`);
ctx.fetch = async () => html502Refusal();
await el('clone-cleanup-prepare').onclick();
assert(toasts.at(-1)[0].includes('Bad Gateway'), `clone-cleanup-prepare failed non-JSON 502: ${toasts.at(-1)[0]}`);

// 4. clone-cleanup-accept (prepare ok first, then refuse accept with 409 JSON and 503 non-JSON)
ctx.fetch = async url => {
    if (url.endsWith('/prepare')) {
        return { ok: true, json: async () => ({ cleanup_token: 'b'.repeat(32), raw_source_sha256: 'r', normalized_original_sha256: 'n', candidate_sha256: 'c', plan_digest: 'p', audio_channel: 'mix' }) };
    }
    return jsonRefusal(409);
};
await el('clone-cleanup-prepare').onclick();
el('clone-cleanup-listened-original').checked = true;
el('clone-cleanup-listened-candidate').checked = true;
await el('clone-cleanup-accept').onclick();
assert(toasts.at(-1)[0].includes(expectedEs), `clone-cleanup-accept dropped translation: ${toasts.at(-1)[0]}`);
ctx.fetch = async () => ({ ok: false, status: 503, statusText: 'Service Unavailable', json: async () => { throw new SyntaxError('html'); } });
await el('clone-cleanup-accept').onclick();
assert(toasts.at(-1)[0].includes('Service Unavailable'), `clone-cleanup-accept failed non-JSON 503: ${toasts.at(-1)[0]}`);

// 5. deleteCloneVoice
ctx._cloneVoicesCache = [{ id: 'c1', name: 'Clone 1' }];
const cloneBtn = { disabled: false, closest: () => ({ isConnected: true, querySelector: () => ({ value: 'clone:c1' }) }) };
ctx.fetch = async () => jsonRefusal(409);
await ctx.deleteCloneVoice(cloneBtn);
assert(toasts.at(-1)[0].includes(expectedEs), `deleteCloneVoice dropped translation: ${toasts.at(-1)[0]}`);
ctx.fetch = async () => html502Refusal();
await ctx.deleteCloneVoice(cloneBtn);
assert(toasts.at(-1)[0].includes('Bad Gateway'), `deleteCloneVoice failed non-JSON 502: ${toasts.at(-1)[0]}`);

// 6. M4B cover upload & remove in app-core.js
const coverInput = el('m4b-cover-input');
ctx.fetch = async () => jsonRefusal(409);
await coverInput.listeners.change[0]({ target: { files: [new File(['img'], 'cover.png')] } });
assert.strictEqual(el('m4b-cover-status').textContent, expectedEs, `m4b-cover upload dropped translation: ${el('m4b-cover-status').textContent}`);
ctx.fetch = async () => html502Refusal();
await coverInput.listeners.change[0]({ target: { files: [new File(['img'], 'cover.png')] } });
assert.strictEqual(el('m4b-cover-status').textContent, 'Bad Gateway', `m4b-cover upload failed non-JSON 502: ${el('m4b-cover-status').textContent}`);
ctx.fetch = async () => jsonRefusal(409);
await ctx.removeM4bCover();
assert.strictEqual(el('m4b-cover-status').textContent, expectedEs, `removeM4bCover dropped translation: ${el('m4b-cover-status').textContent}`);
''')

    def test_six_raw_fetch_actions_report_real_error_responses(self):
        # #4055: real Response bodies, so a site that parses before checking the status throws a real SyntaxError.
        self.run_js(r'''
const read = name => fs.readFileSync(path.join(JS_DIR, name), 'utf8');
const core = read('app-core.js');
const scripts = read('app-scripts.js');
const fields = {};
const toasts = [];
const el = id => (fields[id] ||= {
    value: '', textContent: '', className: '', listeners: {},
    addEventListener(type, fn) { this.listeners[type] = fn; },
    pause() {}, load() {}, removeAttribute() {},
});
const ctx = {
    Map, WeakMap, Set, Symbol, Intl, FormData, File, AbortController,
    console: { error() {}, debug() {} },
    document: { documentElement: { setAttribute() {} }, getElementById: el, querySelectorAll: () => [] },
    bootstrap: { Modal: { getOrCreateInstance: () => ({ show() {}, hide() {} }) } },
    addEventListener() {},
    showConfirm: async () => true,
    showToast: (...args) => toasts.push(args),
    createAudioChannelPicker: () => ({ getSelection: () => ({ channel: 'mix', token: 'a'.repeat(32) }), dispose() {} }),
    chunkSnapshotBook: 'A', currentBookFilename: 'A', chunkSnapshotBookToken: 'b'.repeat(64),
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(read('app-i18n.js'), ctx);
const es = loadLocaleInto(ctx, 'es-419');
ctx.applyUiLocale('es-419');
for (const [source, start, end] of [
    [core, 'function showActionError(', 'function showConfirm('],
    [core, 'const API = {', 'function getTaskLogUpdate('],
    [core, '// Handle M4B cover image upload', 'window.cancelM4B ='],
    [scripts, 'const pendingLibraryVoiceRemovals =', 'window.openDesignedVoiceForEdit ='],
    [scripts, 'function _cloneImportFields()', 'window.playCloneVoice ='],
    [scripts, 'window.deleteCloneVoice =', '// --- LoRA Training ---'],
]) { vm.runInContext(sliceBetween(source, start, end), ctx); }
vm.runInContext(read('app-pronunciation.js'), ctx);
vm.runInContext("pronunciationBook = chunkSnapshotBookToken; pronunciationLines = [{id: 0, uid: 'u0'}];", ctx);
el('pronunciation-line').value = '0';
el('pronunciation-audition-original').value = 'Rom';
ctx._openCloneImportModal(new File(['wav'], 'sample.wav', { type: 'audio/wav' }));
el('clone-import-ref-text').value = 'Synthetic words';
el('clone-import-rights-confirmed').checked = true;

// Every site shows its failure through describeApiError, so its argument is the error the user is told about.
let reported;
const describe = ctx.describeApiError;
ctx.describeApiError = error => { reported = error; return describe(error); };

const cloneButton = { closest: () => ({ querySelector: () => ({ value: 'clone:c1' }) }) };
const lastToast = () => toasts.at(-1)?.[0];
const sites = {
    deleteDesignedVoice: async () => { await ctx.deleteDesignedVoice('v1', {}); return lastToast(); },
    deleteCloneVoice: async () => { await ctx.deleteCloneVoice(cloneButton); return lastToast(); },
    submitCloneImport: async () => { await el('clone-import-submit').onclick(); return lastToast(); },
    cleanupPrepare: async () => { await el('clone-cleanup-prepare').onclick(); return lastToast(); },
    auditionPronunciation: async () => { await ctx.auditionPronunciation('original'); return lastToast(); },
    coverUpload: async () => {
        await el('m4b-cover-input').listeners.change({ target: { files: [new File(['img'], 'cover.png')] } });
        return el('m4b-cover-status').textContent;
    },
};
const html = '<html>Bad Gateway</html>';
const keyed = {
    detail: 'Audio is already running.', message_key: 'error.task.already_running',
    message_values: { task: 'Audio' }, data: { task: 'audio' },
};
const translated = es[keyed.message_key].replace('{task}', 'Audio');
assert.notStrictEqual(translated, keyed.detail);
const cases = [
    ['html 502', html, 502, 'Bad Gateway', 'Bad Gateway'],
    ['html 502 without a reason phrase', html, 502, '', 'HTTP 502'],
    ['plain 500', 'Internal Server Error', 500, 'Internal Server Error', 'Internal Server Error'],
    ['empty 503', null, 503, 'Service Unavailable', 'Service Unavailable'],
    ['json 400', JSON.stringify({ detail: 'Synthetic refusal.' }), 400, 'Bad Request', 'Synthetic refusal.'],
    ['keyed json 409', JSON.stringify(keyed), 409, 'Conflict', translated],
];
const problems = [];
for (const [site, act] of Object.entries(sites)) {
    for (const [label, body, status, statusText, expected] of cases) {
        toasts.length = 0;
        reported = undefined;
        ctx.fetch = async () => new Response(body, { status, statusText });
        const shown = String(await act());
        if (!shown.endsWith(expected)) { problems.push(`${site}, ${label}: shows ${shown}`); }
        if (reported?.status !== status) { problems.push(`${site}, ${label}: status ${reported?.status}`); }
        if (label.startsWith('keyed')) {
            const kept = { message_key: reported?.messageKey, message_values: reported?.messageValues, data: reported?.data, detail: reported?.message };
            try { assert.deepEqual(kept, keyed); } catch { problems.push(`${site}, ${label}: kept ${JSON.stringify(kept)}`); }
        }
    }
}
assert.deepStrictEqual(problems, []);
''')

    def test_sound_mixes_context_and_all_nine_modules_translate_api_errors(self):
        script = (
            DOM_FIXTURE
            + r'''
const path = require('path');
const JS_DIR = process.argv[3];
const I18N_DIR = process.argv[4];
function turn() { return new Promise(resolve => setImmediate(resolve)); }
function sliceBetween(source, startMarker, endMarker) {
    const start = source.indexOf(startMarker);
    assert(start >= 0, `Missing start marker: ${startMarker}`);
    const end = endMarker ? source.indexOf(endMarker, start) : source.length;
    assert(end > start, `Missing end marker: ${endMarker}`);
    return source.slice(start, end);
}
function loadLocaleInto(ctx, locale) {
    const raw = JSON.parse(fs.readFileSync(path.join(I18N_DIR, `ui.${locale}.json`), 'utf8'));
    const messages = {};
    for (const [k, v] of Object.entries(raw)) {
        if (k !== '_meta') { messages[k] = v; }
    }
    vm.runInContext(
        `uiCatalogs.set(${JSON.stringify(locale)}, ${JSON.stringify({ meta: raw._meta, messages })});`,
        ctx,
    );
    return messages;
}
let finished = false;
const unhandled = [];
process.on('unhandledRejection', reason => { unhandled.push(reason); });
process.on('beforeExit', () => {
    assert(finished, 'async test must reach its final assertion');
    assert.deepStrictEqual(unhandled, [], 'no unhandled rejections may escape');
});
(async () => {
const i18n = fs.readFileSync(path.join(JS_DIR, 'app-i18n.js'), 'utf8');
const core = fs.readFileSync(path.join(JS_DIR, 'app-core.js'), 'utf8');
Element.prototype.append = function(...children) { for (const child of children) { this.appendChild(child); } };
Element.prototype.replaceChildren = function(...children) { for (const child of [...this.children]) { child.remove(); } this.textContent = ''; for (const child of children) { this.appendChild(child); } };
Element.prototype.pause = function() {};
Element.prototype.load = function() {};
Element.prototype.play = function() { return Promise.resolve(); };
document.documentElement = new Element('html');

vm.runInContext(i18n, context);
const es = loadLocaleInto(context, 'es-419');
context.applyUiLocale('es-419');
vm.runInContext(sliceBetween(core, 'function showActionError(', 'function showConfirm('), context);
vm.runInContext(sliceBetween(core, 'const API = {', 'function getTaskLogUpdate('), context);
vm.runInContext('globalThis.API = API;', context);

const payload = {
    detail: 'Audio is already running.',
    message_key: 'error.task.already_running',
    message_values: { task: 'Audio' },
    data: { probe: 1 },
};
const expectedEs = es['error.task.already_running'].replace('{task}', 'Audio');
const makeApiError = () => {
    const err = new Error(payload.detail);
    err.status = 409;
    err.messageKey = payload.message_key;
    err.messageValues = payload.message_values;
    err.data = payload.data;
    return err;
};
const errResponse = (status = 409) => ({
    ok: false,
    status,
    statusText: 'Conflict',
    json: async () => payload,
});

// 1. app-sound-mixes.js: getCurrentContext 409 preserves messageValues + data, and refresh renders es-419.
for (const id of ['sound-mixes-content', 'sound-mixes-status', 'sound-mixes-refresh']) {
    body.appendChild(new Element('div', { id }));
}
context.Uint8Array = Uint8Array;
context.TextDecoder = TextDecoder;
context.confirm = () => true;
vm.runInContext(fs.readFileSync(path.join(JS_DIR, 'app-publication-validation.js'), 'utf8'), context);
vm.runInContext(fs.readFileSync(path.join(JS_DIR, 'app-sound-mix-cover.js'), 'utf8'), context);
vm.runInContext(fs.readFileSync(path.join(JS_DIR, 'app-sound-mixes.js'), 'utf8'), context);
context.fetch = async () => errResponse(409);
const origDescribe = context.describeApiError;
let seenSoundMixError = null;
context.describeApiError = err => { seenSoundMixError = err; return origDescribe(err); };
await vm.runInContext('SoundMixes.refresh()', context);
context.describeApiError = origDescribe;
assert.strictEqual(document.getElementById('sound-mixes-status').textContent, expectedEs, 'SoundMixes dropped message_values/translation on 409');
assert.deepStrictEqual(seenSoundMixError && seenSoundMixError.messageValues, payload.message_values, 'SoundMixes dropped messageValues on 409');
assert.deepStrictEqual(seenSoundMixError && seenSoundMixError.data, payload.data, 'SoundMixes dropped data on 409');

// 2. app-sound-cues.js
for (const id of ['sound-cues-content', 'sound-cues-status', 'sound-cues-refresh']) {
    body.appendChild(new Element('div', { id }));
}
vm.runInContext(fs.readFileSync(path.join(JS_DIR, 'app-sound-cues.js'), 'utf8'), context);
context.fetch = async () => errResponse(409);
await vm.runInContext('SoundCues.refresh()', context);
assert.strictEqual(document.getElementById('sound-cues-status').textContent, expectedEs, 'SoundCues dropped translation');

// 3. app-sound-renditions.js
for (const id of ['sound-renditions-content', 'sound-renditions-status', 'sound-renditions-refresh']) {
    body.appendChild(new Element('div', { id }));
}
vm.runInContext(fs.readFileSync(path.join(JS_DIR, 'app-sound-renditions.js'), 'utf8'), context);
context.fetch = async () => errResponse(409);
await vm.runInContext('SoundRenditions.refresh()', context);
assert.strictEqual(document.getElementById('sound-renditions-status').textContent, expectedEs, 'SoundRenditions dropped translation');

// 4. app-sound-assets.js
for (const id of ['sound-assets-list', 'sound-assets-status', 'sound-assets-file', 'sound-assets-import', 'sound-assets-cancel']) {
    body.appendChild(new Element('div', { id }));
}
context.FormData = FormData;
context.AbortController = AbortController;
vm.runInContext(fs.readFileSync(path.join(JS_DIR, 'app-sound-assets.js'), 'utf8'), context);
context.fetch = async () => errResponse(409);
await vm.runInContext('SoundAssets.refresh()', context);
assert.strictEqual(document.getElementById('sound-assets-status').textContent, expectedEs, 'SoundAssets.refresh dropped translation');

// 5. app-audio-channels.js
vm.runInContext(fs.readFileSync(path.join(JS_DIR, 'app-audio-channels.js'), 'utf8'), context);
const pickerContainer = body.appendChild(new Element('div', { id: 'picker-box' }));
context.window.createAudioChannelPicker(pickerContainer, new File(['a'], 'a.wav'), 'clone');
context.fetch = async () => errResponse(409);
await pickerContainer.querySelectorAll('button')[0].onclick();
const pickerStatus = pickerContainer.querySelectorAll('[role="status"]')[0];
assert.strictEqual(pickerStatus.textContent, expectedEs, 'AudioChannelPicker dropped translation');

// 6. app-project-scope.js
for (const id of ['source-scope-panel', 'source-scope-feedback', 'source-scope-search', 'source-scope-entry', 'source-scope-review', 'source-scope-undo-status', 'source-scope-find', 'source-scope-next', 'source-scope-preview', 'source-scope-apply', 'source-scope-undo', 'source-scope-discard']) {
    const node = body.appendChild(new Element('div', { id }));
    node.value = '';
}
context.flushVoiceSaves = async () => {};
vm.runInContext(fs.readFileSync(path.join(JS_DIR, 'app-project-scope.js'), 'utf8'), context);
context.fetch = async () => errResponse(409);
await context.refreshSourceScope();
assert.strictEqual(document.getElementById('source-scope-feedback').textContent, expectedEs, 'refreshSourceScope dropped translation');
document.getElementById('source-scope-entry').value = '1';
await context.previewSourceScope();
assert.strictEqual(document.getElementById('source-scope-feedback').textContent, expectedEs, 'previewSourceScope dropped translation');

// 7. app-translated-edition.js
for (const id of ['translated-edition-panel', 'translated-edition-feedback', 'translated-edition-pair', 'translated-edition-review', 'translated-edition-refresh', 'translated-edition-create', 'translated-edition-cancel']) {
    const node = body.appendChild(new Element('div', { id }));
    node.value = '';
}
vm.runInContext(fs.readFileSync(path.join(JS_DIR, 'app-translated-edition.js'), 'utf8'), context);
context.fetch = async () => errResponse(409);
const pairsErr = await context.refreshTranslatedEditionPairs();
assert.strictEqual(pairsErr, expectedEs, 'refreshTranslatedEditionPairs return dropped translation');
assert.strictEqual(document.getElementById('translated-edition-feedback').textContent, expectedEs, 'refreshTranslatedEditionPairs feedback dropped translation');
await context.loadTranslatedEditionLatestProposal();
assert.strictEqual(document.getElementById('translated-edition-feedback').textContent, expectedEs, 'loadTranslatedEditionLatestProposal dropped translation');

// 8. app-workspace.js (showCollectionOverview)
const libraryBox = body.appendChild(new Element('div', { id: 'workspace-library' }));
const check = libraryBox.appendChild(new Element('input', { type: 'checkbox', 'data-collection-select': 'book1' }));
check.checked = true;
body.appendChild(new Element('div', { id: 'workspace-collection-feedback' }));
body.appendChild(new Element('button', { id: 'workspace-collection-show' }));
body.appendChild(new Element('div', { id: 'workspace-collection' }));
context.currentTabName = 'home';
vm.runInContext(fs.readFileSync(path.join(JS_DIR, 'app-workspace.js'), 'utf8'), context);
context.fetch = async () => errResponse(409);
await context.showCollectionOverview();
assert(document.getElementById('workspace-collection-feedback').textContent.includes(expectedEs),
    `workspace collection overview dropped translation: ${document.getElementById('workspace-collection-feedback').textContent}`);

// 9. app-core.js (previewDocxUpload + clearSynthesisRecoveryWindows)
for (const id of ['upload-status', 'file-upload', 'docx-preview-panel', 'docx-preview-policy', 'docx-preview-warnings', 'docx-preview-text', 'docx-preview-accept', 'docx-preview-cancel']) {
    const node = body.appendChild(new Element('div', { id }));
    node.value = '';
}
context.currentBookFilename = 'book.txt';
context.chunkSnapshotBook = 'book.txt';
context.chunkSnapshotBookToken = 'a'.repeat(64);
const toasts = [];
context.showToast = (...args) => toasts.push(args);
vm.runInContext(sliceBetween(core, 'let docxPreviewCandidate =', 'document.getElementById(\'file-upload\').addEventListener'), context);
vm.runInContext(sliceBetween(core, 'window.clearSynthesisRecoveryWindows =', 'window.differentTake ='), context);
context.fetch = async () => errResponse(409);
const req = {};
const docxFile = new File(['x'], 'a.docx');
document.getElementById('file-upload').files = [docxFile];
context.window._bookSelectionEpoch = 1;
context.window._existingUploadSelectionRequest = req;
await context.window.previewDocxUpload(docxFile, req);
assert.strictEqual(document.getElementById('upload-status').textContent, expectedEs, 'previewDocxUpload dropped translation');
await context.window.clearSynthesisRecoveryWindows();
assert.strictEqual(toasts.at(-1)[0], expectedEs, 'clearSynthesisRecoveryWindows dropped translation');

await turn();
finished = true;
})().catch(error => { console.error(error); process.exitCode = 1; });
'''
        )
        result = _run_node(script, JS_DIR / 'app-i18n.js', JS_DIR, I18N_DIR)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)


class WorkbenchLocalizationAndSpacingTests(unittest.TestCase):
    """#4123: Localized showActionError/throw literals and retry button spacing."""

    def test_workbench_project_list_refresh_failed_has_no_trailing_space_and_separates_button(self):
        en = json.loads((I18N_DIR / 'ui.en.json').read_text(encoding='utf-8'))
        en_val = en['workbench.projects.refresh-failed']
        self.assertEqual(en_val, en_val.strip(), 'ui.en.json workbench.projects.refresh-failed must not have trailing space')

        script = (
            BASE_ASYNC_PREAMBLE
            + r'''
(async () => {
const i18n = fs.readFileSync(path.join(JS_DIR, 'app-i18n.js'), 'utf8');
const wb = fs.readFileSync(path.join(JS_DIR, 'app-kishirika-dataset.js'), 'utf8');
const elements = {};
const getEl = id => (elements[id] ||= { innerHTML: '', textContent: '', value: '', style: {} });
const ctx = {
    Map,
    WeakMap,
    Symbol,
    Intl,
    console: { error() {} },
    localStorage: { removeItem() {} },
    document: { documentElement: { setAttribute() {} }, getElementById: getEl, querySelectorAll: () => [] },
    window: {},
    API: { get: async () => { throw new Error('offline'); } },
    getEscapedHtml: (parts, ...vals) => parts.reduce((a, p, i) => a + p + (i < vals.length ? vals[i] : ''), ''),
};
vm.createContext(ctx);
vm.runInContext(i18n, ctx);
for (const loc of ['es-419', 'ja', 'zh-CN']) { loadLocaleInto(ctx, loc); }
vm.runInContext(sliceBetween(wb, 'let dsbRows = [];', 'function ensureDatasetProjectSwitchAllowed()'), ctx);

for (const loc of ['en', 'es-419', 'ja', 'zh-CN']) {
    ctx.applyUiLocale(loc);
    await ctx.dsbLoadProjects();
    const html = getEl('dsb-project-list-status').innerHTML;
    assert(html.includes('class="me-2"'), `${loc}: span must carry me-2 spacing class: ${html}`);
    assert(/<\/span>\s+<button\b/.test(html), `${loc}: span and button must have whitespace separation: ${html}`);
    const plain = html.replace(/<[^>]+>/g, '');
    if (loc === 'es-419') {
        assert(!plain.includes('luegoReintentar'), `es-419 glued text: ${plain}`);
        assert(plain.includes('luego Reintentar'), `es-419 missing space before Retry: ${plain}`);
    }
}

await turn();
finished = true;
})().catch(error => { console.error(error); process.exitCode = 1; });
'''
        )
        result = _run_node(script, JS_DIR, I18N_DIR)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_workbench_show_action_errors_and_nearby_throws_translate_across_all_locales(self):
        script = (
            BASE_ASYNC_PREAMBLE
            + r'''
(async () => {
const i18n = fs.readFileSync(path.join(JS_DIR, 'app-i18n.js'), 'utf8');
const core = fs.readFileSync(path.join(JS_DIR, 'app-core.js'), 'utf8');
const sysStats = fs.readFileSync(path.join(JS_DIR, 'app-kishirika-system-stats.js'), 'utf8');
const prep = fs.readFileSync(path.join(JS_DIR, 'app-kishirika-preparer.js'), 'utf8');
const wb = fs.readFileSync(path.join(JS_DIR, 'app-workbench.js'), 'utf8');

for (const loc of ['es-419', 'ja', 'zh-CN']) {
    const toasts = [];
    const elements = {};
    const getEl = id => (elements[id] ||= {
        value: '',
        checked: false,
        disabled: false,
        hidden: false,
        textContent: '',
        innerHTML: '',
        innerText: '',
        className: '',
        files: [],
        style: { display: '' },
        children: [],
        replaceChildren() {},
        appendChild() {},
    });
    let statusFail = false;
    let statusBody = {};
    const ctx = {
        Map,
        WeakMap,
        Set,
        Symbol,
        Intl,
        FormData,
        console: { error() {}, debug() {} },
        document: {
            documentElement: { setAttribute() {} },
            getElementById: getEl,
            querySelectorAll: () => [],
            addEventListener: () => {},
        },
        window: {},
        setInterval: () => 1,
        escapeHtml: s => String(s),
        showToast: (...args) => toasts.push(args),
        refreshLmStudioStatus: async () => {},
        loadConfig: async () => {},
        loadVoices: async () => { throw new Error('voices-fail'); },
        loadCastList: () => {},
        loadSavedScripts: () => {},
        loadDesignedVoices: () => {},
        dsbLoadProjects: () => {},
        updateSystemStats: () => {},
        updateEtaStatus: () => {},
        pollLmStudioStatus: () => {},
        claimTaskStart: () => {},
        releaseTaskStart: () => {},
        _startPolling: () => () => {},
        getTaskOwnershipMessage: () => '',
        API: {
            post: async () => { throw new Error('post-fail'); },
            get: async url => {
                if (statusFail) { throw new Error('registry-fail'); }
                if (url === '/api/status') { return statusBody; }
                if (url === '/api/status/dataset_builder') { return { running: true }; }
                return { running: false, logs: [] };
            },
            _handleError: async res => {
                if (!res.ok) { const e = new Error('http-fail'); e.status = res.status; throw e; }
            },
        },
        fetch: async () => ({ ok: false, status: 400 }),
        currentBookFilename: 'book.txt',
        chunkSnapshotBook: 'book.txt',
        chunkSnapshotBookToken: null,
    };
    ctx.window = ctx;
    vm.createContext(ctx);
    vm.runInContext(i18n, ctx);
    loadLocaleInto(ctx, loc);
    ctx.applyUiLocale(loc);
    vm.runInContext(sliceBetween(core, 'function showActionError(', 'function showConfirm('), ctx);
    vm.runInContext(sliceBetween(core, 'let docxPreviewCandidate =', 'document.getElementById(\'file-upload\').addEventListener'), ctx);
    vm.runInContext(sliceBetween(core, 'window.clearSynthesisRecoveryWindows =', 'window.differentTake ='), ctx);
    vm.runInContext(sysStats.slice(sysStats.indexOf('async function toggleLmStudioOptimize()')), ctx);
    vm.runInContext(wb, ctx);
    vm.runInContext(sliceBetween(prep, 'let prepBatchQueue =', 'window.startPreparer ='), ctx);

    // Wait for Init's loadConfig().then(loadVoices).catch() toast
    await turn();
    await turn();
    const initMsg = toasts.find(t => t[0].includes('voices-fail'))?.[0] || '';
    assert(initMsg, `${loc}: init loadVoices error toast missing`);
    assert(!initMsg.includes('Could not load voices'), `${loc}: init title untranslated: ${initMsg}`);
    assert(!initMsg.includes('Retry loading Voices after configuration finishes loading.'), `${loc}: init recovery untranslated: ${initMsg}`);

    // 1. toggleLmStudioOptimize
    toasts.length = 0;
    await ctx.toggleLmStudioOptimize();
    const lmMsg = toasts.at(-1)[0];
    assert(!lmMsg.includes('LM Studio settings update is unconfirmed'), `${loc}: LM Studio title untranslated: ${lmMsg}`);
    assert(!lmMsg.includes('Check the refreshed LM Studio status'), `${loc}: LM Studio recovery untranslated: ${lmMsg}`);

    // 2. reattachRunningPollers /api/status failure
    toasts.length = 0;
    statusFail = true;
    await ctx.reattachRunningPollers();
    const regMsg = toasts.at(-1)[0];
    assert(!regMsg.includes('Could not restore running task controls'), `${loc}: reattach all title untranslated: ${regMsg}`);
    assert(!regMsg.includes('Check the app connection and reload task status'), `${loc}: reattach all recovery untranslated: ${regMsg}`);

    // 3. reattachRunningPollers per-task failure + Active Dataset Builder throw
    toasts.length = 0;
    statusFail = false;
    statusBody = { dataset_builder: { running: true, ownership_unconfirmed: false } };
    await ctx.reattachRunningPollers();
    const taskMsg = toasts.at(-1)[0];
    assert(!taskMsg.includes('Could not restore dataset builder controls'), `${loc}: per-task title untranslated: ${taskMsg}`);
    assert(!taskMsg.includes('Check the app connection and task status'), `${loc}: per-task recovery untranslated: ${taskMsg}`);
    assert(!taskMsg.includes('Active Dataset Builder project is unavailable'), `${loc}: dataset_builder throw untranslated: ${taskMsg}`);

    // 4. _submitPreparer (single + batch)
    for (const [taskName, engTitle] of [
        ['preparer', 'Preparer start is unconfirmed'],
        ['batch_preparer', 'Batch preparer start is unconfirmed'],
    ]) {
        toasts.length = 0;
        await ctx._submitPreparer(taskName, new FormData());
        const prepMsg = toasts.at(-1)[0];
        assert(!prepMsg.includes(engTitle), `${loc}: ${taskName} title untranslated: ${prepMsg}`);
        assert(!prepMsg.includes('Check preparer task status and output files'), `${loc}: ${taskName} recovery untranslated: ${prepMsg}`);
    }

    // 5. _submitPreparerAfterSelection
    toasts.length = 0;
    await ctx._submitPreparerAfterSelection('preparer', async () => { throw new Error('prep-audio-fail'); });
    const selMsg = toasts.at(-1)[0];
    assert(!selMsg.includes('Could not prepare selected audio'), `${loc}: prepare audio title untranslated: ${selMsg}`);
    assert(!selMsg.includes('Your files are retained. Select an expired'), `${loc}: prepare audio recovery untranslated: ${selMsg}`);

    // 6. previewDocxUpload invalid response throw (app-core.js:3400)
    ctx.fetch = async () => ({ ok: true, json: async () => ({ text: 123 }) });
    const req = {};
    const docxFile = {};
    getEl('file-upload').files = [docxFile];
    ctx.window._bookSelectionEpoch = 1;
    ctx.window._existingUploadSelectionRequest = req;
    await ctx.window.previewDocxUpload(docxFile, req);
    const docxMsg = getEl('upload-status').textContent;
    assert(docxMsg && !docxMsg.includes('Invalid DOCX preview response'), `${loc}: DOCX invalid preview throw untranslated: ${docxMsg}`);

    // 7. clearSynthesisRecoveryWindows missing token throw (app-core.js:11106)
    toasts.length = 0;
    await ctx.window.clearSynthesisRecoveryWindows();
    const clearMsg = toasts.at(-1)[0];
    assert(clearMsg && !clearMsg.includes('Open Editor to load the current book'), `${loc}: clearSynthesisRecoveryWindows throw untranslated: ${clearMsg}`);
}

await turn();
finished = true;
})().catch(error => { console.error(error); process.exitCode = 1; });
'''
        )
        result = _run_node(script, JS_DIR, I18N_DIR)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
