"""Verify /api/system/stats polling times out, aborts, and recovers cleanly."""
from pathlib import Path
import subprocess
import unittest

from tests.frontend_source import build_frontend_js_dir
STATIC = build_frontend_js_dir()

HARNESS = r'''
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');

const coreSource = fs.readFileSync(process.argv[1] + '/app-core.js', 'utf8');
const wbSource = fs.readFileSync(process.argv[1] + '/app-workbench.js', 'utf8');
const statsSource = fs.readFileSync(process.argv[1] + '/app-kishirika-system-stats.js', 'utf8');

function makeClassList(initial = []) {
    const set = new Set(initial);
    return {
        add: value => set.add(value),
        remove: value => set.delete(value),
        contains: value => set.has(value),
    };
}

function turn() {
    return new Promise(resolve => setImmediate(resolve));
}

async function bounded(promise, label = 'operation') {
    let timer;
    try {
        return await Promise.race([
            promise,
            new Promise((_, reject) => {
                timer = setTimeout(() => reject(new Error(`${label} did not settle after deadline`)), 250);
            }),
        ]);
    } finally {
        clearTimeout(timer);
    }
}

function createHarness({ includeInit = false, pageBuild = 'old123' } = {}) {
    const elements = {};
    const getEl = id => {
        if (!elements[id]) {
            elements[id] = {
                style: { display: 'none' },
                textContent: '',
                title: '',
                hidden: true,
                classList: makeClassList(),
                scrollIntoView() {},
            };
        }
        return elements[id];
    };
    const timers = new Map();
    let timerSeq = 0;
    const intervals = [];
    const errors = [];
    const context = {
        AbortController,
        DOMException,
        console: {
            error: (...args) => errors.push(args),
        },
        setTimeout: (fn, delay) => {
            const id = ++timerSeq;
            timers.set(id, { id, fn, delay });
            return id;
        },
        clearTimeout: id => {
            timers.delete(id);
        },
        setInterval: (fn, delay) => {
            intervals.push({ fn, delay });
            return intervals.length;
        },
        document: {
            getElementById: getEl,
            querySelector: selector => (selector === 'meta[name="app-build"]' ? { content: pageBuild } : null),
            addEventListener: () => {},
        },
        window: {},
        getIntlUiLocale: () => 'en',
        t: (_key, english, values = {}) => String(english).replace(
            /\{(\w+)\}/g,
            (match, name) => (Object.prototype.hasOwnProperty.call(values, name) ? String(values[name]) : match),
        ),
    };
    if (includeInit) {
        for (const name of [
            'loadConfig', 'loadCastList', 'loadVoices', 'loadSavedScripts',
            'loadDesignedVoices', 'dsbLoadProjects', 'updateEtaStatus',
            'pollLmStudioStatus', 'reattachRunningPollers', 'showActionError',
        ]) {
            context[name] = name === 'loadConfig' ? async () => {} : () => {};
        }
    }
    vm.createContext(context);
    const apiStart = coreSource.indexOf('const API = {');
    const apiEnd = coreSource.indexOf('function getTaskLogUpdate(', apiStart);
    assert(apiStart >= 0 && apiEnd > apiStart, 'API slice bounds must match app-core.js');
    vm.runInContext(coreSource.slice(apiStart, apiEnd), context);

    const statsStart = statsSource.indexOf('const PAGE_BUILD =');
    const statsEnd = statsSource.indexOf('// Format a duration', statsStart);
    assert(statsStart >= 0 && statsEnd > statsStart, 'updateSystemStats slice bounds must match app-kishirika-system-stats.js');
    vm.runInContext(statsSource.slice(statsStart, statsEnd), context);

    return {
        context,
        elements,
        getEl,
        timers,
        intervals,
        errors,
        runInit() {
            const initStart = wbSource.indexOf('// Init');
            assert(initStart >= 0, 'Init slice bounds must match app-workbench.js');
            vm.runInContext(wbSource.slice(initStart), context);
        },
    };
}

let finished = false;
const unhandled = [];
process.on('unhandledRejection', reason => {
    unhandled.push(reason);
});
process.on('beforeExit', () => {
    assert(finished, 'async test must reach its final assertion');
    assert.deepStrictEqual(unhandled, [], 'no unhandled promise rejections may escape');
});
'''


class SystemStatsPollerTimeoutJsTests(unittest.TestCase):
    def run_js(self, script):
        result = subprocess.run(
            ['node', '-e', HARNESS + script, str(STATIC)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_hung_fetch_aborts_after_deadline_releases_guard_and_recovers_all_notices(self):
        self.run_js(r'''
(async () => {
    const h = createHarness({ pageBuild: 'old123' });
    const initialStats = {
        runtime: { short_revision: 'old123', revision: 'old123full', branch: 'main', python: '3.10', packages: { torch: '2.10' } },
        unsupported_python: null,
        gpu: { reserved_gb: 2.0, total_gb: 8.0, allocated_percent: 25 },
        disk: { free_gb: 50, low_space: false },
    };
    const staleStats = {
        runtime: { short_revision: 'stale999', revision: 'stale999full', branch: 'main', python: '3.10', packages: {} },
        unsupported_python: null,
        gpu: { reserved_gb: 9.9, total_gb: 10.0, allocated_percent: 99 },
        disk: { free_gb: 1, low_space: true },
    };
    const recoveredStats = {
        runtime: { short_revision: 'new789', revision: 'new789full', branch: 'main', python: '3.10', packages: { torch: '2.10' } },
        unsupported_python: { version: '3.10', oldest: '3.12', last_day: '2027-02-28' },
        gpu: { reserved_gb: 4.5, total_gb: 8.0, allocated_percent: 92 },
        disk: { free_gb: 9, low_space: true },
    };

    const requests = [];
    let mode = 'initial';
    let releaseHungFetch;
    h.context.fetch = async (url, options) => {
        assert.strictEqual(url, '/api/system/stats');
        requests.push({ url, options });
        if (mode === 'initial') {
            return { ok: true, json: async () => initialStats };
        }
        if (mode === 'hang-ignore-abort') {
            return await new Promise(resolve => {
                releaseHungFetch = () => resolve({ ok: true, json: async () => staleStats });
            });
        }
        return { ok: true, json: async () => recoveredStats };
    };

    // 1. Healthy poll populates initial readings and clears its deadline timer.
    await bounded(h.context.updateSystemStats(), 'initial poll');
    assert.strictEqual(requests.length, 1);
    assert(requests[0].options && requests[0].options.signal, 'stats GET must carry an AbortSignal');
    assert.strictEqual(requests[0].options.signal.aborted, false);
    assert.strictEqual(h.timers.size, 0, 'successful poll must clear its deadline timer');
    assert.strictEqual(h.getEl('sys-build-val').textContent, 'build old123');
    assert.strictEqual(h.getEl('sys-gpu-val').textContent, '2.0/8.0 GB');
    assert.strictEqual(h.getEl('sys-disk-val').textContent, '50 GB');
    assert.strictEqual(h.getEl('sys-status-error').textContent, '');
    assert.strictEqual(h.getEl('stale-build-banner').style.display, 'none');

    // 2. Hung poll stays single-flight until its 10s deadline, then aborts and releases the guard.
    mode = 'hang-ignore-abort';
    const stalled = h.context.updateSystemStats();
    await turn();
    assert.strictEqual(requests.length, 2);
    for (let i = 0; i < 3; i++) {
        await h.context.updateSystemStats();
    }
    assert.strictEqual(requests.length, 2, 'single-flight guard must suppress overlapping polls while in flight');
    assert.strictEqual(h.timers.size, 1, 'stalled poll must arm one finite deadline timer');
    const [deadlineTimer] = [...h.timers.values()];
    assert.strictEqual(deadlineTimer.delay, 10000, 'system stats deadline must match the 10000 ms polling interval');

    deadlineTimer.fn();
    await bounded(stalled, 'timed-out poll');
    assert.strictEqual(requests[1].options.signal.aborted, true, 'deadline expiry must abort the stalled fetch');
    assert.strictEqual(h.timers.size, 0, 'deadline expiry must clear its timer');
    assert(h.getEl('sys-status-error').textContent.includes('last available readings'), 'timeout must report stale readings');
    assert.strictEqual(h.getEl('sys-gpu-val').textContent, '2.0/8.0 GB', 'last known GPU reading must stay visible');
    assert.strictEqual(h.getEl('sys-disk-val').textContent, '50 GB', 'last known disk reading must stay visible');
    assert.strictEqual(h.errors.length, 1);
    assert.strictEqual(h.errors[0][0], 'Failed to update system stats');

    // 3. A late response from the timed-out transport must not clobber the UI.
    releaseHungFetch();
    await turn();
    await turn();
    assert.strictEqual(h.getEl('sys-gpu-val').textContent, '2.0/8.0 GB', 'late timed-out response must not overwrite GPU');
    assert.strictEqual(h.getEl('sys-build-val').textContent, 'build old123', 'late timed-out response must not overwrite build');
    assert.strictEqual(h.getEl('stale-build-banner').style.display, 'none', 'late timed-out response must not show stale banner');

    // 4. Next poll runs immediately (pending flag released) and updates every notice cleanly.
    mode = 'recover';
    await bounded(h.context.updateSystemStats(), 'recovery poll');
    assert.strictEqual(requests.length, 3, 'polling must resume after timeout');
    assert.strictEqual(h.timers.size, 0);
    assert.strictEqual(h.getEl('sys-build-val').textContent, 'build new789');
    assert.strictEqual(h.getEl('stale-build-banner').style.display, 'block');
    assert.strictEqual(h.getEl('unsupported-python-banner').style.display, 'block');
    assert.strictEqual(h.getEl('unsupported-python-badge').hidden, false);
    assert.strictEqual(h.getEl('sys-gpu-val').textContent, '4.5/8.0 GB');
    assert.strictEqual(h.getEl('sys-gpu').classList.contains('text-danger'), true);
    assert.strictEqual(h.getEl('sys-disk-val').textContent, '9 GB');
    assert.strictEqual(h.getEl('sys-disk').classList.contains('text-danger'), true);
    assert.strictEqual(h.getEl('sys-status-error').textContent, '', 'successful recovery must clear stale error notice');

    await turn();
    finished = true;
})().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
''')

    def test_hung_response_json_and_error_body_both_time_out_and_recover(self):
        self.run_js(r'''
(async () => {
    for (const stallStage of ['ok-body', 'error-body']) {
        const h = createHarness({ pageBuild: 'base01' });
        const requests = [];
        let releaseBody;
        let phase = 'stall';
        h.context.fetch = async (url, options) => {
            assert.strictEqual(url, '/api/system/stats');
            requests.push({ url, options });
            if (phase === 'stall') {
                return {
                    ok: stallStage === 'ok-body',
                    status: stallStage === 'ok-body' ? 200 : 502,
                    statusText: stallStage === 'ok-body' ? 'OK' : 'Bad Gateway',
                    json: () => new Promise(resolve => {
                        releaseBody = () => resolve(stallStage === 'ok-body'
                            ? { runtime: { short_revision: 'late99' }, gpu: null, disk: { free_gb: 1, low_space: true } }
                            : { detail: 'late gateway error' });
                    }),
                };
            }
            return {
                ok: true,
                json: async () => ({
                    runtime: { short_revision: 'fresh2' },
                    gpu: { reserved_gb: 1.0, total_gb: 8.0, allocated_percent: 12 },
                    disk: { free_gb: 77, low_space: false },
                }),
            };
        };

        const stalled = h.context.updateSystemStats();
        await turn();
        assert.strictEqual(requests.length, 1);
        assert.strictEqual(h.timers.size, 1, `${stallStage} must keep a 10s deadline active during res.json()`);
        const [deadlineTimer] = [...h.timers.values()];
        assert.strictEqual(deadlineTimer.delay, 10000);

        // Concurrent poll is suppressed while body stall is active.
        await h.context.updateSystemStats();
        assert.strictEqual(requests.length, 1);

        deadlineTimer.fn();
        await bounded(stalled, `${stallStage} timeout`);
        assert.strictEqual(requests[0].options.signal.aborted, true);
        assert.strictEqual(h.timers.size, 0);
        assert(h.getEl('sys-status-error').textContent.includes('last available readings'));

        // Late body resolution after timeout cannot clobber DOM.
        releaseBody();
        await turn();
        await turn();
        assert.strictEqual(h.getEl('sys-build-val').textContent, '');

        // Subsequent poll recovers cleanly.
        phase = 'recover';
        await bounded(h.context.updateSystemStats(), `${stallStage} recovery`);
        assert.strictEqual(requests.length, 2);
        assert.strictEqual(h.getEl('sys-build-val').textContent, 'build fresh2');
        assert.strictEqual(h.getEl('stale-build-banner').style.display, 'block');
        assert.strictEqual(h.getEl('sys-gpu-val').textContent, '1.0/8.0 GB');
        assert.strictEqual(h.getEl('sys-disk-val').textContent, '77 GB');
        assert.strictEqual(h.getEl('sys-status-error').textContent, '');
    }
    await turn();
    finished = true;
})().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
''')

    def test_init_interval_recovers_after_abort_rejecting_fetch_without_unhandled_rejection(self):
        self.run_js(r'''
(async () => {
    const h = createHarness({ includeInit: true, pageBuild: 'rev001' });
    const requests = [];
    let failFirst = true;
    h.context.fetch = (url, options) => {
        assert.strictEqual(url, '/api/system/stats');
        requests.push({ url, options });
        if (failFirst) {
            failFirst = false;
            return new Promise((_resolve, reject) => {
                options?.signal?.addEventListener('abort', () => {
                    reject(new DOMException('The operation was aborted.', 'AbortError'));
                });
            });
        }
        return Promise.resolve({
            ok: true,
            json: async () => ({
                runtime: { short_revision: 'rev002' },
                gpu: { reserved_gb: 3.0, total_gb: 16.0, allocated_percent: 18 },
                disk: { free_gb: 120, low_space: false },
            }),
        });
    };

    // Real page init starts updateSystemStats immediately and registers a 10s interval.
    h.runInit();
    await turn();
    const statsInterval = h.intervals.find(item => item.fn === h.context.updateSystemStats);
    assert(statsInterval, 'Init must register setInterval for updateSystemStats');
    assert.strictEqual(statsInterval.delay, 10000);
    assert.strictEqual(requests.length, 1, 'Init must dispatch the first stats poll');

    // A tick firing before the 10s deadline does not overlap the in-flight request.
    await statsInterval.fn();
    assert.strictEqual(requests.length, 1);

    // Expiring the deadline aborts fetch (triggering AbortError rejection) and releases the guard.
    assert.strictEqual(h.timers.size, 1);
    const [deadlineTimer] = [...h.timers.values()];
    assert.strictEqual(deadlineTimer.delay, 10000);
    deadlineTimer.fn();
    await turn();
    await turn();
    assert.strictEqual(requests[0].options.signal.aborted, true);
    assert.strictEqual(h.timers.size, 0);
    assert(h.getEl('sys-status-error').textContent.includes('last available readings'));

    // Next interval tick recovers live stats and clears the stale-readings notice.
    await bounded(statsInterval.fn(), 'interval recovery tick');
    assert.strictEqual(requests.length, 2);
    assert.strictEqual(h.getEl('sys-build-val').textContent, 'build rev002');
    assert.strictEqual(h.getEl('stale-build-banner').style.display, 'block');
    assert.strictEqual(h.getEl('sys-gpu-val').textContent, '3.0/16.0 GB');
    assert.strictEqual(h.getEl('sys-disk-val').textContent, '120 GB');
    assert.strictEqual(h.getEl('sys-status-error').textContent, '');

    await turn();
    finished = true;
})().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
''')


if __name__ == '__main__':
    unittest.main()
