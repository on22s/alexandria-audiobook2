"""Cancel at the Editor's actual row-save, snapshot and batch admission boundaries."""

from pathlib import Path
import subprocess
import tempfile
import unittest

from tests.test_editor_render_barrier import HARNESS, SOURCE


SETUP = r"""
(async () => {
const app = client(), ctx = app.context;
const run = code => vm.runInContext(code, ctx);
run(source.slice(source.indexOf('async function cancelTask('), source.indexOf('const scriptCancellationRequests')));
run(source.slice(source.indexOf('window.cancelRender ='), source.indexOf('async function _runBatchRender(')));
const buttons = {};
ctx.document.getElementById = id => buttons[id] ??= {style: {}, value: 'local'};
function checkButtons(active) {
    assert.strictEqual(run('isRenderingAll'), active);
    for (const id of ['btn-batch-fast', 'btn-regen-all']) {
        assert.strictEqual(buttons[id].style.display, active ? 'none' : 'inline-block');
    }
    assert.strictEqual(buttons['btn-cancel-render'].style.display, active ? 'inline-block' : 'none');
    assert(!buttons['btn-cancel-render'].disabled);
}
const events = [];
let polls = 0, followUps = 0, poll;
ctx._startPolling = (name, fetch, options) => {
    assert.strictEqual(name, 'render_batch');
    poll = {fetch, ...options};
    polls++;
    return () => { polls--; };
};
ctx.scheduleGenerationChunkPoll = () => { followUps++; };
const post = ctx.API.post;
let batch = '/api/generate_batch_fast';
let running = false, owner;
const tokens = [];
const get = ctx.API.get;
ctx.API.get = async url => url.split('?')[0] === '/api/status/audio'
    ? {running, last_batch_token: owner} : get(url);
ctx.ensureChunkRefresh = async () => JSON.parse(fs.readFileSync(artifact));
ctx.getBatchOutcome = () => ({completed: 0});
ctx.API.post = async (url, data) => {
    if (url === '/api/cancel_audio') {
        tokens.push(data.batch_token);
        if (running && data.batch_token && data.batch_token !== owner) {
            events.push('different_task');
            return {status: 'different_task', start_blocked: true};
        }
        const status = running ? 'cancelling' : 'not_running';
        events.push(status);
        running = false;
        return {status};
    }
    const reply = await post(url, data);
    if (url === batch) {
        events.push('started');
        owner = data.batch_token;
        running = true;
    }
    return reply;
};
app.setHold(false);

// Hold just the first start request, either before admission or on its way back.
async function holdStart(admitted) {
    const send = ctx.API.post;
    let resolve, reject;
    ctx.API.post = async (url, data) => {
        if (url !== batch) { return send(url, data); }
        ctx.API.post = send;
        const reply = admitted ? await send(url, data) : null;
        await new Promise((yes, no) => { resolve = yes; reject = no; });
        return admitted ? reply : send(url, data);
    };
    const render = ctx.startRender();
    await tick();
    assert(resolve, 'the batch POST must be in flight');
    return {render, resolve, reject};
}
"""


class CancelBeforeRenderTests(unittest.TestCase):
    def run_js(self, scenario):
        script = HARNESS + SETUP + scenario + r"""
finished = true;
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                ['node', '-e', script, str(SOURCE), str(Path(tmp) / 'chunks.json')],
                capture_output=True, text=True, timeout=15,
            )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def run_both_routes(self, scenario):
        for mode, route in [('local', '/api/generate_batch_fast'), ('external', '/api/generate_batch')]:
            with self.subTest(mode=mode):
                self.run_js(f"ctx.document.getElementById('tts-mode').value = {mode!r}; batch = {route!r};\n" + scenario)

    def test_cancel_reaches_worker_before_render_reply_and_late_reply_is_inert(self):
        self.run_both_routes(r"""
const first = await holdStart(true);
const token = owner;
await ctx.cancelRender();
assert.deepStrictEqual(tokens, [token]);
assert.deepStrictEqual(events, ['started', 'cancelling']);
assert(!running);
checkButtons(false);
assert(await ctx.startRender());
assert.notStrictEqual(owner, token);
const next = poll;
first.resolve();
assert.strictEqual(await first.render, false);
assert.deepStrictEqual(tokens, [token]);
assert.strictEqual(poll, next);
assert.strictEqual(polls, 1);
assert(running);
checkButtons(true);
""")

    def test_lost_start_reply_finds_own_terminal_record_after_another_batch(self):
        self.run_both_routes(r"""
const first = await holdStart(true);
const token = owner;
first.reject(Error('Lost reply'));
assert.strictEqual(await first.render, false);
running = false;
await ctx.API.post(batch, {batch_token: 'b'.repeat(32)});
running = false;
let requested;
ctx.API.get = async url => {
    if (url === '/api/chunks') { return get(url); }
    requested = url;
    return {running, last_batch_token: owner, batch_status: 'done'};
};
const terminal = await poll.fetch();
assert(poll.doneCheck(terminal));
assert.strictEqual(requested, '/api/status/audio?batch_token=' + token);
await poll.onDone(terminal);
checkButtons(false);
assert.strictEqual(polls, 0);
assert.deepStrictEqual(tokens, []);
assert.strictEqual(app.errors.length, 1, 'do not attribute the later batch to the first');
assert(await ctx.startRender());
""")

    def test_http_500_with_idle_status_restores_render_without_false_success(self):
        for status in ('rejected', None):
            self.run_both_routes(f"const result = {repr(status) if status else 'null'};\n" + r"""
const first = await holdStart(false);
const token = ctx._editorBatchStart.token;
first.reject(Object.assign(Error('Admission failed'), {status: 500}));
assert.strictEqual(await first.render, false);
let requested;
ctx.API.get = async url => {
    if (url === '/api/chunks') { return get(url); }
    requested = url;
    return {running: false, batch_status: result, last_batch_token: 'b'.repeat(32)};
};
const terminal = await poll.fetch();
assert(poll.doneCheck(terminal));
assert.strictEqual(requested, '/api/status/audio?batch_token=' + token);
await poll.onDone(terminal);
checkButtons(false);
assert.strictEqual(polls, 0);
assert.strictEqual(app.errors.length, 1);
assert.match(app.errors[0], /Admission failed/);
assert(await ctx.startRender());
""")

    def test_an_older_idle_poll_cannot_claim_a_later_start_reply(self):
        for failed in (False, True):
            with self.subTest(failed=failed):
                self.run_both_routes(f'const failed = {str(failed).lower()};\n' + r"""
const first = await holdStart(false);
await ctx.cancelRender();
let release;
ctx.API.get = () => new Promise(resolve => { release = resolve; });
const stale = poll.fetch();
if (failed) { first.reject(Object.assign(Error('Admission failed'), {status: 500})); }
else { first.resolve(); }
assert.strictEqual(await first.render, !failed);
release({running: false, batch_status: null});
assert.strictEqual(poll.doneCheck(await stale), false);
checkButtons(true);
ctx.API.get = async () => ({running: true, batch_status: 'pending'});
assert.strictEqual(poll.doneCheck(await poll.fetch()), false);
ctx.API.get = async () => ({running: false, batch_status: failed ? 'rejected' : 'done'});
const terminal = await poll.fetch();
assert(poll.doneCheck(terminal));
await poll.onDone(terminal);
checkButtons(false);
""")

    def test_cancel_during_row_save_keeps_edit_without_starting_audio(self):
        self.run_js(r"""
app.setHold(true);
const render = ctx.startRender();
await tick();
assert.strictEqual(app.gates.length, 1);
checkButtons(true);
await ctx.cancelRender();
checkButtons(false);
app.gates.shift()();
const dispatched = await render;
assert.strictEqual(JSON.parse(fs.readFileSync(artifact))[0].text, app.controls.text);
assert.deepStrictEqual(events, []);
assert.strictEqual(dispatched, false);
assert.strictEqual(app.batches.length, 0);
assert.strictEqual(polls + followUps, 0);
checkButtons(false);
""")

    def test_cancel_during_post_blocks_late_admission_then_allows_retry(self):
        self.run_both_routes(r"""
const send = ctx.API.post;
let blocked;
ctx.API.post = async (url, data) => {
    if (url === '/api/cancel_audio') {
        blocked = data.batch_token;
        return {status: 'not_running', start_blocked: true};
    }
    if (url === batch && blocked === data.batch_token) { return {status: 'cancelled'}; }
    return send(url, data);
};
const start = await holdStart(false);
const token = ctx._editorBatchStart.token;
assert.strictEqual(await ctx.startRender(), false);
await ctx.cancelRender();
assert.strictEqual(blocked, token);
checkButtons(false);
start.resolve();
assert.strictEqual(await start.render, false);
assert.deepStrictEqual(events, []);
assert(!running);
assert.strictEqual(polls, 0);
assert(followUps > 0);
checkButtons(false);
assert(await ctx.startRender());
assert.deepStrictEqual(events, ['started']);
assert(running);
assert.strictEqual(polls, 1);
checkButtons(true);
""")

    def test_cancel_after_lost_reply_but_not_after_explicit_refusal(self):
        for refused in (True, False):
            with self.subTest(refused=refused):
                self.run_js(f'const refused = {str(refused).lower()};\n' + r"""
const start = await holdStart(!refused);
start.reject(refused ? Object.assign(Error('Busy'), {status: 409}) : Error('Lost reply'));
assert.strictEqual(await start.render, false);
await ctx.cancelRender();
assert.deepStrictEqual(events, refused ? [] : ['started', 'cancelling']);
assert(!running);
assert(app.errors.some(message => message.includes(refused ? 'Busy' : 'Lost reply')));
checkButtons(false);
""")

    def test_failed_cancel_keeps_admitted_batch_visible_and_retryable(self):
        self.run_both_routes(r"""
const send = ctx.API.post;
let rejectCancel, target;
ctx.API.post = (url, data) => url === '/api/cancel_audio'
    ? new Promise((resolve, reject) => { target = data.batch_token; rejectCancel = reject; }) : send(url, data);
const start = await holdStart(true);
const cancel = ctx.cancelRender();
assert(rejectCancel);
assert.strictEqual(target, owner);
assert(buttons['btn-cancel-render'].disabled);
assert.strictEqual(await ctx.startRender(), false);
rejectCancel(Error('Cancel refused'));
await cancel;
assert(app.errors.some(message => message.includes('Cancel refused')));
assert(running);
assert.strictEqual(polls, 1);
assert.strictEqual(poll.doneCheck(await poll.fetch()), false);
checkButtons(true);
ctx.API.post = send;
await ctx.cancelRender();
assert(!running);
checkButtons(false);
start.resolve();
assert.strictEqual(await start.render, false);
assert.strictEqual(polls, 0);
""")

    def test_late_success_and_late_500_cannot_cancel_a_newer_batch(self):
        for success in (True, False):
            with self.subTest(success=success):
                self.run_js(f'const success = {str(success).lower()};\n' + r"""
const first = await holdStart(success);
running = false;
const other = 'b'.repeat(32);
await ctx.API.post(batch, {batch_token: other});
await ctx.cancelRender();
if (success) { first.resolve(); }
else { first.reject(Object.assign(Error('Admission failed'), {status: 500})); }
assert.strictEqual(await first.render, false);
assert(running, 'the other tab must keep rendering');
assert.strictEqual(owner, other);
assert.strictEqual(events.at(-1), 'different_task');
assert.match(tokens[0], /^[a-f0-9]{32}$/);
assert.notStrictEqual(tokens[0], other);
checkButtons(false);
""")

    def test_failed_immediate_cancel_and_failed_retry_keep_the_same_poll(self):
        for lost in (True, False):
            with self.subTest(lost=lost):
                self.run_both_routes(f'const lost = {str(lost).lower()};\n' + r"""
const send = ctx.API.post;
let fail;
ctx.API.post = (url, data) => {
    if (url !== '/api/cancel_audio') { return send(url, data); }
    assert.strictEqual(data.batch_token, owner);
    return new Promise((resolve, reject) => { fail = reject; });
};
const first = await holdStart(true);
const cancel = ctx.cancelRender();
assert(fail);
fail(Object.assign(Error('Unavailable'), {status: 503}));
await cancel;
checkButtons(true);
assert.strictEqual(polls, 1);
const original = poll;
if (lost) { first.reject(Error('Lost reply')); } else { first.resolve(); }
assert.strictEqual(await first.render, !lost);
assert.strictEqual(poll, original);
fail = null;
const retry = ctx.cancelRender();
await tick();
assert(fail);
assert.strictEqual(polls, 1);
assert.strictEqual(buttons['btn-cancel-render'].style.display, 'inline-block');
assert.strictEqual(await ctx.startRender(), false);
fail(Object.assign(Error('Unavailable'), {status: 503}));
await retry;
checkButtons(true);
assert.strictEqual(poll, original);
assert.strictEqual(poll.doneCheck(await poll.fetch()), false);
assert(running);
ctx.API.post = send;
await ctx.cancelRender();
assert(!running);
checkButtons(false);
""")

    def test_idle_before_delayed_admission_is_not_terminal_after_lost_reply(self):
        self.run_js(r"""
const first = await holdStart(false);
await ctx.cancelRender();
first.reject(Error('Lost reply'));
assert.strictEqual(await first.render, false);
assert.deepStrictEqual(events, ['not_running']);
checkButtons(true);
assert.strictEqual(polls, 1);
for (let i = 0; i < 3; i++) {
    assert.strictEqual(poll.doneCheck(await poll.fetch()), false);
}
assert.match(tokens[0], /^[a-f0-9]{32}$/);
await ctx.API.post(batch, {batch_token: tokens[0]});
assert.strictEqual(poll.doneCheck(await poll.fetch()), false);
checkButtons(true);
await ctx.cancelRender();
assert.deepStrictEqual(events, ['not_running', 'started', 'cancelling']);
assert(!running);
checkButtons(false);
""")

    def test_both_replies_lost_keep_cancel_until_the_blocked_start_is_confirmed(self):
        self.run_both_routes(r"""
const first = await holdStart(false);
const token = ctx._editorBatchStart.token;
ctx.API.post = async () => { throw Error('Cancel reply lost'); };
await ctx.cancelRender();
first.reject(Error('Render reply lost'));
assert.strictEqual(await first.render, false);
assert.strictEqual(poll.doneCheck(await poll.fetch()), false);
checkButtons(true);
ctx.API.get = async url => {
    assert.strictEqual(url, '/api/status/audio?batch_token=' + token);
    return {running: false, batch_status: 'cancelled'};
};
const done = await poll.fetch();
assert(poll.doneCheck(done));
await poll.onDone(done);
checkButtons(false);
assert.strictEqual(polls, 0);
assert.strictEqual(app.errors.length, 2);
""")

    def test_failed_cancel_allows_a_confirmed_terminal_poll_to_finish(self):
        self.run_js(r"""
const first = await holdStart(true);
const send = ctx.API.post;
ctx.API.post = async () => { throw Error('Offline'); };
await ctx.cancelRender();
first.reject(Error('Lost reply'));
await first.render;
checkButtons(true);
running = false;
const done = await poll.fetch();
assert.strictEqual(poll.doneCheck(done), true);
await poll.onDone(done);
checkButtons(false);
assert.strictEqual(polls, 0);
ctx.API.post = send;
assert(await ctx.startRender());
assert.notStrictEqual(owner, done.audio.last_batch_token);
""")

    def test_late_cancel_reply_cannot_reset_the_next_render(self):
        self.run_js(r"""
assert(await ctx.startRender());
const send = ctx.API.post;
let finish;
ctx.API.post = async () => new Promise(resolve => { finish = resolve; });
const cancel = ctx.cancelRender();
running = false;
const done = await poll.fetch();
assert(poll.doneCheck(done));
await poll.onDone(done);
checkButtons(false);
ctx.API.post = send;
assert(await ctx.startRender());
finish({status: 'cancelling'});
await cancel;
assert.strictEqual(polls, 1);
checkButtons(true);
""")

    def test_lost_reply_without_prior_cancel_waits_for_its_own_worker(self):
        self.run_js(r"""
const send = ctx.API.post;
let pending;
ctx.API.post = (url, data) => {
    if (url !== batch) { return send(url, data); }
    pending = data;
    throw Error('Lost reply');
};
assert.strictEqual(await ctx.startRender(), false);
checkButtons(true);
owner = 'c'.repeat(32);
assert.strictEqual(poll.doneCheck(await poll.fetch()), false);
await send(batch, pending);
assert.strictEqual(poll.doneCheck(await poll.fetch()), false);
await ctx.cancelRender();
assert.deepStrictEqual(tokens, [pending.batch_token]);
assert(!running);
checkButtons(false);
""")

    def test_start_timeout_and_cancel_timeout_leave_a_scoped_retry(self):
        self.run_both_routes(r"""
run(source.slice(source.indexOf('const API = {'), source.indexOf('function getTaskLogUpdate(')));
ctx.AbortController = AbortController;
ctx.ensureEditorRenderSnapshot = async () => [{id: 7, uid: 'row-7', text: 'Synthetic', status: 'pending'}];
const timers = new Map();
ctx.setTimeout = (fn, ms) => { timers.set(ms, fn); return ms; };
ctx.clearTimeout = ms => timers.delete(ms);
const requests = [];
ctx.fetch = async (url, options) => {
    requests.push([url, JSON.parse(options.body).batch_token]);
    if (requests.length < 3) { return new Promise(() => {}); }
    return {ok: true, json: async () => ({status: 'cancelling'})};
};
const render = ctx.startRender();
await tick();
const cancel = ctx.cancelRender();
assert.strictEqual(requests.length, 2);
timers.get(10000)();
await cancel;
checkButtons(true);
assert.strictEqual(polls, 1);
timers.get(30000)();
assert.strictEqual(await render, false);
checkButtons(true);
assert.strictEqual(polls, 1);
await ctx.cancelRender();
const token = requests[0][1];
assert.match(token, /^[0-9a-f]{32}$/);
assert.deepStrictEqual(requests, [[batch, token], ['/api/cancel_audio', token], ['/api/cancel_audio', token]]);
assert.strictEqual(timers.size, 0);
checkButtons(false);
""")

    def test_cancelled_preparation_cannot_dispatch_or_reset_a_new_render(self):
        for stage in ('snapshot', 'delivery', 'confirmation', 'second snapshot', 'stale error'):
            with self.subTest(stage=stage):
                self.run_js(f'const stage = {stage!r};\n' + r"""
const target = stage === 'delivery' ? 'refreshDeliveryReview' :
    stage === 'confirmation' ? 'showConfirm' : 'ensureEditorRenderSnapshot';
const original = ctx[target];
let release, reads = 0;
ctx[target] = async (...args) => {
    const result = await original(...args);
    if (++reads === (stage === 'second snapshot' ? 2 : 1)) {
        await new Promise(resolve => { release = resolve; });
        if (stage === 'stale error') { throw Error('late failure'); }
    }
    return result;
};
const first = ctx.startRender(stage === 'confirmation' || stage === 'second snapshot');
await tick();
assert(release);
await ctx.cancelRender();
checkButtons(false);
assert.strictEqual(await ctx.startRender(), true);
release();
assert.strictEqual(await first, false);
assert.deepStrictEqual(events, ['started']);
assert.deepStrictEqual(app.errors, []);
assert.strictEqual(polls, 1);
checkButtons(true);
""")

    def test_normal_render_posts_selection_once_and_polls_until_cancel(self):
        self.run_js(r"""
assert.strictEqual(await ctx.startRender(), true);
assert.strictEqual(app.batches.length, 1);
assert.strictEqual(app.batches[0].url, batch);
assert.match(owner, /^[0-9a-f]{32}$/);
assert.deepStrictEqual(app.batches[0].data, {
    batch_token: owner,
    indices: [7], expected_book_token: 'book-token', expected_uids: ['row-7']
});
assert.deepStrictEqual(events, ['started']);
assert.strictEqual(polls, 1);
checkButtons(true);
await ctx.cancelRender();
assert.deepStrictEqual(events, ['started', 'cancelling']);
assert.deepStrictEqual(tokens, [owner]);
assert.strictEqual(polls, 0);
checkButtons(false);
""")
