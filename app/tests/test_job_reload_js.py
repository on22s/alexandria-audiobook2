"""Run the real startup dispatcher, controls and timers against task snapshots."""
import subprocess
import unittest

from tests.test_rescore6_replays import CORE, SETUP, WORKBENCH


BOOT = r"""
const read = name => fs.readFileSync(require('path').join(require('path').dirname(process.argv[2]), name), 'utf8');
coreSlice('function _makePauseResumeHandler(', 'function scriptRecoveryContextMatches(');
coreSlice('const PAUSE_BUTTON_FOR_TASK =', 'function syncSnapshotButton(');
coreSlice('const SCRIPT_MERGE_STAGE_MARKER =', '// Pause decorative');
coreSlice('function renderTexturedProgress(', '// --- End textured progress bars');
coreSlice('function getTaskCompletionOutcome(', 'function notifyJobDone(');
run(read('app-kishirika-preparer.js'));
delete context.pollVoicelab;
const intervals = [], ready = [], config = delay(), registry = delay();
context.document.readyState = 'loading';
context.document.addEventListener = (type, fn) => {
    if (type === 'DOMContentLoaded') { ready.push(fn); }
};
const ui = {
    script: ['btn-gen-script', 'btn-cancel-script', 'btn-pause-script', 'script-progress', 'script-progress-bar'],
    preparer: ['btn-prep-start', 'btn-prep-cancel', null, 'preparer-progress-section', 'preparer-progress-bar'],
    voicelab: ['btn-vl-start', 'btn-vl-cancel', 'btn-vl-pause', 'vl-progress', 'vl-progress-bar'],
};
ui.batch_preparer = ui.preparer;
const [start, cancel, pause, section, bar] = ui[task].map(id => id && el(id));
for (const id of ['preparer-logs', 'voicelab-logs']) { el(id).appendChild = node => { el(id).innerText += node.text; }; }
el('script-progress').hidden = true;
bar.dataset = {};
const wrap = {hidden:false, querySelector:()=>null};
bar.closest = selector => selector === '.tp-wrap' ? wrap : null;
if (pause) {
    const classes = new Set();
    pause.classList = {add:c=>classes.add(c), remove:c=>classes.delete(c), contains:c=>classes.has(c)};
    pause.innerHTML = 'Pause';
}
let startup;
const restore = context.reattachRunningPollers;
Object.assign(context, {
    loadConfig: async () => { await config.p; context.applyCurrentBookFilename('saved.txt'); },
    loadCastList(){}, loadSavedScripts(){}, updateSystemStats(){}, updateEtaStatus(){}, pollLmStudioStatus(){},
    loadPreparerOutputs(){}, taskStatusLabel: String,
    setInterval: (fn, ms) => intervals.push(ms),
    reattachRunningPollers: () => { startup = restore(); return startup; },
});
let state = {...live, paused:task === 'voicelab', eta:{fraction:0.375}};
let reads = 0;
context.API.get = async url => {
    if (url === '/api/status') {
        await registry.p;
        return {[task]:{running:state.running, status:state.status, start_time:state.start_time}};
    }
    if (url.split('?')[0] === '/api/status/' + task) { reads++; return state; }
    return initialGet(url);
};
function loadTabs() {
    run(read('app-voicelab.js'));
    context.refreshVoicelabHealth = () => {};
    context.document.readyState = 'interactive';
    ready.forEach(fn=>fn());
}
async function boot(order='config') {
    run(wb.slice(wb.indexOf('// Init')));
    if (order !== 'late-module') { loadTabs(); }
    if (order === 'config') { config.yes(); } else { registry.yes(); }
    await settle();
    registry.yes(); config.yes();
    await settle();
    if (order === 'late-module') { loadTabs(); }
    await settle();
    await startup;
    await settle();
    assert.deepStrictEqual(intervals, [10000,10000,30000]);
}
function assertControls(active, percent) {
    assert.strictEqual(start.disabled, active, 'Start');
    assert.strictEqual(cancel.style.display, active ? 'inline-block' : 'none', 'Cancel');
    const visible = task === 'script' ? !section.hidden : section.style.display !== 'none' && !wrap.hidden;
    assert.strictEqual(visible, active, 'progress visibility');
    if (active) { assert.strictEqual(bar.ariaValueNow, percent); }
    if (pause) {
        assert.strictEqual(pause.style.display, active ? 'inline-block' : 'none');
        if (active) {
            assert.strictEqual(pause.innerHTML.replace(/<[^>]*>/g,''), state.paused ? 'Resume' : 'Pause');
            assert.strictEqual(pause.classList.contains('btn-outline-success'), state.paused);
        }
    }
    assert.strictEqual(timers.length, active ? 1 : 0, 'scheduled polls');
}
"""


class JobReloadJsTests(unittest.TestCase):
    def run_tab(self, task, case):
        script = SETUP + f"\nconst task = '{task}';\n" + BOOT + r"""
(async () => {
""" + case + r"""
    assert.deepStrictEqual(unhandled, []);
    console.log('Finished');
})().catch(error => {console.error(error); process.exitCode=1;});
"""
        result = subprocess.run(
            ['node', '-e', script, str(CORE), str(WORKBENCH)],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertEqual(result.stderr, '')
        self.assertIn('Finished', result.stdout)

    def test_live_controls_follow_status_and_send_actions_once(self):
        for task in ('script', 'preparer', 'batch_preparer', 'voicelab'):
            with self.subTest(task=task):
                self.run_tab(task, r"""
await boot();
assertControls(true, '38');
assert.strictEqual(reads, 1, 'use the first task response');
await restore(); await settle();
assertControls(true, '38');
const before = reads;
state = {...state, paused:!state.paused, eta:{fraction:0.66}};
await tick(); await settle();
assertControls(true, '66');
assert.strictEqual(reads, before+1);
assert.strictEqual(bar.dataset.tpState, state.paused ? 'paused' : 'running');
const actions = {
    script: ['pauseResumeScript', 'cancelScript', '/api/generate_script'],
    voicelab: ['pauseResumeVoicelab', 'cancelVoicelab', '/api/voicelab'],
    preparer: [null, 'cancelPreparer', '/api/preparer'],
    batch_preparer: [null, 'cancelPreparer', '/api/preparer/batch'],
};
const [toggle, stop, path] = actions[task];
const expected = [];
if (toggle) {
    await context[toggle]();
    expected.push(path + (state.paused ? '/resume' : '/pause'));
    state = {...state, paused:!state.paused};
    await tick(); await settle();
    assertControls(true, '66');
}
await context[stop]();
expected.push(path+'/cancel');
assert.deepStrictEqual(effects.posts.map(([url])=>url), expected);
state = {...done, status:'cancelled'};
await tick(); await settle();
assertControls(false);
assert.strictEqual(effects.notifications.filter(([type])=>type === 'job').length, 1);
""")

    def test_inactive_reload_and_terminal_ticks_leave_controls_ready(self):
        for task in ('script', 'preparer', 'voicelab'):
            with self.subTest(task=task):
                self.run_tab(task, r"""
state = {running:false, status:'idle', logs:[]};
await boot();
assertControls(false);
for (const status of ['failed','done']) {
    state = {...live, paused:true, eta:null, logs:undefined};
    await restore(); await settle();
    assertControls(true, null);
    state = {...done, status, paused:true};
    await tick(); await settle();
    assertControls(false);
    await restore(); await settle();
    assertControls(false);
}
if (task === 'voicelab') {
    state = {...live, paused:false, eta:null};
    await restore(); await settle();
    assertControls(true, null);
    const noticesBefore = effects.notifications.length;
    state = {...done, status:'failed', paused:true, logs:['[AUTO-PAUSE]']};
    await tick(); await settle();
    assertControls(false);
    assert.strictEqual(pause.classList.contains('btn-outline-success'), false);
    assert.strictEqual(effects.notifications.slice(noticesBefore).filter(([type])=>type === 'toast').length, 0);
}
assert.deepStrictEqual(effects.posts, []);
assert.strictEqual(effects.notifications.filter(([type])=>type === 'job').length, task === 'voicelab' ? 3 : 2);
""")

    def test_registry_before_config_binds_script_to_saved_book(self):
        self.run_tab('script', r"""
state = {...state, paused:true};
await boot('registry');
assertControls(true, '38');
assert.strictEqual(context._scriptRecoveryRunSelection.book, 'saved.txt');
assert(context.scriptRecoverySelectionMatches(context._scriptRecoveryRunSelection));
""")

    def test_stale_startup_cannot_attach_after_user_selects_another_book(self):
        self.run_tab('script', r"""
run(wb.slice(wb.indexOf('// Init')));
selectBook('another.txt');
config.yes(); await settle();
registry.yes(); await startup; await settle();
assertControls(false);
assert(!context._scriptRecoveryRunActive);
""")

    def test_status_can_arrive_before_voice_lab_script_loads(self):
        self.run_tab('voicelab', r"""
await boot('late-module');
assertControls(true, '38');
""")

    def test_delayed_registry_cannot_replay_a_completed_job(self):
        for task in ('script', 'preparer', 'batch_preparer', 'voicelab'):
            with self.subTest(task=task):
                self.run_tab(task, r"""
await boot();
assertControls(true, '38');
const held = delay(), get = context.API.get;
context.API.get = url => url === '/api/status' ? held.p : get(url);
const refresh = restore();
state = done;
await tick(); await settle();
assertControls(false);
held.yes({[task]:{running:true, status:'running', start_time:live.start_time}});
await refresh; await settle();
assertControls(false);
assert.strictEqual(effects.notifications.filter(([type])=>type === 'job').length, 1);
""")

    def test_repeated_restore_cannot_fork_a_pending_script_poll(self):
        self.run_tab('script', r"""
state = {...live, worker_pending:true, status:'starting', logs:[]};
await boot();
await restore(); await settle();
assert(start.disabled);
assert.strictEqual(cancel.style.display, 'none');
assert.strictEqual(pause.style.display, 'none');
assert.strictEqual(timers.length, 1);
state = {...live, paused:true, eta:{fraction:0.5}};
await restore(); await settle();
assert.strictEqual(timers.length, 1, 'the reservation poll will adopt the live worker');
await tick(); await settle();
assertControls(true, '50');
state = {...live, worker_pending:true, task_claim_id:'b'.repeat(32), logs:[]};
await restore(); await settle();
assert.strictEqual(timers.length, 1, 'a replacement worker still has one poll');
""")

    def test_one_retry_after_a_lost_status_response(self):
        for task in ('script', 'preparer', 'voicelab'):
            with self.subTest(task=task):
                self.run_tab(task, r"""
await boot();
const get = context.API.get, errors = [];
context.console.error = (message, error) => errors.push(error.message);
context.API.get = async () => { throw Error('offline'); };
await tick(); await settle();
assert.deepStrictEqual(errors, ['offline']);
assertControls(true, '38');
context.API.get = get;
state = {...state, eta:{fraction:0.75}};
await tick(); await settle();
assertControls(true, '75');
""")
