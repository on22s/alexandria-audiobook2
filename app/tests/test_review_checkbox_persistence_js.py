"""Reload the Script tab in a fresh Node VM with only browser storage shared."""
import json
from pathlib import Path
import subprocess
import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile  # noqa: F401 - use the shared CI profile

STATIC = Path(__file__).resolve().parent.parent / 'static'
SETUP = r"""
const assert = require('node:assert/strict'), fs = require('fs'), vm = require('vm');
const read = file => fs.readFileSync(process.argv[1] + '/' + file, 'utf8');
const source = require(process.argv[1] + '/../tests/frontend_source.cjs').readCoreSource(process.argv[1]), html = read('index.html');
const key = 'alexandria.review-checkboxes', store = new Map();
const mode = 'review-batch-mode', merge = 'review-dedupe-speakers', strip = 'script-strip-front-matter';
const literal = 'script-literal-source-preserving', force = 'review-force-rerun';
const discover = 'review-batch-find-nicknames', twoPass = 'review-batch-bidirectional';
const ids = [mode, merge, strip, literal, force, discover, twoPass];
function section(start, stop) {
    const a = source.indexOf(start), b = source.indexOf(stop, a);
    assert(a >= 0 && b > a, start);
    return source.slice(a, b);
}
const code = [
    section('function getLocalStorageValue(', 'function getChapterTemplatePresets('),
    section('async function _loadScriptList(', '// Generate resumes saved progress'),
    section('// --- Single review', '// One-line "N changes:'),
    section('function getLoadedScriptSourceFilename(', '// Pause is SIGSTOP'),
    section('async function _startBatchScript()', 'loadExistingScriptUploads();'),
    section('async function buildCastList()', 'window.cancelCastList ='),
].join('\n');

async function reload(failure, stale = false, missing = []) {
    const fields = {}, selected = [], gets = [], posts = {};
    function el(id) {
        if (missing.includes(id)) { return null; }
        return fields[id] ??= {id, style:{}, value:'', classList:{add(){}, remove(){}},
            setAttribute(){}, addEventListener(event, fn){this[event] = fn;}};
    }
    const options = [];
    const ctx = {
        document: {getElementById:el, querySelectorAll(selector) {
            if (selector === '[data-review-option]') { return options; }
            assert.equal(selector, '.review-batch-check:checked');
            return selected;
        }},
        API: {
            async get(url) {
                gets.push(url);
                if (url === '/api/scripts') { return [{name:'One'}]; }
                assert.equal(url, '/api/review/checkpoints');
                return {checkpoints:[{book:'One'}, {book:'(active script)'}]};
            },
            async post(url, data) {
                posts[url] = JSON.parse(JSON.stringify(data));
                return {books:[{scripts:[]}], per_slot_context:100, worst_request_tokens:10};
            },
        },
        currentBookFilename:'One', t:(_, text)=>text, escapeHtml:String, _makePauseResumeHandler(){},
        confirmIfRemote:async()=>true, ensureScriptStartConfirmed:async()=>true, showConfirm:async()=>true,
        _resetPauseBtn(){}, pollScriptLogs(){}, pollReviewBatch(){}, _pollScriptBatchLogs(){}, isTaskFailed: () => false,
        scriptBatchQueue:[{storedFilename:'One'}], scriptBatchStartOperation:null, _scriptStartOver:false,
        makeScriptRecoveryStatus:()=>({}), scriptRecoverySelectionMatches:()=>true,
        reserveScriptRecoveryRun:()=>1, confirmScriptRecoveryRun:()=>true, bookPreflightJob:null,
        bookPreflightPending:false, renderBookPreflight(){}, renderBookPreflightVisibility(){}, _startPolling(){},
        showActionError(message, error){throw error;}, showToast:assert.fail,
    };
    ctx.window = ctx;
    if (failure !== 'missing') {
        Object.defineProperty(ctx, 'localStorage', {get(){
            if (failure === 'blocked') { throw new DOMException('blocked', 'SecurityError'); }
            return {getItem(k) {
                if (failure?.read) { throw new DOMException('blocked read', failure.read); }
                return store.get(k) ?? null;
            }, setItem(k, value) {
                if (failure === 'full' || failure?.write) {
                    throw new DOMException('blocked write', failure.write ?? 'QuotaExceededError');
                }
                store.set(k, value);
            }};
        }});
    }
    vm.createContext(ctx);
    for (const id of ids) {
        if (missing.includes(id)) { continue; }
        const tag = html.match(new RegExp('<input[^>]*id="' + id + '"[^>]*>'))[0];
        const box = el(id), listeners = [];
        box.defaultChecked = /\bchecked\b/.test(tag);
        box.checked = stale ? !box.defaultChecked : box.defaultChecked;
        // Node's EventTarget ignores capture order. In the browser, capture runs
        // before the inline handler, then the change listeners added by app-core.
        const handler = tag.match(/onchange="([^"]+)"/)?.[1];
        if (handler) { listeners.push(vm.runInContext('(function(){' + handler + '})', ctx)); }
        box.addEventListener = (type, fn, options) => {
            if (type !== 'change') { return; }
            if (options === true || options?.capture) { listeners.unshift(fn); }
            else { listeners.push(fn); }
        };
        box.change = () => listeners.forEach(fn => fn.call(box, {currentTarget: box}));
        if (tag.includes('data-review-option')) {
            assert.match(tag, /autocomplete="off"/);
            options.push(box);
        }
    }
    el('review-batch-context-window').value = '0';
    vm.runInContext(code, ctx);
    await new Promise(resolve => setImmediate(resolve));
    const state = () => Object.fromEntries(ids.filter(id => el(id)).map(id => [id, el(id).checked]));
    function toggle(id) {
        const box = el(id);
        box.checked = !box.checked;
        box.change();
    }
    return {ctx, el, selected, gets, posts, state, toggle};
}
"""


class ReviewCheckboxPersistenceTests(unittest.TestCase):
    def run_js(self, checks, actions=None):
        script = SETUP + """
let finished = false;
process.on('beforeExit', () => assert(finished, 'incomplete scenario'));
(async()=>{
""" + checks + """
    finished = true;
})().catch(e=>{console.error(e);process.exitCode=1;});
"""
        result = subprocess.run(['node', '-e', script, str(STATIC), json.dumps(actions)],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(0, result.returncode, result.stderr)

    # Start by unticking Merge in single mode, then exercise every other checkbox.
    @given(st.lists(st.integers(0, 6), min_size=1, max_size=15))
    @example([1, 2, 3, 4, 0, 6, 5, 0])
    def test_every_change_survives_reload(self, actions):
        self.run_js(r"""
let page = await reload();
for (const index of JSON.parse(process.argv[2])) {
    const id = ids[index];
    if ([discover, twoPass].includes(id) && !page.state()[mode]) { page.toggle(mode); }
    const before = page.state()[id];
    page.toggle(id);
    const after = page.state();
    assert.equal(after[id], !before, id);
    assert.deepEqual(JSON.parse(store.get(key) ?? 'null'), after, id);
    page = await reload();
    assert.deepEqual(page.state(), after, id);
}
""", actions)

    def test_batch_dependencies_picker_and_restart_buttons(self):
        self.run_js(r"""
let page = await reload();
page.toggle(merge);
page = await reload();
assert.equal(page.state()[merge], false);
assert.equal(page.state()[discover], true);
assert(!page.gets.includes('/api/scripts'));
page.toggle(mode);
assert.equal(JSON.parse(store.get(key))[discover], false);
page = await reload();
assert.equal(page.el('review-single-area').style.display, 'none');
assert.equal(page.el('review-batch-area').style.display, 'block');
assert.equal(page.el('btn-review-batch-start').style.display, 'inline-block');
assert.equal(page.gets.filter(url => url === '/api/scripts').length, 1);
assert.match(page.el('review-batch-list').innerHTML, /data-name="One"/);
assert.equal(page.el('btn-review-fresh').style.display, 'none');
assert.equal(page.el('btn-review-batch-fresh').style.display, 'none');
page.toggle(twoPass);
page = await reload();
page.selected.push({dataset:{name:'One'}});
page.ctx.syncReviewRestartButtons();
assert.equal(page.el('btn-review-batch-fresh').style.display, '');
await page.ctx.startBatchReview();
assert.deepEqual(page.posts['/api/review_script/batch/start'], {
    script_names:['One'], context_window:0, dedupe_speakers:true, force_review:false,
    find_nicknames:true, bidirectional:true,
});
page.toggle(discover);
page = await reload();
assert.equal(page.state()[twoPass], false);
page.toggle(mode);
assert.equal(page.el('review-single-area').style.display, 'block');
assert.equal(page.el('review-batch-area').style.display, 'none');
""")

    def test_restored_review_and_generation_requests(self):
        self.run_js(r"""
store.set('alexandria.review-context', JSON.stringify({mode:'chars', chars:81}));
let page = await reload();
for (const id of [merge, force, strip, literal]) { page.toggle(id); }
page = await reload();
await page.el('btn-review-script').click();
assert.equal(page.el('btn-review-script-contextual').disabled, true);
page.ctx._onReviewDone({status:'completed'});
await page.el('btn-review-script-contextual').click();
const flags = {dedupe_speakers:false, force_review:true};
assert.deepEqual(page.posts['/api/review_script'], flags);
assert.deepEqual(page.posts['/api/review_script_contextual'], {...flags, context_mode:'chars', window_size:81});
await page.ctx.startBookPreflight();
await page.ctx.buildCastList();
await page.el('btn-gen-script').click();
await page.ctx._startBatchScript();
for (const suffix of ['', '/preflight', '/batch/preflight', '/batch/start']) {
    const data = page.posts['/api/generate_script' + suffix];
    assert.equal(data.strip_front_matter, false);
    assert.equal(data.literal_source_preserving, true);
}
assert.equal(page.posts['/api/cast_list/build'].strip_front_matter, false);
page.toggle(mode);
page = await reload();
page.selected.push({dataset:{name:'One'}});
await page.ctx.startBatchReview();
assert.deepEqual(page.posts['/api/review_script/batch/start'], {
    ...flags, script_names:['One'], context_window:0, find_nicknames:false, bidirectional:false,
});
""")

    def test_defaults_storage_failures_and_partial_preferences(self):
        self.run_js(r"""
const defaults = {[mode]:false, [merge]:true, [strip]:true, [literal]:false,
    [force]:false, [discover]:true, [twoPass]:false};
for (const failure of ['missing', 'blocked', 'full', undefined]) {
    store.clear();
    const page = await reload(failure);
    assert.deepEqual(page.state(), defaults);
    assert(!store.has(key));
    page.toggle(strip);
    assert.equal(page.state()[strip], false);
    assert.equal((await reload(failure)).state()[strip], !!failure);
}
for (const raw of ['{', 'null', 'false', '42', '"abc"', '[true]', '{}']) {
    store.set(key, raw);
    assert.deepEqual((await reload(undefined, true)).state(), defaults);
}
store.set(key, JSON.stringify({[merge]:false, [strip]:'false', [literal]:1, [force]:true, other:true}));
assert.deepEqual((await reload()).state(), {...defaults, [merge]:false, [force]:true});
store.set(key, JSON.stringify({[mode]:true, [merge]:false, [discover]:true, [twoPass]:true}));
const batch = await reload();
assert.deepEqual(batch.state(), {...defaults, [mode]:true, [merge]:false, [discover]:false});
batch.toggle(merge);
assert.deepEqual(batch.state(), {...defaults, [mode]:true, [discover]:false});
assert.deepEqual((await reload()).state(), batch.state());
store.set(key, JSON.stringify({[mode]:true, [discover]:false, [twoPass]:true}));
assert.deepEqual((await reload()).state(), {...defaults, [mode]:true, [discover]:false});
""")

    def test_open_tabs_keep_unrelated_changes(self):
        self.run_js(r"""
const first = await reload();
const second = await reload();
first.toggle(strip);
second.toggle(force);
let page = await reload();
assert.equal(page.state()[strip], false, 'the older tab reverted the saved front-matter choice');
assert.equal(page.state()[force], true);

const firstBatch = await reload();
firstBatch.toggle(mode);
const secondBatch = await reload();
firstBatch.toggle(merge);
secondBatch.toggle(twoPass);
page = await reload();
assert.equal(page.state()[mode], true);
assert.equal(page.state()[merge], true);
assert.equal(page.state()[discover], true);
assert.equal(page.state()[twoPass], true);

const leavingBatch = await reload();
const changingBatch = await reload();
changingBatch.toggle(discover);
leavingBatch.toggle(mode);
page = await reload();
assert.equal(page.state()[mode], false);
assert.equal(page.state()[discover], false);
assert.equal(page.state()[twoPass], false);
""")

    def test_batch_changes_use_the_latest_dependencies_across_tabs(self):
        self.run_js(r"""
const saved = () => JSON.parse(store.get(key));
const single = await reload(), other = await reload();
single.toggle(merge);
other.toggle(mode);
const off = {...single.state(), [mode]:true, [discover]:false};
assert.deepEqual(other.state(), off);
assert.deepEqual(saved(), off);
other.selected.push({dataset:{name:'One'}});
await other.ctx.startBatchReview();
assert.deepEqual(other.posts['/api/review_script/batch/start'], {
    script_names:['One'], context_window:0, dedupe_speakers:false, force_review:false,
    find_nicknames:false, bidirectional:false,
});

// Enabling two-pass in the other tab must survive a stale tab entering batch.
other.toggle(twoPass);
single.toggle(mode);
assert.deepEqual(single.state(), other.state());
assert.deepEqual(saved(), other.state());
single.toggle(merge);
assert.deepEqual(single.state(), off);
assert.deepEqual(saved(), off);
other.toggle(twoPass);
assert.deepEqual(saved(), off, 'turning off two-pass must not revive merging');
assert.deepEqual(other.state(), off);

// The single tab can still change Merge while the stored mode is batch.
store.clear();
const book = await reload(), series = await reload();
series.toggle(mode);
series.toggle(twoPass);
book.toggle(merge);
assert.equal(book.state()[discover], true, 'single mode keeps its hidden choices');
assert.deepEqual(saved(), off);
assert.deepEqual((await reload()).state(), off);
""")

    def test_restore_tolerates_incomplete_batch_markup(self):
        self.run_js(r"""
store.set(key, JSON.stringify({[mode]:true, [force]:true}));
for (const id of [mode, merge, discover, twoPass, 'review-single-area', 'review-batch-area', 'btn-review-batch-start',
    'review-batch-list', 'btn-review-batch-fresh']) {
    const page = await reload(undefined, false, [id]);
    await page.ctx.refreshReviewRestart();
    assert.equal(await page.ctx.confirmReviewRestart(), null, 'no checkpoint token');
    assert.equal(page.state()[force], true, id);
    page.toggle(strip);
    assert.equal(JSON.parse(store.get(key))[strip], false, id);
    assert.equal(JSON.parse(store.get(key))[mode], true, id);
    store.set(key, JSON.stringify({[mode]:true, [force]:true}));
}
""")

    def test_storage_errors_keep_existing_choices(self):
        self.run_js(r"""
const stored = JSON.stringify({[strip]:false, [force]:false});
for (const error of ['SecurityError', 'QuotaExceededError']) {
    for (const failure of [{read:error}, {write:error}]) {
        store.set(key, stored);
        const page = await reload(failure);
        assert.equal(page.state()[strip], !!failure.read);
        page.toggle(force);
        assert.equal(page.state()[force], true);
        assert.equal(store.get(key), stored);
    }
}
// A transient read failure must not turn fallback defaults into saved choices.
const failure = {read:'SecurityError'};
store.set(key, JSON.stringify({[merge]:false, [strip]:false, [force]:true}));
const page = await reload(failure);
page.toggle(mode);
delete failure.read;
page.toggle(literal);
const next = await reload();
assert.equal(next.state()[merge], false);
assert.equal(next.state()[strip], false);
assert.equal(next.state()[force], true);
assert.equal(next.state()[literal], true);
assert.equal(next.state()[mode], true);
assert.equal(next.state()[discover], false);

// When a failed save succeeds later, two-pass still enables both prerequisites.
failure.write = 'QuotaExceededError';
const batch = await reload(failure);
batch.toggle(twoPass);
assert.equal(batch.state()[twoPass], true);
const expected = {...batch.state(), [force]:false};
assert.equal(JSON.parse(store.get(key))[twoPass], false);
delete failure.write;
batch.toggle(force);
assert.deepEqual(batch.state(), expected);
assert.deepEqual(JSON.parse(store.get(key)), expected);
assert.deepEqual((await reload()).state(), expected);
""")

    def test_batch_prerequisite_changes_survive_storage_recovery_after_leaving_batch(self):
        self.run_js(r"""
for (const blocked of [undefined, 'read', 'write']) {
    store.clear();
    const failure = {};
    const page = await reload(failure);
    page.toggle(mode);
    page.toggle(twoPass);
    assert.equal(page.state()[twoPass], true);

    if (blocked) { failure[blocked] = 'SecurityError'; }
    page.toggle(merge);
    page.toggle(mode);
    assert.equal(page.state()[mode], false);
    assert.equal(page.state()[discover], false);
    assert.equal(page.state()[twoPass], false);
    if (blocked) { assert.equal(JSON.parse(store.get(key))[twoPass], true); }

    const other = await reload();
    other.toggle(strip);
    delete failure[blocked];
    page.toggle(force);

    const restored = await reload();
    assert.deepEqual(restored.state(), {...page.state(), [strip]:false}, blocked);
    restored.toggle(merge);
    restored.toggle(mode);
    assert.equal(restored.state()[merge], true);
    restored.selected.push({dataset:{name:'One'}});
    await restored.ctx.startBatchReview();
    const request = restored.posts['/api/review_script/batch/start'];
    assert.equal(request.dedupe_speakers, true);
    assert.equal(request.find_nicknames, false);
    assert.equal(request.bidirectional, false);
}
""")
