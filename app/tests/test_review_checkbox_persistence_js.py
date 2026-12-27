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
const source = read('js/app-core.js'), html = read('index.html');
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
    section('// --- Single review', '// --- Nickname discovery'),
    section('function getLoadedScriptSourceFilename(', '// Pause is SIGSTOP'),
    section('async function _startBatchScript()', 'loadExistingScriptUploads();'),
    section('async function buildCastList()', 'window.cancelCastList ='),
].join('\n');

async function reload(failure, stale = false) {
    const fields = {}, selected = [], gets = [], posts = {};
    function el(id) {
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
        _resetPauseBtn(){}, pollScriptLogs(){}, pollReviewBatch(){}, _pollScriptBatchLogs(){},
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
            return {getItem:k=>store.get(k) ?? null, setItem(k, value) {
                if (failure === 'full') { throw new DOMException('full', 'QuotaExceededError'); }
                store.set(k, value);
            }};
        }});
    }
    vm.createContext(ctx);
    for (const id of ids) {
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
        box.change = () => listeners.forEach(fn => fn.call(box));
        if (tag.includes('data-review-option')) {
            assert.match(tag, /autocomplete="off"/);
            options.push(box);
        }
    }
    el('review-batch-context-window').value = '0';
    vm.runInContext(code, ctx);
    await new Promise(resolve => setImmediate(resolve));
    const state = () => Object.fromEntries(ids.map(id => [id, el(id).checked]));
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
assert.deepEqual((await reload()).state(), {...defaults, [mode]:true, [merge]:false, [discover]:false});
store.set(key, JSON.stringify({[mode]:true, [discover]:false, [twoPass]:true}));
assert.deepEqual((await reload()).state(), {...defaults, [mode]:true, [discover]:false});
""")
