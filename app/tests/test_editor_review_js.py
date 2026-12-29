"""Behavioral review UI: real identity races, original controls, and live drafts."""
from html.parser import HTMLParser
from pathlib import Path
import subprocess
import unittest
from tests.frontend_source import build_frontend_js_dir
from tests.test_ui_help_js import DOM_FIXTURE
from tests.frontend_source import build_frontend_js_dir

STATIC = Path(__file__).resolve().parent.parent/'static'
SETUP = r'''
vm.runInContext(fs.readFileSync(process.argv[1].replace('app-editor-review.js','app-i18n.js'),'utf8'),context);
Object.defineProperty(Element.prototype,'classList',{get(){const node=this;return {contains:value=>node.className.split(/\s+/).includes(value),add(value){if(!this.contains(value)){node.className+=' '+value;}},remove(value){node.className=node.className.split(/\s+/).filter(item=>item!==value).join(' ');}};}});
Object.defineProperty(Element.prototype,'disabled',{get(){return this.hasAttribute('disabled');},set(value){if(value){this.setAttribute('disabled','');}else{this.removeAttribute('disabled');}}});
Element.prototype.querySelector=function(s){return this.querySelectorAll(s)[0]||null;};
Element.prototype.append=function(...children){for(const child of children){this.appendChild(child);}};
Element.prototype.replaceChildren=function(...children){for(const child of [...this.children]){child.remove();}this.textContent='';this.append(...children);};
Element.prototype.scrollIntoView=function(){this.scrolled=true;};
Element.prototype.focus=function(){document.activeElement=this;this.fire('focusin');};
function el(id,tag='div',parent=body){return parent.appendChild(new Element(tag,{id}));}
const html=fs.readFileSync(process.argv[2],'utf8');
for(const match of html.matchAll(/id="(editor-(?:quality|line)[^"]*)"/g)){el(match[1]);}
const inspector=body.appendChild(new Element('aside',{class:'editor-line-inspector'}));context.getComputedStyle=()=>({position:'sticky'});
context.t=(key,english,values={})=>String(english).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(values,n)?String(values[n]):m);
context.joinUiSentences=(parts,locale)=>(Array.isArray(parts)?parts:[]).filter(part=>typeof part==='string'&&part.trim()!=='').map(part=>part.trim()).join(' ');
context.formatUiSafetyText=context.t;context.getIntlUiLocale=()=> 'en';
const tbody=el('chunks-table-body','tbody'),rows=new Map(),fields=new Map(),plays=[],generates=[],scrolls=[],errors=[],toasts=[];let stops=0,expands=0;
document.querySelector=s=>s.startsWith('#chunks-table-body ')?tbody.querySelector(s.slice(19)):body.querySelector(s);
document.querySelectorAll=s=>s.startsWith('#chunks-table-body ')?tbody.querySelectorAll(s.slice(19)):body.querySelectorAll(s);
context.currentBookFilename='Book A';context.chunkSnapshotBook='Book A';context.chunkSnapshotBookToken='b'.repeat(64);context.chunkSnapshotRevision='a'.repeat(64);
function makeRow(chunk){
 const row=tbody.appendChild(new Element('tr',{'data-id':String(chunk.id),'data-uid':chunk.uid,'data-book-token':context.chunkSnapshotBookToken,class:'chunk-row'}));rows.set(chunk.uid,row);
 const controls={};for(const [key,cls,tag] of [['text','chunk-text','textarea'],['instruct','chunk-instruct','textarea'],['pause_after','chunk-pause-after','input'],['speaker','chunk-speaker','select']]){const field=row.appendChild(new Element(tag,{class:cls}));field.value=String(chunk[key]??'');controls[key]=field;}
 fields.set(chunk.uid,controls);row.appendChild(new Element('button',{class:'chunk-toggle-btn'}));
 if(chunk.audio_path){const audio=row.appendChild(new Element('audio',{class:'chunk-audio',src:'/synthetic.wav','data-id':String(chunk.id)}));audio.play=async()=>{plays.push(audio);audio.fire('play');};audio.pause=()=>{};}
 return row;
}
context.cachedChunks=[{id:0,uid:'u0',speaker:'UNKNOWN',text:'<img onerror=bad()>',instruct:'softly',pause_after:200,status:'error',error:'synthetic refusal'},{id:1,uid:'u1',speaker:'Hero',text:'Saved words',instruct:'',status:'done',audio_path:'one.wav',source_entry_indices:[5,7]}];context.cachedChunks.forEach(makeRow);
context.scrollToChunkRow=id=>{scrolls.push(id);const c=context.cachedChunks.find(c=>c.id===id);if(c){rows.get(c.uid).style.display='';}};
context.toggleChunkExpand=button=>{expands++;button.closest('tr').classList.add('expanded');};
context.stopSequence=()=>{stops++;};context.generateChunk=async id=>{generates.push(id);};
context.showToast=(...args)=>toasts.push(args);context.showActionError=(...args)=>errors.push(args);
context.API={get:async()=>facts()};
context.isEditorEditPending=()=>false;
const core=fs.readFileSync(process.argv[1].replace('app-editor-review.js','app-core.js'),'utf8');
vm.runInContext(core.slice(core.indexOf('        function getEditorFieldValue('),core.indexOf('        window.suggestChunkGap =')),context);
function facts(){return {book_token:context.chunkSnapshotBookToken,revision:context.chunkSnapshotRevision,rows:context.cachedChunks.map((c,i)=>({id:c.id,uid:c.uid,issues:i===0?['unknown','failed']:['drift'],audio:c.status==='done'?'present':'not_rendered',drift:c.status==='done'?'flagged':'not_rendered'}))};}
vm.runInContext(fs.readFileSync(process.argv[1],'utf8'),context);document.getElementById('editor-quality-filter').value='all';
const run=s=>vm.runInContext(s,context),tick=()=>new Promise(resolve=>setImmediate(resolve));
let completed=false;process.on('beforeExit',()=>assert(completed,'scenario must finish its awaited assertions'));
(async()=>{
'''


POLL_SETUP = r'''
// Run the real status delta, save queue, badge, review and speech controls together.
Object.assign(context, context.window);
context.window = context;
let poll, delta = {}, review = () => savedFacts(), integrity = () => ({status:'differences', hunks:Array(6)});
Object.assign(context, {
    URLSearchParams, isPlayingSequence:false, isAudioPlaying:()=>false, isRenderingAll:false,
    chunkRefreshPromise:null, chunkRefreshAgain:false, chunkRefreshForced:false, loadChunksTimer:null,
    setTimeout(callback, delay) { assert.equal(delay, 2000); poll = callback; return 1; },
    clearTimeout() {}, updateChunkRow() {}, _driftKey:JSON.stringify,
});
run(core.slice(core.indexOf('// --- Textured progress bars (#2042) ---'), core.indexOf('// --- End textured progress bars ---')));
run(core.slice(core.indexOf('let editorIntegrityView ='), core.indexOf('async function refreshRuntimeEstimate(')));
run(core.slice(core.indexOf('const pendingChunkEdits ='), core.indexOf('async function flushChunkEdits(')));
run(core.slice(core.indexOf('function ensureChunkRefresh('), core.indexOf('window.toggleChunkExpand =')));
run(fs.readFileSync(process.argv[1].replace('app-editor-review.js','app-speech-verification.js'),'utf8'));
context.refreshRuntimeEstimate = context.refreshDeliveryReview = async () => {};
tbody.rows = [{}, ...rows.values()];
const badge = el('editor-integrity-badge');
const get = id => document.getElementById('editor-' + id);
const [line, saved] = context.cachedChunks;
line.status = 'generating';
saved.audio_revision = 'take';
saved.speech_verification = {uid:saved.uid, book_token:context.chunkSnapshotBookToken,
    audio_revision:'take', expected_text:saved.text, audio:{sha256:'digest'}};
function savedFacts() {
    const data = facts();
    data.rows[0].outlier = {status:'not_rendered'};
    return data;
}
context.API.get = async url => {
    if (url.startsWith('/api/chunks/status?revision=')) {
        return {book_token:context.chunkSnapshotBookToken, revision:context.chunkSnapshotRevision,
            total:2, full:false, chunks:[], changed_ids:[], ...delta};
    }
    if (url === '/api/editor/integrity') { return integrity(); }
    if (url.startsWith('/api/chunks/quality?')) { return review(); }
    throw Error(url);
};
await context.loadChunks();
await tick();
assert(context.selectEditorReviewLineById(0, false));
function display() {
    return [badge.textContent, badge.className, get('quality-binding').textContent,
        get('line-quality').textContent, get('line-outlier').textContent,
        get('line-speech').textContent, get('line-speech-recheck').disabled];
}
assert.equal(badge.textContent, '6 word differences');
assert.match(get('quality-binding').textContent, /^Saved snapshot/);
assert.match(get('line-quality').textContent, /^Audio not rendered/);
assert.equal(get('line-outlier').textContent, 'Not rendered');
assert.equal(get('line-speech').textContent, 'No current speech check');
'''


BATCH_INTEGRITY_SETUP = POLL_SETUP + r'''
run(core.slice(core.indexOf('window.cancelRender ='), core.indexOf("document.getElementById('btn-merge').addEventListener")));
for (const id of ['btn-batch-fast','btn-regen-all','btn-cancel-render']) { el(id); }
const audio = {running:true, status:'running', eta:{progress:'1/2', elapsed_seconds:2}};
let fetchBatch, statusReads = 0, rowReads = 0, checks = 0;
context.ensureEditorRenderSnapshot = async () => context.cachedChunks;
context._startPolling = (name, fetch) => { assert.equal(name, 'render_batch'); fetchBatch = fetch; };
context.API.post = async () => ({total_chunks:1, workers:1});
const read = context.API.get;
context.API.get = async (url, options) => {
    assert.equal(options.timeoutMs, 10000, url);
    if (url === '/api/status/audio') { statusReads++; return audio; }
    if (url.startsWith('/api/chunks/status')) { rowReads++; }
    if (url === '/api/editor/integrity') { checks++; }
    return read(url);
};
async function batchTick() {
    audio.eta.elapsed_seconds += 2;
    const result = await fetchBatch();
    await tick();
    return result;
}
assert(await context.renderBatchFast());
'''


TIMED_POLL_SETUP = "context._bookSelectionEpoch = 0;\n" + POLL_SETUP + r'''
// Keep the real GET deadline and error handling. Drive only the network and clock.
run(core.slice(core.indexOf('const API = {'), core.indexOf('function getTaskLogUpdate(')));
const status = el('chunk-load-status'), timers = new Map();
let reads = 0, retries = 0, signal;
context.AbortController = AbortController;
context.describeApiError = error => error.message;
context.setTimeout = (callback, delay) => {
    if (delay === 2000) { retries++; }
    timers.set(callback, delay);
    return callback;
};
context.clearTimeout = callback => timers.delete(callback);
function fire(delay) {
    assert.equal(timers.size, 1);
    const [[callback, wait]] = timers;
    assert.equal(wait, delay);
    timers.delete(callback);
    return callback();
}
const reply = (data, status = 200) => ({ok:status === 200, status, json:async () => data});
'''


POLL_RETRY_SETUP = TIMED_POLL_SETUP + r'''
context.fetch = async (url, options) => {
    if (url === '/api/editor/integrity') { return reply(integrity()); }
    if (url.startsWith('/api/chunks/quality?')) { return reply(savedFacts()); }
    assert.match(url, /^\/api\/chunks\/status\?/);
    if (++reads === 1) {
        if (failure === 'timeout') {
            signal = options.signal;
            return reply(new Promise(() => {}));
        }
        if (typeof failure === 'number') {
            return reply({detail:'Failed'}, failure);
        }
        throw new TypeError('Disconnected');
    }
    return reply({book_token:context.chunkSnapshotBookToken, revision:'d'.repeat(64), total:2,
        full:false, changed_ids:[0], chunks:[{...line, status:'done', audio_path:'take.wav'}]});
};
'''


class EditorReviewJsTests(unittest.TestCase):
    def test_generation_polls_keep_current_badge_and_inspector_while_checking(self):
        self.run_js(POLL_SETUP + r'''
for (const id of [0, 1]) {
    assert(context.selectEditorReviewLineById(id, false));
    const before = display();
    assert.equal(get('line-speech-recheck').disabled, id === 0);
    let finishReview, finishIntegrity, reads = 0;
    review = () => new Promise(resolve => { reads++; finishReview = resolve; });
    integrity = () => new Promise(resolve => { reads++; finishIntegrity = resolve; });
    const reading = poll();
    assert.deepEqual(display(), before, 'while reading chunk status');
    await reading;
    assert.deepEqual(display(), before, 'while rechecking the same revision');
    await poll();
    assert.deepEqual(display(), before, 'next tick during a slow check');
    assert.equal(reads, 2, 'each check has only one request in flight');
    finishReview(savedFacts());
    finishIntegrity({status:'differences', hunks:Array(6)});
    await tick();
    assert.deepEqual(display(), before);
}
''')

    def test_generation_poll_updates_external_facts_and_rejects_failed_status(self):
        self.run_js(POLL_SETUP + r'''
let finish;
const slow = new Promise(resolve => { finish = resolve; });
review = () => slow.then(() => {
    const data = savedFacts();
    data.rows[0].outlier.status = 'flagged';
    return data;
});
integrity = () => slow.then(() => ({status:'verified'}));
await poll();
assert.match(get('quality-binding').textContent, /^Saved snapshot/);
assert.equal(get('line-outlier').textContent, 'Not rendered');
finish(); await tick();
assert.match(get('line-outlier').textContent, /Acoustic outlier/);
assert.equal(badge.textContent, 'Saved text matches source');
// Speech rechecks call the shared snapshot reader directly.
delta = {revision:'f'.repeat(64)};
integrity = () => ({status:'differences', hunks:[{}]});
await context.ensureChunkRefresh(false); await tick();
assert.equal(badge.textContent, '1 word difference');
context.API.get = async () => { throw Error('status failed'); };
await poll();
assert.match(get('quality-binding').textContent, /^Stale/);
assert.equal(badge.textContent, 'Source check pending');
''')

    def test_single_line_poll_retries_only_transient_failures_for_the_same_selection(self):
        for failure in (500, 'network', 'timeout', 400, 409, 422, 'switch', 'reselect', 'batch'):
            with self.subTest(failure=failure):
                self.run_js(f"const failure = {failure!r};\n" + POLL_RETRY_SETUP + r'''
const pending = poll();
if (failure === 'timeout') {
    const overlap = context.loadChunks(false, {generationPoll:true});
    await tick();
    assert.equal(signal.aborted, false);
    fire(10000);
    assert.equal(signal.aborted, true);
    await overlap;
}
await pending;
assert.equal(reads, 1);
assert.match(status.innerHTML, /alert-warning/);
assert.equal(context.cachedChunks[0].status, 'generating');
if ([400, 409, 422].includes(failure)) {
    assert.match(status.innerHTML, /Open Script/);
    assert.equal(timers.size, 0);
} else {
    assert.equal(retries, 1, 'schedule just one retry after a failed status read');
    if (failure === 'switch') { context.currentBookFilename = 'Book B'; }
    if (failure === 'reselect') { context._bookSelectionEpoch++; }
    if (failure === 'batch') { context.isRenderingAll = true; }
    await fire(2000);
    await tick();
    if (['switch', 'reselect', 'batch'].includes(failure)) {
        assert.equal(reads, 1, 'the old poll must stop');
    } else {
        assert.equal(reads, 2);
        assert.equal(context.cachedChunks[0].status, 'done');
        assert.equal(status.innerHTML, '');
        assert.match(get('quality-binding').textContent, /^Saved snapshot/);
    }
    assert.equal(timers.size, 0);
}
''')

    def test_retry_chunks_preserves_only_the_current_single_line_poll(self):
        for outcome in (500, 400, 409, 422, 'switch', 'reselect', 'batch'):
            with self.subTest(outcome=outcome):
                self.run_js(f"const failure = 500, outcome = {outcome!r};\n" + POLL_RETRY_SETUP + r'''
await poll();
assert.equal(reads, 1);
assert.equal(timers.size, 1);
const [scheduled] = timers.keys();
assert.equal(timers.get(scheduled), 2000);
const retry = status.innerHTML.match(/onclick="(loadChunks\(true\))"[^>]*>Retry chunks/);
assert.ok(retry, status.innerHTML);

if (outcome === 'switch') { context.currentBookFilename = 'Book B'; }
if (outcome === 'reselect') { context._bookSelectionEpoch++; }
if (outcome === 'batch') { context.isRenderingAll = true; }

// The button requests a full snapshot before the scheduled poll can run.
const fetch = context.fetch;
context.fetch = async url => {
    assert.equal(url, '/api/chunks/status');
    reads++;
    return reply({detail:'Failed'}, typeof outcome === 'number' ? outcome : 500);
};
await run(retry[1]);
context.fetch = fetch;
assert.equal(reads, 2);
assert.equal(timers.has(scheduled), false);
assert.equal(context.cachedChunks[0].status, 'generating');
assert.match(status.innerHTML, /alert-warning/);
if (outcome === 500) {
    await fire(2000);
    await tick();
    assert.equal(reads, 3);
    assert.equal(context.cachedChunks[0].status, 'done');
    assert.equal(status.innerHTML, '');
}
assert.equal(timers.size, 0);
''')

    def test_generation_poll_rejects_failures_and_late_results_after_edits(self):
        self.run_js(POLL_SETUP + r'''
review = async () => { throw Error('review failed'); };
integrity = async () => { throw Error('integrity failed'); };
await poll(); await tick();
assert.match(get('quality-binding').textContent, /^Stale/);
assert.match(get('line-quality').textContent, /unavailable or stale/);
assert.equal(badge.textContent, 'Source comparison unavailable');
review = savedFacts;
integrity = () => ({status:'verified'});
await poll(); await tick();
assert.match(get('quality-binding').textContent, /^Saved/);
let finish, save;
const slow = new Promise(resolve => { finish = resolve; });
const prior = savedFacts();
review = () => slow.then(() => prior);
integrity = () => slow.then(() => ({status:'verified'}));
await poll();
assert.equal(run('editorReviewFresh'), true);
const field = fields.get('u0').text;
field.value = 'New line';
field.fire('input');
assert.match(get('line-state').textContent, /Unsaved row edits/);
context.API.post = () => new Promise(resolve => { save = resolve; });
const editing = context.applyChunkEdits(0, {text:field.value});
finish(); await tick();
assert.match(get('quality-binding').textContent, /^Stale/);
assert.equal(badge.textContent, 'Edits awaiting save');
await poll(); await tick();
assert.equal(get('line-text').textContent, 'New line');
assert.equal(run('editorReviewFresh'), false);
assert.equal(badge.textContent, 'Save edits before checking source');
save({text:'New line'}); await editing; await tick();
assert.equal(context.chunkSnapshotRevision, null);
assert.equal(run('editorReviewFresh'), false);
''')

    def test_generation_poll_invalidates_rendered_revision_and_discards_old_book(self):
        self.run_js(POLL_SETUP + r'''
delta = {revision:'c'.repeat(64), changed_ids:[0], chunks:[{...line, status:'done', audio_path:'new.wav'}]};
let finish;
const slow = new Promise(resolve => { finish = resolve; });
review = () => slow.then(savedFacts);
integrity = () => slow.then(() => ({status:'verified'}));
await poll();
assert.equal(context.cachedChunks[0].status, 'done');
assert.match(get('quality-binding').textContent, /^Stale/);
assert.match(get('line-speech').textContent, /unavailable or stale/);
assert.equal(badge.textContent, '6 word differences', 'audio-only changes preserve the source verdict');
run(core.slice(core.indexOf('function applyCurrentBookFilename('), core.indexOf('function enqueueBookSelection(')));
context.applyCurrentBookFilename('Book B');
finish(); await tick();
assert.equal(run('editorReviewFresh'), false);
assert.equal(get('line-content').hidden, true);
assert.equal(badge.textContent, 'Source check pending');
''')

    def test_generation_poll_invalidates_a_changed_text_snapshot(self):
        self.run_js(POLL_SETUP + r'''
let finish;
integrity = () => new Promise(resolve => { finish = resolve; });
delta = {revision:'e'.repeat(64), changed_ids:[0], chunks:[{...line, text:'New saved text'}]};
await poll();
assert.equal(badge.textContent, 'Source check pending');
finish({status:'verified'});
await tick();
assert.equal(badge.textContent, 'Saved text matches source');
''')

    def test_explicit_refresh_retires_a_pre_voice_save_review(self):
        self.run_js(POLL_SETUP + r'''
const beforeSave = savedFacts();
beforeSave.rows[0].outlier.status = 'flagged';
let releaseQuality, releaseSnapshot;
review = () => new Promise(resolve => { releaseQuality = resolve; });
await poll();
const getStatus = context.API.get;
context.API.get = async url => url.startsWith('/api/chunks/status')
    ? new Promise(resolve => { releaseSnapshot = resolve; }) : getStatus(url);
context.currentTabName = 'editor';
context.refreshEditorForVoiceChange();
await tick();
releaseQuality(beforeSave);
await tick();
assert.match(get('quality-binding').textContent, /^Stale/);
assert.equal(get('line-outlier').textContent, 'Outlier evidence is unavailable. Refresh review.');
review = savedFacts;
releaseSnapshot({book_token:context.chunkSnapshotBookToken, revision:context.chunkSnapshotRevision,
    total:2, full:false, chunks:[], changed_ids:[]});
await tick();
assert.match(get('quality-binding').textContent, /^Saved/);
assert.equal(get('line-outlier').textContent, 'Not rendered');
''')

    def test_batch_status_failure_invalidates_only_the_active_render(self):
        for scenario in ('canceled', 'replaced', 'active'):
            with self.subTest(scenario=scenario):
                self.run_js(f"const scenario = {scenario!r};\n" + TIMED_POLL_SETUP + r'''
run(core.slice(core.indexOf('const _pollGen ='), core.indexOf('const PAUSE_BUTTON_FOR_TASK =')));
run(core.slice(core.indexOf('async function cancelTask('), core.indexOf('const scriptCancellationRequests')));
run(core.slice(core.indexOf('window.cancelRender ='), core.indexOf("document.getElementById('btn-merge').addEventListener")));
for (const id of ['btn-batch-fast','btn-regen-all','btn-cancel-render']) { el(id); }
context.ensureEditorRenderSnapshot = async () => context.cachedChunks;
line.status = 'pending';
integrity = () => ({status:'verified'});
const pending = [];
context.fetch = async url => {
    if (url === '/api/generate_batch_fast') { return reply({total_chunks:1}); }
    if (url === '/api/cancel_audio') { return reply({status:'cancelling'}); }
    if (url === '/api/status/audio') { return new Promise(resolve => pending.push(resolve)); }
    return reply(await context.API.get(url));
};
await context.loadChunks();
await tick();
assert(await context.renderBatchFast());
assert.equal(pending.length, 1);
if (scenario !== 'active') {
    await context.cancelRender();
    await tick();
    if (scenario === 'replaced') { assert(await context.renderBatchFast()); }
}
assert.equal(badge.textContent, 'Saved text matches source');
assert.match(get('quality-binding').textContent, /^Saved snapshot/);
const before = display();
pending[0](reply({detail:'Status unavailable'}, 500));
await tick();
if (scenario === 'active') {
    assert.equal(badge.textContent, 'Source check pending');
    assert.match(get('quality-binding').textContent, /^Stale/);
    assert.equal(retries, 1);
} else {
    assert.deepEqual(display(), before);
    assert(![...timers.values()].includes(2000), 'the canceled batch must not poll again');
    assert.equal(pending.length, scenario === 'replaced' ? 2 : 1);
}
''')

    def test_cancel_keeps_following_a_batch_that_is_still_running(self):
        for scenario in ('refused', 'failed read'):
            with self.subTest(scenario=scenario):
                self.run_js(f"const scenario = {scenario!r};\n" + TIMED_POLL_SETUP + r'''
run(core.slice(core.indexOf('const _pollGen ='), core.indexOf('const PAUSE_BUTTON_FOR_TASK =')));
run(core.slice(core.indexOf('async function cancelTask('), core.indexOf('const scriptCancellationRequests')));
run(core.slice(core.indexOf('window.cancelRender ='), core.indexOf("document.getElementById('btn-merge').addEventListener")));
for (const id of ['btn-batch-fast','btn-regen-all','btn-cancel-render']) { el(id); }
context.ensureEditorRenderSnapshot = async () => context.cachedChunks;
context.getActionErrorMessage = (...args) => args.join(' ');
line.status = 'pending';
let failRead = false;
context.fetch = async url => {
    if (url === '/api/generate_batch_fast') { return reply({total_chunks:1}); }
    if (url === '/api/cancel_audio') { return scenario === 'refused' ? reply({detail:'Busy'}, 409) : reply({status:'cancelling'}); }
    if (url === '/api/status/audio') { return new Promise(() => {}); }
    if (failRead && url.startsWith('/api/chunks/status')) { failRead = false; return reply({detail:'Failed'}, 500); }
    return reply(await context.API.get(url));
};
await context.loadChunks();
await tick();
assert(await context.renderBatchFast());
line.status = 'generating';
failRead = scenario === 'failed read';
await context.cancelRender();
await tick();
assert.equal(failRead, false);
const next = [...timers].find(([, delay]) => delay === 2000);
assert(next, 'the worker still owns a line, so the Editor must read it again');
delta = {revision:'e'.repeat(64), changed_ids:[0], chunks:[{...line, status:'done', audio_path:'take.wav'}]};
timers.delete(next[0]);
await next[0]();
await tick();
assert.equal(context.cachedChunks[0].status, 'done');
assert(![...timers.values()].includes(2000), 'a finished batch must not poll again');
''')

    def test_cancel_before_admission_keeps_following_the_batch_that_starts(self):
        self.run_js(TIMED_POLL_SETUP + r'''
run(core.slice(core.indexOf('const _pollGen ='), core.indexOf('const PAUSE_BUTTON_FOR_TASK =')));
run(core.slice(core.indexOf('function getBatchOutcome('), core.indexOf('function pollReviewBatch()')));
context.runDriftCheck = () => {};
run(core.slice(core.indexOf('async function cancelTask('), core.indexOf('const scriptCancellationRequests')));
run(core.slice(core.indexOf('window.cancelRender ='), core.indexOf("document.getElementById('btn-merge').addEventListener")));
for (const id of ['btn-batch-fast','btn-regen-all','btn-cancel-render']) { el(id); }
context.ensureEditorRenderSnapshot = async () => context.cachedChunks;
context.getActionErrorMessage = (...args) => args.join(' ');
line.status = 'pending';
let admit, running = false, cancels = 0;
context.fetch = async url => {
    if (url === '/api/generate_batch_fast') { return new Promise(resolve => { admit = resolve; }); }
    if (url === '/api/cancel_audio') { cancels++; return reply({status:'not_running', reset_chunks:0}); }
    if (url.split('?')[0] === '/api/status/audio') { return reply({running}); }
    return reply(await context.API.get(url));
};
await context.loadChunks();
await tick();
const render = context.renderBatchFast();
await tick();
assert(admit, 'the batch request must be waiting for its answer');
await context.cancelRender();
await tick();
assert.equal(cancels, 1, 'send Cancel before the admission reply');
assert.equal([...timers.values()].filter(ms => ms === 2000).length, 1, 'an unconfirmed Cancel must keep polling');
assert(!document.getElementById('btn-cancel-render').disabled);
admit(reply({total_chunks:1}));
assert(await render);
await tick();
const next = () => [...timers].find(([, delay]) => delay === 2000);
for (const [status, revision] of [['generating', 'd'], ['done', 'e']]) {
    running = status === 'generating';
    const poll = next();
    assert(poll, 'the batch started after Cancel, so the Editor must read its rows');
    delta = {revision:revision.repeat(64), changed_ids:[0], chunks:[{...line, status}]};
    timers.delete(poll[0]);
    await poll[0]();
    await tick();
    assert.equal(context.cachedChunks[0].status, status);
}
assert(!next(), 'a finished batch must not poll again');
assert.equal(cancels, 1);
assert(!context.isRenderingAll);
''')

    def test_unchanged_batch_ticks_read_status_without_rebuilding_rows_or_rechecking_source(self):
        self.run_js(BATCH_INTEGRITY_SETUP + r'''
for (let id = 2; id < 3000; id++) {
    const uid = 'u' + id;
    context.cachedChunks.push({...saved, id, uid});
    tbody.rows.push({dataset:{id:String(id), uid, bookToken:context.chunkSnapshotBookToken}});
}
delta = {total:3000};
await batchTick();
assert.equal(checks, 1);
const before = display(), original = context.cachedChunks;
let paints = 0;
for (const name of ['renderEditorQualityInbox', 'renderPendingCount', 'renderTexturedProgress']) {
    const paint = context[name];
    context[name] = (...args) => { paints++; return paint?.(...args); };
}
for (let i = 0; i < 6; i++) { await batchTick(); }
assert.deepEqual([statusReads, rowReads, checks, paints], [7, 7, 1, 0]);
assert.strictEqual(context.cachedChunks, original);
assert.deepEqual(display(), before);
integrity = () => ({status:'verified'});
delta = {total:3000, revision:'c'.repeat(64), changed_ids:[0],
    chunks:[{...line, status:'done', audio_path:'new.wav'}]};
await batchTick();
assert.equal(context.cachedChunks[0].status, 'done');
assert.equal(badge.textContent, 'Saved text matches source');
assert(paints > 0);
paints = 0;
delta = {total:3000};
await batchTick();
assert.deepEqual([checks, paints], [2, 0]);
''')

    def test_batch_integrity_refreshes_on_progress_status_revision_and_new_take(self):
        self.run_js(BATCH_INTEGRITY_SETUP + r'''
await batchTick();
for (const change of [
    () => { audio.eta.progress = '2/2'; },
    () => { audio.cancel = true; },
    () => { audio.status = 'cancelled'; },
    () => { delta = {revision:'d'.repeat(64)}; },
    () => { delta = {changed_ids:[1], chunks:[{...saved, audio_revision:'replacement'}]}; },
]) {
    const prior = checks;
    change();
    integrity = () => ({status:'differences', hunks:Array(prior + 1)});
    await batchTick();
    assert.equal(checks, prior + 1);
    assert.equal(badge.textContent, (prior + 1) + ' word differences');
    delta = {};
    await batchTick();
    assert.equal(checks, prior + 1);
}
assert.equal(context.cachedChunks[1].audio_revision, 'replacement');
await context.ensureChunkRefresh(false);
await tick();
assert.equal(checks, 7, 'a direct speech recheck still reads integrity');
''')

    def test_batch_integrity_supersedes_slow_checks_on_row_change_and_stop(self):
        for outcome in ('done', 'cancelled', 'failed'):
            with self.subTest(outcome=outcome):
                self.run_js(BATCH_INTEGRITY_SETUP + f"const outcome = {outcome!r};\n" + r'''
const pending = [];
integrity = () => new Promise((resolve, reject) => pending.push({resolve, reject}));
await batchTick();
await batchTick();
assert.equal(pending.length, 1);
delta = {revision:'d'.repeat(64), changed_ids:[0], chunks:[{...line, status:'done', audio_path:'new.wav'}]};
await batchTick();
assert.equal(pending.length, 2);
assert.equal(badge.textContent, '6 word differences', 'no pending flash for an audio change');
delta = {};
audio.running = false;
audio.status = outcome;
assert((await batchTick()).finished);
assert.equal(pending.length, 3, 'read the final state even with no new rows');
pending[2].resolve({status:'differences', hunks:[{}]});
await tick();
assert.equal(badge.textContent, '1 word difference');
pending[1].reject(Error('late failure'));
pending[0].resolve({status:'verified'});
await tick();
assert.equal(badge.textContent, '1 word difference');
''')

    def test_batch_integrity_retries_failures_and_respects_text_and_edit_invalidation(self):
        self.run_js(BATCH_INTEGRITY_SETUP + r'''
integrity = async () => { throw Error('connection lost'); };
await batchTick();
assert.equal(badge.textContent, 'Source comparison unavailable');
integrity = () => ({status:'verified'});
await batchTick();
assert.equal(badge.textContent, 'Saved text matches source');
const getStatus = context.API.get;
context.API.get = async (url, options) => {
    if (url.startsWith('/api/chunks/status')) { throw Error('read failed'); }
    return getStatus(url, options);
};
await assert.rejects(batchTick(), /read failed/);
assert.equal(badge.textContent, 'Source check pending');
context.API.get = getStatus;
await batchTick();
assert.equal(checks, 3);
assert.equal(badge.textContent, 'Saved text matches source');
let finish, save;
integrity = () => new Promise(resolve => { finish = resolve; });
delta = {revision:'e'.repeat(64), changed_ids:[0], chunks:[{...line, text:'Updated line'}]};
await batchTick();
assert.equal(badge.textContent, 'Source check pending');
context.API.post = () => new Promise(resolve => { save = resolve; });
const editing = context.applyChunkEdits(0, {text:'New draft'});
finish({status:'verified'});
delta = {};
await batchTick();
assert.equal(checks, 4);
assert.equal(badge.textContent, 'Save edits before checking source');
integrity = () => ({status:'differences', hunks:[{}]});
save({text:'New draft'});
await editing; await tick();
assert.equal(badge.textContent, '1 word difference');
''')

    def test_batch_integrity_keeps_an_explicit_refresh_and_cancel_during_slow_reads(self):
        self.run_js(BATCH_INTEGRITY_SETUP + r'''
await batchTick();
const getStatus = context.API.get;
let release;
context.API.get = async (url, options) => {
    if (url.startsWith('/api/chunks/status') && !release) {
        await new Promise(resolve => { release = resolve; });
    }
    return getStatus(url, options);
};
const reading = batchTick();
await tick();
const explicit = context.ensureChunkRefresh();
integrity = () => ({status:'verified'});
release();
await Promise.all([reading, explicit]);
assert.deepEqual([rowReads, checks], [3, 2]);
assert.equal(badge.textContent, 'Saved text matches source');
let finish;
audio.eta.progress = '2/2';
integrity = () => new Promise(resolve => { finish = resolve; });
await batchTick();
context.cancelTask = async (url, options) => options.onSuccess({status:'cancelling'});
integrity = () => ({status:'differences', hunks:[{}]});
await context.cancelRender();
await tick();
assert.equal(context.isRenderingAll, false);
assert.equal(checks, 4);
finish({status:'verified'});
await tick();
assert.equal(badge.textContent, '1 word difference');
''')

    def test_batch_generation_polls_refresh_the_inspector_on_completion(self):
        self.run_js(POLL_SETUP + r'''
run(core.slice(core.indexOf('async function _runBatchRender('), core.indexOf("document.getElementById('btn-merge').addEventListener")));
for (const id of ['btn-batch-fast','btn-regen-all','btn-cancel-render']) { el(id); }
let fetchState, running = true;
context.ensureEditorRenderSnapshot = async () => context.cachedChunks;
context._startPolling = (name, fetch) => { assert.equal(name, 'render_batch'); fetchState = fetch; };
context.API.post = async () => ({total_chunks:1, workers:1});
const getStatus = context.API.get;
context.API.get = async url => url === '/api/status/audio' ? {running} : getStatus(url);
await context.renderBatchFast(false);
const before = display();
await fetchState(); await tick();
assert.deepEqual(display(), before);
let finish;
const slow = new Promise(resolve => { finish = resolve; });
review = () => slow.then(savedFacts);
delta = {revision:'d'.repeat(64), changed_ids:[0], chunks:[{...line, status:'done', audio_path:'new.wav'}]};
running = false;
await fetchState();
assert.match(get('line-quality').textContent, /unavailable or stale/);
finish(); await tick();
assert.match(get('quality-binding').textContent, /^Saved snapshot/);
assert.match(get('line-quality').textContent, /Nonempty audio file present/);
context.API.get = async () => { throw Error('batch status failed'); };
await assert.rejects(fetchState(), /batch status failed/);
assert.match(get('quality-binding').textContent, /^Stale/);
assert.equal(badge.textContent, 'Source check pending');
''')

    def test_running_batch_does_not_flash_the_review_as_rows_finish(self):
        self.run_js(POLL_SETUP + r'''
run(core.slice(core.indexOf('async function _runBatchRender('), core.indexOf("document.getElementById('btn-merge').addEventListener")));
for (const id of ['btn-batch-fast','btn-regen-all','btn-cancel-render']) { el(id); }
let fetchState, running = true;
context.ensureEditorRenderSnapshot = async () => context.cachedChunks;
context._startPolling = (name, fetch) => { fetchState = fetch; };
context.API.post = async () => ({total_chunks:2, workers:1});
const getStatus = context.API.get;
context.API.get = async url => url === '/api/status/audio' ? {running} : getStatus(url);
await context.renderBatchFast(false);
const shown = [];
for (const [index, revision] of ['c', 'd', 'e'].entries()) {
    delta = {revision:revision.repeat(64), changed_ids:[1], chunks:[{...saved, status:'done', audio_path:index + '.wav'}]};
    review = () => ({...savedFacts(), revision:revision.repeat(64)});
    await fetchState();
    shown.push(display());
    await tick();
    shown.push(display());
}
for (const state of shown) { assert.deepEqual(state, shown[0], 'the review text must hold still while rows finish'); }
running = false;
await fetchState(); await tick();
assert.match(get('quality-binding').textContent, /^Saved snapshot/);
''')

    def test_dismissal_confirms_the_displayed_warnings_and_refreshes_review(self):
        self.run_js(r'''
const snapshot = facts(), list = document.getElementById('editor-quality-list');
for (const row of snapshot.rows) { row.issues = []; row.speech = 'no_content_candidate'; }
snapshot.pronunciation_rule_losses = [{uid:'old-a', line:1, reason:'no_unique_match'}];
snapshot.pronunciation_losses_revision = 'f'.repeat(64);
context.API.get = async () => snapshot;
const posts = [];
context.API.post = async (url, body) => {
    posts.push([url, body.expected_book_token, body.expected_revision]);
    snapshot.pronunciation_rule_losses = [];
    return {dismissed:true};
};
await context.refreshEditorReview();
const button = list.querySelector('button');
assert(button && button.textContent.includes('Dismiss'));
context.showConfirm = async () => false;
button.fire('click'); await tick();
assert.strictEqual(posts.length, 0);
context.showConfirm = async () => true;
button.fire('click'); await tick();
assert.deepStrictEqual(posts, [['/api/chunks/quality/dismiss-pronunciation-losses', snapshot.book_token, 'f'.repeat(64)]]);
assert.strictEqual(toasts.length, 0);
assert(list.textContent.includes('No saved findings'));
''')

    def test_pronunciation_revision_change_updates_dismiss_button_without_changing_losses(self):
        self.run_js(r'''
const snapshot = facts(), list = document.getElementById('editor-quality-list');
for (const row of snapshot.rows) { row.issues = []; row.speech = 'no_content_candidate'; }
snapshot.pronunciation_rule_losses = [{uid:'old-a', line:1, reason:'no_unique_match'}];
snapshot.pronunciation_losses_revision = '1'.repeat(64);
context.API.get = async () => snapshot;
const posts = [];
context.API.post = async (url, body) => {
    posts.push([url, body.expected_book_token, body.expected_revision]);
    snapshot.pronunciation_rule_losses = [];
    return {dismissed:true};
};
await context.refreshEditorReview();
snapshot.pronunciation_losses_revision = '2'.repeat(64);
await context.refreshEditorReview();
context.showConfirm = async () => true;
list.querySelector('button').fire('click'); await tick();
assert.deepStrictEqual(posts, [['/api/chunks/quality/dismiss-pronunciation-losses', snapshot.book_token, '2'.repeat(64)]]);
''')

    def test_refused_pronunciation_dismissal_explains_why_and_refreshes(self):
        for reply in ('{dismissed:false}', '{}', 'null'):
            with self.subTest(reply=reply):
                self.run_js(r'''
const snapshot = facts(), list = document.getElementById('editor-quality-list');
for (const row of snapshot.rows) { row.issues = []; row.speech = 'no_content_candidate'; }
snapshot.pronunciation_rule_losses = [{uid:'old-a', line:1, reason:'no_unique_match'}];
snapshot.pronunciation_losses_revision = '3'.repeat(64);
let gets = 0;
context.API.get = async () => { gets++; return snapshot; };
context.API.post = async () => {
    snapshot.pronunciation_losses_revision = '4'.repeat(64);
    return ''' + reply + r''';
};
await context.refreshEditorReview();
const beforeGets = gets;
context.showConfirm = async () => true;
list.querySelector('button').fire('click'); await tick();
assert.strictEqual(gets, beforeGets + 1);
assert.strictEqual(errors.length, 0);
assert.strictEqual(toasts.length, 1);
assert.strictEqual(toasts[0][1], 'warning');
assert(toasts[0][0].includes('changed'));
assert(toasts[0][0].includes('cleared'));
assert(toasts[0][0].includes('unavailable'));
assert(toasts[0][0].includes('no longer active'));
assert(toasts[0][0].includes('Refresh Editor'));
assert(!toasts[0][0].includes('refreshed warnings'));
''')

    def test_refused_pronunciation_dismissal_handles_stale_cleared_and_unavailable_refreshes(self):
        for case in ('book-changed-409', 'script-republished', 'cleared', 'unavailable'):
            with self.subTest(case=case):
                self.run_js(r'''
const testCase = ''' + repr(case) + r''';
const snapshot = facts(), list = document.getElementById('editor-quality-list');
const status = document.getElementById('editor-quality-status');
for (const row of snapshot.rows) { row.issues = []; row.speech = 'no_content_candidate'; }
snapshot.pronunciation_rule_losses = [{uid:'old-a', line:1, reason:'no_unique_match'}];
snapshot.pronunciation_losses_revision = '3'.repeat(64);
let refused = false, gets = 0;
context.API.get = async () => {
    gets++;
    if (!refused) { return snapshot; }
    if (testCase === 'book-changed-409') {
        throw Object.assign(new Error('Book changed'), {status: 409});
    }
    if (testCase === 'script-republished') {
        return {...snapshot, revision: '9'.repeat(64)};
    }
    if (testCase === 'cleared') {
        return {...snapshot, pronunciation_rule_losses: [], pronunciation_losses_revision: null};
    }
    return {...snapshot, pronunciation_rule_losses: [{reason: 'unavailable'}], pronunciation_losses_revision: null};
};
context.API.post = async () => { refused = true; return {dismissed:false}; };
await context.refreshEditorReview();
const beforeGets = gets;
context.showConfirm = async () => true;
list.querySelector('button').fire('click'); await tick();
assert.strictEqual(gets, beforeGets + 1);
assert.strictEqual(toasts.length, 1);
assert.strictEqual(toasts[0][1], 'warning');
assert(toasts[0][0].includes('changed') && toasts[0][0].includes('cleared') && toasts[0][0].includes('unavailable') && toasts[0][0].includes('no longer active'));
assert(!toasts[0][0].includes('refreshed warnings'));
if (testCase === 'book-changed-409' || testCase === 'script-republished') {
    assert(status.textContent.includes('unavailable or out of date'));
    assert(list.querySelector('button').disabled);
} else if (testCase === 'cleared') {
    assert.strictEqual(list.querySelectorAll('button').length, 0);
    assert(list.textContent.includes('No saved findings'));
} else {
    assert.strictEqual(list.querySelectorAll('button').length, 0);
    assert.strictEqual(list.children.length, 1);
    assert(list.children[0].textContent.includes('unavailable'));
}
''')

    def test_refused_pronunciation_dismissal_drops_toast_after_in_flight_book_switch(self):
        self.run_js(r'''
const snapshot = facts(), list = document.getElementById('editor-quality-list');
for (const row of snapshot.rows) { row.issues = []; row.speech = 'no_content_candidate'; }
snapshot.pronunciation_rule_losses = [{uid:'old-a', line:1, reason:'no_unique_match'}];
snapshot.pronunciation_losses_revision = '3'.repeat(64);
let gets = 0, release;
context.API.get = async () => {
    gets++;
    return context.chunkSnapshotBookToken === snapshot.book_token
        ? snapshot
        : {...facts(), rows: facts().rows.map(row => ({...row, issues: [], speech: 'no_content_candidate'}))};
};
context.API.post = async () => new Promise(resolve => { release = resolve; });
await context.refreshEditorReview();
context.showConfirm = async () => true;
list.querySelector('button').fire('click'); await tick();
context.chunkSnapshotBookToken = 'e'.repeat(64);
await context.refreshEditorReview();
const getsAfterSwitch = gets;
release({dismissed: false}); await tick();
assert.strictEqual(toasts.length, 0);
assert.strictEqual(gets, getsAfterSwitch);
''')

    def test_review_action_error_toast_checks_in_flight_book_token(self):
        self.run_js(r'''
const list = document.getElementById('editor-quality-list');
const makeSnapshot = () => {
    const snapshot = facts();
    for (const row of snapshot.rows) { row.issues = []; row.speech = 'no_content_candidate'; }
    snapshot.pronunciation_rule_losses = [{uid:'old-a', line:1, reason:'no_unique_match'}];
    snapshot.pronunciation_losses_revision = '5'.repeat(64);
    return snapshot;
};
let gets = 0, rejectPost;
context.API.get = async () => { gets++; return makeSnapshot(); };
context.API.post = async () => new Promise((_resolve, reject) => { rejectPost = reject; });
context.showConfirm = async () => true;
await context.refreshEditorReview();
const beforeSameBookGets = gets;
const failure = Object.assign(new Error('synthetic failure'), {status: 500});
list.querySelector('button').fire('click'); await tick();
rejectPost(failure); await tick();
assert.strictEqual(errors.length, 1);
assert.strictEqual(errors[0].length, 4);
assert.strictEqual(errors[0][0], 'Could not dismiss the pronunciation warnings.');
assert.strictEqual(errors[0][1], failure);
assert.strictEqual(errors[0][2], 'Review snapshot changed or edits are pending. Save or discard edits, then refresh review.');
assert.strictEqual(errors[0][3], 'warning');
assert.strictEqual(gets, beforeSameBookGets + 1);
errors.length = 0;
list.querySelector('button').fire('click'); await tick();
context.chunkSnapshotBookToken = 'e'.repeat(64);
await context.refreshEditorReview();
const getsAfterSwitch = gets;
rejectPost(Object.assign(new Error('synthetic failure'), {status: 500})); await tick();
assert.strictEqual(errors.length, 0);
assert.strictEqual(gets, getsAfterSwitch);
''')

    def test_review_action_suppresses_toasts_and_refresh_during_book_switch_before_load_chunks(self):
        self.run_js(r'''
const list = document.getElementById('editor-quality-list');
const makeSnapshot = (rev) => {
    const snapshot = facts();
    for (const row of snapshot.rows) { row.issues = []; row.speech = 'no_content_candidate'; }
    snapshot.pronunciation_rule_losses = [{uid:'old-a', line:1, reason:'no_unique_match'}];
    snapshot.pronunciation_losses_revision = rev;
    return snapshot;
};
let gets = 0, resolvePost, rejectPost;
context.API.get = async () => { gets++; return makeSnapshot('6'.repeat(64)); };
context.showConfirm = async () => true;

// 1. Refused dismissal arrives after applyCurrentBookFilename changed currentBookFilename,
//    BEFORE loadChunks() has updated chunkSnapshotBookToken or chunkSnapshotBook.
await context.refreshEditorReview();
context.API.post = async () => new Promise(resolve => { resolvePost = resolve; });
list.querySelector('button').fire('click'); await tick();
const getsBeforeSwitch = gets;
context.currentBookFilename = 'Book B';
resolvePost({dismissed: false}); await tick();
assert.strictEqual(toasts.length, 0, 'stale refusal toast must not show on Book B');
assert.strictEqual(errors.length, 0);
assert.strictEqual(gets, getsBeforeSwitch, 'stale finally must not refresh review on Book B');

// 2. Rejected action (catch) arrives in the same window before loadChunks() updates token.
context.currentBookFilename = 'Book A';
await context.refreshEditorReview();
context.API.post = async () => new Promise((_resolve, reject) => { rejectPost = reject; });
list.querySelector('button').fire('click'); await tick();
const getsBeforeReject = gets;
context.currentBookFilename = 'Book B';
rejectPost(Object.assign(new Error('previous book failure'), {status: 500})); await tick();
assert.strictEqual(errors.length, 0, 'stale error toast must not show on Book B');
assert.strictEqual(toasts.length, 0);
assert.strictEqual(gets, getsBeforeReject, 'stale finally must not refresh review after catch on Book B');

// 3. Successful action arrives in the same window: finally skips refresh on Book B.
context.currentBookFilename = 'Book A';
await context.refreshEditorReview();
context.API.post = async () => new Promise(resolve => { resolvePost = resolve; });
list.querySelector('button').fire('click'); await tick();
const getsBeforeSuccess = gets;
context.currentBookFilename = 'Book B';
resolvePost({dismissed: true}); await tick();
assert.strictEqual(toasts.length, 0);
assert.strictEqual(errors.length, 0);
assert.strictEqual(gets, getsBeforeSuccess, 'stale finally must not refresh review after success on Book B');

// 4. editorReviewData book_token diverges while chunkSnapshotBookToken still matches.
context.currentBookFilename = 'Book A';
await context.refreshEditorReview();
context.API.post = async () => new Promise(resolve => { resolvePost = resolve; });
list.querySelector('button').fire('click'); await tick();
const getsBeforeDataDiverge = gets;
vm.runInContext('editorReviewData = {...editorReviewData, book_token: "c".repeat(64)};', context);
resolvePost({dismissed: false}); await tick();
assert.strictEqual(toasts.length, 0, 'stale refusal toast must not show when editorReviewData belongs to another book');
assert.strictEqual(gets, getsBeforeDataDiverge);

// 4b. chunkSnapshotBookToken diverges while editorReviewData.book_token and currentBookFilename still match.
context.currentBookFilename = 'Book A';
await context.refreshEditorReview();
context.API.post = async () => new Promise(resolve => { resolvePost = resolve; });
list.querySelector('button').fire('click'); await tick();
const getsBeforeTokenDiverge = gets;
const savedToken = context.chunkSnapshotBookToken;
context.chunkSnapshotBookToken = 'd'.repeat(64);
resolvePost({dismissed: false}); await tick();
assert.strictEqual(toasts.length, 0, 'stale refusal toast must not show when chunkSnapshotBookToken diverges');
assert.strictEqual(gets, getsBeforeTokenDiverge);
context.chunkSnapshotBookToken = savedToken;

// 5. Same-book action (no switch) still shows refusal toast and refreshes review normally.
context.currentBookFilename = 'Book A';
await context.refreshEditorReview();
context.API.post = async () => ({dismissed: false});
const getsBeforeInBook = gets;
list.querySelector('button').fire('click'); await tick();
assert.strictEqual(toasts.length, 1, 'same-book refusal must still toast');
assert.strictEqual(gets, getsBeforeInBook + 1, 'same-book action must still refresh review');
''')

    def test_damaged_pronunciation_report_without_revision_has_no_dismiss_button(self):
        self.run_js(r'''
const snapshot = facts(), list = document.getElementById('editor-quality-list');
for (const row of snapshot.rows) { row.issues = []; row.speech = 'no_content_candidate'; }
snapshot.pronunciation_rule_losses = [{reason:'unavailable'}];
snapshot.pronunciation_losses_revision = null;
context.API.get = async () => snapshot;
await context.refreshEditorReview();
assert.strictEqual(list.querySelectorAll('button').length, 0);
assert.strictEqual(list.children.length, 1);
assert(list.children[0].textContent.includes('unavailable'));
''')

    def test_damaged_pronunciation_report_with_revision_can_be_dismissed_and_refuses_stale(self):
        self.run_js(r'''
const snapshot = facts(), list = document.getElementById('editor-quality-list');
for (const row of snapshot.rows) { row.issues = []; row.speech = 'no_content_candidate'; }
snapshot.pronunciation_rule_losses = [{reason:'unavailable'}];
snapshot.pronunciation_losses_revision = '1'.repeat(64);
let gets = 0;
const posts = [];
context.API.get = async () => { gets++; return snapshot; };
context.showConfirm = async () => true;
await context.refreshEditorReview();
assert.strictEqual(list.children.length, 2);
assert(list.children[0].textContent.includes('unavailable'));
assert(list.querySelector('button').textContent.includes('Dismiss'));

snapshot.pronunciation_losses_revision = '2'.repeat(64);
await context.refreshEditorReview();
context.API.post = async (url, body) => {
    posts.push([url, body.expected_book_token, body.expected_revision]);
    return {dismissed: false};
};
const beforeRefusedGets = gets;
list.querySelector('button').fire('click'); await tick();
assert.deepStrictEqual(posts, [['/api/chunks/quality/dismiss-pronunciation-losses', snapshot.book_token, '2'.repeat(64)]]);
assert.strictEqual(gets, beforeRefusedGets + 1);
assert.strictEqual(toasts.length, 1);
assert.strictEqual(toasts[0][1], 'warning');
assert(toasts[0][0].includes('unavailable'));

toasts.length = 0;
posts.length = 0;
context.API.post = async (url, body) => {
    posts.push([url, body.expected_book_token, body.expected_revision]);
    snapshot.pronunciation_rule_losses = [];
    snapshot.pronunciation_losses_revision = null;
    return {dismissed: true};
};
list.querySelector('button').fire('click'); await tick();
assert.deepStrictEqual(posts, [['/api/chunks/quality/dismiss-pronunciation-losses', snapshot.book_token, '2'.repeat(64)]]);
assert.strictEqual(toasts.length, 0);
assert.strictEqual(list.querySelectorAll('button').length, 0);
assert(list.textContent.includes('No saved findings'));
''')

    def test_dismissal_busy_task_error_uses_busy_recovery_guidance(self):
        for key in ('error.task.already_running', 'error.task.gpu_busy', 'error.other', 'error.task.gpu_busy.extra'):
            with self.subTest(key=key):
                self.run_js(r'''
const messageKey = ''' + repr(key) + r''';
const snapshot = facts(), list = document.getElementById('editor-quality-list');
for (const row of snapshot.rows) { row.issues = []; row.speech = 'no_content_candidate'; }
snapshot.pronunciation_rule_losses = [{reason:'unavailable'}];
snapshot.pronunciation_losses_revision = '7'.repeat(64);
let gets = 0;
context.API.get = async () => { gets++; return snapshot; };
context.showConfirm = async () => true;
const failure = Object.assign(new Error('Task busy'), {status: 400, messageKey});
context.API.post = async () => { throw failure; };
await context.refreshEditorReview();
const beforeGets = gets;
list.querySelector('button').fire('click'); await tick();
assert.strictEqual(gets, beforeGets + 1);
assert.strictEqual(errors.length, 1);
assert.strictEqual(errors[0][0], 'Could not dismiss the pronunciation warnings.');
assert.strictEqual(errors[0][1], failure);
assert.strictEqual(errors[0][3], 'warning');
const expected = (messageKey === 'error.task.already_running' || messageKey === 'error.task.gpu_busy')
    ? 'Wait for the running task to finish, then try again.'
    : 'Review snapshot changed or edits are pending. Save or discard edits, then refresh review.';
assert.strictEqual(errors[0][2], expected);
''')

    def test_pending_clear_does_not_block_the_same_uid_for_another_speaker_or_book(self):
        self.run_js(r'''
const list = document.getElementById('editor-quality-list');
const points = ['Ada', 'Ben'].map(speaker => ({speaker, from_uid:'gone', from_index:1, clip:'quiet'}));
context.API.get = async () => ({...facts(), delivery_clip_missing:points, delivery_clip_orphans:{Ada:1,Ben:1},
    delivery_book_token:'c'.repeat(64), delivery_chunks_revision:'d'.repeat(64)});
const buttons = () => list.querySelectorAll('button');
context.showConfirm = async () => true;
let release;
context.API.post = async () => new Promise(resolve => { release = resolve; });
await context.refreshEditorReview();
assert(buttons()[0].textContent.includes('Ada'));
buttons()[0].fire('click'); await tick();
context.renderEditorQualityInbox();
assert(buttons()[0].disabled);
assert(!buttons()[1].disabled);
context.chunkSnapshotBookToken = 'e'.repeat(64);
await context.refreshEditorReview();
assert(!buttons()[0].disabled);
release(); await tick();
''')

    def test_unavailable_and_unknown_pronunciation_warnings_open_review_safely(self):
        self.run_js(r'''
const snapshot = facts(), list = document.getElementById('editor-quality-list');
for (const row of snapshot.rows) { row.issues = []; row.speech = 'no_content_candidate'; }
const details = el('editor-review-details', 'details');
context.API.get = async () => snapshot;
for (const reason of ['unavailable', 'unknown', '__proto__', 'constructor']) {
    details.open = false;
    snapshot.pronunciation_rule_losses = [{reason}, {reason:'no_prior_binding', line:2, uid:'old-b'}];
    await context.refreshEditorReview();
    assert.strictEqual(details.open, true);
    assert.strictEqual(list.children.length, 2);
    assert(list.children[0].textContent.includes('unavailable'));
    assert(list.children[1].textContent.includes('old-b') && list.children[1].textContent.includes('2'));
    assert(list.children[1].textContent.includes('previous script'));
}
''')

    def test_orphans_alone_open_the_editor_review_and_clear_on_refresh(self):
        self.run_js(r'''
const snapshot = facts();
for (const row of snapshot.rows) { row.issues = []; row.speech = 'no_content_candidate'; }
snapshot.delivery_clip_orphans = {Ada: 2, Bo: 1};
context.API.get = async () => snapshot;
const panel = document.getElementById('editor-quality-panel');
Object.defineProperty(panel, 'dataset', {value: {}});
const details = el('editor-review-details', 'details');
details.open = false;
const status = document.getElementById('editor-quality-status');
await context.refreshEditorReview();
assert.strictEqual(panel.dataset.empty, 'false');
assert.strictEqual(details.open, true);
assert(status.textContent.includes('Ada: 2'));
assert(status.textContent.includes('Bo: 1'));
snapshot.delivery_clip_orphans = {};
await context.refreshEditorReview();
assert.strictEqual(panel.dataset.empty, 'true');
assert(!status.textContent.includes('Ada: 2'));
''')

    def test_missing_clip_guards_and_pending_clear_survive_redraw(self):
        self.run_js(r'''
const snapshot = facts(), list = document.getElementById('editor-quality-list');
for (const row of snapshot.rows) { row.issues = []; row.speech = 'no_content_candidate'; }
snapshot.delivery_clip_orphans = {Ada: 1};
const point = {speaker:'Ada', from_uid:'gone', from_index:2, clip:'quiet'};
snapshot.delivery_clip_missing = [point];
context.API.get = async () => snapshot;
const buttons = () => list.querySelectorAll('button');
for (const invalid of [{delivery_book_token:null}, {delivery_chunks_revision:null},
        {delivery_clip_missing:[{...point, from_index:1.5}]}]) {
    context.API.get = async () => ({...snapshot, delivery_book_token:'c'.repeat(64),
        delivery_chunks_revision:'d'.repeat(64), ...invalid});
    await context.refreshEditorReview();
    assert.strictEqual(buttons().length, 0);
    assert(list.children.some(item => item.textContent.includes('Cannot clear')));
}
snapshot.delivery_book_token = 'c'.repeat(64);
snapshot.delivery_chunks_revision = 'd'.repeat(64);
context.API.get = async () => snapshot;
await context.refreshEditorReview();
assert(!list.textContent.includes('No saved findings'));
let questions = 0, posts = 0, release;
context.showConfirm = async () => { questions++; return true; };
context.API.post = async () => { posts++; await new Promise(resolve => { release = resolve; }); };
context.isEditorEditPending = () => true;
buttons()[0].fire('click'); await tick();
assert.strictEqual(questions, 0);
context.isEditorEditPending = () => false;
buttons()[0].fire('click'); await tick();
assert.strictEqual(posts, 1);
assert(buttons()[0].disabled);
context.renderEditorQualityInbox();
assert(buttons()[0].disabled);
buttons()[0].fire('click'); await tick();
assert.strictEqual(posts, 1);
release(); await tick();
assert(!buttons()[0].disabled);
''')

    def test_publication_warnings_open_review_and_clear_on_refresh(self):
        self.run_js(r'''
const snapshot = facts(), list = document.getElementById('editor-quality-list');
for (const row of snapshot.rows) { row.issues = []; row.speech = 'no_content_candidate'; }
const details = el('editor-review-details', 'details');
details.open = false;
snapshot.pronunciation_rule_losses = [
    {uid:'old-a', line:3, reason:'no_unique_match'},
    {uid:'old-b', line:7, reason:'verification_failed'}
];
context.API.get = async () => snapshot;
await context.refreshEditorReview();
assert.strictEqual(details.open, true);
assert.strictEqual(list.children.length, 2);
assert(list.children[0].textContent.includes('old-a') && list.children[0].textContent.includes('3'));
assert(list.children[0].textContent.includes('unique match'));
assert(list.children[1].textContent.includes('old-b') && list.children[1].textContent.includes('verified'));
assert.strictEqual(list.querySelectorAll('button').length, 0);
assert(!list.textContent.includes('No saved findings'));
snapshot.pronunciation_rule_losses = [];
await context.refreshEditorReview();
assert.strictEqual(list.children.length, 0);
assert(list.textContent.includes('No saved findings'));
''')

    def test_missing_delivery_controls_confirm_and_clear_only_the_selected_uid(self):
        self.run_js(r'''
const snapshot = facts(), writes = [], questions = [];
for (const row of snapshot.rows) { row.issues = []; row.speech = 'no_content_candidate'; }
snapshot.delivery_clip_orphans = {'A & B': 2};
snapshot.delivery_clip_missing = [
    {speaker:'A & B', from_uid:'gone', from_index:1, clip:'whisper'},
    {speaker:'A & B', from_uid:null, from_index:5, clip:'shout'}
];
snapshot.delivery_book_token = 'c'.repeat(64);
snapshot.delivery_chunks_revision = 'd'.repeat(64);
context.API.get = async () => snapshot;
context.API.post = async (url, data) => {
    writes.push([url, JSON.parse(JSON.stringify(data))]);
    snapshot.delivery_clip_missing.shift();
    snapshot.delivery_clip_orphans = {'A & B': 1};
};
const list = document.getElementById('editor-quality-list');
await context.refreshEditorReview();
const buttons = () => list.querySelectorAll('button');
assert.strictEqual(buttons().length, 1);
assert(buttons()[0].textContent.includes('gone') && buttons()[0].textContent.includes('whisper'));
assert(list.children.some(item => item.textContent.includes('shout')));
context.showConfirm = async message => { questions.push(message); return false; };
buttons()[0].fire('click'); await tick();
assert(questions[0].includes('gone') && questions[0].includes('A & B'));
assert.strictEqual(writes.length, 0);
context.showConfirm = async () => { context.isEditorEditPending = () => true; return true; };
buttons()[0].fire('click'); await tick();
assert.strictEqual(writes.length, 0);
context.isEditorEditPending = () => false;
context.showConfirm = async () => true;
buttons()[0].fire('click'); await tick();
assert.deepStrictEqual(writes, [['/api/voices/A%20%26%20B/delivery_lines', {
    book_token:snapshot.delivery_book_token, expected_chunks_revision:snapshot.delivery_chunks_revision,
    lines:[{from_index:1, from_uid:'gone', clip:null}]
}]]);
assert.strictEqual(buttons().length, 0);
assert(list.children.some(item => item.textContent.includes('shout')));
''')

    def test_editor_reloads_when_a_voice_write_finishes_after_navigation(self):
        self.run_js(r'''
let reloads = 0, release;
const token = 'b'.repeat(64), revision = 'c'.repeat(64);
context.currentTabName = 'voices';
context.loadChunks = async () => { reloads++; };
context.setTimeout = setTimeout;
context.clearTimeout = clearTimeout;
run(core.slice(core.indexOf('function createSerializedSaveQueue('), core.indexOf('// --- API Helpers ---')));
run(core.slice(core.indexOf('let _voiceCardsRevision ='), core.indexOf('window.applyStableVoiceSeeds =')));
run(core.slice(core.indexOf('let _voiceStatusClearTimer ='), core.indexOf('// Auto-save on any change inside the voices list')));
run('_voiceSaveSnapshot = {book_token: "' + token + '", revision: "' + revision + '"}');
context.API.post = async () => {
    await new Promise(resolve => { release = resolve; });
    return {book_token: token, revision: 'd'.repeat(64)};
};
run('voiceSaveQueue.enqueue({book_token: _voiceSaveSnapshot.book_token, voices: {Ana: {type: "clone"}}})');
const saving = context.flushVoiceSaves();
await tick(); assert.equal(reloads, 0);
context.currentTabName = 'editor';
release(); await saving;
assert.equal(reloads, 1);
context.currentTabName = 'voices';
context.window.refreshEditorForVoiceChange();
assert.equal(reloads, 1);
''')

    def test_clone_note_follows_selected_row_and_confirmed_speaker_without_replacing_delivery(self):
        self.run_js(r'''
const row = rows.get('u0'), controls = fields.get('u0');
const note = row.appendChild(new Element('small', {class:'chunk-delivery-note', id:'chunk-delivery-note-0'}));
note.hasChildNodes = () => !!note.textContent;
Object.defineProperty(note, 'innerHTML', {set(value) { this.textContent = value.replace(/<[^>]+>/g, ''); }});
const start = core.indexOf('function updateChunkRow(');
run(core.slice(start,core.indexOf('function ensureChunkRefresh(', start)));
context.applyRowDriftFilter = () => {};
const selected = context.cachedChunks[0];
selected.clone_ignores_delivery = true;
context.updateChunkRow(selected);
assert(context.selectEditorReviewLineById(0, false));
const marker = document.getElementById('editor-line-clone-delivery');
assert(!marker.hidden);
controls.instruct.value = 'New delivery <kept>';
controls.instruct.fire('input');
assert.equal(document.getElementById('editor-line-instruct').textContent, 'New delivery <kept>');
assert(!controls.instruct.disabled);
assert(context.selectEditorReviewLineById(1, false));
assert(marker.hidden);
assert(context.selectEditorReviewLineById(0, false));
assert(!marker.hidden);

context.URLSearchParams = URLSearchParams;
context.chunkRefreshPromise = null;
context.invalidateEditorIntegrity = () => {};
context.refreshEditorIntegrity = async () => {};
run(core.slice(core.indexOf('const pendingChunkEdits ='),core.indexOf('async function flushChunkEdits()')));
let release;
context.API.post = async (url, data) => {
    await new Promise(resolve => { release = resolve; });
    assert.deepEqual(Object.keys(data), ['speaker']);
    return data.speaker === 'Alias' ? {...data, clone_ignores_delivery: true} : {...data};
};
for (const speaker of ['Design', 'Alias']) {
    controls.speaker.value = speaker;
    const save = context.applyChunkEdits(0, {speaker});
    context.renderEditorLineInspector();
    assert(marker.hidden, 'the old speaker cannot supply a note for a pending change');
    release();
    await save;
    context.renderEditorLineInspector();
    assert.equal(marker.hidden, speaker !== 'Alias');
    assert.equal(controls.instruct.value, 'New delivery <kept>');
    assert.equal(context.cachedChunks[0].instruct, 'softly');
}
let rereads = 0;
context.currentTabName = 'editor';
context.loadChunks = async () => { rereads++; };
for (const [speaker, authoritative] of [['Alias', false], ['Design', true]]) {
    controls.speaker.value = speaker;
    const save = context.applyChunkEdits(0, {speaker});
    // An actual snapshot replaces the cache while the successful ACK is held.
    context.cachedChunks = context.cachedChunks.map(chunk => chunk.id === 0
        ? {...chunk, speaker, clone_ignores_delivery: authoritative} : chunk);
    context.updateChunkRow(context.cachedChunks[0]);
    release();
    await save;
    context.renderEditorLineInspector();
    assert.equal(marker.hidden, !authoritative);
    assert.equal(context.cachedChunks[0].clone_ignores_delivery, authoritative);
    assert.equal(controls.instruct.value, 'New delivery <kept>');
}
assert.equal(rereads, 2, 'an idle Editor rechecks the voice after an overlapping refresh');
''')

    def test_phone_review_stays_compact_only_when_no_actionable_findings(self):
        self.run_js(r'''
const details=el('editor-review-details','details');details.open=false;
context.API.get=async()=>({book_token:context.chunkSnapshotBookToken,revision:context.chunkSnapshotRevision,rows:context.cachedChunks.map(chunk=>({id:chunk.id,uid:chunk.uid,issues:[],audio:'not_rendered',drift:'not_rendered'}))});
await context.refreshEditorReview();assert.equal(details.open,false);
context.API.get=async()=>facts();await context.refreshEditorReview();assert.equal(details.open,true);
details.open=false;context.markEditorReviewStale();assert.equal(details.open,true);
''')

    def test_outlier_input_error_keeps_unrelated_findings_visible(self):
        self.run_js(r'''
const savedFacts=facts;context.API.get=async()=>({...savedFacts(),outlier_error:'Cannot read voice_config.json; restore or repair it before checking.'});
await context.refreshEditorReview();assert(document.getElementById('editor-quality-status').textContent.includes('restore or repair'));
assert(document.getElementById('editor-quality-list').children.length>0);assert(document.getElementById('editor-quality-status').textContent.includes('voice drift'));
''')

    def test_outlier_reload_restores_cancel_and_refreshes_once_on_matching_book(self):
        self.run_js(r'''
el('btn-outlier-check','button');el('btn-outlier-cancel','button');el('editor-outlier-status');
let poll,loads=0;const posts=[];context._startPolling=(key,fetch,options)=>{poll=options;};context.loadChunks=async()=>{loads++;};context.API.post=async(url,payload)=>{posts.push({url,payload});};
const book=context.chunkSnapshotBookToken;context.attachEditorOutlierCheck({book_token:book,running:true});
assert(document.getElementById('btn-outlier-check').disabled);assert(!document.getElementById('btn-outlier-cancel').disabled);
await context.cancelOutlierCheck();assert.equal(posts[0].payload.expected_book_token,book);
poll.onTick({book_token:book,progress:{done:3,total:8}});assert(document.getElementById('editor-outlier-status').textContent.includes('3 / 8'));
await poll.onDone({book_token:book,running:false,logs:['Done, no certification.']});assert.equal(loads,1);assert(document.getElementById('btn-outlier-cancel').disabled);
context.attachEditorOutlierCheck({book_token:book,running:true});context.chunkSnapshotBookToken='c'.repeat(64);await poll.onDone({book_token:book,running:false,logs:['old book']});assert.equal(loads,1);
''')

    def test_outlier_start_explains_pending_edit_and_missing_book_refusals(self):
        self.run_js(r'''
el('btn-outlier-check','button');el('btn-outlier-cancel','button');el('editor-outlier-status');let posts=0;context.API.post=async()=>{posts++;};context.isEditorEditPending=()=>true;
await context.runOutlierCheck();assert.equal(posts,0);assert(document.getElementById('editor-outlier-status').textContent.includes('pending edits'));
context.isEditorEditPending=()=>false;context.chunkSnapshotBookToken=null;await context.runOutlierCheck();assert.equal(posts,0);assert(document.getElementById('editor-outlier-status').textContent.includes('Load the selected book'));
''')

    def test_outlier_findings_details_and_book_bound_start_cancel(self):
        self.run_js(r'''
el('btn-outlier-check','button');el('btn-outlier-cancel','button');el('editor-outlier-status');
const savedFacts=facts;context.API.get=async()=>{const data=savedFacts();data.rows[1].issues=['outliers'];data.rows[1].outlier={status:'flagged',metrics:{median_pitch_hz:{value:220,z:4,flagged:true},voiced_ratio:null},labels:{median_pitch_hz:'Approximate pitch'},error:'One metric unavailable'};return data;};
await context.refreshEditorReview();document.getElementById('editor-quality-filter').value='outliers';context.renderEditorQualityInbox();assert.equal(document.getElementById('editor-quality-list').children.length,1);
context.selectEditorReviewLineById(1);assert(document.getElementById('editor-line-outlier').textContent.includes('220.00'));assert(document.getElementById('editor-line-outlier').textContent.includes('unavailable'));assert.equal(generates.length,0);
const posts=[];let poll;context.API.post=async(url,payload)=>{posts.push({url,payload});return {status:'started'};};context._startPolling=(key,fetch,options)=>{poll=options;};context.loadChunks=async()=>{};
await context.runOutlierCheck();assert.equal(posts[0].url,'/api/chunks/outlier_check');assert.equal(posts[0].payload.expected_book_token,context.chunkSnapshotBookToken);assert(document.getElementById('btn-outlier-check').disabled);
await context.runOutlierCheck();assert.equal(posts.length,1);await context.cancelOutlierCheck();assert.equal(posts[1].url,'/api/chunks/outlier_check/cancel');assert.equal(posts[1].payload.expected_book_token,context.chunkSnapshotBookToken);
await poll.onDone({running:false,status:'cancelled',logs:['Cancelled; no results saved.']});assert(!document.getElementById('btn-outlier-check').disabled);assert(document.getElementById('btn-outlier-cancel').disabled);assert.equal(generates.length,0);
''')

    def test_outlier_start_refusal_releases_controls_and_reports_uncertainty(self):
        self.run_js(r'''
el('btn-outlier-check','button');el('btn-outlier-cancel','button');el('editor-outlier-status');context.API.post=async()=>{throw new Error('refused');};await context.runOutlierCheck();assert(!document.getElementById('btn-outlier-check').disabled);assert(document.getElementById('btn-outlier-cancel').disabled);assert.equal(errors.length,1);assert(document.getElementById('editor-outlier-status').textContent.includes('unconfirmed'));
''')

    def test_queue_marks_advanced_snapshot_stale_and_explains_refused_click(self):
        self.run_js(r'''
await context.refreshEditorReview();const list=document.getElementById('editor-quality-list');
const action=list.children[0].querySelectorAll('button')[1];
context.chunkSnapshotRevision='d'.repeat(64);context.renderEditorQualityInbox();
assert(document.getElementById('editor-quality-binding').textContent.includes('Stale'));
assert(list.querySelectorAll('button').every(button=>button.disabled));action.fire('click');
assert(toasts.some(args=>args[0].includes('snapshot changed')));assert.equal(run('editorReviewSelection'),null);
await context.refreshEditorReview();assert(!list.children[0].querySelectorAll('button')[1].disabled);
context.isEditorEditPending=()=>true;context.renderEditorQualityInbox();assert(list.querySelectorAll('button').every(button=>button.disabled));
''')

    def test_all_lines_view_exposes_unrendered_and_no_candidate_without_fabricated_findings(self):
        self.run_js(r'''
context.API.get=async()=>{const data=facts();data.rows.forEach(row=>{row.issues=[];row.speech='no_content_candidate';});return data;};
await context.refreshEditorReview();document.getElementById('editor-quality-filter').value='all_lines';context.renderEditorQualityInbox(true);
assert.equal(document.getElementById('editor-quality-list').children.length,2);
assert(document.getElementById('editor-quality-status').textContent.includes('0 with saved findings'));
assert.equal(generates.length,0);
''')

    def test_review_queue_routes_to_read_only_candidates_and_rejects_old_revision(self):
        self.run_js(r'''
el('editor-take-details');const snapshots=[];context.loadEditorTakeSnapshots=(...args)=>snapshots.push(args);
await context.refreshEditorReview();const list=document.getElementById('editor-quality-list');
const first=list.children[0],action=first.querySelectorAll('button')[1];
assert(first.children[2].textContent.includes('Line UID u0'));assert(first.children[2].textContent.includes('No current speech check'));
action.fire('click');assert.equal(run('editorReviewSelection.uid'),'u0');assert.deepEqual(snapshots,[[false,0]]);
assert.equal(document.getElementById('editor-take-details').open,true);assert.equal(generates.length,0);
fields.get('u0').text.value='Unsaved draft';action.fire('click');assert.equal(snapshots.length,1);
fields.get('u0').text.value=context.cachedChunks[0].text;context.isEditorEditPending=()=>true;
action.fire('click');assert.equal(snapshots.length,1);context.isEditorEditPending=()=>false;
context.chunkSnapshotRevision='c'.repeat(64);await context.refreshEditorReview();
action.fire('click');assert.equal(snapshots.length,1);
list.children[0].querySelectorAll('button')[1].fire('click');assert.equal(snapshots.length,2);
context.currentBookFilename='another';list.children[0].querySelectorAll('button')[1].fire('click');assert.equal(snapshots.length,2);
''')

    def test_queue_missing_evidence_is_not_a_clean_take(self):
        self.run_js(r'''
context.API.get=async()=>{const data=facts();data.rows[1].issues=[];data.rows[1].speech='not_checked';return data;};
await context.refreshEditorReview();document.getElementById('editor-quality-filter').value='speech_not_checked';context.renderEditorQualityInbox(true);
const list=document.getElementById('editor-quality-list');assert.equal(list.children.length,1);
assert(list.children[0].children[1].textContent.includes('No current speech evidence'));
assert.equal(generates.length,0);assert.equal(plays.length,0);
context.markEditorReviewStale();assert(list.querySelectorAll('button').every(button=>button.disabled));
''')

    def test_recorded_input_is_read_only_and_rejects_stale_identity(self):
        self.run_js(r'''
const chunk=context.cachedChunks[1];chunk.audio_revision='take';chunk.recorded_input_state='current';chunk.recorded_pronunciation_state='not_recorded';
chunk.speech_verification={book_token:context.chunkSnapshotBookToken,uid:chunk.uid,audio_revision:'take',input_digest:'inputs',expected_sha256:'exact',audio:{sha256:'audio'},language:'English',input_provenance:'leaf'};
context.API.post=()=>{throw Error('No post allowed');};
await context.refreshEditorReview();context.selectEditorReviewLineById(1);
const status=document.getElementById('editor-line-recorded-status'),binding=document.getElementById('editor-line-recorded-binding');
assert(status.textContent.includes('Exact input recorded'));assert(binding.textContent.includes('inputs'));assert(binding.textContent.includes('engine settings are unavailable'));
context.isEditorEditPending=()=>true;context.renderEditorLineInspector();assert(status.textContent.includes('stale'));assert.equal(binding.textContent,'');
context.isEditorEditPending=()=>false;context.renderEditorLineInspector();assert(binding.textContent.includes('inputs'));
fields.get('u1').text.value='Draft text';context.renderEditorLineInspector();assert(!binding.textContent.includes('Draft text'));assert.equal(chunk.text,'Saved words');
chunk.speech_verification.uid='other';context.renderEditorLineInspector();assert(status.textContent.includes('does not match'));assert.equal(binding.textContent,'');
chunk.speech_verification.uid=chunk.uid;context.chunkSnapshotRevision='new';context.renderEditorLineInspector();assert(status.textContent.includes('stale'));assert.equal(binding.textContent,'');
assert.equal(generates.length,0);assert.equal(plays.length,0);
''')

    def test_recorded_input_missing_invalid_and_changed_settings_remain_explicit(self):
        self.run_js(r'''
await context.refreshEditorReview();context.selectEditorReviewLineById(1);const chunk=context.cachedChunks[1];
const status=document.getElementById('editor-line-recorded-status');
for(const [state,reason,text] of [['not_recorded',null,'No exact input'],['invalid','invalid','malformed'],['stale','inputs_changed','pronunciation rules'],['stale','other_take','another take'],['historical','changed','historical']]){
chunk.recorded_input_state=state;chunk.recorded_input_reason=reason;
if(state==='historical'){chunk.audio_revision='take';chunk.speech_verification_historical={uid:chunk.uid,book_token:context.chunkSnapshotBookToken,audio_revision:'take'};}
context.renderEditorLineInspector();assert(status.textContent.includes(text),status.textContent);}
delete chunk.recorded_input_state;context.renderEditorLineInspector();assert(status.textContent.includes('Reload'));
delete chunk.audio_path;context.renderEditorLineInspector();assert(status.textContent.includes('No selected audio'));
''')

    def test_recorded_occurrence_decisions_explain_once_without_editing_source(self):
        self.run_js(r'''
const chunk=context.cachedChunks[1];chunk.audio_revision='take';chunk.recorded_input_state='not_recorded';chunk.recorded_pronunciation_state='recorded';
chunk.pronunciation_receipt={audio_revision:'take',context:{speaker:'Hero'},text_sha256:'source',prepared_sha256:'prepared',speech_sha256:'speech',decisions:[{id:'<img onerror=bad()>',applied:true,reason:'applied_respelling'},{id:'duplicate',applied:false,reason:'duplicate_rule_id'}]};
const before=JSON.stringify(chunk);await context.refreshEditorReview();context.selectEditorReviewLineById(1);
const details=document.getElementById('editor-line-recorded-pronunciation');assert(details.textContent.includes('applied once'));assert(details.textContent.includes('not applied'));assert(details.textContent.includes('duplicate_rule_id'));assert.equal(details.querySelectorAll('img').length,0);assert.equal(JSON.stringify(chunk),before);
for(const state of ['other_take','changed_text','changed_context','invalid']){chunk.recorded_pronunciation_state=state;context.renderEditorLineInspector();assert(!details.textContent.includes('applied once'));assert(details.textContent.includes('unavailable'));}
assert.equal(document.getElementById('editor-line-text').textContent,'Saved words');
''')

    def test_recorded_input_retains_diagnostics_without_audio_and_labels_view_revision(self):
        self.run_js(r'''
const chunk=context.cachedChunks[1];chunk.audio_revision='take';chunk.recorded_input_state='stale';chunk.recorded_input_reason='inputs_changed';delete chunk.audio_path;
await context.refreshEditorReview();context.selectEditorReviewLineById(1);
const status=document.getElementById('editor-line-recorded-status');assert(status.textContent.includes('No selected audio file'));assert(status.textContent.includes('pronunciation rules'));
chunk.recorded_input_state='historical';chunk.recorded_input_reason='changed';
chunk.speech_verification_historical={uid:chunk.uid,book_token:context.chunkSnapshotBookToken,audio_revision:'take',input_digest:'saved-digest',expected_sha256:'saved-text'};
context.renderEditorLineInspector();const binding=document.getElementById('editor-line-recorded-binding');assert(binding.textContent.includes('saved-digest'));assert(binding.textContent.includes('not a recorded capture revision'));assert(binding.textContent.includes(context.chunkSnapshotRevision));
chunk.recorded_input_state='toString';chunk.recorded_input_reason='constructor';context.renderEditorLineInspector();assert(status.textContent.includes('Reload'));assert(!status.textContent.includes('function'));
document.getElementById('editor-line-recorded-binding').remove();context.renderEditorLineInspector();assert(document.getElementById('editor-line-quality').textContent.length>0);
''')

    def run_js(self, script):
        result = subprocess.run(['node','-e',DOM_FIXTURE+SETUP+script+"\ncompleted=true;})().catch(error=>{console.error(error);process.exitCode=1;});",str(build_frontend_js_dir(STATIC)/'app-editor-review.js'),str(STATIC/'index.html')], capture_output=True,text=True,timeout=15)
        self.assertEqual(0,result.returncode,result.stdout+result.stderr)

    def test_editor_shortcuts_leave_focused_controls_and_plain_keys_alone(self):
        self.run_js(r'''
function press(code,extra={}){const event={code,repeat:false,ctrlKey:false,metaKey:false,altKey:false,shiftKey:false,...extra};event.prevented=false;event.preventDefault=()=>{event.prevented=true;};for(const handler of document.listeners.keydown||[]){handler(event);}return event;}
el('editor-tab').style.display='block';let sequences=0;context.playSequence=()=>{sequences++;};document.activeElement=document.body;
const rowAudio=rows.get('u1').children.find(node=>node.classList.contains('chunk-audio')),playAudio=rowAudio.play;rowAudio.paused=true;rowAudio.play=async()=>{rowAudio.paused=false;return playAudio();};rowAudio.pause=()=>{rowAudio.paused=true;};
let event=press('Space');assert.equal(event.prevented,false,'Space with nothing selected keeps its native scroll');assert.equal(sequences,0,'Space must not start whole-book playback');assert.equal(plays.length,0);
context.selectEditorReviewLineById(1);event=press('Space');assert.equal(event.prevented,true,'Space auditions the selected line');assert.equal(plays.length,1);
for(const tag of ['button','summary','a','audio']){const control=body.appendChild(new Element(tag,tag==='a'?{href:'#x'}:{}));control.focus();event=press('Space');assert.equal(event.prevented,false,tag+' keeps its own Space');assert.equal(plays.length,1,tag+' must not be replaced by a row audition');}
const slider=body.appendChild(new Element('canvas',{role:'slider'}));slider.focus();event=press('Space');assert.equal(event.prevented,false);event=press('KeyR');assert.equal(generates.length,0,'slider focus does not regenerate the line');assert.equal(plays.length,1);
assert.equal(sequences,0);document.activeElement=document.body;
for(const extra of [{ctrlKey:true},{metaKey:true},{altKey:true},{shiftKey:true},{repeat:true}]){event=press('Space',extra);assert.equal(event.prevented,false,JSON.stringify(extra)+' keeps the key');assert.equal(plays.length,1);}
context.selectEditorReviewLineById(1);document.activeElement=document.body;
event=press('ArrowDown');assert.equal(event.prevented,false,'the last line has nowhere to go');assert.equal(run('editorReviewSelection.uid'),'u1');
event=press('ArrowUp');assert.equal(event.prevented,true);assert.equal(run('editorReviewSelection.uid'),'u0');
event=press('ArrowUp');assert.equal(event.prevented,false,'the first line leaves the key native');assert.equal(run('editorReviewSelection.uid'),'u0');
const focused=body.appendChild(new Element('summary'));focused.focus();event=press('ArrowDown');assert.equal(event.prevented,false,'a focused control keeps its arrows');assert.equal(run('editorReviewSelection.uid'),'u0');
let auditions=0;context.stopSequence=()=>{auditions++;};const playErrors=[];context.showActionError=(...args)=>playErrors.push(args);context.t=(key,english)=>english;
context.selectEditorReviewLineById(1);document.activeElement=document.body;
rowAudio.paused=true;rowAudio.play=async()=>{throw Error('decode failed');};
event=press('Space');assert.equal(event.prevented,true);assert.equal(auditions,1,'Space stops whole-book playback before auditioning');
await new Promise(resolve=>setTimeout(resolve,0));assert.equal(playErrors.length,1,'a failed audition is reported, not swallowed');
rowAudio.play=async()=>{rowAudio.paused=false;return playAudio();};
event=press('Space');assert.equal(auditions,2,'a second audition also stops playback first');assert.equal(playErrors.length,1);
rowAudio.paused=false;event=press('Space');assert.equal(auditions,2,'pausing the audition does not stop the sequence again');assert.equal(rowAudio.paused,true);
// Leave the selection where the surrounding arrow assertions expect it.
context.selectEditorReviewLineById(0);document.activeElement=document.body;

document.activeElement=document.body;event=press('ArrowDown',{ctrlKey:true});assert.equal(event.prevented,false);assert.equal(run('editorReviewSelection.uid'),'u0');
''')

    def test_input_preview_is_read_only_and_never_replaces_historical_evidence(self):
        self.run_js(r'''
context.isEditorEditPending=()=>false;
context.selectEditorReviewLineById(1);
const posts=[];context.API.post=async(url,payload)=>{posts.push({url,payload});return {
 book_token:payload.expected_book_token,uid:payload.expected_uid,revision:'rules',context:{engine_mode:'local'},context_source:'configured',
 preview:{kind:'current_settings_preview',authored_text:'Saved words',text:'<img onerror=bad()>',transformations:[{type:'example'}],decisions:[]}};};
document.getElementById('editor-line-speech-expected').textContent='Historical exact input';
await context.previewEditorSpeechInput();
assert.equal(posts.length,1);assert.equal(posts[0].url,'/api/pronunciation/occurrences');
assert.deepEqual(posts[0].payload,{expected_book_token:context.chunkSnapshotBookToken,expected_uid:'u1',index:1});assert.equal(generates.length,0);
assert.equal(document.getElementById('editor-line-speech-expected').textContent,'Historical exact input');
assert(document.getElementById('editor-line-input-status').textContent.includes('not the input recorded'));
assert(document.getElementById('editor-line-input-details').textContent.includes('<img onerror=bad()>'));
const details=JSON.parse(document.getElementById('editor-line-input-details').textContent);
assert.deepEqual(details.transformations,[{type:'example'}]);assert.deepEqual(details.context,{engine_mode:'local'});
assert.equal(details.settings_source,'configured');assert.deepEqual(details.pronunciation_decisions,[]);
context.renderEditorLineInspector();assert.equal(document.getElementById('editor-line-input-preview').disabled,false);
assert(document.getElementById('editor-line-input-details').textContent.includes('<img onerror=bad()>'));
assert.equal(body.querySelectorAll('img').length,0);
context.isEditorEditPending=()=>true;await context.previewEditorSpeechInput();assert.equal(posts.length,1);
''')

    def test_input_preview_discards_late_selection_response_and_changed_saved_text(self):
        self.run_js(r'''
context.isEditorEditPending=()=>false;context.selectEditorReviewLineById(1);
let resolve;context.API.post=()=>new Promise(done=>{resolve=done;});
const pending=context.previewEditorSpeechInput();
context.selectEditorReviewLineById(0);
resolve({book_token:context.chunkSnapshotBookToken,uid:'u1',preview:{kind:'current_settings_preview',authored_text:'Saved words',text:'late'}});
await pending;assert.equal(document.getElementById('editor-line-input-details').textContent,'');
context.selectEditorReviewLineById(1);
context.API.post=async()=>({book_token:context.chunkSnapshotBookToken,uid:'u1',preview:{kind:'current_settings_preview',authored_text:'Changed elsewhere',text:'new'}});
await context.previewEditorSpeechInput();assert(document.getElementById('editor-line-input-status').textContent.includes('unavailable'));
assert.equal(document.getElementById('editor-line-input-details').textContent,'');
''')

    def test_input_preview_discards_book_revision_changes_and_reports_failure(self):
        self.run_js(r'''
context.isEditorEditPending=()=>false;
for(const change of [()=>{context.chunkSnapshotRevision='changed';},()=>{context.currentBookFilename='another';}]){
 context.currentBookFilename=context.chunkSnapshotBook;context.chunkSnapshotRevision='before';context.selectEditorReviewLineById(1);
 let resolve;context.API.post=()=>new Promise(done=>{resolve=done;});
 const pending=context.previewEditorSpeechInput();change();
 resolve({book_token:context.chunkSnapshotBookToken,uid:'u1',preview:{kind:'current_settings_preview',authored_text:'Saved words',text:'late'}});
 await pending;assert.equal(document.getElementById('editor-line-input-details').textContent,'');
 assert(!document.getElementById('editor-line-input-status').textContent.includes('Reading saved'));
}
context.currentBookFilename=context.chunkSnapshotBook;context.selectEditorReviewLineById(1);
context.API.post=async()=>{throw new Error('Saved rules need repair');};
await context.previewEditorSpeechInput();assert(document.getElementById('editor-line-input-status').textContent.includes('Saved rules need repair'));
assert.equal(generates.length,0);
''')

    def test_input_preview_normalizes_dirty_checks_and_bounds_inflight_reads(self):
        self.run_js(r'''
const chunk=context.cachedChunks[1];chunk.text='Saved\r\nwords';fields.get('u1').text.value='Saved\nwords';
context.selectEditorReviewLineById(1);
const button=document.getElementById('editor-line-input-preview');assert.equal(button.disabled,false);
let resolve,posts=0;context.API.post=()=>{posts++;return new Promise(done=>{resolve=done;});};
const pending=context.previewEditorSpeechInput();assert.equal(button.disabled,true);
await context.previewEditorSpeechInput();assert.equal(posts,1);
context.isEditorEditPending=()=>true;
resolve({book_token:context.chunkSnapshotBookToken,uid:'u1',preview:{kind:'current_settings_preview',authored_text:chunk.text,text:'prepared'}});
await pending;assert.equal(button.disabled,true);
assert(!document.getElementById('editor-line-input-status').textContent.includes('Reading saved'));
context.isEditorEditPending=()=>false;context.renderEditorLineInspector();assert.equal(button.disabled,false);
fields.get('u1').text.value='An unsaved edit';context.renderEditorLineInspector();assert.equal(button.disabled,true);
await context.previewEditorSpeechInput();assert.equal(posts,1);
chunk.text='An unsaved edit';context.chunkSnapshotRevision=null;context.renderEditorLineInspector();assert.equal(button.disabled,false);
''')

    def test_filters_counts_text_injection_and_inspector_use_saved_facts(self):
        self.run_js(r'''
await context.refreshEditorReview();const list=document.getElementById('editor-quality-list');assert.equal(list.children.length,2);
assert(document.getElementById('editor-quality-status').textContent.includes('1 unknown speaker'));
assert.equal(body.querySelectorAll('img').length,0);
list.children[0].children[0].fire('click');assert.equal(document.getElementById('editor-line-text').textContent,'<img onerror=bad()>');assert.equal(document.getElementById('editor-line-error').textContent,'synthetic refusal');assert.equal(generates.length,0);
document.getElementById('editor-quality-filter').value='missing';context.renderEditorQualityInbox(true);assert.equal(list.children.length,0);assert(list.textContent.includes('does not establish'));
context.selectEditorReviewLineById(1);assert.equal(document.getElementById('editor-line-source').textContent,'Saved mapping: 6, 8');assert(document.getElementById('editor-line-quality').textContent.includes('Voice drift flagged'));
''')

    def test_speech_evidence_separates_selected_take_and_rejected_attempt_without_html(self):
        self.run_js(r'''
const chunk=context.cachedChunks[1];chunk.audio_revision='selected';
chunk.speech_verification={book_token:context.chunkSnapshotBookToken,uid:chunk.uid,audio_revision:'selected',status:'no_content_candidate',expected_text:'<img onerror=bad()>',seconds:2.5,primary:{expected_words:10,observed_words:10,unmatched_expected:0,unmatched_observed:0,differences:[]}};
chunk.speech_verification_failure={book_token:context.chunkSnapshotBookToken,uid:chunk.uid,audio_revision:'rejected',status:'corroborated_content_difference',expected_text:'Actual rejected input',reason:'missing tail',primary:{expected_words:10,observed_words:3,unmatched_expected:7,unmatched_observed:0,differences:[{kind:'delete',expected:'<script>bad()</script>',observed:'',ambiguity:[]}],diagnostics_abbreviated:true,difference_count:12}};
context.API.get=async()=>{const data=facts();data.rows[1]={...data.rows[1],speech:'no_content_candidate',speech_attempt:'rejected',issues:['speech_rejected']};return data;};
await context.refreshEditorReview();context.selectEditorReviewLineById(1);
assert(document.getElementById('editor-line-speech').textContent.includes('listening review still needed'));
assert(document.getElementById('editor-line-speech-attempt').textContent.includes('prior take was kept'));
assert(document.getElementById('editor-line-speech-expected').textContent.includes('<img onerror=bad()>'));
const evidence=document.getElementById('editor-line-speech-evidence').textContent;
assert(evidence.includes('Selected take'));assert(evidence.includes('Rejected attempt; this is not the selected take'));assert(evidence.includes('Showing 1 of 12 differences'));
assert.equal(body.querySelectorAll('img').length,0);assert.equal(body.querySelectorAll('script').length,0);
document.getElementById('editor-quality-filter').value='speech_rejected';context.renderEditorQualityInbox(true);assert.equal(document.getElementById('editor-quality-list').children.length,1);
context.markEditorReviewStale();assert.equal(document.getElementById('editor-line-speech-evidence').textContent,'');assert(document.getElementById('editor-line-speech').textContent.includes('stale'));
''')

    def test_historical_receipt_is_labelled_and_never_presented_as_current(self):
        self.run_js(r'''
const chunk=context.cachedChunks[1];chunk.audio_revision='selected';
chunk.speech_verification_historical={book_token:context.chunkSnapshotBookToken,uid:chunk.uid,audio_revision:'selected',status:'no_content_candidate',expected_text:'Historical exact input',audio:{sha256:'e'.repeat(64)}};chunk.speech_verification_historical_reason='legacy';
context.API.get=async()=>{const data=facts();data.rows[1]={...data.rows[1],speech:'not_checked'};return data;};
await context.refreshEditorReview();context.selectEditorReviewLineById(1);
assert(document.getElementById('editor-line-speech').textContent.includes('Historical speech evidence'));
assert(document.getElementById('editor-line-speech-expected').textContent.includes('Historical exact input'));
assert(document.getElementById('editor-line-speech-evidence').textContent.includes('Historical saved take (legacy)'));
assert(!document.getElementById('editor-line-speech-evidence').textContent.includes('Selected take'));
''')

    def test_historical_reason_copy_and_recheck_availability_are_distinct(self):
        self.run_js(r'''
vm.runInContext(fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-speech-verification.js'),'utf8'),context);
context.getChunkAudioIdentity=chunk=>chunk.audio_revision;context.isEditorEditPending=()=>false;
const chunk=context.cachedChunks[1];chunk.audio_revision='selected';chunk.audio_path='one.wav';
chunk.speech_verification_historical={book_token:context.chunkSnapshotBookToken,uid:chunk.uid,audio_revision:'selected',status:'no_content_candidate',expected_text:'Historical input',audio:{sha256:'e'.repeat(64)}};
context.API.get=async()=>{const data=facts();data.rows[1].speech='not_checked';return data;};
await context.refreshEditorReview();context.selectEditorReviewLineById(1);
for(const [reason,text,disabled] of [['changed','no longer matches its recorded filesystem identity',false],['platform','cannot verify audio byte freshness',true],['unavailable','currently unavailable or unreadable',true],['unknown','freshness could not be classified',true]]){
 chunk.speech_verification_historical_reason=reason;context.renderEditorLineInspector();
 assert(document.getElementById('editor-line-speech').textContent.includes(text));
 context.window.applySpeechVerificationInspector();
 assert.equal(document.getElementById('editor-line-speech-recheck').disabled,disabled);
}
chunk.speech_verification_historical_reason='legacy';context.renderEditorLineInspector();context.window.applySpeechVerificationInspector();
assert.equal(document.getElementById('editor-line-speech-recheck').disabled,false);
''')

    def test_mismatched_selected_take_receipt_cannot_show_details(self):
        self.run_js(r'''
const chunk=context.cachedChunks[1];chunk.audio_revision='new';chunk.speech_verification={book_token:context.chunkSnapshotBookToken,uid:chunk.uid,audio_revision:'old',status:'review',expected_text:'Stale API text'};
context.API.get=async()=>{const data=facts();data.rows[1].speech='review';return data;};await context.refreshEditorReview();context.selectEditorReviewLineById(1);
assert.equal(document.getElementById('editor-line-speech-evidence').textContent,'');assert(!document.getElementById('editor-line-speech-expected').textContent.includes('Stale API text'));
''')

    def test_speech_recheck_saves_original_identity_and_ignores_late_selection_reply(self):
        self.run_js(r'''
vm.runInContext(fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-speech-verification.js'),'utf8'),context);
context.getChunkAudioIdentity=chunk=>chunk.audio_revision;context.isEditorEditPending=()=>false;context.ensureEditorRenderSnapshot=async()=>{};
const chunk=context.cachedChunks[1];chunk.audio_revision='selected';chunk.speech_verification={book_token:context.chunkSnapshotBookToken,uid:chunk.uid,audio_revision:'selected',status:'no_content_candidate',expected_text:'Actual input',input_digest:'d'.repeat(64),audio:{sha256:'e'.repeat(64)}};
context.API.get=async()=>{const data=facts();data.rows[1].speech='no_content_candidate';return data;};await context.refreshEditorReview();context.selectEditorReviewLineById(1);
let finish,bodySent,calls=0;context.API.post=(url,body)=>{calls++;bodySent=body;return new Promise(resolve=>finish=resolve);};
const pending=context.recheckEditorSpeech();await tick();assert.equal(calls,1);assert.equal(bodySent.expected_uid,'u1');assert.equal(bodySent.expected_audio_revision,'selected');assert.equal(bodySent.expected_book_token,context.chunkSnapshotBookToken);assert.equal(document.getElementById('editor-line-speech-cancel').disabled,false);
await context.recheckEditorSpeech();assert.equal(calls,1);context.selectEditorReviewLineById(0);finish({book_token:context.chunkSnapshotBookToken,uid:'u1',receipt:{audio_revision:'selected'}});await pending;
assert.equal(run('speechVerificationBusy'),false);assert.equal(document.getElementById('editor-line-speech-cancel').disabled,true);assert(document.getElementById('editor-line-speech-status').textContent.includes('different selection'));assert(!document.getElementById('editor-line-speech-evidence').textContent.includes('Actual input'));
''')

    def test_historical_recheck_success_is_not_discarded_as_another_selection(self):
        self.run_js(r'''
vm.runInContext(fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-speech-verification.js'),'utf8'),context);
context.getChunkAudioIdentity=chunk=>chunk.audio_revision;context.isEditorEditPending=()=>false;
const chunk=context.cachedChunks[1];chunk.audio_revision='selected';chunk.audio_path='one.wav';
chunk.speech_verification_historical={book_token:context.chunkSnapshotBookToken,uid:chunk.uid,audio_revision:'selected',status:'no_content_candidate',expected_text:'Historical input',input_digest:'d'.repeat(64),audio:{sha256:'e'.repeat(64)}};
chunk.speech_verification_historical_reason='legacy';delete chunk.speech_verification;
let serverRevision=context.chunkSnapshotRevision,refreshes=0;
context.ensureEditorRenderSnapshot=async()=>[context.cachedChunks[0],context.cachedChunks[1]];
context.ensureChunkRefresh=async()=>{refreshes++;context.cachedChunks[1]={...chunk,speech_verification:{...chunk.speech_verification_historical,status:'review'}};delete context.cachedChunks[1].speech_verification_historical;serverRevision='c'.repeat(64);context.chunkSnapshotRevision=serverRevision;return context.cachedChunks;};
context.API.get=async()=>{const data=facts();data.revision=serverRevision;data.rows[1].speech=context.cachedChunks[1].speech_verification?.status||'not_checked';return data;};
context.API.post=async()=>({book_token:context.chunkSnapshotBookToken,uid:chunk.uid,receipt:{audio_revision:'selected'}});
await context.refreshEditorReview();context.selectEditorReviewLineById(1);
assert.equal(document.getElementById('editor-line-speech-recheck').disabled,false);
await context.recheckEditorSpeech();
assert.equal(refreshes,1);assert.equal(run('editorReviewFresh'),true);
assert(document.getElementById('editor-line-speech-status').textContent.includes('recorded'));
assert(!document.getElementById('editor-line-speech-status').textContent.includes('different selection'));
''')

    def test_first_recheck_without_current_digest_installs_evidence_and_refreshes(self):
        self.run_js(r'''
vm.runInContext(fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-speech-verification.js'),'utf8'),context);
context.getChunkAudioIdentity=chunk=>chunk.audio_revision;context.isEditorEditPending=()=>false;
const chunk=context.cachedChunks[1];chunk.audio_revision='selected';chunk.audio_path='one.wav';
chunk.speech_verification_historical={book_token:context.chunkSnapshotBookToken,uid:chunk.uid,audio_revision:'selected',status:'no_content_candidate',expected_text:'Historical input',audio:{sha256:'e'.repeat(64)}};
chunk.speech_verification_historical_reason='legacy';delete chunk.speech_verification;
assert.equal(run('getSpeechVerificationEvidenceDigest(getEditorReviewTarget())'),null);
let serverRevision=context.chunkSnapshotRevision,refreshes=0;
context.ensureEditorRenderSnapshot=async()=>[context.cachedChunks[0],context.cachedChunks[1]];
context.ensureChunkRefresh=async()=>{refreshes++;context.cachedChunks[1]={...chunk,speech_verification:{...chunk.speech_verification_historical,status:'review',input_digest:'f'.repeat(64)}};delete context.cachedChunks[1].speech_verification_historical;serverRevision='c'.repeat(64);context.chunkSnapshotRevision=serverRevision;return context.cachedChunks;};
context.API.get=async()=>{const data=facts();data.revision=serverRevision;data.rows[1].speech=context.cachedChunks[1].speech_verification?.status||'not_checked';return data;};
context.API.post=async()=>({book_token:context.chunkSnapshotBookToken,uid:chunk.uid,receipt:{audio_revision:'selected'}});
await context.refreshEditorReview();context.selectEditorReviewLineById(1);
assert.equal(document.getElementById('editor-line-speech-recheck').disabled,false);
await context.recheckEditorSpeech();
assert.equal(refreshes,1);assert.equal(run('editorReviewFresh'),true);
assert.equal(context.cachedChunks[1].speech_verification.status,'review');
assert(document.getElementById('editor-line-speech-status').textContent.includes('recorded'));
assert(!document.getElementById('editor-line-speech-status').textContent.includes('different selection'));
''')

    def test_speech_recheck_requires_proven_input_and_cancel_uses_owned_endpoint(self):
        self.run_js(r'''
vm.runInContext(fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-speech-verification.js'),'utf8'),context);
context.getChunkAudioIdentity=chunk=>chunk.audio_revision;context.isEditorEditPending=()=>false;context.ensureEditorRenderSnapshot=async()=>{};
await context.refreshEditorReview();context.selectEditorReviewLineById(1);let calls=[];context.API.post=async(url,body)=>{calls.push([url,body]);};
await context.recheckEditorSpeech();assert.equal(calls.length,0);assert(toasts.at(-1)[0].includes('recorded synthesis input'));
context.applySpeechVerificationTaskActivity(true);assert.equal(document.getElementById('editor-line-speech-cancel').disabled,false);await context.cancelEditorSpeechVerification();assert.equal(calls[0][0],'/api/speech_verification/cancel');context.applySpeechVerificationTaskActivity(false);assert.equal(document.getElementById('editor-line-speech-cancel').disabled,true);
''')

    def test_successful_same_selection_recheck_installs_snapshot_before_refreshing_facts(self):
        self.run_js(r'''
vm.runInContext(fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-speech-verification.js'),'utf8'),context);
context.getChunkAudioIdentity=chunk=>chunk.audio_revision;context.isEditorEditPending=()=>false;
const chunk=context.cachedChunks[1];chunk.audio_revision='selected';chunk.speech_verification={book_token:context.chunkSnapshotBookToken,uid:chunk.uid,audio_revision:'selected',status:'no_content_candidate',expected_text:'Actual input',input_digest:'d'.repeat(64),audio:{sha256:'e'.repeat(64)}};
const changed={...chunk,speech_verification:{...chunk.speech_verification,status:'review'}};
let serverRevision=context.chunkSnapshotRevision,serverChunk=chunk,refreshes=0;
context.ensureEditorRenderSnapshot=async()=>[context.cachedChunks[0],serverChunk]; // The actual barrier returns rows, without installing cached rows/revision.
context.ensureChunkRefresh=async()=>{refreshes++;context.cachedChunks[1]=serverChunk;context.chunkSnapshotRevision=serverRevision;return context.cachedChunks;};
context.API.get=async()=>{const data=facts();data.revision=serverRevision;data.rows[1].speech=serverChunk.speech_verification.status;return data;};
await context.refreshEditorReview();context.selectEditorReviewLineById(1);
context.API.post=async()=>{serverChunk=changed;serverRevision='c'.repeat(64);return {book_token:context.chunkSnapshotBookToken,uid:'u1',receipt:{audio_revision:'selected'}};};
await context.recheckEditorSpeech();assert.equal(refreshes,1);assert.equal(run('editorReviewFresh'),true);assert.equal(context.cachedChunks[1].speech_verification.status,'review');assert.equal(context.chunkSnapshotRevision,serverRevision);assert(document.getElementById('editor-line-speech').textContent.includes('listening review'));assert(document.getElementById('editor-line-speech-status').textContent.includes('recorded'));
''')

    def test_incomplete_recheck_does_not_hide_completed_content_difference(self):
        self.run_js(r'''
const chunk=context.cachedChunks[1];chunk.audio_revision='selected';chunk.speech_verification={book_token:context.chunkSnapshotBookToken,uid:chunk.uid,audio_revision:'selected',status:'corroborated_content_difference',expected_text:'Original API text'};
chunk.speech_verification_recheck={...chunk.speech_verification,status:'unavailable',reason:'cached model missing'};
context.API.get=async()=>{const data=facts();data.rows[1]={...data.rows[1],speech:'corroborated_content_difference',speech_recheck:'unavailable',issues:['speech_difference','speech_unavailable']};return data;};
await context.refreshEditorReview();context.selectEditorReviewLineById(1);assert(document.getElementById('editor-line-speech').textContent.includes('confirmed material'));assert(document.getElementById('editor-line-speech-attempt').textContent.includes('evidence is retained'));assert(document.getElementById('editor-line-speech-evidence').textContent.includes('cached model missing'));assert(document.getElementById('editor-line-speech-evidence').textContent.includes('Latest incomplete recheck'));
''')

    def test_serialized_latest_request_wins_and_late_book_reply_cannot_paint(self):
        self.run_js(r'''
const gates=[];let calls=0;context.API.get=()=>{calls++;return new Promise(resolve=>gates.push(resolve));};
const first=context.refreshEditorReview();await tick();const old=facts();const second=context.refreshEditorReview();const third=context.refreshEditorReview();assert.equal(calls,1);
context.chunkSnapshotBookToken='c'.repeat(64);context.currentBookFilename='Book B';context.chunkSnapshotBook='Book B';context.resetEditorReview();gates.shift()(old);await Promise.all([first,second,third]);assert.equal(calls,1);assert.equal(run('editorReviewFresh'),false);assert.equal(document.getElementById('editor-quality-list').children.length,0);
context.chunkSnapshotBookToken='b'.repeat(64);context.currentBookFilename='Book A';context.chunkSnapshotBook='Book A';const a=context.refreshEditorReview();await tick();const b=context.refreshEditorReview();const c=context.refreshEditorReview();gates.shift()(facts());await tick();assert.equal(calls,3);assert.equal(gates.length,1);gates.shift()(facts());await Promise.all([a,b,c]);assert.equal(run('editorReviewFresh'),true);
''')

    def test_replaced_uid_clears_selection_and_old_finding_cannot_target_replacement(self):
        self.run_js(r'''
await context.refreshEditorReview();const old=document.getElementById('editor-quality-list').children[0].children[0];old.fire('click');assert.equal(run('editorReviewSelection.uid'),'u0');
context.cachedChunks[0]={...context.cachedChunks[0],uid:'replacement'};rows.get('u0').setAttribute('data-uid','replacement');context.renderEditorLineInspector();assert.equal(run('editorReviewSelection'),null);
old.fire('click');assert.equal(run('editorReviewSelection'),null);assert.equal(generates.length,0);assert(toasts.at(-1)[0].includes('line changed'));
''')

    def test_reorder_resolves_current_uid_and_drafts_focus_original_controls(self):
        self.run_js(r'''
await context.refreshEditorReview();context.selectEditorReviewLineById(0);const controls=fields.get('u0');controls.text.value='unsaved exact words';controls.text.fire('input');assert.equal(document.getElementById('editor-line-text').textContent,'unsaved exact words');assert(document.getElementById('editor-line-state').textContent.includes('Unsaved'));
context.cachedChunks[0]={...context.cachedChunks[0],id:7};rows.get('u0').setAttribute('data-id','7');rows.get('u0').style.display='none';context.focusEditorReviewField('pause_after');assert.equal(scrolls.at(-1),7);assert.equal(document.activeElement,controls.pause_after);assert.equal(expands,1);assert.equal(controls.text.value,'unsaved exact words');assert.equal(generates.length,0);
context.focusEditorReviewField('__proto__');assert.equal(expands,1);
''')

    def test_play_and_generate_reuse_existing_audio_and_original_handlers(self):
        self.run_js(r'''
await context.refreshEditorReview();context.selectEditorReviewLineById(1);const audio=rows.get('u1').querySelector('.chunk-audio');await context.playEditorReviewLine();assert.equal(stops,1);assert.equal(plays[0],audio);assert.equal(body.querySelectorAll('audio').length,1);assert.equal(run('editorReviewSelection.uid'),'u1');await context.generateEditorReviewLine();assert.deepEqual(generates,[1]);
audio.play=async()=>{throw Error('decode failed');};await context.playEditorReviewLine();assert.equal(errors.length,1);
context.chunkSnapshotBookToken='c'.repeat(64);await context.generateEditorReviewLine();assert.equal(generates.length,1);
''')

    def test_pending_audition_stops_if_the_book_or_audio_element_is_replaced(self):
        self.run_js(r'''
await context.refreshEditorReview();context.selectEditorReviewLineById(1);const audio=rows.get('u1').querySelector('.chunk-audio');let release,paused=0;audio.play=()=>new Promise(resolve=>release=resolve);audio.pause=()=>paused++;const playing=context.playEditorReviewLine();await tick();context.chunkSnapshotBookToken='c'.repeat(64);release();await playing;assert.equal(paused,1);
''')

    def test_malformed_or_changed_facts_and_failures_disable_old_links(self):
        self.run_js(r'''
await context.refreshEditorReview();const old=document.getElementById('editor-quality-list').children[0].children[0];
for(const mutate of [d=>d.rows.pop(),d=>d.rows[0].issues.push('__proto__'),d=>d.rows[1].uid='u0',d=>d.revision='old',d=>d.rows[1].audio='certified']){
 context.API.get=async()=>{const d=facts();mutate(d);return d;};await context.refreshEditorReview();assert.equal(run('editorReviewFresh'),false);assert(old.disabled);old.fire('click');assert.equal(run('editorReviewSelection'),null);
}
context.API.get=async()=>{throw Error('network unavailable');};await context.refreshEditorReview();assert(document.getElementById('editor-quality-status').textContent.includes('earlier reading'));
''')

    def test_unchanged_findings_retain_focus_and_disclosure_and_publish_no_drafts(self):
        self.run_js(r'''
await context.refreshEditorReview();const button=document.getElementById('editor-quality-list').children[0].children[0];button.focus();document.getElementById('editor-line-details').open=false;
await context.refreshEditorReview();assert.equal(document.getElementById('editor-quality-list').children[0].children[0],button);assert.equal(document.activeElement,button);assert.equal(document.getElementById('editor-line-details').open,false);
fields.get('u1').text.focus();assert.equal(run('editorReviewSelection.uid'),'u1');context.markEditorReviewStale();assert.equal(button.disabled,true);assert.equal(generates.length,0);assert(document.getElementById('editor-line-source').textContent.includes('Last loaded mapping'));
''')

    def test_stacked_mobile_selection_reveals_inspector_but_field_focus_stays_in_table(self):
        self.run_js(r'''
context.getComputedStyle=()=>({position:'static'});await context.refreshEditorReview();context.selectEditorReviewLineById(0);assert.equal(inspector.scrolled,true);inspector.scrolled=false;context.focusEditorReviewField('text');assert.equal(document.activeElement,fields.get('u0').text);assert.equal(inspector.scrolled,false);assert.equal(fields.get('u0').text.scrolled,true);
''')

    def test_pagination_counts_every_finding_and_preserves_all_rows(self):
        self.run_js(r'''
context.cachedChunks=Array.from({length:123},(_,i)=>({id:i,uid:'page'+i,speaker:'UNKNOWN',status:'pending',text:'line'}));context.API.get=async()=>({book_token:context.chunkSnapshotBookToken,revision:context.chunkSnapshotRevision,rows:context.cachedChunks.map(c=>({id:c.id,uid:c.uid,issues:['unknown'],audio:'not_rendered',drift:'not_rendered'}))});
await context.refreshEditorReview();assert.equal(document.getElementById('editor-quality-list').children.length,50);assert(document.getElementById('editor-quality-status').textContent.includes('123 lines'));assert.equal(document.getElementById('editor-quality-more').hidden,false);context.showMoreEditorFindings();assert.equal(document.getElementById('editor-quality-list').children.length,100);context.showMoreEditorFindings();assert.equal(document.getElementById('editor-quality-list').children.length,123);assert.equal(document.getElementById('editor-quality-more').hidden,true);
''')

    def test_markup_preserves_handlers_separates_whole_book_actions_and_loads_before_restore(self):
        class Inventory(HTMLParser):
            # Track the Batch & Tools dropdown so destructive whole-book actions are
            # proven to sit behind it rather than next to the primary buttons.
            def __init__(self): super().__init__(); self.ids={}; self.in_menu=False; self.depth=0
            def handle_starttag(self,tag,attrs):
                a=dict(attrs)
                if tag=='div' and 'editor-batch-menu' in a.get('class',''): self.in_menu=True; self.depth=1
                elif self.in_menu and tag=='div': self.depth+=1
                if a.get('id'): self.ids.setdefault(a['id'],[]).append((a,self.in_menu))
            def handle_endtag(self,tag):
                if self.in_menu and tag=='div':
                    self.depth-=1
                    if self.depth==0: self.in_menu=False
        html=(STATIC/'index.html').read_text();p=Inventory();p.feed(html)
        for key,handler in [('btn-play-seq','playSequence()'),('btn-batch-fast','startRender(false)'),('btn-regen-all','startRender(true)'),('btn-cancel-render','cancelRender()'),('btn-drift-check','runDriftCheck()')]:
            self.assertEqual(1,len(p.ids[key]));self.assertEqual(handler,p.ids[key][0][0]['onclick'])
        self.assertTrue(p.ids['btn-regen-all'][0][1],'Regenerate All stays inside Batch & Tools');self.assertTrue(p.ids['btn-merge'][0][1],'Merge stays inside Batch & Tools')
        self.assertFalse(p.ids['btn-play-seq'][0][1]);self.assertFalse(p.ids['btn-batch-fast'][0][1])
        self.assertTrue(p.ids['btn-editor-batch'][0][1])
        self.assertLess(html.index('app-editor-review.js'),html.index('app-reports.js'))
        core=((build_frontend_js_dir() / 'app-core.js')).read_text()
        self.assertIn('window.refreshEditorReview?.();',core);self.assertIn('window.markEditorReviewStale?.();',core);self.assertIn('window.resetEditorReview?.();',core)
        self.assertIn('selectEditorReviewLineById(${chunk.id})',core)
