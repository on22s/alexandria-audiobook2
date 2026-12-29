"""Execute actual chunk rendering and request coordination on changing snapshots."""
import os
from pathlib import Path
import subprocess
import unittest
from tests.frontend_source import build_frontend_js_dir

SOURCE = Path(os.environ.get('EDITOR_POLL_JS_SOURCE', (build_frontend_js_dir() / 'app-core.js')))
SETUP = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert'),source=fs.readFileSync(process.argv[1],'utf8');
const fields={},timers=new Map(),errors=[],updates=[];let timerId=0,draws=0,playing=false;
const element=id=>fields[id]||(fields[id]={value:'',style:{},children:[],attributes:{},setAttribute(name,value){this.attributes[name]=String(value);},getAttribute(name){return this.attributes[name]??null;},removeAttribute(name){delete this.attributes[name];}});
const body=element('chunks-table-body');let html='';
body.tHead={};
Object.defineProperty(body,'rows',{get:()=>[body.tHead,...body.children]});
body.replaceChildren=header=>{assert.strictEqual(header,body.tHead);body.innerHTML='';};
Object.defineProperty(body,'innerHTML',{get:()=>html,set:value=>{html=value;draws++;body.children=[...value.matchAll(/<tr data-id="(\d+)"/g)].map(match=>({dataset:{id:match[1],uid:(value.slice(match.index).match(/data-uid="([^"]*)"/)||[])[1],bookToken:(value.slice(match.index).match(/data-book-token="([^"]*)"/)||[])[1]},children:[{},{},{},{},{},{}]}));if(!body.children.length&&value){body.children=[{dataset:{},children:[{}]}];}}});
body.insertAdjacentHTML=(position,value)=>{assert.equal(position,'beforeend');body.innerHTML=html+value;};
const ctx={URLSearchParams,window:null,currentBookFilename:'A',console:{log:()=>{},error:(...args)=>errors.push(args)},document:{getElementById:element,querySelector:()=>null,querySelectorAll:()=>[]},API:{},Date,
 setTimeout:(callback,delay)=>{const id=++timerId;timers.set(id,{callback,delay});return id;},clearTimeout:id=>timers.delete(id),
 refreshEditorIntegrity:async()=>{},refreshRuntimeEstimate:async()=>{},invalidateEditorIntegrity:()=>{},isAudioPlaying:()=>playing,buildSpeakerSelect:chunk=>chunk.speaker||'',_driftBadge:()=>'',_driftKey:drift=>JSON.stringify(drift),updateChunkRow:chunk=>updates.push(chunk.id)};ctx.window=ctx;
vm.createContext(ctx),vm.runInContext(fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-i18n.js'),'utf8'),ctx);Object.assign(ctx,{t:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),formatUiSafetyText:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),tSafety:(k,e,v={})=>({primary:'',secondary:null}),renderUiSafety:(target,k,e,v={})=>{target.textContent=String(e);},getIntlUiLocale:()=> 'en'});const run=code=>vm.runInContext(code,ctx);
run(source.slice(source.indexOf('function getEditorFieldValue('),source.indexOf('window.updateChunk =')));
run(source.slice(source.indexOf('function escapeHtml('),source.indexOf('// Parse a numeric input')));
run(source.slice(source.indexOf('// --- Textured progress bars (#2042) ---'),source.indexOf('// --- End textured progress bars ---')));
run(source.slice(source.indexOf('let isPlayingSequence ='),source.indexOf('// --- Audacity Export ---'))+source.slice(source.indexOf('window._chunkPlayerObserver ='),source.indexOf('function buildSpeakerSelect(')));
const start=source.includes('function ensureChunkRefresh(')?source.indexOf('function ensureChunkRefresh('):source.indexOf('async function loadChunks(');
run(source.slice(start,source.indexOf('window.toggleChunkExpand =',start)));
// Delivery UI is exercised with native route replies in its own suite.
ctx.refreshDeliveryReview=async()=>null;
let getFixture;
Object.defineProperty(ctx.API,'get',{set:value=>{getFixture=value;},get:()=>async url=>{
 const data=await getFixture(url);
 if(!Array.isArray(data)){return {book_token:'fixture-token',...data};}
 const old=run('cachedChunks');
 const full=!url.includes('?revision=')||old.length!==data.length||data.some((row,i)=>old[i].id!==row.id);
 return {book_token:'fixture-token',revision:'fixture-'+JSON.stringify(data),full,total:data.length,running_count:data.filter(row=>row.status==='generating').length,changed_ids:data.map(row=>row.id),chunks:data};
}});
const chunk=(id,status='pending')=>({id,uid:'row-'+id,status,text:'line '+id,speaker:'Narrator'});
const ids=()=>body.children.map(row=>row.dataset.id);
function deferred(){let resolve,reject;const promise=new Promise((a,b)=>{resolve=a;reject=b;});return {promise,resolve,reject};}
const turn=()=>new Promise(resolve=>setImmediate(resolve));
'''


class ChunkRefreshJsTests(unittest.TestCase):
    def test_clone_delivery_marker_full_delta_and_playing_rows(self):
        self.run_js(r'''
const start = source.indexOf('function updateChunkRow(');
run(source.slice(start, source.indexOf('function ensureChunkRefresh(', start)));
let generalUpdates = 0;
const update = ctx.updateChunkRow;
ctx.updateChunkRow = (...args) => { generalUpdates++; return update(...args); };
ctx.applyRowDriftFilter = () => {};
const saved = {...chunk(0), instruct: 'A steady cadence.'};
let snapshot = [{...saved, clone_ignores_delivery: true}, {...chunk(1), instruct: 'Gently.'}];
ctx.API.get = async () => snapshot;
await ctx.loadChunks(true);
const rows = body.innerHTML.match(/<tr data-id="[\s\S]*?<\/tr>/g);
const noteMarkup = row => row.match(/<small class="chunk-delivery-note[^>]*>([\s\S]*?)<\/small>/)[1];
const noteText = 'Clone voices ignore per-line delivery instructions.';
assert(noteMarkup(rows[0]).includes(noteText));
assert.equal(noteMarkup(rows[1]), '');
assert(!rows[1].includes('aria-describedby="chunk-delivery-note-1"'));
assert.match(rows[0], /<textarea id="chunk-instruct-0"[^>]*aria-describedby="chunk-delivery-note-0"[^>]*>A steady cadence\.<\/textarea>/);
assert(!rows[0].match(/<textarea id="chunk-instruct-0"[^>]*(?:disabled|readonly)/));

const row = body.children[0], draft = element('chunk-instruct-0'), speaker = {value: saved.speaker};
draft.value = 'Unsaved delivery';
draft.setAttribute('aria-describedby', 'chunk-delivery-note-0 help-popup');
const note = {id: 'chunk-delivery-note-0', innerHTML: noteMarkup(rows[0]), hasChildNodes() { return !!this.innerHTML; }};
row.querySelector = selector => ({'.chunk-delivery-note': note, '.chunk-instruct': draft, 'select': speaker}[selector] || null);
ctx.document.querySelector = selector => selector.includes('data-id="0"') ? row : null;
const previousDraws = draws;
snapshot = {full: false, revision: 'v2', total: 2, changed_ids: [0], chunks: [saved]};
await ctx.loadChunks();
assert.equal(note.innerHTML, '');
assert.equal(draft.getAttribute('aria-describedby'), 'help-popup');
playing = true;
snapshot = {...snapshot, revision: 'v3', chunks: [{...saved, clone_ignores_delivery: true}]};
await ctx.loadChunks();
assert(note.innerHTML.includes(noteText));
assert.equal(draft.getAttribute('aria-describedby'), 'help-popup chunk-delivery-note-0');
assert.equal(draft.value, 'Unsaved delivery');
assert.equal(draws, previousDraws);
assert.equal(generalUpdates, 0, 'marker-only updates avoid whole-table drift and player work');
snapshot = {...snapshot, revision: 'v4', chunks: [{...saved, status:'error', error:'Synthetic failure'}]};
await ctx.loadChunks();
assert.equal(note.innerHTML, '');
assert.equal(generalUpdates, 1, 'mixed status and marker changes use the ordinary row updater');
playing = false;
const mixed = snapshot.chunks[0];
snapshot = {full: true, revision: 'full-notes', total: 2, changed_ids: [0, 1],
    chunks: [{...mixed, clone_ignores_delivery: true}, {...chunk(1), instruct:'Gently.'}]};
await ctx.loadChunks();
assert.strictEqual(body.children[0], row, 'an idle full marker-only reconciliation retains the row');
assert(note.innerHTML.includes(noteText));
assert.equal(draft.value, 'Unsaved delivery');
assert.equal(generalUpdates, 1);
snapshot = {...snapshot, revision:'full-content', chunks:[{...mixed, text:'Changed server text.'}, snapshot.chunks[1]]};
await ctx.loadChunks();
assert.notStrictEqual(body.children[0], row);
assert(body.innerHTML.includes('Changed server text.'));
''')

    def test_clone_delivery_box_follows_the_servers_clone_delivery_record(self):
        self.run_js(r'''
const capabilities=fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-tts-capabilities.js'),'utf8');
run(capabilities);
element('tts-mode').value='external';
const rows=[{...chunk(0),instruct:'Softly.',clone_ignores_delivery:true}];
let delivery={mode:'supported'};
ctx.API.get=async path=>path==='/api/tts/external-clone-delivery'?delivery:rows;
async function show(state){
 delivery=state;
 await ctx.loadTtsExternalCloneDeliveryState();
 await ctx.loadChunks(true);
 return body.innerHTML;
}
run("setTtsSavedMode('external');");
// A report left in the page by an old Setup check is not what the box reads.
run("ttsExternalCapabilitiesReport={operations:{clone:{status:'unsupported',features:{design_preview:false,per_line_instruct:false,speaker_name:false}}}}");
let html=await show({mode:'supported'});
assert(html.includes('Softly.'));
assert(!/<textarea id="chunk-instruct-0"[^>]*(?:disabled|readonly)/.test(html));
assert(!html.includes('The saved server'));
assert(!html.includes('Only some saved servers'));
assert(!html.includes('Clone voices ignore per-line delivery instructions.'));
assert.equal(ctx.getTtsExternalCloneDeliveryMode(),'supported');
assert.equal(ctx.ttsExternalCloneSupportsInstruct(),true);
html=await show({mode:'unsupported'});
assert(html.includes('The saved server does not accept clone delivery instructions.'));
assert(/<textarea id="chunk-instruct-0"[^>]*disabled/.test(html));
// Unchecked, partial, a failed or malformed answer: editable, and never "cannot send".
for(const [state,text] of [[{mode:'unchecked'},'The saved server has not been checked yet.'],
                           [{mode:'partial'},'Only some saved servers accept clone delivery instructions.'],
                           [{mode:'yes'},'The saved server has not been checked yet.'],
                           [null,'The saved server has not been checked yet.']]){
 html=await show(state);
 assert(html.includes(text),JSON.stringify(state));
 assert(!/<textarea id="chunk-instruct-0"[^>]*disabled/.test(html),JSON.stringify(state));
 assert(!html.includes('This build cannot send'),JSON.stringify(state));
}
html=await show({mode:'unsupported'});
element('tts-mode').value='local';
await ctx.loadChunks(true);
html=body.innerHTML;
// An unsaved form edit keeps the saved server's state.
assert(html.includes('The saved server does not accept clone delivery instructions.'));
assert(/<textarea id="chunk-instruct-0"[^>]*disabled/.test(html));
run("setTtsSavedMode('local');");
await ctx.loadChunks(true);
html=body.innerHTML;
assert(html.includes('Clone voices ignore per-line delivery instructions.'));
assert(!/<textarea id="chunk-instruct-0"[^>]*(?:disabled|readonly)/.test(html));
''')

    def test_delivery_box_refreshes_after_batch_and_single_chunk_render_finish(self):
        """#3392: editor sends exactly one delivery-box request per render completion."""
        self.run_js(r'''
const capabilities=fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-tts-capabilities.js'),'utf8');
run(capabilities);
element('tts-mode').value='external';
let delivery={mode:'supported'}, rows=[{...chunk(0,'pending'),instruct:'Softly.',clone_ignores_delivery:true}];
let activeToken='token-A';
const gets=[];
ctx.API.get=async path=>{
 gets.push(path);
 if(path==='/api/tts/external-clone-delivery'){return delivery;}
 return {book_token:activeToken,revision:'rev-'+JSON.stringify(rows)+'-'+activeToken,full:true,total:rows.length,running_count:rows.filter(r=>r.status==='generating').length,changed_ids:rows.map(r=>r.id),chunks:rows};
};
let postImpl=async()=>({total_chunks:1,workers:1});
ctx.API.post=async(...args)=>postImpl(...args);
run("setTtsSavedMode('external');");
await turn();
assert.equal(ctx.getTtsExternalCloneDeliveryMode(),'supported');
await ctx.loadChunks(true);
// Batch render: polls during isRenderingAll send 0 delivery requests; onDone sends exactly 1 and clears the pending flag.
let pollOpts=null;
Object.assign(ctx,{
 showToast(){},showActionError(a,e){if(a!=='Failed to start generation'){throw e;}},cancelRender(){run('isRenderingAll=false;');},
 getBatchOutcome:()=>({complete:true,completed:1,failed:0,cancelled:0,unfinished:0}),
 runDriftCheck(){},refreshEditorChapterMap(){},
 ensureEditorRenderSnapshot:async()=>rows,
 isChunkPendingRender:c=>c.status!=='done'&&!!c.text?.trim(),
 chunkStatusLabel:s=>s,
 _startPolling:(_k,_f,opts)=>{pollOpts=opts;},
});
const batchStart=source.indexOf('async function _runBatchRender(');
run(source.slice(batchStart,source.indexOf('window.renderAll =',batchStart)));
const deliveryGets=()=>gets.filter(p=>p==='/api/tts/external-clone-delivery');
gets.length=0;
delivery={mode:'unsupported'};
ctx._pendingSingleChunkDeliveryRefresh={book:'A',token:'token-A'};
assert.equal(await ctx._runBatchRender('/api/generate_batch',false,{label:'batch',describeStart:()=>''}),true);
assert(pollOpts && typeof pollOpts.onDone==='function');
// Simulate batch polls with a generating -> done transition while isRenderingAll is true.
rows=[{...chunk(0,'generating'),instruct:'Softly.',clone_ignores_delivery:true}];
await ctx.loadChunks(false);
rows=[{...chunk(0,'done'),instruct:'Softly.',clone_ignores_delivery:true}];
await ctx.loadChunks(false);
await turn();
assert.deepEqual(deliveryGets(),[]);
await pollOpts.onDone({audio:{running:false},chunks:[{...rows[0],status:'done'}]});
await turn();
assert.deepEqual(deliveryGets(),['/api/tts/external-clone-delivery']);
assert.equal(ctx._pendingSingleChunkDeliveryRefresh,null);
assert.equal(ctx.getTtsExternalCloneDeliveryMode(),'unsupported');
// Following loads after batch completion send no extra delivery requests.
gets.length=0;
await ctx.loadChunks(false);
await ctx.loadChunks(true);
await turn();
assert.deepEqual(deliveryGets(),[]);
// Batch onDone after a book switch still refreshes the per-server delivery state once and clears the pending flag.
gets.length=0;
rows=[{...chunk(0,'pending'),instruct:'Softly.',clone_ignores_delivery:true}];
delivery={mode:'supported'};
ctx._pendingSingleChunkDeliveryRefresh={book:'A',token:'token-A'};
assert.equal(await ctx._runBatchRender('/api/generate_batch',false,{label:'batch',describeStart:()=>''}),true);
run("currentBookFilename='B';");
activeToken='token-B';
await pollOpts.onDone({audio:{running:false},chunks:[{...rows[0],status:'done'}]});
await turn();
assert.deepEqual(deliveryGets(),['/api/tts/external-clone-delivery']);
assert.equal(ctx._pendingSingleChunkDeliveryRefresh,null);
assert.equal(ctx.getTtsExternalCloneDeliveryMode(),'supported');
run("currentBookFilename='A';");
activeToken='token-A';
await ctx.loadChunks(true);
// Single-chunk render completion (generating -> done transition): exactly 1 request total.
rows=[{...chunk(0,'generating'),instruct:'Softly.',clone_ignores_delivery:true}];
await ctx.loadChunks(true);
gets.length=0;
delivery={mode:'unsupported'};
await ctx.loadChunks(false);
await ctx.loadChunks(false);
assert.deepEqual(deliveryGets(),[]);
rows=[{...chunk(0,'done'),instruct:'Softly.',clone_ignores_delivery:true}];
await ctx.loadChunks(false);
await turn();
assert.deepEqual(deliveryGets(),['/api/tts/external-clone-delivery']);
assert.equal(ctx.getTtsExternalCloneDeliveryMode(),'unsupported');
await ctx.loadChunks(false);
await ctx.loadChunks(true);
await turn();
assert.deepEqual(deliveryGets(),['/api/tts/external-clone-delivery']);
// Fast single-chunk render finishing before first poll sees generating: exactly 1 request total.
const genStart=source.indexOf('const pendingChunkGenerations =');
run(source.slice(genStart,source.indexOf('window.cancelRender =',genStart)));
Object.assign(ctx,{captureChunkMutation:()=>({query:'expected_book_token=token-A',bookToken:'token-A',isCurrent:()=>true}),saveRowEdits:async()=>{}});
gets.length=0;
delivery={mode:'supported'};
rows=[{...chunk(0,'done'),instruct:'Softly.',clone_ignores_delivery:true}];
await ctx.generateChunk(0);
assert.deepEqual(ctx._pendingSingleChunkDeliveryRefresh,{book:'A',token:'token-A'});
await ctx.loadChunks(true);
await turn();
assert.deepEqual(deliveryGets(),['/api/tts/external-clone-delivery']);
assert.equal(ctx._pendingSingleChunkDeliveryRefresh,null);
assert.equal(ctx.getTtsExternalCloneDeliveryMode(),'supported');
await ctx.loadChunks(false);
await ctx.loadChunks(true);
await turn();
assert.deepEqual(deliveryGets(),['/api/tts/external-clone-delivery']);
// Failed generateChunk POST must not set the pending flag or send a delivery request on catch loadChunks(true).
gets.length=0;
postImpl=async()=>{throw new Error('boom');};
await ctx.generateChunk(0);
await turn();
assert.equal(ctx._pendingSingleChunkDeliveryRefresh,null);
assert.deepEqual(deliveryGets(),[]);
postImpl=async()=>({total_chunks:1,workers:1});
// Book switch with same filename but new book_token must not refresh early (kills token-only bypass).
rows=[{...chunk(0,'generating'),instruct:'Softly.',clone_ignores_delivery:true}];
await ctx.loadChunks(true);
await ctx.generateChunk(0);
assert.deepEqual(ctx._pendingSingleChunkDeliveryRefresh,{book:'A',token:'token-A'});
gets.length=0;
activeToken='token-A2';
rows=[{...chunk(0,'done'),uid:'a2-0',instruct:'Softly.',clone_ignores_delivery:true}];
await ctx.loadChunks(true);
await turn();
assert.deepEqual(deliveryGets(),[]);
assert.deepEqual(ctx._pendingSingleChunkDeliveryRefresh,{book:'A',token:'token-A'});
// Book switch with same book_token but new filename must not refresh early (kills filename-only bypass).
activeToken='token-A';
run("currentBookFilename='B';");
rows=[{...chunk(0,'done'),uid:'b-0',instruct:'Softly.',clone_ignores_delivery:true}];
await ctx.loadChunks(true);
await turn();
assert.deepEqual(deliveryGets(),[]);
assert.deepEqual(ctx._pendingSingleChunkDeliveryRefresh,{book:'A',token:'token-A'});
// Book switch while single chunk is still generating on book A: no early refresh on book B (first or second load).
delivery={mode:'unsupported'};
activeToken='token-B';
rows=[{...chunk(0,'done'),uid:'b-0',instruct:'Softly.',clone_ignores_delivery:true}];
await ctx.loadChunks(true);
await ctx.loadChunks(false);
await turn();
assert.deepEqual(deliveryGets(),[]);
assert.deepEqual(ctx._pendingSingleChunkDeliveryRefresh,{book:'A',token:'token-A'});
// Returning to book A while still generating keeps waiting; finishing refreshes exactly once.
run("currentBookFilename='A';");
activeToken='token-A';
rows=[{...chunk(0,'generating'),instruct:'Softly.',clone_ignores_delivery:true}];
await ctx.loadChunks(true);
await turn();
assert.deepEqual(deliveryGets(),[]);
assert.deepEqual(ctx._pendingSingleChunkDeliveryRefresh,{book:'A',token:'token-A'});
rows=[{...chunk(0,'done'),instruct:'Softly.',clone_ignores_delivery:true}];
await ctx.loadChunks(false);
await turn();
assert.deepEqual(deliveryGets(),['/api/tts/external-clone-delivery']);
assert.equal(ctx._pendingSingleChunkDeliveryRefresh,null);
assert.equal(ctx.getTtsExternalCloneDeliveryMode(),'unsupported');
// Returning to book A after it finished while viewing book B refreshes immediately on the first A load.
await ctx.generateChunk(0);
gets.length=0;
delivery={mode:'supported'};
run("currentBookFilename='B';");
activeToken='token-B';
rows=[{...chunk(0,'done'),uid:'b-0',instruct:'Softly.',clone_ignores_delivery:true}];
await ctx.loadChunks(true);
assert.deepEqual(deliveryGets(),[]);
run("currentBookFilename='A';");
activeToken='token-A';
rows=[{...chunk(0,'done'),instruct:'Softly.',clone_ignores_delivery:true}];
await ctx.loadChunks(true);
await turn();
assert.deepEqual(deliveryGets(),['/api/tts/external-clone-delivery']);
assert.equal(ctx._pendingSingleChunkDeliveryRefresh,null);
assert.equal(ctx.getTtsExternalCloneDeliveryMode(),'supported');
// Local mode does not fetch delivery state after a render finishes, and still clears the flag.
gets.length=0;
run("setTtsSavedMode('local');");
ctx._pendingSingleChunkDeliveryRefresh={book:'A',token:'token-A'};
rows=[{...chunk(0,'generating'),instruct:'Softly.',clone_ignores_delivery:true}];
await ctx.loadChunks(true);
rows=[{...chunk(0,'done'),instruct:'Softly.',clone_ignores_delivery:true}];
await ctx.loadChunks(true);
await turn();
assert.deepEqual(deliveryGets(),[]);
assert.equal(ctx._pendingSingleChunkDeliveryRefresh,null);
''')

    def test_generate_chunk_captures_book_and_token_before_first_await(self):
        """#3469: generateChunk must read both book filename and token before its first await."""
        self.run_js(r'''
const genStart=source.indexOf('const pendingChunkGenerations =');
run(source.slice(genStart,source.indexOf('window.cancelRender =',genStart)));
let liveToken='token-A', posts=[], errors=[];
Object.assign(ctx,{
 showToast(){},
 showActionError(a,e){errors.push([a,e?.message || String(e)]);},
 loadChunks:async()=>{},
 setTimeout:()=>1,
});
ctx.API.post=async(url)=>{posts.push(url); return {total_chunks:1,workers:1};};

// Case 1: book and token switch while saveRowEdits awaits -> must abort without POSTing.
run("currentBookFilename='A';");
liveToken='token-A';
posts=[]; errors=[];
ctx._pendingSingleChunkDeliveryRefresh=null;
ctx.captureChunkMutation=()=>{
 const snappedBook=run('currentBookFilename');
 const snappedToken=liveToken;
 return {
  query:'expected_book_token='+snappedToken,
  bookToken:snappedToken,
  isCurrent:()=>snappedBook===run('currentBookFilename')&&snappedToken===liveToken,
 };
};
ctx.saveRowEdits=async()=>{run("currentBookFilename='B';"); liveToken='token-B';};
await ctx.generateChunk(0);
assert.equal(errors.length,1);
assert.match(errors[0][1],/Active book changed/);
assert.deepEqual(posts,[]);
assert.equal(ctx._pendingSingleChunkDeliveryRefresh,null);

// Case 2: isolate book/token capture before await saveRowEdits(id) and await API.post(...).
// Keep isCurrent() true so execution reaches API.post and _pendingSingleChunkDeliveryRefresh.
run("currentBookFilename='A';");
liveToken='token-A';
posts=[]; errors=[];
ctx._pendingSingleChunkDeliveryRefresh=null;
ctx.captureChunkMutation=()=>{
 const snappedToken=liveToken;
 return {
  query:'expected_book_token='+snappedToken,
  bookToken:snappedToken,
  isCurrent:()=>true,
 };
};
ctx.saveRowEdits=async()=>{run("currentBookFilename='B';"); liveToken='token-B';};
ctx.API.post=async(url)=>{
 posts.push(url);
 run("currentBookFilename='C';");
 liveToken='token-C';
 return {total_chunks:1,workers:1};
};
await ctx.generateChunk(0);
assert.deepEqual(errors,[]);
assert.deepEqual(posts,['/api/chunks/0/generate?expected_book_token=token-A']);
assert.deepEqual(ctx._pendingSingleChunkDeliveryRefresh,{book:'A',token:'token-A'});

// Case 3: realistic isCurrent() when book and token switch only during API.post.
run("currentBookFilename='A';");
liveToken='token-A';
posts=[]; errors=[];
ctx._pendingSingleChunkDeliveryRefresh=null;
ctx.captureChunkMutation=()=>{
 const snappedBook=run('currentBookFilename');
 const snappedToken=liveToken;
 return {
  query:'expected_book_token='+snappedToken,
  bookToken:snappedToken,
  isCurrent:()=>snappedBook===run('currentBookFilename')&&snappedToken===liveToken,
 };
};
ctx.saveRowEdits=async()=>{};
await ctx.generateChunk(0);
assert.deepEqual(errors,[]);
assert.deepEqual(posts,['/api/chunks/0/generate?expected_book_token=token-A']);
assert.deepEqual(ctx._pendingSingleChunkDeliveryRefresh,{book:'A',token:'token-A'});
''')

    def test_full_playback_refresh_uses_mounted_rows_and_filters_only_changed_drift(self):
        self.run_js(r'''
const start = source.indexOf('function updateChunkRow(');
run(source.slice(start, source.indexOf('function ensureChunkRefresh(', start)));
run(source.slice(source.indexOf('function applyDriftFilter('), source.indexOf('async function runDriftCheck(')));
const initial=[chunk(0),chunk(1)];
let snapshot=initial;
ctx.API.get=async()=>snapshot;
await ctx.loadChunks(true);
const mounted=body.children.slice();
const badge={classList:{remove(){}},insertAdjacentHTML(){}};
const driftBadges=[null,null], notes=[], fields=[];
for(const [i,row] of mounted.entries()){
    const note={id:'chunk-delivery-note-'+i,innerHTML:'',hasChildNodes(){return !!this.innerHTML;}};
    const field=element('chunk-instruct-'+i);
    notes.push(note); fields.push(field);
    row.style={display:'none'}; row.classList={toggle(){}};
    row.querySelector=s=>({'.chunk-delivery-note':note,'.chunk-instruct':field,select:{value:'Narrator'},
        '.badge':badge,'.drift-badge':driftBadges[i]}[s]||null);
}
ctx.document.querySelector=()=>{throw Error('mounted rows must be used directly');};
let globalFilters=0, general=0;
ctx.applyDriftFilter=()=>{globalFilters++;};
const update=ctx.updateChunkRow;
ctx.updateChunkRow=(...args)=>{general++;return update(...args);};
element('chk-drift-only').checked=true;
playing=true;
run('chunkSnapshotRevision=null');
snapshot={full:true,revision:'voice',total:2,changed_ids:[0,1],
    chunks:initial.map(row=>({...row,clone_ignores_delivery:true}))};
await ctx.loadChunks();
assert.equal(general,0);assert.equal(globalFilters,0);
assert(notes.every(note=>note.hasChildNodes()));
assert(fields.every((field,i)=>field.getAttribute('aria-describedby')===notes[i].id));
// Removing the warning coincides with two normal status changes. One gains a drift badge.
badge.insertAdjacentHTML=(where,html)=>{if(html){driftBadges[1]={};}};
ctx._driftBadge=chunk=>chunk.drift?.flagged?'drift':'';
snapshot={...snapshot,revision:'mixed',chunks:[{...initial[0],status:'error'},
    {...initial[1],status:'done',audio_path:'wave.wav',drift:{flagged:true}}]};
await ctx.loadChunks();
assert.equal(general,2);assert.equal(globalFilters,0);assert(notes.every(note=>!note.hasChildNodes()));
assert.equal(mounted[0].style.display,'none');assert.equal(mounted[1].style.display,'');
assert(mounted.every((row,i)=>row===body.children[i]));
''')

    def test_recorded_book_shows_loading_and_defers_native_players(self):
        self.run_js(r'''
const status=element('chunk-load-status'),gate=deferred(),rows=Array.from({length:61},(_,i)=>
    ({...chunk(i,'done'),audio_path:'voice lines/'+i+'.wav',audio_revision:'take #'+i}));
ctx.API.get=()=>gate.promise;
let yielded=false,filtered=0;
ctx.applyDriftFilter=()=>{filtered=body.children.length;};
ctx.scheduler={yield:async()=>{
    yielded=true;
    element('chk-drift-only').checked=true;
    assert.match(status.innerHTML,/Loading chunks/);
    assert(body.children.length>0&&body.children.length<rows.length);
    assert(body.innerHTML.includes('line 0'));
    assert(!body.innerHTML.includes('<audio'));
    await turn();
}};
const loading=ctx.loadChunks();
assert.match(status.innerHTML,/Loading chunks/);
gate.resolve(rows);
await loading;
assert.deepEqual(errors,[]);assert(yielded);assert.equal(status.innerHTML,'');
assert.equal(filtered,rows.length,'apply the active filter to later batches too');
assert.deepStrictEqual(ids(),rows.map(r=>String(r.id)));
assert.deepStrictEqual([...body.innerHTML.matchAll(/<tbody class="chunk-batch" style="--lines:(\d+)"/g)].map(m=>+m[1]),[20,20,20,1]);
assert.equal((body.innerHTML.match(/data-src="/g)||[]).length,rows.length);
assert(body.innerHTML.includes('/voice%20lines/60.wav?t=take%20%2360'));
assert(!body.innerHTML.includes('<audio'));
for(const [tag] of body.innerHTML.matchAll(/<button class="chunk-action-btn[^>]*>/g)){
    assert(tag.includes('aria-label='),tag);
}
''')

    def test_editor_scroll_releases_only_unused_players_and_keeps_updated_sources(self):
        self.run_js(r'''
let enter, timer, locale = 'en';
function flush(){if(timer){const run=timer;timer=null;run();}}
const observed=new Set();
ctx.IntersectionObserver=class {
    constructor(fn){enter=(target,isIntersecting,settle=true)=>{fn([{target,isIntersecting}]);if(settle){flush();}};}
    observe(target){observed.add(target);}
    unobserve(target){observed.delete(target);}
};
// Install the real observer in a separate context to exercise its callbacks.
const view={window:{},IntersectionObserver:ctx.IntersectionObserver, document:{createElement:tag=>player(tag)},
    applyUiCatalog(button){button.locale=locale;},
    setTimeout(fn){timer=fn;return 1;},clearTimeout(){timer=null;}};
function player(tag){
    return {tagName:tag.toUpperCase(),dataset:{},style:{},paused:true,readyState:0,isConnected:true,
        setAttribute(name,value){this[name]=value;},getAttribute(name){return this[name];},
        replaceWith(next){assert.strictEqual(this,current);this.isConnected=false;next.isConnected=true;current=next;}};
}
vm.runInNewContext(source.slice(source.indexOf('window._chunkPlayerObserver ='),source.indexOf('let isRenderingAll =')),view);
const button=player('button');let current=button;
button.dataset={id:'17',src:'/first.wav?t=1'};
enter(button,true,false);
assert.strictEqual(current,button);
enter(button,false);
assert.strictEqual(current,button,'a passing row must not create a player');
enter(button,true);
const audio=current;
assert.equal(audio.tagName,'AUDIO');assert(audio.controls);assert.equal(audio.preload,'none');
assert.equal(audio.src,button.dataset.src);assert.equal(audio.onplay,'stopOthers(17)');
assert.equal(audio.dataset.id,'17');assert.deepEqual([...observed],[audio]);
audio.src='/next.wav?t=2';
view.document.activeElement=audio;enter(audio,false);assert.strictEqual(current,audio);
view.document.activeElement=null;audio.paused=false;enter(audio,false);assert.strictEqual(current,audio);
locale='ja';
audio.paused=true;enter(audio,false);assert.strictEqual(current,button);
assert.equal(button.locale,'ja','a remounted button keeps the current language');
assert.deepEqual([...observed],[button]);
enter(button,true);assert.equal(current.src,'/next.wav?t=2');
current.preload='metadata';enter(current,false);assert.equal(current.tagName,'AUDIO');
enter(button,true);assert.equal(current.tagName,'AUDIO','ignore a detached observer target');
''')

    def test_large_snapshot_yields_and_preserves_exact_all_row_scope(self):
        self.run_js(r'''
const batches=[];ctx.scheduler={yield:async()=>{assert.strictEqual(body.inert,true);assert.strictEqual(body.getAttribute('aria-busy'),'true');batches.push(ids().length);await turn();}};
ctx.API.get=async()=>Array.from({length:100},(_,index)=>chunk(index));
await ctx.ensureChunkRefresh(true);
assert.deepStrictEqual(ids(),Array.from({length:100},(_,index)=>String(index)));
assert.deepStrictEqual(batches,[20,40,60,80]);
assert.strictEqual(run('cachedChunks.length'),100);
assert.strictEqual(body.getAttribute('aria-busy'),'false');assert.strictEqual(body.inert,false);
''')

    def test_book_switch_during_yield_stops_old_row_publication(self):
        self.run_js(r'''
ctx.scheduler={yield:async()=>{ctx.currentBookFilename='B';await turn();}};
ctx.API.get=async()=>Array.from({length:100},(_,index)=>chunk(index));
await ctx.ensureChunkRefresh(true);
assert.strictEqual(ids().length,20);
assert.strictEqual(body.getAttribute('aria-busy'),'false');assert.strictEqual(body.inert,false);
assert.notStrictEqual(run('chunkSnapshotBook'),ctx.currentBookFilename);
''')

    def test_progress_value_text_does_not_depend_on_layout_text_readback(self):
        self.run_js(r'''
const progress=element('full-progress-bar');let written='';
Object.defineProperty(progress,'innerText',{get:()=>'',set:value=>{written=value;}});
ctx.API.get=async()=>[chunk(0),chunk(1)];await ctx.loadChunks(true);
assert.equal(written,'Rendered 0 of 2 lines');assert.equal(progress.ariaValueText,'Rendered 0 of 2 lines (0%)');
// The visible label and the spoken value are the same fact, and the fill's
// width is the fraction - neither is read back from layout text.
assert.equal(progress.style.width,'0%');
''')

    def test_rendered_text_delivery_and_pause_names_identify_each_line(self):
        self.run_js(r'''
ctx.API.get=async()=>[chunk(0),chunk(7)];await ctx.loadChunks(true);
for(const line of [1,8]){
 assert(body.innerHTML.includes('<label class="visually-hidden" for="chunk-text-'+(line-1)+'">Text for line '+line+'</label>'));
 assert(body.innerHTML.includes('<textarea id="chunk-text-'+(line-1)+'"'));
 assert(body.innerHTML.includes('<label class="visually-hidden" for="chunk-instruct-'+(line-1)+'">Delivery instruction for line '+line+'</label>'));
 assert(body.innerHTML.includes('<textarea id="chunk-instruct-'+(line-1)+'"'));
 assert(body.innerHTML.includes('<label class="visually-hidden" for="chunk-pause-after-'+(line-1)+'">Pause after line '+line+' (milliseconds)</label>'));
 assert(body.innerHTML.includes('<input id="chunk-pause-after-'+(line-1)+'" type="number"'));
}
''')

    def test_progress_tracks_full_delta_playback_and_empty_snapshots(self):
        self.run_js(r'''
const progress=element('full-progress-bar');let snapshot=[chunk(0,'done'),chunk(1),chunk(2)];
ctx.API.get=async()=>snapshot;await ctx.loadChunks(true);assert.equal(progress.ariaValueNow,'33');assert.equal(progress.ariaValueText,'Rendered 1 of 3 lines (33%)');assert.equal(progress.ariaBusy,'false');
snapshot=[chunk(0,'done'),chunk(1,'done'),chunk(2)];await ctx.loadChunks();assert.equal(progress.ariaValueNow,'67');
playing=true;snapshot=snapshot.map(row=>({...row,status:'done'}));await ctx.loadChunks();assert.equal(progress.ariaValueNow,'100');
playing=false;snapshot=[];await ctx.loadChunks();assert.equal(progress.ariaValueNow,'0');assert.equal(progress.style.width,'0%');assert.equal(progress.innerText,'Rendered 0 of 0 lines');
''')

    def test_speaker_save_during_poll_rechecks_the_new_voice(self):
        self.run_js(r'''
const helper = source.indexOf('function renderChunkDeliveryNote(');
run(source.slice(helper, source.indexOf('function ensureChunkRefresh(', helper)));
run(source.slice(source.indexOf('const pendingChunkEdits ='), source.indexOf('async function flushChunkEdits()')));
const before = {...chunk(0), speaker: 'Ana', instruct: 'Softly.', clone_ignores_delivery: true};
const after = {...chunk(0), speaker: 'Ben', instruct: 'Softly.'};
ctx.API.get = async () => [before];
await ctx.ensureChunkRefresh();
const row = body.children[0];
row.querySelector = () => null;
row.classList = {add(){}, remove(){}};
ctx.document.querySelector = () => row;
const held = deferred(); let reads = 0;
ctx.API.get = async () => ++reads === 1 ? held.promise
    : {revision:'after-save', full:true, total:1, changed_ids:[0], chunks:[after]};
ctx.API.post = async () => ({...after, clone_ignores_delivery: false});
const polling = ctx.ensureChunkRefresh(true);
await turn();
await ctx.applyChunkEdits(0, {speaker: 'Ben'});
held.resolve([before]);
await polling;
assert.equal(reads, 2);
assert.equal(run('cachedChunks[0].speaker'), 'Ben');
assert(!body.innerHTML.includes('Clone voices ignore per-line delivery instructions.'));
assert(body.innerHTML.includes('Softly.'));
''')

    def test_full_and_delta_reads_overtaken_by_guarded_edits_share_one_fresh_snapshot(self):
        self.run_js(r'''
run(source.slice(source.indexOf('const pendingChunkEdits ='), source.indexOf('async function flushChunkEdits()')));
ctx.document.querySelector = selector => body.children.find(row => selector.includes('data-id="' + row.dataset.id + '"'));
for (const [full, field] of [[true, 'instruct'], [false, 'text']]) {
    const recorded = {...chunk(0, 'done'), instruct: 'Old delivery', audio_path: 'synthetic.wav'};
    const other = chunk(1);
    const reply = (rows, revision, full) => ({full, revision, total: 2, changed_ids: rows.map(row => row.id), chunks: rows});
    ctx.API.get = async () => reply([recorded, other], 'original', true);
    await ctx.ensureChunkRefresh(true);
    const saved = {...recorded, [field]: 'Saved replacement', status: 'pending', audio_path: null};
    const savedOther = {...other, instruct: 'Another saved value'};
    ctx.API.post = async url => url.includes('/0?') ? saved : savedOther;
    const held = deferred(), latest = deferred(), urls = [];
    ctx.API.get = url => { urls.push(url); return urls.length === 1 ? held.promise : latest.promise; };
    const reading = ctx.ensureChunkRefresh(full);
    await Promise.all([ctx.applyChunkEdits(0, {[field]: saved[field]}), ctx.applyChunkEdits(1, {instruct: savedOther.instruct})]);
    const drawn = draws, painted = updates.length;
    const waiting = ctx.ensureChunkRefresh();
    assert.strictEqual(waiting, reading);
    held.resolve(reply(full ? [recorded, other] : [recorded], 'z-older', full));
    await turn();
    assert.deepStrictEqual(urls, [full ? '/api/chunks/status' : '/api/chunks/status?revision=original', '/api/chunks/status']);
    assert.strictEqual(draws, drawn);
    assert.strictEqual(updates.length, painted);
    assert.strictEqual(run('chunkSnapshotRevision'), null);
    assert.strictEqual(run('cachedChunks[0]')[field], saved[field]);
    assert.strictEqual(run('cachedChunks[0].audio_path'), null);
    assert.strictEqual(run('cachedChunks[0].status'), 'pending');
    latest.resolve(reply([saved, savedOther], 'a-newer', true));
    await waiting;
    assert.strictEqual(urls.length, 2);
    assert.strictEqual(run('chunkSnapshotRevision'), 'a-newer');
    assert.strictEqual(run('chunkRefreshPromise'), null);
    assert(!body.innerHTML.includes('synthetic.wav'));
    assert(body.innerHTML.includes('Saved replacement'));
}
''')

    def test_older_cast_poll_cannot_repaint_or_refuse_a_newer_refresh(self):
        self.run_js(r'''
const review = fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]), 'app-editor-review.js'), 'utf8');
run(review.slice(review.indexOf('window._editorVoiceChangeEpoch ='), review.indexOf('const editorReviewRows =')));
ctx.currentTabName = 'editor';
const row = chunk(0);
for (const refused of [false, true]) {
    ctx.API.get = async () => [row];
    await ctx.ensureChunkRefresh(true);
    const held = deferred(), fresh = deferred();
    let reads = 0;
    ctx.API.get = () => ++reads === 1 ? held.promise : fresh.promise;
    const refresh = ctx.ensureChunkRefresh(true);
    // Two confirmed cast changes can return to the original content digest.
    ctx.refreshEditorForVoiceChange();
    ctx.refreshEditorForVoiceChange();
    const newCastRefresh = ctx.ensureChunkRefresh();
    const before = draws;
    if (refused) { held.reject(Error('Older read was refused')); }
    else { held.resolve([{...row, clone_ignores_delivery: true}]); }
    await turn();
    assert.strictEqual(draws, before);
    assert.strictEqual(reads, 2);
    fresh.resolve([row]);
    await Promise.all([newCastRefresh, refresh]);
    assert(!body.innerHTML.includes('Clone voices ignore per-line delivery instructions.'));
    assert.strictEqual(reads, 2);
}
''')

    def test_guarded_save_during_yield_keeps_live_rows_until_replacement_is_current(self):
        self.run_js(r'''
run(source.slice(source.indexOf('const pendingChunkEdits ='), source.indexOf('async function flushChunkEdits()')));
ctx.document.querySelector = selector => body.children.find(row => selector.includes('data-id="' + row.dataset.id + '"'));
ctx.scheduler = {yield: turn};
ctx.document.createDocumentFragment = () => ({parts: [], append(value) { this.parts.push(value); }});
ctx.document.createRange = () => ({selectNodeContents(node) { assert.strictEqual(node, body); }, createContextualFragment: html => html});
const committed = [];
body.replaceChildren = (header,fragment) => { assert.strictEqual(header,body.tHead);body.innerHTML = fragment?.parts.join('')||''; if(fragment){committed.push(body.innerHTML);} };
const rows = Array.from({length: 45}, (_, i) => chunk(i));
rows[0] = {...rows[0], status: 'done', audio_path: 'discarded.wav'};
ctx.API.get = async () => rows;
await ctx.ensureChunkRefresh();
const mounted = body.children[0], saved = {...rows[0], text: 'Current text', status: 'pending', audio_path: null};
const halfway = deferred(), resume = deferred();
let reads = 0;
ctx.API.get = async () => ++reads === 1 ? rows : [saved, ...rows.slice(1)];
ctx.scheduler.yield = async () => { halfway.resolve(); await resume.promise; };
const refresh = ctx.ensureChunkRefresh(true);
await halfway.promise;
assert.strictEqual(body.children[0], mounted);
ctx.API.post = async () => saved;
await ctx.applyChunkEdits(0, {text: saved.text});
resume.resolve();
await refresh;
assert.strictEqual(reads, 2);
assert.strictEqual(committed.length, 1);
assert(!committed[0].includes('discarded.wav'));
assert(committed[0].includes('Current text'));
assert.strictEqual(run('cachedChunks[0].audio_path'), null);
''')

    def test_cancel_reconciles_optimistic_rows_without_forcing_redraw_or_losing_controls(self):
        self.run_js(r'''
const updateStart=source.indexOf('function updateChunkRow(');run(source.slice(updateStart,source.indexOf('function ensureChunkRefresh(',updateStart)));
const cancelStart=source.indexOf('window.cancelRender =');run(source.slice(cancelStart,source.indexOf('window.startRender =',cancelStart)));
const batchStart=source.indexOf('async function _runBatchRender(');run(source.slice(batchStart,source.indexOf('window.renderAll =',batchStart)));
const server=[{...chunk(1),uid:'one'},{...chunk(2),uid:'two'}];ctx.API.get=async url=>({revision:'v1',full:!url.includes('?revision='),total:2,running_count:0,changed_ids:[],chunks:url.includes('?revision=')?[]:server});await ctx.loadChunks(true);
const rows=body.children;for(const row of rows){const set=new Set();row.classList={add:k=>set.add(k),remove:k=>set.delete(k),contains:k=>set.has(k),toggle(k,on){if(on){set.add(k);}else{set.delete(k);}}};row.badge={innerText:'pending',insertAdjacentHTML(){}};row.draft={value:'Unsubmitted draft'};const action={querySelector:selector=>selector==='button'?{}:null};row.querySelector=selector=>selector==='.badge'?row.badge:selector==='.chunk-actions'?action:null;}
ctx.applyRowDriftFilter=()=>{};ctx.document.querySelector=selector=>rows.find(row=>selector.includes('data-id="'+row.dataset.id+'"'))||null;
ctx.document.querySelectorAll=selector=>selector==='#chunks-table-body tr.table-info'?rows.filter(row=>row.classList.contains('table-info')):[];
ctx.ensureEditorRenderSnapshot=async()=>run('cachedChunks');ctx.API.post=async()=>({});ctx.showToast=()=>{};
let poll,stops=0;
ctx._startPolling=(key,fetch,options)=>{poll=options;return ()=>{stops++;};};
ctx.cancelTask=async(path,options)=>{assert.equal(path,'/api/cancel_audio');await options.onSuccess({status:'cancelling'});};
await ctx._runBatchRender('/fixture',false,{label:'fixture',describeStart:()=>''});assert(rows.every(row=>row.badge.innerText==='generating'&&row.classList.contains('table-info')));const count=draws;
await ctx.cancelRender();assert(rows.every(row=>row.badge.innerText==='pending'&&!row.classList.contains('table-info')));assert.strictEqual(draws,count);assert.strictEqual(body.children,rows);assert(rows.every(row=>row.draft.value==='Unsubmitted draft'));
assert.strictEqual(stops,1);
await poll.onDone({audio:{running:false},chunks:server});assert(rows.every(row=>row.badge.innerText==='pending'));assert(run('cachedChunks').every(row=>row.status==='pending'));
''')

    def test_batch_completion_uses_starting_book_and_row_uids(self):
        self.run_js(r'''
const bookStart=source.indexOf("let currentBookFilename = ''");run(source.slice(bookStart,source.indexOf('function getCurrentBookName(',bookStart)));
run(source.slice(source.indexOf('function getBatchOutcome('),source.indexOf('function pollReviewBatch()')));
const cancelStart=source.indexOf('window.cancelRender =');run(source.slice(cancelStart,source.indexOf('window.startRender =',cancelStart)));
const batchStart=source.indexOf('async function _runBatchRender(');run(source.slice(batchStart,source.indexOf('window.renderAll =',batchStart)));
const toasts=[],drifts=[];let poll;ctx.showToast=(text,tone)=>toasts.push({text,tone});ctx.runDriftCheck=rows=>drifts.push(Array.from(rows));ctx.showActionError=error=>{throw Error(error);};ctx.API.post=async()=>({});
ctx._startPolling=(key,fetch,options)=>{assert.equal(key,'render_batch');poll={fetch,...options};};
for(const change of ['book','uid','none']){
toasts.length=drifts.length=0;ctx.applyCurrentBookFilename('book-A.json');run("chunkSnapshotBook=currentBookFilename;chunkSnapshotBookToken='fixture-token';");ctx.ensureEditorRenderSnapshot=async()=>[1,2,3,4,5,6].map(id=>({...chunk(id),uid:'A-'+id}));
await ctx._runBatchRender('/fixture',false,{label:'fixture',describeStart:()=>''});assert(poll);
if(change==='book'){ctx.applyCurrentBookFilename('book-B.json');}
const finished=[1,2,3,4,5,6].map(id=>({...chunk(id,'done'),uid:(change==='none'?'A-':'B-')+id}));
await poll.onDone({audio:{running:false},chunks:finished});
if(change==='book'){assert.equal(drifts.length,0);assert(!toasts.some(row=>row.text.startsWith('Batch complete')));assert(toasts.some(row=>row.text.includes('previous book')));}
else if(change==='uid'){assert.equal(drifts.length,0);assert(toasts.some(row=>row.text.includes('0 succeeded')&&row.text.includes('6 unfinished')));}
else{assert.deepStrictEqual(drifts,[[1,2,3,4,5,6]]);assert.equal(toasts[0].text,'Batch complete: 6 succeeded, 0 failed, 0 cancelled, 0 unfinished');}
}
''')

    def test_expanded_completion_updates_generated_action_container_without_replacing_pause_label(self):
        self.run_js(r'''
const updateStart=source.indexOf('function updateChunkRow(');run(source.slice(updateStart,source.indexOf('function ensureChunkRefresh(',updateStart)));
const expandStart=source.indexOf('window.toggleChunkExpand =');run(source.slice(expandStart,source.indexOf('window.insertChunkAfter =',expandStart)));
ctx.applyRowDriftFilter=()=>{};ctx.generateChunk=()=>{};ctx.document.createElement=()=>({style:{}});
function classes(text){const set=new Set(text.split(/\s+/));return{contains:k=>set.has(k),add:k=>set.add(k),remove:k=>set.delete(k),toggle(k,force){const on=force===undefined?!set.has(k):force;if(on){set.add(k);}else{set.delete(k);}return on;}};}
for(const expanded of [false,true]){
ctx.API.get=async()=>({revision:'generating',full:true,total:1,changed_ids:[1],chunks:[{...chunk(1,'generating'),uid:'one',pause_after:500}]});await ctx.loadChunks(true);
const markup=body.innerHTML,pauseClass=markup.match(/class="(chunk-pause-row[^"]*)"/)[1],actionClass=markup.match(/<div class="([^"]*align-items-center gap-2[^"]*)"/)[1];
let pauseAudio=false,actionAudio='',progress={},button=null;const pauseLabel={textContent:'Pause after (ms):'};Object.defineProperty(pauseLabel,'outerHTML',{set:value=>{pauseAudio=value.includes('<audio');}});
const noAudio={};Object.defineProperty(noAudio,'outerHTML',{set:value=>{actionAudio=value;}});
const pause={classList:classes(pauseClass),querySelector:selector=>selector==='.text-muted'?pauseLabel:null};
const action={classList:classes(actionClass),querySelector:selector=>selector==='button'?button:selector==='.tp'?progress:selector==='.text-muted'?noAudio:null,replaceChild(newNode,oldNode){assert.strictEqual(oldNode,progress);button=newNode;progress=null;}};
const badge={insertAdjacentHTML(){}};const row={classList:classes('chunk-row'),querySelector(selector){if(selector==='.badge'){return badge;}if(selector==='.drift-badge'){return null;}return[pause,action].find(node=>node.classList.contains(selector.slice(1)))||null;},querySelectorAll(selector){return selector==='.chunk-pause-row'?[pause]:[];}};
ctx.document.querySelector=()=>row;if(expanded){ctx.toggleChunkExpand({closest:()=>row});assert(pause.classList.contains('d-flex'));}
assert(ctx.updateChunkRow({...chunk(1,'done'),uid:'one',audio_path:'synthetic.wav'}));assert.strictEqual(badge.innerText,'done');assert(button&&button.innerHTML.includes('Gen'));assert.strictEqual(progress,null);assert(actionAudio.includes('src="/synthetic.wav?t='));assert.strictEqual(pauseAudio,false);assert.strictEqual(pauseLabel.textContent,'Pause after (ms):');
}
''')

    def test_managed_refresh_does_not_paint_prior_book_response_while_new_read_waits(self):
        self.run_js(r'''
const bookStart=source.indexOf("let currentBookFilename = ''");run(source.slice(bookStart,source.indexOf('function getCurrentBookName(',bookStart)));
const reads=[];ctx.API.get=()=>{const gate=deferred();reads.push(gate);return gate.promise;};
const snapshot=book=>({revision:'revision-'+book,full:true,total:1,running_count:0,changed_ids:[1],chunks:[{...chunk(1),uid:'uid-'+book,text:'Synthetic text from '+book}]});
ctx.applyCurrentBookFilename('book-A.json');const a=ctx.ensureChunkRefresh(true);
ctx.applyCurrentBookFilename('book-B.json');const b=ctx.ensureChunkRefresh(true);assert.strictEqual(reads.length,1);assert.strictEqual(a,b);
reads[0].resolve(snapshot('A'));await turn();assert.strictEqual(reads.length,2);
assert(!body.innerHTML.includes('Synthetic text from A'));assert.strictEqual(run('cachedChunks.length'),0);assert.strictEqual(run('chunkSnapshotRevision'),null);
reads[1].resolve(snapshot('B'));await Promise.all([a,b]);assert(body.innerHTML.includes('Synthetic text from B'));assert.strictEqual(run('cachedChunks[0].uid'),'uid-B');assert.strictEqual(run('chunkSnapshotRevision'),'revision-B');
''')

    def test_forced_redraw_retains_only_same_chunk_and_audio(self):
        self.run_js(r'''let reply={revision:'v1',full:true,total:1,changed_ids:[1],chunks:[{...chunk(1,'done'),uid:'one',audio_path:'audio.wav'}]};ctx.API.get=async()=>reply;await ctx.loadChunks(true);
let replaced=0,plays=0,paused=0,metadata,removed=0;const player={dataset:{id:'1'},paused:false,ended:false,currentTime:8,isConnected:true,setAttribute:(key,value)=>{assert.equal(key,'onplay');assert.equal(value,'stopOthers(2)');},addEventListener:(event,fn)=>{assert.equal(event,'loadedmetadata');metadata=fn;},removeEventListener:()=>removed++,load:()=>{player.currentTime=0;metadata();},play:()=>{plays++;return Promise.resolve();},pause:()=>paused++};
ctx.document.querySelectorAll=()=>[player];body.querySelector=()=>({replaceWith:p=>{assert.equal(p,player);replaced++;player.currentTime=0;}});
reply={revision:'v2',full:true,total:1,changed_ids:[2],chunks:[{...chunk(2,'done'),text:'line 1',uid:'one',audio_path:'audio.wav'}]};await ctx.loadChunks(true);assert.equal(replaced,1);assert.equal(plays,1);assert.equal(player.currentTime,8);assert.equal(player.dataset.id,'2');
for(const change of ['uid','path','missing','book']){replaced=plays=0;run("cachedChunks=[{id:2,uid:'one',audio_path:'audio.wav'}]");reply={revision:'next',full:true,total:1,changed_ids:[2],chunks:[{...chunk(2,'done'),uid:change==='uid'?'other':'one',audio_path:change==='path'?'replacement.wav':change==='missing'?null:'audio.wav'}]};ctx.API.get=async()=>{if(change==='book'){ctx.currentBookFilename='B';}return reply;};ctx.currentBookFilename='A';await ctx.loadChunks(true);assert.equal(replaced,0,change);assert.equal(plays,0,change);}
''')

    def test_saved_local_edit_refetches_server_normalization_when_revision_is_unchanged(self):
        self.run_js(r'''run(source.slice(source.indexOf('const pendingChunkEdits ='),source.indexOf('async function ensureEditorRenderSnapshot()')));
const urls=[];const saved={...chunk(1),uid:'one',pause_after:0};ctx.API.get=async url=>{urls.push(url);return {revision:'v1',full:!url.includes('?revision='),total:1,changed_ids:url.includes('?revision=')?[]:[1],chunks:url.includes('?revision=')?[]:[saved]};};
await ctx.loadChunks();ctx.document.querySelector=selector=>body.children.find(row=>selector.includes('data-id="'+row.dataset.id+'"'))||null;ctx.API.post=async(url)=>{const q=new URL(url,'http://fixture').searchParams;assert.strictEqual(q.get('expected_uid'),'one');assert.strictEqual(q.get('expected_book_token'),'fixture-token');return saved;};await ctx.applyChunkEdits(1,{pause_after:-10});await ctx.loadChunks();
assert.strictEqual(urls.at(-1),'/api/chunks/status');assert.strictEqual(run('cachedChunks[0].pause_after'),0);''')

    def test_duplicate_delta_ids_refuse_before_replacing_cached_rows_and_recover_full(self):
        self.run_js(r'''const urls=[];let reply={revision:'v1',full:true,total:2,changed_ids:[1,2],chunks:[{...chunk(1),uid:'one'},{...chunk(2),uid:'two'}]};
ctx.API.get=async url=>{urls.push(url);return reply;};await ctx.loadChunks();
reply={revision:'v2',full:false,total:2,changed_ids:[1,1],chunks:[{...chunk(1,'done'),uid:'one'},{...chunk(1,'error'),uid:'one'}]};
await assert.rejects(ctx.ensureChunkRefresh(),/refresh required/);assert.strictEqual(run('chunkSnapshotRevision'),null);assert.strictEqual(run('cachedChunks[0].status'),'pending');
reply={revision:'v3',full:true,total:2,changed_ids:[1,2],chunks:[{...chunk(1,'done'),uid:'one'},{...chunk(2),uid:'two'}]};await ctx.loadChunks();assert.strictEqual(urls.at(-1),'/api/chunks/status');assert.strictEqual(run('cachedChunks[0].status'),'done');''')

    def test_reused_id_with_changed_uid_refuses_delta_and_preserves_old_identity(self):
        self.run_js(r'''let reply={revision:'v1',full:true,total:1,changed_ids:[1],chunks:[{...chunk(1),uid:'original'}]};
ctx.API.get=async()=>reply;await ctx.loadChunks();reply={revision:'v2',full:false,total:1,changed_ids:[1],chunks:[{...chunk(1,'done'),uid:'replacement'}]};
await assert.rejects(ctx.ensureChunkRefresh(),/refresh required/);assert.strictEqual(run('chunkSnapshotRevision'),null);assert.strictEqual(run('cachedChunks[0].uid'),'original');assert.strictEqual(run('cachedChunks[0].status'),'pending');''')

    def test_full_snapshot_redraws_same_ids_and_status_when_text_changes(self):
        self.run_js(r'''let reply={revision:'v1',full:true,total:1,changed_ids:[1],chunks:[{...chunk(1),uid:'one',text:'Original text'}]};
ctx.API.get=async()=>reply;await ctx.loadChunks();const before=draws;reply={revision:'v2',full:true,total:1,changed_ids:[1],chunks:[{...chunk(1),uid:'one',text:'Changed server text'}]};
await ctx.loadChunks();assert.ok(draws>before);assert.match(body.innerHTML,/Changed server text/);assert.strictEqual(run('cachedChunks[0].text'),'Changed server text');''')

    def run_js(self, code):
        script = SETUP + '\n(async()=>{\n' + code + '\n})().catch(e=>{console.error(e);process.exitCode=1;});'
        result = subprocess.run(['node', '-e', script, str(SOURCE)], capture_output=True, text=True, timeout=10)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_same_length_replacements_reorders_and_playback_restore_correct_rows(self):
        self.run_js(r'''
let snapshot=[chunk(1),chunk(2)];ctx.API.get=async()=>snapshot;await ctx.loadChunks();assert.deepStrictEqual(ids(),['1','2']);
snapshot=[chunk(3),chunk(4)];await ctx.loadChunks();assert.deepStrictEqual(ids(),['3','4']);
snapshot=[chunk(4),chunk(3)];await ctx.loadChunks();assert.deepStrictEqual(ids(),['4','3']);
const before=draws;snapshot=[chunk(4,'done'),chunk(3)];await ctx.loadChunks();assert.strictEqual(draws,before);assert.deepStrictEqual(updates,[4]);
playing=true;snapshot=[chunk(8),chunk(9)];await ctx.loadChunks();assert.deepStrictEqual(ids(),['4','3']);playing=false;await ctx.loadChunks();assert.deepStrictEqual(ids(),['8','9']);
snapshot=[];await ctx.loadChunks();assert.match(body.innerHTML,/No chunks found/);assert.strictEqual(run('cachedChunks.length'),0);assert.deepStrictEqual(errors,[]);
''')

    def test_overlapping_reads_are_serialized_and_forced_freshness_is_not_lost(self):
        self.run_js(r'''
const first=deferred(),second=deferred();let reads=0,active=0,maxActive=0;
ctx.API.get=async()=>{const gate=++reads===1?first:second;maxActive=Math.max(maxActive,++active);try{return await gate.promise;}finally{active--;}};
const a=ctx.loadChunks(),b=ctx.loadChunks(),c=ctx.loadChunks(true);assert.strictEqual(reads,1);
first.resolve([chunk(1)]);await turn();assert.strictEqual(reads,2);playing=true;second.resolve([chunk(2)]);await Promise.all([a,b,c]);assert.strictEqual(maxActive,1);assert.strictEqual(reads,2);assert.deepStrictEqual(ids(),['2']);
ctx.API.get=async()=>{throw Error('fixture unavailable');};await ctx.loadChunks();assert.strictEqual(errors.length,1);
playing=false;ctx.API.get=async()=>[chunk(3,'generating')];await ctx.loadChunks();assert.deepStrictEqual(ids(),['3']);assert.strictEqual(timers.size,1);await ctx.loadChunks();assert.strictEqual(timers.size,1);
ctx.API.get=async()=>[chunk(3,'done')];await ctx.loadChunks();assert.strictEqual(timers.size,0);
''')

    def test_failed_refresh_keeps_rows_and_shows_persistent_retry_until_recovery(self):
        self.run_js(r'''
ctx.API.get=async()=>[chunk(1)];await ctx.loadChunks();const before=body.innerHTML;ctx.API.get=async()=>{throw Error('<internal exception>');};await ctx.loadChunks();assert.strictEqual(body.innerHTML,before);assert.strictEqual(run('cachedChunks[0].id'),1);assert.match(element('chunk-load-status').innerHTML,/Could not load editor chunks/);assert.match(element('chunk-load-status').innerHTML,/loadChunks\(true\)/);assert(!element('chunk-load-status').innerHTML.includes('<internal exception>'));
ctx.API.get=async()=>[chunk(2)];await ctx.loadChunks(true);assert.strictEqual(element('chunk-load-status').innerHTML,'');assert.deepStrictEqual(ids(),['2']);
''')

    def test_actual_batch_poll_fetches_and_renders_once_without_second_timer(self):
        self.run_js(r'''
run("chunkSnapshotBook=currentBookFilename;chunkSnapshotBookToken='fixture-token';");
let poll,reads=0,statusReads=0,drift=0;ctx.ensureEditorRenderSnapshot=async()=>[chunk(1)];ctx.showToast=()=>{};ctx.showConfirm=async()=>true;
ctx.cancelRender=()=>run('isRenderingAll=false');ctx.runDriftCheck=()=>drift++;ctx._startPolling=(key,fetch,options)=>{assert.strictEqual(key,'render_batch');poll={fetch,options};};ctx.API.post=async()=>({});
ctx.API.get=async url=>{if(url==='/api/status/audio'){statusReads++;return {running:reads===0};}assert.ok(url.startsWith('/api/chunks/status'));reads++;return [chunk(1,reads===1?'generating':'done')];};
run(source.slice(source.indexOf('function getBatchOutcome('),source.indexOf('function pollReviewBatch()')));
run(source.slice(source.indexOf('async function _runBatchRender('),source.indexOf('window.renderAll =')));
await ctx._runBatchRender('/fixture',false,{label:'fixture',describeStart:()=>''});
let data=await poll.fetch();if(poll.options.onTick){await poll.options.onTick(data);}assert.strictEqual(reads,1);assert.strictEqual(timers.size,0);assert.strictEqual(poll.options.doneCheck(data),false);assert.deepStrictEqual(ids(),['1']);
data=await poll.fetch();if(poll.options.onTick){await poll.options.onTick(data);}assert.strictEqual(poll.options.doneCheck(data),true);await poll.options.onDone(data);assert.strictEqual(reads,2);assert.strictEqual(statusReads,2);assert.strictEqual(timers.size,0);assert.strictEqual(drift,1);assert.strictEqual(run('cachedChunks[0].status'),'done');
ctx.API.get=async()=>{throw Error('offline');};
assert.strictEqual(await poll.fetch(),undefined,'a finished batch ignores late errors');
await ctx._runBatchRender('/fixture',false,{label:'fixture',describeStart:()=>''});
await assert.rejects(poll.fetch(),/offline/);assert.deepStrictEqual(errors,[]);
''')

    def test_compact_deltas_keep_existing_rows_and_forced_refresh_gets_full_snapshot(self):
        self.run_js(r'''const urls=[];let reply={revision:'v1',full:true,total:2,changed_ids:[1,2],chunks:[chunk(1,'generating'),chunk(2)]};
ctx.API.get=async url=>{urls.push(url);return reply;};await ctx.loadChunks();const before=draws;
reply={revision:'v1',full:false,total:2,changed_ids:[],chunks:[]};await ctx.loadChunks();
assert.strictEqual(draws,before);assert.deepStrictEqual(updates,[]);assert.deepStrictEqual(ids(),['1','2']);assert.strictEqual(timers.size,1);
reply={revision:'v2',full:false,total:2,changed_ids:[1],chunks:[{...chunk(1,'done'),audio_path:'one.wav'}]};await ctx.loadChunks();
assert.strictEqual(draws,before);assert.deepStrictEqual(updates,[1]);assert.strictEqual(run('cachedChunks[0].audio_path'),'one.wav');assert.strictEqual(timers.size,0);
assert.strictEqual(urls[0],'/api/chunks/status');assert.strictEqual(urls[1],'/api/chunks/status?revision=v1');
reply={revision:'v3',full:true,total:2,changed_ids:[1,2],chunks:[{...chunk(1,'done'),text:'Edited text'},chunk(2)]};await ctx.loadChunks(true);
assert.strictEqual(urls.at(-1),'/api/chunks/status');assert.ok(draws>before);assert.match(body.innerHTML,/Edited text/);
reply={revision:'bad',full:false,total:2,changed_ids:[77],chunks:[chunk(77)]};await assert.rejects(ctx.ensureChunkRefresh(),/refresh required/);
assert.strictEqual(run('chunkSnapshotRevision'),null);assert.strictEqual(run('cachedChunks[0].text'),'Edited text');
''')

    def test_full_snapshot_preserves_uid_owned_drafts_focus_and_expansion(self):
        code = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert'),source=fs.readFileSync(process.argv[1],'utf8');
const document={body:{},activeElement:null,getElementById:id=>id==='chunks-table-body'?tbody:null,querySelector:selector=>tbody.querySelector(selector),querySelectorAll:()=>[],createElement:()=>({})};document.activeElement=document.body;
function classes(){const values=new Set();return{contains:k=>values.has(k),add:k=>values.add(k),remove:k=>values.delete(k),toggle(k){if(values.has(k)){values.delete(k);return false;}values.add(k);return true;}};}
function control(value){return{value:String(value),options:[{value:'Narrator'}],appendChild(option){this.options.push(option);},style:{},scrollHeight:100,selectionStart:1,selectionEnd:4,selectionDirection:'forward',focus(){document.activeElement=this;},setSelectionRange(a,b,d){this.selectionStart=a;this.selectionEnd=b;this.selectionDirection=d;}};}
let rows=[],markup='',data;
const tbody={setAttribute(name,value){this[name]=value;},insertAdjacentHTML(position,value){assert.equal(position,'beforeend');this.innerHTML=markup+value;},get children(){return rows;},querySelectorAll:()=>rows,querySelector:selector=>rows.find(row=>selector.includes('"'+row.dataset.id+'"'))};
Object.defineProperty(tbody,'rows',{get:()=>[{},...rows]});
tbody.replaceChildren=()=>{tbody.innerHTML='';};
Object.defineProperty(tbody,'innerHTML',{get:()=>markup,set(value){markup=value;document.activeElement=document.body;rows=[];
for(const m of value.matchAll(/<tr data-id="(\d+)"[\s\S]*?<\/tr>/g)){
 const html=m[0],fields={'.chunk-text':control(html.match(/<textarea[^>]*class="[^"]*chunk-text[^"]*"[^>]*>([\s\S]*?)<\/textarea>/)[1]),'.chunk-instruct':control(html.match(/<textarea[^>]*class="[^"]*chunk-instruct[^"]*"[^>]*>([\s\S]*?)<\/textarea>/)[1]),'.chunk-pause-after':control(html.match(/chunk-pause-after[^>]*value="([^"]*)"/)[1]),'select':control('Narrator')};
 const pause={classList:classes()},btn={innerHTML:'',closest:()=>row};
 const row={dataset:{id:m[1],uid:html.match(/data-uid="([^"]*)"/)[1],bookToken:html.match(/data-book-token="([^"]*)"/)[1]},classList:classes(),fields,querySelector:selector=>selector==='.chunk-toggle-btn'?btn:fields[selector],querySelectorAll:selector=>selector==='.chunk-text, .chunk-instruct'?[fields['.chunk-text'],fields['.chunk-instruct']]:selector==='.chunk-pause-row'?[pause]:[],pause,btn};rows.push(row);
}}});
const c={URLSearchParams,window:null,document,currentBookFilename:'book-A',API:{get:async()=>data,post:async url=>{const q=new URL(url,'http://fixture').searchParams;assert.strictEqual(q.get('expected_uid'),'first');assert.strictEqual(q.get('expected_book_token'),'book-token');return{};}},invalidateEditorIntegrity(){},refreshEditorIntegrity:async()=>{},refreshRuntimeEstimate:async()=>{},Date,escapeHtml:String,buildSpeakerSelect:()=>'<select></select>',_driftBadge:()=>'',_driftKey:()=>'',isAudioPlaying:()=>false,updateChunkRow(){},setTimeout:()=>1,clearTimeout(){},applyRowDriftFilter(){},generateChunk(){}};c.window=c;vm.createContext(c),vm.runInContext(fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-i18n.js'),'utf8'),c);Object.assign(c,{t:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),formatUiSafetyText:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),tSafety:(k,e,v={})=>({primary:'',secondary:null}),renderUiSafety:(target,k,e,v={})=>{target.textContent=String(e);},getIntlUiLocale:()=> 'en'});
function run(code){return vm.runInContext(code,c);}let a=source.indexOf('window._chunkPlayerObserver =');run(source.slice(source.indexOf('// --- Textured progress bars (#2042) ---'),source.indexOf('// --- End textured progress bars ---'))+source.slice(source.indexOf('let isPlayingSequence ='),source.indexOf('// --- Audacity Export ---'))+source.slice(a,source.indexOf('function buildSpeakerSelect(',a)));
run(source.slice(source.indexOf('function renderChunkDeliveryNote('),source.indexOf('function ensureChunkRefresh(')));
run(source.slice(source.indexOf('function getEditorFieldValue('),source.indexOf('window.updateChunk =')));
run(source.slice(source.indexOf('function chunkStatusLabel('),source.indexOf('async function refreshChunkSnapshot(')));
a=source.indexOf('async function refreshChunkSnapshot(');run(source.slice(a,source.indexOf('window.insertChunkAfter =',a)));
a=source.indexOf('const pendingChunkEdits =');run(source.slice(a,source.indexOf('async function flushChunkEdits()',a)));
const original=[{id:1,uid:'first',text:'First saved line',instruct:'',speaker:'Narrator',status:'pending'},{id:2,uid:'second',text:'Second saved line',instruct:'old style',pause_after:50,speaker:'Narrator',status:'generating'}];
function reply(chunks){data={book_token:'book-token',revision:'r'+Math.random(),full:true,total:chunks.length,changed_ids:chunks.map(row=>row.id),chunks};}
(async()=>{
for(const change of ['none','uid','book']){
 c.currentBookFilename='book-A';reply(original);await c.refreshChunkSnapshot(true);
 const row=rows[1],field=row.fields['.chunk-text'];field.value='Unsaved second-row draft';field.focus();field.selectionStart=3;field.selectionEnd=12;
 row.fields['.chunk-instruct'].value='Unsaved delivery';row.fields['.chunk-pause-after'].value='900';row.fields.select.value='Custom speaker';c.toggleChunkExpand(row.btn);
 rows[0].fields['.chunk-text'].value='Submitted first row';await c.applyChunkEdits(1,{text:'Submitted first row'});assert.strictEqual(run('chunkSnapshotRevision'),null);
 if(change==='book'){c.currentBookFilename='book-B';}
 const updated=[{...original[0],text:'Server-normalized first row'},{...original[1],id:7,uid:change==='uid'?'replacement':'second',text:'Server second row'}];reply(updated);await c.refreshChunkSnapshot(false);
 assert.strictEqual(rows[0].fields['.chunk-text'].value,'Server-normalized first row');assert.strictEqual(run('cachedChunks')[1].text,'Server second row');
 const restored=rows[1];if(change==='none'){assert.strictEqual(restored.fields['.chunk-text'].value,'Unsaved second-row draft');assert.strictEqual(document.activeElement,restored.fields['.chunk-text']);assert.strictEqual(document.activeElement.selectionStart,3);assert.strictEqual(document.activeElement.selectionEnd,12);assert(restored.classList.contains('expanded'));assert.strictEqual(restored.fields['.chunk-instruct'].value,'Unsaved delivery');assert.strictEqual(restored.fields['.chunk-pause-after'].value,'900');assert.strictEqual(restored.fields.select.value,'Custom speaker');assert(restored.fields.select.options.some(option=>option.value==='Custom speaker'));}
 else{assert.strictEqual(restored.fields['.chunk-text'].value,'Server second row');assert(!restored.classList.contains('expanded'));assert.strictEqual(document.activeElement,document.body);}
}
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
        result = subprocess.run(['node', '-e', code, str(SOURCE)], capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_outstanding_field_failure_marks_the_row_through_full_redraw(self):
        self.run_js(r'''
run(source.slice(source.indexOf('const pendingChunkEdits ='), source.indexOf('async function flushChunkEdits()')));
const rows = Array.from({length: 45}, (_, i) => chunk(i));
function parseRows(html) {
    body.innerHTML = html;
    const tags = [...html.matchAll(/<tr [^>]+class="([^"]*)">/g)];
    for (const [i, row] of body.children.entries()) {
        if (!row.dataset.id) { continue; } // Loading placeholder
        const names = new Set(tags[i][1].split(' '));
        row.classList = {contains: name => names.has(name), add: name => names.add(name), remove: name => names.delete(name)};
    }
}
body.insertAdjacentHTML = (_, html) => {
    const existing = body.children.filter(row => row.dataset.id);
    parseRows(body.innerHTML + html);
    body.children.splice(0, existing.length, ...existing);
};
ctx.document.createDocumentFragment = () => ({parts: [], append(value) { this.parts.push(value); }});
ctx.document.createRange = () => ({selectNodeContents() {}, createContextualFragment: html => html});
body.replaceChildren = (header,fragment) => parseRows(fragment?.parts.join('')||'');
const fail = (uid, token) => ctx.setFailedChunkEdits(ctx.chunkEditKey(uid, token), 0, uid, token, ['text'], Error('refused'), 1);
const marked = i => body.children[i].classList.contains('text-danger');
fail('row-0', 'fixture-token');
fail('row-42', 'fixture-token');
ctx.API.get = async () => rows;
ctx.scheduler = {yield: turn};
await ctx.loadChunks(true);
assert(marked(0), 'initial live batch reflects its outstanding failure');
assert(marked(42), 'later live batch reflects its outstanding failure');
const previous = body.children[0];
const held = deferred(), resume = deferred();
ctx.scheduler.yield = async () => { held.resolve(); await resume.promise; };
const refresh = ctx.loadChunks(true);
await held.promise;
assert.strictEqual(body.children[0], previous);
ctx.clearFailedChunkEdits(ctx.chunkEditKey('row-0', 'fixture-token'), ['text'], 2);
fail('row-0', 'other-book');
fail('row-1', 'fixture-token');
resume.resolve();
await refresh;
assert.notStrictEqual(body.children[0], previous);
assert(!marked(0), 'cleared failure and foreign book with same UID');
assert(marked(1), 'new same-book failure in the already parsed batch');
assert(!marked(2), 'unrelated row');
assert(marked(42), 'an outstanding failure survives the full redraw');
assert.strictEqual(ctx.getFailedChunkEntries(ctx.chunkEditKey('row-42', 'fixture-token')).length, 1);
await ctx.loadChunks();
assert(!marked(0) && marked(1), 'idle delta retains the published markers');
''')

    def test_deleted_uid_no_longer_blocks_the_book_render_barrier(self):
        self.run_js(r'''
const edits=source.indexOf('const pendingChunkEdits =');
run(source.slice(edits,source.indexOf('window.generateChunk =',edits)));
let rows=[chunk(0),chunk(1)];
ctx.API.get=async()=>rows;
ctx.document.querySelector=selector=>body.children.find(row=>selector.includes('data-id="'+row.dataset.id+'"'))||null;
await ctx.loadChunks(true);
ctx.API.post=async()=>{throw Error('refused save');};
await assert.rejects(ctx.applyChunkEdits(0,{text:'refused draft'}),/refused save/);
await assert.rejects(ctx.flushChunkEdits(),/refused save/);

rows=[{...rows[1],id:0}];
await ctx.loadChunks(true);
assert.strictEqual(ctx.getEditorFailedEditsSummary(),'');
assert.strictEqual(run('isEditorEditPending()'),false);
await ctx.flushChunkEdits();
assert.strictEqual(run('failedChunkEdits.size'),0);

rows.push({...chunk(0),id:1});
await ctx.loadChunks(true);
assert.strictEqual(ctx.getEditorFailedEditsSummary(),'','undoing the deletion must not resurrect the refused draft');
await ctx.flushChunkEdits();
''')
