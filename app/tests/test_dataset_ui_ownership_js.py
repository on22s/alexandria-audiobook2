"""Exercise delayed Dataset Builder callbacks with actual frontend functions."""

import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, call, patch
from tests.frontend_source import build_frontend_js_dir


from tests.frontend_source import build_frontend_js_dir
SOURCE = build_frontend_js_dir() / "app-kishirika-dataset.js"


class _NeverStartingNode:
    """A Node process that never reaches the scenario's startup handshake."""

    def __init__(self, argv, **kwargs):
        self.returncode = None

    def poll(self):
        return None

    def kill(self):
        self.returncode = -9

    def communicate(self, timeout=None):
        return '', 'PHASE 0.5 setup\n'


class _DelayedStartNode:
    """A Node process whose startup outlasts the scenario operation bound."""

    def __init__(self, argv, **kwargs):
        self.ready = Path(kwargs['env']['AA2_SCENARIO_READY'])
        self.returncode = None
        self._timer = threading.Timer(0.3, self._start)
        self._timer.start()

    def _start(self):
        self.ready.write_text('')
        self.returncode = 0

    def poll(self):
        return self.returncode

    def kill(self):
        self.returncode = -9

    def communicate(self, timeout=None):
        return '', 'PHASE 0.3 scenario-start\n'


def _node_phase_trace(trace, *, started=False):
    if isinstance(trace, bytes):
        trace = trace.decode('utf-8', errors='replace')
    return trace or ('No Node phase trace available after the scenario started.' if started
                     else 'No Node phase marker received (process startup/setup).')


def _kill_and_collect(process, *, drain_timeout=5):
    """Kill Node and return its phase trace without waiting on a surviving child.

    A killed process normally closes its pipes at once. A grandchild that
    inherited them can keep communicate() blocked forever, so drain under a
    bound. Keep the partial trace when the platform includes it in the timeout.
    """
    process.kill()
    try:
        _, trace = process.communicate(timeout=drain_timeout)
    except subprocess.TimeoutExpired as error:
        trace = error.stderr if error.stderr is not None else error.output
    return trace


def _await_node_scenario_start(process, ready, *, startup_timeout):
    deadline = time.monotonic() + startup_timeout
    while not ready.exists():
        if process.poll() is not None:
            return
        if time.monotonic() >= deadline:
            trace = _kill_and_collect(process)
            raise AssertionError(
                f'Node scenario did not start within {startup_timeout}s; phase trace:\n'
                + _node_phase_trace(trace))
        time.sleep(0.02)


class DatasetUiOwnershipJsTests(unittest.TestCase):
    # Other modules borrow run_scenario as an unbound method; the startup helpers
    # stay module-level so they do not depend on this class's type.
    def test_project_switch_cannot_publish_old_rows_or_metadata_while_destination_loads(self):
        self.run_scenario(r'''
let finished=false;process.on('beforeExit',()=>assert(finished,'switch assertions must finish'));const warnings=[];context.showToast=(...args)=>warnings.push(args);
run("dsbCurrentProject='A';dsbLoadedProject='A';dsbRows=[{text:'A row',emotion:'warm',seed:0,status:'pending'}]");context.document.getElementById('dsb-project-select').value='B';let resolve;context.API.get=()=>new Promise(done=>resolve=done);const loading=context.dsbOnProjectChange();await new Promise(done=>setImmediate(done));
context.dsbUpdateRow(0,'text','edited A');run('dsbSaveRows();dsbSaveForm()');await flushTimers();assert.strictEqual(posts.length,0);assert.strictEqual(run('dsbRows[0].text'),'A row');assert(warnings.at(-1)[0].includes('load'));
resolve({description:'B voice',samples:[{text:'B row',emotion:'cold',seed:2,status:'pending'}],running:false});await loading;assert.strictEqual(run('dsbLoadedProject'),'B');context.dsbUpdateRow(0,'text','edited B');await flushTimers();assert.strictEqual(posts.length,1);assert.strictEqual(posts[0].data.name,'B');assert.strictEqual(posts[0].data.rows[0].text,'edited B');finished=true;
''')

    def test_stale_project_load_cannot_expose_export_for_another_project(self):
        self.run_scenario(r'''
const token = 'a'.repeat(64);
run("dsbCurrentProject='A';dsbLoadedProject='A';dsbRows=[{text:'A row',emotion:'',seed:''}]");
const select = context.document.getElementById('dsb-project-select');
const form = context.document.getElementById('dsb-form-area');
const held = {};
context.API.get = url => new Promise(resolve => { held[url.split('/').pop()] = resolve; });
const status = name => ({description:name, samples:[{text:name+' row',emotion:'',seed:''}],
                         row_revisions:[token], running:false, logs:[]});
select.value = 'B';
const older = context.dsbOnProjectChange();
await new Promise(resolve => setImmediate(resolve));
select.value = 'C';
const latest = context.dsbOnProjectChange();
await new Promise(resolve => setImmediate(resolve));
held.B(status('B'));
await older;
assert.strictEqual(form.style.display, 'none', 'B cannot expose the form before C loads');
held.C(status('C'));
await latest;
assert.strictEqual(form.style.display, '');
let contents, filename;
context.Blob = class { constructor(parts) { contents = JSON.parse(parts.join('')); } };
context.URL = {createObjectURL: () => 'blob:fixture', revokeObjectURL() {}};
context.document.createElement = () => ({click() { filename = this.download; }});
context.dsbExport();
assert.strictEqual(filename, 'C_script.json');
assert.deepStrictEqual(contents, [{emotion:'',text:'C row'}]);
''')

    def test_status_responses_cannot_overwrite_pending_or_completed_optimization(self):
        self.run_scenario(r'''
let finished=false;process.on('beforeExit',()=>assert(finished,'status assertions must finish'));
run(statsSource.slice(statsSource.indexOf('async function refreshLmStudioStatus()')));
const pending=[];let finish;context.API.get=()=>new Promise((resolve,reject)=>pending.push({resolve,reject}));context.API.post=()=>new Promise(resolve=>finish=resolve);context.showToast=()=>{};
const toggle=context.document.getElementById('lmstudio-optimize-toggle'),badge=context.document.getElementById('lmstudio-status-badge');toggle.checked=true;
const old=context.refreshLmStudioStatus();const optimizing=context.toggleLmStudioOptimize();const count=pending.length;await context.refreshLmStudioStatus();assert.strictEqual(pending.length,count,'poll must not release a pending optimization');pending[0].resolve({available:true,loaded:true,optimized:false});await old;assert.strictEqual(badge.textContent,'Applying...');assert.strictEqual(toggle.disabled,true);
finish({});await new Promise(resolve=>setImmediate(resolve));pending.at(-1).resolve({available:true,loaded:true,optimized:true,context_length:8192,parallel:1});await optimizing;assert.strictEqual(toggle.checked,true);assert(badge.textContent.startsWith('On'));
const first=context.refreshLmStudioStatus(),second=context.refreshLmStudioStatus();pending.at(-1).resolve({remote:true,optimized:true});await second;const current=badge.textContent;pending[pending.length-2].reject(Error('old status'));await first;assert.strictEqual(badge.textContent,current);assert.strictEqual(toggle.checked,true);finished=true;
''')

    def test_row_and_metadata_saves_flush_in_order_and_final_token_is_used(self):
        self.run_scenario(r'''
const t0='a'.repeat(64),t1='b'.repeat(64),t2='c'.repeat(64),t3='d'.repeat(64);
run("dsbCurrentProject='A';dsbLoadedProject='A';dsbRows=[{text:'Original',emotion:'calm',seed:'',status:'pending'}]");
context.document.getElementById('dsb-description').value='old root';
context.document.getElementById('dsb-global-seed').value='5';
context.API.get=async()=>({description:'old root',global_seed:'5',samples:[{text:'Original',emotion:'calm',seed:'',status:'pending'}],row_revisions:[t0],running:false,logs:[]});
await context.dsbLoadProject('A');
assert.strictEqual(run('ensureDatasetRowSaveState("A").tokens[0]'),t0);
const posts=[],gates={};
context.API.post=(url,body)=>{posts.push([url,JSON.parse(JSON.stringify(body))]);return new Promise(resolve=>gates[url]=resolve);};
context.dsbUpdateRow(0,'text','Edited');
context.document.getElementById('dsb-description').value='new root';
context.document.getElementById('dsb-global-seed').value='9';
context.dsbSaveForm();
const generating=context.dsbGenSample(0);
await new Promise(resolve=>setImmediate(resolve));
assert.deepStrictEqual(posts.map(p=>p[0]),['/api/dataset_builder/edit_rows']);
gates['/api/dataset_builder/edit_rows']({row_revisions:{'0':t1}});
await new Promise(resolve=>setImmediate(resolve));
assert.deepStrictEqual(posts.map(p=>p[0]),['/api/dataset_builder/edit_rows','/api/dataset_builder/update_meta']);
const committed={text:'Edited',emotion:'calm',seed:'',status:'pending'};
gates['/api/dataset_builder/update_meta']({status:'ok',description:'new root',global_seed:'9',samples:[committed],row_revisions:[t2]});
await new Promise(resolve=>setImmediate(resolve));
assert.strictEqual(posts.length,3);assert.strictEqual(posts[2][0],'/api/dataset_builder/generate_sample');
assert.strictEqual(posts[2][1].expected_revision,t2);
assert.strictEqual(posts[2][1].description,'new root, calm');
gates['/api/dataset_builder/generate_sample']({audio_url:'/ok.wav',row_revision:t3,row:{...committed,status:'done',audio_url:'/ok.wav'}});
await generating;
assert.strictEqual(run('ensureDatasetRowSaveState("A").tokens[0]'),t3);
assert.strictEqual(run('dsbRows[0].text'),'Edited');
''')

    def test_pending_full_save_owns_rows_across_a_metadata_ack(self):
        self.run_scenario(r'''
const a='a'.repeat(64),b='b'.repeat(64);
run("dsbCurrentProject='A';dsbLoadedProject='A';dsbRows=[{text:'old',emotion:'',seed:'',status:'pending'}];applyDatasetRowRevisions('A',['a'.repeat(64)],1)");
let giveMeta;const updates=[];
context._toastSaveError=()=>{};
context.API.post=async(url,body)=>{
 if(url.endsWith('update_meta')){return new Promise(resolve=>giveMeta=resolve);}
 if(url.endsWith('update_rows')){updates.push(body.rows.map(row=>row.text));return {row_revisions:body.rows.map(()=>b)};}
 throw Error(url);};
context.dsbSaveForm();const meta=run('dsbSaveMetaQueue.flush()');await new Promise(resolve=>setImmediate(resolve));
context.dsbAddRow('soft','important new line',0);
giveMeta({samples:[{text:'old',emotion:'',seed:'',status:'pending'}],row_revisions:[a]});
await meta;
assert.strictEqual(run('dsbRows.length'),2);
await run('dsbSaveRowsQueue.flush()');
assert.deepStrictEqual(plain(updates),[['old','important new line']]);
''')

    def test_metadata_definition_change_renders_but_a_draft_keeps_its_base(self):
        self.run_scenario(r'''
run(source.slice(source.indexOf('function dsbRenderTable('),source.indexOf('window.dsbUpdateRow')));
const b='b'.repeat(64),warnings=[];
context.showToast=(...args)=>warnings.push(args);context._toastSaveError=()=>{};
run("dsbCurrentProject='A';dsbLoadedProject='A';dsbRows=[{text:'old',emotion:'',seed:'',status:'pending'}];applyDatasetRowRevisions('A',['a'.repeat(64)],1)");
const tbody=context.document.getElementById('dsb-table-body');tbody.children=[];run('dsbRenderTable()');
assert(tbody.innerHTML.includes('>old</textarea>'));
context.API.post=async()=>({samples:[{text:'external',emotion:'',seed:'',status:'pending'}],row_revisions:[b]});
context.dsbSaveForm();await run('dsbSaveMetaQueue.flush()');
assert.strictEqual(run('dsbRows[0].text'),'external');assert(tbody.innerHTML.includes('>external</textarea>'));
assert.strictEqual(run("ensureDatasetRowSaveState('A').tokens[0]"),b);
run("dsbUpdateRow(0,'text','my draft')");
const oldToken=run("ensureDatasetRowSaveState('A').tokens[0]");
context.API.post=async()=>({samples:[{text:'other external',emotion:'',seed:'',status:'pending'}],row_revisions:['c'.repeat(64)]});
context.dsbSaveForm();await run('dsbSaveMetaQueue.flush()');
assert.strictEqual(run('dsbRows[0].text'),'my draft');
assert.strictEqual(run("ensureDatasetRowSaveState('A').tokens[0]"),oldToken);
assert(warnings.some(args=>String(args[0]).includes('elsewhere')));
''')

    def test_stale_metadata_ack_is_ignored_after_a_newer_row_ack(self):
        self.run_scenario(r'''
const a='a'.repeat(64),b='b'.repeat(64);context._toastSaveError=()=>{};context.showToast=()=>{};
run("dsbCurrentProject='A';dsbLoadedProject='A';dsbRows=[{text:'old',emotion:'',seed:'',status:'pending'}];applyDatasetRowRevisions('A',['a'.repeat(64)],1)");
let giveMeta;
context.API.post=async(url,body)=>{
 if(url.endsWith('update_meta')){return new Promise(resolve=>giveMeta=resolve);}
 if(url.endsWith('edit_rows')){return {row_revisions:{0:b}};}
 throw Error(url);};
context.dsbSaveForm();const meta=run('dsbSaveMetaQueue.flush()');await new Promise(resolve=>setImmediate(resolve));
context.dsbUpdateRow(0,'text','draft');
// Metadata and row commits now share one serialized chain: resolve the
// metadata ACK before the queued row commit, then require the newer row ACK
// to win in the UI and in the next submitted token.
giveMeta({samples:[{text:'old',emotion:'',seed:'',status:'pending'}],row_revisions:[a]});
await meta;await run('dsbSaveRowsQueue.flush()');
assert.strictEqual(run("ensureDatasetRowSaveState('A').tokens[0]"),b);
assert.strictEqual(run('dsbRows[0].text'),'draft');
assert.strictEqual(run("ensureDatasetRowSaveState('A').tokens[0]"),b);
''')

    def test_single_object_ack_is_applied_by_index_and_retry_uses_it(self):
        self.run_scenario(r'''
const a='a'.repeat(64),b='b'.repeat(64),c='c'.repeat(64);
context.showToast=()=>{};
context.document.getElementById('dsb-description').value='root';
run("dsbCurrentProject='A';dsbLoadedProject='A';dsbRows=[{text:'first',emotion:'',seed:'',status:'pending'},{text:'second',emotion:'',seed:'',status:'pending'}];applyDatasetRowRevisions('A',['a'.repeat(64),'a'.repeat(64)],2)");
run('dsbProbeSent=[];dsbProbePhase=0;API.post=async(url,body)=>{dsbProbeSent.push(body);if(dsbProbePhase++===0){const error=Error("provider failed");error.status=500;error.detail={message:"provider failed",row_revision:"'+b+'",row:{text:"second",emotion:"",seed:"",status:"error"}};throw error;}return {status:"done",audio_url:"/ok.wav",row_revision:"'+c+'",row:{text:"second",emotion:"",seed:"",status:"done",audio_url:"/ok.wav"}};};');
await context.dsbGenSample(1);await context.dsbGenSample(1);
const sent=run('dsbProbeSent');
assert.deepStrictEqual(plain(sent).map(x=>x.expected_revision),[a,b]);
assert.strictEqual(sent[1].sample_index,1);
assert.strictEqual(run('dsbRows[0].text'),'first');
assert.strictEqual(run('dsbRows[1].status'),'done');
assert.strictEqual(run("ensureDatasetRowSaveState('A').tokens[1]"),c);
''')

    def test_batch_abort_clears_pending_start_and_allows_retry(self):
        self.run_scenario(r'''
const a='a'.repeat(64),b='b'.repeat(64);context.showToast=()=>{};context._toastSaveError=()=>{};
context.document.getElementById('dsb-description').value='root';
run("dsbCurrentProject='A';dsbLoadedProject='A';dsbRows=[{text:'one',emotion:'',seed:'',status:'pending'}];applyDatasetRowRevisions('A',['a'.repeat(64)],1)");
run('dsbStartPolling=()=>{}');
let appended=false;
context.API.post=async(url,body)=>{
 if(url.endsWith('update_meta') && !appended){appended=true;return {samples:[{text:'one',emotion:'',seed:'',status:'pending'},{text:'appended',emotion:'',seed:'',status:'pending'}],row_revisions:[a,b]};}
 if(url.endsWith('generate_batch')){throw new Error('generation must not start');}
 return {status:'ok'};};
context.dsbSaveForm();
const first=context.dsbGenerateAll();await first;
assert.strictEqual(run('dsbBatchRunning'),false);
assert.strictEqual(run('dsbPendingStart'),null);
assert.strictEqual(run('dsbRows.length'),2);
let posted=0;
context.API.post=async(url)=>{if(url.endsWith('generate_batch')){posted++;}return {status:'started'};};
await context.dsbGenerateAll();assert.strictEqual(posted,1);
''')

    def test_batch_recomputes_eligible_indices_after_the_flush(self):
        self.run_scenario(r'''
const b='b'.repeat(64),c='c'.repeat(64);context.showToast=()=>{};context._toastSaveError=()=>{};
run("dsbCurrentProject='A';dsbLoadedProject='A';dsbRows=[{text:'one',emotion:'',seed:'',status:'done',audio_url:'/ok.wav'},{text:'two',emotion:'',seed:'',status:'pending'}];applyDatasetRowRevisions('A',['a'.repeat(64),'b'.repeat(64)],2)");
let request;
context.API.post=async(url,body)=>{
 if(url.endsWith('update_meta')){return {samples:[{text:'one',emotion:'',seed:'',status:'pending'},{text:'two',emotion:'',seed:'',status:'pending'}],row_revisions:[b,c]};}
 if(url.endsWith('generate_batch')){request=body;return {status:'started'};}
 return {status:'ok'};};
run('dsbStartPolling=()=>{}');
context.document.getElementById('dsb-description').value='changed voice';
context.dsbSaveForm();await context.dsbGenerateAll();
assert.deepStrictEqual(plain(request.indices),[0,1]);
assert.strictEqual(request.expected_revisions['0'],b);
assert.strictEqual(request.expected_revisions['1'],c);
''')

    def test_empty_emotion_is_preserved_through_metadata_and_edit(self):
        self.run_scenario(r'''
const a='a'.repeat(64),b='b'.repeat(64);context._toastSaveError=()=>{};
const committed={text:'old',seed:0,emotion:'',description:'root',status:'done'};
run("dsbCurrentProject='A';dsbLoadedProject='A';dsbRows=[{text:'old',seed:0,emotion:'',description:'root',status:'done'}];applyDatasetRowRevisions('A',['a'.repeat(64)],1)");
let edit;
context.API.post=async(url,body)=>{
 if(url.endsWith('update_meta')){return {samples:[committed],row_revisions:[b]};}
 edit=body;return {row_revisions:{0:'c'.repeat(64)}};};
context.dsbSaveForm();await run('dsbSaveMetaQueue.flush()');
context.dsbUpdateRow(0,'text','new line');await run('dsbSaveRowsQueue.flush()');
assert.strictEqual(edit.edits[0].row.emotion,'');
assert.strictEqual(edit.edits[0].row.text,'new line');
''')

    def test_scientific_seed_values_reach_generation_and_export_without_truncation(self):
        self.run_scenario(r'''
const errors=[];context.showToast=(...args)=>errors.push(args);context.document.getElementById('dsb-description').value='voice';const global=context.document.getElementById('dsb-global-seed');let packet,exported;
context.API.post=async(path,body)=>{packet=body;return {audio_url:'/current.wav'};};context.Blob=class {constructor(parts){exported=JSON.parse(parts[0]);}};context.URL={createObjectURL:()=>'/blob',revokeObjectURL(){}};context.document.createElement=()=>({click(){}});
for(const [line,root,expected] of [['1e3','7',1000],['','2e3',2000],['-1','2e3',2000],['0','2e3',0],['','','-1']]){
 run(`dsbCurrentProject='A';dsbRows=[{text:'line',emotion:'',seed:${JSON.stringify(line)},status:'pending'}];`);global.value=root;await context.dsbGenSample(0);assert.strictEqual(packet.seed,Number(expected));context.dsbExport();if(line!==''){assert.strictEqual(exported[0].seed,Number(line));}
}
context.dsbStartPolling=()=>{};run("dsbBatchRunning=false;dsbCurrentProject='A';dsbRows=[{text:'line',emotion:'',seed:'1e3',status:'pending'},{text:'other',emotion:'',seed:'',status:'pending'}]");global.value='2e3';await context.dsbGenerateAll();assert.strictEqual(packet.global_seed,2000);assert.deepStrictEqual(plain(packet.seeds),[1000,-1]);
for(const value of ['1.5','NaN','Infinity','2x','-2','9007199254740992']){
 run(`dsbRows=[{text:'line',emotion:'',seed:${JSON.stringify(value)},status:'pending'}]`);packet=null;exported=null;run('dsbBatchRunning=false');await context.dsbGenSample(0);assert.strictEqual(packet,null,value);assert.strictEqual(run('dsbRows[0].status'),'pending');context.dsbExport();assert.strictEqual(exported,null,value);await context.dsbGenerateAll();assert.strictEqual(packet,null,value);assert.strictEqual(run('dsbRows[0].status'),'pending');
}assert.strictEqual(errors.length,18);assert(errors.every(t=>t[0].includes('safe whole numbers')));
''')

    def test_late_boot_project_list_cannot_clear_restored_owner_selection(self):
        self.run_scenario(r"""
let resolveBoot,listCalls=0;const boot=new Promise(resolve=>resolveBoot=resolve);
const owner=[{name:'Book',done_count:0,sample_count:1}];
context.API.get=async path=>path==='/api/dataset_builder/list'?(++listCalls===1?boot:owner):{running:true,description:'active',samples:[{text:'line',status:'generating'}],logs:[]};
run('dsbStopBatch = () => {}; dsbStartPolling = () => {};');
const select=context.document.getElementById('dsb-project-select');let html='';
Object.defineProperty(select,'innerHTML',{get:()=>html,set:value=>{html=value;select.value='';}});
const initial=context.dsbLoadProjects();await context.dsbLoadProjects('Book');assert.strictEqual(select.value,'Book');
resolveBoot(owner);await initial;assert.strictEqual(select.value,'Book');assert.strictEqual(run('dsbCurrentProject'),'Book');assert(run('dsbBatchRunning'));
""")

    def test_project_list_failure_retains_selection_retries_and_ignores_stale_failure(self):
        self.run_scenario(r"""
const select=context.document.getElementById('dsb-project-select'),status=context.document.getElementById('dsb-project-list-status');select.value='Book';select.innerHTML='old options';
context.API.get=async()=>{throw Error('offline');};await context.dsbLoadProjects();assert.strictEqual(select.value,'Book');assert.strictEqual(select.innerHTML,'old options');assert(status.innerHTML.includes('Retry project list'));
context.API.get=async()=>({wrong:'shape'});await context.dsbLoadProjects();assert.strictEqual(select.innerHTML,'old options');
let reject;context.API.get=()=>new Promise((yes,no)=>reject=no);const stale=context.dsbLoadProjects();context.API.get=async()=>[{name:'Book',done_count:1,sample_count:1}];await context.dsbLoadProjects();assert.strictEqual(select.value,'Book');assert.strictEqual(status.textContent,'');reject(Error('late offline'));await stale;assert.strictEqual(status.textContent,'');
context.API.get=async()=>[];await context.dsbLoadProjects();assert.strictEqual(select.value,'Book');assert(select.innerHTML.includes('not in current list'));assert(status.textContent.includes('loaded rows have been kept'));
""")

    def test_training_save_flushes_rows_and_marks_later_edits_or_regeneration_stale(self):
        self.run_scenario(r"""
run("dsbCurrentProject='Book';dsbRows=[{text:'original',emotion:'warm',seed:0,status:'done',audio_url:'/sample.wav'}];");
let flushes=0,resolvePost;context.flush=async()=>flushes++;run('dsbSaveRowsQueue={flush};');context.showConfirm=async()=>true;context.API.post=(url,body)=>{assert.strictEqual(url,'/api/dataset_builder/save');assert.strictEqual(body.name,'Book');return new Promise(yes=>resolvePost=yes);};
const save=context.dsbSave();for(let i=0;i<8;i++)await Promise.resolve();assert.strictEqual(flushes,1);resolvePost({sample_count:1});await save;const status=context.document.getElementById('dsb-save-status');assert.strictEqual(status.textContent,'Saved! 1 sample.');
run("dsbRows[0].status='generating';applyDatasetTrainingSaveFeedback();");assert(status.textContent.includes('saved before these changes'));
run("dsbRows[0].status='done';applyDatasetTrainingSaveFeedback();");assert(status.textContent.includes('saved before these changes'),'regeneration completion must not resurrect old Saved');
const next=context.dsbSave();for(let i=0;i<8;i++)await Promise.resolve();run("dsbRows[0].text='newer edit';");resolvePost({sample_count:1});await next;assert(status.textContent.includes('saved before these changes'));
run("dsbCurrentProject='Other';applyDatasetTrainingSaveFeedback();");assert.strictEqual(status.textContent,'');
""")

    def test_training_save_refuses_changed_confirmation_flush_and_old_owner_ack(self):
        self.run_scenario(r"""
const reset=()=>run("dsbCurrentProject='Book';dsbRows=[{text:'original',emotion:'warm',status:'done',audio_url:'/sample.wav'}];dsbSaveRowsQueue=null;");reset();let confirm,flush,post,count=0;
context.showConfirm=()=>new Promise(yes=>confirm=yes);context.API.post=()=>{count++;return new Promise(yes=>post=yes);};
const decision=context.dsbSave();await context.dsbSave();run("dsbRows[0].text='changed';");confirm(true);await decision;assert.strictEqual(count,0);
reset();context.showConfirm=async()=>true;context.flush=()=>new Promise(yes=>flush=yes);run('dsbSaveRowsQueue={flush};');const saving=context.dsbSave();for(let i=0;i<8;i++)await Promise.resolve();run("dsbCurrentProject='Other';");flush();await saving;assert.strictEqual(count,0);
reset();const accepted=context.dsbSave();for(let i=0;i<8;i++)await Promise.resolve();assert.strictEqual(count,1);run("dsbCurrentProject='Other';");const status=context.document.getElementById('dsb-save-status');status.textContent='Other project';post({sample_count:1});await accepted;assert.strictEqual(status.textContent,'Other project');
reset();context.API.post=async()=>{throw Error('offline');};await context.dsbSave();assert(status.textContent.includes('could not be confirmed'));assert.strictEqual(run('dsbRows[0].text'),'original');
""")

    def test_restore_active_dataset_selects_exact_owner_and_awaits_its_load(self):
        self.run_scenario(r"""
let resolveOwner;const ownerLoad=new Promise(resolve=>resolveOwner=resolve);let pollingOwner=null;
context.API.get=async path=>path==='/api/dataset_builder/list'?[{name:'Book 日本語 #',done_count:0,sample_count:1}]:ownerLoad;
run('dsbStopBatch = () => {}; dsbStartPolling = name => { window.restoredOwner = name; };');
const restore=context.dsbLoadProjects('Book 日本語 #');for(let i=0;i<8;i++){await Promise.resolve();}
assert.strictEqual(run('dsbCurrentProject'),'Book 日本語 #');let settled=false;restore.then(()=>settled=true);await Promise.resolve();assert(!settled);
resolveOwner({running:true,description:'active book',samples:[{text:'original',status:'generating'}],logs:[]});await restore;
assert.strictEqual(context.restoredOwner,'Book 日本語 #');assert.strictEqual(run('dsbBatchRunning'),true);assert.strictEqual(elements['dsb-btn-cancel'].style.display,'');assert.strictEqual(elements['dsb-btn-gen-all'].style.display,'none');
""")

    def test_batch_generation_blocks_row_mutations_and_late_file_import(self):
        self.run_scenario(r'''
const warnings = [];
context.showToast = (...args) => warnings.push(args);
run("dsbCurrentProject = 'A'; dsbRows = [{text:'original',emotion:'warm',seed:0,status:'done',audio_url:'/old.wav'}]; dsbBatchRunning = true;");
const before = plain(run('dsbRows'));
context.dsbUpdateRow(0, 'text', 'changed');
context.dsbRemoveRow(0);
context.dsbAddRow('new', 'new line', 1);
let reader;
context.FileReader = class {
    constructor() { reader = this; }
    readAsText() {}
};
const fileEvent = () => ({target:{files:[{}],value:'file.json'}});
context.dsbImport(fileEvent());
assert.strictEqual(reader, undefined, 'active batch must not start import');
assert.deepStrictEqual(plain(run('dsbRows')), before);
assert.strictEqual(posts.length, 0);
assert.strictEqual(timers.size, 0, 'blocked edits must not schedule an overwrite');
const html = context.dsbBuildRowHtml(run('dsbRows[0]'), 0);
assert.match(html, /<textarea[^>]*disabled/);
assert.match(html, /<input[^>]*disabled/);
assert.match(html, /<button[^>]*disabled[^>]*dsbRemoveRow|<button[^>]*dsbRemoveRow[^>]*disabled/);
run('dsbBatchRunning = false;');
context.dsbImport(fileEvent());
assert(reader);
run('dsbBatchRunning = true;');
reader.onload({target:{result:'[{"text":"imported"}]'}});
assert.deepStrictEqual(plain(run('dsbRows')), before, 'batch started during file read must block import');
run('dsbBatchRunning = false;');
context.dsbUpdateRow(0, 'text', 'allowed');
assert.strictEqual(run('dsbRows[0].text'), 'allowed');
assert.strictEqual(run('dsbRows[0].status'), 'pending');
assert.strictEqual(timers.size, 1);
assert(warnings.length >= 5);
context._startPolling = () => () => {};
context.API.get = async () => ({running:true,samples:[{text:'loaded',status:'done'}]});
await context.dsbLoadProject('A');
assert.strictEqual(run('dsbBatchRunning'), true);
assert.match(context.dsbBuildRowHtml(run('dsbRows[0]'), 0), /<textarea[^>]*disabled/);
context.API.get = async () => ({running:false,samples:[{text:'loaded',status:'done'}]});
await context.dsbLoadProject('A');
assert.strictEqual(run('dsbBatchRunning'), false);
assert.doesNotMatch(context.dsbBuildRowHtml(run('dsbRows[0]'), 0), /<textarea[^>]*disabled/);
''')

    def test_actual_project_switch_restores_idle_controls_and_stops_old_poller(self):
        self.run_scenario(r"""
run("dsbCurrentProject='A'; dsbRows=[{text:'A'}]; dsbBatchRunning=false;");
elements['dsb-project-select'] = {value:'B'};
context.document.getElementById('dsb-btn-gen-all').style.display='none';
context.document.getElementById('dsb-btn-regen-all').style.display='none';
context.document.getElementById('dsb-btn-cancel').style.display='';
let cancelled = 0;
context.cancelled = () => { cancelled++; };
run('dsbPolling = cancelled;');
context.API.get = async url => {
    assert.strictEqual(url,'/api/dataset_builder/status/B');
    return {running:false, samples:[{text:'B',emotion:'calm',status:'done'}]};
};
await context.dsbOnProjectChange();
assert.strictEqual(cancelled,1);
assert.strictEqual(run('dsbCurrentProject'),'B');
assert.strictEqual(run('dsbBatchRunning'),false);
assert.strictEqual(run('dsbPolling'),null);
assert.strictEqual(elements['dsb-btn-gen-all'].style.display,'');
assert.strictEqual(elements['dsb-btn-regen-all'].style.display,'');
assert.strictEqual(elements['dsb-btn-cancel'].style.display,'none');
assert.strictEqual(run('dsbRows[0].text'),'B');
assert.strictEqual(posts.length,0);
""")

    def test_running_or_starting_batch_keeps_project_and_poller(self):
        self.run_scenario(r"""
context.showToast=()=>{};
for(const duringFlush of [false,true]){
 run("dsbCurrentProject='A';dsbRows=[{text:'A'}];dsbBatchRunning=false;");
 elements['dsb-project-select']={value:'B'};
 let cancelled=0;context.cancelled=()=>cancelled++;run('dsbPolling=cancelled;');
 context.API.get=async()=>{throw Error('must not load another project');};
 if(duringFlush){
  let resolve;context.flush=()=>new Promise(done=>resolve=done);run('dsbSaveRowsQueue={flush};');
  const pending=context.dsbOnProjectChange();run('dsbBatchRunning=true;');resolve();await pending;
 }else{run('dsbSaveRowsQueue=null;dsbBatchRunning=true;');await context.dsbOnProjectChange();}
 assert.strictEqual(elements['dsb-project-select'].value,'A');assert.strictEqual(run('dsbCurrentProject'),'A');
 assert.strictEqual(run('dsbRows[0].text'),'A');assert.strictEqual(cancelled,0);assert.strictEqual(run('dsbBatchRunning'),true);
}
""")

    def test_invalid_import_types_preserve_rows_and_schedule_no_save(self):
        self.run_scenario(r"""
const errors = [];
context.showToast = (...args) => errors.push(args);
let reader;
context.FileReader = class { constructor() { reader=this; } readAsText() {} };
run("dsbCurrentProject='A'; dsbRows=[{text:'existing',emotion:'warm',seed:0,status:'done',audio_url:'/existing.wav'}];");
const before=plain(run('dsbRows'));
for (const data of [{}, [null], [1], ['text'], [[]], [true],
    [{text:123}], [{text:false}], [{text:{}}], [{emotion:12}],
    [{instruct:[]}], [{seed:true}], [{seed:{}}],
    [{text:'valid first'},{text:123}]]) {
    const event={target:{files:[{}],value:'dataset.json'}};
    context.dsbImport(event);
    await reader.onload({target:{result:JSON.stringify(data)}});
    assert.deepStrictEqual(plain(run('dsbRows')),before,`Invalid import ${JSON.stringify(data)} must preserve rows`);
    assert.strictEqual(timers.size,0);
    assert.strictEqual(posts.length,0);
    assert.strictEqual(errors.at(-1)[1],'error');
    assert.strictEqual(event.target.value,'');
}
""")

    def test_sample_delete_cancel_and_changed_owner_preserve_rows(self):
        self.run_scenario(r"""
run("dsbCurrentProject='A';dsbRows=[{text:'keep',status:'done',audio_url:'/keep.wav'}];");
context.showConfirm=async()=>false;
await context.dsbRemoveRow(0);
assert.strictEqual(run('dsbRows.length'),1);assert.strictEqual(timers.size,0);
let resolve;context.showConfirm=()=>new Promise(done=>resolve=done);
const pending=context.dsbRemoveRow(0);
run("dsbCurrentProject='B';dsbRows=[{text:'other'}];");resolve(true);await pending;
assert.strictEqual(run('dsbRows[0].text'),'other');assert.strictEqual(timers.size,0);
context.showConfirm=async()=>true;await context.dsbRemoveRow(0);
assert.strictEqual(run('dsbRows.length'),0);assert.strictEqual(timers.size,1);
""")

    def test_import_cancel_and_project_switch_leave_audio_and_rows_untouched(self):
        self.run_scenario(r"""
let reader;context.FileReader=class{constructor(){reader=this;}readAsText(){}};
run("dsbCurrentProject='A';dsbRows=[{text:'keep',status:'done',audio_url:'/keep.wav'}];");
const before=plain(run('dsbRows'));context.showConfirm=async()=>false;
context.dsbImport({target:{files:[{}],value:'file'}});
await reader.onload({target:{result:'[{"text":"new"}]'}});
assert.deepStrictEqual(plain(run('dsbRows')),before);assert.strictEqual(timers.size,0);
context.showConfirm=async()=>true;context.dsbImport({target:{files:[{}],value:'file'}});
run("dsbCurrentProject='B';dsbRows=[{text:'B'}];");
await reader.onload({target:{result:'[{"text":"new"}]'}});
assert.strictEqual(run('dsbRows[0].text'),'B');assert.strictEqual(timers.size,0);
""")

    def test_import_confirmation_refuses_changed_rows_or_new_batch(self):
        self.run_scenario(r"""
let reader;context.FileReader=class{constructor(){reader=this;}readAsText(){}};
context.showToast=()=>{};
for(const change of ['edit','batch']){
 run("dsbCurrentProject='A';dsbRows=[{text:'keep',status:'done',audio_url:'/keep.wav'}];dsbBatchRunning=false;");
 let resolve;context.showConfirm=()=>new Promise(done=>resolve=done);
 context.dsbImport({target:{files:[{}],value:'file'}});
 const pending=reader.onload({target:{result:'[{"text":"new"}]'}});
 if(change==='edit'){run("dsbRows[0].text='edited';");}else{run('dsbBatchRunning=true;');}
 const before=plain(run('dsbRows'));resolve(true);await pending;
 assert.deepStrictEqual(plain(run('dsbRows')),before);assert.strictEqual(timers.size,0);
}
""")

    def test_valid_import_preserves_strings_seed_zero_and_export_round_trip(self):
        self.run_scenario(r"""
let reader;
context.FileReader=class {constructor(){reader=this;} readAsText(){} };
run("dsbCurrentProject='A'; dsbRows=[{text:'old'}];");
context.showConfirm=async()=>true;
const data=[{text:'line',emotion:'calm',seed:0},
    {text:'legacy line',instruct:'warm',seed:'42'},
    {text:'optional'}, {text:null,emotion:null,seed:null}];
context.dsbImport({target:{files:[{}],value:'dataset.json'}});
await reader.onload({target:{result:JSON.stringify(data)}});
assert.deepStrictEqual(plain(run('dsbRows')),[
    {text:'line',emotion:'calm',seed:0,status:'pending',audio_url:null},
    {text:'legacy line',emotion:'warm',seed:'42',status:'pending',audio_url:null},
    {text:'optional',emotion:'',seed:'',status:'pending',audio_url:null},
    {text:'',emotion:'',seed:'',status:'pending',audio_url:null}]);
assert.strictEqual(timers.size,1);
await flushTimers();
assert.strictEqual(posts.length,1);
assert.strictEqual(posts[0].url,'/api/dataset_builder/update_rows');
assert.strictEqual(posts[0].data.name,'A');
assert.strictEqual(posts[0].data.rows[0].seed,0);
let exported, clickCount=0;
context.Blob=class {constructor(parts){exported=JSON.parse(parts[0]);}};
context.URL={createObjectURL:()=>'/blob',revokeObjectURL:()=>{}};
context.document.createElement=()=>({click:()=>{clickCount++;}});
context.dsbExport();
assert.deepStrictEqual(exported,[{emotion:'calm',text:'line',seed:0},
    {emotion:'warm',text:'legacy line',seed:42},
    {emotion:'',text:'optional'}, {emotion:'',text:''}]);
assert.strictEqual(clickCount,1);
""")

    def test_optimize_failure_and_failed_status_refresh_leave_retry_enabled(self):
        self.run_scenario(r"""
const start=statsSource.indexOf('async function refreshLmStudioStatus()');
assert(start>=0);run(statsSource.slice(start));
context.showToast=()=>{};
context.API.post=async()=>{throw new Error('optimization failed');};
context.API.get=async()=>{throw new Error('status unavailable');};
const toggle=context.document.getElementById('lmstudio-optimize-toggle');
toggle.checked=true;toggle.disabled=false;
await context.toggleLmStudioOptimize();
assert.strictEqual(toggle.disabled,false);
assert.strictEqual(toggle.checked,false);
assert.strictEqual(elements['lmstudio-status-badge'].textContent,'Status unavailable');
// Confirmed lack of the CLI retains its existing disabled control.
context.API.get=async()=>({available:false});
await context.toggleLmStudioOptimize();
assert.strictEqual(toggle.disabled,true);
// Successful optimization and status still restore authoritative values.
context.API.post=async()=>({});
context.API.get=async()=>({available:true,loaded:true,optimized:true,context_length:8000,parallel:1});
toggle.checked=true;
await context.toggleLmStudioOptimize();
assert.strictEqual(toggle.disabled,false);assert.strictEqual(toggle.checked,true);
assert.match(elements['lmstudio-status-badge'].textContent,/On \(ctx 8000, parallel 1\)/);
""")

    def test_delete_blocks_active_batch_before_confirmation_and_after_delayed_confirmation(self):
        self.run_scenario(r"""
let deletes=0,confirmations=0,resolveConfirm;
const warnings=[];
context.showToast=(...args)=>warnings.push(args);
context.showConfirm=async()=>{confirmations++;return true;};
context.fetch=async()=>{deletes++;return{ok:true};};
context.API._handleError=async()=>{};
context.API.get=async()=>[];
run("dsbCurrentProject='A';dsbRows=[{text:'keep',status:'done',audio_url:'/old.wav'}];dsbBatchRunning=true;");
const before=plain(run('dsbRows'));
await context.dsbDeleteProject();
assert.strictEqual(deletes,0);
assert.strictEqual(confirmations,0);
assert.strictEqual(run('dsbCurrentProject'),'A');
assert.deepStrictEqual(plain(run('dsbRows')),before);
run('dsbBatchRunning=false;');
context.showConfirm=()=>new Promise(resolve=>{confirmations++;resolveConfirm=resolve;});
const pending=context.dsbDeleteProject();
assert.strictEqual(confirmations,1);
run('dsbBatchRunning=true;');
resolveConfirm(true);await pending;
assert.strictEqual(deletes,0);
assert.strictEqual(run('dsbCurrentProject'),'A');
assert.deepStrictEqual(plain(run('dsbRows')),before);
assert.strictEqual(warnings.length,2);
""")

    def test_idle_delete_still_uses_encoded_project_and_clears_only_after_success(self):
        self.run_scenario(r"""
const deletes=[],warnings=[];
context.showToast=(...args)=>warnings.push(args);
context.showConfirm=async()=>true;
context.fetch=async(url,request)=>{deletes.push({url,method:request.method});return{ok:true};};
context.API._handleError=async()=>{};
context.API.get=async()=>[];
run("dsbCurrentProject='A B';dsbRows=[{text:'remove'}];dsbBatchRunning=false;");
await context.dsbDeleteProject();
assert.deepStrictEqual(deletes,[{url:'/api/dataset_builder/A%20B',method:'DELETE'}]);
assert.strictEqual(run('dsbCurrentProject'),'');
assert.deepStrictEqual(plain(run('dsbRows')),[]);
assert.strictEqual(elements['dsb-form-area'].style.display,'none');
assert.strictEqual(elements['dsb-btn-delete-project'].style.display,'none');
assert.deepStrictEqual(warnings,[]);
""")

    def test_preparer_start_uses_shared_http_error_handling_for_non_json_failures(self):
        self.run_scenario(r"""
const path=require('path');
const core=fs.readFileSync(path.join(path.dirname(process.argv[1]),'app-core.js'),'utf8');
const apiStart=core.indexOf('const API = {'),apiEnd=core.indexOf('function getTaskLogUpdate(',apiStart);
assert(apiStart>=0 && apiEnd>apiStart);run(core.slice(apiStart,apiEnd));
const start=preparerSource.indexOf('let prepBatchQueue ='),end=preparerSource.indexOf('// List/download the dataset ZIPs',start);
assert(start>=0 && end>start);run(preparerSource.slice(start,end));
const audio={name:'fixture.wav'};
elements['prep-batch-mode']={checked:false};elements['prep-model']={value:'model.gguf'};context.setFieldFeedback=()=>{};
elements['prep-audio-file']={removeAttribute(name){delete this[name];},files:[audio]};
elements['prep-source-file']={files:[]};
context.FormData=class{constructor(){this.fields=[];}append(key,value){this.fields.push([key,value]);}};
context.getNumFieldValue=(_id,fallback)=>fallback;
const toasts=[],polls=[],requests=[];
context.showToast=(...args)=>toasts.push(args);
context._pollPreparerLogs=task=>polls.push(task);
const cases=[
 {status:503,statusText:'Service Unavailable',body:'<html>proxy unavailable</html>',expected:'Service Unavailable'},
 {status:502,statusText:'Bad Gateway',body:'',expected:'Bad Gateway'},
 {status:429,statusText:'Too Many Requests',body:'rate limited',expected:'Too Many Requests'},
 {status:422,statusText:'Unprocessable Content',body:JSON.stringify({detail:'fixture denied'}),expected:'fixture denied'},
 {status:400,statusText:'Bad Request',body:JSON.stringify({detail:{message:'a structured error'}}),expected:'a structured error'}];
for(const failure of cases){
 context.fetch=async(url,request)=>{
  requests.push(url);
  assert.strictEqual(request.method,'POST');
  assert.strictEqual(request.body.fields.find(([key])=>key==='audio_file')[1],audio);
  return new Response(failure.body,{status:failure.status,statusText:failure.statusText});
 };
 await context.startPreparer();
 assert(toasts.at(-1)[0].includes('Check preparer task status and output files'));assert(toasts.at(-1)[0].includes('Details: '+failure.expected));assert.strictEqual(toasts.at(-1)[1],'error');
 assert.strictEqual(elements['btn-prep-start'].disabled,false);
 assert.strictEqual(elements['btn-prep-cancel'].style.display,'none');
 assert.strictEqual(polls.length,0);
}
context.fetch=async()=>new Response(JSON.stringify({status:'started'}),{status:200});
await context.startPreparer();
assert.deepStrictEqual(polls,['preparer']);
assert.strictEqual(elements['btn-prep-start'].disabled,true);
assert.strictEqual(elements['btn-prep-cancel'].style.display,'inline-block');
assert.strictEqual(toasts.length,cases.length);
assert.deepStrictEqual(requests,Array(cases.length).fill('/api/preparer/start'));
""")

    def test_batch_preparer_keeps_file_objects_and_sends_actual_multipart_bytes(self):
        self.run_scenario(r"""
const path=require('path');
const {File}=require('buffer');
const core=fs.readFileSync(path.join(path.dirname(process.argv[1]),'app-core.js'),'utf8');
const apiStart=core.indexOf('const API = {'),apiEnd=core.indexOf('function getTaskLogUpdate(',apiStart);
run(core.slice(apiStart,apiEnd));
const start=preparerSource.indexOf('let prepBatchQueue ='),end=preparerSource.indexOf('// List/download the dataset ZIPs',start);
assert(start>=0 && end>start);run(preparerSource.slice(start,end));
context.document.createElement=()=>({innerHTML:'',firstElementChild:{appendChild(){}}});
context.createAudioChannelPicker=()=>({getSelection:()=>({channel:'mix',token:null}),dispose(){}});
elements['prep-batch-queue-body']={innerHTML:'',appendChild(){}};
elements['prep-batch-mode']={checked:true};elements['prep-model']={value:'model.gguf'};context.setFieldFeedback=()=>{};
elements['prep-batch-files']={files:[new File(['local first bytes'],'first #.wav'),new File(['local second bytes'],'二.wav')]};
context.FormData=FormData;
context.getNumFieldValue=(_id,fallback)=>fallback;
const toasts=[],polls=[],requests=[];
context.showToast=(...args)=>toasts.push(args);
context._pollPreparerLogs=task=>polls.push(task);
context.onPrepBatchFilesChange();
const selected=elements['prep-batch-files'].files;
assert.strictEqual(run('prepBatchQueue[0].audio'),selected[0]);
assert.strictEqual(run('prepBatchQueue[1].audio'),selected[1]);
context.fetch=async(url,request)=>{
 requests.push(url);
 assert.strictEqual(request.method,'POST');
 assert(request.body instanceof FormData);
 const files=request.body.getAll('audio_files');
 assert.deepStrictEqual(files.map(file=>file.name),['first #.wav','二.wav']);
 assert.deepStrictEqual(await Promise.all(files.map(async file=>Buffer.from(await file.arrayBuffer()).toString())),['local first bytes','local second bytes']);
 const config=JSON.parse(request.body.get('config_json'));
 assert.deepStrictEqual(config.tasks,[{audio_channel:'mix',preview_token:'',audio_filename:'first #.wav',output_filename:'voice_dataset_first #.zip'},
                                     {audio_channel:'mix',preview_token:'',audio_filename:'二.wav',output_filename:'voice_dataset_二.zip'}]);
 // Changing the picker after the request was built cannot replace its captured bytes.
 elements['prep-batch-files'].files=[new File(['replacement'],'other.wav')];
 context.onPrepBatchFilesChange();
 return new Response(JSON.stringify({status:'started',task_count:2}),{status:200});
};
await context.startPreparer();
assert.deepStrictEqual(requests,['/api/preparer/batch/upload_start']);
assert.deepStrictEqual(polls,['batch_preparer']);
assert.strictEqual(posts.length,0,'batch must not post names as a JSON-only request');
assert.strictEqual(toasts.length,1);assert(toasts[0][0].includes('finish'));assert.strictEqual(run('prepBatchQueue[0].audio'),selected[0]);
// The preceding accepted run has completed before testing a later start failure.
run('_applyPreparerControls(null)');
// Restore the original selection and exercise a plain-text proxy failure.
elements['prep-batch-files'].files=selected;context.onPrepBatchFilesChange();
context.fetch=async()=>new Response('proxy limit',{status:413,statusText:'Payload Too Large'});
await context.startPreparer();
assert.match(toasts.at(-1)[0],/Batch preparer start is unconfirmed.*output files.*Payload Too Large/);
assert.strictEqual(elements['btn-prep-start'].disabled,false);
assert.strictEqual(elements['btn-prep-cancel'].style.display,'none');
assert.strictEqual(polls.length,1,'failure must not start a status poll');
""")

    def test_dataset_poll_logs_append_preserve_history_and_reject_old_owner(self):
        self.run_scenario(r'''
let poll;context._startPolling=(key,fetch,options)=>{poll=options;return ()=>{};};
run("dsbCurrentProject='Book';dsbBatchRunning=true;");context.dsbStartPolling('Book');
const el=context.document.getElementById('dsb-logs');let text='',replaces=0,appends=0;
Object.defineProperty(el,'innerText',{get:()=>text,set:value=>{text=value;replaces++;}});
el.appendChild=node=>{text+=node.textContent;appends++;};el.scrollHeight=1000;el.clientHeight=100;
const tick=logs=>poll.onTick({running:true,run_id:'one',logs,samples:[]});
tick(['first','second']);assert.strictEqual(el.scrollTop,1000);el.scrollTop=200;
tick(['first','second','third']);assert.strictEqual(el.scrollTop,200);assert.strictEqual(appends,1);assert.strictEqual(replaces,1);
tick(['first','second','third']);assert.strictEqual(appends,1);assert.strictEqual(replaces,1);
tick(['second','third','fourth']);assert.strictEqual(text,'second\nthird\nfourth');assert.strictEqual(el.scrollTop,200);
tick([]);assert.strictEqual(text,'','empty run logs clear stale text');
poll.onTick({running:false,ownership_unconfirmed:true,status:'failed',logs:['Win32 error 5; end PIDs 9001, 9002 in Task Manager'],samples:[]});
assert.strictEqual(run('dsbBatchRunning'),true,'retained ownership must keep dataset edits blocked');
assert.strictEqual(poll.doneCheck({running:false,ownership_unconfirmed:true}),false,'retained job is not complete');
assert.match(text,/Task Manager/,'recovery instructions stay visible');
const retainedText=text;run("dsbCurrentProject='Other';");tick(['old owner']);assert.strictEqual(text,retainedText,'stale owner cannot repaint logs');
''')

    def test_scenario_must_finish_its_awaited_assertions(self):
        with self.assertRaisesRegex(AssertionError, 'unfinished-await'):
            self.run_scenario("setScenarioPhase('unfinished-await'); await new Promise(() => {});")

    def test_scenario_timeout_reports_the_last_phase(self):
        with self.assertRaisesRegex(AssertionError, 'held-response'):
            self.run_scenario(
                "setScenarioPhase('held-response'); setInterval(() => {}, 1000); await new Promise(() => {});",
                timeout=1)

    def test_scenario_startup_is_bounded_separately_from_the_scenario(self):
        with patch.object(subprocess, 'Popen', _NeverStartingNode):
            with self.assertRaisesRegex(
                    AssertionError, r'(?s)did not start within 0.05s.*PHASE 0.5 setup'):
                self.run_scenario('', startup_timeout=0.05)

    def test_scenario_startup_allowance_is_not_spent_on_the_scenario_bound(self):
        # A cold Windows spawn can outlast the scenario's 20s operation bound.
        # Model that cost as startup: the scenario itself must still get its own
        # 0.05s before it is killed, so this must complete instead of timing out.
        with patch.object(subprocess, 'Popen', _DelayedStartNode):
            self.run_scenario('', timeout=0.05, startup_timeout=5)

    def test_scenario_timeout_kills_node_and_bounds_pipe_drain(self):
        for original_stderr, drain_stderr, expected in (
            (None, b'PHASE 0.1 scenario-start\n', 'PHASE 0.1 scenario-start'),
            (None, None, 'No Node phase trace available after the scenario started.'),
            # Model a drain timeout that carries no stderr to pin the fallback
            # to the original timeout's trace.
            (b'PHASE 0.2 original-timeout\n', None, 'PHASE 0.2 original-timeout'),
        ):
            process = Mock()
            process.communicate.side_effect = [
                subprocess.TimeoutExpired('node', 1, stderr=original_stderr),
                subprocess.TimeoutExpired('node', 5, stderr=drain_stderr),
            ]

            def start_node(*args, **kwargs):
                Path(kwargs['env']['AA2_SCENARIO_READY']).touch()
                return process

            with self.subTest(original_stderr=original_stderr,
                              drain_stderr=drain_stderr), patch.object(
                    subprocess, 'Popen', side_effect=start_node):
                with self.assertRaisesRegex(
                        AssertionError, rf'(?s)timed out after 1s.*{expected}'):
                    self.run_scenario('', timeout=1)
                self.assertEqual([call.communicate(timeout=1), call.kill(),
                                  call.communicate(timeout=5)], process.mock_calls)

    def test_node_exit_before_the_handshake_fails_even_with_status_zero(self):
        for exit_code, trace, expected in (
            (0, '', r'(?s)exited before the scenario started.*No Node phase marker'),
            (3, 'node could not launch', 'node could not launch'),
        ):
            process = Mock(returncode=exit_code)
            process.poll.return_value = exit_code
            process.communicate.return_value = ('', trace)
            with self.subTest(exit_code=exit_code), patch.object(
                    subprocess, 'Popen', return_value=process):
                with self.assertRaisesRegex(AssertionError, expected):
                    self.run_scenario('')
                process.kill.assert_not_called()

    def run_scenario(self, scenario, *, timeout=20, startup_timeout=60):
        # CONDITION THE SCENARIO, NOT THE SPAWN. #2412: both held-save scenarios
        # timed out at exactly 20s on windows-portability with "No Node phase
        # marker received (process startup/setup)", then the third scenario in
        # this module passed in four seconds. Node had not executed its first
        # statement, so a cold Windows spawn, not the scenario, consumed the
        # budget. The startup handshake is bounded separately (and generously,
        # like start_adapter_fixture_process in test_support); the scenario body
        # keeps its original operation bound so a genuinely stuck scenario still
        # fails there. Node writes the ready file at scenario-start.
        setup = r'''
const assert = require('assert');
const scenarioStarted = performance.now();
const scenarioReadyFile = process.env.AA2_SCENARIO_READY || '';
let scenarioPhase = 'setup';
function setScenarioPhase(name) {
    scenarioPhase = name;
    console.error('PHASE ' + (performance.now() - scenarioStarted).toFixed(1) + ' ' + name);
}
setScenarioPhase('setup');
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8');
const jsDir = path.dirname(process.argv[1]);
const statsSource = fs.readFileSync(path.join(jsDir, 'app-kishirika-system-stats.js'), 'utf8');
const preparerSource = fs.readFileSync(path.join(jsDir, 'app-kishirika-preparer.js'), 'utf8');
const core = fs.readFileSync(process.argv[2], 'utf8');
const queueStart = core.indexOf('function createSerializedSaveQueue(');
const queueEnd = core.indexOf('// --- API Helpers ---', queueStart);
assert(queueStart >= 0 && queueEnd > queueStart);
const end = source.indexOf('// Persist on input changes');
assert(end > 0);
const elements = {};
const posts = [];
const timers = new Map();
let nextTimer = 1;
const context = {
    localStorage: {removeItem() {}},
    document: {createTextNode: text => ({textContent:text}), getElementById(id) {
        if (!elements[id]) {
            elements[id] = {removeAttribute(name) {delete this[name];}, value: '', style: {}, innerHTML: '', innerText: '', scrollHeight:0, clientHeight:0, scrollTop:0, appendChild(node) { this.innerText += node.textContent; }};
        }
        return elements[id];
    }},
    API: {post: async (url, data) => { posts.push({url, data}); return {status:'ok'}; }},
    console: {error() {}},
    showToast() { throw new Error('unexpected toast'); },
    _toastSaveError() { throw new Error('unexpected save error'); },
    escapeHtml: value => String(value),
    // The Dataset Builder reads every visible message through t(); these
    // harnesses provide the English fallback (with its {values}) so the
    // behaviour under test is unchanged while the source keeps its literal English.
    t: (key, english, values = {}) => english.replace(/\{(\w+)\}/g, (match, name) => Object.hasOwn(values, name) ? String(values[name]) : match),
    formatUiSafetyText: (key, english) => english,
    taskStatusLabel:status=>status,formatUiDate:value=>String(value),
    setTimeout(callback) { const id = nextTimer++; timers.set(id, callback); return id; },
    clearTimeout(id) { timers.delete(id); }
};
context.window = context;
vm.createContext(context);vm.runInContext(core.slice(core.indexOf('function showActionError('),core.indexOf('function showConfirm(')),context);
vm.runInContext(core.slice(queueStart, queueEnd), context);
const escapeStart=core.indexOf('function escapeHtml('),escapeEnd=core.indexOf('// Parse a numeric input',escapeStart);
vm.runInContext(core.slice(escapeStart,escapeEnd),context);
const progressStart=core.indexOf('// --- Textured progress bars (#2042) ---'),progressEnd=core.indexOf('// --- End textured progress bars ---');
assert(progressStart>=0&&progressEnd>progressStart,'textured progress component missing');
vm.runInContext(core.slice(progressStart,progressEnd),context);
// The bar's label is the app's one translated task name.
const labelStart=core.indexOf('function getTaskLabel('),labelEnd=core.indexOf('function taskStatusLabel(',labelStart);
assert(labelStart>=0&&labelEnd>labelStart,'task label resolver missing');
vm.runInContext(core.slice(labelStart,labelEnd),context);
const failureStart=core.indexOf('function isTaskFailed(');vm.runInContext(core.slice(failureStart,core.indexOf('// --- Desktop notifications ---',failureStart)),context);
const outcomeStart=core.indexOf('function getTaskCompletionOutcome(');vm.runInContext(core.slice(outcomeStart,core.indexOf('function notifyJobDone(',outcomeStart)),context);
const logsStart=core.indexOf('function getTaskLogUpdate(');
vm.runInContext(core.slice(logsStart,core.indexOf('// --- Setup Tab ---',logsStart)),context);
vm.runInContext(source.slice(0, end), context);
const run = code => vm.runInContext(code, context);
// Rendering is unrelated to request ownership; progress uses its actual renderer.
run('dsbRenderTable = () => {};');
const plain = value => JSON.parse(JSON.stringify(value));
async function flushTimers() {
    setScenarioPhase('flush-timers');
    for (const [id, callback] of [...timers]) {
        timers.delete(id);
        await callback();
    }
    await new Promise(resolve => setImmediate(resolve));
}
'''
        script = setup + r'''
let scenarioCompleted = false;
process.on('beforeExit', () => {
    assert(scenarioCompleted || process.exitCode, 'Scenario did not complete: ' + scenarioPhase);
});
(async () => {
setScenarioPhase('scenario-start');
if (scenarioReadyFile) fs.writeFileSync(scenarioReadyFile, '');
''' + scenario + r'''
scenarioCompleted = true;
setScenarioPhase('scenario-complete');
})().catch(error => { console.error(error); process.exitCode = 1; });
'''
        with tempfile.TemporaryDirectory() as ready_root:
            ready = Path(ready_root) / 'scenario-start'
            process = subprocess.Popen(
                ["node", "-e", script, str(SOURCE), str((build_frontend_js_dir() / 'app-core.js'))],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                env={**os.environ, 'AA2_SCENARIO_READY': str(ready)})
            _await_node_scenario_start(process, ready, startup_timeout=startup_timeout)
            try:
                _, trace = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired as error:
                trace = _kill_and_collect(process) or error.stderr
                raise self.failureException(
                    f'Node scenario timed out after {timeout}s; phase trace:\n'
                    + _node_phase_trace(trace, started=ready.exists())) from None
            self.assertEqual(0, process.returncode, trace)
            self.assertTrue(ready.exists(), 'Node exited before the scenario started.\n'
                            + _node_phase_trace(trace))

    def test_debounced_metadata_and_rows_stay_with_originating_project(self):
        self.run_scenario(r'''
run("dsbCurrentProject = 'A'; dsbRows = [{emotion:'warm',text:' first ',seed:0}];");
context.document.getElementById('dsb-description').value = 'voice A';
context.document.getElementById('dsb-global-seed').value = '0';
run('dsbSaveForm(); dsbSaveRows();');
run("dsbRows[0].text = 'unscheduled mutation'; dsbCurrentProject = 'B'; dsbRows = [{emotion:'cold',text:'second',seed:2}];");
elements['dsb-description'].value = 'voice B';
elements['dsb-global-seed'].value = '2';
await flushTimers();
assert.deepStrictEqual(plain(posts), [
    {url:'/api/dataset_builder/update_meta',data:{name:'A',description:'voice A',global_seed:'0'}},
    {url:'/api/dataset_builder/update_rows',data:{name:'A',rows:[{emotion:'warm',text:'first',seed:0}]}}
]);
// Same-project debounce still sends the latest scheduled edit only.
posts.length = 0;
run('dsbSaveForm(); dsbSaveRows();');
elements['dsb-description'].value = 'voice B edited';
run("dsbRows[0].text = 'second edited'; dsbSaveForm(); dsbSaveRows();");
await flushTimers();
assert.strictEqual(posts.length, 2);
assert.strictEqual(posts[0].data.name, 'B');
assert.strictEqual(posts[0].data.description, 'voice B edited');
assert.strictEqual(posts[1].data.rows[0].text, 'second edited');
''')

    def test_reference_choices_follow_indices_and_project_without_count_change(self):
        self.run_scenario(r'''
run("dsbCurrentProject = 'A'; dsbRows = []; dsbUpdateProgress();");
assert.match(elements['dsb-ref-select'].innerHTML, /No completed samples/);
run("dsbRows = [{status:'done',text:'A'}, {status:'pending',text:'unused'}]; dsbUpdateProgress();");
assert.match(elements['dsb-ref-select'].innerHTML, /value="0"/);
run("dsbCurrentProject = 'B'; dsbRows = [{status:'pending'}, {status:'done',text:'B'}]; dsbUpdateProgress();");
assert.match(elements['dsb-ref-select'].innerHTML, /value="1"/);
assert.doesNotMatch(elements['dsb-ref-select'].innerHTML, /value="0"/);
// Replacing a completed index at the same count within one project also refreshes.
run("dsbRows = [{status:'done',text:'B moved'}, {status:'pending'}]; dsbUpdateProgress();");
assert.match(elements['dsb-ref-select'].innerHTML, /value="0"/);
// Same index in a different project must show that project's label.
run("dsbCurrentProject = 'C'; dsbRows = [{status:'done',text:'C current'}]; dsbUpdateProgress();");
assert.match(elements['dsb-ref-select'].innerHTML, /C current/);
''')

    def test_generation_responses_ignore_switched_removed_and_replaced_rows(self):
        self.run_scenario(r'''
for (const fail of [false, true]) {
    for (const change of ['project', 'remove', 'replace', 'shift', 'text', 'emotion', 'seed']) {
        run("dsbCurrentProject = 'A'; dsbRows = [{emotion:'',text:'first',seed:''}, {emotion:'',text:'second',seed:''}];");
        context.document.getElementById('dsb-description').value = 'voice';
        let resolve, reject;
        context.API.post = () => new Promise((yes, no) => { resolve = yes; reject = no; });
        const pending = context.dsbGenSample(0);
        await new Promise(resolve => setImmediate(resolve));
        assert.strictEqual(run('dsbRows[0].status'), 'generating');
        if (change === 'project') {
            run("dsbCurrentProject = 'B'; dsbRows = [{text:'other',status:'pending'}];");
        } else if (change === 'remove') {
            run('dsbRows = [];');
        } else if (change === 'replace') {
            run("dsbRows[0] = {text:'replacement',status:'pending'};");
        } else if (['text', 'emotion', 'seed'].includes(change)) {
            // Simulate external row replacement; user edits are blocked during generation.
            run(`dsbRows[0][${JSON.stringify(change)}]='edited';`);
        } else {
            run('dsbRows.shift();');
        }
        const before = plain(run('dsbRows'));
        if (fail) { reject(new Error('generation failed')); }
        else { resolve({audio_url:'/A/old.wav'}); }
        await pending;
        assert.deepStrictEqual(plain(run('dsbRows')), before, change);
    }
}
// Current row still accepts success and error results. Stale results above must not toast.
const toasts = [];
context.showToast = (...args) => toasts.push(args);
for (const fail of [false, true]) {
    run("dsbCurrentProject = 'A'; dsbRows = [{emotion:'',text:'first',seed:''}];");
    context.API.post = async () => {
        if (fail) { throw new Error('generation failed'); }
        return {audio_url:'/A/current.wav'};
    };
    await context.dsbGenSample(0);
    assert.strictEqual(run('dsbRows[0].status'), fail ? 'error' : 'done');
    if (!fail) { assert.strictEqual(run('dsbRows[0].audio_url'), '/A/current.wav'); }
    assert.strictEqual(toasts.length, fail ? 1 : 0);
    if (fail) {
        assert(run('dsbRows[0].error').includes('Check the sample audio and dataset task status'));assert(run('dsbRows[0].error').includes('Details: generation failed'));
        assert.strictEqual(toasts[0][0],run('dsbRows[0].error'));assert.strictEqual(toasts[0][1],'error');
    }
}
''')

    def test_refresh_failure_keeps_loaded_rows_but_failed_switch_disarms_saves(self):
        self.run_scenario(r"""
context.showToast=()=>{};run("dsbCurrentProject='A';");
context.API.get=async()=>({description:'voice A',samples:[{text:'A saved',status:'done',audio_url:'/A.wav'}]});
await context.dsbLoadProject('A');const before=plain(run('dsbRows'));
context.API.get=async()=>{throw Error('offline');};await context.dsbLoadProject('A');
assert.strictEqual(run('dsbCurrentProject'),'A');assert.deepStrictEqual(plain(run('dsbRows')),before);
assert.match(elements['dsb-project-load-status'].innerHTML,/last loaded version/);assert.match(elements['dsb-project-load-status'].innerHTML,/Retry/);
run("dsbCurrentProject='B';");await context.dsbLoadProject('B');
assert.strictEqual(run('dsbCurrentProject'),'');assert.deepStrictEqual(plain(run('dsbRows')),[]);
context.dsbSaveRows();assert.strictEqual(timers.size,0);assert.strictEqual(posts.length,0);
assert.match(elements['dsb-project-load-status'].innerHTML,/Could not load dataset/);
""")

    def test_late_project_loads_cannot_overwrite_a_new_selection_or_reload(self):
        self.run_scenario(r'''
for (const fail of [false, true]) {
    for (const reload of [false, true]) {
        run("dsbCurrentProject = 'A'; dsbRows = [];");
        let resolve, reject;
        context.API.get = () => new Promise((yes,no) => {resolve=yes;reject=no;});
        const oldLoad = context.dsbLoadProject('A');
        await new Promise(resolve => setImmediate(resolve));
        run("dsbCurrentProject = 'B';");
        context.API.get = async () => ({description:'B current',samples:[{text:'B'}]});
        await context.dsbLoadProject('B');
        if (reload) {
            run("dsbCurrentProject = 'A';");
            context.API.get = async () => ({description:'A new',samples:[{text:'A new'}]});
            await context.dsbLoadProject('A');
        }
        const before = plain(run('dsbRows'));
        const description = elements['dsb-description'].value;
        if (fail) { reject(new Error('old project offline')); }
        else { resolve({description:'A old',samples:[{text:'A old'}]}); }
        await oldLoad;
        assert.deepStrictEqual(plain(run('dsbRows')), before);
        assert.strictEqual(elements['dsb-description'].value, description);
        assert.strictEqual(run('dsbCurrentProject'), reload ? 'A' : 'B');
    }
}
''')

    def test_project_switch_stops_old_poll_and_old_callbacks_ignore_current_rows(self):
        self.run_scenario(r'''
let stopped = 0;
let callbacks;
context._startPolling = (_key,_fetch,handlers) => { callbacks=handlers; return () => {stopped++;}; };
run("dsbCurrentProject = 'A'; dsbRows = [{text:'A',status:'generating'}]; dsbBatchRunning = true;");
context.dsbStartPolling('A');
const oldCallbacks = callbacks;
// A completed batch allows switching; late responses still belong to A.
run('dsbBatchRunning = false;');
elements['dsb-project-select'] = {value:'B'};
context.API.get = async () => ({samples:[{text:'B',status:'pending'}],running:false});
await context.dsbOnProjectChange();
assert.strictEqual(stopped, 1);
assert.strictEqual(run('dsbBatchRunning'), false);
const before = plain(run('dsbRows'));
oldCallbacks.onTick({running:true,samples:[{status:'done',audio_url:'/A.wav'}],logs:['old logs']});
oldCallbacks.onDone();
assert.deepStrictEqual(plain(run('dsbRows')), before);
assert.strictEqual(run('dsbBatchRunning'), false);
assert.strictEqual(stopped, 1);
// Starting another poll still cancels the previous poll once.
run("dsbCurrentProject = 'B';");
context.dsbStartPolling('B');
context.dsbStartPolling('B');
assert.strictEqual(stopped, 2);
''')

    def test_material_row_edit_clears_stale_audio_and_reference_eligibility(self):
        self.run_scenario(r'''
run('dsbRenderTable = () => dsbUpdateProgress();');
run("dsbCurrentProject = 'A';");
for (const [field,value] of [['text','new text'],['emotion','new emotion'],['seed','4']]) {
    run("dsbRows = [{text:'old text',emotion:'old emotion',seed:'3',status:'done',audio_url:'/old.wav'}];");
    run('dsbUpdateProgress();');
    context.dsbUpdateRow(0,field,value);
    assert.strictEqual(run('dsbRows[0].status'), 'pending');
    assert.strictEqual(run('dsbRows[0].audio_url'), null);
    assert.match(elements['dsb-ref-select'].innerHTML, /No completed samples/);
}
run("dsbRows = [{text:'same',emotion:'warm',seed:'3',status:'done',audio_url:'/current.wav'}];");
context.dsbUpdateRow(0,'text','same');
assert.strictEqual(run('dsbRows[0].status'), 'done');
assert.strictEqual(run('dsbRows[0].audio_url'), '/current.wav');
''')


if __name__ == "__main__":
    unittest.main()
