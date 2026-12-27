"""Actual render/review polling callbacks report worker and per-item outcomes."""
from pathlib import Path
import os
import subprocess
import unittest

from tests.test_chunk_refresh_js import SETUP
from tests.frontend_source import build_frontend_js_dir
STATIC = Path(__file__).resolve().parent.parent / 'static'
SOURCE = Path(os.environ.get('BATCH_COMPLETION_SOURCE', (build_frontend_js_dir() / 'app-core.js')))
RENDER_SETUP = r'''
run("chunkSnapshotBook=currentBookFilename;chunkSnapshotBookToken='fixture-token';");
let poll,snapshot=[],audio={running:true};const toasts=[],drifts=[],requests=[];
ctx.ensureEditorRenderSnapshot=async()=>[1,2,3,4,5,6].map(id=>chunk(id));
ctx.showToast=(message,tone)=>toasts.push({message,tone});ctx.showConfirm=async()=>true;
ctx.cancelRender=()=>run('isRenderingAll=false');ctx.runDriftCheck=ids=>drifts.push(Array.from(ids));
ctx._startPolling=(key,fetch,options)=>{assert.strictEqual(key,'render_batch');poll={fetch,...options};};ctx.API.post=async()=>({});
ctx.API.get=async url=>{requests.push(url);if(url==='/api/status/audio'){return audio;}assert.ok(url.startsWith('/api/chunks/status'));return snapshot;};
if(source.includes('function getBatchOutcome(')){run(source.slice(source.indexOf('function getBatchOutcome('),source.indexOf('function pollReviewBatch()')));}
run(source.slice(source.indexOf('async function _runBatchRender('),source.indexOf('window.renderAll =')));
const startBatch=()=>ctx._runBatchRender('/fixture',false,{label:'fixture',describeStart:()=>''});
'''


class BatchCompletionJsTests(unittest.TestCase):
    def run_js(self, code, setup=SETUP + RENDER_SETUP):
        script = setup + '\n(async()=>{\n' + code + '\n})().catch(e=>{console.error(e);process.exitCode=1;});'
        result = subprocess.run(['node', '-e', script, str(SOURCE), str(STATIC / 'index.html')], capture_output=True, text=True, timeout=10)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_pending_start_and_done_chunks_do_not_finish_before_worker_stops(self):
        self.run_js(r'''
await startBatch();snapshot=[1,2,3,4,5,6].map(id=>chunk(id));
let data=await poll.fetch();assert.strictEqual(poll.doneCheck(data),false,'pending startup still belongs to running worker');assert.strictEqual(timers.size,0);
snapshot=snapshot.map(c=>({...c,status:'done'}));data=await poll.fetch();assert.strictEqual(poll.doneCheck(data),false,'done chunks alone do not end worker lifecycle');
audio={running:false,status:'failed',ownership_unconfirmed:true};data=await poll.fetch();assert.strictEqual(poll.doneCheck(data),false,'a failed worker holding processes is not a completed batch');assert.strictEqual(run('isRenderingAll'),true);
audio={running:false};data=await poll.fetch();assert.strictEqual(poll.doneCheck(data),true);await poll.onDone(data);
assert.deepStrictEqual(toasts,[{message:'Batch complete: 6 succeeded, 0 failed, 0 cancelled, 0 unfinished',tone:'success'}]);assert.deepStrictEqual(drifts,[[1,2,3,4,5,6]]);
assert.deepStrictEqual(requests.map(url=>url.split('?')[0]),Array(4).fill(['/api/status/audio','/api/chunks/status']).flat());assert.strictEqual(timers.size,0);
''')

    def test_terminal_partial_results_count_pending_skipped_missing_and_cancelled(self):
        self.run_js(r'''
await startBatch();audio={running:false};snapshot=[chunk(1,'done'),chunk(2,'error'),chunk(3,'cancelled'),chunk(4,'skipped'),chunk(5,'pending'),chunk(999,'done')];
const data=await poll.fetch();assert.strictEqual(poll.doneCheck(data),true);await poll.onDone(data);
assert.deepStrictEqual(toasts,[{message:'Batch incomplete: 1 succeeded, 1 failed, 1 cancelled, 3 unfinished',tone:'warning'}]);assert.deepStrictEqual(drifts,[[1]]);
await startBatch();snapshot=[];const empty=await poll.fetch();await poll.onDone(empty);assert.strictEqual(toasts.at(-1).message,'Batch incomplete: 0 succeeded, 0 failed, 0 cancelled, 6 unfinished');assert.strictEqual(drifts.length,1);
''')

    def test_unavailable_status_rejects_poll_and_manual_cancel_does_not_show_success(self):
        self.run_js(r'''
await startBatch();audio={};await assert.rejects(poll.fetch(),/Audio task status is unavailable/);assert.deepStrictEqual(requests,['/api/status/audio']);assert.strictEqual(toasts.length,0);assert.strictEqual(run('isRenderingAll'),true);
audio={running:true};snapshot=[chunk(1,'pending')];const data=await poll.fetch();ctx.cancelRender();assert.strictEqual(poll.doneCheck(data),true);await poll.onDone(data);assert.strictEqual(toasts.length,0);assert.strictEqual(drifts.length,0);
''')

    def test_actual_review_callback_reports_counts_and_preserves_recovery_controls(self):
        setup = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert'),source=fs.readFileSync(process.argv[1],'utf8');
const fields={},recovery=[],notifications=[];let poll;
const refreshReviewRestart=()=>{};
const el=id=>fields[id]||(fields[id]={style:{},disabled:true,innerHTML:''});
const ctx={document:{getElementById:el},API:{},createTaskLogRenderer:()=>()=>{},_startPolling:(key,fetch,options)=>{assert.strictEqual(key,'batch_review');poll=options;},_showTaskRecoveryPanel:(...args)=>recovery.push(args),notifyJobDone:task=>notifications.push(task)};
ctx.refreshReviewRestart=refreshReviewRestart;
vm.createContext(ctx),ctx.t=ctx.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),ctx.formatUiSafetyText=ctx.formatUiSafetyText||((key,english,values=Object())=>ctx.t(key,english,values)),ctx.tSafety=ctx.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',ctx.t(key,english,values)],['secondary',null]]));Object.assign(ctx,{t:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),formatUiSafetyText:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),tSafety:(k,e,v={})=>({primary:'',secondary:null}),renderUiSafety:(target,k,e,v={})=>{target.textContent=String(e);},getIntlUiLocale:()=> 'en',escapeHtml:value=>String(value)});const begin=source.includes('function getBatchOutcome(')?source.indexOf('function getBatchOutcome('):source.indexOf('function pollReviewBatch()');
vm.runInContext(source.slice(begin,source.indexOf('// --- Persona Generation ---',begin)),ctx);
'''
        self.run_js(r'''
ctx.pollReviewBatch();
for(const [statuses,status,label,counts] of [  // The server clears `cancel` when the job stops, and says 'cancelled' in `status`.
 [['done','failed','incomplete','pending'],'idle','incomplete','1 completed, 1 failed, 0 cancelled, 2 unfinished'],
 [['done','done'],'idle','complete','2 completed, 0 failed, 0 cancelled, 0 unfinished'],
 [['done','cancelled','pending'],'cancelled','stopped','1 completed, 0 failed, 1 cancelled, 1 unfinished'],
 [['done','pending'],'cancelled','stopped','1 completed, 0 failed, 0 cancelled, 1 unfinished'],
 [[],'idle','incomplete','0 completed, 0 failed, 0 cancelled, 0 unfinished']]){
 const state={running:false,cancel:false,status,tasks:statuses.map(status=>({status}))};const before=JSON.stringify(state);poll.onDone(state);
 assert.strictEqual(el('review-batch-status-msg').innerHTML,`<span class="${label==='complete'?'text-success':'text-warning'}">Batch review ${label}: ${counts}.</span>`);
 assert.strictEqual(el('btn-review-batch-start').disabled,false);assert.strictEqual(el('btn-pause-batch-review').style.display,'none');assert.strictEqual(el('btn-cancel-batch-review').style.display,'none');
 assert.strictEqual(recovery.at(-1)[2],state);assert.strictEqual(notifications.at(-1),'batch_review');assert.strictEqual(JSON.stringify(state),before);
}
assert.strictEqual(recovery.length,5);assert.strictEqual(notifications.length,5);
''', setup)

    def test_batch_option_checkboxes_keep_merge_and_discovery_consistent(self):
        setup = SETUP + r'''
run(source.slice(source.indexOf('function _isReviewDedupeChecked()'), source.indexOf('function _isLiteralSourcePreservingChecked()')));
run(source.slice(source.indexOf('let reviewBatchSelected ='), source.indexOf('// --- Shared helpers for saved-script checkbox pickers')));
run(source.slice(source.indexOf('async function startBatchReview('), source.indexOf('// --- Nickname discovery + alias editor ---')));
Object.assign(ctx, {
    loadReviewBatchScripts: () => {}, refreshReviewRestart: () => {},
    confirmIfRemote: async () => true, applyReviewContextWindow: () => 0,
    syncReviewRestartButtons: () => {}, _resetPauseBtn: () => {}, pollReviewBatch: () => {},
});
ctx.document.querySelectorAll = () => [{dataset: {name: 'book'}}];
const submitted = [];
ctx.API.post = async (url, payload) => {
    assert.strictEqual(url, '/api/review_script/batch/start');
    submitted.push([payload.dedupe_speakers, payload.find_nicknames, payload.bidirectional]);
};
const reviewMarkup = fs.readFileSync(process.argv[2], 'utf8');
const mode = 'review-batch-mode', merge = 'review-dedupe-speakers';
const discover = 'review-batch-find-nicknames', twoPass = 'review-batch-bidirectional';
function change(id, checked) {
    const input = reviewMarkup.match(new RegExp('<input[^>]*id="' + id + '"[^>]*>'))[0];
    const handler = input.match(/onchange="([^"]+)"/)[1];
    ctx.changedControl = element(id);
    ctx.changedControl.checked = checked;
    run('(function(){' + handler + ';}).call(changedControl)');
}
async function expectPayload(flags) {
    await ctx.startBatchReview();
    assert.deepStrictEqual(submitted.at(-1), flags);
}
element(merge).checked = true;
element(discover).checked = true;
element(twoPass).checked = false;
'''
        self.run_js(r'''
change(mode, true);
change(twoPass, true);
await expectPayload([true, true, true]);
change(discover, false);
await expectPayload([true, false, false]);
change(merge, false);
await expectPayload([false, false, false]);
change(twoPass, true);
await expectPayload([true, true, true]);

change(mode, false);
change(merge, false);
change(merge, true);
change(mode, true);
await expectPayload([true, true, true]);

change(mode, false);
change(merge, false);
change(mode, true);
await expectPayload([false, false, false]);
change(discover, true);
await expectPayload([true, true, false]);
''', setup=setup)
