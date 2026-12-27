"""Real recovery callbacks and notifications distinguish neutral summaries and pauses."""
from pathlib import Path
import subprocess
import unittest
from tests.frontend_source import build_frontend_js_dir

SOURCE = (build_frontend_js_dir() / 'app-core.js')
SETUP = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert'),source=fs.readFileSync(process.argv[1],'utf8');
const elements={},notifications=[];let poll;
function el(id){if(!elements[id]){const classes=new Set();elements[id]={style:{},value:'',innerHTML:'',innerText:'',checked:false,classList:{contains:name=>classes.has(name),add:name=>classes.add(name),remove:name=>classes.delete(name)}};}return elements[id];}
function Notice(title,options){notifications.push({title,...options});}Notice.permission='granted';
const ctx={window:null,currentBookFilename:'book.txt',Notification:Notice,document:{getElementById:el,visibilityState:'hidden',hasFocus:()=>false},console,API:{get:async()=>[]},
 _startPolling:(key,fetch,options)=>poll={key,...options},showToast:()=>{},renderManualRequest:()=>{},loadVoices:async()=>({refreshedResources:['/api/voice_design/list','/api/clone_voices/list'],failedResources:[]}),_resetPauseBtn:()=>{},createTaskLogRenderer:()=>()=>{},syncReviewRestartButtons:()=>{},refreshReviewRestart:()=>{}};ctx.window=ctx;
vm.createContext(ctx),ctx.t=ctx.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),ctx.formatUiSafetyText=ctx.formatUiSafetyText||((key,english,values=Object())=>ctx.t(key,english,values)),ctx.tSafety=ctx.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',ctx.t(key,english,values)],['secondary',null]]));function load(start,end){const a=source.indexOf(start),b=source.indexOf(end,a);assert(a>=0&&b>a);vm.runInContext(source.slice(a,b),ctx);}
load('function escapeHtml(', '// Parse a numeric input');
load('const taskStartButtons =','// --- API Helpers ---');
if(source.includes('function isTaskFailed(')){load('function isTaskFailed(', '// --- Desktop notifications ---');}
load('const TASK_LABELS =', '// --- Navigation ---');
load('function _showReviewControls(', "document.getElementById('btn-review-script').addEventListener");
load('function _showTaskRecoveryPanel(', 'function pollReviewBatch()');
load('let personaVoiceRefreshRequest =', 'async function pollPersonaStatus()');
load('async function pollPersonaStatus()', '// Voice roster dropdowns:');
load('const PAUSE_BUTTON_FOR_TASK =', '// What a run is waiting on');
'''


class TaskOutcomeJsTests(unittest.TestCase):
    def run_js(self, code):
        result = subprocess.run(['node', '-e', SETUP + '\n(async()=>{\n' + code + '\n})().catch(e=>{console.error(e);process.exitCode=1;});', str(SOURCE)], capture_output=True, text=True, timeout=10)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_all_three_recovery_callers_reject_zero_failure_and_negated_summaries(self):
        self.run_js(r'''
for(const logs of [['Batch finished: 4 completed, 0 failed'],['No errors'],['No errors or failures'],['0 section(s) failed'],['Batches failed: 0'],['0 batch(es) failed'],['0 failures'],['This review completed without recorded failed or skipped sections.'],['Error calling LLM API (attempt 1)','Task persona completed successfully.']]){
const status={running:false,logs};ctx._onReviewDone(status);assert.strictEqual(el('review-recovery-panel').style.display,'none',logs.join('|'));
ctx._showTaskRecoveryPanel('task-panel','nicknames',status,'retry');assert.strictEqual(el('task-panel').style.display,'none');
el('persona-recovery-panel').open=false;await ctx.pollPersonaStatus();await poll.onDone(status);assert.strictEqual(el('persona-recovery-panel').open,false);assert.strictEqual(el('btn-cancel-personas').style.display,'none');
}
''')

    def test_real_failures_incomplete_batches_and_errors_after_success_remain_visible(self):
        self.run_js(r'''
for(const status of [{logs:['Error: invalid source']},{logs:['0 failed, 2 errors']},{logs:['Batches failed: 1']},{logs:['Task review failed with return code 1.']},{logs:['Task review completed, but 1 section(s) could not be reviewed.']},{logs:['Task persona completed successfully.','Error: saved output missing']},{logs:['0 failed'],tasks:[{status:'failed'}]},{logs:['no errors'],tasks:[{status:'incomplete'}]}]){
ctx._onReviewDone(status);assert.strictEqual(el('review-recovery-panel').style.display,'');ctx._showTaskRecoveryPanel('task-panel','nicknames',status,'retry');assert.strictEqual(el('task-panel').style.display,'');
el('persona-recovery-panel').open=false;await ctx.pollPersonaStatus();await poll.onDone(status);assert.strictEqual(el('persona-recovery-panel').open,true);assert.match(el('persona-recovery-context').textContent,/Stage: persona generation/);
}
''')

    def test_auto_pause_title_is_paused_and_notification_is_not_repeated(self):
        self.run_js(r'''
const status={paused:true,running:true,logs:['[AUTO-PAUSE] retries exhausted']};ctx.syncPauseButton('script',status);assert.strictEqual(notifications.length,1);assert.strictEqual(notifications[0].title,'Script generation paused');assert.match(notifications[0].body,/Press Resume/);ctx.syncPauseButton('script',status);assert.strictEqual(notifications.length,1);
ctx.notifyJobDone('review');assert.strictEqual(notifications[1].title,'Script review finished');
ctx.document.visibilityState='visible';ctx.document.hasFocus=()=>true;ctx.notifyJobDone('review');assert.strictEqual(notifications.length,2);
''')

    def test_persona_completion_notifies_even_when_refresh_fails(self):
        self.run_js(r'''
ctx.loadVoices=async()=>{throw Error('fixture refresh failure');};await ctx.pollPersonaStatus();await poll.onDone({running:false,logs:['Task persona completed successfully.']});assert.strictEqual(notifications.length,1);assert.strictEqual(notifications[0].title,'Persona generation finished');assert.match(el('persona-refresh-status').textContent,/could not be fully refreshed/);assert.strictEqual(el('persona-refresh-retry').hidden,false);assert.strictEqual(el('persona-refresh-retry').disabled,false);
ctx.document.visibilityState='visible';ctx.document.hasFocus=()=>true;await ctx.pollPersonaStatus();await poll.onDone({running:false,logs:[]});assert.strictEqual(notifications.length,1);
''')

    def test_zero_error_summary_counts_are_neutral_without_masking_real_failures(self):
        self.run_js(r"""
for(const line of ['Errors: 0. All sections rendered.','errors=0','Errors count: 0','0 errors','Failures: 0']){
 const status={logs:[line]};assert.strictEqual(ctx.isTaskFailed(status),false,line);assert.strictEqual(ctx.getTaskCompletionOutcome(status),'finished',line);ctx._onReviewDone(status);assert.strictEqual(el('review-recovery-panel').style.display,'none');
}
for(const status of [{logs:['Errors: 2']},{logs:['Errors: 10']},{logs:['errors=01']},{logs:['Errors: 0.2']},{logs:['Errors: 0; failure writing output']},{logs:['[ERROR] zero exit code did not publish audio']},{logs:['Errors: 0'],status:'failed'}]){
 assert.strictEqual(ctx.isTaskFailed(status),true,JSON.stringify(status));assert.strictEqual(ctx.getTaskCompletionOutcome(status),'failed');
}
const incomplete={logs:['Errors: 0'],tasks:[{status:'incomplete'}]};assert.strictEqual(ctx.isTaskFailed(incomplete),true);assert.strictEqual(ctx.getTaskCompletionOutcome(incomplete),'incomplete');
assert.strictEqual(ctx.getTaskCompletionOutcome({logs:['Errors: 0'],status:'cancelled'}),'cancelled');
""")

    def test_signal_kills_are_failed_not_cancelled(self):
        self.run_js(r'''
for(const line of ['Task review was killed by SIGKILL (return code -9).','Task review was killed by signal 9999 (return code -9999).']){
 const status={logs:[line]};
 assert.strictEqual(ctx.getTaskCompletionOutcome(status),'failed',line);
 assert.strictEqual(ctx.isTaskFailed(status),true,line);
 ctx._onReviewDone(status);
 assert.strictEqual(el('review-recovery-panel').style.display,'');
}
const cancelled={logs:['Task review was cancelled (SIGTERM).']};
assert.strictEqual(ctx.getTaskCompletionOutcome(cancelled),'cancelled');
assert.strictEqual(ctx.isTaskFailed(cancelled),false);
''')

    def test_batch_completion_ignores_collision_skips_and_keeps_real_failures(self):
        self.run_js(r'''
 ctx.clearScriptCancellation=()=>{};
 ctx.loadSavedScripts=()=>{};
 load('function _pollScriptBatchLogs(', '// --- Single review');
 ctx._pollScriptBatchLogs();
 const panel=el('script-batch-recovery-panel');
 const message=el('script-batch-status-msg');
 const skipped={running:false,tasks:[{status:'skipped'},{status:'skipped'}],logs:[
  'Starting batch of 2 file(s)...',
  "[1] Skipping — saved script 'Error' already exists. Choose version or replace explicitly.",
  "[2] Skipping — saved script 'Failures.json' now exists.",
  'Batch script generation finished.']};
 poll.onDone(skipped);
 assert.strictEqual(panel.style.display,'none');
 assert.match(notifications.at(-1).title,/ finished$/);
 assert.match(message.innerHTML,/0 completed, 2 skipped, 0 failed/);
 assert.doesNotMatch(message.innerHTML,/checkpoint/);

 for(const line of ['Error: synthetic preflight refusal','Worker failed during preflight']) {
   poll.onDone({...skipped,tasks:[{status:'skipped'},{status:'pending'}],
     logs:[...skipped.logs.slice(0,-1),line]});
   assert.strictEqual(panel.style.display,'');
   assert.match(notifications.at(-1).title,/ failed$/);
 }
 poll.onDone({...skipped,tasks:[{status:'skipped'},{status:'failed'}]});
 assert.strictEqual(panel.style.display,'');
 assert.match(notifications.at(-1).title,/ failed$/);
 assert.match(message.innerHTML,/1 skipped, 1 failed/);
 assert.match(message.innerHTML,/may have validated checkpoints/);
 assert.match(panel.innerHTML,/If a failed book has a validated checkpoint/);
''')
