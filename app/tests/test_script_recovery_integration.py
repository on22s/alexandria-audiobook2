"""Real production poller/dispatcher integration for script recovery terminal effects."""
from pathlib import Path
import json
import subprocess
import unittest
from tests.frontend_source import build_frontend_js_dir

RESULTS = []
CORE = (build_frontend_js_dir() / 'app-core.js')
WORKBENCH = Path(__file__).resolve().parent.parent / 'static/js/app-workbench.js'
SYSTEM_STATS = WORKBENCH.with_name('app-kishirika-system-stats.js')
RECOVERY = CORE.with_name('app-script-recovery.js')

HARNESS = 'const recoveryPath = ' + json.dumps(str(RECOVERY)) + ';\nconst systemStatsPath = ' + json.dumps(str(SYSTEM_STATS)) + ';\n' + r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const core=fs.readFileSync(process.argv[1],'utf8'), wb=fs.readFileSync(process.argv[2],'utf8'), stats=fs.readFileSync(systemStatsPath,'utf8');
const elements={}, effects={notifications:[],logWrites:[],requests:[],responses:[],posts:[],polls:[],reads:[],releases:[],events:[]};
const event=(type,detail)=>effects.events.push({type,detail,epoch:context?._bookSelectionEpoch});
function el(id){if(id==='toast-container'){return elements[id]||(elements[id]={insertAdjacentHTML(){},addEventListener(){}});}return elements[id]||(elements[id]={disabled:false,style:{display:'none'},innerText:'',textContent:'',replaceChildren(){},classList:{add(){},remove(){},contains(){return false;}},addEventListener(name,fn){this.listeners=this.listeners||{};this.listeners[name]=fn;}});}
const timers=[],unhandled=[];
process.on('unhandledRejection', reason => unhandled.push(String(reason)));
let statuses={};
const context={document:{getElementById:el,hidden:false},console:{error:(...a)=>process.stderr.write('JSERR '+a.map(String).join(' ')+'\n'),debug(){}},
 setTimeout:fn=>{timers.push(fn);return timers.length;},clearTimeout(){},
 showToast:(message,type)=>effects.notifications.push(['toast',message,type]),
 showActionError:(action,error,recovery,type)=>effects.notifications.push(['action',action,type]),
 notifyJobDone:(task,id,outcome,state)=>{event('notify',[task,outcome]);effects.notifications.push(['job',task,outcome]);},
 createTaskLogRenderer:element=>state=>{effects.logWrites.push(['logs',element,state.logs||[]]);},
 renderActivity(){},syncPauseButton(){},renderScriptTabProgress(){},renderManualRequest(){},
 getTaskLabel:name=>name,TASK_LABELS:{},isTaskFailed:()=>false,refreshPersonaVoiceResources:async()=>true,
 API:{get:async path=>{
   effects.requests.push(path); event('get',path);
   const response = path==='/api/status' ? statuses
     : path.startsWith('/api/status/') ? (statuses[path.split('/').at(-1)]||{running:false,logs:[]})
     : path.includes('include_detail') ? (effects.reads.push(path),event('read',path),{recoverable:true,detail:{failed_chunk:1,failed_pass:'segment',source:'x',prompt:{system:'s',user:'u'}}})
     : {recoverable:true};
   effects.responses.push([path,response]); return response;
 },post:async(url,data)=>{
   event('post',url);effects.posts.push([url,data]);
   if(url==='/api/generate_script'||url==='/api/generate_script/retry'){
     return {task_claim_id:statuses.script?.task_claim_id||'a'.repeat(32)};
   }
   return {status:'ok',resolution:'accepted'};
 }},
 pollScriptLogs:(task,done)=>{event('observer',task);effects.polls.push(['logs:'+task,task]);},
 _pollScriptBatchLogs:()=>effects.polls.push(['batch','batch_script']),
 pollReviewBatch:()=>effects.polls.push(['review','batch_review']),
 loadReviewBatchScripts:async()=>{},_disableReviewButtons(){},_showReviewControls(){},_onReviewDone(){},
 loadCharacterAliases:async()=>{},pollPersonaStatus:()=>effects.polls.push(['persona','persona']),
 _vlSetRunning(){},refreshVoicelabHealth(){},pollVoicelab(){},pollLoraTraining(){},_pollPreparerLogs(){},
 pollLogs:task=>effects.polls.push(['logs',task]),refreshBenchmarkStatus(){},pollExport(){},
 dsbLoadProjects:async()=>{},loadVoices:async()=>{},loadDesignedVoices:async()=>{},refreshLmStudioStatus:async()=>{},
 loadChunks:async()=>{},attachEditorOutlierCheck(){},reattachTaskActivity(){},claimTaskStart(){},releaseTaskStart(){},
};
context.window=context;
context.bootstrap={Toast:class{constructor(){}show(){}}};
vm.createContext(context);
vm.runInContext('let currentBookFilename="book-A";window._bookSelectionEpoch=0;window._scriptRecoveryBookEpoch=0;window._selectedUploadIdentity=null;let toastSequence=0;let scriptBatchPoller=null;',context);
function coreSlice(start,end){const a=core.indexOf(start);const b=core.indexOf(end,a);assert(a>=0&&b>a,'missing core slice '+start);vm.runInContext(core.slice(a,b),context);}
function wbSlice(start,end){const a=wb.indexOf(start);const b=wb.indexOf(end,a);assert(a>=0&&b>a,'missing workbench slice '+start);vm.runInContext(wb.slice(a,b),context);}
function statsSlice(start,end){const a=stats.indexOf(start);const b=stats.indexOf(end,a);assert(a>=0&&b>a,'missing system-stats slice '+start);vm.runInContext(stats.slice(a,b),context);}
vm.runInContext(fs.readFileSync(recoveryPath, 'utf8'), context);
context.t=(key,english,values={})=>String(english).replace(/\{(\w+)\}/g,(m,n)=>Object.hasOwn(values,n)?String(values[n]):m);
coreSlice('function _resetPauseBtn(', '// Same "unknown error"');
coreSlice('function showToast(', 'function showConfirm(');
coreSlice('function escapeHtml(', 'function getInlineStringArgument(');
coreSlice('const _pollGen =', '// A run can pause ITSELF');
coreSlice('async function pollLogs(', '// --- Script tab progress');
coreSlice('const SCRIPT_LLM_ERROR_MESSAGES =', '// --- Setup Tab ---');
coreSlice('function scriptRecoveryContextMatches(', 'function captureScriptRecoveryOwnership()');
coreSlice('function captureScriptRecoveryOwnership()', 'async function onCopyRecoveryPrompt()');
coreSlice('function getTaskOwnershipMessage(', 'function renderActivity(');
Object.assign(context,{getLoadedScriptSourceFilename:()=> 'book-A',ensureScriptStartConfirmed:async()=>true,_scriptStartOver:false,_isStripFrontMatterChecked:()=>false,_isLiteralSourcePreservingChecked:()=>false});
coreSlice("document.getElementById('btn-gen-script').addEventListener('click',", '// Pause is SIGSTOP');
coreSlice('window.retryScriptGeneration =', 'let existingUploadsLoadRequest =');
coreSlice('const taskStartButtons =', '// --- API Helpers ---');
wbSlice('function reattachTaskActivity(', '// Init');
const originalRelease=context.releaseTaskStart;
context.releaseTaskStart=(name)=>{event('release',name);effects.releases.push(name);return originalRelease(name);};
const detail=()=>({failed_chunk:1,failed_pass:'segment',source:'x',prompt:{system:'s',user:'u'}});
const run=code=>vm.runInContext(code,context);
const tick=async()=>{const fn=timers.shift();assert(fn,'no scheduled poll tick');await fn();};
const settle=async()=>{for(let i=0;i<60;i++){await Promise.resolve();}};
'''


LISTENER_EXTRAS = r"""
coreSlice('        function getLoadedScriptSourceFilename(', '        // Pause is SIGSTOP');
coreSlice('        async function ensureScriptStartConfirmed(', '        // navigator.clipboard');
coreSlice('        function _isLiteralSourcePreservingChecked(', '        let reviewRestartSnapshot =');
coreSlice("document.getElementById('btn-gen-script').addEventListener('click',", '// Pause is SIGSTOP');
context.confirmIfRemote = async () => true;
el('script-first-person-narrator').value = '';
"""


class ScriptRecoveryIntegrationTests(unittest.TestCase):
    def run_js(self, code):
        script = HARNESS + '\n(async()=>{\n' + code + r'''
assert.deepStrictEqual(unhandled,[]);
})().catch(e=>{console.error(e);process.exitCode=1;});
'''
        result = subprocess.run(['node', '-e', script, str(CORE), str(WORKBENCH)],
                                capture_output=True, text=True, timeout=20)
        for line in result.stdout.splitlines():
            if line.startswith('RESULT '):
                RESULTS.append(json.loads(line[len('RESULT '):]))
        self.assertEqual(0, result.returncode, result.stderr)

    def test_generate_conflict_requires_current_consent_for_one_start_over(self):
        for scenario in ('accept', 'accept-with-filename', 'decline', 'book', 'epoch', 'batch', 'run',
                         'wrong-book', 'no-selection', 'unavailable-selection', 'empty-book',
                         'filename-mismatch', 'reloaded-midflight',
                         'missing-proof', 'invalid-book', 'invalid-checkpoint', 'stale-response', 'wrong-key', 'wrong-status',
                         'start-over', 'second-refusal', 'generic-error'):
            with self.subTest(scenario=scenario):
                self.run_js('const scenario = ' + json.dumps(scenario) + ';' + r"""
const book = 'b'.repeat(64), checkpoint = 'c'.repeat(64);
const translate = context.t;
context.t = (key, ...args) => key.startsWith('script.start.') ? key : translate(key, ...args);
if (scenario === 'no-selection') {
    context._selectedUploadIdentity = null;
} else if (scenario === 'unavailable-selection') {
    context._selectedUploadIdentity = {filename: 'book-A', token: null, unavailable: true};
} else if (scenario === 'filename-mismatch') {
    context._selectedUploadIdentity = {filename: 'other.txt', token: book};
} else if (scenario === 'accept-with-filename') {
    context._selectedUploadIdentity = {filename: 'book-A', token: book};
} else {
    context._selectedUploadIdentity = {token: book};
}
if (scenario === 'empty-book') { run('currentBookFilename = "";'); }
context.tSafety = (key, english) => ({primary: english, secondary: null});
el('script-first-person-narrator').value = 'Alex';
context._isLiteralSourcePreservingChecked = () => true;
context._scriptStartOver = scenario === 'start-over';
const prompts = [], requests = [];
context.showConfirm = async (message, options) => {
    prompts.push({message, options});
    if (scenario === 'book') { context._selectedUploadIdentity = {token: book}; }
    if (scenario === 'epoch') { context._bookSelectionEpoch++; }
    if (scenario === 'batch') { el('script-batch-mode').checked = true; }
    if (scenario === 'run') { context._scriptRecoveryRunToken++; }
    return scenario !== 'decline';
};
context.API.post = async (path, payload) => {
    assert.strictEqual(path, '/api/generate_script');
    requests.push({...payload});
    if (requests.length > 1 && scenario !== 'second-refusal') { return {task_claim_id:'d'.repeat(32)}; }
    if (scenario === 'generic-error') { throw Error('Server unavailable'); }
    const proof = {book_token:scenario === 'wrong-book' ? 'e'.repeat(64) : book, checkpoint_token:checkpoint};
    if (scenario === 'invalid-checkpoint') { proof.checkpoint_token = 'bad'; }
    if (scenario === 'invalid-book') { proof.book_token = 'invalid'; context._selectedUploadIdentity.token = 'invalid'; }
    if (scenario === 'stale-response') { context._bookSelectionEpoch++; }
    if (scenario === 'reloaded-midflight') {
        context._scriptRecoveryBookEpoch++;
        context._selectedUploadIdentity = null;
    }
    throw Object.assign(Error('Saved progress was preserved. Start over discards it.'), {
        status:scenario === 'wrong-status' ? 400 : 409,
        messageKey:scenario === 'wrong-key' ? 'safety.generation.recovery_changed'
            : 'safety.generation.recovery_evidence_refusal',
        data:scenario === 'missing-proof' ? {} : {discard_confirmation:proof},
    });
};
el('upload-status').innerHTML = 'SENTINEL';
await el('btn-gen-script').listeners.click();
const offered = ['accept','accept-with-filename','decline','book','epoch','batch','run','second-refusal'].includes(scenario);
const confirmed = ['accept','accept-with-filename','second-refusal'].includes(scenario);
const unverified = ['wrong-book','no-selection','unavailable-selection','empty-book','filename-mismatch'].includes(scenario);
assert.strictEqual(prompts.length, Number(offered));
if (offered) {
    assert.match(prompts[0].message, /progress was preserved.*Start over discards/);
    assert.match(prompts[0].options.title, /book-A/);
    assert.strictEqual(prompts[0].options.actionLabel, 'Start over');
    assert.strictEqual(prompts[0].options.danger, true);
}
assert.strictEqual(requests.length, confirmed ? 2 : 1);
assert.strictEqual(requests[0].start_over, scenario === 'start-over');
if (confirmed) {
    assert.deepStrictEqual(requests[1], {...requests[0], start_over:true,
        legacy_checkpoint_token:checkpoint, legacy_book_token:book});
}
assert.strictEqual(context._scriptGeneratePending, false);
if (scenario === 'accept' || scenario === 'accept-with-filename') {
    assert.strictEqual(context._scriptRecoveryRunActive, true);
    assert.strictEqual(effects.polls.length, 1);
} else if (scenario !== 'run') {
    assert.strictEqual(el('btn-gen-script').disabled, false);
    assert.strictEqual(effects.polls.length, 0);
}
if (scenario === 'decline') {
    assert.match(el('upload-status').innerHTML, /Start over/);
    assert.doesNotMatch(el('upload-status').innerHTML, /script\.start\./);
}
if (unverified) {
    assert.match(el('upload-status').innerHTML, /Saved progress was preserved\. Start over discards it\. script\.start\.reselect-recovery/);
}
if (scenario === 'generic-error') {
    assert.match(el('upload-status').innerHTML, /script\.start\.unconfirmed-recovery.*Server unavailable/);
    assert.doesNotMatch(el('upload-status').innerHTML, /reselect/);
}
if (scenario === 'reloaded-midflight') {
    assert.strictEqual(el('upload-status').innerHTML, 'SENTINEL');
}
""")

    def test_restored_tab_without_upload_identity_refuses_start_over_prompt(self):
        for case in ('stale-different-book', 'reloaded-same-book', 'verified-reselected', 'midflight-reload'):
            with self.subTest(case=case):
                self.run_js('const testCase = ' + json.dumps(case) + ';' + r"""
run('let confirmQueue = Promise.resolve();');
coreSlice('function applyCurrentBookFilename(', 'function enqueueBookSelection(');
coreSlice('function showConfirm(', 'let presetEditorPending');
coreSlice('const API = {', 'function getTaskLogUpdate(');
context.tSafety = (key, english) => ({primary: english, secondary: null});
const gardenToken = 'a'.repeat(64), checkpointToken = 'c'.repeat(64);
const reply = {
    detail: 'Saved progress could not be verified for resume; the checkpoint was preserved. Start over discards the saved progress and starts a new run.',
    message_key: 'safety.generation.recovery_evidence_refusal',
    data: {discard_confirmation: {book_token: gardenToken, checkpoint_token: checkpointToken}},
};
if (testCase === 'stale-different-book') {
    context.applyCurrentBookFilename('book.txt');
    assert.strictEqual(context._selectedUploadIdentity, null);
} else if (testCase === 'reloaded-same-book') {
    context.applyCurrentBookFilename('garden.txt');
    assert.strictEqual(context._selectedUploadIdentity, null);
} else {
    context.applyCurrentBookFilename('garden.txt');
    context._selectedUploadIdentity = {filename: 'garden.txt', token: gardenToken, request: {}};
}
el('script-first-person-narrator').value = '';
el('upload-status').innerHTML = 'LOADED';
for (const id of ['confirmModal', 'confirmModalOk', 'confirmModalCancel']) {
    const elem = el(id);
    elem.removeEventListener = (name, fn) => {
        if (elem.listeners[name] === fn) { delete elem.listeners[name]; }
    };
    elem.classList.toggle = () => {};
}
let visible = false;
context.bootstrap.Modal = class {
    constructor(node) { this.node = node; }
    show() { visible = true; this.node.listeners['shown.bs.modal'](); }
    hide() { this.node.listeners['hidden.bs.modal'](); }
    dispose() {}
};
const requests = [];
context.fetch = async (url, options) => {
    assert.strictEqual(url, '/api/generate_script');
    requests.push(JSON.parse(options.body));
    if (requests.length === 1) {
        if (testCase === 'midflight-reload') { context.applyCurrentBookFilename('book.txt'); }
        return {ok: false, status: 409, json: async () => reply};
    }
    return {ok: true, status: 200, json: async () => ({task_claim_id: 'e'.repeat(32)})};
};
const pending = el('btn-gen-script').listeners.click();
await settle();
assert.strictEqual(requests[0].start_over, false);
const title = el('confirmModalTitle').textContent;
if (visible) { el('confirmModalOk').listeners.click(); }
await pending;
if (testCase === 'verified-reselected') {
    assert.strictEqual(visible, true);
    assert.strictEqual(title, 'Start over: garden.txt');
    assert.strictEqual(requests.length, 2);
    assert.strictEqual(requests[1].start_over, true);
    assert.strictEqual(requests[1].legacy_book_token, gardenToken);
    assert.strictEqual(requests[1].legacy_checkpoint_token, checkpointToken);
} else {
    assert.strictEqual(visible, false);
    assert.strictEqual(requests.length, 1);
    assert.strictEqual(el('btn-gen-script').disabled, false);
    if (testCase === 'midflight-reload') {
        assert.strictEqual(el('upload-status').innerHTML, 'LOADED');
    } else {
        const status = el('upload-status').innerHTML;
        assert.ok(status.includes(reply.detail), status);
        assert.ok(status.includes('Reselect the book file before clicking Generate Annotated Script again.'), status);
        assert.doesNotMatch(status, /Test Connection/);
    }
}
""")

    def test_reselect_guidance_names_the_local_generate_button(self):
        for locale, instruction in (('en', 'Reselect'), ('es-419', 'Vuelve a seleccionar'),
                                    ('ja', '選び直'), ('zh-CN', '重新选择')):
            with self.subTest(locale=locale):
                path = Path(__file__).resolve().parent.parent / 'static' / 'i18n' / f'ui.{locale}.json'
                catalog = json.loads(path.read_bytes())
                guidance = catalog.get('script.start.reselect-recovery', '')
                self.assertIn(instruction, guidance)
                self.assertIn(catalog['script.run.generate'], guidance)

    def test_panel_pairs_each_rule_with_its_code_and_explains_the_stop(self):
        self.run_js(r"""
const code = 'quote_region_misclassified';
const rules = ['unquoted_must_be_narrator', 'quoted_must_be_spoken'];
const row = rule => ({failure_codes:[code], quote_rules:{[code]:[rule]}});
for (const [reason, message] of [['deterministic_repeat','same request'],
                                 ['retries_exhausted','retry limit'],
                                 ['split_exhausted','split further']]) {
    context.renderScriptRecovery({...detail(), ...row(rules[0]), attempts:[row(rules[1])], stop_reason:reason});
    const html = el('script-recovery-panel').innerHTML;
    const last = html.split('Last error: ')[1].split('</div>')[0];
    const attempts = html.split('<tbody>')[1].split('</tbody>')[0];
    assert(last.includes(code + ' (' + rules[0] + ')') && !last.includes(rules[1]), last);
    assert(attempts.includes(code + ' (' + rules[1] + ')') && !attempts.includes(rules[0]), attempts);
    assert(html.includes(message), reason);
}
context.renderScriptRecovery({...detail(), failure_codes:[code]});
assert(el('script-recovery-panel').innerHTML.includes('Last error: ' + code + '</div>'));
""")

    def test_last_error_keeps_provider_status_and_chunk_quote_rule(self):
        self.run_js(r"""
const code = 'quote_region_misclassified';
const failure = {...detail(), failure_codes:['api_error', code],
                 quote_rules:{[code]:['quoted_must_be_spoken']}};
for (const category of ['api_error', 'rate_limited']) {
    context.renderScriptRecovery({...failure, last_error:{category, http_status:429}});
    const last = el('script-recovery-panel').innerHTML.split('Last error: ')[1].split('</div>')[0];
    assert(last.includes(category) && last.includes('(HTTP 429)'), last);
    assert.strictEqual(last.split('api_error').length, 2, last);
    assert(last.includes(code + ' (quoted_must_be_spoken)'), last);
}
""")

    def test_panel_uses_only_own_rule_arrays_and_keeps_recovery_actions(self):
        self.run_js(r"""
const code = 'quote_region_misclassified';
const rules = Object.create({inherited:['unexpected']});
rules[code] = ['quoted_must_be_spoken'];
rules.invalid = 'unexpected';
const row = {failure_codes:[code, 'constructor', 'inherited', 'invalid'], quote_rules:rules};
context.renderScriptRecovery({...detail(), ...row, attempts:[row]});
const html = el('script-recovery-panel').innerHTML;
const expected = code + ' (quoted_must_be_spoken), constructor, inherited, invalid';
assert(html.includes('Last error: ' + expected + '</div>'), html);
assert(html.includes('<td>' + expected + '</td>'), html);
assert(html.includes('id="script-recovery-retry"') && html.includes('id="script-recovery-inject"'));
""")

    def test_failed_cancel_keeps_timer_and_manual_worker_polling_until_stop(self):
        self.run_js(r"""
coreSlice('function syncSnapshotButton(', 'async function copyManualPrompt(');
coreSlice('window.cancelScript =', 'window.pauseResumeScript');
coreSlice('const API = {', 'function getTaskLogUpdate(');
statsSlice('function applySystemStatusText(', 'let _systemStatsPending');
statsSlice('function formatDuration(', 'function pollLmStudioStatus()');
Object.assign(el('sys-eta-size'), {
    setAttribute(name, value) { this[name] = String(value); },
    removeAttribute(name) { delete this[name]; },
});
context.currentTabName = 'script';
context.getActionErrorMessage = () => 'unconfirmed';
context.showToast = () => {};
context.AbortController = AbortController;
context.console.error = () => {};
context.onScriptTaskTerminal = state => effects.events.push(state.status);
const panel = el('manual-llm-panel');
panel.hidden = true;
el('manual-llm-reply').value = '';
el('manual-llm-retained-replies').children = [];
let worker = {running:true, logs:[], elapsed_seconds:300, label:'Script'};
let lost = false, prompts = 0, cancels = 0;
context.fetch = async (url, options) => {
    if (url === '/api/generate_script/cancel') { cancels++; throw Error('disconnected'); }
    if (url === '/api/manual_llm/pending') {
        prompts++;
        const pending = prompts === 1
            ? {id:'old', sequence:1, messages:[{content:'Stale'}]}
            : {id:'one', sequence:2, messages:[{content:'Ready'}]};
        return {ok:true, json:async () => ({pending})};
    }
    assert(['/api/status/eta','/api/status/script'].includes(url));
    if (lost) { return new Promise(() => {}); }
    return {ok:true, json:async () => worker};
};
const deadlines = new Map();
context.setTimeout = (fn, ms) => {
    if (ms === 1000) { timers.push(fn); }
    else { deadlines.set(fn, ms); }
    return fn;
};
context.clearTimeout = fn => deadlines.delete(fn);
context.pollScriptLogs('script', null, 0);
await context.updateEtaStatus();
await settle();
assert(panel.hidden && prompts === 0);
assert.match(el('sys-eta-val').textContent, /5m 0s/);
worker.elapsed_seconds += 10;
assert.strictEqual(await context.cancelScript(), false);
await settle();
assert.strictEqual(cancels, 1);
assert(!el('btn-cancel-script').disabled);
assert.match(el('script-cancellation-status').textContent, /not confirmed/);
assert.match(el('sys-eta-val').textContent, /5m 10s/);
lost = true;
const reads = [tick(), context.updateEtaStatus()];
await settle();
assert.strictEqual(deadlines.size, 2);
for (const [expire, ms] of deadlines) { assert(ms > 0 && ms <= 30000); expire(); }
await Promise.all(reads);
lost = false;
assert(panel.hidden && prompts === 0);
worker.elapsed_seconds += 30;
worker.manual_request = {id:'one'};
await tick();
await context.updateEtaStatus();
assert.match(el('sys-eta-val').textContent, /5m 40s/);
assert(panel.hidden && prompts === 1);
assert.strictEqual(el('manual-llm-prompt').textContent, '');
await tick();
await settle();
assert(!panel.hidden && prompts === 2);
assert.match(el('manual-llm-prompt').textContent, /Ready/);
worker = {running:false, logs:[], status:'cancelled'};
await tick();
await context.updateEtaStatus();
assert(panel.hidden && el('script-cancellation-status').hidden);
assert.strictEqual(el('sys-eta').style.display, 'none');
assert(effects.events.includes('cancelled'));
assert.strictEqual(timers.length, 0);
""")

    def test_nickname_completion_shows_only_matching_reasons_on_start_and_reattach(self):
        self.run_js(r'''
coreSlice('async function findNicknames()', '// Cast list (#653)');
coreSlice('let characterAliasesLoaded', '// --- Persona Generation ---');
const panel = el('nickname-aliases-panel');
let done;
context.pollScriptLogs = (task, callback) => { assert.strictEqual(task, 'nicknames'); done = callback; };
context.confirmIfRemote = async () => true;
context._showTaskRecoveryPanel = () => {};
statuses = {nicknames: {running: true}};
const get = context.API.get;
const errors = [];
context.showActionError = (...args) => errors.push(args);
context.API.get = async () => { throw Error('offline'); };
await context.loadCharacterAliases(false);
assert.strictEqual(errors.length, 0);
await context.loadCharacterAliases(true);
assert.strictEqual(errors.length, 1);
const aliases = {QV: 'QUILL', JT: 'JANE'};
const saved = {aliases, discovered_aliases: [
    {variant: 'QV', canonical: 'QUILL', evidence: 'Called <Q> & V'},
    {variant: 'JT', canonical: 'JOE', evidence: 'stale reason'},
]};
context.API.get = async path => path === '/api/character_aliases?include_reasons=true' ? saved
    : path === '/api/character_aliases' ? aliases : get(path);
for (const start of [context.findNicknames, context.reattachRunningPollers]) {
    panel.innerHTML = '';
    done = null;
    await start();
    await done({running: false, discovered_aliases: []});
    assert(panel.innerHTML.includes('Reason: Called &lt;Q&gt; &amp; V'), panel.innerHTML);
    assert.match(panel.innerHTML, /<\/button>\s*<\/div>\s*<small class="nick-reason/);
    assert(!panel.innerHTML.includes('stale reason'));
    assert(!panel.innerHTML.includes('<Q>'));
    const handler = panel.innerHTML.match(/oninput="([^"]+)"/)[1];
    let removed = false;
    Function(handler).call({querySelector: selector => selector === '.nick-reason'
        ? {remove() { removed = true; }} : null});
    assert(removed);
    for (const status of ['failed', 'cancelled']) {
        await done({running: false, status, discovered_aliases: saved.discovered_aliases});
        assert(panel.innerHTML.includes('QUILL'));
        assert(!panel.innerHTML.includes('Called'), status);
    }
    await done({running: false, status: 'done', discovered_aliases: {}});
    assert(!panel.innerHTML.includes('Called'));
    await context.loadCharacterAliases(true);
    assert(panel.innerHTML.includes('Reason: Called &lt;Q&gt; &amp; V'));
    const rows = el('nick-alias-rows');
    rows.querySelector = () => null;
    let added = '';
    rows.insertAdjacentHTML = (where, html) => { assert.strictEqual(where, 'beforeend'); added = html; };
    context.document.createElement = () => ({});
    rows.appendChild = div => { added = '<div class="' + div.className + '">' + div.innerHTML + '</div>'; };
    context.addAliasRow();
    const group = /<div class="mb-1 nick-alias-row"[^>]*>\s*<div class="input-group input-group-sm">/;
    assert.match(panel.innerHTML, group);
    assert.match(added, group);
    assert(added.includes('Remove new alias'));
}
''')

    def test_32_real_poller_observer_terminal_orders(self):
        self.run_js(r'''
const orders=[];
const sources=['reattach','unconfirmed','logs','terminal'];
for(const first of sources) for(const second of sources) for(const third of sources){
 if(first===second||second===third||first===third) continue;
 if(orders.length<24) orders.push([first,second,third]);
}
for(const first of sources) for(const second of sources){
 if(first===second) continue;
 if(orders.length<32) orders.push([first,second]);
}
for(const order of orders){
 for(const key of Object.keys(effects)){effects[key].length=0;}
 timers.length=0;
 statuses={script:{running:true,ownership_unconfirmed:true,logs:['live']},persona:{running:false}};
 context._scriptRecoveryRunActive=false;context._scriptRecoveryAcceptedRun=0;
 context._scriptTerminalCleanup=null;
 context.reattachTaskActivity('script',[],'script-logs',null,
  {running:true,ownership_unconfirmed:true,logs:['live']});
 await settle();
 const token=context._scriptRecoveryRunToken;
 assert.strictEqual(context.getScriptAdmission(token).state,'accepted');
 let expectedPollers=1;
 for(const source of order){
  if(source==='logs'||source==='reattach'){
   const key=source==='logs'?'logs:script':'reattach:script';
   context._startPolling(key,async()=>({running:false,logs:['terminal']}),{doneCheck:s=>!s.running});
   expectedPollers++;
  } else if(source==='terminal'){
   context.onScriptTaskTerminal({running:false,status:'failed',logs:['terminal']},token,source);
  } else {
   context.reattachTaskActivity('script',[],'script-logs',null,
    {running:true,ownership_unconfirmed:true,logs:['live']});
   expectedPollers++;
  }
  await settle();
  if(timers.length){await tick();}
 }
 context.onScriptTaskTerminal({running:false,status:'failed',logs:['terminal']},token,'final');
 await settle();
 const jobs=effects.notifications.filter(n=>n[0]==='job').length;
 const releases=effects.releases.filter(n=>n==='script').length;
 assert(jobs>=1,'at least one accepted run must be observed '+order.join(','));
 assert.strictEqual(jobs,effects.reads.length,'one recovery read per job notification');
 assert.strictEqual(jobs,releases,'one claim release per job notification');
 assert(effects.requests.length>=1,'script observer fetched status');
 assert.deepStrictEqual(unhandled,[]);
 if(!context._scriptRecoveryRunActive){
  assert.strictEqual(el('btn-gen-script').disabled,false,'controls restored after terminal');
 }
 const finalJobs=effects.notifications.filter(n=>n[0]==='job').length;
 const finalReleases=effects.releases.filter(n=>n==='script').length;
 console.log('RESULT '+JSON.stringify({order,expected:{jobsPerAcceptedRun:1,readsPerJob:1,releasesPerJob:1},
  observed:{jobs:finalJobs,reads:effects.reads.length,releases:finalReleases,polls:[...effects.polls],
   requests:[...effects.requests],posts:[...effects.posts],notifications:[...effects.notifications],
   controls:{genDisabled:el('btn-gen-script').disabled},epoch:context._bookSelectionEpoch},
  failures:[]}));
}
''')
        target = Path.home() / '.cache/aa2-2241-matrix'
        target.mkdir(parents=True, exist_ok=True)
        (target / 'observer-orders.json').write_text(json.dumps({
            'cases': len(RESULTS), 'detail': RESULTS,
        }, indent=2), encoding='utf-8')
        self.assertGreaterEqual(len(RESULTS), 32)

    def test_persona_survives_script_selection_change(self):
        scenario = r'''
statuses={script:{running:true,logs:['live']},persona:{running:true,logs:['persona live']}};
context._scriptRecoveryRunToken=0;context._scriptRecoveryRunActive=false;
context._scriptRecoveryAcceptedRun=0;context._scriptAdmissions={};context._scriptAdmissionSeq=0;
context._scriptAdmissionsByToken={};context._scriptTerminalDeliveries={};
context._bookSelectionEpoch=1;
const original=context.API.get.bind(context.API);
let observedStale=false;
context.API.get=async path=>{
 const response=await original(path);
 if(path==='/api/status/script'&&context._bookSelectionEpoch!==1){observedStale=true;}
 return response;
};
context.reattachRunningPollers();
await settle();
assert(effects.polls.some(p=>p[0]==='logs:script')||effects.requests.includes('/api/status/script'),'script poller attached');
assert(effects.requests.includes('/api/status/persona')||effects.polls.some(p=>p[1]==='persona'),'persona observer attached');
context._bookSelectionEpoch=2;
statuses={script:{running:false,status:'failed',logs:['terminal']},persona:{running:false,logs:['persona done']}};
for(let i=0;i<timers.length;i++){await tick();}
assert(!observedStale,'stale script response must not mutate new selection');
assert.strictEqual(effects.notifications.filter(n=>n[0]==='job'&&n[1]==='persona').length,1,'one persona completion notification');
assert.strictEqual(effects.releases.filter(n=>n==='persona').length,1,'one persona claim release');
assert(effects.requests.filter(p=>p==='/api/status/persona').length>=1,'persona poller remains attached');
console.log('RESULT '+JSON.stringify({expected:{personaObservers:1,duplicates:0},
 observed:{requests:[...effects.requests],events:[...effects.events],polls:[...effects.polls],
  notifications:[...effects.notifications],releases:[...effects.releases]},failures:[]}));
'''
        script = (HARNESS.replace("pollPersonaStatus:()=>effects.polls.push(['persona','persona']),", "")
                  + "\nvm.runInContext(core.slice(core.indexOf('        async function pollPersonaStatus('), core.indexOf('        // Voice roster dropdowns:')), context);\n"
                  + '\n(async()=>{\n' + scenario + '\n})().catch(e=>{console.error(e);process.exitCode=1;});\n')
        captured = []
        original = subprocess.run
        def spy(args, **kwargs):
            completed = original(args, **kwargs)
            for line in completed.stdout.splitlines():
                if line.startswith('RESULT '):
                    captured.append(json.loads(line[len('RESULT '):]))
            return completed
        subprocess.run = spy
        try:
            result = subprocess.run(['node','-e',script,str(CORE),str(WORKBENCH)],capture_output=True,text=True,timeout=20)
        finally:
            subprocess.run = original
        self.assertEqual(0,result.returncode,result.stderr)
        self.assertNotIn('JSERR', result.stderr, 'persona completion handler must not error')
        target = Path.home() / '.cache/aa2-2241-matrix'
        target.mkdir(parents=True, exist_ok=True)
        (target/'persona-cases.json').write_text(json.dumps({'cases':len(captured),'detail':captured},indent=2),encoding='utf-8')
        self.assertEqual(len(captured),1)

    def test_named_and_three_way_registered_listener_schedules(self):
        from tests.test_script_recovery_matrix import MATRIX, NAMED, ROWS
        defaults = {name: values[0] for name, values in MATRIX}
        scenarios = [dict(defaults, **value, name=key) for key, value in NAMED]
        scenarios += [row for row in ROWS if row['name'].startswith('3way:')]
        detail = []
        for scenario in scenarios:
            setup = LISTENER_EXTRAS + '''
statuses={script:{running:true,logs:['live']},persona:{running:false}};
el('file-upload').files=[];
const row=ROWSPEC;
run('window._scriptStartOver=' + String(row.initiator==='startover'));
const click=el('btn-gen-script').listeners.click;
if(row.initiator==='retry'){await context.refreshScriptRecovery();await run('window.retryScriptGeneration()');}else{await click();}
await settle();
if(timers.length){await tick();}
await settle();
const jobs=effects.notifications.filter(n=>n[0]==='job').length;
const expected={posts:1,unhandled:0,
 notices: 0,
 active: row.outcome==='success'||row.initiator==='retry',
 genDisabled: row.outcome==='success'||row.initiator==='retry'};
assert.strictEqual(effects.posts.length,expected.posts,'exact POST count');
assert.strictEqual(unhandled.length,expected.unhandled);
assert.strictEqual(effects.notifications.filter(n=>n[0]==='action').length,expected.notices,'exact notification count');
assert.strictEqual(el('btn-gen-script').disabled,!!context._scriptRecoveryRunActive,'Generate control follows admission');
assert(effects.events.length>=2,'ordered effects recorded');
console.log('RESULT '+JSON.stringify({name:row.name,input:row,expected,
 observed:{posts:[...effects.posts],requests:[...effects.requests],events:[...effects.events],
  reads:effects.reads.length,notifications:[...effects.notifications],releases:[...effects.releases],
  polls:[...effects.polls],logWrites:[...effects.logWrites],
  controls:{genDisabled:el('btn-gen-script').disabled,cancel:el('btn-cancel-script').style.display,
   pause:el('btn-pause-script').style.display},
  admission:{active:!!context._scriptRecoveryRunActive,accepted:context._scriptRecoveryAcceptedRun||0,
   generation:context._scriptRecoveryGeneration},epoch:context._bookSelectionEpoch},failures:[]}));
''' .replace('ROWSPEC', json.dumps(scenario))
            script = HARNESS + '\n(async()=>{\n' + setup + "\n})().catch(e=>{console.error(e);process.exitCode=1;});\n"
            captured = []
            original = subprocess.run
            def run_capture(args, **kwargs):
                completed = original(args, **kwargs)
                for line in completed.stdout.splitlines():
                    if line.startswith('RESULT '):
                        captured.append(json.loads(line[len('RESULT '):]))
                return completed
            subprocess.run = run_capture
            try:
                result = subprocess.run(['node','-e',script,str(CORE),str(WORKBENCH)],
                                  capture_output=True,text=True,timeout=20)
            finally:
                subprocess.run = original
            self.assertEqual(0,result.returncode,f'{scenario["name"]}: {result.stderr}')
            detail.extend(captured)
        target = Path.home() / '.cache/aa2-2241-matrix'
        target.mkdir(parents=True,exist_ok=True)
        (target/'listener-cases.json').write_text(json.dumps({'cases':len(detail),'detail':detail},indent=2),encoding='utf-8')
        self.assertEqual(len(detail),len(scenarios))

    def test_listener_case_detects_reservation_mutation(self):
        source = CORE.read_text(encoding='utf-8')
        original = "const runToken = window.reserveScriptRecoveryRun('generate');"
        self.assertIn(original, source)
        target = Path.home() / '.cache/aa2-2241-matrix'
        target.mkdir(parents=True, exist_ok=True)
        mutant = target / 'mutant-listener-reservation.js'
        mutant.write_text(source.replace(original, 'const runToken = 0;', 1), encoding='utf-8')
        scenario = (
            "el('file-upload').files=[];\n"
            "await el('btn-gen-script').listeners.click();\n"
            "await settle();\n"
            "assert(context._scriptRecoveryRunToken>0,'listener reservation lost');\n"
        )
        script = HARNESS + LISTENER_EXTRAS + '\n(async()=>{\n' + scenario + '\n})().catch(e=>{console.error(e);process.exitCode=1;});\n'
        result = subprocess.run(['node','-e',script,str(mutant),str(WORKBENCH)],capture_output=True,text=True,timeout=20)
        self.assertNotEqual(0,result.returncode,'listener case did not detect reservation mutation')


if __name__ == '__main__':
    unittest.main()
