import json
from pathlib import Path
import subprocess
import threading
import unittest
from unittest.mock import patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from routers import script
from tests import test_script_recovery as fixtures
from tests import test_script_recovery_transaction as transactions
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.frontend_source import build_frontend_js_dir


class ScriptRecoveryResponseTests(unittest.TestCase):
    def test_legacy_retry_requires_current_explicit_confirmation_and_keeps_saved_options(self):
        import core
        with transactions.ScriptRecoveryTransactionTests().fixture() as (root, path):
            source = root / 'source.txt'; source.write_text('Source for this book.')
            (root / 'state.json').write_text(json.dumps({
                'input_file_path': str(source), 'script_generation_input_file': str(source),
                'script_generation_options': {'strip_front_matter': False}}))
            api = FastAPI(); api.add_middleware(core.TaskClaimMiddleware); api.include_router(script.router)
            calls = []
            with TestClient(api) as client, patch.object(core, 'acquire_gpu_lock', return_value=None), \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'build_generate_script_command', return_value=['stand-in']) as build, \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'run_process', side_effect=lambda *args: calls.append(args)):
                tokens = client.get('/api/generate_script/recovery').json()['legacy_confirmation']
                self.assertEqual(409, client.post('/api/generate_script/retry', json={}).status_code)
                checkpoint = Path(script.three_pass_checkpoint_path(path))
                changed = json.loads(checkpoint.read_text()); changed['elapsed_s'] = {'segment': 1}
                checkpoint.write_text(json.dumps(changed))
                payload = {'legacy_checkpoint_token':tokens['checkpoint_token'],
                           'legacy_book_token':tokens['book_token']}
                self.assertEqual(409, client.post('/api/generate_script/retry', json=payload).status_code)
                self.assertEqual([], calls)
                tokens = client.get('/api/generate_script/recovery').json()['legacy_confirmation']
                payload['legacy_checkpoint_token'] = tokens['checkpoint_token']
                self.assertEqual(200, client.post('/api/generate_script/retry', json=payload).status_code)
                self.assertFalse(build.call_args.kwargs['strip_front_matter'])
                self.assertIn('--require-matching-checkpoint', calls[0][0])
                self.assertNotIn('--run-spec-receipt', calls[0][0])

    def test_legacy_retry_ignores_real_task_lock_on_checkout_data_dir(self):
        import tempfile
        import core
        from task_ownership import acquire_task_lease
        with tempfile.TemporaryDirectory() as shared_tmp:
            with patch.object(core, 'DATA_DIR', shared_tmp), \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', shared_tmp):
                with acquire_task_lease(core.DATA_DIR, 'script', ['script']):
                    self.test_legacy_retry_requires_current_explicit_confirmation_and_keeps_saved_options()

    def test_legacy_retry_confirmation_ui_requires_explicit_choice(self):
        code = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const src=fs.readFileSync(process.argv[1],'utf8');let posts=[],confirm=false;
const buttons={};for(const id of ['btn-gen-script','btn-retry-script','btn-cancel-script','btn-pause-script']) buttons[id]={disabled:false,style:{}};
const ctx={window:{_scriptRecoveryGeneration:0,_scriptRecoveryPending:false,_scriptRecoveryConfirmed:{generation:0,recoverable:true,book:'book-A',bookEpoch:0,selection:null},_scriptRecoveryBookEpoch:0,_selectedUploadIdentity:null},currentBookFilename:'book-A',document:{getElementById:id=>buttons[id]},API:{get:async()=>({recoverable:true,legacy_confirmation:{checkpoint_token:'a'.repeat(64),book_token:'b'.repeat(64)}}),post:async(path,data)=>posts.push({path,data})},showConfirm:async()=>confirm,_resetPauseBtn:()=>{},pollScriptLogs:()=>{},refreshScriptRecovery:()=>{},showActionError:()=>{},scriptBatchPoller:null};vm.createContext(ctx),ctx.t=ctx.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),ctx.formatUiSafetyText=ctx.formatUiSafetyText||((key,english,values=Object())=>ctx.t(key,english,values)),ctx.tSafety=ctx.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',ctx.t(key,english,values)],['secondary',null]]));
vm.runInContext(src.slice(src.indexOf('function scriptRecoveryContextMatches('),src.indexOf('async function refreshScriptRecovery()')),ctx);
vm.runInContext(fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-script-recovery.js'),'utf8'),ctx);
vm.runInContext(src.slice(src.indexOf('window.retryScriptGeneration ='),src.indexOf('// --- Script Batch Mode ---')),ctx);
(async()=>{await ctx.window.retryScriptGeneration();assert.equal(posts.length,0);confirm=true;await ctx.window.retryScriptGeneration();assert.equal(posts.length,1);assert.equal(posts[0].data.legacy_checkpoint_token,'a'.repeat(64));assert.equal(posts[0].data.legacy_book_token,'b'.repeat(64));})().catch(e=>{console.error(e);process.exit(1)});
"""
        source = (build_frontend_js_dir() / 'app-core.js')
        result = subprocess.run(['node', '-e', code, str(source)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_native_recovery_renderer_leads_with_choices_and_retains_diagnostics(self):
        code = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const core=fs.readFileSync(process.argv[1],'utf8'),panel={style:{},innerHTML:''};
const ctx={window:{},document:{getElementById:()=>panel},isScriptRetryBusy:()=>false};vm.createContext(ctx),ctx.t=ctx.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),ctx.formatUiSafetyText=ctx.formatUiSafetyText||((key,english,values=Object())=>ctx.t(key,english,values)),ctx.tSafety=ctx.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',ctx.t(key,english,values)],['secondary',null]]));
vm.runInContext(core.slice(core.indexOf('function escapeHtml('),core.indexOf('// Parse a numeric input')),ctx);
vm.runInContext(core.slice(core.indexOf('const SCRIPT_LLM_ERROR_MESSAGES ='),core.indexOf('// --- Setup Tab ---')),ctx);
vm.runInContext(core.slice(core.indexOf('function renderScriptRecovery('),core.indexOf('async function onCopyRecoveryPrompt(')),ctx);
for(const pass of ['segment','attribute','instruct']){
 const detail={failed_pass:pass,source:'<script>unsafe()</script>日本語',failed_chunk:2,chunks_total:4,chunks_done:1,batch_entries:[{}],batch_indices:[8],last_error:{category:'transport',http_status:503,error:'<img onerror=unsafe()>'},attempts:[{attempt:1,http_status:503,error:'<bad>'}],retry_profile:{api_retry_limit:0,retry_initial_delay_seconds:2,retry_multiplier:2,retry_jitter:0.1}};
 const snapshot=JSON.stringify(detail);ctx.renderScriptRecovery(detail);const h=panel.innerHTML;
 assert(h.indexOf('model did not return a usable result')<h.indexOf('Technical details'));
 assert(/<details class="mb-3">/.test(h));assert(!/<details[^>]*\bopen/.test(h));
 const diagnostics=h.slice(h.indexOf('<details'),h.indexOf('</details>'));assert(diagnostics.includes('HTTP 503'));assert(diagnostics.includes('backoff 2s'));assert(diagnostics.includes('&lt;bad&gt;'));
 assert(!h.includes('<img'));assert(!h.includes('<script>'));assert(h.includes('日本語'));
 const actions=h.slice(h.indexOf('</details>'));
 for(const fn of ['retryScriptGeneration','onCopyRecoveryPrompt','onInjectRecoverySegmentation','onSkipRecoveryChunk']){assert(actions.includes('onclick="'+fn+'()"'));}
 assert(actions.includes('id="script-recovery-inject"'));assert.strictEqual(JSON.stringify(detail),snapshot);assert.strictEqual(ctx.window._scriptRecoveryDetail,detail);
}
ctx.renderScriptRecovery(null);assert.strictEqual(panel.innerHTML,'');assert.strictEqual(panel.style.display,'none');
"""
        source = (build_frontend_js_dir() / 'app-core.js')
        result = subprocess.run(['node', '-e', code, str(source)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_recovery_panel_and_task_log_translate_allowlisted_llm_errors_and_redact_raw_data(self):
        import llm_provider
        static = Path(__file__).resolve().parent.parent / 'static'
        code = r"""
const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert');
const staticDir=process.argv[1];
const core=require(path.join(staticDir,'../tests/frontend_source.cjs')).readCoreSource(staticDir);
const i18n=fs.readFileSync(path.join(staticDir,'js','app-i18n.js'),'utf8');
const catalogs={};
for(const loc of ['en','es-419','ja','zh-CN']){
 const raw=JSON.parse(fs.readFileSync(path.join(staticDir,'i18n',`ui.${loc}.json`),'utf8'));
 const messages={};for(const [k,v] of Object.entries(raw)){if(k!=='_meta'){messages[k]=v;}}
 catalogs[loc]={meta:raw._meta||{},messages};
}
const secretBody='SYNTHETIC_SECRET_PROVIDER_BODY';
const xss='<img src=x onerror=alert(1)>';
function makeEnv(locale,override=null){
 const panel={style:{},innerHTML:''};
 const logEl={style:{},scrollHeight:80,clientHeight:80,_text:'',_scrollTop:0,
  get innerText(){return this._text;},set innerText(v){this._text=v;},
  get scrollTop(){return this._scrollTop;},set scrollTop(v){this._scrollTop=v;},
  appendChild(node){this._text+=node.textContent;}};
 const ctx={window:{},console,document:{getElementById:id=>id==='script-recovery-panel'?panel:logEl,createTextNode:text=>({textContent:text})},isScriptRetryBusy:()=>false};
 ctx.window=ctx;vm.createContext(ctx);vm.runInContext(i18n,ctx);
 for(const loc of ['es-419','ja','zh-CN']){vm.runInContext(`uiCatalogs.set(${JSON.stringify(loc)},${JSON.stringify((override&&override[loc])||catalogs[loc])});`,ctx);}
 vm.runInContext(`uiLocale=${JSON.stringify(locale)};`,ctx);
 const slice=(a,b)=>{const i=core.indexOf(a),j=core.indexOf(b,i);assert(i>=0&&j>i,'missing '+a);return core.slice(i,j);};
 vm.runInContext(slice('function escapeHtml(','// Parse a numeric input'),ctx);
 vm.runInContext(slice('function formatServerValues(','function getBracketRoleLabels('),ctx);
 vm.runInContext(slice('function getTaskLogUpdate(','// --- Setup Tab ---'),ctx);
 vm.runInContext(slice('function renderScriptRecovery(','async function onCopyRecoveryPrompt('),ctx);
 return {ctx,panel,logEl};
}
const cases=[
 ['error.llm.auth',{},'auth'],
 ['error.llm.not_found',{},'not_found'],
 ['error.llm.unsupported_parameter',{},'api_error'],
 ['error.llm.effort_unsupported',{},'reasoning_effort'],
 ['error.llm.thinking_disabled',{},'reasoning_effort'],
 ['error.llm.effort_levels',{levels:'low, high'},'reasoning_effort'],
];
// Single-source parity with llm_provider constants (passed via argv[2]).
const pySpec=JSON.parse(process.argv[2]);
const envEn=makeEnv('en');
const jsMessages=JSON.parse(JSON.stringify(vm.runInContext('({...SCRIPT_LLM_ERROR_MESSAGES,[SCRIPT_LLM_EFFORT_LEVELS_KEY]:SCRIPT_LLM_EFFORT_LEVELS_ENGLISH})',envEn.ctx)));
assert.deepStrictEqual(jsMessages,pySpec.messages);
assert.deepStrictEqual(JSON.parse(JSON.stringify(vm.runInContext('SCRIPT_EFFORT_LEVELS',envEn.ctx))),pySpec.effort_levels);
for(const loc of ['en','es-419','ja','zh-CN','qps-ploc']){
 const {ctx,panel,logEl}=makeEnv(loc);const renderLog=ctx.createTaskLogRenderer(logEl);let runId=0;
 for(const [key,vals,cat] of cases){
  const expected=loc==='qps-ploc'?null:catalogs[loc].messages[key].replace('{levels}',vals.levels||'');
  ctx.renderScriptRecovery({failed_pass:'segment',failed_chunk:1,chunks_total:2,chunks_done:0,source:'Synthetic.',failure_codes:[cat],
   last_error:{category:cat,http_status:400,outcome:'api_error',error:secretBody,message_key:key,message_values:vals},
   attempts:[{attempt:1,outcome:'api_error',error_category:cat,http_status:400,error:secretBody,message_key:key,message_values:vals}],
   retry_profile:{api_retry_limit:0,retry_initial_delay_seconds:1,retry_multiplier:2,retry_jitter:0}});
  const html=panel.innerHTML;
  assert(html.includes('data-recovery-cause'),loc+' '+key+' missing cause banner');
  assert(!html.includes(secretBody),loc+' '+key+' leaked provider body');
  assert(!html.includes(key),loc+' '+key+' leaked raw key');
  if(expected!==null){
   assert(html.includes(expected),loc+' '+key+' missing translated panel text');
   const lastPrefix=catalogs[loc].messages['script.recovery.last-error'].split('{category}')[0];
   const lastLine=html.split(lastPrefix)[1].split('</div>')[0];
   assert(lastLine.includes(expected),loc+' '+key+' last error missing translation');
   assert(!lastLine.startsWith(cat+' '),loc+' '+key+' left raw category');
   const expectedHttp=catalogs[loc].messages['script.recovery.http'].replace('{status}','400');
   assert(lastLine.includes(expectedHttp),loc+' '+key+' lost HTTP status');
   assert(!lastLine.includes(' — '),loc+' '+key+' duplicated cause after em dash');
  }
  renderLog({run_id:'r'+(++runId),running:false,logs:[`Error: pass 1 (segment) failed on chunk 1/2: ${cat} (${key}) (HTTP 400 Bad Request)`]});
  assert(!logEl.innerText.includes(key),loc+' '+key+' leaked raw key in task log');
  const logKey=key==='error.llm.effort_levels'?'error.llm.effort_unsupported':key;
  if(loc==='qps-ploc'){assert(logEl.innerText.includes('['),loc+' '+key+' pseudo log');}
  else{assert(logEl.innerText.includes(catalogs[loc].messages[logKey]),loc+' '+key+' missing translated log');}
 }
 // Appended log line (same prefix path) also translates instead of printing raw key.
 renderLog({run_id:'append',running:true,logs:['Starting step 1']});
 renderLog({run_id:'append',running:false,logs:['Starting step 1','Error: pass 1 (segment) failed on chunk 1/2: auth (error.llm.auth) (HTTP 401 Unauthorized)']});
 assert(!logEl.innerText.includes('error.llm.auth'),loc+' appended raw key in task log');
 if(loc==='qps-ploc'){assert(logEl.innerText.includes('['),loc+' appended pseudo log');}
 else{assert(logEl.innerText.includes(catalogs[loc].messages['error.llm.auth']),loc+' appended missing translated log');}
}
// Partial locale falls back cleanly to English, including interpolated effort_levels.
{
 const {ctx,panel,logEl}=makeEnv('es-419',{'es-419':{meta:{},messages:{}}});
 const english=catalogs.en.messages['error.llm.auth'];
 ctx.renderScriptRecovery({failed_pass:'segment',failed_chunk:1,chunks_total:2,chunks_done:0,source:'Synthetic.',failure_codes:['auth'],
  last_error:{category:'auth',http_status:401,outcome:'api_error',error:secretBody,message_key:'error.llm.auth',message_values:{}},attempts:[],retry_profile:{api_retry_limit:0,retry_initial_delay_seconds:1,retry_multiplier:2,retry_jitter:0}});
 assert(panel.innerHTML.includes(english)&&!panel.innerHTML.includes(secretBody)&&!panel.innerHTML.includes('error.llm.auth'));
 assert.strictEqual(ctx.formatScriptLlmError('error.llm.effort_levels',{levels:'low, high'}),
  catalogs.en.messages['error.llm.effort_levels'].replace('{levels}','low, high'));
 ctx.createTaskLogRenderer(logEl)({run_id:'fallback',running:false,logs:['Error: pass 1 (segment) failed on chunk 1/1: auth (error.llm.auth) (HTTP 401 Unauthorized)']});
 assert(logEl.innerText.includes(english)&&!logEl.innerText.includes('error.llm.auth'));
}
// Negative controls: unallowlisted keys, malformed/XSS effort levels, extra values.
{
 const {ctx,panel,logEl}=makeEnv('es-419');
 ctx.renderScriptRecovery({failed_pass:'segment',failed_chunk:1,chunks_total:2,chunks_done:0,source:'Synthetic.',failure_codes:['api_error'],
  last_error:{category:'api_error',http_status:400,outcome:'api_error',error:null,message_key:'error.llm.local_optimize_failed',message_values:{category:'auth'}},
  attempts:[{attempt:1,outcome:'api_error',error_category:'api_error',http_status:400,error:null,message_key:'error.llm.effort_levels',message_values:{levels:xss}}],
  retry_profile:{api_retry_limit:0,retry_initial_delay_seconds:1,retry_multiplier:2,retry_jitter:0}});
 assert(!panel.innerHTML.includes('data-recovery-cause'));
 assert(!panel.innerHTML.includes(xss));
 assert(!panel.innerHTML.includes('error.llm.local_optimize_failed'));
 assert(!panel.innerHTML.includes('error.llm.effort_levels'));
 assert.strictEqual(ctx.formatScriptLlmError('error.llm.effort_levels',{levels:''}),null);
 assert.strictEqual(ctx.formatScriptLlmError('error.llm.effort_levels',{levels:'low, , high'}),null);
 assert.strictEqual(ctx.formatScriptLlmError('error.llm.effort_levels',{levels:'low, high, '}),null);
 assert.strictEqual(ctx.formatScriptLlmError('error.llm.effort_levels',{levels:Array(9).fill('low').join(', ')}),null);
 assert.strictEqual(ctx.formatScriptLlmError('error.llm.effort_levels',{levels:['low']}),null);
 assert.strictEqual(ctx.formatScriptLlmError('error.llm.effort_levels',{}),null);
 assert.strictEqual(ctx.formatScriptLlmError('error.llm.effort_levels',{levels:'low, high',extra:secretBody}),
  catalogs['es-419'].messages['error.llm.effort_levels'].replace('{levels}','low, high'));
 assert.strictEqual(ctx.formatScriptLlmError('error.llm.auth',{extra:secretBody}),catalogs['es-419'].messages['error.llm.auth']);
 assert.strictEqual(ctx.formatScriptLlmError(['error.llm.auth'],{}),null);
 assert.strictEqual(ctx.formatScriptLlmError('constructor',{}),null);
 assert.strictEqual(ctx.formatScriptLlmError(null,{}),null);
 assert.strictEqual(ctx.formatTaskLogLine('Error: pass 1 (segment) failed on chunk 1/1: api_error (error.llm.evil_provider)'),'Error: pass 1 (segment) failed on chunk 1/1: api_error (error.llm.evil_provider)');
 assert.strictEqual(ctx.formatTaskLogLine('Error: pass 1 (segment) failed on chunk 1/1: api_error (error.llm.local_optimize_failed)'),'Error: pass 1 (segment) failed on chunk 1/1: api_error (error.llm.local_optimize_failed)');
 // Positive error-line patterns rewrite allowlisted parenthesized tokens.
 assert.strictEqual(ctx.formatTaskLogLine('  Error: (error.llm.not_found)'),`  Error: (${catalogs['es-419'].messages['error.llm.not_found']})`);
 assert.strictEqual(ctx.formatTaskLogLine('[ERROR] (error.llm.unsupported_parameter)'),`[ERROR] (${catalogs['es-419'].messages['error.llm.unsupported_parameter']})`);
 assert.strictEqual(ctx.formatTaskLogLine('RuntimeError: (error.llm.effort_levels)'),`RuntimeError: (${catalogs['es-419'].messages['error.llm.effort_unsupported']})`);
 assert.strictEqual(ctx.formatTaskLogLine('APIError: (error.llm.thinking_disabled)'),`APIError: (${catalogs['es-419'].messages['error.llm.thinking_disabled']})`);
 assert.strictEqual(ctx.formatTaskLogLine('pass 1 (segment) failed on chunk 1/5: auth (error.llm.auth) (HTTP 401 Unauthorized)'),`pass 1 (segment) failed on chunk 1/5: auth (${catalogs['es-419'].messages['error.llm.auth']}) (HTTP 401 Unauthorized)`);
 assert.strictEqual(ctx.formatTaskLogLine('(error.llm.effort_unsupported)'),`(${catalogs['es-419'].messages['error.llm.effort_unsupported']})`);
 assert.strictEqual(ctx.formatTaskLogLine('Error: first (error.llm.auth) and second (error.llm.not_found)'),`Error: first (${catalogs['es-419'].messages['error.llm.auth']}) and second (${catalogs['es-419'].messages['error.llm.not_found']})`);
 assert.strictEqual(ctx.formatTaskLogLine('[1] Error: pass 1 (segment) failed on chunk 1/5: api_error, auth (error.llm.auth) (HTTP 401 Unauthorized)'),`[1] Error: pass 1 (segment) failed on chunk 1/5: api_error, auth (${catalogs['es-419'].messages['error.llm.auth']}) (HTTP 401 Unauthorized)`);
 assert.strictEqual(ctx.formatTaskLogLine('[12] Error: pass 1 (segment) failed on chunk 3/10: reasoning_effort (error.llm.effort_levels) (HTTP 400 Bad Request)'),`[12] Error: pass 1 (segment) failed on chunk 3/10: reasoning_effort (${catalogs['es-419'].messages['error.llm.effort_unsupported']}) (HTTP 400 Bad Request)`);
 assert.strictEqual(ctx.formatTaskLogLine('[1] (error.llm.auth)'),`[1] (${catalogs['es-419'].messages['error.llm.auth']})`);
 // Non-error lines and malformed tokens stay untouched.
 assert.strictEqual(ctx.formatTaskLogLine('Loading book: my_novel_(error.llm.auth).epub'),'Loading book: my_novel_(error.llm.auth).epub');
 assert.strictEqual(ctx.formatTaskLogLine('[1] Loading book: my_novel_(error.llm.auth).epub'),'[1] Loading book: my_novel_(error.llm.auth).epub');
 assert.strictEqual(ctx.formatTaskLogLine('[1] Saved file: report_(error.llm.not_found).txt'),'[1] Saved file: report_(error.llm.not_found).txt');
 assert.strictEqual(ctx.formatTaskLogLine('[1] Note: Error: my_novel_(error.llm.auth).epub'),'[1] Note: Error: my_novel_(error.llm.auth).epub');
 assert.strictEqual(ctx.formatTaskLogLine('[1] first (error.llm.auth) and second (error.llm.not_found)'),'[1] first (error.llm.auth) and second (error.llm.not_found)');
 assert.strictEqual(ctx.formatTaskLogLine('Saved file: report_(error.llm.not_found).txt'),'Saved file: report_(error.llm.not_found).txt');
 assert.strictEqual(ctx.formatTaskLogLine('Info: ignoring literal (error.llm.auth) token'),'Info: ignoring literal (error.llm.auth) token');
 assert.strictEqual(ctx.formatTaskLogLine('Note: Error: my_novel_(error.llm.auth).epub'),'Note: Error: my_novel_(error.llm.auth).epub');
 assert.strictEqual(ctx.formatTaskLogLine('first (error.llm.auth) and second (error.llm.not_found)'),'first (error.llm.auth) and second (error.llm.not_found)');
 assert.strictEqual(ctx.formatTaskLogLine('Error: (error.llm.AUTH)'),'Error: (error.llm.AUTH)');
 assert.strictEqual(ctx.formatTaskLogLine('Error: ( error.llm.auth )'),'Error: ( error.llm.auth )');
 assert.strictEqual(ctx.formatTaskLogLine(''),'');
 assert.strictEqual(ctx.formatTaskLogLine(null),null);
 ctx.createTaskLogRenderer(logEl)({run_id:'neg',running:false,logs:[`Error: pass 1 (segment) failed on chunk 1/1: auth (error.llm.auth) ${xss}`]});
 assert(logEl.innerText.includes(catalogs['es-419'].messages['error.llm.auth']));
 ctx.createTaskLogRenderer(logEl)({run_id:'batch',running:true,logs:[
  '[1] Loading book: my_novel_(error.llm.auth).epub',
  '[1] Error: pass 1 (segment) failed on chunk 1/5: api_error, auth (error.llm.auth) (HTTP 401 Unauthorized)',
  '[12] Error: pass 1 (segment) failed on chunk 3/10: reasoning_effort (error.llm.effort_levels) (HTTP 400 Bad Request)',
 ]});
 const batchLines=logEl.innerText.split('\n');
 assert.strictEqual(batchLines[0],'[1] Loading book: my_novel_(error.llm.auth).epub');
 assert(batchLines[1].includes(catalogs['es-419'].messages['error.llm.auth'])&&!batchLines[1].includes('(error.llm.auth)'));
 assert(batchLines[2].includes(catalogs['es-419'].messages['error.llm.effort_unsupported'])&&!batchLines[2].includes('(error.llm.effort_levels)'));
 assert.strictEqual(ctx.getUiCatalogMisses().length,0);
}
// Fallback when formatServerValues is absent (minimal slices).
{
 const {ctx}=makeEnv('en');
 delete ctx.formatServerValues;
 assert.strictEqual(ctx.formatScriptLlmError('error.llm.auth'),catalogs.en.messages['error.llm.auth']);
 assert.strictEqual(ctx.formatScriptLlmError('error.llm.effort_levels',{levels:'low, high'}),catalogs.en.messages['error.llm.effort_levels'].replace('{levels}','low, high'));
 delete ctx.t;
 assert.strictEqual(ctx.formatScriptLlmError('error.llm.auth'),catalogs.en.messages['error.llm.auth']);
 assert.strictEqual(ctx.formatScriptLlmError('error.llm.effort_levels',{levels:'low, high'}),catalogs.en.messages['error.llm.effort_levels'].replace('{levels}','low, high'));
}
"""
        py_spec = json.dumps({
            'messages': llm_provider._REASONING_EFFORT_MESSAGES,
            'effort_levels': list(llm_provider.SERVING_EFFORT_LEVELS),
        })
        result = subprocess.run(['node', '-e', code, str(static), py_spec], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_optional_detail_matches_dedicated_endpoint_for_failed_passes(self):
        for pass_name in ('segment', 'attribute', 'instruct'):
            with self.subTest(pass_name=pass_name), transactions.ScriptRecoveryTransactionTests().fixture() as (root, path):
                if pass_name != 'segment':
                    fixtures._write_failed_attribute_run(str(root))
                if pass_name == 'instruct':
                    checkpoint_path = Path(script.three_pass_checkpoint_path(path))
                    checkpoint = json.loads(checkpoint_path.read_text())
                    checkpoint['stage'] = 'instruct_failed'
                    checkpoint['failed']['pass'] = 'instruct'
                    for entry in checkpoint['failed']['entries']:
                        entry['speaker'] = 'HOLMES'
                    checkpoint_path.write_text(json.dumps(checkpoint))
                    manifest_path = Path(script.three_pass_manifest_path(path))
                    manifest = json.loads(manifest_path.read_text())
                    manifest['failed_pass'] = 'instruct'
                    manifest_path.write_text(json.dumps(manifest))
                api = FastAPI(); api.include_router(script.router)
                with TestClient(api) as client:
                    metadata = client.get('/api/generate_script/recovery').json()
                    combined = client.get('/api/generate_script/recovery?include_detail=true').json()
                    dedicated = client.get('/api/generate_script/recovery/detail').json()
                self.assertTrue(metadata['recoverable'])
                self.assertNotIn('detail', metadata)
                self.assertNotIn('source', metadata)
                self.assertEqual(metadata, {key: value for key, value in combined.items() if key != 'detail'})
                self.assertEqual(dedicated, combined['detail'])
                self.assertEqual(pass_name, combined['detail']['failed_pass'])

    def test_no_failed_checkpoint_keeps_retry_metadata_without_detail(self):
        with transactions.ScriptRecoveryTransactionTests().fixture() as (_root, path):
            Path(script.three_pass_checkpoint_path(path)).unlink()
            response = script.ensure_script_recovery_response(True)
            self.assertTrue(response['recoverable'])
            self.assertIsNone(response['detail'])

    def test_stale_book_and_completed_manifest_do_not_expose_detail(self):
        for change in ('book', 'complete'):
            with self.subTest(change=change), transactions.ScriptRecoveryTransactionTests().fixture() as (root, path):
                if change == 'book':
                    (root / 'state.json').write_text(json.dumps({
                        'input_file_path': 'new.txt', 'script_generation_input_file': 'old.txt'}))
                else:
                    manifest = Path(script.three_pass_manifest_path(path))
                    data = json.loads(manifest.read_text()); data['status'] = 'complete'
                    manifest.write_text(json.dumps(data))
                self.assertEqual({'recoverable': False}, script.ensure_script_recovery_response(True))

    def test_corrupt_checkpoint_fails_detail_without_hiding_metadata_or_editing_evidence(self):
        with transactions.ScriptRecoveryTransactionTests().fixture() as (_root, path):
            checkpoint = Path(script.three_pass_checkpoint_path(path))
            original = b'{"stage":'
            checkpoint.write_bytes(original)
            api = FastAPI(); api.include_router(script.router)
            with TestClient(api) as client:
                metadata = client.get('/api/generate_script/recovery')
                combined = client.get('/api/generate_script/recovery?include_detail=true')
                dedicated = client.get('/api/generate_script/recovery/detail')
            self.assertEqual(200, metadata.status_code)
            self.assertTrue(metadata.json()['recoverable'])
            self.assertEqual(409, combined.status_code)
            self.assertEqual(dedicated.json(), combined.json())
            self.assertEqual(original, checkpoint.read_bytes())

    def test_malformed_unchecked_evidence_returns_controlled_recovery(self):
        for label, passes in (('empty_list', []),
                              ('string_count', {'attribute': {'unchecked_entries': '2'}})):
            with self.subTest(label=label), \
                    transactions.ScriptRecoveryTransactionTests().fixture() as (root, path):
                manifest_path = Path(script.three_pass_manifest_path(path))
                manifest = json.loads(manifest_path.read_text())
                manifest['passes'] = passes
                manifest_path.write_text(json.dumps(manifest))
                api = FastAPI(); api.include_router(script.router)
                with TestClient(api, raise_server_exceptions=False) as client:
                    response = client.get('/api/generate_script/recovery')
                self.assertEqual(200, response.status_code)
                payload = response.json()
                self.assertTrue(payload['recoverable'])
                self.assertIsNone(payload['unchecked_count'])
                self.assertFalse(payload['unchecked_count_valid'])

    def test_explicit_null_pass_status_is_invalid_but_omitted_legacy_is_not(self):
        for label, passes, valid in (
                ('null', {'attribute': {'status': None, 'unchecked_entries': 0}}, False),
                ('omitted_legacy', {'attribute': {'unchecked_entries': 0}}, True)):
            with self.subTest(label=label), \
                    transactions.ScriptRecoveryTransactionTests().fixture() as (root, path):
                manifest_path = Path(script.three_pass_manifest_path(path))
                manifest = json.loads(manifest_path.read_text())
                manifest['passes'] = passes
                manifest_path.write_text(json.dumps(manifest))
                api = FastAPI(); api.include_router(script.router)
                with TestClient(api) as client:
                    response = client.get('/api/generate_script/recovery')
                self.assertEqual(200, response.status_code)
                payload = response.json()
                self.assertTrue(payload['recoverable'])
                self.assertEqual(valid, payload['unchecked_count_valid'])

    def test_optional_reader_waits_for_complete_native_publication(self):
        from tests.test_support import intercept_book_publications
        with transactions.ScriptRecoveryTransactionTests().fixture() as (_root, path):
            entered, release, read = threading.Event(), threading.Event(), threading.Event()
            errors, responses = [], []
            def published(target):
                if str(target) == script.three_pass_checkpoint_path(path):
                    entered.set()
                    if not release.wait(5):
                        raise AssertionError('publication not released')
            def publish():
                try:
                    script.apply_manual_recovery(transactions.ScriptRecoveryTransactionTests.entries(), 'manual')
                except BaseException as error:
                    errors.append(error)
            def observe(client):
                try:
                    responses.append(client.get('/api/generate_script/recovery?include_detail=true'))
                    read.set()
                except BaseException as error:
                    errors.append(error)
            api = FastAPI(); api.include_router(script.router)
            with TestClient(api) as client, intercept_book_publications(transactions.books, after=published):
                writer = threading.Thread(target=publish); reader = threading.Thread(target=observe, args=(client,))
                writer.start()
                try:
                    self.assertTrue(entered.wait(2)); reader.start()
                    self.assertFalse(read.wait(.15), 'reader observed half-published recovery')
                finally:
                    release.set(); writer.join(5)
                    if reader.ident is not None:
                        reader.join(5)
            self.assertFalse(writer.is_alive() or reader.is_alive())
            self.assertEqual([], errors)
            self.assertEqual(200, responses[0].status_code)

    def test_real_ui_handler_uses_one_request_and_preserves_controls(self):
        source = (build_frontend_js_dir() / 'app-core.js')
        js = r'''
const assert=require('assert'),fs=require('fs'),vm=require('vm');
const source=fs.readFileSync(process.argv[1],'utf8');
const recovery=fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-script-recovery.js'),'utf8');
const handler=source.slice(source.indexOf('function scriptRecoveryContextMatches('),source.indexOf('// Failed-request recovery panel'));
(async()=>{
 for(const mode of ['detail','no-detail','none','error']) {
  const calls=[],renders=[],toasts=[],errors=[];const retry={style:{}},panel={style:{display:'block'}};
  const detail={recoverable:true,source:'frozen',prompt:{system:'system',user:'user'}};
  const context={window:{_scriptRecoveryDetail:detail,_scriptRecoveryGeneration:0,_scriptRecoveryPending:false,_scriptRecoveryConfirmed:null,_scriptRecoveryBookEpoch:0,_selectedUploadIdentity:null},currentBookFilename:'book-A',document:{getElementById:id=>id==='btn-retry-script'?retry:panel},
   API:{get:async path=>{calls.push(path);if(mode==='error'){throw new Error('unavailable');}
    return {recoverable:mode!=='none',failed_pass:'segment',detail:mode==='detail'?detail:null};}},
   showToast:(...args)=>toasts.push(args),renderScriptRecovery:value=>renders.push(value),
   showActionError:(...args)=>errors.push(args),
   getActionErrorMessage:(label,error,detail)=>[label,error.message,detail].join(' '),
   escapeHtml:text=>text,
   t:(key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))};
  vm.runInNewContext(recovery + '\n' + handler,context);await context.refreshScriptRecovery();
  assert.deepStrictEqual(calls,['/api/generate_script/recovery?include_detail=true']);
  assert.strictEqual(retry.style.display,(mode==='detail'||mode==='no-detail')?'inline-block':'none');
  if(mode==='error'){
   assert.strictEqual(panel.style.display,'');
   assert.match(panel.innerHTML,/role="status"/);
   assert.match(panel.innerHTML,/Check recovery status/);
   assert.match(panel.innerHTML,/onclick="refreshScriptRecovery\(\)"/);
   assert.match(errors[0][2],/Check recovery status/);
   assert.strictEqual(context.window._scriptRecoveryDetail,null);
   assert.strictEqual(renders.length,0);
   assert.strictEqual(errors.length,1);
   assert.strictEqual(errors[0][3],'warning');
  }
  else{assert.strictEqual(renders[0],mode==='detail'?detail:null);}
  assert.strictEqual(toasts.length,(mode==='detail'||mode==='no-detail')?1:0);
 }
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
        result = subprocess.run(['node', '-e', js, str(source)], capture_output=True, text=True)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_fenced_recovery_surfaces_server_detail_and_start_over(self):
        source = (build_frontend_js_dir() / 'app-core.js')
        js = r'''
const assert=require('assert'),fs=require('fs'),vm=require('vm');
const source=fs.readFileSync(process.argv[1],'utf8');
const recovery=fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-script-recovery.js'),'utf8');
const handler=source.slice(source.indexOf('function scriptRecoveryContextMatches('),source.indexOf('// Failed-request recovery panel'));
(async()=>{
 for(const withDetail of [true,false]) {
  const calls=[],toasts=[],renders=[];const retry={style:{}},panel={style:{display:'none'},innerHTML:''};
  const serverDetail='The approved cast changed since this run started, so it cannot resume.';
  const context={window:{_scriptRecoveryGeneration:0,_scriptRecoveryPending:false,_scriptRecoveryConfirmed:null,_scriptRecoveryBookEpoch:0,_selectedUploadIdentity:null},currentBookFilename:'book-A',document:{getElementById:id=>id==='btn-retry-script'?retry:panel},console:{debug(){}},
   API:{get:async path=>{calls.push(path);return {recoverable:false,fenced:true,start_over_required:true,detail:withDetail?serverDetail:null};}},
   showToast:(...args)=>toasts.push(args),renderScriptRecovery:value=>renders.push(value),
   escapeHtml:value=>String(value).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])),
   t:(key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))};
  vm.runInNewContext(recovery + '\n' + handler,context);await context.refreshScriptRecovery();
  assert.deepStrictEqual(calls,['/api/generate_script/recovery?include_detail=true']);
  assert.strictEqual(retry.style.display,'none');
  assert.strictEqual(panel.style.display,'');
  assert.deepStrictEqual(renders,[]);
  assert.strictEqual(toasts.length,1);
  assert(toasts[0][0].includes('approved cast changed'));
  assert(panel.innerHTML.includes('Start over'));
  assert(panel.innerHTML.includes('btn-gen-script-fresh'));
  assert(panel.innerHTML.includes('role="status"'));
  assert(panel.innerHTML.includes('aria-live="polite"'));
  assert(panel.innerHTML.includes('<button type="button"'));
  assert(!panel.innerHTML.includes('<img'));
  if(withDetail){assert(panel.innerHTML.includes(serverDetail));}
 }
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
        result = subprocess.run(['node', '-e', js, str(source)], capture_output=True, text=True)
        self.assertEqual(0, result.returncode, result.stderr)
