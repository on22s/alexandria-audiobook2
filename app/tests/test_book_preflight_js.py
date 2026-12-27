"""Exercise actual preflight controls against a native structured receipt."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from routers import script
from tests.frontend_source import build_frontend_js_dir

class BookPreflightJsTests(unittest.TestCase):
    def run_js(self, extra):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp, 'sample.json'))
            plan = {'1': 3, '2': 4, '3': 2}
            sample = {'label': 'first', 'chunk_index': 0, 'status': 'failed', 'planned_calls': plan, 'failure_codes': {'coverage': 2}, 'error': '<rejected>'}
            script.atomic_json_write({'status': 'failed'}, script.three_pass_manifest_path(output + '.preflight_first.json'))
            script.atomic_json_write({'status': 'failed', 'planned_calls': plan, 'samples': [sample]}, output + '.preflight_manifest.json')
            summary = script.get_completed_book_preflight_summary(output)
        receipt = {'job_id': 'a' * 32, 'status': 'failed', 'source_filename': '<book>.txt', 'source_is_current': False, 'summary': summary}
        source = build_frontend_js_dir() / 'app-core.js'
        harness = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[1],'utf8'),receipt=JSON.parse(process.argv[2]);
const elements={}; for(const id of ['book-preflight-result','btn-book-preflight','btn-cancel-book-preflight','script-first-person-narrator','script-batch-mode','book-preflight-controls','btn-gen-script-fresh']){elements[id]={style:{},innerHTML:'',value:' ALICE ',disabled:false};}
elements['upload-status']={innerHTML:'text-success'};
const posts=[],toasts=[],manual=[]; let poll;
const ctx={currentBookFilename:'book.txt',document:{getElementById:id=>elements[id]},escapeHtml:s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;'),confirmIfRemote:async()=>true,_isStripFrontMatterChecked:()=>false,showToast:s=>toasts.push(s),API:{post:async(url,data)=>{posts.push({url,data});return{...receipt,status:'running'};},get:async url=>url==='/api/status/script'?{running:true,manual_request:{id:'r1',sequence:1}}:receipt},renderManualRequest:(status,task)=>manual.push([status,task]),_startPolling:(key,fetch,options)=>{assert.strictEqual(key,'book_preflight');poll={fetch,options};}};
ctx.window=ctx;vm.createContext(ctx),ctx.t=ctx.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),ctx.formatUiSafetyText=ctx.formatUiSafetyText||((key,english,values=Object())=>ctx.t(key,english,values)),ctx.tSafety=ctx.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',ctx.t(key,english,values)],['secondary',null]]));const run=code=>vm.runInContext(code,ctx);run(source.slice(source.indexOf('function _isLiteralSourcePreservingChecked('),source.indexOf('function _isStripFrontMatterChecked(')));
run(source.slice(source.indexOf('function getTaskLogUpdate('),source.indexOf('// --- Setup Tab ---')));
run(source.slice(source.indexOf('let bookPreflightJob ='),source.indexOf('// End book-preflight controls.')));
'''
        result = subprocess.run(['node', '-e', harness + extra, str(source), json.dumps(receipt)],capture_output=True,text=True,timeout=15)
        self.assertEqual(0,result.returncode,result.stdout+result.stderr)

    def test_native_failure_plan_and_owned_cancel(self):
        self.run_js(r'''
(async()=>{await ctx.startBookPreflight();assert.strictEqual(posts.length,1);assert.strictEqual(posts[0].data.strip_front_matter,false);assert.strictEqual(posts[0].data.first_person_narrator,'ALICE');assert(elements['btn-book-preflight'].disabled);await ctx.cancelBookPreflight();assert.strictEqual(posts[1].url,`/api/generate_script/preflight/${receipt.job_id}/cancel`);assert.match(toasts.at(-1),/worker to exit/);const data=await poll.fetch();await poll.options.onTick(data);assert(poll.options.doneCheck(data));assert.match(elements['book-preflight-result'].innerHTML,/coverage: 2/);assert.match(elements['book-preflight-result'].innerHTML,/Step 1 3/);assert.match(elements['book-preflight-result'].innerHTML,/earlier source/);assert.match(elements['book-preflight-result'].innerHTML,/&lt;rejected&gt;/);assert(!elements['book-preflight-result'].innerHTML.includes('<rejected>'));await poll.options.onDone(data);assert(!elements['btn-book-preflight'].disabled);assert.strictEqual(posts.length,2);})().catch(e=>{console.error(e);process.exitCode=1;});
''')

    def test_manual_llm_requests_are_shown_while_the_book_test_runs(self):
        """#1920: the Script tab's manual-reply panel follows the running book test."""
        self.run_js(r'''
let finished=false;process.on('beforeExit',()=>assert(finished));(async()=>{await ctx.startBookPreflight();const running={...receipt,status:'running'};
await poll.options.onTick(running);assert.strictEqual(manual.length,1);assert.strictEqual(manual[0][1],'script');assert.strictEqual(manual[0][0].manual_request.id,'r1');
await poll.options.onTick({...running,job_id:'b'.repeat(32)});assert.strictEqual(manual.length,1,'another job does not drive the panel');
await poll.options.onDone(receipt);assert.strictEqual(manual.length,2);assert.deepStrictEqual(JSON.parse(JSON.stringify(manual[1])),[{running:false},'script']);
assert(!elements['btn-book-preflight'].disabled);finished=true;})().catch(e=>{console.error(e);process.exitCode=1;});
''')

    def test_decline_and_stale_poll_do_not_start_or_overwrite(self):
        self.run_js(r'''
(async()=>{ctx.confirmIfRemote=async()=>false;await ctx.startBookPreflight();assert.strictEqual(posts.length,0);assert(!elements['btn-book-preflight'].disabled);ctx.confirmIfRemote=async()=>true;await ctx.startBookPreflight();const before=elements['book-preflight-result'].innerHTML;const stale={...receipt,job_id:'b'.repeat(32)};await poll.options.onTick(stale);await poll.options.onDone(stale);assert.strictEqual(elements['book-preflight-result'].innerHTML,before);assert(elements['btn-book-preflight'].disabled);assert(!poll.options.doneCheck(stale));})().catch(e=>{console.error(e);process.exitCode=1;});
''')

    def test_batch_hides_idle_test_but_keeps_running_cancellation(self):
        self.run_js(r'''
let finished=false;process.on('beforeExit',()=>assert(finished));(async()=>{elements['script-batch-mode'].checked=true;ctx.renderBookPreflightVisibility();assert(elements['book-preflight-controls'].hidden);await ctx.startBookPreflight();assert.strictEqual(posts.length,0);elements['script-batch-mode'].checked=false;ctx.renderBookPreflightVisibility();assert(!elements['book-preflight-controls'].hidden);await ctx.startBookPreflight();elements['script-batch-mode'].checked=true;ctx.renderBookPreflightVisibility();assert(!elements['book-preflight-controls'].hidden);assert.strictEqual(elements['btn-book-preflight'].style.display,'none');assert.strictEqual(elements['btn-cancel-book-preflight'].style.display,'');await ctx.cancelBookPreflight();assert.strictEqual(posts.length,2);await poll.options.onTick(receipt);await poll.options.onDone(receipt);assert(elements['book-preflight-controls'].hidden);elements['script-batch-mode'].checked=false;ctx.confirmIfRemote=async()=>{elements['script-batch-mode'].checked=true;return true;};await ctx.startBookPreflight();assert.strictEqual(posts.length,2,'changing to batch during confirmation cannot start single-book test');finished=true;})().catch(e=>{console.error(e);process.exitCode=1;});
''')

    def test_unloaded_source_and_confirmation_switch_refuse_both_actions(self):
        self.run_js(r'''
const a=source.indexOf('async function buildCastList()');run(source.slice(a,source.indexOf('window.cancelCastList =',a)));
elements['btn-build-cast-list']={disabled:false};elements['btn-cancel-cast-list']={style:{}};ctx.pollScriptLogs=()=>{};
let finished=false;process.on('beforeExit',()=>assert(finished));
(async()=>{ctx.currentBookFilename='';for(const status of ['', 'text-info', 'text-danger']){elements['upload-status'].innerHTML=status;await ctx.startBookPreflight();await ctx.buildCastList();assert.strictEqual(posts.length,0);assert.strictEqual(toasts.at(-2),'Select or upload a book before running preflight.');assert.strictEqual(toasts.at(-1),'Select or upload a book before building its cast list.');}
elements['upload-status'].innerHTML='text-success';ctx.currentBookFilename='';await ctx.startBookPreflight();await ctx.buildCastList();assert.strictEqual(posts.length,0);
for(const name of ['startBookPreflight','buildCastList']){ctx.currentBookFilename='book-A.txt';ctx.confirmIfRemote=async()=>{ctx.currentBookFilename='book-B.txt';return true;};await ctx[name]();assert.strictEqual(posts.length,0);assert.match(toasts.at(-1),/loaded book changed/);}
ctx.currentBookFilename='book-A.txt';ctx.confirmIfRemote=async()=>false;await ctx.startBookPreflight();await ctx.buildCastList();assert.strictEqual(posts.length,0);assert(!elements['btn-book-preflight'].disabled);
ctx.confirmIfRemote=async()=>true;await ctx.buildCastList();assert.strictEqual(posts.length,1);assert.strictEqual(posts[0].url,'/api/cast_list/build');assert(elements['btn-build-cast-list'].disabled);finished=true;})().catch(e=>{console.error(e);process.exitCode=1;});
''')

    def test_sample_error_translates_llm_refusal_and_escapes_html(self):
        static = Path(__file__).parent.parent / 'static'
        code = r'''
const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert');
const staticDir=process.argv[1];
const corePath=process.argv[2];
const i18n=fs.readFileSync(path.join(staticDir,'js/app-i18n.js'),'utf8');
const core=fs.readFileSync(corePath,'utf8');
const slice=(src,a,b)=>{const i=src.indexOf(a),j=src.indexOf(b,i);assert(i>=0&&j>i,'missing '+a);return src.slice(i,j);};
const catalogs={};
for(const loc of ['en','es-419']){
  const raw=JSON.parse(fs.readFileSync(path.join(staticDir,`i18n/ui.${loc}.json`),'utf8'));
  const messages={};for(const [k,v] of Object.entries(raw)){if(k!=='_meta'){messages[k]=v;}}
  catalogs[loc]={meta:raw._meta||{},messages};
}
const xss='<img src=x onerror="alert(1)">';
for(const [locale,override,expectLoc] of [
  ['es-419',catalogs['es-419'],'es-419'],
  ['es-419',{meta:{},messages:{}},'en'],
  ['en',null,'en'],
]){
  const elements={};
  for(const id of ['book-preflight-result','btn-book-preflight','btn-cancel-book-preflight','script-batch-mode','book-preflight-controls','btn-gen-script-fresh']){
    elements[id]={style:{},innerHTML:'',hidden:false,checked:false};
  }
  const ctx={window:null,console,document:{getElementById:id=>elements[id],querySelectorAll:()=>[],documentElement:{setAttribute(){}}}};
  ctx.window=ctx;vm.createContext(ctx);vm.runInContext(i18n,ctx);
  if(override){vm.runInContext(`uiCatalogs.set('es-419', ${JSON.stringify(override)});`,ctx);}
  vm.runInContext(`uiLocale = ${JSON.stringify(locale)};`,ctx);
  vm.runInContext(slice(core,'function escapeHtml(','// Parse a numeric input'),ctx);
  vm.runInContext(slice(core,'function formatServerValues(','function getBracketRoleLabels('),ctx);
  vm.runInContext(slice(core,'function getTaskLogUpdate(','// --- Setup Tab ---'),ctx);
  vm.runInContext(slice(core,'let bookPreflightJob =','// End book-preflight controls.'),ctx);
  ctx.renderBookPreflight({
    status:'failed',
    source_filename:'book.txt',
    summary:{
      planned_calls:{1:1,2:1,3:1},
      samples:[
        {label:'first',chunk_index:0,status:'failed',failure_codes:{auth:1},
         error:`pass 1 (segment) failed on chunk 1/1: api_error, auth (error.llm.auth) (HTTP 401 Unauthorized) ${xss}`},
        {label:'middle',chunk_index:2,status:'failed',failure_codes:{reasoning_effort:1},
         error:'pass 1 (segment) failed on chunk 1/1: reasoning_effort (error.llm.effort_levels) (HTTP 400 Bad Request)'},
        {label:'dialogue',chunk_index:4,status:'failed',failure_codes:{api_error:1},
         error:`Loading book: my_novel_(error.llm.auth).epub ${xss}`},
      ],
    },
  });
  const html=elements['book-preflight-result'].innerHTML;
  const authMsg=catalogs[expectLoc].messages['error.llm.auth'];
  const effortMsg=catalogs[expectLoc].messages['error.llm.effort_unsupported'];
  assert(html.includes(authMsg),`${locale} missing auth translation`);
  assert(html.includes(effortMsg),`${locale} missing effort translation`);
  assert(!html.includes('auth (error.llm.auth)'),`${locale} leaked raw auth key`);
  assert(!html.includes('(error.llm.effort_levels)'),`${locale} leaked raw effort_levels key`);
  assert(html.includes('Loading book: my_novel_(error.llm.auth).epub'),`${locale} rewrote non-error filename`);
  assert(!html.includes(xss)&&!html.includes('<img'),`${locale} leaked unescaped HTML`);
  assert(html.includes('&lt;img src=x onerror=&quot;alert(1)&quot;&gt;'),`${locale} missing escaped HTML`);
}
'''
        result = subprocess.run(['node', '-e', code, str(static), str(build_frontend_js_dir(static) / 'app-core.js')], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
