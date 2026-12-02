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
                    patch.object(script, 'build_generate_script_command', return_value=['stand-in']) as build, \
                    patch.object(script, 'run_process', side_effect=lambda *args: calls.append(args)):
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
        source = Path(__file__).resolve().parent.parent / 'static/js/app-core.js'
        result = subprocess.run(['node', '-e', code, str(source)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_native_recovery_renderer_leads_with_choices_and_retains_diagnostics(self):
        code = r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const core=fs.readFileSync(process.argv[1],'utf8'),panel={style:{},innerHTML:''};
const ctx={window:{},document:{getElementById:()=>panel},isScriptRetryBusy:()=>false};vm.createContext(ctx),ctx.t=ctx.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),ctx.formatUiSafetyText=ctx.formatUiSafetyText||((key,english,values=Object())=>ctx.t(key,english,values)),ctx.tSafety=ctx.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',ctx.t(key,english,values)],['secondary',null]]));
vm.runInContext(core.slice(core.indexOf('function escapeHtml('),core.indexOf('// Parse a numeric input')),ctx);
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
        source = Path(__file__).resolve().parent.parent / 'static/js/app-core.js'
        result = subprocess.run(['node', '-e', code, str(source)], capture_output=True, text=True)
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
        source = Path(__file__).parent.parent / 'static/js/app-core.js'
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
        source = Path(__file__).parent.parent / 'static/js/app-core.js'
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
