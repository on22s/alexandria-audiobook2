"""Actual preset actions retain cache/text on failed or pending config writes."""
from pathlib import Path
import json
import subprocess
import unittest
from hypothesis import example, given, strategies as st
from tests import hypothesis_profile  # noqa: F401 - use the shared CI profile
from tests.frontend_source import build_frontend_js_dir

SOURCE=(build_frontend_js_dir() / 'app-core.js')
HARNESS=r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert'),source=fs.readFileSync(process.argv.at(-1),'utf8');
const elements={},toasts=[],posts=[];let persisted=null,mode='fail',release,arrive;const entered=new Promise(resolve=>arrive=resolve);
const element=id=>elements[id]??={value:'',checked:false,style:{},attributes:{},setAttribute(name,value){this.attributes[name]=String(value);},getAttribute(name){return this.attributes[name]??null;},removeAttribute(name){delete this.attributes[name];},replaceChildren(){},appendChild(){},classList:{},addEventListener(){}};
const context={window:{prompt:(_question,defaultValue)=>_question==='Preset name:'?'new':'description',confirm:()=>true},document:{getElementById:element,createElement:()=>({appendChild(){},childElementCount:1})},renderActiveLlmModeBadge(){},renderConfigWarnings(){},showToast:(...args)=>toasts.push(args),showConfirm:async()=>true,showPresetEditor:async()=>({name:'new',description:'description'}),console,
 API:{post:async(url,payload)=>{posts.push(JSON.parse(JSON.stringify(payload)));if(mode==='fail'){throw Error('HTTP 500 fixture');}if(mode==='hold'){arrive();await new Promise(resolve=>release=resolve);}persisted=JSON.parse(JSON.stringify(payload));},get:async()=>persisted}};
context.window={...context.window};vm.createContext(context),context.t=context.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),context.formatUiSafetyText=context.formatUiSafetyText||((key,english,values=Object())=>context.t(key,english,values)),context.tSafety=context.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',context.t(key,english,values)],['secondary',null]]));const run=code=>vm.runInContext(code,context);
run(fs.readFileSync(require('path').join(require('path').dirname(process.argv.at(-1)),'app-i18n.js'),'utf8'));
run(source.slice(source.indexOf('function showActionError('),source.indexOf('function showConfirm(')));
run(source.slice(source.indexOf('let promptPresets ='),source.indexOf('window.previewAttributionPrompt =')));
run(source.slice(source.indexOf('function renderReviewLabelsOnlyPointer('),source.indexOf('// The whole payload in one place')));
run(source.slice(source.indexOf('function getNumFieldValue('),source.indexOf('// --- Desktop notifications ---')));
run(source.slice(source.indexOf('function buildConfigPayload('),source.indexOf("document.getElementById('config-form').addEventListener")));
run(source.slice(source.indexOf('function getOnThisGpuInput('),source.indexOf('// Reflects the last-SAVED')));
context.llmProfiles={local:{base_url:'http://localhost:1/v1',api_key:'local',model_name:'fixture'},remote:null};context.currentLlmMode='local';context.legacyChunkSize=3000;
element('llm-url').value=context.llmProfiles.local.base_url;element('llm-model').value=context.llmProfiles.local.model_name;element('llm-key').value=context.llmProfiles.local.api_key;
function seed(){
 run("promptPresets=[{name:'michel2_full',builtin:true,system_prompt:'builtin S',user_prompt:'builtin U'},{name:'mine',system_prompt:'mine S',user_prompt:'mine U'}];renderPromptPresets(promptPresets,'mine');");
 for(const pass of ['pass1','pass3']){run(`passPromptDefaults.${pass}={system_prompt:'default S',user_prompt:'default U'};renderPassPromptPresets('${pass}',[{name:'mine',system_prompt:'mine S',user_prompt:'mine U'}],'mine');`);}
 run("passPromptDefaults.review={system_prompt:'default S',user_prompt:'default {context} {batch}'};renderPassPromptPresets('review',[{name:'mine',system_prompt:'mine S',user_prompt:'mine {context} {batch}'}],'mine');");
}
function snapshot(){return run('JSON.stringify({promptPresets,activePromptPreset,passPromptPresets,activePassPromptPreset})');}
(async()=>{
'''


class PromptPresetTransactionTests(unittest.TestCase):
    @given(st.text(alphabet="abé \t\r\n", max_size=40))
    @example("Line 1\r\nLine 2")
    @example("Line 1\rLine 2")
    @example("\r\nA\rB\nC\r\r\n")
    def test_switch_and_config_save_keep_unchanged_prompt_line_endings(self, text):
        self.run_case("const text = " + json.dumps(text) + ";\n" + r"""
let completed = false;
process.on('beforeExit', () => assert(completed, 'all preset switches must finish'));
mode = 'success';
for (const pass of ['attribution', ...run('Object.keys(passPromptDefaults)')]) {
    const attribution = pass === 'attribution';
    const select = element(attribution ? 'prompt-preset-select' : pass + '-prompt-preset-select');
    const fields = attribution ? ['system-prompt', 'user-prompt', 'prompt-example']
        : Object.values(context.passPromptFields(pass));
    for (const id of fields) {
        let raw = '';
        Object.defineProperty(element(id), 'value', {
            get() { return raw.replaceAll('\r\n', '\n').replaceAll('\r', '\n'); },
            set(value) { raw = value; }
        });
    }
    const preset = {name: 'mine', description: 'keep'};
    if (pass === 'cast') {
        Object.assign(preset, {whole_book_prompt: 'Whole ' + text, incremental_prompt: 'Part ' + text});
    } else {
        Object.assign(preset, {system_prompt: 'System ' + text, user_prompt: 'User ' + text});
    }
    if (attribution) {
        Object.assign(preset, {variant: 'michel2_shot', example: 'Example ' + text});
        context.renderPromptPresets([{name: 'other', builtin: true}, {...preset}], 'mine');
    } else {
        context.renderPassPromptPresets(pass, [{...preset}], 'mine');
    }
    const before = snapshot();
    const save = async () => {
        await context.saveConfigPayload(context.buildConfigPayload(2));
        assert.strictEqual(persisted.prompts[pass + '_preset'], 'mine');
        return attribution ? persisted.prompt_presets : persisted.prompts[pass + '_prompt_presets'];
    };
    let asked = 0;
    context.showConfirm = async () => { asked++; return false; };
    const target = attribution ? '0' : '-1';
    const field = element(fields.at(-1));
    const shown = field.value;
    const key = attribution ? 'example' : pass === 'cast' ? 'incremental_prompt' : 'user_prompt';
    assert.deepStrictEqual(await save(), [preset], pass);
    for (const suffix of [' ', '\n', 'edited']) {
        field.value = shown + suffix;
        select.value = target;
        await select.onchange();
        assert.strictEqual(asked, 1, pass);
        assert.strictEqual(select.value, attribution ? '1' : '0');
        assert.strictEqual(field.value, shown + suffix);
        assert.deepStrictEqual(await save(), [{...preset, [key]: shown + suffix}], pass);
        asked = 0;
    }
    field.value = shown;
    assert.deepStrictEqual(await save(), [preset], pass);
    assert.strictEqual(snapshot(), before);
    select.value = target;
    await select.onchange();
    assert.strictEqual(asked, 0, pass);
    assert.strictEqual(select.value, target);
    // An explicit overwrite must keep the same unedited fields as Save Configuration.
    select.value = attribution ? '1' : '0';
    await select.onchange();
    context.showPresetEditor = async () => ({name: ' mine ', description: 'revised'});
    for (const suffix of ['', ' edited']) {
        field.value = shown + suffix;
        if (attribution) { await context.window.savePromptPreset(); }
        else { await context.window.savePassPromptPreset(pass); }
        const changes = suffix ? {[key]: shown + suffix} : {};
        const saved = attribution ? persisted.prompt_presets : persisted.prompts[pass + '_prompt_presets'];
        assert.deepStrictEqual(saved, [{...preset, ...changes, description: 'revised',
            ...(attribution ? {builtin: false} : {})}], pass);
    }
}
completed = true;
""")

    def test_line_endings_alone_do_not_create_edited_defaults(self):
        self.run_case(r"""
const builtin = {name:'michel2_full', builtin:true, system_prompt:'A\r\nB', user_prompt:'C\rD'};
context.renderPromptPresets([builtin], builtin.name);
element('system-prompt').value = 'A\nB';
element('user-prompt').value = 'C\nD';
run("passPromptDefaults.review = {system_prompt:'A\\rB',user_prompt:'C\\r\\nD'}");
context.renderPassPromptPresets('review', [], 'default');
element('review-system-prompt').value = 'A\nB';
element('review-user-prompt').value = 'C\nD';
const clean = context.buildConfigPayload(2);
assert.strictEqual(clean.prompts.attribution_preset, builtin.name);
assert.strictEqual(clean.prompt_presets.length, 0);
assert.strictEqual(clean.prompts.review_preset, 'default');
assert.strictEqual(clean.prompts.review_prompt_presets.length, 0);
element('system-prompt').value = 'AB';
element('review-system-prompt').value = 'A\n\nB';
const edited = context.buildConfigPayload(2);
assert.strictEqual(edited.prompts.attribution_preset, 'michel2_full (edited)');
assert.strictEqual(edited.prompt_presets[0].system_prompt, 'AB');
assert.strictEqual(edited.prompt_presets[0].user_prompt, 'C\nD');
assert.strictEqual(edited.prompts.review_preset, 'default (edited)');
assert.strictEqual(edited.prompts.review_prompt_presets[0].system_prompt, 'A\n\nB');
assert.strictEqual(edited.prompts.review_prompt_presets[0].user_prompt, 'C\nD');
""")

    def test_pass_default_name_is_reserved_and_existing_collision_is_preserved(self):
        self.run_case(r'''
mode='success';for(const pass of ['pass1','pass3','review']){
 seed();const old=[{name:'default',description:'legacy',system_prompt:'legacy S',user_prompt:'legacy U'},{name:'default (user)',system_prompt:'other S',user_prompt:'other U'}];
 context.old=old;run(`renderPassPromptPresets('${pass}',old,'default')`);
 assert.strictEqual(element(pass+'-system-prompt').value,'legacy S');
 const selected=run(`activePassPromptPreset.${pass}`);assert.notStrictEqual(selected,'default');assert.notStrictEqual(selected,'default (user)');
 run(`applyPassPromptPreset('${pass}',-1)`);const payload=context.getPassPromptPresetPayload(pass);
 assert.strictEqual(payload.active,'default');assert.strictEqual(payload.own.find(p=>p.name===selected).system_prompt,'legacy S');assert.strictEqual(payload.own.find(p=>p.name===selected).user_prompt,'legacy U');assert.strictEqual(payload.own.find(p=>p.name===selected).description,'legacy');assert.strictEqual(payload.own.find(p=>p.name==='default (user)').system_prompt,'other S');assert.strictEqual(old[0].name,'default');
 run(`renderPassPromptPresets('${pass}',${JSON.stringify(payload.own)},'default')`);assert.strictEqual(element(pass+'-system-prompt').value,'default S');
 run(`renderPassPromptPresets('${pass}',${JSON.stringify(payload.own)},${JSON.stringify(selected)})`);assert.strictEqual(element(pass+'-system-prompt').value,'legacy S');
 element(pass+'-system-prompt').value='unsaved';const count=posts.length,before=snapshot(),errors=toasts.length;
 context.showPresetEditor=async options=>{assert(options.validateName(' default ').includes('reserved'));assert.strictEqual(options.validateName('Default'),'');return {name:' default ',description:'new'};};
 await context.window.savePassPromptPreset(pass);assert.strictEqual(posts.length,count);assert.strictEqual(snapshot(),before);assert.strictEqual(element(pass+'-system-prompt').value,'unsaved');assert.strictEqual(toasts.length,errors+1);
 context.showPresetEditor=async()=>({name:'ordinary',description:'new'});await context.window.savePassPromptPreset(pass);assert.strictEqual(posts.length,count+1);assert.strictEqual(posts.at(-1).prompts[pass+'_prompt_presets'].find(p=>p.name==='ordinary').system_prompt,'unsaved');
}
''')

    def test_preview_only_publishes_current_request_and_editor(self):
        self.run_case(r'''
run(source.slice(source.indexOf('window.previewAttributionPrompt ='),source.indexOf('function renderConfigWarnings(config)')));
const pending=[];context.API.post=(path,body)=>new Promise((resolve,reject)=>pending.push({path,body,resolve,reject}));
const reply=label=>({system_prompt:label,user_message:label+' user',note:label+' note'});
seed();element('system-prompt').value='first';const first=context.window.previewAttributionPrompt();
element('system-prompt').value='second';const second=context.window.previewAttributionPrompt();
assert.strictEqual(pending[0].body.system_prompt,'first');assert.strictEqual(pending[1].body.system_prompt,'second');
pending[1].resolve(reply('newer'));await second;pending[0].resolve(reply('older'));await first;
assert.strictEqual(element('prompt-preview-system').textContent,'newer');
for(const change of ['editor','selection','variant','context','aliases','new-request']){
 for(const failure of [false,true]){
  seed();element('tp-attribute-context-chars').value='100';const errors=toasts.length;
  const preview=context.window.previewAttributionPrompt();const request=pending.at(-1);
  if(change==='editor'){element('user-prompt').value='edited';}
  if(change==='selection'){run('applyPromptPreset(0)');}
  if(change==='variant'){run("promptPresets[1].variant='changed'");}
  if(change==='context'){element('tp-attribute-context-chars').value='invalid';}
  if(change==='aliases'){element('cast-list-incremental').checked=!request.body.cast_aliases;}
  let next;
  if(change==='new-request'){next=context.window.previewAttributionPrompt();}
  if(failure){request.reject(Error('stale failure'));}else{request.resolve(reply('stale'));}
  await preview;assert.strictEqual(element('prompt-preview-system').textContent,'newer');assert.strictEqual(toasts.length,errors);
  if(next){pending.at(-1).resolve(reply('newer'));await next;}
 }
}
seed();const errors=toasts.length;const failed=context.window.previewAttributionPrompt();pending.at(-1).reject(Error('current failure'));await failed;assert.strictEqual(toasts.length,errors+1);assert(toasts.at(-1)[0].includes('current failure'));
const good=context.window.previewAttributionPrompt();pending.at(-1).resolve(reply('current'));await good;assert.strictEqual(element('prompt-preview-system').textContent,'current');assert.strictEqual(element('prompt-preview-user').textContent,'current user');assert.strictEqual(element('prompt-preview-note').textContent,'current note');assert.strictEqual(element('prompt-preview-panel').hidden,false);
''')

    def test_user_switch_preserves_edits_until_unchanged_approval(self):
        self.run_case(r"""
let completed=false;process.on('beforeExit',()=>assert(completed,'switch assertions must finish'));
for(const pass of ['attribution','pass1','pass3','review']){
 for(const outcome of ['cancel','approve','editor','cache','defaults','error']){
  if(pass==='attribution'&&outcome==='defaults'){continue;}
  seed();const attribution=pass==='attribution',select=element(attribution?'prompt-preset-select':pass+'-prompt-preset-select'),field=element(attribution?'system-prompt':pass+'-system-prompt');
  const oldValue=select.value,target=attribution?'0':'-1';field.value='Unsaved — 日本語';
  let resolve,reject,decisions=0;context.showConfirm=()=>{decisions++;return new Promise((yes,no)=>{resolve=yes;reject=no;});};
  select.value=target;const switching=select.onchange();assert.strictEqual(field.value,'Unsaved — 日本語');assert.strictEqual(select.value,oldValue);assert.strictEqual(decisions,1);
  select.value=target;await select.onchange();assert.strictEqual(decisions,1,'duplicate cannot queue another decision');assert.strictEqual(select.value,oldValue);
  if(outcome==='editor'){field.value='Later edit';}
  if(outcome==='cache'){run(attribution?'promptPresets.push({name:"new"})':`passPromptPresets.${pass}.push({name:'new'})`);}
  if(outcome==='defaults'){run(`passPromptDefaults.${pass==='attribution'?'pass1':pass}.system_prompt='Changed default'`);}
  if(outcome==='error'){reject(Error('confirmation failed'));}else{resolve(outcome!=='cancel');}
  await switching;
  assert.strictEqual(field.value,outcome==='approve'?(attribution?'builtin S':'default S'):outcome==='editor'?'Later edit':'Unsaved — 日本語');
  assert.strictEqual(select.value,outcome==='approve'?target:oldValue);
 }
 seed();let decisions=0;context.showConfirm=async()=>{decisions++;return true;};const select=element(pass==='attribution'?'prompt-preset-select':pass+'-prompt-preset-select');select.value=pass==='attribution'?'0':'-1';await select.onchange();assert.strictEqual(decisions,0,'clean changes need no discard decision');
}
seed();element('system-prompt').value='Kept during save';run('configSavePending=true;');element('prompt-preset-select').value='0';await element('prompt-preset-select').onchange();assert.strictEqual(element('system-prompt').value,'Kept during save');assert.strictEqual(element('prompt-preset-select').value,'1');run('configSavePending=false;');
seed();element('system-prompt').value='Edited builtin';run("renderPromptPresets(promptPresets,'michel2_full');");element('system-prompt').value='Edited builtin';const payload=context.promptPresetPayload();assert.strictEqual(payload.active,'michel2_full (edited)');assert.strictEqual(payload.own.find(p=>p.name===payload.active).system_prompt,'Edited builtin');
assert.strictEqual(posts.length,0);completed=true;
""")

    def test_save_dialog_cancel_or_changed_prompt_cannot_write(self):
        self.run_case(r'''
mode='success';for(const pass of ['attribution','pass1','pass3','review']){for(const change of ['cancel','editor','selection','cache']){
seed();let answer,options;context.showPresetEditor=value=>{options=value;return new Promise(resolve=>answer=resolve);};const count=posts.length;const save=pass==='attribution'?context.window.savePromptPreset():context.window.savePassPromptPreset(pass);assert(options.title.includes(pass==='attribution'?'attribution':pass==='pass1'?'Step 1':pass==='review'?'review':'Step 3'));assert.strictEqual(options.name,'mine');
if(change==='editor'){element(pass==='attribution'?'system-prompt':pass+'-system-prompt').value='later edit';}else if(change==='selection'){if(pass==='attribution'){element('prompt-preset-select').value='0';run('applyPromptPreset(0)');}else{run(`applyPassPromptPreset('${pass}',-1)`);}}else if(change==='cache'){run(pass==='attribution'?'promptPresets.push({name:"added"})':`passPromptPresets.${pass}.push({name:'added'})`);}
const after=snapshot();answer(change==='cancel'?null:{name:'new',description:'description'});await save;assert.strictEqual(posts.length,count);assert.strictEqual(snapshot(),after);if(change==='editor'){assert.strictEqual(element(pass==='attribution'?'system-prompt':pass+'-system-prompt').value,'later edit');}
}}
seed();context.showPresetEditor=async options=>{assert(options.validateName('michel2_full').includes('built-in'));assert.strictEqual(options.validateName('mine'),'');return null;};await context.window.savePromptPreset();
''')

    def test_delete_confirmation_cancellation_and_stale_editor_do_not_write(self):
        self.run_case(r'''
mode='success';for(const pass of ['attribution','pass1','pass3','review']){for(const change of ['cancel','editor','selection','cache']){
seed();let answer;const messages=[];context.showConfirm=message=>{messages.push(message);return new Promise(resolve=>answer=resolve);};const remove=()=>pass==='attribution'?context.window.deletePromptPreset():context.window.deletePassPromptPreset(pass);const count=posts.length;const pending=remove();await remove();assert.strictEqual(messages.length,1);assert(messages[0].includes('mine'));assert(messages[0].includes(pass==='attribution'?'michel2_full':'checked-in default'));
if(change==='editor'){element(pass==='attribution'?'system-prompt':pass+'-system-prompt').value='later edit';}else if(change==='selection'){if(pass==='attribution'){element('prompt-preset-select').value='0';run('applyPromptPreset(0)');}else{run(`applyPassPromptPreset('${pass}',-1)`);}}else if(change==='cache'){run(pass==='attribution'?'promptPresets.push({name:"added"})':`passPromptPresets.${pass}.push({name:'added'})`);}
const after=snapshot();answer(change!=='cancel');await pending;assert.strictEqual(posts.length,count);assert.strictEqual(snapshot(),after);if(change==='editor'){assert.strictEqual(element(pass==='attribution'?'system-prompt':pass+'-system-prompt').value,'later edit');}
}}
context.showConfirm=async()=>true;seed();await context.window.deletePassPromptPreset('pass3');assert.strictEqual(run('activePassPromptPreset.pass3'),'default');seed();await context.window.deletePromptPreset();assert.strictEqual(run('activePromptPreset'),'michel2_full');
''')

    def run_case(self,code):
        result=subprocess.run(['node','-',str(SOURCE)], input=HARNESS+code+"\n})().catch(error=>{console.error(error);process.exitCode=1;});",capture_output=True,text=True,timeout=10)
        self.assertEqual(0,result.returncode,result.stderr)
        return json.loads(result.stdout) if result.stdout else None

    def test_all_saves_and_deletes_retain_cache_and_editor_text_on_failure(self):
        self.run_case(r'''
for(const [action,pass] of [['save','attribution'],['delete','attribution'],['save','pass1'],['delete','pass1'],['save','pass3'],['delete','pass3'],['save','review'],['delete','review']]){
 seed();const id=pass==='attribution'?'system-prompt':pass+'-system-prompt';element(id).value='unsaved editor text';const before=snapshot(),errors=toasts.length;
 if(pass==='attribution'){await context.window[action==='save'?'savePromptPreset':'deletePromptPreset']();}else{await context.window[action==='save'?'savePassPromptPreset':'deletePassPromptPreset'](pass);}
 assert.strictEqual(snapshot(),before,action+' '+pass+' cannot publish rejected cache mutation');assert.strictEqual(element(id).value,'unsaved editor text');assert.strictEqual(toasts.length,errors+1);assert.strictEqual(toasts.at(-1)[1],'error');assert.strictEqual(persisted,null);
 const next=context.buildConfigPayload(2);assert(!next.prompt_presets.some(p=>p.name==='new'));assert(!next.prompts.pass1_prompt_presets.some(p=>p.name==='new'));assert(!next.prompts.pass3_prompt_presets.some(p=>p.name==='new'));assert(!next.prompts.review_prompt_presets.some(p=>p.name==='new'));
}
''')

    def test_ack_commits_cache_pending_edits_survive_and_concurrent_writes_are_rejected(self):
        self.run_case(r'''
seed();mode='hold';element('pass1-system-prompt').value='submitted';const before=snapshot();const saving=context.window.savePassPromptPreset('pass1');await entered;assert.strictEqual(snapshot(),before);element('pass1-system-prompt').value='typed while waiting';
await context.window.deletePassPromptPreset('pass3');await assert.rejects(context.saveConfigPayload(context.buildConfigPayload(2)),/Wait/);assert.strictEqual(posts.length,1);assert.strictEqual(snapshot(),before);
release();await saving;assert.strictEqual(run('activePassPromptPreset.pass1'),'new');assert.strictEqual(run('passPromptPresets.pass1.find(p=>p.name==="new").system_prompt'),'submitted');assert.strictEqual(element('pass1-system-prompt').value,'typed while waiting');assert.strictEqual(persisted.prompts.pass1_preset,'new');assert.strictEqual(run('configSavePending'),false);
mode='success';await context.window.deletePassPromptPreset('pass1');assert.strictEqual(run('activePassPromptPreset.pass1'),'default');assert(!run('passPromptPresets.pass1.some(p=>p.name==="new")'));assert.strictEqual(persisted.prompts.pass1_preset,'default');
// A pending ordinary config refresh owns the same writer until its acknowledgement work ends.
let done,ready;const reached=new Promise(resolve=>ready=resolve);const ordinary=context.saveConfigPayload(context.buildConfigPayload(2),async()=>{ready();await new Promise(resolve=>done=resolve);});await reached;const count=posts.length;await context.window.savePromptPreset();assert.strictEqual(posts.length,count);done();await ordinary;assert.strictEqual(run('configSavePending'),false);
''')

    def test_save_controls_status_and_duplicate_submit_follow_shared_lock(self):
        self.run_case(r'''
seed();const save=element('config-save-button');save.innerHTML='<i></i>Save Configuration';save.disabled=false;
const top=element('config-save-button-top');top.innerHTML='Top Save Configuration';top.disabled=false;const preset={disabled:false},builtinDelete={disabled:true};element('config-form').querySelectorAll=selector=>{assert.strictEqual(selector,'[data-config-save-action]');return [save,top,preset,builtinDelete];};
let submit; element('config-form').addEventListener=(name,handler)=>{assert.strictEqual(name,'submit');submit=handler;};const a=source.indexOf("document.getElementById('config-form').addEventListener");run(source.slice(a,source.indexOf('// --- Script Tab ---',a)));
context.syncCurrentLlmProfile=()=>{throw Error('duplicate submit must stop before validation');};
mode='hold';let finish,arrived;const refresh=new Promise(resolve=>arrived=resolve);const saving=context.saveConfigPayload(context.buildConfigPayload(2),async()=>{arrived();await new Promise(resolve=>finish=resolve);});await entered;
assert(save.disabled&&top.disabled&&preset.disabled&&builtinDelete.disabled);assert.strictEqual(top.innerHTML,'Saving…');assert.strictEqual(save.innerHTML,'Saving…');assert.strictEqual(element('config-save-status').textContent,'Saving configuration…');
const count=toasts.length;await submit({preventDefault(){}});assert.strictEqual(posts.length,1);assert.strictEqual(toasts.length,count,'second submit is harmless');
release();await refresh;assert(save.disabled,'post-save refresh still owns controls');finish();await saving;
assert(!save.disabled&&!top.disabled&&!preset.disabled);assert.strictEqual(top.innerHTML,'Top Save Configuration');assert(builtinDelete.disabled,'pre-existing disabled action restored');assert.strictEqual(save.innerHTML,'<i></i>Save Configuration');assert.strictEqual(element('config-save-status').textContent,'Configuration saved.');
mode='fail';await assert.rejects(context.saveConfigPayload(context.buildConfigPayload(2)),/HTTP 500/);assert(!save.disabled&&!top.disabled&&!preset.disabled);assert.strictEqual(top.innerHTML,'Top Save Configuration');assert(builtinDelete.disabled);assert.strictEqual(save.innerHTML,'<i></i>Save Configuration');assert.strictEqual(run('configSavePending'),false);assert(element('config-save-status').textContent.includes('Review the error and current saved settings before trying again'));
''')

    def test_actual_node_api_over_http_preserves_state_on_native_write_failure_then_commits(self):
        from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
        import threading,tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import system
        import julie_config_secrets
        import julie_config_validation
        import julie_gpu_stats
        from tests.refactor_patch_helpers import patch_family
        from attribution_prompt_variants import builtin_presets
        app=FastAPI();app.include_router(system.router)
        with tempfile.TemporaryDirectory() as root,patch_family((system, julie_config_secrets, julie_config_validation, julie_gpu_stats), 'CONFIG_PATH',str(Path(root,'config.json'))),patch.object(system,'project_manager',SimpleNamespace(reset_engine=lambda:None,engine=None)),TestClient(app,raise_server_exceptions=False) as client:
            path=Path(root,'config.json');path.write_text('{}');original_bytes=path.read_bytes();requests=[];statuses=[];reads=[]
            class Handler(BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"
                def log_message(self,*args):pass
                def handle_one_request(self):
                    # Node may reset idle pooled sockets when its process exits.
                    # A reset during headers, body, or response handling still fails.
                    self.raw_requestline = None
                    try:super().handle_one_request()
                    except ConnectionResetError:
                        if self.raw_requestline is not None:raise
                        self.close_connection = True
                def do_GET(self):
                    response = client.get(self.path)
                    reads.append((self.path, response.status_code))
                    self.send_response(response.status_code)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(response.content)))
                    self.end_headers()
                    self.wfile.write(response.content)

                def do_POST(self):
                    body=self.rfile.read(int(self.headers['Content-Length']));requests.append(json.loads(body))
                    if len(requests)==1:
                        with patch.object(julie_config_validation,'atomic_json_write',side_effect=OSError('fixture disk write failure')) as write:
                            response=client.post(self.path,content=body,headers={'Content-Type':'application/json'});write.assert_called_once()
                        assert path.read_bytes()==original_bytes
                    else:response=client.post(self.path,content=body,headers={'Content-Type':'application/json'})
                    # Match the application HTTP/1.1 transport so Node can reuse the response socket.
                    statuses.append(response.status_code);self.send_response(response.status_code)
                    self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(response.content)));self.end_headers();self.wfile.write(response.content)
            server=ThreadingHTTPServer(('127.0.0.1',0),Handler);worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
            code="const builtins="+json.dumps(builtin_presets())+";const base="+json.dumps('http://127.0.0.1:'+str(server.server_port))+r''';
seed();run('renderPromptPresets('+JSON.stringify(builtins)+',"michel2_full");');for(const [id,value] of Object.entries({'tts-mode':'local','tts-device':'auto','tts-language':'English'})){element(id).value=value;}
context.fetch=async(url,request)=>{try{return await fetch(base+url,request);}catch(error){console.error('HTTP fixture fetch cause:',error.cause);throw error;}};run(source.slice(source.indexOf('const API = {'),source.indexOf('// --- Setup Tab ---')));
element('pass3-system-prompt').value='HTTP-persisted instruction';const before=snapshot();await context.window.savePassPromptPreset('pass3');assert.strictEqual(snapshot(),before);assert.strictEqual(element('pass3-system-prompt').value,'HTTP-persisted instruction');assert.strictEqual(toasts.at(-1)[1],'error');
await context.window.savePassPromptPreset('pass3');assert.strictEqual(run('activePassPromptPreset.pass3'),'new',JSON.stringify(toasts));assert.strictEqual(run('passPromptPresets.pass3.find(p=>p.name==="new").system_prompt'),'HTTP-persisted instruction');assert.strictEqual(toasts.at(-1)[1],'success');
'''
            try:self.run_case(code)
            finally:server.shutdown();server.server_close();worker.join(timeout=2)
            self.assertEqual([('/api/config', 200)], reads)
            self.assertFalse(worker.is_alive());self.assertEqual(2,len(requests));self.assertEqual([500,200],statuses);saved=json.loads(path.read_text());self.assertEqual('new',saved['prompts']['pass3_preset']);self.assertEqual('HTTP-persisted instruction',next(p for p in saved['prompts']['pass3_prompt_presets'] if p['name']=='new')['system_prompt'])

    def test_successful_attribution_save_and_delete_publish_exact_payload_and_selection(self):
        payload=self.run_case(r'''
seed();mode='success';element('system-prompt').value='new S';element('user-prompt').value='new U';await context.window.savePromptPreset();assert.strictEqual(run('activePromptPreset'),'new');assert.strictEqual(persisted.prompts.attribution_preset,'new');assert.strictEqual(persisted.prompt_presets.find(p=>p.name==='new').system_prompt,'new S');assert(!persisted.prompt_presets.some(p=>p.builtin));
await context.window.deletePromptPreset();assert.strictEqual(run('activePromptPreset'),'michel2_full');assert(!run('promptPresets.some(p=>p.name==="new")'));assert.strictEqual(persisted.prompts.attribution_preset,'michel2_full');assert(!persisted.prompt_presets.some(p=>p.name==='new'));const shown=run("promptPresets.find(p=>p.name==='michel2_full')");assert.strictEqual(persisted.prompts.user_prompt,shown.user_prompt||'');assert.strictEqual(persisted.prompts.system_prompt,shown.system_prompt||'');console.log(JSON.stringify(persisted));
''')
        self.assertEqual('michel2_full',payload['prompts']['attribution_preset'])

    def test_preset_save_uses_edited_active_profile_and_preserves_inactive_profile(self):
        self.run_case(r"""
for(const active of ['local','remote']){
 seed();mode='success';context.currentLlmMode=active;context.llmProfiles={local:{base_url:'local-cache',model_name:'local-cache'},remote:{base_url:'remote-cache',model_name:'remote-cache'}};
 const inactive=active==='local'?'remote':'local',before=JSON.stringify(context.llmProfiles[inactive]);
 element('llm-url').value='http://edited-provider/v1';element('llm-model').value='edited-model';element('llm-key').value='edited-fixture-key';
 await context.window.savePromptPreset();const payload=posts.at(-1);assert.strictEqual(payload.llm.base_url,'http://edited-provider/v1');assert.strictEqual(payload.llm.model_name,'edited-model');assert.strictEqual(payload.llm.api_key,'edited-fixture-key');assert.strictEqual(payload['llm_'+active].base_url,'http://edited-provider/v1');assert.strictEqual(JSON.stringify(payload['llm_'+inactive]),before);
}
seed();const count=posts.length;const before=snapshot();element('llm-api-retry-limit').value='invalid';await context.window.savePassPromptPreset('pass1');assert.strictEqual(posts.length,count);assert.strictEqual(snapshot(),before);assert.strictEqual(toasts.at(-1)[1],'error');
""")
