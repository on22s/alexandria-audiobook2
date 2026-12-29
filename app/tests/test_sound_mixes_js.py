"""Mixed-audio UI binds exact candidate identities and explicit user decisions."""
import json
from pathlib import Path
import subprocess
import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
from tests.test_ui_help_js import DOM_FIXTURE
VALIDATION_SOURCE = Path(__file__).resolve().parents[1]/'static/js/app-publication-validation.js'
VALIDATION_LOADER = "vm.runInContext(fs.readFileSync(process.argv[2],'utf8'),context);vm.runInContext(fs.readFileSync(process.argv[3],'utf8'),context);\n"
SOURCE = Path(__file__).resolve().parent.parent/'static/js/app-sound-mixes.js'
SETUP = r'''
context.window=context;context.confirm=()=>true;
context.Uint8Array=Uint8Array;context.TextDecoder=TextDecoder;
Object.defineProperty(Element.prototype,'type',{get(){return this.attrs.type||'text';},set(value){this.attrs.type=value;}});
Object.defineProperty(Element.prototype,'disabled',{get(){return this.hasAttribute('disabled');},set(value){if(value){this.setAttribute('disabled','');}else{this.removeAttribute('disabled');}}});
Element.prototype.replaceChildren=function(...nodes){for(const child of [...this.children])child.remove();this.textContent='';for(const node of nodes)this.appendChild(node);};
Element.prototype.append=function(...nodes){for(const node of nodes)this.appendChild(node);};
Element.prototype.pause=function(){};Element.prototype.load=function(){};Element.prototype.play=function(){return Promise.resolve();};
for(const id of ['sound-mixes-content','sound-mixes-status','sound-mixes-refresh'])body.appendChild(new Element('div',{id}));
const profiles=()=>Object.fromEntries(['mp3','wav','m4b'].map(name=>[name,{available:true,revision:'d'.repeat(64),summary:name+' approved profile'}]));
const requests=[];context.fetch=(url,options={})=>new Promise((resolve,reject)=>{
 const request={url,options,reject,respond:resolve,cancelled:false};
 request.resolve=(value,status=200,wire={})=>{
  const bytes=wire.bytes||new TextEncoder().encode(JSON.stringify(value));
  const chunks=wire.chunks||[bytes];let index=0;
  resolve({status,ok:status>=200&&status<300,json:async()=>value,
   headers:{get:name=>name==='Content-Length'?(wire.length===undefined?String(bytes.length):wire.length):null},
   body:{cancel:async()=>{request.cancelled=true;},getReader:()=>({
    read:async()=>index<chunks.length?{done:false,value:chunks[index++]}:{done:true},
    cancel:async()=>{request.cancelled=true;},releaseLock:()=>{}})}});
 };requests.push(request);
});
const failure=require(process.argv[4])(context,fs.readFileSync(process.argv[5],'utf8'));
const row=()=>({stage:'render-fixture',bytes:96000,recovery_revision:'a'.repeat(64),status:'metadata_ready',approval_status:'absent',media_verified:false,candidate_revision:'b'.repeat(64),context_revision:'c'.repeat(64),book_id:'<img onerror=bad()>',frames:4800,frame_rate:24000});
const sourcePage=(text,offset=0,total=Array.from(text).length)=>({schema:1,status:'differences',snapshot:'f'.repeat(64),candidate_revision:'b'.repeat(64),approval_revision:'e'.repeat(64),page:text,offset,total,page_size:8192,next_offset:offset+Array.from(text).length<total?offset+Array.from(text).length:null});
const tick=()=>new Promise(resolve=>setImmediate(resolve));load();
const api=vm.runInContext('SoundMixes',context),box=document.getElementById('sound-mixes-content');
const click=label=>{const node=box.querySelectorAll('button').find(n=>n.textContent===label);assert(node,label);return node.onclick();};
async function ready(rows=[row()]){const p=api.refresh();requests.at(-1).resolve({context_revision:'c'.repeat(64)});await tick();requests.at(-1).resolve({delivery_profiles:profiles(),candidates:rows});await p;}
'''

SOURCE_FAILURES = r'''
const approved={...row(),approval_status:'recorded',approval_revision:'e'.repeat(64),delivery:{format:'mp3'}};
const status=document.getElementById('sound-mixes-status');
async function deliver(value, code=409) {
    vm.runInContext("uiLocale='en'", context);
    await ready([approved]);
    const pending=click('Deliver saved MP3 approval');
    if (value?.message_key) { failure.useSpanish(); }
    const response=new Response(typeof value==='string' ? value : JSON.stringify(value), {status:code});
    requests.at(-1).respond(response);
    await tick(); requests.at(-1).resolve({context_revision:'c'.repeat(64)});
    await tick(); requests.at(-1).resolve({delivery_profiles:profiles(),candidates:[approved]});
    await pending;
    assert(response.bodyUsed);
}
async function openReview() {
    await deliver({detail:sourcePage('a'.repeat(8192),0,8193)});
    assert.equal(box.querySelectorAll('pre').length,1);
}
function checkError(code, payload) {
    const error=failure.errors.at(-1);
    assert.equal(error.name, 'Error');
    assert.strictEqual(error.status, code);
    if (payload) {
        assert.deepStrictEqual(JSON.parse(JSON.stringify(error.detail)), payload.detail);
        assert.strictEqual(error.messageKey, payload.message_key);
        assert.strictEqual(error.messageValues.task, payload.message_values.task);
        assert.strictEqual(error.data.run, payload.data.run);
    }
}
'''


class SoundMixesJsTests(unittest.TestCase):
    def run_js(self, body):
        script=DOM_FIXTURE+VALIDATION_LOADER+SETUP+'\nlet done=false;process.on("beforeExit",()=>assert(done));(async()=>{'+body+'\ndone=true;})().catch(e=>{console.error(e);process.exitCode=1;});'
        result=subprocess.run(['node','-e',script,str(SOURCE),str(VALIDATION_SOURCE),str(SOURCE.parent/'app-sound-mix-cover.js'),
                               str(Path(__file__).with_name('fetch_errors.cjs')),str(SOURCE.parent/'app-core.js')],capture_output=True,text=True,timeout=15)
        self.assertEqual(0,result.returncode,result.stderr)

    def test_invalidation_drops_pending_inventory_and_approval_without_restoring_controls(self):
        self.run_js(r'''
const loading=api.refresh();requests[0].resolve({context_revision:'c'.repeat(64)});await tick();
api.invalidate();requests[1].resolve({delivery_profiles:profiles(),candidates:[row()]});await loading;
assert.equal(box.children.length,0);assert(document.getElementById('sound-mixes-status').textContent.includes('Refresh'));
await ready();let stopped=0;const audio=box.querySelectorAll('audio')[0];audio.pause=()=>stopped++;
box.querySelectorAll('input').find(n=>n.type==='checkbox').checked=true;
const approval=click('Record full-mix approval'),count=requests.length;
api.invalidate();assert(stopped>0);assert.equal(box.children.length,0);
await api.refresh();assert.equal(requests.length,count); // pending action retains ownership
requests.at(-1).resolve({});await approval;
assert.equal(box.children.length,0);assert.equal(requests.length,count);
assert.strictEqual(document.getElementById('sound-mixes-refresh').disabled,false);
await ready();assert(box.querySelectorAll('button').some(n=>n.textContent==='Render full mix'));
''')

    def test_profile_is_visible_and_format_change_requires_new_confirmation(self):
        self.run_js(r'''
await ready();assert(box.querySelectorAll('p').some(n=>n.textContent==='mp3 approved profile'));
const checkbox=box.querySelectorAll('input').find(n=>n.type==='checkbox');checkbox.checked=true;
const format=box.querySelectorAll('select')[0];format.value='wav';format.onchange();
assert.strictEqual(checkbox.checked,false);assert(box.querySelectorAll('p').some(n=>n.textContent==='wav approved profile'));
checkbox.checked=true;const pending=click('Record full-mix approval');
const body=JSON.parse(requests[2].options.body);assert.equal(body.expected_encoding,'d'.repeat(64));assert.equal(body.delivery.format,'wav');
requests[2].resolve({});await tick();requests[3].resolve({context_revision:'c'.repeat(64)});await tick();requests[4].resolve({delivery_profiles:profiles(),candidates:[row()]});await pending;
''')

    def test_m4b_metadata_edits_clear_confirmation_and_bind_actual_entered_values(self):
        self.run_js(r'''
await ready();const format=box.querySelectorAll('select')[0];format.value='m4b';format.onchange();
const check=box.querySelectorAll('input').find(n=>n.type==='checkbox');check.checked=true;
const fields=box.querySelectorAll('input').filter(n=>n.hasAttribute('data-m4b-field'));
const title=fields.find(n=>n.getAttribute('data-m4b-field')==='title');title.value='Synthetic <title> 雪';title.oninput();assert.strictEqual(check.checked,false);
const chapters=fields.find(n=>n.getAttribute('data-m4b-field')==='per_chunk_chapters');chapters.checked=true;check.checked=true;
const pending=click('Record full-mix approval');const body=JSON.parse(requests[2].options.body);
assert.equal(body.delivery.format,'m4b');assert.equal(body.delivery.m4b.title,title.value);assert.strictEqual(body.delivery.m4b.per_chunk_chapters,true);
assert.equal(body.delivery.m4b.author,'');assert.equal(body.expected_encoding,'d'.repeat(64));assert.equal(box.querySelectorAll('title').length,0);
requests[2].resolve({});await tick();requests[3].resolve({context_revision:'c'.repeat(64)});await tick();requests[4].resolve({delivery_profiles:profiles(),candidates:[row()]});await pending;
''')

    def test_source_cover_choice_binds_preview_and_requires_separate_review(self):
        self.run_js(r'''
await ready();const format=box.querySelectorAll('select')[0];format.value='m4b';format.onchange();
context.API.get=async()=>({book_token:'a'.repeat(64),revision:'b'.repeat(64),binding_status:'current',source_name:'Source',uploaded_cover:{present:false},candidates:[{id:'e'.repeat(64),origin:{filename:'<img onerror=bad()>',sha256:'f'.repeat(64)},fields:{title:[],author:[]},other_creators:[],warnings:[],cover_status:'available',cover:{sha256:'f'.repeat(64),preview_data_url:'data:image/png;base64,AA=='}}]});
await click('Review cover options');const select=box.querySelectorAll('select')[1];select.value='e'.repeat(64);select.onchange();
const checks=box.querySelectorAll('input').filter(n=>n.type==='checkbox');checks[0].checked=true;
click('Record full-mix approval');assert.equal(requests.length,2);assert(document.getElementById('sound-mixes-status').textContent.includes('confirm its review'));
box.querySelectorAll('img')[0].onload();checks.at(-1).checked=true;checks.at(-1).onchange();assert.strictEqual(checks[0].checked,false);checks[0].checked=true;
const pending=click('Record full-mix approval');const body=JSON.parse(requests[2].options.body);
assert.equal(body.delivery.m4b.cover_sha256,'f'.repeat(64));assert.equal(body.delivery.m4b.cover_source.expected_revision,'b'.repeat(64));assert.equal(body.delivery.m4b.cover_source.expected_book_token,'a'.repeat(64));assert.strictEqual(body.delivery.m4b.cover_source.reviewed,true);
assert.equal(box.querySelectorAll('img').length,1);assert.equal(box.querySelectorAll('img')[0].src,'data:image/png;base64,AA==');
requests[2].resolve({});await tick();requests[3].resolve({context_revision:'c'.repeat(64)});await tick();requests[4].resolve({delivery_profiles:profiles(),candidates:[row()]});await pending;
''')

    def test_uploaded_preview_requires_image_load_and_explicit_review_and_handles_errors(self):
        self.run_js(r'''
let changed=0;const controls=vm.runInContext('createSoundMixCoverControls',context)(()=>changed++,()=>true);box.append(controls.element);
context.API.get=async()=>({book_token:'a'.repeat(64),revision:'b'.repeat(64),binding_status:'current',source_name:'Source',uploaded_cover:{present:true,sha256:'f'.repeat(64)},candidates:[]});
await click('Review cover options');const select=box.querySelectorAll('select')[0],check=box.querySelectorAll('input')[0];
select.value='uploaded';select.onchange();let image=box.querySelectorAll('img')[0];
assert.equal(image.src,'/api/m4b_cover/preview?expected_book_token='+ 'a'.repeat(64)+'&sha256='+'f'.repeat(64));
assert.strictEqual(check.disabled,true);check.checked=true;assert.throws(()=>controls.getSelection(),/confirm its review/);
image.onload();assert.strictEqual(check.disabled,false);check.checked=false;assert.throws(()=>controls.getSelection(),/confirm its review/);
check.checked=true;assert.equal(controls.getSelection().cover_sha256,'f'.repeat(64));assert.strictEqual(controls.getSelection().cover_source,null);
const before=changed,lateLoad=image.onload;image.onerror();assert(changed>before);lateLoad();assert.strictEqual(check.checked,false);assert.strictEqual(check.disabled,true);assert.throws(()=>controls.getSelection(),/confirm its review/);
select.value='';select.onchange();assert.deepStrictEqual(JSON.parse(JSON.stringify(controls.getSelection())),{});
''')

    def test_programmatic_choice_change_cannot_reuse_loaded_image_review(self):
        self.run_js(r'''
const controls=vm.runInContext('createSoundMixCoverControls',context)(()=>{},()=>true);box.append(controls.element);
context.API.get=async()=>({book_token:'a'.repeat(64),revision:'b'.repeat(64),binding_status:'current',source_name:'Source',uploaded_cover:{present:false},candidates:['d','e'].map(id=>({id:id.repeat(64),origin:{filename:id+'.epub',sha256:'f'.repeat(64)},fields:{title:[],author:[]},other_creators:[],warnings:[],cover_status:'available',cover:{sha256:'f'.repeat(64),preview_data_url:'data:image/png;base64,AA=='}}))});
await click('Review cover options');const select=box.querySelectorAll('select')[0],check=box.querySelectorAll('input')[0];
select.value='d'.repeat(64);select.onchange();box.querySelectorAll('img')[0].onload();check.checked=true;
assert.equal(controls.getSelection().cover_source.origin_id,'d'.repeat(64));select.value='e'.repeat(64);
assert.throws(()=>controls.getSelection(),/confirm its review/);
''')

    def test_old_image_events_cannot_approve_or_clear_a_new_choice(self):
        self.run_js(r'''
let changed=0;const controls=vm.runInContext('createSoundMixCoverControls',context)(()=>changed++,()=>true);box.append(controls.element);
context.API.get=async()=>({book_token:'a'.repeat(64),revision:'b'.repeat(64),binding_status:'current',source_name:'Source',uploaded_cover:{present:true,sha256:'f'.repeat(64)},candidates:[]});
await click('Review cover options');const select=box.querySelectorAll('select')[0],check=box.querySelectorAll('input')[0];
select.value='uploaded';select.onchange();const first=box.querySelectorAll('img')[0],oldLoad=first.onload,oldError=first.onerror;
select.value='';select.onchange();select.value='uploaded';select.onchange();const second=box.querySelectorAll('img')[0];assert.notStrictEqual(first,second);
oldLoad();assert.strictEqual(check.disabled,true);assert.throws(()=>controls.getSelection(),/confirm its review/);
second.onload();check.checked=true;select.value='';assert.deepStrictEqual(JSON.parse(JSON.stringify(controls.getSelection())),{});select.value='uploaded';const before=changed;oldError();assert.equal(changed,before);assert.strictEqual(check.checked,true);assert.equal(controls.getSelection().cover_sha256,'f'.repeat(64));
const staleLoad=second.onload,staleError=second.onerror;await click('Review cover options');const afterRefresh=changed;
staleLoad();staleError();assert.equal(changed,afterRefresh);assert.strictEqual(check.disabled,true);assert.strictEqual(check.checked,false);assert.equal(box.querySelectorAll('img').length,0);
''')

    def test_playback_and_approval_require_exact_candidate_and_explicit_confirmation(self):
        self.run_js(r'''
await ready();assert(box.querySelectorAll('img').every(n=>n.hidden));click('Listen');
const audio=box.querySelectorAll('audio')[0];assert(audio.src.includes('candidate_revision='+row().candidate_revision));assert(audio.src.includes('end_frame=4800'));
click('Record full-mix approval');assert.equal(requests.length,2);
box.querySelectorAll('input').find(n=>n.type==='checkbox').checked=true;
const pending=click('Record full-mix approval');click('Record full-mix approval');assert.equal(requests.length,3);
const body=JSON.parse(requests[2].options.body);assert.equal(body.candidate_revision,row().candidate_revision);assert.strictEqual(body.full_mix_reviewed,true);assert.equal(body.delivery.format,'mp3');
requests[2].resolve({});await tick();requests[3].resolve({context_revision:'c'.repeat(64)});await tick();requests[4].resolve({delivery_profiles:profiles(),candidates:[row()]});await pending;
''')

    def test_discard_needs_confirmation_and_binds_inventory_revision(self):
        self.run_js(r'''
await ready();context.confirm=()=>false;click('Discard saved mix');assert.equal(requests.length,2);
context.confirm=()=>true;const pending=click('Discard saved mix');assert(requests[2].url.includes('recovery_revision='+row().recovery_revision));
requests[2].resolve({});await tick();requests[3].resolve({context_revision:'c'.repeat(64)});await tick();requests[4].resolve({delivery_profiles:profiles(),candidates:[]});await pending;
''')

    def test_invalid_inventory_and_missing_book_do_not_enable_render(self):
        self.run_js(r'''
await ready([{...row(),frames:Infinity}]);assert.equal(box.querySelectorAll('button').length,0);
const p=api.refresh();requests.at(-1).resolve({detail:'No active book is selected.',message_key:'error.sound.cues.no_active_book'},409);await tick();requests.at(-1).resolve({delivery_profiles:profiles(),candidates:[row()]});await p;
assert(!box.querySelectorAll('button').some(n=>n.textContent==='Render full mix'));assert(box.querySelectorAll('button').some(n=>n.textContent==='Discard saved mix'));
assert(document.getElementById('sound-mixes-status').textContent.includes('No active book'));
''')

    def test_unavailable_profile_preserves_recovery_and_blocks_approval(self):
        self.run_js(r'''
const unavailable=profiles();unavailable.m4b={available:false,revision:null,summary:'M4B unavailable'};
const p=api.refresh();requests.at(-1).resolve({context_revision:'c'.repeat(64)});await tick();requests.at(-1).resolve({delivery_profiles:unavailable,candidates:[row()]});await p;
assert(box.querySelectorAll('button').some(n=>n.textContent==='Discard saved mix'));
const select=box.querySelectorAll('select')[0];assert.equal(select.value,'mp3');assert.strictEqual(select.children.find(n=>n.value==='m4b').disabled,true);
select.value='m4b';select.onchange();box.querySelectorAll('input').find(n=>n.type==='checkbox').checked=true;
click('Record full-mix approval');assert.equal(requests.length,2);assert(document.getElementById('sound-mixes-status').textContent.includes('available delivery format'));
const malformed={...unavailable,m4b:{...unavailable.m4b,available:'false'}};
const bad=api.refresh();requests.at(-1).resolve({context_revision:'c'.repeat(64)});await tick();requests.at(-1).resolve({delivery_profiles:malformed,candidates:[row()]});await bad;
assert(document.getElementById('sound-mixes-status').textContent.includes('Invalid delivery profile'));
assert(!box.querySelectorAll('button').some(n=>n.textContent==='Render full mix'));
assert(box.querySelectorAll('button').some(n=>n.textContent==='Discard saved mix'));
''')

    def test_deliver_saved_approval_and_verified_download_are_identity_bound(self):
        self.run_js(r"""
const approved={...row(),approval_status:'recorded',approval_revision:'e'.repeat(64),delivery:{format:'wav'}};
await ready([approved]);const p=click('Deliver saved WAV approval');
const request=requests.at(-1);assert(request.url.endsWith('/deliver'));
assert.deepStrictEqual(JSON.parse(request.options.body),{candidate_revision:'b'.repeat(64),approval_revision:'e'.repeat(64),integrity_confirmation:null});
request.resolve({status:'published',file:'mixed_audiobook.wav',candidate_revision:'b'.repeat(64),approval_revision:'e'.repeat(64),warnings:[],quality:{status:'verified',sha256:'f'.repeat(64),output_bytes:96044}});
await tick();requests.at(-1).resolve({context_revision:'c'.repeat(64)});await tick();requests.at(-1).resolve({delivery_profiles:profiles(),candidates:[approved]});await p;
const link=box.querySelectorAll('a').find(n=>n.textContent.includes('Download WAV'));assert(link);
assert.strictEqual(link.href,'/api/sound_design/delivery/wav/download?sha256='+'f'.repeat(64));
assert.strictEqual(link.download,'mixed_audiobook.wav');
""")

    def test_delivery_409_distinguishes_app_errors_from_source_review(self):
        self.run_js(SOURCE_FAILURES + r'''
await deliver(failure.payload);
assert(status.textContent.includes(failure.translated), status.textContent);
assert.equal(box.querySelectorAll('pre').length, 0);
checkError(409, failure.payload);
const keyed={...failure.payload,detail:sourcePage('Review')};
await deliver(keyed);
assert(status.textContent.includes(failure.translated), status.textContent);
assert.equal(box.querySelectorAll('pre').length, 0);
checkError(409, keyed);
''')

    def test_only_a_valid_409_page_can_request_delivery_consent(self):
        self.run_js(SOURCE_FAILURES + r'''
await deliver({detail:'Busy'});
assert(status.textContent.includes('Busy'), status.textContent);
checkError(409);
await deliver({detail:sourcePage('Review')}, 422);
checkError(422);
assert.equal(box.querySelectorAll('pre').length, 0);
await deliver({detail:{...sourcePage('Review'),approval_revision:'0'.repeat(64)}});
assert(status.textContent.includes('could not be verified'), status.textContent);
assert.equal(box.querySelectorAll('pre').length, 0);
''')

    def test_non_json_delivery_conflict_uses_status(self):
        self.run_js(SOURCE_FAILURES + r'''
await deliver('<html>Conflict</html>');
assert(status.textContent.includes('HTTP 409'), status.textContent);
assert.equal(box.querySelectorAll('pre').length, 0);
checkError(409);
''')

    @hypothesis_profile.ACTIVE_SETTINGS
    @given(st.integers(min_value=400, max_value=599), st.text(max_size=80))
    @example(502, 'Bad gateway')
    def test_non_json_source_page_refusal_discards_consent_and_keeps_status(self, code, text):
        html = json.dumps(f'<html>{text}</html>')
        self.run_js(SOURCE_FAILURES + f'const code={code}, html={html};' + r'''
await openReview();
const consent=box.querySelectorAll('input').at(-1);
consent.checked=true;
const next=click('Next source page');
requests.at(-1).respond(new Response(html, {status:code}));
await next;
assert(status.textContent.includes('HTTP '+code), status.textContent);
assert.strictEqual(consent.checked, false);
assert.equal(box.querySelectorAll('pre').length, 0);
checkError(code);
''')

    def test_source_page_localizes_app_error_and_rejects_partial_success(self):
        self.run_js(SOURCE_FAILURES + r'''
await openReview();
let next=click('Next source page');
failure.useSpanish();
requests.at(-1).respond(new Response(JSON.stringify(failure.payload), {status:403}));
await next;
assert(status.textContent.includes(failure.translated), status.textContent);
checkError(403, failure.payload);
await openReview();
next=click('Next source page');
requests.at(-1).resolve(sourcePage('b',8192,8193), 206);
await next;
assert.equal(box.querySelectorAll('pre').length, 0);
assert(status.textContent.includes('stale'),status.textContent);
''')

    def test_source_page_errors_keep_status_text_and_cancel_oversize_bodies(self):
        self.run_js(SOURCE_FAILURES + r'''
await openReview();
let next=click('Next source page');
requests.at(-1).respond(new Response('<html>Bad gateway</html>', {status:502,statusText:'Bad Gateway'}));
await next;
assert(status.textContent.includes('Bad Gateway'),status.textContent);
checkError(502);
await openReview();
next=click('Next source page');
const request=requests.at(-1);
request.resolve(failure.payload, 409, {length:null,bytes:new Uint8Array(65537)});
await next;
assert(request.cancelled);
assert.equal(box.querySelectorAll('pre').length, 0);
checkError(409);
''')

    def test_source_review_requires_new_explicit_confirmation_and_exact_snapshot(self):
        self.run_js(r"""
const approved={...row(),approval_status:'recorded',approval_revision:'e'.repeat(64),delivery:{format:'mp3'}};
await ready([approved]);const p=click('Deliver saved MP3 approval');
requests.at(-1).resolve({detail:sourcePage('Source: Before [<script>bad</script>] After\nMixed dialogue: Own dialogue')},409);
await tick();requests.at(-1).resolve({context_revision:'c'.repeat(64)});await tick();requests.at(-1).resolve({delivery_profiles:profiles(),candidates:[approved]});await p;
assert(box.querySelectorAll('pre').some(n=>n.textContent.includes('<script>bad</script>')));assert(!box.querySelectorAll('script').length);
const count=requests.length;click('Confirm source text and deliver');assert.strictEqual(count,requests.length);
const consent=box.querySelectorAll('input').at(-1);assert.strictEqual(consent.checked,false);consent.checked=true;
const confirmed=click('Confirm source text and deliver');assert.strictEqual(JSON.parse(requests.at(-1).options.body).integrity_confirmation,'f'.repeat(64));
requests.at(-1).resolve({status:'published',file:'mixed_audiobook.mp3',candidate_revision:'b'.repeat(64),approval_revision:'e'.repeat(64),warnings:['Identity unavailable'],quality:null});
await tick();requests.at(-1).resolve({context_revision:'c'.repeat(64)});await tick();requests.at(-1).resolve({delivery_profiles:profiles(),candidates:[approved]});await confirmed;
assert(!box.querySelectorAll('a').length);assert(document.getElementById('sound-mixes-status').textContent.includes('Published mixed_audiobook.mp3'));
""")

    def test_source_pages_replace_text_clear_consent_and_ignore_late_results(self):
        self.run_js(r"""
const approved={...row(),approval_status:'recorded',approval_revision:'e'.repeat(64),delivery:{format:'mp3'}};
async function show(){
 await ready([approved]);const p=click('Deliver saved MP3 approval');requests.at(-1).resolve({detail:sourcePage('a'.repeat(8192),0,8234)},409);
 await tick();requests.at(-1).resolve({context_revision:'c'.repeat(64)});await tick();requests.at(-1).resolve({delivery_profiles:profiles(),candidates:[approved]});await p;
}
await show();assert.equal(box.querySelectorAll('pre').length,1);assert.equal(box.querySelectorAll('pre')[0].textContent.length,8192);
let consent=box.querySelectorAll('input').at(-1);consent.checked=true;
const next=click('Next source page');assert.strictEqual(consent.checked,false);
assert.deepStrictEqual(JSON.parse(requests.at(-1).options.body),{candidate_revision:'b'.repeat(64),approval_revision:'e'.repeat(64),expected_snapshot:'f'.repeat(64),offset:8192});
requests.at(-1).resolve(sourcePage('b'.repeat(42),8192,8234));await next;
assert.equal(box.querySelectorAll('pre').length,1);assert.equal(box.querySelectorAll('pre')[0].textContent,'b'.repeat(42));
assert(box.querySelectorAll('p').some(n=>n.textContent.includes('Page 2 of 2')));assert.strictEqual(consent.checked,false);
assert(box.querySelectorAll('button').find(n=>n.textContent==='Next source page').disabled);
consent.checked=true;const previous=click('Previous source page');
requests.at(-1).resolve(sourcePage('a'.repeat(8192),0,8235));await previous;
assert.equal(box.querySelectorAll('pre').length,0);assert(document.getElementById('sound-mixes-status').textContent.includes('Refresh'));
await show();const late=click('Next source page'),count=requests.length;api.invalidate();
await api.refresh();assert.equal(requests.length,count);assert(document.getElementById('sound-mixes-refresh').disabled);
requests.at(-1).resolve(sourcePage('b'.repeat(42),8192,8234));await late;
assert.equal(box.children.length,0);assert.strictEqual(document.getElementById('sound-mixes-refresh').disabled,false);
""")

    def test_source_response_limits_precede_json_parsing_and_unavailable_is_explicit(self):
        self.run_js(r"""
const approved={...row(),approval_status:'recorded',approval_revision:'e'.repeat(64),delivery:{format:'mp3'}};
const nativeJSON=vm.runInContext('JSON',context);let parses=0;
context.JSON={stringify:nativeJSON.stringify,parse:(...args)=>{parses++;return nativeJSON.parse(...args);}};
for(const wire of [{length:'65537',bytes:new Uint8Array(1)},{length:null,bytes:new Uint8Array(65537)},{length:null,bytes:new Uint8Array([255])}]){
 await ready([approved]);const p=click('Deliver saved MP3 approval'),request=requests.at(-1);
 request.resolve({},409,wire);await tick();requests.at(-1).resolve({context_revision:'c'.repeat(64)});await tick();requests.at(-1).resolve({delivery_profiles:profiles(),candidates:[approved]});await p;
 assert.equal(parses,0);assert.equal(box.querySelectorAll('pre').length,0);
 if(wire.bytes.length!==1||wire.bytes[0]!==255){assert(request.cancelled);}
}
context.JSON=nativeJSON;
await ready([approved]);const p=click('Deliver saved MP3 approval');
const detail={...sourcePage('😀'.repeat(8192)),status:'unavailable'};
const bytes=new TextEncoder().encode(JSON.stringify({detail})),split=bytes.indexOf(240)+1;
// A multibyte scalar split across network reads must decode after concatenation.
requests.at(-1).resolve({detail},409,{length:null,chunks:[bytes.slice(0,split),bytes.slice(split)]});
await tick();requests.at(-1).resolve({context_revision:'c'.repeat(64)});await tick();requests.at(-1).resolve({delivery_profiles:profiles(),candidates:[approved]});await p;
assert.equal(box.querySelectorAll('pre')[0].textContent.length,16384);
assert(box.querySelectorAll('label').some(n=>n.textContent.includes('without an original-source comparison')));
assert.strictEqual(box.querySelectorAll('input').at(-1).checked,false);
""")

    def test_failed_context_fetch_reports_the_real_error_and_skips_inventory(self):
        self.run_js(r'''
const status=document.getElementById('sound-mixes-status');
let p=api.refresh();requests.at(-1).reject(new Error('cues unreachable'));await p;
assert.equal(box.children.length,0);assert.equal(requests.length,1);
assert(status.textContent.includes('cues unreachable'));assert(!status.textContent.includes('Saved mixes loaded'));
p=api.refresh();requests.at(-1).resolve({context_revision:'bad'});await p;
assert.equal(box.children.length,0);assert.equal(requests.length,2);
assert(status.textContent.includes('Invalid current book context'));assert(!status.textContent.includes('Saved mixes loaded'));
''')

    def test_successful_context_and_no_active_book_have_truthful_status_and_controls(self):
        self.run_js(r'''
const status=document.getElementById('sound-mixes-status');
await ready();assert(box.querySelectorAll('button').some(n=>n.textContent==='Render full mix'));
assert(status.textContent.includes('Saved mixes loaded'));
const p=api.refresh();requests.at(-1).resolve({detail:'No active book is selected.',message_key:'error.sound.cues.no_active_book'},409);await tick();requests.at(-1).resolve({delivery_profiles:profiles(),candidates:[row()]});await p;
assert(!box.querySelectorAll('button').some(n=>n.textContent==='Render full mix'));
assert(box.querySelectorAll('button').some(n=>n.textContent==='Discard saved mix'));
assert(status.textContent.includes('No active book'));assert(!status.textContent.includes('Saved mixes loaded'));
''')

    def test_failed_refresh_after_delivery_does_not_report_a_false_success(self):
        self.run_js(r'''
const approved={...row(),approval_status:'recorded',approval_revision:'e'.repeat(64),delivery:{format:'wav'}};
const status=document.getElementById('sound-mixes-status');
await ready([approved]);const p=click('Deliver saved WAV approval');
requests.at(-1).resolve({status:'published',file:'mixed_audiobook.wav',candidate_revision:'b'.repeat(64),approval_revision:'e'.repeat(64),warnings:[],quality:null});
await tick();requests.at(-1).reject(new Error('refresh dead'));await p;
assert(status.textContent.includes('refresh dead'));assert(!status.textContent.includes('Published'));
''')

    def test_corrupt_busy_and_server_error_contexts_are_failures_not_absence(self):
        self.run_js(r'''
const status=document.getElementById('sound-mixes-status');
const native=context.API._handleError;
context.API._handleError=async response=>{if(response.status>=400){const body=await response.json();throw new Error(body.detail||('HTTP '+response.status));}};
const shapes=[
 {status:409,body:{detail:'Cue context is busy, changed or unavailable. Refresh the cue editor before retrying.'},needle:'busy, changed'},
 {status:409,body:{detail:'Cannot change source scope while tasks are running: audio.',message_key:'error.book.switch_tasks_running'},needle:'tasks are running'},
 {status:500,body:{detail:'Internal Server Error'},needle:'Internal Server Error'}];
for(const shape of shapes){
 const p=api.refresh(),count=requests.length;
 requests.at(-1).resolve(shape.body,shape.status);await p;
 assert.equal(requests.length,count);
 assert.equal(box.children.length,0);
 assert(status.textContent.includes(shape.needle));
 assert(!status.textContent.includes('No active book'));
 assert(!status.textContent.includes('Saved mixes loaded'));
 assert(!box.querySelectorAll('button').some(n=>n.textContent==='Render full mix'));
}
context.API._handleError=native;
''')

    def test_failure_after_delivery_keeps_prior_safe_rows_and_success_after_delivery_is_truthful(self):
        self.run_js(r'''
const approved={...row(),approval_status:'recorded',approval_revision:'e'.repeat(64),delivery:{format:'wav'}};
const status=document.getElementById('sound-mixes-status');
async function deliver(refuse){
 await ready([approved]);const p=click('Deliver saved WAV approval');
 requests.at(-1).resolve({status:'published',file:'mixed_audiobook.wav',candidate_revision:'b'.repeat(64),approval_revision:'e'.repeat(64),warnings:[],quality:null});
 await tick();
 if(refuse){requests.at(-1).resolve({detail:'Cue context is busy, changed or unavailable.'},409);}
 else{requests.at(-1).resolve({context_revision:'c'.repeat(64)});await tick();requests.at(-1).resolve({delivery_profiles:profiles(),candidates:[approved]});}
 await p;
}
await deliver(true);
assert(status.textContent.includes('busy, changed'));assert(!status.textContent.includes('Published'));
assert(box.querySelectorAll('button').some(n=>n.textContent==='Discard saved mix'));
assert(!box.querySelectorAll('button').some(n=>n.textContent==='Render full mix'));
await deliver(false);
assert(status.textContent.includes('Published mixed_audiobook.wav'));
''')
