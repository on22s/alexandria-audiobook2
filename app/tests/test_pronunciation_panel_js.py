"""Draft preservation and stale audition responses, with model-free browser API doubles."""
from pathlib import Path
import json
import subprocess
import unittest
from tests.test_ui_help_js import DOM_FIXTURE

STATIC = Path(__file__).resolve().parent.parent/'static'
SETUP = r'''
Element.prototype.querySelector=function(s){return this.querySelectorAll(s)[0]||null;};
Element.prototype.replaceChildren=function(...children){for(const child of [...this.children]){child.remove();}for(const child of children){this.appendChild(child);}};
Object.defineProperty(Element.prototype,'disabled',{get(){return this.hasAttribute('disabled');},set(v){if(v){this.setAttribute('disabled','');}else{this.removeAttribute('disabled');}}});
Element.prototype.insertCell=function(){return this.appendChild(new Element('td'));};Element.prototype.add=function(child){this.appendChild(child);};
for(const id of ['pronunciation-add','pronunciation-preview','pronunciation-save','pronunciation-player','pronunciation-status','pronunciation-rows','pronunciation-line','pronunciation-audition-original','pronunciation-audition-spoken','date-order-row','date-order-choice','date-order-status']){body.appendChild(new Element('div',{id}));}
let pauses=0,loads=0;const player=document.getElementById('pronunciation-player');player.pause=()=>pauses++;player.load=()=>loads++;
context.Option=function(text,value){const node=new Element('option');node.textContent=text;node.value=value;return node;};
context.window.addEventListener=()=>{};context.chunkSnapshotBookToken='b'.repeat(64);context.chunkSnapshotBook='A';context.currentBookFilename='A';
const errors=[],posts=[],revoked=[],toasts=[];context.showToast=(...v)=>toasts.push(v);context.showActionError=(...e)=>errors.push(e);context.showConfirm=async()=>true;context.ensureEditorRenderSnapshot=async()=>[];
context.URL={createObjectURL:()=> 'blob:synthetic',revokeObjectURL:value=>revoked.push(value)};
const row={id:0,uid:'u0',speaker:'Hero'};let saved={names:JSON.parse('{"Rom":"Rohm","__proto__":"Literal"}'),revision:'a'.repeat(64)};
context.API={get:async()=>saved,post:async(url,data)=>{posts.push({url,data});if(url.endsWith('/save')){saved={names:data.names,revision:'c'.repeat(64)};return saved;}return {book_token:context.chunkSnapshotBookToken,counts:JSON.parse('{"Rom":2,"__proto__":1}'),lines:[row]};}};
// The real shared refusal reader: a stub would hide a failure to use it.
const coreSource=fs.readFileSync(process.argv[1].replace('app-pronunciation.js','app-core.js'),'utf8');
context.API._handleError=vm.runInContext('({'+coreSource.slice(coreSource.indexOf('_handleError: async (res) => {'),coreSource.indexOf('get: async (url'))+'})',context)._handleError;
context.fetch=async()=>({ok:true,blob:async()=>({})});
vm.runInContext(fs.readFileSync(__I18N__,'utf8'),context);
vm.runInContext(fs.readFileSync(process.argv[1],'utf8'),context);const run=s=>vm.runInContext(s,context),tick=()=>new Promise(resolve=>setImmediate(resolve));
let finished=false;process.on('beforeExit',()=>assert(finished,'scenario must finish'));
(async()=>{
'''


class PronunciationPanelJsTests(unittest.TestCase):
    def run_js(self, code):
        setup = SETUP.replace('__I18N__', json.dumps(str(STATIC/'js/app-i18n.js')))
        result=subprocess.run(['node','-e',DOM_FIXTURE+setup+code+'\nfinished=true;})().catch(error=>{console.error(error);process.exitCode=1;});',str(STATIC/'js/app-pronunciation.js')],capture_output=True,text=True,timeout=15)
        self.assertEqual(0,result.returncode,result.stdout+result.stderr)

    def test_literal_keys_counts_no_auto_generation_and_explicit_shared_save(self):
        self.run_js(r'''
context.addPronunciationRow('before load','must not be lost');assert.equal(toasts.length,1);assert.equal(document.getElementById('pronunciation-rows').children.length,0);await context.loadPronunciationPanel();assert.equal(document.getElementById('pronunciation-add').disabled,false);assert.equal(posts.length,0);assert.equal(Object.getPrototypeOf(context.getPronunciationNames()),run('Object.prototype'));assert.equal(context.getPronunciationNames().__proto__,'Literal');
await context.previewPronunciationPanel();const rows=document.getElementById('pronunciation-rows').children;assert.equal(rows[0].querySelector('.pronunciation-count').textContent,'2');assert.equal(rows[1].querySelector('.pronunciation-count').textContent,'1');
context.addPronunciationRow('<img onerror=x>','Say');assert.equal(body.querySelectorAll('img').length,0);assert.equal(posts.length,1);await context.savePronunciationPanel();assert.equal(posts[1].url,'/api/pronunciation/save');assert.equal(posts[1].data.names['<img onerror=x>'],'Say');assert.equal(run('pronunciationDirty'),false);
''')

    def test_duplicate_names_confirmation_edits_and_load_keep_unsaved_draft(self):
        self.run_js(r'''
await context.loadPronunciationPanel();context.addPronunciationRow('Rom','duplicate');assert.throws(()=>context.getPronunciationNames(),/only once/);document.getElementById('pronunciation-rows').children.at(-1).remove();context.onPronunciationEdit();
context.showConfirm=async()=>false;await context.loadPronunciationPanel();assert.equal(run('pronunciationDirty'),true);
context.showConfirm=async()=>{context.onPronunciationEdit();return true;};await context.savePronunciationPanel();assert.equal(posts.length,0);assert.equal(errors.length,1);
''')

    def test_late_count_reply_and_audition_edits_book_switch_cannot_publish(self):
        self.run_js(r'''
await context.loadPronunciationPanel();let release;context.API.post=()=>new Promise(resolve=>release=resolve);const pending=context.previewPronunciationPanel();await tick();context.onPronunciationEdit();release({book_token:'b'.repeat(64),counts:{Rom:99},lines:[row]});await pending;assert.equal(run('pronunciationLines.length'),0);
context.API.post=async()=>({book_token:'b'.repeat(64),counts:{Rom:2},lines:[row]});await context.previewPronunciationPanel();document.getElementById('pronunciation-line').value='0';document.getElementById('pronunciation-audition-original').value='Rom';
let requests=0;context.fetch=()=>{requests++;return new Promise(resolve=>release=resolve);};const audition=context.auditionPronunciation('original');await tick();await context.auditionPronunciation('original');assert.equal(requests,1);context.onPronunciationAuditionEdit();release({ok:true,blob:async()=>({})});await audition;assert.equal(run('pronunciationAudioUrl'),null);
context.fetch=async()=>({ok:true,blob:async()=>({})});await context.auditionPronunciation('original');assert.equal(run('pronunciationAudioUrl'),'blob:synthetic');context.currentBookFilename='B';context.resetPronunciationBook();assert.equal(run('pronunciationAudioUrl'),null);assert.deepEqual(revoked,['blob:synthetic']);assert.equal(run('pronunciationLines.length'),0);
''')

    def test_failed_audition_has_explicit_error_and_no_player(self):
        self.run_js(r'''
await context.loadPronunciationPanel();await context.previewPronunciationPanel();document.getElementById('pronunciation-line').value='0';document.getElementById('pronunciation-audition-original').value='Rom';document.getElementById('pronunciation-audition-spoken').value='Rohm';context.fetch=async()=>({ok:false,status:409,json:async()=>({detail:'Book changed'})});await context.auditionPronunciation('spoken');assert.equal(run('pronunciationAudioUrl'),null);assert.equal(errors.length,1);assert(document.getElementById('pronunciation-status').textContent.includes('refused'));
context.describeApiError=error=>error.messageKey==='error.book.busy'?'Libro ocupado':error.message;
context.API.get=async()=>{throw Object.assign(new Error('Book busy'),{messageKey:'error.book.busy'});};
await context.loadDateOrder();
assert(document.getElementById('date-order-status').textContent.includes('Libro ocupado'));
const dateRow=document.getElementById('date-order-row');dateRow.hidden=true;context.API.get=async()=>{throw new Error('Book state (state.json) is unreadable');};await context.loadDateOrder();assert.equal(dateRow.hidden,false);assert.equal(document.getElementById('date-order-choice').disabled,true);assert(document.getElementById('date-order-status').textContent.includes('state.json'));
const datePosts=posts.length;await context.saveDateOrder();assert.equal(posts.length,datePosts);
''')

    def test_a_refused_audition_is_shown_in_the_users_language(self):
        # #3413: generation and the audition refuse a person with two saved voices with one message.
        from tests.frontend_source import build_frontend_js_dir
        core = json.dumps(str(build_frontend_js_dir(STATIC) / 'app-core.js'))
        spanish = json.dumps(str(STATIC / 'i18n/ui.es-419.json'))
        self.run_js(r'''
const core=fs.readFileSync(__CORE__,'utf8');vm.runInContext(core.slice(core.indexOf('function showActionError('),core.indexOf('function showConfirm(')),context);
const messages=JSON.parse(fs.readFileSync(__SPANISH__,'utf8')),refuse=body=>{context.fetch=async()=>({ok:false,status:409,json:async()=>body});return context.auditionPronunciation('original').then(()=>toasts.at(-1)[0]);};
run('uiCatalogs').set('es-419',{meta:{review_status:{all:'machine-draft',safety:'not-reviewed'}},messages});
await context.loadPronunciationPanel();await context.previewPronunciationPanel();document.getElementById('pronunciation-line').value='0';document.getElementById('pronunciation-audition-original').value='Rom';
const split={detail:'English text',message_key:'error.voice.person_voices_differ',message_values:{people:'"Jose", "JOSE"'}};
const clip={detail:'English text',message_key:'error.generation.delivery_clips_unusable',message_values:{lines:'English lines'},data:{delivery_problems:{0:[{speaker:'Hero',clip:'whisper',reason:'file_missing'}]}}};
assert((await refuse(split)).endsWith('Details: English text'));assert((await refuse(clip)).endsWith('Details: English text'));assert((await refuse({detail:[{msg:'too long'}]})).endsWith('Details: Audition refused (409).'));
context.applyUiLocale('es-419');
assert((await refuse(split)).includes(messages[split.message_key].replace('{people}','"Jose", "JOSE"')));
const shown=await refuse(clip);assert(shown.includes(messages['delivery.reason.file_missing']),shown);assert(!shown.includes('English'),shown);
'''.replace('__CORE__', core).replace('__SPANISH__', spanish))

    def test_audition_error_pages_name_the_http_failure_and_sound_still_plays(self):
        # #4055: a proxy or crash page is not JSON, and its parse error hid the HTTP failure.
        self.run_js(r'''
await context.loadPronunciationPanel();await context.previewPronunciationPanel();document.getElementById('pronunciation-line').value='0';document.getElementById('pronunciation-audition-original').value='Rom';
const player=document.getElementById('pronunciation-player'),refuse=async(body,status,statusText)=>{context.fetch=async()=>new Response(body,{status,statusText});errors.length=0;await context.auditionPronunciation('original');assert.equal(errors.length,1);assert.equal(player.hidden,true);assert.equal(run('pronunciationBusy'),false);assert.equal(errors[0][1].status,status);return errors[0][1];};
player.hidden=true;
assert.equal((await refuse('<html>Bad Gateway</html>',502,'Bad Gateway')).message,'Bad Gateway');
assert.equal((await refuse('<html>Bad Gateway</html>',502,'')).message,'HTTP 502');
assert.equal((await refuse('Internal Server Error',500,'Internal Server Error')).message,'Internal Server Error');
assert.equal((await refuse(null,503,'Service Unavailable')).message,'Service Unavailable');
assert.equal((await refuse('null',500,'Internal Server Error')).message,'Internal Server Error');
const list=await refuse('{"detail":[{"msg":"too long"}]}',422,'Unprocessable Entity');assert.equal(list.message,'Audition refused (422).');assert.equal(list.detail[0].msg,'too long');
const keyed=await refuse(JSON.stringify({detail:'English text',message_key:'error.synthetic',message_values:{people:'A, B'},data:{lines:[1]}}),409,'Conflict');
assert.equal(keyed.message,'English text');assert.equal(keyed.messageKey,'error.synthetic');assert.equal(keyed.messageValues.people,'A, B');assert.equal(keyed.data.lines[0],1);
let played=null;context.URL.createObjectURL=blob=>{played=blob;return 'blob:audition';};errors.length=0;
context.fetch=async()=>new Response(new Uint8Array([82,73,70,70]),{headers:{'Content-Type':'audio/wav'}});await context.auditionPronunciation('original');
assert.equal(errors.length,0);assert.equal(player.hidden,false);assert.equal(player.src,'blob:audition');assert.equal(await played.text(),'RIFF');
''')

    def test_late_date_order_reply_cannot_paint_or_save_after_book_switch(self):
        # #1805: Book A's pending date-order load resolves after the switch to B.
        self.run_js(r'''
const reply=(token,choice)=>({book_token:token,choice,order:null,evidence:{source:'book_dates',detail:{ambiguous_dates:1}}});
const A='a'.repeat(64),B='b'.repeat(64);let release;context.API.get=()=>new Promise(resolve=>release=resolve);
const late=context.loadDateOrder();await tick();
context.currentBookFilename='B';context.resetPronunciationBook();
const status=document.getElementById('date-order-status').textContent;
release(reply(A,'dmy'));await late;
assert.equal(run('dateOrderBook'),null,'late A reply set the save token');
assert.equal(document.getElementById('date-order-status').textContent,status,'late A reply repainted the status');
const datePosts=posts.length;await context.saveDateOrder();assert.equal(posts.length,datePosts,'saved with no current token');
context.API.get=async()=>reply(B,'mdy');await context.loadDateOrder();
assert.equal(run('dateOrderBook'),B,'B load was blocked after the switch');assert.equal(document.getElementById('date-order-choice').value,'mdy');
context.API.post=(url,data)=>{posts.push({url,data});return new Promise(resolve=>release=resolve);};
const save=context.saveDateOrder();await tick();assert.equal(posts.at(-1).data.expected_book_token,B);
context.resetPronunciationBook();release(reply(B,'dmy'));await save;assert.equal(run('dateOrderBook'),null,'late save reply repainted after a switch');
''')

    def test_multiline_native_value_normalization_preserves_unedited_raw_rules(self):
        self.run_js(r'''
context.API.get=async()=>({names:{'A\r\nB':'Ay\r\nBee'},revision:'a'.repeat(64)});
await context.loadPronunciationPanel();const row=document.getElementById('pronunciation-rows').children[0];
for(const field of ['original','spoken']){const input=row.querySelector('.pronunciation-'+field);assert.equal(input.tagName,'TEXTAREA');input.value=input.value.replace(/\r\n/g,'\n');input.pronunciationLoadedValue=input.value;}
await context.savePronunciationPanel();assert.equal(posts[0].data.names['A\r\nB'],'Ay\r\nBee');
row.querySelector('.pronunciation-spoken').value='Changed\nName';context.onPronunciationEdit();await context.savePronunciationPanel();assert.equal(posts[1].data.names['A\r\nB'],'Changed\nName');
''')

    def test_replacement_audition_sends_original_and_draft_rule_together(self):
        self.run_js(r'''
await context.loadPronunciationPanel();await context.previewPronunciationPanel();document.getElementById('pronunciation-line').value='0';document.getElementById('pronunciation-audition-original').value='Rom';document.getElementById('pronunciation-audition-spoken').value='Rohm~';let payload;
context.fetch=async(url,options)=>{payload=JSON.parse(options.body);return{ok:true,blob:async()=>({})};};await context.auditionPronunciation('spoken');assert.equal(payload.text,'Rom');assert.equal(payload.replacement,'Rohm~');
''')
