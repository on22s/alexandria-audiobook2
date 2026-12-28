from pathlib import Path
import subprocess
import tempfile
import unittest
from tests.frontend_source import build_frontend_js_dir

SOURCE=(build_frontend_js_dir() / 'app-core.js')
HARNESS=r'''
const assert=require('assert'),fs=require('fs'),vm=require('vm');const source=fs.readFileSync(process.argv[1],'utf8'),artifact=process.argv[2];
const marker=source.includes('const pendingChunkEdits =')?'const pendingChunkEdits =':'window.updateChunk =';
const edits=source.slice(source.indexOf('function renderChunkDeliveryNote('),source.indexOf('function ensureChunkRefresh('))
    +source.slice(source.indexOf(marker),source.indexOf('window.generateChunk ='));
const deliveryRefresh=source.includes('function finishRenderDeliveryRefresh(')
    ?source.slice(source.indexOf('function finishRenderDeliveryRefresh('),source.indexOf('function cacheChunkSnapshot(')):'';
const render=source.slice(source.indexOf('async function _runBatchRender('),source.indexOf("document.getElementById('btn-merge').addEventListener"));
const tick=()=>new Promise(resolve=>setImmediate(resolve));
function client(){
 const controls={text:'focused new line',speaker:'NEW SPEAKER',instruct:'gentle',pause_after:''};
 const row={dataset:{id:'7',uid:'row-7',bookToken:'book-token'},classList:{add(){}},querySelector:selector=>selector==='.badge'?{}:selector==='.d-flex'?{querySelector:()=>null}:selector==='.chunk-text'?{value:controls.text}:null,querySelectorAll:()=>Object.entries(controls).map(([field,value])=>({value,getAttribute:()=>`updateChunk(7, '${field}', this.value)`}))};
 const calls=[],errors=[],gates=[],gets=[],batches=[];let hold=true,fail=false,holdRead=false,readRelease;
 fs.writeFileSync(artifact,JSON.stringify([{id:7,uid:'row-7',text:'',speaker:'OLD',status:'pending'}]));
 const context={URLSearchParams,chunkRefreshPromise:null,currentBookFilename:'fixture-book',setTimeout(){},refreshDeliveryReview:async()=>null,invalidateEditorIntegrity(){},refreshEditorIntegrity:async()=>{},refreshRuntimeEstimate:async()=>{},window:{},document:{getElementById:()=>({style:{}}),querySelector:()=>row,querySelectorAll:selector=>selector==='#chunks-table-body tr[data-id]'?[row]:[]},console:{error(){},log(){}},showToast:error=>errors.push(error),showConfirm:async()=>true,cancelRender(){vm.runInContext("isRenderingAll=false",context);},_startPolling(){},loadChunks:async()=>{},runDriftCheck(){},API:{post:async(url,data)=>{
 calls.push({url,data:JSON.parse(JSON.stringify(data))});
 if(url.startsWith('/api/chunks/7?')){
  if(hold){await new Promise(resolve=>gates.push(resolve));}if(fail){throw new Error('fixture row write failed');}
  const rows=JSON.parse(fs.readFileSync(artifact));rows[0]={...rows[0],...data,status:'pending'};fs.writeFileSync(artifact,JSON.stringify(rows));return{};
 }
 batches.push({url,data:JSON.parse(JSON.stringify(data)),artifact:JSON.parse(fs.readFileSync(artifact))});return{total_chunks:1,workers:1};
 },get:async url=>{assert.strictEqual(url,'/api/chunks');gets.push(url);const snapshot=JSON.parse(fs.readFileSync(artifact));if(holdRead){await new Promise(resolve=>readRelease=resolve);holdRead=false;}return snapshot;}}};
 context.window=context;context.t=(key,english,values={})=>String(english).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(values,n)?String(values[n]):m);
context.joinUiSentences=(parts,locale)=>(Array.isArray(parts)?parts:[]).filter(part=>typeof part==='string'&&part.trim()!=='').map(part=>part.trim()).join(' ');context.formatUiSafetyText=context.t;context.getIntlUiLocale=()=> 'en';vm.createContext(context);vm.runInContext(source.slice(source.indexOf('function showActionError('),source.indexOf('function showConfirm(')),context);vm.runInContext('let isRenderingAll=false;let chunkSnapshotBookToken="book-token";let chunkSnapshotBook="fixture-book";let cachedChunks=[{id:7,uid:"row-7",text:"",speaker:"OLD",instruct:"",status:"pending"}];'+edits+deliveryRefresh+source.slice(source.indexOf('function captureChunkMutation('),source.indexOf('window.insertChunkAfter ='))+source.slice(source.indexOf('window.generateChunk ='),source.indexOf('window.cancelRender ='))+render,context);
 return{context,row,controls,calls,errors,gates,gets,batches,setHold:x=>hold=x,setFail:x=>fail=x,holdNextRead:()=>holdRead=true,releaseRead:()=>readRelease(),getReadRelease:()=>readRelease};
}
let finished=false;process.on('beforeExit',()=>assert(finished,'Editor barrier assertions must finish'));
function nativeSelect(markup){
 const options=Array.from(markup.matchAll(/<option value="([^"]*)"([^>]*)>([^<]*)<\/option>/g),match=>({value:match[1],textContent:match[3],selected:/\bselected\b/.test(match[2])}));
 const select={dataset:{voiceRoster:'speaker',rosterBook:'book-token'},options,selectedIndex:-1,
  getAttribute:()=>markup.match(/onchange="([^"]*)"/)[1],
  replaceChildren(fragment){this.options=fragment.children;this.selectedIndex=this.options.length?0:-1;}};
 select.selectedIndex=options.findLastIndex(option=>option.selected);
 if(select.selectedIndex<0&&options.length){select.selectedIndex=0;}
 Object.defineProperty(select,'value',{get(){return this.options[this.selectedIndex]?.value||'';},set(value){this.selectedIndex=this.options.findIndex(option=>option.value===value);}});
 return select;
}
function speakerClient(speaker,names=['ALICE','BOB']){
 const app=client();app.setHold(false);
 const saved={id:7,uid:'row-7',text:'',speaker,instruct:'',pause_after:null,status:'done',audio_path:'prior.wav'};
 fs.writeFileSync(artifact,JSON.stringify([saved]));vm.runInContext('cachedChunks='+JSON.stringify([saved]),app.context);
 Object.assign(app.controls,{text:'',speaker,instruct:'',pause_after:''});
 Object.assign(app.context,{escapeHtml:String,_voicesNames:names,_voiceRosterBookToken:'book-token',_voiceRosterFilename:'fixture-book'});
 app.context.document.createElement=()=>({value:'',textContent:''});
 app.context.document.getElementById=()=>null;
 app.context.document.createDocumentFragment=()=>({children:[],appendChild(option){this.children.push(option);}});
 vm.runInContext(source.slice(source.indexOf('// Voice roster dropdowns:'),source.indexOf('// End voice roster dropdowns.')),app.context);
 vm.runInContext(source.slice(source.indexOf('function buildSpeakerSelect('),source.indexOf('// Check if any audio')),app.context);
 const select=nativeSelect(app.context.buildSpeakerSelect(saved));
 const originalInputs=app.row.querySelectorAll;
 app.row.querySelectorAll=()=>originalInputs().filter(input=>!input.getAttribute().includes("'speaker'")).concat(select);
 return {...app,select};
}
'''

class EditorRenderBarrierTests(unittest.TestCase):
    def test_generated_blank_speaker_preserves_artifact_through_render_barrier(self):
        self.run_node(r'''
(async()=>{for(const names of [['ALICE','BOB'],[]]){
 const app=speakerClient('',names),before=fs.readFileSync(artifact,'utf8');
 await app.context.ensureEditorRenderSnapshot();
 assert.strictEqual(fs.readFileSync(artifact,'utf8'),before,'untouched blank speaker must not change persisted artifact');
 assert.strictEqual(app.calls.length,0);assert.strictEqual(app.select.value,'');
 assert(app.select.selectedIndex>=0,'blank must be a selected option, not an unmatched value');
 assert.match(app.select.options[app.select.selectedIndex].textContent,/speaker/i);
}finished=true;})().catch(error=>{console.error(error);process.exitCode=1;});
''')

    def test_generated_speaker_lazy_options_and_explicit_selection_pass_same_barrier(self):
        self.run_node(r'''
(async()=>{
 assert.strictEqual(nativeSelect('<select onchange="x"><option value="ALICE">ALICE</option></select>').value,'ALICE');
 const unmatched=nativeSelect('<select onchange="x"><option value="ALICE">ALICE</option></select>');unmatched.value='';assert.strictEqual(unmatched.selectedIndex,-1);
 for(const speaker of ['', 'ALICE', 'CUSTOM']){
  const app=speakerClient(speaker),before=fs.readFileSync(artifact,'utf8');
  app.context.ensureVoiceRosterOptions(app.select);
  assert.strictEqual(app.select.value,speaker);assert(app.select.selectedIndex>=0);
  await app.context.ensureEditorRenderSnapshot();assert.strictEqual(fs.readFileSync(artifact,'utf8'),before);assert.strictEqual(app.calls.length,0);
  app.select.value='BOB';assert(app.select.selectedIndex>=0);
  const handler=app.select.getAttribute('onchange');vm.runInContext('(function(){'+handler+'})',app.context).call(app.select);
  await app.context.ensureEditorRenderSnapshot();
  assert.strictEqual(JSON.parse(fs.readFileSync(artifact))[0].speaker,'BOB');assert.strictEqual(app.errors.length,0);
  const writes=app.calls.length;await app.context.ensureEditorRenderSnapshot();assert.strictEqual(app.calls.length,writes);
 }finished=true;
})().catch(error=>{console.error(error);process.exitCode=1;});
''')

    def test_gap_suggestion_confirms_without_rendering_and_refuses_book_switch(self):
        self.run_node(r'''
(async()=>{for(const scenario of ['apply','cancel','none','book','stale']){
 const a=client();a.setHold(false);const button={disabled:false};let confirms=0,posts=0,loads=0;
 const originalGet=a.context.API.get,originalPost=a.context.API.post;
 a.context.API.get=async url=>url.includes('/gap_suggestion?')?{pause_after:scenario==='none'?null:120,revision:'r'.repeat(64)}:originalGet(url);
 a.context.API.post=async(url,data)=>{if(!url.includes('/gap_suggestion?')){return originalPost(url,data);}
  posts++;assert(url.includes('expected_uid=row-7'));assert(url.includes('expected_book_token=book-token'));
  assert.equal(data.expected_revision,'r'.repeat(64));if(scenario==='stale'){throw Error('Gap context changed');}return {};};
 a.context.showConfirm=async text=>{confirms++;assert(text.includes('120 ms'));if(scenario==='book'){a.context.currentBookFilename='other';}return scenario!=='cancel';};
 a.context.loadChunks=async()=>loads++;
 await a.context.suggestChunkGap(7,button);
 assert.equal(button.disabled,false);assert.equal(confirms,scenario==='none'?0:1);
 assert.equal(posts,['apply','stale'].includes(scenario)?1:0);assert.equal(loads,scenario==='apply'?1:0);
 assert.equal(a.batches.length,0,'gap actions must never render speech');
 await a.context.API.post('/api/generate_batch',{indices:[7]});assert.equal(a.batches.length,1,'known render must reach the recorder');
 if(['book','stale'].includes(scenario)){assert(a.errors.length>0);}
}finished=true;})().catch(error=>{console.error(error);process.exitCode=1;});
''')

    def test_failed_row_save_reports_the_server_reason_and_names_failed_line(self):
        self.run_node(r'''
(async()=>{
 const a=client();a.setHold(false);a.setFail(true);
 await a.context.updateChunk(7,'text','bad edit');
 assert.equal(a.errors.length,1);
 assert(a.errors[0].includes('Could not save this line'),a.errors[0]);
 assert(a.errors[0].includes('fixture row write failed'),a.errors[0]);
 const summary=vm.runInContext('getEditorFailedEditsSummary()',a.context);
 assert(summary.includes('Line 8 failed to save'),summary);
 assert(summary.includes('fixture row write failed'),summary);
 a.setFail(false);
 await a.context.updateChunk(7,'text','corrected edit');
 assert.equal(vm.runInContext('getEditorFailedEditsSummary()',a.context),'');
 assert.equal(vm.runInContext('failedChunkEdits.size',a.context),0);
 finished=true;
})().catch(error=>{console.error(error);process.exitCode=1;});
''')

    def test_failed_row_save_badge_names_failure_instead_of_unsaved_edits(self):
        self.run_node(r'''
(async()=>{
 const a=client();a.setHold(false);a.setFail(true);
 const badge={textContent:'',className:''};
 a.context.document.getElementById=id=>id==='editor-integrity-badge'?badge:null;
 a.context.setUiMessage=(node,key,english,values)=>{node.textContent=a.context.t(key,english,typeof values==='function'?values():values);};
 a.context.pluralForm=()=>'many';
 vm.runInContext(source.slice(source.indexOf('let editorIntegrityView = 0;'),source.indexOf('async function refreshRuntimeEstimate(')),a.context);
 await a.context.updateChunk(7,'text','bad edit');
 await a.context.refreshEditorIntegrity();
 assert(badge.textContent.includes('failed to save'),badge.textContent);
 assert(!badge.textContent.includes('Save edits before checking source'),badge.textContent);
 assert.equal(badge.className,'badge bg-danger');
 vm.runInContext('failedChunkEdits.clear(); pendingChunkEdits.set(7, Promise.resolve())',a.context);
 await a.context.refreshEditorIntegrity();
 assert(badge.textContent.includes('Save edits before checking source'),badge.textContent);
 assert.equal(badge.className,'badge bg-secondary');
 finished=true;
})().catch(error=>{console.error(error);process.exitCode=1;});
''')

    def run_node(self,code):
        with tempfile.TemporaryDirectory() as tmp:
            result=subprocess.run(['node','-e',HARNESS+code,str(SOURCE),str(Path(tmp)/'chunks.json')],capture_output=True,text=True,timeout=15)
        self.assertEqual(0,result.returncode,result.stdout+result.stderr)

    def test_unchanged_native_textarea_line_endings_preserve_raw_text_and_delivery(self):
        self.run_node(r'''
(async()=>{for(const raw of ['First\r\nSecond','First\rSecond','First\nSecond']){
 const a=client();a.setHold(false);const saved={id:7,uid:'row-7',text:raw,instruct:raw,speaker:'OLD',pause_after:null,status:'done',audio_path:'prior.wav'};
 vm.runInContext('cachedChunks='+JSON.stringify([saved]),a.context);fs.writeFileSync(artifact,JSON.stringify([saved]));
 Object.assign(a.controls,{text:raw.replace(/\r\n?/g,'\n'),instruct:raw.replace(/\r\n?/g,'\n'),speaker:'OLD',pause_after:''});
 await a.context.ensureEditorRenderSnapshot();assert.strictEqual(a.calls.length,0,'unchanged snapshot must not write');assert.deepStrictEqual(JSON.parse(fs.readFileSync(artifact)),[saved]);
 await a.context.saveRowEdits(7);const posted=a.calls.at(-1).data;assert.strictEqual(posted.text,raw);assert.strictEqual(posted.instruct,raw);
 assert.strictEqual(JSON.parse(fs.readFileSync(artifact))[0].text,raw);
}finished=true;})().catch(error=>{console.error(error);process.exitCode=1;});
''')

    def test_real_text_edits_and_pending_reverts_keep_their_intended_line_endings(self):
        self.run_node(r'''
(async()=>{
 const a=client();const raw='First\r\nSecond',saved={id:7,uid:'row-7',text:raw,instruct:raw,speaker:'OLD'};
 vm.runInContext('cachedChunks='+JSON.stringify([saved]),a.context);fs.writeFileSync(artifact,JSON.stringify([saved]));
 Object.assign(a.controls,{text:'Edited\nSecond',instruct:raw.replace(/\r\n/g,'\n'),speaker:'OLD',pause_after:''});
 const save=a.context.saveRowEdits(7,true);await tick();assert.strictEqual(a.calls[0].data.text,'Edited\nSecond');assert(!Object.hasOwn(a.calls[0].data,'instruct'));a.gates.shift()();await save;
 // A queued actual edit followed by a visible revert must win over that edit.
 vm.runInContext('cachedChunks='+JSON.stringify([saved]),a.context);Object.assign(a.controls,{text:'First\nSecond'});
 const earlier=a.context.updateChunk(7,'text','Earlier edit');const snapshot=a.context.ensureEditorRenderSnapshot();await tick();a.gates.shift()();await tick();a.gates.shift()();await Promise.all([earlier,snapshot]);
 assert.strictEqual(JSON.parse(fs.readFileSync(artifact))[0].text,raw);assert.strictEqual(a.calls.at(-1).data.text,raw);
 finished=true;
})().catch(error=>{console.error(error);process.exitCode=1;});
''')

    def test_both_render_buttons_serialize_rows_and_include_focused_uncommitted_controls(self):
        self.run_node(r'''
(async()=>{for(const button of ['renderAll','renderBatchFast']){
 const a=client();const first=a.context.updateChunk(7,'text','earlier line');const second=a.context.updateChunk(7,'speaker','EARLIER SPEAKER');const rendering=a.context[button]();await tick();
 assert.strictEqual(a.gets.length,0,'render must not read server snapshot before pending writes');assert.strictEqual(a.batches.length,0);assert.strictEqual(a.gates.length,1,'same row requests must be serialized');
 a.gates.shift()();await tick();assert.strictEqual(a.gets.length,0);assert.strictEqual(a.gates.length,1);a.gates.shift()();await tick();assert.strictEqual(a.gets.length,0);assert.strictEqual(a.gates.length,1);a.gates.shift()();await Promise.all([first,second,rendering]);
 assert.strictEqual(a.batches.length,1);
 const {batch_token,...selection}=a.batches[0].data;assert.match(batch_token,/^[0-9a-f]{32}$/);
 assert.deepStrictEqual(selection,{indices:[7],expected_book_token:'book-token',expected_uids:['row-7']});assert.strictEqual(a.batches[0].artifact[0].text,'focused new line');assert.strictEqual(a.batches[0].artifact[0].speaker,'NEW SPEAKER');assert.strictEqual(a.batches[0].artifact[0].pause_after,null);assert.strictEqual(a.errors.length,0);
}finished=true;})().catch(error=>{console.error(error);process.exitCode=1;});
''')

    def test_failed_row_save_aborts_render_and_successful_retry_uses_latest_artifact(self):
        self.run_node(r'''
(async()=>{const a=client();a.setHold(false);a.setFail(true);await a.context.renderAll();assert.strictEqual(a.gets.length,0);assert.strictEqual(a.batches.length,0);assert(a.errors.some(e=>e.includes('row write failed')));assert.strictEqual(JSON.parse(fs.readFileSync(artifact))[0].text,'');
 a.setFail(false);a.controls.text='corrected after failure';await a.context.renderAll();assert.strictEqual(a.batches.length,1);assert.strictEqual(a.batches[0].artifact[0].text,'corrected after failure');finished=true;})().catch(error=>{console.error(error);process.exitCode=1;});
''')

    def test_edits_during_snapshot_and_confirmation_are_flushed_and_resnapshotted(self):
        self.run_node(r'''
(async()=>{const a=client();a.setHold(false);a.holdNextRead();const rendering=a.context.renderBatchFast();await tick();assert(a.getReadRelease());a.controls.text='typed during GET';await a.context.updateChunk(7,'text',a.controls.text);a.releaseRead();await rendering;assert.strictEqual(a.gets.length,2);assert.strictEqual(a.batches[0].artifact[0].text,'typed during GET');
 const b=client();b.setHold(false);b.context.showConfirm=async()=>{b.controls.text='typed during confirm';b.controls.speaker='CONFIRMED SPEAKER';return true;};await b.context.renderAll(true);assert.strictEqual(b.gets.length,2);assert.strictEqual(b.batches[0].artifact[0].text,'typed during confirm');assert.strictEqual(b.batches[0].artifact[0].speaker,'CONFIRMED SPEAKER');finished=true;})().catch(error=>{console.error(error);process.exitCode=1;});
''')

    def test_unchanged_controls_do_not_overwrite_other_client_and_pending_revert_is_saved(self):
        self.run_node(r'''
(async()=>{const a=client();a.setHold(false);Object.assign(a.controls,{text:'',speaker:'OLD',instruct:'',pause_after:''});fs.writeFileSync(artifact,JSON.stringify([{id:7,uid:'row-7',text:'other client changed source',speaker:'REMOTE',status:'pending'}]));await a.context.renderAll();assert.strictEqual(a.calls.filter(call=>call.url.startsWith('/api/chunks/7?')).length,0);assert.strictEqual(a.batches[0].artifact[0].text,'other client changed source');assert.strictEqual(a.batches[0].artifact[0].speaker,'REMOTE');
 const b=client();Object.assign(b.controls,{text:'',speaker:'OLD',instruct:'',pause_after:''});const earlier=b.context.updateChunk(7,'text','pending earlier edit');const render=b.context.renderAll();await tick();b.gates.shift()();await tick();assert.strictEqual(b.gates.length,1);b.gates.shift()();await Promise.all([earlier,render]);assert.strictEqual(JSON.parse(fs.readFileSync(artifact))[0].text,'');assert.strictEqual(b.batches.length,0);finished=true;})().catch(error=>{console.error(error);process.exitCode=1;});
''')

    def test_queued_edits_keep_captured_row_and_book_identity(self):
        self.run_node(r'''
(async()=>{const a=client();const first=a.context.applyChunkEdits(7,{text:'first'});
const second=a.context.applyChunkEdits(7,{text:'queued draft'});await tick();
a.row.dataset.uid='replacement';a.row.dataset.bookToken='new-book';
vm.runInContext('chunkSnapshotBookToken="new-book";cachedChunks=[{id:7,uid:"replacement",text:"preserve replacement"}];',a.context);
a.gates.shift()();await tick();assert.strictEqual(a.gates.length,1);
const query=new URL(a.calls[1].url,'http://fixture').searchParams;
assert.strictEqual(query.get('expected_uid'),'row-7');assert.strictEqual(query.get('expected_book_token'),'book-token');
a.gates.shift()();await Promise.all([first,second]);
assert.strictEqual(vm.runInContext('cachedChunks[0].text',a.context),'preserve replacement');
finished=true;})().catch(error=>{console.error(error);process.exitCode=1;});
''')

    def test_batch_and_single_render_refuse_book_change_during_pending_edits_or_refresh(self):
        self.run_node(r'''
(async()=>{for(const button of ['renderAll','renderBatchFast']){for(const change of ['filename','generation']){
 const a=client();a.setHold(false);a.holdNextRead();const rendering=a.context[button]();await tick();assert(a.getReadRelease());
 if(change==='filename'){a.context.currentBookFilename='another-book';}else{vm.runInContext('chunkSnapshotBookToken="replacement-token";',a.context);}
 a.releaseRead();await rendering;assert.strictEqual(a.batches.length,0);assert(a.errors.some(error=>/book changed/i.test(error)),a.errors);
}}
for(const change of ['filename','generation']){
 const a=client();const rendering=a.context.generateChunk(7);await tick();assert.strictEqual(a.gates.length,1);
 if(change==='filename'){a.context.currentBookFilename='another-book';}else{vm.runInContext('chunkSnapshotBookToken="replacement-token";',a.context);}
 a.gates.shift()();await rendering;assert.strictEqual(a.batches.length,0);assert(a.errors.some(error=>/book changed/i.test(error)),a.errors);
}
const a=client();a.setHold(false);await a.context.generateChunk(7);assert.strictEqual(a.batches.length,1);
const query=new URL(a.batches[0].url,'http://fixture').searchParams;
assert.strictEqual(query.get('expected_book_token'),'book-token');assert.strictEqual(query.get('expected_uid'),'row-7');
finished=true;})().catch(error=>{console.error(error);process.exitCode=1;});
''')
