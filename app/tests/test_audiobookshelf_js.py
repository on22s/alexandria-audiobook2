"""Audiobookshelf panel handlers: reset, preview gating, key clearing (#1727)."""
from pathlib import Path
import subprocess
import unittest

# A fresh panel context per case: the module's saved-config state is per page,
# so every restoring test needs its own copy of the real script. The <select>
# model matches Chrome: replaceChildren clears the value and the first appended
# option is selected, and assigning an id that is not listed deselects.
_HARNESS = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert'),path=require('path');
const source=fs.readFileSync(process.argv[1],'utf8');
const panelHtml=fs.readFileSync(path.join(path.dirname(process.argv[1]),'..','index.html'),'utf8');
const SELECTS=new Set(['abs-library','abs-folder','abs-export-format']);
function inlineHandler(id,event){
  const tag=(panelHtml.match(new RegExp('<[^>]*\\bid="'+id+'"[^>]*>'))||[])[0]||'';
  const found=tag.match(new RegExp('\\b'+event+'="([^"]*)"'));
  return found?found[1]:null;
}
function makeContext(){
  const calls=[];
  const elements={};
  const plain=()=>({style:{},textContent:'',value:'',checked:false,disabled:false,children:[],
    replaceChildren(){this.children=[];this.value='';},appendChild(child){this.children.push(child);}});
  const select=()=>{
    const element=plain();
    let selectedIndex=-1;
    Object.defineProperty(element,'value',{
      get(){return selectedIndex<0?'':String(element.children[selectedIndex].value);},
      set(next){const text=next===null||next===undefined?'':String(next);
        selectedIndex=element.children.findIndex(child=>String(child.value)===text);},
    });
    element.replaceChildren=function(){this.children=[];selectedIndex=-1;};
    element.appendChild=function(child){this.children.push(child);if(selectedIndex<0){selectedIndex=0;}};
    return element;
  };
  const mk=id=>SELECTS.has(id)?select():plain();
  const el=id=>elements[id]||(elements[id]=mk(id));
  const ctx={document:{getElementById:el,createElement:()=>plain()},console:{error(){}},
    chunkSnapshotBookToken:'a'.repeat(64),showActionError(){},setInterval:()=>0,clearInterval:()=>{},
    API:{get:null,post:async(url)=>{throw new Error('unexpected POST '+url);}}};
  vm.createContext(ctx);
  Object.assign(ctx,{t:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),formatUiSafetyText:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),tSafety:()=>({primary:'',secondary:null}),renderUiSafety:(target,k,e,v={})=>{target.textContent=String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m);},getIntlUiLocale:()=> 'en'});
  vm.runInContext(source,ctx);
  function type(id,next){
    el(id).value=next;
    const handler=inlineHandler(id,'oninput');
    if(handler){vm.runInContext(handler,ctx);}
  }
  function change(id,next){
    el(id).value=next;
    const handler=inlineHandler(id,'onchange');
    if(handler){vm.runInContext(handler,ctx);}
  }
  return {calls,el,ctx,type,change};
}
function startupReset(h){
  // The app runs this at every page load (loadConfig -> applyCurrentBookFilename
  // -> resetAbsPreview), so #abs-status is never empty when the panel opens.
  h.ctx.resetAbsPreview();
  return h.el('abs-status').textContent;
}
'''

# A panel ready to send whose delivery-list replies wait for answerLists(), so
# a case can look at the status line before and after the list lands (#4361).
_DELIVERY_PANEL = r'''
const tick=()=>new Promise(resolve=>setImmediate(resolve));
function makeDeliveryPanel(){
  const h=makeContext();
  h.status=h.el('abs-status');
  h.status.dataset={};
  h.lists=[];
  h.el('abs-library').appendChild({value:'lib_1'});
  h.el('abs-folder').appendChild({value:'fol_1'});
  h.el('abs-export-format').appendChild({value:'cloned_audiobook.mp3'});
  h.el('abs-title').value='Book';
  h.ctx.showConfirm=async()=>true;
  h.ctx.API.get=url=>{
    assert.ok(url.startsWith('/api/abs/deliveries?'),'unexpected GET '+url);
    return new Promise(resolve=>{h.lists.push(resolve);});
  };
  h.answerLists=async deliveries=>{
    for(const resolve of h.lists.splice(0)){resolve({deliveries});}
    await tick();
  };
  // Run one action; whilePending runs after its request leaves, before the reply.
  h.run=async(action,reply,whilePending)=>{
    const paths={send:'/api/abs/send',verify:'/api/abs/reconcile',abandon:'/api/abs/discard'};
    let settle=null;
    h.ctx.API.post=url=>{
      if(url==='/api/abs/preview'){return Promise.resolve({preview_id:'p1',output_bytes:100,sha256:'s'});}
      assert.strictEqual(url,paths[action]);
      return new Promise((resolve,reject)=>{settle=()=>reply instanceof Error?reject(reply):resolve(reply);});
    };
    if(action==='send'){
      await h.ctx.previewAbsSend();
      h.el('abs-right-to-share').checked=true;
      h.ctx.updateAbsSendEnabled();
    }
    const pending=action==='send'?h.ctx.sendAbsExport():action==='verify'?h.ctx.reconcileAbsDelivery('d1'):h.ctx.discardAbsDelivery('d1');
    await tick();
    if(whilePending){whilePending();}
    settle();
    await pending;
  };
  return h;
}
'''



class AudiobookshelfJsTests(unittest.TestCase):
    def _run(self, script):
        source = Path(__file__).parent.parent / 'static/js/app-audiobookshelf.js'
        result = subprocess.run(['node', '-e', script, str(source)],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(0, result.returncode,
                         msg=f'node failed: {result.stderr}\n{result.stdout}')
        self.assertEqual('ok', result.stdout.strip(),
                         msg=f'node exited without completing test: {result.stderr}\n{result.stdout}')

    def test_reset_and_preview_gate(self):
        self._run(r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[1],'utf8');
const elements={};
const el=id=>elements[id]||(elements[id]={style:{},textContent:'',value:'',checked:false,disabled:false,
  replaceChildren(){this.children=[];},appendChild(child){(this.children=this.children||[]).push(child);},
  children:[]});
const calls=[];
const ctx={document:{getElementById:el},console:{error(){}},chunkSnapshotBookToken:'a'.repeat(64),
  showActionError(){},setInterval:(fn,ms)=>0,clearInterval:()=>{},API:{get:async url=>{calls.push(['GET',url]);return{deliveries:[]};},
    post:async (url,body)=>{calls.push(['POST',url,body]);
      if(url==='/api/abs/preview'){return{preview_id:'p1',book_token:'a'.repeat(64),export_file:'cloned_audiobook.mp3',
        base_url:'http://abs.test:13378',library_id:'lib_1',folder_id:'fol_1',title:'Test Book',author:'Test Author',series:'',
        sha256:'s',output_bytes:42,input_revision:'r'};}
      throw new Error('unexpected '+url);}}};
vm.createContext(ctx);
Object.assign(ctx,{t:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),formatUiSafetyText:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),tSafety:()=>({primary:'',secondary:null}),renderUiSafety:(target,k,e,v={})=>{target.textContent=String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m);},getIntlUiLocale:()=> 'en'});
vm.runInContext(source,ctx);
(async()=>{
el('abs-library').value='lib_1';el('abs-folder').value='fol_1';el('abs-title').value='Test Book';
await ctx.previewAbsSend();
assert.ok(el('abs-preview-out').textContent.startsWith('Server: http://abs.test:13378'),'preview shows server');
assert.ok(el('abs-preview-out').textContent.includes('Destination: library lib_1'),'exact preview destination');
assert.ok(el('abs-preview-out').textContent.includes('SHA-256: s'),'preview shows SHA');
assert.strictEqual(el('abs-send-btn').disabled,true,'send disabled without right-to-share');
const html=fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'..','index.html'),'utf8');
const checkbox=html.match(/<input\b[^>]*id="abs-right-to-share"[^>]*>/)[0];
const changeHandler=checkbox.match(/onchange="([^"]+)"/)[1];
el('abs-right-to-share').checked=true;vm.runInContext(changeHandler,ctx);
assert.strictEqual(el('abs-send-btn').disabled,false,'send enabled after confirmation');
ctx.resetAbsPreview();
assert.strictEqual(el('abs-send-btn').disabled,true,'any change invalidates the preview');
assert.strictEqual(el('abs-preview-out').textContent,'');
assert.strictEqual(el('abs-right-to-share').checked,false,'identity change requires rights confirmation again');
assert.match(el('abs-status').textContent,/Preview cleared/);
assert.strictEqual(calls.length,1,'preview is the only network call and it carries no upload');
assert.strictEqual(calls[0][0],'POST');assert.strictEqual(calls[0][1],'/api/abs/preview');
assert.strictEqual(calls[0][2].title,'Test Book');
let resolvePreview;
ctx.API.post=()=>new Promise(resolve=>{resolvePreview=resolve;});
const pending=ctx.previewAbsSend();
ctx.resetAbsPreview();
resolvePreview({preview_id:'stale',output_bytes:42});await pending;
el('abs-right-to-share').checked=true;vm.runInContext(changeHandler,ctx);
assert.strictEqual(el('abs-send-btn').disabled,true,'stale preview response cannot enable sending after reset');
assert.strictEqual(el('abs-preview-out').textContent,'','stale response must not restore the preview');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_save_config_clears_key_field(self):
        self._run(r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[1],'utf8');
const elements={};
const el=id=>elements[id]||(elements[id]={style:{},textContent:'',value:'',checked:false,disabled:false,
  replaceChildren(){this.children=[];},appendChild(child){(this.children=this.children||[]).push(child);},
  children:[]});
el('abs-server-url').value='http://abs.test:13378';
el('abs-api-key').value='the-secret-key';
el('abs-library').value='lib_1';el('abs-folder').value='fol_1';
let posted=null;
const ctx={document:{getElementById:el},console:{error(){}},chunkSnapshotBookToken:'a'.repeat(64),
  showActionError(){},API:{get:async()=>{throw new Error('unexpected GET');},
    post:async (url,body)=>{posted={url,body};return{base_url:'http://abs.test:13378',has_key:true,key_store:'OS credential store'};}}};
vm.createContext(ctx);
Object.assign(ctx,{t:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),formatUiSafetyText:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),tSafety:()=>({primary:'',secondary:null}),renderUiSafety:(target,k,e,v={})=>{target.textContent=String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m);},getIntlUiLocale:()=> 'en'});
vm.runInContext(source,ctx);
(async()=>{
await ctx.saveAbsConfig();
assert.strictEqual(posted.url,'/api/abs/config');
assert.strictEqual(posted.body.api_key,'the-secret-key');
assert.strictEqual(el('abs-api-key').value,'','key cleared from the field after save');
assert.match(el('abs-status').textContent,/stored/);
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_libraries_fill_selects(self):        self._run(r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[1],'utf8');
const elements={};
const mk=()=>({style:{},textContent:'',value:'',checked:false,disabled:false,children:[],
  replaceChildren(){this.children=[];},appendChild(child){this.children.push(child);}});
const el=id=>elements[id]||(elements[id]=mk());
el('abs-server-url').value='http://abs.test:13378';
let seenUrl=null;
const ctx={document:{getElementById:el,createElement:()=>mk()},console:{error(){}},chunkSnapshotBookToken:'a'.repeat(64),
  showActionError(){},API:{get:async url=>{seenUrl=url;return{libraries:[
    {id:'lib_1',name:'Main',folders:[{id:'fol_1',fullPath:'/books'},{id:'fol_2',fullPath:'/more'}]},
    {id:'lib_2',name:'Pods',folders:[{id:'fol_3',fullPath:'/pods'}]}]};},
    post:async()=>{throw new Error('unexpected POST');}}};
vm.createContext(ctx);
Object.assign(ctx,{t:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),formatUiSafetyText:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),tSafety:()=>({primary:'',secondary:null}),renderUiSafety:(target,k,e,v={})=>{target.textContent=String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m);},getIntlUiLocale:()=> 'en'});
vm.runInContext(source,ctx);
(async()=>{
await ctx.loadAbsLibraries();
assert.ok(seenUrl.startsWith('/api/abs/libraries?base_url=http%3A%2F%2Fabs.test%3A13378'));
assert.strictEqual(el('abs-library').children.length,2);
el('abs-library').value='lib_1';ctx.fillAbsFolders();
assert.strictEqual(el('abs-folder').children.length,2);
el('abs-library').value='lib_2';ctx.fillAbsFolders();
assert.strictEqual(el('abs-folder').children.length,1);
assert.match(el('abs-status').textContent,/Loaded 2 libraries/);
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_send_cancel_progress_survives_reset(self):
        self._run(r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[1],'utf8');
const elements={};
const el=id=>elements[id]||(elements[id]={style:{},textContent:'',value:'',checked:false,disabled:false,
  replaceChildren(){this.children=[];},appendChild(child){(this.children=this.children||[]).push(child);},
  children:[]});
el('abs-server-url').value='http://abs.test:13378';
el('abs-library').value='lib_1';el('abs-folder').value='fol_1';el('abs-title').value='Test Book';
el('abs-export-format').value='cloned_audiobook.mp3';
let resolveSend=null;
let sentBody=null;
let cancelBody=null;
let pollFn=null;
let timerCleared=false;
const ctx={document:{getElementById:el,createElement:()=>({style:{},textContent:'',className:'',children:[],appendChild(c){this.children.push(c);}})},
  console:{error(){}},chunkSnapshotBookToken:'a'.repeat(64),showActionError(){},
  setInterval:(fn,ms)=>{pollFn=fn;return 1;},clearInterval:()=>{timerCleared=true;},
  API:{get:async url=>{
    if(url.startsWith('/api/abs/progress')){return{progress:{sent:50,total:100}};}
    if(url.startsWith('/api/abs/deliveries')){return{deliveries:[]};}
    throw new Error('unexpected GET '+url);},
    post:async (url,body)=>{
    if(url==='/api/abs/preview'){return{preview_id:'p1',book_token:'a'.repeat(64),export_file:'cloned_audiobook.mp3',
      base_url:'http://abs.test:13378',library_id:'lib_1',folder_id:'fol_1',title:'Test Book',author:'',series:'',
      sha256:'abc',output_bytes:100,input_revision:'r'};}
    if(url==='/api/abs/send'){sentBody=body;return new Promise(res=>{resolveSend=()=>res(
      {status:'unknown',verification_pending:true,upload_accepted_at:123,verification_note:'Upload accepted by the server (HTTP 200); delivery is not yet verified.',
       export_file:'cloned_audiobook.mp3',title:'Test Book',output_bytes:100,sha256:'abc'});});}
    if(url==='/api/abs/cancel'){cancelBody=body;return{preview_id:body.preview_id,cancelling:true};}
    throw new Error('unexpected POST '+url);}}};
vm.createContext(ctx);
Object.assign(ctx,{t:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),formatUiSafetyText:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),tSafety:()=>({primary:'',secondary:null}),renderUiSafety:(target,k,e,v={})=>{target.textContent=String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m);},getIntlUiLocale:()=> 'en'});
vm.runInContext(source,ctx);
(async()=>{
await ctx.previewAbsSend();
el('abs-right-to-share').checked=true;ctx.updateAbsSendEnabled();
const pending=ctx.sendAbsExport();
if(pollFn){await pollFn();}
assert.match(el('abs-progress').textContent,/50 \/ 100/,'progress polls and renders during send');
ctx.resetAbsPreview();
await ctx.cancelAbsSend();
assert.ok(cancelBody&&cancelBody.preview_id==='p1','cancel uses the original preview id after reset');
assert.strictEqual(sentBody.acknowledge_unknown,false,'acknowledgement never overrides unknown');
assert.strictEqual(sentBody.right_to_share,true);
assert.strictEqual(sentBody.base_url,'http://abs.test:13378','exact preview server sent');
resolveSend();await pending;
assert.strictEqual(el('abs-status').textContent,'Cancel requested. If the server already received the bytes, the outcome stays unknown until you verify delivery.',
  'stale completion does not overwrite the new book context (ledger still records the bound outcome server-side)');
assert.ok(timerCleared,'progress interval cleared after send');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_stale_deliveries_ignored_and_unknown_stays_unknown(self):
        self._run(r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[1],'utf8');
const elements={};
const el=id=>elements[id]||(elements[id]={style:{},textContent:'',value:'',checked:false,disabled:false,
  replaceChildren(){this.children=[];},appendChild(child){(this.children=this.children||[]).push(child);},
  children:[]});
let resolveStale=null;
let staleMode=true;
const unknownEntry={id:'d1',export_file:'cloned_audiobook.mp3',title:'Test Book',status:'unknown',
  output_bytes:100,sha256:'s',reconciliation:'candidate only'};
const ctx={document:{getElementById:el,createElement:()=>({style:{},textContent:'',className:'',children:[],
  appendChild(c){this.children.push(c);}})},
  console:{error(){}},chunkSnapshotBookToken:'a'.repeat(64),showActionError(){},
  setInterval:()=>0,clearInterval:()=>{},
  API:{get:async url=>{
    if(url.startsWith('/api/abs/deliveries')){
      if(staleMode){return new Promise(res=>{resolveStale=()=>res({deliveries:[unknownEntry]});});}
      return{deliveries:[unknownEntry]};}
    throw new Error('unexpected GET '+url);},
    post:async (url,body)=>{
    if(url==='/api/abs/reconcile'){assert.strictEqual(body.delivery_id,'d1');return{status:'unknown',reconciliation:'candidate only'};}
    throw new Error('unexpected POST '+url);}}};
vm.createContext(ctx);
Object.assign(ctx,{t:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),formatUiSafetyText:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),tSafety:()=>({primary:'',secondary:null}),renderUiSafety:(target,k,e,v={})=>{target.textContent=String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m);},getIntlUiLocale:()=> 'en'});
vm.runInContext(source,ctx);
(async()=>{
const first=ctx.loadAbsDeliveries();
ctx.resetAbsPreview();
el('abs-status').textContent='cleared-after-reset';
resolveStale();await first;
assert.strictEqual(el('abs-status').textContent,'cleared-after-reset','stale deliveries response ignored after reset');
staleMode=false;
await ctx.loadAbsDeliveries();
assert.strictEqual(el('abs-deliveries').children.length,1,'one unknown delivery rendered');
const row=el('abs-deliveries').children[0];
assert.ok(row.children.some(child=>child.textContent==='Verify delivery'),'unknown offers verify delivery');
await ctx.reconcileAbsDelivery('d1');
assert.match(el('abs-status').textContent,/Still unknown/);
assert.match(el('abs-status').textContent,/Byte verification/);
assert.ok(!/Reconciled as delivered/.test(el('abs-status').textContent),'never claims reconciled-delivered on candidate evidence');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_reconcile_sent_renders_byte_verified(self):
        self._run(r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[1],'utf8');
const elements={};
const el=id=>elements[id]||(elements[id]={style:{},textContent:'',value:'',checked:false,disabled:false,
  replaceChildren(){this.children=[];},appendChild(child){(this.children=this.children||[]).push(child);},
  children:[]});
const ctx={document:{getElementById:el,createElement:()=>({style:{},textContent:'',className:'',children:[],
  appendChild(c){this.children.push(c);}})},
  console:{error(){}},chunkSnapshotBookToken:'a'.repeat(64),showActionError(){},
  setInterval:()=>0,clearInterval:()=>{},
  API:{get:async url=>{
    if(url.startsWith('/api/abs/deliveries')){return{deliveries:[{id:'d1',export_file:'cloned_audiobook.mp3',title:'Test Book',status:'sent',output_bytes:100,sha256:'s',reconciliation:'verified by raw bytes'}]};}
    throw new Error('unexpected GET '+url);},
    post:async (url,body)=>{
    if(url==='/api/abs/reconcile'){return{status:'sent',reconciliation:'verified by raw bytes'};}
    throw new Error('unexpected POST '+url);}}};
vm.createContext(ctx);
Object.assign(ctx,{t:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),formatUiSafetyText:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),tSafety:()=>({primary:'',secondary:null}),renderUiSafety:(target,k,e,v={})=>{target.textContent=String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m);},getIntlUiLocale:()=> 'en'});
vm.runInContext(source,ctx);
(async()=>{
await ctx.loadAbsDeliveries();
const row=el('abs-deliveries').children[0];
assert.ok(!row.children.some(child=>child.textContent==='Verify delivery'),'sent offers no verify');
assert.ok(row.children[0].textContent.includes('Delivered — file bytes verified'),'sent row reads verified, not raw status');
await ctx.reconcileAbsDelivery('d1');
assert.match(el('abs-status').textContent,/Delivered — file bytes verified/);
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_send_accepted_shows_verify_then_verified_delivered(self):
        self._run(r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[1],'utf8');
const elements={};
const el=id=>elements[id]||(elements[id]={style:{},textContent:'',value:'',checked:false,disabled:false,
  replaceChildren(){this.children=[];},appendChild(child){(this.children=this.children||[]).push(child);},
  children:[]});
el('abs-server-url').value='http://abs.test:13378';
el('abs-library').value='lib_1';el('abs-folder').value='fol_1';el('abs-title').value='Test Book';
el('abs-export-format').value='cloned_audiobook.mp3';
const acceptedEntry={id:'d1',status:'unknown',verification_pending:true,upload_accepted_at:123,
  verification_note:'Upload accepted by the server (HTTP 200); delivery is not yet verified.',
  export_file:'cloned_audiobook.mp3',title:'Test Book',output_bytes:100,sha256:'abc'};
let deliveries=[acceptedEntry];
const ctx={document:{getElementById:el,createElement:()=>({style:{},textContent:'',className:'',children:[],
  appendChild(c){this.children.push(c);}})},
  console:{error(){}},chunkSnapshotBookToken:'a'.repeat(64),showActionError(){},
  setInterval:()=>0,clearInterval:()=>{},
  API:{get:async url=>{
    if(url.startsWith('/api/abs/progress')){return{progress:null};}
    if(url.startsWith('/api/abs/deliveries')){return{deliveries};}
    throw new Error('unexpected GET '+url);},
    post:async (url,body)=>{
    if(url==='/api/abs/preview'){return{preview_id:'p1',book_token:'a'.repeat(64),export_file:'cloned_audiobook.mp3',
      base_url:'http://abs.test:13378',library_id:'lib_1',folder_id:'fol_1',title:'Test Book',author:'',series:'',
      sha256:'abc',output_bytes:100,input_revision:'r'};}
    if(url==='/api/abs/send'){return acceptedEntry;}
    if(url==='/api/abs/reconcile'){assert.strictEqual(body.delivery_id,'d1');return{status:'sent',verification_pending:false,reconciliation:'verified by raw bytes'};}
    throw new Error('unexpected POST '+url);}}};
vm.createContext(ctx);
Object.assign(ctx,{t:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),formatUiSafetyText:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),tSafety:()=>({primary:'',secondary:null}),renderUiSafety:(target,k,e,v={})=>{target.textContent=String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m);},getIntlUiLocale:()=> 'en'});
vm.runInContext(source,ctx);
(async()=>{
await ctx.previewAbsSend();
el('abs-right-to-share').checked=true;ctx.updateAbsSendEnabled();
await ctx.sendAbsExport();
assert.match(el('abs-status').textContent,/Upload accepted; verify delivery/,'accepted send reads upload accepted, not delivered');
assert.ok(!/Delivered/.test(el('abs-status').textContent),'accepted send never claims delivered');
await ctx.loadAbsDeliveries();
const row=el('abs-deliveries').children[0];
assert.ok(row.children[0].textContent.includes('Upload accepted; verify delivery'),'deliveries row shows accepted label, not raw unknown');
assert.ok(row.children.some(child=>child.textContent==='Verify delivery'),'accepted row offers Verify delivery');
assert.ok(row.children.some(child=>child.textContent.includes('not yet verified')),'verification note rendered');
await ctx.reconcileAbsDelivery('d1');
assert.match(el('abs-status').textContent,/Delivered — file bytes verified/,'verified reconcile reads delivered verified');
assert.ok(!/Upload accepted/.test(el('abs-status').textContent),'verified status no longer reads accepted');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_refused_send_shows_refusal_message(self):
        self._run(r"""
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[1],'utf8');
const elements={};
const el=id=>elements[id]||(elements[id]={style:{},textContent:'',value:'',checked:false,disabled:false,
  replaceChildren(){this.children=[];},appendChild(child){(this.children=this.children||[]).push(child);},
  children:[]});
const actionErrors=[];
const safetyKeys=[];
const ctx={document:{getElementById:el},console:{error(){}},chunkSnapshotBookToken:'a'.repeat(64),
  showActionError(title){actionErrors.push(title);},setInterval:()=>0,clearInterval:()=>{},
  API:{get:async url=>{if(url.startsWith('/api/abs/progress')){return{progress:null};}
    if(url.startsWith('/api/abs/deliveries')){return{deliveries:[]};}
    throw new Error('unexpected GET '+url);},
    post:async (url,body)=>{
      if(url==='/api/abs/preview'){return{preview_id:'p1',book_token:'a'.repeat(64),export_file:'cloned_audiobook.mp3',
        base_url:'http://abs.test:13378',library_id:'lib_1',folder_id:'fol_1',title:'Test Book',author:'',series:'',
        sha256:'abc',output_bytes:100,input_revision:'r'};}
      if(url==='/api/abs/send'){throw new Error('403 Forbidden');}
      throw new Error('unexpected POST '+url);}}};
vm.createContext(ctx);
Object.assign(ctx,{t:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),formatUiSafetyText:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),tSafety:()=>({primary:'',secondary:null}),renderUiSafety:(target,k,e,v={})=>{safetyKeys.push(k);target.textContent=String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m);},getIntlUiLocale:()=> 'en'});
vm.runInContext(source,ctx);
el('abs-server-url').value='http://abs.test:13378';
el('abs-library').value='lib_1';el('abs-folder').value='fol_1';el('abs-title').value='Test Book';
el('abs-export-format').value='cloned_audiobook.mp3';
el('abs-author').value='';el('abs-series').value='';
(async()=>{
await ctx.previewAbsSend();
el('abs-right-to-share').checked=true;ctx.updateAbsSendEnabled();
await ctx.sendAbsExport();
assert.match(el('abs-status').textContent,/Send refused/,'refused send status is shown');
assert.ok(!/Sending/.test(el('abs-status').textContent),'status does not stay on Sending');
assert.strictEqual(safetyKeys[safetyKeys.length-1],'safety.abs.send-refused','refusal uses its catalog key');
assert.deepStrictEqual(actionErrors,['Send refused'],'error toast is shown once');
assert.strictEqual(el('abs-send-btn').disabled,true,'send stays disabled after refusal');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
""")

    def test_discard_button_only_on_unknown_and_declined_confirm_sends_nothing(self):
        self._run(r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[1],'utf8');
const elements={};
const mk=()=>({style:{},textContent:'',value:'',checked:false,disabled:false,className:'',children:[],
  replaceChildren(){this.children=[];},appendChild(child){this.children.push(child);}});
const el=id=>elements[id]||(elements[id]=mk());
const entries=[
  {id:'d1',export_file:'cloned_audiobook.mp3',title:'Test Book',status:'unknown',output_bytes:100,sha256:'s'},
  {id:'d2',export_file:'cloned_audiobook.mp3',title:'Test Book',status:'sent',output_bytes:100,sha256:'s'},
  {id:'d3',export_file:'cloned_audiobook.mp3',title:'Test Book',status:'failed',output_bytes:100,sha256:'s'},
  {id:'d4',export_file:'cloned_audiobook.mp3',title:'Test Book',status:'in_flight',output_bytes:100,sha256:'s'},
  {id:'d5',export_file:'cloned_audiobook.mp3',title:'Test Book',status:'failed',output_bytes:100,sha256:'s',
   discarded_at:1,discarded_note:'Abandoned by the user after an unknown outcome.',
   verification_note:'Upload accepted by the server (HTTP 200); resend stays blocked.',
   reconciliation:'The status REMAINS unknown and resend stays blocked.'}];
let confirmAnswer=false;
const confirms=[];
const posts=[];
const ctx={document:{getElementById:el,createElement:()=>mk()},
  console:{error(){}},chunkSnapshotBookToken:'a'.repeat(64),showActionError(){},
  setInterval:()=>0,clearInterval:()=>{},
  showConfirm:async (message,options)=>{confirms.push({message,options});return confirmAnswer;},
  API:{get:async url=>{
    if(url.startsWith('/api/abs/deliveries')){return{deliveries:entries};}
    throw new Error('unexpected GET '+url);},
    post:async (url,body)=>{posts.push({url,body});
      if(url==='/api/abs/discard'){return{status:'failed',discarded_at:1};}
      throw new Error('unexpected POST '+url);}}};
vm.createContext(ctx);
Object.assign(ctx,{t:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),formatUiSafetyText:(k,e,v={})=>String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m),tSafety:()=>({primary:'',secondary:null}),renderUiSafety:(target,k,e,v={})=>{target.textContent=String(e).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(v,n)?String(v[n]):m);},getIntlUiLocale:()=> 'en'});
vm.runInContext(source,ctx);
(async()=>{
await ctx.loadAbsDeliveries();
const rows=el('abs-deliveries').children;
const unknownRow=rows[0];
for(const index of [1,2,3]){
  assert.ok(!rows[index].children.some(child=>child.textContent==='Abandon this send'),'only unknown rows offer abandon');
  assert.ok(!rows[index].children.some(child=>child.textContent==='Verify delivery'),'only unknown rows offer verify');
}
assert.ok(unknownRow.children.some(child=>child.textContent==='Abandon this send'),'unknown offers abandon');
assert.ok(unknownRow.children.some(child=>child.textContent==='Verify delivery'),'unknown still offers verify');
const discardedRow=rows[4];
assert.ok(discardedRow.children.some(child=>child.textContent==='Abandoned by the user after an unknown outcome.'),'discarded row shows its note');
assert.ok(!discardedRow.children.some(child=>/resend stays blocked/.test(child.textContent)),'discarded row hides the stale verification note');

confirmAnswer=false;
await ctx.discardAbsDelivery('d1');
assert.strictEqual(posts.length,0,'declined confirmation sends no POST');
assert.strictEqual(confirms.length,1,'one confirmation was shown');
assert.match(confirms[0].message,/duplicate/,'confirm warns about a duplicate item');
assert.match(confirms[0].message,/local export is unchanged/,'confirm says the local export is unchanged');
assert.strictEqual(confirms[0].options.danger,true,'discard confirmation is destructive');

confirmAnswer=true;
await ctx.discardAbsDelivery('d1');
assert.strictEqual(posts.length,1,'confirmed discard sends exactly one POST');
assert.strictEqual(posts[0].url,'/api/abs/discard');
assert.strictEqual(JSON.stringify(posts[0].body),JSON.stringify({delivery_id:'d1',confirm:true}));
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_saved_config_restores_server_url_without_contacting_the_server(self):
        self._run(_HARNESS + r'''
const h=makeContext();
const hostile='http://127.0.0.1:43007/"><b>q</b>';
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  return {base_url:hostile,has_key:true,library_id:'lib_1',folder_id:'fol_1'};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
assert.strictEqual(h.el('abs-server-url').value,hostile,'server URL restored as a value, not markup');
assert.strictEqual(h.el('abs-api-key').value,'','the key is neither shown nor requested');
assert.match(h.el('abs-status').textContent,/Restored saved server/,'restore is reported in the status line');
assert.match(h.el('abs-status').textContent,/API key is stored/,'has_key true uses the stored-key wording');
assert.ok(!/in the/.test(h.el('abs-status').textContent),'no key_store is invented when the reply omits it');
assert.deepStrictEqual(h.calls,[['GET','/api/abs/config']],'one local config read, no libraries or preview call');
assert.strictEqual(h.el('abs-library').children.length,0,'libraries stay empty until the user loads them');
assert.strictEqual(h.el('abs-folder').children.length,0);
await h.ctx.loadAbsSavedConfig();
assert.deepStrictEqual(h.calls,[['GET','/api/abs/config']],'reopening the panel never refetches over user edits');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_saved_config_without_a_key_says_so(self):
        self._run(_HARNESS + r'''
const h=makeContext();
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  return {base_url:'http://abs.test:13378',has_key:false,library_id:null,folder_id:null};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
assert.strictEqual(h.el('abs-server-url').value,'http://abs.test:13378');
assert.match(h.el('abs-status').textContent,/API key is not stored yet/,'has_key false says no key is stored');
assert.ok(!/API key is stored/.test(h.el('abs-status').textContent),'never claims a key that is not stored');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_saved_config_with_an_unreadable_key_store_still_restores(self):
        self._run(_HARNESS + r'''
const h=makeContext();
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  if(url.startsWith('/api/abs/libraries')){return {base_url:'http://abs.test:13378',libraries:[
    {id:'lib_2',name:'L2',folders:[{id:'fol_3',fullPath:'/f3'}]},
    {id:'lib_1',name:'L1',folders:[{id:'fol_1',fullPath:'/f1'}]}]};}
  return {base_url:'http://abs.test:13378',has_key:null,key_status:'credential-store-unavailable',library_id:'lib_2',folder_id:'fol_3'};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
assert.strictEqual(h.el('abs-server-url').value,'http://abs.test:13378','the saved server is restored even when the key store cannot be read');
assert.match(h.el('abs-status').textContent,/credential store is unavailable/,'the panel says the credential store could not be read');
assert.ok(!/API key is not stored/.test(h.el('abs-status').textContent),'an unknown key is never reported as not stored');
assert.ok(!/API key is stored/.test(h.el('abs-status').textContent),'an unknown key is never reported as stored either');
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_2','the saved library is still preselected');
assert.strictEqual(h.el('abs-folder').value,'fol_3','the saved folder is still preselected');
assert.deepStrictEqual(h.calls,[['GET','/api/abs/config'],['GET','/api/abs/libraries?base_url=http%3A%2F%2Fabs.test%3A13378']]);
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_failed_config_read_is_reported_and_retried(self):
        self._run(_HARNESS + r'''
const h=makeContext();
let attempt=0;
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  attempt+=1;
  if(attempt===1){throw new Error('network unavailable');}
  return {base_url:'http://abs.test:13378',has_key:true,library_id:'',folder_id:''};};
(async()=>{
const cleared=startupReset(h);
assert.match(cleared,/Preview cleared/,'the app startup reset fills #abs-status before the panel opens');
await h.ctx.loadAbsSavedConfig();
assert.match(h.el('abs-config-status').textContent,/Could not read the saved server settings/,'a failed read is reported, not swallowed');
assert.strictEqual(h.el('abs-status').textContent,cleared,'the read failure never overwrites the startup safety text');
assert.strictEqual(h.el('abs-server-url').value,'','a failed read restores nothing');
assert.strictEqual(h.calls.length,1);
await h.ctx.loadAbsSavedConfig();
assert.strictEqual(h.calls.length,2,'the next open still retries after a failed read');
assert.strictEqual(h.el('abs-server-url').value,'http://abs.test:13378','the retry restores the saved server');
assert.strictEqual(h.el('abs-config-status').textContent,'','a successful retry clears the read warning');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_save_with_an_unreadable_key_store_reports_unknown_not_missing(self):
        self._run(_HARNESS + r'''
const h=makeContext();
h.el('abs-server-url').value='http://abs.test:13378';
h.ctx.API.post=async(url,body)=>({base_url:body.base_url,has_key:null,key_status:'credential-store-unavailable',key_store:null,library_id:body.library_id,folder_id:body.folder_id});
(async()=>{
await h.ctx.saveAbsConfig();
assert.match(h.el('abs-status').textContent,/Server saved/,'the saved server is still reported');
assert.match(h.el('abs-status').textContent,/credential store is unavailable/,'the panel says the credential store could not be read');
assert.ok(!/API key is not stored/.test(h.el('abs-status').textContent),'an unknown key is never reported as not stored');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_insecure_key_store_keeps_its_own_advice(self):
        self._run(_HARNESS + r'''
const h=makeContext();
h.ctx.API.get=async()=>({base_url:'http://abs.test:13378',has_key:null,key_status:'credential-store-insecure',library_id:'',folder_id:''});
h.ctx.API.post=async(url,body)=>({base_url:body.base_url,has_key:null,key_status:'credential-store-insecure',key_store:null,library_id:body.library_id,folder_id:body.folder_id});
(async()=>{
await h.ctx.loadAbsSavedConfig();
assert.strictEqual(h.el('abs-server-url').value,'http://abs.test:13378','an insecure backend still restores the settings');
assert.match(h.el('abs-status').textContent,/backend is not secure/,'the refused backend is named');
assert.match(h.el('abs-status').textContent,/configure a secure OS keyring backend/,'the actionable advice is kept');
assert.ok(!/credential store is unavailable/.test(h.el('abs-status').textContent),'an insecure backend is not reported as an unavailable store');
await h.ctx.saveAbsConfig();
assert.match(h.el('abs-status').textContent,/Server saved/,'the save is still reported');
assert.match(h.el('abs-status').textContent,/backend is not secure/,'the save keeps the insecure-backend advice');
assert.ok(!/API key is not stored/.test(h.el('abs-status').textContent),'an unknown key is never reported as not stored');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_late_failed_config_read_does_not_overwrite_a_save_status(self):
        self._run(_HARNESS + r'''
const h=makeContext();
let failConfig=null;
h.ctx.API.get=()=>new Promise((resolve,reject)=>{failConfig=reject;});
h.ctx.API.post=async(url,body)=>({base_url:body.base_url,has_key:true,key_store:null,library_id:body.library_id,folder_id:body.folder_id});
(async()=>{
const loading=h.ctx.loadAbsSavedConfig();
h.type('abs-server-url','http://typed.test:1');
await h.ctx.saveAbsConfig();
assert.match(h.el('abs-status').textContent,/Server saved/,'the save status is on screen');
failConfig(new Error('network unavailable'));
await loading;
assert.match(h.el('abs-status').textContent,/Server saved/,'a late read failure must not overwrite the save status');
assert.strictEqual(h.el('abs-config-status').textContent,'','nor leave its warning on the config line');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_late_failed_config_read_keeps_safety_text(self):
        self._run(_HARNESS + r'''
const h=makeContext();
let failConfig=null;
h.ctx.API.get=()=>new Promise((resolve,reject)=>{failConfig=reject;});
(async()=>{
startupReset(h);
const loading=h.ctx.loadAbsSavedConfig();
assert.match(h.el('abs-status').textContent,/Preview cleared/,'the safety line is the startup text');
failConfig(new Error('network unavailable'));
await loading;
assert.match(h.el('abs-status').textContent,/Preview cleared/,'the safety outcome text survives a late read failure');
assert.match(h.el('abs-config-status').textContent,/Could not read the saved server settings/,'the failure is still reported on its own line');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_late_failed_config_read_stays_silent_after_typing(self):
        self._run(_HARNESS + r'''
const h=makeContext();
let failConfig=null;
h.ctx.API.get=()=>new Promise((resolve,reject)=>{failConfig=reject;});
(async()=>{
startupReset(h);
const typing=h.ctx.loadAbsSavedConfig();
h.type('abs-server-url','http://typed.test:1');
failConfig(new Error('network unavailable'));
await typing;
assert.strictEqual(h.el('abs-config-status').textContent,'','a read failure stays silent once the user typed a server');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_late_failed_config_read_stays_silent_after_typing_then_clearing(self):
        self._run(_HARNESS + r'''
const h=makeContext();
let failConfig=null;
h.ctx.API.get=()=>new Promise((resolve,reject)=>{failConfig=reject;});
(async()=>{
startupReset(h);
const typing=h.ctx.loadAbsSavedConfig();
h.type('abs-server-url','http://typed.test:1');
h.type('abs-server-url','');
failConfig(new Error('network unavailable'));
await typing;
assert.strictEqual(h.el('abs-server-url').value,'','the field is empty again');
assert.strictEqual(h.el('abs-config-status').textContent,'','a typed-then-cleared field means the panel is not pristine');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_late_failed_config_read_stays_silent_for_a_browser_restored_url(self):
        self._run(_HARNESS + r'''
const h=makeContext();
let failConfig=null;
h.ctx.API.get=()=>new Promise((resolve,reject)=>{failConfig=reject;});
(async()=>{
startupReset(h);
h.el('abs-server-url').value='http://restored-by-bfcache.test:1';
const loading=h.ctx.loadAbsSavedConfig();
failConfig(new Error('network unavailable'));
await loading;
assert.strictEqual(h.el('abs-config-status').textContent,'','a URL already in the field means the panel is not pristine');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_permanent_config_error_is_not_told_to_reopen_the_panel(self):
        self._run(_HARNESS + r'''
const h=makeContext();
h.ctx.API.get=async()=>{const error=new Error('invalid saved config');error.status=400;throw error;};
(async()=>{
startupReset(h);
await h.ctx.loadAbsSavedConfig();
assert.match(h.el('abs-config-status').textContent,/saved server settings are invalid/,'a permanent config error is named');
assert.ok(!/Reopen the panel/.test(h.el('abs-config-status').textContent),'a retry cannot fix a permanent error');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_config_read_warning_follows_the_latest_failure(self):
        self._run(_HARNESS + r'''
async function sequence(first,second){
  const h=makeContext();
  let attempt=0;
  h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
    attempt+=1;
    if(attempt===1){throw Object.assign(new Error('first'),first);}
    throw Object.assign(new Error('second'),second);};
  startupReset(h);
  await h.ctx.loadAbsSavedConfig();
  const firstText=h.el('abs-config-status').textContent;
  await h.ctx.loadAbsSavedConfig();
  return [firstText,h.el('abs-config-status').textContent];
}
(async()=>{
let [first,second]=await sequence({}, {status:400});
assert.match(first,/Could not read the saved server settings/,'a network failure offers the retry');
assert.match(second,/saved server settings are invalid/,'a later 400 replaces the stale retry advice');
assert.ok(!/Reopen the panel/.test(second),'the stale retry advice is gone');
[first,second]=await sequence({status:400}, {});
assert.match(first,/saved server settings are invalid/,'a 400 names the invalid settings');
assert.match(second,/Could not read the saved server settings/,'a later network failure replaces the 400 advice');
assert.ok(!/invalid/.test(second),'the stale invalid-settings advice is gone');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_empty_config_retry_clears_the_read_warning(self):
        self._run(_HARNESS + r'''
const h=makeContext();
let attempt=0;
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  attempt+=1;
  if(attempt===1){throw new Error('network unavailable');}
  return {};};
(async()=>{
startupReset(h);
await h.ctx.loadAbsSavedConfig();
assert.match(h.el('abs-config-status').textContent,/Could not read the saved server settings/,'the first read failed');
await h.ctx.loadAbsSavedConfig();
assert.strictEqual(h.el('abs-config-status').textContent,'','an empty retry clears the warning; nothing is left to retry');
assert.strictEqual(h.el('abs-server-url').value,'','no URL is invented');
assert.strictEqual(h.calls.length,2);
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_typed_retry_that_succeeds_clears_the_read_warning(self):
        self._run(_HARNESS + r'''
const h=makeContext();
let attempt=0;
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  attempt+=1;
  if(attempt===1){throw new Error('network unavailable');}
  return {base_url:'http://saved.test:1',has_key:true,library_id:'',folder_id:''};};
(async()=>{
startupReset(h);
await h.ctx.loadAbsSavedConfig();
assert.match(h.el('abs-config-status').textContent,/Could not read the saved server settings/,'the first read failed');
h.type('abs-server-url','http://typed.test:2');
await h.ctx.loadAbsSavedConfig();
assert.strictEqual(h.el('abs-config-status').textContent,'','a successful retry clears the warning');
assert.strictEqual(h.el('abs-server-url').value,'http://typed.test:2','the typed URL is kept');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_save_clears_the_read_warning(self):
        self._run(_HARNESS + r'''
const h=makeContext();
h.ctx.API.get=async()=>{throw new Error('network unavailable');};
h.ctx.API.post=async(url,body)=>({base_url:body.base_url,has_key:true,key_store:null,library_id:body.library_id,folder_id:body.folder_id});
(async()=>{
startupReset(h);
await h.ctx.loadAbsSavedConfig();
assert.match(h.el('abs-config-status').textContent,/Could not read the saved server settings/,'the read failed');
h.type('abs-server-url','http://abs.test:13378');
await h.ctx.saveAbsConfig();
assert.strictEqual(h.el('abs-config-status').textContent,'','a successful Save makes the read warning untrue');
assert.match(h.el('abs-status').textContent,/Server saved/);
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_save_reports_a_key_that_could_not_be_read_back(self):
        self._run(_HARNESS + r'''
const h=makeContext();
h.el('abs-server-url').value='http://abs.test:13378';
let reply={has_key:null,key_status:'credential-store-unavailable',key_store:'OS credential store'};
h.ctx.API.post=async(url,body)=>({base_url:body.base_url,...reply,library_id:body.library_id,folder_id:body.folder_id});
(async()=>{
await h.ctx.saveAbsConfig();
const text=h.el('abs-status').textContent;
assert.match(text,/Server saved/,'the save is reported');
assert.match(text,/was stored in the OS credential store, but could not be read back/,'the stored-then-unreadable key is described truthfully');
assert.ok(!/credential store is unavailable/.test(text),'a store that just accepted the key is not called unavailable');
assert.ok(!/could not be read.*in the OS credential store/.test(text),'the garbled double-store sentence is gone');
reply={has_key:true,key_status:null,key_store:'OS credential store'};
await h.ctx.saveAbsConfig();
const stored=h.el('abs-status').textContent;
assert.match(stored,/API key is stored in the OS credential store/,'a readable stored key keeps the plain stored wording');
assert.ok(!/could not be read back/.test(stored),'a readable stored key is not reported as unreadable');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_invalid_or_empty_config_shows_nothing_and_is_not_refetched(self):
        self._run(_HARNESS + r'''
async function check(reply){
  const h=makeContext();
  h.ctx.API.get=async url=>{h.calls.push(['GET',url]);return reply;};
  await h.ctx.loadAbsSavedConfig();
  assert.strictEqual(h.el('abs-server-url').value,'','no URL is invented');
  assert.strictEqual(h.el('abs-status').textContent,'','no misleading status is shown');
  assert.deepStrictEqual(h.calls,[['GET','/api/abs/config']]);
  await h.ctx.loadAbsSavedConfig();
  assert.strictEqual(h.calls.length,1,'an empty successful reply is cached, not refetched on every open');
}
(async()=>{
await check(null);
await check({});
await check({has_key:true});
await check({base_url:''});
await check({base_url:42});
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_failed_config_read_is_retried_on_the_next_open(self):
        self._run(_HARNESS + r'''
const h=makeContext();
let attempt=0;
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  attempt+=1;
  if(attempt===1){throw new Error('keyring unavailable');}
  return {base_url:'http://abs.test:13378',has_key:true,library_id:'lib_1',folder_id:'fol_1'};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
assert.strictEqual(h.el('abs-server-url').value,'','a failed read restores nothing');
assert.strictEqual(h.calls.length,1);
await h.ctx.loadAbsSavedConfig();
assert.strictEqual(h.calls.length,2,'the next open retries after a failed read');
assert.strictEqual(h.el('abs-server-url').value,'http://abs.test:13378','the retry restores the saved server');
assert.match(h.el('abs-status').textContent,/Restored saved server/);
await h.ctx.loadAbsSavedConfig();
assert.strictEqual(h.calls.length,2,'a successful read is cached for the page');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_failed_config_read_retry_does_not_overwrite_typed_values(self):
        self._run(_HARNESS + r'''
const h=makeContext();
let attempt=0;
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  attempt+=1;
  if(attempt===1){throw new Error('keyring unavailable');}
  return {base_url:'http://saved.test:1',has_key:true,library_id:'lib_1',folder_id:'fol_1'};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
h.type('abs-server-url','http://typed.test:2');
h.el('abs-status').textContent='typed';
await h.ctx.loadAbsSavedConfig();
assert.strictEqual(h.calls.length,2,'the retry is a real second request');
assert.strictEqual(h.el('abs-server-url').value,'http://typed.test:2','the retry leaves a typed URL alone');
assert.strictEqual(h.el('abs-status').textContent,'typed','the retry does not overwrite the status line');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_concurrent_panel_opens_issue_one_config_request(self):
        self._run(_HARNESS + r'''
const h=makeContext();
let resolveConfig=null;
h.ctx.API.get=url=>{h.calls.push(['GET',url]);return new Promise(resolve=>{resolveConfig=resolve;});};
(async()=>{
const first=h.ctx.loadAbsSavedConfig();
const second=h.ctx.loadAbsSavedConfig();
const third=h.ctx.loadAbsSavedConfig();
assert.strictEqual(h.calls.length,1,'opening before the first reply issues exactly one request');
resolveConfig({base_url:'http://abs.test:13378',has_key:true,library_id:'',folder_id:''});
await Promise.all([first,second,third]);
assert.deepStrictEqual(h.calls,[['GET','/api/abs/config']],'still one config read after all opens settle');
assert.strictEqual(h.el('abs-server-url').value,'http://abs.test:13378','the shared reply still restores the server');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_panel_open_hook_loads_on_open_not_close(self):
        self._run(r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'..','index.html'),'utf8');
const tail=html.slice(html.indexOf('id="abs-delivery-options"'));
const tag=tail.slice(0,tail.indexOf('>'));
const handler=tag.split('ontoggle="')[1].split('"')[0];
let calls=0;
const fn=vm.runInNewContext('(function(){'+handler+'})',{loadAbsSavedConfig:()=>{calls+=1;}});
fn.call({open:false});
assert.strictEqual(calls,0,'a close before the first open does not restore');
fn.call({open:true});
assert.strictEqual(calls,1,'opening the disclosure restores the saved config');
fn.call({open:false});
assert.strictEqual(calls,1,'closing after the first open does not restore again');
console.log('ok');
''')

    def test_saved_library_and_folder_are_preselected_only_after_load(self):
        self._run(_HARNESS + r'''
const h=makeContext();
const base='http://abs.test:13378';
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  if(url==='/api/abs/config'){return {base_url:base,has_key:true,library_id:'lib_1',folder_id:'fol_1'};}
  return {base_url:base,libraries:[{id:'lib_1',name:'Main',folders:[{id:'fol_1',fullPath:'/books'},{id:'fol_2',fullPath:'/more'}]},
                     {id:'lib_2',name:'Pods',folders:[{id:'fol_3',fullPath:'/pods'}]}]};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
assert.strictEqual(h.el('abs-library').children.length,0,'restoring the URL must not load libraries');
await h.ctx.loadAbsLibraries();
assert.ok(h.calls[1][1].startsWith('/api/abs/libraries?base_url=http%3A%2F%2Fabs.test%3A13378'),'load uses the restored URL');
assert.strictEqual(h.el('abs-library').value,'lib_1','saved library preselected after Load libraries');
assert.strictEqual(h.el('abs-folder').children.length,2);
assert.strictEqual(h.el('abs-folder').value,'fol_1','saved folder preselected from the saved library');
assert.strictEqual(h.ctx.getAbsDestination().library_id,'lib_1');
assert.strictEqual(h.ctx.getAbsDestination().folder_id,'fol_1');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_missing_saved_library_or_folder_is_cleared(self):
        self._run(_HARNESS + r'''
async function run(config,libraries){
  const h=makeContext();
  h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
    if(url==='/api/abs/config'){return config;}
    return {base_url:config.base_url,libraries};};
  await h.ctx.loadAbsSavedConfig();
  await h.ctx.loadAbsLibraries();
  return h;
}
(async()=>{
const gone=await run({base_url:'http://abs.test:13378',has_key:true,library_id:'lib_gone',folder_id:'fol_1'},
  [{id:'lib_1',name:'Main',folders:[{id:'fol_1',fullPath:'/books'}]}]);
assert.strictEqual(gone.el('abs-library').value,'','a vanished saved library is cleared');
assert.strictEqual(gone.el('abs-folder').value,'','its folder is cleared too');
assert.strictEqual(gone.ctx.getAbsDestination().library_id,'','cleared library cannot be sent');
assert.strictEqual(gone.ctx.getAbsDestination().folder_id,'','cleared folder cannot be sent');
await gone.ctx.previewAbsSend();
assert.match(gone.el('abs-status').textContent,/Choose a library and folder first/,'preview refuses without a cleared library');
assert.ok(gone.calls.every(call=>call[0]==='GET'),'preview refused before any network call');
const folderGone=await run({base_url:'http://abs.test:13378',has_key:true,library_id:'lib_1',folder_id:'fol_gone'},
  [{id:'lib_1',name:'Main',folders:[{id:'fol_1',fullPath:'/books'}]}]);
assert.strictEqual(folderGone.el('abs-library').value,'lib_1');
assert.strictEqual(folderGone.el('abs-folder').value,'','a vanished saved folder is cleared');
assert.strictEqual(folderGone.ctx.getAbsDestination().folder_id,'','cleared folder cannot be sent');
await folderGone.ctx.previewAbsSend();
assert.match(folderGone.el('abs-status').textContent,/Choose a library and folder first/,'preview refuses without a cleared folder');
assert.ok(folderGone.calls.every(call=>call[0]==='GET'),'preview refused before any network call');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_saved_folder_from_another_library_is_not_preselected(self):
        self._run(_HARNESS + r'''
const h=makeContext();
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  if(url==='/api/abs/config'){return {base_url:'http://abs.test:13378',has_key:true,library_id:'lib_2',folder_id:'fol_1'};}
  return {base_url:'http://abs.test:13378',libraries:[{id:'lib_1',name:'Main',folders:[{id:'fol_1',fullPath:'/books'}]},
                     {id:'lib_2',name:'Pods',folders:[{id:'fol_3',fullPath:'/pods'}]}]};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_2');
assert.strictEqual(h.el('abs-folder').children.length,1,'folders belong to the selected library');
assert.strictEqual(h.el('abs-folder').value,'','a folder from a different library is not preselected');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_saved_selection_is_not_applied_to_a_different_server(self):
        self._run(_HARNESS + r'''
const h=makeContext();
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  if(url==='/api/abs/config'){return {base_url:'http://saved.test:13378',has_key:true,library_id:'lib_2',folder_id:'fol_1'};}
  const target=decodeURIComponent(url.split('base_url=')[1]).replace(/\/+$/,'');
  return {base_url:target,libraries:[{id:'lib_9',name:'Other first',folders:[{id:'fol_9',fullPath:'/other'}]},
                     {id:'lib_1',name:'Main',folders:[{id:'fol_1',fullPath:'/books'}]},
                     {id:'lib_2',name:'Pods',folders:[{id:'fol_3',fullPath:'/pods'}]}]};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
h.el('abs-server-url').value='http://other.test:13378';
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_9','another server starts at its own first library, not the saved one');
assert.strictEqual(h.el('abs-folder').value,'fol_9','another server starts at its own first folder, not the saved one');
h.el('abs-server-url').value='http://other.test:13378/';
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_9','a trailing slash on another server is still another server');
assert.strictEqual(h.el('abs-folder').value,'fol_9','its first folder is kept too');
h.el('abs-library').value='lib_2';h.ctx.fillAbsFolders();
assert.strictEqual(h.el('abs-folder').children.length,1,'changing library still repopulates folders');
assert.strictEqual(h.el('abs-folder').value,'fol_3','the saved folder does not stick to another library');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_saved_spelling_is_normalised_after_restore(self):
        self._run(_HARNESS + r'''
const h=makeContext();
const base='http://abs.test:13378';
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  if(url==='/api/abs/config'){return {base_url:base,has_key:true,library_id:'lib_2',folder_id:'fol_3'};}
  return {base_url:base,libraries:[{id:'lib_1',name:'Main',folders:[{id:'fol_1'}]},
                                   {id:'lib_2',name:'Pods',folders:[{id:'fol_3'}]},
                                   {id:'lib_3',name:'More',folders:[{id:'fol_4'}]}]};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
h.el('abs-server-url').value=base;
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_2','the exact saved spelling selects the saved library');
assert.strictEqual(h.el('abs-folder').value,'fol_3','the exact saved spelling selects the saved folder');
h.el('abs-library').value='lib_1';h.ctx.fillAbsFolders();h.el('abs-folder').value='fol_1';
h.el('abs-server-url').value=base+'/';
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_2','a trailing slash names the same saved server');
assert.strictEqual(h.el('abs-folder').value,'fol_3','so the saved folder is preselected too');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_saved_spelling_is_normalised_after_save(self):
        self._run(_HARNESS + r'''
const h=makeContext();
const base='http://abs.test:13378';
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  return {base_url:base,libraries:[{id:'lib_1',name:'Main',folders:[{id:'fol_1'}]},
                                   {id:'lib_2',name:'Pods',folders:[{id:'fol_3'}]}]};};
h.ctx.API.post=async(url,body)=>{h.calls.push(['POST',url,body]);
  return {base_url:body.base_url.replace(/\/+$/,''),has_key:true,key_store:null,
          library_id:body.library_id,folder_id:body.folder_id};};
(async()=>{
h.type('abs-server-url',base+'/');
await h.ctx.loadAbsLibraries();
h.el('abs-library').value='lib_2';h.ctx.fillAbsFolders();h.el('abs-folder').value='fol_3';
await h.ctx.saveAbsConfig();
h.el('abs-library').value='lib_1';h.ctx.fillAbsFolders();h.el('abs-folder').value='fol_1';
h.el('abs-server-url').value=base;
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_2','after Save the exact spelling finds the saved library');
assert.strictEqual(h.el('abs-folder').value,'fol_3','and the saved folder');
h.el('abs-library').value='lib_1';h.ctx.fillAbsFolders();h.el('abs-folder').value='fol_1';
h.el('abs-server-url').value=base+'/';
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_2','after Save the trailing slash finds the saved library');
assert.strictEqual(h.el('abs-folder').value,'fol_3','and the saved folder');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_save_after_restore_keeps_the_saved_pair(self):
        self._run(_HARNESS + r'''
const base='http://abs.test:13378';
const store={base_url:base,has_key:true,library_id:'lib_2',folder_id:'fol_3'};
function fresh(){
  const h=makeContext();
  h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
    if(url==='/api/abs/config'){return Object.assign({},store);}
    return {base_url:base,libraries:[{id:'lib_1',name:'Main',folders:[{id:'fol_1'}]},
                                     {id:'lib_2',name:'Pods',folders:[{id:'fol_3'}]}]};};
  h.ctx.API.post=async(url,body)=>{h.calls.push(['POST',url,body]);
    store.base_url=body.base_url;store.library_id=body.library_id;store.folder_id=body.folder_id;store.has_key=true;
    return {base_url:body.base_url,has_key:true,key_store:null,library_id:body.library_id,folder_id:body.folder_id};};
  return h;
}
(async()=>{
const first=fresh();
await first.ctx.loadAbsSavedConfig();
await first.ctx.saveAbsConfig();
const posted=first.calls.find(call=>call[0]==='POST');
assert.strictEqual(posted[2].library_id,'lib_2','Save before any Load keeps the restored library');
assert.strictEqual(posted[2].folder_id,'fol_3','and the restored folder');
assert.strictEqual(posted[2].api_key,null,'an empty key field still posts no key');
await first.ctx.loadAbsLibraries();
assert.strictEqual(first.el('abs-library').value,'lib_2','Load after that Save preselects the kept library');
assert.strictEqual(first.el('abs-folder').value,'fol_3','and the kept folder');
const second=fresh();
await second.ctx.loadAbsSavedConfig();
await second.ctx.loadAbsLibraries();
assert.strictEqual(second.el('abs-library').value,'lib_2','a reopened panel still restores the library');
assert.strictEqual(second.el('abs-folder').value,'fol_3','and the folder');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_save_of_a_new_key_after_restore_keeps_the_saved_pair(self):
        self._run(_HARNESS + r'''
const base='http://abs.test:13378';
const store={base_url:base,has_key:false,library_id:'lib_2',folder_id:'fol_3'};
function fresh(){
  const h=makeContext();
  h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
    if(url==='/api/abs/config'){return Object.assign({},store);}
    return {base_url:base,libraries:[{id:'lib_1',name:'Main',folders:[{id:'fol_1'}]},
                                     {id:'lib_2',name:'Pods',folders:[{id:'fol_3'}]}]};};
  h.ctx.API.post=async(url,body)=>{h.calls.push(['POST',url,body]);
    store.base_url=body.base_url;store.library_id=body.library_id;store.folder_id=body.folder_id;store.has_key=true;
    return {base_url:body.base_url,has_key:true,key_store:'OS credential store',library_id:body.library_id,folder_id:body.folder_id};};
  return h;
}
(async()=>{
const first=fresh();
await first.ctx.loadAbsSavedConfig();
first.el('abs-api-key').value='the-new-key';
await first.ctx.saveAbsConfig();
const posted=first.calls.find(call=>call[0]==='POST');
assert.strictEqual(posted[2].api_key,'the-new-key','the new key is posted');
assert.strictEqual(posted[2].library_id,'lib_2','storing a new key keeps the restored library');
assert.strictEqual(posted[2].folder_id,'fol_3','and the restored folder');
const second=fresh();
await second.ctx.loadAbsSavedConfig();
await second.ctx.loadAbsLibraries();
assert.strictEqual(second.el('abs-library').value,'lib_2','after storing the key a reopened panel restores the library');
assert.strictEqual(second.el('abs-folder').value,'fol_3','and the folder');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_save_after_restore_accepts_a_trailing_slash(self):
        self._run(_HARNESS + r'''
const base='http://abs.test:13378';
const h=makeContext();
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  return {base_url:base,has_key:true,library_id:'lib_2',folder_id:'fol_3'};};
h.ctx.API.post=async(url,body)=>{h.calls.push(['POST',url,body]);
  return {base_url:body.base_url.replace(/\/+$/,''),has_key:true,key_store:null,library_id:body.library_id,folder_id:body.folder_id};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
h.el('abs-server-url').value=base+'/';
await h.ctx.saveAbsConfig();
const posted=h.calls.find(call=>call[0]==='POST');
assert.strictEqual(posted[2].library_id,'lib_2','a trailing slash on the restored server still keeps the library');
assert.strictEqual(posted[2].folder_id,'fol_3','and the folder');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_save_for_another_server_posts_nulls(self):
        self._run(_HARNESS + r'''
const h=makeContext();
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  return {base_url:'http://saved.test:13378',has_key:true,library_id:'lib_2',folder_id:'fol_1'};};
h.ctx.API.post=async(url,body)=>{h.calls.push(['POST',url,body]);
  return {base_url:body.base_url,has_key:true,key_store:null,library_id:body.library_id,folder_id:body.folder_id};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
h.el('abs-server-url').value='http://other.test:13378';
await h.ctx.saveAbsConfig();
const posted=h.calls.find(call=>call[0]==='POST');
assert.strictEqual(posted[2].library_id,null,'a typed other server posts no library, as on main');
assert.strictEqual(posted[2].folder_id,null,'and no folder, as on main');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_save_after_load_and_clear_posts_nulls(self):
        self._run(_HARNESS + r'''
const base='http://abs.test:13378';
const h=makeContext();
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  if(url==='/api/abs/config'){return {base_url:base,has_key:true,library_id:'lib_2',folder_id:'fol_3'};}
  return {base_url:base,libraries:[{id:'lib_1',name:'Main',folders:[{id:'fol_1'}]},
                                   {id:'lib_2',name:'Pods',folders:[{id:'fol_3'}]}]};};
h.ctx.API.post=async(url,body)=>{h.calls.push(['POST',url,body]);
  return {base_url:body.base_url,has_key:true,key_store:null,library_id:body.library_id,folder_id:body.folder_id};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_2');
h.el('abs-library').value='';h.el('abs-folder').value='';
await h.ctx.saveAbsConfig();
const posted=h.calls.find(call=>call[0]==='POST');
assert.strictEqual(posted[2].library_id,null,'a cleared select posts null, as on main');
assert.strictEqual(posted[2].folder_id,null,'and its cleared folder');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_save_after_the_saved_ids_are_no_longer_listed_posts_nulls(self):
        self._run(_HARNESS + r'''
const base='http://abs.test:13378';
const h=makeContext();
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  if(url==='/api/abs/config'){return {base_url:base,has_key:true,library_id:'lib_2',folder_id:'fol_3'};}
  return {base_url:base,libraries:[{id:'lib_1',name:'Main',folders:[{id:'fol_1'}]}]};};
h.ctx.API.post=async(url,body)=>{h.calls.push(['POST',url,body]);
  return {base_url:body.base_url,has_key:true,key_store:null,library_id:body.library_id,folder_id:body.folder_id};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'','the vanished saved library is cleared');
await h.ctx.saveAbsConfig();
const posted=h.calls.find(call=>call[0]==='POST');
assert.strictEqual(posted[2].library_id,null,'an unlisted saved library is not resurrected');
assert.strictEqual(posted[2].folder_id,null,'nor its folder');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_save_without_saved_config_posts_main_body(self):
        self._run(_HARNESS + r'''
const base='http://abs.test:13378';
function fresh(){
  const h=makeContext();
  h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
    if(url==='/api/abs/config'){return {};}
    return {base_url:base,libraries:[{id:'lib_1',name:'Main',folders:[{id:'fol_1'}]},
                                     {id:'lib_2',name:'Pods',folders:[{id:'fol_3'}]}]};};
  h.ctx.API.post=async(url,body)=>{h.calls.push(['POST',url,body]);
    return {base_url:body.base_url,has_key:true,key_store:null,library_id:body.library_id,folder_id:body.folder_id};};
  return h;
}
(async()=>{
const before=fresh();
await before.ctx.loadAbsSavedConfig();
before.el('abs-server-url').value=base;
await before.ctx.saveAbsConfig();
const early=before.calls.find(call=>call[0]==='POST');
assert.deepStrictEqual({...early[2]},{base_url:base,api_key:null,library_id:null,folder_id:null},
  'with no saved config Save posts exactly main\'s empty body');
const listed=fresh();
await listed.ctx.loadAbsSavedConfig();
listed.el('abs-server-url').value=base;
await listed.ctx.loadAbsLibraries();
listed.el('abs-library').value='lib_2';listed.ctx.fillAbsFolders();listed.el('abs-folder').value='fol_3';
await listed.ctx.saveAbsConfig();
const chosen=listed.calls.find(call=>call[0]==='POST');
assert.deepStrictEqual({...chosen[2]},{base_url:base,api_key:null,library_id:'lib_2',folder_id:'fol_3'},
  'with no saved config Save posts exactly main\'s listed body');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_save_after_restore_without_a_library_posts_nulls(self):
        self._run(_HARNESS + r'''
const base='http://abs.test:13378';
const h=makeContext();
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  return {base_url:base,has_key:true};};
h.ctx.API.post=async(url,body)=>{h.calls.push(['POST',url,body]);
  return {base_url:body.base_url,has_key:true,key_store:null,library_id:body.library_id,folder_id:body.folder_id};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
await h.ctx.saveAbsConfig();
const posted=h.calls.find(call=>call[0]==='POST');
assert.deepStrictEqual({...posted[2]},{base_url:base,api_key:null,library_id:null,folder_id:null},
  'a saved config with no library posts nulls, as on main');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_save_with_a_failed_config_read_posts_nulls(self):
        self._run(_HARNESS + r'''
const base='http://abs.test:13378';
const h=makeContext();
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);throw new Error('config unavailable');};
h.ctx.API.post=async(url,body)=>{h.calls.push(['POST',url,body]);
  return {base_url:body.base_url,has_key:true,key_store:null,library_id:body.library_id,folder_id:body.folder_id};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
h.el('abs-server-url').value=base;
await h.ctx.saveAbsConfig();
const posted=h.calls.find(call=>call[0]==='POST');
assert.strictEqual(posted[2].library_id,null,'an unread config cannot resurrect a library');
assert.strictEqual(posted[2].folder_id,null,'an unread config cannot resurrect a folder');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_save_during_the_config_read_posts_nulls(self):
        self._run(_HARNESS + r'''
const base='http://abs.test:13378';
const h=makeContext();
let resolveConfig=null,resolveSave=null;
h.ctx.API.get=url=>{h.calls.push(['GET',url]);return new Promise(resolve=>{resolveConfig=resolve;});};
h.ctx.API.post=(url,body)=>{h.calls.push(['POST',url,body]);return new Promise(resolve=>{resolveSave=resolve;});};
(async()=>{
const pendingConfig=h.ctx.loadAbsSavedConfig();
h.type('abs-server-url',base);
const pendingSave=h.ctx.saveAbsConfig();
const posted=h.calls.find(call=>call[0]==='POST');
assert.deepStrictEqual({...posted[2]},{base_url:base,api_key:null,library_id:null,folder_id:null},
  'an unanswered config read posts main\'s empty body, so a same-URL Save in that race erases the saved ids');
resolveConfig({base_url:base,has_key:true,library_id:'lib_2',folder_id:'fol_3'});
await pendingConfig;
resolveSave({base_url:base,has_key:true,key_store:null,library_id:null,folder_id:null});
await pendingSave;
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_saved_config_without_a_library_keeps_main_first_pair(self):
        self._run(_HARNESS + r'''
const h=makeContext();
const base='http://abs.test:13378';
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  if(url==='/api/abs/config'){return {base_url:base,has_key:true};}
  return {base_url:base,libraries:[{id:'lib_1',name:'Main',folders:[{id:'fol_1'},{id:'fol_2'}]},
                                   {id:'lib_2',name:'Pods',folders:[{id:'fol_3'}]}]};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_1','a config with no saved library leaves the first library, as on main');
assert.strictEqual(h.el('abs-folder').value,'fol_1','and the first folder, as on main');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_two_saves_remember_the_last_responding_server(self):
        self._run(_HARNESS + r'''
const h=makeContext();
const a='http://a.test:13378';
const b='http://b.test:13378';
let resolveA=null,resolveB=null;
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  const target=decodeURIComponent(url.split('base_url=')[1]);
  if(target===a){return {base_url:a,libraries:[{id:'lib_1',name:'A1',folders:[{id:'fol_1'}]},
                                                {id:'lib_2',name:'A2',folders:[{id:'fol_2'}]}]};}
  return {base_url:b,libraries:[{id:'lib_9',name:'B9',folders:[{id:'fol_9'}]},
                                {id:'lib_2',name:'B2',folders:[{id:'fol_3'}]}]};};
h.ctx.API.post=(url,body)=>{h.calls.push(['POST',url,body]);
  return new Promise(resolve=>{if(body.base_url===a){resolveA=resolve;}else{resolveB=resolve;}});};
(async()=>{
h.el('abs-server-url').value=a;
await h.ctx.loadAbsLibraries();
h.el('abs-library').value='lib_2';h.ctx.fillAbsFolders();h.el('abs-folder').value='fol_2';
const pendingA=h.ctx.saveAbsConfig();
h.el('abs-server-url').value=b;
await h.ctx.loadAbsLibraries();
h.el('abs-library').value='lib_2';h.ctx.fillAbsFolders();h.el('abs-folder').value='fol_3';
const pendingB=h.ctx.saveAbsConfig();
resolveB({base_url:b,has_key:true,library_id:'lib_2',folder_id:'fol_3'});
await pendingB;
resolveA({base_url:a,has_key:true,library_id:'lib_2',folder_id:'fol_2'});
await pendingA;
assert.match(h.el('abs-status').textContent,/Server saved \(http:\/\/a\.test:13378\)/,'the last-arriving reply sets the status');
h.el('abs-server-url').value=a;
h.el('abs-library').value='lib_1';h.ctx.fillAbsFolders();h.el('abs-folder').value='fol_1';
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_2','the last-arriving reply is what Load preselects on its server');
assert.strictEqual(h.el('abs-folder').value,'fol_2');
h.el('abs-server-url').value=b;
h.el('abs-library').value='lib_9';h.ctx.fillAbsFolders();h.el('abs-folder').value='fol_9';
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_9','the superseded reply is not applied to the other server');
assert.strictEqual(h.el('abs-folder').value,'fol_9');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_book_change_during_the_config_read_still_restores(self):
        self._run(_HARNESS + r'''
const h=makeContext();
const base='http://abs.test:13378';
let resolveConfig=null;
h.ctx.API.get=url=>{h.calls.push(['GET',url]);return new Promise(resolve=>{resolveConfig=resolve;});};
(async()=>{
const pending=h.ctx.loadAbsSavedConfig();
h.ctx.chunkSnapshotBookToken='b'.repeat(64);
h.ctx.resetAbsPreview();
resolveConfig({base_url:base,has_key:true,library_id:'lib_1',folder_id:'fol_1'});
await pending;
assert.strictEqual(h.el('abs-server-url').value,base,'a book change during the read still restores the saved URL');
assert.match(h.el('abs-status').textContent,/Restored saved server/,'and says where it came from');
assert.deepStrictEqual(h.calls,[['GET','/api/abs/config']],'the book change does not issue another read');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_second_load_without_saved_config_matches_main(self):
        self._run(_HARNESS + r'''
const h=makeContext();
h.el('abs-server-url').value='http://abs.test:13378';
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);return {libraries:[
  {id:'lib_1',name:'Main',folders:[{id:'fol_1'},{id:'fol_2'}]},
  {id:'lib_2',name:'Pods',folders:[{id:'fol_3'}]}]};};
(async()=>{
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_1');
h.el('abs-library').value='lib_2';h.ctx.fillAbsFolders();h.el('abs-folder').value='fol_3';
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_1','without a saved selection a second Load starts at the first library, as on main');
assert.strictEqual(h.el('abs-folder').value,'fol_1','and the first folder, as on main');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_typing_during_save_load_preview_send_behaves_like_main(self):
        self._run(_HARNESS + r'''
async function typingDuringSave(){
  const h=makeContext();
  h.el('abs-server-url').value='http://abs.test:13378';
  h.el('abs-api-key').value='the-secret-key';
  let resolveSave=null;
  h.ctx.API.post=(url,body)=>{h.calls.push(['POST',url,body]);return new Promise(resolve=>{resolveSave=resolve;});};
  const pending=h.ctx.saveAbsConfig();
  h.type('abs-server-url','http://typed-while-saving.test:1');
  resolveSave({base_url:'http://abs.test:13378',has_key:true,key_store:'OS credential store',library_id:null,folder_id:null});
  await pending;
  assert.strictEqual(h.el('abs-api-key').value,'','typing during Save still clears the key field');
  assert.match(h.el('abs-status').textContent,/Server saved/,'typing during Save still shows the save outcome');
  assert.strictEqual(h.el('abs-server-url').value,'http://typed-while-saving.test:1','typing during Save keeps the typed value');
}
async function typingDuringLoad(){
  const h=makeContext();
  h.el('abs-server-url').value='http://abs.test:13378';
  let resolveLoad=null;
  h.ctx.API.get=url=>{h.calls.push(['GET',url]);return new Promise(resolve=>{resolveLoad=resolve;});};
  const pending=h.ctx.loadAbsLibraries();
  h.type('abs-server-url','http://typed-while-loading.test:2');
  resolveLoad({libraries:[{id:'lib_1',name:'Main',folders:[{id:'fol_1'}]},{id:'lib_2',name:'Pods',folders:[{id:'fol_2'}]}]});
  await pending;
  assert.strictEqual(h.el('abs-library').children.length,2,'typing during Load still applies the listing');
  assert.strictEqual(h.el('abs-library').value,'lib_1','the first listed library is selected as on main');
  assert.match(h.el('abs-status').textContent,/Loaded 2 libraries/,'typing during Load still shows the listing status');
}
async function typingDuringPreview(){
  const h=makeContext();
  h.el('abs-server-url').value='http://abs.test:13378';
  h.el('abs-library').appendChild({value:'lib_1'});h.el('abs-folder').appendChild({value:'fol_1'});h.el('abs-title').value='Test Book';
  let resolvePreview=null;
  h.ctx.API.post=(url,body)=>{h.calls.push(['POST',url,body]);return new Promise(resolve=>{resolvePreview=resolve;});};
  const pending=h.ctx.previewAbsSend();
  h.type('abs-server-url','http://typed-while-previewing.test:3');
  resolvePreview({preview_id:'p1',output_bytes:42,base_url:'http://abs.test:13378',library_id:'lib_1',folder_id:'fol_1',export_file:'cloned_audiobook.mp3',sha256:'s',input_revision:'r',title:'Test Book',author:'',series:''});
  await pending;
  assert.match(h.el('abs-preview-out').textContent,/Server: http:\/\/abs.test/,'typing during Preview still renders it');
  assert.match(h.el('abs-status').textContent,/Preview ready/,'typing during Preview keeps the outcome');
}
async function typingDuringSend(){
  const h=makeContext();
  h.el('abs-server-url').value='http://abs.test:13378';
  h.el('abs-library').appendChild({value:'lib_1'});h.el('abs-folder').appendChild({value:'fol_1'});h.el('abs-title').value='Test Book';
  h.el('abs-export-format').value='cloned_audiobook.mp3';
  let resolveSend=null;
  h.ctx.API.get=async url=>{
    if(url.startsWith('/api/abs/deliveries')){return {deliveries:[]};}
    throw new Error('unexpected GET '+url);};
  h.ctx.API.post=(url,body)=>{h.calls.push(['POST',url,body]);
    if(url==='/api/abs/preview'){return Promise.resolve({preview_id:'p1',output_bytes:100,base_url:'http://abs.test:13378',library_id:'lib_1',folder_id:'fol_1',export_file:'cloned_audiobook.mp3',sha256:'abc',input_revision:'r',title:'Test Book',author:'',series:''});}
    if(url==='/api/abs/send'){return new Promise(resolve=>{resolveSend=resolve;});}
    throw new Error('unexpected POST '+url);};
  await h.ctx.previewAbsSend();
  h.el('abs-right-to-share').checked=true;h.ctx.updateAbsSendEnabled();
  const pending=h.ctx.sendAbsExport();
  h.type('abs-server-url','http://typed-while-sending.test:4');
  resolveSend({status:'sent',output_bytes:100,sha256:'abc',export_file:'cloned_audiobook.mp3',title:'Test Book'});
  await pending;
  assert.match(h.el('abs-status').textContent,/Delivered/,'typing during Send still shows the outcome');
  assert.ok(!/Sending/.test(h.el('abs-status').textContent),'the status is not left on Sending');
}
(async()=>{
await typingDuringSave();
await typingDuringLoad();
await typingDuringPreview();
await typingDuringSend();
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_late_config_reply_never_overwrites_typed_or_saved_values(self):
        self._run(_HARNESS + r'''
async function typedThenReply(){
  const h=makeContext();
  let resolveConfig=null;
  h.ctx.API.get=url=>{h.calls.push(['GET',url]);return new Promise(resolve=>{resolveConfig=resolve;});};
  const pending=h.ctx.loadAbsSavedConfig();
  h.type('abs-server-url','http://typed.test:1');
  const typedStatus=h.el('abs-status').textContent;
  resolveConfig({base_url:'http://saved.test:1',has_key:true,library_id:'lib_1',folder_id:'fol_1'});
  await pending;
  assert.strictEqual(h.el('abs-server-url').value,'http://typed.test:1','a late reply leaves the typed URL alone');
  assert.strictEqual(h.el('abs-status').textContent,typedStatus,'a late reply does not overwrite the status line');
  assert.ok(!/Restored saved server/.test(typedStatus),'the stale reply never restores a server');
}
async function typedThenCleared(){
  const h=makeContext();
  let resolveConfig=null;
  h.ctx.API.get=url=>{h.calls.push(['GET',url]);return new Promise(resolve=>{resolveConfig=resolve;});};
  const pending=h.ctx.loadAbsSavedConfig();
  h.type('abs-server-url','http://typed.test:1');
  h.type('abs-server-url','');
  const clearedStatus=h.el('abs-status').textContent;
  resolveConfig({base_url:'http://saved.test:1',has_key:true,library_id:'lib_1',folder_id:'fol_1'});
  await pending;
  assert.strictEqual(h.el('abs-server-url').value,'','a URL typed and cleared on purpose stays cleared');
  assert.strictEqual(h.el('abs-status').textContent,clearedStatus,'the cleared field keeps its status');
  assert.ok(!/Restored saved server/.test(h.el('abs-status').textContent));
  await h.ctx.loadAbsSavedConfig();
  assert.deepStrictEqual(h.calls,[['GET','/api/abs/config']],'a dropped reply is never refetched over the edit');
  assert.strictEqual(h.el('abs-server-url').value,'','a later open never refills the cleared field');
}
async function savedThenReply(){
  const h=makeContext();
  const serverB='http://new.test:2';
  let resolveConfig=null;
  h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
    if(url==='/api/abs/config'){return new Promise(resolve=>{resolveConfig=resolve;});}
    return {base_url:serverB,libraries:[{id:'lib_1',name:'One',folders:[{id:'fol_1'}]},{id:'lib_2',name:'Two',folders:[{id:'fol_2'}]}]};};
  h.ctx.API.post=async(url,body)=>{h.calls.push(['POST',url,body]);
    return {base_url:body.base_url,has_key:true,key_store:null,library_id:body.library_id,folder_id:body.folder_id};};
  const pending=h.ctx.loadAbsSavedConfig();
  h.type('abs-server-url',serverB);
  await h.ctx.loadAbsLibraries();
  h.el('abs-library').value='lib_2';h.ctx.fillAbsFolders();h.el('abs-folder').value='fol_2';
  await h.ctx.saveAbsConfig();
  resolveConfig({base_url:'http://old.test:1',has_key:false,library_id:'lib_1',folder_id:'fol_1'});
  await pending;
  assert.strictEqual(h.el('abs-server-url').value,serverB,'a config reply from before Save cannot revert it');
  assert.match(h.el('abs-status').textContent,/Server saved/,'the save result stays on screen');
  assert.ok(!/Restored saved server/.test(h.el('abs-status').textContent),'the pre-Save reply restores nothing');
  h.el('abs-library').value='';h.el('abs-folder').value='';
  await h.ctx.loadAbsLibraries();
  assert.strictEqual(h.el('abs-library').value,'lib_2','the older reply cannot replace the just-saved library');
  assert.strictEqual(h.el('abs-folder').value,'fol_2','the older reply cannot replace the just-saved folder');
  assert.strictEqual(h.calls.filter(call=>call[0]==='GET'&&call[1]==='/api/abs/config').length,1,'a dropped reply is not refetched later');
}
(async()=>{
await typedThenReply();
await typedThenCleared();
await savedThenReply();
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_browser_restored_url_is_not_replaced_by_the_first_restore(self):
        self._run(_HARNESS + r'''
const h=makeContext();
h.el('abs-server-url').value='http://typed-bfcache.test:1';
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  return {base_url:'http://saved.test:13378',has_key:true,library_id:'lib_1',folder_id:'fol_1'};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
assert.strictEqual(h.el('abs-server-url').value,'http://typed-bfcache.test:1','a browser-restored URL is left alone');
assert.strictEqual(h.el('abs-status').textContent,'','no restore status is shown over restored text');
assert.deepStrictEqual(h.calls,[['GET','/api/abs/config']]);
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_save_server_never_rewrites_the_url_field(self):
        self._run(_HARNESS + r'''
async function typingDuringSaveSurvives(){
  const h=makeContext();
  h.type('abs-server-url','http://abs.test:13378/');
  let resolveSave=null;
  h.ctx.API.post=(url,body)=>{h.calls.push(['POST',url,body]);return new Promise(resolve=>{resolveSave=resolve;});};
  const pending=h.ctx.saveAbsConfig();
  h.type('abs-server-url','http://typed-while-saving.test:1');
  resolveSave({base_url:'http://abs.test:13378',has_key:true,library_id:null,folder_id:null});
  await pending;
  assert.strictEqual(h.el('abs-server-url').value,'http://typed-while-saving.test:1','typing during Save survives the reply');
}
async function typedSpellingIsRemembered(){
  const h=makeContext();
  const typed='http://abs.test:13378/';
  h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
    return {base_url:'http://abs.test:13378',libraries:[{id:'lib_1',name:'Main',folders:[{id:'fol_1'}]},
                       {id:'lib_2',name:'Pods',folders:[{id:'fol_2'}]}]};};
  h.ctx.API.post=async(url,body)=>{h.calls.push(['POST',url,body]);
    return {base_url:'http://abs.test:13378',has_key:true,key_store:null,
            library_id:body.library_id,folder_id:body.folder_id};};
  h.type('abs-server-url',typed);
  await h.ctx.loadAbsLibraries();
  h.el('abs-library').value='lib_2';h.ctx.fillAbsFolders();h.el('abs-folder').value='fol_2';
  await h.ctx.saveAbsConfig();
  assert.strictEqual(h.el('abs-server-url').value,typed,'Save server leaves the typed spelling in the URL field');
  h.el('abs-library').value='';h.el('abs-folder').value='';
  await h.ctx.loadAbsLibraries();
  assert.strictEqual(h.el('abs-library').value,'lib_2','the saved library is matched under the typed spelling');
  assert.strictEqual(h.el('abs-folder').value,'fol_2','the saved folder is matched under the typed spelling');
}
(async()=>{
await typingDuringSaveSurvives();
await typedSpellingIsRemembered();
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_saved_selection_survives_save_then_reload(self):
        self._run(_HARNESS + r'''
const h=makeContext();
const base='http://abs.test:13378';
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  if(url==='/api/abs/config'){return {base_url:base,has_key:true,library_id:'lib_1',folder_id:'fol_1'};}
  return {base_url:base,libraries:[{id:'lib_1',name:'Main',folders:[{id:'fol_1',fullPath:'/books'}]},
                     {id:'lib_2',name:'Pods',folders:[{id:'fol_3',fullPath:'/pods'}]}]};};
h.ctx.API.post=async(url,body)=>{h.calls.push(['POST',url,body]);
  return {base_url:body.base_url,has_key:true,key_store:null,library_id:body.library_id,folder_id:body.folder_id};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_1');
h.el('abs-library').value='lib_2';h.ctx.fillAbsFolders();
h.el('abs-folder').value='fol_3';
await h.ctx.saveAbsConfig();
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_2','after Save server, Load preselects the just-saved library');
assert.strictEqual(h.el('abs-folder').value,'fol_3','after Save server, Load preselects the just-saved folder');
assert.strictEqual(h.ctx.getAbsDestination().folder_id,'fol_3','the kept selection is what would be sent');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_saving_another_server_after_a_listing_posts_nulls_and_load_starts_at_first_pair(self):
        self._run(_HARNESS + r'''
const h=makeContext();
const serverA='http://a.test:13378';
const serverB='http://b.test:13378';
h.ctx.API.get=async url=>{h.calls.push(['GET',url]);
  if(url==='/api/abs/config'){return {base_url:serverA,has_key:true,library_id:'lib_2',folder_id:'fol_2'};}
  const target=decodeURIComponent(url.split('base_url=')[1]).replace(/\/+$/,'');
  if(target===serverB){return {base_url:target,libraries:[{id:'lib_9',name:'B9',folders:[{id:'fol_9'}]},
                                         {id:'lib_2',name:'B2',folders:[{id:'fol_3'}]}]};}
  return {base_url:target,libraries:[{id:'lib_1',name:'A',folders:[{id:'fol_1'}]},
                     {id:'lib_2',name:'A2',folders:[{id:'fol_2'}]}]};};
h.ctx.API.post=async(url,body)=>{h.calls.push(['POST',url,body]);
  return {base_url:body.base_url,has_key:true,key_store:null,library_id:body.library_id,folder_id:body.folder_id};};
(async()=>{
await h.ctx.loadAbsSavedConfig();
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_2');
h.el('abs-server-url').value=serverB;
await h.ctx.saveAbsConfig();
const posted=h.calls.filter(call=>call[0]==='POST').pop();
assert.strictEqual(posted[2].base_url,serverB);
assert.strictEqual(posted[2].library_id,null,'a listing loaded from another server is not sent under this one');
assert.strictEqual(posted[2].folder_id,null,'its folder is not sent either');
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_9','Load after saving another server starts at its first library, as on main');
assert.strictEqual(h.el('abs-folder').value,'fol_9','and its first folder, as on main');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_send_double_click_disables_button_and_blocks_duplicate_post(self):
        self._run(_HARNESS + r'''
const h=makeContext();
const base='http://abs.test:13378';
h.el('abs-server-url').value=base;
h.el('abs-library').appendChild({value:'lib_1'});
h.el('abs-folder').appendChild({value:'fol_1'});
h.el('abs-export-format').appendChild({value:'cloned_audiobook.mp3'});
h.el('abs-title').value='Test Book';
let resolveSend=null;
let sendCount=0;
let pollStarts=0;
let clearedIds=[];
let nextTimerId=1;
h.ctx.setInterval=(fn,ms)=>{pollStarts+=1;return nextTimerId++;};
h.ctx.clearInterval=id=>{clearedIds.push(id);};
h.ctx.API.get=async url=>{
  if(url.startsWith('/api/abs/deliveries')){return {deliveries:[]};}
  if(url.startsWith('/api/abs/progress')){return {progress:{sent:10,total:100}};}
  throw new Error('unexpected GET '+url);
};
h.ctx.API.post=(url,body)=>{
  h.calls.push(['POST',url,body]);
  if(url==='/api/abs/preview'){
    return Promise.resolve({preview_id:'p1',book_token:'a'.repeat(64),export_file:'cloned_audiobook.mp3',
      base_url:base,library_id:'lib_1',folder_id:'fol_1',title:'Test Book',author:'',series:'',
      sha256:'abc',output_bytes:100,input_revision:'r'});
  }
  if(url==='/api/abs/send'){
    sendCount+=1;
    if(sendCount===1){return new Promise(resolve=>{resolveSend=resolve;});}
    return Promise.resolve({status:'sent',output_bytes:100,sha256:'dup',export_file:'cloned_audiobook.mp3',title:'Test Book'});
  }
  if(url==='/api/abs/cancel'){return Promise.resolve({preview_id:body.preview_id,cancelling:true});}
  throw new Error('unexpected POST '+url);
};
(async()=>{
await h.ctx.previewAbsSend();
h.el('abs-right-to-share').checked=true;
h.ctx.updateAbsSendEnabled();
assert.strictEqual(h.el('abs-send-btn').disabled,false,'send button enabled once confirmed');
const first=h.ctx.sendAbsExport();
assert.strictEqual(h.el('abs-send-btn').disabled,true,'send button disables immediately before await');
assert.strictEqual(sendCount,1,'first click dispatches one send');
assert.strictEqual(pollStarts,1,'first click starts one progress poll');
const second=h.ctx.sendAbsExport();
await second;
assert.strictEqual(sendCount,1,'second click while in-flight must not dispatch a duplicate send');
assert.strictEqual(pollStarts,1,'second click must not start a second progress poll');
assert.strictEqual(h.el('abs-send-btn').disabled,true,'send button remains disabled while in-flight');
assert.strictEqual(h.el('abs-cancel-btn').style.display,'','cancel button remains visible');
await h.ctx.cancelAbsSend();
const cancelCall=h.calls.find(c=>c[1]==='/api/abs/cancel');
assert.strictEqual(cancelCall[2].preview_id,'p1','original preview id stays active for cancel');
resolveSend({status:'sent',output_bytes:100,sha256:'abc',export_file:'cloned_audiobook.mp3',title:'Test Book'});
await first;
assert.deepStrictEqual(clearedIds,[1],'progress poll stops once the active upload finishes');
assert.strictEqual(h.el('abs-cancel-btn').style.display,'none','cancel button hides after completion');
assert.strictEqual(h.el('abs-send-btn').disabled,true,'send stays disabled until a fresh preview is created');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_stale_superseded_send_does_not_clobber_new_epoch_upload(self):
        self._run(_HARNESS + r'''
async function runCase(settleMode){
  const h=makeContext();
  const base='http://abs.test:13378';
  h.el('abs-server-url').value=base;
  h.el('abs-library').appendChild({value:'lib_1'});
  h.el('abs-folder').appendChild({value:'fol_1'});
  h.el('abs-export-format').appendChild({value:'cloned_audiobook.mp3'});
  h.el('abs-title').value='Book One';
  let previewSeq=0;
  const sendHandlers=[];
  let deliveryGets=0;
  let actionErrors=0;
  const clearedIds=[];
  let nextTimerId=1;
  h.ctx.showActionError=()=>{actionErrors+=1;};
  h.ctx.setInterval=(fn,ms)=>nextTimerId++;
  h.ctx.clearInterval=id=>{clearedIds.push(id);};
  h.ctx.API.get=async url=>{
    if(url.startsWith('/api/abs/deliveries')){deliveryGets+=1;return {deliveries:[]};}
    throw new Error('unexpected GET '+url);
  };
  h.ctx.API.post=(url,body)=>{
    h.calls.push(['POST',url,body]);
    if(url==='/api/abs/preview'){
      previewSeq+=1;
      return Promise.resolve({preview_id:'p'+previewSeq,book_token:h.ctx.chunkSnapshotBookToken,
        export_file:'cloned_audiobook.mp3',base_url:base,library_id:'lib_1',folder_id:'fol_1',
        title:body.title,author:'',series:'',sha256:'sha'+previewSeq,output_bytes:100,input_revision:'r'+previewSeq});
    }
    if(url==='/api/abs/send'){
      return new Promise((resolve,reject)=>{sendHandlers.push({resolve,reject,preview_id:body.preview_id});});
    }
    if(url==='/api/abs/cancel'){return Promise.resolve({preview_id:body.preview_id,cancelling:true});}
    throw new Error('unexpected POST '+url);
  };
  await h.ctx.previewAbsSend();
  h.el('abs-right-to-share').checked=true;
  h.ctx.updateAbsSendEnabled();
  const firstSend=h.ctx.sendAbsExport();
  assert.strictEqual(sendHandlers.length,1);
  // Simulate a new book/epoch where a newer upload is active while the older promise is still in flight.
  h.ctx.chunkSnapshotBookToken='b'.repeat(64);
  h.ctx.resetAbsPreview();
  vm.runInContext('absSending = false;',h.ctx);
  h.el('abs-title').value='Book Two';
  await h.ctx.previewAbsSend();
  h.el('abs-right-to-share').checked=true;
  h.ctx.updateAbsSendEnabled();
  const secondSend=h.ctx.sendAbsExport();
  assert.strictEqual(sendHandlers.length,2);
  assert.deepStrictEqual(clearedIds,[1],'starting upload 2 replaced upload 1 timer');
  h.el('abs-progress').textContent='Uploading 40 / 100 bytes (40%).';
  const statusBeforeStale=h.el('abs-status').textContent;
  if(settleMode==='resolve'){
    sendHandlers[0].resolve({status:'sent',output_bytes:100,sha256:'sha1',export_file:'cloned_audiobook.mp3',title:'Book One'});
  } else {
    sendHandlers[0].reject(new Error('stale network failure'));
  }
  await firstSend;
  assert.strictEqual(vm.runInContext('absSending',h.ctx),true,'stale send ('+settleMode+') must not clear absSending for the new epoch upload');
  assert.strictEqual(vm.runInContext('absSendingPreviewId',h.ctx),'p2','stale send must not clear absSendingPreviewId of the active upload');
  assert.strictEqual(h.el('abs-cancel-btn').style.display,'','stale send must not hide #abs-cancel-btn for the active upload');
  assert.strictEqual(h.el('abs-progress').textContent,'Uploading 40 / 100 bytes (40%).','stale send must not clear active progress');
  assert.deepStrictEqual(clearedIds,[1],'stale send must not stop the active upload progress poll');
  assert.strictEqual(h.el('abs-status').textContent,statusBeforeStale,'stale send must not overwrite status');
  assert.strictEqual(h.el('abs-send-btn').disabled,true,'send button remains disabled while upload 2 is active');
  assert.strictEqual(deliveryGets,0,'stale send must not refresh deliveries');
  assert.strictEqual(actionErrors,0,'stale send error must not surface a toast');
  sendHandlers[1].resolve({status:'sent',output_bytes:100,sha256:'sha2',export_file:'cloned_audiobook.mp3',title:'Book Two'});
  await secondSend;
  assert.strictEqual(vm.runInContext('absSending',h.ctx),false,'active upload clears absSending when it finishes');
  assert.strictEqual(h.el('abs-cancel-btn').style.display,'none','active upload hides cancel when it finishes');
  assert.deepStrictEqual(clearedIds,[1,2],'active upload stops its own progress poll');
  assert.match(h.el('abs-status').textContent,/Delivered/,'active upload outcome is shown');
}
(async()=>{
await runCase('resolve');
await runCase('reject');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_stale_send_after_book_switch_releases_sending_without_clobbering_new_preview(self):
        self._run(_HARNESS + r'''
async function runCase(settleMode){
  const h=makeContext();
  const base='http://abs.test:13378';
  h.el('abs-server-url').value=base;
  h.el('abs-library').appendChild({value:'lib_1'});
  h.el('abs-folder').appendChild({value:'fol_1'});
  h.el('abs-export-format').appendChild({value:'cloned_audiobook.mp3'});
  h.el('abs-title').value='Book One';
  let previewSeq=0;
  const sendHandlers=[];
  let deliveryGets=0;
  let actionErrors=0;
  const clearedIds=[];
  let nextTimerId=1;
  h.ctx.showActionError=()=>{actionErrors+=1;};
  h.ctx.setInterval=(fn,ms)=>nextTimerId++;
  h.ctx.clearInterval=id=>{clearedIds.push(id);};
  h.ctx.API.get=async url=>{
    if(url.startsWith('/api/abs/deliveries')){deliveryGets+=1;return {deliveries:[]};}
    throw new Error('unexpected GET '+url);
  };
  h.ctx.API.post=(url,body)=>{
    h.calls.push(['POST',url,body]);
    if(url==='/api/abs/preview'){
      previewSeq+=1;
      return Promise.resolve({preview_id:'p'+previewSeq,book_token:h.ctx.chunkSnapshotBookToken,
        export_file:'cloned_audiobook.mp3',base_url:base,library_id:'lib_1',folder_id:'fol_1',
        title:body.title,author:'',series:'',sha256:'sha'+previewSeq,output_bytes:100,input_revision:'r'+previewSeq});
    }
    if(url==='/api/abs/send'){
      return new Promise((resolve,reject)=>{sendHandlers.push({resolve,reject,preview_id:body.preview_id});});
    }
    throw new Error('unexpected POST '+url);
  };
  await h.ctx.previewAbsSend();
  h.el('abs-right-to-share').checked=true;
  h.ctx.updateAbsSendEnabled();
  const firstSend=h.ctx.sendAbsExport();
  // User switches books and prepares a fresh preview while upload 1 is still finishing.
  h.ctx.chunkSnapshotBookToken='b'.repeat(64);
  h.ctx.resetAbsPreview();
  h.el('abs-title').value='Book Two';
  await h.ctx.previewAbsSend();
  h.el('abs-right-to-share').checked=true;
  h.ctx.updateAbsSendEnabled();
  assert.strictEqual(h.el('abs-send-btn').disabled,true,'new book cannot start a second upload while upload 1 is in flight');
  assert.match(h.el('abs-status').textContent,/Preview ready/);
  if(settleMode==='resolve'){
    sendHandlers[0].resolve({status:'sent',output_bytes:100,sha256:'sha1',export_file:'cloned_audiobook.mp3',title:'Book One'});
  } else {
    sendHandlers[0].reject(new Error('upload 1 failed'));
  }
  await firstSend;
  assert.strictEqual(vm.runInContext('absSending',h.ctx),false,'sole upload releases absSending when it finishes after book switch');
  assert.strictEqual(vm.runInContext('absSendingPreviewId',h.ctx),null,'sole upload clears absSendingPreviewId');
  assert.strictEqual(h.el('abs-cancel-btn').style.display,'none','cancel button hides once upload 1 finishes');
  assert.deepStrictEqual(clearedIds,[1],'upload 1 progress poll stops when upload 1 finishes');
  assert.match(h.el('abs-status').textContent,/Preview ready/,'book 2 preview status is preserved');
  assert.strictEqual(deliveryGets,0,'stale upload 1 does not refresh deliveries');
  assert.strictEqual(actionErrors,0,'stale upload 1 error does not toast on book 2');
  assert.strictEqual(h.el('abs-send-btn').disabled,false,'confirmed book 2 preview becomes sendable once upload 1 finishes');
  const secondSend=h.ctx.sendAbsExport();
  assert.strictEqual(sendHandlers.length,2,'book 2 preview was preserved and can now be sent');
  assert.strictEqual(sendHandlers[1].preview_id,'p2');
  sendHandlers[1].resolve({status:'sent',output_bytes:100,sha256:'sha2',export_file:'cloned_audiobook.mp3',title:'Book Two'});
  await secondSend;
}
(async()=>{
await runCase('resolve');
await runCase('reject');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_edit_during_save_keeps_the_stored_selection_and_a_newer_save_wins(self):
        self._run(_HARNESS + r'''
const base='http://abs.test:13378';
function makePanel(){
  const h=makeContext();
  h.settle=[];
  h.ctx.API.get=async url=>url==='/api/abs/config'
    ?{base_url:base,has_key:true,library_id:'lib_1',folder_id:'fol_1'}
    :{base_url:base,libraries:[
      {id:'lib_1',name:'Main',folders:[{id:'fol_1'}]},
      {id:'lib_2',name:'Kids',folders:[{id:'fol_2'}]},
      {id:'lib_3',name:'Pods',folders:[{id:'fol_3'}]}]};
  h.ctx.API.post=(url,body)=>new Promise(resolve=>{
    h.settle.push(()=>resolve({base_url:body.base_url,has_key:true,key_store:null,library_id:body.library_id,folder_id:body.folder_id}));});
  return h;
}
(async()=>{
{
  const h=makePanel();
  await h.ctx.loadAbsSavedConfig();
  await h.ctx.loadAbsLibraries();
  h.change('abs-library','lib_2');
  h.el('abs-api-key').value='typed-key';
  const pending=h.ctx.saveAbsConfig();
  h.change('abs-title','Next book');
  h.el('abs-status').textContent='after-edit';
  h.settle[0]();
  await pending;
  assert.strictEqual(h.el('abs-status').textContent,'after-edit','a reply after an edit must not overwrite the status');
  assert.strictEqual(h.el('abs-api-key').value,'typed-key','a reply after an edit must not clear the key field');
  await h.ctx.loadAbsLibraries();
  assert.strictEqual(h.el('abs-library').value,'lib_2','Load preselects the library that the app stored, not the one before it');
  assert.strictEqual(h.el('abs-folder').value,'fol_2');
}
{
  const h=makePanel();
  await h.ctx.loadAbsSavedConfig();
  await h.ctx.loadAbsLibraries();
  h.change('abs-library','lib_2');
  const older=h.ctx.saveAbsConfig();
  h.change('abs-library','lib_3');
  const newer=h.ctx.saveAbsConfig();
  h.settle[1]();
  await newer;
  assert.match(h.el('abs-status').textContent,/Server saved/);
  h.settle[0]();
  await older;
  await h.ctx.loadAbsLibraries();
  assert.strictEqual(h.el('abs-library').value,'lib_3','a late reply to an older save must not replace the newer save');
  assert.strictEqual(h.el('abs-folder').value,'fol_3');
}
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_edit_during_verify_discard_or_cancel_keeps_the_outcome(self):
        self._run(_HARNESS + r'''
const base='http://abs.test:13378';
const tick=()=>new Promise(resolve=>setImmediate(resolve));
const preview={preview_id:'p1',output_bytes:100,base_url:base,library_id:'lib_1',folder_id:'fol_1',export_file:'cloned_audiobook.mp3',sha256:'s',input_revision:'r',title:'Book',author:'',series:''};
function makePanel(){
  const h=makeContext();
  h.errors=[];h.status='unknown';h.settle=null;
  h.ctx.showActionError=title=>{h.errors.push(title);};
  h.ctx.showConfirm=async()=>true;
  h.el('abs-server-url').value=base;
  h.el('abs-library').appendChild({value:'lib_1'});
  h.el('abs-folder').appendChild({value:'fol_1'});
  h.el('abs-export-format').appendChild({value:'cloned_audiobook.mp3'});
  h.el('abs-title').value='Book';
  h.ctx.API.get=async()=>({deliveries:[{id:'d1',export_file:'cloned_audiobook.mp3',title:'Book',status:h.status,output_bytes:100,sha256:'s'}]});
  h.ctx.API.post=url=>{
    if(url==='/api/abs/preview'){return Promise.resolve(preview);}
    if(url==='/api/abs/send'){return new Promise(()=>{});}
    return new Promise((resolve,reject)=>{h.settle={resolve,reject};});
  };
  h.row=()=>h.el('abs-deliveries').children[0].children[0].textContent;
  return h;
}
const edits={
  'edits the title':h=>h.change('abs-title','Next book'),
  'previews again':h=>h.ctx.previewAbsSend(),
};
(async()=>{
for (const [name,edit] of Object.entries(edits)) {
  for (const [action,done,shown,failure] of [
    ['reconcileAbsDelivery','sent',/Delivered/,'Reconciliation failed'],
    ['discardAbsDelivery','failed',/failed/,'Could not abandon the send'],
  ]) {
    const ok=makePanel();
    await ok.ctx.loadAbsDeliveries();
    const pending=ok.ctx[action]('d1');
    await tick();
    await edit(ok);
    ok.status=done;
    ok.settle.resolve({status:done,output_bytes:100,sha256:'s'});
    await pending;await tick();
    assert.match(ok.row(),shown,action+': the row shows the outcome when the user '+name);
    const bad=makePanel();
    const failing=bad.ctx[action]('d1');
    await tick();
    await edit(bad);
    bad.settle.reject(new Error('refused'));
    await failing;
    assert.deepStrictEqual(bad.errors,[failure],action+': the failure is reported when the user '+name);
  }
}
const h=makePanel();
await h.ctx.previewAbsSend();
h.el('abs-right-to-share').checked=true;
h.ctx.updateAbsSendEnabled();
h.ctx.sendAbsExport();
const failing=h.ctx.cancelAbsSend();
h.change('abs-title','Next book');
h.settle.reject(new Error('refused'));
await failing;
assert.deepStrictEqual(h.errors,['Could not cancel the send'],'a failed cancel is reported while its upload still runs');
const accepted=h.ctx.cancelAbsSend();
h.change('abs-title','Another book');
h.settle.resolve({cancelling:true});
await accepted;
assert.match(h.el('abs-status').textContent,/Cancel requested/,'an accepted cancel is reported while its upload still runs');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_list_reload_keeps_an_unconfirmed_outcome_until_a_manual_reload(self):
        self._run(_HARNESS + _DELIVERY_PANEL + r'''
const record={id:'d1',export_file:'cloned_audiobook.mp3',title:'Book',status:'unknown',output_bytes:100,sha256:'s'};
const outcomes=[
  ['send',{status:'failed'},/^Send refused before delivery; safe to fix and retry/,'failed'],
  ['send',{status:'unknown'},/^Outcome unknown — verify before retrying/,'failed'],
  ['send',{status:'unknown',verification_pending:true},/^Upload accepted; verify delivery/,''],
  ['verify',{status:'unknown'},/^Still unknown/,'failed'],
  ['verify',{status:'unknown',upload_accepted_at:123},/^Still awaiting verification/,''],
  ['verify',{status:'failed'},/^failed$/,'failed'],
];
(async()=>{
for (const [action,reply,text,state] of outcomes) {
  for (const deliveries of [[record],[]]) {
    const h=makeDeliveryPanel();
    const name=action+' '+JSON.stringify(reply)+' with '+deliveries.length+' records';
    await h.run(action,reply);
    const shown=h.status.textContent;
    assert.match(shown,text,name);
    assert.strictEqual(h.status.dataset.state,state,name);
    assert.strictEqual(h.lists.length,1,name+': the list reloads once');
    await h.answerLists(deliveries);
    assert.strictEqual(h.el('abs-deliveries').children.length,deliveries.length,name+': the reloaded list is shown');
    assert.strictEqual(h.status.textContent,shown,name+': the outcome text survives the reload');
    assert.strictEqual(h.status.dataset.state,state,name+': its state survives too');
    h.ctx.loadAbsDeliveries();
    await h.answerLists(deliveries);
    assert.match(h.status.textContent,deliveries.length?/^Delivery status .*: 1 records/:/^No deliveries recorded/,name+': a manual reload reports the list');
    assert.strictEqual(h.status.dataset.state,'',name+': a manual reload clears the failed state');
  }
}
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_reload_already_running_does_not_hide_an_outcome_that_lands_first(self):
        self._run(_HARNESS + _DELIVERY_PANEL + r'''
(async()=>{
for (const [action,reply,text] of [
  ['send',new Error('403 Forbidden'),/^Send refused. The local export is unchanged/],
  ['send',{status:'failed'},/^Send refused before delivery/],
  ['verify',{status:'unknown'},/^Still unknown/],
]) {
  const h=makeDeliveryPanel();
  await h.run(action,reply,()=>{h.ctx.loadAbsDeliveries();});
  assert.match(h.status.textContent,text);
  const shown=h.status.textContent;
  await h.answerLists([]);
  assert.strictEqual(h.status.textContent,shown,action+': the older reload keeps the newer outcome');
  assert.strictEqual(h.status.dataset.state,'failed',action+': and its failed state');
  h.ctx.loadAbsDeliveries();
  await h.answerLists([]);
  assert.match(h.status.textContent,/^No deliveries recorded/,action+': the next manual reload reports the list');
  assert.strictEqual(h.status.dataset.state,'');
}
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_later_actions_replace_a_kept_outcome(self):
        self._run(_HARNESS + _DELIVERY_PANEL + r'''
const record={id:'d1',export_file:'cloned_audiobook.mp3',title:'Book',status:'sent',output_bytes:100,sha256:'s'};
(async()=>{
for (const [action,reply,text] of [
  ['send',{status:'sent'},/^Delivered — file bytes verified/],
  ['verify',{status:'sent'},/^Delivered — file bytes verified/],
  ['abandon',{status:'failed',discarded_at:1},/^Send abandoned/],
]) {
  const h=makeDeliveryPanel();
  await h.run('send',{status:'failed'});
  await h.answerLists([record]);
  assert.strictEqual(h.status.dataset.state,'failed',action+': starts from a kept failure');
  await h.run(action,reply);
  assert.match(h.status.textContent,text,action+': the new outcome replaces it');
  assert.strictEqual(h.status.dataset.state,'',action+': the failed state is cleared');
  await h.answerLists([record]);
  assert.match(h.status.textContent,/^Delivery status .*: 1 records/,action+': the list summary still follows');
  assert.strictEqual(h.status.dataset.state,'');
}
const h=makeDeliveryPanel();
await h.run('send',{status:'unknown'});
await h.answerLists([record]);
h.change('abs-title','Next book');
assert.match(h.status.textContent,/^Preview cleared/,'an edit replaces a kept outcome');
assert.strictEqual(h.status.dataset.state,'');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_stale_delivery_reload_cannot_overwrite_newer_list_or_suppress_summary(self):
        self._run(_HARNESS + _DELIVERY_PANEL + r'''
const rec=(id,status,note)=>({id,export_file:'cloned_audiobook.mp3',title:'Book',status,output_bytes:100,sha256:'s',reconciliation:note||''});
(async()=>{
// 1. Slow auto-reload resolving after a fast manual reload must not replace newer rows or contradict the summary count.
{
  const h=makeDeliveryPanel();
  await h.run('send',{status:'failed'});
  assert.strictEqual(h.lists.length,1,'failed send starts an auto-reload');
  const manual=h.ctx.loadAbsDeliveries();
  assert.strictEqual(h.lists.length,2,'manual reload starts a second request');
  const [resolveAuto,resolveManual]=h.lists.splice(0);
  resolveManual({deliveries:[rec('d1','failed'),rec('d2','sent')]});
  await manual;
  assert.strictEqual(h.el('abs-deliveries').children.length,2,'manual reload renders two rows');
  assert.match(h.status.textContent,/^Delivery status .*: 2 records/,'manual reload updates the summary');
  assert.strictEqual(h.status.dataset.state,'');
  resolveAuto({deliveries:[]});
  await tick();
  assert.strictEqual(h.el('abs-deliveries').children.length,2,'stale auto-reload must not wipe newer rows');
  assert.match(h.status.textContent,/^Delivery status .*: 2 records/,'summary still matches the rendered rows');
}

// 2. Slow pre-reconcile reload resolving after fresh post-reconcile reload must not overwrite the new ledger note.
{
  const h=makeDeliveryPanel();
  await h.run('verify',{status:'unknown',reconciliation:'NEW NOTE'},()=>{h.ctx.loadAbsDeliveries();});
  assert.strictEqual(h.lists.length,2,'both the older manual reload and the fresh auto-reload are pending');
  const [resolveOld,resolveFresh]=h.lists.splice(0);
  resolveFresh({deliveries:[rec('d1','unknown','NEW NOTE')]});
  await tick();
  assert.ok(h.el('abs-deliveries').children[0].children.some(c=>c.textContent==='NEW NOTE'),'fresh reload shows the new note');
  resolveOld({deliveries:[rec('d1','unknown','OLD NOTE')]});
  await tick();
  assert.ok(h.el('abs-deliveries').children[0].children.some(c=>c.textContent==='NEW NOTE'),'stale pre-reconcile reload must not replace the new note');
  assert.match(h.status.textContent,/^Still unknown/,'unconfirmed verification outcome stays on screen');
  assert.strictEqual(h.status.dataset.state,'failed');
}

// 3. A superseded delivery reload error must not toast after a newer reload has already succeeded.
{
  const h=makeDeliveryPanel();
  const errors=[];
  h.ctx.showActionError=title=>{errors.push(title);};
  const settled=[];
  h.ctx.API.get=()=>new Promise((resolve,reject)=>{settled.push({resolve,reject});});
  const first=h.ctx.loadAbsDeliveries();
  const second=h.ctx.loadAbsDeliveries();
  settled[1].resolve({deliveries:[rec('d1','sent')]});
  await second;
  settled[0].reject(new Error('stale network timeout'));
  await first;
  assert.deepStrictEqual(errors,[],'superseded reload error must not toast');
  assert.strictEqual(h.el('abs-deliveries').children.length,1);
}

// 4. Empty book token during refreshAbsDeliveries must not overwrite an unconfirmed outcome, while a manual click still reports it.
{
  const h=makeDeliveryPanel();
  h.ctx.chunkSnapshotBookToken='';
  await h.run('verify',{status:'unknown'});
  assert.match(h.status.textContent,/^Still unknown/,'empty-book auto-reload keeps the unconfirmed outcome');
  assert.strictEqual(h.status.dataset.state,'failed');
  await h.ctx.loadAbsDeliveries();
  assert.match(h.status.textContent,/^Refresh Editor for the current book/,'manual reload with no book still prompts refresh');
  assert.strictEqual(h.status.dataset.state,'');
}

// 5. Passing a non-number (such as a DOM Event) to loadAbsDeliveries still acts as a manual reload.
{
  const h=makeDeliveryPanel();
  await h.run('send',{status:'failed'});
  await h.answerLists([rec('d1','failed')]);
  assert.strictEqual(h.status.dataset.state,'failed');
  const eventReload=h.ctx.loadAbsDeliveries({type:'click'});
  await h.answerLists([rec('d1','failed')]);
  await eventReload;
  assert.match(h.status.textContent,/^Delivery status .*: 1 records/,'event-arg reload reports the list');
  assert.strictEqual(h.status.dataset.state,'');
}
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_load_deliveries_reports_missing_or_non_array_deliveries(self):
        self._run(_HARNESS + r'''
async function checkRefused(payload,label){
  const h=makeContext();
  const errors=[];
  h.ctx.showActionError=(title,err)=>{errors.push([title,err.message]);};
  h.ctx.API.get=async()=>payload;
  h.el('abs-deliveries').appendChild({textContent:'old-row'});
  await h.ctx.loadAbsDeliveries();
  assert.deepStrictEqual(errors,[['Could not load delivery status','Invalid Audiobookshelf response.']],label);
  assert.strictEqual(h.el('abs-deliveries').children.length,1,'known rows stay for '+label);
  assert.doesNotMatch(h.el('abs-status').textContent,/No deliveries recorded/,'an unreadable reply is not an empty list for '+label);
}
(async()=>{
await checkRefused({},'empty object');
await checkRefused(null,'null');
await checkRefused(undefined,'undefined');
await checkRefused([],'array');
await checkRefused({deliveries:null},'deliveries: null');
await checkRefused({deliveries:'bad'},'deliveries: string');
await checkRefused({deliveries:42},'deliveries: number');
await checkRefused({deliveries:{}},'deliveries: object');
const h=makeContext();
const errors=[];
h.ctx.showActionError=(title,err)=>{errors.push([title,String(err)]);};
h.ctx.API.get=async()=>({deliveries:[
  null,
  'bad',
  [],
  {id:'d1',export_file:'cloned_audiobook.mp3',title:'Book',status:'sent',output_bytes:100,sha256:'s'},
]});
await h.ctx.loadAbsDeliveries();
assert.deepStrictEqual(errors,[],'mixed array with null entry does not throw');
assert.strictEqual(h.el('abs-deliveries').children.length,1,'valid entry still rendered');
assert.match(h.el('abs-status').textContent,/1 records/,'summary count matches rendered entries');
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_sibling_json_handlers_guard_malformed_payloads_and_stale_epochs(self):
        self._run(_HARNESS + r'''
async function checkMalformedLibraries(payload,label){
  const h=makeContext();
  const errors=[];
  h.ctx.showActionError=(title,err)=>{errors.push([title,String(err)]);};
  h.el('abs-server-url').value='http://abs.test:13378';
  h.ctx.API.get=async()=>payload;
  await h.ctx.loadAbsLibraries();
  const refused=!payload||!Array.isArray(payload.libraries);
  assert.deepStrictEqual(errors,refused?[['Could not load libraries','TypeError: Invalid Audiobookshelf response.']]:[],label);
  assert.strictEqual(Array.isArray(vm.runInContext('absLibraries',h.ctx)),true,'absLibraries remains an Array for '+label);
  h.ctx.fillAbsFolders();
  assert.strictEqual(h.el('abs-folder').children.length,0,'fillAbsFolders does not crash for '+label);
}
(async()=>{
await checkMalformedLibraries(null,'null');
await checkMalformedLibraries({},'empty object');
await checkMalformedLibraries({libraries:null},'libraries: null');
await checkMalformedLibraries({libraries:'bad'},'libraries: string');
await checkMalformedLibraries({libraries:42},'libraries: number');
await checkMalformedLibraries({libraries:{}},'libraries: object');
await checkMalformedLibraries({libraries:[null,{id:'lib_1',name:'Main',folders:'bad'}]},'folders: string');
await checkMalformedLibraries({libraries:[{id:'lib_1',name:'Main',folders:42}]},'folders: number');
await checkMalformedLibraries({libraries:[{id:'lib_1',name:'Main',folders:{}}]},'folders: object');
await checkMalformedLibraries({libraries:[{id:'lib_1',name:'Main',folders:[null,'bad']}]},'folders: only invalid entries');

// Verify valid folder inside mixed folders list still renders cleanly and non-object/array libraries are filtered.
{
  const h=makeContext();
  h.el('abs-server-url').value='http://abs.test:13378';
  h.ctx.API.get=async()=>({base_url:'http://abs.test:13378',libraries:[
    null,
    'bad',
    [],
    {id:'lib_1',name:'Main',folders:[null,'bad',[],{id:'fol_1',fullPath:'/books'}]}]});
  await h.ctx.loadAbsLibraries();
  assert.strictEqual(h.el('abs-library').children.length,1);
  assert.strictEqual(h.el('abs-folder').children.length,1);
  assert.strictEqual(h.el('abs-folder').value,'fol_1');
  // An unreadable reply after a valid load is reported and keeps the valid listing.
  for (const bad of [null,'bad',[]]) {
    const errors=[];
    h.ctx.showActionError=(title)=>{errors.push(title);};
    h.ctx.API.get=async()=>bad;
    await h.ctx.loadAbsLibraries();
    assert.deepStrictEqual(errors,['Could not load libraries'],String(bad));
    assert.strictEqual(h.el('abs-library').value,'lib_1','the valid listing stays for '+String(bad));
  }
}

// Verify null/primitive/array replies to save/preview/send/reconcile route cleanly to error handling.
for (const bad of [null, 'bad', []]) {
  const h=makeContext();
  const errors=[];
  h.ctx.showActionError=(title)=>{errors.push(title);};
  h.ctx.API.get=async()=>({deliveries:[]});
  h.el('abs-server-url').value='http://abs.test:13378';
  h.el('abs-library').appendChild({value:'lib_1'});
  h.el('abs-folder').appendChild({value:'fol_1'});
  h.el('abs-title').value='Book';
  h.ctx.API.post=async()=>bad;
  await h.ctx.saveAbsConfig();
  assert.strictEqual(vm.runInContext('absSavedSelection',h.ctx),null,'bad save reply must not write absSavedSelection');
  await h.ctx.previewAbsSend();
  assert.strictEqual(vm.runInContext('absPreview',h.ctx),null,'bad preview reply must not write absPreview');
  await h.ctx.reconcileAbsDelivery('d1');
  assert.deepStrictEqual(
    errors,
    ['Could not save the Audiobookshelf server', 'Preview refused', 'Reconciliation failed'],
    'save, preview, and reconcile each surface their own action error for '+String(bad));
}

// Verify null/primitive/array reply to sendAbsExport surfaces error rather than writing undefined bytes.
for (const bad of [null, 'bad', []]) {
  const h=makeContext();
  const errors=[];
  h.ctx.showActionError=(title,err)=>{errors.push([title,String(err)]);};
  h.el('abs-server-url').value='http://abs.test:13378';
  h.el('abs-library').appendChild({value:'lib_1'});
  h.el('abs-folder').appendChild({value:'fol_1'});
  h.el('abs-export-format').appendChild({value:'cloned_audiobook.mp3'});
  h.el('abs-title').value='Book';
  h.ctx.API.post=async(url)=>{
    if(url==='/api/abs/preview'){return {preview_id:'p1',output_bytes:100,base_url:'http://abs.test:13378',library_id:'lib_1',folder_id:'fol_1',export_file:'cloned_audiobook.mp3',sha256:'s',input_revision:'r',title:'Book',author:'',series:''};}
    if(url==='/api/abs/send'){return bad;}
    throw new Error('unexpected POST '+url);
  };
  await h.ctx.previewAbsSend();
  h.el('abs-right-to-share').checked=true;
  h.ctx.updateAbsSendEnabled();
  await h.ctx.sendAbsExport();
  assert.strictEqual(errors.length,1,'bad send reply triggers error handling for '+String(bad));
  assert.strictEqual(errors[0][0],'Send refused');
  assert.match(errors[0][1],/Invalid Audiobookshelf response\./);
  assert.match(h.el('abs-status').textContent,/Send refused/);
}

// Verify setup throw inside sendAbsExport still releases absSending and missing #abs-cancel-btn does not deadlock.
{
  const h=makeContext();
  const errors=[];
  h.ctx.showActionError=(title)=>{errors.push(title);};
  h.el('abs-server-url').value='http://abs.test:13378';
  h.el('abs-library').appendChild({value:'lib_1'});
  h.el('abs-folder').appendChild({value:'fol_1'});
  h.el('abs-export-format').appendChild({value:'cloned_audiobook.mp3'});
  h.el('abs-title').value='Book';
  h.ctx.API.post=async(url)=>({preview_id:'p1',output_bytes:100,base_url:'http://abs.test:13378',library_id:'lib_1',folder_id:'fol_1',export_file:'cloned_audiobook.mp3',sha256:'s',input_revision:'r',title:'Book',author:'',series:''});
  await h.ctx.previewAbsSend();
  h.el('abs-right-to-share').checked=true;
  h.ctx.updateAbsSendEnabled();
  h.ctx.startAbsProgressPoll=()=>{throw new Error('poll setup failure');};
  await h.ctx.sendAbsExport();
  assert.strictEqual(vm.runInContext('absSending',h.ctx),false,'sync throw in send setup releases absSending');
  assert.strictEqual(vm.runInContext('absSendingPreviewId',h.ctx),null,'sync throw in send setup clears absSendingPreviewId');
  assert.deepStrictEqual(errors,['Send refused']);
}
{
  const h=makeContext();
  const errors=[];
  h.ctx.showActionError=(title)=>{errors.push(title);};
  const origGet=h.ctx.document.getElementById;
  h.ctx.document.getElementById=(id)=>id==='abs-cancel-btn'?null:origGet(id);
  h.el('abs-server-url').value='http://abs.test:13378';
  h.el('abs-library').appendChild({value:'lib_1'});
  h.el('abs-folder').appendChild({value:'fol_1'});
  h.el('abs-export-format').appendChild({value:'cloned_audiobook.mp3'});
  h.el('abs-title').value='Book';
  h.ctx.API.get=async()=>({deliveries:[]});
  h.ctx.API.post=async(url)=>{
    if(url==='/api/abs/preview'){return {preview_id:'p1',output_bytes:100,base_url:'http://abs.test:13378',library_id:'lib_1',folder_id:'fol_1',export_file:'cloned_audiobook.mp3',sha256:'s',input_revision:'r',title:'Book',author:'',series:''};}
    return {status:'sent',output_bytes:100,sha256:'s'};
  };
  await h.ctx.previewAbsSend();
  h.el('abs-right-to-share').checked=true;
  h.ctx.updateAbsSendEnabled();
  await h.ctx.sendAbsExport();
  assert.strictEqual(vm.runInContext('absSending',h.ctx),false,'missing cancel button does not deadlock absSending');
  assert.deepStrictEqual(errors,[],'missing cancel button does not fail send');
}

// Verify stale cancel/reconcile/discard (resolve and reject) after a book switch do not overwrite status, toast, or post stale discard.
{
  const h=makeContext();
  let resolveCancel=null,resolveReconcile=null,resolveConfirm=null,resolveDiscardPost=null;
  let rejectCancel=null,rejectReconcile=null,rejectDiscardPost=null;
  let discardPosts=0,deliveryGets=0,actionErrors=0;
  h.ctx.showActionError=()=>{actionErrors+=1;};
  h.ctx.showConfirm=()=>new Promise(resolve=>{resolveConfirm=resolve;});
  h.ctx.API.get=async()=>{deliveryGets+=1;return {deliveries:[]};};
  let cancelCount=0,reconcileCount=0;
  h.ctx.API.post=(url)=>{
    if(url==='/api/abs/cancel'){
      cancelCount+=1;
      return new Promise((resolve,reject)=>{if(cancelCount===1){resolveCancel=resolve;}else{rejectCancel=reject;}});
    }
    if(url==='/api/abs/reconcile'){
      reconcileCount+=1;
      return new Promise((resolve,reject)=>{if(reconcileCount===1){resolveReconcile=resolve;}else{rejectReconcile=reject;}});
    }
    if(url==='/api/abs/discard'){
      discardPosts+=1;
      if(discardPosts===1){return new Promise(resolve=>{resolveDiscardPost=resolve;});}
      if(discardPosts===2){return new Promise((resolve,reject)=>{rejectDiscardPost=reject;});}
      return Promise.resolve({});
    }
    throw new Error('unexpected POST '+url);
  };
  vm.runInContext('absSendingPreviewId = "p1";',h.ctx);
  // Start discard #1 and #2 before confirm resolves so their POSTs are in flight when epoch changes.
  const pDiscardPostOk=h.ctx.discardAbsDelivery('d1');
  resolveConfirm(true);
  await new Promise(resolve=>setImmediate(resolve));
  const pDiscardPostErr=h.ctx.discardAbsDelivery('d2');
  resolveConfirm(true);
  await new Promise(resolve=>setImmediate(resolve));
  assert.strictEqual(discardPosts,2);
  const pCancelOk=h.ctx.cancelAbsSend();
  const pCancelErr=h.ctx.cancelAbsSend();
  const pReconcileOk=h.ctx.reconcileAbsDelivery('d1');
  const pReconcileErr=h.ctx.reconcileAbsDelivery('d2');
  const pDiscardPreConfirm=h.ctx.discardAbsDelivery('d3');
  h.ctx.chunkSnapshotBookToken='b'.repeat(64);
  h.ctx.resetAbsPreview();
  h.el('abs-status').textContent='new-book-status';
  resolveCancel({});
  rejectCancel(new Error('stale cancel err'));
  resolveReconcile({status:'sent'});
  rejectReconcile(new Error('stale reconcile err'));
  resolveDiscardPost({});
  rejectDiscardPost(new Error('stale discard err'));
  resolveConfirm(true);
  await Promise.all([pCancelOk,pCancelErr,pReconcileOk,pReconcileErr,pDiscardPostOk,pDiscardPostErr,pDiscardPreConfirm]);
  assert.strictEqual(h.el('abs-status').textContent,'new-book-status','stale cancel/reconcile/discard must not overwrite status');
  assert.strictEqual(discardPosts,2,'stale discard confirmation after a book switch must not POST');
  assert.strictEqual(deliveryGets,0,'stale reconcile/discard must not refresh deliveries');
  assert.strictEqual(actionErrors,0,'stale cancel/reconcile/discard rejections must not show error toasts');
}

// Verify late cancelAbsSend settling after sendAbsExport completes on the same epoch does not overwrite outcome or toast.
{
  const h=makeContext();
  let resSend,resCancel,rejCancel,cancelN=0,errors=0;
  h.ctx.showActionError=()=>{errors+=1;};
  h.ctx.API.get=()=>new Promise(()=>{});
  h.ctx.API.post=(url)=>{
    if(url==='/api/abs/preview'){return Promise.resolve({preview_id:'p1',output_bytes:100,base_url:'http://abs.test:13378',library_id:'lib_1',folder_id:'fol_1',export_file:'cloned_audiobook.mp3',sha256:'s',input_revision:'r',title:'Book',author:'',series:''});}
    if(url==='/api/abs/send'){return new Promise(r=>{resSend=r;});}
    if(url==='/api/abs/cancel'){cancelN+=1;return new Promise((res,rej)=>{if(cancelN===1){resCancel=res;}else{rejCancel=rej;}});}
    throw new Error('unexpected POST '+url);
  };
  h.el('abs-server-url').value='http://abs.test:13378';
  h.el('abs-library').appendChild({value:'lib_1'});
  h.el('abs-folder').appendChild({value:'fol_1'});
  h.el('abs-export-format').appendChild({value:'cloned_audiobook.mp3'});
  h.el('abs-title').value='Book';
  await h.ctx.previewAbsSend();
  h.el('abs-right-to-share').checked=true;
  h.ctx.updateAbsSendEnabled();
  const pSend=h.ctx.sendAbsExport();
  const pCancelOk=h.ctx.cancelAbsSend();
  const pCancelErr=h.ctx.cancelAbsSend();
  resSend({status:'sent',output_bytes:100,sha256:'s'});
  await pSend;
  assert.match(h.el('abs-status').textContent,/Delivered/);
  resCancel({cancelling:true});
  rejCancel(new Error('too late'));
  await Promise.all([pCancelOk,pCancelErr]);
  assert.match(h.el('abs-status').textContent,/Delivered/,'late cancel resolve does not overwrite completed send status');
  assert.strictEqual(errors,0,'late cancel reject does not toast after send completes');
}

// Verify late cancelAbsSend for an older upload settling during a newer active upload does not overwrite or toast.
{
  const h=makeContext();
  let seq=0,sendSettles=[],cancelSettles=[],errors=0;
  h.ctx.showActionError=()=>{errors+=1;};
  h.ctx.API.get=async()=>({deliveries:[]});
  h.ctx.API.post=(url)=>{
    if(url==='/api/abs/preview'){seq+=1;return Promise.resolve({preview_id:'p'+seq,output_bytes:100,base_url:'http://abs.test:13378',library_id:'lib_1',folder_id:'fol_1',export_file:'cloned_audiobook.mp3',sha256:'s',input_revision:'r',title:'Book',author:'',series:''});}
    if(url==='/api/abs/send'){return new Promise(r=>{sendSettles.push(r);});}
    if(url==='/api/abs/cancel'){return new Promise((res,rej)=>{cancelSettles.push({res,rej});});}
    throw new Error('unexpected POST '+url);
  };
  h.el('abs-server-url').value='http://abs.test:13378';
  h.el('abs-library').appendChild({value:'lib_1'});
  h.el('abs-folder').appendChild({value:'fol_1'});
  h.el('abs-export-format').appendChild({value:'cloned_audiobook.mp3'});
  h.el('abs-title').value='Book';
  await h.ctx.previewAbsSend();
  h.el('abs-right-to-share').checked=true;
  h.ctx.updateAbsSendEnabled();
  const pSend1=h.ctx.sendAbsExport();
  const pCancel1Ok=h.ctx.cancelAbsSend();
  const pCancel1Err=h.ctx.cancelAbsSend();
  sendSettles[0]({status:'sent',output_bytes:100,sha256:'s'});
  await pSend1;
  await h.ctx.previewAbsSend();
  h.el('abs-right-to-share').checked=true;
  h.ctx.updateAbsSendEnabled();
  const pSend2=h.ctx.sendAbsExport();
  const sending2Status=h.el('abs-status').textContent;
  cancelSettles[0].res({cancelling:true});
  cancelSettles[1].rej(new Error('stale p1 cancel failed'));
  await Promise.all([pCancel1Ok,pCancel1Err]);
  assert.strictEqual(h.el('abs-status').textContent,sending2Status,'stale cancel from upload 1 must not overwrite active upload 2 status');
  assert.strictEqual(errors,0,'stale cancel error from upload 1 must not toast during active upload 2');
  sendSettles[1]({status:'sent',output_bytes:100,sha256:'s'});
  await pSend2;
}

// Verify cancelAbsSend still reports errors on the same epoch when send is still active or when cancelling from preview state.
{
  const h=makeContext();
  const errors=[];
  h.ctx.showActionError=(title)=>{errors.push(title);};
  let resSend=null;
  h.ctx.API.get=async()=>({deliveries:[]});
  h.ctx.API.post=(url)=>{
    if(url==='/api/abs/preview'){return Promise.resolve({preview_id:'p1',output_bytes:100,base_url:'http://abs.test:13378',library_id:'lib_1',folder_id:'fol_1',export_file:'cloned_audiobook.mp3',sha256:'s',input_revision:'r',title:'Book',author:'',series:''});}
    if(url==='/api/abs/send'){return new Promise(r=>{resSend=r;});}
    if(url==='/api/abs/cancel'){return Promise.reject(new Error('cancel failed'));}
    throw new Error('unexpected POST '+url);
  };
  h.el('abs-server-url').value='http://abs.test:13378';
  h.el('abs-library').appendChild({value:'lib_1'});
  h.el('abs-folder').appendChild({value:'fol_1'});
  h.el('abs-export-format').appendChild({value:'cloned_audiobook.mp3'});
  h.el('abs-title').value='Book';
  await h.ctx.previewAbsSend();
  await h.ctx.cancelAbsSend();
  assert.deepStrictEqual(errors,['Could not cancel the send'],'cancel error toasts when not sending');
  h.el('abs-right-to-share').checked=true;
  h.ctx.updateAbsSendEnabled();
  const pSend=h.ctx.sendAbsExport();
  await h.ctx.cancelAbsSend();
  assert.strictEqual(errors.length,2,'cancel error toasts while send is still active');
  resSend({status:'sent',output_bytes:100,sha256:'s'});
  await pSend;
}

// Verify loadAbsDeliveries ignores response and errors when book token changes even without resetAbsPreview.
{
  const h=makeContext();
  let resolveDeliveries=null,rejectDeliveries=null,errors=0;
  h.ctx.showActionError=()=>{errors+=1;};
  let n=0;
  h.ctx.API.get=()=>{n+=1;return new Promise((res,rej)=>{if(n===1){resolveDeliveries=res;}else{rejectDeliveries=rej;}});};
  const pendingOk=h.ctx.loadAbsDeliveries();
  const pendingErr=h.ctx.loadAbsDeliveries();
  h.ctx.chunkSnapshotBookToken='b'.repeat(64);
  h.el('abs-status').textContent='book-b-status';
  resolveDeliveries({deliveries:[{id:'d1',export_file:'cloned_audiobook.mp3',title:'Book A',status:'sent',output_bytes:100,sha256:'s'}]});
  rejectDeliveries(new Error('book A error'));
  await Promise.all([pendingOk,pendingErr]);
  assert.strictEqual(h.el('abs-status').textContent,'book-b-status','deliveries response for previous book token ignored');
  assert.strictEqual(h.el('abs-deliveries').children.length,0,'previous book deliveries not rendered');
  assert.strictEqual(errors,0,'stale deliveries error for previous book token ignored');
}

// Verify previewAbsSend rejects silently when book token changes without resetAbsPreview.
{
  const h=makeContext();
  let rejectPreview=null,errors=0;
  h.ctx.showActionError=()=>{errors+=1;};
  h.el('abs-server-url').value='http://abs.test:13378';
  h.el('abs-library').appendChild({value:'lib_1'});
  h.el('abs-folder').appendChild({value:'fol_1'});
  h.el('abs-title').value='Book';
  h.ctx.API.post=()=>new Promise((_,rej)=>{rejectPreview=rej;});
  const pending=h.ctx.previewAbsSend();
  h.ctx.chunkSnapshotBookToken='b'.repeat(64);
  h.el('abs-status').textContent='book-b-status';
  rejectPreview(new Error('book A preview error'));
  await pending;
  assert.strictEqual(h.el('abs-status').textContent,'book-b-status','stale preview rejection ignored after book change');
  assert.strictEqual(errors,0,'stale preview rejection does not toast after book change');
}

// Verify null and non-object progress replies do not crash or render undefined bytes.
{
  const h=makeContext();
  let pollFn=null;
  let progressReply=null;
  h.ctx.setInterval=(fn)=>{pollFn=fn;return 1;};
  h.ctx.API.get=async()=>progressReply;
  h.el('abs-server-url').value='http://abs.test:13378';
  h.el('abs-library').appendChild({value:'lib_1'});
  h.el('abs-folder').appendChild({value:'fol_1'});
  h.el('abs-export-format').appendChild({value:'cloned_audiobook.mp3'});
  h.el('abs-title').value='Book';
  let resolveSend=null;
  h.ctx.API.post=(url)=>{
    if(url==='/api/abs/preview'){return Promise.resolve({preview_id:'p1',output_bytes:100,base_url:'http://abs.test:13378',library_id:'lib_1',folder_id:'fol_1',export_file:'cloned_audiobook.mp3',sha256:'s',input_revision:'r',title:'Book',author:'',series:''});}
    return new Promise(resolve=>{resolveSend=resolve;});
  };
  await h.ctx.previewAbsSend();
  h.el('abs-right-to-share').checked=true;
  h.ctx.updateAbsSendEnabled();
  const pSend=h.ctx.sendAbsExport();
  progressReply=null;
  await pollFn();
  assert.strictEqual(h.el('abs-progress').textContent,'','null progress reply leaves progress blank');
  progressReply={progress:'bad'};
  await pollFn();
  assert.strictEqual(h.el('abs-progress').textContent,'','primitive progress reply must not render undefined bytes');
  progressReply={progress:[]};
  await pollFn();
  assert.strictEqual(h.el('abs-progress').textContent,'','array progress reply must not render undefined bytes');
  progressReply={progress:{}};
  await pollFn();
  assert.strictEqual(h.el('abs-progress').textContent,'','empty progress reply must not render undefined bytes');
  progressReply={progress:{sent:'oops',total:100}};
  await pollFn();
  assert.strictEqual(h.el('abs-progress').textContent,'','non-finite sent must not render NaN progress');
  progressReply={progress:{sent:50,total:Infinity}};
  await pollFn();
  assert.strictEqual(h.el('abs-progress').textContent,'Uploading 50 bytes.','non-finite total falls back to bytes-only progress');
  progressReply={progress:{sent:50,total:'100'}};
  await pollFn();
  assert.strictEqual(h.el('abs-progress').textContent,'Uploading 50 bytes.','non-numeric total falls back to bytes-only progress');
  resolveSend({status:'sent',output_bytes:100,sha256:'s',export_file:'cloned_audiobook.mp3',title:'Book'});
  await pSend;
}
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_valid_abs_workflow_parity(self):
        self._run(_HARNESS + r'''
const h=makeContext();
const base='http://abs.test:13378';
const deliveries=[
  {id:'d1',export_file:'cloned_audiobook.mp3',title:'Test Book',status:'sent',output_bytes:100,sha256:'sha1'},
  {id:'d2',export_file:'audiobook.m4b',title:'Test Book',status:'unknown',verification_pending:true,
   upload_accepted_at:10,verification_note:'Pending verification.',output_bytes:200,sha256:'sha2'},
];
let sendOutcome={status:'sent',output_bytes:100,sha256:'sha1',export_file:'cloned_audiobook.mp3',title:'Test Book'};
let pollFn=null;
let cleared=0;
h.ctx.setInterval=(fn)=>{pollFn=fn;return 1;};
h.ctx.clearInterval=()=>{cleared+=1;};
h.ctx.API.get=async url=>{
  h.calls.push(['GET',url]);
  if(url.startsWith('/api/abs/libraries')){
    return {base_url:base,libraries:[{id:'lib_1',name:'Main',folders:[{id:'fol_1',fullPath:'/books'}]}]};
  }
  if(url.startsWith('/api/abs/progress')){return {progress:{sent:25,total:100}};}
  if(url.startsWith('/api/abs/deliveries')){return {deliveries};}
  throw new Error('unexpected GET '+url);
};
h.ctx.API.post=async(url,body)=>{
  h.calls.push(['POST',url,body]);
  if(url==='/api/abs/config'){
    return {base_url:base,has_key:true,key_store:'OS credential store',library_id:body.library_id,folder_id:body.folder_id};
  }
  if(url==='/api/abs/preview'){
    return {preview_id:'p1',book_token:'a'.repeat(64),export_file:body.export_file,base_url:base,
      library_id:body.library_id,folder_id:body.folder_id,title:body.title,author:body.author,series:body.series,
      sha256:'sha1',output_bytes:100,input_revision:'r1'};
  }
  if(url==='/api/abs/send'){return sendOutcome;}
  if(url==='/api/abs/cancel'){return {preview_id:body.preview_id,cancelling:true};}
  throw new Error('unexpected POST '+url);
};
(async()=>{
h.el('abs-server-url').value=base;
h.el('abs-api-key').value='secret';
await h.ctx.loadAbsLibraries();
assert.strictEqual(h.el('abs-library').value,'lib_1');
assert.strictEqual(h.el('abs-folder').value,'fol_1');
await h.ctx.saveAbsConfig();
assert.strictEqual(h.el('abs-api-key').value,'');
assert.match(h.el('abs-status').textContent,/Server saved/);
h.el('abs-export-format').appendChild({value:'cloned_audiobook.mp3'});
h.el('abs-title').value='Test Book';
for (const [outcome, pattern] of [
  [{status:'sent',output_bytes:100,sha256:'sha1'}, /Delivered/],
  [{status:'failed',output_bytes:100,sha256:'sha1'}, /Send refused before delivery/],
  [{status:'unknown',output_bytes:100,sha256:'sha1'}, /Outcome unknown/],
  [{status:'unknown',verification_pending:true,output_bytes:100,sha256:'sha1'}, /Upload accepted; verify delivery/],
]) {
  sendOutcome=outcome;
  await h.ctx.previewAbsSend();
  h.el('abs-right-to-share').checked=true;
  h.ctx.updateAbsSendEnabled();
  await h.ctx.sendAbsExport();
  assert.match(h.el('abs-status').textContent,pattern);
}
await h.ctx.previewAbsSend();
await h.ctx.cancelAbsSend();
assert.match(h.el('abs-status').textContent,/Cancel requested/);
await h.ctx.loadAbsDeliveries();
assert.strictEqual(h.el('abs-deliveries').children.length,2);
assert.match(h.el('abs-status').textContent,/2 records/);
assert.strictEqual(cleared,4);
console.log('ok');
})().catch(error=>{console.error(error);process.exit(1);});
''')

    def test_get_abs_book_token_ignores_undeclared_current_book_token(self):
        self._run(_HARNESS + r'''
const h=makeContext();
assert.strictEqual(h.ctx.getAbsBookToken(),'a'.repeat(64));
h.ctx.chunkSnapshotBookToken='';
h.ctx.currentBookToken='legacy-should-be-ignored';
assert.strictEqual(h.ctx.getAbsBookToken(),'');
delete h.ctx.chunkSnapshotBookToken;
assert.strictEqual(h.ctx.getAbsBookToken(),'');
assert(!fs.readFileSync(process.argv[1],'utf8').includes('currentBookToken'));
console.log('ok');
''')


if __name__ == '__main__':
    unittest.main()
