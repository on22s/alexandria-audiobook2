"""The cast view says that an older version built the cast, and rebuilds it only after a click and a confirmation (#3778).

This runs the real cast-list code of the page with a small DOM and a small server. A test presses the button by running the
onclick text of the notice, so a renamed handler fails here too.
"""
from pathlib import Path
import subprocess
import unittest

from tests.frontend_source import build_frontend_js_dir

SOURCE = build_frontend_js_dir() / 'app-core.js'
PAGE = r'''
const assert=require('assert'),fs=require('fs'),vm=require('vm'),path=require('path');
const source=fs.readFileSync(process.argv[1],'utf8'),i18n=fs.readFileSync(path.join(path.dirname(process.argv[1]),'app-i18n.js'),'utf8');
const slice=(from,to)=>{const a=source.indexOf(from),b=source.indexOf(to,a);assert(a>=0&&b>a,from);return source.slice(a,b);};
const OLD={cast:[{name:'ALICE',aliases:[]}],count:1,written:'2026-10-03T10:00:00',edited:false,built_by_older_version:true};
const NEW={cast:[{name:'ALICE',aliases:[]},{name:'BOB',aliases:[]}],count:2,written:'2026-12-28T10:00:00',edited:false};
function open(reply){
 const page={reply,posts:[],toasts:[],confirms:[],answer:true,saved:{status:'saved',count:1},rows:[['ALICE','']],done:null};
 const elements={},el=id=>elements[id]||(elements[id]={style:{display:'none'},innerHTML:'',disabled:false,textContent:'',setAttribute(){},getAttribute(){return null;},removeAttribute(){}});
 const c={currentBookFilename:'A.txt',currentTabName:'setup',currentIsRemote:false,
  document:{getElementById:el,querySelector:s=>el(s.slice(1)),querySelectorAll:()=>page.rows.map(v=>({querySelector:s=>({value:v[s==='.cast-list-name'?0:1]})}))},
  API:{get:async()=>page.reply,post:async(url,body)=>{page.posts.push([url,body]);return page.saved;}},
  escapeHtml:v=>String(v).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'),
  showToast:(text,type)=>page.toasts.push([text,type]),showConfirm:async(text,options)=>{page.confirms.push([text,options]);return typeof page.answer==='function'?page.answer():page.answer;},
  confirmIfRemote:async()=>true,cancelTask(){},_isStripFrontMatterChecked:()=>true,
  pollScriptLogs:(task,done)=>{page.done=done;}};
 c.window=c;vm.createContext(c);vm.runInContext(i18n,c);
 vm.runInContext(slice('function getLoadedScriptSourceFilename()','window.startBookPreflight'),c);
 vm.runInContext(slice('function showActionError(','function showConfirm('),c);
 vm.runInContext(slice('let castListLoaded =','let characterAliasesLoaded'),c);
 return Object.assign(page,{c,el,run:text=>vm.runInContext(text,c),status:()=>el('cast-list-status').innerHTML.replace(/<div [^>]* hidden>.*?<\/div>/s,''),   // what the user sees
  press:()=>{const click=/onclick="([^"]+)"/.exec(page.status());assert(click,'the notice has a button');return vm.runInContext(click[1],c);}});
}
let finished=false;process.on('beforeExit',()=>assert(finished,'all assertions must finish'));
(async()=>{
'''
END = r'''
finished=true;})().catch(error=>{console.error(error);process.exitCode=1;});'''


class CastOlderVersionUiTests(unittest.TestCase):
    def run_page(self, script):
        result = subprocess.run(['node', '-e', PAGE + script + END, str(SOURCE)], capture_output=True, text=True, timeout=30)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_only_an_old_cast_has_the_notice_and_loading_sends_nothing(self):
        self.run_page(r'''
 for(const show of [false,true]){
  const page=open(OLD);await page.c.loadCastList(show);
  assert(page.status().includes('1 people'),'the usual line stays');
  assert(page.status().includes('An older version of the app built this cast list.'));
  assert(page.status().includes('You can keep this list or rebuild it.'));
  assert(page.status().includes('>Rebuild cast list</button>'));
  assert.deepStrictEqual([page.posts,page.confirms,page.toasts],[[],[],[]],'nothing starts by itself');
  page.reply=NEW;await page.c.loadCastList(show);
  assert(page.status().includes('2 people'));assert(!page.status().includes('older version')&&!page.status().includes('onclick'));
  page.reply={cast:null};await page.c.loadCastList(show);assert(!page.status().includes('older version'));
 }''')

    def test_the_notice_is_plain_text_and_stays_next_to_an_identity_warning(self):
        self.run_page(r'''
 const page=open({...OLD,identity_collisions:[{kind:'canonical',variants:['JOSE','JOSÉ']}]});
 const real=page.c.t;page.c.t=(key,english,values)=>key.startsWith('script.cast_list.older')||key==='script.cast_list.rebuild'?'<img src=x>':real(key,english,values);
 await page.c.loadCastList(false);
 assert(!page.status().includes('<img'));assert.strictEqual(page.status().split('&lt;img').length,3);
 assert(page.status().includes('alert-info')&&page.status().includes('alert-warning')&&page.status().includes('JOSÉ'));''')

    def test_a_saved_edit_keeps_the_notice_if_the_server_says_so(self):
        self.run_page(r'''
 const page=open(OLD);await page.c.loadCastList(true);
 page.saved={status:'saved',count:1,built_by_older_version:true};page.rows=[['ALICE','AL']];await page.c.saveCastList();
 assert(page.status().includes('1 people, edited')&&page.status().includes('older version'));
 page.saved={status:'saved',count:1};await page.c.saveCastList();
 assert(page.status().includes('1 people, edited')&&!page.status().includes('older version'));
 assert(page.posts.every(([url])=>url==='/api/cast_list'),'a save is no rebuild');''')

    def test_a_click_asks_first_and_then_builds_once(self):
        self.run_page(r'''
 const page=open(OLD);await page.c.loadCastList(true);
 page.answer=false;await page.press();
 assert.strictEqual(page.posts.length,0,'Cancel sends nothing');assert(page.status().includes('older version'),'the notice stays');
 const [text,options]=page.confirms[0];
 for(const part of ['replaces the saved one','changes you made by hand','speaker names can change','finished lines can become pending','you keep the saved list']){assert(text.includes(part),part);}
 assert.deepStrictEqual({...options},{title:'Rebuild cast list?',actionLabel:'Rebuild',danger:true});
 page.answer=true;await page.press();
 assert.strictEqual(JSON.stringify(page.posts),JSON.stringify([['/api/cast_list/build',{strip_front_matter:true}]]));
 assert(page.el('btn-build-cast-list').disabled);assert.strictEqual(page.el('btn-cancel-cast-list').style.display,'inline-block');
 await page.press();assert.strictEqual(page.posts.length,1);assert.strictEqual(page.confirms.length,2,'no second question during a build');
 assert(page.toasts.at(-1)[0].includes('already being built'));
 await page.done();assert(page.status().includes('older version'),'a failed build keeps the old cast and its notice');
 page.reply=NEW;await page.done();assert(!page.status().includes('older version')&&page.status().includes('2 people'));
 assert(page.el('cast-list-panel').innerHTML.includes('BOB'),'the editor shows the new cast');''')

    def test_edits_another_request_or_another_book_stop_the_rebuild(self):
        self.run_page(r'''
 const start=async()=>{const page=open(OLD);await page.c.loadCastList(true);return page;};
 let page=await start();page.rows=[['ALICE','my edit']];await page.press();
 assert.deepStrictEqual([page.confirms.length,page.posts.length],[0,0],'unsaved edits come first');assert(page.toasts[0][0].includes('edits are still here'));
 page=await start();page.run('castListMutationPending=true');await page.press();assert.deepStrictEqual([page.confirms.length,page.posts.length,page.toasts.length],[0,0,1]);
 for(const [name,change,toast] of [
   ['the book',p=>{p.c.currentBookFilename='B.txt';},'The loaded book changed'],
   ['an edit',p=>{p.rows=[['ALICE','my edit']];},'edits are still here'],
   ['a build',p=>{p.el('btn-build-cast-list').disabled=true;},'already being built']]){
  page=await start();page.answer=()=>{change(page);return true;};await page.press();
  assert.strictEqual(page.confirms.length,1,name);assert.strictEqual(page.posts.length,0,name+' changed during the question');assert(page.toasts[0][0].includes(toast),name);
 }
 page=await start();page.el('cast-list-panel').style.display='none';page.rows=[['ALICE','closed editor']];await page.press();assert.strictEqual(page.posts.length,1,'a closed editor has nothing to lose');
 page=await start();page.run('clearCastListEditor()');page.rows=[];await page.c.loadCastList(false);await page.press();assert.strictEqual(page.posts.length,1,'after a book switch the empty editor has nothing to lose');
 page=await start();page.c.confirmIfRemote=async()=>false;await page.press();assert.strictEqual(page.posts.length,0,'the question about costs still counts');''')

    def test_quick_clicks_ask_once_and_a_missing_book_asks_nothing(self):
        self.run_page(r'''
 const page=open(OLD);await page.c.loadCastList(true);
 page.c.currentBookFilename='';await page.press();
 assert.deepStrictEqual([page.confirms.length,page.posts.length,page.toasts.length],[0,0,1]);assert(page.toasts[0][0].includes('Select or upload a book'));
 page.c.currentBookFilename='A.txt';
 for(const question of ['showConfirm','confirmIfRemote']){       // the question about the list, then the one about costs
  const real=page.c[question];let answer,asked=0;page.posts.length=0;page.confirms.length=0;page.el('btn-build-cast-list').disabled=false;
  page.c[question]=()=>{asked++;return new Promise(done=>{answer=done;});};
  const clicks=[page.press(),page.press()];for(let turn=0;turn<5;turn++){await null;}clicks.push(page.press());
  assert.strictEqual(asked,1,question);answer(true);await Promise.all(clicks);
  assert.deepStrictEqual([page.posts.length,page.confirms.length],[1,question==='showConfirm'?0:1],question);page.c[question]=real;
 }
 page.el('btn-build-cast-list').disabled=false;page.c.showConfirm=async()=>{throw new Error('the dialog failed');};
 await assert.rejects(page.press());page.c.showConfirm=async()=>true;await page.press();assert.strictEqual(page.posts.length,2,'an error doesn\'t block the button for good');''')


if __name__ == '__main__':
    unittest.main()
