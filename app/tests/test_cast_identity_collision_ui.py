"""The cast editor shows accent-fold identity rows, escaped, and clears them.

#2468: `get_cast_from_data` returns `identity_collisions` and `/api/cast_list`
now carries them, but nothing under `app/static/` read that key. This runs the
real `loadCastList`/`renderCastListStatus`/`saveCastList` code against a
synthetic DOM and API, because the regression is "the warning reaches the
status line", not "the JSON has a field".
"""
from pathlib import Path
import subprocess
import unittest
from tests.frontend_source import build_frontend_js_dir

SOURCE = (build_frontend_js_dir() / 'app-core.js')


class CastIdentityCollisionUiTests(unittest.TestCase):
    def test_loaded_and_saved_cast_rows_render_escaped_and_clear_on_clean_load(self):
        script = r'''
const assert=require('assert'),fs=require('fs'),vm=require('vm');
const source=fs.readFileSync(process.argv[1],'utf8');
const start=source.indexOf('let castListLoaded ='),end=source.indexOf('async function buildCastList()',start);
assert(start>=0&&end>start);
const editorStart=source.indexOf('function renderCastListStatus(');
const editorEnd=source.indexOf('let characterAliasesLoaded',editorStart);
assert(editorStart>=0&&editorEnd>editorStart);
let reply={cast:[{name:'JOSÉ',aliases:[]},{name:'JOSE',aliases:[]}],count:2,identity_collisions:[
 {kind:'canonical',variants:['JOSE','JOSÉ']},
 {kind:'alias',variants:['<script>window.xss=true</script>','JOSÉ'],
  owners:{'<script>window.xss=true</script>':'BOB','JOSÉ':'ALICE'}},
 {kind:'alias_canonical',variants:['<img src=x onerror=window.xss=true>','JOSÉ']}]};
const rows=[{querySelector:selector=>({value:selector==='.cast-list-name'?'JOSÉ':'JOSE'})}];
const status={removeAttribute(){}};
Object.defineProperty(status,'innerHTML',{get:()=>status.html||'',set:value=>status.html=String(value)});
Object.defineProperty(status,'textContent',{get:()=>(status.html||'').replace(/<[^>]*>/g,''),set:value=>status.html=String(value)});
const panel={style:{display:'none'},innerHTML:''};
const context={window:{},currentBookFilename:'book.txt',currentTabName:'setup',
 document:{getElementById:id=>id==='cast-list-panel'?panel:id==='cast-list-status'?status:null,
           querySelectorAll:selector=>selector==='#cast-list-rows .cast-list-row'?rows:[]},
 API:{get:async()=>reply,post:async()=>({status:'saved',count:1,
   identity_collisions:[{kind:'canonical',variants:['JOSE','JOSÉ']}]})},
 showToast(){},escapeHtml:value=>String(value).replace(/&/g,'&amp;').replace(/</g,'&lt;')
   .replace(/>/g,'&gt;').replace(/"/g,'&quot;'),
 t:(key,english,values=Object())=>Object.keys(values).reduce(
   (text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),
   String(english))};
context.window=context;
vm.createContext(context);vm.runInContext(source.slice(start,end),context);
vm.runInContext(source.slice(editorStart,editorEnd),context);
(async()=>{
 await context.loadCastList(false);
 assert(status.innerHTML.includes('alert alert-warning'),'collision row must render a warning');
 assert(status.innerHTML.includes('&lt;script&gt;'),'cast names must be escaped');
 assert(status.innerHTML.includes('&lt;img'),'alias names must be escaped');
 assert(!status.innerHTML.includes('<script>')&&!status.innerHTML.includes('<img'),'no raw markup');
 assert(status.innerHTML.includes('BOB')&&status.innerHTML.includes('ALICE'),'alias owners are shown');
 assert(!context.window.xss,'nothing executes');
 reply={cast:[{name:'MR. SMITH',aliases:[]},{name:'MR SMITH',aliases:[]}],count:2};
 await context.loadCastList(false);
 assert(!status.innerHTML.includes('alert-warning'),'case/punctuation variants are not fold rows');
 assert(status.innerHTML.includes('2 people'),'benign load still reports the cast');
 reply={cast:[{name:'ALICE',aliases:[]}],count:1};
 await context.loadCastList(false);await context.saveCastList();
 assert(status.innerHTML.includes('alert alert-warning'),'a save carrying rows keeps the warning');
 assert(status.innerHTML.includes('JOSÉ'),'saved warning names the cast spellings');
 reply={cast:null};
 await context.loadCastList(false);
 assert(!status.innerHTML.includes('alert-warning'),'no cast clears the warning');
 assert(status.textContent.includes('No cast list'),'no cast keeps its existing message');
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
        result = subprocess.run(['node', '-e', script, str(SOURCE)],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
