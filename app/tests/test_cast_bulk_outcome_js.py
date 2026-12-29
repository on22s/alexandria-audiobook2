"""Bulk cast UI reports successful and failed books separately."""
from pathlib import Path
import subprocess
import unittest
from tests.frontend_source import build_frontend_js_dir
SOURCE = (build_frontend_js_dir() / 'app-core.js')


class CastBulkOutcomeJsTests(unittest.TestCase):
    def test_all_failed_partial_success_and_empty_results_have_honest_headings(self):
        code = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert'),source=fs.readFileSync(process.argv[1],'utf8');const panel={innerHTML:''},statuses=[];let reply;
const c={window:{_selectedCast:'A'},document:{getElementById:()=>panel},_collectCastApplyMapping:()=>({Alice:'role'}),API:{post:async()=>reply},setCastStatus:(text,error)=>statuses.push({text,error}),getCastApplyWarningsHtml:()=>'',escapeHtml:String};(vm.createContext(c),c.t=c.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),c.formatUiSafetyText=c.formatUiSafetyText||((key,english,values=Object())=>c.t(key,english,values)),c.tSafety=c.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',c.t(key,english,values)],['secondary',null]])),c);const a=source.indexOf('let castApplyBulkPending =');vm.runInContext(source.slice(a,source.indexOf('// Identity anchors that take over',a)),c);
(async()=>{
for(const [results,expected,isError] of [
 [[{name:'Missing A',count:0,error:'Saved script not found'},{name:'Missing B',count:0,error:'Saved script not found'}],'No books updated; 2 failed',true],
 [[{name:'Saved',count:2},{name:'Missing',count:0,error:'Saved script not found'}],'Applied to 1 book; 1 failed',true],
 [[{name:'Saved',count:2}],'Applied to 1 book',false],
 [[],'No books updated',true]]){
 reply={results};await c.submitCastApplyBulk(['A','B'],'A',()=>true);const status=statuses.at(-1);assert(status.text.includes(expected),status.text);assert.strictEqual(!!status.error,isError);assert(panel.innerHTML.includes(expected),panel.innerHTML);if(isError){assert(!status.text.includes('text-success'));}
}
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
        result = subprocess.run(['node', '-e', code, str(SOURCE)], capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_bulk_match_reviews_saved_books_without_current_book_context(self):
        code = r'''const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[1],'utf8'),panel={innerHTML:'',querySelector:()=>panel},button={},posts=[];
const c={dismissClosedCastBulkWork(){},renderCastBulkApplyState(){},window:{_selectedCast:'series'},document:{getElementById:id=>id==='cast-panel'?panel:id==='series-cast-card'?{open:true}:button,
querySelectorAll:()=>[{dataset:{name:'one'}},{dataset:{name:'two'}}]},API:{post:async(path,body)=>{posts.push({path,body});return{book_count:2,book_tokens:{one:'1',two:'2'},proposals:[{character:'Hero',match:{key:'hero'}}]};}},
_getCastMatchPool:()=>[],_renderCastMatchRows:rows=>rows.map(row=>row.character).join(','),escapeHtml:String,
getCastApplyWarningsHtml:()=>'',submitCastApplyBulk:(names,cast)=>posts.push({names,cast}),setCastStatus(){throw Error('unexpected status');}};
(vm.createContext(c),c.t=c.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),c.formatUiSafetyText=c.formatUiSafetyText||((key,english,values=Object())=>c.t(key,english,values)),c.tSafety=c.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',c.t(key,english,values)],['secondary',null]])),c);const a=source.indexOf('async function openCastApplyBulkMatch()');
vm.runInContext(source.slice(a,source.indexOf('let castApplyBulkPending',a)),c);
(async()=>{await c.openCastApplyBulkMatch();assert(panel.innerHTML.includes('2 selected books'));assert(panel.innerHTML.includes('Hero'));
assert.strictEqual(posts[0].path,'/api/voice_library/match_bulk');assert.deepStrictEqual(JSON.parse(JSON.stringify(posts[0].body)),{name:'series',script_names:['one','two']});
c.window._selectedCast='other';button.onclick();assert.strictEqual(posts[1].cast,'series');
assert.deepStrictEqual(Array.from(posts[1].names),['one','two']);})().catch(e=>{console.error(e);process.exitCode=1;});'''
        result = subprocess.run(['node', '-e', code, str(SOURCE)], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_bulk_match_and_apply_keep_the_reviewed_cast_and_books(self):
        fixture = Path(__file__).with_name('cast_bulk_match_fixture.js')
        result = subprocess.run(['node', str(fixture), str(SOURCE)], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
