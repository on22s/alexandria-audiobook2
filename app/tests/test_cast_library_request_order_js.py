"""Actual cast creation and library reads reject superseded list responses."""
from pathlib import Path
import subprocess
import unittest
from tests.frontend_source import build_frontend_js_dir
SOURCE = (build_frontend_js_dir() / 'app-core.js')


class CastLibraryRequestOrderJsTests(unittest.TestCase):
    def test_a_failed_delete_refresh_keeps_a_later_selection_and_rejects_an_older_read(self):
        code = r'''
const assert = require('node:assert/strict');
const {setup, settle} = require(process.argv[1]);
const {test} = require('node:test');
test('an older library cannot bring the deleted cast back', async () => {
    const f = setup(), initial = f.ui.loadCastLibrary();
    const before = {casts: [...f.ui._voiceLibrary.casts, {name: 'CastC', members: []}], shared: [], current_characters: []};
    f.reads[0].resolve({...before});
    await initial;
    const old = f.ui.loadCastLibrary();
    const done = f.ui.deleteCast();
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(f.requests[0].path, '/api/voice_library/casts/CastA');
    f.change('CastC');
    await settle(f.matchOpenBook(), 'Hero');
    const review = f.snapshot()[0];
    let cleared = 0;
    f.ui.clearVoiceSuggestions = () => cleared++;
    f.requests[0].resolve({});
    await new Promise(resolve => setImmediate(resolve));
    f.reads[2].reject(Error('offline'));
    await done;
    f.reads[1].resolve(before);
    await old;
    assert.equal(f.ui._selectedCast, 'CastC');
    assert.equal(cleared, 0);
    assert.equal(f.snapshot()[0], review);
    assert.equal(f.ui._castApplyContext.cast, 'CastC');
    assert.match(f.elements['cast-select'].innerHTML, /value="CastC" selected/);
    assert.doesNotMatch(f.elements['cast-select'].innerHTML, /CastA/);
    assert.deepEqual(Array.from(f.ui._voiceLibrary.casts, cast => cast.name), ['CastB', 'CastC']);
    assert.match(f.snapshot()[1], /Cast deleted.*Voice reload failed/);
});
'''
        page = Path(__file__).with_name('cast_panel_page.cjs')
        result = subprocess.run(['node', '-e', code, str(page), str(SOURCE)], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_creation_and_current_book_keep_newer_library_despite_old_response(self):
        code = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert'),source=fs.readFileSync(process.argv[1],'utf8');
const elements={},reads=[],toasts=[],statuses=[];let cleared=0,painted=0;
const el=id=>elements[id]||(elements[id]={innerHTML:'',disabled:false,value:'A'});
const c={window:null,currentBookFilename:'book-A',_selectedCast:'A',document:{getElementById:el},escapeHtml:String,API:{get:()=>new Promise((resolve,reject)=>reads.push({resolve,reject})),post:async()=>({})},clearVoiceSuggestions:()=>cleared++,renderCastMembers:()=>painted++,showPresetEditor:async()=>({name:'B'}),showToast:(...args)=>toasts.push(args),setCastStatus:(...args)=>statuses.push(args)};c.window=c;(vm.createContext(c),c.t=c.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),c.formatUiSafetyText=c.formatUiSafetyText||((key,english,values=Object())=>c.t(key,english,values)),c.tSafety=c.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',c.t(key,english,values)],['secondary',null]])),c);
let a=source.indexOf('async function loadCastLibrary()');vm.runInContext(source.slice(a,source.indexOf('function onCastChange()',a)),c);
a=source.indexOf('async function createCast()');vm.runInContext(source.slice(a,source.indexOf('async function deleteCast()',a)),c);
const old={casts:[{name:'A'}],current_characters:[{name:'Old',line_count:10}]},fresh={casts:[{name:'A'},{name:'B'}],current_characters:[{name:'New',line_count:5}]};const turn=()=>new Promise(resolve=>setImmediate(resolve));
(async()=>{
const older=c.loadCastLibrary(),create=c.createCast();await turn();assert.strictEqual(reads.length,2);reads[1].resolve(fresh);await create;assert.strictEqual(c._selectedCast,'B');const newerMarkup=el('cast-select').innerHTML;reads[0].resolve(old);await older;assert.strictEqual(c._selectedCast,'B');assert.strictEqual(el('cast-select').innerHTML,newerMarkup);assert.strictEqual(c._voiceLibrary,fresh);assert.strictEqual(cleared,0);
const n=reads.length,oldError=c.loadCastLibrary(),latest=c.loadCastLibrary();reads[n+1].resolve(fresh);await latest;reads[n].reject(Error('superseded read'));await oldError;
const count=reads.length,before=painted,previous=c._voiceLibrary,wrongBook=c.loadCastLibrary();c.currentBookFilename='book-B';reads[count].resolve(old);await wrongBook;assert.strictEqual(c._voiceLibrary,previous);assert.strictEqual(painted,before);
const current=reads.length,failing=c.loadCastLibrary();reads[current].reject(Error('current failure'));await assert.rejects(failing,/current failure/);
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
        result = subprocess.run(['node', '-e', code, str(SOURCE)], capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
