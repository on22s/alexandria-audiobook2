"""Actual cast match/apply handlers retain request, cast and book ownership."""
import json
from pathlib import Path
import subprocess
import unittest
from tests.frontend_source import build_frontend_js_dir
STATIC = Path(__file__).resolve().parent.parent / 'static'
SOURCE = (build_frontend_js_dir() / 'app-core.js')


class CastApplyContextJsTests(unittest.TestCase):
    def test_only_the_selected_cast_can_shadow_a_shared_key(self):
        code = r'''
const assert = require('node:assert/strict');
const {ui, change} = require(process.argv[1]).setup();
const shared = [{key: 'reader', name: 'Reader'}, {key: 'constructor', name: 'Reader'}];
ui._voiceLibrary.shared = shared;
ui._voiceLibrary.casts[0].members.push({key: 'reader', name: 'Local reader'});
const options = () => Array.from(ui._getCastMatchPool(), m => [m.key, m.name, m.source]);
assert.deepEqual(options(), [['reader', 'Local reader', 'cast'], ['constructor', 'Reader', 'shared'], ['CastAVoice', 'CastA', 'cast']]);
change('CastB');
assert.deepEqual(options(), [['reader', 'Reader', 'shared'], ['constructor', 'Reader', 'shared'], ['CastBVoice', 'CastB', 'cast']]);
'''
        page = Path(__file__).with_name('cast_panel_page.cjs')
        result = subprocess.run(['node', '-e', code, str(page), str(SOURCE)], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_both_dialogs_say_that_saved_voices_stay(self):
        source = SOURCE.read_text(encoding='utf-8')
        catalog = json.loads((STATIC / 'i18n/ui.en.json').read_text(encoding='utf-8'))
        for key in ('safety.voice.cast_apply_note2', 'safety.voice.cast_bulk_note2'):
            with self.subTest(key):
                self.assertIn('Their saved candidates are kept', catalog[key])
                self.assertIn(f't(\'{key}\', "{catalog[key]}")', source)

    def test_stale_matches_and_old_panel_submission_are_refused(self):
        code = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert'),source=fs.readFileSync(process.argv[1],'utf8');
const panel={innerHTML:''},select={value:'A'},posts=[],statuses=[],rows=[];const c={window:null,currentBookFilename:'book-A',_voiceSaveSnapshot:{book_token:'token-A'},_selectedCast:'A',document:{getElementById:id=>id==='cast-select'?select:panel,querySelectorAll:()=>rows,querySelector:()=>({value:'role'})},CSS:{escape:String},escapeHtml:String,API:{post:(path,body)=>new Promise((resolve,reject)=>posts.push({path,body,resolve,reject}))},setCastStatus:(...args)=>statuses.push(args),clearVoiceSuggestions(){},renderCastMembers:()=>panel.innerHTML='Current cast members',_getCastMatchPool:()=>[],_renderCastMatchRows:proposals=>proposals.map(p=>p.character).join(','),loadVoices:async()=>{}};c.window=c;(vm.createContext(c),c.t=c.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english))),c.formatUiSafetyText=c.formatUiSafetyText||((key,english,values=Object())=>c.t(key,english,values)),c.tSafety=c.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',c.t(key,english,values)],['secondary',null]])),c);
let a=source.indexOf('function showActionError(');vm.runInContext(source.slice(a,source.indexOf('function showConfirm(',a)),c);
a=source.indexOf('function onCastChange()');vm.runInContext(source.slice(a,source.indexOf('function renderCastMembers()',a)),c);
function changeCast(name){select.value=name;c.onCastChange();}
a=source.indexOf('async function openCastApply(');vm.runInContext(source.slice(a,source.indexOf('// --- Apply a cast to multiple saved books at once ---',a)),c);
(async()=>{
c.escapeHtml = value => String(value).replaceAll("<", "&lt;").replaceAll(">", "&gt;");
const matching = c.openCastApply();
posts.at(-1).resolve({proposals: [], warnings: ["Missing <voice>", "Check the cast"]});
await matching;
assert(panel.innerHTML.includes("Missing &lt;voice&gt;"));
assert(panel.innerHTML.includes("Check the cast"));
assert(!panel.innerHTML.includes("<voice>"));
for(const change of ['cast','cast-cycle','book','token']){
 c._selectedCast='A';c.currentBookFilename='book-A';c._voiceSaveSnapshot={book_token:'token-A'};const n=posts.length,pending=c.openCastApply();
 if(change==='cast'){changeCast('B');}else if(change==='cast-cycle'){changeCast('B');changeCast('A');}else if(change==='book'){c.currentBookFilename='book-B';}else{c._voiceSaveSnapshot={book_token:'token-B'};}
 panel.innerHTML='Current context';posts[n].resolve({proposals:[{character:'Old',match:{key:'role'}}]});await pending;assert.strictEqual(panel.innerHTML,'Current context');
}
c._selectedCast='A';c.currentBookFilename='book-A';c._voiceSaveSnapshot={book_token:'token-A'};const index=posts.length,first=c.openCastApply(),second=c.openCastApply();posts[index+1].resolve({proposals:[{character:'New',match:{key:'role'}}]});await second;const current=panel.innerHTML;posts[index].reject(Error('stale error'));await first;assert.strictEqual(panel.innerHTML,current);assert(current.includes('New'));assert(!current.includes('Old'));assert.strictEqual(statuses.length,0);
rows.push({dataset:{char:'New'}});c._selectedCast='B';const before=posts.length;await c.submitCastApply();assert.strictEqual(posts.length,before);
c._selectedCast='A';const freshIndex=posts.length,fresh=c.openCastApply();posts[freshIndex].resolve({book_token:'matched-A',proposals:[{character:'New',match:{key:'role'}}]});await fresh;const apply=c.submitCastApply();assert.strictEqual(posts.at(-1).path,'/api/voice_library/apply');assert.strictEqual(posts.at(-1).body.cast,'A');assert.strictEqual(posts.at(-1).body.book_token,'matched-A');posts.at(-1).resolve({count:1});await apply;assert(statuses.some(row=>row[0].includes('Applied 1 voice')));
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
        result = subprocess.run(['node', '-e', code, str(SOURCE)], capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_a_review_waits_for_an_earlier_save_and_says_so(self):
        fixture = Path(__file__).with_name('cast_apply_wait_fixture.js')
        result = subprocess.run(['node', str(fixture), str(SOURCE)], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_a_save_whose_review_the_user_left_is_told_in_a_toast(self):
        fixture = Path(__file__).with_name('cast_apply_left_fixture.js')
        result = subprocess.run(['node', str(fixture), str(SOURCE)], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_a_late_reload_or_match_keeps_the_view_and_the_result_of_the_save(self):
        fixture = Path(__file__).with_name('cast_panel_reload_fixture.js')
        result = subprocess.run(['node', str(fixture), str(SOURCE)], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
