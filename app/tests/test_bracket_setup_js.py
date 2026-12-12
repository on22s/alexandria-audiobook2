"""The per-book Step 1 controls and Voices role, against the shipped JS."""
import unittest
from pathlib import Path

from tests import test_editor_safety_js as editor
from tests import test_ui_api_error_js as ui

STATIC = Path(__file__).resolve().parent.parent / 'static'


class BracketSetupTests(unittest.TestCase):
    def test_book_switch_and_save_use_the_server_order_and_current_token(self):
        ui.ApiErrorTranslationJsTests.run_js(self, r"""
context.window = context;
const group = body.appendChild(new Element('fieldset', {id:'tp-bracket-roles'}));
const fields = group.appendChild(new Element('div', {id:'tp-bracket-fields'}));
Object.defineProperty(group,'disabled',{writable:true, value:true});
const select = id => document.getElementById('tp-bracket-role-' + id);
const view = (book_token, square='narration') => ({
    shapes:['angle','double_angle','square','lenticular'], roles:['system','speech','narration'], book_token,
    bracket_roles:{angle:'narration', double_angle:'narration', square, lenticular:'narration'}
});
const url = '/api/generate_script/bracket_roles';
let response=view('A','speech'), reads=0;
const posts=[], notices=[];
context.showToast = text => notices.push(text);
context.API.get = async path => { assert.strictEqual(path,url); reads++; return response; };
context.API.post = async (path,body) => {
    posts.push([path,JSON.parse(JSON.stringify(body))]);
    return {...response,bracket_roles:body.bracket_roles};
};
const slice=(start,end)=>vm.runInContext(core.slice(core.indexOf(start),core.indexOf(end,core.indexOf(start))),context);
slice('async function loadBracketRoles()', 'const generationControlFields');
slice('let currentBookFilename =', 'function enqueueBookSelection(');
const switchBook = async name => { context.applyCurrentBookFilename(name); await new Promise(setImmediate); };
await switchBook('A.json');
assert.deepStrictEqual(fields.querySelectorAll('select').map(node=>node.id),
    ['angle','double-angle','square','lenticular'].map(shape=>'tp-bracket-role-'+shape));
assert.deepStrictEqual(select('square').children.map(o=>o.value),response.roles);
assert.strictEqual(select('square').value,'speech');
assert.strictEqual(select('angle').value,'narration');
assert.strictEqual(fields.querySelectorAll('label')[0].textContent,'Angle brackets < >');
assert.strictEqual(select('square').children[0].textContent,'System voice');
select('double-angle').value='system';
await group.onchange();
assert.deepStrictEqual(posts,[[url,{bracket_roles:{...response.bracket_roles,double_angle:'system'},expected_book_token:'A'}]]);
assert.strictEqual(select('double-angle').value,'system');
response=view('B');
await switchBook('B.txt');
assert(fields.querySelectorAll('select').every(node=>node.value==='narration'));
context.API.post=async (path,body)=>{
    posts.push([path,body]);
    throw Object.assign(Error('Book changed'),{status:409,messageKey:'safety.generation.bracket_roles_book_changed'});
};
response=view('C','system');
select('square').value='speech';
await group.onchange();
assert.strictEqual(posts.length,2);
assert.strictEqual(posts[1][1].expected_book_token,'B');
assert.strictEqual(reads,3);
assert.strictEqual(notices.length,1);
assert.strictEqual(select('square').value,'system');
let release;
response=new Promise(resolve=>{release=resolve;});
await switchBook('D.json');
assert(group.disabled && !select('square'));
response=view('E','speech');
await switchBook('E.json');
release(view('D'));
await new Promise(setImmediate);
assert.strictEqual(select('square').value,'speech');
let finish;
context.API.post=()=>new Promise(resolve=>{finish=resolve;});
const pending=group.onchange();
assert(group.disabled);
response=new Promise(resolve=>{release=resolve;});
await switchBook('F.txt');
finish(view('E','system'));
await pending;
assert(group.disabled && !select('square'));
release(view('F'));
await new Promise(setImmediate);
assert.strictEqual(select('square').value,'narration');
assert(!group.disabled);
context.API.get = async () => { throw Error('Unreadable state'); };
await switchBook('bad.json');
assert(group.disabled && !select('square'));
assert.strictEqual(fields.textContent,'Unreadable state');
""")

    def test_restart_help_and_per_book_recommendation(self):
        html = (STATIC / 'index.html').read_text(encoding='utf-8')
        group = html.split('<fieldset id="tp-bracket-roles"', 1)[1].split('</fieldset>', 1)[0]
        self.assertIn('Changing this restarts an unfinished book instead of resuming it.', group)
        self.assertIn('id="tp-bracket-fields"', group)
        from tests.test_ui_help_js import run_help_js
        result = run_help_js(r"""
load();
const field=body.appendChild(new Element('select',{id:'tp-bracket-role-square'}));
const help=helpFor(field);
assert(help.includes('Each book keeps its own choice; a new book starts at Narration.'),help);
assert(help.includes('#2808'));
""")
        self.assertEqual(0, result.returncode, result.stderr)

    def test_only_the_reserved_role_gets_a_badge(self):
        editor.EditorSafetyJsTests.run_scenario(self, r"""
load('const AVAILABLE_VOICES =', 'let _voiceResourcesRefreshedAt');
context.renderStyleTimeline=()=>'';context.ensembleMembersMarkup=()=>'';
context.FIELD_HELP={'tp-bracket-roles':{what:'Bracket help'}};
context.getFieldHelpText=entry=>entry.what;
const card=voice=>context.createVoiceCard({...voice,config:{}},0);
assert(!card({name:'SYSTEM'}).includes('voice.card.system-role'));
const html=card({name:'Other',reserved_role:'system'});
assert(html.includes('voice.card.system-role') && html.includes('System voice'));
assert(html.includes('title="Bracket help"'));
assert(html.includes('data-voice="Other"'));
""")


if __name__ == '__main__':
    unittest.main()
