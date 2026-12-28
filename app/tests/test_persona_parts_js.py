"""The three parts of an advanced persona run in the Voices tab (#4307).

Node runs the real scripts of the page. Only the server, the dialogs and the
document are stand-ins.
"""
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import unittest

STATIC = Path(__file__).resolve().parent.parent / 'static'
PARTS = {'btn-persona-part-personas': 'personas', 'btn-persona-part-descriptions': 'descriptions',
         'btn-persona-part-voices': 'voices'}
SETUP = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const read=name=>fs.readFileSync(process.argv[1]+'/js/'+name,'utf8');
const elements={},polls={},toasts=[],posts=[],asked=[],confirms=[],keyboard={focus:null};
const answers={remote:true,confirm:true,keepVoices:true,scopeIsNew:true,steps:{book_token:'book-1',characters:[]},post:async()=>({})};
function makeField(tag,value){
 const attrs={};for(const [,name,text] of tag.matchAll(/([\w-]+)="([^"]*)"/g)){attrs[name]=text;}
 return {value,attrs,dataset:{speaker:attrs['data-speaker'],version:attrs['data-version']},setAttribute(k,v){attrs[k]=v;},removeAttribute(k){delete attrs[k];}};
}
function makeElement(id){
 const node={id,disabled:false,hidden:false,open:false,checked:false,value:'',innerText:'',textContent:'',style:{},dataset:{},fields:[],
  contains:item=>!!item&&node.fields.includes(item),querySelectorAll:()=>node.fields};
 if(id==='persona-steps-list'){let html='';Object.defineProperty(node,'innerHTML',{get:()=>html,set:text=>{html=text;node.fields=[...text.matchAll(/<textarea [^>]*>/g)].map(([tag])=>makeField(tag,''));}});}
 return node;
}
const el=id=>elements[id]||(elements[id]=makeElement(id));
const ctx={console,Date,setTimeout,_voiceCardsBookToken:'book-1',
 document:{getElementById:el,get activeElement(){return keyboard.focus;},querySelectorAll:query=>query==='#persona-steps-list textarea'?el('persona-steps-list').fields:[]},
 API:{get:async url=>{asked.push(url);assert.strictEqual(url,'/api/persona/steps');if(answers.steps instanceof Error){throw answers.steps;}return structuredClone(await answers.steps);},
  post:async(url,body)=>{posts.push([url,JSON.parse(JSON.stringify(body))]);return answers.post(url,body);}},
 confirmIfRemote:async()=>{asked.push('remote');return answers.remote;},
 showConfirm:async(text,options)=>{confirms.push([text,options]);return answers.confirm;},
 _startPolling:(key,fetch,options)=>{polls[key]={fetch,...options};},
 showToast:(...args)=>toasts.push(args),notifyJobDone(){},renderManualRequest(){},createTaskLogRenderer:()=>()=>{},getTaskOwnershipMessage:()=>'ownership'};
ctx.window=ctx;vm.createContext(ctx);
const run=code=>vm.runInContext(code,ctx);
ctx.translate=(key,english,values)=>{ctx.usedKeys.add(key);return Object.keys(values||{}).reduce((text,name)=>text.split('{'+name+'}').join(String(values[name])),english);};
ctx.usedKeys=new Set();run('var t=(key,english,values)=>translate(key,english,values);var tSafety=t;');
const core=read('app-core.js');
function load(start,end){const a=core.indexOf(start),b=core.indexOf(end,a);assert(a>=0&&b>a,start);run(core.slice(a,b));}
load('function showActionError(','function showConfirm(');load('function describeApiError(','function setFieldFeedback(');
load('function escapeHtml(','// Parse a numeric input');load('const taskStartButtons =','function reportBrowserFailure(');
load('function isTaskFailed(','// --- Desktop notifications ---');
run(read('app-eris-personas.js'));run(read('app-persona-parts.js'));
ctx.getPersonaContextLines=()=>8;ctx.voicesScopeIsNew=()=>answers.scopeIsNew;const refreshVoicesScope=ctx.refreshVoicesScope;ctx.refreshVoicesScope=()=>{};
ctx.keepCurrentVoicesIfAsked=async()=>{asked.push('voices');return answers.keepVoices;};
ctx.refreshPersonaVoiceResources=async()=>answers.refreshed!==false;
const PARTS=['btn-persona-part-personas','btn-persona-part-descriptions','btn-persona-part-voices'];
const CONTROLS=['btn-gen-personas',...PARTS,'persona-steps-fields'];
const areDisabled=value=>CONTROLS.every(id=>el(id).disabled===value);
const status=()=>el('persona-parts-status').textContent;
const row=(speaker,description,more)=>({speaker,version_id:null,state:null,description,ref_text:'',outdated:false,traits:{personality:[],voice_clues:[],features:[]},...more});
const refusal=(code,text)=>Object.assign(new Error(text),{status:code});
const DONE={running:false,logs:['Saved personas: 2 of 2. No voice was changed.','Task persona completed successfully.']};
async function openList(characters){
 el('advanced-persona-toggle').checked=true;el('persona-steps-panel').open=true;answers.steps={book_token:'book-1',characters};
 await ctx.loadPersonaSteps();asked.length=0;return el('persona-steps-list').fields;
}
'''


class PersonaPartsScriptTests(unittest.TestCase):
    def run_js(self, code):
        # A script that ends before its last line has checked nothing.
        script = (SETUP + "\nlet isFinished=false;process.on('exit',()=>{if(!isFinished){process.exitCode=1;}});"
                  "\n(async()=>{\n" + code + "\nisFinished=true;\n})().catch(e=>{console.error(e);process.exitCode=1;});")
        result = subprocess.run(['node', '-e', script, str(STATIC)], capture_output=True, encoding='utf-8', timeout=30)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_the_parts_show_only_in_advanced_mode(self):
        self.run_js(r'''
el('persona-parts').hidden=true;
el('advanced-persona-toggle').checked=true;ctx.toggleAdvancedPersonaOptions();
assert.strictEqual(el('persona-parts').hidden,false);assert.strictEqual(el('advanced-persona-options').style.display,'flex');
el('advanced-persona-toggle').checked=false;ctx.toggleAdvancedPersonaOptions();
assert.strictEqual(el('persona-parts').hidden,true);assert.strictEqual(el('advanced-persona-options').style.display,'none');
''')

    def test_each_part_sends_its_own_stage(self):
        self.run_js(r'''
el('persona-batch-size').value='25';
for(const stage of ['personas','descriptions','voices']){
 el('advanced-persona-toggle').checked=stage!=='voices';  // a part is always advanced
 posts.length=0;asked.length=0;await ctx.startPersonaRun(stage);
 assert.deepStrictEqual(posts,[['/api/generate_personas',{advanced:true,batch_size:25,context_lines:8,new_only:true,stage}]]);
 assert.deepStrictEqual(asked,stage==='voices'?[]:['remote'],'only the parts that ask the LLM can cost money');
 assert(el('persona-status').innerHTML.includes('Starting &quot;'+ctx.getPersonaPartName(stage)+'&quot;'));
 assert(areDisabled(true));ctx.releaseTaskStart('persona');
}
''')

    def test_the_whole_run_sends_what_it_always_sent(self):
        self.run_js(r'''
for(const advanced of [false,true]){
 posts.length=0;asked.length=0;answers.scopeIsNew=false;el('advanced-persona-toggle').checked=advanced;
 await openList([row('BETH','A calm voice.')]);el('advanced-persona-toggle').checked=advanced;el('persona-steps-list').fields[0].value='Mine.';
 await ctx.generatePersonas();
 assert.deepStrictEqual(posts,[['/api/generate_personas',{advanced,batch_size:40,context_lines:8,new_only:false}]]);
 assert.deepStrictEqual(asked,['remote','voices']);assert.deepStrictEqual(confirms,[]);
 assert(el('persona-status').innerHTML.includes(advanced?'Starting advanced...':'Starting...'));
 assert.strictEqual(status(),'');ctx.releaseTaskStart('persona');
}
''')

    def test_every_control_is_disabled_until_the_run_ends(self):
        self.run_js(r'''
let accept;answers.post=()=>new Promise(resolve=>{accept=resolve;});
el('advanced-persona-toggle').checked=true;assert(areDisabled(false));
const first=ctx.startPersonaRun('personas');assert(areDisabled(true));
await ctx.startPersonaRun('voices');await ctx.generatePersonas();
while(!accept){await new Promise(setImmediate);}
assert.strictEqual(posts.length,1);accept({});await first;assert(areDisabled(true));
const poll=polls.persona;assert.strictEqual(poll.doneCheck({running:true}),false);
poll.onTick({running:true,stage:'personas',logs:[]});assert(areDisabled(true));
assert.strictEqual(el('persona-status').innerText,'Running "1. Personas"...');
assert.strictEqual(poll.doneCheck(DONE),true);await poll.onDone({...DONE,stage:'personas'});assert(areDisabled(false));
''')

    def test_a_refused_start_names_the_part_to_run_and_gives_the_buttons_back(self):
        self.run_js(r'''
el('advanced-persona-toggle').checked=true;
answers.post=async()=>{throw refusal(409,'No selected character has a saved persona yet. Run "1. Personas" first.');};
await ctx.startPersonaRun('descriptions');
assert.strictEqual(status(),'No selected character has a saved persona yet. Run "1. Personas" first.');
assert.strictEqual(toasts.length,1);assert(toasts[0][0].includes('Run "1. Personas" first.'));
assert(areDisabled(false));assert.strictEqual(polls.persona,undefined);assert.strictEqual(el('persona-status').innerText,'');
answers.post=async()=>({});await ctx.startPersonaRun('personas');assert.strictEqual(status(),'','an old refusal goes away');
''')

    def test_a_refused_whole_run_leaves_the_parts_alone(self):
        self.run_js(r'''
answers.post=async()=>{throw refusal(400,'The GPU is busy.');};await ctx.generatePersonas();
assert.strictEqual(status(),'');assert.strictEqual(toasts.length,1);assert(areDisabled(false));
''')

    def test_cancelling_a_question_starts_nothing(self):
        self.run_js(r'''
await openList([row('BETH','A calm voice.')]);
answers.remote=false;await ctx.startPersonaRun('personas');assert(areDisabled(false));
answers.remote=true;answers.scopeIsNew=false;answers.confirm=false;
await ctx.startPersonaRun('personas');await ctx.startPersonaRun('descriptions');assert(areDisabled(false));
answers.keepVoices=false;await ctx.startPersonaRun('voices');assert(areDisabled(false));
assert.deepStrictEqual(posts,[]);
''')

    def test_all_characters_asks_before_it_drops_saved_descriptions(self):
        self.run_js(r'''
answers.scopeIsNew=false;await openList([row('BETH','A calm voice.'),row('CARL',''),row('ARTHUR','A deep voice.')]);
await ctx.startPersonaRun('descriptions');
assert.strictEqual(confirms.length,1);assert(confirms[0][0].startsWith('"2. Voice descriptions" for all characters removes the saved voice descriptions (2)'));
assert.strictEqual(confirms[0][1].danger,true);assert(!asked.includes('voices'),'this part changes no voice');
assert.strictEqual(posts[0][1].new_only,false);ctx.releaseTaskStart('persona');
answers.steps.characters.forEach(item=>{item.description='';});await ctx.startPersonaRun('personas');
assert.strictEqual(confirms.length,1,'nothing is lost, so there is no question');assert.strictEqual(posts.length,2);ctx.releaseTaskStart('persona');
asked.length=0;await ctx.startPersonaRun('voices');assert.deepStrictEqual(asked,['voices']);assert.strictEqual(confirms.length,1);
''')

    def test_the_end_of_each_part_says_what_comes_next(self):
        self.run_js(r'''
el('advanced-persona-toggle').checked=true;
for(const [stage,text,isOpen] of [['personas','Part 1 is finished, and no voice was changed.',false],['descriptions','Part 2 is finished, and no voice was changed.',true],['voices','Part 3 is finished.',false]]){
 toasts.length=0;el('persona-steps-panel').open=false;ctx.pollPersonaStatus();await polls.persona.onDone({...DONE,stage});
 assert(status().startsWith(text),status());assert.deepStrictEqual(toasts,[[status(),'success']]);
 assert.strictEqual(el('persona-steps-panel').open,isOpen);
}
assert.deepStrictEqual(asked,['/api/persona/steps'],'the open list shows the new descriptions');
''')

    def test_a_failed_part_shows_its_reason_and_not_the_manual_recovery(self):
        self.run_js(r'''
el('advanced-persona-toggle').checked=true;ctx.pollPersonaStatus();
await polls.persona.onDone({running:false,stage:'descriptions',logs:['Reading the book.','No saved persona for: CARL. Run part 1 first.','','Task persona failed with return code 1.']});
assert.strictEqual(status(),'"2. Voice descriptions" stopped: No saved persona for: CARL. Run part 1 first.');
assert.deepStrictEqual(toasts,[[status(),'warning']]);
assert.strictEqual(el('persona-recovery-panel').open,false);assert.strictEqual(el('persona-steps-panel').open,false);assert(areDisabled(false));
''')

    def test_a_cancelled_part_is_not_called_finished(self):
        self.run_js(r'''
el('advanced-persona-toggle').checked=true;ctx.pollPersonaStatus();
await polls.persona.onDone({running:false,stage:'descriptions',logs:['Reading the book.','Task persona cancelled.']});
assert.strictEqual(status(),'"2. Voice descriptions" was stopped. What it saved until then is kept.');
assert.strictEqual(el('persona-steps-panel').open,false);
''')

    def test_a_failed_voices_refresh_is_still_reported_after_a_part(self):
        self.run_js(r'''
el('advanced-persona-toggle').checked=true;answers.refreshed=false;ctx.pollPersonaStatus();await polls.persona.onDone({...DONE,stage:'personas'});
assert.deepStrictEqual(toasts,[['Persona task ended; the Voices refresh needs attention.','warning']]);
assert(status().startsWith('Part 1 is finished'));toasts.length=0;ctx.pollPersonaStatus();
await polls.persona.onDone({running:false,stage:'voices',logs:['Error: no voice','Task persona failed with return code 1.']});
assert.deepStrictEqual(toasts,[['Persona task ended; the Voices refresh needs attention.','warning']]);
''')

    def test_the_whole_run_ends_as_before(self):
        self.run_js(r'''
for(const stage of ['all',undefined]){
 toasts.length=0;el('persona-recovery-panel').open=false;ctx.pollPersonaStatus();
 polls.persona.onTick({running:true,stage,logs:[]});assert.strictEqual(el('persona-status').innerText,'Running...');
 assert.strictEqual(el('advanced-persona-toggle').checked,false);
 await polls.persona.onDone({...DONE,stage});assert.deepStrictEqual(toasts,[['Persona task ended. Voices refreshed.','success']]);
 toasts.length=0;ctx.pollPersonaStatus();await polls.persona.onDone({running:false,stage,logs:['Task persona failed with return code 1.']});
 assert.strictEqual(el('persona-recovery-panel').open,true);assert.deepStrictEqual(toasts,[['Persona generation stopped; manual recovery is available.','warning']]);
}
assert.strictEqual(status(),'');assert.deepStrictEqual(asked,[]);
''')

    def test_a_running_part_opens_its_panel_after_a_reload_but_only_once(self):
        self.run_js(r'''
el('persona-parts').hidden=true;ctx.pollPersonaStatus();
polls.persona.onTick({running:true,stage:'voices',logs:[]});
assert.strictEqual(el('advanced-persona-toggle').checked,true);assert.strictEqual(el('persona-parts').hidden,false);
el('advanced-persona-toggle').checked=false;ctx.toggleAdvancedPersonaOptions();
polls.persona.onTick({running:true,stage:'voices',logs:[]});
assert.strictEqual(el('advanced-persona-toggle').checked,false,'the user can close it during the run');
''')

    def test_the_list_shows_each_saved_persona_as_text(self):
        self.run_js(r'''
const fields=await openList([row('ANNA <b>','\nA "calm" voice.',{version_id:'v1',state:{gender:'female',age_group:'young_adult',state_number:2},ref_text:'Good <i>morning</i>.',outdated:true,traits:{personality:['kind','shy'],voice_clues:[],features:['tall']}}),row('BETH','')]);
const html=el('persona-steps-list').innerHTML;
assert.deepStrictEqual(fields.map(field=>field.value),['\nA "calm" voice.','']);
assert(html.includes('for="persona-step-0">ANNA &lt;b&gt; · female · young adult · state 2</label>'));
assert(html.includes('for="persona-step-1">BETH</label>'));
assert(html.includes('Personality: kind; shy · Features: tall'));assert(!html.includes('Voice: '));
assert(html.includes('The new voice speaks this line: Good &lt;i&gt;morning&lt;/i&gt;.'));
for(const note of ['The script changed after this persona was made.','The new voice speaks this line: ']){assert.strictEqual(html.split(note).length,2,note);}
assert(!html.includes('Nothing is saved for this book yet.'));
assert(!/<b>|<i>/.test(html));
fields.forEach((field,index)=>{assert.strictEqual(field.attrs.id,'persona-step-'+index);assert.strictEqual(field.attrs['aria-describedby'],'persona-step-note-'+index);assert(html.includes('id="persona-step-note-'+index+'"'));});
await openList([]);assert(el('persona-steps-list').innerHTML.includes('Nothing is saved for this book yet. Run part 1 first.'));
''')

    def test_the_list_loads_only_when_it_is_open_in_advanced_mode(self):
        self.run_js(r'''
el('advanced-persona-toggle').checked=true;await ctx.loadPersonaSteps();
el('advanced-persona-toggle').checked=false;el('persona-steps-panel').open=true;await ctx.loadPersonaSteps();assert.deepStrictEqual(asked,[]);
el('advanced-persona-toggle').checked=true;await ctx.loadPersonaSteps();assert.deepStrictEqual(asked,['/api/persona/steps']);
answers.steps=refusal(500,'disk problem');await ctx.loadPersonaSteps();
assert(status().includes('Could not load the saved personas')&&status().includes('disk problem')&&status().includes('Close this list and open it again.'));
''')

    def test_a_refresh_of_the_voices_also_loads_the_open_list(self):
        self.run_js(r'''
el('advanced-persona-toggle').checked=true;el('persona-steps-panel').open=true;el('voices-scope').options=[{},{}];
answers.steps={book_token:'book-2',characters:[row('BETH','A calm voice.')]};
refreshVoicesScope();await new Promise(setImmediate);
assert.deepStrictEqual(asked,['/api/persona/steps']);assert.strictEqual(el('persona-steps-list').fields[0].value,'A calm voice.');
''')

    def test_a_late_answer_does_not_replace_a_newer_list(self):
        self.run_js(r'''
el('advanced-persona-toggle').checked=true;el('persona-steps-panel').open=true;
for(const isError of [false,true]){
 let finish;answers.steps=new Promise((resolve,reject)=>{finish=isError?()=>reject(Error('late')):()=>resolve({book_token:'book-0',characters:[row('OLD','Old.')]});});
 const late=ctx.loadPersonaSteps();answers.steps={book_token:'book-1',characters:[row('BETH','New.')]};await ctx.loadPersonaSteps();
 finish();await late;
 assert.strictEqual(el('persona-steps-list').fields[0].dataset.speaker,'BETH');assert.strictEqual(status(),'');
}
''')

    def test_a_refresh_keeps_text_that_is_being_written(self):
        self.run_js(r'''
const rows=text=>[row('BETH',text)];let [field]=await openList(rows('Old.'));
field.value='Mine.';await openList(rows('Server.'));assert.strictEqual(el('persona-steps-list').fields[0].value,'Mine.');
field.value='Old.';keyboard.focus=field;await openList(rows('Server.'));assert.strictEqual(el('persona-steps-list').fields[0],field);
keyboard.focus=null;[field]=await openList(rows('Server.'));assert.strictEqual(field.value,'Server.');
await openList(rows('Server.'));assert.strictEqual(el('persona-steps-list').fields[0],field,'an equal list is not built again');
field.value='Mine.';answers.steps={book_token:'book-2',characters:rows('Other book.')};await ctx.loadPersonaSteps();
assert.strictEqual(el('persona-steps-list').fields[0].value,'Other book.','text of another book cannot be saved here');
''')

    def test_an_edited_description_is_saved_for_its_character(self):
        self.run_js(r'''
const fields=await openList([row('BETH','Old.'),row('ARTHUR','Old.',{version_id:'v2',state:{gender:'male',age_group:'teen',state_number:1}}),row('CARL','Old.')]);
fields[0].value='  A calm voice.  ';fields[1].value='A deep voice.';fields[0].setAttribute('aria-invalid','true');
let active=0,most=0;answers.post=async()=>{most=Math.max(most,++active);await new Promise(setImmediate);active--;return {};};
assert.deepStrictEqual(await Promise.all([ctx.savePersonaDescriptions(),ctx.savePersonaDescriptions()]),[true,true]);
assert.deepStrictEqual(posts,[['/api/persona/steps',{speaker:'BETH',version_id:null,book_token:'book-1',description:'A calm voice.'}],
 ['/api/persona/steps',{speaker:'ARTHUR',version_id:'v2',book_token:'book-1',description:'A deep voice.'}]]);
assert.strictEqual(most,1,'one save at a time');assert.strictEqual(status(),'Voice description saved for ARTHUR.');
assert(!('aria-invalid' in fields[0].attrs));assert.strictEqual(fields[0].value,'  A calm voice.  ');
''')

    def test_a_description_that_is_not_saved_stays_and_blocks_the_next_part(self):
        self.run_js(r'''
const [field]=await openList([row('BETH','Old.')]);field.value='Mine.';
answers.post=async()=>{throw refusal(409,'The open book changed.');};await ctx.startPersonaRun('voices');
assert.deepStrictEqual(posts.map(([url])=>url),['/api/persona/steps']);assert(areDisabled(false));
assert.strictEqual(field.value,'Mine.');assert.strictEqual(field.attrs['aria-invalid'],'true');
assert(status().includes('The voice description for BETH is not saved')&&status().includes('The open book changed.'));
posts.length=0;field.value='  ';assert.strictEqual(await ctx.savePersonaDescriptions(),false);assert.deepStrictEqual(posts,[]);
assert(status().includes('A voice description cannot be empty.'));
field.value='Mine.';answers.post=async()=>({});await ctx.startPersonaRun('voices');
assert.deepStrictEqual(posts.map(([url])=>url),['/api/persona/steps','/api/generate_personas']);assert(!('aria-invalid' in field.attrs));
''')

    def test_book_switch_clears_stale_hidden_edits_and_drops_inflight_loads(self):
        self.run_js(r'''
ctx.currentBookFilename='book-a.epub';ctx.window._bookSelectionEpoch=1;
const [field]=await openList([row('BETH','Old.')]);field.value='Unsaved from A.';
el('persona-steps-panel').open=false;ctx.currentBookFilename='book-b.epub';ctx.window._bookSelectionEpoch=2;
ctx.window.resetPersonaPartsBook();
assert.deepStrictEqual(el('persona-steps-list').fields,[]);assert.strictEqual(status(),'');
await ctx.startPersonaRun('personas');
assert.deepStrictEqual(posts.map(([url])=>url),['/api/generate_personas']);ctx.releaseTaskStart('persona');

el('persona-steps-panel').open=true;
let resolveA;answers.steps=new Promise(resolve=>{resolveA=resolve;});
const staleLoad=ctx.loadPersonaSteps();
el('persona-steps-panel').open=false;ctx.currentBookFilename='book-c.epub';ctx.window._bookSelectionEpoch=3;
ctx.window.resetPersonaPartsBook();
resolveA({book_token:'book-B',characters:[row('STALE','From B.')]});
await staleLoad;
assert.deepStrictEqual(el('persona-steps-list').fields,[]);
assert.strictEqual(el('persona-steps-list').dataset.bookToken,undefined);
''')

    def test_the_book_switch_of_the_page_empties_the_list(self):
        self.run_js(r'''
run(read('app-eris-book-state.js'));run("applyCurrentBookFilename('a.epub')");
const characters=[row('BETH','Old.')],list=el('persona-steps-list');const [field]=await openList(characters);
field.value='Mine.';ctx.setPersonaPartsStatus('About the first book.');
run("applyCurrentBookFilename('b.epub')");
assert.deepStrictEqual([list.fields,{...list.dataset},status()],[[],{},'']);
await openList(characters);assert.strictEqual(list.fields[0].value,'Old.','the same list can be shown again');
''')

    def test_an_answer_for_another_book_is_dropped(self):
        self.run_js(r'''
el('advanced-persona-toggle').checked=true;el('persona-steps-panel').open=true;ctx.currentBookFilename='a.epub';ctx.window._bookSelectionEpoch=1;
const changes={none(){},file(){ctx.currentBookFilename+='x';},epoch(){ctx.window._bookSelectionEpoch++;},reset(){ctx.window.resetPersonaPartsBook();}};
for(const [name,change] of Object.entries(changes)){for(const isError of [false,true]){
 ctx.window.resetPersonaPartsBook();let finish;
 answers.steps=new Promise((resolve,reject)=>{finish=isError?()=>reject(Error('late')):()=>resolve({book_token:'book-1',characters:[row('BETH','Old.')]});});
 const loading=ctx.loadPersonaSteps();change();finish();await loading;
 assert.strictEqual(el('persona-steps-list').fields.length,name==='none'&&!isError?1:0,name);
 assert.strictEqual(status()!=='',name==='none'&&isError,name);
}}
''')

    def test_a_book_switch_during_a_save_starts_no_part_on_the_new_book(self):
        # The fake server knows one active book, and refuses a text of the book before it like the real one does.
        # A click can come before the save that the edited field itself started has finished.
        for edits, is_saving, is_reloaded in ((1, False, False), (2, False, False), (1, True, False), (2, True, True)):
            with self.subTest(edits=edits, is_saving=is_saving, is_reloaded=is_reloaded):
                self.run_js(f'const edits={edits},isSaving={json.dumps(is_saving)},isReloaded={json.dumps(is_reloaded)};' + r'''
let active='book-1';const gates=[];
answers.post=async(url,body)=>{if(url!=='/api/persona/steps'){return {};}
 const isRefused=body.book_token!==active;await new Promise(done=>gates.push(done));if(isRefused){throw refusal(409,'The open book changed.');}return {};};
const fields=await openList([row('BETH','Old.'),row('CARL','Old.')]);fields.slice(0,edits).forEach(field=>{field.value='Mine.';});
const saving=isSaving?ctx.savePersonaDescriptions():null,starting=ctx.startPersonaRun('personas');await new Promise(setImmediate);
active='book-2';ctx.window.resetPersonaPartsBook();
if(isReloaded){answers.steps={book_token:'book-2',characters:[row('DORA','Other.')]};await ctx.loadPersonaSteps();el('persona-steps-list').fields[0].value='Of book 2.';}
for(let turn=0;turn<5;turn++){gates.shift()?.();await new Promise(setImmediate);}
await starting;await saving;
assert.deepStrictEqual(posts.map(([url,body])=>[url,body.speaker,body.book_token]),[['/api/persona/steps','BETH','book-1']]);
assert.strictEqual(status(),'','no message about the other book');assert(areDisabled(false));
if(isReloaded){assert(el('persona-steps-list').dataset.content,'the list of the new book stays as it was loaded');}
''')

    def test_a_refused_save_of_the_book_before_says_nothing_about_the_new_book(self):
        self.run_js(r'''
const [field]=await openList([row('BETH','Old.')]);field.value='Mine.';
answers.post=async()=>{ctx.window.resetPersonaPartsBook();throw refusal(409,'The open book changed.');};
assert.strictEqual(await ctx.savePersonaDescriptions(),false);assert.strictEqual(status(),'');
''')

    def test_saved_edit_invalidates_content_cache_for_later_refreshes(self):
        self.run_js(r'''
const [field]=await openList([row('BETH','Old.')]);field.value='Edited.';
assert.strictEqual(await ctx.savePersonaDescriptions(),true);
answers.steps={book_token:'book-1',characters:[row('BETH','Old.')]};
await ctx.loadPersonaSteps();
assert.strictEqual(el('persona-steps-list').fields[0].value,'Old.');
''')


class _Page(HTMLParser):
    VOID = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'track', 'wbr'}

    def __init__(self, html):
        super().__init__()
        self.open, self.nodes, self.inside = [], {}, {}
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get('id'):
            self.nodes[attrs['id']] = (tag, attrs)
            self.inside[attrs['id']] = [name for _, name in self.open if name]
        if tag not in self.VOID:
            self.open.append((tag, attrs.get('id')))

    def handle_endtag(self, tag):
        for index in range(len(self.open) - 1, -1, -1):
            if self.open[index][0] == tag:
                del self.open[index:]
                break


class PersonaPartsMarkupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (STATIC / 'index.html').read_text(encoding='utf-8')
        cls.page = _Page(cls.html)

    def test_three_buttons_start_their_own_part(self):
        for button, stage in PARTS.items():
            with self.subTest(button=button):
                tag, attrs = self.page.nodes[button]
                self.assertEqual(('button', 'button', f"startPersonaRun('{stage}')"),
                                 (tag, attrs['type'], attrs['onclick']))
                self.assertIn('persona-parts', self.page.inside[button])
                self.assertEqual('persona-parts-help', attrs['aria-describedby'])
        positions = [self.html.index(f'id="{button}"') for button in PARTS]
        self.assertEqual(sorted(positions), positions, 'the tab order is the order of the parts')
        self.assertEqual('generatePersonas()', self.page.nodes['btn-gen-personas'][1]['onclick'])

    def test_the_panel_is_a_hidden_named_group_with_a_live_status(self):
        attrs = self.page.nodes['persona-parts'][1]
        self.assertIn('hidden', attrs)
        self.assertEqual(('group', 'persona-parts-title'), (attrs['role'], attrs['aria-labelledby']))
        status = self.page.nodes['persona-parts-status'][1]
        self.assertEqual(('status', 'polite', 'true'),
                         (status['role'], status['aria-live'], status['aria-atomic']))
        self.assertEqual('details', self.page.nodes['persona-steps-panel'][0])
        self.assertEqual('loadPersonaSteps()', self.page.nodes['persona-steps-panel'][1]['ontoggle'])
        fields = self.page.nodes['persona-steps-fields']
        self.assertEqual(('fieldset', 'persona-steps-help'), (fields[0], fields[1]['aria-describedby']))
        self.assertIn('persona-steps-fields', self.page.inside['persona-steps-list'])
        self.assertRegex(self.html, r'id="persona-steps-fields"[^>]*>\s*<legend ')
        for name in ('persona-parts-title', 'persona-parts-help', 'persona-parts-status',
                     'persona-steps-panel', 'persona-steps-help'):
            self.assertIn('persona-parts', self.page.inside[name], name)

    def test_the_script_uses_only_ids_that_the_page_has(self):
        source = (STATIC / 'js' / 'app-persona-parts.js').read_text(encoding='utf-8')
        used = set(re.findall(r"getElementById\('([^']+)'\)", source))
        self.assertIn('persona-steps-list', used)
        self.assertEqual(set(), used - set(self.page.nodes))


if __name__ == '__main__':
    unittest.main()
