"""Lazy roster options preserve native-select values and ownership boundaries."""
from pathlib import Path
import subprocess
import unittest
from tests.frontend_source import build_frontend_js_dir

SOURCE = (build_frontend_js_dir() / 'app-core.js')
HARNESS = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert/strict');
const source=fs.readFileSync(process.argv[1],'utf8');
const handlers={};const containers=Object.fromEntries(['voices-list','chunks-table-body'].map(id=>[id,{dataset:{},addEventListener(type,fn){handlers[id+type]=fn;}}]));
const context={currentBookFilename:'',_voiceSaveSnapshot:null,window:{_voicesNames:['Zed','Alice','Alice','  Bob  '],_voiceRosterBookToken:'book-a'},
 escapeHtml:s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'",'&#39;'),
 document:{getElementById:id=>containers[id],createElement:()=>({value:'',textContent:''}),createDocumentFragment:()=>({children:[],appendChild(o){this.children.push(o);}})}};
vm.createContext(context);context.t=(key,english,values={})=>String(english).replace(/\{(\w+)\}/g,(m,n)=>Object.prototype.hasOwnProperty.call(values,n)?String(values[n]):m);
context.joinUiSentences=(parts,locale)=>(Array.isArray(parts)?parts:[]).filter(part=>typeof part==='string'&&part.trim()!=='').map(part=>part.trim()).join(' ');context.formatUiSafetyText=(key,english,values={})=>context.t(key,english,values);context.tSafety=(key,english,values={})=>({primary:context.t(key,english,values),secondary:null});
vm.runInContext(source.slice(source.indexOf('// Voice roster dropdowns:'),source.indexOf('// End voice roster dropdowns.')),context);
const start=source.indexOf('function buildSpeakerSelect(');vm.runInContext(source.slice(start,source.indexOf('// Check if any audio',start)),context);
function select(kind,current,self='Alice'){
 const s={dataset:{voiceRoster:kind,rosterBook:'book-a'},disabled:false,options:[{value:current,textContent:current}],selected:0,
 closest(query){return query==='.voice-card'?{dataset:{voice:self}}:this;},replaceChildren(fragment){this.options=fragment.children;this.selected=this.options.length?0:-1;}};
 Object.defineProperty(s,'value',{get(){return this.options[this.selected]?.value||'';},set(v){this.selected=this.options.findIndex(o=>o.value===v);}});return s;
}
const ensure=context.ensureVoiceRosterOptions;
'''


class VoiceRosterDropdownTests(unittest.TestCase):
    def test_speaker_name_identifies_line_without_using_untrusted_speaker_text(self):
        self.run_js(r'''
const markup=context.buildSpeakerSelect({id:7,speaker:'<script>synthetic</script>'});
assert(markup.includes('<label class="visually-hidden" for="chunk-speaker-7">Speaker for line 8</label>'));
assert(markup.includes('<select id="chunk-speaker-7"'));
assert(markup.includes('&lt;script&gt;synthetic&lt;/script&gt;'));
assert(!markup.includes('<script>'));
''')

    def run_js(self, code):
        result = subprocess.run(['node', '-e', HARNESS + code, str(SOURCE)],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_initial_options_and_editor_order_custom_blank_and_empty(self):
        self.run_js(r'''
const html=context.buildSpeakerSelect({id:2,speaker:'Unknown <&>'});assert.equal((html.match(/<option/g)||[]).length,1);assert(html.includes('Unknown &lt;&amp;&gt; (custom)'));
const s=select('speaker','Unknown <&>');ensure(s);assert.equal(s.value,'Unknown <&>');assert.deepEqual(s.options.map(o=>o.value),['Unknown <&>','Alice','Bob','Zed']);
assert(context.buildSpeakerSelect({id:2,speaker:''}).includes('value="" selected>-- No speaker selected --'));
const blank=select('speaker','');ensure(blank);assert.equal(blank.value,'');assert.equal(blank.selected,0);assert.deepEqual(blank.options.map(o=>o.value),['','Alice','Bob','Zed']);
context.window._voicesNames=[];assert(context.buildSpeakerSelect({id:2,speaker:''}).includes('value="" selected>-- No speaker selected --'));
ensure(blank);assert.deepEqual(blank.options.map(o=>o.value),['']);assert.equal(blank.selected,0);
''')

    def test_alias_save_without_opening_and_self_exclusion(self):
        self.run_js(r'''
context.window._voicesNames=['Alice','Zed','Bob'];
assert.equal(context.renderInitialAliasOptions({name:'Alice',config:{alias_of:'Zed'}}),'<option value="Zed" selected>Zed</option>');
assert.equal(context.renderInitialAliasOptions({name:'Alice',config:{alias_of:''}}),'');
// A stored self-alias is preserved visibly as a selected invalid
// option (not auto-blanked); new choices still exclude self.
assert(context.renderInitialAliasOptions({name:'Alice',config:{alias_of:'Alice'}}).includes('invalid self-alias'));
// DS3001: a saved alias whose target is not in the active roster
// (inactive legacy target) must still render selected, not blank.
assert.equal(context.renderInitialAliasOptions({name:'Alice',config:{alias_of:'missing'}}),'<option value="missing" selected>missing</option>');
const s=select('alias','Zed');assert.equal(s.value,'Zed');ensure(s);assert.equal(s.value,'Zed');assert.deepEqual(s.options.map(o=>o.value),['','Zed','Bob']);s.value='';ensure(s);assert.equal(s.value,'');
// Stored self-alias survives roster materialization selected.
const selfS=select('alias','Alice');ensure(selfS);assert.equal(selfS.value,'Alice');assert.deepEqual(selfS.options.map(o=>o.value),['','Alice','Zed','Bob']);assert(selfS.options[1].textContent.includes('invalid self-alias'));
''')

    def test_cached_options_and_roster_invalidation_preserve_unsaved_value(self):
        self.run_js(r'''
const s=select('speaker','Alice');ensure(s);const old=s.options;ensure(s);assert.equal(s.options,old);
context.window._voicesNames=['New','Zed'];ensure(s);assert.notEqual(s.options,old);assert.equal(s.value,'Alice');assert.deepEqual(s.options.map(o=>o.value),['Alice','New','Zed']);
''')

    def test_book_switch_refuses_old_controls_and_accepts_new_controls(self):
        self.run_js(r'''
const old=select('speaker','Alice');ensure(old);const opts=old.options;context.currentBookFilename='new-book';assert.equal(ensure(old),false);context.currentBookFilename='';context.window._voiceRosterBookToken='book-b';context.window._voicesNames=['Other'];
assert.equal(ensure(old),false);assert.equal(old.options,opts);assert.equal(old.value,'Alice');const fresh=select('speaker','Other');fresh.dataset.rosterBook='book-b';assert.equal(ensure(fresh),true);assert.deepEqual(fresh.options.map(o=>o.value),['Other']);
''')

    def test_pointer_keyboard_focus_disabled_and_redraw_delegation(self):
        self.run_js(r'''
assert.equal(Object.keys(handlers).length,6);
for(const event of ['pointerdown','focusin','keydown']){const s=select('speaker','Alice');let prevented=false;handlers['chunks-table-body'+event]({target:s,preventDefault(){prevented=true;}});assert.equal(s.options.length,3);assert.equal(s.value,'Alice');assert(!prevented);}
const disabled=select('alias','Zed');disabled.disabled=true;handlers['voices-listfocusin']({target:disabled,preventDefault(){throw Error('unexpected');}});assert.equal(disabled.options.length,1);assert(disabled.disabled);
const fresh=select('alias','Zed');handlers['voices-listpointerdown']({target:fresh,preventDefault(){}});assert.equal(fresh.value,'Zed');assert(!fresh.options.some(o=>o.value==='Alice'));
''')

    def test_programmatic_alias_assignment_requires_population(self):
        self.run_js(r'''
context.window._voicesNames=['Alice','Bob','Zed'];const missing=select('alias','Bob');missing.value='Zed';assert.equal(missing.value,'');
const s=select('alias','Bob');assert(ensure(s));s.value='Zed';assert.equal(s.value,'Zed');
''')

    def test_designer_open_materializes_options_before_copy_and_rejects_old_book(self):
        self.run_js(r'''
const scripts=fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-scripts.js'),'utf8');
const elements={};for(const id of ['design-voice-name','design-source-name','design-description','design-sample-text','design-alias-select','design-preview-container','btn-design-preview','design-status']){elements[id]={value:'retained',dataset:{},style:{}};}
const alias=select('alias','Zed');Object.defineProperty(alias,'innerHTML',{get(){return this.options.map(o=>o.value).join('|');}});
const card={dataset:{voice:'Alice'},querySelector:q=>q==='.alias-select'?alias:q==='.ref-text'?{value:'transcript'}:null};
context.document.getElementById=id=>elements[id];context.document.querySelector=()=>({click(){}});context.ensureDesignerEditsDiscardable=()=>true;context.getVoiceCardDescription=()=> 'description';context.resetDesignerForm=()=>{};context.markDesignerFormClean=()=>{};context.showToast=()=>{};
vm.runInContext(scripts.slice(scripts.indexOf('window.openVoiceDesignEditor ='),scripts.indexOf('window.onDesignedVoiceSelect =')),context);
(async()=>{await context.window.openVoiceDesignEditor({closest:()=>card});assert.equal(elements['design-alias-select'].innerHTML,'|Zed|  Bob  ');assert.equal(elements['design-alias-select'].value,'Zed');
elements['design-voice-name'].value='retained';context.currentBookFilename='changed';await context.window.openVoiceDesignEditor({closest:()=>card});assert.equal(elements['design-voice-name'].value,'retained');})().catch(e=>{console.error(e);process.exitCode=1;});
''')

    def test_designer_save_populates_native_value_and_refuses_book_change(self):
        self.run_js(r'''
const scripts=fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-scripts.js'),'utf8');
context.window._voicesNames=['Alice','Bob','Zed'];
const elements={};for(const id of ['design-voice-name','design-source-name','design-description','design-sample-text','design-alias-select','btn-design-save','design-save-status']){elements[id]={value:'description',dataset:{},style:{}};}
elements['design-source-name'].value='Alice';elements['design-alias-select'].value='Zed';
const alias=select('alias','Bob'),card={querySelector:()=>alias};let saves=0;
context.document.getElementById=id=>elements[id];context.document.querySelector=()=>card;context.CSS={escape:s=>s};context.API={post:async()=>({voice_id:'saved'})};
context.getDesignerSynthesisInputs=()=>({description:'description',sample_text:'description'});context.window._currentPreviewFile='preview.wav';context.window._designerPreviewInputs={file:'preview.wav',description:'description',sample_text:'description'};
context.loadDesignedVoices=()=>{};context.isDesignerGenerationCurrent=()=>true;context.saveVoicesDebounced=()=>{saves++;};context.resetDesignerForm=()=>{};context.showToast=()=>{};context.showActionError=()=>{throw Error('unexpected');};context.getActionErrorMessage=()=>'';
vm.runInContext(scripts.slice(scripts.indexOf('function getDesignerSaveSnapshot()'),scripts.indexOf('window.playDesignedVoice =')),context);
(async()=>{await context.window.saveDesignedVoice();assert.equal(alias.value,'Zed');assert.equal(saves,1);
alias.value='Bob';context.API.post=async()=>{context.currentBookFilename='changed';return {voice_id:'saved'};};await context.window.saveDesignedVoice();assert.equal(alias.value,'Bob');assert.equal(saves,1);})().catch(e=>{console.error(e);process.exitCode=1;});
''')

    def test_metadata_refresh_rejects_book_switch_before_installing_roster(self):
        self.run_js(r'''
context.currentBookFilename='old';context.voiceSaveQueue={getRevision:()=>0,isDirty:()=>false};context.flushVoiceSaves=async()=>{};context.renderVoiceDrafts=()=>{};
context.API={get:async()=>{context.currentBookFilename='new';return {voices:[{name:'Other'}],revision:'a'.repeat(64),book_token:'b'.repeat(64)};}};
const refreshStart=source.indexOf('async function refreshVoiceMetadata()');vm.runInContext(source.slice(refreshStart,source.indexOf('let _voiceResourcesRefreshedAt',refreshStart)),context);
(async()=>{await assert.rejects(context.refreshVoiceMetadata());assert.deepEqual(context.window._voicesNames,['Zed','Alice','Alice','  Bob  ']);})().catch(e=>{console.error(e);process.exitCode=1;});
''')


    def test_saved_book_load_installs_roster_before_editor_rows_and_unchanged_poll(self):
        self.run_js(r"""
const scripts=fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-scripts.js'),'utf8');
function extract(s,name){const start=s.indexOf('async function '+name+'(');const end=s.slice(start).match(/^        }$/m);return s.slice(start,start+end.index+end[0].length);}
context.currentBookFilename='old.json';context.window._voiceRosterFilename='old.json';
context.document.getElementById=()=>({style:{}});let editorSelect=null,errors=[];
Object.assign(context,{showConfirm:async()=>true,flushVoiceSaves:async()=>{},ensureCastListEditsDiscardable:async()=>true,
 applyCurrentBookFilename:name=>{context.currentBookFilename=name;},clearCastListEditor:()=>{},clearCharacterAliases:()=>{},resetDesignerForm:()=>{},
 showToast:()=>{},clearVoiceSuggestions:()=>{},loadCharacterAliases:async()=>{},loadCastList:async()=>{},loadSavedScripts:()=>{},loadDesignedVoices:()=>{},
 showActionError:(...args)=>errors.push(args),voiceSaveQueue:{getRevision:()=>0,isDirty:()=>false},renderVoiceDrafts:()=>{},
 API:{post:async()=>({name:'new',book_identity_token:'b'.repeat(64)}),get:async()=>({voices:[{name:'New'},{name:'Alternate'}],revision:'a'.repeat(64),book_token:'b'.repeat(64),book_identity_token:'b'.repeat(64)})},
 loadChunks:async force=>{if(force){const html=context.buildSpeakerSelect({id:0,speaker:'New'});editorSelect=select('speaker','New');editorSelect.dataset.rosterBook=html.match(/data-roster-book="([^"]+)"/)[1];}}
});
const queueStart=source.indexOf('function enqueueBookSelection(');vm.runInContext(source.slice(queueStart,source.indexOf('function getCurrentBookName(',queueStart)),context);
vm.runInContext(source.slice(source.indexOf('async function refreshVoiceMetadata()'),source.indexOf('let _voiceResourcesRefreshedAt')),context);
context.loadVoices=async()=>context.refreshVoiceMetadata();
vm.runInContext(extract(scripts,'loadScript'),context);
(async()=>{await context.loadScript('new');assert.equal(errors.length,0);assert(editorSelect);assert.equal(ensure(editorSelect),true);
 assert.equal(editorSelect.value,'New');assert.deepEqual(editorSelect.options.map(o=>o.value),['Alternate','New']);
 const previous=editorSelect;await context.loadChunks(false);assert.equal(editorSelect,previous);assert.equal(ensure(editorSelect),true);
 context.API.get=async()=>{throw Error('snapshot unavailable');};editorSelect=null;await context.loadScript('new');assert.equal(editorSelect,null);assert.equal(errors.length,1);
})().catch(e=>{console.error(e);process.exitCode=1;});
""")

    def test_startup_waits_for_configuration_before_roster_ownership(self):
        self.run_js(r"""
const workbench=fs.readFileSync(require('path').join(require('path').dirname(process.argv[1]),'app-workbench.js'),'utf8');
let completeConfig,voiceCalls=0;
context.currentBookFilename='';context.window._voiceRosterFilename='';
Object.assign(context,{loadConfig:()=>new Promise(resolve=>{completeConfig=()=>{context.currentBookFilename='saved.json';resolve();};}),
 loadVoices:async()=>{voiceCalls++;context.window._voiceRosterFilename=context.currentBookFilename;},showActionError:()=>{throw Error('unexpected');},
 loadCastList:()=>{},loadSavedScripts:()=>{},loadDesignedVoices:()=>{},dsbLoadProjects:()=>{},updateSystemStats:()=>{},updateEtaStatus:()=>{},pollLmStudioStatus:()=>{},reattachRunningPollers:()=>{},setInterval:()=>{}});
context.document.addEventListener=()=>{};
let chunkCalls=0;Object.assign(context,{invalidateEditorIntegrity:()=>{},deliveryReviewView:0,loadChunksTimer:null,refreshEditorIntegrity:()=>{},refreshDeliveryReview:async()=>{},
 ensureChunkRefresh:async()=>{chunkCalls++;const html=context.buildSpeakerSelect({id:0,speaker:'Alice'});return html;}});
const chunksStart=source.indexOf('async function loadChunks(');const chunksEnd=source.slice(chunksStart).match(/^        }$/m);vm.runInContext(source.slice(chunksStart,chunksStart+chunksEnd.index+chunksEnd[0].length),context);
vm.runInContext(workbench.slice(workbench.indexOf('// Init')),context);
(async()=>{assert.equal(voiceCalls,0);const loading=context.loadChunks();await new Promise(resolve=>setImmediate(resolve));assert.equal(chunkCalls,0);completeConfig();await loading;assert.equal(voiceCalls,1);assert.equal(chunkCalls,1);assert.equal(context.window._voiceRosterStartupPending,null);
 const fresh=select('speaker','Alice');assert.equal(ensure(fresh),true);assert.equal(fresh.options.length,3);
 context.currentBookFilename='another.json';assert.equal(ensure(fresh),false);
})().catch(e=>{console.error(e);process.exitCode=1;});
""")

    def test_html_notice_reports_the_source_of_the_saved_reading(self):
        self.run_js(r'''
for (const [origin, model, notice] of [
    ['paste','html','Pasted reply chose HTML.'],
    ['paste','story','Pasted reply chose story text.'],
    ['marks','html','Quote marks indicate HTML.'],
    ['marks','story','Quote marks indicate story text.'],
    [undefined,'html','Saved as HTML.'],
    [undefined,'story','Saved as story text.']
]) {
    const html = context.buildHtmlChoice({html_choice:{origin,model,role:'speech',speaker:'Mara'}});
    assert(html.includes(notice), html);
    assert(!html.includes('Model chose'));
    assert(html.includes('data-speaker="Mara"'));
    assert(html.includes('data-speaker="NARRATOR"'));
}
''')

    def test_grouped_html_choices_identify_each_source_without_speaker_actions(self):
        self.run_js(r'''
const html = context.buildHtmlChoice({html_choices:[
    {source_index:2, origin:'paste', model:'html', role:'system'},
    {source_index:4, origin:'marks', model:'story', role:'speech', speaker:'Mara'}
]});
assert(html.includes('Source entry 3') && html.includes('Pasted reply chose HTML.'), html);
assert(html.includes('Source entry 5') && html.includes('Quote marks indicate story text.'), html);
assert(!html.includes('onHtmlChoice') && !html.includes('<button'));
''')

    def test_html_choice_ignores_a_button_without_a_row(self):
        self.run_js("context.onHtmlChoice({closest:()=>null});")

    def test_html_notice_shows_the_model_pick_and_uses_the_owned_speaker_edit(self):
        self.run_js(r'''
const build = choice => context.buildSpeakerSelect({id:2, speaker:'NARRATOR', html_choice:choice});
assert(!build(null).includes('HTML or story text?'));
const html = build({model:'html',role:'system',origin:'model'});
assert(html.includes('HTML or story text?'));
assert(html.includes('Model chose HTML.'));
assert(html.includes('data-speaker="SYSTEM"'));
assert(html.includes('onclick="onHtmlChoice(this)"'));
assert(html.includes("updateChunk(2, 'speaker', this.value)"));
assert(build({model:'story',role:'speech',origin:'model',speaker:'<A>'}).includes('Model chose story text.'));
assert(build({model:'story',role:'speech',speaker:'<A>'}).includes('data-speaker="&lt;A&gt;"'));
context.Option = function(label,value){this.value=value;};
context.Event = class {constructor(type){this.type=type;}};
const saved=[], field=select('speaker','NARRATOR');
field.add=option=>field.options.push(option);
field.dispatchEvent=e=>saved.push([e.type,field.value]);
let focused=false;
field.focus=()=>{focused=true;};
const row={isConnected:true,querySelector:()=>field};
const choose=speaker=>context.onHtmlChoice({dataset:{speaker},closest:()=>row});
choose('SYSTEM');
choose('NARRATOR');
choose('');
assert(focused);
row.isConnected=false;
choose('SYSTEM');
row.isConnected=true;
context.window._voiceRosterBookToken='book-b';
context.window._voicesNames=['New'];
choose('SYSTEM');
assert.deepEqual(saved,[['change','SYSTEM'],['change','NARRATOR']]);
''')

    def test_dropdown_labels_use_translated_strings(self):
        """#3424: alias and speaker dropdown labels must render through t()."""
        self.run_js(r'''
const translated = {
 'voice.card.alias-none': '-- Ninguno --',
 'voice.card.alias-invalid-self': '{name} (autoalias no válido)',
 'core.editor.no-speaker-selected': '-- Ningún hablante seleccionado --',
 'core.editor.speaker-custom': '{name} (personalizado)',
};
context.t = (key, english, values = {}) => {
 const text = Object.prototype.hasOwnProperty.call(translated, key) ? translated[key] : english;
 return String(text).replace(/\{(\w+)\}/g, (m, n) => Object.prototype.hasOwnProperty.call(values, n) ? String(values[n]) : m);
};
assert(context.renderInitialAliasOptions({name:'Alice',config:{alias_of:'Alice'}}).includes('Alice (autoalias no válido)'));
const aliasSel = select('alias', 'Alice', 'Alice');
ensure(aliasSel);
assert.equal(aliasSel.options[0].textContent, '-- Ninguno --');
assert.equal(aliasSel.options[1].textContent, 'Alice (autoalias no válido)');
const speakerCustom = select('speaker', 'Ghost');
ensure(speakerCustom);
assert.equal(speakerCustom.options[0].textContent, 'Ghost (personalizado)');
const speakerBlank = select('speaker', '');
ensure(speakerBlank);
assert.equal(speakerBlank.options[0].textContent, '-- Ningún hablante seleccionado --');
assert(context.buildSpeakerSelect({id:1,speaker:''}).includes('-- Ningún hablante seleccionado --'));
assert(context.buildSpeakerSelect({id:1,speaker:'Ghost'}).includes('Ghost (personalizado)'));
''')
