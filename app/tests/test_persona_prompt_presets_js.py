"""Issue #3608: Persona and Voice Design presets and the SYSTEM box in Setup's Prompt Studio.

Drives the real Setup preset actions, loadConfig(), loadMissingPromptDefaults() and
buildConfigPayload() slices, and reads the shipped markup. All text is synthetic.
"""
import json
from pathlib import Path
import re
import unittest

from tests import test_prompt_preset_transactions_js as actions
from tests import test_review_preset_upgrade_js as loading
from tests.test_pass2_prompt_studio import EditorParser

STATIC = Path(__file__).resolve().parents[1] / 'static'
FAMILIES = ('persona', 'voice_design')
# Preset family -> the two editor boxes and the prompts.* fields a run reads.
SEED = r'''
const FAMILIES={
 persona:{boxes:['persona-system-prompt','persona-user-prompt'],fields:['persona_system_prompt','persona_user_prompt']},
 voice_design:{boxes:['voice_design-system-prompt','persona-advanced-prompt'],fields:['voice_design_system_prompt','persona_advanced_prompt']},
 review:{boxes:['review-system-prompt','review-user-prompt'],fields:['review_system_prompt','review_user_prompt']}};
const DEFAULT={system_prompt:'checked-in system',user_prompt:'checked-in user'};
const CUSTOM={name:'Mine',description:'why',system_prompt:'custom system',user_prompt:'custom user'};
// passPromptDefaults must already have each family: a build without it throws here.
function seedFamily(pass,presets=[CUSTOM],active='Mine'){
 run(`Object.assign(passPromptDefaults[${JSON.stringify(pass)}],${JSON.stringify(DEFAULT)});renderPassPromptPresets(${JSON.stringify(pass)},${JSON.stringify(presets)},${JSON.stringify(active)});`);
}
const boxes=pass=>FAMILIES[pass].boxes.map(id=>element(id).value);
const type=(pass,...texts)=>FAMILIES[pass].boxes.forEach((id,i)=>{element(id).value=texts[i];});
const sent=(prompts,pass)=>FAMILIES[pass].fields.map(field=>prompts[field]);
'''


class PersonaPresetActionTests(unittest.TestCase):
    def run_case(self, code):
        return actions.PromptPresetTransactionTests().run_case(SEED + code)

    def test_select_switches_both_boxes_and_asks_before_dropping_edits(self):
        self.run_case(r'''
for(const pass of ['persona','voice_design']){
 seedFamily(pass);const select=element(pass+'-prompt-preset-select');
 assert.strictEqual(select.value,'0');assert.deepStrictEqual(boxes(pass),['custom system','custom user']);
 select.value='-1';await select.onchange();
 assert.deepStrictEqual(boxes(pass),['checked-in system','checked-in user']);
 assert.strictEqual(run(`activePassPromptPreset.${pass}`),'default');
 type(pass,'unsaved system','checked-in user');
 let asked=0;context.showConfirm=async()=>{asked++;return false;};
 select.value='0';await select.onchange();
 assert.strictEqual(asked,1);assert.deepStrictEqual(boxes(pass),['unsaved system','checked-in user'],'refusing keeps the edit');
 assert.strictEqual(select.value,'-1');
 context.showConfirm=async()=>true;select.value='0';await select.onchange();
 assert.deepStrictEqual(boxes(pass),['custom system','custom user']);
}
''')

    def test_save_update_and_delete_send_the_text_a_run_reads(self):
        self.run_case(r'''
mode='success';
for(const pass of ['persona','voice_design']){
 seedFamily(pass,[],'default');type(pass,'new system','new user');const titles=[];
 context.showPresetEditor=async options=>{titles.push(options.title);return {name:'Another',description:'reason'};};
 await context.window.savePassPromptPreset(pass);
 assert.strictEqual(persisted.prompts[pass+'_preset'],'Another');
 assert.deepStrictEqual(persisted.prompts[pass+'_prompt_presets'],[{name:'Another',description:'reason',system_prompt:'new system',user_prompt:'new user'}]);
 assert.deepStrictEqual(sent(persisted.prompts,pass),['new system','new user']);
 assert.strictEqual(titles[0],pass==='persona'?'Save persona prompt preset':'Save Voice Design prompt preset');
 assert.strictEqual(toasts.at(-1)[0],pass==='persona'?'Persona prompt preset saved.':'Voice Design prompt preset saved.');

 type(pass,'updated system','new user');
 await context.window.savePassPromptPreset(pass);
 assert.strictEqual(persisted.prompts[pass+'_prompt_presets'].length,1,'the same name updates the preset');
 assert.strictEqual(persisted.prompts[pass+'_prompt_presets'][0].system_prompt,'updated system');

 await context.window.deletePassPromptPreset(pass);
 assert.strictEqual(persisted.prompts[pass+'_preset'],'default');
 assert.deepStrictEqual(persisted.prompts[pass+'_prompt_presets'],[]);
 assert.deepStrictEqual(sent(persisted.prompts,pass),['checked-in system','checked-in user'],'a run must not keep the deleted text');
 assert.deepStrictEqual(boxes(pass),['checked-in system','checked-in user']);
 const count=posts.length;await context.window.deletePassPromptPreset(pass);
 assert.strictEqual(posts.length,count,'Default cannot be deleted');assert.strictEqual(toasts.at(-1)[1],'warning');
}
''')

    def test_deleting_a_review_preset_also_stops_sending_its_text(self):
        self.run_case(r'''
mode='success';seedFamily('review');
await context.window.deletePassPromptPreset('review');
assert.deepStrictEqual(sent(persisted.prompts,'review'),['checked-in system','checked-in user']);
assert.deepStrictEqual(boxes('review'),['checked-in system','checked-in user']);
''')

    def test_deleting_a_step_preset_sends_no_extra_fields(self):
        self.run_case(r'''
mode='success';seed();await context.window.deletePassPromptPreset('pass1');
assert.strictEqual(persisted.prompts.pass1_preset,'default');
assert(!('undefined' in persisted.prompts));assert(!('pass1_system_prompt' in persisted.prompts));
''')

    def test_failed_save_and_delete_keep_the_editor_and_the_list(self):
        self.run_case(r'''
mode='fail';
for(const pass of ['persona','voice_design']){
 seedFamily(pass);type(pass,'unsaved system','unsaved user');const before=snapshot();
 for(const action of ['savePassPromptPreset','deletePassPromptPreset']){
  const errors=toasts.length;await context.window[action](pass);
  assert.strictEqual(snapshot(),before,action);assert.deepStrictEqual(boxes(pass),['unsaved system','unsaved user']);
  assert.strictEqual(toasts.length,errors+1);assert.strictEqual(toasts.at(-1)[1],'error');
 }
}
assert.strictEqual(persisted,null);
''')

    def test_plain_save_keeps_edits_as_an_edited_default(self):
        self.run_case(r'''
for(const pass of ['persona','voice_design']){
 seedFamily(pass,[],'default');
 let prompts=context.buildConfigPayload(2).prompts;
 assert.strictEqual(prompts[pass+'_preset'],'default');assert.deepStrictEqual([...prompts[pass+'_prompt_presets']],[]);
 assert.deepStrictEqual(sent(prompts,pass),['checked-in system','checked-in user']);
 type(pass,'edited system','checked-in user');
 prompts=context.buildConfigPayload(2).prompts;
 assert.strictEqual(prompts[pass+'_preset'],'default (edited)');
 assert.strictEqual(prompts[pass+'_prompt_presets'][0].system_prompt,'edited system');
 assert.deepStrictEqual(sent(prompts,pass),['edited system','checked-in user']);
}
''')

    def test_blank_voice_design_system_prompt_on_default_stays_default(self):
        self.run_case(r'''
seedFamily('voice_design',[],'default');
let asked=0;context.showConfirm=async()=>{asked++;return true;};
for(const blank of ['','   \n\t']){
 type('voice_design',blank,'checked-in user');
 const prompts=context.buildConfigPayload(2).prompts;
 assert.strictEqual(prompts.voice_design_preset,'default');
 assert.deepStrictEqual([...prompts.voice_design_prompt_presets],[]);
 assert.strictEqual(prompts.voice_design_system_prompt,blank);
}
const select=element('voice_design-prompt-preset-select');
seedFamily('voice_design',[CUSTOM],'default');
type('voice_design','','checked-in user');
select.value='0';await select.onchange();
assert.strictEqual(asked,0,'blank Voice Design system prompt on Default is not an unsaved edit');
assert.deepStrictEqual(boxes('voice_design'),['custom system','custom user']);
''')

    def test_every_real_edit_counts_and_a_stored_blank_does_not(self):
        self.run_case(r'''
const saved=()=>JSON.parse(JSON.stringify(context.buildConfigPayload(2).prompts));
let asked=0;context.showConfirm=async()=>{asked++;return true;};
for(const pass of ['persona','voice_design','review']){
 for(const text of ['checked-in system','','custom system\n']){
  seedFamily(pass);type(pass,text,'custom user');
  assert.strictEqual(saved()[pass+'_preset'],'Mine');
  assert.strictEqual(saved()[pass+'_prompt_presets'][0].system_prompt,text,'an edit to a preset is never dropped');
 }
}
for(const [pass,...texts] of [['persona','','checked-in user'],['review','','checked-in user'],['voice_design','checked-in system','']]){
 seedFamily(pass,[],'default');type(pass,...texts);
 assert.strictEqual(saved()[pass+'_preset'],'default (edited)','only the Voice Design system text may be blank on Default');
}
const {user_prompt,...withoutText}=CUSTOM;
for(const preset of [{...CUSTOM,user_prompt:''},withoutText]){
 for(const shown of ['checked-in user','']){
  seedFamily('voice_design',[preset]);
  assert.deepStrictEqual(boxes('voice_design'),['custom system','checked-in user']);
  type('voice_design','custom system',shown);
  assert.deepStrictEqual(saved().voice_design_prompt_presets,[preset],'the default text is not copied into the preset');
  const select=element('voice_design-prompt-preset-select');select.value='-1';await select.onchange();
  assert.strictEqual(asked,0);
 }
}
assert.strictEqual(run("isPassPromptFieldUnchanged('attribution','example','',undefined,{})"),true,'a missing default is a blank');
''')

    def test_preset_names_are_shown_as_text_never_as_markup(self):
        self.run_case(r'''
const name='<img src=x onerror="boom()">';
context.document.createElement=tag=>({tag,set innerHTML(value){throw Error('markup from a preset name');}});
for(const pass of ['persona','voice_design']){
 const select=element(pass+'-prompt-preset-select');select.options=[];
 select.replaceChildren=()=>{select.options=[];};select.appendChild=option=>select.options.push(option);
 seedFamily(pass,[{...CUSTOM,name}],name);
 assert.deepStrictEqual(select.options.map(o=>[o.tag,o.value,o.textContent]),[['option','-1','Default (checked-in prompt)'],['option','0',name]]);
}
''')

    def test_server_step_names_are_translated_in_prompt_errors(self):
        self.run_case(r'''
run(source.slice(source.indexOf('function formatPromptStepLabel('),source.indexOf('function setFieldFeedback(')));
context.t=(key,english)=>`[${key}] ${english}`;context.formatServerValues=(key,detail,values)=>key+' '+values.step;
for(const key of ['error.prompts.missing_evidence','error.prompts.unescaped_braces','error.prompts.saved_unescaped_braces']){
 for(const [step,label] of [['Persona','persona'],['Voice Design','voice_design']]){
  const error=Error('detail');error.messageKey=key;error.messageValues={step,preset:'Mine'};
  assert(context.describeApiError(error).includes(`${key} [error.prompts.step.${label}] ${step}`),context.describeApiError(error));
 }
}
''')


class PersonaPresetLoadTests(unittest.TestCase):
    """The saved text a run reads survives opening Setup."""

    def run_js(self, code, prompts, defaults=None):
        config = loading.make_config()
        config['prompts'] = prompts
        loading.ReviewPresetUpgradeJsTests().run_js('(async()=>{' + SEED.replace('run(', 'read(') + code + '})();',
                                                    config=config, defaults=defaults or loading.make_defaults())

    SAVED = {'persona_system_prompt': 'saved persona system', 'persona_user_prompt': 'saved persona user',
             'voice_design_system_prompt': 'saved design system', 'persona_advanced_prompt': 'saved design user'}
    CHECK_SAVED = r'''
assert.deepStrictEqual(boxes('persona'),['saved persona system','saved persona user']);
assert.deepStrictEqual(boxes('voice_design'),['saved design system','saved design user']);
const prompts=ctx.buildConfigPayload(2).prompts;
assert.deepStrictEqual(sent(prompts,'persona'),['saved persona system','saved persona user']);
assert.deepStrictEqual(sent(prompts,'voice_design'),['saved design system','saved design user']);
assert.strictEqual(prompts.persona_preset,'default (edited)');assert.strictEqual(prompts.voice_design_preset,'default (edited)');
const select=element('voice_design-prompt-preset-select');select.value='-1';await select.onchange();
assert.deepStrictEqual(boxes('voice_design'),['Synthetic voice design system','Synthetic persona advanced']);
'''

    def test_custom_text_from_an_old_config_survives_load(self):
        self.run_js('await ctx.loadConfig();' + self.CHECK_SAVED, self.SAVED)

    def test_custom_text_survives_when_the_defaults_were_loaded_first(self):
        self.run_js('await ctx.loadMissingPromptDefaults();await ctx.loadConfig();' + self.CHECK_SAVED, self.SAVED)

    def test_text_survives_when_the_selected_preset_is_no_longer_listed(self):
        self.run_js('await ctx.loadConfig();' + self.CHECK_SAVED, {
            **self.SAVED, 'persona_preset': 'Gone', 'voice_design_preset': 'Gone',
            'voice_design_prompt_presets': [{'name': 'Other', 'system_prompt': 'other', 'user_prompt': 'other'}]})

    def test_a_listed_preset_is_applied_on_load(self):
        self.run_js(r'''
await ctx.loadConfig();
assert.deepStrictEqual(boxes('persona'),['preset system','preset user']);
assert.deepStrictEqual(boxes('voice_design'),['preset system','preset user']);
assert.strictEqual(read('activePassPromptPreset.persona'),'Mine');
assert.strictEqual(element('voice_design-prompt-preset-select').value,'0');
''', {**self.SAVED, **{key: value for family in FAMILIES for key, value in (
            (f'{family}_preset', 'Mine'),
            (f'{family}_prompt_presets', [{'name': 'Mine', 'system_prompt': 'preset system',
                                           'user_prompt': 'preset user'}]))}})

    def test_absent_text_shows_the_checked_in_prompts_without_a_false_edit(self):
        self.run_js(r'''
await ctx.loadConfig();
assert.deepStrictEqual(boxes('persona'),['Synthetic persona system','Synthetic persona user {speaker}']);
assert.deepStrictEqual(boxes('voice_design'),['Synthetic voice design system','Synthetic persona advanced']);
assert(!('voice_design-user-prompt' in elements),'the user text box is persona-advanced-prompt');
const prompts=ctx.buildConfigPayload(2).prompts;
for(const pass of ['persona','voice_design']){
 assert.strictEqual(prompts[pass+'_preset'],'default');assert.strictEqual(prompts[pass+'_prompt_presets'].length,0);
}
''', {})

    def test_a_step_that_keeps_text_only_in_presets_still_shows_its_default(self):
        self.run_js(r'''
await ctx.loadMissingPromptDefaults();
element('pass1-system-prompt').value='left over from an earlier load';
await ctx.loadConfig();
assert.strictEqual(element('pass1-system-prompt').value,'Synthetic pass1 system');
''', self.SAVED)

    def test_loaded_defaults_do_not_overwrite_a_selected_presets_blank_compilation_prompt(self):
        self.run_js(r'''
read("activePassPromptPreset.voice_design='Mine'");
await ctx.loadMissingPromptDefaults();
assert.deepStrictEqual(boxes('voice_design'),['','']);
assert.strictEqual(element('persona-system-prompt').value,'Synthetic persona system');
''', {})

    def test_reloading_preset_with_blank_field_switches_without_false_discard(self):
        for preset in (
            {'name': 'RulesOnly', 'description': '', 'system_prompt': 'Custom rules.', 'user_prompt': ''},
            {'name': 'CompileOnly', 'description': '', 'system_prompt': '', 'user_prompt': 'Custom {character_ref}'},
        ):
            with self.subTest(preset=preset['name']):
                self.run_js(r'''
let asked=0;ctx.showConfirm=async()=>{asked++;return true;};
await ctx.loadConfig();
const select=element('voice_design-prompt-preset-select');
assert.strictEqual(select.value,'0');
select.value='-1';await select.onchange();
assert.strictEqual(asked,0,'switching away from an unmodified preset with a blank field needs no discard warning');
assert.deepStrictEqual(boxes('voice_design'),['Synthetic voice design system','Synthetic persona advanced']);
select.value='0';await select.onchange();
element('voice_design-system-prompt').value='Actual unsaved edit';
select.value='-1';await select.onchange();
assert.strictEqual(asked,1,'a real edit still asks before discarding');
''', {'voice_design_preset': preset['name'], 'voice_design_prompt_presets': [preset],
      'voice_design_system_prompt': preset['system_prompt'],
      'persona_advanced_prompt': preset['user_prompt']})

    def test_a_default_the_server_could_not_read_never_becomes_the_word_undefined(self):
        defaults = {key: value for key, value in loading.make_defaults().items()
                    if not key.startswith(('persona_', 'voice_design_'))}
        self.run_js(r'''
await ctx.loadConfig();
for(const pass of ['persona','voice_design']){
 const select=element(pass+'-prompt-preset-select');select.value='-1';await select.onchange();
 assert.deepStrictEqual(boxes(pass),['','']);
}
''', self.SAVED, defaults=defaults)


class PersonaPresetMarkupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = EditorParser()
        cls.parser.feed((STATIC / 'index.html').read_text(encoding='utf8'))
        cls.by_id = {}
        for node in cls.parser.nodes:
            if node.get('id'):
                cls.by_id.setdefault(node['id'], []).append(node)

    def get_node(self, identity):
        self.assertEqual(1, len(self.by_id.get(identity, [])), identity)
        return self.by_id[identity][0]

    def test_every_control_is_named_described_and_inside_prompt_studio(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                prefix = f'{family}-prompt-preset'
                select = self.get_node(f'{prefix}-select')
                label = self.get_node(f'{prefix}-label')
                self.assertEqual(('select', 'label', f'{prefix}-select'), (select['tag'], label['tag'], label['for']))
                self.assertEqual(f'{family}-prompt-help', select['aria-describedby'])
                self.assertIn('data-i18n', self.get_node(f'{family}-prompt-help'))
                for action, handler in (('save', 'savePassPromptPreset'), ('delete', 'deletePassPromptPreset')):
                    button = self.get_node(f'{prefix}-{action}')
                    self.assertEqual(('button', 'button'), (button['tag'], button['type']))
                    self.assertEqual(f'{prefix}-{action} {prefix}-label', button['aria-labelledby'])
                    self.assertEqual(f"{handler}('{family}')", button['onclick'])
                    self.assertIn('data-config-save-action', button)
                    self.assertIn('settings-prompts', button['parents'])
                self.assertIn('settings-prompts', select['parents'])

    def test_system_box_is_labelled_described_limited_and_before_the_compilation_prompt(self):
        box = self.get_node('voice_design-system-prompt')
        self.assertEqual(('textarea', '100000'), (box['tag'], box['maxlength']))
        self.assertEqual('voice_design-system-prompt-help', box['aria-describedby'])
        self.assertIn('data-i18n', self.get_node('voice_design-system-prompt-help'))
        labels = [n for n in self.parser.nodes if n['tag'] == 'label' and n.get('for') == 'voice_design-system-prompt']
        self.assertEqual(['setup.prompts.voice-design-system-prompt.label'], [n.get('data-i18n') for n in labels])
        self.assertIn('settings-prompts', box['parents'])
        order = [n['id'] for n in self.parser.nodes if n.get('id') in {
            'persona-prompt-preset-select', 'persona-system-prompt', 'persona-user-prompt',
            'voice_design-prompt-preset-select', 'voice_design-system-prompt', 'persona-advanced-prompt'}]
        self.assertEqual(['persona-prompt-preset-select', 'persona-system-prompt', 'persona-user-prompt',
                          'voice_design-prompt-preset-select', 'voice_design-system-prompt',
                          'persona-advanced-prompt'], order)

    def test_every_new_message_is_translated_with_the_same_placeholders(self):
        keys = ('setup.prompts.persona-preset.label', 'setup.prompts.persona-preset.help',
                'setup.prompts.voice-design-preset.label', 'setup.prompts.voice-design-preset.help',
                'setup.prompts.voice-design-system-prompt.label', 'setup.prompts.voice-design-system-prompt.help',
                'setup.prompts.save-persona-title', 'setup.prompts.save-voice-design-title',
                'setup.prompts.saved-persona', 'setup.prompts.saved-voice-design',
                'error.prompts.step.persona', 'error.prompts.step.voice_design', 'error.prompts.missing_evidence')
        catalogs = {name: json.loads((STATIC / f'i18n/ui.{name}.json').read_text(encoding='utf8'))
                    for name in ('en', 'es-419', 'ja', 'zh-CN')}
        for key in keys:
            for name, catalog in catalogs.items():
                with self.subTest(key=key, locale=name):
                    self.assertTrue(catalog[key].strip())
                    self.assertEqual(sorted(re.findall(r'\{\w+\}', catalogs['en'][key])),
                                     sorted(re.findall(r'\{\w+\}', catalog[key])))
                    if name != 'en':
                        self.assertNotEqual(catalogs['en'][key], catalog[key])


if __name__ == '__main__':
    unittest.main()
