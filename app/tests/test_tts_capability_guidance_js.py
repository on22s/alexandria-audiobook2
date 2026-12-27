import json
import ast
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from tests.test_ui_help_js import DOM_FIXTURE
from tts_capabilities import get_tts_capability_modes

STATIC = Path(__file__).resolve().parent.parent / 'static'

class TtsCapabilityGuidanceJsTests(unittest.TestCase):
    def test_summary_uses_server_message_keys_and_current_english_fallbacks(self):
        script = DOM_FIXTURE + r'''
context.window=context;
for(const id of ['tts-mode','tts-capability-summary']){body.appendChild(new Element('div',{id}));}
context.API={post(){throw Error('must not contact server');}};
load();
const fallback=context.t;
context.t=(key,english,values)=>fallback(key,{'test.server.description':'Translated server description.','test.server.note':'Translated server note.'}[key]||english,values);
const modes=''' + json.dumps(get_tts_capability_modes()) + r''';
for(const [mode,capability] of Object.entries(modes)){
 document.getElementById('tts-mode').value=mode;
 capability.description='Updated server description for '+mode+'.';capability.language_note='Updated server language note for '+mode+'.';
 capability.description_key='test.server.description';capability.language_note_key='test.server.note';
 context.setTtsCapabilityModes(modes);
 const summary=document.getElementById('tts-capability-summary');
 assert(summary.textContent.includes('Translated server description.'));assert(summary.textContent.includes('Translated server note.'));
 delete capability.description_key;delete capability.language_note_key;context.applyTtsCapabilityGuidance();
 assert(summary.textContent.includes(capability.description));assert(summary.textContent.includes(capability.language_note));
 assert(summary.textContent.includes('does not mean a model or server is loaded or ready'));
}
'''
        result = subprocess.run(['node', '-e', script, str(STATIC / 'js/app-tts-capabilities.js')], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_mode_changes_preserve_assignment_fields_and_warn_without_posting(self):
        setup = r'''
context.window=context;document.addEventListener=()=>{};
for(const id of ['tts-mode','tts-capability-summary','tts-url-group','tts-device-group','tts-local-options','tts-external-timeout-group']){body.appendChild(new Element('div',{id}));}
const card=new Element('div',{class:'voice-card card-body'}), choice=new Element('input',{class:'voice-type'});choice.value='lora';choice.checked=true;card.appendChild(choice);body.appendChild(card);
const originalQuery=card.querySelector;card.querySelector=s=>s==='.voice-type:checked'?choice:card.querySelectorAll(s)[0]||null;
for(const kind of ['custom','builtin-lora','clone','lora','design','ensemble']){card.appendChild(new Element('div',{class:kind+'-opts'}));}
context.API={post(){throw Error('must not save');}};
load();
'''
        code = DOM_FIXTURE + setup + '\nconst modes=' + json.dumps(get_tts_capability_modes()) + r''';
document.getElementById('tts-mode').value='external';context.setTtsCapabilityModes(modes);
assert.equal(choice.checked,true);assert.equal(choice.value,'lora');assert.equal(document.getElementById('tts-url-group').style.display,'');assert.equal(document.getElementById('tts-device-group').style.display,'none');assert.equal(card.querySelector('.tts-capability-notice').hidden,false);
assert.match(card.querySelector('.tts-capability-notice').textContent,/assignment is kept/);
document.getElementById('tts-mode').value='local';context.applyTtsCapabilityGuidance();assert.equal(choice.checked,true);assert.equal(choice.value,'lora');assert.equal(card.querySelector('.tts-capability-notice').hidden,true);assert.equal(document.getElementById('tts-device-group').style.display,'');
document.getElementById('tts-mode').value='external';let saves=0;context.saveVoicesDebounced=()=>{saves++;};
const core=fs.readFileSync(process.argv[1].replace('app-tts-capabilities.js','app-core.js'),'utf8'),start=core.indexOf('function showVoiceTypeOptions(');vm.runInContext(core.slice(start,core.indexOf('        async function refreshVoiceMetadata()',start)),context);
choice.value='design';context.toggleVoiceType(choice);assert.equal(saves,1);assert.equal(card.querySelector('.tts-capability-notice').hidden,false);assert.equal(card.querySelector('.design-opts').style.display,'block');assert.equal(choice.value,'design');
context.setTtsCapabilityModes(null);assert.equal(choice.checked,true);assert.match(card.querySelector('.tts-capability-notice').textContent,/capabilities unavailable/);assert(!choice.hasAttribute('aria-description'));assert.match(document.getElementById('tts-capability-summary').textContent,/unavailable/);
'''
        from tests.frontend_source import build_frontend_js_dir
        result = subprocess.run(['node', '-e', code, str(build_frontend_js_dir(STATIC)/'app-tts-capabilities.js')], capture_output=True, text=True, timeout=15)
        self.assertEqual(0,result.returncode,result.stderr)

    def run_external_capabilities_case(self, script_body):
        setup = r'''
document.addEventListener=()=>{};
for(const pair of [['tts-mode','select'],['tts-capability-summary','p'],['tts-url-group','div'],['tts-device-group','div'],['tts-local-options','div'],['tts-external-timeout-group','div'],['tts-url','input'],['tts-external-urls','textarea'],['tts-external-timeout','input'],['tts-external-server-number','input'],['tts-external-capabilities-check','button'],['tts-external-capabilities-status','p'],['tts-external-capabilities-results','div']]){body.appendChild(new Element(pair[1],{id:pair[0]}));}
document.getElementById('tts-mode').value='external';
document.getElementById('tts-url').value='http://saved.example:7860';
document.getElementById('tts-external-urls').value='';
document.getElementById('tts-external-timeout').value='300';
document.getElementById('tts-external-server-number').value='1';
let post_calls=[];
function rendered_text(){const results=document.getElementById('tts-external-capabilities-results');return results.textContent+results.children.map(child=>child.textContent).join(' ');}
context.API={post(url,body){post_calls.push([url,body]);return Promise.resolve(make_response());}};
function make_report(){return {fingerprint:'schema-1',operations:{custom:{status:'supported',endpoint:'custom-endpoint',adapter:'adapter-a',parameters:['text'],missing:[]},clone:{status:'unsupported',endpoint:null,adapter:null,parameters:['ref_audio'],missing:['ref_audio']}},unsupported_operations:['design','ensemble']};}
function make_response(){return {server_index:0,settings:{mode:'external',url:'http://saved.example:7860',external_urls:[],external_timeout_seconds:300},capabilities:make_report()};}
const numericCore=fs.readFileSync(process.argv[1].replace('app-tts-capabilities.js','app-core.js'),'utf8'),numericStart=numericCore.indexOf('function getNumFieldValue(');
vm.runInContext(numericCore.slice(numericStart,numericCore.indexOf('\n        }',numericStart)+10),context);
load();
if (typeof context.setTtsSavedMode === 'function') { context.setTtsSavedMode('external'); }
'''
        code = DOM_FIXTURE + setup + '\n(async () => {\n' + script_body + '\n})().catch(error => { console.error(error); process.exitCode = 1; });'
        from tests.frontend_source import build_frontend_js_dir
        result = subprocess.run(['node', '-e', code, str(build_frontend_js_dir(STATIC)/'app-tts-capabilities.js')], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_external_capabilities_check_is_explicit_and_renders_report(self):
        script_body = r'''
assert.equal(post_calls.length,0);
context.setTtsCapabilityModes({external:{description:'External mode.',language_note:'Note.',controls:{server:true,external_timeout:true,device:false,local_options:false},voice_types:{custom:true,clone:true}}});
assert.equal(post_calls.length,0);
await context.checkTtsExternalCapabilities();
assert.equal(post_calls.length,1);
assert.equal(post_calls[0][0],'/api/tts/external-capabilities');
assert.equal(post_calls[0][1].server_index,0);
const results_text=rendered_text();
assert.match(results_text,/Schema compatibility report/);
assert.match(results_text,/custom: status supported/);
assert.match(results_text,/custom-endpoint/);
assert.match(results_text,/required fields text/);
assert.match(results_text,/clone: status unsupported/);
assert.match(results_text,/missing fields ref_audio/);
assert.match(results_text,/Unsupported server operations: design, ensemble/);
assert.match(document.getElementById('tts-external-capabilities-status').textContent,/generation revalidates every call/);
'''
        self.run_external_capabilities_case(script_body)

    def test_external_capabilities_unsaved_mismatch_and_edit_clear_report(self):
        script_body = r'''
await context.checkTtsExternalCapabilities();
assert.match(rendered_text(),/custom-endpoint/);
context.clearTtsExternalCapabilitiesReport('Saved server check cleared because settings changed.');
assert.equal(document.getElementById('tts-external-capabilities-results').textContent,'');
document.getElementById('tts-url').value='http://unsaved.example:7860';
await context.checkTtsExternalCapabilities();
assert.match(document.getElementById('tts-external-capabilities-status').textContent,/Save Configuration first/);
assert.equal(document.getElementById('tts-external-capabilities-results').textContent,'');
'''
        self.run_external_capabilities_case(script_body)

    def test_external_capabilities_overlap_late_response_is_discarded(self):
        script_body = r'''
const pending=[];
context.API={post(url,body){return new Promise(resolve=>{pending.push({body,resolve});});}};
const first_request=context.checkTtsExternalCapabilities();
const second_request=context.checkTtsExternalCapabilities();
assert.equal(pending.length,1);
await second_request;
document.getElementById('tts-url').value='http://edited.example:7860';
context.clearTtsExternalCapabilitiesReport('Settings changed.');
pending[0].resolve(make_response());
await first_request;
assert.equal(rendered_text(),'');
document.getElementById('tts-url').value='http://saved.example:7860';
const latest_request=context.checkTtsExternalCapabilities();
assert.equal(pending.length,2);
pending[1].resolve(make_response());
await latest_request;
assert.match(rendered_text(),/custom-endpoint/);
assert.match(document.getElementById('tts-external-capabilities-status').textContent,/schema check completed/);
'''
        self.run_external_capabilities_case(script_body)

    def test_external_capabilities_malicious_metadata_is_inert_text(self):
        script_body = r'''
const payload='<img src=x onerror=alert(1)>';
context.API={post(){const report=make_report();report.operations.custom.endpoint=payload;return Promise.resolve({server_index:0,settings:{mode:'external',url:'http://saved.example:7860',external_urls:[],external_timeout_seconds:300},capabilities:report});}};
await context.checkTtsExternalCapabilities();
const results_element=document.getElementById('tts-external-capabilities-results');
assert.match(rendered_text(),/<img src=x onerror=alert\(1\)>/);
const seen_tags=[];
function walk_element(node){seen_tags.push((node.tagName||node.tag||'').toUpperCase());for(const child of node.children||[]){walk_element(child);}}
walk_element(results_element);
assert(!seen_tags.includes('IMG'));
assert(!seen_tags.includes('SCRIPT'));
'''
        self.run_external_capabilities_case(script_body)

    def test_blank_saved_timeout_uses_same_default_as_configuration_save(self):
        self.run_external_capabilities_case(r'''
for(const raw of ['', 'not-a-number', 'Infinity']){
document.getElementById('tts-external-timeout').value=raw;
await context.checkTtsExternalCapabilities();
assert.match(rendered_text(),/custom-endpoint/);
assert.match(document.getElementById('tts-external-capabilities-status').textContent,/schema check completed/);
}
''')

    def test_check_errors_disclose_safe_actionable_category(self):
        self.run_external_capabilities_case(r'''
for(const [status,pattern] of [[400,/Save Configuration/],[409,/running|changed/],[503,/cleanup/]]){
 context.API={post(){return Promise.reject(Object.assign(new Error('PRIVATE_TOKEN'),{status,detail:'PRIVATE_TOKEN'}));}};
 await context.checkTtsExternalCapabilities();
 const text=document.getElementById('tts-external-capabilities-status').textContent;
 assert.match(text,pattern);assert(!text.includes('PRIVATE_TOKEN'));
 assert.equal(document.getElementById('tts-external-capabilities-check').disabled,false);
}
''')

    def test_design_optional_features_are_validated_and_rendered_and_drive_clone_delivery(self):
        script_body = r'''
const modern=make_report();
modern.operations.clone.parameters=['ref_audio','text','speaker','instruct','character_style'];
modern.operations.clone.optional_parameters=['speaker','instruct','character_style'];
modern.operations.clone.features={design_preview:true,per_line_instruct:true,speaker_name:true};
modern.operations.design={status:'supported',endpoint:'/generate_voice_design',adapter:'adapter-d',parameters:['description','sample_text'],missing:[],optional_parameters:['language','seed','instruct'],features:{design_preview:true,per_line_instruct:true,speaker_name:false},error:null};
modern.unsupported_operations=['ensemble'];
assert.equal(context.validateTtsExternalCapabilitiesReport(make_report()),true);
assert.equal(context.validateTtsExternalCapabilitiesReport(modern),true);
context.API={post(){return Promise.resolve({server_index:0,settings:{mode:'external',url:'http://saved.example:7860',external_urls:[],external_timeout_seconds:300},capabilities:modern});}};
await context.checkTtsExternalCapabilities();
const results_text=rendered_text();
assert.match(results_text,/design: status supported/);
assert.match(results_text,/\/generate_voice_design/);
assert.match(results_text,/optional fields speaker, instruct, character_style/);
assert.match(results_text,/clone: status unsupported; endpoint not reported; adapter not reported; required fields ref_audio, text; missing fields ref_audio; optional fields speaker, instruct, character_style; design preview yes; per-line instruct no; speaker name no/);
assert.match(results_text,/optional fields language, seed, instruct/);
assert.match(results_text,/required fields description, sample_text; missing fields none reported/);
const design_text=document.getElementById('tts-external-capabilities-results').children.map(child=>child.textContent).find(line=>line.startsWith('design:'));
// The report claims per-line instruct for design; Setup still says no and labels instruct as a preview field.
assert.match(design_text,/optional fields language, seed, instruct \(preview instruction\); design preview yes; per-line instruct no; speaker name no/);
// The report in the page never opens the box: only the server's record does.
assert.equal(context.getTtsExternalCloneDeliveryMode(),'unchecked');
assert.equal(context.ttsExternalCloneSupportsInstruct(),false);
assert.match(context.getCloneDeliveryNoteMarkup(),/The saved server has not been checked yet/);
context.clearTtsExternalCapabilitiesReport('Saved server check cleared because settings changed.');
assert.equal(context.getTtsExternalCloneDeliveryMode(),'unchecked');
const unusable=make_report();
unusable.operations.clone={status:'supported',endpoint:'/generate_voice_clone',adapter:'adapter-b',parameters:['ref_audio','text'],missing:[],optional_parameters:[],unusable_parameters:['instruct','character_style'],features:{design_preview:false,per_line_instruct:false,speaker_name:false}};
unusable.operations.custom.features={design_preview:false,per_line_instruct:true,speaker_name:true};
assert.equal(context.validateTtsExternalCapabilitiesReport(unusable),true);
const record_gets=[];
context.API={post(){return Promise.resolve({server_index:0,settings:{mode:'external',url:'http://saved.example:7860',external_urls:[],external_timeout_seconds:300},capabilities:unusable});},
 get(path){record_gets.push(path);return Promise.resolve({mode:'partial'});}};
await context.checkTtsExternalCapabilities();
await new Promise(resolve=>setTimeout(resolve,0));
// The check wrote the server's record, so the box reloads it.
assert.deepEqual(record_gets,['/api/tts/external-clone-delivery']);
assert.equal(context.getTtsExternalCloneDeliveryMode(),'partial');
assert.match(rendered_text(),/clone: status supported; endpoint \/generate_voice_clone; adapter adapter-b; required fields ref_audio, text; missing fields none reported; declared but not usable instruct, character_style; design preview no; per-line instruct no; speaker name no/);
// Custom dispatches its per-line fields, so Setup reports them.
const custom_line=document.getElementById('tts-external-capabilities-results').children.map(child=>child.textContent).filter(line=>line.startsWith('custom:')).pop();
assert.match(custom_line,/design preview no; per-line instruct yes; speaker name yes$/);
for(const broken of [
 {operation:'clone',patch:{features:{design_preview:'yes',per_line_instruct:true,speaker_name:true}}},
 {operation:'clone',patch:{optional_parameters:'speaker'}},
 {operation:'clone',patch:{unusable_parameters:'instruct'}},
 {operation:'clone',patch:{unusable_parameters:[3]}},
 {operation:'design',patch:{features:{design_preview:true,per_line_instruct:'no',speaker_name:false}}},
 {operation:'design',patch:{parameters:'description'}},
]){
 const report=make_report();report.operations[broken.operation]={...modern.operations[broken.operation],...broken.patch};
 assert.equal(context.validateTtsExternalCapabilitiesReport(report),false,JSON.stringify(broken));
}
'''
        self.run_external_capabilities_case(script_body)

    def test_fresh_v1_report_renders_the_legacy_compatibility_panel(self):
        from external_tts_capabilities import build_capability_report, EXPECTED_KINDS
        custom_names = ("text", "language", "speaker", "instruct", "model_size", "seed")
        clone_names = ("ref_audio", "ref_text", "text", "language", "use_xvector_only",
                       "model_size", "max_chunk_chars", "chunk_gap", "seed")
        def parameter(name, default=None, use_default=False):
            entry = {"parameter_name": name, "python_type": {"type": EXPECTED_KINDS[name]},
                     "parameter_has_default": use_default}
            if use_default:
                entry["parameter_default"] = default
            return entry
        cases = (
            ("no-defaults", False, False),
            ("legacy-defaults", True, False),
            ("legacy-missing-model-size", False, True),
        )
        for case_name, with_defaults, omit_model in cases:
            with self.subTest(case=case_name):
                custom_present = [name for name in custom_names if not (omit_model and name == "model_size")]
                clone_present = [name for name in clone_names if not (omit_model and name == "model_size")]
                metadata = {"named_endpoints": {
                    "/generate_custom_voice": {"parameters": [
                        parameter(name, -1, with_defaults and name == "seed") for name in custom_present]},
                    "/generate_voice_clone": {"parameters": [
                        parameter(name, 5, with_defaults and name == "seed") for name in clone_present]},
                }}
                fresh = build_capability_report("http://fixture", metadata)
                self.assertRegex(fresh["fingerprint"], r"^[0-9a-f]{64}$")
                # Main's rows: an undeclared model_size is a missing required parameter.
                status = "unsupported" if omit_model else "supported"
                missing = ["model_size"] if omit_model else []
                error = ("External TTS endpoint is missing required parameters or has required unknown parameters."
                         if omit_model else None)
                expected = {
                    "fingerprint": fresh["fingerprint"],
                    "operations": {
                        "custom": {"status": status,
                                   "endpoint": "/generate_custom_voice",
                                   "adapter": "external-tts-capabilities-v1", "parameters": custom_present,
                                   "missing": missing, "error": error},
                        "clone": {"status": status,
                                  "endpoint": "/generate_voice_clone",
                                  "adapter": "external-tts-capabilities-v1", "parameters": clone_present,
                                  "missing": missing, "error": error},
                    },
                    "unsupported_operations": ["design", "ensemble"],
                }
                self.assertEqual(expected, fresh)
                script_body = ("const fresh=" + json.dumps(fresh) + ";\n"
                               "const legacy=" + json.dumps(expected) + ";\n"
                               "const omit=" + json.dumps(omit_model) + ";\n" + r'''
const results=document.getElementById('tts-external-capabilities-results');
function lines(value){results.children.length=0;results.textContent='';context.renderTtsExternalCapabilitiesReport(value);return results.children.map(child=>child.textContent);}
assert.equal(context.validateTtsExternalCapabilitiesReport(fresh),true);
const legacy_lines=lines(legacy);
const fresh_lines=lines(fresh);
assert.deepEqual(fresh_lines,legacy_lines);
if(!omit){
 assert(fresh_lines.some(line=>line.includes('required fields text, language, speaker, instruct, model_size, seed;')));
 assert(fresh_lines.some(line=>line.includes('required fields ref_audio, ref_text, text, language, use_xvector_only, model_size, max_chunk_chars, chunk_gap, seed;')));
}else{
 assert(fresh_lines.some(line=>line.includes('required fields text, language, speaker, instruct, seed; missing fields model_size')));
 assert(fresh_lines.some(line=>line.includes('required fields ref_audio, ref_text, text, language, use_xvector_only, max_chunk_chars, chunk_gap, seed; missing fields model_size')));
}
assert(!fresh_lines.some(line=>line.startsWith('design:')));
assert(!fresh_lines.some(line=>line.includes('design preview')));
assert(!fresh_lines.some(line=>line.includes('optional fields')));
''')
                self.run_external_capabilities_case(script_body)

    def test_external_capabilities_transport_failure_hides_raw_error(self):
        script_body = r'''
context.API={post(){return Promise.reject(new Error('PRIVATE_TOKEN should not appear'));}};
await context.checkTtsExternalCapabilities();
const status_text=document.getElementById('tts-external-capabilities-status').textContent;
assert.match(status_text,/Saved server check failed/);
assert(!status_text.includes('PRIVATE_TOKEN'));
assert(!document.getElementById('tts-external-capabilities-results').textContent.includes('PRIVATE_TOKEN'));
'''
        self.run_external_capabilities_case(script_body)

    def test_two_malformed_design_aliases_keep_panel_diagnostic(self):
        from external_tts_capabilities import build_capability_report
        metadata = {"named_endpoints": {
            "/generate_voice_design": {"parameters": None},
            "/voice_design": {"parameters": None},
        }}
        report = build_capability_report("http://fixture", metadata)
        script_body = "const report=" + json.dumps(report) + ";\n" + r'''
const results=document.getElementById('tts-external-capabilities-results');
assert.equal(context.validateTtsExternalCapabilitiesReport(report),true);
context.renderTtsExternalCapabilitiesReport(report);
const lines=results.children.map(child=>child.textContent);
const design_line=lines.find(line=>line.startsWith('design:'));
assert(design_line,'declared design aliases must keep a visible diagnostic');
assert.match(design_line,/^design: status unknown/);
assert(design_line.includes('/generate_voice_design'));
assert(design_line.includes('/voice_design'));
assert.match(design_line,/malformed/);
'''
        self.run_external_capabilities_case(script_body)

    def test_two_valid_design_aliases_render_diagnostic_and_absent_alias_stays_hidden(self):
        from external_tts_capabilities import build_capability_report
        from tests.test_external_tts_capabilities import (
            clone_parameters, design_parameters, schema)
        ambiguous = schema(design_endpoint="/voice_design", design_entries=design_parameters())
        ambiguous["named_endpoints"]["/generate_voice_design"] = {"parameters": design_parameters()}
        ambiguous_report = build_capability_report("http://fixture", ambiguous)
        absent_metadata = schema(clone_entries=clone_parameters(optional_clone=True))
        absent_report = build_capability_report("http://fixture", absent_metadata)
        script_body = ("const ambiguous=" + json.dumps(ambiguous_report) + ";\n"
                       "const absent=" + json.dumps(absent_report) + ";\n" + r'''
const results=document.getElementById('tts-external-capabilities-results');
function lines(value){results.children.length=0;results.textContent='';context.renderTtsExternalCapabilitiesReport(value);return results.children.map(child=>child.textContent);}
assert.equal(context.validateTtsExternalCapabilitiesReport(ambiguous),true);
const ambiguous_lines=lines(ambiguous);
const design_line=ambiguous_lines.find(line=>line.startsWith('design:'));
assert(design_line,'declared ambiguous design aliases must keep a visible diagnostic');
assert(design_line.includes('/generate_voice_design'));
assert(design_line.includes('/voice_design'));
assert.match(design_line,/ambiguous/);
assert.equal(context.validateTtsExternalCapabilitiesReport(absent),true);
const absent_lines=lines(absent);
assert(!absent_lines.some(line=>line.startsWith('design:')),'no declared design alias keeps the legacy panel');
''')
        self.run_external_capabilities_case(script_body)

    def test_size_limited_design_alias_keeps_a_compact_size_diagnostic_row(self):
        from external_tts_capabilities import build_capability_report
        from tests.test_external_tts_capabilities import SIZE_ERROR_TEXT, design_parameters, parameter, schema
        metadata = schema(design_endpoint="/voice_design", design_entries=design_parameters() + [
            parameter("required_provider_field_%02d_" % index + "x" * 600, "str") for index in range(27)])
        report = build_capability_report("http://fixture", metadata)
        script_body = ("const report=" + json.dumps(report) + ";\n"
                       "const size_error=" + json.dumps(SIZE_ERROR_TEXT) + ";\n" + r'''
const results=document.getElementById('tts-external-capabilities-results');
assert.equal(context.validateTtsExternalCapabilitiesReport(report),true);
context.renderTtsExternalCapabilitiesReport(report);
const lines=results.children.map(child=>child.textContent);
const design_line=lines.find(line=>line.startsWith('design:'));
assert(design_line,'a declared design alias over the report size limit keeps a visible row');
assert.match(design_line,/^design: status unsupported/);
assert(design_line.includes(size_error));
assert(design_line.includes('Declared aliases: /voice_design.'));
assert(!design_line.includes('32 parameters'));
assert(lines.some(line=>line.startsWith('custom: status supported')));
''')
        self.run_external_capabilities_case(script_body)

    def test_size_limited_design_row_is_translated_with_its_aliases(self):
        from external_tts_capabilities import build_capability_report
        from tests.test_external_tts_capabilities import SIZE_ERROR_TEXT, design_parameters, parameter, schema
        metadata = schema(design_endpoint="/voice_design", design_entries=design_parameters() + [
            parameter("required_provider_field_%02d_" % index + "x" * 600, "str") for index in range(27)])
        report = build_capability_report("http://fixture", metadata)
        catalogs = {locale: json.loads((STATIC / "i18n" / ("ui.%s.json" % locale)).read_text(encoding="utf-8"))
                    for locale in ("en", "es-419", "ja", "zh-CN")}
        key = "setup.tts.cap.report.design-size-limited"
        for locale, catalog in catalogs.items():
            with self.subTest(locale=locale):
                self.assertEqual(["{aliases}"], [token for token in ("{aliases}",) if token in catalog[key]])
        expected = catalogs["ja"][key].replace("{aliases}", "/voice_design")
        script_body = ("const report=" + json.dumps(report) + ";\n"
                       "const catalog=" + json.dumps({key: catalogs["ja"][key]}, ensure_ascii=False) + ";\n"
                       "const expected=" + json.dumps(expected, ensure_ascii=False) + ";\n"
                       "const size_error=" + json.dumps(SIZE_ERROR_TEXT) + ";\n" + r'''
context.t=(key,fallback,values={})=>(catalog[key]??fallback).replace(/\{(\w+)\}/g,(match,name)=>values[name]??match);
const results=document.getElementById('tts-external-capabilities-results');
context.renderTtsExternalCapabilitiesReport(report);
const design_line=results.children.map(child=>child.textContent).find(line=>line.startsWith('design:')||line.includes('/voice_design'));
assert(design_line,'the compact design row stays visible');
assert(design_line.includes(expected),design_line);
assert(!design_line.includes(size_error),'the English size diagnostic must not show in another locale');
''')
        self.run_external_capabilities_case(script_body)

    def test_two_unsupported_design_aliases_show_each_reason_without_conflict_label(self):
        from external_tts_capabilities import build_capability_report
        from tests.test_external_tts_capabilities import design_parameters, parameter, schema
        base = design_parameters(include_optional=False)
        metadata = schema()
        metadata["named_endpoints"]["/generate_voice_design"] = {"parameters": base + [parameter("mode_hint", "str")]}
        metadata["named_endpoints"]["/voice_design"] = {"parameters": base + [parameter("voice_backend", "str")]}
        report = build_capability_report("http://fixture", metadata)
        script_body = "const report=" + json.dumps(report) + ";\n" + r'''
const results=document.getElementById('tts-external-capabilities-results');
assert.equal(context.validateTtsExternalCapabilitiesReport(report),true);
context.renderTtsExternalCapabilitiesReport(report);
const design_line=results.children.map(child=>child.textContent).find(line=>line.startsWith('design:'));
assert(design_line,'two declared but unusable design aliases keep a visible diagnostic');
assert.match(design_line,/^design: status unsupported/);
assert.match(design_line,/\/generate_voice_design: External TTS endpoint is missing/);
assert.match(design_line,/\/voice_design: External TTS endpoint is missing/);
assert.match(design_line,/missing fields mode_hint, voice_backend/);
assert(!/ambiguous/.test(design_line));
const broken={...report,operations:{...report.operations,design:{...report.operations.design,declared_aliases:'x'}}};
assert.equal(context.validateTtsExternalCapabilitiesReport(broken),false);
'''
        self.run_external_capabilities_case(script_body)

    def test_unknown_envelope_renders_mains_legacy_panel(self):
        from external_tts_capabilities import build_capability_report, make_unknown_capability_report
        malformed = build_capability_report("http://fixture", {"named_endpoints": {"/generate_custom_voice": None}})
        outage = make_unknown_capability_report("http://fixture", "External TTS capabilities are unavailable; check that the server is running and exposes a Gradio schema.")
        for label, report in (("malformed", malformed), ("outage", outage)):
            with self.subTest(label=label):
                legacy = {"fingerprint": report["fingerprint"], "unsupported_operations": ["design", "ensemble"],
                          "operations": {name: dict(report["operations"][name]) for name in ("custom", "clone")}}
                script_body = ("const report=" + json.dumps(report) + ";\n"
                               "const legacy=" + json.dumps(legacy) + ";\n" + r'''
const results=document.getElementById('tts-external-capabilities-results');
function lines(value){results.children.length=0;results.textContent='';context.renderTtsExternalCapabilitiesReport(value);return results.children.map(child=>child.textContent);}
assert.equal(context.validateTtsExternalCapabilitiesReport(report),true);
const report_lines=lines(report);
assert.deepEqual(report_lines,lines(legacy));
assert.equal(report_lines.filter(line=>/^(custom|clone): status unknown/.test(line)).length,2);
assert(!report_lines.some(line=>line.startsWith('design:')));
assert(!report_lines.some(line=>line.includes('design preview')));
''')
                self.run_external_capabilities_case(script_body)

    def test_saved_tts_mode_controls_clone_delivery_guidance_across_form_edit_save_and_load(self):
        modes = get_tts_capability_modes()
        script_body = r'''
context.window=context;
const modes=__MODES__;
const core=fs.readFileSync(process.argv[1].replace('app-tts-capabilities.js','app-core.js'),'utf8');
const field=body.appendChild(new Element('textarea',{id:'chunk-instruct-0',class:'chunk-instruct'}));
Object.defineProperty(field,'disabled',{get(){return this.hasAttribute('disabled');},set(value){if(value){this.setAttribute('disabled','');}else{this.removeAttribute('disabled');}}});
const note=body.appendChild(new Element('small',{id:'chunk-delivery-note-0',class:'chunk-delivery-note'}));
const row=body.appendChild(new Element('tr',{class:'chunk-row','data-clone-ignores-delivery':'true'}));
row.querySelector=selector=>selector==='.chunk-instruct'?field:selector==='.chunk-delivery-note'?note:null;
if (typeof context.setTtsSavedMode === 'function') { context.setTtsSavedMode('local'); }
context.setTtsCapabilityModes(modes);
context.ttsExternalCapabilitiesReport={operations:{clone:{features:{design_preview:true,per_line_instruct:true,speaker_name:true}}}};
context.applyCloneDeliveryCapabilityUi();
assert.equal(field.disabled,false);
assert.match(note.innerHTML,/Clone voices ignore per-line delivery instructions\./);
vm.runInContext("var llmProfiles={}, currentLlmMode='local', savedLlmMode='local', currentIsRemote=false, failoverIsRemote=false, legacyChunkSize=3000, activePromptPreset='default', promptPresets=[], passPromptDefaults={}, savedConfigPromptSnapshot=null, configSavePending=false, maxPauseMs=null;", context);
for(const name of ['renderConfigWarnings','applyPauseSupport','renderActiveLlmModeBadge','populateLlmInputs','onLlmModeChange','toggleSubBatchFields','renderPromptPresets','loadMissingPromptDefaults','applyCurrentBookFilename','renderReviewLabelsOnlyPointer']) {
 context[name]=()=>{};
}
context.toggleTTSMode=()=>context.applyTtsCapabilityGuidance();
const loadStart=core.indexOf('async function loadConfig()'), loadEnd=core.indexOf('// Reset prompts and generation settings to factory defaults',loadStart);
assert(loadStart>=0 && loadEnd>loadStart);
const lookup=document.getElementById;
document.getElementById=id=>lookup(id)||body.appendChild(new Element('input',{id}));
document.getElementById('config-form');
Object.defineProperty(document.getElementById('config-form'),'elements',{get:()=>[]});
const config={current_file:'', llm_mode:'local', is_remote:false, failover_is_remote:false,
 tts:{mode:'external', url:'http://saved.example:7860', external_urls:[], external_timeout_seconds:300,
  device:'auto', language:'English', parallel_workers:2, compile_codec:false, max_new_tokens:2048,
  batch_group_by_type:false, sub_batch_enabled:true, reproducible_takes:false, sub_batch_min_size:4,
  sub_batch_ratio:5, sub_batch_max_items:0, pause_between_speakers_ms:500, pause_same_speaker_ms:250,
  design_text_min_chars:10, design_text_max_chars:200},
 prompts:{system_prompt:'', user_prompt:'', review_system_prompt:'Synthetic review', review_user_prompt:'Synthetic user',
  review_labels_only:false, persona_system_prompt:'Synthetic persona', persona_user_prompt:'Synthetic persona user',
  persona_reference_chars:12000, persona_allow_unknown_network_context:false, attribution_preset:'default'},
 prompt_presets:[], capabilities:{tts_modes:modes}};
const gets=[];
context.API.get=async path=>{gets.push(path);if(path==='/api/tts/external-clone-delivery'){return {mode:'unsupported'};}assert.equal(path,'/api/config');return config;};
vm.runInContext(core.slice(loadStart,loadEnd),context);
await context.loadConfig();
// setTtsSavedMode, called by loadConfig, asks for the record on its own.
await new Promise(resolve=>setTimeout(resolve,0));
document.getElementById=lookup;
// Loading a saved external configuration asks the server's record.
assert.deepEqual(gets.slice(0,2),['/api/config','/api/tts/external-clone-delivery']);
assert.equal(context.getTtsExternalCloneDeliveryMode(),'unsupported');
assert.equal(field.disabled,true);
assert.match(note.innerHTML,/The saved server does not accept clone delivery instructions\./);
document.getElementById('tts-mode').value='local';
context.toggleTTSMode();
assert.equal(document.getElementById('tts-url-group').style.display,'none');
assert.equal(field.disabled,true);
assert.match(note.innerHTML,/The saved server does not accept clone delivery instructions\./);
assert.equal(context.getTtsExternalCloneDeliveryMode(),'unsupported');
const saveStart=core.indexOf('async function saveConfigPayload('), saveEnd=core.indexOf('function applyPromptPresetSave(',saveStart);
assert(saveStart>=0 && saveEnd>saveStart);
vm.runInContext(core.slice(saveStart,saveEnd),context);
await context.saveConfigPayload({tts:{mode:'local'}});
assert.equal(context.getTtsExternalCloneDeliveryMode(),'local');
assert.equal(field.disabled,false);
assert.match(note.innerHTML,/Clone voices ignore per-line delivery instructions\./);
'''.replace('__MODES__', json.dumps(modes))
        self.run_external_capabilities_case(script_body)

    def run_clone_delivery_box_case(self, route_value, box_mode):
        """Feed one /api/tts/external-clone-delivery response to the editor box."""
        script_body = ("const route_value=" + json.dumps(route_value) + ";\nconst box_mode="
                       + json.dumps(box_mode) + ";\n" + r"""
let gets=[];
context.API={get(path){gets.push(path);return Promise.resolve(route_value);}};
context.setTtsSavedMode('external');
await context.loadTtsExternalCloneDeliveryState();
assert(gets.every(path=>path==='/api/tts/external-clone-delivery') && gets.length>=1, JSON.stringify(gets));
assert.equal(context.getTtsExternalCloneDeliveryMode(),box_mode);
assert.equal(context.ttsExternalCloneSupportsInstruct(),box_mode==='supported');
const field=body.appendChild(new Element('textarea',{id:'chunk-instruct-0',class:'chunk-instruct'}));
Object.defineProperty(field,'disabled',{get(){return this.hasAttribute('disabled');},set(value){if(value){this.setAttribute('disabled','');}else{this.removeAttribute('disabled');}}});
const note=body.appendChild(new Element('small',{id:'chunk-delivery-note-0',class:'chunk-delivery-note'}));
const row=body.appendChild(new Element('tr',{class:'chunk-row','data-clone-ignores-delivery':'true'}));
row.querySelector=selector=>selector==='.chunk-instruct'?field:selector==='.chunk-delivery-note'?note:null;
context.applyCloneDeliveryCapabilityUi();
assert.equal(field.disabled,box_mode==='unsupported');
const notes={supported:/^$/,unsupported:/The saved server does not accept clone delivery instructions\./,
 partial:/Only some saved servers accept clone delivery instructions\./,
 unchecked:/The saved server has not been checked yet\. Use Check saved server in Setup/};
assert.match(note.innerHTML,notes[box_mode]);
assert.doesNotMatch(note.innerHTML,/This build cannot send/);
""")
        self.run_external_capabilities_case(script_body)

    def test_route_report_box_and_real_clone_call_agree_on_clone_delivery(self):
        import tempfile
        import threading
        import wave
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import gradio_client
        import tts
        import external_tts_client
        from routers import system
        import julie_config_validation
        from tests.refactor_patch_helpers import patch_family
        from tests.test_external_tts_capabilities import (design_parameters, clone_parameters, custom_parameters,
                                                          parameter, schema)
        from tests.test_external_design_preview import RealWorkerClient, WorkerSdk
        def optional(name):
            return parameter(name, "str", default="", use_default=True)
        all_fields = {"speaker": "Riley", "instruct": "Whispering.", "character_style": "Dry."}
        # name, schema, delivery box mode, delivery fields the server receives
        # (None: main's positional v1 call; False: no call reaches the server).
        cases = (
            ("all-fields", schema(clone_entries=clone_parameters(optional_clone=True),
                                  design_endpoint="/voice_design", design_entries=design_parameters()),
             "supported", all_fields),
            ("instruct-only", schema(clone_entries=clone_parameters() + [optional("instruct")]),
             "supported", {"instruct": "Whispering."}),
            ("instruct-text-alias", schema(clone_entries=clone_parameters() + [optional("instruct_text")]),
             "supported", {"instruct_text": "Whispering."}),
            ("speaker-only", schema(clone_entries=clone_parameters() + [optional("speaker")]),
             "unsupported", {"speaker": "Riley"}),
            ("instruct-choices", schema(clone_entries=clone_parameters() + [
                parameter("instruct", "str", default="calm", use_default=True, enum=["calm", "loud"])]),
             "unsupported", {}),
            ("v1", schema(), "unsupported", None),
            ("malformed-clone", {"named_endpoints": {
                "/generate_custom_voice": {"parameters": custom_parameters()},
                "/generate_voice_clone": {"parameters": None}}}, "unsupported", False),
        )
        class CloneEngine:
            _language = "English"
            def __init__(self, client):
                self.client = client
            def _external_endpoint(self, url=None):
                return self.client, threading.Lock()
            def _save_external_prediction(self, prediction, output, cancelled, text):
                with prediction:
                    return Path(prediction[0]).is_file()
        saved = self.make_config_result(url_value="http://fixture.invalid")
        def editor_state():
            app = FastAPI()
            app.include_router(system.router)
            with TestClient(app) as http, patch_family((system, julie_config_validation), 'load_app_config_result', return_value=saved):
                response = http.get('/api/tts/external-clone-delivery')
            self.assertEqual(200, response.status_code)
            return response.json()
        self.addCleanup(external_tts_client._clone_delivery_observations.clear)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "reference.wav"
            reference.write_bytes(b"synthetic reference bytes")
            audio = root / "provider-response.wav"
            with wave.open(str(audio), "wb") as handle:
                handle.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                handle.writeframes(b"\0\0" * 240)
            for name, metadata, box_mode, delivery in cases:
                with self.subTest(name=name):
                    external_tts_client._clone_delivery_observations.clear()
                    # A fresh app, as after a restart or before any check: the
                    # box says the server is unchecked and stays editable.
                    self.assertEqual({"mode": "unchecked"}, editor_state())
                    self.run_clone_delivery_box_case(editor_state(), "unchecked")
                    sdk = WorkerSdk(metadata=metadata, audio_path=audio)
                    def setup_client(url, timeout, sdk=sdk, name=name):
                        self.assertEqual("http://fixture.invalid", url)
                        return RealWorkerClient(sdk, root / ("setup-" + name))
                    app = FastAPI()
                    app.include_router(system.router)
                    with TestClient(app) as http, patch.object(system, 'ExternalTTSClient', setup_client), \
                            patch_family((system, julie_config_validation), 'load_app_config_result', return_value=saved):
                        response = http.post('/api/tts/external-capabilities', json={'server_index': 0})
                    self.assertEqual(200, response.status_code)
                    # A page load reads the record the Setup check wrote.
                    self.assertEqual({"mode": box_mode}, editor_state())
                    self.run_clone_delivery_box_case(editor_state(), box_mode)
                    clone_row = response.json()["capabilities"]["operations"]["clone"]
                    if clone_row.get("features"):
                        self.assertEqual(box_mode == "supported", clone_row["features"]["per_line_instruct"])
                    # A restart forgets the record; the clone request's own
                    # live check writes the same answer back.
                    external_tts_client._clone_delivery_observations.clear()
                    engine = CloneEngine(RealWorkerClient(sdk, root / ("transport-" + name)))
                    config = {"Riley": {"ref_audio": str(reference), "ref_text": "Reference line.",
                                        "character_style": " Dry. "}}
                    sdk.calls.clear()
                    with patch.object(gradio_client, "handle_file", lambda path: {
                            "path": path, "meta": {"_type": "gradio.FileData"}}):
                        success = tts.TTSEngine._external_generate_clone(
                            engine, "Synthetic clone line.", "Riley", config, str(root / (name + ".wav")),
                            instruct_text="  Whispering. ")
                    if delivery is False:
                        self.assertFalse(success)
                        self.assertEqual([], sdk.calls)
                        self.assertEqual({"mode": "unchecked"}, editor_state())
                        continue
                    self.assertEqual({"mode": box_mode}, editor_state())
                    self.assertTrue(success)
                    self.assertEqual(1, len(sdk.calls))
                    args, kwargs = sdk.calls[0]
                    if delivery is None:
                        # Main's v1 request: nine positional fields, nothing else.
                        self.assertEqual({"api_name": "/generate_voice_clone"}, kwargs)
                        self.assertTrue(args[0]["path"].endswith("reference.wav"))
                        self.assertEqual(("Reference line.", "Synthetic clone line.", "English", False, "1.7B",
                                          200, 0, -1), args[1:])
                        continue
                    self.assertEqual((), args)
                    self.assertTrue(kwargs.pop("ref_audio")["path"].endswith("reference.wav"))
                    self.assertEqual({"api_name": "/generate_voice_clone", "ref_text": "Reference line.",
                                      "text": "Synthetic clone line.", "language": "English",
                                      "use_xvector_only": False, "model_size": "1.7B", "max_chunk_chars": 200,
                                      "chunk_gap": 0, "seed": -1, **delivery}, kwargs)

    def test_clone_delivery_box_follows_the_latest_live_check_of_every_pool_server(self):
        import external_tts_client
        from routers import system
        import julie_config_validation
        from tests.refactor_patch_helpers import patch_family
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        self.addCleanup(external_tts_client._clone_delivery_observations.clear)
        external_tts_client._clone_delivery_observations.clear()
        pool = ["http://first.example", "http://second.example"]
        def editor_state(config):
            app = FastAPI()
            app.include_router(system.router)
            with TestClient(app) as http, patch_family((system, julie_config_validation), 'load_app_config_result', return_value=config):
                response = http.get('/api/tts/external-clone-delivery')
            self.assertEqual(200, response.status_code)
            return response.json()["mode"]
        saved_pool = self.make_config_result(pool_value=pool)
        record = external_tts_client._save_clone_delivery_observation
        record(pool[0], ("speaker", "instruct"))
        # One server checked: the other could still drop the text.
        self.assertEqual("unchecked", editor_state(saved_pool))
        record(pool[1], ("speaker",))
        self.assertEqual("partial", editor_state(saved_pool))
        self.run_clone_delivery_box_case({"mode": "partial"}, "partial")
        record(pool[1], ("instruct",))
        self.assertEqual("supported", editor_state(saved_pool))
        # A later live check that no longer finds instruct closes the box.
        record(pool[0], ())
        record(pool[1], ())
        self.assertEqual("unsupported", editor_state(saved_pool))
        record(pool[0], None)
        self.assertEqual("unchecked", editor_state(saved_pool))
        self.assertEqual("local", editor_state(self.make_config_result(mode_value="local", pool_value=pool)))
        self.assertEqual("unchecked", editor_state(self.make_config_result(pool_value=pool,
                                                                          warnings_value=["broken"])))
        for broken in ({"mode": "maybe"}, {}, None):
            self.run_clone_delivery_box_case(broken, "unchecked")

    def test_out_of_order_clone_delivery_answer_is_ignored(self):
        script_body = r"""
const field=body.appendChild(new Element('textarea',{id:'chunk-instruct-0',class:'chunk-instruct'}));
Object.defineProperty(field,'disabled',{get(){return this.hasAttribute('disabled');},set(value){if(value){this.setAttribute('disabled','');}else{this.removeAttribute('disabled');}}});
const note=body.appendChild(new Element('small',{id:'chunk-delivery-note-0',class:'chunk-delivery-note'}));
const row=body.appendChild(new Element('tr',{class:'chunk-row','data-clone-ignores-delivery':'true'}));
row.querySelector=selector=>selector==='.chunk-instruct'?field:selector==='.chunk-delivery-note'?note:null;
for (const [olderMode, newerMode] of [['supported', 'unsupported'], ['unsupported', 'supported']]) {
    const pending = [];
    context.API = {get(){ return new Promise(resolve => pending.push(resolve)); }};
    context.setTtsSavedMode('external');
    const first = context.loadTtsExternalCloneDeliveryState();
    const second = context.loadTtsExternalCloneDeliveryState();
    assert.strictEqual(pending.length, 3);
    pending[2]({mode: newerMode});
    await second;
    assert.equal(context.getTtsExternalCloneDeliveryMode(), newerMode);
    assert.equal(field.disabled, newerMode === 'unsupported');
    pending[1]({mode: olderMode});
    await first;
    assert.equal(context.getTtsExternalCloneDeliveryMode(), newerMode);
    assert.equal(field.disabled, newerMode === 'unsupported');
    if (newerMode === 'unsupported') {
        assert.match(note.innerHTML, /The saved server does not accept clone delivery instructions\./);
    } else {
        assert.equal(note.innerHTML, '');
    }
    pending[0]({mode: olderMode});
}
"""
        self.run_external_capabilities_case(script_body)

    def test_clone_delivery_box_shows_unchecked_when_route_call_fails(self):
        script_body = r"""
const field=body.appendChild(new Element('textarea',{id:'chunk-instruct-0',class:'chunk-instruct'}));
Object.defineProperty(field,'disabled',{get(){return this.hasAttribute('disabled');},set(value){if(value){this.setAttribute('disabled','');}else{this.removeAttribute('disabled');}}});
const note=body.appendChild(new Element('small',{id:'chunk-delivery-note-0',class:'chunk-delivery-note'}));
const row=body.appendChild(new Element('tr',{class:'chunk-row','data-clone-ignores-delivery':'true'}));
row.querySelector=selector=>selector==='.chunk-instruct'?field:selector==='.chunk-delivery-note'?note:null;
for (const startMode of ['supported', 'unsupported']) {
    context.API = {get(){ return Promise.resolve({mode: startMode}); }};
    context.setTtsSavedMode('external');
    await context.loadTtsExternalCloneDeliveryState();
    assert.equal(context.getTtsExternalCloneDeliveryMode(), startMode);
    assert.equal(field.disabled, startMode === 'unsupported');
    if (startMode === 'unsupported') {
        assert.match(note.innerHTML, /The saved server does not accept clone delivery instructions\./);
    } else {
        assert.equal(note.innerHTML, '');
    }
    context.API = {get(){ return Promise.reject(new Error('synthetic outage')); }};
    await context.loadTtsExternalCloneDeliveryState();
    assert.equal(context.getTtsExternalCloneDeliveryMode(), 'unchecked');
    assert.equal(field.disabled, false);
    assert.match(note.innerHTML, /The saved server has not been checked yet\. Use Check saved server in Setup/);
}
"""
        self.run_external_capabilities_case(script_body)

    def load_external_capabilities_endpoint(self, config_results, client_class):
        system_path = Path(STATIC.parent / 'routers' / 'system.py')
        source_text = system_path.read_text(encoding='utf-8')
        tree = ast.parse(source_text)
        selected_nodes = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == 'ExternalCapabilitiesRequest':
                selected_nodes.append(node)
            if isinstance(node, ast.FunctionDef) and node.name in ('get_tts_external_capabilities', 'get_external_capability_settings'):
                node.decorator_list = []
                selected_nodes.append(node)
        self.assertEqual(3, len(selected_nodes))
        from fastapi import HTTPException
        from pydantic import BaseModel, StrictInt
        from external_tts_client import get_external_tts_urls, get_external_tts_settings
        from external_tts_capabilities import make_unknown_capability_report, UNAVAILABLE_ERROR
        load_calls = []
        def fake_load(config_path):
            load_calls.append(config_path)
            result_index = min(len(load_calls) - 1, len(config_results) - 1)
            return config_results[result_index]
        namespace = {
            'BaseModel': BaseModel,
            'StrictInt': StrictInt,
            'HTTPException': HTTPException,
            'load_app_config_result': fake_load,
            'project_manager': SimpleNamespace(config_path='saved-config.json'),
            'ExternalTTSClient': client_class,
            'get_external_tts_urls': get_external_tts_urls,
            'get_external_tts_settings': get_external_tts_settings,
            'make_unknown_capability_report': make_unknown_capability_report,
            'UNAVAILABLE_ERROR': UNAVAILABLE_ERROR,
        }
        module_node = ast.Module(body=selected_nodes, type_ignores=[])
        ast.fix_missing_locations(module_node)
        exec(compile(module_node, str(system_path), 'exec'), namespace)
        return namespace, load_calls

    def test_real_route_admission_is_bounded_and_releases_on_bad_body(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import system
        import julie_config_validation
        from tests.refactor_patch_helpers import patch_family
        from external_tts_capabilities import make_unknown_capability_report, UNAVAILABLE_ERROR
        instances = []
        class Client:
            def __init__(self, url, timeout):
                self.url = url
                instances.append(self)
            def get_capabilities(self):
                return make_unknown_capability_report(self.url, UNAVAILABLE_ERROR)
            def close(self):
                self.closed = True
        app = FastAPI()
        app.include_router(system.router)
        with TestClient(app) as client, patch.object(system, 'ExternalTTSClient', Client), patch_family((system, julie_config_validation), 'load_app_config_result', return_value=self.make_config_result()):
            self.assertTrue(system._external_capability_check_slot.acquire(blocking=False))
            try:
                self.assertEqual(409, client.post('/api/tts/external-capabilities', json={'server_index': 0}).status_code)
                self.assertEqual([], instances)
            finally:
                system._external_capability_check_slot.release()
            self.assertEqual(422, client.post('/api/tts/external-capabilities', json={'server_index': True}).status_code)
            response = client.post('/api/tts/external-capabilities', json={'server_index': 0})
            self.assertEqual(200, response.status_code)
            self.assertEqual('unknown', response.json()['capabilities']['operations']['custom']['status'])
            self.assertTrue(instances[0].closed)
            self.assertTrue(system._external_capability_check_slot.acquire(blocking=False))
            system._external_capability_check_slot.release()

    def test_supported_report_requires_endpoint_adapter_and_parameters(self):
        self.run_external_capabilities_case(r'''
for(const key of ['endpoint','adapter','parameters']){
 const report=make_report();report.operations.custom[key]=key==='parameters'?[]:null;
 assert.equal(context.validateTtsExternalCapabilitiesReport(report),false);
}
''')

    def make_config_result(self, mode_value='external', url_value='http://saved.example:7860', pool_value=None, timeout_value=300, warnings_value=None):
        settings_value = dict(mode=mode_value, url=url_value, external_urls=[] if pool_value is None else pool_value, external_timeout_seconds=timeout_value)
        return SimpleNamespace(warnings=[] if warnings_value is None else warnings_value, data={'tts': settings_value})

    def test_external_capabilities_route_is_registered(self):
        from routers.system import router
        matching_routes = [route for route in router.routes if getattr(route, 'path', None) == '/api/tts/external-capabilities' and 'POST' in getattr(route, 'methods', set())]
        self.assertEqual(1, len(matching_routes))

    def test_external_capabilities_endpoint_success_closes_client(self):
        instances = []
        report_value = {'fingerprint': 'schema-1', 'operations': {'custom': {'status': 'supported', 'endpoint': 'custom-endpoint', 'adapter': 'adapter-a', 'parameters': ['text'], 'missing': []}, 'clone': {'status': 'supported', 'endpoint': 'clone-endpoint', 'adapter': 'adapter-b', 'parameters': ['ref_audio'], 'missing': []}}, 'unsupported_operations': ['design', 'ensemble']}
        class FakeClient:
            def __init__(self, url_value, timeout=None):
                self.url_value = url_value
                self.timeout_value = timeout
                self.close_calls = 0
                instances.append(self)
            def get_capabilities(self):
                return report_value
            def close(self):
                self.close_calls += 1
        namespace, load_calls = self.load_external_capabilities_endpoint([self.make_config_result(pool_value=['http://saved.example:7860', 'http://second.example:7860'])], FakeClient)
        result_value = namespace['get_tts_external_capabilities'](namespace['ExternalCapabilitiesRequest'](server_index=1))
        self.assertEqual(1, result_value['server_index'])
        self.assertEqual('http://second.example:7860', instances[0].url_value)
        self.assertEqual(10, instances[0].timeout_value)
        self.assertEqual(1, instances[0].close_calls)
        self.assertEqual(report_value['fingerprint'], result_value['capabilities']['fingerprint'])
        self.assertEqual(2, len(load_calls))
        function_source = ast.get_source_segment(Path(STATIC.parent / 'routers' / 'system.py').read_text(encoding='utf-8'), [node for node in ast.parse(Path(STATIC.parent / 'routers' / 'system.py').read_text(encoding='utf-8')).body if isinstance(node, ast.FunctionDef) and node.name == 'get_tts_external_capabilities'][0])
        self.assertNotIn('TTSEngine', function_source)

    def test_external_capabilities_transport_and_cleanup_failures_are_unknown(self):
        class TransportClient:
            def __init__(self, url_value, timeout=None):
                self.close_calls = 0
            def get_capabilities(self):
                raise RuntimeError('PRIVATE_TOKEN endpoint failure')
            def close(self):
                self.close_calls += 1
        namespace, _load_calls = self.load_external_capabilities_endpoint([self.make_config_result()], TransportClient)
        result_value = namespace['get_tts_external_capabilities'](namespace['ExternalCapabilitiesRequest']())
        self.assertEqual('unknown', result_value['capabilities']['operations']['custom']['status'])
        self.assertNotIn('PRIVATE_TOKEN', json.dumps(result_value))
        class CleanupClient:
            def __init__(self, url_value, timeout=None):
                pass
            def get_capabilities(self):
                return {'fingerprint': 'schema-1', 'operations': {'custom': {'status': 'supported', 'endpoint': 'endpoint', 'adapter': 'adapter', 'parameters': [], 'missing': []}, 'clone': {'status': 'supported', 'endpoint': 'endpoint', 'adapter': 'adapter', 'parameters': [], 'missing': []}}, 'unsupported_operations': ['design', 'ensemble']}
            def close(self):
                raise RuntimeError('cleanup failed')
        namespace, _load_calls = self.load_external_capabilities_endpoint([self.make_config_result()], CleanupClient)
        with self.assertRaises(Exception) as cleanup_context:
            namespace['get_tts_external_capabilities'](namespace['ExternalCapabilitiesRequest']())
        self.assertEqual(503, cleanup_context.exception.status_code)

    def test_external_capabilities_changed_settings_and_refusals(self):
        class RecordingClient:
            instances = []
            def __init__(self, url_value, timeout=None):
                RecordingClient.instances.append(url_value)
            def get_capabilities(self):
                return {'fingerprint': 'schema-1', 'operations': {'custom': {'status': 'supported', 'endpoint': 'endpoint', 'adapter': 'adapter', 'parameters': [], 'missing': []}, 'clone': {'status': 'supported', 'endpoint': 'endpoint', 'adapter': 'adapter', 'parameters': [], 'missing': []}}, 'unsupported_operations': ['design', 'ensemble']}
            def close(self):
                pass
        RecordingClient.instances = []
        namespace, _load_calls = self.load_external_capabilities_endpoint([self.make_config_result(), self.make_config_result(url_value='http://changed.example:7860')], RecordingClient)
        with self.assertRaises(Exception) as caught_context:
            namespace['get_tts_external_capabilities'](namespace['ExternalCapabilitiesRequest']())
        self.assertEqual(409, caught_context.exception.status_code)
        for config_result, request_value in [
            (self.make_config_result(warnings_value=['damaged']), namespace['ExternalCapabilitiesRequest']()),
            (self.make_config_result(mode_value='local'), namespace['ExternalCapabilitiesRequest']()),
            (self.make_config_result(pool_value=['http://saved.example:7860', 42]), namespace['ExternalCapabilitiesRequest']()),
            (self.make_config_result(), namespace['ExternalCapabilitiesRequest'](server_index=4)),
        ]:
            RecordingClient.instances = []
            refused_namespace, _refused_loads = self.load_external_capabilities_endpoint([config_result], RecordingClient)
            with self.assertRaises(Exception) as refused_context:
                refused_namespace['get_tts_external_capabilities'](request_value)
            self.assertEqual(400, refused_context.exception.status_code)
            self.assertEqual([], RecordingClient.instances)

    def test_refresh_helper_fetches_delivery_state_only_in_external_mode(self):
        """#3392: refreshTtsExternalCloneDeliveryState gates fetches on saved external mode."""
        script_body = r"""
let deliveryMode='unsupported';
const gets=[];
context.API={get:async path=>{gets.push(path);return {mode:deliveryMode};}};
context.setTtsSavedMode('local');
gets.length=0;
await context.refreshTtsExternalCloneDeliveryState();
assert.deepEqual(gets,[]);
assert.equal(context.getTtsExternalCloneDeliveryMode(),'local');
context.setTtsSavedMode('external');
await new Promise(resolve=>setTimeout(resolve,0));
assert.deepEqual(gets,['/api/tts/external-clone-delivery']);
assert.equal(context.getTtsExternalCloneDeliveryMode(),'unsupported');
gets.length=0;
deliveryMode='supported';
await context.refreshTtsExternalCloneDeliveryState();
assert.deepEqual(gets,['/api/tts/external-clone-delivery']);
assert.equal(context.getTtsExternalCloneDeliveryMode(),'supported');
"""
        self.run_external_capabilities_case(script_body)
