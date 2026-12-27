"""Setup explains a saved No on a local address instead of overriding it (#2119).

`on_this_gpu: false` on a loopback URL is honoured by admission on purpose: a
CPU-only server or an SSH tunnel to another machine sits on loopback too, and a
URL cannot tell those apart from LM Studio on this card (#1193, PR #1235,
tests.test_llm_gpu_placement_2134). The guard against a mistaken No is
therefore guidance, not a lock change: GET /api/config reports, per profile,
whether the explicit No is what lets LLM work overlap audio, and Setup shows a
notice for the saved profile until it is edited.

These tests pin both halves: the admission outcomes stay exactly as they were,
and the notice predicate fires for precisely the configurations where the No
changes admission relative to Auto - no more (remote, manual, Yes, Auto), no
fewer (every local spelling the Auto fallback accepts).
"""
import asyncio
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import core
import routers.system as system_module
import julie_config_secrets
import julie_config_validation
import julie_gpu_stats
from tests.refactor_patch_helpers import patch_family
from config_settings import AppConfig
from tests.frontend_source import build_frontend_js_dir

SOURCE = (build_frontend_js_dir() / 'app-core.js')
INDEX = Path(__file__).resolve().parent.parent / 'static' / 'index.html'

LOOPBACK = 'http://127.0.0.1:1234/v1'
HOSTED = 'https://api.example.invalid/v1'
LOCAL_SPELLINGS = (LOOPBACK, 'http://localhost:1234/v1', 'http://LOCALHOST.:1234/v1',
                   'http://[::1]:1234/v1', 'http://[::ffff:127.0.0.1]:1234/v1', '')
NON_LOCAL = (HOSTED, 'http://192.168.1.50:1234/v1')
# Auto's own rule treats an unparseable address as local; the grid checks the
# notice follows it rather than asserting a separate opinion.
ODD = ('not a url',)


def _profile(base_url, on_this_gpu=None, transport=None):
    profile = {'base_url': base_url, 'api_key': 'local', 'model_name': 'fixture-model'}
    if on_this_gpu is not None:
        profile['on_this_gpu'] = on_this_gpu
    if transport is not None:
        profile['transport'] = transport
    return profile


def _config(mode, profile):
    return {'llm_mode': mode, 'llm_' + mode: profile}


def _admits_review_during_audio(config):
    """The real admission entry point, with only config and task state faked."""
    state = {'review': {'running': False, 'logs': []}, 'audio': {'running': True, 'logs': []}}
    with ExitStack() as stack:
        stack.enter_context(patch.object(core, 'load_app_config', return_value=config))
        stack.enter_context(patch.dict(core.process_state, state))
        stack.enter_context(patch.object(core, '_task_claims', {}))
        try:
            core.check_global_gpu_lock('review')
        except core.HTTPException:
            return False
    return True


class NoticePredicateTests(unittest.TestCase):
    def test_notice_fires_exactly_when_the_explicit_no_removes_the_lock(self):
        # Auto is the endpoint-locality answer; the notice must mean "your No
        # is the only reason this is off the GPU" and nothing else (Rule 15).
        fired = held = 0
        for mode in ('local', 'remote'):
            for url in LOCAL_SPELLINGS + NON_LOCAL + ODD:
                for flag in (None, True, False):
                    for transport in (None, 'http', 'manual'):
                        profile = _profile(url, flag, transport)
                        auto = _profile(url, None, transport)
                        expected = (core.is_llm_on_this_gpu(_config(mode, profile)) is False
                                    and core.is_llm_on_this_gpu(_config(mode, auto)) is True)
                        with self.subTest(mode=mode, url=url, flag=flag, transport=transport):
                            self.assertIs(expected, core.is_local_llm_marked_off_gpu(profile))
                        fired += expected
                        held += not expected
        # The grid must discriminate: a predicate stuck at either answer fails.
        self.assertGreater(fired, 0)
        self.assertGreater(held, fired)

    def test_every_local_spelling_fires_and_remote_controls_do_not(self):
        for url in LOCAL_SPELLINGS:
            with self.subTest(url=url):
                self.assertTrue(core.is_local_llm_marked_off_gpu(_profile(url, False)))
        for url in NON_LOCAL:
            with self.subTest(url=url):
                self.assertFalse(core.is_local_llm_marked_off_gpu(_profile(url, False)))

    def test_manual_yes_auto_and_malformed_profiles_do_not_fire(self):
        self.assertFalse(core.is_local_llm_marked_off_gpu(_profile(LOOPBACK, False, 'manual')))
        self.assertFalse(core.is_local_llm_marked_off_gpu(_profile(LOOPBACK, True)))
        self.assertFalse(core.is_local_llm_marked_off_gpu(_profile(LOOPBACK)))
        for broken in (None, [], 'profile', {'base_url': 5, 'on_this_gpu': False}):
            with self.subTest(profile=broken):
                self.assertFalse(core.is_local_llm_marked_off_gpu(broken))


class AdmissionUnchangedTests(unittest.TestCase):
    """The notice is guidance only: every legitimate mix keeps its outcome."""

    def test_risky_mix_is_still_admitted_and_is_the_one_flagged(self):
        profile = _profile(LOOPBACK, False)
        self.assertTrue(_admits_review_during_audio(_config('local', profile)))
        self.assertTrue(core.is_local_llm_marked_off_gpu(profile))

    def test_controls_keep_their_admission_and_carry_no_notice(self):
        cases = {
            'loopback auto': (_profile(LOOPBACK), False),
            'loopback yes': (_profile(LOOPBACK, True), False),
            'hosted no (remote endpoint)': (_profile(HOSTED, False), True),
            'hosted auto': (_profile(HOSTED), True),
            'manual transport on loopback': (_profile(LOOPBACK, None, 'manual'), True),
        }
        for label, (profile, admitted) in cases.items():
            for mode in ('local', 'remote'):
                with self.subTest(label=label, mode=mode):
                    self.assertIs(admitted, _admits_review_during_audio(_config(mode, profile)))
                    self.assertFalse(core.is_local_llm_marked_off_gpu(profile))

    def test_tunnel_and_cpu_server_saves_stay_valid_and_admitted(self):
        # A forwarded remote server and a CPU-only server look the same on the
        # wire: loopback + No. Saving keeps the No; admission keeps honouring it.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'config.json')
            document = {'llm_mode': 'remote',
                        'llm': _profile('http://localhost:4301/v1', False),
                        'llm_local': _profile(LOOPBACK),
                        'llm_remote': _profile('http://localhost:4301/v1', False),
                        'tts': {'mode': 'local'}}
            with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), 'CONFIG_PATH', path), \
                 patch.object(system_module.project_manager, 'invalidate_config_cache', create=True), \
                 patch.object(system_module.project_manager, 'engine', None):
                result = asyncio.run(system_module.save_config(AppConfig.model_validate(document)))
            self.assertEqual({'status': 'saved'}, result)
            with open(path, encoding='utf-8') as handle:
                saved = json.load(handle)
            self.assertIs(False, saved['llm_remote']['on_this_gpu'])
            self.assertTrue(_admits_review_during_audio(saved))


class ConfigRouteTests(unittest.TestCase):
    def _get(self, document):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'config.json')
            with open(path, 'w', encoding='utf-8') as handle:
                json.dump(document, handle)
            with patch_family((system_module, julie_config_secrets, julie_config_validation, julie_gpu_stats), 'CONFIG_PATH', path):
                return asyncio.run(system_module.get_config())

    def test_get_config_reports_each_profile(self):
        config = self._get({'llm_mode': 'remote',
                            'llm': _profile(HOSTED, False),
                            'llm_local': _profile(LOOPBACK, False),
                            'llm_remote': _profile(HOSTED, False)})
        self.assertEqual({'local': True, 'remote': False},
                         config['llm_local_address_marked_off_gpu'])

    def test_notice_uses_hydrated_active_profile_in_both_modes(self):
        for mode in ('local', 'remote'):
            for named in (None, {'base_url': '', 'model_name': '', 'api_key': 'local'},
                          _profile(HOSTED, False)):
                with self.subTest(mode=mode, named=named):
                    document = {'llm_mode': mode, 'llm': _profile(LOOPBACK, False)}
                    if named is not None:
                        document['llm_' + mode] = named
                    config = self._get(document)
                    expected_url = HOSTED if named and named['base_url'] else LOOPBACK
                    self.assertEqual(expected_url, config['llm_' + mode]['base_url'])
                    self.assertIs(False, config['llm_' + mode]['on_this_gpu'])
                    self.assertIs(expected_url == LOOPBACK, config['llm_local_address_marked_off_gpu'][mode])

    def test_get_config_controls_and_legacy_mirror(self):
        auto = self._get({'llm_mode': 'local', 'llm_local': _profile(LOOPBACK),
                          'llm_remote': _profile('http://localhost:4301/v1', True)})
        self.assertEqual({'local': False, 'remote': False},
                         auto['llm_local_address_marked_off_gpu'])
        # An older file with only the `llm` mirror: GET seeds llm_local from it,
        # and the notice must describe the profile the page shows.
        legacy = self._get({'llm_mode': 'local', 'llm': _profile(LOOPBACK, False)})
        self.assertEqual({'local': True, 'remote': False},
                         legacy['llm_local_address_marked_off_gpu'])
        manual = self._get({'llm_mode': 'local',
                            'llm_local': _profile(LOOPBACK, False, 'manual')})
        self.assertEqual({'local': False, 'remote': False},
                         manual['llm_local_address_marked_off_gpu'])


NOTICE_JS = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert'),s=fs.readFileSync(process.argv[1],'utf8');
const listeners={};const fields={};
const el=id=>fields[id]||(fields[id]={id,hidden:true,value:'',
 matches(selector){return selector.split(',').map(part=>part.trim()).includes('#'+id);},
 addEventListener(type,fn){(listeners[id+':'+type]||(listeners[id+':'+type]=[])).push(fn);}});
const c={window:{},document:{querySelector:selector=>{assert(selector.startsWith('#'));return el(selector.slice(1));}}};vm.createContext(c);
const start=s.indexOf('// #2119: the server decides'),last="document.querySelector('#config-form').addEventListener('change', onLlmGpuPlacementEdit);";
const stop=s.indexOf(last,start);assert(start>=0&&stop>start,'notice must be installed before config loading starts');
vm.runInContext(s.slice(start,stop+last.length),c);
const notice=el('llm-gpu-placement-notice'),placement=c.window.llmGpuPlacement,mode=el('llm-mode');mode.value='local';
const fire=(id,type='input')=>{for(const fn of listeners['config-form:'+type]||[]){fn({target:el(id)});}};
const url = 'http://localhost:1234/v1';
const baseline = () => ({mode:'local', ...placement.edits});
const load = config => placement.applySaved(config, baseline());
const profile = {base_url:url, transport:'http', on_this_gpu:false};
const answer=(local,remote=false)=>({llm_mode:'local', llm_local:profile, llm_remote:profile,
 llm_local_address_marked_off_gpu:{local,remote}});
el('llm-url').value=url;el('llm-on-this-gpu').value='false';el('llm-transport').value='http';
for(const type of ['input','change']){assert.strictEqual((listeners['config-form:'+type]||[]).length,1,type+' must be watched');}
// Loaded config: local profile flagged, remote not.
load(answer(true));
assert.strictEqual(notice.hidden,false,'saved risky local profile shows the notice');
mode.value='remote';fire('llm-mode','change');assert.strictEqual(notice.hidden,true,'remote profile has no notice');
mode.value='local';fire('llm-mode','change');assert.strictEqual(notice.hidden,false,'switching back shows it again');
// Unrelated fields do not count as edits.
fire('llm-model');fire('llm-reasoning-effort','change');assert.strictEqual(notice.hidden,false,'unrelated edit keeps the notice');
// An edit to any watched field hides it: the page never re-derives locality.
for(const id of ['llm-url','llm-on-this-gpu','llm-transport']){
 load(answer(true));assert.strictEqual(notice.hidden,false);
 fire(id,id==='llm-url'?'input':'change');assert.strictEqual(notice.hidden,true,id+' edit hides the saved-state notice');
}
// Edits count per profile: an edit while Remote is shown leaves Local's notice.
load(answer(true));mode.value='remote';fire('llm-mode','change');
fire('llm-url');mode.value='local';fire('llm-mode','change');assert.strictEqual(notice.hidden,false,'remote edit does not hide local notice');
// Save start captures the count; an edit while saving is not described as saved.
const submitted = baseline();fire('llm-on-this-gpu','change');
placement.applySaved(null,submitted);placement.applySaved(answer(true));
assert.strictEqual(notice.hidden,true,'later unsaved edit is not described as saved');
// A clean save: the refreshed answer applies to the submitted form, and a
// retry of the same refresh keeps that baseline.
placement.applySaved(null,baseline());placement.applySaved(answer(true));assert.strictEqual(notice.hidden,false,'saved No on a local address shows after Save');
placement.applySaved(answer(true));assert.strictEqual(notice.hidden,false,'refresh retry keeps the save baseline');
for(const whitespace of ['\u0085','\u001c','\u001d','\u001e','\u001f','\u00a0','\u3000']){
 el('llm-url').value=whitespace+url+whitespace;
 placement.applySaved(answer(true));
 assert.strictEqual(notice.hidden,false,'matches the server after stripping U+'+whitespace.charCodeAt(0).toString(16));
}
el('llm-url').value=url+'\ufeff';placement.applySaved(answer(true));
assert.strictEqual(notice.hidden,true,'server strip preserves U+FEFF');
el('llm-url').value=url;
fire('llm-url');placement.applySaved(answer(true));assert.strictEqual(notice.hidden,true,'retry after an edit stays hidden');
// Corrected to Auto/Yes and saved: server says no.
placement.applySaved(null,baseline());placement.applySaved(answer(false));assert.strictEqual(notice.hidden,true);
// An older server without the field, or a malformed one, shows nothing.
for(const flag of [undefined,null,{local:'true'}]){
 const payload={...answer(true),llm_local_address_marked_off_gpu:flag};
 load(payload);assert.strictEqual(notice.hidden,true,JSON.stringify(payload));
}
'''


class SetupNoticeJsTests(unittest.TestCase):
    def test_notice_follows_saved_answer_and_hides_on_edit(self):
        result = subprocess.run(['node', '-e', NOTICE_JS, str(SOURCE)],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_config_can_finish_loading_before_the_settings_script(self):
        html = INDEX.read_text(encoding='utf-8')
        self.assertLess(html.index('/js/app-core.js'), html.index('/js/app-workbench.js'))
        self.assertLess(html.index('/js/app-workbench.js'), html.index('/js/app-settings.js'))
        # The production loader and the notice run together with app-settings absent.
        from tests.test_review_labels_only_toggle import LOAD_HARNESS
        fixture, entry, _ = LOAD_HARNESS.partition('(async()=>{')
        self.assertTrue(entry)
        script = fixture + r"""
context.document.querySelector = selector => element(selector.slice(1));
element('config-form').addEventListener = () => {};
context.configSavePending = false;
vm.runInContext(source.slice(source.indexOf('function populateLlmInputs('), source.indexOf('function getOnThisGpuInput(')), context);
const noticeStart = source.indexOf('// #2119:');
vm.runInContext(source.slice(noticeStart, source.indexOf('let promptPresets =', noticeStart)), context);
(async () => {
    for (const mode of ['local','remote']) {
        config = fixture(false);
        config.llm_mode = mode;
        config['llm_' + mode] = {...config.llm, on_this_gpu:false};
        config.llm_local_address_marked_off_gpu = {local: mode === 'local', remote: mode === 'remote'};
        await context.loadConfig();
        assert.strictEqual(element('llm-gpu-placement-notice').hidden, false, mode);
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        result = subprocess.run(['node', '-e', script, str(SOURCE)], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_preset_save_and_read_only_retry_follow_the_acknowledged_profile(self):
        from tests.test_prompt_preset_transactions_js import PromptPresetTransactionTests
        PromptPresetTransactionTests().run_case(r'''
context.document.querySelector = selector => element(selector.slice(1));
const listeners = {};
element('config-form').addEventListener = (event, fn) => { listeners[event] = fn; };
const start = source.indexOf('// #2119:');
run(source.slice(start, source.indexOf('let promptPresets =', start)));
let finished = false;
process.on('beforeExit', () => assert(finished));
const shown = () => !element('llm-gpu-placement-notice').hidden;
function edit(value) {
    const select = element('llm-on-this-gpu');
    select.value = value;
    select.matches = selector => selector.includes('#llm-on-this-gpu');
    listeners.change({target: select});
}
for (const active of ['local','remote']) {
    seed();
    context.currentLlmMode = active;
    element('llm-mode').value = active;
    element('llm-url').value = 'http://localhost:1234/v1';
    element('llm-transport').value = 'http';
    const slot = 'llm_' + active;
    const response = {llm_mode:active, [slot]:{base_url:element('llm-url').value, on_this_gpu:false},
        llm_local_address_marked_off_gpu:{}};
    let releaseRead;
    context.API.get = () => new Promise(resolve => { releaseRead = () => resolve(response); });
    const stale = context.refreshSavedConfigFeedback();
    context.API.get = async () => ({...response, llm_local_address_marked_off_gpu:{[active]:true}});
    edit('false');
    mode = 'success';
    await context.window.savePromptPreset();
    assert.strictEqual(persisted['llm_'+active].on_this_gpu, false);
    assert.strictEqual(shown(), true, 'acknowledged preset save refreshes placement');
    releaseRead(); await stale;
    assert.strictEqual(shown(), true, 'earlier status GET cannot replace the latest save');
    edit(''); mode = 'fail';
    await context.window.savePromptPreset();
    const writes = posts.length;
    await context.refreshSavedConfigFeedback();
    assert.strictEqual(posts.length, writes);
    assert.strictEqual(shown(), false, 'a rejected Auto edit stays unsaved on retry');
    mode = 'success';
    await context.window.savePromptPreset();
    assert.strictEqual(persisted[slot].on_this_gpu, null);
    // Another tab already saved No before the status GET answered.
    assert.strictEqual(element('llm-on-this-gpu').value, '');
    assert.strictEqual(shown(), false, 'a concurrent No cannot describe the accepted Auto');
    await context.refreshSavedConfigFeedback();
    assert.strictEqual(shown(), false, 'read-only retry keeps the accepted Auto');

    edit('false');
    await context.window.savePromptPreset();
    assert.strictEqual(shown(), true);
    for (const changed of [
        {[slot]:{...response[slot], base_url:'http://localhost:5678/v1'}},
        {llm_mode:active === 'local' ? 'remote' : 'local'},
        {[slot]:{...response[slot], transport:'manual'}},
        {[slot]:null},
    ]) {
        context.API.get = async () => ({...response, ...changed, llm_local_address_marked_off_gpu:{[active]:true}});
        await context.refreshSavedConfigFeedback();
        assert.strictEqual(shown(), false, 'status from a different placement stays hidden');
    }
    context.API.get = async () => ({...response, llm_local_address_marked_off_gpu:{[active]:true}});
    element('llm-url').value = 'http://localhost:1234/';
    await context.window.savePromptPreset();
    assert.strictEqual(shown(), true, 'the saved endpoint includes the normalized /v1 suffix');
}
finished = true;
''')

    def test_notice_markup_is_outside_the_collapsed_options(self):
        html = INDEX.read_text(encoding='utf-8')
        notice = html.index('id="llm-gpu-placement-notice"')
        details_end = html.index('</details>', html.index('id="llm-on-this-gpu"'))
        self.assertGreater(notice, details_end, 'a collapsed <details> would hide the notice')
        tag = html[html.rindex('<div', 0, notice):html.index('>', notice)]
        self.assertIn('hidden', tag)
        self.assertIn('role="status"', tag)
        self.assertIn('data-i18n="setup.llm.gpu-placement-notice"', html[notice:notice + 600])


if __name__ == '__main__':
    unittest.main()
