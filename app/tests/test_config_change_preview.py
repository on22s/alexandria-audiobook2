"""Read-only preview uses Save's normalization and hides sensitive contents."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st
from tests import hypothesis_profile  # noqa: F401
from routers import system
import julie_config_secrets
import julie_config_validation
import julie_gpu_stats
from tests.refactor_patch_helpers import patch_family
from config_settings import AppConfig, GenerationConfig, TTSConfig


class ConfigChangePreviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.path = self.root/'config.json'
        self.manager = Mock()
        self.profile = {'base_url': 'http://127.0.0.1:1234/v1', 'api_key': 'SYNTHETIC_API_KEY', 'model_name': 'Synthetic model'}
        self.payload = {'llm': self.profile.copy(), 'llm_local': self.profile.copy(), 'llm_mode': 'local', 'tts': {'mode': 'local'}}
        config_ctx = patch_family((system, julie_config_secrets, julie_config_validation, julie_gpu_stats),
                                  'CONFIG_PATH', str(self.path))
        config_ctx.__enter__(); self.addCleanup(config_ctx.__exit__, None, None, None)
        pm = patch.object(system, 'project_manager', self.manager)
        pm.start(); self.addCleanup(pm.stop)
        api = FastAPI(); api.include_router(system.router)
        self.client = TestClient(api); self.addCleanup(self.client.close)

    def preview(self, payload=None):
        return self.client.post('/api/config/preview', json=self.payload if payload is None else payload)

    def _save_with_both_profiles(self):
        remote = {**self.profile, 'base_url': 'http://127.0.0.1:9999/v1', 'model_name': 'Remote',
                  'api_key': 'REMOTE_KEY', 'provider_headers': {'Authorization': 'REMOTE_HEADER'},
                  'provider_extra_body': {'options': [False, 3]}, 'max_output_tokens': 1234}
        initial = {**self.payload, 'llm': remote, 'llm_mode': 'remote', 'llm_remote': remote,
                   'llm_remote_ssh': 'fixture-host', 'llm_failover': True}
        result = self.client.post('/api/config', json=initial)
        self.assertEqual(200, result.status_code, result.text)
        return json.loads(self.path.read_text())

    def test_partial_save_keeps_each_omitted_llm_setting_and_the_active_mirror(self):
        original = self._save_with_both_profiles()
        for field in ('llm_mode', 'llm_local', 'llm_remote', 'llm_remote_ssh', 'llm_failover'):
            with self.subTest(field=field):
                self.path.write_text(json.dumps(original))
                body = {key: value for key, value in original.items() if key != field}
                result = self.client.post('/api/config', json=body)
                self.assertEqual(200, result.status_code, result.text)
                saved = json.loads(self.path.read_text())
                self.assertEqual(original[field], saved[field])
                self.assertEqual(original['llm_remote'], saved['llm'])

    def test_partial_preview_and_save_keep_profiles_and_redact_their_secrets(self):
        original = self._save_with_both_profiles()
        before = self.path.read_bytes()
        body = {'llm': self.profile, 'tts': {'parallel_workers': 3}}
        preview = self.preview(body)
        self.assertEqual(200, preview.status_code, preview.text)
        self.assertEqual('remote', preview.json()['active_after'])
        self.assertEqual(['tts.parallel_workers'], [r['path'] for r in preview.json()['changes']])
        self.assertEqual(before, self.path.read_bytes())
        result = self.client.post('/api/config', json=body)
        self.assertEqual(200, result.status_code, result.text)
        saved = json.loads(self.path.read_text())
        self.assertEqual({**original, 'tts': {**original['tts'], 'parallel_workers': 3}}, saved)
        self.assertEqual([], self.preview(body).json()['changes'])
        public = self.client.get('/api/config')
        self.assertEqual(200, public.status_code, public.text)
        for response in (preview, result, public):
            for secret in ('REMOTE_KEY', 'REMOTE_HEADER', self.profile['api_key']):
                self.assertNotIn(secret, response.text)

    @given(sent=st.sets(st.sampled_from(('llm_mode', 'llm_local', 'llm_remote', 'llm_remote_ssh', 'llm_failover'))))
    @example(sent=set())
    @example(sent={'llm_mode', 'llm_failover', 'llm_remote_ssh'})
    def test_partial_llm_edits_only_replace_the_requested_settings(self, sent):
        original = self._save_with_both_profiles()
        edits = {'llm_mode': 'local', 'llm_remote_ssh': None, 'llm_failover': False,
                 'llm_local': {**original['llm_local'], 'model_name': 'New local'},
                 'llm_remote': {**original['llm_remote'], 'model_name': 'New remote', 'api_key': 'NEW_KEY'}}
        body = {'llm': self.profile, 'tts': {}, **{key: edits[key] for key in sent}}
        result = self.client.post('/api/config', json=body)
        self.assertEqual(200, result.status_code, result.text)
        saved = json.loads(self.path.read_text())
        for key in edits:
            self.assertEqual(edits[key] if key in sent else original[key], saved[key], key)
        self.assertEqual(saved['llm_' + saved['llm_mode']], saved['llm'])

    def test_explicit_null_clears_only_an_inactive_profile(self):
        for mode in ('local', 'remote'):
            with self.subTest(mode=mode):
                original = self._save_with_both_profiles()
                active = 'llm_' + mode
                other = 'llm_remote' if mode == 'local' else 'llm_local'
                body = {'llm': self.profile, 'llm_mode': mode, 'tts': {}, active: original[active], other: None}
                self.assertIn(other + '.api_key', [row['path'] for row in self.preview(body).json()['changes']])
                result = self.client.post('/api/config', json=body)
                self.assertEqual(200, result.status_code, result.text)
                self.assertIsNone(json.loads(self.path.read_text())[other])
                before = self.path.read_bytes()
                self.assertEqual(400, self.client.post('/api/config', json={**body, active: None}).status_code)
                self.assertEqual(before, self.path.read_bytes())

    def test_omitted_local_profile_never_copies_the_remote_mirror(self):
        remote_only = {**self._save_with_both_profiles(), 'llm_local': None}
        self.path.write_text(json.dumps(remote_only))
        body = {'llm': self.profile, 'tts': {}, 'llm_remote': remote_only['llm_remote'], 'llm_mode': 'remote'}
        self.assertEqual([], self.preview(body).json()['changes'])
        result = self.client.post('/api/config', json=body)
        self.assertEqual(200, result.status_code, result.text)
        self.assertIsNone(json.loads(self.path.read_text())['llm_local'])

    def test_inactive_remote_key_survives_an_omission_but_cannot_follow_a_new_endpoint(self):
        original = self._save_with_both_profiles()
        result = self.client.post('/api/config', json=self.payload)
        self.assertEqual(200, result.status_code, result.text)
        saved = json.loads(self.path.read_text())
        self.assertEqual('local', saved['llm_mode'])
        self.assertEqual(original['llm_remote'], saved['llm_remote'])
        before = self.path.read_bytes()
        remote = self.client.get('/api/config').json()['llm_remote']
        self.assertEqual('[REDACTED]', remote['api_key'])
        remote['base_url'] = 'http://127.0.0.1:7777/v1'
        body = {'llm': self.profile, 'tts': {}, 'llm_remote': remote}
        self.assertEqual(400, self.preview(body).status_code)
        self.assertEqual(400, self.client.post('/api/config', json=body).status_code)
        self.assertEqual(before, self.path.read_bytes())
        remote['api_key'] = 'NEW_KEY'
        result = self.client.post('/api/config', json=body)
        self.assertEqual(200, result.status_code, result.text)
        updated = json.loads(self.path.read_text())['llm_remote']
        self.assertEqual('NEW_KEY', updated['api_key'])
        self.assertEqual({}, updated['provider_headers'])

    def test_partial_save_keeps_a_sparse_inactive_profile_without_guessing_an_endpoint(self):
        sparse = {'api_key': 'INACTIVE_KEY', 'provider_headers': {'X-Test': 'INACTIVE_HEADER'}}
        self.path.write_text(json.dumps({**self.payload, 'llm_remote': sparse}))
        result = self.client.post('/api/config', json=self.payload)
        self.assertEqual(200, result.status_code, result.text)
        remote = json.loads(self.path.read_text())['llm_remote']
        self.assertIsNotNone(remote)
        self.assertEqual(sparse, {key: remote[key] for key in sparse})
        self.assertFalse(remote.get('base_url'))

    @given(dormant=st.sampled_from(('local', 'remote')), turn_off=st.booleans(),
           suffix=st.sampled_from(('/v1', '', '/retired/')))
    @example(dormant='local', turn_off=False, suffix='/v1')
    @example(dormant='remote', turn_off=True, suffix='')
    def test_omitted_dormant_profile_keeps_retired_url_until_edit_or_activation(self, dormant, turn_off, suffix):
        # Each example needs a fresh worker count for the preview diff.
        self.path.unlink(missing_ok=True)
        original = self._save_with_both_profiles()
        section = 'llm_' + dormant
        original['llm_mode'] = 'remote' if dormant == 'local' else 'local'
        original['llm'] = original['llm_' + original['llm_mode']]
        original['llm_failover'] = turn_off
        original[section]['base_url'] = 'https://retired-provider.invalid' + suffix
        self.path.write_text(json.dumps(original))
        before = self.path.read_bytes()
        body = {'llm': self.profile, 'tts': {'parallel_workers': 4}}
        if turn_off:
            self.assertEqual(400, self.preview(body).status_code)
            self.assertEqual(400, self.client.post('/api/config', json=body).status_code)
            self.assertEqual(before, self.path.read_bytes())
            body['llm_failover'] = False
        preview = self.preview(body)
        self.assertEqual(200, preview.status_code, preview.text)
        expected = ['tts.parallel_workers'] + (['llm_failover'] if turn_off else [])
        self.assertEqual(expected, [row['path'] for row in preview.json()['changes']])
        self.assertEqual(before, self.path.read_bytes())
        result = self.client.post('/api/config', json=body)
        self.assertEqual(200, result.status_code, result.text)
        saved = json.loads(self.path.read_text())
        self.assertEqual(original[section], saved[section])
        self.assertEqual(original['llm'], saved['llm'])
        self.assertFalse(saved['llm_failover'])
        self.assertEqual(4, saved['tts']['parallel_workers'])
        self.assertEqual([], self.preview(body).json()['changes'])
        before = self.path.read_bytes()
        for edit in ({'llm_mode': dormant}, {'llm_failover': True}, {section: saved[section]}):
            proposed = {**body, **edit}
            self.assertEqual(400, self.preview(proposed).status_code, edit)
            self.assertEqual(400, self.client.post('/api/config', json=proposed).status_code, edit)
            self.assertEqual(before, self.path.read_bytes())

    def test_actual_preview_matches_normalized_save_and_changes_no_file_or_engine(self):
        self.path.write_text(json.dumps(self.payload)); before = self.path.read_bytes()
        changed = copy.deepcopy(self.payload)
        changed['tts'].update(parallel_workers=3, batch_seed=0, compile_codec=True)
        changed['generation'] = {'temperature': 0, 'top_k': 0}
        response = self.preview(changed); self.assertEqual(200, response.status_code, response.text)
        data = response.json(); rows = {row['path']: row for row in data['changes']}
        self.assertEqual(('2', '3'), (rows['tts.parallel_workers']['before'], rows['tts.parallel_workers']['after']))
        self.assertEqual('0', rows['tts.batch_seed']['after']); self.assertEqual('On', rows['tts.compile_codec']['after'])
        self.assertEqual('0', rows['generation.temperature']['after'])
        self.assertGreater(len(data['defaults']), 10)
        self.assertEqual(before, self.path.read_bytes()); self.assertFalse(list(self.root.glob('*.damaged-*')))
        self.manager.reset_engine.assert_not_called()
        result = self.client.post('/api/config', json=changed); self.assertEqual(200, result.status_code, result.text)
        saved = json.loads(self.path.read_text())
        self.assertEqual(3, saved['tts']['parallel_workers']); self.assertEqual(0, saved['generation']['temperature'])
        self.manager.reset_engine.assert_called_once()
        self.assertEqual([], self.preview(changed).json()['changes'])

    def test_setup_round_trip_preserves_active_prompts_and_completed_review(self):
        import subprocess
        from types import SimpleNamespace
        from cliff_review_checkpoint import get_completed_review_fingerprint
        from generate_script import LLMGenParams
        from tests.test_review_preset_upgrade_js import HARNESS, SOURCE, make_defaults

        texts = {
            'system_prompt': 'System\r\ntext', 'user_prompt': 'Roster {roster}\r\nEntries {batch}',
            'review_system_prompt': 'Review\r\ntext', 'review_user_prompt': '{context}\r\n{batch}',
            'persona_system_prompt': 'Persona\r\ntext', 'persona_user_prompt': '{speaker}\r\n{sample_lines}',
            'voice_design_system_prompt': 'Design\r\ntext', 'persona_advanced_prompt': 'Voice\r\n{character_ref}',
        }
        prompts = {**texts, 'attribution_preset': 'mine'}
        self.payload['prompts'] = prompts
        self.payload['prompt_presets'] = [dict(name='mine', variant='default',
                                               system_prompt=texts['system_prompt'], user_prompt=texts['user_prompt'])]
        for family in ('review', 'persona', 'voice_design'):
            user_key = 'persona_advanced_prompt' if family == 'voice_design' else family + '_user_prompt'
            prompts[family + '_preset'] = 'mine'
            prompts[family + '_prompt_presets'] = [dict(name='mine',
                system_prompt=texts[family + '_system_prompt'], user_prompt=texts[user_key])]

        def save(payload):
            result = self.client.post('/api/config', json=payload)
            self.assertEqual(200, result.status_code, result.text)
            return json.loads(self.path.read_text(encoding='utf-8'))

        def fingerprint(config):
            active = config['prompts']
            params = LLMGenParams(system_prompt=active['review_system_prompt'],
                                  user_prompt_template=active['review_user_prompt'])
            args = SimpleNamespace(context_window=0, dedupe_speakers=False, alias_registry=None, remap_voice_config=None)
            return get_completed_review_fingerprint(config, config['llm'], params, args, object(), 'fixture')

        # A stored preset may use LF for the same text. Each active field keeps its own spelling.
        prompts['review_prompt_presets'][0]['system_prompt'] = 'Review\ntext'
        original = save(self.payload)
        config = self.client.get('/api/config').json()
        config['prompt_presets'] = [item for item in config['prompt_presets'] if not item['builtin']]
        code = r"""
for (const key of Object.keys(input.texts)) {
    const id = key === 'voice_design_system_prompt' ? 'voice_design-system-prompt' : key.replaceAll('_', '-');
    let text = '';
    Object.defineProperty(element(id), 'value', {
        get() { return text; }, set(value) { text = value.replace(/\r\n?/g, '\n'); }
    });
}
(async () => {
    await ctx.loadConfig();
    for (const field of Object.values(elements)) { field.value = String(field.value); }
    const before = ctx.buildConfigPayload(2);
    const field = element('review-user-prompt');
    const shown = field.value;
    field.value += ' edited';
    const edited = ctx.buildConfigPayload(2);
    ctx.API.post = async () => { throw Error('refused'); };
    await assert.rejects(ctx.saveConfigPayload(edited), /refused/);
    field.value = shown;
    assert.equal(ctx.buildConfigPayload(2).prompts.review_user_prompt, before.prompts.review_user_prompt);
    // After a successful write the old text would be a fresh edit, including its line endings.
    ctx.API.post = async () => ({status: 'saved'});
    await ctx.saveConfigPayload(edited);
    assert.equal(ctx.buildConfigPayload(2).prompts.review_user_prompt, shown);
    console.log(JSON.stringify([before, edited].map(({prompts, prompt_presets}) => ({prompts, prompt_presets}))));
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        data = json.dumps(dict(config=config, defaults=make_defaults(), texts=texts))
        result = subprocess.run(['node', '-e', HARNESS + code, str(SOURCE), data],
                                capture_output=True, encoding='utf-8', timeout=20)
        self.assertEqual(0, result.returncode, result.stderr)
        unchanged, edited = json.loads(result.stdout)
        proposal = {**self.payload, **unchanged, 'tts': {'mode': 'local', 'parallel_workers': 3}}
        preview = self.preview(proposal)
        self.assertEqual(200, preview.status_code, preview.text)
        self.assertEqual(['tts.parallel_workers'], [row['path'] for row in preview.json()['changes']])
        saved = save(proposal)
        self.assertEqual(texts, {key: saved['prompts'][key] for key in texts})
        self.assertEqual(fingerprint(original), fingerprint(saved))
        changed = save({**proposal, **edited})
        self.assertEqual('{context}\n{batch} edited', changed['prompts']['review_user_prompt'])
        self.assertEqual(texts['review_system_prompt'], changed['prompts']['review_system_prompt'])
        self.assertNotEqual(fingerprint(original), fingerprint(changed))

    def test_credentials_headers_bodies_urls_prompts_and_unknown_keys_do_not_escape(self):
        original = copy.deepcopy(self.payload)
        original['SECRET_UNKNOWN_KEY'] = 'UNMANAGED_VALUE_SECRET'
        original['llm_local'].update(provider_headers={'Authorization': 'HEADER_SECRET'}, provider_extra_body={'token': 'BODY_SECRET'})
        original['llm'] = original['llm_local'].copy()
        self.path.write_text(json.dumps(original)); before = self.path.read_bytes()
        proposed = copy.deepcopy(original); proposed['llm_local']['api_key'] = '[REDACTED]'
        proposed['llm_local']['provider_headers'] = {'Authorization': 'NEW_HEADER_SECRET'}
        proposed['llm_local']['provider_extra_body'] = {'token': 'NEW_BODY_SECRET'}
        proposed['tts']['url'] = 'http://user:URL_SECRET@127.0.0.1:7860/path?token=QUERY_SECRET'
        proposed['tts']['external_urls'] = ['http://EXTERNAL_SECRET.invalid']
        proposed['prompts'] = {'review_user_prompt': '{context} PROMPT_SECRET {batch}'}
        response = self.preview(proposed); self.assertEqual(200, response.status_code, response.text)
        for secret in ['SYNTHETIC_API_KEY', 'HEADER_SECRET', 'BODY_SECRET', 'URL_SECRET', 'QUERY_SECRET', 'EXTERNAL_SECRET', 'PROMPT_SECRET', 'SECRET_UNKNOWN_KEY', 'UNMANAGED_VALUE_SECRET', '[REDACTED]']:
            self.assertNotIn(secret, response.text)
        self.assertGreater(response.json()['unmanaged_fields'], 0)
        self.assertNotIn('llm_local.api_key', [r['path'] for r in response.json()['changes']])
        self.assertEqual(before, self.path.read_bytes()); self.manager.reset_engine.assert_not_called()

    def test_legacy_local_and_remote_changes_have_correct_scope_and_no_inherited_cap(self):
        legacy = {'llm': self.profile.copy(), 'tts': {'mode': 'local'}, 'generation': {'max_tokens': 16384}}
        self.path.write_text(json.dumps(legacy))
        proposed = copy.deepcopy(self.payload)
        proposed['llm_remote'] = {**self.profile, 'base_url': 'http://127.0.0.1:9999/v1', 'model_name': 'Remote synthetic', 'max_output_tokens': 2000}
        response = self.preview(proposed); self.assertEqual(200, response.status_code, response.text)
        rows = {row['path']:row for row in response.json()['changes']}
        self.assertIn('inactive after Save', rows['llm_remote.max_output_tokens']['scope'])
        self.assertNotIn('llm_local.max_output_tokens', rows)
        self.assertNotIn('llm_local.api_key', rows)
        proposed['llm_mode'] = 'remote'; proposed['llm'] = proposed['llm_remote'].copy()
        data = self.preview(proposed).json(); self.assertEqual('remote', data['active_after'])
        self.assertEqual('Remote model · active after Save', next(r for r in data['changes'] if r['path']=='llm_remote.model_name')['scope'])
        self.assertNotIn('llm', [r['path'].split('.')[0] for r in data['changes']])

    def test_invalid_proposals_and_endpoint_sentinel_refusals_return_no_input_details(self):
        self.path.write_text(json.dumps(self.payload)); before = self.path.read_bytes()
        cases = [[], {'SECRET_PAYLOAD_KEY':'VALUE_SECRET'}]
        for field, value in [('api_key', {'nested':'INVALID_SECRET'}), ('base_url', 'http://PUBLIC_SECRET.invalid/v1')]:
            item = copy.deepcopy(self.payload); item['llm_local'][field] = value; cases.append(item)
        item = copy.deepcopy(self.payload); item['llm_local'].update(base_url='http://127.0.0.1:9999/v1',api_key='[REDACTED]');cases.append(item)
        item = copy.deepcopy(self.payload);item['tts'].update(design_text_min_chars=100,design_text_max_chars=10);cases.append(item)
        item = copy.deepcopy(self.payload);item['prompts']={'attribution_preset':'private'};item['prompt_presets']=[{'name':'private','variant':'default','user_prompt':'UNKNOWN_PRESET_SECRET'}];cases.append(item)
        for item in cases:
            response = self.preview(item); self.assertEqual(400,response.status_code,response.text)
            for secret in ['SECRET_PAYLOAD_KEY','VALUE_SECRET','INVALID_SECRET','PUBLIC_SECRET','UNKNOWN_PRESET_SECRET','[REDACTED]']:
                self.assertNotIn(secret,response.text)
        self.assertEqual(before,self.path.read_bytes());self.manager.reset_engine.assert_not_called()

    def test_get_form_mode_switch_previews_and_saves_each_bound_key_in_both_directions(self):
        initial = copy.deepcopy(self.payload)
        initial['llm_remote'] = {**self.profile, 'base_url':'http://127.0.0.1:9999/v1', 'api_key':'REMOTE_SYNTHETIC_KEY'}
        self.path.write_text(json.dumps(initial))
        for mode, key in [('remote','REMOTE_SYNTHETIC_KEY'), ('local','SYNTHETIC_API_KEY')]:
            proposed = self.client.get('/api/config').json()
            proposed['llm_mode'] = mode
            proposed['llm'] = proposed['llm_' + mode].copy()
            before = self.path.read_bytes()
            response = self.preview(proposed)
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(mode, response.json()['active_after'])
            self.assertEqual(before, self.path.read_bytes())
            changed = copy.deepcopy(proposed)
            changed['llm_' + mode]['base_url'] = 'http://127.0.0.1:4321/v1'
            changed['llm'] = changed['llm_' + mode].copy()
            self.assertEqual(400, self.preview(changed).status_code)
            self.assertEqual(400, self.client.post('/api/config',json=changed).status_code)
            self.assertEqual(before, self.path.read_bytes())
            self.assertEqual(200, self.client.post('/api/config',json=proposed).status_code)
            saved = json.loads(self.path.read_text())
            self.assertEqual(key,saved['llm']['api_key'])
            self.assertEqual('SYNTHETIC_API_KEY',saved['llm_local']['api_key'])
            self.assertEqual('REMOTE_SYNTHETIC_KEY',saved['llm_remote']['api_key'])

    def test_missing_and_damaged_baselines_are_explicit_without_backup_or_creation(self):
        data=self.preview().json();self.assertEqual('missing',data['baseline']);self.assertFalse(self.path.exists())
        self.path.write_bytes(b'{ damaged config SECRET_BYTES');before=self.path.read_bytes()
        response=self.preview();self.assertEqual(200,response.status_code,response.text)
        self.assertEqual('damaged',response.json()['baseline']);self.assertGreater(response.json()['warning_count'],0)
        self.assertNotIn('SECRET_BYTES',response.text);self.assertEqual(before,self.path.read_bytes())
        self.assertFalse(list(self.root.glob('*.damaged-*')));self.manager.reset_engine.assert_not_called()

    def test_unsent_fields_and_preset_models_are_preserved_and_presenter_does_not_mutate(self):
        initial=copy.deepcopy(self.payload);initial['generation']={'temperature':.5,'three_pass_chunk_size':9000}
        initial['prompts']={'pass1_prompt_presets':[{'name':'mine','system_prompt':'Synthetic saved template','user_prompt':'Synthetic user'}]}
        self.path.write_text(json.dumps(initial))
        changed=copy.deepcopy(self.payload);changed['generation']={'temperature':0};changed['prompts']={}
        before=copy.deepcopy(changed);response=self.preview(changed);self.assertEqual(200,response.status_code,response.text)
        self.assertNotIn('generation.three_pass_chunk_size',[r['path'] for r in response.json()['changes']])
        self.assertNotIn('prompts.pass1_prompt_presets',[r['path'] for r in response.json()['changes']])
        self.assertEqual(before,changed)
        self.assertEqual(200,self.client.post('/api/config',json=changed).status_code)
        self.assertEqual(9000,json.loads(self.path.read_text())['generation']['three_pass_chunk_size'])
        self.assertEqual('mine',json.loads(self.path.read_text())['prompts']['pass1_prompt_presets'][0]['name'])
        self.assertEqual([],self.preview(changed).json()['changes'])
