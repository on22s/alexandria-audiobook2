"""Confirmed candidate identity reaches the lock-protected native promotion path."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from adapter_checkpoint_transaction import (
    ensure_adapter_generation_snapshot, get_adapter_checkpoint_journal, save_adapter_checkpoint,
    save_lora_preview_signature,
)
from adapter_publication import CHECKPOINT_SWAP_JOURNAL, NAMING_PUBLICATION_JOURNAL
from adapter_static import AdapterStaticFiles, LoraStaticFiles
import core
import hf_utils
import promote_adapters
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st
from lora_evidence import get_lora_preview_generation
from routers import lora
import pursena_lora_catalog
import pursena_lora_promotion
import pursena_lora_review
import pursena_lora_serving
from tests import hypothesis_profile  # noqa: F401 - installs shared profile
from tests import test_adapter_checkpoint_transaction as ckpt_fixture
from tests import test_lora_candidate_promotion as fixture
from tests import test_training_ui_contract as ui
from tests.refactor_patch_helpers import patch_family


class PromotionIdentityTests(unittest.TestCase):
    def setup_api(self, root, stack):
        models = root / 'models'
        adapter = models / 'voice'
        fixture._write_real_checkpoint(adapter, 'production')
        fixture._write_real_checkpoint(adapter / 'candidates/epoch_002', 'candidate')
        fixture._write_real_checkpoint(adapter / 'candidates/epoch_003', 'older')
        manifest = models / 'manifest.json'
        manifest.write_text(json.dumps([{'id': 'voice', 'evaluation': {'recommended_candidate': 'epoch_002'},
                                        'evaluation_candidates': [{'id': 'epoch_002'}, {'id': 'epoch_003'}]}]))
        stack.enter_context(patch.object(pursena_lora_promotion, "_require_current_candidate_evidence"))
        state = copy.deepcopy(core.process_state)
        for row in state.values():
            row['running'] = False
        engine = SimpleNamespace(engine=object())
        for owner, key, value in ((core, 'DATA_DIR', str(root)), (core, 'process_state', state), (lora, 'process_state', state),
                                  (core, '_task_claims', {}), (core, '_gpu_leases', {}),
                                  (lora, 'LORA_MODELS_DIR', str(models)),
                                  (lora, 'LORA_MODELS_MANIFEST', str(manifest)),
                                  (lora, 'project_manager', engine)):
            stack.enter_context(patch.object(owner, key, value))
        stack.enter_context(patch.object(core, 'acquire_gpu_lock', return_value=None))
        stack.enter_context(patch.object(core, 'llm_is_on_this_gpu', return_value=True))
        app = FastAPI(); app.include_router(lora.router)
        client = stack.enter_context(TestClient(app))
        # Admit the test family's identities before measuring checkpoint publication.
        with lora.lock_adapter_naming(str(models), str(manifest)):
            lora._get_user_adapter_path_locked(str(models), 'voice')
        return client, models, adapter, manifest, state, engine

    def test_recommendation_changes_after_request_before_locked_promotion(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            client, models, adapter, manifest, state, engine = self.setup_api(Path(tmp), stack)
            entered, release = threading.Event(), threading.Event()
            original = lora._promote_lora_candidate
            def delayed(*args, **kwargs):
                entered.set()
                if not release.wait(3):
                    raise AssertionError('owned promotion fixture timed out')
                return original(*args, **kwargs)
            stack.enter_context(patch.object(lora, '_promote_lora_candidate', side_effect=delayed))
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(client.post, '/api/lora/models/voice/promote',
                                     json={'expected_candidate_id': 'epoch_002'})
                try:
                    self.assertTrue(entered.wait(3))
                    with lora.lock_adapter_naming(str(models), str(manifest)):
                        rows = json.loads(manifest.read_text())
                        rows[0]['evaluation']['recommended_candidate'] = 'epoch_003'
                        manifest.write_text(json.dumps(rows))
                    before_manifest = manifest.read_bytes()
                    before = {str(p.relative_to(adapter)): p.read_bytes() for p in adapter.rglob('*')
                              if p.is_file() and not p.name.endswith('.lock')}
                finally:
                    release.set()
                response = future.result(timeout=3)
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual(before_manifest, manifest.read_bytes())
            self.assertEqual(before, {str(p.relative_to(adapter)): p.read_bytes() for p in adapter.rglob('*')
                                     if p.is_file() and not p.name.endswith('.lock')})
            self.assertFalse((adapter / 'promotion_backups').exists())
            self.assertIsNotNone(engine.engine)
            self.assertFalse(state['lora_training']['running'])
            self.assertEqual({}, core._task_claims)

    def test_matching_id_promotes_exact_files_and_retains_rollback(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            client, _, adapter, manifest, state, engine = self.setup_api(Path(tmp), stack)
            old = {name: (adapter / name).read_bytes() for name in lora.PROMOTION_FILES}
            expected = {name: (adapter / 'candidates/epoch_002' / name).read_bytes() for name in lora.PROMOTION_FILES}
            response = client.post('/api/lora/models/voice/promote', json={'expected_candidate_id': 'epoch_002'})
            self.assertEqual(200, response.status_code, response.text)
            promotion = response.json()['promotion']
            self.assertEqual('epoch_002', promotion['candidate'])
            self.assertEqual(expected, {name: (adapter / name).read_bytes() for name in lora.PROMOTION_FILES})
            backup = adapter / 'promotion_backups' / promotion['backup_id']
            self.assertEqual(old, {name: (backup / name).read_bytes() for name in lora.PROMOTION_FILES})
            self.assertIsNone(engine.engine)
            self.assertEqual('epoch_002', json.loads(manifest.read_text())[0]['promotion']['candidate'])
            rolled = client.post('/api/lora/models/voice/rollback-promotion')
            self.assertEqual(200, rolled.status_code, rolled.text)
            self.assertEqual(old, {name: (adapter / name).read_bytes() for name in lora.PROMOTION_FILES})
            self.assertFalse(state['lora_training']['running'])
            self.assertEqual({}, core._task_claims)

    def test_preview_plays_the_active_checkpoint_after_each_swap(self):
        for language, filename in (('japanese', 'preview_sample_japanese.wav'),
                                   ('english', 'preview_sample.wav')):
            for operation in ('promote', 'rollback-promotion'):
                with self.subTest(language=language, operation=operation):
                    self.check_preview_swap(language, filename, operation)

    def setup_preview(self, root, stack, language='japanese', *, builtin=False, after_snapshot=None):
        client, models, adapter, manifest, _, manager = self.setup_api(root, stack)
        family = (pursena_lora_catalog, pursena_lora_review, pursena_lora_serving)
        if builtin:
            client.app.mount('/builtin_lora', LoraStaticFiles(directory=models))
            stack.enter_context(patch_family(family, 'BUILTIN_LORA_DIR', str(models)))
        else:
            client.app.mount('/lora_models', AdapterStaticFiles(directory=models))
            stack.enter_context(patch_family(family, 'LORA_MODELS_DIR', str(models)))
            stack.enter_context(patch_family(family, 'LORA_MODELS_MANIFEST', str(manifest)))
            stack.enter_context(patch.object(pursena_lora_review, 'EVALUATION_REVIEWS_DIR', str(root / 'reviews')))
            stack.enter_context(patch.object(pursena_lora_serving, '_load_voice_library', return_value={}))
        builtins = [{'id': 'voice', 'builtin': True}] if builtin else []
        stack.enter_context(patch_family(family, '_load_builtin_lora_manifest', return_value=builtins))
        stack.enter_context(patch.object(pursena_lora_serving, 'project_manager', manager))
        audio = {}
        for checkpoint in (adapter, adapter / 'candidates/epoch_002'):
            meta = checkpoint / 'training_meta.json'
            meta.write_text(json.dumps({**json.loads(meta.read_text()), 'language': language}))
            weights = (checkpoint / 'adapter_model.safetensors').read_bytes()
            audio[weights] = (checkpoint / 'ref_sample.wav').read_bytes()
        production, candidate = audio.values()
        self.assertNotEqual(production, candidate)

        def generate(voice_config, speaker, output_path, **kwargs):
            with ensure_adapter_generation_snapshot(voice_config[speaker]['adapter_path']) as (snapshot, _):
                weights = (Path(snapshot) / 'adapter_model.safetensors').read_bytes()
                if after_snapshot:
                    after_snapshot()
                Path(output_path).write_bytes(audio[weights])

        manager.get_engine = lambda: SimpleNamespace(generate_voice=generate)
        return client, adapter, production, candidate

    def check_preview(self, client, expected, filename='preview_sample_japanese.wav', prefix='/lora_models'):
        for status in ('generated', 'cached'):
            response = client.post('/api/lora/preview/voice')
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(status, response.json()['status'])
            url = response.json()['audio_url']
            self.assertEqual(f'{prefix}/voice/{filename}', url)
            response = client.get(url)
            self.assertEqual(200, response.status_code)
            self.assertEqual(expected, response.content)

    def test_preview_unlink_failure_does_not_block_swap_or_reuse_stale_audio(self):
        for error in (FileNotFoundError, PermissionError, OSError):
            for operation in ('promote', 'rollback-promotion'):
                with self.subTest(error=error, operation=operation):
                    self.check_preview_swap('japanese', 'preview_sample_japanese.wav', operation, error)

    def get_listed_preview(self, client):
        listed = client.get('/api/lora/models')
        self.assertEqual(200, listed.status_code, listed.text)
        voice, = listed.json()
        self.assertEqual('voice', voice['id'])
        return voice['preview_audio_url']

    def check_preview_swap(self, language, filename, operation, error=None):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            client, adapter, production, candidate = self.setup_preview(Path(tmp), stack, language)
            if operation == 'rollback-promotion':
                promoted = client.post('/api/lora/models/voice/promote')
                self.assertEqual(200, promoted.status_code, promoted.text)
                production, candidate = candidate, production
            self.check_preview(client, production, filename)
            held = self.get_listed_preview(client)
            self.assertEqual(f'/lora_models/voice/{filename}', held)
            before = client.get(held)
            self.assertEqual(production, before.content)
            validator = {'If-None-Match': before.headers['etag']}
            unlink = os.unlink
            failures = set()

            def interrupt(path, *args, **kwargs):
                pending = Path(path)
                if (error and pending.parent.name == 'prepared'
                        and pending.name in (filename, filename + '.generation')):
                    failures.add(pending.name)
                    if error is FileNotFoundError:
                        unlink(path)
                    raise error('preview unavailable')
                return unlink(path, *args, **kwargs)

            with patch.object(os, 'unlink', interrupt), patch.object(pursena_lora_promotion.logger, 'warning') as warn:
                swapped = client.post('/api/lora/models/voice/' + operation)
            self.assertEqual(200, swapped.status_code, swapped.text)
            self.assertEqual({filename, filename + '.generation'} if error else set(), failures)
            if error in (PermissionError, OSError):
                self.assertTrue(any('preview unavailable' in str(call) for call in warn.call_args_list))
                self.assertEqual(production, (adapter / filename).read_bytes())
                self.assertTrue((adapter / (filename + '.generation')).is_file())
            self.assertIsNone(self.get_listed_preview(client))
            for url, headers in ((held, {}), (held, validator), (held + '?play=1', {**validator, 'Range': 'bytes=0-3'})):
                with self.subTest(url=url, headers=headers):
                    stale = client.get(url, headers=headers)
                    self.assertEqual(404, stale.status_code)
                    self.assertEqual('no-store', stale.headers['cache-control'])
                    self.assertNotEqual(production, stale.content)
            self.check_preview(client, candidate, filename)
            fresh = client.get(self.get_listed_preview(client), headers=validator)
            self.assertEqual(200, fresh.status_code)
            self.assertEqual(candidate, fresh.content)

    def test_static_preview_refuses_pending_recovery_and_keeps_other_files_playable(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            client, adapter, production, _ = self.setup_preview(Path(tmp), stack)
            self.check_preview(client, production)
            url = self.get_listed_preview(client)
            response = client.get(url)
            validator = {'If-None-Match': response.headers['etag']}
            for journal in (adapter / CHECKPOINT_SWAP_JOURNAL, get_adapter_checkpoint_journal(adapter),
                            adapter.parent / NAMING_PUBLICATION_JOURNAL):
                with self.subTest(journal=journal.name):
                    journal.write_bytes(b'{}')
                    try:
                        self.assertEqual(404, client.get(url, headers=validator).status_code)
                        self.assertEqual(404, client.head(url).status_code)
                        self.assertEqual(b'{}', journal.read_bytes())
                    finally:
                        journal.unlink()
            self.assertEqual(200, client.get(url).status_code)
            (adapter / 'preview_sample_japanese.wav.generation').unlink()
            self.assertEqual(404, client.get(url).status_code)
            reference = '/lora_models/voice/ref_sample.wav'
            audio = client.get(reference)
            self.assertEqual(200, audio.status_code)
            self.assertEqual(production, audio.content)
            self.assertEqual(304, client.get(reference, headers={'If-None-Match': audio.headers['etag']}).status_code)

    @given(suffix=st.one_of(st.just(''), st.from_regex(r'_[a-z_-]{1,16}', fullmatch=True)), builtin=st.booleans())
    @example(suffix='_japanese', builtin=False)
    @example(suffix='_japanese', builtin=True)
    @example(suffix='', builtin=False)
    def test_preview_validator_tracks_generation_even_at_identical_size_and_time(self, suffix, builtin):
        from app import app as production
        from api_routes import get_app_routes

        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / 'voice'
            adapter.mkdir()
            app = FastAPI()
            name = 'builtin_lora' if builtin else 'lora_models'
            mount = next(row['route'] for row in get_app_routes(production) if row['name'] == name)
            app.mount('/' + name, type(mount.app)(directory=tmp))
            preview = adapter / f'preview_sample{suffix}.wav'
            url = f'/{name}/voice/{preview.name}'
            weights = adapter / 'adapter_model.safetensors'

            def publish(audio):
                preview.write_bytes(audio)
                os.utime(preview, (1700000000, 1700000000))
                save_lora_preview_signature(preview, get_lora_preview_generation(adapter))

            with TestClient(app) as client:
                weights.write_bytes(b'first')
                publish(b'first recording')
                first = client.get(url)
                self.assertEqual(b'first recording', first.content)
                validator = {'If-None-Match': first.headers['etag']}
                self.assertEqual(304, client.get(url, headers=validator).status_code)
                weights.write_bytes(b'second')
                self.assertEqual(404, client.get(url, headers=validator).status_code)
                publish(b'other recording')
                fresh = client.get(url, headers=validator)
                self.assertEqual(200, fresh.status_code)
                self.assertEqual(b'other recording', fresh.content)
                self.assertNotEqual(first.headers['etag'], fresh.headers['etag'])
                self.assertIn('no-cache', fresh.headers['cache-control'])
                dated = client.get(url, headers={'If-Modified-Since': first.headers['last-modified']})
                self.assertEqual(200, dated.status_code)
                self.assertEqual(fresh.content, dated.content)
                partial = client.get(url, headers={'Range': 'bytes=0-4'})
                self.assertEqual(206, partial.status_code)
                self.assertEqual(b'other', partial.content)

    def test_cli_promotion_during_preview_discards_the_old_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            captured, release = threading.Event(), threading.Event()

            def pause():
                captured.set()
                self.assertTrue(release.wait(10))

            client, adapter, _, candidate = self.setup_preview(root, stack, after_snapshot=pause)
            shutil.copytree(adapter / 'candidates/epoch_002', root / 'source/voice/adapter')
            (root / 'library_voice_fidelity_n10.json').write_text(
                json.dumps({'results': [{'adapter': 'voice', 'ecapa': 0.4}]}))
            (root / 'gate_promote__voice.json').write_text(json.dumps({'passed': True, 'median_ecapa': 0.8}))
            stack.enter_context(patch.multiple(
                promote_adapters, MODELS=str(adapter.parent), SOURCE=str(root / 'source'),
                BACKUPS=str(root / 'backups'), GATES=tmp, GATE_PREFIX='gate_promote__'))
            with ThreadPoolExecutor(max_workers=1) as pool:
                waiting = pool.submit(client.post, '/api/lora/preview/voice')
                try:
                    self.assertTrue(captured.wait(10))
                    self.assertEqual(0, promote_adapters.promote(['voice'], 'stamp', False))
                finally:
                    release.set()
                response = waiting.result(timeout=10)
            self.assertEqual(409, response.status_code, response.text)
            self.assertFalse((adapter / 'preview_sample_japanese.wav').exists())
            self.check_preview(client, candidate)

    def test_builtin_repair_discards_preview_rendered_before_first_replacement(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            client, adapter, production, candidate = self.setup_preview(Path(tmp), stack, builtin=True)
            source = adapter / 'candidates/epoch_002'
            (source / 'preview_sample.wav').write_bytes(candidate)
            hub = SimpleNamespace(hf_hub_download=lambda **kw: str(source / Path(kw['filename']).name))
            stack.enter_context(patch.dict(sys.modules, {'huggingface_hub': hub}))
            stack.enter_context(patch.object(hf_utils, 'fetch_builtin_manifest', return_value=[{'id': 'voice'}]))
            replace = os.replace
            cleared, release = threading.Event(), threading.Event()

            def pause(staged, target):
                if Path(target) == adapter / hf_utils.REQUIRED_ADAPTER_FILES[0]:
                    cleared.set()
                    self.assertTrue(release.wait(10))
                return replace(staged, target)

            with patch.object(os, 'replace', pause), ThreadPoolExecutor(max_workers=1) as pool:
                repair = pool.submit(hf_utils.download_builtin_adapter, 'voice', str(adapter.parent))
                try:
                    self.assertTrue(cleared.wait(10))
                    self.check_preview(client, production, prefix='/builtin_lora')
                finally:
                    release.set()
                self.assertEqual(str(adapter), repair.result(timeout=10))
            self.assertFalse((adapter / 'preview_sample_japanese.wav').exists())
            self.assertTrue(pursena_lora_serving._is_current_lora_preview(str(adapter / 'preview_sample.wav')))
            self.check_preview(client, candidate, prefix='/builtin_lora')

    def test_preview_requires_the_same_checkpoint_and_wav_even_without_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            client, adapter, production, candidate = self.setup_preview(Path(tmp), stack)
            preview = adapter / 'preview_sample_japanese.wav'
            preview.write_bytes(candidate)
            url = '/lora_models/voice/' + preview.name
            self.assertEqual(404, client.get(url).status_code)
            self.check_preview(client, production)
            replacement_wav = adapter / 'other.wav'
            replacement_wav.write_bytes(candidate)
            get_response = AdapterStaticFiles.get_response

            async def replace_before_send(mount, path, scope):
                response = await get_response(mount, path, scope)
                os.replace(replacement_wav, preview)
                return response

            with patch.object(AdapterStaticFiles, 'get_response', replace_before_send):
                self.assertEqual(production, client.get(url).content)
            self.assertEqual(404, client.get(url).status_code)
            self.check_preview(client, production)
            weights = adapter / 'adapter_model.safetensors'
            replacement = adapter / 'candidates/epoch_002' / weights.name
            original = weights.stat()
            os.replace(replacement, weights)
            os.utime(weights, ns=(original.st_atime_ns, original.st_mtime_ns))
            self.check_preview(client, candidate)

    @given(languages=st.sets(st.text(alphabet='abcdefghijklmnopqrstuvwxyz_-', min_size=1, max_size=16),
                             max_size=5))
    @example(languages={'japanese', 'french', 'auto'})
    def test_checkpoint_overwrite_discards_only_top_level_preview_wavs(self, languages):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / 'models' / 'voice'
            adapter.parent.mkdir()
            ckpt_fixture._write(adapter, 1)
            (adapter / 'notes').mkdir()
            (adapter / 'notes' / 'keep.txt').write_text('human auxiliary evidence')
            previews = {'preview_sample.wav', *(f'preview_sample_{lang}.wav' for lang in languages)}
            previews |= {name + '.generation' for name in previews}
            keep = {'notes/preview_sample.wav', 'preview_sample.wav.bak', 'preview_samples.wav',
                    'preview_sample_french.json', 'test_voice_1.wav'}
            for name in previews | keep:
                (adapter / name).write_bytes(name.encode())
            save_adapter_checkpoint(adapter, ckpt_fixture._write)
            self.assertFalse(previews.intersection(os.listdir(adapter)))
            for name in keep:
                self.assertEqual(name.encode(), (adapter / name).read_bytes())

    def test_malformed_expected_ids_fail_before_worker_claim(self):
        app = FastAPI(); app.include_router(lora.router)
        with TestClient(app) as client, patch.object(lora, 'run_claimed_task_worker') as claim:
            for value in ('', [], {}, 1, True):
                with self.subTest(value=value):
                    result = client.post('/api/lora/models/voice/promote', json={'expected_candidate_id': value})
                    self.assertEqual(422, result.status_code, result.text)
            claim.assert_not_called()


class PromotionIdentityJsTests(unittest.TestCase):
    run_js = ui.TrainingUiContractTests.run_js

    def test_confirmation_sends_exact_candidate_and_conflict_is_not_success(self):
        self.run_js(r"""
const posts=[],prompts=[];let loads=0,fail=false;
ctx.showConfirm=async text=>{prompts.push(text);return true;};ctx.loadLoraModels=async()=>{loads++;};
ctx.fetch=async(path,request)=>{posts.push({path,body:JSON.parse(request.body)});
 return fail?new Response(JSON.stringify({detail:'candidate changed'}),{status:409}):new Response(JSON.stringify({promotion:{candidate:'epoch_002'}}));};
await ctx.promoteLoraCandidate('voice #','epoch_002');assert(prompts[0].includes('epoch_002'));
assert.strictEqual(posts[0].path,'/api/lora/models/voice%20%23/promote');assert.strictEqual(posts[0].body.expected_candidate_id,'epoch_002');assert.strictEqual(loads,1);assert.strictEqual(toasts.at(-1)[1],'success');
fail=true;await ctx.promoteLoraCandidate('voice #','epoch_002');assert.strictEqual(loads,1);assert.strictEqual(toasts.at(-1)[1],'error');assert(toasts.at(-1)[0].includes('candidate changed'));
ctx.showConfirm=async()=>false;await ctx.promoteLoraCandidate('voice #','epoch_002');assert.strictEqual(posts.length,2);
for(const value of [undefined,null,'', ' ',1]){await ctx.promoteLoraCandidate('voice #',value);}assert.strictEqual(posts.length,2);
""")
