"""A completed unchanged native review must not dispatch another batch."""
import json
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests import hypothesis_profile as _hypothesis_profile
from hypothesis import example, given, strategies as st
from tests import test_llm_review_regressions as fixtures
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
import badigadi_artifacts
import badigadi_llm
import generate_script

class CompletedReviewReceiptTests(unittest.TestCase):
    def test_otherwise_valid_receipt_rejects_unsupported_or_noninteger_version(self):
        import completed_review_receipt as receipts
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'book.json';entries=[{'text':'Unchanged.'}]
            output.write_text(json.dumps(entries));digest=receipts.get_review_entries_fingerprint(entries)
            receipts.save_completed_review_receipt(str(output),str(output),digest,digest,'settings')
            path=Path(receipts.get_review_receipt_path(str(output)));valid=json.loads(path.read_text())
            self.assertTrue(receipts.get_completed_review_match(str(output),str(output),digest,'settings')[0])
            for version in (2,-1,True,1.0,'1',None):
                with self.subTest(version=version):
                    path.write_text(json.dumps({**valid,'version':version}));before=path.read_bytes()
                    self.assertFalse(receipts.get_completed_review_match(str(output),str(output),digest,'settings')[0])
                    self.assertEqual(before,path.read_bytes())

    def test_unchanged_in_place_review_dispatches_no_second_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'book.json'
            rows = [{'speaker': 'ANN', 'text': 'The same line remains unchanged.', 'instruct': 'Plain.'}]
            output.write_text(json.dumps(rows))
            calls = []
            def batch(client, model, entries, *args, **kwargs):
                calls.append(entries)
                return entries
            runner = fixtures.ReviewVramTests()
            runner.run_review(output, [True] * 4, batch, lambda *args, **kwargs: ({}, 0, []))
            self.assertEqual(1, len(calls), 'fixture must dispatch its first native review')
            before = {p.name: p.read_bytes() for p in Path(tmp).iterdir() if p.is_file()}
            calls.clear()
            runner.run_review(output, [True] * 4, batch, lambda *args, **kwargs: ({}, 0, []))
            self.assertEqual([], calls, 'unchanged completed review still dispatches work')
            self.assertEqual(before, {p.name: p.read_bytes() for p in Path(tmp).iterdir() if p.is_file()})

    def test_receipt_verifies_separate_input_output_settings_and_checkpoint(self):
        import completed_review_receipt as receipts
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / 'source.json', root / 'output.json'
            original, corrected = [{'text': 'Original.'}], [{'text': 'Corrected.'}]
            source.write_text(json.dumps(original)); output.write_text(json.dumps(corrected))
            input_sha = receipts.get_review_entries_fingerprint(original)
            output_sha = receipts.get_review_entries_fingerprint(corrected)
            receipts.save_completed_review_receipt(str(source), str(output), input_sha, output_sha, 'settings')
            def match(input_hash=input_sha, fingerprint='settings'):
                return receipts.get_completed_review_match(str(source), str(output), input_hash, fingerprint)[0]
            self.assertTrue(match())
            self.assertFalse(match('changed input'))
            self.assertFalse(match(fingerprint='changed settings'))
            output.write_text(json.dumps(original)); self.assertFalse(match())
            output.write_text(json.dumps(corrected))
            checkpoint = Path(str(output) + '.review_checkpoint.json')
            checkpoint.write_text('{}'); self.assertFalse(match()); checkpoint.unlink()
            receipt = Path(receipts.get_review_receipt_path(str(output)))
            receipt.write_text('malformed'); self.assertFalse(match())
            receipts.save_completed_review_receipt(str(source), str(output), input_sha, output_sha, 'settings')
            output.unlink(); self.assertFalse(match())

    def test_standard_and_contextual_force_requests_reach_subprocess(self):
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import script
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'book.json'; path.write_text('[{"text":"Hello."}]')
            app = FastAPI(); app.include_router(script.router)
            with patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPT_PATH', str(path)), patch_family(SCRIPT_ROUTER_FAMILY, 'check_global_gpu_lock'), patch_family(SCRIPT_ROUTER_FAMILY, 'reserve_background_task', return_value='claim'), patch_family(SCRIPT_ROUTER_FAMILY, 'register_claimed_background_task') as schedule, patch_family(SCRIPT_ROUTER_FAMILY, 'load_app_config', return_value={}), TestClient(app) as client:
                for endpoint in ('/api/review_script', '/api/review_script_contextual'):
                    for force in (False, True):
                        response = client.post(endpoint, json={'force_review': force, 'dedupe_speakers': False})
                        self.assertEqual(200, response.status_code, response.text)
                        command = schedule.call_args.args[4]
                        self.assertEqual(force, '--force-review' in command)

    def test_native_transport_repeat_force_and_failed_rerun_receipts(self):
        from contextlib import ExitStack, redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import sys
        import review_script as review
        import generate_script
        import completed_review_receipt as receipts
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'book.json'
            rows = [{'speaker': 'ANN', 'text': 'The same line remains unchanged.', 'instruct': 'Plain.'}]
            path.write_text(json.dumps(rows))
            response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(rows)), finish_reason='stop')], usage=None)
            create = Mock(return_value=response)
            client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=Mock())
            def run(force=False, headroom=True, sidecars=None, dedupe=None):
                with ExitStack() as stack:
                    stack.enter_context(redirect_stdout(StringIO()))
                    values = {'load_app_config': {'generation': {'review_batch_size': 1}},
                        'get_active_llm_config': {}, 'ensure_ideal_settings': (False, {}, 'fixture settings'),
                        'get_current_status': {'loaded': False}, 'make_run_client': client,
                        'wait_for_vram_headroom': headroom, 'ensure_cached_or_benchmarked_concurrency': 1}
                    for name, value in values.items():
                        stack.enter_context(patch.object(review, name, return_value=value))
                    stack.enter_context(patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(tmp) / 'response.log')))
                    argv = ['review', '--input', str(path)] + (['--force-review'] if force else [])
                    if sidecars:
                        argv += ['--dedupe-speakers', '--alias-registry', str(sidecars[0]), '--remap-voice-config', str(sidecars[1])]
                        stack.enter_context(patch.object(review, 'dedupe_speakers', side_effect=dedupe))
                    stack.enter_context(patch.object(sys, 'argv', argv))
                    review.main()
            run(); self.assertEqual(1, create.call_count)
            receipt = Path(receipts.get_review_receipt_path(str(path)))
            self.assertTrue(receipt.exists())
            original_receipt = receipt.read_bytes()
            run(); self.assertEqual(1, create.call_count)
            self.assertEqual(original_receipt, receipt.read_bytes())
            client.close.assert_called_once()
            run(force=True); self.assertEqual(2, create.call_count)
            run(force=True, headroom=False)
            self.assertEqual(2, create.call_count)
            self.assertFalse(receipt.exists(), 'failed forced rerun left a reusable success receipt')
            self.assertTrue(Path(review._checkpoint_path(str(path))).exists())
            run(); self.assertEqual(3, create.call_count)
            self.assertTrue(receipt.exists())
            with patch.object(review, 'save_completed_review_receipt', side_effect=OSError('receipt publication failed')):
                with self.assertRaisesRegex(OSError, 'receipt publication failed'):
                    run(force=True)
            self.assertEqual(4, create.call_count)
            self.assertFalse(receipt.exists())
            self.assertEqual(rows, json.loads(path.read_text()))
            self.assertTrue(Path(review._checkpoint_path(str(path))).exists())
            run()
            self.assertTrue(receipt.exists(), 'completed checkpoint could not recover receipt publication')
            aliases, voices = Path(tmp) / 'aliases.json', Path(tmp) / 'voices.json'
            aliases.write_text('{}'); voices.write_text('{"ANN":{"voice":"fixture voice"}}')
            def dedupe(*args, **kwargs):
                aliases.write_text('{"ANN":"ANNE"}')
                return {'ANN':'ANNE'}, 1, [(0, 'speaker', 'ANNE')]
            run(force=True, sidecars=(aliases, voices), dedupe=dedupe)
            count = create.call_count
            self.assertEqual('ANNE', json.loads(path.read_text())[0]['speaker'])
            self.assertEqual({'ANNE':{'voice':'fixture voice'}}, json.loads(voices.read_text()))
            run(sidecars=(aliases, voices), dedupe=dedupe)
            self.assertEqual(count, create.call_count, 'completed sidecar changes invalidated their own receipt')


    def test_key_covers_prompts_parameters_profiles_context_and_sidecars(self):
        import copy
        from dataclasses import replace
        from types import SimpleNamespace
        from unittest.mock import patch
        import cliff_review_checkpoint
        import review_script as review
        from generate_script import LLMGenParams
        with tempfile.TemporaryDirectory() as tmp:
            aliases, voices = Path(tmp) / 'aliases.json', Path(tmp) / 'voices.json'
            aliases.write_text('{}'); voices.write_text('{}')
            args = SimpleNamespace(context_window=0, dedupe_speakers=True, alias_registry=str(aliases), remap_voice_config=str(voices))
            params = LLMGenParams(system_prompt='system', user_prompt_template='{batch}')
            config = {'generation': {'review_batch_size': 25}, 'llm_mode': 'local'}
            profile = {'base_url': 'http://fixture/v1', 'model_name': 'model', 'api_key': 'env:RECEIPT_TEST_KEY'}
            def key(cfg=config, llm=profile, par=params, options=args, model='model'):
                return review.get_completed_review_fingerprint(cfg, llm, par, options, object(), model)
            for previous_version in (7, 8, 9):
                with patch.object(cliff_review_checkpoint, 'REVIEW_ALGORITHM_VERSION', previous_version):
                    old_review_contract = key()
                self.assertNotEqual(old_review_contract, key())
            with patch.dict('os.environ', RECEIPT_TEST_KEY='first-secret'):
                baseline = key()
                for field, value in [('system_prompt','new system'), ('user_prompt_template','new {batch}'), ('temperature',.7), ('max_tokens',300), ('context_length',8192), ('structured_output','off'), ('review_labels_only',True)]:
                    with self.subTest(field=field): self.assertNotEqual(baseline, key(par=replace(params, **{field:value})))
                for field, value in [('base_url','http://other/v1'), ('model_name','other'), ('provider_extra_body',{'reasoning_effort':'low'})]:
                    with self.subTest(field=field): self.assertNotEqual(baseline, key(llm={**profile,field:value}))
                for field, value in [('context_window',4), ('dedupe_speakers',False), ('alias_registry',None), ('remap_voice_config',None)]:
                    changed = copy.copy(args); setattr(changed, field, value)
                    with self.subTest(field=field): self.assertNotEqual(baseline, key(options=changed))
                self.assertNotEqual(baseline, key(cfg={**config,'generation':{'review_batch_size':26}}))
                self.assertNotEqual(baseline, key(cfg={**config,'generation':{'review_batch_size':25,'merge_narrators':True}}))
                self.assertNotEqual(baseline, key(model='different binding'))
                self.assertNotEqual(baseline, key(cfg={**config,'llm_failover':True,'llm_remote':{'base_url':'http://secondary/v1','model_name':'secondary'}}))
                self.assertEqual(baseline, key(llm={**profile,'concurrency':4,'concurrency_for':'cache','concurrency_environment':{'gpu':'cache'}}))
                for revision in ('1' * 32, '2' * 32):
                    self.assertEqual(baseline, key(llm={**profile, 'concurrency_revision': revision}))
                    with patch.object(cliff_review_checkpoint, 'get_failover_llm_config', return_value=profile):
                        failover_baseline = key()
                    with patch.object(cliff_review_checkpoint, 'get_failover_llm_config',
                                      return_value={**profile, 'concurrency_revision': revision}):
                        self.assertEqual(failover_baseline, key())
                aliases.write_text('{"ANN":"ANNE"}'); self.assertNotEqual(baseline, key()); aliases.write_text('{}')
                voices.write_text('{"ANN":"new voice"}'); self.assertNotEqual(baseline, key()); voices.write_text('{}')
            with patch.dict('os.environ', RECEIPT_TEST_KEY='second-secret'):
                self.assertNotEqual(baseline, key())

    def test_manual_receipt_written_with_main_fingerprint_still_matches(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import completed_review_receipt as receipts
        import cliff_review_checkpoint
        import review_script as review
        from generate_script import LLMGenParams
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'source.json', Path(tmp) / 'output.json'
            entries = [{'speaker': 'ANN', 'text': 'The gate opens.', 'instruct': ''}]
            source.write_text(json.dumps(entries)); output.write_text(json.dumps(entries))
            sha = receipts.get_review_entries_fingerprint(entries)
            args = SimpleNamespace(context_window=0, dedupe_speakers=False,
                                   alias_registry=None, remap_voice_config=None)
            params = LLMGenParams(system_prompt='sys', user_prompt_template='{batch}')
            config = {'generation': {'review_batch_size': 25}, 'llm_mode': 'local'}
            manual = {'transport': 'manual', 'model_name': 'fixture',
                      'base_url': 'https://hosted.invalid/v1', 'api_key': 'local'}
            current = review.get_completed_review_fingerprint(
                config, manual, params, args, object(), 'fixture')
            main_fingerprint = review.get_completed_review_fingerprint(
                config, manual, params, args, object(), 'fixture', legacy=True)
            self.assertNotEqual(current, main_fingerprint,
                                'fixture must discriminate the pre-fix digest')
            legacy = review.get_legacy_review_fingerprint(
                config, manual, params, args, object(), 'fixture')
            self.assertEqual(main_fingerprint, legacy)

            receipts.save_completed_review_receipt(str(source), str(output), sha, sha, main_fingerprint)
            self.assertFalse(receipts.get_completed_review_match(
                str(source), str(output), sha, current)[0])
            self.assertTrue(receipts.get_completed_review_match(
                str(source), str(output), sha, current, (legacy,))[0],
                'an unchanged Manual receipt from the previous release must still match')
            other = review.get_completed_review_fingerprint(
                config, {**manual, 'base_url': 'https://other.invalid/v1'}, params, args,
                object(), 'fixture', legacy=True)
            self.assertFalse(receipts.get_completed_review_match(
                str(source), str(output), sha, current, (other,))[0],
                'a legacy digest from another endpoint must not be reused')

            http = {'base_url': 'https://hosted.invalid/v1', 'model_name': 'fixture', 'api_key': 'local'}
            secondary = {'base_url': 'http://secondary/v1', 'model_name': 's', 'api_key': 'local'}
            with patch.object(cliff_review_checkpoint, 'get_failover_llm_config', return_value=secondary):
                http_legacy = review.get_legacy_review_fingerprint(
                    config, http, params, args, object(), 'fixture')
                self.assertEqual(review.get_completed_review_fingerprint(
                    config, http, params, args, object(), 'fixture', legacy=True), http_legacy,
                    'an unchanged HTTP profile with an equivalent secondary still reuses')
                self.assertNotEqual(current, http_legacy)


class LegacyReceiptContextTests(unittest.TestCase):
    def _case(self, *, base_url='https://hosted.invalid/v1', api_key='', failover=False):
        from types import SimpleNamespace
        from generate_script import LLMGenParams
        import review_script as review
        config = {'generation': {'review_batch_size': 2}, 'llm_mode': 'local'}
        primary = {'transport': 'manual', 'api_key': api_key,
                   'base_url': base_url, 'model_name': 'fixture'}
        config['llm_local'] = primary
        if failover:
            config['llm_failover'] = True
            config['llm_remote'] = {'base_url': 'http://127.0.0.1:1234/v1',
                                    'model_name': 'secondary', 'api_key': ''}
        params = LLMGenParams(system_prompt='sys', user_prompt_template='{batch}')
        args = SimpleNamespace(context_window=0, dedupe_speakers=False,
                               alias_registry=None, remap_voice_config=None)
        return review, config, primary, params, args

    def test_manual_blank_hosted_key_matches_historical_ambient_digest_only_locally(self):
        import cliff_review_checkpoint
        review, config, primary, params, args = self._case()
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'sk-synthetic'}, clear=False):
            canonical = review.get_completed_review_fingerprint(
                config, primary, params, args, object(), 'fixture')
            legacy = review.get_legacy_review_fingerprint(
                config, primary, params, args, object(), 'fixture')
            with patch.object(cliff_review_checkpoint, 'resolve_historical_api_key',
                              return_value='sk-different-fixture'):
                altered = review.get_legacy_review_fingerprint(
                    config, primary, params, args, object(), 'fixture')
        self.assertIsNotNone(legacy)
        self.assertNotEqual(canonical, legacy,
                            'the blank Manual key must reproduce the historical digest')
        self.assertNotEqual(legacy, altered,
                            'the historical resolver must be the matching source')
        for digest in (canonical, legacy, altered):
            self.assertNotIn('sk-synthetic', digest)
            self.assertNotIn('sk-different-fixture', digest)

    def test_changed_secondary_refuses_regardless_of_current_failover_flag(self):
        import cliff_review_checkpoint
        from tests.refactor_patch_helpers import patch_family
        review, config, primary, params, args = self._case(failover=True)
        for used in (True, False):
            with self.subTest(failover_used=used), \
                    patch.dict(os.environ, {'OPENAI_API_KEY': 'sk-synthetic'}, clear=False), \
                    patch_family((review, cliff_review_checkpoint), 'get_run_model_binding',
                                 return_value={'primary_model': 'fixture',
                                               'failover_model': 'secondary',
                                               'failover_used': used}):
                self.assertIsNone(review.get_legacy_review_fingerprint(
                    config, primary, params, args, object(), 'fixture'),
                    'the current client flag cannot prove a historical secondary was unused')
        other, other_config, other_primary, _, _ = self._case(
            base_url='https://other.invalid/v1')
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'sk-synthetic'}, clear=False):
            changed = other.get_legacy_review_fingerprint(
                other_config, other_primary, params, args, object(), 'fixture')
            unchanged = review.get_legacy_review_fingerprint(
                config, primary, params, args, object(), 'fixture')
        self.assertNotEqual(unchanged, changed,
                            'a changed endpoint must not reuse the old receipt')

    def test_secondary_credential_equivalence_decides_historical_matching(self):
        from types import SimpleNamespace
        from generate_script import LLMGenParams
        import review_script as review
        params = LLMGenParams(system_prompt='sys', user_prompt_template='{batch}')
        args = SimpleNamespace(context_window=0, dedupe_speakers=False,
                               alias_registry=None, remap_voice_config=None)
        for secondary_key, expect_legacy in (('', False), ('secondary-key', True)):
            with self.subTest(secondary_key=secondary_key), \
                    patch.dict(os.environ, {'OPENAI_API_KEY': 'sk-synthetic'}, clear=False):
                config = {'generation': {'review_batch_size': 2}, 'llm_mode': 'local',
                          'llm_failover': True,
                          'llm_local': {'transport': 'manual', 'api_key': '',
                                        'base_url': 'https://hosted.invalid/v1',
                                        'model_name': 'fixture'},
                          'llm_remote': {'api_key': secondary_key,
                                         'base_url': 'http://127.0.0.1:1234/v1',
                                         'model_name': 'secondary'}}
                legacy = review.get_legacy_review_fingerprint(
                    config, config['llm_local'], params, args, object(), 'fixture')
                if expect_legacy:
                    self.assertIsNotNone(legacy,
                                         'an unchanged secondary keeps historical matching')
                    self.assertNotIn('sk-synthetic', legacy)
                else:
                    self.assertIsNone(legacy,
                                      'a changed secondary could have received the ambient key')

        config['llm_remote']['api_key'] = ''
        config['llm_remote']['provider_headers'] = {'Authorization': 'Token kept-fixture'}
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'sk-synthetic'}, clear=False):
            explicit_legacy = review.get_legacy_review_fingerprint(
                config, config['llm_local'], params, args, object(), 'fixture')
        self.assertIsNotNone(explicit_legacy,
                             'an explicit header keeps dispatch equivalent across eras')

    def test_blank_or_ambiguous_authorization_refuses_legacy_matching(self):
        from types import SimpleNamespace
        from generate_script import LLMGenParams
        import review_script as review
        params = LLMGenParams(system_prompt='sys', user_prompt_template='{batch}')
        args = SimpleNamespace(context_window=0, dedupe_speakers=False,
                               alias_registry=None, remap_voice_config=None)
        headers_cases = (
            {'Authorization': ''},
            {'authorization': 'Token first-fixture', 'AUTHORIZATION': 'Token first-fixture'},
        )
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'sk-synthetic'}, clear=False):
            for headers in headers_cases:
                with self.subTest(headers=headers):
                    profile = {'api_key': 'fixture-key',
                               'base_url': 'https://hosted.invalid/v1',
                               'model_name': 'fixture', 'provider_headers': headers}
                    config = {'generation': {'review_batch_size': 2},
                              'llm_mode': 'local', 'llm_local': profile}
                    self.assertIsNone(review.get_legacy_review_fingerprint(
                        config, profile, params, args, object(), 'fixture'),
                        'an HTTP header that could change the wire must refuse')
            manual = {'transport': 'manual', 'api_key': '',
                      'base_url': 'https://hosted.invalid/v1', 'model_name': 'fixture',
                      'provider_headers': {'Authorization': 'env:AA2_UNSET_FIXTURE'}}
            config = {'generation': {'review_batch_size': 2},
                      'llm_mode': 'local', 'llm_local': manual}
            self.assertIsNotNone(review.get_legacy_review_fingerprint(
                config, manual, params, args, object(), 'fixture'),
                'a Manual header is never dispatched, so its env reference is inert')

    def test_rotated_referenced_credential_refuses_receipt_and_checkpoint(self):
        import review_script as review
        import completed_review_receipt as receipts
        from types import SimpleNamespace
        from generate_script import LLMGenParams
        params = LLMGenParams(system_prompt='sys', user_prompt_template='{batch}')
        args = SimpleNamespace(context_window=0, dedupe_speakers=False,
                               alias_registry=None, remap_voice_config=None)
        config = {'generation': {'review_batch_size': 2}, 'llm_mode': 'local',
                  'llm_local': {'api_key': 'env:AA2_ROTATE_FIXTURE',
                                'base_url': 'https://hosted.invalid/v1',
                                'model_name': 'fixture'}}
        profile = config['llm_local']
        with patch.dict(os.environ, {'AA2_ROTATE_FIXTURE': 'sk-old-fixture'}, clear=True):
            old = review.get_completed_review_fingerprint(
                config, profile, params, args, object(), 'fixture')
        with patch.dict(os.environ, {'AA2_ROTATE_FIXTURE': 'sk-new-fixture'}, clear=True):
            new = review.get_completed_review_fingerprint(
                config, profile, params, args, object(), 'fixture')
            legacy_new = review.get_legacy_review_fingerprint(
                config, profile, params, args, object(), 'fixture')
        self.assertNotEqual(old, new, 'rotating a referenced secret must change identity')
        self.assertNotIn('sk-old-fixture', new)
        self.assertNotIn('sk-new-fixture', new)
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'source.json', Path(tmp) / 'out.json'
            entries = [{'speaker': 'ANN', 'text': 'A line.'}]
            source.write_text(json.dumps(entries)); output.write_text(json.dumps(entries))
            sha = receipts.get_review_entries_fingerprint(entries)
            receipts.save_completed_review_receipt(str(source), str(output), sha, sha, old)
            self.assertFalse(receipts.get_completed_review_match(
                str(source), str(output), sha, new,
                () if legacy_new is None else (legacy_new,))[0],
                'a rotated credential must not reuse the old receipt')
            stats = {key: 0 for key in review.REVIEW_EDIT_COUNTERS}
            review.save_checkpoint(str(output), 1, 2, 2, 0, entries, stats, entries[-1:],
                                   [1], [], sha, execution_sha256=old)
            resumed = review._load_resume_state(str(output), 2, 2, 0, entries, [], stats,
                execution_sha256=new,
                legacy_execution_sha256=() if legacy_new is None else (legacy_new,))
            self.assertEqual(0, resumed[6],
                             'a rotated credential must not resume the old checkpoint')

    def test_unresolved_header_reference_refuses_legacy_matching(self):
        from types import SimpleNamespace
        from generate_script import LLMGenParams
        import review_script as review
        params = LLMGenParams(system_prompt='sys', user_prompt_template='{batch}')
        args = SimpleNamespace(context_window=0, dedupe_speakers=False,
                               alias_registry=None, remap_voice_config=None)
        profile = {'api_key': 'fixture-key',
                   'base_url': 'https://hosted.invalid/v1', 'model_name': 'fixture',
                   'provider_headers': {'Authorization': 'env:AA2_HEADER_FIXTURE'}}
        config = {'generation': {'review_batch_size': 2},
                  'llm_mode': 'local', 'llm_local': profile}
        self.assertIsNone(review.get_legacy_review_fingerprint(
            config, profile, params, args, object(), 'fixture'),
            'a raw env reference cannot prove historical wire equivalence')

    def test_pre_pr_manual_checkpoint_with_offset_resumes_only_with_legacy_digest(self):
        review, config, primary, params, args = self._case()
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'sk-synthetic'}, clear=False):
            legacy = review.get_legacy_review_fingerprint(
                config, primary, params, args, object(), 'fixture')
        canonical = review.get_completed_review_fingerprint(
            config, primary, params, args, object(), 'fixture')
        entries = [{'speaker': 'ANN', 'text': text, 'instruct': 'Neutral.'}
                   for text in ('First fixture line.', 'Second fixture line.', 'Tail fixture line.')]
        corrected = entries[:2]
        stats = {key: 0 for key in review.REVIEW_EDIT_COUNTERS}
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / 'reviewed.json')
            review.save_checkpoint(output, 1, 2, 2, 0, corrected, stats, corrected[-2:],
                                   [len(corrected)], [], review._entries_fingerprint(entries),
                                   execution_sha256=legacy)
            resumed = review._load_resume_state(output, 2, 2, 0, entries, [], stats,
                execution_sha256=canonical, legacy_execution_sha256=(legacy,))
            self.assertEqual(2, resumed[6], 'a genuine pre-PR checkpoint must resume at its offset')
            fresh = review._load_resume_state(output, 2, 2, 0, entries, [], stats,
                execution_sha256=canonical)
            self.assertEqual(0, fresh[6], 'the canonical digest alone must refuse the old checkpoint')
            changed_source = [{**row, 'text': row['text'] + ' edited'} for row in entries]
            self.assertIsNone(review.load_checkpoint(output, 2, 2, 0, changed_source,
                execution_sha256=canonical, legacy_execution_sha256=(legacy,)))
            self.assertIsNone(review.load_checkpoint(output, 2, 3, 0, entries,
                execution_sha256=canonical, legacy_execution_sha256=(legacy,)))
            other, other_config, other_primary, _, _ = self._case(
                base_url='https://other.invalid/v1')
            with patch.dict(os.environ, {'OPENAI_API_KEY': 'sk-synthetic'}, clear=False):
                other_legacy = other.get_legacy_review_fingerprint(
                    other_config, other_primary, params, args, object(), 'fixture')
            other_canonical = other.get_completed_review_fingerprint(
                other_config, other_primary, params, args, object(), 'fixture')
            self.assertNotEqual(legacy, other_legacy)
            self.assertIsNone(review.load_checkpoint(output, 2, 2, 0, entries,
                execution_sha256=other_canonical, legacy_execution_sha256=(other_legacy,)),
                'a changed effective profile must refuse the old checkpoint')
            review.save_checkpoint(output, 2, 2, 2, 0, entries, stats, entries[-2:],
                                   [len(entries)], [], review._entries_fingerprint(entries),
                                   execution_sha256=canonical)
            written = json.loads(Path(review._checkpoint_path(output)).read_text())
            self.assertEqual(canonical, written['execution_sha256'],
                             'future writes must use the canonical digest')


class ReceiptJsonAndFileSafetyTests(unittest.TestCase):
    def _sample_fact(self, output_path, digest):
        import completed_review_receipt as receipts
        return receipts.build_review_fact(
            str(output_path), str(output_path), digest, digest, 'a' * 64,
            {'aliases': None, 'voice': None},
            {key: 0 for key in receipts.REVIEW_SUMMARY_FIELDS},
            settings_fingerprint='b' * 64, entries_before=1, entries_after=1)

    def _nested_json_text(self, depth, kind):
        if kind == 'list':
            return '[' * depth + '1' + ']' * depth
        if kind == 'dict':
            return '{"a":' * depth + '1' + '}' * depth
        if depth == 1:
            return '{"version":1}'
        return '{"version":1,"extra":' + '[' * (depth - 1) + '1' + ']' * (depth - 1) + '}'

    def test_deep_nested_receipt_does_not_raise_recursion_error(self):
        import completed_review_receipt as receipts
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'annotated_script.json'
            entries = [{'speaker': 'ANN', 'text': 'Synthetic line.', 'instruct': ''}]
            output.write_text(json.dumps(entries), encoding='utf-8')
            digest = receipts.get_review_entries_fingerprint(entries)
            receipt_path = Path(receipts.get_review_receipt_path(str(output)))
            fact = self._sample_fact(output, digest)
            for kind in ('list', 'dict', 'receipt_extra'):
                deep = self._nested_json_text(1500, kind)
                with self.subTest(kind=kind):
                    receipt_path.write_text(deep, encoding='utf-8')
                    self.assertIsNone(receipts._read_receipt_unlocked(str(receipt_path)))
                    self.assertIsNone(receipts.load_review_receipt_document(str(output)))
                    self.assertIsNone(receipts.read_durable_review_fact(str(output), 'forward'))
                    matched, reason, identity = receipts.read_validated_completed_review(
                        str(output), str(output), digest, 'settings')
                    self.assertFalse(matched)
                    self.assertTrue(reason.startswith('completed-review receipt unavailable:'), reason)
                    self.assertIsNone(identity['output_sha256'])

                    receipts.invalidate_flat_review_receipt(str(output), direction='backward')
                    self.assertFalse(receipt_path.exists())

                    receipt_path.write_text(deep, encoding='utf-8')
                    receipts.save_completed_review_receipt(
                        str(output), str(output), digest, digest, 'settings')
                    self.assertTrue(receipts.get_completed_review_match(
                        str(output), str(output), digest, 'settings')[0])

                    receipt_path.write_text(deep, encoding='utf-8')
                    receipts.save_durable_review_fact(str(output), 'forward', fact)
                    self.assertIsNotNone(receipts.read_durable_review_fact(str(output), 'forward'))

                    receipt_path.write_text(deep, encoding='utf-8')
                    receipts.invalidate_flat_review_receipt(str(output), direction='forward')
                    self.assertFalse(receipt_path.exists())

    def test_deep_nested_output_script_does_not_raise_recursion_error(self):
        import completed_review_receipt as receipts
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'annotated_script.json'
            entries = [{'speaker': 'ANN', 'text': 'Synthetic line.', 'instruct': ''}]
            output.write_text(json.dumps(entries), encoding='utf-8')
            digest = receipts.get_review_entries_fingerprint(entries)
            receipts.save_completed_review_receipt(
                str(output), str(output), digest, digest, 'settings')
            for payload in (
                '[' * 1500 + '1' + ']' * 1500,
                '[{"text":"ok","nested":' + '[' * 1500 + '1' + ']' * 1500 + '}]',
            ):
                with self.subTest(prefix=payload[:12]):
                    output.write_text(payload, encoding='utf-8')
                    matched, reason, identity = receipts.read_validated_completed_review(
                        str(output), str(output), digest, 'settings')
                    self.assertFalse(matched)
                    self.assertTrue(reason.startswith('completed-review receipt unavailable:'), reason)
                    self.assertIsNone(identity['output_sha256'])

    def test_recursion_error_from_json_decoder_or_fingerprint_is_caught_on_all_runtimes(self):
        import completed_review_receipt as receipts
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'annotated_script.json'
            entries = [{'text': 'Synthetic line.'}]
            output.write_text(json.dumps(entries), encoding='utf-8')
            digest = receipts.get_review_entries_fingerprint(entries)
            receipts.save_completed_review_receipt(
                str(output), str(output), digest, digest, 'settings')
            receipt_path = receipts.get_review_receipt_path(str(output))
            with patch.object(receipts.json, 'loads', side_effect=RecursionError('decoder limit')):
                self.assertIsNone(receipts._read_receipt_unlocked(receipt_path))
                matched, reason, _identity = receipts.read_validated_completed_review(
                    str(output), str(output), digest, 'settings')
                self.assertFalse(matched)
                self.assertEqual('completed-review receipt unavailable: RecursionError', reason)
            with patch.object(receipts, 'get_review_entries_fingerprint',
                              side_effect=RecursionError('encoder limit')):
                matched, reason, _identity = receipts.read_validated_completed_review(
                    str(output), str(output), digest, 'settings')
                self.assertFalse(matched)
                self.assertEqual('completed-review receipt unavailable: RecursionError', reason)

    def test_depth_boundary_accepts_max_depth_and_rejects_one_deeper(self):
        import completed_review_receipt as receipts
        limit = receipts.MAX_RECEIPT_JSON_DEPTH
        self.assertFalse(receipts._is_json_nesting_exceeded(None, limit))
        self.assertFalse(receipts._is_json_nesting_exceeded(1, 0))
        self.assertFalse(receipts._is_json_nesting_exceeded({}, 1))
        self.assertTrue(receipts._is_json_nesting_exceeded({}, 0))
        self.assertFalse(receipts._is_json_nesting_exceeded([{}], 2))
        self.assertTrue(receipts._is_json_nesting_exceeded([{}], 1))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'annotated_script.json'
            receipt_path = Path(receipts.get_review_receipt_path(str(output)))
            for kind in ('dict', 'receipt_extra'):
                with self.subTest(kind=kind):
                    receipt_path.write_text(self._nested_json_text(limit, kind), encoding='utf-8')
                    self.assertIsInstance(receipts._read_receipt_unlocked(str(receipt_path)), dict)
                    receipt_path.write_text(self._nested_json_text(limit + 1, kind), encoding='utf-8')
                    self.assertIsNone(receipts._read_receipt_unlocked(str(receipt_path)))
            nested_ok = 1
            for _ in range(limit - 2):
                nested_ok = [nested_ok]
            entries_ok = [{'text': 'Boundary ok.', 'nested': nested_ok}]
            output.write_text(json.dumps(entries_ok), encoding='utf-8')
            digest_ok = receipts.get_review_entries_fingerprint(entries_ok)
            receipts.save_completed_review_receipt(
                str(output), str(output), digest_ok, digest_ok, 'settings')
            self.assertTrue(receipts.read_validated_completed_review(
                str(output), str(output), digest_ok, 'settings')[0])

            receipt_doc = json.loads(receipt_path.read_text(encoding='utf-8'))
            receipt_doc['extra'] = [nested_ok]
            receipt_path.write_text(json.dumps(receipt_doc), encoding='utf-8')
            self.assertTrue(receipts.read_validated_completed_review(
                str(output), str(output), digest_ok, 'settings')[0])
            receipt_doc['extra'] = [[nested_ok]]
            receipt_path.write_text(json.dumps(receipt_doc), encoding='utf-8')
            matched, reason, _identity = receipts.read_validated_completed_review(
                str(output), str(output), digest_ok, 'settings')
            self.assertFalse(matched)
            self.assertEqual('completed-review receipt unavailable: ValueError', reason)

            entries_deep = [{'text': 'Too deep.', 'nested': [nested_ok]}]
            output.write_text(json.dumps(entries_deep), encoding='utf-8')
            digest_deep = receipts.get_review_entries_fingerprint(entries_deep)
            receipts.save_completed_review_receipt(
                str(output), str(output), digest_deep, digest_deep, 'settings')
            matched, reason, _identity = receipts.read_validated_completed_review(
                str(output), str(output), digest_deep, 'settings')
            self.assertFalse(matched)
            self.assertEqual('completed-review receipt unavailable: ValueError', reason)

    def test_non_finite_json_constants_and_utf8_bom_rejected_consistently(self):
        import completed_review_receipt as receipts
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'annotated_script.json'
            entries = [{'text': 'Finite line.'}]
            output.write_text(json.dumps(entries), encoding='utf-8')
            digest = receipts.get_review_entries_fingerprint(entries)
            receipts.save_completed_review_receipt(
                str(output), str(output), digest, digest, 'settings')
            receipt_path = Path(receipts.get_review_receipt_path(str(output)))
            valid_receipt_bytes = receipt_path.read_bytes()
            valid_receipt = json.loads(valid_receipt_bytes.decode('utf-8'))

            for token in ('NaN', 'Infinity', '-Infinity', '1e309', '-1e309'):
                with self.subTest(receipt_constant=token):
                    corrupt = json.dumps(valid_receipt)[:-1] + f', "bad": {token}}}'
                    receipt_path.write_text(corrupt, encoding='utf-8')
                    self.assertIsNone(receipts._read_receipt_unlocked(str(receipt_path)))
                    matched, reason, _identity = receipts.read_validated_completed_review(
                        str(output), str(output), digest, 'settings')
                    self.assertFalse(matched)
                    self.assertEqual('completed-review receipt unavailable: ValueError', reason)

            receipt_path.write_bytes(valid_receipt_bytes)
            for token in ('NaN', 'Infinity', '-Infinity', '1e309', '-1e309'):
                with self.subTest(output_constant=token):
                    output.write_text(f'[{{"text": "bad", "score": {token}}}]', encoding='utf-8')
                    matched, reason, _identity = receipts.read_validated_completed_review(
                        str(output), str(output), digest, 'settings')
                    self.assertFalse(matched)
                    self.assertEqual('completed-review receipt unavailable: ValueError', reason)

            finite_entries = [{'text': 'Finite line.', 'score': 0.5}]
            output.write_text(json.dumps(finite_entries), encoding='utf-8')
            finite_digest = receipts.get_review_entries_fingerprint(finite_entries)
            receipts.save_completed_review_receipt(
                str(output), str(output), finite_digest, finite_digest, 'settings')
            finite_receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
            finite_receipt['score'] = 0.5
            receipt_path.write_text(json.dumps(finite_receipt), encoding='utf-8')
            loaded_finite = receipts._read_receipt_unlocked(str(receipt_path))
            self.assertIsInstance(loaded_finite, dict)
            self.assertEqual(0.5, loaded_finite['score'])
            self.assertTrue(receipts.read_validated_completed_review(
                str(output), str(output), finite_digest, 'settings')[0])

            output.write_text(json.dumps(entries), encoding='utf-8')
            receipt_path.write_bytes(b'\xef\xbb\xbf' + valid_receipt_bytes)
            self.assertIsNone(receipts._read_receipt_unlocked(str(receipt_path)))
            matched, reason, _identity = receipts.read_validated_completed_review(
                str(output), str(output), digest, 'settings')
            self.assertFalse(matched)
            self.assertEqual('completed-review receipt unavailable: JSONDecodeError', reason)

            receipt_path.write_bytes(valid_receipt_bytes)
            output.write_bytes(b'\xef\xbb\xbf' + json.dumps(entries).encode('utf-8'))
            matched, reason, _identity = receipts.read_validated_completed_review(
                str(output), str(output), digest, 'settings')
            self.assertFalse(matched)
            self.assertEqual('completed-review receipt unavailable: JSONDecodeError', reason)

    def test_refuses_symlinks_fifos_directories_and_oversized_files(self):
        import completed_review_receipt as receipts
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / 'book.json'
            entries = [{'text': 'Regular file.'}]
            output.write_text(json.dumps(entries), encoding='utf-8')
            digest = receipts.get_review_entries_fingerprint(entries)
            receipts.save_completed_review_receipt(
                str(output), str(output), digest, digest, 'settings')
            receipt_path = Path(receipts.get_review_receipt_path(str(output)))
            valid_receipt_bytes = receipt_path.read_bytes()
            valid_output_bytes = output.read_bytes()

            # Directory at receipt path (must reject via lstat before os.open)
            receipt_path.unlink()
            receipt_path.mkdir()
            with patch.object(receipts.os, 'open',
                              side_effect=AssertionError('must reject non-regular before os.open')):
                self.assertIsNone(receipts._read_receipt_unlocked(str(receipt_path)))
                self.assertFalse(receipts.read_validated_completed_review(
                    str(output), str(output), digest, 'settings')[0])
            receipt_path.rmdir()
            receipt_path.write_bytes(valid_receipt_bytes)

            # Symlink at receipt leaf and output leaf; symlinked parent directory still works
            outside_receipt = root / 'outside_receipt.json'
            outside_receipt.write_bytes(valid_receipt_bytes)
            outside_output = root / 'outside_book.json'
            outside_output.write_bytes(valid_output_bytes)
            symlink_supported = True
            try:
                receipt_path.unlink()
                receipt_path.symlink_to(outside_receipt)
            except (OSError, NotImplementedError):
                symlink_supported = False
                receipt_path.write_bytes(valid_receipt_bytes)
            if symlink_supported:
                self.assertIsNone(receipts._read_receipt_unlocked(str(receipt_path)))
                self.assertFalse(receipts.read_validated_completed_review(
                    str(output), str(output), digest, 'settings')[0])
                win_os = SimpleNamespace(**{
                    k: v for k, v in os.__dict__.items()
                    if k not in ('O_NOFOLLOW', 'O_NONBLOCK', 'O_BINARY')
                })
                win_os.open = lambda *a, **k: (_ for _ in ()).throw(
                    AssertionError('must reject symlink before os.open'))
                with patch.object(receipts, 'os', win_os):
                    self.assertIsNone(receipts._read_receipt_unlocked(str(receipt_path)))
                receipts.invalidate_flat_review_receipt(str(output), direction='backward')
                self.assertFalse(receipt_path.is_symlink())
                self.assertTrue(outside_receipt.exists())

                linked_output = root / 'linked_book.json'
                linked_output.symlink_to(outside_output)
                linked_receipt = Path(receipts.get_review_receipt_path(str(linked_output)))
                linked_receipt.write_bytes(json.dumps({
                    **json.loads(valid_receipt_bytes.decode('utf-8')),
                    'input_path': str(linked_output), 'output_path': str(linked_output),
                }).encode('utf-8'))
                self.assertFalse(receipts.read_validated_completed_review(
                    str(linked_output), str(linked_output), digest, 'settings')[0])

                real_dir = root / 'real_dir'
                real_dir.mkdir()
                alias_dir = root / 'alias_dir'
                alias_dir.symlink_to(real_dir, target_is_directory=True)
                aliased_output = alias_dir / 'book.json'
                aliased_output.write_bytes(valid_output_bytes)
                receipts.save_completed_review_receipt(
                    str(aliased_output), str(aliased_output), digest, digest, 'settings')
                self.assertTrue(receipts.read_validated_completed_review(
                    str(aliased_output), str(aliased_output), digest, 'settings')[0])
                receipt_path.write_bytes(valid_receipt_bytes)

            # Real FIFO on POSIX does not block
            if hasattr(os, 'mkfifo'):
                receipt_path.unlink()
                os.mkfifo(receipt_path)
                self.assertIsNone(receipts._read_receipt_unlocked(str(receipt_path)))
                self.assertFalse(receipts.read_validated_completed_review(
                    str(output), str(output), digest, 'settings')[0])
                receipts.invalidate_flat_review_receipt(str(output), direction='backward')
                self.assertFalse(receipt_path.exists())
                receipt_path.write_bytes(valid_receipt_bytes)

            # Portable TOCTOU fstat non-regular guard and fd cleanup on fdopen error
            real_fstat = os.fstat
            def fake_fifo_fstat(fd):
                info = real_fstat(fd)
                return os.stat_result((stat.S_IFIFO | 0o600, *info[1:]))
            with patch.object(receipts.os, 'fstat', side_effect=fake_fifo_fstat):
                self.assertIsNone(receipts._read_receipt_unlocked(str(receipt_path)))

            seen_flags = []
            real_open = os.open
            def spy_open(path, flags, *args, **kwargs):
                seen_flags.append(flags)
                return real_open(path, flags, *args, **kwargs)
            with patch.object(receipts.os, 'open', side_effect=spy_open):
                self.assertIsInstance(receipts._read_receipt_unlocked(str(receipt_path)), dict)
            self.assertEqual(1, len(seen_flags))
            for attr in ('O_NOFOLLOW', 'O_NONBLOCK', 'O_BINARY'):
                if hasattr(os, attr):
                    self.assertTrue(seen_flags[0] & getattr(os, attr), attr)

            bin_flags = []
            win_bin_os = SimpleNamespace(**{**os.__dict__, 'O_BINARY': 0x8000})
            win_bin_os.open = lambda p, fl, *a, **k: (bin_flags.append(fl), real_open(p, os.O_RDONLY))[1]
            with patch.object(receipts, 'os', win_bin_os):
                self.assertIsInstance(receipts._read_receipt_unlocked(str(receipt_path)), dict)
            self.assertEqual(1, len(bin_flags))
            self.assertTrue(bin_flags[0] & 0x8000)

            def fake_swapped_ino_fstat(fd):
                info = real_fstat(fd)
                return os.stat_result((info.st_mode, info.st_ino + 1, *info[2:]))
            with patch.object(receipts.os, 'fstat', side_effect=fake_swapped_ino_fstat):
                self.assertIsNone(receipts._read_receipt_unlocked(str(receipt_path)))
                matched, reason, _identity = receipts.read_validated_completed_review(
                    str(output), str(output), digest, 'settings')
                self.assertFalse(matched)
                self.assertEqual('completed-review receipt unavailable: ValueError', reason)

            def fake_swapped_dev_fstat(fd):
                info = real_fstat(fd)
                return os.stat_result((info.st_mode, info.st_ino, info.st_dev + 1, *info[3:]))
            with patch.object(receipts.os, 'fstat', side_effect=fake_swapped_dev_fstat):
                self.assertIsNone(receipts._read_receipt_unlocked(str(receipt_path)))
                matched, reason, _identity = receipts.read_validated_completed_review(
                    str(output), str(output), digest, 'settings')
                self.assertFalse(matched)
                self.assertEqual('completed-review receipt unavailable: ValueError', reason)

            def fake_half_zero_ino_fstat(fd):
                info = real_fstat(fd)
                return os.stat_result((info.st_mode, 0, *info[2:]))
            with patch.object(receipts.os, 'fstat', side_effect=fake_half_zero_ino_fstat):
                self.assertIsNone(receipts._read_receipt_unlocked(str(receipt_path)))

            closed_fds = []
            real_close = os.close
            def spy_close(fd):
                closed_fds.append(fd)
                return real_close(fd)
            with patch.object(receipts.os, 'fdopen', side_effect=OSError('fdopen failed')), \
                    patch.object(receipts.os, 'close', side_effect=spy_close):
                self.assertIsNone(receipts._read_receipt_unlocked(str(receipt_path)))
            self.assertEqual(1, len(closed_fds))

            # Exact size boundary and growing-file read guard for both receipt and output
            receipt_size = len(valid_receipt_bytes)
            with patch.object(receipts, 'MAX_RECEIPT_BYTES', receipt_size):
                self.assertIsInstance(receipts._read_receipt_unlocked(str(receipt_path)), dict)
                self.assertTrue(receipts.read_validated_completed_review(
                    str(output), str(output), digest, 'settings')[0])
            with patch.object(receipts, 'MAX_RECEIPT_BYTES', receipt_size - 1):
                real_fdopen = os.fdopen
                class _NoReadStream:
                    def __init__(self, inner):
                        self._inner = inner
                    def __enter__(self):
                        return self
                    def __exit__(self, *exc):
                        return self._inner.__exit__(*exc)
                    def fileno(self):
                        return self._inner.fileno()
                    def read(self, *args, **kwargs):
                        raise AssertionError('must reject oversized file before read')
                with patch.object(receipts.os, 'fdopen',
                                  side_effect=lambda fd, mode='rb', *a, **k: _NoReadStream(real_fdopen(fd, mode, *a, **k))):
                    self.assertIsNone(receipts._read_receipt_unlocked(str(receipt_path)))
                matched, reason, _identity = receipts.read_validated_completed_review(
                    str(output), str(output), digest, 'settings')
                self.assertFalse(matched)
                self.assertEqual('completed-review receipt unavailable: ValueError', reason)

            output_size = len(valid_output_bytes)
            with patch.object(receipts, 'MAX_REVIEW_OUTPUT_BYTES', output_size):
                self.assertTrue(receipts.read_validated_completed_review(
                    str(output), str(output), digest, 'settings')[0])
            with patch.object(receipts, 'MAX_REVIEW_OUTPUT_BYTES', output_size - 1):
                matched, reason, _identity = receipts.read_validated_completed_review(
                    str(output), str(output), digest, 'settings')
                self.assertFalse(matched)
                self.assertEqual('completed-review receipt unavailable: ValueError', reason)

            def fake_small_fstat(fd):
                info = real_fstat(fd)
                return os.stat_result((*info[:6], 0, *info[7:]))
            seen_read_sizes = []
            real_fdopen = os.fdopen
            class _SpyReadStream:
                def __init__(self, inner):
                    self._inner = inner
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    return self._inner.__exit__(*exc)
                def fileno(self):
                    return self._inner.fileno()
                def read(self, size=-1):
                    seen_read_sizes.append(size)
                    return self._inner.read(size)
            receipt_path.write_bytes(valid_receipt_bytes + b' ')
            with patch.object(receipts, 'MAX_RECEIPT_BYTES', receipt_size), \
                    patch.object(receipts.os, 'fstat', side_effect=fake_small_fstat), \
                    patch.object(receipts.os, 'fdopen',
                                 side_effect=lambda fd, mode='rb', *a, **k: _SpyReadStream(real_fdopen(fd, mode, *a, **k))):
                self.assertIsNone(receipts._read_receipt_unlocked(str(receipt_path)))
            self.assertEqual([receipt_size + 1], seen_read_sizes)
            receipt_path.write_bytes(valid_receipt_bytes)

    def test_malformed_paths_unhashable_fingerprint_and_non_mutating_save_durable_fact(self):
        import completed_review_receipt as receipts
        self.assertFalse(receipts._receipt_path_matches('', os.getcwd()))
        self.assertFalse(receipts._receipt_path_matches(os.getcwd(), ''))
        self.assertFalse(receipts._receipt_path_matches('book\x00.json', 'book\x00.json'))
        self.assertIsNone(receipts._absolute_string_path('/tmp/book\x00.json'))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'book.json'
            entries = [{'text': 'Line.'}]
            output.write_text(json.dumps(entries), encoding='utf-8')
            digest = receipts.get_review_entries_fingerprint(entries)
            receipts.save_completed_review_receipt(
                str(output), str(output), digest, digest, 'settings')
            receipt_path = Path(receipts.get_review_receipt_path(str(output)))
            valid = json.loads(receipt_path.read_text(encoding='utf-8'))

            for bad_fp, query_fp in ((['unhashable'], 'settings'), (None, None)):
                with self.subTest(bad_fp=bad_fp, query_fp=query_fp):
                    receipt_path.write_text(json.dumps({**valid, 'fingerprint': bad_fp}), encoding='utf-8')
                    matched, reason, _identity = receipts.read_validated_completed_review(
                        str(output), str(output), digest, query_fp)
                    self.assertFalse(matched)
                    self.assertEqual('completed-review settings changed', reason)

            receipt_path.write_text(json.dumps(valid), encoding='utf-8')
            fact = self._sample_fact(output, digest)
            caller_facts = {'existing': {'kept': True}}
            top_level = {'version': 1, 'facts': caller_facts}
            receipts.save_durable_review_fact(str(output), 'forward', fact, top_level=top_level)
            self.assertEqual({'existing': {'kept': True}}, caller_facts)

            receipt_path.write_text(json.dumps({'version': 1, 'facts': ['bad']}), encoding='utf-8')
            receipts.save_durable_review_fact(str(output), 'forward', fact)
            self.assertIsNotNone(receipts.read_durable_review_fact(str(output), 'forward'))

            with patch.object(receipts, '_read_receipt_unlocked',
                              side_effect=AssertionError('forward invalidation must not read receipt')):
                receipts.invalidate_flat_review_receipt(str(output), direction='forward')
            self.assertFalse(receipt_path.exists())


class ReceiptDepthPropertyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / 'book.json'
        entries = [{'text': 'Synthetic property line.'}]
        self.output.write_text(json.dumps(entries), encoding='utf-8')
        import completed_review_receipt as receipts
        self.digest = receipts.get_review_entries_fingerprint(entries)
        self.receipt_path = Path(receipts.get_review_receipt_path(str(self.output)))

    def test_hypothesis_profile_active(self):
        self.assertIsNotNone(_hypothesis_profile.ACTIVE_SETTINGS)

    @given(
        depth=st.integers(min_value=1, max_value=1600),
        kind=st.sampled_from(('list', 'dict', 'receipt_extra')),
    )
    @example(depth=100, kind='receipt_extra')
    @example(depth=101, kind='receipt_extra')
    @example(depth=1500, kind='list')
    @example(depth=1500, kind='dict')
    @example(depth=1500, kind='receipt_extra')
    def test_receipt_readers_enforce_depth_bound_without_recursion_error(self, depth, kind):
        import completed_review_receipt as receipts
        if kind == 'list':
            payload = '[' * depth + '1' + ']' * depth
        elif kind == 'dict':
            payload = '{"a":' * depth + '1' + '}' * depth
        elif depth == 1:
            payload = '{"version":1}'
        else:
            payload = '{"version":1,"extra":' + '[' * (depth - 1) + '1' + ']' * (depth - 1) + '}'
        self.receipt_path.write_text(payload, encoding='utf-8')
        loaded = receipts._read_receipt_unlocked(str(self.receipt_path))
        limit = getattr(receipts, 'MAX_RECEIPT_JSON_DEPTH', 100)
        if depth > limit or kind == 'list':
            self.assertIsNone(loaded)
        else:
            self.assertIsInstance(loaded, dict)
        matched, _reason, _identity = receipts.read_validated_completed_review(
            str(self.output), str(self.output), self.digest, 'settings')
        self.assertFalse(matched)
