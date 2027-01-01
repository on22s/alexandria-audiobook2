"""Admission-driven run-spec receipt architecture regressions."""
import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import core
import run_spec_receipt
import three_pass_generate
import three_pass_run_spec
from fastapi import HTTPException
from generate_script import LLMGenParams
from routers import script
from tests.test_script_recovery import ATTESTED, SOURCE, _long_source, _write_fingerprinted_attribute_run
from utils import atomic_json_write
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY

_SAFE_LLM_KEY_CHANGES = (
    ('model_name', 'fixture-model', 'other-model'),
    ('base_url', 'http://localhost:1234/v1', 'http://localhost:2345/v1'),
    ('context_length', 8192, 16384),
    ('max_output_tokens', 2048, 4096),
    ('max_input_tokens', 4096, 6144),
    ('transport', 'http', 'manual'),
    ('reasoning_effort', 'low', 'high'),
    ('structured_output', 'auto', 'off'),
    ('retry_initial_delay_seconds', 1.5, 3.0),
    ('retry_multiplier', 2.0, 3.0),
    ('retry_max_delay_seconds', 30.0, 60.0),
    ('retry_jitter', 0.2, 0.5),
    ('api_retry_limit', 2, 4),
    ('on_api_exhaustion', 'fail', 'pause'),
    ('llm_mode', 'local', 'remote'),
)
_RETRY_KEY_BOUNDARIES = (
    ('api_retry_limit', (None, 0, 2)),
    ('retry_initial_delay_seconds', (0, 1, 2.5)),
    ('retry_multiplier', (1, 2, 3.5)),
    ('retry_max_delay_seconds', (0, 30, 60)),
    ('retry_jitter', (0, 0.2, 0.5)),
)
_RETRY_RESUME_CHANGES = (
    ('api_retry_limit', 2, 4),
    ('retry_initial_delay_seconds', 1.5, 3.0),
    ('retry_multiplier', 2.0, 3.0),
    ('retry_max_delay_seconds', 30.0, 60.0),
    ('retry_jitter', 0.2, 0.5),
    ('on_api_exhaustion', 'fail', 'pause'),
)
_ABSENT = object()


class RunSpecReceiptTests(unittest.TestCase):
    def _fixture(self):
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        path = _write_fingerprinted_attribute_run(str(root), _long_source(ATTESTED), [
            {'type': 'SPOKEN', 'text': 'Where is he?'},
            {'type': 'NARRATOR', 'text': 'asked Holmes. Watson watched the door.'},
            {'type': 'SPOKEN', 'text': 'Gone,'},
        ])
        states = dict(core.process_state)
        for value in states.values():
            value['running'] = False
        patches = [
            patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPT_PATH', path),
            patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', str(root)),
            patch_family(SCRIPT_ROUTER_FAMILY, 'CONFIG_PATH', str(root / 'config.json')),
            patch_family(SCRIPT_ROUTER_FAMILY, 'process_state', states),
            patch.object(core, 'process_state', states),
        ]
        for item in patches:
            item.__enter__()
        self.addCleanup(tmp.cleanup)
        for item in reversed(patches):
            self.addCleanup(item.__exit__, None, None, None)
        return root, path

    def test_secondary_provider_digest_binds_effective_failover_policy(self):
        primary = {'model_name': 'primary'}
        secondary = {'model_name': 'secondary'}
        digest = three_pass_run_spec.get_provider_request_digest(primary, secondary)
        self.assertEqual(digest, three_pass_run_spec.get_provider_request_digest(
            primary, dict(secondary, structured_output='auto', api_retry_limit=None,
                          retry_initial_delay_seconds=1.0, retry_multiplier=2.0,
                          retry_max_delay_seconds=30.0, retry_jitter=0.2)))
        zero_digest = three_pass_run_spec.get_provider_request_digest(
            primary, dict(secondary, retry_initial_delay_seconds=0, retry_jitter=0))
        self.assertNotEqual(digest, zero_digest)
        self.assertEqual(zero_digest, three_pass_run_spec.get_provider_request_digest(
            primary, dict(secondary, retry_initial_delay_seconds=-0.0, retry_jitter=-0.0)))
        for changes in ({'structured_output': 'off'}, {'api_retry_limit': 0},
                        {'api_retry_limit': 2}, {'retry_multiplier': 3},
                        {'on_api_exhaustion': 'pause'}):
            with self.subTest(changes=changes):
                self.assertNotEqual(digest, three_pass_run_spec.get_provider_request_digest(
                    primary, dict(secondary, **changes)))

    def test_receipt_spec_matches_shared_resolver_and_survives_config_change(self):
        root, path = self._fixture()
        receipt = script.run_spec_receipt.load_receipt(str(root))
        self.assertIn('spec', receipt)
        self.assertTrue(receipt['spec']['prompts'])
        self.assertTrue(receipt['spec']['params'])
        state = json.loads((root / 'state.json').read_text(encoding='utf-8'))
        book = state['input_file_path']
        prepared, _ = script.get_prepared_source(
            book, state['script_generation_options']['strip_front_matter'], owning_root=str(root))
        recomputed = script.resolve_authoritative_run_spec(
            prepared, book, state['script_generation_options'],
            state['script_generation_selection'], state['script_generation_run_id'])
        self.assertEqual(receipt['spec'], recomputed['spec'])
        self.assertEqual(receipt['fingerprint'], recomputed['fingerprint'])
        config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
        config['llm']['model_name'] = 'changed-model'
        (root / 'config.json').write_text(json.dumps(config), encoding='utf-8')
        self.assertEqual(receipt['fingerprint'],
                         script.run_spec_receipt.load_receipt(str(root))['fingerprint'])

    def test_admission_passes_receipt_seam_and_worker_uses_its_identity(self):
        import asyncio
        import tempfile as tempfile_module
        from unittest.mock import MagicMock

        with tempfile_module.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'book.txt'
            source.write_text(SOURCE, encoding='utf-8')
            atomic_json_write({'input_file_path': str(source),
                               'script_generation_input_file': str(source)},
                              root / 'state.json')
            scheduled = []
            patches = [
                patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', tmp),
                patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPT_PATH', str(root / 'annotated_script.json')),
                patch_family(SCRIPT_ROUTER_FAMILY, 'CONFIG_PATH', str(root / 'config.json')),
                patch_family(SCRIPT_ROUTER_FAMILY, 'check_global_gpu_lock'),
                patch_family(SCRIPT_ROUTER_FAMILY, 'get_active_reasoning_effort', return_value=None),
                patch_family(SCRIPT_ROUTER_FAMILY, 'reserve_background_task', return_value='claim-1'),
                patch_family(SCRIPT_ROUTER_FAMILY, 'register_claimed_background_task',
                             side_effect=lambda *args, **kwargs: scheduled.append(args)),
                patch.object(core, 'process_state', {'script': {'running': False}}),
                patch.object(core, '_task_claims', {'script': {'id': 'claim-1', 'phase': 'pending'}}),
                patch.object(core, '_gpu_leases', {}),
                patch.object(core, 'acquire_gpu_lock', return_value=None),
            ]
            for item in patches:
                item.__enter__()
            try:
                script.start_script_generation(
                    script.BackgroundTasks(), str(source), None)
            finally:
                for item in reversed(patches):
                    item.__exit__(None, None, None)
            self.assertEqual(1, len(scheduled))
            command = scheduled[0][4]
            self.assertIn('--run-spec-receipt', command)
            self.assertIn('--run-spec-digest', command)
            receipt = script.run_spec_receipt.load_receipt(tmp)
            self.assertEqual(receipt['sha256'],
                             command[command.index('--run-spec-digest') + 1])
            self.assertEqual(receipt['fingerprint']['source_sha256'],
                             hashlib.sha256(SOURCE.encode('utf-8')).hexdigest())

    def test_receipt_mutation_is_bounded_and_preserves_all_artifacts(self):
        root, path = self._fixture()
        receipt_path = Path(script.run_spec_receipt.receipt_path(str(root)))
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        receipt['spec']['chunk_size'] = 7
        receipt_path.write_text(json.dumps(receipt), encoding='utf-8')
        checkpoint = Path(script.three_pass_checkpoint_path(path))
        manifest = Path(script.three_pass_manifest_path(path))
        before = (checkpoint.read_bytes(), manifest.read_bytes(), receipt_path.read_bytes())
        with self.assertRaises(HTTPException) as raised:
            script.apply_manual_recovery(
                [{'n': 0, 'speaker': 'HOLMES'},
                 {'n': 1, 'speaker': 'NARRATOR'},
                 {'n': 2, 'speaker': 'WATSON'}], 'manual')
        self.assertEqual(409, raised.exception.status_code)
        self.assertEqual(before, (checkpoint.read_bytes(), manifest.read_bytes(),
                                  receipt_path.read_bytes()))

    def test_before_replace_guard_refuses_live_selection_change(self):
        root, path = self._fixture()
        checkpoint = Path(script.three_pass_checkpoint_path(path))
        manifest = Path(script.three_pass_manifest_path(path))
        receipt_path = Path(script.run_spec_receipt.receipt_path(str(root)))
        before = (checkpoint.read_bytes(), manifest.read_bytes(), receipt_path.read_bytes())
        state_path = root / 'state.json'
        original_publish = script.apply_book_state_locked
        entered = []

        def racing_publish(data_dir, replacements, removals, **kwargs):
            entered.append(True)
            state = json.loads(state_path.read_text(encoding='utf-8'))
            state['book_generation'] = 'raced-generation'
            atomic_json_write(state, state_path)
            callback = kwargs.get('before_replace')
            if callback is not None:
                callback()
            return original_publish(data_dir, replacements, removals, **kwargs)

        state = json.loads(state_path.read_text(encoding='utf-8'))
        receipt = script.run_spec_receipt.load_receipt(str(root))
        snapshot = {'receipt_sha256': receipt['sha256'],
                    'book_generation': state.get('book_generation'),
                    'source_path': state.get('input_file_path'),
                    'selection': state.get('script_generation_selection')}
        with patch_family(SCRIPT_ROUTER_FAMILY, 'apply_book_state_locked', side_effect=racing_publish):
            with self.assertRaises(HTTPException) as raised:
                script.apply_manual_recovery(
                    [{'n': 0, 'speaker': 'HOLMES'},
                     {'n': 1, 'speaker': 'NARRATOR'},
                     {'n': 2, 'speaker': 'WATSON'}], 'manual',
                    admission_snapshot=snapshot)
        self.assertEqual(409, raised.exception.status_code)
        self.assertEqual([True], entered)
        self.assertEqual(before, (checkpoint.read_bytes(), manifest.read_bytes(),
                                  receipt_path.read_bytes()))

    def _build_profile_receipt(self, profile, *, run_id='a' * 32):
        """Build a signed receipt holding `params` fixed so only `llm_profile` varies."""
        source_sha = hashlib.sha256(SOURCE.encode('utf-8')).hexdigest()
        prepared_sha = hashlib.sha256(SOURCE.encode('utf-8')).hexdigest()
        options = {'strip_front_matter': False}
        resolved = three_pass_run_spec.canonical_spec(
            prepared_text=SOURCE,
            model_name='fixture-model',
            chunk_size=3000,
            params=LLMGenParams(),
            options=options,
            settings={'chunk_size': 3000},
            llm_profile=profile,
            source_path='book.txt',
            source_sha256=source_sha,
            book_token='book-token',
            run_id=run_id,
        )
        receipt = run_spec_receipt.build_receipt(
            book_token='book-token',
            source_path='book.txt',
            source_sha256=source_sha,
            prepared_sha256=prepared_sha,
            options=options,
            settings={'digest': three_pass_run_spec.spec_digest(resolved['spec']),
                      'chunk_size': 3000},
            fingerprint=resolved['fingerprint'],
            chunk_count=resolved['chunk_count'],
            run_id=run_id,
            spec=resolved['spec'],
        )
        return resolved, receipt

    def _verify_profile_receipt(self, receipt, candidate_resolved):
        return run_spec_receipt.get_receipt_mismatch(
            receipt,
            book_token=receipt['book_token'],
            source_path='book.txt',
            source_sha256=receipt['source_sha256'],
            prepared_sha256=receipt['prepared_text_sha256'],
            options=receipt['options'],
            fingerprint=candidate_resolved['fingerprint'],
            chunk_count=candidate_resolved['chunk_count'],
            spec=candidate_resolved['spec'],
        )

    def test_receipt_binds_every_safe_llm_profile_key_and_rejects_drift(self):
        base_profile = {key: value for key, value, _ in _SAFE_LLM_KEY_CHANGES}
        base_profile.update(
            api_key='SYNTHETIC-SECRET',
            provider_headers={'X-Fixture': 'SYNTHETIC-HEADER'},
            provider_extra_body={'fixture_flag': True},
            unrelated_note='ignored',
        )
        expected_base = {key: value for key, value, _ in _SAFE_LLM_KEY_CHANGES}
        base_resolved, base_receipt = self._build_profile_receipt(base_profile)
        with tempfile.TemporaryDirectory() as tmp:
            receipt_file = Path(tmp) / run_spec_receipt.RECEIPT_NAME
            raw = run_spec_receipt.receipt_bytes(base_receipt)
            receipt_file.write_bytes(raw)
            self.assertNotIn(b'SYNTHETIC-SECRET', raw)
            self.assertNotIn(b'SYNTHETIC-HEADER', raw)
            self.assertNotIn(b'fixture_flag', raw)
            loaded = run_spec_receipt.load_receipt_file(receipt_file)
            self.assertEqual(expected_base, loaded['spec'].get('llm_profile', _ABSENT))
            self.assertIsNone(self._verify_profile_receipt(loaded, base_resolved))
            self.assertIsNone(run_spec_receipt.get_attempt_inputs_mismatch(loaded, base_receipt))
            base_binding = {run_spec_receipt.CHECKPOINT_DIGEST:
                            run_spec_receipt.get_checkpoint_spec_digest(loaded)}
            self.assertTrue(three_pass_generate.is_checkpoint_bound_to_spec(base_binding, loaded))
            rebound = run_spec_receipt.rebind_attempt(loaded, 'b' * 32)
            self.assertEqual(expected_base, rebound['spec'].get('llm_profile', _ABSENT))
            self.assertEqual(run_spec_receipt.get_checkpoint_spec_digest(loaded),
                             run_spec_receipt.get_checkpoint_spec_digest(rebound))

            base_spec_digest = three_pass_run_spec.spec_digest(loaded['spec'])
            for key, old_value, new_value in _SAFE_LLM_KEY_CHANGES:
                with self.subTest(key=key, mode='change'):
                    changed_resolved, changed_receipt = self._build_profile_receipt(
                        dict(base_profile, **{key: new_value}))
                    changed_path = Path(tmp) / f'{key}.json'
                    changed_path.write_bytes(run_spec_receipt.receipt_bytes(changed_receipt))
                    reloaded = run_spec_receipt.load_receipt_file(changed_path)
                    self.assertEqual(new_value, reloaded['spec'].get('llm_profile', {}).get(key, _ABSENT))
                    self.assertNotEqual(base_spec_digest,
                                        three_pass_run_spec.spec_digest(reloaded['spec']))
                    self.assertNotEqual(loaded['sha256'], reloaded['sha256'])
                    self.assertNotEqual(run_spec_receipt.get_checkpoint_spec_digest(loaded),
                                        run_spec_receipt.get_checkpoint_spec_digest(reloaded))
                    self.assertFalse(three_pass_generate.is_checkpoint_bound_to_spec(
                        base_binding, reloaded))
                    mismatch = self._verify_profile_receipt(loaded, changed_resolved)
                    self.assertIsNotNone(mismatch)
                    self.assertEqual('spec', mismatch['field'])
                    self.assertEqual(old_value, mismatch['expected'].get('llm_profile', {}).get(key, _ABSENT))
                    self.assertEqual(new_value, mismatch['found'].get('llm_profile', {}).get(key, _ABSENT))
                    attempt_mismatch = run_spec_receipt.get_attempt_inputs_mismatch(
                        loaded, reloaded)
                    self.assertIsNotNone(attempt_mismatch)
                    self.assertEqual('spec', attempt_mismatch['field'])
                    self.assertEqual(old_value, attempt_mismatch['expected'].get('llm_profile', {}).get(key, _ABSENT))
                    self.assertEqual(new_value, attempt_mismatch['found'].get('llm_profile', {}).get(key, _ABSENT))

                with self.subTest(key=key, mode='omit'):
                    omitted_profile = {k: v for k, v in base_profile.items() if k != key}
                    omitted_resolved, omitted_receipt = self._build_profile_receipt(omitted_profile)
                    self.assertNotIn(key, omitted_resolved['spec']['llm_profile'])
                    self.assertNotEqual(base_spec_digest,
                                        three_pass_run_spec.spec_digest(omitted_resolved['spec']))
                    self.assertNotEqual(loaded['sha256'], omitted_receipt['sha256'])
                    mismatch = self._verify_profile_receipt(loaded, omitted_resolved)
                    self.assertIsNotNone(mismatch)
                    self.assertEqual('spec', mismatch['field'])
                    self.assertIn(key, mismatch['expected']['llm_profile'])
                    self.assertNotIn(key, mismatch['found']['llm_profile'])

            # base_url redacts userinfo and hashes query strings so secrets never persist.
            url_a = 'http://fixture-user:SYNTHETIC-PASS@localhost:1234/v1?api_key=SYNTHETIC-Q1'
            url_b = 'http://fixture-user:SYNTHETIC-PASS@localhost:1234/v1?api_key=SYNTHETIC-Q2'
            resolved_a, receipt_a = self._build_profile_receipt(dict(base_profile, base_url=url_a))
            resolved_b, receipt_b = self._build_profile_receipt(dict(base_profile, base_url=url_b))
            bytes_a = run_spec_receipt.receipt_bytes(receipt_a)
            for secret in (b'fixture-user', b'SYNTHETIC-PASS', b'SYNTHETIC-Q1'):
                self.assertNotIn(secret, bytes_a)
            self.assertIn('#query-sha256=', resolved_a['spec']['llm_profile']['base_url'])
            self.assertNotEqual(receipt_a['sha256'], receipt_b['sha256'])
            query_mismatch = self._verify_profile_receipt(receipt_a, resolved_b)
            self.assertIsNotNone(query_mismatch)
            self.assertEqual('spec', query_mismatch['field'])

            # Editing a bound retry value without re-signing breaks the receipt seal.
            tampered = copy.deepcopy(loaded)
            tampered['spec']['llm_profile']['retry_jitter'] = 0.9
            tampered_path = Path(tmp) / 'tampered.json'
            tampered_path.write_text(json.dumps(tampered), encoding='utf-8')
            with self.assertRaises(ValueError):
                run_spec_receipt.load_receipt_file(tampered_path)
            seal_mismatch = self._verify_profile_receipt(tampered, base_resolved)
            self.assertIsNotNone(seal_mismatch)
            self.assertEqual('receipt.sha256', seal_mismatch['field'])

    def test_retry_key_boundary_values_and_omission_change_receipt(self):
        base_profile = {key: value for key, value, _ in _SAFE_LLM_KEY_CHANGES}
        _, baseline_receipt = self._build_profile_receipt(base_profile)
        with_noise = dict(base_profile, api_key='SYNTHETIC-ROTATED', unrelated_note='other')
        noise_resolved, noise_receipt = self._build_profile_receipt(with_noise)
        self.assertEqual(baseline_receipt['sha256'], noise_receipt['sha256'])
        self.assertIsNone(self._verify_profile_receipt(baseline_receipt, noise_resolved))

        for key, values in _RETRY_KEY_BOUNDARIES:
            variants = [(_ABSENT, {k: v for k, v in base_profile.items() if k != key})]
            variants.extend((value, dict(base_profile, **{key: value})) for value in values)
            built = []
            for label, profile in variants:
                resolved, receipt = self._build_profile_receipt(profile)
                if label is _ABSENT:
                    self.assertNotIn(key, resolved['spec']['llm_profile'])
                else:
                    self.assertIn(key, resolved['spec']['llm_profile'])
                    self.assertEqual(label, resolved['spec']['llm_profile'][key])
                built.append((label, resolved, receipt))
            for idx, (left_label, _, left_receipt) in enumerate(built):
                for right_label, right_resolved, right_receipt in built[idx + 1:]:
                    with self.subTest(key=key, left=left_label, right=right_label):
                        self.assertNotEqual(
                            three_pass_run_spec.spec_digest(left_receipt['spec']),
                            three_pass_run_spec.spec_digest(right_receipt['spec']))
                        self.assertNotEqual(left_receipt['sha256'], right_receipt['sha256'])
                        mismatch = self._verify_profile_receipt(left_receipt, right_resolved)
                        self.assertIsNotNone(mismatch)
                        self.assertEqual('spec', mismatch['field'])

    def test_batch_config_digest_binds_primary_and_failover_retry_keys(self):
        primary = {
            'model_name': 'fixture-primary',
            'base_url': 'http://localhost:1234/v1',
            'api_key': 'SYNTHETIC-PRIMARY-KEY',
            'api_retry_limit': 2,
            'retry_initial_delay_seconds': 1.5,
            'retry_multiplier': 2.0,
            'retry_max_delay_seconds': 30.0,
            'retry_jitter': 0.2,
            'on_api_exhaustion': 'fail',
        }
        failover = {
            'model_name': 'fixture-failover',
            'base_url': 'http://localhost:2345/v1',
            'api_key': 'SYNTHETIC-FAILOVER-KEY',
            'api_retry_limit': 2,
            'retry_initial_delay_seconds': 1.5,
            'retry_multiplier': 2.0,
            'retry_max_delay_seconds': 30.0,
            'retry_jitter': 0.2,
            'on_api_exhaustion': 'fail',
        }
        config = {
            'llm_mode': 'local',
            'llm_failover': True,
            'llm_local': primary,
            'llm_remote': failover,
            'llm': dict(primary),
            'generation': {},
        }
        base_digest = three_pass_generate.get_batch_config_digest(config)
        rotated = copy.deepcopy(config)
        rotated['llm_local']['api_key'] = 'SYNTHETIC-PRIMARY-ROTATED'
        rotated['llm']['api_key'] = 'SYNTHETIC-PRIMARY-ROTATED'
        rotated['llm_remote']['api_key'] = 'SYNTHETIC-FAILOVER-ROTATED'
        self.assertEqual(base_digest, three_pass_generate.get_batch_config_digest(rotated))

        for section in ('llm_local', 'llm_remote'):
            for key, _, new_value in _RETRY_RESUME_CHANGES:
                with self.subTest(section=section, key=key):
                    changed = copy.deepcopy(config)
                    changed[section][key] = new_value
                    if section == 'llm_local':
                        changed['llm'][key] = new_value
                    self.assertNotEqual(base_digest,
                                        three_pass_generate.get_batch_config_digest(changed))

    def test_resume_refuses_when_any_retry_key_changes_in_config(self):
        root, path = self._fixture()
        config_path = root / 'config.json'
        config = json.loads(config_path.read_text(encoding='utf-8'))
        initial_retry = {key: old_value for key, old_value, _ in _RETRY_RESUME_CHANGES}
        config['llm'].update(initial_retry)
        config['llm_local'] = dict(config['llm'])
        config_path.write_text(json.dumps(config), encoding='utf-8')

        state = json.loads((root / 'state.json').read_text(encoding='utf-8'))
        book = state['input_file_path']
        prepared, _ = script.get_prepared_source(
            book, state['script_generation_options']['strip_front_matter'], owning_root=str(root))
        receipt = script.resolve_authoritative_run_spec(
            prepared, book, state['script_generation_options'],
            state['script_generation_selection'], state['script_generation_run_id'])
        receipt_path = Path(script.run_spec_receipt.receipt_path(str(root)))
        receipt_path.write_bytes(script.run_spec_receipt.receipt_bytes(receipt))
        checkpoint_path = Path(script.three_pass_checkpoint_path(path))
        manifest_path = Path(script.three_pass_manifest_path(path))
        checkpoint = json.loads(checkpoint_path.read_text(encoding='utf-8'))
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        checkpoint['fingerprint'] = dict(receipt['fingerprint'])
        manifest['fingerprint'] = dict(receipt['fingerprint'])
        manifest['run_spec_sha256'] = receipt['sha256']
        checkpoint[run_spec_receipt.CHECKPOINT_DIGEST] = (
            run_spec_receipt.get_checkpoint_spec_digest(receipt))
        atomic_json_write(checkpoint, checkpoint_path)
        atomic_json_write(manifest, manifest_path)
        state[run_spec_receipt.STATE_DIGEST] = receipt['sha256']
        atomic_json_write(state, root / 'state.json')

        # Positive control: unchanged retry settings pass recovery identity verification.
        script.ensure_recovery_identity_pair(checkpoint, manifest, state)
        before = (checkpoint_path.read_bytes(), manifest_path.read_bytes(),
                  receipt_path.read_bytes())
        manual_entries = [
            {'n': 0, 'speaker': 'HOLMES'},
            {'n': 1, 'speaker': 'NARRATOR'},
            {'n': 2, 'speaker': 'WATSON'},
        ]
        for key, old_value, new_value in _RETRY_RESUME_CHANGES:
            with self.subTest(key=key):
                changed = copy.deepcopy(config)
                changed['llm'][key] = new_value
                changed['llm_local'][key] = new_value
                config_path.write_text(json.dumps(changed), encoding='utf-8')
                recomputed = script.resolve_authoritative_run_spec(
                    prepared, book, state['script_generation_options'],
                    state['script_generation_selection'], state['script_generation_run_id'])
                self.assertEqual(old_value, receipt['spec'].get('llm_profile', {}).get(key, _ABSENT))
                self.assertEqual(new_value, recomputed['spec'].get('llm_profile', {}).get(key, _ABSENT))
                attempt_mismatch = run_spec_receipt.get_attempt_inputs_mismatch(
                    receipt, recomputed)
                self.assertIsNotNone(attempt_mismatch)
                self.assertEqual('spec', attempt_mismatch['field'])
                with self.assertRaises(HTTPException) as raised:
                    script.apply_manual_recovery(manual_entries, 'manual')
                self.assertEqual(409, raised.exception.status_code)
                self.assertIn('Setup changed after this run started', raised.exception.detail)
                self.assertEqual(before, (checkpoint_path.read_bytes(),
                                          manifest_path.read_bytes(),
                                          receipt_path.read_bytes()))

        # Restoring the admitted retry values allows recovery verification to pass again.
        self.assertEqual(before, (checkpoint_path.read_bytes(),
                                  manifest_path.read_bytes(),
                                  receipt_path.read_bytes()))
        config_path.write_text(json.dumps(config), encoding='utf-8')
        script.ensure_recovery_identity_pair(checkpoint, manifest, state)


if __name__ == '__main__':
    unittest.main()
