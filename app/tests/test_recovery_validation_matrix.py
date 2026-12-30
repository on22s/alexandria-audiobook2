"""Real admission -> receipt -> worker -> recovery validation matrix (#2207).

Every case starts a genuine ``start_script_generation`` admission, captures the
emitted ``--run-spec-receipt`` / ``--run-spec-digest`` pair, and invokes the real
worker ``main`` in-process with those exact arguments. Only process isolation
and the LLM transport are stubbed; receipts, checkpoints, manifests and final
scripts are written by production code. Each case records inputs, the exact
call/transition ordering, expected and observed results and artifact digests
into a per-case JSON artifact (see ``MATRIX_ARTIFACT``).
"""
import copy
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import book_state_transaction as books
import core
import three_pass_generate as worker
from generate_script import split_into_chunk_records
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pass_quality import split_outer_quote_regions
from routers import script
from three_pass_generate import (three_pass_checkpoint_path, three_pass_manifest_path,
                                 validate_three_pass_checkpoint)
from utils import atomic_json_write
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import NO_CAST_YET, SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY

MATRIX_ARTIFACT = os.environ.get(
    'AA2_RECOVERY_MATRIX_ARTIFACT', '/tmp/opencode/recovery_validation_matrix.json')
# The first turn needs Pass 2 even with the cast. The second has an explicit tag.
SOURCE = (
    '"Where is he?" MIRA paced. "Gone," said DANA. MIRA walked beside the river and '
    'looked at the door for a long moment. DANA waited outside in the cold. '
    'MIRA closed the door. DANA looked at the window beside the old stone bridge.'
)
SPEAKERS = ('MIRA', 'DANA')
P1_MARK = 'MATRIXPASS1-AUTHORITATIVE'
P3_MARK = 'MATRIXPASS3-AUTHORITATIVE'
_ARTIFACT = {'cases': []}


def _digest(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _prompt_batch(text):
    match = re.search(r'\[\s*\{\s*"n"\s*:.*?\}\s*\]', text, re.DOTALL)
    return json.loads(match.group(0)) if match else []


def _content_spec_digest(spec):
    content = {key: value for key, value in spec.items()
               if key not in ('run_id', 'book_token', 'source_path')}
    return hashlib.sha256(json.dumps(
        content, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
        allow_nan=False).encode('utf-8')).hexdigest()


def _speaker_for(row):
    if row.get('type') != 'SPOKEN':
        return 'NARRATOR'
    return 'DANA' if 'Gone' in str(row.get('text', '')) else 'MIRA'


def _pick(tag, payloads, fail, calls, text=''):
    if calls is not None:
        calls.append(tag)
    if tag in fail:
        raise RuntimeError('deterministic matrix failure: ' + tag)
    if tag == 'attribute':
        batch = _prompt_batch(text)
        if batch:
            return [{'n': row['n'], 'speaker': _speaker_for(row)} for row in batch]
    if tag == 'instruct':
        batch = _prompt_batch(text)
        if batch:
            return [{'n': row['n'], 'instruct': 'Calm and measured.'} for row in batch]
    if tag == 'segment':
        match = re.search(r'SOURCE TEXT:\s*(.*)', text, re.DOTALL)
        if match:
            chunk = match.group(1).strip()
            if chunk in payloads.get('segment_by_source', {}):
                return payloads['segment_by_source'][chunk]
            if '"' not in chunk and '\u201c' not in chunk:
                sentences = [part.strip() for part in re.split(r'(?<=[.!?])\s+', chunk)
                             if part.strip()]
                if sentences:
                    return [{'type': 'NARRATOR', 'text': part} for part in sentences]
            regions = [{'type': row['type'], 'text': row['text']}
                       for row in split_outer_quote_regions(chunk) if row.get('text', '').strip()]
            if regions:
                return regions
    return payloads[tag]


def _factory(payloads, fail=(), calls=None, failover_used=False):
    """A content-addressed transport: same prompt always yields same payload."""
    def create(**kwargs):
        messages = kwargs.get('messages', [])
        text = ' '.join(str(message.get('content', '')) for message in messages
                        if isinstance(message, dict))
        if P3_MARK in text or 'instruct' in text.lower() or 'delivery' in text.lower():
            tag = 'instruct'
        elif 'speaker' in text.lower() or 'roster' in text.lower():
            tag = 'attribute'
        else:
            tag = 'segment'
        payload = _pick(tag, payloads, fail, calls, text)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(payload)), finish_reason='stop')],
            usage=None)
    def factory(*_args, **_kwargs):
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        if failover_used:
            client.secondary_model = 'matrix-failover-model'
            client.switched = True
        return client
    return factory


def _payloads():
    seg = [{'type': row['type'], 'text': row['text']}
           for row in split_outer_quote_regions(SOURCE) if row.get('text', '').strip()]
    attr = [{'n': i,
             'speaker': _speaker_for(row)}
            for i, row in enumerate(seg)]
    instruct = [{'n': i, 'instruct': 'Calm and measured.'} for i in range(len(seg))]
    return {'segment': seg, 'attribute': attr, 'instruct': instruct}


def _record_dispatch(create, dispatched):
    def wrapped(**kwargs):
        dispatched.append(kwargs.get('model'))
        return create(**kwargs)
    return wrapped


def _config(*, custom_prompts=False, custom_chunk=None, context=32768,
            small_retries=True, failover=False, force_segment_llm=False):
    config = {
        'llm_mode': 'local',
        'llm': {'model_name': 'matrix-primary', 'base_url': 'http://localhost:1234/v1',
                'context_length': context, 'max_output_tokens': 4096},
        'generation': {'three_pass_segmentation': 'llm' if force_segment_llm else 'auto',
                       'three_pass_chunk_size': custom_chunk or 3000,
                       'three_pass_attribute_context_chars': 0,
                       'three_pass_attribute_prompt_variant': 'default',
                       'three_pass_delivery_direction': 'off',
                       'temperature': 0.3},
    }
    if failover:
        config['llm_failover'] = True
        config['llm_remote'] = {
            'model_name': 'matrix-failover-model',
            'base_url': 'http://localhost:1235/v1', 'context_length': context,
            'max_output_tokens': 4096}
    if small_retries:
        config['llm'].update(retry_initial_delay_seconds=0, retry_multiplier=1,
                             retry_max_delay_seconds=0.01, retry_jitter=0)
    if custom_prompts:
        config['prompts'] = {
            'pass1_preset': 'matrix',
            'pass1_prompt_presets': [{'name': 'matrix', 'system_prompt': P1_MARK,
                                      'user_prompt': 'Return a JSON array.\nSOURCE TEXT:\n{chunk}'}],
            'pass3_preset': 'matrix',
            'pass3_prompt_presets': [{'name': 'matrix', 'system_prompt': P3_MARK,
                                      'user_prompt': 'Return a JSON array.\n{batch}'}],
        }
    return config


class _Harness:
    def __init__(self, case, *, cast=False, config=None, options=None, source_text=None):
        self.case = case
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / 'book.txt'
        self.source.write_text(source_text or SOURCE, encoding='utf-8')
        self.script_path = self.root / 'annotated_script.json'
        self.state = {'input_file_path': str(self.source),
                      'script_generation_input_file': str(self.source),
                      'script_generation_options': dict(options or {}),
                      'script_generation_run_id': 'a' * 32}
        atomic_json_write(self.state, self.root / 'state.json')
        self.config = config or _config()
        atomic_json_write(self.config, self.root / 'config.json')
        if cast:
            digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
            cast_dir = self.root / 'cast_lists'
            cast_dir.mkdir(exist_ok=True)
            cast_bytes = json.dumps({'cast': [
                {'name': 'MIRA', 'aliases': ['MIREILLE']}, {'name': 'DANA', 'aliases': ['DARIUS']}]}).encode()
            (cast_dir / (digest + '.json')).write_bytes(cast_bytes)
            self.state['script_generation_options']['cast_sha256'] = hashlib.sha256(cast_bytes).hexdigest()
            atomic_json_write(self.state, self.root / 'state.json')
        self.states = {'script': {'running': False, 'logs': [], 'cancel': False},
                       'review': {'running': False, 'logs': [], 'cancel': False}}
        self.scheduled = []
        self.worker_observed = {}

        def reserve(*_args, **_kwargs):
            core._task_claims['script'] = {'id': 'a' * 32, 'phase': 'pending'}
            return 'a' * 32

        def register(*args, **kwargs):
            self.scheduled.append(args)
            claim = core._task_claims.get('script')
            if isinstance(claim, dict):
                claim['phase'] = 'done'

        self.patches = [
            patch.object(core, 'DATA_DIR', str(self.root)),
            patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', str(self.root)),
            patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPT_PATH', str(self.script_path)),
            patch_family(SCRIPT_ROUTER_FAMILY, 'CONFIG_PATH', str(self.root / 'config.json')),
            patch_family(SCRIPT_ROUTER_FAMILY, 'check_global_gpu_lock'),
            patch_family(SCRIPT_ROUTER_FAMILY, 'get_active_reasoning_effort', return_value=None),
            patch_family(SCRIPT_ROUTER_FAMILY, 'reserve_background_task', side_effect=reserve),
            patch_family(SCRIPT_ROUTER_FAMILY, 'register_claimed_background_task', side_effect=register),
            patch.object(core, 'process_state', self.states),
            patch_family(SCRIPT_ROUTER_FAMILY, 'process_state', self.states),
            patch.object(core, '_task_claims', {}),
            patch.object(core, '_gpu_leases', {}),
            patch.object(core, 'acquire_gpu_lock', return_value=None),
            patch_family(THREE_PASS_FAMILY, 'get_runtime_data_dir', return_value=str(self.root)),
        ]
        for item in self.patches:
            item.__enter__()
        self.case['inputs'] = {
            'source_text': SOURCE, 'cast': bool(cast),
            'config': self.config,
            'state_options': self.state['script_generation_options'],
        }
        self.case['order'] = []

    def close(self):
        for item in reversed(self.patches):
            item.__exit__(None, None, None)
        self.tmp.cleanup()

    def admit(self):
        script.start_script_generation(script.BackgroundTasks(), str(self.source), None)
        self.case['order'].append('admission')
        command = self.scheduled[-1][4]
        receipt_path = command[command.index('--run-spec-receipt') + 1]
        digest = command[command.index('--run-spec-digest') + 1]
        receipt = script.run_spec_receipt.load_receipt_file(receipt_path)
        assert receipt['sha256'] == digest
        self.case['inputs']['receipt_digest'] = digest
        self.case['inputs']['receipt_spec_digest'] = script.three_pass_run_spec.spec_digest(receipt['spec'])
        return command, receipt_path, digest, receipt

    def admit_legacy(self):
        """Reproduce a pre-receipt app admission and run the native CLI."""
        source = str(self.source)
        options = {'strip_front_matter': True, 'first_person_narrator': None,
                   'cast_sha256': None, **self.state['script_generation_options']}
        cast = script.get_existing_cast_list(source)
        cast_path = Path(script.get_run_cast_path()) if cast else None
        if cast_path is not None:
            cast_path.write_bytes(Path(cast).read_bytes())
        selection = script.capture_generation_selection(str(self.root), source)
        run_id = self.state['script_generation_run_id']
        atomic_json_write(dict(self.state, script_generation_options=options,
                               script_generation_selection=selection,
                               script_generation_base_sha256=None), self.root / 'state.json')
        return script.build_generate_script_command(
            source, strip_front_matter=options['strip_front_matter'],
            first_person_narrator=options['first_person_narrator'],
            cast_file=str(cast_path) if cast_path is not None else None,
            selection_binding=dict(selection, run_id=run_id))

    def worker(self, command, factory, *, receipt_path=None, digest=None, policy=None):
        argv = list(command[3:])
        if policy is not None and '--pass2-on-exhaustion' in argv:
            argv[argv.index('--pass2-on-exhaustion') + 1] = policy
        if receipt_path is not None:
            argv[argv.index('--run-spec-receipt') + 1] = receipt_path
            argv[argv.index('--run-spec-digest') + 1] = digest
        real_run = worker.run_three_pass

        def capture_run(*args, **kwargs):
            self.worker_observed = {
                'model_name': args[1] if len(args) > 1 else kwargs.get('model_name'),
                'params': args[3] if len(args) > 3 else kwargs.get('params'),
                'chunk_size': args[4] if len(args) > 4 else kwargs.get('chunk_size'),
                'run_spec_receipt': kwargs.get('run_spec_receipt'),
                'output_path': kwargs.get('output_path'),
            }
            return real_run(*args, **kwargs)

        with patch.object(sys, 'argv', [command[0]] + argv), \
                patch.object(worker, 'run_three_pass', side_effect=capture_run):
            try:
                worker.main(client_factory=factory)
            except SystemExit as error:
                code = error.code
            else:
                code = 0
        self.case['order'].append('worker:%s' % ('ok' if code == 0 else 'exit-%s' % code))
        return code

    def api(self, method, route, payload=None):
        app = FastAPI()
        app.include_router(script.router)
        with TestClient(app) as client:
            response = client.get(route) if method == 'get' else client.post(route, json=payload)
        self.case['order'].append('%s %s -> %s' % (method, route, response.status_code))
        return response

    def artifact_paths(self):
        return {
            'receipt': script.run_spec_receipt.receipt_path(str(self.root)),
            'state': str(self.root / 'state.json'),
            'checkpoint': three_pass_checkpoint_path(str(self.script_path)),
            'manifest': three_pass_manifest_path(str(self.script_path)),
            'script': str(self.script_path),
        }

    def snapshot(self):
        return {name: _digest(path) for name, path in self.artifact_paths().items()}

    def rows(self):
        try:
            return json.loads(self.script_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None

    def finish(self, expected, observed, *, paths=()):
        self.case['expected'] = expected
        self.case['observed'] = observed
        self.case['artifacts'] = self.snapshot()
        for label, path in paths:
            self.case['artifacts'][label] = _digest(path)
        snapshot_case = copy.deepcopy({key: value for key, value in self.case.items()
                                       if not key.startswith('_')})
        _ARTIFACT['cases'].append(snapshot_case)


def _write_artifact():
    Path(MATRIX_ARTIFACT).parent.mkdir(parents=True, exist_ok=True)
    Path(MATRIX_ARTIFACT).write_text(json.dumps(_ARTIFACT, indent=2, ensure_ascii=False),
                                     encoding='utf-8')


class ControlAndRecoveryMatrix(unittest.TestCase):
    def test_location_independent_spec_comparison_detects_settings_drift(self):
        left = {'source_path': '/one/book.txt', 'book_token': 'one', 'run_id': 'run-1',
                'source_sha256': 'a' * 64, 'params': {'temperature': 0.3}}
        right = dict(left, source_path='/two/book.txt', book_token='two', run_id='run-2')
        self.assertEqual(_content_spec_digest(left), _content_spec_digest(right))
        right['params'] = {'temperature': 0.7}
        self.assertNotEqual(_content_spec_digest(left), _content_spec_digest(right))

    @classmethod
    def tearDownClass(cls):
        _write_artifact()

    def _case(self, name):
        case = {'case': name}
        return case

    def _run_case(self, case, *, cast=False, config=None, fail=(), payloads=None,
                  policy=None, recovery=None, mutate_config=None, compare_to=None,
                  failover_used=False):
        harness = _Harness(case, cast=cast, config=config)
        self.addCleanup(harness.close)
        command, receipt_path, digest, receipt = harness.admit()
        calls = []
        factory = _factory(payloads or _payloads(), fail=fail, calls=calls,
                           failover_used=failover_used)
        if mutate_config is not None:
            mutate_config(harness)
        code = harness.worker(command, factory, policy=policy)
        case['order_calls'] = calls
        if recovery is None:
            intended_exit = 1 if fail else 0
            expected = {'worker_exit': intended_exit,
                        'final_rows': 'control output' if not fail else 'failed checkpoint'}
            observed = {'worker_exit': code, 'final_rows': harness.rows()}
            self.assertEqual(intended_exit, code, 'worker did not take the intended path')
            harness.finish(expected, observed, paths=(('receipt_path', receipt_path),))
            return harness, receipt, code
        checkpoint = Path(three_pass_checkpoint_path(str(harness.script_path)))
        stage = json.loads(checkpoint.read_text())['stage'] if checkpoint.exists() else None
        detail = harness.api('get', '/api/generate_script/recovery/detail')
        before = harness.snapshot()
        action = recovery(harness, detail)
        after = harness.snapshot()
        expected = {'failed_stage': stage, 'detail': 200,
                    'artifacts_preserved_on_refusal': before == after}
        observed = {'failed_stage': stage, 'detail': detail.status_code,
                    'artifacts_preserved_on_refusal': before == after,
                    'action': action}
        harness.finish(expected, observed, paths=(('receipt_path', receipt_path),))
        if compare_to is not None:
            self.assertEqual(compare_to, harness.rows())
        return harness, receipt, code

    def test_control_undamaged_run(self):
        case = self._case('control/no-cast/undamaged')
        harness, receipt, code = self._run_case(case)
        self.assertEqual(0, code)
        rows = harness.rows()
        self.assertIsNotNone(rows)
        self.assertEqual(len(_payloads()['segment']), len(rows))
        self.assertEqual(['Calm and measured.'] * len(rows), [row['instruct'] for row in rows])
        self.assertEqual(['MIRA', 'NARRATOR', 'DANA', 'NARRATOR'],
                         [row['speaker'] for row in rows])
        validate_three_pass_checkpoint(json.loads(Path(
            three_pass_checkpoint_path(str(harness.script_path))).read_text()),
            receipt['chunk_count'])

    def test_control_custom_prompts_params_and_chunking(self):
        case = self._case('control/custom-prompts-params-chunking')
        config = _config(custom_prompts=True, custom_chunk=1400, context=65536)
        harness, receipt, code = self._run_case(case, config=config)
        self.assertEqual(0, code)
        self.assertEqual(P1_MARK, receipt['spec']['prompts']['segment_system'])
        self.assertEqual(P3_MARK, receipt['spec']['prompts']['instruct_system'])
        self.assertEqual(1400, receipt['spec']['chunk_size'])
        self.assertEqual(65536, receipt['spec']['llm_profile']['context_length'])
        self.assertIsNotNone(harness.rows())

    def test_worker_uses_receipt_after_live_config_mutation(self):
        case = self._case('control/config-mutation-after-admission')
        def mutate(harness):
            config = json.loads((harness.root / 'config.json').read_text())
            config['generation']['three_pass_chunk_size'] = 97
            config['prompts'] = {
                'pass1_preset': 'live',
                'pass1_prompt_presets': [{'name': 'live', 'system_prompt': 'LIVE-P1',
                                          'user_prompt': '{batch}'}],
            }
            atomic_json_write(config, harness.root / 'config.json')
        harness, receipt, code = self._run_case(case, config=_config(custom_prompts=True),
                                                mutate_config=mutate)
        self.assertEqual(0, code)
        self.assertEqual('matrix-primary', receipt['spec']['model_name'])
        self.assertEqual(P1_MARK, receipt['spec']['prompts']['segment_system'])
        self.assertEqual(3000, receipt['spec']['chunk_size'])
        self.assertIsNotNone(harness.rows())
        checkpoint = json.loads(Path(three_pass_checkpoint_path(str(harness.script_path))).read_text())
        self.assertEqual(receipt['fingerprint']['model_name'], checkpoint['fingerprint']['model_name'])

    def test_worker_refuses_receipt_digest_mismatch_before_writing(self):
        case = self._case('receipt/digest-mismatch')
        refusal = {'case': 'receipt/digest-mismatch', 'inputs': {}, 'order': [],
                   'expected': {}, 'observed': {}, 'artifacts': {}}
        harness = _Harness(refusal, config=_config())
        self.addCleanup(harness.close)
        command, receipt_path, digest, receipt = harness.admit()
        refusal['inputs']['admitted_digest'] = digest
        receipt_before = _digest(receipt_path)
        code = harness.worker(command, _factory(_payloads()),
                              receipt_path=receipt_path, digest='b' * 64)
        refusal['order'] = harness.case['order']
        refusal['expected'] = {'worker_exit': 'nonzero',
                               'checkpoint_written': False,
                               'receipt_unchanged': True}
        refusal['observed'] = {'worker_exit': code,
                               'checkpoint_written': Path(three_pass_checkpoint_path(
                                   str(harness.script_path))).exists(),
                               'receipt_unchanged': _digest(receipt_path) == receipt_before}
        refusal['artifacts'] = harness.snapshot()
        refusal['artifacts']['receipt_path'] = _digest(receipt_path)
        self.assertNotEqual(0, code)
        self.assertFalse(refusal['observed']['checkpoint_written'])
        _ARTIFACT['cases'].append(refusal)

    def test_attribute_failure_detail_then_inject_matches_control(self):
        case = self._case('attribute/no-cast/inject')
        fail = ('attribute',)
        observed = {}
        def act(harness, detail):
            entries = [{'n': index, 'speaker': 'MIRA'} for index in detail.json()['batch_indices']]
            response = harness.api('post', '/api/generate_script/inject', {'entries': entries})
            observed['status'] = response.status_code
            return {'route': 'inject', 'status': response.status_code}
        harness, receipt, code = self._run_case(case, fail=fail, recovery=act)
        self.assertNotEqual(0, code)
        checkpoint = Path(three_pass_checkpoint_path(str(harness.script_path)))
        self.assertEqual('attribute', json.loads(checkpoint.read_text())['stage'])
        info = harness.api('get', '/api/generate_script/recovery/detail').json()
        self.assertFalse(info.get('recoverable'), 'the failed unit must be retired after injection')
        self.assertEqual(200, observed['status'])
        validate_three_pass_checkpoint(json.loads(checkpoint.read_text()), receipt['chunk_count'])

    def test_attribute_failure_skip_is_accepted(self):
        case = self._case('attribute/no-cast/skip')
        observed = {}
        def act(harness, detail):
            response = harness.api('post', '/api/generate_script/skip', {})
            observed['status'] = response.status_code
            observed['resolution'] = response.json().get('resolution')
            return {'route': 'skip', 'status': response.status_code}
        harness, receipt, code = self._run_case(case, fail=('attribute',), recovery=act)
        self.assertNotEqual(0, code)
        self.assertEqual(200, observed['status'])
        self.assertEqual('narrated_as_is', observed['resolution'])

    def test_instruct_failure_inject_and_skip(self):
        for action in ('inject', 'skip'):
            with self.subTest(action=action):
                case = self._case('instruct/no-cast/' + action)
                observed = {}
                def act(harness, detail, action=action):
                    if action == 'inject':
                        payload = {'entries': [{'n': index, 'instruct': 'Calm and measured.'}
                                               for index in detail.json()['batch_indices']]}
                    else:
                        payload = {}
                    route = '/api/generate_script/inject' if action == 'inject' \
                        else '/api/generate_script/skip'
                    response = harness.api('post', route, payload)
                    observed['status'] = response.status_code
                    return {'route': route, 'status': response.status_code}
                harness, receipt, code = self._run_case(case, fail=('instruct',), recovery=act)
                self.assertNotEqual(0, code)
                checkpoint = Path(three_pass_checkpoint_path(str(harness.script_path)))
                self.assertEqual('instruct', json.loads(checkpoint.read_text())['stage'])
                self.assertEqual(200, observed['status'])
                validate_three_pass_checkpoint(json.loads(checkpoint.read_text()),
                                               receipt['chunk_count'])


class FullStageActionMatrix(unittest.TestCase):
    """Stage x cast x supported-action matrix, each against an undamaged control."""

    @classmethod
    def tearDownClass(cls):
        _write_artifact()

    def _new_case(self, name, **kwargs):
        case = {'case': name, 'inputs': {}, 'order': [], 'expected': {},
                'observed': {}, 'artifacts': {}, 'comparison': {}}
        harness = _Harness(case, **kwargs)
        return case, harness

    def _control(self, *, cast=False, config=None, source_text=None):
        case, harness = self._new_case('control-reference', cast=cast, config=config,
                                       source_text=source_text)
        self.addCleanup(harness.close)
        command, _, _, receipt = harness.admit()
        code = harness.worker(command, _factory(_payloads()))
        self.assertEqual(0, code)
        checkpoint = json.loads(Path(three_pass_checkpoint_path(str(harness.script_path))).read_text())
        manifest = json.loads(Path(three_pass_manifest_path(str(harness.script_path))).read_text())
        return {'rows': harness.rows(), 'receipt': receipt,
                'fingerprint': receipt['fingerprint'], 'chunk_count': receipt['chunk_count'],
                'checkpoint': checkpoint, 'manifest_status': manifest.get('status'),
                'snapshot': harness.snapshot()}

    def _failed(self, case, *, cast=False, config=None, source_text=None, stage='attribute',
                failover_used=False):
        harness = _Harness(case, cast=cast, config=config, source_text=source_text)
        self.addCleanup(harness.close)
        command, receipt_path, digest, receipt = harness.admit()
        case['inputs']['modern_pass2_policy'] = command[command.index('--pass2-on-exhaustion') + 1]
        self.assertEqual('keep', case['inputs']['modern_pass2_policy'])
        policy = 'fail' if stage == 'segment' else None
        codes = {'segment': ('segment',), 'attribute': ('attribute',), 'instruct': ('instruct',)}
        code = harness.worker(command, _factory(_payloads(), fail=codes[stage],
                                                failover_used=failover_used), policy=policy)
        self.assertNotEqual(0, code)
        checkpoint_path = Path(three_pass_checkpoint_path(str(harness.script_path)))
        checkpoint = json.loads(checkpoint_path.read_text())
        self.assertEqual(stage + '_failed', checkpoint['stage'])
        case['observed']['failed_stage'] = checkpoint['stage']
        case['observed']['failed_pass'] = checkpoint['failed'].get('pass')
        case['observed']['receipt_digest'] = receipt['sha256']
        app = FastAPI()
        app.include_router(script.router)
        with TestClient(app) as client:
            detail = client.get('/api/generate_script/recovery/detail')
            case['order'].append('detail -> %s' % detail.status_code)
            self.assertEqual(200, detail.status_code, detail.text)
            info = detail.json()
            self.assertEqual(stage, info['failed_pass'])
            case['observed']['detail'] = {
                'failed_pass': info['failed_pass'], 'batch_indices': info.get('batch_indices'),
                'batch_entries': info.get('batch_entries'), 'source': info.get('source')}
        return harness, command, receipt_path, digest, receipt, info

    def _inject_entries(self, stage, detail):
        if stage == 'segment':
            entries = [{'type': row['type'], 'text': row['text']}
                       for row in split_outer_quote_regions(detail['source'])
                       if row.get('text', '').strip()]
        elif stage == 'attribute':
            entries = [{'n': index, 'speaker': _speaker_for(row)}
                       for index, row in zip(detail['batch_indices'], detail['batch_entries'])]
        else:
            entries = [{'n': index, 'instruct': 'Calm and measured.'}
                       for index, row in zip(detail['batch_indices'], detail['batch_entries'])]
        return entries

    def _apply_action(self, harness, command, stage, action, detail, receipt_path, digest):
        app = FastAPI()
        app.include_router(script.router)
        with TestClient(app) as client:
            if action == 'detail':
                response = client.get('/api/generate_script/recovery/detail')
                payload = None
            elif action == 'inject':
                payload = ({'chunk': detail.get('failed_chunk') or 1,
                            'entries': self._inject_entries(stage, detail)}
                           if stage == 'segment'
                           else {'entries': self._inject_entries(stage, detail)})
                response = client.post('/api/generate_script/inject', json=payload)
            elif action == 'skip':
                payload = {'chunk': detail.get('failed_chunk') or 1} if stage == 'segment' else {}
                response = client.post('/api/generate_script/skip', json=payload)
            elif action == 'retry':
                payload = None
                response = client.post('/api/generate_script/retry', json={})
            elif action == 'resume':
                payload = None
                response = None
            else:
                raise AssertionError(action)
        if response is None:
            harness.case['order'].append('resume requested')
            result = {'resume': True}
        else:
            harness.case['order'].append('%s -> %s' % (action, response.status_code))
            self.assertEqual(200, response.status_code, response.text)
            result = response.json() if response.content else {}
        if action == 'retry':
            command = harness.scheduled[-1][4]
            harness.case['inputs']['retried_command_digest'] = hashlib.sha256(
                json.dumps(command).encode()).hexdigest()
        return command, result

    def _finish_rows(self, harness, command):
        harness.case['inputs']['completion_command_receipt_digest'] = command[
            command.index('--run-spec-digest') + 1]
        code = harness.worker(command, _factory(_payloads()))
        harness.case['order'].append('finish-worker -> %s' % code)
        return code

    def _compare(self, case, harness, control, stage, action, *, exact_rows=True):
        rows = harness.rows()
        self.assertIsNotNone(rows)
        manifest = json.loads(Path(three_pass_manifest_path(str(harness.script_path))).read_text())
        checkpoint = json.loads(Path(three_pass_checkpoint_path(str(harness.script_path))).read_text())
        receipt = script.run_spec_receipt.load_receipt(str(harness.root))
        worker_receipt = harness.worker_observed['run_spec_receipt']
        command_digest = case['inputs']['completion_command_receipt_digest']
        control_spec_digest = _content_spec_digest(control['receipt']['spec'])
        observed_spec_digest = _content_spec_digest(receipt['spec'])
        comparison = {
            'mode': 'exact-control' if exact_rows else 'expected-fallback',
            'cardinality': {'control': len(control['rows']), 'observed': len(rows)},
            'source_text': [row['text'] for row in rows] == [row['text'] for row in control['rows']],
            'order': [row['text'] for row in rows] == [row['text'] for row in control['rows']],
            'fingerprint_equal': receipt['fingerprint'] == control['fingerprint'],
            'chunk_count_equal': receipt['chunk_count'] == control['chunk_count'],
            'location_independent_spec_equal': observed_spec_digest == control_spec_digest,
            'same_fixture_worker_receipt_digest_equal': (
                receipt['sha256'] == worker_receipt['sha256'] == command_digest),
            'same_fixture_receipt_digest_unchanged_since_failure': (
                receipt['sha256'] == case['observed']['receipt_digest']),
            'manifest_status': manifest.get('status'),
            'checkpoint_stage': checkpoint['stage'],
        }
        self.assertEqual(len(control['rows']), len(rows))
        self.assertEqual([row['text'] for row in control['rows']], [row['text'] for row in rows])
        self.assertEqual(control['fingerprint'], receipt['fingerprint'])
        self.assertEqual(control['chunk_count'], receipt['chunk_count'])
        self.assertTrue(comparison['location_independent_spec_equal'])
        self.assertTrue(comparison['same_fixture_worker_receipt_digest_equal'])
        self.assertFalse(comparison['same_fixture_receipt_digest_unchanged_since_failure'])
        self.assertEqual('complete', manifest.get('status'))
        if exact_rows:
            comparison['rows_equal'] = rows == control['rows']
            comparison['speakers_equal'] = [r['speaker'] for r in rows] == [r['speaker'] for r in control['rows']]
            comparison['instructions_equal'] = [r['instruct'] for r in rows] == [r['instruct'] for r in control['rows']]
            self.assertEqual(control['rows'], rows)
        else:
            expected_speakers = [row['speaker'] for row in control['rows']] \
                if stage == 'attribute' else None
            if expected_speakers is not None:
                for index in case['inputs'].get('failed_indices') or []:
                    if 0 <= index < len(expected_speakers):
                        expected_speakers[index] = 'UNKNOWN'
            if expected_speakers is not None:
                comparison['expected_speakers'] = expected_speakers
                comparison['speakers_equal'] = [r['speaker'] for r in rows] == expected_speakers
                self.assertEqual(expected_speakers, [r['speaker'] for r in rows])
        case['comparison'] = comparison
        case['expected'] = {
            'final_rows': control['rows'] if exact_rows else 'deterministic fallback',
            'fingerprint': control['fingerprint'], 'chunk_count': control['chunk_count'],
            'location_independent_spec_digest': control_spec_digest,
            'same_fixture_receipt_digest': command_digest, 'manifest_status': 'complete'}
        case['observed'] = {
            'final_rows': rows, 'fingerprint': receipt['fingerprint'],
            'chunk_count': receipt['chunk_count'], 'location_independent_spec_digest': observed_spec_digest,
            'same_fixture_receipt_digest': receipt['sha256'],
            'manifest_status': manifest.get('status'), 'checkpoint_stage': checkpoint['stage']}

    def test_stage_cast_action_full_matrix(self):
        stage_config = _config(force_segment_llm=True)
        for stage in ('segment', 'attribute', 'instruct'):
            source_text = SOURCE if stage == 'segment' else None
            config = stage_config if stage == 'segment' else None
            control = self._control(cast=False, config=config, source_text=source_text)
            control_cast = self._control(cast=True, config=config, source_text=source_text)
            for cast in (False, True):
                reference = control_cast if cast else control
                for action in ('detail', 'inject', 'skip', 'retry', 'resume'):
                    with self.subTest(stage=stage, cast=cast, action=action):
                        name = '%s/%s-cast/%s' % (stage, 'cast' if cast else 'no-cast', action)
                        case = {'case': name, 'inputs': {}, 'order': [], 'expected': {},
                                'observed': {}, 'artifacts': {}, 'comparison': {}}
                        harness, command, receipt_path, digest, receipt, detail = self._failed(
                            case, cast=cast, config=config, source_text=source_text, stage=stage)
                        before = harness.snapshot()
                        command, result = self._apply_action(
                            harness, command, stage, action, detail, receipt_path, digest)
                        after = harness.snapshot()
                        case['inputs']['failed_indices'] = detail.get('batch_indices') or []
                        case['inputs']['action_payload'] = {
                            'stage': stage, 'cast': cast, 'action': action,
                            'inject_entries': (self._inject_entries(stage, detail)
                                               if action == 'inject' else None)}
                        case['observed']['action_result'] = result
                        case['observed']['receipt_preserved'] = (
                            before['receipt'] == after['receipt'])
                        if action != 'retry':
                            self.assertEqual(before['receipt'], after['receipt'])
                        if action == 'detail':
                            self.assertEqual(before, after)
                            harness.finish({'artifacts_unchanged': True},
                                           {'artifacts_unchanged': before == after},
                                           paths=(('receipt_path', receipt_path),))
                            continue
                        if action != 'retry':
                            # Generate issues a new worker command for the exact
                            # manifest settled by the previous worker or action.
                            response = harness.api('post', '/api/generate_script', {})
                            self.assertEqual(200, response.status_code, response.text)
                            command = harness.scheduled[-1][4]
                        self.assertEqual(0, self._finish_rows(harness, command))
                        self._compare(case, harness, reference, stage, action,
                                      exact_rows=(action != 'skip'))
                        harness.finish(case['expected'], case['observed'],
                                       paths=(('receipt_path', receipt_path),))


class SpecIdentityAndGuardMatrix(unittest.TestCase):
    """Worker spec identity and bounded refusal matrices (#2207)."""

    @classmethod
    def tearDownClass(cls):
        _write_artifact()

    def _case(self, name):
        return {'case': name, 'inputs': {}, 'order': [], 'expected': {},
                'observed': {}, 'artifacts': {}, 'comparison': {}}

    def _failed_case(self, name, *, stage='attribute', config=None):
        case = self._case(name)
        harness, command, receipt_path, digest, receipt, detail = self._failed_via(case,
            stage=stage, config=config)
        return case, harness, command, receipt_path, digest, receipt, detail

    def _failed_via(self, case, *, stage='attribute', config=None):
        harness = _Harness(case, config=config)
        self.addCleanup(harness.close)
        command, receipt_path, digest, receipt = harness.admit()
        harness.worker(command, _factory(_payloads(), fail=(stage,)))
        app = FastAPI()
        app.include_router(script.router)
        with TestClient(app) as client:
            detail = client.get('/api/generate_script/recovery/detail').json()
        return harness, command, receipt_path, digest, receipt, detail

    def _protected(self, harness):
        return {name: _digest(path) for name, path in harness.artifact_paths().items()
                if name in ('receipt', 'checkpoint', 'manifest')}

    def _record(self, case, harness, *, expected, observed, receipt_path=None):
        case['expected'] = expected
        case['observed'] = observed
        case['artifacts'] = harness.snapshot()
        if receipt_path:
            case['artifacts']['receipt_path'] = _digest(receipt_path)
        _ARTIFACT['cases'].append(copy.deepcopy(
            {key: value for key, value in case.items() if not key.startswith('_')}))

    def test_worker_uses_admitted_spec_not_live_config(self):
        variants = (
            ('baseline', {}, False),
            ('failover-used', {}, True),
            ('custom-params-prompts-chunk-context',
             {'custom_prompts': True, 'custom_chunk': 1400, 'context': 65536}, False),
        )
        for name, options, failover in variants:
            with self.subTest(variant=name):
                case = self._case('spec-identity/' + name)
                config = _config(**options, failover=failover)
                harness = _Harness(case, config=config)
                self.addCleanup(harness.close)
                command, receipt_path, digest, receipt = harness.admit()
                calls, dispatched = [], []
                transports = []

                def factory(config_value, llm, timeout):
                    from llm_provider import FailoverClient, make_run_client
                    def make_client(profile, *_args, **_kwargs):
                        fake = _factory(_payloads(), calls=calls)()
                        create = fake.chat.completions.create
                        observed = []
                        transports.append(observed)
                        def record(**kw):
                            observed.append({'model': kw.get('model'),
                                             'base_url': profile.get('base_url')})
                            return create(**kw)
                        fake.chat.completions.create = record
                        return fake
                    with patch('llm_provider.make_llm_client', side_effect=make_client):
                        client = make_run_client(config_value, llm, timeout)
                    if failover:
                        assert isinstance(client, FailoverClient)
                        client.failover({'category': 'unavailable', 'status_code': 503})
                    return client

                harness.worker(command, factory)
                observed = harness.worker_observed
                spec = receipt['spec']
                checked = {
                    'receipt_digest': observed['run_spec_receipt']['sha256'] == receipt['sha256'],
                    'model_name': observed['model_name'] == spec['model_name'],
                    'chunk_size': observed['chunk_size'] == spec['chunk_size'],
                }
                for key in ('max_tokens', 'temperature', 'top_p'):
                    if key in spec['params']:
                        checked['params.' + key] = (
                            getattr(observed['params'], key) == spec['params'][key])
                for attr, key in (('segment_system_prompt', 'segment_system'),
                                  ('instruct_system_prompt', 'instruct_system')):
                    if (spec.get('prompts') or {}).get(key) is not None:
                        checked['prompts.' + key] = (
                            getattr(observed['params'], attr) == spec['prompts'][key])
                self.assertTrue(all(checked.values()), checked)
                secondary_calls = transports[1] if len(transports) > 1 else []
                dispatched = [row['model'] for row in secondary_calls]
                self.assertEqual(failover, bool(secondary_calls),
                                 'the secondary transport must carry the requests')
                checkpoint = json.loads(Path(harness.artifact_paths()['checkpoint']).read_text())
                binding = checkpoint.get('fingerprint', {}).get('model_binding') or {}
                case['inputs']['receipt_spec_digest'] = script.three_pass_run_spec.spec_digest(spec)
                case['inputs']['worker_observed'] = {
                    'checked_fields': checked,
                    'model_name': observed['model_name'], 'chunk_size': observed['chunk_size'],
                    'call_order': calls, 'real_transports': transports,
                    'secondary_dispatches': secondary_calls,
                    'checkpoint_binding': binding}
                self._record(case, harness, expected={
                    'all_checked_fields_match': True,
                    'failover_used': failover,
                    'dispatched_secondary': config['llm_remote']['model_name'] if failover else None},
                    observed={
                    'all_checked_fields_match': all(checked.values()),
                    'failover_used': bool(dispatched),
                    'dispatched_secondary': list(dict.fromkeys(dispatched)) or None,
                    'observed_transports': transports,
                    'checkpoint_binding': binding}, receipt_path=receipt_path)

    def test_failover_oracle_rejects_primary_transport(self):
        """Negative control: primary-only dispatch must not look like failover."""
        from llm_provider import FailoverClient, make_run_client
        config = _config(failover=True)
        case = self._case('spec-identity/failover-negative-control')
        harness = _Harness(case, config=config)
        self.addCleanup(harness.close)
        command, receipt_path, digest, receipt = harness.admit()
        transports = []

        def factory(config_value, llm, timeout):
            def make_client(profile, *_args, **_kwargs):
                fake = _factory(_payloads())()
                observed = []
                transports.append(observed)
                create = fake.chat.completions.create
                def record(**kw):
                    observed.append({'model': kw.get('model'),
                                     'base_url': profile.get('base_url')})
                    return create(**kw)
                fake.chat.completions.create = record
                return fake
            with patch('llm_provider.make_llm_client', side_effect=make_client):
                client = make_run_client(config_value, llm, timeout)
            self.assertIsInstance(client, FailoverClient)
            return client

        harness.worker(command, factory)
        secondary_calls = transports[1] if len(transports) > 1 else []
        self.assertEqual([], secondary_calls,
                         'a primary-only transport must be rejected as failover')

    def test_config_mutation_after_admission_never_changes_worker_spec(self):
        case = self._case('spec-identity/config-mutated-after-admission')
        config = _config(custom_prompts=True, custom_chunk=1400)
        harness = _Harness(case, config=config)
        self.addCleanup(harness.close)
        command, receipt_path, digest, receipt = harness.admit()
        live = json.loads((harness.root / 'config.json').read_text())
        live['generation']['three_pass_chunk_size'] = 9
        live['prompts']['pass1_prompt_presets'][0]['system_prompt'] = 'LIVE-P1'
        atomic_json_write(live, harness.root / 'config.json')
        code = harness.worker(command, _factory(_payloads()))
        self.assertEqual(0, code)
        spec = receipt['spec']
        observed = harness.worker_observed
        self.assertEqual(spec['model_name'], observed['model_name'])
        self.assertEqual(spec['chunk_size'], observed['chunk_size'])
        self.assertEqual(P1_MARK, observed['params'].segment_system_prompt)
        self.assertEqual(receipt['fingerprint'], json.loads(Path(
            three_pass_checkpoint_path(str(harness.script_path))).read_text())['fingerprint'])
        self._record(case, harness, expected={'receipt_model': spec['model_name'],
                                               'receipt_chunk_size': spec['chunk_size']},
                     observed={'worker_model': observed['model_name'],
                               'worker_chunk_size': observed['chunk_size'],
                               'worker_pass1_prompt': observed['params'].segment_system_prompt},
                     receipt_path=receipt_path)

    def _refusal_case(self, name, mutate, *, route='inject', stage='attribute'):
        case = self._case(name)
        harness, command, receipt_path, digest, receipt, detail = self._failed_via(case, stage=stage)
        mutate(harness, receipt_path)
        before = harness.snapshot()
        app = FastAPI()
        app.include_router(script.router)
        with TestClient(app) as client:
            if route == 'recovery/detail':
                response = client.get('/api/generate_script/recovery/detail')
            elif route == 'inject':
                response = client.post('/api/generate_script/inject', json={'entries': [
                    {'n': index, 'speaker': 'MIRA'} for index in detail['batch_indices']]})
            else:
                response = client.post('/api/generate_script/skip', json={})
        after = harness.snapshot()
        preserved = all(before[key] == after[key] for key in
                        ('receipt', 'checkpoint', 'manifest'))
        case['order'].append('%s -> %s' % (route, response.status_code))
        self.assertGreaterEqual(response.status_code, 400, response.text)
        self.assertTrue(preserved, 'a bounded refusal changed checkpoint/manifest/receipt bytes')
        self._record(case, harness, expected={'status': '>=400',
                                               'artifacts_preserved': True},
                     observed={'status': response.status_code,
                               'detail': str(response.json())[:300],
                               'artifacts_preserved': preserved},
                     receipt_path=receipt_path)
        return case, harness

    def test_coordinated_checkpoint_manifest_corruption_is_bounded(self):
        def coordinated(harness, receipt_path):
            for name in (three_pass_checkpoint_path(str(harness.script_path)),
                         three_pass_manifest_path(str(harness.script_path))):
                path = Path(name)
                data = json.loads(path.read_text())
                data['fingerprint']['source_sha256'] = 'c' * 64
                path.write_text(json.dumps(data), encoding='utf-8')
        def malformed(harness, receipt_path):
            for name in (three_pass_checkpoint_path(str(harness.script_path)),
                         three_pass_manifest_path(str(harness.script_path))):
                Path(name).write_text('{broken', encoding='utf-8')
        self._refusal_case('corruption/coordinated-checkpoint-manifest', coordinated)
        self._refusal_case('corruption/malformed-json-pair', malformed)

    def test_receipt_mutation_replacement_absence_and_digest_matrix(self):
        def mutate_field(harness, receipt_path):
            data = json.loads(Path(receipt_path).read_text())
            data['spec']['chunk_size'] = 7
            Path(receipt_path).write_text(json.dumps(data), encoding='utf-8')
        def replace(harness, receipt_path):
            other = _Harness(self._case('receipt-donor'), config=_config())
            self.addCleanup(other.close)
            other.admit()
            Path(receipt_path).write_bytes(Path(script.run_spec_receipt.receipt_path(
                str(other.root))).read_bytes())
        def digest(harness, receipt_path):
            data = json.loads(Path(receipt_path).read_text())
            data['sha256'] = 'd' * 64
            Path(receipt_path).write_text(json.dumps(data), encoding='utf-8')
        def duplicate_key(harness, receipt_path):
            raw = Path(receipt_path).read_text()
            Path(receipt_path).write_text(raw[:-1] + ', "schema": 1}', encoding='utf-8')
        for name, mutate in (('mutation', mutate_field), ('replacement', replace),
                             ('digest', digest), ('duplicate-key', duplicate_key)):
            with self.subTest(receipt=name):
                self._refusal_case('receipt/' + name, mutate)
        # A receipt created at admission remains required after file loss.
        case = self._case('receipt/absence')
        harness, command, receipt_path, digest, receipt, detail = self._failed_via(case)
        Path(receipt_path).unlink()
        before = self._protected(harness)
        self.assertEqual(409, harness.api('get', '/api/generate_script/recovery/detail').status_code)
        self.assertEqual(before, self._protected(harness))

    def test_task_fence_change_blocks_recovery_without_mutation(self):
        case = self._case('race/task-ownership')
        harness, command, receipt_path, digest, receipt, detail = self._failed_via(case)
        before = harness.snapshot()
        harness.states['script']['running'] = True
        app = FastAPI()
        app.include_router(script.router)
        with TestClient(app) as client:
            response = client.post('/api/generate_script/inject', json={'entries': [
                {'n': index, 'speaker': 'MIRA'} for index in detail['batch_indices']]})
        harness.states['script']['running'] = False
        after = harness.snapshot()
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual(before, after)
        self._record(case, harness, expected={'status': 409, 'artifacts_preserved': True},
                     observed={'status': response.status_code, 'artifacts_preserved': before == after},
                     receipt_path=receipt_path)

    def test_before_replace_races_preserve_all_artifacts(self):
        changes = {
            'book-generation': lambda state: state.__setitem__('book_generation', 'raced'),
            'selection': lambda state: state.__setitem__('script_generation_selection', {'book_token': 'x' * 64}),
            'source-path': lambda state: state.__setitem__('input_file_path', str(Path(state['input_file_path']).parent / 'other.txt')),
            'settings': lambda state: state['script_generation_options'].__setitem__('first_person_narrator', 'RACED'),
            'profile': lambda state: None,
        }
        for name, change in changes.items():
            with self.subTest(race=name):
                case = self._case('race/before-replace/' + name)
                harness, command, receipt_path, digest, receipt, detail = self._failed_via(case)
                state_path = harness.root / 'state.json'
                before = self._protected(harness)
                original = script.apply_book_state_locked
                def racing(data_dir, replacements, removals, **kwargs):
                    state = json.loads(state_path.read_text())
                    change(state)
                    atomic_json_write(state, state_path)
                    if name == 'profile':
                        config = json.loads((harness.root / 'config.json').read_text())
                        config['llm']['model_name'] = 'live-changed'
                        atomic_json_write(config, harness.root / 'config.json')
                    callback = kwargs.get('before_replace')
                    if callback is not None:
                        callback()
                    return original(data_dir, replacements, removals, **kwargs)
                state = json.loads(state_path.read_text())
                snapshot = {'receipt_sha256': receipt['sha256'],
                            'book_generation': state.get('book_generation'),
                            'source_path': state.get('input_file_path'),
                            'selection': state.get('script_generation_selection'),
                            'options': state.get('script_generation_options'),
                            'config_sha256': hashlib.sha256(
                                (harness.root / 'config.json').read_bytes()).hexdigest()}
                with patch_family(SCRIPT_ROUTER_FAMILY, 'apply_book_state_locked', side_effect=racing):
                    with self.assertRaises(HTTPException) as raised:
                        script.apply_manual_recovery([
                            {'n': index, 'speaker': 'MIRA'} for index in detail['batch_indices']],
                            'manual', admission_snapshot=snapshot)
                after = self._protected(harness)
                self.assertEqual(409, raised.exception.status_code)
                self.assertEqual(before, after)
                self._record(case, harness, expected={'status': 409, 'artifacts_preserved': True},
                             observed={'status': raised.exception.status_code,
                                       'artifacts_preserved': before == after},
                             receipt_path=receipt_path)


class AdmittedSegmentCutTests(unittest.TestCase):
    PREFIX = (
        '“Yes” said MIRA, holding up Exhibit Q to the jurors’ faces. '
        + 'The jury reviewed the documents and heard further details from the clerk. ' * 7
        + 'MIRA yelled “Run!” (her sole warning) and '
    )
    CUTS = (('stopped. The badge read the Rev. Green. They dashed past the Rev.', ' Green.'),
            ('stopped. The badge read the Rev. Green. They dashed past the Rev.', ' Green, who had stayed.'),
            ('stopped. The badge read the Rev. Green. They dashed past the Rev.', ' Green; she had stayed.'),
            ('stopped. The badge read the Rev. Green. They dashed past the Rev.', ' Green: she had stayed.'),
            ('ran across the flooded.', ' road.'),
            ('ran through the blocked.', ' tunnel.'))
    CLEAN_BOUNDARIES = (
        ('stopped. Rev. Green-Cruz walked home. They dashed past the Rev.', ' Green, who stayed.'),
        ('stopped. Rev. Green-Cruz walked home. They dashed past the Rev.', ' Green; she stayed.'),
        ('stopped. Rev. Green-Cruz walked home. They dashed past the Rev.', ' Green: she stayed.'),
        ('dashed past the Rev.', ' Nora waited by the gate.'),
        ('walked up to the Rev.', ' Omar turned.'),
        ('ran across the landing.', ' damn.'),
        ('ran through the crossing.', ' blast.'),
    )

    def _admit(self, source, following, *, auto=False, quote_gate=True):
        size = len(source)
        config = _config(custom_chunk=size, force_segment_llm=not auto)
        if not quote_gate:
            config['generation']['three_pass_quoted_must_be_spoken'] = False
            config['generation']['three_pass_unquoted_must_be_narrator'] = False
        book = source + following
        records = split_into_chunk_records(book, size)
        self.assertEqual(source, records[0]['text'])
        if following:
            self.assertEqual(following.strip(), records[1]['text'])
            self.assertEqual(not following.startswith('\n\n'),
                             records[0]['continues_paragraph_to_next'])
        harness = _Harness({}, config=config, source_text=book)
        self.addCleanup(harness.close)
        # Seal the historical planner's receipt, then run current code normally.
        canonical = script.three_pass_run_spec.canonical_spec

        def old_spec(**kwargs):
            return canonical(**dict(kwargs, relocate_source_cuts=False))

        with patch.object(script.three_pass_run_spec, 'canonical_spec', old_spec):
            command, _, _, receipt = harness.admit()
        self.assertNotIn('relocate_source_cuts', receipt['spec'])
        self.assertEqual(worker.get_segment_chunk_digests(records),
                         receipt['spec']['chunk_digests'])
        return harness, command

    def test_saved_cut_requires_a_complete_independently_attested_name(self):
        from pass_quality import get_admitted_segment_cut, is_completed_prefix_matching
        printed_question = 'Her plaque displayed “Rev. Ibarra”?'
        rows = split_outer_quote_regions(printed_question)
        self.assertTrue(is_completed_prefix_matching(rows, [printed_question], 1))
        self.assertFalse(is_completed_prefix_matching(rows[:-1], [printed_question], 1))
        self.assertFalse(is_completed_prefix_matching(rows[:-1] + [{'text': '!'}], [printed_question], 1))
        cases = [
            ("The nameplate displayed the Rev. Glen-West.", "Glen-West", True),
            ("The nameplate displayed the Rev. Glen-West.", "Glen", False),
            ("Her badge proclaimed the Rev. D’Arcy.", "D'Arcy", True),
            ("Her badge proclaimed the Rev. D’Arcy.", "D", False),
            ("His full name was the Rev. José.", "Jose\u0301", True),
            ("His full name was the Rev. Jose\u0301.", "Jose", False),
            ("Her card read “Consulting physician to the Rev. Wren.”", "Wren", True),
            ("Her card read “Summon the physician to the Rev. Wren.”", "Wren", False),
            ("The badge never proclaimed the Rev. Wren.", "Wren", False),
            ("The badge listed the bearer’s post. It read “Escort to the Rev. Ash.”", "Ash", True),
            ("The badge listed the bearer's post. It read “Report to the Rev. Ash.”", "Ash", False),
            ("The badge listed the post of one officer. The badge read “Escort to the Rev. Ash.”", "Ash", True),
            ("The badge listed two orders. The badge read “Escort to the Rev. Ash.”", "Ash", False),
            ("The badge listed the bearer’s post. It read “Do not report to Rev. Ash.”", "Ash", False),
            ("Her card displayed Rev. Glen‑West — in black ink.", "Glen-West", True),
            ("Her card displayed Rev. Glen‑West Mason — in black ink.", "Glen-West", False),
            ("Her card displayed Rev. Glen‑West — in black ink.", "Glen", False),
            ("Her card displayed Rev. D’Arcy‑Li—in ink.", "D'Arcy-Li", True),
            ("Her card displayed Rev. D’Arcy‑Li (in ink).", "D'Arcy-Li", True),
            ("Her card displayed Rev. D’Arcy‑Li’s mark.", "D'Arcy-Li", False),
            ("Her card displayed Rev. D’Arcy‑Li-Voss (in ink).", "D'Arcy-Li", False),
            ("Rev. Ibarra appeared on her badge.", "Ibarra", True),
            ("Rev. Ibarra appeared nowhere on her badge.", "Ibarra", False),
            ("Rev. Ibarra appeared on her badge in brass letters.", "Ibarra", True),
            ("Rev. Ibarra signed the parish ledger.", "Ibarra", True),
            ("Rev. Ibarra signed the parish ledger?", "Ibarra", False),
            ("Rev. Ibarra Reed signed the ledger.", "Ibarra", False),
            ("Rev. Ibarra signed the ledger, the clerk claimed.", "Ibarra", False),
            ("Her plaque displayed Rev. Ibarra, an attendant guessed.", "Ibarra", False),
            ("Rev. Ibarra opened the heavy door.", "Ibarra", True),
            ("Rev. Ibarra wrote the final entry.", "Ibarra", True),
            ("Rev. Ibarra would have opened the door.", "Ibarra", False),
            ("They claimed that Rev. Ibarra signed the ledger.", "Ibarra", False),
            ("The door sign showed Rev. Ibarra just above the latch.", "Ibarra", True),
            ("Her sign showed Rev. Ibarra behind the bent hinge.", "Ibarra", True),
            ("Her sign showed Rev. Ibarra in a discussion about black ink.", "Ibarra", False),
            ("Rev. Ibarra never took the keys in her elaborate fantasy.", "Ibarra", False),
            ("Rev. Ibarra wrote a story about a fictional priest.", "Ibarra", True),
            ("The inscription read Rev. Ibarra in fine silver lettering.", "Ibarra", True),
            ("The roster listed Rev. Ibarra under Visiting Clergy.", "Ibarra", True),
            ("The roster listed Rev. Ibarra under a heading in her fictional scene.", "Ibarra", False),
            ("The plaque displayed Rev. Ibarra in a fantasy he described.", "Ibarra", False),
            ("The plaque displayed Rev. Ibarra a little unevenly across the bottom.", "Ibarra", True),
            ("The sign said “Rev. Ibarra.”, as the photograph confirmed.", "Ibarra", True),
            ("The sign said “Rev. Ibarra.”, as the porter guessed.", "Ibarra", False),
            ("The sign said “Rev. Ibarra.” Or so the porter guessed.", "Ibarra", False),
            ("Her sign read Rev. Ibarra, Jr., in gold letters.", "Ibarra", False),
            ("The imaginary plaque showed Rev. Ibarra in fine lettering.", "Ibarra", False),
            ("Rev. Ibarra said “Come.” So the elderly witness insisted.", "Ibarra", False),
            ("Rev. Ibarra said “Come.” The elderly witness claimed a seat.", "Ibarra", True),
            ("The sign read “Rev. Ibarra.” Only in her dream, that is.", "Ibarra", False),
            ("The sign read “Rev. Ibarra.” In her dream, a ship sank at sea.", "Ibarra", True),
            ("Rev. Ibarra took hold as a proposed name for the ferry.", "Ibarra", False),
            ("Rev. Ibarra wrote down Copper as a name for the ferry.", "Ibarra", True),
            ("Rev. Ibarra said “Stay.” That was an unverified claim by the witness.", "Ibarra", False),
            ("The sign read “Rev. Ibarra.” It bore those words only during rehearsal.", "Ibarra", False),
            ("Rev. Ibarra never caught the bell rope.", "Ibarra", True),
            ("Rev. Ibarra never caught on as the bell’s nickname.", "Ibarra", False),
            ("Rev. Ibarra came to be used as a name for the ferry.", "Ibarra", False),
            ("Rev. Ibarra did not call for his coat.", "Ibarra", True),
            ("Rev. Ibarra did not call to mind a real clergyman.", "Ibarra", False),
            ("Rev. Ibarra did not count among the names for the cart.", "Ibarra", False),
            ("Rev. Ibarra did not count the candles.", "Ibarra", True),
            ("Rev. Ibarra did not count as a real person in the index.", "Ibarra", False),
            ("Rev. Ibarra referred to his own work in the lecture.", "Ibarra", True),
            ("Rev. Ibarra referred to his own work. The name referred to the book.", "Ibarra", False),
            ("Rev. Ibarra lowered the shutters they could reach.", "Ibarra", True),
            ("Rev. Ibarra might have lowered the shutters they could reach.", "Ibarra", False),
            ("Rev. Ibarra told the porter she could go.", "Ibarra", True),
            ("Rev. Ibarra said that the porter could go, if the witness was right.", "Ibarra", False),
            ("Rev. Ibarra was carrying the bell.", "Ibarra", True),
            ("Had Rev. Ibarra swept the stairs?", "Ibarra", False),
            ("Rev. Ibarra swept the stairs.", "Ibarra", True),
            ("The sign showed Rev. Ibarra in cramped handwriting below the crest.", "Ibarra", True),
            ("The sign showed Rev. Ibarra in purported handwriting below the crest.", "Ibarra", False),
            ("Rev. Ibarra said “Stay.” This was merely the witness’s allegation.", "Ibarra", False),
            ("Rev. Ibarra said “Stay.” The witness’s allegation concerned the gate.", "Ibarra", True),
            ("The sign read “Rev. Ibarra.” In her dream, it snowed.", "Ibarra", True),
            ("The sign read “Rev. Ibarra.” In her dream, it bore that name.", "Ibarra", False),
            ("The sign read “Rev. Ibarra.” Those were the words she had imagined.", "Ibarra", False),
            ("The sign read “Rev. Ibarra.” Those were the words she had engraved.", "Ibarra", True),
            ("The sign read “Rev. Ibarra.” Only during rehearsal did the sign bear those letters.", "Ibarra", False),
            ("The sign read “Rev. Ibarra.” Only during rehearsal did the drummer wear gloves.", "Ibarra", True),
            ("Rev. Ibarra rescued a child at the gate.", "Ibarra", True),
            ("Rev. Ibarra had not rescued a child at the gate.", "Ibarra", True),
            ("Rev. Ibarra symbolized a child in the riddle.", "Ibarra", False),
            ("Rev. Ibarra patiently caught the ball.", "Ibarra", True),
            ("Rev. Ibarra Reed patiently caught the ball.", "Ibarra", False),
            ("Rev. Ibarra had not found the keys.", "Ibarra", True),
            ("Rev. Ibarra had not been the name on the badge.", "Ibarra", False),
            ("Rev. Ibarra never referred to her earlier posting.", "Ibarra", True),
            ("Rev. Ibarra never referred to anyone outside the play.", "Ibarra", False),
            ("Her plaque displayed Rev. Ibarra quite neatly to the left of the seal.", "Ibarra", True),
            ("Her imaginary plaque displayed Rev. Ibarra quite neatly to the left of the seal.", "Ibarra", False),
            ("Her sign showed Rev. Ibarra at the top of the nameplate.", "Ibarra", True),
            ("Did her sign show Rev. Ibarra at the top of the nameplate?", "Ibarra", False),
            ("Rev. Ibarra quietly put the key away.", "Ibarra", True),
            ("Rev. Ibarra Rose put the key away.", "Ibarra", False),
            ("Rev. Ibarra never worked in the vestry.", "Ibarra", True),
            ("Rev. Ibarra didn't take the key.", "Ibarra", True),
            ("Rev. Ibarra did not exist outside her imagination.", "Ibarra", False),
            ("Rev. Ibarra never appeared on her badge.", "Ibarra", False),
            ("Rev. Ibarra wrote “Why?” in the ledger.", "Ibarra", True),
            ("Rev. Ibarra wrote “Yes.” in the ledger?", "Ibarra", False),
            ("“Listen. Rev. Ibarra took the key,” she speculated.", "Ibarra", False),
            (printed_question, "Ibarra", False),
            ("Her bronze tablet displayed Rev. Ibarra in raised gold letters.", "Ibarra", True),
            ("Her bronze tablet displayed Rev. Ibarra in raised gold letters?", "Ibarra", False),
            ("Her bronze tablet displayed Rev. Ibarra Reed in raised gold letters.", "Ibarra", False),
            ("Rev. Ibarra read the parish notice aloud by the door.", "Ibarra", True),
            ("Rev. Ibarra read the parish notice aloud by the door, didn't she?", "Ibarra", False),
            ("Her plaque displayed “Rev. Ibarra.” in gold letters.", "Ibarra", True),
            ("Her plaque displayed “Rev. Ibarra.” in gold letters?", "Ibarra", False),
            ("Her plaque displayed “Rev. Ibarra.” only in his imagination.", "Ibarra", False),
            ("Her plaque displayed “Rev. Ibarra.” Nobody noticed.", "Ibarra", True),
            ("Her plaque displayed Rev. Ibarra?", "Ibarra", False),
            ("Her plaque displayed Rev. Ibarra, if the witness was right.", "Ibarra", False),
            ("Her plaque displayed Rev. Ibarra, or so they claimed.", "Ibarra", False),
            ("Rev. Ibarra appeared on neither badge.", "Ibarra", False),
            ("Rev. Ibarra appeared only in her imagination.", "Ibarra", False),
            ("Rev. Ibarra appeared on her badge only in a dream.", "Ibarra", False),
            ("Rev. Ibarra signed the register.", "Ibarra", True),
            ("Rev. Ibarra signed no register.", "Ibarra", True),
            ("Her plaque clearly identified her as Rev. Ibarra.", "Ibarra", True),
            ("Her plaque mistakenly identified her as Rev. Ibarra.", "Ibarra", False),
            ("Rev. Leal was her name.", "Leal", True),
            ("Rev. Leal was never her name.", "Leal", False),
            ("Rev. Leal was not her name.", "Leal", False),
            ("Rev. Leal was the wrong name.", "Leal", False),
            ("They called him the Rev. Hale until he had retired.", "Hale", True),
            ("They called him the Rev. Hale left the room.", "Hale", False),
            ("They called him the Rev. March until I give the signal.", "March", False),
        ]
        plaque = ('The copper plaque read “Rev. Alder.” In reality it was blank. '
                  'Only in his dream could he read those letters on it. ')
        two_plaques = ('There were two plaques, a copper one beside the fountain '
                      'and an iron one near the bridge. ' + plaque)
        for setup, history, attested in (
                (plaque, 'She had sanded the lettering off it before the doors opened.', True),
                (plaque, 'She had sanded the lettering off the iron plaque before the doors opened.', False),
                (plaque, 'She erased the letters from it long before the sale.', True),
                (plaque, 'She erased the letters from it in her dream.', False),
                (plaque, 'The keeper removed the inscription before the children could see it.', True),
                (plaque, 'The keeper might have removed the inscription before the children saw it.', False),
                (plaque, 'The keeper removed the inscription before they could see it, or so she claimed.', False),
                (plaque, 'It had been stripped of its inscription reading “Rev. Alder.”', True),
                (plaque, 'It had been stripped of its inscription reading “Rev. Ash.”', False),
                (two_plaques, 'The plaque had been stripped of its inscription beside the fountain.', True),
                (two_plaques, 'The plaque had been stripped of its inscription near the bridge.', False),
                (two_plaques, 'The plaque had been stripped of its inscription.', False),
                (plaque, 'The plaque had been stripped of its inscription in the fire.', True),
                (plaque, 'The plaque had been stripped of its inscription in the dream.', False),
                (plaque, 'The plaque had been stripped of its inscription, which read “Rev. Alder.”', True),
                (plaque, 'The plaque had been stripped of its inscription, which read “Rev. Ash.”', False)):
            cases.append((setup + history, 'Alder', attested))
        stone = ('The stone read “Rev. Vale.” Only in her dream could she read those words on the stone. '
                 'In reality it was blank. ')
        compound = ('The copper plaque read “Rev. Vale.” In reality the copper plaque was blank, '
                    'and only in her dream could she read those letters on it.')
        for setup, attested in (
                (stone + 'The mason had erased the inscription from the stone after the parish chose not to reopen the chapel.', True),
                (stone + 'The mason had not erased the inscription from the stone after the parish closed.', False),
                (stone + 'The mason had erased the inscription from the stone after the parish chose not to reopen, or so she claimed.', False),
                (stone + 'The mason had erased the inscription from the stone in her dream.', False),
                (compound, False),
                ('The copper plaque read “Rev. Vale.” Only in her dream could she read those letters on the copper plaque, and in reality it was blank.', False),
                (compound + ' The letters she remembered had worn away in the winter storms.', True),
                (compound + ' The letters she remembered had worn away in her dream.', False),
                (compound + ' The letters she remembered had not worn away in the winter storms.', False),
                ('Rev. Vale spoke “North Wind” softly as a proposed name for the ferry.', True),
                ('Rev. Vale read “North Wind” smoothly as a proposed name for the ferry.', True),
                ('Rev. Vale read smoothly as a proposed name for the ferry.', False),
                ('Rev. Vale spoke softly as a proposed name for the ferry.', False),
                ('Rev. Vale spoke “North Wind” allegedly as a proposed name for the ferry.', False),
                ('Rev. Vale caught on a protruding nail, tearing her sleeve as she fell.', True),
                ('Rev. Vale caught on a broken rail, dangling by her coat as she reached for the rope.', True),
                ('Rev. Vale caught on as a nickname at the parish supper.', False),
                ('Rev. Vale caught on the following year, becoming a favorite among the crew.', False),
                ('Rev. Vale caught on a protruding nail, tearing her sleeve, or so she claimed.', False),
                ('Rev. Vale caught on a protruding nail, tearing her sleeve, an invented detail.', False)):
            cases.append((setup, 'Vale', attested))
        for setup, surname, expected in cases:
            with self.subTest(setup=setup, surname=surname):
                left = setup + ' She walked past the Rev.'
                records = split_into_chunk_records(left + ' ' + surname + '.', len(left))
                self.assertEqual(expected, bool(get_admitted_segment_cut(
                    records, 0, quoted_must_be_spoken=True, unquoted_must_be_narrator=True)))

    def test_fresh_batch_worker_uses_preflight_chunks_on_repeated_execution(self):
        left = 'The badge read the Rev. Ash. ' + self.PREFIX + 'hurried past the Rev.'
        book = left + ' Ash. The bell rang.'
        config = _config(custom_chunk=len(left))
        harness = _Harness({}, config=config, source_text=book)
        self.addCleanup(harness.close)
        settings = worker.resolve_three_pass_generation_settings(config)
        params = worker.get_three_pass_run_params(config, {'context_length': 32768},
                                                  generation_settings=settings)
        chunks, *_ = worker.get_three_pass_planning_entries(book, settings, params)
        report = script.get_batch_script_source_preflight(
            {'input_path': str(harness.source)}, book, settings, 32768, None, NO_CAST_YET)
        self.assertEqual(2, report['chunk_count'])
        self.assertIn('past the Rev. Ash.', chunks[-1])
        output = str(harness.root / 'batch.json')
        command = script.build_generate_script_command(str(harness.source), output_path=output)
        self.assertNotIn('--run-spec-receipt', command)
        for _ in range(2):
            self.assertEqual(0, harness.worker(command, _factory(_payloads())))
            checkpoint = worker.load_generation_delta_checkpoint(worker.three_pass_checkpoint_path(output))
            self.assertEqual([r for chunk in chunks for r in split_outer_quote_regions(chunk)],
                             checkpoint['segmented'])

    def test_batch_interruption_checks_the_selected_output_at_every_admission(self):
        left = 'Her badge read Rev. Ochoa. ' + self.PREFIX + 'hurried past the Rev.'
        source = left + ' Ochoa. “Run!” her brother called.'
        harness = _Harness({}, config=_config(custom_chunk=len(left)), source_text=source)
        self.addCleanup(harness.close)
        output = harness.root / 'book.json'
        checkpoint = Path(three_pass_checkpoint_path(str(output)))
        command = script.build_generate_script_command(str(harness.source), output_path=str(output))
        request = script.BatchScriptRequest(tasks=[{'filename': 'book.txt'}])
        api = '/api/generate_script/batch'
        save = worker._save_three_pass_checkpoint

        class Interrupted(BaseException):
            pass

        def stop_at_prefix(*args, **kwargs):
            result = save(*args, **kwargs)
            if args[2] == 'segment' and args[4] == 1:
                raise Interrupted
            return result

        with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(harness.root)), \
                patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPTS_DIR', str(harness.root)):
            self.assertEqual(200, harness.api('post', api + '/preflight', request.model_dump()).status_code)
            prepared, = script.get_prepared_batch_script_jobs(request)
            self.assertEqual(str(output), prepared['output_path'])
            # Simulate a writer that predates relocation and the saved-cut gate.
            with patch_family(THREE_PASS_FAMILY, 'get_admitted_segment_cut', return_value=None), \
                    patch.object(worker, '_save_three_pass_checkpoint', stop_at_prefix), \
                    self.assertRaises(Interrupted):
                harness.worker([v for v in command if v != '--relocate-source-cuts'], _factory(_payloads()))
            prior = worker.load_generation_delta_checkpoint(checkpoint)
            self.assertEqual(1, prior['chunks_done'])
            self.assertNotIn('relocate_source_cuts', prior['fingerprint'])
            self.assertEqual(split_outer_quote_regions(left), prior['segmented'])
            checkpoint.with_name(checkpoint.name + '.lock').unlink()

            def snapshot():
                return {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
                        for p in harness.root.rglob('*') if p.is_file()}

            before = snapshot()
            for route in ('/preflight', '/start'):
                response = harness.api('post', api + route, request.model_dump())
                self.assertEqual(400, response.status_code)
                self.assertIn('continues this destination', response.json()['detail'])
            with self.assertRaisesRegex(ValueError, 'continues this destination'):
                script.build_batch_script_preflight([prepared])
            with self.assertRaisesRegex(ValueError, 'continues this destination'):
                script.ensure_batch_dispatch_sizing({**prepared, 'dispatch_context': 32768}, {'workers': 1}, harness.root)
            self.assertEqual(before, snapshot())
            calls = []
            self.assertEqual(1, harness.worker(command, _factory(_payloads(), calls=calls)))
            self.assertEqual([], calls)
            self.assertEqual(before[checkpoint.name], snapshot()[checkpoint.name])
            self.assertFalse(output.exists())

            output.write_text('already published')
            request.collision_policy = 'version'
            self.assertEqual(200, harness.api('post', api + '/preflight', request.model_dump()).status_code)
            versioned, = script.get_prepared_batch_script_jobs(request)
            self.assertEqual(str(harness.root / 'book_2.json'), versioned['output_path'])
            request.collision_policy = 'replace'
            self.assertEqual(400, harness.api('post', api + '/preflight', request.model_dump()).status_code)
            self.assertEqual('already published', output.read_text())
            self.assertFalse(list(harness.root.glob('*.bak*')))

            # A different source's checkpoint cannot dictate this source's layout.
            harness.source.write_text(source.replace('Her badge', 'His badge'))
            self.assertEqual(200, harness.api('post', api + '/preflight', request.model_dump()).status_code)
            self.assertEqual(before[checkpoint.name], snapshot()[checkpoint.name])

    def test_batch_refuses_failed_legacy_and_unmovable_fresh_cuts_before_dispatch(self):
        legacy_left = 'Her plaque displayed Rev. Valdés. ' + self.PREFIX + 'ran past the Rev.'
        fresh_left = ('Rev. Valdés walked along the lane '
                      + ' '.join(f'past marker {i} by the stone wall and' for i in range(18))
                      + ' hurried past the Rev.')
        short_right = 'Valdés. “Try again!” her brother said.'
        for legacy, left, right in ((True, legacy_left, short_right), (False, fresh_left, short_right)):
            with self.subTest(legacy=legacy):
                source = left + ' ' + right
                harness = _Harness({}, config=_config(custom_chunk=len(left), force_segment_llm=legacy),
                                   source_text=source)
                self.addCleanup(harness.close)
                output = harness.root / 'book.json'
                command = script.build_generate_script_command(str(harness.source), output_path=str(output))
                if legacy:
                    with patch_family(THREE_PASS_FAMILY, 'get_admitted_segment_cut', return_value=None):
                        calls = []
                        rc = harness.worker([v for v in command if v != '--relocate-source-cuts'],
                                            _factory(_payloads(), fail=('segment',), calls=calls))
                    self.assertEqual(1, rc)
                    self.assertIn('segment', calls)
                    ck = worker.load_generation_delta_checkpoint(three_pass_checkpoint_path(str(output)))
                    self.assertEqual(('segment_failed', 0), (ck['stage'], ck['chunks_done']))
                    self.assertNotIn('relocate_source_cuts', ck['fingerprint'])
                calls = []
                self.assertEqual(1, harness.worker(command + ['--preflight'], _factory(_payloads(), calls=calls)))
                with self.assertRaisesRegex(ValueError, 'continues this destination'):
                    script.get_completed_book_preflight_summary(str(output))
                self.assertEqual([], calls)
                self.assertFalse(list(harness.root.glob('book.json.preflight_first*')))
                request = {'tasks': [{'filename': 'book.txt'}]}
                with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(harness.root)), \
                        patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPTS_DIR', str(harness.root)), \
                        patch_family(SCRIPT_ROUTER_FAMILY, 'schedule_claimed_background_task') as schedule:
                    for route in ('preflight', 'start'):
                        response = harness.api('post', '/api/generate_script/batch/' + route, request)
                        self.assertEqual(400, response.status_code, response.text)
                        self.assertIn('continues this destination', response.json()['detail'])
                    schedule.assert_not_called()
                self.assertFalse(output.exists())
                self.doCleanups()

    def test_batch_sizing_binds_worker_bytes_and_preserves_upload_publication_guard(self):
        original = 'Mira stopped. “Go!” she said.'
        revised = 'Mira waited. “Yes!” she said.'
        for edit_at in ('before sizing', 'after sizing', 'during worker', 'until publication'):
            with self.subTest(edit_at=edit_at):
                harness = _Harness({}, source_text=original)
                self.addCleanup(harness.close)
                output = harness.root / 'book.json'
                request = script.BatchScriptRequest(tasks=[{'filename': 'book.txt'}])
                with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(harness.root)), \
                        patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPTS_DIR', str(harness.root)):
                    job, = script.get_prepared_batch_script_jobs(request)
                state = {'workers': 1, 'tasks': [{}], 'logs': []}
                size = script.ensure_batch_dispatch_sizing
                prepare = worker.get_prepared_source_with_preprocessing
                paths, calls = [], []

                def edit_at_sizing(job, state, directory):
                    if edit_at == 'before sizing':
                        harness.source.write_text(revised)
                    binding = size(job, state, directory)
                    if edit_at == 'after sizing':
                        harness.source.write_text(revised)
                    return binding

                def observe_source(path, *args, **kwargs):
                    paths.append(Path(path))
                    self.assertNotEqual(harness.source, paths[-1])
                    if edit_at in ('during worker', 'until publication'):
                        harness.source.write_text(revised)
                    result = prepare(path, *args, **kwargs)
                    self.assertEqual(expected, result[0])
                    if edit_at == 'during worker':
                        harness.source.write_text(original)
                    return result

                def dispatch(command, *args, **kwargs):
                    with patch.object(worker, 'get_prepared_source_with_preprocessing', observe_source):
                        return harness.worker(command, _factory(_payloads(), calls=calls)), []

                expected = revised if edit_at == 'before sizing' else original
                with patch_family(SCRIPT_ROUTER_FAMILY, 'ensure_batch_dispatch_sizing', edit_at_sizing), \
                        patch_family(SCRIPT_ROUTER_FAMILY, '_stream_subprocess_to_logs', side_effect=dispatch) as launch:
                    job = {**job, 'index': 0, 'dispatch_context': 32768}
                    if edit_at == 'after sizing':
                        with self.assertRaisesRegex(ValueError, 'changed after sizing'):
                            script._run_batch_script_job(job, state, None, 1)
                        launch.assert_not_called()
                        self.assertEqual([], calls)
                        self.assertFalse(Path(three_pass_checkpoint_path(str(output))).exists())
                        self.assertFalse(Path(three_pass_manifest_path(str(output))).exists())
                        self.assertFalse(output.exists())
                    else:
                        if edit_at == 'until publication':
                            with self.assertRaises(ValueError):
                                script._run_batch_script_job(job, state, None, 1)
                            self.assertFalse(output.exists())
                        else:
                            script._run_batch_script_job(job, state, None, 1)
                            self.assertEqual('done', state['tasks'][0]['status'])
                            rows = json.loads(output.read_bytes())
                            self.assertEqual([r['text'] for r in split_outer_quote_regions(expected)],
                                             [r['text'] for r in rows])
                        launch.assert_called_once()
                        self.assertEqual(['attribute', 'instruct'], calls)
                        self.assertEqual(1, len(paths))
                        self.assertFalse(paths[0].exists())
                self.doCleanups()

    def test_batch_worker_uses_the_configuration_that_sized_its_slot(self):
        for change in ('unchanged', 'chunk size', 'disable failover', 'TTS'):
            with self.subTest(change=change):
                harness = _Harness({}, config=_config(failover=True))
                self.addCleanup(harness.close)
                output = harness.root / 'out.json'
                job = {'index': 0, 'filename': 'book.txt', 'input_path': str(harness.source),
                       'output_path': str(output), 'safe_stem': 'out', 'dispatch_context': 32768}
                state = {'workers': 1, 'tasks': [{}], 'logs': []}
                directories, calls = [], []

                def launch(command, *args, **kwargs):
                    source = Path(command[command.index('--batch-source-snapshot') + 1])
                    directories.append(source.parent)
                    changed = copy.deepcopy(harness.config)
                    if change == 'chunk size':
                        changed['generation']['three_pass_chunk_size'] = 850
                    elif change == 'disable failover':
                        changed['llm_failover'] = False
                    elif change == 'TTS':
                        changed['tts'] = {'mode': 'external', 'url': 'http://example.invalid/'}
                    atomic_json_write(changed, harness.root / 'config.json')
                    return harness.worker(command, _factory(_payloads(), calls=calls)), []

                with patch_family(SCRIPT_ROUTER_FAMILY, '_stream_subprocess_to_logs', side_effect=launch):
                    script._run_batch_script_job(job, state, None, 1)
                self.assertEqual(1, len(directories))
                self.assertFalse(directories[0].exists())
                if change in ('chunk size', 'disable failover'):
                    self.assertEqual('failed', state['tasks'][0]['status'])
                    self.assertEqual([], calls)
                    for path in (output, three_pass_checkpoint_path(str(output)), three_pass_manifest_path(str(output))):
                        self.assertFalse(Path(path).exists())
                else:
                    self.assertEqual('done', state['tasks'][0]['status'])
                    self.assertEqual(['attribute', 'instruct'], calls)
                    self.assertEqual([row['text'] for row in split_outer_quote_regions(SOURCE)],
                                     [row['text'] for row in json.loads(output.read_bytes())])
                self.doCleanups()

    def test_batch_sizes_captured_source_cast_before_dispatching_two_workers(self):
        original = 'Anne left before noon. “Stay!” Mira said. The doorman waited.'
        edited = 'Anne left after lunch. “Leave!” Dana said. The porter watched.'
        sibling = 'Before noon, Sera paused. “Wait!” Mira said. The clerk nodded.'
        config = _config()
        config['generation']['cast_list_incremental'] = True
        harness = _Harness({}, config=config, source_text=edited)
        self.addCleanup(harness.close)
        (harness.root / 'neighbor.txt').write_text(sibling)
        for text, names in ((edited, ['DANA']), (original, ['MIRA'] + [
                f'LADY NORTH UPPER CASTLE WING {i}' for i in range(100)])):
            path = script.get_cast_list_path_for_digest(hashlib.sha256(text.encode()).hexdigest(), harness.root)
            script.save_cast_list(path, [{'name': name, 'aliases': []} for name in names])
        harness.states['batch_script'] = {'running': False, 'logs': [], 'cancel': False}
        context = 5944
        capacity = {'known': True, 'context': context, 'parallel': 2}
        pool_size = script._get_batch_script_workers
        preflight = script.get_batch_script_source_preflight
        estimates, launches, calls = [], [], []

        def select_workers(jobs, *, config):
            selected = pool_size(jobs, config=config)
            harness.source.write_text(original)
            return selected

        def size(job, text, settings, context, windows, cast_path):
            if job['filename'] != 'book.txt' or 'dispatch_context' not in job:
                return preflight(job, text, settings, context, windows, cast_path)
            harness.source.write_text(edited)
            try:
                report = preflight(job, text, settings, context, windows, cast_path)
                estimates.append(report['worst_predicted_tokens'])
                return report
            finally:
                harness.source.write_text(original)

        def run(command, *args, **kwargs):
            launches.append(Path(command[3]).name)
            return harness.worker(command, _factory(_payloads(), calls=calls)), []

        request = {'tasks': [{'filename': 'book.txt'}, {'filename': 'neighbor.txt'}]}
        route = '/api/generate_script/batch/'
        with (patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(harness.root)),
              patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPTS_DIR', str(harness.root)),
              patch.object(core, 'RUN_HISTORY_DIR', str(harness.root / 'runs')),
              patch_family(SCRIPT_ROUTER_FAMILY, '_init_task_log', return_value=str(harness.root / 'batch.log')),
              patch_family(SCRIPT_ROUTER_FAMILY, 'ensure_ideal_settings', return_value=(False, {}, 'fixture')),
              patch_family(SCRIPT_ROUTER_FAMILY, 'get_planned_request_context', return_value=capacity),
              patch_family(SCRIPT_ROUTER_FAMILY, '_get_batch_script_workers', select_workers),
              patch_family(SCRIPT_ROUTER_FAMILY, 'get_batch_script_source_preflight', size),
              patch_family(SCRIPT_ROUTER_FAMILY, 'schedule_claimed_background_task') as schedule,
              patch_family(SCRIPT_ROUTER_FAMILY, '_stream_subprocess_to_logs', run)):
            preview = harness.api('post', route + 'preflight', request)
            self.assertEqual(200, preview.status_code, preview.text)
            self.assertEqual(2, preview.json()['workers'])
            start = harness.api('post', route + 'start', request)
            self.assertEqual(200, start.status_code, start.text)
            _, _, callback, *args = schedule.call_args.args
            callback(*args)
        self.assertEqual(1, len(estimates))
        self.assertGreater(estimates[0], context // 2)
        self.assertEqual(['failed', 'done'], [row['status'] for row in harness.states['batch_script']['tasks']])
        self.assertEqual(['neighbor.txt'], launches)
        self.assertEqual(['attribute', 'instruct'], calls)
        refused = harness.root / 'book.json'
        for path in (refused, three_pass_checkpoint_path(str(refused)), three_pass_manifest_path(str(refused))):
            self.assertFalse(Path(path).exists())
        rows = json.loads((harness.root / 'neighbor.json').read_bytes())
        self.assertEqual([row['text'] for row in split_outer_quote_regions(sibling)], [row['text'] for row in rows])

    def test_batch_skips_invalid_source_and_dispatches_its_valid_neighbor(self):
        harness = _Harness({}, source_text='Mira stopped. “Go!” she said.')
        self.addCleanup(harness.close)
        saved = harness.root / 'skipped.json'
        saved.write_bytes(b'[]')
        (harness.root / 'skipped.txt').write_bytes(b'Bad text.\x01')
        request = {'tasks': [{'filename': name} for name in ('skipped.txt', 'book.txt')]}
        harness.states['batch_script'] = {'running': False, 'logs': [], 'cancel': False}
        capture = script._capture_and_validate_batch_script_source
        with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(harness.root)), \
                patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPTS_DIR', str(harness.root)), \
                patch.object(core, 'RUN_HISTORY_DIR', str(harness.root / 'runs')), \
                patch_family(SCRIPT_ROUTER_FAMILY, '_init_task_log', return_value=str(harness.root / 'batch.log')), \
                patch_family(SCRIPT_ROUTER_FAMILY, 'ensure_ideal_settings', return_value=(False, {}, 'fixture')), \
                patch_family(SCRIPT_ROUTER_FAMILY, '_capture_and_validate_batch_script_source', wraps=capture) as reads, \
                patch_family(SCRIPT_ROUTER_FAMILY, 'schedule_claimed_background_task') as schedule, \
                patch_family(SCRIPT_ROUTER_FAMILY, '_stream_subprocess_to_logs',
                             side_effect=lambda cmd, *a, **kw: (harness.worker(cmd, _factory(_payloads())), [])):
            pre = harness.api('post', '/api/generate_script/batch/preflight', request)
            self.assertEqual(200, pre.status_code, pre.text)
            self.assertEqual(['book.txt'], [row['filename'] for row in pre.json()['books']])
            start = harness.api('post', '/api/generate_script/batch/start', request)
            self.assertEqual(200, start.status_code, start.text)
            _, _, callback, *args = schedule.call_args.args
            callback(*args)
            self.assertEqual(['skipped', 'done'], [row['status'] for row in harness.states['batch_script']['tasks']])
            self.assertEqual({'book.txt'}, {call.args[0]['filename'] for call in reads.call_args_list})
            self.assertEqual(b'[]', saved.read_bytes())
            rows = json.loads((harness.root / 'book.json').read_bytes())
            self.assertEqual(['Mira stopped.', 'Go!', 'she said.'], [row['text'] for row in rows])

    def test_batch_preflight_refuses_unowned_evidence_and_source_output_aliases(self):
        harness = _Harness({}, source_text=self.PREFIX + 'stopped.')
        self.addCleanup(harness.close)
        output = harness.root / 'book.json'
        checkpoint = Path(three_pass_checkpoint_path(str(output)))
        request = {'tasks': [{'filename': 'book.txt'}], 'collision_policy': 'replace'}
        route = '/api/generate_script/batch/preflight'
        with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(harness.root)), \
                patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPTS_DIR', str(harness.root)):
            original = harness.source.read_bytes()
            output.symlink_to(harness.source)
            response = harness.api('post', route, request)
            self.assertEqual(400, response.status_code)
            self.assertIn('must not replace its source', response.text)
            output.unlink()

            command = script.build_generate_script_command(str(harness.source), output_path=str(output))
            saved = harness.root / 'saved.json'
            saved.write_text('{}')
            checkpoint.symlink_to(saved)
            response = harness.api('post', route, request)
            self.assertEqual(400, response.status_code)
            self.assertIn('plain path', response.text)
            checkpoint.unlink()

            for evidence, message in (({worker.CHECKPOINT_DIGEST: 'f' * 64}, 'admitted run spec'),
                                      ({'fingerprint': {}}, 'invalid fingerprint')):
                saved.write_text(json.dumps(evidence))
                saved.replace(checkpoint)
                before = checkpoint.read_bytes()
                response = harness.api('post', route, request)
                self.assertEqual(400, response.status_code)
                self.assertIn(message, response.text)
                calls = []
                self.assertIn(message, str(harness.worker(command, _factory(_payloads(), calls=calls))))
                self.assertEqual([], calls)
                self.assertEqual(before, checkpoint.read_bytes())
            self.assertEqual(original, harness.source.read_bytes())
            self.assertFalse(output.exists())

    def test_legacy_failed_checkpoint_status_matches_admission(self):
        for badge, blocked in (('Ash', True), ('Ash-West', False)):
            with self.subTest(badge=badge):
                left = f'The badge read the Rev. {badge}. ' + self.PREFIX + 'hurried past the Rev.'
                harness = _Harness({}, config=_config(custom_chunk=len(left)), source_text=left + ' Ash.')
                try:
                    # Only the initial native writer predates the saved-cut guard.
                    with patch_family(THREE_PASS_FAMILY, 'get_admitted_segment_cut', return_value=None):
                        self.assertEqual(1, harness.worker(harness.admit_legacy(),
                            _factory(_payloads(), fail=('attribute',)), policy='fail'))
                    before = harness.snapshot()
                    self.assertIsNone(before['receipt'])
                    for route in ('/recovery', '/recovery?include_detail=true', '/recovery/detail'):
                        response = harness.api('get', '/api/generate_script' + route)
                        self.assertEqual(200, response.status_code)
                        self.assertEqual(not blocked, response.json()['recoverable'])
                        self.assertEqual(blocked, bool(response.json().get('start_over_required')))
                        self.assertEqual(before, harness.snapshot())
                    response = harness.api('post', '/api/generate_script/retry', {})
                    self.assertEqual(409 if blocked else 200, response.status_code, response.text)
                    if blocked:
                        self.assertEqual(before, harness.snapshot())
                        self.assertFalse(harness.scheduled)
                    else:
                        receipt = script.run_spec_receipt.load_receipt(harness.root)
                        self.assertEqual(worker.get_segment_chunk_digests(split_into_chunk_records(
                            left + ' Ash.', len(left))), receipt['spec']['chunk_digests'])
                finally:
                    harness.close()

    def test_interrupted_pre_receipt_prefix_uses_verified_source_before_dispatch(self):
        source = 'Her badge read Rev. Reed. ' + self.PREFIX + 'ran past the Rev.'
        harness = _Harness({}, config=_config(custom_chunk=len(source)), source_text=source + ' Reed.')
        self.addCleanup(harness.close)
        command = harness.admit_legacy()
        save = worker._save_three_pass_checkpoint

        class Interrupted(BaseException):
            pass

        def interrupt(*args, **kwargs):
            save(*args, **kwargs)
            if args[2] == 'segment' and args[4] == 1:
                raise Interrupted

        with self.assertRaises(Interrupted), patch_family(THREE_PASS_FAMILY, 'get_admitted_segment_cut', return_value=None), \
                patch.object(worker, '_save_three_pass_checkpoint', interrupt):
            harness.worker(command, _factory(_payloads()))
        before = harness.snapshot()
        self.assertIsNone(before['manifest'])
        self.assertIsNone(before['receipt'])
        checkpoint = self._checkpoint(harness)
        token = script.get_script_recovery_token(checkpoint)
        self._assert_cut_reads(harness, checkpoint)
        for route, payload in (('', {}), ('/retry', {}), ('/inject', {'entries': []})):
            response = harness.api('post', '/api/generate_script' + route, payload)
            self.assertEqual(409, response.status_code)
            self.assertIn('splits a destination', response.text)
        calls = []
        self.assertEqual(1, harness.worker(command, _factory(_payloads(), calls=calls)))
        self.assertFalse(calls)
        self.assertFalse(harness.scheduled)
        self.assertEqual(before, harness.snapshot())
        self.assertEqual(token, script.get_script_recovery_token(self._checkpoint(harness)))

        # With no reconstruction evidence, keep the older Generate path.
        state_path = harness.root / 'state.json'
        original = state_path.read_bytes()
        state = json.loads(original)
        state.pop('script_generation_options')
        atomic_json_write(state, state_path)
        self.assertFalse(harness.api('get', '/api/generate_script/recovery').json().get('start_over_required'))
        self.assertEqual(200, harness.api('post', '/api/generate_script', {}).status_code)
        self.assertEqual(1, len(harness.scheduled))

    def test_fresh_receipt_moves_only_the_risky_cut_and_reopens_exact_rows(self):
        left = self.PREFIX + 'hurried past the Rev.'
        book = left + '   Flint. She closed the gate.'
        size = len(left)
        records = split_into_chunk_records(book, size, relocate_source_cuts=True)
        texts = [record['text'] for record in records]
        self.assertEqual([left[:left.rindex(' MIRA yelled')], book[book.rindex('MIRA yelled'):]], texts)
        self.assertEqual(book, ' '.join(texts))
        self.assertTrue(all(len(text) <= size for text in texts))
        harness = _Harness({}, config=_config(custom_chunk=size, force_segment_llm=True),
                           source_text=book)
        self.addCleanup(harness.close)
        command, _, _, receipt = harness.admit()
        self.assertTrue(receipt['spec']['relocate_source_cuts'])
        self.assertEqual(worker.get_segment_chunk_digests(records), receipt['spec']['chunk_digests'])
        self.assertEqual(1, harness.worker(command, _factory(_payloads(), fail=('segment',))))
        response, rows = self._paste(harness, texts[0])
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(rows, self._checkpoint(harness)['segmented'])
        retry = harness.api('post', '/api/generate_script', {})
        self.assertEqual(200, retry.status_code, retry.text)
        # Fixed provider response with two separate narration rows after speech.
        # The abbreviation and the original internal whitespace belong to one row.
        provider_rows = [
            {'type': 'NARRATOR', 'text': 'MIRA yelled'},
            {'type': 'SPOKEN', 'text': 'Run!'},
            {'type': 'NARRATOR', 'text': '(her sole warning) and hurried past the Rev.   Flint.'},
            {'type': 'NARRATOR', 'text': 'She closed the gate.'},
        ]
        calls = []
        payloads = dict(_payloads(), segment_by_source={texts[1]: provider_rows})
        self.assertEqual(0, harness.worker(harness.scheduled[-1][4], _factory(payloads, calls=calls)))
        self.assertIn('segment', calls)
        self.assertEqual(rows + provider_rows, self._checkpoint(harness)['segmented'])
        self.assertEqual([r['text'] for r in rows + provider_rows], [r['text'] for r in harness.rows()])

    def test_fresh_planner_keeps_unrelated_and_unmovable_cuts(self):
        for left, following in (
            (self.PREFIX + 'hurried past the Rev.', ' Nora waited by the gate.'),
            (self.PREFIX + 'ran to the landing.', ' Damn.'),
            (self.PREFIX + 'read “Go past the Rev. Swift.”', ' Next came the morning.'),
            (self.PREFIX + 'hurried past the Rev.', '\n\nFlint.'),
            ('Mara ' + 'followed ' * 70 + 'the trail past the Rev.', ' Flint.'),
            ('Wait. Mara ' + 'followed ' * 70 + 'the trail past the Rev.', ' Blackwood.'),
        ):
            with self.subTest(tail=left[-35:], following=following[:15]):
                book, size = left + following, len(left)
                self.assertEqual(split_into_chunk_records(book, size),
                                 split_into_chunk_records(book, size, relocate_source_cuts=True))

    def test_fresh_bounded_split_relocates_overflowing_right_and_preserves_prior_receipts(self):
        padding = 'The clerk checked the clock above the empty desk and set the papers in order. ' * 8
        left = (padding + '“Yes” she said, holding up Exhibit Q to the jurors’ faces. '
                'MIRA yelled “Run!” (her sole warning) and dashed past the Rev.')
        opening = 'Green. The watchman watched '
        filler = ('the waves turning beneath the harbor lights and ' * 100)[:len(left) - len(opening) - 1]
        right = opening + filler.rsplit(' ', 1)[0].removesuffix(' and') + '.'
        book, size = left + ' ' + right, len(left)
        self.assertEqual(745, size)
        self.assertEqual(744, len(right))
        prior_records = split_into_chunk_records(book, size, relocate_source_cuts=True, allow_split=False)
        self.assertEqual([left, right], [record['text'] for record in prior_records])
        split_records = split_into_chunk_records(book, size, relocate_source_cuts=True)
        texts = [record['text'] for record in split_records]
        self.assertEqual(3, len(texts))
        self.assertEqual(book, ' '.join(texts))
        self.assertTrue(all(len(text) <= size for text in texts))
        self.assertEqual('MIRA yelled “Run!” (her sole warning) and dashed past the Rev. Green.', texts[1])
        self.assertEqual((False, True), (split_records[0]['continues_paragraph_from_previous'],
                                         split_records[0]['continues_paragraph_to_next']))
        self.assertEqual((True, True), (split_records[1]['continues_paragraph_from_previous'],
                                        split_records[1]['continues_paragraph_to_next']))
        self.assertEqual((True, False), (split_records[2]['continues_paragraph_from_previous'],
                                         split_records[2]['continues_paragraph_to_next']))

        # Fresh admission seals the current policy with the 3-chunk layout.
        harness = _Harness({}, config=_config(custom_chunk=size, force_segment_llm=True), source_text=book)
        self.addCleanup(harness.close)
        command, _, _, receipt = harness.admit()
        self.assertEqual(worker.CONTEXT_BINARY_RANK_CUT_PLAN, receipt['spec']['relocate_source_cuts'])
        self.assertNotIn('auto_quote_parser', receipt['spec'])
        self.assertEqual(worker.get_segment_chunk_digests(split_records), receipt['spec']['chunk_digests'])
        self.assertEqual(1, harness.worker(command, _factory(_payloads(), fail=('segment',))))
        response, rows = self._paste(harness, texts[0])
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(200, harness.api('post', '/api/generate_script/retry', {}).status_code)
        mapping = {t: split_outer_quote_regions(t) or [{'type': 'NARRATOR', 'text': t}] for t in texts}
        self.assertEqual(0, harness.worker(harness.scheduled[-1][4],
                                           _factory(dict(_payloads(), segment_by_source=mapping))))
        self.assertEqual(rows + mapping[texts[1]] + mapping[texts[2]], self._checkpoint(harness)['segmented'])

        # An already-sealed execution_bounded_pairs receipt retains its 2-chunk digests without silent rewrite.
        saved_harness = _Harness({}, config=_config(custom_chunk=size, force_segment_llm=True), source_text=book)
        self.addCleanup(saved_harness.close)
        canonical = script.three_pass_run_spec.canonical_spec
        def seal_prior(**kwargs):
            return canonical(**dict(kwargs, relocate_source_cuts=worker.EXECUTION_CUT_PLAN))
        with patch.object(script.three_pass_run_spec, 'canonical_spec', seal_prior):
            saved_cmd, _, _, saved_receipt = saved_harness.admit()
        self.assertEqual('execution_bounded_pairs', saved_receipt['spec']['relocate_source_cuts'])
        self.assertEqual(worker.get_segment_chunk_digests(prior_records), saved_receipt['spec']['chunk_digests'])
        self.assertEqual(1, saved_harness.worker(saved_cmd, _factory(_payloads(), fail=('segment',))))
        pasted, _ = self._paste(saved_harness, left)
        self.assertEqual(200, pasted.status_code, pasted.text)
        resumed = saved_harness.api('post', '/api/generate_script/retry', {})
        self.assertEqual(200, resumed.status_code, resumed.text)
        self.assertEqual(0, saved_harness.worker(saved_harness.scheduled[-1][4], _factory(_payloads())))
        self.assertEqual(2, self._checkpoint(saved_harness)['chunks_done'])

        # Start Over adopts the current policy and its 3-chunk layout.
        threads = []
        start_thread = core.start_claimed_task_thread

        def start_worker(*args):
            thread = start_thread(*args)
            threads.append(thread)
            return thread

        def run_worker(command, task):
            return saved_harness.worker(command, _factory(dict(_payloads(), segment_by_source=mapping)))

        with patch.object(core, 'start_claimed_task_thread', side_effect=start_worker), \
             patch_family(SCRIPT_ROUTER_FAMILY, 'run_process', side_effect=run_worker):
            restarted = saved_harness.api('post', '/api/generate_script', {'start_over': True})
            self.assertEqual(1, len(threads))
            threads[0].join(timeout=10)
            self.assertFalse(threads[0].is_alive())
        self.assertEqual(200, restarted.status_code, restarted.text)
        new_receipt = script.run_spec_receipt.load_receipt(str(saved_harness.root))
        self.assertEqual(worker.CONTEXT_BINARY_RANK_CUT_PLAN, new_receipt['spec']['relocate_source_cuts'])
        self.assertNotIn('auto_quote_parser', new_receipt['spec'])
        self.assertEqual(worker.get_segment_chunk_digests(split_records), new_receipt['spec']['chunk_digests'])
        self.assertEqual('done', self._checkpoint(saved_harness)['stage'])

    def test_terminal_rank_recovery_replays_the_admitted_layout(self):
        left = ('Her badge read Rev. Ashby. ' + 'The stewards counted crates beneath the light. ' * 13
                + 'Etta rushed past the Rev.')
        book = (left + ' Ashby. (The board promoted Ives to Cmdr. She checked the cranes and '
                + 'inspected the lanterns by the quay ' * 16 + 'inspected the went home.)')
        api = '/api/generate_script'
        canonical = script.three_pass_run_spec.canonical_spec
        contraction = book.replace('She checked', 'She’d checked')
        common_noun = book.replace('promoted Ives', 'promoted the deputy')
        commissioned = book.replace('promoted Ives to Cmdr.', 'commissioned Ives as a Cmdr.')
        named_officer = book.replace(
            'The board promoted Ives to Cmdr. She checked',
            'The caller identified herself as a Cmdr. He from the harbor district and checked',
        ).replace('inspected the lanterns by the quay ', '', 1)
        for label, source, plan, cuts in (
                ('earlier policy', book, worker.TITLE_AWARE_CUT_PLAN, (663,)),
                ('saved terminal-rank policy', book, worker.TERMINAL_RANK_CUT_PLAN, (637, 704)),
                ('saved policy before contraction handling', contraction, worker.TERMINAL_RANK_CUT_PLAN, (663,)),
                ('pronoun', book, True, (637, 704)),
                ('contraction', contraction, True, (637, 704)),
                ('common noun', common_noun, True, (637, 710)),
                ('saved policy before appointments', commissioned, worker.CONTEXTUAL_RANK_CUT_PLAN, (663,)),
                ('commissioned rank', commissioned, True, (637, 710)),
                ('named officer', named_officer, True, (663,))):
            with self.subTest(label=label):
                bounds = (0, *cuts, len(source))
                chunks = [source[start:end].strip() for start, end in zip(bounds, bounds[1:])]
                rows = {text: [{'type': 'NARRATOR', 'text': text}] for text in chunks}
                h = _Harness({}, config=_config(custom_chunk=len(left), force_segment_llm=True),
                             source_text=source)
                self.addCleanup(h.close)
                with patch.object(script.three_pass_run_spec, 'canonical_spec',
                                  side_effect=lambda **kw: canonical(**dict(kw, relocate_source_cuts=plan))):
                    cmd, _, _, receipt = h.admit()
                self.assertEqual(worker.CONTEXT_BINARY_RANK_CUT_PLAN if plan is True else plan,
                                 receipt['spec']['relocate_source_cuts'])
                self.assertNotIn('auto_quote_parser', receipt['spec'])
                self.assertEqual([hashlib.sha256(t.encode()).hexdigest() for t in chunks],
                                 receipt['spec']['chunk_digests'])
                calls = []
                self.assertEqual(1, h.worker(cmd, _factory(_payloads(), fail=('segment',), calls=calls)))
                token = script.get_script_recovery_token(self._checkpoint(h))
                before = h.snapshot()
                paste = h.api('post', api + '/inject', {'chunk': 1, 'entries': rows[chunks[0]]})
                if len(cuts) == 1:
                    self.assertEqual([], calls)
                    self.assertEqual(['unresolved_source_cut'], self._checkpoint(h)['failed']['failure_codes'])
                    self.assertEqual(422, paste.status_code)
                    for route in (api, api + '/retry'):
                        self.assertEqual(409, h.api('post', route, {}).status_code)
                    self.assertEqual(1, len(h.scheduled))
                    self.assertEqual(before, h.snapshot())
                    self.assertEqual(token, script.get_script_recovery_token(self._checkpoint(h)))
                else:
                    self.assertEqual(200, paste.status_code, paste.text)
                    self.assertNotEqual(token, script.get_script_recovery_token(self._checkpoint(h)))
                    self.assertEqual(200, h.api('post', api + '/retry', {}).status_code)
                    self.assertEqual(0, h.worker(h.scheduled[-1][4], _factory(
                        dict(_payloads(), segment_by_source=rows))))
                    self.assertEqual(source, ' '.join(row['text'] for row in h.rows()))
                self.doCleanups()

    def test_quote_coverage_uses_source_pieces_before_optional_relocation(self):
        left = ('The clerks put the papers by the gate. ' * 15
                + 'MIRA yelled “Go now!” (her sole warning) and hurried past the Rev.')
        right = 'Green. The watchman ' + 'heard waves near the quay and ' * 20 + 'went home.'
        config = _config(custom_chunk=len(left))
        config['generation']['three_pass_segmentation'] = 'quotes'
        settings = script.get_script_sizing_settings(config)
        for extra in ('', '\n\n' + right):
            book = left + ' ' + right + extra
            with self.subTest(extra=bool(extra)):
                harness = _Harness({}, config=config, source_text=book)
                try:
                    seg = worker.build_three_pass_request_preflight(book, settings, 32768, 1)['segmentation']
                    self.assertEqual({'chunks': 2 + bool(extra), 'chunks_without_quote_marks': 1 + bool(extra)},
                                     seg['quote_coverage'])
                    self.assertGreater(seg['chunks_without_quote_marks'] * 2, seg['chunks'])
                    before = harness.snapshot()
                    admitted = harness.api('post', '/api/generate_script', {})
                    if extra:
                        self.assertEqual(400, admitted.status_code, admitted.text)
                        self.assertIn('2 of 3 pieces', admitted.json()['detail'])
                        self.assertEqual(before, harness.snapshot())
                        self.assertFalse(harness.scheduled)
                        output = harness.root / 'native.json'
                        command = script.build_generate_script_command(str(harness.source), output_path=str(output))
                        calls = []
                        code = harness.worker(command, _factory(_payloads(), calls=calls))
                        self.assertIn('2 of 3 pieces', str(code))
                        self.assertEqual([], calls)
                        self.assertFalse(output.exists())
                    else:
                        self.assertEqual(200, admitted.status_code, admitted.text)
                        self.assertEqual(0, harness.worker(harness.scheduled[-1][4], _factory(_payloads())))
                        self.assertEqual(seg['chunks'], self._checkpoint(harness)['chunks_done'])
                finally:
                    harness.close()

    def test_quote_only_resume_preserves_a_previously_admitted_split_plan(self):
        left = ('“Wait!” the clerk said. ' + 'The clerks put the papers by the gate. ' * 15
                + 'MIRA yelled “Go now!” (her sole warning) and hurried past the Rev.')
        right = 'Green. The watchman ' + 'heard waves near the quay and ' * 21 + 'went home.'
        book = left + ' ' + right + '\n\nThen she went home.'
        config = _config(custom_chunk=len(left))
        config['generation']['three_pass_segmentation'] = 'quotes'
        harness = _Harness({}, config=config, source_text=book)
        self.addCleanup(harness.close)
        old_plan = worker.EXECUTION_SPLIT_CUT_PLAN
        settings = script.get_script_sizing_settings(config)
        canonical = script.three_pass_run_spec.canonical_spec
        with patch_family(SCRIPT_ROUTER_FAMILY, 'get_script_sizing_settings', return_value=dict(settings, relocate_source_cuts=old_plan)), \
                patch.object(script.three_pass_run_spec, 'canonical_spec',
                             side_effect=lambda **kw: canonical(**dict(kw, relocate_source_cuts=old_plan))):
            command, _, _, receipt = harness.admit()
        self.assertEqual(4, receipt['chunk_count'])
        self.assertEqual(1, harness.worker(command, _factory(_payloads(), fail=('instruct',))))
        route = '/api/generate_script'
        before = harness.snapshot()
        restart = harness.api('post', route, {'start_over': True})
        self.assertEqual(400, restart.status_code, restart.text)
        self.assertIn('2 of 3 pieces', restart.text)
        self.assertEqual(before, harness.snapshot())
        resumed = harness.api('post', route, {})
        self.assertEqual(200, resumed.status_code, resumed.text)
        self.assertEqual(receipt['spec'], script.run_spec_receipt.load_receipt(str(harness.root))['spec'])
        self.assertEqual(0, harness.worker(harness.scheduled[-1][4], _factory(_payloads())))

    def test_ambiguous_saved_layout_owns_its_original_chunks(self):
        left = self.PREFIX + 'hurried past the Rev.'
        harness, command = self._admit(left, ' Flint.')
        self.assertEqual(1, harness.worker(command, _factory(_payloads(), fail=('segment',))))
        before = harness.snapshot()
        token = script.get_script_recovery_token(self._checkpoint(harness))
        scheduled = list(harness.scheduled)
        canonical = script.three_pass_run_spec.canonical_spec

        def changed_plan(**kwargs):
            return canonical(**dict(kwargs, relocate_source_cuts=True))

        with patch.object(script.three_pass_run_spec, 'canonical_spec', changed_plan):
            response = harness.api('post', '/api/generate_script/retry', {})
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual(before, harness.snapshot())
        self.assertEqual(scheduled, harness.scheduled)
        response, rows = self._paste(harness, left)
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(rows, self._checkpoint(harness)['segmented'])
        self.assertNotEqual(token, script.get_script_recovery_token(self._checkpoint(harness)))
        self.assertEqual(200, harness.api('post', '/api/generate_script', {}).status_code)
        self.assertEqual(0, harness.worker(harness.scheduled[-1][4], _factory(_payloads())))
        self.assertEqual(rows + [{'type': 'NARRATOR', 'text': 'Flint.'}],
                         self._checkpoint(harness)['segmented'])

    def _checkpoint(self, harness):
        return worker.load_generation_delta_checkpoint(harness.artifact_paths()['checkpoint'])

    def _paste(self, harness, source, *, wrong_role=False):
        rows = split_outer_quote_regions(source)
        if wrong_role:
            rows[-2]['type'] = 'NARRATOR'
        checkpoint = self._checkpoint(harness)
        self.assertEqual(source, checkpoint['failed']['source'])
        response = harness.api('post', '/api/generate_script/inject',
                               {'chunk': 1, 'entries': rows})
        return response, rows

    def test_native_refuses_cut_before_auto_or_model_segmentation_advances(self):
        for tail, following in self.CUTS:
            for auto in (True, False):
                with self.subTest(tail=tail, auto=auto):
                    harness, command = self._admit(self.PREFIX + tail, following, auto=auto)
                    calls = []
                    code = harness.worker(command, _factory(_payloads(), calls=calls))
                    self.assertNotEqual(0, code)
                    checkpoint = self._checkpoint(harness)
                    self.assertEqual(0, checkpoint['chunks_done'])
                    self.assertEqual('segment_failed', checkpoint['stage'])
                    self.assertEqual(['unresolved_source_cut'], checkpoint['failed']['failure_codes'])
                    self.assertEqual([], calls)
                    self.doCleanups()

    def test_paste_preserves_all_five_artifacts_and_failed_token_on_cut(self):
        for tail, following in self.CUTS:
            with self.subTest(tail=tail):
                source = self.PREFIX + tail
                harness, command = self._admit(source, following)
                self.assertNotEqual(0, harness.worker(
                    command, _factory(_payloads(), fail=('segment',))))
                before = harness.snapshot()
                token = script.get_script_recovery_token(self._checkpoint(harness))
                response, _ = self._paste(harness, source)
                self.assertEqual(422, response.status_code, response.text)
                self.assertIn('unresolved_source_cut', {
                    item['code'] for item in response.json()['detail']['findings']})
                self.assertEqual(before, harness.snapshot())
                self.assertTrue(token)
                self.assertEqual(token, script.get_script_recovery_token(self._checkpoint(harness)))
                self.doCleanups()

    def test_completed_and_unrelated_controls_accept_exact_rows_and_resume(self):
        for tail, following, quote_gate in (
            ('dashed past the Rev. Green.', ' He ran.', True),
            ('ran across the flooded road.', ' He called.', True),
            ('ran across the flooded. road.', '', True),
            ('dashed past the marker on Oak St.', ' He ran.', True),
            ('dashed past the Rev.', '\n\nGreen.', True),
            ('dashed past the Rev.', '', True),
            ('dashed past the Rev.', ' Green.', False),
            *((tail, following, True) for tail, following in self.CLEAN_BOUNDARIES),
        ):
            with self.subTest(tail=tail, following=following, quote_gate=quote_gate):
                source = self.PREFIX + tail
                harness, command = self._admit(source, following, quote_gate=quote_gate)
                self.assertNotEqual(0, harness.worker(
                    command, _factory(_payloads(), fail=('segment',))))
                before = harness.snapshot()
                token = script.get_script_recovery_token(self._checkpoint(harness))
                if quote_gate:
                    denied, _ = self._paste(harness, source, wrong_role=True)
                    self.assertEqual(422, denied.status_code, denied.text)
                    self.assertIn('quote_region_misclassified', {
                        item['code'] for item in denied.json()['detail']['findings']})
                    self.assertEqual(before, harness.snapshot())
                response, rows = self._paste(harness, source)
                self.assertEqual(200, response.status_code, response.text)
                checkpoint = self._checkpoint(harness)
                self.assertEqual(rows, checkpoint['segmented'])
                self.assertEqual(1, checkpoint['chunks_done'])
                self.assertNotEqual(token, script.get_script_recovery_token(checkpoint))
                resumed = harness.api('post', '/api/generate_script', {})
                self.assertEqual(200, resumed.status_code, resumed.text)
                self.assertEqual(0, harness.worker(harness.scheduled[-1][4], _factory(_payloads())))
                self.doCleanups()

    def test_native_accepts_clean_title_and_noun_boundaries(self):
        for tail, following in self.CLEAN_BOUNDARIES:
            with self.subTest(tail=tail, following=following):
                source = self.PREFIX + tail
                harness, command = self._admit(source, following, auto=True)
                self.assertEqual(0, harness.worker(command, _factory(_payloads())))
                self.assertEqual(split_outer_quote_regions(source) + [
                    {'type': 'NARRATOR', 'text': following.strip()}],
                    self._checkpoint(harness)['segmented'])
                self.doCleanups()

    def test_established_standalone_title_allows_one_word_sentences(self):
        prefix = 'The minister wanted everyone to call him the Rev. ' + self.PREFIX
        source = prefix + 'hurried past the Rev.'
        for following in (' Wait. She had left her keys on the bench.',
                          ' Ouch. Her ankle buckled on the steps.'):
            with self.subTest(following=following):
                harness, command = self._admit(source, following, auto=True)
                self.assertEqual(0, harness.worker(command, _factory(_payloads())))
                self.doCleanups()
                harness, command = self._admit(source, following)
                self.assertNotEqual(0, harness.worker(
                    command, _factory(_payloads(), fail=('segment',))))
                response, rows = self._paste(harness, source)
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual(rows, self._checkpoint(harness)['segmented'])
                self.doCleanups()
        # An attested full name still supports keeping both parts together.
        harness, command = self._admit(
            'Rev. Green was the minister. ' + source, ' Green.', auto=True)
        calls = []
        self.assertNotEqual(0, harness.worker(command, _factory(_payloads(), calls=calls)))
        self.assertEqual([], calls)
        self.assertEqual(['unresolved_source_cut'], self._checkpoint(harness)['failed']['failure_codes'])

    def test_title_assignment_and_independent_full_name_evidence(self):
        assignment = 'They called her the Rev. She used the nickname for years.'
        for setup, following, cut in (
                ('The badge read Rev. Finch. ' + assignment, ' Finch.', True),
                ('The badge read REV. FINCH. ' + assignment, ' Finch.', True),
                ('The badge read THE REV. FINCH. ' + assignment, ' Finch.', True),
                ('Her badge displayed the Rev. Wren. ' + assignment, ' Wren.', True),
                ('Her badge bore the Rev. Crane. ' + assignment, ' Wren.', False),
                ('The plaque gave her full name as the Rev. Wren. ' + assignment, ' Wren.', True),
                ('The plaque gave her full name as the Rev. Crane. ' + assignment, ' Wren.', False),
                ('Her badge read “Assistant to the Rev. Wren.” ' + assignment, ' Wren.', False),
                ('Her card read “To the Rev. Wren.” ' + assignment, ' Wren.', True),
                ('Her card read “The letter to the Rev. Wren.” ' + assignment, ' Wren.', True),
                ('Her card read “Deliver the letter to the Rev. Wren.” ' + assignment, ' Wren.', False),
                ('Her badge read “Run past the Rev. Wren.” ' + assignment, ' Wren.', False),
                ('Her badge read “March to the Rev. Halt.” ' + assignment, ' Halt.', False),
                ('The plaque did not give his full name as the Rev. March.', ' March.', False),
                ('Nobody said her badge read the Rev. March.', ' March.', False),
                ('They called her the Rev. March when I give the signal.', ' March.', False),
                ('They called her “the Rev. March.”', ' March.', True),
                ('They called her the Rev. Ada burst into laughter at the nickname.', ' Halt.', False),
                ('They called her the Rev. Ada well into adulthood.', ' Ada.', False),
                ('They called her the Rev. Clara swore it was her idea.', ' March.', False),
                ('They called her the Rev. Lila when it was cold.', ' Lila.', False),
                (assignment + ' A drill read: “Jog past the Rev. Stop.” Then rest.',
                 ' Stop. Everyone stopped.', False),
                (assignment + ' His badge read “the Rev. Stop.” Then he left.', ' Stop.', True),
                ('They called her the Rev. Finch for the entire tour.', ' Finch.', False),
                ('They called her the Rev. Finch as a child.', ' Finch.', False),
                ('They called her the Rev. Bea ran.', ' March.', False),
                ('They called her the Rev. Bea fondly recalls the ceremony.', ' March.', False),
                ('They called her the Rev. Elise remembered the first ceremony.',
                 ' March. They stepped forward.', False),
                ('They called her the Rev. Finch. Elise remembered the first ceremony.',
                 ' Finch.', False),
                (assignment + ' On each lap they passed by the Rev. March. Then turn left.',
                 ' March. They stepped forward.', False),
                (assignment + ' Rev. March led the parade.', ' March.', True),
                ('Rev. Moss never stood beside the door.', ' Moss.', True),
                ('Rev. Moss never stood for a real person.', ' Moss.', False),
                ('Rev. Moss never delivered the letters.', ' Moss.', True),
                ('Rev. Moss never denoted a real person.', ' Moss.', False),
                ('Rev. Moss signed the notes that she could read.', ' Moss.', True),
                ('Rev. Moss could sign the notes that she could read.', ' Moss.', False),
                ('Rev. Moss wrote down “Morning Star” as a name for the ferry.', ' Moss.', True),
                ('Rev. Moss wrote down initials as a label for the mailbags.', ' Moss.', True),
                ('Rev. Moss read out initials as a label for the mailbags.', ' Moss.', True),
                ('Rev. Moss read aloud “Moonrise” twice as a proposed name for the ferry.', ' Moss.', True),
                ('Rev. Moss might have spoken “Moonrise” as a proposed name for the ferry.', ' Moss.', False),
                ('Rev. Moss read well as a name for the ferry.', ' Moss.', False),
                ('The crew wrote down Rev. Moss as a name for the ferry.', ' Moss.', False),
                ('Rev. Moss caught on a broken rail and hung there by his coat.', ' Moss.', True),
                ('Rev. Moss caught on the gate and struggled to free his sleeve.', ' Moss.', True),
                ('Rev. Moss caught on the branch and dangled until two sailors released him.', ' Moss.', True),
                ('Rev. Moss caught the rail as the deck shifted.', ' Moss.', True),
                ('Rev. Moss caught on as a nickname for the ferry.', ' Moss.', False),
                ('Rev. Moss caught on the following year.', ' Moss.', False),
                ('Her sign read “Rev. Moss.” Only in her dream could she see those words on the sign. '
                 'In waking life the sign was blank.', ' Moss.', False),
                ('Her sign read “Rev. Moss.” Only in her dream could she see those words on the sign. '
                 'In waking life the sign was blank. The fire had destroyed the old inscription.', ' Moss.', True),
                ('Her sign read “Rev. Moss.” In reality her sign bore no lettering. '
                 'Only in her dream could she see those letters on it.', ' Moss.', False),
                ('Her sign read “Rev. Moss.” In reality his sign bore no lettering. '
                 'Only in her dream could she see those letters on it.', ' Moss.', True),
                ('The bronze sign read “Rev. Moss.” Only in her dream could she see those letters on it. '
                 'In reality it was blank. Those letters had been scraped off the bronze sign.', ' Moss.', True),
                ('The bronze sign read “Rev. Moss.” Only in her dream could she see those letters on it. '
                 'In reality it was blank. Those letters had been scraped off the wooden sign.', ' Moss.', False),
                ('The bronze sign read “Rev. Moss.” Only in her dream could she see those letters on it. '
                 'In reality it was blank. The clerk denied he had removed the inscription.', ' Moss.', False),
                ('The bronze sign read “Rev. Moss.” In reality it was blank. Only in her dream could she '
                 'see those letters on it. The sign had been stripped of its inscription.', ' Moss.', True),
                ('The plate read “Rev. Moss.” In reality it was blank. Only in his dream could he read '
                 'those letters on it. It had been stripped of its inscription reading “Rev. Moss.”', ' Moss.', True),
                ('The plate read “Rev. Moss.” In reality it was blank. Only in his dream could he read '
                 'those letters on it. It had been stripped of its inscription reading “Rev. Reed.”', ' Moss.', False),
                ('Her sign read “Rev. Moss.” Only in her dream could she cross the lake. '
                 'In waking life she stayed home.', ' Moss.', True),
                ('Her sign read “Rev. Moss.” Only in her dream could she read those words on the sign. '
                 'In waking life she needed glasses.', ' Moss.', True),
                ('Her sign read “Rev. Moss.” In the photograph, that was all she saw.', ' Moss.', True),
                ('Her sign read “Rev. Moss.” In the dream, that was all she saw.', ' Moss.', False),
                ('Rev. Moss said “Go.” The recording proved it.', ' Moss.', True),
                ('Rev. Moss said “Go.” So the forger insisted.', ' Moss.', False)):
            for auto, preposition in itertools.product((True, False), ('past', 'to')):
                source = setup + ' ' + self.PREFIX + f'hurried {preposition} the Rev.'
                with self.subTest(setup=setup, following=following, auto=auto, preposition=preposition):
                    harness, command = self._admit(source, following, auto=auto)
                    calls = []
                    result = harness.worker(command, _factory(
                        _payloads(), calls=calls, fail=() if auto else ('segment',)))
                    if cut:
                        self.assertEqual([], calls)
                    if auto and not cut:
                        self.assertEqual(0, result)
                        expected = split_outer_quote_regions(source)
                        self.assertEqual(expected, self._checkpoint(harness)['segmented'][:len(expected)])
                    else:
                        self.assertEqual(1, result)
                    if not auto:
                        before = harness.snapshot()
                        token = script.get_script_recovery_token(self._checkpoint(harness))
                        response, rows = self._paste(harness, source)
                        if cut:
                            self.assertEqual(422, response.status_code, response.text)
                            self.assertIn('unresolved_source_cut', [
                                row['code'] for row in response.json()['detail']['findings']])
                            self.assertEqual(before, harness.snapshot())
                            self.assertEqual(token, script.get_script_recovery_token(
                                self._checkpoint(harness)))
                        else:
                            self.assertEqual(200, response.status_code, response.text)
                            self.assertEqual(rows, self._checkpoint(harness)['segmented'])
                            self.assertNotEqual(token, script.get_script_recovery_token(
                                self._checkpoint(harness)))
                    self.doCleanups()

    def test_known_failed_cut_reports_start_over_and_blocks_resume(self):
        source = 'The badge read Dr. Rivera. ' + self.PREFIX + 'hurried past the Dr.'
        harness, command = self._admit(source, ' Rivera.', auto=True)
        calls = []
        self.assertNotEqual(0, harness.worker(command, _factory(_payloads(), calls=calls)))
        self.assertEqual([], calls)
        checkpoint = self._checkpoint(harness)
        self.assertEqual(['unresolved_source_cut'], checkpoint['failed']['failure_codes'])
        token = script.get_script_recovery_token(checkpoint)
        before = harness.snapshot()
        scheduled = list(harness.scheduled)
        self._assert_cut_reads(harness, checkpoint)
        for route in ('/api/generate_script/retry', '/api/generate_script'):
            denied = harness.api('post', route, {})
            self.assertEqual(409, denied.status_code, denied.text)
            self.assertIn('splits a destination', denied.text)
        self.assertEqual(scheduled, harness.scheduled)
        self._assert_worker_resume_refuses_cut(harness, source + ' Rivera.')
        self.assertEqual(before, harness.snapshot())
        self.assertEqual(token, script.get_script_recovery_token(self._checkpoint(harness)))

    def test_saved_cut_refuses_api_and_worker_resume_without_writing(self):
        source = 'The badge read Rev. Green. ' + self.PREFIX + 'dashed past the Rev.'
        for failed_pass, chunks_done in (('segment', 1), ('attribute', 2)):
            with self.subTest(failed_pass=failed_pass):
                harness, command = self._admit(source, ' Green.', auto=True)
                with patch_family(THREE_PASS_FAMILY, 'get_admitted_segment_cut', return_value=None):
                    self.assertEqual(1, harness.worker(
                        command, _factory(_payloads(), fail=(failed_pass,)), policy='fail'))
                checkpoint = self._checkpoint(harness)
                self.assertEqual((failed_pass + '_failed', chunks_done),
                                 (checkpoint['stage'], checkpoint['chunks_done']))
                self._assert_saved_cut(harness, source + ' Green.', checkpoint)
                self.doCleanups()

    def test_cancelled_prefix_reads_and_admission_agree_on_saved_cut(self):
        source = 'The badge read Dr. Rivera. ' + self.PREFIX + 'hurried past the Dr.'
        harness, command = self._admit(source, ' Rivera.', auto=True)
        save = worker._save_three_pass_checkpoint

        class Interrupted(BaseException):
            pass

        def interrupt(*args, **kwargs):
            result = save(*args, **kwargs)
            if args[2] == 'segment' and args[4] == 1:
                harness.states['script']['running'] = True
                with patch_family(SCRIPT_ROUTER_FAMILY, '_cancel_task', return_value={'status': 'cancelled'}):
                    self.assertEqual(200, harness.api(
                        'post', '/api/generate_script/cancel', {}).status_code)
                raise Interrupted
            return result

        with self.assertRaises(Interrupted), patch_family(THREE_PASS_FAMILY, 'get_admitted_segment_cut',
                 return_value=None), patch.object(worker, '_save_three_pass_checkpoint', interrupt):
            harness.worker(command, _factory(_payloads()))
        checkpoint = self._checkpoint(harness)
        self.assertEqual(('segment', 1), (checkpoint['stage'], checkpoint['chunks_done']))
        self._assert_saved_cut(harness, source + ' Rivera.', checkpoint)

    def _assert_cut_reads(self, harness, checkpoint):
        for query in ('', '?include_detail=true', '/detail'):
            status = harness.api('get', '/api/generate_script/recovery' + query)
            self.assertEqual(200, status.status_code, status.text)
            self.assertFalse(status.json()['recoverable'])
            self.assertTrue(status.json()['start_over_required'])
            self.assertEqual('safety.generation.recovery_source_cut', status.json()['message_key'])
            if query == '/detail' and checkpoint.get('failed'):
                self.assertEqual(checkpoint['failed']['pass'], status.json()['failed_pass'])
                self.assertTrue(status.json()['source'])

    def _assert_saved_cut(self, harness, book, checkpoint):
        before = harness.snapshot()
        token = script.get_script_recovery_token(checkpoint)
        scheduled = list(harness.scheduled)
        self._assert_cut_reads(harness, checkpoint)
        for route in ('/api/generate_script/retry', '/api/generate_script'):
            denied = harness.api('post', route, {})
            self.assertEqual(409, denied.status_code, denied.text)
            self.assertIn('splits a destination', denied.text)
        failed = checkpoint.get('failed')
        if failed:
            entries = ([{'type': 'NARRATOR', 'text': failed['source']}] if failed['pass'] == 'segment'
                       else [{'n': i, 'speaker': 'MIRA'} for i in range(len(failed['entries']))])
            denied = harness.api('post', '/api/generate_script/inject',
                                 {'chunk': failed.get('chunk', 1), 'entries': entries})
            self.assertEqual(422, denied.status_code, denied.text)
            self.assertIn('unresolved_source_cut', [
                row['code'] for row in denied.json()['detail']['findings']])
        self.assertEqual(scheduled, harness.scheduled)
        self._assert_worker_resume_refuses_cut(harness, book)
        self.assertEqual(before, harness.snapshot())
        self.assertEqual(token, script.get_script_recovery_token(self._checkpoint(harness)))

    def _assert_worker_resume_refuses_cut(self, harness, book):
        calls = []
        run = harness.worker_observed
        receipt = run['run_spec_receipt']
        manifest_digest, manifest_bytes = worker.get_three_pass_manifest_snapshot(run['output_path'])
        resumed_receipt = script.run_spec_receipt.rebind_attempt(
            receipt, receipt['run_id'], manifest_at_start=manifest_digest,
            prior_manifest_sha256=(script.three_pass_run_spec.spec_digest(json.loads(manifest_bytes))
                                   if manifest_bytes else None))
        with self.assertRaisesRegex(RuntimeError, 'next chunk continues this destination'):
            worker.run_three_pass(
                _factory(_payloads(), calls=calls)(), run['model_name'], book,
                run['params'], run['chunk_size'], output_path=run['output_path'],
                run_spec_receipt=resumed_receipt, require_matching_checkpoint=True)
        self.assertEqual([], calls)

    def test_paste_refuses_conflicting_admitted_quote_controls(self):
        source = 'The badge read Rev. Green. ' + self.PREFIX + 'dashed past the Rev.'
        harness, command = self._admit(source, ' Green.')
        self.assertNotEqual(0, harness.worker(command, _factory(_payloads(), fail=('segment',))))
        checkpoint = self._checkpoint(harness)
        checkpoint['failed']['quoted_must_be_spoken'] = False
        checkpoint['failed']['unquoted_must_be_narrator'] = False
        atomic_json_write(checkpoint, harness.artifact_paths()['checkpoint'])
        before = harness.snapshot()
        response, _ = self._paste(harness, source)
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual(before, harness.snapshot())


class ReviewRegressionTests(unittest.TestCase):
    """Paired controls for the #2621 review: seams, rank clauses and batch binding."""

    PLAQUE = 'The copper plate read Rev. {}.'
    LEAD = ('Nell passed ' + ' and '.join(f'the old railing at beam {i}' for i in range(19))
            + ' and hurried past the Rev.')

    def _records(self, book, size):
        return split_into_chunk_records(book, size)

    def _cut(self, records, index):
        from pass_quality import get_admitted_segment_cut
        return get_admitted_segment_cut(records, index, quoted_must_be_spoken=True,
                                        unquoted_must_be_narrator=True)

    def test_title_evidence_anywhere_earlier_in_the_paragraph_protects_the_seam(self):
        for evidence, joiner, ending, refused in (
                (self.PLAQUE.format('Cade'), ' ', ', who had brought the records.', True),
                (self.PLAQUE.format('Cade'), ' ', ': the only witness.', True),
                (self.PLAQUE.format('Cade-Fox'), ' ', ', who had brought the records.', False),
                ('The copper plate read Rev. Cade-Fox. The brass plate read Rev. Cade.', ' ',
                 ', who had brought the records.', True),
                ('The copper plate read Rev. Cade-Fox. The brass plate read Rev. Cadell.', ' ',
                 ', who had brought the records.', False),
                ('The imaginary plaque showed Rev. Cade in fine lettering.', ' ',
                 ', who had brought the records.', False),
                (self.PLAQUE.format('Cade'), ' ', '... The witness left.', True),
                (self.PLAQUE.format('Cade-Fox'), ' ', '... The witness left.', False),
                (self.PLAQUE.format('Rook'), ' ', '... The witness left.', False),
                (self.PLAQUE.format('Cade'), '\n\n', '... The witness left.', False),
                # A different paragraph is outside the same-paragraph rule.
                (self.PLAQUE.format('Cade'), '\n\n', ', who had brought the records.', False)):
            with self.subTest(evidence=evidence, joiner=joiner, ending=ending):
                book = evidence + joiner + self.LEAD + ' Cade' + ending
                records = self._records(book, len(self.LEAD))
                self.assertEqual([evidence, self.LEAD], [r['text'] for r in records[:2]])
                self.assertIsNone(self._cut(records, 0))
                self.assertEqual(refused, bool(self._cut(records, 1)))

    def test_clause_punctuation_after_an_attested_surname_is_a_cut(self):
        left = self.PLAQUE.format('Cade') + ' ' + self.LEAD
        for name, ending, refused in (('Cade', ': the only witness.', True),
                                      ('Cade', '! The records were gone.', True),
                                      ('Cade', '? Nobody had seen them.', True),
                                      ('Cade', ', who had stayed.', True),
                                      ('Cade', '—the only witness.', True),
                                      ('Cade', '… The witness left.', True),
                                      ('Cade', '...then the witness left.', True),
                                      ('Cade', '.. The witness left.', False),
                                      ('Cade', '.... The witness left.', False),
                                      ('Cade-Fox', '—the only witness.', False),
                                      ('Cade-Fox', '… The witness left.', False),
                                      ('Cade-Fox', ': the only witness.', False),
                                      ('Cadell', '! The records were gone.', False)):
            with self.subTest(name=name, ending=ending):
                records = self._records(left + ' ' + name + ending, len(left))
                self.assertEqual(left, records[0]['text'])
                self.assertEqual(refused, bool(self._cut(records, 0)))

    def test_saved_recovery_refuses_a_seam_attested_by_an_earlier_chunk(self):
        for name, refused in (('Cade', True), ('Cade-Fox', False)):
            with self.subTest(name=name):
                book = self.PLAQUE.format(name) + ' ' + self.LEAD + ' Cade, who had brought the records.'
                harness = _Harness({}, config=_config(custom_chunk=len(self.LEAD), force_segment_llm=True),
                                   source_text=book)
                self.addCleanup(harness.close)
                records = self._records(book, len(self.LEAD))
                chunks = [record['text'] for record in records]
                self.assertEqual(3, len(chunks))
                canonical = script.three_pass_run_spec.canonical_spec
                with patch.object(script.three_pass_run_spec, 'canonical_spec',
                                  side_effect=lambda **kw: canonical(**dict(kw, relocate_source_cuts=False))):
                    command, _, _, receipt = harness.admit()
                self.assertEqual(worker.get_segment_chunk_digests(records), receipt['spec']['chunk_digests'])
                # Issue the failure an older worker saved at the second chunk.
                segment = worker.segment_chunk_adaptively
                with (patch_family(THREE_PASS_FAMILY, 'get_admitted_segment_cut', return_value=None),
                      patch_family(THREE_PASS_FAMILY, 'segment_chunk_adaptively', side_effect=lambda *a, **k: (
                          [] if a[2] == self.LEAD else segment(*a, **k)))):
                    self.assertEqual(1, harness.worker(command, _factory(_payloads())))
                checkpoint = worker.load_generation_delta_checkpoint(harness.artifact_paths()['checkpoint'])
                self.assertEqual(('segment_failed', 1), (checkpoint['stage'], checkpoint['chunks_done']))
                token = script.get_script_recovery_token(checkpoint)
                before = harness.snapshot()
                paste = harness.api('post', '/api/generate_script/inject',
                                    {'chunk': 2, 'entries': [{'type': 'NARRATOR', 'text': self.LEAD}]})
                if refused:
                    self.assertEqual(422, paste.status_code, paste.text)
                    for route in ('/api/generate_script/retry', '/api/generate_script'):
                        self.assertEqual(409, harness.api('post', route, {}).status_code)
                    self.assertEqual(1, len(harness.scheduled))
                    self.assertEqual(before, harness.snapshot())
                    self.assertEqual(token, script.get_script_recovery_token(
                        worker.load_generation_delta_checkpoint(harness.artifact_paths()['checkpoint'])))
                else:
                    self.assertEqual(200, paste.status_code, paste.text)
                    self.assertEqual(200, harness.api('post', '/api/generate_script/retry', {}).status_code)
                    rows = {text: [{'type': 'NARRATOR', 'text': text}] for text in chunks}
                    self.assertEqual(0, harness.worker(harness.scheduled[-1][4], _factory(
                        dict(_payloads(), segment_by_source=rows))))
                    self.assertEqual(book, ' '.join(row['text'] for row in harness.rows()))
                self.doCleanups()

    def test_rank_name_and_finite_clause_publish_at_the_sealed_offsets(self):
        left = ('The slate bore the name Rev. Sloane. '
                + ''.join(f'The dockhands tallied sealed parcel {i} before the bell. ' for i in range(10))
                + 'Nell hurried past the Rev.')
        padding = ''.join(f' and tallied crate {i} under the loading awning' for i in range(11))
        for space in (' ', '\n'):
            source = f'Walked past Cmdr.{space}He by the docks at dawn'
            chunks = split_into_chunk_records(source, 17, relocate_source_cuts=True)
            self.assertEqual(['Walked past', f'Cmdr.{space}He by the', 'docks at dawn'],
                             [row['text'] for row in chunks])
            with self.assertRaisesRegex(ValueError, 'size is too small'):
                split_into_chunk_records(f'Cmdr.{space}He left.', 6, relocate_source_cuts=True)
        for opening, predicate, old, fresh in (
                ('The panel', 'He’s missing adjutant finally arrived', [586, 671], [613]),
                ('The panel', 'He’s missing his adjutant', [586], [586]),
                ('Nell affirmed the panel had', 'He by a unanimous vote, and examined the ledger',
                 [586, 689], [586, 621]),
                ('Nell affirmed the panel had', 'He led the inspection', [586, 689], [586, 689])):
            with self.subTest(predicate=predicate):
                book = (f'{left} Sloane. ({opening} appointed a reserve officer as a Cmdr. '
                        + predicate + padding + '.)')
                h = _Harness({}, config=_config(custom_chunk=len(left), force_segment_llm=True), source_text=book)
                self.addCleanup(h.close)
                params = worker.get_three_pass_run_params(h.config, {'context_length': 32768})
                for plan, ends in ((worker.PREDICATE_RANK_CUT_PLAN, old), (True, fresh)):
                    chunks = [book[start:end].strip() for start, end in zip([0] + ends, ends + [len(book)])]
                    records = worker.get_segment_chunk_records(book, len(left), params, relocate_source_cuts=plan)
                    self.assertEqual(chunks, [record['text'] for record in records])
                    self.assertLessEqual(max(map(len, chunks)), len(left))
                command, _, _, receipt = h.admit()
                self.assertEqual(worker.get_segment_chunk_digests(records), receipt['spec']['chunk_digests'])
                replies = {text: [{'type': 'NARRATOR', 'text': text}] for text in chunks}
                self.assertEqual(0, h.worker(command, _factory(dict(_payloads(), segment_by_source=replies))))
                self.assertEqual(chunks, [row['text'] for row in h.rows()])
                self.doCleanups()

    def test_progressive_rank_plan_replays_prior_initial_and_relocated_cuts(self):
        padding = ''.join(f'The sentry counted lantern {i} beside the wall. ' for i in range(12))
        rank = 'The keeper served as a Cmdr.'
        clause = 'He’s checking manifests before dawn'
        initial = padding + rank
        left = 'The register read Rev. Vale. ' + padding + 'Ida hurried past the Rev.'
        # Moving the last sentence of the left chunk overflows the right one.
        # Its replacement needs a second cut at the terminal rank.
        relocated = left + ' Vale. ' + rank + ' ' + clause
        relocated += ''.join(f' and counted lamp {i}' for i in range(27)) + '.'
        for book, cap, old_ends, new_ends in (
                (initial + ' ' + clause + '.', len(initial), [553], [582]),
                (relocated, len(left), [582, 614], [582, 643])):
            h = _Harness({}, config=_config(custom_chunk=cap, force_segment_llm=True), source_text=book)
            self.addCleanup(h.close)
            params = worker.get_three_pass_run_params(h.config, {'context_length': 32768})
            for policy, ends in ((worker.RANK_NAME_CUT_PLAN, old_ends), (True, new_ends)):
                with self.subTest(cap=cap, policy=policy):
                    chunks = [book[start:end].strip() for start, end in zip([0] + ends, ends + [len(book)])]
                    records = worker.get_segment_chunk_records(book, cap, params, relocate_source_cuts=policy)
                    self.assertEqual(chunks, [r['text'] for r in records])
            command, _, _, receipt = h.admit()
            self.assertEqual(worker.get_segment_chunk_digests(records), receipt['spec']['chunk_digests'])
            replies = {text: [{'type': 'NARRATOR', 'text': text}] for text in chunks}
            self.assertEqual(0, h.worker(command, _factory(dict(_payloads(), segment_by_source=replies))))
            self.assertEqual(chunks, [row['text'] for row in h.rows()])
            self.doCleanups()

    def test_rank_plans_replay_issued_offsets_in_both_packers(self):
        padding = ''.join(f'The sentry counted lantern {i} beside the wall. ' for i in range(12))
        lead = 'The register read Rev. Vale. ' + padding + 'Ida hurried past the Rev.'
        params = worker.LLMGenParams(context_length=32768, hard_max_tokens=4096, segmentation='llm')
        for rank, tail, progressive_cut, grounded_cut, fresh_cut in (
                ('The rank of Cmdr.', 'He’s visiting cousins and retired officers had already been recorded',
                 True, False, False),
                ('They logged the rank of Cmdr.', 'He’s visiting cousins near the quay before dawn', True, False, False),
                ('The keeper served as a Cmdr.', 'He’s checking damaged manifests before dawn', False, True, True),
                ('She rose to the rank of Cmdr.', 'She’s interviewing witnesses', True, False, True),
                ('Her promotion gave her the rank of Cmdr.', 'She’s interviewing witnesses', True, False, True),
                ('Her rank was Cmdr.', 'She’s briefing delegates and reviewing the current schedule',
                 True, False, True),
                ('Her rank was Cmdr.', 'She’s reviewing manifests and counted all crates', True, False, True)):
            for overflow in (False, True):
                prefix = lead + ' Vale. ' + rank if overflow else padding + rank
                cap = len(lead) if overflow else len(prefix)
                book = prefix + ' ' + tail
                if overflow:
                    for i in range(100):
                        clause = f' and counted lamp {i}'
                        if len(book) - len(lead) + len(clause) + 1 > cap:
                            break
                        book += clause
                book += '.'
                for plan, cut in ((worker.PROGRESSIVE_RANK_CUT_PLAN, progressive_cut),
                                  (worker.GROUNDED_RANK_CUT_PLAN, grounded_cut), (True, fresh_cut)):
                    with self.subTest(rank=rank, overflow=overflow, plan=plan):
                        ends = ([582] if overflow else []) + [len(prefix) if cut else (614 if overflow else 553)]
                        chunks = [book[start:end].strip() for start, end in zip([0] + ends, ends + [len(book)])]
                        records = worker.get_segment_chunk_records(book, cap, params, relocate_source_cuts=plan)
                        self.assertEqual(chunks, [record['text'] for record in records])

    def test_saved_rank_transfer_replays_the_issued_cut_in_both_packers(self):
        prefix = ''.join(f'The sentry counted lantern {i} beside the wall. ' for i in range(12))
        rank = 'They assigned the rank of Cmdr.'
        tail = ' He’s visiting officers to a new hire.'
        moving = 'Ida crossed' + ' the yard and' * 19 + ' hurried past the Rev.'
        stable = 'The register read Rev. Vale. ' + prefix
        ledger = ' Vale. The night clerk recorded inventory lots'
        cap = len(stable + moving)
        while len(moving + ledger + ' and more lots. ' + rank) <= cap:
            ledger += ' and more lots'
        overflow = stable + moving + ledger + '. '
        params = worker.LLMGenParams(context_length=32768, hard_max_tokens=4096, segmentation='llm')
        for lead, limit, first in ((prefix, len(prefix + rank), []),
                                   (overflow, cap, [len(stable.rstrip())])):
            book = lead + rank + tail + ' Another bell rang before the gate closed.'
            for plan, end in ((worker.CONFERRED_RANK_CUT_PLAN, len(lead + rank)),
                              (True, len(lead.rstrip()))):
                with self.subTest(limit=limit, plan=plan):
                    ends = first + [end, len(book)]
                    chunks = [book[a:b].strip() for a, b in zip([0] + ends, ends)]
                    records = worker.get_segment_chunk_records(book, limit, params, relocate_source_cuts=plan)
                    self.assertEqual(chunks, [record['text'] for record in records])

    def test_saved_award_destination_replays_the_issued_join_in_both_packers(self):
        # recipient_rank_bounded_splits joined across this boundary. Fresh
        # plans cut it again because steering takes the harbor as destination.
        prefix = ''.join(f'The sentry counted lantern {i} beside the wall. ' for i in range(12))
        rank = 'The panel finally awarded the rank of Cmdr.'
        moving = 'Ida crossed' + ' the yard and' * 19 + ' hurried past the Rev.'
        stable = 'The register read Rev. Vale. ' + prefix
        ledger = ' Vale. The night clerk recorded inventory lots'
        cap = len(stable + moving)
        while len(moving + ledger + ' and more lots. ' + rank) <= cap:
            ledger += ' and more lots'
        overflow = stable + moving + ledger + '. '
        params = worker.LLMGenParams(context_length=32768, hard_max_tokens=4096, segmentation='llm')
        for lead, limit, first in ((prefix, len(prefix + rank), []),
                                   (overflow, cap, [len(stable.rstrip())])):
            for tail, fresh_cut, goal_cut, fronted_cut in (
                    (' He’s steering barges to the harbor.', True, True, True),
                    (' He’s commanding officers to their trainees.', False, True, False),
                    (' He’s attending patients to the northeast.', True, False, False)):
                book = lead + rank + tail + ' Another bell rang before the gate closed.'
                for plan, cut in ((worker.RECIPIENT_RANK_CUT_PLAN, False),
                                  (worker.CONFERRED_RANK_CUT_PLAN, True),
                                  (worker.GOAL_RANK_CUT_PLAN, goal_cut),
                                  (worker.FRONTED_PERSON_CUT_PLAN, fronted_cut), (True, fresh_cut)):
                    with self.subTest(tail=tail, limit=limit, plan=plan):
                        end = len(lead + rank) if cut else len(lead.rstrip())
                        ends = first + [end, len(book)]
                        chunks = [book[a:b].strip() for a, b in zip([0] + ends, ends)]
                        records = worker.get_segment_chunk_records(book, limit, params, relocate_source_cuts=plan)
                        self.assertEqual(chunks, [record['text'] for record in records])

    def test_evaluative_front_keeps_its_rank_join_in_both_packers(self):
        # directional_rank_bounded_splits read "chief" in "to his credit as
        # chief" as a fronted recipient and cut after the rank. Its receipts
        # replay that cut. Fresh plans find the head "credit" first.
        prefix = ''.join(f'The sentry counted lantern {i} beside the wall. ' for i in range(12))
        moving = 'Ida crossed' + ' the yard and' * 19 + ' hurried past the Rev.'
        stable = 'The register read Rev. Vale. ' + prefix
        cap = len(stable + moving)
        tail = ' He’s visiting officers to a cadet.'
        params = worker.LLMGenParams(context_length=32768, hard_max_tokens=4096, segmentation='llm')
        for front, fresh_cut, sculptural_cut, possessive_cut, directional_cut in (
                ('to his credit as chief', False, False, False, True),
                ('to their shame as officers', False, False, False, True),
                ('to their chief as acting deputy', True, True, True, True),
                ('to her pilot with the broken wrist', True, True, True, False),
                ('to the specialist with the gallery’s bronze relief', True, True, False, False),
                ('to Ada and the specialist with the gallery’s bronze relief', True, True, False, False),
                ("to Inez with the chapel's hand-carved relief", True, True, False, False),
                ("to Inez with the chapel's relief in marble", True, True, False, False),
                ("to the captain of the bronze foundry's profound relief", False, False, False, False),
                ("to the specialist with the gallery's great astonishment", False, False, False, False),
                ("to the technician with the archive’s relief in veined slate", True, False, False, False),
                ("to Ada and the aide with the guild’s relief in the dark red wax", True, False, False, False),
                ("to the aide with the guild’s relief in red wax and Ada", True, False, False, False),
                ("to the technician with the archive’s relief of a falcon", True, False, False, False),
                ("to the aide with the museum’s relief of a stylized knight", True, False, False, False),
                ("to the specialist with the archive’s relief in sparkling white marble", True, False, False, False),
                ("to the medic with the shelter’s relief of a falcon", False, False, False, False),
                ("to the aide with the ward’s relief of the long siege", False, False, False, False),
                ("to the chief of the ward’s relief of severe pain", False, False, False, False),
                ("to the aide with the guild’s relief in finding gold", False, False, False, False),
                ("to the aide with the guild’s relief in the discovery of gold", False, False, False, False)):
            rank = f'At the handover, {front}, the trustees reluctantly awarded the rank of Cmdr.'
            ledger = ' Vale. The night clerk recorded inventory lots'
            while len(moving + ledger + ' and more lots. ' + rank) <= cap:
                ledger += ' and more lots'
            overflow = stable + moving + ledger + '. '
            for lead, limit, first in ((prefix, len(prefix + rank), []),
                                       (overflow, cap, [len(stable.rstrip())])):
                book = lead + rank + tail + ' Another bell rang before the gate closed.'
                for plan, cut in ((worker.FRONTED_PERSON_CUT_PLAN, False),
                                  (worker.DIRECTIONAL_RANK_CUT_PLAN, directional_cut),
                                  (worker.POSSESSIVE_DATIVE_RANK_CUT_PLAN, possessive_cut),
                                  (worker.SCULPTURAL_RELIEF_RANK_CUT_PLAN, sculptural_cut), (True, fresh_cut)):
                    with self.subTest(front=front, limit=limit, plan=plan):
                        end = len(lead + rank) if cut else len(lead.rstrip())
                        ends = first + [end, len(book)]
                        chunks = [book[a:b].strip() for a, b in zip([0] + ends, ends)]
                        records = worker.get_segment_chunk_records(book, limit, params, relocate_source_cuts=plan)
                        self.assertEqual(chunks, [record['text'] for record in records])

    def test_nested_artwork_qualifies_its_own_head_in_both_rank_packers(self):
        pad = ''.join(f'The sentry counted lantern {i} beside the wall. ' for i in range(12))
        stable = 'The register read Rev. Vale. ' + pad
        moving = 'Ida crossed' + ' the yard and' * 19 + ' hurried past the Rev.'
        limit = len(stable + moving)
        params = worker.LLMGenParams(context_length=32768, hard_max_tokens=4096, segmentation='llm')
        witness = 'The ballot awarded Imani the rank held by the remaining deputies of Commander He. '
        for front, cut in (
                ('the chief of the archive’s excitement at the relief in veined slate', False),
                ('the chief of the archive’s pride at the relief in veined slate', False),
                ('the chief of the archive’s curiosity about the relief in red wax', False),
                ('the chief of the archive’s fury at Delft’s relief in red wax', False),
                ('Ada and the chief of the archive’s wonder at the relief of a falcon', False),
                ('the chief of the archive’s excitement at the mural', False),
                ('the chief of the archive’s aide at the relief in veined slate', True),
                ('the aide with the archive’s pedestal beside the relief in red wax', True),
                ('the aide with the archive’s drawing of the relief in red wax', True),
                ('the aide near the guild’s railing around the relief in polished grey slate', True),
                ('the aide by the guild’s staircase to the relief in polished grey slate', True),
                ('the aide with the archive’s watchmen at the relief in red wax', True),
                ('the aide despite the archivist’s excitement at the mural', True),
                ('the chief of the archive beside the mounted relief in red wax', True),
                ('Ada and the aide with the archive’s relief of a falcon', True)):
            rank = ('' if cut else witness) + f'At noon, to {front}, the panel awarded the rank of Cmdr.'
            tail = ' He’s returning aides to Imani.' if cut else ' He’s remaining deputies to Imani.'
            ledger = ' Vale. The clerk counted crates'
            while len(moving + ledger + ' and more crates. ' + rank) <= limit:
                ledger += ' and more crates'
            overflow = stable + moving + ledger + '. '
            for lead, cap, first, joined_at in (
                    (pad, len(pad + rank), [], len((pad + witness).rstrip())),
                    (overflow, limit, [len(stable.rstrip())], len(overflow.rstrip()))):
                book = lead + rank + tail + ' Another bell rang before the gate closed.'
                for plan, split in ((worker.RELIEF_COMPLEMENT_RANK_CUT_PLAN, True), (True, cut)):
                    with self.subTest(front=front, cap=cap, plan=plan):
                        # A join keeps the complete possessive title in one chunk.
                        # In overflow, relocating Rev. Vale creates a prior chunk.
                        end = len(lead + rank) if split else joined_at
                        ends = first + [end, len(book)]
                        expected = [book[a:b].strip() for a, b in zip([0] + ends, ends)]
                        records = worker.get_segment_chunk_records(book, cap, params, relocate_source_cuts=plan)
                        self.assertEqual(expected, [r['text'] for r in records])

    def test_spatial_rank_recipient_preserves_the_attached_artwork_plan(self):
        from qwen_align import is_rank_name_join

        # The narthex is an unfamiliar landmark to the planner. Its qualifier
        # needs independent evidence that the aide receives the award.
        for location, declaration, cut in (
                ('near the guild’s railing around', '', True),
                ('by the guild’s staircase to', '', True),
                ('behind the guild’s gates around', '', True),
                ('by the guild’s narthex to', 'The only award recipient was the aide.', True),
                ('by the guild’s narthex to', 'The aide was the sole recipient of the award.', True),
                ('by the guild’s wooden fence around', '', True),
                ('by the guild’s old narthex to', 'The only award recipient was the aide. '
                 'Returning the reserve aides to Mara was a separate duty assigned to the depot chief.', True),
                ('by the guild’s old narthex to', 'The only award recipient was the aide. '
                 'Returning the reserve aides to Jo was a separate duty assigned to the depot chief.', False),
                ('by the guild’s narthex to', 'The only award recipient was Mara.', False),
                ('by the guild’s narthex to', 'The aide was not the only award recipient.', False),
                ('by the guild’s narthex to', 'The aide or Mara was the sole award recipient.', False),
                ('by the guild’s narthex to', 'The herald doubted the aide was the only award recipient.', False),
                ('by the guild’s utter dismay around', 'The only award recipient was the aide.', False),
                ('of the guild’s objection to', 'The only award recipient was Mara.', False)):
            source = (f'{declaration} At noon, to the aide {location} the relief in polished grey slate, '
                      'the council awarded the rank of Cmdr. He’s returning aides to Mara.').strip()
            edge = source.index('Cmdr.') + 4
            with self.subTest(location=location, declaration=declaration):
                self.assertTrue(is_rank_name_join(source, edge, ('cmdr',), 'attached_artwork'))
                self.assertEqual(cut, not is_rank_name_join(source, edge, ('cmdr',), 'spatial_recipient'))

    def test_spatial_witness_cannot_supply_the_right_hand_predicate(self):
        from qwen_align import is_rank_name_join

        award = ('The aide was the sole award recipient. At noon, to the aide near the masons’ '
                 'sandstone parapet around the relief in pale green granite, the council awarded the rank of Cmdr.')
        for right, old_cut, fresh_cut in (
                ("He's remaining deputies to Mara.", True, False),
                ("She’s surviving deputies to Mara.", True, False),
                ("She’s acting deputies to Mara.", True, False),
                ("He's presiding deputies at the depot to Mara.", True, False),
                ("He's acting as a deputy to Mara.", False, True),
                ("She’s remaining loyal to Mara.", False, True),
                ("She’s returning aides to Mara.", True, True),
                ("He’s surviving rivals at the depot.", True, True),
                ("He’s surviving the winter.", True, True),
                ("He’s remaining deputies have left.", False, False),
                ("He-Chen’s returning aides to Mara.", False, False)):
            text = award + ' ' + right
            for policy, cut in (('spatial_recipient', old_cut), ('role_clause', fresh_cut)):
                with self.subTest(right=right, policy=policy):
                    self.assertEqual(cut, not is_rank_name_join(text, len(award) - 1, ('cmdr',), policy))

    def test_causative_sitting_needs_evidence_after_the_bare_role(self):
        from qwen_align import is_rank_name_join

        award = 'The council awarded the aide the rank of Cmdr.'
        for tail, cut in (
                ('apprentices on the benches', True),
                ('children in rows and distributing name tags', True),
                ('pupils at marked desks', True),
                ('guests and unlocking the door', True),
                ('children and pupils on the floor', True),
                ('deputies down', True),
                ('both deputies down', True),
                ('deputies at noon and unlocking the door', True),
                ('children and distributing badges', True),
                ('deputies and issuing authorities', False),
                ('deputies in order to inspect the benches', False),
                ('deputies', False),
                ('deputies at noon', False),
                ('deputies for the briefing on the benches', False),
                ('deputies on the benches have already signed in', False),
                ('judges and visiting officers have resigned', False)):
            text = award + ' He’s sitting ' + tail + '.'
            with self.subTest(tail=tail):
                self.assertTrue(is_rank_name_join(text, len(award) - 1, ('cmdr',), 'role_clause'))
                self.assertEqual(cut, not is_rank_name_join(text, len(award) - 1, ('cmdr',)))

        for tail, cut in (
                ('both apprentices at the table settings', True),
                ('both apprentices on the bed covers to fit their boots', True),
                ('apprentices at the table settings have finished the meal', False),
                ('apprentices on the bed covers have already sworn the oath', False)):
            text = award + ' He’s sitting ' + tail + '.'
            with self.subTest(tail=tail):
                self.assertTrue(is_rank_name_join(text, len(award) - 1, ('cmdr',), 'placement'))
                self.assertEqual(cut, not is_rank_name_join(text, len(award) - 1, ('cmdr',)))

        for tail, sealed_cut, fresh_cut in (
                ('both apprentices at the table next scheduled practice', False, True),
                ('both trainees at the table next scheduled practice and distributing programmes', False, True),
                ('both recruits on the bed spring next scheduled practice', False, True),
                ('both recruits at the stable next scheduled practice', False, True),
                ('both recruits at the table near the stable next scheduled practice', False, True),
                ('both recruits at the table settings next scheduled practice', True, True),
                ('both recruits on the bed covers last scheduled practice', True, True),
                ('both recruits at the table next to the door', True, True),
                ('recruits at the table next scheduled rehearsal have drawn lots', False, False),
                ('councillors at the table last voted at noon', False, False),
                ('councillors at the table next scheduled practice', False, False),
                ('judges and acting deputies', False, False)):
            text = award + ' He’s sitting ' + tail + '.'
            with self.subTest(tail=tail):
                self.assertEqual(sealed_cut, not is_rank_name_join(text, len(award) - 1, ('cmdr',), 'complete_placement'))
                self.assertEqual(fresh_cut, not is_rank_name_join(text, len(award) - 1, ('cmdr',)))

    def test_temporal_seating_adjunct_leaves_the_finite_predicate_after_a_rank(self):
        from qwen_align import is_rank_name_join

        award = 'The council awarded the aide the rank of Cmdr.'
        for tail, issued_cut, fresh_cut in (
                ('at the table last disrupted traffic', True, False),
                ('for the rehearsal last raised eyebrows', True, False),
                ('on the bed covers last interrupted traffic', True, False),
                ('at the table next provoked laughter', True, False),
                ('at the table last disturbed sleep and annoyed residents', True, False),
                ('at the table last disrupted practice and caused delays', True, False),
                ('at the table last used for the drill', True, True),
                ('at the table next scheduled practice and distributing programmes', True, True),
                ('in the room next door', True, True),
                ('at the table next academic term', False, True),
                ('at the table this postponed rehearsal', True, True)):
            text = f'{award} He’s sitting both recruits {tail}.'
            for policy, expected in (('timed_placement', issued_cut), ('temporal_head', fresh_cut)):
                with self.subTest(tail=tail, policy=policy):
                    self.assertEqual(expected, not is_rank_name_join(text, len(award) - 1, ('cmdr',), policy))

    def test_seating_event_and_agent_evidence_preserves_the_temporal_head_plan(self):
        from qwen_align import is_rank_name_join

        award = 'The council awarded the aide the rank of Cmdr.'
        for tail, issued_cut, fresh_cut in (
                ('at the booth next open house', False, True),
                ('beside the booth next open house and issuing passes', False, True),
                ('by the bench next dress fitting', False, True),
                ('near the table next quarterly orientation', False, True),
                ('in the hall next scheduled vaccination', True, True),
                ('at the booth next opened the house', False, False),
                ('at the booth last disrupted traffic', False, False),
                ('at the table last planned everything', True, False),
                ('at the booth next scheduled nothing for visitors', True, False),
                ('in the room last opened by the caretaker', False, True),
                ('in the room last inspected by the night guard next open house', False, True),
                ('in the room last rebuilt by her father', False, True),
                ('in the room last reopened by Inspector Vale', False, True),
                ('in the room last closed by Memorial Day', False, False),
                ('in the room last opened the north gate', False, False),
                ('in the room last waited by the caretaker', False, False),
                ('in the room last inspected by the caretaker caused delays', False, False)):
            text = f'{award} She’s sitting both guides {tail}.'
            for policy, expected in (('temporal_head', issued_cut), ('event_phrase', fresh_cut)):
                with self.subTest(tail=tail, policy=policy):
                    self.assertEqual(expected, not is_rank_name_join(text, len(award) - 1, ('cmdr',), policy))

    def test_fresh_rank_plan_needs_an_independent_clause_and_replays_sealed_plans(self):
        left = ('The slate bore the name Rev. Sloane. '
                + ''.join(f'The dockhands tallied sealed parcel {i} before the bell. ' for i in range(10))
                + 'Nell hurried past the Rev.')
        padding = ''.join(f' and tallied crate {i} under the loading awning' for i in range(11))
        params = worker.LLMGenParams(context_length=32768, hard_max_tokens=4096, segmentation='llm')
        rank_split, kept = [586, 671], [613]
        for clause, extra, clause_v1, current in (
                ('He thanks to his naval record, and checked', '', rank_split, kept),
                ('He aboard the cutter and checked', '', kept, kept),
                ('He’s deputy checked', '', kept, kept),
                ('He closed', ' before dawn', rank_split, rank_split),
                ('He set', ' before dawn', kept, rank_split),
                ('He’s now checking', ' before dawn', kept, rank_split)):
            book = (left + ' Sloane. (The panel appointed a reserve officer as a Cmdr. ' + clause
                    + ' the register' + padding + extra + '.)')
            with self.subTest(clause=clause):
                for plan, expected in ((worker.CLAUSE_RANK_CUT_PLAN, clause_v1), (True, current)):
                    records = worker.get_segment_chunk_records(book, len(left), params,
                                                               relocate_source_cuts=plan)
                    ends, cursor = [], 0
                    for record in records:
                        cursor = book.index(record['text'], cursor) + len(record['text'])
                        ends.append(cursor)
                    self.assertEqual(expected, ends[:-1], plan)
        self.assertEqual(worker.AUTO_QUOTE_CUT_PLAN, worker.get_saved_cut_plan(True))
        self.assertEqual(worker.CLAUSE_RANK_CUT_PLAN,
                         worker.get_source_cut_plan({'relocate_source_cuts': worker.CLAUSE_RANK_CUT_PLAN}))

    def test_batch_config_digest_binds_generation_inputs_but_not_review_or_credentials(self):
        config = _config(failover=True)
        config['llm']['api_key'] = 'SYNTHETIC-PRIMARY-KEY'
        config['llm_remote']['api_key'] = 'SYNTHETIC-FAILOVER-KEY'
        base = worker.get_batch_config_digest(config)

        def changed(edit):
            updated = copy.deepcopy(config)
            edit(updated)
            return worker.get_batch_config_digest(updated)

        for label, edit in (
                ('review batch size', lambda c: c['generation'].update(review_batch_size=35)),
                ('review prompt', lambda c: c.setdefault('prompts', {}).update(review_system_prompt='Check.')),
                ('persona prompt', lambda c: c.setdefault('prompts', {}).update(persona_system_prompt='Voice.')),
                ('primary key', lambda c: c['llm'].update(api_key='SYNTHETIC-ROTATED')),
                ('failover key', lambda c: c['llm_remote'].update(api_key='SYNTHETIC-ROTATED')),
                ('tts', lambda c: c.update(tts={'url': 'http://example.invalid/'}))):
            with self.subTest(unchanged=label):
                self.assertEqual(base, changed(edit))
        for label, edit in (
                ('chunk size', lambda c: c['generation'].update(three_pass_chunk_size=850)),
                ('pass 3 prompt', lambda c: c.setdefault('prompts', {}).update(
                    pass3_preset='custom', pass3_prompt_presets=[
                        {'name': 'custom', 'system_prompt': 'Other.', 'user_prompt': '{batch}'}])),
                ('cast prompt', lambda c: c.setdefault('prompts', {}).update(cast_preset='other')),
                ('cast tokens', lambda c: c['generation'].update(cast_list_max_tokens=512)),
                ('output limit', lambda c: c['llm'].update(max_output_tokens=1024)),
                ('model', lambda c: c['llm'].update(model_name='other-model')),
                ('endpoint', lambda c: c['llm'].update(base_url='http://localhost:9/v1')),
                ('provider header', lambda c: c['llm'].update(provider_headers={'X-Route': 'b'})),
                ('failover off', lambda c: c.update(llm_failover=False)),
                ('failover model', lambda c: c['llm_remote'].update(model_name='other-failover'))):
            with self.subTest(changed=label):
                self.assertNotEqual(base, changed(edit))

    def _dispatch(self, case):
        """Run one batch job; `case` edits the config inside the child launch."""
        config = _config(failover=True)
        config['llm']['api_key'] = 'SYNTHETIC-PRIMARY-KEY'
        config['generation']['cast_list_max_tokens'] = 256
        harness = _Harness({}, config=config)
        self.addCleanup(harness.close)
        output = harness.root / 'replacement.json'
        prior = b'[{"speaker":"NARRATOR","text":"Prior publication"}]'
        if case.get('replace'):
            output.write_bytes(prior)
        loaded = script.load_app_config(str(harness.root / 'config.json'))
        job = dict(index=0, filename='book.txt', input_path=str(harness.source), output_path=str(output),
                   safe_stem=output.stem, strip_front_matter=True, dispatch_context=32768,
                   dispatch_config_sha256=worker.get_batch_config_digest(loaded),
                   collision_policy='replace' if case.get('replace') else 'cancel',
                   build_cast_list=bool(case.get('cast')))
        state = dict(workers=1, tasks=[{}], logs=[])
        seen = {'generation': [], 'cast_models': [], 'directories': []}
        updated = copy.deepcopy(loaded)
        case.get('edit', lambda c: None)(updated)

        def cast_run(command):
            def create(**kwargs):
                seen['cast_models'].append(kwargs['model'])
                return SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(
                    content='[{"name":"MIRA","aliases":[]}]'))], usage=None)
            transport = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            import cast_list
            import llm_provider
            import utils
            with (patch.object(utils, 'get_runtime_data_dir', return_value=str(harness.root)),
                  patch.object(llm_provider, 'make_run_client', return_value=transport)):
                return cast_list.main(command[3:])

        def launch(command, *args, **kwargs):
            atomic_json_write(updated, harness.root / 'config.json')
            if command[2].endswith('cast_list.py'):
                seen['directories'].append(Path(command[3]).parent)
                return cast_run(command), None
            seen['directories'].append(Path(command[command.index('--batch-source-snapshot') + 1]).parent)
            return harness.worker(command, _factory(_payloads(), calls=seen['generation'])), None

        temp_root = harness.root / 'temp-root'
        temp_root.mkdir()
        if case.get('alias'):
            alias = harness.root / 'temp-alias'
            alias.symlink_to(temp_root, target_is_directory=True)
            temp_root = alias
        with (patch_family(SCRIPT_ROUTER_FAMILY, '_stream_subprocess_to_logs', side_effect=launch),
              patch.object(tempfile, 'tempdir', str(temp_root))):
            try:
                if case.get('backup_failure'):
                    from tests.test_support import intercept_book_publications

                    interrupted = False
                    def fail_backup(target):
                        nonlocal interrupted
                        if not interrupted and target.name.startswith('replacement.json.bak-'):
                            interrupted = True
                            raise OSError('fixture interrupted the backup')

                    with (intercept_book_publications(books, after=fail_backup),
                          self.assertRaisesRegex(OSError, 'fixture interrupted the backup')):
                        script._run_batch_script_job(job, state, None, 1)
                    manifest = worker.load_three_pass_completion_manifest(three_pass_manifest_path(str(output)))
                    self.assertEqual(('publishing', 'publishing', 'failed'), (
                        manifest['status'], manifest['completion']['status'], state['tasks'][0]['status']))
                    self.assertEqual(prior, output.read_bytes())
                    self.assertEqual([], list(harness.root.glob('replacement*.bak-*')))
                    self.assertFalse(output.with_suffix('.meta.json').exists())
                    self.assertEqual(['attribute', 'instruct'], seen['generation'])
                    seen['generation'].clear()
                script._run_batch_script_job(job, state, None, 1)
            except ValueError:
                pass
        self.assertTrue(seen['directories'])
        self.assertFalse(any(directory.exists() for directory in seen['directories']))
        casts = [json.loads(path.read_bytes()) for path in (harness.root / 'cast_lists').glob('*.json')] \
            if (harness.root / 'cast_lists').is_dir() else []
        return dict(status=state['tasks'][0]['status'], output=output, prior=prior, seen=seen,
                    backups=sorted(harness.root.glob('replacement.json.bak-*')), casts=casts, logs=state['logs'])

    def test_batch_cast_discovery_runs_only_with_the_admitted_settings(self):
        stable = self._dispatch({'cast': True})
        self.assertEqual('done', stable['status'])
        self.assertEqual(['matrix-primary'], stable['seen']['cast_models'])
        self.assertEqual(['matrix-primary'], [cast['provenance']['model'] for cast in stable['casts']])
        self.assertEqual(['attribute', 'instruct'], stable['seen']['generation'])
        unrelated = self._dispatch({'cast': True, 'edit': lambda c: c['generation'].update(review_batch_size=35)})
        self.assertEqual('done', unrelated['status'])
        # A Setup save writes every field, so it adds the defaults that the config lacks (#4677).
        filled = self._dispatch({'cast': True, 'edit': lambda c: (
            self.assertNotIn('three_pass_turn_slip_recheck', c['generation']),
            c['generation'].update(three_pass_turn_slip_recheck=True, cast_list_source_chars=30000),
            c['llm'].update(structured_output='auto', api_retry_limit=None),
            c.setdefault('prompts', {}).update(cast_preset='default', system_prompt='Shown.', user_prompt='Shown.'))})
        self.assertEqual('done', filled['status'], filled['logs'])
        self.assertEqual(stable['seen']['cast_models'], filled['seen']['cast_models'])
        self.assertEqual(['attribute', 'instruct'], filled['seen']['generation'])
        for label, edit in (('model', lambda c: c['llm'].update(model_name='unadmitted-cast-model')),
                            ('cast prompt budget', lambda c: c['generation'].update(cast_list_max_tokens=512))):
            with self.subTest(changed=label):
                drift = self._dispatch({'cast': True, 'edit': edit})
                self.assertEqual('failed', drift['status'])
                self.assertEqual([], drift['seen']['cast_models'])
                self.assertEqual([], drift['casts'])
                self.assertEqual([], drift['seen']['generation'])
                self.assertFalse(drift['output'].exists())

    def test_batch_private_source_works_under_an_aliased_temp_root(self):
        for alias in (False, True):
            with self.subTest(alias=alias):
                result = self._dispatch({'alias': alias})
                self.assertEqual('done', result['status'])
                self.assertEqual(['attribute', 'instruct'], result['seen']['generation'])

    def test_batch_replace_backs_up_only_an_admitted_replacement(self):
        replaced = self._dispatch({'replace': True})
        self.assertEqual('done', replaced['status'])
        self.assertEqual(1, len(replaced['backups']))
        self.assertEqual(replaced['prior'], replaced['backups'][0].read_bytes())
        self.assertNotEqual(replaced['prior'], replaced['output'].read_bytes())
        retried = self._dispatch({'replace': True, 'backup_failure': True})
        self.assertEqual('done', retried['status'])
        self.assertEqual([], retried['seen']['generation'])
        self.assertEqual([retried['prior']], [path.read_bytes() for path in retried['backups']])
        manifest = worker.load_three_pass_completion_manifest(three_pass_manifest_path(str(retried['output'])))
        self.assertEqual('complete', manifest['status'])
        self.assertIsNone(worker.get_three_pass_publication_blocker(
            manifest, staged_script_bytes=retried['output'].read_bytes(), require_receipt_free=True))
        refused = self._dispatch({'replace': True, 'edit': lambda c: c['llm'].update(max_output_tokens=1024)})
        self.assertEqual('failed', refused['status'])
        self.assertEqual([], refused['seen']['generation'])
        self.assertEqual([], refused['backups'])
        self.assertEqual(refused['prior'], refused['output'].read_bytes())

    def test_batch_refuses_named_narrator_before_dispatch_at_input_ceiling(self):
        book = '"Where is he?" I asked. MIRA signed the ledger. MIRA crossed the river. Everyone knew MIRA.'
        for narrator, cap, status in ((None, 1051, 200), ('Mira', 1051, 400),
                                     ('Mira', 1094, 400), ('Mira', 1095, 200), ('Mira', 1351, 200)):
            with self.subTest(narrator=narrator, cap=cap):
                config = _config(force_segment_llm=True)
                config['llm']['max_input_tokens'] = cap
                config['prompts'] = {'attribution_preset': 'fixture'}
                config['prompt_presets'] = [{
                    'name': 'fixture', 'variant': 'default', 'system_prompt': 'Identify the speaker clearly. ' * 95,
                    'user_prompt': 'Roster: {roster}\nLines: {batch}'}]
                h = _Harness({}, config=config, source_text=book)
                self.addCleanup(h.close)
                h.states['batch_script'] = {'running': False, 'logs': [], 'cancel': False}
                request = {'tasks': [{'filename': 'book.txt', 'first_person_narrator': narrator}]}
                calls = []
                with (patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(h.root)),
                      patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPTS_DIR', str(h.root)),
                      patch.object(core, 'RUN_HISTORY_DIR', str(h.root / 'runs')),
                      patch_family(SCRIPT_ROUTER_FAMILY, '_init_task_log', return_value=str(h.root / 'batch.log')),
                      patch_family(SCRIPT_ROUTER_FAMILY, 'ensure_ideal_settings', return_value=(False, {}, 'fixture')),
                      patch_family(SCRIPT_ROUTER_FAMILY, 'get_planned_request_context',
                                   return_value={'known': True, 'context': 32768, 'parallel': 1}),
                      patch_family(SCRIPT_ROUTER_FAMILY, 'schedule_claimed_background_task') as schedule,
                      patch_family(SCRIPT_ROUTER_FAMILY, '_stream_subprocess_to_logs', side_effect=lambda cmd, *a, **kw: (
                          h.worker(cmd, _factory(_payloads(), calls=calls)), []))):
                    for action in ('preflight', 'start'):
                        response = h.api('post', '/api/generate_script/batch/' + action, request)
                        self.assertEqual(status, response.status_code, response.text)
                    if status == 200:
                        _, _, callback, *args = schedule.call_args.args
                        callback(*args)
                        self.assertEqual(['segment', 'attribute', 'instruct'], calls)
                    else:
                        schedule.assert_not_called()
                        self.assertFalse(Path(three_pass_checkpoint_path(str(h.root / 'book.json'))).exists())
                    self.assertEqual(status == 200, (h.root / 'book.json').exists())
                self.doCleanups()

    def test_batch_sizing_uses_the_selected_pass_two_and_three_prompts(self):
        presets = {
            'default': {},
            'small pass 3': {'prompts': {'pass3_preset': 'p3', 'pass3_prompt_presets': [
                {'name': 'p3', 'system_prompt': 'Choose the delivery. ' * 400, 'user_prompt': 'JSON. {batch}'}]}},
            'large pass 3': {'prompts': {'pass3_preset': 'p3', 'pass3_prompt_presets': [
                {'name': 'p3', 'system_prompt': 'Choose the delivery. ' * 1000, 'user_prompt': 'JSON. {batch}'}]}},
            'large inactive pass 3': {'prompts': {'pass3_preset': 'default', 'pass3_prompt_presets': [
                {'name': 'p3', 'system_prompt': 'Choose the delivery. ' * 1000, 'user_prompt': 'JSON. {batch}'}]}},
            'large pass 2': {'prompts': {'attribution_preset': 'p2'}, 'prompt_presets': [
                {'name': 'p2', 'variant': 'default', 'system_prompt': 'Name each speaker. ' * 1000,
                 'user_prompt': 'Roster: {roster}\nLines: {batch}'}]},
        }
        worst = {}
        for label, extra in presets.items():
            with self.subTest(preset=label):
                config = _config(context=32768)
                config['llm']['max_input_tokens'] = 5000
                config.update(copy.deepcopy(extra))
                harness = _Harness({}, config=config)
                self.addCleanup(harness.close)
                harness.states['batch_script'] = {'running': False, 'logs': [], 'cancel': False}
                calls = []
                request = {'tasks': [{'filename': 'book.txt'}]}
                with (patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(harness.root)),
                      patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPTS_DIR', str(harness.root)),
                      patch.object(core, 'RUN_HISTORY_DIR', str(harness.root / 'runs')),
                      patch_family(SCRIPT_ROUTER_FAMILY, '_init_task_log', return_value=str(harness.root / 'batch.log')),
                      patch_family(SCRIPT_ROUTER_FAMILY, 'ensure_ideal_settings', return_value=(False, {}, 'fixture')),
                      patch_family(SCRIPT_ROUTER_FAMILY, 'get_planned_request_context',
                                   return_value={'known': True, 'context': 32768, 'parallel': 1}),
                      patch_family(SCRIPT_ROUTER_FAMILY, 'schedule_claimed_background_task') as schedule,
                      patch_family(SCRIPT_ROUTER_FAMILY, '_stream_subprocess_to_logs', side_effect=lambda command, *a, **k: (
                          harness.worker(command, _factory(_payloads(), calls=calls)), []))):
                    preview = harness.api('post', '/api/generate_script/batch/preflight', request)
                    start = harness.api('post', '/api/generate_script/batch/start', request)
                    if label.startswith('large') and 'inactive' not in label:
                        self.assertEqual((400, 400), (preview.status_code, start.status_code), preview.text)
                        self.assertFalse(schedule.called)
                    else:
                        self.assertEqual((200, 200), (preview.status_code, start.status_code), preview.text)
                        worst[label] = preview.json()['books'][0]['worst_predicted_tokens']
                        _, _, callback, *args = schedule.call_args.args
                        callback(*args)
                        self.assertEqual('done', harness.states['batch_script']['tasks'][0]['status'])
                self.assertEqual([] if label.startswith('large') and 'inactive' not in label
                                 else ['attribute', 'instruct'], calls)
                self.doCleanups()
        self.assertGreater(worst['small pass 3'], worst['default'])
        self.assertEqual(worst['large inactive pass 3'], worst['default'])

    def test_cli_execution_refuses_a_later_sealed_cut_before_provider_calls(self):
        left = self.PLAQUE.format('Cade') + ' ' + self.LEAD.replace('Nell passed', 'Nell then passed')
        prefix = 'The blacksmith counted the closing bells before locking the door.\n\n'
        for surname, refused in (('Cade', True), ('Cade-Fox', False)):
            with self.subTest(surname=surname):
                piece = left.replace('Rev. Cade.', f'Rev. {surname}.')
                book = prefix + piece + ' Cade, who had brought the records.'
                harness = _Harness({}, config=_config(custom_chunk=len(piece), force_segment_llm=True),
                                   source_text=book)
                self.addCleanup(harness.close)
                output = harness.root / 'cli-output.json'
                command = script.build_generate_script_command(str(harness.source), output_path=str(output))
                params = worker.get_three_pass_run_params(
                    harness.config, {'context_length': 32768},
                    generation_settings=script.get_script_sizing_settings(harness.config))
                records = worker.get_segment_chunk_records(book, len(piece), params, relocate_source_cuts=True)
                chunks = [record['text'] for record in records]
                self.assertEqual(3, len(chunks))
                rows = {text: [{'type': 'NARRATOR', 'text': text}] for text in chunks}
                for argv in (command + ['--preflight'], command):
                    calls = []
                    code = harness.worker(argv, _factory(dict(_payloads(), segment_by_source=rows), calls=calls))
                    if refused:
                        self.assertEqual((1, []), (code, calls))
                        self.assertFalse(Path(three_pass_checkpoint_path(str(output))).exists())
                    else:
                        self.assertEqual(0, code)
                if refused:
                    self.assertFalse(output.exists())
                else:
                    self.assertEqual(chunks, [row['text'] for row in json.loads(output.read_bytes())])
                self.doCleanups()


if __name__ == '__main__':
    unittest.main()
