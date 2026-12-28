"""A late Editor cancellation belongs to its own batch, including during admission."""
import asyncio
from collections import deque
import copy
from concurrent.futures import ThreadPoolExecutor
import threading
import unittest
from unittest.mock import patch

from fastapi import BackgroundTasks, FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import core
from routers import ariel_batch_audio as audio
from routers import ruijerd_script_status
from tests import hypothesis_profile, test_audio_generation_cancellation


class BatchCancelClaimTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_audio_generation_cancellation.AudioGenerationCancellationTests()
        app = FastAPI()
        app.include_router(audio.router)
        app.include_router(ruijerd_script_status.router)
        self.client = TestClient(app, raise_server_exceptions=False)
        self.addCleanup(self.client.close)
        missed = patch.object(audio, '_cancelled_batch_tokens', deque(), create=True)
        missed.start()
        self.addCleanup(missed.stop)

    def get_status(self, state, token):
        with patch.object(ruijerd_script_status, 'process_state', state):
            reply = self.client.get('/api/status/audio', params={'batch_token': token})
        self.assertEqual(reply.status_code, 200)
        return reply.json()

    def test_scoped_cancel_stops_synthesis_while_render_reply_is_held(self):
        for route in ('/api/generate_batch', '/api/generate_batch_fast'):
            with self.subTest(route=route), self.fixture.fixture(1) as (root, manager, before, state):
                entered, release = threading.Event(), threading.Event()
                token = 'a' * 32
                prior = (root / before[0]['audio_path']).read_bytes()

                def synthesize(paths, entered=entered, release=release):
                    entered.set()
                    if not release.wait(10):
                        raise RuntimeError('provider was never released')
                    for path in paths:
                        self.fixture.write_audio(path)
                    return True

                self.fixture.engine(manager, synthesize)
                with ThreadPoolExecutor(1) as pool:
                    render = pool.submit(self.client.post, route, json={'indices': [0], 'batch_token': token})
                    try:
                        self.assertTrue(entered.wait(5))
                        self.assertFalse(render.done())
                        cancel = self.client.post('/api/cancel_audio', json={'batch_token': token})
                        self.assertEqual(cancel.json(), {'status': 'cancelling'})
                        self.assertTrue(state['audio']['cancel'])
                        self.assertFalse(render.done())
                        self.assertEqual(self.get_status(state, token)['batch_status'], 'running')
                    finally:
                        release.set()
                    self.assertEqual(render.result().json()['status'], 'started')
                self.assertEqual(self.get_status(state, token)['batch_status'], 'cancelled')
                self.fixture.assert_prior(root, manager, before)
                self.assertEqual((root / before[0]['audio_path']).read_bytes(), prior)

    def test_lost_reply_survives_a_second_completed_batch_and_admission_failure(self):
        for route in ('/api/generate_batch', '/api/generate_batch_fast'):
            with self.subTest(route=route), self.fixture.fixture() as (_, manager, _, state):
                self.fixture.engine(manager)
                first, second, refused = ('a' * 32, 'b' * 32, 'c' * 32)
                for index, token in enumerate((first, second)):
                    self.client.post(route, json={'indices': [index], 'batch_token': token}).raise_for_status()
                previous = self.get_status(state, first)
                self.assertFalse(previous['running'])
                self.assertEqual(previous['last_batch_token'], second)
                self.assertEqual(previous['batch_status'], 'done')
                with patch.object(audio, 'load_app_config', side_effect=RuntimeError('admission failed')):
                    response = self.client.post(route, json={'indices': [0], 'batch_token': refused})
                self.assertEqual(response.status_code, 500)
                refusal = self.get_status(state, refused)
                self.assertFalse(refusal['running'])
                self.assertEqual(refusal['batch_status'], 'rejected')
                self.assertEqual(refusal['last_batch_token'], second)
                self.assertEqual(self.get_status(state, first)['batch_status'], 'done')
                self.assertIsNone(self.get_status(state, 'f' * 32)['batch_status'])
                self.assertNotIn(first, str(refusal))

    def test_batch_history_evicts_oldest_on_release_and_distinguishes_pending(self):
        with self.fixture.fixture() as (_, _, _, state):
            for index in range(257):
                token = f'{index:032x}'
                claim = core.reserve_background_task('audio')
                self.assertTrue(audio._bind_batch_token(claim, token))
                if index == 256:
                    self.assertEqual(self.get_status(state, token)['batch_status'], 'pending')
                core.release_gpu_task_claim('audio', claim, pending_only=True)
            self.assertIsNone(self.get_status(state, '0' * 32)['batch_status'])
            for index in (1, 256):
                self.assertEqual(self.get_status(state, f'{index:032x}')['batch_status'], 'rejected')

    def test_finished_or_failed_batch_cannot_stop_its_successor(self):
        for failure in (False, True):
            for route in ('/api/generate_batch', '/api/generate_batch_fast'):
                with self.subTest(failure=failure, route=route), self.fixture.fixture() as (_, manager, _, state):
                    self.fixture.engine(manager)
                    audio._cancelled_batch_tokens.clear()
                    previous = {'batch_token': 'a' * 32}
                    if failure:
                        with patch.object(audio, 'load_app_config', side_effect=RuntimeError('admission failed')):
                            reply = self.client.post(route, json={'indices': [0], **previous})
                        self.assertEqual(reply.status_code, 500)
                        self.assertNotEqual(state['audio'].get('last_batch_token'), previous['batch_token'])
                    else:
                        reply = self.client.post(route, json={'indices': [0], **previous})
                        self.assertEqual(reply.json()['status'], 'started')
                        self.assertEqual(state['audio']['status'], 'done')
                    self.assertFalse(core.is_task_running('audio'))
                    tasks = BackgroundTasks()
                    next_batch = audio.BatchGenerateRequest(indices=[1], batch_token='b' * 32)
                    asyncio.run(audio.generate_batch_fast_endpoint(next_batch, tasks))
                    before = copy.deepcopy(state['audio'])
                    stale = self.client.post('/api/cancel_audio', json=previous)
                    self.assertEqual(stale.json()['status'], 'different_task')
                    self.assertEqual(state['audio'], before)
                    asyncio.run(tasks())
                    self.assertEqual(state['audio']['status'], 'done')

    def test_token_cancel_before_admission_blocks_only_that_late_start(self):
        with self.fixture.fixture() as (_, manager, before, state):
            self.fixture.engine(manager)
            for index, route in enumerate(('/api/generate_batch', '/api/generate_batch_fast')):
                token = {'batch_token': str(index) * 32}
                with patch.object(manager, 'load_chunks', side_effect=AssertionError('no idle repair')):
                    result = self.client.post('/api/cancel_audio', json=token)
                self.assertEqual(result.json(), {'status': 'not_running', 'start_blocked': True})
                reply = self.client.post(route, json={'indices': [0], **token})
                self.assertEqual(reply.json()['status'], 'cancelled')
                self.assertEqual(self.get_status(state, token['batch_token'])['batch_status'], 'cancelled')
                self.assertFalse(core.is_task_running('audio'))
                self.assertFalse(state['audio']['cancel'])
                self.assertEqual(manager.load_chunks(), before)
            self.assertEqual(self.client.post(route, json={'indices': [0]}).json()['status'], 'started')
            self.assertEqual(state['audio']['status'], 'done')

    def test_scoped_cancel_cannot_stop_an_unrelated_legacy_audio_claim(self):
        with self.fixture.fixture() as (_, manager, _, state):
            self.fixture.engine(manager)
            stale = {'batch_token': 'd' * 32}
            self.client.post('/api/generate_batch', json={'indices': [0], **stale}).raise_for_status()
            self.assertEqual(state['audio']['last_batch_token'], stale['batch_token'])
            tasks = BackgroundTasks()
            asyncio.run(self.fixture.start('single', tasks, [1]))
            result = self.client.post('/api/cancel_audio', json=stale)
            self.assertEqual(result.json()['status'], 'different_task')
            self.assertFalse(state['audio']['cancel'])
            asyncio.run(tasks())
            self.assertEqual(state['audio']['status'], 'done')

    def test_only_matching_or_legacy_cancel_flags_the_worker(self):
        for endpoint in (audio.generate_batch_endpoint, audio.generate_batch_fast_endpoint):
            for body in (None, {}, {'batch_token': 'a' * 32}):
                with self.subTest(endpoint=endpoint.__name__, body=body), self.fixture.fixture() as (_, manager, rows, state):
                    tasks = BackgroundTasks()
                    request = audio.BatchGenerateRequest(indices=[0], batch_token='a' * 32)
                    asyncio.run(endpoint(request, tasks))
                    self.assertEqual(self.client.post('/api/cancel_audio', json={'batch_token': ''}).status_code, 422)
                    self.assertFalse(state['audio']['cancel'])
                    self.assertEqual(self.client.post('/api/cancel_audio', json=body).json(), {'status': 'cancelling'})
                    self.assertTrue(state['audio']['cancel'])
                    asyncio.run(tasks())
                    self.assertEqual(manager.load_chunks(), rows)
                    self.assertEqual(state['audio']['status'], 'cancelled')
                    with patch.object(ruijerd_script_status, 'process_state', state):
                        status = self.client.get('/api/status/audio').json()
                    self.assertFalse(status['running'])
                    self.assertEqual(status['last_batch_token'], request.batch_token)
                    self.assertNotIn('_batch_results', status)
                    self.assertNotIn('batch_status', status)

    @hypothesis_profile.ACTIVE_SETTINGS
    @given(st.binary(min_size=16, max_size=16), st.booleans())
    @example(b'\xaa' * 16, False)
    @example(b'\xbb' * 16, True)
    def test_scoped_cancel_needs_the_exact_current_token(self, raw, match):
        audio._cancelled_batch_tokens.clear()
        with self.fixture.fixture() as (_, _, _, state):
            token = raw.hex()
            target = token if match else f'{int(token, 16) ^ 1:032x}'
            request = audio.BatchGenerateRequest(indices=[0], batch_token=token)
            self.assertEqual(asyncio.run(audio.generate_batch_endpoint(request, BackgroundTasks()))['status'], 'started')
            self.assertEqual(self.get_status(state, target)['batch_status'], 'pending' if match else None)
            result = self.client.post('/api/cancel_audio', json={'batch_token': target})
            self.assertEqual(result.json()['status'], 'cancelling' if match else 'different_task')
            self.assertEqual(state['audio']['cancel'], match)
            core.release_gpu_task_claim('audio', core._task_claims['audio']['id'], pending_only=True)
            self.assertEqual(self.get_status(state, target)['batch_status'], 'rejected' if match else None)
