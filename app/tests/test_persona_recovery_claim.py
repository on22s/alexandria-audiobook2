import asyncio
import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from fastapi import BackgroundTasks, HTTPException
import book_state_transaction as books
import core
import voice_config_store as voice_store
from routers import script, voices
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.voice_route_family import VOICE_ROUTE_MODULES


class PersonaRecoveryClaimTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.script = self.root / 'annotated_script.json'
        self.config = self.root / 'voice_config.json'
        self.script.write_text('[{"speaker":"Hero","text":"Hello."}]')
        self.config.write_text('{"Hero":{"type":"custom","voice":"Ryan"}}')
        self.state = copy.deepcopy(core.process_state)
        for row in self.state.values():
            row['running'] = False
        for owner, name, value in [(core, 'process_state', self.state),
                                   (voices, 'process_state', self.state),
                                   (core, '_task_claims', {}), (core, '_gpu_leases', {}),
                                   (core, 'DATA_DIR', str(self.root))]:
            context = patch.object(owner, name, value)
            context.start(); self.addCleanup(context.stop)
        for name, value in (('SCRIPT_PATH', str(self.script)),
                            ('VOICE_CONFIG_PATH', str(self.config))):
            context = patch_family(VOICE_ROUTE_MODULES, name, value)
            context.__enter__(); self.addCleanup(context.__exit__, None, None, None)
        for context in (patch.object(core, 'acquire_gpu_lock', return_value=None),
                        patch.object(core, 'llm_is_on_this_gpu', return_value=True)):
            context.start(); self.addCleanup(context.stop)
        self.addCleanup(self.release_claims)

    def release_claims(self):
        for task, owner in list(core._task_claims.items()):
            core.release_gpu_task_claim(task, owner['id'])

    def request(self, resume=True):
        return voices.PersonaRecoveryRequest(speaker='Hero', resume=resume,
                      persona_json='{"description":"warm and measured","ref_text":"Hello there."}')

    def test_resume_after_chosen_line_restores_manual_capability_before_worker(self):
        self.state['persona']['accepts_manual_requests'] = False
        tasks = BackgroundTasks()
        observed = []
        def observe(*_args):
            observed.append(asyncio.run(script.get_status('persona')))
        pending = {'id': 'live-recovery', 'sequence': 1}
        with patch_family(SCRIPT_ROUTER_FAMILY, 'process_state', self.state), \
             patch_family(SCRIPT_ROUTER_FAMILY, 'read_manual_pending', return_value=pending), \
             patch.object(voices, 'run_process', side_effect=observe):
            result = asyncio.run(voices.recover_persona(tasks, self.request()))
            self.assertEqual('resuming', result['status'])
            asyncio.run(tasks())
        self.assertEqual('live-recovery', observed[0]['manual_request']['id'])
        self.assertTrue(self.state['persona']['accepts_manual_requests'])

    def test_resume_reserves_before_the_awaited_write_and_adopts_the_same_owner(self):
        arrived, release = threading.Event(), threading.Event()
        original = voice_store.atomic_json_write
        tasks = BackgroundTasks()
        calls = []

        def save(*args, **kwargs):
            arrived.set()
            if not release.wait(5):
                raise TimeoutError('save not released')
            return original(*args, **kwargs)

        async def run():
            recovery = asyncio.create_task(voices.recover_persona(tasks, self.request()))
            self.assertTrue(await asyncio.to_thread(arrived.wait, 3))
            other = None
            try:
                owner = core._task_claims.get('persona')
                self.assertIsNotNone(owner, 'persona is not reserved while its save is running')
                token = owner['id']
                with self.assertRaises(HTTPException):
                    other = core.claim_gpu_task('audio')
            finally:
                if other is not None:
                    core.release_gpu_task_claim('audio', other)
                release.set()
                result = await recovery
            self.assertEqual('resuming', result['status'])
            self.assertEqual(token, core._task_claims['persona']['id'])
            self.assertEqual(1, len(tasks.tasks))
            await tasks()
            self.assertFalse(self.state['persona']['running'])
            self.assertNotIn('persona', core._task_claims)

        with patch.object(voice_store, 'atomic_json_write', side_effect=save), \
             patch.object(voices, 'run_process', side_effect=lambda *args: calls.append(args)):
            asyncio.run(run())
        self.assertEqual(1, len(calls))
        self.assertIn('--recovered-speaker', calls[0][0])
        self.assertEqual('warm and measured', json.loads(self.config.read_text())['Hero']['description'])

    def test_save_and_registration_failure_release_only_the_pending_reservation(self):
        class RejectTasks(BackgroundTasks):
            def add_task(self, *args, **kwargs):
                raise RuntimeError('registration failed')

        for mode in ('save', 'register'):
            with self.subTest(mode=mode):
                self.state['persona']['accepts_manual_requests'] = False
                self.config.write_text('{"Hero":{"type":"custom","voice":"Ryan"}}')
                before = self.config.read_bytes()
                tasks = RejectTasks() if mode == 'register' else BackgroundTasks()
                original = voice_store.atomic_json_write
                failure = PermissionError('private config path')
                with patch.object(voice_store, 'atomic_json_write',
                                  side_effect=failure if mode == 'save' else original):
                    with self.assertRaises(core.AppError if mode == 'save' else RuntimeError) as caught:
                        asyncio.run(voices.recover_persona(tasks, self.request()))
                if mode == 'save':
                    self.assertIs(failure, caught.exception.__cause__)
                    self.assertEqual(409, caught.exception.status_code)
                    self.assertEqual(books.BOOK_STORAGE_FAILURE_DETAIL, caught.exception.detail)
                    self.assertEqual('safety.generation.book_recovery_detail', caught.exception.message_key)
                    self.assertEqual({'detail': books.BOOK_STORAGE_FAILURE_DETAIL}, caught.exception.message_values)
                self.assertFalse(self.state['persona']['running'])
                self.assertNotIn('persona', core._task_claims)
                self.assertFalse(self.state['persona']['accepts_manual_requests'])
                self.assertEqual([], tasks.tasks)
                if mode == 'save':
                    self.assertEqual(before, self.config.read_bytes())
                new = core.claim_gpu_task('audio')
                self.assertTrue(core.release_gpu_task_claim('audio', new))

    def test_cpu_only_recovery_remains_available_during_another_gpu_task(self):
        self.state['persona']['accepts_manual_requests'] = False
        owner = core.claim_gpu_task('audio')
        tasks = BackgroundTasks()
        result = asyncio.run(voices.recover_persona(tasks, self.request(resume=False)))
        self.assertEqual('saved', result['status'])
        self.assertEqual([], tasks.tasks)
        self.assertEqual(owner, core._task_claims['audio']['id'])
        self.assertNotIn('persona', core._task_claims)
        self.assertFalse(self.state['persona']['accepts_manual_requests'])
        self.assertTrue(core.release_gpu_task_claim('audio', owner))

    def test_cancelled_request_cannot_register_work_or_release_a_replacement_owner(self):
        arrived, release, saved = threading.Event(), threading.Event(), threading.Event()
        original = voice_store.atomic_json_write
        tasks = BackgroundTasks()

        def save(*args, **kwargs):
            arrived.set()
            if not release.wait(5):
                raise TimeoutError('save not released')
            try:
                return original(*args, **kwargs)
            finally:
                saved.set()

        async def run():
            recovery = asyncio.create_task(voices.recover_persona(tasks, self.request()))
            self.assertTrue(await asyncio.to_thread(arrived.wait, 3))
            try:
                recovery.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await recovery
                self.assertNotIn('persona', core._task_claims)
                replacement = core.claim_gpu_task('persona')
            finally:
                release.set()
            self.assertTrue(await asyncio.to_thread(saved.wait, 3))
            self.assertEqual(replacement, core._task_claims['persona']['id'])
            self.assertEqual([], tasks.tasks)
            self.assertTrue(core.release_gpu_task_claim('persona', replacement))

        with patch.object(voice_store, 'atomic_json_write', side_effect=save):
            asyncio.run(run())
