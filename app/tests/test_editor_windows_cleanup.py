"""A Windows worker that did not stop must reach the task runner from both Editor checks (#4455)."""
import asyncio
from contextlib import ExitStack
import copy
import json
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
import httpx

import core
from routers import editor
import speech_verification
from tests import test_editor_speech_verification as speech_fixtures
from tests import test_word_timing as timing_fixtures
from tests.refactor_patch_helpers import patch_target


class EditorWindowsCleanupTests(unittest.TestCase):
    def post(self, name, root, manager, body, error, stack):
        """Send the real request. Only the first step that starts a worker fails."""
        state = copy.deepcopy(core.process_state)
        for row in state.values():
            row['running'] = False
        for module, attribute, value in (
                (core, 'process_state', state), (editor, 'process_state', state), (core, '_task_claims', {}),
                (core, '_gpu_leases', {}), (core, 'DATA_DIR', str(root)),
                (editor, 'project_manager', manager), (editor, 'SCRIPT_PATH', str(root / 'annotated_script.json'))):
            stack.enter_context(patch_target(module, attribute, value))
        stack.enter_context(patch('editor_word_timing.render_word_timing', side_effect=error))
        stack.enter_context(patch('editor_speech_verification.verify_finished_speech',
                                  side_effect=speech_verification.verify_finished_speech))
        stack.enter_context(patch('speech_verification.CPUASRScratch', side_effect=error))
        stack.enter_context(patch('speech_verification_runtime.get_verification_runtime', return_value={}))

        async def send():
            api = FastAPI()
            api.include_router(editor.router)
            token = editor.get_snapshot_digest(editor.get_editor_book_identity(str(root)))
            transport = httpx.ASGITransport(app=api, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport, base_url='http://fixture') as client:
                return await client.post('/api/chunks/0/' + name, json={'expected_book_token': token, **body})
        return asyncio.run(send()), state[name]

    def run_case(self, name, get_error, check):
        with ExitStack() as stack:
            if name == 'word_timing':
                fixture = timing_fixtures.WordTimingTests()
                fixture.setUp()
                self.addCleanup(fixture.doCleanups)
                root, manager = fixture.root, fixture.pm
                body = {'expected_uid': 'row', 'expected_audio_revision': 'take1'}
                stack.enter_context(patch('whisper_cpp_runtime.get_whisper_cpp_runtime',
                                          return_value={**fixture.runtime, 'available': True}))
            else:
                fixture = speech_fixtures.EditorSpeechVerificationTests()
                root, manager, before, *_ = stack.enter_context(fixture.fixture())
                body = {'expected_uid': before['uid'], 'expected_audio_revision': before['audio_revision']}
            response, state = self.post(name, root, manager, body, get_error(root), stack)
            check(response, state, root, manager)

    def assert_owner_retained(self, name):
        process = SimpleNamespace(pid=9001)
        job = SimpleNamespace(handle=123, get_process_ids=lambda **_: [9001, 9002])
        owner = SimpleNamespace(job=job, process=process, retry_cleanup=lambda: None)

        def check(response, state, root, manager):
            self.assertEqual(500, response.status_code)
            self.assertTrue(state['_windows_cleanup_failed'])
            self.assertIn(process, state['processes'])
            self.assertIs(owner, process._alexandria_windows_owner)
            self.assertEqual(('failed', False), (state['status'], state['running']))
            self.assertEqual('cleanup_failed', core._task_claims[name]['phase'])
            self.assertIn('Win32 error 5', state['logs'][-1])
            self.assertFalse(any('check failed' in line or 'Timing failed' in line for line in state['logs']))
            self.assertIsNone(manager.load_chunks()[0].get('speech_verification_recheck'))
            # The recovery thread frees the claim once the worker is gone.
            job.handle = None
            deadline = time.monotonic() + 10
            while name in core._task_claims and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertNotIn(name, core._task_claims)
        self.run_case(name, lambda root: core.WindowsOwnerCleanupError(owner, OSError(5, 'denied')), check)

    def test_a_worker_that_did_not_stop_keeps_its_owner_and_claim(self):
        for name in ('word_timing', 'speech_verification'):
            with self.subTest(task=name):
                self.assert_owner_retained(name)

    def test_an_ordinary_file_error_is_still_reported_without_its_folder(self):
        def check(response, state, root, manager):
            self.assertNotIn('_windows_cleanup_failed', state)
            self.assertFalse(state['running'])
            self.assertEqual({}, core._task_claims)
            self.assertIn('Not a directory', response.text)
            saved = json.dumps([response.json(), state['logs'], manager.load_chunks()])
            self.assertNotIn(root.name, saved)
            self.assertNotIn('Private Person', saved)
            self.assertEqual(409 if state is core.process_state['word_timing'] else 200, response.status_code)
        for name in ('word_timing', 'speech_verification'):
            with self.subTest(task=name):
                self.run_case(name, lambda root: NotADirectoryError(20, 'Not a directory', str(root / 'Private Person/f')), check)


if __name__ == '__main__':
    unittest.main()
