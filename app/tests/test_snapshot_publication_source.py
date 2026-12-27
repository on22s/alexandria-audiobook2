import asyncio
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import core
import book_state_transaction as transactions
from publication_source import get_publication_source_capture, get_publication_source_path
from script_selection_binding import capture_generation_selection
from routers import script
from tests import test_saved_publication_source as fixtures
from tests import test_saved_book_publication as saved
from tests.test_support import intercept_book_publications
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY


class SnapshotPublicationSourceTests(unittest.TestCase):
    @contextmanager
    def fixture(self):
        with fixtures.SavedPublicationSourceTests().fixture() as (root, _), ExitStack() as stack:
            for key, value in (('DATA_DIR', root), ('SCRIPTS_DIR', root / 'scripts'),
                    ('SCRIPT_PATH', root / 'annotated_script.json'), ('VOICE_CONFIG_PATH', root / 'voice_config.json')):
                stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, key, str(value)))
            states = {'script': {'running': True, 'logs': ['generation still running']}}
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, 'process_state', states))
            run_id = 'a' * 32
            selected = capture_generation_selection(root, str(root / 'uploads/source.txt'))
            state_path = root / 'state.json'
            source_state = json.loads(state_path.read_text())
            source_state.update(script_generation_selection=selected, script_generation_run_id=run_id)
            state_path.write_text(json.dumps(source_state))
            stack.enter_context(patch.object(core, '_task_claims', {'script': {'phase': 'started', 'id': run_id}}))
            entry = {'speaker': 'NARRATOR', 'text': 'Shareable source paragraph.', 'instruct': 'Neutral.'}
            checkpoint = {'stage': 'instruct', 'chunks_done': 1, 'segmented': [entry, entry],
                          'named': [entry, entry], 'annotated': [entry, None]}
            Path(script.three_pass_checkpoint_path(script.SCRIPT_PATH)).write_text(json.dumps(checkpoint))
            api = FastAPI(); api.include_router(script.router)
            @api.get('/ping')
            async def ping():
                return {'ok': True}
            yield root, api, states

    def artifacts(self, root):
        return saved.SavedBookPublicationTests().artifacts(root)

    def test_load_snapshot_restores_admitted_brackets_even_if_setup_changed(self):
        from routers import scripts_library
        from bracket_roles import BRACKET_ROLES_KEY, BRACKET_SHAPES
        for options, expected in (({"bracket_roles": {"square": "speech"}}, "speech"), ({}, "narration")):
            with self.subTest(options=options), self.fixture() as (root, api, states):
                api.include_router(scripts_library.router)
                state = root / "state.json"
                state.write_text(json.dumps({**json.loads(state.read_bytes()),
                                             "script_generation_options": options,
                                             BRACKET_ROLES_KEY: {"square": "system"}}))
                path = Path(script.three_pass_checkpoint_path(script.SCRIPT_PATH))
                checkpoint = json.loads(path.read_bytes())
                checkpoint["annotated"][0].update(text="[Hello?]", speaker="MARA")
                path.write_text(json.dumps(checkpoint))
                with TestClient(api) as client:
                    book = {"name": "snapshot"}
                    response = client.post("/api/generate_script/snapshot", json=book)
                    self.assertEqual(200, response.status_code, response.text)
                    states["script"]["running"] = False
                    core._task_claims.clear()
                    response = client.post("/api/scripts/load", json=book)
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual(dict(dict.fromkeys(BRACKET_SHAPES, "narration"), square=expected),
                                     client.get("/api/generate_script/bracket_roles").json()["bracket_roles"])

    def test_damaged_generation_options_refuse_before_snapshot_publication(self):
        with self.fixture() as (root, api, _), TestClient(api, raise_server_exceptions=False) as client:
            state = root / 'state.json'
            state.write_text(json.dumps({**json.loads(state.read_bytes()), 'script_generation_options': []}))
            before = self.artifacts(root)
            response = client.post('/api/generate_script/snapshot', json={'name': 'snapshot'})
            self.assertEqual(409, response.status_code, response.text)
            self.assertIn('Generation options are unreadable', response.json()['detail'])
            self.assertEqual(before, self.artifacts(root))

    def test_finished_prefix_and_provenance_commit_together_without_changing_the_run(self):
        with self.fixture() as (root, api, states), TestClient(api) as client:
            before = json.dumps(states, sort_keys=True)
            checkpoint = Path(script.three_pass_checkpoint_path(script.SCRIPT_PATH)).read_bytes()
            response = client.post('/api/generate_script/snapshot', json={'name': 'snapshot'})
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(1, response.json()['entries'])
            path = root / 'scripts/snapshot.json'
            self.assertEqual(1, len(json.loads(path.read_bytes())))
            captured = get_publication_source_capture(path)
            self.assertEqual('current', captured['binding_status'])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), captured['document']['binding']['sha256'])
            self.assertEqual('origin.epub', captured['document']['candidates'][0]['origin']['filename'])
            self.assertEqual(before, json.dumps(states, sort_keys=True))
            self.assertEqual(checkpoint, Path(script.three_pass_checkpoint_path(script.SCRIPT_PATH)).read_bytes())

    def test_provenance_publication_failure_restores_library_without_partial_snapshot(self):
        with self.fixture() as (root, api, states), TestClient(api, raise_server_exceptions=False) as client:
            before = self.artifacts(root); failed = False
            provenance = Path(get_publication_source_path(root / 'scripts/snapshot.json'))
            def refuse(target):
                nonlocal failed
                if not failed and target == provenance:
                    failed = True
                    raise OSError('fixture snapshot provenance failure')
            with intercept_book_publications(transactions, before=refuse):
                self.assertEqual(500, client.post('/api/generate_script/snapshot', json={'name': 'snapshot'}).status_code)
            self.assertTrue(failed)
            self.assertEqual(before, self.artifacts(root))
            self.assertTrue(states['script']['running'])

    def test_orphan_companion_collision_refuses_without_overwriting_it(self):
        with self.fixture() as (root, api, _), TestClient(api) as client:
            Path(get_publication_source_path(root / 'scripts/snapshot.json')).write_bytes(b'prior companion')
            before = self.artifacts(root)
            self.assertEqual(409, client.post('/api/generate_script/snapshot', json={'name': 'snapshot'}).status_code)
            self.assertEqual(before, self.artifacts(root))

    def test_corrupt_source_provenance_or_voices_refuse_before_library_changes(self):
        for name in ('source', 'nested_source', 'voices'):
            with self.subTest(name=name), self.fixture() as (root, api, _), TestClient(api) as client:
                target = (Path(get_publication_source_path(root / 'uploads/source.txt'))
                          if name != 'voices' else root / 'voice_config.json')
                target.write_bytes(b'[' * 2000 + b']' * 2000 if name == 'nested_source' else b'not JSON')
                before = self.artifacts(root)
                self.assertEqual(409, client.post('/api/generate_script/snapshot', json={'name': 'snapshot'}).status_code)
                self.assertEqual(before, self.artifacts(root))

    def test_batch_review_destination_ownership_is_preserved(self):
        with self.fixture() as (root, api, _), TestClient(api) as client:
            before = self.artifacts(root)
            with patch.object(core, 'process_state', {'batch_review': {
                    'running': True, 'tasks': [{'name': 'snapshot'}]}}):
                self.assertEqual(409, client.post('/api/generate_script/snapshot', json={'name': 'snapshot'}).status_code)
            self.assertEqual(before, self.artifacts(root))

    def test_provenance_read_does_not_block_same_loop_http(self):
        with self.fixture() as (_, api, _):
            entered = threading.Event()
            release = threading.Event()
            finished = threading.Event()
            original = script.get_saved_publication_source_bytes
            threads = []

            def paused(*args, **kwargs):
                threads.append(threading.get_ident())
                entered.set()
                try:
                    # Keep the reader held until cleanup. The timeout lets a
                    # synchronous reader return control to a blocked event loop.
                    if not release.wait(10):
                        raise TimeoutError('fixture snapshot reader not released')
                    return original(*args, **kwargs)
                finally:
                    finished.set()

            async def run():
                loop_thread = threading.get_ident()
                async with httpx.AsyncClient(transport=httpx.ASGITransport(api), base_url='http://fixture') as client:
                    task = asyncio.create_task(client.post('/api/generate_script/snapshot', json={'name': 'snapshot'}))
                    try:
                        self.assertTrue(await asyncio.to_thread(entered.wait, 10))
                        response = await asyncio.wait_for(client.get('/ping'), 10)
                        self.assertEqual({'ok': True}, response.json())
                        self.assertFalse(finished.is_set())
                        self.assertFalse(task.done())
                        self.assertTrue(threads)
                        self.assertTrue(all(value != loop_thread for value in threads))
                    finally:
                        release.set()
                        response = await asyncio.wait_for(task, 10)
                    self.assertEqual(200, response.status_code, response.text)
            with patch_family(SCRIPT_ROUTER_FAMILY, 'get_saved_publication_source_bytes', side_effect=paused):
                asyncio.run(run())
