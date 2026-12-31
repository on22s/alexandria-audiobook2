"""Real cast-file reads and lock waits must leave other HTTP requests responsive."""
import asyncio
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import call, patch

import httpx
from fastapi import FastAPI

import cast_list
from cast_list import get_cast_list_path, save_cast_list
from routers import script
from tests.test_support import get_deep_json_array
from three_pass_generate import get_cast_from_data
from utils import atomic_json_write, file_lock
import ruijerd_batch_script_jobs
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY


CAST = [{'name': 'ALICE', 'aliases': []}]


class CastListAsyncRoutesTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        source = self.root / 'book.txt'
        source.write_text('A synthetic source for a cast-list scheduling test.', encoding='utf-8')
        atomic_json_write({'input_file_path': str(source)}, self.root / 'state.json')
        self.cast_path = Path(get_cast_list_path(str(source), str(self.root)))
        save_cast_list(str(self.cast_path), CAST)
        data_patch = patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', str(self.root))
        data_patch.__enter__()
        self.addCleanup(data_patch.__exit__, None, None, None)
        application = FastAPI()
        application.include_router(script.router)

        @application.get('/fixture-ping')
        async def ping():
            return {'ready': True}

        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=application),
                                       base_url='http://fixture')
        self.addAsyncCleanup(self.client.aclose)

    async def require_responsive_request(self, method, entered, release, threads):
        """A timer bounds a broken implementation without making a stall pass."""
        timer = threading.Timer(5, release.set)
        timer.start()
        request = asyncio.create_task(self.client.request(
            method, '/api/cast_list', **({'json': {'cast': CAST}} if method == 'POST' else {})))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            response = await asyncio.wait_for(self.client.get('/fixture-ping'), .5)
            self.assertEqual({'ready': True}, response.json())
            self.assertFalse(request.done(), 'cast-file work blocked other requests until it finished')
            self.assertTrue(threads)
            self.assertTrue(all(value != threading.get_ident() for value in threads))
        finally:
            release.set()
            timer.cancel()
            timer.join()
            result = await asyncio.wait_for(request, 3)
        self.assertEqual(200, result.status_code)
        return result.json()

    async def test_get_reports_accent_identity_collisions_and_keeps_other_payloads_unchanged(self):
        # #2468: a fold-only pair main loaded stays loadable, is reported, and
        # is returned unrenamed. The editor still decides what to show.
        accent = [{'name': 'JOSÉ', 'aliases': []}, {'name': 'JOSE', 'aliases': []}]
        collision = [{'kind': 'canonical', 'variants': ['JOSE', 'JOSÉ']}]
        save_cast_list(str(self.cast_path), accent)
        result = (await self.client.get('/api/cast_list')).json()
        self.assertEqual(accent, result['cast'])
        self.assertEqual(collision, result['identity_collisions'])
        previous = json.loads(self.cast_path.read_bytes())
        with patch_family(THREE_PASS_FAMILY, 'get_cast_from_data', wraps=get_cast_from_data) as validate:
            saved = (await self.client.post('/api/cast_list', json={'cast': accent})).json()
        self.assertEqual([call(previous), call(accent, saved=False, kept=frozenset())], validate.call_args_list)
        self.assertEqual({'status': 'saved', 'count': 2, 'identity_collisions': collision,
                          'cast_sha256': hashlib.sha256(self.cast_path.read_bytes()).hexdigest()}, saved)
        # Case/punctuation variants main itself collapsed are not fold rows, and
        # their payload is the pre-#2468 shape plus cast_sha256 (#4790).
        benign = [{'name': 'MR. SMITH', 'aliases': []}, {'name': 'MR SMITH', 'aliases': []}]
        save_cast_list(str(self.cast_path), benign)
        self.assertEqual({'cast': benign, 'count': 2, 'written': None, 'edited': False,
                          'cast_sha256': hashlib.sha256(self.cast_path.read_bytes()).hexdigest()},
                         (await self.client.get('/api/cast_list')).json())
        # An older file without provenance still loads and reports the pair.
        atomic_json_write({'cast': accent}, self.cast_path)
        older = (await self.client.get('/api/cast_list')).json()
        self.assertEqual(accent, older['cast'])
        self.assertEqual(collision, older['identity_collisions'])
        # A file generation would refuse stays readable, with no invented row.
        atomic_json_write({'cast': [{'name': 'JOSÉ', 'aliases': []},
                                   {'name': 'josé', 'aliases': []}]}, self.cast_path)
        refused = (await self.client.get('/api/cast_list')).json()
        self.assertEqual(2, refused['count'])
        self.assertNotIn('identity_collisions', refused)
        self.cast_path.unlink()
        self.assertEqual({'cast': None}, (await self.client.get('/api/cast_list')).json())

    async def test_only_a_cast_from_an_older_builder_says_so(self):
        """#3778: a build has "written". Without a builder version, it is from before there was one. Other replies stay the same."""
        written, version = {'written': '2026-10-03T10:00:00', 'model': 'fixture'}, cast_list.CAST_BUILDER_VERSION
        for name, document, is_older, is_older_after_edit in (
                ('no version', {'provenance': written}, True, True),
                ('an older version', {'provenance': {**written, 'builder_version': version - 1}}, True, True),
                ('a version in quotes', {'provenance': {**written, 'builder_version': str(version)}}, True, True),
                ('a version that is no number', {'provenance': {**written, 'builder_version': True}}, True, True),
                ('an old cast with edits', {'provenance': {**written, 'edited': '2026-10-04T10:00:00'}}, True, True),
                ('no provenance', {}, True, False),
                ('an empty record', {'provenance': None}, True, False),
                ('this version', {'provenance': {**written, 'builder_version': version}}, False, False),
                ('a newer version', {'provenance': {**written, 'builder_version': version + 1}}, False, False),
                ('typed by the user', {'provenance': {'edited': '2026-10-04T10:00:00'}}, False, False),
                ('approved in the roster', {'provenance': {'character_roster': 1}}, False, False)):
            with self.subTest(name):
                atomic_json_write({'cast': CAST, **document}, self.cast_path)
                before = self.cast_path.read_bytes()
                provenance = document.get('provenance') or {}
                self.assertEqual(
                    {'cast': CAST, 'count': 1, 'written': provenance.get('edited') or provenance.get('written'),
                     'edited': 'edited' in provenance, 'cast_sha256': hashlib.sha256(before).hexdigest(),
                     **({'built_by_older_version': True} if is_older else {})},
                    (await self.client.get('/api/cast_list')).json())
                self.assertEqual(before, self.cast_path.read_bytes())
                note = {'built_by_older_version': True} if is_older_after_edit else {}
                saved = (await self.client.post('/api/cast_list', json={'cast': CAST})).json()
                self.assertEqual({'status': 'saved', 'count': 1,
                                  'cast_sha256': hashlib.sha256(self.cast_path.read_bytes()).hexdigest(), **note}, saved)
                after = json.loads(self.cast_path.read_bytes())['provenance']
                kept = {key: value for key, value in provenance.items() if key != 'edited'}
                self.assertEqual(kept, {key: after.get(key) for key in kept})
                self.assertEqual(is_older_after_edit, (await self.client.get('/api/cast_list')).json().get('built_by_older_version', False))

    async def test_editor_reads_legacy_group_alias_but_refuses_a_new_one(self):
        legacy = [{'name': '张三', 'aliases': ['众人']}]
        atomic_json_write({'cast': legacy}, self.cast_path)
        original = self.cast_path.read_bytes()
        self.assertEqual(legacy, (await self.client.get('/api/cast_list')).json()['cast'])
        edit = [{'name': '张三', 'aliases': ['村民们']}]
        refused = await self.client.post('/api/cast_list', json={'cast': edit})
        self.assertEqual(400, refused.status_code)
        self.assertIn('protected cast alias', refused.json()['detail'])
        self.assertEqual(original, self.cast_path.read_bytes())
        corrected = [
            {'name': '张三', 'aliases': ['老张']},
            {'name': '王小雨', 'aliases': ['两位警察的女儿']},
            {'name': 'АЛЕКСАНДР ПЕТРОВ', 'aliases': ['АЛЕКСАНДР И. ПЕТРОВ']},
            {'name': '福尔摩斯', 'aliases': ['夏洛克・福尔摩斯']},
            {'name': '晶子', 'aliases': ['与謝野・晶子']},
            {'name': '春子', 'aliases': ['二人の母親である春子']},
            {'name': '康成', 'aliases': ['川端・康成']},
            {'name': 'ИВАН', 'aliases': ['1-Й СТРАЖНИК']},
            {'name': '王五', 'aliases': ['一名观众']},
            {'name': '原田', 'aliases': ['原田と呼ばれた男']},
        ]
        saved = await self.client.post('/api/cast_list', json={'cast': corrected})
        self.assertEqual(200, saved.status_code)
        self.assertEqual(corrected, (await self.client.get('/api/cast_list')).json()['cast'])

    async def test_both_editors_accept_only_spelling_changes_to_a_group(self):
        registry = self.cast_path.with_name('aliases.json')
        atomic_json_write({}, str(registry))
        with patch_family(SCRIPT_ROUTER_FAMILY, 'CHARACTER_ALIASES_PATH', str(registry)):
            for alias, name in (('LES ELEVES', 'LES ÉLÈVES'), ('LE CHŒUR', 'LE CHOEUR')):
                for owner, status in ((name, 200), ('MARIE', 400), ('LES GARDES', 400)):
                    cast = [{'name': owner, 'aliases': [alias]}]
                    link = {alias: owner}
                    for url, payload, path in (('/api/character_aliases', link, registry),
                                               ('/api/cast_list', {'cast': cast}, self.cast_path)):
                        with self.subTest(url=url, alias=alias, owner=owner):
                            before = path.read_bytes()
                            result = await self.client.post(url, json=payload)
                            self.assertEqual(status, result.status_code, result.text)
                            if status == 400:
                                self.assertEqual(before, path.read_bytes())
                            elif path == registry:
                                self.assertEqual(link, json.loads(path.read_bytes()))
                            else:
                                self.assertEqual(cast, json.loads(path.read_bytes())['cast'])

    async def test_both_editors_accept_a_title_that_looks_like_a_name(self):
        registry = self.cast_path.with_name('aliases.json')
        with patch_family(SCRIPT_ROUTER_FAMILY, 'CHARACTER_ALIASES_PATH', str(registry)):
            for alias, name in (('上司・田中太郎', '田中太郎'), ('丈夫・王建国', '王建国'), ('程序员・李小明', '李小明'),
                                ('妹・ゆり子', 'ゆり子'), ('隊長・隼人', '隼人'), ('长子・李小明', '李小明'), ('优雅、高贵的夫人', '王夫人')):
                with self.subTest(alias=alias):
                    result = await self.client.post('/api/character_aliases', json={alias: name})
                    self.assertEqual(200, result.status_code, result.text)
                    cast = [{'name': name, 'aliases': [alias]}]
                    result = await self.client.post('/api/cast_list', json={'cast': cast})
                    self.assertEqual(200, result.status_code, result.text)
                    self.assertEqual(cast, json.loads(self.cast_path.read_bytes())['cast'])

    async def test_an_unrelated_edit_keeps_a_saved_group_alias(self):
        registry = self.cast_path.with_name('aliases.json')
        with patch_family(SCRIPT_ROUTER_FAMILY, 'CHARACTER_ALIASES_PATH', str(registry)):
            original = {'众人': '张三', '渡辺・さくら': 'さくら'}
            atomic_json_write(original | {'CROWD': 'JOHN', 'UNKNOWN': 'PAUL'}, str(registry))
            for edit, status in (({'CROWD': 'JOHN'}, 400), ({'UNKNOWN': 'PAUL'}, 400),
                                 (original | {'小李': '李四'}, 200), ({'众人': '李四'}, 400),
                                 (original | {'村民们': '张三'}, 400), ({'小李': '李四'}, 200), (original, 400)):
                before = registry.read_bytes()
                response = await self.client.post('/api/character_aliases', json=edit)
                self.assertEqual(status, response.status_code, edit)
                if status == 200:
                    self.assertEqual(edit, json.loads(registry.read_bytes()))
                else:
                    self.assertEqual(before, registry.read_bytes())
            registry.write_text('{damaged')
            self.assertEqual(200, (await self.client.post('/api/character_aliases', json={'小李': '李四'})).status_code)

    async def test_a_saved_cast_can_keep_but_not_add_or_redirect_group_aliases(self):
        person = {'name': 'さくら', 'aliases': ['渡辺・さくら']}
        saved = [person, {'name': '张三', 'aliases': ['众人']}, {'name': '李四', 'aliases': []}]
        atomic_json_write({'cast': saved}, self.cast_path)
        for aliases, more, status in ((['众人'], ['小李'], 200), (['众人', '村民们'], [], 400),
                                      ([], ['众人'], 400), ([], ['小李'], 200), (['众人'], [], 400)):
            cast = [person, {'name': '张三', 'aliases': aliases}, {'name': '李四', 'aliases': more}]
            before = self.cast_path.read_bytes()
            response = await self.client.post('/api/cast_list', json={'cast': cast})
            self.assertEqual(status, response.status_code, cast)
            if status == 200:
                self.assertEqual(cast, (await self.client.get('/api/cast_list')).json()['cast'])
            else:
                self.assertEqual(before, self.cast_path.read_bytes())
        # A cast that generation could never load cannot authorize a protected pair.
        atomic_json_write({'cast': saved + [saved[-1]]}, self.cast_path)
        self.assertEqual(400, (await self.client.post('/api/cast_list', json={'cast': saved})).status_code)
        self.assertEqual(200, (await self.client.post('/api/cast_list', json={'cast': [person]})).status_code)

    async def test_get_reads_cast_in_worker_and_preserves_response(self):
        entered, release, threads = threading.Event(), threading.Event(), []
        original = script.safe_load_json

        def read(path, *args, **kwargs):
            threads.append(threading.get_ident())
            if Path(path) == self.cast_path:
                entered.set()
                release.wait(10)
            return original(path, *args, **kwargs)

        with patch_family(SCRIPT_ROUTER_FAMILY, 'safe_load_json', side_effect=read):
            result = await self.require_responsive_request('GET', entered, release, threads)
        self.assertEqual({'cast': CAST, 'count': 1, 'written': None, 'edited': False,
                          'cast_sha256': hashlib.sha256(self.cast_path.read_bytes()).hexdigest()}, result)

    async def require_responsive_lock_wait(self, method, while_held=None):
        acquired, entered, release = threading.Event(), threading.Event(), threading.Event()
        threads = []

        def hold_lock():
            with file_lock(str(self.cast_path)):
                acquired.set()
                release.wait(10)
                if while_held:
                    while_held()

        @contextmanager
        def observed_lock(path, *args, **kwargs):
            threads.append(threading.get_ident())
            entered.set()
            with file_lock(path, *args, **kwargs):
                yield

        holder = threading.Thread(target=hold_lock)
        holder.start()
        try:
            self.assertTrue(await asyncio.to_thread(acquired.wait, 1))
            with patch_family(SCRIPT_ROUTER_FAMILY, 'file_lock', observed_lock):
                return await self.require_responsive_request(method, entered, release, threads)
        finally:
            release.set()
            await asyncio.to_thread(holder.join, 3)
            self.assertFalse(holder.is_alive())

    async def test_get_does_not_report_an_unreadable_cast_list_as_absent(self):
        self.cast_path.write_bytes(b'{"cast":[],"extra":' + get_deep_json_array() + b'}')
        response = await self.client.get('/api/cast_list')
        self.assertEqual(409, response.status_code)
        self.cast_path.unlink()
        self.assertEqual({'cast': None}, (await self.client.get('/api/cast_list')).json())

    async def test_save_refuses_to_drop_unreadable_cast_provenance(self):
        nested = get_deep_json_array()
        before = b'{"provenance":{"model":"original"},"cast":[],"extra":' + nested + b'}'
        self.cast_path.write_bytes(before)
        response = await self.client.post('/api/cast_list', json={'cast': CAST})
        self.assertEqual(400, response.status_code)
        self.assertEqual(before, self.cast_path.read_bytes())

    async def test_save_waits_for_real_lock_without_blocking_ping(self):
        # A build writes while holding the lock the save is waiting for. The
        # save must carry that provenance forward, not one read before waiting.
        def build_writes():  # the build's atomic write, landing while it holds the lock
            atomic_json_write({'cast': CAST, 'provenance': {'model': 'written-by-build'}}, str(self.cast_path))

        result = await self.require_responsive_lock_wait('POST', while_held=build_writes)
        self.assertEqual({'status': 'saved', 'count': 1,
                          'cast_sha256': hashlib.sha256(self.cast_path.read_bytes()).hexdigest()}, result)
        document = json.loads(self.cast_path.read_text(encoding='utf-8'))
        self.assertEqual(CAST, document['cast'])
        self.assertTrue(document['provenance']['edited'])
        self.assertEqual('written-by-build', document['provenance'].get('model'))
        # The build path itself now takes the same lock the routes use.
        held, attempted = threading.Event(), threading.Event()

        @contextmanager
        def observed_build_lock(path, *args, **kwargs):
            attempted.set()
            with file_lock(path, *args, **kwargs):
                yield

        with patch('cast_list.file_lock', observed_build_lock):
            writer = threading.Thread(target=lambda: (save_cast_list(str(self.cast_path), CAST, {'model': 'b'}),
                                                      held.set()))
            try:
                with file_lock(str(self.cast_path)):
                    before_write = self.cast_path.read_bytes()
                    writer.start()
                    self.assertTrue(attempted.wait(3), 'save_cast_list did not attempt the shared lock')
                    self.assertFalse(held.wait(.3), 'save_cast_list wrote while another holder had the lock')
                    self.assertEqual(before_write, self.cast_path.read_bytes())
            finally:
                writer.join(3)
        self.assertFalse(writer.is_alive())
        self.assertTrue(held.is_set())

    async def test_delete_waits_for_real_lock_without_blocking_ping(self):
        self.assertEqual({'status': 'deleted'}, await self.require_responsive_lock_wait('DELETE'))
        self.assertFalse(self.cast_path.exists())

    async def test_refusals_and_missing_list_preserve_existing_behavior(self):
        previous = self.cast_path.read_bytes()
        bad = await self.client.post('/api/cast_list', json={'cast': [{'aliases': ['X']}]})
        self.assertEqual(400, bad.status_code)
        self.assertTrue(bad.json()['detail'].startswith('Cast list refused:'))
        self.assertEqual(previous, self.cast_path.read_bytes())
        self.cast_path.unlink()
        self.assertEqual({'cast': None}, (await self.client.get('/api/cast_list')).json())
        self.assertEqual({'status': 'deleted'}, (await self.client.delete('/api/cast_list')).json())
        atomic_json_write({}, self.root / 'state.json')
        for method in ('GET', 'POST', 'DELETE'):
            with self.subTest(method=method):
                result = await self.client.request(method, '/api/cast_list',
                    **({'json': {'cast': CAST}} if method == 'POST' else {}))
                self.assertEqual(400, result.status_code)
                self.assertEqual({'detail': 'No input file selected'}, result.json())

    async def test_build_snapshots_shared_saved_controls_and_source_digest(self):
        config = {'generation': {'cast_list_incremental': True, 'cast_list_source_chars': 1234, 'cast_list_max_tokens': 12000}}
        with patch_family(SCRIPT_ROUTER_FAMILY, 'load_app_config', return_value=config), patch_family(SCRIPT_ROUTER_FAMILY, 'schedule_claimed_background_task') as schedule:
            response = await self.client.post('/api/cast_list/build', json={'strip_front_matter': False})
        self.assertEqual(200, response.status_code, response.text)
        command = schedule.call_args.args[3]
        self.assertIn('--incremental', command)
        self.assertIn('--no-strip-front-matter', command)
        self.assertEqual('1234', command[command.index('--source-chars') + 1])
        self.assertEqual('12000', command[command.index('--max-tokens') + 1])
        self.assertEqual(self.cast_path.stem, command[command.index('--source-sha256') + 1])
        with patch_family(SCRIPT_ROUTER_FAMILY, 'load_app_config', return_value=config), patch_family(SCRIPT_ROUTER_FAMILY, 'schedule_claimed_background_task') as schedule:
            response = await self.client.post('/api/cast_list/build', json={'incremental': False, 'max_tokens': 16000})
        self.assertEqual(200, response.status_code)
        self.assertIn('--no-incremental', schedule.call_args.args[3])
        self.assertIn('16000', schedule.call_args.args[3])

    async def test_build_rejects_invalid_controls_before_scheduling(self):
        for body in ({'incremental': 'true'}, {'source_chars': True}, {'source_chars': 0}, {'source_chars': 1200001}, {'max_tokens': 0}, {'max_tokens': 1.5}):
            with self.subTest(body=body), patch_family(SCRIPT_ROUTER_FAMILY, 'schedule_claimed_background_task') as schedule:
                response = await self.client.post('/api/cast_list/build', json=body)
                self.assertEqual(422, response.status_code, response.text)
                schedule.assert_not_called()

    async def test_generation_command_carries_batch_alias_override_and_preflight_cast_identity(self):
        command = script.build_generate_script_command(str(self.root / 'book.txt'), cast_file=str(self.cast_path), cast_aliases=True)
        self.assertIn('--cast-aliases', command)
        settings = {'cast_aliases': True}
        first = ruijerd_batch_script_jobs.get_cast_sizing_settings(settings, self.cast_path)
        self.assertEqual([['ALICE']], first['cast']['alias_groups'])
        save_cast_list(str(self.cast_path), [{'name': 'ALICE', 'aliases': ['THE PILOT']}])
        second = ruijerd_batch_script_jobs.get_cast_sizing_settings(settings, self.cast_path)
        self.assertNotEqual(first['cast']['sha256'], second['cast']['sha256'])
        ordinary = ruijerd_batch_script_jobs.get_cast_sizing_settings({}, self.cast_path)
        self.assertNotIn('cast_aliases', ordinary)
        self.assertEqual(['ALICE'], ordinary['cast']['names'])
        self.assertEqual(second['cast']['sha256'], ordinary['cast']['sha256'])

    async def test_batch_runs_cast_before_generation_and_keeps_failure_cancel_fences(self):
        source = str(self.root / 'book.txt')
        output = str(self.root / 'script.json')
        settings = {'incremental': True, 'source_chars': 1234, 'max_tokens': 12000}
        job = {'index': 0, 'filename': 'book.epub', 'input_path': source, 'output_path': output,
               'dispatch_context': 32768, 'safe_stem': 'script', 'build_cast_list': True, 'cast_list_settings': settings}
        for cast_rc, cancel in ((0, False), (1, False), (0, True)):
            with self.subTest(cast_rc=cast_rc, cancel=cancel):
                state = {'workers': 1, 'tasks': [{}], 'logs': [], 'cancel': False}
                self.cast_path.unlink(missing_ok=True)
                commands = []
                def run(command, *args, **kwargs):
                    commands.append(command)
                    if len(commands) == 1:
                        state['cancel'] = cancel
                        if not cast_rc and not cancel:
                            save_cast_list(str(self.cast_path), CAST)
                        return cast_rc, None
                    frozen = Path(command[command.index('--cast-file') + 1])
                    self.assertNotEqual(self.cast_path, frozen)
                    self.assertEqual(self.cast_path.read_bytes(), frozen.read_bytes())
                    return 0, None
                with patch_family(SCRIPT_ROUTER_FAMILY, '_stream_subprocess_to_logs', side_effect=run), patch_family(SCRIPT_ROUTER_FAMILY, 'get_active_reasoning_effort', return_value=None):
                    script._run_claimed_batch_script_job(job, state, str(self.root / 'log'), 1)
                self.assertIn('--incremental', commands[0])
                self.assertIn('1234', commands[0])
                self.assertIn('12000', commands[0])
                if cast_rc or cancel:
                    self.assertEqual(1, len(commands))
                    self.assertEqual('cancelled' if cancel else 'failed', state['tasks'][0]['status'])
                else:
                    self.assertEqual(2, len(commands))
                    self.assertIn('--cast-aliases', commands[1])
                    self.assertEqual('book.epub', commands[0][commands[0].index('--source-name') + 1])
                    self.assertEqual('done', state['tasks'][0]['status'])
