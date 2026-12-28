"""Exercise compact polling through the actual HTTP router and stored chunks."""
import json
from pathlib import Path
from contextlib import contextmanager
import tempfile
import unittest
from unittest.mock import Mock, patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from routers import editor
from project import ProjectManager
from tests.refactor_patch_helpers import get_editor_family, patch_family


class EditorPollDeltaTests(unittest.TestCase):
    @contextmanager
    def delivery_fixture(self, voices, speakers):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = ProjectManager(tmp)
            rows = [dict(id=i, uid=f'row-{i}', text='Synthetic line.', instruct='Slowly, then pause.',
                         speaker=speaker, status='pending') for i, speaker in enumerate(speakers)]
            manager.save_chunks(rows)
            (root / 'voice_config.json').write_text(json.dumps(voices))
            app = FastAPI()
            app.include_router(editor.router)
            with patch_family(get_editor_family(), 'project_manager', manager), \
                    patch_family(get_editor_family(), 'SCRIPT_PATH', str(root / 'annotated_script.json')), TestClient(app) as client:
                yield root, client

    def test_delivery_marker_uses_the_rendered_root_at_the_line(self):
        voices = {
            'Ana': {'type': 'clone', 'ref_audio': 'clone_voices/ana.wav', 'ref_text': 'Hello.'},
            'Legacy': {'type': 'design', 'alias': 'Ana'},
            'Masked': {'type': 'clone', 'alias_of': 'Custom', 'alias': 'Ana'},
            'Custom': {'voice': 'Ryan', 'ref_audio': 'stale.wav'},
            'Lora': {'type': 'lora'}, 'Builtin': {'type': 'builtin_lora'}, 'Design': {'type': 'design'},
            'Together': {'type': 'ensemble', 'members': ['Ana', 'Custom']},
            'Narrator': {'type': 'clone', 'narrator_strategy': 'focus'},
            'Switch': {'type': 'design', 'versions': {'v1': {'type': 'clone'}},
                       'version_timeline': [{'from_index': '0', 'from_uid': 'row-11', 'version_id': 'v1'}]},
            'Cycle': {'type': 'clone', 'alias': 'Cycle'}, 'Broken': ['clone'],
            'MissingAlias': {'type': 'clone', 'alias': 'ANA'}, 'Incomplete': {'type': 'clone'},
            'UnknownType': {'type': 'Voice Clone', 'ref_audio': 'old.wav'},
        }
        speakers = ['ANA', 'Legacy', 'Masked', 'Custom', 'Lora', 'Builtin', 'Design', 'Together',
                    'Narrator', 'Narrator', 'Switch', 'Switch', 'Absent', 'Cycle', 'Broken',
                    'MissingAlias', 'Incomplete', 'UnknownType']
        with self.delivery_fixture(voices, speakers) as (root, client):
            path = root / 'chunks.json'
            rows = json.loads(path.read_bytes())
            rows[8]['focus_speaker'] = 'Custom'
            rows[9]['focus_speaker'] = 'Missing'
            path.write_text(json.dumps(rows))
            original = path.read_bytes()
            for url in ('/api/chunks', '/api/chunks/status'):
                response = client.get(url)
                self.assertEqual(200, response.status_code, response.text)
                views = response.json() if url == '/api/chunks' else response.json()['chunks']
                self.assertEqual([0, 1, 9, 11, 16], [row['id'] for row in views if row.get('clone_ignores_delivery')])
                self.assertEqual([row['instruct'] for row in rows], [row['instruct'] for row in views])
            self.assertEqual(original, path.read_bytes())

    def test_persona_preview_success_is_clone_and_failed_preview_remains_design(self):
        from generate_personas import _save_generated_preview
        with self.delivery_fixture({}, ['Ana', 'Ben']) as (root, client):
            preview = root / 'fixture.wav'
            import wave
            with wave.open(str(preview), 'wb') as handle:
                handle.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
                handle.writeframes(b'\x00\x00' * 240)
            engine = Mock()
            engine.generate_voice_design.side_effect = [(str(preview), None), ValueError('Fixture refusal')]
            voices = {'Ben': {'type': 'design', 'ref_audio': 'old.wav'}}
            self.assertTrue(_save_generated_preview(str(root), engine, voices, 'Ana', 'Patient.', 'Hello.'))
            self.assertFalse(_save_generated_preview(str(root), engine, voices, 'Ben', 'Patient.', 'Hello.'))
            (root / 'voice_config.json').write_text(json.dumps(voices))
            self.assertEqual(['clone', 'design'], [voices[name]['type'] for name in ('Ana', 'Ben')])
            marked = [row['speaker'] for row in client.get('/api/chunks').json() if row.get('clone_ignores_delivery')]
            self.assertEqual(['Ana'], marked)

    def test_voice_only_delta_and_speaker_edits_preserve_saved_delivery(self):
        voices = {'A': {'type': 'clone'}, 'B': {'type': 'custom', 'voice': 'Ryan'}}
        with self.delivery_fixture(voices, ['A', 'B']) as (root, client):
            rows_path = root / 'chunks.json'
            original = rows_path.read_bytes()
            snapshot = client.get('/api/chunks/status').json()
            self.assertIs(snapshot['chunks'][0]['clone_ignores_delivery'], True)
            voice_path = root / 'voice_config.json'
            for value in (json.dumps({'B': voices['B']}), json.dumps(voices), '{damaged'):
                voice_path.write_text(value)
                snapshot = client.get('/api/chunks/status', params={'revision': snapshot['revision']}).json()
                self.assertFalse(snapshot['full'])
                self.assertEqual([0], snapshot['changed_ids'])
                self.assertEqual(value == json.dumps(voices), bool(snapshot['chunks'][0].get('clone_ignores_delivery')))
                self.assertEqual(original, rows_path.read_bytes())
            voice_path.write_text(json.dumps(voices))
            params = {'expected_uid': 'row-0', 'expected_book_token': snapshot['book_token']}
            delivery = ' Calmer.\r\nThen <pause>. '
            saved = client.post('/api/chunks/0', params=params, json={'instruct': delivery})
            self.assertEqual(200, saved.status_code, saved.text)
            for name in ('B', 'A', '', 'A', 'Unassigned'):
                response = client.post('/api/chunks/0', params=params, json={'speaker': name})
                self.assertEqual(200, response.status_code, response.text)
                row = json.loads(rows_path.read_bytes())[0]
                self.assertNotIn('clone_ignores_delivery', row)
                self.assertEqual({**row, 'clone_ignores_delivery': True} if name == 'A' else row,
                                 response.json())
                self.assertEqual((name, delivery), (row['speaker'], row['instruct']))

    def test_fixed_cast_poll_resolves_each_script_spelling_once(self):
        voices = {'Ana': {'type': 'clone'}, 'Ben': {'type': 'custom'}}
        with self.delivery_fixture(voices, ['ANA', 'Ben'] * 50) as (_, client), \
                patch_family(get_editor_family(), 'get_chunk_render_voice_selection',
                             wraps=editor.get_chunk_render_voice_selection) as select:
            response = client.get('/api/chunks/status')
            self.assertEqual(response.status_code, 200, response.text)
            marked = [row['id'] for row in response.json()['chunks'] if row.get('clone_ignores_delivery')]
            self.assertEqual(marked, list(range(0, 100, 2)))
            self.assertEqual(select.call_count, 2)

    def test_delivery_cache_tracks_anchors_row_context_and_book_selection(self):
        voices = {
            'A': {'type': 'clone', 'versions': {'old': {'type': 'design'}},
                  'version_timeline': [{'from_index': 0, 'from_uid': 'row-3', 'version_id': 'old'}]},
            'NARRATOR': {'type': 'design', 'narrator_strategy': 'focus'},
        }
        with self.delivery_fixture(voices, ['A', 'NARRATOR', 'A', 'A', 'NARRATOR']) as (root, client), \
                patch_family(get_editor_family(), 'get_chunk_render_voice_selection',
                             wraps=editor.get_chunk_render_voice_selection) as select:
            rows_path = root / 'chunks.json'
            rows = json.loads(rows_path.read_bytes())
            rows[1]['focus_speaker'] = rows[4]['focus_speaker'] = 'A'
            rows_path.write_text(json.dumps(rows))

            def marked():
                listing = client.get('/api/chunks/status')
                self.assertEqual(200, listing.status_code, listing.text)
                return [row['uid'] for row in listing.json()['chunks'] if row.get('clone_ignores_delivery')]

            self.assertEqual(marked(), ['row-0', 'row-1', 'row-2'])
            self.assertEqual(select.call_count, 4)
            quality = client.get('/api/chunks/quality', params={
                'expected_book_token': client.get('/api/chunks/status').json()['book_token']})
            self.assertEqual(200, quality.status_code, quality.text)
            self.assertEqual(select.call_count, 4)
            rows[1]['focus_speaker'] = 'Absent'
            rows_path.write_text(json.dumps(rows))
            self.assertEqual(marked(), ['row-0', 'row-2'])
            self.assertEqual(select.call_count, 5)
            rows[0], rows[3] = rows[3], rows[0]
            for pos, row in enumerate(rows):
                row['id'] = pos
            rows_path.write_text(json.dumps(rows))
            self.assertEqual(marked(), [])
            before = select.call_count
            (root / 'state.json').write_text(json.dumps({'book_generation': 'next'}))
            self.assertEqual(marked(), [])
            self.assertGreater(select.call_count, before)

    def test_delivery_windows_follow_only_reached_voices_until_their_next_transition(self):
        readers = [f'Reader {i}' for i in range(11)]
        voices = {name: {'type': 'design'} for name in readers}
        voices.update({
            'NARRATOR': {'type': 'design', 'narrator_strategy': 'focus'},
            'Lead': {'type': 'clone', 'versions': {'relay': {'alias_of': 'NARRATOR'}},
                     'version_timeline': [{'from_index': 121, 'version_id': 'relay'}]},
            'Relay': {'alias_of': 'Lead'},
        })
        speakers = [*readers, 'Lead', 'Relay'] * 21
        with self.delivery_fixture(voices, speakers) as (root, client):
            path = root / 'chunks.json'
            rows = json.loads(path.read_bytes())
            for i, row in enumerate(rows):
                row['focus_speaker'] = readers[i % len(readers)]
            path.write_text(json.dumps(rows))
            with patch_family(get_editor_family(), 'get_chunk_render_voice_selection',
                              wraps=editor.get_chunk_render_voice_selection) as select:
                snapshot = client.get('/api/chunks/status').json()
                marked = [row['id'] for row in snapshot['chunks'] if row.get('clone_ignores_delivery')]
                self.assertEqual(marked, [i for i, name in enumerate(speakers)
                                          if name in ('Lead', 'Relay') and i < 121])
                for name in readers:
                    self.assertEqual(sum(call.args[1] == name for call in select.call_args_list), 1)
                select.reset_mock()
                self.assertEqual(client.get('/api/chunks/status', params={
                    'revision': snapshot['revision']}).json()['chunks'], [])
                select.assert_not_called()

    def test_detached_poll_cannot_block_a_save_or_replace_the_next_books_history(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from book_state_transaction import ensure_book_state

        with self.delivery_fixture({'A': {'type': 'design'}}, ['A']) as (root, client):
            token = client.get('/api/chunks/status').json()['book_token']
            cast_path = root / 'voice_config.json'
            cast_path.write_text(json.dumps({'A': {'type': 'clone'}}))
            entered, release = threading.Event(), threading.Event()
            classify = editor._is_clone_delivery

            def held(voices, chunk, index):
                if voices['A']['type'] == 'clone':
                    entered.set()
                    self.assertTrue(release.wait(5))
                return classify(voices, chunk, index)

            with patch_family(get_editor_family(), '_is_clone_delivery', held), ThreadPoolExecutor(1) as pool:
                older = pool.submit(client.get, '/api/chunks/status')
                try:
                    self.assertTrue(entered.wait(5))
                    edit = client.post('/api/chunks/0', params={'expected_uid': 'row-0',
                        'expected_book_token': token}, json={'instruct': 'Save during the poll.'})
                    self.assertEqual(edit.status_code, 200, edit.text)
                    with ensure_book_state(str(root)):
                        (root / 'state.json').write_text(json.dumps({'book_generation': 'new'}))
                        cast_path.write_text(json.dumps({'A': {'type': 'custom'}}))
                    current = client.get('/api/chunks/status').json()
                finally:
                    release.set()
                previous = older.result().json()
            self.assertEqual(previous['book_token'], token)
            self.assertTrue(previous['chunks'][0]['clone_ignores_delivery'])
            self.assertEqual(previous['chunks'][0]['instruct'], 'Slowly, then pause.')
            self.assertNotEqual(current['book_token'], token)
            self.assertNotIn('clone_ignores_delivery', current['chunks'][0])
            self.assertEqual(current['chunks'][0]['instruct'], 'Save during the poll.')
            delta = client.get('/api/chunks/status', params={'revision': current['revision']}).json()
            self.assertFalse(delta['full'])
            self.assertEqual(delta['chunks'], [])

    def test_delivery_cache_preserves_nested_narrator_timeline_and_version_order(self):
        # Demographic narrator selection uses the first matching saved version.
        clone = {'type': 'clone', 'versions': {'late': {'type': 'design'}},
                 'version_timeline': [{'from_index': 1, 'version_id': 'late'}]}
        plain = {'type': 'design'}
        narrator = {'type': 'design', 'narrator_strategy': 'gender',
                    'versions': {'one': clone, 'two': plain}}
        with self.delivery_fixture({'NARRATOR': narrator}, ['NARRATOR'] * 2) as (root, client):
            self.assertEqual([True, False], [bool(row.get('clone_ignores_delivery'))
                                             for row in client.get('/api/chunks').json()])
            narrator['versions'] = {'two': plain, 'one': clone}
            (root / 'voice_config.json').write_text(json.dumps({'NARRATOR': narrator}))
            self.assertFalse(any(row.get('clone_ignores_delivery') for row in client.get('/api/chunks').json()))

    def test_source_rebuilt_rows_use_the_current_speaker_and_narrator_context(self):
        cast = {'A': {'type': 'clone'}, 'B': {'type': 'design'},
                'NARRATOR': {'type': 'design', 'narrator_strategy': 'focus'}}
        with self.delivery_fixture(cast, ['NARRATOR']) as (root, client):
            self.assertFalse(client.get('/api/chunks').json()[0].get('clone_ignores_delivery'))
            script = [{'type': 'NARRATOR', 'text': 'Some time later.', 'focus_speaker': 'A'},
                      {'speaker': 'B', 'text': 'The water is calm.'}]
            (root / 'annotated_script.json').write_text(json.dumps(script))
            (root / 'chunks.json').unlink()
            rows = client.get('/api/chunks/status').json()['chunks']
            self.assertEqual([(row['speaker'], bool(row.get('clone_ignores_delivery'))) for row in rows],
                             [('NARRATOR', True), ('B', False)])
            self.assertEqual(json.loads((root / 'annotated_script.json').read_bytes()), script)

    def test_invalid_persisted_ids_are_consistently_refused_without_losing_progress_or_audio(self):
        import wave
        invalid = [None, True, '0', -1, 'missing', 'duplicate']
        for value in invalid:
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); pm = ProjectManager(tmp)
                audio = root / 'voice.wav'
                with wave.open(str(audio), 'wb') as handle:
                    handle.setnchannels(1); handle.setsampwidth(2); handle.setframerate(24000)
                    handle.writeframes(b'\x01\x00' * 240)
                audio_bytes = audio.read_bytes()
                row = {'id': value, 'uid': 'saved-row', 'speaker': 'NARRATOR',
                       'text': 'Synthetic saved sentence.', 'status': 'done', 'audio_path': audio.name}
                if value == 'missing':
                    row.pop('id')
                if value == 'duplicate':
                    row['id'] = 0
                rows = [row, dict(row, uid='other-row')] if value == 'duplicate' else [row]
                raw = json.dumps(rows).encode(); (root / 'chunks.json').write_bytes(raw)
                app = FastAPI(); app.include_router(editor.router)
                with patch_family(get_editor_family(), 'project_manager', pm), \
                        patch_family(get_editor_family(), 'SCRIPT_PATH', str(root / 'annotated_script.json')), \
                        TestClient(app, raise_server_exceptions=False) as client:
                    responses = [client.get('/api/chunks'), client.get('/api/chunks/status')]
                    self.assertEqual([409, 409], [response.status_code for response in responses])
                    self.assertTrue(all('chunk' in response.json()['detail'].lower() for response in responses))
                    self.assertEqual(raw, (root / 'chunks.json').read_bytes())
                    self.assertEqual(audio_bytes, audio.read_bytes())
                    self.assertEqual([], list(root.glob('chunks.json.corrupt*')))
                    fixed = dict(row, id=0)
                    (root / 'chunks.json').write_text(json.dumps([fixed]))
                    self.assertEqual(200, client.get('/api/chunks').status_code)
                    snapshot = client.get('/api/chunks/status')
                    self.assertEqual(200, snapshot.status_code)
                    self.assertEqual([{**fixed, 'recorded_input_state': 'not_recorded',
                        'recorded_input_reason': None, 'recorded_pronunciation_state': 'not_recorded'}],
                        snapshot.json()['chunks'])
                    self.assertEqual([fixed], pm.load_chunks())
                    self.assertEqual(audio_bytes, audio.read_bytes())

    def test_unchanged_poll_and_one_changed_row_do_not_transfer_book_text(self):
        with tempfile.TemporaryDirectory() as root:
            pm = ProjectManager(root)
            pm.save_chunks([{'id': i, 'uid': f'row-{i}', 'text': 'A long line. ' * 100,
                'speaker': 'Narrator', 'status': 'generating' if i == 7 else 'pending'} for i in range(500)])
            app = FastAPI(); app.include_router(editor.router)
            with patch_family(get_editor_family(), 'project_manager', pm), patch_family(get_editor_family(), 'SCRIPT_PATH', str(Path(root)/'annotated_script.json')), TestClient(app) as client:
                first = client.get('/api/chunks/status')
                self.assertEqual(200, first.status_code, first.text)
                data = first.json(); self.assertTrue(data['full']); self.assertEqual(500,len(data['chunks']))
                revision = data['revision']
                same = client.get('/api/chunks/status',params={'revision':revision}).json()
                self.assertFalse(same['full']); self.assertEqual([],same['chunks']); self.assertEqual([],same['changed_ids'])
                self.assertEqual(1,same['running_count']); self.assertLess(len(json.dumps(same)),500)
                pm._update_chunk_fields(7,status='done',audio_path='voicelines/7.wav')
                changed = client.get('/api/chunks/status',params={'revision':revision}).json()
                self.assertFalse(changed['full']);self.assertEqual([7],changed['changed_ids']);self.assertEqual(0,changed['running_count'])
                self.assertEqual('done',changed['chunks'][0]['status']);self.assertNotEqual(revision,changed['revision'])
                self.assertLess(len(json.dumps(changed)),len(first.content)//100)
                rows=pm.load_chunks();rows.reverse();pm.save_chunks(rows)
                reordered=client.get('/api/chunks/status',params={'revision':changed['revision']}).json()
                self.assertTrue(reordered['full']);self.assertEqual(499,reordered['chunks'][0]['id'])
                unknown=client.get('/api/chunks/status',params={'revision':'stale-client'}).json()
                self.assertTrue(unknown['full'])

    def test_native_journal_changes_invalidate_revision_without_snapshot_rewrite(self):
        from chunk_status_journal import ChunkStatusJournal
        with tempfile.TemporaryDirectory() as root:
            root=Path(root); pm=ProjectManager(str(root))
            pm.save_chunks([{'id':0,'uid':'row','text':'Hello','status':'generating'}])
            app=FastAPI();app.include_router(editor.router)
            with patch_family(get_editor_family(),'project_manager',pm),patch_family(get_editor_family(),'SCRIPT_PATH',str(root/'annotated_script.json')),TestClient(app) as client:
                first=client.get('/api/chunks/status').json();before=(root/'chunks.json').read_bytes()
                ChunkStatusJournal(root/'chunks.json',{'active_book_id':None,'book_generation':None}).apply_update('row',{'status':'done','audio_path':'one.wav'})
                changed=client.get('/api/chunks/status',params={'revision':first['revision']}).json()
                self.assertEqual(before,(root/'chunks.json').read_bytes())
                self.assertEqual([0],changed['changed_ids']);self.assertEqual('one.wav',changed['chunks'][0]['audio_path'])
                self.assertNotEqual(first['revision'],changed['revision'])
                files={p.name:p.read_bytes() for p in root.iterdir() if p.is_file()}
                same=client.get('/api/chunks/status',params={'revision':changed['revision']}).json()
                self.assertEqual([],same['chunks']);self.assertEqual(files,{p.name:p.read_bytes() for p in root.iterdir() if p.is_file()})

    def test_book_content_uid_deletion_and_eviction_force_full_resynchronization(self):
        import editor_poll_snapshot as snapshots
        state=snapshots.EditorPollSnapshots();rows=[{'id':0,'uid':'one','text':'hello','status':'pending'}]
        first=state.ensure_snapshot(rows,['book',1]);revision=first['revision']
        for changed in ([dict(rows[0],text='new text')],[dict(rows[0],uid='replacement')],[]):
            with self.subTest(rows=changed):
                report=state.ensure_snapshot(changed,['book',1],revision)
                self.assertTrue(report['full']);self.assertNotEqual(revision,report['revision'])
        other=state.ensure_snapshot(rows,['book',2],revision)
        self.assertTrue(other['full']);self.assertNotEqual(revision,other['revision'])
        state=snapshots.EditorPollSnapshots();old=state.ensure_snapshot(rows,['book',1])['revision']
        for i in range(12):state.ensure_snapshot([dict(rows[0],status=f'status-{i}')],['book',1])
        self.assertLessEqual(len(state._history),8)
        report=state.ensure_snapshot(rows,['book',1],old)
        self.assertTrue(report['full']);self.assertEqual(rows,report['chunks'])

    def test_atomic_journal_take_selection_resynchronizes_authored_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);manager=ProjectManager(tmp)
            manager.save_chunks([dict(id=0,uid='line',text='Synthetic words.',speaker='NARRATOR',
                                      status='pending',take=1)])
            manager._get_status_journal_locked().ensure_writable()
            app=FastAPI();app.include_router(editor.router)
            with patch_family(get_editor_family(),'project_manager',manager), \
                    patch_family(get_editor_family(),'SCRIPT_PATH',str(root/'annotated_script.json')),TestClient(app) as client:
                first=client.get('/api/chunks/status').json()
                original=(root/'chunks.json').read_bytes()
                manager._update_chunk_fields_by_uid('line',take=2)
                selected=client.get('/api/chunks/status',params={'revision':first['revision']}).json()
                self.assertTrue(selected['full'])
                self.assertEqual(selected['chunks'][0]['take'],2)
                self.assertEqual((root/'chunks.json').read_bytes(),original)
