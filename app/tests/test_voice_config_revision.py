from contextlib import ExitStack
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st
from routers import voices
from tests import hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from utils import atomic_json_write
import voice_config_store as store
from voice_config_store import get_voice_config_revision
from book_state_transaction import ensure_book_state, apply_book_state_locked, apply_book_input_selection


class VoiceConfigRevisionTests(unittest.TestCase):
    def fixture(self, root, stack):
        script=root/'annotated_script.json';script.write_text('[{"speaker":"ALICE","text":"Original source."}]')
        path=root/'voice_config.json';path.write_text('{"ALICE":{"description":"initial","persona_voice_audit":{"notes":"preserve"}}}')
        (root/'state.json').write_text('{"active_book_id":"book","book_generation":"one"}')
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES,'VOICE_CONFIG_PATH',str(path)))
        stack.enter_context(patch_family(VOICE_ROUTE_MODULES,'SCRIPT_PATH',str(script)))
        app=FastAPI();app.include_router(voices.router)
        return stack.enter_context(TestClient(app)),path

    def payload(self, snapshot, description):
        return {'revision':snapshot['revision'],'book_token':snapshot['book_token'],'voices':{'ALICE':{'type':'design','description':description}}}

    def test_success_acknowledges_exact_revision_and_preserves_audit(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);client,path=self.fixture(root,stack)
            snapshot=client.get('/api/voice_config/snapshot').json();self.assertEqual('ALICE',snapshot['voices'][0]['name'])
            result=client.post('/api/voice_config/save',json=self.payload(snapshot,'new voice'));self.assertEqual(200,result.status_code,result.text)
            saved=json.loads(path.read_bytes());self.assertEqual('new voice',saved['ALICE']['description']);self.assertEqual({'notes':'preserve'},saved['ALICE']['persona_voice_audit'])
            self.assertEqual(get_voice_config_revision(saved),result.json()['revision']);self.assertEqual(snapshot['book_token'],result.json()['book_token'])

    def test_stale_revision_after_another_tab_or_audit_edit_cannot_overwrite_bytes(self):
        for mutation in ('tab','audit'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
                root=Path(tmp);client,path=self.fixture(root,stack);snapshot=client.get('/api/voice_config/snapshot').json()
                if mutation=='tab':
                    result=client.post('/api/voice_config/save',json=self.payload(snapshot,'newer tab'));self.assertEqual(200,result.status_code,result.text)
                else:
                    result=client.post('/api/voices/ALICE/persona-voice-audit',json={'suggestion_reason':'new human audit'});self.assertEqual(200,result.status_code,result.text)
                before=path.read_bytes();result=client.post('/api/voice_config/save',json=self.payload(snapshot,'stale edit'));self.assertEqual(409,result.status_code,result.text);self.assertEqual(before,path.read_bytes())

    def test_book_switch_reload_source_change_and_input_selection_reject_old_book(self):
        for mutation in ('book','reload','source','input'):
            with self.subTest(mutation=mutation),tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
                root=Path(tmp);client,path=self.fixture(root,stack);snapshot=client.get('/api/voice_config/snapshot').json()
                if mutation=='input':apply_book_input_selection(tmp,'different.txt','different')
                else:
                    replacements={'state.json':b'{"active_book_id":"different","book_generation":"two"}'} if mutation=='book' else {'state.json':b'{"active_book_id":"book","book_generation":"two"}'} if mutation=='reload' else {'annotated_script.json':b'[{"speaker":"ALICE","text":"Changed source."}]'}
                    with ensure_book_state(tmp):apply_book_state_locked(tmp,replacements,[])
                before=path.read_bytes();result=client.post('/api/voice_config/save',json=self.payload(snapshot,'wrong-book edit'));self.assertEqual(409,result.status_code,result.text);self.assertIn('Active book changed',result.json()['detail']);self.assertEqual(before,path.read_bytes())

    def test_two_concurrent_clients_have_one_winner_for_the_same_revision(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);client,path=self.fixture(root,stack);snapshot=client.get('/api/voice_config/snapshot').json()
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(client.post,'/api/voice_config/save',json=self.payload(snapshot,value)) for value in ('first','second')]
                results=[future.result(timeout=15) for future in futures]
            self.assertEqual([200,409],sorted(result.status_code for result in results))
            winner=next(value for value,result in zip(('first','second'),results) if result.status_code==200)
            self.assertEqual(winner,json.loads(path.read_text())['ALICE']['description'])

    def test_initial_empty_book_and_bad_tokens_are_handled_without_false_admission(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);client,path=self.fixture(root,stack);(root/'annotated_script.json').unlink();path.unlink()
            response=client.get('/api/voice_config/snapshot');self.assertEqual(200,response.status_code,response.text);snapshot=response.json();self.assertEqual([],snapshot['voices']);self.assertEqual({},snapshot['config'])
            payload=self.payload(snapshot,'bad');payload['revision']='invalid';result=client.post('/api/voice_config/save',json=payload);self.assertEqual(422,result.status_code);self.assertFalse(path.exists())
            payload=self.payload(snapshot,'bad');payload['book_token']='0'*64;result=client.post('/api/voice_config/save',json=payload);self.assertEqual(409,result.status_code);self.assertFalse(path.exists())

    def test_nonfinite_and_deep_nesting_refuse_before_any_write(self):
        # Raw NaN/Infinity must travel as request bytes (httpx json= would
        # refuse client-side); the server must validate the final proposed
        # map BEFORE committing, leaving every file byte-identical.
        # Parser limits vary by runtime (some parsers accept deep bodies
        # that the storage encoder cannot write), so the authoritative
        # refusal is the shared storable validator matching the stored
        # encoding, not the request parser.
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, path = self.fixture(root, stack)
            (root / 'chunks.json').write_text('[{"id": 1, "speaker": "ALICE", "text": "Original source.", "status": "done", "audio_path": "take.wav"}]')
            snapshot = client.get('/api/voice_config/snapshot').json()
            before_files = {name: (root / name).read_bytes() for name in
                            ('voice_config.json', 'annotated_script.json', 'state.json', 'chunks.json')}
            def raw_payload(versions_value):
                payload = {'revision': snapshot['revision'], 'book_token': snapshot['book_token'],
                           'voices': {'ALICE': {'type': 'custom', 'voice': 'Serena',
                                                'versions': {'v1': versions_value}}}}
                return json.dumps(payload)  # allow_nan=True: emits NaN/Infinity tokens
            cases = {
                'nan': {'n': float('nan')},
                'infinity': {'n': float('inf')},
                'neg_infinity': {'n': float('-inf')},
            }
            for label, versions_value in cases.items():
                with self.subTest(case=label):
                    result = client.post('/api/voice_config/save', content=raw_payload(versions_value),
                                         headers={'Content-Type': 'application/json'})
                    self.assertIn(result.status_code, (400, 409, 422), result.text)
                    self.assertEqual(before_files, {name: (root / name).read_bytes() for name in before_files},
                                     'nonfinite payload must not be written')
            # Deeply nested: whether the request parser or the storable
            # validator refuses it, nothing is written and no exception
            # escapes as a 500.
            with self.subTest(case='deep_nesting'):
                deep_raw = '{"n":' * 3000 + '1' + '}' * 3000
                raw = ('{"revision":"' + snapshot['revision'] + '","book_token":"'
                       + snapshot['book_token'] + '","voices":{"ALICE":{"type":"custom",'
                       '"voice":"Serena","versions":{"v1":' + deep_raw + '}}}}')
                result = client.post('/api/voice_config/save', content=raw,
                                     headers={'Content-Type': 'application/json'})
                self.assertIn(result.status_code, (400, 409, 422), result.text)
                self.assertEqual(before_files, {name: (root / name).read_bytes() for name in before_files},
                                 'deep payload must not be written')
            # Valid finite control still persists with a matching revision.
            result = client.post('/api/voice_config/save',
                                 content=raw_payload({'n': 1.5}),
                                 headers={'Content-Type': 'application/json'})
            self.assertEqual(200, result.status_code, result.text)
            saved = json.loads(path.read_bytes())
            self.assertEqual(1.5, saved['ALICE']['versions']['v1']['n'])
            self.assertEqual(get_voice_config_revision(saved), result.json()['revision'])

    def test_deep_programmatic_map_reaches_storable_validator_before_invalidation(self):
        # A programmatically built deep map bypasses request-parser limits
        # on every runtime and reaches the storage-encoding validator.
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); client, path = self.fixture(root, stack)
            (root / 'chunks.json').write_text('[{"id": 1, "speaker": "ALICE", "text": "Original source.", "status": "done", "audio_path": "take.wav"}]')
            before_files = {name: (root / name).read_bytes() for name in
                            ('voice_config.json', 'annotated_script.json', 'state.json', 'chunks.json')}
            deep = 1
            for _ in range(3000):
                deep = {'n': deep}
            def deep_update(current):
                updated = dict(current)
                entry = dict(updated.get('ALICE') or {})
                entry['versions'] = {'v1': deep}
                updated['ALICE'] = entry
                return updated
            with ensure_book_state(str(root)):
                with self.assertRaisesRegex(ValueError, 'finite JSON values'):
                    voices._apply_book_voice_update(deep_update)
            self.assertEqual(before_files, {name: (root / name).read_bytes() for name in before_files},
                             'deep map must be refused before invalidation or any write')
            # Valid finite control through the same seam persists.
            def valid_update(current):
                updated = dict(current)
                entry = dict(updated.get('ALICE') or {})
                entry['description'] = 'controlled voice'
                updated['ALICE'] = entry
                return updated
            with ensure_book_state(str(root)):
                saved = voices._apply_book_voice_update(valid_update)
            self.assertEqual('controlled voice', json.loads(path.read_bytes())['ALICE']['description'])
            self.assertEqual(get_voice_config_revision(saved), get_voice_config_revision(json.loads(path.read_bytes())))

    def test_storable_validator_preserves_revision_and_bounds_nesting(self):
        from voice_config_store import ensure_voice_config_storable
        # Mixed-type dict keys refuse via sort_keys in the revision digest.
        with self.assertRaisesRegex(ValueError, 'finite JSON values'):
            ensure_voice_config_storable({1: 'a', 'b': 2})
        # Unpaired surrogates refuse via the UTF-8 encode, not just dumps str.
        with self.assertRaisesRegex(ValueError, 'valid UTF-8 text'):
            ensure_voice_config_storable({'ALICE': {'description': '\ud800'}})
        # Nested arrays and dicts beyond the bound refuse iteratively,
        # before any serialization recursion.
        deep_list = 1
        for _ in range(150):
            deep_list = [deep_list]
        with self.assertRaisesRegex(ValueError, 'finite JSON values'):
            ensure_voice_config_storable({'ALICE': {'versions': {'v1': deep_list}}})
        deep_dict = 1
        for _ in range(150):
            deep_dict = {'n': deep_dict}
        with self.assertRaisesRegex(ValueError, 'finite JSON values'):
            ensure_voice_config_storable({'ALICE': {'versions': {'v1': deep_dict}}})
        # Valid control: moderate nesting, finite, sortable, UTF-8 clean.
        moderate = 1
        for _ in range(20):
            moderate = [{'n': moderate}]
        ensure_voice_config_storable({'ALICE': {'versions': {'v1': moderate}, 'seed': 0}})

    def test_a_save_that_adds_only_indents_leaves_a_voice_file_that_the_app_can_read(self):
        """#4663: the file has 0.8 MiB of deep lists. Their indents alone take 70 MiB, and the app reads 64 MiB."""
        notes = [0] * 420_000
        for _ in range(85):
            notes = [notes]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'voice_config.json')
            path.write_text(json.dumps({'ALICE': {'notes': notes}}, separators=(',', ':')))
            store.apply_voice_config_update(str(path), lambda cards: {**cards, 'Bob': {'voice': 'Serena'}})
            self.assertLessEqual(path.stat().st_size, 16 * 1024**2)
            saved = store.read_voice_config(path)
        self.assertEqual(({'voice': 'Serena'}, notes), (saved['Bob'], saved['ALICE']['notes']))

    def test_a_voice_file_near_the_limit_of_a_review_is_saved(self):
        """#4647: a review and a new script read 16 MiB, so a voice file of 15 MiB must still be saved."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'voice_config.json')
            for notes, is_saved in (('n' * 15 * 1024**2, True), ('n' * 16 * 1024**2, False)):
                path.write_text('{}')
                with self.subTest(size=len(notes)):
                    if is_saved:
                        store.apply_voice_config_update(str(path), lambda _, notes=notes: {'ALICE': {'notes': notes}})
                        self.assertEqual({'ALICE': {'notes': notes}}, store.read_voice_config(path))
                    else:
                        with self.assertRaises(store.VoiceConfigTooLargeError):
                            store.apply_voice_config_update(str(path), lambda _, notes=notes: {'ALICE': {'notes': notes}})
                        self.assertEqual('{}', path.read_text())

    @example({'ALICE': [[[[[[1, 2]]]]]], 'Zo\u00eb': '\u304a\u306f\n'}, 60, 0)
    @example({'ALICE': [1]}, 13, 0)
    @example({'ALICE': [1]}, 12, 0)
    @example({'ALICE': [1]}, 12, 12)
    @example({'ALICE': [1]}, 12, 13)
    @given(st.dictionaries(st.text(max_size=4), st.recursive(st.none() | st.integers() | st.text(max_size=6),
                                                             lambda item: st.lists(item, max_size=4), max_leaves=12), max_size=4),
           st.integers(0, 200), st.integers(0, 200))
    def test_a_saved_voice_file_never_outgrows_its_limit(self, cards, limit, old_size):
        """Rule (#4663): what is saved can be read again, and only a file that is too large already may stay so."""
        indented = json.dumps(cards, ensure_ascii=False, indent=2).encode()
        compact = json.dumps(cards, ensure_ascii=False, separators=(',', ':')).encode()
        with tempfile.TemporaryDirectory() as tmp, patch.object(store.os, 'linesep', '\n'), \
                patch.object(store, 'MAX_VOICE_CONFIG_BYTES', limit, create=True):
            path = Path(tmp, 'voice_config.json')
            if old_size:  # 0: the first save of a book
                path.write_bytes(b' ' * old_size)
            expected = (indented if len(indented) <= limit else compact
                        if len(compact) <= limit or old_size > limit else None)
            if expected is None:
                with self.assertRaisesRegex(store.VoiceConfigTooLargeError, 'The voices were not saved'):
                    store.get_voice_config_write_options(cards, path)
            else:
                atomic_json_write(cards, path, newline='\n', **store.get_voice_config_write_options(cards, path))
                self.assertEqual(expected, path.read_bytes())
            # `atomic_json_write_pair` always writes indents, so it may save a file that is too large already with them.
            path.unlink(missing_ok=True)
            if old_size:
                path.write_bytes(b' ' * old_size)
            if len(indented) <= limit or old_size > limit:
                self.assertEqual({}, store.get_voice_config_write_options(cards, path, needs_indents=True))
            else:
                with self.assertRaises(store.VoiceConfigTooLargeError):
                    store.get_voice_config_write_options(cards, path, needs_indents=True)

    def test_a_refusal_names_the_limit_in_mib(self):
        with patch.object(store, '_get_encoded_voices', return_value=None):
            with self.assertRaisesRegex(store.VoiceConfigTooLargeError, 'larger than 16 MiB'):
                store.get_voice_config_write_options({}, 'missing.json')

    def test_the_size_limit_counts_the_line_ends_that_the_system_writes(self):
        cards = {'ALICE': [1, 2]}
        indented = len(json.dumps(cards, indent=2))
        with patch.object(store, 'MAX_VOICE_CONFIG_BYTES', indented):
            for newline, options in (('\n', {}), ('\r\n', {'encoder': store._CompactJSONEncoder})):
                with self.subTest(newline=newline), patch.object(store.os, 'linesep', newline):
                    self.assertEqual(options, store.get_voice_config_write_options(cards, 'missing.json'))
            with patch.object(store.os, 'linesep', '\r\n'), self.assertRaises(store.VoiceConfigTooLargeError):
                store.get_voice_config_write_options(cards, 'missing.json', needs_indents=True)

    def test_a_voice_file_that_is_too_large_already_stays_within_what_the_app_reads(self):
        import project_scope_files
        with tempfile.TemporaryDirectory() as tmp, patch.object(store, 'MAX_VOICE_CONFIG_BYTES', 10), \
                patch.object(project_scope_files, 'MAX_SCOPE_METADATA_BYTES', 40):
            path = Path(tmp, 'voice_config.json')
            path.write_text(json.dumps({'ALICE': 'n' * 20}))
            store.apply_voice_config_update(str(path), lambda _: {'ALICE': 'n' * 15})
            self.assertEqual('{"ALICE":"' + 'n' * 15 + '"}', path.read_text())
            before = path.read_bytes()
            with self.assertRaises(store.VoiceConfigTooLargeError):
                store.apply_voice_config_update(str(path), lambda _: {'ALICE': 'n' * 40}, backup_path=path.with_suffix('.bak'))
            with self.assertRaises(store.VoiceConfigTooLargeError):
                store.get_voice_config_write_options({'ALICE': 'n' * 40}, path, needs_indents=True)
            self.assertEqual([(path.name, before)], [(item.name, item.read_bytes()) for item in Path(tmp).glob('*.*') if item.suffix != '.lock'])

    def test_a_save_that_would_be_too_large_changes_neither_the_voices_nor_the_recordings(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            client, path = self.fixture(Path(tmp), stack)
            rows = path.with_name('chunks.json')
            rows.write_text('[{"id": 1, "speaker": "ALICE", "text": "Original source.", "status": "done", "audio_path": "take.wav"}]')
            snapshot = client.get('/api/voice_config/snapshot').json()
            before = path.read_bytes(), rows.read_bytes()
            with patch.object(store, 'MAX_VOICE_CONFIG_BYTES', 200, create=True):
                refused = client.post('/api/voice_config/save', json=self.payload(snapshot, 'n' * 200))
                self.assertEqual((400, *before), (refused.status_code, path.read_bytes(), rows.read_bytes()), refused.text)
                self.assertIn('The voices were not saved', refused.json()['detail'])
                saved = client.post('/api/voice_config/save', json=self.payload(snapshot, 'n' * 40))
            self.assertEqual(200, saved.status_code, saved.text)
            self.assertEqual('n' * 40, json.loads(path.read_bytes())['ALICE']['description'])

    def test_revision_is_order_independent_and_includes_unknown_fields_and_zero(self):
        first={'ALICE':{'seed':0,'future':{'a':1,'b':2}}};second={'ALICE':{'future':{'b':2,'a':1},'seed':0}}
        self.assertEqual(get_voice_config_revision(first),get_voice_config_revision(second))
        second['ALICE']['future']['a']=3;self.assertNotEqual(get_voice_config_revision(first),get_voice_config_revision(second))
        second['ALICE']['future']['a']=1;second['ALICE']['seed']=1;self.assertNotEqual(get_voice_config_revision(first),get_voice_config_revision(second))
