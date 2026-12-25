"""Native checkpoint replay and malformed-state tests, without inference."""
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import three_pass_generate as tp
from generate_script import LLMGenParams
from tests.test_support import HANG_SECONDS

if os.environ.get('THREE_PASS_CHECKPOINT_SOURCE'):
    spec = importlib.util.spec_from_file_location('tp_checkpoint_saved', os.environ['THREE_PASS_CHECKPOINT_SOURCE'])
    tp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tp)


def delivery_client():
    def create(**kwargs):
        user = kwargs['messages'][-1]['content']
        match = re.search(r'\[\{"n":', user)
        if not match:
            raise AssertionError('Only real delivery requests are expected: ' + user)
        entries = json.JSONDecoder().raw_decode(user[match.start():])[0]
        payload = [{'n':entry['n'], 'head':' '.join(entry['text'].split()[:3]), 'instruct':'Neutral.'} for entry in entries]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)), finish_reason='stop')], usage=None)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


class DiagnosticCheckpointReplayTests(unittest.TestCase):
    def test_native_process_death_after_second_delta_resumes_without_replaying_prefix(self):
        source = 'First paragraph.\n\nSecond paragraph.\n\nThird paragraph.'
        chunks = [r['text'] for r in tp.split_into_chunk_records(source, max_size=18)]
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / 'book.json')
            child = '''
import os,sys
from unittest.mock import patch
import three_pass_generate as tp
from generate_script import LLMGenParams
from generation_checkpoint_deltas import GenerationCheckpointDeltas
from tests.test_three_pass_checkpoint_recovery import delivery_client
original=GenerationCheckpointDeltas.save_checkpoint
def save(self,data,**kwargs):
    original(self,data,**kwargs)
    if data['stage']=='segment' and data['chunks_done']==2:os._exit(93)
def segment(client,model,chunk,params,**kwargs):return [{'type':'NARRATOR','text':chunk}]
with patch.object(GenerationCheckpointDeltas,'save_checkpoint',save),patch.object(tp,'segment_chunk_adaptively',segment):
    tp.run_three_pass(delivery_client(),'fixture',sys.argv[2],LLMGenParams(max_tokens=500,segmentation='llm',structured_output='off'),18,output_path=sys.argv[1])
'''
            stopped = subprocess.run([sys.executable, '-c', child, output, source],
                                     capture_output=True, text=True, timeout=HANG_SECONDS)
            self.assertEqual(stopped.returncode, 93, stopped.stdout + stopped.stderr)
            replayed = []
            def segment(client, model, chunk, params, **kwargs):
                replayed.append(chunk)
                return [{'type': 'NARRATOR', 'text': chunk}]
            with patch.object(tp, 'segment_chunk_adaptively', side_effect=segment),\
                 contextlib.redirect_stdout(io.StringIO()):
                result = tp.run_three_pass(delivery_client(), 'fixture', source,
                    LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off'),
                    18, output_path=output)
            self.assertEqual(replayed, chunks[2:])
            self.assertEqual([entry['text'] for entry in result], chunks)
            checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
            self.assertEqual(checkpoint['annotated'], result)
            self.assertEqual(checkpoint['stage'], 'done')

    def test_failed_middle_chunk_is_retried_and_tail_is_reassembled_without_duplicates(self):
        source = 'First paragraph.\n\nSecond paragraph.\n\nThird paragraph.'
        chunks = [r['text'] for r in tp.split_into_chunk_records(source, max_size=18)]
        self.assertEqual(3, len(chunks))
        for legacy in (False, True):
            with self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as output:
                path = str(Path(tmp) / 'book.json')
                params = LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off')
                first_calls, replay_calls = [], []
                def initial(client, model, chunk, params, **kwargs):
                    first_calls.append(chunk)
                    if chunk == chunks[1]:
                        kwargs['failure_sink'].append({'low_source_token_recall'})
                        return []
                    return [{'type':'NARRATOR', 'text':chunk}]
                with patch.object(tp, 'segment_chunk_adaptively', side_effect=initial):
                    partial = tp.run_three_pass(delivery_client(), 'fixture', source, params, 18,
                                               output_path=path, collect_all_failures=True)
                checkpoint_path = Path(tp.three_pass_checkpoint_path(path))
                checkpoint = json.loads(checkpoint_path.read_text())
                self.assertEqual(chunks, first_calls)
                self.assertEqual([chunks[0],chunks[2]], [entry['text'] for entry in partial])
                self.assertEqual(3, checkpoint['chunks_done'])
                if legacy:
                    checkpoint.pop('diagnostic_segment_resume', None)
                    checkpoint_path.write_text(json.dumps(checkpoint))
                def repaired(client, model, chunk, params, **kwargs):
                    replay_calls.append(chunk)
                    return [{'type':'NARRATOR', 'text':chunk}]
                with patch.object(tp, 'segment_chunk_adaptively', side_effect=repaired):
                    result = tp.run_three_pass(delivery_client(), 'fixture', source, params, 18,
                                              output_path=path, collect_all_failures=True)
                final_checkpoint = json.loads(checkpoint_path.read_text())
                manifest = json.loads(Path(tp.three_pass_manifest_path(path)).read_text())
                self.assertEqual(chunks if legacy else chunks[1:], replay_calls)
                self.assertEqual(chunks, [entry['text'] for entry in result])
                self.assertEqual(result, final_checkpoint['annotated'])
                self.assertEqual([], final_checkpoint['diagnostic_failures'])
                self.assertEqual('complete', manifest['status'])
                self.assertEqual(3, manifest['progress']['chunks_completed'])
                self.assertIn('retrying segmentation from chunk 1' if legacy else 'retaining 1 accepted source chunks', output.getvalue())


class CheckpointShapeTests(unittest.TestCase):
    def test_completed_receipt_replay_guard_preserves_legacy_and_rejects_corrupt_receipts(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'book.json'
            output.write_bytes(b'original')
            manifest = Path(tp.three_pass_manifest_path(str(output)))
            tp._refuse_checkpoint_replay_over_edited_publication(str(output))
            manifest.write_text(json.dumps({'status': 'complete', 'publication': {
                'script_sha256': hashlib.sha256(b'original').hexdigest()}}), encoding='utf-8')
            tp._refuse_checkpoint_replay_over_edited_publication(str(output))
            output.write_bytes(b'edited')
            with self.assertRaisesRegex(RuntimeError, 'changed after this checkpoint'):
                tp._refuse_checkpoint_replay_over_edited_publication(str(output))
            for raw in ('{"status":"complete","publication":{"script_sha256":"bad"}}',
                        '{"status":"complete","status":"complete"}'):
                manifest.write_text(raw, encoding='utf-8')
                with self.assertRaisesRegex(RuntimeError, 'invalid'):
                    tp._refuse_checkpoint_replay_over_edited_publication(str(output))
                self.assertEqual(raw, manifest.read_text(encoding='utf-8'))
            self.assertEqual(b'edited', output.read_bytes())
            with patch('project_scope_files.capture_scope_file', side_effect=ValueError('metadata too large')):
                with self.assertRaisesRegex(RuntimeError, 'could not be inspected'):
                    tp._refuse_checkpoint_replay_over_edited_publication(str(output))
            valid = json.dumps({'status': 'complete', 'publication': {
                'script_sha256': hashlib.sha256(b'original').hexdigest()}}).encode('utf-8')
            with patch('project_scope_files.capture_scope_file', side_effect=[({}, valid), ValueError('script unavailable')]):
                with self.assertRaisesRegex(RuntimeError, 'Published script could not be inspected'):
                    tp._refuse_checkpoint_replay_over_edited_publication(str(output))
            manifest.write_text(json.dumps({'status': 'failed', 'publication': {
                'script_sha256': hashlib.sha256(b'original').hexdigest()}}), encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, 'receipt is inconsistent'):
                tp._refuse_checkpoint_replay_over_edited_publication(str(output))
            self.assertEqual(b'edited', output.read_bytes())

    def test_emitted_attribute_incomplete_stage_can_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / 'book.json')
            state = self.valid_state({'settings': 'wanted'})
            state.update(stage='attribute_incomplete', named=[None], annotated=[],
                         diagnostic_failures=[{'pass': 'attribute'}])
            Path(tp.three_pass_checkpoint_path(output)).write_text(json.dumps(state))
            self.assertEqual(tp._load_three_pass_checkpoint(output, state['fingerprint']), state)

    def valid_state(self, fingerprint):
        return {'fingerprint':fingerprint, 'stage':'done', 'chunks_done':1,
                'segmented':[{'type':'NARRATOR', 'text':'Target.'}],
                'named':[{'speaker':'NARRATOR', 'text':'Target.'}],
                'annotated':[{'speaker':'NARRATOR', 'text':'Target.', 'instruct':'Neutral.'}],
                'resolutions':['clean'], 'elapsed_s':{'segment':1.5}, 'diagnostic_failures':[]}

    def test_matching_invalid_state_is_rejected_without_dispatch_or_overwrite(self):
        params = LLMGenParams(max_tokens=500)
        fingerprint = tp.three_pass_fingerprint('Target.', 'fixture', 3000, params)
        mutations = [
            ('stage', []), ('stage', 'unknown'), ('chunks_done', '1'), ('chunks_done', -1), ('chunks_done', True), ('chunks_done', 2),
            ('segmented', -1), ('segmented', [{'type':[], 'text':'Target.'}]), ('segmented', [{'type':'NARRATOR','text':3}]),
            ('named', [{},{}]), ('named', [{'speaker':'NARRATOR', 'text':'Wrong.'}]),
            ('annotated', [{},{}]), ('annotated', [{'speaker':'NARRATOR','text':'Target.'}]),
            ('resolutions', {}), ('resolutions', ['clean'] * 3), ('resolutions', [3]),
            ('elapsed_s', {'segment':-1}), ('elapsed_s', {'segment':float('nan')}), ('elapsed_s', {'segment':'1'}),
            ('diagnostic_failures', None), ('diagnostic_failures', [{}]), ('diagnostic_failures',[{'pass':'segment','chunk':2}]),
            ('model_binding', []), ('failed', []), ('diagnostic_segment_resume', {'chunks_done':2,'segmented_entries':1}),
            ('diagnostic_segment_resume', {'chunks_done':0,'segmented_entries':1}),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / 'book.json')
            path = Path(tp.three_pass_checkpoint_path(output))
            for key, value in mutations:
                with self.subTest(key=key, value=value):
                    state = self.valid_state(fingerprint); state[key] = value
                    raw = json.dumps(state); path.write_text(raw)
                    with patch.object(tp, 'segment_chunk_adaptively') as segment, patch.object(tp, 'attribute_batch_voted') as attribute, patch.object(tp, 'instruct_batch') as instruct:
                        with self.assertRaisesRegex(RuntimeError, 'Invalid three-pass checkpoint'):
                            tp.run_three_pass(None, 'fixture', 'Target.', params, 3000, output_path=output)
                        segment.assert_not_called(); attribute.assert_not_called(); instruct.assert_not_called()
                    self.assertEqual(raw, path.read_text())
                    # The loader's shared file lock leaves its sibling .lock
                    # descriptor by design; no other artifact may appear and
                    # the rejected checkpoint stays byte-for-byte intact.
                    self.assertEqual([path], [entry for entry in Path(tmp).iterdir()
                                              if entry.name != path.name + '.lock'])

    def test_loader_rejects_matching_schema_errors_before_returning_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / 'book.json'); path = Path(tp.three_pass_checkpoint_path(output))
            for key, value in (('chunks_done','1'), ('segmented',-1), ('named',[{},{}])):
                with self.subTest(key=key):
                    state = self.valid_state({'settings':'wanted'}); state[key] = value
                    raw = json.dumps(state); path.write_text(raw)
                    with self.assertRaisesRegex(RuntimeError, 'Invalid three-pass checkpoint'):
                        tp._load_three_pass_checkpoint(output, state['fingerprint'])
                    self.assertEqual(raw, path.read_text())

    def test_unreadable_payload_fails_clearly_and_foreign_fingerprint_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / 'book.json'); path = Path(tp.three_pass_checkpoint_path(output))
            for raw in ('{bad', '[]', 'null'):
                path.write_text(raw)
                with self.assertRaisesRegex(RuntimeError, rf'^Invalid three-pass checkpoint {re.escape(path.name)}: .+') as caught:
                    tp._load_three_pass_checkpoint(output, {'settings':'wanted'})
                self.assertNotIn(str(path.parent), str(caught.exception))
                self.assertEqual(raw, path.read_text())
            path.write_text(json.dumps({'fingerprint':{'source_sha256':'f' * 64}, 'segmented':-1}))
            self.assertIsNone(tp._load_three_pass_checkpoint(output, {'settings':'wanted'}))
            # A fingerprint that names no book is damage, not another book's.
            raw = json.dumps({'fingerprint':{'settings':'different'}, 'segmented':-1}); path.write_text(raw)
            with self.assertRaisesRegex(RuntimeError, 'has an invalid fingerprint'):
                tp._load_three_pass_checkpoint(output, {'settings':'wanted'})
            self.assertEqual(raw, path.read_text())

    def test_valid_legacy_and_pending_entry_shapes_still_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / 'book.json'); path = Path(tp.three_pass_checkpoint_path(output))
            state = self.valid_state({'settings':'wanted'})
            for key in ('resolutions','elapsed_s','diagnostic_failures'):
                state.pop(key)
            state['stage'] = 'attribute'; state['named'] = [None]; state['annotated'] = []
            expected = copy.deepcopy(state); path.write_text(json.dumps(state))
            self.assertEqual(expected, tp._load_three_pass_checkpoint(output, state['fingerprint']))
            self.assertEqual(expected, state)


class UncheckedAttributionResumeTests(unittest.TestCase):
    def test_rejected_rows_and_dependent_instructions_are_redone_on_resume(self):
        """A quality-rejected kept attribution is pending, not accepted: resume
        must redo only it (and the instruction written for its old speaker) and
        then publish a complete script with no unchecked entries."""
        source = 'A quiet morning. Then a voice spoke.'
        params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off')
        segmented = [{'type': 'NARRATOR', 'text': 'A quiet morning.'},
                     {'type': 'SPOKEN', 'text': 'Then a voice spoke.'}]
        accepted_named = {'speaker': 'NARRATOR', 'text': 'A quiet morning.'}
        accepted_instruct = {**accepted_named, 'instruct': 'Neutral, even narration.'}
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / 'book.json')
            fingerprint = tp.three_pass_fingerprint(source, 'fixture', 6000, params)
            state = {'fingerprint': fingerprint, 'stage': 'attribute_incomplete',
                     'chunks_done': 1, 'segmented': segmented,
                     'named': [accepted_named,
                               {'speaker': 'UNKNOWN', 'text': 'Then a voice spoke.',
                                'attribution_unchecked': ['unattested_speaker']}],
                     'annotated': [accepted_instruct,
                                   {'speaker': 'UNKNOWN', 'text': 'Then a voice spoke.',
                                    'instruct': 'Old dependent instruction.'}],
                     'resolutions': ['clean'], 'elapsed_s': {}, 'diagnostic_failures': []}
            Path(tp.three_pass_checkpoint_path(output)).write_text(json.dumps(state))
            attribute_calls, instruct_calls = [], []

            def fake_attribute(_client, _model, batch, _params, **_kwargs):
                attribute_calls.append([entry['text'] for entry in batch])
                named_rows = [{'speaker': 'ALICE', 'text': entry['text']} for entry in batch]
                return named_rows, [1.0] * len(named_rows)

            def fake_instruct(_client, _model, batch, _params, **_kwargs):
                instruct_calls.append([entry['text'] for entry in batch])
                return [{**entry, 'instruct': 'Fresh instruction.'} for entry in batch]

            with patch.object(tp, 'attribute_batch_voted', side_effect=fake_attribute), \
                 patch.object(tp, 'instruct_batch', side_effect=fake_instruct), \
                 contextlib.redirect_stdout(io.StringIO()):
                result = tp.run_three_pass(None, 'fixture', source, params, 6000,
                                           output_path=output)
            self.assertEqual([['A quiet morning.', 'Then a voice spoke.']], attribute_calls)
            self.assertEqual([['Then a voice spoke.']], instruct_calls)
            self.assertEqual(accepted_named, {k: result[0][k] for k in ('speaker', 'text')})
            self.assertEqual('Neutral, even narration.', result[0]['instruct'])
            self.assertEqual('ALICE', result[1]['speaker'])
            self.assertEqual('Fresh instruction.', result[1]['instruct'])
            manifest = json.loads(Path(tp.three_pass_manifest_path(output)).read_text())
            self.assertEqual('complete', manifest['status'])
            self.assertEqual(0, tp.get_three_pass_unchecked_count(manifest))


class CheckpointScopeBindingTests(unittest.TestCase):
    SOURCE = 'Alpha spoke first. Beta answered later.'
    TEXTS = ['Alpha spoke first.', 'Beta answered later.']

    def _params(self):
        return LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off')

    def _state(self, fingerprint, scope_evidence, *, named=None, annotated=None):
        segmented = [{'type': 'SPOKEN', 'text': text} for text in self.TEXTS]
        named = named if named is not None else [
            {'speaker': name, 'text': text}
            for name, text in zip(('ALPHA', 'BETA'), self.TEXTS)]
        annotated = annotated if annotated is not None else [
            {**entry, 'instruct': 'Original instruction.'} for entry in named]
        state = {'fingerprint': fingerprint, 'stage': 'done', 'chunks_done': 1,
                 'segmented': segmented, 'named': named, 'annotated': annotated,
                 'resolutions': ['clean'], 'elapsed_s': {}, 'diagnostic_failures': []}
        if scope_evidence is not None:
            state['pass2_keep_scope'] = scope_evidence
        return state

    def _write(self, path, state, storage):
        if storage == 'delta':
            from generation_checkpoint_deltas import GenerationCheckpointDeltas
            GenerationCheckpointDeltas(path).save_checkpoint(state, compact=False)
        else:
            Path(path).write_text(json.dumps(state))

    def _resume(self, output, keep_scope, attribute_calls, instruct_calls):
        def fake_attribute(_client, _model, batch, _params, **_kwargs):
            attribute_calls.append([entry['text'] for entry in batch])
            rows = [{'speaker': 'FRESH', 'text': entry['text']} for entry in batch]
            return rows, [1.0] * len(rows)

        def fake_instruct(_client, _model, batch, _params, **_kwargs):
            instruct_calls.append([entry['text'] for entry in batch])
            return [{**entry, 'instruct': 'Repeated instruction.'} for entry in batch]

        with patch.object(tp, 'attribute_batch_voted', side_effect=fake_attribute), \
             patch.object(tp, 'instruct_batch', side_effect=fake_instruct), \
             contextlib.redirect_stdout(io.StringIO()):
            return tp.run_three_pass(None, 'fixture', self.SOURCE, self._params(), 6000,
                                     output_path=output, keep_scope=keep_scope)

    def test_legacy_checkpoints_reuse_only_with_matching_bound_scope_evidence(self):
        params = self._params()
        legacy = tp.three_pass_fingerprint(self.SOURCE, 'fixture', 6000, params, keep_scope=None)
        for storage in ('snapshot', 'delta'):
            for evidence, expected_calls in (('line', 0), ('batch', 1), (None, 1)):
                with self.subTest(storage=storage, evidence=evidence), tempfile.TemporaryDirectory() as tmp:
                    output = str(Path(tmp) / 'book.json')
                    state = self._state(legacy, evidence)
                    self._write(tp.three_pass_checkpoint_path(output), state, storage)
                    attribute_calls, instruct_calls = [], []
                    result = self._resume(output, 'line', attribute_calls, instruct_calls)
                    self.assertEqual(expected_calls, len(attribute_calls))
                    self.assertEqual(expected_calls, len(instruct_calls))
                    if expected_calls == 0:
                        self.assertEqual(state['annotated'], result)
                    else:
                        self.assertEqual(self.TEXTS, [entry['text'] for entry in result])
                        self.assertTrue(all(entry['instruct'] == 'Repeated instruction.'
                                            for entry in result))

    def test_new_cross_scope_checkpoint_is_refused_without_damage(self):
        params = self._params()
        line_fp = tp.three_pass_fingerprint(self.SOURCE, 'fixture', 6000, params, keep_scope='line')
        for storage in ('snapshot', 'delta'):
            with self.subTest(storage=storage), tempfile.TemporaryDirectory() as tmp:
                output = str(Path(tmp) / 'book.json')
                path = tp.three_pass_checkpoint_path(output)
                state = self._state(line_fp, 'line')
                self._write(path, state, storage)
                before = Path(path).read_bytes()
                attribute_calls, instruct_calls = [], []
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError, 'different pass-2 keep scope'):
                        self._resume(output, 'batch', attribute_calls, instruct_calls)
                self.assertEqual([], attribute_calls)
                self.assertEqual(before, Path(path).read_bytes())
