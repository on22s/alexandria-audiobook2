"""Native checkpoint replay and malformed-state tests, without inference."""
import contextlib
import copy
import importlib.util
import io
import itertools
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
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY

if os.environ.get('THREE_PASS_CHECKPOINT_SOURCE'):
    spec = importlib.util.spec_from_file_location('tp_checkpoint_saved', os.environ['THREE_PASS_CHECKPOINT_SOURCE'])
    tp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tp)
_TP_FAMILY = (tp,) if os.environ.get('THREE_PASS_CHECKPOINT_SOURCE') else THREE_PASS_FAMILY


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
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY
from tests.test_three_pass_checkpoint_recovery import delivery_client
original=GenerationCheckpointDeltas.save_checkpoint
def save(self,data,**kwargs):
    original(self,data,**kwargs)
    if data['stage']=='segment' and data['chunks_done']==2:os._exit(93)
def segment(client,model,chunk,params,**kwargs):return [{'type':'NARRATOR','text':chunk}]
with patch.object(GenerationCheckpointDeltas,'save_checkpoint',save),patch_family(THREE_PASS_FAMILY,'segment_chunk_adaptively',segment):
    tp.run_three_pass(delivery_client(),'fixture',sys.argv[2],LLMGenParams(max_tokens=500,segmentation='llm',structured_output='off'),18,output_path=sys.argv[1])
'''
            stopped = subprocess.run([sys.executable, '-c', child, output, source],
                                     capture_output=True, text=True, timeout=HANG_SECONDS)
            self.assertEqual(stopped.returncode, 93, stopped.stdout + stopped.stderr)
            replayed = []
            def segment(client, model, chunk, params, **kwargs):
                replayed.append(chunk)
                return [{'type': 'NARRATOR', 'text': chunk}]
            with patch_family(_TP_FAMILY, 'segment_chunk_adaptively', side_effect=segment),\
                 contextlib.redirect_stdout(io.StringIO()):
                result = tp.run_three_pass(delivery_client(), 'fixture', source,
                    LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off'),
                    18, output_path=output)
            self.assertEqual(replayed, chunks[2:])
            self.assertEqual([entry['text'] for entry in result], chunks)
            checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
            self.assertEqual(checkpoint['annotated'], result)
            self.assertEqual(checkpoint['stage'], 'done')

    def test_native_restart_checks_saved_tagged_single_speech_at_a_clean_cut(self):
        first = "‘Stop now!’ Inez said. Then she waited."
        second = "Across the harbor a barge came slowly through the morning fog."
        source = first + "\n\n" + second
        split = [{'type': 'SPOKEN', 'text': 'Stop now!'},
                 {'type': 'NARRATOR', 'text': 'Inez said. Then she waited.'}]
        params = LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off')

        class Interrupted(BaseException):
            pass

        def check_restart(counted):
            with tempfile.TemporaryDirectory() as tmp:
                output = str(Path(tmp) / 'book.json')
                path = Path(tp.three_pass_checkpoint_path(output))
                dispatched = []

                def segment(client, model, chunk, call_params, **kwargs):
                    dispatched.append(chunk)
                    if chunk == first:
                        return split
                    raise Interrupted()

                def run():
                    tp.run_three_pass(delivery_client(), 'fixture', source, params, 66, output_path=output)

                with patch_family(_TP_FAMILY, 'segment_chunk_adaptively', side_effect=segment), \
                     contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(Interrupted):
                        run()
                    self.assertEqual([first, second], dispatched)
                    saved = tp.load_generation_delta_checkpoint(path)
                    self.assertEqual(split, saved['segmented'])
                    if counted:
                        self.assertEqual([2], saved['segment_chunk_counts'])
                    else:
                        saved.pop('segment_chunk_counts')
                    tp.atomic_json_write(saved, path, allow_nonatomic_fallback=False)
                    dispatched.clear()
                    with self.assertRaises(Interrupted):
                        run()
                    self.assertEqual([second], dispatched)
                    saved['segmented'] = [{'type': 'NARRATOR', 'text': first}]
                    if counted:
                        saved['segment_chunk_counts'] = [1]
                    tp.atomic_json_write(saved, path, allow_nonatomic_fallback=False)
                    before = path.read_bytes()
                    dispatched.clear()
                    with self.assertRaisesRegex(RuntimeError, 'interrupted source prefix'):
                        run()
                    self.assertEqual([], dispatched)
                    self.assertEqual(before, path.read_bytes())

        for counted in (True, False):
            with self.subTest(counted=counted):
                check_restart(counted)

    def test_native_restart_keeps_a_compact_reply_that_the_worker_accepted(self):
        # Before #4419 the compact gate had no single-quote reading with System lines allowed.
        first = "‘Keep going,’ Inez said. Then she waited by the gate."
        second = "Across the harbor a barge came slowly through the morning fog."

        class Interrupted(BaseException):
            pass

        dispatched = []

        def create(**kwargs):
            user = kwargs['messages'][-1]['content']
            units = re.findall(r'^N(\d+): (.*)$', user, re.M)
            self.assertTrue(units, user)
            dispatched.append(units[0][1])
            if units[0][1] == second:
                raise Interrupted()
            rows = [{'n': int(number), 'type': 'NARRATOR'} for number, _ in units]
            return SimpleNamespace(usage=None, choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(rows)), finish_reason='stop')])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        params = LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off',
                              pass1_format='compact', model_system=True)
        records = [dict(text=text, continues_paragraph_to_next=False) for text in (first, second)]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = str(Path(tmp) / 'book.json')

            def run():
                tp.run_three_pass(client, 'fixture', first + '\n\n' + second, params, 80, output_path=output)

            # Recreate the old reading only when writing the checkpoint.
            analyze = tp.iter_chunk_quote_analyses
            with patch_family(_TP_FAMILY, 'iter_chunk_quote_analyses',
                              side_effect=lambda *a, **kw: analyze(*a, earlier_reading=True, **kw)), \
                    self.assertRaises(Interrupted):
                run()
            saved = tp.load_generation_delta_checkpoint(Path(tp.three_pass_checkpoint_path(output)))
            self.assertEqual(['compact'], saved['resolutions'])
            self.assertEqual([{'type': 'NARRATOR', 'text': first}], saved['segmented'])
            dispatched.clear()
            with self.assertRaises(Interrupted):
                run()
            self.assertEqual([second], dispatched)
        # The label cannot ask for this reading in a run with full-text replies.
        self.assertIsNone(tp.get_interrupted_checkpoint_cut(records, saved, vars(params)))
        ordinary = dict(vars(params), pass1_format='ordinary')
        for checkpoint, controls in ((saved, ordinary), (dict(saved, resolutions=['clean']), vars(params))):
            with self.assertRaisesRegex(ValueError, 'interrupted source prefix'):
                tp.get_interrupted_checkpoint_cut(records, checkpoint, controls)

    def test_live_compact_falls_back_to_a_split_that_resumes_with_system_allowed(self):
        second = "Across the harbor a barge came slowly through the morning fog."
        params = LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off',
                              pass1_format='compact', model_system=True)

        class Interrupted(BaseException):
            pass

        def check(first, labels, split, expected_saved=None):
            requests = []

            def create(**kwargs):
                prompt = kwargs['messages'][-1]['content']
                if second in prompt:
                    requests.append('next')
                    raise Interrupted()
                compact = 'N1: ' in prompt
                requests.append('compact' if compact else 'full')
                rows = [dict(n=i, type=label) for i, label in enumerate(labels, 1)] if compact else split
                return SimpleNamespace(usage=None, choices=[SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(rows)), finish_reason='stop')])

            client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                output = str(Path(tmp) / 'book.json')
                for expected in (['compact', 'full', 'next'], ['next']):
                    requests.clear()
                    with self.assertRaises(Interrupted):
                        tp.run_three_pass(client, 'fixture', first + '\n\n' + second, params, 80, output_path=output)
                    self.assertEqual(expected, requests)
                    saved = tp.load_generation_delta_checkpoint(Path(tp.three_pass_checkpoint_path(output)))
                    self.assertEqual(['clean'], saved['resolutions'])
                    self.assertEqual(split if expected_saved is None else expected_saved, saved['segmented'])

        check("‘Keep going,’ Inez said.", ['NARRATOR'],
              [dict(type='SPOKEN', text='Keep going,'), dict(type='NARRATOR', text='Inez said.')])
        # The old compact reading cannot resume this mixed split even when the labels are right.
        for label in ('NARRATOR', 'SPOKEN'):
            with self.subTest(label=label):
                check("‘Stop!’ Inez said. “Ready?” Ada asked.", [label, 'NARRATOR', 'SPOKEN', 'NARRATOR'],
                      [dict(type='SPOKEN', text='Stop!'), dict(type='NARRATOR', text='Inez said.'),
                       dict(type='SPOKEN', text='Ready?'), dict(type='NARRATOR', text='Ada asked.')])
        check("[Notice: ‘Active.]\n‘Keep going,’ Inez said.", ['SYSTEM', 'NARRATOR'],
              [dict(type='SYSTEM', text='[Notice: ‘Active.]'),
               dict(type='SPOKEN', text='Keep going,'), dict(type='NARRATOR', text='Inez said.')],
              [dict(type='NARRATOR', text='[Notice: ‘Active.]', bracket_role='system'),
               dict(type='SPOKEN', text='Keep going,'), dict(type='NARRATOR', text='Inez said.')])

    def test_native_tag_check_keeps_a_saved_near_miss_in_another_chunk(self):
        from chunk_quality import is_segment_near_miss
        from tests.test_issue_3250_3098_step1_recovery import PARA_A, _near_miss_missing_run

        first = _near_miss_missing_run(PARA_A)
        dialogue = "‘Stop now!’ Inez said. Then she waited."
        good = [{'type': 'SPOKEN', 'text': 'Stop now!'},
                {'type': 'NARRATOR', 'text': 'Inez said. Then she waited.'}]
        params = LLMGenParams(segmentation='llm')
        self.assertTrue(is_segment_near_miss(tp.validate_segment_for_params(PARA_A, first, params)))
        records = [dict(text=text, continues_paragraph_to_next=False)
                   for text in (PARA_A, dialogue, 'A quiet morning on the river.')]
        for counted, label in itertools.product(
                (False, True), ('near_miss', 'recombination_near_miss', 'context_rescue_near_miss')):
            with self.subTest(counted=counted, label=label):
                saved = dict(stage='segment', chunks_done=2, segmented=first + good,
                             resolutions=[label, 'clean'])
                if counted:
                    saved['segment_chunk_counts'] = [1, 2]
                self.assertIsNone(tp.get_interrupted_checkpoint_cut(records, saved, vars(params)))
                saved['segmented'] = first + [{'type': 'NARRATOR', 'text': dialogue}]
                saved['resolutions'] = [label, label]
                if counted:
                    saved['segment_chunk_counts'] = [1, 1]
                with self.assertRaisesRegex(ValueError, 'interrupted source prefix'):
                    tp.get_interrupted_checkpoint_cut(records, saved, vars(params))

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
                with patch_family(_TP_FAMILY, 'segment_chunk_adaptively', side_effect=initial):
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
                with patch_family(_TP_FAMILY, 'segment_chunk_adaptively', side_effect=repaired):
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
                    with patch_family(_TP_FAMILY, 'segment_chunk_adaptively') as segment, patch.object(tp, 'attribute_batch_voted') as attribute, patch_family(_TP_FAMILY, 'instruct_batch') as instruct:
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
                 patch_family(_TP_FAMILY, 'instruct_batch', side_effect=fake_instruct), \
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
             patch_family(_TP_FAMILY, 'instruct_batch', side_effect=fake_instruct), \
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


class DiagnosticSegmentResumeValidationTests(unittest.TestCase):
    """Issue #3916: damaged diagnostic resume points and chunk-count mismatches refuse loudly."""

    @staticmethod
    def _row(text):
        return {'type': 'NARRATOR', 'text': text}

    def _checkpoint_3916(self, resume_entries, *, chunk_counts=(1, 1, 0, 1),
                         resolutions=None, stage='segment_incomplete'):
        cp = {
            'stage': stage,
            'chunks_done': 4,
            'segmented': [self._row('First.'), self._row('Second.'), self._row('Fourth.')],
            'named': [],
            'annotated': [],
            'diagnostic_failures': [{'pass': 'segment', 'chunk': 3}],
            'diagnostic_segment_resume': {'chunks_done': 2, 'segmented_entries': resume_entries},
        }
        if chunk_counts is not None:
            cp['segment_chunk_counts'] = list(chunk_counts)
        if resolutions is not None:
            cp['resolutions'] = list(resolutions)
        return cp

    def test_issue_3916_repro_accepts_only_matching_resume_entry_count(self):
        tp.validate_three_pass_checkpoint(self._checkpoint_3916(2), 4)
        tp.validate_three_pass_checkpoint(self._checkpoint_3916(2))
        for bad_entries in (0, 1, 3):
            with self.subTest(segmented_entries=bad_entries):
                with self.assertRaisesRegex(ValueError, 'diagnostic_segment_resume segmented_entries'):
                    tp.validate_three_pass_checkpoint(self._checkpoint_3916(bad_entries), 4)
        for bad_payload in (None, [], 'bad', 7):
            with self.subTest(payload=bad_payload):
                with self.assertRaisesRegex(ValueError, 'invalid checkpoint'):
                    tp.validate_three_pass_checkpoint(bad_payload)

    def test_issue_3916_end_to_end_wrong_resume_point_refuses_without_doubling_or_dropping(self):
        source = 'First.\n\nSecond.\n\nThird.\n\nFourth.'
        chunks = [r['text'] for r in tp.split_into_chunk_records(source, max_size=8)]
        self.assertEqual(['First.', 'Second.', 'Third.', 'Fourth.'], chunks)
        params = LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off')

        for resume_entries in (2, 3, 1, 0):
            with self.subTest(segmented_entries=resume_entries), tempfile.TemporaryDirectory() as tmp:
                output = str(Path(tmp) / 'book.json')

                def first_run(client, model, chunk, call_params, **kwargs):
                    if chunk == 'Third.':
                        kwargs['failure_sink'].append({'low_source_token_recall'})
                        return []
                    return [{'type': 'NARRATOR', 'text': chunk}]

                with contextlib.redirect_stdout(io.StringIO()), \
                     patch_family(_TP_FAMILY, 'segment_chunk_adaptively', side_effect=first_run):
                    tp.run_three_pass(delivery_client(), 'fixture', source, params, 8,
                                      output_path=output, collect_all_failures=True)
                cp_path = Path(tp.three_pass_checkpoint_path(output))
                manifest_path = Path(tp.three_pass_manifest_path(output))
                saved = json.loads(cp_path.read_text(encoding='utf-8'))
                self.assertEqual([1, 1, 0, 1], saved['segment_chunk_counts'])
                self.assertEqual({'chunks_done': 2, 'segmented_entries': 2}, saved['diagnostic_segment_resume'])
                saved['diagnostic_segment_resume']['segmented_entries'] = resume_entries
                raw = json.dumps(saved)
                cp_path.write_text(raw, encoding='utf-8')
                manifest_before = manifest_path.read_text(encoding='utf-8')

                if resume_entries == 2:
                    replayed = []

                    def repair(client, model, chunk, call_params, _replayed=replayed, **kwargs):
                        _replayed.append(chunk)
                        return [{'type': 'NARRATOR', 'text': chunk}]

                    with contextlib.redirect_stdout(io.StringIO()), \
                         patch_family(_TP_FAMILY, 'segment_chunk_adaptively', side_effect=repair):
                        result = tp.run_three_pass(delivery_client(), 'fixture', source, params, 8,
                                                   output_path=output, collect_all_failures=True)
                    self.assertEqual(['Third.', 'Fourth.'], replayed)
                    self.assertEqual(chunks, [entry['text'] for entry in result])
                    final_cp = json.loads(cp_path.read_text(encoding='utf-8'))
                    self.assertEqual([1, 1, 1, 1], final_cp['segment_chunk_counts'])
                    self.assertEqual('complete', json.loads(manifest_path.read_text(encoding='utf-8'))['status'])
                else:
                    with patch_family(_TP_FAMILY, 'segment_chunk_adaptively') as segment, \
                         patch.object(tp, 'attribute_batch_voted') as attribute, \
                         patch_family(_TP_FAMILY, 'instruct_batch') as instruct:
                        with self.assertRaisesRegex(RuntimeError, 'Invalid three-pass checkpoint'):
                            tp.run_three_pass(delivery_client(), 'fixture', source, params, 8,
                                              output_path=output, collect_all_failures=True)
                        segment.assert_not_called()
                        attribute.assert_not_called()
                        instruct.assert_not_called()
                    self.assertEqual(raw, cp_path.read_text(encoding='utf-8'))
                    self.assertEqual(manifest_before, manifest_path.read_text(encoding='utf-8'))

    def test_multi_row_chunks_exact_prefix_sum_refuses_off_by_one_resume_entries(self):
        source = 'One a. One b.\n\nTwo a. Two b. Two c.\n\nThree a.\n\nFour a. Four b.'
        chunks = [r['text'] for r in tp.split_into_chunk_records(source, max_size=22)]
        self.assertEqual(4, len(chunks))
        params = LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off')

        def split_sentences(chunk):
            return [{'type': 'NARRATOR', 'text': part.strip()}
                    for part in re.split(r'(?<=\.)\s+', chunk) if part.strip()]

        for resume_entries in (5, 4, 6):
            with self.subTest(segmented_entries=resume_entries), tempfile.TemporaryDirectory() as tmp:
                output = str(Path(tmp) / 'book.json')

                def first_run(client, model, chunk, call_params, **kwargs):
                    if chunk == chunks[2]:
                        kwargs['failure_sink'].append({'low_source_token_recall'})
                        return []
                    return split_sentences(chunk)

                with contextlib.redirect_stdout(io.StringIO()), \
                     patch_family(_TP_FAMILY, 'segment_chunk_adaptively', side_effect=first_run):
                    tp.run_three_pass(delivery_client(), 'fixture', source, params, 22,
                                      output_path=output, collect_all_failures=True)
                cp_path = Path(tp.three_pass_checkpoint_path(output))
                saved = json.loads(cp_path.read_text(encoding='utf-8'))
                self.assertEqual([2, 3, 0, 2], saved['segment_chunk_counts'])
                self.assertEqual({'chunks_done': 2, 'segmented_entries': 5}, saved['diagnostic_segment_resume'])
                saved['diagnostic_segment_resume']['segmented_entries'] = resume_entries
                raw = json.dumps(saved)
                cp_path.write_text(raw, encoding='utf-8')
                if resume_entries == 5:
                    with contextlib.redirect_stdout(io.StringIO()), \
                         patch_family(_TP_FAMILY, 'segment_chunk_adaptively',
                                      side_effect=lambda c, m, ch, p, **kw: split_sentences(ch)):
                        resumed = tp.run_three_pass(delivery_client(), 'fixture', source, params, 22,
                                                    output_path=output, collect_all_failures=True)
                    expected = [row['text'] for chunk in chunks for row in split_sentences(chunk)]
                    self.assertEqual(expected, [row['text'] for row in resumed])
                    self.assertEqual([2, 3, 1, 2], json.loads(cp_path.read_text(encoding='utf-8'))['segment_chunk_counts'])
                else:
                    with patch_family(_TP_FAMILY, 'segment_chunk_adaptively') as segment:
                        with self.assertRaisesRegex(RuntimeError, 'Invalid three-pass checkpoint'):
                            tp.run_three_pass(delivery_client(), 'fixture', source, params, 22,
                                              output_path=output, collect_all_failures=True)
                        segment.assert_not_called()
                    self.assertEqual(raw, cp_path.read_text(encoding='utf-8'))

    def test_zero_prefix_and_all_chunks_failed_invariants(self):
        # First chunk failed, second succeeded.
        for include_counts in (True, False):
            base = {
                'stage': 'segment_incomplete',
                'chunks_done': 2,
                'segmented': [self._row('Second.')],
                'named': [],
                'annotated': [],
                'resolutions': ['fail', 'clean'],
                'diagnostic_failures': [{'pass': 'segment', 'chunk': 1}],
                'diagnostic_segment_resume': {'chunks_done': 0, 'segmented_entries': 0},
            }
            if include_counts:
                base['segment_chunk_counts'] = [0, 1]
            with self.subTest(case='first_failed_ok', include_counts=include_counts):
                tp.validate_three_pass_checkpoint(base, 2)
            bad = copy.deepcopy(base)
            bad['diagnostic_segment_resume']['segmented_entries'] = 1
            with self.subTest(case='first_failed_nonzero_entries', include_counts=include_counts):
                with self.assertRaisesRegex(ValueError, 'diagnostic_segment_resume segmented_entries'):
                    tp.validate_three_pass_checkpoint(bad, 2)
        # Multi-row suffix after chunk 1 failure without segment_chunk_counts: resume_chunks==0 still requires 0 entries.
        legacy_zero_prefix = {
            'stage': 'segment_incomplete',
            'chunks_done': 2,
            'segmented': [self._row('Second a.'), self._row('Second b.')],
            'named': [],
            'annotated': [],
            'diagnostic_failures': [{'pass': 'segment', 'chunk': 1}],
            'diagnostic_segment_resume': {'chunks_done': 0, 'segmented_entries': 1},
        }
        with self.assertRaisesRegex(ValueError, 'diagnostic_segment_resume segmented_entries'):
            tp.validate_three_pass_checkpoint(legacy_zero_prefix, 2)

        # Every chunk failed: segmented must be empty, resume must be (0, 0).
        for stage in ('segment_incomplete', 'done'):
            for include_counts in (True, False):
                all_failed = {
                    'stage': stage,
                    'chunks_done': 2,
                    'segmented': [],
                    'named': [],
                    'annotated': [],
                    'resolutions': ['fail', 'fail'],
                    'diagnostic_failures': [{'pass': 'segment', 'chunk': 1}, {'pass': 'segment', 'chunk': 2}],
                    'diagnostic_segment_resume': {'chunks_done': 0, 'segmented_entries': 0},
                }
                if include_counts:
                    all_failed['segment_chunk_counts'] = [0, 0]
                with self.subTest(case='all_failed_ok', stage=stage, include_counts=include_counts):
                    tp.validate_three_pass_checkpoint(all_failed, 2)

        phantom = {
            'stage': 'segment_incomplete',
            'chunks_done': 2,
            'segmented': [self._row('Phantom.')],
            'named': [],
            'annotated': [],
            'diagnostic_failures': [{'pass': 'segment', 'chunk': 1}, {'pass': 'segment', 'chunk': 2}],
            'diagnostic_segment_resume': None,
        }
        with self.assertRaisesRegex(ValueError, 'zero succeeded chunks'):
            tp.validate_three_pass_checkpoint(phantom, 2)

    def test_legacy_checkpoint_without_segment_chunk_counts_enforces_prefix_and_suffix_bounds(self):
        # Last chunk failed with multi-row prefix: succeeded_after == 0 requires segmented_entries == len(segmented).
        last_failed = {
            'stage': 'segment_incomplete',
            'chunks_done': 3,
            'segmented': [self._row(f'Row {i}.') for i in range(4)],
            'named': [],
            'annotated': [],
            'diagnostic_failures': [{'pass': 'segment', 'chunk': 3}],
            'diagnostic_segment_resume': {'chunks_done': 2, 'segmented_entries': 4},
        }
        tp.validate_three_pass_checkpoint(last_failed, 3)
        for bad_entries in (0, 1, 2, 3):
            with self.subTest(case='last_failed', bad_entries=bad_entries):
                mutated = copy.deepcopy(last_failed)
                mutated['diagnostic_segment_resume']['segmented_entries'] = bad_entries
                with self.assertRaisesRegex(ValueError, 'diagnostic_segment_resume segmented_entries'):
                    tp.validate_three_pass_checkpoint(mutated, 3)

        # #3916 without segment_chunk_counts still pins segmented_entries == 2.
        tp.validate_three_pass_checkpoint(self._checkpoint_3916(2, chunk_counts=None), 4)
        for bad_entries in (0, 1, 3):
            with self.subTest(case='legacy_3916', bad_entries=bad_entries):
                with self.assertRaisesRegex(ValueError, 'diagnostic_segment_resume segmented_entries'):
                    tp.validate_three_pass_checkpoint(self._checkpoint_3916(bad_entries, chunk_counts=None), 4)

        # Multiple failures with 2 succeeded chunks after the first failure: bounds are 1 <= entries <= 3.
        multi = {
            'stage': 'segment_incomplete',
            'chunks_done': 5,
            'segmented': [self._row(f'Row {i}.') for i in range(5)],
            'named': [],
            'annotated': [],
            'diagnostic_failures': [{'pass': 'segment', 'chunk': 2}, {'pass': 'segment', 'chunk': 4}],
            'diagnostic_segment_resume': {'chunks_done': 1, 'segmented_entries': 2},
        }
        for ok_entries in (1, 2, 3):
            mutated = copy.deepcopy(multi)
            mutated['diagnostic_segment_resume']['segmented_entries'] = ok_entries
            tp.validate_three_pass_checkpoint(mutated, 5)
        for bad_entries in (0, 4, 5):
            with self.subTest(case='multi_legacy', bad_entries=bad_entries):
                mutated = copy.deepcopy(multi)
                mutated['diagnostic_segment_resume']['segmented_entries'] = bad_entries
                with self.assertRaisesRegex(ValueError, 'diagnostic_segment_resume segmented_entries'):
                    tp.validate_three_pass_checkpoint(mutated, 5)

        # Non-diagnostic checkpoint without counts still refuses fewer rows than succeeded chunks.
        short = {
            'stage': 'segment',
            'chunks_done': 2,
            'segmented': [self._row('Only one.')],
            'named': [],
            'annotated': [],
        }
        with self.assertRaisesRegex(ValueError, 'fewer rows than succeeded chunks'):
            tp.validate_three_pass_checkpoint(short, 2)

    def test_segment_chunk_counts_resolutions_duplicates_and_stage_consistency(self):
        # Matching counts + resolutions pass.
        tp.validate_three_pass_checkpoint(
            self._checkpoint_3916(2, resolutions=['clean', 'clean', 'fail', 'clean']), 4)
        tp.validate_three_pass_checkpoint(
            self._checkpoint_3916(2, resolutions=['clean', 'clean']), 4)

        # Tampering both counts and resume to match sum still fails because non-failed chunks cannot be 0
        # and failed chunks cannot be nonzero.
        for label, counts, resume_entries in (
            ('zero_on_accepted_prefix_chunk', [1, 0, 0, 2], 1),
            ('zero_on_accepted_suffix_chunk', [1, 2, 0, 0], 3),
            ('nonzero_on_failed_chunk', [1, 1, 1, 0], 2),
        ):
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, 'segment_chunk_counts failed chunks'):
                    tp.validate_three_pass_checkpoint(
                        self._checkpoint_3916(resume_entries, chunk_counts=counts), 4)

        # Duplicate failed chunk numbers are refused.
        dup = self._checkpoint_3916(2)
        dup['diagnostic_failures'].append({'pass': 'segment', 'chunk': 3})
        with self.assertRaisesRegex(ValueError, r'diagnostic_failures\[1\]\.chunk'):
            tp.validate_three_pass_checkpoint(dup, 4)

        # Zero and out-of-range failed segment chunk numbers are refused (I02, I03).
        for bad_chunk in (0, 5):
            with self.subTest(bad_segment_chunk=bad_chunk):
                bad_seg = {
                    'stage': 'segment_incomplete',
                    'chunks_done': 4,
                    'segmented': [self._row('First.'), self._row('Second.'),
                                  self._row('Third.'), self._row('Fourth.')],
                    'named': [],
                    'annotated': [],
                    'diagnostic_failures': [{'pass': 'segment', 'chunk': bad_chunk}],
                }
                with self.assertRaisesRegex(ValueError, r'diagnostic_failures\[0\]\.chunk'):
                    tp.validate_three_pass_checkpoint(bad_seg, 6)

        # Unsorted failed segment chunks still anchor diagnostic_segment_resume on min(failed_chunks) (I21).
        unsorted_cp = {
            'stage': 'segment_incomplete',
            'chunks_done': 4,
            'segment_chunk_counts': [1, 0, 1, 0],
            'segmented': [self._row('First.'), self._row('Third.')],
            'named': [],
            'annotated': [],
            'diagnostic_failures': [{'pass': 'segment', 'chunk': 4}, {'pass': 'segment', 'chunk': 2}],
            'diagnostic_segment_resume': {'chunks_done': 1, 'segmented_entries': 1},
        }
        tp.validate_three_pass_checkpoint(unsorted_cp, 4)
        wrong_first = copy.deepcopy(unsorted_cp)
        wrong_first['diagnostic_segment_resume'] = {'chunks_done': 3, 'segmented_entries': 2}
        with self.assertRaisesRegex(ValueError, 'diagnostic_segment_resume first failed chunk'):
            tp.validate_three_pass_checkpoint(wrong_first, 4)

        # segment_incomplete without any segment failure is refused, even if another pass failed (I10).
        for failures in ([], [{'pass': 'attribute'}]):
            with self.subTest(segment_incomplete_failures=failures):
                missing_fail = {
                    'stage': 'segment_incomplete',
                    'chunks_done': 2,
                    'segmented': [self._row('First.'), self._row('Second.')],
                    'named': [],
                    'annotated': [],
                    'diagnostic_failures': failures,
                }
                with self.assertRaisesRegex(ValueError, 'segment_incomplete without segment diagnostic_failures'):
                    tp.validate_three_pass_checkpoint(missing_fail, 2)

        # Resolutions must agree with failed segment chunks when segment failures exist.
        for bad_res in (['clean', 'clean', 'clean', 'clean'], ['clean', 'fail', 'fail', 'clean']):
            with self.subTest(bad_resolutions=bad_res):
                with self.assertRaisesRegex(ValueError, 'resolutions failed chunks'):
                    tp.validate_three_pass_checkpoint(self._checkpoint_3916(2, resolutions=bad_res), 4)

        # Only segment_failed may carry chunks_done + 1 resolutions, and the tail must be 'fail' (I14).
        seg_failed = {
            'stage': 'segment_failed',
            'chunks_done': 1,
            'segmented': [self._row('First.')],
            'named': [],
            'annotated': [],
            'resolutions': ['clean', 'fail'],
        }
        tp.validate_three_pass_checkpoint(seg_failed, 2)
        with self.assertRaisesRegex(ValueError, 'resolutions failed tail'):
            tp.validate_three_pass_checkpoint({**seg_failed, 'resolutions': ['clean', 'clean']}, 2)
        for non_failed_stage in ('segment', 'done'):
            with self.subTest(stage=non_failed_stage):
                with self.assertRaisesRegex(ValueError, 'invalid resolutions'):
                    tp.validate_three_pass_checkpoint(
                        {**seg_failed, 'stage': non_failed_stage, 'resolutions': ['clean', 'fail']},
                        1 if non_failed_stage == 'done' else 2)
        with self.assertRaisesRegex(ValueError, 'invalid resolutions'):
            tp.validate_three_pass_checkpoint(
                self._checkpoint_3916(2, resolutions=['clean', 'clean', 'fail', 'clean', 'fail']), 5)

    def test_attribute_and_instruct_diagnostic_failure_entry_bounds(self):
        # Use length 2 so True (1) and False (0) are in range as ints and only bool rejection refuses them (I06, I09).
        segmented = [self._row('Hello.'), self._row('World.')]
        named = [{'speaker': 'NARRATOR', 'text': 'Hello.'}, {'speaker': 'NARRATOR', 'text': 'World.'}]
        annotated = [
            {'speaker': 'NARRATOR', 'text': 'Hello.', 'instruct': 'Neutral.'},
            {'speaker': 'NARRATOR', 'text': 'World.', 'instruct': 'Neutral.'},
        ]
        base = {
            'stage': 'done', 'chunks_done': 1,
            'segmented': segmented, 'named': named, 'annotated': annotated,
            'resolutions': ['clean'], 'diagnostic_failures': [],
        }
        tp.validate_three_pass_checkpoint({**base, 'diagnostic_failures': [{'pass': 'attribute'}]}, 1)
        tp.validate_three_pass_checkpoint({**base, 'diagnostic_failures': [{'pass': 'attribute', 'entry': 0}]}, 1)
        tp.validate_three_pass_checkpoint({**base, 'diagnostic_failures': [{'pass': 'attribute', 'entry': 1}]}, 1)
        tp.validate_three_pass_checkpoint({**base, 'diagnostic_failures': [{'pass': 'instruct'}]}, 1)
        tp.validate_three_pass_checkpoint({**base, 'diagnostic_failures': [{'pass': 'instruct', 'entry': 0}]}, 1)
        tp.validate_three_pass_checkpoint({**base, 'diagnostic_failures': [{'pass': 'instruct', 'entry': 1}]}, 1)
        for pass_name in ('attribute', 'instruct'):
            for bad_entry in (-1, 2, True, False, '0', None):
                with self.subTest(pass_name=pass_name, entry=bad_entry):
                    with self.assertRaisesRegex(ValueError, r'diagnostic_failures\[0\]\.entry'):
                        tp.validate_three_pass_checkpoint(
                            {**base, 'diagnostic_failures': [{'pass': pass_name, 'entry': bad_entry}]}, 1)
        # Instruct entry out of range of partial annotated list is refused.
        with self.assertRaisesRegex(ValueError, r'diagnostic_failures\[0\]\.entry'):
            tp.validate_three_pass_checkpoint(
                {**base, 'stage': 'instruct', 'annotated': [annotated[0]],
                 'diagnostic_failures': [{'pass': 'instruct', 'entry': 1}]}, 1)

    def test_run_three_pass_refuses_cleared_diagnostic_failures_with_zero_count_or_fail_resolution(self):
        source = 'First.\n\nSecond.\n\nThird.\n\nFourth.'
        params = LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off')
        for mode in ('zero_count', 'fail_resolution'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                output = str(Path(tmp) / 'book.json')

                def first_run(client, model, chunk, call_params, **kwargs):
                    if chunk == 'Third.':
                        kwargs['failure_sink'].append({'low_source_token_recall'})
                        return []
                    return [{'type': 'NARRATOR', 'text': chunk}]

                with contextlib.redirect_stdout(io.StringIO()), \
                     patch_family(_TP_FAMILY, 'segment_chunk_adaptively', side_effect=first_run):
                    tp.run_three_pass(delivery_client(), 'fixture', source, params, 8,
                                      output_path=output, collect_all_failures=True)
                cp_path = Path(tp.three_pass_checkpoint_path(output))
                damaged = json.loads(cp_path.read_text(encoding='utf-8'))
                damaged['stage'] = 'segment'
                damaged['diagnostic_failures'] = []
                damaged['diagnostic_segment_resume'] = None
                if mode == 'zero_count':
                    damaged['segmented'].append(self._row('Extra.'))
                    damaged['segment_chunk_counts'] = [1, 1, 0, 2]
                    damaged['resolutions'] = ['clean', 'clean', 'clean', 'clean']
                else:
                    damaged.pop('segment_chunk_counts', None)
                    damaged['segmented'].append(self._row('Extra.'))
                    damaged['resolutions'] = ['clean', 'clean', 'fail', 'clean']
                raw = json.dumps(damaged)
                cp_path.write_text(raw, encoding='utf-8')
                with patch_family(_TP_FAMILY, 'segment_chunk_adaptively') as segment, \
                     patch.object(tp, 'attribute_batch_voted') as attribute, \
                     patch_family(_TP_FAMILY, 'instruct_batch') as instruct:
                    with self.assertRaisesRegex(RuntimeError, 'Invalid three-pass checkpoint'):
                        tp.run_three_pass(delivery_client(), 'fixture', source, params, 8,
                                          output_path=output, collect_all_failures=True)
                    segment.assert_not_called()
                    attribute.assert_not_called()
                    instruct.assert_not_called()
                self.assertEqual(raw, cp_path.read_text(encoding='utf-8'))

        # A legitimate segment_failed checkpoint has a trailing 'fail' at index chunks_done and must still resume.
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / 'book.json')
            fp = tp.three_pass_fingerprint(source, 'fixture', 8, params)
            tp._save_three_pass_checkpoint(
                output, fp, 'segment_failed', [self._row('First.')], 1, [], [],
                ['clean', 'fail'], segment_chunk_counts=[1])
            with contextlib.redirect_stdout(io.StringIO()), \
                 patch_family(_TP_FAMILY, 'segment_chunk_adaptively',
                              side_effect=lambda c, m, ch, p, **kw: [{'type': 'NARRATOR', 'text': ch}]):
                resumed = tp.run_three_pass(delivery_client(), 'fixture', source, params, 8, output_path=output)
            self.assertEqual(['First.', 'Second.', 'Third.', 'Fourth.'], [r['text'] for r in resumed])

    def test_explicit_null_segment_chunk_counts_and_legacy_wrong_resume_prefix_refuse(self):
        # Explicit JSON null is not a legacy absent key.
        null_counts = self._checkpoint_3916(2, chunk_counts=None)
        null_counts['segment_chunk_counts'] = None
        with self.assertRaisesRegex(ValueError, 'invalid segment_chunk_counts'):
            tp.validate_three_pass_checkpoint(null_counts, 4)

        def split_sentences(chunk):
            return [{'type': 'NARRATOR', 'text': part.strip()}
                    for part in re.split(r'(?<=\.)\s+', chunk) if part.strip()]

        def run_legacy_probe(source, chunk_size, fail_index, mutator, *,
                             context_length=None, expect_ok=False, seg_fn=None):
            chunks = [r['text'] for r in tp.split_into_chunk_records(source, max_size=chunk_size)]
            params = LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off',
                                  context_length=context_length)
            row_builder = seg_fn or split_sentences
            with tempfile.TemporaryDirectory() as tmp:
                output = str(Path(tmp) / 'book.json')

                def first_run(client, model, chunk, call_params, **kwargs):
                    if chunk == chunks[fail_index]:
                        kwargs['failure_sink'].append({'low_source_token_recall'})
                        return []
                    return row_builder(chunk)

                with contextlib.redirect_stdout(io.StringIO()), \
                     patch_family(_TP_FAMILY, 'segment_chunk_adaptively', side_effect=first_run):
                    tp.run_three_pass(delivery_client(), 'fixture', source, params, chunk_size,
                                      output_path=output, collect_all_failures=True)
                cp_path = Path(tp.three_pass_checkpoint_path(output))
                manifest_path = Path(tp.three_pass_manifest_path(output))
                saved = json.loads(cp_path.read_text(encoding='utf-8'))
                mutator(saved)
                raw = json.dumps(saved)
                cp_path.write_text(raw, encoding='utf-8')
                manifest_before = manifest_path.read_text(encoding='utf-8')
                started = []
                if expect_ok:
                    with contextlib.redirect_stdout(io.StringIO()), \
                         patch_family(_TP_FAMILY, 'segment_chunk_adaptively',
                                      side_effect=lambda c, m, ch, p, **kw: row_builder(ch)):
                        resumed = tp.run_three_pass(
                            delivery_client(), 'fixture', source, params, chunk_size,
                            output_path=output, collect_all_failures=True,
                            on_run_start=lambda state, _plan: started.append(state))
                    self.assertEqual(['recovered'], started)
                    return resumed, chunks
                with patch_family(_TP_FAMILY, 'segment_chunk_adaptively') as segment:
                    with self.assertRaisesRegex(RuntimeError, 'Invalid three-pass checkpoint'):
                        tp.run_three_pass(
                            delivery_client(), 'fixture', source, params, chunk_size,
                            output_path=output, collect_all_failures=True,
                            on_run_start=lambda state, _plan: started.append(state))
                    segment.assert_not_called()
                self.assertEqual([], started)
                self.assertEqual(raw, cp_path.read_text(encoding='utf-8'))
                self.assertEqual(manifest_before, manifest_path.read_text(encoding='utf-8'))
                return None, chunks

        # Legacy 4-chunk [2, 3, 0, 2] without segment_chunk_counts (context_length=None and 4096):
        # 5 accepts; 4 (drops Two c.) and 6 (doubles Four a.) refuse before on_run_start and inference.
        source_multi = 'One a. One b.\n\nTwo a. Two b. Two c.\n\nThree a.\n\nFour a. Four b.'
        for ctx_len in (None, 4096):
            for resume_entries in (5, 4, 6):
                def mutate_multi(saved, entries=resume_entries):
                    saved.pop('segment_chunk_counts', None)
                    saved['diagnostic_segment_resume']['segmented_entries'] = entries

                with self.subTest(case='legacy_multi_row', context_length=ctx_len, segmented_entries=resume_entries):
                    resumed, chunks_multi = run_legacy_probe(
                        source_multi, 22, 2, mutate_multi,
                        context_length=ctx_len, expect_ok=(resume_entries == 5))
                    if resume_entries == 5:
                        expected = [row['text'] for chunk in chunks_multi for row in split_sentences(chunk)]
                        self.assertEqual(expected, [row['text'] for row in resumed])

        # Legacy 5-chunk [2, 1, 0, 1, 1] dropping Two a. (segmented_entries=2 vs true 3) refuses.
        source_five = 'One a. One b.\n\nTwo a.\n\nThree a.\n\nFour a.\n\nFive a.'
        run_legacy_probe(
            source_five, 16, 2,
            lambda saved: (saved.pop('segment_chunk_counts', None),
                           saved['diagnostic_segment_resume'].update(segmented_entries=2)),
            expect_ok=False)

        # Legacy 4-chunk [1, 1, 0, 2] doubling Four a. (segmented_entries=3 vs true 2) refuses.
        source_tail2 = 'First one.\n\nSecond one.\n\nThird one.\n\nFour a. Four b.'
        run_legacy_probe(
            source_tail2, 18, 2,
            lambda saved: (saved.pop('segment_chunk_counts', None),
                           saved['diagnostic_segment_resume'].update(segmented_entries=3)),
            expect_ok=False)

        # Legacy checkpoint with counts and resolutions stripped and widened diagnostic_failures [3, 4]
        # would otherwise pass bounds at segmented_entries=3 and double Fourth.
        source4 = 'First.\n\nSecond.\n\nThird.\n\nFourth.'
        run_legacy_probe(
            source4, 8, 2,
            lambda saved: (saved.pop('segment_chunk_counts', None),
                           saved.pop('resolutions', None),
                           saved['diagnostic_failures'].append({'pass': 'segment', 'chunk': 4}),
                           saved['diagnostic_segment_resume'].update(segmented_entries=3)),
            expect_ok=False,
            seg_fn=lambda ch: [{'type': 'NARRATOR', 'text': ch}])

        # Legacy gate-accepted (non-exact) prefix resumes when resolutions is absent (is_missing_resolutions),
        # but refuses when resolutions was emptied to [].
        gate_para_a = (
            'The lantern hung over the stone quay while the quiet harbor keeper checked every rope, '
            'crate, barrel, and iron latch along the dark timber pier before midnight fell.'
        )
        gate_para_b = (
            'Farther down the wet cobbles, a patient watchman counted the moored skiffs, folded his '
            'heavy wool coat, and listened to the steady tide beneath the bridge.'
        )
        gate_para_c = 'Dawn broke softly over the eastern ridge.'
        gate_source = '\n\n'.join((gate_para_a, gate_para_b, gate_para_c))

        def gate_rows(chunk):
            return [{'type': 'NARRATOR', 'text': chunk.replace(',', '', 1)}]

        resumed, gate_chunks = run_legacy_probe(
            gate_source, 170, 1,
            lambda saved: (saved.pop('segment_chunk_counts', None), saved.pop('resolutions', None)),
            expect_ok=True, seg_fn=gate_rows)
        self.assertEqual(3, len(gate_chunks))
        self.assertEqual(3, len(resumed))

        run_legacy_probe(
            gate_source, 170, 1,
            lambda saved: (saved.pop('segment_chunk_counts', None), saved.update(resolutions=[])),
            expect_ok=False, seg_fn=gate_rows)

        # Counted checkpoint whose prefix chunk was accepted as a near_miss still resumes cleanly
        # without being rejected by the legacy uncounted prefix gate check.
        def near_miss_rows(chunk):
            return [{'type': 'NARRATOR', 'text': ' '.join(chunk.split()[:4]) + '.'}]

        resumed_counted, _ = run_legacy_probe(
            gate_source, 170, 1,
            lambda saved: saved['resolutions'].__setitem__(0, 'near_miss'),
            expect_ok=True, seg_fn=near_miss_rows)
        self.assertEqual(3, len(resumed_counted))
