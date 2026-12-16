"""Reread run artifacts after real LLM parsing/recovery fills attempt outcomes."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import three_pass_generate as tp
from generate_script import LLMGenParams
from tests.test_three_pass_generate import _load_orchestration_fixture_cast

if os.environ.get('THREE_PASS_ATTEMPT_SOURCE'):
    spec = importlib.util.spec_from_file_location('tp_attempt_saved', os.environ['THREE_PASS_ATTEMPT_SOURCE'])
    tp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tp)


def client_for(contents):
    calls = []
    def create(**kwargs):
        content = contents[min(len(calls), len(contents) - 1)]
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason='stop')],
                               usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7))
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


class ThreePassAttemptOutcomeTests(unittest.TestCase):
    def test_failed_attribution_diagnostics_keep_final_parse_failure(self):
        client, calls = client_for(['not JSON'])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = str(Path(tmp) / 'book.json')
            tp.run_three_pass(client, 'fixture', '"Hello."',
                              LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off'),
                              3000, output_path=output, collect_all_failures=True,
                              cast=_load_orchestration_fixture_cast(('ALICE',)))
            manifest = json.loads(Path(tp.three_pass_manifest_path(output)).read_text())
            checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
        self.assertTrue(calls)
        self.assertEqual('incomplete', manifest['status'])
        self.assertEqual(len(calls), manifest['progress']['llm_calls'])
        self.assertEqual(len(calls), manifest['progress']['failure_codes'].get('missing_json_array', 0))
        failures = [f for f in manifest['diagnostic_failures'] if f['pass'] == 'attribute']
        self.assertTrue(failures)
        self.assertTrue(all(f['reason'] == 'missing_json_array' for f in failures))
        self.assertEqual(manifest['diagnostic_failures'], checkpoint['diagnostic_failures'])

    def test_failed_attribution_quality_code_reaches_diagnostics(self):
        client, calls = client_for([json.dumps([{'n':0, 'head':'Hello.', 'speaker':'NARRATOR'}])])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = str(Path(tmp) / 'book.json')
            tp.run_three_pass(client, 'fixture', '"Hello."',
                              LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off'),
                              3000, output_path=output, collect_all_failures=True,
                              cast=_load_orchestration_fixture_cast(('ALICE',)))
            manifest = json.loads(Path(tp.three_pass_manifest_path(output)).read_text())
        self.assertTrue(calls)
        self.assertEqual(len(calls), manifest['progress']['failure_codes'].get('spoken_not_named',0))
        failures = [f for f in manifest['diagnostic_failures'] if f['pass'] == 'attribute']
        self.assertTrue(failures)
        self.assertTrue(all(f['reason'] == 'spoken_not_named' for f in failures))

    def run_rescue(self, contents, should_fail):
        client, calls = client_for(contents)
        def initial_failure(*args, **kwargs):
            kwargs['failure_sink'].append({'context_required'})
            return []
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
             patch.object(tp, 'segment_chunk_adaptively', side_effect=initial_failure):
            output = str(Path(tmp) / 'book.json')
            run = lambda: tp.run_three_pass(client, 'fixture', 'Target.',
                         LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off'),
                         3000, output_path=output, context_windows=[2,5], context_rescue_retries=0)
            if should_fail:
                with self.assertRaisesRegex(RuntimeError, 'pass 1'):
                    run()
                result = None
            else:
                result = run()
            manifest = json.loads(Path(tp.three_pass_manifest_path(output)).read_text())
            checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
        return result, calls, manifest, checkpoint

    def test_rescue_calls_and_final_outcomes_reach_completed_manifest(self):
        result, calls, manifest, checkpoint = self.run_rescue(
            ['not JSON', json.dumps([{'type':'NARRATOR', 'text':'Target.'}]),
             json.dumps([{'n':0, 'head':'Target.', 'instruct':'Neutral.'}])], False)
        self.assertEqual(3, len(calls))
        self.assertEqual('Target.', result[0]['text'])
        self.assertEqual(result, checkpoint['annotated'])
        self.assertEqual('complete', manifest['status'])
        self.assertEqual('context_rescue:5', manifest['chunks'][0]['resolution'])
        self.assertEqual(3, manifest['progress']['llm_calls'])
        self.assertEqual(21, manifest['progress']['completion_tokens'])
        self.assertEqual(3, manifest['progress']['response_fingerprints'])
        self.assertEqual(1, manifest['progress']['failure_codes'].get('missing_json_array',0))

    def test_exhausted_rescue_writes_labeled_final_attempts_to_failure_checkpoint(self):
        _, calls, manifest, checkpoint = self.run_rescue(['not JSON'], True)
        self.assertEqual(2, len(calls))
        self.assertEqual(2, manifest['progress']['llm_calls'])
        self.assertEqual(2, manifest['progress']['failure_codes'].get('missing_json_array',0))
        attempts = checkpoint['failed']['attempts']
        self.assertEqual(2, len(attempts))
        self.assertTrue(all(a['pass'] == 'segment_context_rescue' for a in attempts))
        self.assertTrue(all(a['outcome'] == 'response_rejected' and a['failure_codes'] == ['missing_json_array'] for a in attempts))

    def test_rescue_replaces_the_original_rejection(self):
        _, _, _, checkpoint = self.run_rescue(['bad rescue'], True)
        failed = checkpoint['failed']
        self.assertEqual(['missing_json_array'], failed['failure_codes'])
        self.assertEqual('retries_exhausted', failed['stop_reason'])
        self.assertEqual(['bad rescue'] * 2, [a['rejected_reply'] for a in failed['attempts']])


class SegmentFailureEvidenceTests(unittest.TestCase):
    def run_failure(self, source, replies, *, collect=False, usage=None, **options):
        replies = iter(replies)
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            text, finish = next(replies)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=text), finish_reason=finish)], usage=usage)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        params = LLMGenParams(max_tokens=500, structured_output='off', api_retry_limit=0, **options)
        log = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(log):
            output = str(Path(tmp) / 'book.json')
            with (contextlib.nullcontext() if collect else self.assertRaises(RuntimeError)) as caught:
                tp.run_three_pass(client, 'fixture', source, params, 6000,
                                  output_path=output, collect_all_failures=collect)
            self.checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
            self.manifest = Path(tp.three_pass_manifest_path(output)).read_text()
        self.log = log.getvalue()
        self.error = '' if collect else str(caught.exception)
        self.calls = calls
        return self.checkpoint['diagnostic_failures'][0] if collect else self.checkpoint['failed']

    def test_truncated_reply_at_the_token_ceiling_stops_for_budget(self):
        failed = self.run_failure('Rain fell.', [('[{"type":"NARRATOR","text":"Rain', 'length')],
                                  temperature=0.2, hard_max_tokens=500)
        self.assertEqual(['malformed_json'], failed['failure_codes'])
        self.assertEqual('token_budget_exhausted', failed['stop_reason'])

    def test_reasoning_overflow_takes_precedence_over_length_finish(self):
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=500, total_tokens=510,
                                completion_tokens_details=SimpleNamespace(reasoning_tokens=500))
        # The first empty reply gets one larger budget before overflow is final.
        failed = self.run_failure('Rain fell.', [('', 'length')] * 2, usage=usage, temperature=0.2)
        self.assertEqual(2, len(self.calls))
        self.assertEqual(['reasoning_overflow'], failed['failure_codes'])
        self.assertEqual('reasoning_overflow', failed['stop_reason'])

    def test_source_cut_stops_before_any_provider_attempt(self):
        hold = {'code': 'unresolved_source_cut', 'message': 'Held by the cut plan.'}
        with patch.object(tp, 'get_admitted_segment_cut', return_value=hold):
            failed = self.run_failure('Rain fell.', [])
        self.assertEqual([], self.calls)
        self.assertEqual([], failed['attempts'])
        self.assertEqual(['unresolved_source_cut'], failed['failure_codes'])
        self.assertEqual('source_cut', failed['stop_reason'])

    def test_failure_without_a_blocker_has_a_stop_reason_and_nonempty_code(self):
        with patch.object(tp, 'segment_chunk_adaptively', return_value=[]):
            failed = self.run_failure('Rain fell.', [])
        self.assertEqual([], failed['attempts'])
        self.assertEqual('split_exhausted', failed['stop_reason'])
        self.assertEqual(['segment_exhausted'], failed['failure_codes'])
        self.assertIn('segment_exhausted', self.error)

    def test_failed_response_log_cannot_bypass_the_rejected_reply_limit(self):
        reply = 'z' * 8192 + 'PRIVATE_TAIL'
        with tempfile.TemporaryDirectory() as tmp:
            # The sibling request log can be created, but the reply path is a directory.
            path = Path(tmp) / 'reply.log'
            path.mkdir()
            with patch('generate_script.get_response_log_path', return_value=str(path)):
                failed = self.run_failure('Rain fell.', [(reply, 'stop')], temperature=0)
        attempt, = failed['attempts']
        self.assertTrue(attempt['response_log_error'])
        self.assertNotIn('request_log_error', attempt)
        self.assertEqual(reply[:8192], attempt['rejected_reply'])
        self.assertEqual(len(reply), attempt['reply_characters'])
        self.assertNotIn('raw_response', attempt)
        self.assertNotIn('PRIVATE_TAIL', json.dumps(self.checkpoint))

    def test_later_split_failure_replaces_truncated_parent_and_locates_reply(self):
        left = ' '.join(f'Lantern {i} glowed.' for i in range(28))
        prefix = ' '.join(f'Cloud {i} drifted.' for i in range(28))
        wrong = 'The sky cleared.'
        right = prefix + ' ' + wrong + ' "Stay here."'
        source = left + '\n\n  ' + right
        good = json.dumps([{'type': 'NARRATOR', 'text': left}])
        bad = json.dumps([{'type': 'NARRATOR', 'text': prefix}, {'type': 'SPOKEN', 'text': wrong},
                          {'type': 'SPOKEN', 'text': 'Stay here.'}])
        failed = self.run_failure(source, [('[]', 'length'), (good, 'stop'), (bad, 'stop'), (bad, 'stop')],
                                  temperature=0.1, hard_max_tokens=500)
        self.assertEqual(4, len(self.calls))
        self.assertEqual([left, right], tp.split_failed_chunk(failed['source']))
        self.assertEqual(['quote_region_misclassified'], failed['failure_codes'])
        self.assertIn('quote_region_misclassified', self.error)
        self.assertNotIn('malformed_json', self.error)
        self.assertEqual('split_exhausted', failed['stop_reason'])
        root, accepted, *rejected = failed['attempts']
        from routers.script import build_recovery_detail
        detail = build_recovery_detail(self.checkpoint)
        self.assertEqual('split_exhausted', detail['stop_reason'])
        self.assertFalse(detail['attempts'][1].get('quote_rules'))
        self.assertEqual({'quote_region_misclassified': ['unquoted_must_be_narrator']},
                         detail['attempts'][-1]['quote_rules'])
        self.assertEqual('[]', root['rejected_reply'])
        self.assertNotIn('rejected_reply', accepted)
        self.assertEqual((0, len(left)), (accepted['piece_start'], accepted['piece_end']))
        offset = failed['source'].index(wrong)
        for attempt in rejected:
            self.assertEqual(bad, attempt['rejected_reply'])
            self.assertEqual(right, failed['source'][attempt['piece_start']:attempt['piece_end']])
            self.assertEqual(failed['rejection_evidence'], attempt['rejection_evidence'])
            evidence, = attempt['rejection_evidence']
            self.assertEqual(('quote_region_misclassified', 'unquoted_must_be_narrator', offset),
                             (evidence['check'], evidence['rule'], evidence['offset']))
        self.assertIn(f'offset={offset} ', self.log)
        self.assertNotIn(bad, self.log + self.manifest + self.error)

    def test_accepted_regex_salvage_clears_rejection_even_if_a_sibling_fails(self):
        left, right = [' '.join(f'{word} {i} glowed.' for i in range(28)) for word in ('Lamp', 'Star')]
        good = json.dumps([{'type': 'NARRATOR', 'text': left}])
        truncated = ('[]', 'length')
        with patch('generate_script.get_json_array_parse_result', return_value=(None, {'method': 'unparsed'})):
            replies = [truncated] + [(good, 'stop')] * 5 + [truncated]
            failed = self.run_failure(left + '\n\n' + right, replies,
                                      temperature=0.2, hard_max_tokens=500)
        accepted, = [a for a in failed['attempts'] if a['outcome'] == 'accepted']
        self.assertTrue(accepted['parse_provenance']['salvage_used'])
        self.assertEqual(['malformed_json'], accepted['recovery_codes'])
        for key in ('rejected_reply', 'reply_characters', 'stop_reason'):
            self.assertNotIn(key, accepted)
        self.assertEqual('[]', failed['attempts'][-1]['rejected_reply'])

    def test_regex_salvage_reports_unresolved_repair_instead_of_parse_failure(self):
        # An unsupported Cyrillic letter in an otherwise Latin word.
        bad = json.dumps([{'type': 'NARRATOR', 'text': 'Ra\u0436n fell.'}], ensure_ascii=False)
        with patch('generate_script.get_json_array_parse_result', return_value=(None, {'method': 'unparsed'})):
            failed = self.run_failure('Rain fell.', [(bad, 'stop')] * 5, temperature=0.2)
        last = failed['attempts'][-1]
        self.assertTrue(last['parse_provenance']['salvage_used'])
        self.assertEqual(['unresolved_deterministic_repairs'], last['failure_codes'])
        self.assertEqual(last['failure_codes'], failed['failure_codes'])

    def test_opposite_rules_survive_regex_salvage(self):
        source = 'Mara waited. "Go now."'
        bad = json.dumps([{'type': 'SPOKEN', 'text': 'Mara waited.'},
                          {'type': 'NARRATOR', 'text': 'Go now.'}])
        with patch('generate_script.get_json_array_parse_result', return_value=(None, {'method': 'unparsed'})):
            failed = self.run_failure(source, [(bad, 'stop')] * 5, temperature=0.3)
        self.assertIn('Regex-salvaged response failed quality validation', self.log)
        self.assertEqual(['quote_region_misclassified'], failed['failure_codes'])
        self.assertEqual(['unquoted_must_be_narrator', 'quoted_must_be_spoken'],
                         [item['rule'] for item in failed['rejection_evidence']])
        self.assertEqual(failed['rejection_evidence'], failed['attempts'][-1]['rejection_evidence'])
        from routers.script import build_recovery_detail
        self.assertEqual(['unquoted_must_be_narrator', 'quoted_must_be_spoken'],
                         build_recovery_detail(self.checkpoint)['quote_rules']['quote_region_misclassified'])

    def test_recovery_exposes_only_the_matching_quote_rules(self):
        from routers.script import build_recovery_detail
        code = 'quote_region_misclassified'
        for wrong, rule in (('NARRATOR', 'quoted_must_be_spoken'), ('SPOKEN', 'unquoted_must_be_narrator')):
            with self.subTest(wrong=wrong):
                rows = [{'type': wrong, 'text': text} for text in ('Mara waited.', 'Go now.')]
                failed = self.run_failure('Mara waited. "Go now."', [(json.dumps(rows), 'stop')] * 5,
                                          temperature=0.2)
                self.assertEqual([rule], [item['rule'] for item in failed['rejection_evidence']])
                for record in [failed, *failed['attempts']]:
                    record['rejection_evidence'].extend([
                        {'rule': rule, 'check': code, 'span': 'PRIVATE'},
                        {'rule': 'PRIVATE', 'check': code}, {'rule': rule, 'check': 'PRIVATE'}, None])
                detail = build_recovery_detail(self.checkpoint)
                for record in [detail, *detail['attempts']]:
                    self.assertEqual({code: [rule]}, record['quote_rules'])
                self.assertNotIn('PRIVATE', json.dumps(detail))
                self.assertNotIn('rejection_evidence', json.dumps(detail))
                failed['stop_reason'] = 'PRIVATE'
                failed['failure_codes'] = ['missing_json_array']
                failed['attempts'][0]['rejection_evidence'] = {'rule': 'PRIVATE'}
                detail = build_recovery_detail(self.checkpoint)
                self.assertFalse(detail.get('quote_rules'))
                self.assertFalse(detail['attempts'][0].get('quote_rules'))
                self.assertFalse(detail.get('stop_reason'))
                self.assertNotIn('PRIVATE', json.dumps(detail))

    def test_repeat_guard_and_retry_budget_are_distinct_and_private(self):
        from routers.script import build_recovery_detail
        reply = 'PRIVATE_REPLY' + 'z' * 9000
        for temperature, count, reason in ((0, 1, 'deterministic_repeat'), (0.2, 5, 'retries_exhausted')):
            with self.subTest(temperature=temperature):
                failed = self.run_failure('Rain fell.', [(reply, 'stop')] * 5, temperature=temperature)
                self.assertEqual(count, len(self.calls))
                self.assertEqual(reason, failed['stop_reason'])
                self.assertEqual(count, len(failed['attempts']))
                for attempt in failed['attempts']:
                    self.assertEqual(reply[:8192], attempt['rejected_reply'])
                    self.assertEqual(len(reply), attempt['reply_characters'])
                detail = build_recovery_detail(self.checkpoint)
                self.assertEqual(['missing_json_array'], detail['failure_codes'])
                self.assertEqual(reason, detail['stop_reason'])
                public = json.dumps(detail) + self.manifest + self.log + self.error
                for private in ('PRIVATE_REPLY', 'rejected_reply', 'piece_start', 'rejection_evidence'):
                    self.assertNotIn(private, public)

    def test_guard_after_changed_feedback_records_both_attempts(self):
        rows = [{'type': 'NARRATOR', 'text': 'Rain fell.'}, {'type': 'NARRATOR', 'text': 'Go now.'}]
        replies = [(json.dumps(rows), 'stop'), (json.dumps(rows, separators=(',', ':')), 'stop')]
        failed = self.run_failure('Rain fell. "Go now."', replies, temperature=0)
        self.assertEqual(2, len(self.calls))
        self.assertIn('identical prompt', self.log)
        self.assertEqual([text for text, _ in replies], [a['rejected_reply'] for a in failed['attempts']])
        self.assertEqual('deterministic_repeat', failed['stop_reason'])

    def test_collect_all_keeps_compact_and_full_replies_only_in_checkpoint(self):
        failed = self.run_failure('Rain fell.', [('PRIVATE_LABELS', 'stop'), ('PRIVATE_ROWS', 'stop')],
                                  temperature=0, pass1_format='compact', collect=True)
        self.assertEqual('deterministic_repeat', failed['stop_reason'])
        self.assertEqual(['PRIVATE_LABELS', 'PRIVATE_ROWS'], [a['rejected_reply'] for a in failed['attempts']])
        self.assertEqual(['segment_compact', 'segment'], [a['pass'] for a in failed['attempts']])
        self.assertNotIn('PRIVATE_', self.manifest + self.log)
        self.assertNotIn('attempts', json.loads(self.manifest)['diagnostic_failures'][0])

    def test_near_miss_recovery_leaves_only_the_failed_sibling_blocking(self):
        words = [f'word{i}' for i in range(100)]
        left = ' '.join(words)
        for i in range(0, len(words), 25):
            words[i], words[i + 1] = words[i + 1], words[i]
        near = (json.dumps([{'type': 'NARRATOR', 'text': ' '.join(words)}]), 'stop')
        right = ' '.join(f'cloud{i}' for i in range(80))
        bad = ('no array', 'stop')
        failed = self.run_failure(left + '\n\n' + right, [bad, near, near, bad], temperature=0)
        self.assertIn('accepted as trigram-only near-miss', self.log)
        self.assertIn('low_ordered_trigram_recall', failed['attempts'][1]['failure_codes'])
        self.assertEqual(['missing_json_array'], failed['failure_codes'])

    def test_both_failed_halves_contribute_chunk_relative_evidence(self):
        parts = [' '.join(f'{word} {i} glowed.' for i in range(28)) for word in ('Lamp', 'Star')]
        source = parts[0] + ' "Stop."\n\n' + parts[1] + ' "Wait."'
        replies = [('no array', 'stop')]
        for part, speech in zip(parts, ('Stop.', 'Wait.'), strict=True):
            bad = json.dumps([{'type': 'NARRATOR', 'text': part}, {'type': 'NARRATOR', 'text': speech}])
            replies.extend([(bad, 'stop')] * 2)
        failed = self.run_failure(source, replies, temperature=0)
        self.assertEqual([source.index('Stop.'), source.index('Wait.')],
                         [item['offset'] for item in failed['rejection_evidence']])

    def test_left_piece_starts_after_leading_whitespace(self):
        # Exercise the splitter directly, before any book-level whitespace normalization.
        left, right = [' '.join(f'{word} {i} glowed.' for i in range(28)) for word in ('Lamp', 'Star')]
        source = '  \t' + left + '\n\n' + right
        client, _ = client_for(['no array'])
        attempts = []
        with contextlib.redirect_stdout(io.StringIO()):
            tp.segment_chunk_adaptively(client, 'fixture', source, LLMGenParams(temperature=0),
                                        attempt_sink=attempts)
        root, first, second = attempts
        self.assertEqual(0, root['piece_start'])
        self.assertEqual(source.index(left), first['piece_start'])
        self.assertEqual(left, source[first['piece_start']:first['piece_end']])
        self.assertEqual(right, source[second['piece_start']:second['piece_end']])

    def test_nested_recombination_places_evidence_in_the_original_chunk(self):
        parts = [' '.join(f'{word} {i} glowed.' for i in range(28)) for word in ('Lamp', 'Star', 'Moon', 'Fire')]
        source = '\n\n'.join(parts)
        left, right = '\n\n'.join(parts[:2]), '\n\n'.join(parts[2:])
        validate = tp.validate_segment_for_params

        def reject_right_seam(text, entries, *args, **kwargs):
            if text == right:
                return {'passed': False, 'metrics': {}, 'findings': [{'code': 'output_source_ratio'}],
                        'rejection_evidence': [{'check': 'output_source_ratio', 'offset': right.index('Fire')}]}
            return validate(text, entries, *args, **kwargs)

        good = [(json.dumps([{'type': 'NARRATOR', 'text': part}]), 'stop') for part in (left, *parts[2:])]
        bad = ('no array', 'stop')
        with patch.object(tp, 'validate_segment_for_params', side_effect=reject_right_seam):
            failed = self.run_failure(source, [bad, good[0], bad, *good[1:]], temperature=0)
        self.assertEqual('recombination_rejected', failed['stop_reason'])
        evidence, = failed['rejection_evidence']
        self.assertEqual(source.index('Fire'), evidence['offset'])

    def test_recombination_failure_has_its_own_code(self):
        parts = [' '.join(f'{word} {i} glowed.' for i in range(28)) for word in ('Lamp', 'Star')]
        source = '\n\n'.join(parts)
        good = [(json.dumps([{'type': 'NARRATOR', 'text': part}]), 'stop') for part in parts]
        validate = tp.validate_segment_for_params

        def reject_seam(text, entries, *args, **kwargs):
            if text == source:
                return {'passed': False, 'metrics': {}, 'findings': [{'code': 'output_source_ratio'}]}
            return validate(text, entries, *args, **kwargs)

        with patch.object(tp, 'validate_segment_for_params', side_effect=reject_seam):
            failed = self.run_failure(source, [('bad', 'stop'), *good], temperature=0)
        self.assertIn('recombination REJECTED', self.log)
        self.assertEqual(['output_source_ratio'], failed['failure_codes'])
        self.assertIn('output_source_ratio', self.error)
        self.assertEqual('recombination_rejected', failed['stop_reason'])

    def test_nested_repeated_pieces_keep_both_blockers_after_a_good_sibling(self):
        text = ' '.join(f'Tile {i} fell.' for i in range(34))
        part = text + ' "Stop now."'
        source = '\n\n'.join([part] * 4)
        good = (json.dumps([{'type': 'NARRATOR', 'text': text}, {'type': 'SPOKEN', 'text': 'Stop now.'}]), 'stop')
        wrong = (good[0].replace('SPOKEN', 'NARRATOR'), 'stop')
        bad = ('no array', 'stop')
        failed = self.run_failure(source, [bad, bad, bad, good, bad, wrong, wrong, good], temperature=0)
        self.assertEqual(8, len(self.calls))
        self.assertEqual(['missing_json_array', 'quote_region_misclassified'], failed['failure_codes'])
        self.assertEqual('split_exhausted', failed['stop_reason'])
        self.assertEqual('accepted', failed['attempts'][-1]['outcome'])
        third = 2 * (len(part) + 2)
        self.assertEqual(third, failed['attempts'][-2]['piece_start'])
        self.assertEqual(third + part.index('Stop now.'), failed['rejection_evidence'][0]['offset'])

    def test_attempt_limit_reports_dropped_history(self):
        part = ' '.join(f'Tile {i} fell.' for i in range(34))
        failed = self.run_failure('\n\n'.join([part] * 4),
                                  [(f'bad {i}', 'stop') for i in range(35)], temperature=0.2)
        self.assertEqual(35, len(self.calls))
        self.assertEqual(20, len(failed['attempts']))
        self.assertEqual(15, failed['attempts_omitted'])
        self.assertEqual('bad 15', failed['attempts'][0]['rejected_reply'])
        self.assertEqual('bad 34', failed['attempts'][-1]['rejected_reply'])

    def test_provider_path_stays_in_local_checkpoint(self):
        from routers.script import build_recovery_detail
        with tempfile.TemporaryDirectory() as tmp:
            with patch('generate_script.create_completion', side_effect=OSError(tmp)):
                failed = self.run_failure('Rain fell.', [], temperature=0)
            self.assertIn(tmp, failed['attempts'][0]['error'])
            detail = build_recovery_detail(self.checkpoint)
            self.assertNotIn(tmp, json.dumps(detail) + self.log + self.error + self.manifest)
            self.assertEqual('api_error', detail['last_error']['category'])
            self.assertEqual('api_error', failed['stop_reason'])
