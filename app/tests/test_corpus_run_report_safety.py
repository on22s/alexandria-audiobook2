"""Validation, JSON safety, and valid-report parity tests for corpus_run_report.py."""
from contextlib import redirect_stderr
import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
from tests.test_support import can_symlink

ROOT = Path(__file__).resolve().parents[2]


def load_subject():
    spec = importlib.util.spec_from_file_location(
        'corpus_run_report_safety_subject', ROOT / 'corpus_run_report.py')
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, 'path', [str(ROOT), *sys.path]):
        spec.loader.exec_module(module)
    return module


def make_valid_completed_row(module, output_dir, run_dir, stem='book', *,
                             segments_total=3, segments_this_run=2,
                             resumed_segments=1, dataset_seconds=12.0,
                             llm_success=2, llm_fail=0, sanitize_changed=1,
                             realign_events=2, reanchor_events=1,
                             source_action=None, source_cursor=None,
                             include_cursor=True, fallback_model=None):
    """Create real owned artifacts on disk and return a valid completed row."""
    if source_action is None:
        source_action = {'replace': 1, 'dropped': 1}
    if include_cursor and source_cursor is None:
        source_cursor = {'word': 5, 'total_words': 10}
    audio = output_dir / f'{stem}.wav'
    source = output_dir / f'{stem}.txt'
    output = output_dir / f'{stem}.zip'
    summary = run_dir / f'{stem}.zip.summary.json'
    audio.write_bytes(f'audio-{stem}'.encode('utf-8'))
    source.write_text(f'source-{stem}', encoding='utf-8')
    output.write_bytes(f'zip-{stem}'.encode('utf-8'))
    audio_id = module.get_file_identity(audio)
    source_id = module.get_file_identity(source)
    options = {
        'summary_output': str(summary),
        'output': str(output),
        'model': 'model.gguf',
        'fallback_model': fallback_model,
        'chunk_size': 10.0,
        'lang': 'en',
    }
    document = {
        'version': 1,
        'phase': 'annotation_complete',
        'counter_scope': 'current_attempt',
        'identity': {'audio': audio_id, 'source': source_id, 'options': options},
        'totals': {
            'segments_total': segments_total,
            'segments_this_run': segments_this_run,
            'resumed_segments': resumed_segments,
            'dataset_seconds': dataset_seconds,
        },
        'counters': {
            'llm_success': llm_success,
            'llm_fail': llm_fail,
            'sanitize_changed': sanitize_changed,
            'realign_events': realign_events,
            'reanchor_events': reanchor_events,
            'cut_strategy': {'sentence_end': 2},
            'source_action': dict(source_action),
        },
        'source_cursor': source_cursor if include_cursor else None,
    }
    summary.write_text(json.dumps(document), encoding='utf-8')
    return {
        'audio': str(audio),
        'source': str(source),
        'output': str(output),
        'summary_path': str(summary),
        'audio_identity': audio_id,
        'source_identity': source_id,
        'summary_identity': module.get_file_identity(summary),
        'dataset_identity': module.get_dataset_identity(output),
        'options': dict(options),
        'status': 'completed',
    }


def make_nested_json(depth, kind='list'):
    if kind == 'list':
        return '[' * depth + ']' * depth
    return '{"a":' * depth + '0' + '}' * depth


def make_nested_object(depth, kind='list'):
    value = 0
    for _ in range(depth):
        value = [value] if kind == 'list' else {'a': value}
    return value


_NON_DICT_ATOMS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-1000, max_value=1000),
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    st.text(max_size=24),
    st.lists(st.one_of(st.integers(-50, 50), st.text(max_size=10), st.none(), st.booleans()), max_size=5),
)

_BAD_STATUS_VALUES = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-10, 10),
    st.lists(st.integers(0, 5), max_size=3),
    st.dictionaries(st.text(max_size=5), st.integers(0, 5), max_size=2),
    st.just(''),
    st.just('   '),
)

_MALFORMED_DICT_ROWS = st.one_of(
    st.just({}),
    st.fixed_dictionaries({'audio': st.one_of(st.none(), st.text(max_size=16), st.integers(-5, 5))}),
    st.fixed_dictionaries({'audio': st.text(min_size=1, max_size=16), 'status': _BAD_STATUS_VALUES}),
    st.fixed_dictionaries({'status': st.just('no source match'),
                           'audio': st.one_of(st.none(), st.just(''), st.just('/'), st.integers(0, 9), st.booleans())}),
    st.fixed_dictionaries({'audio': st.just('sample.wav'), 'status': st.just('failed: synthetic'),
                           'attempted': st.one_of(st.none(), st.integers(0, 2), st.text(max_size=6))}),
    st.fixed_dictionaries({'audio': st.just('sample.wav'), 'status': st.just('completed'),
                           'attempted': st.just(False)}),
)

_INVALID_ROWS = st.one_of(_NON_DICT_ATOMS, _MALFORMED_DICT_ROWS)


class CorpusRunReportSafetyTests(unittest.TestCase):
    def setUp(self):
        self.module = load_subject()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name) / 'output'
        self.run_dir = self.output / 'annotation_reports' / 'run_20261225_000000'
        self.run_dir.mkdir(parents=True)

    def make_index(self, rows):
        return {
            'version': 1,
            'run_id': self.run_dir.name,
            'run_dir': str(self.run_dir),
            'rows': rows,
        }

    def run_report(self, index):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = self.module.save_corpus_report(index, self.output)
        report = (self.output / 'aggregated_report.md').read_text(encoding='utf-8')
        return code, report, stderr.getvalue()

    def test_non_dict_rows_record_failures_without_crashing(self):
        for bad_row in ([1, 2], 123, 'x', True, False, None, 3.5):
            with self.subTest(bad_row=bad_row):
                code, report, stderr = self.run_report(self.make_index([bad_row]))
                self.assertEqual(1, code)
                self.assertIn('failed: corpus attempt row must be an object', report)
                self.assertIn('1 pair(s) failed; 0 completed; 0 attempted.', report)
                self.assertIn('FAILED:', stderr)
                self.assertIn('corpus attempt row must be an object', stderr)

    def test_mixed_valid_and_invalid_rows_preserve_valid_metrics(self):
        first = make_valid_completed_row(self.module, self.output, self.run_dir, 'alpha',
                                         segments_total=4, segments_this_run=3,
                                         resumed_segments=1, dataset_seconds=10.0)
        second = make_valid_completed_row(self.module, self.output, self.run_dir, 'beta',
                                          segments_total=5, segments_this_run=5,
                                          resumed_segments=0, dataset_seconds=14.0,
                                          include_cursor=False)
        rows = [
            first,
            [1, 2],
            123,
            'x',
            True,
            None,
            {'audio': 'missing_status.wav'},
            {'audio': 'bad_status.wav', 'status': 42},
            {'audio': 'blank_status.wav', 'status': '   '},
            {'status': 'completed'},
            {'audio': None, 'status': 'no source match'},
            {'audio': 'unmatched.wav', 'source': None, 'status': 'no source match'},
            {'audio': None, 'source': None, 'status': 'failed: pair must be an object', 'attempted': False},
            second,
        ]
        code, report, stderr = self.run_report(self.make_index(rows))
        self.assertEqual(1, code)
        self.assertIn('Total segments emitted: **9**', report)
        self.assertIn('Total dataset audio:    **24s**', report)
        self.assertIn('| alpha.wav | completed | 4 | 3/1 |', report)
        self.assertIn('| beta.wav | completed | 5 | 5/0 |', report)
        self.assertIn('| unmatched.wav | no source match |', report)
        self.assertIn('11 pair(s) failed; 2 completed; 3 attempted.', report)
        self.assertNotIn('failed: failed:', report)
        self.assertIn('FAILED:', stderr)

    def test_missing_and_invalid_row_fields_are_recorded_as_failed_rows(self):
        valid = make_valid_completed_row(self.module, self.output, self.run_dir, 'ok')
        cases = [
            ('missing_status', {'audio': 'a.wav'}, 'failed: missing row status', 0),
            ('empty_status', {'audio': 'a.wav', 'status': ''}, 'failed: invalid row status', 0),
            ('bool_status', {'audio': 'a.wav', 'status': True}, 'failed: invalid row status', 0),
            ('list_status', {'audio': 'a.wav', 'status': ['completed']}, 'failed: invalid row status', 0),
            ('no_match_missing_audio', {'status': 'no source match'}, 'failed: row audio must be a nonempty path string', 0),
            ('no_match_int_audio', {'audio': 7, 'status': 'no source match'}, 'failed: row audio must be a nonempty path string', 0),
            ('no_match_nul_audio', {'audio': 'a\x00b.wav', 'status': 'no source match'}, 'failed: row audio must be a nonempty path string', 0),
            ('no_match_slash_audio', {'audio': '/', 'status': 'no source match'}, 'failed: row audio must be a nonempty path string', 0),
            ('completed_missing_audio', {**valid, 'audio': ''}, 'failed: row audio must be a nonempty path string', 1),
            ('completed_int_audio', {**valid, 'audio': 123}, 'failed: row audio must be a nonempty path string', 1),
            ('completed_nul_audio', {**valid, 'audio': 'bad\x00.wav'}, 'failed: row audio must be a nonempty path string', 1),
            ('completed_missing_summary', {k: v for k, v in valid.items() if k != 'summary_path'}, 'failed: invalid summary path', 1),
            ('completed_int_summary', {**valid, 'summary_path': 99}, 'failed: invalid summary path', 1),
            ('completed_nul_summary', {**valid, 'summary_path': str(self.run_dir / 'a\x00.json')}, 'failed: invalid summary path', 1),
            ('completed_outside_run_dir', {**valid, 'summary_path': str(self.output / 'outside.json')}, 'failed: summary is outside the owned run directory', 1),
            ('completed_attempted_false', {**valid, 'attempted': False}, 'failed: completed row must be attempted', 0),
            ('invalid_attempted_str', {**valid, 'attempted': 'false'}, 'failed: invalid row attempted flag', 0),
            ('invalid_attempted_int', {**valid, 'attempted': 1}, 'failed: invalid row attempted flag', 0),
            ('failed_missing_audio_key', {'status': 'failed: synthetic error'}, 'failed: synthetic error', 1),
            ('failed_int_audio_key', {'audio': 55, 'status': 'failed: synthetic error'}, 'failed: synthetic error', 1),
        ]
        for label, row, expected_message, expected_attempted in cases:
            with self.subTest(label=label):
                code, report, stderr = self.run_report(self.make_index([row]))
                self.assertEqual(1, code)
                self.assertIn(expected_message, report)
                self.assertIn(f'1 pair(s) failed; 0 completed; {expected_attempted} attempted.', report)
                self.assertIn('FAILED:', stderr)

    def test_deeply_nested_in_memory_row_does_not_crash_error_logging(self):
        deep_row = make_nested_object(1200, 'list')
        deep_audio_row = {'audio': make_nested_object(1200, 'list'), 'status': 'failed: deep'}
        code, report, stderr = self.run_report(self.make_index([deep_row, deep_audio_row]))
        self.assertEqual(1, code)
        self.assertIn('2 pair(s) failed; 0 completed; 1 attempted.', report)
        self.assertIn('FAILED:', stderr)

    def test_unicode_linebreaks_in_row_fields_do_not_split_markdown_table_rows(self):
        drop_pipe = make_valid_completed_row(
            self.module, self.output, self.run_dir, 'drop|pipe',
            source_action={'dropped': 3, 'keep': 1},
        )
        rows = [
            drop_pipe,
            {'audio': 'a\x85b\x1cc\x1dd\x1ee\vf\fg.wav', 'status': 'no source match'},
            {'audio': 'c\u2028d.wav', 'status': 'failed: line\u2029break'},
        ]
        code, report, _stderr = self.run_report(self.make_index(rows))
        self.assertEqual(1, code)
        for ch in ('\x85', '\x1c', '\x1d', '\x1e', '\v', '\f', '\u2028', '\u2029'):
            self.assertNotIn(ch, report)
        self.assertIn(r'drop\|pipe.wav: drop rate 75.0%', report)
        table_rows = [line for line in report.splitlines() if line.startswith('| ')]
        self.assertEqual(4, len(table_rows))
        for line in table_rows:
            self.assertEqual(14, line.replace(r'\|', '').count('|'), line)

    def test_invalid_index_headers_raise_value_error(self):
        non_dir = self.output / 'annotation_reports' / 'not_a_dir'
        non_dir.write_text('file', encoding='utf-8')
        wrong_parent = self.output / 'other_parent' / self.run_dir.name
        wrong_parent.mkdir(parents=True)
        bad_indexes = [
            None,
            [1, 2],
            123,
            'x',
            True,
            {'version': True, 'run_id': self.run_dir.name, 'run_dir': str(self.run_dir), 'rows': []},
            {'version': 2, 'run_id': self.run_dir.name, 'run_dir': str(self.run_dir), 'rows': []},
            {'version': 1, 'run_id': self.run_dir.name, 'run_dir': str(self.run_dir), 'rows': {}},
            {'version': 1, 'run_id': '', 'run_dir': str(self.run_dir), 'rows': []},
            {'version': 1, 'run_id': 123, 'run_dir': str(self.run_dir), 'rows': []},
            {'version': 1, 'run_id': 'run\x00id', 'run_dir': str(self.run_dir), 'rows': []},
            {'version': 1, 'run_id': self.run_dir.name, 'run_dir': '', 'rows': []},
            {'version': 1, 'run_id': self.run_dir.name, 'run_dir': 123, 'rows': []},
            {'version': 1, 'run_id': self.run_dir.name, 'run_dir': str(self.run_dir) + '\x00', 'rows': []},
            {'version': 1, 'run_id': non_dir.name, 'run_dir': str(non_dir), 'rows': []},
            {'version': 1, 'run_id': wrong_parent.name, 'run_dir': str(wrong_parent), 'rows': []},
        ]
        for bad_index in bad_indexes:
            with self.subTest(bad_index=bad_index):
                with self.assertRaises(ValueError):
                    self.module.save_corpus_report(bad_index, self.output)

    def test_get_annotation_metrics_rejects_malformed_row_and_summary_shapes(self):
        valid = make_valid_completed_row(self.module, self.output, self.run_dir, 'metrics')
        self.assertEqual(1, self.module.get_annotation_metrics(valid)['version'])

        for bad_row in (
            None, [1, 2], 123, 'x', True,
            {**valid, 'summary_path': None},
            {**valid, 'summary_path': ''},
            {**valid, 'summary_path': 'a\x00b'},
            {**valid, 'output': None},
            {**valid, 'output': ''},
            {**valid, 'output': 123},
            {**valid, 'audio': None},
            {**valid, 'audio': ''},
            {**valid, 'source': None},
            {**valid, 'source': ''},
            {**valid, 'summary_identity': ['bad']},
            {**valid, 'dataset_identity': 'bad'},
            {**valid, 'audio_identity': None},
            {**valid, 'source_identity': 7},
            {**valid, 'options': None},
            {**valid, 'options': []},
            {**valid, 'options': {}},
            {**valid, 'options': {1: None}},
            {**valid, 'options': {**valid['options'], 'chunk_size': float('nan')}},
            {**valid, 'options': {**valid['options'], 'chunk_size': float('inf')}},
        ):
            with self.subTest(bad_row=bad_row):
                with self.assertRaises(ValueError):
                    self.module.get_annotation_metrics(bad_row)

        # Non-finite option values and non-dict identities fail before disk/invocation checks.
        with self.assertRaisesRegex(ValueError, 'invalid attempt options'):
            self.module.get_annotation_metrics({**valid, 'options': {**valid['options'], 'chunk_size': float('inf')}})
        with self.assertRaisesRegex(ValueError, 'annotation summary changed'):
            self.module.get_annotation_metrics({**valid, 'summary_path': str(self.run_dir / 'missing.json'),
                                                'summary_identity': ['bad']})
        with self.assertRaisesRegex(ValueError, 'dataset changed'):
            self.module.get_annotation_metrics({**valid, 'output': str(self.output / 'missing.zip'),
                                                'dataset_identity': 'bad'})

        summary_path = Path(valid['summary_path'])
        original_doc = json.loads(summary_path.read_text(encoding='utf-8'))

        def write_summary_and_rehash(payload):
            if isinstance(payload, bytes):
                summary_path.write_bytes(payload)
            elif isinstance(payload, str):
                summary_path.write_text(payload, encoding='utf-8')
            else:
                summary_path.write_text(json.dumps(payload), encoding='utf-8')
            row = dict(valid)
            row['summary_identity'] = self.module.get_file_identity(summary_path)
            return row

        # Bool vs int mismatch in options must be rejected in both directions (True == 1 in Python).
        bool_opt_doc = json.loads(json.dumps(original_doc))
        bool_opt_doc['identity']['options']['chunk_size'] = True
        row_bool_opt = write_summary_and_rehash(bool_opt_doc)
        row_bool_opt['options'] = {**valid['options'], 'chunk_size': 1}
        with self.assertRaises(ValueError):
            self.module.get_annotation_metrics(row_bool_opt)

        int_opt_doc = json.loads(json.dumps(original_doc))
        int_opt_doc['identity']['options']['chunk_size'] = 1
        row_int_opt = write_summary_and_rehash(int_opt_doc)
        row_int_opt['options'] = {**valid['options'], 'chunk_size': True}
        with self.assertRaises(ValueError):
            self.module.get_annotation_metrics(row_int_opt)

        # Mismatched row audio_identity must fail even when summary matches the file on disk.
        restored_row = write_summary_and_rehash(original_doc)
        with self.assertRaisesRegex(ValueError, 'belong to another pair'):
            self.module.get_annotation_metrics({**restored_row, 'audio_identity': {'path': 'other', 'sha256': '0' * 64}})

        # Direct non-finite dataset_seconds check must reject even if JSON parser is bypassed.
        inf_doc = json.loads(json.dumps(original_doc))
        inf_doc['totals']['dataset_seconds'] = float('inf')
        with patch.object(self.module, '_load_json_file', return_value=inf_doc):
            with self.assertRaisesRegex(ValueError, 'invalid dataset duration'):
                self.module.get_annotation_metrics(restored_row)

        bad_summary_payloads = [
            ('list_top', [1, 2]),
            ('int_top', 123),
            ('null_top', None),
            ('str_top', 'x'),
            ('wrong_phase', {**original_doc, 'phase': 'other'}),
            ('wrong_counter_scope', {**original_doc, 'counter_scope': 'all_attempts'}),
            ('non_dict_identity', {**original_doc, 'identity': [1]}),
            ('non_dict_audio_id', {**original_doc, 'identity': {**original_doc['identity'], 'audio': 'bad'}}),
            ('non_dict_options', {**original_doc, 'identity': {**original_doc['identity'], 'options': ['bad']}}),
            ('non_dict_totals', {**original_doc, 'totals': ['bad']}),
            ('missing_total_key', {**original_doc, 'totals': {'segments_total': 3}}),
            ('bool_seconds', {**original_doc, 'totals': {**original_doc['totals'], 'dataset_seconds': True}}),
            ('neg_seconds', {**original_doc, 'totals': {**original_doc['totals'], 'dataset_seconds': -1.0}}),
            ('non_dict_counters', {**original_doc, 'counters': ['bad']}),
            ('missing_counter_key', {**original_doc, 'counters': {'llm_success': 1}}),
            ('non_dict_histogram', {**original_doc, 'counters': {**original_doc['counters'], 'source_action': [1]}}),
            ('neg_histogram', {**original_doc, 'counters': {**original_doc['counters'], 'source_action': {'replace': -1}}}),
            ('missing_cursor', {k: v for k, v in original_doc.items() if k != 'source_cursor'}),
            ('list_cursor', {**original_doc, 'source_cursor': [5, 10]}),
            ('int_cursor', {**original_doc, 'source_cursor': 5}),
            ('incomplete_cursor', {**original_doc, 'source_cursor': {'word': 5}}),
            ('bool_cursor', {**original_doc, 'source_cursor': {'word': True, 'total_words': 10}}),
            ('neg_cursor', {**original_doc, 'source_cursor': {'word': -1, 'total_words': 10}}),
            ('nan_literal', '{"version": 1, "extra": NaN}'),
            ('inf_literal', '{"version": 1, "extra": Infinity}'),
            ('neg_inf_literal', '{"version": 1, "extra": -Infinity}'),
            ('overflow_float', '{"version": 1, "extra": 1e309}'),
            ('depth_101_list', make_nested_json(101, 'list')),
            ('depth_101_dict', make_nested_json(101, 'dict')),
            ('depth_1200_list', make_nested_json(1200, 'list')),
            ('depth_1200_dict', make_nested_json(1200, 'dict')),
            ('invalid_utf8', b'\xff\xfe\xfd'),
        ]
        for label, payload in bad_summary_payloads:
            with self.subTest(label=label):
                row = write_summary_and_rehash(payload)
                with self.assertRaises(ValueError):
                    self.module.get_annotation_metrics(row)

    def test_dataset_manifest_rejects_non_dict_nonfinite_and_deep_json(self):
        output_zip = self.output / 'book.zip'
        vol = self.output / 'book_vol01.zip'
        vol.write_bytes(b'volume-bytes')
        manifest = Path(str(output_zip) + '.volumes.json')
        for label, text in (
            ('list_doc', '["book_vol01.zip"]'),
            ('int_doc', '123'),
            ('nan_doc', '{"volumes": ["book_vol01.zip"], "extra": NaN}'),
            ('inf_doc', '{"volumes": ["book_vol01.zip"], "extra": 1e309}'),
            ('depth_101', make_nested_json(101, 'list')),
            ('depth_1200', make_nested_json(1200, 'list')),
        ):
            with self.subTest(label=label):
                manifest.write_text(text, encoding='utf-8')
                with self.assertRaises(ValueError):
                    self.module._get_dataset_identity_locked(output_zip)
        manifest.write_text('{"volumes": ["book_vol01\\u0000.zip"]}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'invalid dataset volume manifest'):
            self.module._get_dataset_identity_locked(output_zip)
        manifest.write_text('{"volumes": ["book_vol01.zip", "book_vol01.zip"]}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'invalid dataset volume manifest'):
            self.module._get_dataset_identity_locked(output_zip)
        manifest.write_text('{"volumes": ["book_vol01.zip"]}', encoding='utf-8')
        with patch.object(self.module, 'get_file_identity', side_effect=[
            {'path': str(manifest), 'sha256': 'a' * 64},
            {'path': str(vol), 'sha256': 'b' * 64},
            {'path': str(manifest), 'sha256': 'c' * 64},
        ]):
            with self.assertRaisesRegex(ValueError, 'changed while reading'):
                self.module._get_dataset_identity_locked(output_zip)

    def test_json_depth_boundary_allows_100_and_rejects_101(self):
        self.assertEqual(100, self.module.MAX_JSON_DEPTH)
        path = self.output / 'depth.json'
        for kind in ('list', 'dict'):
            with self.subTest(kind=kind):
                path.write_text(make_nested_json(100, kind), encoding='utf-8')
                loaded = self.module._load_json_file(path)
                self.assertFalse(self.module._json_nesting_exceeds(loaded, 100))
                path.write_text(make_nested_json(101, kind), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'maximum depth'):
                    self.module._load_json_file(path)

    def test_run_corpus_and_main_handle_deep_nonfinite_and_unsafe_inputs(self):
        pairs_path = self.output / 'pairs.json'
        for label, text in (
            ('depth_101', make_nested_json(101, 'list')),
            ('depth_1200', make_nested_json(1200, 'list')),
            ('nan_pairs', '[{"audio": "a.wav", "source": null, "score": NaN}]'),
            ('overflow_pairs', '[{"audio": "a.wav", "source": null, "score": 1e309}]'),
            ('non_array', '{"audio": "a.wav"}'),
        ):
            with self.subTest(pairs=label):
                pairs_path.write_text(text, encoding='utf-8')
                with self.assertRaises(ValueError):
                    self.module.run_corpus(self.output, pairs_path, self.output, 'model.gguf', None)

        # Unsafe output_name containing backslash or NUL is recorded as a failed row.
        audio = self.output / 'unsafe.wav'
        source = self.output / 'unsafe.txt'
        audio.write_bytes(b'audio')
        source.write_text('source', encoding='utf-8')
        pairs_path.write_text(json.dumps([
            {'audio': str(audio), 'source': str(source), 'output_name': 'bad\\name.zip'},
            {'audio': str(audio), 'source': str(source), 'output_name': 'bad\x00name.zip'},
        ]), encoding='utf-8')
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = self.module.run_corpus(self.output, pairs_path, self.output, 'model.gguf', None)
        self.assertEqual(1, code)
        index = json.loads((self.output / 'corpus_attempts.json').read_text(encoding='utf-8'))
        self.assertEqual(2, len(index['rows']))
        for row in index['rows']:
            self.assertEqual('failed: unsafe pair output name', row['status'])

        # main() aggregate mode rejects deep, non-finite, and non-dict index files cleanly with rc=1,
        # even when the rest of the index and completed row are otherwise valid.
        valid_main_row = make_valid_completed_row(self.module, self.output, self.run_dir, 'main_valid')
        valid_index_dict = self.make_index([valid_main_row])
        valid_index_with_nan = json.dumps(valid_index_dict)[:-1] + ', "extra": NaN}'
        valid_index_with_depth_101 = json.dumps(
            {**valid_index_dict, 'extra': make_nested_object(100, 'list')})
        attempts = self.output / 'corpus_attempts.json'
        for label, text, expected_err in (
            ('depth_101_valid_index', valid_index_with_depth_101, 'maximum depth'),
            ('depth_1200', make_nested_json(1200, 'dict'), 'maximum depth'),
            ('nan_valid_index', valid_index_with_nan, 'non-finite'),
            ('list_index', '[]', 'unsupported corpus attempt index'),
        ):
            with self.subTest(main_index=label):
                attempts.write_text(text, encoding='utf-8')
                stderr = io.StringIO()
                argv = ['corpus_run_report.py', '--repo', str(self.output), '--output-dir', str(self.output)]
                with patch.object(sys, 'argv', argv), redirect_stderr(stderr):
                    code = self.module.main()
                self.assertEqual(1, code)
                self.assertIn('Corpus report failed:', stderr.getvalue())
                self.assertIn(expected_err, stderr.getvalue())

    def test_outer_handlers_catch_recursion_error_from_downstream_helpers(self):
        valid = make_valid_completed_row(self.module, self.output, self.run_dir, 'rec_ok')
        victim = make_valid_completed_row(self.module, self.output, self.run_dir, 'rec_bad')
        real_dataset_id = self.module.get_dataset_identity

        def boom_on_victim(path):
            if Path(path).name == 'rec_bad.zip':
                raise RecursionError('deep downstream manifest')
            return real_dataset_id(path)

        with patch.object(self.module, 'get_dataset_identity', side_effect=boom_on_victim):
            code, report, stderr = self.run_report(self.make_index([valid, victim]))
        self.assertEqual(1, code)
        self.assertIn('1 pair(s) failed; 1 completed; 2 attempted.', report)
        self.assertIn('failed: deep downstream manifest', report)
        self.assertIn('FAILED:', stderr)

        pairs_path = self.output / 'rec_pairs.json'
        audio = self.output / 'rec_pair.wav'
        source = self.output / 'rec_pair.txt'
        audio.write_bytes(b'audio')
        source.write_text('source', encoding='utf-8')
        pairs_path.write_text(json.dumps([
            {'audio': str(audio), 'source': str(source), 'output_name': 'rec_out.zip'},
        ]), encoding='utf-8')
        def fake_worker_run(command, **_kwargs):
            Path(command[command.index('--summary-output') + 1]).write_text('{}', encoding='utf-8')
            return type('Done', (), {'returncode': 0})()

        with patch.object(self.module.subprocess, 'run', side_effect=fake_worker_run), \
                patch.object(self.module, 'get_file_identity', side_effect=[
                    {'path': str(audio), 'sha256': 'a' * 64},
                    {'path': str(source), 'sha256': 'b' * 64},
                    {'path': 'summary', 'sha256': 'c' * 64},
                ]), \
                patch.object(self.module, 'get_dataset_identity', side_effect=RecursionError('deep worker manifest')), \
                redirect_stderr(io.StringIO()):
            code = self.module.run_corpus(self.output, pairs_path, self.output, 'model.gguf', None)
        self.assertEqual(1, code)
        saved_index = json.loads((self.output / 'corpus_attempts.json').read_text(encoding='utf-8'))
        self.assertEqual('failed: deep worker manifest', saved_index['rows'][0]['status'])

        attempts = self.output / 'corpus_attempts.json'
        attempts.write_text(json.dumps(self.make_index([])), encoding='utf-8')
        stderr_main = io.StringIO()
        argv = ['corpus_run_report.py', '--repo', str(self.output), '--output-dir', str(self.output)]
        with patch.object(sys, 'argv', argv), \
                patch.object(self.module, 'save_corpus_report', side_effect=RecursionError('deep main')), \
                redirect_stderr(stderr_main):
            code = self.module.main()
        self.assertEqual(1, code)
        self.assertIn('Corpus report failed: deep main', stderr_main.getvalue())

    def test_valid_report_preserves_exact_markdown_format_and_warnings(self):
        row_ok = make_valid_completed_row(
            self.module, self.output, self.run_dir, 'clean',
            segments_total=10, segments_this_run=7, resumed_segments=3,
            dataset_seconds=45.5, llm_success=8, llm_fail=6,
            sanitize_changed=2, realign_events=11, reanchor_events=3,
            source_action={'replace': 3, 'dropped_gap': 3, 'keep': 4},
            source_cursor={'word': 90, 'total_words': 100},
        )
        row_nomatch = {'audio': 'lonely.wav', 'source': None, 'status': 'no source match'}
        code, report, stderr = self.run_report(self.make_index([row_ok, row_nomatch]))
        self.assertEqual(0, code)
        self.assertEqual('', stderr)
        expected = '\n'.join([
            '# Aggregated preparer-run report',
            '',
            f'Corpus run: {self.run_dir.name}',
            '',
            'Only this corpus attempt index is read. Counters describe the final successful annotation attempt; '
            'segment and audio totals include resumed checkpoint entries. Earlier failed retry counters are not included.',
            '',
            '| run | audio | status | segs | new/resumed | replace% | drop% | realign | re-anchor | LLM ok/fail | sanitised | dataset sec | cursor end |',
            '|---|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---|',
            f'| {self.run_dir.name} | clean.wav | completed | 10 | 7/3 | 30.0 | 30.0 | 11 | 3 | 8/6 | 2 | 45.5 | 90/100 |',
            f'| {self.run_dir.name} | lonely.wav | no source match | - | - | - | - | - | - | - | - | - | - |',
            '',
            '## Aggregate stats across completed pairs',
            '',
            '- Total segments emitted: **10**',
            '- Total dataset audio:    **46s**',
            '- Avg replace rate: **30.0%**',
            '- Avg drop rate: **30.0%**',
            '- Realign events total: **11**',
            '- Re-anchor events total: **3**',
            '- LLM failures total: **6**',
            '- LLM sanitised total: **2**',
            '- LLM ok responses: **8**',
            '',
            '## Anomalies to inspect',
            '',
            '- clean.wav: drop rate 30.0%; inspect source/audio pairing.',
            '- clean.wav: 6 LLM failures.',
            '- clean.wav: 11 realign events; inspect cursor recovery.',
            '',
            '0 pair(s) failed; 1 completed; 1 attempted.',
            '',
        ])
        self.assertEqual(expected, report)

    def test_huge_int_dataset_seconds_fails_without_overflow_error(self):
        row = make_valid_completed_row(self.module, self.output, self.run_dir, 'hugeint',
                                       dataset_seconds=10**309)
        with self.assertRaisesRegex(ValueError, 'invalid dataset duration'):
            self.module.get_annotation_metrics(row)
        code, report, stderr = self.run_report(self.make_index([row]))
        self.assertEqual(1, code)
        self.assertIn('failed: invalid dataset duration', report)
        self.assertIn('1 pair(s) failed; 0 completed; 1 attempted.', report)
        self.assertIn('FAILED:', stderr)

        # Cross-row huge durations (10**308 / 1e308) and 4300-digit integer counters must fail per row
        # instead of overflowing aggregate formatting in save_corpus_report() / main().
        good = make_valid_completed_row(self.module, self.output, self.run_dir, 'ok_agg',
                                        dataset_seconds=10.0)
        huge_a = make_valid_completed_row(self.module, self.output, self.run_dir, 'huge_a',
                                          dataset_seconds=10**308)
        huge_b = make_valid_completed_row(self.module, self.output, self.run_dir, 'huge_b',
                                          dataset_seconds=1e308)
        big_count = 6 * (10**4299)
        huge_segs = make_valid_completed_row(
            self.module, self.output, self.run_dir, 'huge_segs',
            segments_total=big_count, segments_this_run=big_count, resumed_segments=0)
        huge_ctr = make_valid_completed_row(
            self.module, self.output, self.run_dir, 'huge_ctr', llm_success=big_count)
        huge_hist = make_valid_completed_row(
            self.module, self.output, self.run_dir, 'huge_hist',
            source_action={'replace': big_count})
        huge_cur = make_valid_completed_row(
            self.module, self.output, self.run_dir, 'huge_cur',
            source_cursor={'word': big_count, 'total_words': big_count})
        code_agg, report_agg, _stderr_agg = self.run_report(
            self.make_index([good, huge_a, huge_b, huge_segs, huge_ctr, huge_hist, huge_cur]))
        self.assertEqual(1, code_agg)
        self.assertIn('6 pair(s) failed; 1 completed; 7 attempted.', report_agg)
        self.assertIn('Total dataset audio:    **10s**', report_agg)
        self.assertNotIn('infs', report_agg)

    def test_lone_surrogates_and_nul_status_write_utf8_report_safely(self):
        valid = make_valid_completed_row(self.module, self.output, self.run_dir, 'sur_ok')
        rows = [
            valid,
            {'audio': '\ud800.wav', 'status': 'no source match'},
            {'audio': 'ok.wav', 'status': 'failed: bad\ud800status\x00nul'},
            {'audio': '\ud800.wav', 'status': 'failed: boom'},
            {'audio': '..', 'status': 'no source match'},
            {'audio': '   ', 'status': 'no source match'},
        ]
        code, report, stderr = self.run_report(self.make_index(rows))
        self.assertEqual(1, code)
        self.assertIn('5 pair(s) failed; 1 completed; 3 attempted.', report)
        self.assertNotIn('\x00', report)
        self.assertIn(r'\ud800', report)
        self.assertIn(r'\ud800', stderr)
        stderr.encode('utf-8')
        # Ensure real UTF-8 main() path also writes report instead of raising UnicodeEncodeError.
        attempts = self.output / 'corpus_attempts.json'
        attempts.write_text(json.dumps(self.make_index(rows), ensure_ascii=True), encoding='utf-8')
        stderr_main = io.StringIO()
        argv = ['corpus_run_report.py', '--repo', str(self.output), '--output-dir', str(self.output)]
        with patch.object(sys, 'argv', argv), redirect_stderr(stderr_main):
            rc_main = self.module.main()
        self.assertEqual(1, rc_main)
        self.assertNotIn('Corpus report failed:', stderr_main.getvalue())
        stderr_main.getvalue().encode('utf-8')
        stderr_err = io.StringIO()
        with patch.object(sys, 'argv', argv), \
                patch.object(self.module, 'save_corpus_report', side_effect=ValueError('surrogate \ud800 error')), \
                redirect_stderr(stderr_err):
            self.assertEqual(1, self.module.main())
        stderr_err.getvalue().encode('utf-8')
        self.assertIn(r'\ud800', stderr_err.getvalue())
        self.assertIn('5 pair(s) failed; 1 completed; 3 attempted.',
                      (self.output / 'aggregated_report.md').read_text(encoding='utf-8'))
        # Only-unattempted report must exit 1 even with 0 failures.
        nomatch_rc, _nomatch_report, _nomatch_err = self.run_report(
            self.make_index([{'audio': 'only.wav', 'status': 'no source match'}]))
        self.assertEqual(1, nomatch_rc)
        # Huge non-JSON in-memory integer must not crash stderr formatting on Python 3.10.
        self.assertIsInstance(self.module._format_failed_target({'audio': 10**5000, 'status': 'failed: x'}), str)

        # Lone surrogates in pairs.json passed to run_corpus() must fail per pair instead of crashing save_index().
        pairs_sur = self.output / 'surrogate_pairs.json'
        pairs_sur.write_text(
            '[{"audio": "\\ud800.wav", "source": null},'
            ' {"audio": "\\ud800.wav"},'
            ' {"audio": "ok.wav", "source": "\\ud800.txt"},'
            ' {"audio": "kept.wav", "source": null}]',
            encoding='utf-8',
        )
        stderr_rc = io.StringIO()
        with redirect_stderr(stderr_rc):
            rc_sur = self.module.run_corpus(self.output, pairs_sur, self.output, 'model.gguf', None)
        self.assertEqual(1, rc_sur)
        stderr_rc.getvalue().encode('utf-8')
        saved_sur = json.loads((self.output / 'corpus_attempts.json').read_text(encoding='utf-8'))
        self.assertEqual(4, len(saved_sur['rows']))
        self.assertEqual('no source match', saved_sur['rows'][3]['status'])
        sur_report = (self.output / 'aggregated_report.md').read_text(encoding='utf-8')
        self.assertIn('3 pair(s) failed; 0 completed; 0 attempted.', sur_report)
        self.assertIn('kept.wav', sur_report)
        with self.assertRaisesRegex(ValueError, 'invalid --model'):
            self.module.run_corpus(self.output, pairs_sur, self.output, 'bad\ud800.gguf', None)
        with self.assertRaisesRegex(ValueError, 'invalid --fallback'):
            self.module.run_corpus(self.output, pairs_sur, self.output, 'model.gguf', 'bad\ud800.gguf')

    def test_options_reject_missing_none_and_nested_bool_or_nan(self):
        valid = make_valid_completed_row(self.module, self.output, self.run_dir, 'opt_edge')
        summary_path = Path(valid['summary_path'])
        base_doc = json.loads(summary_path.read_text(encoding='utf-8'))

        def with_doc(doc):
            summary_path.write_text(json.dumps(doc), encoding='utf-8')
            row = dict(valid)
            row['summary_identity'] = self.module.get_file_identity(summary_path)
            return row

        missing_none_doc = json.loads(json.dumps(base_doc))
        missing_none_doc['identity']['options'].pop('fallback_model')
        with self.assertRaisesRegex(ValueError, 'another invocation'):
            self.module.get_annotation_metrics(with_doc(missing_none_doc))

        nested_bool_doc = json.loads(json.dumps(base_doc))
        nested_bool_doc['identity']['options']['extra'] = [1]
        row_nested_bool = with_doc(nested_bool_doc)
        row_nested_bool['options'] = {**valid['options'], 'extra': [True]}
        with self.assertRaisesRegex(ValueError, 'another invocation'):
            self.module.get_annotation_metrics(row_nested_bool)

        row_nested_nan = with_doc(base_doc)
        row_nested_nan['options'] = {**valid['options'], 'extra': [float('nan')]}
        with self.assertRaisesRegex(ValueError, 'invalid attempt options'):
            self.module.get_annotation_metrics(row_nested_nan)

        row_nested_bad_key = with_doc(base_doc)
        row_nested_bad_key['options'] = {**valid['options'], 'extra': {1: 'v'}}
        with self.assertRaisesRegex(ValueError, 'invalid attempt options'):
            self.module.get_annotation_metrics(row_nested_bad_key)

        row_tuple_nan = with_doc(base_doc)
        row_tuple_nan['options'] = {**valid['options'], 'extra': (float('nan'),)}
        with self.assertRaisesRegex(ValueError, 'invalid attempt options'):
            self.module.get_annotation_metrics(row_tuple_nan)

        nested_dict_doc = json.loads(json.dumps(base_doc))
        nested_dict_doc['identity']['options']['extra'] = {'a': 1}
        row_nested_dict = with_doc(nested_dict_doc)
        row_nested_dict['options'] = {**valid['options'], 'extra': {'a': 1, 'b': 2}}
        with self.assertRaisesRegex(ValueError, 'another invocation'):
            self.module.get_annotation_metrics(row_nested_dict)

    def test_json_reader_rejects_symlinks_fifos_and_oversize_while_allowing_zero_ino(self):
        real_json = self.output / 'real.json'
        real_json.write_text('{"ok": true}', encoding='utf-8')

        # Windows filesystems can report st_ino == 0; never reject it.
        real_lstat = os.lstat
        real_fstat = os.fstat

        def zero_ino_stat(info):
            return os.stat_result((info.st_mode, 0, info.st_dev, info.st_nlink,
                                   info.st_uid, info.st_gid, info.st_size,
                                   info.st_atime, info.st_mtime, info.st_ctime))

        with patch.object(os, 'lstat', side_effect=lambda p: zero_ino_stat(real_lstat(p))), \
                patch.object(os, 'fstat', side_effect=lambda fd: zero_ino_stat(real_fstat(fd))):
            self.assertEqual({'ok': True}, self.module._load_json_file(real_json))

        # Exact MAX_JSON_BYTES size is accepted; MAX_JSON_BYTES + 1 is rejected via lstat before os.open.
        exact_size = len(real_json.read_bytes())
        with patch.object(self.module, 'MAX_JSON_BYTES', exact_size):
            self.assertEqual({'ok': True}, self.module._load_json_file(real_json))
        with patch.object(self.module, 'MAX_JSON_BYTES', exact_size - 1), \
                patch.object(os, 'open', side_effect=AssertionError('os.open must not run on oversize lstat')):
            with self.assertRaisesRegex(ValueError, 'maximum size'):
                self.module._load_json_file(real_json)

        # os.open must pass O_NOFOLLOW and O_NONBLOCK when the platform defines them,
        # and os.fstat(fd) must still reject a TOCTOU swap after os.lstat passes.
        seen_flags = []
        real_open = os.open

        def record_open(path, flags, *args, **kwargs):
            seen_flags.append(flags)
            return real_open(path, flags, *args, **kwargs)

        with patch.object(os, 'open', side_effect=record_open):
            self.assertEqual({'ok': True}, self.module._load_json_file(real_json))
        expected_flags = getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
        self.assertEqual(expected_flags, seen_flags[0] & expected_flags)

        fifo_stat = os.stat_result((stat.S_IFIFO | 0o600, 0, 0, 1, 0, 0, 0, 0, 0, 0))
        with patch.object(os, 'fstat', return_value=fifo_stat):
            with self.assertRaisesRegex(ValueError, 'regular file'):
                self.module._load_json_file(real_json)

        small_stat = os.stat_result((stat.S_IFREG | 0o600, 0, 0, 1, 0, 0, 2, 0, 0, 0))
        with patch.object(self.module, 'MAX_JSON_BYTES', 4), \
                patch.object(os, 'lstat', return_value=small_stat), \
                patch.object(os, 'fstat', return_value=small_stat):
            with self.assertRaisesRegex(ValueError, 'maximum size'):
                self.module._load_json_file(real_json)

        # Symlinked corpus_attempts.json and .volumes.json (direct locked call) rejected when links are permitted.
        if can_symlink():
            attempts = self.output / 'corpus_attempts.json'
            attempts.symlink_to(real_json)
            stderr_main = io.StringIO()
            argv = ['corpus_run_report.py', '--repo', str(self.output), '--output-dir', str(self.output)]
            with patch.object(sys, 'argv', argv), redirect_stderr(stderr_main):
                self.assertEqual(1, self.module.main())
            self.assertIn('regular file', stderr_main.getvalue())

            # Broken symlink at corpus_attempts.json is also rejected as non-regular.
            attempts.unlink()
            attempts.symlink_to(self.output / 'missing_attempts.json')
            stderr_broken = io.StringIO()
            with patch.object(sys, 'argv', argv), redirect_stderr(stderr_broken):
                self.assertEqual(1, self.module.main())
            self.assertIn('regular file', stderr_broken.getvalue())
            attempts.unlink()

            # Cyclic symlink loops must fail cleanly on Python 3.10 and 3.14 without uncaught RuntimeError.
            good_loop = make_valid_completed_row(self.module, self.output, self.run_dir, 'loop_ok')
            loop_a = self.run_dir / 'loop_a.summary.json'
            loop_b = self.run_dir / 'loop_b.summary.json'
            loop_a.symlink_to(loop_b)
            loop_b.symlink_to(loop_a)
            loop_row = dict(good_loop, summary_path=str(loop_a))
            rc_loop, rep_loop, _err_loop = self.run_report(self.make_index([good_loop, loop_row]))
            self.assertEqual(1, rc_loop)
            self.assertIn('1 pair(s) failed; 1 completed; 2 attempted.', rep_loop)
            self.assertIn('regular file', rep_loop)

            run_loop_a = self.output / 'annotation_reports' / 'run_loop_a'
            run_loop_b = self.output / 'annotation_reports' / 'run_loop_b'
            run_loop_a.symlink_to(run_loop_b)
            run_loop_b.symlink_to(run_loop_a)
            attempts.write_text(json.dumps({
                'version': 1, 'run_id': 'run_loop_a', 'run_dir': str(run_loop_a), 'rows': [],
            }), encoding='utf-8')
            stderr_run_loop = io.StringIO()
            with patch.object(sys, 'argv', argv), redirect_stderr(stderr_run_loop):
                self.assertEqual(1, self.module.main())
            self.assertIn('Corpus report failed:', stderr_run_loop.getvalue())

            aud_loop_a = self.output / 'aud_loop_a.wav'
            aud_loop_b = self.output / 'aud_loop_b.wav'
            aud_loop_a.symlink_to(aud_loop_b)
            aud_loop_b.symlink_to(aud_loop_a)
            src_loop = self.output / 'src_loop.txt'
            src_loop.write_text('src', encoding='utf-8')
            pairs_loop = self.output / 'pairs_loop.json'
            pairs_loop.write_text(json.dumps([
                {'audio': str(aud_loop_a), 'source': str(src_loop), 'output_name': 'loop.zip'},
                {'audio': 'after_loop.wav', 'source': None},
            ]), encoding='utf-8')
            with redirect_stderr(io.StringIO()):
                rc_pairs_loop = self.module.run_corpus(self.output, pairs_loop, self.output, 'model.gguf', None)
            self.assertEqual(1, rc_pairs_loop)
            loop_rows = json.loads((self.output / 'corpus_attempts.json').read_text(encoding='utf-8'))['rows']
            self.assertEqual(2, len(loop_rows))
            self.assertTrue(loop_rows[0]['status'].startswith('failed:'))
            self.assertEqual('no source match', loop_rows[1]['status'])

            # Cyclic symlink at audio or legacy output in a completed row also fails per row on Python 3.10/3.14.
            aud_row_loop = dict(good_loop, audio=str(aud_loop_a))
            rc_aud_loop, rep_aud_loop, _ = self.run_report(self.make_index([good_loop, aud_row_loop]))
            self.assertEqual(1, rc_aud_loop)
            self.assertIn('1 pair(s) failed; 1 completed; 2 attempted.', rep_aud_loop)
            zip_loop_a = self.output / 'zip_loop_a.zip'
            zip_loop_b = self.output / 'zip_loop_b.zip'
            zip_loop_a.symlink_to(zip_loop_b)
            zip_loop_b.symlink_to(zip_loop_a)
            with self.assertRaises(OSError):
                self.module._get_dataset_identity_locked(zip_loop_a)

            out_zip = self.output / 'symvol.zip'
            out_zip.write_bytes(b'zip')
            manifest = Path(str(out_zip) + '.volumes.json')
            manifest.symlink_to(self.output / 'missing_target.json')
            with self.assertRaisesRegex(ValueError, 'regular file'):
                self.module._get_dataset_identity_locked(out_zip)

            # Symlinked summary_path inside run_dir is rejected before hashing the target.
            sym_row = make_valid_completed_row(self.module, self.output, self.run_dir, 'sym_sum_row')
            sym_summary = self.run_dir / 'sym_regular.summary.json'
            sym_summary.symlink_to(Path(sym_row['summary_path']))
            sym_row['summary_path'] = str(sym_summary)
            with patch.object(self.module, 'get_file_identity', side_effect=AssertionError('must not hash symlink')):
                with self.assertRaisesRegex(ValueError, 'regular file'):
                    self.module.get_annotation_metrics(sym_row)

        # FIFO rejected without blocking across _load_json_file, run_corpus, and symlinked summary_path.
        if hasattr(os, 'mkfifo'):
            fifo = self.run_dir / 'pipe.json'
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, 'regular file'):
                self.module._load_json_file(fifo)
            with self.assertRaisesRegex(ValueError, 'regular file'):
                self.module.run_corpus(self.output, fifo, self.output, 'model.gguf', None)
            if can_symlink():
                sym_fifo = self.run_dir / 'sym_pipe.summary.json'
                sym_fifo.symlink_to(fifo)
                row = make_valid_completed_row(self.module, self.output, self.run_dir, 'fifo_row')
                row['summary_path'] = str(sym_fifo)
                code, report, _stderr = self.run_report(self.make_index([row]))
                self.assertEqual(1, code)
                self.assertIn('failed: JSON input must be a regular file', report)

        # Non-regular stat modes (FIFO, symlink, Windows reparse point) rejected portably.
        for bad_mode in (stat.S_IFIFO | 0o600, stat.S_IFLNK | 0o777):
            fake_stat = os.stat_result((bad_mode, 0, 0, 1, 0, 0, 0, 0, 0, 0))
            with patch.object(os, 'lstat', return_value=fake_stat):
                with self.assertRaisesRegex(ValueError, 'regular file'):
                    self.module._load_json_file(real_json)
        reparse_flag = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)
        reparse_stat = type('ReparseStat', (), {
            'st_mode': stat.S_IFREG | 0o600,
            'st_size': 10,
            'st_file_attributes': reparse_flag,
        })()
        with patch.object(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', reparse_flag, create=True), \
                patch.object(os, 'lstat', return_value=reparse_stat):
            with self.assertRaisesRegex(ValueError, 'regular file'):
                self.module._load_json_file(real_json)

    def test_json_text_depth_prescan_skips_escaped_strings_and_precedes_loads(self):
        # Escaped brackets, quotes, and backslashes inside strings do not count as nesting,
        # and long runs of escaped backslashes stay linear time.
        for payload in (
            '{"a":"' + '\\u005b' * 500 + '"}',
            '{"a":"' + '\\"' * 500 + '"}',
            '{"a":"\\"' + '[' * 101 + '"}',
            '{"a":"' + '\\\\' * 500 + '\\[' * 500 + '"}',
            '{"a":"' + '\\\\' * 200000 + '"}',
            '{"a":"\\\\\\""}',
            make_nested_json(100, 'list'),
        ):
            self.assertFalse(self.module._json_text_nesting_exceeds(payload, 100))

        # Leading closing brackets must not push depth negative to mask subsequent deep nesting.
        self.assertTrue(self.module._json_text_nesting_exceeds(']' * 10 + make_nested_json(101, 'list'), 100))

        # Deep JSON is rejected before json.loads() allocates containers (Python 3.10/3.14 parity).
        deep = self.output / 'deep_prescan.json'
        deep.write_text(make_nested_json(20000, 'list'), encoding='utf-8')
        with patch.object(self.module.json, 'loads', side_effect=AssertionError('json.loads must not run')):
            with self.assertRaisesRegex(ValueError, 'maximum depth'):
                self.module._load_json_file(deep)


class CorpusRunReportPropertyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_subject()
        cls.temp = tempfile.TemporaryDirectory()
        cls.output = Path(cls.temp.name) / 'output'
        cls.run_dir = cls.output / 'annotation_reports' / 'prop_run'
        cls.run_dir.mkdir(parents=True)
        cls.valid_row = make_valid_completed_row(
            cls.module, cls.output, cls.run_dir, 'steady',
            segments_total=6, segments_this_run=4, resumed_segments=2,
            dataset_seconds=18.0,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_properties_use_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(3, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @example(before=[[1, 2], 123, 'x', None], after=[True])
    @given(
        before=st.lists(_INVALID_ROWS, min_size=1, max_size=4),
        after=st.lists(_INVALID_ROWS, min_size=0, max_size=4),
    )
    def test_property_invalid_rows_never_crash_and_never_corrupt_valid_rows(self, before, after):
        rows = [*before, dict(self.valid_row), *after]
        index = {
            'version': 1,
            'run_id': self.run_dir.name,
            'run_dir': str(self.run_dir),
            'rows': rows,
        }
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = self.module.save_corpus_report(index, self.output)
        self.assertEqual(1, code)
        report = (self.output / 'aggregated_report.md').read_text(encoding='utf-8')
        bad_count = len(before) + len(after)
        self.assertIn('Total segments emitted: **6**', report)
        self.assertIn('Total dataset audio:    **18s**', report)
        self.assertIn(f'{bad_count} pair(s) failed; 1 completed;', report)
        table_rows = [line for line in report.splitlines() if line.startswith('| ')]
        # Header + every row in rows.
        self.assertEqual(1 + len(rows), len(table_rows))
        for line in table_rows:
            unescaped = line.replace(r'\|', '')
            self.assertEqual(14, unescaped.count('|'), line)

    @example(bad_doc=[1, 2])
    @given(
        bad_doc=st.one_of(
            _NON_DICT_ATOMS,
            st.fixed_dictionaries({'version': st.one_of(st.booleans(), st.integers().filter(lambda x: x != 1))}),
            st.fixed_dictionaries({'version': st.just(1), 'phase': st.just('annotation_complete'),
                                   'counter_scope': st.just('current_attempt'),
                                   'identity': _NON_DICT_ATOMS}),
            st.fixed_dictionaries({'version': st.just(1), 'phase': st.just('annotation_complete'),
                                   'counter_scope': st.just('current_attempt'),
                                   'identity': st.just({'audio': {}, 'source': {}, 'options': {}}),
                                   'totals': _NON_DICT_ATOMS}),
        )
    )
    def test_property_malformed_summary_documents_fail_cleanly(self, bad_doc):
        summary = self.run_dir / 'prop_bad.summary.json'
        summary.write_text(json.dumps(bad_doc), encoding='utf-8')
        row = dict(self.valid_row)
        row['summary_path'] = str(summary)
        row['summary_identity'] = self.module.get_file_identity(summary)
        with self.assertRaises(ValueError):
            self.module.get_annotation_metrics(row)

    @example(depth=101, limit=100, kind='list')
    @given(
        depth=st.integers(min_value=0, max_value=12),
        limit=st.integers(min_value=0, max_value=12),
        kind=st.sampled_from(('list', 'dict')),
    )
    def test_property_json_nesting_exceeds_matches_exact_depth(self, depth, limit, kind):
        nested = make_nested_object(depth, kind)
        self.assertEqual(depth > limit, self.module._json_nesting_exceeds(nested, limit))


if __name__ == '__main__':
    unittest.main()
