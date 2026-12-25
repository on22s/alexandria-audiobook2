"""Validation, JSON safety, and valid-report parity tests for corpus_run_report.py."""
from contextlib import redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import given, strategies as st

from tests import hypothesis_profile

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
        rows = [
            {'audio': 'a\x85b.wav', 'status': 'no source match'},
            {'audio': 'c\u2028d.wav', 'status': 'failed: line\u2029break'},
        ]
        code, report, _stderr = self.run_report(self.make_index(rows))
        self.assertEqual(1, code)
        table_rows = [line for line in report.splitlines() if line.startswith('| ')]
        self.assertEqual(3, len(table_rows))
        for line in table_rows:
            self.assertEqual(14, line.replace(r'\|', '').count('|'), line)

    def test_invalid_index_headers_raise_value_error(self):
        non_dir = self.output / 'annotation_reports' / 'not_a_dir'
        non_dir.write_text('file', encoding='utf-8')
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

        # Bool vs int mismatch in options must be rejected (True == 1 in Python).
        bool_opt_doc = json.loads(json.dumps(original_doc))
        bool_opt_doc['identity']['options']['chunk_size'] = True
        row_bool_opt = write_summary_and_rehash(bool_opt_doc)
        row_bool_opt['options'] = {**valid['options'], 'chunk_size': 1}
        with self.assertRaises(ValueError):
            self.module.get_annotation_metrics(row_bool_opt)

        bad_summary_payloads = [
            ('list_top', [1, 2]),
            ('int_top', 123),
            ('null_top', None),
            ('str_top', 'x'),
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
            ('missing_cursor', {k: v for k, v in original_doc.items() if k != 'source_cursor'}),
            ('list_cursor', {**original_doc, 'source_cursor': [5, 10]}),
            ('int_cursor', {**original_doc, 'source_cursor': 5}),
            ('incomplete_cursor', {**original_doc, 'source_cursor': {'word': 5}}),
            ('bool_cursor', {**original_doc, 'source_cursor': {'word': True, 'total_words': 10}}),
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
        fake_done = type('Done', (), {'returncode': 0})()
        with patch.object(self.module.subprocess, 'run', return_value=fake_done), \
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
