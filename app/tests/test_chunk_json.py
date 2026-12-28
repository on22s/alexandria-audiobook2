"""Keep journal recovery, editor reads and compact saves compatible with json."""
from array import array
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from hypothesis import example, given, strategies as st

import chunk_json
import chunk_status_journal as journal
from editor_word_timing import get_cached_word_timing
from json_depth import JSONDepthError, SCRIPT_MAX_JSON_DEPTH, loads_bounded
from project import ProjectManager
from tests import hypothesis_profile  # noqa: F401 - activate the shared CI profile


def _stdlib_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


_VALUES = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text() | st.floats(allow_nan=False, allow_infinity=False),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(), inner, max_size=4),
    max_leaves=12)


class ChunkJsonTests(unittest.TestCase):
    def test_imports_are_lazy_and_replay_works_without_msgspec(self):
        code = """
import builtins, sys
from unittest.mock import patch
original = builtins.__import__
def check(name, *args, **kwargs):
    if name == 'msgspec':
        raise AssertionError('imported msgspec at startup')
    return original(name, *args, **kwargs)
with patch.object(builtins, '__import__', check):
    import chunk_status_journal as journal
sys.modules['msgspec'] = None
assert journal._get_json_bytes({'uid': 'x'}) == b'{"uid":"x"}'
assert journal.ChunkStatusJournal('chunks.json', {}).get_rows_from_bytes(
    b'[{"uid":"x"}]', None) == [{'uid': 'x'}]
"""
        subprocess.run([sys.executable, '-c', code], cwd=Path(journal.__file__).parent,
                       check=True, timeout=30)

    def test_journal_uses_the_codec_only_after_the_depth_check(self):
        codec = Mock()
        codec.json.Decoder.return_value.decode.return_value = [{'uid': 'x'}]
        codec.json.encode.return_value = b'{"uid":"x"}'
        chunk_json._get_json_codec.cache_clear()
        self.addCleanup(chunk_json._get_json_codec.cache_clear)
        with patch.dict(sys.modules, {'msgspec': codec}):
            raw = b'[{"uid":"x"}]'
            self.assertEqual([{'uid': 'x'}], journal._decode_json(raw, 'snapshot'))
            self.assertEqual(b'{"uid":"x"}', journal._get_json_bytes({'uid': 'x'}))
            for depth in (SCRIPT_MAX_JSON_DEPTH + 1, 20000):
                deep = b'[' * depth + b']' * depth
                with self.assertRaisesRegex(JSONDepthError, 'journal record is too deeply nested'):
                    journal._decode_json(deep, 'journal record')
            codec.json.Decoder.return_value.decode.assert_called_once_with(raw)
            codec.json.encode.assert_called_once_with({'uid': 'x'})

    @given(_VALUES)
    @example([{'uid': 'x', 'text': '\t\r\n"\\\x00é🌙', 'id': True, 'take': 2**80}])
    @example({'changes': {'drift': [1e-7, -0.0, 1e20]}})
    def test_compact_bytes_and_decoded_types_match_the_original(self, value):
        original = _stdlib_bytes(value)
        self.assertEqual(original, journal._get_json_bytes(value))
        self.assertEqual(original, _stdlib_bytes(journal._decode_json(original, 'snapshot')))

    def test_legacy_documents_keep_python_decoding_and_errors(self):
        for raw in (b'{"id":0,"id":true,"x":-0.0}', b'[NaN, Infinity, -Infinity, 1e900]',
                    b'"\\ud800"', b'"\xed\xa0\x80"', '"\udc00"', b'"\\ud83d\\ude00"',
                    b'\xef\xbb\xbf[]', '{"text":"é"}'.encode('utf-16'), '[42]'.encode('utf-32'),
                    b'[' * SCRIPT_MAX_JSON_DEPTH + b']' * SCRIPT_MAX_JSON_DEPTH):
            with self.subTest(raw=raw):
                expected = loads_bounded(raw, max_depth=SCRIPT_MAX_JSON_DEPTH)
                self.assertEqual(json.dumps(expected), json.dumps(journal._decode_json(raw, 'snapshot')))
        for raw in (b'{"uid":', b'{}x', b'"\xff"', b'"\x00"', b'01', b'[1,]'):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError) as original:
                    json.loads(raw)
                with self.assertRaisesRegex(ValueError, '^Chunk status journal record is invalid$') as error:
                    journal._decode_json(raw, 'journal record')
                cause = error.exception.__cause__
                self.assertIs(type(cause), type(original.exception))
                self.assertEqual(str(original.exception), str(cause))

    def test_snapshot_replay_preserves_the_json_input_types(self):
        raw = b'[{"uid":"x"}]'
        decode = Mock(side_effect=lambda data: json.loads(bytes(data)))
        with patch.object(chunk_json, '_get_json_codec', return_value=(decode, None)):
            for value in (memoryview(raw), array('B', raw)):
                with self.subTest(input_type=type(value).__name__):
                    with self.assertRaises(TypeError) as original:
                        loads_bounded(value, max_depth=SCRIPT_MAX_JSON_DEPTH)
                    with self.assertRaises(TypeError) as rejected:
                        journal.ChunkStatusJournal('chunks.json', {}).get_rows_from_bytes(value, None)
                    self.assertEqual(original.exception.args, rejected.exception.args)
            decode.assert_not_called()

            self.assertEqual([{'uid': 'x'}], journal.ChunkStatusJournal(
                'chunks.json', {}).get_rows_from_bytes(bytearray(raw), None))
            decode.assert_called_once_with(bytearray(raw))

    def test_non_json_types_and_nonfinite_floats_still_fail_before_append(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'chunks.json'
            path.write_bytes(b'[{"uid":"x","status":"pending"}]')
            manager = journal.ChunkStatusJournal(path, {})
            manager.ensure_writable()
            before = manager.path.read_bytes()
            for value in (float('nan'), float('inf'), -float('inf'), b'bytes', {'set'}, 'bad\ud800'):
                with self.subTest(value=value):
                    changes = {'drift': [{'score': value}]}
                    record = {'type': 'update', 'uid': 'x', 'changes': changes, 'sequence': 1}
                    with self.assertRaises((TypeError, ValueError)) as original:
                        _stdlib_bytes(record)
                    with self.assertRaises(type(original.exception)) as rejected:
                        manager.apply_update('x', changes)
                    self.assertEqual(original.exception.args, rejected.exception.args)
                    self.assertEqual(before, manager.path.read_bytes())
                    self.assertEqual([{'uid': 'x', 'status': 'pending'}], manager.get_rows())

    def test_unusual_keys_and_cycles_use_the_original_encoder(self):
        for value in ({None: 1, False: 'a'}, {2: (True, 3)}, {'\ud800': True}):
            with self.subTest(value=value):
                if '\ud800' in value:
                    with self.assertRaises(UnicodeEncodeError):
                        journal._get_json_bytes(value)
                else:
                    self.assertEqual(_stdlib_bytes(value), journal._get_json_bytes(value))
        cycle = []
        cycle.append(cycle)
        with self.assertRaisesRegex(ValueError, 'Circular reference'):
            journal._get_json_bytes(cycle)

    def test_editor_refuses_boolean_ids_and_preserves_timing_cache_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager = ProjectManager(directory)
            path = Path(manager.chunks_path)
            path.write_bytes(b'[{"uid":"x","id":true}]')
            with self.assertRaisesRegex(ValueError, 'Saved chunk identity'):
                manager.get_saved_chunks()
            path.write_bytes(b'[{"uid":"x","id":1}]')
            self.assertEqual(1, manager.get_saved_chunks()[0]['id'])
            cache = root / 'timing.json'
            for raw, error in ((b'"\xff"', UnicodeDecodeError), (b'{"binding":', json.JSONDecodeError),
                               (b'[' * 65 + b']' * 65, JSONDepthError)):
                cache.write_bytes(raw)
                with self.assertRaises(error):
                    get_cached_word_timing(cache, {})
