"""Native checkpoint bytes, interrupted extraction, and compaction recovery."""
import ast
from contextlib import redirect_stderr, redirect_stdout
import errno
import io
import os
from pathlib import Path
import pickle
import shutil
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

from hypothesis import example, given, strategies as st
import numpy as np
import adapter_publication
from tests import hypothesis_profile
from tests import test_voice_dedup_source_cache as dedup_fixture
from tests.test_voice_analysis_cache import StopAfterSimilarity, SOURCE
import voice_analysis_cache
from voice_analysis_cache import (load_voice_analysis_pickle,
    save_voice_analysis_checkpoint, save_voice_analysis_pickle,
    compact_voice_analysis_checkpoints)

_HYPOTHESIS_SETTINGS = hypothesis_profile.ACTIVE_SETTINGS


class VoiceCheckpointShardTests(unittest.TestCase):
    def test_rebuild_and_quarantine_hide_cache_folders_and_invalid_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'Zq7Private', 'cache.pkl')
            path.parent.mkdir()
            path.write_bytes(b'broken pickle')
            save_voice_analysis_checkpoint({'first': [1]}, path)
            directory = path.with_suffix('.pkl.parts')
            for name, key in [('bad.pkl', 'Zq7Key'), ('conflict.pkl', 'first')]:
                save_voice_analysis_pickle({'nested': True, 'updates': {
                    key: {} if key == 'first' else 1}}, directory / name)
            with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                compact_voice_analysis_checkpoints(path)
            self.assertEqual({'first': [1]}, load_voice_analysis_pickle(path, {}))
            self.assertEqual(b'broken pickle', path.with_suffix('.pkl.corrupt').read_bytes())
            self.assertEqual({'bad.pkl.corrupt', 'conflict.pkl.corrupt'},
                             {p.name for p in directory.iterdir()})
            log = out.getvalue()
            self.assertIn('unreadable cache cache.pkl: UnpicklingError', log)
            self.assertIn('rebuilding', log)
            self.assertIn('invalid cache shard bad.pkl: nested update is not a mapping', log)
            self.assertIn('conflict.pkl: nested update cannot merge with the existing value', log)
            self.assertNotIn('Zq7', log + err.getvalue())

    def test_cache_read_error_keeps_disk_reason_without_exception_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'cache.pkl')
            path.write_bytes(b'cache')
            error = PermissionError(13, 'access denied', '/srv/Zq7Private/cache.pkl')
            with patch('pickle.load', side_effect=error), \
                 redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                self.assertEqual({}, load_voice_analysis_pickle(path, {}))
            self.assertIn('PermissionError (access denied)', out.getvalue())
            self.assertNotIn('Zq7Private', out.getvalue() + err.getvalue())
            self.assertTrue(path.with_suffix('.pkl.corrupt').exists())

    def fixture(self):
        fixture = dedup_fixture.VoiceDedupSourceCacheTests('test_unchanged_zip_reuses_extraction_and_preserves_cached_artifact')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        if os.environ.get('VOICE_CHECKPOINT_SOURCE'):
            source = Path(os.environ['VOICE_CHECKPOINT_SOURCE'])
            names = {'run_dedup', 'run_analyze', '_load_pickle_cache', '_atomic_pickle_dump'}
            nodes = [node for node in ast.parse(source.read_text()).body
                     if isinstance(node, ast.FunctionDef) and node.name in names]
            exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), fixture.ns)
        return fixture

    def test_actual_phases_write_linear_embedding_bytes_and_preserve_full_pickle(self):
        for phase in ('dedup', 'analyze'):
            with self.subTest(phase=phase):
                fixture = self.fixture()
                for index in range(1, 8):
                    folder = fixture.zips / f'narrator{index}'
                    folder.mkdir()
                    shutil.copy2(fixture.zip, folder / 'book.zip')
                if phase == 'analyze':
                    source = fixture.root / 'analysis_zips'
                    source.mkdir()
                    for index in range(8):
                        shutil.copy2(fixture.zip, source / f'voice{index}.zip')
                fixture.ns['extract_embedding'] = Mock(return_value=np.ones(8192))
                written = []
                original = pickle.dump
                def measure(value, handle, *args, **kwargs):
                    start = handle.tell()
                    original(value, handle, *args, **kwargs)
                    written.append(handle.tell() - start)
                with redirect_stdout(io.StringIO()), patch.object(pickle, 'dump', side_effect=measure):
                    if phase == 'dedup':
                        fixture.ns['run_dedup'](fixture.ns['fixture_model'], 'cpu', fixture.zips, fixture.output)
                    else:
                        with self.assertRaises(StopAfterSimilarity):
                            fixture.ns['run_analyze'](fixture.ns['fixture_model'], 'cpu', source, fixture.output)
                with fixture.cache.open('rb') as handle:
                    full = pickle.load(handle)
                entries = full if phase == 'dedup' else full['embeddings']
                self.assertEqual(8, len(entries))
                print(f"{phase}: serialized={sum(written)} full_cache={fixture.cache.stat().st_size} writes={len(written)}")
                self.assertLess(sum(written), fixture.cache.stat().st_size * 2.5,
                                f'{phase} rewrote cumulative data: {written}')
                self.assertFalse(list(fixture.cache.with_suffix('.pkl.parts').glob('*.pkl')))

    def test_interrupted_group_checkpoint_resumes_without_base_or_reextracting_prior_groups(self):
        fixture = self.fixture()
        source = fixture.root / 'analysis_zips'
        source.mkdir()
        for index in range(3):
            shutil.copy2(fixture.zip, source / f'voice{index}.zip')
        fixture.ns['extract_embedding'] = Mock(side_effect=[np.ones(2), np.ones(2), KeyboardInterrupt()])
        with redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            fixture.ns['run_analyze'](fixture.ns['fixture_model'], 'cpu', source, fixture.output)
        progress = load_voice_analysis_pickle(fixture.cache, {})
        self.assertEqual({'voice0', 'voice1'}, set(progress['embeddings']))
        fixture.ns['extract_embedding'] = Mock(return_value=np.ones(2))
        with redirect_stdout(io.StringIO()), self.assertRaises(StopAfterSimilarity):
            fixture.ns['run_analyze'](fixture.ns['fixture_model'], 'cpu', source, fixture.output)
        self.assertEqual(1, fixture.ns['extract_embedding'].call_count)
        with fixture.cache.open('rb') as handle:
            full = pickle.load(handle)
        self.assertEqual(3, len(full['embeddings']))

    def test_compaction_interruption_replays_latest_updates_without_mutating_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cache.pkl'
            updates = {'embeddings': {'voice': [1]}, 'identities': {'voice': 'first'}}
            save_voice_analysis_checkpoint(updates, path, nested=True)
            save_voice_analysis_checkpoint({'embeddings': {'voice': [2]}, 'identities': {'voice': 'second'}}, path, nested=True)
            original = Path.unlink
            calls = []
            def interrupt(target, *args, **kwargs):
                if target.suffix == '.pkl':
                    calls.append(target)
                    if len(calls) == 2:
                        raise OSError('interrupted cleanup')
                return original(target, *args, **kwargs)
            with patch.object(Path, 'unlink', interrupt), self.assertRaises(OSError):
                compact_voice_analysis_checkpoints(path)
            self.assertEqual([2], load_voice_analysis_pickle(path, {})['embeddings']['voice'])
            self.assertEqual([1], updates['embeddings']['voice'])
            compact_voice_analysis_checkpoints(path)
            with path.open('rb') as handle:
                self.assertEqual('second', pickle.load(handle)['identities']['voice'])

    def test_failed_shard_publication_preserves_prior_progress_and_corrupt_shard_is_quarantined(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cache.pkl'
            save_voice_analysis_checkpoint({'first': [1]}, path)
            with patch.object(pickle, 'dump', side_effect=OSError('disk failure')), self.assertRaises(OSError):
                save_voice_analysis_checkpoint({'second': [2]}, path)
            directory = path.with_suffix('.pkl.parts')
            (directory / '99999999999999999999-broken.pkl').write_bytes(b'broken pickle')
            with redirect_stdout(io.StringIO()) as output:
                progress = load_voice_analysis_pickle(path, {})
            self.assertEqual({'first': [1]}, progress)
            self.assertIn('unreadable cache', output.getvalue())
            self.assertTrue(list(directory.glob('*.corrupt')))
            self.assertFalse(list(directory.glob('*.tmp')))

    def test_downstream_readers_see_journal_only_data_and_missing_cache_still_fails(self):
        from experiments.build_unseen_holdout import volume_centroids
        from experiments.build_tight_dataset import cached_clips
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cache.pkl'
            for reader in (lambda: volume_centroids(path), lambda: cached_clips(path, {'volume'})):
                with self.assertRaises(FileNotFoundError):
                    reader()
            save_voice_analysis_checkpoint({'folder/volume': (np.array([[1., 0.], [1., 0.]]), ['one.wav', 'two.wav'])}, path)
            np.testing.assert_array_equal([1., 0.], volume_centroids(path)['volume'])
            self.assertEqual(['one.wav', 'two.wav'], cached_clips(path, {'volume'})['volume'][1])

    def test_clock_rollback_cannot_reverse_checkpoint_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cache.pkl'
            with patch('time.time_ns', side_effect=[9999, 1]):
                save_voice_analysis_checkpoint({'voice': 'first'}, path)
                save_voice_analysis_checkpoint({'voice': 'second'}, path)
            self.assertEqual('second', load_voice_analysis_pickle(path, {})['voice'])

    def test_malformed_shard_record_is_quarantined_and_valid_shards_still_merge(self):
        long_sequence = '99999999999999999990'
        malformed_records = [
            {'nested': False},
            {'nested': False, 'updates': None},
            {'nested': True, 'updates': {'embeddings': [1, 2]}},
            ['not', 'a', 'record'],
            None,
        ]
        for record in malformed_records:
            with self.subTest(record=record), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'cache.pkl'
                save_voice_analysis_checkpoint({'first': [1]}, path)
                directory = path.with_suffix('.pkl.parts')
                shard = directory / f'{long_sequence}-malformed.pkl'
                with shard.open('wb') as handle:
                    pickle.dump(record, handle)
                with redirect_stdout(io.StringIO()) as output:
                    progress = load_voice_analysis_pickle(path, {})
                self.assertEqual({'first': [1]}, progress)
                self.assertIn('invalid cache shard', output.getvalue())
                self.assertTrue(shard.with_suffix('.pkl.corrupt').exists())
                self.assertFalse(shard.exists())

    def test_compaction_preserves_a_malformed_shard_and_publishes_the_readable_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cache.pkl'
            save_voice_analysis_checkpoint({'first': [1]}, path)
            directory = path.with_suffix('.pkl.parts')
            shard = directory / '99999999999999999990-malformed.pkl'
            with shard.open('wb') as handle:
                pickle.dump({'not': 'a checkpoint record'}, handle)
            with redirect_stdout(io.StringIO()):
                compact_voice_analysis_checkpoints(path)
            self.assertEqual({'first': [1]}, load_voice_analysis_pickle(path, {}))
            self.assertTrue(shard.with_suffix('.pkl.corrupt').exists())
            self.assertFalse(shard.exists())

    def test_compaction_keeps_a_malformed_shard_whose_quarantine_rename_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cache.pkl'
            save_voice_analysis_checkpoint({'first': [1]}, path)
            directory = path.with_suffix('.pkl.parts')
            shard = directory / '99999999999999999990-malformed.pkl'
            with shard.open('wb') as handle:
                pickle.dump({'not': 'a checkpoint record'}, handle)
            original_replace = os.replace
            def fail_quarantine(source, destination):
                if str(destination).endswith('.corrupt'):
                    raise OSError('read-only parts directory')
                return original_replace(source, destination)
            with patch('os.replace', side_effect=fail_quarantine), redirect_stdout(io.StringIO()):
                compact_voice_analysis_checkpoints(path)
            self.assertTrue(shard.exists())
            self.assertFalse(list(directory.glob('*.corrupt')))
            with redirect_stdout(io.StringIO()):
                self.assertEqual({'first': [1]}, load_voice_analysis_pickle(path, {}))

    def test_compaction_keeps_a_shard_that_lands_after_the_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cache.pkl'
            save_voice_analysis_checkpoint({'first': [1]}, path)
            directory = path.with_suffix('.pkl.parts')
            late = directory / '99999999999999999991-late.pkl'
            original_save = save_voice_analysis_pickle
            def save_then_land(value, target):
                original_save(value, target)
                with late.open('wb') as handle:
                    pickle.dump({'nested': False, 'updates': {'late': [9]}}, handle)
            with patch('voice_analysis_cache.save_voice_analysis_pickle',
                       side_effect=save_then_land), redirect_stdout(io.StringIO()):
                compact_voice_analysis_checkpoints(path)
            self.assertTrue(late.exists())
            self.assertEqual({'first': [1], 'late': [9]},
                             load_voice_analysis_pickle(path, {}))

    def test_quarantine_does_not_overwrite_an_existing_corrupt_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cache.pkl'
            save_voice_analysis_checkpoint({'first': [1]}, path)
            directory = path.with_suffix('.pkl.parts')
            shard = directory / '99999999999999999990-malformed.pkl'
            preserved = shard.with_suffix('.pkl.corrupt')
            preserved.write_bytes(b'earlier evidence')
            with shard.open('wb') as handle:
                pickle.dump({'not': 'a checkpoint record'}, handle)
            with redirect_stdout(io.StringIO()):
                progress = load_voice_analysis_pickle(path, {})
            self.assertEqual({'first': [1]}, progress)
            self.assertEqual(b'earlier evidence', preserved.read_bytes())
            self.assertFalse(shard.exists())
            self.assertTrue(list(directory.glob('*.1.corrupt')))

    def test_foreign_shard_name_does_not_break_sequence_numbering(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'cache.pkl'
            save_voice_analysis_checkpoint({'first': [1]}, path)
            directory = path.with_suffix('.pkl.parts')
            (directory / '²-foreign.pkl').write_bytes(b'foreign')
            save_voice_analysis_checkpoint({'second': [2]}, path)
            with redirect_stdout(io.StringIO()):
                progress = load_voice_analysis_pickle(path, {})
            self.assertEqual({'first': [1], 'second': [2]}, progress)


_SAFE_ASCII_IDENT = st.text(
    alphabet='abcdefghijklmnopqrstuvwxyz0123456789_',
    min_size=1,
    max_size=12,
)
_SHARD_VALUE = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-1000, 1000),
    st.text(max_size=12),
    st.lists(st.integers(-10, 10), max_size=4),
)
_SHARD_UPDATES = st.dictionaries(st.text(min_size=1, max_size=8), _SHARD_VALUE, max_size=4)
_NON_DICT_BASE = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-10_000, 10_000),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=12),
    st.binary(max_size=12),
    st.lists(st.tuples(st.text(min_size=1, max_size=4), st.integers(-10, 10)), max_size=4),
    st.lists(st.integers(-10, 10), max_size=4),
    st.tuples(st.integers(-10, 10), st.text(max_size=4)),
    st.sets(st.integers(-10, 10), max_size=4),
)


@st.composite
def _safe_corrupt_pickle_bytes(draw):
    """Build corrupt pickle payloads without arbitrary GLOBAL/REDUCE callables."""
    kind = draw(st.sampled_from((
        'missing_module',
        'missing_attr',
        'unhashable_key',
        'overflow_length',
        'truncated_pickle',
        'plain_garbage',
    )))
    if kind == 'missing_module':
        mod = draw(_SAFE_ASCII_IDENT)
        attr = draw(_SAFE_ASCII_IDENT)
        return f'cno_such_aa2_mod_{mod}\n{attr}\n)R.'.encode('ascii')
    if kind == 'missing_attr':
        attr = draw(_SAFE_ASCII_IDENT)
        return f'cmath\nno_such_aa2_attr_{attr}\n.'.encode('ascii')
    if kind == 'unhashable_key':
        tail = draw(st.binary(max_size=4))
        return b'\x80\x04}]Ns.' + tail
    if kind == 'overflow_length':
        # From 2**48 on, no 64-bit system can reserve the memory: MemoryError
        # below 2**63, OverflowError or UnpicklingError above it.
        opcode = draw(st.sampled_from((b'\x95', b'\x8e', b'\x8d', b'\x96')))
        length = draw(st.integers(2 ** 48, 2 ** 64 - 1))
        return b'\x80\x05' + opcode + length.to_bytes(8, 'little') + b'.'
    if kind == 'truncated_pickle':
        sample = draw(st.dictionaries(st.text(min_size=1, max_size=6), st.integers(-50, 50), min_size=1, max_size=3))
        raw = pickle.dumps(sample)
        cut = draw(st.integers(min_value=0, max_value=len(raw) - 1))
        return raw[:cut]
    return b'not a pickle ' + draw(st.text(max_size=16)).encode('utf-8')


class VoiceCacheQuarantineAndDurabilityTests(unittest.TestCase):
    def test_unhandled_unpickle_exceptions_are_quarantined_for_base_and_shards(self):
        real_payloads = [
            ('ModuleNotFoundError', b'cno_such_aa2_mod\nMissing\n)R.'),
            ('AttributeError', b'cmath\nno_such_aa2_attr\n.'),
            ('TypeError', b'\x80\x04}]Ns.'),
            ('OverflowError', b'\x80\x04\x95\xff\xff\xff\xff\xff\xff\xff\xff.'),
            ('OverflowError', b'F1e400\n.'),
            ('MemoryError', b'\x80\x04\x95' + (2 ** 60).to_bytes(8, 'little') + b'.'),
            ('MemoryError', b'\x80\x04\x8e' + (2 ** 60).to_bytes(8, 'little') + b'.'),
            ('ZeroDivisionError', b'coperator\ntruediv\n(K\x01K\x00tR.'),
        ]
        for expected_name, payload in real_payloads:
            with self.subTest(kind='base', expected=expected_name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, 'Zq7Private', 'cache.pkl')
                path.parent.mkdir()
                path.write_bytes(payload)
                with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                    self.assertEqual({}, load_voice_analysis_pickle(path, {}))
                self.assertFalse(path.exists())
                corrupt = path.with_name('cache.pkl.corrupt')
                self.assertTrue(corrupt.exists())
                self.assertEqual(payload, corrupt.read_bytes())
                self.assertIn(f'unreadable cache cache.pkl: {expected_name}', out.getvalue())
                self.assertNotIn('Zq7Private', out.getvalue() + err.getvalue())

            with self.subTest(kind='shard', expected=expected_name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, 'Zq7Private', 'cache.pkl')
                path.parent.mkdir()
                save_voice_analysis_checkpoint({'ok': [1]}, path)
                directory = path.with_suffix('.pkl.parts')
                bad_shard = directory / '99999999999999999999-bad.pkl'
                bad_shard.write_bytes(payload)
                with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                    self.assertEqual({'ok': [1]}, load_voice_analysis_pickle(path, {}))
                self.assertFalse(bad_shard.exists())
                self.assertEqual(payload, bad_shard.with_name(bad_shard.name + '.corrupt').read_bytes())
                self.assertIn(f'unreadable cache {bad_shard.name}: {expected_name}', out.getvalue())
                self.assertNotIn('Zq7Private', out.getvalue() + err.getvalue())

        exc_cases = [
            EOFError('truncated'),
            pickle.UnpicklingError('bad opcode'),
            PermissionError(13, 'denied', '/srv/Zq7Private/cache.pkl'),
            ValueError('unsupported protocol'),
            AttributeError('missing class'),
            ImportError('broken import'),
            ModuleNotFoundError('no such mod'),
            TypeError('bad state'),
            KeyError('missing memo'),
            IndexError('empty stack'),
            RecursionError('max depth'),
            OverflowError('frame length overflow'),
            struct.error('short buffer'),
            MemoryError(),
            RuntimeError('bad array type number'),
            SystemError('bad call flags'),
            SyntaxError('bad dtype text'),
        ]
        for exc in exc_cases:
            with self.subTest(exc=type(exc).__name__), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, 'Zq7Private', 'cache.pkl')
                path.parent.mkdir()
                path.write_bytes(b'corrupt_marker')
                with patch('pickle.load', side_effect=exc), \
                     redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                    self.assertEqual({}, load_voice_analysis_pickle(path, {}))
                self.assertFalse(path.exists())
                self.assertEqual(b'corrupt_marker', path.with_name('cache.pkl.corrupt').read_bytes())
                self.assertIn('unreadable cache cache.pkl:', out.getvalue())
                self.assertNotIn('Zq7Private', out.getvalue() + err.getvalue())

    def test_non_dict_base_cache_is_quarantined_on_load_merge_and_compaction(self):
        for base_value in (42, True, 'ab', [('a', 1)], None, (1, 2)):
            expected_bytes = pickle.dumps(base_value)
            with self.subTest(mode='with_flat_shard', base=base_value), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, 'Zq7Private', 'cache.pkl')
                path.parent.mkdir()
                save_voice_analysis_pickle(base_value, path)
                save_voice_analysis_checkpoint({'k': 'v'}, path, nested=False)
                with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                    self.assertEqual({'k': 'v'}, load_voice_analysis_pickle(path, {}))
                self.assertFalse(path.exists())
                self.assertEqual(expected_bytes, path.with_name('cache.pkl.corrupt').read_bytes())
                self.assertIn('invalid cache cache.pkl: root is not a mapping', out.getvalue())
                self.assertNotIn('Zq7Private', out.getvalue() + err.getvalue())

            with self.subTest(mode='no_shard_default_none', base=base_value), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, 'cache.pkl')
                save_voice_analysis_pickle(base_value, path)
                with redirect_stdout(io.StringIO()):
                    self.assertIsNone(load_voice_analysis_pickle(path, None))
                self.assertFalse(path.exists())
                self.assertEqual(expected_bytes, path.with_name('cache.pkl.corrupt').read_bytes())

            with self.subTest(mode='compact', base=base_value), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, 'cache.pkl')
                save_voice_analysis_pickle(base_value, path)
                save_voice_analysis_checkpoint({'k': 'v'}, path, nested=False)
                with redirect_stdout(io.StringIO()):
                    compact_voice_analysis_checkpoints(path)
                self.assertEqual({'k': 'v'}, load_voice_analysis_pickle(path, {}))
                self.assertEqual(expected_bytes, path.with_name('cache.pkl.corrupt').read_bytes())
                self.assertFalse(list(path.with_suffix('.pkl.parts').glob('*.pkl')))

    def test_base_and_unreadable_shard_quarantine_preserve_existing_corrupt_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'cache.pkl')
            c0 = path.with_name('cache.pkl.corrupt')
            c1 = path.with_name('cache.pkl.1.corrupt')
            c0.write_bytes(b'first_evidence')
            c1.write_bytes(b'second_evidence')

            payloads = [
                b'cno_such_aa2_mod\nMissing\n)R.',
                b'not a pickle at all',
                pickle.dumps(42),
            ]
            for index, payload in enumerate(payloads, start=2):
                path.write_bytes(payload)
                with redirect_stdout(io.StringIO()):
                    self.assertEqual({}, load_voice_analysis_pickle(path, {}))
                self.assertFalse(path.exists())
                self.assertEqual(payload, path.with_name(f'cache.pkl.{index}.corrupt').read_bytes())
            self.assertEqual(b'first_evidence', c0.read_bytes())
            self.assertEqual(b'second_evidence', c1.read_bytes())

        # Unreadable shard also skips pre-existing .corrupt without overwriting it.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'cache.pkl')
            save_voice_analysis_checkpoint({'ok': [1]}, path)
            directory = path.with_suffix('.pkl.parts')
            shard = directory / '99999999999999999999-bad.pkl'
            preserved = shard.with_name(shard.name + '.corrupt')
            preserved.write_bytes(b'prior_shard_evidence')
            shard.write_bytes(b'cno_such_aa2_mod\nMissing\n)R.')
            with redirect_stdout(io.StringIO()):
                self.assertEqual({'ok': [1]}, load_voice_analysis_pickle(path, {}))
            self.assertEqual(b'prior_shard_evidence', preserved.read_bytes())
            self.assertEqual(b'cno_such_aa2_mod\nMissing\n)R.',
                             shard.with_name(shard.name + '.1.corrupt').read_bytes())

        # Broken symlink at .corrupt still counts as occupied and is never overwritten.
        if os.name != 'nt' and hasattr(os, 'symlink'):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, 'cache.pkl')
                broken = path.with_name('cache.pkl.corrupt')
                broken.symlink_to(Path(tmp, 'missing-target.pkl'))
                path.write_bytes(b'new_bad_payload')
                with redirect_stdout(io.StringIO()):
                    self.assertEqual({}, load_voice_analysis_pickle(path, {}))
                self.assertTrue(broken.is_symlink())
                self.assertEqual(b'new_bad_payload', path.with_name('cache.pkl.1.corrupt').read_bytes())

        # Quarantine syncs the parent directory and stays best-effort when dir fsync fails.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'cache.pkl')
            path.write_bytes(b'corrupt_sync_check')
            synced = []
            with patch.object(voice_analysis_cache, 'sync_adapter_directory',
                              side_effect=lambda d: synced.append(str(Path(d).resolve()))), \
                 redirect_stdout(io.StringIO()):
                self.assertEqual({}, load_voice_analysis_pickle(path, {}))
            self.assertEqual([str(path.parent.resolve())], synced)
            self.assertEqual(b'corrupt_sync_check', path.with_name('cache.pkl.corrupt').read_bytes())

            path.write_bytes(b'corrupt_sync_oserror')
            with patch.object(voice_analysis_cache, 'sync_adapter_directory',
                              side_effect=OSError(22, 'EINVAL')), \
                 redirect_stdout(io.StringIO()):
                self.assertEqual({}, load_voice_analysis_pickle(path, {}))
            self.assertFalse(path.exists())
            self.assertEqual(b'corrupt_sync_oserror', path.with_name('cache.pkl.1.corrupt').read_bytes())

    def test_save_and_compact_sync_directories_in_order_and_skip_dir_open_on_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'cache.pkl')
            parts_dir = path.with_suffix('.pkl.parts')
            events = []
            real_replace = os.replace
            real_unlink = Path.unlink
            real_sync = voice_analysis_cache.sync_adapter_directory

            def record_replace(src, dst):
                real_replace(src, dst)
                events.append(('replace', str(Path(dst).resolve())))

            def record_unlink(target, *args, **kwargs):
                real_unlink(target, *args, **kwargs)
                if target.suffix == '.pkl':
                    events.append(('unlink', str(target.resolve())))

            def record_sync(directory):
                real_sync(directory)
                events.append(('sync', str(Path(directory).resolve())))

            with patch('os.replace', side_effect=record_replace), \
                 patch.object(voice_analysis_cache, 'sync_adapter_directory', side_effect=record_sync):
                save_voice_analysis_pickle({'base': 1}, path)

            parent_resolved = str(path.parent.resolve())
            self.assertEqual(
                [('replace', str(path.resolve())), ('sync', parent_resolved)],
                events,
            )

            events.clear()
            with patch('os.replace', side_effect=record_replace), \
                 patch.object(voice_analysis_cache, 'sync_adapter_directory', side_effect=record_sync):
                save_voice_analysis_checkpoint({'delta': 2}, path, nested=False)
            parts_resolved = str(parts_dir.resolve())
            self.assertIn(('sync', parent_resolved), events)
            self.assertIn(('sync', parts_resolved), events)
            self.assertEqual(('sync', parts_resolved), events[-1])

            events.clear()
            with patch('os.replace', side_effect=record_replace), \
                 patch.object(Path, 'unlink', record_unlink), \
                 patch.object(voice_analysis_cache, 'sync_adapter_directory', side_effect=record_sync):
                compact_voice_analysis_checkpoints(path)

            replace_idx = events.index(('replace', str(path.resolve())))
            parent_sync_idx = events.index(('sync', parent_resolved))
            unlink_indices = [i for i, ev in enumerate(events) if ev[0] == 'unlink']
            parts_sync_idx = events.index(('sync', parts_resolved))
            self.assertEqual(1, len(unlink_indices))
            self.assertLess(replace_idx, parent_sync_idx)
            self.assertLess(parent_sync_idx, unlink_indices[0])
            self.assertLess(unlink_indices[0], parts_sync_idx)

            # Compaction with only unreadable shards skips the post-unlink .parts sync.
            bad_shard = parts_dir / '99999999999999999999-bad.pkl'
            bad_shard.write_bytes(b'cno_such_aa2_mod\nMissing\n)R.')
            events.clear()
            with patch('os.replace', side_effect=record_replace), \
                 patch.object(voice_analysis_cache, 'sync_adapter_directory', side_effect=record_sync), \
                 redirect_stdout(io.StringIO()):
                compact_voice_analysis_checkpoints(path)
            self.assertEqual(
                [
                    ('replace', str(bad_shard.with_name(bad_shard.name + '.corrupt').resolve())),
                    ('sync', parts_resolved),
                    ('replace', str(path.resolve())),
                    ('sync', parent_resolved),
                ],
                events,
            )

        # Windows safety: adapter_publication.os.name == 'nt' never calls os.open on directories.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'cache.pkl')
            fake_nt_os = SimpleNamespace(
                name='nt',
                O_RDONLY=os.O_RDONLY,
                open=Mock(side_effect=AssertionError('must not open dir on Windows')),
                fsync=Mock(side_effect=AssertionError('must not fsync dir on Windows')),
                close=Mock(side_effect=AssertionError('must not close dir on Windows')),
            )
            with patch.object(adapter_publication, 'os', fake_nt_os):
                save_voice_analysis_pickle({'a': 1}, path)
                save_voice_analysis_checkpoint({'b': 2}, path, nested=False)
                compact_voice_analysis_checkpoints(path)
                self.assertEqual({'a': 1, 'b': 2}, load_voice_analysis_pickle(path, {}))
            fake_nt_os.open.assert_not_called()

    def test_stopping_the_program_during_a_read_keeps_the_cache_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'cache.pkl')
            save_voice_analysis_pickle({'a': 1}, path)
            with patch('pickle.load', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                load_voice_analysis_pickle(path, {})
            self.assertEqual({'a': 1}, load_voice_analysis_pickle(path, {}))
            self.assertEqual([], list(Path(tmp).glob('*.corrupt')))

    def test_mount_without_directory_fsync_still_saves_and_compacts(self):
        for code in (errno.EINVAL, errno.ENOTSUP, errno.ENOSYS):
            with self.subTest(code=errno.errorcode[code]), tempfile.TemporaryDirectory() as tmp, \
                 patch.object(voice_analysis_cache, 'sync_adapter_directory',
                              side_effect=OSError(code, 'no directory fsync')):
                path = Path(tmp, 'cache.pkl')
                save_voice_analysis_pickle({'a': 1}, path)
                save_voice_analysis_checkpoint({'b': 2}, path)
                compact_voice_analysis_checkpoints(path)
                self.assertEqual({'a': 1, 'b': 2}, load_voice_analysis_pickle(path, {}))
                self.assertFalse(list(path.with_suffix('.pkl.parts').glob('*.pkl')))

    def test_disk_error_in_directory_sync_keeps_shards_that_compaction_would_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'cache.pkl')
            save_voice_analysis_checkpoint({'b': 2}, path)
            with patch.object(voice_analysis_cache, 'sync_adapter_directory',
                              side_effect=OSError(errno.EIO, 'disk error')), self.assertRaises(OSError):
                compact_voice_analysis_checkpoints(path)
            self.assertEqual(1, len(list(path.with_suffix('.pkl.parts').glob('*.pkl'))))

    def test_valid_cache_and_shards_roundtrip_without_quarantine_or_corrupt_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'cache.pkl')
            existing_corrupt = path.with_name('cache.pkl.corrupt')
            existing_corrupt.write_bytes(b'keep_old_evidence')
            save_voice_analysis_pickle({'embeddings': {'v1': [1]}, 'prosody': {'v1': 'p1'}}, path)
            save_voice_analysis_checkpoint({'embeddings': {'v2': [2]}, 'prosody': {'v2': 'p2'}}, path, nested=True)
            with redirect_stdout(io.StringIO()) as out:
                loaded = load_voice_analysis_pickle(path, {})
            self.assertEqual({'embeddings': {'v1': [1], 'v2': [2]}, 'prosody': {'v1': 'p1', 'v2': 'p2'}}, loaded)
            self.assertEqual('', out.getvalue())
            self.assertEqual(b'keep_old_evidence', existing_corrupt.read_bytes())
            self.assertEqual(['cache.pkl.corrupt'], sorted(p.name for p in Path(tmp).glob('*.corrupt')))
            compact_voice_analysis_checkpoints(path)
            self.assertEqual(loaded, load_voice_analysis_pickle(path, {}))
            self.assertFalse(list(path.with_suffix('.pkl.parts').glob('*.pkl')))

    @given(
        base_value=_NON_DICT_BASE,
        shard_updates=_SHARD_UPDATES,
        has_existing_corrupt=st.booleans(),
    )
    @example(42, {'k': 'v'}, True)
    @example([('a', 1)], {'k': 'v'}, False)
    @example('ab', {'k': 'v'}, False)
    @example(None, {'k': 'v'}, True)
    def test_property_non_dict_base_quarantines_and_merges_valid_shards(
        self, base_value, shard_updates, has_existing_corrupt,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'cache.pkl')
            expected_base_bytes = pickle.dumps(base_value)
            if has_existing_corrupt:
                path.with_name('cache.pkl.corrupt').write_bytes(b'existing_evidence')
            save_voice_analysis_pickle(base_value, path)
            save_voice_analysis_checkpoint(shard_updates, path, nested=False)
            with redirect_stdout(io.StringIO()):
                loaded = load_voice_analysis_pickle(path, {})
            self.assertEqual(shard_updates, loaded)
            self.assertFalse(path.exists())
            quarantined = path.with_name('cache.pkl.1.corrupt' if has_existing_corrupt else 'cache.pkl.corrupt')
            self.assertTrue(quarantined.exists())
            self.assertEqual(expected_base_bytes, quarantined.read_bytes())
            if has_existing_corrupt:
                self.assertEqual(b'existing_evidence', path.with_name('cache.pkl.corrupt').read_bytes())
            compact_voice_analysis_checkpoints(path)
            self.assertEqual(shard_updates, load_voice_analysis_pickle(path, {}))
            self.assertFalse(list(path.with_suffix('.pkl.parts').glob('*.pkl')))

    @given(
        corrupt_payload=_safe_corrupt_pickle_bytes(),
        shard_updates=_SHARD_UPDATES,
        has_existing_corrupt=st.booleans(),
    )
    @example(b'cno_such_aa2_mod\nMissing\n)R.', {'k': 'v'}, True)
    @example(b'cmath\nno_such_aa2_attr\n.', {}, False)
    @example(b'\x80\x04}]Ns.', {'k': 'v'}, False)
    @example(b'\x80\x04\x95\xff\xff\xff\xff\xff\xff\xff\xff.', {'k': 'v'}, False)
    @example(b'F1e400\n.', {}, True)
    @example(b'\x80\x04\x95' + (2 ** 60).to_bytes(8, 'little') + b'.', {'k': 'v'}, True)
    @example(b'not a pickle at all', {}, True)
    def test_property_corrupt_pickle_payloads_quarantine_without_crashing(
        self, corrupt_payload, shard_updates, has_existing_corrupt,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'cache.pkl')
            if has_existing_corrupt:
                path.with_name('cache.pkl.corrupt').write_bytes(b'existing_evidence')
            path.write_bytes(corrupt_payload)
            if shard_updates:
                save_voice_analysis_checkpoint(shard_updates, path, nested=False)
            with redirect_stdout(io.StringIO()):
                loaded = load_voice_analysis_pickle(path, {})
            self.assertEqual(shard_updates, loaded)
            self.assertFalse(path.exists())
            quarantined = path.with_name('cache.pkl.1.corrupt' if has_existing_corrupt else 'cache.pkl.corrupt')
            self.assertTrue(quarantined.exists())
            self.assertEqual(corrupt_payload, quarantined.read_bytes())
            if has_existing_corrupt:
                self.assertEqual(b'existing_evidence', path.with_name('cache.pkl.corrupt').read_bytes())
