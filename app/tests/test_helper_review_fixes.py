import asyncio
from contextlib import ExitStack
import base64
import json
import os
import sys
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import core
import generate_script
import lmstudio_settings as lms
from project import ProjectManager
import review_script
from routers import system
from tests.lmstudio_settings_family import LMSTUDIO_SETTINGS_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests.test_support import can_symlink
import utils

_SYMLINK_SKIP_REASON = 'symlink creation not permitted (WinError 1314 / host refusal)'


class HelperReviewTests(unittest.TestCase):
    def test_review_input_reader_refuses_aliases_nonfiles_and_oversize_claims(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'book.json'; source.write_bytes(b'[]')
            self.assertEqual(b'[]', review_script._read_review_script_bytes(source))
            symlink_available = can_symlink()
            if symlink_available:
                alias = root/'alias.json'; alias.symlink_to(source)
                with self.subTest('symlink alias'):
                    with self.assertRaisesRegex(ValueError, 'bounded regular file'):
                        review_script._read_review_script_bytes(alias)
            folder = root/'folder'; folder.mkdir()
            with self.assertRaisesRegex(ValueError, 'bounded regular file'):
                review_script._read_review_script_bytes(folder)
            before = source.stat()
            oversized = SimpleNamespace(**{
                name:getattr(before, name) for name in
                ('st_dev','st_ino','st_mtime_ns','st_ctime_ns','st_mode','st_nlink')})
            oversized.st_size = review_script.MAX_REVIEW_SCRIPT_BYTES + 1
            with patch.object(review_script.os, 'lstat', return_value=oversized):
                with self.assertRaisesRegex(ValueError, 'bounded regular file'):
                    review_script._read_review_script_bytes(source)

    def test_object_parser_rejects_other_json_shapes(self):
        for text in ('[]', '[1]', '42', 'null', '"text"'):
            self.assertIsNone(utils.extract_json_object(text))
        self.assertEqual(utils.extract_json_object('prose {"a": 1}'), {"a": 1})

    def test_long_filename_collision(self):
        self.assertNotEqual(utils.secure_filename('a' * 150 + '!'),
                            utils.secure_filename('a' * 150 + '?'))
        self.assertEqual(utils.secure_filename('short!'), 'short_')

    def test_auth_rejects_garbage_and_supports_unicode(self):
        self.assertFalse(utils.check_basic_auth('Basic dTpw!!!', 'u', 'p'))
        self.assertTrue(utils.check_basic_auth('Basic dTpw', 'u', 'p'))
        encoded = base64.b64encode('名前:秘密'.encode()).decode()
        self.assertTrue(utils.check_basic_auth('Basic ' + encoded, '名前', '秘密'))

    def test_writes_reject_invalid_parameters_without_changing_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'value.json')
            utils.atomic_json_write({'old': 1}, path)
            for retries in (0, -1):
                with self.assertRaises(ValueError):
                    utils.atomic_json_write({'new': 2}, path, retries)
            with self.assertRaises(ValueError):
                utils.atomic_json_write_pair({}, path, {}, path)
            self.assertEqual(utils.safe_load_json(path), {'old': 1})

    def test_write_syncs_content_before_replace(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'value.json')
            events = []
            replace = os.replace
            def replace_and_check(source, target):
                self.assertIn('sync', events)
                self.assertEqual(utils.safe_load_json(source), {'new': 2})
                replace(source, target)
            with patch.object(utils.os, 'fsync', side_effect=lambda fd: events.append('sync')), \
                    patch.object(utils.os, 'replace', side_effect=replace_and_check):
                utils.atomic_json_write({'new': 2}, path)
            self.assertEqual(utils.safe_load_json(path), {'new': 2})

    def test_lms_skips_malformed_entries_and_preserves_good_model(self):
        raw = json.dumps([None, 42, 'bad', {'identifier': 'model', 'contextLength': 1, 'parallel': 1}])
        status = lms._parse_lms_ps_output(raw, 'model', {'context_length': 1, 'parallel': 1})
        self.assertTrue(status['loaded'])
        self.assertTrue(status['optimized'])

    def test_failed_lms_commands_do_not_claim_available(self):
        failed = SimpleNamespace(returncode=1, stdout='[]', stderr='failed')
        with patch_family(LMSTUDIO_SETTINGS_FAMILY, 'find_lms_binary', return_value='lms'), \
                patch.object(lms.subprocess, 'run', return_value=failed):
            self.assertFalse(lms.get_lmstudio_status('model')['available'])
        with patch_family(LMSTUDIO_SETTINGS_FAMILY, '_ssh_run', return_value=failed):
            self.assertFalse(lms.get_remote_lmstudio_status('host', 'model')['available'])

    def test_eta_surfaces_every_registered_task(self):
        for task in core.process_state:
            with patch.object(system, 'process_state', {task: {'running': True}}):
                status = asyncio.run(system.get_eta_status())
                self.assertTrue(status['running'], task)
                self.assertEqual(status['task'], task)

    def test_zero_chunk_size_is_rejected_and_valid_size_preserves_text(self):
        for size in (0, -1):
            with self.assertRaises(ValueError):
                generate_script.split_into_chunk_records('abcdef', size)
        self.assertEqual(''.join(generate_script.split_into_chunks('abcdef', 3)), 'abcdef')

    def test_persisted_shapes_and_line_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'value.json')
            for value in ({'bad': 1}, None, 42):
                utils.atomic_json_write(value, path)
                self.assertEqual(core._load_manifest(path), [])
            utils.atomic_json_write([None, {'id': 'good'}], path)
            self.assertEqual(core._load_manifest(path), [{'id': 'good'}])
            utils.atomic_json_write([None, 42, {'speaker': 'A', 'text': 'hello'}], path)
            self.assertEqual(core._script_line_counts(path), {'A': 1})
            utils.atomic_json_write({'shared': [1], 'casts': 'bad', 'favorites': 42}, path)
            with patch.object(core, 'VOICE_LIBRARY_PATH', path):
                self.assertEqual(core._load_voice_library(), {'shared': {}, 'casts': {}, 'favorites': []})
        lib = {'shared': {}, 'casts': {'cast': {'members': {
            'a': {'config': {'adapter_id': 'voice'}, 'assignments': {
                'one': {'line_count': 'bad'}, 'two': {'line_count': '5'}}}}}}}
        self.assertEqual(core.get_cast_adapter_usage(lib, 'cast')['voice']['total_lines'], 5)

    def test_bad_review_checkpoint_returns_no_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'book.json')
            for value in (None, [], 42):
                utils.atomic_json_write(value, path + '.review_checkpoint.json')
                self.assertIsNone(review_script.load_checkpoint(path, 1, 10, 2, []))

    def test_review_checkpoint_rejects_other_book_and_accepts_saved_partial_output(self):
        first = [{"speaker": "A", "text": "First book"},
                 {"speaker": "A", "text": "More first book"}]
        corrected = [{"speaker": "A", "text": "First book corrected"}]
        partial_output = corrected + first[1:]
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'book.json')
            review_script.save_checkpoint(
                path, 1, 2, 1, 0, corrected, {}, corrected, [1], [],
                review_script._entries_fingerprint(first),
                review_script._entries_fingerprint(partial_output))
            self.assertIsNotNone(review_script.load_checkpoint(path, 2, 1, 0, first))
            self.assertIsNotNone(review_script.load_checkpoint(path, 2, 1, 0, partial_output))
            other_book = [{"speaker": "B", "text": "Other book"}, first[1]]
            self.assertIsNone(review_script.load_checkpoint(path, 2, 1, 0, other_book))

    def test_review_checkpoint_rejects_offset_past_original_source(self):
        entries = [{"speaker": "A", "text": "Original"}]
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "book.json")
            review_script.save_checkpoint(
                path, 1, 1, 1, 0, [], {}, None, [0], [],
                review_script._entries_fingerprint(entries), source_offsets=[2])
            self.assertIsNone(review_script.load_checkpoint(path, 1, 1, 0, entries))

    def test_review_checkpoint_accepts_source_offset_past_partial_output(self):
        source = [{"speaker": "A", "text": str(index)} for index in range(3)]
        partial_output = [{"speaker": "A", "text": "0 1 2"}]
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "book.json")
            review_script.save_checkpoint(
                path, 1, 1, 3, 0, partial_output, {}, partial_output, [1], [],
                review_script._entries_fingerprint(source),
                review_script._entries_fingerprint(partial_output),
                source_offsets=[3])
            self.assertIsNotNone(
                review_script.load_checkpoint(path, 1, 3, 0, partial_output))

    def test_incomplete_review_defers_merge_until_successful_resume(self):
        entries = [{"speaker": "NARRATOR", "text": word, "instruct": "calm"}
                   for word in ("One.", "Two.", "Three.")]
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'book.json')
            utils.atomic_json_write(entries, path)
            config = {"llm_mode": "remote", "generation": {
                "review_batch_size": 2, "merge_narrators": True}}
            calls = []

            def review(_client, _model, batch, batch_index, *_args, **_kwargs):
                calls.append(batch_index)
                if len(calls) == 2:
                    return None
                return batch

            with ExitStack() as stack:
                stack.enter_context(patch.object(sys, 'argv',
                                                 ['review_script.py', '--input', path]))
                stack.enter_context(patch.object(review_script, 'get_runtime_data_dir',
                                                 return_value=directory))
                stack.enter_context(patch.object(review_script, 'load_app_config',
                                                 return_value=config))
                stack.enter_context(patch.object(review_script, 'get_active_llm_config',
                                                 return_value={}))
                stack.enter_context(patch.object(review_script, 'ensure_ideal_settings',
                                                 return_value=(True, {}, 'ready')))
                stack.enter_context(patch.object(review_script, 'make_run_client',
                                                 return_value=object()))
                stack.enter_context(patch.object(review_script, 'ensure_cached_or_benchmarked_concurrency',
                                                 return_value=1))
                stack.enter_context(patch.object(review_script, 'get_current_status',
                                                 return_value={'loaded': False}))
                stack.enter_context(patch.object(review_script, 'get_vram_usage',
                                                 return_value=(50, 100)))
                stack.enter_context(patch.object(review_script, 'review_batch',
                                                 side_effect=review))
                review_script.main()
                self.assertEqual(entries, utils.safe_load_json(path))
                self.assertTrue(Path(path + '.review_checkpoint.json').exists())
                review_script.main()

            self.assertEqual([1, 2, 2], calls)
            self.assertEqual([{"speaker": "NARRATOR", "text": "One. Two. Three.",
                               "instruct": "calm"}], utils.safe_load_json(path))
            self.assertFalse(Path(path + '.review_checkpoint.json').exists())

    def test_bad_chunks_are_backed_up_and_regenerated(self):
        with tempfile.TemporaryDirectory() as directory:
            manager = ProjectManager(directory)
            utils.atomic_json_write([{'speaker': 'A', 'text': 'hello'}], manager.script_path)
            rejected = []
            for value in ({'bad': 1}, [None], 42):
                utils.atomic_json_write(value, manager.chunks_path)
                chunks = manager.load_chunks()
                self.assertEqual(chunks[0]['text'], 'hello')
                rejected.append(value)
                backups = [json.loads(path.read_text())
                           for path in Path(directory).glob('chunks.json.corrupt*')]
                self.assertCountEqual(rejected, backups)
                self.assertEqual({'bad': 1}, utils.safe_load_json(manager.chunks_path + '.corrupt'))
                self.assertEqual(utils.safe_load_json(manager.chunks_path), chunks)

    def test_audio_paths_reject_escape_in_loading_and_fingerprinting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'project'
            manager = ProjectManager(str(root))
            outside = Path(directory) / 'outside.wav'
            outside.touch()
            link = root / 'link.wav'
            symlink_available = can_symlink()
            if symlink_available:
                link.symlink_to(outside)
            for path in ('../outside.wav', str(outside), 'link.wav'):
                with self.subTest(path=path):
                    if path == 'link.wav' and not symlink_available:
                        self.skipTest(_SYMLINK_SKIP_REASON)
                    chunk = {'audio_path': path}
                    with patch('project._load_audio_segment') as decode:
                        self.assertEqual(([], 1), manager._load_chunks_with_audio(chunks=[chunk]))
                        decode.assert_not_called()
                    with self.assertRaises(ValueError):
                        manager._chapter_fingerprint([chunk])
            self.assertEqual(manager.get_chunk_audio_path('inside.wav'), str(root / 'inside.wav'))


class PromptFileFailureTests(unittest.TestCase):
    def test_empty_prompt_part_rejected_without_replacing_cached_pair(self):
        from prompt_loader import load_prompts_file
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'prompts.txt'
            for num_parts, text in ((2, '---SEPARATOR---'),
                                    (2, 'system---SEPARATOR--- \n\t'),
                                    (2, ' \t---SEPARATOR---user'),
                                    (3, 'system---SEPARATOR------SEPARATOR---advanced')):
                with self.subTest(text=text):
                    path.write_text(text, encoding='utf-8')
                    cache = {'mtime': -1, 'prompts': ('previous system', 'previous user')}
                    before = dict(cache)
                    with self.assertRaisesRegex(RuntimeError, 'malformed'):
                        load_prompts_file(path, num_parts, 'missing', 'malformed', cache)
                    self.assertEqual(before, {key: value for key, value in cache.items()
                                              if key not in ('malformed_version', 'malformed_hash', 'malformed_token',
                                                             'malformed_captured_at_ns')})
                    stat = path.stat()
                    self.assertEqual(((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns),
                                      utils.hashlib.sha256(path.read_bytes()).digest()),
                                     (cache['malformed_version'], cache['malformed_hash']))
            path.write_text(' system ---SEPARATOR--- user ', encoding='utf-8')
            cache = {}
            self.assertEqual(('system', 'user'), load_prompts_file(path, 2, 'missing', 'malformed', cache))
            with patch('prompt_loader.open', side_effect=AssertionError('cache should avoid read')):
                self.assertEqual(('system', 'user'), load_prompts_file(path, 2, 'missing', 'malformed', cache))

    def test_metadata_io_failure_uses_controlled_runtime_error(self):
        from prompt_loader import load_prompts_file
        for error in (PermissionError('access denied'), OSError('device offline')):
            with self.subTest(error=error), patch('prompt_loader.os.stat', side_effect=error):
                cache = {'mtime': 1, 'prompts': ('system', 'user')}
                before = dict(cache)
                with self.assertRaisesRegex(RuntimeError, 'Error reading') as caught:
                    load_prompts_file('prompts.txt', 2, 'missing', 'malformed', cache)
                self.assertIs(error, caught.exception.__cause__)
                self.assertEqual(before, cache)
        with patch('prompt_loader.os.stat', side_effect=FileNotFoundError()):
            with self.assertRaisesRegex(RuntimeError, '^missing$'):
                load_prompts_file('prompts.txt', 2, 'missing', 'malformed', {})


class ReviewReportHistoryTests(unittest.TestCase):
    def test_same_second_reports_preserve_each_runs_contents(self):
        first_stats = {'entries_before': 1, 'entries_after': 1, 'total_changes': 0}
        second_stats = {'entries_before': 2, 'entries_after': 2, 'total_changes': 0}
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(core, 'REPORTS_DIR', tmp), \
             patch.object(core.time, 'strftime', return_value='2026-09-29_21-00-00'), \
             patch.object(core, '_llm_summarize_report', return_value=None):
            first = core._write_single_review_report(first_stats)
            original = Path(first).read_bytes()
            second = core._write_single_review_report(second_stats)
            self.assertNotEqual(first, second)
            self.assertEqual(original, Path(first).read_bytes())
            self.assertIn('**1** lines to **1** lines', Path(first).read_text())
            self.assertIn('**2** lines to **2** lines', Path(second).read_text())
            self.assertEqual(2, len(list(Path(tmp).glob('review_*.md'))))
