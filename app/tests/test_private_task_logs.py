"""Capture worker, panel and server logs with synthetic inputs (#2872 to #2876)."""
import asyncio
import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import core
import find_nicknames
import generate_personas as personas
import elinalise_advanced_personas
import elinalise_persona_llm
import elinalise_speaker_aliases
import elinalise_voice_config
from tests.refactor_patch_helpers import patch_family
import generate_script
import lmstudio_settings
import pass_quality
from routers import editor
from tests.test_readalong_qwen import _FixtureMixin, _CaptureTasks
from tests.test_task_log_redaction import DIR_MARK, SENTENCE, make_root, run_task
from validation_reporting import get_text_fingerprint
import badigadi_artifacts
import badigadi_llm
from tests.refactor_patch_helpers import patch_family


class EditorLogs(_FixtureMixin):
    def test_edit_reports_fields_and_lengths_without_either_instruction(self):
        update = editor.ChunkUpdate(text=SENTENCE, speaker='PrivateName', instruct='PrivatePrompt', take=1)
        saved = {'instruct': 'PrivateResult', 'text': SENTENCE}
        with self.assertLogs(editor.logger, 'INFO') as log, \
             patch.object(editor, '_apply_chunk_edit', return_value=saved) as apply:
            result = asyncio.run(editor.update_chunk(7, update, 'a' * 64, 'test'))
        self.assertEqual(saved, result)
        self.assertEqual(update.model_dump(exclude_unset=True), apply.call_args.args[2])
        lines = '\n'.join(log.output)
        self.assertNotIn(SENTENCE, lines)
        self.assertNotIn('Private', lines)
        self.assertIn(f"'text': {len(SENTENCE)}", lines)
        self.assertIn('Chunk 7 updated, instruct chars=13', lines)

    def test_epub_refusal_and_exception_logs_omit_folders(self):
        for raised in (False, True):
            with self.subTest(raised=raised):
                root = self._mkdtmp()
                self._fixture(root)
                tasks = _CaptureTasks()
                editor._start_readaloud_epub(tasks, editor.ReadaloudEpubRequest(timing_mode='chunk'))
                function, args, kwargs = tasks.registered[0]
                path = str(Path(root, DIR_MARK, 'chapter.xhtml'))
                error = PermissionError(13, 'denied', path) if raised else None
                with patch.object(core, 'API_LOG_DIR', root), \
                     patch('readalong_export.build_epub_export', side_effect=error,
                           return_value=(False, 'Unreadable ' + path)):
                    function(*args, **kwargs)
                state = editor.process_state['readaloud_epub']
                self.assertEqual('failed', state['result']['status'])
                for log in ('\n'.join(state['logs']), Path(root, 'readaloud_epub-latest.log').read_text(encoding='utf-8')):
                    self.assertNotIn(DIR_MARK, log)
                    self.assertIn('PermissionError (denied)' if raised else 'Unreadable chapter.xhtml', log)
                self.doCleanups()


class ValidationLogs(unittest.TestCase):
    def capture_warning(self, findings):
        reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content='[{"n":0,"speaker":"QUILL"}]'), finish_reason='stop')], usage=None)
        client = SimpleNamespace(chat=SimpleNamespace(completions=Mock()))
        client.chat.completions.create.return_value = reply
        verdicts = iter([{'passed': False, 'findings': findings}, {'passed': True, 'findings': []}])
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(output), \
             patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(tmp, 'debug.log'))):
            generate_script.call_llm_for_entries(
                client, 'fixture', 'system', 'user', generate_script.LLMGenParams(), 'fixture.log', 'TEST',
                max_retries=1, validate_entries=lambda _: next(verdicts))
        return output.getvalue(), str(client.chat.completions.create.call_args.kwargs['messages'])

    def test_bad_indexes_never_become_speaker_labels_or_prose(self):
        for value in (SENTENCE, 'PrivateFragment', {'data': SENTENCE}, 'Broken\ud800', 18):
            with self.subTest(value=value):
                report = pass_quality.validate_attribution([{'text': 'Test'}], [{'n': value}])
                log, _ = self.capture_warning(report['findings'])
                self.assertNotIn('Zephyrine', log)
                self.assertNotIn('PrivateFragment', log)
                text = json.dumps(value) if isinstance(value, dict) else value
                shown = '18' if value == 18 else 'sha256:' + hashlib.sha256(
                    text.encode('utf-8', errors='surrogatepass')).hexdigest()[:12]
                if value != 18:
                    shown += f' chars={len(text)}'
                self.assertIn('out-of-range index n=' + shown, log)

    def test_rejected_value_is_hidden_before_its_quotes_are_hashed(self):
        value = 'PrivateStart "blue" PrivateEnd'
        unsafe = [value, 'PrivateStart, Blue', 'X' * 33]
        findings = [{'value': item, 'message': f'Tag names QUILL, not {item}.'}
                    for item in unsafe + ['ELLA']]
        findings.extend([{'message': 'First. Second.', 'value': '.'},
                         {'message': 'Wrong count.', 'value': 7}])
        log, retry = self.capture_warning([dict(item, code='speaker_contradicts_source_tag') for item in findings])
        self.assertNotIn('PrivateStart', log)
        self.assertNotIn('PrivateEnd', log)
        for item in unsafe:
            self.assertIn('not ' + get_text_fingerprint(item) + '.', log)
        self.assertIn('not ELLA.', log)
        self.assertIn('First. Second.', log)
        self.assertIn('rejected=7', log)
        self.assertIn(value, retry)


class NicknameLogs(unittest.TestCase):
    def run_worker(self, root, model='fixture'):
        script = root / 'book.json'
        script.write_text(json.dumps([{'speaker': 'QUILL', 'text': 'Hello.'}]))
        output = io.StringIO()
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, 'argv', ['find_nicknames.py', '--input', str(script),
                                '--aliases-file', str(root / 'aliases.json')]))
            for name, result in [('get_runtime_data_dir', str(root)),
                                 ('load_app_config', {'llm_mode': 'remote', 'llm_remote_ssh': 'test'}),
                                 ('get_active_llm_config', {'model_name': model, 'base_url': 'http://test.invalid'}),
                                 ('make_run_client', object()), ('ensure_cached_or_benchmarked_concurrency', 1),
                                 ('find_nicknames', ({}, {}))]:
                stack.enter_context(patch.object(find_nicknames, name, return_value=result))
            with redirect_stdout(output):
                try:
                    find_nicknames.main()
                except SystemExit:
                    pass
        return output.getvalue()

    def test_runtime_settings_hide_remote_output_and_model_paths(self):
        initial = dict(management_verified=True, management_port=1234, loaded=False, optimized=False)
        ideal = dict(initial, loaded=True, optimized=True, context_length=8192)
        for before, after, ok, expected in [(initial, initial, False, 'WARNING'),
                                            (initial, ideal, False, 'continuing'),
                                            (initial, ideal, True, 'Reloaded'),
                                            (ideal, ideal, True, 'already loaded')]:
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as tmp, \
                 patch.object(lmstudio_settings, 'get_current_status', side_effect=[before, after]), \
                 patch.object(lmstudio_settings, 'apply_remote_lmstudio_settings', return_value=(ok, SENTENCE)):
                log = self.run_worker(make_root(tmp), f'/srv/{DIR_MARK}/fixture.gguf')
                self.assertIn(expected, log)
                if not ok:
                    self.assertIn('reload_failed', log)
                self.assertIn('fixture.gguf', log)
                self.assertNotIn(DIR_MARK, log)
                self.assertNotIn(SENTENCE, log)

    def test_loader_keeps_only_first_diagnostic_line(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                find_nicknames, 'get_existing_aliases', side_effect=ValueError('Invalid file\n' + SENTENCE)):
            log = self.run_worker(make_root(tmp))
        self.assertIn('invalid alias registry: Invalid file', log)
        self.assertNotIn(SENTENCE, log)
        for control in ('\r', '\t', '\u202e'):
            with tempfile.TemporaryDirectory() as tmp, patch.object(
                    find_nicknames, 'get_existing_aliases',
                    side_effect=ValueError('Invalid file /private/name' + control + 'suffix')):
                log = self.run_worker(make_root(tmp))
            self.assertNotIn(control, log)
            self.assertNotIn('suffix', log)
            with patch.object(sys, 'argv', ['find_nicknames.py', '--input', 'bad' + control + 'file.json']), \
                 redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
                find_nicknames.main()
            self.assertIn('script not found: <redacted>', out.getvalue())


class PersonaLogs(unittest.TestCase):
    def test_persona_save_and_denial_reach_both_logs_without_private_paths(self):
        for advanced in (False, True):
            for denied in (False, True):
                with self.subTest(advanced=advanced, denied=denied), tempfile.TemporaryDirectory() as tmp:
                    root = make_root(tmp)
                    (root / 'annotated_script.json').write_text(json.dumps([{'speaker': 'ALICE', 'text': SENTENCE}]))
                    (root / 'voice_config.json').write_text('{}')
                    audio = root / 'synthetic.wav'
                    audio.write_bytes(b'preview fixture')
                    engine = Mock()
                    engine.generate_voice_design.return_value = (str(audio), SENTENCE)
                    argv = ['generate_personas.py'] + ['--advanced'] * advanced

                    def worker(engine=engine):
                        with ExitStack() as stack:
                            stack.enter_context(patch.object(sys, 'argv', argv))
                            for name, result in [('get_runtime_data_dir', str(root)), ('load_app_config', {}),
                                                 ('get_active_llm_config', {'model_name': 'fixture'}),
                                                 ('ensure_ideal_settings', (False, {'context_length': 4096}, 'fixture')),
                                                 ('make_run_client', object()), ('TTSEngine', engine)]:
                                stack.enter_context(patch.object(personas, name, return_value=result))
                            stack.enter_context(patch.object(elinalise_advanced_personas, '_discover_batch_characters', return_value=[]))
                            stack.enter_context(patch_family((elinalise_persona_llm, elinalise_advanced_personas), 'request_persona_with_evidence', return_value={
                                'description': 'Clear, warm voice.', 'ref_text': SENTENCE}))
                            if denied:
                                stack.enter_context(patch_family((personas, elinalise_voice_config), 'save_generated_voice_config',
                                    side_effect=PermissionError(13, f'denied {root}/config.json', str(root / 'voice_config.json'))))
                            try:
                                personas.main()
                            except PermissionError:
                                # The worker traceback is handled separately by the exception hook.
                                raise SystemExit(1)

                    log = run_task('persona', root, [sys.executable, *argv], worker)
                    saved = (root / 'logs/api/persona-latest.log').read_text(encoding='utf-8')
                    marker = 'Failed to save voice_config.json' if denied else 'Updated voice_config saved'
                    self.assertIn(marker, saved)
                    if denied:
                        self.assertIn('PermissionError (denied config.json)', saved)
                    self.assertGreaterEqual(log.count(marker), 2)
                    self.assertIn('preview saved for ALICE: preview.wav', log)
                    if advanced:
                        self.assertIn('reference files to: generation_', log)
                    self.assertNotIn(DIR_MARK, log)
                    self.assertNotIn(SENTENCE, log)

    def test_preview_failures_and_missing_script_hide_paths_and_provider_output(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as out:
            root = make_root(tmp)
            with patch.object(personas, 'get_runtime_data_dir', return_value=str(root)), \
                 patch.object(sys, 'argv', ['generate_personas.py']), self.assertRaises(SystemExit):
                personas.main()
            engine = Mock()
            engine.generate_voice_design.side_effect = RuntimeError(SENTENCE)
            self.assertFalse(personas._save_generated_preview(str(root), engine, {}, 'ELLA', 'warm', SENTENCE))
            engine.generate_voice_design.side_effect = None
            engine.generate_voice_design.return_value = (str(root / 'missing.wav'), SENTENCE)
            self.assertFalse(personas._save_generated_preview(str(root), engine, {}, 'ELLA', 'warm', SENTENCE))
        self.assertIn('annotated_script.json not found', out.getvalue())
        self.assertIn('Error generating voice preview for ELLA: RuntimeError', out.getvalue())
        self.assertIn('Error saving voice preview for ELLA: FileNotFoundError', out.getvalue())
        self.assertNotIn(SENTENCE, out.getvalue())
        self.assertNotIn(DIR_MARK, out.getvalue())

    def test_discovery_alias_and_compilation_errors_keep_only_error_types(self):
        script = [{'speaker': 'ELLA', 'text': SENTENCE}]
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as out, \
             patch_family((elinalise_persona_llm, elinalise_advanced_personas), 'call_llm_for_object', side_effect=RuntimeError(SENTENCE)), \
             patch.object(elinalise_advanced_personas, '_compile_persona', side_effect=RuntimeError(SENTENCE)):
            personas._resolve_aliases_batch(None, 'test', {
                'ELLA': {'sample_lines': [SENTENCE], 'narrator_context': []}}, [])
            elinalise_advanced_personas._run_advanced_speaker_generation(script, ['ELLA'], {}, {}, None, 'test',
                                                       None, tmp, SimpleNamespace(batch_size=40))
        for marker in ('Batch alias resolution failed', 'discovery batch 1 failed', 'Unhandled error for ELLA'):
            self.assertIn(marker + ': RuntimeError', out.getvalue())
        self.assertNotIn(SENTENCE, out.getvalue())

    def test_advanced_recovery_and_state_errors_omit_source_text(self):
        args = SimpleNamespace(recovered_speaker='ELLA')
        target = dict(version_id='one', gender='female', age_group='adult', state_number=1)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as out:
            with patch_family((personas, elinalise_advanced_personas), 'get_recovered_persona', side_effect=ValueError(SENTENCE)):
                elinalise_advanced_personas._run_advanced_speaker_generation([], ['ELLA'], {}, {'ELLA': {}}, None, 'test',
                                                           None, tmp, args)
            with patch.object(elinalise_advanced_personas, 'get_pending_state_targets', return_value=[target]), \
                 patch.object(elinalise_advanced_personas, 'get_persona_state_entries', return_value=[]), \
                 patch.object(elinalise_advanced_personas, '_run_advanced_speaker_generation', side_effect=ValueError(SENTENCE)):
                personas.run_advanced_persona_generation([], ['ELLA'], {}, {}, None, 'test', None,
                                                         tmp, args, state_targets={'ELLA': [target]})
        self.assertIn('Recovered persona failed for ELLA: ValueError', out.getvalue())
        self.assertIn('State persona failed for ELLA/one: ValueError', out.getvalue())
        self.assertNotIn(SENTENCE, out.getvalue())

    def test_basic_generation_integrity_and_provider_errors_omit_source_text(self):
        from tests.test_persona_batch import PersonaBatchTests
        script = [{'speaker': 'ELLA', 'text': SENTENCE}, {'speaker': 'QUILL', 'text': SENTENCE}]
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as out, \
             patch.object(personas, '_resolve_aliases_batch', return_value={'ELLA': SENTENCE}), \
             patch_family((personas, elinalise_speaker_aliases, elinalise_persona_llm), 'get_safe_alias_proposals', side_effect=[{'ELLA': SENTENCE}, {}, {}]), \
             patch_family((elinalise_persona_llm, elinalise_advanced_personas), 'request_persona_with_evidence', side_effect=[{}, RuntimeError(SENTENCE)]), \
             patch_family((personas, elinalise_persona_llm, elinalise_advanced_personas), 'validate_persona_payload', side_effect=ValueError(SENTENCE)), \
             patch_family((personas, elinalise_advanced_personas), '_save_generated_preview', return_value=True), self.assertRaises(RuntimeError):
            PersonaBatchTests().run_cli(tmp, ['--alias-check'], {}, script, object())
        self.assertIn('Batch LLM mapped', out.getvalue())
        self.assertIn('persona integrity check failed', out.getvalue())
        self.assertIn('Unhandled error for', out.getvalue())
        self.assertNotIn(SENTENCE, out.getvalue())
