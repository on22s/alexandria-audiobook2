"""The cast list is built in parts by default, and a saved choice still wins (#3781).

Synthetic text and stub models only. The cases cover every place that answers
"is the cast built in parts?": the config schema, the cast build, the Step 2
aliases, the command line, the routes, the batch and the Setup tab.

- Settings that never held the option mean on.
- A saved false, a request with false and the --no-... flags mean off.
- A saved cast list keeps its bytes and is not built again.
- A run that was interrupted before the default changed resumes as it started,
  if the user never saved the option.
"""
import asyncio
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import badigadi_artifacts
import badigadi_llm
import cast_list
import core
import generate_script
import ruijerd_batch_script_jobs
import three_pass_generate as worker
from cast_list import get_cast_list_path, save_cast_list
from cast_list_settings import DEFAULT_INCREMENTAL, get_cast_list_settings, is_cast_built_in_parts
from config_settings import GenerationConfig, load_app_config
from routers import script
from routers import system
from tests import test_config_save_keeps_unsent_fields as config_saves
from tests import test_incremental_cast as cast_fixtures
from tests import test_issue_2760_recovery_refusals as recovery
from tests import test_prompt_reset_defaults_js as setup_js
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.test_support import capture_script_worker_starts
from utils import atomic_json_write

STATIC = Path(__file__).resolve().parent.parent / 'static'
ALIAS_EVIDENCE = 'VALIDATED CAST ALIASES'
SWITCH = 'Incremental cast and Step 2 aliases'
UNSET = ({}, {'generation': None}, {'generation': {}}, {'generation': {'three_pass_chunk_size': 3000}})


def _get_config(**generation):
    return {'generation': generation}


class DefaultTests(unittest.TestCase):
    def get_every_answer(self, config):
        """Each reader of the switch, so that two of them can't disagree."""
        settings = worker.resolve_three_pass_generation_settings(config)
        return {'cast build': get_cast_list_settings(config)['incremental'],
                'reader': is_cast_built_in_parts(config),
                'batch': ruijerd_batch_script_jobs.resolve_cast_build_settings(config=config)['incremental'],
                'Step 2 settings': settings.get('cast_aliases', False),
                'Step 2 parameters': worker.get_three_pass_run_params(config, {}).cast_aliases,
                'Step 2 parameters from settings':
                    worker.get_three_pass_run_params(config, {}, None, settings).cast_aliases}

    def test_settings_that_never_held_the_option_mean_on(self):
        self.assertIs(True, DEFAULT_INCREMENTAL)
        self.assertIs(True, GenerationConfig().cast_list_incremental)
        for config in UNSET:
            with self.subTest(config=config):
                self.assertEqual({True}, set(self.get_every_answer(config).values()), self.get_every_answer(config))

    def test_a_saved_choice_wins_in_every_reader(self):
        for choice in (False, True):
            with self.subTest(choice=choice):
                answers = self.get_every_answer(_get_config(cast_list_incremental=choice))
                self.assertEqual({choice}, set(answers.values()), answers)
                self.assertIs(choice, GenerationConfig(cast_list_incremental=choice).cast_list_incremental)

    def test_a_call_or_request_can_turn_it_off_or_on(self):
        for saved in (*UNSET, _get_config(cast_list_incremental=True), _get_config(cast_list_incremental=False)):
            for choice in (False, True):
                with self.subTest(saved=saved, choice=choice):
                    self.assertIs(choice, get_cast_list_settings(saved, incremental=choice)['incremental'])
                    request = script.CastListBuildRequest(incremental=choice)
                    self.assertIs(choice, ruijerd_batch_script_jobs.resolve_cast_build_settings(
                        request, saved)['incremental'])

    def test_the_other_cast_controls_keep_their_defaults(self):
        self.assertEqual({'incremental': True, 'source_chars': 30000, 'max_tokens': 8000}, get_cast_list_settings({}))
        self.assertEqual((30000, 8000), (GenerationConfig().cast_list_source_chars, GenerationConfig().cast_list_max_tokens))

    def test_the_prompt_preview_shows_the_aliases_unless_told_not_to(self):
        def get_message(**options):
            return asyncio.run(system.attribution_preview(system.AttributionPreviewRequest(**options)))['user_message']
        self.assertIn(ALIAS_EVIDENCE, get_message())
        self.assertEqual(get_message(), get_message(cast_aliases=True))
        self.assertNotIn(ALIAS_EVIDENCE, get_message(cast_aliases=False))


class SavedSettingsTests(unittest.TestCase):
    def get_saved(self, generation, sent):
        """The option on disk after an older client saves only the fields it knows."""
        with tempfile.TemporaryDirectory() as directory:
            config_saves._saved_config(directory, generation)
            profile = {'base_url': 'http://localhost:1234/v1', 'api_key': 'k', 'model_name': 'm'}
            saved = config_saves.KeepUnsentFieldsTests._save(self, directory, {
                'llm': profile, 'llm_mode': 'local', 'llm_local': profile, 'tts': {'mode': 'local'},
                'generation': sent})
            self.assertEqual(saved['generation']['cast_list_incremental'],
                             is_cast_built_in_parts(load_app_config(str(Path(directory) / 'config.json'))))
            return saved['generation']['cast_list_incremental']

    def test_a_saved_choice_survives_a_save_that_does_not_send_it(self):
        self.assertIs(False, self.get_saved({'cast_list_incremental': False}, {'temperature': 0.4}))
        self.assertIs(True, self.get_saved({'cast_list_incremental': True}, {'temperature': 0.4}))

    def test_a_sent_choice_is_saved(self):
        self.assertIs(False, self.get_saved({}, {'cast_list_incremental': False}))
        self.assertIs(False, self.get_saved({'cast_list_incremental': True}, {'cast_list_incremental': False}))
        self.assertIs(True, self.get_saved({'cast_list_incremental': False}, {'cast_list_incremental': True}))

    def test_settings_without_the_option_get_the_new_default(self):
        self.assertIs(True, self.get_saved({}, {'temperature': 0.4}))

    def test_loading_a_file_keeps_false_and_adds_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            for generation, expected in (({'cast_list_incremental': False}, False), ({}, True)):
                with self.subTest(generation=generation):
                    atomic_json_write({'generation': generation}, path)
                    before = path.read_bytes()
                    loaded = load_app_config(str(path))
                    self.assertEqual(generation, loaded['generation'])
                    self.assertIs(expected, is_cast_built_in_parts(loaded))
                    self.assertEqual(before, path.read_bytes())


class CastCommandLineTests(unittest.TestCase):
    SOURCE = 'Alice, The Pilot.\n\nBob, The Cook.\n\n'

    def build(self, config, *flags):
        """-> (model requests, saved cast document) of one real command-line build."""
        with tempfile.TemporaryDirectory() as directory, \
                patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path',
                             return_value=str(Path(directory) / 'responses.log')):
            source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
            source.write_text(self.SOURCE, encoding='utf-8')
            client = cast_fixtures.Client([cast_fixtures.ALICE, cast_fixtures.BOB])
            code = cast_fixtures.IncrementalCastTests.run_main(
                self, source, out, client, '--source-chars', '20', *flags, config=config)
            self.assertEqual(0, code)
            return len(client.requests), json.loads(out.read_bytes())

    def test_no_flag_and_no_saved_choice_builds_in_parts(self):
        for config in UNSET:
            with self.subTest(config=config):
                requests, saved = self.build(config)
                self.assertEqual(2, requests)
                self.assertEqual(cast_fixtures.ALICE + cast_fixtures.BOB, saved['cast'])
                self.assertIs(True, saved['provenance']['incremental'])
                self.assertIs(True, saved['provenance']['complete'])
                self.assertEqual(2, len(saved['provenance']['windows']))

    def test_a_saved_false_or_the_flag_sends_the_whole_book_once(self):
        off = _get_config(cast_list_incremental=False)
        for config, flags in ((off, ()), ({}, ('--no-incremental',)),
                              (_get_config(cast_list_incremental=True), ('--no-incremental',))):
            with self.subTest(config=config, flags=flags):
                requests, saved = self.build(config, *flags)
                self.assertEqual(1, requests)
                self.assertIs(False, saved['provenance']['incremental'])
                self.assertNotIn('windows', saved['provenance'])
        self.assertEqual(2, self.build(off, '--incremental')[0])

    def test_the_help_text_names_the_default(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit):
            cast_list.main(['--help'])
        text = ' '.join(output.getvalue().split())
        self.assertIn('--no-incremental sends the whole book in one request (saved setting, otherwise on)', text)


class RouteTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / 'book.txt'
        self.source.write_text('A synthetic source.', encoding='utf-8')
        atomic_json_write({'input_file_path': str(self.source)}, self.root / 'state.json')
        self.cast_path = Path(get_cast_list_path(str(self.source), str(self.root)))
        for name in ('DATA_DIR', 'UPLOADS_DIR'):
            context = patch_family(SCRIPT_ROUTER_FAMILY, name, str(self.root))
            context.__enter__()
            self.addCleanup(context.__exit__, None, None, None)

    def test_a_build_request_without_a_choice_uses_the_saved_one_or_on(self):
        off, on = script.CastListBuildRequest(incremental=False), script.CastListBuildRequest(incremental=True)
        saved_off = _get_config(cast_list_incremental=False)
        for config, request, flag in (
                ({}, None, '--incremental'), ({}, script.CastListBuildRequest(), '--incremental'),
                ({}, off, '--no-incremental'), (saved_off, None, '--no-incremental'),
                (saved_off, script.CastListBuildRequest(), '--no-incremental'), (saved_off, on, '--incremental')):
            with self.subTest(config=config, request=request), \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'load_app_config', return_value=config), \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'schedule_claimed_background_task') as schedule:
                asyncio.run(script.build_cast_list_endpoint(script.BackgroundTasks(), request))
                command = schedule.call_args.args[3]
                self.assertEqual([flag], [part for part in command if part.endswith('incremental')])

    def run_batch(self, config, controls=None, *, dispatch_config=None):
        """-> the commands of one book of a batch that builds missing cast lists."""
        request = script.BatchScriptRequest(tasks=[{'filename': 'book.txt'}], build_cast_lists=True,
                                            **({'cast_list_settings': controls} if controls else {}))
        commands = []

        def run(command, *_args, **_kwargs):
            commands.append(command)
            if 'cast_list.py' in command:
                save_cast_list(str(self.cast_path), cast_fixtures.ALICE)
            return 0, None
        with patch_family(SCRIPT_ROUTER_FAMILY, 'load_app_config',
                          return_value=config if dispatch_config is None else dispatch_config), \
                patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPTS_DIR', str(self.root / 'scripts')), \
                patch_family(SCRIPT_ROUTER_FAMILY, 'get_active_reasoning_effort', return_value=None), \
                patch_family(SCRIPT_ROUTER_FAMILY, '_stream_subprocess_to_logs', side_effect=run):
            job = {**ruijerd_batch_script_jobs.get_batch_script_request_jobs(request, config)[0], 'index': 0,
                   'dispatch_context': 32768, 'build_cast_list': request.build_cast_lists}
            state = {'workers': 1, 'tasks': [{}], 'logs': [], 'cancel': False}
            script._run_claimed_batch_script_job(job, state, str(self.root / 'log'), 1)
        self.assertEqual('done', state['tasks'][0]['status'], state)
        return commands

    def test_a_batch_uses_one_choice_for_the_cast_and_for_step_2(self):
        for config, controls, build_flag, alias_flag in (
                ({}, None, '--incremental', None),
                ({}, {'source_chars': 1234}, '--incremental', None),
                ({}, {'incremental': True}, '--incremental', '--cast-aliases'),
                ({}, {'incremental': False}, '--no-incremental', '--no-cast-aliases'),
                (_get_config(cast_list_incremental=False), None, '--no-incremental', '--no-cast-aliases')):
            with self.subTest(config=config, controls=controls):
                self.cast_path.unlink(missing_ok=True)
                build, generate = self.run_batch(config, controls)
                self.assertIn(build_flag, build)
                self.assertEqual([alias_flag] if alias_flag else [],
                                 [arg for arg in generate if arg in ('--cast-aliases', '--no-cast-aliases')])

    def test_batch_refuses_a_cast_choice_saved_after_admission(self):
        for choice in (False, True):
            with self.subTest(choice=choice):
                with self.assertRaisesRegex(ValueError, 'Batch cast settings changed after preflight'):
                    self.run_batch({}, dispatch_config=_get_config(cast_list_incremental=choice))
                self.assertFalse(self.cast_path.exists())

    def test_explicit_batch_choice_survives_a_later_setup_save(self):
        build, generate = self.run_batch({}, {'incremental': True},
                                         dispatch_config=_get_config(cast_list_incremental=False))
        self.assertIn('--incremental', build)
        self.assertIn('--cast-aliases', generate)

    def test_a_saved_whole_book_cast_is_reused_and_keeps_its_bytes(self):
        provenance = {'written': '2026-12-01T00:00:00', 'incremental': False, 'attempts': 1,
                      'builder_version': cast_list.CAST_BUILDER_VERSION}
        save_cast_list(str(self.cast_path), cast_fixtures.ALICE, provenance)
        before = self.cast_path.read_bytes()
        digest = worker.load_cast(str(self.cast_path))['sha256']
        for config in (*UNSET, _get_config(cast_list_incremental=False)):
            with self.subTest(config=config):
                commands = self.run_batch(config)
                self.assertEqual(1, len(commands), 'the batch built a cast that the book already has')
                self.assertIn('--cast-file', commands[0])
                shown = script.get_current_cast_list()
                self.assertEqual(cast_fixtures.ALICE, shown['cast'])
                self.assertNotIn('built_by_older_version', shown)
                self.assertEqual(before, self.cast_path.read_bytes())
                self.assertEqual(digest, worker.load_cast(str(self.cast_path))['sha256'])


class _RunCase(recovery.RecoveryCase):
    """A real run through the routes and the worker, with a cast list for the book."""
    default_at_start = True
    generation = {}

    def setUp(self):
        self.prompts = []
        self.worker_client = self.get_recording_client
        with patch('cast_list_settings.DEFAULT_INCREMENTAL', self.default_at_start):
            super().setUp()

    def select(self, filename):
        self.cast_path = Path(get_cast_list_path(str(self.upload), str(self.root)))
        if not self.cast_path.exists():
            save_cast_list(str(self.cast_path), [{'name': 'HOLMES', 'aliases': ['THE DETECTIVE']}])
            self.cast_bytes = self.cast_path.read_bytes()
            self.set_generation(**self.generation)
        return super().select(filename)

    def get_recording_client(self):
        """Stop in Step 2, and keep the prompt it was asked with."""
        client = recovery._client(recovery._stop_in_step_2)
        create = client.chat.completions.create

        def record(**kwargs):
            self.prompts.append(json.dumps(kwargs['messages']))
            return create(**kwargs)
        client.chat.completions.create = record
        return client

    def assert_step_2(self, *, aliases):
        self.assertIn('HOLMES', self.prompts[-1])
        self.assertEqual(aliases, ALIAS_EVIDENCE in self.prompts[-1])

    def resume_worker(self):
        """Run the worker that the retry route scheduled."""
        response = self.client.post('/api/generate_script/retry', json={})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual('resuming', response.json()['status'])
        command = self.scheduled.pop()[4]
        with patch.object(sys, 'argv', [command[0]] + list(command[3:])), self.assertRaises(recovery.StoppedWorker):
            worker.main(client_factory=lambda *_args: self.worker_client())
        core._task_claims.pop('script', None)


class NewRunTests(_RunCase):
    def test_step_2_gets_the_aliases_of_a_saved_cast_that_stays_as_it_is(self):
        self.assert_step_2(aliases=True)
        self.assertEqual(self.cast_bytes, self.cast_path.read_bytes())

    def test_the_run_resumes_with_the_option_still_unset(self):
        self.cancel()
        self.resume_worker()
        self.assert_step_2(aliases=True)

    def test_turning_it_off_after_the_start_is_a_setup_change(self):
        self.cancel()
        self.set_generation(cast_list_incremental=False)
        response = self.recovery()
        self.assertEqual(409, response.status_code, response.text)
        self.assertIn(f'{SWITCH} (was on, now off)', response.json()['detail'])


class OptedOutRunTests(_RunCase):
    generation = {'cast_list_incremental': False}

    def test_step_2_gets_no_aliases_before_or_after_a_resume(self):
        self.assert_step_2(aliases=False)
        self.cancel()
        self.resume_worker()
        self.assert_step_2(aliases=False)
        self.assertEqual(self.cast_bytes, self.cast_path.read_bytes())


class RunFromBeforeTheChangeTests(_RunCase):
    """The run started while an unset option still meant off."""
    default_at_start = False

    def setUp(self):
        super().setUp()
        self.assert_step_2(aliases=False)
        self.cancel()

    def test_it_resumes_as_it_started_if_the_option_was_never_saved(self):
        before = self.run_files()
        response = self.recovery()
        self.assertEqual((200, True), (response.status_code, response.json().get('recoverable')), response.text)
        self.assertEqual(before, self.run_files())
        self.assertEqual([], self.refusals())
        self.resume_worker()
        self.assert_step_2(aliases=False)
        self.assertEqual(self.cast_bytes, self.cast_path.read_bytes())

    def test_a_saved_choice_decides_whether_it_resumes(self):
        self.set_generation(cast_list_incremental=True)
        before = self.run_files()
        for call in (self.recovery, self.retry, self.generate):
            with self.subTest(call=call.__name__):
                response = call()
                self.assertEqual(409, response.status_code, response.text)
                self.assertIn(f'{SWITCH} (was off, now on)', response.json()['detail'])
                self.assertEqual(before, self.run_files())
        self.set_generation(cast_list_incremental=False)
        self.resume_worker()
        self.assert_step_2(aliases=False)

    def test_a_different_change_still_refuses_and_names_only_that_change(self):
        self.set_generation(three_pass_chunk_size=3000)
        response = self.recovery()
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual({'settings': 'Step 1: text per request (was 50000, now 3000)'}, response.json()['message_values'])

    def test_starting_over_uses_the_new_default(self):
        with capture_script_worker_starts(lambda *_: 0) as started:
            response = self.client.post('/api/generate_script', json={'start_over': True})
        self.assertEqual(200, response.status_code, response.text)
        command = started.call_args.args[0]
        with patch.object(sys, 'argv', [command[0]] + list(command[3:])), self.assertRaises(recovery.StoppedWorker):
            worker.main(client_factory=lambda *_args: self.worker_client())
        self.assert_step_2(aliases=True)


class ResumedCastBudgetTests(_RunCase):
    default_at_start = False

    def select(self, filename):
        path = Path(get_cast_list_path(str(self.upload), str(self.root)))
        save_cast_list(str(path), [{'name': 'HOLMES', 'aliases': [
            f'THE DETECTIVE AT STATION {index}' for index in range(350)]}])
        config = json.loads(self.config.read_bytes())
        config['llm']['max_input_tokens'] = 6200
        atomic_json_write(config, self.config)
        return super().select(filename)

    def test_generate_sizes_the_saved_prompt_on_resume(self):
        self.assert_step_2(aliases=False)
        self.cancel()

        response = self.generate()
        self.assertEqual(200, response.status_code, response.text)

        self.set_generation(cast_list_incremental=True)
        response = self.generate()
        self.assertEqual(409, response.status_code, response.text)
        self.assertIn(f'{SWITCH} (was off, now on)', response.json()['detail'])


class SetupTabTests(unittest.TestCase):
    def test_the_box_is_ticked_before_any_settings_load(self):
        tag = re.search(r'<input\b[^>]*id="cast-list-incremental"[^>]*>', (STATIC / 'index.html').read_text(encoding='utf-8'))
        self.assertRegex(tag.group(0), r'\schecked>$')

    def test_loading_and_saving_keep_the_choice(self):
        code = 'const fields=' + json.dumps(setup_js.FIELDS) + ';' + setup_js.SETUP + r'''
const box=element('cast-list-incremental');const seen=[];
for(const before of [true,false]){for(const saved of [{},{cast_list_incremental:true},{cast_list_incremental:false}]){
 box.checked=before;context.applyGenerationSettings(saved);seen.push(box.checked);
}}
for(const [id,value] of Object.entries({'tts-mode':'local','tts-device':'auto','tts-language':'English'})){element(id).value=value;}
for(const id of Object.keys(fields)){element(id).value=id==='tp-segmentation'?'llm':'1';}
for(const choice of [true,false]){box.checked=choice;seen.push(context.buildConfigPayload(2).generation.cast_list_incremental);}
console.log(JSON.stringify(seen));
'''
        self.assertEqual([True, True, False, True, True, False, True, False],
                         setup_js.actions.PromptPresetTransactionTests().run_case(code))

    def test_no_language_still_says_that_it_is_off(self):
        off = {'en': 'Off by default', 'es-419': 'Desactivado por defecto', 'ja': 'オフです', 'zh-CN': '默认关闭'}
        on = {'en': 'On by default', 'es-419': 'Activado por defecto', 'ja': 'オンです', 'zh-CN': '默认开启'}
        for locale in off:
            catalog = json.loads((STATIC / 'i18n' / f'ui.{locale}.json').read_text(encoding='utf-8'))
            for key in ('setup.cast.incremental.help', 'help.field.cast-list-incremental.what'):
                with self.subTest(locale=locale, key=key):
                    self.assertNotIn(off[locale], catalog[key])
                    self.assertIn(on[locale], catalog[key])

    def test_no_language_still_calls_it_experimental(self):
        # #4634: a setting that is on by default must not read as a trial.
        words = {'en': 'experiment', 'es-419': 'experiment', 'ja': '実験|試験', 'zh-CN': '实验|试验'}
        shown = re.compile(r'setup\.(prompts\.)?cast[.-]|help\.field\.cast-|script\.batch\.build-cast$|core\.remote\.task\.cast-list$')
        for locale, word in words.items():
            catalog = json.loads((STATIC / 'i18n' / f'ui.{locale}.json').read_text(encoding='utf-8'))
            texts = {key: text for key, text in catalog.items() if shown.match(key)}
            self.assertIn('setup.cast.incremental.label', texts)
            self.assertEqual({}, {key: text for key, text in texts.items() if re.search(word, text, re.IGNORECASE)}, locale)


if __name__ == '__main__':
    unittest.main()
