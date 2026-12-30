"""Advanced persona generation in three separate parts (#4307), through the real CLI."""

import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from book_state_transaction import get_book_snapshot, get_book_snapshot_token
import elinalise_advanced_personas
import elinalise_persona_parts
import generate_personas
from elinalise_persona_parts import PersonaSteps
from speaker_traits import get_persona_state_targets
from tests.persona_parts_fixture import PersonaBook, get_book_script

BASE = ''


def get_comparable(voices):
    """The saved voices without the random folder names and the time of each run."""
    text = json.dumps(voices, sort_keys=True)
    text = re.sub(r'generation_\w+', 'generation', text)
    text = re.sub(r'(designed_voices/persona/[^/"]+/[a-z]+)_\w+/', r'\1/', text)
    text = re.sub(r'"candidate_id": "design-\w+"|"active_candidate": "design-\w+"', '"candidate"', text)
    return json.loads(re.sub(r'"saved_at": "[^"]+"', '"saved_at": ""', text).replace('"candidate"', '"candidate": 1'))


class PersonaPartsCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def get_book(self, name='book', **options):
        (self.root / name).mkdir()
        return PersonaBook(self.root / name, **options)

    def get_book_after(self, *stages, **options):
        book = self.get_book(**options)
        for stage in stages:
            code, log = book.run(stage)
            self.assertEqual(0, code, log)
        book.clear_calls()
        return book


class SeparatePartTests(PersonaPartsCase):
    def test_part_1_saves_every_persona_and_stops_before_descriptions_and_voices(self):
        book = self.get_book()
        voices = book.voices_path.read_bytes()
        code, log = book.run('personas')
        self.assertEqual(0, code, log)
        self.assertEqual(voices, book.voices_path.read_bytes())
        self.assertEqual(([], []), (book.compile_calls, book.voice_calls))
        self.assertNotIn('TTSEngine', book.setup_calls)
        self.assertFalse((book.root / 'designed_voices').exists())
        self.assertIn('Saved personas: 5 of 5. No voice was changed.', log)
        states = [target['version_id'] for target in get_persona_state_targets(book.script)['ARTHUR']]
        self.assertEqual({('ARTHUR', states[0]), ('ARTHUR', states[1]), ('NARRATOR', BASE), ('BETH', BASE), ('CARL', BASE)},
                         set(book.get_descriptions()))
        self.assertEqual({''}, set(book.get_descriptions().values()))
        for records in book.get_saved_steps().values():
            for record in records.values():
                self.assertTrue(json.loads((book.root / record['persona_ref']).read_text())['sample_lines'])

    def test_part_2_writes_the_descriptions_from_the_saved_personas_and_stops_before_voices(self):
        book = self.get_book_after('personas')
        voices = book.voices_path.read_bytes()
        code, log = book.run('descriptions')
        self.assertEqual(0, code, log)
        self.assertEqual(voices, book.voices_path.read_bytes())
        self.assertEqual(([], 5, []), (book.discovery_calls, len(book.compile_calls), book.voice_calls))
        self.assertNotIn('TTSEngine', book.setup_calls)
        self.assertFalse((book.root / 'designed_voices').exists())
        self.assertIn('Saved voice descriptions: 5 of 5. No voice was changed.', log)
        self.assertEqual('A soft voice for "Beth answers in the teen part, line 0."', book.get_descriptions()['BETH', BASE])
        self.assertEqual('Beth answers in the teen part, line 0.', book.get_saved_steps()['BETH'][BASE]['ref_text'])
        states = [target['version_id'] for target in get_persona_state_targets(book.script)['ARTHUR']]
        self.assertEqual(['A soft voice for "teen Arthur says line number 0."', 'A soft voice for "adult Arthur says line number 0."'],
                         [book.get_descriptions()['ARTHUR', state] for state in states])

    def test_part_3_makes_the_voices_of_the_saved_descriptions_without_an_llm(self):
        book = self.get_book_after('personas', 'descriptions')
        code, log = book.run('voices')
        self.assertEqual(0, code, log)
        self.assertEqual(([], []), (book.discovery_calls, book.compile_calls))
        self.assertFalse({'ensure_ideal_settings', 'make_run_client'} & set(book.setup_calls))
        self.assertEqual(5, len(book.voice_calls))
        voices = book.get_voices()
        for name, card in (('BETH', voices['BETH']), ('CARL', voices['CARL']),
                           *(('ARTHUR', version) for version in voices['ARTHUR']['versions'].values())):
            with self.subTest(name=name):
                self.assertEqual(('clone', 'generated'), (card['type'], card['persona_status']))
                self.assertTrue((book.root / card['ref_audio']).read_bytes().startswith(b'RIFF'))
                self.assertTrue((book.root / card['persona_ref']).is_file())
        self.assertEqual('A soft voice for "Carl speaks only once in this book."', voices['CARL']['description'])

    def test_the_three_parts_give_the_same_voices_and_requests_as_the_full_run(self):
        full, parts = self.get_book('full'), self.get_book('parts')
        code, log = full.run()
        self.assertEqual(0, code, log)
        for stage in ('personas', 'descriptions', 'voices'):
            code, log = parts.run(stage)
            self.assertEqual(0, code, log)
        self.assertEqual(get_comparable(full.get_voices()), get_comparable(parts.get_voices()))
        self.assertEqual(full.voice_calls, parts.voice_calls)
        self.assertEqual(full.discovery_calls, parts.discovery_calls)
        self.assertEqual(full.compile_calls, parts.compile_calls)
        self.assertEqual((5, 5, 5), (len(full.voice_calls), len(full.discovery_calls), len(full.compile_calls)))

    def test_all_is_the_default_and_the_same_as_no_option(self):
        for arguments in ((None,), ('all',)):
            book = self.get_book(name=f'book {arguments}')
            code, log = book.run(*arguments)
            self.assertEqual(0, code, log)
            self.assertEqual({'ARTHUR', 'NARRATOR', 'BETH', 'CARL'}, set(book.get_voices()))

    def test_a_voice_that_the_user_chose_after_part_1_stays_and_the_others_get_theirs(self):
        chosen = {'type': 'clone', 'ref_audio': 'clone_voices/beth.wav', 'ref_text': 'My own recording.', 'seed': '7'}
        book = self.get_book(voices={'CARL': {'type': 'builtin_lora', 'adapter_id': 'warm', 'adapter_path': 'builtin_lora/warm'}})
        before = book.voices_path.read_bytes()
        code, log = book.run('personas')
        self.assertEqual((0, before), (code, book.voices_path.read_bytes()), log)
        book.voices_path.write_text(json.dumps({**book.get_voices(), 'BETH': chosen}), encoding='utf-8')
        for stage in ('descriptions', 'voices'):
            code, log = book.run(stage, '--new-only')
            self.assertEqual(0, code, log)
        voices = book.get_voices()
        self.assertEqual(chosen, voices['BETH'])
        self.assertEqual('warm', voices['CARL']['adapter_id'])
        self.assertEqual('clone', voices['NARRATOR']['type'])
        self.assertNotIn(('BETH', BASE), [key for key, text in book.get_descriptions().items() if text])


class RefusalTests(PersonaPartsCase):
    def check_refusal(self, book, stage, *options, names, action):
        voices = book.voices_path.read_bytes()
        code, log = book.run(stage, *options)
        self.assertEqual(1, code, log)
        last = log.strip().splitlines()[-1]
        for text in (*names, action):
            self.assertIn(text, last)
        self.assertEqual(voices, book.voices_path.read_bytes())
        self.assertEqual(([], [], []), (book.discovery_calls, book.compile_calls, book.voice_calls))
        return last

    def test_part_2_without_personas_names_the_characters_and_part_1(self):
        last = self.check_refusal(self.get_book(), 'descriptions', names=('BETH', 'CARL'), action='"1. Personas"')
        self.assertIn('No saved persona for:', last)
        self.assertIn('ARTHUR · male · teen · segment 1', last)

    def test_part_2_does_nothing_when_one_persona_is_missing(self):
        book = self.get_book_after('personas')
        carl = book.root / book.get_saved_steps()['CARL'][BASE]['persona_ref']
        for damage in (carl.unlink, lambda: carl.write_text('{broken'), lambda: carl.write_text('[]')):
            damage()
            last = self.check_refusal(book, 'descriptions', names=('CARL',), action='"1. Personas"')
            self.assertNotIn('BETH', last)

    def test_part_3_without_descriptions_names_the_characters_and_part_2(self):
        for book, name in ((self.get_book(), 'nothing saved'), (self.get_book('personas only'), 'personas only')):
            with self.subTest(name):
                if name == 'personas only':
                    self.assertEqual(0, book.run('personas')[0])
                    book.clear_calls()
                last = self.check_refusal(book, 'voices', names=('BETH', 'CARL', 'ARTHUR · male · adult · segment 2'),
                                          action='"2. Voice descriptions"')
                self.assertIn('No saved voice description for:', last)

    def test_a_long_list_of_names_is_cut_short(self):
        for count, end in ((10, 'GUARD I, GUARD J. Run'), (11, 'GUARD I, GUARD J and 1 more. Run'), (13, 'GUARD J and 3 more. Run')):
            with self.subTest(count):
                script = [{'speaker': f'GUARD {chr(65 + number)}', 'text': f'Guard number {number} reports for duty.'} for number in range(count)]
                last = self.check_refusal(self.get_book(f'book {count}', script=script), 'descriptions', names=('GUARD A',), action=end)
                self.assertNotIn('GUARD K', last)

    def test_a_scope_of_one_character_needs_only_that_character(self):
        book = self.get_book()
        self.assertEqual(0, book.run('personas', '--speaker', 'CARL')[0])
        self.assertEqual(0, book.run('descriptions', '--speaker', 'CARL')[0])
        self.assertEqual(0, book.run('voices', '--speaker', 'CARL')[0])
        self.assertEqual({'CARL'}, set(book.get_voices()))
        self.check_refusal(self.get_book('other'), 'voices', '--speaker', 'CARL', names=('CARL',), action='"2. Voice')

    def test_a_state_scope_runs_the_parts_of_that_state_only(self):
        book = self.get_book()
        token = get_book_snapshot_token(get_book_snapshot(str(book.root)))
        state = get_persona_state_targets(book.script)['ARTHUR'][1]['version_id']
        for stage in ('personas', 'descriptions', 'voices'):
            code, log = book.run(stage, '--speaker', 'ARTHUR', '--state-version', state, '--book-token', token)
            self.assertEqual(0, code, log)
        self.assertEqual((1, 1, 1), (len(book.discovery_calls), len(book.compile_calls), len(book.voice_calls)))
        self.assertEqual([state], list(book.get_voices()['ARTHUR']['versions']))
        self.assertEqual([('ARTHUR', state)], list(book.get_descriptions()))

    def test_an_unknown_stage_and_options_that_do_not_fit_are_refused(self):
        book = self.get_book()
        for options in (('everything',), ('',), ('personas', '--ref-text=Hello.', '--speaker', 'BETH'),
                        ('personas', '--age-group', 'teen'), ('voices', '--recovered-speaker', 'BETH'),
                        ('descriptions', '--alias-check')):
            with self.subTest(options), patch('sys.stderr'):
                self.assertEqual(2, book.run(*options)[0])
        # `run` always adds --advanced, and --state-version implies it.
        for options in ((), ('--ref-text=Hello.', '--speaker', 'ARTHUR', '--state-version', 'state_1')):
            with self.subTest(options), patch('sys.stderr') as errors, \
                    patch('sys.argv', ['generate_personas.py', '--stage', 'personas', *options]):
                with self.assertRaises(SystemExit) as stop:
                    generate_personas.main()
                self.assertEqual(2, stop.exception.code)
                self.assertIn('--stage needs --advanced', ''.join(call.args[0] for call in errors.write.call_args_list))
        self.assertEqual([], book.setup_calls)


class EditAndRepeatTests(PersonaPartsCase):
    def get_steps(self, book):
        return PersonaSteps(str(book.root), 'fixture book', get_book_snapshot(str(book.root))['script_sha256'])

    def test_part_3_uses_the_edited_description_and_keeps_the_spoken_line(self):
        book = self.get_book_after('personas', 'descriptions')
        self.get_steps(book).save_description('BETH', None, 'A bright voice that I wrote.')
        self.assertEqual(0, book.run('voices')[0])
        self.assertIn(('A bright voice that I wrote.', 'Beth answers in the teen part, line 0.'), book.voice_calls)
        self.assertEqual('A bright voice that I wrote.', book.get_voices()['BETH']['description'])

    def test_a_character_that_part_2_could_not_describe_can_go_on_with_a_written_one(self):
        book = self.get_book_after('personas')
        def refuse_carl(client, model, system, build_prompt, parts, params, label, **options):
            if 'CARL' in label:
                raise RuntimeError('fixture LLM failure with "private book text"')
            return book._compile(client, model, system, build_prompt, parts, params, label, **options)
        code, log = book.run('descriptions', compile_text=refuse_carl)
        self.assertEqual(1, code)
        self.assertIn('Saved voice descriptions: 4 of 5.', log)
        self.assertIn('No voice descriptions for: CARL.', log.strip().splitlines()[-1])
        self.assertNotIn('private book text', log)
        self.assertEqual(['CARL'], [name for (name, _), text in book.get_descriptions().items() if not text])
        code, log = book.run('voices')
        self.assertEqual((1, []), (code, book.voice_calls))
        self.assertIn('No saved voice description for: CARL.', log)
        self.get_steps(book).save_description('CARL', None, 'A dry voice.')
        code, log = book.run('voices')
        self.assertEqual(0, code, log)
        self.assertIn(('A dry voice.', 'Carl speaks only once in this book.'), book.voice_calls)

    def test_a_character_with_an_empty_description_fails_and_the_others_are_saved(self):
        book = self.get_book_after('personas')
        make_text = elinalise_persona_parts.compile_persona_text
        def skip_carl(client, model, ref_dir, speaker, *args, **options):
            return ('', 'A line.') if speaker == 'CARL' else make_text(client, model, ref_dir, speaker, *args, **options)
        with patch.object(elinalise_persona_parts, 'compile_persona_text', side_effect=skip_carl):
            code, log = book.run('descriptions')
        self.assertEqual(1, code)
        self.assertIn('Saved voice descriptions: 4 of 5.', log)
        self.assertNotIn('Voice description saved for CARL', log)

    def test_a_character_that_the_llm_does_not_mention_keeps_the_same_lines_for_part_2(self):
        script = [{'speaker': name, 'text': f'{name.title()} says line number {number}.'} for number in range(40) for name in ('BETH', 'CARL')]
        full, parts = (self.get_book(name, script=script) for name in ('full', 'parts'))
        for book, stages in ((full, ('all',)), (parts, ('personas', 'descriptions'))):
            def forget_beth(*args, _book=book, **options):
                return {name: found for name, found in _book._discover(*args, **options).items() if name != 'BETH'}
            for stage in stages:
                code, log = book.run(stage, '--context-lines', '35', discover=forget_beth)
                self.assertEqual(0, code, log)
        self.assertEqual(full.compile_calls, parts.compile_calls)
        self.assertIn('Beth says line number 34.', dict((label, prompt) for label, _, prompt in parts.compile_calls)['PERSONA COMPILE BETH'])

    def test_a_written_description_without_any_usable_line_gets_a_plain_sentence(self):
        book = self.get_book(script=[{'speaker': 'DOT', 'text': 'Dot says \u202eone line.'}])
        self.assertEqual(0, book.run('personas')[0])
        self.get_steps(book).save_description('DOT', None, 'A tiny voice.')
        self.assertEqual(0, book.run('voices')[0])
        self.assertEqual([('A tiny voice.', 'DOT speaks in a clear, natural voice.')], book.voice_calls)

    def test_a_new_persona_drops_the_description_that_came_from_the_old_one(self):
        book = self.get_book_after('personas', 'descriptions')
        old = book.get_saved_steps()['BETH'][BASE]['persona_ref']
        self.assertEqual(0, book.run('personas', '--speaker', 'BETH')[0])
        record = book.get_saved_steps()['BETH'][BASE]
        self.assertNotEqual(old, record['persona_ref'])
        self.assertNotIn('description', record)
        self.assertTrue(book.get_descriptions()['CARL', BASE])
        code, log = book.run('voices')
        self.assertEqual((1, []), (code, book.voice_calls))
        self.assertIn('No saved voice description for: BETH.', log)

    def test_new_only_goes_on_where_a_part_stopped_and_all_makes_everything_again(self):
        book = self.get_book_after('personas')
        self.get_steps(book).save_description('BETH', None, 'My own text.')
        code, log = book.run('descriptions', '--new-only')
        self.assertEqual((0, 4), (code, len(book.compile_calls)), log)
        self.assertEqual('My own text.', book.get_descriptions()['BETH', BASE])
        for stage in ('personas', 'descriptions'):
            book.clear_calls()
            code, log = book.run(stage, '--new-only')
            self.assertEqual((0, [], []), (code, book.discovery_calls, book.compile_calls))
            self.assertIn('This part is already saved for every selected character.', log)
        code, log = book.run('descriptions')
        self.assertEqual((0, 5), (code, len(book.compile_calls)), log)
        self.assertNotEqual('My own text.', book.get_descriptions()['BETH', BASE])

    def test_part_1_with_new_only_reads_only_the_characters_without_a_persona(self):
        book = self.get_book()
        self.assertEqual(0, book.run('personas', '--speaker', 'BETH')[0])
        old = book.get_saved_steps()['BETH'][BASE]
        code, log = book.run('personas', '--new-only')
        self.assertEqual(0, code, log)
        self.assertIn('Saved personas: 4 of 4.', log)
        self.assertEqual(old, book.get_saved_steps()['BETH'][BASE])

    def test_part_1_with_new_only_leaves_out_a_state_that_has_a_voice(self):
        book = self.get_book()
        token = get_book_snapshot_token(get_book_snapshot(str(book.root)))
        first, second = (target['version_id'] for target in get_persona_state_targets(book.script)['ARTHUR'])
        self.assertEqual(0, book.run('all', '--speaker', 'ARTHUR', '--state-version', first, '--book-token', token)[0])
        book.get_steps_path().unlink()  # as when the voice comes from a version without separate parts
        self.assertEqual(0, book.run('personas', '--new-only')[0])
        self.assertEqual({second}, set(book.get_saved_steps()['ARTHUR']))

    def test_a_changed_script_ends_its_states_and_marks_the_other_personas_as_older(self):
        book = self.get_book_after('personas', 'descriptions')
        script = get_book_script()
        script[1]['text'] = 'teen Arthur says something else now.'
        book.write_script(script)
        code, log = book.run('voices')
        self.assertEqual(1, code)
        self.assertIn('No saved voice description for: ARTHUR · male · teen · segment 1.', log)
        code, log = book.run('descriptions', '--speaker', 'BETH')
        self.assertEqual(0, code)
        self.assertIn('The script changed after the persona of BETH was made.', log)
        code, log = book.run('personas', '--new-only')
        self.assertEqual(0, code)
        self.assertIn('Saved personas: 4 of 4.', log)  # the second state has the same lines as before
        code, log = book.run('descriptions', '--speaker', 'BETH')
        self.assertNotIn('The script changed after', log)

    def test_the_same_characters_in_another_book_have_nothing_saved(self):
        book = self.get_book_after('personas', 'descriptions')
        (book.root / 'state.json').write_text(json.dumps({'active_book_id': 'second book'}), encoding='utf-8')
        code, log = book.run('voices')
        self.assertEqual((1, []), (code, book.voice_calls))
        self.assertIn('No saved voice description for:', log)


class FailureTests(PersonaPartsCase):
    def test_part_1_without_an_llm_answer_fails_and_keeps_what_was_saved(self):
        book = self.get_book_after('personas', 'descriptions')
        saved = book.get_steps_path().read_bytes()
        for answer in ({}, ConnectionError('fixture server is gone')):
            with self.subTest(answer=answer):
                code, log = book.run('personas', discover=[answer] * 5)
                self.assertEqual(1, code)
                self.assertIn('Saved personas: 0 of 5.', log)
                self.assertIn('No personas for: ARTHUR · male · teen · segment 1', log.strip().splitlines()[-1])
                self.assertEqual(saved, book.get_steps_path().read_bytes())

    def test_part_1_goes_on_when_only_some_batches_have_no_answer(self):
        book = self.get_book()
        answers = iter([True, True, False, False, True])
        def discover(*args, **options):
            return book._discover(*args, **options) if next(answers) else {}
        code, log = book.run('personas', discover=discover)
        self.assertEqual(0, code, log)
        self.assertEqual(5, len(book.get_descriptions()))

    def test_part_1_reports_a_disk_error_without_a_path(self):
        book = self.get_book()
        with patch.object(elinalise_persona_parts, 'atomic_json_write', side_effect=OSError(28, 'No space left on device', str(book.root))):
            code, log = book.run('personas')
        self.assertEqual(1, code)
        self.assertIn('Personas failed for NARRATOR, BETH, CARL: OSError (No space left on device)', log)
        self.assertNotIn(str(book.root), log)

    def test_a_failed_voice_leaves_the_card_without_a_voice_and_can_be_tried_again(self):
        book = self.get_book_after('personas', 'descriptions')
        def fail_beth(description, sample_text):
            if sample_text.startswith('Beth') or 'adult Arthur' in sample_text:
                raise RuntimeError('fixture voice failure')
            return book._design(description, sample_text)
        code, log = book.run('voices', design=fail_beth)
        self.assertEqual(1, code)
        self.assertRegex(log, r'Persona generation failed for: ARTHUR/state_\w+, BETH')
        voices = book.get_voices()
        self.assertNotIn('BETH', voices)
        self.assertEqual(1, len(voices['ARTHUR']['versions']))
        book.clear_calls()
        code, log = book.run('voices', '--new-only')
        self.assertEqual(0, code, log)
        self.assertEqual(['adult Arthur says line number 0.', 'Beth answers in the teen part, line 0.'],
                         [line for _, line in book.voice_calls])
        self.assertEqual('clone', book.get_voices()['BETH']['type'])

    def test_a_failed_voice_keeps_the_voice_that_the_character_has(self):
        own = {'type': 'clone', 'ref_audio': 'clone_voices/beth.wav', 'ref_text': 'My own recording.', 'seed': '7'}
        book = self.get_book_after('personas', 'descriptions', voices={'BETH': own})
        def fail_beth(description, sample_text):
            return 1 / 0 if sample_text.startswith('Beth') else book._design(description, sample_text)
        code, _log = book.run('voices', design=fail_beth)
        self.assertEqual((1, own), (code, book.get_voices()['BETH']))
        self.assertEqual('clone', book.get_voices()['CARL']['type'])

    def test_part_3_skips_a_damaged_voice_card_and_keeps_the_other_voices(self):
        book = self.get_book_after('personas', 'descriptions', voices={'CARL': 'damaged'})
        code, log = book.run('voices')
        self.assertEqual(1, code)
        self.assertIn('Skipping damaged voice entry for CARL: expected object, got str', log)
        self.assertEqual('damaged', book.get_voices()['CARL'])
        self.assertEqual('clone', book.get_voices()['BETH']['type'])

    def get_changing_answer(self, book, change, answer):
        """`answer`, which first changes what is saved for CARL, the last character of the run."""
        def change_first(*args, **options):
            characters = book.get_saved_steps()
            if 'CARL' in characters:
                change(characters)
                book.get_steps_path().write_text(json.dumps({'version': 1, 'characters': characters}), encoding='utf-8')
            return answer(*args, **options)
        return change_first

    def test_a_result_that_disappears_during_a_run_fails_only_its_character(self):
        def drop_record(characters):
            del characters['CARL']
        def drop_text(characters):
            characters['CARL']['']['description'] = ''
        for stage, change, message in (
                ('descriptions', drop_record, 'Voice description failed for CARL: missing saved persona'),
                ('voices', drop_record, 'Voice generation failed for CARL: missing saved voice description'),
                ('voices', drop_text, 'Voice generation failed for CARL: missing saved voice description')):
            with self.subTest(stage=stage, change=change.__name__):
                book = self.get_book_after(*{'descriptions': ['personas'], 'voices': ['personas', 'descriptions']}[stage],
                                           name=f'{stage} {change.__name__}')
                option, answer = {'descriptions': ('compile_text', book._compile), 'voices': ('design', book._design)}[stage]
                code, log = book.run(stage, **{option: self.get_changing_answer(book, change, answer)})
                self.assertEqual(1, code)
                self.assertIn(message, log)
                self.assertEqual(4, len(book.compile_calls if stage == 'descriptions' else book.voice_calls))

    def get_failing_save(self, save, error):
        """`save`, which fails for BETH, or for the batch that BETH is in."""
        def fail_beth(*args, **options):
            if 'BETH' in args or ['NARRATOR', 'BETH', 'CARL'] in args:
                raise error
            return save(*args, **options)
        return fail_beth

    def test_an_error_of_one_character_is_reported_and_does_not_end_the_part(self):
        for stage, owner, name, message in (
                ('personas', PersonaSteps, 'save_personas', 'Personas failed for NARRATOR, BETH, CARL: '),
                ('descriptions', PersonaSteps, 'save_description', 'Voice description failed for BETH: '),
                ('voices', elinalise_advanced_personas, 'save_persona_voice', 'Unhandled error for BETH: ')):
            book = self.get_book_after(*{'personas': [], 'descriptions': ['personas'], 'voices': ['personas', 'descriptions']}[stage],
                                       name=stage)
            for error in (OSError('fixture'), KeyError('fixture'), ValueError('fixture'), RuntimeError('fixture')):
                fail_beth = self.get_failing_save(getattr(owner, name), error)
                with self.subTest(stage=stage, error=error), patch.object(owner, name, fail_beth):
                    code, log = book.run(stage)
                    self.assertEqual(1, code)
                    self.assertIn(message + type(error).__name__, log)
                    self.assertIn('BETH', log.strip().splitlines()[-1], 'the last line names what failed')

    def test_a_damaged_file_of_saved_parts_counts_as_nothing_saved_and_can_be_replaced(self):
        book = self.get_book_after('personas', 'descriptions')
        good = json.loads(book.get_steps_path().read_text())
        outside = {**good['characters']['BETH'][BASE], 'persona_ref': 'voice_config.json'}
        for damaged in ('{broken', '[]', '{"characters": []}', '{"characters": {"BETH": [1], "CARL": {"": 5}}}',
                        json.dumps({'characters': {'BETH': {BASE: {**outside, 'persona_ref': 7}}}}),
                        json.dumps({'characters': {'BETH': {BASE: outside}, 'CARL': {BASE: {**outside, 'persona_ref': 7}}}}),
                        json.dumps({'characters': {'BETH': {BASE: {**outside, 'persona_ref': '../outside.json'}}}})):
            with self.subTest(damaged[:60]):
                book.get_steps_path().write_text(damaged, encoding='utf-8')
                code, log = book.run('voices', '--speaker', 'BETH')
                self.assertEqual((1, []), (code, book.voice_calls), log)
                self.assertIn('No saved voice description for: BETH.', log)
                self.assertEqual(0, book.run('personas', '--speaker', 'BETH')[0])
                self.assertEqual(0, book.run('descriptions', '--speaker', 'BETH')[0])
        good['characters']['BETH'][BASE]['description'] = 5
        book.get_steps_path().write_text(json.dumps(good), encoding='utf-8')
        self.assertEqual(1, book.run('voices', '--speaker', 'BETH')[0])

    def test_a_file_that_is_nested_too_deeply_is_never_replaced(self):
        book = self.get_book_after('personas')
        deep = '{"characters": ' + '[' * 5000 + ']' * 5000 + '}'
        book.get_steps_path().write_text(deep, encoding='utf-8')
        self.assertEqual(1, book.run('descriptions')[0])
        book.clear_calls()
        code, log = book.run('personas', '--speaker', 'BETH')
        self.assertEqual((1, []), (code, book.discovery_calls))  # refused before the LLM is asked (#4596)
        self.assertIn('Cannot read saved persona parts (persona_steps.json): JSONDepthError. ', log)
        code, log = book.run()
        self.assertEqual(0, code, log)
        self.assertIn('Warning: this result was not kept for the separate persona parts: ', log)
        self.assertEqual({'ARTHUR', 'BETH', 'CARL', 'NARRATOR'}, set(book.get_voices()))
        self.assertEqual(deep, book.get_steps_path().read_text(encoding='utf-8'))

    def test_deeply_nested_persona_steps_refuses_cleanly_without_recursion_error(self):
        """#4566: 6,000-level persona_steps.json exits cleanly via SystemExit(1) without leaking RecursionError."""
        import io
        from contextlib import ExitStack, redirect_stdout
        import elinalise_persona_llm
        from tests.refactor_patch_helpers import patch_family

        payloads = (
            ('list_6000', '{"characters": ' + '[' * 6000 + ']' * 6000 + '}'),
            ('dict_6000', '{"a":' * 6000 + '1' + '}' * 6000),
            ('depth_101', '{"a":' * 101 + '1' + '}' * 101),
        )
        for label, payload in payloads:
            for stage, extra in (('descriptions', ()), ('voices', ()), ('personas', ('--new-only',)), ('personas', ())):
                with self.subTest(label=label, stage=stage, extra=extra):
                    book = self.get_book(f'{label}_{stage}_{len(extra)}')
                    steps_path = book.get_steps_path()
                    steps_path.parent.mkdir(parents=True, exist_ok=True)
                    steps_path.write_text(payload, encoding='utf-8')
                    engine = SimpleNamespace(generate_voice_design=book._design)
                    argv = ['generate_personas.py', '--advanced', '--batch-size', '15', '--stage', stage, *extra]
                    log = io.StringIO()
                    with ExitStack() as stack:
                        for name, value in (
                            ('get_runtime_data_dir', str(book.root)),
                            ('load_app_config', {}),
                            ('get_active_llm_config', {'model_name': 'fixture'}),
                            ('ensure_ideal_settings', (False, {'context_length': 4096}, 'LLM is ready')),
                            ('make_run_client', object()),
                            ('TTSEngine', engine),
                        ):
                            stack.enter_context(patch.object(generate_personas, name, return_value=value))
                        stack.enter_context(patch_family(
                            (elinalise_persona_llm, elinalise_advanced_personas),
                            'call_llm_for_object', side_effect=book._discover,
                        ))
                        stack.enter_context(patch_family(
                            (elinalise_persona_llm, elinalise_advanced_personas),
                            'request_persona_with_evidence', side_effect=book._compile,
                        ))
                        stack.enter_context(patch('sys.argv', argv))
                        stack.enter_context(redirect_stdout(log))
                        # Catch ONLY SystemExit: an unhandled RecursionError/JSONDepthError fails this test.
                        with self.assertRaises(SystemExit) as stop:
                            generate_personas.main()
                    self.assertEqual(1, stop.exception.code)
                    output = log.getvalue()
                    self.assertIn('persona_steps.json', output)
                    self.assertIn('JSONDepthError', output)
                    self.assertNotIn(str(book.root), output)
                    self.assertEqual(([], [], []), (book.discovery_calls, book.compile_calls, book.voice_calls))
                    self.assertEqual(payload, steps_path.read_text(encoding='utf-8'))

        # Exact depth-100 boundary succeeds without raising.
        book_ok = self.get_book('depth_100')
        p_ok = book_ok.get_steps_path()
        p_ok.parent.mkdir(parents=True, exist_ok=True)
        p_ok.write_text('{"a":' * 100 + '1' + '}' * 100, encoding='utf-8')
        self.assertEqual([None], PersonaSteps(str(book_ok.root), 'fixture book', '').get_records([('BETH', None)]))

        # _print_storage_errors catches plain RecursionError without crashing stage=all.
        log_buf = io.StringIO()
        with redirect_stdout(log_buf):
            ok = elinalise_persona_parts._print_storage_errors(lambda: (_ for _ in ()).throw(RecursionError('stack')))
        self.assertFalse(ok)
        self.assertIn('RecursionError', log_buf.getvalue())


class FullRunTests(PersonaPartsCase):
    def test_a_full_run_saves_its_results_for_the_separate_parts(self):
        book = self.get_book_after(None)
        self.assertEqual(5, len([text for text in book.get_descriptions().values() if text]))
        PersonaSteps(str(book.root), 'fixture book', '').save_description('BETH', None, 'A brighter voice.')
        code, log = book.run('voices', '--speaker', 'BETH')
        self.assertEqual(0, code, log)
        self.assertEqual(([], [('A brighter voice.', 'Beth answers in the teen part, line 0.')]),
                         (book.compile_calls, book.voice_calls))

    def test_a_full_run_makes_its_voices_when_the_results_cannot_be_kept(self):
        for error in (OSError(28, 'No space left on device'), TimeoutError('lock'), ValueError('text')):
            with self.subTest(type(error).__name__):
                book = self.get_book(type(error).__name__)
                with patch.object(elinalise_persona_parts, 'atomic_json_write', side_effect=error):
                    code, log = book.run()
                self.assertEqual(0, code, log)
                self.assertEqual({'ARTHUR', 'NARRATOR', 'BETH', 'CARL'}, set(book.get_voices()))
                self.assertIn('Warning: this result was not kept for the separate persona parts: ' + type(error).__name__, log)

    def test_a_full_run_without_an_llm_answer_does_not_replace_the_saved_parts(self):
        book = self.get_book_after('personas', 'descriptions')
        saved = book.get_steps_path().read_bytes()
        book.run(discover=lambda *_args, **_options: {})
        self.assertEqual(5, len(book.voice_calls))  # the full run still goes on with bare lines
        self.assertEqual(saved, book.get_steps_path().read_bytes())

    def test_a_run_for_an_age_group_does_not_replace_the_saved_parts(self):
        book = self.get_book_after('personas', 'descriptions')
        saved = book.get_steps_path().read_bytes()
        code, log = book.run(None, '--speaker', 'BETH', '--age-group', 'teen')
        self.assertEqual(0, code, log)
        self.assertIn('teen', book.get_voices()['BETH']['versions'])
        self.assertEqual(saved, book.get_steps_path().read_bytes())


class SharedStepTests(PersonaPartsCase):
    def test_the_evidence_of_a_state_is_its_own_lines_and_the_narration_near_them(self):
        script = [{'speaker': 'NARRATOR', 'text': f'Rain falls on roof {number}.'} for number in range(6)]
        for age in ('teen', 'adult'):
            script += [{'speaker': 'ARTHUR', 'text': f'{age} line {number}.', 'speaker_gender': 'male', 'speaker_age_group': age}
                       for number in range(10)]
        target = get_persona_state_targets(script)['ARTHUR'][0]
        entries, lines = elinalise_advanced_personas.get_state_evidence(script, 'ARTHUR', target, 3)
        own = [f'teen line {number}.' for number in range(10)]
        self.assertEqual({'ARTHUR': own}, lines)
        self.assertEqual([f'Rain falls on roof {number}.' for number in (3, 4, 5)] + own, [row['text'] for row in entries])

    def test_a_failed_voice_does_not_change_the_card_that_the_run_works_with(self):
        book = self.get_book_after('personas', 'descriptions')
        steps = PersonaSteps(str(book.root), 'fixture book', '')
        voices = {'BETH': {'type': 'custom', 'voice': 'Ryan'}}
        engine = SimpleNamespace(generate_voice_design=lambda **_options: 1 / 0)
        with patch('builtins.print'):
            failed = elinalise_advanced_personas._generate_saved_voices(
                ['BETH'], {}, voices, engine, str(book.root), SimpleNamespace(), 'fixture book', steps, None)
        self.assertEqual((['BETH'], {'BETH': {'type': 'custom', 'voice': 'Ryan'}}), (failed, voices))


class DiscoveryFallbackTests(unittest.TestCase):
    """`on_fallback` is how part 1 knows that the LLM said nothing."""

    def get_fallbacks(self, answers, rows=2):
        entries = [{'speaker': 'BETH', 'text': f'Beth says a line, number {number}.'} for number in range(rows)]
        client = type('Client', (), {'switched': True})()
        calls = iter(answers)
        def call(_client, _model, _system, _prompt, _params, attempt_observer=None, **_options):
            answer = next(calls)
            if isinstance(answer, Exception):
                raise answer
            if answer is None:
                attempt_observer({'error_category': 'context_budget'})
            return answer
        seen = []
        with patch.object(elinalise_advanced_personas, 'call_llm_for_object', side_effect=call), \
                patch.object(elinalise_advanced_personas, '_persona_attempt_observer'), patch('builtins.print'):
            found = elinalise_advanced_personas._discover_batch_characters(
                client, 'fixture', 'prompt', entries, 4, allowed_speakers=['BETH'], on_fallback=seen.append)
        self.assertEqual(['BETH'], list(dict.fromkeys(item['name'] for item in found)))
        return seen

    def test_an_answer_an_empty_answer_and_an_error(self):
        good = {'BETH': {'personality': ['calm']}}
        self.assertEqual([], self.get_fallbacks([good]))
        self.assertEqual([4], self.get_fallbacks([{}]))
        self.assertEqual([4], self.get_fallbacks([OSError('gone')]))

    def test_a_split_batch_counts_only_when_no_piece_has_an_answer(self):
        good = {'BETH': {'personality': ['calm']}}
        self.assertEqual([], self.get_fallbacks([None, good, {}]))
        self.assertEqual([], self.get_fallbacks([None, {}, good]))
        self.assertEqual([4], self.get_fallbacks([None, {}, {}]))


if __name__ == '__main__':
    unittest.main()
