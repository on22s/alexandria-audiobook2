"""Active script publication preserves only proven, unambiguous Editor work."""
import contextlib
from functools import partial
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import generate_script as single
from project import ProjectManager, group_into_chunks
import script_selection_binding as binding
from speech_policy import ELONGATION_HINT, SIGNS_OF_3768, extract_delivery_cues
from speech_text import (SPEECH_BEFORE_4343, SPEECH_BEFORE_TCI3, get_prelexicon_speech_normalization,
                         get_speech_normalization)
from take_retention import make_retained_take
from tests.test_generation_model_binding import config
from tests.test_support import write_three_pass_completion_manifest
import three_pass_generate as three
import badigadi_llm
import generate_script
from tests.refactor_patch_helpers import patch_family
from tests.refactor_patch_helpers import get_editor_family, patch_family


MODES = ('app', 'review', 'single', 'three', 'batch')
LINES = [dict(speaker='Alice', text='Ann waited beside the garden gate.', pause_after=250),
         dict(speaker='Ben', text='The gardener watered the flowers.', pause_after=250)]


def encode(entries):
    return json.dumps(entries, ensure_ascii=False, indent=2).encode()


class PublicationTests(unittest.TestCase):
    def seed(self, entries, *, audio=b'synthetic audio', **layout):
        from pronunciation import get_occurrence_pronunciation_candidates
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'source.txt'
        self.source.write_bytes(' '.join(row['text'] for row in entries).encode())
        self.script = self.root / 'annotated_script.json'
        self.script.write_bytes(encode(entries))
        (self.root / 'config.json').write_bytes(encode(config()))
        (self.root / 'state.json').write_bytes(encode(dict(active_book_id='fixture', book_generation='one',
            input_file_path=str(self.source), script_generation_run_id='f'*32,
            script_generation_base_sha256=hashlib.sha256(self.script.read_bytes()).hexdigest())))
        self.selection = binding.capture_generation_selection(str(self.root), str(self.source))
        self.token = self.selection['book_token']
        self.digest = self.selection['source_sha256']
        (self.root / binding.BINDING_NAME).write_bytes(encode(binding.make_script_selection_binding(
            self.token, self.digest, self.script.read_bytes(), source_path=str(self.source))))
        self.manager = ProjectManager(str(self.root))
        self.voices = Path(self.manager.voice_config_path)
        self.voices.write_bytes(encode({name: dict(type='custom', voice='Ryan', seed=42)
                                        for name in ('Alice', 'Ben')}))
        with patch('project.group_into_chunks', partial(group_into_chunks, **layout)):
            rows = self.manager.load_chunks()
        sources = [group['source_entry_indices'] for group in
                   group_into_chunks(entries, include_source_indices=True, **layout)]
        self.assertEqual(len(sources), len(rows))
        for i, row in enumerate(rows):
            text = row['text']
            anchor = get_occurrence_pronunciation_candidates(text, row['uid'], text, text.split()[0])['candidates'][0]
            rule = {k: v for k, v in anchor.items() if k not in ('before', 'after')}
            rule.update(id='rule', state='approved', replacement='Ahn')
            row.update(pause_after=500, voice_revision='voice', pronunciation_rules=[rule],
                       source_entry_indices=sources[i], character_style='quiet', default_style='steady',
                       style_timeline=[])
        self.manager.save_chunks(rows)
        journal = self.manager._get_status_journal_locked()
        for i, row in enumerate(rows):
            path = 'voicelines/' + row['uid'] + '.wav'
            (self.root / path).write_bytes(audio)
            changes = dict(status='done', audio_path=path, audio_revision='a'*32, take=i+2,
                           pronunciation_receipt={'selected': True}, synthesis_receipt={'fixture': i},
                           speech_verification={'book_token': self.token}, speech_verification_failure=None,
                           speech_verification_recheck=None, speech_retry_attempts=[], error=None,
                           drift={'seconds': 0}, outlier=False)
            changes['_retained_take'] = make_retained_take(self.root, {**row, **changes})
            journal.apply_update(row['uid'], changes)
        self.journal = journal.path
        return self.manager.load_chunks()

    def get_book_bytes(self):
        paths = [self.script, self.journal, Path(self.manager.chunks_path), self.root / binding.BINDING_NAME]
        return [path.read_bytes() for path in paths]

    def publish(self, mode, entries):
        if mode == 'review':
            binding.publish_controlled_script_edit(str(self.root), self.script.read_bytes(), encode(entries))
        elif mode == 'app':
            binding.publish_generated_script(str(self.root), self.token, str(self.source), self.digest,
                                             encode(entries), expected_run_id='f'*32)
        else:
            self.run_cli(mode, entries)
        self.assertEqual(entries, json.loads(self.script.read_bytes()))
        self.assertFalse(self.journal.exists())
        return ProjectManager(str(self.root)).load_chunks()

    def run_cli(self, mode, entries):
        def generate(*args, **kwargs):
            write_three_pass_completion_manifest(three.three_pass_manifest_path(kwargs['output_path']),
                entries, run_id=kwargs['run_id'],
                status='publishing' if kwargs.get('defer_final_publication') else 'complete')
            return entries

        module = single if mode == 'single' else three
        argv = [module.__name__, str(self.source), '--output', str(self.script)]
        if mode == 'batch':
            snapshot = self.root / 'captured.txt'
            snapshot.write_bytes(self.source.read_bytes())
            argv += ['--batch-source-snapshot', str(snapshot), self.digest, '--batch-backup-output']
        with patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(self.root)}), \
             patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()), \
             patch.object(module, 'ensure_ideal_settings',
                          return_value=(False, {'context_length': 32768, 'parallel': 1}, 'fixture')), \
             patch('llm_provider.make_llm_client', return_value=SimpleNamespace()), \
             patch_family((badigadi_llm, generate_script), 'process_chunk_adaptively', return_value=(entries, False)), \
             patch_family((badigadi_llm, generate_script), 'validate_chunk_quality', return_value={'passed': True}), \
             patch.object(single, 'build_final_generation_repair',
                          return_value=dict(entries=entries, unresolved=[], changes=[])), \
             patch.object(single, 'apply_dialogue_map', return_value=dict(entries=entries, convention=None)), \
             patch.object(single, 'passes_final_generation_gate', return_value=True), \
             patch.object(three, 'make_run_client', return_value=object()), \
             patch.object(three, 'run_three_pass', side_effect=generate):
            module.main()

    def assert_fresh(self, row, old):
        self.assertNotIn(row['uid'], {item['uid'] for item in old})
        self.assertEqual('pending', row['status'])
        self.assertIsNone(row['audio_path'])
        self.assertFalse(set(row) & {'take', 'voice_revision', 'pronunciation_rules', 'take_publication',
                                     'speech_verification', 'synthesis_receipt', '_retained_take'})

    def test_unchanged_keeps_whole_journal_rows(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                old = self.seed(LINES)
                self.assertTrue(self.journal.exists())
                self.assertEqual(old, self.publish(mode, LINES))
                for row in old:
                    self.assertEqual(b'synthetic audio', (self.root / row['audio_path']).read_bytes())

    def test_a_line_cut_inside_a_quotation_keeps_its_cuts_and_its_audio(self):
        """A book saved before #2491 has such cuts. New ones would drop the audio of both parts."""
        quoted = ('He walked along the lane until the light went. ' * 10
                  + '"I will not go back there. Not for them. Not for anyone in that house." He left.')
        script = [dict(LINES[0], text=quoted), LINES[1], dict(LINES[0], text='Ann closed the gate.')]
        for mode in ('app', 'review'):
            for keep_together in (True, False):
                for edited_in_editor in (False, True):
                    with self.subTest(mode=mode, keep_together=keep_together, edited_in_editor=edited_in_editor):
                        old = self.seed(script, keep_together=keep_together)
                        self.assertEqual([[0], [0], [1], [2]], [row['source_entry_indices'] for row in old])
                        self.assertEqual(keep_together, 'I will not go back there.' in old[1]['text'])
                        if edited_in_editor:
                            old[2]['text'] = 'The gardener watered every flower.'
                            self.manager.save_chunks(old)
                        new = self.publish(mode, [*script[:2], dict(script[2], text='Ann left the gate open.')])
                        self.assertEqual(old[:2], new[:2])
                        self.assertEqual(edited_in_editor, old[2] != new[2])
                        self.assert_fresh(new[3], old)
                        for row in old[:2]:
                            self.assertEqual(b'synthetic audio', (self.root / row['audio_path']).read_bytes())

    def test_a_line_cut_at_a_drawn_dash_keeps_its_cuts_and_its_audio(self):
        """A book saved before #3768 has such cuts. Its other lines follow the same rule."""
        import publication_chunks
        script = [dict(LINES[0], text='It was─a lamp in the hall.'), LINES[1], dict(LINES[0], text='Ann closed the gate.')]
        for mode in ('app', 'review'):
            for contextual, kept, fresh in ((True, ['It was—a lamp in the hall.'], ['Ann left—the gate open.']),
                                            (False, ['It was', 'a lamp in the hall.'], ['Ann left', 'the gate open.'])):
                with self.subTest(mode=mode, contextual=contextual):
                    old = self.seed(script, contextual_breaks=contextual)
                    kept = [*kept, LINES[1]['text']]
                    self.assertEqual([*kept, 'Ann closed the gate.'], [row['text'] for row in old])
                    with patch.object(publication_chunks, 'group_into_chunks', wraps=group_into_chunks) as grouping:
                        new = self.publish(mode, [*script[:2], dict(script[2], text='Ann left─the gate open.')])
                    self.assertEqual(old[:-1], new[:len(kept)])
                    self.assertEqual(fresh, [row['text'] for row in new[len(kept):]])
                    for row in new[len(kept):]:
                        self.assert_fresh(row, old)
                    for row in old[:-1]:
                        self.assertEqual(b'synthetic audio', (self.root / row['audio_path']).read_bytes())
                    if mode == 'app':
                        self.assertEqual(2 if contextual else 3, grouping.call_count)

    def test_a_line_cut_before_the_newer_sign_rules_keeps_its_cuts_and_its_audio(self):
        """The rules of #3831 and later issues are for new books. A saved one is still cut the way it was."""
        # Its pronunciation rules are bound to the words of that time as well: "1️⃣" is "1" today.
        script = [dict(LINES[0], text='He left.\n♥ ◆ ♥\nPress 1️⃣ now.'), LINES[1],
                  dict(LINES[0], text='Ann closed the gate.')]
        for mode in ('app', 'review'):
            with self.subTest(mode=mode):
                old = self.seed(script, contextual_breaks=SIGNS_OF_3768)
                kept = ['He left. heart', 'heart Press 1️⃣ now.', LINES[1]['text']]
                self.assertEqual([*kept, 'Ann closed the gate.'], [row['text'] for row in old])
                new = self.publish(mode, [*script[:2], dict(script[2], text='Ann opened the gate.')])
                self.assertEqual(old[:-1], new[:-1])
                self.assertEqual('Ann opened the gate.', new[-1]['text'])
                self.assert_fresh(new[-1], old)
                for row in old[:-1]:
                    self.assertEqual(b'synthetic audio', (self.root / row['audio_path']).read_bytes())

    def test_a_book_that_both_layouts_explain_gets_todays_cuts(self):
        """It has no cut inside a quotation, so a new line can follow today's rule at no loss."""
        import publication_chunks
        quoted = ('He walked along the lane until the light went. ' * 10
                  + '"I will not go back there. Not for them. Not for anyone in that house." He left.')
        old = self.seed(LINES)
        with patch.object(publication_chunks, 'group_into_chunks', wraps=group_into_chunks) as grouping:
            new = self.publish('app', [*LINES, dict(LINES[0], text=quoted)])
        self.assertEqual(old, new[:2])
        self.assertTrue(new[3]['text'].startswith('"I will not go back there. Not for them.'), new[3]['text'])
        self.assertEqual(2, grouping.call_count)  # Saved and new script. A long novel takes seconds each time.

    def test_an_unknown_symbol_in_a_new_line_is_reported(self):
        self.seed(LINES)
        with self.assertLogs('project', 'WARNING') as logs:
            self.publish('app', [*LINES, dict(LINES[0], text='Ann pressed ⌘ twice.')])
        self.assertIn("'⌘' x1 (first at entry 2)", '\n'.join(logs.output))

    def get_editor_review(self):
        from routers import editor
        with patch_family(get_editor_family(), 'SCRIPT_PATH', str(self.script)), patch_family(get_editor_family(), 'project_manager', ProjectManager(str(self.root))):
            return editor._get_editor_quality_sync(self.token)

    def get_editor_losses(self):
        return self.get_editor_review().get('pronunciation_rule_losses')

    def test_lost_rules_reach_the_publisher_and_editor_without_source_text(self):
        for mode in ('app', 'review', 'cli'):
            with self.subTest(mode=mode):
                old = self.seed(LINES)
                entries = [{**LINES[0], 'text': 'A different sentence.'}, LINES[1]]
                expected = [dict(line=1, uid=old[0]['uid'], reason='no_unique_match')]
                with self.assertLogs('publication_chunks', 'WARNING') as messages:
                    if mode == 'app':
                        result = binding.publish_generated_script(str(self.root), self.token, str(self.source),
                            self.digest, encode(entries), expected_run_id='f'*32)
                    elif mode == 'review':
                        result = binding.publish_controlled_script_edit(
                            str(self.root), self.script.read_bytes(), encode(entries))
                        self.assertEqual(0, result)
                    else:
                        result = binding.publish_active_cli_generation(str(self.root), encode(entries),
                            str(self.source), self.digest, expected_token=self.token, before_replace=None)
                for text in (LINES[0]['text'], entries[0]['text'], 'Ahn'):
                    self.assertNotIn(text, str(messages.output))
                losses = (getattr(result, 'pronunciation_rule_losses', None) if mode == 'review'
                          else (result or {}).get('pronunciation_rule_losses'))
                self.assertEqual(expected, losses)
                self.assertEqual(expected, self.get_editor_losses())
                rows = self.manager.load_chunks()
                self.assert_fresh(rows[0], old)
                self.assertEqual(old[1], rows[1])
                current = self.script.read_bytes()
                self.script.write_bytes(encode(LINES))
                self.assertEqual([], self.get_editor_losses())
                self.script.write_bytes(current)
                state = self.root / 'state.json'
                saved = state.read_bytes()
                state.write_bytes(encode({**json.loads(saved), 'book_generation': 'two'}))
                from book_state_transaction import get_book_operation_token
                with patch.object(self, 'token', get_book_operation_token(self.root)):
                    self.assertEqual([], self.get_editor_losses())
                state.write_bytes(saved)
                self.assertEqual(expected, self.get_editor_losses())
                binding.publish_controlled_script_edit(str(self.root), current, current)
                self.assertEqual(expected, self.get_editor_losses())

    def test_dismissal_requires_the_same_book_and_warning_list(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import editor
        self.seed(LINES)
        self.publish('review', LINES[1:])
        app = FastAPI()
        app.include_router(editor.router)
        with patch_family(get_editor_family(), 'SCRIPT_PATH', str(self.script)), patch_family(get_editor_family(), 'project_manager', self.manager), TestClient(app) as client:
            def get_review():
                return client.get('/api/chunks/quality', params={'expected_book_token': self.token}).json()

            url = '/api/chunks/quality/dismiss-pronunciation-losses'
            first = get_review()
            self.assertTrue(first.get('pronunciation_losses_revision'))
            request = dict(expected_book_token=self.token, expected_revision=first['pronunciation_losses_revision'])
            state = self.root / 'state.json'
            saved = state.read_bytes()
            state.write_bytes(encode(dict(json.loads(saved), book_generation='two')))
            self.assertEqual({'dismissed': False}, client.post(url, json=request).json())
            state.write_bytes(saved)
            self.publish('review', [*LINES[1:], dict(speaker='Alice', text='A new closing sentence.')])
            self.assertEqual({'dismissed': False}, client.post(url, json=request).json())
            self.assertEqual(first['pronunciation_rule_losses'], self.get_editor_losses())
            self.publish('review', LINES[:1])
            current = get_review()
            self.assertEqual(2, len(current['pronunciation_rule_losses']))
            self.assertEqual({'dismissed': False}, client.post(url, json=request).json())
            self.assertEqual(current['pronunciation_rule_losses'], self.get_editor_losses())
            request['expected_revision'] = current['pronunciation_losses_revision']
            script = self.script.read_bytes()
            chunks = Path(self.manager.chunks_path).read_bytes()
            self.assertEqual({'dismissed': True}, client.post(url, json=request).json())
            self.assertEqual(script, self.script.read_bytes())
            self.assertEqual(chunks, Path(self.manager.chunks_path).read_bytes())
            self.assertFalse((self.root / binding.RULE_LOSSES_NAME).exists())
            self.publish('review', LINES[:1])
            self.assertEqual([], self.get_editor_losses())

    def test_generation_then_clean_review_keeps_the_unseen_warning(self):
        old = self.seed(LINES)
        changed = [dict(LINES[0], text='A different sentence.'), LINES[1]]
        self.publish('app', changed)
        expected = [dict(line=1, uid=old[0]['uid'], reason='no_unique_match')]
        self.assertEqual(expected, self.get_editor_losses())
        reviewed = changed + [dict(speaker='Alice', text='A closing sentence.', pause_after=250)]
        rows = self.publish('review', reviewed)
        self.assertFalse(rows[0].get('pronunciation_rules'))
        self.assertEqual(old[1]['pronunciation_rules'], rows[1]['pronunciation_rules'])
        self.assertEqual(expected, self.get_editor_losses())
        self.publish('review', reviewed[:1])
        expected.append(dict(line=2, uid=old[1]['uid'], reason='no_unique_match'))
        self.assertEqual(expected, self.get_editor_losses())

    def test_warning_merge_checks_old_script_and_book_and_deduplicates_uids(self):
        for field in ('script_sha256', 'book_token', None):
            with self.subTest(field=field):
                old = self.seed(LINES)
                self.publish('review', LINES[1:])
                expected = [dict(line=1, uid=old[0]['uid'], reason='no_unique_match')]
                self.assertEqual(expected, self.get_editor_losses())
                path = self.root / binding.RULE_LOSSES_NAME
                report = json.loads(path.read_bytes())
                if field:
                    report[field] = '0' * 64
                else:
                    report['pronunciation_rule_losses'] *= 2
                path.write_bytes(encode(report))
                self.publish('review', LINES[1:])
                self.assertEqual([] if field else expected, self.get_editor_losses())
                self.assertEqual(field is None, path.exists())

    def test_resets_report_only_saved_rows_with_rules(self):
        for mode in ('unbound', 'changed_source', 'pending'):
            with self.subTest(mode=mode):
                old = self.seed(LINES)
                path = self.root / binding.BINDING_NAME
                if mode == 'unbound':
                    path.unlink()
                    proof = binding.publish_controlled_script_edit(
                        str(self.root), self.script.read_bytes(), encode(LINES[1:]))
                    losses = getattr(proof, 'pronunciation_rule_losses', None)
                else:
                    if mode == 'changed_source':
                        path.write_bytes(encode(dict(json.loads(path.read_bytes()), source_sha256='0' * 64)))
                    else:
                        state = self.root / 'state.json'
                        state.write_bytes(encode(dict(json.loads(state.read_bytes()), script_selection_pending=True)))
                        old[0].pop('pronunciation_rules')
                        self.manager.save_chunks(old)
                    result = binding.publish_generated_script(str(self.root), self.token, str(self.source),
                        self.digest, encode(LINES), expected_run_id='f' * 32)
                    losses = (result or {}).get('pronunciation_rule_losses')
                expected = [dict(line=i + 1, uid=row['uid'], reason='no_prior_binding')
                            for i, row in enumerate(old) if row.get('pronunciation_rules')]
                self.assertEqual(expected, losses)
                self.assertEqual(expected, self.get_editor_losses())
                for row in self.manager.load_chunks():
                    self.assert_fresh(row, old)

    def test_unreadable_unbound_chunks_reset_with_an_unavailable_warning(self):
        old = self.seed(LINES)
        (self.root / binding.BINDING_NAME).unlink()
        Path(self.manager.chunks_path).write_bytes(b'{')
        rows = self.publish('review', LINES)
        for row in rows:
            self.assert_fresh(row, old)
        self.assertEqual([dict(reason='unavailable')], self.get_editor_losses())

    def test_damaged_warning_is_unavailable_and_does_not_expose_its_contents(self):
        old = self.seed(LINES)
        self.publish('review', LINES[1:])
        loss = dict(line=1, uid=old[0]['uid'], reason='no_unique_match')
        self.assertEqual([loss], self.get_editor_losses())
        path = self.root / binding.RULE_LOSSES_NAME
        report = json.loads(path.read_bytes())
        duplicate_top = ('{"book_token":' + json.dumps(report['book_token'])
                         + ',"book_token":' + json.dumps(report['book_token'])
                         + ',"script_sha256":' + json.dumps(report['script_sha256'])
                         + ',"pronunciation_rule_losses":' + json.dumps(report['pronunciation_rule_losses'])
                         + '}').encode()
        duplicate_item = json.dumps(report).replace(
            '"reason": "no_unique_match"',
            '"reason": "no_unique_match", "reason": "no_unique_match"', 1).encode()
        for raw in (b'{', b'', b'\xff\xfe', b'[]', b'{}', encode(dict(report, script_sha256=None)),
                    encode(dict(report, book_token='not-a-digest')),
                    encode(dict(report, book_token='0' * 64, extra='private')),
                    encode(dict(report, extra='private')), duplicate_top, duplicate_item,
                    encode(dict(report, pronunciation_rule_losses=None)),
                    *(encode(dict(report, pronunciation_rule_losses=[bad])) for bad in (
                        dict(loss, extra='private'), dict(loss, reason='unknown'), dict(loss, line=0),
                        dict(loss, line=True), dict(loss, uid=''), dict(reason='no_unique_match')))):
            with self.subTest(raw=raw):
                path.write_bytes(raw)
                with self.assertLogs('script_selection_binding', 'WARNING') as messages:
                    review = self.get_editor_review()
                self.assertEqual([dict(reason='unavailable')], review.get('pronunciation_rule_losses'))
                self.assertEqual(hashlib.sha256(raw).hexdigest(), review.get('pronunciation_losses_revision'))
                self.assertNotIn('private', str(messages.output))
                self.assertEqual(raw, path.read_bytes())
        other_book = encode(dict(report, book_token='0' * 64))
        path.write_bytes(other_book)
        other_review = self.get_editor_review()
        self.assertEqual([], other_review.get('pronunciation_rule_losses'))
        self.assertIsNone(other_review.get('pronunciation_losses_revision'))
        path.write_bytes(b'{')
        self.publish('review', LINES)
        self.assertEqual([dict(reason='unavailable')], self.get_editor_losses())

    def test_damaged_warning_can_be_dismissed_safely_and_refuses_races_and_busy_audio(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import core
        from routers import editor
        old = self.seed(LINES)
        self.publish('review', LINES[1:])
        path = self.root / binding.RULE_LOSSES_NAME
        valid_raw = path.read_bytes()
        valid_report = json.loads(valid_raw)
        loss = dict(line=1, uid=old[0]['uid'], reason='no_unique_match')
        duplicate_top = ('{"book_token":' + json.dumps(valid_report['book_token'])
                         + ',"book_token":' + json.dumps(valid_report['book_token'])
                         + ',"script_sha256":' + json.dumps(valid_report['script_sha256'])
                         + ',"pronunciation_rule_losses":' + json.dumps(valid_report['pronunciation_rule_losses'])
                         + '}').encode()
        app = FastAPI()
        app.include_router(editor.router)
        url = '/api/chunks/quality/dismiss-pronunciation-losses'
        with patch_family(get_editor_family(), 'SCRIPT_PATH', str(self.script)), patch_family(get_editor_family(), 'project_manager', self.manager), TestClient(app) as client:
            for raw in (b'{', b'', b'\xff\xfe', duplicate_top,
                        encode(dict(valid_report, extra='private')),
                        encode(dict(valid_report, pronunciation_rule_losses=[dict(loss, reason='unknown')]))):
                with self.subTest(raw=raw):
                    path.write_bytes(raw)
                    review = client.get('/api/chunks/quality', params={'expected_book_token': self.token}).json()
                    expected_rev = hashlib.sha256(raw).hexdigest()
                    self.assertEqual([dict(reason='unavailable')], review['pronunciation_rule_losses'])
                    self.assertEqual(expected_rev, review['pronunciation_losses_revision'])
                    request = dict(expected_book_token=self.token, expected_revision=expected_rev)

                    with patch.dict(core.process_state, {'audio': {'running': True}}):
                        busy = client.post(url, json=request)
                    self.assertEqual(400, busy.status_code)
                    self.assertEqual(raw, path.read_bytes())

                    state = self.root / 'state.json'
                    saved_state = state.read_bytes()
                    state.write_bytes(encode(dict(json.loads(saved_state), book_generation='two')))
                    self.assertEqual({'dismissed': False}, client.post(url, json=request).json())
                    self.assertEqual(raw, path.read_bytes())
                    state.write_bytes(saved_state)

                    changed = raw + b' '
                    path.write_bytes(changed)
                    self.assertEqual({'dismissed': False}, client.post(url, json=request).json())
                    self.assertEqual(changed, path.read_bytes())

                    path.write_bytes(valid_raw)
                    self.assertEqual({'dismissed': False}, client.post(url, json=request).json())
                    self.assertEqual(valid_raw, path.read_bytes())

                    path.write_bytes(raw)
                    script_bytes = self.script.read_bytes()
                    chunks_bytes = Path(self.manager.chunks_path).read_bytes()
                    self.assertEqual({'dismissed': True}, client.post(url, json=request).json())
                    self.assertFalse(path.exists())
                    self.assertEqual(script_bytes, self.script.read_bytes())
                    self.assertEqual(chunks_bytes, Path(self.manager.chunks_path).read_bytes())
                    cleared = client.get('/api/chunks/quality', params={'expected_book_token': self.token}).json()
                    self.assertEqual([], cleared['pronunciation_rule_losses'])
                    self.assertIsNone(cleared['pronunciation_losses_revision'])
            self.publish('review', LINES[1:])
            self.assertEqual([], self.get_editor_losses())

    def test_unreadable_report_or_script_stays_non_dismissible(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import project_scope_files
        from routers import editor
        self.seed(LINES)
        self.publish('review', LINES[1:])
        path = self.root / binding.RULE_LOSSES_NAME
        valid_raw = path.read_bytes()
        valid_sha = hashlib.sha256(valid_raw).hexdigest()
        valid_report = json.loads(valid_raw)
        real_capture = project_scope_files.capture_scope_file
        app = FastAPI()
        app.include_router(editor.router)
        url = '/api/chunks/quality/dismiss-pronunciation-losses'
        with patch_family(get_editor_family(), 'SCRIPT_PATH', str(self.script)), patch_family(get_editor_family(), 'project_manager', self.manager), TestClient(app) as client:
            # 1. Valid-schema report belonging to another book stays hidden and non-dismissible.
            other_raw = encode(dict(valid_report, book_token='0' * 64))
            path.write_bytes(other_raw)
            other = client.get('/api/chunks/quality', params={'expected_book_token': self.token}).json()
            self.assertEqual([], other['pronunciation_rule_losses'])
            self.assertIsNone(other['pronunciation_losses_revision'])
            self.assertEqual({'dismissed': False}, client.post(url, json=dict(
                expected_book_token=self.token, expected_revision=hashlib.sha256(other_raw).hexdigest())).json())
            self.assertEqual(other_raw, path.read_bytes())

            # 2. Valid-schema empty report cannot be dismissed.
            empty_raw = encode(dict(valid_report, pronunciation_rule_losses=[]))
            path.write_bytes(empty_raw)
            self.assertEqual({'dismissed': False}, client.post(url, json=dict(
                expected_book_token=self.token, expected_revision=hashlib.sha256(empty_raw).hexdigest())).json())
            self.assertEqual(empty_raw, path.read_bytes())

            # 3. Unreadable script prevents dismissing a valid-schema report,
            # and reading annotated_script.json uses MAX_SCRIPT_BYTES (not the smaller metadata limit).
            path.write_bytes(valid_raw)
            script_limits = []
            def spy_script(root, rel, *args, **kwargs):
                if rel == 'annotated_script.json':
                    script_limits.append(kwargs.get('limit'))
                return real_capture(root, rel, *args, **kwargs)
            with patch.object(project_scope_files, 'capture_scope_file', spy_script):
                verified = client.get('/api/chunks/quality', params={'expected_book_token': self.token}).json()
            self.assertEqual(valid_report['pronunciation_rule_losses'], verified['pronunciation_rule_losses'])
            self.assertEqual(valid_sha, verified['pronunciation_losses_revision'])
            self.assertEqual([project_scope_files.MAX_SCRIPT_BYTES], script_limits)

            # Stale script_sha256 on either side of the current digest stays hidden and non-dismissible.
            for stale_sha in ('0' * 64, 'f' * 64):
                with self.subTest(stale_sha=stale_sha):
                    stale_raw = encode(dict(valid_report, script_sha256=stale_sha))
                    path.write_bytes(stale_raw)
                    stale = client.get('/api/chunks/quality', params={'expected_book_token': self.token}).json()
                    self.assertEqual([], stale['pronunciation_rule_losses'])
                    self.assertIsNone(stale['pronunciation_losses_revision'])
                    self.assertEqual({'dismissed': False}, client.post(url, json=dict(
                        expected_book_token=self.token, expected_revision=hashlib.sha256(stale_raw).hexdigest())).json())
                    self.assertEqual(stale_raw, path.read_bytes())

            path.write_bytes(valid_raw)
            def make_fail_script_once(calls, exc):
                def fail_script_once(root, rel, *args, **kwargs):
                    if rel == 'annotated_script.json':
                        calls.append(kwargs.get('limit'))
                        if len(calls) == 1:
                            raise exc
                    return real_capture(root, rel, *args, **kwargs)
                return fail_script_once

            for script_exc in (OSError('synthetic one-shot script read error'),
                               ValueError('synthetic one-shot script scope error'),
                               RecursionError('synthetic one-shot script depth error')):
                with self.subTest(script_exc=type(script_exc).__name__):
                    transient_calls = []
                    fail_script_once = make_fail_script_once(transient_calls, script_exc)
                    with patch.object(project_scope_files, 'capture_scope_file', fail_script_once):
                        review = client.get('/api/chunks/quality', params={'expected_book_token': self.token}).json()
                    self.assertEqual([dict(reason='unavailable')], review['pronunciation_rule_losses'])
                    self.assertIsNone(review['pronunciation_losses_revision'])
                    self.assertEqual([project_scope_files.MAX_SCRIPT_BYTES], transient_calls)
                    transient_calls.clear()
                    with patch.object(project_scope_files, 'capture_scope_file', fail_script_once):
                        self.assertEqual({'dismissed': False}, client.post(url, json=dict(
                            expected_book_token=self.token, expected_revision=valid_sha)).json())
                    self.assertEqual([project_scope_files.MAX_SCRIPT_BYTES], transient_calls)
                    self.assertEqual(valid_raw, path.read_bytes())

            # 4. Report capture failure (e.g. symlink/FIFO/EIO/oversized) stays non-dismissible
            # and does not read annotated_script.json.
            script_reads_on_bad_report = []
            def fail_report(root, rel, *args, **kwargs):
                if rel == binding.RULE_LOSSES_NAME:
                    raise ValueError('Scope authority does not accept symlinks.')
                if rel == 'annotated_script.json':
                    script_reads_on_bad_report.append(rel)
                return real_capture(root, rel, *args, **kwargs)
            with patch.object(project_scope_files, 'capture_scope_file', fail_report):
                review = client.get('/api/chunks/quality', params={'expected_book_token': self.token}).json()
                self.assertEqual([dict(reason='unavailable')], review['pronunciation_rule_losses'])
                self.assertIsNone(review['pronunciation_losses_revision'])
                self.assertEqual({'dismissed': False}, client.post(url, json=dict(
                    expected_book_token=self.token, expected_revision=valid_sha)).json())
            self.assertEqual([], script_reads_on_bad_report)
            self.assertEqual(valid_raw, path.read_bytes())

            # 5. Directory at report path stays unavailable and non-dismissible.
            path.unlink()
            path.mkdir()
            review = client.get('/api/chunks/quality', params={'expected_book_token': self.token}).json()
            self.assertEqual([dict(reason='unavailable')], review['pronunciation_rule_losses'])
            self.assertIsNone(review['pronunciation_losses_revision'])
            self.assertEqual({'dismissed': False}, client.post(url, json=dict(
                expected_book_token=self.token, expected_revision=valid_sha)).json())
            self.assertTrue(path.is_dir())

    def test_damaged_warning_stays_non_dismissible_when_active_script_is_unreadable(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import project_scope_files
        from routers import editor
        self.seed(LINES)
        self.publish('review', LINES[1:])
        report_path = self.root / binding.RULE_LOSSES_NAME
        valid_report = json.loads(report_path.read_bytes())
        saved_script = self.script.read_bytes()
        chunks_path = Path(self.manager.chunks_path)
        saved_chunks = chunks_path.read_bytes()
        real_capture = project_scope_files.capture_scope_file
        app = FastAPI()
        app.include_router(editor.router)
        url = '/api/chunks/quality/dismiss-pronunciation-losses'

        def make_spy_script(calls):
            def spy_script(root, rel, *args, **kwargs):
                if rel == 'annotated_script.json':
                    calls.append((kwargs.get('limit'), kwargs.get('include_bytes')))
                return real_capture(root, rel, *args, **kwargs)
            return spy_script

        def make_fault_capture(fault_kind):
            def patched_capture(root, rel, *args, **kwargs):
                if rel == 'annotated_script.json' and fault_kind == 'oserror':
                    raise OSError('synthetic script read error')
                return real_capture(root, rel, *args, **kwargs)
            return patched_capture

        def raise_recursion(*args, **kwargs):
            raise RecursionError('synthetic deep script')

        with patch_family(get_editor_family(), 'SCRIPT_PATH', str(self.script)), patch_family(get_editor_family(), 'project_manager', self.manager), TestClient(app) as client:
            # Readable valid active script + malformed report stays dismissible and checks MAX_SCRIPT_BYTES.
            for raw in (b'{', b'[]', encode({'warnings': []})):
                with self.subTest(readable_malformed=raw):
                    report_path.write_bytes(raw)
                    expected_rev = hashlib.sha256(raw).hexdigest()
                    script_calls = []

                    with patch.object(project_scope_files, 'capture_scope_file', make_spy_script(script_calls)):
                        losses, revision = binding.get_publication_rule_report(str(self.root), self.token)
                    self.assertEqual([dict(reason='unavailable')], losses)
                    self.assertEqual(expected_rev, revision)
                    self.assertEqual([(project_scope_files.MAX_SCRIPT_BYTES, True)], script_calls)

                    review = client.get('/api/chunks/quality', params={'expected_book_token': self.token}).json()
                    self.assertEqual([dict(reason='unavailable')], review['pronunciation_rule_losses'])
                    self.assertEqual(expected_rev, review['pronunciation_losses_revision'])
                    self.assertEqual({'dismissed': True}, client.post(url, json=dict(
                        expected_book_token=self.token, expected_revision=expected_rev)).json())
                    self.assertFalse(report_path.exists())
                    self.assertEqual(saved_script, self.script.read_bytes())
                    self.assertEqual(saved_chunks, chunks_path.read_bytes())

            # Malformed report paired with every unreadable, missing, or corrupt active script fault.
            corrupt_script = b'{'
            broken_matching_corrupt = encode(dict(
                valid_report,
                script_sha256=hashlib.sha256(corrupt_script).hexdigest(),
                pronunciation_rule_losses=None,
            ))
            fault_cases = (
                ('directory', b'{'),
                ('directory_non_object', b'[]'),
                ('oserror', b'{'),
                ('missing', b'{'),
                ('corrupt_json', b'{'),
                ('empty_list_script', b'{'),
                ('non_list_script', b'{'),
                ('broken_losses_corrupt_script', broken_matching_corrupt),
                ('symlink', b'{'),
                ('recursion_error', b'{'),
            )
            symlink_target = self.root / 'script-symlink-target.json'
            for fault, raw in fault_cases:
                with self.subTest(fault=fault):
                    if self.script.is_dir():
                        self.script.rmdir()
                    elif self.script.is_symlink() or self.script.exists():
                        self.script.unlink()
                    if symlink_target.exists():
                        symlink_target.unlink()
                    self.script.write_bytes(saved_script)
                    report_path.write_bytes(raw)
                    expected_rev = hashlib.sha256(raw).hexdigest()

                    if fault in ('directory', 'directory_non_object'):
                        self.script.unlink()
                        self.script.mkdir()
                    elif fault == 'missing':
                        self.script.unlink()
                    elif fault in ('corrupt_json', 'broken_losses_corrupt_script'):
                        self.script.write_bytes(corrupt_script)
                    elif fault == 'empty_list_script':
                        self.script.write_bytes(b'[]')
                    elif fault == 'non_list_script':
                        self.script.write_bytes(b'{}')
                    elif fault == 'symlink':
                        self.script.rename(symlink_target)
                        self.script.symlink_to(symlink_target)

                    cm_capture = patch.object(
                        project_scope_files, 'capture_scope_file', make_fault_capture(fault))
                    cm_validate = (patch.object(binding, '_validated_script_entries', side_effect=raise_recursion)
                                   if fault == 'recursion_error' else contextlib.nullcontext())
                    with cm_capture, cm_validate:
                        losses, revision = binding.get_publication_rule_report(str(self.root), self.token)
                        self.assertEqual([dict(reason='unavailable')], losses)
                        self.assertIsNone(revision)
                        review = client.get('/api/chunks/quality', params={'expected_book_token': self.token}).json()
                        self.assertEqual([dict(reason='unavailable')], review['pronunciation_rule_losses'])
                        self.assertIsNone(review['pronunciation_losses_revision'])
                        self.assertEqual({'dismissed': False}, client.post(url, json=dict(
                            expected_book_token=self.token, expected_revision=expected_rev)).json())
                    self.assertEqual(raw, report_path.read_bytes())
                    self.assertEqual(saved_chunks, chunks_path.read_bytes())
                    if fault == 'symlink':
                        self.assertTrue(self.script.is_symlink())
                        self.assertEqual(saved_script, symlink_target.read_bytes())

    def test_no_retained_rows_still_report_ambiguous_and_unverified_old_uids(self):
        entries = [LINES[0], *LINES]
        old = self.seed(entries)
        (self.root / old[2]['audio_path']).unlink()
        new = self.publish('review', entries)
        for row in new:
            self.assert_fresh(row, old)
        self.assertEqual([dict(line=i + 1, uid=row['uid'],
                              reason='no_unique_match' if i < 2 else 'verification_failed')
                          for i, row in enumerate(old)], self.get_editor_losses())

    def test_failed_publication_preserves_the_previous_warning(self):
        old = self.seed(LINES)
        self.publish('review', LINES[1:])
        expected = [dict(line=1, uid=old[0]['uid'], reason='no_unique_match')]
        self.assertEqual(expected, self.get_editor_losses())
        def interrupt():
            raise ValueError('refuse publication')
        with self.assertRaisesRegex(ValueError, 'refuse publication'):
            binding.publish_active_cli_generation(str(self.root), encode(LINES[1:]),
                str(self.source), self.digest, expected_token=self.token, before_replace=interrupt)
        self.assertEqual(expected, self.get_editor_losses())

    def test_failed_publication_preserves_a_stale_warning(self):
        import book_state_transaction
        self.seed(LINES)
        self.publish('review', LINES[1:])
        path = self.root / binding.RULE_LOSSES_NAME
        stale = encode(dict(json.loads(path.read_bytes()), script_sha256='0' * 64))
        path.write_bytes(stale)
        seen_removals = []
        real_apply = book_state_transaction.apply_book_state_locked
        def spy_apply(data_dir, replacements, removals, *args, **kwargs):
            seen_removals.append(list(removals))
            return real_apply(data_dir, replacements, removals, *args, **kwargs)
        def interrupt():
            raise ValueError('refuse stale cleanup')
        with patch.object(book_state_transaction, 'apply_book_state_locked', spy_apply), \
             self.assertRaisesRegex(ValueError, 'refuse stale cleanup'):
            binding.publish_active_cli_generation(str(self.root), encode(LINES[1:]),
                str(self.source), self.digest, expected_token=self.token, before_replace=interrupt)
        self.assertEqual(1, len(seen_removals))
        self.assertIn(binding.RULE_LOSSES_NAME, seen_removals[0])
        self.assertEqual(stale, path.read_bytes())

    def test_unbound_reset_over_existing_warning_keeps_old_and_new_entries(self):
        old = self.seed(LINES)
        self.publish('review', LINES[1:])
        prior = dict(line=1, uid=old[0]['uid'], reason='no_unique_match')
        self.assertEqual([prior], self.get_editor_losses())
        (self.root / binding.BINDING_NAME).unlink()
        binding.publish_controlled_script_edit(
            str(self.root), self.script.read_bytes(), encode(LINES[1:]))
        expected = [prior, dict(line=1, uid=old[1]['uid'], reason='no_prior_binding')]
        self.assertEqual(expected, self.get_editor_losses())

    def test_unbound_reset_with_non_string_or_empty_uid_keeps_valid_losses(self):
        extra = dict(speaker='Cara', text='The lantern hung by the wooden gate.', pause_after=250)
        for bad_uids in ((123,), (None,), ('',), (123, '')):
            with self.subTest(bad_uids=bad_uids):
                entries = [*LINES, extra] if len(bad_uids) == 2 else list(LINES)
                old = self.seed(entries)
                (self.root / binding.BINDING_NAME).unlink()
                rows = self.manager._get_saved_chunk_rows_locked()
                for idx, bad_uid in enumerate(bad_uids):
                    rows[idx]['uid'] = bad_uid
                    rows[idx].pop('_retained_take', None)
                self.journal.unlink()
                Path(self.manager.chunks_path).write_bytes(encode(rows))
                binding.publish_controlled_script_edit(
                    str(self.root), self.script.read_bytes(), encode(entries))
                expected = [dict(reason='unavailable'),
                            dict(line=len(entries), uid=old[-1]['uid'], reason='no_prior_binding')]
                self.assertEqual(expected, self.get_editor_losses())

    def test_dismissal_route_holds_book_lock_and_refuses_while_audio_runs(self):
        from contextlib import contextmanager
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import core
        from routers import editor
        self.seed(LINES)
        self.publish('review', LINES[1:])
        app = FastAPI()
        app.include_router(editor.router)
        report_path = self.root / binding.RULE_LOSSES_NAME
        saved_report = report_path.read_bytes()
        with patch_family(get_editor_family(), 'SCRIPT_PATH', str(self.script)), patch_family(get_editor_family(), 'project_manager', self.manager), TestClient(app) as client:
            review = client.get('/api/chunks/quality', params={'expected_book_token': self.token}).json()
            request = dict(expected_book_token=self.token,
                           expected_revision=review['pronunciation_losses_revision'])
            url = '/api/chunks/quality/dismiss-pronunciation-losses'
            with patch.dict(core.process_state, {'audio': {'running': True}}):
                refused = client.post(url, json=request)
            self.assertEqual(400, refused.status_code)
            self.assertEqual(saved_report, report_path.read_bytes())

            events = []
            real_book_state = editor.ensure_book_state
            real_gpu_lock = editor._gpu_lock
            real_gpu_guard = editor.check_global_gpu_lock
            real_dismiss = editor._dismiss_pronunciation_losses

            @contextmanager
            def spy_book_state(data_dir, *args, **kwargs):
                events.append('book_lock_enter')
                with real_book_state(data_dir, *args, **kwargs):
                    try:
                        yield
                    finally:
                        events.append('book_lock_exit')

            class SpyGpuLock:
                def __enter__(self_inner):
                    events.append('gpu_lock_enter')
                    real_gpu_lock.acquire()
                    return self_inner
                def __exit__(self_inner, exc_type, exc, tb):
                    real_gpu_lock.release()
                    events.append('gpu_lock_exit')
                    return False

            def spy_gpu_guard(task_name):
                events.append(('gpu_guard', task_name))
                return real_gpu_guard(task_name)

            def spy_dismiss(req):
                events.append('dismiss')
                return real_dismiss(req)

            with patch_family(get_editor_family(), 'ensure_book_state', spy_book_state), \
                 patch_family(get_editor_family(), '_gpu_lock', SpyGpuLock()), \
                 patch_family(get_editor_family(), 'check_global_gpu_lock', spy_gpu_guard), \
                 patch.object(editor, '_dismiss_pronunciation_losses', spy_dismiss):
                ok = client.post(url, json=request)
            self.assertEqual(200, ok.status_code)
            self.assertEqual({'dismissed': True}, ok.json())
            self.assertEqual([
                'book_lock_enter', 'gpu_lock_enter', ('gpu_guard', 'audio'),
                'dismiss', 'book_lock_exit', 'gpu_lock_exit',
            ], events)
            self.assertFalse(report_path.exists())

    def test_changed_line_only_starts_fresh(self):
        for mode in MODES:
            for change in (dict(text='The bridge was open.'), dict(speaker='Carl'), dict(instruct='Firmly.'),
                           dict(focus_speaker='Carl'), dict(pause_after=300)):
                with self.subTest(mode=mode, change=change):
                    old = self.seed(LINES)
                    new = self.publish(mode, [{**LINES[0], **change}, LINES[1]])
                    self.assert_fresh(new[0], old)
                    self.assertEqual(change.get('pause_after', 250), new[0]['pause_after'])
                    self.assertEqual(old[1], new[1])

    def test_ambiguous_pair_resets_even_when_count_is_unchanged(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                entries = [LINES[0], *LINES]
                old = self.seed(entries)
                new = self.publish(mode, entries)
                for row in new[:2]:
                    self.assert_fresh(row, old)
                self.assertEqual(old[2], new[2])

    def test_editor_duplicate_resets_both_rows(self):
        for mode in ('review', 'app'):
            with self.subTest(mode=mode):
                rows = self.seed(LINES)
                rows[1].update(speaker=rows[0]['speaker'], text=rows[0]['text'])
                rows[1].pop('pronunciation_rules')
                self.manager.save_chunks(rows)
                try:
                    new = self.publish(mode, LINES)
                except KeyError as error:
                    self.fail(f'Publication tried to reuse a missing Editor row: {error}')
                for row in new:
                    self.assert_fresh(row, rows)

    def test_changed_back_never_resurrects_old_take(self):
        for mode in ('review', 'single', 'three', 'batch'):
            with self.subTest(mode=mode):
                old = self.seed(LINES)
                mid = self.publish(mode, [{**LINES[0], 'text': 'The bridge was open.'}, LINES[1]])
                self.assert_fresh(mid[0], old)
                self.assertEqual(old[1], mid[1])
                new = self.publish(mode, LINES)
                self.assert_fresh(new[0], old + mid)
                self.assertEqual(old[1], new[1])

    def test_script_pause_without_override_supplies_new_pause(self):
        old = self.seed(LINES)
        old[0]['pause_after'] = LINES[0]['pause_after']
        self.manager.save_chunks(old)
        new = self.publish('review', [{**LINES[0], 'pause_after': 900}, LINES[1]])
        self.assertEqual([{**old[0], 'pause_after': 900}, old[1]], new)

    def test_old_book_evidence_is_never_rebound(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                old = self.seed(LINES)
                for row in old:
                    self.manager._get_status_journal_locked().apply_update(row['uid'], {
                        '_retained_take': {**row['_retained_take'], 'book_token': '0'*64}})
                self.assertEqual('0'*64, self.manager.load_chunks()[0]['_retained_take']['book_token'])
                for row in self.publish(mode, LINES):
                    self.assert_fresh(row, old)
                current = self.seed(LINES)
                self.assertEqual(current, self.publish(mode, LINES))

    def test_timeline_is_resolved_at_the_final_position(self):
        for point in ('later', 'crossed', 'anchored', 'lost'):
            with self.subTest(point=point):
                old = self.seed(LINES)
                voices = json.loads(self.voices.read_bytes())
                change = dict(from_index=2 if point == 'later' else 1, character_style='quiet')
                if point in ('anchored', 'lost'):
                    change.update(from_uid=old[0]['uid'] if point == 'anchored' else 'missing')
                voices['Alice']['style_timeline'] = [change]
                self.voices.write_bytes(encode(voices))
                new = self.publish('review', [dict(speaker='Carl', text='A new line.'), *LINES])
                self.assert_fresh(new[0], old)
                self.assertEqual({**old[1], 'id': 2, 'source_entry_indices': [2]}, new[2])
                if point in ('crossed', 'lost'):
                    self.assert_fresh(new[1], old)
                else:
                    self.assertEqual({**old[0], 'id': 1, 'source_entry_indices': [1]}, new[1])

    def test_remapped_voice_only_invalidates_affected_line(self):
        old = self.seed(LINES)
        def remap(voices, mapping):
            return {**voices, 'Alice': {**voices['Alice'], 'voice': 'Serena'}}, 1
        binding.publish_controlled_script_edit(str(self.root), encode(LINES), encode(LINES),
            voice_config_path=str(self.voices), voice_mapping={'Alice': 'Alice'}, remap_voice_config=remap)
        new = self.manager.load_chunks()
        self.assert_fresh(new[0], old)
        self.assertEqual(old[1], new[1])

    def test_fallback_after_reset_rejects_neighbour(self):
        old = self.seed(LINES)
        voices = json.loads(self.voices.read_bytes())
        # Losing Ben's UID moves Alice's style point from index 1 to index 0.
        voices['Alice']['style_timeline'] = [
            dict(from_uid=old[1]['uid'], from_index=0, character_style='quiet')]
        self.voices.write_bytes(encode(voices))

        def remap(current, mapping):
            return {**current, 'Ben': {**current['Ben'], 'voice': 'Serena'}}, 1

        binding.publish_controlled_script_edit(str(self.root), encode(LINES), encode(LINES),
            voice_config_path=str(self.voices), voice_mapping={'Ben': 'Ben'}, remap_voice_config=remap)
        new = self.manager.load_chunks()
        self.assert_fresh(new[1], old)
        self.assert_fresh(new[0], old)

    def test_editor_fields_must_still_match_the_script(self):
        from literal_policy import bind_literal_chunks, bind_literal_policy, get_literal_policy
        policy = get_literal_policy(bind_literal_policy(LINES[0]['text'], LINES[:1]))
        for field in ('chapter_origin', 'literal', 'narrator_version', 'spoken', 'receipt_uid', 'audio_path'):
            with self.subTest(field=field):
                old = self.seed(LINES)
                if field == 'chapter_origin':
                    old[0]['chapter_origin']['is_heading'] = True
                elif field == 'literal':
                    old[0] = bind_literal_chunks(old[:1], policy)[0]
                elif field == 'receipt_uid':
                    old[0]['speech_verification']['uid'] = old[1]['uid']
                elif field == 'audio_path':
                    old[0]['audio_path'] = None
                else:
                    old[0][field] = 'v2' if field == 'narrator_version' else True
                self.manager.save_chunks(old)
                new = self.publish('review', LINES)
                self.assert_fresh(new[0], old)
                self.assertEqual(old[1], new[1])

    @unittest.skipUnless(os.name == 'posix' and os.geteuid() != 0, 'chmod requires non-root POSIX')
    def test_unreadable_audio_resets_only_its_row(self):
        import soundfile as sf
        wav = io.BytesIO()
        sf.write(wav, [0.1] * 2400, 24000, format='WAV')
        old = self.seed(LINES, audio=wav.getvalue())
        audio = self.root / old[0]['audio_path']
        audio.chmod(0)
        try:
            with self.assertRaises(PermissionError):
                audio.read_bytes()
            new = self.publish('review', LINES)
        finally:
            audio.chmod(0o600)
        self.assert_fresh(new[0], old)
        self.assertEqual(old[1], new[1])
        self.assertEqual(wav.getvalue(), audio.read_bytes())

    def test_stale_rule_or_missing_audio_resets_only_its_row(self):
        for reason in ('anchor', 'audio', 'delivery', 'indices', 'verification'):
            with self.subTest(reason=reason):
                old = self.seed(LINES)
                if reason == 'anchor':
                    old[0]['pronunciation_rules'][0]['uid'] = old[1]['uid']
                elif reason == 'audio':
                    (self.root / old[0]['audio_path']).unlink()
                elif reason == 'delivery':
                    old[0]['instruct'] = 'Edited.'
                elif reason == 'verification':
                    old[0]['speech_verification']['input_digest'] = '0'*64
                else:
                    old[0]['source_entry_indices'] = [1]
                self.manager.save_chunks(old)
                new = self.publish('review', LINES)
                self.assert_fresh(new[0], old)
                self.assertEqual(old[1], new[1])

    def test_changed_source_or_old_binding_never_lends_its_rows(self):
        for field in ('source_sha256', 'source_path_sha256', 'book_token',
                      'published_script_sha256', 'published_entries_sha256'):
            with self.subTest(field=field):
                old = self.seed(LINES)
                path = self.root / binding.BINDING_NAME
                path.write_bytes(encode({**json.loads(path.read_bytes()), field: '0'*64}))
                for row in self.publish('app', LINES):
                    self.assert_fresh(row, old)
                current = self.seed(LINES)
                self.assertEqual(current, self.publish('app', LINES))

    def test_unbound_review_and_pending_selection_reset_all_rows(self):
        for mode in ('review', 'app'):
            with self.subTest(mode=mode):
                old = self.seed(LINES)
                if mode == 'review':
                    (self.root / binding.BINDING_NAME).unlink()
                else:
                    state = self.root / 'state.json'
                    state.write_bytes(encode({**json.loads(state.read_bytes()), 'script_selection_pending': True}))
                for row in self.publish(mode, LINES):
                    self.assert_fresh(row, old)

    def test_identical_source_bytes_at_another_path_do_not_authorize_reuse(self):
        old = self.seed(LINES)
        other = self.root / 'other.txt'
        other.write_bytes(self.source.read_bytes())
        self.source = other
        for row in self.publish('single', LINES):
            self.assert_fresh(row, old)

    def test_missing_or_wrong_cli_token_refuses_and_changes_nothing(self):
        for kwargs in ({}, {'expected_token': '0'*64}):
            with self.subTest(kwargs=kwargs):
                self.seed(LINES)
                before = self.get_book_bytes()
                with self.assertRaisesRegex(ValueError, 'Book selection changed during script generation'):
                    single.publish_completed_generation(str(self.script), LINES[:1], {'status': 'verified'},
                        str(self.source), self.digest, data_dir=str(self.root), **kwargs)
                self.assertEqual(before, self.get_book_bytes())
                self.assertFalse(Path(single.get_generation_quality_path(str(self.script))).exists())

    def test_planned_rows_must_fit_the_retention_limit(self):
        from publication_chunks import get_publication_plan
        from take_retention import get_retained_take_bytes
        old = self.seed(LINES)
        # Admit the input normally, then exercise the output validator at its byte boundary.
        size = sum(get_retained_take_bytes(row) for row in old)
        with patch('take_retention.MAX_BOOK_RECEIPT_BYTES', size):
            self.assertEqual(old, get_publication_plan(self.manager, old, LINES, LINES, self.token, None)[0])
        with patch('take_retention.MAX_BOOK_RECEIPT_BYTES', size - 1):
            with self.assertRaisesRegex(ValueError, 'exceeds its book limit'):
                get_publication_plan(self.manager, old, LINES, LINES, self.token, None)

    def test_publication_rolls_back_snapshot_and_journal_with_script(self):
        old = self.seed(LINES)
        before = self.get_book_bytes()
        def interrupt():
            if not self.journal.exists():
                raise ValueError('late refusal')
        with self.assertRaisesRegex(ValueError, 'late refusal'):
            binding.publish_generated_script(str(self.root), self.token, str(self.source), self.digest,
                encode([LINES[1]]), expected_run_id='f'*32, before_replace=interrupt)
        self.assertEqual(before, self.get_book_bytes())
        self.assertEqual([{**old[1], 'id': 0, 'source_entry_indices': [0]}], self.publish('review', [LINES[1]]))

    def test_real_take_proof_survives_only_with_matching_dependencies(self):
        self.check_real_take_proof()

    def test_a_take_with_the_words_from_before_the_newer_sign_rules_survives(self):
        """Its proof holds the words that it says: nothing for "❤️", which says "heart" today."""
        def get_saved_reading(text, *_):
            return get_speech_normalization(text, SIGNS_OF_3768)
        text = 'She wrote that I ❤️ you, and I waited by the gate.'
        self.assertNotEqual(get_saved_reading(text), get_speech_normalization(text))

        @contextlib.contextmanager
        def render_as_saved():
            with patch('project.get_speech_normalization', get_saved_reading), \
                 patch('take_history_fixture.get_speech_normalization', get_saved_reading):
                yield
        self.check_real_take_proof(text, render_as_saved)

    def test_a_japanese_take_with_the_full_stop_from_before_4343_survives(self):
        """Its proof holds "」." at the end. Today's words end at "」"."""
        text = '「はい、そうです。では、行こう」'
        self.assertEqual(text, get_speech_normalization(text)['text'])
        saved = get_speech_normalization(text, SIGNS_OF_3768)
        self.assertEqual(text + '.', saved['text'])
        self.check_japanese_take(text, saved)

    def test_a_japanese_take_with_a_spoken_heart_from_before_4343_survives(self):
        text = '「はい、そうです❤️では、行こう」'
        saved = get_speech_normalization(text, SPEECH_BEFORE_4343)
        self.assertEqual('「はい、そうです heart では、行こう」.', saved['text'])
        self.assertEqual(saved['text'][:-1], get_speech_normalization(text)['text'])
        self.assertNotIn('heart', get_speech_normalization(text, SIGNS_OF_3768)['text'])

        # Old cuts kept the struck words and moved the tildes into a delivery hint.
        for script_text, instruct in ((text, ''), ('「~~はい、~~そうです❤️では、行こう」', ELONGATION_HINT)):
            with self.subTest(script_text=script_text):
                self.check_japanese_take(text, saved, script_text=script_text, instruct=instruct)

    def test_a_take_with_the_dropped_minus_of_an_amount_survives(self):
        """Its proof holds the words from before #4526."""
        text = 'He wrote that it lost £\u2212500 million in a year.'
        saved = get_speech_normalization(text, SPEECH_BEFORE_4343)
        self.assertEqual('He wrote that it lost £ 500 million in a year.', saved['text'])
        self.assertEqual('He wrote that it lost £-500 million in a year.', get_speech_normalization(text)['text'])
        self.check_japanese_take(text, saved)
        self.check_real_take_proof(text)  # and a take of today
        # After #4343 a Japanese quotation got no extra period.
        text = '「はい、そうです。それは£\u2212500です」'
        saved = get_speech_normalization(text, SPEECH_BEFORE_TCI3)
        self.assertEqual('「はい、そうです。それは£ 500です」', saved['text'])
        self.assertEqual(saved['text'] + '.', get_speech_normalization(text, SPEECH_BEFORE_4343)['text'])
        self.check_japanese_take(text, saved)

    def test_takes_with_long_numbers_keep_their_finished_audio(self):
        """Today's "$1,000,000,000,000,000,000.00" fits no window of 25 characters. The words of the take do."""
        from synthesis_settings import get_synthesis_window_settings
        from tests.test_take_publication import TakePublicationTests
        fixture_engine = TakePublicationTests.engine

        def engine(fixture):
            value = fixture_engine(fixture)
            value._synthesis_windows = get_synthesis_window_settings({
                'enabled': True, 'budgets': {'local.custom': {'max_chars': 25}},
            })
            return value

        for text, expected in (
                ('They budgeted $1,000,000,000,000,000,000.00 for the colony.',
                 'They budgeted 1,000,000,000,000,000,000 dollars for the colony.'),
                ('Listen from 1111111111111111111–2222222222222222222 hertz.',
                 'Listen from 1111111111111111111 to 2222222222222222222 hertz.')):
            with self.subTest(text=text), patch.object(TakePublicationTests, 'engine', engine):
                saved = get_speech_normalization(text, SPEECH_BEFORE_TCI3)
                self.assertEqual(expected, saved['text'])
                self.assertEqual(text, get_speech_normalization(text)['text'])
                self.check_japanese_take(text, saved)

    def test_a_rule_on_the_words_of_an_older_take_keeps_its_finished_audio(self):
        """An approved pronunciation is bound to all the words that the line had when the user approved it."""
        from pronunciation import get_occurrence_pronunciation_candidates
        for text, words, is_saved in (
                ('Ann pressed 1️⃣ and it lost £\u2212500 million.', 'Ann pressed 1 and it lost £ 500 million.', True),
                ('Ann pressed 1️⃣ for $1,000,000,000,000,000,000.00.',
                 'Ann pressed 1 for 1,000,000,000,000,000,000 dollars.', True),
                ('Ann pressed 1️⃣ now.', 'Ann pressed 2 now.', False)):
            def get_saved_candidates(prepared, uid, line, query, text=text, words=words):
                return get_occurrence_pronunciation_candidates(words if line == text else prepared, uid, line, query)
            grouped = [dict(LINES[0], text=text), LINES[1]]
            for has_audio in (True, False):
                with self.subTest(text=text, words=words, has_audio=has_audio), \
                     patch('pronunciation.get_occurrence_pronunciation_candidates', get_saved_candidates):
                    self.assertEqual(
                        is_saved, words == get_prelexicon_speech_normalization(text, SPEECH_BEFORE_TCI3)['text'])
                    self.assertNotEqual(words, get_prelexicon_speech_normalization(text)['text'])
                    old = self.seed(grouped)
                    self.assertEqual(text, old[0]['text'])
                    if not has_audio:  # so nothing says the words of that time
                        self.manager.save_chunks([{**old[0], 'audio_path': None, 'status': 'pending'}, old[1]])
                    new = self.publish('review', grouped)
                    self.assertEqual(old[1], new[1])
                    if is_saved and has_audio:
                        self.assertEqual(old[0], new[0])
                    else:
                        self.assert_fresh(new[0], old)

    def test_only_the_line_with_a_merged_range_is_made_again(self):
        """#4441: its audio says "35 days" for "3~5 days". All other lines keep theirs."""
        script = [LINES[0], dict(LINES[1], text='He waited 3~5 days.'), dict(LINES[0], text='Ann closed the gate.')]
        with patch('orsted_chunk_builder.extract_delivery_cues',
                   partial(extract_delivery_cues, keep_number_ranges=False)):
            old = self.seed(script)
        self.assertEqual('He waited 35 days.', old[1]['text'])
        new = self.publish('review', script)
        self.assertEqual([old[0], old[2]], [new[0], new[2]])
        self.assertEqual('He waited 3-5 days.', new[1]['text'])
        self.assert_fresh(new[1], old)

    def check_japanese_take(self, text, saved, **original):
        @contextlib.contextmanager
        def render_as_saved():
            with patch('project.get_speech_normalization', lambda *_: saved), \
                 patch('take_history_fixture.get_speech_normalization', lambda *_: saved):
                yield
        self.check_real_take_proof(text, render_as_saved, **original)

    def check_real_take_proof(self, text=None, rendering=contextlib.nullcontext, *, script_text=None, instruct=''):
        from tests.test_take_publication import TakePublicationTests
        fixture = TakePublicationTests()
        with fixture.fixture() as (root, manager, _, _), fixture.owner():
            engine = fixture.engine()
            Path(manager.voice_config_path).write_bytes(encode(
                {'NARRATOR': dict(type='custom', voice='Ryan', seed=42)}))
            Path(manager.config_path).write_bytes(encode({'tts': engine.get_model_settings()}))
            row = manager.load_chunks()[0]
            if text:
                manager.save_chunks([{**row, 'text': text, 'instruct': instruct}])
                row = manager.load_chunks()[0]
            script_text = script_text or row['text']
            source = root / 'source.txt'
            source.write_bytes(script_text.encode())
            state = root / 'state.json'
            state.write_bytes(encode({**json.loads(state.read_bytes()), 'input_file_path': str(source)}))
            selection = binding.capture_generation_selection(str(root), str(source))
            script = encode([{'text': script_text, 'speaker': row['speaker']}])
            Path(manager.script_path).write_bytes(script)
            (root / binding.BINDING_NAME).write_bytes(encode(binding.make_script_selection_binding(
                selection['book_token'], selection['source_sha256'], script, source_path=str(source))))
            with rendering():
                parent, admission = fixture.admission(manager, engine, row)
                pcm, _, synthesis, observed = fixture.render(root, engine, parent, row)
                manager._publish_generated_chunk_audio({**row, '_synthesis_receipt': synthesis,
                    '_speech_input': observed}, str(pcm), 'NARRATOR',
                    recovery_parent=parent, publication_admission=admission)
            origin = manager.load_chunks()[0]
            proof = origin['take_publication']
            self.assertEqual(3, proof['version'])
            binding.publish_controlled_script_edit(str(root), script, script)
            self.assertEqual(origin, manager.load_chunks()[0])
            for key in (*proof['dependencies'], 'speech_sha256', 'synthesis_sha256', 'book_token', 'audio'):
                with self.subTest(key=key):
                    altered = dict(proof)
                    if key in proof['dependencies']:
                        altered['dependencies'] = {**proof['dependencies'], key: '0'*64}
                    elif key == 'audio':
                        altered['audio'] = {**proof['audio'], 'sha256': '0'*64}
                    else:
                        altered[key] = '0'*64
                    manager.save_chunks([{**origin, 'take_publication': altered}])
                    binding.publish_controlled_script_edit(str(root), script, script)
                    self.assert_fresh(manager.load_chunks()[0], [origin])
