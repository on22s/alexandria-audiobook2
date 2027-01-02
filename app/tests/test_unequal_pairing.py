"""Paired lists of different lengths stop the work, so that no row disappears (#3807).

Another function promises the equal lengths at each of these places. The app
keeps that promise today. These tests break it on purpose: a plain `zip()` then
dropped the last row, the last line of text or the last file check in silence.
"""
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import book_state_transaction as books
import compact_pass1
import project_scope_exports as exports
import readalong_export
import talhand_export_builders
import review_script
import three_pass_generate as three_pass
from generate_script import LLMGenParams
from routers import script as script_module
from tests.test_readalong_r2 import _FixtureMixin
from tests import test_script_recovery as recovery_cases
import ruijerd_script_recovery_admission
import ghislaine_book_path_identity
import ghislaine_book_journal
import ghislaine_book_workspace_cleanup
import ghislaine_book_transaction_recovery
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY

UNEQUAL = r'zip\(\) argument 2 is (shorter|longer) than argument 1'


class TextRowTests(unittest.TestCase):
    ROWS = [{'speaker': 'NARRATOR', 'text': 'The door was open.', 'instruct': ''},
            {'speaker': 'Ada', 'text': 'Is anyone there?', 'instruct': 'calm'}]

    def test_every_unit_of_the_text_needs_a_label(self):
        with self.assertRaisesRegex(ValueError, UNEQUAL):
            compact_pass1.entries_from_labels(['One.', 'Two.'], ['NARRATOR'], lambda _unit: {'regions': []})

    def test_every_reviewed_row_needs_a_template(self):
        templates = [list(row) for row in self.ROWS]
        self.assertEqual(self.ROWS, review_script.get_review_rows_in_templates_order(self.ROWS, templates))
        with self.assertRaisesRegex(ValueError, UNEQUAL):
            review_script.get_review_rows_in_templates_order(self.ROWS, templates[:1])

    def test_every_row_of_a_review_batch_needs_an_answer(self):
        labels = [{'speaker': row['speaker'], 'instruct': row['instruct']} for row in self.ROWS]
        self.assertEqual(2, len(review_script.get_review_labelled_entries(self.ROWS, labels)[0]))
        with self.assertRaisesRegex(ValueError, UNEQUAL):
            review_script.get_review_labelled_entries(self.ROWS, labels[:1])


class GeneratedScriptTests(unittest.TestCase):
    """A step that answers for too few lines stops the run. The windows before it stay saved."""
    ROWS = [{'type': 'NARRATOR', 'text': 'A quiet morning.'},
            {'type': 'SPOKEN', 'text': 'Then a voice spoke.'},
            {'type': 'SPOKEN', 'text': 'Nobody moved.'}]

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = str(Path(folder.name) / 'book.json')
        self.asked = {'speakers': [], 'delivery': []}

    def _run(self, *, lose_speaker=None, lose_delivery=None):
        def answer(step, batch, field, value, lost):
            self.asked[step] += [row['text'] for row in batch]
            rows = [{**{k: v for k, v in row.items() if k != 'type'}, field: value(row)} for row in batch]
            return rows[:-1] if lost in [row['text'] for row in batch] else rows

        def speakers(_client, _model, batch, _params, *_args, **_kwargs):
            rows = answer('speakers', batch, 'speaker',
                          lambda row: 'NARRATOR' if row['type'] == 'NARRATOR' else 'ALICE', lose_speaker)
            return rows, [1.0] * len(rows)

        def delivery(_client, _model, batch, _params, **_kwargs):
            return answer('delivery', batch, 'instruct', lambda _row: 'Calm.', lose_delivery)

        # The next run checks these rows against the marks, so the speech is quoted in the source (#4872).
        source = ' '.join(f"“{row['text']}”" if row['type'] == 'SPOKEN' else row['text'] for row in self.ROWS)
        params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off')
        with patch_family(THREE_PASS_FAMILY, 'segment_chunk_adaptively', return_value=self.ROWS), \
             patch.object(three_pass, 'attribute_batch_voted', side_effect=speakers), \
             patch_family(THREE_PASS_FAMILY, 'instruct_batch', side_effect=delivery), \
             patch_family(THREE_PASS_FAMILY, 'BATCH_SIZE', 1), \
             contextlib.redirect_stdout(io.StringIO()):
            return three_pass.run_three_pass(None, 'fixture', source, params, 6000,
                                             output_path=self.output, attribute_batch_size=1)

    def test_a_lost_speaker_stops_the_run_and_the_next_run_continues(self):
        with self.assertRaisesRegex(RuntimeError, 'speaker step returned 0 answers for 1 lines.*is saved.*run again'):
            self._run(lose_speaker='Nobody moved.')
        self.assertEqual(['Then a voice spoke.', 'Nobody moved.'], self.asked['speakers'])
        self.asked['speakers'].clear()
        result = self._run()
        self.assertEqual(['Nobody moved.'], self.asked['speakers'])
        self.assertEqual([row['text'] for row in self.ROWS], [row['text'] for row in result])

    def test_a_lost_delivery_note_stops_the_run_and_the_next_run_continues(self):
        with self.assertRaisesRegex(RuntimeError, 'delivery step returned .* answers for .*is saved.*run again'):
            self._run(lose_delivery='Nobody moved.')
        self.asked['speakers'].clear()
        result = self._run()
        self.assertEqual([], self.asked['speakers'])
        self.assertEqual([row['text'] for row in self.ROWS], [row['text'] for row in result])
        self.assertEqual(['Calm.'] * 3, [row['instruct'] for row in result])

    def test_every_line_of_a_speaker_batch_needs_an_answer(self):
        answers = [{'speaker': 'NARRATOR'}, {'speaker': 'ALICE'}, {'speaker': 'NARRATOR'}]
        named = three_pass.get_named_from_answer(self.ROWS, answers)
        self.assertEqual(['NARRATOR', 'ALICE', 'NARRATOR'], [row['speaker'] for row in named])
        for wrong in (answers[:2], answers + answers[:1]):
            with self.assertRaisesRegex(RuntimeError, f'returned {len(wrong)} answers for 3 lines'):
                three_pass.get_named_from_answer(self.ROWS, wrong)

    def test_a_delivery_retry_with_too_few_notes_changes_nothing(self):
        rows = [{'speaker': 'NARRATOR', 'text': row['text'], 'instruct': 'Plain.', 'instruct_unchecked': True}
                for row in self.ROWS]
        params = LLMGenParams(max_tokens=500, structured_output='off')
        with patch_family(THREE_PASS_FAMILY, 'instruct_batch', side_effect=lambda _c, _m, batch, *_a, **_k: batch[:-1]), \
             self.assertRaisesRegex(RuntimeError, 'returned 2 answers for 3 lines. The script was not changed'):
            three_pass.retry_delivery_instructions(None, 'fixture', rows, params)
        self.assertEqual([True] * 3, [row['instruct_unchecked'] for row in rows])


class PastedSpeakerTests(unittest.TestCase):
    """A pasted answer for a batch of speakers that failed."""

    _run = recovery_cases.RecoveryTests._run

    def test_every_line_of_the_batch_needs_a_speaker(self):
        answer = script_module.InjectSegmentationRequest(entries=[
            {'n': 0, 'speaker': 'HOLMES'}, {'n': 1, 'speaker': 'NARRATOR'}, {'n': 2, 'speaker': 'WATSON'}])
        with patch.object(ruijerd_script_recovery_admission, 'get_pass2_recovery_destination', return_value=[1, 2, 3, 4]), \
             self.assertRaisesRegex(ValueError, UNEQUAL):
            self._run(script_module.generate_script_inject, answer,
                      writer=recovery_cases._write_failed_attribute_run)


class ReadAlongTests(_FixtureMixin, unittest.TestCase):
    def test_every_line_of_the_sidecar_needs_a_time_range(self):
        folder = self._mkdtmp()
        _editor, manager = self._fixture(folder)
        assemble = talhand_export_builders._assemble_with_store

        def lose_a_range(*args):
            data, fresh = assemble(*args)
            self.assertGreater(len(data['timeline']), 1)
            return {**data, 'bounds': data['bounds'][:-1]}, fresh

        with patch.object(talhand_export_builders, '_assemble_with_store', side_effect=lose_a_range):
            done, message = readalong_export.build_sidecar_export(manager, lambda: False)
        self.assertFalse(done)
        self.assertRegex(message, UNEQUAL)
        self.assertFalse(Path(readalong_export.get_sidecar_output_path(folder)).exists())


class BookFileTests(unittest.TestCase):
    """The checks of a book's files before its backups are deleted."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = [{'path': name, 'existed': True, 'old_sha256': None, 'new_sha256': None}
                     for name in ('first.json', 'second.json')]
        self.targets = [self.root / row['path'] for row in self.rows]
        # The second file is still there, so its check must refuse.
        self.targets[1].write_bytes(b'changed')

    def test_every_replaced_file_is_checked(self):
        budget = SimpleNamespace(cancel_check=None)
        with self.assertRaisesRegex(ValueError, 'removal changed'):
            ghislaine_book_workspace_cleanup._verify_committed_stream_targets(self.rows, self.targets, budget)
        with self.assertRaisesRegex(ValueError, UNEQUAL):
            ghislaine_book_workspace_cleanup._verify_committed_stream_targets(self.rows, self.targets[:1], budget)

    def test_every_file_is_checked_before_a_cleanup(self):
        with self.assertRaisesRegex(ValueError, 'target changed'):
            ghislaine_book_workspace_cleanup._validate_byte_cleanup_targets(self.rows, self.targets, 'committed')
        with self.assertRaisesRegex(ValueError, UNEQUAL):
            ghislaine_book_workspace_cleanup._validate_byte_cleanup_targets(self.rows, self.targets[:1], 'committed')

    def test_every_backup_is_checked_before_a_cleanup(self):
        workspace = self.root / 'workspace'
        workspace.mkdir()
        with self.assertRaisesRegex(ValueError, 'removal changed'):
            ghislaine_book_transaction_recovery._validate_committed_byte_backups(workspace, self.rows, self.targets)
        with self.assertRaisesRegex(ValueError, UNEQUAL):
            ghislaine_book_transaction_recovery._validate_committed_byte_backups(workspace, self.rows, self.targets[:1])

    def test_every_file_is_checked_beside_a_recovered_export_list(self):
        data = {'entries': self.rows, 'export_rollback': {'ledger': {'new_file_identity': [1, 2]}}}
        with patch_family((ghislaine_book_path_identity, ghislaine_book_journal, ghislaine_book_workspace_cleanup, books), '_book_target_version', return_value=(1, 2)), \
             patch_family((ghislaine_book_path_identity, ghislaine_book_workspace_cleanup, ghislaine_book_transaction_recovery), '_validate_byte_replacement'):
            with self.assertRaisesRegex(ValueError, 'target changed'):
                ghislaine_book_workspace_cleanup._is_recovered_export_ledger_installed(self.root, data, self.targets, None)
            with self.assertRaisesRegex(ValueError, UNEQUAL):
                ghislaine_book_workspace_cleanup._is_recovered_export_ledger_installed(self.root, data, self.targets[:1], None)

    def test_every_replaced_export_needs_its_version(self):
        with self.assertRaisesRegex(ValueError, UNEQUAL):
            exports.get_saved_book_rollback_receipts(self.root, self.rows, [(0,) * 5])


if __name__ == '__main__':
    unittest.main()
