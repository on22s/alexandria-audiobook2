"""Paired lists of different lengths stop the work, so that no row disappears (#3807).

Another function promises the equal lengths at each of these places. The app
keeps that promise today. These tests break it on purpose: a plain `zip()` then
dropped the last row, the last line of text or the last file check in silence.
"""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import book_state_transaction as books
import compact_pass1
import project_scope_exports as exports
import readalong_export
import review_script
from routers import script as script_module
from tests.test_readalong_r2 import _FixtureMixin
from tests import test_script_recovery as recovery_cases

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


class PastedSpeakerTests(unittest.TestCase):
    """A pasted answer for a batch of speakers that failed."""

    _run = recovery_cases.RecoveryTests._run

    def test_every_line_of_the_batch_needs_a_speaker(self):
        answer = script_module.InjectSegmentationRequest(entries=[
            {'n': 0, 'speaker': 'HOLMES'}, {'n': 1, 'speaker': 'NARRATOR'}, {'n': 2, 'speaker': 'WATSON'}])
        with patch.object(script_module, 'get_pass2_recovery_destination', return_value=[1, 2, 3, 4]), \
             self.assertRaisesRegex(ValueError, UNEQUAL):
            self._run(script_module.generate_script_inject, answer,
                      writer=recovery_cases._write_failed_attribute_run)


class ReadAlongTests(_FixtureMixin, unittest.TestCase):
    def test_every_line_of_the_sidecar_needs_a_time_range(self):
        folder = self._mkdtmp()
        _editor, manager = self._fixture(folder)
        assemble = readalong_export._assemble_with_store

        def lose_a_range(*args):
            data, fresh = assemble(*args)
            self.assertGreater(len(data['timeline']), 1)
            return {**data, 'bounds': data['bounds'][:-1]}, fresh

        with patch.object(readalong_export, '_assemble_with_store', side_effect=lose_a_range):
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
            books._verify_committed_stream_targets(self.rows, self.targets, budget)
        with self.assertRaisesRegex(ValueError, UNEQUAL):
            books._verify_committed_stream_targets(self.rows, self.targets[:1], budget)

    def test_every_file_is_checked_before_a_cleanup(self):
        with self.assertRaisesRegex(ValueError, 'target changed'):
            books._validate_byte_cleanup_targets(self.rows, self.targets, 'committed')
        with self.assertRaisesRegex(ValueError, UNEQUAL):
            books._validate_byte_cleanup_targets(self.rows, self.targets[:1], 'committed')

    def test_every_backup_is_checked_before_a_cleanup(self):
        workspace = self.root / 'workspace'
        workspace.mkdir()
        with self.assertRaisesRegex(ValueError, 'removal changed'):
            books._validate_committed_byte_backups(workspace, self.rows, self.targets)
        with self.assertRaisesRegex(ValueError, UNEQUAL):
            books._validate_committed_byte_backups(workspace, self.rows, self.targets[:1])

    def test_every_file_is_checked_beside_a_recovered_export_list(self):
        data = {'entries': self.rows, 'export_rollback': {'ledger': {'new_file_identity': [1, 2]}}}
        with patch.object(books, '_book_target_version', return_value=(1, 2)), \
             patch.object(books, '_validate_byte_replacement'):
            with self.assertRaisesRegex(ValueError, 'target changed'):
                books._is_recovered_export_ledger_installed(self.root, data, self.targets, None)
            with self.assertRaisesRegex(ValueError, UNEQUAL):
                books._is_recovered_export_ledger_installed(self.root, data, self.targets[:1], None)

    def test_every_replaced_export_needs_its_version(self):
        with self.assertRaisesRegex(ValueError, UNEQUAL):
            exports.get_saved_book_rollback_receipts(self.root, self.rows, [(0,) * 5])


if __name__ == '__main__':
    unittest.main()
