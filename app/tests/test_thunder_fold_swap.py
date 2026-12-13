"""Inspect the training rows written by the fold-swap CLI on synthetic PDNC data."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments import build_thunder_fold_swap as fold
from three_pass_generate import build_window_surround


def write_book(folder, entries):
    folder.mkdir(parents=True)
    (folder / 'character_info.csv').write_text('Main Name,Aliases\nClara,["C"]\n', encoding='utf-8')
    source = ''
    with (folder / 'quotation_info.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['speaker', 'quoteByteSpans', 'quoteText'])
        for entry in entries:
            start = len(source)
            source += entry['text']
            if entry['type'] == 'SPOKEN':
                writer.writerow(['C', [[start, len(source)]], entry['text']])
            source += '\n\n'
    (folder / 'novel_text.txt').write_text(source, encoding='utf-8')


def narration(text):
    return {'type': 'NARRATOR', 'text': text}


def speech(text):
    return {'type': 'SPOKEN', 'text': text}


class FoldSwapTests(unittest.TestCase):
    def build_rows(self, entries):
        # Only the split identifiers come from the historical manifest.
        manifest = Path(__file__).resolve().parents[2] / (
            'ab_test_runtime/evidence/thunder_campaign_20260929/fold_training_manifest.json')
        split = json.loads(manifest.read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in split['train_books'] + split['evaluation_books']:
                write_book(root / 'data' / name, entries)
            out = root / 'out'
            with patch.object(sys, 'argv', ['build', '--pdnc', str(root), '--out', str(out)]), \
                    patch('sys.stdout', new_callable=io.StringIO):
                fold.main()
            data = (out / 'train_windows.jsonl').read_bytes()
            built = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(built['data_sha256'], hashlib.sha256(data).hexdigest())
            rows = [json.loads(line) for line in data.splitlines()]
            self.assertEqual({row['book'] for row in rows}, {'pdnc_' + b for b in split['train_books']})
            return rows, built

    def get_before(self, row):
        return row['user'].split('BEFORE THE PASSAGE (evidence only, never attribute):\n')[1].split(
            '\n\nPASSAGE:\n')[0]

    def test_issue_example_precedes_the_question_in_reading_order(self):
        # Align the question with the first entry of the second window.
        history = [narration('Day %d.' % i) for i in range(23)]
        history += [narration('Rain fell on the slate roof.'), narration('Clara set the lantern on the sill.')]
        rows, manifest = self.build_rows(history + [speech('Did you lock the shed?')])
        self.assertEqual(len(rows), 9)
        for row in rows:
            self.assertEqual(self.get_before(row), ' '.join(e['text'] for e in history))
            self.assertIn('|0|"Did you lock the shed?"|0|', row['user'])
            self.assertEqual(json.loads(row['completion']), [{'n': 0, 'speaker': 'CLARA'}])
        self.assertEqual(manifest['builder_sha256'], hashlib.sha256(Path(fold.__file__).read_bytes()).hexdigest())

    def test_keep_last_2000_characters_even_when_boundary_splits_an_entry(self):
        history = [narration(f'Paragraph {i}. ' + 'abçde' * 40) for i in range(25)]
        rows, _ = self.build_rows(history + [speech('Ready?')])
        expected = ' '.join(e['text'] for e in history)[-2000:]
        for row in rows:
            self.assertEqual(self.get_before(row), expected)

    def test_mixed_context_matches_app_on_both_sides(self):
        entries = [narration('Early.')] * 24 + [speech('Wait!'), speech('Now.')]
        entries += [narration('Step.')] * 24 + [speech('Done.'), narration('Later.')]
        rows, _ = self.build_rows(entries)
        expected = build_window_surround(entries, range(25, 50), 2000)
        self.assertEqual(len(rows), 27)
        for first, middle, last in zip(rows[::3], rows[1::3], rows[2::3], strict=True):
            self.assertNotIn('BEFORE THE PASSAGE', first['user'])
            self.assertEqual(self.get_before(middle), expected['before'])
            self.assertIn('AFTER THE PASSAGE (evidence only, never attribute):\n'
                          + expected['after'] + '\n\n', middle['user'])
            self.assertNotIn('AFTER THE PASSAGE', last['user'])
            self.assertEqual(json.loads(last["completion"]),
                             [{"n": 0, "speaker": "CLARA"}, {"n": 1, "speaker": "NARRATOR"}])
            self.assertEqual(self.get_before(last), build_window_surround(entries, [50, 51], 2000)['before'])
