"""Inspect the training rows written by the fold-swap CLI on synthetic PDNC data."""
import csv
import gzip
import hashlib
import io
import json
import random
import types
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


ARCHIVE = 'ab_test_runtime/evidence/thunder_campaign_20260929/build_window25_michel2_full_20260924.py.gz'
WORDS = ['lamp', 'river', 'été', '春', 'naïve', '|3|', '[4]', '"', '\\', 'x', '“q”', 'tab\tbed']


def write_stress_book(folder, rng, count):
    """Overlaps, special speakers, bad spans and long narration, all synthetic."""
    folder.mkdir(parents=True)
    with (folder / 'character_info.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['Main Name', 'Aliases'])
        for name, aliases in (('Clara', "['C', 'Miss Clara']"), ('Bram', "['B']"), ('Dov', 'not-a-list ['),
                              ('', "['ghost']"), ('UNKNOWN', '[]')):
            writer.writerow([name, aliases])
    words = lambda n: ' '.join(rng.choice(WORDS) for _ in range(n))
    source, rows = '', []
    for _ in range(count):
        kind = rng.random()
        if kind < 0.6:
            source += words(rng.randint(1, 30)) + '\n\n'
        elif kind < 0.85:
            source += '\n\n'.join(words(rng.randint(1, 40)) for _ in range(3)) + '\n\n'
        elif kind < 0.95:
            source += 'z' * rng.randint(1300, 2600) + '\n\n'
        text = words(rng.randint(1, 12))
        start, source = len(source), source + text
        end = len(source)
        shape = rng.random()
        spans = ('garbage(' if shape < 0.05 else json.dumps([[start, end + 10 ** 7]]) if shape < 0.08
                 else json.dumps([[start + (end - start) // 2, end], [start, start + (end - start) // 2]])
                 if shape < 0.14 and end - start > 4 else json.dumps([[start, end]]))
        speaker = rng.choice(['clara', 'c', 'MISS CLARA', 'Bram', 'b', 'Dov', 'UNKNOWN', 'nobody', ''])
        rows.append([speaker, spans, text if rng.random() > 0.03 else '   '])
        if rng.random() < 0.06 and end - start > 3:
            rows.append(['Bram', json.dumps([[start + 1, end - 1]]), text[1:-1] or 'x'])
        source += rng.choice(['\n\n', ' ', ' said she. ', ''])
    source += words(50) + '\n\n' + 'tail ' * rng.randint(0, 900)
    rng.shuffle(rows)
    with (folder / 'quotation_info.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['speaker', 'quoteByteSpans', 'quoteText'])
        writer.writerows(rows)
    (folder / 'novel_text.txt').write_text(source, encoding='utf-8')


def load_archived_builder_with_forward_context(root):
    """The archived builder with only its two context lines corrected."""
    raw = gzip.decompress((root / ARCHIVE).read_bytes()).decode()
    old_before = 'before = " ".join(e["text"] for e in entries[:start][::-1])[:SURROUND][::-1]'
    old_after = 'after = " ".join(e["text"] for e in entries[start + len(window):])[:SURROUND]'
    quoted = '(("\\u201c" + e["text"] + "\\u201d") if e["type"] == "SPOKEN" else e["text"])'
    assert raw.count(old_before) == 1 and raw.count(old_after) == 1
    raw = raw.replace(old_before, f'before = " ".join({quoted} for e in entries[:start])[-SURROUND:]')
    raw = raw.replace(old_after, f'after = " ".join({quoted} for e in entries[start + len(window):])[:SURROUND]')
    module = types.ModuleType('archived_window25_builder')
    exec(compile(raw, ARCHIVE, 'exec'), module.__dict__)
    return module


class FoldSwapArchiveParityTests(unittest.TestCase):
    def test_rows_match_the_archived_builder_apart_from_context_order(self):
        root = Path(__file__).resolve().parents[2]
        split = json.loads((root / 'ab_test_runtime/evidence/thunder_campaign_20260929/'
                                    'fold_training_manifest.json').read_text(encoding='utf-8'))
        archived = load_archived_builder_with_forward_context(root)
        self.assertEqual(set(split['train_books']), archived.EVAL_BOOKS)
        # One book passes the 200-quote sample cap; the rest stay small.
        sizes = dict(zip(sorted(split['train_books']), [5, 30, 201, 40, 12, 60, 25, 8, 3], strict=True))
        with tempfile.TemporaryDirectory() as tmp:
            pdnc = Path(tmp)
            for name in split['train_books'] + split['evaluation_books']:
                write_stress_book(pdnc / 'data' / name, random.Random(name), sizes.get(name, 3))
            out = pdnc / 'out'
            seeds, samples = [], []

            class RecordingRandom(random.Random):
                def __init__(self, seed):
                    seeds.append(seed)
                    super().__init__(seed)

                def sample(self, population, k):
                    samples.append((len(population), k))
                    return super().sample(population, k)

            with patch.object(sys, 'argv', ['build', '--pdnc', str(pdnc), '--out', str(out)]), \
                    patch('sys.stdout', new_callable=io.StringIO), patch.object(fold.random, 'Random', RecordingRandom):
                fold.main()
            # The archived run used one generator with this seed and at most 200 quotes per book.
            self.assertEqual([20260924], seeds)
            self.assertTrue(any(n > 200 and k == 200 for n, k in samples), samples)
            self.assertTrue(all(k == min(200, n) for n, k in samples), samples)
            built = [json.loads(line) for line in (out / 'train_windows.jsonl').read_text(encoding='utf-8').splitlines()]
            archived.PDNC = pdnc
            expected, rng = [], random.Random(20260924)
            for book in sorted(archived.EVAL_BOOKS):
                with (pdnc / 'data' / book / 'quotation_info.csv').open(encoding='utf-8-sig') as handle:
                    count = sum(1 for _ in csv.DictReader(handle))
                indexes = set(rng.sample(range(count), min(200, count)))
                entries, positions, roster, _ = archived.source_entries(book, indexes)
                starts = sorted({positions[i] // 25 * 25 for i in indexes if i in positions})
                expected.extend(row for start in starts if (row := archived.make_example(book, entries, start, roster)))
        self.assertGreater(len(expected), 20)
        self.assertEqual(len(expected), len(built))
        for index, (want, got) in enumerate(zip(expected, built, strict=True)):
            self.assertEqual(want, got, index)
