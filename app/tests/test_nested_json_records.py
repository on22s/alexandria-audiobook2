"""A nested file gets the answer of a damaged file from each command line script (#4134).

Python 3.10 cannot read about 1,000 levels. It raises RecursionError, which is not a ValueError.
Python 3.14 reads about 50,000 levels, but it cannot save 1,000 of them again.
"""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, 'path', [str(ROOT), *sys.path]):
    import alexandria_batch_processor as batch
    import alexandria_run_manifest as manifest
    import alexandria_zip_publication as publication
    import corpus_alignment_prescan as prescan
    import run_stage4_checkpoint as stage4

IDENTITY = {'audio': {'path': 'a.wav', 'sha256': 'ab' * 32}, 'source': None, 'options': {}}
LIST, TABLE = ('[', ']'), ('{"a":', '}')


def nest(shape, depth):
    return shape[0] * depth + '1' + shape[1] * depth


def for_each_nested_file(test):
    """Depths over the limit, over what Python 3.10 reads, over what Python 3.14 writes, and over what any Python reads."""
    rule = given(shape=st.sampled_from((LIST, TABLE)), depth=st.integers(101, 3000))
    for depth in (300, 1200, 200000):
        for shape in (LIST, TABLE):
            test = example(shape=shape, depth=depth)(test)
    return rule(test)


class NestedRecordTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()

    def make_folder(self):
        return Path(tempfile.mkdtemp(dir=self.folder))

    def write_run_manifest(self, extra, artifacts=None):
        folder = self.make_folder()
        (folder / manifest.MANIFEST_NAME).write_text(
            '{"identity": %s, "artifacts": %s, "extra": %s}' % (json.dumps(IDENTITY), json.dumps(artifacts or {}), extra))
        return folder

    def write_transcript(self, folder, extra):
        path = folder / 'asr_segments.json'
        path.write_text('{"detected_lang": "en", "word_segments": [], "extra": %s}' % extra)
        return path

    def write_stopped_exchange(self, journal='1', volumes='1'):
        """A run stopped after its record was saved and before it moved a ZIP."""
        folder = self.make_folder()
        output, workspace = folder / 'b.zip', folder / '.b.zip.volumes-stage-abcd1234'
        (workspace / 'next').mkdir(parents=True)
        (workspace / 'previous').mkdir()
        files = {output: b'old', workspace / 'next/b.zip': b'new',
                 workspace / 'next/b.zip.volumes.json': ('{"volumes": ["b.zip"], "extra": %s}' % volumes).encode()}
        for path, content in files.items():
            path.write_bytes(content)
        old, new, names = (hashlib.sha256(content).hexdigest() for content in files.values())
        document = {'version': 1, 'output': 'b.zip', 'workspace': workspace.name, 'phase': 'prepared',
                    'originals': {'b.zip': old, 'b.zip.volumes.json': None},
                    'replacements': {'b.zip': new, 'b.zip.volumes.json': names}}
        (folder / 'b.zip.volumes.pending.json').write_text('%s, "extra": %s}' % (json.dumps(document)[:-1], journal))
        return output

    def get_files(self, folder):
        return {path.relative_to(folder): path.read_bytes() for path in folder.rglob('*')
                if path.is_file() and not path.name.endswith('.lock')}

    @for_each_nested_file
    def test_a_run_manifest_is_refused_before_it_is_saved_again(self, shape, depth):
        folder = self.write_run_manifest(nest(shape, depth))
        transcript = self.write_transcript(folder, '1')
        before = self.get_files(folder)
        for step in (lambda: manifest.get_manifest(folder),
                     lambda: manifest.ensure_run_manifest(folder, IDENTITY, fresh=False),
                     lambda: manifest.is_verified_artifact(folder, IDENTITY, 'asr', transcript),
                     lambda: manifest.mark_artifact_complete(folder, IDENTITY, 'asr', transcript)):
            with self.assertRaisesRegex(manifest.RunStateError, 'Unreadable run manifest'):
                step()
        self.assertEqual(manifest.SavedWork(folder, None, 0), manifest.get_saved_work(folder))
        self.assertEqual(before, self.get_files(folder))

    @for_each_nested_file
    def test_a_record_of_a_stopped_exchange_is_refused_before_a_file_moves(self, shape, depth):
        output = self.write_stopped_exchange(journal=nest(shape, depth))
        before = self.get_files(output.parent)
        with self.assertRaisesRegex(publication.ZipPublicationError, 'Invalid ZIP publication journal'):
            publication.ensure_recovered_zip_family(output)
        self.assertEqual(before, self.get_files(output.parent))

    def test_a_script_reads_its_records_without_the_app_on_the_path(self):
        folder = self.write_run_manifest(nest(LIST, 1200))
        code = ('import sys; sys.path.insert(0, sys.argv[1]); import alexandria_run_manifest as manifest\n'
                'try: manifest.get_manifest(sys.argv[2])\n'
                'except manifest.RunStateError as error: print(error)')
        result = subprocess.run([sys.executable, '-I', '-c', code, str(ROOT), str(folder)], capture_output=True, text=True)
        self.assertEqual('', result.stderr)
        self.assertIn('Unreadable run manifest', result.stdout)

    def test_a_record_with_few_levels_is_read_and_saved_again(self):
        """The limit refuses no record that a script wrote."""
        extra = nest(TABLE, 50)
        folder = self.write_run_manifest(extra)
        transcript = self.write_transcript(folder, extra)
        manifest.mark_artifact_complete(folder, IDENTITY, 'asr', transcript)
        self.assertTrue(manifest.is_verified_artifact(folder, IDENTITY, 'asr', transcript))
        self.assertEqual(json.loads(extra), manifest.get_manifest(folder)['extra'])
        output = self.write_stopped_exchange(journal=extra, volumes=extra)
        publication.ensure_recovered_zip_family(output)
        self.assertEqual({Path('b.zip'): b'old'}, self.get_files(output.parent))

    def test_a_file_that_no_python_can_read_is_an_invalid_artifact(self):
        for shape in (LIST, TABLE):
            with self.subTest(shape=shape):
                extra = nest(shape, 200000)
                folder = self.write_run_manifest('1')
                transcript = self.write_transcript(folder, extra)
                before = self.get_files(folder)
                with self.assertRaisesRegex(manifest.RunStateError, 'Invalid asr artifact'):
                    manifest.mark_artifact_complete(folder, IDENTITY, 'asr', transcript)
                self.assertEqual(before, self.get_files(folder))
                folder = self.write_run_manifest('1', {'asr': manifest.get_file_identity(transcript)})
                self.assertFalse(manifest.is_verified_artifact(folder, IDENTITY, 'asr', transcript))

                output = self.write_stopped_exchange(volumes=extra)
                before = self.get_files(output.parent)
                with self.assertRaisesRegex(publication.ZipPublicationError, 'Invalid recorded ZIP manifest'):
                    publication.ensure_recovered_zip_family(output)
                self.assertEqual(before, self.get_files(output.parent))

                marker = self.make_folder() / 'b.zip.complete.json'
                marker.write_text('{"volumes": ["b.zip"], "source": %s}' % extra)
                self.assertEqual([], batch.get_completed_volumes('a.wav', str(marker)[:-len('.complete.json')]))

                artifact = self.make_folder() / 'artifact.json'
                artifact.write_text('{"status": "complete", "rows": %s}' % extra)
                with self.assertRaisesRegex(stage4.ArtifactValidationError, 'cannot read'):
                    stage4.validate_stage4_artifact(str(artifact), 1)

    def run_prescan(self, pairs, write_report=None):
        folder = self.make_folder()
        (folder / 'pairs.json').write_text(pairs)
        arguments = ['prescan', '--repo', str(folder), '--pairs', str(folder / 'pairs.json'),
                     '--output-dir', str(folder / 'output')]

        def run(command, **options):
            write_report(Path(command[command.index('--alignment-report') + 1]))
            return SimpleNamespace(returncode=0)

        error = io.StringIO()
        with patch.object(sys, 'argv', arguments), patch.object(prescan.subprocess, 'run', run), \
                redirect_stdout(io.StringIO()), redirect_stderr(error):
            try:
                code = prescan.main()
            except SystemExit as stop:
                code = stop.code
        report = folder / 'output/dry_run_report.json'
        return code, error.getvalue(), json.loads(report.read_text())['rows'] if report.exists() else None

    def test_a_pairs_file_that_cannot_be_read_ends_the_dry_run_with_its_reason(self):
        for text, reason in ((nest(LIST, 200000), 'pairs.json is nested too deeply'), ('[', 'Expecting value')):
            with self.subTest(reason=reason):
                code, error, rows = self.run_prescan(text)
                self.assertEqual((2, None), (code, rows))
                self.assertIn('pairs must be a JSON array: ' + reason, error)

    def test_a_nested_alignment_report_fails_its_own_pair_only(self):
        source = self.folder / 'book.txt'
        source.write_text('synthetic')
        pairs = [{'audio': str(source), 'source': str(source), 'output_name': name} for name in ('a.zip', 'b.zip')]

        def write_report(path):
            path.write_text(nest(LIST, 200000) if path.name.startswith('a.') else '{"version": 2}')

        code, _, rows = self.run_prescan(json.dumps(pairs), write_report)
        self.assertEqual(1, code)
        self.assertEqual('failed: a.zip.alignment.json is nested too deeply', rows[0]['status'])
        self.assertTrue(rows[1]['status'].startswith('failed: '))
        self.assertNotIn('nested', rows[1]['status'])


if __name__ == '__main__':
    unittest.main()
