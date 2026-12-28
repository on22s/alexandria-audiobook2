"""Completion evidence rejects interrupted, stale and swapped book artifacts."""
import json
from pathlib import Path
import tempfile
import unittest
from generation_completion import get_file_sha256,get_generation_completion_error
from tests.test_support import can_symlink
import badigadi_artifacts
import generate_script
from tests.refactor_patch_helpers import patch_family

_SYMLINK_SKIP_REASON = 'symlink creation not permitted (WinError 1314 / host refusal)'


class GenerationCompletionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name);self.source=root/'source.txt';self.output=root/'book.json'
        self.source.write_text('complete source')
        self.output.write_text(json.dumps([{'text':'short complete book'}]))
        self.manifest={'status':'complete','total_chunks':2,'accepted_chunk_count':2,
            'fingerprint':{'chunk_sha256':['a'*64,'b'*64]},
            'chunks':[{'chunk_number':1,'source_sha256':'a'*64},{'chunk_number':2,'source_sha256':'b'*64}],
            'completion_artifact':{'version':1,'input_sha256':get_file_sha256(self.source),
                'output_sha256':get_file_sha256(self.output)}}
        self.path=Path(str(self.output)+'.generation_quality.json')

    def save(self):self.path.write_text(json.dumps(self.manifest))

    def test_short_complete_book_does_not_need_arbitrary_entry_minimum(self):
        self.save();self.assertIsNone(get_generation_completion_error(self.output,self.source))

    def test_interrupted_51_entry_book_cannot_pass_complete_check(self):
        self.output.write_text(json.dumps([{'text':str(i)} for i in range(51)]))
        self.manifest.update(total_chunks=110,accepted_chunk_count=51)
        self.manifest['completion_artifact']['output_sha256']=get_file_sha256(self.output)
        self.save();self.assertIsNotNone(get_generation_completion_error(self.output,self.source))

    def test_changed_source_or_output_invalidates_old_manifest(self):
        self.save();self.source.write_text('another source')
        self.assertEqual('Generation source file changed',get_generation_completion_error(self.output,self.source))
        self.source.write_text('complete source');self.output.write_text('[{"text":"partial replacement"}]')
        self.assertEqual('Generated output changed after completion',get_generation_completion_error(self.output,self.source))

    def test_malformed_status_counts_order_and_missing_evidence_reject(self):
        baseline=json.loads(json.dumps(self.manifest))
        cases=[{'status':'verified'},{'total_chunks':True},{'accepted_chunk_count':True},
               {'chunks':[]},{'chunks':[baseline['chunks'][1],baseline['chunks'][0]]},
               {'completion_artifact':None},{'completion_artifact':{'version':True}}]
        for change in cases:
            with self.subTest(change=change):
                self.manifest={**baseline,**change};self.save()
                self.assertIsNotNone(get_generation_completion_error(self.output,self.source))
        self.path.write_text('{bad')
        self.assertIsNotNone(get_generation_completion_error(self.output,self.source))

    def test_native_publication_binds_completed_artifact_without_mutating_manifest(self):
        from generate_script import publish_completed_generation
        self.manifest['status']='verified'
        before=json.loads(json.dumps(self.manifest))
        publish_completed_generation(str(self.output),[{'text':'new complete book'}],self.manifest,
                                     self.source,get_file_sha256(self.source))
        self.assertEqual(before,self.manifest)
        self.assertIsNone(get_generation_completion_error(self.output,self.source))

    def test_changed_input_or_unverified_generation_preserves_previous_output(self):
        from generate_script import publish_completed_generation
        before=self.output.read_bytes();digest=get_file_sha256(self.source)
        self.source.write_text('changed during processing')
        with self.assertRaisesRegex(ValueError,'changed'):
            publish_completed_generation(str(self.output),[{'text':'replacement'}],
                {**self.manifest,'status':'verified'},self.source,digest)
        self.assertEqual(before,self.output.read_bytes())
        with self.assertRaisesRegex(ValueError,'unverified'):
            publish_completed_generation(str(self.output),[{'text':'replacement'}],
                {**self.manifest,'status':'failed'},self.source,get_file_sha256(self.source))
        self.assertEqual(before,self.output.read_bytes())

    def test_hardlinked_source_with_same_bytes_refuses_completion_and_publication(self):
        import os
        from generate_script import publish_completed_generation
        from generation_completion import get_generation_input
        self.save()
        self.assertIsNone(get_generation_completion_error(self.output, self.source))
        # Bind via the confined seam, then make the source hardlinked
        # to identical bytes: a plain hash would still match, but the
        # admission policy that bound it refuses hardlinks.
        _text, bound = get_generation_input(self.source)
        alias = self.source.parent / 'source-alias.txt'
        os.link(self.source, alias)
        try:
            self.assertIsNotNone(get_generation_completion_error(self.output, self.source),
                                 'hardlinked source must refuse completion verification')
            before_output = self.output.read_bytes()
            manifest_path = Path(str(self.output) + '.generation_quality.json')
            before_manifest = manifest_path.read_bytes()
            with self.assertRaises(ValueError):
                publish_completed_generation(str(self.output), [{'text': 'replacement'}],
                                             {**self.manifest, 'status': 'verified'}, str(self.source), bound)
            self.assertEqual(before_output, self.output.read_bytes())
            self.assertEqual(before_manifest, manifest_path.read_bytes())
        finally:
            alias.unlink()
        # Valid control: unlinking the alias restores verification.
        self.assertIsNone(get_generation_completion_error(self.output, self.source))

    def test_incomplete_docx_group_refuses_at_initial_capture(self):
        from generation_completion import get_generation_input
        # A TXT whose basename matches the DOCX group pattern but with
        # no companions must refuse at INITIAL binding (before any
        # generation), not bind raw bytes that later verification refuses.
        group_name = 'book-aa2docx-' + 'a' * 32 + '.txt'
        incomplete = self.source.parent / group_name
        incomplete.write_text('Complete-looking synthetic prose.', encoding='utf-8')
        with self.assertRaises(ValueError):
            get_generation_input(incomplete)
        # Ordinary missing and ordinary TXT controls stay clear.
        with self.assertRaises(FileNotFoundError):
            get_generation_input(self.source.parent / 'missing.txt')
        text, digest = get_generation_input(self.source)
        self.assertEqual('complete source', text)
        self.assertEqual(get_file_sha256(self.source), digest)

    def test_source_text_and_raw_hash_come_from_one_read_with_existing_newline_policy(self):
        import hashlib
        from generation_completion import get_generation_input
        data='éclair\r\nsecond\rthird\n'.encode('utf-8')
        self.source.write_bytes(data)
        text,digest=get_generation_input(self.source)
        self.assertEqual('éclair\nsecond\nthird\n',text)
        self.assertEqual(hashlib.sha256(data).hexdigest(),digest)


class GenerationSourceCollisionTests(unittest.TestCase):
    def test_publication_refuses_source_path_aliases_without_changing_source_or_manifest(self):
        import os
        from generate_script import publish_completed_generation, get_generation_quality_path
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root / 'source.txt'
            source.write_text('Synthetic source stays readable.', encoding='utf-8')
            symlink_available = can_symlink()
            symlink = root / 'source-link.json'
            if symlink_available:
                symlink.symlink_to(source)
            hardlink = root / 'source-hardlink.json'; os.link(source, hardlink)
            for output in (source, root / '.' / 'source.txt', symlink, hardlink):
                with self.subTest(output=str(output)):
                    if output is symlink and not symlink_available:
                        self.skipTest(_SYMLINK_SKIP_REASON)
                    before = source.read_bytes(); quality = Path(get_generation_quality_path(str(output)))
                    quality.write_text('{"status":"previous"}', encoding='utf-8'); previous = quality.read_bytes()
                    with self.assertRaisesRegex(ValueError, 'source'):
                        publish_completed_generation(str(output), [{'text':'Generated script.'}], {'status':'verified'}, str(source), get_file_sha256(source))
                    self.assertEqual(before, source.read_bytes())
                    self.assertEqual(before, output.read_bytes())
                    self.assertEqual(previous, quality.read_bytes())

    def test_cli_refuses_collision_before_loading_source_or_constructing_client(self):
        from unittest.mock import patch
        import generate_script as generation
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'source.txt'; source.write_text('Synthetic source.')
            with patch.object(generation.sys, 'argv', ['generate_script.py', str(source), '--output', str(source)]), \
                 patch_family((badigadi_artifacts, generate_script), 'get_runtime_data_dir', return_value=tmp), \
                 patch.object(generation, 'get_generation_input') as load, \
                 patch.object(generation, 'make_run_client') as client:
                with self.assertRaises(SystemExit):
                    generation.main()
                load.assert_not_called(); client.assert_not_called()
            self.assertEqual('Synthetic source.', source.read_text())


class GenerationDocxGroupBindingTests(unittest.IsolatedAsyncioTestCase):
    _docx = __import__('tests.test_docx_upload', fromlist=['DocxUploadTests']).DocxUploadTests
    environment = _docx.environment
    upload = _docx.upload
    accept = _docx.accept

    async def test_valid_docx_group_binds_publishes_and_verifies(self):
        from generation_completion import get_generation_input, get_generation_completion_error
        from generate_script import publish_completed_generation
        from tests.test_docx_preview import archive
        async with self.environment() as (root, uploads, client):
            response = await self.accept(client, archive())
            self.assertEqual(200, response.status_code, response.text)
            path = uploads / response.json()['stored_filename']
            text, digest = get_generation_input(path)
            self.assertIn('Synthetic', text)
            # Bind -> publish -> verify with the same group-aware seam.
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / 'book.json'
                output.write_text(json.dumps([{'text': 'short complete book'}]))
                manifest = {'status': 'verified', 'total_chunks': 1, 'accepted_chunk_count': 1,
                            'fingerprint': {'chunk_sha256': ['a' * 64]},
                            'chunks': [{'chunk_number': 1, 'source_sha256': 'a' * 64}]}
                publish_completed_generation(str(output), [{'text': 'short complete book'}],
                                             manifest, str(path), digest)
                self.assertIsNone(get_generation_completion_error(output, path))
                # Changed group after bind cannot publish.
                names = __import__('docx_publication', fromlist=['get_docx_group_names']).get_docx_group_names(str(path))
                (uploads / names['receipt']).unlink()
                before = output.read_bytes()
                with self.assertRaises(ValueError):
                    publish_completed_generation(str(output), [{'text': 'replacement'}],
                                                 {**manifest, 'status': 'verified'}, str(path), digest)
                self.assertEqual(before, output.read_bytes())
                self.assertIsNotNone(get_generation_completion_error(output, path))
