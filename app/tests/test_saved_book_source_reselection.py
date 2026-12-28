"""Re-selecting the source a saved book came from keeps its rendered work.

Issue #2349 (part 3): a loaded saved script names its own library copy as the
active source, so re-uploading the EPUB (whose extracted text *is* the text that
saved book was generated from) was classified as a foreign book. The selection
retired ``chunks.json`` and set ``script_selection_pending``, so every rendered
line read back as pending even though the audio files were still on disk.

``script_selection_binding.resolve_saved_book_origin`` is the one place that
follows a saved binding chain. The reporter-flow tests drive the real upload,
save, load, render and chunk-status routes; they seed the completed generation
publication directly and stub only the speech engine. The other tests seed the
published script, its selection binding and the rendered chunk rows directly,
then exercise the save, load and selection paths.
"""
import copy
import errno
import hashlib
import io
import json
import os
import stat
import tempfile
import unittest
import zipfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

import core
import readalong_export
import talhand_retained_source
from book_state_transaction import apply_book_input_selection, get_book_operation_token
from project import ProjectManager
from routers import editor, script, scripts_library
from script_selection_binding import (BINDING_NAME, _path_digest,
                                      capture_generation_selection,
                                      make_script_selection_binding,
                                      publish_generated_script)
from tests.test_support import can_symlink, use_private_cpu_fixture_lock
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.refactor_patch_helpers import get_editor_family, patch_family

TEXT = ('Synthetic line one about a garden.\n'
        'Synthetic line two about a gate.')
OTHER_TEXT = 'A different synthetic book about a harbour.'


def epub(text=TEXT, title='Synthetic Book'):
    container = ('<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                 '<rootfile full-path="book.opf"/></container>')
    package = ('<package xmlns="http://www.idpf.org/2007/opf" '
               'xmlns:dc="http://purl.org/dc/elements/1.1/">'
               '<metadata><dc:title>' + title + '</dc:title></metadata>'
               '<manifest><item id="body" href="body.xhtml" '
               'media-type="application/xhtml+xml"/></manifest>'
               '<spine><itemref idref="body"/></spine></package>')
    body = '<html><body>' + ''.join(
        '<p>%s</p>' % line for line in text.splitlines()) + '</body></html>'
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, 'w') as archive:
        archive.writestr(zipfile.ZipInfo('META-INF/container.xml'), container)
        archive.writestr(zipfile.ZipInfo('book.opf'), package)
        archive.writestr(zipfile.ZipInfo('body.xhtml'), body)
    return raw.getvalue()


class SelectionFixture(unittest.TestCase):
    LINES = 7

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.uploads = self.root / 'uploads'
        self.uploads.mkdir()
        self.library = self.root / 'scripts'
        self.library.mkdir()
        self.entries = [{'speaker': 'NARRATOR',
                         'text': 'Synthetic line number %d.' % number,
                         'instruct': 'Plain.'} for number in range(self.LINES)]
        self.script_bytes = json.dumps(self.entries).encode('utf-8')
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(core, 'DATA_DIR', str(self.root)))
        stack.enter_context(patch.object(core, 'SCRIPTS_DIR', str(self.library)))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', str(self.root)))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(self.uploads)))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPTS_DIR', str(self.library)))
        stack.enter_context(patch.object(scripts_library, 'DATA_DIR', str(self.root)))
        stack.enter_context(patch_family(get_editor_family(), 'DATA_DIR', str(self.root)))
        stack.enter_context(patch_family(get_editor_family(), 'SCRIPT_PATH',
                                         str(self.root / 'annotated_script.json')))
        stack.enter_context(patch_family(get_editor_family(), 'project_manager',
                                         ProjectManager(str(self.root))))
        for name, value in (('SCRIPTS_DIR', str(self.library)),
                            ('SCRIPT_PATH', str(self.root / 'annotated_script.json')),
                            ('VOICE_CONFIG_PATH', str(self.root / 'voice_config.json')),
                            ('CHUNKS_PATH', str(self.root / 'chunks.json')),
                            ('AUDIOBOOK_PATH', str(self.root / 'audiobook.mp3')),
                            ('M4B_PATH', str(self.root / 'audiobook.m4b')),
                            ('CHAPTER_EXPORT_DIR', str(self.root / 'chapter_export'))):
            stack.enter_context(patch.object(scripts_library, name, value))
        application = FastAPI()
        for router in (script.router, scripts_library.router, editor.router):
            application.include_router(router)
        self.client = TestClient(application)

    def upload(self, text=TEXT, *, name='book.epub'):
        if name.endswith('.epub'):
            files = {'file': (name, epub(text), 'application/epub+zip')}
        else:
            files = {'file': (name, text.encode('utf-8'), 'text/plain')}
        return self.client.post('/api/upload', params={'select_active': 'true'},
                                files=files)

    def state(self):
        return json.loads((self.root / 'state.json').read_text())

    def chunk_status(self):
        response = self.client.get('/api/chunks/status')
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(self.LINES, response.json()['total'])
        return response.json()

    def rendered_lines(self):
        return sum(1 for row in self.chunk_status()['chunks']
                   if row['status'] == 'done')

    def write_rendered_chunks(self):
        (self.root / 'voicelines').mkdir(exist_ok=True)
        rows = []
        for number in range(self.LINES):
            uid = 'synthetic-%04d' % number
            (self.root / 'voicelines' / (uid + '.wav')).write_bytes(b'RIFF')
            rows.append({'id': number, 'uid': uid, 'text': self.entries[number]['text'],
                         'speaker': 'NARRATOR', 'status': 'done',
                         'audio_path': 'voicelines/' + uid + '.wav'})
        (self.root / 'chunks.json').write_text(json.dumps(rows, indent=2))

    def write_binding(self, path, digest, source_path):
        binding = make_script_selection_binding(
            get_book_operation_token(str(self.root)), digest,
            self.script_bytes, source_path=str(source_path))
        Path(path).write_text(json.dumps(binding, sort_keys=True, separators=(',', ':')))

    def stale_chunks(self):
        return sorted(path.name for path in self.root.iterdir()
                      if path.name.startswith('chunks.json.stale-'))


class SavedBookSourceReselectionTests(SelectionFixture):
    def seed_saved_rendered_book(self):
        """Upload, save and load a rendered saved book through their routes.

        The upload runs through its route; the published script, its selection
        binding and the rendered chunk rows are written directly. Save, load,
        chunk status and selection run through their routes.
        """
        response = self.upload()
        self.assertEqual(200, response.status_code, response.text)
        source = self.uploads / 'book.txt'
        (self.root / 'annotated_script.json').write_bytes(self.script_bytes)
        self.write_binding(self.root / BINDING_NAME,
                           hashlib.sha256(source.read_bytes()).hexdigest(), source)
        state = self.state()
        state.pop('script_selection_pending', None)
        (self.root / 'state.json').write_text(json.dumps(state))
        response = self.client.post('/api/scripts/save', json={'name': 'Synthetic Saved'})
        self.assertEqual(200, response.status_code, response.text)
        response = self.client.post('/api/scripts/load', json={'name': 'Synthetic Saved'})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual(str(self.library / 'Synthetic Saved.json'),
                         self.state()['input_file_path'])
        self.write_rendered_chunks()
        self.assertEqual(self.LINES, self.rendered_lines())
        return source

    def remove_saved_book_files(self):
        saved = self.library / 'Synthetic Saved.json'
        saved.unlink()
        for path in scripts_library._get_saved_book_companions(str(saved)):
            Path(path).unlink(missing_ok=True)
        return saved

    def assert_new_selection(self, text, name, level, reason='missing_source'):
        with self.assertLogs('book_state_transaction', level='INFO') as logs:
            response = self.upload(text, name=name)
        self.assertEqual(200, response.status_code, response.text)
        self.assertTrue(self.state()['script_selection_pending'])
        self.assertEqual(1, len(self.stale_chunks()))
        self.assertEqual([(level, f'Saved book origin not used ({reason}); starting a new book')],
                         [(r.levelname, r.getMessage()) for r in logs.records
                          if 'Saved book origin not used' in r.getMessage()])

    def test_deleted_saved_book_logs_at_info_on_different_upload(self):
        self.seed_saved_rendered_book()
        self.remove_saved_book_files()
        self.assert_new_selection(OTHER_TEXT, 'other.epub', 'INFO')
        self.assertEqual('other', self.state()['active_book_id'])

    def test_deleted_saved_book_does_not_reattach_on_identical_upload(self):
        self.seed_saved_rendered_book()
        self.remove_saved_book_files()
        self.assert_new_selection(TEXT, 'book.epub', 'INFO')

    def test_missing_script_with_remaining_binding_warns(self):
        self.seed_saved_rendered_book()
        binding = self.library / 'Synthetic Saved.selection_binding.json'
        raw = binding.read_bytes()
        self.remove_saved_book_files()
        binding.write_bytes(raw)
        self.assert_new_selection(TEXT, 'book.epub', 'WARNING')

    def test_missing_script_with_remaining_metadata_warns(self):
        self.seed_saved_rendered_book()
        saved = self.remove_saved_book_files()
        saved.with_suffix('.meta.json').write_bytes(b'{}')
        self.assert_new_selection(OTHER_TEXT, 'other.epub', 'WARNING')

    def test_missing_script_with_broken_symlink_companion_warns(self):
        self.seed_saved_rendered_book()
        saved = self.remove_saved_book_files()
        binding = saved.with_suffix('.selection_binding.json')
        if can_symlink():
            binding.symlink_to(self.library / 'missing-target')
            self.assertFalse(binding.exists())
            self.assert_new_selection(OTHER_TEXT, 'other.epub', 'WARNING')
        else:
            real_lstat = os.lstat
            link_stat = os.stat_result((stat.S_IFLNK | 0o777, 0, 0, 1, 0, 0, 0, 0, 0, 0))

            def fake_broken_link(path, *args, **kwargs):
                if Path(path) == binding:
                    return link_stat
                return real_lstat(path, *args, **kwargs)

            with patch('os.lstat', side_effect=fake_broken_link):
                self.assert_new_selection(OTHER_TEXT, 'other.epub', 'WARNING')

    def _run_unreadable_library_check(self, setup_fn):
        self.seed_saved_rendered_book()
        saved = self.remove_saved_book_files()
        setup_fn(saved)
        enforced_posix = False
        if os.name != 'nt':
            self.library.chmod(0o111)
            self.addCleanup(self.library.chmod, 0o700)
            try:
                os.listdir(self.library)
            except PermissionError:
                enforced_posix = True
            else:
                self.library.chmod(0o700)
        if enforced_posix:
            try:
                self.assert_new_selection(OTHER_TEXT, 'other.epub', 'WARNING')
            finally:
                self.library.chmod(0o700)
        else:
            real_listdir = os.listdir

            def deny_library(path='.', *args, **kwargs):
                if isinstance(path, (str, os.PathLike)) and Path(path) == self.library:
                    raise PermissionError(errno.EACCES, 'Permission denied', str(path))
                return real_listdir(path, *args, **kwargs)

            with patch('os.listdir', side_effect=deny_library):
                self.assert_new_selection(OTHER_TEXT, 'other.epub', 'WARNING')

    def test_unreadable_library_with_orphan_shard_dir_warns(self):
        def add_orphan_shard(saved):
            epoch = Path(str(saved) + '.generation_checkpoint.json.parts-' + '2' * 32)
            epoch.mkdir()
            (epoch / '00000000.json').write_text('{}', encoding='utf-8')

        self._run_unreadable_library_check(add_orphan_shard)

    def test_empty_unreadable_library_warns(self):
        self._run_unreadable_library_check(lambda _saved: None)

    def test_library_enumeration_permission_error_warns(self):
        self.seed_saved_rendered_book()
        self.remove_saved_book_files()
        real_listdir = os.listdir

        def deny_library(path='.', *args, **kwargs):
            if isinstance(path, (str, os.PathLike)) and Path(path) == self.library:
                raise PermissionError(errno.EACCES, 'Permission denied', str(path))
            return real_listdir(path, *args, **kwargs)

        with patch('os.listdir', side_effect=deny_library):
            self.assert_new_selection(OTHER_TEXT, 'other.epub', 'WARNING')

    def test_concurrent_library_rename_during_deletion_check_warns(self):
        self.seed_saved_rendered_book()
        self.remove_saved_book_files()
        real_listdir = os.listdir
        moved = [False]

        def rename_after_enumeration(path='.', *args, **kwargs):
            names = real_listdir(path, *args, **kwargs)
            if not moved[0] and isinstance(path, (str, os.PathLike)) and Path(path) == self.library:
                moved[0] = True
                self.library.rename(self.root / 'moved-library')
            return names

        with patch('os.listdir', side_effect=rename_after_enumeration):
            self.assert_new_selection(OTHER_TEXT, 'other.epub', 'WARNING')
        self.assertTrue(moved[0])

    def test_concurrent_library_rename_and_empty_replacement_warns(self):
        self.seed_saved_rendered_book()
        self.remove_saved_book_files()
        real_listdir = os.listdir
        replaced = [False]

        def replace_after_enumeration(path='.', *args, **kwargs):
            names = real_listdir(path, *args, **kwargs)
            if (not replaced[0] and isinstance(path, (str, os.PathLike))
                    and Path(path) == self.library):
                replaced[0] = True
                self.library.rename(self.root / 'moved-library')
                self.library.mkdir()
            return names

        with patch('os.listdir', side_effect=replace_after_enumeration):
            self.assert_new_selection(OTHER_TEXT, 'other.epub', 'WARNING')
        self.assertTrue(replaced[0])

    def test_missing_library_or_unverifiable_companions_are_not_a_deletion(self):
        from book_state_transaction import _is_saved_book_deleted
        saved = str(self.library / 'Lost.json')
        self.assertIs(_is_saved_book_deleted(saved), True)
        binding = self.library / 'Lost.selection_binding.json'
        binding.write_bytes(b'{}')
        self.assertIs(_is_saved_book_deleted(saved), False)
        binding.unlink()
        with patch.object(scripts_library, '_get_saved_book_companions',
                          side_effect=ValueError('invalid checkpoint')):
            self.assertIs(_is_saved_book_deleted(saved), False)

        real_lstat = os.lstat

        def deny_binding(path, *args, **kwargs):
            if str(path).endswith('.selection_binding.json'):
                raise PermissionError()
            return real_lstat(path, *args, **kwargs)

        with patch('os.lstat', side_effect=deny_binding):
            self.assertIs(_is_saved_book_deleted(saved), False)

        # Explicit directory-listing shard check catches orphan epochs even when
        # glob metacharacters keep Path.glob from matching, while ignoring non-shards.
        bracket_saved = str(self.library / 'Lost [1].json')
        non_shards = [
            self.library / 'Lost [1].json.generation_checkpoint.json.parts-not-hex',
            self.library / ('Lost [1].json.generation_checkpoint.json.parts-' + '2' * 31),
            self.library / ('Lost [1].json.generation_checkpoint.json.parts-' + '2' * 33),
            self.library / ('Lost [1].json.generation_checkpoint.json.parts-' + 'A' * 32),
            self.library / ('Diff [1].json.generation_checkpoint.json.parts-' + '2' * 32),
        ]
        for neighbor in non_shards:
            neighbor.mkdir()
        self.assertIs(_is_saved_book_deleted(bracket_saved), True)
        orphan_epoch = self.library / ('Lost [1].json.generation_checkpoint.json.parts-' + '2' * 32)
        orphan_epoch.mkdir()
        self.assertIs(_is_saved_book_deleted(bracket_saved), False)
        orphan_epoch.rmdir()
        for neighbor in non_shards:
            neighbor.rmdir()

        # Verify post-check stat mismatches on mode, st_dev, and st_ino individually
        # (including both higher and lower device/inode values for replacement dirs).
        lib_stat = real_lstat(self.library)
        for label, mutated_fields in (
            ('mode', (stat.S_IFREG | 0o644, lib_stat.st_ino, lib_stat.st_dev)),
            ('dev_gt', (lib_stat.st_mode, lib_stat.st_ino, lib_stat.st_dev + 1)),
            ('dev_lt', (lib_stat.st_mode, lib_stat.st_ino, lib_stat.st_dev - 1)),
            ('ino_gt', (lib_stat.st_mode, lib_stat.st_ino + 1, lib_stat.st_dev)),
            ('ino_lt', (lib_stat.st_mode, lib_stat.st_ino - 1, lib_stat.st_dev)),
        ):
            calls = [0]

            def mutate_second_lstat(path, *args, _fields=mutated_fields, _calls=calls, **kwargs):
                result = real_lstat(path, *args, **kwargs)
                if Path(path) == self.library:
                    _calls[0] += 1
                    if _calls[0] == 2:
                        return os.stat_result((_fields[0], _fields[1], _fields[2], *result[3:]))
                return result

            with self.subTest(post_check=label), patch('os.lstat', side_effect=mutate_second_lstat):
                self.assertIs(_is_saved_book_deleted(saved), False)

        # Verify pre-check rejects a non-directory (e.g. symlinked library) before listdir.
        if can_symlink():
            real_target = self.root / 'real-scripts'
            real_target.mkdir()
            linked_library = self.root / 'linked-scripts'
            linked_library.symlink_to(real_target, target_is_directory=True)
            with patch('os.listdir', side_effect=AssertionError('listdir should not run on symlink')):
                self.assertIs(_is_saved_book_deleted(str(linked_library / 'Lost.json')), False)
        else:
            file_lib = self.root / 'file-scripts'
            file_lib.touch()
            with patch('os.listdir', side_effect=AssertionError('listdir should not run on non-dir')):
                self.assertIs(_is_saved_book_deleted(str(file_lib / 'Lost.json')), False)

        self.library.rmdir()
        self.assertIs(_is_saved_book_deleted(saved), False)
        self.library.touch()
        self.assertIs(_is_saved_book_deleted(saved), False)

    def test_only_missing_source_is_routine_when_the_saved_copy_is_gone(self):
        from book_state_transaction import _saved_book_origin_digest_locked
        from script_selection_binding import SavedSourceResolutionError

        saved = self.library / 'Gone.json'
        digest = hashlib.sha256(self.script_bytes).hexdigest()
        # A refusal can outlive the files that caused it. Compare codes by value.
        for code, level in (('changed_source', 'WARNING'), ('outside_library', 'WARNING'),
                            ('missing_source', 'INFO')):
            error = SavedSourceResolutionError(code.encode().decode(), 'Saved copy unavailable.')
            with self.subTest(code=code):
                with patch('script_selection_binding.resolve_saved_book_reattachment',
                           side_effect=error), \
                        self.assertLogs('book_state_transaction', level='INFO') as logs:
                    self.assertIsNone(_saved_book_origin_digest_locked(
                        str(self.root), str(self.library), str(saved), digest, 'a' * 64))
                self.assertEqual([level], [r.levelname for r in logs.records])

    def test_missing_parent_with_loaded_script_still_present_warns(self):
        from book_state_transaction import _saved_book_origin_digest_locked
        from script_selection_binding import SavedSourceResolutionError
        saved = self.library / 'Loaded.json'
        saved.write_bytes(self.script_bytes)
        error = SavedSourceResolutionError('missing_source', 'Parent disappeared during lookup.')
        with patch('script_selection_binding.resolve_saved_book_reattachment', side_effect=error), \
                self.assertLogs('book_state_transaction', level='INFO') as logs:
            self.assertIsNone(_saved_book_origin_digest_locked(
                str(self.root), str(self.library), str(saved),
                hashlib.sha256(self.script_bytes).hexdigest(), 'a' * 64))
        self.assertEqual(['WARNING'], [r.levelname for r in logs.records])

    def test_damaged_saved_binding_warns(self):
        self.seed_saved_rendered_book()
        (self.library / 'Synthetic Saved.selection_binding.json').write_bytes(b'{')
        self.assert_new_selection(TEXT, 'book.epub', 'WARNING', 'damaged_binding')

    def test_identical_epub_reupload_keeps_the_rendered_book(self):
        source = self.seed_saved_rendered_book()
        before = self.state()
        response = self.upload()
        self.assertEqual(200, response.status_code, response.text)
        self.assertTrue(response.json()['reused'])
        after = self.state()
        self.assertNotIn('script_selection_pending', after)
        self.assertEqual(before['active_book_id'], after['active_book_id'])
        self.assertEqual(str(source), after['input_file_path'])
        self.assertEqual(self.script_bytes,
                         (self.root / 'annotated_script.json').read_bytes())
        self.assertEqual(self.LINES, self.rendered_lines())
        self.assertEqual([], self.stale_chunks())

    def test_different_epub_starts_a_new_book_and_retains_the_old_rows(self):
        self.seed_saved_rendered_book()
        response = self.upload(OTHER_TEXT, name='other.epub')
        self.assertEqual(200, response.status_code, response.text)
        state = self.state()
        self.assertEqual('other', state['active_book_id'])
        self.assertTrue(state.get('script_selection_pending'))
        self.assertEqual(1, len(self.stale_chunks()))
        self.assertEqual(self.LINES, len(list((self.root / 'voicelines').iterdir())))

    def test_deleted_origin_with_identical_incoming_bytes_keeps_the_rendered_book(self):
        """The recorded origin digest is enough when the origin file is gone."""
        source = self.seed_saved_rendered_book()
        renamed = self.uploads / 'same.txt'
        renamed.write_bytes(source.read_bytes())
        source.unlink()
        apply_book_input_selection(str(self.root), str(renamed), 'book',
                                   saved_books_root=str(self.library))
        state = self.state()
        self.assertNotIn('script_selection_pending', state)
        self.assertEqual('book', state['active_book_id'])
        self.assertEqual(str(renamed), state['input_file_path'])
        self.assertEqual(self.script_bytes,
                         (self.root / 'annotated_script.json').read_bytes())
        self.assertEqual(self.LINES, self.rendered_lines())
        self.assertEqual([], self.stale_chunks())

    def test_changed_origin_bytes_still_start_a_new_book(self):
        """An origin file that still exists with different bytes is refused."""
        source = self.seed_saved_rendered_book()
        source.write_text('A rewritten source text.', encoding='utf-8')
        with self.assertLogs('book_state_transaction', level='WARNING') as logs:
            apply_book_input_selection(str(self.root), str(source), 'book',
                                       saved_books_root=str(self.library))
        self.assertTrue(self.state().get('script_selection_pending'))
        self.assertEqual(1, len(self.stale_chunks()))
        self.assertTrue(any('changed_source' in line for line in logs.output), logs.output)

    def test_changed_saved_script_bytes_start_a_new_book(self):
        """The resolver's expected digest is the bytes the book was loaded from."""
        self.seed_saved_rendered_book()
        (self.library / 'Synthetic Saved.json').write_bytes(json.dumps(
            [{'speaker': 'NARRATOR', 'text': 'A rewritten saved script.'}]).encode('utf-8'))
        with self.assertLogs('book_state_transaction', level='WARNING') as logs:
            response = self.upload()
        self.assertEqual(200, response.status_code, response.text)
        self.assertTrue(self.state()['script_selection_pending'])
        self.assertEqual(1, len(self.stale_chunks()))
        self.assertTrue(any('changed_source' in line for line in logs.output), logs.output)

    def test_cycle_in_the_saved_binding_chain_starts_a_new_book(self):
        self.seed_saved_rendered_book()
        saved = self.library / 'Synthetic Saved.json'
        # A self-referential but otherwise consistent saved binding is a loop.
        self.write_binding(self.library / 'Synthetic Saved.selection_binding.json',
                           hashlib.sha256(saved.read_bytes()).hexdigest(), saved)
        with self.assertLogs('book_state_transaction', level='WARNING') as logs:
            response = self.upload()
        self.assertEqual(200, response.status_code, response.text)
        self.assertTrue(self.state()['script_selection_pending'])
        self.assertEqual(1, len(self.stale_chunks()))
        self.assertTrue(any('cycle' in line for line in logs.output), logs.output)

    def test_origin_binding_outside_the_library_directory_is_not_trusted(self):
        elsewhere = self.root / 'elsewhere'
        elsewhere.mkdir()
        carried = elsewhere / 'Carried.json'
        carried.write_bytes(self.script_bytes)
        other = self.uploads / 'other.txt'
        other.write_text(OTHER_TEXT, encoding='utf-8')
        (self.root / 'annotated_script.json').write_bytes(self.script_bytes)
        (self.root / 'state.json').write_text(json.dumps({
            'active_book_id': 'carried', 'book_generation': 'generation-a',
            'input_file_path': str(carried)}))
        self.write_binding(self.root / BINDING_NAME,
                           hashlib.sha256(carried.read_bytes()).hexdigest(), carried)
        (self.library / 'Carried.json').write_bytes(self.script_bytes)
        self.write_binding(self.library / 'Carried.selection_binding.json',
                           hashlib.sha256(other.read_bytes()).hexdigest(), other)
        self.write_rendered_chunks()
        apply_book_input_selection(str(self.root), str(other), 'other',
                                   saved_books_root=str(self.library))
        self.assertTrue(self.state()['script_selection_pending'])
        self.assertEqual(1, len(self.stale_chunks()))

    def test_ordinary_upload_outside_library_logs_at_info(self):
        self.seed_saved_rendered_book()
        self.assertEqual(200, self.upload().status_code)
        with self.assertLogs('book_state_transaction', level='INFO') as logs:
            response = self.upload(OTHER_TEXT, name='different.epub')
        self.assertEqual(200, response.status_code, response.text)
        self.assertTrue(self.state().get('script_selection_pending'))
        self.assertEqual(['INFO'], [r.levelname for r in logs.records
                                    if 'outside_library' in r.getMessage()])

    def test_missing_saved_binding_warns_once_per_saved_book(self):
        from book_state_transaction import _saved_book_origin_digest_locked
        digest = hashlib.sha256(self.script_bytes).hexdigest()
        with self.assertLogs('book_state_transaction', level='INFO') as logs:
            for index, name in enumerate(('First', 'First', 'Second', 'First')):
                saved = self.library / (name + '.json')
                saved.write_bytes(self.script_bytes)
                self.assertIsNone(_saved_book_origin_digest_locked(
                    str(self.root), str(self.library), str(saved), digest, str(index) * 64))
        self.assertEqual(['WARNING', 'WARNING'], [r.levelname for r in logs.records
                                                  if 'missing_binding' in r.getMessage()])

    def test_missing_binding_warns_again_when_saved_bytes_change(self):
        from book_state_transaction import _saved_book_origin_digest_locked
        saved = self.library / 'Revised.json'
        for content in (self.script_bytes, self.script_bytes + b'\n'):
            saved.write_bytes(content)
            digest = hashlib.sha256(content).hexdigest()
            with self.assertLogs('book_state_transaction', level='WARNING') as logs:
                for incoming in ('a', 'b'):
                    self.assertIsNone(_saved_book_origin_digest_locked(
                        str(self.root), str(self.library), str(saved), digest, incoming * 64))
            self.assertEqual(1, len(logs.records))
            self.assertIn('missing_binding', logs.output[0])

    def test_different_upload_does_not_report_an_intact_saved_source_missing(self):
        source = self.seed_saved_rendered_book()
        with self.assertNoLogs('book_state_transaction', level='INFO'):
            response = self.upload('A different story.', name='different.epub')
        self.assertEqual(200, response.status_code, response.text)
        self.assertTrue(self.state().get('script_selection_pending'))
        self.assertTrue(source.is_file())

    def test_aliased_saved_script_refusal_warns(self):
        from book_state_transaction import _saved_book_origin_digest_locked
        from direct_path_admission import is_plain_path
        saved = self.library / 'Alias.json'
        saved.write_bytes(self.script_bytes)
        with patch('direct_path_admission.is_plain_path',
                   side_effect=lambda path: Path(path) != saved and is_plain_path(path)), \
                self.assertLogs('book_state_transaction', level='WARNING') as logs:
            self.assertIsNone(_saved_book_origin_digest_locked(
                str(self.root), str(self.library), str(saved),
                hashlib.sha256(self.script_bytes).hexdigest(), 'a' * 64))
        self.assertIn('outside_library', logs.output[0])

    def test_lost_intermediate_with_different_digest_logs_missing_source(self):
        self.seed_saved_rendered_book()
        parent = self.library / 'Parent.json'
        parent.write_bytes(self.script_bytes)
        self.write_binding(self.library / 'Synthetic Saved.selection_binding.json',
                           hashlib.sha256(parent.read_bytes()).hexdigest(), parent)
        parent.unlink()
        with self.assertLogs('book_state_transaction', level='INFO') as logs:
            response = self.upload()
        self.assertEqual(200, response.status_code, response.text)
        self.assertTrue(self.state().get('script_selection_pending'))
        self.assertEqual(['INFO'], [r.levelname for r in logs.records
                                    if 'missing_source' in r.getMessage()])

    def test_self_consistent_rewritten_saved_binding_is_trusted(self):
        from script_selection_binding import resolve_saved_book_origin, validate_saved_book_member
        self.seed_saved_rendered_book()
        saved = self.library / 'Synthetic Saved.json'
        self.assertEqual(saved.name, validate_saved_book_member(self.root, saved)[3])
        replacement = self.uploads / 'replacement.txt'
        replacement.write_text(OTHER_TEXT)
        self.write_binding(self.library / 'Synthetic Saved.selection_binding.json',
                           hashlib.sha256(replacement.read_bytes()).hexdigest(), replacement)
        origin = resolve_saved_book_origin(self.root, saved)
        self.assertEqual(str(replacement), origin['source_path'])

    def test_saved_binding_pointing_outside_the_library_logs_at_warning(self):
        """A saved book whose binding leaves the library is security-relevant."""
        self.seed_saved_rendered_book()
        elsewhere = self.root / 'elsewhere'
        elsewhere.mkdir()
        target = elsewhere / 'Carried.json'
        target.write_bytes(self.script_bytes)
        self.write_binding(self.library / 'Synthetic Saved.selection_binding.json',
                           hashlib.sha256(target.read_bytes()).hexdigest(), target)
        incoming = self.uploads / 'other.txt'
        incoming.write_text(OTHER_TEXT, encoding='utf-8')
        with self.assertLogs('book_state_transaction', level='WARNING') as logs:
            apply_book_input_selection(str(self.root), str(incoming), 'other',
                                       saved_books_root=str(self.library))
        self.assertTrue(self.state().get('script_selection_pending'))
        self.assertTrue(any('outside_library' in line for line in logs.output), logs.output)

    def test_sibling_binding_outside_the_library_is_not_trusted(self):
        response = self.upload()
        self.assertEqual(200, response.status_code, response.text)
        source = self.uploads / 'book.txt'
        other = self.uploads / 'other.txt'
        other.write_text(OTHER_TEXT, encoding='utf-8')
        (self.root / 'annotated_script.json').write_bytes(self.script_bytes)
        self.write_binding(self.root / BINDING_NAME,
                           hashlib.sha256(source.read_bytes()).hexdigest(), source)
        self.write_binding(self.uploads / 'book.selection_binding.json',
                           hashlib.sha256(other.read_bytes()).hexdigest(), other)
        state = self.state()
        state.pop('script_selection_pending', None)
        (self.root / 'state.json').write_text(json.dumps(state))
        self.write_rendered_chunks()
        self.assertEqual(self.LINES, self.rendered_lines())
        response = self.upload(OTHER_TEXT, name='other.txt')
        self.assertEqual(200, response.status_code, response.text)
        self.assertTrue(self.state()['script_selection_pending'])
        self.assertEqual(1, len(self.stale_chunks()))


class ReporterFlowTests(SelectionFixture):
    """The reporter's route, end to end, with only the speech engine stubbed."""

    def setUp(self):
        super().setUp()
        # Real rendering chunks the published script; one long line per chunk.
        self.entries = [{'speaker': 'NARRATOR',
                         'text': ('Synthetic line number %d, ' % number)
                                 + 'a quiet garden gate beside the old stone wall. ' * 6,
                         'instruct': 'Plain.'} for number in range(self.LINES)]
        self.script_bytes = json.dumps(self.entries).encode('utf-8')
        stack = ExitStack()
        self.addCleanup(stack.close)
        process_state = copy.deepcopy(core.process_state)
        for value in process_state.values():
            value['running'] = False
        stack.enter_context(patch.object(core, 'process_state', process_state))
        stack.enter_context(patch_family(get_editor_family(), 'process_state', process_state))
        stack.enter_context(patch.object(core, '_task_claims', {}))
        stack.enter_context(patch.object(core, '_gpu_leases', {}))
        stack.enter_context(use_private_cpu_fixture_lock())
        # Force the WAV fallback so no encoder is involved in the stub.
        stack.enter_context(patch('project._export_audio_segment',
                                  side_effect=RuntimeError('force wav fallback')))
        self.manager = editor.project_manager
        self.manager.engine = SimpleNamespace(generate_voice=self._synthesize)
        self.addCleanup(self._release_claims)

    def _release_claims(self):
        for name, claim in list(core._task_claims.items()):
            core.release_gpu_task_claim(name, claim['id'])

    def _synthesize(self, text, instruct, speaker, voices, path):
        # A duration proportional to the line so the speech-length gate passes.
        frames = max(24000 * 4, 1200 * len(text))
        sf.write(path, np.full(frames, 0.15, dtype='float32'), 24000)
        return True

    def publish_book(self):
        """Upload the EPUB through its route, then seed its publication directly."""
        response = self.upload()
        self.assertEqual(200, response.status_code, response.text)
        source = self.uploads / 'book.txt'
        selection = capture_generation_selection(str(self.root), str(source))
        state = self.state()
        self.assertNotIn('script_generation_base_sha256', state)
        script_path = self.root / 'annotated_script.json'
        state['script_generation_run_id'] = 'f' * 32
        state['script_generation_base_sha256'] = (
            hashlib.sha256(script_path.read_bytes()).hexdigest()
            if script_path.exists() else None)
        (self.root / 'state.json').write_text(json.dumps(state))
        publish_generated_script(
            str(self.root), selection['book_token'], str(source),
            selection['source_sha256'], self.script_bytes, expected_run_id='f' * 32)
        return source

    def save_and_load(self, name):
        response = self.client.post('/api/scripts/save', json={'name': name})
        self.assertEqual(200, response.status_code, response.text)
        response = self.client.post('/api/scripts/load', json={'name': name})
        self.assertEqual(200, response.status_code, response.text)
        return self.library / (name + '.json')

    def render_chunks(self):
        """Render every chunk through the real Editor route with a stub engine."""
        status = self.chunk_status()
        self.assertEqual(self.LINES, status['total'])
        for index in range(status['total']):
            response = self.client.post('/api/chunks/%d/generate' % index)
            self.assertEqual(200, response.status_code, response.text)
        status = self.chunk_status()
        self.assertEqual(self.LINES, self.rendered_lines())
        return [row['uid'] for row in status['chunks']]

    def assert_rendered_book_kept(self, uids, source):
        state = self.state()
        self.assertNotIn('script_selection_pending', state)
        self.assertEqual('book', state['active_book_id'])
        self.assertEqual(str(source), state['input_file_path'])
        self.assertEqual(self.script_bytes,
                         (self.root / 'annotated_script.json').read_bytes())
        self.assertEqual([], self.stale_chunks())
        status = self.chunk_status()
        self.assertEqual(uids, [row['uid'] for row in status['chunks']])
        self.assertTrue(all(row['status'] == 'done' for row in status['chunks']))
        self.assertEqual(self.LINES, len(list((self.root / 'voicelines').iterdir())))

    def test_reporter_flow_keeps_rendered_rows_after_the_same_epub_is_reuploaded(self):
        source = self.publish_book()
        self.save_and_load('Synthetic Saved')
        uids = self.render_chunks()
        response = self.upload()
        self.assertEqual(200, response.status_code, response.text)
        self.assertTrue(response.json()['reused'])
        self.assert_rendered_book_kept(uids, source)

    def test_missing_retained_epub_message_offers_the_reupload_that_keeps_rows(self):
        """The saved-script recovery text now names #2354's actual behaviour.

        A loaded saved book with rendered audio loses only the retained EPUB.
        The read-aloud build must offer the byte-identical re-upload, and that
        re-upload must reattach the file under the same book while keeping every
        rendered row (it becomes the selected source instead of the script).
        """
        source = self.publish_book()
        self.save_and_load('Synthetic Saved')
        uids = self.render_chunks()
        retained = next(self.uploads.glob('*.source.epub'))
        retained_bytes = retained.read_bytes()
        retained.unlink()
        # The build imports core.UPLOADS_DIR at call time; keep the scan inside
        # this fixture instead of the developer's real upload folder (#2355 N3).
        with patch.object(core, 'UPLOADS_DIR', str(self.uploads)):
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(self.root)), lambda: False)
            self.assertFalse(ok)
            self.assertIn('Retained EPUB bytes are missing', message)
            self.assertIn('re-upload the byte-identical EPUB', message)
            self.assertNotIn('Do not re-import the book', message)
            response = self.upload()
            self.assertEqual(200, response.status_code, response.text)
            self.assertTrue(response.json()['reused'])
            self.assertEqual('book.source.epub', response.json()['retained_epub'])
            state = self.state()
            self.assertNotIn('script_selection_pending', state)
            self.assertEqual('book', state['active_book_id'])
            self.assertEqual(str(source), state['input_file_path'])
            self.assertEqual(retained_bytes, retained.read_bytes())
            status = self.chunk_status()
            self.assertEqual(uids, [row['uid'] for row in status['chunks']])
            self.assertTrue(all(row['status'] == 'done' for row in status['chunks']))
            self.assertEqual([], self.stale_chunks())
            # The read-aloud lookup reaches the restored retained bytes again
            # (this fixture's synthetic publication text legitimately does not
            # match the EPUB, so the full package build is not the assertion
            # here).
            located_bytes, located_source = talhand_retained_source._locate_retained_epub(
                ProjectManager(str(self.root)), lambda: False,
                source_txt=state['input_file_path'], uploads_dir=str(self.uploads))
            self.assertEqual(retained_bytes, located_bytes)
            self.assertEqual(str(source), located_source)

    def test_missing_publication_companion_offers_the_reupload_that_keeps_rows(self):
        """A deleted `.publication.json` recovers by re-uploading identical bytes.

        The saved script and its binding are intact, so the upload route
        reattaches the identical source under the same book; following the
        message's advice must keep every rendered row (#2355 L1).
        """
        source = self.publish_book()
        self.save_and_load('Synthetic Saved')
        uids = self.render_chunks()
        saved = self.library / 'Synthetic Saved.json'
        companion = saved.with_name(saved.name + '.publication.json')
        self.assertTrue(companion.exists())
        companion.unlink()
        with patch.object(core, 'UPLOADS_DIR', str(self.uploads)):
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(self.root)), lambda: False)
            self.assertFalse(ok)
            self.assertIn("'.publication.json' companion is missing", message)
            self.assertIn('re-upload the byte-identical source book', message)
            self.assertIn('keeps rendered audio when the saved script is unchanged',
                          message)
            self.assertNotIn('cannot reattach this saved book', message)
            response = self.upload()
            self.assertEqual(200, response.status_code, response.text)
            self.assertTrue(response.json()['reused'])
            self.assert_rendered_book_kept(uids, source)

    def test_missing_source_message_offers_the_reupload_that_keeps_rows(self):
        """Deleting the extracted TXT and the retained EPUB still recovers.

        The build locates the retained file beside the terminal source, so it
        reports missing bytes; the upload route instead trusts the saved
        binding's recorded digest and reattaches the identical source. The
        message must offer that re-upload (#2355 gate 2) and say the book may
        return under a new name because the old companion is still present.
        """
        source = self.publish_book()
        self.save_and_load('Synthetic Saved')
        uids = self.render_chunks()
        retained = next(self.uploads.glob('*.source.epub'))
        retained_bytes = retained.read_bytes()
        retained.unlink()
        source.unlink()
        with patch.object(core, 'UPLOADS_DIR', str(self.uploads)):
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(self.root)), lambda: False)
            self.assertFalse(ok)
            self.assertIn('Retained EPUB bytes are missing', message)
            self.assertIn('re-upload the byte-identical EPUB', message)
            self.assertIn('keeps rendered audio when the saved script is unchanged',
                          message)
            self.assertIn('may return under a new name', message)
            self.assertNotIn('cannot reattach this saved book', message)
            response = self.upload()
            self.assertEqual(200, response.status_code, response.text)
        state = self.state()
        self.assertNotIn('script_selection_pending', state)
        # The companion left by the deleted source makes the re-upload return
        # under a new name; every rendered row still rides along.
        self.assertEqual('book_2', state['active_book_id'])
        self.assertTrue(state['input_file_path'].endswith('book_2.txt'))
        status = self.chunk_status()
        self.assertEqual(uids, [row['uid'] for row in status['chunks']])
        self.assertTrue(all(row['status'] == 'done' for row in status['chunks']))
        self.assertEqual([], self.stale_chunks())
        located_bytes, _located_source = talhand_retained_source._locate_retained_epub(
            ProjectManager(str(self.root)), lambda: False,
            source_txt=state['input_file_path'], uploads_dir=str(self.uploads))
        self.assertEqual(retained_bytes, located_bytes)

    def test_missing_companion_and_source_offers_the_reupload(self):
        """The stale branch uses the same upload-route check (#2355 gate 2).

        With both the saved book's ``.publication.json`` companion and the
        extracted TXT gone, the locating walk says ``missing_source``, but the
        upload route still trusts the binding's recorded digest. The message
        must offer the identical re-upload, and following it must keep every
        rendered row.
        """
        source = self.publish_book()
        self.save_and_load('Synthetic Saved')
        uids = self.render_chunks()
        saved = self.library / 'Synthetic Saved.json'
        saved.with_name(saved.name + '.publication.json').unlink()
        source.unlink()
        with patch.object(core, 'UPLOADS_DIR', str(self.uploads)):
            ok, message = readalong_export.build_epub_export(
                ProjectManager(str(self.root)), lambda: False)
            self.assertFalse(ok)
            self.assertIn("'.publication.json' companion is missing", message)
            self.assertIn('re-upload the byte-identical source book', message)
            self.assertIn('may return under a new name', message)
            self.assertNotIn('cannot reattach this saved book', message)
            response = self.upload()
            self.assertEqual(200, response.status_code, response.text)
        state = self.state()
        self.assertNotIn('script_selection_pending', state)
        self.assertEqual('book_2', state['active_book_id'])
        status = self.chunk_status()
        self.assertEqual(uids, [row['uid'] for row in status['chunks']])
        self.assertTrue(all(row['status'] == 'done' for row in status['chunks']))
        self.assertEqual([], self.stale_chunks())

    def test_two_hop_saved_chain_keeps_rendered_rows(self):
        """Saved B, loaded while A was active, still resolves to A's origin text."""
        source = self.publish_book()
        first = self.save_and_load('Synthetic A')
        second = self.save_and_load('Synthetic B')
        self.assertEqual(str(second), self.state()['input_file_path'])
        binding = json.loads(
            (self.library / 'Synthetic B.selection_binding.json').read_text())
        self.assertEqual(_path_digest(str(first)), binding['source_path_sha256'])
        uids = self.render_chunks()
        response = self.upload()
        self.assertEqual(200, response.status_code, response.text)
        self.assertTrue(response.json()['reused'])
        self.assert_rendered_book_kept(uids, source)


if __name__ == '__main__':
    unittest.main()
