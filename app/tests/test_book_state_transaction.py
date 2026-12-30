import errno
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import book_state_transaction as books
from tests.test_support import (BookProtocolCases, get_book_original_slot,
                                intercept_book_publications)
import ghislaine_book_path_identity
import ghislaine_book_journal
import ghislaine_book_exchange
import ghislaine_book_workspace_cleanup
import ghislaine_book_transaction_recovery
from tests.refactor_patch_helpers import patch_family
import time


class BookStateTransactionTests(BookProtocolCases, unittest.TestCase):
    v3_only_tests = {
        # These read or build the v3 journal's generation fields, which v4
        # does not write; the values name objects in the v3 move sequence.
        'test_changed_generation_refuses_backup_and_replacement_recovery':
            'asserts v3 old/new_file_generation journal fields',
        'test_changed_generation_after_original_move_preserves_evidence':
            'asserts the v3 old_file_generation captured before old-0',
        'test_journal_without_generation_keeps_stat_identity_recovery':
            'builds a v3 journal to prove the identity fallback',
        'test_invalid_journal_generation_is_refused_without_mutation':
            'validates v3 generation journal schema',
        # A v3 backup slot is the object audited here; v4 leaves the original
        # in the rotated new-0 slot and has no separate old-N backup.
        'test_byte_recovery_preserves_same_content_foreign_original_backup':
            'replaces the v3 old-0 backup audit object',
        # v3 removes the target to old-N before publishing new-N, so a writer
        # can create that absent name; v4 never leaves a target absent and
        # covers substitution in test_book_state_1660_v4_replacements.
        'test_byte_transaction_preserves_target_created_during_publication':
            'depends on the target being absent between v3 backup and publish',
        'test_byte_recovery_preserves_new_target_even_if_bytes_match_staged_output':
            'depends on the target being absent between v3 backup and publish',
        'test_byte_recovery_preserves_same_content_foreign_target_after_publication':
            'asserts the interrupted v3 publish and journal version 3',
    }
    @unittest.skipIf(os.name == 'nt', 'POSIX pinned-parent relocation control')
    def test_relocated_move_parent_preserves_entries_and_fences_byte_and_stream_recovery(self):
        import source_upload_publication as publication
        exchange = self._book_protocol == 'v4'
        for streaming in (False, True):
            for replacement in (False, True):
                with self.subTest(streaming=streaming, replacement=replacement), \
                     tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary).resolve()
                    target = root / 'artifact'
                    target.write_bytes(b'owned original')
                    retained = root / 'retained-workspace'
                    original_slot = 'new-0' if exchange else 'old-0'
                    relocated = []
                    def relocate_workspace():
                        workspace = next(root.glob('.book-switch-*'))
                        if replacement:
                            (workspace / original_slot).rename(workspace / 'owned-retained')
                            (workspace / original_slot).write_bytes(b'foreign replacement')
                        workspace.rename(retained)
                        workspace.mkdir(mode=0o700)
                        relocated.append(True)
                    if exchange:
                        def after(published_target):
                            if published_target == target and not relocated:
                                relocate_workspace()
                        context = intercept_book_publications(books, after=after)
                    else:
                        move = publication.move_source_upload_exclusively
                        def relocate_after_move(source, destination, **kwargs):
                            move(source, destination, **kwargs)
                            if (str(source) == 'artifact' and str(destination) == 'old-0'
                                    and not relocated):
                                relocate_workspace()
                        context = patch.object(publication, 'move_source_upload_exclusively',
                                               relocate_after_move)
                    generated = b'generated'
                    value = (books.BookStateStream(io.BytesIO(generated), len(generated),
                             hashlib.sha256(generated).hexdigest()) if streaming else generated)
                    options = {'stream_byte_limit':100} if streaming else {}
                    with context:
                        with books.ensure_book_state(root), self.assertRaises((OSError, ValueError)):
                            books.apply_book_state_locked(root, {'artifact':value}, [], **options)
                    self.assertEqual([True], relocated)
                    # Fail-closed (issue 1660 residual race): parent authority
                    # loss never reverses a name, even when the owned entry
                    # still matches. The entry stays in the retained workspace
                    # and recovery fences on the preserved journal in both
                    # the plain and foreign-replacement cases.
                    original = retained / ('owned-retained' if replacement else original_slot)
                    self.assertEqual(b'owned original', original.read_bytes())
                    if replacement:
                        self.assertEqual(b'foreign replacement', (retained / original_slot).read_bytes())
                    if exchange:
                        # The exchange had already published the row, so the
                        # replacement is at the target, not a stage.
                        self.assertEqual(generated, target.read_bytes())
                    else:
                        self.assertFalse(target.exists())
                        self.assertEqual(generated, (retained / 'new-0').read_bytes())
                    def check():
                        self.assertEqual(b'owned original', original.read_bytes())
                        if exchange:
                            self.assertEqual(generated, target.read_bytes())
                        else:
                            self.assertEqual(generated, (retained / 'new-0').read_bytes())
                        if not exchange:
                            self.assertFalse(target.exists())
                        if replacement:
                            self.assertEqual(b'foreign replacement', (retained / original_slot).read_bytes())
                    from tests.test_support import WORKSPACE_CHANGED_MESSAGE, assert_book_journal_fenced
                    assert_book_journal_fenced(self, root, content_check=check,
                        expected_message=WORKSPACE_CHANGED_MESSAGE)

    def test_failed_journal_publication_preserves_edited_journal_and_workspace(self):
        import source_upload_publication as publication
        for streamed in (False, True):
            with self.subTest(streamed=streamed), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                target = root / 'script.json'
                target.write_bytes(b'original')
                move = publication.move_source_upload_exclusively
                def edit_after_move(*args, **kwargs):
                    result = move(*args, **kwargs)
                    with (root / books.JOURNAL).open('ab') as output:
                        output.write(b'foreign edit')
                    return result
                value = b'new'
                if streamed:
                    value = books.BookStateStream(io.BytesIO(value), len(value),
                                                  hashlib.sha256(value).hexdigest())
                with patch.object(publication, 'move_source_upload_exclusively',
                                  side_effect=edit_after_move):
                    with books.ensure_book_state(root), self.assertRaisesRegex(
                            books.BookJournalPublicationUncertain, 'journal changed during publication'):
                        books.apply_book_state_locked(root, {'script.json': value}, [],
                                                      stream_byte_limit=100)
                self.assertTrue((root / books.JOURNAL).read_bytes().endswith(b'foreign edit'))
                workspaces = list(root.glob('.book-switch-*'))
                self.assertEqual(1, len(workspaces))
                self.assertEqual(b'new', (workspaces[0] / 'new-0').read_bytes())
                self.assertEqual(b'original', target.read_bytes())

    @unittest.skipIf(os.name == 'nt', 'POSIX descriptor-relative journal update')
    def test_failed_phase_update_preserves_edited_temporary_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            version = ghislaine_book_journal._save_journal(root, {'phase': 'publishing'}, create=True)
            root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            names = []
            def edit_then_fail(source, destination, **kwargs):
                name = Path(source).name
                (root / name).write_bytes(b'foreign change')
                names.append(name)
                raise OSError('fixture replacement failure')
            try:
                with patch.object(books.os, 'replace', side_effect=edit_then_fail):
                    with self.assertRaises(books.BookJournalPublicationUncertain):
                        ghislaine_book_journal._save_journal(root, {'phase': 'committed'},
                                            expected_version=version, root_fd=root_fd)
            finally:
                os.close(root_fd)
            self.assertEqual(1, len(names))
            self.assertEqual(b'foreign change', (root / names[0]).read_bytes())
            self.assertEqual(version, ghislaine_book_path_identity._book_target_version(root / books.JOURNAL))

    def test_phase_update_read_failure_preserves_journal_and_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'script.json'
            target.write_bytes(b'original')
            replace, real_open = os.replace, os.open
            supports = set(os.supports_dir_fd)
            changed = []
            def after_replace(source, destination, *args, **kwargs):
                result = replace(source, destination, *args, **kwargs)
                if Path(destination).name == books.JOURNAL:
                    changed.append(True)
                return result
            def fail_read(path, flags, *args, **kwargs):
                if changed and Path(path).name == books.JOURNAL and not flags & os.O_WRONLY:
                    raise MemoryError('fixture read allocation failure')
                return real_open(path, flags, *args, **kwargs)
            with patch.object(books.os, 'replace', side_effect=after_replace), \
                 patch.object(books.os, 'open', side_effect=fail_read) as mocked_open:
                with patch.object(books.os, 'supports_dir_fd', supports | {mocked_open}):
                    with books.ensure_book_state(root), self.assertRaises(
                            books.BookJournalPublicationUncertain) as raised:
                        books.apply_book_state_locked(root, {'script.json': b'new'}, [])
            self.assertIsInstance(raised.exception.__cause__, MemoryError)
            self.assertEqual([True], changed)
            self.assertTrue((root / books.JOURNAL).exists())
            workspaces = list(root.glob('.book-switch-*'))
            self.assertEqual(1, len(workspaces))
            self.assertEqual(b'original', get_book_original_slot(root).read_bytes())
            self.assertEqual(b'new', target.read_bytes())

    def test_edited_phase_update_preserves_journal_and_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'script.json'
            target.write_bytes(b'original')
            replace = os.replace
            changed = []
            def edit_after_replace(source, destination, *args, **kwargs):
                result = replace(source, destination, *args, **kwargs)
                if Path(destination).name == books.JOURNAL:
                    journal = root / books.JOURNAL
                    before = journal.stat()
                    with journal.open('r+b') as output:
                        output.write(b'!')
                    os.utime(journal, ns=(before.st_atime_ns, before.st_mtime_ns))
                    changed.append(True)
                return result
            with patch.object(books.os, 'replace', side_effect=edit_after_replace):
                with books.ensure_book_state(root), self.assertRaisesRegex(
                        books.BookJournalPublicationUncertain, 'update is uncertain'):
                    books.apply_book_state_locked(root, {'script.json': b'new'}, [])
            self.assertEqual([True], changed)
            self.assertTrue((root / books.JOURNAL).read_bytes().startswith(b'!'))
            [workspace] = list(root.glob('.book-switch-*'))
            original = workspace / ('old-0' if (workspace / 'old-0').exists() else 'new-0')
            self.assertEqual(b'original', original.read_bytes())
            self.assertEqual(b'new', target.read_bytes())

    def test_same_size_journal_edit_after_publication_is_preserved(self):
        import source_upload_publication as publication
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            move = publication.move_source_upload_exclusively
            def edit_after_move(*args, **kwargs):
                result = move(*args, **kwargs)
                journal = root / books.JOURNAL
                before = journal.stat()
                with journal.open('r+b') as output:
                    output.write(b'!')
                os.utime(journal, ns=(before.st_atime_ns, before.st_mtime_ns))
                return result
            with patch.object(publication, 'move_source_upload_exclusively',
                              side_effect=edit_after_move):
                with books.ensure_book_state(root), self.assertRaisesRegex(
                        books.BookJournalPublicationUncertain, 'journal changed during publication'):
                    books.apply_book_state_locked(root, {'script.json': b'new'}, [])
            self.assertTrue((root / books.JOURNAL).read_bytes().startswith(b'!'))
            workspaces = list(root.glob('.book-switch-*'))
            self.assertEqual(1, len(workspaces))
            self.assertEqual(b'new', (workspaces[0] / 'new-0').read_bytes())

    @unittest.skipIf(os.name == 'nt', 'POSIX symlink fixture')
    def test_aliased_book_root_is_rejected_before_creating_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            outside = root / 'outside'
            outside.mkdir()
            alias = root / 'alias'
            alias.symlink_to(outside, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'direct'):
                with books.ensure_book_state(alias):
                    self.fail('Aliased book root was admitted')
            self.assertEqual([], list(outside.iterdir()))

    @unittest.skipUnless(os.name != 'nt' and os.open in os.supports_dir_fd,
                         'POSIX directory descriptors required')
    def test_process_death_before_initial_journal_publication_never_exposes_partial_final(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = r'''import os,sys
from pathlib import Path
import ghislaine_book_journal
import book_state_transaction as books
import source_upload_publication as publication
root=Path(sys.argv[1]); descriptor=os.open(root, os.O_RDONLY|os.O_DIRECTORY)
publication.move_source_upload_exclusively=lambda *_args,**_kwargs: os._exit(77)
ghislaine_book_journal._save_journal(root, {'version':3,'phase':'publishing'}, create=True,
                    root_fd=descriptor)
'''
            result = subprocess.run([sys.executable, '-c', code, tmp], cwd=Path(__file__).parent.parent)
            self.assertEqual(77, result.returncode)
            self.assertFalse((Path(tmp) / books.JOURNAL).exists())

    @unittest.skipUnless(os.name != 'nt' and os.open in os.supports_dir_fd,
                         'POSIX directory descriptors required')
    def test_failed_initial_journal_fsync_preserves_partial_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            actual_fsync = os.fsync
            calls = 0
            def fail_first_fsync(fd):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise OSError('injected journal fsync failure')
                return actual_fsync(fd)
            try:
                with patch.object(books.os, 'fsync', side_effect=fail_first_fsync), \
                        self.assertRaisesRegex(OSError, 'injected'):
                    ghislaine_book_journal._save_journal(root, {'version':3}, create=True, root_fd=descriptor)
            finally:
                os.close(descriptor)
            self.assertFalse((root / books.JOURNAL).exists())
            self.assertEqual(1, len(list(root.glob(books.JOURNAL + ".new-*"))))

    @unittest.skipUnless(os.name != 'nt' and os.open in os.supports_dir_fd,
                         'POSIX directory descriptors required')
    def test_journal_update_preserves_reused_temporary_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                version = ghislaine_book_journal._save_journal(
                    root, {'version':3, 'phase':'publishing'}, create=True,
                    root_fd=descriptor)
                replace = os.replace
                foreign = b'foreign data'
                def reuse_name(source, destination, **kwargs):
                    replace(source, destination, **kwargs)
                    planted = os.open(source, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                                      0o600, dir_fd=kwargs['src_dir_fd'])
                    with os.fdopen(planted, 'wb') as output:
                        output.write(foreign)
                with patch.object(books.os, 'replace', side_effect=reuse_name):
                    ghislaine_book_journal._save_journal(root, {'version':3, 'phase':'committed'},
                                        expected_version=version, root_fd=descriptor)
            finally:
                os.close(descriptor)
            temporary = list(root.glob(f'{books.JOURNAL}.new-*'))
            self.assertEqual(1, len(temporary))
            self.assertEqual(foreign, temporary[0].read_bytes())

    @unittest.skipUnless(os.name != 'nt' and os.open in os.supports_dir_fd,
                         'POSIX directory descriptors required')
    def test_parent_identity_capture_refuses_substitution_and_missing_suffix_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); parent = root/'sub'; parent.mkdir()
            descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                expected = ghislaine_book_path_identity._capture_target_parent_identities(descriptor, 'sub/file')
                missing = ghislaine_book_path_identity._capture_target_parent_identities(descriptor, 'absent/child/file')
                self.assertEqual([None, None], missing[1:])
                ghislaine_book_path_identity._require_target_parent_identities(descriptor, 'sub/file', expected)
                parent.rename(root/'retained'); parent.mkdir()
                with self.assertRaisesRegex(ValueError, 'parent changed'):
                    ghislaine_book_path_identity._require_target_parent_identities(descriptor, 'sub/file', expected)
                (root/'absent').mkdir()
                with self.assertRaisesRegex(ValueError, 'parent changed'):
                    ghislaine_book_path_identity._require_target_parent_identities(descriptor, 'absent/child/file', missing)
            finally:
                os.close(descriptor)

    @unittest.skipUnless(os.name != 'nt' and os.open in os.supports_dir_fd,
                         'POSIX directory descriptors required')
    def test_parent_change_before_first_move_cleans_byte_journal_and_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / 'sub').mkdir(); target = root / 'sub/file.json'
            target.write_bytes(b'original')
            with books.ensure_book_state(root), \
                    patch_family((ghislaine_book_workspace_cleanup, ghislaine_book_transaction_recovery, books), '_require_transaction_parent_identities',
                                 side_effect=ValueError('parent changed')), \
                    self.assertRaisesRegex(ValueError, 'parent changed'):
                books.apply_book_state_locked(root, {'sub/file.json': b'replacement'}, [])
            self.assertEqual(b'original', target.read_bytes())
            self.assertFalse((root / books.JOURNAL).exists())
            self.assertEqual([], list(root.glob('.book-switch-*')))

    @unittest.skipIf(os.name == 'nt', 'POSIX surrogate-escaped filename required')
    def test_stream_digest_accepts_surrogate_escaped_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = os.fsdecode(b'non-utf8-\xff')
            try:
                (root / name).write_bytes(b'content')
            except OSError as error:
                if error.errno != errno.EILSEQ:
                    raise
                self.skipTest('this filesystem refuses non-UTF-8 names (macOS APFS)')
            digest = ghislaine_book_path_identity._bounded_book_digest(root, ghislaine_book_path_identity._BookScanBudget(1024, 8, None))
            self.assertRegex(digest, r'^[0-9a-f]{64}$')
    def test_scalar_journal_entry_is_rejected_without_mutation(self):
        for version in (2, 3):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                journal = root / books.JOURNAL
                raw = json.dumps({'version': version, 'phase': 'publishing',
                                  'workspace': '.book-switch-test', 'entries': [42]}).encode()
                journal.write_bytes(raw)
                with self.assertRaisesRegex(ValueError, 'entries'):
                    books.recover_book_state_locked(root)
                self.assertEqual(raw, journal.read_bytes())
    def test_stream_admission_is_bound_to_the_admitted_root_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary); root = base/'book'; root.mkdir()
            (root/'audio.wav').write_bytes(b'original')
            retained = base/'retained'
            with books.ensure_book_state(root):
                if os.name == 'nt':
                    # The native guard keeps the admitted root from moving.
                    with self.assertRaises(PermissionError):
                        root.rename(retained)
                    self.assertEqual(b'original', (root/'audio.wav').read_bytes())
                    return
                root.rename(retained); root.mkdir()
                (root/'foreign').write_bytes(b'preserve')
                with self.assertRaisesRegex(ValueError, 'admission'):
                    books.apply_book_state_locked(
                        root, {'audio.wav':books.BookStateStream(
                            io.BytesIO(b'generated'), 9,
                            hashlib.sha256(b'generated').hexdigest())}, [],
                        stream_byte_limit=100)
            self.assertEqual(b'preserve', (root/'foreign').read_bytes())
            self.assertFalse((root/'audio.wav').exists())
            self.assertEqual(b'original', (retained/'audio.wav').read_bytes())

    def test_staged_replacement_change_after_journal_is_refused_before_original_move(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); target = root/'script.json'; target.write_bytes(b'original')
            save = ghislaine_book_journal._save_journal; changed = []
            def replace_staged(directory, document, **kwargs):
                result = save(directory, document, **kwargs)
                if document['phase'] == 'publishing' and not changed:
                    staged = root/document['workspace']/'new-0'
                    staged.unlink(); staged.write_bytes(b'foreign')
                    changed.append(True)
                return result
            with patch_family((ghislaine_book_workspace_cleanup, ghislaine_book_transaction_recovery, books), '_save_journal', side_effect=replace_staged):
                with books.ensure_book_state(root), self.assertRaisesRegex(
                        ValueError, 'cleanup was refused') as raised:
                    books.apply_book_state_locked(root, {'script.json':b'generated'}, [])
            self.assertIsInstance(raised.exception.__cause__, ValueError)
            self.assertIn('replacement', str(raised.exception.__cause__))
            self.assertEqual(b'original', target.read_bytes())
            self.assertTrue((root/books.JOURNAL).exists())

    def test_byte_emergency_cleanup_preserves_workspace_if_journal_changed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / 'script.json'
            target.write_bytes(b'original')
            foreign = b'{"foreign":"journal"}'
            changed = []
            validate = ghislaine_book_path_identity._validate_staged_replacement
            checks = []
            def replace_journal_then_refuse(*args, **kwargs):
                checks.append(True)
                if len(checks) == 2:
                    journal = root / books.JOURNAL
                    journal.unlink()
                    journal.write_bytes(foreign)
                    changed.append(True)
                    raise ValueError('staged replacement changed')
                return validate(*args, **kwargs)
            with patch.object(books, '_validate_staged_replacement',
                              side_effect=replace_journal_then_refuse):
                with books.ensure_book_state(root), self.assertRaisesRegex(
                        ValueError, 'journal changed') as raised:
                    books.apply_book_state_locked(root, {'script.json': b'generated'}, [])
            self.assertTrue(changed)
            self.assertIsInstance(raised.exception.__cause__, ValueError)
            self.assertIn('replacement changed', str(raised.exception.__cause__))
            self.assertEqual(foreign, (root / books.JOURNAL).read_bytes())
            stages = list(root.glob('.book-switch-*/new-0'))
            self.assertEqual(1, len(stages))
            self.assertEqual(b'generated', stages[0].read_bytes())
            self.assertEqual(b'original', target.read_bytes())

    @unittest.skipIf(os.name == 'nt', 'POSIX symlink fixture')
    def test_symlinked_book_ancestor_is_rejected_before_staging(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary); real = base/'real'; real.mkdir(); root = real/'book'; root.mkdir()
            alias = base/'alias'; alias.symlink_to(real, target_is_directory=True)
            aliased_root = alias/'book'
            with self.assertRaisesRegex(ValueError, 'direct directory'):
                books.apply_book_state_locked(aliased_root, {'script.json':b'generated'}, [])
            self.assertFalse((root/books.JOURNAL).exists())
            self.assertFalse(list(root.glob('.book-switch-*')))

    @unittest.skipUnless(os.name != 'nt' and os.open in os.supports_dir_fd
                         and os.mkdir in os.supports_dir_fd,
                         'POSIX descriptor-relative staging unavailable')
    def test_root_relocation_during_staging_cannot_publish_into_replacement_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary); root = base/'book'; root.mkdir()
            target = root/'script.json'; target.write_bytes(b'original')
            retained = base/'retained-book'; stage = ghislaine_book_path_identity._stage_book_stream
            relocated = []
            def relocate_root(*args, **kwargs):
                result = stage(*args, **kwargs)
                if not relocated:
                    root.rename(retained)
                    root.mkdir()
                    (root/'foreign').write_bytes(b'do not modify')
                    relocated.append(True)
                return result
            with patch.object(books, '_stage_book_stream', side_effect=relocate_root):
                with books.ensure_book_state(root), self.assertRaisesRegex(ValueError, 'root changed'):
                    books.apply_book_state_locked(root, {'script.json':b'generated'}, [])
            self.assertEqual(b'do not modify', (root/'foreign').read_bytes())
            self.assertFalse((root/'script.json').exists())
            self.assertEqual(b'original', (retained/'script.json').read_bytes())
            self.assertFalse((retained/books.JOURNAL).exists())
            self.assertEqual([], list(retained.glob('.book-switch-*')))

    def test_byte_target_changed_before_commit_keeps_publishing_recovery_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'script.json'
            target.write_bytes(b'original')
            validate = ghislaine_book_workspace_cleanup._validate_byte_cleanup_targets
            changed = []
            def change_before_validation(rows, targets, phase, cancel_check=None, index=None):
                if phase == 'committed' and not changed:
                    target.write_bytes(b'writer edit')
                    changed.append(True)
                return validate(rows, targets, phase, cancel_check=cancel_check, index=index)
            with patch_family((ghislaine_book_workspace_cleanup, books), '_validate_byte_cleanup_targets',
                              side_effect=change_before_validation):
                with books.ensure_book_state(root), self.assertRaises(ValueError):
                    books.apply_book_state_locked(root, {'script.json': b'generated'}, [])
            self.assertTrue(changed)
            # Under every protocol: the writer's edit stays the live book, the
            # journal keeps 'publishing' and the original stays in its slot.
            self.assertEqual(b'writer edit', target.read_bytes())
            journal = json.loads((root / books.JOURNAL).read_text())
            self.assertEqual('publishing', journal['phase'])
            self.assertEqual(b'original', get_book_original_slot(root).read_bytes())

    def test_phase_update_refuses_journal_replaced_before_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'script.json'
            target.write_bytes(b'original')
            save = ghislaine_book_journal._save_journal
            foreign = b'{"foreign":"journal"}'
            replaced = []
            def replace_before_update(directory, document, **kwargs):
                if kwargs.get('expected_version') is not None and not replaced:
                    journal = root / books.JOURNAL
                    journal.unlink()
                    journal.write_bytes(foreign)
                    replaced.append(True)
                return save(directory, document, **kwargs)
            with patch_family((ghislaine_book_workspace_cleanup, ghislaine_book_transaction_recovery, books), '_save_journal', side_effect=replace_before_update):
                with books.ensure_book_state(root), self.assertRaises(ValueError):
                    books.apply_book_state_locked(root, {'script.json': b'generated'}, [])
            self.assertTrue(replaced)
            self.assertEqual(foreign, (root / books.JOURNAL).read_bytes())
            self.assertEqual(b'generated', target.read_bytes())
            [workspace] = list(root.glob('.book-switch-*'))
            original = workspace / ('old-0' if (workspace / 'old-0').exists() else 'new-0')
            self.assertEqual(b'original', original.read_bytes())

    @unittest.skipIf(os.name == 'nt', 'Windows junction qualification requires a native test')
    def test_byte_publication_refuses_parent_symlink_swap(self):
        with tempfile.TemporaryDirectory() as temporary, tempfile.TemporaryDirectory() as outside_dir:
            root, outside = Path(temporary), Path(outside_dir)
            parent = root / 'sub'; parent.mkdir()
            save = ghislaine_book_journal._save_journal; swapped = []
            def swap_after_journal(directory, document, **kwargs):
                result = save(directory, document, **kwargs)
                if document['phase'] == 'publishing' and not swapped:
                    parent.rename(root / 'retained')
                    parent.symlink_to(outside, target_is_directory=True)
                    swapped.append(True)
                return result
            with patch_family((ghislaine_book_workspace_cleanup, ghislaine_book_transaction_recovery, books), '_save_journal', side_effect=swap_after_journal):
                with books.ensure_book_state(root), self.assertRaises((OSError, ValueError)):
                    books.apply_book_state_locked(root, {'sub/file':b'generated'}, [])
            self.assertTrue(swapped)
            self.assertFalse((outside / 'file').exists())
            self.assertFalse((root / books.JOURNAL).exists())
            self.assertEqual([], list(root.glob('.book-switch-*')))

    @unittest.skipIf(os.name == 'nt', 'Windows junction qualification requires a native test')
    def test_byte_cleanup_refuses_parent_swapped_after_publication(self):
        with tempfile.TemporaryDirectory() as temporary, tempfile.TemporaryDirectory() as outside_dir:
            root, outside = Path(temporary), Path(outside_dir)
            parent = root / 'sub'; parent.mkdir()
            target = parent / 'file'; target.write_bytes(b'original')
            swapped = []
            def swap_parent():
                parent.rename(root / 'retained')
                (root / 'retained' / 'file').rename(outside / 'file')
                parent.symlink_to(outside, target_is_directory=True)
                swapped.append(True)
            if self._book_protocol == 'v4':
                def after(published_target):
                    if published_target == target and not swapped:
                        swap_parent()
                context = intercept_book_publications(books, after=after)
            else:
                move = ghislaine_book_exchange._move
                def swap_after_publish(source, destination, **kwargs):
                    result = move(source, destination, **kwargs)
                    if Path(destination) == target and not swapped:
                        swap_parent()
                    return result
                context = patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, books), '_move', side_effect=swap_after_publish)
            with context:
                with books.ensure_book_state(root), self.assertRaises((OSError, ValueError)):
                    books.apply_book_state_locked(root, {'sub/file': b'generated'}, [])
            self.assertTrue(swapped)
            self.assertEqual(b'generated', (outside / 'file').read_bytes())
            self.assertEqual(b'original', get_book_original_slot(root).read_bytes())
            self.assertTrue((root / books.JOURNAL).exists())
            document = json.loads((root / books.JOURNAL).read_text())
            self.assertEqual(2, len(document['target_parent_identities'][0]))
            with self.assertRaisesRegex(ValueError, 'parent changed'):
                with books.ensure_book_state(root):
                    self.fail('Recovery followed a substituted target parent')
            self.assertEqual(b'generated', (outside / 'file').read_bytes())
            self.assertEqual(b'original', get_book_original_slot(root).read_bytes())
    def test_byte_transaction_preserves_edit_made_during_original_move(self):
        # A conflict can leave recovery fenced; it must not silently delete the
        # writer's changed backup while publishing the generated replacement.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); target = root / 'script.json'
            target.write_bytes(b'original')
            injected = []
            def edit_before_publication(published_target):
                if published_target == target and not injected:
                    target.write_bytes(b'writer edit'); injected.append(True)
            if self._book_protocol == 'v4':
                context = intercept_book_publications(books, before=edit_before_publication)
            else:
                move = ghislaine_book_exchange._move
                def edit_before_backup(source, destination, **kwargs):
                    if Path(source) == target and not injected:
                        target.write_bytes(b'writer edit'); injected.append(True)
                    return move(source, destination, **kwargs)
                context = patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, books), '_move', side_effect=edit_before_backup)
            with context:
                with books.ensure_book_state(root), self.assertRaises((OSError, ValueError)):
                    books.apply_book_state_locked(root, {'script.json':b'generated'}, [])
            self.assertTrue(injected)
            self.assertEqual(b'writer edit', target.read_bytes())
            journal = json.loads((root / books.JOURNAL).read_text())   # kept, as on main
            if journal['version'] == 4:
                # Nothing was exchanged, so the writer's file is the target
                # and our staged replacement stays in new-0.
                self.assertEqual(b'generated',
                                 (root / journal['workspace'] / 'new-0').read_bytes())
            else:
                self.assertFalse((root / journal['workspace'] / 'old-0').exists())

    @unittest.skipIf(os.name == 'nt', 'POSIX mode semantics required')
    def test_byte_transaction_preserves_mode_change_during_original_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); target = root / 'script.json'
            target.write_bytes(b'original'); target.chmod(0o600)
            injected = []
            def chmod_before_publication(published_target):
                if published_target == target and not injected:
                    target.chmod(0o640); injected.append(True)
            if self._book_protocol == 'v4':
                context = intercept_book_publications(books, before=chmod_before_publication)
            else:
                move = ghislaine_book_exchange._move
                def chmod_before_backup(source, destination, **kwargs):
                    if Path(source) == target and not injected:
                        target.chmod(0o640); injected.append(True)
                    return move(source, destination, **kwargs)
                context = patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, books), '_move', side_effect=chmod_before_backup)
            with context:
                with books.ensure_book_state(root), self.assertRaises((OSError, ValueError)):
                    books.apply_book_state_locked(root, {'script.json':b'generated'}, [])
            self.assertEqual(0o640, target.stat().st_mode & 0o777)
            self.assertEqual(b'original', target.read_bytes())
            self.assertEqual([], list(root.glob('.book-switch-*/old-0')))

    @unittest.skipIf(os.name == 'nt', 'Windows may deny moving an open file')
    def test_byte_transaction_preserves_backup_edited_before_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); target = root / 'script.json'
            target.write_bytes(b'original')
            injected = []
            with target.open('r+b') as writer:
                def edit_after_publication(published_target):
                    if published_target == target and not injected:
                        writer.seek(0); writer.write(b'writer edit'); writer.truncate(); writer.flush()
                        injected.append(True)
                with intercept_book_publications(books, after=edit_after_publication):
                    with books.ensure_book_state(root), self.assertRaises((OSError, ValueError)):
                        books.apply_book_state_locked(root, {'script.json':b'generated'}, [])
            self.assertTrue(injected)
            # The journal stays and nothing is deleted under every protocol
            # (#1660); where each object ends up is the protocol's own rule.
            journal = json.loads((root / books.JOURNAL).read_text())
            if self._book_protocol == 'v4':
                # v4 undoes its swap in line, so the edited original is live
                # again and our replacement waits in its slot.
                self.assertEqual(b'writer edit', target.read_bytes())
                self.assertEqual(b'generated', (root / journal['workspace'] / 'new-0').read_bytes())
            else:
                self.assertEqual(b'generated', target.read_bytes())
                self.assertEqual(b'writer edit', get_book_original_slot(root).read_bytes())

    @unittest.skipIf(os.name == 'nt', 'Windows may deny moving an open file')
    def test_committed_byte_recovery_preserves_backup_modified_after_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); target = root / 'script.json'
            target.write_bytes(b'original')
            save = ghislaine_book_journal._save_journal; injected = []
            with target.open('r+b') as writer:
                def edit_after_commit(directory, document, **kwargs):
                    result = save(directory, document, **kwargs)
                    if document['phase'] == 'committed' and not injected:
                        writer.seek(0); writer.write(b'writer edit'); writer.truncate(); writer.flush()
                        injected.append(True)
                    return result
                with patch_family((ghislaine_book_workspace_cleanup, ghislaine_book_transaction_recovery, books), '_save_journal', side_effect=edit_after_commit):
                    with books.ensure_book_state(root), self.assertRaises(ValueError):
                        books.apply_book_state_locked(root, {'script.json':b'generated'}, [])
            self.assertTrue(injected)
            # The target is committed, so the edited backup is quarantined (#1660).
            from tests.test_support import get_quarantined_path
            [quarantine] = [entry for entry in root.iterdir()
                            if entry.name.startswith(books.QUARANTINE_PREFIX)]
            journal = json.loads((quarantine / books.QUARANTINE_JOURNAL).read_text())
            self.assertEqual('committed', journal['phase'])
            slot = 'new-0' if journal['version'] == 4 else 'old-0'
            backup = get_quarantined_path(self, root, root / journal['workspace'] / slot)
            self.assertEqual(b'writer edit', backup.read_bytes())
            self.assertEqual(b'generated', target.read_bytes())

    def test_committed_byte_cleanup_refuses_unknown_workspace_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); target = root / 'script.json'
            target.write_bytes(b'original')
            save = ghislaine_book_journal._save_journal; injected = []
            def add_unknown(directory, document, **kwargs):
                result = save(directory, document, **kwargs)
                if document['phase'] == 'committed' and not injected:
                    foreign = root / document['workspace'] / 'foreign'
                    foreign.write_bytes(b'user data'); injected.append(foreign)
                return result
            with patch_family((ghislaine_book_workspace_cleanup, ghislaine_book_transaction_recovery, books), '_save_journal', side_effect=add_unknown):
                with books.ensure_book_state(root), self.assertRaises(ValueError):
                    books.apply_book_state_locked(root, {'script.json':b'generated'}, [])
            from tests.test_support import get_quarantined_path
            self.assertEqual(b'user data', get_quarantined_path(self, root, injected[0]).read_bytes())

    def test_legacy_recovered_cleanup_refuses_unowned_workspace_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / '.book-switch-legacy-fixture'
            workspace.mkdir()
            foreign = workspace / 'user-data.bin'
            foreign.write_bytes(b'preserve me')
            target = root / 'script.json'
            target.write_bytes(b'after')
            (root / books.JOURNAL).write_text(json.dumps({
                'version': 1,
                'phase': 'recovered',
                'workspace': workspace.name,
                'entries': [{
                    'path': target.name,
                    'existed': False,
                    'old_sha256': None,
                    'new_sha256': hashlib.sha256(b'after').hexdigest(),
                }],
            }))
            with self.assertRaises(ValueError):
                with books.ensure_book_state(root):
                    self.fail('Unvalidated recovered cleanup was admitted')
            self.assertEqual(b'preserve me', foreign.read_bytes())
            self.assertTrue((root / books.JOURNAL).exists())
            self.assertEqual(b'after', target.read_bytes())

    def test_committed_byte_cleanup_refuses_entry_added_after_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'script.json'
            target.write_bytes(b'original')
            validate = ghislaine_book_workspace_cleanup._validate_byte_cleanup_targets
            planted = []
            def add_after_validation(rows, targets, phase, cancel_check=None, index=None):
                result = validate(rows, targets, phase, cancel_check=cancel_check, index=index)
                if phase == 'committed' and not planted:
                    workspace = root / json.loads(
                        (root / books.JOURNAL).read_text())['workspace']
                    foreign = Path(workspace) / 'foreign'
                    foreign.write_bytes(b'user data')
                    planted.append(foreign)
                return result
            with patch_family((ghislaine_book_workspace_cleanup, books), '_validate_byte_cleanup_targets',
                              side_effect=add_after_validation):
                with books.ensure_book_state(root), self.assertRaises(ValueError):
                    books.apply_book_state_locked(root, {'script.json': b'generated'}, [])
            self.assertEqual(1, len(planted))
            from tests.test_support import get_quarantined_path
            self.assertEqual(b'user data', get_quarantined_path(self, root, planted[0]).read_bytes())
            self.assertEqual(b'generated', target.read_bytes())

    def test_cleanup_refuses_to_unlink_replaced_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'script.json'
            target.write_bytes(b'original')
            cleanup = ghislaine_book_workspace_cleanup._cleanup_validated_byte_workspace
            foreign = b'{"foreign":"journal"}'
            replaced = []
            def replace_after_cleanup(directory, workspace, document, targets, journal_version,
                                      cancel_check=None):
                result = cleanup(directory, workspace, document, targets, journal_version,
                                 cancel_check=cancel_check)
                journal = root / books.JOURNAL
                journal.unlink()
                journal.write_bytes(foreign)
                replaced.append(True)
                return result
            with patch.object(ghislaine_book_workspace_cleanup, '_cleanup_validated_byte_workspace',
                              side_effect=replace_after_cleanup):
                with books.ensure_book_state(root), self.assertRaises(ValueError):
                    books.apply_book_state_locked(root, {'script.json': b'generated'}, [])
            self.assertTrue(replaced)
            self.assertEqual(foreign, (root / books.JOURNAL).read_bytes())
            self.assertEqual(b'generated', target.read_bytes())

    def test_recovery_binds_cleanup_to_journal_identity_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'script.json'
            target.write_bytes(b'generated')
            workspace = root / '.book-switch-fixture'
            workspace.mkdir()
            backup = workspace / 'old-0'
            backup.write_bytes(b'original')
            old_version = ghislaine_book_path_identity._book_target_version(backup)
            new_version = ghislaine_book_path_identity._book_target_version(target)
            document = {
                'version': 3,
                'phase': 'committed',
                'workspace': workspace.name,
                'entries': [{
                    'path': target.name,
                    'existed': True,
                    'old_sha256': hashlib.sha256(b'original').hexdigest(),
                    'new_sha256': hashlib.sha256(b'generated').hexdigest(),
                    'old_file_identity': [old_version[index] for index in (0, 1, 2, 3, 5, 6)],
                    'new_file_identity': [new_version[0], new_version[1]],
                }],
            }
            ghislaine_book_journal._save_journal(root, document)
            validate = ghislaine_book_transaction_recovery._validate_committed_byte_backups
            foreign = b'{"foreign":"new transaction"}'
            def replace_after_read(workspace_path, rows, targets, cancel_check=None):
                result = validate(workspace_path, rows, targets, cancel_check=cancel_check)
                journal = root / books.JOURNAL
                journal.unlink()
                journal.write_bytes(foreign)
                return result
            with patch_family((ghislaine_book_transaction_recovery, books), '_validate_committed_byte_backups',
                              side_effect=replace_after_read):
                with self.assertRaises(ValueError):
                    with books.ensure_book_state(root):
                        self.fail('Cleanup used a journal replaced after its read')
            self.assertEqual(foreign, (root / books.JOURNAL).read_bytes())
            self.assertEqual(b'original', backup.read_bytes())
            self.assertEqual(b'generated', target.read_bytes())

    def test_byte_directory_cleanup_refuses_nested_entry_added_after_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / 'chapters'
            (directory / 'nested').mkdir(parents=True)
            (directory / 'nested' / 'owned').write_bytes(b'owned')
            validate = ghislaine_book_workspace_cleanup._validate_byte_workspace_for_cleanup
            planted = []
            def add_nested(workspace, document, cancel_check=None):
                result = validate(workspace, document, cancel_check=cancel_check)
                foreign = Path(workspace) / 'old-0' / 'nested' / 'foreign'
                foreign.write_bytes(b'user data')
                planted.append(foreign)
                return result
            with patch.object(ghislaine_book_workspace_cleanup, '_validate_byte_workspace_for_cleanup',
                              side_effect=add_nested):
                with books.ensure_book_state(root), self.assertRaises(ValueError):
                    books.apply_book_state_locked(root, {}, ['chapters'])
            from tests.test_support import get_quarantined_path
            # Cleanup still refuses; recovery then quarantines (#1660).
            self.assertEqual(b'user data', get_quarantined_path(self, root, planted[0]).read_bytes())

    def test_stream_directory_cleanup_refuses_nested_entry_added_after_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / 'chapters'
            (directory / 'nested').mkdir(parents=True)
            (directory / 'nested' / 'owned').write_bytes(b'owned')
            validate = ghislaine_book_workspace_cleanup._validate_stream_workspace_for_cleanup
            planted = []
            def add_nested(workspace, document, cancel_check=None):
                result = validate(workspace, document, cancel_check=cancel_check)
                foreign = Path(workspace) / 'old-1' / 'nested' / 'foreign'
                foreign.write_bytes(b'user data')
                planted.append(foreign)
                return result
            source = books.BookStateStream(io.BytesIO(b'generated'), len(b'generated'),
                                           hashlib.sha256(b'generated').hexdigest())
            with patch.object(ghislaine_book_workspace_cleanup, '_validate_stream_workspace_for_cleanup',
                              side_effect=add_nested):
                with books.ensure_book_state(root), self.assertRaises(ValueError):
                    books.apply_book_state_locked(root, {'script.json': source}, ['chapters'],
                                                  stream_byte_limit=1024)
            from tests.test_support import get_quarantined_path
            self.assertEqual(b'user data', get_quarantined_path(self, root, planted[0]).read_bytes())

    def test_legacy_v1_cleanup_requires_explicit_inspection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'script.json'
            target.write_bytes(b'generated')
            workspace = root / '.book-switch-legacy'
            workspace.mkdir()
            foreign = workspace / 'old-0'
            foreign.write_bytes(b'original')
            (root / books.JOURNAL).write_text(json.dumps({
                'version': 1,
                'phase': 'committed',
                'workspace': workspace.name,
                'entries': [{
                    'path': target.name,
                    'existed': True,
                    'old_sha256': hashlib.sha256(b'original').hexdigest(),
                    'new_sha256': hashlib.sha256(b'generated').hexdigest(),
                }],
            }))
            with self.assertRaisesRegex(ValueError, 'explicit recovery inspection'):
                with books.ensure_book_state(root):
                    self.fail('Identity-free v1 cleanup was admitted')
            self.assertEqual(b'original', foreign.read_bytes())
            self.assertEqual(b'generated', target.read_bytes())
            self.assertTrue((root / books.JOURNAL).exists())

    def test_committed_stream_cleanup_rechecks_target_before_deleting_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'script.json'
            target.write_bytes(b'original')
            validate = ghislaine_book_workspace_cleanup._validate_stream_workspace_for_cleanup
            changed = []
            def change_target_after_validation(workspace, document, cancel_check=None):
                result = validate(workspace, document, cancel_check=cancel_check)
                if document['phase'] == 'committed' and not changed:
                    target.write_bytes(b'writer edit')
                    changed.append(True)
                return result
            source = books.BookStateStream(io.BytesIO(b'generated'), len(b'generated'),
                                           hashlib.sha256(b'generated').hexdigest())
            with patch.object(ghislaine_book_workspace_cleanup, '_validate_stream_workspace_for_cleanup',
                              side_effect=change_target_after_validation):
                with books.ensure_book_state(root), self.assertRaises(ValueError):
                    books.apply_book_state_locked(root, {'script.json': source}, [],
                                                  stream_byte_limit=1024)
            self.assertTrue(changed)
            self.assertEqual(b'writer edit', target.read_bytes())
            backup = get_book_original_slot(root)
            self.assertTrue(backup.exists())
            self.assertEqual(b'original', backup.read_bytes())
            self.assertTrue((root / books.JOURNAL).exists())

    def test_byte_prejournal_failure_preserves_unowned_workspace_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            if os.name == 'nt':
                stage_bytes = books.save_adapter_publication_bytes
                def stage_then_foreign_windows(path, value, mode):
                    stage_bytes(path, value, mode)
                    (Path(path).parent / 'foreign').write_bytes(b'user data')
                    raise OSError('fixture staging failure')
                hook = patch.object(books, 'save_adapter_publication_bytes',
                                    side_effect=stage_then_foreign_windows)
            else:
                hook = None
            stage = ghislaine_book_path_identity._stage_book_stream
            def stage_then_foreign(path, value, *args, **kwargs):
                result = stage(path, value, *args, **kwargs)
                if Path(path).name == 'new-0':
                    directory_fd = kwargs.get('directory_fd')
                    descriptor = os.open('foreign', os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                                         0o600, dir_fd=directory_fd)
                    with os.fdopen(descriptor, 'wb') as output:
                        output.write(b'user data')
                    raise OSError('fixture staging failure')
                return result
            with (hook if hook else patch.object(books, '_stage_book_stream',
                                                side_effect=stage_then_foreign)):
                with books.ensure_book_state(root), self.assertRaises((OSError, ValueError)):
                    books.apply_book_state_locked(root, {'script.json': b'generated'}, [])
            survivors = list(root.glob('.book-switch-*/foreign'))
            self.assertEqual(1, len(survivors))
            self.assertEqual(b'user data', survivors[0].read_bytes())
            self.assertFalse((root / books.JOURNAL).exists())

    @unittest.skipIf(os.name == 'nt', 'POSIX descriptor-relative byte staging fixture')
    def test_prejournal_cleanup_refusal_preserves_original_staging_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = ghislaine_book_path_identity._stage_book_stream
            def change_first_then_fail(path, source, mode, cancel_check, **kwargs):
                if Path(path).name == 'new-1':
                    first = next(root.glob('.book-switch-*/new-0'))
                    first.write_bytes(b'foreign change')
                    raise OSError('fixture staging error')
                return stage(path, source, mode, cancel_check, **kwargs)
            with patch.object(books, '_stage_book_stream', side_effect=change_first_then_fail):
                with books.ensure_book_state(root), self.assertRaises(ValueError) as raised:
                    books.apply_book_state_locked(root, {'one': b'first', 'two': b'second'}, [])
            self.assertIsInstance(raised.exception.__cause__, OSError)
            self.assertIn('fixture staging error', str(raised.exception.__cause__))
            self.assertEqual(b'foreign change', next(root.glob('.book-switch-*/new-0')).read_bytes())
            self.assertFalse((root / books.JOURNAL).exists())

    def test_unchanged_partial_stream_is_cleaned_after_short_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = books.BookStateStream(io.BytesIO(b'a'), 3, hashlib.sha256(b'abc').hexdigest())
            with books.ensure_book_state(root), self.assertRaisesRegex(ValueError, 'ended early'):
                books.apply_book_state_locked(root, {'one': source}, [], stream_byte_limit=1024)
            self.assertEqual([], list(root.glob('.book-switch-*')))
            self.assertFalse((root / books.JOURNAL).exists())

    def test_missing_final_stage_version_preserves_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = ghislaine_book_path_identity._stage_book_stream
            def fail_capture(path, source, mode, cancel_check, **kwargs):
                def unavailable(_info):
                    raise OSError('fixture final observation failure')
                kwargs['on_finish'] = unavailable
                return stage(path, source, mode, cancel_check, **kwargs)
            source = books.BookStateStream(io.BytesIO(b'first'), 5, hashlib.sha256(b'first').hexdigest())
            with patch.object(books, '_stage_book_stream', side_effect=fail_capture):
                with books.ensure_book_state(root), self.assertRaisesRegex(
                        ValueError, 'version unavailable') as raised:
                    books.apply_book_state_locked(root, {'one': source}, [], stream_byte_limit=1024)
            self.assertIsInstance(raised.exception.__cause__, OSError)
            staged = list(root.glob('.book-switch-*/new-0'))
            self.assertEqual(1, len(staged))
            self.assertEqual(b'first', staged[0].read_bytes())
            self.assertFalse((root / books.JOURNAL).exists())

    def test_cleanup_refuses_required_versions_when_none_supplied(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp) / '.book-switch-test'
            workspace.mkdir()
            stage = workspace / 'new-0'
            stage.write_bytes(b'preserve')
            workspace_stat = workspace.stat()
            stage_stat = stage.stat()
            with self.assertRaisesRegex(ValueError, 'version unavailable'):
                ghislaine_book_workspace_cleanup._cleanup_unpublished_stream_workspace(
                    workspace, (workspace_stat.st_dev, workspace_stat.st_ino),
                    {'new-0': (stage_stat.st_dev, stage_stat.st_ino)},
                    require_stage_versions=True)
            self.assertEqual(b'preserve', stage.read_bytes())

    def test_cleanup_refuses_renamed_away_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / '.book-switch-test'
            retained = root / 'retained-workspace'
            workspace.mkdir()
            stage = workspace / 'new-0'
            stage.write_bytes(b'preserve')
            workspace_stat = workspace.stat()
            stage_stat = stage.stat()
            workspace.rename(retained)
            with self.assertRaisesRegex(ValueError, 'workspace changed'):
                ghislaine_book_workspace_cleanup._cleanup_unpublished_stream_workspace(
                    workspace, (workspace_stat.st_dev, workspace_stat.st_ino),
                    {'new-0': (stage_stat.st_dev, stage_stat.st_ino)})
            self.assertEqual(b'preserve', (retained / 'new-0').read_bytes())

    def test_missing_second_stage_version_preserves_all_stages_and_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'one').write_bytes(b'original one')
            (root / 'two').write_bytes(b'original two')
            stage = ghislaine_book_path_identity._stage_book_stream
            def fail_second(path, source, mode, cancel_check, **kwargs):
                if Path(path).name == 'new-1':
                    def unavailable(_info):
                        raise OSError('fixture second stage observation failure')
                    kwargs['on_finish'] = unavailable
                return stage(path, source, mode, cancel_check, **kwargs)
            first = books.BookStateStream(io.BytesIO(b'first'), 5, hashlib.sha256(b'first').hexdigest())
            second = books.BookStateStream(io.BytesIO(b'second'), 6, hashlib.sha256(b'second').hexdigest())
            with patch.object(books, '_stage_book_stream', side_effect=fail_second):
                with books.ensure_book_state(root), self.assertRaisesRegex(
                        ValueError, 'version unavailable') as raised:
                    books.apply_book_state_locked(root, {'one': first, 'two': second}, [], stream_byte_limit=1024)
            self.assertIsInstance(raised.exception.__cause__, OSError)
            workspace = next(root.glob('.book-switch-*'))
            self.assertEqual(b'first', (workspace / 'new-0').read_bytes())
            self.assertEqual(b'second', (workspace / 'new-1').read_bytes())
            self.assertEqual(b'original one', (root / 'one').read_bytes())
            self.assertEqual(b'original two', (root / 'two').read_bytes())
            self.assertFalse((root / books.JOURNAL).exists())

    def test_partial_stage_changed_after_write_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = ghislaine_book_path_identity._stage_book_stream
            def change_after_failure(*args, **kwargs):
                try:
                    return stage(*args, **kwargs)
                except ValueError:
                    next(root.glob('.book-switch-*/new-0')).write_bytes(b'foreign change')
                    raise
            source = books.BookStateStream(io.BytesIO(b'a'), 3, hashlib.sha256(b'abc').hexdigest())
            with patch.object(books, '_stage_book_stream', side_effect=change_after_failure):
                with books.ensure_book_state(root), self.assertRaises(ValueError) as raised:
                    books.apply_book_state_locked(root, {'one': source}, [], stream_byte_limit=1024)
            stages = list(root.glob('.book-switch-*/new-0'))
            self.assertEqual(1, len(stages), 'Changed partial stage was removed')
            self.assertEqual(b'foreign change', stages[0].read_bytes())
            self.assertIsInstance(raised.exception.__cause__, ValueError)
            self.assertIn('ended early', str(raised.exception.__cause__))
            self.assertFalse((root / books.JOURNAL).exists())

    def test_completed_stream_changed_before_version_check_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = ghislaine_book_path_identity._stage_book_stream
            def change_after_write(*args, **kwargs):
                result = stage(*args, **kwargs)
                next(root.glob('.book-switch-*/new-0')).write_bytes(b'foreign change')
                return result
            source = books.BookStateStream(io.BytesIO(b'first'), 5, hashlib.sha256(b'first').hexdigest())
            with patch.object(books, '_stage_book_stream', side_effect=change_after_write):
                with books.ensure_book_state(root), self.assertRaises(ValueError):
                    books.apply_book_state_locked(root, {'one': source}, [], stream_byte_limit=1024)
            stages = list(root.glob('.book-switch-*/new-0'))
            self.assertEqual(1, len(stages))
            self.assertEqual(b'foreign change', stages[0].read_bytes())
            self.assertFalse((root / books.JOURNAL).exists())

    @unittest.skipIf(os.name == 'nt', 'POSIX descriptor-relative staging fixture')
    def test_completed_stage_changed_before_version_check_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = ghislaine_book_path_identity._stage_book_stream
            def change_after_write(*args, **kwargs):
                result = stage(*args, **kwargs)
                next(root.glob('.book-switch-*/new-0')).write_bytes(b'foreign change')
                return result
            with patch.object(books, '_stage_book_stream', side_effect=change_after_write):
                with books.ensure_book_state(root), self.assertRaises(ValueError):
                    books.apply_book_state_locked(root, {'one': b'first'}, [])
            stages = list(root.glob('.book-switch-*/new-0'))
            self.assertEqual(1, len(stages))
            self.assertEqual(b'foreign change', stages[0].read_bytes())
            self.assertFalse((root / books.JOURNAL).exists())

    @unittest.skipIf(os.name == 'nt', 'symlink creation may require privileges')
    def test_recovery_refuses_dangling_symlink_target_and_keeps_staged_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'script.json'
            save = ghislaine_book_journal._save_journal
            injected = []
            def plant_link(directory, document, **kwargs):
                result = save(directory, document, **kwargs)
                if document['phase'] == 'publishing' and not injected:
                    target.symlink_to(root / 'missing')
                    injected.append(True)
                return result
            with patch_family((ghislaine_book_workspace_cleanup, ghislaine_book_transaction_recovery, books), '_save_journal', side_effect=plant_link):
                with books.ensure_book_state(root), self.assertRaises((OSError, ValueError)):
                    books.apply_book_state_locked(root, {'script.json': b'generated'}, [])
            self.assertTrue(injected)
            self.assertTrue(target.is_symlink())
            self.assertEqual(1, len(list(root.glob('.book-switch-*/new-0'))))
            self.assertTrue((root / books.JOURNAL).exists())
            with self.assertRaises(ValueError):
                with books.ensure_book_state(root):
                    self.fail('Recovery consumed an occupied target')

    def test_committed_byte_cleanup_preserves_backup_when_target_changed(self):
        for remove in (False, True):
            with self.subTest(remove=remove), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); target = root / 'script.json'
                target.write_bytes(b'original')
                save = ghislaine_book_journal._save_journal; injected = []
                def change_target(directory, document, **kwargs):
                    result = save(directory, document, **kwargs)
                    if document['phase'] == 'committed' and not injected:
                        if remove:
                            target.unlink()
                        else:
                            target.write_bytes(b'writer edit')
                        injected.append(True)
                    return result
                with patch_family((ghislaine_book_workspace_cleanup, ghislaine_book_transaction_recovery, books), '_save_journal', side_effect=change_target):
                    with books.ensure_book_state(root), self.assertRaises(ValueError):
                        books.apply_book_state_locked(root, {'script.json':b'generated'}, [])
                self.assertEqual(b'original',
                                 get_book_original_slot(root).read_bytes())
                if remove:
                    self.assertFalse(target.exists())
                else:
                    self.assertEqual(b'writer edit', target.read_bytes())

    def test_byte_transaction_preserves_target_created_during_publication(self):
        # This tests only preservation on conflict. The resulting journal still
        # needs a separately designed, resumable conflict-resolution path.
        for existed in (False, True):
            with self.subTest(existed=existed), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); target = root / 'script.json'
                if existed:
                    target.write_bytes(b'original')
                move, save = ghislaine_book_exchange._move, ghislaine_book_journal._save_journal
                injected = []
                def after_move(source, destination, **kwargs):
                    result = move(source, destination, **kwargs)
                    if existed and Path(source) == target and not injected:
                        target.write_bytes(b'writer'); injected.append(True)
                    return result
                def after_journal(directory, data, **kwargs):
                    result = save(directory, data, **kwargs)
                    if not existed and data['phase'] == 'publishing' and not injected:
                        target.write_bytes(b'writer'); injected.append(True)
                    return result
                with patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, books), '_move', side_effect=after_move), \
                     patch_family((ghislaine_book_workspace_cleanup, ghislaine_book_transaction_recovery, books), '_save_journal', side_effect=after_journal):
                    with books.ensure_book_state(root), self.assertRaises((OSError, ValueError)):
                        books.apply_book_state_locked(root, {'script.json':b'generated'}, [])
                self.assertTrue(injected)
                self.assertEqual(b'writer', target.read_bytes())
                self.assertTrue((root / books.JOURNAL).exists())
                if existed:
                    journal = json.loads((root / books.JOURNAL).read_text())
                    self.assertEqual(b'original', (root / journal['workspace'] / 'old-0').read_bytes())

    def test_byte_recovery_preserves_new_target_even_if_bytes_match_staged_output(self):
        for existed in (False, True):
            with self.subTest(existed=existed), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); target = root / 'script.json'
                if existed:
                    target.write_bytes(b'original')
                move, save = ghislaine_book_exchange._move, ghislaine_book_journal._save_journal
                injected = []
                def after_move(source, destination, **kwargs):
                    result = move(source, destination, **kwargs)
                    if existed and Path(source) == target and not injected:
                        target.write_bytes(b'generated'); injected.append(True)
                    return result
                def after_journal(directory, data, **kwargs):
                    result = save(directory, data, **kwargs)
                    if not existed and data['phase'] == 'publishing' and not injected:
                        target.write_bytes(b'generated'); injected.append(True)
                    return result
                with patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, books), '_move', side_effect=after_move), \
                     patch_family((ghislaine_book_workspace_cleanup, ghislaine_book_transaction_recovery, books), '_save_journal', side_effect=after_journal):
                    with books.ensure_book_state(root), self.assertRaises((OSError, ValueError)):
                        books.apply_book_state_locked(root, {'script.json':b'generated'}, [])
                self.assertTrue(injected)
                self.assertEqual(b'generated', target.read_bytes())
                self.assertTrue((root / books.JOURNAL).exists())
                for _ in range(2):
                    with self.assertRaises(ValueError):
                        with books.ensure_book_state(root):
                            self.fail('Unowned target was admitted')
                    self.assertEqual(b'generated', target.read_bytes())
                if existed:
                    journal = json.loads((root / books.JOURNAL).read_text())
                    self.assertEqual(b'original', (root / journal['workspace'] / 'old-0').read_bytes())

    def test_changed_stage_after_journal_is_quarantined_with_its_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'script.json'
            target.write_bytes(b'original')
            save = ghislaine_book_journal._save_journal
            def change_after_journal(directory, data, **kwargs):
                result = save(directory, data, **kwargs)
                if kwargs.get('create'):
                    (root / data['workspace'] / 'new-0').write_bytes(b'foreign change')
                return result
            with patch_family((ghislaine_book_workspace_cleanup, ghislaine_book_transaction_recovery, books), '_save_journal', side_effect=change_after_journal):
                with books.ensure_book_state(root), self.assertRaises(ValueError):
                    books.apply_book_state_locked(root, {'script.json': b'generated'}, [])
            journal = json.loads((root / books.JOURNAL).read_text())
            self.assertEqual(b'original', target.read_bytes())
            self.assertEqual(b'foreign change', (root / journal['workspace'] / 'new-0').read_bytes())
            raw = (root / books.JOURNAL).read_bytes()
            # The target still holds the original, so recovery quarantines the
            # changed stage instead of staying stuck (#1660).
            with books.ensure_book_state(root):
                pass
            from tests.test_support import get_quarantined_path
            moved = get_quarantined_path(self, root, root / journal['workspace'] / 'new-0')
            self.assertEqual(b'foreign change', moved.read_bytes())
            self.assertEqual(raw, (moved.parent.parent / books.QUARANTINE_JOURNAL).read_bytes())
            self.assertEqual(b'original', target.read_bytes())

    def test_byte_recovery_preserves_same_content_foreign_target_after_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'script.json'
            target.write_bytes(b'original')
            move = ghislaine_book_exchange._move
            def interrupt_after_publication(source, destination, **kwargs):
                result = move(source, destination, **kwargs)
                if Path(source).name == 'new-0' and Path(destination).name == target.name:
                    raise OSError('fixture publication interruption')
                return result
            with books.ensure_book_state(root), \
                 patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, books), '_move', side_effect=interrupt_after_publication), \
                 patch.object(books, 'recover_book_state_locked', side_effect=SystemExit('fixture process exit')), \
                 self.assertRaises(SystemExit):
                    books.apply_book_state_locked(root, {'script.json': b'generated'}, [])
            journal = json.loads((root / books.JOURNAL).read_text())
            self.assertEqual(3, journal['version'])
            target.unlink()
            target.write_bytes(b'generated')
            foreign_identity = (target.stat().st_dev, target.stat().st_ino)
            with self.assertRaises(ValueError):
                with books.ensure_book_state(root):
                    self.fail('Same-content foreign target was admitted')
            self.assertEqual(foreign_identity, (target.stat().st_dev, target.stat().st_ino))
            self.assertEqual(b'generated', target.read_bytes())
            self.assertEqual(b'original',
                             (root / journal['workspace'] / 'old-0').read_bytes())
            self.assertTrue((root / books.JOURNAL).exists())

    def test_byte_recovery_preserves_same_content_foreign_original_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'script.json'
            target.write_bytes(b'original')
            move = ghislaine_book_exchange._move
            def interrupt_after_backup(source, destination, **kwargs):
                result = move(source, destination, **kwargs)
                if Path(destination).name == 'old-0':
                    raise OSError('fixture backup interruption')
                return result
            with books.ensure_book_state(root), \
                 patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, books), '_move', side_effect=interrupt_after_backup), \
                 patch.object(books, 'recover_book_state_locked', side_effect=SystemExit('fixture process exit')), \
                 self.assertRaises(SystemExit):
                books.apply_book_state_locked(root, {'script.json': b'generated'}, [])
            journal = json.loads((root / books.JOURNAL).read_text())
            backup = root / journal['workspace'] / 'old-0'
            previous = backup.stat()
            backup.unlink()
            backup.write_bytes(b'original')
            os.utime(backup, ns=(previous.st_atime_ns, previous.st_mtime_ns))
            with self.assertRaises(ValueError):
                with books.ensure_book_state(root):
                    self.fail('Same-content foreign backup was admitted')
            self.assertEqual(b'original', backup.read_bytes())
            self.assertFalse(target.exists())
            self.assertTrue((root / books.JOURNAL).exists())

    def test_recovery_preserves_recreated_directory_backup(self):
        v4 = self._book_protocol == 'v4'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'old-directory'
            target.mkdir()
            if v4:
                # v4 has no separate backup move: the removal's exchange with
                # its workspace placeholder is the backup, so crash right after
                # it. The original directory then sits in the removal's slot.
                interrupted=[]
                def interrupt_after_exchange(published):
                    interrupted.append(published)
                    raise SystemExit('fixture process exit')
                with books.ensure_book_state(root), \
                     intercept_book_publications(books, after=interrupt_after_exchange), \
                     patch.object(books, 'recover_book_state_locked',
                                  side_effect=SystemExit('fixture process exit')), \
                     self.assertRaisesRegex(SystemExit, 'fixture process exit'):
                    books.apply_book_state_locked(root, {}, ['old-directory'])
                self.assertEqual([target], interrupted)
            else:
                move = ghislaine_book_exchange._move
                def interrupt_after_backup(source, destination, **kwargs):
                    result = move(source, destination, **kwargs)
                    if Path(destination).name == 'old-0':
                        raise OSError('fixture backup interruption')
                    return result
                with books.ensure_book_state(root), \
                     patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, books), '_move', side_effect=interrupt_after_backup), \
                     patch.object(books, 'recover_book_state_locked',
                                  side_effect=SystemExit('fixture process exit')), \
                     self.assertRaises(SystemExit):
                    books.apply_book_state_locked(root, {}, ['old-directory'])
            journal = json.loads((root / books.JOURNAL).read_text())
            backup = get_book_original_slot(root)
            self.assertEqual(root / journal['workspace'] / backup.name, backup)
            previous = backup.stat()
            shutil.rmtree(backup)
            backup.mkdir()
            os.utime(backup, ns=(previous.st_atime_ns, previous.st_mtime_ns))
            with self.assertRaises(ValueError):
                with books.ensure_book_state(root):
                    self.fail('Foreign directory backup was admitted')
            self.assertTrue(backup.is_dir())
            self.assertFalse(target.exists())
            self.assertTrue((root / books.JOURNAL).exists())

    def interrupt_with_generation(self, root, generation, interrupted_name):
        """Leave a publishing journal whose rows carry a fixed generation."""
        (root / 'script.json').write_bytes(b'original')
        move = ghislaine_book_exchange._move
        def interrupt(source, destination, **kwargs):
            result = move(source, destination, **kwargs)
            if Path(destination).name == interrupted_name:
                raise OSError('fixture interruption')
            return result
        with books.ensure_book_state(root), \
             patch_family((ghislaine_book_path_identity, ghislaine_book_exchange, books), 'get_book_file_generation', return_value=generation), \
             patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, books), '_move', side_effect=interrupt), \
             patch.object(books, 'recover_book_state_locked', side_effect=SystemExit('fixture process exit')), \
             self.assertRaises(SystemExit):
            books.apply_book_state_locked(root, {'script.json': b'generated'}, [])
        return json.loads((root / books.JOURNAL).read_text())

    def test_changed_generation_refuses_backup_and_replacement_recovery(self):
        # Only the file under test reports a changed generation, so each
        # refusal comes from that role's own check.
        for interrupted_name, key, checked_name in (
                ('old-0', 'old_file_generation', 'old-0'),
                ('script.json', 'new_file_generation', 'script.json')):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                journal = self.interrupt_with_generation(root, 7, interrupted_name)
                self.assertEqual(7, journal['entries'][0][key])
                for observed in (8, None):
                    def generation(name, dir_fd=None, observed=observed):
                        return observed if Path(name).name == checked_name else 7
                    with patch_family((ghislaine_book_path_identity, ghislaine_book_exchange, books), 'get_book_file_generation', side_effect=generation), \
                         self.assertRaises(ValueError):
                        with books.ensure_book_state(root):
                            self.fail('Changed generation was admitted')
                    self.assertEqual(journal, json.loads((root / books.JOURNAL).read_text()))
                # The unchanged generation is the control: recovery restores the original.
                with patch_family((ghislaine_book_path_identity, ghislaine_book_exchange, books), 'get_book_file_generation', return_value=7):
                    with books.ensure_book_state(root):
                        pass
                self.assertEqual(b'original', (root / 'script.json').read_bytes())
                self.assertFalse((root / books.JOURNAL).exists())

    def test_changed_generation_after_original_move_preserves_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'script.json').write_bytes(b'original')
            # The original reports 7 when captured and 8 once it sits at old-0.
            def generation(name, dir_fd=None):
                return 8 if Path(name).name == 'old-0' else 7
            with books.ensure_book_state(root), \
                 patch_family((ghislaine_book_path_identity, ghislaine_book_exchange, books), 'get_book_file_generation', side_effect=generation), \
                 self.assertRaises(ValueError):
                books.apply_book_state_locked(root, {'script.json': b'generated'}, [])
            journal = json.loads((root / books.JOURNAL).read_text())
            self.assertEqual(7, journal['entries'][0]['old_file_generation'])
            self.assertEqual(b'original', (root / journal['workspace'] / 'old-0').read_bytes())
            self.assertFalse((root / 'script.json').exists())

    def test_journal_without_generation_keeps_stat_identity_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            journal = self.interrupt_with_generation(root, None, 'old-0')
            self.assertNotIn('old_file_generation', journal['entries'][0])
            self.assertNotIn('new_file_generation', journal['entries'][0])
            with patch_family((ghislaine_book_path_identity, ghislaine_book_exchange, books), 'get_book_file_generation', return_value=9):
                with books.ensure_book_state(root):
                    pass
            self.assertEqual(b'original', (root / 'script.json').read_bytes())
            self.assertFalse((root / books.JOURNAL).exists())

    def test_invalid_journal_generation_is_refused_without_mutation(self):
        for key, value in (('old_file_generation', -1), ('old_file_generation', '7'),
                           ('old_file_generation', True), ('new_file_generation', 2**32)):
            with self.subTest(key=key, value=value), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                journal = self.interrupt_with_generation(root, 7, 'old-0')
                journal['entries'][0][key] = value
                raw = json.dumps(journal)
                (root / books.JOURNAL).write_text(raw)
                # Report the stored values, so only schema validation can refuse.
                reported = value if key == 'old_file_generation' else 7
                with patch_family((ghislaine_book_path_identity, ghislaine_book_exchange, books), 'get_book_file_generation', return_value=reported), \
                     self.assertRaises(ValueError):
                    with books.ensure_book_state(root):
                        self.fail('Invalid generation was admitted')
                self.assertEqual(raw, (root / books.JOURNAL).read_text())

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux inode generation qualification')
    def test_linux_generation_distinguishes_a_reused_inode_number(self):
        import fcntl

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'probe'
            path.write_bytes(b'same')
            first = books.get_book_file_generation(path)
            self.assertEqual(first, books.get_book_file_generation(path))
            inode = path.stat().st_ino
            path.unlink()
            path.write_bytes(b'same')
            second = books.get_book_file_generation(path)
            self.assertEqual(first is None, second is None)
            if first is not None and path.stat().st_ino == inode:
                self.assertNotEqual(first, second)

            # Hold the file and inode fixed. Only the kernel's generation changes.
            inode = path.stat().st_ino
            generation = 7

            def read_generation(fd, request, buffer):
                self.assertEqual(inode, os.fstat(fd).st_ino)
                self.assertEqual(ghislaine_book_path_identity._FS_IOC_GETVERSION, request)
                buffer[:4] = generation.to_bytes(4, sys.byteorder)
                return 0

            with patch.object(fcntl, 'ioctl', read_generation):
                row = {'old_file_generation': books.get_book_file_generation(path)}
                self.assertEqual(7, row['old_file_generation'])
                current = ghislaine_book_path_identity._is_book_file_generation_current
                self.assertTrue(current(row, 'old_file_generation', path))
                generation = 0x80000007
                self.assertEqual(generation, books.get_book_file_generation(path))
                self.assertFalse(current(row, 'old_file_generation', path))
            with patch.object(fcntl, 'ioctl', side_effect=OSError(errno.ENOTTY, 'unsupported')):
                self.assertIsNone(books.get_book_file_generation(path))
                self.assertFalse(current(row, 'old_file_generation', path))

    def test_oversized_or_duplicate_journal_is_refused_without_mutation(self):
        for raw in (b' ' * 65, b'{"version":1,"version":2}'):
            with self.subTest(size=len(raw)), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                journal = root / books.JOURNAL
                target = root / 'user-file'
                journal.write_bytes(raw)
                target.write_bytes(b'preserve')
                with patch_family((ghislaine_book_path_identity, ghislaine_book_journal), 'MAX_BOOK_JOURNAL_BYTES', 64):
                    with self.assertRaises(ValueError):
                        with books.ensure_book_state(root):
                            self.fail('Invalid journal was admitted')
                self.assertEqual(raw, journal.read_bytes())
                self.assertEqual(b'preserve', target.read_bytes())

    def test_journal_writer_refuses_oversize_before_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch_family((ghislaine_book_path_identity, ghislaine_book_journal), 'MAX_BOOK_JOURNAL_BYTES', 64):
                with self.assertRaisesRegex(ValueError, 'journal limit'):
                    ghislaine_book_journal._save_journal(root, {'content': 'x' * 100})
            self.assertFalse((root / books.JOURNAL).exists())

    @unittest.skipIf(os.name == 'nt', 'Windows symlink creation may require privileges')
    def test_dangling_journal_link_is_not_treated_as_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            journal = root / books.JOURNAL
            journal.symlink_to(root / 'missing')
            with self.assertRaises(ValueError):
                with books.ensure_book_state(root):
                    self.fail('Journal link was treated as absent')
            self.assertTrue(journal.is_symlink())

    def prepare(self, root):
        (root/'script.json').write_bytes(b'old script')
        (root/'voice.json').write_bytes(b'old voices')
        (root/'state.json').write_bytes(b'old identity')
        (root/'chapters').mkdir()
        (root/'chapters/audio.wav').write_bytes(b'old chapter audio')
        (root/'export.mp3').write_bytes(b'old export')
        (root/'checkpoint.json').write_bytes(b'old checkpoint')
        return {p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob('*') if p.is_file()}

    def snapshot(self, root):
        return {p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob('*') if p.is_file() and not p.name.endswith('.lock')}

    def switch(self, root):
        with books.ensure_book_state(str(root)):
            books.apply_book_state_locked(str(root), {'script.json':b'new script','voice.json':b'new voices','state.json':b'new identity','new.json':b'new only'}, ['chapters','export.mp3','checkpoint.json'])

    def test_success_publishes_complete_set_and_removes_prior_sidecars(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.prepare(root);self.switch(root)
            self.assertEqual({'script.json':b'new script','voice.json':b'new voices','state.json':b'new identity','new.json':b'new only'},self.snapshot(root))

    def test_move_failure_restores_exact_previous_book_exports_and_checkpoint(self):
        # Fail every mutation the publication makes, in turn, and require the
        # exact previous book back. v3 moves an existing row aside and then
        # publishes it (2 moves per replacement) and creates a file with one:
        # 10 move points. v4 publishes each row with one exchange, plus a
        # target-placeholder publish (anchored rename) for the creation and one
        # delete per removal: 7 + 1 + 3 = 11 points (#1660 step 4). The count is
        # pinned so a changed protocol fails here instead of silently testing
        # less.
        from contextlib import ExitStack
        v4 = self._book_protocol == 'v4'
        seams = (('_exchange', '_create_book_placeholder_at',
                  '_delete_book_placeholder_at') if v4 else ('_move',))
        points = 11 if v4 else 10

        def run(root, failure_at):
            counter = {'count': 0}
            def wrap(original):
                def call(*args, **kwargs):
                    counter['count'] += 1
                    if counter['count'] == failure_at:
                        raise OSError('fixture publication disk full')
                    return original(*args, **kwargs)
                return call
            with ExitStack() as stack:
                for name in seams:
                    family = (ghislaine_book_exchange, ghislaine_book_transaction_recovery, books)
                    stack.enter_context(patch_family(
                        family, name, side_effect=wrap(getattr(books, name))))
                if failure_at is None:
                    self.switch(root)
                else:
                    with self.assertRaisesRegex(OSError, 'publication disk full'):
                        self.switch(root)
            return counter['count']

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.prepare(root)
            self.assertEqual(points, run(root, None))
        for failure_at in range(1, points + 1):
            with self.subTest(publication=failure_at), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                originals = self.prepare(root)
                run(root, failure_at)
                self.assertEqual(originals, self.snapshot(root))

    def test_process_death_recovers_idempotently_in_fresh_process(self):
        worker = '''
import os,sys
from pathlib import Path
import ghislaine_book_exchange
import ghislaine_book_journal
import book_state_transaction as books
import ghislaine_book_transaction_recovery
import ghislaine_book_workspace_cleanup
import source_upload_publication as publication
root=Path(sys.argv[1]);boundary=sys.argv[2];point=int(sys.argv[3]);protocol=sys.argv[4];count=0
if protocol=='v3':
 publication.probe_exchange_support=lambda _fd:False
def make(native):
 def exit_after(*args,**kwargs):
  global count
  result=native(*args,**kwargs);count+=1
  if count==point:os._exit(77)
  return result
 return exit_after
def run():
 with books.ensure_book_state(str(root)):
  books.apply_book_state_locked(str(root),{'script.json':b'new script','voice.json':b'new voices','state.json':b'new identity','new.json':b'new only'},['chapters','export.mp3','checkpoint.json'])
if boundary=='journal':
 stop=make(ghislaine_book_journal._save_journal)
 ghislaine_book_workspace_cleanup._save_journal=ghislaine_book_transaction_recovery._save_journal=books._save_journal=stop;run()
else:
 # v4 publishes each row with one exchange and a removal through a
 # target-placeholder create/delete; v3 publishes it with moves.
 seams=['_exchange','_create_book_placeholder_at','_delete_book_placeholder_at'] if protocol=='v4' else ['_move']
 for name in seams:
  wrapped=make(getattr(books,name))
  setattr(books,name,wrapped)
  if hasattr(ghislaine_book_exchange,name):setattr(ghislaine_book_exchange,name,wrapped)
  if hasattr(ghislaine_book_transaction_recovery,name):setattr(ghislaine_book_transaction_recovery,name,wrapped)
 run()
'''
        recovery="import sys;from book_state_transaction import ensure_book_state;\nwith ensure_book_state(sys.argv[1]):pass"
        v4 = self._book_protocol == 'v4'
        cases = ([('move', n) for n in range(1, 12)] if v4
                 else [('move', n) for n in range(1, 11)]) + [('journal', 1), ('journal', 2)]
        for boundary,point in cases:
            with self.subTest(boundary=boundary,point=point),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);originals=self.prepare(root)
                result=subprocess.run([sys.executable,'-c',worker,tmp,boundary,str(point),self._book_protocol],capture_output=True,text=True,timeout=15)
                self.assertEqual(77,result.returncode,result.stderr)
                for repeat in range(2):
                    result=subprocess.run([sys.executable,'-c',recovery,tmp],capture_output=True,text=True,timeout=15)
                    self.assertEqual(0,result.returncode,result.stderr)
                expected={'script.json':b'new script','voice.json':b'new voices','state.json':b'new identity','new.json':b'new only'} if boundary=='journal' and point==2 else originals
                self.assertEqual(expected,self.snapshot(root))

    def test_corrupt_original_fails_before_restoring_any_artifact(self):
        v4 = self._book_protocol == 'v4'
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.prepare(root)
            def stop(target):
                raise SystemExit('fixture stop')
            if v4:
                with intercept_book_publications(books,after=stop),patch.object(books,'recover_book_state_locked'):
                    with self.assertRaisesRegex(SystemExit,'fixture stop'):self.switch(root)
            else:
                move=ghislaine_book_exchange._move;counter=0
                def leave_pending(source,destination, **kwargs):
                    nonlocal counter
                    move(source,destination, **kwargs);counter+=1
                    if counter==3:raise SystemExit('fixture stop')
                with patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, books), '_move',side_effect=leave_pending),patch.object(books,'recover_book_state_locked'):
                    with self.assertRaises(SystemExit):self.switch(root)
            original=get_book_original_slot(root,0)
            original.write_bytes(b'corrupt snapshot')
            before=self.snapshot(root)
            # v4 classifies the slot as unowned (the target proves the
            # replacement, its original is gone) and refuses a mixed finish;
            # v3 reaches the backup validator first. Both refuse before
            # restoring anything, which is the promise.
            expected=('cannot be completed consistently' if v4 else 'missing or changed')
            with self.assertRaisesRegex(ValueError,expected):
                with books.ensure_book_state(tmp):pass
            self.assertEqual(before,self.snapshot(root))

    def test_external_symlink_and_duplicate_targets_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp,tempfile.TemporaryDirectory() as outside:
            root=Path(tmp);other=Path(outside)/'protected';other.write_bytes(b'protected')
            cases = [({'../protected':b'bad'},[]),({'same':b'bad'},['same'])]
            try:
                (root/'link').symlink_to(other)
            except OSError as error:
                if os.name != 'nt' or getattr(error, 'winerror', None) != 1314:
                    raise
            else:
                cases.append(({'link':b'bad'},[]))
            for replacements,removals in cases:
                with self.subTest(replacements=replacements),self.assertRaises(ValueError):
                    with books.ensure_book_state(tmp):books.apply_book_state_locked(tmp,replacements,removals)
            self.assertEqual(b'protected',other.read_bytes())


    def test_changed_replacement_refuses_recovery_before_deleting_any_artifact(self):
        v4 = self._book_protocol == 'v4'
        worker = """
import os,sys
from pathlib import Path
import ghislaine_book_exchange
import book_state_transaction as books
import ghislaine_book_transaction_recovery
import source_upload_publication as publication
root=Path(sys.argv[1]);protocol=sys.argv[2];count=0
if protocol=='v3':
 publication.probe_exchange_support=lambda _fd:False
if protocol=='v4':
 native=ghislaine_book_exchange._exchange
 def stop_after(*args,**kwargs):
  global count
  native(*args,**kwargs);count+=1
  if count==2:os._exit(77)
 ghislaine_book_exchange._exchange=books._exchange=stop_after
else:
 native=ghislaine_book_exchange._move
 def stop_after(*args,**kwargs):
  global count
  native(*args,**kwargs);count+=1
  if count==10:os._exit(77)
 ghislaine_book_exchange._move=ghislaine_book_transaction_recovery._move=books._move=stop_after
with books.ensure_book_state(str(root)):
 books.apply_book_state_locked(str(root),{'script.json':b'new script','voice.json':b'new voices','state.json':b'new identity','new.json':b'new only'},['chapters','export.mp3','checkpoint.json'])
"""
        # Protect both a replacement with an old backup and a newly created file.
        for name in ('voice.json', 'new.json'):
            with self.subTest(edited=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.prepare(root)
                result = subprocess.run([sys.executable, '-c', worker, tmp, self._book_protocol],
                                        capture_output=True, text=True, timeout=15)
                self.assertEqual(77, result.returncode, result.stderr)
                journal = json.loads((root / books.JOURNAL).read_bytes())
                self.assertEqual('publishing', journal['phase'])
                # v3 crashed after its last publication move; v4 after row 1's
                # exchange. Both leave row 0's original in its proven slot and
                # the rows up to the crash published.
                self.assertEqual(b'old script', get_book_original_slot(root, 0).read_bytes())
                self.assertEqual(b'new script', (root / 'script.json').read_bytes())
                if v4:
                    self.assertEqual(b'new voices', (root / 'voice.json').read_bytes())
                    self.assertFalse((root / 'new.json').exists())
                else:
                    self.assertEqual(b'new voices' if name == 'voice.json' else b'new only',
                                     (root / name).read_bytes())
                (root / name).write_bytes(b'human edit after the crash')
                before = self.snapshot(root)
                for retry in range(2):
                    # v3's validator names the changed replacement; v4's
                    # classification refuses the same file as not ours before
                    # any target moves. Both are exact, non-weakened promises.
                    expected = ('A book file changed during the switch' if v4 else
                                'Active-book replacement changed; refusing destructive recovery')
                    with self.assertRaisesRegex(ValueError, expected):
                        with books.ensure_book_state(tmp):
                            self.fail('Recovery admitted a book with an edited replacement')
                    # Refusal must preserve all current files, every old backup,
                    # and the pending journal, not just the edited target.
                    self.assertEqual(before, self.snapshot(root))
                    self.assertEqual(b'human edit after the crash', (root / name).read_bytes())


class InputSelectionDateOrderTests(BookProtocolCases, unittest.TestCase):
    """A selection that keeps the published script must keep the date order too.

    #2297: ``apply_book_input_selection`` popped ``speech_date_order`` outside
    the branch that decides whether the source is a new book, so re-selecting
    the active upload kept the script, binding and chunks but reset the order.
    The pop now follows the same ``rebound_binding is not None`` branch as the
    pending flag, which is exactly the condition that keeps the script.
    """
    source_bytes = b'A synthetic source used only for regression fixtures.\n'
    script_bytes = b'[{"speaker":"N","text":"She wrote on 1/2/1900."}]'

    def published_book(self, root, *, date_order='dmy'):
        from script_selection_binding import capture_generation_selection, publish_generated_script
        root = Path(root)
        uploads = root / 'uploads'; uploads.mkdir()
        source = uploads / 'source.txt'; source.write_bytes(self.source_bytes)
        (root / 'annotated_script.json').write_bytes(self.script_bytes)
        (root / 'voice_config.json').write_bytes(b'{}')
        state = {'active_book_id': 'source', 'book_generation': 'generation-a',
                 'input_file_path': str(source)}
        (root / 'state.json').write_text(json.dumps(state))
        selected = capture_generation_selection(str(root), str(source))
        state.update(script_generation_run_id='f' * 32,
                     script_generation_base_sha256=hashlib.sha256(self.script_bytes).hexdigest())
        (root / 'state.json').write_text(json.dumps(state))
        publish_generated_script(str(root), selected['book_token'], str(source),
                                 selected['source_sha256'], self.script_bytes,
                                 expected_run_id='f' * 32)
        state = json.loads((root / 'state.json').read_text())
        state.pop('speech_date_order', None)
        if date_order is not None:
            state['speech_date_order'] = date_order
        (root / 'state.json').write_text(json.dumps(state))
        (root / 'chunks.json').write_text(json.dumps([{
            'id': 0, 'uid': 'line-0', 'text': 'She wrote on 1/2/1900.',
            'speaker': 'N', 'status': 'done', 'audio_path': 'line-0.wav'}], indent=2))
        return root, source

    def selection_state(self, root):
        return json.loads((Path(root) / 'state.json').read_text())

    def test_same_source_reselection_keeps_the_recorded_date_order(self):
        for order in ('dmy', 'mdy', None):
            with self.subTest(order=order), tempfile.TemporaryDirectory() as tmp:
                root, source = self.published_book(tmp, date_order=order)
                books.apply_book_input_selection(str(root), str(source), 'source')
                state = json.loads((root / 'state.json').read_text())
                self.assertEqual(order, state.get('speech_date_order'))
                self.assertNotIn('script_selection_pending', state)
                rows = json.loads((root / 'chunks.json').read_text())
                self.assertEqual([('line-0', 'done')],
                                 [(row['uid'], row['status']) for row in rows])

    def test_identical_bytes_under_another_path_keep_the_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, source = self.published_book(tmp)
            renamed = root / 'uploads' / 'renamed.txt'
            renamed.write_bytes(self.source_bytes)
            books.apply_book_input_selection(str(root), str(renamed), 'renamed')
            state = json.loads((root / 'state.json').read_text())
            self.assertEqual(('renamed', str(renamed), 'dmy'),
                             (state['active_book_id'], state['input_file_path'],
                              state['speech_date_order']))
            self.assertNotIn('script_selection_pending', state)

    def test_changed_bytes_start_a_new_book_and_reset_the_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, source = self.published_book(tmp)
            source.write_bytes(b'Different bytes under the same filename.\n')
            books.apply_book_input_selection(str(root), str(source), 'source')
            state = json.loads((root / 'state.json').read_text())
            self.assertNotIn('speech_date_order', state)
            self.assertTrue(state['script_selection_pending'])

    def test_same_bytes_without_a_usable_published_script_start_a_new_book(self):
        from script_selection_binding import BINDING_NAME
        for damaged in ('binding', 'script'):
            with self.subTest(damaged=damaged), tempfile.TemporaryDirectory() as tmp:
                root, source = self.published_book(tmp)
                if damaged == 'binding':
                    (root / BINDING_NAME).unlink()
                else:
                    (root / 'annotated_script.json').write_bytes(
                        b'[{"speaker":"N","text":"A different published script."}]')
                books.apply_book_input_selection(str(root), str(source), 'source')
                state = json.loads((root / 'state.json').read_text())
                self.assertNotIn('speech_date_order', state)
                self.assertTrue(state['script_selection_pending'])

    def test_selection_already_pending_resets_the_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, source = self.published_book(tmp)
            state = json.loads((root / 'state.json').read_text())
            state['script_selection_pending'] = True
            (root / 'state.json').write_text(json.dumps(state))
            books.apply_book_input_selection(str(root), str(source), 'source')
            state = json.loads((root / 'state.json').read_text())
            self.assertNotIn('speech_date_order', state)
            self.assertTrue(state['script_selection_pending'])

    def test_interrupted_selection_replays_the_same_state(self):
        # Kill the publisher inside the cleanup that runs only after the
        # committed journal is durable. Recovery from `committed` must finish
        # the selection forward, so this exercises a real replay (not the
        # rollback that a `publishing` kill performs).
        worker = '''
import os,sys
import book_state_transaction as books
import ghislaine_book_transaction_recovery
import source_upload_publication as publication
root,protocol=sys.argv[1],sys.argv[2]
if protocol=='v3':
 publication.probe_exchange_support=lambda _fd:False
books._finish_transaction=ghislaine_book_transaction_recovery._finish_transaction=lambda *args,**kwargs: os._exit(77)
books.apply_book_input_selection(root,root+'/uploads/source.txt','source')
'''
        with tempfile.TemporaryDirectory() as tmp, \
                tempfile.TemporaryDirectory() as live_tmp:
            root, _source = self.published_book(tmp)
            before = self.selection_state(root)
            result = subprocess.run(
                [sys.executable, '-c', worker, str(root), self._book_protocol],
                capture_output=True, text=True, timeout=15)
            self.assertEqual(77, result.returncode, result.stderr)
            self.assertTrue((root / books.JOURNAL).exists())
            # Only a committed journal replays forward. Asserting the phase
            # keeps this from silently degenerating into a rollback test again.
            journal = json.loads((root / books.JOURNAL).read_bytes())
            self.assertEqual('committed', journal['phase'])
            with books.ensure_book_state(str(root)):
                pass
            self.assertFalse((root / books.JOURNAL).exists())
            replayed = self.selection_state(root)
            # A committed selection replays to its new generation, not the
            # pre-selection one; the latter would prove recovery rolled back.
            self.assertNotEqual(before['book_generation'],
                                replayed['book_generation'])
            live_root, _live_source = self.published_book(live_tmp)
            books.apply_book_input_selection(
                str(live_root), str(live_root / 'uploads' / 'source.txt'), 'source')
            # Compare the WHOLE replayed state with the direct path, not just
            # the date-order keys. Only two fields may legitimately differ
            # between two separate runs: `book_generation` is a fresh uuid per
            # selection, and `input_file_path` embeds the run's data-dir path.
            direct = self.selection_state(live_root)
            allowed = {'book_generation', 'input_file_path'}
            self.assertEqual(set(direct), set(replayed),
                             'replay wrote a different set of state keys')
            self.assertEqual(allowed,
                             {key for key in replayed if replayed[key] != direct[key]},
                             'replay diverged beyond the per-run fields')
            # Pin the date order absolutely as well. If the shared selection
            # path regresses and pops the order, both sides lose it and the
            # replay-vs-direct comparison above would still hold, so the
            # absolute value is what catches a regression in the writer.
            self.assertEqual('dmy', replayed['speech_date_order'])
            self.assertNotIn('script_selection_pending', replayed)

    def test_interrupted_selection_in_publishing_rolls_back_unchanged(self):
        # Kill while the journal is still `publishing`, before the durable
        # commit. Recovery must roll the selection back: the published state
        # and its recorded date order are byte-for-byte unchanged.
        worker = '''
import os,sys
import ghislaine_book_exchange
import book_state_transaction as books
import ghislaine_book_transaction_recovery
import source_upload_publication as publication
root,protocol=sys.argv[1],sys.argv[2];count=0
if protocol=='v3':
 publication.probe_exchange_support=lambda _fd:False
seam=ghislaine_book_exchange._move if protocol=='v3' else ghislaine_book_exchange._exchange
limit=2 if protocol=='v3' else 1
def stop(*args,**kwargs):
 global count
 result=seam(*args,**kwargs);count+=1
 if count==limit:os._exit(77)
 return result
if protocol=='v3':
 ghislaine_book_exchange._move=ghislaine_book_transaction_recovery._move=books._move=stop
else:
 ghislaine_book_exchange._exchange=books._exchange=stop
books.apply_book_input_selection(root,root+'/uploads/source.txt','source')
'''
        with tempfile.TemporaryDirectory() as tmp:
            root, _source = self.published_book(tmp)
            before = (root / 'state.json').read_bytes()
            result = subprocess.run(
                [sys.executable, '-c', worker, str(root), self._book_protocol],
                capture_output=True, text=True, timeout=15)
            self.assertEqual(77, result.returncode, result.stderr)
            journal = json.loads((root / books.JOURNAL).read_bytes())
            self.assertEqual('publishing', journal['phase'])
            with books.ensure_book_state(str(root)):
                pass
            self.assertFalse((root / books.JOURNAL).exists())
            self.assertEqual(before, (root / 'state.json').read_bytes())
            state = self.selection_state(root)
            self.assertEqual('dmy', state['speech_date_order'])
            self.assertNotIn('script_selection_pending', state)


class SavedBookTransactionHttpTests(unittest.TestCase):
    def test_http_load_failure_preserves_prior_book_and_success_publishes_all(self):
        from contextlib import ExitStack
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import scripts_library as lib
        from project import CHAPTER_EXPORT_DIR
        for mode in ("success", "move_failure", "bad_voices"):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);saved=root/'scripts';saved.mkdir()
                (saved/'new.json').write_bytes(b'[{"speaker":"NEW","text":"new book"}]')
                (saved/'new.voice_config.json').write_bytes(b'[]' if mode=='bad_voices' else b'{"NEW":{"voice":"Aiden"}}')
                active=root/'annotated_script.json';active.write_bytes(b'[{"speaker":"OLD","text":"old book"}]')
                voice=root/'voice_config.json';voice.write_bytes(b'{"OLD":{"voice":"Ryan"}}')
                state=root/'state.json';state.write_bytes(b'{"active_book_id":"old","keep":17}')
                export=root/'audiobook.mp3';export.write_bytes(b'old export')
                chunks=root/'chunks.json';chunks.write_bytes(b'[{"id":1}]')
                chunk_journal=root/'chunks.json.status.jsonl';chunk_journal.write_bytes(b'old chunk status journal')
                from generation_checkpoint_shards import GenerationCheckpointShards
                from generate_script import get_generation_checkpoint_path
                generation=Path(get_generation_checkpoint_path(str(active)))
                generation_writer=GenerationCheckpointShards(generation, {'source_sha256':'old'})
                generation_writer.save_chunks([{'entries':[{'text':'accepted old source'}]}])
                generation_shard=generation_writer.directory/'00000000.json'
                chapters=root/CHAPTER_EXPORT_DIR;chapters.mkdir();(chapters/'part.mp3').write_bytes(b'chapter bytes')
                proposals=root/'translation_proposals';proposals.mkdir()
                proposal=proposals/('a'*32+'.json');proposal.write_bytes(b'{"kind":"translation_proposal"}')
                checkpoint=Path(str(active)+'.review_checkpoint.json');checkpoint.write_bytes(b'{"old":true}')
                originals={p:p.read_bytes() for p in (active,voice,state,export,chunks,chunk_journal,generation,generation_shard,chapters/'part.mp3',proposal,checkpoint)}
                app=FastAPI();app.include_router(lib.router)
                import core
                with ExitStack() as stack:
                    stack.enter_context(patch.object(core,'DATA_DIR',tmp))
                    for name,value in (("SCRIPT_PATH",str(active)),("VOICE_CONFIG_PATH",str(voice)),("DATA_DIR",tmp),("SCRIPTS_DIR",str(saved)),("CHUNKS_PATH",str(chunks)),("AUDIOBOOK_PATH",str(export)),("M4B_PATH",str(root/'audiobook.m4b')),("process_state",{})):
                        stack.enter_context(patch.object(lib,name,value))
                    stack.enter_context(patch.object(lib,'_get_saved_book_id',return_value='new-book'))
                    if mode=='move_failure':
                        # Fail the second row publication on whichever protocol
                        # publishes it (#1660): after one row changed, so the
                        # rollback has real work, on every host.
                        publications = {'count': 0}
                        def fail_publication(target):
                            publications['count'] += 1
                            if publications['count'] == 2:
                                raise OSError('fixture load disk full')
                        stack.enter_context(intercept_book_publications(
                            books, before=fail_publication))
                    client=stack.enter_context(TestClient(app,raise_server_exceptions=False))
                    response=client.post('/api/scripts/load',json={'name':'new'})
                if mode=='success':
                    self.assertEqual(200,response.status_code,response.text)
                    self.assertEqual((saved/'new.json').read_bytes(),active.read_bytes())
                    self.assertEqual((saved/'new.voice_config.json').read_bytes(),voice.read_bytes())
                    identity=json.loads(state.read_text());self.assertEqual('new-book',identity['active_book_id']);self.assertEqual(17,identity['keep']);self.assertEqual(32,len(identity['book_generation']))
                    for path in (export,chunks,chunk_journal,generation,generation_writer.directory,chapters,proposals,checkpoint):self.assertFalse(path.exists())
                else:
                    self.assertEqual(500 if mode=='move_failure' else 400,response.status_code,response.text)
                    for path,expected in originals.items():self.assertEqual(expected,path.read_bytes())
                self.assertFalse((root/books.JOURNAL).exists())
                self.assertEqual([],list(root.glob('.book-switch-*')))


class SavedBookProposalRetentionTests(unittest.TestCase):
    def _load_fixture(self, tmp, *, state_bytes=b'{"active_book_id":"old-book"}',
                      active_script=True, fail_removal=False):
        from contextlib import ExitStack
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import scripts_library as lib
        root = Path(tmp); saved = root / 'scripts'; saved.mkdir()
        (saved / 'same.json').write_bytes(b'[{"speaker":"SAME","text":"same book"}]')
        (saved / 'same.voice_config.json').write_bytes(b'{"SAME":{"voice":"Aiden"}}')
        active = root / 'annotated_script.json'
        if active_script:
            active.write_bytes(b'[{"speaker":"OLD","text":"old book"}]')
        voice = root / 'voice_config.json'; voice.write_bytes(b'{"OLD":{"voice":"Ryan"}}')
        if state_bytes is not None:
            (root / 'state.json').write_bytes(state_bytes)
        proposals = root / 'translation_proposals'; proposals.mkdir()
        proposal = proposals / ('a' * 32 + '.json')
        proposal.write_bytes(b'{"kind":"translation_proposal"}')
        app = FastAPI(); app.include_router(lib.router)
        import core
        with ExitStack() as stack:
            stack.enter_context(patch.object(core, 'DATA_DIR', tmp))
            for name, value in (("SCRIPT_PATH", str(active)), ("VOICE_CONFIG_PATH", str(voice)),
                                ("DATA_DIR", tmp), ("SCRIPTS_DIR", str(saved)),
                                ("CHUNKS_PATH", str(root / 'chunks.json')),
                                ("AUDIOBOOK_PATH", str(root / 'audiobook.mp3')),
                                ("M4B_PATH", str(root / 'audiobook.m4b')), ("process_state", {})):
                stack.enter_context(patch.object(lib, name, value))
            stack.enter_context(patch.object(lib, '_get_saved_book_id', return_value='same-book'))
            if fail_removal:
                stack.enter_context(patch.object(lib.shutil, 'rmtree',
                                                 side_effect=OSError('fixture locked folder')))
            client = stack.enter_context(TestClient(app, raise_server_exceptions=False))
            response = client.post('/api/scripts/load', json={'name': 'same'})
        return response, proposal

    def test_corrupt_active_state_never_blocks_the_load(self):
        # A preview must not make the load path stricter than it was: before
        # #1731 a corrupt state.json was replaced by the loaded book.
        with tempfile.TemporaryDirectory() as tmp:
            response, proposal = self._load_fixture(
                tmp, state_bytes=b'{not valid json')
            self.assertEqual(200, response.status_code, response.text)
            self.assertFalse(proposal.exists())

    def test_no_prior_book_discards_unowned_proposals(self):
        with tempfile.TemporaryDirectory() as tmp:
            response, proposal = self._load_fixture(tmp, state_bytes=None)
            self.assertEqual(200, response.status_code, response.text)
            self.assertFalse(proposal.exists())

    def test_malformed_active_identity_never_blocks_the_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            response, proposal = self._load_fixture(
                tmp, state_bytes=json.dumps({"input_file_path": 17}).encode())
            self.assertEqual(200, response.status_code, response.text)
            self.assertFalse(proposal.exists())

    def test_missing_active_script_keeps_the_same_books_proposals(self):
        with tempfile.TemporaryDirectory() as tmp:
            response, proposal = self._load_fixture(
                tmp, state_bytes=json.dumps({"active_book_id": "same-book"}).encode(),
                active_script=False)
            self.assertEqual(200, response.status_code, response.text)
            self.assertTrue(proposal.exists())

    def test_failed_proposal_removal_does_not_fail_the_load(self):
        # Proposals are optional review artifacts: a folder that cannot be
        # removed is refused on read by book_id, never a load error.
        with tempfile.TemporaryDirectory() as tmp:
            response, proposal = self._load_fixture(
                tmp, state_bytes=b'{"active_book_id":"old-book"}', fail_removal=True)
            self.assertEqual(200, response.status_code, response.text)
            self.assertTrue(proposal.exists())

    def test_reloading_same_book_keeps_proposals_different_book_removes(self):
        from contextlib import ExitStack
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import scripts_library as lib
        for active_book, loaded_book, kept in (
                ("same-book", "same-book", True),
                ("old-book", "same-book", False)):
            with self.subTest(active_book=active_book), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); saved = root / 'scripts'; saved.mkdir()
                (saved / 'same.json').write_bytes(b'[{"speaker":"SAME","text":"same book"}]')
                (saved / 'same.voice_config.json').write_bytes(b'{"SAME":{"voice":"Aiden"}}')
                active = root / 'annotated_script.json'
                active.write_bytes(b'[{"speaker":"OLD","text":"old book"}]')
                voice = root / 'voice_config.json'; voice.write_bytes(b'{"OLD":{"voice":"Ryan"}}')
                state = root / 'state.json'
                state.write_bytes(json.dumps(
                    {"active_book_id": active_book, "keep": 17}).encode())
                proposals = root / 'translation_proposals'; proposals.mkdir()
                proposal = proposals / ('a' * 32 + '.json')
                proposal.write_bytes(b'{"kind":"translation_proposal"}')
                app = FastAPI(); app.include_router(lib.router)
                import core
                with ExitStack() as stack:
                    stack.enter_context(patch.object(core, 'DATA_DIR', tmp))
                    for name, value in (("SCRIPT_PATH", str(active)), ("VOICE_CONFIG_PATH", str(voice)),
                                        ("DATA_DIR", tmp), ("SCRIPTS_DIR", str(saved)),
                                        ("CHUNKS_PATH", str(root / 'chunks.json')),
                                        ("AUDIOBOOK_PATH", str(root / 'audiobook.mp3')),
                                        ("M4B_PATH", str(root / 'audiobook.m4b')), ("process_state", {})):
                        stack.enter_context(patch.object(lib, name, value))
                    stack.enter_context(patch.object(lib, '_get_saved_book_id', return_value=loaded_book))
                    client = stack.enter_context(TestClient(app, raise_server_exceptions=False))
                    response = client.post('/api/scripts/load', json={'name': 'same'})
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual(kept, proposal.exists())
                self.assertFalse((root / books.JOURNAL).exists())


class BookPersonaBindingTests(BookProtocolCases, unittest.TestCase):
    def test_reselecting_same_source_returns_distinct_committed_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = books.apply_book_input_selection(tmp, 'same.txt', 'same')
            self.assertEqual(first, books.get_book_operation_token(tmp))
            second = books.apply_book_input_selection(tmp, 'same.txt', 'same')
            self.assertEqual(second, books.get_book_operation_token(tmp))
            self.assertNotEqual(first, second)

    def test_identity_only_snapshot_never_reads_an_unreadable_script(self):
        # The saved-book load and the proposal reads only need the book
        # identity. An unreadable Script must not turn a same-book load's
        # identity into "unknown" (which used to discard its proposals),
        # while a full snapshot still reports the I/O failure.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'state.json').write_bytes(b'{"active_book_id":"same-book"}')
            (root / 'annotated_script.json').write_bytes(b'[]')
            real_open = books.os.open
            def deny_script(path, *args, **kwargs):
                if Path(path).name == 'annotated_script.json':
                    raise PermissionError('fixture unreadable script')
                return real_open(path, *args, **kwargs)
            with patch.object(books.os, 'open', deny_script):
                with self.assertRaises(PermissionError):
                    books.get_book_snapshot(tmp)
                snapshot = books.get_book_snapshot(
                    tmp, include_voices=False, include_script=False)
        self.assertEqual('same-book', snapshot['book_id'])
        self.assertIsNone(snapshot['script_sha256'])

    def test_actual_persona_main_rejects_changed_book_and_keeps_original_artifact_identity(self):
        from contextlib import ExitStack
        import array
        import wave
        from types import SimpleNamespace
        import generate_personas as personas
        for advanced in (False, True):
            with self.subTest(advanced=advanced),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                (root/'annotated_script.json').write_bytes(b'[{"speaker":"ALICE","text":"Original book source."}]')
                (root/'voice_config.json').write_bytes(b'{"ALICE":{"description":"initial","keep":17}}')
                (root/'state.json').write_bytes(b'{"active_book_id":"original book","book_generation":"original"}')
                source=root/'rendered.wav'
                with wave.open(str(source),'wb') as audio:
                    audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(24000);audio.writeframes(array.array('h',[1000]*600).tobytes())
                next_voices=b'{"ALICE":{"description":"different book human voice","keep":17}}'
                def render(**kwargs):
                    with books.ensure_book_state(tmp):
                        books.apply_book_state_locked(tmp,{'annotated_script.json':b'[{"speaker":"ALICE","text":"Different book source."}]','voice_config.json':next_voices,'state.json':b'{"active_book_id":"different book","book_generation":"different"}'},[])
                    return str(source),None
                with ExitStack() as stack:
                    for name,value in (("get_runtime_data_dir",tmp),("load_app_config",{}),("get_active_llm_config",{"model_name":"fixture","base_url":"http://unused.invalid"}),("ensure_ideal_settings",(False,{"context_length":4096},"fixture")),("make_run_client",object()),("llm_timeout_seconds",30),("TTSEngine",SimpleNamespace(generate_voice_design=render))):
                        stack.enter_context(patch.object(personas,name,return_value=value))
                    import elinalise_advanced_personas
                    import elinalise_persona_llm
                    from tests.refactor_patch_helpers import patch_family
                    stack.enter_context(patch_family((elinalise_persona_llm,elinalise_advanced_personas),"call_llm_for_object",return_value={"description":"Warm natural voice.","ref_text":"Original book source."}))
                    stack.enter_context(patch.object(time,'sleep'))
                    stack.enter_context(patch.object(sys,'argv',['generate_personas.py']+(['--advanced'] if advanced else [])))
                    with self.assertRaisesRegex(ValueError,'Active book changed'):personas.main()
                self.assertEqual(next_voices,(root/'voice_config.json').read_bytes())
                metas=list((root/'designed_voices/persona').rglob('meta.json'));self.assertEqual(1,len(metas))
                self.assertEqual('original book',json.loads(metas[0].read_text())['book_id'])
                if advanced:
                    basename=Path(elinalise_advanced_personas._character_ref_path('', 'ALICE')).name
                    refs=list((root/'persona_refs').rglob(basename));self.assertEqual(1,len(refs));self.assertEqual(['Original book source.'],json.loads(refs[0].read_text())['sample_lines'])

    def test_same_book_reload_nonce_rejects_and_newer_human_fields_are_preserved(self):
        import copy
        import generate_personas as personas
        from utils import atomic_json_write,file_lock
        for change in ('reload','human_edit'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);(root/'annotated_script.json').write_bytes(b'[]');(root/'state.json').write_bytes(b'{"active_book_id":"same","book_generation":"one"}')
                path=root/'voice_config.json';initial={'ALICE':{'description':'old','keep':17,'seed':3}};atomic_json_write(initial,str(path))
                with books.ensure_book_state(tmp):snapshot=books.get_book_snapshot(tmp)
                generated=copy.deepcopy(initial);generated['ALICE'].update(description='generated',persona_status='generated')
                if change=='reload':
                    with books.ensure_book_state(tmp):books.apply_book_state_locked(tmp,{'state.json':b'{"active_book_id":"same","book_generation":"two"}'},[])
                    before=path.read_bytes()
                    with self.assertRaisesRegex(ValueError,'Active book changed'):personas.save_generated_voice_config(str(path),generated,initial,['ALICE'],{},book_snapshot=snapshot)
                    self.assertEqual(before,path.read_bytes())
                else:
                    with file_lock(str(path)):atomic_json_write({'ALICE':{'description':'human latest','keep':17,'seed':0}},str(path))
                    result=personas.save_generated_voice_config(str(path),generated,initial,['ALICE'],{},book_snapshot=snapshot)
                    self.assertEqual('human latest',result['ALICE']['description']);self.assertEqual(0,result['ALICE']['seed']);self.assertEqual('generated',result['ALICE']['persona_status'])

    def test_application_startup_recovers_before_chunk_reset(self):
        import asyncio
        import app as app_module
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'script.json').write_bytes(b'old script');(root/'state.json').write_bytes(b'old identity')
            move=ghislaine_book_exchange._move
            def die(source,destination, **kwargs):
                move(source,destination, **kwargs)
                if destination.name=='script.json':raise SystemExit('fixture interruption')
            if self._book_protocol == 'v4':
                def after(published_target):
                    if published_target.name == 'script.json':
                        raise SystemExit('fixture interruption')
                context = intercept_book_publications(books, after=after)
            else:
                context = patch_family((ghislaine_book_exchange, ghislaine_book_transaction_recovery, books), '_move',side_effect=die)
            with books.ensure_book_state(tmp),context,patch.object(books,'recover_book_state_locked'):
                with self.assertRaisesRegex(SystemExit,'fixture interruption'):books.apply_book_state_locked(tmp,{'script.json':b'new script','state.json':b'new identity'},[])
            self.assertEqual(b'new script',(root/'script.json').read_bytes())
            def reset():
                self.assertEqual(b'old script',(root/'script.json').read_bytes());self.assertEqual(b'old identity',(root/'state.json').read_bytes());self.assertFalse((root/books.JOURNAL).exists())
            async def start():
                async with app_module.lifespan(app_module.app):pass
            with patch.object(app_module,'DATA_DIR',tmp),patch.object(app_module,'reset_stuck_chunks',side_effect=reset) as check,patch.object(app_module,'mark_interrupted_runs',return_value=0),patch.object(app_module.evaluation_reviews,'prune_sessions',return_value=0):asyncio.run(start())
            check.assert_called_once()


class BookReaderAdmissionTests(unittest.TestCase):
    def test_http_voice_snapshot_waits_for_complete_switch(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from contextlib import ExitStack
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import scripts_library as lib, voices
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);saved=root/'scripts';saved.mkdir()
            active=root/'annotated_script.json';active.write_bytes(b'[{"speaker":"OLD","text":"old"}]')
            voice=root/'voice_config.json';voice.write_bytes(b'{"OLD":{"type":"custom","voice":"Ryan"}}')
            (saved/'new.json').write_bytes(b'[{"speaker":"NEW","text":"new"}]')
            (saved/'new.voice_config.json').write_bytes(b'{"NEW":{"type":"custom","voice":"Aiden"}}')
            app=FastAPI();app.include_router(lib.router);app.include_router(voices.router)
            paused=threading.Event();release=threading.Event();reader_entered=threading.Event()
            read=voices._ensure_voice_listing
            def pause_mid_switch(published):
                if published==active:
                    paused.set()
                    if not release.wait(5):raise TimeoutError('fixture did not release switch')
            def guarded_read():
                reader_entered.set()
                return read()
            import core
            with ExitStack() as stack:
                stack.enter_context(patch.object(core,'DATA_DIR',tmp))
                from tests.refactor_patch_helpers import patch_family
                from tests.voice_route_family import VOICE_ROUTE_MODULES
                for name,value in {'SCRIPT_PATH':str(active),'VOICE_CONFIG_PATH':str(voice),'DATA_DIR':tmp,'SCRIPTS_DIR':str(saved),'CHUNKS_PATH':str(root/'chunks.json'),'AUDIOBOOK_PATH':str(root/'audiobook.mp3'),'M4B_PATH':str(root/'audiobook.m4b'),'process_state':{}}.items():
                    stack.enter_context(patch.object(lib,name,value))
                for name,value in {'SCRIPT_PATH':str(active),'VOICE_CONFIG_PATH':str(voice)}.items():
                    stack.enter_context(patch_family(VOICE_ROUTE_MODULES,name,value))
                stack.enter_context(patch.object(lib,'_get_saved_book_id',return_value='new'))
                stack.enter_context(intercept_book_publications(books, after=pause_mid_switch))
                stack.enter_context(patch.object(voices,'_ensure_voice_listing',side_effect=guarded_read))
                first=stack.enter_context(TestClient(app));second=stack.enter_context(TestClient(app))
                with ThreadPoolExecutor(max_workers=2) as pool:
                    load=pool.submit(first.post,'/api/scripts/load',json={'name':'new'})
                    try:
                        self.assertTrue(paused.wait(5))
                        response=pool.submit(second.get,'/api/voices')
                        self.assertTrue(reader_entered.wait(5))
                        self.assertFalse(response.done())
                    finally:release.set()
                    self.assertEqual(200,load.result(timeout=10).status_code)
                    listing=response.result(timeout=10)
                    self.assertEqual(200,listing.status_code)
                    self.assertEqual([{'name':'NEW','config':{'type':'custom','voice':'Aiden'},'line_count':1,'persona_pending':True}],listing.json())
