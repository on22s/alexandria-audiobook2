"""A Windows junction counts as a link before the app deletes or writes (#3807).

`os.path.islink()` and `Path.is_symlink()` call a junction a real folder. These
tests put one at each folder that the app checks. On Windows it is a real one.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import adapter_checkpoint_transaction as checkpoint
import adapter_naming_transaction as naming
import alexandria_run_manifest as run_manifest
import alexandria_zip_publication as zip_publication
import batch_adapter_registration as registration
import core
import link_check
import generation_checkpoint_shards as shards
import promote_adapters
import tight_selection
from routers import dataset_builder, lora, scripts_library
import pursena_lora_catalog
import pursena_lora_promotion
import pursena_lora_serving
from tests.refactor_patch_helpers import patch_family
from tests.junction_support import JunctionMaker, ReparseInfo, get_files
from tests.test_adapter_checkpoint_transaction import _write as write_voice_version
from tests.test_support import write_test_adapter
from tests.test_evaluation_directory_containment import evaluation
from tests.test_lora_candidate_promotion import _write_real_checkpoint
from tests.test_training_extraction_symlinks import training

USER_FILES = {'notes.txt': b'my notes', 'takes/one.wav': b'my take'}


class JunctionCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.make_junction = JunctionMaker(self)

    def make_folder(self, name, files=None):
        folder = self.root / name
        folder.mkdir(parents=True, exist_ok=True)
        for relative, data in (USER_FILES if files is None else files).items():
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return folder

    def get_refusal(self, errors, action, *args, **options):
        """Run the action and return the text of its refusal, or None if it did its work."""
        try:
            action(*args, **options)
        except errors as error:
            return str(getattr(error, 'detail', error))
        return None

    def assert_refused(self, expected, errors, action, *args, **options):
        self.assertIn(expected, self.get_refusal(errors, action, *args, **options) or 'No refusal.')


class LinkCheckTests(JunctionCase):
    def test_the_check_sees_a_junction_and_a_symlink_and_nothing_else(self):
        folder = self.make_folder('folder')
        junction = self.make_junction(self.root / 'junction', folder)
        rows = [(junction, True), (str(junction), True), (folder, False), (folder / 'notes.txt', False),
                (self.root / 'missing', False), ('bad\0name', False)]
        link = self.root / 'symlink'
        try:
            link.symlink_to(folder, target_is_directory=True)
        except OSError:
            self.assertEqual('win32', sys.platform)  # Windows without the right to make symlinks.
        else:
            rows.append((link, True))
            (self.root / 'dangling').symlink_to(self.root / 'missing')
            rows.append((self.root / 'dangling', True))
        self.assertTrue(hasattr(link_check, 'is_link_or_junction'), 'The shared check is missing.')
        for path, expected in rows:
            try:
                answer = link_check.is_link_or_junction(path)
            except ValueError as error:
                answer = error
            with self.subTest(path=path):
                self.assertIs(expected, answer)

    def test_a_onedrive_folder_is_still_a_real_folder(self):
        # OneDrive marks its folders with a reparse point too, but the tag names no other path.
        real_lstat = os.lstat
        for number, tag in enumerate((0x9000001A, 0x9000601A, 0)):
            work = self.make_folder(f'OneDrive/{number}', {'metadata.jsonl': b'{}'})

            def lstat(path, tag=tag, work=work, **options):
                info = real_lstat(path, **options)
                return ReparseInfo(info, tag) if Path(path) == work else info

            with self.subTest(tag=hex(tag)), patch.object(os, 'lstat', lstat):
                self.assertFalse(link_check.is_link_or_junction(work))
                self.assertIsNone(self.get_refusal(
                    run_manifest.RunStateError, run_manifest.ensure_run_manifest, work, {}, fresh=True))
                self.assertEqual({'.run_manifest.json'}, set(get_files(work)))


class PreparerTests(JunctionCase):
    def test_a_new_run_keeps_the_dataset_behind_its_work_folder(self):
        dataset = self.make_folder('finished', {'metadata.jsonl': b'{}', 'sample_0001.wav': b'speech'})
        work = self.make_junction(self.root / 'dataset_temp', dataset)
        for name in ('metadata.jsonl', 'sample_0001.wav'):
            before = get_files(dataset)
            with self.subTest(files=sorted(before)):
                refusal = self.get_refusal(run_manifest.RunStateError, run_manifest.ensure_run_manifest,
                                           work, {}, fresh=True)
                self.assertEqual(before, get_files(dataset))
                self.assertIn('is a junction to a folder with a dataset that this tool cannot identify', refusal)
            (dataset / name).unlink()

    def test_a_work_folder_on_another_drive_works_from_start_to_end(self):
        # The folder name is fixed, so a junction is the only way to move this large folder.
        drive = self.make_folder('other_drive')
        work = self.make_junction(self.root / 'dataset_temp', drive)
        refused = (run_manifest.RunStateError, OSError)
        for book in ({'content': 1}, {'content': 2}):
            with self.subTest(book=book):
                self.assertIsNone(self.get_refusal(refused, run_manifest.ensure_run_manifest, work, book, fresh=True))
                (work / 'sample_0001.wav').write_bytes(b'speech')
                self.assertIsNone(self.get_refusal(refused, run_manifest.ensure_run_manifest, work, book, fresh=False))
                self.assertIn('sample_0001.wav', get_files(drive))
                # The next run can also start after a stop in the middle.
                self.assertIsNone(self.get_refusal(refused, run_manifest.ensure_run_manifest, work, book, fresh=True))
                self.assertIsNone(self.get_refusal(refused, run_manifest.cleanup_run_artifacts, work, book))
                self.assertEqual(USER_FILES, get_files(drive))
        for path in (drive / 'takes/one.wav', drive / 'notes.txt'):
            path.unlink()
        (drive / 'takes').rmdir()
        run_manifest.ensure_run_manifest(work, {}, fresh=True)
        self.assertIsNone(self.get_refusal(refused, run_manifest.cleanup_run_artifacts, work, {}))
        self.assertTrue(link_check.is_link_or_junction(work), 'The next book would use the first drive again.')

    def test_a_file_in_use_does_not_make_the_run_a_foreign_dataset(self):
        # Windows lists the manifest first. Without it, the next run would refuse its own old files.
        old, new = {'content': 1}, {'content': 2}
        real_iterdir, real_unlink = Path.iterdir, Path.unlink

        def unlink(path, *args, **options):
            if path.name == 'sample_0001.wav':
                raise PermissionError('in use')
            return real_unlink(path, *args, **options)

        actions = (lambda: run_manifest.ensure_run_manifest(work, new, fresh=True),
                   lambda: run_manifest.cleanup_run_artifacts(work, old))
        for number, action in enumerate(actions):
            with self.subTest(number=number):
                drive = self.make_folder(f'drive-{number}', {})
                work = self.make_junction(self.root / f'dataset_temp-{number}', drive)
                run_manifest.ensure_run_manifest(work, old, fresh=True)
                for name in ('asr_segments.json', 'sample_0001.wav', 'sample_0002.wav'):
                    (work / name).write_bytes(b'old')
                with patch.object(Path, 'iterdir', lambda path: iter(sorted(real_iterdir(path)))), \
                     patch.object(Path, 'unlink', unlink):
                    self.assertEqual('in use', self.get_refusal(PermissionError, action))
                self.assertEqual({'.run_manifest.json', 'sample_0001.wav', 'sample_0002.wav'}, set(get_files(drive)))
                self.assertIsNone(self.get_refusal(run_manifest.RunStateError, run_manifest.ensure_run_manifest,
                                                   work, new, fresh=True))
                self.assertEqual({'.run_manifest.json'}, set(get_files(drive)))

    def test_a_work_folder_on_a_missing_drive_says_so(self):
        drive = self.make_folder('drive', {})
        work = self.make_junction(self.root / 'dataset_temp', drive)
        drive.rmdir()
        for fresh in (True, False):
            with self.subTest(fresh=fresh):
                self.assert_refused('is a junction to a folder that this tool cannot open',
                                    (run_manifest.RunStateError, OSError),
                                    run_manifest.ensure_run_manifest, work, {}, fresh=fresh)
        self.assertTrue(os.path.lexists(work))

    def test_a_work_folder_without_a_link_still_goes_away_after_a_run(self):
        work = self.root / 'dataset_temp'
        run_manifest.ensure_run_manifest(work, {}, fresh=True)
        run_manifest.cleanup_run_artifacts(work, {})
        self.assertFalse(work.exists())

    def test_a_symlinked_work_folder_is_still_refused(self):
        work, folder = self.root / 'dataset_temp', self.make_folder('empty', {})
        try:
            work.symlink_to(folder, target_is_directory=True)
        except OSError:
            self.assertEqual('win32', sys.platform)  # Windows without the right to make symlinks.
            return
        self.assert_refused('Work directory must not be a symlink', run_manifest.RunStateError,
                            run_manifest.ensure_run_manifest, work, {}, fresh=True)

    def test_the_run_module_finds_the_check_without_the_app_folder(self):
        work = self.make_junction(self.root / 'dataset_temp', self.make_folder('finished', {'metadata.jsonl': b'{}'}))
        kept = [entry for entry in sys.path if os.path.abspath(entry or '.') != str(REPO / 'app')]
        with patch.object(sys, 'path', kept), patch.dict(sys.modules):
            del sys.modules['link_check']
            self.assert_refused('is a junction to a folder', (run_manifest.RunStateError, ImportError),
                                run_manifest.ensure_run_manifest, work, {}, fresh=True)

    def test_the_check_does_not_change_the_file_numbers_of_a_run(self):
        # On Windows, `windows_file_identity` replaces os.stat() when `direct_path_admission` loads.
        # In the middle of a merge, each unchanged ZIP file would then look like another file.
        probe = ("import sys, alexandria_run_manifest as run; run.is_link_or_junction('.'); "
                 "print('link_check' in sys.modules, 'windows_file_identity' in sys.modules)")
        result = subprocess.run([sys.executable, '-B', '-c', probe], cwd=REPO,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual('True False', result.stdout.strip(), result.stderr)

    def test_an_archive_recovery_refuses_its_folders(self):
        output, workspace = self.root / 'set.zip', self.root / '.set.zip.volumes-stage-a'
        document = {'workspace': workspace.name, 'phase': 'cleanup', 'originals': {}, 'replacements': {}}
        self.make_junction(workspace, self.make_folder('empty', {}))
        self.assert_refused('Invalid ZIP publication workspace', zip_publication.ZipPublicationError,
                            zip_publication._validate_evidence, output, document)
        os.unlink(workspace)
        for name in ('previous', 'next'):
            with self.subTest(name=name):
                workspace.mkdir(exist_ok=True)
                link = self.make_junction(workspace / name, self.make_folder('empty', {}))
                self.assert_refused('Invalid ZIP publication evidence directory', zip_publication.ZipPublicationError,
                                    zip_publication._validate_evidence, output, document)
                os.unlink(link)


class VoiceFolderCase(JunctionCase):
    """Two voices below lora_models."""

    def setUp(self):
        super().setUp()
        self.models = self.make_folder('models', {})
        self.manifest = self.models / 'manifest.json'
        self.save_rows([{'id': 'alice'}, {'id': 'bob'}])
        for voice in ('alice', 'bob'):
            write_test_adapter(self.models / voice)

    def save_rows(self, rows):
        self.manifest.write_text(json.dumps(rows), encoding='utf-8')

    def replace_with_junction(self, relative, target):
        """Move the folder away, then link its name to `target`."""
        path = self.models / relative
        if path.exists():
            path.rename(self.root / ('moved-' + relative.replace('/', '-')))
        path.parent.mkdir(parents=True, exist_ok=True)
        return self.make_junction(path, target)


class VoiceFolderTests(VoiceFolderCase):
    def test_deleting_the_old_version_of_one_voice_keeps_that_of_another(self):
        backup = self.models / 'alice/promotion_backups/backup-1'
        write_test_adapter(backup)
        before = get_files(backup)

        def delete():
            naming.apply_rollback_backup_deletion_locked(
                str(self.models), str(self.manifest), [{'id': 'alice'}, {'id': 'bob'}], 'bob', 'backup-1')

        link = self.replace_with_junction('bob', self.models / 'alice')
        refusal = self.get_refusal(ValueError, delete)
        self.assertEqual(before, get_files(backup) if backup.exists() else 'The backup of the other voice is gone.')
        self.assertIn('unsafe rollback adapter path', refusal)
        os.unlink(link)
        # realpath() already refuses a link that leaves the voice. One inside it is left.
        write_test_adapter(self.models / 'bob/old/backup-1')
        link = self.replace_with_junction('bob/promotion_backups', self.models / 'bob/old')
        self.assert_refused('unsafe rollback backup parent', ValueError, delete)
        os.unlink(link)
        write_test_adapter(self.models / 'bob/promotion_backups/backup-2')
        self.replace_with_junction('bob/promotion_backups/backup-1', self.models / 'bob/promotion_backups/backup-2')
        self.assert_refused('unsafe rollback backup path', ValueError, delete)

    def test_a_rename_or_deletion_refuses_a_linked_voice(self):
        link = self.replace_with_junction('bob', self.models / 'alice')
        self.assert_refused('missing or unsafe', ValueError, naming._apply_adapter_changes_locked, str(self.models),
                            str(self.manifest), [{'id': 'alice'}], [{'old': 'bob', 'new': 'bob', 'delete': True}])
        self.assertTrue(os.path.lexists(link))
        digest = naming.get_adapter_bundle_sha256(self.models / 'alice')
        self.assert_refused('missing or unsafe', ValueError, naming._move_bundle, str(link),
                            str(self.models / 'moved'), digest)

    def save_naming_journal(self, phase):
        snapshots = {key: {'present': False, 'sha256': naming.hashlib.sha256(b'').hexdigest(), 'mode': None}
                     for key in ('manifest', 'backup')}
        (self.models / naming.NAMING_PUBLICATION_JOURNAL).write_text(json.dumps({
            'version': 1, 'phase': phase, 'workspace': '.naming-a', 'manifest_path': str(self.manifest),
            'pairs': [{'old': 'bob', 'new': 'carol',
                       'sha256': naming.get_adapter_bundle_sha256(self.models / 'bob')}], **snapshots}))

    def test_a_naming_recovery_refuses_its_folders(self):
        def recover():
            naming.recover_adapter_naming_locked(str(self.models), str(self.manifest))

        workspace = self.models / '.naming-a'
        self.save_naming_journal('committed')
        self.replace_with_junction('.naming-a', self.make_folder('models/user'))
        self.assert_refused('unsafe naming workspace', (ValueError, OSError), recover)
        os.unlink(workspace)

        self.save_naming_journal('collect')
        workspace.mkdir()
        for name in ('manifest.before', 'backup.before'):
            (workspace / name).write_bytes(b'')
        self.make_junction(workspace / 'adapters', self.make_folder('models/.naming-a/empty', {}))
        self.assert_refused('missing naming recovery bundles', (ValueError, OSError), recover)
        os.unlink(workspace / 'adapters')

        (workspace / 'adapters').mkdir()
        self.replace_with_junction('bob', self.models / 'alice')
        self.save_naming_journal('collect')  # With the hash that the link itself gives.
        self.assert_refused('naming original bundle is missing or corrupt', (ValueError, OSError), recover)
        self.assertEqual(USER_FILES, get_files(self.models / 'user'))

    def test_a_new_version_of_a_voice_refuses_its_folders(self):
        same, name = self.root / 'same', '.checkpoint-generation-' + 'a' * 32
        shutil.copytree(self.models / 'alice', same)
        same.chmod(0o777)  # The mode of a junction, so that only the link can be the reason of a refusal.
        digest = checkpoint.get_adapter_bundle_sha256(same)
        journal = json.dumps({'version': 1, 'adapter': 'bob', 'workspace': name, 'phase': 'publishing',
                              'existed': True, 'old_sha256': digest, 'new_sha256': digest})
        before = get_files(same)

        def recover(voice):
            with checkpoint.ensure_adapter_checkpoint(voice):
                return 'recovered'

        evidence = 'missing or changed; recovery evidence retained'
        for number, (relative, has_target, refusal) in enumerate((
                ('bob', True, 'Unsafe adapter checkpoint directory'), (name, True, 'Unsafe adapter recovery workspace'),
                (f'{name}/prepared', True, evidence), (f'{name}/previous', True, evidence), (f'{name}/rejected', True, evidence),
                (f'{name}/prepared', False, evidence), (f'{name}/previous', False, evidence), (f'{name}/rejected', False, evidence))):
            with self.subTest(folder=relative, has_target=has_target):
                models = self.make_folder(f'case-{number}', {})
                link = models / relative
                if relative != 'bob':
                    shutil.copytree(same, models / 'bob')
                    checkpoint.get_adapter_checkpoint_journal(models / 'bob').write_text(journal, encoding='utf-8')
                if link.parent != models:
                    link.parent.mkdir()
                self.make_junction(link, same if has_target else self.make_folder(f'gone-{number}', {}))
                if not has_target:
                    (self.root / f'gone-{number}').rmdir()
                self.assert_refused(refusal, (ValueError, OSError), recover, models / 'bob')
                self.assertTrue(os.path.lexists(link))
                self.assertEqual(before, get_files(same))

    def test_the_first_version_of_a_voice_does_not_replace_a_link(self):
        carol, gone = self.models / 'carol', self.make_folder('gone', {})

        def write(stage):
            write_voice_version(Path(stage), 1)
            self.make_junction(carol, gone)
            gone.rmdir()

        with checkpoint.ensure_adapter_checkpoint(carol) as adapter:
            self.assert_refused('Adapter target appeared during staging', (ValueError, OSError),
                                checkpoint.apply_adapter_checkpoint_locked, adapter, write)

    def test_a_batch_registration_refuses_its_folders(self):
        source = self.root / 'set.zip'
        source.write_bytes(b'archive')
        user = self.make_folder('user')
        link = self.make_junction(self.models / '.batch-registration', user)
        refusal = self.get_refusal(ValueError, registration.apply_batch_registration_intent, str(self.models),
                                   'set', 'set_1', str(source), {}, ownership=registration.BATCH_OWNERSHIP_PROTOCOL)
        self.assertEqual(USER_FILES, get_files(user))
        self.assertIn('evidence must not be a symlink or junction', refusal)
        os.unlink(link)

        registration.apply_batch_registration_intent(str(self.models), 'set', 'set_1', str(source), {},
                                                     ownership=registration.BATCH_OWNERSHIP_PROTOCOL)

        def restart():
            registration.restart_incomplete_batch_registration(str(self.models), 'set', str(source), 'set_2', {})

        old = self.make_junction(self.models / 'set_1', user)
        self.assert_refused('Unsafe incomplete adapter output', ValueError, restart)
        os.unlink(old)
        history = self.make_junction(self.models / '.batch-registration/history', user)
        refusal = self.get_refusal(ValueError, restart)
        self.assertEqual(USER_FILES, get_files(user))
        self.assertIn('history must not be a symlink or junction', refusal)
        os.unlink(history)
        restart()

    def get_candidate_files(self, name):
        folder = self.models / 'alice/candidates' / name
        return get_files(folder) if folder.exists() else 'The candidate is gone.'

    def test_a_promoted_candidate_does_not_take_another_one_with_it(self):
        candidates = self.models / 'alice/candidates'
        _write_real_checkpoint(self.models / 'alice', 'production')
        _write_real_checkpoint(candidates / 'epoch_003', 'candidate')
        before = get_files(candidates / 'epoch_003')
        self.make_junction(candidates / 'epoch_002', candidates / 'epoch_003')
        self.save_rows([{'id': 'alice', 'evaluation': {'recommended_candidate': 'epoch_002'},
                         'evaluation_candidates': [{'id': 'epoch_002'}, {'id': 'epoch_003'}]}])
        with patch.object(pursena_lora_promotion, '_require_current_candidate_evidence'):
            refusal = self.get_refusal(lora.HTTPException, lora._promote_lora_candidate,
                                       'alice', str(self.models), str(self.manifest))
        self.assertEqual(before, self.get_candidate_files('epoch_003'))
        self.assertIn('Recommended candidate cannot be a symlink', refusal)

    def test_the_evaluation_cleanup_keeps_the_best_candidate(self):
        candidates = self.models / 'alice/candidates'
        write_test_adapter(candidates / 'epoch_003', 3)
        before = get_files(candidates / 'epoch_003')
        self.make_junction(candidates / 'epoch_002', candidates / 'epoch_003')
        refusal = self.get_refusal(ValueError, evaluation.cleanup_candidates, str(self.models / 'alice'),
                                   'epoch_003', ['epoch_002', 'epoch_003'])
        self.assertEqual(before, self.get_candidate_files('epoch_003'))
        self.assertIn('must not be a symlink or junction', refusal)


class PromotionToolTests(VoiceFolderCase):
    """The command-line promotion of rebuilt voices."""

    def setUp(self):
        super().setUp()
        self.backups = self.make_folder('backups', {})
        for name, value in (('MODELS', self.models), ('BACKUPS', self.backups)):
            change = patch.object(promote_adapters, name, str(value))
            change.start()
            self.addCleanup(change.stop)

    def test_a_promotion_refuses_a_linked_voice(self):
        self.replace_with_junction('bob', self.models / 'alice')
        self.assert_refused('invalid publication adapter: bob', ValueError, promote_adapters._apply_publication,
                            ['bob'], 'stamp', 'promotion', lambda _stage: None, sources={'bob': str(self.models / 'alice')})

    def test_a_rollback_refuses_linked_folders(self):
        saved = self.make_folder('saved', {})
        write_test_adapter(saved / 'bob')
        link = self.make_junction(self.backups / 'linked', saved)
        with patch('builtins.print') as shown:
            self.assertEqual(1, promote_adapters.rollback('linked'))
        self.assertIn('no backup at', shown.call_args.args[0])
        os.unlink(link)
        source = self.make_junction(self.make_folder('backups/stamp', {}) / 'bob', saved / 'bob')
        self.assert_refused('invalid rollback adapter: bob', ValueError, promote_adapters.rollback, 'stamp')
        os.unlink(source)
        write_test_adapter(self.backups / 'stamp/bob')
        self.replace_with_junction('bob', self.models / 'alice')
        with patch.object(promote_adapters, '_apply_publication') as apply:
            self.assert_refused('invalid rollback adapter: bob', ValueError, promote_adapters.rollback, 'stamp')
        apply.assert_not_called()

    def test_a_recovery_refuses_its_folders(self):
        user = self.make_folder('user')
        workspace = self.models / '.promotion-a'
        manifest = self.manifest.read_bytes()
        digests = {'bob': promote_adapters._get_bundle_sha256(str(self.models / 'bob'))}

        def recover(status):
            (self.models / promote_adapters.CLI_PUBLICATION_JOURNAL).write_text(json.dumps({
                'version': 1, 'operation': 'rollback', 'status': status, 'backup_root': os.path.realpath(self.backups),
                'workspace': workspace.name, 'stamp': 'stamp', 'names': ['bob'], 'manifest_present': True,
                'manifest_sha256': promote_adapters.hashlib.sha256(manifest).hexdigest(),
                'original_bundle_sha256': digests}))
            promote_adapters._recover_publication_locked()

        self.make_junction(workspace, user)
        self.assert_refused('invalid publication recovery workspace', (ValueError, OSError), recover, 'committed')
        os.unlink(workspace)
        for name in ('originals', 'failed', 'staged'):
            (workspace / name).mkdir(parents=True)
        (workspace / 'manifest.before').write_bytes(manifest)
        for name in ('originals', 'failed', 'staged'):
            with self.subTest(name=name):
                (workspace / name).rmdir()
                link = self.make_junction(workspace / name, user)
                self.assert_refused('invalid publication recovery directory', (ValueError, OSError), recover, 'pending')
                os.unlink(link)
                (workspace / name).mkdir()
        original = self.make_junction(workspace / 'originals/bob', self.models / 'bob')
        self.assert_refused('invalid publication recovery original: bob', (ValueError, OSError), recover, 'pending')
        os.unlink(original)
        self.replace_with_junction('bob', self.models / 'alice')
        self.assert_refused('invalid publication recovery original: bob', (ValueError, OSError), recover, 'pending')
        self.assertEqual(USER_FILES, get_files(user))


class TrainingFolderTests(JunctionCase):
    def test_a_failed_training_keeps_the_files_behind_a_junction(self):
        user = self.make_folder('user')
        adapter = self.make_folder('adapter', {'old/kept.bin': b'old', 'config.json': b'{}'})
        before = tight_selection._snapshot_adapter_entries(adapter)
        self.make_folder('adapter/new/deep', {'weights.bin': b'new'})
        link = self.make_junction(adapter / 'new/linked', user)
        refusal = self.get_refusal(OSError, tight_selection._cleanup_new_adapter_entries, adapter, before)
        self.assertEqual(USER_FILES, get_files(user))
        self.assertIsNone(refusal)
        self.assertFalse(os.path.lexists(link))
        self.assertEqual({'old/kept.bin': b'old', 'config.json': b'{}'}, get_files(adapter))
        self.assertFalse((adapter / 'new').exists())

    def test_the_list_of_old_files_stops_at_a_junction(self):
        adapter = self.make_folder('adapter', {'config.json': b'{}'})
        link = self.make_junction(adapter / 'linked', self.make_folder('user'))
        self.assertEqual({Path('config.json'), Path('linked')}, tight_selection._snapshot_adapter_entries(adapter))
        self.assertIsNone(tight_selection._snapshot_adapter_entries(link))
        self.assertIsNone(self.get_refusal(OSError, tight_selection._cleanup_new_adapter_entries, link, None))
        self.assertTrue(os.path.lexists(link))

    def test_a_training_refuses_a_linked_adapter_before_it_starts(self):
        user = self.make_folder('user')
        adapter = self.make_junction(self.make_folder('tight_selection/tag/tight', {}) / 'adapter', user)
        with patch.object(tight_selection, '_run_training_command', side_effect=AssertionError('The training ran.')):
            self.assert_refused('Refusing symlinked or junction adapter directory', tight_selection.SelectionPlanError,
                                tight_selection.ensure_arm_adapter, self.root, 'tag', 'tight', self.root / 'train.log',
                                ['train', '--output_dir', str(adapter)])
        self.assert_refused('Refusing symlinked or junction adapter directory',
                            (tight_selection.SelectionPlanError, OSError), tight_selection._publish_staged_adapter,
                            self.make_folder('stage'), adapter)
        self.assertEqual(USER_FILES, get_files(user))

    def test_a_rebuild_removes_only_the_junction(self):
        user = self.make_folder('user')
        folder = self.make_folder('tight_selection/tag', {})
        for dangling in (False, True):
            with self.subTest(dangling=dangling):
                target = self.make_folder('gone') if dangling else user
                link = self.make_junction(folder / 'half', target)
                if dangling:
                    target.rename(self.root / 'renamed')
                with patch.object(tight_selection, 'get_selection_input', return_value='input'), \
                     patch.object(tight_selection, '_read_verified_build', return_value={'arms': {}}):
                    refusal = self.get_refusal(OSError, tight_selection.prepare_extension_build,
                                               self.root, 'tag', 'set.zip', 'source', 1, 'half')
                self.assertIsNone(refusal)
                self.assertFalse(os.path.lexists(link))
        self.assertEqual(USER_FILES, get_files(user))

    def test_an_extraction_refuses_a_linked_dataset_folder(self):
        archive = self.root / 'dataset.zip'
        with training.zipfile.ZipFile(archive, 'w') as stream:
            stream.writestr('metadata.jsonl', '{"text":"hello"}\n')
        user = self.make_folder('user')
        link = self.make_junction(self.root / 'dataset', user)
        self.assert_refused('destination is a symlink or junction', ValueError,
                            training.extract_zip, str(archive), str(link))
        self.assertTrue(os.path.lexists(link))
        os.unlink(link)

        folder = self.make_folder('dataset')
        inner = self.make_junction(folder / 'linked', user)
        self.assert_refused('destination contains a symlink or junction', ValueError,
                            training.extract_zip, str(archive), str(folder))
        os.unlink(inner)

        def appear(_archive, staging):
            folder.rename(self.root / 'moved')
            self.make_junction(folder, user)

        with patch.object(training, 'validate_zip_members', side_effect=appear):
            self.assert_refused('destination changed to a symlink or junction', ValueError,
                                training.extract_zip, str(archive), str(folder))
        self.assertEqual(USER_FILES, get_files(user))


class BookFolderTests(JunctionCase):
    def test_a_generation_checkpoint_refuses_a_linked_shard_folder(self):
        path = self.root / 'book.json'
        name = path.name + '.parts-' + 'a' * 32
        user = self.make_folder('user')
        path.write_text('{}', encoding='utf-8')
        self.make_junction(self.root / name, user)
        self.assert_refused('must not be a symlink or junction', ValueError,
                            shards.get_generation_shard_directory, path, {'directory': name})
        self.assert_refused('Invalid generation checkpoint shard ownership', (ValueError, OSError),
                            shards.remove_generation_shard_checkpoint, path)
        self.assertTrue(path.exists())
        self.assertEqual(USER_FILES, get_files(user))

    def test_loading_another_book_removes_only_the_junction_of_the_proposals(self):
        user = self.make_folder('user')
        link = self.make_junction(self.root / scripts_library.TRANSLATION_PROPOSALS_DIR, user)
        with patch.object(scripts_library, 'DATA_DIR', str(self.root)):
            scripts_library._discard_another_book_proposals()
        self.assertFalse(os.path.lexists(link))
        self.assertEqual(USER_FILES, get_files(user))


class NativeRunnerTests(unittest.TestCase):
    def test_ci_runs_the_junction_checks_on_windows_and_other_systems_are_refused(self):
        script = REPO / 'app/tests/native_windows_junction_checks.py'
        source = script.read_text(encoding='utf-8')
        self.assertIn(f"NATIVE_TEST_COUNT = {source.count('    def test_')}\n", source)
        workflow = (REPO / '.github/workflows/tests.yml').read_text(encoding='utf-8')
        job = workflow[workflow.index('\n  windows-portability:'):]
        for command in ('-m unittest tests.test_junction_guards -v', 'tests/native_windows_junction_checks.py'):
            # The step runs after a failed one, and nothing follows `run`, such as continue-on-error.
            self.assertIn('        if: ${{ !cancelled() }}\n        env:\n          PYTHONPATH: .\n'
                          f'        run: python {command}\n      - name: ', job)
        probe = "import runpy,sys; sys.platform='linux'; runpy.run_path(sys.argv[1],run_name='__main__')"
        result = subprocess.run([sys.executable, '-B', '-c', probe, str(script)],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(2, result.returncode, result.stderr)
        self.assertIn('nothing was verified', result.stderr)

    def test_the_junction_checks_find_their_modules_the_way_ci_starts_them(self):
        # CI runs `python tests/<script>` in app/ with PYTHONPATH=. and no repository folder on the path.
        # Only the Windows check of the script is taken out, so its imports run on every system.
        script = REPO / 'app/tests/native_windows_junction_checks.py'
        probe = ("import sys; from pathlib import Path; script=Path(sys.argv[1]); sys.path[0]=str(script.parent); "
                 "source=script.read_text(encoding='utf-8'); guard=\"if sys.platform != 'win32':\"; "
                 "assert source.count(guard) == 1; "
                 "names={'__name__': 'loaded', '__file__': str(script)}; "
                 "exec(compile(source.replace(guard, 'if False:'), str(script), 'exec'), names); "
                 "print(names['run_manifest'].__name__, names['NATIVE_TEST_COUNT'])")
        result = subprocess.run([sys.executable, '-B', '-c', probe, str(script)], cwd=REPO / 'app',
                                env={**os.environ, 'PYTHONPATH': '.'}, capture_output=True, text=True, timeout=120)
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual('alexandria_run_manifest 6', result.stdout.strip().splitlines()[-1])


class DatasetDeleteJunctionTests(JunctionCase):
    """Deleting a linked LoRA dataset or builder project never deletes its target (#3899)."""

    def test_lora_delete_dataset_keeps_target_behind_junction_and_symlink(self):
        import asyncio
        from fastapi import HTTPException

        datasets = self.make_folder('lora_datasets', {})
        target = self.make_folder('lora_datasets/dataset_a', {
            'metadata.jsonl': b'{"text":"synthetic line","audio":"clip.wav"}\n',
            'clip.wav': b'RIFFwavdata',
        })
        outside = self.make_folder('outside_dataset', {'keep.txt': b'outside'})
        before_target = get_files(target)
        before_outside = get_files(outside)

        in_tree_junction = self.make_junction(datasets / 'dataset_b', target)
        outside_junction = self.make_junction(datasets / 'dataset_out', outside)
        cases = [('in_tree_junction', 'dataset_b', in_tree_junction),
                 ('outside_junction', 'dataset_out', outside_junction)]
        symlink_path = datasets / 'dataset_sym'
        try:
            symlink_path.symlink_to(target, target_is_directory=True)
        except OSError:
            self.assertEqual('win32', sys.platform)
        else:
            cases.append(('in_tree_symlink', 'dataset_sym', symlink_path))

        with patch_family((lora, pursena_lora_catalog), 'LORA_DATASETS_DIR', str(datasets)), \
                patch_family((core, lora, pursena_lora_serving), 'claim_gpu_task', return_value='owner') as claim, \
                patch_family((lora, pursena_lora_serving), 'release_gpu_task_claim'), \
                patch.object(lora.shutil, 'rmtree') as rmtree:
            for label, name, link_path in cases:
                with self.subTest(case=label):
                    with self.assertRaises(HTTPException) as raised:
                        asyncio.run(lora.lora_delete_dataset(name))
                    self.assertEqual(400, raised.exception.status_code)
                    self.assertTrue(os.path.lexists(link_path))
            rmtree.assert_not_called()
            claim.assert_not_called()

        self.assertEqual(before_target, get_files(target))
        self.assertEqual(before_outside, get_files(outside))

        # In-lock TOCTOU swap from real directory to junction before shutil.rmtree.
        real_check = lora.is_link_or_junction
        target_real = os.path.normpath(str(target))
        calls = {'count': 0}

        def swap_to_junction(path):
            if os.path.normpath(str(path)) == target_real:
                calls['count'] += 1
                return calls['count'] >= 2
            return real_check(path)

        with patch_family((lora, pursena_lora_catalog), 'LORA_DATASETS_DIR', str(datasets)), \
                patch_family((lora, pursena_lora_serving), 'claim_gpu_task', return_value='owner'), \
                patch_family((lora, pursena_lora_serving), 'release_gpu_task_claim') as release, \
                patch_family((lora, pursena_lora_catalog, pursena_lora_promotion), 'is_link_or_junction', side_effect=swap_to_junction), \
                patch.object(lora.shutil, 'rmtree') as rmtree:
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(lora.lora_delete_dataset('dataset_a'))
            self.assertEqual(400, raised.exception.status_code)
            rmtree.assert_not_called()
            release.assert_called_once_with('lora_training', 'owner')
        self.assertEqual(before_target, get_files(target))

        # Deleting a genuine real directory still succeeds.
        disposable = self.make_folder('lora_datasets/real_ds', {'metadata.jsonl': b'{}\n'})
        with patch_family((lora, pursena_lora_catalog), 'LORA_DATASETS_DIR', str(datasets)), \
                patch_family((lora, pursena_lora_serving), 'claim_gpu_task', return_value='owner'), \
                patch_family((lora, pursena_lora_serving), 'release_gpu_task_claim'):
            result = asyncio.run(lora.lora_delete_dataset('real_ds'))
        self.assertEqual({'status': 'deleted', 'dataset_id': 'real_ds'}, result)
        self.assertFalse(disposable.exists())

    def test_dataset_builder_delete_keeps_target_behind_junction(self):
        from fastapi import HTTPException

        builder_root = self.make_folder('builder', {})
        target = self.make_folder('builder/project_a', {
            'state.json': b'{"description":"warm","global_seed":"","samples":[]}',
            'sample_000.wav': b'RIFFbuilder',
        })
        outside = self.make_folder('outside_builder', {'keep.txt': b'outside'})
        before_target = get_files(target)
        before_outside = get_files(outside)

        in_tree_junction = self.make_junction(builder_root / 'project_b', target)
        outside_junction = self.make_junction(builder_root / 'project_out', outside)

        with patch.object(dataset_builder, 'DATASET_BUILDER_DIR', str(builder_root)), \
                patch.object(dataset_builder.shutil, 'rmtree') as rmtree:
            for label, name, link_path in (
                ('in_tree_junction', 'project_b', in_tree_junction),
                ('outside_junction', 'project_out', outside_junction),
            ):
                with self.subTest(case=label):
                    with self.assertRaises(HTTPException) as raised:
                        dataset_builder._dataset_builder_delete_sync(name)
                    self.assertEqual(400, raised.exception.status_code)
                    self.assertTrue(os.path.lexists(link_path))
            rmtree.assert_not_called()

        self.assertEqual(before_target, get_files(target))
        self.assertEqual(before_outside, get_files(outside))

        # In-lock TOCTOU swap from real directory to junction before shutil.rmtree.
        real_check = link_check.is_link_or_junction
        target_real = os.path.normpath(str(target))
        calls = {'count': 0}

        def swap_to_junction(path):
            if os.path.normpath(str(path)) == target_real:
                calls['count'] += 1
                return calls['count'] >= 2
            return real_check(path)

        with patch.object(dataset_builder, 'DATASET_BUILDER_DIR', str(builder_root)), \
                patch.object(dataset_builder, 'is_link_or_junction', side_effect=swap_to_junction, create=True), \
                patch.object(dataset_builder.shutil, 'rmtree') as rmtree:
            with self.assertRaises(HTTPException) as raised:
                dataset_builder._dataset_builder_delete_sync('project_a')
            self.assertEqual(400, raised.exception.status_code)
            rmtree.assert_not_called()
        self.assertEqual(before_target, get_files(target))

        # Deleting a genuine real builder project still succeeds.
        disposable = self.make_folder('builder/real_proj', {'state.json': b'{"samples":[]}'})
        with patch.object(dataset_builder, 'DATASET_BUILDER_DIR', str(builder_root)):
            result = dataset_builder._dataset_builder_delete_sync('real_proj')
        self.assertEqual({'status': 'deleted', 'name': 'real_proj'}, result)
        self.assertFalse(disposable.exists())

    def test_parent_directory_toctou_swap_and_drive_or_alias_redirection_refused(self):
        import asyncio
        from contextlib import contextmanager
        from fastapi import HTTPException

        # 1. LoRA parent-directory TOCTOU swap: replacing LORA_DATASETS_DIR with a link to
        # another folder between _get_lora_delete_target and shutil.rmtree must refuse (HTTP 400).
        lora_parent = self.make_folder('toctou_lora', {})
        self.make_folder('toctou_lora/ds_ok', {'metadata.jsonl': b'{}\n'})
        lora_evil = self.make_folder('toctou_lora_evil', {})
        lora_evil_ds = self.make_folder('toctou_lora_evil/ds_ok', {'secret.wav': b'RIFFkeep'})
        before_lora_evil = get_files(lora_evil_ds)
        lora_moved = self.root / 'toctou_lora_moved'

        def swap_lora_parent_on_claim(_task):
            lora_parent.rename(lora_moved)
            self.make_junction(lora_parent, lora_evil)
            return 'owner'

        with patch_family((lora, pursena_lora_catalog), 'LORA_DATASETS_DIR', str(lora_parent)), \
                patch_family((lora, pursena_lora_serving), 'claim_gpu_task', side_effect=swap_lora_parent_on_claim), \
                patch_family((lora, pursena_lora_serving), 'release_gpu_task_claim') as release, \
                patch.object(lora.shutil, 'rmtree') as rmtree:
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(lora.lora_delete_dataset('ds_ok'))
            self.assertEqual(400, raised.exception.status_code)
            rmtree.assert_not_called()
            release.assert_called_once_with('lora_training', 'owner')
        self.assertEqual(before_lora_evil, get_files(lora_evil_ds))
        self.assertTrue((lora_moved / 'ds_ok').is_dir())
        os.unlink(lora_parent)

        # 2. Dataset builder parent-directory TOCTOU swap inside mutation lock.
        builder_parent = self.make_folder('toctou_builder', {})
        self.make_folder('toctou_builder/proj_ok', {'state.json': b'{"samples":[]}'})
        builder_evil = self.make_folder('toctou_builder_evil', {})
        builder_evil_proj = self.make_folder('toctou_builder_evil/proj_ok', {'keep.wav': b'RIFFkeep'})
        before_builder_evil = get_files(builder_evil_proj)
        builder_moved = self.root / 'toctou_builder_moved'

        @contextmanager
        def swap_builder_parent_in_lock(_project_name, _message):
            builder_parent.rename(builder_moved)
            self.make_junction(builder_parent, builder_evil)
            yield

        with patch.object(dataset_builder, 'DATASET_BUILDER_DIR', str(builder_parent)), \
                patch.object(dataset_builder, 'ensure_builder_project_mutation', side_effect=swap_builder_parent_in_lock), \
                patch.object(dataset_builder.shutil, 'rmtree') as rmtree:
            with self.assertRaises(HTTPException) as raised:
                dataset_builder._dataset_builder_delete_sync('proj_ok')
            self.assertEqual(400, raised.exception.status_code)
            rmtree.assert_not_called()
        self.assertEqual(before_builder_evil, get_files(builder_evil_proj))
        self.assertTrue((builder_moved / 'proj_ok').is_dir())
        os.unlink(builder_parent)

        # 3. Steady linked root still allows deleting genuine real child directories.
        steady_real = self.make_folder('steady_real_root', {})
        steady_lora_child = self.make_folder('steady_real_root/child_lora', {'metadata.jsonl': b'{}\n'})
        steady_builder_child = self.make_folder('steady_real_root/child_builder', {'state.json': b'{"samples":[]}'})
        steady_link = self.make_junction(self.root / 'steady_linked_root', steady_real)
        with patch_family((lora, pursena_lora_catalog), 'LORA_DATASETS_DIR', str(steady_link)), \
                patch_family((lora, pursena_lora_serving), 'claim_gpu_task', return_value='owner'), \
                patch_family((lora, pursena_lora_serving), 'release_gpu_task_claim'):
            self.assertEqual('deleted', asyncio.run(lora.lora_delete_dataset('child_lora'))['status'])
        self.assertFalse(steady_lora_child.exists())
        with patch.object(dataset_builder, 'DATASET_BUILDER_DIR', str(steady_link)):
            self.assertEqual('deleted', dataset_builder._dataset_builder_delete_sync('child_builder')['status'])
        self.assertFalse(steady_builder_child.exists())
        os.unlink(steady_link)

        # 4. Kills P22 (Windows drive prefix on POSIX), P23 (LoRA normcase), P27 (builder normcase).
        guard_lora = self.make_folder('guard_lora', {})
        drive_dir = guard_lora / 'C:ds_a'
        if sys.platform != 'win32':
            drive_dir.mkdir()
            (drive_dir / 'keep.txt').write_bytes(b'drive')
        other_lora = self.make_folder('guard_lora/ds_other', {'keep.txt': b'other'})
        with patch_family((lora, pursena_lora_catalog), 'LORA_DATASETS_DIR', str(guard_lora)), \
                patch_family((core, lora, pursena_lora_serving), 'claim_gpu_task', return_value='owner') as claim, \
                patch.object(lora.shutil, 'rmtree') as rmtree:
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(lora.lora_delete_dataset('C:ds_a'))
            self.assertEqual(400, raised.exception.status_code)
            with patch_family((lora, pursena_lora_catalog), 'get_lora_dataset_path', return_value=str(other_lora)):
                with self.assertRaises(HTTPException) as alias_raised:
                    asyncio.run(lora.lora_delete_dataset('ds_alias'))
                self.assertEqual(400, alias_raised.exception.status_code)
            rmtree.assert_not_called()
            claim.assert_not_called()
        self.assertEqual({'keep.txt': b'other'}, get_files(other_lora))
        if sys.platform != 'win32':
            self.assertEqual(b'drive', (drive_dir / 'keep.txt').read_bytes())

        guard_builder = self.make_folder('guard_builder', {})
        other_builder = self.make_folder('guard_builder/proj_other', {'state.json': b'{"samples":[]}'})
        with patch.object(dataset_builder, 'DATASET_BUILDER_DIR', str(guard_builder)), \
                patch.object(dataset_builder, '_safe_subpath', return_value=str(other_builder)), \
                patch.object(dataset_builder.shutil, 'rmtree') as rmtree:
            with self.assertRaises(HTTPException) as alias_raised:
                dataset_builder._dataset_builder_delete_sync('proj_alias')
            self.assertEqual(400, alias_raised.exception.status_code)
            rmtree.assert_not_called()
        self.assertEqual({'state.json': b'{"samples":[]}'}, get_files(other_builder))

        # 5. Retargeting a linked root from dir_a to dir_b while dir_a stays in place
        # isolates the root-realpath parent recheck in lora.py (M17) and dataset_builder.py (M18).
        retarget_lora_a = self.make_folder('retarget_lora_a', {})
        retarget_lora_a_ds = self.make_folder('retarget_lora_a/ds_ok', {'metadata.jsonl': b'keep_a\n'})
        retarget_lora_b = self.make_folder('retarget_lora_b', {})
        retarget_lora_b_ds = self.make_folder('retarget_lora_b/ds_ok', {'metadata.jsonl': b'keep_b\n'})
        lora_root_link = self.make_junction(self.root / 'retarget_lora_link', retarget_lora_a)

        def retarget_lora_root_on_claim(_task):
            os.unlink(lora_root_link)
            self.make_junction(lora_root_link, retarget_lora_b)
            return 'owner'

        with patch_family((lora, pursena_lora_catalog), 'LORA_DATASETS_DIR', str(lora_root_link)), \
                patch_family((lora, pursena_lora_serving), 'claim_gpu_task', side_effect=retarget_lora_root_on_claim), \
                patch_family((lora, pursena_lora_serving), 'release_gpu_task_claim') as release, \
                patch.object(lora.shutil, 'rmtree') as rmtree:
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(lora.lora_delete_dataset('ds_ok'))
            self.assertEqual(400, raised.exception.status_code)
            rmtree.assert_not_called()
            release.assert_called_once_with('lora_training', 'owner')
        self.assertEqual({'metadata.jsonl': b'keep_a\n'}, get_files(retarget_lora_a_ds))
        self.assertEqual({'metadata.jsonl': b'keep_b\n'}, get_files(retarget_lora_b_ds))
        os.unlink(lora_root_link)

        retarget_builder_a = self.make_folder('retarget_builder_a', {})
        retarget_builder_a_proj = self.make_folder('retarget_builder_a/proj_ok', {'state.json': b'{"a":1}'})
        retarget_builder_b = self.make_folder('retarget_builder_b', {})
        retarget_builder_b_proj = self.make_folder('retarget_builder_b/proj_ok', {'state.json': b'{"b":2}'})
        builder_root_link = self.make_junction(self.root / 'retarget_builder_link', retarget_builder_a)

        @contextmanager
        def retarget_builder_root_in_lock(_project_name, _message):
            os.unlink(builder_root_link)
            self.make_junction(builder_root_link, retarget_builder_b)
            yield

        with patch.object(dataset_builder, 'DATASET_BUILDER_DIR', str(builder_root_link)), \
                patch.object(dataset_builder, 'ensure_builder_project_mutation', side_effect=retarget_builder_root_in_lock), \
                patch.object(dataset_builder.shutil, 'rmtree') as rmtree:
            with self.assertRaises(HTTPException) as raised:
                dataset_builder._dataset_builder_delete_sync('proj_ok')
            self.assertEqual(400, raised.exception.status_code)
            rmtree.assert_not_called()
        self.assertEqual({'state.json': b'{"a":1}'}, get_files(retarget_builder_a_proj))
        self.assertEqual({'state.json': b'{"b":2}'}, get_files(retarget_builder_b_proj))
        os.unlink(builder_root_link)


if __name__ == '__main__':
    unittest.main()
