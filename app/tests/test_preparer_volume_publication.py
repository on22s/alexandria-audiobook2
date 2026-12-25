"""Native multi-volume failure, crash, reader and training-generation contracts."""
import asyncio
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import wave
import zipfile

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st
from routers import preparer as routes
from tests import hypothesis_profile  # noqa: F401
from tests.junction_support import JunctionMaker
from tests.test_preparer_run_state import preparer, ROOT
import alexandria_zip_publication as publication
import alexandria_batch_processor as batch
import corpus_run_report as corpus
from tools.voice_lab import batch_train_lora as training
from tests.test_support import HANG_SECONDS, skip_unless_symlink


class VolumePublicationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / 'dataset.zip'
        self.work = self.root / 'dataset_temp'
        self.work.mkdir()
        for i in range(2):
            with wave.open(str(self.work / f'sample_{i:04d}.wav'), 'wb') as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(24000)
                stream.writeframes(((16 + i).to_bytes(2, 'little', signed=True)
                                    + (-16 - i).to_bytes(2, 'little', signed=True)) * 120)
        self.old = [{'audio_filepath': f'sample_{i:04d}.wav', 'duration': 1.0,
                     'speaker_labels': ['UNKNOWN'], 'text': f'Old{i}'} for i in range(2)]
        self.new = [{**row, 'text': f'New{i}'} for i, row in enumerate(self.old)]
        previous = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)
        self.export(self.old)
        self.before = self.family_bytes()

    def export(self, rows):
        preparer._create_zip_dataset(rows, str(self.output), zip_max_files=1)

    def family_bytes(self):
        return {path.name: path.read_bytes() for path in self.root.iterdir()
                if path.suffix == '.zip' or path.name.endswith('.volumes.json')}

    def evidence(self):
        return {str(path.relative_to(self.root)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in self.root.rglob('*') if path.is_file()
                and not path.name.endswith('.volumes.lock')}

    def assert_old(self):
        self.assertEqual(self.before, self.family_bytes())
        self.assertFalse(list(self.root.glob('*' + publication.JOURNAL_SUFFIX)))
        self.assertFalse(list(self.root.glob('.*.volumes-stage-*')))

    def test_a_dataset_whose_name_starts_with_this_name_does_not_stop_the_publication(self):
        """story_2_vol01.zip is on the list of story_2.zip, so it is no left-over volume of story.zip."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()

            def publish(name, volumes):
                with publication.apply_zip_volume_set(root / name, volumes) as stage:
                    for volume in volumes:
                        (stage / volume).write_bytes(volume.encode())

            publish("story_2.zip", ["story_2_vol01.zip", "story_2_vol02.zip"])
            publish("story_vol07.zip", ["story_vol07.zip"])
            publish("story.zip", ["story_vol01.zip", "story_vol02.zip"])
            for name in ("story_2_vol01.zip", "story_2_vol02.zip", "story_vol07.zip", "story_vol01.zip"):
                self.assertEqual(name.encode(), (root / name).read_bytes())
            (root / "tale_vol01.zip").write_bytes(b"no list")
            with self.assertRaisesRegex(publication.ZipPublicationError, "Unmanaged old ZIP volume"):
                publish("tale.zip", ["tale.zip"])
            self.assertEqual(b"no list", (root / "tale_vol01.zip").read_bytes())

    def test_staged_fsync_requires_write_access_without_truncation_and_keeps_faults_visible(self):
        # Model FlushFileBuffers' writable-handle requirement with actual opened
        # descriptors; this is an access-contract control, not native Windows.
        open_file, fsync = Path.open, os.fsync
        handles, flushed, fail = {}, {}, [False]
        def get_bytes(path):
            with open_file(path, 'rb') as stream:
                return stream.read()
        def tracked_open(path, *args, **kwargs):
            staged = path.parent.name == 'next' and '.volumes-stage-' in path.parent.parent.name
            before = get_bytes(path) if staged and path.exists() else None
            stream = open_file(path, *args, **kwargs)
            if staged:
                handles[stream.fileno()] = (path, stream, before)
            return stream
        def checked_fsync(descriptor):
            item = handles.get(descriptor)
            if item is not None and not item[1].closed:
                path, stream, before = item
                if not stream.writable():
                    raise OSError(9, 'FlushFileBuffers requires write access')
                if before is not None:
                    self.assertEqual(before, get_bytes(path))
                if path.suffix == '.zip':
                    if fail[0]:
                        raise OSError('staged flush disk fault')
                    flushed[path.name] = before
            return fsync(descriptor)
        with patch.object(Path, 'open', tracked_open), patch.object(os, 'fsync', checked_fsync):
            self.export(self.new)
            self.assertEqual({'dataset_vol01.zip', 'dataset_vol02.zip'}, set(flushed))
            for name, content in flushed.items():
                self.assertEqual(content, (self.root / name).read_bytes())
            self.before = self.family_bytes()
            fail[0] = True
            with self.assertRaisesRegex(OSError, 'staged flush disk fault'):
                self.export(self.old)
            self.assert_old()

    def test_second_zip_write_retains_entire_old_family(self):
        real_zip = zipfile.ZipFile
        writes = []
        def fail(path, mode='r', *args, **kwargs):
            if mode == 'w':
                writes.append(path)
                if len(writes) == 2:
                    raise OSError('second volume disk fault')
            return real_zip(path, mode, *args, **kwargs)
        with patch.object(preparer.zipfile, 'ZipFile', side_effect=fail):
            with self.assertRaisesRegex(OSError, 'second volume'):
                self.export(self.new)
        self.assertEqual(2, len(writes))
        self.assert_old()

    def test_stale_volume_removal_fault_restores_every_old_zip_and_manifest(self):
        replace, remove = os.replace, os.remove
        hit = []
        stale = self.root / 'dataset_vol02.zip'
        def fail_replace(source, destination, *args, **kwargs):
            if Path(source) == stale and Path(destination).parent.name == 'previous':
                hit.append('backup')
                raise OSError('stale removal fault')
            return replace(source, destination, *args, **kwargs)
        def fail_remove(path, *args, **kwargs):
            if Path(path) == stale:
                hit.append('delete')
                raise OSError('stale removal fault')
            return remove(path, *args, **kwargs)
        with patch.object(os, 'replace', side_effect=fail_replace), patch.object(os, 'remove', side_effect=fail_remove):
            with self.assertRaisesRegex(OSError, 'stale removal'):
                self.export(self.new[:1])
        self.assertEqual(1, len(hit))
        self.assert_old()

    def test_last_manifest_replace_fault_restores_entire_old_family(self):
        replace = os.replace
        hit = []
        manifest = Path(str(self.output) + '.volumes.json')
        def fail(source, destination, *args, **kwargs):
            if Path(destination) == manifest and Path(source).parent.name != 'previous' and not hit:
                hit.append(str(source))
                raise OSError('manifest replacement fault')
            return replace(source, destination, *args, **kwargs)
        with patch.object(os, 'replace', side_effect=fail):
            with self.assertRaisesRegex(OSError, 'manifest replacement'):
                self.export(self.new)
        self.assertEqual(1, len(hit))
        self.assert_old()

    def test_baseexception_after_first_new_volume_rolls_back_exact_old_set(self):
        class Interrupted(BaseException):
            pass
        replace = os.replace
        hit = []
        def interrupt(source, destination, *args, **kwargs):
            result = replace(source, destination, *args, **kwargs)
            if Path(source).parent.name == 'next' and Path(destination).name == 'dataset_vol01.zip' and not hit:
                hit.append(True)
                raise Interrupted('controlled interrupt')
            return result
        with patch.object(os, 'replace', side_effect=interrupt):
            with self.assertRaises(Interrupted):
                self.export(self.new)
        self.assert_old()

    def crash(self, phase='new'):
        code = r'''
import json,os,sys
from pathlib import Path
sys.path[:0]=[sys.argv[1]+'/app',sys.argv[1]]
from tests.test_preparer_run_state import preparer
import alexandria_zip_publication as publication
replace=os.replace;write=publication.write_json_atomic
close=preparer.zipfile.ZipFile.close
def stage_exit(archive):
 result=close(archive)
 if sys.argv[3]=='stage' and archive.mode=='w' and Path(archive.filename).parent.name=='next':os._exit(73)
 return result
def terminate(source,destination,*a,**k):
 result=replace(source,destination,*a,**k)
 if (sys.argv[3]=='backup' and Path(destination).parent.name=='previous'
     or sys.argv[3]=='new' and Path(source).parent.name=='next' and str(destination).endswith('_vol01.zip')
     or sys.argv[3]=='manifest' and Path(source).parent.name=='next' and str(destination).endswith('.volumes.json')):
  os._exit(73)
 return result
def commit(document,path):
 result=write(document,path)
 if sys.argv[3]=='cleanup' and document.get('phase')=='cleanup':os._exit(73)
 return result
os.replace=terminate;publication.write_json_atomic=commit;preparer.zipfile.ZipFile.close=stage_exit
preparer._create_zip_dataset(json.loads(sys.argv[4]),sys.argv[2],zip_max_files=1)
'''
        result = subprocess.run([sys.executable, '-c', code, str(ROOT), str(self.output),
                                 phase, json.dumps(self.new)], cwd=self.root,
                                capture_output=True, text=True, timeout=HANG_SECONDS)
        self.assertEqual(73, result.returncode, result.stdout + result.stderr)

    def test_owned_process_death_at_publication_phases_is_fenced_and_recovers_old_set(self):
        for phase in ('backup', 'new', 'manifest'):
            with self.subTest(phase=phase):
                self.crash(phase)
                with self.assertRaisesRegex(publication.ZipPublicationError, 'recovery'):
                    batch.get_output_volumes(str(self.output))
                with self.assertRaisesRegex(publication.ZipPublicationError, 'recovery'):
                    corpus.get_dataset_identity(self.output)
                publication.ensure_recovered_zip_family(self.output)
                self.assert_old()

    def test_dead_staging_publisher_leaves_old_family_readable_without_claiming_orphan(self):
        identity = corpus.get_dataset_identity(self.output)
        self.crash('stage')
        self.assertEqual(self.before, self.family_bytes())
        self.assertFalse(Path(str(self.output) + publication.JOURNAL_SUFFIX).exists())
        stages = list(self.root.glob('.*.volumes-stage-*'))
        self.assertEqual(1, len(stages))
        self.assertEqual(2, len(batch.get_output_volumes(str(self.output))))
        self.assertEqual(identity, corpus.get_dataset_identity(self.output))
        self.assertTrue(stages[0].exists(), 'Readers must not remove an unjournaled workspace')
        publication.ensure_recovered_zip_family(self.output)
        self.assertEqual(self.before, self.family_bytes())
        self.assertEqual(identity, corpus.get_dataset_identity(self.output))
        self.assertFalse(stages[0].exists(), 'Empty-previous unjournaled workspace is removed under family lock')
        self.export(self.new)
        self.assertFalse(list(self.root.glob('.*.volumes-stage-*')))
        self.assertEqual(2, len(batch.get_output_volumes(str(self.output))))

    def test_sigkill_during_packing_leaves_old_readable_and_second_run_removes_orphan(self):
        identity = corpus.get_dataset_identity(self.output)
        ready = self.root / 'packing_ready.flag'
        code = r'''
import json, sys, time
from pathlib import Path
sys.path[:0] = [sys.argv[1] + '/app', sys.argv[1]]
from tests.test_preparer_run_state import preparer
real_close = preparer.zipfile.ZipFile.close
flag = Path(sys.argv[4])
def pause_on_first_volume(archive):
    result = real_close(archive)
    if archive.mode == 'w' and Path(archive.filename).parent.name == 'next':
        flag.write_text(Path(archive.filename).parent.parent.name, encoding='utf-8')
        time.sleep(60)
    return result
preparer.zipfile.ZipFile.close = pause_on_first_volume
preparer._create_zip_dataset(json.loads(sys.argv[3]), sys.argv[2], zip_max_files=1)
'''
        with subprocess.Popen(
            [sys.executable, '-c', code, str(ROOT), str(self.output), json.dumps(self.new), str(ready)],
            cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        ) as child:
            try:
                deadline = time.monotonic() + HANG_SECONDS
                while not ready.exists():
                    if child.poll() is not None:
                        self.fail(f'Packing child exited early ({child.returncode}): {child.stderr.read()}')
                    if time.monotonic() > deadline:
                        self.fail('Packing child never reached ZIP staging')
                    time.sleep(0.05)
                killed_stage = self.root / ready.read_text(encoding='utf-8').strip()
                if hasattr(signal, 'SIGKILL'):
                    os.kill(child.pid, signal.SIGKILL)
                else:
                    child.kill()
                returncode = child.wait(timeout=HANG_SECONDS)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=HANG_SECONDS)
                ready.unlink(missing_ok=True)
        if hasattr(signal, 'SIGKILL'):
            self.assertEqual(-signal.SIGKILL, returncode)
        else:
            self.assertNotEqual(0, returncode)
        self.assertTrue(killed_stage.is_dir())
        self.assertEqual([], list((killed_stage / 'previous').iterdir()))
        self.assertTrue(list((killed_stage / 'next').iterdir()))
        self.assertEqual(self.before, self.family_bytes())
        self.assertEqual(identity, corpus.get_dataset_identity(self.output))
        self.assertFalse(Path(str(self.output) + publication.JOURNAL_SUFFIX).exists())

        self.export(self.new)
        self.assertFalse(killed_stage.exists())
        self.assertFalse(list(self.root.glob('.*.volumes-stage-*')))
        for i in range(2):
            with zipfile.ZipFile(self.root / f'dataset_vol{i + 1:02d}.zip') as archive:
                self.assertEqual(f'New{i}', json.loads(archive.read('metadata.jsonl'))['text'])
        self.assertEqual(2, len(batch.get_output_volumes(str(self.output))))

    def test_orphan_stage_cleanup_preserves_every_doubtful_folder(self):
        # Valid empty-previous orphan of this dataset must be removed.
        removable = self.root / '.dataset.zip.volumes-stage-dead_1'
        (removable / 'previous').mkdir(parents=True)
        (removable / 'next').mkdir()
        (removable / 'next' / 'dataset_vol01.zip').write_bytes(b'partial')

        kept = {}
        # 1. File in previous/ (#1248 backup protection).
        has_prev = self.root / '.dataset.zip.volumes-stage-hasprev'
        (has_prev / 'previous').mkdir(parents=True)
        (has_prev / 'next').mkdir()
        (has_prev / 'previous' / 'dataset_vol01.zip').write_bytes(b'only-old-copy')
        kept['has_prev'] = (has_prev / 'previous' / 'dataset_vol01.zip', b'only-old-copy')

        # 2. Missing previous/.
        no_prev = self.root / '.dataset.zip.volumes-stage-noprev'
        (no_prev / 'next').mkdir(parents=True)
        (no_prev / 'next' / 'dataset_vol01.zip').write_bytes(b'no-prev')
        kept['no_prev'] = (no_prev / 'next' / 'dataset_vol01.zip', b'no-prev')

        # 3. Unknown child inside stage dir.
        extra = self.root / '.dataset.zip.volumes-stage-extra'
        (extra / 'previous').mkdir(parents=True)
        (extra / 'next').mkdir()
        (extra / 'notes.txt').write_bytes(b'unknown-child')
        kept['extra'] = (extra / 'notes.txt', b'unknown-child')

        # 4. Subdirectory inside next/.
        subdir = self.root / '.dataset.zip.volumes-stage-subdir'
        (subdir / 'previous').mkdir(parents=True)
        (subdir / 'next' / 'nested').mkdir(parents=True)
        (subdir / 'next' / 'nested' / 'keep.txt').write_bytes(b'nested')
        kept['subdir'] = (subdir / 'next' / 'nested' / 'keep.txt', b'nested')

        # 5. Similar names: non-hidden .zip suffix, hidden .zip suffix, empty suffix, other dataset, different case.
        similar_names = [
            'dataset.zip.volumes-stage-x.zip',
            '.dataset.zip.volumes-stage-x.zip',
            '.dataset.zip.volumes-stage-',
            '.dataset_2.zip.volumes-stage-other',
        ]
        # On case-sensitive filesystems also verify Dataset.zip vs dataset.zip (Book.zip vs book.zip).
        upper_probe = self.root / '.Dataset.zip.volumes-stage-upper'
        if not upper_probe.exists():
            similar_names.append(upper_probe.name)
        for name in similar_names:
            folder = self.root / name
            (folder / 'previous').mkdir(parents=True)
            (folder / 'next').mkdir()
            marker = folder / 'next' / 'marker.zip'
            marker.write_bytes(name.encode())
            kept[name] = (marker, name.encode())

        # 6. Unreadable previous/ on POSIX non-root cannot be proven empty.
        if os.name != 'nt' and os.geteuid() != 0:
            unreadable = self.root / '.dataset.zip.volumes-stage-unreadable'
            (unreadable / 'previous').mkdir(parents=True)
            (unreadable / 'next').mkdir()
            (unreadable / 'next' / 'part.zip').write_bytes(b'unverified')
            os.chmod(unreadable / 'previous', 0o000)
            self.addCleanup(os.chmod, unreadable / 'previous', 0o700)
            kept['unreadable'] = (unreadable / 'next' / 'part.zip', b'unverified')

        publication.ensure_recovered_zip_family(self.output)
        self.assertFalse(removable.exists())
        for label, (path, expected) in kept.items():
            with self.subTest(phase='recover', case=label):
                self.assertEqual(expected, path.read_bytes())

        # Second removable orphan must also be swept directly by apply_zip_volume_set.
        removable2 = self.root / '.dataset.zip.volumes-stage-dead_2'
        (removable2 / 'previous').mkdir(parents=True)
        (removable2 / 'next').mkdir()
        (removable2 / 'next' / 'dataset_vol01.zip').write_bytes(b'partial2')
        self.export(self.new)
        self.assertFalse(removable2.exists())
        for label, (path, expected) in kept.items():
            with self.subTest(phase='publish', case=label):
                self.assertEqual(expected, path.read_bytes())

    def test_orphan_stage_cleanup_skips_links_and_junctions_without_touching_targets(self):
        make_junction = JunctionMaker(self)
        targets = {}

        def make_target(name, files):
            folder = self.root / f'target_{name}'
            folder.mkdir()
            for rel, content in files.items():
                path = folder / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            targets[name] = (folder, files)
            return folder

        # Junction as stage dir itself (with empty previous/ inside target!).
        t_stage = make_target('stage', {'next/keep.txt': b'stage-target'})
        (t_stage / 'previous').mkdir()
        j_stage = make_junction(self.root / '.dataset.zip.volumes-stage-jstage', t_stage)

        # Junction as previous/.
        t_prev = make_target('prev', {})
        j_prev_root = self.root / '.dataset.zip.volumes-stage-jprev'
        (j_prev_root / 'next').mkdir(parents=True)
        j_prev = make_junction(j_prev_root / 'previous', t_prev)

        # Junction as next/.
        t_next = make_target('next', {'keep.txt': b'next-target'})
        j_next_root = self.root / '.dataset.zip.volumes-stage-jnext'
        (j_next_root / 'previous').mkdir(parents=True)
        j_next = make_junction(j_next_root / 'next', t_next)

        # Junction inside next/.
        t_child = make_target('child', {'keep.txt': b'child-target'})
        j_child_root = self.root / '.dataset.zip.volumes-stage-jchild'
        (j_child_root / 'previous').mkdir(parents=True)
        (j_child_root / 'next').mkdir()
        j_child = make_junction(j_child_root / 'next' / 'linked', t_child)

        # Real symlinks (dir symlink and file symlink inside next/) where supported.
        symlinks = []
        t_sym = make_target('sym', {'keep.txt': b'sym-target'})
        s_child_root = self.root / '.dataset.zip.volumes-stage-sfile'
        (s_child_root / 'previous').mkdir(parents=True)
        (s_child_root / 'next').mkdir()
        try:
            s_file = s_child_root / 'next' / 'link.zip'
            s_file.symlink_to(t_sym / 'keep.txt')
            symlinks.append(s_file)
            s_dir = self.root / '.dataset.zip.volumes-stage-sdir'
            s_dir.symlink_to(t_stage, target_is_directory=True)
            symlinks.append(s_dir)
        except OSError:
            self.assertEqual('win32', sys.platform)

        # Junction on ancestor directory refuses publication and skips direct cleanup.
        t_parent = make_target('parent', {})
        parent_stage = t_parent / '.book.zip.volumes-stage-p1'
        (parent_stage / 'previous').mkdir(parents=True)
        (parent_stage / 'next').mkdir()
        (parent_stage / 'next' / 'keep.zip').write_bytes(b'parent-stage')
        j_parent = make_junction(self.root / 'linked_parent', t_parent)

        linked_roots = {j_stage, j_prev_root, j_next_root, j_child_root, parent_stage}
        if symlinks:
            linked_roots.update({s_child_root, symlinks[-1]})
        real_rmtree = publication.shutil.rmtree
        deleted_paths = []

        def tracked_rmtree(path, *args, **kwargs):
            deleted_paths.append(Path(path))
            return real_rmtree(path, *args, **kwargs)

        with patch.object(publication.shutil, 'rmtree', side_effect=tracked_rmtree), \
             self.assertNoLogs(publication.logger, level='WARNING'):
            publication.ensure_recovered_zip_family(self.output)
            self.export(self.new)
            with self.assertRaisesRegex(publication.ZipPublicationError, 'symlink'):
                publication.ensure_recovered_zip_family(j_parent / 'book.zip')
            publication._remove_empty_stage_dirs(j_parent / 'book.zip')
        self.assertEqual([], [path for path in deleted_paths if path in linked_roots])
        self.assertEqual(b'parent-stage', (parent_stage / 'next' / 'keep.zip').read_bytes())

        for link in (j_stage, j_prev, j_next, j_child, *symlinks):
            self.assertTrue(os.path.lexists(link), f'Link should remain: {link.name}')
        for name, (folder, files) in targets.items():
            for rel, content in files.items():
                self.assertEqual(content, (folder / rel).read_bytes(), f'Target {name}/{rel} changed')

    def test_unreadable_or_damaged_journal_preserves_empty_previous_stage(self):
        stage = self.root / '.dataset.zip.volumes-stage-withj'
        (stage / 'previous').mkdir(parents=True)
        (stage / 'next').mkdir()
        (stage / 'next' / 'dataset_vol01.zip').write_bytes(b'keep-with-journal')
        journal = Path(str(self.output) + publication.JOURNAL_SUFFIX)

        # Damaged journal content.
        journal.write_text('{not-json', encoding='utf-8')
        with self.assertRaises(publication.ZipPublicationError):
            publication.ensure_recovered_zip_family(self.output)
        self.assertTrue(stage.exists())
        with self.assertRaises(publication.ZipPublicationError):
            self.export(self.new)
        self.assertTrue(stage.exists())

        # Unreadable journal (lstat PermissionError on every OS + real chmod 0o000 on POSIX non-root).
        real_lstat = Path.lstat
        def fail_journal_lstat(path):
            if path == journal:
                raise PermissionError(13, 'Permission denied', str(path))
            return real_lstat(path)
        with patch.object(Path, 'lstat', fail_journal_lstat):
            with self.assertRaises(PermissionError):
                publication.ensure_recovered_zip_family(self.output)
            self.assertTrue(stage.exists())
            with self.assertLogs(publication.logger, level='WARNING'):
                publication._remove_empty_stage_dirs(self.output)
            self.assertTrue(stage.exists())

        if os.name != 'nt' and os.geteuid() != 0:
            os.chmod(journal, 0o000)
            try:
                with self.assertRaises(PermissionError):
                    publication.ensure_recovered_zip_family(self.output)
                self.assertTrue(stage.exists())
                with self.assertRaises(PermissionError):
                    self.export(self.new)
                self.assertTrue(stage.exists())
            finally:
                os.chmod(journal, 0o600)

        journal.unlink()
        publication.ensure_recovered_zip_family(self.output)
        self.assertFalse(stage.exists())

    def test_concurrent_publisher_process_keeps_its_stage_folder(self):
        ready = self.root / 'holder_ready.flag'
        release = self.root / 'holder_release.flag'
        code = r'''
import sys, time
from pathlib import Path
sys.path[:0] = [sys.argv[1] + '/app', sys.argv[1]]
import alexandria_zip_publication as pub
output = Path(sys.argv[2])
ready, release = Path(sys.argv[3]), Path(sys.argv[4])
with pub.apply_zip_volume_set(output, ['dataset_vol01.zip', 'dataset_vol02.zip']) as stage:
    (stage / 'dataset_vol01.zip').write_bytes(b'live-vol1')
    ready.write_text(stage.parent.name, encoding='utf-8')
    deadline = time.monotonic() + 30
    while not release.exists():
        if time.monotonic() > deadline:
            raise TimeoutError('Timed out waiting for release signal')
        time.sleep(0.05)
    (stage / 'dataset_vol02.zip').write_bytes(b'live-vol2')
'''
        with subprocess.Popen(
            [sys.executable, '-c', code, str(ROOT), str(self.output), str(ready), str(release)],
            cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        ) as holder:
            try:
                deadline = time.monotonic() + HANG_SECONDS
                while not ready.exists():
                    if holder.poll() is not None:
                        self.fail(f'Holder exited early ({holder.returncode}): {holder.stderr.read()}')
                    if time.monotonic() > deadline:
                        self.fail('Holder never acquired lock and created stage')
                    time.sleep(0.05)
                live_stage = self.root / ready.read_text(encoding='utf-8').strip()
                self.assertTrue(live_stage.is_dir())
                self.assertEqual(b'live-vol1', (live_stage / 'next' / 'dataset_vol01.zip').read_bytes())

                with self.assertRaises(publication.ZipFamilyBusyError):
                    publication.ensure_recovered_zip_family(self.output)
                with self.assertRaises(publication.ZipFamilyBusyError):
                    with publication.apply_zip_volume_set(self.output, ['dataset.zip']):
                        self.fail('Second publisher must not enter while first holds lock')
                publication.ensure_zip_output_ready(self.output)
                self.assertTrue(live_stage.is_dir())
                self.assertEqual(b'live-vol1', (live_stage / 'next' / 'dataset_vol01.zip').read_bytes())

                release.write_text('go', encoding='utf-8')
                stdout, stderr = holder.communicate(timeout=HANG_SECONDS)
                self.assertEqual(0, holder.returncode, stdout + stderr)
            finally:
                release.write_text('go', encoding='utf-8')
                if holder.poll() is None:
                    holder.kill()
                    holder.wait(timeout=HANG_SECONDS)
                ready.unlink(missing_ok=True)
                release.unlink(missing_ok=True)
        self.assertFalse(live_stage.exists())
        self.assertEqual(b'live-vol1', (self.root / 'dataset_vol01.zip').read_bytes())
        self.assertEqual(b'live-vol2', (self.root / 'dataset_vol02.zip').read_bytes())

    def test_failed_orphan_delete_does_not_stop_publication_and_logs_without_path(self):
        # 1. Deterministic PermissionError carrying a full local path in error.filename.
        stuck = self.root / '.dataset.zip.volumes-stage-locked1'
        (stuck / 'previous').mkdir(parents=True)
        (stuck / 'next').mkdir()
        stuck_file = stuck / 'next' / 'dataset_vol01.zip'
        stuck_file.write_bytes(b'in-use')
        real_rmtree = publication.shutil.rmtree

        def fail_only_stuck(path, *args, **kwargs):
            if Path(path) == stuck:
                raise PermissionError(13, 'Permission denied', str(stuck_file))
            return real_rmtree(path, *args, **kwargs)

        with patch.object(publication.shutil, 'rmtree', side_effect=fail_only_stuck), \
             self.assertLogs(publication.logger, level='WARNING') as captured:
            self.export(self.new)
        self.assertTrue(stuck.exists())
        self.assertEqual(1, len(captured.records))
        message = captured.records[0].getMessage()
        self.assertNotIn('\n', message)
        self.assertNotIn(str(self.root), message)
        self.assertNotIn(str(stuck), message)
        self.assertNotIn(stuck.name, message)
        self.assertIn('Permission denied', message)
        with zipfile.ZipFile(self.root / 'dataset_vol01.zip') as archive:
            self.assertEqual('New0', json.loads(archive.read('metadata.jsonl'))['text'])
        real_rmtree(stuck)

        # 2. Real OS failure: read-only orphan folder on POSIX non-root, open file handle on Windows.
        os_stuck = self.root / '.dataset.zip.volumes-stage-osfail'
        (os_stuck / 'previous').mkdir(parents=True)
        (os_stuck / 'next').mkdir()
        os_file = os_stuck / 'next' / 'dataset_vol01.zip'
        os_file.write_bytes(b'os-locked')
        if os.name == 'nt':
            handle = os_file.open('rb')
            self.addCleanup(handle.close)
        elif os.geteuid() != 0:
            os.chmod(os_stuck / 'next', 0o500)
            os.chmod(os_stuck, 0o500)
            self.addCleanup(os.chmod, os_stuck / 'next', 0o700)
            self.addCleanup(os.chmod, os_stuck, 0o700)
        else:
            return
        with self.assertLogs(publication.logger, level='WARNING') as captured_os:
            self.export(self.old)
        self.assertTrue(os_stuck.exists())
        self.assertEqual(1, len(captured_os.records))
        os_message = captured_os.records[0].getMessage()
        self.assertNotIn('\n', os_message)
        self.assertNotIn(str(self.root), os_message)
        self.assertNotIn(os_stuck.name, os_message)
        with zipfile.ZipFile(self.root / 'dataset_vol01.zip') as archive:
            self.assertEqual('Old0', json.loads(archive.read('metadata.jsonl'))['text'])

    def test_managed_batch_uses_exact_manifest_while_legacy_prefixes_hold_actual_archive_leases(self):
        own = sorted(str(self.root / name) for name in self.before if name.endswith('.zip'))
        other = self.root / 'dataset_aux.zip'
        with zipfile.ZipFile(other, 'w') as archive:
            archive.writestr('metadata.jsonl', '{"audio_filepath":"train/aux.wav","text":"Auxiliary"}\n')
            archive.writestr('train/aux.wav', (self.work / 'sample_0000.wav').read_bytes())
        raw = other.read_bytes()
        audio = self.root / 'book.wav'
        audio.write_bytes(b'bounded source identity')
        source = batch.get_source_identity(str(audio))
        with publication.ensure_zip_archive_readable(other):
            with self.subTest(consumer='list'):
                self.assertEqual(own, batch.get_output_volumes(str(self.output)))
            with self.subTest(consumer='state'):
                self.assertEqual(own, sorted(batch.get_volume_state(str(self.output))))
            with self.subTest(consumer='receipt'):
                result = batch.ensure_completed_volume_receipt(str(audio), str(self.output), {}, source, None, None)
                self.assertEqual(own, result)
                self.assertEqual(own, json.loads(Path(str(self.output) + '.complete.json').read_text())['volumes'])
            with self.subTest(consumer='resume'):
                batch.save_batch_receipt(str(self.output) + '.complete.json', {
                    'source': source, 'volumes': [own[0], str(other)]})
                self.assertEqual([], batch.get_completed_volumes(str(audio), str(self.output)))
        self.assertEqual(raw, other.read_bytes())
        Path(str(self.output) + '.volumes.json').unlink()
        with publication.ensure_zip_archive_readable(other):
            with self.assertRaisesRegex(publication.ZipPublicationError, 'busy'):
                batch.get_output_volumes(str(self.output))
        self.assertEqual(sorted(own + [str(other)]), batch.get_output_volumes(str(self.output)))

    def test_recovery_validates_all_evidence_before_any_mutation(self):
        self.run_recovery_faults(('edited', 'missing', 'malformed', 'duplicate'))

    @skip_unless_symlink
    def test_recovery_rejects_symlink_evidence_before_any_mutation(self):
        self.run_recovery_faults(('symlink',))

    def run_recovery_faults(self, faults):
        for fault in faults:
            with self.subTest(fault=fault):
                self.crash()
                journal = Path(str(self.output) + publication.JOURNAL_SUFFIX)
                document = json.loads(journal.read_text())
                workspace = self.root / document['workspace']
                target = workspace / 'previous' / 'dataset_vol02.zip'
                if fault == 'edited':
                    target.write_bytes(target.read_bytes() + b'edited')
                elif fault == 'missing':
                    target.unlink()
                elif fault == 'symlink':
                    target.unlink()
                    target.symlink_to(self.root / 'dataset_vol01.zip')
                elif fault == 'malformed':
                    journal.write_text('{"version":99}')
                else:
                    (workspace / 'next' / 'dataset_vol01.zip').write_bytes((self.root / 'dataset_vol01.zip').read_bytes())
                before = self.evidence()
                with self.assertRaises(publication.ZipPublicationError):
                    publication.ensure_recovered_zip_family(self.output)
                self.assertEqual(before, self.evidence())
                # Restore bounded fixture evidence only to prepare the next case.
                for name, raw in self.before.items():
                    (self.root / name).write_bytes(raw)
                import shutil
                shutil.rmtree(workspace)
                journal.unlink()

    def test_committed_cleanup_interruption_keeps_complete_new_set_fenced_until_retirement(self):
        self.crash('cleanup')
        after = self.family_bytes()
        self.assertNotEqual(self.before, after)
        for name in ('dataset_vol01.zip', 'dataset_vol02.zip'):
            with zipfile.ZipFile(self.root / name) as archive:
                self.assertIn('New', archive.read('metadata.jsonl').decode())
        with self.assertRaises(publication.ZipPublicationError):
            with publication.ensure_zip_family_readable(self.output):
                pass
        publication.ensure_recovered_zip_family(self.output)
        self.assertEqual(after, self.family_bytes())
        self.assertFalse(list(self.root.glob('*' + publication.JOURNAL_SUFFIX)))

    def test_partial_committed_cleanup_error_preserves_new_set_and_retires_on_retry(self):
        import shutil
        remove = shutil.rmtree
        hit = []
        def fail(path, *args, **kwargs):
            if Path(path).name.startswith('.dataset.zip.volumes-stage-') and not hit:
                hit.append(True)
                (Path(path) / 'previous' / 'dataset_vol01.zip').unlink()
                raise OSError('cleanup interrupted')
            return remove(path, *args, **kwargs)
        with patch.object(publication.shutil, 'rmtree', side_effect=fail):
            with self.assertRaisesRegex(publication.ZipPublicationError, 'committed; cleanup recovery'):
                self.export(self.new)
        after = self.family_bytes()
        self.assertNotEqual(self.before, after)
        with self.assertRaises(publication.ZipPublicationError):
            batch.get_output_volumes(str(self.output))
        publication.ensure_recovered_zip_family(self.output)
        self.assertEqual(after, self.family_bytes())
        self.assertFalse(list(self.root.glob('*' + publication.JOURNAL_SUFFIX)))

    def test_other_managed_family_and_symlink_cannot_be_replaced(self):
        with self.assertRaisesRegex(publication.ZipPublicationError, 'owned by another'):
            with publication.apply_zip_volume_set(self.root / 'dataset_vol01.zip', ['dataset_vol01.zip']):
                self.fail('Must refuse before staging or modifying another manifest family')
        self.assert_old()

    @skip_unless_symlink
    def test_symlink_cannot_be_replaced(self):
        target = self.root / 'dataset_vol02.zip'
        target.unlink()
        target.symlink_to(self.root / 'dataset_vol01.zip')
        before = self.evidence()
        with self.assertRaisesRegex(publication.ZipPublicationError, 'regular file'):
            self.export(self.new)
        self.assertEqual(before, self.evidence())

    def test_failed_rollback_retains_fence_and_later_recovery_restores_old_bytes(self):
        replace = os.replace
        def fail(source, destination, *args, **kwargs):
            if str(destination).endswith('.volumes.json') or Path(source).parent.name == 'previous':
                raise OSError('publication and rollback unavailable')
            return replace(source, destination, *args, **kwargs)
        with patch.object(os, 'replace', side_effect=fail):
            with self.assertRaisesRegex(publication.ZipPublicationError, 'evidence retained'):
                self.export(self.new)
        with self.assertRaises(publication.ZipPublicationError):
            batch.get_volume_state(str(self.output))
        publication.ensure_recovered_zip_family(self.output)
        self.assert_old()

    def test_unchanged_names_publish_new_metadata_and_preserve_unrelated_outputs(self):
        other = self.root / 'unrelated.zip'
        other.write_bytes(b'unrelated preserved')
        other_manifest = Path(str(other) + '.volumes.json')
        other_manifest.write_bytes(b'unrelated malformed evidence')
        self.export(self.new)
        self.assertEqual(b'unrelated preserved', other.read_bytes())
        self.assertEqual(b'unrelated malformed evidence', other_manifest.read_bytes())
        for i in range(2):
            with zipfile.ZipFile(self.root / f'dataset_vol{i+1:02d}.zip') as archive:
                row = json.loads(archive.read('metadata.jsonl'))
                self.assertEqual(f'New{i}', row['text'])
                self.assertEqual(f'train/sample_{i:04d}.wav', row['audio_filepath'])
        self.assertEqual(['dataset_vol01.zip', 'dataset_vol02.zip'],
                         json.loads(Path(str(self.output) + '.volumes.json').read_text())['volumes'])
        self.assertEqual(2, len(batch.get_output_volumes(str(self.output))))
        self.assertEqual(2, len(corpus.get_dataset_identity(self.output)['volumes']))

    def test_actual_http_fence_and_file_response_stream_ownership(self):
        app = FastAPI()
        app.include_router(routes.router)
        with patch.object(routes, 'PREPARER_OUTPUT_DIR', str(self.root)), TestClient(app) as client:
            name = 'dataset_vol01.zip'
            self.assertEqual(self.before[name], client.get('/api/preparer/download/' + name).content)
            async def drain():
                response = await routes.preparer_download(name)
                reached, release = asyncio.Event(), asyncio.Event()
                chunks = []
                async def send(message):
                    if message['type'] == 'http.response.body':
                        chunks.append(message.get('body', b''))
                        reached.set()
                        await release.wait()
                async def receive():
                    # A connected client sends nothing. Starlette 1.11 listens for it to leave.
                    await asyncio.Event().wait()
                pending = asyncio.create_task(response({'type': 'http', 'method': 'GET', 'headers': []}, receive, send))
                await asyncio.wait_for(reached.wait(), 3)
                try:
                    with self.assertRaisesRegex(publication.ZipPublicationError, 'busy'):
                        self.export(self.new)
                    self.assertEqual(self.before, self.family_bytes())
                finally:
                    release.set()
                    await asyncio.wait_for(pending, 3)
                self.assertEqual(self.before[name], b''.join(chunks))
            asyncio.run(drain())
            self.crash()
            other = self.root / 'unrelated.ZIP'
            other.write_bytes(b'other readable')
            self.assertEqual(['unrelated.ZIP'], [row['filename'] for row in client.get('/api/preparer/list').json()['files']])
            for name in ('dataset_vol01.zip', 'dataset_vol02.zip'):
                self.assertEqual(409, client.get('/api/preparer/download/' + name).status_code)
            self.assertEqual(b'other readable', client.get('/api/preparer/download/unrelated.ZIP').content)

    def test_actual_training_collection_and_extraction_refuse_pending_or_changed_generation(self):
        snapshots = publication.get_zip_directory_snapshot(self.root)
        source = str(self.root / 'dataset_vol01.zip')
        destination = self.root / 'extracted'
        destination.mkdir()
        (destination / 'prior.txt').write_bytes(b'prior extracted dataset')
        self.crash()
        with self.assertRaises(publication.ZipPublicationError):
            publication.get_zip_directory_snapshot(self.root)
        with self.assertRaises(publication.ZipPublicationError):
            training.extract_zip(source, str(destination), expected=snapshots[source])
        self.assertEqual(b'prior extracted dataset', (destination / 'prior.txt').read_bytes())
        publication.ensure_recovered_zip_family(self.output)
        training.extract_zip(source, str(destination), expected=snapshots[source])
        self.assertIn('Old0', (destination / 'metadata.jsonl').read_text())
        report = training.get_batch_archive_preflight(list(snapshots))
        self.assertEqual([], report['errors'])
        self.assertEqual([1, 1], [row['sample_count'] for row in report['datasets']])
        self.export(self.new)
        old_extraction = {path.name: path.read_bytes() for path in destination.rglob('*') if path.is_file()}
        with self.assertRaisesRegex(publication.ZipPublicationError, 'changed since collection'):
            training.extract_zip(source, str(destination), expected=snapshots[source])
        self.assertEqual(old_extraction, {path.name: path.read_bytes() for path in destination.rglob('*') if path.is_file()})
        fresh = publication.get_zip_directory_snapshot(self.root)
        training.extract_zip(source, str(destination), expected=fresh[source])
        self.assertIn('New0', (destination / 'metadata.jsonl').read_text())

    def test_native_lock_retirement_closes_all_handles_after_unlock_error(self):
        release = publication.release_exclusive_file_lock
        hit = []
        def fail(descriptor):
            release(descriptor)
            if not hit:
                hit.append(descriptor)
                raise OSError('controlled unlock error')
        with patch.object(publication, 'release_exclusive_file_lock', side_effect=fail):
            with self.assertRaisesRegex(OSError, 'unlock error'):
                with publication.ensure_zip_family_readable(self.output):
                    pass
        with publication.ensure_zip_family_readable(self.output) as snapshot:
            self.assertEqual(2, len(snapshot['files']))

    def test_actual_dedup_refuses_stable_pending_mixed_family_before_model_or_cache_reads(self):
        from tests.test_voice_dedup_source_cache import VoiceDedupSourceCacheTests
        from contextlib import redirect_stdout
        import io
        import shutil
        fixture = VoiceDedupSourceCacheTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        for path in fixture.narrator.iterdir():
            path.unlink()
        for path in self.root.iterdir():
            if path.name.startswith('dataset') and path.suffix == '.zip' or path.name.endswith('.volumes.json'):
                shutil.copy2(path, fixture.narrator / path.name)
        original_output = self.output
        self.output = fixture.narrator / 'dataset.zip'
        try:
            self.crash('backup')
            document = json.loads(Path(str(self.output) + publication.JOURNAL_SUFFIX).read_text())
            workspace = fixture.narrator / document['workspace']
            os.replace(workspace / 'next/dataset_vol01.zip', fixture.narrator / 'dataset_vol01.zip')
            texts = []
            for name in ('dataset_vol01.zip', 'dataset_vol02.zip'):
                with zipfile.ZipFile(fixture.narrator / name) as archive:
                    texts.append(json.loads(archive.read('metadata.jsonl'))['text'])
            self.assertEqual(['New0', 'Old1'], texts, 'Reader fixture must actually be a stable mixed family')
            before = {path.name: path.read_bytes() for path in fixture.narrator.iterdir()
                      if path.suffix == '.zip' or path.name.endswith('.volumes.json')}
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(publication.ZipPublicationError, 'recovery'):
                fixture.ns['run_dedup'](fixture.ns['fixture_model'], 'cpu', fixture.zips, fixture.output)
            fixture.ns['extract_embedding'].assert_not_called()
            self.assertFalse(fixture.cache.exists())
            self.assertFalse(list((fixture.zips / '_deduped').glob('*.zip')))
            self.assertEqual(before, {path.name: path.read_bytes() for path in fixture.narrator.iterdir()
                                     if path.suffix == '.zip' or path.name.endswith('.volumes.json')})
            publication.ensure_recovered_zip_family(self.output)
        finally:
            self.output = original_output

    def test_actual_unique_dedup_preserves_legacy_renamed_archive_bytes_and_cached_provider(self):
        from tests.test_voice_dedup_source_cache import VoiceDedupSourceCacheTests
        fixture = VoiceDedupSourceCacheTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        renamed = fixture.zip.with_suffix('.legacy')
        fixture.zip.rename(renamed)
        raw = renamed.read_bytes()
        fixture.run_dedup()
        outputs = list((fixture.zips / '_deduped').iterdir())
        self.assertEqual(1, len(outputs))
        self.assertEqual(raw, outputs[0].read_bytes())
        original_cache = fixture.cache.read_bytes()
        fixture.run_dedup()
        self.assertEqual(1, fixture.ns['extract_embedding'].call_count)
        self.assertEqual(original_cache, fixture.cache.read_bytes())
        self.assertEqual(raw, outputs[0].read_bytes())

    def test_actual_merge_admits_same_and_multiple_families_without_nested_locks(self):
        from voice_dataset_merge import merge_voice_datasets, get_source_records
        paths = [self.root / 'dataset_vol02.zip', self.root / 'dataset_vol01.zip']
        expected = publication.get_zip_directory_snapshot(self.root)
        destination = self.root / 'merged.zip'
        self.assertEqual('merged', merge_voice_datasets(paths, destination, expected_inputs=expected)['status'])
        self.assertEqual(2, len(get_source_records(paths)))
        self.assertEqual('reused', merge_voice_datasets(list(reversed(paths)), destination, expected_inputs=expected)['status'])
        with zipfile.ZipFile(destination) as archive:
            self.assertEqual(['Old0', 'Old1'], [json.loads(row)['text'] for row in
                                              archive.read('metadata.jsonl').decode().splitlines()])
        other = self.root / 'other.legacy'
        with zipfile.ZipFile(other, 'w') as archive:
            archive.writestr('train/other.wav', (self.work / 'sample_0000.wav').read_bytes())
            archive.writestr('metadata.jsonl', '{"audio_filepath":"train/other.wav","text":"Old0"}\n')
        self.assertEqual('merged', merge_voice_datasets([other, paths[1]], self.root / 'combined.zip')['status'])
        with self.assertRaises(FileNotFoundError):
            get_source_records([self.root / 'missing.zip'])
        before = self.family_bytes()
        with self.assertRaisesRegex(publication.ZipPublicationError, 'source ZIP family'):
            merge_voice_datasets(paths, self.output)
        self.assertEqual(before, self.family_bytes())
        old_destination = destination.read_bytes()
        self.export(self.new)
        with self.assertRaisesRegex(publication.ZipPublicationError, 'changed since collection'):
            merge_voice_datasets(paths, destination, expected_inputs=expected)
        self.assertEqual(old_destination, destination.read_bytes())

    def test_actual_merge_and_source_collector_refuse_pending_family_before_reuse_or_output_write(self):
        from voice_dataset_merge import merge_voice_datasets, get_source_records
        paths = [self.root / 'dataset_vol01.zip', self.root / 'dataset_vol02.zip']
        destination = self.root / 'merged.zip'
        merge_voice_datasets(paths, destination)
        before = destination.read_bytes()
        self.crash('backup')
        document = json.loads(Path(str(self.output) + publication.JOURNAL_SUFFIX).read_text())
        workspace = self.root / document['workspace']
        os.replace(workspace / 'next/dataset_vol01.zip', self.root / 'dataset_vol01.zip')
        with self.assertRaisesRegex(publication.ZipPublicationError, 'recovery'):
            get_source_records(paths)
        with self.assertRaisesRegex(publication.ZipPublicationError, 'recovery'):
            merge_voice_datasets(paths, destination)
        self.assertEqual(before, destination.read_bytes())
        self.assertFalse(list(self.root.glob('.merged.zip.*.tmp')))

    def test_actual_confirmed_dedup_merge_uses_the_captured_native_family(self):
        from tests.test_voice_dedup_source_cache import VoiceDedupSourceCacheTests
        from voice_clustering import cluster_voices, load_cluster_overrides
        from voice_dataset_merge import merge_voice_datasets
        from types import SimpleNamespace
        from unittest.mock import Mock
        import librosa
        fixture = VoiceDedupSourceCacheTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.ns.update(librosa=librosa, cluster_voices=cluster_voices,
                          load_cluster_overrides=load_cluster_overrides,
                          merge_voice_datasets=merge_voice_datasets)
        fixture.ns['plt'] = SimpleNamespace(subplots=Mock(return_value=(Mock(), Mock())),
            tight_layout=Mock(), savefig=Mock(), close=Mock())
        fixture.ns['sns'] = SimpleNamespace(heatmap=Mock())
        fixture.ns['tqdm'].write = Mock()
        fixture.zip.unlink()
        for name, raw in self.before.items():
            (fixture.narrator / name).write_bytes(raw)
        fixture.run_dedup()
        self.assertEqual(2, fixture.ns['extract_embedding'].call_count)
        outputs = list((fixture.zips / '_deduped').glob('*.zip'))
        self.assertEqual(1, len(outputs))
        with zipfile.ZipFile(outputs[0]) as archive:
            self.assertEqual(2, len(archive.read('metadata.jsonl').decode().splitlines()))
        original_cache = fixture.cache.read_bytes()
        fixture.run_dedup()
        self.assertEqual(2, fixture.ns['extract_embedding'].call_count)
        self.assertEqual(original_cache, fixture.cache.read_bytes())

    def test_actual_training_main_refuses_stale_preflight_list_before_adapter_claim(self):
        def preflight(*args):
            self.export(self.new)
            return {'datasets': [], 'errors': []}
        argv = ['batch', '--zips_dir', str(self.root), '--models_dir', str(self.root / 'models'),
                '--datasets_dir', str(self.root / 'datasets'), '--manifest', str(self.root / 'models/manifest.json'),
                '--device', 'cpu']
        with patch.object(sys, 'argv', argv), patch.object(training, 'load_manifest', return_value=[]), \
             patch.object(training, 'get_selected_interpreter_preflight', side_effect=preflight), \
             patch.object(training, 'get_batch_output_preflight', return_value=[]), \
             patch.object(training, 'acquire_batch_registration_lease') as lease, \
             patch.object(training, 'train_one') as train:
            self.assertEqual(1, training.main())
        lease.assert_not_called()
        train.assert_not_called()
        self.assertFalse((self.root / 'models').exists())

    def test_staged_progress_rechecks_full_scratch_and_stops_actual_child_before_publication(self):
        from subprocess_ownership import start_owned_subprocess
        from tests.batch_mock_support import adapt_owner_fixture
        adapt_owner_fixture(self)
        audio = self.root / 'book.wav'
        audio.write_bytes(b'bounded synthetic source')
        processor = batch.BatchProcessor('fixture.gguf')
        processor.audio_durations[str(audio)] = 3600
        processor.output_bytes_per_second = 2 * 1024 ** 3 / 3600
        code = 'import time\nprint("Volume 1 staged: fixture (staged_bytes=805306368)",flush=True)\ntime.sleep(30)\n'
        children = []
        def launch(*args, **kwargs):
            process = start_owned_subprocess([sys.executable, '-u', '-c', code], **kwargs)
            children.append(process)
            return process
        try:
            with patch.object(batch, 'get_output_name', return_value=str(self.output)), \
                 patch.object(batch, 'get_disk_probe_path', return_value=str(self.root)), \
                 patch.object(batch, 'check_disk_space', side_effect=[True, False]) as disk, \
                 patch.object(batch, 'start_owned_subprocess', side_effect=launch):
                processor.process_file(str(audio), 1, 1)
            scratch = 0.75 + 3600 * (208000 + 32000) / 1024 ** 3
            self.assertEqual([2 + scratch, 1.25 + scratch],
                             [call.kwargs['required_gb_per_file'] for call in disk.call_args_list])
            self.assertIsNotNone(children[0].poll())
            self.assertNotEqual(0, children[0].returncode)
            self.assertTrue(processor.disk_refused)
            self.assertEqual([], processor.results['succeeded'])
            self.assertFalse(Path(str(self.output) + '.complete.json').exists())
            self.assertEqual(self.before, self.family_bytes())
        finally:
            for child in children:
                if child.poll() is None:
                    child.kill()
                child.wait()


class OrphanStageCleanupPropertyTests(unittest.TestCase):
    @given(
        stem=st.text(alphabet='abcABC01_+-', min_size=1, max_size=8),
        leading_dot=st.booleans(),
        flip_case=st.booleans(),
        suffix=st.text(alphabet='abcABC01_.-', min_size=0, max_size=10).filter(lambda s: not s.endswith('.')),
        shape=st.sampled_from(('empty_prev', 'prev_only', 'file_in_prev', 'no_prev', 'extra_child', 'subdir_in_next')),
    )
    @example(stem='book', leading_dot=True, flip_case=False, suffix='2a2nn5_3', shape='empty_prev')
    @example(stem='book', leading_dot=False, flip_case=False, suffix='x.zip', shape='empty_prev')
    @example(stem='book', leading_dot=True, flip_case=False, suffix='x.zip', shape='empty_prev')
    @example(stem='book', leading_dot=True, flip_case=True, suffix='abc', shape='empty_prev')
    @example(stem='book', leading_dot=True, flip_case=False, suffix='abc', shape='file_in_prev')
    @example(stem='book', leading_dot=True, flip_case=False, suffix='abc', shape='extra_child')
    def test_only_exact_empty_previous_stage_folders_are_removed(
        self, stem, leading_dot, flip_case, suffix, shape
    ):
        output_name = f'{stem}.zip'
        dir_stem = stem.swapcase() if flip_case else stem
        candidate_name = f'{"." if leading_dot else ""}{dir_stem}.zip.volumes-stage-{suffix}'
        exact_name = (
            leading_dot
            and dir_stem == stem
            and re.fullmatch(r'[a-zA-Z0-9_]+', suffix) is not None
        )
        should_remove = exact_name and shape in ('empty_prev', 'prev_only')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            folder = root / candidate_name
            if shape == 'empty_prev':
                (folder / 'previous').mkdir(parents=True)
                (folder / 'next').mkdir()
                (folder / 'next' / 'part.zip').write_bytes(b'half')
            elif shape == 'prev_only':
                (folder / 'previous').mkdir(parents=True)
            elif shape == 'file_in_prev':
                (folder / 'previous').mkdir(parents=True)
                (folder / 'previous' / 'old.zip').write_bytes(b'old')
            elif shape == 'no_prev':
                (folder / 'next').mkdir(parents=True)
                (folder / 'next' / 'part.zip').write_bytes(b'half')
            elif shape == 'extra_child':
                (folder / 'previous').mkdir(parents=True)
                (folder / 'notes.txt').write_bytes(b'extra')
            else:
                (folder / 'previous').mkdir(parents=True)
                (folder / 'next' / 'sub').mkdir(parents=True)
                (folder / 'next' / 'sub' / 'keep.txt').write_bytes(b'sub')
            before = {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob('*') if p.is_file()}
            publication.ensure_recovered_zip_family(root / output_name)
            if should_remove:
                self.assertFalse(folder.exists(), f'Expected {candidate_name} ({shape}) to be removed')
            else:
                self.assertTrue(folder.exists(), f'Expected {candidate_name} ({shape}) to stay')
                after = {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob('*') if p.is_file()}
                self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
