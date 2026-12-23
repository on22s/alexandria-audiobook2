"""Real junctions, made with `mklink /J`, on real Windows (#3807).

`test_junction_guards.py` runs on every system, with a stand-in outside Windows.
These checks need the real thing: what Python and Windows say about a junction,
and which files the old check `os.path.islink()` lost.
"""
import sys

if sys.platform != 'win32':
    print('Native Windows checks of junctions require Windows; nothing was verified.', file=sys.stderr)
    raise SystemExit(2)

import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import alexandria_run_manifest as run_manifest
import direct_path_admission as admission
import link_check
import tight_selection
from tests.junction_support import get_files
from tests.test_evaluation_directory_containment import evaluation
from tests.test_junction_guards import USER_FILES, JunctionCase


class NativeWindowsJunctionTests(JunctionCase):
    def test_only_the_shared_check_sees_a_real_junction(self):
        user = self.make_folder('user')
        link = self.make_junction(self.root / 'link', user)
        self.assertFalse(os.path.islink(link))
        self.assertFalse(link.is_symlink())
        self.assertTrue(link_check.is_link_or_junction(link))
        self.assertFalse(link_check.is_link_or_junction(user))
        self.assertTrue(admission.is_plain_path(user / 'notes.txt'))
        self.assertFalse(admission.is_plain_path(link / 'notes.txt'))
        with self.assertRaises(OSError):
            shutil.rmtree(link)
        os.unlink(link)
        self.assertFalse(os.path.lexists(link))
        self.assertEqual(USER_FILES, get_files(user))

    def test_the_old_check_lost_a_finished_dataset(self):
        files = {'metadata.jsonl': b'{}', 'sample_0001.wav': b'speech'}
        dataset = self.make_folder('finished', files)
        work = self.make_junction(self.root / 'dataset_temp', dataset)
        self.assert_refused('junction', run_manifest.RunStateError,
                            run_manifest.ensure_run_manifest, work, {}, fresh=True)
        self.assertEqual(files, get_files(dataset))
        with patch.object(run_manifest, 'is_link_or_junction', os.path.islink):
            run_manifest.ensure_run_manifest(work, {}, fresh=True)
        self.assertEqual({'.run_manifest.json'}, set(get_files(dataset)))

    def test_a_work_folder_on_another_drive_keeps_its_junction(self):
        drive = self.make_folder('drive', {})
        work = self.make_junction(self.root / 'dataset_temp', drive)
        for _book in range(2):
            run_manifest.ensure_run_manifest(work, {}, fresh=True)
            (work / 'sample_0001.wav').write_bytes(b'speech')
            self.assertEqual({'.run_manifest.json', 'sample_0001.wav'}, set(get_files(drive)))
            run_manifest.cleanup_run_artifacts(work, {})
            self.assertEqual({}, get_files(drive))
            self.assertTrue(link_check.is_link_or_junction(work))

    def test_a_file_in_use_does_not_stop_the_next_run_on_another_drive(self):
        drive = self.make_folder('drive', {})
        work = self.make_junction(self.root / 'dataset_temp', drive)
        run_manifest.ensure_run_manifest(work, {}, fresh=True)
        (work / 'sample_0001.wav').write_bytes(b'speech')
        with open(work / 'sample_0001.wav', 'rb'), self.assertRaises(PermissionError):
            run_manifest.cleanup_run_artifacts(work, {})
        run_manifest.ensure_run_manifest(work, {}, fresh=True)
        self.assertEqual({'.run_manifest.json'}, set(get_files(drive)))

    def test_the_old_check_lost_the_best_candidate(self):
        adapter = self.make_folder('adapter', {'candidates/epoch_003/weights': b'best'})
        best = adapter / 'candidates/epoch_003'
        self.make_junction(adapter / 'candidates/epoch_002', best)
        names = ['epoch_002', 'epoch_003']
        self.assert_refused('junction', ValueError, evaluation.cleanup_candidates, str(adapter), 'epoch_003', names)
        self.assertEqual({'weights': b'best'}, get_files(best))
        with patch.object(evaluation, 'is_link_or_junction', os.path.islink):
            evaluation.cleanup_candidates(str(adapter), 'epoch_003', names)
        self.assertFalse(best.exists())

    def test_a_failed_training_stays_out_of_a_junction(self):
        user = self.make_folder('user')
        adapter = self.make_folder('adapter', {'config.json': b'{}'})
        before = tight_selection._snapshot_adapter_entries(adapter)
        self.make_junction(adapter / 'linked', user)
        # os.walk() goes through the junction, so the old cleanup found these files and deleted them.
        walked = [name for _folder, _names, files in os.walk(adapter, topdown=False, followlinks=False)
                  for name in files]
        self.assertIn('notes.txt', walked)
        tight_selection._cleanup_new_adapter_entries(adapter, before)
        self.assertEqual(USER_FILES, get_files(user))
        self.assertEqual({'config.json': b'{}'}, get_files(adapter))
        self.assertFalse(os.path.lexists(adapter / 'linked'))


NATIVE_TEST_COUNT = 6


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(NativeWindowsJunctionTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if (result.wasSuccessful() and result.testsRun == NATIVE_TEST_COUNT
                 and not result.skipped) else 1


if __name__ == '__main__':
    raise SystemExit(main())
