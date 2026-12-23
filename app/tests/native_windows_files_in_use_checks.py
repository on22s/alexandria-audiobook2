"""Files that another program has open, and read-only files, on real Windows (#3836 to #3840).

Linux discovery never skips these checks. The portable ones are in
`test_files_in_use.py` and `test_windows_read_only_file.py`, and run on Windows too.
"""
import sys

if sys.platform != 'win32':
    print('Native Windows checks of files in use require Windows; nothing was verified.', file=sys.stderr)
    raise SystemExit(2)

import ctypes
import stat
import unittest
from unittest.mock import patch

import windows_export_staging_directory as windows
import windows_read_only_file as read_only
from tests import test_files_in_use as app_cases
from tests import test_windows_read_only_file as delete_cases
from tests.test_files_in_use import hold_open, set_read_only


class NativeWindowsBookTests(app_cases.ReadOnlyBookTests):
    def test_the_replaced_book_is_writable(self):
        self.save('Writable', 'The old text.')
        set_read_only(self.get_book('Writable'))
        self.save('Writable', 'The new text.')
        self.assertTrue(self.get_book('Writable').stat().st_mode & stat.S_IWRITE)

    def test_a_save_over_an_open_book_changes_nothing_and_says_why(self):
        self.save('Open', 'The old text.')
        with hold_open(self.get_book('Open')):
            body = self.save('Open', 'The new text.', 409)
            self.assert_refused(body, 'error.file.in_use')
            self.assertIn('Open.json', body['detail'])
            self.assert_saved('Open', 'The old text.')
            self.assert_library_works('Open')
        self.save('Open', 'The new text.')
        self.assert_saved('Open', 'The new text.')


class NativeWindowsMergeTests(app_cases.MergeStatusTests):
    def test_a_merge_over_an_open_result_says_which_file_is_open(self):
        self.assertEqual('done', self.merge()['status'])
        before = self.result.read_bytes()
        for share in (0, 1):
            with self.subTest(share=share), hold_open(self.result, share=share):
                self.assert_failed(self.merge(), 'Another program has cloned_audiobook.mp3 open. '
                                   'Close that program, then try again.')
            self.assertEqual(before, self.result.read_bytes())
        self.assertEqual('done', self.merge()['status'])


class OldWindows:
    """The real API without the request that only newer systems know."""

    def __init__(self):
        self.api, self.requests = windows._api(), []

    def __getattr__(self, name):
        return getattr(self.api, name)

    def SetFileInformationByHandle(self, handle, kind, buffer, size):
        self.requests.append(kind)
        if kind == 21:
            ctypes.set_last_error(87)
            return 0
        return self.api.SetFileInformationByHandle(handle, kind, buffer, size)


class NativeWindowsDeleteTests(delete_cases.ReadOnlyBackupTests):
    def test_the_fallback_deletes_through_real_handles(self):
        api = OldWindows()
        with patch.object(windows, '_api', return_value=api):
            read_only.unlink_read_only_file(self.backup)
        self.assertEqual([4, 21, 4], api.requests)
        self.assertFalse(self.backup.exists())


NATIVE_TEST_COUNT = 4


def main():
    # Only the tests of these classes: the inherited ones run in their own modules.
    suite = unittest.TestSuite(
        case(name) for case in (NativeWindowsBookTests, NativeWindowsMergeTests, NativeWindowsDeleteTests)
        for name in vars(case) if name.startswith('test_'))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if (result.wasSuccessful() and result.testsRun == NATIVE_TEST_COUNT
                 and not result.skipped) else 1


if __name__ == '__main__':
    raise SystemExit(main())
