"""Make a Windows junction for a test, or a stand-in for one on other systems.

`mklink /J` makes a junction without administrator rights. Windows describes it
as a folder with the reparse attribute, so `os.path.islink()` says no. Elsewhere
a symlink takes its place, and `os.lstat()` describes that link the same way.
"""
import os
from pathlib import Path
import stat
import subprocess
import sys
from unittest.mock import patch

_JUNCTION_TAG = 0xA0000003
_real_lstat = os.lstat


class ReparseInfo:
    """What Windows reports for a folder with a reparse point, such as a junction."""

    def __init__(self, info, tag=_JUNCTION_TAG):
        self._info = info
        self.st_mode = stat.S_IFDIR | 0o777
        self.st_file_attributes = stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT
        self.st_reparse_tag = tag

    def __getattr__(self, name):
        return getattr(self._info, name)


class JunctionMaker:
    """Call it with a new link and its target folder. The test's cleanup ends the stand-in."""

    def __init__(self, test):
        self._stand_ins = set()
        if sys.platform != 'win32':
            for change in (patch.object(os, 'lstat', self._lstat),
                           patch.object(Path, 'lstat', lambda path: os.lstat(path)),
                           patch.object(Path, 'is_symlink', lambda path: os.path.islink(path))):
                change.start()
                test.addCleanup(change.stop)

    def _lstat(self, path, **options):
        info = _real_lstat(path, **options)
        if sys._getframe(1).f_code.co_name in ('realpath', '_joinrealpath'):
            return info  # realpath() follows a junction on Windows too.
        if stat.S_ISLNK(info.st_mode) and (info.st_dev, info.st_ino) in self._stand_ins:
            return ReparseInfo(info)
        return info

    def __call__(self, link, target):
        link, target = Path(link), Path(target)
        if sys.platform == 'win32':
            made = subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(target)],
                                  capture_output=True, encoding='utf-8', errors='replace')
            if made.returncode != 0:
                raise AssertionError(f'mklink /J failed: {made.stdout}{made.stderr}')
        else:
            link.symlink_to(target, target_is_directory=True)
            info = _real_lstat(link)
            self._stand_ins.add((info.st_dev, info.st_ino))
        if os.path.islink(link) or link.is_symlink() or not link.is_dir():
            raise AssertionError('The link does not look like a junction.')
        return link


def get_files(folder):
    """-> {relative name: bytes} of a real folder."""
    return {path.relative_to(folder).as_posix(): path.read_bytes()
            for path in sorted(Path(folder).rglob('*')) if path.is_file()}
