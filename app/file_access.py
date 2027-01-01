"""Say why the system refused a file: in use, read-only, not allowed or path too long.

Windows refuses to rename or delete a file that another program has open, and a
file with the read-only flag. Both arrive as the same `PermissionError`, whose
text holds the full local path. Every place that must tell the user asks here,
so the same failure gets the same sentence and no message shows a local path
(#3836 to #3840).
"""
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
import errno
import ntpath
import os
import sys
import time

from review_startup import get_path_free_text, get_safe_error
from windows_read_only_file import is_windows_read_only

IN_USE, READ_ONLY, DENIED, PATH_TOO_LONG = 'in_use', 'read_only', 'denied', 'path_too_long'

# Sharing violation, lock violation, and a file that a program has mapped.
_IN_USE_ERRORS = (32, 33, 1224)
_WINERROR_PATH_NOT_FOUND = 3
_WINERROR_NAME_TOO_LONG = 206
# A Windows path has at most 259 characters, a new folder 247, unless the
# system setting for long paths is on.
_MAX_WINDOWS_PATH = 259
_MAX_WINDOWS_FOLDER = 247
# Linux and macOS count bytes, and limit one name as well as the whole path.
_MAX_POSIX_PATH = 4095 if sys.platform.startswith('linux') else 1023
_MAX_POSIX_NAME = 255
# The longest name of a fixed length that the app makes in the data folder:
# annotated_script.json.generation_checkpoint.json.parts-<32 digits>/.tmp_<8 characters>.json
# The notes of an advanced persona run have longer names, with two digests of 64.
_LONGEST_DATA_NAME = 106
_MAX_FOLDER_ENTRIES = 1000

# tools/i18n/extract_ui_catalog.py reads the English catalog from this table.
FILE_MESSAGES = {
    'error.file.in_use': 'Another program has {name} open. Close that program, then try again.',
    'error.file.in_use_unnamed': 'Another program has a file open that the app must change. '
                                 'Close that program, then try again.',
    'error.file.read_only': '{name} is read-only. Clear "Read-only" in the properties of the file, then try again.',
    'error.file.denied': 'The system did not let the app change {name}. '
                         'Check the permissions of the file, then try again.',
    'error.file.path_too_long': 'A file that the app must write would have a path of {length} characters. '
                                'This system allows {limit}. Use a shorter name, or move the app to a folder '
                                'with a shorter path.',
    'error.file.path_too_long_unnamed': 'A file name or folder path is too long for this system. Use a shorter '
                                        'name, or move the app to a folder with a shorter path.',
    'error.file.take_copy': 'Alexandria could not copy the finished recording {name}, so it stopped before it '
                            'changed the book. Nothing was lost. Check the disk and its free space, then try '
                            'again. If the same recording fails again, move that file out of the Alexandria '
                            'folder, then try again.',
    'error.file.takes_copy': 'Alexandria could not copy the finished recordings of the open book, so it stopped '
                             'before it changed the book. Nothing was lost. Check the disk and its free space, '
                             'then try again.',
}


@dataclass(frozen=True)
class FileProblem:
    kind: str
    path: str | None = None
    length: int | None = None
    limit: int | None = None

    @property
    def name(self):
        """The file name, for a message. Never the folders."""
        if not self.path:
            return None
        if os.name != 'nt':
            return os.path.basename(os.path.normpath(self.path))
        path = self.path.replace('/', '\\')
        # Normalize extended/device prefixes before normpath (Python 3.10 skips \\?\ and \\.\;
        # Python 3.14 still splits \\.\UNC as a drive) so roots never leak a host or share name.
        if path.upper().startswith(('\\\\?\\UNC\\', '\\\\.\\UNC\\')):
            path = '\\\\' + path[len('\\\\?\\UNC\\'):].lstrip('\\')
        elif path.startswith(('\\\\?\\', '\\\\.\\')):
            _, sep, tail = path[len('\\\\?\\'):].lstrip('\\').partition('\\')
            path = '\\' + tail.lstrip('\\') if sep else '\\'
        if path.startswith('\\\\'):
            _, sep, rest = path.lstrip('\\').partition('\\')
            _, sep2, tail = rest.lstrip('\\').partition('\\') if sep else ('', '', '')
            path = '\\' + tail.lstrip('\\') if sep2 else '\\'
        name = ntpath.basename(ntpath.normpath(path))
        return 'this folder' if name in ('', '.', '..') else name


@dataclass(frozen=True)
class FileRefusal:
    message: str
    key: str
    values: dict = field(default_factory=dict)


class FileAliasError(ValueError):
    """A reader that requires a direct path refused a link or other alias."""


class TakeCopyError(OSError):
    """A finished take could not be copied, so the book must not change (#3956). `take` is its file, if known."""

    def __init__(self, error, take=None):
        self.take = os.path.basename(take) if take else None
        super().__init__(getattr(error, 'errno', None) or errno.EIO, _get_take_copy_refusal(self.take).message)


def _get_take_copy_refusal(name):
    return _get_refusal('error.file.take_copy', name=name) if name else _get_refusal('error.file.takes_copy')


def _get_refusal(key, **values):
    return FileRefusal(FILE_MESSAGES[key].format(**values), key, values)


def _get_winerror(error):
    return getattr(error, 'winerror', None)


def _is_open_elsewhere(path):
    from windows_export_staging_directory import _api, _Handle
    try:
        handle = _Handle(_api(), path, delete=True)
    except OSError as error:
        return _get_winerror(error) in _IN_USE_ERRORS
    handle.close()
    return False


def _find_open_file(path):
    """-> the file that blocks a change of this Windows name, or None.

    An open file inside a folder blocks a rename of the folder, so a folder is
    searched, within a limit.
    """
    if _is_open_elsewhere(path):
        return path
    checked = 0
    for directory, _folders, files in os.walk(path):
        for name in files:
            checked += 1
            if checked > _MAX_FOLDER_ENTRIES:
                return None
            if _is_open_elsewhere(os.path.join(directory, name)):
                return os.path.join(directory, name)
    return None


def are_long_windows_paths_enabled():
    """Whether Windows accepts more than 259 characters from this process."""
    win_dll = getattr(ctypes, 'WinDLL', None)
    if win_dll is None:
        return False
    try:
        return bool(win_dll('ntdll').RtlAreLongPathsEnabled() & 0xFF)
    except (AttributeError, OSError):
        return False


def get_data_folder_warning(folder):
    """-> a sentence for the start of the app if this data folder is too deep, or None.

    Most work still succeeds in such a folder, so this is no refusal (#3839).
    """
    if os.name == 'nt':
        if are_long_windows_paths_enabled():
            return None
        length, limit = len(os.path.abspath(folder)), _MAX_WINDOWS_PATH
    else:
        length, limit = len(os.fsencode(os.path.abspath(folder))), _MAX_POSIX_PATH
    longest = limit - _LONGEST_DATA_NAME - 1
    if length <= longest:
        return None
    return (f'The path of the data folder has {length} characters. Some work can fail when it has '
            f'more than {longest}, because this system allows {limit} characters for the path of a '
            'file. Move the app to a folder with a shorter path.')


def _get_path_excess(path, winerror):
    """-> (length, limit) of a path or name that is longer than the system allows, or None."""
    if os.name == 'nt':
        length = len(os.path.abspath(path))
        limit = _MAX_WINDOWS_FOLDER if winerror == _WINERROR_PATH_NOT_FOUND else _MAX_WINDOWS_PATH
        return (length, limit) if length > limit else None
    name, length = len(os.fsencode(os.path.basename(path))), len(os.fsencode(os.path.abspath(path)))
    if name > _MAX_POSIX_NAME:
        return name, _MAX_POSIX_NAME
    return (length, _MAX_POSIX_PATH) if length > _MAX_POSIX_PATH else None


def _find_too_long_path(error, paths):
    """-> the problem of a path that is too long, or None.

    Windows calls such a path missing, so its length has to tell.
    """
    winerror = _get_winerror(error)
    refused = error.errno == errno.ENAMETOOLONG or winerror == _WINERROR_NAME_TOO_LONG
    if not refused and (os.name != 'nt' or not isinstance(error, FileNotFoundError)
                        or are_long_windows_paths_enabled()):
        return None
    for path in paths:
        excess = _get_path_excess(path, winerror)
        if excess is not None:
            return FileProblem(PATH_TOO_LONG, path, *excess)
    return FileProblem(PATH_TOO_LONG, paths[0] if paths else None) if refused else None


def get_file_problem(error, *paths):
    """-> why the system refused a file, or None for any other failure.

    `paths` are names the failed step worked on, for an error that does not
    name its file.
    """
    if not isinstance(error, OSError):
        return None
    names, cause = (error.filename, error.filename2), error.__cause__
    # ReplaceFileW gives only a number. Its cause, the refusal of os.replace, has the names (#3840).
    # Only a refused replacement names two files, so no other cause lends its name. The user knows
    # the second file. The first is the app's own new version.
    replacing = names[0] is None and isinstance(cause, PermissionError) and cause.filename2 is not None
    if replacing:
        names = (cause.filename2, cause.filename)
    elif names[1] is not None and os.path.lexists(names[1]):
        names = names[::-1]  # os.replace names both. A second name that is free is no file the user knows (#3888).
    named = [os.fsdecode(path) for path in (*names, *paths)
             if isinstance(path, (str, bytes, os.PathLike))]
    first = named[0] if named else None
    too_long = _find_too_long_path(error, named)
    if too_long is not None:
        return too_long
    if os.name == 'nt' and (_get_winerror(error) in _IN_USE_ERRORS or replacing or isinstance(error, PermissionError)):
        for path in named:
            blocking = _find_open_file(path)
            if blocking is not None:
                return FileProblem(IN_USE, blocking)
        if _get_winerror(error) in _IN_USE_ERRORS:
            return FileProblem(IN_USE, first)
        for path in named:
            if is_windows_read_only(path):
                return FileProblem(READ_ONLY, path)
    if isinstance(error, PermissionError) or error.errno == errno.EROFS:
        return FileProblem(DENIED, first)
    return None


def get_change_problem(path):
    """-> why this file cannot be replaced now, or None. Nothing is changed.

    A virus scanner can hold a file for a moment, so an open file is checked
    again for about as long as `utils.atomic_json_write` retries.
    """
    if not os.path.lexists(path):
        return None
    if os.name != 'nt':
        folder = os.path.dirname(os.path.abspath(path))
        return None if os.access(folder, os.W_OK | os.X_OK) else FileProblem(DENIED, path)
    for delay in (0.05, 0.1, 0.2, 0.4, None):
        if not _is_open_elsewhere(path):
            return FileProblem(READ_ONLY, path) if is_windows_read_only(path) else None
        if delay is not None:
            time.sleep(delay)
    return FileProblem(IN_USE, path)


def get_file_refusal(error, *paths):
    """-> the sentence for the user, or None if the failure is of another kind.

    Linux and macOS have no read-only or in-use refusal, so a denied file there
    keeps the answer of the caller.
    """
    if isinstance(error, TakeCopyError):
        # Windows can name the program's file; any other reason means the copy failed.
        cause = get_file_refusal(error.__cause__, *paths) if isinstance(error.__cause__, OSError) else None
        return cause or _get_take_copy_refusal(error.take)
    problem = get_file_problem(error, *paths)
    if problem is None or problem.kind == DENIED and os.name != 'nt':
        return None
    if problem.kind == PATH_TOO_LONG:
        if problem.limit is None:
            return _get_refusal('error.file.path_too_long_unnamed')
        return _get_refusal('error.file.path_too_long', length=problem.length, limit=problem.limit)
    name = problem.name
    if name is None:
        return _get_refusal('error.file.in_use_unnamed') if problem.kind == IN_USE else None
    return _get_refusal(f'error.file.{problem.kind}', name=name)


@contextmanager
def explain_long_path():
    """Give the reason and the limit when a worker cannot write a file because its path is too long.

    A worker process prints its error, and "No such file" does not tell the
    user to move the app. Also a decorator.
    """
    try:
        yield
    except OSError as error:
        problem = get_file_problem(error)
        if problem is None or problem.kind != PATH_TOO_LONG:
            raise
        raise OSError(errno.ENAMETOOLONG, get_file_refusal(error).message) from error


def get_task_failure_text(error, *, scrub_text=str):
    """-> the one sentence for a failed task, in its log and in its `error` status."""
    refusal = get_file_refusal(error)
    if refusal is not None:
        return scrub_text(refusal.message)
    if isinstance(error, OSError) and error.strerror:
        return get_safe_error(error, scrub_text=scrub_text)
    return get_path_free_text(scrub_text(str(error))) or type(error).__name__
