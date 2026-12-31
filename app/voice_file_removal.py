"""Delete a voice's files and its list entry together, or change neither (#3837).

On Windows a sound file that another program has open cannot be deleted. The
list was saved first, so the voice was gone and its file stayed. Here the files
get another name first, which fails for exactly the same files, then the list
is saved, and only then are the files deleted.
"""
from contextlib import contextmanager
import errno
import logging
import os
import shutil
import stat

from core import AppError
from file_access import IN_USE, get_file_problem
from windows_read_only_file import unlink_read_only_file

logger = logging.getLogger("AlexandriaUI")

# The file keeps its own name behind this prefix, so an interrupted deletion
# can be undone. Nothing in the voice folders lists or serves such a name.
ASIDE_PREFIX = '.del-'


def _raise_voice_file_refusal(error, path, aside):
    problem = get_file_problem(error, path)
    if problem is None:
        raise error
    # The user knows the voice file, not the name it gets for the deletion (#4661).
    name = os.path.basename(path) if problem.name == os.path.basename(aside) else problem.name
    if problem.kind == IN_USE:
        raise AppError(409, f"The voice was not deleted, because another program has its file {name} open. "
                       "Close that program, then try again.",
                       key="error.voice.file_in_use", values={"name": name}) from error
    raise AppError(409, "The voice was not deleted, because the system did not let the app remove its file "
                   f"{name}. Check the permissions of the file and its folder, then try again.",
                   key="error.voice.file_denied", values={"name": name}) from error


def _is_real_folder(path):
    """False for a file and for a link to a folder, also a Windows junction."""
    info = os.lstat(path)
    return (stat.S_ISDIR(info.st_mode)
            and getattr(info, 'st_reparse_tag', 0) != getattr(stat, 'IO_REPARSE_TAG_MOUNT_POINT', None))


def _remove_aside(path):
    """Delete one renamed file or folder. A failure leaves it for the next start."""
    try:
        if _is_real_folder(path):
            # The app puts only files in it. rmtree handles, or refuses, anything else.
            with os.scandir(path) as entries:
                files = [entry.path for entry in entries if entry.is_file(follow_symlinks=False)]
            for file in files:
                unlink_read_only_file(file)
            shutil.rmtree(path)
        else:
            unlink_read_only_file(path, missing_ok=True)
    except OSError as error:
        logger.warning("Kept a deleted voice file for the next start: %s: %s", os.path.basename(path), error.strerror)


class _FilesAside:
    def __init__(self):
        self._moved = []

    def hide(self, path, *, folder=False):
        """Rename a file, or a folder of files, that is about to be deleted.

        Refuse if it cannot be renamed. Also refuse a folder in the place of a
        file, and a file or a link in the place of a folder: the app did not
        make it, so it must not be deleted with the voice.
        """
        path = os.fspath(path)
        if not os.path.lexists(path):
            return
        aside = os.path.join(os.path.dirname(path), ASIDE_PREFIX + os.path.basename(path))
        try:
            if folder and not _is_real_folder(path):
                raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), path)
            if not folder and stat.S_ISDIR(os.lstat(path).st_mode):
                raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
            os.replace(path, aside)
        except OSError as error:
            _raise_voice_file_refusal(error, path, aside)
        self._moved.append((path, aside))

    def restore(self):
        for path, aside in reversed(self._moved):
            try:
                os.replace(aside, path)
            except OSError as error:
                logger.error("Could not put back the voice file %s; the next start tries again: %s",
                             os.path.basename(path), error.strerror)

    def remove(self):
        for _path, aside in self._moved:
            _remove_aside(aside)


@contextmanager
def set_files_aside():
    """Yield an object whose `hide(path)` renames a file. Save the list inside the block.

    If the block fails, every file gets its name back. If it succeeds, they are deleted.
    """
    files = _FilesAside()
    try:
        yield files
    except BaseException:
        files.restore()
        raise
    files.remove()


def get_files_aside(folder):
    """-> the renamed files that a stopped app left in this folder."""
    try:
        return [name for name in os.listdir(folder) if name.startswith(ASIDE_PREFIX)]
    except FileNotFoundError:
        return []


def finish_interrupted_removals(folder, listed_names):
    """Give a listed file its name back and delete any other. The caller holds the lock of the list."""
    for name in get_files_aside(folder):
        original = name[len(ASIDE_PREFIX):]
        aside, path = os.path.join(folder, name), os.path.join(folder, original)
        if original in listed_names and not os.path.lexists(path):
            os.replace(aside, path)
        else:
            _remove_aside(aside)
