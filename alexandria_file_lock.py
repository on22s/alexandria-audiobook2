"""Nonblocking exclusive kernel locks shared by app and preparer callers."""
import errno
import os
import stat


def get_default_gpu_lock_path(repo_dir):
    """Resolve the shared native path without requiring a shell or creating it."""
    root = os.path.realpath(repo_dir)
    git_file = os.path.join(root, '.git')
    if os.path.isfile(git_file):
        with open(git_file, encoding='utf-8') as stream:
            entry = stream.read().strip()
        if not entry.startswith('gitdir: '):
            raise ValueError('Invalid worktree Git directory')
        git_dir = os.path.realpath(os.path.join(root, entry[8:]))
        common_file = os.path.join(git_dir, 'commondir')
        if os.path.isfile(common_file):
            with open(common_file, encoding='utf-8') as stream:
                common = stream.read().strip()
            if not common:
                raise ValueError('Empty worktree common directory')
            root = os.path.dirname(os.path.realpath(os.path.join(git_dir, common)))
    return os.path.join(root, 'ab_test_runtime', 'logs',
                        'alexandria_gpu.lock')


def check_lock_directory(directory):
    """Check the named lock directory before resolving it or creating missing folders."""
    try:
        info = os.lstat(directory)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_reparse_tag', 0) & 0x20000000:
        raise OSError(errno.ELOOP, 'Lock directory must not be a symlink or junction', directory)


def is_regular_lock_file(info):
    # Windows fstat can report a reparse point as a regular file.
    return (stat.S_ISREG(info.st_mode)
            and not getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _open_windows_lock_file(path, access, *, append):
    import _winapi
    import msvcrt

    # OPEN_ALWAYS creates a missing lock. FILE_FLAG_OPEN_REPARSE_POINT opens
    # a link itself so the descriptor check can refuse it before any write.
    desired_access = _winapi.GENERIC_WRITE
    if not append:
        desired_access |= _winapi.GENERIC_READ
    handle = _winapi.CreateFile(os.fspath(path), desired_access,
                                1 | 2, _winapi.NULL, 4, 0x00200000, _winapi.NULL)
    try:
        return msvcrt.open_osfhandle(handle, access | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        _winapi.CloseHandle(handle)
        raise


def open_lock_file(path, mode=0o600, *, append=False):
    """Return an owned descriptor. Never follow a link or wait on a pipe."""
    access = os.O_WRONLY | os.O_APPEND if append else os.O_RDWR
    if os.name == 'nt':
        fd = _open_windows_lock_file(path, access, append=append)
    else:
        nofollow = getattr(os, 'O_NOFOLLOW', 0)
        if not nofollow:
            raise OSError(errno.ENOTSUP, 'Cannot safely open lock files on this platform', path)
        flags = (os.O_CREAT | access | nofollow | getattr(os, 'O_NONBLOCK', 0)
                 | getattr(os, 'O_CLOEXEC', 0))
        fd = os.open(path, flags, mode)
    try:
        if not is_regular_lock_file(os.fstat(fd)):
            raise OSError(errno.EINVAL, 'Lock must be a regular file without links', path)
        return fd
    except BaseException:
        os.close(fd)
        raise


def acquire_exclusive_file_lock(descriptor):
    if os.name == 'nt':
        import msvcrt
        position = os.lseek(descriptor, 0, os.SEEK_CUR)
        try:
            if os.lseek(descriptor, 0, os.SEEK_END) == 0:
                os.write(descriptor, b'\0')
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        finally:
            os.lseek(descriptor, position, os.SEEK_SET)
    else:
        import fcntl
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)


def release_exclusive_file_lock(descriptor):
    if os.name == 'nt':
        import msvcrt
        position = os.lseek(descriptor, 0, os.SEEK_CUR)
        try:
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
        finally:
            os.lseek(descriptor, position, os.SEEK_SET)
    else:
        import fcntl
        fcntl.flock(descriptor, fcntl.LOCK_UN)


if __name__ == '__main__':
    import sys
    if len(sys.argv) != 2:
        raise SystemExit('Usage: alexandria_file_lock.py REPOSITORY')
    print(get_default_gpu_lock_path(sys.argv[1]))
