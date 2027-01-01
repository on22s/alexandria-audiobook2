"""Keep one file identity on Windows across Python versions (#3812).

The app compares the device number, the file ID and ``st_ctime`` of a path with
those of an open file, and it saves them in the receipts of books and exports.
Up to Python 3.11, both calls gave the 32-bit volume number and the creation
time. From Python 3.12, ``st_dev`` is the 64-bit volume number, and ``st_ctime``
is the creation time for a path but the time of the last change for an open
file. An unchanged file then looks like a different one.

This module gives ``os.stat``, ``os.lstat`` and ``os.fstat`` their old meaning
back, for the whole process. A file ID stays as Python reports it: on NTFS it is
the same number as before, and a longer ID (ReFS) tells more files apart. On
Linux, macOS and older Python versions, nothing changes.
"""
import functools
import importlib
import os
import sys
from threading import Lock

_CALLS = ('stat', 'lstat', 'fstat')
# The installer and wrappers can outlive a reload of this module.
_KEEP_LOCK = globals().get('_KEEP_LOCK') or Lock()
_KEPT_CALL_MARKER = globals().get('_KEPT_CALL_MARKER') or object()
# The standard library asks these sets what a call supports (shutil.copystat).
_SUPPORT_SETS = ('supports_dir_fd', 'supports_fd', 'supports_follow_symlinks')


def is_windows_file_identity_split():
    """Whether this Python reports an open file differently from its path."""
    return sys.platform == 'win32' and sys.version_info >= (3, 12)


def get_kept_volume_number(volume):
    """The 32-bit volume number that Python 3.10 reported as ``st_dev``."""
    return volume & 0xFFFFFFFF


def get_kept_stat_result(info):
    """Return a copy of ``info`` with the ``st_dev`` and ``st_ctime`` of Python 3.10."""
    kind, (values, fields) = info.__reduce__()
    values = (*values[:2], get_kept_volume_number(info.st_dev), *values[3:9],
              info.st_birthtime_ns // 10**9)
    return kind(values, {**fields, 'st_ctime': info.st_birthtime,
                         'st_ctime_ns': info.st_birthtime_ns})


class _KeptCall:
    """One replaced call. Like the built-in, it never binds as a method of a class that stores it."""
    _marker = _KEPT_CALL_MARKER

    def __init__(self, call):
        self._call = call
        functools.update_wrapper(self, call)

    def __call__(self, *args, **kwargs):
        return get_kept_stat_result(self._call(*args, **kwargs))


def ensure_windows_file_identity():
    """Replace the three calls once. Every module that reads an identity needs it."""
    if not is_windows_file_identity_split():
        return
    with _KEEP_LOCK:
        for name in _CALLS:
            call = getattr(os, name)
            if getattr(type(call), '_marker', None) is _KEPT_CALL_MARKER:
                continue
            kept_call = _KeptCall(call)
            for supported in (getattr(os, group) for group in _SUPPORT_SETS):
                if call in supported:
                    supported.add(kept_call)
            setattr(os, name, kept_call)


if __package__:
    importlib.import_module("._local_flat_module", __package__).ensure_flat_module_alias(__name__, __file__)
