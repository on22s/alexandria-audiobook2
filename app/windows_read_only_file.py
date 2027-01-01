"""Delete a file or folder that has the Windows read-only flag.

Windows refuses the usual delete of a read-only object (error 5). Linux and
macOS ignore the mode of the file itself. A step that moves a user's file aside
and deletes it later must do the same on Windows, or it can never finish: one
read-only book left a journal that blocked the whole library (#3836).
"""
import ctypes
import os
from pathlib import Path
import stat
from typing import Any

_READ_ONLY = 0x1
_DISPOSITION_EX = 21
# DELETE, POSIX_SEMANTICS and IGNORE_READONLY_ATTRIBUTE: Windows 10 1809 and
# later, on NTFS. It needs only the delete access that the handle has.
_DELETE_READ_ONLY = 0x1 | 0x2 | 0x10
# Old Windows, FAT and some network drives do not know that request.
_UNSUPPORTED = (1, 50, 87)


def is_windows_read_only(path):
    """Whether this name has the read-only flag. False on Linux and macOS."""
    try:
        stat_result: Any = os.lstat(path)
        attributes = stat_result.st_file_attributes
    except (AttributeError, OSError, ValueError):
        return False
    return bool(attributes & stat.FILE_ATTRIBUTE_READONLY)


def _get_handle_path(handle):
    ctypes_api: Any = ctypes
    operation = ctypes_api.WinDLL('kernel32', use_last_error=True).GetFinalPathNameByHandleW
    operation.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32]
    operation.restype = ctypes.c_uint32
    buffer = ctypes.create_unicode_buffer(32768)
    if not 0 < operation(handle.handle, buffer, len(buffer), 0) < len(buffer):
        raise ctypes_api.WinError(ctypes_api.get_last_error())
    return buffer.value


def delete_read_only_object(handle):
    """Delete the read-only object behind a delete handle.

    -> False, with nothing changed, if the object is not read-only. The caller
    has already checked which object the handle holds.
    """
    if not handle.information().attributes & _READ_ONLY:
        return False
    ctypes_api: Any = ctypes
    flags = ctypes.c_uint32(_DELETE_READ_ONLY)
    if handle.api.SetFileInformationByHandle(
            handle.handle, _DISPOSITION_EX, ctypes.byref(flags), ctypes.sizeof(flags)):
        return True
    error = ctypes_api.get_last_error()
    if error not in _UNSUPPORTED:
        raise ctypes_api.WinError(error)
    # Clear the flag by name. The delete handle shares neither write nor delete
    # access, so nobody can put another object at this name meanwhile.
    path = _get_handle_path(handle)
    os.chmod(path, stat.S_IWRITE)
    delete = ctypes.c_ubyte(1)
    if handle.api.SetFileInformationByHandle(handle.handle, 4, ctypes.byref(delete), 1):
        return True
    error = ctypes_api.get_last_error()
    os.chmod(path, stat.S_IREAD)
    raise ctypes_api.WinError(error)


def unlink_read_only_file(path, *, missing_ok=False):
    """Delete a file. The Windows read-only flag does not stop it."""
    try:
        Path(path).unlink()
    except FileNotFoundError:
        if not missing_ok:
            raise
    except PermissionError:
        if not is_windows_read_only(path):
            raise
        from windows_export_staging_directory import _api, _Handle
        handle = _Handle(_api(), path, delete=True)
        try:
            handle.delete()
        finally:
            handle.close()
