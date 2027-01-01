"""Native Windows staging cleanup prototype; native qualification is pending.

Directory handles deny rename while child paths are in use. Deletion addresses
the opened object through FileDispositionInfo, including empty directories.
"""
from contextlib import contextmanager, ExitStack
import ctypes
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from export_staging_directory import StageDirectoryChanged, OWNER_FILE, RECOVERY_FILE
from audio_take_history import _version
from windows_file_identity import get_kept_volume_number, is_windows_file_identity_split


class _FileTime(ctypes.Structure):
    _fields_ = [('low', ctypes.c_uint32), ('high', ctypes.c_uint32)]


class _FileInformation(ctypes.Structure):
    _fields_ = [('attributes', ctypes.c_uint32), ('created', _FileTime),
                ('accessed', _FileTime), ('written', _FileTime),
                ('volume', ctypes.c_uint32), ('size_high', ctypes.c_uint32),
                ('size_low', ctypes.c_uint32), ('links', ctypes.c_uint32),
                ('index_high', ctypes.c_uint32), ('index_low', ctypes.c_uint32)]


class _FileIdInformation(ctypes.Structure):
    """FILE_ID_INFO: the 64-bit volume number and the 128-bit file ID."""
    _fields_ = [('volume', ctypes.c_uint64), ('id_low', ctypes.c_uint64),
                ('id_high', ctypes.c_uint64)]


def _api():
    if os.name != 'nt':
        raise StageDirectoryChanged('Native Windows staging cleanup is unavailable')
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    signatures = {
        'CreateFileW': ([ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                         ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                         ctypes.c_void_p], ctypes.c_void_p),
        'GetFileInformationByHandle': ([ctypes.c_void_p, ctypes.POINTER(_FileInformation)], ctypes.c_int),
        'GetFileInformationByHandleEx': ([ctypes.c_void_p, ctypes.c_int,
                                          ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int),
        'SetFileInformationByHandle': ([ctypes.c_void_p, ctypes.c_int,
                                        ctypes.c_void_p, ctypes.c_uint32], ctypes.c_int),
        'CloseHandle': ([ctypes.c_void_p], ctypes.c_int),
    }
    for name, (arguments, result) in signatures.items():
        operation = getattr(api, name)
        operation.argtypes, operation.restype = arguments, result
    return api


def _get_last_error():
    windows: Any = ctypes
    return windows.WinError(windows.get_last_error())


class _Handle:
    def __init__(self, api, path, *, delete=False, create=False, protect_rename=False):
        self.api = api
        if type(protect_rename) is not bool or delete and protect_rename:
            raise ValueError('Invalid Windows handle protection mode')
        # A deletion handle permits existing readers, but denies new writers
        # and renames while the object's final version is checked and removed.
        # FILE_LIST_DIRECTORY makes the guard participate in sharing checks;
        # omitting FILE_SHARE_DELETE denies directory rename without requesting
        # DELETE ourselves. DELETE access conflicts with working-directory and
        # overlapping guard handles even though neither renames the directory.
        share_mode = 1 if delete else 3
        access = 0x80 | (0x10000 if delete else 0) | (0x1 if protect_rename else 0)
        self.handle = api.CreateFileW(str(path), access,
                                      share_mode, None, 1 if create else 3,
                                      0x02000000 | 0x00200000, None)
        if self.handle == ctypes.c_void_p(-1).value:
            self.handle = None
            raise _get_last_error()

    def close(self):
        if self.handle is not None:
            handle, self.handle = self.handle, None
            if not self.api.CloseHandle(handle):
                raise _get_last_error()

    def information(self):
        info = _FileInformation()
        if not self.api.GetFileInformationByHandle(self.handle, ctypes.byref(info)):
            raise _get_last_error()
        if is_windows_file_identity_split():
            return self._get_information_with_file_id(info)
        return info

    def _get_information_with_file_id(self, info):
        """Take the volume and the file ID from the source that os.fstat uses from Python 3.12.

        Like os.fstat, keep the short numbers where the volume has no 128-bit IDs
        (FAT32, exFAT, some network drives), and the short ID where the long one is 0.
        """
        long = _FileIdInformation()
        # FileIdInfo = 18.
        if not self.api.GetFileInformationByHandleEx(
                self.handle, 18, ctypes.byref(long), ctypes.sizeof(long)):
            return info
        fields = {name: getattr(info, name) for name, _ in info._fields_}
        fields['volume'] = get_kept_volume_number(long.volume)
        if long.id_low or long.id_high:
            file_id = (long.id_high << 64) | long.id_low
            fields.update(index_high=file_id >> 32, index_low=file_id & 0xFFFFFFFF)
        return SimpleNamespace(**fields)

    def delete(self):
        delete = ctypes.c_ubyte(1)
        if not self.api.SetFileInformationByHandle(self.handle, 4, ctypes.byref(delete), 1):
            error = _get_last_error()
            from windows_read_only_file import delete_read_only_object
            if error.winerror != 5 or not delete_read_only_object(self):
                raise error


def _identity(info):
    return info.volume, (info.index_high << 32) | info.index_low


def windows_named_file_identity(path):
    """Return one regular file's native identity through a live name handle."""
    api = _api()
    handle = _Handle(api, path)
    try:
        info = handle.information()
        if info.attributes & (0x10 | 0x400) or info.links != 1:
            raise StageDirectoryChanged('Unsafe Windows book staging file')
        return _identity(info)
    finally:
        handle.close()


def _filetime_ns(value):
    """FILETIME (100 ns since 1601) -> ns since the Unix epoch, as os.stat reports it."""
    return (((value.high << 32) | value.low) - 116444736000000000) * 100


class _RenameInformation(ctypes.Structure):
    """FILE_RENAME_INFO header; FileName starts at the `name` offset."""
    _fields_ = [('flags', ctypes.c_uint32), ('root', ctypes.c_void_p),
                ('length', ctypes.c_uint32), ('name', ctypes.c_wchar * 1)]


def _get_rename_request(name):
    """-> a FILE_RENAME_INFO buffer for `name`: ReplaceIfExists FALSE, no root.

    The name is stored as its exact UTF-16 code units plus a NUL terminator,
    and FileNameLength counts those bytes without the terminator. Sizing by
    Python code points is wrong for characters outside the BMP (one code point,
    two UTF-16 units): the terminator was dropped and the kernel read past the
    buffer into a garbage name (#1660 review).
    """
    if '\0' in name:
        raise ValueError('Invalid Windows rename destination')   # the kernel would truncate at it
    # surrogatepass: NTFS allows unpaired surrogates in names, and a path
    # rename moved them; keep each as its single UTF-16 unit.
    encoded = name.encode('utf-16-le', 'surrogatepass')
    offset = _RenameInformation.name.offset
    request = ctypes.create_string_buffer(
        max(ctypes.sizeof(_RenameInformation), offset + len(encoded) + 2))
    header = _RenameInformation.from_buffer(request)
    header.flags, header.root, header.length = 0, None, len(encoded)
    ctypes.memmove(ctypes.addressof(request) + offset, encoded + b'\0\0', len(encoded) + 2)
    return request


def windows_rename_verified(source, destination, expected=None):
    """Rename exactly the object a handle verified, never whatever the name now holds.

    #1660: a path rename re-resolves `source` after any identity check, so a
    writer that substitutes the name in between gets its object moved. Here
    one handle is opened (DELETE access, read-only sharing, reparse points
    not followed), its identity and version are compared with `expected`
    ([dev, ino] or [dev, ino, size, mtime_ns, mode, nlink] as os.lstat gives
    them), and the rename is applied to that handle. A substituted name is
    left untouched, and while the handle is held no other writer or rename
    can change the object. The destination is a full path and is never
    replaced (an existing one raises FileExistsError). Any failure raises;
    there is no fallback to a path rename.
    """
    api = _api()
    handle = _Handle(api, source, delete=True)
    try:
        if expected is not None:
            info = handle.information()
            observed = [*_identity(info)]
            if len(expected) == 6:
                observed += [(info.size_high << 32) | info.size_low, _filetime_ns(info.written),
                             expected[4], info.links]
            if observed != list(expected):
                raise StageDirectoryChanged('Book artifact changed during its move')
        request = _get_rename_request(str(Path(destination).absolute()))
        # FileRenameInfo = 3.
        if not api.SetFileInformationByHandle(handle.handle, 3, request, ctypes.sizeof(request)):
            raise _get_last_error()
    finally:
        handle.close()


def _open_rename_guard(api, directory, *, required):
    """Deny directory renames through sharing where the app controls the tree.

    System ancestors can deny directory-list access to an ordinary user.
    Retain an identity handle there; require the sharing guard for the admitted
    root and its descendants.
    """
    try:
        return _Handle(api, directory, protect_rename=True)
    except OSError as error:
        # An identity-only fallback is allowed only outside the controlled root;
        # required directories must retain their rename-denying sharing guard.
        if required or getattr(error, 'winerror', None) not in (5, 32):
            raise
        return _Handle(api, directory)


class WindowsBookRoot:
    """Pin one admitted book root and its ancestor chain without blocking writes.

    Unlike ``WindowsStageDirectory``, this guard never deletes the opened root
    and therefore does not deny write sharing.  It prevents the root or an
    ancestor from being renamed while a transaction creates journals and moves
    child artifacts inside the admitted directory.
    """
    def __init__(self, path, expected_identity):
        if (type(expected_identity) is not tuple or len(expected_identity) != 2
                or any(type(value) is not int or value < 0 for value in expected_identity)):
            raise ValueError('Invalid admitted book root identity')
        self.path = Path(os.path.abspath(path))
        self.expected = expected_identity
        self.stack = ExitStack()
        self.guards = []
        self.entered = False

    def __enter__(self):
        if self.entered:
            raise StageDirectoryChanged('Book root context cannot be reused')
        self.entered = True
        try:
            api = _api()
            for directory in (*reversed(self.path.parents), self.path):
                handle = _open_rename_guard(
                    api, directory, required=directory == self.path)
                self.stack.callback(handle.close)
                info = handle.information()
                if not info.attributes & 0x10 or info.attributes & 0x400:
                    raise StageDirectoryChanged('Unsafe book root ancestor')
                current = directory.lstat()
                identity = _identity(info)
                if (current.st_dev, current.st_ino) != identity:
                    raise StageDirectoryChanged('Book root ancestor was replaced')
                self.guards.append((directory, handle, identity))
            self.check()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        try:
            self.stack.close()
        finally:
            self.guards = []

    def check(self):
        if not self.guards:
            raise StageDirectoryChanged('Book root context is not active')
        for directory, handle, expected in self.guards:
            info = handle.information()
            current = directory.lstat()
            if (not info.attributes & 0x10 or info.attributes & 0x400
                    or _identity(info) != expected
                    or (current.st_dev, current.st_ino) != expected):
                raise StageDirectoryChanged('Book root ancestor changed')
        if self.guards[-1][2] != self.expected:
            raise StageDirectoryChanged('Admitted book root was replaced')


@contextmanager
def guard_windows_book_move_parents(root, source, destination, *, root_guard=None):
    """Pin every parent without delete sharing while an admitted move runs.

    Reparse points and paths outside the book root are refused. The guard does
    not authorize source bytes, publication, staging cleanup, or crash recovery.
    """
    root = Path(os.path.abspath(root))
    source = Path(os.path.abspath(source))
    destination = Path(os.path.abspath(destination))
    for path in (source, destination):
        try:
            relative = path.relative_to(root)
        except ValueError as error:
            raise ValueError('Book move escapes its admitted root') from error
        if not relative.parts:
            raise ValueError('Book move requires a child path')
    if root_guard is not None:
        if (not isinstance(root_guard, WindowsBookRoot)
                or not root_guard.guards or root_guard.path != root
                or root_guard.expected != root_guard.guards[-1][2]):
            raise StageDirectoryChanged('Invalid admitted book root guard')
        root_guard.check()
    paths = {}
    for path in (source.parent, destination.parent):
        for directory in (*path.parents, path):
            key = os.path.normcase(os.path.abspath(directory))
            paths[key] = directory
    ordered = sorted(paths.values(), key=lambda path: (len(path.parts), os.path.normcase(str(path))))
    if root_guard is not None:
        # The live root guard already pins the root and every ancestor. Opening
        # them again is unnecessary; reuse that admission and its identity checks.
        ordered = [directory for directory in ordered
                   if directory != root and directory.is_relative_to(root)]
    api = _api()
    with ExitStack() as stack:
        guards = []
        for directory in ordered:
            handle = _open_rename_guard(
                api, directory,
                required=(directory == root or directory.is_relative_to(root)))
            stack.callback(handle.close)
            info = handle.information()
            if not info.attributes & 0x10 or info.attributes & 0x400:
                raise StageDirectoryChanged('Unsafe book move ancestor')
            current = directory.lstat()
            if (current.st_dev, current.st_ino) != _identity(info):
                raise StageDirectoryChanged('Book move ancestor was replaced')
            guards.append((directory, handle, _identity(info)))
        yield
        for directory, handle, expected in guards:
            info = handle.information()
            current = directory.lstat()
            if (not info.attributes & 0x10 or info.attributes & 0x400
                    or _identity(info) != expected or (current.st_dev, current.st_ino) != expected):
                raise StageDirectoryChanged('Book move ancestor changed')
        if root_guard is not None:
            root_guard.check()


class WindowsStageDirectory:
    def __init__(self, path, expected_identity):
        if (type(expected_identity) is not tuple or len(expected_identity) != 2
                or any(type(value) is not int or value < 0 for value in expected_identity)):
            raise ValueError('Invalid admitted staging identity')
        path = Path(os.path.abspath(path))
        # Preserve the caller's actual ancestor chain. Resolving the parent here
        # would erase the very junction/reparse component that __enter__ must
        # reject before cleanup or staging uses it.
        self.path = path
        self.expected = expected_identity
        self.stack = ExitStack()
        self.stage = None
        self.entered = False

    def _hold(self, path, *, delete=False):
        handle = _Handle(self.api, path, delete=delete)
        self.stack.callback(handle.close)
        return handle

    def __enter__(self):
        if self.entered:
            raise StageDirectoryChanged('Staging directory context cannot be reused')
        self.entered = True
        try:
            self.api = _api()
            # Hold every ancestor: denying rename only on the leaf does not
            # prevent its parent pathname from being redirected.
            for parent in reversed(self.path.parents):
                info = self._hold(parent).information()
                if not info.attributes & 0x10 or info.attributes & 0x400:
                    raise StageDirectoryChanged('Unsafe staging ancestor')
            self.stage = self._hold(self.path, delete=True)
            self.check()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        try:
            self.stack.close()
        finally:
            self.stage = None

    def check(self):
        if self.stage is None:
            raise StageDirectoryChanged('Staging directory context is not active')
        info = self.stage.information()
        if (not info.attributes & 0x10 or info.attributes & 0x400
                or _identity(info) != self.expected):
            raise StageDirectoryChanged('Admitted staging directory was replaced')

    def remove_contents(self, retained_names, *, admitted_children=None, recovery_guard=None):
        """When supplied, restrict deletion to creation-time child identity receipts."""
        if (type(retained_names) is not frozenset
                or any(not _member(name) for name in retained_names)):
            raise ValueError('Invalid retained staging names')
        if admitted_children is not None:
            if type(admitted_children) is not dict:
                raise ValueError('Invalid admitted staging children')
            admitted_children = admitted_children.copy()
            for names, identity in admitted_children.items():
                if (type(names) is not tuple or not names
                        or any(not _member(name) for name in names)
                        or type(identity) is not tuple or len(identity) != 2
                        or any(type(value) is not int or value < 0 for value in identity)):
                    raise ValueError('Invalid admitted staging child identity')
        self.check()
        if self.has_recovery_guard() and (
                recovery_guard is None or self.read_recovery_guard() != recovery_guard):
            raise StageDirectoryChanged('Staging recovery guard requires explicit recovery')
        self._remove_children(self.path, retained_names, 0, admitted_children)

    def _open_owner_stream_at(self, base, *, create=False):
        self.check()
        guard = _Handle(self.api, base / OWNER_FILE, create=create)
        stream = None
        try:
            info = guard.information()
            if info.attributes & (0x10 | 0x400) or info.links != 1:
                raise StageDirectoryChanged('Unsafe staging owner lock')
            stream = (base / OWNER_FILE).open('r+b')
            opened = os.fstat(stream.fileno())
            if (opened.st_dev, opened.st_ino) != _identity(info):
                raise StageDirectoryChanged('Staging owner lock was replaced')
            self.check_owner_stream(stream, base=base)
            return stream
        except BaseException:
            if stream is not None:
                stream.close()
            raise
        finally:
            try:
                guard.close()
            except BaseException:
                if stream is not None:
                    stream.close()
                raise

    def open_owner_stream(self, *, create=False):
        return self._open_owner_stream_at(self.path, create=create)

    def read_marker_bytes(self, limit):
        return self._read_metadata('.export-staging.json', limit)[0]

    def _read_metadata(self, name, limit, *, base=None):
        if type(limit) is not int or not 0 < limit <= 4096:
            raise ValueError('Invalid staging marker read limit')
        self.check()
        path = (self.path if base is None else base) / name
        guard = _Handle(self.api, path)
        try:
            info = guard.information()
            if info.attributes & (0x10 | 0x400) or info.links != 1:
                raise StageDirectoryChanged('Unsafe staging marker')
            with path.open('rb') as stream:
                before = os.fstat(stream.fileno())
                if (not stat.S_ISREG(before.st_mode) or before.st_size > limit
                        or (before.st_dev, before.st_ino) != _identity(info)):
                    raise StageDirectoryChanged('Staging marker identity changed')
                raw = stream.read(limit + 1)
                if (len(raw) > limit or _version(os.fstat(stream.fileno())) != _version(before)
                        or _version(path.lstat()) != _version(before)):
                    raise StageDirectoryChanged('Staging marker changed while reading')
            self.check()
            return raw, _version(before)
        finally:
            guard.close()

    def read_recovery_guard(self, *, allow_empty=False):
        raw, version = self._read_metadata(RECOVERY_FILE, 1)
        if raw != b'1' and (not allow_empty or raw != b''):
            raise StageDirectoryChanged('Unknown staging recovery guard')
        return version

    def unlink_recovery_guard(self, expected):
        self.check()
        path = self.path / RECOVERY_FILE
        guard = _Handle(self.api, path, delete=True)
        try:
            info = guard.information()
            if (info.attributes & (0x10 | 0x400) or info.links != 1
                    or _version(path.lstat()) != expected
                    or _identity(info) != expected[:2]):
                raise StageDirectoryChanged('Staging recovery guard changed')
            guard.delete()
        finally:
            guard.close()

    def write_marker_bytes(self, raw):
        if type(raw) is not bytes or not 0 < len(raw) <= 4096:
            raise ValueError('Invalid staging marker bytes')
        self.check()
        path = self.path / '.export-staging.json'
        with path.open('xb') as stream:
            if stream.write(raw) != len(raw):
                raise OSError('Short staging marker write')
            stream.flush()
            os.fsync(stream.fileno())
            opened = os.fstat(stream.fileno())
            if opened.st_nlink != 1 or _version(opened) != _version(path.lstat()):
                raise StageDirectoryChanged('Staging marker replaced during creation')
        self.check()

    def check_owner_stream(self, stream, *, base=None):
        self.check()
        root = self.path if base is None else base
        opened, named = os.fstat(stream.fileno()), (root / OWNER_FILE).lstat()
        if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or opened.st_size > 4096
                or not stat.S_ISREG(named.st_mode) or named.st_nlink != 1
                or getattr(named, 'st_file_attributes', 0) & 0x400
                or (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino)):
            raise StageDirectoryChanged('Unsafe or replaced staging owner lock')

    @staticmethod
    def _has_staging_metadata(path):
        for name in ('.export-staging.json', OWNER_FILE, RECOVERY_FILE):
            try:
                (path / name).lstat()
            except FileNotFoundError:
                continue
            return True
        return False

    def _check_nested_handle(self, handle, expected):
        self.check()
        info = handle.information()
        if (not info.attributes & 0x10 or info.attributes & 0x400
                or _identity(info) != expected):
            raise StageDirectoryChanged('Nested staging owner requires explicit recovery')

    def _retire_nested_stage(self, nested_path, nested_handle, nested_expected, depth):
        """Retire a verified abandoned nested public stage while holding its lock.

        Mirrors export_staging.py: only a known hidden staging prefix whose
        marker matches this exact parent, has no recovery guard or rollback
        backup, and whose owner lock can be acquired non-blocking may be
        removed. Any live, foreign, torn, or guarded nested stage fails closed
        without touching its payload or outer siblings.
        """
        from export_staging import (MARKER, MAX_MARKER_BYTES, OWNER_LOCK, _candidate,
                                    _matches_parent, decode_staging_marker,
                                    owner_identity_matches)
        from utils import file_lock

        if depth > 64:
            raise StageDirectoryChanged('Staging cleanup nesting limit exceeded')
        self._check_nested_handle(nested_handle, nested_expected)
        kind, prefix = _candidate(nested_path)
        if kind is None or not prefix.startswith('.'):
            raise StageDirectoryChanged('Nested staging owner requires explicit recovery')
        if (self.has_recovery_guard(base=nested_path)
                or self.has_rollback_backup(base=nested_path)):
            raise StageDirectoryChanged('Nested staging owner requires explicit recovery')

        try:
            (nested_path / MARKER).lstat()
            marker_present = True
        except FileNotFoundError:
            marker_present = False

        if not marker_present:
            # Crash point: marker was unlinked while owner lock was held, then
            # the process exited before removing OWNER_FILE. Only an otherwise
            # empty stage with a non-blocking lockable OWNER_FILE may finish.
            with os.scandir(nested_path) as entries:
                names = {entry.name for entry in entries}
            if names != {OWNER_FILE}:
                raise StageDirectoryChanged('Nested staging owner requires explicit recovery')
            try:
                stream = self._open_owner_stream_at(nested_path)
            except (OSError, ValueError) as error:
                raise StageDirectoryChanged('Nested staging owner requires explicit recovery') from error
            try:
                with file_lock(nested_path / OWNER_LOCK, timeout=0, lock_handle=stream):
                    self._check_nested_handle(nested_handle, nested_expected)
                    self.check_owner_stream(stream, base=nested_path)
                    with os.scandir(nested_path) as entries:
                        if {entry.name for entry in entries} != {OWNER_FILE}:
                            raise StageDirectoryChanged('Nested staging owner requires explicit recovery')
                    opened = os.fstat(stream.fileno())
                    owner_identity = (opened.st_dev, opened.st_ino)
            except (TimeoutError, OSError, ValueError) as error:
                raise StageDirectoryChanged('Nested staging owner requires explicit recovery') from error
            finally:
                stream.close()
            self._unlink_file(OWNER_FILE, base=nested_path, expected_identity=owner_identity)
            return

        try:
            raw, _ = self._read_metadata(MARKER, MAX_MARKER_BYTES, base=nested_path)
        except (OSError, ValueError) as error:
            raise StageDirectoryChanged('Nested staging owner requires explicit recovery') from error
        marker = decode_staging_marker(raw)
        if (marker is None or marker['kind'] != kind or marker['prefix'] != prefix
                or not _matches_parent(marker, nested_path.parent)
                or marker.get('owner_identity') is None):
            raise StageDirectoryChanged('Nested staging owner requires explicit recovery')

        try:
            stream = self._open_owner_stream_at(nested_path)
        except (OSError, ValueError) as error:
            raise StageDirectoryChanged('Nested staging owner requires explicit recovery') from error
        try:
            if not owner_identity_matches(marker, stream):
                raise StageDirectoryChanged('Nested staging owner requires explicit recovery')
            try:
                lock = file_lock(nested_path / OWNER_LOCK, timeout=0, lock_handle=stream)
                lock.__enter__()
            except TimeoutError as error:
                raise StageDirectoryChanged('Nested staging owner requires explicit recovery') from error
            try:
                self._check_nested_handle(nested_handle, nested_expected)
                if (self.has_recovery_guard(base=nested_path)
                        or self.has_rollback_backup(base=nested_path)):
                    raise StageDirectoryChanged('Nested staging owner requires explicit recovery')
                self.check_owner_stream(stream, base=nested_path)
                if not owner_identity_matches(marker, stream):
                    raise StageDirectoryChanged('Nested staging owner requires explicit recovery')
                if self._read_metadata(MARKER, MAX_MARKER_BYTES, base=nested_path)[0] != raw:
                    raise StageDirectoryChanged('Nested staging owner requires explicit recovery')
                self._remove_children(nested_path, frozenset((MARKER, OWNER_FILE, RECOVERY_FILE)),
                                      depth, None)
                self._check_nested_handle(nested_handle, nested_expected)
                self.check_owner_stream(stream, base=nested_path)
                if self._read_metadata(MARKER, MAX_MARKER_BYTES, base=nested_path)[0] != raw:
                    raise StageDirectoryChanged('Nested staging owner requires explicit recovery')
                # Retire the public marker while the nested owner lock is held.
                self._unlink_file(MARKER, base=nested_path)
            finally:
                lock.__exit__(None, None, None)
        finally:
            stream.close()
        self._unlink_file(OWNER_FILE, base=nested_path,
                          expected_identity=tuple(marker['owner_identity']))

    def _remove_children(self, path, retained_names, depth, admitted_children=None):
        if depth > 64:
            raise StageDirectoryChanged('Staging cleanup nesting limit exceeded')
        if depth:
            # Direct calls into a nested directory preserve staging metadata
            # before opening any payload handle; _retire_nested_stage explicitly
            # retains the verified stage's own metadata files while draining it.
            for name in ('.export-staging.json', OWNER_FILE, RECOVERY_FILE):
                if name in retained_names:
                    continue
                try:
                    (path / name).lstat()
                except FileNotFoundError:
                    continue
                raise StageDirectoryChanged('Nested staging owner requires explicit recovery')
        from export_staging_retirement import DIRECTORY
        try:
            (path / DIRECTORY).lstat()
        except FileNotFoundError:
            pass
        else:
            raise StageDirectoryChanged('Nested export registry requires explicit recovery')
        nested_names = []
        regular_names = []
        with os.scandir(path) as entries:
            for entry in entries:
                if entry.name in retained_names:
                    continue
                if entry.name == DIRECTORY:
                    raise StageDirectoryChanged('Nested export registry requires explicit recovery')
                child_path = path / entry.name
                try:
                    child_stat = os.stat(child_path, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                is_plain_dir = (stat.S_ISDIR(child_stat.st_mode)
                                and not getattr(child_stat, 'st_file_attributes', 0) & 0x400)
                if is_plain_dir and self._has_staging_metadata(child_path):
                    nested_names.append(entry.name)
                else:
                    regular_names.append(entry.name)
        # Retire nested stages before touching outer payloads so a live, torn,
        # or foreign nested stage fails closed without deleting outer siblings.
        for name in (*nested_names, *regular_names):
            self.check()
            child_path = path / name
            if admitted_children is None:
                before = os.stat(child_path, follow_symlinks=False)
                expected = before.st_dev, before.st_ino
            else:
                names = child_path.relative_to(self.path).parts
                expected = admitted_children.get(names)
                if expected is None:
                    raise StageDirectoryChanged('Staging child was not admitted at creation')
            child = _Handle(self.api, child_path, delete=True)
            try:
                info = child.information()
                if _identity(info) != expected:
                    raise StageDirectoryChanged('Staging child was replaced')
                if info.attributes & 0x10 and not info.attributes & 0x400:
                    if self._has_staging_metadata(child_path):
                        if admitted_children is not None:
                            raise StageDirectoryChanged('Nested staging owner requires explicit recovery')
                        self._retire_nested_stage(child_path, child, expected, depth + 1)
                    else:
                        self._remove_children(child_path, frozenset(), depth + 1,
                                              admitted_children)
                child.delete()
            finally:
                child.close()

    def unlink(self, name):
        if not _member(name):
            raise ValueError('Invalid staging member')
        self.check()
        if self.has_recovery_guard():
            raise StageDirectoryChanged('Staging recovery guard requires explicit recovery')
        self._unlink_file(name)

    def retire_marker_for_recovery(self, name):
        """Retire only the public marker after preservation is durable.

        Ordinary deletion remains forbidden once a recovery guard exists.  A
        preserved stage must nevertheless lose its public marker so scanners
        cannot mistake it for abandoned, reclaimable output.  A missing guard
        fails closed, and a concurrent guard removal still leaves the missing
        public marker as an independent preservation signal.
        """
        if name != '.export-staging.json':
            raise ValueError('Invalid staging recovery marker')
        self.check()
        if not self.has_recovery_guard():
            raise StageDirectoryChanged('Staging recovery guard is missing')
        self._unlink_file(name)

    def _unlink_file(self, name, *, base=None, expected_identity=None):
        child = _Handle(self.api, (self.path if base is None else base) / name, delete=True)
        try:
            info = child.information()
            if info.attributes & (0x10 | 0x400):
                raise StageDirectoryChanged('Staging metadata is a directory')
            if expected_identity is not None and _identity(info) != expected_identity:
                raise StageDirectoryChanged('Staging metadata was replaced')
            child.delete()
        finally:
            child.close()

    def has_rollback_backup(self, *, base=None):
        self.check()
        root = self.path if base is None else base
        try:
            guard = _Handle(self.api, root / 'old')
        except FileNotFoundError:
            return False
        try:
            info = guard.information()
            if not info.attributes & 0x10 or info.attributes & 0x400:
                return True
            with os.scandir(root / 'old') as entries:
                populated = next(entries, None) is not None
            self.check()
            return populated
        finally:
            guard.close()

    def remove_empty_directory(self):
        self.check()
        if self.has_recovery_guard():
            raise StageDirectoryChanged('Staging recovery guard requires explicit recovery')
        assert self.stage is not None  # check() requires an active staging handle.
        self.stage.delete()

    def has_recovery_guard(self, *, base=None):
        self.check()
        root = self.path if base is None else base
        try:
            (root / '.export-staging-recovery').lstat()
        except FileNotFoundError:
            return False
        return True

    def create_recovery_guard(self, name):
        if name != '.export-staging-recovery':
            raise ValueError('Invalid staging recovery guard')
        self.check()
        with (self.path / name).open('xb') as stream:
            stream.write(b'1')
            stream.flush()
            os.fsync(stream.fileno())


def _member(name):
    return (type(name) is str and bool(name) and name not in ('.', '..')
            and not any(character in name for character in ('/', '\\', '\x00', ':')))
