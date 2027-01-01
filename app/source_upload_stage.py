"""Descriptor-owned upload payloads; route integration is kept separate."""
import ctypes
import errno
import hashlib
import os
from pathlib import Path
import secrets
import stat
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING, Any
import weakref

from windows_file_identity import ensure_windows_file_identity

ensure_windows_file_identity()

_stages = weakref.WeakSet()
_stages_lock = threading.RLock()

# Bounded native-rename retry (issue #1784): transient ERROR_SHARING_VIOLATION
# (32) only, mirroring atomic_json_write's retry style (utils.py): 5 attempts
# with 0.05s doubling backoff, at most 0.75s total wait.
_WINDOWS_RENAME_ATTEMPTS = 5
_WINDOWS_RENAME_RETRY_DELAY_SECONDS = 0.05


class UploadPublicationHeldError(PermissionError):
    """Publication did not commit: another program held the stage file.

    Raised only after the native Windows rename exhausts its bounded
    sharing-violation retry. ``winerror`` stays 32. An OSError subclass so
    direct callers relying on OSError still work; callers that distinguish
    unknown-commit outcomes keep treating this as known non-commit
    (``publication_started`` stays False, nothing was published).

    ``winerror`` is a native C-level attribute set after construction, so
    pickle's default reduce would drop it. Preserve it explicitly: a caller
    that serializes the failure must still see why the rename was refused.
    """

    def __reduce__(self):
        return (type(self), self.args,
                {'winerror': getattr(self, 'winerror', None)})

    def __setstate__(self, state):
        if state.get('winerror') is not None:
            self.winerror = state['winerror']


def get_upload_stage_accounting(directory):
    """Return names to exclude and authoritative bytes owned by live streams."""
    inventory = get_upload_stage_inventory(directory)
    return inventory['names'], inventory['bytes']


def get_upload_stage_inventory(directory):
    """Return a single live-stage snapshot including anonymous stage count."""
    root = Path(directory).resolve()
    with _stages_lock:
        active = [stage for stage in _stages
                  if stage.directory == root and stage._stream is not None]
        return dict(names={stage._accounting_name for stage in active
                           if stage._accounting_name is not None},
                    bytes=sum(stage.size for stage in active), count=len(active))


class _RenameInfo(ctypes.Structure):
    _fields_ = [('replace', ctypes.c_ubyte), ('root', ctypes.c_void_p),
               ('length', ctypes.c_uint32), ('name', ctypes.c_wchar * 1)]


def _destination_name(name):
    if (not isinstance(name, str) or not name or name in ('.', '..')
            or name.startswith('.') or name.endswith((' ', '.'))
            or any(char in name for char in '/\\\0<>:"|?*')
            or any(ord(char) < 32 or ord(char) == 127 for char in name)):
        raise ValueError('Invalid source upload destination')
    stem = name.split('.')[0].casefold()
    if stem in {'con', 'prn', 'aux', 'nul', *(f'com{i}' for i in range(1, 10)),
                *(f'lpt{i}' for i in range(1, 10))}:
        raise ValueError('Invalid source upload destination')
    return name


class OwnedSourceUploadStage:
    """Keep a bounded payload's descriptor until a native publication operation.

    POSIX payloads have no staging pathname. Windows keeps an owner handle
    denying data writes and renames; added links are checked before and after
    handle-based rename. This is not protection from arbitrary mutations of an
    already-public file after handoff. Unsupported filesystem primitives fail
    without a path-based copy/rename fallback.
    """
    def __init__(self, directory, *, byte_limit):
        if type(byte_limit) is not int or byte_limit < 0:
            raise ValueError('Invalid upload stage byte limit')
        self.byte_limit = byte_limit
        self._stream: Any = None
        self._directory_fd: Any = None
        self._guard = None
        self._api: Any = None
        self._sealed = None
        self._sealed_digest = None
        self._size = 0
        self._written_hash = hashlib.sha256()
        self._digest = None
        self._published_path = None
        self._accounting_name = None
        self.publication_started = False
        named = Path(os.path.abspath(directory))
        before = named.lstat()
        if not stat.S_ISDIR(before.st_mode) or stat.S_ISLNK(before.st_mode):
            raise ValueError('Upload storage must be a real directory')
        if os.name == 'nt':
            from direct_path_admission import is_plain_path
            if not is_plain_path(named):
                raise ValueError('Upload storage must not use reparse ancestors')
        self.directory = named.resolve(strict=True)
        current = self.directory.lstat()
        self._root_identity = (before.st_dev, before.st_ino)
        if (current.st_dev, current.st_ino) != self._root_identity:
            raise ValueError('Upload storage changed during admission')
        try:
            if os.name == 'nt':
                self._open_windows()
            else:
                flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                self._directory_fd = os.open(self.directory, flags)
                self._check_root()
                if sys.platform.startswith('linux'):
                    if not hasattr(os, 'O_TMPFILE'):
                        raise OSError(errno.ENOTSUP, 'Unnamed upload staging is unavailable')
                    descriptor = os.open(self.directory, os.O_RDWR | os.O_TMPFILE, 0o600)
                    try:
                        self._stream = os.fdopen(descriptor, 'w+b')
                    except BaseException:
                        os.close(descriptor)
                        raise
                elif sys.platform == 'darwin':
                    self._stream = tempfile.TemporaryFile(dir=self.directory)
                else:
                    raise OSError(errno.ENOTSUP, 'Descriptor upload publication is unavailable')
                # The native anonymous extent was created through a pathname.
                # Revalidate the pinned root before returning a writable stage,
                # closing the admission/create race without exposing payload bytes.
                self._check_root()
                if os.fstat(self._stream.fileno()).st_nlink != 0:
                    raise ValueError('Upload staging must be unnamed')
            with _stages_lock:
                _stages.add(self)
        except BaseException:
            self.close()
            raise

    def _open_windows(self):
        if TYPE_CHECKING:
            msvcrt: Any = None
        else:
            import msvcrt
        from windows_export_staging_directory import WindowsBookRoot, _api
        native: Any = ctypes  # the stubs give these names to Windows only
        self._api = _api()
        self._guard = WindowsBookRoot(self.directory, self._root_identity)
        self._guard.__enter__()
        for _ in range(64):
            path = self.directory / ('.source-upload-' + secrets.token_hex(8) + '.part')
            handle = self._api.CreateFileW(str(path), 0xC0010080, 1, None, 1, 0x00200000, None)
            if handle != ctypes.c_void_p(-1).value:
                self._accounting_name = path.name
                break
            error = native.get_last_error()
            if error not in (80, 183):
                raise native.WinError(error)
        else:
            raise FileExistsError('Could not reserve an upload stage')
        descriptor = None
        try:
            descriptor = msvcrt.open_osfhandle(handle, os.O_RDWR | getattr(os, 'O_BINARY', 0))
            self._stream = os.fdopen(descriptor, 'w+b')
        except BaseException:
            try:
                delete = ctypes.c_ubyte(1)
                if not self._api.SetFileInformationByHandle(handle, 4, ctypes.byref(delete), 1):
                    raise native.WinError(native.get_last_error())
            finally:
                if descriptor is not None:
                    os.close(descriptor)
                else:
                    self._api.CloseHandle(handle)
            raise

    def _check_root(self):
        if self._guard is not None:
            self._guard.check()
        else:
            opened = os.fstat(self._directory_fd)
            current = self.directory.lstat()
            if (not stat.S_ISDIR(current.st_mode) or stat.S_ISLNK(current.st_mode)
                    or (opened.st_dev, opened.st_ino) != self._root_identity
                    or (current.st_dev, current.st_ino) != self._root_identity):
                raise ValueError('Upload storage changed during publication')

    @property
    def published_path(self):
        return self._published_path

    @property
    def size(self):
        return self._size

    def write(self, data):
        if self._stream is None or self._sealed is not None:
            raise ValueError('Upload stage is not writable')
        if not isinstance(data, bytes):
            raise TypeError('Upload stage accepts bytes')
        if len(data) > self.byte_limit - self._size:
            raise ValueError('Source upload exceeds its byte limit')
        self._stream.seek(0, os.SEEK_END)
        written = self._stream.write(data)
        if written != len(data):
            raise OSError('Incomplete upload stage write')
        self._written_hash.update(data)
        self._size += written
        return written

    def _get_extent_digest(self, error_message):
        self._stream.seek(0)
        digest, length = hashlib.sha256(), 0
        while length < self._size:
            block = self._stream.read(min(65536, self._size - length))
            if not block:
                raise ValueError(error_message)
            length += len(block)
            digest.update(block)
        if self._stream.read(1):
            raise ValueError(error_message)
        return digest.hexdigest()

    def read_bytes(self):
        if self._stream is None:
            raise ValueError('Upload stage is closed')
        self._stream.flush()
        self._stream.seek(0)
        raw = self._stream.read(self._size + 1)
        if len(raw) != self._size or len(raw) > self.byte_limit:
            raise ValueError('Upload stage extent changed')
        if self._sealed_digest is not None and hashlib.sha256(raw).hexdigest() != self._sealed_digest:
            raise ValueError('Upload stage extent changed')
        return raw

    def iter_blocks(self, block_size=65536):
        """Yield the sealed extent in bounded blocks without closing the stage.

        The caller retains close(). The extent is validated before the first
        block and after normal exhaustion, and no block extends past the
        recorded size. A changed extent raises instead of yielding it.
        """
        if type(block_size) is not int or not 64 <= block_size <= 1024**2:
            raise ValueError('Invalid upload stage block size')
        if self._stream is None:
            raise ValueError('Upload stage is closed')
        if self._sealed is None:
            self.seal()
        self._check_root()
        info = os.fstat(self._stream.fileno())
        if (self._version(info) != self._sealed
                or info.st_nlink != (1 if os.name == 'nt' else 0)):
            raise ValueError('Upload stage changed while reading')
        self._stream.seek(0)
        total, observed = 0, hashlib.sha256()
        while total < self._size:
            block = self._stream.read(min(block_size, self._size - total))
            if not block:
                raise ValueError('Upload stage changed while reading')
            observed.update(block)
            total += len(block)
            yield block
        self._check_root()
        info = os.fstat(self._stream.fileno())
        # Verify the extent digest as well as stat metadata so same-size
        # in-place rewrites on coarse-clock filesystems are never missed (#4680).
        if (total != self._size
                or self._version(info) != self._sealed
                or info.st_nlink != (1 if os.name == 'nt' else 0)
                or observed.hexdigest() != self._sealed_digest
                or self._get_extent_digest('Upload stage changed while reading') != self._sealed_digest):
            raise ValueError('Upload stage changed while reading')

    def sha256(self):
        if self._digest is not None:
            return self._digest
        if self._sealed is None:
            self.seal()
        if self._stream is None:
            raise ValueError('Upload stage is closed')
        self._stream.seek(0)
        digest, length = hashlib.sha256(), 0
        while block := self._stream.read(1024 * 1024):
            length += len(block)
            if length > self.byte_limit:
                raise ValueError('Upload stage extent changed')
            digest.update(block)
        computed = digest.hexdigest()
        if (length != self._size
                or self._version(os.fstat(self._stream.fileno())) != self._sealed
                or computed != self._sealed_digest):
            raise ValueError('Upload stage changed while hashing')
        self._digest = computed
        return self._digest

    @staticmethod
    def _version(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

    def seal(self):
        if self._stream is None:
            raise ValueError('Upload stage is closed')
        self._stream.flush()
        os.fsync(self._stream.fileno())
        info = os.fstat(self._stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_size != self._size
                or info.st_size > self.byte_limit or info.st_nlink != (1 if os.name == 'nt' else 0)):
            raise ValueError('Upload stage changed before publication')
        self._check_root()
        self._sealed = self._version(info)
        self._sealed_digest = self._written_hash.hexdigest()

    def _rename_windows(self, destination):
        if TYPE_CHECKING:
            msvcrt: Any = None
        else:
            import msvcrt
        native: Any = ctypes
        name = str(destination).encode('utf-16-le')
        buffer = ctypes.create_string_buffer(_RenameInfo.name.offset + len(name) + 2)
        info = ctypes.cast(buffer, ctypes.POINTER(_RenameInfo)).contents
        info.replace, info.root, info.length = 0, None, len(name)
        ctypes.memmove(ctypes.addressof(buffer) + _RenameInfo.name.offset, name, len(name))
        handle = msvcrt.get_osfhandle(self._stream.fileno())
        if not self._api.SetFileInformationByHandle(handle, 3, buffer, len(buffer)):
            error = native.get_last_error()
            if error in (80, 183):
                raise FileExistsError(error, 'Upload destination exists')
            raise native.WinError(error)

    def _rename_windows_with_retry(self, destination):
        """Rename natively, retrying only ERROR_SHARING_VIOLATION (32).

        Each attempt re-runs the same safety checks publish() made
        (root, sealed version, link count) before attempting, so a stage
        that changed during the wait is refused rather than published.
        Every other error — including destination-exists 80/183 — propagates
        unchanged after a single attempt. When 32 persists through all
        bounded attempts the rename has not committed: raise
        UploadPublicationHeldError with ``publication_started`` untouched.
        """
        last_error = None
        for attempt in range(_WINDOWS_RENAME_ATTEMPTS):
            self._check_root()
            info = os.fstat(self._stream.fileno())
            # Same platform rule as publish(): a Windows stage owns one link,
            # a POSIX stage is an unnamed descriptor (zero links). Keeping the
            # rule platform-aware leaves the helper testable against a real
            # POSIX stage instead of refusing before the first attempt.
            if (self._version(info) != self._sealed
                    or info.st_nlink != (1 if os.name == 'nt' else 0)
                    or self._get_extent_digest('Upload stage changed after validation') != self._sealed_digest):
                raise ValueError('Upload stage changed after validation')
            try:
                self._rename_windows(destination)
                return
            except OSError as error:
                if getattr(error, 'winerror', None) != 32:
                    raise
                last_error = error
                if attempt + 1 >= _WINDOWS_RENAME_ATTEMPTS:
                    break
                time.sleep(_WINDOWS_RENAME_RETRY_DELAY_SECONDS * (2 ** attempt))
        held = UploadPublicationHeldError(
            errno.EACCES, 'Upload file is held by another program')
        held.winerror = 32
        raise held from last_error

    def _delete_windows_link(self):
        if TYPE_CHECKING:
            msvcrt: Any = None
        else:
            import msvcrt
        native: Any = ctypes
        delete = ctypes.c_ubyte(1)
        handle = msvcrt.get_osfhandle(self._stream.fileno())
        if not self._api.SetFileInformationByHandle(handle, 4, ctypes.byref(delete), 1):
            raise native.WinError(native.get_last_error())

    def publish(self, name):
        name = _destination_name(name)
        if self._sealed is None:
            self.seal()
        if self._stream is None or self._published_path is not None:
            raise ValueError('Upload stage is not available for publication')
        destination = self.directory / name
        if os.name == 'nt':
            # Windows delegates every attempt's validation to the retry
            # helper below (same checks, repeated before each retry).
            self._rename_windows_with_retry(destination)
            self._accounting_name = name
            self.publication_started = True
            # A native rename makes the source visible. Record that outcome
            # before any later metadata operation can fail so request cleanup
            # never mistakes the published link for an unpublished stage.
            self._published_path = str(destination)
            if os.fstat(self._stream.fileno()).st_nlink != 1:
                self._delete_windows_link()  # remove only the unaccepted owned link
                self._published_path = None
                try:
                    self.close()
                except BaseException as error:
                    raise ValueError(
                        'Upload stage acquired an alias during publication') from error
                raise ValueError('Upload stage acquired an alias during publication')
            self._close_stream()
            return self._published_path
        self._check_root()
        info = os.fstat(self._stream.fileno())
        if (self._version(info) != self._sealed
                or info.st_nlink != 0
                or self._get_extent_digest('Upload stage changed after validation') != self._sealed_digest):
            raise ValueError('Upload stage changed after validation')
        if sys.platform.startswith('linux'):
            os.link('/proc/self/fd/' + str(self._stream.fileno()), name,
                    dst_dir_fd=self._directory_fd, follow_symlinks=True)
            self.publication_started = True
        else:
            library = ctypes.CDLL(None, use_errno=True)
            clone = getattr(library, 'fclonefileat', None)
            if clone is None:
                raise OSError(errno.ENOTSUP, 'Descriptor upload cloning is unavailable')
            clone.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
            clone.restype = ctypes.c_int
            if clone(self._stream.fileno(), self._directory_fd, os.fsencode(name), 0) != 0:
                raise OSError(ctypes.get_errno(), 'Descriptor upload cloning failed')
            self.publication_started = True
        if os.name != 'nt':
            self._accounting_name = name
            self._published_path = str(destination)
        self._close_stream()
        return self._published_path

    def sync_directory(self):
        self._check_root()
        if self._directory_fd is not None:
            os.fsync(self._directory_fd)
        else:
            from adapter_publication import sync_adapter_directory
            sync_adapter_directory(str(self.directory))

    def _close_stream(self):
        if self._stream is not None:
            try:
                self._stream.close()
            finally:
                if self._stream.closed:
                    self._stream = None

    def close(self):
        try:
            if os.name == 'nt' and self._stream is not None and not self.publication_started:
                self._delete_windows_link()
        finally:
            try:
                self._close_stream()
            finally:
                try:
                    if self._directory_fd is not None:
                        descriptor, self._directory_fd = self._directory_fd, None
                        os.close(descriptor)
                finally:
                    try:
                        if self._guard is not None:
                            guard, self._guard = self._guard, None
                            guard.__exit__(None, None, None)
                    finally:
                        if self._stream is None:
                            with _stages_lock:
                                _stages.discard(self)
