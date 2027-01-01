"""Shared journal constants, path identity checks, and cleanup observations."""

import contextlib
import asyncio
import errno
import threading
import hashlib
import json
import os
import re
import stat
import sys
import uuid
from json_depth import loads_bounded
from dataclasses import dataclass, field
from pathlib import Path
from adapter_publication import get_adapter_bundle_sha256, sync_adapter_directory

JOURNAL = '.active_book_transaction.json'
COMMIT_INTENT = JOURNAL + '.commit-intent'
DISPATCH_INTENT = JOURNAL + '.dispatch-intent'
DISPATCH_PROOF = JOURNAL + '.dispatch-proof'
_SCRIPT_STARTUP_CANCEL = '.script-startup-cancel.json'
SCRIPT_LAST_ADMITTED_RUN_ID = 'script_generation_last_admitted_run_id'
_BOOK_INTENTS = (COMMIT_INTENT, DISPATCH_INTENT, DISPATCH_PROOF)
_BOOK_METADATA_NAMES = {
    name.casefold() for name in (JOURNAL, JOURNAL + '.lock', *_BOOK_INTENTS, _SCRIPT_STARTUP_CANCEL)
}
MAX_BOOK_JOURNAL_BYTES = 32 * 1024**2
MAX_BOOK_SNAPSHOT_STATE_BYTES = 4 * 1024**2
MAX_BOOK_SNAPSHOT_VOICE_BYTES = 64 * 1024**2
MAX_BOOK_SNAPSHOT_SCRIPT_BYTES = 512 * 1024**2
MAX_LEGACY_CLEANUP_ENTRIES = 65536

class BookJournalPublicationUncertain(ValueError):
    """Journal replacement may have occurred; preserve transaction evidence."""

class _BookExchangeOutcome(Exception):
    """What an exchange observed, so a caller never re-guesses by stat-ing
    again: 'before' and 'after' the swap, and 'undone' after the undo, each
    ((dev, ino) at source, (dev, ino) at destination) or None."""

    def __init__(self, message, *, before=None, after=None, undone=None):
        super().__init__(message)
        self.before, self.after, self.undone = before, after, undone

class BookExchangeDiverged(_BookExchangeOutcome, ValueError):
    """An exchange met a pair that was not the journal's and made exactly
    one more exchange of the same two names (#1660).

    Every object is alive at one of the two names and nothing was
    overwritten, but the names need NOT hold what they held before the
    call: a writer racing either syscall can leave the pair swapped, and the
    workspace name holding the original. Classify from the evidence on the
    exception (or the journal), never from this exception alone."""

class BookExchangeParked(_BookExchangeOutcome, BookJournalPublicationUncertain):
    """An exchange may have happened and could not be proven or undone. Both
    names are left as they are; nothing was overwritten or deleted. Like
    BookJournalPublicationUncertain, it is never an ordinary refusal: the
    state is for recovery, not for quarantine."""

class BookJournalMigrationRequired(ValueError):
    """A well-formed legacy v1 journal: only an explicit migration may act on it."""

BOOK_JOURNAL_MIGRATION_DETAIL = (
    'The saved book journal needs explicit migration; inspect it with the book recovery tool before continuing.')
BOOK_JOURNAL_UNCERTAIN_DETAIL = (
    'The book journal could not be confirmed and its evidence was preserved; inspect it with the book recovery tool before retrying.')
BOOK_EXCHANGE_DIVERGED_DETAIL = (
    'The book journal names changed during an exchange; inspect it with the book recovery tool before retrying.')
BOOK_STORAGE_FAILURE_DETAIL = 'Book storage could not be accessed; check the server log and retry.'
BOOK_DISK_FULL_KEY = 'error.voice.disk_full'
BOOK_DISK_FULL_DETAIL = 'The disk is full. Free up space and try again.'
_WINERROR_DISK_FULL = 112

def _is_disk_full_error(error):
    """True when error or its exception chain is an OS disk-full failure."""
    seen = set()
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, OSError) and (
                current.errno == errno.ENOSPC
                or getattr(current, 'winerror', None) == _WINERROR_DISK_FULL):
            return True
        next_error = current.__cause__
        if next_error is None and not current.__suppress_context__:
            next_error = current.__context__
        current = next_error
    return False

@dataclass(frozen=True)
class BookFaultResponse:
    """One route-level answer for a book admission, recovery or storage fault."""

    status_code: int
    detail: str
    key: str | None = None
    values: dict = field(default_factory=dict)

def _get_book_scope_owner():
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    return os.getpid(), threading.get_ident(), task

def _capture_target_parent_identities(root_fd, relative):
    """Capture a no-follow POSIX parent chain using a bounded number of fds.

    A missing suffix is recorded as None; any later appearance is a change.
    This is evidence for a transaction, not authority to delete anything.
    """
    if (os.name == 'nt' or os.open not in os.supports_dir_fd
            or not hasattr(os, 'O_DIRECTORY') or not hasattr(os, 'O_NOFOLLOW')):
        raise OSError(errno.ENOTSUP, 'Anchored parent capture is unavailable')
    if not isinstance(relative, str):
        raise ValueError('Invalid book artifact path')
    path = Path(relative)
    if (path.is_absolute() or not path.parts
            or '..' in path.parts or len(path.parts) > 128):
        raise ValueError('Invalid book artifact path')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    current = os.dup(root_fd)
    identities = []
    missing = False
    try:
        info = os.fstat(current)
        identities.append([info.st_dev, info.st_ino])
        for component in path.parts[:-1]:
            if missing:
                identities.append(None)
                continue
            try:
                child = os.open(component, flags, dir_fd=current)
            except FileNotFoundError:
                missing = True
                identities.append(None)
                continue
            os.close(current)
            current = child
            info = os.fstat(current)
            identities.append([info.st_dev, info.st_ino])
        return identities
    finally:
        os.close(current)

WINDOWS_PARENT_SCHEME = 'windows-path'

# Retained recovery evidence (#1660): never a workspace, never deleted. Both
# share the reserved .book-switch- prefix, so no book target may use them.
QUARANTINE_PREFIX = '.book-switch-quarantine-'
MIGRATION_PREFIX = '.book-switch-migration-'
QUARANTINE_RECEIPT = 'receipt.json'
QUARANTINE_JOURNAL = 'journal.json'
QUARANTINE_WORKSPACE = 'workspace'
_QUARANTINE_NAME = re.compile(re.escape(QUARANTINE_PREFIX) + r'([0-9a-f]{8})-[0-9a-f]{8}')
_MIGRATION_NAME = re.compile(re.escape(MIGRATION_PREFIX) + r'([0-9a-f]{8})-[0-9a-f]{8}')

# Leftovers a crash can leave before anything of ours moved (#1660 step 5).
# Full-match only: a near-miss name is never treated as a switch's own.  POSIX
# names a workspace with uuid4().hex (32 hex); Windows creates it with
# tempfile.mkdtemp (8 lowercase alphanumerics), so accept both there.
_STAGING_LEFTOVER_NAME = re.compile(
    r'\.book-switch-(?:[0-9a-f]{32}|[a-z0-9_]{8})' if os.name == 'nt'
    else r'\.book-switch-[0-9a-f]{32}')

# Versions before #3839 used 32 digits. Both are leftovers of a stopped write.
_JOURNAL_TEMPORARY_NAME = re.compile(
    r'(?:' + '|'.join(map(re.escape, (JOURNAL, *_BOOK_INTENTS, _SCRIPT_STARTUP_CANCEL)))
    + r')\.new-(?:[0-9a-f]{8}|[0-9a-f]{32})')

def _get_journal_temporary_name(name):
    """Short, because Windows limits the whole path. An existing file is refused, never replaced."""
    return f'{name}.new-{uuid.uuid4().hex[:8]}'

def _capture_target_parent_identities_path(root, relative):
    """Capture a parent chain by path for Windows, which has no dir_fd (#1660).

    Same shape as the POSIX chain: the root's [dev, ino], then one entry per
    parent component, None from the first missing one. A component that is
    not a plain directory (a file, a symlink, or a reparse point such as a
    junction) is refused rather than recorded.

    Path-based, so this is detection evidence for crash recovery, not a
    boundary: during a move the rename-denying parent guard is the boundary.
    The evidence is only as strong as the filesystem's directory file IDs
    (stable on NTFS; a volume reporting st_ino 0 gives no protection).
    """
    if not isinstance(relative, str):
        raise ValueError('Invalid book artifact path')
    path = Path(relative)
    # anchor/drive: on Windows '/x' and 'C:x' are not "absolute" but escape the root.
    if (path.is_absolute() or path.anchor or path.drive or not path.parts
            or '..' in path.parts or len(path.parts) > 128):
        raise ValueError('Invalid book artifact path')

    def identity(info):
        reparse = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)
        if (not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)
                or getattr(info, 'st_file_attributes', 0) & reparse):
            raise ValueError('Book artifact parent is not a plain directory')
        return [info.st_dev, info.st_ino]
    current = Path(root)
    identities = [identity(os.lstat(current))]
    missing = False
    for component in path.parts[:-1]:
        if missing:
            identities.append(None)
            continue
        current = current / component
        try:
            info = os.lstat(current)
        except (FileNotFoundError, NotADirectoryError):
            missing = True
            identities.append(None)
            continue
        identities.append(identity(info))
    return identities

def _validate_parent_identity_scheme(data, platform=None):
    """Refuse parent chains this platform cannot recheck (#1660).

    No scheme with chains means POSIX no-follow evidence; "windows-path" means
    path-captured Windows evidence. Each can only be rechecked where it was
    captured: a POSIX st_ino never matches a Windows file ID, so checking it
    would misreport "parent changed"."""
    platform = os.name if platform is None else platform
    chains, scheme = data.get('target_parent_identities'), data.get('target_parent_identity_scheme')
    if scheme not in (None, WINDOWS_PARENT_SCHEME):
        raise ValueError('Invalid active-book parent identity evidence')
    if chains is None:
        if scheme is not None:
            raise ValueError('Invalid active-book parent identity evidence')
        return
    if (scheme == WINDOWS_PARENT_SCHEME) != (platform == 'nt'):
        raise ValueError('Book artifact parent evidence cannot be rechecked on this platform; '
                         'recovery evidence was preserved')

def _require_target_parent_identities(root_fd, relative, expected):
    """Refuse a changed or substituted parent chain without following links."""
    try:
        current = _capture_target_parent_identities(root_fd, relative)
    except OSError as error:
        if error.errno == errno.ENOTSUP:
            raise
        raise ValueError(
            'Book artifact parent changed; recovery evidence was preserved') from error
    if current != expected:
        raise ValueError('Book artifact parent changed; recovery evidence was preserved')

def _validate_target_parent_identity_evidence(names, evidence, *, cancel_check=None):
    """Validate persisted no-follow parent chains before using them as evidence."""
    if not isinstance(evidence, list) or len(evidence) != len(names):
        raise ValueError('Invalid active-book parent identity evidence')
    for name, chain in zip(names, evidence):
        _check_stream_cancellation(cancel_check)
        if not isinstance(chain, list) or len(chain) != len(Path(name).parts):
            raise ValueError('Invalid active-book parent identity evidence')
        missing = False
        for index, identity in enumerate(chain):
            if identity is None:
                if index == 0:
                    raise ValueError('Invalid active-book parent identity evidence')
                missing = True
            elif (missing or not isinstance(identity, list) or len(identity) != 2
                    or any(type(value) is not int or value < 0 for value in identity)):
                raise ValueError('Invalid active-book parent identity evidence')

def _require_transaction_parent_identities(root, names, evidence, *, root_fd=None, cancel_check=None):
    """Recheck every persisted parent chain through the admitted root handle.

    Windows has no dir_fd, so it rechecks the same chain by path (#1660)."""
    if os.name == 'nt':
        for name in names:
            _check_stream_cancellation(cancel_check)
            if not isinstance(name, str):
                raise ValueError('Invalid book artifact path')
        _validate_target_parent_identity_evidence(names, evidence, cancel_check=cancel_check)
        for name, expected in zip(names, evidence):
            _check_stream_cancellation(cancel_check)
            try:
                current = _capture_target_parent_identities_path(root, name)
            except (OSError, ValueError) as error:
                raise ValueError('Book artifact parent changed; recovery evidence was preserved') from error
            if current != expected:
                raise ValueError('Book artifact parent changed; recovery evidence was preserved')
        return
    if (os.open not in os.supports_dir_fd
            or not hasattr(os, 'O_DIRECTORY') or not hasattr(os, 'O_NOFOLLOW')):
        raise OSError(errno.ENOTSUP, 'Anchored parent capture is unavailable')
    for name in names:
        _check_stream_cancellation(cancel_check)
        if not isinstance(name, str):
            raise ValueError('Invalid book artifact path')
        path = Path(name)
        if (path.is_absolute() or not path.parts
                or '..' in path.parts or len(path.parts) > 128):
            raise ValueError('Invalid book artifact path')
    _validate_target_parent_identity_evidence(names, evidence, cancel_check=cancel_check)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptor = os.dup(root_fd) if root_fd is not None else os.open(root, flags)
    try:
        root_info = os.fstat(descriptor)
        root_identity = [root_info.st_dev, root_info.st_ino]
        for name, expected in zip(names, evidence):
            _check_stream_cancellation(cancel_check)
            if len(Path(name).parts) == 1:
                # Every root-level target shares this pinned directory. The
                # evidence still needs checking, but reopening it per target
                # cannot provide a different observation within this walk.
                if expected != [root_identity]:
                    raise ValueError('Book artifact parent changed; recovery evidence was preserved')
            else:
                _require_target_parent_identities(descriptor, name, expected)
    finally:
        os.close(descriptor)

@dataclass
class _BookScope:
    root: str
    owner: tuple
    identity: tuple
    active: bool = True
    spelling: str | None = None

def _check_stream_cancellation(cancel_check):
    if cancel_check is not None and cancel_check():
        from audio_generation_owner import AudioGenerationCancelled
        raise AudioGenerationCancelled()

def _stage_book_stream(path, source, mode, cancel_check, *, on_open=None, on_finish=None, directory_fd=None):
    """Copy a declared extent without buffering it, and refuse mismatched bytes."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0),
                         mode, dir_fd=directory_fd)
    try:
        _write_staged_stream(descriptor, source, mode, cancel_check, on_open, path, directory_fd)
    finally:
        if os.name == 'nt' and on_finish is not None:
            # Pin the object through the write-handle close. Windows does not
            # promise final write timestamps until that handle has closed.
            from windows_export_staging_directory import _api, _Handle, _identity
            guard = None
            try:
                guard = _Handle(_api(), path)
            except BaseException:
                os.close(descriptor)
                raise
            try:
                os.close(descriptor)
                info = Path(path).lstat()
                if (info.st_dev, info.st_ino) != _identity(guard.information()):
                    raise ValueError('Book staging file changed after writing')
                on_finish(info)
            finally:
                guard.close()
        else:
            try:
                if on_finish is not None:
                    on_finish(os.fstat(descriptor))
            finally:
                os.close(descriptor)
    if directory_fd is not None:
        os.fsync(directory_fd)
    else:
        sync_adapter_directory(str(path.parent))

def _write_staged_stream(descriptor, source, mode, cancel_check, on_open, path, directory_fd):
    digest, count = hashlib.sha256(), 0
    # Keep the creation descriptor open until the buffered writer has closed
    # and flushed, so the final version comes from the original file.
    with os.fdopen(descriptor, 'wb', closefd=False) as output:
        if on_open is not None:
            on_open(os.fstat(output.fileno()))
        try:
            if hasattr(os, 'fchmod'):
                os.fchmod(output.fileno(), mode)
            elif directory_fd is not None:
                raise OSError(errno.ENOTSUP, 'Descriptor-relative staging requires fchmod')
            else:
                os.chmod(path, mode)
            while count < source.size:
                _check_stream_cancellation(cancel_check)
                requested = min(1024 * 1024, source.size - count)
                block = source.stream.read(requested)
                if not isinstance(block, bytes) or not block or len(block) > requested:
                    raise ValueError('Book stream ended early or returned invalid bytes')
                output.write(block)
                digest.update(block)
                count += len(block)
            _check_stream_cancellation(cancel_check)
            trailing = source.stream.read(1)
            if not isinstance(trailing, bytes) or trailing:
                raise ValueError('Book stream exceeds its declared size')
            if digest.hexdigest() != source.sha256:
                raise ValueError('Book stream differs from its declared identity')
            output.flush()
            os.fsync(output.fileno())
        finally:
            # Windows may not expose the stable named file identity until the
            # first writes have completed. Refresh ownership while the same
            # exclusive creation handle is still open, including on failure.
            if on_open is not None:
                on_open(os.fstat(output.fileno()))

def _book_info_version(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
            info.st_ctime_ns, info.st_mode, info.st_nlink)

def _book_target_version(path):
    return _book_info_version(path.lstat())

# "This platform or filesystem cannot do it" stays an OSError: callers treat
# ENOTSUP as a capability refusal. (Windows: ENOTSUP 129, EOPNOTSUPP 10045.)
_UNSUPPORTED_BOOK_IO_ERRORS = frozenset({errno.ENOTSUP, getattr(errno, 'EOPNOTSUPP', errno.ENOTSUP)})
_STAGING_READ_ERROR = 'Book artifact could not be read during staging'

def _is_book_workspace_present(workspace):
    """os.path.lexists for a transaction workspace, without hiding errors (#1660).

    lexists reports an unreadable workspace (EACCES, EIO, ...) as absent, and
    cleanup then retires the journal while the workspace remains. Only
    not-found (or a non-directory parent) means absent; any other failure is
    a refusal."""
    try:
        os.lstat(workspace)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as error:
        if error.errno in _UNSUPPORTED_BOOK_IO_ERRORS or isinstance(
                error, (TimeoutError, InterruptedError, BlockingIOError)):
            raise
        raise ValueError('Book transaction workspace could not be read; recovery evidence was preserved') from error
    return True

@contextlib.contextmanager
def _refuse_book_io(message):
    """Report an artifact or journal that cannot be read as the module's refusal (#1660).

    The byte digest and _move already turn an I/O failure into ValueError; the
    stream checks, the byte identity checks and the journal read let a raw
    OSError escape, so the same condition reached callers as two different
    types (a 500 instead of a 409 at one route). Also usable as a decorator.
    """
    try:
        yield
    except OSError as error:
        # Lock timeouts and interrupts are not "unreadable": they pass through.
        if (error.errno in _UNSUPPORTED_BOOK_IO_ERRORS
                or isinstance(error, (TimeoutError, InterruptedError, BlockingIOError))):
            raise
        raise ValueError(message) from error

_FS_IOC_GETVERSION = 0x80087601  # _IOR('v', 1, long)
_UNSUPPORTED_GENERATION_ERRORS = {errno.ENOTTY, errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS}

def get_book_file_generation(name, dir_fd=None):
    """Return a Linux inode generation number, or None where unavailable.

    ext4, btrfs and xfs change the generation when an inode number is reused,
    which separates a recreated same-content file from the journaled one.
    Filesystems without FS_IOC_GETVERSION (and other platforms) return None and
    keep only the stat identity.
    """
    if not sys.platform.startswith('linux'):
        return None
    import fcntl
    flags = (os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
             | getattr(os, 'O_CLOEXEC', 0))
    descriptor = os.open(name, flags, dir_fd=dir_fd)
    try:
        buffer = bytearray(8)
        try:
            fcntl.ioctl(descriptor, _FS_IOC_GETVERSION, buffer)
        except OSError as error:
            if error.errno in _UNSUPPORTED_GENERATION_ERRORS:
                return None
            raise
        return int.from_bytes(buffer[:4], sys.byteorder)
    finally:
        os.close(descriptor)

def _is_book_file_generation_current(row, key, path):
    """A journaled generation must still match; an unreadable one fails closed."""
    if key not in row:
        return True
    return get_book_file_generation(path) == row[key]

def _valid_book_file_generation(value):
    return type(value) is int and 0 <= value < 2**32

def _get_book_file_generation_keys(row, existed, new_sha256):
    """Return the optional generation keys a journal row may carry."""
    keys = set()
    for key, allowed in (('old_file_generation', existed),
                         ('new_file_generation', new_sha256 is not None)):
        if key in row:
            if not allowed or not _valid_book_file_generation(row[key]):
                raise ValueError('Invalid active-book file generation')
            keys.add(key)
    return keys

class _BookScanBudget:
    def __init__(self, byte_limit, entry_limit, cancel_check):
        self.byte_limit, self.entry_limit = byte_limit, entry_limit
        self.bytes, self.entries, self.cancel_check = 0, 0, cancel_check

    def entry(self):
        _check_stream_cancellation(self.cancel_check)
        self.entries += 1
        if self.entries > self.entry_limit:
            raise ValueError('Book destination scan exceeds its entry limit')

    def file(self, size):
        _check_stream_cancellation(self.cancel_check)
        self.bytes += size
        if self.bytes > self.byte_limit:
            raise ValueError('Book destination scan exceeds its byte limit')

@_refuse_book_io('Book artifact could not be read during scan')
def _bounded_book_file_digest(path, budget):
    before = _book_target_version(path)
    if not stat.S_ISREG(before[5]):
        raise ValueError('Book destination is not a regular file')
    budget.file(before[2])
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    descriptor = os.open(path, flags)
    digest, count = hashlib.sha256(), 0
    with os.fdopen(descriptor, 'rb') as handle:
        opened = os.fstat(handle.fileno())
        if (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns,
                opened.st_ctime_ns, opened.st_mode, opened.st_nlink) != before:
            raise ValueError('Book destination changed during scan')
        while True:
            _check_stream_cancellation(budget.cancel_check)
            block = handle.read(min(1024 * 1024, before[2] - count + 1))
            if not block:
                break
            count += len(block)
            if count > before[2]:
                raise ValueError('Book destination changed during scan')
            digest.update(block)
        after = os.fstat(handle.fileno())
        if (count != before[2] or (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns,
                after.st_ctime_ns, after.st_mode, after.st_nlink) != before):
            raise ValueError('Book destination changed during scan')
    if _book_target_version(path) != before:
        raise ValueError('Book destination changed during scan')
    return digest.hexdigest()

def _cleanup_observation_stat(name, directory_fd):
    return os.stat(name, dir_fd=directory_fd, follow_symlinks=False)

def _cleanup_observation_open(name, flags, directory_fd):
    return os.open(name, flags, dir_fd=directory_fd)

def inspect_book_cleanup_workspace(workspace, *, byte_limit, entry_limit, cancel_check=None):
    """Observe workspace contents without granting deletion or recovery authority.

    All reads are descriptor-relative and refuse symlinked ancestors. The
    observation is not an atomic snapshot, authentication, or permission to
    remove files. Unsupported platforms fail closed until qualified.
    """
    from book_recovery_archive import MAX_FILES, _relative_name, _validate_portable_inventory_names
    required = (os.open, os.stat, os.readlink)
    if (any(function not in os.supports_dir_fd for function in required)
            or os.scandir not in os.supports_fd
            or os.stat not in os.supports_follow_symlinks
            or not all(getattr(os, name, 0) for name in ('O_DIRECTORY', 'O_NOFOLLOW', 'O_NONBLOCK'))):
        raise ValueError('Anchored cleanup observation is unavailable on this platform')
    if (type(byte_limit) is not int or not 1 <= byte_limit < 2**63
            or type(entry_limit) is not int or not 1 <= entry_limit <= MAX_FILES):
        raise ValueError('Cleanup observation requires bounded positive limits')
    from direct_path_admission import get_canonical_plain_path
    try:
        # The no-follow walk below starts from the resolved form, so an
        # administrator-owned ancestor alias (macOS /var) does not stop it.
        root = get_canonical_plain_path(workspace)
    except ValueError as error:
        raise ValueError('Cleanup observation requires a direct workspace') from error
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    root_fd = os.open(root.anchor, flags)
    try:
        for component in root.parts[1:]:
            _check_stream_cancellation(cancel_check)
            next_fd = _cleanup_observation_open(component, flags, root_fd)
            os.close(root_fd)
            root_fd = next_fd
    except BaseException:
        os.close(root_fd)
        raise
    budget = _BookScanBudget(byte_limit, entry_limit, cancel_check)
    rows, metadata_size = [], [0]
    def version(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
                info.st_ctime_ns, info.st_mode, info.st_nlink)
    def open_parts(parts):
        current = os.dup(root_fd)
        try:
            for component in parts:
                _check_stream_cancellation(cancel_check)
                child = _cleanup_observation_open(component, flags, current)
                os.close(current)
                current = child
            return current
        except BaseException:
            os.close(current)
            raise
    def append_row(row):
        # Account for metadata during collection, not only after all entries
        # have already been retained in memory.
        metadata_size[0] += len(json.dumps(row, ensure_ascii=True, sort_keys=True,
                                           separators=(',', ':'), allow_nan=False).encode('utf-8')) + 1
        if metadata_size[0] > MAX_BOOK_JOURNAL_BYTES:
            raise ValueError('Cleanup observation exceeds its metadata limit')
        rows.append(row)
    def scan(root_version):
        pending: list[tuple[tuple[str, ...], object]] = [((), root_version)]
        while pending:
            _check_stream_cancellation(cancel_check)
            parts, expected = pending.pop()
            directory_fd = open_parts(parts)
            try:
                before = version(os.fstat(directory_fd))
                if not stat.S_ISDIR(before[5]) or before != expected:
                    raise ValueError('Cleanup directory changed during observation')
                with os.scandir(directory_fd) as entries:
                    for entry in entries:
                        budget.entry()
                        name_parts = (*parts, entry.name)
                        try:
                            name = _relative_name('/'.join(name_parts))
                        except UnicodeEncodeError as error:
                            raise ValueError('Cleanup workspace contains an unportable name') from error
                        initial = version(_cleanup_observation_stat(entry.name, directory_fd))
                        row = {'path':name, 'file_version':list(initial)}
                        if stat.S_ISDIR(initial[5]):
                            row['kind'] = 'directory'
                            append_row(row)
                            pending.append((name_parts, initial))
                        elif stat.S_ISREG(initial[5]):
                            budget.file(initial[2])
                            file_fd = _cleanup_observation_open(entry.name,
                                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, directory_fd)
                            digest, size = hashlib.sha256(), 0
                            try:
                                stream = os.fdopen(file_fd, 'rb')
                            except BaseException:
                                os.close(file_fd)
                                raise
                            with stream:
                                if version(os.fstat(stream.fileno())) != initial:
                                    raise ValueError('Cleanup file changed during observation')
                                while True:
                                    _check_stream_cancellation(cancel_check)
                                    block = stream.read(min(1024 * 1024, initial[2] - size + 1))
                                    if not block:
                                        break
                                    size += len(block)
                                    if size > initial[2]:
                                        raise ValueError('Cleanup file changed during observation')
                                    digest.update(block)
                                if size != initial[2] or version(os.fstat(stream.fileno())) != initial:
                                    raise ValueError('Cleanup file changed during observation')
                            row.update(kind='file', sha256=digest.hexdigest())
                            append_row(row)
                        elif stat.S_ISLNK(initial[5]):
                            budget.file(initial[2])
                            target = os.readlink(entry.name, dir_fd=directory_fd)
                            if len(os.fsencode(target)) != initial[2]:
                                raise ValueError('Cleanup symlink changed during observation')
                            row.update(kind='symlink', target=target)
                            append_row(row)
                        else:
                            raise ValueError('Cleanup workspace contains an unsupported object')
                        if version(_cleanup_observation_stat(entry.name, directory_fd)) != initial:
                            raise ValueError('Cleanup workspace changed during observation')
                if version(os.fstat(directory_fd)) != before:
                    raise ValueError('Cleanup directory changed during observation')
            finally:
                os.close(directory_fd)
    try:
        root_version = version(os.fstat(root_fd))
        if not stat.S_ISDIR(root_version[5]) or version(root.lstat()) != root_version:
            raise ValueError('Cleanup workspace changed during observation')
        scan(root_version)
        for row in rows:
            _check_stream_cancellation(cancel_check)
            parts = row['path'].split('/')
            parent = open_parts(parts[:-1])
            try:
                if list(version(_cleanup_observation_stat(parts[-1], parent))) != row['file_version']:
                    raise ValueError('Cleanup workspace changed during observation')
                if row['kind'] == 'symlink' and os.readlink(parts[-1], dir_fd=parent) != row['target']:
                    raise ValueError('Cleanup symlink changed during observation')
            finally:
                os.close(parent)
        if version(os.fstat(root_fd)) != root_version or version(root.lstat()) != root_version:
            raise ValueError('Cleanup workspace changed during observation')
        _validate_portable_inventory_names([row['path'] for row in rows if row['kind'] != 'directory'],
                                          [row['path'] for row in rows if row['kind'] == 'directory'],
                                          cancel_check)
        document = {'version':1, 'workspace_identity':list(root_version[:2]),
                    'entries':sorted(rows, key=lambda row: row['path']), 'bytes':budget.bytes}
        encoded = bytearray()
        for part in json.JSONEncoder(ensure_ascii=True, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).iterencode(document):
            _check_stream_cancellation(cancel_check)
            encoded.extend(part.encode('utf-8'))
            if len(encoded) > MAX_BOOK_JOURNAL_BYTES:
                raise ValueError('Cleanup observation exceeds its metadata limit')
        return {**document, 'sha256':hashlib.sha256(encoded).hexdigest()}
    finally:
        os.close(root_fd)

def decode_book_cleanup_observation(raw, expected_sha256, *, byte_limit, entry_limit, cancel_check=None):
    """Validate retained observation bytes; this never grants deletion authority."""
    from book_recovery_archive import MAX_FILES, _relative_name, _validate_portable_inventory_names
    if (type(raw) is not bytes or not 0 < len(raw) <= MAX_BOOK_JOURNAL_BYTES
            or not _valid_book_digest(expected_sha256)
            or type(byte_limit) is not int or not 1 <= byte_limit < 2**63
            or type(entry_limit) is not int or not 1 <= entry_limit <= MAX_FILES):
        raise ValueError('Invalid cleanup observation bounds or identity')
    _check_stream_cancellation(cancel_check)
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('Cleanup observation differs from its expected identity')
    # Reject pathological JSON structure before json.loads allocates an object
    # for every token. Strings are skipped without interpreting their contents;
    # json.loads still performs full syntax and escape validation afterward.
    tokens, depth, in_string, escaped = 0, 0, False, False
    for index, byte in enumerate(raw):
        if index % 65536 == 0:
            _check_stream_cancellation(cancel_check)
        if in_string:
            if escaped:
                escaped = False
            elif byte == 92:
                escaped = True
            elif byte == 34:
                in_string = False
        elif byte == 34:
            in_string = True
        elif byte in (91, 123):
            depth += 1
            tokens += 1
            if depth > 8:
                raise ValueError('Cleanup observation structure exceeds its depth limit')
        elif byte in (93, 125):
            depth -= 1
            tokens += 1
            if depth < 0:
                raise ValueError('Invalid cleanup observation structure')
        elif byte in (44, 58):
            tokens += 1
        if tokens > 64 * entry_limit + 128:
            raise ValueError('Cleanup observation structure exceeds its entry limit')
    if in_string or depth != 0:
        raise ValueError('Invalid cleanup observation structure')
    def bounded_integer(value):
        if len(value) > 40:
            raise ValueError('Cleanup observation integer is too large')
        return int(value)
    try:
        document = loads_bounded(raw, object_pairs_hook=_journal_pairs,
            parse_int=bounded_integer,
            parse_float=lambda _: (_ for _ in ()).throw(ValueError('Invalid observation number')),
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Invalid observation number')))
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise ValueError('Invalid cleanup observation JSON') from error
    if (type(document) is not dict or set(document) != {'version', 'workspace_identity', 'entries', 'bytes'}
            or type(document['version']) is not int or document['version'] != 1
            or type(document['workspace_identity']) is not list or len(document['workspace_identity']) != 2
            or any(type(number) is not int or not 0 <= number < 2**128 for number in document['workspace_identity'])
            or type(document['entries']) is not list or len(document['entries']) > entry_limit
            or type(document['bytes']) is not int or not 0 <= document['bytes'] <= byte_limit):
        raise ValueError('Invalid cleanup observation structure')
    names, directories, files, total = set(), set(), [], 0
    for row in document['entries']:
        _check_stream_cancellation(cancel_check)
        if (type(row) is not dict or len(row) not in (3, 4) or type(row.get('kind')) is not str
                or row['kind'] not in ('directory', 'file', 'symlink')):
            raise ValueError('Invalid cleanup observation entry')
        kind = row['kind']
        fields = {'path', 'file_version', 'kind'} | ({'sha256'} if kind == 'file' else
                                                      {'target'} if kind == 'symlink' else set())
        if (set(row) != fields or type(row['file_version']) is not list or len(row['file_version']) != 7
                or any(type(number) is not int for number in row['file_version'])
                or any(abs(number) >= 2**128 for number in row['file_version'])
                or any(row['file_version'][index] < 0 for index in (0, 1, 2, 5))
                or row['file_version'][6] < 1):
            raise ValueError('Invalid cleanup observation entry')
        try:
            name = _relative_name(row['path'])
        except (UnicodeError, TypeError) as error:
            raise ValueError('Invalid cleanup observation path') from error
        if name in names:
            raise ValueError('Duplicate cleanup observation path')
        names.add(name)
        mode = row['file_version'][5]
        if kind == 'directory':
            if not stat.S_ISDIR(mode):
                raise ValueError('Invalid cleanup observation directory')
            directories.add(name)
        elif kind == 'file':
            if not stat.S_ISREG(mode) or not _valid_book_digest(row['sha256']):
                raise ValueError('Invalid cleanup observation file')
            total += row['file_version'][2]
            files.append(name)
        else:
            if not stat.S_ISLNK(mode) or type(row['target']) is not str or '\0' in row['target']:
                raise ValueError('Invalid cleanup observation symlink')
            try:
                target_size = len(os.fsencode(row['target']))
            except UnicodeError as error:
                raise ValueError('Invalid cleanup observation symlink') from error
            if target_size != row['file_version'][2]:
                raise ValueError('Cleanup observation symlink size differs')
            total += target_size
            files.append(name)
        if total > byte_limit:
            raise ValueError('Cleanup observation exceeds its byte limit')
    if total != document['bytes']:
        raise ValueError('Cleanup observation byte count differs')
    for name in names:
        _check_stream_cancellation(cancel_check)
        parts = name.split('/')
        if any('/'.join(parts[:index]) not in directories for index in range(1, len(parts))):
            raise ValueError('Cleanup observation is missing a parent directory')
    _validate_portable_inventory_names(files, directories, cancel_check)
    _check_stream_cancellation(cancel_check)
    return document

def encode_book_cleanup_observation(observation, *, byte_limit, entry_limit, cancel_check=None):
    """Export observation bytes after validation; they remain non-authoritative."""
    from book_recovery_archive import MAX_FILES
    if type(observation) is not dict or set(observation) != {
            'version', 'workspace_identity', 'entries', 'bytes', 'sha256'}:
        raise ValueError('Invalid cleanup observation structure')
    if (type(byte_limit) is not int or not 1 <= byte_limit < 2**63
            or type(entry_limit) is not int or not 1 <= entry_limit <= MAX_FILES
            or type(observation['version']) is not int or observation['version'] != 1
            or type(observation['workspace_identity']) is not list
            or len(observation['workspace_identity']) != 2
            or any(type(n) is not int or not 0 <= n < 2**128 for n in observation['workspace_identity'])
            or type(observation['bytes']) is not int or not 0 <= observation['bytes'] <= byte_limit
            or type(observation['entries']) is not list or len(observation['entries']) > entry_limit
            or not _valid_book_digest(observation['sha256'])):
        raise ValueError('Invalid cleanup observation structure')
    def bounded_string(value):
        if type(value) is not str or len(value) > MAX_BOOK_JOURNAL_BYTES:
            raise ValueError('Cleanup observation exceeds its metadata limit')
        size = 2
        # Bound escaped size without asking the JSON encoder to allocate an
        # unbounded representation of a single caller-supplied string.
        for offset in range(0, len(value), 4096):
            _check_stream_cancellation(cancel_check)
            size += len(json.encoder.encode_basestring_ascii(value[offset:offset + 4096])) - 2
            if size > MAX_BOOK_JOURNAL_BYTES:
                raise ValueError('Cleanup observation exceeds its metadata limit')
    for row in observation['entries']:
        _check_stream_cancellation(cancel_check)
        if (type(row) is not dict or len(row) not in (3, 4) or type(row.get('kind')) is not str
                or row['kind'] not in ('directory', 'file', 'symlink')):
            raise ValueError('Invalid cleanup observation entry')
        kind = row['kind']
        fields = {'path', 'file_version', 'kind'} | ({'sha256'} if kind == 'file' else
                                                      {'target'} if kind == 'symlink' else set())
        if (set(row) != fields or type(row['file_version']) is not list or len(row['file_version']) != 7
                or any(type(n) is not int or not -(2**128) < n < 2**128 for n in row['file_version'])):
            raise ValueError('Invalid cleanup observation entry')
        bounded_string(row['path'])
        if kind == 'symlink':
            bounded_string(row['target'])
        elif kind == 'file' and not _valid_book_digest(row['sha256']):
            raise ValueError('Invalid cleanup observation entry')
    document = {key: value for key, value in observation.items() if key != 'sha256'}
    raw = bytearray()
    try:
        for part in json.JSONEncoder(ensure_ascii=True, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).iterencode(document):
            _check_stream_cancellation(cancel_check)
            if len(part) > MAX_BOOK_JOURNAL_BYTES - len(raw):
                raise ValueError('Cleanup observation exceeds its metadata limit')
            raw.extend(part.encode('utf-8'))
    except (TypeError, RecursionError, UnicodeError) as error:
        raise ValueError('Invalid cleanup observation structure') from error
    encoded = bytes(raw)
    decode_book_cleanup_observation(encoded, observation['sha256'], byte_limit=byte_limit,
                                    entry_limit=entry_limit, cancel_check=cancel_check)
    return encoded

def compare_book_cleanup_observations(expected_raw, expected_sha256, current_raw, current_sha256,
                                      *, byte_limit, entry_limit, cancel_check=None):
    """Compare bounded observations after an interruption, without deletion authority.

    This reports differences, not ownership. The expected bytes must still be
    tied to a separately authenticated transaction before any destructive use.
    Directory timestamps and sizes may change as children are removed, so only
    their device, inode and mode are compared. A matching directory says nothing
    about its descendants or ACLs; an absent path may have been moved. Neither
    result is permission to delete anything. This is not an atomic snapshot.
    """
    expected = decode_book_cleanup_observation(expected_raw, expected_sha256,
        byte_limit=byte_limit, entry_limit=entry_limit, cancel_check=cancel_check)
    current = decode_book_cleanup_observation(current_raw, current_sha256,
        byte_limit=byte_limit, entry_limit=entry_limit, cancel_check=cancel_check)
    if expected['workspace_identity'] != current['workspace_identity']:
        raise ValueError('Cleanup workspace identity differs')
    old = {row['path']: row for row in expected['entries']}
    now = {row['path']: row for row in current['entries']}
    result = {'matching': [], 'absent': [], 'changed': [], 'unexpected': []}
    for name in sorted(old.keys() | now.keys()):
        _check_stream_cancellation(cancel_check)
        first, second = old.get(name), now.get(name)
        if first is None:
            result['unexpected'].append(name)
        elif second is None:
            result['absent'].append(name)
        elif first['kind'] != second['kind']:
            result['changed'].append(name)
        elif first['kind'] == 'directory':
            # A directory's size, timestamps and link count can change as
            # children are deleted. Its identity and mode must stay fixed.
            indexes = (0, 1, 5)
            if any(first['file_version'][i] != second['file_version'][i] for i in indexes):
                result['changed'].append(name)
            else:
                result['matching'].append(name)
        elif first != second:
            result['changed'].append(name)
        else:
            result['matching'].append(name)
    _check_stream_cancellation(cancel_check)
    return result

@_refuse_book_io('Book artifact could not be read during scan')
def _bounded_book_digest(path, budget):
    """Match the native book digest while bounding and fencing every scan."""
    budget.entry()
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode):
        raise ValueError('Book artifact must not be a symlink')
    if stat.S_ISREG(info.st_mode):
        return _bounded_book_file_digest(path, budget)
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError('Book artifact must be a regular file or directory')
    rows, versions, pending = [], {}, [path]
    while pending:
        _check_stream_cancellation(budget.cancel_check)
        directory = pending.pop()
        versions[directory] = _book_target_version(directory)
        if not stat.S_ISDIR(versions[directory][5]):
            raise ValueError('Book destination directory changed during scan')
        rows.append((os.path.relpath(directory, path), 'directory', stat.S_IMODE(directory.lstat().st_mode)))
        dirs, files = [], []
        with os.scandir(directory) as entries:
            for entry in entries:
                budget.entry()
                entry_path = Path(entry.path)
                entry_version = _book_target_version(entry_path)
                versions[entry_path] = entry_version
                is_directory = stat.S_ISDIR(entry_version[5])
                if stat.S_ISLNK(entry_version[5]):
                    # os.walk treats an unreadable or looping link as a file.
                    try:
                        is_directory = entry.is_dir()
                    except OSError:
                        is_directory = False
                if is_directory:
                    dirs.append((entry.name, entry_path, entry_version))
                else:
                    files.append((entry.name, entry_path, entry_version))
        dirs.sort(key=lambda item: item[0]); files.sort(key=lambda item: item[0])
        for _name, child, version in dirs + files:
            _check_stream_cancellation(budget.cancel_check)
            relative = os.path.relpath(child, path)
            if stat.S_ISLNK(version[5]):
                rows.append((relative, 'link', os.readlink(child)))
            elif stat.S_ISREG(version[5]):
                rows.append((relative, 'file', stat.S_IMODE(version[5]),
                             _bounded_book_file_digest(child, budget)))
            elif not stat.S_ISDIR(version[5]):
                raise ValueError('Unsupported book destination artifact')
        pending.extend(child for _, child, version in reversed(dirs) if stat.S_ISDIR(version[5]))
    for candidate, version in versions.items():
        _check_stream_cancellation(budget.cancel_check)
        if _book_target_version(candidate) != version:
            raise ValueError('Book destination changed during scan')
    # POSIX paths may contain surrogate-escaped bytes. ASCII JSON preserves a
    # deterministic representation without attempting to encode surrogates as
    # UTF-8, which would leak a raw UnicodeEncodeError out of admission.
    return hashlib.sha256(json.dumps(rows, ensure_ascii=True).encode('utf-8')).hexdigest()

def _get_book_path_info(path, *, follow_symlinks=False):
    """The stat of a path, or None if nothing is there. A path that cannot be read raises.

    exists() and is_symlink() answer False for such a path from Python 3.14 on (#3804).
    """
    try:
        return path.stat() if follow_symlinks else path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None

@_refuse_book_io('Book artifact could not be read during stream staging')
def _validate_stream_target(row, target, old_version, budget):
    info = _get_book_path_info(target)
    if (info is not None) != row['existed'] or (info is not None and stat.S_ISLNK(info.st_mode)):
        raise ValueError('Book artifact changed during stream staging')
    if row['existed']:
        if (_book_target_version(target) != old_version
                or _bounded_book_digest(target, budget) != row['old_sha256']
                or _book_target_version(target) != old_version):
            raise ValueError('Book artifact changed during stream staging')

@_refuse_book_io('Book artifact could not be read during its move; recovery evidence was preserved')
def _validate_moved_stream_original(row, path, old_version, budget):
    # Renaming may change ctime. The remaining identity, mode and content must
    # still match the admitted original before this backup can be discarded.
    moved_version = _book_target_version(path)
    stable_fields = (0, 1, 2, 3, 5, 6)
    if (any(moved_version[index] != old_version[index] for index in stable_fields)
            or _bounded_book_digest(path, budget) != row['old_sha256']
            or not _is_book_file_generation_current(row, 'old_file_generation', path)
            or _book_target_version(path) != moved_version):
        raise ValueError('Book artifact changed during its move; recovery evidence was preserved')

@_refuse_book_io('Book artifact could not be read during its move; recovery evidence was preserved')
def _validate_moved_byte_original(row, path, old_version, cancel_check=None):
    """Detect content or metadata changes to a byte-transaction backup."""
    version = _book_target_version(path)
    stable_fields = (0, 1, 2, 3, 5, 6)  # A rename may change ctime.
    if (any(version[index] != old_version[index] for index in stable_fields)
            or _get_digest(path, cancel_check=cancel_check) != row['old_sha256']
            or not _is_book_file_generation_current(row, 'old_file_generation', path)
            or _book_target_version(path) != version):
        raise ValueError('Book original changed during publication; recovery evidence was preserved')

@_refuse_book_io('Book replacement could not be read during its move; recovery evidence was preserved')
def _validate_moved_byte_replacement(row, path, cancel_check=None):
    """Check a byte replacement after moving it aside during rollback."""
    version = _book_target_version(path)
    expected = row.get('new_file_identity')
    if (not stat.S_ISREG(version[5]) or version[6] != 1
            or not isinstance(expected, list) or len(expected) != 2
            or [version[0], version[1]] != expected
            or not _valid_book_digest(row.get('new_sha256'))
            or _get_digest(path, cancel_check=cancel_check) != row['new_sha256']
            or not _is_book_file_generation_current(row, 'new_file_generation', path)
            or _book_target_version(path) != version):
        raise ValueError('Book replacement changed during recovery; recovery evidence was preserved')

@_refuse_book_io('Active-book original could not be read; recovery evidence was preserved')
def _validate_byte_original(row, path, cancel_check=None):
    expected = row.get('old_file_identity')
    version = _book_target_version(path)
    stable_fields = (0, 1, 2, 3, 5, 6)
    if (not isinstance(expected, list) or len(expected) != 6
            or [version[index] for index in stable_fields] != expected
            or _get_digest(path, cancel_check=cancel_check) != row.get('old_sha256')
            or not _is_book_file_generation_current(row, 'old_file_generation', path)
            or _book_target_version(path) != version):
        raise ValueError('Active-book original artifact is missing or changed')

@_refuse_book_io('Book replacement could not be read; recovery evidence was preserved')
def _validate_byte_replacement(row, path, cancel_check=None):
    expected = row.get('new_file_identity')
    version = _book_target_version(path)
    if (not isinstance(expected, list) or len(expected) != 2
            or [version[0], version[1]] != expected
            or not stat.S_ISREG(version[5]) or version[6] != 1
            or _get_digest(path, cancel_check=cancel_check) != row.get('new_sha256')
            or not _is_book_file_generation_current(row, 'new_file_generation', path)
            or _book_target_version(path) != version):
        raise ValueError('Active-book replacement changed; refusing destructive recovery')

def _validate_staged_replacement(row, path, budget=None, cancel_check=None):
    if row.get('new_sha256') is None:
        if os.path.lexists(path):
            raise ValueError('Unexpected staged replacement; publication was refused')
        return
    if not os.path.lexists(path):
        raise ValueError('Staged book replacement is missing; publication was refused')
    if budget is None:
        _validate_byte_replacement(row, path, cancel_check=cancel_check)
    else:
        _validate_stream_replacement(row, path, budget)

@_refuse_book_io('Book replacement could not be read; recovery evidence was preserved')
def _validate_stream_replacement(row, path, budget):
    expected = row.get('new_file_identity')
    if (not isinstance(expected, list) or len(expected) != 2
            or any(type(value) is not int or value < 0 for value in expected)):
        raise ValueError('Invalid active-book replacement identity')
    version = _book_target_version(path)
    if (not stat.S_ISREG(version[5]) or version[6] != 1
            or [version[0], version[1]] != expected):
        raise ValueError('Active-book replacement ownership changed; refusing destructive recovery')
    if (row.get('new_sha256') is None
            or _bounded_book_digest(path, budget) != row['new_sha256']
            or not _is_book_file_generation_current(row, 'new_file_generation', path)
            or _book_target_version(path) != version):
        raise ValueError('Active-book replacement changed; refusing destructive recovery')

@_refuse_book_io('Active-book original could not be read; recovery evidence was preserved')
def _validate_stream_original(row, path, budget):
    expected = row.get('old_file_identity')
    if (not isinstance(expected, list) or len(expected) != 6
            or any(type(value) is not int for value in expected)
            or any(expected[index] < 0 for index in (0, 1, 2, 4, 5))):
        raise ValueError('Invalid active-book original identity')
    version = _book_target_version(path)
    stable_fields = (0, 1, 2, 3, 5, 6)  # ctime changes when the original is renamed.
    if ([version[index] for index in stable_fields] != expected
            or _bounded_book_digest(path, budget) != row.get('old_sha256')
            or not _is_book_file_generation_current(row, 'old_file_generation', path)
            or _book_target_version(path) != version):
        raise ValueError('Active-book original artifact is missing or changed')

def _valid_book_digest(value):
    return type(value) is str and len(value) == 64 and all(char in '0123456789abcdef' for char in value)

def _book_scope_key(root):
    """One key per admitted root, however an admitted alias spelled it (#1659)."""
    return os.path.normcase(os.path.realpath(root))

def _get_digest(path, cancel_check=None):
    try:
        before = path.lstat()
    except OSError as error:
        raise ValueError('Book artifact changed during digest') from error
    if stat.S_ISLNK(before.st_mode):
        raise ValueError('Book artifact must not be a symlink')
    if stat.S_ISDIR(before.st_mode):
        digest = get_adapter_bundle_sha256(str(path), cancel_check=cancel_check)
        try:
            after = path.lstat()
        except OSError as error:
            raise ValueError('Book artifact changed during digest') from error
        if _book_info_version(after) != _book_info_version(before):
            raise ValueError('Book artifact changed during digest')
        return digest
    if not stat.S_ISREG(before.st_mode):
        raise ValueError('Book artifact must be a regular file or directory')
    digest = hashlib.sha256()
    flags = (os.O_RDONLY | getattr(os, 'O_BINARY', 0)
             | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise ValueError('Book artifact changed during digest') from error
    try:
        handle = os.fdopen(descriptor, 'rb')
        descriptor = None
        with handle:
            opened = os.fstat(handle.fileno())
            if (not stat.S_ISREG(opened.st_mode)
                    or _book_info_version(opened) != _book_info_version(before)):
                raise ValueError('Book artifact changed during digest')
            while True:
                _check_stream_cancellation(cancel_check)
                block = handle.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
            if _book_info_version(os.fstat(handle.fileno())) != _book_info_version(opened):
                raise ValueError('Book artifact changed during digest')
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return digest.hexdigest()

def _journal_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate active-book transaction field')
        result[key] = value
    return result
