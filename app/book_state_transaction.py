"""Recoverable publication of the active book's flat-file artifact set."""
from json_depth import JSONDepthError, is_json_depth_exceeded, loads_bounded
import contextlib
import asyncio
import errno
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
import threading
import hashlib
import io
import json
import logging
import math
from editor_poll_snapshot import get_snapshot_digest
import os
import re
import stat
import sys
import tempfile
import uuid
from pathlib import Path
from utils import file_lock
from adapter_publication import (get_adapter_bundle_sha256, sync_adapter_directory,
                                 save_adapter_publication_bytes)
from book_placeholder import PLACEHOLDER_SIZE, get_book_placeholder_bytes
from file_access import get_file_refusal
from export_file_io import (EXPORT_RETIREMENT_DIRECTORY, PUBLICATION_JOURNAL,
                            PUBLICATION_SET_JOURNAL)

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
_held_books = ContextVar('held_book_state_scopes', default=())
# True while a request only reads: a damaged export record stops changes, not readers.
_book_reader = ContextVar('book_reader', default=False)
logger = logging.getLogger(__name__)


class BookTransactionError(ValueError):
    """A damaged, foreign or contended book journal needs recovery, not a
    client content conflict. Subclasses ValueError so existing recovery callers
    that classify every validation refusal as ValueError keep working; routes
    catch it first to report it as a server-side condition."""

    KEY = None
    STATUS_CODE = 500
    values = {}
    DETAIL = ('Alexandria cannot finish or undo the last change of the active book from its record '
              '(.active_book_transaction.json), so the book cannot be changed. Nothing was deleted. '
              'Workspace says what to do.')


class SavedBookTransactionError(BookTransactionError):
    """The same for the saved books, which Workspace says nothing about."""

    DETAIL = ('Alexandria cannot finish or undo the last change of the saved books from its record '
              '(scripts/.active_book_transaction.json), so the saved books cannot be opened or changed. '
              'Nothing was deleted. Copy the whole Alexandria folder to a safe place, delete nothing, and ask for help '
              'at https://github.com/on22s/alexandria-audiobook2/issues/new/choose .')


EXPORT_RECORD_KEY = 'error.book.export_record'
EXPORT_RECORD_DETAIL = (
    'Alexandria was stopped while it made an export, and it cannot finish or undo that export from its record '
    '({files}). So the book and its exports cannot be changed. You can still read and listen. Nothing was '
    'deleted. Workspace says what to do.')
EXPORT_WAITING_KEY = 'error.book.export_waiting'
EXPORT_WAITING_DETAIL = (
    'Alexandria was stopped while it made an export, and it could not finish or undo that export just now '
    '({files}). So this book stays open, and it was not changed. Try again. If this message comes back, '
    'Workspace says what to do.')


class ExportTransactionError(BookTransactionError):
    """The record of a stopped export is damaged, so nobody knows which export files are finished (#3958).

    Its text is the one for the user. `evidence` is for the log, `files` are the
    names of the records, `reason` is what Workspace explains: 'damaged' |
    'newer' (a newer version wrote it) | 'folder' (it can't be read) |
    'waiting' (it can be read, but the last try to settle it failed)."""

    KEY, TEXT = EXPORT_RECORD_KEY, EXPORT_RECORD_DETAIL

    def __init__(self, evidence, files, reason='damaged'):
        self.evidence, self.files, self.reason = evidence, tuple(files), reason
        self.values = {'files': ', '.join(self.files)}
        self.DETAIL = self.TEXT.format(**self.values)
        super().__init__(self.DETAIL)


class ExportUnsettledError(ExportTransactionError):
    """The record can be read, but the app could not finish or undo the export. A later try may, or Workspace helps."""

    KEY, TEXT, STATUS_CODE = EXPORT_WAITING_KEY, EXPORT_WAITING_DETAIL, 409


class ActiveBookFirstError(BookTransactionError):
    """The saved books wait for a stopped change of the active book."""

    DETAIL = ('The last change of the active book must be finished before saved books can be opened or changed. '
              'Workspace says what to do.')


BOOK_STATE_BUSY_KEY = 'error.book.busy'
BOOK_STATE_BUSY_DETAIL = 'The book is busy; retry in a moment.'


class BookJournalPublicationUncertain(ValueError):
    """Journal replacement may have occurred; preserve transaction evidence."""


class _BookExchangeOutcome:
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


def get_book_fault_response(error):
    """-> BookFaultResponse for a book fault, or None for an ordinary refusal.

    Every route that can surface book admission uses this one mapping so a
    recovery class gets the same actionable, path-free JSON answer whether it
    arrived during an Editor edit, a script start, a retry or a saved-book
    mutation. Plain ValueError stays a caller-owned content refusal; its own
    message is already path-free and is reported unchanged by the caller.
    """
    if isinstance(error, TimeoutError):
        return BookFaultResponse(409, BOOK_STATE_BUSY_DETAIL, BOOK_STATE_BUSY_KEY)
    if isinstance(error, BookTransactionError):
        return BookFaultResponse(error.STATUS_CODE, error.DETAIL, error.KEY, error.values)
    if isinstance(error, BookJournalMigrationRequired):
        return BookFaultResponse(409, BOOK_JOURNAL_MIGRATION_DETAIL)
    if isinstance(error, BookJournalPublicationUncertain):
        return BookFaultResponse(409, BOOK_JOURNAL_UNCERTAIN_DETAIL)
    if isinstance(error, BookExchangeDiverged):
        return BookFaultResponse(409, BOOK_EXCHANGE_DIVERGED_DETAIL)
    if isinstance(error, OSError) and _is_disk_full_error(error):
        return BookFaultResponse(507, BOOK_DISK_FULL_DETAIL, BOOK_DISK_FULL_KEY)
    refusal = get_file_refusal(error)
    if refusal is not None:
        return BookFaultResponse(409, refusal.message, refusal.key, refusal.values)
    if isinstance(error, JSONDepthError):
        return BookFaultResponse(
            409,
            "Saved book state is unreadable. Reload or switch books before continuing; "
            "saved progress and audio have been preserved.",
            "error.book.chunk_snapshot_unreadable",
        )
    if isinstance(error, (OSError, RecursionError)):
        return BookFaultResponse(409, BOOK_STORAGE_FAILURE_DETAIL)
    return None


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


@dataclass(frozen=True)
class BookStateStream:
    """A caller-pinned binary source and the exact bytes it authorizes."""
    stream: object
    size: int
    sha256: str


def _check_stream_cancellation(cancel_check):
    if cancel_check is not None and cancel_check():
        from audio_generation_owner import AudioGenerationCancelled
        raise AudioGenerationCancelled()


def _direct_book_root(data_dir):
    """Resolve one admitted book root, refusing a rebound alias spelling."""
    from direct_path_admission import get_direct_directory_root
    root, identity = get_direct_directory_root(data_dir)
    spelling = os.path.normcase(os.path.abspath(data_dir))
    for scope in _held_books.get():
        if (scope.active and scope.owner == _get_book_scope_owner()
                and scope.spelling == spelling
                and (scope.root != _book_scope_key(root) or scope.identity != identity)):
            raise ValueError('Book root changed during admission; alias scope no longer matches')
    return root, identity


def _book_operation_root(data_dir):
    """Resolve a book mutation and require this context's live admission for aliases.

    An admitted ancestor alias must not turn a caller's lock on one root into
    authority over whatever that spelling resolves to now.
    """
    root, identity = _direct_book_root(data_dir)
    if (os.name != 'nt' and Path(os.path.abspath(data_dir)) != root
            and not is_book_state_admitted(root)):
        raise ValueError('Book admission is required for a direct directory reached through an ancestor alias')
    return root, identity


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
        pending = [((), root_version)]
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


@_refuse_book_io('Committed book replacement could not be read; recovery evidence was preserved')
def _verify_committed_stream_targets(rows, targets, budget):
    for row, target in zip(rows, targets, strict=True):
        _check_stream_cancellation(budget.cancel_check)
        if row.get('new_sha256') is None:
            if os.path.lexists(target):
                raise ValueError('Committed book removal changed; recovery evidence was preserved')
        elif not target.exists():
            raise ValueError('Committed book replacement is missing; recovery evidence was preserved')
        else:
            _validate_stream_replacement(row, target, budget)


_WORKSPACE_ENTRY_NAME = re.compile(r'(?:old|new|discard)-(0|[1-9][0-9]*)')


def _get_workspace_entry_index(name):
    """-> the row a validated workspace entry (old-N, new-N, discard-N) belongs to.

    Strict: any other form raises, so a future entry kind cannot silently turn
    the pre-deletion recheck into a check of no row at all."""
    match = _WORKSPACE_ENTRY_NAME.fullmatch(name)
    if match is None:
        raise ValueError('Book transaction workspace contains unowned data; cleanup was refused')
    return int(match.group(1))


def _require_cleanup_row_index(index, rows):
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(rows):
        raise ValueError('Book transaction workspace contains unowned data; cleanup was refused')


def _verify_stream_cleanup_targets(root, data, *, cancel_check=None, index=None):
    """Recheck the cleanup targets: all rows, or only row `index` (#1660).

    Before deleting a workspace entry, cleanup rechecks only the row that owns
    it; full passes still run before and after. Rechecking every row per entry
    made each target's hashing grow with the number of targets.
    """
    rows = data['entries']
    parent_identities = data.get('target_parent_identities')
    if index is not None:
        _require_cleanup_row_index(index, rows)
        rows = rows[index:index + 1]
        if parent_identities is not None:
            parent_identities = parent_identities[index:index + 1]
    targets = [_get_path(root, row['path']) for row in rows]
    names = [row['path'] for row in rows]
    def check_parents():
        _check_stream_cancellation(cancel_check)
        if parent_identities is not None:
            _require_transaction_parent_identities(root, names, parent_identities,
                                                   cancel_check=cancel_check)
    check_parents()
    limits = data['stream_limits']
    budget = _BookScanBudget(limits['bytes'], limits['entries'], cancel_check)
    if data['phase'] == 'committed':
        _verify_committed_stream_targets(rows, targets, budget)
        check_parents()
        return
    if data['phase'] == 'publishing':
        for row, target in zip(rows, targets):
            try:
                if row['existed']:
                    if not os.path.lexists(target):
                        raise ValueError('missing original')
                    _validate_stream_original(row, target, budget)
                elif os.path.lexists(target):
                    raise ValueError('occupied target')
            except ValueError as error:
                raise ValueError('Book artifact changed during stream staging; cleanup was refused') from error
        check_parents()
        return
    if data['phase'] != 'recovered':
        raise ValueError('Book transaction is not ready for cleanup')
    for row, target in zip(rows, targets):
        if row['existed']:
            if not os.path.lexists(target):
                raise ValueError('Recovered book original changed; cleanup was refused')
            _validate_stream_original(row, target, budget)
        elif os.path.lexists(target):
            raise ValueError('Recovered book target changed; cleanup was refused')
    check_parents()


def _book_scope_key(root):
    """One key per admitted root, however an admitted alias spelled it (#1659)."""
    return os.path.normcase(os.path.realpath(root))


def is_book_state_admitted(data_dir):
    try:
        root_path, identity = _direct_book_root(data_dir)
    except (OSError, ValueError):
        return False
    root = _book_scope_key(root_path)
    owner = _get_book_scope_owner()
    return any(scope.active and scope.root == root and scope.owner == owner
               and scope.identity == identity
               for scope in _held_books.get())


def has_book_transaction(root):
    return any(_has_book_entry(root, name) for name in (JOURNAL, *_BOOK_INTENTS))


def _has_book_entry(root, name):
    """Distinguish an absent entry from a failed no-follow lookup."""
    try:
        (Path(root) / name).lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


@contextlib.contextmanager
def reuse_book_state(data_dir, timeout=10, *, recover=True):
    """Reuse only this live task/thread/process's actual kernel admission.

    recover=False is preserved on both branches: an already-admitted scope
    refuses while a journal is pending, and a fresh admission never auto-recovers
    one. Markup preview/apply/replay rely on this to keep their deliberate
    read-only recovery posture even when they share an outer admission.
    """
    root, _identity = _direct_book_root(data_dir)
    if is_book_state_admitted(root):
        if has_book_transaction(root):
            raise ValueError('Book transaction must finish before reusing its state.')
        yield root
    else:
        with ensure_book_state(data_dir, timeout=timeout, recover=recover) as root:
            yield root


def _get_path(root, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError('Invalid book artifact path')
    path = root / relative
    if '..' in Path(relative).parts:
        raise ValueError('Unsafe book artifact path')
    info = _get_book_path_info(path)
    if (info is not None and stat.S_ISLNK(info.st_mode)) or not path.resolve().is_relative_to(root.resolve()) or path == root:
        raise ValueError('Unsafe book artifact path')
    return path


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


def _save_journal(root, data, *, expected_version=None, create=False, root_fd=None,
                  on_publish_attempt=None, protect_commit=False, dispatch_claim=None):
    return _write_book_journal(
        root, JOURNAL, data, expected_version=expected_version, create=create,
        root_fd=root_fd, on_publish_attempt=on_publish_attempt, protect_commit=protect_commit,
        dispatch_claim=dispatch_claim)


def _write_book_journal(root, name, data, *, expected_version=None, create=False, root_fd=None,
                        on_publish_attempt=None, protect_commit=False, intent_version=None,
                        dispatch_claim=None, publication_directory_fd=None, on_stage=None):
    payload = bytearray()
    for part in json.JSONEncoder(allow_nan=False).iterencode(data):
        raw = part.encode('utf-8')
        if len(payload) + len(raw) > MAX_BOOK_JOURNAL_BYTES:
            raise ValueError('Active-book transaction exceeds its journal limit')
        payload.extend(raw)
    path = root / name
    def observed_version():
        if root_fd is None:
            return _book_target_version(path)
        return _book_info_version(os.stat(name, dir_fd=root_fd, follow_symlinks=False))
    def verify_contents(source, result):
        if _book_info_version(os.fstat(source.fileno())) != result:
            raise ValueError('Book transaction journal changed during publication')
        source.seek(0)
        actual = source.read(len(payload) + 1)
        if (_book_info_version(os.fstat(source.fileno())) != result or actual != payload
                or observed_version() != result):
            raise ValueError('Book transaction journal changed during publication')
        return result

    def verify_published(result, staged_stream=None, verification_slot=None):
        if (result[2] != len(payload) or not stat.S_ISREG(result[5]) or result[6] != 1):
            raise ValueError('Book transaction journal changed during publication')
        read_flags = (os.O_RDONLY | getattr(os, 'O_BINARY', 0)
                      | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
        read_name = name if root_fd is not None else path
        try:
            read_fd = os.open(read_name, read_flags, dir_fd=root_fd)
        except OSError as error:
            if error.errno not in (errno.EMFILE, errno.ENFILE):
                raise
            if staged_stream is not None:
                return verify_contents(staged_stream, result)
            if verification_slot is None:
                raise
            # The portable writer closes the staged file before rename. Free
            # the spare descriptor and still verify the installed file fully.
            verification_slot.close()
            read_fd = os.open(read_name, read_flags)
        verified = None
        try:
            with os.fdopen(read_fd, 'rb') as source:
                read_fd = None
                verified = verify_contents(source, result)
        except OSError:
            if verified is None:
                raise
            logger.warning('Could not close verified book journal reader', exc_info=True)
        finally:
            if read_fd is not None:
                os.close(read_fd)
        return verified

    def check_expected_version():
        if expected_version is not None and observed_version() != expected_version:
            raise ValueError('Book transaction journal changed; update was refused')

    def get_staged_identity(output, staged_path):
        if os.name == 'nt':
            from windows_export_staging_directory import windows_named_file_identity
            return windows_named_file_identity(staged_path)
        info = os.fstat(output.fileno())
        return info.st_dev, info.st_ino

    if create:
        temporary = _get_journal_temporary_name(name)
        temporary_path = root / temporary
        flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
                 | getattr(os, 'O_BINARY', 0))
        descriptor = None
        publication_attempted = False
        try:
            descriptor = os.open(temporary if root_fd is not None else temporary_path, flags, 0o600,
                                 dir_fd=root_fd)
            with os.fdopen(descriptor, 'wb') as output:
                descriptor = None
                if output.write(payload) != len(payload):
                    raise OSError('Short active-book journal write')
                output.flush(); os.fsync(output.fileno())
                identity = get_staged_identity(output, temporary_path)
            if on_stage is not None:
                stage_name = temporary if root_fd is not None else temporary_path
                staged = _book_info_version(os.stat(stage_name, dir_fd=root_fd, follow_symlinks=False))
                if staged[:2] != identity or not stat.S_ISREG(staged[5]) or staged[6] != 1:
                    raise ValueError('Book journal staging changed before sealing')
                on_stage(_get_book_commit_evidence(staged, payload))
                if _book_info_version(os.stat(stage_name, dir_fd=root_fd, follow_symlinks=False)) != staged:
                    raise ValueError('Book journal staging changed after sealing')
            from source_upload_publication import move_source_upload_exclusively
            root_info = root.lstat()
            if root_fd is not None:
                opened_root = os.fstat(root_fd)
                if ((opened_root.st_dev, opened_root.st_ino) !=
                        (root_info.st_dev, root_info.st_ino)):
                    raise ValueError('Book root changed before journal publication')
                publication_attempted = True
                if on_publish_attempt is not None:
                    on_publish_attempt()
                move_source_upload_exclusively(
                    temporary, name, source_dir_fd=root_fd, destination_dir_fd=root_fd)
                os.fsync(root_fd)
            else:
                publication_attempted = True
                if on_publish_attempt is not None:
                    on_publish_attempt()
                move_source_upload_exclusively(temporary_path, path)
                if publication_directory_fd is None:
                    sync_adapter_directory(str(root))
                else:
                    os.fsync(publication_directory_fd)
            result = observed_version()
            if result[:2] != identity:
                raise ValueError('Book transaction journal changed during publication')
            return verify_published(result)
        except Exception as error:
            if publication_attempted:
                raise BookJournalPublicationUncertain(
                    'Book transaction journal changed during publication or publication failed; '
                    'evidence was preserved') from error
            if isinstance(error, OSError) and error.errno in (errno.EEXIST, errno.ENOTEMPTY):
                raise ValueError('Book transaction journal is already occupied') from error
            raise
        finally:
            if descriptor is not None:
                os.close(descriptor)
            # A failure may follow a successful rename or a foreign edit to
            # either name. Preserve both as evidence; an inode alone cannot
            # prove the file still contains the data this call wrote.
    temporary = _get_journal_temporary_name(name)
    staged_path = root / temporary

    def staged_version():
        info = (staged_path.lstat() if root_fd is None
                else os.stat(temporary, dir_fd=root_fd, follow_symlinks=False))
        return _book_info_version(info)

    def publish_update(identity, directory_fd, staged_stream=None, verification_slot=None):
        staged = staged_version()
        if (staged[:2] != identity or not stat.S_ISREG(staged[5])
                or staged[6] != 1 or staged[2] != len(payload)):
            raise ValueError('Book transaction journal staging changed; update was refused')
        prepared = None
        if protect_commit:
            # The queued worker can dispatch only after verified publication.
            # Persist both possible journal identities before changing its name
            # so ordinary recovery cannot infer admission from a phase string.
            _, prior, raw = _read_book_journal(path, include_raw=True)
            if prior != expected_version:
                raise ValueError('Book transaction journal changed; update was refused')
            receipt = {
                'before': _get_book_commit_evidence(prior, raw),
                'after': _get_book_commit_evidence(staged, payload),
            }
            prepared = _write_book_journal(
                root, COMMIT_INTENT, receipt, expected_version=intent_version,
                create=intent_version is None, root_fd=root_fd,
                publication_directory_fd=directory_fd)
        # Run the last rollback-capable guards after flushing the staged file.
        if on_publish_attempt is not None:
            on_publish_attempt()
        check_expected_version()
        if staged_version() != staged:
            raise ValueError('Book transaction journal staging changed; update was refused')
        try:
            if root_fd is None:
                os.replace(staged_path, path)
            else:
                os.replace(temporary, name, src_dir_fd=root_fd, dst_dir_fd=root_fd)
            if directory_fd is not None:
                os.fsync(directory_fd)
            version = observed_version()
            if version[:2] != identity:
                raise ValueError('Book transaction journal changed during publication')
            verified = verify_published(version, staged_stream, verification_slot)
            if prepared is not None:
                if observed_version() != verified:
                    raise ValueError('Book transaction journal changed during publication')
                if dispatch_claim is not None:
                    dispatch = {**receipt, 'claim': dispatch_claim}

                    def seal_dispatch(evidence):
                        # Persist independent receipt and journal identities
                        # before making the dispatch receipt visible.
                        _write_book_journal(
                            root, DISPATCH_PROOF, {**dispatch, 'receipt': evidence,
                                                   'workspace': data['workspace'], 'phase': 'pending'},
                            create=True, root_fd=root_fd, publication_directory_fd=directory_fd)

                    _write_book_journal(root, DISPATCH_INTENT, dispatch,
                                        create=True, root_fd=root_fd,
                                        publication_directory_fd=directory_fd, on_stage=seal_dispatch)
                _clear_book_commit_intent(root, prepared, root_fd)
            return verified
        except Exception as error:
            raise BookJournalPublicationUncertain(
                'Book transaction journal update is uncertain; evidence was preserved') from error

    check_expected_version()
    flags = (os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
             | getattr(os, 'O_BINARY', 0))
    descriptor = os.open(temporary if root_fd is not None else staged_path, flags, 0o600,
                         dir_fd=root_fd)
    verified = None
    try:
        with os.fdopen(descriptor, 'w+b') as output:
            descriptor = None
            if output.write(payload) != len(payload):
                raise OSError('Short active-book journal write')
            output.flush(); os.fsync(output.fileno())
            identity = get_staged_identity(output, staged_path)
            if root_fd is not None:
                verified = publish_update(identity, root_fd, staged_stream=output)
        if root_fd is None:
            # A spare descriptor keeps exhaustion from stranding a durable
            # commit. It neither names nor pins the staged file across rename.
            with contextlib.ExitStack() as resources:
                verification_slot = resources.enter_context(open(os.devnull, 'rb'))
                directory_fd = None
                if os.name != 'nt':
                    directory_fd = os.open(root, os.O_RDONLY)
                    resources.callback(os.close, directory_fd)
                verified = publish_update(identity, directory_fd, verification_slot=verification_slot)
    except OSError:
        if verified is None:
            raise
        logger.warning('Could not close a descriptor after book journal publication', exc_info=True)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        # A temp name may now hold someone else's file. Leave it for the
        # transaction leftover inspector instead of unlinking it here.
    return verified


@_refuse_book_io('Active-book journal could not be read')
def _read_book_journal(path, *, include_raw=False):
    """-> (data, version), or (data, version, raw bytes) with include_raw."""
    before = _book_target_version(path)
    if not stat.S_ISREG(before[5]) or before[6] != 1 or before[2] > MAX_BOOK_JOURNAL_BYTES:
        raise ValueError('Active-book journal must be a bounded regular file')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, 'rb') as stream:
        opened = os.fstat(stream.fileno())
        if (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns,
                opened.st_ctime_ns, opened.st_mode, opened.st_nlink) != before:
            raise ValueError('Active-book journal changed while opening')
        raw = stream.read(before[2] + 1)
        after = os.fstat(stream.fileno())
        if (len(raw) != before[2] or (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns,
                after.st_ctime_ns, after.st_mode, after.st_nlink) != before):
            raise ValueError('Active-book journal changed while reading')
    if _book_target_version(path) != before:
        raise ValueError('Active-book journal changed while reading')
    try:
        data = loads_bounded(raw, object_pairs_hook=_journal_pairs,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Invalid journal number')))
    except (UnicodeDecodeError, json.JSONDecodeError, JSONDepthError, RecursionError) as error:
        raise ValueError('Invalid active-book transaction') from error
    return (data, before, raw) if include_raw else (data, before)


def _get_book_commit_evidence(version, raw):
    if not version[1]:
        raise ValueError('Book journal file identity is unavailable')
    # The ctime can change on rename. Keep the identity and metadata the
    # rename preserves, together with the exact bytes.
    return [*(version[index] for index in (0, 1, 2, 3, 5, 6)), hashlib.sha256(raw).hexdigest()]


def _clear_book_commit_intent(root, expected, root_fd=None, *, marker=COMMIT_INTENT):
    name = marker if root_fd is not None else root / marker
    observed = os.stat(name, dir_fd=root_fd, follow_symlinks=False)
    if _book_info_version(observed) != expected:
        raise BookJournalPublicationUncertain('Book journal commit intent changed')
    try:
        os.unlink(name, dir_fd=root_fd)
    except OSError as error:
        # A late error cannot undo an observed removal. The callers still
        # sync the name change before any disposal of workspace backups.
        try:
            os.stat(name, dir_fd=root_fd, follow_symlinks=False)
        except FileNotFoundError:
            logger.warning('Book commit intent was removed despite an unlink error: %s', error)
        else:
            raise


def _read_optional_book_marker(root, name, *, include_raw=False):
    path = root / name
    try:
        path.lstat()
    except FileNotFoundError:
        return None
    return _read_book_journal(path, include_raw=include_raw)


def _read_dispatch_proof(root):
    proof = _read_optional_book_marker(root, DISPATCH_PROOF)
    if proof is None:
        return None
    record, version = proof
    if (not isinstance(record, dict)
            or set(record) - {'restart_predecessor'} != {'before', 'after', 'claim', 'receipt', 'workspace', 'phase'}
            or not isinstance(record['claim'], str) or re.fullmatch(r'[0-9a-f]{32}', record['claim']) is None
            or not isinstance(record['workspace'], str) or not _STAGING_LEFTOVER_NAME.fullmatch(record['workspace'])
            or ('restart_predecessor' in record and (not isinstance(record['restart_predecessor'], str)
                or re.fullmatch(r'[0-9a-f]{32}', record['restart_predecessor']) is None
                or record['restart_predecessor'] == record['claim']))
            or record['phase'] not in ('pending', 'cancelled', 'cancelled-for-restart', 'confirmed')):
        raise BookJournalPublicationUncertain('Book worker proof is invalid')
    return record, version


def _require_dispatched_book_state(root, data, claim):
    """Tie the worker claim to the exact state artifact the journal published."""
    row = next((entry for entry in data['entries'] if entry['path'] == 'state.json'), None)
    state_path = root / 'state.json'
    if row is None:
        raise BookJournalPublicationUncertain('Book worker has no published state')
    state, version, raw = _read_book_journal(state_path, include_raw=True)
    if (not isinstance(state, dict) or state.get('script_generation_run_id') != claim
            or row.get('new_file_identity') != list(version[:2])
            or row.get('new_sha256') != hashlib.sha256(raw).hexdigest()
            or not _is_book_file_generation_current(row, 'new_file_generation', state_path)
            or _book_target_version(state_path) != version):
        raise BookJournalPublicationUncertain('Book state does not belong to the dispatched worker')
    return state


def _validate_script_startup_cancel(record):
    selection = record.get('selection') if isinstance(record, dict) else None
    if (not isinstance(record, dict)
            or set(record) != {'claim_id', 'selection', 'allows_restart', 'prior_run'}
            or not isinstance(record['claim_id'], str) or re.fullmatch(r'[0-9a-f]{32}', record['claim_id']) is None
            or (record['prior_run'] is not None and (not isinstance(record['prior_run'], str)
                or re.fullmatch(r'[0-9a-f]{32}', record['prior_run']) is None))
            or type(record['allows_restart']) is not bool
            or not isinstance(selection, dict)
            or set(selection) != {'book_token', 'source_sha256', 'source_path'}
            or not _valid_book_digest(selection['book_token']) or not _valid_book_digest(selection['source_sha256'])
            or not isinstance(selection['source_path'], str) or not selection['source_path']):
        raise BookJournalPublicationUncertain('Script startup cancellation record is invalid')


def _read_script_startup_cancel(root):
    try:
        saved = _read_optional_book_marker(root, _SCRIPT_STARTUP_CANCEL)
    except (OSError, ValueError) as error:
        raise BookJournalPublicationUncertain('Script startup cancellation record could not be read') from error
    if saved is not None:
        _validate_script_startup_cancel(saved[0])
    return saved


def _save_script_startup_rollback(root, data, owner):
    # The rollback restores the earlier state verbatim. Keep a fresh consent
    # from this worker's Cancel, or remember that its predecessor's was spent.
    cancelled = owner['phase'] in ('cancelled', 'cancelled-for-restart')
    if not cancelled and 'restart_predecessor' not in owner:
        return
    admitted_state = _require_dispatched_book_state(root, data, owner['claim'])
    index, row = next((index, row) for index, row in enumerate(data['entries']) if row['path'] == 'state.json')
    backup = root / data['workspace'] / _get_book_backup_slot(row, index, data['version'] == _EXCHANGE_JOURNAL_VERSION)
    _validate_byte_original(row, backup)
    prior_state, _, raw = _read_book_journal(backup, include_raw=True)
    if not isinstance(prior_state, dict) or hashlib.sha256(raw).hexdigest() != row['old_sha256']:
        raise BookJournalPublicationUncertain('Script startup has no verified prior state')
    record = {
        'claim_id': owner['claim'] if cancelled else owner['restart_predecessor'],
        'selection': admitted_state.get('script_generation_selection'),
        'allows_restart': owner['phase'] == 'cancelled-for-restart',
        'prior_run': prior_state.get(SCRIPT_LAST_ADMITTED_RUN_ID),
    }
    _validate_script_startup_cancel(record)
    saved = _read_script_startup_cancel(root)
    if saved is None or saved[0] != record:
        _write_book_journal(root, _SCRIPT_STARTUP_CANCEL, record, create=saved is None,
                            expected_version=saved[1] if saved is not None else None)


def get_script_startup_cancel_locked(data_dir, state, selection):
    """Return the stopped startup for the restored generation and selected book."""
    saved = _read_script_startup_cancel(Path(data_dir))
    if saved is not None:
        record, _ = saved
        if (record['prior_run'] == state.get(SCRIPT_LAST_ADMITTED_RUN_ID)
                and record['selection']['book_token'] == selection['book_token']):
            return record
    return None


def _read_book_commit_intents(root, data, journal_version, raw):
    intent = _read_optional_book_marker(root, COMMIT_INTENT)
    dispatch = _read_optional_book_marker(root, DISPATCH_INTENT, include_raw=True)
    sealed = _read_dispatch_proof(root)
    if intent is None and dispatch is None and sealed is None:
        return None, None, None
    proof = _get_book_commit_evidence(journal_version, raw)
    if intent is not None:
        receipt, _ = intent
        if (not isinstance(receipt, dict) or set(receipt) != {'before', 'after'}
                or proof not in (receipt['before'], receipt['after'])
                or data['phase'] not in ('publishing', 'committed')):
            raise ValueError('Book journal does not match the prepared publication')
    if sealed is not None:
        owner, _ = sealed
        if (proof != owner['after'] or data['phase'] != 'committed'
                or data['workspace'] != owner['workspace']
                or (intent is not None and intent[0] != {key: owner[key] for key in ('before', 'after')})
                or (owner['phase'] == 'confirmed' and (intent is not None or dispatch is not None))):
            raise BookJournalPublicationUncertain('Book journal does not match the worker proof')
        _require_dispatched_book_state(root, data, owner['claim'])
        if dispatch is not None:
            handoff, version, raw_receipt = dispatch
            if (handoff != {key: owner[key] for key in ('before', 'after', 'claim')}
                    or _get_book_commit_evidence(version, raw_receipt) != owner['receipt']):
                raise BookJournalPublicationUncertain('Book worker handoff changed')
    elif dispatch is not None:
        raise BookJournalPublicationUncertain('Book worker handoff has no ownership proof')
    return intent, dispatch, sealed


def _get_completed_dispatch_proof(root):
    sealed = _read_dispatch_proof(root)
    if (sealed is None or sealed[0]['phase'] != 'confirmed'
            or _is_book_workspace_present(root / sealed[0]['workspace'])
            or any(_is_book_workspace_present(root / name) for name in (COMMIT_INTENT, DISPATCH_INTENT))):
        raise BookJournalPublicationUncertain('Book worker proof remains without a journal')
    return sealed


def _finish_confirmed_dispatch(root, root_identity, journal, journal_version, proof_version,
                               cancel_check=None):
    try:
        _recover_book_journal(root, root_identity, journal, cancel_check, expected_version=journal_version)
    except OSError as error:
        # A verified commitment can retry its own cleanup.
        _recover_book_journal(root, root_identity, journal, cancel_check, expected_version=journal_version)
        logger.warning('Book worker handoff committed and recovered after cleanup error (errno %s).',
                       error.errno)
    _clear_book_commit_intent(root, proof_version, marker=DISPATCH_PROOF)
    sync_adapter_directory(str(root))


def _resolve_book_commit_intent(root, root_identity, cancel_check):
    """Settle verified work, or roll back an undelivered job after its slot is idle."""
    if not any(_is_book_workspace_present(root / name) for name in _BOOK_INTENTS):
        return False
    try:
        journal = root / JOURNAL
        if not _is_book_workspace_present(journal):
            _, version = _get_completed_dispatch_proof(root)
            _clear_book_commit_intent(root, version, marker=DISPATCH_PROOF)
            sync_adapter_directory(str(root))
            return True
        data, journal_version, raw = _read_book_journal(journal, include_raw=True)
        _validate_recovery_journal_shape(root, journal, data)
        intent, dispatch, sealed = _read_book_commit_intents(root, data, journal_version, raw)
        if sealed is not None:
            owner, proof_version = sealed
            if owner['phase'] == 'confirmed':
                _finish_confirmed_dispatch(root, root_identity, journal, journal_version,
                                           proof_version, cancel_check)
                return True
            from task_ownership import TaskOwnershipBusy, acquire_task_slot, ensure_task_ownership_directory
            try:
                slot = acquire_task_slot(ensure_task_ownership_directory(root), 'script')
            except TaskOwnershipBusy as error:
                raise TimeoutError('Waiting for the admitted script worker') from error
            with slot:
                _save_script_startup_rollback(root, data, owner)
                # Keep the prepared proof live throughout receipt removal.
                if intent is None:
                    receipt = {key: owner[key] for key in ('before', 'after')}
                    intent_version = _write_book_journal(root, COMMIT_INTENT, receipt, create=True)
                    intent = (receipt, intent_version)
                if dispatch is not None:
                    _clear_book_commit_intent(root, dispatch[1], marker=DISPATCH_INTENT)
                _clear_book_commit_intent(root, proof_version, marker=DISPATCH_PROOF)
                sync_adapter_directory(str(root))
        if intent is None:
            raise ValueError('Book publication intent disappeared during recovery')
        _, intent_version = intent
        if data['phase'] == 'committed':
            # Roll back through the existing publishing protocol. Protect
            # this rewrite too, so a second interruption can prove either
            # inode and enter the same rollback again.
            journal_version = _write_book_journal(
                root, JOURNAL, {**data, 'phase': 'publishing'}, expected_version=journal_version,
                protect_commit=True, intent_version=intent_version)
        else:
            _require_book_journal_version(root, journal_version)
            _clear_book_commit_intent(root, intent_version)
        sync_adapter_directory(str(root))
        _recover_book_journal(root, root_identity, journal, cancel_check,
                              expected_version=journal_version)
        return True
    except (BookJournalPublicationUncertain, TimeoutError):
        raise
    except (OSError, ValueError) as error:
        raise BookJournalPublicationUncertain(
            'Book journal publication intent could not be resolved; evidence was preserved') from error


def _read_current_book_handoff(root):
    journal = root / JOURNAL
    data, version, raw = _read_book_journal(journal, include_raw=True)
    _validate_recovery_journal_shape(root, journal, data)
    intent, dispatch, sealed = _read_book_commit_intents(root, data, version, raw)
    if intent is not None or sealed is None:
        raise BookJournalPublicationUncertain('Book publication was not handed to a worker')
    return version, dispatch, sealed


def save_script_restart_launch(data_dir, claim_id, predecessor, *, may_have_launched):
    """Record a scoped launch before the owner can start it, or clear a proven rejection."""
    with book_operator_locked(data_dir) as (root, _):
        version, dispatch, (owner, proof_version) = _read_current_book_handoff(root)
        if owner['claim'] != claim_id or dispatch is None:
            raise BookJournalPublicationUncertain('Script launch does not belong to the admitted worker')
        if may_have_launched:
            if owner['phase'] in ('cancelled', 'cancelled-for-restart'):
                return False
            if owner['phase'] != 'pending' or 'restart_predecessor' in owner:
                raise BookJournalPublicationUncertain('Script restart can no longer be launched')
            owner = {**owner, 'restart_predecessor': predecessor}
        else:
            if owner.get('restart_predecessor') != predecessor:
                raise BookJournalPublicationUncertain('Script launch rejection does not match its predecessor')
            owner = {key: value for key, value in owner.items() if key != 'restart_predecessor'}
        _require_book_journal_version(root, version)
        _write_book_journal(root, DISPATCH_PROOF, owner, expected_version=proof_version,
                            on_publish_attempt=lambda: _require_book_journal_version(root, version))
        return True


def cancel_book_worker_handoff_locked(root, claim_id, *, for_restart=False):
    """Fence the active startup without restoring or editing its book state."""
    if not any(_is_book_workspace_present(root / name) for name in (DISPATCH_INTENT, DISPATCH_PROOF)):
        return False
    version, dispatch, (owner, proof_version) = _read_current_book_handoff(root)
    if owner['claim'] != claim_id:
        raise BookJournalPublicationUncertain('Book cancellation does not belong to the admitted worker')
    if owner['phase'] == 'confirmed':
        return False
    if dispatch is None:
        raise BookJournalPublicationUncertain('Book startup cancellation could not verify its receipt')
    if owner['phase'] == 'pending' or (owner['phase'] == 'cancelled' and for_restart):
        _require_book_journal_version(root, version)
        phase = 'cancelled-for-restart' if for_restart else 'cancelled'
        _write_book_journal(root, DISPATCH_PROOF, {**owner, 'phase': phase},
                            expected_version=proof_version)
    return True


def finish_book_worker_handoff(data_dir, claim_id):
    """A dispatched worker claims its exact publication before writing progress."""
    with book_operator_locked(data_dir) as (root, identity):
        if not any(_is_book_workspace_present(root / name) for name in (DISPATCH_INTENT, DISPATCH_PROOF)):
            if _is_book_workspace_present(root / COMMIT_INTENT):
                raise BookJournalPublicationUncertain('Book publication was not handed to a worker')
            return
        if not _is_book_workspace_present(root / JOURNAL):
            owner, proof_version = _get_completed_dispatch_proof(root)
            if owner['claim'] != claim_id:
                raise BookJournalPublicationUncertain('Book publication belongs to another worker')
            _clear_book_commit_intent(root, proof_version, marker=DISPATCH_PROOF)
            sync_adapter_directory(str(root))
            return
        version, dispatch, (owner, proof_version) = _read_current_book_handoff(root)
        if owner['claim'] != claim_id:
            raise BookJournalPublicationUncertain('Book publication does not belong to the dispatched worker')
        if owner['phase'] != 'confirmed':
            if owner['phase'] != 'pending' or dispatch is None:
                raise BookJournalPublicationUncertain('Book startup was cancelled or could not be confirmed')
            _require_book_journal_version(root, version)
            _clear_book_commit_intent(root, dispatch[1], marker=DISPATCH_INTENT)
            # Receipt removal is not settlement. A disputed journal must
            # still fail closed on the next admission after a worker refusal.
            _require_book_journal_version(root, version)
            proof_version = _write_book_journal(
                root, DISPATCH_PROOF, {**owner, 'phase': 'confirmed'}, expected_version=proof_version,
                on_publish_attempt=lambda: _require_book_journal_version(root, version))
        _finish_confirmed_dispatch(root, identity, root / JOURNAL, version, proof_version)


@dataclass(frozen=True)
class _AnchoredPair:
    """Two names under one admitted root, with descriptors for their parents."""
    source_fd: int
    destination_fd: int
    source_name: str
    destination_name: str
    sync_parents: object
    require_named_parents: object
    require_expected_parents: object


@contextlib.contextmanager
def _anchored_mutation(anchor, source, destination, *, anchor_identity=None,
                       source_parent_identity=None, destination_parent_identity=None):
    """POSIX: open the admitted root and both parents without following
    links, and yield an _AnchoredPair whose checks bind them (#1660).

    The setup _move and _exchange share: refuse an escaping or aliased path,
    pin the root, open each parent by no-follow walk, and provide the
    root/parent rechecks and the parent fsync. The checks are stat-then-act:
    POSIX has no inode-conditional rename, so a later swap stays possible."""
    if (os.open not in os.supports_dir_fd or os.stat not in os.supports_dir_fd
            or os.stat not in os.supports_follow_symlinks
            or not hasattr(os, 'O_DIRECTORY') or not hasattr(os, 'O_NOFOLLOW')):
        raise OSError(errno.ENOTSUP, 'Safe anchored book moves are unavailable')
    from direct_path_admission import is_plain_path
    root = Path(os.path.abspath(anchor))
    if not is_plain_path(root):  # also refuses a symlinked root itself
        raise ValueError('Book move root changed; recovery evidence was preserved')
    source, destination = Path(os.path.abspath(source)), Path(os.path.abspath(destination))
    try:
        source_rel = source.relative_to(root)
        destination_rel = destination.relative_to(root)
    except ValueError as error:
        raise ValueError('Book move escapes its admitted root') from error
    if not source_rel.parts or not destination_rel.parts:
        raise ValueError('Book move requires file or directory names')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with contextlib.ExitStack() as stack:
        root_fd = os.open(root, flags)
        stack.callback(os.close, root_fd)
        opened_root = os.fstat(root_fd)
        try:
            named_root = root.lstat()
        except OSError as error:
            raise ValueError('Book move root changed; recovery evidence was preserved') from error
        if ((opened_root.st_dev, opened_root.st_ino) !=
                (named_root.st_dev, named_root.st_ino)
                or anchor_identity is not None
                and (opened_root.st_dev, opened_root.st_ino) != anchor_identity):
            raise ValueError('Book move root changed; recovery evidence was preserved')
        def parent_fd(relative):
            # Retain only the current descriptor while walking. A
            # deeply nested book must not exhaust the process limit.
            current = os.dup(root_fd)
            try:
                for component in relative.parts[:-1]:
                    try:
                        next_fd = os.open(component, flags, dir_fd=current)
                    except OSError as error:
                        raise ValueError('Book move parent changed; recovery evidence was preserved') from error
                    os.close(current)
                    current = next_fd
            except BaseException:
                os.close(current)
                raise
            stack.callback(os.close, current)
            return current
        source_fd = parent_fd(source_rel)
        destination_fd = parent_fd(destination_rel)
        def sync_parents():
            first_error = None
            for fd in dict.fromkeys((source_fd, destination_fd)):
                try:
                    os.fsync(fd)
                except OSError as error:
                    if first_error is None:
                        first_error = error
            if first_error is not None:
                raise first_error
        def require_expected_parents():
            # Bind the descriptors actually used to the entire
            # persisted no-follow chain, not only the leaf. This is a
            # stat-then-rename check: POSIX has no inode-conditional
            # rename, so a later swap remains possible.
            for relative, opened_fd, expected in (
                    (source_rel, source_fd, source_parent_identity),
                    (destination_rel, destination_fd, destination_parent_identity)):
                if expected is None:
                    continue
                if not isinstance(expected, (list, tuple)) or not expected:
                    raise ValueError('Book move parent changed; recovery evidence was preserved')
                if not isinstance(expected[0], (list, tuple)):
                    if (len(expected) != 2
                            or any(type(value) is not int or value < 0 for value in expected)):
                        raise ValueError('Book move parent changed; recovery evidence was preserved')
                    info = os.fstat(opened_fd)
                    if (info.st_dev, info.st_ino) != tuple(expected):
                        raise ValueError('Book move parent changed; recovery evidence was preserved')
                    continue
                chain = [list(pair) if isinstance(pair, (list, tuple)) else pair
                         for pair in expected]
                if any(not isinstance(pair, list) or len(pair) != 2
                       or any(type(value) is not int or value < 0 for value in pair)
                       for pair in chain):
                    raise ValueError('Book move parent changed; recovery evidence was preserved')
                try:
                    actual = _capture_target_parent_identities(root_fd, str(relative))
                except OSError as error:
                    raise ValueError('Book move parent changed; recovery evidence was preserved') from error
                if actual != chain:
                    raise ValueError('Book move parent changed; recovery evidence was preserved')
                info = os.fstat(opened_fd)
                if [info.st_dev, info.st_ino] != actual[-1]:
                    raise ValueError('Book move parent changed; recovery evidence was preserved')
        def require_named_parents():
            # Recheck the admitted root on every call: for root-level
            # and nested moves parent_fd alone cannot observe a root
            # rename/recreate/disappearance after the primary move.
            # Only root.lstat() is translated; os.fstat failures such
            # as a closed descriptor are programming defects and
            # must not be swallowed as a root change.
            opened_root_now = os.fstat(root_fd)
            try:
                named_root_now = root.lstat()
            except OSError as error:
                raise ValueError('Book move root changed; recovery evidence was preserved') from error
            if ((opened_root_now.st_dev, opened_root_now.st_ino) !=
                    (named_root_now.st_dev, named_root_now.st_ino)
                    or anchor_identity is not None
                    and (opened_root_now.st_dev, opened_root_now.st_ino) != anchor_identity):
                raise ValueError('Book move root changed; recovery evidence was preserved')
            for relative, opened in ((source_rel, source_fd), (destination_rel, destination_fd)):
                current = parent_fd(relative)
                first, second = os.fstat(opened), os.fstat(current)
                if (first.st_dev, first.st_ino) != (second.st_dev, second.st_ino):
                    raise ValueError('Book move parent changed; recovery evidence was preserved')
        yield _AnchoredPair(source_fd, destination_fd, source_rel.name, destination_rel.name,
                            sync_parents, require_named_parents, require_expected_parents)


def _move(source, destination, *, exclusive=False, anchor=None, anchor_identity=None,
          root_guard=None, source_parent_identity=None, destination_parent_identity=None,
          expected_source_identity=None, expected_source_generation=None,
          before_move=None):
    """Move one name, optionally proving what it moves (the #1816 rule).

    With exclusive=True this is an atomic no-overwrite rename: an occupied
    destination fails instead of being replaced. Without it the call is a plain
    os.replace: the root, parent and source expectations may not be passed at
    all (the function refuses them), so only "the call returned" holds.

    What a caller may assume, by outcome:

      returns            The entry is at the destination. On POSIX the parent
                         directories were fsynced; on Windows the pinned
                         parent guards were rechecked instead. It is the
                         object the caller's expectations named (identity, or
                         identity plus generation, and the parent chains) at
                         the moment of the rename. Nothing is promised about
                         a later writer, and the destination may already hold
                         a new object by the time the caller looks.

      raises before the rename
                         Nothing moved: the source, the destination and the
                         parents are as the caller left them. This covers the
                         expectation checks (a changed root, a changed parent,
                         a changed identity or generation, a malformed
                         expectation) and a rename that fails outright (for
                         example EEXIST on an occupied destination).

      raises after the rename
                         An error is not evidence that nothing moved. On POSIX
                         the post-rename root/parent recheck raises
                         'Book move root changed / parent changed; recovery
                         evidence was preserved'. On Windows the pinned-parent
                         guard raises StageDirectoryChanged (an OSError) after
                         the move. In both cases the entry DID move and is
                         deliberately not moved back: once the named root or a
                         parent has changed, the caller's authority over
                         either name is gone and a reverse rename could write
                         over someone else's entry. The caller must let the
                         error stand and leave recovery to classify from the
                         journal; it must not rename either name again.
                         Preserving the evidence instead of guessing is the
                         rule #1816 established.

    _move has no diverged or parked outcome. A rename either did not happen or
    happened once, so there is no "both objects alive but not where we put
    them" and no "cannot tell whether it moved" state: those exist only for
    _exchange, whose swap can meet a writer's object (BookExchangeDiverged) or
    fail to prove itself (BookExchangeParked)."""
    if expected_source_generation is not None and expected_source_identity is None:
        raise ValueError('Book artifact generation requires an identity-bound move; recovery evidence was preserved')
    if (source_parent_identity is not None or destination_parent_identity is not None
            or expected_source_identity is not None or expected_source_generation is not None):
        if not exclusive or anchor is None:
            raise ValueError('Book move expectation requires an anchored exclusive move; recovery evidence was preserved')

    def require_forward_authority():
        # Forward-only pre-move validator: after every blocking preparation and
        # identity/parent check, immediately before the exclusive rename, so a
        # stop acknowledged during preparation cannot still move the object.
        # Recovery passes no callback and performs its own authorized moves.
        if before_move is not None:
            before_move()

    if exclusive:
        from source_upload_publication import move_source_upload_exclusively
        if anchor is None:
            require_forward_authority()
            move_source_upload_exclusively(source, destination)
        elif os.name == 'nt':
            from windows_export_staging_directory import guard_windows_book_move_parents
            with guard_windows_book_move_parents(
                    anchor, source, destination, root_guard=root_guard):
                current_root = Path(anchor).lstat()
                if (anchor_identity is not None and
                        (current_root.st_dev, current_root.st_ino) != anchor_identity):
                    raise ValueError('Book move root changed; recovery evidence was preserved')
                for moved, expected in ((Path(source), source_parent_identity),
                                        (Path(destination), destination_parent_identity)):
                    parent_path = moved.parent
                    if expected is None:
                        continue
                    if not isinstance(expected, (list, tuple)) or not expected:
                        raise ValueError('Book move parent changed; recovery evidence was preserved')
                    if isinstance(expected[0], (list, tuple)):
                        if any(not isinstance(pair, (list, tuple)) or len(pair) != 2
                               or any(type(value) is not int or value < 0 for value in pair)
                               for pair in expected):
                            raise ValueError('Book move parent changed; recovery evidence was preserved')
                        # A full persisted chain: recheck every ancestor, as the
                        # POSIX branch does, not only the leaf parent (#1660).
                        try:
                            current = _capture_target_parent_identities_path(
                                anchor, moved.relative_to(anchor).as_posix())
                        except (OSError, ValueError) as error:
                            raise ValueError('Book move parent changed; recovery evidence was preserved') from error
                        if current != [list(pair) for pair in expected]:
                            raise ValueError('Book move parent changed; recovery evidence was preserved')
                        chain = expected[-1]
                    else:
                        chain = expected
                    try:
                        info = parent_path.lstat()
                    except OSError as error:
                        raise ValueError('Book move parent changed; recovery evidence was preserved') from error
                    if (not isinstance(chain, (list, tuple)) or len(chain) != 2
                            or any(type(value) is not int or value < 0 for value in chain)
                            or [info.st_dev, info.st_ino] != list(chain)):
                        raise ValueError('Book move parent changed; recovery evidence was preserved')
                if expected_source_identity is not None:
                    if (not isinstance(expected_source_identity, (list, tuple))
                            or len(expected_source_identity) not in (2, 6)
                            or any(type(value) is not int for value in expected_source_identity)
                            or any(expected_source_identity[index] < 0 for index in (
                                (0, 1) if len(expected_source_identity) == 2 else (0, 1, 2, 4, 5)))):
                        raise ValueError('Book artifact changed during its move; recovery evidence was preserved')
                    try:
                        info = Path(source).lstat()
                    except OSError as error:
                        raise ValueError('Book artifact changed during its move; recovery evidence was preserved') from error
                    if len(expected_source_identity) == 2:
                        if [info.st_dev, info.st_ino] != list(expected_source_identity):
                            raise ValueError('Book artifact changed during its move; recovery evidence was preserved')
                    else:
                        version = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
                                   info.st_mode, info.st_nlink)
                        if list(version) != list(expected_source_identity):
                            raise ValueError('Book artifact changed during its move; recovery evidence was preserved')
                    if expected_source_generation is not None:
                        try:
                            generation = get_book_file_generation(source)
                        except OSError as error:
                            raise ValueError(
                                'Book artifact changed during its move; recovery evidence was preserved') from error
                        if generation != expected_source_generation:
                            raise ValueError('Book artifact changed during its move; recovery evidence was preserved')
                require_forward_authority()
                # Rename the object the handle verified, not whatever the source
                # name holds by now (#1660): a path rename would re-resolve it.
                from windows_export_staging_directory import StageDirectoryChanged, windows_rename_verified
                try:
                    windows_rename_verified(source, destination, expected_source_identity)
                except StageDirectoryChanged as error:
                    raise ValueError(
                        'Book artifact changed during its move; recovery evidence was preserved') from error
                except OSError as error:
                    # The refusal must say which file another program has open
                    # (#3836). Only the name: an error text must not hold a folder.
                    if error.filename is None:
                        error.filename = Path(source).name
                    raise
            return
        else:
            with _anchored_mutation(
                    anchor, source, destination, anchor_identity=anchor_identity,
                    source_parent_identity=source_parent_identity,
                    destination_parent_identity=destination_parent_identity) as pair:
                def require_expected_source():
                    if expected_source_identity is None:
                        return
                    valid_identity = (
                        isinstance(expected_source_identity, (list, tuple))
                        and len(expected_source_identity) in (2, 6)
                        and all(type(value) is int for value in expected_source_identity)
                        and (all(value >= 0 for value in expected_source_identity)
                             if len(expected_source_identity) == 2 else
                             all(expected_source_identity[index] >= 0
                                 for index in (0, 1, 2, 4, 5))))
                    if not valid_identity:
                        raise ValueError('Book artifact changed during its move; recovery evidence was preserved')
                    try:
                        info = os.stat(pair.source_name, dir_fd=pair.source_fd, follow_symlinks=False)
                    except OSError as error:
                        raise ValueError('Book artifact changed during its move; recovery evidence was preserved') from error
                    if len(expected_source_identity) == 2:
                        if [info.st_dev, info.st_ino] != list(expected_source_identity):
                            raise ValueError('Book artifact changed during its move; recovery evidence was preserved')
                    else:
                        version = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_mode, info.st_nlink)
                        if list(version) != list(expected_source_identity):
                            raise ValueError('Book artifact changed during its move; recovery evidence was preserved')
                    if expected_source_generation is not None:
                        try:
                            generation = get_book_file_generation(pair.source_name, dir_fd=pair.source_fd)
                        except OSError as error:
                            raise ValueError('Book artifact changed during its move; recovery evidence was preserved') from error
                        if generation != expected_source_generation:
                            raise ValueError('Book artifact changed during its move; recovery evidence was preserved')
                pair.require_named_parents()
                pair.require_expected_parents()
                require_expected_source()
                require_forward_authority()
                move_source_upload_exclusively(pair.source_name, pair.destination_name,
                    source_dir_fd=pair.source_fd, destination_dir_fd=pair.destination_fd)
                try:
                    pair.require_named_parents()
                    # The leaf descriptor can remain identical after an
                    # ancestor is replaced and the leaf is moved back under
                    # the new chain.  Recheck the complete persisted chain,
                    # not only the still-open leaf parent.
                    pair.require_expected_parents()
                except BaseException as parent_error:
                    # A parent renamed after the pre-move check still leaves the
                    # descriptor valid, but named-parent authority is lost: the
                    # destination name may now select a foreign entry and the
                    # source name may be occupied by one. No stat can make a
                    # POSIX rename conditional on source inode identity
                    # (RENAME_NOREPLACE only protects destination existence),
                    # so never reverse either name here. Preserve the moved
                    # entry, the journal and the caller's recovery fence; the
                    # transaction is fenced rather than automatically rolled
                    # back. Ordinary rollback with valid parents is unchanged
                    # because this branch is only taken on parent change.
                    # Exception priority: the original parent/interrupt error
                    # always wins over secondary directory-sync OSErrors.
                    # Attempt both distinct parent fds even if the first
                    # sync fails, retaining the FIRST OSError as explicit
                    # cause. Only OSError is caught, so a new interrupt from
                    # sync propagates as itself, never as ValueError.
                    try:
                        pair.sync_parents()
                    except OSError as first_sync_error:
                        # The sync error is the explicit secondary failure, but
                        # retain the OSError that originally proved authority
                        # loss underneath it instead of creating a two-node
                        # parent_error <-> sync_error context cycle.
                        original_cause = parent_error.__cause__
                        if original_cause is not None:
                            seen = {id(parent_error), id(first_sync_error)}
                            tail = first_sync_error
                            while tail.__cause__ is not None and id(tail.__cause__) not in seen:
                                tail = tail.__cause__
                                seen.add(id(tail))
                            if id(original_cause) not in seen:
                                tail.__cause__ = original_cause
                                tail.__suppress_context__ = True
                        if first_sync_error.__context__ is parent_error:
                            first_sync_error.__context__ = None
                        raise parent_error from first_sync_error
                    raise
                pair.sync_parents()
            return
    else:
        os.replace(source, destination)
    sync_adapter_directory(str(source.parent))
    if destination.parent != source.parent:
        sync_adapter_directory(str(destination.parent))


def _exchange(source, destination, *, anchor, anchor_identity=None,
              source_parent_identity=None, destination_parent_identity=None,
              expect_source, expect_destination):
    """POSIX: atomically swap two existing names, then prove both (#1660).

    expect_source / expect_destination are predicates (dir_fd, name) -> bool
    built from journal evidence, never from what is observed now: they say
    which object each name must hold before the swap. A predicate should
    return False, not raise, for a missing or wrong name; one that raises
    counts as False. Which object a name holds is decided by (dev, ino) on
    two distinct objects (an exchange updates ctime, and a moved directory
    may change its own mtime); content and generation proof belong to the
    predicates.

    Outcomes, and what a caller may assume after each (the #1816 rule):

      return                  swapped, proven at both names, parents fsynced.
                              Each name holds the object the other predicate
                              accepted. Nothing is promised about a later
                              writer, or about the parent chain after the last
                              check: POSIX has no inode-conditional rename, so
                              the final check and the syscall are two steps.
      ValueError              refused before anything moved: a name failed its
                              predicate or vanished, the two names are one
                              object, or the root/parents changed. Nothing was
                              swapped, so the caller may roll back freely.
                              A ValueError raised after a proven swap means
                              the root or a parent changed between the swap
                              and the recheck; that swap stands (it is not
                              undone, per #1816) and the caller must treat the
                              names as no longer its own.
      OSError                 the exchange syscall itself failed; nothing
                              moved. Its errno is NOT a capability signal
                              (EINVAL is also an invalid exchange): callers
                              decide capability with probe_exchange_support
                              before mutating. Windows raises ENOTSUP.
      BookExchangeDiverged    not the journal's pair; exactly one more
                              exchange was made. Both objects still exist,
                              one at each name, but the names need NOT hold
                              what they held before the call; classify from
                              the recorded evidence, never from this
                              exception's type alone.
      BookExchangeParked      an exchange may or may not have happened and
                              could not be proven or undone. Both names are
                              left where they are: nothing is moved back,
                              overwritten or deleted, and the caller may not
                              assume either state from the exception alone:
                              only recovery, reading the journal, can decide.
                              It is never an ordinary refusal.
    A proven swap is checked against the root and parents before the parent
    fsync, and a failure there is reported without undoing the swap, since
    authority over the names is no longer proven (the #1816 rule)."""
    from source_upload_publication import exchange_source_upload_names
    if os.name == 'nt':
        raise OSError(errno.ENOTSUP, 'Book exchange publication is unavailable')
    if not callable(expect_source) or not callable(expect_destination):
        raise TypeError('Book exchange expectations must be predicates')
    refused = 'Book exchange refused: a name no longer holds the journaled object; recovery evidence was preserved'
    unproven = 'Book exchange could not be proven or undone; recovery evidence was preserved'
    with _anchored_mutation(
            anchor, source, destination, anchor_identity=anchor_identity,
            source_parent_identity=source_parent_identity,
            destination_parent_identity=destination_parent_identity) as pair:
        def holds(predicate, dir_fd, name):
            try:
                return predicate(dir_fd, name) is True
            except Exception:
                return False
        def observe():
            identities = []
            for dir_fd, name in ((pair.source_fd, pair.source_name),
                                 (pair.destination_fd, pair.destination_name)):
                info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
                identities.append((info.st_dev, info.st_ino))
            return tuple(identities)
        def swap():
            exchange_source_upload_names(pair.source_name, pair.destination_name,
                                         source_dir_fd=pair.source_fd,
                                         destination_dir_fd=pair.destination_fd)
        pair.require_named_parents()
        pair.require_expected_parents()
        source_parent, destination_parent = os.fstat(pair.source_fd), os.fstat(pair.destination_fd)
        if ((source_parent.st_dev, source_parent.st_ino)
                == (destination_parent.st_dev, destination_parent.st_ino)
                and pair.source_name == pair.destination_name):
            raise ValueError('Book exchange needs two different names')
        if (not holds(expect_source, pair.source_fd, pair.source_name)
                or not holds(expect_destination, pair.destination_fd, pair.destination_name)):
            raise ValueError(refused)
        try:
            before = observe()
        except OSError as error:
            raise ValueError(refused) from error   # nothing has moved yet
        if before[0] == before[1]:
            raise ValueError('Book exchange needs two different objects')
        swap()
        try:
            after = observe()
        except OSError as error:
            raise BookExchangeParked(unproven, before=before) from error
        if (after == (before[1], before[0])
                and holds(expect_source, pair.destination_fd, pair.destination_name)
                and holds(expect_destination, pair.source_fd, pair.source_name)):
            try:
                pair.require_named_parents()
                pair.require_expected_parents()
            except BaseException:
                # As in _move: still try to make the proven swap durable, but
                # the authority loss is the error the caller must see.
                with contextlib.suppress(OSError):
                    pair.sync_parents()
                raise
            pair.sync_parents()
            return
        # Not the pair we proved: a writer changed a side. Make exactly one
        # more exchange, only if the names still hold what was just observed.
        try:
            if observe() != after:
                raise BookExchangeParked(unproven, before=before, after=after)
            swap()
            undone = observe()
        except OSError as error:
            raise BookExchangeParked(unproven, before=before, after=after) from error
        if undone != (after[1], after[0]):
            raise BookExchangeParked(unproven, before=before, after=after, undone=undone)
        diverged = BookExchangeDiverged(
            "Book exchange met an object that was not the journal's; one more exchange "
            'was made and recovery evidence was preserved', before=before, after=after, undone=undone)
        try:
            pair.sync_parents()
        except OSError as sync_error:
            raise diverged from sync_error
        raise diverged


# --- #1660 protocol v4: one exchange per published file -------------------
# On a filesystem that supports the exchange, a v4 journal is written when any
# row replaces, removes or creates a target; only a transaction that moves
# nothing stays v3 (see apply_book_state_locked). A replacement turns
# T=O, W/new-i=N into T=N, W/new-i=O. A removal and a creation exchange the
# target with a same-type placeholder, so the backup and the publication are
# one syscall and an uncommitted row is one exchange away from the book's
# previous state. After publication the slot roles rotate, so recovery
# identifies objects by identity, never by slot name.
_EXCHANGE_JOURNAL_VERSION = 4


def _get_book_stable_identity(info):
    """(dev, ino, size, mtime, mode, nlink): the fields a rename preserves."""
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
            info.st_mode, info.st_nlink]


def _get_exchange_slot_names(index):
    """Every workspace slot a v4 row may occupy, whichever direction moved it.

    A replacement is staged at new-<index> and the exchange leaves the original
    there; a removal stages its placeholder at old-<index> (a creation stages
    its placeholder there too, before publishing it to the target) and the
    exchange leaves the original there. discard-<index> belongs to the legacy
    protocol only, so v4 cleanup must never accept that name (#1660 follow-up)."""
    return (f'old-{index}', f'new-{index}')


# --- placeholders: a target that does not exist on one side of the swap ------
# A removal (existed, no replacement) and a creation (no target, replacement)
# both need a second object for the exchange. Each gets a same-type
# placeholder: a 64-byte nonce file, or an empty mode-0700 directory.
# book_placeholder is the one definition of the bytes (Rule 15); the nonce,
# kind, identity and generation in the journal are the proof that it is ours.
_PLACEHOLDER_KINDS = ('file', 'directory')
_PLACEHOLDER_MODE = {'file': 0o600, 'directory': 0o700}
_PLACEHOLDER_NONCE = re.compile(r'[0-9a-f]{32}')


def _get_book_placeholder_kind(mode):
    """-> the placeholder kind matching an existing target's mode."""
    return 'directory' if stat.S_ISDIR(mode) else 'file'


def _get_book_placeholder_nonce():
    """-> 32 lowercase hex: the one value that proves a placeholder ours."""
    return uuid.uuid4().hex


def _get_book_placeholder_evidence(kind, nonce, *, identity=None, generation=None):
    """-> one journaled placeholder record (exactly the keys recovery reads)."""
    return {'kind': kind, 'nonce': nonce if kind == 'file' else None,
            'identity': None if identity is None else list(identity),
            'generation': generation}


def _get_book_row_placeholder(row):
    """-> a row's placeholder record, or None. A row never has both."""
    for key in ('placeholder', 'target_placeholder'):
        value = row.get(key)
        if value is not None:
            return value
    return None


def _get_staged_book_placeholders(rows):
    """-> {workspace old-<index>: evidence} for the placeholders we staged.

    A removal and a creation both stage their placeholder in the workspace
    before the journal (#1660)."""
    result = {}
    for index, row in enumerate(rows):
        evidence = _get_book_row_placeholder(row)
        if evidence is not None:
            result[f'old-{index}'] = evidence
    return result


def _valid_book_placeholder_evidence(value, *, created):
    """Whether a journaled placeholder record is exactly recoverable.

    created=True is a target_placeholder, journaled after the complete
    placeholder was staged in our workspace: its identity (and generation)
    is required for a new journal, while a journal written before the
    placeholder was staged (identity null) stays readable. A removal's
    placeholder is also staged first, so its identity is required and its
    generation is optional evidence."""
    if (not isinstance(value, dict)
            or set(value) != {'kind', 'nonce', 'identity', 'generation'}):
        return False
    kind, nonce, identity, generation = (
        value['kind'], value['nonce'], value['identity'], value['generation'])
    if kind not in _PLACEHOLDER_KINDS:
        return False
    if kind == 'file':
        if not isinstance(nonce, str) or _PLACEHOLDER_NONCE.fullmatch(nonce) is None:
            return False
    elif nonce is not None:
        return False
    if created:
        return ((identity is None or
                 isinstance(identity, list) and len(identity) == 2
                 and all(type(item) is int and item >= 0 for item in identity))
                and (generation is None or _valid_book_file_generation(generation)))
    return (isinstance(identity, list) and len(identity) == 2
            and all(type(item) is int and item >= 0 for item in identity)
            and (generation is None or _valid_book_file_generation(generation)))


def _stat_book_placeholder(path, dir_fd, name):
    if path is not None:
        return path.lstat()
    return os.stat(name, dir_fd=dir_fd, follow_symlinks=False)


def _open_book_placeholder(path, dir_fd, name, flags):
    if path is not None:
        return os.open(path, flags)
    return os.open(name, flags, dir_fd=dir_fd)


def _read_book_placeholder(evidence, *, path=None, dir_fd=None, name=None):
    """-> the lstat info when the name is provably our placeholder, else None.

    Proves the kind, exact mode, size and link count, the journaled identity
    and generation when recorded, and the exact nonce bytes for a file. A
    directory placeholder is proven by being an empty, mode-0700 directory:
    rmdir itself refuses to destroy content, so emptiness is rechecked there.
    A creation's placeholder is staged complete in the workspace before the
    journal, so its identity and generation are journaled too and must match
    along with the nonce (#1660)."""
    if not isinstance(evidence, dict) or evidence.get('kind') not in _PLACEHOLDER_KINDS:
        return None
    kind, nonce, expected = evidence['kind'], evidence.get('nonce'), evidence.get('identity')
    if kind == 'file':
        if not isinstance(nonce, str) or _PLACEHOLDER_NONCE.fullmatch(nonce) is None:
            return None
        try:
            expected_bytes = get_book_placeholder_bytes(nonce)
        except ValueError:
            return None
    elif nonce is not None:
        return None
    try:
        info = _stat_book_placeholder(path, dir_fd, name)
    except OSError:
        return None
    if stat.S_ISLNK(info.st_mode) or stat.S_IMODE(info.st_mode) != _PLACEHOLDER_MODE[kind]:
        return None
    if expected is not None:
        if (not isinstance(expected, (list, tuple)) or len(expected) != 2
                or not all(type(item) is int and item >= 0 for item in expected)
                or [info.st_dev, info.st_ino] != list(expected)):
            return None
    if evidence.get('generation') is not None:
        if not _valid_book_file_generation(evidence['generation']):
            return None
        try:
            generation = get_book_file_generation(
                str(path) if path is not None else name, dir_fd=None if path is not None else dir_fd)
        except OSError:
            return None
        if generation != evidence['generation']:
            return None
    if kind == 'directory':
        if not stat.S_ISDIR(info.st_mode):
            return None
        flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, 'O_NOFOLLOW', 0)
        try:
            descriptor = _open_book_placeholder(path, dir_fd, name, flags)
        except OSError:
            return None
        try:
            with os.scandir(descriptor) as entries:
                if next(entries, None) is not None:
                    return None
        finally:
            os.close(descriptor)
        return info
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or info.st_size != PLACEHOLDER_SIZE):
        return None
    flags = (os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
             | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0))
    try:
        descriptor = _open_book_placeholder(path, dir_fd, name, flags)
    except OSError:
        return None
    try:
        opened = os.fstat(descriptor)
        if ((opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino)
                or not stat.S_ISREG(opened.st_mode)
                or opened.st_size != PLACEHOLDER_SIZE):
            return None
        raw = os.read(descriptor, PLACEHOLDER_SIZE + 1)
    finally:
        os.close(descriptor)
    return info if raw == expected_bytes else None


def _write_book_placeholder_bytes(descriptor, data):
    """Write every placeholder byte; os.write may report a short write."""
    view = memoryview(data)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            raise OSError(errno.EIO, 'Book placeholder write made no progress')
        view = view[written:]


def _remove_book_placeholder_by_identity(directory_fd, name, identity, kind):
    """Remove the placeholder object this call created, proven by identity.

    Used only after a failed create: the object never became a complete,
    nonce-provable placeholder, so generic cleanup must not adopt it. The
    name is removed only while it still holds the exact object created here
    (callers keep the object's descriptor open across this call, so its inode
    cannot be reused by a writer); a deletion failure is suppressed so the
    original write error surfaces."""
    if identity is None:
        return
    try:
        info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except OSError:
        return
    if [info.st_dev, info.st_ino] != list(identity):
        return
    try:
        if kind == 'directory':
            os.rmdir(name, dir_fd=directory_fd)
        else:
            os.unlink(name, dir_fd=directory_fd)
    except OSError:
        pass


def _create_book_placeholder(directory_fd, name, kind, nonce, *, on_create=None):
    """Create the placeholder as ours alone -> [dev, ino].

    O_EXCL (file) / mkdir (directory) is the no-overwrite promise a creation
    needs. on_create(identity) runs before a file's bytes are written, so a
    caller can record the object as its own before it can fail. A failed
    file write never leaves a partial at `name`: this call removes the exact
    object it created by identity, then re-raises the original error (#1660).
    """
    if kind == 'directory':
        os.mkdir(name, _PLACEHOLDER_MODE[kind], dir_fd=directory_fd)
        info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        identity = [info.st_dev, info.st_ino]
        if on_create is not None:
            on_create(identity)
    else:
        descriptor = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                             | getattr(os, 'O_NOFOLLOW', 0),
                             _PLACEHOLDER_MODE[kind], dir_fd=directory_fd)
        identity = None
        try:
            info = os.fstat(descriptor)
            identity = [info.st_dev, info.st_ino]
            if on_create is not None:
                on_create(identity)
            _write_book_placeholder_bytes(descriptor, get_book_placeholder_bytes(nonce))
            os.fsync(descriptor)
            info = os.fstat(descriptor)
        except BaseException:
            try:
                # Remove while our descriptor is still open: it keeps the
                # inode allocated, so a writer who recreates the name cannot
                # be given our inode number and match the identity check.
                _remove_book_placeholder_by_identity(directory_fd, name, identity, kind)
            finally:
                os.close(descriptor)
            raise
        os.close(descriptor)
        identity = [info.st_dev, info.st_ino]
    os.fsync(directory_fd)
    return identity


def _delete_book_placeholder(evidence, *, path=None, dir_fd=None, name=None):
    """Delete only a proven placeholder; -> whether one was deleted.

    The name is proven again immediately before the removal. POSIX has no
    conditional unlink, so a writer could still substitute a 64-byte copy of
    our nonce in the last microsecond; nothing with real content can be
    destroyed by this path (#1660)."""
    if _read_book_placeholder(evidence, path=path, dir_fd=dir_fd, name=name) is None:
        return False
    if evidence['kind'] == 'directory':
        if path is not None:
            os.rmdir(path)
        else:
            os.rmdir(name, dir_fd=dir_fd)
    else:
        if path is not None:
            os.unlink(path)
        else:
            os.unlink(name, dir_fd=dir_fd)
    if dir_fd is not None:
        os.fsync(dir_fd)
    elif path is not None:
        sync_adapter_directory(str(path.parent))
    return True


def _expect_book_placeholder(row, key):
    """An _exchange predicate proving a name holds the row's placeholder."""
    evidence = row.get(key)

    def matches(dir_fd, name):
        return _read_book_placeholder(evidence, dir_fd=dir_fd, name=name) is not None
    return matches


def _create_book_placeholder_at(root, target, staging, evidence, *, anchor_identity,
                                workspace_identity, target_parent_identity):
    """Publish a pre-staged placeholder to a target name through its parent.

    The target name is never written into (#1660). The complete placeholder
    was created and fsynced in our private workspace before the journal, so
    this is one anchored no-overwrite rename: a writer who created the target
    first makes it fail before anything moved, and a crash leaves either no
    target or a complete, nonce-provable placeholder.
    """
    with _anchored_mutation(
            root, target, staging, anchor_identity=anchor_identity,
            source_parent_identity=target_parent_identity,
            destination_parent_identity=workspace_identity) as pair:
        pair.require_named_parents()
        pair.require_expected_parents()
        if _read_book_placeholder(evidence, dir_fd=pair.destination_fd,
                                  name=pair.destination_name) is None:
            raise ValueError(
                'A book placeholder changed before publication; '
                'recovery evidence was preserved')
    _move(staging, target, exclusive=True, anchor=root, anchor_identity=anchor_identity,
          source_parent_identity=workspace_identity,
          destination_parent_identity=target_parent_identity,
          expected_source_identity=evidence.get('identity'),
          expected_source_generation=(evidence.get('generation')
                                      if evidence.get('identity') is not None else None))


def _delete_book_placeholder_at(root, target, slot, evidence, *, anchor_identity,
                                target_parent_identity):
    """Delete a target's placeholder through its proven parent, or refuse."""
    with _anchored_mutation(
            root, target, slot, anchor_identity=anchor_identity,
            source_parent_identity=target_parent_identity) as pair:
        pair.require_named_parents()
        pair.require_expected_parents()
        if not _delete_book_placeholder(evidence, dir_fd=pair.source_fd,
                                        name=pair.source_name):
            raise ValueError(
                'A book target is not the placeholder this switch wrote; '
                'recovery evidence was preserved')
        pair.sync_parents()


def _matches_book_original(row, info, *, name=None, dir_fd=None):
    """Whether `info` is the journal's original object (its stable six fields)."""
    expected = row.get('old_file_identity')
    if (not isinstance(expected, list) or len(expected) != 6
            or stat.S_ISLNK(info.st_mode)
            or not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode))
            or _get_book_stable_identity(info) != expected):
        return False
    if row.get('old_file_generation') is None:
        return True
    try:
        return get_book_file_generation(name, dir_fd=dir_fd) == row['old_file_generation']
    except OSError:
        return False


def _matches_book_replacement(row, info):
    """Whether `info` is the journal's staged replacement object."""
    expected = row.get('new_file_identity')
    return (isinstance(expected, list) and len(expected) == 2
            and stat.S_ISREG(info.st_mode) and info.st_nlink == 1
            and [info.st_dev, info.st_ino] == expected)


def _expect_book_original(row):
    """An _exchange predicate built only from the row's journal evidence."""
    def matches(dir_fd, name):
        try:
            info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        except OSError:
            return False
        return _matches_book_original(row, info, name=name, dir_fd=dir_fd)
    return matches


def _expect_book_replacement(row):
    """An _exchange predicate built only from the row's journal evidence."""
    def matches(dir_fd, name):
        try:
            info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        except OSError:
            return False
        if not _matches_book_replacement(row, info):
            return False
        if row.get('new_file_generation') is None:
            return True
        try:
            return get_book_file_generation(name, dir_fd=dir_fd) == row['new_file_generation']
        except OSError:
            return False
    return matches


def _expect_observed_book_object(version):
    """An _exchange predicate for a just-observed stable identity.

    Used only to undo the exchange an edit was detected through: the slot's
    journaled original was edited in place, so its journal identity no longer
    matches and the observation is the evidence that the pair is unchanged.
    """
    expected = (version[0], version[1], version[2], version[3], version[5], version[6])
    def matches(dir_fd, name):
        try:
            info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        except OSError:
            return False
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
                info.st_mode, info.st_nlink) == expected
    return matches


def _get_book_name_kind(row, path):
    """-> 'original' | 'replacement' | 'placeholder' | 'foreign' | 'absent'."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return 'absent'
    except OSError as error:
        raise ValueError(
            'Book artifact could not be read during recovery; '
            'recovery evidence was preserved') from error
    if _matches_book_original(row, info, name=path):
        return 'original'
    if _matches_book_replacement(row, info):
        return 'replacement'
    if _read_book_placeholder(_get_book_row_placeholder(row), path=path) is not None:
        return 'placeholder'
    return 'foreign'


def _get_book_workspace_slots(workspace, index, row):
    """-> (original slot, replacement slot, placeholder slot, foreign slot).

    Identity decides which slot holds which object; the file names are only
    where that object currently lives (rotated after a v4 publication)."""
    original = replacement = placeholder = foreign = None
    placeholder_evidence = _get_book_row_placeholder(row)
    for name in _get_exchange_slot_names(index):
        path = workspace / name
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        except OSError as error:
            raise ValueError(
                'Book transaction workspace could not be read; '
                'recovery evidence was preserved') from error
        if _matches_book_original(row, info, name=path):
            if original is not None:
                raise ValueError(
                    'Book original appears in multiple workspace slots; '
                    'recovery evidence was preserved')
            original = name
        elif _matches_book_replacement(row, info):
            if replacement is not None:
                raise ValueError(
                    'Book replacement appears in multiple workspace slots; '
                    'recovery evidence was preserved')
            replacement = name
        elif (placeholder_evidence is not None
              and _read_book_placeholder(placeholder_evidence, path=path) is not None):
            if placeholder is not None:
                raise ValueError(
                    'Book placeholder appears in multiple workspace slots; '
                    'recovery evidence was preserved')
            placeholder = name
        elif foreign is None:
            foreign = name
    return original, replacement, placeholder, foreign


def _undo_book_exchange(root, root_identity, row, target, slot, *,
                        target_parent_identity, workspace_identity,
                        target_kind='replacement', slot_kind='original',
                        slot_expectation=None):
    """Reverse our own exchange with complementary expectations.

    This is the one rollback for v4 (#1660): it is never a rename over a
    possibly-foreign name. target_kind / slot_kind say which object each name
    must hold before the swap ('original', 'replacement' or 'placeholder'):
    a replacement row rolls back replacement<->original, a removal
    placeholder<->original, and a creation replacement<->placeholder. A
    writer's object at the target is never accepted here; classification
    refuses it before this runs. slot_expectation overrides the journal's
    original predicate for the in-line undo of an exchange whose original was
    edited in place."""
    predicates = {
        'replacement': _expect_book_replacement(row),
        'placeholder': _expect_book_placeholder(row, 'placeholder'),
        'target_placeholder': _expect_book_placeholder(row, 'target_placeholder'),
    }
    expect_source = (predicates[target_kind] if target_kind in predicates
                     else _expect_book_original(row))
    expect_destination = (slot_expectation if slot_expectation is not None
                          else predicates[slot_kind] if slot_kind in predicates
                          else _expect_book_original(row))
    return _exchange(
        target, slot, anchor=root, anchor_identity=root_identity,
        source_parent_identity=target_parent_identity,
        destination_parent_identity=workspace_identity,
        expect_source=expect_source, expect_destination=expect_destination)



def _capture_cleanup_tree(path, cancel_check=None):
    """Capture exact descendant identities through a no-follow root handle."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    root_fd = os.open(path, flags)
    rows, count = {}, [0]
    def version(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
                info.st_ctime_ns, info.st_mode, info.st_nlink)
    def scan(directory_fd, prefix):
        _check_stream_cancellation(cancel_check)
        if len(prefix) > 128:
            raise ValueError('Book cleanup directory depth exceeds its limit')
        before = version(os.fstat(directory_fd))
        children = []
        with os.scandir(directory_fd) as entries:
            for entry in entries:
                _check_stream_cancellation(cancel_check)
                count[0] += 1
                if count[0] > MAX_LEGACY_CLEANUP_ENTRIES:
                    raise ValueError('Book cleanup entry count exceeds its limit')
                info = entry.stat(follow_symlinks=False)
                current = version(info)
                if (not stat.S_ISDIR(info.st_mode)
                        and not (stat.S_ISREG(info.st_mode) and info.st_nlink == 1)):
                    raise ValueError('Book cleanup tree contains an unsafe artifact')
                relative = (*prefix, entry.name)
                rows['/'.join(relative)] = current
                children.append((entry.name, relative, current))
        for name, relative, current in children:
            if stat.S_ISDIR(current[5]):
                child_fd = os.open(name, flags, dir_fd=directory_fd)
                try:
                    if version(os.fstat(child_fd)) != current:
                        raise ValueError('Book cleanup tree changed during validation')
                    scan(child_fd, relative)
                finally:
                    os.close(child_fd)
            current_info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if version(current_info) != current:
                raise ValueError('Book cleanup tree changed during validation')
        if version(os.fstat(directory_fd)) != before:
            raise ValueError('Book cleanup tree changed during validation')
    try:
        scan(root_fd, ())
    finally:
        os.close(root_fd)
    return rows


def _capture_cleanup_tree_path(path, depth=0, prefix=(), rows=None, cancel_check=None):
    """Capture a Windows cleanup inventory for later native-handle revalidation."""
    _check_stream_cancellation(cancel_check)
    if depth > 128:
        raise ValueError('Book cleanup directory depth exceeds its limit')
    rows = {} if rows is None else rows
    before_info = Path(path).lstat()
    before = _book_info_version(before_info)
    if (not stat.S_ISDIR(before[5]) or stat.S_ISLNK(before[5])
            or getattr(before_info, 'st_file_attributes', 0)
            & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError('Book cleanup tree contains an unsafe artifact')
    children = []
    with os.scandir(path) as entries:
        for entry in entries:
            _check_stream_cancellation(cancel_check)
            if len(rows) + len(children) >= MAX_LEGACY_CLEANUP_ENTRIES:
                raise ValueError('Book cleanup entry count exceeds its limit')
            children.append((entry.name, Path(path) / entry.name))
    children.sort()
    for name, child in children:
        _check_stream_cancellation(cancel_check)
        if len(rows) >= MAX_LEGACY_CLEANUP_ENTRIES:
            raise ValueError('Book cleanup entry count exceeds its limit')
        child_info = child.lstat()
        version = _book_info_version(child_info)
        if (getattr(child_info, 'st_file_attributes', 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or not stat.S_ISDIR(version[5])
                and not (stat.S_ISREG(version[5]) and version[6] == 1)):
            raise ValueError('Book cleanup tree contains an unsafe artifact')
        relative = (*prefix, name)
        rows['/'.join(relative)] = version
        if stat.S_ISDIR(version[5]):
            _capture_cleanup_tree_path(
                child, depth + 1, relative, rows, cancel_check=cancel_check)
        if _book_target_version(child) != version:
            raise ValueError('Book cleanup tree changed during validation')
    if _book_target_version(path) != before:
        raise ValueError('Book cleanup tree changed during validation')
    return rows


def _cleanup_tree_inventory(path, cancel_check=None):
    return (_capture_cleanup_tree_path(path, cancel_check=cancel_check) if os.name == 'nt'
            else _capture_cleanup_tree(path, cancel_check=cancel_check))


def _get_book_backup_slot(row, index, exchange):
    """-> the workspace name holding a row's original in this phase.

    A v4 removal's original sits at old-<index> after its exchange (the
    replacement protocol's sits at new-<index>); v3 always uses old-<index>."""
    if exchange and row['new_sha256'] is not None:
        return f'new-{index}'
    return f'old-{index}'


def _get_book_cleanup_slots(row, index, phase, exchange):
    """-> {workspace name: kind} a row may own in one cleanup phase.

    v4 rotates the slots: after a publication the original sits at new-<index>
    for a replacement, at old-<index> for a removal, and a creation's
    placeholder is left at new-<index>. discard-<index> is the legacy
    protocol's name only (#1660 follow-up)."""
    result = {}
    if not exchange:
        if phase == 'committed' and row['existed']:
            result[f'old-{index}'] = 'original'
        if phase in ('publishing', 'recovered') and row['new_sha256'] is not None:
            result[f'new-{index}'] = 'replacement'
        if phase == 'recovered' and row['new_sha256'] is not None:
            result[f'discard-{index}'] = 'replacement'
        return result
    if phase == 'committed':
        if row['existed'] and row['new_sha256'] is None:
            result[f'old-{index}'] = 'original'
        elif row['existed']:
            result[f'new-{index}'] = 'original'
        elif row['new_sha256'] is not None:
            result[f'new-{index}'] = 'placeholder'
    elif row['new_sha256'] is not None:
        result[f'new-{index}'] = 'replacement'
    return result


@_refuse_book_io('Book transaction workspace could not be read; cleanup was refused')
def _validate_stream_workspace_for_cleanup(workspace, data, cancel_check=None):
    """Refuse cleanup if the workspace contains anything not proven owned."""
    if not _is_book_workspace_present(workspace):
        return {}
    before = _book_target_version(workspace)
    if not stat.S_ISDIR(before[5]):
        raise ValueError('Book transaction workspace changed; cleanup was refused')

    rows, phase, limits = data['entries'], data['phase'], data['stream_limits']
    exchange = data.get('version') == _EXCHANGE_JOURNAL_VERSION
    allowed = {}
    for index, row in enumerate(rows):
        for name, kind in _get_book_cleanup_slots(row, index, phase, exchange).items():
            allowed[name] = (kind, row)
    seen = set()
    with os.scandir(workspace) as entries:
        for entry in entries:
            _check_stream_cancellation(cancel_check)
            if entry.name not in allowed or entry.name in seen:
                raise ValueError('Book transaction workspace contains unowned data; cleanup was refused')
            seen.add(entry.name)
    if not exchange:
        for index in range(len(rows)):
            if f'new-{index}' in seen and f'discard-{index}' in seen:
                raise ValueError('Book transaction replacement has multiple owners; cleanup was refused')
    original_budget = _BookScanBudget(limits['bytes'], limits['entries'], cancel_check)
    replacement_budget = _BookScanBudget(limits['bytes'], limits['entries'], cancel_check)
    validated = {}
    for name in sorted(seen):
        kind, row = allowed[name]
        version = _book_target_version(workspace / name)
        if kind == 'original':
            _validate_stream_original(row, workspace / name, original_budget)
        elif kind == 'placeholder':
            if _read_book_placeholder(
                    row.get('target_placeholder' if row['existed'] is False else 'placeholder'),
                    path=workspace / name) is None:
                raise ValueError(
                    'Book transaction placeholder changed; cleanup was refused')
        else:
            _validate_stream_replacement(row, workspace / name, replacement_budget)
        if _book_target_version(workspace / name) != version:
            raise ValueError('Book transaction workspace changed; cleanup was refused')
        validated[name] = {
            'version': version,
            'tree': (_cleanup_tree_inventory(workspace / name, cancel_check=cancel_check)
                     if stat.S_ISDIR(version[5]) else None),
        }
    if _book_target_version(workspace) != before:
        raise ValueError('Book transaction workspace changed; cleanup was refused')
    return validated

def _cleanup_unpublished_stream_workspace(workspace, workspace_identity, staged_identities,
                                          *, parent_fd=None, staged_versions=None,
                                          require_stage_versions=False):
    """Remove only checked staging files after a pre-journal error.

    A completed stage can be checked against its full post-write version as
    well as its identity. This catches many reused-inode replacements; it is
    not durable ownership proof after a crash or on a coarse-clock filesystem.
    """
    if (require_stage_versions and (staged_versions is None
            or not set(staged_identities).issubset(staged_versions))):
        raise ValueError('Book staging version unavailable; cleanup was refused')
    anchored = (os.name != 'nt' and os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd
                and os.unlink in os.supports_dir_fd and os.rmdir in os.supports_dir_fd
                and os.scandir in os.supports_fd and hasattr(os, 'O_DIRECTORY') and hasattr(os, 'O_NOFOLLOW'))
    with contextlib.ExitStack() as stack:
        directory_fd = None
        if anchored:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            owned_parent_fd = (os.dup(parent_fd) if parent_fd is not None
                               else os.open(workspace.parent, flags))
            stack.callback(os.close, owned_parent_fd)
            try:
                directory_fd = os.open(workspace.name, flags, dir_fd=owned_parent_fd)
            except FileNotFoundError as error:
                raise ValueError('Book staging workspace changed; cleanup was refused') from error
            stack.callback(os.close, directory_fd)
            info = os.fstat(directory_fd)
        else:
            if not os.path.lexists(workspace):
                raise ValueError('Book staging workspace changed; cleanup was refused')
            info = workspace.lstat()
        if (not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != workspace_identity):
            raise ValueError('Book staging workspace changed; cleanup was refused')
        names = []
        with os.scandir(directory_fd if anchored else workspace) as entries:
            for entry in entries:
                expected = staged_identities.get(entry.name)
                current = entry.stat(follow_symlinks=False)
                if os.name == 'nt':
                    from windows_export_staging_directory import windows_named_file_identity
                    current_identity = windows_named_file_identity(workspace / entry.name)
                    # ``DirEntry.stat().st_nlink`` is documented as zero on
                    # Windows.  The native helper has already
                    # required BY_HANDLE_FILE_INFORMATION.nNumberOfLinks == 1.
                    single_link = True
                else:
                    current_identity = (current.st_dev, current.st_ino)
                    single_link = current.st_nlink == 1
                has_version = staged_versions is not None and entry.name in staged_versions
                current_version = ((_book_target_version(workspace / entry.name)
                                    if os.name == 'nt' else _book_info_version(current))
                                   if has_version else None)
                if (expected is None or not stat.S_ISREG(current.st_mode) or not single_link
                        or current_identity != expected
                        or (has_version and current_version != staged_versions[entry.name])):
                    raise ValueError(
                        'Book staging workspace contains unowned data; cleanup was refused '
                        f'(name={entry.name!r}, expected={expected!r}, '
                        f'current={current_identity!r}, mode={current.st_mode!r}, '
                        f'links={current.st_nlink!r}, '
                        f'version_changed={has_version and current_version != staged_versions[entry.name]!r})')
                names.append(entry.name)
        for name in names:
            current = (os.stat(name, dir_fd=directory_fd, follow_symlinks=False) if anchored
                       else (workspace / name).lstat())
            if os.name == 'nt':
                current_identity = windows_named_file_identity(workspace / name)
                single_link = True
            else:
                current_identity = (current.st_dev, current.st_ino)
                single_link = current.st_nlink == 1
            if (not stat.S_ISREG(current.st_mode) or not single_link
                    or current_identity != staged_identities[name]
                    or (staged_versions is not None and name in staged_versions
                        and _book_info_version(current) != staged_versions[name])):
                raise ValueError(
                    'Book staging workspace changed; cleanup was refused '
                    f'(name={name!r}, expected={staged_identities[name]!r}, '
                    f'current={current_identity!r}, mode={current.st_mode!r}, '
                    f'links={current.st_nlink!r})')
            _unlink_owned_staging_file(workspace, name, directory_fd)
        with os.scandir(directory_fd if anchored else workspace) as entries:
            if next(entries, None) is not None:
                raise ValueError('Book staging workspace contains unowned data; cleanup was refused')
        current = (os.stat(workspace.name, dir_fd=owned_parent_fd, follow_symlinks=False) if anchored
                   else workspace.lstat())
        if (not stat.S_ISDIR(current.st_mode) or
                (current.st_dev, current.st_ino) != workspace_identity):
            raise ValueError('Book staging workspace changed; cleanup was refused')
        try:
            if anchored:
                os.fsync(directory_fd)
                os.rmdir(workspace.name, dir_fd=owned_parent_fd)
                os.fsync(owned_parent_fd)
            else:
                os.rmdir(workspace)
                sync_adapter_directory(str(workspace.parent))
        except OSError as error:
            try:
                with os.scandir(directory_fd if anchored else workspace) as entries:
                    populated = next(entries, None) is not None
            except FileNotFoundError:
                populated = False
            if populated or error.errno in (errno.ENOTEMPTY, errno.EEXIST):
                raise ValueError('Book staging workspace contains unowned data; cleanup was refused') from error
            raise


def _unlink_owned_staging_file(workspace, name, directory_fd):
    if directory_fd is not None:
        os.unlink(name, dir_fd=directory_fd)
    else:
        os.unlink(workspace / name)


def _delete_unpublished_book_placeholders(workspace, workspace_identity, evidence_by_name,
                                          *, parent_fd=None):
    """Delete only proven placeholders before the pre-publication cleanup.

    A crash or failure before the first exchange leaves the removals' staged
    placeholders in the workspace; the pre-journal cleanup removes only staged
    regular files, so they are proven and deleted here first. A name that is
    present but not provably ours is a refusal, never a delete (#1660)."""
    if not evidence_by_name:
        return
    anchored = (os.name != 'nt' and os.open in os.supports_dir_fd
                and os.stat in os.supports_dir_fd and os.unlink in os.supports_dir_fd
                and os.rmdir in os.supports_dir_fd
                and hasattr(os, 'O_DIRECTORY') and hasattr(os, 'O_NOFOLLOW'))
    with contextlib.ExitStack() as stack:
        directory_fd = None
        if anchored:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            owned_parent_fd = (os.dup(parent_fd) if parent_fd is not None
                               else os.open(workspace.parent, flags))
            stack.callback(os.close, owned_parent_fd)
            try:
                directory_fd = os.open(workspace.name, flags, dir_fd=owned_parent_fd)
            except FileNotFoundError:
                return
            stack.callback(os.close, directory_fd)
            info = os.fstat(directory_fd)
        else:
            if not os.path.lexists(workspace):
                return
            info = workspace.lstat()
        if (not stat.S_ISDIR(info.st_mode)
                or (info.st_dev, info.st_ino) != workspace_identity):
            raise ValueError('Book staging workspace changed; cleanup was refused')
        for name, evidence in evidence_by_name.items():
            try:
                if directory_fd is not None:
                    os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                else:
                    (workspace / name).lstat()
            except FileNotFoundError:
                continue
            deleted = _delete_book_placeholder(
                evidence, dir_fd=directory_fd,
                name=name if directory_fd is not None else None,
                path=None if directory_fd is not None else workspace / name)
            if not deleted:
                raise ValueError(
                    'Book staging workspace placeholder changed; cleanup was refused')


def _validate_byte_cleanup_targets(rows, targets, phase, cancel_check=None, index=None):
    """Recheck the byte cleanup targets: all rows, or only row `index` (#1660)."""
    if index is not None:
        _require_cleanup_row_index(index, rows)
        rows, targets = rows[index:index + 1], targets[index:index + 1]
    for row, target in zip(rows, targets, strict=True):
        _check_stream_cancellation(cancel_check)
        expected = row['new_sha256'] if phase == 'committed' else row['old_sha256']
        should_exist = expected is not None
        if os.path.lexists(target) != should_exist:
            raise ValueError('Book transaction target changed; cleanup was refused')
        if should_exist:
            if phase == 'committed' and 'new_file_identity' in row:
                _validate_byte_replacement(row, target, cancel_check=cancel_check)
            elif phase == 'recovered' and 'old_file_identity' in row:
                _validate_byte_original(row, target, cancel_check=cancel_check)
            elif _get_digest(target, cancel_check=cancel_check) != expected:
                raise ValueError('Book transaction target changed; cleanup was refused')


@_refuse_book_io('Book transaction workspace could not be read; cleanup was refused')
def _validate_byte_workspace_for_cleanup(workspace, data, cancel_check=None):
    """Return exact regular-file identities a cleanup may remove."""
    phase, rows = data['phase'], data['entries']
    if phase not in ('committed', 'recovered'):
        raise ValueError('Book transaction is not ready for cleanup')
    exchange = data.get('version') == _EXCHANGE_JOURNAL_VERSION
    allowed = {}
    for index, row in enumerate(rows):
        for name, kind in _get_book_cleanup_slots(row, index, phase, exchange).items():
            allowed[name] = (kind, row)
    if not _is_book_workspace_present(workspace):
        return {}
    info = workspace.lstat()
    if not stat.S_ISDIR(info.st_mode) or workspace.is_symlink():
        raise ValueError('Book transaction workspace changed; cleanup was refused')
    seen = {}
    with os.scandir(workspace) as entries:
        for entry in entries:
            _check_stream_cancellation(cancel_check)
            if entry.name not in allowed or entry.name in seen:
                raise ValueError('Book transaction workspace contains unowned data; cleanup was refused')
            version = _book_target_version(workspace / entry.name)
            kind, row = allowed[entry.name]
            path = workspace / entry.name
            if kind == 'placeholder':
                if _read_book_placeholder(
                        row.get('target_placeholder' if row['existed'] is False else 'placeholder'),
                        path=path) is None:
                    raise ValueError(
                        'Book transaction placeholder changed; cleanup was refused')
            else:
                if kind == 'original':
                    expected_digest, expected_identity, generation_key = (
                        row['old_sha256'], row.get('old_file_identity'), 'old_file_generation')
                else:
                    expected_digest, expected_identity, generation_key = (
                        row['new_sha256'], row.get('new_file_identity'), 'new_file_generation')
                if expected_identity is not None:
                    observed_identity = ([version[0], version[1]] if len(expected_identity) == 2
                                         else [version[index] for index in (0, 1, 2, 3, 5, 6)])
                    if observed_identity != expected_identity:
                        raise ValueError('Book transaction workspace ownership changed; cleanup was refused')
                if (stat.S_ISREG(version[5]) and version[6] != 1
                        or not stat.S_ISREG(version[5]) and not stat.S_ISDIR(version[5])):
                    raise ValueError('Book transaction workspace contains an unsafe artifact')
                if _get_digest(path, cancel_check=cancel_check) != expected_digest:
                    raise ValueError('Book transaction workspace changed; cleanup was refused')
                if not _is_book_file_generation_current(row, generation_key, path):
                    raise ValueError('Book transaction workspace ownership changed; cleanup was refused')
            if _book_target_version(path) != version:
                raise ValueError('Book transaction workspace changed; cleanup was refused')
            seen[entry.name] = {
                'version': version,
                'tree': _cleanup_tree_inventory(
                    path, cancel_check=cancel_check)
                        if stat.S_ISDIR(version[5]) else None,
            }
    if not exchange:
        for index in range(len(rows)):
            if f'new-{index}' in seen and f'discard-{index}' in seen:
                raise ValueError('Book transaction replacement has multiple owners; cleanup was refused')
    return seen


def _remove_owned_tree_at(parent_fd, name, expected, inventory, depth=0, prefix=()):
    """Remove exactly the previously validated tree through pinned handles."""
    if depth > 128:
        raise ValueError('Legacy book cleanup directory depth exceeds its limit')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory_fd = os.open(name, flags, dir_fd=parent_fd)
    try:
        opened = os.fstat(directory_fd)
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if ((opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)
                or expected is not None and (opened.st_dev, opened.st_ino) != expected):
            raise ValueError('Book transaction directory ownership changed; cleanup was refused')
        expected_children = {
            path.split('/')[-1]: version
            for path, version in inventory.items()
            if tuple(path.split('/')[:-1]) == prefix
        }
        observed = {}
        with os.scandir(directory_fd) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                observed[entry.name] = (info.st_dev, info.st_ino, info.st_size,
                                       info.st_mtime_ns, info.st_ctime_ns,
                                       info.st_mode, info.st_nlink)
        if observed != expected_children:
            raise ValueError('Book transaction directory changed; cleanup was refused')
        for child, child_version in sorted(expected_children.items()):
            info = os.stat(child, dir_fd=directory_fd, follow_symlinks=False)
            current_version = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
                               info.st_ctime_ns, info.st_mode, info.st_nlink)
            if current_version != child_version:
                raise ValueError('Book transaction directory changed; cleanup was refused')
            if stat.S_ISDIR(info.st_mode):
                _remove_owned_tree_at(directory_fd, child, child_version[:2], inventory,
                                      depth + 1, (*prefix, child))
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                os.unlink(child, dir_fd=directory_fd)
            else:
                raise ValueError('Book transaction directory contains an unsafe artifact')
            os.fsync(directory_fd)
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
            raise ValueError('Book transaction directory changed; cleanup was refused')
        os.rmdir(name, dir_fd=parent_fd)
        os.fsync(parent_fd)
    finally:
        os.close(directory_fd)


def _require_book_journal_version(root, expected):
    if _book_target_version(root / JOURNAL) != expected:
        raise ValueError('Book transaction journal changed; cleanup was refused')


def _remove_windows_owned_tree(path, expected, inventory, api, depth=0, prefix=()):
    """Delete only an exact Windows tree while native handles deny replacement."""
    from windows_export_staging_directory import _Handle, _identity
    if depth > 128:
        raise ValueError('Book cleanup directory depth exceeds its limit')
    current = _book_target_version(path)
    if current != expected:
        raise ValueError('Book transaction workspace changed; cleanup was refused')
    handle = _Handle(api, path, delete=True)
    try:
        info = handle.information()
        # The delete handle denies new writers. Recheck the complete admitted
        # version only after that exclusion is active, not merely its identity.
        pinned_version = _book_target_version(path)
        if (pinned_version != expected
                or _identity(info) != (expected[0], expected[1])
                or info.attributes & 0x400):
            raise ValueError('Book transaction workspace ownership changed; cleanup was refused')
        if stat.S_ISDIR(expected[5]):
            if not info.attributes & 0x10:
                raise ValueError('Book transaction workspace type changed; cleanup was refused')
            expected_children = {
                name.split('/')[-1]: version for name, version in inventory.items()
                if tuple(name.split('/')[:-1]) == prefix
            }
            with os.scandir(path) as entries:
                observed = {entry.name: _book_target_version(Path(path) / entry.name)
                            for entry in entries}
            if observed != expected_children:
                raise ValueError('Book transaction directory changed; cleanup was refused')
            for name, version in sorted(expected_children.items()):
                _remove_windows_owned_tree(Path(path) / name, version, inventory, api,
                                           depth + 1, (*prefix, name))
        elif (not stat.S_ISREG(expected[5]) or expected[6] != 1
              or info.attributes & 0x10 or info.links != 1):
            raise ValueError('Book transaction workspace contains an unsafe artifact')
        handle.delete()
    finally:
        handle.close()


def _cleanup_validated_windows_workspace(root, workspace, versions,
                                         validate_targets, journal_version):
    from windows_export_staging_directory import WindowsStageDirectory
    identity = _book_target_version(workspace)[:2]
    with WindowsStageDirectory(workspace, identity) as guard:
        validate_targets()
        _require_book_journal_version(root, journal_version)
        with os.scandir(workspace) as entries:
            observed = {entry.name for entry in entries}
        if observed != set(versions):
            raise ValueError('Book transaction workspace contains unowned data; cleanup was refused')
        for name in sorted(versions):
            validate_targets(_get_workspace_entry_index(name))   # the row this entry belongs to
            _require_book_journal_version(root, journal_version)
            evidence = versions[name]
            _remove_windows_owned_tree(workspace / name, evidence['version'],
                                       evidence['tree'], guard.api)
            guard.check()
        validate_targets()
        _require_book_journal_version(root, journal_version)
        with os.scandir(workspace) as entries:
            if next(entries, None) is not None:
                raise ValueError('Book transaction workspace contains unowned data; cleanup was refused')
        guard.remove_empty_directory()


def _cleanup_validated_byte_workspace(root, workspace, data, targets, journal_version,
                                      cancel_check=None):
    """Delete only exact checked legacy files through pinned directories."""
    if os.name == 'nt':
        _validate_byte_cleanup_targets(
            data['entries'], targets, data['phase'], cancel_check=cancel_check)
        _require_book_journal_version(root, journal_version)
        versions = _validate_byte_workspace_for_cleanup(
            workspace, data, cancel_check=cancel_check)
        _cleanup_validated_windows_workspace(root, workspace, versions,
            lambda index=None: _validate_byte_cleanup_targets(
                data['entries'], targets, data['phase'], cancel_check=cancel_check, index=index),
            journal_version)
        return
    if (os.open not in os.supports_dir_fd
            or os.stat not in os.supports_dir_fd or os.unlink not in os.supports_dir_fd
            or os.rmdir not in os.supports_dir_fd or os.scandir not in os.supports_fd
            or not hasattr(os, 'O_DIRECTORY') or not hasattr(os, 'O_NOFOLLOW')):
        raise OSError(errno.ENOTSUP, 'Safe legacy book cleanup is unavailable')
    _validate_byte_cleanup_targets(
        data['entries'], targets, data['phase'], cancel_check=cancel_check)
    _require_book_journal_version(root, journal_version)
    versions = _validate_byte_workspace_for_cleanup(
        workspace, data, cancel_check=cancel_check)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    root_fd = os.open(root, flags)
    try:
        current_root = root.lstat()
        opened_root = os.fstat(root_fd)
        if (opened_root.st_dev, opened_root.st_ino) != (current_root.st_dev, current_root.st_ino):
            raise ValueError('Book root changed; cleanup was refused')
        if _is_book_workspace_present(workspace):
            workspace_fd = os.open(workspace.name, flags, dir_fd=root_fd)
            try:
                opened_workspace = os.fstat(workspace_fd)
                current_workspace = os.stat(workspace.name, dir_fd=root_fd, follow_symlinks=False)
                if ((opened_workspace.st_dev, opened_workspace.st_ino) !=
                        (current_workspace.st_dev, current_workspace.st_ino)):
                    raise ValueError('Book transaction workspace changed; cleanup was refused')
                for name in sorted(versions):
                    _require_book_journal_version(root, journal_version)
                    _validate_byte_cleanup_targets(
                        data['entries'], targets, data['phase'], cancel_check=cancel_check,
                        index=_get_workspace_entry_index(name))
                    current = os.stat(name, dir_fd=workspace_fd, follow_symlinks=False)
                    evidence = versions[name]
                    version = evidence['version']
                    if ((current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns,
                            current.st_ctime_ns, current.st_mode, current.st_nlink) != version):
                        raise ValueError('Book transaction workspace changed; cleanup was refused')
                    if stat.S_ISDIR(current.st_mode):
                        _remove_owned_tree_at(workspace_fd, name,
                                              (current.st_dev, current.st_ino),
                                              evidence['tree'])
                    else:
                        os.unlink(name, dir_fd=workspace_fd)
                    os.fsync(workspace_fd)
                _validate_byte_cleanup_targets(
                    data['entries'], targets, data['phase'], cancel_check=cancel_check)
                _require_book_journal_version(root, journal_version)
                current_workspace = os.stat(workspace.name, dir_fd=root_fd,
                                            follow_symlinks=False)
                if ((current_workspace.st_dev, current_workspace.st_ino) !=
                        (opened_workspace.st_dev, opened_workspace.st_ino)):
                    raise ValueError('Book transaction workspace changed; cleanup was refused')
                try:
                    os.rmdir(workspace.name, dir_fd=root_fd)
                except OSError as error:
                    if error.errno in (errno.ENOTEMPTY, errno.EEXIST):
                        raise ValueError('Book transaction workspace contains unowned data; cleanup was refused') from error
                    raise
                os.fsync(root_fd)
            finally:
                os.close(workspace_fd)
    finally:
        os.close(root_fd)


def _cleanup_validated_stream_workspace(root, workspace, data, journal_version,
                                        cancel_check=None):
    """Remove only the exact validated stream workspace through pinned fds."""
    if os.name == 'nt':
        _verify_stream_cleanup_targets(root, data, cancel_check=cancel_check)
        _require_book_journal_version(root, journal_version)
        versions = _validate_stream_workspace_for_cleanup(
            workspace, data, cancel_check=cancel_check)
        _cleanup_validated_windows_workspace(root, workspace, versions,
            lambda index=None: _verify_stream_cleanup_targets(
                root, data, cancel_check=cancel_check, index=index), journal_version)
        return
    if (os.open not in os.supports_dir_fd
            or os.stat not in os.supports_dir_fd or os.unlink not in os.supports_dir_fd
            or os.rmdir not in os.supports_dir_fd or os.scandir not in os.supports_fd
            or not hasattr(os, 'O_DIRECTORY') or not hasattr(os, 'O_NOFOLLOW')):
        raise OSError(errno.ENOTSUP, 'Safe stream book cleanup is unavailable')
    _verify_stream_cleanup_targets(root, data, cancel_check=cancel_check)
    _require_book_journal_version(root, journal_version)
    versions = _validate_stream_workspace_for_cleanup(
        workspace, data, cancel_check=cancel_check)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    root_fd = os.open(root, flags)
    try:
        current_root = root.lstat()
        opened_root = os.fstat(root_fd)
        if (opened_root.st_dev, opened_root.st_ino) != (current_root.st_dev, current_root.st_ino):
            raise ValueError('Book root changed; cleanup was refused')
        workspace_fd = os.open(workspace.name, flags, dir_fd=root_fd)
        try:
            opened = os.fstat(workspace_fd)
            named = os.stat(workspace.name, dir_fd=root_fd, follow_symlinks=False)
            if (opened.st_dev, opened.st_ino) != (named.st_dev, named.st_ino):
                raise ValueError('Book transaction workspace changed; cleanup was refused')
            for name in sorted(versions):
                _require_book_journal_version(root, journal_version)
                _verify_stream_cleanup_targets(root, data, cancel_check=cancel_check,
                                               index=_get_workspace_entry_index(name))
                current = os.stat(name, dir_fd=workspace_fd, follow_symlinks=False)
                evidence = versions[name]
                version = evidence['version']
                if ((current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns,
                        current.st_ctime_ns, current.st_mode, current.st_nlink) != version):
                    raise ValueError('Book transaction workspace changed; cleanup was refused')
                if stat.S_ISDIR(current.st_mode):
                    _remove_owned_tree_at(workspace_fd, name,
                                          (current.st_dev, current.st_ino),
                                          evidence['tree'])
                elif stat.S_ISREG(current.st_mode) and current.st_nlink == 1:
                    os.unlink(name, dir_fd=workspace_fd)
                else:
                    raise ValueError('Book transaction workspace changed; cleanup was refused')
                os.fsync(workspace_fd)
            _verify_stream_cleanup_targets(root, data, cancel_check=cancel_check)
            _require_book_journal_version(root, journal_version)
            current = os.stat(workspace.name, dir_fd=root_fd, follow_symlinks=False)
            if (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
                raise ValueError('Book transaction workspace changed; cleanup was refused')
            try:
                os.rmdir(workspace.name, dir_fd=root_fd)
            except OSError as error:
                if error.errno in (errno.ENOTEMPTY, errno.EEXIST):
                    raise ValueError('Book transaction workspace contains unowned data; cleanup was refused') from error
                raise
            os.fsync(root_fd)
        finally:
            os.close(workspace_fd)
    finally:
        os.close(root_fd)


def _unlink_owned_book_journal(root, expected, *, root_fd=None):
    path = root / JOURNAL
    if os.name != 'nt' and (os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd
            and os.unlink in os.supports_dir_fd and hasattr(os, 'O_DIRECTORY')
            and hasattr(os, 'O_NOFOLLOW')):
        descriptor = (os.dup(root_fd) if root_fd is not None else
                      os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW))
        try:
            info = os.stat(JOURNAL, dir_fd=descriptor, follow_symlinks=False)
            observed = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
                        info.st_ctime_ns, info.st_mode, info.st_nlink)
            if observed != expected or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError('Book transaction journal changed; cleanup was refused')
            os.unlink(JOURNAL, dir_fd=descriptor)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    else:
        if _book_target_version(path) != expected:
            raise ValueError('Book transaction journal changed; cleanup was refused')
        path.unlink()
        sync_adapter_directory(str(root))


def _retire_unpublished_journal(root, data, journal_version, root_fd, targets=None):
    """Durably mark a journal whose publication never moved a target as
    recovered, before its workspace is removed (#1660 d).

    "Recovered" asserts every original is in place.  No target moved, but
    another writer may still have changed one, so that is checked first.  On
    a change a stream journal raises and stays "publishing" as evidence; a
    byte journal (v3, or a v4 journal whose filesystem has no verified
    exchange) keeps its previous cleanup (below).
    Otherwise a crash after the workspace is gone but before the journal is
    unlinked leaves a recovered journal, which recovery retires after
    rechecking the targets.  A "publishing" journal with a persisted
    workspace identity and no workspace is (correctly) refused forever,
    because it cannot prove no target moved.  -> the new journal version.

    Only a "publishing" journal is rewritten.  A byte transaction that only
    removes absent paths moves nothing yet can already be "committed"; that
    journal keeps its phase and the previous version check, as before.
    """
    if data['phase'] != 'publishing':
        _require_book_journal_version(root, journal_version)
        return journal_version
    if data.get('stream_limits') is not None:
        _verify_stream_cleanup_targets(root, data)   # phase is still "publishing"
    else:
        try:
            _validate_byte_cleanup_targets(data['entries'], targets, 'recovered')
        except (ValueError, OSError) as error:
            # A target no longer matches the journal (changed, missing,
            # created, or unreadable mid-check); nothing of ours moved.  A
            # byte cleanup has always retired its journal here and let that
            # change stand, so keep doing exactly that rather than leave a
            # publishing journal recovery would refuse.  Only this rare
            # concurrent-change case keeps the old crash window.
            logger.warning('Book switch %s was retired without recording recovered: %s',
                           data.get('workspace'), error)
            _require_book_journal_version(root, journal_version)
            return journal_version
    data['phase'] = 'recovered'
    return _save_journal(root, data, expected_version=journal_version, root_fd=root_fd)


def _finish_transaction(root, workspace, *, journal_version, stream_data=None,
                        byte_data=None, targets=None, cancel_check=None):
    _require_book_journal_version(root, journal_version)
    rollback = (byte_data.get('export_rollback') if byte_data is not None
                and byte_data['phase'] == 'recovered' else None)
    if rollback is not None and 'ledger' in rollback:
        if _is_book_workspace_present(workspace):
            raise ValueError('Unexpected workspace during export receipt renewal')
        if _is_recovered_export_ledger_installed(root, byte_data, targets, cancel_check):
            _sync_recovered_export_ledger(root, rollback)
            _unlink_owned_book_journal(root, journal_version)
            return
    if (byte_data or stream_data or {}).get('phase') == 'committed':
        # A verified admission clears its intent before dispatch. Make the
        # name change durable (also on resumed cleanup) before losing backups.
        sync_adapter_directory(str(root))
    if byte_data is not None and targets is not None:
        _validate_byte_cleanup_targets(
            byte_data['entries'], targets, byte_data['phase'], cancel_check=cancel_check)
    if _is_book_workspace_present(workspace):
        if stream_data is not None:
            _cleanup_validated_stream_workspace(root, workspace, stream_data,
                                                journal_version, cancel_check=cancel_check)
        elif byte_data is not None and targets is not None:
            _cleanup_validated_byte_workspace(root, workspace, byte_data, targets,
                                              journal_version, cancel_check=cancel_check)
        else:
            raise ValueError('Book transaction cleanup requires ownership evidence')
        sync_adapter_directory(str(root))
    elif stream_data is not None:
        # A crash may leave only the journal. Validate the targets again
        # before retiring that final recovery evidence.
        _verify_stream_cleanup_targets(root, stream_data, cancel_check=cancel_check)
    if rollback is not None:
        journal_version = _renew_recovered_export_receipts(root, byte_data, targets,
                                                           journal_version)
    _unlink_owned_book_journal(root, journal_version)


def _is_recovered_export_ledger_installed(root, data, targets, cancel_check):
    from project_scope_exports import PUBLICATIONS_FILE
    plan = data['export_rollback']['ledger']
    ledger = root / PUBLICATIONS_FILE
    if list(_book_target_version(ledger)[:2]) != plan['new_file_identity']:
        return False
    _validate_byte_replacement(plan, ledger, cancel_check=cancel_check)
    originals = [(row, target) for row, target in zip(data['entries'], targets, strict=True)
                 if row['path'] != PUBLICATIONS_FILE]
    rows, paths = zip(*originals)
    _validate_byte_cleanup_targets(rows, paths, 'recovered', cancel_check=cancel_check)
    return True


def _sync_recovered_export_ledger(root, rollback):
    from project_scope_exports import sync_parent_directory
    _require_restored_export_versions(root, rollback['versions'])
    sync_parent_directory(root)


def _require_restored_export_versions(root, versions):
    # Book cleanup has revalidated the restored files' digests and ownership.
    # Keep that proof tied to the exact versions being recorded here.
    if any(list(_book_target_version(root / name)[:5]) != version
           for name, version in versions.items()):
        raise ValueError('Restored exports changed during receipt renewal')


def _renew_recovered_export_receipts(root, data, targets, journal_version):
    from project_scope_exports import get_restored_export_versions, refresh_publication_versions
    rollback = data['export_rollback']
    receipts = rollback['receipts']
    if 'versions' not in rollback:
        versions = get_restored_export_versions(root, receipts)
        if all(version == receipts[name]['file_version'] for name, version in versions.items()):
            return journal_version
        rollback['versions'] = versions
        journal_version = _save_journal(root, data, expected_version=journal_version)

    def authorize_replace(staged, raw):
        nonlocal journal_version
        rollback['ledger'] = {
            'new_file_identity': list(_book_target_version(staged)[:2]),
            'new_sha256': hashlib.sha256(raw).hexdigest(),
        }
        # Keep both accepted states durable before replacing the restored
        # ledger. Recovery can then distinguish its original from our install.
        journal_version = _save_journal(root, data, expected_version=journal_version)
        _validate_byte_cleanup_targets(data['entries'], targets, 'recovered')
        _validate_byte_replacement(rollback['ledger'], staged)
        _require_restored_export_versions(root, rollback['versions'])

    refresh_publication_versions(root, rollback['versions'], prior_receipts=receipts,
                                 before_replace=authorize_replace)
    if not _is_recovered_export_ledger_installed(root, data, targets, None):
        raise ValueError('Renewed export ledger changed before recovery completed')
    _sync_recovered_export_ledger(root, rollback)
    return journal_version


def _validate_committed_byte_backups(workspace, rows, targets, cancel_check=None):
    """Preserve changed legacy backups or targets before committed cleanup.

    A missing backup is permitted for recovery after an interrupted cleanup.
    This detects changes but cannot exclude writers after the check.
    """
    allowed = set()
    for row, target in zip(rows, targets, strict=True):
        _check_stream_cancellation(cancel_check)
        if not isinstance(row, dict):
            raise ValueError('Invalid active-book entry')
        new_digest = row.get('new_sha256')
        if new_digest is None:
            if os.path.lexists(target):
                raise ValueError('Committed book removal changed; recovery evidence was preserved')
        elif not os.path.lexists(target):
            raise ValueError('Committed book replacement changed; recovery evidence was preserved')
        elif 'new_file_identity' in row:
            _validate_byte_replacement(row, target, cancel_check=cancel_check)
        elif _get_digest(target, cancel_check=cancel_check) != new_digest:
            raise ValueError('Committed book replacement changed; recovery evidence was preserved')
    for index, row in enumerate(rows):
        _check_stream_cancellation(cancel_check)
        if not isinstance(row, dict):
            raise ValueError('Invalid active-book entry')
        if row.get('existed') is True:
            allowed.add(f'old-{index}')
    if _is_book_workspace_present(workspace):
        if not stat.S_ISDIR(workspace.lstat().st_mode):
            raise ValueError('Committed book workspace changed; recovery evidence was preserved')
        with os.scandir(workspace) as entries:
            for entry in entries:
                _check_stream_cancellation(cancel_check)
                if entry.name not in allowed:
                    raise ValueError('Committed book workspace contains unowned data; cleanup was refused')
    for index, row in enumerate(rows):
        backup = workspace / f'old-{index}'
        if row.get('existed') is True and os.path.lexists(backup):
            if 'old_file_identity' in row:
                _validate_byte_original(row, backup, cancel_check=cancel_check)
            elif _get_digest(backup, cancel_check=cancel_check) != row.get('old_sha256'):
                raise ValueError('Committed book backup changed; recovery evidence was preserved')


def _validate_recovery_journal_shape(root, journal, data):
    """-> (workspace, persisted workspace identity, rows, names, limits, parent
    identities) for a parsed journal, or ValueError (#1660).

    Pure: it reads no target or workspace. Recovery and auto-quarantine both
    call it, so the two can never disagree about what a valid journal is."""
    if (not isinstance(data, dict) or type(data.get('version')) is not int
            or data['version'] not in (1, 2, 3, 4)
            or data.get('phase') not in ('publishing', 'recovered', 'committed')):
        raise ValueError('Invalid active-book transaction')
    if data['version'] == 4 and os.name == 'nt':
        # v4 journals never exist on Windows; mis-recovering one with rename
        # semantics could destroy the object a rotated slot holds (#1660).
        raise ValueError('Invalid active-book transaction: exchange journals are POSIX-only')
    name = data.get('workspace')
    if (not isinstance(name, str) or not name.startswith('.book-switch-') or Path(name).name != name
            or _is_retained_evidence_name(name)):
        # A journal must never point recovery at retained evidence (#1660).
        raise ValueError('Invalid active-book workspace')
    workspace = _get_path(root, name)
    persisted_workspace_identity = data.get('workspace_identity')
    if (persisted_workspace_identity is not None
            and (not isinstance(persisted_workspace_identity, list)
                 or len(persisted_workspace_identity) != 2
                 or any(type(value) is not int or value < 0
                        for value in persisted_workspace_identity))):
        raise ValueError('Invalid active-book workspace identity')
    rows = data.get('entries')
    if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError('Invalid active-book entries')
    limits = data.get('stream_limits')
    if data['version'] == 1 and ('stream_limits' in data or
            any(isinstance(row, dict) and ('new_file_identity' in row or 'old_file_identity' in row)
                for row in rows)):
        raise ValueError('Invalid legacy active-book transaction')
    if data['version'] == 1:
        expected_keys = {'path', 'existed', 'old_sha256', 'new_sha256'}
        for row in rows:
            if (not isinstance(row, dict) or set(row) != expected_keys
                    or type(row.get('existed')) is not bool
                    or (row['existed'] and not _valid_book_digest(row.get('old_sha256')))
                    or (not row['existed'] and row.get('old_sha256') is not None)
                    or (row.get('new_sha256') is not None
                        and not _valid_book_digest(row['new_sha256']))):
                raise ValueError('Invalid legacy active-book entry')
    from book_recovery_archive import MAX_FILES, _relative_name, _validate_names
    if len(rows) > MAX_FILES:
        raise ValueError('Active-book transaction exceeds its entry limit')
    names = [_relative_name(row.get('path')) for row in rows]
    _validate_names(names)
    if any(name.split('/')[0].casefold().startswith('.book-switch-') or
           name.split('/')[0].casefold() in _BOOK_METADATA_NAMES
           for name in names):
        raise ValueError('Invalid active-book transaction targets')
    parent_identities = data.get('target_parent_identities')
    _validate_parent_identity_scheme(data)
    if data['version'] == 1:
        # Well-formed, target names included: only migrate-legacy may act.
        raise BookJournalMigrationRequired(
            'Legacy active-book transaction requires explicit recovery inspection')
    if data['version'] == 3:
        if 'stream_limits' in data:
            raise ValueError('Invalid active-book byte transaction')
        for row in rows:
            existed, old, new = row.get('existed'), row.get('old_sha256'), row.get('new_sha256')
            expected_keys = {'path', 'existed', 'old_sha256', 'new_sha256'}
            if type(existed) is not bool:
                raise ValueError('Invalid active-book byte entry')
            if existed:
                expected_keys.add('old_file_identity')
                identity = row.get('old_file_identity')
                if (not _valid_book_digest(old) or not isinstance(identity, list) or len(identity) != 6
                        or any(type(value) is not int for value in identity)
                        or any(identity[index] < 0 for index in (0, 1, 2, 4, 5))):
                    raise ValueError('Invalid active-book byte original identity')
            elif old is not None:
                raise ValueError('Invalid active-book byte original identity')
            if new is not None:
                expected_keys.add('new_file_identity')
                identity = row.get('new_file_identity')
                if (not _valid_book_digest(new) or not isinstance(identity, list) or len(identity) != 2
                        or any(type(value) is not int or value < 0 for value in identity)):
                    raise ValueError('Invalid active-book byte replacement identity')
            expected_keys |= _get_book_file_generation_keys(row, existed, new)
            if set(row) != expected_keys:
                raise ValueError('Invalid active-book byte entry')
    if data['version'] == 2:
        if (not isinstance(limits, dict) or set(limits) != {'bytes', 'entries'}
                or type(limits['bytes']) is not int or not 1 <= limits['bytes'] < 2**63
                or type(limits['entries']) is not int or not 1 <= limits['entries'] <= MAX_FILES
                or len(rows) > limits['entries'] or any(not isinstance(row, dict) for row in rows)):
            raise ValueError('Invalid active-book stream scan limits')
        for row in rows:
            existed, old, new = row.get('existed'), row.get('old_sha256'), row.get('new_sha256')
            expected_keys = {'path', 'existed', 'old_sha256', 'new_sha256'}
            if type(existed) is not bool:
                raise ValueError('Invalid active-book stream entry')
            if existed:
                expected_keys.add('old_file_identity')
                identity = row.get('old_file_identity')
                if (not _valid_book_digest(old) or not isinstance(identity, list) or len(identity) != 6
                        or any(type(value) is not int for value in identity)
                        or any(identity[index] < 0 for index in (0, 1, 2, 4, 5))):
                    raise ValueError('Invalid active-book original identity')
            elif old is not None:
                raise ValueError('Invalid active-book original identity')
            if new is not None:
                expected_keys.add('new_file_identity')
                identity = row.get('new_file_identity')
                if (not _valid_book_digest(new) or not isinstance(identity, list) or len(identity) != 2
                        or any(type(value) is not int or value < 0 for value in identity)):
                    raise ValueError('Invalid active-book replacement identity')
            expected_keys |= _get_book_file_generation_keys(row, existed, new)
            if set(row) != expected_keys:
                raise ValueError('Invalid active-book stream entry')
    if data['version'] == 4:
        # A v4 row is a v3 byte/stream row plus exactly one placeholder record
        # for a removal (staged in the workspace, identity journaled) or a
        # creation (at the target, journaled before the create, so its identity
        # is deliberately absent). A no-op row (nothing existed, nothing
        # written) carries only the base keys (#1660 step 4).
        if 'stream_limits' in data:
            if (not isinstance(limits, dict) or set(limits) != {'bytes', 'entries'}
                    or type(limits['bytes']) is not int or not 1 <= limits['bytes'] < 2**63
                    or type(limits['entries']) is not int or not 1 <= limits['entries'] <= MAX_FILES
                    or len(rows) > limits['entries']):
                raise ValueError('Invalid active-book stream scan limits')
        for row in rows:
            existed, old, new = row.get('existed'), row.get('old_sha256'), row.get('new_sha256')
            expected_keys = {'path', 'existed', 'old_sha256', 'new_sha256'}
            if type(existed) is not bool:
                raise ValueError('Invalid active-book exchange entry')
            if existed:
                expected_keys.add('old_file_identity')
                identity = row.get('old_file_identity')
                if (not _valid_book_digest(old) or not isinstance(identity, list) or len(identity) != 6
                        or any(type(value) is not int for value in identity)
                        or any(identity[index] < 0 for index in (0, 1, 2, 4, 5))):
                    raise ValueError('Invalid active-book exchange original identity')
            elif old is not None:
                raise ValueError('Invalid active-book exchange original identity')
            if new is not None:
                expected_keys.add('new_file_identity')
                identity = row.get('new_file_identity')
                if (not _valid_book_digest(new) or not isinstance(identity, list) or len(identity) != 2
                        or any(type(value) is not int or value < 0 for value in identity)):
                    raise ValueError('Invalid active-book exchange replacement identity')
            expected_keys |= _get_book_file_generation_keys(row, existed, new)
            if existed and new is None:
                expected_keys.add('placeholder')
                if not _valid_book_placeholder_evidence(row.get('placeholder'), created=False):
                    raise ValueError('Invalid active-book removal placeholder')
            elif not existed and new is not None:
                expected_keys.add('target_placeholder')
                if not _valid_book_placeholder_evidence(
                        row.get('target_placeholder'), created=True):
                    raise ValueError('Invalid active-book creation placeholder')
            if set(row) != expected_keys:
                raise ValueError('Invalid active-book exchange entry')
    if 'export_rollback' in data:
        _validate_export_rollback_evidence(data, rows)
    return workspace, persisted_workspace_identity, rows, names, limits, parent_identities


def _validate_export_rollback_evidence(data, rows):
    from project_scope_exports import (PUBLICATIONS_FILE, SAVED_BOOK_FILE_REMOVALS,
                                       _is_valid_receipt)
    rollback = data['export_rollback']
    by_name = {row['path']: row for row in rows}
    ledger = by_name.get(PUBLICATIONS_FILE)
    if (data['version'] not in (3, 4) or 'stream_limits' in data
            or not isinstance(rollback, dict)
            or not {'receipts'} <= set(rollback) <= {'receipts', 'versions', 'ledger'}
            or ledger is None or not ledger['existed'] or ledger['new_sha256'] is None
            or not stat.S_ISREG(ledger['old_file_identity'][4])):
        raise ValueError('Invalid export rollback evidence')
    receipts = rollback['receipts']
    if (not isinstance(receipts, dict) or not receipts
            or not receipts.keys() <= set(SAVED_BOOK_FILE_REMOVALS)):
        raise ValueError('Invalid export rollback receipts')
    for name, receipt in receipts.items():
        row = by_name.get(name)
        if (row is None or not row['existed'] or row['new_sha256'] is not None
                or not stat.S_ISREG(row['old_file_identity'][4])
                or not _is_valid_receipt(receipt)
                or receipt['sha256'] != row['old_sha256']
                or receipt['file_version'][:4] != row['old_file_identity'][:4]):
            raise ValueError('Invalid export rollback receipt')
    if 'versions' in rollback:
        versions = rollback['versions']
        if (data['phase'] != 'recovered' or not isinstance(versions, dict)
                or versions.keys() != receipts.keys()
                or any(not _is_valid_receipt({**receipts[name], 'file_version': version})
                       or version[:4] != receipts[name]['file_version'][:4]
                       for name, version in versions.items())
                or all(version == receipts[name]['file_version']
                       for name, version in versions.items())):
            raise ValueError('Invalid restored export versions')
    if 'ledger' in rollback:
        install = rollback['ledger']
        if ('versions' not in rollback or not isinstance(install, dict)
                or set(install) != {'new_sha256', 'new_file_identity'}
                or not _valid_book_digest(install['new_sha256'])
                or install['new_sha256'] == ledger['old_sha256']
                or not isinstance(install['new_file_identity'], list)
                or len(install['new_file_identity']) != 2
                or any(type(item) is not int or item < 0 for item in install['new_file_identity'])
                or install['new_file_identity'] == ledger['old_file_identity'][:2]):
            raise ValueError('Invalid renewed export ledger evidence')


def _get_recovery_targets(root, journal, workspace, rows, limits):
    """-> each row's target path, refusing unsafe, duplicate or nested ones.

    Resolves paths, so recovery calls it only after the parent chains are
    rechecked: a swapped parent must be reported as one."""
    targets = [_get_path(root, row['path']) for row in rows]
    if (len(set(targets)) != len(targets)
            or any(target == journal or target.is_relative_to(workspace) for target in targets)
            or limits is None and any(a != b and a.is_relative_to(b) for a in targets for b in targets)):
        raise ValueError('Invalid active-book targets')
    return targets


def recover_book_state_locked(data_dir, *, cancel_check=None,
                              expected_root=None, expected_root_identity=None):
    """Restore an interrupted switch; caller holds the book-operation lock.

    A switch recovery refuses while every target is consistent is quarantined
    instead of left stuck (#1660); see _quarantine_book_transaction."""
    root, root_identity = _direct_book_root(data_dir)
    if (expected_root is None) != (expected_root_identity is None):
        raise ValueError('Book recovery root expectation is incomplete')
    if expected_root is not None:
        expected_root = Path(expected_root)
        if (not isinstance(expected_root_identity, (list, tuple))
                or len(expected_root_identity) != 2
                or any(type(value) is not int or value < 0
                       for value in expected_root_identity)):
            raise ValueError('Invalid book recovery root identity')
        if root != expected_root or root_identity != tuple(expected_root_identity):
            raise ValueError('Book root changed during admission; alias scope no longer matches')
    journal = root / JOURNAL
    if not has_book_transaction(root):
        _complete_interrupted_quarantines(root, root_identity)
        return False
    if _resolve_book_commit_intent(root, root_identity, cancel_check):
        return True
    if _quarantine_book_transaction(root, root_identity, cancel_check=cancel_check):
        return True
    try:
        return _recover_book_journal(root, root_identity, journal, cancel_check)
    except BookJournalPublicationUncertain:
        raise
    except ValueError as refusal:
        if not _quarantine_book_transaction(
                root, root_identity, refusal=refusal, cancel_check=cancel_check):
            raise
        return True


def _get_exchange_recovery_budget(limits, cancel_check):
    return (_BookScanBudget(limits['bytes'], limits['entries'], cancel_check)
            if limits is not None else None)


def _validate_exchange_target(row, target, *, limits, budget, cancel_check,
                              expected):
    """Validate a target holds the row's original (rollback) or new object."""
    if expected == 'original':
        if limits is not None:
            _validate_stream_original(row, target, budget)
        else:
            _validate_byte_original(row, target, cancel_check=cancel_check)
    else:
        if limits is not None:
            _validate_stream_replacement(row, target, budget)
        else:
            _validate_byte_replacement(row, target, cancel_check=cancel_check)


def _validate_book_final_target(row, target, *, limits, budget, cancel_check):
    """Prove a target holds what the journal's committed phase promises.

    A removal is final when the target is absent; a replacement or creation is
    final when the target proves the staged replacement (#1660)."""
    if row.get('new_sha256') is None:
        if os.path.lexists(target):
            raise ValueError(
                'Committed book removal changed; recovery evidence was preserved')
        return
    _validate_exchange_target(row, target, limits=limits, budget=budget,
                              cancel_check=cancel_check, expected='replacement')


def _require_book_slot_original(row, slot, *, limits, cancel_check):
    """Prove a slot still holds the row's original before restoring it.

    Identity alone cannot prove it: an in-place edit in our workspace keeps
    the inode. Restoring a changed original would put a writer's edit (or a
    torn copy) back at the target, so a slot that no longer proves the journal
    refuses untouched, as v2/v3's pre-restore validation does (#1660)."""
    try:
        _validate_exchange_target(
            row, slot, limits=limits,
            budget=_get_exchange_recovery_budget(limits, cancel_check),
            cancel_check=cancel_check, expected='original')
    except ValueError as error:
        raise ValueError('A book file changed during the switch; '
                         'recovery evidence was preserved') from error


def _undo_book_exchange_restoring(root, root_identity, row, target, slot, *,
                                  target_parent_identity, workspace_identity,
                                  target_kind, slot_kind='original'):
    """_undo_book_exchange, naming the operator's way out if exchange is lost."""
    try:
        return _undo_book_exchange(
            root, root_identity, row, target, slot,
            target_parent_identity=target_parent_identity,
            workspace_identity=workspace_identity, target_kind=target_kind,
            slot_kind=slot_kind)
    except OSError as error:
        from source_upload_publication import _EXCHANGE_UNSUPPORTED
        if error.errno not in _EXCHANGE_UNSUPPORTED:
            raise
        raise OSError(error.errno, (
            'Book recovery needs name exchange, which this filesystem no '
            'longer supports; the v4 journal and every file were preserved. '
            'Run book_state_recovery.py inspect, then quarantine '
            '--accept-current-files to keep the current files.')) from error


def _recover_book_exchange_journal(root, root_identity, journal, data, journal_version,
                                   workspace, persisted_workspace_identity, rows, names,
                                   limits, parent_identities, targets, cancel_check):
    """Restore or finish a v4 journal: replacements, removals and creations.

    Every uncommitted row is T<->W/<slot>: the forward exchange is backup and
    publication at once, so one complementary exchange restores the original.
    A removal's target is a same-type placeholder after the swap (deleted only
    by its nonce), and a creation's placeholder is at its target before the
    swap. Recovery chooses its action from identities and nonces, never from
    slot names, and deletes only an object proven to be ours. It never probes
    exchange support; if the exchange is unavailable it refuses with the
    journal and both objects intact (design 4.4's alternative to the degraded
    rename path, which reintroduces the #1816 window)."""
    _MISSING_WORKSPACE = object()
    workspace_identity = _MISSING_WORKSPACE
    try:
        info = workspace.lstat()
    except FileNotFoundError:
        info = None
    except OSError as error:
        raise ValueError(
            'Book transaction workspace changed; recovery evidence was preserved'
        ) from error
    if info is not None:
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(
                'Book transaction workspace changed; recovery evidence was preserved')
        workspace_identity = [info.st_dev, info.st_ino]
        if (persisted_workspace_identity is not None
                and workspace_identity != persisted_workspace_identity):
            raise ValueError(
                'Book transaction workspace changed; recovery evidence was preserved')
    else:
        # A terminal phase may legitimately have no workspace: #1862 removes
        # it before the journal is unlinked. A publishing journal with no
        # workspace cannot prove nothing moved and stays refused.
        if data['phase'] not in ('recovered', 'committed'):
            raise ValueError(
                'Book transaction workspace changed; recovery evidence was preserved')
        # Verify every target against the phase before retiring the journal,
        # as v2/v3 do: a target deleted or changed after the workspace went
        # must keep the journal as evidence, not be retired silently.
        _finish_transaction(
            root, workspace, journal_version=journal_version,
            stream_data=data if limits is not None else None,
            byte_data=data if limits is None else None,
            targets=targets if limits is None else None,
            cancel_check=cancel_check)
        return True

    if data['phase'] == 'committed':
        budget = _get_exchange_recovery_budget(limits, cancel_check)
        for row, target in zip(rows, targets):
            _check_stream_cancellation(cancel_check)
            _validate_book_final_target(row, target, limits=limits, budget=budget,
                                        cancel_check=cancel_check)
        if parent_identities is not None:
            _require_transaction_parent_identities(
                root, names, parent_identities, cancel_check=cancel_check)
        _finish_transaction(
            root, workspace, journal_version=journal_version,
            stream_data=data if limits is not None else None,
            byte_data=data if limits is None else None,
            targets=targets if limits is None else None,
            cancel_check=cancel_check)
        return True

    # Classify every row before mutating anything. Identity alone cannot
    # prove a target: an in-place edit keeps the inode. A target counts as
    # ours only after its digest (and generation) are proven too, or -- for a
    # placeholder -- after its exact nonce is read back.
    plans = []
    proof_budget = _get_exchange_recovery_budget(limits, cancel_check)
    for index, (row, target) in enumerate(zip(rows, targets)):
        _check_stream_cancellation(cancel_check)
        original, replacement, placeholder, foreign = _get_book_workspace_slots(
            workspace, index, row)
        owners = [owner for owner in (original, replacement, placeholder)
                  if owner is not None]
        # A creation keeps its staged replacement and its staged placeholder in
        # two different slots until the placeholder is published; that pair is
        # expected. Any other multiple ownership is inconsistent evidence.
        creation_pair = (not row['existed'] and row['new_sha256'] is not None
                         and original is None and replacement is not None
                         and placeholder is not None
                         and len(set(owners)) == 2)
        if len(owners) > 1 and not creation_pair:
            raise ValueError(
                'Book transaction has two workspace owners for one target; '
                'recovery evidence was preserved')
        kind = _get_book_name_kind(row, target)
        if kind in ('original', 'replacement'):
            try:
                _validate_exchange_target(row, target, limits=limits, budget=proof_budget,
                                          cancel_check=cancel_check, expected=kind)
            except ValueError:
                kind = 'foreign'
        plans.append({'index': index, 'row': row, 'target': target, 'kind': kind,
                      'original': original, 'replacement': replacement,
                      'placeholder': placeholder, 'foreign': foreign})
    if any(plan['kind'] == 'foreign' for plan in plans):
        # A writer's object at a target -- an edit in place or a new file --
        # is the live book and the operator's decision, as on v2/v3 (#1660):
        # nothing is swapped over it, retired or auto-quarantined.
        raise ValueError(
            'A book file changed during the switch; recovery evidence was preserved')
    # R9: only a row whose target positively proves the replacement *and* whose
    # staged slot is already gone is finished by writing 'committed'. A
    # removal's final state is an absent target, which cannot prove that *our*
    # delete produced it (a writer may have removed the file), so a removal row
    # always rolls back here and is finished only from a durable 'committed'
    # phase (#1660).
    needs_commit = bool(plans) and all(
        plan['kind'] == 'replacement' and plan['original'] is None
        and plan['replacement'] is None and plan['placeholder'] is None
        for plan in plans)
    if needs_commit:
        # Only a wholly published transaction may be finished here; mixing a
        # published row with unpublished ones would give a mixed book.
        if data['phase'] != 'publishing':
            raise ValueError(
                'Book transaction cannot be completed consistently; '
                'recovery evidence was preserved')
        # Prove every target holds the replacement before the journal claims a
        # commit: a failed proof must leave 'publishing', not an unverified
        # 'committed'.
        budget = _get_exchange_recovery_budget(limits, cancel_check)
        for plan in plans:
            _check_stream_cancellation(cancel_check)
            _validate_book_final_target(
                plan['row'], plan['target'], limits=limits, budget=budget,
                cancel_check=cancel_check)
        if parent_identities is not None:
            _require_transaction_parent_identities(
                root, names, parent_identities, cancel_check=cancel_check)
        data['phase'] = 'committed'
        journal_version = _save_journal(root, data, expected_version=journal_version)
        _finish_transaction(
            root, workspace, journal_version=journal_version,
            stream_data=data if limits is not None else None,
            byte_data=data if limits is None else None,
            targets=targets if limits is None else None,
            cancel_check=cancel_check)
        return True

    # A target that proves the replacement with no slot left cannot be rolled
    # back; beside any row that is not in the same final state the switch
    # cannot be finished consistently, so refuse rather than give a mixed book
    # (#1660, as on v2/v3).
    if any(plan['kind'] == 'replacement' and plan['original'] is None
           and plan['replacement'] is None and plan['placeholder'] is None
           for plan in plans):
        raise ValueError(
            'Book transaction cannot be completed consistently; '
            'recovery evidence was preserved')

    # Roll back every row that can be restored. A writer's object at a target
    # is never renamed over, adopted, or deleted, and a placeholder is only
    # deleted when its own nonce proves it.
    for plan in plans:
        _check_stream_cancellation(cancel_check)
        row, target = plan['row'], plan['target']
        target_parent = (parent_identities[plan['index']]
                         if parent_identities is not None else None)
        if plan['kind'] in ('original', 'absent'):
            # Nothing of ours is at the target. A placeholder still in our
            # workspace (D1, C4) is proven ours and deleted so the workspace
            # can retire; anything unproven stays and refuses cleanup.
            if plan['placeholder'] is not None:
                if not _delete_book_placeholder(
                        _get_book_row_placeholder(row),
                        path=workspace / plan['placeholder']):
                    raise ValueError(
                        'Book transaction placeholder changed; '
                        'recovery evidence was preserved')
            if plan['kind'] == 'absent' and plan['original'] is not None:
                # R8 and D3: the target is gone but the original is proven in
                # our slot. A no-overwrite move to a proven-absent name
                # restores it without exchanging, and a writer who recreated
                # the target first makes it fail with EEXIST, leaving the
                # original untouched (#1660).
                _require_book_slot_original(
                    row, workspace / plan['original'], limits=limits,
                    cancel_check=cancel_check)
                _move(workspace / plan['original'], target, exclusive=True, anchor=root,
                      anchor_identity=root_identity,
                      source_parent_identity=workspace_identity,
                      destination_parent_identity=target_parent,
                      expected_source_identity=row.get('old_file_identity'),
                      expected_source_generation=row.get('old_file_generation'))
            continue
        if plan['kind'] == 'placeholder':
            # A creation whose placeholder is still at the target, before its
            # exchange (C1): the target returns to absent and the staged
            # replacement is cleanup's to delete.
            if row['new_sha256'] is not None:
                if not _delete_book_placeholder(row['target_placeholder'], path=target):
                    raise ValueError(
                        'Book placeholder changed; recovery evidence was preserved')
                continue
            # A removal (D2): re-prove the placeholder and the original, then
            # one complementary exchange puts the original back and our
            # placeholder in the slot. With no provable original slot only our
            # nonce can be removed here, and the unresolved check refuses.
            if plan['original'] is None:
                if not _delete_book_placeholder(row['placeholder'], path=target):
                    raise ValueError(
                        'Book placeholder changed; recovery evidence was preserved')
                continue
            if _read_book_placeholder(row['placeholder'], path=target) is None:
                raise ValueError('A book file changed during the switch; '
                                 'recovery evidence was preserved')
            _require_book_slot_original(
                row, workspace / plan['original'], limits=limits,
                cancel_check=cancel_check)
            _undo_book_exchange_restoring(
                root, root_identity, row, target, workspace / plan['original'],
                target_parent_identity=target_parent,
                workspace_identity=workspace_identity,
                target_kind='placeholder')
            if not _delete_book_placeholder(
                    row['placeholder'], path=workspace / plan['original']):
                raise ValueError(
                    'Book transaction placeholder changed; '
                    'recovery evidence was preserved')
            continue
        if plan['original'] is None:
            # A creation whose exchange happened (C2): T=N, slot=P. Prove the
            # target, undo our own swap, then delete the placeholder that is
            # now at the target; the staged replacement stays for cleanup.
            if plan['placeholder'] is None:
                continue   # unprovable; the unresolved/mixed check decides
            try:
                _validate_exchange_target(
                    row, target, limits=limits,
                    budget=_get_exchange_recovery_budget(limits, cancel_check),
                    cancel_check=cancel_check, expected='replacement')
            except ValueError as error:
                raise ValueError('A book file changed during the switch; '
                                 'recovery evidence was preserved') from error
            _undo_book_exchange_restoring(
                root, root_identity, row, target, workspace / plan['placeholder'],
                target_parent_identity=target_parent,
                workspace_identity=workspace_identity,
                target_kind='replacement', slot_kind='target_placeholder')
            if not _delete_book_placeholder(row['target_placeholder'], path=target):
                raise ValueError(
                    'Book placeholder changed; recovery evidence was preserved')
            continue
        # A published replacement row (R3): prove the target again right
        # before its own undo: an edit in place since classification keeps the
        # inode, so the exchange's identity predicate alone would swap it out.
        try:
            _validate_exchange_target(
                row, target, limits=limits,
                budget=_get_exchange_recovery_budget(limits, cancel_check),
                cancel_check=cancel_check, expected='replacement')
        except ValueError as error:
            raise ValueError('A book file changed during the switch; '
                             'recovery evidence was preserved') from error
        _require_book_slot_original(
            row, workspace / plan['original'], limits=limits,
            cancel_check=cancel_check)
        _undo_book_exchange_restoring(
            root, root_identity, row, target, workspace / plan['original'],
            target_parent_identity=target_parent,
            workspace_identity=workspace_identity,
            target_kind='replacement')
    # Retire only when every target proves its rollback state: the original
    # for an existing target, absence for one this switch was creating. A
    # target still holding our replacement (a mixed book), one that is missing
    # with no original to restore, or a writer's object we could not swap back
    # out keeps the journal and the workspace as evidence (#1660). A writer's
    # object swapped into our slot is never deleted: cleanup refuses unowned
    # workspace data, and auto-quarantine keeps it.
    unresolved = []
    for plan in plans:
        _check_stream_cancellation(cancel_check)
        kind = _get_book_name_kind(plan['row'], plan['target'])
        expected = 'original' if plan['row']['existed'] else 'absent'
        if kind != expected:
            unresolved.append((plan, kind))
    if unresolved:
        # A writer's object at a target (or a missing one) is the operator's
        # decision, as for every target-side refusal (#1660): never retired
        # silently, never auto-quarantined. book_state_recovery.py quarantine
        # --accept-current-files keeps the current files.
        raise ValueError(
            'Book transaction rollback could not restore every original; '
            'recovery evidence was preserved')
    if data['phase'] == 'publishing':
        data['phase'] = 'recovered'
        journal_version = _save_journal(root, data, expected_version=journal_version)
    if parent_identities is not None:
        _require_transaction_parent_identities(
            root, names, parent_identities, cancel_check=cancel_check)
    # Like v2/v3: once restored, cleanup is not cancellable, so a cancel can
    # never leave a half-cleaned workspace behind a 'recovered' journal.
    _finish_transaction(
        root, workspace, journal_version=journal_version,
        stream_data=data if limits is not None else None,
        byte_data=data if limits is None else None,
        targets=targets if limits is None else None)
    return True


def _recover_book_journal(root, root_identity, journal, cancel_check, *, expected_version=None):
    """recover_book_state_locked's restore or finish of an admitted journal."""
    data, journal_version = _read_book_journal(journal)
    if expected_version is not None and journal_version != expected_version:
        raise BookJournalPublicationUncertain(
            'Book journal changed before rollback; recovery evidence was preserved')
    (workspace, persisted_workspace_identity, rows, names, limits,
     parent_identities) = _validate_recovery_journal_shape(root, journal, data)
    if parent_identities is not None:
        _require_transaction_parent_identities(
            root, names, parent_identities, cancel_check=cancel_check)
    if limits is not None:
        original_budget = _BookScanBudget(limits['bytes'], limits['entries'], cancel_check)
        replacement_budget = _BookScanBudget(limits['bytes'], limits['entries'], cancel_check)
    targets = _get_recovery_targets(root, journal, workspace, rows, limits)
    if data['version'] == _EXCHANGE_JOURNAL_VERSION:
        return _recover_book_exchange_journal(
            root, root_identity, journal, data, journal_version, workspace,
            persisted_workspace_identity, rows, names, limits, parent_identities,
            targets, cancel_check)
    if data['phase'] == 'committed' and limits is None:
        _validate_committed_byte_backups(
            workspace, rows, targets, cancel_check=cancel_check)
    elif data['phase'] == 'committed' and limits is not None:
        _verify_committed_stream_targets(rows, targets, replacement_budget)
        for index, row in enumerate(rows):
            _check_stream_cancellation(cancel_check)
            backup = workspace / f'old-{index}'
            if row.get('existed') is True and os.path.lexists(backup):
                _validate_stream_original(row, backup, original_budget)
    elif data['phase'] == 'recovered' and limits is not None:
        for row, target in zip(rows, targets):
            _check_stream_cancellation(cancel_check)
            if row.get('existed') is True:
                if not target.exists():
                    raise ValueError('Recovered book original changed; recovery evidence was preserved')
                _validate_stream_original(row, target, original_budget)
            elif row.get('existed') is not False or os.path.lexists(target):
                raise ValueError('Recovered book target changed; recovery evidence was preserved')
    if data['phase'] in ('recovered', 'committed'):
        _finish_transaction(root, workspace,
                            journal_version=journal_version,
                            stream_data=data if limits is not None else None,
                            byte_data=data if limits is None else None,
                            targets=targets if limits is None else None,
                            cancel_check=cancel_check)
        return True
    # Validate every original and owned replacement before restoring anything.
    _MISSING_WORKSPACE = object()
    workspace_identity = _MISSING_WORKSPACE
    try:
        info = workspace.lstat()
    except FileNotFoundError:
        info = None
    except OSError as error:
        raise ValueError('Book transaction workspace changed; recovery evidence was preserved') from error
    if info is not None:
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError('Book transaction workspace changed; recovery evidence was preserved')
        workspace_identity = [info.st_dev, info.st_ino]
        if (persisted_workspace_identity is not None
                and workspace_identity != persisted_workspace_identity):
            raise ValueError('Book transaction workspace changed; recovery evidence was preserved')
    elif persisted_workspace_identity is not None:
        raise ValueError('Book transaction workspace changed; recovery evidence was preserved')
    for index, (row, target) in enumerate(zip(rows, targets)):
        _check_stream_cancellation(cancel_check)
        original = workspace / f'old-{index}'
        discarded = workspace / f'discard-{index}'
        if row.get('existed') is True:
            candidate = original if os.path.lexists(original) else target
            if not os.path.lexists(candidate):
                raise ValueError('Active-book original artifact is missing or changed')
            if limits is not None:
                _validate_stream_original(row, candidate, original_budget)
            else:
                _validate_byte_original(row, candidate, cancel_check=cancel_check)
        elif row.get('existed') is not False or os.path.lexists(original):
            raise ValueError('Invalid active-book original ownership')
        if limits is not None and os.path.lexists(discarded):
            _validate_stream_replacement(row, discarded, replacement_budget)
            if os.path.lexists(target) and (os.path.lexists(original) or not row['existed']):
                raise ValueError('Active-book replacement appears in multiple locations')
        if os.path.lexists(target) and (os.path.lexists(original) or not row['existed']):
            # If the staged name is still present, publication did not move it
            # into this target. Matching bytes alone cannot prove ownership of
            # a file created by another writer in the meantime.
            if os.path.lexists(workspace / f'new-{index}'):
                raise ValueError('Active-book target is occupied while its staged file remains')
            if limits is not None:
                _validate_stream_replacement(row, target, replacement_budget)
            else:
                _validate_byte_replacement(row, target, cancel_check=cancel_check)
    if limits is not None:
        moved_budget = _BookScanBudget(limits['bytes'], limits['entries'], cancel_check)
    for index, (row, target) in enumerate(zip(rows, targets)):
        _check_stream_cancellation(cancel_check)
        original = workspace / f'old-{index}'
        discarded = workspace / f'discard-{index}'
        if os.path.lexists(original):
            if os.path.lexists(target):
                if row.get('new_sha256') is None:
                    raise ValueError(
                        'Active-book removal target is occupied; recovery evidence was preserved')
                if limits is not None:
                    _move(target, discarded, exclusive=True, anchor=root,
                          anchor_identity=root_identity,
                          source_parent_identity=parent_identities[index] if parent_identities is not None else None,
                          destination_parent_identity=workspace_identity,
                          expected_source_identity=row.get('new_file_identity') if row.get('existed') else None,
                          expected_source_generation=row.get('new_file_generation'))
                    _validate_stream_replacement(row, discarded, moved_budget)
                else:
                    # Preserve the installed replacement while restoring the
                    # original. A path-based unlink can follow a swapped
                    # parent and destroys the only evidence of a concurrent
                    # writer or partial publication.
                    _move(target, discarded, exclusive=True, anchor=root,
                          anchor_identity=root_identity,
                          source_parent_identity=parent_identities[index] if parent_identities is not None else None,
                          destination_parent_identity=workspace_identity,
                          expected_source_identity=row.get('new_file_identity'),
                          expected_source_generation=row.get('new_file_generation'))
                    _validate_moved_byte_replacement(row, discarded, cancel_check=cancel_check)
            if limits is not None:
                _move(original, target, exclusive=True, anchor=root,
                      anchor_identity=root_identity,
                      source_parent_identity=workspace_identity,
                      destination_parent_identity=parent_identities[index] if parent_identities is not None else None,
                      expected_source_identity=row.get('old_file_identity'),
                      expected_source_generation=row.get('old_file_generation'))
            else:
                _move(original, target, exclusive=True, anchor=root,
                      anchor_identity=root_identity,
                      source_parent_identity=workspace_identity,
                      destination_parent_identity=parent_identities[index] if parent_identities is not None else None,
                      expected_source_identity=row.get('old_file_identity'),
                      expected_source_generation=row.get('old_file_generation'))
        elif not row['existed'] and os.path.lexists(target):
            if row.get('new_sha256') is None:
                raise ValueError(
                    'Active-book removal target is occupied; recovery evidence was preserved')
            if limits is not None:
                _move(target, discarded, exclusive=True, anchor=root,
                      anchor_identity=root_identity,
                      source_parent_identity=parent_identities[index] if parent_identities is not None else None,
                      destination_parent_identity=workspace_identity,
                      expected_source_identity=row.get('new_file_identity'),
                      expected_source_generation=row.get('new_file_generation'))
                _validate_stream_replacement(row, discarded, moved_budget)
            else:
                _move(target, discarded, exclusive=True, anchor=root,
                      anchor_identity=root_identity,
                      source_parent_identity=parent_identities[index] if parent_identities is not None else None,
                      destination_parent_identity=workspace_identity,
                      expected_source_identity=row.get('new_file_identity'),
                      expected_source_generation=row.get('new_file_generation'))
                _validate_moved_byte_replacement(row, discarded, cancel_check=cancel_check)
    if limits is not None:
        _check_stream_cancellation(cancel_check)
        post_budget = _BookScanBudget(limits['bytes'], limits['entries'], cancel_check)
        for row, target in zip(rows, targets):
            _check_stream_cancellation(cancel_check)
            try:
                if row.get('existed') is True:
                    _validate_stream_original(row, target, post_budget)
                else:
                    try:
                        target.lstat()
                    except FileNotFoundError:
                        pass
                    except OSError as error:
                        raise ValueError(
                            'Recovered book target changed; recovery evidence was preserved') from error
                    else:
                        raise ValueError('Recovered book target changed; recovery evidence was preserved')
            except OSError as error:
                # The decorated validators already report an unreadable artifact
                # as their own refusal (#1660); this catches ENOTSUP and the
                # direct lstat calls above.
                raise ValueError('Recovered book target changed; recovery evidence was preserved') from error
    else:
        for row, target in zip(rows, targets):
            _check_stream_cancellation(cancel_check)
            try:
                if row.get('existed') is True:
                    _validate_byte_original(row, target, cancel_check=cancel_check)
                else:
                    try:
                        target.lstat()
                    except FileNotFoundError:
                        pass
                    except OSError as error:
                        raise ValueError(
                            'Recovered book target changed; recovery evidence was preserved') from error
                    else:
                        raise ValueError('Recovered book target changed; recovery evidence was preserved')
            except OSError as error:
                # The decorated validators already report an unreadable artifact
                # as their own refusal (#1660); this catches ENOTSUP and the
                # direct lstat calls above.
                raise ValueError('Recovered book target changed; recovery evidence was preserved') from error
    if parent_identities is not None:
        _require_transaction_parent_identities(
            root, names, parent_identities, cancel_check=cancel_check)
    if workspace_identity is not _MISSING_WORKSPACE:
        try:
            current_workspace = workspace.lstat()
        except OSError as error:
            raise ValueError('Book transaction workspace changed; recovery evidence was preserved') from error
        if [current_workspace.st_dev, current_workspace.st_ino] != workspace_identity:
            raise ValueError('Book transaction workspace changed; recovery evidence was preserved')
    data['phase'] = 'recovered'
    journal_version = _save_journal(root, data, expected_version=journal_version)
    _finish_transaction(root, workspace,
                        journal_version=journal_version,
                        stream_data=data if limits is not None else None,
                        byte_data=data if limits is None else None,
                        targets=targets if limits is None else None)
    return True


def _get_quarantine_eligibility(root, root_identity, data, cancel_check=None, *, force=False):
    """-> (workspace, workspace identity or None) when a refused switch may be
    quarantined, else None (#1660).

    Eligible only when the journal passes recovery's own shape checks and every
    target already holds what the journal's phase says it must: the originals
    for publishing/recovered, the replacements for committed. Then the live
    book is consistent and only the workspace is in doubt. Any pending export
    receipt renewal still requires the live journal. Decided from the files,
    never from the refusal's message. An unreadable, non-directory or
    reparse-point workspace stays refused.

    force (the operator's quarantine) skips only the target checks: the
    operator accepts the book's current files. The journal and workspace
    checks still apply, since those decide what is moved."""
    try:
        (workspace, persisted_identity, rows, names, limits,
         parent_identities) = _validate_recovery_journal_shape(root, root / JOURNAL, data)
        if not force:
            if parent_identities is not None:
                _require_transaction_parent_identities(
                    root, names, parent_identities, cancel_check=cancel_check)
            targets = _get_recovery_targets(root, root / JOURNAL, workspace, rows, limits)
            if limits is not None:
                _verify_stream_cleanup_targets(root, data, cancel_check=cancel_check)
            else:
                _validate_byte_cleanup_targets(
                    rows, targets, 'committed' if data['phase'] == 'committed' else 'recovered',
                    cancel_check=cancel_check)
            rollback = data.get('export_rollback')
            if rollback is not None and data['phase'] != 'committed':
                if 'versions' in rollback:
                    return None
                # Recovery may have restored names while still publishing.
                # The old receipts are only settled if their full versions
                # also stayed intact, regardless of workspace presence.
                _require_restored_export_versions(root, {
                    name: receipt['file_version'] for name, receipt in rollback['receipts'].items()
                })
        try:
            info = os.lstat(workspace)
        except FileNotFoundError:
            workspace_identity = None
        else:
            if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0)
                    & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                return None
            workspace_identity = [info.st_dev, info.st_ino]
            if persisted_identity is not None and workspace_identity != persisted_identity:
                return None   # another directory at the name is not ours to move
        if not _is_admitted_root_unchanged(root, root_identity):
            return None
    except (ValueError, OSError):
        return None
    return workspace, workspace_identity


def _get_entry_identity(path):
    """-> [dev, ino] of a name, or None when absent; other errors refuse."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ValueError('Book quarantine could not be read; recovery evidence was preserved') from error
    return [info.st_dev, info.st_ino]


def _find_pending_quarantine(root, sha256, workspace_name, name_pattern=_QUARANTINE_NAME):
    """-> (directory, receipt) of the one quarantine a crash interrupted for
    this exact journal, or (None, None). A directory without a receipt is a
    crash before the receipt was written: inert, ignored and kept."""
    found = []
    with os.scandir(root) as entries:
        for entry in entries:
            match = name_pattern.fullmatch(entry.name)
            if (match is None or match.group(1) != sha256[:8]
                    or not entry.is_dir(follow_symlinks=False)):
                continue
            receipt_path = Path(entry.path) / QUARANTINE_RECEIPT
            if not os.path.lexists(receipt_path):
                continue
            try:
                receipt, _version = _read_book_journal(receipt_path)
            except (OSError, ValueError) as error:
                raise ValueError('Book quarantine receipt could not be read; recovery evidence was preserved') from error
            journal = receipt.get('journal') if isinstance(receipt, dict) else None
            if not isinstance(journal, dict) or journal.get('sha256') != sha256:
                continue
            if receipt.get('state') == 'completed':
                continue
            workspace = receipt.get('workspace')
            identity = workspace.get('identity') if isinstance(workspace, dict) else None
            if (receipt.get('version') != 1 or receipt.get('state') != 'prepared'
                    or not isinstance(workspace, dict) or 'identity' not in workspace
                    or workspace.get('name') != workspace_name
                    or (identity is not None and (
                        not isinstance(identity, list) or len(identity) != 2
                        or any(type(value) is not int or value < 0 for value in identity)))):
                raise ValueError('Invalid book quarantine receipt; recovery evidence was preserved')
            found.append((root / entry.name, receipt))
    if len(found) > 1:
        raise ValueError('More than one book quarantine is pending for this transaction')
    return found[0] if found else (None, None)


def _is_admitted_root_unchanged(root, root_identity):
    admitted_root, admitted_identity = _direct_book_root(root)
    return admitted_root == root and tuple(admitted_identity) == tuple(root_identity)


def _create_quarantine_directory(root, sha256, prefix=QUARANTINE_PREFIX):
    for _attempt in range(8):
        directory = root / f'{prefix}{sha256[:8]}-{uuid.uuid4().hex[:8]}'
        try:
            os.mkdir(directory, 0o700)
        except FileExistsError:
            continue
        sync_adapter_directory(str(root))
        return directory
    raise ValueError('Book quarantine directory could not be created')


def _write_quarantine_receipt(directory, receipt):
    from utils import atomic_json_write
    atomic_json_write(receipt, str(directory / QUARANTINE_RECEIPT), allow_nonatomic_fallback=False)
    sync_adapter_directory(str(directory))


def _complete_interrupted_quarantines(root, root_identity):
    """Finish quarantine receipts a crash left prepared after both moves (#1660).

    A death between moving the journal/workspace into the quarantine folder and
    writing its completed receipt leaves a receipt nothing revisits: no journal
    remains at the root, so recovery used to return before reading it.  Each
    candidate is re-proved from its receipt before anything is written.  This
    never raises, moves or deletes: an unprovable receipt stays prepared and is
    left for inspect, and a broken one must not stop the book opening."""
    try:
        with os.scandir(root) as entries:
            names = [entry.name for entry in entries]
    except OSError:
        return
    for name in names:
        if _QUARANTINE_NAME.fullmatch(name) is None:
            continue
        try:
            _complete_interrupted_quarantine(root, root / name, root_identity)
        except Exception:
            continue


def _complete_interrupted_quarantine(root, directory, root_identity):
    """Complete one prepared quarantine receipt if its evidence still matches."""
    try:
        info = os.lstat(directory)
    except OSError:
        return
    if (not stat.S_ISDIR(info.st_mode)
            or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        return
    receipt_path = directory / QUARANTINE_RECEIPT
    if not os.path.lexists(receipt_path):
        return
    try:
        receipt, _version = _read_book_journal(receipt_path)
    except (OSError, ValueError):
        return
    if (not isinstance(receipt, dict) or receipt.get('version') != 1
            or receipt.get('state') != 'prepared'):
        return
    journal = receipt.get('journal')
    workspace = receipt.get('workspace')
    if not isinstance(journal, dict) or not isinstance(workspace, dict):
        return
    expected_bytes = journal.get('bytes')
    expected_sha256 = journal.get('sha256')
    if (type(expected_bytes) is not int or expected_bytes < 0
            or not isinstance(expected_sha256, str)):
        return
    held_journal = directory / QUARANTINE_JOURNAL
    try:
        held_info = os.lstat(held_journal)
    except OSError:
        return
    if not stat.S_ISREG(held_info.st_mode) or held_info.st_size != expected_bytes:
        return
    try:
        raw = _read_book_journal(held_journal, include_raw=True)[2]
    except (OSError, ValueError):
        return
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        return
    moved_workspace = directory / QUARANTINE_WORKSPACE
    identity = workspace.get('identity')
    if identity is None:
        if os.path.lexists(moved_workspace):
            return
    else:
        if (not isinstance(identity, list) or len(identity) != 2
                or any(type(value) is not int or value < 0 for value in identity)):
            return
        try:
            moved_info = os.lstat(moved_workspace)
        except OSError:
            return
        if (not stat.S_ISDIR(moved_info.st_mode)
                or getattr(moved_info, 'st_file_attributes', 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or [moved_info.st_dev, moved_info.st_ino] != identity):
            return
    if has_book_transaction(root):
        return
    if not _is_admitted_root_unchanged(root, root_identity):
        return
    receipt['state'] = 'completed'
    _write_quarantine_receipt(directory, receipt)


def _get_legacy_migration_eligibility(root, root_identity, data):
    """-> (workspace, workspace identity or None) for a v1 journal whose
    targets hold the bytes its phase recorded; ValueError naming each row
    that does not (#1660).

    v1 journals carry digests but no identities, so the operator's flag is
    the trust decision: a matching digest is taken as ours. committed
    targets must hold the new bytes (absent for removals); publishing and
    recovered targets the originals (absent when none existed). A switch
    interrupted mid-publish matches neither and is refused, nothing moved."""
    journal = root / JOURNAL
    try:
        _validate_recovery_journal_shape(root, journal, data)
    except BookJournalMigrationRequired:
        pass
    else:
        raise ValueError('Book journal is not a legacy v1 journal; run finish instead')
    workspace = _get_path(root, data['workspace'])
    rows = data['entries']
    targets = _get_recovery_targets(root, journal, workspace, rows, None)
    committed = data['phase'] == 'committed'
    mismatches = []
    for row, target in zip(rows, targets):
        expected = row['new_sha256'] if committed else (row['old_sha256'] if row['existed'] else None)
        if expected is None:
            if os.path.lexists(target):
                mismatches.append(f"{row['path']}: should be absent")
            continue
        try:
            digest = _get_digest(target)
        except (OSError, ValueError):
            digest = None
        if digest != expected:
            mismatches.append(f"{row['path']}: does not hold the {'new' if committed else 'original'} bytes")
    if mismatches:
        hint = ('' if committed else
                '; a switch interrupted mid-publish keeps originals in the workspace as old-N')
        shown = '; '.join(mismatches[:10]) + (f'; and {len(mismatches) - 10} more' if len(mismatches) > 10 else '')
        raise ValueError(f'Legacy book files do not match the journal, nothing was moved: {shown}{hint}')
    try:
        info = os.lstat(workspace)
    except FileNotFoundError:
        workspace_identity = None
    except OSError as error:
        raise ValueError('Legacy book workspace could not be read; nothing was moved') from error
    else:
        if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError('Legacy book workspace is not a plain directory; nothing was moved')
        workspace_identity = [info.st_dev, info.st_ino]
    if not _is_admitted_root_unchanged(root, root_identity):
        raise ValueError('Book root changed during migration; nothing was moved')
    return workspace, workspace_identity


def _quarantine_book_transaction(root, root_identity, *, refusal=None, cancel_check=None,
                                 force=False, legacy=False):
    """Move a stuck switch's workspace and journal aside; never delete (#1660).

    With a refusal: quarantine when _get_quarantine_eligibility allows it.
    Without one: only resume a quarantine a crash interrupted, which must run
    before normal recovery, since recovery would retire a journal whose
    workspace was already moved. -> True when the journal is now retired.
    legacy (migrate-legacy only): decide by _get_legacy_migration_eligibility
    instead, into a .book-switch-migration-<sha8>-<nonce8>/ folder whose
    receipt adds kind 'legacy-migration'; never resumed by ordinary recovery.

    <root>/.book-switch-quarantine-<journal sha8>-<nonce8>/ holds receipt.json
    (prepared, then completed), journal.json (the journal itself, moved, so
    byte-identical) and workspace/ (the workspace, moved, when it existed).
    """
    journal = root / JOURNAL
    try:
        data, journal_version, raw = _read_book_journal(journal, include_raw=True)
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or not isinstance(data.get('workspace'), str):
        return False
    sha256 = hashlib.sha256(raw).hexdigest()
    prefix, pattern = ((MIGRATION_PREFIX, _MIGRATION_NAME) if legacy
                       else (QUARANTINE_PREFIX, _QUARANTINE_NAME))
    quarantine, receipt = _find_pending_quarantine(root, sha256, data['workspace'], pattern)
    if quarantine is None and refusal is None:
        return False
    if legacy:
        # Raises with each mismatched row; v1 is never moved automatically.
        workspace, workspace_identity = _get_legacy_migration_eligibility(
            root, root_identity, data)
    # A resumed operator quarantine keeps the operator's decision, but only
    # once its workspace was moved: receipts are not authenticated, so a
    # forced receipt alone must not turn ordinary recovery into a forced
    # quarantine. Before that, the operator re-runs the quarantine.
    else:
        force = force or (receipt is not None and receipt.get('forced') is True
                          and _get_entry_identity(quarantine / QUARANTINE_WORKSPACE) is not None)
        eligible = _get_quarantine_eligibility(root, root_identity, data, cancel_check, force=force)
        if eligible is None:
            if quarantine is not None:
                raise ValueError('An interrupted book quarantine can no longer prove its targets; '
                                 'recovery evidence was preserved')
            return False
        workspace, workspace_identity = eligible
    if quarantine is None:
        receipt = {'version': 1, 'state': 'prepared', 'refusal': str(refusal)[:1000],
                   'forced': bool(force),
                   'journal': {'sha256': sha256, 'bytes': len(raw),
                               'version': data.get('version'), 'phase': data.get('phase')},
                   'workspace': {'name': data['workspace'], 'identity': workspace_identity}}
        if legacy:
            receipt.update({'kind': 'legacy-migration', 'trust': 'journal-digests'})
        if not _is_admitted_root_unchanged(root, root_identity):
            raise ValueError('Book root changed during quarantine; recovery evidence was preserved')
        quarantine = _create_quarantine_directory(root, sha256, prefix)
        _write_quarantine_receipt(quarantine, receipt)
    # The receipt names this quarantine now: finish without cancellation.
    quarantine_identity = _get_entry_identity(quarantine)
    recorded = receipt['workspace']['identity']
    moved_workspace = quarantine / QUARANTINE_WORKSPACE
    moved_identity = _get_entry_identity(moved_workspace)
    anchored = dict(exclusive=True, anchor=root, anchor_identity=tuple(root_identity))
    if workspace_identity is not None:
        if moved_identity is not None or workspace_identity != recorded:
            raise ValueError('Book transaction workspace changed during quarantine; '
                             'recovery evidence was preserved')
        _move(workspace, moved_workspace, **anchored,
              source_parent_identity=list(root_identity),
              destination_parent_identity=quarantine_identity,
              expected_source_identity=workspace_identity)
        if _get_entry_identity(moved_workspace) != workspace_identity:
            # POSIX renames by name: a directory swapped in after the check
            # was moved instead. Put it back so the quarantine holds only what
            # its receipt names; the next run decides again.
            _move(moved_workspace, workspace, **anchored,
                  source_parent_identity=quarantine_identity,
                  destination_parent_identity=list(root_identity))
            raise ValueError('Book transaction workspace changed during quarantine; '
                             'recovery evidence was preserved')
    elif moved_identity != recorded:
        raise ValueError('Book transaction workspace changed during quarantine; '
                         'recovery evidence was preserved')
    moved_journal = quarantine / QUARANTINE_JOURNAL
    _move(journal, moved_journal, **anchored,
          source_parent_identity=list(root_identity),
          destination_parent_identity=quarantine_identity,
          expected_source_identity=[journal_version[index] for index in (0, 1, 2, 3, 5, 6)])
    try:
        moved_raw = _read_book_journal(moved_journal, include_raw=True)[2]
    except (OSError, ValueError):
        moved_raw = None
    if moved_raw != raw:
        # Another writer replaced the journal between the read and the move.
        # Put both names back; nothing is deleted.
        _move(moved_journal, journal, **anchored,
              source_parent_identity=quarantine_identity,
              destination_parent_identity=list(root_identity))
        if _get_entry_identity(moved_workspace) is not None:
            _move(moved_workspace, workspace, **anchored,
                  source_parent_identity=quarantine_identity,
                  destination_parent_identity=list(root_identity))
        raise ValueError('Book journal changed during quarantine; recovery evidence was preserved')
    sync_adapter_directory(str(root))
    receipt['state'] = 'completed'
    _write_quarantine_receipt(quarantine, receipt)
    return True


def quarantine_book_state_locked(root, root_identity):
    """The operator's quarantine (#1660); caller holds book_operator_locked.

    Moves a pending switch's workspace and journal aside like auto-quarantine,
    but without requiring the targets to match the journal: the operator
    accepts the book's current files. Nothing is deleted. -> False when no
    transaction is pending; ValueError when the journal or workspace cannot be
    quarantined safely (inspect reports why)."""
    root = Path(root)
    if not has_book_transaction(root):
        return False
    if any(_is_book_workspace_present(root / name) for name in _BOOK_INTENTS):
        raise BookJournalPublicationUncertain(
            'The unverified book publication and its backups need manual resolution; run inspect')
    if not _quarantine_book_transaction(
            root, root_identity, refusal='Operator quarantine accepted the current book files',
            force=True):
        raise ValueError('Book transaction cannot be quarantined: its journal or workspace '
                         'is not safe to move; run inspect for details')
    return True


def migrate_legacy_book_state_locked(root, root_identity):
    """The operator's migration of a legacy v1 journal (#1660); caller holds
    book_operator_locked.

    v1 journals record digests but no identities. With the operator's
    confirmation, a target holding the digest its phase recorded is trusted
    as ours; when every target does, the workspace and the v1 journal move
    into .book-switch-migration-<sha8>-<nonce8>/ and the book opens. Nothing
    is deleted. -> False when no journal is pending; ValueError naming the
    mismatched rows otherwise."""
    root = Path(root)
    if not has_book_transaction(root):
        return False
    if not _quarantine_book_transaction(
            root, root_identity,
            refusal='Operator migrated a legacy v1 journal by its recorded digests', legacy=True):
        raise ValueError('Legacy book journal could not be read; run inspect for details')
    return True


def _inspect_quarantine(directory):
    """-> one retained quarantine or migration folder's receipt and what is
    on disk beside it."""
    entry = {'name': directory.name}
    try:
        info = os.lstat(directory)
    except OSError as error:
        entry['error'] = f'{type(error).__name__}: {error}'
        return entry
    if (not stat.S_ISDIR(info.st_mode)
            or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        entry['error'] = 'Not a plain directory; not read'
        return entry
    try:
        receipt, _version = _read_book_journal(directory / QUARANTINE_RECEIPT)
    except (OSError, ValueError) as error:
        entry['error'] = f'{type(error).__name__}: {error}'
        return entry
    if not isinstance(receipt, dict):
        entry['error'] = 'Receipt is not an object'
        return entry
    journal = receipt.get('journal') if isinstance(receipt.get('journal'), dict) else {}
    workspace = receipt.get('workspace') if isinstance(receipt.get('workspace'), dict) else {}
    def text(value):
        return value if isinstance(value, str) else None
    entry.update({'kind': text(receipt.get('kind')) or 'quarantine',
                  'state': text(receipt.get('state')), 'forced': receipt.get('forced') is True,
                  'refusal': text(receipt.get('refusal')), 'phase': text(journal.get('phase')),
                  'journal_sha256': text(journal.get('sha256')),
                  'workspace': text(workspace.get('name'))})
    entry['journal_held'] = False
    try:
        # Size first: hash a held journal only when it can match.
        if os.lstat(directory / QUARANTINE_JOURNAL).st_size == journal.get('bytes'):
            raw = _read_book_journal(directory / QUARANTINE_JOURNAL, include_raw=True)[2]
            entry['journal_held'] = hashlib.sha256(raw).hexdigest() == journal.get('sha256')
    except (OSError, ValueError):
        pass
    entry['workspace_held'] = os.path.lexists(directory / QUARANTINE_WORKSPACE)
    return entry


def _is_retained_evidence_name(name):
    """Whether a root name is reserved for quarantine/migration evidence.

    Case-folded: Windows and macOS open the same directory for any casing."""
    return name.casefold().startswith((QUARANTINE_PREFIX, MIGRATION_PREFIX))


def get_book_journal_diagnostic(root):
    """-> (status, error) for root's pending journal without attempting recovery.

    status is 'absent' | 'valid' | 'legacy' | 'invalid'. When status is 'invalid',
    error holds the read-only validation exception so callers can log the real
    reason instead of discarding it."""
    root = Path(root)
    journal = root / JOURNAL
    try:
        if not has_book_transaction(root):
            return 'absent', None
        if not _is_book_workspace_present(journal):
            _get_completed_dispatch_proof(root)
            return 'valid', None
        data, _version = _read_book_journal(journal)
        _validate_recovery_journal_shape(Path(root), journal, data)
    except BookJournalMigrationRequired as error:
        return 'legacy', error
    except (OSError, ValueError, TypeError, KeyError) as error:
        return 'invalid', error
    return 'valid', None


def get_book_journal_status(root):
    """-> 'absent' | 'valid' | 'legacy' | 'invalid' for root's pending journal.

    Recovery's own shape check decides (#1660): 'legacy' is a well-formed v1
    journal, which only migrate-legacy may act on; 'invalid' is one that
    finish, quarantine and migrate-legacy would all refuse."""
    return get_book_journal_diagnostic(root)[0]


def raise_if_book_journal_invalid(root):
    """Raise BookTransactionError carrying the read-only validation cause."""
    status, error = get_book_journal_diagnostic(root)
    if status == 'invalid':
        raise BookTransactionError(str(error) or BookTransactionError.DETAIL) from error


def raise_if_saved_book_journal_invalid(scripts_dir):
    """The same for the saved books. A read or a batch asks this before its own refusal hides the reason."""
    status, error = get_book_journal_diagnostic(scripts_dir)
    if status == 'invalid':
        raise SavedBookTransactionError(str(error) or SavedBookTransactionError.DETAIL) from error


def get_admitted_book_root(data_dir):
    """-> the admitted book root for data_dir, without taking the lock (#1660)."""
    return _direct_book_root(data_dir)[0]


@contextlib.contextmanager
def book_operator_locked(data_dir, timeout=10):
    """Hold the book-operation lock on the admitted root -> (root, identity).

    The one way to take that lock (#1660): ensure_book_state and the operator
    recovery command both use it. No recovery and no book admission happen
    here; a held lock times out with TimeoutError."""
    # Refuse an already-aliased root before opening a lock file through it.
    initial_root, initial_identity = _direct_book_root(data_dir)
    with file_lock(str(initial_root / JOURNAL), timeout=timeout):
        root, identity = _direct_book_root(data_dir)
        if root != initial_root or identity != initial_identity:
            raise ValueError('Book root changed during admission')
        yield root, identity


@contextlib.contextmanager
def allow_damaged_export_records():
    """Let a request that only reads into the book while the record of an export is damaged (#3958)."""
    token = _book_reader.set(True)
    try:
        yield
    finally:
        _book_reader.reset(token)


def has_export_record(root):
    return any(_has_book_entry(root, name) for name in (PUBLICATION_JOURNAL, PUBLICATION_SET_JOURNAL))


def _ensure_export_records_settled(root, *, recover):
    """Finish or undo a stopped export. A damaged record raises, except for a reader -> False if a record remains."""
    if not has_export_record(root):
        return True
    from project_scope_exports import get_export_record_fault
    fault = get_export_record_fault(root, recover=recover)
    if fault is not None and not _book_reader.get():
        raise fault
    return not has_export_record(root)


def _ensure_no_export_waits(root, names):
    """Refuse to change the receipt list or an export while the record of a stopped export waits (#3958).

    The record knows both by hash and file version. One file error can keep it
    from being settled. A new list would then make a good record useless, so
    the next start could neither finish nor undo the export."""
    if not has_export_record(root):
        return
    from project_scope_exports import EXPORTS, PUBLICATIONS_FILE, get_waiting_export_fault, read_valid_set_journal
    if any(name.split('/')[0] in (PUBLICATIONS_FILE, *EXPORTS) for name in names):
        # Of a settled set only the work folder is left to remove. That needs neither the list nor the exports.
        if (_has_book_entry(root, PUBLICATION_JOURNAL)
                or (read_valid_set_journal(root) or {}).get('phase') != 'settled'):
            raise get_waiting_export_fault(root)


@contextlib.contextmanager
def ensure_book_state(data_dir, timeout=10, *, recover=True, cancel_check=None,
                      guard=None, pending_detail=None):
    """Serialize book operations and recover pending switches before use.

    guard() runs under the book-operation lock before any recovery, so a caller
    that nests the GPU mutex and its task check can refuse first without
    mutating a pending journal. pending_detail customizes the refusal for a
    non-migration pending journal (e.g. Apply's own wording).
    """
    with book_operator_locked(data_dir, timeout=timeout) as (root, identity):
        if guard is not None:
            guard()
        if recover:
            try:
                recover_book_state_locked(
                    root, cancel_check=cancel_check, expected_root=root,
                    expected_root_identity=identity)
            except ValueError as refusal:
                # Only plain validation refusals are journal damage; dedicated
                # outcomes (migration required, publication uncertain, exchange
                # diverged) keep their own class so callers can classify them.
                if type(refusal) is ValueError:
                    # Keep the validation failure's own cause (often an OSError
                    # from a pinned descriptor); only the outer class changes.
                    raise BookTransactionError(str(refusal)) from refusal.__cause__
                raise
            exports_settled = _ensure_export_records_settled(root, recover=True)
            if exports_settled and _has_book_entry(root, EXPORT_RETIREMENT_DIRECTORY):
                # Registered stages have their own owner locks. This also
                # recovers a builder killed before it wrote export intent.
                from export_staging import reclaim_registered_export_staging
                try:
                    staging = reclaim_registered_export_staging(root, expected_parent_identity=identity)
                except (OSError, RuntimeError) as error:
                    logger.warning('Export staging recovery: %s', error)
                else:
                    for error in staging['errors']:
                        logger.warning('Export staging recovery: %s', error)
            # A reader beside a damaged export record starts no other cleanup.
            if exports_settled and _has_book_entry(root, 'retired_take_history'):
                from audio_take_history import AudioTakeHistory
                try:
                    history = AudioTakeHistory(str(root))
                    if history.has_pending_retired_bundles():
                        active_token = None
                        try:
                            active_token = get_book_operation_token(str(root))
                        except (OSError, ValueError):
                            active_token = None

                        def _load_active_rows():
                            chunks_path = root / 'chunks.json'
                            from chunk_status_journal import get_chunk_status_journal_path
                            journal_path = Path(get_chunk_status_journal_path(chunks_path))
                            if not (chunks_path.exists() or journal_path.exists()):
                                return None
                            from project import ProjectManager
                            try:
                                return ProjectManager(
                                    str(root), create_audio_dir=False).read_saved_chunk_rows()
                            except (OSError, ValueError, RecursionError):
                                return None

                        history.reconcile_pending_retired_bundles(
                            active_book_token=active_token,
                            load_active_rows=_load_active_rows if active_token is not None else None)
                except (OSError, ValueError, RecursionError) as error:
                    logger.warning('Retired take history recovery: %s', error)
        elif has_book_transaction(root):
            if get_book_journal_status(root) == 'legacy':
                raise BookJournalMigrationRequired(
                    'Legacy active-book transaction requires explicit recovery inspection')
            raise ValueError(pending_detail or "Book recovery is required before previewing saved state")
        else:
            _ensure_export_records_settled(root, recover=False)
        # Recovery may have taken time; refuse admission if the named root was
        # replaced while the operation lock was held.
        admitted_root, admitted_identity = _direct_book_root(root)
        if admitted_identity != identity:
            raise ValueError('Book root changed during admission')
        scope = _BookScope(_book_scope_key(admitted_root),
                           _get_book_scope_owner(), admitted_identity,
                           spelling=os.path.normcase(os.path.abspath(data_dir)))
        token = _held_books.set((*_held_books.get(), scope))
        try:
            yield admitted_root
        finally:
            scope.active = False
            _held_books.reset(token)


def _get_leftover_staging_entries(root, names, entry_limit):
    """-> report entries for pre-journal workspace names (#1660 step 5).

    Read-only: only plain directories are walked, to depth 2 and at most
    entry_limit entries, and a link or reparse point is never followed or
    reported (it may be a live switch or something foreign)."""
    found = []
    for name in names:
        path = root / name
        try:
            info = os.lstat(path)
        except OSError as error:
            found.append({'name': name, 'kind': 'other', 'entries': 0, 'bytes': 0,
                          'truncated': False, 'newest_mtime_ns': None,
                          'error': f'{type(error).__name__}: {error}'})
            continue
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            continue
        if not stat.S_ISDIR(info.st_mode):
            found.append({'name': name, 'kind': 'other', 'entries': 0,
                          'bytes': info.st_size, 'truncated': False,
                          'newest_mtime_ns': info.st_mtime_ns})
            continue
        entries = bytes_total = 0
        newest_mtime_ns = None
        truncated = False
        pending = [(path, 0)]
        while pending and not truncated:
            directory, depth = pending.pop()
            try:
                with os.scandir(directory) as scanned:
                    for child in scanned:
                        if entries >= entry_limit:
                            truncated = True
                            break
                        try:
                            child_info = child.stat(follow_symlinks=False)
                        except OSError:
                            continue
                        entries += 1
                        if (newest_mtime_ns is None
                                or child_info.st_mtime_ns > newest_mtime_ns):
                            newest_mtime_ns = child_info.st_mtime_ns
                        if stat.S_ISREG(child_info.st_mode):
                            bytes_total += child_info.st_size
                        elif (depth < 1 and stat.S_ISDIR(child_info.st_mode)
                              and not getattr(child_info, 'st_file_attributes', 0)
                              & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                            pending.append((Path(child.path), depth + 1))
            except OSError:
                continue
        found.append({'name': name, 'kind': 'directory', 'entries': entries,
                      'bytes': bytes_total, 'truncated': truncated,
                      'newest_mtime_ns': newest_mtime_ns})
    return sorted(found, key=lambda entry: entry['name'])


def inspect_book_recovery_state(root, *, entry_limit=MAX_LEGACY_CLEANUP_ENTRIES,
                                include_hashes=False):
    """-> a read-only report of a book root's pending transaction (#1660).

    For operators and the recovery command: the journal (version, phase,
    workspace, digest of its exact bytes), each entry's expected identity
    beside what the name holds now, the workspace listing, and any retained
    quarantine/migration evidence. Nothing is written or moved, and a
    malformed journal is reported rather than raised. Pass the admitted root;
    hold book_operator_locked for a snapshot consistent with the recovery
    that follows.

    Also reports leftovers that no journal claims: a `.book-switch-<id>/`
    workspace from a crash before its journal was published
    ('orphaned_staging', walked read-only to depth 2) and a
    `.active_book_transaction.json.new-<id>` publication temporary
    ('journal_temporaries'). They are reported only: nothing is reclaimed.
    Without the lock an entry may be a live switch's staging, so treat it as
    a hint and re-run under the lock before acting.

    Identity and timestamps can miss a same-size rewrite (FAT/exFAT keep
    2-second times), so include_hashes also hashes each entry's current
    file and reports whether it holds the journal's old or new bytes.
    """
    from book_recovery_archive import MAX_FILES
    if type(entry_limit) is not int or not 1 <= entry_limit <= MAX_LEGACY_CLEANUP_ENTRIES:
        raise ValueError('Invalid inspect entry limit')
    root = Path(root)
    def observe(path):
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            return {'exists': False}
        except (OSError, ValueError) as error:
            return {'exists': None, 'error': f'{type(error).__name__}: {error}'}
        kind = ('directory' if stat.S_ISDIR(info.st_mode) else 'file' if stat.S_ISREG(info.st_mode)
                else 'link' if stat.S_ISLNK(info.st_mode) else 'other')
        return {'exists': True, 'kind': kind, 'identity': list(_book_info_version(info))}
    def listing(directory):
        names, truncated = [], False
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if len(names) >= entry_limit:
                        truncated = True
                        break
                    names.append(entry.name)
        except OSError as error:
            return {'status': 'unreadable', 'error': f'{type(error).__name__}: {error}'}
        return {'status': 'truncated' if truncated else 'complete', 'names': sorted(names)}
    root_listing = listing(root)
    root_names = root_listing.get('names', [])
    staging_names = [name for name in root_names if _STAGING_LEFTOVER_NAME.fullmatch(name)]
    report = {'root': str(root), 'journal': {'present': False}, 'entries': [],
              'retained': [name for name in root_names
                           if _is_retained_evidence_name(name)],
              'retained_status': root_listing['status'],
              'orphaned_staging': [], 'journal_temporaries': []}
    if 'error' in root_listing:
        report['retained_error'] = root_listing['error']
    report['quarantines'] = [_inspect_quarantine(root / name) for name in report['retained']
                             if _QUARANTINE_NAME.fullmatch(name) or _MIGRATION_NAME.fullmatch(name)]
    journal_temporaries = []
    for name in root_names:
        if _JOURNAL_TEMPORARY_NAME.fullmatch(name) is None:
            continue
        try:
            info = os.lstat(root / name)
        except OSError:
            continue
        if (not stat.S_ISREG(info.st_mode)
                or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            continue
        journal_temporaries.append({'name': name, 'bytes': info.st_size})
    report['journal_temporaries'] = journal_temporaries
    journal = root / JOURNAL
    try:
        commit_intent = next((name for name in _BOOK_INTENTS
                              if _is_book_workspace_present(root / name)), None)
        journal_present = _is_book_workspace_present(journal)
    except (ValueError, OSError) as error:
        # An unreadable marker is not absence: a workspace beside it may be
        # live, so never label it orphan and never let a change claim clean.
        report['journal'] = {'present': True, 'error': f'{type(error).__name__}: {error}'}
        return report
    if not journal_present:
        if commit_intent is not None:
            report['journal'] = {'present': True, 'commit_intent': commit_intent}
            try:
                _get_completed_dispatch_proof(root)
            except (OSError, ValueError):
                report['journal'].update(commit_disputed=True, error='Prepared publication has no journal')
            return report
        report['orphaned_staging'] = _get_leftover_staging_entries(
            root, staging_names, entry_limit)
        return report
    try:
        data, _version, raw = _read_book_journal(journal, include_raw=True)
    except (OSError, ValueError) as error:
        # A name beside an unreadable journal could belong to it; a false
        # "orphan" invites deleting a live switch's staging.
        report['journal'] = {'present': True, 'error': f'{type(error).__name__}: {error}'}
        if commit_intent is not None:
            report['journal'].update(commit_intent=commit_intent, commit_disputed=True)
        return report
    summary = {'present': True, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
    if commit_intent is not None:
        summary['commit_intent'] = commit_intent
        try:
            _validate_recovery_journal_shape(root, journal, data)
            _read_book_commit_intents(root, data, _version, raw)
        except (OSError, ValueError):
            summary['commit_disputed'] = True
    if not isinstance(data, dict):
        summary['error'] = 'Journal is not an object'
        report['journal'] = summary
        return report
    workspace_name = data.get('workspace')
    report['orphaned_staging'] = _get_leftover_staging_entries(
        root, [name for name in staging_names if name != workspace_name], entry_limit)
    for key in ('version', 'phase', 'workspace', 'workspace_identity', 'target_parent_identity_scheme'):
        summary[key] = data.get(key)
    summary['stream'] = 'stream_limits' in data
    summary['parent_chains'] = 'target_parent_identities' in data
    name = data.get('workspace')
    if isinstance(name, str) and name.startswith('.book-switch-') and Path(name).name == name:
        workspace = root / name
        summary['workspace_state'] = observe(workspace)
        if summary['workspace_state'].get('kind') == 'directory':
            summary['workspace_listing'] = listing(workspace)
    report['journal'] = summary
    rows = data.get('entries')
    if isinstance(rows, list) and len(rows) > MAX_FILES:
        # Recovery refuses this many rows; never walk a 32 MB journal's worth.
        summary['error'] = f'Journal has {len(rows)} entries; at most {MAX_FILES} are recoverable'
        return report
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            report['entries'].append({'error': 'Entry is not an object'})
            continue
        path = row.get('path')
        entry = {'path': path, 'expected': {key: row.get(key) for key in (
            'existed', 'old_sha256', 'new_sha256', 'old_file_identity', 'new_file_identity',
            'placeholder', 'target_placeholder')}}
        try:
            current = _get_path(root, path)
            entry['current'] = observe(current)
        except (OSError, ValueError, TypeError) as error:
            entry['current'] = {'exists': None, 'error': f'{type(error).__name__}: {error}'}
            current = None
        if (current is not None and entry['current'].get('exists')
                and _get_book_row_placeholder(row) is not None):
            # A switch's own 64-byte placeholder is not content and is never
            # adopted; say so, so the operator sees which name it is (#1660).
            entry['current']['placeholder'] = (
                _read_book_placeholder(_get_book_row_placeholder(row), path=current)
                is not None)
        if include_hashes and current is not None and entry['current'].get('exists'):
            try:
                digest = _get_digest(current)
            except (OSError, ValueError) as error:
                entry['current']['hash_error'] = f'{type(error).__name__}: {error}'
            else:
                entry['current']['sha256'] = digest
                entry['current']['holds'] = ('new' if digest == row.get('new_sha256') else
                                             'old' if digest == row.get('old_sha256') else
                                             'neither')
        report['entries'].append(entry)
    return report


@contextlib.contextmanager
def ensure_saved_book_state(data_dir, scripts_dir, timeout=10, *, recover=True, pending_detail=None):
    """Fence saved-book readers against an interrupted parent transaction.

    Parent transactions touching saved files must also hold this child lock.
    Once held, a pending parent journal means those files cannot safely be read
    or changed until a parent-book operation recovers it.
    """
    with contextlib.ExitStack() as admission:
        try:
            admission.enter_context(ensure_book_state(
                scripts_dir, timeout=timeout, recover=recover, pending_detail=pending_detail))
        except BookTransactionError as error:
            raise SavedBookTransactionError(str(error)) from error.__cause__
        root = Path(data_dir)
        child = Path(scripts_dir)
        if (os.path.normcase(os.path.realpath(child.parent)) == os.path.normcase(os.path.realpath(root))
                and has_book_transaction(root)):
            raise ActiveBookFirstError('Active-book recovery is required before accessing saved books.')
        yield


def apply_book_state_locked(data_dir, replacements, removals, *, stream_byte_limit=None,
                            cancel_check=None, before_replace=None, before_commit=None, on_commit=None,
                            dispatch_claim=None, on_recovered_commit_error=None,
                            restore_export_receipts=False):
    """Stage and publish a switch; streams require an admitted, bounded caller.

    Stream objects must already be pinned by the caller. Their extent and hash
    are checked during staging. The byte limit also bounds each aggregate scan
    of existing targets; no stream authorizes a book restore by itself.
    before_replace is rechecked at the final publication boundary, before every
    row replacement, immediately before the committed journal is staged and
    again immediately before its replace (while rollback is still possible), so
    evidence that changed during staging or final validation cannot be published.
    on_recovered_commit_error can verify and report a committed outcome after
    recovery finishes cleaning up a transient storage error.
    Saved-book loads opt into journaled renewal for receipts on removed exports.
    before_commit runs only before the durable journal replace, while rollback
    is still possible. on_commit records durable publication before cleanup.
    A dispatch_claim leaves that cleanup to the worker holding the claim.
    """
    if dispatch_claim is not None and on_commit is None:
        raise ValueError('A worker handoff requires a publication callback')
    root, root_identity = _book_operation_root(data_dir)
    if has_book_transaction(root):
        raise ValueError('Recover the pending book transaction first')
    operations = list(replacements.items()) + [(name, None) for name in removals]
    streams = [value for _, value in operations if isinstance(value, BookStateStream)]
    if restore_export_receipts and streams:
        raise ValueError('Saved-book receipt recovery requires a byte transaction')
    from book_recovery_archive import MAX_FILES, _relative_name, _validate_names
    if len(operations) > MAX_FILES:
        raise ValueError('Book transaction exceeds its entry limit')
    names = [_relative_name(name) for name, _ in operations]
    _validate_names(names)
    if any(name.split('/')[0].casefold().startswith('.book-switch-') or
           name.split('/')[0].casefold() in _BOOK_METADATA_NAMES
           for name in names):
        raise ValueError('Book transaction metadata is not a replacement target')
    targets = [_get_path(root, name) for name, _value in operations]
    if (not operations or len(set(targets)) != len(targets) or root / JOURNAL in targets
            or not streams and any(a != b and a.is_relative_to(b) for a in targets for b in targets)):
        raise ValueError('Duplicate or invalid book artifacts')
    _ensure_no_export_waits(root, names)
    if streams:
        if not is_book_state_admitted(root):
            raise ValueError('Book admission is required for streaming replacements')
        if type(stream_byte_limit) is not int or not 1 <= stream_byte_limit < 2**63:
            raise ValueError('A bounded book stream limit is required')
        stream_bytes, stream_owners = 0, set()
        for _, source in operations:
            if isinstance(source, BookStateStream):
                if (type(source.size) is not int or source.size < 0
                        or not isinstance(source.sha256, str) or len(source.sha256) != 64
                        or any(char not in '0123456789abcdef' for char in source.sha256)
                        or not callable(getattr(source.stream, 'read', None))):
                    raise ValueError('Invalid book stream identity')
                owner = id(source.stream)
                if owner in stream_owners:
                    raise ValueError('Each book stream must have an independent reader')
                stream_owners.add(owner)
                stream_bytes += source.size
            elif isinstance(source, bytes):
                stream_bytes += len(source)
            if stream_bytes > stream_byte_limit:
                raise ValueError('Book streams exceed their byte limit')
        _check_stream_cancellation(cancel_check)
        initial_budget = _BookScanBudget(stream_byte_limit, MAX_FILES, cancel_check)
    workspace_fd = root_fd = None
    committed = False
    root_guard = None
    def release_root_guard():
        nonlocal root_guard
        if root_guard is not None:
            guard, root_guard = root_guard, None
            guard.__exit__(None, None, None)
    workspace_name = '.book-switch-' + uuid.uuid4().hex
    workspace = root / workspace_name
    workspace_identity = None
    try:
        if (os.name != 'nt' and os.open in os.supports_dir_fd
                and os.mkdir in os.supports_dir_fd and hasattr(os, 'O_DIRECTORY')
                and hasattr(os, 'O_NOFOLLOW')):
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            root_fd = os.open(root, flags)
            opened_root = os.fstat(root_fd)
            current_root = root.lstat()
            if ((opened_root.st_dev, opened_root.st_ino) != root_identity
                    or (current_root.st_dev, current_root.st_ino) != root_identity):
                raise ValueError('Book root changed before staging')
            os.mkdir(workspace_name, mode=0o700, dir_fd=root_fd)
            workspace_fd = os.open(workspace_name, flags, dir_fd=root_fd)
        else:
            if os.name == 'nt':
                from windows_export_staging_directory import WindowsBookRoot
                root_guard = WindowsBookRoot(root, root_identity)
                root_guard.__enter__()
            workspace = Path(tempfile.mkdtemp(prefix='.book-switch-', dir=root))
            workspace_name = workspace.name
        workspace_info = (os.fstat(workspace_fd) if workspace_fd is not None
                          else workspace.lstat())
        workspace_identity = (workspace_info.st_dev, workspace_info.st_ino)
    except BaseException:
        # A name observed after a failed create/open is not evidence that this
        # operation created it. Preserve it unless an opened workspace was
        # successfully identified above.
        if workspace_identity is not None:
            _cleanup_unpublished_stream_workspace(workspace, workspace_identity, {},
                                                  parent_fd=root_fd)
        if workspace_fd is not None:
            os.close(workspace_fd)
        if root_fd is not None:
            os.close(root_fd)
        if root_guard is not None:
            root_guard.__exit__(None, None, None)
        raise
    staged_identities = {}
    staged_versions = {}
    staged_placeholders = {}
    parent_identities = None
    rows, target_versions = [], []
    journal_publication_attempted = []
    published = False
    publication_started = False
    exchange_supported = False
    use_exchange = False
    try:
        # Decide exchange capability once, before staging or touching a
        # target (#1660). The probe runs inside our private workspace, so a
        # killed process can never leave `.exchange-probe-*` in the book root.
        # A probe failure that is not a capability statement propagates; an
        # unsupported filesystem keeps today's v3 path.
        wants_exchange = (workspace_fd is not None and any(
            value is not None or os.path.lexists(target)
            for (_name, value), target in zip(operations, targets)))
        if wants_exchange:
            from source_upload_publication import probe_exchange_support
            try:
                workspace_device = os.fstat(workspace_fd).st_dev
                same_filesystem = all(
                    os.stat(target.parent, follow_symlinks=False).st_dev == workspace_device
                    for target in targets)
            except OSError:
                same_filesystem = False
            exchange_supported = same_filesystem and probe_exchange_support(workspace_fd)
        if root_fd is not None:
            parent_identities = [
                _capture_target_parent_identities(root_fd, name) for name in names]
        elif os.name == 'nt':
            parent_identities = [
                _capture_target_parent_identities_path(root, name) for name in names]
        for index, ((name, value), target) in enumerate(zip(operations, targets)):
            if value is not None and not isinstance(value, (bytes, BookStateStream)):
                raise ValueError('Book replacements must be bytes')
            if value is not None and target.is_dir():
                raise ValueError('Cannot replace a directory with a book file')
            existed = os.path.lexists(target)
            with _refuse_book_io(_STAGING_READ_ERROR):
                before_version = _book_target_version(target) if existed else None
            if existed:
                if stat.S_ISDIR(before_version[5]):
                    # Retirability preflight; the rows are not needed, the
                    # refusals are (#1660). The digest below accepts hard links
                    # and symlinks, which this one rule refuses (plus depth,
                    # entry count and Windows reparse points). Keep one rule
                    # rather than a second copy inside the shared digest.
                    _cleanup_tree_inventory(target, cancel_check=cancel_check)
                elif not stat.S_ISREG(before_version[5]) or before_version[6] != 1:
                    raise ValueError('Book artifact cannot be safely retired')
            row = {'path':name, 'existed':existed,
                   'old_sha256':(_bounded_book_digest(target, initial_budget) if streams else
                                 _get_digest(target, cancel_check=cancel_check))
                                if existed else None,
                   'new_sha256':(value.sha256 if isinstance(value, BookStateStream) else
                                 hashlib.sha256(value).hexdigest() if value is not None else None)}
            if existed:
                row['old_file_identity'] = [before_version[item] for item in (0, 1, 2, 3, 5, 6)]
                with _refuse_book_io(_STAGING_READ_ERROR):
                    generation = get_book_file_generation(target)
                if generation is not None:
                    row['old_file_generation'] = generation
            with _refuse_book_io(_STAGING_READ_ERROR):
                after_version = _book_target_version(target) if existed else None
            if existed and after_version != before_version:
                raise ValueError('Book artifact changed during staging')
            target_versions.append(before_version)
            if not existed and value is not None and exchange_supported:
                # A creation's placeholder is staged completely in our
                # private workspace before the journal, so a crash can never
                # leave a short file at the target name. Its identity (and
                # generation) is journaled, and the target is later published
                # with one no-overwrite rename (#1660 step 4).
                kind, nonce = 'file', _get_book_placeholder_nonce()
                evidence = _get_book_placeholder_evidence(kind, nonce)
                staged_name = f'old-{index}'
                staged_placeholders[staged_name] = evidence
                def record_creation(identity, evidence=evidence):
                    evidence['identity'] = list(identity)
                _create_book_placeholder(
                    workspace_fd, staged_name, kind, nonce,
                    on_create=record_creation)
                if not streams:
                    with _refuse_book_io(_STAGING_READ_ERROR):
                        generation = get_book_file_generation(staged_name, dir_fd=workspace_fd)
                    if generation is not None:
                        evidence['generation'] = generation
                row['target_placeholder'] = evidence
            if existed and value is None and exchange_supported:
                # A removal stages a same-type placeholder in our workspace
                # before the journal: the exchange needs a second object, and
                # recovery deletes it only by this nonce/identity. Register it
                # before writing, so a failed write is still ours to remove and
                # cannot mask the original error (#1660).
                kind = _get_book_placeholder_kind(before_version[5])
                nonce = _get_book_placeholder_nonce()
                evidence = _get_book_placeholder_evidence(kind, nonce)
                staged_name = f'old-{index}'
                staged_placeholders[staged_name] = evidence
                def record_removal(identity, evidence=evidence):
                    evidence['identity'] = list(identity)
                _create_book_placeholder(
                    workspace_fd, staged_name, kind, nonce,
                    on_create=record_removal)
                if not streams:
                    with _refuse_book_io(_STAGING_READ_ERROR):
                        generation = get_book_file_generation(staged_name, dir_fd=workspace_fd)
                    if generation is not None:
                        evidence['generation'] = generation
                row['placeholder'] = evidence
            if value is not None:
                with _refuse_book_io(_STAGING_READ_ERROR):
                    mode = stat.S_IMODE(target.stat().st_mode) if existed else 0o600
                if os.name == 'nt':
                    # A copied read-only flag blocks the next change of the new file (#3836).
                    mode |= stat.S_IWRITE
                staged_name = f'new-{index}'
                staged_path = workspace / staged_name
                def record_staged(info, staged_name=staged_name, staged_path=staged_path):
                    # CPython's Windows inode for a newly opened file may
                    # change after close. Bind failed-stage cleanup to the
                    # native file ID, then bind publication to the stable
                    # named identity only after staging succeeds below.
                    if os.name == 'nt':
                        from windows_export_staging_directory import windows_named_file_identity
                        staged_identities[staged_name] = windows_named_file_identity(staged_path)
                    else:
                        staged_identities[staged_name] = (info.st_dev, info.st_ino)
                def record_finished(info, staged_name=staged_name):
                    if os.name == 'nt' and (info.st_dev, info.st_ino) != staged_identities.get(staged_name):
                        raise ValueError('Book staging file changed after writing')
                    staged_versions[staged_name] = _book_info_version(info)
                if streams:
                    source = (value if isinstance(value, BookStateStream) else
                              BookStateStream(io.BytesIO(value), len(value), row['new_sha256']))
                    _stage_book_stream(staged_name if workspace_fd is not None else staged_path,
                                       source, mode, cancel_check, on_open=record_staged,
                                       on_finish=record_finished,
                                       directory_fd=workspace_fd)
                    if os.name == 'nt':
                        with _refuse_book_io(_STAGING_READ_ERROR):
                            info = staged_path.lstat()
                        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                                or getattr(info, 'st_file_attributes', 0)
                                & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                            raise ValueError('Unsafe Windows book staging file')
                        row['new_file_identity'] = [info.st_dev, info.st_ino]
                else:
                    if workspace_fd is not None:
                        source = BookStateStream(io.BytesIO(value), len(value), row['new_sha256'])
                        _stage_book_stream(staged_name, source, mode, None,
                                           on_open=record_staged, on_finish=record_finished,
                                           directory_fd=workspace_fd)
                    else:
                        save_adapter_publication_bytes(str(staged_path), value, mode)
                        with _refuse_book_io(_STAGING_READ_ERROR):
                            info = staged_path.lstat()
                        if os.name == 'nt':
                            from windows_export_staging_directory import windows_named_file_identity
                            staged_identities[staged_name] = windows_named_file_identity(staged_path)
                            row['new_file_identity'] = [info.st_dev, info.st_ino]
                        else:
                            staged_identities[staged_name] = (info.st_dev, info.st_ino)
                if 'new_file_identity' not in row:
                    row['new_file_identity'] = list(staged_identities[staged_name])
                with _refuse_book_io(_STAGING_READ_ERROR):
                    generation = (get_book_file_generation(staged_name, dir_fd=workspace_fd)
                                  if workspace_fd is not None else get_book_file_generation(staged_path))
                if generation is not None:
                    row['new_file_generation'] = generation
                if workspace_fd is not None or streams:
                    with _refuse_book_io(_STAGING_READ_ERROR):
                        named_version = (_book_info_version(os.stat(
                            staged_name, dir_fd=workspace_fd, follow_symlinks=False))
                            if workspace_fd is not None else _book_target_version(staged_path))
                    if named_version != staged_versions.get(staged_name):
                        raise ValueError('Book staging file changed after writing')
                else:
                    with _refuse_book_io(_STAGING_READ_ERROR):
                        staged_versions[staged_name] = _book_target_version(staged_path)
            rows.append(row)
        if streams:
            _check_stream_cancellation(cancel_check)
            verification_budget = _BookScanBudget(stream_byte_limit, MAX_FILES, cancel_check)
            # A large streamed input can take a while to stage. Do not replace
            # a destination edited during that interval, even if its book token
            # stayed the same. The normal book/task locks remain required.
            for row, target, old_version in zip(rows, targets, target_versions):
                _check_stream_cancellation(cancel_check)
                _validate_stream_target(row, target, old_version, verification_budget)
        # Every POSIX transaction that exchanges anything is v4: a replacement,
        # a removal or a creation all publish through _exchange. Only a
        # transaction that moves nothing (all rows absent, nothing written)
        # stays v3, as design 2.1 says (#1660 step 4).
        use_exchange = (exchange_supported and bool(rows) and any(
            row['existed'] or row['new_sha256'] is not None for row in rows))
        data = {'version':(_EXCHANGE_JOURNAL_VERSION if use_exchange
                           else 2 if streams else 3),
                'phase':'publishing',
                'workspace':workspace.name,
                'workspace_identity':list(workspace_identity), 'entries':rows}
        if streams:
            data['stream_limits'] = {'bytes':stream_byte_limit, 'entries':MAX_FILES}
        if parent_identities is not None:
            data['target_parent_identities'] = parent_identities
            if root_fd is None:
                data['target_parent_identity_scheme'] = WINDOWS_PARENT_SCHEME
        if root_guard is not None:
            root_guard.check()
        if before_replace is not None:
            before_replace()
        if restore_export_receipts:
            from project_scope_exports import get_saved_book_rollback_receipts
            receipts = get_saved_book_rollback_receipts(root, rows, target_versions)
            if receipts:
                data['export_rollback'] = {'receipts': receipts}
                _validate_export_rollback_evidence(data, rows)
        journal_version = _save_journal(
            root, data, create=True, root_fd=root_fd,
            on_publish_attempt=lambda: journal_publication_attempted.append(True))
        published = True
        if streams:
            move_budget = _BookScanBudget(stream_byte_limit, MAX_FILES, cancel_check)
            moved_budget = _BookScanBudget(stream_byte_limit, MAX_FILES, cancel_check)
        # Validate every staged entry before moving the first original aside.
        # Recheck each entry again immediately before its own publication.
        staged_budget = (_BookScanBudget(stream_byte_limit, MAX_FILES, cancel_check)
                         if streams else None)
        for index, row in enumerate(rows):
            _check_stream_cancellation(cancel_check)
            _validate_staged_replacement(
                row, workspace / f'new-{index}', staged_budget, cancel_check=cancel_check)
        # Every chain once before the first move, so a parent swapped before
        # publication still aborts cleanly with nothing moved (#1660).
        if parent_identities is not None:
            _require_transaction_parent_identities(
                root, names, parent_identities, root_fd=root_fd, cancel_check=cancel_check)
        for index, (row, target) in enumerate(zip(rows, targets)):
            if before_replace is not None:
                before_replace()
            # Then only this row's own chain around its move (#1660), keeping
            # the loop linear: _validate_names refuses any target that is an
            # ancestor of another, so moving one target cannot change another's
            # chain; _move also re-verifies this row's chain at rename time;
            # and every chain is rechecked once more before the commit point.
            if parent_identities is not None:
                _require_transaction_parent_identities(
                    root, [names[index]], [parent_identities[index]], root_fd=root_fd,
                    cancel_check=cancel_check)
            if streams:
                _check_stream_cancellation(cancel_check)
                _validate_stream_target(row, target, target_versions[index], move_budget)
            current_root, current_identity = _direct_book_root(root)
            if current_identity != root_identity or current_root != root:
                raise ValueError('Book root changed before publication')
            _validate_staged_replacement(
                row, workspace / f'new-{index}',
                _BookScanBudget(stream_byte_limit, MAX_FILES, cancel_check) if streams else None,
                cancel_check=cancel_check)
            if use_exchange:
                publication_started = True
                target_parent = (parent_identities[index]
                                 if parent_identities is not None else None)
                if row['existed'] and row['new_sha256'] is None:
                    # Removal: T=O, old-i=P -> T=P, old-i=O. The workspace
                    # placeholder (same type as the target) is the second
                    # object the exchange needs; then only our proven nonce at
                    # T is deleted, and the name settles as absent.
                    slot = workspace / f'old-{index}'
                    _exchange(target, slot, anchor=root, anchor_identity=root_identity,
                              source_parent_identity=target_parent,
                              destination_parent_identity=workspace_identity,
                              expect_source=_expect_book_original(row),
                              expect_destination=_expect_book_placeholder(row, 'placeholder'))
                    slot_version = _book_target_version(slot)
                    try:
                        if streams:
                            _validate_moved_stream_original(
                                row, slot, target_versions[index], moved_budget)
                        else:
                            _validate_moved_byte_original(
                                row, slot, target_versions[index], cancel_check=cancel_check)
                    except BaseException:
                        # The swap succeeded but the original moved out of the
                        # target no longer matches (an edit through an open
                        # descriptor). Undo our own swap, then abort.
                        with contextlib.suppress(BaseException):
                            _undo_book_exchange(
                                root, root_identity, row, target, slot,
                                target_parent_identity=target_parent,
                                workspace_identity=workspace_identity,
                                target_kind='placeholder')
                        raise
                    _delete_book_placeholder_at(
                        root, target, slot, row['placeholder'],
                        anchor_identity=root_identity,
                        target_parent_identity=target_parent)
                    if os.path.lexists(target):
                        raise ValueError(
                            'Book removal did not settle at an absent target')
                elif not row['existed'] and row['new_sha256'] is not None:
                    # Creation: the complete placeholder already sits in our
                    # workspace (old-i), journaled by nonce and identity. One
                    # anchored no-overwrite rename publishes it at T; a writer
                    # who created T first fails it before anything moved, and
                    # only then does the exchange install the replacement.
                    slot = workspace / f'new-{index}'
                    staging = workspace / f'old-{index}'
                    evidence = row['target_placeholder']
                    _create_book_placeholder_at(
                        root, target, staging, evidence,
                        anchor_identity=root_identity,
                        workspace_identity=workspace_identity,
                        target_parent_identity=target_parent)
                    _exchange(slot, target, anchor=root, anchor_identity=root_identity,
                              source_parent_identity=workspace_identity,
                              destination_parent_identity=target_parent,
                              expect_source=_expect_book_replacement(row),
                              expect_destination=_expect_book_placeholder(
                                  row, 'target_placeholder'))
                    try:
                        _validate_exchange_target(
                            row, target, limits=data.get('stream_limits'),
                            budget=(moved_budget if streams else None),
                            cancel_check=cancel_check, expected='replacement')
                        if _read_book_placeholder(evidence, path=slot) is None:
                            raise ValueError(
                                'Book placeholder changed during publication; '
                                'recovery evidence was preserved')
                    except BaseException:
                        with contextlib.suppress(BaseException):
                            _undo_book_exchange(
                                root, root_identity, row, target, slot,
                                target_parent_identity=target_parent,
                                workspace_identity=workspace_identity,
                                target_kind='replacement',
                                slot_kind='target_placeholder')
                        raise
                elif row['new_sha256'] is not None:
                    # One exchange is the backup and the publication for this
                    # row: T=O, new-i=N -> T=N, new-i=O. The target is never
                    # absent.
                    slot = workspace / f'new-{index}'
                    _exchange(target, slot, anchor=root, anchor_identity=root_identity,
                              source_parent_identity=target_parent,
                              destination_parent_identity=workspace_identity,
                              expect_source=_expect_book_original(row),
                              expect_destination=_expect_book_replacement(row))
                    slot_version = _book_target_version(slot)
                    try:
                        if streams:
                            _validate_moved_stream_original(
                                row, slot, target_versions[index], moved_budget)
                        else:
                            _validate_moved_byte_original(
                                row, slot, target_versions[index], cancel_check=cancel_check)
                    except BaseException:
                        # The swap succeeded but the original no longer matches
                        # (an edit through an open descriptor). Undo our own swap
                        # with the observation just taken, then let the abort path
                        # handle the restored object; never continue as committed.
                        with contextlib.suppress(BaseException):
                            _undo_book_exchange(
                                root, root_identity, row, target, slot,
                                target_parent_identity=target_parent,
                                workspace_identity=workspace_identity,
                                target_kind='replacement',
                                slot_expectation=_expect_observed_book_object(slot_version))
                        raise
                if parent_identities is not None:
                    _require_transaction_parent_identities(
                        root, [names[index]], [parent_identities[index]], root_fd=root_fd,
                        cancel_check=cancel_check)
                continue
            if row['existed']:
                publication_started = True
                original = workspace / f'old-{index}'
                if streams:
                    _move(target, original, exclusive=True, anchor=root,
                          anchor_identity=root_identity, root_guard=root_guard,
                          source_parent_identity=parent_identities[index] if parent_identities is not None else None,
                          destination_parent_identity=workspace_identity,
                          expected_source_identity=row.get('old_file_identity'),
                          expected_source_generation=row.get('old_file_generation'))
                else:
                    _move(target, original, exclusive=True, anchor=root,
                          anchor_identity=root_identity, root_guard=root_guard,
                          source_parent_identity=parent_identities[index] if parent_identities is not None else None,
                          destination_parent_identity=workspace_identity,
                          expected_source_identity=row.get('old_file_identity'),
                          expected_source_generation=row.get('old_file_generation'))
                if streams:
                    _validate_moved_stream_original(row, original, target_versions[index], moved_budget)
                else:
                    # Preserve an intervening edit in the transaction workspace.
                    # Recovery must not treat that changed backup as ours to
                    # discard or silently overwrite it with the staged result.
                    _validate_moved_byte_original(
                        row, original, target_versions[index], cancel_check=cancel_check)
            staged = workspace / f'new-{index}'
            if os.path.lexists(staged):
                publication_started = True
                if streams:
                    _move(staged, target, exclusive=True, anchor=root,
                          anchor_identity=root_identity, root_guard=root_guard,
                          source_parent_identity=workspace_identity,
                          destination_parent_identity=parent_identities[index] if parent_identities is not None else None,
                          expected_source_identity=row.get('new_file_identity'),
                          expected_source_generation=row.get('new_file_generation'))
                else:
                    # A writer may create the destination after its original
                    # was backed up. Never replace that new file silently.
                    _move(staged, target, exclusive=True, anchor=root,
                          anchor_identity=root_identity, root_guard=root_guard,
                          source_parent_identity=workspace_identity,
                          destination_parent_identity=parent_identities[index] if parent_identities is not None else None,
                          expected_source_identity=row.get('new_file_identity'),
                          expected_source_generation=row.get('new_file_generation'))
            if parent_identities is not None:
                _require_transaction_parent_identities(
                    root, [names[index]], [parent_identities[index]], root_fd=root_fd,
                    cancel_check=cancel_check)
        if streams:
            _verify_committed_stream_targets(rows, targets,
                _BookScanBudget(stream_byte_limit, MAX_FILES, cancel_check))
            backup_budget = _BookScanBudget(stream_byte_limit, MAX_FILES, cancel_check)
            for index, row in enumerate(rows):
                _check_stream_cancellation(cancel_check)
                if row['existed']:
                    backup = workspace / _get_book_backup_slot(row, index, use_exchange)
                    _validate_moved_stream_original(row, backup,
                                                    target_versions[index], backup_budget)
        else:
            # Recheck backups before committing. This catches edits made through
            # previously opened descriptors after the move; it cannot exclude
            # a non-cooperating writer after the final check.
            for index, row in enumerate(rows):
                if row['existed']:
                    backup = workspace / _get_book_backup_slot(row, index, use_exchange)
                    _validate_moved_byte_original(
                        row, backup, target_versions[index],
                        cancel_check=cancel_check)
            _validate_byte_cleanup_targets(
                rows, targets, 'committed', cancel_check=cancel_check)
        if parent_identities is not None:
            # Every chain once more before commit. A cancel arriving here rolls
            # the fully moved transaction back rather than committing it: the
            # journal is still "publishing", so the rollback is valid.
            _require_transaction_parent_identities(
                root, names, parent_identities, root_fd=root_fd, cancel_check=cancel_check)
        if before_replace is not None:
            # Last rollback point: revalidate the confined source immediately
            # before the committed journal makes this publication durable. An
            # edit in the final validation window must restore every target,
            # not publish new bytes and remove the old chunks.
            before_replace()
        data['phase'] = 'committed'
        if root_guard is not None:
            root_guard.check()
        def validate_commit():
            if before_replace is not None:
                before_replace()
            if before_commit is not None:
                before_commit()
        journal_version = _save_journal(root, data, expected_version=journal_version,
                                        root_fd=root_fd,
                                        protect_commit=on_commit is not None,
                                        dispatch_claim=dispatch_claim,
                                        on_publish_attempt=validate_commit if before_commit is not None else before_replace)
        committed = True
        if on_commit is not None:
            on_commit()
        if dispatch_claim is not None:
            return
        # Publication is durable at this point.  Finish validation and cleanup
        # without surfacing a late cancellation for data that was committed.
        if streams:
            _verify_committed_stream_targets(rows, targets,
                _BookScanBudget(stream_byte_limit, MAX_FILES, None))
        elif use_exchange:
            # The rotated slot holds the original; cleanup validates that
            # slot by identity and digest before deleting it.
            _validate_byte_cleanup_targets(
                rows, targets, 'committed', cancel_check=None)
        else:
            _validate_committed_byte_backups(workspace, rows, targets)
        release_root_guard()
        _finish_transaction(root, workspace,
                            journal_version=journal_version,
                            stream_data=data if streams else None,
                            byte_data=data if not streams else None,
                            targets=targets if not streams else None)
    except BaseException as original_error:
        if isinstance(original_error, BookJournalPublicationUncertain):
            raise
        if published:
            if not publication_started:
                release_root_guard()
                if streams:
                    # No target move began.  Finish removing untouched staging and
                    # the published journal even when the triggering cancellation
                    # is sticky; aborting this cleanup leaves stale recovery state.
                    try:
                        _delete_unpublished_book_placeholders(
                            workspace, workspace_identity,
                            _get_staged_book_placeholders(data['entries']),
                            parent_fd=root_fd)
                        journal_version = _retire_unpublished_journal(
                            root, data, journal_version, root_fd)
                        _finish_transaction(root, workspace, journal_version=journal_version,
                                            stream_data=data)
                    except (OSError, ValueError) as cleanup_error:
                        # Cleanup refusal is critical, but retain the operation
                        # failure as its explicit cause rather than relying on
                        # an implicit context that can be suppressed upstream.
                        raise cleanup_error from original_error
                else:
                    try:
                        _delete_unpublished_book_placeholders(
                            workspace, workspace_identity,
                            _get_staged_book_placeholders(data['entries']),
                            parent_fd=root_fd)
                        journal_version = _retire_unpublished_journal(
                            root, data, journal_version, root_fd, targets)
                        _cleanup_unpublished_stream_workspace(
                            workspace, workspace_identity, staged_identities, parent_fd=root_fd,
                            staged_versions=staged_versions, require_stage_versions=streams)
                        _unlink_owned_book_journal(root, journal_version, root_fd=root_fd)
                    except (OSError, ValueError) as cleanup_error:
                        # A cleanup refusal leaves published recovery evidence
                        # behind and must not be hidden by the triggering error.
                        raise cleanup_error from original_error
            else:
                release_root_guard()
                try:
                    # A published transaction that began moving targets must be
                    # recovered despite the sticky cancellation that triggered
                    # this handler; leaving it half-restored is less safe.
                    recover_book_state_locked(
                        data_dir, expected_root=root, expected_root_identity=root_identity)
                except BaseException as recovery_error:
                    # Recovery failure is a critical new fact and stays
                    # primary (type preserved); the original trigger is
                    # explicitly chained, consistent with cleanup_error
                    # handling below. Successful rollback is unchanged.
                    raise recovery_error from original_error
                if (committed and isinstance(original_error, OSError)
                        and on_recovered_commit_error is not None):
                    on_recovered_commit_error(original_error)
                    return
        elif not journal_publication_attempted and (root_fd is not None or os.path.lexists(workspace)):
            try:
                _delete_unpublished_book_placeholders(
                    workspace, workspace_identity, staged_placeholders, parent_fd=root_fd)
                _cleanup_unpublished_stream_workspace(
                    workspace, workspace_identity, staged_identities,
                    parent_fd=root_fd, staged_versions=staged_versions,
                    require_stage_versions=streams)
            except (OSError, ValueError) as cleanup_error:
                # Keep the safety refusal as the primary error while making
                # the staging failure explicit; the workspace is retained.
                raise cleanup_error from original_error
        raise
    finally:
        if workspace_fd is not None:
            os.close(workspace_fd)
        if root_fd is not None:
            os.close(root_fd)
        release_root_guard()



def _reject_snapshot_json_constant(_token):
    raise ValueError("Book snapshot JSON contains a non-finite number")


def _parse_finite_snapshot_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("Book snapshot JSON contains a non-finite number")
    return value


def _loads_snapshot_json(raw, *, label):
    """Parse one snapshot JSON document with finite-number and depth bounds."""
    def _unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label} JSON contains duplicate keys")
            result[key] = value
        return result
    try:
        parsed = loads_bounded(
            raw,
            object_pairs_hook=_unique_pairs,
            parse_constant=_reject_snapshot_json_constant,
            parse_float=_parse_finite_snapshot_float,
        )
    except (JSONDepthError, RecursionError) as error:
        raise JSONDepthError(f"{label} JSON is too deeply nested") from error
    return parsed


def _read_book_snapshot_bytes(path, *, limit, required=False, label="Book snapshot file"):
    """Read one bounded regular snapshot file without following symlinks."""
    info = _get_book_path_info(path, follow_symlinks=False)
    if info is None:
        if required:
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))
        return None
    reparse = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)
    if (stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode)
            or (reparse and getattr(info, 'st_file_attributes', 0) & reparse)):
        raise ValueError(f"{label} must be a regular file")
    if info.st_size > limit:
        raise ValueError(f"{label} exceeds its size limit")
    before = _book_info_version(info)
    flags = (os.O_RDONLY | getattr(os, 'O_BINARY', 0)
             | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.EISDIR,
                           getattr(errno, 'EMLINK', -1), getattr(errno, 'ENXIO', -1)):
            raise ValueError(f"{label} must be a regular file") from error
        if error.errno == errno.ENOENT and not required:
            return None
        raise
    try:
        stream = os.fdopen(descriptor, 'rb')
        descriptor = None
        with stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode):
                raise ValueError(f"{label} must be a regular file")
            if opened.st_size > limit:
                raise ValueError(f"{label} exceeds its size limit")
            if _book_info_version(opened) != before:
                raise ValueError(f"{label} changed while opening")
            chunks = []
            remaining = limit + 1
            while remaining > 0:
                chunk = stream.read(min(remaining, 1024 * 1024))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            raw = b''.join(chunks)
            if len(raw) > limit:
                raise ValueError(f"{label} exceeds its size limit")
            after = os.fstat(stream.fileno())
            if len(raw) != opened.st_size or _book_info_version(after) != before:
                raise ValueError(f"{label} changed while reading")
            return raw
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _validate_book_identity_fields(state):
    """Validate consumed book-identity fields on read without coercing types."""
    active_book_id = state.get("active_book_id")
    if active_book_id is not None and not isinstance(active_book_id, str):
        raise ValueError("Book state active_book_id must be a string")
    book_generation = state.get("book_generation")
    if type(book_generation) is bool or (
            isinstance(book_generation, float) and not math.isfinite(book_generation)):
        raise ValueError("Book state book_generation must be valid")
    return active_book_id, book_generation


def get_book_operation_identity(data_dir, *, state=None):
    """Read the selected book generation independently of edits within the book."""
    root, _identity = _direct_book_root(data_dir)
    if state is None:
        from project_scope_files import capture_scope_file
        proof, raw = capture_scope_file(root, 'state.json',
            limit=MAX_BOOK_SNAPSHOT_STATE_BYTES, include_bytes=True)
        state = _loads_snapshot_json(raw, label="Book state") if proof['exists'] else {}
    if not isinstance(state, dict):
        raise ValueError("Invalid book identity")
    active_book_id, book_generation = _validate_book_identity_fields(state)
    return [str(root), active_book_id, book_generation]


def get_book_operation_token(data_dir, *, state=None):
    """Identify the current selection using the editor's existing identity digest."""
    return get_snapshot_digest(get_book_operation_identity(data_dir, state=state))


def get_book_snapshot(data_dir, allow_missing_script=False, include_voices=True, include_script=True):
    """Read immutable persona inputs; caller holds the book-operation lock.

    ``include_script=False`` is an identity-only read: the Script is never
    opened, so ``script_bytes`` and ``script_sha256`` are ``None``. Such a
    snapshot is for ``book_id``/``identity`` only and must not be compared
    with a full snapshot or passed to ``get_book_snapshot_token``, where
    ``None`` would mean a genuinely missing Script.
    """
    root = Path(data_dir)
    state_raw = _read_book_snapshot_bytes(
        root / "state.json",
        limit=MAX_BOOK_SNAPSHOT_STATE_BYTES,
        required=False,
        label="Book state",
    )
    state = _loads_snapshot_json(state_raw, label="Book state") if state_raw is not None else {}
    script_bytes = (
        _read_book_snapshot_bytes(
            root / "annotated_script.json",
            limit=MAX_BOOK_SNAPSHOT_SCRIPT_BYTES,
            required=not allow_missing_script,
            label="Active script",
        )
        if include_script else None
    )
    voice_raw = (
        _read_book_snapshot_bytes(
            root / "voice_config.json",
            limit=MAX_BOOK_SNAPSHOT_VOICE_BYTES,
            required=False,
            label="Voice configuration",
        )
        if include_voices else None
    )
    voices = _loads_snapshot_json(voice_raw, label="Voice configuration") if voice_raw is not None else {}
    if not isinstance(state, dict) or not isinstance(voices, dict):
        raise ValueError("Book state and voices must be objects")
    _active_book_id, _ = _validate_book_identity_fields(state)
    identity = {key:state.get(key) for key in ("active_book_id", "input_file_path", "book_generation")}
    # Narrow consumed-path validation only: the Path fallback below
    # consumes input_file_path solely when no active_book_id is present.
    # A malformed (non-string) spelling there is corrupt state data
    # (clear ValueError), never an unmapped TypeError; str/None/missing
    # fallbacks and all other state metadata are preserved untouched.
    _input_file_path = state.get("input_file_path")
    if not _active_book_id and _input_file_path is not None and not isinstance(_input_file_path, str):
        raise ValueError("Book state input_file_path must be a string")
    book_id = _active_book_id or Path(_input_file_path or "").stem or "active_book"
    return {"identity":identity, "book_id":book_id, "script_bytes":script_bytes,
            "script_sha256":hashlib.sha256(script_bytes).hexdigest() if script_bytes is not None else None, "voices":voices}


def require_book_snapshot_current(data_dir, snapshot):
    """Reject publication into a changed book; caller holds its operation lock."""
    current = get_book_snapshot(data_dir)
    if current["identity"] != snapshot["identity"] or current["script_sha256"] != snapshot["script_sha256"]:
        raise ValueError("Active book changed during persona generation; generated voices were not published")



def _selection_source_digest(path, data_dir):
    """Content digest of a selected source through the confined capture seam."""
    from script_selection_binding import _source_digest
    try:
        return _source_digest(path, owning_root=data_dir)
    except ValueError:
        return _source_digest(path)


@lru_cache(maxsize=128)
def _warn_missing_saved_binding(path_digest, script_digest):
    """Warn once per recent saved copy. Never cache the admission decision."""
    logger.warning('Saved book origin not used (missing_binding); starting a new book')


def _is_saved_book_deleted(saved_path):
    """Only a complete deletion in a still-present library explains a missing script."""
    from routers.scripts_library import _get_saved_book_companions

    library_dir = os.path.dirname(saved_path)
    try:
        st_before = os.lstat(library_dir)
        if not stat.S_ISDIR(st_before.st_mode):
            return False
        entry_names = os.listdir(library_dir)
        companions = _get_saved_book_companions(saved_path)
        shard_prefixes = tuple(os.path.basename(path) + '.parts-' for path in companions)
        for name in entry_names:
            for prefix in shard_prefixes:
                if name.startswith(prefix) and re.fullmatch(r'[0-9a-f]{32}', name[len(prefix):]):
                    return False
        for path in (saved_path, *companions):
            try:
                os.lstat(path)
            except FileNotFoundError:
                continue
            return False  # Even a dangling link is evidence of a partial deletion.
        st_after = os.lstat(library_dir)
        if (not stat.S_ISDIR(st_after.st_mode)
                or st_after.st_dev != st_before.st_dev
                or st_after.st_ino != st_before.st_ino):
            return False
    except (OSError, ValueError):
        return False
    return True


def _saved_book_origin_digest_locked(data_dir, saved_books_root, previous_path,
                                     previous_digest, new_digest):
    """Verified origin digest of the saved book the active script was loaded from.

    Loading a saved book makes its own library copy the active source, so the
    active binding's digest names that copy rather than the text the book was
    generated from. ``resolve_saved_book_origin`` is the one place that walks a
    saved binding chain: it confines every hop to the saved-book library, checks
    each binding against the script bytes it describes and refuses cycles,
    missing or changed sources with a structured code. Its origin counts as this
    book only when it is exactly the incoming source and hop 0 is still the
    exact bytes the active book was loaded from.

    ``resolve_saved_book_reattachment`` is the one check this route shares with
    the retained-EPUB recovery text (#2355), so the advice that text gives is
    exactly this route's decision. The terminal source file itself is optional:
    the only digest trusted without it is the one the saved binding recorded, and
    the caller still requires that recorded digest to equal the incoming file's
    digest. A terminal file that is present with different bytes is still refused
    as ``changed_source``.

    Callers hold the book/state/chunks locks; the resolver takes none. Every
    refusal falls back to the normal new-book path. Repeated missing-binding
    warnings are suppressed for the same saved copy.
    """
    if (not isinstance(saved_books_root, str) or not saved_books_root
            or not isinstance(previous_path, str) or not previous_path):
        return None
    from script_selection_binding import (SavedSourceResolutionError,
                                          validate_saved_book_member,
                                          resolve_saved_book_reattachment)
    try:
        validate_saved_book_member(data_dir, previous_path,
                                   saved_books_root=saved_books_root)
    except SavedSourceResolutionError:
        # An alias can fail admission even when the selection names a saved
        # script. Ordinary uploads select extracted prose, never script JSON.
        previous_is_saved_book = Path(previous_path).suffix.lower() == '.json'
    else:
        previous_is_saved_book = True
    try:
        # One shared check with the retained-EPUB recovery text (#2355): a
        # refusal code or verified origin here is exactly what the message
        # builder reports, so its advice matches this route.
        origin = resolve_saved_book_reattachment(
            data_dir, previous_path, saved_books_root=saved_books_root,
            expected_script_sha256=previous_digest)
    except SavedSourceResolutionError as error:
        if error.code == 'missing_binding':
            _warn_missing_saved_binding(hashlib.sha256(os.fsencode(previous_path)).digest(),
                                        previous_digest)
            return None
        # A missing script can also mean a partial deletion or a lost parent.
        # Only the complete removal of the loaded copy is routine (#3290).
        expected_upload = error.code == 'outside_library' and not previous_is_saved_book
        deleted_book = error.code == 'missing_source' and _is_saved_book_deleted(previous_path)
        level = logging.INFO if expected_upload or deleted_book else logging.WARNING
        logger.log(level, 'Saved book origin not used (%s); starting a new book',
                   error.code)
        return None
    if origin['source_sha256'] != new_digest:
        if origin['source_path'] is None:
            # Only a path hash remains. The lost file could be a parent script.
            logger.info('Saved book origin not used (missing_source); incoming bytes differ')
        return None
    return origin['source_sha256']


def _published_binding_for_selection_locked(data_dir, state, previous_token, previous_path,
                                            new_path, new_digest, new_token, *,
                                            saved_books_root=None):
    """Return (rebound binding bytes, matched source digest) or (None, digest).

    Called with the book/state/chunks locks held, before the pending flag is
    set. A verified published binding for byte-identical source is rebound to
    the new generation in the same transaction; the published script itself is
    unchanged. A loaded saved book keeps its origin digest in its saved binding,
    so re-selecting the byte-identical source it came from is that same book,
    not a new one; the chain is resolved only by
    ``script_selection_binding.resolve_saved_book_origin``. Anything unreadable
    or inconsistent yields no rebind, so the normal pending-selection path stays
    authoritative.
    """
    from script_selection_binding import (BINDING_NAME, MAX_BINDING_BYTES,
        is_script_selection_pending, parse_script_binding, make_script_selection_binding,
        _require_rebind_selection, _read_published_script_for_rebind, carry_scope_cut_evidence)
    from project_scope_files import capture_scope_file
    previous_digest = None
    if is_script_selection_pending(state):
        return None, None
    proof, raw = capture_scope_file(data_dir, BINDING_NAME,
                                    limit=MAX_BINDING_BYTES, include_bytes=True)
    if raw is None:
        return None, None
    try:
        binding = parse_script_binding(raw)
        previous_digest = binding['source_sha256']
        if not isinstance(new_digest, str):
            return None, previous_digest
        if new_digest != previous_digest:
            origin = _saved_book_origin_digest_locked(
                data_dir, saved_books_root, previous_path, previous_digest, new_digest)
            if origin is None:
                return None, previous_digest
        # Recovery guidance checks the same selection and publication proof.
        _require_rebind_selection(binding, previous_token, previous_path)
        script_bytes = _read_published_script_for_rebind(data_dir, binding)
        rebound = make_script_selection_binding(new_token, new_digest, script_bytes,
                                                 source_path=new_path)
        rebound = carry_scope_cut_evidence(raw, rebound)
        return (json.dumps(rebound, sort_keys=True, separators=(',', ':')).encode('utf-8'),
                new_digest)

    except (ValueError, RecursionError):
        # A validation failure leaves the pending-selection path authoritative;
        # an unexpected I/O error (e.g. EIO reading the script) must propagate
        # with the book state still unchanged so a retry can rebind cleanly.
        return None, previous_digest


def _backfill_legacy_snapshot_uids(snapshot_bytes):
    """Give verified UID-less legacy rows the native stable UIDs, keeping progress.

    Returns None for anything that is not a plain list of objects, so the caller
    still retires unreadable evidence instead of publishing a derived guess.
    """
    from chunk_status_journal import _decode_json, _ensure_supported_depth
    from take_retention import get_retained_book_bytes
    try:
        rows = _decode_json(snapshot_bytes, "snapshot")
        _ensure_supported_depth(rows, "snapshot")
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            return None
        from project import _new_chunk_uid
        seen = set()
        for row in rows:
            uid = row.get("uid")
            if not isinstance(uid, str) or not uid:
                uid = _new_chunk_uid()
                row["uid"] = uid
            if uid in seen:
                return None
            seen.add(uid)
        get_retained_book_bytes(rows)
        return rows
    except (ValueError, OSError, RecursionError):
        return None


def _plan_selection_chunk_snapshot_locked(data_dir, previous_identity, same_bytes,
                                          *, verified=False, retired_rows_out=None):
    """Reconcile the chunk journal with the generation a selection publishes.

    Caller holds the book state lock, the state file lock and the chunks file
    lock. Both files are read through the confined, nonblocking, descriptor
    verified capture seam: a FIFO, alias or unexpected I/O error refuses the
    selection (releasing every lock) instead of deleting valid progress. Only
    byte-identical source replays a coherent journal into the new snapshot,
    retaining the exact original snapshot and torn journal together as evidence;
    a foreign, stale or unreadable pair is retired with BOTH raw files retained
    under one suffix so the pair can be replayed later. Returns (replacements,
    removals) relative to data_dir for the enclosing book transaction.
    """
    from chunk_status_journal import ChunkStatusJournal, get_chunk_status_journal_path
    from project_scope_files import capture_scope_file
    chunks_name = "chunks.json"
    journal_name = os.path.basename(get_chunk_status_journal_path(Path(data_dir) / chunks_name))
    snapshot_proof, snapshot_bytes = capture_scope_file(
        data_dir, chunks_name, limit=512 * 1024**2, include_bytes=True)
    journal_proof, journal_bytes = capture_scope_file(
        data_dir, journal_name, limit=512 * 1024**2, include_bytes=True)
    snapshot_bytes = snapshot_bytes if snapshot_proof['exists'] else None
    journal_bytes = journal_bytes if journal_proof['exists'] else None
    rows = None
    if snapshot_bytes is not None:
        try:
            rows = ChunkStatusJournal(Path(data_dir) / chunks_name, previous_identity).get_rows_from_bytes(
                snapshot_bytes, journal_bytes)
        except (ValueError, OSError, RecursionError):
            rows = None
    if (rows is None and verified and same_bytes and journal_bytes is None
            and snapshot_bytes is not None):
        # A standalone legacy snapshot with no UIDs cannot pass native journal
        # validation, but verified byte-identical source still earns the same
        # stable-UID backfill the loader applies - without losing done/audio.
        rows = _backfill_legacy_snapshot_uids(snapshot_bytes)
    torn = False
    if journal_bytes is not None:
        complete = journal_bytes[:journal_bytes.rfind(b"\n") + 1]
        torn = complete != journal_bytes
    if rows is not None and same_bytes:
        replacements = {chunks_name: json.dumps(
            rows, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")}
        removals = [journal_name]
        if torn:
            # Keep the exact original pair together under one suffix: the
            # replayed rows above are a derived copy, not the evidence.
            suffix = ".torn-" + uuid.uuid4().hex
            replacements[chunks_name + suffix] = snapshot_bytes
            replacements[journal_name + suffix] = journal_bytes
        return replacements, removals
    # Deliberate retirement: keep whatever raw files are available together,
    # using one suffix so a recovery reader can replay the retained pair.
    if retired_rows_out is not None:
        retired_candidates = rows
        if retired_candidates is None and snapshot_bytes is not None:
            try:
                retired_candidates = _backfill_legacy_snapshot_uids(snapshot_bytes)
            except (ValueError, OSError, RecursionError):
                retired_candidates = None
        if retired_candidates:
            retired_rows_out.extend(retired_candidates)
    suffix = (".torn-" if torn else ".stale-") + uuid.uuid4().hex
    replacements, removals = {}, []
    if snapshot_bytes is not None:
        replacements[chunks_name + suffix] = snapshot_bytes
        removals.append(chunks_name)
    if journal_bytes is not None:
        replacements[journal_name + suffix] = journal_bytes
        removals.append(journal_name)
    return replacements, removals


def is_unchanged_input_selection(state, input_path, book_id, book_token, source_sha256):
    """Whether selecting `input_path` as `book_id` repeats the current selection (#2760).

    Decided from recorded facts only: the selected path and book id, and the
    selection the current book generation's script run recorded, which holds
    the path, the content digest and the book token. `source_sha256` is the
    digest read now. Without a recorded run there is no recorded digest, and a
    source-scope selection is a different selection, so both answer False.
    """
    return (isinstance(input_path, str) and isinstance(source_sha256, str)
            and input_path == state.get('input_file_path')
            and book_id == state.get('active_book_id')
            and '_source_scope' not in state
            and state.get('script_generation_selection') == {
                'book_token': book_token, 'source_path': input_path,
                'source_sha256': source_sha256})


def apply_book_input_selection(data_dir, input_path, book_id, *, timeout=10, before_publication=None,
                               saved_books_root=None):
    """Select an input under the same book-operation contract as load/jobs.

    `before_publication` notifies an upload owner after validation and before
    the first write. After that handoff, errors may have an unknown commit
    outcome; uploaded source/provenance must remain available for recovery.
    `saved_books_root` is the saved-book library: a loaded saved script names
    that copy as its source, but its saved binding still records the text it
    was generated from, so a byte-identical re-selection is the same book.
    """
    from sound_design_registry import ACTIVE_CUES
    from sound_design_renditions import ACTIVE_RENDITIONS, capture_sound_design_companions
    from chunk_status_journal import get_chunk_status_journal_path
    from script_selection_binding import (BINDING_NAME, _read_selection_state,
        MAX_SELECTION_STATE_BYTES)
    with ensure_book_state(data_dir, timeout=timeout) as root:
        data_dir = root
        state_path = Path(data_dir) / "state.json"
        chunks_path = Path(data_dir) / "chunks.json"
        # lexists() swallows lstat I/O failures as absence. Use the same confined
        # lookup as the readers so an EIO aborts before any progress changes.
        from project_scope_files import _confined_absent
        journal_exists = not _confined_absent(
            Path(get_chunk_status_journal_path(chunks_path)))
        snapshot_exists = not _confined_absent(chunks_path)
        with file_lock(str(state_path)):
            state = _read_selection_state(data_dir, required=False)
            if input_path is None:
                input_path = state.get("input_file_path")
            previous_book_id = state.get('active_book_id')
            previous_path = state.get("input_file_path")
            previous_identity = {"active_book_id": previous_book_id,
                                 "book_generation": state.get("book_generation")}
            previous_token = get_book_operation_token(data_dir, state=state)
            try:
                previous_book_label = get_book_operation_identity(data_dir, state=state)[1] or ""
            except (OSError, ValueError):
                previous_book_label = ""
            new_digest = None
            try:
                new_digest = _selection_source_digest(input_path, data_dir)
            except ValueError:
                # An unavailable or non-file source is already an ordinary
                # pending-selection case; unexpected I/O must propagate with
                # the book state unchanged so a retry can rebind cleanly.
                pass
            if is_unchanged_input_selection(state, input_path, book_id, previous_token, new_digest):
                # #2760: selecting the run's own file again, with the same
                # bytes and book, changes nothing. Keep the book generation so
                # saved progress stays resumable; write nothing.
                if before_publication is not None:
                    before_publication()
                return previous_token
            state.update(input_file_path=input_path, active_book_id=book_id,
                         book_generation=uuid.uuid4().hex)
            new_token = get_book_operation_token(data_dir, state=state)
            # Re-uploading byte-identical source is not a new book. Rebind the
            # verified published script (and keep its chunk progress) in the
            # same transaction; changed bytes under any name start a new book.
            rebound_binding, previous_digest = _published_binding_for_selection_locked(
                data_dir, state, previous_token, previous_path, str(input_path),
                new_digest, new_token, saved_books_root=saved_books_root)
            same_bytes = (new_digest is not None and new_digest == previous_digest)
            if rebound_binding is not None:
                state.pop('script_selection_pending', None)
            else:
                state['script_selection_pending'] = True
                from speech_numbers import STATE_KEY as date_order_key
                state.pop(date_order_key, None)        # a new book starts on auto (#1546)
                from bracket_roles import BRACKET_ROLES_KEY, MODEL_SYSTEM_KEY
                state.pop(BRACKET_ROLES_KEY, None)     # and reads brackets as narration (#2808)
                state.pop(MODEL_SYSTEM_KEY, None)
            from project_scope_exports import (PUBLICATIONS_FILE,
                get_compacted_publication_receipts, get_scope_export_inventory,
                read_publication_receipts, serialize_publication_receipts)
            records, ledger_raw = read_publication_receipts(data_dir, include_bytes=True)
            receipt_bytes = None
            if same_bytes and rebound_binding is not None:
                scope = state.get('_source_scope')
                previous_scope_token = (get_snapshot_digest(scope)
                                        if scope is not None else None)
                rebound = {}
                for name, receipt in records.items():
                    if (receipt['book_token'] == previous_token
                            and receipt.get('scope_token') == previous_scope_token):
                        rebound[name] = {**receipt, 'book_token': new_token}
                    else:
                        rebound[name] = receipt
                if rebound:
                    receipt_bytes = serialize_publication_receipts(rebound)
            else:
                state.pop('_source_scope', None)
                state['_source_scope_exports'] = get_scope_export_inventory(data_dir)
                if ledger_raw is not None:
                    receipt_bytes = get_compacted_publication_receipts(records, new_token, None)
            # An explicit input selection starts a new book context, except a
            # same-book rebind of the published script, which keeps the book's
            # companions. Validate optional old metadata before clearing it in
            # the same transaction; malformed/recoverable files must not
            # disappear on a failed switch. Identical bytes under another name
            # change the book id, so its companions still belong to the old one.
            companions = [name for name in (ACTIVE_CUES, ACTIVE_RENDITIONS)
                          if os.path.lexists(Path(data_dir) / name)]
            keep_companions = (rebound_binding is not None
                               and book_id == previous_book_id)
            if companions:
                capture_sound_design_companions(data_dir, ACTIVE_CUES, ACTIVE_RENDITIONS,
                                                expected_book_id=previous_book_id)
            if is_json_depth_exceeded(state):
                raise ValueError("Selected book state is too deeply nested")
            state_bytes = json.dumps(state, ensure_ascii=False, indent=2).encode("utf-8")
            if len(state_bytes) > MAX_SELECTION_STATE_BYTES:
                raise ValueError("Selected book state is too large to read back; "
                                 "existing book files were preserved")
            def publish(chunk_replacements, chunk_removals, retired_rows=None):
                replacements = dict(chunk_replacements)
                if rebound_binding is not None:
                    replacements[BINDING_NAME] = rebound_binding
                if receipt_bytes is not None:
                    replacements[PUBLICATIONS_FILE] = receipt_bytes
                removals = ([] if keep_companions else list(companions)) + list(chunk_removals)
                from audio_take_history import preserve_retired_takes
                with preserve_retired_takes(
                        data_dir, None if same_bytes else retired_rows, previous_token,
                        book_label=previous_book_label, reason='source_change'):
                    if before_publication is not None:
                        before_publication()
                    if replacements or removals:
                        apply_book_state_locked(data_dir,
                            {'state.json': state_bytes, **replacements}, removals)
                    else:
                        save_adapter_publication_bytes(str(state_path), state_bytes)
                return get_book_operation_token(data_dir)
            if journal_exists or snapshot_exists:
                # A standalone snapshot belongs to the source being replaced
                # too: reconcile it here rather than leave old progress bound
                # to the new generation.
                with file_lock(chunks_path):
                    retired_rows = []
                    chunk_replacements, chunk_removals = _plan_selection_chunk_snapshot_locked(
                        data_dir, previous_identity, same_bytes,
                        verified=rebound_binding is not None,
                        retired_rows_out=retired_rows if not same_bytes else None)
                    return publish(chunk_replacements, chunk_removals, retired_rows=retired_rows)
            return publish({}, [])



def get_book_snapshot_token(snapshot):
    """Identify a book generation/source independently of editable voice fields."""
    payload = {"identity":snapshot["identity"], "script_sha256":snapshot["script_sha256"]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
