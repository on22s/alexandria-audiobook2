"""Recoverable publication of the active book's flat-file artifact set."""

import contextlib
import errno
import hashlib
import io
import json
import logging
import math
import os
import re
import stat
import tempfile
from typing import Any
import uuid
from json_depth import JSONDepthError, is_json_depth_exceeded, loads_bounded
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from editor_poll_snapshot import get_snapshot_digest
from pathlib import Path
from utils import file_lock, secure_filename
from adapter_publication import save_adapter_publication_bytes, sync_adapter_directory
from file_access import FileAliasError, get_file_refusal
from export_file_io import EXPORT_RETIREMENT_DIRECTORY, PUBLICATION_JOURNAL, PUBLICATION_SET_JOURNAL
from ghislaine_book_path_identity import (BOOK_DISK_FULL_DETAIL, BOOK_DISK_FULL_KEY, BOOK_EXCHANGE_DIVERGED_DETAIL,
    BOOK_JOURNAL_MIGRATION_DETAIL, BOOK_JOURNAL_UNCERTAIN_DETAIL, BOOK_STORAGE_FAILURE_DETAIL, BookExchangeDiverged,
    BookExchangeParked, BookFaultResponse,BookJournalMigrationRequired, BookJournalPublicationUncertain,
    COMMIT_INTENT, DISPATCH_INTENT, DISPATCH_PROOF, JOURNAL, MAX_BOOK_JOURNAL_BYTES, MAX_BOOK_SNAPSHOT_SCRIPT_BYTES,
    MAX_BOOK_SNAPSHOT_STATE_BYTES, MAX_BOOK_SNAPSHOT_VOICE_BYTES, MAX_LEGACY_CLEANUP_ENTRIES, MIGRATION_PREFIX,
    QUARANTINE_JOURNAL, QUARANTINE_PREFIX,QUARANTINE_RECEIPT, QUARANTINE_WORKSPACE, SCRIPT_LAST_ADMITTED_RUN_ID,
    WINDOWS_PARENT_SCHEME, _BOOK_INTENTS, _BOOK_METADATA_NAMES, _BookScanBudget, _BookScope, _JOURNAL_TEMPORARY_NAME,
    _MIGRATION_NAME, _QUARANTINE_NAME, _STAGING_LEFTOVER_NAME, _STAGING_READ_ERROR, _book_info_version,
    _book_scope_key, _book_target_version,_bounded_book_digest, _capture_target_parent_identities,
    _capture_target_parent_identities_path, _check_stream_cancellation, _get_book_path_info, _get_book_scope_owner,
    _get_digest, _is_book_workspace_present, _is_disk_full_error, _refuse_book_io,
    _require_transaction_parent_identities, _stage_book_stream, _validate_moved_byte_original,
    _validate_moved_stream_original, _validate_staged_replacement, _validate_stream_target,
    compare_book_cleanup_observations, decode_book_cleanup_observation, encode_book_cleanup_observation,
    get_book_file_generation, inspect_book_cleanup_workspace)
from ghislaine_book_journal import (_clear_book_commit_intent, _get_path, _read_book_journal, _save_journal,
    _write_book_journal, logger)
from ghislaine_book_exchange import (_EXCHANGE_JOURNAL_VERSION, _create_book_placeholder, _create_book_placeholder_at,
    _delete_book_placeholder_at, _exchange, _expect_book_original, _expect_book_placeholder, _expect_book_replacement,
    _expect_observed_book_object, _get_book_placeholder_evidence, _get_book_placeholder_kind,
    _get_book_placeholder_nonce, _get_book_row_placeholder, _get_staged_book_placeholders, _move,
    _read_book_placeholder, _undo_book_exchange)
from ghislaine_book_workspace_cleanup import (_cleanup_tree_inventory, _cleanup_unpublished_stream_workspace,
    _delete_unpublished_book_placeholders, _finish_transaction, _get_book_backup_slot, _require_book_journal_version,
    _require_restored_export_versions, _retire_unpublished_journal, _unlink_owned_book_journal,
    _validate_byte_cleanup_targets, _verify_committed_stream_targets, _verify_stream_cleanup_targets)
from ghislaine_book_transaction_recovery import (_create_quarantine_directory, _find_pending_quarantine,
    _finish_confirmed_dispatch, _get_completed_dispatch_proof, _get_entry_identity, _get_recovery_targets,
    _has_book_entry, _inspect_quarantine, _is_retained_evidence_name, _read_book_commit_intents,
    _read_current_book_handoff, _recover_book_journal, _resolve_book_commit_intent, _validate_committed_byte_backups,
    _validate_exchange_target, _validate_export_rollback_evidence, _validate_recovery_journal_shape,
    _write_quarantine_receipt, cancel_book_worker_handoff_locked, get_book_journal_diagnostic,
    get_book_journal_status, get_script_startup_cancel_locked, has_book_transaction)

__all__ = [
    'ActiveBookFirstError',
    'BOOK_DISK_FULL_DETAIL',
    'BOOK_DISK_FULL_KEY',
    'BOOK_EXCHANGE_DIVERGED_DETAIL',
    'BOOK_JOURNAL_MIGRATION_DETAIL',
    'BOOK_JOURNAL_UNCERTAIN_DETAIL',
    'BOOK_STATE_BUSY_DETAIL',
    'BOOK_STATE_BUSY_KEY',
    'BOOK_STORAGE_FAILURE_DETAIL',
    'BookExchangeDiverged',
    'BookExchangeParked',
    'BookFaultResponse',
    'BookJournalMigrationRequired',
    'BookJournalPublicationUncertain',
    'BookStateStream',
    'BookTransactionError',
    'COMMIT_INTENT',
    'DISPATCH_INTENT',
    'DISPATCH_PROOF',
    'EXPORT_RECORD_DETAIL',
    'EXPORT_RECORD_KEY',
    'EXPORT_WAITING_DETAIL',
    'EXPORT_WAITING_KEY',
    'ExportTransactionError',
    'ExportUnsettledError',
    'JOURNAL',
    'MAX_BOOK_JOURNAL_BYTES',
    'MAX_BOOK_SNAPSHOT_SCRIPT_BYTES',
    'MAX_BOOK_SNAPSHOT_STATE_BYTES',
    'MAX_BOOK_SNAPSHOT_VOICE_BYTES',
    'MAX_LEGACY_CLEANUP_ENTRIES',
    'MIGRATION_PREFIX',
    'QUARANTINE_JOURNAL',
    'QUARANTINE_PREFIX',
    'QUARANTINE_RECEIPT',
    'QUARANTINE_WORKSPACE',
    'SCRIPT_LAST_ADMITTED_RUN_ID',
    'SavedBookTransactionError',
    'WINDOWS_PARENT_SCHEME',
    'allow_damaged_export_records',
    'apply_book_input_selection',
    'apply_book_state_locked',
    'book_operator_locked',
    'cancel_book_worker_handoff_locked',
    'compare_book_cleanup_observations',
    'decode_book_cleanup_observation',
    'encode_book_cleanup_observation',
    'ensure_book_state',
    'ensure_saved_book_state',
    'finish_book_worker_handoff',
    'get_admitted_book_root',
    'get_book_fault_response',
    'get_book_file_generation',
    'get_book_journal_diagnostic',
    'get_book_journal_status',
    'get_book_operation_identity',
    'get_book_operation_token',
    'get_book_snapshot',
    'get_book_snapshot_token',
    'get_script_startup_cancel_locked',
    'get_snapshot_digest',
    'has_book_transaction',
    'has_export_record',
    'inspect_book_cleanup_workspace',
    'inspect_book_recovery_state',
    'is_book_state_admitted',
    'is_unchanged_input_selection',
    'logger',
    'migrate_legacy_book_state_locked',
    'quarantine_book_state_locked',
    'raise_if_book_journal_invalid',
    'raise_if_saved_book_journal_invalid',
    'recover_book_state_locked',
    'require_book_snapshot_current',
    'reuse_book_state',
    'save_script_restart_launch',
]

_held_books: ContextVar[tuple[_BookScope, ...]] = ContextVar('held_book_state_scopes', default=())

# True while a request only reads: a damaged export record stops changes, not readers.
_book_reader = ContextVar('book_reader', default=False)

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
    if isinstance(error, (OSError, RecursionError, FileAliasError)):
        return BookFaultResponse(409, BOOK_STORAGE_FAILURE_DETAIL)
    return None

@dataclass(frozen=True)
class BookStateStream:
    """A caller-pinned binary source and the exact bytes it authorizes."""
    stream: object
    size: int
    sha256: str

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

def _is_admitted_root_unchanged(root, root_identity):
    admitted_root, admitted_identity = _direct_book_root(root)
    return admitted_root == root and tuple(admitted_identity) == tuple(root_identity)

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
    recorded_workspace: Any = receipt['workspace']
    recorded = recorded_workspace['identity']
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
    found: list[dict[str, Any]] = []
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
        entry: dict[str, Any] = {'path': path, 'expected': {key: row.get(key) for key in (
            'existed', 'old_sha256', 'new_sha256', 'old_file_identity', 'new_file_identity',
            'placeholder', 'target_placeholder')}}
        try:
            current = _get_path(root, path)
            observed: dict[str, Any] = observe(current)
        except (OSError, ValueError, TypeError) as error:
            observed = {'exists': None, 'error': f'{type(error).__name__}: {error}'}
            current = None
        entry['current'] = observed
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
            if before_version is not None:
                if stat.S_ISDIR(before_version[5]):
                    # Retirability preflight; the rows are not needed, the
                    # refusals are (#1660). The digest below accepts hard links
                    # and symlinks, which this one rule refuses (plus depth,
                    # entry count and Windows reparse points). Keep one rule
                    # rather than a second copy inside the shared digest.
                    _cleanup_tree_inventory(target, cancel_check=cancel_check)
                elif not stat.S_ISREG(before_version[5]) or before_version[6] != 1:
                    raise ValueError('Book artifact cannot be safely retired')
            new_sha256: Any = (value.sha256 if isinstance(value, BookStateStream) else
                               hashlib.sha256(value).hexdigest() if value is not None else None)
            row: dict[str, Any] = {'path':name, 'existed':existed,
                   'old_sha256':(_bounded_book_digest(target, initial_budget) if streams else
                                 _get_digest(target, cancel_check=cancel_check))
                                if existed else None,
                   'new_sha256':new_sha256}
            if before_version is not None:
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
            if before_version is not None and value is None and exchange_supported:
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
    if stat.S_ISLNK(info.st_mode) or (reparse and getattr(info, 'st_file_attributes', 0) & reparse):
        raise FileAliasError(f"{label} must be a regular file")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{label} must be a regular file")
    if info.st_size > limit:
        raise ValueError(f"{label} exceeds its size limit")
    before = _book_info_version(info)
    flags = (os.O_RDONLY | getattr(os, 'O_BINARY', 0)
             | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        if error.errno in (errno.ELOOP, getattr(errno, 'EMLINK', -1)):
            raise FileAliasError(f"{label} must be a regular file") from error
        if error.errno in (errno.EISDIR, getattr(errno, 'ENXIO', -1)):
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
    # Normalize active_book_id with the same secure_filename policy used by
    # core.get_active_book_id and collection_overview.py (#4561). When no
    # usable active_book_id is present, validate and normalize the
    # input_file_path stem before falling back to "active_book".
    _normalized_active_id = secure_filename(_active_book_id or "")
    _input_file_path = state.get("input_file_path")
    if not _normalized_active_id and _input_file_path is not None and not isinstance(_input_file_path, str):
        raise ValueError("Book state input_file_path must be a string")
    _fallback_stem = (
        os.path.splitext(os.path.basename(_input_file_path or ""))[0]
        if not _normalized_active_id else ""
    )
    book_id = _normalized_active_id or secure_filename(_fallback_stem) or "active_book"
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
        cover_exists = not _confined_absent(Path(data_dir) / "m4b_cover.jpg")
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
            keep_cover = (
                book_id == previous_book_id
                and (rebound_binding is not None
                     or (input_path == previous_path
                         and (previous_digest is None or same_bytes)))
            )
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
                if cover_exists and not keep_cover:
                    removals.append("m4b_cover.jpg")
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
