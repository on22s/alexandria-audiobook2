"""Book journal validation, recovery, quarantine, and handoff helpers."""

import hashlib
import os
import re
import stat
import uuid
from pathlib import Path
from typing import Any
from adapter_publication import sync_adapter_directory
from ghislaine_book_path_identity import (BookJournalMigrationRequired, BookJournalPublicationUncertain,
    COMMIT_INTENT, DISPATCH_INTENT, DISPATCH_PROOF, JOURNAL, MIGRATION_PREFIX, QUARANTINE_JOURNAL, QUARANTINE_PREFIX,
    QUARANTINE_RECEIPT, QUARANTINE_WORKSPACE, SCRIPT_LAST_ADMITTED_RUN_ID, _BOOK_INTENTS, _BOOK_METADATA_NAMES,
    _BookScanBudget, _QUARANTINE_NAME, _SCRIPT_STARTUP_CANCEL, _check_stream_cancellation,
    _get_book_file_generation_keys, _get_digest, _is_book_workspace_present, _require_transaction_parent_identities,
    _valid_book_digest, _validate_byte_original, _validate_byte_replacement, _validate_moved_byte_replacement,
    _validate_parent_identity_scheme, _validate_stream_original, _validate_stream_replacement)
from ghislaine_book_journal import (_clear_book_commit_intent, _get_book_commit_evidence, _get_path,
    _read_book_journal, _read_dispatch_proof, _read_optional_book_marker, _require_dispatched_book_state,
    _save_journal, _write_book_journal, logger)
from ghislaine_book_exchange import (_EXCHANGE_JOURNAL_VERSION, _delete_book_placeholder, _get_book_name_kind,
    _get_book_row_placeholder, _get_book_workspace_slots, _move, _read_book_placeholder, _undo_book_exchange,
    _valid_book_placeholder_evidence)
from ghislaine_book_workspace_cleanup import (_finish_transaction, _get_book_backup_slot,
    _require_book_journal_version, _verify_committed_stream_targets)

def has_book_transaction(root):
    return any(_has_book_entry(root, name) for name in (JOURNAL, *_BOOK_INTENTS))

def _has_book_entry(root, name):
    """Distinguish an absent entry from a failed no-follow lookup."""
    try:
        (Path(root) / name).lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True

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
    from geese_export_ledger import _is_valid_receipt
    from project_scope_exports import PUBLICATIONS_FILE, SAVED_BOOK_FILE_REMOVALS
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
    plans: list[dict[str, Any]] = []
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
