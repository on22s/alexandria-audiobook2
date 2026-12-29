"""High-level export publication, historical checks, and reader admission."""
import hashlib
import os
import stat
import uuid
from contextlib import nullcontext
from pathlib import Path
from audio_take_history import _version
from editor_poll_snapshot import get_snapshot_digest
from export_file_io import PUBLICATION_JOURNAL, PUBLICATION_SET_JOURNAL
from project_scope_files import capture_scope_file

from geese_export_ledger import (
    BASE_EXPORTS,
    EXPORTS,
    InvalidBookState,
    LEGACY_EXPORTS,
    MAX_ARTIFACT_HASH_BYTES,
    MAX_BOOK_METADATA_BYTES,
    MAX_PUBLICATION_ROWS,
    MIXED_DELIVERIES,
    SAVED_BOOK_FILE_REMOVALS,
    _is_hex_digest,
    _is_valid_receipt,
    _parse_publication_receipts,
    _publication_scratch,
    _raise_export_book_state_error,
    _read_export_fence,
    _receipt_key,
    _scope_token,
    export_reader_admission,
    read_book_state_bounded,
    read_publication_receipts,
    serialize_publication_receipts,
    sync_parent_directory,
    write_publication_ledger,
)
from geese_export_journals import (
    ExportCommitUncertain,
    ExportRecoveryPending,
    _DAMAGE_ERRORS,
    _allows_linked_predecessor,
    _capture_proof,
    _check_export_set_commit,
    _confirm_export_set_commit,
    _confirm_single_export_commit,
    _get_export_record_reason,
    _get_ledger_intent,
    _get_owned_ledger,
    _get_prior_ledger_raw,
    _get_version_after_rename,
    _is_valid_proof,
    _read_valid_export_record,
    _remove_publication_backup,
    _require_publication_version,
    _sync_export_target_parents,
    _write_export_commit,
    _write_export_journal,
    _write_owned_ledger,
    bounded_artifact_proof,
    is_export_set_pending,
    read_publication_journal,
    read_set_journal,
    read_valid_set_journal,
    recover_publication_journal,
    recover_set_journal,
    write_publication_journal,
)


def set_journal_members(root, targets, backups, *, staged=None, receipts=None, sources=None):
    from ghislaine_book_path_identity import _capture_target_parent_identities_path

    root = Path(os.path.abspath(root))
    if receipts is None:
        receipts = read_publication_receipts(root)
    members = []
    for index, (target, backup) in enumerate(zip(targets, backups, strict=True)):
        name = Path(os.path.relpath(target, root)).as_posix()
        path = root / name
        existed = path.is_file()
        proof = (_capture_proof(root, name, allow_hardlinks=_allows_linked_predecessor(name))[0]
                 if staged is not None else
                 bounded_artifact_proof(root, name) if existed else None)
        prior = receipts.get(name)
        eligible = (prior is not None and proof is not None and proof['sha256'] == prior['sha256']
                    and not is_scope_export_historical(root, path))
        member = {'target': name,
                        'backup': Path(os.path.relpath(backup, root)).as_posix(),
                        'existed': existed,
                        'prior': prior,
                        'prior_eligible': eligible,
                        'prior_sha256': proof['sha256'] if proof else None}
        if staged is not None:
            member['before'] = proof
            report = staged[index]
            member['new'] = _get_version_after_rename(
                {key: report[key] for key in ('sha256', 'file_version')})
            if ((proof is not None) != existed or not _is_valid_proof(member['new'], 4)
                    or eligible and proof != {key: prior[key] for key in ('sha256', 'file_version')}):
                raise ValueError('Export set member evidence changed before publication.')
        if sources is not None:
            source = _receipt_key(root, sources[index])[2]
            member['source'] = source
            member['parents'] = {name: _capture_target_parent_identities_path(root, name)
                                 for name in (member['target'], member['backup'], source)}
        members.append(member)
    return members


def write_set_journal(root, targets, backups, committed=False, *,
                      staged=None, sources=None, commit_check=None):
    root = Path(os.path.abspath(root))
    if committed:
        record = read_set_journal(root)
        if record is None:
            return
        _sync_export_target_parents(root, (member['target'] for member in record['members']))
        if record['version'] == 3:
            _check_export_set_commit(root, record, verify_backups=True)
        # Last safe boundary before the durable intent->committed decision:
        # after parent sync, ledger/backup verification and the journal's own
        # staged write + fsync, immediately before the commit rename (R1).
        if commit_check is not None:
            commit_check()
        record = {**record, 'phase': 'committed'}
        _write_export_commit(root, PUBLICATION_SET_JOURNAL, record, read_set_journal,
                             _confirm_export_set_commit,
                             before_replace=(None if commit_check is None else
                                             (lambda _staged, _raw: commit_check())))
        # Readers fence guarded journals until retirement. A cleanup problem
        # after the durable decision may keep the stage, but cannot undo it.
        return recover_set_journal(root, cleanup_stage=False)
    else:
        ledger, receipts = _get_ledger_intent(root)
        members = set_journal_members(root, targets, backups, staged=staged, receipts=receipts,
                                       sources=sources)
        if len(serialize_publication_receipts(members)) > MAX_BOOK_METADATA_BYTES:
            raise ValueError('Export set publication journal exceeds its bound.')
        record = {'version': 3, 'phase': 'intent', 'members': members, 'ledger': ledger}
        _write_export_journal(root, PUBLICATION_SET_JOURNAL, record)


def get_export_record_fault(root, *, recover):
    """Settle both records of a stopped export, or with recover=False only read them -> the error, or None.

    The app must start whatever the damage is, and say which file it is. A lock
    that stays taken is raised: that is no damage. A full disk and a file that
    another program holds are returned as they came: they have a text."""
    from ghislaine_book_path_identity import _is_disk_full_error
    from book_state_transaction import ExportTransactionError
    from file_access import get_file_refusal
    faults = []
    for name, settle, read in ((PUBLICATION_JOURNAL, recover_publication_journal, read_publication_journal),
                               (PUBLICATION_SET_JOURNAL, recover_set_journal, read_set_journal)):
        try:
            (settle if recover else read)(root)
        except TimeoutError:
            raise
        except _DAMAGE_ERRORS as error:
            if isinstance(error, OSError) and (_is_disk_full_error(error) or get_file_refusal(error)):
                return error
            faults.append((name, _get_export_record_reason(root, name, error), error))
    if not faults:
        return None
    reasons = [reason for _name, reason, _error in faults]
    fault = ExportTransactionError(
        '; '.join(f'{name}: {type(error).__name__}: {error}' for name, _reason, error in faults),
        [name for name, _reason, _error in faults],
        next(reason for reason in ('damaged', 'newer', 'folder') if reason in reasons))
    fault.__cause__ = faults[0][2]
    return fault


def get_saved_book_rollback_receipts(root, rows, target_versions):
    """Capture only current receipts for individual exports this load removes."""
    state, _ = _read_export_fence(root)
    records = read_publication_receipts(root)
    eligible = {}
    for row, version in zip(rows, target_versions, strict=True):
        name = row['path']
        if name in SAVED_BOOK_FILE_REMOVALS and row['existed'] and row['new_sha256'] is None:
            receipt = _current_publication(root, root / name, state, records, name,
                                           row['old_sha256'], list(version[:5]))
            if receipt is not None and list(_version((root / name).lstat())) == receipt['file_version']:
                eligible[name] = receipt
    return eligible


def settle_publication_receipt(root, relative, sha256, staged_version):
    root = Path(os.path.abspath(root))
    journal = read_publication_journal(root)
    if journal is not None and journal['version'] == 3:
        _proof, raw = _get_owned_ledger(root, journal['ledger'])
        records = _parse_publication_receipts(raw)
    else:
        records = read_publication_receipts(root)
    if relative not in records or records[relative]['sha256'] != sha256:
        raise ValueError('Export publication receipt changed before settlement.')
    proof, _raw = capture_scope_file(root, relative, limit=MAX_ARTIFACT_HASH_BYTES)
    version = list(proof['file_version'])
    if (not proof['exists'] or proof['sha256'] != sha256
            or list(version[:4]) != list(staged_version[:4])
            or list(_version((root / relative).lstat())) != version):
        raise ValueError('Published export changed before receipt settlement.')
    records[relative] = {**records[relative], 'file_version': version}
    raw = serialize_publication_receipts(records)
    if journal is not None and journal['version'] == 3:
        _write_owned_ledger(root, raw, PUBLICATION_JOURNAL, journal)
    else:
        write_publication_ledger(root, raw)
    return version


def preflight_export_publication(root, path):
    preflight_export_publication_batch(root, (path,))


def preflight_export_publication_batch(root, paths):
    from book_state_transaction import get_book_operation_token
    root = Path(os.path.abspath(root))
    records = read_publication_receipts(root)
    token = get_book_operation_token(root)
    additions = set()
    for path in paths:
        _root, _path, relative = _receipt_key(root, path)
        if relative not in records:
            additions.add(relative)
    if len(records) + len(additions) > MAX_PUBLICATION_ROWS:
        raise ValueError('Export publication receipt ledger needs inspection.')
    proposed = dict(records)
    for relative in additions:
        proposed[relative] = {'book_token': token, 'scope_token': None,
                              'sha256': '0' * 64, 'file_version': [0, 0, 0, 0, 0]}
    if len(serialize_publication_receipts(proposed)) > MAX_BOOK_METADATA_BYTES:
        raise ValueError('Export publication receipt ledger exceeds its bound.')


def publish_export_with_receipt(root, staged_path, destination, sha256, replace,
                                expected_version=None, *, admit_replace=nullcontext,
                                cancel_check=None):
    import shutil
    from book_state_transaction import is_book_state_admitted

    root, _, staged_relative = _receipt_key(root, staged_path)
    if not is_book_state_admitted(root):
        raise ValueError('Book admission is required for export publication.')
    _, destination, relative = _receipt_key(root, destination)
    identity = _get_export_identity(root)
    staged_proof, _ = _capture_proof(root, staged_relative)
    if (staged_proof is None
            or (expected_version is not None
                and list(staged_proof['file_version']) != list(expected_version))):
        raise ValueError('Published export changed before receipt recording.')
    if sha256 is not None and staged_proof['sha256'] != sha256:
        raise ValueError('Published export changed before receipt recording.')
    sha256 = staged_proof['sha256']
    if (read_publication_journal(root) is not None
            or read_set_journal(root) is not None):
        raise OSError('An unresolved export publication is pending; retry after recovery.')
    preflight_export_publication(root, destination)
    ledger, records = _get_ledger_intent(root)
    prior = records.get(relative)
    prior_proof, _ = _capture_proof(root, relative)
    prior_eligible = prior_proof is not None and prior is not None and (
        prior_proof == {key: prior[key] for key in prior_proof}
        and (prior['book_token'], prior['scope_token']) == identity)
    backup_name = '.export-previous-' + uuid.uuid4().hex
    journal = {'version': 3, 'phase': 'intent', 'target': relative,
               'backup': backup_name, 'staged': staged_relative,
               'staged_sha256': sha256,
               'prior': prior,
               'prior_existed': prior_proof is not None,
               'prior_sha256': prior_proof['sha256'] if prior_proof else None,
               'prior_eligible': prior_eligible,
               'ledger': ledger, 'before': prior_proof,
               'new': _get_version_after_rename(staged_proof), 'copy': None}
    write_publication_journal(root, journal)
    backup = None
    try:
        if prior_proof is not None:
            with _publication_scratch(root, '.export-copy-') as (target, copy):
                with destination.open('rb') as source:
                    if list(_version(os.fstat(source.fileno()))) != prior_proof['file_version']:
                        raise ValueError('Previous export changed before publication.')
                    shutil.copyfileobj(source, target, 1024 * 1024)
                    target.flush()
                    os.fsync(target.fileno())
                    if list(_version(os.fstat(source.fileno()))) != prior_proof['file_version']:
                        raise ValueError('Previous export changed before publication.')
                target.close()
                copy_relative = _receipt_key(root, copy)[2]
                backup_proof, _ = _capture_proof(root, copy_relative)
                if backup_proof is None or backup_proof['sha256'] != prior_proof['sha256']:
                    raise ValueError('Previous export changed before publication.')
                _require_publication_version(root, relative, prior_proof)
                journal = {**journal, 'copy': _get_version_after_rename(backup_proof)}
                write_publication_journal(root, journal)
                backup = root / backup_name
                _require_publication_version(root, backup_name, None)
                _require_publication_version(root, copy_relative, backup_proof)
                os.replace(copy, backup)
                sync_parent_directory(root)
        else:
            _require_publication_version(root, relative, None)
        next_records = dict(records)
        next_records[relative] = {
            'book_token': identity[0],
            'scope_token': identity[1],
            'sha256': sha256,
            'file_version': list(staged_proof['file_version'])}
        proposed_bytes = serialize_publication_receipts(next_records)
        if len(proposed_bytes) > MAX_BOOK_METADATA_BYTES:
            raise ValueError('Export publication receipt ledger exceeds its bound.')
        _write_owned_ledger(root, proposed_bytes, PUBLICATION_JOURNAL, journal)
        if cancel_check is None:
            from audio_generation_owner import ensure_audio_generation_commit_active
            cancel_check = ensure_audio_generation_commit_active
        with admit_replace():
            if _get_export_identity(root) != identity:
                raise ValueError('Export book changed before publication.')
            _require_publication_version(root, relative, prior_proof)
            _require_publication_version(root, staged_relative, staged_proof)
            if cancel_check is not None and cancel_check() is True:
                from audio_generation_owner import AudioGenerationCancelled
                raise AudioGenerationCancelled()
            replace()
        installed = settle_publication_receipt(root, relative, sha256, staged_proof['file_version'])
        journal = read_publication_journal(root)
        _get_owned_ledger(root, journal['ledger'])
        with admit_replace():
            _require_publication_version(root, relative, {'file_version': installed})
            if _get_export_identity(root) != identity:
                raise ValueError('Export book changed before publication.')
            _write_export_commit(root, PUBLICATION_JOURNAL, {**journal, 'phase': 'committed'},
                                 read_publication_journal, _confirm_single_export_commit)
    except ExportCommitUncertain:
        raise
    except BaseException as error:
        from audio_generation_owner import AudioGenerationCancelled
        from tts import ExportCancelled
        if not isinstance(error, (AudioGenerationCancelled, ExportCancelled)):
            # Preserve historical behavior for ordinary faults: a rollback
            # failure surfaces its own error to the caller.
            recover_publication_journal(root)
            raise
        try:
            recovered = recover_publication_journal(root)
        except BaseException:
            recovered = False
        if not recovered and os.path.lexists(os.path.join(root, PUBLICATION_JOURNAL)):
            # A cancellation whose rollback/cleanup did not finish would
            # otherwise be reported as an ordinary cancelled task. Describe
            # only the artifacts actually still on disk: rollback may already
            # have restored the original ledger even when cleanup failed (R14).
            notes = []
            try:
                pending = read_publication_journal(root)
            except (OSError, ValueError):
                pending = None
            if pending is not None:
                notes.append('the intent journal remains')
                try:
                    _records, current_raw = read_publication_receipts(root, include_bytes=True)
                    ledger = pending.get('ledger') or {}
                    prior_raw = _get_prior_ledger_raw(ledger)
                    writes = ledger.get('writes') or []
                    proposed_sha = ((writes[1] or {}).get('sha256')
                                    if len(writes) == 2 else None)
                    current_sha = (hashlib.sha256(current_raw).hexdigest()
                                   if current_raw is not None else None)
                except (OSError, ValueError, KeyError, TypeError):
                    pass
                else:
                    # Name original/proposed only when the bytes match the
                    # journal's own authority. A valid but unrelated ledger is
                    # neither, and saying otherwise hides a real conflict (F10).
                    if current_raw == prior_raw:
                        notes.append('the original receipt ledger is restored')
                    elif proposed_sha is not None and current_sha == proposed_sha:
                        notes.append('a proposed receipt ledger remains')
                    else:
                        notes.append('an unrelated or unverified receipt ledger remains')
                backup_name = pending.get('backup')
                if (isinstance(backup_name, str) and backup_name
                        and os.path.lexists(root / backup_name)):
                    notes.append('a rollback backup remains')
            else:
                notes.append('recovery state remains')
            raise ExportRecoveryPending(
                'Export publication is pending recovery; the next book admission '
                'will attempt it' + (f" ({', '.join(notes)})." if notes else '.')) from error
        raise
    cleanup_ok = True
    if backup is not None:
        try:
            _remove_publication_backup(root, backup_name, journal['prior_sha256'], journal['copy'])
        except OSError:
            cleanup_ok = False
    if cleanup_ok:
        try:
            (root / PUBLICATION_JOURNAL).unlink(missing_ok=True)
        except OSError:
            pass


def record_export_publication(root, path, sha256=None, expected_version=None, *, export_set=False):
    from book_state_transaction import ensure_book_state, get_book_operation_token, is_book_state_admitted
    root, path, relative = _receipt_key(root, path)
    admission = nullcontext() if is_book_state_admitted(root) else ensure_book_state(root, recover=False)
    with admission:
        proof, _raw = capture_scope_file(root, relative,
            limit=MAX_ARTIFACT_HASH_BYTES)
        if not proof['exists'] or not _is_hex_digest(proof['sha256']):
            raise ValueError('Export publication must be a regular file.')
        if sha256 is not None and proof['sha256'] != sha256:
            raise ValueError('Published export changed before receipt recording.')
        if (expected_version is not None
                and list(proof['file_version']) != list(expected_version)):
            raise ValueError('Published export changed before receipt recording.')
        sha256 = proof['sha256']
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or list(_version(info)) != list(proof['file_version'])):
            raise ValueError('Published export changed before receipt recording.')
        state = read_book_state_bounded(root)
        if export_set:
            journal = read_set_journal(root)
            if (journal is None or journal['version'] != 3 or journal['phase'] != 'intent'
                    or not any(member['target'] == relative for member in journal['members'])):
                raise ValueError('Export set no longer owns this publication.')
            _proof, raw = _get_owned_ledger(root, journal['ledger'])
            records = _parse_publication_receipts(raw)
        else:
            records = read_publication_receipts(root)
        if relative not in records and len(records) >= MAX_PUBLICATION_ROWS:
            raise ValueError('Export publication receipt ledger needs inspection.')
        records = {**records, relative: {
            'book_token': get_book_operation_token(root),
            'scope_token': _scope_token(state),
            'sha256': sha256,
            'file_version': list(proof['file_version'])}}
        proposed = serialize_publication_receipts(records)
        if len(proposed) > MAX_BOOK_METADATA_BYTES:
            raise ValueError('Export publication receipt ledger exceeds its bound.')
        if export_set:
            _write_owned_ledger(root, proposed, PUBLICATION_SET_JOURNAL, journal)
        else:
            write_publication_ledger(root, proposed)


def _current_publication(root, path, state, records, relative, expected_sha256, expected_version):
    receipt = records.get(relative)
    if not _is_valid_receipt(receipt):
        return None
    from book_state_transaction import get_book_operation_identity
    token = get_snapshot_digest(get_book_operation_identity(root, state=state))
    if receipt['book_token'] != token or receipt['scope_token'] != _scope_token(state):
        return None
    if expected_sha256 is not None and receipt['sha256'] != expected_sha256:
        return None
    version = expected_version if expected_version is not None else (
        list(_version(path.stat())) if path.is_file() else None)
    if version != receipt['file_version']:
        return None
    return receipt


def get_historical_export_reason(root, path, *, expected_sha256=None, expected_version=None):
    root = Path(os.path.abspath(root)); path = Path(os.path.abspath(path))
    state, inventory = _read_export_fence(root)
    relative = path.relative_to(root).as_posix()
    reason = 'scope' if state.get('_source_scope') is not None else 'book'
    journal = _read_valid_export_record(read_publication_journal, root)
    if (journal is not None and journal['target'] == relative
            and (journal['phase'] != 'committed' or journal['version'] == 3)):
        return reason
    set_journal = read_valid_set_journal(root)
    if is_export_set_pending(set_journal):
        if any(member['target'] == relative for member in set_journal['members']):
            # A fenced set (intent or committed-cleanup) is not merely a
            # previous-book artifact: name its pending recovery so the reader
            # reason matches the worker's outcome (F04).
            return 'pending'
    if not path.is_file():
        return reason if expected_version is not None else None
    version = expected_version if expected_version is not None else list(_version(path.stat()))
    records = read_publication_receipts(root)
    if relative in records:
        if _current_publication(root, path, state, records, relative,
                                expected_sha256, version) is not None:
            return None
        return reason
    if inventory is None:
        return None
    recorded = None
    for rows in inventory.values():
        if relative in rows:
            recorded = rows[relative]
            break
    legacy_mix = (relative in MIXED_DELIVERIES
                  and set(inventory) in (set(LEGACY_EXPORTS), set(BASE_EXPORTS)))
    canonical = any(relative == name or relative.startswith(name + '/')
                    for name in EXPORTS)
    if canonical:
        return reason
    if recorded is None and not legacy_mix:
        return None
    return reason


def is_scope_export_historical(root, path):
    return get_historical_export_reason(root, path) is not None


def _get_export_identity(root):
    try:
        state, _inventory = _read_export_fence(root)
    except InvalidBookState as error:
        _raise_export_book_state_error(error)
    from book_state_transaction import get_book_operation_identity
    return (get_snapshot_digest(get_book_operation_identity(root, state=state)),
            _scope_token(state))


def get_export_reader_identity(root):
    # Only the download maps storage errors. Publication needs the original failure for rollback.
    from voice_storage import translate_book_storage_errors
    with translate_book_storage_errors():
        return _get_export_identity(root)


def open_current_export_reader(root, path, *, expected=None):
    from export_file_io import open_export_reader
    with export_reader_admission(root):
        if expected is not None and get_export_reader_identity(root) != tuple(expected):
            require_scope_export_current(root, path, force_stale=True)
        try:
            stream = open_export_reader(path)
        except OSError:
            require_scope_export_current(root, path, force_stale=True)
            raise
        try:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError('Export download requires a regular file')
            require_scope_export_current(root, path,
                expected_version=list(_version(info)))
        except BaseException:
            stream.close()
            raise
    return stream


def raise_damaged_export_record(root):
    """Beside a damaged record nobody knows which export files are finished, so say that (#3958)."""
    from book_state_transaction import has_export_record
    fault = get_export_record_fault(root, recover=False) if has_export_record(root) else None
    if fault is not None:
        from voice_storage import raise_book_record_fault
        raise_book_record_fault(fault)


def require_scope_export_current(root, path, *, expected_sha256=None, expected_version=None,
                                 force_stale=False):
    from voice_storage import translate_book_storage_errors
    try:
        with translate_book_storage_errors(), export_reader_admission(root):
            reason = get_historical_export_reason(root, path,
                expected_sha256=expected_sha256, expected_version=expected_version) if not force_stale else 'book'
    except InvalidBookState as error:
        _raise_export_book_state_error(error)
    if reason is not None:
        from core import AppError
        raise_damaged_export_record(root)
        if reason == 'book':
            raise AppError(409, 'This export belongs to a previous book; rebuild it before downloading.',
                           key='safety.export.previous_book')
        if reason == 'pending':
            raise AppError(409, 'This export is pending recovery; retry after the next book admission finishes or attempts it.',
                           key='safety.export.pending_recovery')
        raise AppError(409, 'This export predates the selected source scope. Rebuild it before downloading.',
                       key='safety.export.previous_scope')
