"""Book transaction journal serialization, markers, and dispatch proof reads."""

import contextlib
import errno
import hashlib
import json
import logging
import os
import re
import stat
from json_depth import JSONDepthError, loads_bounded
from pathlib import Path
from adapter_publication import sync_adapter_directory
from ghislaine_book_path_identity import (BookJournalPublicationUncertain, COMMIT_INTENT, DISPATCH_INTENT,
    DISPATCH_PROOF, JOURNAL, MAX_BOOK_JOURNAL_BYTES, _STAGING_LEFTOVER_NAME, _book_info_version, _book_target_version,
    _get_book_path_info, _get_journal_temporary_name, _is_book_file_generation_current, _journal_pairs,
    _refuse_book_io)

logger = logging.getLogger("book_state_transaction")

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
