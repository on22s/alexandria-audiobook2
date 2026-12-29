"""Export inventory fencing, bounded book-state reads, and receipt ledger storage."""
import json
import math
import os
import re
import stat
from json_depth import JSONDepthError, loads_bounded
from contextlib import contextmanager
from pathlib import Path
from audio_take_history import _ensure_plain_path, _version
from editor_poll_snapshot import get_snapshot_digest
from project_scope_files import capture_scope_file


LEGACY_EXPORTS = ('cloned_audiobook.mp3', 'audiobook.m4b', 'audacity_export.zip', 'chapter_exports')


SAVED_BOOK_FILE_REMOVALS = LEGACY_EXPORTS[:-1]


# R2: read-along artifacts join the same pre-scope fencing. The legacy set
# stays accepted so inventories persisted before this extension remain
# interpretable instead of raising "needs inspection".
READALONG_EXPORTS = ('readalong.sidecar.json', 'readaloud.epub', 'readaloud.receipt.json')


BASE_EXPORTS = LEGACY_EXPORTS + READALONG_EXPORTS


# Mixed deliveries are digest-bound but a digest is not book or scope
# provenance: inventory them in the same bounded fence as standard exports.
MIXED_DELIVERIES = ('mixed_audiobook.mp3', 'mixed_audiobook.wav', 'mixed_audiobook.m4b')


EXPORTS = BASE_EXPORTS + MIXED_DELIVERIES


SUPPORTED_INVENTORIES = (set(LEGACY_EXPORTS), set(BASE_EXPORTS), set(EXPORTS))


MAX_SCOPE_EXPORT_ROWS = 4096


PUBLICATIONS_FILE = '.export_publications.json'


MAX_PUBLICATION_ROWS = 4096


MAX_BOOK_METADATA_BYTES = 4 * 1024**2


MAX_PUBLICATION_JOURNAL_BYTES = MAX_BOOK_METADATA_BYTES + 4 * ((MAX_BOOK_METADATA_BYTES + 2) // 3)


MAX_ARTIFACT_HASH_BYTES = 2 * 1024**3


MAX_ARTIFACT_HASH_BYTES = 2**63 - 1


_RECEIPT_FIELDS = frozenset(('book_token', 'scope_token', 'sha256', 'file_version'))


_HEX_DIGEST = re.compile(r'[0-9a-f]{64}')


_JSON_WHITESPACE = re.compile(r'[ \t\n\r]*')


_JSON_INTEGER = re.compile(r'-?[0-9]+')


def get_scope_export_inventory(root):
    root = Path(os.path.abspath(root))
    result = {}
    for name in EXPORTS:
        path = _ensure_plain_path(root/name, root)
        rows = {}
        if os.path.lexists(path):
            pending = [path]
            while pending:
                item = _ensure_plain_path(pending.pop(), root); info = item.lstat()
                if len(rows) >= MAX_SCOPE_EXPORT_ROWS:
                    raise ValueError('Scope export inventory exceeds its file-count limit.')
                if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    rows[item.relative_to(root).as_posix()] = list(_version(info))
                elif stat.S_ISDIR(info.st_mode):
                    rows[item.relative_to(root).as_posix()] = list(_version(info))
                    pending.extend(sorted(item.iterdir()))
                else:
                    raise ValueError('Scope exports contain an unsupported file or alias.')
        result[name] = rows
    return result


def _is_supported_scope_export_inventory(inventory):
    """Purely check the producer layouts and serialized row shape.

    Supported inventories are exactly the current or legacy producer
    key sets, with row maps whose path keys are strings and whose
    versions are lists of exactly five strict ints, matching
    audio_take_history._version. Bools and floats are not ints here.
    """
    if not isinstance(inventory, dict) or set(inventory) not in SUPPORTED_INVENTORIES:
        return False
    for rows in inventory.values():
        if not isinstance(rows, dict):
            return False
        if len(rows) > MAX_SCOPE_EXPORT_ROWS:
            return False
        for path, version in rows.items():
            if not isinstance(path, str):
                return False
            if not isinstance(version, list) or len(version) != 5 or any(type(item) is not int for item in version):
                return False
    return True


def is_scope_export_inventory_compatible(recorded, current):
    """Return whether a recorded inventory still fences current exports.

    Only an exact current inventory, or an exact earlier producer inventory
    whose recorded rows still match and whose newer exports are empty, is
    compatible. Any other key set is malformed for this purpose.
    """
    if not _is_supported_scope_export_inventory(recorded) or not _is_supported_scope_export_inventory(current):
        return False
    if set(current) != set(EXPORTS):
        return False
    keys = set(recorded)
    if keys == set(EXPORTS):
        return recorded == current
    if keys not in (set(LEGACY_EXPORTS), set(BASE_EXPORTS)):
        return False
    if any(recorded[name] != current[name] for name in keys):
        return False
    return all(current[name] == {} for name in EXPORTS if name not in keys)


class InvalidBookState(ValueError):
    """Book state is unreadable JSON or not a JSON object."""


class NonFiniteBookState(InvalidBookState):
    """Book state carries a non-finite number."""


def _raise_export_book_state_error(error):
    from core import AppError
    if isinstance(error, NonFiniteBookState):
        raise AppError(
            409,
            'Book state contains a non-finite number; the export cannot be verified. '
            'Repair state.json or reload the book before downloading.',
            key='safety.export.non_finite_book_state') from error
    raise AppError(
        409,
        'Book state is malformed or unreadable; the export cannot be verified. '
        'Repair state.json or reload the book before downloading.',
        key='safety.export.malformed_book_state') from error


def _reject_non_finite_constant(_text):
    raise NonFiniteBookState('Book state contains a non-finite number.')


def _parse_finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise NonFiniteBookState('Book state contains a non-finite number.')
    return value


def _parse_book_state(raw):
    try:
        state = loads_bounded(raw, parse_constant=_reject_non_finite_constant,
                           parse_float=_parse_finite_float)
    except NonFiniteBookState:
        raise
    except (JSONDepthError, RecursionError) as error:
        raise InvalidBookState('Book state JSON is too deeply nested.') from error
    except ValueError as error:
        raise InvalidBookState('Book state is not valid JSON for this reader.') from error
    if not isinstance(state, dict):
        raise InvalidBookState('Invalid book state.')
    return state


def _read_export_fence(root):
    """Return (state, inventory) for a rooted book; inventory may be absent."""
    proof, raw = capture_scope_file(root, 'state.json',
        limit=MAX_BOOK_METADATA_BYTES, include_bytes=True)
    from book_placeholder import is_book_placeholder_bytes
    if not proof['exists'] or is_book_placeholder_bytes(raw):
        return {}, None
    state = _parse_book_state(raw)
    inventory = state.get('_source_scope_exports')
    if inventory is None:
        return state, None
    if not _is_supported_scope_export_inventory(inventory):
        raise ValueError('Scope export inventory needs inspection.')
    return state, inventory


def _is_hex_digest(value):
    return isinstance(value, str) and _HEX_DIGEST.fullmatch(value) is not None


def _is_valid_receipt(value):
    if not isinstance(value, dict) or set(value) != _RECEIPT_FIELDS:
        return False
    if not _is_hex_digest(value['book_token']) or not _is_hex_digest(value['sha256']):
        return False
    if value['scope_token'] is not None and not _is_hex_digest(value['scope_token']):
        return False
    version = value['file_version']
    if not isinstance(version, list) or len(version) != 5 or any(type(item) is not int for item in version):
        return False
    return True


def _receipt_key(root, path):
    root = Path(os.path.abspath(root)); path = Path(os.path.abspath(path))
    if not path.is_relative_to(root):
        raise ValueError('Export publication is outside the book root.')
    relative = path.relative_to(root).as_posix()
    if not relative or '..' in Path(relative).parts or Path(relative).is_absolute():
        raise ValueError('Invalid export publication path.')
    return root, path, relative


@contextmanager
def export_reader_admission(root):
    from book_state_transaction import (ensure_book_state, is_book_state_admitted,
                                        raise_if_book_journal_invalid)
    root = os.path.abspath(root)
    if is_book_state_admitted(root):
        yield
        return
    entered = False
    try:
        with ensure_book_state(root, timeout=0, recover=False,
                               guard=lambda: raise_if_book_journal_invalid(root)):
            entered = True
            yield
    except TimeoutError as error:
        from fastapi import HTTPException
        raise HTTPException(status_code=409, detail='Book metadata is busy; retry the download.') from error
    except (OSError, ValueError) as error:
        if entered:
            raise
        from voice_storage import raise_book_fault
        raise_book_fault(error)
        from core import AppError
        raise AppError(
            409,
            'Saved book state is unreadable. Reload or switch books before continuing; saved progress and audio have been preserved.',
            key='error.book.chunk_snapshot_unreadable',
        ) from error


def read_book_state_bounded(root):
    proof, raw = capture_scope_file(root, 'state.json',
        limit=MAX_BOOK_METADATA_BYTES, include_bytes=True)
    if not proof['exists']:
        return {}
    state = loads_bounded(raw)
    if not isinstance(state, dict):
        raise ValueError('Invalid book state.')
    return state


def read_publication_receipts(root, *, include_bytes=False):
    root = Path(os.path.abspath(root))
    proof, raw = capture_scope_file(root, PUBLICATIONS_FILE,
        limit=MAX_BOOK_METADATA_BYTES, include_bytes=True)
    if not proof['exists']:
        return ({}, None) if include_bytes else {}
    records = _parse_publication_receipts(raw)
    return (records, raw) if include_bytes else records


def _parse_publication_receipts(raw):
    records = loads_bounded(raw) if raw is not None else {}
    if not isinstance(records, dict):
        raise ValueError('Export publication receipt ledger needs inspection.')
    for name, receipt in records.items():
        if not isinstance(name, str) or not _is_valid_receipt(receipt):
            raise ValueError('Export publication receipt ledger needs inspection.')
    return records


def get_compacted_publication_receipts(records, token, scope_token):
    retained = {name: receipt for name, receipt in records.items()
                if receipt.get('book_token') == token
                and receipt.get('scope_token') == scope_token}
    return serialize_publication_receipts(retained)


def sync_parent_directory(root, name=None):
    """Durably order POSIX directory mutations; Windows keeps native rename semantics."""
    if os.name != 'posix':
        return
    directory = Path(os.path.abspath(root)) if name is None else (
        Path(os.path.abspath(root)) / name).parent
    descriptor = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def _publication_scratch(root, prefix):
    import tempfile
    from export_staging import create_export_staging

    staging = create_export_staging(root, 'publication')
    try:
        descriptor, filename = tempfile.mkstemp(prefix=prefix, dir=staging.path)
        with os.fdopen(descriptor, 'wb') as stream:
            yield stream, Path(filename)
    finally:
        staging.finish(remove=True)


def _write_publication_bytes(root, name, raw, prefix, before_replace=None):
    root = Path(os.path.abspath(root))
    with _publication_scratch(root, prefix) as (stream, staged):
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
        stream.close()
        if before_replace is not None:
            before_replace(staged, raw)
        os.replace(staged, root / name)
        sync_parent_directory(root)


def write_publication_ledger(root, raw, *, before_replace=None):
    if len(raw) > MAX_BOOK_METADATA_BYTES:
        raise ValueError('Export publication receipt ledger exceeds its bound.')
    _write_publication_bytes(root, PUBLICATIONS_FILE, raw, '.export-ledger-', before_replace)


def write_atomic(root, name, raw, before_replace=None):
    _write_publication_bytes(root, name, raw, '.export-meta-', before_replace)


def serialize_publication_receipts(records):
    return json.dumps(records, ensure_ascii=False, indent=2).encode('utf-8')


def get_restored_export_versions(root, receipts):
    versions = {}
    for name, receipt in receipts.items():
        proof, _ = capture_scope_file(root, name, limit=MAX_ARTIFACT_HASH_BYTES)
        version = proof['file_version']
        if (proof['sha256'] != receipt['sha256']
                or version[:4] != receipt['file_version'][:4]):
            raise ValueError('Restored export changed before receipt renewal.')
        versions[name] = version
    return versions


def refresh_publication_versions(root, restored, *, prior_receipts=None, before_replace=None):
    root = Path(os.path.abspath(root))
    records = read_publication_receipts(root)
    if prior_receipts is not None:
        if any(records.get(name) != receipt for name, receipt in prior_receipts.items()):
            raise ValueError('Original export receipt changed before receipt renewal.')
        changed = {name: version for name, version in restored.items()
                   if version != records[name]['file_version']}
        if changed:
            for name, version in changed.items():
                records[name] = {**records[name], 'file_version': version}
            # The original ledger can already be close to its byte limit.
            raw = json.dumps(records, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
            write_publication_ledger(root, raw, before_replace=before_replace)
        return
    changed = False
    for name, original in restored.items():
        if name not in records:
            continue
        path = root / name
        if not path.is_file():
            continue
        proof, _raw = capture_scope_file(root, name, limit=MAX_ARTIFACT_HASH_BYTES)
        if not proof['exists'] or proof['sha256'] != records[name]['sha256']:
            continue
        version = list(proof['file_version'])
        if (original is not None
                and list(records[name]['file_version'][:4]) != list(original[:4])):
            continue
        if list(_version(path.lstat())) != version:
            continue
        if version == records[name]['file_version']:
            continue
        records[name] = {**records[name], 'file_version': version}
        changed = True
    if changed:
        write_publication_ledger(root, serialize_publication_receipts(records))


def rebind_publication_version(root, relative, proof):
    root = Path(os.path.abspath(root))
    records = read_publication_receipts(root)
    if relative not in records:
        return False
    receipt = records[relative]
    version = list(proof['file_version'])
    if (proof['sha256'] != receipt['sha256']
            or list(_version((root / relative).lstat())) != version):
        return False
    records[relative] = {**receipt, 'file_version': version}
    write_publication_ledger(root, serialize_publication_receipts(records))
    return True


def _scope_token(state):
    scope = state.get('_source_scope')
    return get_snapshot_digest(scope) if scope is not None else None
