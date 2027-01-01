"""Single-export and export-set journals, guarded moves, and crash recovery."""
import base64
from collections.abc import Callable
import contextvars
import hashlib
import json
import os
import re
import stat
from typing import Any
from json_depth import loads_bounded
from contextlib import contextmanager
from pathlib import Path
from audio_take_history import _ensure_plain_path, _version
from export_file_io import PUBLICATION_JOURNAL, PUBLICATION_SET_JOURNAL
from project_scope_files import capture_scope_file
from windows_read_only_file import unlink_read_only_file

from geese_export_ledger import (
    MAX_ARTIFACT_HASH_BYTES,
    MAX_BOOK_METADATA_BYTES,
    MAX_PUBLICATION_JOURNAL_BYTES,
    MAX_PUBLICATION_ROWS,
    PUBLICATIONS_FILE,
    _JSON_INTEGER,
    _JSON_WHITESPACE,
    _is_hex_digest,
    _is_valid_receipt,
    _parse_publication_receipts,
    _receipt_key,
    read_publication_receipts,
    rebind_publication_version,
    serialize_publication_receipts,
    sync_parent_directory,
    write_atomic,
    write_publication_ledger,
)


JOURNAL_PHASES = ('intent', 'committed')


_EXPORT_RECORD_VERSION = 3  # The newest that this version of the app reads.


# What code that reads a damaged record can raise: wrong JSON, wrong types, missing or refused files.
_DAMAGE_ERRORS = (ArithmeticError, AttributeError, LookupError, OSError, RuntimeError, TypeError, ValueError)


class ExportSetChanged(ValueError):
    """A predecessor or staged member no longer matches the admitted set."""


class ExportCommitUncertain(OSError):
    """A visible commit decision still needs its directory sync."""


class ExportRecoveryPending(RuntimeError):
    """A failed publication left its intent journal and proposed ledger on disk.

    The terminal outcome must say recovery is pending, not report an ordinary
    cancellation: the guarded artifacts still belong to the unfinished
    transaction and the next book admission will replay the rollback.
    """


def _capture_proof(root, name, *, limit=MAX_ARTIFACT_HASH_BYTES, include_bytes=False,
                   allow_hardlinks=False):
    options = {'allow_hardlinks': True} if allow_hardlinks else {}
    proof, raw = capture_scope_file(root, name, limit=limit, include_bytes=include_bytes,
                                    **options)
    if not proof['exists']:
        return None, raw
    return {key: proof[key] for key in ('sha256', 'file_version')}, raw


def _is_valid_proof(proof, version_length):
    return (proof is None or (isinstance(proof, dict)
            and set(proof) == {'sha256', 'file_version'}
            and _is_hex_digest(proof['sha256'])
            and isinstance(proof['file_version'], list)
            and len(proof['file_version']) == version_length
            and all(type(value) is int for value in proof['file_version'])))


def _match_proof(actual, recorded):
    if actual is None or recorded is None:
        return actual is recorded
    version = recorded['file_version']
    return (actual['sha256'] == recorded['sha256']
            and actual['file_version'][:len(version)] == version)


def _get_version_after_rename(proof):
    return {**proof, 'file_version': proof['file_version'][:4]}


def _get_prior_ledger_raw(ledger):
    raw = ledger['original']
    if raw is not None:
        if not isinstance(raw, str) or len(raw) > 4 * ((MAX_BOOK_METADATA_BYTES + 2) // 3):
            raise ValueError('Export journal has invalid original ledger bytes.')
        raw = base64.b64decode(raw, validate=True)
        if len(raw) > MAX_BOOK_METADATA_BYTES:
            raise ValueError('Export journal original ledger exceeds its bound.')
    return raw


def _validate_ledger_journal(ledger):
    if (not isinstance(ledger, dict) or set(ledger) != {'original', 'original_sha256', 'writes'}
            or not isinstance(ledger['writes'], list) or not 1 <= len(ledger['writes']) <= 2
            or not _is_valid_proof(ledger['writes'][0], 5)
            or (len(ledger['writes']) == 2 and not _is_valid_proof(ledger['writes'][1], 4))):
        raise ValueError('Invalid export ledger rollback evidence.')
    raw = _get_prior_ledger_raw(ledger)
    digest = hashlib.sha256(raw).hexdigest() if raw is not None else None
    if (digest != ledger['original_sha256']
            or len(ledger['writes']) == 1 and (ledger['writes'][0] or {}).get('sha256') != digest):
        raise ValueError('Export journal original ledger changed.')
    return _parse_publication_receipts(raw)


def _get_ledger_intent(root):
    proof, raw = _capture_proof(root, PUBLICATIONS_FILE, limit=MAX_BOOK_METADATA_BYTES,
                               include_bytes=True)
    records = _parse_publication_receipts(raw)
    return {'original': base64.b64encode(raw).decode('ascii') if raw is not None else None,
            'original_sha256': proof['sha256'] if proof is not None else None,
            'writes': [proof]}, records


def _get_owned_ledger(root, ledger):
    current, raw = _capture_proof(root, PUBLICATIONS_FILE, limit=MAX_BOOK_METADATA_BYTES,
                                 include_bytes=True)
    if not any(_match_proof(current, known) for known in ledger['writes']):
        raise ValueError('Export receipt ledger changed outside publication.')
    return current, raw


def _require_publication_version(root, name, proof, *, allow_hardlinks=False):
    path = _ensure_plain_path(root / name, root)
    try:
        info = path.lstat()
    except FileNotFoundError:
        if proof is None:
            return
        raise ValueError('Export file disappeared during publication.') from None
    if (proof is None or not stat.S_ISREG(info.st_mode) or info.st_nlink < 1
            or (not allow_hardlinks and info.st_nlink != 1)
            or list(_version(info)) != proof['file_version']):
        raise ValueError('Export file changed during publication.')
    return info


def _write_export_journal(root, name, record, before_replace=None):
    payload = serialize_publication_receipts(record)
    if len(payload) > MAX_PUBLICATION_JOURNAL_BYTES:
        raise ValueError('Export publication journal exceeds its bound.')
    write_atomic(root, name, payload, before_replace=before_replace)


def _write_export_commit(root, name, record, read_journal, confirm, before_replace=None):
    try:
        _write_export_journal(root, name, record, before_replace=before_replace)
    except OSError:
        try:
            observed = read_journal(root)
        except (OSError, ValueError) as error:
            raise ExportCommitUncertain('Export commit is pending recovery.') from error
        if observed != record:
            if observed is not None and observed['phase'] == 'committed':
                raise ExportCommitUncertain('Export commit is pending recovery.')
            raise
        # The name is visible. Retry only the check and sync while the same
        # book lease and the original recovery evidence are still held.
        try:
            confirm(root, record)
        except (OSError, ValueError) as error:
            raise ExportCommitUncertain('Export commit is pending recovery.') from error


def _write_owned_ledger(root, raw, name, record):
    ledger = record['ledger']
    prior, current_raw = _get_owned_ledger(root, ledger)
    if current_raw == raw:
        return

    def authorize(staged):
        next_record = {**record, 'ledger': {**ledger, 'writes': [prior, staged]}}
        _write_export_journal(root, name, next_record)
        _require_publication_version(root, PUBLICATIONS_FILE, prior)

    if raw is None:
        authorize(None)
        (root / PUBLICATIONS_FILE).unlink()
        return

    def before_replace(staged, _raw):
        relative = _receipt_key(root, staged)[2]
        proof, _ = _capture_proof(root, relative, limit=MAX_BOOK_METADATA_BYTES)
        if proof is None or proof['sha256'] != hashlib.sha256(raw).hexdigest():
            raise ValueError('Staged export ledger changed before replacement.')
        authorize(_get_version_after_rename(proof))
        _require_publication_version(root, relative, proof)

    write_publication_ledger(root, raw, before_replace=before_replace)


def _skip_json_whitespace(text, offset=0):
    match = _JSON_WHITESPACE.match(text, offset)
    return offset if match is None else match.end()


def _json_member_spans(text, start):
    """Yield value offsets within an already parsed JSON object."""
    decoder = json.JSONDecoder()
    offset = _skip_json_whitespace(text, start + 1)
    while text[offset] != '}':
        key, key_end = decoder.raw_decode(text, offset)
        colon = _skip_json_whitespace(text, key_end)
        value_start = _skip_json_whitespace(text, colon + 1)
        _, value_end = decoder.raw_decode(text, value_start)
        yield key, value_start, value_end
        separator = _skip_json_whitespace(text, value_end)
        if text[separator] == '}':
            return
        offset = _skip_json_whitespace(text, separator + 1)


def _rewrite_ledger_versions(raw, versions):
    """Update only the numeric version tokens of rows whose files moved."""
    encoding = json.detect_encoding(raw)
    bom = b''
    if encoding in ('utf-16', 'utf-32'):
        size = 2 if encoding == 'utf-16' else 4
        bom, raw = raw[:size], raw[size:]
        encoding += '-le' if bom.startswith(b'\xff') else '-be'
    text = raw.decode(encoding)
    spans = {}
    for key, start, _end in _json_member_spans(text, _skip_json_whitespace(text)):
        if key in versions:
            spans[key] = {field: (begin, end)
                          for field, begin, end in _json_member_spans(text, start)}['file_version']
    cursor = 0
    output = []
    for key, (start, end) in sorted(spans.items(), key=lambda item: item[1]):
        numbers = iter(versions[key])
        output.extend((text[cursor:start],
                       _JSON_INTEGER.sub(lambda _match: str(next(numbers)), text[start:end])))
        cursor = end
    output.append(text[cursor:])
    return bom + ''.join(output).encode(encoding)


def _restore_owned_ledger(root, name, record, restored):
    raw = _get_prior_ledger_raw(record['ledger'])
    records = _parse_publication_receipts(raw)
    changed = {}
    for key, proof in restored.items():
        prior = records[key]
        if proof['sha256'] != prior['sha256']:
            raise ValueError('Restored export disagrees with its prior receipt.')
        _require_publication_version(root, key, proof,
            allow_hardlinks=name == PUBLICATION_SET_JOURNAL and _allows_linked_predecessor(key))
        if proof['file_version'] != prior['file_version']:
            changed[key] = proof['file_version']
    if changed:
        raw = _rewrite_ledger_versions(raw, changed)
    _write_owned_ledger(root, raw, name, record)


def read_publication_journal(root):
    root = Path(os.path.abspath(root))
    proof, raw = capture_scope_file(root, PUBLICATION_JOURNAL,
        limit=MAX_PUBLICATION_JOURNAL_BYTES, include_bytes=True)
    if not proof['exists']:
        return None
    record = loads_bounded(raw)
    expected = {'version', 'phase', 'target', 'backup', 'staged',
                'staged_sha256', 'prior', 'prior_existed', 'prior_sha256',
                'prior_eligible'}
    if isinstance(record, dict) and record.get('version') == 3:
        expected |= {'ledger', 'before', 'new', 'copy'}
    if (not isinstance(record, dict) or set(record) != expected
            or record['version'] not in (2, 3) or record['phase'] not in JOURNAL_PHASES):
        raise ValueError('Export publication journal needs inspection.')
    target_name = record['target']
    if (not isinstance(target_name, str) or not target_name
            or Path(target_name).is_absolute() or '..' in Path(target_name).parts
            or Path(target_name).as_posix() != target_name):
        raise ValueError('Export publication journal needs inspection.')
    if record['backup']:
        name = record['backup']
        if name != Path(name).name or not name.startswith('.export-previous-'):
            raise ValueError('Export publication journal needs inspection.')
        if Path(name).as_posix() != name:
            raise ValueError('Export publication journal needs inspection.')
    if (not _is_hex_digest(record['staged_sha256'])
            or type(record['prior_existed']) is not bool
            or (record['prior_sha256'] is not None
                and not _is_hex_digest(record['prior_sha256']))
            or (record['prior'] is not None
                and not _is_valid_receipt(record['prior']))
            or type(record['prior_eligible']) is not bool):
        raise ValueError('Export publication journal needs inspection.')
    if record['version'] == 3:
        records = _validate_ledger_journal(record['ledger'])
        if (records.get(target_name) != record['prior']
                or not _is_valid_proof(record['before'], 5)
                or not _is_valid_proof(record['new'], 4) or record['new'] is None
                or record['new']['sha256'] != record['staged_sha256']
                or not _is_valid_proof(record['copy'], 4)
                or (record['before'] is not None) != record['prior_existed']
                or (record['before'] or {}).get('sha256') != record['prior_sha256']
                or (record['copy'] is not None
                    and record['copy']['sha256'] != record['prior_sha256'])
                or record['prior_eligible'] and (record['prior'] is None
                    or record['before'] != {key: record['prior'][key]
                                             for key in ('sha256', 'file_version')})):
            raise ValueError('Export publication target evidence needs inspection.')
    return record


def bounded_artifact_proof(root, name):
    root = Path(os.path.abspath(root))
    path = _ensure_plain_path(root / name, root)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_ARTIFACT_HASH_BYTES:
        raise ValueError('Export artifact is not a bounded regular file.')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
        version = list(_version(os.fstat(stream.fileno())))
    if list(_version(path.lstat())) != version:
        raise ValueError('Export artifact changed while recording its proof.')
    return {'sha256': digest.hexdigest(), 'file_version': version}


def _allows_linked_predecessor(target):
    # Replacing this supported local EPUB name must preserve sibling links.
    # The replacement, receipt ledger and journal remain single-link files.
    return target == 'readaloud.epub'


def read_set_journal(root):
    root = Path(os.path.abspath(root))
    proof, raw = capture_scope_file(root, PUBLICATION_SET_JOURNAL,
        limit=MAX_PUBLICATION_JOURNAL_BYTES, include_bytes=True)
    if not proof['exists']:
        return None
    record = loads_bounded(raw)
    if (not isinstance(record, dict) or record.get('version') not in (2, 3)
            or record.get('phase') not in (*JOURNAL_PHASES, 'settled')
            or not isinstance(record.get('members'), list)
            or len(record['members']) > MAX_PUBLICATION_ROWS):
        raise ValueError('Export set publication journal needs inspection.')
    records = _validate_ledger_journal(record.get('ledger')) if record['version'] == 3 else None
    for member in record['members']:
        fields = {'target', 'backup', 'existed', 'prior', 'prior_eligible', 'prior_sha256'}
        if record['version'] == 3 and isinstance(member, dict) and 'before' in member:
            fields |= {'before', 'new'}
            if 'source' in member:
                fields |= {'source', 'parents'}
        if (not isinstance(member, dict)
                or set(member) != fields
                or type(member['existed']) is not bool
                or type(member['prior_eligible']) is not bool):
            raise ValueError('Export set publication journal needs inspection.')
        for name in ('target', 'backup', 'source') if 'source' in member else ('target', 'backup'):
            value = member[name]
            if (not isinstance(value, str) or not value or Path(value).is_absolute()
                    or '\\' in value or '\x00' in value or Path(value).anchor
                    or not Path(value).parts
                    or '..' in Path(value).parts or Path(value).as_posix() != value):
                raise ValueError('Export set publication journal needs inspection.')
        if (member['prior'] is not None and not _is_valid_receipt(member['prior'])
                or (member['prior_sha256'] is not None
                    and not _is_hex_digest(member['prior_sha256']))):
            raise ValueError('Export set publication journal needs inspection.')
        if records is not None and records.get(member['target']) != member['prior']:
            raise ValueError('Export set prior receipt disagrees with its ledger snapshot.')
        if 'before' in member and (not _is_valid_proof(member['before'], 5)
                or not _is_valid_proof(member['new'], 4) or member['new'] is None
                or (member['before'] is not None) != member['existed']
                or (member['before'] or {}).get('sha256') != member['prior_sha256']
                or member['prior_eligible'] and (member['prior'] is None or
                    member['before'] != {key: member['prior'][key]
                                         for key in ('sha256', 'file_version')})):
            raise ValueError('Export set target evidence needs inspection.')
        if 'source' in member:
            names = {member[key] for key in ('target', 'backup', 'source')}
            parents = member['parents']
            if (len(names) != 3 or not isinstance(parents, dict) or set(parents) != names
                    or any(not isinstance(chain, list) or len(chain) != len(Path(name).parts)
                           or any(not isinstance(pair, list) or len(pair) != 2
                                  or any(type(value) is not int or value < 0 for value in pair)
                                  for pair in chain)
                           for name, chain in parents.items())):
                raise ValueError('Export set parent evidence needs inspection.')
    if record['phase'] == 'settled' and (
            record['version'] != 3 or _get_registered_set_stage(record) is None):
        raise ValueError('Settled export set has no registered staging evidence.')
    return record


def _get_export_record_reason(root, name, error):
    """Why nothing can act on this record: 'folder' | 'newer' | 'damaged'."""
    if isinstance(error, OSError):
        return 'folder'
    try:
        _proof, raw = capture_scope_file(root, name, limit=MAX_PUBLICATION_JOURNAL_BYTES, include_bytes=True)
        version = loads_bounded(raw)['version']
    except _DAMAGE_ERRORS:
        return 'damaged'
    return 'newer' if type(version) is int and version > _EXPORT_RECORD_VERSION else 'damaged'


def get_waiting_export_fault(root):
    """-> the error for each record that is still there after a try to settle it, or None (#3958).

    One rule for every cause. A try can fail because a file is busy now, or for
    good because someone changed, moved or closed a file. The app can't tell
    these apart in every case, so it always says how to go on."""
    from book_state_transaction import ExportUnsettledError, has_export_record
    if not has_export_record(root):
        return None
    files = [name for name in (PUBLICATION_JOURNAL, PUBLICATION_SET_JOURNAL) if os.path.lexists(Path(root) / name)]
    return ExportUnsettledError('it is still there after a try to finish or undo the export', files, 'waiting')


def _read_valid_export_record(read, root):
    """-> the record, or None if it is damaged. For a reader: an export counts only if its receipt matches too."""
    try:
        return read(root)
    except _DAMAGE_ERRORS:
        return None


def read_valid_set_journal(root):
    return _read_valid_export_record(read_set_journal, root)


def _get_registered_set_stage(record):
    from export_staging_retirement import DIRECTORY

    members = record['members']
    if not members or 'source' not in members[0]:
        return None
    stage = Path(members[0]['source']).parent
    if len(stage.parts) < 3 or stage.parent.parent.name != DIRECTORY:
        return None
    if stage.name != 'stage' or re.fullmatch(r'[0-9a-f]{32}', stage.parent.name) is None:
        raise ValueError('Invalid export set staging location.')
    expected = members[0]['parents'][members[0]['source']]
    for member in members:
        if 'source' not in member:
            raise ValueError('Export set staging evidence disagrees.')
        source, backup, target = (Path(member[key]) for key in ('source', 'backup', 'target'))
        if (source.parent != stage or backup.parent != stage / 'old'
                or target.parent != stage.parents[2]
                or member['parents'][member['source']] != expected
                or member['parents'][member['backup']][:-1] != expected
                or member['parents'][member['target']] != expected[:-3]):
            raise ValueError('Export set staging evidence disagrees.')
    return stage, expected


def is_export_set_pending(record):
    return (record is not None and (record['phase'] != 'committed'
            or any('source' in member for member in record['members'])))


def _check_export_set_commit(root, record, *, verify_backups=False):
    _owned, raw = _get_owned_ledger(root, record['ledger'])
    receipts = _parse_publication_receipts(raw)
    for member in record['members']:
        if 'source' in member:
            _require_set_parents(root, member, (member['target'],))
            receipt = receipts.get(member['target'])
            if not receipt or not _match_proof(receipt, member['new']):
                raise ExportSetChanged('Export set receipt changed before commit.')
            _require_set_version(root, member['target'], receipt)
            if verify_backups and member['before'] is not None:
                _require_set_parents(root, member, (member['backup'],))
                saved, _ = _capture_proof(root, member['backup'],
                    allow_hardlinks=_allows_linked_predecessor(member['target']))
                if not _match_proof(saved, _get_version_after_rename(member['before'])):
                    raise ExportSetChanged('Export set backup changed before commit.')


def _confirm_export_set_commit(root, record):
    if record['version'] == 3:
        _check_export_set_commit(root, record)
    sync_parent_directory(root)


def _require_set_version(root, name, proof, *, allow_hardlinks=False):
    try:
        return _require_publication_version(root, name, proof, allow_hardlinks=allow_hardlinks)
    except ValueError as error:
        raise ExportSetChanged('Export set member changed during publication.') from error


def _require_set_parents(root, member, names=None):
    from ghislaine_book_path_identity import _capture_target_parent_identities_path

    parents = member['parents']
    if any(_capture_target_parent_identities_path(root, name) != parents[name]
           for name in (parents if names is None else names)):
        raise ExportSetChanged('Export set parent changed during publication.')


_FORWARD_MOVE_VALIDATOR: contextvars.ContextVar[Callable[[], Any] | None] = contextvars.ContextVar(
    'export_forward_move_validator', default=None)


@contextmanager
def _forward_export_move():
    """Authorize only forward publication moves for the enclosed call.

    Recovery performs its own independently authorized moves and must not be
    refused by a stop that only fences new publication. Keeping this as a
    context value leaves ``_move_guarded_set_file``'s call signature stable
    for existing callers and fixtures.
    """
    from audio_generation_owner import ensure_audio_generation_commit_active
    token = _FORWARD_MOVE_VALIDATOR.set(ensure_audio_generation_commit_active)
    try:
        yield
    finally:
        _FORWARD_MOVE_VALIDATOR.reset(token)


def _move_guarded_set_file(root, member, source, destination, proof):
    from ghislaine_book_exchange import _move
    linked = (_allows_linked_predecessor(member['target'])
              and (source == member['backup'] or destination == member['backup']))
    info = _require_set_version(root, source, proof, allow_hardlinks=linked)
    source_identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
                       info.st_mode, info.st_nlink)
    parents = member['parents']
    try:
        _move(root / source, root / destination, exclusive=True, anchor=root,
              anchor_identity=tuple(parents[source][0]),
              source_parent_identity=parents[source], destination_parent_identity=parents[destination],
              expected_source_identity=source_identity,
              before_move=_FORWARD_MOVE_VALIDATOR.get())
    except (FileExistsError, ValueError) as error:
        raise ExportSetChanged('Export set member changed during its move.') from error


def publish_export_set_member(root, member, report):
    """Move each admitted object exclusively, then verify what actually moved."""
    from audio_generation_owner import ensure_audio_generation_commit_active
    # Revalidate exact ownership at the publication boundary: the set journal
    # already contains intent, but the captured owner is no longer serialized
    # across its yield, so a cancel or claim replacement here must refuse the
    # move (including a reused/manifest-only set) before any target changes.
    ensure_audio_generation_commit_active()
    root = Path(os.path.abspath(root))
    target, backup, source = (member[key] for key in ('target', 'backup', 'source'))
    before = member['before']
    _require_set_version(root, target, before,
                         allow_hardlinks=_allows_linked_predecessor(target))
    if before is not None:
        # Identity above is prepared; recheck exact ownership immediately
        # before the first forward mutation. The restore move inside the
        # failure branch below is recovery and must remain authorized (R13).
        from audio_generation_owner import ensure_audio_generation_commit_active
        ensure_audio_generation_commit_active()
        # The lowest exclusive move repeats this after its own blocking
        # descriptor/parent/identity preparation (F03).
        with _forward_export_move():
            _move_guarded_set_file(root, member, target, backup, before)
        saved = {'file_version': list(_version((root / backup).lstat()))}
        if saved['file_version'][:4] != before['file_version'][:4]:
            # POSIX no-overwrite protects the destination, but cannot bind
            # the source inode atomically. Keep a substituted object intact.
            if not os.path.lexists(root / target):
                _move_guarded_set_file(root, member, backup, target, saved)
            raise ExportSetChanged('Export set predecessor changed during backup.')
    from audio_generation_owner import ensure_audio_generation_commit_active
    ensure_audio_generation_commit_active()
    with _forward_export_move():
        _move_guarded_set_file(root, member, source, target, report)
    version = list(_version((root / target).lstat()))
    if version[:4] != member['new']['file_version']:
        raise ExportSetChanged('Export set output changed during publication.')
    _require_set_version(root, target, {'file_version': version})
    return {**report, 'file_version': version}


def read_prior_export_set_member(root, member):
    """Read the bounded prior member from its original or journaled backup."""
    if not member['existed']:
        return None
    for name in (member['backup'], member['target']):
        proof, raw = _capture_proof(root, name, limit=MAX_BOOK_METADATA_BYTES,
                                   include_bytes=True)
        if proof is None or proof['sha256'] != member['prior_sha256']:
            continue
        if 'before' not in member or _match_proof(proof, _get_version_after_rename(member['before'])):
            return raw
    raise ValueError('Export set prior member cannot be verified.')


def _get_export_rollback_plan(root, target, backup, before, new, restored, *,
                              allow_foreign=False, allow_hardlinks=False):
    proof, _ = _capture_proof(root, target, allow_hardlinks=allow_hardlinks)
    saved, _ = _capture_proof(root, backup, allow_hardlinks=allow_hardlinks)
    if saved is not None and not _match_proof(saved, restored):
        raise ValueError('Export rollback backup changed outside publication.')
    if _match_proof(proof, before) or restored is not None and _match_proof(proof, restored):
        return proof, saved, 'keep'
    if proof is not None and not _match_proof(proof, new):
        if allow_foreign and saved is None:
            return proof, saved, 'independent'
        raise ValueError('Export target changed outside publication.')
    if before is not None:
        if saved is None:
            raise ValueError('Export rollback backup is missing.')
        return proof, saved, 'restore'
    return proof, saved, 'remove'


def _apply_export_rollback_plan(root, target, backup, plan):
    proof, saved, action = plan
    _require_publication_version(root, target, proof)
    if action == 'restore':
        _require_publication_version(root, backup, saved)
        os.replace(root / backup, root / target)
        proof, _ = _capture_proof(root, target)
        if not _match_proof(proof, _get_version_after_rename(saved)):
            raise ValueError('Restored export changed during rollback.')
    elif action == 'remove':
        (root / target).unlink()
        proof = None
    return proof


def _apply_guarded_set_rollback(root, member, plan):
    current, saved, action = plan
    target, backup, source = (member[key] for key in ('target', 'backup', 'source'))
    if action == 'independent':
        return None
    if action == 'keep':
        _require_set_version(root, target, current,
                             allow_hardlinks=_allows_linked_predecessor(target))
        return current
    if current is not None:
        _move_guarded_set_file(root, member, target, source, current)
        parked, _ = _capture_proof(root, source)
        if not _match_proof(parked, _get_version_after_rename(current)):
            if parked is not None and not os.path.lexists(root / target):
                _move_guarded_set_file(root, member, source, target, parked)
            raise ExportSetChanged('Export set target changed during rollback.')
    if action == 'remove':
        return None
    _move_guarded_set_file(root, member, backup, target, saved)
    proof, _ = _capture_proof(root, target, allow_hardlinks=_allows_linked_predecessor(target))
    if not _match_proof(proof, _get_version_after_rename(saved)):
        raise ExportSetChanged('Export set backup changed during rollback.')
    return proof


def _recover_owned_set(root, record, *, cleanup_stage):
    _get_owned_ledger(root, record['ledger'])
    members = record['members']
    plans = {}
    blocked = set()
    for member in members:
        if 'before' in member:
            before = member['before']
            target = member['target']
            try:
                guarded = 'source' in member
                if guarded:
                    _require_set_parents(root, member)
                plans[target] = _get_export_rollback_plan(
                    root, target, member['backup'], before, member['new'],
                    _get_version_after_rename(before) if before is not None else None,
                    allow_foreign=guarded,
                    allow_hardlinks=guarded and _allows_linked_predecessor(target))
            except ValueError:
                if not guarded:
                    raise
                # Roll back proven members without touching the conflicting
                # name or releasing the set-wide recovery fence.
                blocked.add(target)
    restored = {}
    for member in members:
        target, backup = member['target'], member['backup']
        if target in blocked:
            continue
        if target in plans:
            if 'source' in member:
                try:
                    proof = _apply_guarded_set_rollback(root, member, plans[target])
                except ValueError:
                    blocked.add(target)
                    continue
            else:
                proof = _apply_export_rollback_plan(root, target, backup, plans[target])
        else:
            # Compatibility for intents created without a staged version.
            backup_proof, _ = _capture_proof(root, backup)
            proof, _ = _capture_proof(root, target)
            if backup_proof is not None and backup_proof['sha256'] == member['prior_sha256']:
                os.replace(root / backup, root / target)
                proof, _ = _capture_proof(root, target)
            elif not member['existed'] and proof is not None:
                raise ValueError('Export set cannot prove the new target belongs to this intent.')
            if (proof or {}).get('sha256') != member['prior_sha256']:
                raise ValueError('Export set rollback target changed.')
        if member['prior_eligible'] and member['prior'] is not None and proof is not None:
            restored[target] = proof
    _restore_owned_ledger(root, PUBLICATION_SET_JOURNAL, record, restored)
    if blocked:
        return False
    retire_set_journal(root, (member['target'] for member in members),
                       cleanup_stage=cleanup_stage)
    return True


def recover_set_journal(root, *, raise_rollback_error=False, cleanup_stage=True):
    root = Path(os.path.abspath(root))
    record = read_set_journal(root)
    if record is None:
        return False
    if record['phase'] == 'settled':
        try:
            retire_set_journal(root, cleanup_stage=True)
        except (OSError, ValueError):
            return False
        return True
    if record['phase'] == 'committed':
        try:
            _confirm_export_set_commit(root, record)
            for member in record['members']:
                if 'source' in member and os.path.lexists(root / member['backup']):
                    _require_set_parents(root, member, (member['backup'],))
                _remove_publication_backup(root, member['backup'], member['prior_sha256'],
                                           member.get('before'),
                                           allow_hardlinks=_allows_linked_predecessor(member['target']))
            retire_set_journal(root, cleanup_stage=cleanup_stage)
        except (OSError, ValueError):
            return False
        return True
    if record['version'] == 3:
        try:
            return _recover_owned_set(root, record, cleanup_stage=cleanup_stage)
        except OSError:
            if raise_rollback_error:
                raise
            return False
    records = read_publication_receipts(root)
    current_records = dict(records)
    for member in record['members']:
        if member['prior'] is None:
            records.pop(member['target'], None)
        else:
            records[member['target']] = member['prior']
    verified = True
    if records != current_records:
        try:
            write_publication_ledger(root, serialize_publication_receipts(records))
        except OSError:
            verified = False
    for member in record['members']:
        target, backup = root / member['target'], root / member['backup']
        try:
            _ensure_plain_path(target, root)
            _ensure_plain_path(backup, root)
        except ValueError:
            verified = False
            break
        if backup.is_file():
            os.replace(backup, target)
        proof, _raw = capture_scope_file(root, member['target'],
            limit=MAX_ARTIFACT_HASH_BYTES) if target.is_file() else (None, None)
        if member['existed'] is False:
            if proof is not None:
                target.unlink(missing_ok=True)
                proof = None
        elif (proof is None or proof['sha256'] != member['prior_sha256']):
            verified = False
            continue
        if (member['prior_eligible'] and proof is not None
                and member['prior'] is not None):
            try:
                rebind_publication_version(root, member['target'], proof)
            except OSError:
                verified = False
    if verified:
        try:
            retire_set_journal(root, (member['target'] for member in record['members']))
        except OSError:
            return False
    return verified


def recover_failed_export_set(root, staging_path):
    """Keep a publication failure distinct from a failed recovery attempt."""
    try:
        return recover_set_journal(root, raise_rollback_error=True, cleanup_stage=False)
    except (OSError, ValueError) as rollback_error:
        raise RuntimeError(f'Export rollback failed; recovery files kept at {staging_path}: '
                           f'{rollback_error}') from rollback_error


def get_export_set_cleanup_pending_detail(staging_path):
    return f'Export committed; pending recovery. Recovery files kept at {staging_path}.'


def get_export_set_rollback_pending_detail(staging_path):
    """Phase-specific outcome when an interrupted undo did not finish.

    The intent journal, backups and external bytes are preserved; the next
    book admission attempts recovery. This is deliberately distinct from both
    an ordinary cancellation (which finished its rollback) and a committed
    export whose cleanup is pending.
    """
    return (f'Export rollback is pending recovery; the next book admission '
            f'will attempt it. Recovery files kept at {staging_path}.')


def _sync_export_target_parents(root, targets):
    parents = {}
    for target in targets:
        parents.setdefault(Path(target).parent, target)
    for parent, target in parents.items():
        if parent != Path('.'):
            sync_parent_directory(root, target)


def retire_set_journal(root, restored_targets=(), *, cleanup_stage=False):
    # Retry this even when a prior attempt moved the backup away before its
    # directory sync. A verified target alone does not prove durable rename.
    _sync_export_target_parents(root, restored_targets)
    sync_parent_directory(root)
    if cleanup_stage:
        record = read_set_journal(root)
        registered = _get_registered_set_stage(record) if record is not None else None
        if registered is not None:
            from ghislaine_book_path_identity import _capture_target_parent_identities_path
            from export_staging import retire_settled_export_staging

            stage, expected = registered
            # The registry remains after success. A missing slot or stage can
            # be a prior retirement step, but a replaced ancestor is foreign.
            chain = _capture_target_parent_identities_path(root, (stage / 'owner').as_posix())
            if chain[:-2] != expected[:-2]:
                raise OSError('Export staging registry changed during settlement.')
            if record['phase'] != 'settled':
                # Media and ledger are settled. Retry now needs only the stage
                # identities, even after partially removing the stage or slot.
                _write_export_journal(root, PUBLICATION_SET_JOURNAL,
                                      {**record, 'phase': 'settled'})
            retire_settled_export_staging(Path(root) / stage, expected[-4:])
    (Path(root) / PUBLICATION_SET_JOURNAL).unlink(missing_ok=True)
    sync_parent_directory(root)


def write_publication_journal(root, record):
    _write_export_journal(root, PUBLICATION_JOURNAL, record)


def _remove_publication_backup(root, name, sha256, expected=None, *, allow_hardlinks=False):
    if name is None:
        return
    proof, _ = _capture_proof(root, name, allow_hardlinks=allow_hardlinks)
    if proof is None:
        return
    if (proof['sha256'] != sha256 or expected is not None
            and not _match_proof(proof, _get_version_after_rename(expected))):
        raise ValueError('Export backup changed outside publication.')
    _require_publication_version(root, name, proof, allow_hardlinks=allow_hardlinks)
    unlink_read_only_file(root / name)


def _confirm_single_export_commit(root, record):
    if record['version'] == 3:
        _, raw = _get_owned_ledger(root, record['ledger'])
        receipt = _parse_publication_receipts(raw).get(record['target'])
        if receipt is None or not _match_proof(receipt, record['new']):
            raise ValueError('Published export receipt changed after commit.')
        _require_publication_version(root, record['target'], receipt)
    sync_parent_directory(root)


def recover_publication_journal(root):
    root = Path(os.path.abspath(root))
    record = read_publication_journal(root)
    if record is None:
        return False
    target_name = record['target']
    target = root / target_name
    backup = root / record['backup'] if record['backup'] else None
    prior = record['prior']
    phase = record['phase']
    if phase == 'committed':
        try:
            _confirm_single_export_commit(root, record)
            _remove_publication_backup(root, record['backup'], record['prior_sha256'],
                                       record.get('copy'))
            (root / PUBLICATION_JOURNAL).unlink(missing_ok=True)
            sync_parent_directory(root)
        except OSError:
            return False
        return True
    if record['version'] == 3:
        try:
            _get_owned_ledger(root, record['ledger'])
            plan = _get_export_rollback_plan(root, target_name, record['backup'],
                                             record['before'], record['new'], record['copy'])
            proof = _apply_export_rollback_plan(root, target_name, record['backup'], plan)
            restored = {target_name: proof} if record['prior_eligible'] else {}
            _restore_owned_ledger(root, PUBLICATION_JOURNAL, record, restored)
            # A copy still present was proven before any rollback mutation.
            if plan[2] == 'keep' and plan[1] is not None:
                _require_publication_version(root, record['backup'], plan[1])
                unlink_read_only_file(backup)
            sync_parent_directory(root, target_name)
            sync_parent_directory(root)
            (root / PUBLICATION_JOURNAL).unlink()
            sync_parent_directory(root)
        except OSError:
            return False
        return True
    target_proof = None
    if target.is_file():
        target_proof, _raw = capture_scope_file(root, target_name,
            limit=MAX_ARTIFACT_HASH_BYTES)
    current = read_publication_receipts(root).get(target_name)
    ledger_changed = current != prior
    new_ledger = ledger_changed and current is not None
    if backup is not None and backup.is_file():
        if new_ledger or target is None or not target.is_file():
            os.replace(backup, target)
        else:
            unlink_read_only_file(backup, missing_ok=True)
    elif (not record['prior_existed'] and target.is_file()
            and ledger_changed and target_proof is not None
            and target_proof['sha256'] == record['staged_sha256']):
        target.unlink(missing_ok=True)
    verified = True
    try:
        records = read_publication_receipts(root)
        current_records = dict(records)
        if prior is None:
            records.pop(target_name, None)
        else:
            records[target_name] = prior
        if records != current_records:
            write_publication_ledger(root, serialize_publication_receipts(records))
    except OSError:
        verified = False
    if target.is_file():
        proof, _raw = capture_scope_file(root, target_name,
            limit=MAX_ARTIFACT_HASH_BYTES)
        if (record['prior_eligible'] and prior is not None
                and proof['sha256'] == prior['sha256']):
            try:
                if not rebind_publication_version(root, target_name, proof):
                    verified = False
            except OSError:
                verified = False
    if verified:
        try:
            _remove_publication_backup(root, record['backup'], record['prior_sha256'])
            sync_parent_directory(root)
            (root / PUBLICATION_JOURNAL).unlink(missing_ok=True)
            sync_parent_directory(root)
        except OSError:
            return False
        return True
    return False
