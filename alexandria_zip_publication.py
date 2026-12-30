"""Recoverable publication and native reader admission for Preparer ZIP families."""
from contextlib import contextmanager, ExitStack
import errno
import hashlib
import json
import logging
import lzma
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import zipfile
import zlib

from alexandria_file_lock import acquire_exclusive_file_lock, open_lock_file, release_exclusive_file_lock
from alexandria_run_manifest import (RunStateError, ZIP_NAME_MAX_BYTES, sync_run_directory, load_json_record,
                                    write_json_atomic, get_file_identity, is_link_or_junction)


class ZipPublicationError(RunStateError):
    """A ZIP family is busy or requires preserved publication evidence."""


class ZipFamilyBusyError(ZipPublicationError):
    """Another program uses the ZIP family at this moment."""


class ZipLockPathError(ZipPublicationError):
    """A folder, a link or another special file has the name of a ZIP lock."""


JOURNAL_SUFFIX = '.volumes.pending.json'
MANIFEST_SUFFIX = '.volumes.json'
logger = logging.getLogger(__name__)


# AFTER-PY310: import compression.zstd directly (3.14)
_zstd_error = getattr(getattr(zipfile, "zstd", None), "ZstdError", None)
_EXTRA_CORRUPT_ZIP_ERRORS = (
    (_zstd_error,)
    if isinstance(_zstd_error, type) and issubclass(_zstd_error, BaseException)
    else ()
)
_CORRUPT_ZIP_ERRORS = (
    OSError, zipfile.BadZipFile, RuntimeError, zlib.error, lzma.LZMAError, EOFError, *_EXTRA_CORRUPT_ZIP_ERRORS
)


METADATA_CHECK_CHUNK_BYTES = 4096
METADATA_CHECK_MAX_BYTES = 64 * 1024


def _has_non_empty_metadata(archive):
    """Stream metadata.jsonl in small chunks and stop at the first non-whitespace byte."""
    remaining = METADATA_CHECK_MAX_BYTES
    with archive.open("metadata.jsonl") as stream:
        while remaining > 0:
            chunk = stream.read(min(METADATA_CHECK_CHUNK_BYTES, remaining))
            if not chunk:
                return False
            if chunk.strip():
                return True
            remaining -= len(chunk)
    return False


def is_complete_dataset_zip_locked(path):
    """Check a Preparer dataset while the caller holds its ZIP family lock."""
    try:
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            return False
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            if "metadata.jsonl" not in names or not any(
                    name.startswith(("train/", "val/")) and name.endswith(".wav")
                    for name in names):
                return False
            return _has_non_empty_metadata(archive) and archive.testzip() is None
    except _CORRUPT_ZIP_ERRORS:
        return False


_STAGE_SUFFIX = '.volumes-stage-'
_STAGE_TEMP_RANDOM_BYTES = 8
_STAGE_SHORT_HASH_LEN = 16


def _get_short_stage_workspace_prefix(output):
    digest = hashlib.sha256(os.fsencode(output.name)).hexdigest()[:_STAGE_SHORT_HASH_LEN]
    return f'.{digest}{_STAGE_SUFFIX}'


def _get_stage_workspace_prefix(output):
    legacy = '.' + output.name + _STAGE_SUFFIX
    if len(os.fsencode(legacy)) + _STAGE_TEMP_RANDOM_BYTES <= ZIP_NAME_MAX_BYTES:
        return legacy
    return _get_short_stage_workspace_prefix(output)


def _is_stage_workspace_name(output, name):
    prefixes = ('.' + output.name + _STAGE_SUFFIX, _get_short_stage_workspace_prefix(output))
    return any(
        re.fullmatch(re.escape(prefix) + r'[a-zA-Z0-9_]+', name) is not None
        for prefix in prefixes
    )


def _get_output(path):
    output = Path(os.path.abspath(path))
    if '\\' in output.name:
        raise ZipPublicationError('Invalid ZIP output name')
    # Windows resolve() expands DOS short names, which are ordinary paths.
    # Inspect the named directory components instead of comparing spellings.
    for component in (*reversed(output.parents), output):
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue  # A publication destination may not exist yet.
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, 'st_file_attributes', 0)
                & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
            raise ZipPublicationError('ZIP output path must not contain a symlink')
    return output.resolve()


def _is_file_name(name):
    """A damaged record can hold text that no system call accepts."""
    try:
        return '\0' not in name and bool(os.fsencode(name))
    except UnicodeEncodeError:
        return False


def _get_names(output, names):
    if (not isinstance(names, list) or not names or len(set(names)) != len(names)
            or any(not isinstance(name, str) or not _is_file_name(name) or '/' in name or '\\' in name
                   or not name.endswith(output.suffix)
                   or not (name == output.name or name.startswith(output.stem + '_'))
                   for name in names)):
        raise ZipPublicationError(f'Invalid ZIP volume manifest: {output}')
    return names


def _get_hash(path):
    if path.is_symlink() or not stat.S_ISREG(path.stat().st_mode):
        raise ZipPublicationError(f'ZIP publication evidence must be a regular file: {path}')
    return get_file_identity(path)['sha256']


def _get_existing_hash(path):
    return _get_hash(path) if os.path.lexists(path) else None


def _get_manifest_names(output):
    manifest = Path(str(output) + MANIFEST_SUFFIX)
    if not os.path.lexists(manifest):
        return [output.name] if os.path.lexists(output) else []
    _get_hash(manifest)
    try:
        document = json.loads(manifest.read_text(encoding='utf-8'))
        return _get_names(output, document['volumes'])
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        raise ZipPublicationError(f'Invalid ZIP volume manifest: {manifest}') from error


@contextmanager
def _ensure_locks(output):
    handles = {}
    def acquire(names):
        for name in sorted(set(names)):
            if name in handles:
                continue
            lock = output.parent / ('.' + name + '.volumes.lock')
            try:
                descriptor = open_lock_file(lock)
            except OSError as error:
                # Linux calls a folder EISDIR, and Windows calls it access denied.
                if (error.errno in (errno.ELOOP, errno.EINVAL)
                        or os.path.exists(lock) and not os.path.isfile(lock)):
                    raise ZipLockPathError(f'ZIP publication lock must be a regular file without links: {lock}') from error
                raise
            try:
                acquire_exclusive_file_lock(descriptor)
            except OSError as error:
                os.close(descriptor)
                raise ZipFamilyBusyError(f'ZIP family is busy: {output.name}') from error
            handles[name] = descriptor
    try:
        acquire([output.name])
        yield acquire
    finally:
        failure = None
        for descriptor in reversed(list(handles.values())):
            try:
                release_exclusive_file_lock(descriptor)
            except OSError as error:
                failure = failure or error
            finally:
                try:
                    os.close(descriptor)
                except OSError as error:
                    failure = failure or error
        if failure is not None:
            raise failure


def _get_record_outputs(folder, suffix):
    """Return the output of each record of one kind in a folder."""
    return [record.with_name(record.name[:-len(suffix)]) for record in sorted(folder.glob('*' + suffix))
            if record.name != suffix]


def _get_other_claims(output, names, suffix):
    """Return the other outputs whose record of one kind can claim one of the names."""
    return [other for other in map(_get_output, _get_record_outputs(output.parent, suffix))
            if other != output and any(name == other.name or name.startswith(other.stem + '_') for name in names)]


def get_zip_archive_family(path):
    """Resolve a managed/pending family; legacy unmanifested ZIPs own themselves."""
    archive = _get_output(path)
    families = set()
    for marker in archive.parent.iterdir():
        suffix = (JOURNAL_SUFFIX if marker.name.endswith(JOURNAL_SUFFIX)
                  else MANIFEST_SUFFIX if marker.name.endswith(MANIFEST_SUFFIX) else None)
        if suffix is None or marker.name == suffix:
            continue
        output = _get_output(marker.with_name(marker.name[:-len(suffix)]))
        if not (archive.name == output.name or archive.stem.startswith(output.stem + '_')):
            continue
        if suffix == JOURNAL_SUFFIX or archive.name in _get_manifest_names(output):
            families.add(output)
    if len(families) > 1:
        raise ZipPublicationError(f'Ambiguous ZIP family: {archive.name}')
    return next(iter(families), archive)


def _is_gone(path):
    """A file on a drive that does not answer is not gone, so every other error reaches the caller."""
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    return False


def _is_listed_volume(path):
    """Say whether a volume belongs to a dataset with a list, for example story_2_vol01.zip to story_2.zip."""
    return get_zip_archive_family(path) != path or os.path.lexists(str(path) + MANIFEST_SUFFIX)


def _get_snapshot(output, names):
    files = {}
    for name in names:
        path = output.parent / name
        if path.is_symlink():
            raise ZipPublicationError(f'ZIP archive is a symlink: {path}')
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ZipPublicationError(f'ZIP archive is not a regular file: {path}')
        files[name] = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]
    return {'family': str(output), 'files': files,
            'manifest': _get_existing_hash(Path(str(output) + MANIFEST_SUFFIX))}


@contextmanager
def ensure_zip_family_readable(output_path, *, include_legacy_prefixes=False, skip_missing=False):
    """Hold native family admission through the caller's actual reads.

    A recorded volume that is gone raises FileNotFoundError, or is listed as 'missing' with skip_missing.
    """
    output = _get_output(output_path)
    journal = Path(str(output) + JOURNAL_SUFFIX)
    with _ensure_locks(output) as acquire:
        if os.path.lexists(journal):
            raise ZipPublicationError(f'ZIP publication recovery required: {output.name}')
        names = _get_manifest_names(output)
        legacy = not os.path.lexists(Path(str(output) + MANIFEST_SUFFIX))
        if include_legacy_prefixes and legacy:
            names = sorted(path.name for path in output.parent.iterdir()
                           if path.suffix == '.zip' and (path.name == output.name or path.stem.startswith(output.stem + '_'))
                           and path.is_file())  # Last: a read error of another book must not stop this one.
        acquire(names)
        if include_legacy_prefixes and legacy:
            for name in names:
                family = get_zip_archive_family(output.parent / name)
                if os.path.lexists(Path(str(family) + JOURNAL_SUFFIX)):
                    raise ZipPublicationError(f'ZIP publication recovery required: {family.name}')
        if skip_missing:
            missing = [name for name in names if _is_gone(output.parent / name)]
            yield {**_get_snapshot(output, [name for name in names if name not in missing]), 'missing': missing}
        else:
            yield _get_snapshot(output, names)


@contextmanager
def ensure_zip_archive_readable(path, expected=None):
    """Read one archive only within its captured, currently readable generation."""
    expectations = {str(path): expected} if expected is not None else None
    with ensure_zip_sources_readable([path], expectations) as snapshots:
        yield snapshots[str(path)]


@contextmanager
def ensure_zip_sources_readable(paths, expected=None, destination=None):
    """Admit every source family once, in deterministic order, through actual reads."""
    archives = {str(path): _get_output(path) for path in paths}
    families = {key: get_zip_archive_family(path) for key, path in archives.items()}
    if expected is not None and set(expected) != set(archives):
        raise ZipPublicationError('ZIP input snapshot does not match selected sources')
    with ExitStack() as stack:
        snapshots = {output: stack.enter_context(ensure_zip_family_readable(output))
                     for output in sorted(set(families.values()))}
        result = {}
        for key, path in archives.items():
            output = families[key]
            snapshot = snapshots[output]
            if path.name not in snapshot['files']:
                path.stat()  # Preserve native missing-source errors for legacy callers.
                raise ZipPublicationError(f'ZIP archive is not in the published family: {path.name}')
            if expected is not None and snapshot != expected[key]:
                raise ZipPublicationError(f'ZIP family changed since collection: {path.name}')
            if destination is not None:
                target = _get_output(destination)
                if target == output or (target.parent == output.parent and target.name in snapshot['files']):
                    raise ZipPublicationError('Merge destination belongs to a source ZIP family')
            result[key] = snapshot
        yield result


def get_zip_directory_snapshot(directory, *, skip_underscore=False, archive_filter=None):
    """Capture a whole input list under family admission, refusing pending families."""
    root = Path(directory)
    for marker in root.iterdir():
        if marker.name.endswith(JOURNAL_SUFFIX):
            raise ZipPublicationError(f'ZIP publication recovery required: {marker.name}')
    def get_paths():
        return sorted(path for path in root.iterdir()
                      if (not skip_underscore or not path.name.startswith('_'))
                      and (archive_filter(path) if archive_filter is not None
                           else path.suffix.lower() == '.zip'))
    paths = get_paths()
    with ensure_zip_sources_readable(paths) as snapshots:
        if paths != get_paths():
            raise ZipPublicationError('ZIP input list changed during collection')
        return snapshots


def _get_journal(output):
    journal = Path(str(output) + JOURNAL_SUFFIX)
    _get_hash(journal)
    try:
        document = load_json_record(journal)
        originals, replacements = document['originals'], document['replacements']
        workspace = document['workspace']
        manifest_name = output.name + MANIFEST_SUFFIX
        if (type(document['version']) is not int or document['version'] != 1 or document['output'] != output.name
                or document['phase'] not in ('prepared', 'cleanup', 'rolled_back')
                or not isinstance(originals, dict) or not isinstance(replacements, dict)
                or not isinstance(workspace, str)
                or not _is_stage_workspace_name(output, workspace)
                or manifest_name not in originals or manifest_name not in replacements):
            raise ValueError('Invalid journal structure')
        _get_names(output, [name for name in originals if name != manifest_name])
        _get_names(output, [name for name in replacements if name != manifest_name])
        if not set(replacements).issubset(originals):
            raise ValueError('Unclaimed replacement')
        for values, nullable in ((originals, True), (replacements, False)):
            if any(not (nullable and value is None) and
                   (not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value))
                   for value in values.values()):
                raise ValueError('Invalid evidence hash')
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        raise ZipPublicationError(f'Invalid ZIP publication journal: {journal}') from error
    return document


def _validate_evidence(output, document):
    """Inspect every location before recovery is allowed to change any of them."""
    workspace = output.parent / document['workspace']
    phase = document['phase']
    if is_link_or_junction(workspace) or (workspace.exists() and not workspace.is_dir()):
        raise ZipPublicationError(f'Invalid ZIP publication workspace: {workspace}')
    if not workspace.exists() and phase == 'prepared':
        raise ZipPublicationError(f'Missing ZIP publication workspace: {workspace}')
    allowed = {'previous', 'next'}
    if workspace.exists() and any(path.name not in allowed for path in workspace.iterdir()):
        raise ZipPublicationError('Unowned ZIP publication workspace entry')
    locations = {}
    for folder, hashes in (('previous', document['originals']), ('next', document['replacements'])):
        directory = workspace / folder
        if is_link_or_junction(directory) or (directory.exists() and not directory.is_dir()):
            raise ZipPublicationError(f'Invalid ZIP publication evidence directory: {directory}')
        if directory.exists() and any(path.name not in hashes for path in directory.iterdir()):
            raise ZipPublicationError('Unowned ZIP publication evidence entry')
    for name, original in document['originals'].items():
        replacement = document['replacements'].get(name)
        final = _get_existing_hash(output.parent / name)
        previous = _get_existing_hash(workspace / 'previous' / name)
        staged = _get_existing_hash(workspace / 'next' / name)
        if (previous is not None and previous != original
                or staged is not None and staged != replacement
                or final is not None and final not in (original, replacement)):
            raise ZipPublicationError(f'Edited or conflicting ZIP publication evidence: {name}')
        if phase == 'prepared':
            if original is not None and original not in (previous, final):
                raise ZipPublicationError(f'Missing original ZIP publication evidence: {name}')
            if replacement is not None and replacement not in (staged, final):
                raise ZipPublicationError(f'Missing replacement ZIP publication evidence: {name}')
            if staged is not None and final == replacement and (previous is not None or final != original):
                raise ZipPublicationError(f'Duplicate replacement ZIP evidence: {name}')
        elif phase == 'cleanup':
            if final != replacement:
                raise ZipPublicationError(f'Published ZIP family changed: {name}')
        elif final != original:
            raise ZipPublicationError(f'Restored ZIP family changed: {name}')
        locations[name] = (final, previous, staged)
    if phase == 'prepared':
        manifest_name = output.name + MANIFEST_SUFFIX
        def get_names_for_hash(digest, paths):
            for path in paths:
                if _get_existing_hash(path) == digest:
                    try:
                        return _get_names(output, json.loads(path.read_text(encoding='utf-8'))['volumes'])
                    except (ValueError, KeyError, TypeError, RecursionError) as error:
                        raise ZipPublicationError('Invalid recorded ZIP manifest') from error
            raise ZipPublicationError('Missing recorded ZIP manifest')
        new_names = get_names_for_hash(document['replacements'][manifest_name],
                                      [workspace / 'next' / manifest_name, output.parent / manifest_name])
        old_hash = document['originals'][manifest_name]
        old_names = (get_names_for_hash(old_hash, [workspace / 'previous' / manifest_name,
                                                 output.parent / manifest_name])
                     if old_hash is not None else [output.name])
        if (set(document['replacements']) != set(new_names + [manifest_name])
                or not set(document['originals']).issubset(old_names + new_names + [manifest_name])
                or not set(old_names if old_hash is not None else []).issubset(document['originals'])):
            raise ZipPublicationError('ZIP journal claims differ from recorded manifests')
    return workspace, locations


def _retire_publication(output, document):
    workspace, _ = _validate_evidence(output, document)
    if workspace.exists():
        shutil.rmtree(workspace)
        sync_run_directory(output.parent)
    Path(str(output) + JOURNAL_SUFFIX).unlink()
    sync_run_directory(output.parent)


def _recover_publication(output, document):
    workspace, locations = _validate_evidence(output, document)
    if document['phase'] == 'prepared':
        # Retain replacement evidence while restoring originals, so recovery can
        # itself be interrupted and repeat safely without borrowing other files.
        for name, replacement in document['replacements'].items():
            final, previous, staged = locations[name]
            original = document['originals'][name]
            if final == replacement and (previous is not None or final != original):
                if staged is not None:
                    raise ZipPublicationError(f'Duplicate replacement ZIP evidence: {name}')
                os.replace(output.parent / name, workspace / 'next' / name)
                sync_run_directory(output.parent)
                sync_run_directory(workspace / 'next')
        for name, original in document['originals'].items():
            backup = workspace / 'previous' / name
            if original is not None and backup.exists():
                os.replace(backup, output.parent / name)
                sync_run_directory(output.parent)
                sync_run_directory(workspace / 'previous')
        document = {**document, 'phase': 'rolled_back'}
        write_json_atomic(document, Path(str(output) + JOURNAL_SUFFIX))
    _retire_publication(output, document)


def _is_empty_orphan_stage_dir(entry):
    """Return True only for a real stage folder whose previous/ is empty and whose tree has no links or extra entries."""
    try:
        if is_link_or_junction(entry) or not stat.S_ISDIR(entry.lstat().st_mode):
            return False
        children = {child.name: child for child in entry.iterdir()}
    except OSError:
        return False
    if 'previous' not in children or not set(children).issubset({'previous', 'next'}):
        return False
    previous = children['previous']
    try:
        if is_link_or_junction(previous) or not stat.S_ISDIR(previous.lstat().st_mode):
            return False
        if any(previous.iterdir()):
            return False
        staged = children.get('next')
        if staged is not None:
            if is_link_or_junction(staged) or not stat.S_ISDIR(staged.lstat().st_mode):
                return False
            for item in staged.iterdir():
                if is_link_or_junction(item) or not stat.S_ISREG(item.lstat().st_mode):
                    return False
    except OSError:
        return False
    return True


def _log_stage_cleanup_error(error):
    reason = ' '.join((error.strerror or type(error).__name__).split()) or type(error).__name__
    logger.warning('Could not remove leftover ZIP staging folder (%s); leaving it in place.', reason)


def _remove_empty_stage_dirs(output):
    """Delete unjournaled stage folders of output that hold no moved originals. Caller holds output's lock."""
    journal = Path(str(output) + JOURNAL_SUFFIX)
    try:
        if not _is_gone(journal) or any(is_link_or_junction(part) for part in output.parents):
            return
        entries = sorted(output.parent.iterdir(), key=lambda path: path.name)
    except OSError as error:
        _log_stage_cleanup_error(error)
        return
    removed = False
    for entry in entries:
        if not _is_stage_workspace_name(output, entry.name) or not _is_empty_orphan_stage_dir(entry):
            continue
        try:
            shutil.rmtree(entry)
            removed = True
        except FileNotFoundError as error:
            try:
                if _is_gone(entry):
                    continue
            except OSError:
                pass
            _log_stage_cleanup_error(error)
        except OSError as error:
            _log_stage_cleanup_error(error)
    if removed:
        try:
            sync_run_directory(output.parent)
        except OSError as error:
            _log_stage_cleanup_error(error)


def ensure_recovered_zip_family(output_path):
    """Recover only a validated, stopped publisher's exact owned ZIP evidence."""
    output = _get_output(output_path)
    journal = Path(str(output) + JOURNAL_SUFFIX)
    with _ensure_locks(output) as acquire:
        if not _is_gone(journal):
            document = _get_journal(output)
            acquire([name for name in document['originals'] if name.endswith(output.suffix)])
            _recover_publication(output, document)
        _remove_empty_stage_dirs(output)


def ensure_recovered_zip_folder(folder):
    """Finish or undo every publication that a stop interrupted here. Return the errors of those that must wait."""
    errors = []
    for output in _get_record_outputs(Path(folder), JOURNAL_SUFFIX):
        try:
            ensure_recovered_zip_family(output)
        except (OSError, RunStateError) as error:
            errors.append(error)
    return errors


def _get_move_advice(output):
    """Say which files the user must move so that the name of the output is free again."""
    others = set()
    for other in _get_other_claims(output, [path.name for path in output.parent.iterdir()], MANIFEST_SUFFIX):
        others.add(other.name)
        try:
            others.update(_get_manifest_names(other))
        except ZipPublicationError:
            pass  # Its own run names it.
    stages = sorted(path.name for path in output.parent.glob('.*.volumes-stage-*')
                    if _is_stage_workspace_name(output, path.name))
    files = sorted(path.name for path in output.parent.iterdir()
                   if path.name in (output.name, output.name + JOURNAL_SUFFIX, output.name + MANIFEST_SUFFIX)
                   or path.name.startswith(output.stem + '_') and path.suffix == output.suffix and path.name not in others)
    advice = f'No file was changed. Move these to another folder, then start again: {", ".join(files + stages)}'
    if stages:
        advice += f'\nDo not delete {" or ".join(stages)}: it can hold ZIP files of the earlier dataset.'
    return advice


def ensure_zip_output_ready(output_path):
    """Before hours of work, settle or name every record that would stop the publication at the end.

    A family that another program uses now is no reason to stop: it can be free when the work is done.
    """
    output = _get_output(output_path)
    if not output.parent.is_dir():
        raise ZipPublicationError(f'The folder for the dataset does not exist: {output.parent}')
    for owner in (output, *_get_other_claims(output, [output.name], JOURNAL_SUFFIX)):
        try:
            ensure_recovered_zip_family(owner)
        except ZipFamilyBusyError:
            continue
        except ZipLockPathError:
            raise  # The record is not the problem, so the advice below does not fit.
        except ZipPublicationError as error:
            raise ZipPublicationError(
                f'{error}\nAn earlier run stopped while it replaced the ZIP files of {owner.name}, and its record '
                f'{owner.name}{JOURNAL_SUFFIX} is empty, damaged or does not fit the files.\n'
                + _get_move_advice(owner)) from error
    for owner in (output, *_get_other_claims(output, [output.name], MANIFEST_SUFFIX)):
        try:
            names = _get_manifest_names(owner)
        except ZipPublicationError as error:
            raise ZipPublicationError(
                f'{error}\nThis record lists the ZIP files of the earlier dataset {owner.name}. It is empty or damaged.\n'
                + _get_move_advice(owner)) from error
        if owner != output and output.name in names:
            raise ZipPublicationError(
                f'{output.name} is one of the ZIP files of the dataset {owner.name}. Choose another output name.')


@contextmanager
def apply_zip_volume_set(output_path, new_names):
    """Stage the complete family, publish it recoverably, and retire owned evidence."""
    output = _get_output(output_path)
    _get_names(output, new_names)
    journal = Path(str(output) + JOURNAL_SUFFIX)
    with _ensure_locks(output) as acquire:
        if not _is_gone(journal):
            document = _get_journal(output)
            acquire([name for name in document['originals'] if name.endswith(output.suffix)])
            _recover_publication(output, document)
        old_names = _get_manifest_names(output)
        acquire(old_names + new_names)
        manifest_name = output.name + MANIFEST_SUFFIX
        for other in _get_other_claims(output, old_names + new_names, MANIFEST_SUFFIX):
            if set(_get_manifest_names(other)).intersection(old_names + new_names):
                raise ZipPublicationError('ZIP output is owned by another volume manifest')
        if _get_other_claims(output, old_names + new_names, JOURNAL_SUFFIX):
            raise ZipPublicationError('ZIP output has another pending volume owner')
        if not Path(str(output) + MANIFEST_SUFFIX).exists():
            for path in output.parent.iterdir():
                if (path.stem.startswith(output.stem + '_') and path.name.endswith(output.suffix)
                        and path.name not in new_names
                        and re.search(r'_vol\d+' + re.escape(output.suffix) + r'$', path.name)
                        and not _is_listed_volume(path)):
                    raise ZipPublicationError(f'Unmanaged old ZIP volume: {path}')
        else:
            for name in new_names:
                if name not in old_names and os.path.lexists(output.parent / name):
                    raise ZipPublicationError(f'Unmanaged replacement ZIP volume: {name}')
        originals = {name: _get_existing_hash(output.parent / name)
                     for name in dict.fromkeys(old_names + new_names + [manifest_name])}
        _remove_empty_stage_dirs(output)
        workspace = Path(tempfile.mkdtemp(prefix=_get_stage_workspace_prefix(output), dir=output.parent))
        stage = workspace / 'next'
        stage.mkdir()
        (workspace / 'previous').mkdir()
        recorded = False
        try:
            yield stage
            manifest = stage / manifest_name
            with manifest.open('w', encoding='utf-8') as stream:
                json.dump({'volumes': new_names}, stream, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            replacements = {}
            for name in new_names + [manifest_name]:
                with (stage / name).open('r+b') as stream:
                    os.fsync(stream.fileno())
                replacements[name] = _get_hash(stage / name)
            sync_run_directory(stage)
            sync_run_directory(workspace)
            document = {'version': 1, 'output': output.name, 'workspace': workspace.name,
                        'phase': 'prepared', 'originals': originals, 'replacements': replacements}
            write_json_atomic(document, journal)
            recorded = True
            _validate_evidence(output, document)
            for name, digest in originals.items():
                if digest is not None:
                    os.replace(output.parent / name, workspace / 'previous' / name)
                    sync_run_directory(output.parent)
                    sync_run_directory(workspace / 'previous')
            for name in replacements:
                os.replace(stage / name, output.parent / name)
                sync_run_directory(output.parent)
                sync_run_directory(stage)
            document = {**document, 'phase': 'cleanup'}
            write_json_atomic(document, journal)
        except BaseException:
            if recorded or os.path.lexists(journal):
                try:
                    _recover_publication(output, _get_journal(output))
                except BaseException as error:
                    raise ZipPublicationError(f'ZIP publication recovery required; evidence retained at {journal}: {error}') from error
            else:
                shutil.rmtree(workspace)
            raise
        else:
            try:
                _retire_publication(output, document)
            except OSError as error:
                raise ZipPublicationError(f'ZIP set committed; cleanup recovery required at {journal}: {error}') from error
