"""Book transaction workspace cleanup and recovered export ledger renewal."""

import contextlib
import errno
import hashlib
import os
import re
import stat
from pathlib import Path
from adapter_publication import sync_adapter_directory
from ghislaine_book_path_identity import (JOURNAL, MAX_LEGACY_CLEANUP_ENTRIES, _BookScanBudget, _book_info_version,
    _book_target_version, _check_stream_cancellation, _get_digest, _is_book_file_generation_current,
    _is_book_workspace_present, _refuse_book_io, _require_transaction_parent_identities, _validate_byte_original,
    _validate_byte_replacement, _validate_stream_original, _validate_stream_replacement)
from ghislaine_book_journal import _get_path, _save_journal, logger
from ghislaine_book_exchange import _EXCHANGE_JOURNAL_VERSION, _delete_book_placeholder, _read_book_placeholder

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
            if anchored and directory_fd is not None:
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
