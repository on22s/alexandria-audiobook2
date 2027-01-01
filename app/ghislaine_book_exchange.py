"""Anchored file moves, atomic exchanges, and placeholder helpers."""

import contextlib
import errno
import os
import re
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path
from adapter_publication import sync_adapter_directory
from book_placeholder import PLACEHOLDER_SIZE, get_book_placeholder_bytes
from ghislaine_book_path_identity import (BookExchangeDiverged, BookExchangeParked, _capture_target_parent_identities,
    _capture_target_parent_identities_path, _valid_book_file_generation, get_book_file_generation)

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
        elif name is not None:
            os.rmdir(name, dir_fd=dir_fd)
        else:
            raise TypeError('_delete_book_placeholder requires path or name')
    else:
        if path is not None:
            os.unlink(path)
        elif name is not None:
            os.unlink(name, dir_fd=dir_fd)
        else:
            raise TypeError('_delete_book_placeholder requires path or name')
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
