"""Validate the paths used by both source-repair command line tools."""

import contextlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

from windows_file_identity import ensure_windows_file_identity

ensure_windows_file_identity()

_TEMP_PREFIX = ".repair."
_BACKUP_PREFIX = ".repair.backup."
_TEMP_SUFFIX = ".tmp"


def _same_target(first, second):
    if os.path.normcase(os.path.realpath(first)) == os.path.normcase(os.path.realpath(second)):
        return True
    return os.path.exists(first) and os.path.exists(second) and os.path.samefile(first, second)


def validate_repair_paths(source, output, report, writes_output=True):
    """Reject paths that could overwrite the source or each other, or that cannot be saved."""
    paths = (("source", source), ("output", output), ("report", report))
    for index, (first_name, first_path) in enumerate(paths):
        for second_name, second_path in paths[index + 1:]:
            if _same_target(first_path, second_path):
                raise ValueError(f"{first_name} and {second_name} must be different files")
    # Refuse before the repair runs: a refusal at save time loses finished model calls.
    for name, path in paths[1:]:
        if name == "output" and not writes_output:
            continue
        try:
            _reject_symlink_or_non_regular(Path(path))
        except OSError as exc:
            raise ValueError(f"{name} cannot be saved: {exc}") from exc


def _sync_parent_directory(path):
    """Best-effort fsync of the parent directory after a rename or unlink."""
    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(Path(path).parent, flags)
    except OSError:
        return
    try:
        with contextlib.suppress(OSError):
            os.fsync(descriptor)
    finally:
        with contextlib.suppress(OSError):
            os.close(descriptor)


def _reject_symlink_or_non_regular(destination):
    """Refuse symlinks and non-regular files before reading or replacing them."""
    try:
        info = os.lstat(destination)
    except FileNotFoundError as exc:
        if getattr(exc, "winerror", None) == 206:
            raise
        return None
    if stat.S_ISLNK(info.st_mode):
        raise OSError(f"Refusing to target symlink: {destination.name}")
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"Refusing to target non-regular file: {destination.name}")
    return info


def _create_output_backup(destination):
    """Copy an existing regular destination into a synced sibling backup."""
    if _reject_symlink_or_non_regular(destination) is None:
        return None
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        prior_fd = os.open(destination, flags)
    except FileNotFoundError:
        return None
    prior = None
    backup = None
    try:
        prior = os.fdopen(prior_fd, "rb")
        info = os.fstat(prior.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise OSError(f"Refusing to target non-regular file: {destination.name}")
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=destination.parent,
            prefix=_BACKUP_PREFIX,
            suffix=_TEMP_SUFFIX,
            delete=False,
        ) as stream:
            backup = Path(stream.name)
            shutil.copyfileobj(prior, stream)
            stream.flush()
            os.fsync(stream.fileno())
        prior.close()
        _sync_parent_directory(backup)
        created = backup
        backup = None
        return created
    finally:
        if prior is not None:
            with contextlib.suppress(OSError):
                prior.close()
        else:
            with contextlib.suppress(OSError):
                os.close(prior_fd)
        if backup is not None:
            with contextlib.suppress(OSError):
                backup.unlink(missing_ok=True)


def save_repair_text(path, text):
    """Publish UTF-8 text only after its staged file is complete and synced."""
    destination = Path(path)
    _reject_symlink_or_non_regular(destination)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=_TEMP_PREFIX,
            suffix=_TEMP_SUFFIX,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(destination)
        temporary = None
        _sync_parent_directory(destination)
    finally:
        if temporary is not None:
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)


def _file_identity(path):
    """Return what tells a replaced file from the one that was there before."""
    try:
        info = os.lstat(path)
    except OSError:
        return None
    return info.st_dev, info.st_ino


def _is_published(path, text):
    """True when a finished rename already put this exact text at path."""
    try:
        return Path(path).read_text(encoding="utf-8") == text
    except (OSError, UnicodeDecodeError):
        return False


def _restore_output(destination, backup):
    """Put the prior output back, or remove an output that did not exist before."""
    if backup is not None:
        try:
            backup.replace(destination)
        except OSError as rollback_error:
            raise OSError(
                f"Repair rollback failed; prior output preserved at {backup}"
            ) from rollback_error
    else:
        try:
            destination.unlink(missing_ok=True)
        except OSError:
            return
    _sync_parent_directory(destination)


def save_source_repair_result(report_path, report, output_path=None, repaired_text=None):
    """Leave unapplied evidence until the accepted repaired output is published."""
    published = {**report, "applied": False}
    backup = None
    destination = Path(output_path) if output_path is not None else None
    try:
        save_repair_text(report_path, json.dumps(published, indent=2, ensure_ascii=False))
        if destination is not None:
            backup = _create_output_backup(destination)
            before = _file_identity(destination)
            applied = {**published, "applied": True}
            applied_text = json.dumps(applied, indent=2, ensure_ascii=False)
            output_saved = False
            try:
                save_repair_text(destination, repaired_text)
                output_saved = True
                save_repair_text(report_path, applied_text)
            except BaseException:
                # The rename of the applied report is the commit point. An interrupt
                # during the directory sync after it must not undo the output.
                if not _is_published(report_path, applied_text) and (
                    output_saved or _file_identity(destination) != before
                ):
                    prior, backup = backup, None  # only a finished rollback may consume it
                    _restore_output(destination, prior)
                raise
            published = applied
        return published
    finally:
        if backup is not None:
            with contextlib.suppress(OSError):
                backup.unlink(missing_ok=True)
