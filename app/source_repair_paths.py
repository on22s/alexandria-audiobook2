"""Validate the paths used by both source-repair command line tools."""

import contextlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

_TEMP_PREFIX = ".repair."
_BACKUP_PREFIX = ".repair.backup."
_TEMP_SUFFIX = ".tmp"


def _same_target(first, second):
    if os.path.normcase(os.path.realpath(first)) == os.path.normcase(os.path.realpath(second)):
        return True
    return os.path.exists(first) and os.path.exists(second) and os.path.samefile(first, second)


def validate_repair_paths(source, output, report):
    """Reject paths that could overwrite the source or each other."""
    paths = (("source", source), ("output", output), ("report", report))
    for index, (first_name, first_path) in enumerate(paths):
        for second_name, second_path in paths[index + 1:]:
            if _same_target(first_path, second_path):
                raise ValueError(f"{first_name} and {second_name} must be different files")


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
    except FileNotFoundError:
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
    backup = None
    try:
        with os.fdopen(prior_fd, "rb") as prior:
            prior_fd = None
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
        _sync_parent_directory(backup)
        created = backup
        backup = None
        return created
    finally:
        if prior_fd is not None:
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


def save_source_repair_result(report_path, report, output_path=None, repaired_text=None):
    """Leave unapplied evidence until the accepted repaired output is published."""
    published = {**report, "applied": False}
    backup = None
    destination = Path(output_path) if output_path is not None else None
    try:
        if destination is not None:
            _reject_symlink_or_non_regular(destination)
        save_repair_text(report_path, json.dumps(published, indent=2, ensure_ascii=False))
        if destination is not None:
            backup = _create_output_backup(destination)
            save_repair_text(destination, repaired_text)
            try:
                applied = {**published, "applied": True}
                save_repair_text(report_path, json.dumps(applied, indent=2, ensure_ascii=False))
            except BaseException:
                if backup is not None:
                    try:
                        backup.replace(destination)
                    except OSError as rollback_error:
                        recovery_path = backup
                        backup = None  # retain the prior output for explicit recovery
                        raise OSError(
                            f"Repair rollback failed; prior output preserved at {recovery_path}"
                        ) from rollback_error
                    except BaseException:
                        backup = None  # retain the prior output for explicit recovery
                        raise
                    backup = None
                    _sync_parent_directory(destination)
                else:
                    removed = False
                    with contextlib.suppress(OSError):
                        destination.unlink(missing_ok=True)
                        removed = True
                    if removed:
                        _sync_parent_directory(destination)
                raise
            published = applied
        return published
    finally:
        if backup is not None:
            with contextlib.suppress(OSError):
                backup.unlink(missing_ok=True)
