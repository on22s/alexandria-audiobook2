#!/usr/bin/env python3
"""Download whisper-base model for offline use."""

import contextlib
import errno
import os
import sys
import shutil
import tempfile
import json
import stat
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
from review_startup import ensure_stdout_prints_all_text
from windows_file_identity import ensure_windows_file_identity

ensure_windows_file_identity()  # The recovery receipt keeps a folder's identity.

WHISPER_BASE_REPO_ID = "openai/whisper-base"
_MODEL_REVISIONS_PATH = Path(__file__).resolve().parent / "app" / "model_revisions.json"
_UNSUPPORTED_DIR_SYNC_ERRNOS = frozenset(
    code for name in ('EINVAL', 'ENOSYS', 'ENOTSUP', 'EOPNOTSUPP')
    if (code := getattr(errno, name, None)) is not None
)
_UNSUPPORTED_HARDLINK_ERRNOS = frozenset(
    code for name in ('EPERM', 'ENOTSUP', 'EOPNOTSUPP', 'ENOSYS', 'EXDEV')
    if (code := getattr(errno, name, None)) is not None
)
_LINUX_RENAME_NOREPLACE = 1
_DARWIN_RENAME_EXCL = 4


def get_whisper_base_revision():
    """Read the pinned commit SHA for openai/whisper-base from app/model_revisions.json."""
    if _MODEL_REVISIONS_PATH.is_file():
        return json.loads(_MODEL_REVISIONS_PATH.read_text(encoding="utf-8"))[WHISPER_BASE_REPO_ID]
    from model_revisions import get_model_revision
    return get_model_revision(WHISPER_BASE_REPO_ID)

# Try to import with proper error handling
try:
    from transformers import AutoProcessor
    from huggingface_hub import snapshot_download
except ImportError:
    print("ERROR: transformers or huggingface_hub not installed")
    print("Install with: pip install transformers huggingface_hub")
    sys.exit(1)

def get_recovery_identity(path, directory=True):
    """Identify a local entry without following links (including Windows junctions)."""
    info = os.lstat(path)
    if (stat.S_ISLNK(info.st_mode)
            or getattr(info, 'st_file_attributes', 0) & 0x400
            or not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode))):
        raise ValueError(f"Recovery entry must be a plain {'directory' if directory else 'file'}: {path}")
    if not info.st_ino:
        raise ValueError(f"Recovery identity unavailable: {path}")
    return [info.st_dev, info.st_ino]


def _sync_directory(path):
    """Flush directory metadata on platforms that support directory descriptors."""
    if os.name == 'nt':
        return
    flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    try:
        dir_fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno in _UNSUPPORTED_DIR_SYNC_ERRNOS:
            return
        raise
    try:
        os.fsync(dir_fd)
    except OSError as exc:
        if exc.errno not in _UNSUPPORTED_DIR_SYNC_ERRNOS:
            raise
    finally:
        os.close(dir_fd)


def _rename_noreplace(source, destination):
    """Atomically move source to destination without overwriting or leaving an empty placeholder."""
    import ctypes

    source_bytes = os.fsencode(source)
    destination_bytes = os.fsencode(destination)
    if b'\0' in source_bytes or b'\0' in destination_bytes:
        raise ValueError('Invalid recovery receipt path')
    if sys.platform.startswith('linux'):
        library = ctypes.CDLL(None, use_errno=True)
        operation = getattr(library, 'renameat2', None)
        arguments = (-100, source_bytes, -100, destination_bytes, _LINUX_RENAME_NOREPLACE)
        argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    elif sys.platform == 'darwin':
        library = ctypes.CDLL(None, use_errno=True)
        operation = getattr(library, 'renamex_np', None)
        arguments = (source_bytes, destination_bytes, _DARWIN_RENAME_EXCL)
        argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
    else:
        raise OSError(errno.ENOTSUP, 'Exclusive atomic rename is unavailable')
    if operation is None:
        raise OSError(errno.ENOTSUP, 'Exclusive atomic rename is unavailable')
    operation.argtypes = argtypes
    operation.restype = ctypes.c_int
    ctypes.set_errno(0)
    if operation(*arguments) != 0:
        err = ctypes.get_errno()
        if err == errno.EEXIST:
            raise FileExistsError(err, os.strerror(err), destination)
        raise OSError(err, os.strerror(err), destination)


def write_recovery_receipt(receipt_path, identity):
    """Durably publish a new recovery receipt without overwriting an existing one."""
    destination = os.fspath(receipt_path)
    parent = os.path.dirname(destination) or '.'
    fd, temp_path = tempfile.mkstemp(prefix='.whisper-base-replacement-', suffix='.tmp', dir=parent)
    created_receipt = False
    dir_sync_started = False
    try:
        try:
            stream = os.fdopen(fd, 'w', encoding='utf-8')
        except BaseException:
            os.close(fd)
            raise
        with stream:
            json.dump(identity, stream)
            stream.flush()
            os.fsync(stream.fileno())

        if os.name == 'nt':
            # On Windows, os.rename fails with FileExistsError if destination exists.
            os.rename(temp_path, destination)
            created_receipt = True
            temp_path = None
        else:
            try:
                os.link(temp_path, destination)
                created_receipt = True
            except FileExistsError:
                raise
            except (NotImplementedError, OSError) as exc:
                if isinstance(exc, OSError) and exc.errno not in _UNSUPPORTED_HARDLINK_ERRNOS:
                    raise
                _rename_noreplace(temp_path, destination)
                created_receipt = True
                temp_path = None
            else:
                os.unlink(temp_path)
                temp_path = None
        dir_sync_started = True
        _sync_directory(parent)
    except BaseException:
        if created_receipt:
            with contextlib.suppress(OSError):
                os.unlink(destination)
                if not dir_sync_started:
                    _sync_directory(parent)
        raise
    finally:
        if temp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(temp_path)


def recover_previous_model(model_path, backup_path, receipt_path):
    """Restore only the exact prior directory recorded before its rename."""
    if not os.path.lexists(receipt_path):
        if os.path.lexists(backup_path):
            raise ValueError(f"Unidentified backup; inspect and recover manually: {backup_path}")
        return
    try:
        get_recovery_identity(receipt_path, directory=False)
        with open(receipt_path, encoding='utf-8') as stream:
            identity = json.load(stream)
        if (not isinstance(identity, list) or len(identity) != 2
                or any(type(value) is not int or value < 0 for value in identity)
                or not identity[1]):
            raise ValueError('Invalid prior-directory identity')
        if os.path.lexists(model_path):
            if os.path.lexists(backup_path) or get_recovery_identity(model_path) != identity:
                raise ValueError('Installed directory and pending backup need manual reconciliation')
        else:
            if get_recovery_identity(backup_path) != identity:
                raise ValueError('Prior-directory identity does not match')
            os.replace(backup_path, model_path)
            print(f"Restored previous offline directory: {model_path}")
        os.unlink(receipt_path)
    except Exception as exc:
        raise ValueError(f"Recovery blocked; keep all remnants and inspect {receipt_path} "
                         f"and {backup_path} before retrying: {exc}") from exc


def download_model():
    """Download and cache the whisper-base model locally.

    Publish the directory only after both save operations complete. A failed
    download or replacement must not damage an existing offline bundle.
    """
    ensure_stdout_prints_all_text()
    script_dir = os.path.dirname(os.path.realpath(__file__))
    model_path = os.path.join(script_dir, "models", "whisper-base")

    print("=" * 70)
    print("Downloading OpenAI Whisper Base Model")
    print("=" * 70)
    print(f"Destination: {model_path}")
    print()

    staged_path = None
    backup_path = None
    receipt_path = os.path.join(os.path.dirname(model_path), '.whisper-base-replacement.json')
    previous_path = os.path.join(os.path.dirname(model_path), '.whisper-base.previous')
    try:
        parent = os.path.dirname(model_path)
        os.makedirs(parent, exist_ok=True)
        if os.path.normcase(os.path.realpath(parent)) != os.path.normcase(os.path.abspath(parent)):
            raise ValueError(f"Offline model parent must not contain links: {parent}")
        remnants = [name for name in os.listdir(parent)
                    if name.startswith('.whisper-base-download-') and name.endswith('.previous')]
        if remnants:
            raise ValueError(f"Unidentified previous downloads; keep and inspect manually in {parent}: {remnants}")
        recover_previous_model(model_path, previous_path, receipt_path)
        staged_path = tempfile.mkdtemp(prefix=".whisper-base-download-", dir=parent)

        # Stream the weight file to disk without constructing a model object.
        print("Downloading model and processor files...")
        # revision pinned via app/model_revisions.json.
        snapshot_download(  # nosec B615
            repo_id=WHISPER_BASE_REPO_ID, local_dir=staged_path,
            allow_patterns=["*.json", "*.txt", "model.safetensors"],
            revision=get_whisper_base_revision(),
        )
        for name in ("config.json", "model.safetensors"):
            path = os.path.join(staged_path, name)
            if not os.path.isfile(path) or os.path.getsize(path) == 0:
                raise ValueError(f"Offline snapshot is missing a non-empty {name}")
        print("✓ Model weights downloaded")

        # Validate/save only the small processor, strictly from the staged files.
        print("Validating processor...")
        # local staged path, local_files_only=True.
        processor = AutoProcessor.from_pretrained(  # nosec B615
            staged_path, local_files_only=True)
        processor.save_pretrained(staged_path)
        print("✓ Processor saved")

        # Check size (stdlib walk — portable, no shell/du dependency)
        total_bytes = sum(
            os.path.getsize(os.path.join(dp, f))
            for dp, _, files in os.walk(staged_path) for f in files
        )
        print(f"✓ Total size: {total_bytes / (1024 ** 2):.1f} MB")

        if os.path.lexists(model_path):
            identity = get_recovery_identity(model_path)
            write_recovery_receipt(receipt_path, identity)
            try:
                os.replace(model_path, previous_path)
            except BaseException:
                if not os.path.lexists(previous_path):
                    with contextlib.suppress(OSError):
                        os.unlink(receipt_path)
                        _sync_directory(parent)
                raise
            backup_path = previous_path
        try:
            os.replace(staged_path, model_path)
        except BaseException:
            if backup_path is not None:
                os.replace(backup_path, model_path)
                backup_path = None
                os.unlink(receipt_path)
            raise
        staged_path = None
        if backup_path is not None:
            try:
                shutil.rmtree(backup_path)
                backup_path = None
                os.unlink(receipt_path)
            except OSError as exc:
                print(f"WARNING: New model is installed, but previous-bundle cleanup failed: {exc}")
                print(f"Inspect recovery paths before manual cleanup: {previous_path}, {receipt_path}")

        print()
        print("=" * 70)
        print("✓ SUCCESS: Model downloaded and ready for offline use!")
        print("=" * 70)

        return 0

    except Exception as e:
        print(f"✗ ERROR: {e}")
        if backup_path is not None:
            print(f"Previous download retained for recovery: {backup_path}")
        import traceback
        traceback.print_exc()
        return 1
    finally:
        if staged_path is not None and os.path.isdir(staged_path):
            shutil.rmtree(staged_path)

if __name__ == "__main__":
    sys.exit(download_model())
