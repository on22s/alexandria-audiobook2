"""Bounded file I/O, retained EPUB streaming, timing preferences, and receipts.

Layer 0 of the read-along export module split (#4261 Wave Talhand).
Imported by talhand_export_assembly, talhand_retained_source,
talhand_export_builders, and the readalong_export facade.
"""
import errno
import hashlib
import json
import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path

from export_quality import get_export_file_identity
from json_depth import JSONDepthError, loads_bounded
from tts import ensure_audio_export_active

_HEX64_RE = re.compile(r"[0-9a-f]{64}")
MAX_RETAINED_EPUB_BYTES = 2 * 1024**3
MAX_SETTINGS_CONFIG_BYTES = 64 * 1024**2
MAX_EPUB_AUDIO_BYTES = 2 * 1024**3
_READ_CHUNK_BYTES = 64 * 1024
_NAME_SURROGATE_TAG_BIT = 0x20000000
_WIN_REPARSE_POINT_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def _is_link_or_reparse(info):
    """True for POSIX/Windows symlinks and Windows reparse points."""
    mode = getattr(info, "st_mode", None)
    return bool(
        (mode is not None and stat.S_ISLNK(mode))
        or (getattr(info, "st_reparse_tag", 0) & _NAME_SURROGATE_TAG_BIT)
        or (getattr(info, "st_file_attributes", 0) & _WIN_REPARSE_POINT_ATTR)
    )


def _stream_bounded_regular_file(
    path,
    *,
    max_bytes,
    file_description,
    allow_missing=False,
    allow_empty=True,
    collect_bytes=True,
    compute_sha256=False,
    expected_size=None,
    expected_sha256=None,
    cancel_check=None,
    chunk_size=None,
    error_cls=ValueError,
):
    """Read or hash one bounded regular file without following links or blocking on FIFOs.

    Returns ``(sha256_or_None, bytes_or_None)``, or ``(None, None)`` only when
    ``allow_missing=True`` and ``path`` is genuinely absent. Preserves Windows
    cloud/WebDAV/Sync Center volumes where every file reports ``st_ino == 0``
    by comparing full pre/post stat tuples rather than rejecting zero inodes.
    """
    from audio_take_history import _version

    def _fail(err_no, message):
        if error_cls is OSError:
            return OSError(err_no, message)
        return error_cls(message)

    if cancel_check is not None:
        ensure_audio_export_active(cancel_check)
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        if allow_missing:
            return None, None
        raise
    if _is_link_or_reparse(info):
        raise _fail(errno.ELOOP, "%s is not a bounded regular file." % file_description)
    if not stat.S_ISREG(info.st_mode):
        raise _fail(errno.EINVAL, "%s is not a bounded regular file." % file_description)
    if info.st_size > max_bytes:
        raise _fail(errno.EFBIG, "%s is not a bounded regular file." % file_description)
    if not allow_empty and info.st_size == 0:
        raise _fail(errno.EINVAL, "%s is empty." % file_description)
    if expected_size is not None and info.st_size != expected_size:
        raise _fail(errno.EAGAIN, "%s changed during read." % file_description)

    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        if error_cls is not OSError and error.errno in (
            errno.ELOOP,
            errno.EISDIR,
            getattr(errno, "EMLINK", -1),
            getattr(errno, "ENXIO", -1),
        ):
            raise _fail(error.errno, "%s is not a bounded regular file." % file_description) from error
        raise

    block_size = _READ_CHUNK_BYTES if chunk_size is None else chunk_size
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode):
            raise _fail(errno.EINVAL, "%s changed during read." % file_description)
        if opened.st_size > max_bytes:
            raise _fail(errno.EFBIG, "%s exceeds its bound." % file_description)
        if _version(opened) != _version(info):
            raise _fail(errno.EAGAIN, "%s changed during read." % file_description)

        hasher = hashlib.sha256() if (compute_sha256 or expected_sha256 is not None) else None
        chunks = [] if collect_bytes else None
        total = 0
        while True:
            if cancel_check is not None:
                ensure_audio_export_active(cancel_check)
            read_size = min(block_size, max_bytes - total + 1)
            block = os.read(descriptor, read_size)
            if not block:
                break
            total += len(block)
            if total > max_bytes:
                raise _fail(errno.EFBIG, "%s exceeds its bound." % file_description)
            if expected_size is not None and total > expected_size:
                raise _fail(errno.EAGAIN, "%s changed during read." % file_description)
            if hasher is not None:
                hasher.update(block)
            if chunks is not None:
                chunks.append(block)

        after_fd = os.fstat(descriptor)
        try:
            after_named = os.lstat(path)
        except FileNotFoundError as error:
            raise _fail(errno.EAGAIN, "%s changed during read." % file_description) from error
        if (
            total != opened.st_size
            or (expected_size is not None and total != expected_size)
            or _version(after_fd) != _version(opened)
            or _version(after_named) != _version(opened)
            or not stat.S_ISREG(after_fd.st_mode)
            or _is_link_or_reparse(after_named)
            or not stat.S_ISREG(after_named.st_mode)
        ):
            raise _fail(errno.EAGAIN, "%s changed during read." % file_description)
    finally:
        os.close(descriptor)

    digest = hasher.hexdigest() if hasher is not None else None
    if expected_sha256 is not None and digest != expected_sha256:
        raise _fail(errno.EAGAIN, "%s changed during read." % file_description)
    if chunks is None:
        return digest, None
    if not chunks:
        return digest, b""
    if len(chunks) == 1:
        return digest, chunks[0]
    data = b"".join(chunks)
    chunks.clear()
    return digest, data


@contextmanager
def _open_bounded_regular_stream(path, *, file_description="Export file", max_bytes=None):
    """Open one regular binary stream without following symlinks or blocking on FIFOs."""
    from audio_take_history import _version

    info = os.lstat(path)
    if _is_link_or_reparse(info) or not stat.S_ISREG(info.st_mode):
        raise ValueError("%s is not a bounded regular file." % file_description)
    if max_bytes is not None and info.st_size > max_bytes:
        raise ValueError("%s exceeds its bound." % file_description)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        if error.errno in (
            errno.ELOOP,
            errno.EISDIR,
            getattr(errno, "EMLINK", -1),
            getattr(errno, "ENXIO", -1),
        ):
            raise ValueError("%s is not a bounded regular file." % file_description) from error
        raise
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or _version(opened) != _version(info):
            raise ValueError("%s changed while opening." % file_description)
        if max_bytes is not None and opened.st_size > max_bytes:
            raise ValueError("%s exceeds its bound." % file_description)
        stream = os.fdopen(descriptor, "rb")
        descriptor = None
    finally:
        if descriptor is not None:
            os.close(descriptor)
    with stream:
        yield stream
        after_fd = os.fstat(stream.fileno())
        try:
            after_named = os.lstat(path)
        except FileNotFoundError as error:
            raise ValueError("%s changed during read." % file_description) from error
        if (
            _version(after_fd) != _version(opened)
            or _version(after_named) != _version(opened)
            or not stat.S_ISREG(after_fd.st_mode)
            or _is_link_or_reparse(after_named)
            or not stat.S_ISREG(after_named.st_mode)
        ):
            raise ValueError("%s changed during read." % file_description)


@contextmanager
def _open_retained_epub(path, cancel_check=None):
    """Bind a regular source descriptor; read-only backup hardlinks are valid."""
    from audio_source_io import EpubSizeLimitError
    from audio_take_history import _open_regular, _version
    ensure_audio_export_active(cancel_check)
    try:
        stream, before = _open_regular(
            path, Path(path).parent, MAX_RETAINED_EPUB_BYTES,
            allow_hardlinks=True, file_description="Retained EPUB")
        with stream:
            yield stream
            after_fd = os.fstat(stream.fileno())
            after_named = os.lstat(path)
            after_named_mode = getattr(after_named, "st_mode", None)
            if (
                _version(after_fd) != _version(before)
                or _version(after_named) != _version(before)
                or not stat.S_ISREG(after_fd.st_mode)
                or _is_link_or_reparse(after_named)
                or (after_named_mode is not None and not stat.S_ISREG(after_named_mode))
            ):
                raise ValueError("retained upload changed during read")
    except EpubSizeLimitError:
        raise
    except OSError as error:
        raise ValueError("Retained EPUB is unavailable or outside its regular-file bound.") from error
    except ValueError as error:
        raise ValueError("Retained EPUB is unavailable or outside its regular-file bound: %s" % error) from error


def get_retained_epub_bytes(path, cancel_check=None):
    """Read one bounded retained upload once, checking its descriptor version."""
    from audio_source_io import EpubSizeLimitError
    chunks = []
    with _open_retained_epub(path, cancel_check) as stream:
        size = 0
        while True:
            ensure_audio_export_active(cancel_check)
            block = stream.read(min(1024**2, MAX_RETAINED_EPUB_BYTES - size + 1))
            if not block:
                break
            size += len(block)
            if size > MAX_RETAINED_EPUB_BYTES:
                raise EpubSizeLimitError()
            chunks.append(block)
    if not chunks:
        return b""
    if len(chunks) == 1:
        return chunks[0]
    data = b"".join(chunks)
    chunks.clear()
    return data


def get_retained_epub_sha256(path, cancel_check=None):
    """Stream the same bounded, version-checked source contract on download."""
    from audio_source_io import read_bounded_audio_hash
    with _open_retained_epub(path, cancel_check) as stream:
        digest, _size = read_bounded_audio_hash(
            stream, MAX_RETAINED_EPUB_BYTES,
            lambda: ensure_audio_export_active(cancel_check), epub=True)
        return digest

MP3_BITRATE = "128k"


_PREFERENCE_DEVICE_RE = re.compile(r"auto|cpu|cuda:[0-9]+")
_PREFERENCE_LANGUAGE_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_MAX_METADATA_BYTES = 16384


def read_bounded_metadata_bytes(path, *, file_description="Timing preference"):
    """Read one bounded regular file's exact bytes with identity fencing.

    Single source of the bounded-metadata read contract shared by the
    production timing preference reader and the Editor's raw-metadata
    reads. Returns None only for a genuinely missing file. A present
    file that is a symlink, nonregular, oversized, truncated, grown, or
    replaced (in place or by atomic rename) during the read is refused
    before any caller can act on its bytes. The descriptor version, the
    exact byte count and the named-path version are all revalidated
    after the final byte is read.
    """
    _digest, raw = _stream_bounded_regular_file(
        path,
        max_bytes=_MAX_METADATA_BYTES,
        file_description=file_description,
        allow_missing=True,
        allow_empty=True,
        collect_bytes=True,
        chunk_size=8192,
        error_cls=ValueError,
    )
    return raw


def get_readaloud_timing_preference(data_dir):
    """Persisted per-build timing preference; missing file defaults.

    A present but unreadable or out-of-shape preference is corrupt:
    it raises ValueError so callers can refuse with actionable
    guidance instead of silently running a different mode. A missing
    first-install file remains the valid auto default. In chunk mode
    the language scalar is intentionally not gated (it is irrelevant
    there), but its charset is still bounded so persisted state is
    always a safe token.
    """
    path = os.path.join(data_dir, "readalong_timing.json")
    try:
        data = read_bounded_metadata_bytes(path)
    except (OSError, ValueError) as error:
        reason = ("not a bounded regular file"
                  if "not a bounded regular file" in str(error)
                  else "unreadable JSON")
        raise ValueError(
            "Persisted timing preference is corrupt (%s); "
            "restore a valid preference and rebuild." % reason) from error
    if data is None:
        return {"timing_mode": "auto", "timing_device": "auto",
                "timing_language": None}
    try:
        raw = loads_bounded(data.decode("utf-8"))
    except (ValueError, UnicodeError, RecursionError) as error:
        raise ValueError(
            "Persisted timing preference is corrupt (unreadable JSON); "
            "restore a valid preference and rebuild.") from error
    return get_validated_readaloud_timing_preference(raw)


def get_validated_readaloud_timing_preference(raw):
    """Validate the same bounded scalar contract before reads and writes."""
    if not isinstance(raw, dict):
        raise ValueError(
            "Persisted timing preference is corrupt (not an object); "
            "restore a valid preference and rebuild.")
    if set(raw) - {"timing_mode", "timing_device", "timing_language"}:
        raise ValueError(
            "Persisted timing preference is corrupt (unknown fields); "
            "restore a valid preference and rebuild.")
    mode = raw.get("timing_mode")
    device = raw.get("timing_device")
    language = raw.get("timing_language")
    if mode not in ("auto", "qwen", "chunk"):
        raise ValueError(
            "Persisted timing preference is corrupt (invalid mode); "
            "restore a valid preference and rebuild.")
    if not isinstance(device, str) or len(device) > 32 or not _PREFERENCE_DEVICE_RE.fullmatch(device):
        raise ValueError(
            "Persisted timing preference is corrupt (invalid device); "
            "restore a valid preference and rebuild.")
    if language is not None and (not isinstance(language, str)
                                 or len(language) > 32
                                 or (language and not _PREFERENCE_LANGUAGE_RE.fullmatch(language))):
        raise ValueError(
            "Persisted timing preference is corrupt (invalid language); "
            "restore a valid preference and rebuild.")
    return {"timing_mode": mode, "timing_device": device,
            "timing_language": language}


def save_readaloud_timing_preference(preference, data_dir):
    """Persist the user's timing choice; caller holds book state."""
    from utils import atomic_json_write
    preference = get_validated_readaloud_timing_preference(preference)
    return atomic_json_write(preference, os.path.join(data_dir, "readalong_timing.json"),
                             return_written_bytes=True, allow_nonatomic_fallback=False)


def require_timing_preference_unchanged(expected, root_dir):
    """Mid-build fence: the persisted preference must still match admission.

    Internal-builder contract (#1844 raw12/40, adjudicated): the
    strict application route always passes the admission preference
    dict, so a non-dict expectation only occurs for direct internal
    builder invocations (unit builds) and disables the fence there.
    No public/app path can reach publication without the dict.
    """
    if not isinstance(expected, dict):
        return
    current = get_readaloud_timing_preference(root_dir)
    if (current.get("timing_mode") != expected.get("timing_mode")
            or current.get("timing_device") != expected.get("timing_device")
            or current.get("timing_language") != expected.get("timing_language")):
        raise ValueError(
            "Timing settings changed during the build; refusing to publish. "
            "Rebuild with the current settings.")


def get_sidecar_output_path(data_dir):
    return os.path.join(data_dir, "readalong.sidecar.json")


def get_epub_output_path(data_dir):
    return os.path.join(data_dir, "readaloud.epub")


def get_epub_receipt_output_path(data_dir):
    """R2 seam: minimal EPUB receipt published beside the EPUB (same transaction)."""
    return os.path.join(data_dir, "readaloud.receipt.json")


def get_current_settings_digest(manager, pause_defaults):
    """Digest of output-affecting settings (pause defaults + config bytes).

    R2 receipt addition: pauses/config changes can stale a synchronized
    export even when book/rows/source are unchanged, so app receipts bind
    this digest and the download recomputes it from live state.
    """
    from editor_poll_snapshot import get_snapshot_digest
    config_sha = None
    config_path = getattr(manager, "config_path", None)
    if isinstance(config_path, str) and config_path:
        config_sha, _ = _stream_bounded_regular_file(
            config_path,
            max_bytes=MAX_SETTINGS_CONFIG_BYTES,
            file_description="Settings config",
            allow_missing=True,
            allow_empty=True,
            collect_bytes=False,
            compute_sha256=True,
            error_cls=OSError,
        )
    return get_snapshot_digest([list(pause_defaults), config_sha])


def get_validated_epub_receipt(raw):
    """Strictly validate the EPUB receipt seam (R2 download consumer).

    Shape: {book_token, rows_digest, source_sha256, settings_digest,
    retained_epub_sha256, audio_sha256, epub_sha256} — all 64-hex.
    No paths are disclosed. Legacy 6-key receipts fail closed as unbound.

    #1844 v2 shape adds {timing_mode, timing_device, timing_dtype,
    timing_language, timing_provider} recording the Qwen/chunk
    choice and provider identity of the artifact. #1844 v3 (new Qwen
    builds) adds human-readable {timing_model, timing_qwen_asr_version}
    (AC8); v2 and legacy receipts still validate and resolve as
    before. Arbitrary extra keys are rejected in every shape.
    """
    if not isinstance(raw, bytes) or not raw or len(raw) > 1024 * 16:
        raise ValueError("EPUB read-aloud receipt is empty or oversized.")
    try:
        doc = loads_bounded(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, JSONDepthError, RecursionError) as error:
        raise ValueError("EPUB read-aloud receipt is malformed.") from error
    if not isinstance(doc, dict):
        raise ValueError("EPUB read-aloud receipt is malformed.")
    legacy = {"book_token", "rows_digest", "source_sha256", "settings_digest",
              "retained_epub_sha256", "audio_sha256", "epub_sha256"}
    timing = {"timing_mode", "timing_device", "timing_dtype", "timing_language",
              "timing_provider"}
    timing_v3 = timing | {"timing_model", "timing_qwen_asr_version"}
    if set(doc) in (legacy | timing, legacy | timing_v3):
        if doc.get("timing_mode") not in ("qwen", "chunk"):
            raise ValueError("EPUB read-aloud receipt timing mode is invalid.")
        for key in ("timing_device", "timing_dtype", "timing_language"):
            value = doc.get(key)
            if not isinstance(value, str) or not value or len(value) > 128:
                raise ValueError("EPUB read-aloud receipt timing field is invalid.")
        if (not isinstance(doc.get("timing_provider"), str)
                or _HEX64_RE.fullmatch(doc["timing_provider"]) is None):
            raise ValueError("EPUB read-aloud receipt provider identity is invalid.")
        if set(doc) == legacy | timing_v3:
            model = doc.get("timing_model")
            version = doc.get("timing_qwen_asr_version")
            if not isinstance(model, str) or not model or len(model) > 128:
                raise ValueError("EPUB read-aloud receipt timing model is invalid.")
            if (not isinstance(version, str) or not version
                    or len(version) > 64 or version == "unknown"):
                raise ValueError("EPUB read-aloud receipt qwen-asr version is invalid.")
    elif set(doc) != legacy:
        raise ValueError("EPUB read-aloud receipt is malformed.")
    for key in doc:
        if key in timing_v3:
            continue
        if not isinstance(doc[key], str) or _HEX64_RE.fullmatch(doc[key]) is None:
            raise ValueError("EPUB read-aloud receipt identity is invalid.")
    return doc


def get_epub_receipt_timing_mode(receipt):
    """Legacy (7-key) receipts resolve to chunk semantics."""
    if isinstance(receipt, dict) and "timing_mode" in receipt:
        return receipt["timing_mode"]
    return "chunk"


def get_export_report_for_staged(path, extra=None):
    identity = get_export_file_identity(path)
    report = dict(identity)
    if extra:
        report.update(extra)
    return report
