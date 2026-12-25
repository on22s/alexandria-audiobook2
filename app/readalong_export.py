"""Owned export workers for read-along sidecar (#1720) and EPUB read-aloud (#1779).

Both run inside the existing export ownership pattern: integrity admission,
ExportSourceSnapshot capture, frame-exact PCM timeline, fresh encode through
the ordinary encoder/quality/admission path, verify_sources(), short set
publication. Sidecar/chunk export is CPU-only. Optional Qwen inference
runs only in the owned isolated subprocess; no billable calls.

Audio authority: every build fresh-encodes the MP3 from the current PCM
timeline (export_pcm_mp3 + export-quality admission) and binds the sidecar
or EPUB to that fresh file's exact bytes. A pre-existing cloned_audiobook.mp3
is never trusted, rehashed or embedded: edited text/pauses without a merge
cannot bind a stale MP3, and wrong/changed audio fails closed.

Synchronized coverage: every admitted row must have decodable audio. A
missing/corrupt clip (`_load_chunks_with_audio` skip) fails the whole
build closed before any publication — this code has no legitimate
non-spoken skip policy (chapter export likewise refuses skipped rows),
so a partial timeline is never published as a synchronized artifact.

Frame truth: entry bounds and total frames come from the shared combined
PCM plan (`write_combined_pcm` -> `get_combined_source_plan` /
`get_combined_pcm_plan`, verified against the produced PCM by the
assembler). Bounds are the plan's `source_frame_ranges` in the final
promoted layout; pause gaps are the gaps between those ranges. No
byte-count division by the output width and no rounded `iter_timeline`
anchors govern timing. MP3 decoded sample counts include codec delay /
priming and padding and are never claimed equal to PCM frames; the
sidecar binds PCM frame coordinates, the MP3 is the audible delivery.

Publication: fresh MP3 + sidecar/EPUB (+ EPUB receipt) publish through
`ExportSourceSnapshot.ensure_publication_transaction` with `admit()` per
mutation, backups and reverse rollback (chapter-export pattern). Ordinary
renames are not crash-atomic: a hard kill between renames can leave a
mismatched pair; recovery is a fresh rebuild. Rollback covers ordinary
exceptions (second-target failure, stale admission, cancellation) where
the process survives to restore prior bytes.
"""
import errno
import hashlib
import json
import logging
import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path
from xml.etree.ElementTree import ParseError

from audio_pcm_producer import PCMSourceStore
from audio_streaming import write_combined_pcm
from export_publication import ExportSourceSnapshot
from export_quality import (get_export_file_identity,
                            get_export_quality_options, get_pcm_export_encoding_plan,
                            get_admitted_export_report, ensure_export_stage_current)
from project_scope_exports import ExportCommitUncertain, ExportRecoveryPending
from readalong_sidecar import (build_readalong_sidecar, get_audio_file_sha256,
                               map_word_spans_to_frames, get_readalong_timing_report)
from review_startup import get_safe_file_name
from speech_text import get_speech_preparation
from windows_subprocess_owner import WindowsOwnerCleanupError
from script_selection_binding import SELECTION_STATE_RESTORE_ADVICE
from tts import ExportCancelled, ensure_audio_export_active, iter_timeline, get_trim_bounds_ms
from audio_generation_owner import AudioGenerationCancelled, ensure_audio_generation_commit_active

_HEX64_RE = re.compile(r"[0-9a-f]{64}")
MAX_RETAINED_EPUB_BYTES = 2 * 1024**3
MAX_SETTINGS_CONFIG_BYTES = 64 * 1024**2
MAX_EPUB_AUDIO_BYTES = 2 * 1024**3
_READ_CHUNK_BYTES = 64 * 1024
_NAME_SURROGATE_TAG_BIT = 0x20000000
_WIN_REPARSE_POINT_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)

logger = logging.getLogger(__name__)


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


_PREFERENCE_DEVICE_RE = re.compile(r"^(auto|cpu|cuda:[0-9]+)$")
_PREFERENCE_LANGUAGE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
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
    import json as _json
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
        raw = _json.loads(data.decode("utf-8"))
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
    if not isinstance(device, str) or len(device) > 32 or not _PREFERENCE_DEVICE_RE.match(device):
        raise ValueError(
            "Persisted timing preference is corrupt (invalid device); "
            "restore a valid preference and rebuild.")
    if language is not None and (not isinstance(language, str)
                                 or len(language) > 32
                                 or (language and not _PREFERENCE_LANGUAGE_RE.match(language))):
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
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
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


def _bounds_from_plan(plan, expected_count):
    """Entry bounds/total from the shared combined PCM plan (frame truth).

    The assembler already verified ``plan`` against the produced PCM
    (``_publish_pcm_plan``). We reuse its ``source_frame_ranges`` — already
    in the final promoted layout with ``(gap + source)`` promotion,
    prefix resampling and silence promotion applied — rather than
    re-deriving sizes from byte counts or rounded ms anchors. A zero-frame
    or overlapping range fails closed; no 1-frame is ever invented.
    """
    if not isinstance(plan, dict):
        raise ValueError("PCM assembler did not provide a frame plan.")
    layout = (plan.get("channels"), plan.get("frame_rate"), plan.get("sample_width"))
    total_frames = plan.get("frames")
    ranges = plan.get("source_frame_ranges")
    if (len(layout) != 3 or any(type(v) is not int or v <= 0 for v in layout)
            or type(total_frames) is not int or total_frames <= 0
            or not isinstance(ranges, list) or len(ranges) != expected_count):
        raise ValueError("PCM frame plan disagrees with the timeline.")
    bounds = []
    prev_end = 0
    for value in ranges:
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or any(type(v) is not int or isinstance(v, bool) for v in value)):
            raise ValueError("PCM frame plan has a malformed source range.")
        start, end = int(value[0]), int(value[1])
        if end <= start:
            raise ValueError(
                "Synchronized build refused: an admitted clip has no "
                "representable PCM frames in the export timeline.")
        if start < prev_end or end > total_frames:
            raise ValueError("PCM frame plan source ranges overlap or escape the total.")
        bounds.append((start, end))
        prev_end = end
    return bounds, layout, int(total_frames)


def _row_identity(row):
    return (row.get("uid") if isinstance(row.get("uid"), str) else None,
            row.get("id") if isinstance(row.get("id"), int) and not isinstance(row.get("id"), bool) else None)


def _require_full_admitted_coverage(source_snapshot, chunks_with_audio, skipped):
    """Synchronized artifacts require every admitted row, in order.

    Validates real identities (uid/id) against the snapshot, and the
    skipped outcome. A mock or future loader that lies about ``skipped``
    still fails when a row is missing/reordered. There is no explicit
    non-spoken skip policy: every admitted row must decode.
    """
    if not isinstance(skipped, int) or isinstance(skipped, bool) or skipped < 0:
        raise ValueError("Audio loader reported an invalid skipped count.")
    if skipped:
        raise ValueError(
            f"Synchronized read-along build refused: {skipped} admitted "
            "chunk(s) have missing/corrupt audio. Generate the audio and "
            "rebuild; a partial timeline is not a synchronized export.")
    snapshot_rows = source_snapshot.chunks
    if len(chunks_with_audio) != len(snapshot_rows):
        raise ValueError(
            "Synchronized read-along build refused: admitted audio does "
            "not cover every editor row. Rebuild after regenerating the "
            "audio.")
    loaded = [chunk for chunk, _segment in chunks_with_audio]
    if loaded == snapshot_rows:
        return
    for position, (got, want) in enumerate(zip(loaded, snapshot_rows)):
        if _row_identity(got) != _row_identity(want) or got != want:
            raise ValueError(
                "Synchronized read-along build refused: admitted audio "
                f"row {position} does not match the editor row. Retry the export.")


def _publish_pair_transaction(source_snapshot, pairs, cancel_check, staging_path, retain):
    """Publish staged (source, target, report) pairs with rollback.

    ``retain`` is a one-element list the caller supplies; it is set when
    rollback itself fails so the caller keeps the staging directory
    (backups + recovery files) instead of erasing it. Mirrors the chapter
    export pattern (``ensure_publication_transaction`` + ``admit()`` per
    mutation); publication keeps the book/owner through rollback.
    """
    outputs = {source: report for source, _target, report in pairs}
    backup_dir = Path(staging_path) / "old"
    backup_dir.mkdir(exist_ok=True)

    from project_scope_exports import (
        get_export_set_cleanup_pending_detail, get_export_set_rollback_pending_detail,
        publish_export_set_member, preflight_export_publication_batch,
        read_publication_journal, read_set_journal, record_export_publication,
        recover_failed_export_set, write_set_journal)
    with source_snapshot.ensure_publication_transaction(outputs) as admit:
        preflight_export_publication_batch(
            source_snapshot.root, [target for _source, target, _report in pairs])
        _targets = [target for _source, target, _report in pairs]
        _backups = [str(backup_dir / f"{index}-{Path(target).name}")
                    for index, (_source, target, _report) in enumerate(pairs)]
        if (read_publication_journal(source_snapshot.root) is not None
                or read_set_journal(source_snapshot.root) is not None):
            raise ValueError('An unresolved export set is pending; retry after recovery.')
        write_set_journal(source_snapshot.root, _targets, _backups,
                          staged=[report for _source, _target, report in pairs],
                          sources=[source for source, _target, _report in pairs])
        members = read_set_journal(source_snapshot.root)['members']
        try:
            for (source, target, _report), member in zip(pairs, members, strict=True):
                with admit():
                    report = outputs.pop(source)
                    outputs[target] = publish_export_set_member(source_snapshot.root, member, report)
                ensure_audio_export_active(cancel_check)
            ensure_audio_generation_commit_active()
            for target in _targets:
                report = outputs.get(target, {})
                digest = report.get('sha256')
                if isinstance(digest, str):
                    record_export_publication(source_snapshot.root, target, digest,
                        report.get('file_version'), export_set=True)
            # The set stays reversible until this durable commit; a cancel or
            # replaced claim acknowledged during the moves or receipts refuses.
            ensure_audio_generation_commit_active()
            retain[0] = not write_set_journal(source_snapshot.root, _targets, _backups, committed=True,
                                              commit_check=ensure_audio_generation_commit_active)
        except ExportCommitUncertain:
            retain[0] = True
            raise
        except BaseException as error:
            try:
                retain[0] = not recover_failed_export_set(source_snapshot.root, staging_path)
            except BaseException:
                retain[0] = True
                raise
            if retain[0] and isinstance(error, (ExportCancelled, AudioGenerationCancelled)):
                # The undo did not finish: the intent journal and backups stay
                # fenced. Report that phase-specific state instead of an
                # ordinary cancellation (F04).
                raise ExportRecoveryPending(
                    get_export_set_rollback_pending_detail(staging_path)) from error
            raise
    if retain[0]:
        raise ExportRecoveryPending(get_export_set_cleanup_pending_detail(staging_path))


def _resolve_word_runtime(manager, book_token=None, runtime=None):
    """Resolve (book_token, runtime) via the real helpers; None = reuse off."""
    resolved_book_token = book_token
    resolved_runtime = runtime
    if resolved_book_token is None or resolved_runtime is None:
        try:
            from whisper_cpp_runtime import get_whisper_cpp_runtime
            from editor_poll_snapshot import get_snapshot_digest
            from book_state_transaction import get_book_operation_identity
            resolved_book_token = get_snapshot_digest(
                get_book_operation_identity(manager.root_dir))
            root_dir = os.path.dirname(manager.script_path) if hasattr(manager, "script_path") else manager.root_dir
            rt = get_whisper_cpp_runtime(root_dir)
            if rt.get("available"):
                resolved_runtime = {**rt, **{k: str(Path(rt[k]).resolve()) for k in ("binary", "model")}}
            else:
                resolved_runtime = None
        except (ExportCancelled, AudioGenerationCancelled):
            raise
        except Exception:
            resolved_runtime = None
    return resolved_book_token, resolved_runtime


def _get_word_cache_for_row(manager, index, row, book_token, runtime, cancel_check):
    """Reuse-only lookup: never runs ASR. Returns (cached_dict|None, ambiguous)."""
    from editor_word_timing import get_cached_word_timing, get_timing_cache_path, get_timing_inputs
    uid = row.get("uid")
    revision = row.get("audio_revision")
    try:
        binding, _path = get_timing_inputs(manager, index, book_token, uid, revision, runtime,
                                           lambda i, t, u: _verify_identity(manager, i, t, u))
    except (ExportCancelled, AudioGenerationCancelled):
        raise
    except Exception:
        # Missing take, changed take, or unavailable provider: missing, never invented.
        return None, False
    cache = get_timing_cache_path(manager, book_token, uid)
    try:
        cached = get_cached_word_timing(cache, binding)
    except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        # A present-but-invalid cache is ambiguous, not missing.
        if "ambiguous" in str(error).lower() or "invalid" in str(error).lower() or "malformed" in str(error).lower():
            return None, True
        return None, False
    if cached is None:
        return None, False
    return cached, False


def _verify_identity(manager, index, book_token, uid):
    # Caller holds book state via the snapshot pattern; keep this pure.
    chunks = manager.load_chunks() if hasattr(manager, "load_chunks") else []
    if not 0 <= index < len(chunks) or chunks[index].get("uid") != uid:
        raise ValueError("Editor row changed during sidecar build.")


def _live_index_map(manager):
    """Map uid -> live row index for get_timing_inputs (real helper)."""
    try:
        live = manager.load_chunks() if hasattr(manager, "load_chunks") else []
    except (ExportCancelled, AudioGenerationCancelled):
        raise
    except Exception:
        return {}
    mapping = {}
    for idx, row in enumerate(live):
        if isinstance(row, dict) and isinstance(row.get("uid"), str):
            mapping.setdefault(row["uid"], idx)
    return mapping


def _assemble_with_store(manager, source_snapshot, cancel_check, staging_path, sources):
    """Shared timeline + PCM + fresh encode. Returns (timeline_data, fresh)."""
    pause_ms, same_speaker_pause_ms = source_snapshot.pause_defaults
    chunks_with_audio, skipped = manager._load_chunks_with_audio(
        cancel_check=cancel_check, chunks=source_snapshot.chunks,
        segment_transform=sources.save_segment)
    if not chunks_with_audio:
        raise ValueError("No audio segments found")
    # Synchronized coverage fails closed before any PCM/publication work.
    _require_full_admitted_coverage(source_snapshot, chunks_with_audio, skipped)
    orig_tokens = [token for _chunk, token in chunks_with_audio]
    decoded = ((chunk, sources.load_segment(token)) for chunk, token in chunks_with_audio)
    timeline = []
    for chunk, segment, start_ms in iter_timeline(
            decoded, pause_ms, same_speaker_pause_ms, cancel_check=cancel_check):
        timeline.append((chunk, sources.save_segment(segment), start_ms))
        del segment
    if not timeline:
        raise ValueError("No audio segments found")
    if len(timeline) != len(source_snapshot.chunks):
        raise ValueError("Synchronized read-along build refused: timeline lost admitted rows.")
    segments = [seg for _chunk, seg, _start in timeline]
    speakers = [chunk["speaker"] for chunk, _seg, _start in timeline]
    pause_overrides = [chunk.get("pause_after") for chunk, _seg, _start in timeline]
    raw = str(staging_path / "combined.pcm")
    plans = []
    settings = write_combined_pcm(segments, speakers, raw, pause_ms,
                                  same_speaker_pause_ms, pause_overrides, cancel_check,
                                  source_store=sources, pcm_plan_callback=plans.append)
    if settings is None:
        raise ValueError("Audio layout is not frame-plan compatible; read-along build refused.")
    if len(plans) != 1:
        raise ValueError("PCM assembler did not provide a frame plan.")
    plan = plans[0]
    bounds, layout, total_frames = _bounds_from_plan(plan, len(timeline))
    # Independent PCM check: file size must be exactly plan frames.
    pcm_info = os.lstat(raw)
    if _is_link_or_reparse(pcm_info) or not stat.S_ISREG(pcm_info.st_mode):
        raise ValueError("Produced PCM is not a regular file; refusing to publish.")
    pcm_bytes = pcm_info.st_size
    expected_bytes = int(total_frames) * int(layout[0]) * int(layout[2])
    if pcm_bytes != expected_bytes:
        raise ValueError("Produced PCM disagrees with its frame plan; refusing to publish.")
    # Fresh encode through the ordinary encoder + quality admission path.
    quality_options = get_export_quality_options(None)
    quality_plan = get_pcm_export_encoding_plan(plan, format_name='mp3', options=quality_options)
    fresh_mp3 = str(staging_path / "cloned_audiobook.mp3")
    quality_reports = []
    from audio_export import export_pcm_mp3
    export_pcm_mp3(raw, fresh_mp3, settings, cancel_check, bitrate=MP3_BITRATE,
                   quality_plan=quality_plan, quality_callback=quality_reports.append)
    quality_report = get_admitted_export_report(
        fresh_mp3, quality_plan,
        quality_reports[-1] if quality_reports else None, cancel_check)
    ensure_export_stage_current(fresh_mp3, quality_report, cancel_check)
    fresh_sha256, fresh_bytes = get_audio_file_sha256(fresh_mp3, cancel_check=cancel_check)
    if quality_report.get("sha256") != fresh_sha256:
        raise ValueError("Fresh MP3 identity disagrees with quality admission; refusing to publish.")
    timeline_data = {"timeline": timeline, "orig_tokens": orig_tokens, "bounds": bounds,
                     "layout": layout, "total_frames": int(total_frames),
                     "pause_ms": pause_ms, "same_speaker_pause_ms": same_speaker_pause_ms,
                     "skipped": skipped, "live_map": _live_index_map(manager),
                     "pcm_path": raw}
    fresh = {"path": fresh_mp3, "sha256": fresh_sha256, "bytes": fresh_bytes,
             "quality_report": quality_report}
    return timeline_data, fresh


def _captured_source_path(source_snapshot, exclude=()):
    """The single captured original-source path (``input_file_path``).

    It is the only snapshot identity key that is neither metadata
    (state/script/config) nor a resolved chunk-audio path nor an
    explicitly supplied extra. Any other count fails closed.
    """
    snapshot = source_snapshot
    manager = snapshot.manager
    state_path = os.path.join(snapshot.root, "state.json")
    known = {state_path,
             getattr(manager, "script_path", None),
             snapshot.path_contract.get("script_path") if isinstance(snapshot.path_contract, dict) else None,
             getattr(manager, "config_path", None),
             snapshot.path_contract.get("config_path") if isinstance(snapshot.path_contract, dict) else None}
    known.discard(None)
    known.update(set(snapshot.paths.values()))
    known.update(set(exclude))
    candidates = [path for path in snapshot.identities if path not in known]
    if len(candidates) != 1:
        raise ValueError(
            "Read-along source capture is ambiguous; refusing to publish "
            "without a single bound source identity.")
    return candidates[0]


def _require_app_source_receipt(source_snapshot, exclude=()):
    """Required app publication receipt from captured snapshot facts.

    Uses ``ExportSourceSnapshot`` facts for book, rows, source and pauses.
    The settings digest also reads config bytes, whose captured identity
    is rechecked before publication. An unavailable identity raises because the
    app download must be able to verify book/rows/source. The portable
    sidecar helper keeps an optional receipt for standalone use; app
    builds always pass the receipt returned here.
    """
    from editor_poll_snapshot import get_snapshot_digest

    book_token = get_snapshot_digest(list(source_snapshot.book))
    rows_digest = source_snapshot.saved_rows_digest
    if not isinstance(book_token, str) or _HEX64_RE.fullmatch(book_token) is None:
        raise ValueError("Read-along book identity is unavailable; refusing to publish.")
    if not isinstance(rows_digest, str) or _HEX64_RE.fullmatch(rows_digest) is None:
        raise ValueError("Read-along editor-rows identity is unavailable; refusing to publish.")
    source_path = _captured_source_path(source_snapshot, exclude=exclude)
    identity = source_snapshot.identities.get(source_path)
    if (not isinstance(identity, dict)
            or not isinstance(identity.get("sha256"), str)
            or _HEX64_RE.fullmatch(identity["sha256"]) is None):
        raise ValueError("Read-along source identity is unavailable; refusing to publish.")
    # Bind captured pauses plus the current config bytes. The snapshot's
    # source verification rejects config drift before publication, so a
    # receipt cannot publish with settings from a different source version.
    settings_digest = get_current_settings_digest(
        source_snapshot.manager, source_snapshot.pause_defaults)
    return {"book_token": book_token, "rows_digest": rows_digest,
            "source_sha256": identity["sha256"],
            "settings_digest": settings_digest}


# Signed-8 internal PCM -> unsigned-8 WAV bytes (bias 128), the same
# rule as audio_streaming/audio_export (audioop.bias(data, 1, 128)).
# A 256-byte table keeps the conversion bounded and streaming.
_SIGNED8_TO_UNSIGNED8 = bytes((value + 128) % 256 for value in range(256))


def _write_row_slice_wav(pcm_stream, path, layout, start_frame, end_frame,
                         cancel_check=None):
    """Write one row's PCM slice as a WAV for the Qwen worker.

    Supports the core PCM contract widths (1, 2, 4) — the pinned
    official Qwen decode path (soundfile/librosa into mono float32)
    imposes no 16-bit requirement. Widths 2/4 (signed little-endian)
    are written byte-exact; width 1 is internal SIGNED PCM biased to
    UNSIGNED WAV bytes (bias 128) once per streamed block. Rate,
    channels, exact frame range and waveform are preserved; source
    PCM/MP3 data is never modified (staging copy only). Streams in
    1 MiB blocks so an up-to-180 s slice is never held twice in
    memory, and polls cancellation during the copy.
    """
    channels, rate, width = layout
    if type(width) is not int or width not in (1, 2, 4):
        raise ValueError(
            "Qwen alignment staging needs standard PCM samples of "
            "width 1, 2 or 4; this export uses %r-byte samples." % (width,))
    frame_bytes = channels * width
    n_frames = int(end_frame) - int(start_frame)
    if n_frames <= 0:
        raise ValueError("Alignment slice has no frames.")
    pcm_stream.seek(int(start_frame) * frame_bytes)
    remaining = n_frames * frame_bytes
    import wave as _wave
    with _wave.open(str(path), "wb") as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(width)
        stream.setframerate(rate)
        while remaining > 0:
            if cancel_check is not None and cancel_check():
                raise ExportCancelled("Export cancelled")
            block = pcm_stream.read(min(1024**2, remaining))
            if not block:
                raise ValueError("Assembled PCM is shorter than the frame plan.")
            if width == 1:
                block = block.translate(_SIGNED8_TO_UNSIGNED8)
            stream.writeframes(block)
            remaining -= len(block)
    return n_frames / float(rate)


def _validate_worker_provider(provider, capability):
    """Strict production check of the worker's provider report.

    Text/time structural validation cannot prove which model
    executed, so the report returned by the worker is compared
    against the pinned job/runtime contract (device, dtype,
    qwen-asr version, decoder/adapter report) before any token is
    published. A missing or mismatched report refuses the build.
    This is the strict production entry; legacy component fixtures
    must supply a matching report rather than bypass this check.
    """
    if not isinstance(provider, dict) or not provider:
        raise ValueError(
            "Qwen alignment worker returned no provider report; "
            "refusing to publish unverified timings.")
    device = provider.get("device")
    if not isinstance(device, str) or not device:
        raise ValueError("Qwen alignment worker provider device is missing.")
    pinned_device = capability.get("device") if isinstance(capability, dict) else None
    if pinned_device and device != pinned_device:
        raise ValueError(
            "Qwen alignment worker ran on device %r, not the pinned "
            "%r; refusing to publish." % (device, pinned_device))
    dtype = provider.get("dtype")
    if not isinstance(dtype, str) or not dtype:
        raise ValueError("Qwen alignment worker provider dtype is missing.")
    pinned_dtype = capability.get("dtype") if isinstance(capability, dict) else None
    if pinned_dtype and dtype != pinned_dtype:
        raise ValueError(
            "Qwen alignment worker ran with dtype %r, not the pinned "
            "%r; refusing to publish." % (dtype, pinned_dtype))
    version = provider.get("qwen_asr_version")
    if not isinstance(version, str) or version in ("", "unknown"):
        raise ValueError(
            "Qwen alignment worker qwen-asr version is unverified; "
            "refusing to publish.")
    pinned_version = capability.get("qwen_asr_version") if isinstance(capability, dict) else None
    if pinned_version and version != pinned_version:
        raise ValueError(
            "Qwen alignment worker reported qwen-asr %r, not the pinned "
            "%r; refusing to publish." % (version, pinned_version))
    for key in ("decoder", "encoder_adapter"):
        value = provider.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(
                "Qwen alignment worker provider %s report is missing." % key)


def _require_qwen_provider_current(timing_runtime, capability, timing, cancel_check):
    """Recheck captured runtime/model/code before launch and publication."""
    from qwen_runtime import (get_qwen_provider_digest,
                              get_qwen_runtime_digest,
                              get_qwen_runtime_identity)
    try:
        fresh_runtime = get_qwen_runtime_identity(
            timing_runtime["python"], cancel_check=cancel_check)
        if (get_qwen_runtime_digest(fresh_runtime)
                != timing_runtime.get("runtime_digest")):
            raise ValueError(
                "Qwen runtime changed during the build (interpreter "
                "or package replaced); refusing to publish.")
        current_digest = get_qwen_provider_digest(
            capability["model_dir"], runtime_identity={
                "qwen_asr_version": timing.get("qwen_asr_version"),
                "torch_version": timing.get("torch_version"),
                "device": timing.get("device"),
                "dtype": timing.get("dtype"),
                "identity": fresh_runtime},
            cancel_check=cancel_check)
    except ValueError as error:
        if cancel_check() and "cancelled" in str(error).lower():
            raise ExportCancelled("Export cancelled") from error
        raise ValueError(str(error)) from error
    if current_digest != timing.get("provider_digest"):
        raise ValueError(
            "Qwen provider changed during the build (model or "
            "interpreter replaced); refusing to publish.")


def collect_aligned_rows(data, language_name, capability, cancel_check, staging_path,
                         task_lease_fd=None, prepared_texts=None, before_worker=None,
                         worker_env=None):
    """Run real Qwen alignment against the captured assembled PCM.

    Audio comes from ``data["pcm_path"]`` at the exact promoted
    ``source_frame_ranges`` — never from rounded timeline anchors. One
    streamed row WAV is written per row (never the whole book, never
    one WAV per window); the single loaded-model worker then performs
    bounded sequential slices per row: measured previous-end cursor,
    20-second estimated text target, 3-second tail and 3-second
    growth, every real call within the 180-second cap. Window guesses
    only schedule inference: the parent independently validates the
    worker's actual windows (frame offsets, text scopes, call bound)
    and re-runs the strict token + exact-coverage guards per window
    and on the merged row. Returns (aligned_rows, report) where
    aligned_rows fits build_epub_readaloud's aligned_rows shape and
    tokens carry row-relative seconds.
    """
    from epub_readaloud import is_wordless_epub_row
    from qwen_align import (MAX_TEXT_CHARS, count_units, cover_ranges,
                            get_aligner_windows, split_sentences,
                            validate_sequential_windows)
    from qwen_runtime import (MAX_JOB_BYTES, get_qwen_worker_command,
                              run_qwen_alignment_full)

    layout = data["layout"]
    bounds = data["bounds"]
    timeline = data["timeline"]
    pcm_path = data["pcm_path"]
    align_dir = Path(staging_path) / "qwen"
    align_dir.mkdir(parents=True, exist_ok=True)

    if len(timeline) != len(bounds):
        raise ValueError("Qwen alignment refused: missing row bounds.")
    if len(timeline) > 10000 or len(bounds) > 10000:
        raise ValueError("Qwen alignment refused: too many rows for one build.")
    # Planning pass: bounds are enforced before any WAV is written and
    # before inference, so an oversized book fails without disk churn.
    rows = []
    total_windows = 0
    total_chars = 0
    estimated_job_bytes = 0
    for position, ((chunk, _segment, _start_ms), (start_frame, end_frame)) in enumerate(zip(timeline, bounds)):
        ensure_audio_export_active(cancel_check)
        if prepared_texts is not None:
            if position >= len(prepared_texts) or not isinstance(prepared_texts[position], str):
                raise ValueError("Qwen alignment refused: missing prepared text for row %d." % position)
            prepared = prepared_texts[position]
        else:
            prepared = get_speech_preparation(chunk.get("text", ""), chunk.get("instruct"))["text"]
        if len(prepared) > MAX_TEXT_CHARS:
            raise ValueError("Qwen alignment refused: row %d exceeds its size limit." % position)
        total_chars += len(prepared)
        if total_chars > 10 * 1024 * 1024:
            raise ValueError("Qwen alignment refused: book exceeds its size limit.")
        if is_wordless_epub_row(prepared):
            continue
        sentences = cover_ranges(prepared, split_sentences(prepared))
        if not sentences:
            raise ValueError("Qwen alignment refused: row %d has no sentences." % position)
        total_frames = int(end_frame) - int(start_frame)
        row_duration = total_frames / float(layout[1])
        units = [{"start": s, "end": e, "words": count_units(prepared[s:e])}
                 for s, e in sentences]
        try:
            windows = get_aligner_windows(row_duration, units, text=prepared)
        except ValueError as error:
            raise ValueError("Qwen alignment row %d could not be planned: %s" % (position, str(error)[:512])) from error
        total_windows += len(windows)
        # The actual job payload carries each row's text once plus
        # per-window metadata (char offsets/estimates, no piece text),
        # so the estimate counts prepared once, not twice via pieces.
        estimated_job_bytes += len(prepared.encode("utf-8")) + 512 * len(windows)
        for window in windows:
            piece = prepared[window["char_start"]:window["char_end"]]
            if not piece.strip():
                raise ValueError("Qwen alignment window has no text.")
        if total_windows > 10000 or estimated_job_bytes > MAX_JOB_BYTES:
            raise ValueError("Qwen alignment refused: book exceeds its size limit.")
        rows.append({"position": position, "text": prepared,
                     "start_frame": int(start_frame), "end_frame": int(end_frame),
                     "duration": row_duration, "windows": windows,
                     "total_frames": total_frames})
    if not rows:
        raise ValueError("Qwen alignment refused: book has no alignable words.")
    jobs = []
    with _open_bounded_regular_stream(pcm_path, file_description="Assembled PCM") as pcm_stream:
        for row in rows:
            position = row["position"]
            start_frame, end_frame = row["start_frame"], row["end_frame"]
            ensure_audio_export_active(cancel_check)
            wav_path = align_dir / ("row-%d.wav" % position)
            _write_row_slice_wav(
                pcm_stream, wav_path, layout,
                int(start_frame), int(end_frame),
                cancel_check=cancel_check)
            jobs.append({
                "id": "r%d" % position,
                "wav_path": str(wav_path), "text": row["text"],
                "duration_sec": row["duration"],
                "windows": [{
                    "char_start": window["char_start"],
                    "char_end": window["char_end"],
                    "est_start_sec": window["start_sec"],
                    "est_end_sec": window["end_sec"],
                } for window in row["windows"]],
            })

    job_path = align_dir / "job.json"
    result_path = align_dir / "result.json"
    slice_dir = align_dir / "slices"
    slice_dir.mkdir(parents=True, exist_ok=True)
    job_payload = json.dumps({
        "model_dir": capability["model_dir"], "device": capability["device"],
        "dtype": capability.get("dtype"), "language": language_name,
        "qwen_asr_version": capability.get("qwen_asr_version"),
        "slice_dir": str(slice_dir),
        "rows": jobs}, ensure_ascii=False)
    job_bytes = job_payload.encode("utf-8")
    if len(job_bytes) > MAX_JOB_BYTES:
        raise ValueError("Qwen alignment job exceeds its size limit.")
    job_path.write_bytes(job_bytes)
    if before_worker is not None:
        before_worker()
    tokens_by_id, windows_by_id, provider = run_qwen_alignment_full(
        get_qwen_worker_command(capability["python"]), job_path, result_path,
        cancel_check, task_lease_fd=task_lease_fd, worker_env=worker_env)
    _validate_worker_provider(provider, capability)

    expected_ids = {"r%d" % row["position"] for row in rows}
    if set(tokens_by_id) != expected_ids or set(windows_by_id) != expected_ids:
        raise ValueError(
            "Qwen alignment worker returned wrong row keys; refusing to publish.")

    aligned_rows = [{"tokens": []} for _ in timeline]
    window_total = 0
    for row in rows:
        row_id = "r%d" % row["position"]
        try:
            row_tokens = validate_sequential_windows(
                row["text"], row["windows"], windows_by_id.get(row_id),
                tokens_by_id.get(row_id),
                sample_rate=int(layout[1]), total_frames=int(row["total_frames"]),
                row_duration_sec=row["duration"])
        except ValueError as error:
            raise ValueError("Qwen alignment row %d failed validation: %s" % (row['position'], str(error)[:512])) from error
        aligned_rows[row["position"]] = {"tokens": row_tokens}
        window_total += len(row["windows"])
    report = {"rows": len(aligned_rows), "windows": window_total,
              "slices": window_total}
    return aligned_rows, report


def build_sidecar_export(manager, cancel_check, progress_callback=None, *,
                         includes_text=False, chunks=None, audio_path=None,
                         book_token=None, runtime=None):
    """Build the sidecar bound to a freshly encoded MP3. Returns (ok, msg)."""
    from export_staging import create_export_staging
    audio_path = audio_path or os.path.join(manager.root_dir, "cloned_audiobook.mp3")
    output_path = get_sidecar_output_path(manager.root_dir)
    staging = create_export_staging(manager.root_dir, "sidecar")
    pending = str(staging.path / "readalong.sidecar.json")
    retain = [False]
    try:
        source_snapshot = ExportSourceSnapshot(manager, chunks, cancel_check)
        # App builds require the receipt seam before any assembly.
        app_receipt = _require_app_source_receipt(source_snapshot)
        with PCMSourceStore(manager.root_dir, lambda: ensure_audio_export_active(cancel_check)) as sources:
            data, fresh = _assemble_with_store(
                manager, source_snapshot, cancel_check, staging.path, sources)
            timeline = data["timeline"]
            bounds = data["bounds"]
            layout = data["layout"]
            total_frames = data["total_frames"]
            live_map = data["live_map"]
            resolved_book_token, resolved_runtime = _resolve_word_runtime(manager, book_token, runtime)
            entries = []
            for position, ((chunk, _segment, _start_ms), (start_frame, end_frame)) in enumerate(
                    zip(timeline, bounds, strict=True)):
                ensure_audio_export_active(cancel_check)
                prepared = get_speech_preparation(chunk.get("text", ""), chunk.get("instruct"))["text"]
                text = prepared if includes_text else None
                # Pause frames are the actual gaps in the produced PCM
                # (next start - current end); defaults/overrides were baked
                # into the shared plan that produced those bounds.
                if position + 1 < len(bounds):
                    pause_frames = int(bounds[position + 1][0] - end_frame)
                else:
                    pause_frames = 0
                entries.append({"index": position, "chunk": chunk, "prepared": prepared,
                                "text": text, "start_frame": start_frame, "end_frame": end_frame,
                                "pause_frames_after": pause_frames,
                                "speaker": chunk.get("speaker")})
            # Sections are the chapters every other export uses (#1921): one
            # decision, so a status window is not a section here alone.
            starts = sorted({0} | {first for _, first, _ in manager._chapter_groups(
                [row["chunk"] for row in entries], False)}) if entries else []
            for position, row in enumerate(entries):
                row["section"] = f"sec-{len([p for p in starts if p <= position]):04d}"
                status, words = "missing", None
                if resolved_runtime is not None and resolved_book_token is not None:
                    uid = row["chunk"].get("uid")
                    live_index = live_map.get(uid, position) if isinstance(uid, str) else position
                    cached, ambiguous = _get_word_cache_for_row(
                        manager, live_index, row["chunk"], resolved_book_token,
                        resolved_runtime, cancel_check)
                    if ambiguous:
                        status = "ambiguous"
                    elif cached is not None:
                        chunk_shape = None
                        trim_head_seconds = None
                        trim_tail_seconds = None
                        try:
                            from audio_pcm_producer import get_pcm_source_shape
                            original = sources.load_segment(data["orig_tokens"][position])
                            chunk_shape = get_pcm_source_shape(original)
                            head_ms, end_ms = get_trim_bounds_ms(original, cancel_check=cancel_check)
                            trim_head_seconds = head_ms / 1000.0
                            trim_tail_seconds = max(0, (len(original) - end_ms) / 1000.0)
                        except (ExportCancelled, AudioGenerationCancelled):
                            raise
                        except Exception:
                            status = "ambiguous" if trim_head_seconds is None else status
                            words = None
                            chunk_shape = None
                        if chunk_shape is not None and trim_head_seconds is not None:
                            words, status = map_word_spans_to_frames(
                                cached, chunk_shape, layout, row["start_frame"], row["end_frame"],
                                trim_head_seconds=trim_head_seconds,
                                trim_tail_seconds=trim_tail_seconds or 0.0)
                            if status == "aligned-estimated" and not words:
                                status = "ambiguous"
                                words = None
                row["status"] = status
                row["words"] = words
                del row["chunk"]
            binding = {"audio_sha256": fresh["sha256"], "audio_bytes": fresh["bytes"],
                       "sample_rate": int(layout[1]), "channels": int(layout[0]),
                       "sample_width": int(layout[2]), "frames": int(total_frames)}
            doc, raw_bytes = build_readalong_sidecar(
                entries=entries, binding=binding, includes_text=includes_text,
                cancel_check=cancel_check, source_receipt=app_receipt)
            Path(pending).write_bytes(raw_bytes)
            sidecar_report = get_export_report_for_staged(pending, {"sidecar_bytes": len(raw_bytes)})
            sidecar_report["timing"] = get_readalong_timing_report(doc)
        ensure_audio_export_active(cancel_check)
        source_snapshot.verify_sources()
        ensure_export_stage_current(fresh["path"], fresh["quality_report"], cancel_check)
        # One immutable export: fresh MP3 + sidecar published together with
        # rollback (chapter pattern), not sequential replaces.
        _publish_pair_transaction(
            source_snapshot,
            [(fresh["path"], audio_path, fresh["quality_report"]),
             (pending, output_path, sidecar_report)],
            cancel_check, staging.path, retain)
        return True, f"readalong.sidecar.json ({len(raw_bytes)} bytes)"
    except ExportCancelled:
        return False, "Export cancelled"
    except AudioGenerationCancelled as error:
        if cancel_check():
            return False, "Export cancelled"
        return False, f"Read-along sidecar failed: {error} Rebuild the export and retry."
    except ExportRecoveryPending as error:
        return False, str(error)
    except ExportCommitUncertain:
        raise
    except WindowsOwnerCleanupError:
        raise
    except Exception as error:
        return False, f"Read-along sidecar failed: {error} Rebuild the export and retry."
    finally:
        if not retain[0]:
            try:
                os.unlink(pending)
            except OSError:
                pass
        try:
            staging.finish(remove=not retain[0])
        except OSError:
            pass


# The resolver's refusal codes, in words a user can act on. The recovery text
# below is chosen from the code so a message only offers a route that works for
# that case (#2355 L1/L2): a re-upload cannot reattach a saved book whose
# binding chain the upload route would also refuse. The ``active_*`` codes name
# the root active binding rather than the saved book's companion file.
_SAVED_SOURCE_REFUSAL_REASONS = {
    'missing_binding': "The saved book has no original-source binding",
    'missing_source': "The saved book's bound source file is missing",
    'changed_source': "The saved script or its source changed after they were linked",
    'damaged_binding': "The saved book's source binding is damaged",
    'outside_library': "The saved book's source binding points outside the library",
    'cycle': "The saved book's source binding chain loops",
    'hop_limit': "The saved book's source binding chain is too long",
    'unverifiable': "The saved book's source binding cannot be verified",
    # The root active binding is a different file from the saved companion.
    # Naming it separately keeps a refusal from blaming the saved book's
    # intact binding (#2419 review).
    'active_missing_binding': "The active book has no original-source binding",
    'active_damaged_binding': "The active book's source binding is damaged",
    'active_changed_source': "The active book was loaded from an earlier copy of the saved script",
    'active_changed_token': "The active book's binding names an earlier book generation",
    'active_changed_script': "The active book's script has unpublished changes that no longer match its published binding",
    'active_pending_selection': "The active book is waiting for a published script",
    'active_missing_script': "The active book has no published script",
    'active_damaged_script': "The active book's published script cannot be read or validated",
    'active_unverifiable_state': "The active book's selection state cannot be verified",
}

# The active selection and the saved chain report refusals independently.
_ACTIVE_BINDING_STATE = {
    'missing_binding': 'active_missing_binding',
    'damaged_binding': 'active_damaged_binding',
    'changed_token': 'active_changed_token',
    'changed_script': 'active_changed_script',
    'pending_selection': 'active_pending_selection',
    'missing_script': 'active_missing_script',
    'damaged_script': 'active_damaged_script',
    'unverifiable_state': 'active_unverifiable_state',
}
_READALOUD_STATE_RESTORE_ADVICE = f"{SELECTION_STATE_RESTORE_ADVICE} before retrying the export."


def _active_binding_state(code):
    """Tag a refusal from the active selection or its published script."""
    return _ACTIVE_BINDING_STATE.get(code, 'active_damaged_binding')


def _saved_script_source_name(source_txt):
    """The source spelling when it is a saved script, else None.

    One check for the message builder, the locator and the candidate scan
    (Rule 15). Path-like inputs are accepted so callers need not normalize the
    selected source first.
    """
    if not isinstance(source_txt, (str, os.PathLike)):
        return None
    try:
        source_name = os.fspath(source_txt)
    except TypeError:
        return None
    if not isinstance(source_name, str) or not source_name.lower().endswith('.json'):
        return None
    return source_name


def _is_saved_script_source(source_txt):
    """True when the selected source is a saved script (the only kind with a chain)."""
    return _saved_script_source_name(source_txt) is not None


def _retained_epub_candidate(origin):
    """The canonical retained EPUB named by a verified origin, if it exists."""
    source_path = origin.get('source_path') if isinstance(origin, dict) else None
    if not isinstance(source_path, str) or not source_path:
        return None
    from source_upload_publication import get_retained_epub_path
    retained_path = get_retained_epub_path(source_path)
    return retained_path if os.path.isfile(retained_path) else None


def _saved_book_origin_state(data_dir, source_txt, cancel_check=None):
    """Walk a saved book's chain once: ``(origin, state, source_file_missing)``.

    This is the one walk the retained-EPUB locator and the recovery text share
    (#2355, #2419). ``origin`` is the resolver's verified result, or None when
    the source is not a saved script or the chain is refused; the canonical
    retained file is derived from it by ``_retained_epub_candidate``. A missing
    terminal source file is not a refusal here: the upload route trusts the
    saved binding's recorded digest. ``state`` is ``'not_saved_script'``,
    ``'verified'``, a resolver refusal code for the saved companion, an
    ``active_*`` code for the root active binding, or ``'unverifiable'`` for an
    unexpected read failure. ``source_file_missing`` is true when the verified
    walk did not end at a real terminal file.

    The saved chain is walked without the active digest, so a stale active
    binding cannot hide a canonical retained EPUB whose saved chain verifies
    (#2419 review). The active book's reattachment gates are read
    independently: the recorded digest, book token and published Editor
    script must all still match (#2529), then that digest is compared with the
    digest the walk recorded for hop 0. A mismatch only refuses the
    reattachment advice, never the retained file. Missing or unreadable active
    bindings likewise refuse that advice while the saved chain can still
    locate the bytes. Cancellation from any read propagates by its own type
    instead of becoming a fallback case.
    """
    source_name = _saved_script_source_name(source_txt)
    if source_name is None:
        return None, 'not_saved_script', False
    from script_selection_binding import (
        SavedSourceResolutionError, get_active_reattachment_digest,
        resolve_saved_book_reattachment)
    active_state = None
    active_sha256 = None
    try:
        active_sha256 = get_active_reattachment_digest(
            data_dir, source_name, cancel_check=cancel_check)
    except SavedSourceResolutionError as error:
        logger.debug("retained EPUB: active script binding refused (%s)",
                     error.code)
        active_state = _active_binding_state(error.code)
    except (OSError, ValueError) as error:
        logger.debug("retained EPUB: active script binding failed (%s)",
                     type(error).__name__)
        active_state = 'active_damaged_binding'
    else:
        if active_sha256 is None:
            active_state = _active_binding_state('missing_binding')
    try:
        origin = resolve_saved_book_reattachment(
            data_dir, source_txt, cancel_check=cancel_check)
    except SavedSourceResolutionError as error:
        # An unverifiable saved chain is a fallback case, never a build
        # failure; the code names why (missing_binding, changed_source, ...).
        logger.debug("retained EPUB: saved-source reattachment refused (%s)",
                     error.code)
        return None, error.code, False
    except (OSError, ValueError) as error:
        logger.debug("retained EPUB: saved-source reattachment failed (%s)",
                     type(error).__name__)
        return None, 'unverifiable', False
    source_path = origin.get('source_path') if isinstance(origin, dict) else None
    hop0_script_sha256 = (origin.get('hop0_script_sha256')
                          if isinstance(origin, dict) else None)
    # Preserve the settled contract: only None means the walk ended without a
    # terminal file; the resolver never returns an empty-string path.
    source_file_missing = source_path is None
    if active_state is None and active_sha256 != hop0_script_sha256:
        active_state = 'active_changed_source'
    return origin, active_state or 'verified', source_file_missing


def _saved_book_reattachment_state(data_dir, source_txt, cancel_check=None):
    """The upload route's answer: ``(state, source_file_missing)``.

    Uses ``_saved_book_origin_state``, the same single walk the locator uses
    and the upload route performs (``require_terminal_file=False``), so the
    recovery text only ever offers a route that route accepts. ``state`` is
    ``'verified'`` when the chain resolves and the active binding's recorded
    digest, book token and published Editor script all still match what the
    route requires, else a refusal code that names the refused file:
    ``active_*`` for the root active binding, otherwise the resolver's
    saved-companion code (#2355 gate 2, #2419 review, #2529).
    ``source_file_missing`` is true when that walk did not end at a real
    terminal file, which is what makes a leftover companion force the re-upload
    under a new name; it never decides whether the re-upload works.
    """
    _origin, state, source_file_missing = _saved_book_origin_state(
        data_dir, source_txt, cancel_check=cancel_check)
    return state, source_file_missing


def get_retained_epub_receipt_sha256(receipt):
    """The receipt's retained-EPUB digest, one access shape for every consumer.

    ``get_validated_epub_receipt`` always supplies the key, but the Editor's
    timing check is also reachable with a synthetic receipt in tests. A missing
    digest refuses loudly instead of silently skipping the hash gate.
    """
    digest = receipt.get("retained_epub_sha256") if isinstance(receipt, dict) else None
    if not isinstance(digest, str) or _HEX64_RE.fullmatch(digest) is None:
        raise ValueError("EPUB read-aloud receipt has no retained EPUB digest; rebuild it.")
    return digest


def _source_folder_is_uploads(source_txt, uploads_dir):
    """True when the source already lives in the upload folder it was scanned for.

    Only then does the upload route reuse the canonical TXT (and reattach a
    missing retained file) for byte-identical bytes, which is what makes the
    re-upload advice safe. An outside source (batch/library file) is not
    reachable by that reuse path.

    ``uploads_dir`` is required and is the one directory the caller scanned
    with; it is not re-read from ``core`` here, so the message can never
    compare against a different folder than the scan used (Rule 15). Passing
    ``None`` raises instead of silently selecting the "imports a new book"
    wording (#2355 N-a).
    """
    if uploads_dir is None:
        raise TypeError(
            "uploads_dir is required to decide the saved-source recovery wording")
    try:
        folder = os.path.dirname(os.path.abspath(os.fspath(source_txt)))
        return (_retained_scan_key(folder)
                == _retained_scan_key(os.path.abspath(os.fspath(uploads_dir))))
    except (OSError, TypeError, ValueError):
        return False


def _retained_epub_missing_message(source_txt, uploads_dir, saved_chain_state=None, *,
                                   source_file_missing=False):
    """The missing-bytes refusal, honest for every saved-book state (#2355).

    The upload route reattaches the retained file for byte-identical bytes, so
    re-uploading the identical EPUB is valid recovery exactly when the shared
    upload-route check (``_saved_book_reattachment_state``) verifies. That holds
    even when the terminal source file is gone: the upload route trusts the
    saved binding's recorded digest, so ``missing_source`` from the
    retained-locating walk is no longer worded as "cannot reattach". When the
    chain itself is refused (no binding, changed script/source, damaged or
    foreign binding, loop, hop limit), the upload route refuses the same chain
    and leaves the selection pending, so the message names the actual reason
    and offers restoring the retained file. Unverifiable active state also
    needs to be restored before export can verify the selected source.

    ``source_file_missing`` records that the original source file is gone while
    its stale companion may remain: the re-upload then keeps rendered audio but
    can return the book under a new name (for example ``book_2``).
    """
    if _is_saved_script_source(source_txt):
        head = ("Retained EPUB bytes are missing for this book: no '.source.epub' "
                "file matching its recorded EPUB origin was found in the source's "
                "folder or the upload folder.")
        if saved_chain_state == 'verified':
            tail = ("keeps rendered audio when the saved script is unchanged (the "
                    "re-upload becomes the selected source instead of the saved "
                    "script). ")
            if source_file_missing:
                tail += ("The book may return under a new name (for example "
                         "'book_2') while a companion file left by the missing "
                         "source is still in the upload folder. ")
            else:
                tail += "It is reattached under the same book. "
            return (head + " Restore the original EPUB there as a matching "
                    "'.source.epub' file, or re-upload the byte-identical EPUB: it "
                    + tail + "Re-uploading a different edition starts a new book and "
                    "resets rendered audio.")
        reason = _SAVED_SOURCE_REFUSAL_REASONS.get(saved_chain_state)
        if reason is not None:
            state_recovery = (
                " " + _READALOUD_STATE_RESTORE_ADVICE
                if saved_chain_state == 'active_unverifiable_state' else "")
            return (head + " %s, so re-uploading the EPUB cannot reattach this saved "
                    "book. Restore the original EPUB there as a matching "
                    "'.source.epub' file." % reason + state_recovery)
        return head + (" Restore the original EPUB there as a matching '.source.epub' "
                       "file.")
    head = ("Retained EPUB bytes are missing for this book: no '.source.epub' file "
            "matching its recorded EPUB origin was found in the source's folder.")
    if _source_folder_is_uploads(source_txt, uploads_dir):
        return (head + " Restore the original EPUB there as a matching '.source.epub' "
                "file, or re-upload the byte-identical EPUB: it is reattached under the "
                "same book, so the retained bytes are restored. Re-uploading a different "
                "edition resets rendered audio.")
    return (head + " Restore the original EPUB there as a matching '.source.epub' "
            "file. Re-uploading the EPUB imports a new book and does not restore this one.")


def _stale_source_provenance_message(source_txt, uploads_dir, *,
                                     companion_present=False,
                                     saved_chain_state=None,
                                     source_file_missing=False):
    """The stale-provenance refusal with a recovery that does not lie (#2355).

    A saved script can be stale because its ``.publication.json`` companion no
    longer matches the script (edited script), because the companion is
    missing, or because it never had one (a pre-companion save). The
    missing-companion case recovers through the byte-identical re-upload exactly
    when the shared upload-route check (``_saved_book_reattachment_state``)
    verifies, including when the terminal source file is gone; the other cases
    say what actually helps. ``source_file_missing`` adds the possible new book
    name that a leftover companion causes.
    """
    if _is_saved_script_source(source_txt):
        if companion_present:
            return ("Source provenance is stale: the saved book's '.publication.json' "
                    "companion no longer matches the saved script (the script was "
                    "edited or the companion was replaced). Restore the saved script's "
                    "original bytes, or restore a companion that matches it, before "
                    "EPUB read-aloud export.")
        if saved_chain_state == 'verified':
            placed = ("It may return under a new name (for example 'book_2') while "
                      "a companion file left by the missing source is still in the "
                      "upload folder. " if source_file_missing
                      else "It is reattached under the same book. ")
            return ("Source provenance is stale: the saved book's '.publication.json' "
                    "companion is missing. Restore that companion file, or re-upload "
                    "the byte-identical source book: it keeps rendered audio when the "
                    "saved script is unchanged (the re-upload becomes the selected "
                    "source instead of the saved script). " + placed +
                    "Re-uploading a changed source or a different edition starts a "
                    "new book and resets rendered audio.")
        reason = _SAVED_SOURCE_REFUSAL_REASONS.get(saved_chain_state)
        if reason is not None:
            return ("Source provenance is stale: the saved book has no "
                    "'.publication.json' companion. %s, so its EPUB origin cannot be "
                    "checked. Restore the saved book's '.publication.json' companion "
                    "if you have a copy; re-uploading the source cannot reattach this "
                    "saved book." % reason)
        return ("Source provenance is stale: the saved book's '.publication.json' "
                "companion is missing. Restore that companion file before EPUB "
                "read-aloud export; re-uploading the source does not restore it.")
    if _source_folder_is_uploads(source_txt, uploads_dir):
        return ("Source provenance is stale; re-upload the byte-identical source file "
                "to rebind it without creating a new book or resetting rendered audio "
                "before EPUB read-aloud export. Re-uploading a changed source resets "
                "rendered audio.")
    return ("Source provenance is stale; restore the source's '.publication.json' "
            "beside it before EPUB read-aloud export. Re-uploading the source imports "
            "a new book.")


def _retained_scan_key(path):
    """One spelling per directory: symlinks resolved, case folded (Windows)."""
    return os.path.normcase(os.path.realpath(path))


def _dedupe_retained_scan_dirs(primary_dir, extras, key=None):
    """Primary directory plus extras, one spelling each.

    ``key`` is injectable only so tests can prove the case-folding contract on
    a case-sensitive filesystem; production always uses the realpath+normcase
    key. A duplicate spelling would otherwise match every retained file twice
    and report a false "Multiple retained EPUB files".
    """
    key = key or _retained_scan_key
    directories = [primary_dir]
    known = {key(primary_dir)}
    for directory in extras:
        if not isinstance(directory, str) or not directory or not os.path.isdir(directory):
            continue
        marker = key(directory)
        if marker in known:
            continue
        known.add(marker)
        directories.append(directory)
    return directories


def get_verified_retained_epub(source_txt, expected_sha256, cancel_check=None, *,
                               data_dir=None, uploads_dir,
                               read_bytes=False):
    """Return ``(path, bytes_or_None)`` whose bytes carry an expected sha.

    One resolver -> hash gate -> bounded fallback sequence shared by the
    read-aloud build and both Editor lookup sites (Rule 15, #2355). A saved
    script's binding may name the canonical retained EPUB, but it only
    supplies a candidate: the bytes read from it must hash to one of
    ``expected_sha256``, and anything missing, unreadable or mismatching falls
    through to the origin-gated scan. ``read_bytes`` returns the exact verified
    bytes for callers that parse them (the build and the Editor's EPUB-language
    check), which must never re-read the retained file; the Editor's download
    provenance check streams the same version-fenced hash instead.

    ``uploads_dir`` is required: it is the one folder the fallback scan and the
    recovery wording use, so a caller that forgets it fails loudly (#2355 N-a).

    Raises ValueError (the caller-owned refusal, including the recovery
    message) when nothing verifies.
    """
    if isinstance(expected_sha256, str):
        expected_sha256 = (expected_sha256,)
    wants = frozenset(value for value in (expected_sha256 or ())
                      if isinstance(value, str) and _HEX64_RE.fullmatch(value))
    if not wants:
        raise ValueError("This book has no retained EPUB provenance.")

    def verify(path):
        if read_bytes:
            content = get_retained_epub_bytes(path, cancel_check)
            return hashlib.sha256(content).hexdigest(), content
        return get_retained_epub_sha256(path, cancel_check), None

    # One chain walk supplies both the canonical candidate and the recovery
    # state; a missing terminal file does not stop an identical re-upload from
    # reattaching the saved book (#2355 gate 2, #2419).
    origin, reattachment_state, source_file_missing = (
        _saved_book_origin_state(data_dir, source_txt, cancel_check)
        if data_dir else (None, 'not_saved_script', False))
    candidate = _retained_epub_candidate(origin)
    if candidate is not None:
        try:
            digest, content = verify(candidate)
        except (OSError, ValueError):
            digest, content = None, None
        if digest in wants:
            return candidate, content
    retained_path = get_retained_epub_candidate_path(
        source_txt, cancel_check, origin_hashes=wants,
        uploads_dir=uploads_dir, saved_chain_state=reattachment_state,
        source_file_missing=source_file_missing)
    digest, content = verify(retained_path)
    if digest not in wants:
        raise ValueError("Retained EPUB bytes do not match the source provenance; refusing to export.")
    return retained_path, content


def get_retained_epub_candidate_path(source_txt, cancel_check=None, *, origin_hashes,
                                     uploads_dir, saved_chain_state=None,
                                     source_file_missing=False):
    """Locate a candidate; callers verify the actual bytes they consume.

    Canonical paths keep legacy download semantics. A renamed fallback
    requires current provenance and exhaustive, bounded ambiguity checks.
    ``origin_hashes`` is always supplied by the shared lookup; the bytes still
    have to match one of them. ``uploads_dir`` is required and is the upload
    folder the caller's scan uses. For a loaded saved script it is added as a
    scan directory, because the selected ``input_file_path`` is the script
    rather than the extracted TXT beside which the retained EPUB lives
    (#2349). The same directory decides the recovery wording, so message and
    scan can never name two different folders (Rule 15). A direct TXT already
    has its own folder as the primary directory, so extra directories are
    ignored for it; otherwise an identical copy in uploads could turn an
    unambiguous batch source into a false duplicate. ``saved_chain_state`` is
    the upload route's reattachment answer from the shared lookup, so a refusal
    can name its real reason; ``source_file_missing`` lets a verified chain say
    the book may return under a new name.
    """
    import stat
    from archive_utils import MAX_ARCHIVE_MEMBERS, MAX_ARCHIVE_BYTES
    from source_upload_publication import get_retained_epub_path
    if cancel_check is not None:
        ensure_audio_export_active(cancel_check)
    retained_path = get_retained_epub_path(source_txt)
    if os.path.isfile(retained_path):
        return retained_path
    wants = frozenset(origin_hashes)
    if not wants:
        raise ValueError("This book has no retained EPUB provenance.")
    matches = []
    scanned = 0
    scanned_bytes = 0
    extras = []
    if _is_saved_script_source(source_txt):
        extras.append(uploads_dir)
    directories = _dedupe_retained_scan_dirs(
        os.path.dirname(retained_path), extras)
    for directory in directories:
        with os.scandir(directory) as candidates:
            for entry in candidates:
                if cancel_check is not None:
                    ensure_audio_export_active(cancel_check)
                scanned += 1
                if scanned > MAX_ARCHIVE_MEMBERS:
                    raise ValueError("Retained-source search exceeds its entry budget; restore the source filename or re-upload.")
                if not entry.name.endswith(".source.epub"):
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                except OSError as error:
                    raise ValueError("Retained-source search could not inspect every candidate; restore the source filename or re-upload.") from error
                if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_RETAINED_EPUB_BYTES:
                    continue
                size = info.st_size
                scanned_bytes += size
                if scanned_bytes > MAX_ARCHIVE_BYTES:
                    raise ValueError("Retained-source search exceeds its byte budget; restore the source filename or re-upload.")
                try:
                    # Exact initial-size cap: growth cannot escape the cumulative
                    # budget, and cancellation is polled between bounded reads.
                    if get_audio_file_sha256(entry.path, limit=size, cancel_check=cancel_check)[0] in wants:
                        matches.append(entry.path)
                except ExportCancelled:
                    raise
                except (OSError, ValueError) as error:
                    raise ValueError("Retained-source search could not inspect every candidate; restore the source filename or re-upload.") from error
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError("Multiple retained EPUB files match this source provenance; refusing to guess. Resolve the duplicate retained files first.")
    raise ValueError(_retained_epub_missing_message(
        source_txt, uploads_dir, saved_chain_state,
        source_file_missing=source_file_missing))


# Saved metadata and run manifests nest about six containers deep. A deeper
# document is refused at read time, so the saved-metadata rewrite never
# re-serializes one near the recursion limit. Without this bound the only
# limit is the decoder's, which runs about two stack frames deeper than that
# write (#2459).
_MAX_JSON_DOCUMENT_DEPTH = 100


def _is_nested_deeper_than(value, limit):
    """Whether a decoded JSON value nests more than `limit` containers.

    The top-level object is depth 1. The walk keeps its own stack, so the
    check cannot itself reach the recursion limit.
    """
    pending = [(value, 1)]
    while pending:
        item, depth = pending.pop()
        children = item.values() if isinstance(item, dict) else item
        if depth > limit:
            return True
        pending.extend((child, depth + 1) for child in children
                       if isinstance(child, (dict, list)))
    return False


def _read_bounded_json_document(path, cancel_check):
    """-> (document, error). ``error`` is None for an absent candidate.

    Read failures are reported by the caller (Rule 8) instead of being shaped
    like "this book recorded no normalizations". A parse failure here covers
    every way ``json.loads`` can reject the bytes: invalid UTF-8, invalid JSON,
    recursion beyond the decoder's limit, and a plain ``ValueError`` such as
    CPython's integer-string conversion limit for an oversized number. An
    object that nests deeper than ``_MAX_JSON_DOCUMENT_DEPTH`` is refused too.
    """
    from project_scope_files import capture_scope_file

    target = Path(path)
    try:
        _facts, raw = capture_scope_file(
            target.parent, target.name, limit=16 * 1024**2,
            include_bytes=True, cancel_check=cancel_check)
    except (OSError, ValueError) as error:
        return None, f"cannot be read ({error.__class__.__name__})"
    if raw is None:
        return None, None
    try:
        doc = json.loads(raw)
    except (ValueError, RecursionError) as error:
        # UnicodeDecodeError and json.JSONDecodeError are ValueErrors, and the
        # integer-string conversion limit raises a plain ValueError, so every
        # decoder rejection is reported as unreadable rather than escaping.
        return None, f"is not valid JSON ({error.__class__.__name__})"
    if not isinstance(doc, dict):
        return None, "is not a JSON object"
    if _is_nested_deeper_than(doc, _MAX_JSON_DOCUMENT_DEPTH):
        return None, f"nests deeper than {_MAX_JSON_DOCUMENT_DEPTH} levels"
    return doc, None


def _get_bounded_file_sha256(path, cancel_check):
    """Digest a file through the same bounded no-follow capture as its metadata."""
    from project_scope_files import capture_scope_file

    target = Path(path)
    _facts, raw = capture_scope_file(
        target.parent, target.name, limit=16 * 1024**2,
        include_bytes=True, cancel_check=cancel_check)
    if raw is None:
        raise OSError("file is missing")
    return hashlib.sha256(raw).hexdigest()


def _get_three_pass_binding_error(doc, source_txt, strip_front_matter=None):
    """Why a complete three-pass manifest does not describe this book, or None.

    The book may have been generated with or without front-matter stripping;
    either prepared text is this source. A caller that already knows the book's
    recorded policy passes it first. Preparation stops at the first policy that
    matches, so a book without removable front matter (both policies produce
    the same text) is prepared once per export/save call instead of twice.
    """
    if doc.get("status") != "complete":
        return "generation is not complete"
    completion = doc.get("completion")
    if not isinstance(completion, dict):
        return "completion record is missing"
    script_sha256 = completion.get("script_sha256")
    if not isinstance(script_sha256, str) or _HEX64_RE.fullmatch(script_sha256) is None:
        return "completion record is not bound to a script"
    fingerprint = doc.get("fingerprint")
    if not isinstance(fingerprint, dict):
        return "source fingerprint is missing"
    expected = fingerprint.get("source_sha256")
    if not isinstance(expected, str) or _HEX64_RE.fullmatch(expected) is None:
        return "source fingerprint is invalid"
    if not isinstance(source_txt, str) or not source_txt:
        return "the current source is unavailable"
    policies = (True, False)
    if type(strip_front_matter) is bool:
        policies = (strip_front_matter, not strip_front_matter)
    try:
        from three_pass_generate import get_prepared_source
        for policy in policies:
            book, _report = get_prepared_source(
                source_txt, strip_front_matter=policy,
                report=lambda message: None)
            if hashlib.sha256(book.encode("utf-8")).hexdigest() == expected:
                return None
    except (OSError, ValueError) as error:
        return f"the current source cannot be read ({error.__class__.__name__})"
    return "the manifest belongs to a different source"


def _get_generation_quality_binding_error(doc, source_txt):
    """Why a complete single-pass quality manifest does not describe this book, or None."""
    if doc.get("status") != "complete":
        return "generation is not complete"
    artifact = doc.get("completion_artifact")
    if (not isinstance(artifact, dict) or type(artifact.get("version")) is not int
            or artifact["version"] != 1):
        return "completion artifact is missing or invalid"
    output_sha256 = artifact.get("output_sha256")
    if not isinstance(output_sha256, str) or _HEX64_RE.fullmatch(output_sha256) is None:
        return "completion artifact is not bound to an output"
    expected = artifact.get("input_sha256")
    if not isinstance(expected, str) or _HEX64_RE.fullmatch(expected) is None:
        return "completion artifact is not bound to a source"
    if not isinstance(source_txt, str) or not source_txt:
        return "the current source is unavailable"
    try:
        from script_selection_binding import _source_digest
        actual = _source_digest(source_txt)
    except (OSError, ValueError) as error:
        return f"the current source cannot be read ({error.__class__.__name__})"
    if actual != expected:
        return "the manifest belongs to a different source"
    return None


def _get_saved_meta_binding_error(doc, source_txt, cancel_check):
    """Why saved-script ``.meta.json`` records do not belong to this saved script."""
    expected = doc.get("source_normalizations_script_sha256")
    if not isinstance(expected, str) or _HEX64_RE.fullmatch(expected) is None:
        return "records are not bound to the saved script"
    try:
        actual = _get_bounded_file_sha256(source_txt, cancel_check)
    except (OSError, ValueError) as error:
        return f"the saved script cannot be read ({error.__class__.__name__})"
    if actual != expected:
        return "the records belong to a different saved script"
    return None


def get_recorded_source_normalizations(script_path, source_txt=None, cancel_check=None,
                                      strip_front_matter=None):
    """Read recorded preprocessing normalizations from completed generation metadata.

    Checks the active three-pass manifest, the single-pass generation-quality
    manifest, and (for a loaded saved script) its ``.meta.json`` companion,
    using bounded no-follow reads. Records are accepted only when the metadata
    is complete AND bound to the current book: the three-pass source
    fingerprint, the single-pass completion artifact's input digest, or the
    saved script's recorded byte digest. ``strip_front_matter`` is the book's
    own recorded preparation policy when the caller already knows it; the
    three-pass check tries it first to avoid preparing the whole source under
    the other policy. Anything absent, incomplete, unreadable or bound to
    another source returns ``[]`` so callers fail closed on any unrecorded
    text difference; a present but rejected candidate is logged rather than
    silently treated as "no records" (Rule 8).
    """
    from generate_script import get_generation_quality_path
    from script_recovery_facts import three_pass_manifest_path

    saved_script = _is_saved_script_source(source_txt)
    candidates = []
    if not saved_script and isinstance(script_path, str) and script_path:
        candidates.append((three_pass_manifest_path(script_path), "three_pass"))
        candidates.append((get_generation_quality_path(script_path), "quality"))
    if saved_script:
        candidates.append((os.path.splitext(source_txt)[0] + ".meta.json", "saved"))
    for path, kind in candidates:
        doc, error = _read_bounded_json_document(path, cancel_check)
        if error is not None:
            logger.warning("Recorded source normalizations unavailable from %s: %s", get_safe_file_name(path), error)
            continue
        if doc is None:
            continue
        changes = doc.get("source_normalizations")
        if not isinstance(changes, list):
            continue
        if not changes:
            return []
        if kind == "three_pass":
            error = _get_three_pass_binding_error(doc, source_txt, strip_front_matter)
        elif kind == "quality":
            error = _get_generation_quality_binding_error(doc, source_txt)
        else:
            error = _get_saved_meta_binding_error(doc, source_txt, cancel_check)
        if error is not None:
            logger.warning("Ignoring recorded source normalizations from %s: %s", get_safe_file_name(path), error)
            continue
        return changes
    return []


def get_running_generation_source_normalizations(source_txt, expected_source_sha256=None):
    """Recorded normalizations for a generation that is still running.

    A mid-run snapshot has a checkpoint but no completed manifest, so it
    cannot read stored evidence. Recompute it through the same preprocessing
    authority generation used. ``expected_source_sha256`` fences the read to
    the selection the snapshot route captured, so bytes that change between
    that capture and this read are refused instead of recorded under stale
    coordinates.
    """
    from three_pass_generate import get_prepared_source_with_preprocessing
    _book, _report, preprocessing = get_prepared_source_with_preprocessing(
        source_txt, report=lambda message: None,
        expected_source_sha256=expected_source_sha256)
    return preprocessing["source_normalizations"]


def get_saved_script_normalization_metadata(recorded_normalizations, script_bytes):
    """The ``.meta.json`` fields carrying recorded source normalizations.

    One producer for every saved-script writer (Rule 15): the digest binds the
    records to the exact script bytes stored beside them, so a copied or
    replaced ``.meta.json`` cannot authorize normalizations for another script.
    """
    if not recorded_normalizations:
        return {}
    return {
        "source_normalizations": list(recorded_normalizations),
        "source_normalizations_script_sha256": hashlib.sha256(script_bytes).hexdigest(),
    }


def get_refreshed_saved_script_metadata(script_path, script_bytes, *, cancel_check=None):
    """-> rewritten ``.meta.json`` bytes for a saved script about to be replaced.

    Every path that rewrites ``scripts/<name>.json`` keeps its companion
    ``.meta.json``. Without refreshing it, ``source_normalizations_script_sha256``
    would name the previous bytes and the recorded normalizations would be
    dropped. Reads the records from the current companion (validated against
    the script bytes still on disk) and rebinds them to ``script_bytes`` through
    the one producer above (Rule 15). A companion with neither normalization
    field nor authorized records is left byte-identical. Returns None when the
    book has no ``.meta.json``; a companion that is unreadable, is not a JSON
    object, nests deeper than ``_MAX_JSON_DOCUMENT_DEPTH``, or cannot be parsed
    — invalid UTF-8, invalid JSON, recursion beyond the decoder limit, or a
    plain ``ValueError`` such as an oversized integer — is left unchanged and
    reported in the log, so the rewrite still proceeds and the stale companion
    keeps failing closed at read time. A parseable companion
    is re-serialized the way Save writes it (ASCII-escaped), so a value such as
    a hand-edited lone-surrogate escape round-trips instead of failing the write.
    """
    meta_path = os.path.splitext(script_path)[0] + ".meta.json"
    doc, error = _read_bounded_json_document(meta_path, cancel_check)
    if doc is None:
        if error is not None:
            logger.warning("Saved script metadata cannot be refreshed: %s: %s",
                           get_safe_file_name(meta_path), error)
        return None
    recorded = get_recorded_source_normalizations(
        None, script_path, cancel_check=cancel_check)
    if (not recorded and "source_normalizations" not in doc
            and "source_normalizations_script_sha256" not in doc):
        # Nothing to carry or retire: leave the companion byte-identical.
        return None
    doc = dict(doc)
    doc.pop("source_normalizations", None)
    doc.pop("source_normalizations_script_sha256", None)
    doc.update(get_saved_script_normalization_metadata(recorded, script_bytes))
    return json.dumps(doc, indent=2).encode("utf-8")


def _locate_retained_epub(manager, cancel_check, source_txt=None, *, uploads_dir):
    """Return (retained_bytes, source_txt_path) verifying provenance hashes.

    ``source_txt`` may be the snapshot-captured original for the build;
    otherwise it is read from state.json. Either way the retained bytes
    are hash-verified against the publication capture (origin sha) and
    the build uses those in-memory bytes — the retained file is never
    re-read after this point. That is the immutable-provenance guard:
    later mutation of the retained file cannot change the built EPUB,
    and the snapshot separately guards the original TXT identity.

    ``uploads_dir`` is required and lets a loaded saved script reach the
    retained EPUB, which lives in the upload folder rather than beside the
    script (#2349). A verified saved-book binding is preferred first; the upload
    search is the bounded fallback when that chain is missing or no longer
    current.
    """
    from publication_source import get_publication_source_capture
    if source_txt is None:
        state_doc, state_error = _read_bounded_json_document(
            os.path.join(manager.root_dir, "state.json"), cancel_check)
        if state_error is not None:
            raise ValueError(f"Book state {state_error}; cannot locate retained EPUB.")
        state = state_doc or {}
        source_txt = state.get("input_file_path")
    if not isinstance(source_txt, str) or not source_txt:
        raise ValueError("No source book is selected. Select a book that came from an EPUB upload.")
    captured = get_publication_source_capture(source_txt)
    if captured is None or captured.get("binding_status") != "current":
        # Wording comes from the upload route's own check, not from a
        # retained-locating walk: a missing terminal source still lets an
        # identical re-upload reattach the saved book (#2355 gate 2).
        reattachment_state, source_file_missing = _saved_book_reattachment_state(
            manager.root_dir, source_txt, cancel_check)
        raise ValueError(_stale_source_provenance_message(
            source_txt, uploads_dir,
            companion_present=captured is not None,
            saved_chain_state=reattachment_state,
            source_file_missing=source_file_missing))
    origins = captured["document"].get("candidates", [])
    if not origins:
        raise ValueError("This book did not come from an EPUB upload; EPUB read-aloud needs the retained source EPUB.")
    wants = {row["origin"]["sha256"] for row in origins}
    # One shared lookup for the build and both Editor sites (#2355): a saved
    # script's binding may name the canonical retained EPUB first, but the
    # origin hashes remain the final authority and a missing or mismatching
    # candidate still falls back to the hash-gated upload scan. The returned
    # bytes are the immutable provenance used for the build.
    _, retained_bytes = get_verified_retained_epub(
        source_txt, wants, cancel_check, data_dir=manager.root_dir,
        uploads_dir=uploads_dir, read_bytes=True)
    # Script text staleness: extracted TXT must still hash to the binding.
    from project_scope_files import capture_scope_file, MAX_SCRIPT_BYTES
    source_path = Path(source_txt)
    source_facts, _ = capture_scope_file(
        source_path.parent.resolve(), source_path.name,
        limit=MAX_SCRIPT_BYTES, cancel_check=cancel_check)
    if not source_facts['exists'] or source_facts['sha256'] != captured["document"]["binding"]["sha256"]:
        raise ValueError("Source text changed since upload; mappings would be stale.")
    return retained_bytes, source_txt


def build_epub_export(manager, cancel_check, progress_callback=None, *, chunks=None,
                      audio_path=None, timing=None):
    """Build the source-preserving EPUB 3 read-aloud. Returns (ok, msg).

    ``timing`` (optional, #1844) pins the admission-time decision:
    {"timing_mode": "qwen"|"chunk", "device", "language" (aligner name
    or None to derive from the EPUB), "provider_digest",
    "capability": full capability dict for qwen mode}. A qwen build
    aligns the assembled PCM through the owned worker before packaging;
    any alignment failure fails the whole build without publication.
    WindowsOwnerCleanupError must reach the task runner with its owner intact.
    """
    from export_staging import create_export_staging
    audio_path = audio_path or os.path.join(manager.root_dir, "cloned_audiobook.mp3")
    output_path = get_epub_output_path(manager.root_dir)
    receipt_output_path = get_epub_receipt_output_path(manager.root_dir)
    staging = create_export_staging(manager.root_dir, "epub-readaloud")
    pending = str(staging.path / "readaloud.epub")
    pending_receipt = str(staging.path / "readaloud.receipt.json")
    retain = [False]
    try:
        try:
            source_snapshot = ExportSourceSnapshot(manager, chunks, cancel_check)
            # App seam: required receipt from captured snapshot facts; located
            # retained bytes are hash-verified in-memory provenance (see
            # _locate_retained_epub). Receipt joins the same transaction below.
            app_receipt = _require_app_source_receipt(source_snapshot)
            captured_source = _captured_source_path(source_snapshot)
        except WindowsOwnerCleanupError:
            raise
        except (OSError, ValueError) as error:
            # Capture can fail before the retained-source lookup reaches its
            # recovery guidance. Check the state only to explain that refusal.
            from project_scope_exports import read_book_state_bounded
            try:
                state = read_book_state_bounded(manager.root_dir)
            except (OSError, ValueError, RecursionError):
                state = {}
            selected_source = state.get('input_file_path')
            if not isinstance(selected_source, str) or not selected_source:
                raise ValueError(f"{error} {_READALOUD_STATE_RESTORE_ADVICE}") from error
            raise
        from core import UPLOADS_DIR
        retained_bytes, located_source = _locate_retained_epub(
            manager, cancel_check, source_txt=captured_source,
            uploads_dir=UPLOADS_DIR)
        if located_source != captured_source:
            raise ValueError("Retained EPUB source disagrees with the captured snapshot; refusing to export.")
        retained_sha256 = hashlib.sha256(retained_bytes).hexdigest()
        language = None
        timing_runtime = None
        if timing is not None and timing.get("timing_mode") == "qwen":
            from io import BytesIO
            from epub_readaloud import get_epub_language_from_path
            from qwen_align import get_aligner_language_name
            capability = timing.get("capability") or {}
            language = timing.get("language")
            if not language:
                tag = get_epub_language_from_path(BytesIO(retained_bytes))
                if tag in ("", "und"):
                    raise ValueError("Qwen alignment needs a language: the EPUB has no dc:language. Choose one in the EPUB settings and rebuild.")
                language = get_aligner_language_name(tag, capability.get("languages"))
            else:
                language = get_aligner_language_name(language, capability.get("languages"))
            timing_runtime = (timing.get("runtime") or capability.get("runtime_identity")
                              or capability.get("runtime"))
            if not isinstance(timing_runtime, dict) or not isinstance(timing_runtime.get("python"), str):
                raise ValueError("Qwen runtime identity is unavailable; admit a new build with the current runtime.")

        with PCMSourceStore(manager.root_dir, lambda: ensure_audio_export_active(cancel_check)) as sources:
            data, fresh = _assemble_with_store(
                manager, source_snapshot, cancel_check, staging.path, sources)
            timeline = data["timeline"]
            bounds = data["bounds"]
            layout = data["layout"]
            from epub_readaloud import build_epub_readaloud, get_entries_to_align
            script_entries = []
            for position, ((chunk, _seg, _start), (start_frame, end_frame)) in enumerate(zip(timeline, bounds)):
                prepared = get_speech_preparation(chunk.get("text", ""), chunk.get("instruct"))["text"]
                script_entries.append({"index": position, "text": chunk.get("text", ""), "prepared_text": prepared,
                                       "start_frame": start_frame, "end_frame": end_frame,
                                       "sample_rate": int(layout[1])})
            _fresh_digest, fresh_bytes = _stream_bounded_regular_file(
                fresh["path"],
                max_bytes=MAX_EPUB_AUDIO_BYTES,
                file_description="Fresh MP3",
                allow_missing=False,
                allow_empty=False,
                collect_bytes=True,
                compute_sha256=True,
                expected_size=fresh.get("bytes"),
                expected_sha256=fresh.get("sha256"),
                cancel_check=cancel_check,
                chunk_size=1024**2,
                error_cls=ValueError,
            )
            source_normalizations = get_recorded_source_normalizations(
                getattr(manager, "script_path", None), captured_source,
                cancel_check=cancel_check)
            build_inputs = {"retained_epub_bytes": retained_bytes, "audio_bytes": fresh_bytes,
                            "audio_filename": "audiobook.mp3", "cancel_check": cancel_check,
                            "source_normalizations": source_normalizations}
            aligned_rows = None
            timing_summary = {"mode": "chunk", "label": "chunk-estimated"}
            if timing is not None and timing.get("timing_mode") == "qwen":
                # AC8: the validated qwen-asr version (pinned runtime
                # contract, re-checked against the worker report in
                # collect_aligned_rows) must be human-readable in the
                # report/log/receipt — a digest alone is not enough.
                # Unknown/missing versions refuse before alignment.
                _version = timing.get("qwen_asr_version")
                if not isinstance(_version, str) or not _version or _version == "unknown":
                    raise ValueError(
                        "Qwen alignment version is unverified; refusing to publish.")
                from qwen_runtime import MODEL_NAME as _QWEN_MODEL_NAME
                capability = dict(timing.get("capability") or {})
                capability["device"] = timing.get("device") or "cpu"
                capability["dtype"] = timing.get("dtype") or capability.get("dtype")
                script_entries = get_entries_to_align(script_entries=script_entries, **build_inputs)
                try:
                    aligned_rows, alignment = collect_aligned_rows(
                        data, language, capability, cancel_check, staging.path,
                        task_lease_fd=timing.get("task_lease_fd"),
                        worker_env=timing.get("worker_env"),
                        prepared_texts=[entry["prepared_text"] for entry in script_entries],
                        before_worker=lambda: _require_qwen_provider_current(
                            timing_runtime, capability, timing, cancel_check))
                except ValueError as error:
                    if cancel_check() and "cancelled" in str(error).lower():
                        raise ExportCancelled("Export cancelled") from error
                    raise
                timing_summary = {"mode": "qwen",
                                  "device": timing.get("device"),
                                  "dtype": timing.get("dtype"),
                                  "language": language,
                                  "model": _QWEN_MODEL_NAME,
                                  "qwen_asr_version": _version,
                                  "provider_digest": timing.get("provider_digest"),
                                  **alignment}
                if progress_callback is not None:
                    progress_callback(
                        "Qwen alignment verified (mode=qwen, device=%s, dtype=%s, "
                        "language=%s, %s, qwen-asr %s): %d rows including wordless rows, %d windows."
                        % (timing.get("device"), timing.get("dtype"), language,
                           _QWEN_MODEL_NAME, _version,
                           alignment["rows"], alignment["windows"]))
            if timing_summary.get("mode") == "chunk" and progress_callback is not None:
                progress_callback("Chunk timing selected (chunk-estimated, CPU).")
            try:
                epub_bytes, report = build_epub_readaloud(
                    script_entries=script_entries, aligned_rows=aligned_rows, **build_inputs)
            except ParseError as error:
                raise ValueError("The EPUB contains malformed XML.") from error
            except ValueError as error:
                if cancel_check() and "cancelled" in str(error).lower():
                    raise ExportCancelled("Export cancelled") from error
                raise
            if progress_callback is not None:
                for warning in report.get('encoding_warnings', ()):
                    if warning['reason'] == 'ambiguous_navigation_encoding':
                        progress_callback(f"Two encodings are possible for {warning['resource']}. "
                                          "Check the chapter titles.")
                        continue
                    if warning['reason'] == 'mixed_navigation_title':
                        progress_callback(f"Replaced a mixed-encoding title in {warning['resource']}.")
                        continue
                    progress_callback(
                        f"Mixed encoding in {warning['resource']} at label {warning['label_position']}. "
                        "The exported table of contents uses a replacement title.")
            Path(pending).write_bytes(epub_bytes)
            publish_report = get_export_report_for_staged(pending, {"epub_bytes": len(epub_bytes)})
            publish_report["epub"] = report
            publish_report["timing"] = timing_summary
            # Minimal receipt for R2: binds book/rows/source/retained/audio/epub.
            epub_sha256 = hashlib.sha256(epub_bytes).hexdigest()
            if fresh["sha256"] != hashlib.sha256(fresh_bytes).hexdigest():
                raise ValueError("Fresh MP3 changed during EPUB build; refusing to publish.")
            if timing_summary.get("mode") == "qwen":
                _require_qwen_provider_current(timing_runtime, capability, timing, cancel_check)
                require_timing_preference_unchanged(
                    timing.get("preference"), manager.root_dir)
            receipt_doc = {**app_receipt,
                           "retained_epub_sha256": retained_sha256,
                           "audio_sha256": fresh["sha256"],
                           "epub_sha256": epub_sha256}
            if timing_summary.get("mode") == "qwen":
                receipt_doc.update({
                    "timing_mode": "qwen",
                    "timing_device": str(timing_summary.get("device") or ""),
                    "timing_dtype": str(timing_summary.get("dtype") or ""),
                    "timing_language": str(timing_summary.get("language") or ""),
                    "timing_model": str(timing_summary.get("model") or ""),
                    "timing_qwen_asr_version": str(timing_summary.get("qwen_asr_version") or ""),
                    "timing_provider": timing_summary.get("provider_digest")})
            receipt_bytes = json.dumps(
                receipt_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            get_validated_epub_receipt(receipt_bytes)
            Path(pending_receipt).write_bytes(receipt_bytes)
            receipt_report = get_export_report_for_staged(pending_receipt, {"receipt_bytes": len(receipt_bytes)})
        ensure_audio_export_active(cancel_check)
        source_snapshot.verify_sources()
        ensure_export_stage_current(fresh["path"], fresh["quality_report"], cancel_check)
        ensure_export_stage_current(pending, publish_report, cancel_check)
        ensure_export_stage_current(pending_receipt, receipt_report, cancel_check)
        _publish_pair_transaction(
            source_snapshot,
            [(fresh["path"], audio_path, fresh["quality_report"]),
             (pending, output_path, publish_report),
             (pending_receipt, receipt_output_path, receipt_report)],
            cancel_check, staging.path, retain)
        return True, f"readaloud.epub ({report['spine_documents']} spine documents, {report['bytes']} bytes)"
    except ExportCancelled:
        return False, "Export cancelled"
    except AudioGenerationCancelled as error:
        if cancel_check():
            return False, "Export cancelled"
        return False, f"EPUB read-aloud failed: {error}"
    except ExportRecoveryPending as error:
        return False, str(error)
    except ExportCommitUncertain:
        raise
    except WindowsOwnerCleanupError:
        raise
    except Exception as error:
        # Surface fail-closed reasons verbatim; never substitute text-only EPUB.
        return False, f"EPUB read-aloud failed: {error}"
    finally:
        if not retain[0]:
            for staged in (pending, pending_receipt):
                try:
                    os.unlink(staged)
                except OSError:
                    pass
        try:
            staging.finish(remove=not retain[0])
        except OSError:
            pass
