# coding=utf-8
"""Qwen3-ForcedAligner worker (#1844) — runs ONLY in the qwen-env interpreter.

Protocol: argv[1] = job JSON, argv[2] = result JSON. Heavy imports are
lazy and local-only: the model is loaded with local_files_only=True from
a provisioned local directory, and the parent enforces HF_HUB_OFFLINE=1,
so this worker never downloads weights or touches credentials. The model
is loaded exactly once; all rows and all sequential slices share it.

The alignment call follows the official Qwen3-ASR API
(QwenLM/Qwen3-ASR, pinned commit 7c6daf77a2421100f5fb066495372c00129d39ff;
Hugging Face Qwen/Qwen3-ForcedAligner-0.6B):
``Qwen3ForcedAligner.from_pretrained(model_dir, dtype=..., device_map=...)``
then ``model.align(audio=path, text=text, language=name)`` returning one
ForcedAlignResult whose items carry .text/.start_time/.end_time seconds.

Long-row repair applied here (parent diagnostics v4/v6 recipe), all on
the private model instance in this process only:

* Encoder attention mask (upstream issue 213 / PR 103): the bundled
  non-FA2 audio encoder computes cu_seqlens but omits its block-diagonal
  attention mask. Each encoder layer is wrapped so a missing mask is
  filled via the encoder tower's own ``_prepare_attention_mask``.
  FlashAttention-2 keeps its native semantics; any unexpected backend,
  missing helper, missing layers, or an already-wrapped layer fails
  closed. No site-packages patch, no global monkeypatch, no stale
  geometry cache.
* Sequential measured-cursor windows: per row, slices start at the
  measured previous token end (frame-rounded, no overlapping prior
  speech), grow in 3-second steps up to the 180-second cap while the
  last token ends within 3 seconds of the slice end (until the row end
  or hard call cap is reached), and advance only
  by actual PCM frames (a final sub-500ms remainder grows if at least
  one frame advances). Every loop is bounded (calls per window, total
  windows, slice duration) and strict forward progress is required.
* Score decoder: official token texts are kept, but times come from
  the borrowed maximum-score monotonic decoder
  (``qwen_score_decoder``; hangry-labs/Qwen3-ASR-STT @97ad227, Apache
  2.0) over real model timestamp scores captured via a thinker
  forward hook. No clamping, stretching or invented times; if scores
  cannot be captured the worker fails instead of silently returning
  official argmax times.

Validation of the returned tokens lives in the parent (qwen_align);
this worker additionally refuses its own non-positive / non-monotonic /
out-of-bounds slices before reporting them.
"""
import errno
import json
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import wave
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from direct_path_admission import get_canonical_plain_path, is_plain_path
from qwen_runtime import MAX_RESULT_BYTES
from windows_file_identity import ensure_windows_file_identity

ensure_windows_file_identity()

MAX_JOB_BYTES = 64 * 1024 * 1024
MAX_JOB_JSON_DEPTH = 64
MAX_WAV_BYTES = 2 * 1024 * 1024 * 1024
MAX_SLICE_SUBDIR_DEPTH = 32
MAX_TEXT_CHARS = 20000
MAX_ROWS = 10000
MAX_WINDOWS_PER_ROW = 10000
MAX_ALIGN_SECONDS = 180.0
WINDOW_TAIL_SECONDS = 3.0
WINDOW_GROWTH_SECONDS = 3.0
MAX_CALLS_PER_WINDOW = 64
SUPPORTED_ALIGNER_LANGUAGES = (
    "Chinese", "English", "Cantonese", "French", "German", "Italian",
    "Japanese", "Korean", "Portuguese", "Russian", "Spanish",
)
# Flat single character-class scanner (no alternation, quantifiers, or backtracking).
_JSON_STRUCTURAL_RE = re.compile(r'["\\{}\[\]]')
_DIR_FSYNC_IGNORED_ERRNOS = frozenset(
    code for code in (
        errno.EINVAL,
        errno.EBADF,
        errno.EROFS,
        errno.EPERM,
        getattr(errno, "ENOTSUP", None),
        getattr(errno, "EOPNOTSUPP", None),
    )
    if code is not None
)


class _OversizedFileError(ValueError):
    """Regular file exceeds its configured byte limit."""


class _ResultWriteError(ValueError):
    """Result destination path cannot be safely written."""


def _has_surrogate(text):
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def _sanitize_error_text(message):
    text = str(message)
    if _has_surrogate(text):
        return text.encode("utf-8", errors="replace").decode("utf-8")
    return text


def _encode_json_bytes(value, *, label="alignment result"):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if _has_surrogate(text):
        raise ValueError("%s contains unpaired Unicode surrogates" % label)
    return text.encode("utf-8")


def _to_finite_float(value):
    if type(value) not in (int, float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _check_json_nesting_depth(text, max_depth=MAX_JOB_JSON_DEPTH):
    """Verify JSON container nesting depth in O(N) time and O(1) memory."""
    depth = 0
    in_string = False
    escaped_pos = -1
    for match in _JSON_STRUCTURAL_RE.finditer(text):
        pos = match.start()
        ch = match.group(0)
        if in_string:
            if ch == "\\":
                escaped_pos = -1 if pos == escaped_pos else pos + 1
            elif ch == '"':
                if pos == escaped_pos:
                    escaped_pos = -1
                else:
                    in_string = False
        elif ch == '"':
            in_string = True
            escaped_pos = -1
        elif ch in ("{", "["):
            depth += 1
            if depth > max_depth:
                raise ValueError("job JSON exceeds maximum nesting depth")
        elif ch in ("}", "]"):
            depth -= 1
            if depth < 0:
                raise ValueError("job JSON has unbalanced container delimiters")
    if in_string or depth != 0:
        raise ValueError("job JSON has unterminated string or container")


def _reject_non_finite_json_constant(_token):
    raise ValueError("job JSON contains a non-finite number")


def _parse_finite_json_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("job JSON contains a non-finite number")
    return value


def _reject_duplicate_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("job JSON contains duplicate keys")
        result[key] = value
    return result


def _is_reparse_point(info):
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(reparse and (getattr(info, "st_file_attributes", 0) & reparse))


def _is_same_file_identity(first, second):
    """Compare stat identities without rejecting equal Windows zero-inode files."""
    if first.st_ino == 0 and second.st_ino == 0:
        return first.st_dev == second.st_dev
    return (first.st_dev, first.st_ino) == (second.st_dev, second.st_ino)


def _validate_path_string(path, *, label="path"):
    try:
        raw_path = os.fspath(path)
    except TypeError as error:
        raise ValueError("%s is invalid" % label) from error
    if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path \
            or _has_surrogate(raw_path):
        raise ValueError("%s is invalid" % label)
    return raw_path


_NON_REGULAR_OPEN_ERRNOS = frozenset(
    code for code in (
        errno.ELOOP, errno.EISDIR,
        getattr(errno, "EMLINK", None),
        getattr(errno, "ENXIO", None),
    )
    if code is not None
)


def _check_regular_lstat(info, label):
    if stat.S_ISLNK(info.st_mode) or _is_reparse_point(info):
        raise ValueError("%s cannot be a symbolic link" % label)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("%s must be a regular file" % label)


def _check_dir_lstat(info, label):
    if stat.S_ISLNK(info.st_mode) or _is_reparse_point(info) \
            or not stat.S_ISDIR(info.st_mode):
        raise ValueError("%s must be a real directory" % label)


def _open_nofollow_fd(raw_path, flags, *, label, mode=0o600):
    try:
        return os.open(raw_path, flags, mode)
    except OSError as error:
        if error.errno in _NON_REGULAR_OPEN_ERRNOS:
            raise ValueError("%s must be a regular file" % label) from error
        raise ValueError("%s is unavailable" % label) from error


def _open_regular_file(path, *, max_bytes=None, label="file"):
    """Open a regular file without following symlinks or blocking on FIFOs."""
    raw_path = _validate_path_string(path, label=label)
    if not is_plain_path(raw_path):
        raise ValueError("%s must not traverse symbolic links" % label)
    try:
        before = os.lstat(raw_path)
    except OSError as error:
        raise ValueError("%s is unavailable" % label) from error
    _check_regular_lstat(before, label)
    if max_bytes is not None and before.st_size > max_bytes:
        raise _OversizedFileError("%s exceeds its size limit" % label)
    flags = (os.O_RDONLY | getattr(os, "O_BINARY", 0)
             | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    descriptor = _open_nofollow_fd(raw_path, flags, label=label)
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError("%s must be a regular file" % label)
        if not _is_same_file_identity(before, opened):
            raise ValueError("%s changed during open" % label)
        if max_bytes is not None and opened.st_size > max_bytes:
            raise _OversizedFileError("%s exceeds its size limit" % label)
        stream = os.fdopen(descriptor, "rb")
        descriptor = None
        return stream, int(opened.st_size)
    except BaseException:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        raise


def _open_slice_output_file(path):
    """Open a slice output WAV without following symlinks or blocking on FIFOs."""
    label = "alignment slice output"
    raw_path = _validate_path_string(path, label=label)
    if not is_plain_path(raw_path):
        raise ValueError("%s must not traverse symbolic links" % label)
    try:
        existing = os.lstat(raw_path)
    except FileNotFoundError:
        existing = None
    except OSError as error:
        raise ValueError("%s is unavailable" % label) from error
    if existing is not None:
        _check_regular_lstat(existing, label)
        if existing.st_nlink > 1:
            raise ValueError("%s cannot be a hard link" % label)
    flags = (os.O_WRONLY | os.O_CREAT | getattr(os, "O_BINARY", 0)
             | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    descriptor = _open_nofollow_fd(raw_path, flags, label=label)
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError("%s must be a regular file" % label)
        if opened.st_nlink > 1:
            raise ValueError("%s cannot be a hard link" % label)
        if existing is not None and not _is_same_file_identity(existing, opened):
            raise ValueError("%s changed during open" % label)
        os.ftruncate(descriptor, 0)
        stream = os.fdopen(descriptor, "wb")
        descriptor = None
        return stream
    except BaseException:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        raise


def _is_valid_directory(path):
    try:
        raw_path = _validate_path_string(path, label="directory")
        if not is_plain_path(raw_path):
            return False
        _check_dir_lstat(os.lstat(raw_path), "directory")
        return True
    except (OSError, ValueError):
        return False


def _check_result_destination_lstat(target_path, *, dir_fd=None, name=None):
    try:
        if dir_fd is not None and name is not None and os.lstat in os.supports_dir_fd:
            info = os.lstat(name, dir_fd=dir_fd)
        else:
            info = os.lstat(target_path)
    except FileNotFoundError:
        return
    except OSError as error:
        raise _ResultWriteError("result path is unavailable") from error
    try:
        _check_regular_lstat(info, "result path")
    except ValueError as error:
        raise _ResultWriteError(str(error)) from error


def _validate_result_path(path):
    try:
        raw_path = _validate_path_string(path, label="result path")
    except ValueError as error:
        raise _ResultWriteError(str(error)) from error
    if raw_path.endswith(("/", os.sep)) or (os.altsep and raw_path.endswith(os.altsep)):
        raise _ResultWriteError("result path must be a regular file")
    raw_parts = raw_path.replace("\\", "/").split("/")
    raw = Path(raw_path)
    if ".." in raw.parts or ".." in raw_parts \
            or raw.name in ("", ".", "..") or raw_parts[-1] in ("", "."):
        raise _ResultWriteError("result path is invalid")
    if not is_plain_path(raw_path):
        raise _ResultWriteError("result path must not traverse symbolic links")
    abs_target = Path(os.path.abspath(raw_path))
    _check_result_destination_lstat(abs_target)
    try:
        canonical_parent = get_canonical_plain_path(abs_target.parent)
        parent_info = os.lstat(canonical_parent)
        _check_dir_lstat(parent_info, "result parent directory")
    except (OSError, ValueError) as error:
        raise _ResultWriteError("result parent directory is invalid") from error
    return canonical_parent, abs_target.name, parent_info


def _fsync_directory_fd(dir_fd):
    try:
        os.fsync(dir_fd)
    except OSError as error:
        if error.errno not in _DIR_FSYNC_IGNORED_ERRNOS:
            raise


def _atomic_write_result_bytes(path, payload):
    canonical_parent, target_name, parent_info = _validate_result_path(path)
    canonical_target = canonical_parent / target_name
    parent_fd = None
    if hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW"):
        try:
            parent_fd = os.open(
                canonical_parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError as error:
            raise _ResultWriteError("result parent directory is unavailable") from error
    tmp_path = None
    try:
        if parent_fd is not None:
            opened_parent = os.fstat(parent_fd)
            if not stat.S_ISDIR(opened_parent.st_mode) \
                    or not _is_same_file_identity(parent_info, opened_parent):
                raise _ResultWriteError("result parent directory changed during write")
        _check_result_destination_lstat(
            canonical_target, dir_fd=parent_fd, name=target_name)
        fd, tmp_path = tempfile.mkstemp(
            prefix=".qwen-result-", suffix=".tmp", dir=str(canonical_parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                fd = None
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        _check_result_destination_lstat(
            canonical_target, dir_fd=parent_fd, name=target_name)
        if parent_fd is not None:
            try:
                current_parent = os.lstat(canonical_parent)
            except OSError as error:
                raise _ResultWriteError("result parent directory is unavailable") from error
            try:
                _check_dir_lstat(current_parent, "result parent directory")
            except ValueError as error:
                raise _ResultWriteError(str(error)) from error
            if not _is_same_file_identity(current_parent, os.fstat(parent_fd)):
                raise _ResultWriteError("result parent directory changed during write")
        os.replace(tmp_path, str(canonical_target))
        tmp_path = None
        if parent_fd is not None:
            _fsync_directory_fd(parent_fd)
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        if parent_fd is not None:
            try:
                os.close(parent_fd)
            except OSError:
                pass


def _is_within_root(target, root):
    try:
        Path(os.path.normcase(str(target))).relative_to(
            Path(os.path.normcase(str(root))))
        return True
    except ValueError:
        return False


def _get_allowed_slice_roots(job_path):
    roots = []
    abs_job_parent = Path(os.path.abspath(job_path)).parent
    if is_plain_path(abs_job_parent):
        roots.append(get_canonical_plain_path(abs_job_parent))
    temp_root = Path(os.path.realpath(tempfile.gettempdir()))
    if temp_root not in roots:
        roots.append(temp_root)
    return roots


def _resolve_slice_dir(slice_dir, job_path, *, create=False):
    """Validate (and optionally create) slice_dir without following symlinks."""
    raw_path = _validate_path_string(slice_dir, label="slice_dir")
    if not raw_path.strip():
        raise ValueError("slice_dir is invalid")
    raw = Path(raw_path)
    if ".." in raw.parts:
        raise ValueError("slice_dir must not contain path traversal")
    if not is_plain_path(raw_path):
        raise ValueError("slice_dir must not traverse symbolic links")
    canonical = Path(os.path.realpath(os.path.abspath(raw_path)))
    matched_root = next(
        (root for root in _get_allowed_slice_roots(job_path)
         if _is_within_root(canonical, root)),
        None,
    )
    if matched_root is None:
        raise ValueError("slice_dir must stay within the job or temp directory")
    norm_rel = Path(os.path.normcase(str(canonical))).relative_to(
        Path(os.path.normcase(str(matched_root)))).parts
    rel_parts = canonical.parts[-len(norm_rel):] if norm_rel else ()
    if len(rel_parts) > MAX_SLICE_SUBDIR_DEPTH:
        raise ValueError("slice_dir nests too deeply")
    current = matched_root
    for part in rel_parts:
        current = current / part
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            if not create:
                break
            try:
                os.mkdir(current, 0o700)
            except FileExistsError:
                pass
            info = os.lstat(current)
        except OSError as error:
            raise ValueError("slice_dir is unavailable") from error
        _check_dir_lstat(info, "slice_dir")
    if create:
        final_info = os.lstat(current)
        _check_dir_lstat(final_info, "slice_dir")
        if hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW"):
            try:
                dir_fd = os.open(current, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            except OSError as error:
                if error.errno in (errno.ELOOP, errno.ENOTDIR, getattr(errno, "EMLINK", -1)):
                    raise ValueError("slice_dir must be a real directory") from error
                raise
            try:
                opened = os.fstat(dir_fd)
                if not stat.S_ISDIR(opened.st_mode) \
                        or not _is_same_file_identity(final_info, opened):
                    raise ValueError("slice_dir changed during validation")
            finally:
                os.close(dir_fd)
    return raw


def _read_job_document(job_path):
    stream, _size = _open_regular_file(
        job_path, max_bytes=MAX_JOB_BYTES, label="job file")
    with stream:
        raw_job = stream.read(MAX_JOB_BYTES + 1)
    if len(raw_job) > MAX_JOB_BYTES:
        raise _OversizedFileError("job file exceeds its size limit")
    text = raw_job.decode("utf-8")
    _check_json_nesting_depth(text, MAX_JOB_JSON_DEPTH)
    job = json.loads(
        text,
        object_pairs_hook=_reject_duplicate_json_keys,
        parse_constant=_reject_non_finite_json_constant,
        parse_float=_parse_finite_json_float,
    )
    if not isinstance(job, dict):
        raise ValueError("job is not an object")
    return job


def _write_result(path, doc):
    payload = _encode_json_bytes(doc, label="alignment result")
    fits = len(payload) <= MAX_RESULT_BYTES
    if not fits:
        payload = _encode_json_bytes(_worker_error(
            "alignment result exceeds its size limit; choose chunk timing."),
            label="alignment result")
        if len(payload) > MAX_RESULT_BYTES:
            raise ValueError("Result budget cannot hold an error response.")
    _atomic_write_result_bytes(path, payload)
    return fits


def _get_result_row_bytes(row_id, tokens, windows, has_previous_rows):
    """Exact extra bytes for a row in both JSON result dictionaries."""
    if not isinstance(row_id, str):
        raise ValueError("alignment row id must be a string")
    key = _encode_json_bytes(row_id, label="alignment row id")
    values = (tokens, windows)
    return sum(len(key) + 2 + len(_encode_json_bytes(value, label="alignment result"))
               + (2 if has_previous_rows else 0) for value in values)


def _worker_error(message):
    return {"ok": False, "error": _sanitize_error_text(message)}


def _apply_encoder_mask_adapter(model):
    """Install the pinned upstream block-diagonal mask on this instance.

    Returns the attention implementation name. Raises on any unexpected
    backend/layout or repeated installation.
    """
    try:
        tower = model.model.thinker.audio_tower
    except AttributeError as error:
        raise ValueError("encoder tower is unavailable") from error
    config = getattr(tower, "config", None)
    impl = getattr(config, "_attn_implementation", None)
    if impl == "flash_attention_2":
        # FA2 already consumes cu_seqlens boundaries; semantics intact.
        return impl
    if impl not in ("sdpa", "eager"):
        raise ValueError("unexpected encoder attention backend %r" % (impl,))
    prepare = getattr(tower, "_prepare_attention_mask", None)
    if not callable(prepare):
        raise ValueError("encoder attention mask helper is unavailable")
    layers = getattr(tower, "layers", None)
    if not layers:
        raise ValueError("encoder layers are unavailable")
    for layer in layers:
        original = layer.forward
        if getattr(original, "_aa2_mask_wrapped", False):
            raise ValueError("encoder mask adapter already installed")

        def forward(hidden, cu_seqlens, attention_mask=None,
                    _orig=original, _prepare=prepare, **kwargs):
            if attention_mask is None:
                attention_mask = _prepare(hidden, cu_seqlens)
            return _orig(hidden, cu_seqlens,
                         attention_mask=attention_mask, **kwargs)

        wrapped: Any = forward
        wrapped._aa2_mask_wrapped = True
        layer.forward = wrapped
    return impl


def _write_slice_wav(source_path, dest_path, start_frame, end_frame):
    """Copy one frame-accurate PCM slice to a temp WAV (streamed).

    Emits EXACTLY ``end_frame - start_frame`` frames of the source's
    original PCM bytes (channel/width/rate preserved via setparams).
    Remaining work is tracked in FRAMES and each ``readframes`` call
    is given a frame count derived from the actual frame width —
    passing a byte count to ``readframes`` would emit extra audio
    beyond the planned window. Blocks stay bounded (~1 MiB).
    """
    if type(start_frame) is not int or type(end_frame) is not int \
            or end_frame <= start_frame:
        raise ValueError("alignment slice frame range is invalid")
    source_stream, _source_size = _open_regular_file(
        source_path, max_bytes=MAX_WAV_BYTES, label="row WAV")
    with source_stream, wave.open(source_stream, "rb") as source:
        params = source.getparams()
        frame_bytes = params.nchannels * params.sampwidth
        if params.nchannels <= 0 or params.sampwidth <= 0 \
                or params.framerate <= 0 or frame_bytes <= 0:
            raise ValueError("row WAV geometry is invalid")
        if start_frame < 0 or end_frame > source.getnframes():
            raise ValueError("alignment slice exceeds the row audio")
        source.setpos(start_frame)
        block_frames = max(1, (1024**2) // frame_bytes)
        remaining_frames = end_frame - start_frame
        emitted_frames = 0
        out_stream = _open_slice_output_file(dest_path)
        with out_stream, wave.open(out_stream, "wb") as out:
            out.setparams(params)
            while remaining_frames > 0:
                want = min(block_frames, remaining_frames)
                block = source.readframes(want)
                if not block or len(block) % frame_bytes:
                    raise ValueError("row WAV is shorter than the frame plan")
                frames_in_block = len(block) // frame_bytes
                if frames_in_block <= 0 or frames_in_block > want:
                    raise ValueError("row WAV is shorter than the frame plan")
                out.writeframes(block)
                emitted_frames += frames_in_block
                remaining_frames -= frames_in_block
        if emitted_frames != end_frame - start_frame:
            raise ValueError("alignment slice emitted the wrong frame count")
    return emitted_frames / float(params.framerate)


def _check_slice_geometry(slice_path, expected_frames, expected_seconds,
                          expected_rate, expected_channels, expected_width):
    """Verify a produced slice WAV header before any inference call.

    The <=180s audio cap and all downstream frame provenance are
    checked against the actual produced header, never against a
    declared return value. Any inconsistency raises; nothing is
    clamped or repaired.
    """
    slice_stream, _slice_size = _open_regular_file(
        slice_path, max_bytes=MAX_WAV_BYTES, label="alignment slice WAV")
    with slice_stream, wave.open(slice_stream, "rb") as stream:
        frames = stream.getnframes()
        rate = stream.getframerate()
        channels = stream.getnchannels()
        width = stream.getsampwidth()
    if frames != expected_frames or rate != expected_rate \
            or channels != expected_channels or width != expected_width:
        raise ValueError("alignment slice WAV geometry is inconsistent")
    actual_seconds = frames / float(rate)
    if actual_seconds != expected_seconds or actual_seconds > MAX_ALIGN_SECONDS:
        raise ValueError("alignment slice WAV duration is inconsistent")


def _get_predicted_token_count(model, piece, language):
    processor = getattr(model, "aligner_processor", None)
    encode = getattr(processor, "encode_timestamp", None)
    if not callable(encode):
        raise ValueError("aligner processor is unavailable")
    encoded = encode(piece, language)
    word_list = encoded[0] if isinstance(encoded, tuple) else encoded
    if not isinstance(word_list, (list, tuple)):
        raise ValueError("aligner processor returned a malformed word list")
    return 2 * len(word_list)


def _check_predicted_scores(model, piece, language, slice_seconds, step, predicted_tokens=None):
    """Bound predicted timestamp scores BEFORE encoder inference.

    Uses the SDK's own ``aligner_processor.encode_timestamp`` — the
    exact word list ``align()`` will decode — so the predicted
    timestamp-token count is exact, not estimated. Feasible bins are
    those whose time can fall inside this slice (stricly, so selected
    bins are frame-honest); bins beyond the slice could only produce
    out-of-bounds times, so the decoder search is bounded to feasible
    columns. A caller may supply the exact token count captured for
    this unchanged piece, avoiding repeated tokenization on growth.
    """
    from qwen_score_decoder import MAX_SCORE_CELLS, MAX_TIMESTAMP_TOKENS
    if predicted_tokens is None:
        predicted_tokens = _get_predicted_token_count(model, piece, language)
    # Harmonized to the strict real bound: a bin whose time exceeds
    # the slice audio can never be a frame-honest token time, so the
    # decoder search is bounded to bins inside this slice.
    feasible_bins = int(math.floor((slice_seconds + 1e-9) / step)) + 1
    if feasible_bins < predicted_tokens // 2 + 1:
        raise ValueError("slice has too few timestamp bins for a positive word")
    if predicted_tokens > MAX_TIMESTAMP_TOKENS \
            or predicted_tokens * max(feasible_bins, 0) > MAX_SCORE_CELLS:
        raise ValueError("predicted timestamp scores exceed decoder bounds")
    return feasible_bins


def _align_slice(model, slice_path, piece, language, decode, slice_seconds=None,
                 get_predicted_tokens=None):
    """One real aligner call; times from the score decoder, never official."""
    if slice_seconds is None:
        slice_stream, _slice_size = _open_regular_file(
            slice_path, max_bytes=MAX_WAV_BYTES, label="alignment slice WAV")
        with slice_stream, wave.open(slice_stream, "rb") as stream:
            slice_seconds = stream.getnframes() / float(stream.getframerate())
    segment = _to_finite_float(getattr(model, "timestamp_segment_time", None))
    if segment is None or segment <= 0:
        raise ValueError("timestamp segment time is unavailable")
    step = segment / 1000.0
    feasible_bins = _check_predicted_scores(
        model, piece, language, slice_seconds, step,
        predicted_tokens=get_predicted_tokens() if get_predicted_tokens is not None else None)
    captured = {}

    def hook(_module, _args, kwargs, output):
        from qwen_score_decoder import get_timestamp_score_shape
        if "scores" in captured:
            raise ValueError("alignment produced multiple timestamp score forwards")
        scores = output.logits[0][kwargs["input_ids"][0] == model.timestamp_token_id]
        shape = getattr(scores, "shape", None)
        if isinstance(shape, tuple) and len(shape) == 2 \
                and isinstance(shape[1], int) and feasible_bins < shape[1]:
            scores = scores[:, :feasible_bins]
        # Crop on the original device and enforce the decoder's shared
        # shape bound BEFORE a float/device copy can allocate the matrix.
        get_timestamp_score_shape(scores)
        captured["scores"] = scores.detach().float().cpu()

    thinker = model.model.thinker
    handle = thinker.register_forward_hook(hook, with_kwargs=True)
    try:
        results = model.align(audio=str(slice_path), text=piece, language=language)
    finally:
        handle.remove()
    if "scores" not in captured:
        raise ValueError("timestamp scores were not captured")
    if not isinstance(results, list) or len(results) != 1:
        raise ValueError("alignment returned an unexpected result count")
    texts = [str(item.text) for item in results[0]]
    if not texts:
        raise ValueError("alignment returned no tokens")
    if any(_has_surrogate(text) for text in texts):
        raise ValueError("alignment returned invalid Unicode surrogates")
    scores = captured["scores"]
    bins = decode(scores)
    if len(bins) != 2 * len(texts):
        raise ValueError("timestamp score count does not match token count")
    tokens = [{"text": text,
               "start_time": round(float(bins[2 * j]) * step, 3),
               "end_time": round(float(bins[2 * j + 1]) * step, 3)}
              for j, text in enumerate(texts)]
    return tokens


def _serialize_worker_dtype(dtype):
    """Canonical wire vocabulary derived from the actual torch.dtype.

    The parent pins 'float32'/'float16'/'bfloat16'; str(torch.float32)
    is 'torch.float32', which the strict provider check must refuse.
    Mapping is by identity against the real torch dtype objects
    available in this interpreter, never by echoing the request.
    """
    name = getattr(dtype, "__name__", None) if dtype is not None else None
    if name in ("float32", "float16", "bfloat16"):
        return name
    text = str(dtype) if dtype is not None else ""
    for canonical in ("float32", "float16", "bfloat16"):
        if text == canonical or text == "torch." + canonical:
            return canonical
    raise ValueError("worker dtype is not in the pinned vocabulary")


def _check_slice_tokens(tokens, slice_seconds):
    if not tokens:
        raise ValueError("alignment returned no tokens")
    previous_end = 0.0
    for token in tokens:
        start = _to_finite_float(token.get("start_time"))
        end = _to_finite_float(token.get("end_time"))
        if start is None or end is None:
            raise ValueError("alignment token times are not finite")
        if not 0.0 <= start < end <= slice_seconds + 1e-9:
            raise ValueError("alignment token is reversed or out of bounds")
        if start < previous_end:
            raise ValueError("alignment tokens are not monotonic")
        previous_end = end
    return tokens[-1]["end_time"]


def _align_row(model, row, language, decode, work_dir):
    from qwen_align import get_absolute_token_time
    wav_stream, _wav_size = _open_regular_file(
        row["wav_path"], max_bytes=MAX_WAV_BYTES, label="row WAV")
    with wav_stream, wave.open(wav_stream, "rb") as stream:
        rate = stream.getframerate()
        total_frames = stream.getnframes()
        channels = stream.getnchannels()
        width = stream.getsampwidth()
    if not rate or total_frames <= 0:
        raise ValueError("row WAV is malformed")
    text = row["text"]
    if row.get("windows") is not None:
        windows = row["windows"]
        if not isinstance(windows, list) or not windows:
            raise ValueError("planned windows are invalid")
    else:
        duration = _to_finite_float(row.get("duration_sec"))
        if duration is None or duration <= 0:
            raise ValueError("planned window duration is invalid")
        windows = [{
            "char_start": 0, "char_end": len(text),
            "est_start_sec": 0.0, "est_end_sec": duration}]
    cursor_frame = 0
    accepted = []
    merged = []
    for index, plan in enumerate(windows):
        piece = text[plan["char_start"]:plan["char_end"]]
        est_start = _to_finite_float(plan.get("est_start_sec"))
        est_end = _to_finite_float(plan.get("est_end_sec"))
        if est_start is None or est_end is None:
            raise ValueError("planned window duration is invalid")
        planned_seconds = est_end - est_start
        scaled_frames = planned_seconds * rate
        if not math.isfinite(planned_seconds) or planned_seconds <= 0 \
                or not math.isfinite(scaled_frames):
            raise ValueError("planned window duration is invalid")
        end_frame = min(total_frames, cursor_frame + int(round(scaled_frames)))
        if end_frame <= cursor_frame:
            raise ValueError("planned window has no frames")
        calls = 0
        tokens = None
        slice_path = work_dir / ("slice-%d.wav" % index)
        @lru_cache(maxsize=1)
        def get_window_token_count():
            return _get_predicted_token_count(model, piece, language)
        while True:
            if calls >= MAX_CALLS_PER_WINDOW:
                raise ValueError("sequential call bound exhausted")
            calls += 1
            if (end_frame - cursor_frame) / float(rate) > MAX_ALIGN_SECONDS + 1e-9:
                raise ValueError("alignment slice exceeds the aligner limit")
            slice_seconds = _write_slice_wav(
                row["wav_path"], slice_path, cursor_frame, end_frame)
            if slice_seconds > MAX_ALIGN_SECONDS + 1e-9:
                raise ValueError("alignment slice exceeds the aligner limit")
            # Cap/provenance are checked against the produced WAV
            # header, not only the declared return value.
            _check_slice_geometry(
                slice_path, end_frame - cursor_frame, slice_seconds,
                rate, channels, width)
            tokens = _align_slice(model, slice_path, piece, language, decode,
                                  slice_seconds, get_window_token_count)
            last_end = _check_slice_tokens(tokens, slice_seconds)
            cap_frame = cursor_frame + int(round(MAX_ALIGN_SECONDS * rate))
            # Tail headroom schedules retries; it cannot demand a call
            # beyond the hard cap. At the row or call boundary, accept
            # only the same fully validated real tokens/PCM bounds.
            if end_frame >= total_frames \
                    or end_frame == cap_frame \
                    or last_end <= slice_seconds - WINDOW_TAIL_SECONDS + 1e-9:
                break
            wider = min(total_frames,
                        end_frame + int(round(WINDOW_GROWTH_SECONDS * rate)),
                        cap_frame)
            if wider <= end_frame:
                raise ValueError("bounded growth exhausted")
            end_frame = wider
        slice_seconds = (end_frame - cursor_frame) / float(rate)
        # Advance to the next actual frame at or after the measured
        # end: rounding down could start the next slice before the
        # preceding word's end by a fraction of a frame. Model token
        # times themselves are never clamped or shifted.
        advance = int(math.ceil(tokens[-1]["end_time"] * rate - 1e-9))
        new_cursor = cursor_frame + advance
        if new_cursor <= cursor_frame:
            raise ValueError("no forward progress")
        if new_cursor > total_frames:
            raise ValueError("measured cursor exceeds the row audio")
        offset = cursor_frame / float(rate)
        accepted.append({
            "char_start": plan["char_start"], "char_end": plan["char_end"],
            "start_frame": cursor_frame, "end_frame": end_frame,
            "offset_sec": offset, "slice_duration_sec": slice_seconds,
            "calls": calls, "tokens": tokens})
        # Merged absolute times keep full frame-derived precision
        # (no re-rounding to milliseconds): the parent re-derives
        # offset + token time and requires exact agreement.
        for token in tokens:
            merged.append({"text": token["text"],
                           "start_time": get_absolute_token_time(cursor_frame, rate, token["start_time"]),
                           "end_time": get_absolute_token_time(cursor_frame, rate, token["end_time"])})
        cursor_frame = new_cursor
    return merged, accepted


def _run_main(job_path, result_path):
    try:
        job = _read_job_document(job_path)
    except _OversizedFileError:
        _write_result(result_path, _worker_error("invalid job: oversized."))
        return 1
    except (OSError, ValueError, UnicodeDecodeError, RecursionError):
        _write_result(result_path, _worker_error("invalid job."))
        return 1

    try:
        if TYPE_CHECKING:
            torch: Any = None
            Qwen3ForcedAligner: Any = None
        else:
            import torch
            from qwen_asr import Qwen3ForcedAligner
        from qwen_score_decoder import decode_timestamp_bins
    except ImportError as error:
        _write_result(result_path, _worker_error(
            "missing module %s; install qwen-asr in the qwen-env interpreter "
            "(app/requirements-qwen.txt)" % getattr(error, "name", error)))
        return 1

    model_dir = job.get("model_dir")
    device = job.get("device")
    dtype_name = job.get("dtype")
    language = job.get("language")
    rows = job.get("rows")
    if not _is_valid_directory(model_dir):
        _write_result(result_path, _worker_error("model directory is unavailable."))
        return 1
    if not isinstance(device, str) or _has_surrogate(device) \
            or not re.fullmatch(r"cpu|cuda:(?:0|[1-9][0-9]{0,2})", device or ""):
        _write_result(result_path, _worker_error("job device is invalid."))
        return 1
    if device == "cpu":
        if dtype_name is not None and dtype_name != "float32":
            _write_result(result_path, _worker_error("job dtype does not match the pinned CPU policy."))
            return 1
        dtype_name = "float32"
    elif dtype_name not in ("float16", "bfloat16"):
        _write_result(result_path, _worker_error("job dtype does not match the pinned GPU policy."))
        return 1
    if not isinstance(language, str) or language not in SUPPORTED_ALIGNER_LANGUAGES:
        _write_result(result_path, _worker_error("job language is unsupported."))
        return 1
    _slice_dir = job.get("slice_dir")
    if _slice_dir is not None:
        try:
            _resolve_slice_dir(_slice_dir, job_path, create=False)
        except ValueError:
            _write_result(result_path, _worker_error("job slice_dir is invalid."))
            return 1
    if not isinstance(rows, list) or not rows or len(rows) > MAX_ROWS:
        _write_result(result_path, _worker_error("job has no rows."))
        return 1
    seen_row_ids = set()
    for row in rows:
        if not isinstance(row, dict):
            _write_result(result_path, _worker_error("job rows are malformed."))
            return 1
        row_id = row.get("id")
        wav_path = row.get("wav_path")
        row_text = row.get("text")
        if (not isinstance(row_id, str) or not row_id or _has_surrogate(row_id)
                or not isinstance(wav_path, str) or not wav_path
                or "\x00" in wav_path or _has_surrogate(wav_path)
                or not isinstance(row_text, str)
                or not row_text.strip() or len(row_text) > MAX_TEXT_CHARS
                or _has_surrogate(row_text)):
            _write_result(result_path, _worker_error("job rows are malformed."))
            return 1
        if row_id in seen_row_ids:
            _write_result(result_path, _worker_error("job rows contain duplicate ids."))
            return 1
        seen_row_ids.add(row_id)
        try:
            wav_stream, _wav_size = _open_regular_file(
                wav_path, max_bytes=MAX_WAV_BYTES, label="row WAV")
            wav_stream.close()
        except ValueError:
            _write_result(result_path, _worker_error("job rows are malformed."))
            return 1
        duration_sec = row.get("duration_sec")
        if duration_sec is not None:
            finite_duration = _to_finite_float(duration_sec)
            if finite_duration is None or finite_duration <= 0:
                _write_result(result_path, _worker_error("job rows are malformed."))
                return 1
        windows = row.get("windows")
        if windows is None:
            if duration_sec is None:
                _write_result(result_path, _worker_error("job rows are malformed."))
                return 1
        else:
            if not isinstance(windows, list) or not windows \
                    or len(windows) > MAX_WINDOWS_PER_ROW:
                _write_result(result_path, _worker_error("job windows are malformed."))
                return 1
            for window in windows:
                if not isinstance(window, dict):
                    _write_result(result_path, _worker_error("job windows are malformed."))
                    return 1
                est_start = _to_finite_float(window.get("est_start_sec"))
                est_end = _to_finite_float(window.get("est_end_sec"))
                if (type(window.get("char_start")) is not int
                        or type(window.get("char_end")) is not int
                        or not 0 <= window["char_start"] < window["char_end"] <= len(row_text)
                        or est_start is None or est_end is None
                        or est_start < 0.0
                        or not est_end > est_start
                        or not math.isfinite(est_end - est_start)
                        or est_end - est_start > MAX_ALIGN_SECONDS):
                    _write_result(result_path, _worker_error("job windows are malformed."))
                    return 1

    if dtype_name == "float16":
        dtype = torch.float16
    elif dtype_name == "bfloat16":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32
    try:
        model = Qwen3ForcedAligner.from_pretrained(
            model_dir, dtype=dtype, device_map=device, local_files_only=True)
    except Exception as error:
        _write_result(result_path, _worker_error(
            "could not load the local model (%s): %s" % (type(error).__name__, str(error)[:400])))
        return 1
    try:
        adapter = _apply_encoder_mask_adapter(model)
    except Exception as error:
        _write_result(result_path, _worker_error(
            "encoder mask adapter refused (%s): %s" % (type(error).__name__, str(error)[:400])))
        return 1

    version = "unknown"
    try:
        from importlib import metadata as _metadata
        version = _metadata.version("qwen-asr")
    except Exception:
        pass
    provider = {"qwen_asr_version": version, "device": device,
                "dtype": _serialize_worker_dtype(dtype),
                "encoder_adapter": adapter, "decoder": "qwen_score_decoder_v1"}
    tokens = {}
    windows_out = {}
    result_bytes = len(_encode_json_bytes(
        {"ok": True, "tokens": {}, "windows": {}, "provider": provider},
        label="alignment result"))
    # Scratch slices live under the parent-owned export staging
    # tree (passed in the job), so a hard-killed worker cannot
    # orphan qwen-slices-* in OS temp: the parent's staging
    # cleanup reclaims them even though this child died.
    try:
        if _slice_dir is not None:
            parent_dir = _resolve_slice_dir(_slice_dir, job_path, create=True)
            work_dir = Path(tempfile.mkdtemp(prefix="qwen-slices-", dir=str(parent_dir)))
        else:
            work_dir = Path(tempfile.mkdtemp(prefix="qwen-slices-"))
    except (OSError, ValueError) as error:
        _write_result(result_path, _worker_error(
            "could not create alignment scratch (%s): %s" % (type(error).__name__, str(error)[:400])))
        return 1

    try:
        for row in rows:
            try:
                merged, accepted = _align_row(
                    model, row, language, decode_timestamp_bins, work_dir)
            except Exception as error:
                _write_result(result_path, _worker_error(
                    "alignment failed on row %s (%s): %s" % (
                        row["id"], type(error).__name__, str(error)[:400])))
                return 1
            try:
                row_bytes = _get_result_row_bytes(
                    row["id"], merged, accepted, bool(tokens))
            except ValueError as error:
                _write_result(result_path, _worker_error(
                    "alignment failed on row %s (%s): %s" % (
                        row["id"], type(error).__name__, str(error)[:400])))
                return 1
            result_bytes += row_bytes
            if result_bytes > MAX_RESULT_BYTES:
                _write_result(result_path, _worker_error(
                    "alignment result exceeds its size limit; choose chunk timing."))
                return 1
            tokens[row["id"]] = merged
            windows_out[row["id"]] = accepted
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    fits = _write_result(result_path, {
        "ok": True, "tokens": tokens, "windows": windows_out,
        "provider": provider})
    return 0 if fits else 1


def main(argv):
    if len(argv) != 3:
        print("usage: qwen_align_worker.py <job.json> <result.json>", file=sys.stderr)
        return 2
    job_path, result_path = argv[1], argv[2]
    try:
        _validate_result_path(result_path)
        return _run_main(job_path, result_path)
    except _ResultWriteError as error:
        print("qwen_align_worker: %s" % _sanitize_error_text(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
