"""Speaker-drift check for generated chunks.

Every `done` chunk is scored against its speaker's reference with the same
ECAPA cosine the Voice Lab identity gate uses (`experiments/_ecapa_batch.py`,
run under the sibling interpreter that has speechbrain, on CPU). A chunk whose
voice does not match its reference is *flagged* - never regenerated here, never
blocking; the Editor shows the flag and the existing per-chunk Gen button is
the fix.

Two things this module refuses to do, both learned the hard way elsewhere in
this repo: it never substitutes a weaker metric when ECAPA is unavailable
(the run is reported as NOT MEASURED, like the identity gate's rc=2), and it
never treats "no opinion" as "pass".
"""
import errno
import hashlib
import io
import json
import math
import os
import stat
import tempfile
import time
from typing import Any

from experiments.library_voice_fidelity import ecapa_pairs
from review_startup import get_safe_error
from utils import is_path_inside
from project_scope_voices import get_chunk_voice_inputs
from tts import get_resolved_speaker, voice_category, _resolve_asset_path
from timeline_anchors import resolve_timeline_anchors
from voice_manifest import get_resolved_adapter_path
from windows_file_identity import ensure_windows_file_identity

ensure_windows_file_identity()

# Same rationale as verify_adapter_identity.py: working adapters score
# 0.65-0.74 against their human reference, failures 0.027-0.404, and the
# human-vs-human ceiling is ~0.83. Deliberately generous - a flag means "this
# is not the same voice", not "this could be a little closer".
DRIFT_MIN_SIMILARITY = 0.45
CONFIG_KEY = "voice_drift_min_similarity"
DRIFT_BATCH_SIZE = 32
MAX_VOICE_CONFIG_DEPTH = 100
MAX_VOICE_CONFIG_CONTAINERS = 100_000
MAX_AUDIO_BYTES = 64 * 1024**2
_NAME_SURROGATE_TAG_BIT = 0x20000000


class DriftDecoderError(Exception):
    """The host cannot decode or stage audio for this check."""


def _parse_finite_float(value):
    """Parse a non-boolean finite float, returning None when invalid."""
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def _get_valid_path_str(value):
    """Return a non-empty NUL-free valid UTF-8 string path, or None."""
    if not isinstance(value, str) or not value or "\x00" in value:
        return None
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return value


def _is_reparse_or_link(info):
    """Return True for symlinks and Windows reparse points."""
    if stat.S_ISLNK(info.st_mode):
        return True
    tag = getattr(info, "st_reparse_tag", 0)
    if tag is None:
        tag = 0
    if not isinstance(tag, int) or isinstance(tag, bool):
        return True
    if tag & _NAME_SURROGATE_TAG_BIT:
        return True
    reparse_attr = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    if not reparse_attr:
        return False
    attrs = getattr(info, "st_file_attributes", 0)
    if attrs is None:
        attrs = 0
    if not isinstance(attrs, int) or isinstance(attrs, bool):
        return True
    return bool(attrs & reparse_attr)


def _validate_voice_structure(
    value,
    *,
    max_depth=MAX_VOICE_CONFIG_DEPTH,
    max_containers=MAX_VOICE_CONFIG_CONTAINERS,
):
    """Iteratively reject cyclic, over-deep, or over-large nested containers.

    Uses an iterator stack bounded by ``max_depth`` frames (O(1) stack space)
    so refusal never depends on Python's recursion limit.
    """
    if not isinstance(value, (dict, list, tuple)):
        return
    if max_depth < 1:
        raise ValueError(f"Voice configuration exceeds maximum nesting depth ({max_depth})")
    if max_containers < 1:
        raise ValueError("Voice configuration exceeds maximum structure size")
    root_id = id(value)
    active = {root_id}
    containers_seen = 1
    stack = [(root_id, iter(value.values() if isinstance(value, dict) else value), 1)]
    while stack:
        container_id, children, depth = stack[-1]
        try:
            child = next(children)
        except StopIteration:
            stack.pop()
            active.discard(container_id)
            continue
        if isinstance(child, (dict, list, tuple)):
            child_id = id(child)
            if child_id in active:
                raise ValueError("Voice configuration contains a cyclic reference")
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError(
                    f"Voice configuration exceeds maximum nesting depth ({max_depth})"
                )
            containers_seen += 1
            if containers_seen > max_containers:
                raise ValueError("Voice configuration exceeds maximum structure size")
            active.add(child_id)
            stack.append((
                child_id,
                iter(child.values() if isinstance(child, dict) else child),
                next_depth,
            ))


def _is_admitted_path(path, base_dir):
    """is_path_inside, refusing a path that the system cannot resolve."""
    try:
        return is_path_inside(path, base_dir)
    except OSError:
        return False


def _open_regular_audio_file(src):
    """Open one regular audio file without following symlinks or blocking on FIFOs."""
    if not isinstance(src, (str, os.PathLike)):
        raise ValueError("Audio path must be a non-empty string")
    path = _get_valid_path_str(os.fspath(src))
    if not path:
        raise ValueError("Audio path must be a non-empty string")
    before = os.lstat(path)
    if _is_reparse_or_link(before) or not stat.S_ISREG(before.st_mode):
        raise ValueError("Audio path must be a regular file")
    if before.st_size > MAX_AUDIO_BYTES:
        raise ValueError("Audio file exceeds maximum size")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno in (
            errno.ELOOP,
            errno.EISDIR,
            getattr(errno, "EMLINK", -1),
            getattr(errno, "ENXIO", -1),
        ):
            raise ValueError("Audio path must be a regular file") from exc
        raise
    try:
        opened = os.fstat(fd)
        if _is_reparse_or_link(opened) or not stat.S_ISREG(opened.st_mode):
            raise ValueError("Audio path must be a regular file")
        if opened.st_size > MAX_AUDIO_BYTES:
            raise ValueError("Audio file exceeds maximum size")
        if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise ValueError("Audio file changed while opening")
        # Windows cloud/WebDAV volumes may report matching (st_dev, 0) on both
        # lstat and fstat; keep equal (st_dev, 0) allowed while catching swaps
        # whose size or timestamps differ.
        if opened.st_ino == 0 and (
            getattr(opened, "st_size", None) != getattr(before, "st_size", None)
            or getattr(opened, "st_mtime_ns", None) != getattr(before, "st_mtime_ns", None)
            or getattr(opened, "st_ctime_ns", None) != getattr(before, "st_ctime_ns", None)
        ):
            raise ValueError("Audio file changed while opening")
        handle = os.fdopen(fd, "rb")
        fd = -1
        return handle
    finally:
        if fd >= 0:
            os.close(fd)


def get_drift_threshold(app_config=None):
    """The one place the flag threshold is decided: config.json's
    `voice_drift_min_similarity` when present and sane, else the default."""
    raw = app_config.get(CONFIG_KEY) if isinstance(app_config, dict) else None
    parsed = _parse_finite_float(raw)
    return parsed if parsed is not None and 0.0 < parsed < 1.0 else DRIFT_MIN_SIMILARITY


def get_speaker_model_python(voicelab_config=None):
    """Interpreter that has speechbrain (see voice_reference.get_speaker_model_python,
    the single resolver); None means the caller reports NOT MEASURED."""
    from voice_reference import get_speaker_model_python as resolve
    return resolve(voicelab_config)


def get_reference_for_speaker(speaker, voice_config, chunks, resolve_alias,
                              resolve_asset_path, effective_inputs=None):
    """(absolute reference path or None, label) for a speaker.

    clone -> its ref_audio; lora -> the adapter's ref_sample.wav; anything
    without reference audio (design, custom, ensemble) -> the speaker's
    earliest `done` chunk, so drift means "not like the rest of this voice".
    The label says which, so an artifact never hides what it compared to."""
    canonical = (resolve_alias(speaker, voice_config) if resolve_alias else
                 get_resolved_speaker(speaker, voice_config) if effective_inputs is not None else speaker)
    if effective_inputs is not None:
        # Shared generation inputs place the selected root before its members.
        # A timeline can change alias_of, so raw configuration is not its identity.
        canonical = next(iter(effective_inputs), canonical)
    source_config = effective_inputs if effective_inputs is not None else voice_config
    cfg = source_config.get(canonical) if isinstance(source_config, dict) else None
    cfg = cfg if isinstance(cfg, dict) else {}
    kind = cfg.get("type")
    raw_ref = cfg.get("ref_audio")
    if kind == "clone" and raw_ref is not None and raw_ref != "":
        reference = _get_valid_path_str(raw_ref)
        if not reference:
            return None, f"clone:{canonical}"
        if not os.path.isabs(reference):
            reference = _get_valid_path_str(resolve_asset_path(reference))
        return reference, f"clone:{canonical}"
    raw_adapter = cfg.get("adapter_path")
    if kind in ("lora", "builtin_lora") and raw_adapter is not None and raw_adapter != "":
        adapter_path = _get_valid_path_str(raw_adapter)
        if not adapter_path:
            return None, f"lora:{canonical}"
        if not os.path.isabs(adapter_path):
            adapter_path = _get_valid_path_str(resolve_asset_path(adapter_path))
        if adapter_path:
            adapter_path = _get_valid_path_str(get_resolved_adapter_path(adapter_path))
        path = os.path.join(adapter_path, "ref_sample.wav") if adapter_path else None
        return path, f"lora:{canonical}"
    for chunk in chunks:
        if (isinstance(chunk, dict)
                and (effective_inputs is not None or chunk.get("speaker") == speaker)
                and chunk.get("status") == "done"
                and chunk.get("audio_path")):
            return None, f"chunk:{chunk.get('uid')}"
    return None, "none"


def get_drift_voice_groups(chunks, voice_config, resolve_alias=None):
    """Index compatible rendered states, refusing the book if any line's voice is unreadable."""
    groups, keys, errors = _get_line_voice_groups(chunks, voice_config, resolve_alias)
    if errors:
        raise next(iter(errors.values()))
    return groups, keys


def _get_line_voice_groups(chunks, voice_config, resolve_alias=None):
    """Index compatible rendered states without retaining decoded audio.

    -> (groups, keys, errors). `errors` maps a line's index to why its own voice
    cannot be read, such as an alias cycle; that line is in no group. A fault of
    the whole configuration still raises.
    """
    _validate_voice_structure(voice_config)
    try:
        voice_config = resolve_timeline_anchors(voice_config, chunks)
    except RecursionError as exc:
        raise ValueError("Voice configuration exceeds maximum nesting depth") from exc
    groups, keys, errors = {}, {}, {}
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False)
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict) or chunk.get("status") != "done" or not chunk.get("audio_path"):
            continue
        try:
            inputs = get_chunk_voice_inputs(voice_config, chunk, index, resolve_alias)
        except RecursionError as exc:
            raise ValueError("Voice configuration exceeds maximum nesting depth") from exc
        except (AttributeError, TypeError, ValueError) as exc:
            if not isinstance(voice_config, dict):
                raise
            errors[index] = exc
            continue
        _validate_voice_structure(inputs)
        digest = hashlib.sha256()
        try:
            for part in encoder.iterencode(inputs):
                digest.update(part.encode("utf-8"))
        except RecursionError as exc:
            raise ValueError("Voice configuration exceeds maximum nesting depth") from exc
        except (TypeError, ValueError) as exc:  # NaN, infinity, or non-JSON value in this voice's settings
            errors[index] = exc
            continue
        key = digest.hexdigest()
        keys[index] = key
        groups.setdefault(key, []).append(chunk)
    return groups, keys, errors


def _decode_to_wav(src, dest_dir, stem):
    """MP3/anything -> WAV the ECAPA worker's soundfile loader can read."""
    from pydub import AudioSegment
    from pydub.exceptions import CouldntDecodeError
    out = os.path.join(dest_dir, f"{stem}.wav")
    with _open_regular_audio_file(src) as handle:
        payload = handle.read(MAX_AUDIO_BYTES + 1)
    if len(payload) > MAX_AUDIO_BYTES:
        raise ValueError("Audio file exceeds maximum size")
    try:
        audio = AudioSegment.from_file(io.BytesIO(payload))
        frames = audio.frame_count()
        if not frames:
            # The scorer cannot embed an empty clip, and it reports a batch in
            # which every pair failed as a failed run.
            raise CouldntDecodeError("audio file has no samples")
        # ECAPA's widest reflection pad needs five feature frames (four
        # 10 ms hops). Match librosa's ceiling when resampling to 16 kHz.
        if math.ceil(frames * 16000 / audio.frame_rate) < 640:
            raise CouldntDecodeError("audio is too short for speaker scoring")
        with audio.export(out, format="wav"):
            pass
    except OSError as exc:
        # The clip was already read above. pydub gets bytes, so even an
        # ENOENT without a filename here is a decoder or staging failure.
        raise DriftDecoderError(f"Check ffmpeg, ffprobe and temporary storage. {get_safe_error(exc)}") from exc
    except (CouldntDecodeError, MemoryError, ImportError, RecursionError, SystemError):
        raise  # The last four are host faults: they stop the check and keep the saved scores.
    except Exception as exc:
        # pydub indexes ffprobe's answer unchecked: an image named .mp3 has no
        # audio stream and raises IndexError.
        raise CouldntDecodeError(f"no readable audio in this file: {type(exc).__name__}") from exc
    return out


def _make_drift_decoder():
    """Keep only clip failures across batches. A broken first take can be a
    reference candidate in every batch as well as a target in its own."""
    from pydub.exceptions import CouldntDecodeError
    failures = {}

    def decode(path, folder, stem):
        if path not in failures:
            try:
                return _decode_to_wav(path, folder, stem), None
            except RecursionError:
                raise
            except (OSError, ValueError, RuntimeError, CouldntDecodeError) as exc:
                failures[path] = f"audio decode failed: {get_safe_error(exc)[:160]}"
        return None, failures[path]

    return decode


def get_chunk_uid_index(chunks):
    """Index string UIDs, retaining the first match used by reference lookup."""
    chunks_by_uid = {}
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        uid = chunk.get("uid")
        if isinstance(uid, str):
            chunks_by_uid.setdefault(uid, chunk)
    return chunks_by_uid


def _get_reference_path(path, label, root_dir):
    """Check the project boundary before opening any reference candidate."""
    path = _get_valid_path_str(path)
    if not path:
        return None, "reference audio missing"
    path = os.path.join(root_dir, path)
    admitted = _is_admitted_path(path, root_dir)
    if not admitted and label.startswith("lora:"):
        try:
            admitted = _is_admitted_path(path, _resolve_asset_path("builtin_lora"))
        except ValueError:
            # An escaped/symlinked installation root is not trusted.
            pass
    if not admitted:
        return None, "reference audio path is outside project"
    return path, None


def check_voice_drift(chunks, voice_config, root_dir, python_bin, threshold,
                      indices=None, resolve_alias=None, resolve_asset_path=None,
                      score_pairs=ecapa_pairs):
    """Score bounded batches, discarding all results if any batch is unmeasured.

    Each batch owns its decoded files and removes them before the next batch.
    References still come from the full chunk list, including unselected rows.
    """
    parsed_threshold = _parse_finite_float(threshold)
    if parsed_threshold is None:
        raise ValueError("Drift threshold must be a finite number")
    if not python_bin:
        return _check_voice_drift_batch(
            chunks, voice_config, root_dir, python_bin, parsed_threshold,
            indices=indices, resolve_alias=resolve_alias,
            resolve_asset_path=resolve_asset_path, score_pairs=score_pairs)
    if score_pairs is ecapa_pairs:
        deadline = None

        def score_with_deadline(pairs, python):
            nonlocal deadline
            if deadline is None:
                deadline = time.monotonic() + 3600
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None, "speaker scoring deadline exceeded"
            return ecapa_pairs(pairs, python, timeout=remaining)

        score_pairs = score_with_deadline
    wanted = set(indices) if indices is not None else None
    targets = [i for i, chunk in enumerate(chunks)
               if isinstance(chunk, dict) and chunk.get("status") == "done" and chunk.get("audio_path")
               and (wanted is None or i in wanted)]
    chunks_by_uid = get_chunk_uid_index(chunks)
    voice_groups, voice_keys, voice_errors = _get_line_voice_groups(chunks, voice_config, resolve_alias)
    decode = _make_drift_decoder()
    results = []
    for offset in range(0, len(targets), DRIFT_BATCH_SIZE):
        report = _check_voice_drift_batch(
            chunks, voice_config, root_dir, python_bin, parsed_threshold,
            indices=targets[offset:offset + DRIFT_BATCH_SIZE],
            resolve_alias=resolve_alias, resolve_asset_path=resolve_asset_path,
            score_pairs=score_pairs, chunks_by_uid=chunks_by_uid, decode=decode,
            voice_groups=voice_groups, voice_keys=voice_keys, voice_errors=voice_errors)
        if report["error"]:
            return {"results": [], "error": report["error"]}
        results.extend(report["results"])
    return {"results": results, "error": None}


def _check_voice_drift_batch(chunks, voice_config, root_dir, python_bin, threshold,
                      indices=None, resolve_alias=None, resolve_asset_path=None,
                      score_pairs=ecapa_pairs, chunks_by_uid=None,
                      voice_groups=None, voice_keys=None, voice_errors=None, decode=None):
    """Score chunks against their speaker's reference.

    Returns {"results": [{index, uid, score, flagged, reference}, ...],
             "error": None | "not measured: ..."}. On error `results` is empty:
    an unmeasured chunk is not an unflagged chunk. A line whose own voice,
    reference or audio is unusable gets a result with its own "error".
    """
    decode = decode or _make_drift_decoder()
    parsed_threshold = _parse_finite_float(threshold)
    if parsed_threshold is None:
        raise ValueError("Drift threshold must be a finite number")
    resolve_asset_path = resolve_asset_path or (lambda p: os.path.join(root_dir, p))
    _validate_voice_structure(voice_config)
    try:
        voice_config = resolve_timeline_anchors(voice_config, chunks)
    except RecursionError as exc:
        raise ValueError("Voice configuration exceeds maximum nesting depth") from exc
    if not python_bin:
        return {"results": [], "error": "not measured: no speechbrain interpreter "
                                        "(set Voice Lab's rocm_python or ALEXANDRIA_SIBLING_PYTHON)"}
    wanted = set(indices) if indices is not None else None
    targets = [(i, c) for i, c in enumerate(chunks)
               if isinstance(c, dict) and c.get("status") == "done" and c.get("audio_path")
               and (wanted is None or i in wanted)]
    if not targets:
        return {"results": [], "error": None}

    if voice_groups is None or voice_keys is None:
        voice_groups, voice_keys, voice_errors = _get_line_voice_groups(chunks, voice_config, resolve_alias)
    voice_errors = voice_errors or {}
    results: list[dict[str, Any]] = [{"index": index, "uid": chunk.get("uid"), "score": None,
                "flagged": False, "reference": "none",
                "error": f"voice settings unreadable: {get_safe_error(voice_errors[index])[:160]}"}
               for index, chunk in targets if index in voice_errors]
    targets = [(index, chunk) for index, chunk in targets if index not in voice_errors]
    references = {}
    for index, chunk in targets:
        speaker = chunk.get("speaker")
        key = voice_keys[index]
        if key not in references:
            try:
                effective_inputs = get_chunk_voice_inputs(voice_config, chunk, index, resolve_alias)
            except RecursionError as exc:
                raise ValueError("Voice configuration exceeds maximum nesting depth") from exc
            try:
                references[key] = (*get_reference_for_speaker(
                    speaker, voice_config, voice_groups[key], resolve_alias, resolve_asset_path,
                    effective_inputs), None)
            except TimeoutError:
                raise  # The adapter store is busy; no line is at fault, so keep the saved scores.
            except (OSError, ValueError) as exc:
                root = next(iter(effective_inputs), speaker)
                references[key] = (None, f"{voice_category(effective_inputs.get(root))}:{root}",
                                   f"reference audio unavailable: {get_safe_error(exc)[:160]}")

    if chunks_by_uid is None:
        chunks_by_uid = get_chunk_uid_index(chunks)
    pairs, pair_owner = [], []
    with tempfile.TemporaryDirectory(prefix="voice_drift_") as tmp:
        decoded = {}

        def wav_for(path, stem):
            if path not in decoded:
                decoded[path] = decode(path, tmp, stem)
            return decoded[path]

        def select_chunk_reference(key):
            error = "reference audio missing"
            for candidate in voice_groups[key]:
                uid = candidate.get("uid")
                label = f"chunk:{uid}"
                # Publication looks up the first row with this UID. Never
                # substitute a different row from another voice or timeline.
                if not isinstance(uid, str) or chunks_by_uid.get(uid) is not candidate:
                    return None, label, "reference audio missing"
                path, refusal = _get_reference_path(candidate.get("audio_path"), label, root_dir)
                if refusal:
                    return None, label, refusal
                if not os.path.exists(path):
                    continue
                _, error = wav_for(path, f"ref_{len(decoded)}")
                if not error:
                    return path, label, None
            return None, "none", error

        for key, (path, label, error) in references.items():
            if label.startswith("chunk:"):
                references[key] = select_chunk_reference(key)
            elif not error:
                path, error = _get_reference_path(path, label, root_dir)
                if path and not os.path.exists(path):
                    error = "reference audio missing"
                references[key] = path, label, error

        for index, chunk in targets:
            ref_path, label, ref_error = references[voice_keys[index]]
            if ref_error:
                results.append({"index": index, "uid": chunk.get("uid"), "score": None,
                                "flagged": False, "reference": label, "error": ref_error})
                continue
            if label.startswith("chunk:") and chunk.get("uid") == label[6:]:
                results.append({"index": index, "uid": chunk.get("uid"), "score": None,
                                "flagged": False, "reference": "self",
                                "error": "not measured: chunk is its own reference"})
                continue
            chunk_audio_path = _get_valid_path_str(chunk.get("audio_path"))
            if not chunk_audio_path:
                results.append({"index": index, "uid": chunk.get("uid"), "score": None,
                                "flagged": False, "reference": label,
                                "error": "chunk audio missing"})
                continue
            chunk_path = os.path.join(root_dir, chunk_audio_path)
            if not _is_admitted_path(chunk_path, root_dir):
                results.append({"index": index, "uid": chunk.get("uid"), "score": None,
                                "flagged": False, "reference": label,
                                "error": "chunk audio path is outside project"})
                continue
            if not os.path.exists(chunk_path):
                results.append({"index": index, "uid": chunk.get("uid"), "score": None,
                                "flagged": False, "reference": label,
                                "error": "chunk audio missing"})
                continue
            target, error = wav_for(chunk_path, f"chunk_{index}")
            if not error:
                reference, error = wav_for(ref_path, f"ref_{len(decoded)}")
            if error:
                results.append({"index": index, "uid": chunk.get("uid"),
                                "score": None, "flagged": False,
                                "reference": label, "error": error})
                continue
            pairs.append([target, reference])
            pair_owner.append((index, chunk.get("uid"), label))

        if pairs:
            scores, err = score_pairs(pairs, python_bin)
            if err:
                return {"results": [], "error": f"not measured: {err}"}
            if not isinstance(scores, list) or len(scores) != len(pairs):
                return {"results": [], "error": f"not measured: invalid scoring response; "
                                                f"expected {len(pairs)} scores"}
            for (index, uid, label), score in zip(pair_owner, scores):
                if score is None:
                    results.append({"index": index, "uid": uid, "score": None,
                                    "flagged": False, "reference": label,
                                    "error": "scoring failed"})
                    continue
                value = _parse_finite_float(score)
                if value is None:
                    results.append({"index": index, "uid": uid, "score": None,
                                    "flagged": False, "reference": label,
                                    "error": "invalid similarity score: not measured"})
                    continue
                results.append({"index": index, "uid": uid, "score": round(value, 4),
                                "flagged": value < parsed_threshold, "reference": label})
    results.sort(key=lambda r: r["index"])
    return {"results": results, "error": None}


def apply_drift_results(project_manager, results, threshold, *, expected_chunks=None):
    """Write each result onto its chunk as `drift` (chunks.json). Returns the
    number of flagged chunks. Missing targets raise after the remaining
    results are applied, so the caller cannot report a complete saved check.

    Scoring takes minutes, so each write takes the book lock again. It then
    waits for another change of the book, or meets its refusal (#3884). An export
    holds that lock while it hashes its finished file, which can take longer than
    the usual ten seconds; giving up would lose all scores."""
    from book_state_transaction import reuse_book_state
    from project import ChunkTargetMissingError

    parsed_threshold = _parse_finite_float(threshold)
    if parsed_threshold is None:
        raise ValueError("Drift threshold must be a finite number")

    def update_row(uid, **fields):
        with reuse_book_state(project_manager.root_dir, timeout=120):
            return project_manager._update_chunk_fields_by_uid(uid, **fields)

    results = list(results)
    parsed_scores = []
    for r in results:
        raw_score = r["score"]
        if raw_score is None:
            parsed_scores.append(None)
        else:
            parsed_score = _parse_finite_float(raw_score)
            if parsed_score is None:
                raise ValueError("Drift score must be a finite number or None")
            parsed_scores.append(parsed_score)

    flagged = 0
    applied = 0
    missing = []
    checked_at = time.time()
    expected_by_uid = get_chunk_uid_index(expected_chunks) if expected_chunks is not None else None
    for r, parsed_score in zip(results, parsed_scores, strict=True):
        drift = {"score": parsed_score, "flagged": bool(r["flagged"]),
                 "reference": r["reference"], "threshold": parsed_threshold,
                 "checked_at": checked_at}
        if r.get("error"):
            drift["error"] = r["error"]
        uid = r.get("uid")
        if not uid:
            missing.append(f"index {r.get('index', '?')} (no UID)")
            continue
        if expected_by_uid is not None:
            expected = expected_by_uid.get(uid)
            if expected is None:
                continue
            related = []
            if str(r.get("reference", "")).startswith("chunk:"):
                reference = expected_by_uid.get(r["reference"][6:])
                if reference is None:
                    continue
                related.append(reference)
            try:
                updated = update_row(
                    uid, expected_chunk=expected, required_status="done", require_target=True,
                    expected_related_chunks=related,
                    expected_fields={key: expected.get(key) for key in ("audio_path", "audio_revision")}, drift=drift)
            except ChunkTargetMissingError:
                missing.append(str(uid))
                continue
            if updated is None:
                continue
        else:
            updated = update_row(uid, drift=drift)
        if updated is not None:
            applied += 1
            flagged += int(bool(r["flagged"]))
        else:
            missing.append(str(uid))
    if missing:
        raise ValueError(f"Voice-drift targets disappeared or have no UID: {', '.join(missing)}; "
                         f"persisted {applied}/{len(results)} results ({flagged} flagged)")
    return flagged
