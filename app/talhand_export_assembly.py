"""PCM timeline verification, row slice staging, Qwen alignment, and publication.

Layer 1 of the read-along export module split (#4261 Wave Talhand).
Depends only on talhand_bounded_io.
"""
import json
import os
import stat
from pathlib import Path
from typing import Any

from audio_generation_owner import (
    AudioGenerationCancelled,
    ensure_audio_generation_commit_active,
)
from audio_streaming import write_combined_pcm
from export_quality import (
    ensure_export_stage_current,
    get_admitted_export_report,
    get_export_quality_options,
    get_pcm_export_encoding_plan,
)
from project_scope_exports import ExportCommitUncertain, ExportRecoveryPending
from readalong_sidecar import get_audio_file_sha256
from speech_text import get_speech_preparation
from talhand_bounded_io import (
    MP3_BITRATE,
    _HEX64_RE,
    _is_link_or_reparse,
    _open_bounded_regular_stream,
    get_current_settings_digest,
)
from tts import ExportCancelled, ensure_audio_export_active, iter_timeline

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
    rows: list[dict[str, Any]] = []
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
