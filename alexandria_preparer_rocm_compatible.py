#!/usr/bin/env python3
"""
Alexandria Master Preparer - ROCm Compatible Version
Handles CUDA/ROCm version mismatches gracefully
"""

# Import runtime first so warnings, eager llama_cpp load (before torch), ROCm
# allocator env vars, and app/ path bootstrap preserve exact startup order.
import zanoba_preparer_runtime

import argparse
import gc
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from typing import Any, List, Optional, TYPE_CHECKING

import numpy as np
import soundfile as sf

import alexandria_alignment as alignment
from alexandria_run_manifest import (
    LOCK_ENV,
    LOCK_HANDLE_ENV,
    RunStateError,
    ZIP_MAX_BASENAME_BYTES as _ZIP_MAX_BASENAME_BYTES,
    ZIP_MAX_LOCKED_BASENAME_BYTES as _ZIP_MAX_LOCKED_BASENAME_BYTES,
    ZIP_TRUNCATION_HASH_LEN as _ZIP_TRUNCATION_HASH_LEN,
    acquire_run_lock,
    bound_zip_output_path as _bound_zip_output_path,
    cleanup_run_artifacts,
    ensure_own_work,
    ensure_run_manifest,
    get_file_identity,
    get_run_identity,
    get_sample_path,
    get_saved_work,
    is_verified_artifact,
    mark_artifact_complete,
    run_phase_with_lock,
    sync_run_directory,
    truncate_utf8_bytes as _truncate_utf8_bytes,
    validate_scratch_path,
    write_json_atomic,
)
from alexandria_zip_publication import apply_zip_volume_set, ensure_zip_output_ready
from audio_channels import get_validated_audio_channel_filter
from preparer_numeric_settings import DEFAULT_MIN_SNR, OLD_DEFAULT_MIN_SNR
from preparer_speaker_packages import get_missing_speaker_packages
from subprocess_ownership import start_owned_subprocess, stop_owned_subprocess
from whisper_cpp_runtime import get_coalesced_whisper_cpp_segments

from zanoba_preparer_runtime import (
    ProgressTracker,
    _GPU_BACKEND_LIBS,
    _is_transformers_whisper_available,
    _lazy_import_intervaltree,
    _lazy_import_librosa,
    _lazy_import_torch,
    _llama_supports_gpu_offload,
    _load_transformers_probe,
    clear_vram,
    ensure_preparer_logging,
    format_duration,
    get_gpu_stats,
    log_gpu_stats,
    log_torch_info,
    logger,
    progress,
    resolve_cuda_device,
)
from zanoba_preparer_audio import (
    UNKNOWN_LENGTH_SECONDS,
    _ffmpeg_decode_to_wav,
    _ffmpeg_input_args,
    _get_audio_duration_hint,
    _get_riff_declared_end,
    _is_mp3_without_duration_header,
    _is_mpeg_audio,
    _is_riff_wav,
    _probe_audio_with_ffprobe,
    _scratch_wav_needs_rf64,
    _wav_overflow_info,
    _write_scratch_wav,
    decode_audio_to_asr_streams,
    decode_audio_to_memmap,
    ensure_readable_scratch_wav,
    get_declared_wav_duration,
    get_decoded_audio_memmap,
    is_scratch_wav_cut,
    needs_ffmpeg_loader,
    warn_if_audio_is_cut,
)
from zanoba_preparer_transcription import (
    ASR_CHUNK_SECONDS,
    ASR_OVERLAP_SECONDS,
    DETECTION_MIN_DURATION_SECS,
    DETECTION_MIN_SECONDARY_RATIO,
    DETECTION_WINDOW_COUNT,
    DETECTION_WINDOW_SECS,
    DIARIZATION_MODEL_ID,
    WHISPERX_REPORT_SECONDS,
    _WHISPER_CPP_STDERR_TAIL_CHARS,
    _collect_whisper_cpp_stderr,
    _is_multi_speaker,
    _join_thread_interruptible,
    _load_diarization_pipeline,
    _plan_detection_windows,
    choose_and_transcribe,
    detect_speaker_count,
    diarize_audio,
    get_asr_sample_count,
    get_ctc_frame_confidence,
    get_diarization_audio_input,
    get_missing_speaker_packages_message,
    get_missing_speech_model_message,
    get_speaker_diarization,
    get_validated_word_segments,
    get_whisper_cpp_model,
    get_whisperx_progress_option,
    is_english_language,
    log_whisper_cpp_progress,
    report_whisperx_steps,
    transcribe_with_wav2vec2,
    transcribe_with_whisper_cpp,
    transcribe_with_whisperx_cpu,
)
from zanoba_preparer_annotation import (
    TTS_ANNOTATION_BATCH_SYSTEM_PROMPT,
    _annotate_batch,
    _build_provisional_entries_for_anchor,
    _build_source_state,
    _calculate_chunk_snr,
    _check_llm_fail_rate,
    _find_best_cut,
    _load_existing_checkpoint,
    _load_llm,
    _percentile,
    _read_audio_segment,
    _sanitize_annotation,
    _save_chunk_metadata,
    _sweep_orphan_wavs,
    annotate_chunks,
    apply_wave_tags,
    get_annotation_word_pairs,
    get_average_word_confidence,
    get_preparer_report_path,
    get_resumed_source_cursor,
    get_source_checkpoint_identity,
    get_validated_annotation,
    save_annotation_summary,
    validate_preparer_report_inputs,
)
from zanoba_preparer_dataset import (
    _NAME_GENERIC_OUTPUTS,
    _assign_speakers_to_words,
    _build_zip_volume_basename,
    _create_zip_dataset,
    _sanitize_name_part,
    extract_metadata_for_naming,
    generate_zip_filename,
    get_source_alignment_prescan,
    get_training_eligible_chunks,
    maybe_autoname_output,
    save_source_alignment_prescan,
)

if TYPE_CHECKING:
    TRANSFORMERS_WHISPER_AVAILABLE: bool
    pipeline: Any

_LATE_RUNTIME_ATTRS = frozenset({
    "TRANSFORMERS_WHISPER_AVAILABLE",
    "pipeline",
    "torch",
    "librosa",
    "IntervalTree",
    "Interval",
    "INTERVALTREE_AVAILABLE",
    "WAV2VEC2_MODEL_REVISION",
    "DIARIZATION_MODEL_REVISION",
    "WHISPER_CPP_BIN",
    "WHISPER_CPP_MODEL",
    "WHISPER_CPP_AVAILABLE",
    "WHISPERX_AVAILABLE",
    "whisperx_asr",
    "whisperx_alignment",
    "LLAMA_CPP_AVAILABLE",
    "Llama",
    "_LLAMA_CPP_LOAD_ERROR",
    "_WHISPERX_LOAD_ERROR",
    "_gpu_mismatch_warned",
    "script_dir",
})
_LATE_TRANSCRIPTION_ATTRS = frozenset({
    "WHISPER_CPP_SILENCE_LIMIT_SECONDS",
    "WHISPER_CPP_WATCHDOG_INTERVAL_SECONDS",
})


def __getattr__(name: str):
    if name in _LATE_RUNTIME_ATTRS:
        return getattr(zanoba_preparer_runtime, name)
    if name in _LATE_TRANSCRIPTION_ATTRS:
        import zanoba_preparer_transcription
        return getattr(zanoba_preparer_transcription, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *_LATE_RUNTIME_ATTRS, *_LATE_TRANSCRIPTION_ATTRS})


def _missing_path_hint(flag, path):
    """When a path isn't found, log an absolute resolved path + CWD so
    the user can see whether they hit a relative-path-vs-CWD problem.
    Reads as: 'we looked here, and our working dir is X, so try…'.
    """
    resolved = os.path.abspath(path)
    cwd = os.getcwd()
    logger.error(f"{flag}: file not found")
    logger.error(f"  requested        : {path}")
    if resolved != path:
        logger.error(f"  resolved to      : {resolved}")
    logger.error(f"  current dir      : {cwd}")
    if not os.path.isabs(path):
        logger.error("  hint: pass an absolute path, or 'cd' into the project "
                     "directory before running this script "
                     "(model/source paths are resolved relative to the "
                     "working dir, not the script's location).")


def _validate_source_input(source_path: Optional[str]) -> None:
    """Validate --source exists, is a regular file, has a supported format, and decodes cleanly."""
    if not source_path:
        return
    if not os.path.exists(source_path):
        _missing_path_hint("--source", source_path)
        sys.exit(1)
    if not os.path.isfile(source_path):
        logger.error(f"--source: not a regular file: {source_path}")
        sys.exit(1)
    logger.debug(f"Source file exists: {source_path}")
    try:
        if alignment.get_source_extension(source_path) != ".epub":
            alignment.load_text_source(source_path)
    except (alignment.SourceFileRefusal, OSError) as error:
        logger.error(f"Source file cannot be used: {error}")
        sys.exit(1)


def validate_inputs(args, *, validate_source: bool = True):
    """Validate input files."""
    logger.info("Validating input files...")

    if not os.path.exists(args.audio):
        _missing_path_hint("--audio", args.audio)
        sys.exit(1)
    logger.debug(f"Audio file exists: {args.audio}")

    needs_annotation_model = getattr(args, "phase", None) != "asr"
    if needs_annotation_model and not os.path.exists(args.model):
        _missing_path_hint("--model", args.model)
        sys.exit(1)
    if needs_annotation_model:
        logger.debug(f"Model file exists: {args.model}")

    # Validate fallback eagerly so we fail fast on a typo'd path
    if args.fallback_model and not os.path.exists(args.fallback_model):
        _missing_path_hint("--fallback-model", args.fallback_model)
        logger.error("Either fix the path or omit --fallback-model")
        sys.exit(1)

    # Validate --source eagerly too, otherwise a typo, unsupported format,
    # or undecodable text file only surfaces after ASR transcription
    # (potentially hours into the run).
    if validate_source:
        _validate_source_input(getattr(args, 'source', None))

    try:
        info = sf.info(args.audio)
        is_oversized, true_dur, header_dur = _wav_overflow_info(args.audio)
        if is_oversized:
            logger.warning(
                f"⚠ Oversized WAV detected: header says {header_dur:.1f}s "
                f"({header_dur/60:.1f} min) but file size implies "
                f"{true_dur:.1f}s ({true_dur/3600:.2f} hr). "
                f"WAV data-chunk-size field is 32-bit and has wrapped — "
                f"ffmpeg `-ignore_length 1` will be used to read the full audio."
            )
            logger.info(
                f"Audio file: {info.samplerate}Hz, {true_dur:.2f}s "
                f"(header reported {header_dur:.2f}s — wrapped), {info.channels}ch"
            )
            return true_dur
        if not 0 <= info.duration < UNKNOWN_LENGTH_SECONDS:
            logger.info(f"Audio file: {info.samplerate}Hz, unknown duration, {info.channels}ch")
            return 0.0
        logger.info(f"Audio file: {info.samplerate}Hz, {info.duration:.2f}s, {info.channels}ch")
        return max(info.duration, get_declared_wav_duration(args.audio, info))
    except (sf.LibsndfileError, OSError, RuntimeError, ValueError) as sf_err:
        try:
            samplerate, duration, channels = _probe_audio_with_ffprobe(args.audio)
        except FileNotFoundError:
            logger.error(f"Cannot read this audio file without ffmpeg: {sf_err}. "
                         "Install ffmpeg and ffprobe, or convert the file to WAV.")
            sys.exit(1)
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as probe_err:
            logger.error(f"Invalid audio file: {sf_err} (ffprobe: {probe_err})")
            logger.debug(traceback.format_exc())
            sys.exit(1)
        logger.info(f"Audio file: {samplerate}Hz, {duration:.2f}s, {channels}ch (via ffmpeg)")
        return duration


def build_phase_command(phase: str, argv: List[str], *, output: Optional[str] = None,
                        resume: bool = False) -> List[str]:
    """Forward user arguments while replacing only the internal phase option."""
    forwarded = []
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg == '--phase':
            index += 2
            continue
        if arg.startswith('--phase='):
            index += 1
            continue
        forwarded.append(arg)
        index += 1
    if resume and '--resume' not in forwarded:
        forwarded.append('--resume')
    if output is not None:
        forwarded.extend(['--output', output])
    return [sys.executable, __file__, '--phase', phase, *forwarded]


def main():
    parser = argparse.ArgumentParser(
        description="Alexandria Master Preparer - ROCm Compatible"
    )

    parser.add_argument("--audio", required=True, help="Input audio file")
    parser.add_argument("--audio-channel", choices=("mix", "left", "right"), default="mix")
    parser.add_argument("--model",
                        help="Primary GGUF model (recommended: Qwen2.5-14B-Instruct-Q6_K.gguf)")
    parser.add_argument("--fallback-model",
                        help="Optional fallback GGUF model if --model fails to load "
                             "(e.g., Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q8_K_P.gguf)")
    parser.add_argument("--skip-annotation", action="store_true")
    parser.add_argument("--chunk-size", type=float, default=10.0)
    parser.add_argument("--min-chunk-duration", type=float, default=2.0, help="Minimum duration for an audio chunk to be kept (default: 2.0s)")
    parser.add_argument("--min-confidence", type=float, default=0.85, help="Minimum average word confidence for a chunk to be kept (default: 0.85)")
    parser.add_argument("--min-snr", type=int,
                        help="Minimum Signal-to-Noise Ratio (SNR) in dB for a chunk to be kept "
                             f"(default: {DEFAULT_MIN_SNR}; unfinished work that began with {OLD_DEFAULT_MIN_SNR}, "
                             "the default before, goes on with it)")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Number of chunks to annotate per LLM call (default: 1). "
                             "Higher values (3-5) reduce LLM overhead by ~30-50%% but "
                             "increase prompt length. Set to 1 for per-chunk annotation.")
    parser.add_argument("--lang", default="en")
    parser.add_argument("--asr-model-revision", default=zanoba_preparer_runtime.WAV2VEC2_MODEL_REVISION,
                        help="Pinned Wav2Vec2 revision used for reproducible ASR")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of chunks to process")
    parser.add_argument("--phase", choices=["asr", "enrich", "annotate"], help="Run only a specific phase (internal use for ROCm isolation)")
    parser.add_argument("--asr-output", help="Path to save/load ASR word segments (default: dataset_temp/asr_segments.json)")
    parser.add_argument("--alignment-report", help="Sampled source-alignment JSON report; requires --phase asr and --source")
    parser.add_argument("--summary-output", help="Structured annotation-attempt summary JSON destination")
    parser.add_argument("--scratch-audio", help="Path to 24k scratch WAV (default: dataset_temp/audio_24k_scratch.wav)")
    parser.add_argument("--output", default="alexandria_dataset.zip",
                        help="Output ZIP path. If left at the default — or set to "
                             "'dataset.zip' / 'output.zip' — a name is auto-derived "
                             "from --source (ePub title+author, or filename stem). "
                             "Any other value is used verbatim.")
    parser.add_argument("--resume", action="store_true",
                        help="Go on with this book's unfinished work, and stop if there is none. Without this "
                             "option, the run goes on with unfinished work that it finds, or starts from scratch")
    parser.add_argument("--force", action="store_true",
                        help="Delete this book's unfinished work and start from scratch")
    parser.add_argument("--val-split", type=float, default=0.10,
                        help="Ratio of segments to carve out for validation (default: 0.10)")
    parser.add_argument("--zip-max-files", type=int, default=200,
                        help="Maximum files per ZIP volume (default: 200)")

    # ── Source-guided mode ────────────────────────────────────────────────────
    # When --source is provided, each ASR chunk is fuzzy-aligned against the
    # source text. Chunks whose alignment ratio meets --source-threshold get
    # their text replaced with the source spelling before the LLM annotates,
    # so character names and dialect spellings come out correct. Chunks below
    # threshold are dropped (likely audio-only material — credits, narrator
    # intros, content the source doesn't have) unless --keep-unaligned is set.
    parser.add_argument("--source", metavar="PATH",
                        help="Optional source EPUB, TXT, or Markdown (.md). Enables source-guided "
                             "chunking: chunk text is replaced with the source's "
                             "spelling for high-confidence alignments, audio-only "
                             "passages are dropped.")
    parser.add_argument("--source-threshold", type=float, default=0.65, metavar="N",
                        help="Minimum alignment ratio to keep a chunk in source-guided "
                             "mode (default: 0.65). Chunks below this are dropped unless "
                             "--keep-unaligned is set.")
    parser.add_argument("--keep-unaligned", action="store_true",
                        help="When --source is set, keep chunks that fall below "
                             "--source-threshold and use their ASR text instead of "
                             "dropping them (default: strict-drop).")
    parser.add_argument("--source-start", type=int, metavar="N",
                        help="Start source alignment at word N (skip auto-anchor)")
    parser.add_argument("--source-start-text", metavar="TEXT",
                        help="Search source for TEXT and start alignment there")
    parser.add_argument("--no-auto-anchor", action="store_true",
                        help="When --source is set, disable auto-anchor (start at word 0)")
    
    # ── Metadata Tagging ──────────────────────────────────────────────────────
    parser.add_argument("--book-title", help="Book title for metadata tagging (overrides ePub title)")
    parser.add_argument("--character", help="Character name for metadata tagging")
    parser.add_argument("--narrator-style", help="Narrator style for metadata tagging")
    
    # ── Speaker Diarization ───────────────────────────────────────────────────
    parser.add_argument("--diarize", action="store_true", help="Enable speaker diarization using pyannote.audio")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"), help="Hugging Face token for pyannote access")
    parser.add_argument("--auto-detect-speakers", action="store_true", help="Auto-detect narrator count by analyzing audio and logging the number of unique speakers.")
    
    # ── LLM Enrichment ────────────────────────────────────────────────────────
    parser.add_argument("--allow-cpu-fallback", action="store_true", help="Allow intentional CPU-only LLM enrichment on a GPU machine.")
    parser.add_argument("--enrich-with-llm", action="store_true", help="Enable LLM-based transcript enrichment.")
    parser.add_argument("--llm-model-path", help="Path to the GGUF LLM model file for transcript enrichment. Required if --enrich-with-llm is set.")
    parser.add_argument("--enrich-speaker-attribution", action="store_true", help="Instruct LLM to extract speaker attribution.")
    parser.add_argument("--enrich-narration-style", action="store_true", help="Instruct LLM to extract narration style.")
    parser.add_argument("--enrich-emotional-tone", action="store_true", help="Instruct LLM to extract emotional tone.")

    args = parser.parse_args()
    uses_default_snr = args.min_snr is None  # Not in args: every option there is part of the run's record.
    if uses_default_snr:
        args.min_snr = DEFAULT_MIN_SNR
    log_file = zanoba_preparer_runtime.ensure_preparer_logging()
    logger.info("=== Alexandria Master Preparer Started ===")
    logger.info(f"Log file: {log_file}")
    logger.info(f"Python version: {sys.version}")
    zanoba_preparer_runtime.WAV2VEC2_MODEL_REVISION = args.asr_model_revision

    # The API validates the same values before staging large uploads.
    sys.path.append(os.path.join(zanoba_preparer_runtime.script_dir, "app"))
    from preparer_numeric_settings import validate_preparer_numeric_settings
    try:
        validate_preparer_numeric_settings(vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')

    if args.skip_annotation:
        parser.error("--skip-annotation is not implemented; omit it and provide --model")
    if args.alignment_report and (args.phase != 'asr' or not args.source):
        parser.error('--alignment-report requires --phase asr and --source')
    def refuse(message):
        """Stop like parser.error(), but without its long list of options, and also write the log file."""
        for line in message.splitlines():
            logger.critical(line)
        sys.exit(2)

    def refuse_missing_file(option, path):
        folder = "" if os.path.isabs(path) else f"\nThe Preparer looked for it in this folder: {os.getcwd()}"
        refuse(f"{option}: this file does not exist: {path}{folder}")

    def ensure_annotation_model_exists():
        """Stop before a step of hours if no model can do the last one. With another path, that step runs again."""
        paths = [path for path in (args.model, args.fallback_model) if path]
        if args.phase is None and not any(map(os.path.isfile, paths)):
            refuse_missing_file("--model", args.model)

    def ensure_transcription_can_run():
        """Stop before the first long step if this run cannot finish it, or a step after it."""
        ensure_annotation_model_exists()
        if args.fallback_model and not os.path.exists(args.fallback_model):
            refuse_missing_file("--fallback-model", args.fallback_model)
        if args.phase is None and args.enrich_with_llm and not os.path.isfile(args.llm_model_path):
            refuse_missing_file("--llm-model-path", args.llm_model_path)
        problem = (get_missing_speech_model_message(args.lang)
                   or (get_missing_speaker_packages_message() if detect_speakers else None))
        if problem:
            refuse(problem)

    detect_speakers = args.auto_detect_speakers or args.diarize
    if detect_speakers and not args.hf_token:
        missing = get_missing_speaker_packages_message()
        if missing:
            refuse(missing)  # A token would not help.
        parser.error("Speaker diarization requires --hf-token or the HF_TOKEN environment variable")

    needs_annotation_model = args.phase != "asr"
    if needs_annotation_model and not args.model:
        parser.error("--model is required")
    if needs_annotation_model and not zanoba_preparer_runtime.LLAMA_CPP_AVAILABLE:
        parser.error("llama-cpp-python is required for annotation")

    if args.enrich_with_llm and not args.llm_model_path:
        parser.error("--llm-model-path is required when --enrich-with-llm is set.")
    from preparer_enrichment_settings import validate_preparer_enrichment_settings
    try:
        validate_preparer_enrichment_settings(vars(args))
    except ValueError as error:
        parser.error(f"{error} Pass --enrich-speaker-attribution, --enrich-narration-style or --enrich-emotional-tone.")

    # Validate --source before touching dataset_temp, --force cleanup,
    # output naming, or spawning phase subprocesses. Child phases inherit the
    # parent lock after the parent already validated the same source bytes.
    source_validated = bool(os.environ.get(LOCK_ENV) or os.environ.get(LOCK_HANDLE_ENV))
    if args.source and not source_validated:
        _validate_source_input(args.source)
        source_validated = True

    # Auto-derive --output filename from --source metadata when the caller left
    # the default (or another generic placeholder). Pinned names pass through.
    needs_metadata = (os.path.basename(args.output) in _NAME_GENERIC_OUTPUTS
                      or (args.phase == 'annotate' and not args.book_title))
    epub_title, epub_author = (extract_metadata_for_naming(args.source)
                              if args.source and needs_metadata else (None, None))
    book_title = args.book_title or epub_title
    derived_output = maybe_autoname_output(args.output, args.source, epub_title, epub_author)
    if derived_output != args.output:
        logger.info(f"Auto-derived output filename: {derived_output} "
                    f"(was: {args.output})")
        args.output = derived_output

    try:
        bounded_output = _bound_zip_output_path(args.output)
    except RunStateError as error:
        refuse(str(error))
    if bounded_output != args.output:
        logger.warning(f"Truncated overlong output filename: {bounded_output} "
                       f"(was: {args.output})")
        args.output = bounded_output

    if args.phase in (None, 'annotate'):
        try:
            ensure_zip_output_ready(args.output)
        except (RunStateError, OSError) as error:
            refuse(str(error))
    # --force deletes the old work, so this check comes first. Without it, the work can hold a finished
    # transcription, which needs no speech model, no pyannote and perhaps no model for the other steps.
    if args.phase == 'asr' or (args.phase is None and args.force):
        ensure_transcription_can_run()

    try:
        run_lock_fd = acquire_run_lock('dataset_temp')
        run_identity = get_run_identity(args)
        # Only the first process looks for work. The phases that it starts inherit its lock.
        if not (os.environ.get(LOCK_ENV) or os.environ.get(LOCK_HANDLE_ENV)):
            needs_work = args.resume or args.phase in ('enrich', 'annotate')
            if args.force and needs_work:
                parser.error('--force starts from scratch; do not use it with --resume, --phase enrich or --phase annotate')
            again = args.phase == 'asr'
            if again:
                # This phase always transcribes everything, so --resume has nothing to go on with. With it,
                # a retry of run_with_restart.sh would put the clips of the old transcription beside the new one.
                needs_work = args.resume = False
            old_identity = None
            if uses_default_snr and not (again or args.force):
                # Unfinished work goes on with the limit that it began with: the work in the run folder first,
                # then the work with the most clips.
                old_options = {**run_identity.get('options', {}), 'min_snr': OLD_DEFAULT_MIN_SNR}
                old_identity = {**run_identity, 'options': old_options}
            found_work, messages = ensure_own_work('dataset_temp', run_identity, also=old_identity, resume=needs_work,
                                                   force=args.force, again=again)
            if found_work and old_identity is not None and get_saved_work('dataset_temp').is_same_run(old_identity):
                run_identity, args.min_snr = old_identity, OLD_DEFAULT_MIN_SNR
            for message in messages:
                logger.warning(f"⚠ {message}")
            if args.min_snr == OLD_DEFAULT_MIN_SNR and uses_default_snr:
                logger.warning(f"⚠ This work began with a noise limit of {OLD_DEFAULT_MIN_SNR} dB, the default before, "
                               f"so the run goes on with --min-snr {OLD_DEFAULT_MIN_SNR}. For a new dataset with the "
                               f"new default, stop, then use --min-snr {DEFAULT_MIN_SNR}. The old work then waits.")
            args.resume = args.resume or found_work
        start_fresh = (args.phase is None or args.phase == 'asr') and not args.resume
        ensure_run_manifest('dataset_temp', run_identity, fresh=start_fresh)
    except (RunStateError, OSError) as error:
        parser.error(str(error))

    def run_phase(command):
        return run_phase_with_lock(command, run_lock_fd)

    # The phases don't look for work, so they get the limit that this process chose.
    phase_options = sys.argv[1:] + (['--min-snr', str(args.min_snr)] if uses_default_snr else [])

    # ── Phase Orchestration ──────────────────────────────────────────────────
    # ROCm HIP contexts from PyTorch (Wav2Vec2) and llama-cpp often conflict
    # if initialized in the same process. We split them into separate phases.
    if args.phase is None:
        logger.info("=" * 70)
        logger.info("Alexandria Master Preparer - Phase Orchestrator (ROCm Isolation)")
        logger.info("=" * 70)
        
        # 1. Run ASR Phase (if not already completed and resuming)
        asr_output_path = args.asr_output or os.path.join("dataset_temp", "asr_segments.json")
        should_run_asr = True
        if args.resume and is_verified_artifact(
                'dataset_temp', run_identity, 'asr', asr_output_path):
            logger.info(f"▶ ASR output found at {asr_output_path}, skipping ASR phase due to --resume")
            should_run_asr = False

        if should_run_asr:
            ensure_transcription_can_run()
            asr_cmd = build_phase_command('asr', phase_options, output=args.output, resume=args.resume)

            logger.info("▶ Launching ASR Phase...")
            res = run_phase(asr_cmd)
            if res.returncode != 0:
                logger.error(f"ASR Phase failed with exit code {res.returncode}")
                sys.exit(res.returncode)

        # 2. Run LLM Enrichment Phase (if requested)
        enriched_output_path = os.path.join("dataset_temp", "enriched_segments.json")
        should_run_enrich = args.enrich_with_llm
        if should_run_enrich and args.resume and is_verified_artifact(
                'dataset_temp', run_identity, 'enriched', enriched_output_path):
            logger.info(f"▶ Enriched output found at {enriched_output_path}, skipping enrichment phase due to --resume")
            should_run_enrich = False

        if should_run_enrich:
            if not args.llm_model_path:
                logger.error("▶ LLM enrichment requested but --llm-model-path not provided")
                sys.exit(1)

            ensure_annotation_model_exists()
            # Run enrichment as a subprocess to reuse the same chunking logic
            enrich_cmd = build_phase_command('enrich', phase_options, output=args.output, resume=args.resume)

            logger.info("▶ Launching LLM Enrichment Phase...")
            res = run_phase(enrich_cmd)
            if res.returncode != 0:
                logger.error(f"LLM Enrichment Phase failed with exit code {res.returncode}")
                sys.exit(res.returncode)

        # 3. Run Annotation Phase
        ann_cmd = build_phase_command('annotate', phase_options, output=args.output, resume=args.resume)

        logger.info("▶ Launching Annotation Phase...")
        res = run_phase(ann_cmd)
        if res.returncode == 0:
            # Clean up scratch audio and temp dir on success
            audio_24k_scratch = args.scratch_audio or os.path.join("dataset_temp", "audio_24k_scratch.wav")
            if args.scratch_audio is None and os.path.exists(audio_24k_scratch):
                try:
                    os.remove(audio_24k_scratch)
                    logger.debug(f"Removed scratch audio: {audio_24k_scratch}")
                except Exception:
                    pass
            try:
                cleanup_run_artifacts('dataset_temp', run_identity)
                logger.debug("Cleaned up this run's dataset_temp artifacts")
            except Exception as error:
                logger.error(f'Could not safely clean run artifacts: {error}')
                sys.exit(1)
            logger.info(f"Log file saved to: {log_file}")
        sys.exit(res.returncode)

    # ── Individual Phase Execution ───────────────────────────────────────────
    
    # Standard paths for intermediate files
    temp_dir = "dataset_temp"
    os.makedirs(temp_dir, exist_ok=True)
    asr_output_path = args.asr_output or os.path.join(temp_dir, "asr_segments.json")
    audio_24k_path = args.scratch_audio or os.path.join(temp_dir, "audio_24k_scratch.wav")

    audio_24k_scratch = audio_24k_path  # for the finally block cleanup

    decode_temp_dir = None
    decoded_audio_mapping = None
    diarization_temp_dir = None
    try:
        if args.phase == "asr":
            t = zanoba_preparer_runtime._lazy_import_torch()
            device = zanoba_preparer_runtime.resolve_cuda_device(t)

            logger.info("-" * 70)
            logger.info(f"PHASE: ASR (Device: {device})")
            logger.info("-" * 70)
            zanoba_preparer_runtime.log_torch_info()

            zanoba_preparer_runtime.progress.start("Validate inputs")
            expected_duration = (
                validate_inputs(args, validate_source=False)
                if source_validated and args.source
                else validate_inputs(args)
            )
            zanoba_preparer_runtime.progress.complete()

            zanoba_preparer_runtime.progress.start("Load audio")
            validate_scratch_path(temp_dir, run_identity, audio_24k_path)
            logger.debug(f"Loading audio from {args.audio} (single read)...")
            load_t0 = time.monotonic()
            is_oversized, input_duration, _ = _wav_overflow_info(args.audio)
            scratch_use_rf64 = _scratch_wav_needs_rf64(
                duration_secs=_get_audio_duration_hint(args.audio, expected_duration)
            )

            if needs_ffmpeg_loader(args.audio, is_oversized, input_duration, args.audio_channel):
                logger.info("  Using file-backed ffmpeg loader for audio")
                decode_temp_dir = tempfile.TemporaryDirectory(
                    prefix="alexandria_asr_", dir=temp_dir)
                audio_16k = decode_audio_to_asr_streams(
                    args.audio, audio_24k_path,
                    os.path.join(decode_temp_dir.name, "audio_16k.f32"),
                    **({"channel": args.audio_channel} if args.audio_channel != "mix" else {}),
                    **({"use_rf64": True} if scratch_use_rf64 else {}),
                )
                decoded_audio_mapping = audio_16k
                sf_info_24k = sf.info(audio_24k_path)
                duration_secs = sf_info_24k.duration
                logger.info(f"  Audio: {duration_secs:.1f}s @ {sf_info_24k.frames} samples (loaded in {time.monotonic()-load_t0:.1f}s)")
            else:
                l = zanoba_preparer_runtime._lazy_import_librosa()
                audio_native, native_sr = l.load(args.audio, sr=None, mono=True)
                logger.debug(f"  Native sample rate: {native_sr}Hz, duration: {len(audio_native)/native_sr:.1f}s")

                if native_sr == 16000:
                    audio_16k = audio_native
                else:
                    logger.debug(f"  Resampling to 16kHz (in memory)...")
                    audio_16k = l.resample(audio_native, orig_sr=native_sr, target_sr=16000)

                if native_sr == 24000:
                    audio_24k = audio_native
                else:
                    logger.debug(f"  Resampling to 24kHz (in memory)...")
                    audio_24k = l.resample(audio_native, orig_sr=native_sr, target_sr=24000)

                if native_sr not in (16000, 24000):
                    del audio_native
                    gc.collect()

                duration_secs = len(audio_24k) / 24000
                logger.info(f"  Audio: {duration_secs:.1f}s @ {len(audio_24k)} samples (loaded in {time.monotonic()-load_t0:.1f}s)")

                logger.debug(f"  Spilling 24kHz audio to scratch file: {audio_24k_scratch}")
                _write_scratch_wav(audio_24k_scratch, audio_24k, 24000)
                del audio_24k
                gc.collect()

                scratch_size_mb = os.path.getsize(audio_24k_scratch) / (1024 * 1024)
                logger.info(f"  ├─ Scratch audio: {audio_24k_scratch} ({scratch_size_mb:.1f} MB, PCM_16) - freed from RAM")

            warn_if_audio_is_cut(expected_duration, duration_secs, args.audio)
            mark_artifact_complete(temp_dir, run_identity, 'scratch', audio_24k_path)
            zanoba_preparer_runtime.progress.complete()

            original_samples = len(audio_16k)
            audio_16k = audio_16k[:get_asr_sample_count(original_samples, 16000, args.limit)]
            diarization_audio_path = audio_24k_path
            diarization_duration = len(audio_16k) / 16000.0
            if len(audio_16k) < original_samples:
                logger.info(f"ASR limit bounds every backend to {diarization_duration:.1f}s.")
                if args.diarize or args.auto_detect_speakers:
                    diarization_temp_dir = tempfile.TemporaryDirectory(
                        prefix="alexandria_diarization_prefix_", dir=temp_dir)
                    diarization_audio_path = os.path.join(diarization_temp_dir.name, "prefix.wav")
                    with sf.SoundFile(audio_24k_path) as source:
                        remaining = min(source.frames, round(diarization_duration * source.samplerate))
                        with sf.SoundFile(diarization_audio_path, mode="w", samplerate=source.samplerate,
                                          channels=source.channels, subtype="PCM_16") as destination:
                            while remaining:
                                block = source.read(min(65536, remaining), always_2d=True)
                                if not len(block):
                                    raise ValueError("Scratch audio ended before the bounded prefix")
                                destination.write(block)
                                remaining -= len(block)

            # Diarize speakers if requested. --auto-detect-speakers first runs a
            # cheap sampled pre-check to decide whether the full pass is needed;
            # an explicit --diarize wins and skips the pre-check.
            run_diarization = args.diarize
            detection_pipeline = None
            if args.auto_detect_speakers and not args.diarize:
                zanoba_preparer_runtime.progress.start("Detect speakers")
                device_str = zanoba_preparer_runtime.resolve_cuda_device(zanoba_preparer_runtime._lazy_import_torch())
                verdict, evidence, detection_pipeline = detect_speaker_count(
                    diarization_audio_path, args.hf_token, device=device_str,
                    duration_secs=diarization_duration)
                if verdict is False:
                    logger.info(f"  ✓ Single narrator detected across {len(evidence)} sampled "
                                "window(s); skipping full diarization.")
                elif verdict is True:
                    logger.info(f"  ✓ Multiple speakers detected in sampled window(s); "
                                "running full diarization.")
                else:
                    logger.info("  Pre-check inconclusive; falling back to full diarization.")
                run_diarization = verdict is not False
                zanoba_preparer_runtime.progress.complete()

            if run_diarization:
                zanoba_preparer_runtime.progress.start("Diarize speakers")
                device_str = zanoba_preparer_runtime.resolve_cuda_device(zanoba_preparer_runtime._lazy_import_torch())
                speaker_segments = diarize_audio(diarization_audio_path, args.hf_token, device=device_str,
                                                 pipeline=detection_pipeline)
                diarization_path = os.path.join(temp_dir, "diarization.json")
                write_json_atomic(speaker_segments, diarization_path)
                mark_artifact_complete(temp_dir, run_identity, 'diarization',
                                       diarization_path)
                if speaker_segments:
                    logger.info(f"  ✓ Found {len(speaker_segments)} speaker segments. Saved to {diarization_path}")
                else:
                    logger.warning("  ⚠ Diarization produced no segments. Continuing without speaker data.")
                zanoba_preparer_runtime.progress.complete()

            if detection_pipeline is not None:
                detection_pipeline = None
                zanoba_preparer_runtime.clear_vram()

            zanoba_preparer_runtime.progress.start("Transcribe audio")
            word_segments, detected_lang = choose_and_transcribe(audio_16k, device, args.lang, limit=args.limit)
            logger.info(f"  Detected language: {detected_lang}")

            # Save ASR results for next phase
            logger.info(f"▶ Saving ASR segments to {asr_output_path}...")
            write_json_atomic({
                "detected_lang": detected_lang,
                "word_segments": word_segments,
                "audio_duration": duration_secs,
                "expected_duration": expected_duration
            }, asr_output_path)
            mark_artifact_complete(temp_dir, run_identity, 'asr', asr_output_path)

            del audio_16k
            zanoba_preparer_runtime.clear_vram()
            zanoba_preparer_runtime.progress.complete()
            if args.alignment_report:
                save_source_alignment_prescan(word_segments, args, run_identity)
            logger.info("✓ ASR Phase completed successfully.")
            return 0

        elif args.phase == "enrich":
            logger.info("-" * 70)
            logger.info("PHASE: LLM Enrichment")
            logger.info("-" * 70)

            if not is_verified_artifact(temp_dir, run_identity, 'asr', asr_output_path):
                logger.error(f"ASR results are not complete for this run at {asr_output_path}.")
                sys.exit(1)

            if not args.llm_model_path:
                logger.error("--llm-model-path is required for enrichment phase")
                sys.exit(1)

            enriched_output_path = os.path.join("dataset_temp", "enriched_segments.json")
            
            logger.info(f"▶ Loading ASR results from {asr_output_path}...")
            with open(asr_output_path, "r", encoding="utf-8") as f:
                asr_data = json.load(f)

            # Extract word_segments and group into chunks for enrichment
            word_segments = asr_data.get("word_segments", [])
            
            # Group words into chunks (e.g., 10 seconds per chunk)
            chunk_duration = args.chunk_size
            chunks = []
            current_chunk_words = []
            chunk_start = None
            chunk_end = None
            
            for word in word_segments:
                if chunk_start is None:
                    chunk_start = word.get("start", 0)
                    chunk_end = chunk_start + chunk_duration
                
                if word.get("start", 0) <= chunk_end:
                    current_chunk_words.append(word)
                else:
                    # Save current chunk and start new one
                    if current_chunk_words:
                        chunk_text = " ".join(w.get("word", "") for w in current_chunk_words)
                        chunks.append({
                            "text": chunk_text,
                            "start": current_chunk_words[0].get("start", 0),
                            "end": current_chunk_words[-1].get("end", 0),
                            "speaker": "UNKNOWN",
                            "words": current_chunk_words
                        })
                    current_chunk_words = [word]
                    chunk_start = word.get("start", 0)
                    chunk_end = chunk_start + chunk_duration
            
            # Don't forget the last chunk
            if current_chunk_words:
                chunk_text = " ".join(w.get("word", "") for w in current_chunk_words)
                chunks.append({
                    "text": chunk_text,
                    "start": current_chunk_words[0].get("start", 0),
                    "end": current_chunk_words[-1].get("end", 0),
                    "speaker": "UNKNOWN",
                    "words": current_chunk_words
                })
            
            logger.info(f"  Created {len(chunks)} chunks for LLM enrichment")
            
            # Save chunks for llm_enricher.py
            asr_chunks_path = os.path.join("dataset_temp", "asr_chunks_for_enrich.json")
            with open(asr_chunks_path, "w", encoding="utf-8") as f:
                json.dump(chunks, f, indent=2)

            # Build command for llm_enricher.py
            enrich_cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "llm_enricher.py"),
                         "--model-path", args.llm_model_path,
                         "--input-file", asr_chunks_path,
                         "--output-file", enriched_output_path,
                         "--resume"]
            if args.allow_cpu_fallback:
                enrich_cmd.append("--allow-cpu-fallback")
            if args.enrich_speaker_attribution:
                enrich_cmd.append("--speaker-attribution")
            if args.enrich_narration_style:
                enrich_cmd.append("--narration-style")
            if args.enrich_emotional_tone:
                enrich_cmd.append("--emotional-tone")

            logger.info(f"▶ Running LLM enrichment: {' '.join(enrich_cmd)}")
            res = run_phase(enrich_cmd)
            if res.returncode != 0:
                logger.error(f"LLM enrichment failed with exit code {res.returncode}")
                sys.exit(res.returncode)

            if not os.path.exists(enriched_output_path):
                logger.error(f"Enrichment output file not found at {enriched_output_path}")
                sys.exit(1)

            # Load enriched chunks and flatten back to word_segments format
            # so the annotation phase can process them correctly
            logger.info(f"▶ Loading enriched chunks for word-level reconstruction...")
            with open(enriched_output_path, "r", encoding="utf-8") as f:
                enriched_chunks = json.load(f)

            # Flatten enriched chunks back to word_segments, adding enrichment metadata
            enriched_word_segments = []
            for chunk in enriched_chunks:
                chunk_words = chunk.get("words", [])
                for word in chunk_words:
                    enriched_word = dict(word)  # copy original word segment
                    # Add enrichment metadata from the chunk
                    enriched_word["speaker_attribution"] = chunk.get("speaker_attribution", "N/A")
                    enriched_word["narration_style"] = chunk.get("narration_style", "N/A")
                    enriched_word["emotional_tone"] = chunk.get("emotional_tone", "N/A")
                    enriched_word_segments.append(enriched_word)

            # Save in the same format as ASR output
            enriched_asr_data = {
                "word_segments": enriched_word_segments,
                "detected_lang": asr_data.get("detected_lang", "en"),
            }
            write_json_atomic(enriched_asr_data, enriched_output_path)
            mark_artifact_complete(temp_dir, run_identity, 'enriched',
                                   enriched_output_path)

            logger.info(f"  Reconstructed {len(enriched_word_segments)} word segments from {len(enriched_chunks)} enriched chunks")
            logger.info("✓ LLM Enrichment Phase completed successfully.")
            return 0

        elif args.phase == "annotate":
            logger.info("-" * 70)
            logger.info(f"PHASE: Annotation")
            logger.info("-" * 70)

            if not is_verified_artifact(temp_dir, run_identity, 'asr', asr_output_path):
                logger.error(f"ASR results are not complete for this run at {asr_output_path}.")
                sys.exit(1)

            # Reuse only scratch owned by this exact run; recreate if absent.
            validate_scratch_path(temp_dir, run_identity, audio_24k_path)
            if os.path.exists(audio_24k_path) and is_scratch_wav_cut(audio_24k_path):
                logger.warning("⚠ Scratch audio from before the update loses its end; decoding it again.")
                os.remove(audio_24k_path)
            if not os.path.exists(audio_24k_path):
                logger.info(f"▶ Scratch audio not found at {audio_24k_path}, recreating from source...")
                is_oversized, input_duration, _ = _wav_overflow_info(args.audio)
                scratch_use_rf64 = _scratch_wav_needs_rf64(
                    duration_secs=_get_audio_duration_hint(args.audio, input_duration)
                )
                if needs_ffmpeg_loader(args.audio, is_oversized, input_duration, args.audio_channel):
                    logger.info("  Using file-backed ffmpeg loader for audio")
                    _ffmpeg_decode_to_wav(
                        args.audio, audio_24k_path, 24000, mono=True,
                        **({"channel": args.audio_channel} if args.audio_channel != "mix" else {}),
                        **({"use_rf64": True} if scratch_use_rf64 else {}),
                    )
                else:
                    l = zanoba_preparer_runtime._lazy_import_librosa()
                    audio_native, native_sr = l.load(args.audio, sr=None, mono=True)
                    if native_sr == 24000:
                        audio_24k = audio_native
                    else:
                        logger.debug(f"  Resampling to 24kHz (in memory)...")
                        audio_24k = l.resample(audio_native, orig_sr=native_sr, target_sr=24000)
                    _write_scratch_wav(audio_24k_path, audio_24k, 24000)
                    del audio_native, audio_24k
                logger.info(f"  Scratch audio recreated: {audio_24k_path}")
                mark_artifact_complete(temp_dir, run_identity, 'scratch', audio_24k_path)

            # Only a completed enrichment phase for this run may supply words.
            enriched_output_path = os.path.join("dataset_temp", "enriched_segments.json")
            use_enriched = args.enrich_with_llm and is_verified_artifact(
                temp_dir, run_identity, 'enriched', enriched_output_path)
            if args.enrich_with_llm and not use_enriched:
                raise RunStateError('Requested enrichment artifact is incomplete or stale')

            if use_enriched:
                logger.info(f"▶ Loading enriched results from {enriched_output_path}...")
                with open(enriched_output_path, "r", encoding="utf-8") as f:
                    enriched_data = json.load(f)
                word_segments = enriched_data["word_segments"]
                detected_lang = enriched_data.get("detected_lang", "en")
                logger.info("  Using LLM-enriched transcript data")
            else:
                logger.info(f"▶ Loading ASR results from {asr_output_path}...")
                with open(asr_output_path, "r", encoding="utf-8") as f:
                    asr_data = json.load(f)
                    word_segments = asr_data["word_segments"]
                    detected_lang = asr_data["detected_lang"]

            # Load diarization results if they exist
            diarization_path = os.path.join(temp_dir, "diarization.json")
            speaker_segments = []
            diarization_verified = ((args.diarize or args.auto_detect_speakers)
                                     and is_verified_artifact(
                                         temp_dir, run_identity, 'diarization',
                                         diarization_path))
            if args.diarize and not diarization_verified:
                raise RunStateError('Requested diarization artifact is incomplete or stale')
            if diarization_verified:
                logger.info(f"▶ Loading diarization results from {diarization_path}...")
                with open(diarization_path, "r", encoding="utf-8") as f:
                    speaker_segments = json.load(f)
                if speaker_segments and not zanoba_preparer_runtime.INTERVALTREE_AVAILABLE:
                    logger.error("✗ 'intervaltree' package required for speaker diarization assignment. Install with: pip install intervaltree")
                    sys.exit(1)
                if speaker_segments:
                    word_segments, unique_speakers = _assign_speakers_to_words(word_segments, speaker_segments)
                else:
                    unique_speakers = {"UNKNOWN"}
                    for word in word_segments:
                        word["speaker"] = "UNKNOWN"
            else:
                unique_speakers = {"UNKNOWN"}
                for word in word_segments:
                    word["speaker"] = "UNKNOWN"

            # ── Optional: source-guided chunking ──────────────────────────────────
            source_state = None
            if args.source:
                source_state, quality = get_source_alignment_prescan(
                    word_segments, args.chunk_size, args.source,
                    source_start=args.source_start, source_start_text=args.source_start_text,
                    no_auto_anchor=args.no_auto_anchor, source_threshold=args.source_threshold)
                avg, n_sampled, low_ct, _ = quality
                if n_sampled >= 10:
                    pct_low = low_ct / n_sampled
                    if (avg < 0.50 or pct_low > 0.40) and not args.keep_unaligned:
                        sys.exit(
                            f"\n⚠ Source/audio divergence too high to proceed:\n"
                            f"  Sampled {n_sampled} chunks — avg alignment {avg:.0%}, "
                            f"{low_ct} ({pct_low:.0%}) below 60%.\n"
                            f"  Usually means a wrong edition or different translation.\n"
                            f"  Re-run without --source, or pass --keep-unaligned to "
                            f"accept the ASR text for low-confidence chunks."
                        )

            zanoba_preparer_runtime.progress.start("Annotate chunks")
            metadata = annotate_chunks(
                word_segments,
                args.model,
                args.chunk_size,
                audio_24k_scratch,
                resume=args.resume,
                audio_source_path=args.audio,
                fallback_model_path=args.fallback_model,
                source_state=source_state,
                source_threshold=args.source_threshold,
                keep_unaligned=args.keep_unaligned,
                min_chunk_duration=args.min_chunk_duration,
                min_confidence=args.min_confidence,
                min_snr=args.min_snr,
                book_title=book_title,
                character=args.character,
                narrator_style=args.narrator_style,
                batch_size=args.batch_size,
                run_identity=run_identity,
                summary_output=args.summary_output,
                language=detected_lang,
            )
            logger.info(f"  Chunks annotated: {len(metadata)}")
            zanoba_preparer_runtime.progress.complete()

            zanoba_preparer_runtime.progress.start("Create output dataset")
            _create_zip_dataset(
                metadata, args.output, val_split=args.val_split,
                zip_max_files=args.zip_max_files, unique_speakers=unique_speakers,
                language=detected_lang,
            )
            zanoba_preparer_runtime.progress.complete()
            # The first warning is hours up in the log, or in the log of an earlier run.
            with open(asr_output_path, "r", encoding="utf-8") as f:
                asr_data = json.load(f)
            warn_if_audio_is_cut(asr_data.get("expected_duration"), asr_data.get("audio_duration"), args.audio)

            logger.info("✓ Annotation Phase completed successfully.")
            return 0

    except KeyboardInterrupt:
        logger.warning("⚠ Process interrupted by user")
        logger.info(f"Partial results preserved in dataset_temp/ - rerun with --resume to continue")
        return 130
    except Exception as e:
        logger.critical(f"Fatal error: {e}")
        logger.debug(traceback.format_exc())
        logger.info(f"Partial results preserved in dataset_temp/ - rerun with --resume to continue")
        return 1
    finally:
        if diarization_temp_dir is not None:
            diarization_temp_dir.cleanup()
        if decoded_audio_mapping is not None:
            # Slices and backend references can outlive audio_16k. Release our
            # backing handle explicitly before removing its directory on Windows.
            decoded_audio_mapping._mmap.close()
        if decode_temp_dir is not None:
            decode_temp_dir.cleanup()
        # Only clean up the scratch audio file after the final phase (annotation)
        # or if we are not using the phase orchestration.
        # Preserve it during the 'asr' and 'enrich' phases so 'annotate' can use
        # it - 'enrich' never touches audio_24k_scratch itself, but deleting it
        # here would still force 'annotate' to re-decode/resample from the
        # original source (it has a recreate-if-missing fallback, so this was
        # never a correctness bug, just wasted work whenever --enrich-with-llm
        # is combined with the phase orchestrator).
        if (args.scratch_audio is None and args.phase not in ("asr", "enrich")
                and os.path.exists(audio_24k_scratch)):
            try:
                os.remove(audio_24k_scratch)
                logger.debug(f"Removed scratch audio: {audio_24k_scratch}")
            except Exception as e:
                logger.warning(f"Failed to remove scratch audio: {e}")

        logger.info(f"Log file saved to: {log_file}")

if __name__ == "__main__":
    sys.exit(main())
