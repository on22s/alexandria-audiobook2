"""Dataset naming, speaker assignment, and ZIP writing for alexandria_preparer_rocm_compatible."""

import bisect
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Dict, List, Optional
import zipfile

import numpy as np

import zanoba_preparer_runtime
from zanoba_preparer_annotation import (
    _build_provisional_entries_for_anchor,
    _build_source_state,
    get_preparer_report_path,
    validate_preparer_report_inputs,
)

import alexandria_alignment as alignment
from alexandria_run_manifest import (
    RunStateError,
    ZIP_MAX_LOCKED_BASENAME_BYTES as _ZIP_MAX_LOCKED_BASENAME_BYTES,
    ZIP_TRUNCATION_HASH_LEN as _ZIP_TRUNCATION_HASH_LEN,
    bound_zip_output_path as _bound_zip_output_path,
    get_sample_path,
    truncate_utf8_bytes as _truncate_utf8_bytes,
    write_json_atomic,
)
from alexandria_zip_publication import apply_zip_volume_set
from voicelab_language import normalize_language_code

logger = zanoba_preparer_runtime.logger

def get_source_alignment_prescan(word_segments, chunk_size, source_path, source_threshold,
                                 source_start=None, source_start_text=None,
                                 no_auto_anchor=False):
    """Use the annotation path's provisional chunks, anchoring and thresholds."""
    entries = _build_provisional_entries_for_anchor(word_segments, chunk_size, max_entries=30)
    state = _build_source_state(source_path, source_start=source_start,
        source_start_text=source_start_text, no_auto_anchor=no_auto_anchor,
        entries_for_anchor=entries)
    quality = alignment.estimate_alignment_quality(entries, state['orig_match'], state['cursor'],
        start_entry_idx=state['anchor_entry_idx'], threshold=source_threshold,
        proper_nouns=state['proper_nouns'])
    return state, quality


def save_source_alignment_prescan(word_segments, args, run_identity):
    """Publish an actual sampled estimate, bound to unchanged source/audio bytes."""
    report_path = get_preparer_report_path(args.alignment_report, run_identity,
        asr_output=args.asr_output, scratch_audio=args.scratch_audio)
    validate_preparer_report_inputs(run_identity)
    state, quality = get_source_alignment_prescan(word_segments, args.chunk_size, args.source,
        source_start=args.source_start, source_start_text=args.source_start_text,
        no_auto_anchor=args.no_auto_anchor, source_threshold=args.source_threshold)
    average, sampled, below, review = quality
    if not sampled:
        raise RunStateError('Alignment pre-scan produced no evaluable samples')
    validate_preparer_report_inputs(run_identity)
    report = {'version': 1, 'identity': run_identity, 'scope': 'initial_provisional_chunks',
              'quality': {'average_ratio': average, 'sampled': sampled,
                          'below_60_percent': below, 'review_needed': review},
              'anchor': {'source_word': state['cursor'], 'entry_index': state['anchor_entry_idx']}}
    write_json_atomic(report, report_path)


# ── Output zip naming from source metadata ────────────────────────────────────
# When --output is left at the default (or another well-known placeholder), try
# to derive a self-describing zip name from the source ePub's title/author, or
# fall back to the source file's stem. Keeps generated dataset names useful
# without forcing the caller to compute one.
_NAME_GENERIC_OUTPUTS = {"alexandria_dataset.zip", "dataset.zip", "output.zip"}
_NAME_MAX_PART_LEN = 80  # per-token cap; long ebook titles can run 100+ chars
_NAME_DASH_TRANSLATE = str.maketrans({"—": "-", "–": "-", "−": "-"})
_NAME_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_-]")
_NAME_COLLAPSE_RE = re.compile(r"([_-])[_-]+")  # _-_ → -, ___ → _


def _build_zip_volume_basename(
    output_basename: str,
    meta_parts: List[str],
    vol_tag: str = "",
    *,
    disambiguator: Optional[str] = None,
    reserve_vol_suffix_bytes: Optional[int] = None,
) -> str:
    """Build a volume basename that preserves output_stem prefix and fits within 255 UTF-8 bytes.

    A volume needs room for ".{V}.volumes.lock" only, so every name of up to 241 bytes stays unchanged.
    Overlong names are truncated on a UTF-8 boundary with a deterministic SHA-256 suffix
    computed from the full un-truncated name, keeping any _volNN tag right before the extension.
    """
    output_ref = Path(output_basename)
    output_stem, ext = output_ref.stem, output_ref.suffix
    vol_suffix = f"_{vol_tag}" if vol_tag else ""
    parts = [output_stem, *meta_parts]
    if vol_tag:
        parts.append(vol_tag)
    untruncated = "_".join(parts) + ext if len(parts) > 1 else output_basename
    untruncated_group = "_".join([output_stem, *meta_parts]) + ext if meta_parts else output_basename

    vol_suffix_bytes = len(vol_suffix.encode("utf-8"))
    effective_vol_bytes = (
        vol_suffix_bytes
        if reserve_vol_suffix_bytes is None
        else max(vol_suffix_bytes, reserve_vol_suffix_bytes)
    )
    bare_len = len(os.fsencode(output_basename)) + 1 + _ZIP_TRUNCATION_HASH_LEN + effective_vol_bytes
    budget = _ZIP_MAX_LOCKED_BASENAME_BYTES
    if bare_len > budget:
        raise RunStateError(f"ZIP output filename is too long for volume suffix: {output_basename}")

    group_max_len = (
        len(os.fsencode(untruncated)) - vol_suffix_bytes + effective_vol_bytes
    )
    fits_untruncated = group_max_len <= budget

    if disambiguator is None:
        if fits_untruncated:
            return untruncated
        digest = hashlib.sha256(os.fsencode(untruncated_group)).hexdigest()[:_ZIP_TRUNCATION_HASH_LEN]
    else:
        if fits_untruncated:
            legacy_suffix = hashlib.sha256(disambiguator.encode("utf-8")).hexdigest()[:_ZIP_TRUNCATION_HASH_LEN]
            untruncated_ref = Path(untruncated)
            legacy_candidate = f"{untruncated_ref.stem}_{legacy_suffix}{untruncated_ref.suffix}"
            if len(os.fsencode(legacy_candidate)) - vol_suffix_bytes + effective_vol_bytes <= budget:
                return legacy_candidate
        digest = hashlib.sha256(
            os.fsencode(untruncated_group) + b"\0" + disambiguator.encode("utf-8")
        ).hexdigest()[:_ZIP_TRUNCATION_HASH_LEN]

    meta_stem = "_".join(meta_parts)
    meta_budget = budget - bare_len - 1
    truncated_meta = _truncate_utf8_bytes(meta_stem, meta_budget).strip("_-")
    if truncated_meta:
        return f"{output_stem}_{truncated_meta}_{digest}{vol_suffix}{ext}"
    return f"{output_stem}_{digest}{vol_suffix}{ext}"


def _sanitize_name_part(text) -> str:
    """Make a single naming token filesystem-safe: normalize unicode dashes,
    spaces→_, strip everything else, collapse runs of _ and -.

    Coerce to str() because pathological ePubs can yield BeautifulSoup tags or
    tuples from Dublin Core fields, and we'd rather degrade to a sanitized
    repr than crash the pipeline before processing starts.
    """
    text = str(text).strip().translate(_NAME_DASH_TRANSLATE).replace(" ", "_")
    text = _NAME_SANITIZE_RE.sub("", text)
    text = _NAME_COLLAPSE_RE.sub(r"\1", text)
    return text[:_NAME_MAX_PART_LEN].strip("_-")


def extract_metadata_for_naming(source_path: str) -> tuple[Optional[str], Optional[str]]:
    """Return (title, author) from an ePub, or (None, None) on any failure.

    Non-epub sources and missing/parse-failing ePubs return (None, None) so the
    caller can fall through to the filename-stem branch without special-casing.
    """
    if not source_path or not os.path.exists(source_path):
        return None, None
    if not source_path.lower().endswith(".epub"):
        return None, None
    if not getattr(alignment, "EPUB_AVAILABLE", False):
        return None, None
    try:
        book = alignment.read_epub_book(source_path, options={"ignore_ncx": True},
                                        validate_recovered_naming=True)
        title_md = book.get_metadata("DC", "title")
        author_md = book.get_metadata("DC", "creator")
        title = title_md[0][0] if title_md else None
        author = author_md[0][0] if author_md else None
        return title, author
    except Exception as e:
        logger.warning(f"Could not read ePub metadata from {source_path}: {e}")
        return None, None


def generate_zip_filename(source_path: Optional[str],
                          title: Optional[str],
                          author: Optional[str]) -> str:
    """Derive a zip filename from ePub metadata, source stem, or fall back to
    'alexandria_dataset.zip'. Sanitization keeps only [A-Za-z0-9_-]."""
    safe_title = _sanitize_name_part(title) if title else ""
    safe_author = _sanitize_name_part(author) if author else ""
    if safe_title and safe_author:
        return f"{safe_title}_{safe_author}.zip"
    if safe_title:
        return f"{safe_title}.zip"
    if source_path:
        stem = os.path.splitext(os.path.basename(source_path))[0]
        safe_stem = _sanitize_name_part(stem)
        if safe_stem:
            return f"{safe_stem}.zip"
    return "alexandria_dataset.zip"


def maybe_autoname_output(output: str, source_path: Optional[str], title: Optional[str] = None, author: Optional[str] = None) -> str:
    """Replace a generic --output value with a derived name, preserving the
    user-supplied directory if one was given. Returns the original `output`
    unchanged when the caller pinned a non-generic name (anything outside
    _NAME_GENERIC_OUTPUTS) so an explicit choice is always respected."""
    basename = os.path.basename(output) if output else ""
    if basename not in _NAME_GENERIC_OUTPUTS:
        return output
    derived = generate_zip_filename(source_path, title, author)
    parent = os.path.dirname(output) if output else ""
    return os.path.join(parent, derived) if parent else derived


SPEAKER_GAP_BRIDGE_MAX_DISTANCE_SECS = 0.5


def _assign_speakers_to_words(word_segments, speaker_segments):
    """Assign words inside speaker turns and short same-speaker VAD gaps."""
    if not speaker_segments:
        for word in word_segments:
            word["speaker"] = "UNKNOWN"
        return word_segments, {"UNKNOWN"}

    ordered_speaker_segments = sorted(
        speaker_segments,
        key=lambda segment: segment["start"],
    )
    speaker_segment_starts = [
        segment["start"] for segment in ordered_speaker_segments
    ]

    IntervalTree, Interval = zanoba_preparer_runtime._lazy_import_intervaltree()
    tree = IntervalTree()
    for seg in ordered_speaker_segments:
        tree.add(Interval(seg["start"], seg["end"], seg["speaker"]))

    unassigned_words = 0
    bridged_words = 0
    speaker_counts = Counter()

    for word in word_segments:
        word_mid_point = (word["start"] + word["end"]) / 2
        overlapping_intervals = tree.at(word_mid_point)
        
        if overlapping_intervals:
            speaker = next(iter(overlapping_intervals)).data
            word["speaker"] = speaker
            speaker_counts[speaker] += 1
        else:
            following_index = bisect.bisect_right(
                speaker_segment_starts,
                word_mid_point,
            )
            previous_segment = (
                ordered_speaker_segments[following_index - 1]
                if following_index > 0 else None
            )
            following_segment = (
                ordered_speaker_segments[following_index]
                if following_index < len(ordered_speaker_segments) else None
            )
            can_bridge_gap = (
                previous_segment is not None
                and following_segment is not None
                and previous_segment["speaker"] == following_segment["speaker"]
                and 0 <= word_mid_point - previous_segment["end"]
                <= SPEAKER_GAP_BRIDGE_MAX_DISTANCE_SECS
                and 0 <= following_segment["start"] - word_mid_point
                <= SPEAKER_GAP_BRIDGE_MAX_DISTANCE_SECS
            )
            if can_bridge_gap:
                speaker = previous_segment["speaker"]
                word["speaker"] = speaker
                speaker_counts[speaker] += 1
                bridged_words += 1
            else:
                word["speaker"] = "UNKNOWN"
                unassigned_words += 1

    logger.info("▶ Speaker assignment summary:")
    for speaker, count in speaker_counts.most_common():
        logger.info(f"  - {speaker}: {count} words")
    if bridged_words > 0:
        logger.info(
            f"  - Bridged {bridged_words} word(s) across short "
            "same-speaker diarization gaps"
        )
    if unassigned_words > 0:
        logger.warning(f"  - UNKNOWN: {unassigned_words} words (no speaker segment overlap)")
        
    unique_speakers = set(speaker_counts.keys())
    if unassigned_words > 0:
        unique_speakers.add("UNKNOWN")
        
    return word_segments, unique_speakers


def get_training_eligible_chunks(metadata):
    """Return verified single-speaker rows and mixed/unverifiable counts."""
    eligible = []
    mixed = 0
    unverifiable = 0
    for entry in metadata:
        labels = entry.get("speaker_labels")
        if (not isinstance(labels, list) or not labels
                or any(not isinstance(label, str) or not label.strip() for label in labels)):
            unverifiable += 1
        elif len(set(labels)) > 1:
            mixed += 1
        elif entry.get("speaker", "UNKNOWN") not in labels:
            unverifiable += 1
        else:
            eligible.append(entry)
    return eligible, mixed, unverifiable


def _create_zip_dataset(metadata: List[Dict], output_path: str, val_split: float = 0.10, zip_max_files: int = 200, unique_speakers: set = None, language: Optional[str] = None):
    """Bundle annotated chunks and metadata into segmented ZIP files (volumes),
    grouped by speaker, character, and narrator style."""
    temp_dir = "dataset_temp"
    
    if not metadata:
        raise RunStateError("No metadata to save to ZIP.")

    for entry in metadata:
        wav_path = get_sample_path(temp_dir, entry.get('audio_filepath'))
        if not wav_path.is_file():
            raise RunStateError(f'Missing sample WAV for ZIP: {wav_path}')

    metadata, mixed, unverifiable = get_training_eligible_chunks(metadata)
    logger.info(f"Training ZIP eligibility: {len(metadata)} single-speaker chunks; "
                f"excluded {mixed} mixed and {unverifiable} unverifiable chunks. "
                "Raw WAVs and checkpoint metadata are retained.")
    if not metadata:
        raise RunStateError("No eligible single-speaker chunks to save to ZIP; "
                            "mixed or unverifiable chunks were excluded.")

    # 1. Group metadata by speaker, then (character, style)
    groups = {}
    for entry in metadata:
        speaker = entry.get("speaker", "UNKNOWN")
        char = entry.get("character", "narrator")
        style = entry.get("narrator_style", "default")
        key = (speaker, char, style)
        groups.setdefault(key, []).append(entry)

    logger.info(f"▶ Creating segmented ZIP volumes (max {zip_max_files} files/vol, val_split={val_split:.0%})")
    logger.info(f"  ├─ Unique speaker/character/style combinations: {len(groups)}")

    import random
    bounded_output_path = _bound_zip_output_path(output_path)
    if bounded_output_path != output_path:
        logger.warning(
            f"Truncated overlong ZIP output filename to stay within 255-byte filesystem limit: "
            f"{os.path.basename(bounded_output_path)}"
        )
        output_path = bounded_output_path

    output_dir, output_basename = os.path.split(output_path)
    planned = []
    used_paths = set()
    for (speaker, char, style), group_metadata in groups.items():
        num_vols = (len(group_metadata) + zip_max_files - 1) // zip_max_files
        safe_speaker = _sanitize_name_part(speaker)
        safe_char = _sanitize_name_part(char)
        safe_style = _sanitize_name_part(style)
        meta_parts = []
        if unique_speakers and len(unique_speakers) > 1:
            meta_parts.append(safe_speaker)
        if safe_char != 'narrator':
            meta_parts.append(safe_char)
        if safe_style != 'default':
            meta_parts.append(safe_style)
        group_vol_suffix_bytes = len(f"_vol{num_vols:02d}") if num_vols > 1 else 0
        for vol_idx in range(num_vols):
            vol_tag = f'vol{vol_idx + 1:02d}' if num_vols > 1 else ''
            vol_basename = _build_zip_volume_basename(
                output_basename,
                meta_parts,
                vol_tag,
                reserve_vol_suffix_bytes=group_vol_suffix_bytes,
            )
            vol_path = os.path.join(output_dir, vol_basename) if output_dir else vol_basename
            if vol_path in used_paths:
                vol_basename = _build_zip_volume_basename(
                    output_basename,
                    meta_parts,
                    vol_tag,
                    disambiguator=repr((speaker, char, style)),
                    reserve_vol_suffix_bytes=group_vol_suffix_bytes,
                )
                vol_path = os.path.join(output_dir, vol_basename) if output_dir else vol_basename
                if vol_path in used_paths:
                    raise RunStateError(f'ZIP volume filename collision: {vol_path}')
            used_paths.add(vol_path)
            planned.append((group_metadata[vol_idx * zip_max_files:(vol_idx + 1) * zip_max_files], vol_idx, vol_path))

    total_train = 0
    total_val = 0
    total_vols = 0

    recorded_lang = normalize_language_code(language) if language else None
    new_names = [os.path.basename(path) for _, _, path in planned]
    staged_bytes = 0
    with apply_zip_volume_set(output_path, new_names) as stage:
        for vol_metadata, vol_idx, vol_path in planned:

            # Partition this volume into train/val
            indices = list(range(len(vol_metadata)))
            random.seed(42 + vol_idx) # stable per volume
            random.shuffle(indices)

            v_count = int(len(vol_metadata) * val_split)
            v_indices = set(indices[:v_count])

            train_meta = []
            val_meta = []

            # Every volume reaches the private stage before any prior ZIP changes.
            tmp_vol_path = str(stage / os.path.basename(vol_path))
            try:
                with zipfile.ZipFile(tmp_vol_path, "w", zipfile.ZIP_DEFLATED) as z:
                    for i, entry in enumerate(vol_metadata):
                        wav_name = entry["audio_filepath"]
                        src_path = str(get_sample_path(temp_dir, wav_name))
                        if not os.path.isfile(src_path):
                            raise RunStateError(f'Missing sample WAV for ZIP: {src_path}')

                        is_val = (i in v_indices)
                        folder = "val" if is_val else "train"
                        zip_wav_path = f"{folder}/{wav_name}"

                        zip_entry = entry.copy()
                        zip_entry["audio_filepath"] = zip_wav_path
                        if recorded_lang and not zip_entry.get("language"):
                            zip_entry["language"] = recorded_lang

                        if is_val:
                            val_meta.append(zip_entry)
                            total_val += 1
                        else:
                            train_meta.append(zip_entry)
                            total_train += 1

                        z.write(src_path, zip_wav_path)

                    # Write partitioned metadata.jsonl files
                    if train_meta:
                        train_jsonl = "\n".join([json.dumps(e, ensure_ascii=False) for e in train_meta]) + "\n"
                        z.writestr("train/metadata.jsonl", train_jsonl)
                    if val_meta:
                        val_jsonl = "\n".join([json.dumps(e, ensure_ascii=False) for e in val_meta]) + "\n"
                        z.writestr("val/metadata.jsonl", val_jsonl)

                    # Volume manifest
                    vol_manifest = sorted(train_meta + val_meta, key=lambda x: x["audio_filepath"])
                    if vol_manifest:
                        manifest_jsonl = "\n".join([json.dumps(e, ensure_ascii=False) for e in vol_manifest]) + "\n"
                        z.writestr("metadata.jsonl", manifest_jsonl)
            except Exception:
                if os.path.exists(tmp_vol_path):
                    os.remove(tmp_vol_path)
                raise

            total_vols += 1
            staged_bytes += os.path.getsize(tmp_vol_path)
            logger.info(f"  ✓ Volume {total_vols} staged: {vol_path} (staged_bytes={staged_bytes})")
    for index, (vol_metadata, _, vol_path) in enumerate(planned, 1):
        logger.info(f"  ✓ Volume {index} saved: {vol_path} ({len(vol_metadata)} segments)")
    durations = [m["duration"] for m in metadata]
    logger.info("=" * 70)
    logger.info(f"Total segments across {total_vols} volume(s): {len(metadata)}")
    if durations:
        logger.info(f"  ├─ Total Train: {total_train} segments")
        logger.info(f"  ├─ Total Val  : {total_val} segments")
        logger.info(f"  ├─ Average duration: {np.mean(durations):.2f}s")
        logger.info(f"  └─ Total audio: {sum(durations)/60:.1f} minutes")
    logger.info("=" * 70)
    logger.info(f"✓ ALL VOLUMES COMPLETED.")
