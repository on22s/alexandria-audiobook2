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
import os

from export_publication import ExportSourceSnapshot
from readalong_sidecar import get_audio_file_sha256
from talhand_bounded_io import (
    MAX_EPUB_AUDIO_BYTES,
    MAX_RETAINED_EPUB_BYTES,
    MAX_SETTINGS_CONFIG_BYTES,
    _READ_CHUNK_BYTES,
    _open_retained_epub,
    get_current_settings_digest,
    get_epub_output_path,
    get_epub_receipt_output_path,
    get_epub_receipt_timing_mode,
    get_readaloud_timing_preference,
    get_retained_epub_bytes,
    get_retained_epub_sha256,
    get_sidecar_output_path,
    get_validated_epub_receipt,
    read_bounded_metadata_bytes,
    require_timing_preference_unchanged,
    save_readaloud_timing_preference,
)
from talhand_export_assembly import (
    _assemble_with_store,
    _get_word_cache_for_row,
    _live_index_map,
    _publish_pair_transaction,
    _resolve_word_runtime,
    _write_row_slice_wav,
    collect_aligned_rows,
)
from talhand_export_builders import (
    build_epub_export,
    build_sidecar_export,
)
from talhand_retained_source import (
    _MAX_JSON_DOCUMENT_DEPTH,
    _READALOUD_STATE_RESTORE_ADVICE,
    _dedupe_retained_scan_dirs,
    _locate_retained_epub,
    _read_bounded_json_document,
    _retained_epub_missing_message,
    _retained_scan_key,
    _saved_book_origin_state,
    _saved_book_reattachment_state,
    _source_folder_is_uploads,
    get_recorded_source_normalizations,
    get_refreshed_saved_script_metadata,
    get_retained_epub_candidate_path,
    get_retained_epub_receipt_sha256,
    get_running_generation_source_normalizations,
    get_saved_script_normalization_metadata,
    get_verified_retained_epub,
    logger,
)
from tts import ensure_audio_export_active, get_trim_bounds_ms

__all__ = (
    "MAX_EPUB_AUDIO_BYTES",
    "MAX_RETAINED_EPUB_BYTES",
    "MAX_SETTINGS_CONFIG_BYTES",
    "build_epub_export",
    "build_sidecar_export",
    "collect_aligned_rows",
    "get_current_settings_digest",
    "get_epub_output_path",
    "get_epub_receipt_output_path",
    "get_epub_receipt_timing_mode",
    "get_readaloud_timing_preference",
    "get_recorded_source_normalizations",
    "get_refreshed_saved_script_metadata",
    "get_retained_epub_bytes",
    "get_retained_epub_candidate_path",
    "get_retained_epub_receipt_sha256",
    "get_retained_epub_sha256",
    "get_running_generation_source_normalizations",
    "get_saved_script_normalization_metadata",
    "get_sidecar_output_path",
    "get_validated_epub_receipt",
    "get_verified_retained_epub",
    "logger",
    "read_bounded_metadata_bytes",
    "require_timing_preference_unchanged",
    "save_readaloud_timing_preference",
)
