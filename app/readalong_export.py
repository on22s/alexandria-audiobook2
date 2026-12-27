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
from talhand_bounded_io import (
    MAX_EPUB_AUDIO_BYTES,
    MAX_RETAINED_EPUB_BYTES,
    MAX_SETTINGS_CONFIG_BYTES,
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
from talhand_export_assembly import collect_aligned_rows
from talhand_export_builders import (
    build_epub_export,
    build_sidecar_export,
)
from talhand_retained_source import (
    get_recorded_source_normalizations,
    get_refreshed_saved_script_metadata,
    get_retained_epub_candidate_path,
    get_retained_epub_receipt_sha256,
    get_running_generation_source_normalizations,
    get_saved_script_normalization_metadata,
    get_verified_retained_epub,
    logger,
)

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
