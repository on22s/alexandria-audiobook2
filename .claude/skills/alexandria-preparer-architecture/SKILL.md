---
name: alexandria-preparer-architecture
description: Find the code for audiobook preparation, audio decoding, ASR, source alignment, annotation, dataset ZIPs, or resume. Use this map before editing or debugging the preparer.
---

# Alexandria preparer architecture

Start at `main()` in `alexandria_preparer_rocm_compatible.py` for options, validation,
and phase order. The command still runs from the repository root. The five
`zanoba_preparer_*.py` files beside it hold the phase helpers. Look up a helper
in its defining module when you trace a call or patch it in a test.

## Follow a run

Without `--phase`, the parent builds child commands with `build_phase_command`.
It runs ASR, optional enrichment, and annotation in separate processes so that
the phases do not share a GPU context. A failed phase stops the run.

| Symptom or task | File | Start here |
|---|---|---|
| Arguments or missing inputs | `alexandria_preparer_rocm_compatible.py` | `validate_inputs`, then the matching phase in `main` |
| Device selection, progress, or lazy imports | `zanoba_preparer_runtime.py` | `resolve_cuda_device`, `ProgressTracker`, and `_load_transformers_probe` for `_preparer_transformers_probe.py` |
| Wrong duration or truncated audio | `zanoba_preparer_audio.py` | Check `_wav_overflow_info`, `needs_ffmpeg_loader`, and `decode_audio_to_asr_streams` against the ASR branch in `main` |
| Speech recognition or diarization | `zanoba_preparer_transcription.py` | `choose_and_transcribe`, `get_validated_word_segments`, and `diarize_audio` |
| Optional enrichment | `llm_enricher.py` | The `enrich` branch in `main` prepares the input for `LLMEnricher.enrich_transcript_chunk` |
| Source drift or chunk boundaries | `zanoba_preparer_annotation.py` | `_build_source_state`, `_build_provisional_entries_for_anchor`, and `_find_best_cut` |
| Annotation or a missing sample | `zanoba_preparer_annotation.py` | `annotate_chunks`, `_annotate_batch`, `_sanitize_annotation`, and `_save_chunk_metadata` |
| Source preview, speaker assignment, or ZIP contents | `zanoba_preparer_dataset.py` | `get_source_alignment_prescan`, `_assign_speakers_to_words`, `get_training_eligible_chunks`, and `_create_zip_dataset` |

For source matching, follow `alexandria_alignment.py` to
`nanahoshi_alignment_text_match.py` for `find_best_match`, `realign`, and
`find_anchor_position`. The four `nanahoshi_epub_*.py` modules handle EPUB
decoding, markup cleanup, HTML flow, and navigation text.

## Trace an interrupted run

1. Check `acquire_run_lock` and `run_phase_with_lock` in `alexandria_run_manifest.py`.
   The parent holds `.alexandria_preparer.lock` beside `dataset_temp/`.
   The phase children borrow the lock.
2. Check `get_run_identity`, `ensure_own_work`, and `ensure_run_manifest` before
   interpreting `dataset_temp/.run_manifest.json`. Work for another book or
   another set of options can move to a separate folder. Leave the files in place.
3. With `--resume`, the parent calls `is_verified_artifact` before skipping ASR
   or enrichment. The default outputs are `dataset_temp/asr_segments.json` and
   `dataset_temp/enriched_segments.json`. The enrichment input is
   `dataset_temp/asr_chunks_for_enrich.json`.
4. In `zanoba_preparer_annotation.py`, `_load_existing_checkpoint` checks
   `metadata.jsonl` against the sample WAVs and keeps the valid prefix.
   Check `get_resumed_source_cursor` for source position and `_sweep_orphan_wavs`
   for samples beyond the checkpoint. Each saved row is flushed and synced.
5. Follow `_create_zip_dataset` to `apply_zip_volume_set` in
   `alexandria_zip_publication.py` for the final ZIP volumes. The parent calls
   `cleanup_run_artifacts` after successful annotation.

## Related tools

- `alexandria_batch_processor.py` runs the preparer for each audiobook.
  Check `get_completed_volumes` and `save_batch_receipt` for batch resume.
- `alexandria_compare.py` compares the resulting metadata with the source text.
- `app/routers/preparer.py` handles app requests. The Preparer controls live
  in `app/static/js/app-kishirika-preparer.js`.
