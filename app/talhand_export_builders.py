"""Sidecar and EPUB 3 read-aloud export worker orchestration.

Layer 2 of the read-along export module split (#4261 Wave Talhand).
Depends on talhand_bounded_io, talhand_export_assembly, and talhand_retained_source.
"""
import hashlib
import json
import os
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import ParseError

from audio_generation_owner import AudioGenerationCancelled
from audio_pcm_producer import PCMSourceStore
from export_publication import ExportSourceSnapshot
from export_quality import ensure_export_stage_current
from project_scope_exports import ExportCommitUncertain, ExportRecoveryPending
from readalong_sidecar import (
    build_readalong_sidecar,
    get_readalong_timing_report,
    map_word_spans_to_frames,
)
from speech_text import get_speech_preparation
from talhand_bounded_io import (
    MAX_EPUB_AUDIO_BYTES,
    _stream_bounded_regular_file,
    get_epub_output_path,
    get_epub_receipt_output_path,
    get_export_report_for_staged,
    get_sidecar_output_path,
    get_validated_epub_receipt,
    require_timing_preference_unchanged,
)
from talhand_export_assembly import (
    _assemble_with_store,
    _captured_source_path,
    _get_word_cache_for_row,
    _publish_pair_transaction,
    _require_app_source_receipt,
    _require_qwen_provider_current,
    _resolve_word_runtime,
    collect_aligned_rows,
)
from talhand_retained_source import (
    _READALOUD_STATE_RESTORE_ADVICE,
    _locate_retained_epub,
    get_recorded_source_normalizations,
)
from tts import ExportCancelled, ensure_audio_export_active, get_trim_bounds_ms
from windows_subprocess_owner import WindowsOwnerCleanupError

class _EpubExportMessage(str):
    """Carry bounded skipped-page metadata alongside the existing string result (#4725)."""

    skipped_spine_items: tuple = ()

    def __new__(cls, text, *, skipped_spine_items=()):
        value = super().__new__(cls, text)
        value.skipped_spine_items = tuple(
            {
                "resource": str(item.get("resource", ""))[:240],
                "reason": str(item.get("reason", ""))[:80],
                "message": str(item.get("message", ""))[:240],
            }
            for item in (skipped_spine_items or ())[:50]
            if isinstance(item, dict) and item.get("resource")
        )
        return value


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
            entries: list[dict[str, Any]] = []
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
                skipped_items = report.get('skipped_spine_items') or ()
                if skipped_items:
                    names = ", ".join(str(item.get("resource", "")) for item in skipped_items[:5])
                    extra = f", and {len(skipped_items) - 5} more" if len(skipped_items) > 5 else ""
                    progress_callback(
                        f"Skipped {len(skipped_items)} page(s) without highlights: {names}{extra}.")
            Path(pending).write_bytes(epub_bytes)
            publish_report = get_export_report_for_staged(pending, {"epub_bytes": len(epub_bytes)})
            publish_report["epub"] = report
            publish_report["timing"] = timing_summary
            # Minimal receipt for R2: binds book/rows/source/retained/audio/epub.
            epub_sha256 = hashlib.sha256(epub_bytes).hexdigest()
            if fresh["sha256"] != hashlib.sha256(fresh_bytes).hexdigest():
                raise ValueError("Fresh MP3 changed during EPUB build; refusing to publish.")
            if timing_summary.get("mode") == "qwen" and timing is not None:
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
        summary = f"readaloud.epub ({report['spine_documents']} spine documents, {report['bytes']} bytes)"
        skipped_items = report.get("skipped_spine_items") or ()
        if skipped_items:
            return True, _EpubExportMessage(summary, skipped_spine_items=skipped_items)
        return True, summary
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
